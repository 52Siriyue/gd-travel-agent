# FastAPI 后端：会话管理、SSE 对话流、规划/订票/导出等路由与静态页托管
"""粤游通 Web UI：FastAPI 后端 + Leaflet 地图前端。

启动：python main.py web  →  http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gdt.agent import TripAgent, tool_plan_trip
from gdt.config import get
from gdt.data_spots import BY_CITY, SPOTS, match_spot
from gdt.images import spot_images
from gdt.planner import (_fmt_duration as _fmt_min, budget_overview, budget_total, depart_leg, stay_hint,
                         transport_line)
from gdt.rag_kb import build_kb, kb_answer, kb_stats
from gdt.trains import query_trains
from gdt.weather import cached_weather, city_weather

app = FastAPI(title="粤游通 · 广东旅游规划Agent")

# 每个浏览器一个会话，行程和对话历史按会话隔离。
_SESSIONS: "OrderedDict[str, TripAgent]" = OrderedDict()
_MAX_SESSIONS = 40      # 够小团队同时用，超了按最久未动淘汰
_SID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")
# 同步端点在线程池里跑，同一浏览器并发发两个请求（页面刚打开就连发
# /api/spots + /api/plan）时会一起进来建会话；加把锁免得建出两个 agent、
# 或者 OrderedDict 在淘汰时被打断。
_SESSIONS_LOCK = threading.Lock()

# 导出 PDF 的后台任务：md/html 先回给用户，PDF 在单独线程里慢慢打印，打完由
# /api/export/pdf 把链接推回页面（前端长连接，不刷新也能收到）。
_EXPORT_JOBS: "OrderedDict[str, dict]" = OrderedDict()
_MAX_EXPORT_JOBS = 60
_EXPORT_LOCK = threading.Lock()


def _start_pdf_job(sid: str, bundle, html_path: str | None) -> str:
    """起一个后台线程打 PDF，立刻返回任务号；结果挂在 job 里等前端来取。"""
    jid = secrets.token_urlsafe(9)
    entry = {"sid": sid, "done": False, "files": [], "error": ""}
    with _EXPORT_LOCK:
        _EXPORT_JOBS[jid] = entry
        while len(_EXPORT_JOBS) > _MAX_EXPORT_JOBS:
            _EXPORT_JOBS.popitem(last=False)     # 没人取的旧任务先扔，任务只是内存态

    def run() -> None:
        try:
            from gdt import report as _report
            pdf = _report.export_pdf(bundle, Path(html_path) if html_path else None)
            if pdf is None:
                entry["error"] = "浏览器没起来，PDF 没打印出来；网页版照样能转发"
            else:
                entry["files"] = [{"kind": "pdf", "path": pdf.name,
                                   "url": f"/api/file?path={quote(pdf.name)}"}]
        except Exception as e:                   # 后台线程里炸了没人接，落进 job 让前端显示
            entry["error"] = f"PDF 生成出错：{e}"
        finally:
            entry["done"] = True

    threading.Thread(target=run, daemon=True, name="export-pdf").start()
    return jid


def _session_agent(request: Request) -> TripAgent:
    """取本浏览器的会话；第一次访问就建一个并打上 sid cookie。"""
    sid = getattr(request.state, "sid", "")
    if not sid:
        cookie = request.cookies.get("sid", "")
        sid = cookie if _SID_RE.fullmatch(cookie) else secrets.token_urlsafe(12)
        request.state.sid = sid
    with _SESSIONS_LOCK:
        ag = _SESSIONS.get(sid)
        if ag is None:
            ag = TripAgent()
            ag.ctx.defer_pdf = True      # 聊天里导出：md/html 立刻给，PDF 后台推
            _SESSIONS[sid] = ag
            while len(_SESSIONS) > _MAX_SESSIONS:
                _SESSIONS.popitem(last=False)
        else:
            _SESSIONS.move_to_end(sid)      # 动过的挪到队尾，淘汰时先丢久没用的
    return ag

STATIC = Path(__file__).resolve().parent / "static"
# 地图库放本地（static/vendor/leaflet），不再依赖 unpkg：CDN 被墙/断网时
# L.map 在顶层抛错会把整个页面脚本打断。这里只挂 vendor 子目录，index.html
# 本身仍走 "/"，不绕过令牌。
app.mount("/static/vendor", StaticFiles(directory=STATIC / "vendor"), name="vendor")

_LOGIN_HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>粤游通 · 访问验证</title>
<style>body{font-family:"Microsoft YaHei";display:flex;align-items:center;justify-content:center;height:100vh;background:#fcfcfc;margin:0}
.box{text-align:center}input{padding:10px 14px;border:1px solid #ddd;border-radius:10px;font-size:15px;width:220px}
button{padding:10px 18px;border:0;background:#e74c3c;color:#fff;border-radius:10px;font-size:15px;margin-left:8px;cursor:pointer}</style>
</head><body><div class="box"><h2 style="color:#e74c3c">🌏 粤游通</h2>
<p style="color:#8a94a0;font-size:13px">本站启用了访问令牌保护</p>
<input id="tk" placeholder="输入访问令牌" autofocus>
<button onclick="go">进入</button>
<script>
function go(){const t=document.getElementById('tk').value.trim();if(!t)return;
localStorage.setItem('yt_token',t);location.href='/?token='+encodeURIComponent(t)}
document.getElementById('tk').addEventListener('keydown',e=>{if(e.key==='Enter')go()});
</script></div></body></html>"""


@app.middleware("http")
async def access_token_guard(request, call_next):
    """公网部署保护：设置 ACCESS_TOKEN 后，除行程分享页外均需令牌。"""
    from gdt.config import get as _get
    token = _get("ACCESS_TOKEN")
    if token:
        path = request.url.path
        public = (path.startswith("/trip/") or path == "/api/img"
                  or path == "/api/qr" or path == "/favicon.ico"
                  or path.startswith("/static/vendor/"))
        # 本机自己开浏览器不该被拦：令牌是给"同一 WiFi 上的别人"设的。
        # 从 127.0.0.1/::1 来的请求一律放行，经局域网 IP 进来的才要令牌。
        if not public and not _token_ok(request):
            if path.startswith("/api/"):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            from fastapi.responses import HTMLResponse
            return HTMLResponse(_LOGIN_HTML)
    return await call_next(request)


def _token_ok(request) -> bool:
    """令牌校验的唯一口径：没配令牌 / 本机 / header 或 query 里对得上，三者之一。

    中间件拦一道，写文件、发文件的接口再各自拦一道：中间件是按路径前缀放行的，
    以后谁往公开名单里加条路径、或者用别的方式挂上 app，别让 /api/export 这种
    "能导出、能下载"的接口裸奔。
    """
    from gdt.config import get as _get
    token = _get("ACCESS_TOKEN")
    if not token:
        return True
    host = request.client.host if request.client else ""
    if host in ("127.0.0.1", "::1"):
        return True
    # 逐字符比较会把"错在第几位"泄露成时间差，换成常量时间比较
    hdr = (request.headers or {}).get("Authorization", "")
    qs = getattr(request, "query_params", None) or {}
    cands = [hdr[7:] if hdr.startswith("Bearer ") else hdr, qs.get("token", "")]
    return any(c and secrets.compare_digest(c, token) for c in cands)


@app.middleware("http")
async def session_cookie(request: Request, call_next):
    """把请求期间新建的会话号写回 cookie。

    放在令牌校验之外，这样登录页本身也能拿到会话号，输完令牌进来不用再建一次。
    """
    response = await call_next(request)
    sid = getattr(request.state, "sid", "")
    if sid and request.cookies.get("sid") != sid:
        response.set_cookie("sid", sid, max_age=7 * 24 * 3600,
                            httponly=True, samesite="lax")
    # 地图库不常变，让浏览器缓存 30 天，别每次刷新都重新拉 150KB
    if request.url.path.startswith("/static/vendor/"):
        response.headers["Cache-Control"] = "public, max-age=2592000"
    return response


@app.get("/")
def index(request: Request) -> FileResponse:
    # 首页就把会话号定下来并写进 cookie，别等第一次规划才建：
    # 先打开页面、后调接口的机器才会拿到同一个会话
    _session_agent(request)
    return FileResponse(STATIC / "index.html")


# ------------------------------------------------------------------ 数据模型
class PlanReq(BaseModel):
    spots: list[str]
    days: int | None = None
    date: str | None = None
    pace: str = "standard"
    origin: str = ""             # 出发城市；跨城行程靠它定第 1 天从哪儿起手
    origin_local: bool = False   # 用户明确"就在当地/不用管起点"：起点按首站城市算
    origin_point: dict | None = None  # 起点地标坐标 {city, lat, lng}（WGS84）
    trip_id: str | None = None   # 改节奏/日期就地重排时带上，覆盖同一份存档，分享链接不失效


class HotelsReq(BaseModel):
    city: str = ""


class OptionsReq(BaseModel):
    text: str


class AdoptReq(BaseModel):
    letter: str


class ChatReq(BaseModel):
    text: str
    trip_id: str | None = None   # 对话里改行程时，覆盖用户当前看的这一条存档


class AddSpotReq(BaseModel):
    day: int
    spot_id: str
    trip_id: str | None = None   # 带上就以存档为准，多标签页各改各的


class RemoveSpotReq(BaseModel):
    day: int
    spot_id: str
    trip_id: str | None = None


class WeatherReq(BaseModel):
    city: str
    date: str | None = None


class TrainsReq(BaseModel):
    from_city: str
    to_city: str
    date: str | None = None


class KBReq(BaseModel):
    spots: list[str] = []
    question: str = ""
    spot: str | None = None


# ------------------------------------------------------------------ APIs
@app.get("/api/spots")
def api_spots() -> dict:
    """全部景点（地图选点用）。"""
    return {"spots": [
        {"id": s.id, "name": s.name, "city": s.city, "district": s.district,
         "lat": s.lat, "lng": s.lng,
         "ticket": s.ticket_str, "duration": s.duration_h, "tags": s.tags,
         "need_book": s.need_book, "note": s.note}
        for s in SPOTS]}


@app.get("/api/cities")
def api_cities() -> dict:
    return {"cities": {c: [s.id for s in v] for c, v in BY_CITY.items()}}


def _cached_weather(city: str, date: str) -> str:
    """逐日天气首行。缓存统一由 gdt.weather 管，agent 回复和卡片共用一次查询。"""
    text = cached_weather(city, date).split("\n")[0]
    # city_weather 内部把异常转成了文字，别让"查询失败"这种提示混进天气徽标
    if "查询失败" in text or text.startswith("⚠"):
        return ""
    return text


_WX_BRIEF = re.compile(r"：([^，\n]+)，([\d.]+)~([\d.]+)℃，降雨概率 (\d+)%")


def _weather_brief(text: str) -> str:
    """标题上只留“阵雨 18~22℃ 雨59%”。

    weather.city_weather 返回的是三行（天气/客流/建议），整段塞进卡片标题会
    把标题撑成两行，只有拆出这一小截才装得下。
    """
    m = _WX_BRIEF.search(text or "")
    if not m:
        return ""
    cond, tmin, tmax, rain = m.group(1), m.group(2), m.group(3), int(m.group(4))
    out = f"{cond} {tmin}~{tmax}℃"
    if rain >= 40:
        out += f" 雨{rain}%"
    return out


def _days_payload(it) -> list[dict]:
    # 天气是整条链路里最慢的一步（一天一次 HTTP 往返，冷启动要几秒），
    # 逐天串行查会白等，这里按"城市+日期"并发查完再拼，天数越多省得越多
    # 用 list 而不是 set：zip(jobs, ex.map(...)) 依赖同一个可迭代对象两次迭代
    # 顺序一致，set 的顺序虽然当前进程里稳定，但没有保证
    jobs = list({(d.cities[0] if d.cities else "", d.date) for d in it.days if d.date})
    wx: dict[tuple[str, str], str] = {}
    if jobs:
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:
            for k, text in zip(jobs, ex.map(lambda k: _cached_weather(*k), jobs)):
                wx[k] = text
    days = []
    for i, d in enumerate(it.days):
        weather = wx.get((d.cities[0] if d.cities else "", d.date), "")
        days.append({
            "index": d.index, "km": round(d.km, 1), "cities": d.cities,
            "route": d.route_label, "pace": it.pace,
            "start": d.start_time, "end": d.end_time, "date": d.date,
            "date_label": d.date_label, "weather": weather,
            "weather_short": _weather_brief(weather),
            "lunch": d.lunch, "dinner": d.dinner,
            "depart": depart_leg(it, d) or {},
            "transfer": ({"to": d.transfer_to, "span": d.transfer_span,
                          "minutes": d.transfer_min, "km": round(d.transfer_km, 1),
                          "same_day": d.transfer_same_day,
                          "label": _fmt_min(d.transfer_min),
                          "hint": f"当天转场 {d.transfer_to}，车程约 {_fmt_min(d.transfer_min)}"
                                  if d.transfer_same_day else
                                  f"次日一早动身去 {d.transfer_to}，车程约 {_fmt_min(d.transfer_min)}"}
                         if d.transfer_to else {}),
            "stay": stay_hint(d, it.days[i + 1] if i + 1 < len(it.days) else None),
            "lunch_in_idle": bool(d.lunch) and any(
                x.start_min <= 750 <= x.end_min for x in getattr(d, "idles", [])),   # 750 = 12:30
            "idles": [{
                "span": x.span, "hours": x.hours_cn, "minutes": x.minutes,
                "before": x.before,
                "lunch": d.lunch if (d.lunch and x.start_min <= 750 <= x.end_min) else "",
                "picks": [{"id": p.get("id", ""), "name": p["name"],
                           "dur": f"{p['duration_h']:g}h",
                           "ticket": p["ticket"], "km": p.get("km", 0),
                           "need_book": p.get("need_book", False)} for p in x.picks],
            } for x in getattr(d, "idles", [])],
            "visits": [{
                "name": v.spot.name, "city": v.spot.city, "district": v.spot.district,
                "lat": v.spot.lat, "lng": v.spot.lng,
                "arrive": v.arrive, "leave": v.leave, "ticket": v.spot.ticket_str,
                "need_book": v.spot.need_book, "note": v.spot.note,
                "tags": v.spot.tags, "id": v.spot.id,
                "travel_min": v.seg.minutes if v.seg else 0,
                "transport": transport_line(v.seg),
                "transit": (v.seg.transit if v.seg else None),
                "taxi_cost": (v.seg.taxi_cost if v.seg else None),
                "walk_min": (v.seg.walk_min if v.seg else None),
                "seg": ({
                    "km": v.seg.km, "minutes": v.seg.minutes,
                    "intercity": v.seg.intercity, "source": v.seg.source,
                    "transit": v.seg.transit, "taxi_cost": v.seg.taxi_cost,
                    "walk_min": v.seg.walk_min,
                } if v.seg else None),
            } for v in d.visits],
        })
    return days


def _itinerary_payload(it) -> dict:
    return {"days": _days_payload(it), "total_km": it.total_km,
            "ticket_total": it.ticket_total, "warnings": it.warnings,
            "food_budget": it.food_budget,
            "budget_total": round(budget_total(it), 1),
            "budget_overview": budget_overview(it),
            "book_spots": list(dict.fromkeys(it.book_spots)),
            # 恢复行程要用：天数归属在 days 里，节奏/预算/起始日在下面
            "pace": it.pace, "budget": it.budget, "start_date": it.start_date,
            "origin": it.origin_city,
            "origin_local": bool(getattr(it, "origin_local", False)),
            "origin_point": getattr(it, "origin_point", None),
            # 人群画像（显式/推断、依据、微调）和自动节奏标记，恢复存档时要原样带回
            "companion": getattr(it, "companion", "") or "",
            "companion_info": getattr(it, "companion_info", None) or {},
            "companion_prefs": getattr(it, "companion_prefs", None) or {},
            "companion_note": getattr(it, "companion_note", "") or "",
            "companion_auto_pace": bool(getattr(it, "companion_auto_pace", False)),
            "pace_user_set": bool(getattr(it, "pace_user_set", False))}


# 空档补位建议、恢复存档都要按 id 找回景点对象
_SPOT_BY_ID = {s.id: s for s in SPOTS}


def _out_dir() -> Path:
    """导出目录：基于项目配置定位，不依赖当前工作目录。"""
    return Path(get("OUTPUT_DIR"))


def _trip_path(trip_id: str) -> Path | None:
    """存档路径；id 不合法返回 None，挡住 ../ 这类路径穿越。"""
    if not trip_id or len(trip_id) > 24 or not trip_id.isalnum():
        return None
    return _out_dir() / "history" / f"trip_{trip_id}.json"


def _save_trip(payload: dict, trip_id: str | None = None) -> str:
    """行程落盘并返回分享 id（/trip/{id}）。

    带 trip_id 就覆盖同一份存档。加/撤景点不应该每次生成新链接，
    否则刚发到群里的分享页会永远停在旧行程上，而且 output/history
    会被一串没人会再打开的中间版本塞满。
    """
    import json
    from datetime import datetime
    hist = _out_dir() / "history"
    hist.mkdir(parents=True, exist_ok=True)
    path = _trip_path(trip_id) if trip_id else None
    if path and path.exists():
        try:
            created = json.loads(path.read_text(encoding="utf-8")).get("created", "")
        except Exception:
            created = ""
        data = {"id": trip_id, "created": created, **payload,
                "updated": datetime.now().strftime("%Y-%m-%d %H:%M")}
    else:
        # 同一秒里两次规划会撞 id：后一次直接覆盖前一次的存档，前一个人的
        # 分享链接就变成别人的行程了。撞了就补三位随机后缀。
        base = datetime.now().strftime("%Y%m%d%H%M%S")
        trip_id = base
        for _ in range(8):
            if not (hist / f"trip_{trip_id}.json").exists():
                break
            trip_id = base + "".join(secrets.choice("0123456789abcdef") for _ in range(3))
        path = hist / f"trip_{trip_id}.json"
        data = {"id": trip_id, "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
                **payload}
    _atomic_write(path, json.dumps(data, ensure_ascii=False, indent=1))
    return trip_id


def _atomic_write(path: Path, text: str) -> None:
    """先写临时文件再原子替换。

    直接 write_text 写一半进程被 Ctrl+C / 断电，留下的是半个 JSON；下次按 id
    打开就报"存档已损坏"，而分享链接还挂在那儿。同目录临时文件 + os.replace
    保证读到的要么是旧的完整版，要么是新的完整版。
    """
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_trip(trip_id: str) -> dict | None:
    import json
    path = _trip_path(trip_id)
    if not path or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _itinerary_from_payload(d: dict):
    """把存档里的 payload 还原成 Itinerary（按 id 找景点，按天数归属重建）。"""
    from gdt.planner import rebuild_itinerary
    groups: list[list] = []
    for day in d.get("days", []):
        groups.append([_SPOT_BY_ID[v["id"]] for v in day.get("visits", [])
                       if v.get("id") in _SPOT_BY_ID])
    start_date = d.get("start_date") or next(
        (day.get("date") for day in d.get("days", []) if day.get("date")), "")
    return rebuild_itinerary(groups, start_date=start_date,
                             pace=d.get("pace", "standard"),
                             budget=d.get("budget", 0) or 0,
                             food_budget=d.get("food_budget", 0) or 0,
                             origin_city=d.get("origin", "") or "",
                             origin_local=bool(d.get("origin_local", False)),
                             origin_point=d.get("origin_point") or None,
                             companion=d.get("companion", "") or "",
                             companion_info=d.get("companion_info") or {},
                             companion_prefs=d.get("companion_prefs") or {},
                             companion_note=d.get("companion_note", "") or "",
                             companion_auto_pace=bool(d.get("companion_auto_pace", False)),
                             pace_user_set=bool(d.get("pace_user_set", False)))


def _activate_trip(ag: TripAgent, trip_id: str):
    """把某份存档载回当前会话，返回 (行程, 存档内容)；失败返回 (None, None)。"""
    from gdt import report
    d = _load_trip(trip_id)
    if not d:
        return None, None
    try:
        it = _itinerary_from_payload(d)
    except ValueError:
        return None, None
    ag.ctx.itinerary = it
    ag.ctx.bundle = report.ReportBundle(itinerary=it)
    # 恢复出来的行程：起点跟着存档走，后续改节奏/日期重排不会把起点丢掉
    ag.ctx.origin_local = bool(getattr(it, "origin_local", False))
    ag.ctx.origin_city = "" if ag.ctx.origin_local else it.origin_city
    ag.ctx.origin_point = None if ag.ctx.origin_local else getattr(it, "origin_point", None)
    # 人群画像跟着存档走：显式人群优先，否则保留隐式画像 + 偏好微调
    ag.ctx.companion = getattr(it, "companion", "") or ""
    ag.ctx.companion_prefs = dict(getattr(it, "companion_prefs", None) or {})
    info = getattr(it, "companion_info", None) or {}
    if info.get("mode") == "explicit" and info.get("members"):
        ag.ctx.companion_keys = [m["key"] for m in info["members"]]
        ag.ctx.companion_explicit = True
        ag.ctx.companion_said = info.get("said", "") or ""
    else:
        ag.ctx.companion_keys, ag.ctx.companion_explicit, ag.ctx.companion_said = [], False, ""
    # 存档已有预算且未指定餐饮时，视为已经问过一次，避免载回后重复追问
    ag.ctx.dining_decided = bool(getattr(it, "food_budget", 0) > 0)
    ag.ctx.dining_asked = bool(it.budget > 0)
    ag.ctx.dining_prompt_open = False
    return it, d


@app.get("/trip/{trip_id}", response_class=HTMLResponse)
def trip_page(trip_id: str) -> HTMLResponse:
    """手机友好的只读行程分享页。"""
    d = _load_trip(trip_id)
    if not d:
        return HTMLResponse("<h3 style='text-align:center;margin-top:60px'>😵 行程不存在或已过期</h3>", status_code=404)
    parts = [f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>粤游通行程</title>
<style>
body{{font-family:"PingFang SC","Microsoft YaHei",sans-serif;background:#f6f7f9;color:#2c3e50;margin:0;padding:16px;max-width:640px;margin:0 auto}}
.hd{{background:linear-gradient(120deg,#e74c3c,#f39c12);color:#fff;border-radius:14px;padding:14px 18px;margin-bottom:14px}}
.hd b{{font-size:18px}} .hd div{{font-size:12.5px;opacity:.92;margin-top:4px}}
.day{{background:#fff;border-radius:12px;padding:12px 14px;margin-bottom:12px;box-shadow:0 1px 3px rgba(0,0,0,.05)}}
.day h3{{font-size:14.5px;color:#e74c3c;margin:0 0 8px}}
.v{{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px dashed #f0f0f0;font-size:13.5px}}
.v:last-child{{border:0}} .tm{{color:#8a94a0;font-size:12px;min-width:96px}}
.tk{{color:#e67e22;font-size:12px}} .bk{{background:#f39c12;color:#fff;border-radius:8px;padding:0 6px;font-size:11px;margin-left:4px}}
.meal{{font-size:12.5px;color:#7a5c00;background:#fff7e6;border-radius:8px;padding:6px 10px;margin-top:6px}}
.stay{{font-size:12.5px;color:#1a5fb4;background:#eef6fd;border-radius:8px;padding:6px 10px;margin-top:6px}}
.idle{{font-size:12.5px;color:#5b6b7c;background:#f0f3f7;border-left:3px solid #b8c4d0;border-radius:0 8px 8px 0;padding:7px 10px;margin:7px 0}}
.warn{{font-size:12.5px;color:#992;background:#fdeff2;border-radius:8px;padding:6px 10px;margin:6px 0}}
img{{width:100%;height:150px;object-fit:cover;border-radius:10px;margin:6px 0}}
footer{{text-align:center;color:#aaa;font-size:11px;margin:16px 0}}
</style></head><body>
<div class="hd"><b>🌏 粤游通 · 行程单</b><div>{d['created']} 生成 · {len(d['days'])} 天 · 约 {d['total_km']:g} km · 门票约 ¥{d['ticket_total']:g}/人</div></div>"""]
    for day in d["days"]:
        date_tag = f"{day.get('date_label','')} · " if day.get("date_label") else ""
        parts.append(f"<div class='day'><h3>第 {day['index']} 天（{date_tag}{day['start']}-{day['end']} · {'→'.join(day['cities'])}）</h3>")
        for v in day["visits"]:
            for x in [i for i in day.get("idles", []) if i.get("before") == v["name"]]:
                picks = x.get("picks") or []
                if day.get("pace") == "relaxed":
                    tip = "自由活动/午餐休息/附近歇脚"
                else:
                    tip = ("想填满就加：" + "、".join(f"{p['name']}（{p['dur']}·{p['ticket']}）" for p in picks)) if picks else "适合逛街/休息"
                parts.append(f"<div class='idle'>⏳ {x['span']} 空档 {x['hours']}"
                             + (f"<div style='font-size:12px;color:#a0640a;margin-top:3px'>🍜 午饭就在这段里解决：{x['lunch']}</div>" if x.get("lunch") else "")
                             + f"<div style='font-size:12px;color:#2c6e49;margin-top:3px'>{tip}</div></div>")
            bk = "<span class='bk'>需订票</span>" if v.get("need_book") else ""
            parts.append(f"<div class='v'><span class='tm'>{v['arrive']}-{v['leave']}</span>"
                         f"<span style='flex:1;padding:0 8px'>{v['name']}（{v['city']}）{bk}<br>"
                         f"<span class='tk'>{v['ticket']}</span></span></div>")
            if v.get("note"):
                parts.append(f"<div style='font-size:11.5px;color:#8a94a0;margin:-4px 0 4px 104px'>{v['note']}</div>")
        if day.get("lunch") and not day.get("lunch_in_idle"):
            parts.append(f"<div class='meal'>🍜 {day['lunch']}</div>")
        if day.get("dinner"):
            parts.append(f"<div class='meal'>🍚 {day['dinner']}</div>")
        if (day.get("stay") or {}).get("text"):
            parts.append(f"<div class='stay'>🏨 {day['stay']['text']}</div>")
        parts.append("</div>")
    if d.get("book_spots"):
        parts.append("<div class='warn'>🎫 需订票/预约：" + "、".join(d["book_spots"]) + "</div>")
    for w in d.get("warnings", []):
        parts.append(f"<div class='warn'>{w}</div>")
    from gdt.report import packing_from_tags
    tags = {t for day in d["days"] for v in day["visits"] for t in v.get("tags", [])}
    parts.append("<div class='day'><h3>🎒 出行清单</h3><div style='font-size:13px;line-height:1.9'>" +
                 "　".join(f"☐ {x}" for x in packing_from_tags(tags)) + "</div></div>")
    parts.append("<footer>由“粤游通”Agent 生成 · 价格为参考价以平台为准</footer></body></html>")
    return HTMLResponse("".join(parts))


@app.post("/api/plan")
def api_plan(req: PlanReq, request: Request) -> dict:
    """规划行程：返回结构化数据（地图打点/连线 + 行程卡 + 逐日天气）。"""
    ag = _session_agent(request)
    with ag.lock:
        before = ag.ctx.itinerary
        # 起点必须先确认过（用户说了 / 之前问过 / 明说就在当地），没确认就先问，不静默假定
        origin = (req.origin or "").strip() or ag.ctx.origin_city
        if req.origin_local or (ag.ctx.origin_local and not origin):
            ag.ctx.origin_local, origin = True, ""
            ag.ctx.origin_point = None
        elif origin:
            ag.ctx.origin_local = False
            if isinstance(req.origin_point, dict) and req.origin_point.get("city") == origin:
                ag.ctx.origin_point = req.origin_point
            elif req.origin and req.origin != ag.ctx.origin_city:
                ag.ctx.origin_point = None
        if not origin and not ag.ctx.origin_local:
            from gdt.agent import _ask_origin
            return {"ok": False, "message": _ask_origin(
                ag.ctx, {"spots": " ".join(req.spots), "days": req.days,
                         "date": req.date or "", "pace": req.pace, "budget": 0.0})}
        reply = tool_plan_trip(ag.ctx, " ".join(req.spots), req.days, req.date or "", req.pace,
                               origin=origin)
        it = ag.ctx.itinerary
        # 没匹配到景点时 ctx 里还留着上一条行程，直接回 payload 会让界面
        # 一边显示"没找到景点"一边继续展示旧行程，还多存一份重复存档。
        if not it or it is before:
            return {"ok": False, "message": reply}
        payload = _itinerary_payload(it)
        tid = _save_trip(payload, req.trip_id)
    return {"ok": True, "message": reply, "trip_id": tid, "trip_url": f"/trip/{tid}", **payload}


@app.get("/api/trip/{trip_id}")
def api_trip_load(trip_id: str, request: Request) -> dict:
    """按 id 把某次行程载回当前会话 —— 刷新页面、换标签页、换设备都能接着改。"""
    ag = _session_agent(request)
    with ag.lock:
        it, d = _activate_trip(ag, trip_id)
        if not it:
            return {"ok": False, "message": "这份行程存档不存在或已损坏"}
        # 返回重新算出来的数据，别回放存档里的派生字段：
        # 天气、车程这些都是有时效的，存档里那份可能是几天前查失败时留下的
        payload = _itinerary_payload(it)
    return {"ok": True, "trip_id": trip_id, "trip_url": f"/trip/{trip_id}",
            "created": d.get("created", ""), **payload}


def _current_itinerary(ag: TripAgent, trip_id: str | None):
    """取要改的那条行程：带 trip_id 就以存档为准，否则用会话里的。

    存档优先是为了多标签页：两个标签各看一条行程时，按存档走才不会把
    A 标签点的按钮改到 B 标签的行程上。
    """
    if trip_id:
        it, _ = _activate_trip(ag, trip_id)
        return it, trip_id
    return ag.ctx.itinerary, None


@app.post("/api/add_spot")
def api_add_spot(req: AddSpotReq, request: Request) -> dict:
    """空档补位：把推荐景点直接加进指定某天，只重排那一天。"""
    from gdt import report
    from gdt.planner import insert_spot
    ag = _session_agent(request)
    with ag.lock:
        it, trip_id = _current_itinerary(ag, req.trip_id)
        if not it or not it.days:
            return {"ok": False, "message": "还没有行程，先在左侧发起一次规划"}
        spot = _SPOT_BY_ID.get(req.spot_id)
        if not spot:
            return {"ok": False, "message": "没找到这个景点，可能已下线"}
        try:
            it, msg = insert_spot(it, req.day, spot)
        except ValueError as e:
            return {"ok": False, "message": str(e)}
        from gdt import companion as _comp
        if _comp.refresh(it):        # 加景点后重算隐式画像（显式人群不受影响）
            msg += f"\n{it.companion_note}" if it.companion_note else ""
        ag.ctx.itinerary = it
        ag.ctx.bundle = report.ReportBundle(itinerary=it)   # 导出行程书跟着同步
        payload = _itinerary_payload(it)
        tid = _save_trip(payload, trip_id)
    return {"ok": True, "message": msg, "trip_id": tid, "trip_url": f"/trip/{tid}",
            **payload}


@app.post("/api/remove_spot")
def api_remove_spot(req: RemoveSpotReq, request: Request) -> dict:
    """把某个景点从行程里撤掉（加错了的退路），只重算时间轴。"""
    from gdt import report
    from gdt.planner import remove_spot
    ag = _session_agent(request)
    with ag.lock:
        it, trip_id = _current_itinerary(ag, req.trip_id)
        if not it or not it.days:
            return {"ok": False, "message": "还没有行程，先在左侧发起一次规划"}
        try:
            it, msg = remove_spot(it, req.day, req.spot_id)
        except ValueError as e:
            return {"ok": False, "message": str(e)}
        ag.ctx.itinerary = it
        ag.ctx.bundle = report.ReportBundle(itinerary=it)
        payload = _itinerary_payload(it)
        tid = _save_trip(payload, trip_id)
    return {"ok": True, "message": msg, "trip_id": tid, "trip_url": f"/trip/{tid}",
            **payload}


@app.post("/api/options")
def api_options(req: OptionsReq, request: Request) -> dict:
    """智能方案：从一句话意图生成 2-3 套成型路线（含结构化数据）。"""
    import re
    from gdt.agent import extract_location, extract_tags
    from gdt.planner import plan_options
    t = req.text.strip()
    dm = re.search(r"(\d+)\s*[日天]游", t) or re.search(r"([一两二三四五])\s*[日天]游", t)
    days = 1
    if dm:
        s = dm.group(1)
        days = int(s) if s.isdigit() else {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}.get(s, 1)
    d8 = re.search(r"(\d{4}-\d{2}-\d{2})", t)
    bm = re.search(r"预算\s*(\d+)", t)
    loc = extract_location(t)
    tags = extract_tags(t)
    if not loc:
        return {"ok": False, "message": "没认出地点。试试：三水区一日游 漂流 爬山 预算300"}
    opts = plan_options(loc, tags, days=days, start_date=d8.group(1) if d8 else None,
                        budget=float(bm.group(1)) if bm else 0.0)
    if not opts:
        return {"ok": False, "message": f"在“{loc}”没找到能成行的组合，换个区县试试？"}
    ag = _session_agent(request)
    with ag.lock:
        ag.ctx.options = opts
    return {"ok": True, "location": loc, "days": days,
            "options": [{"letter": lt, "desc": desc, **_itinerary_payload(it)}
                        for lt, desc, it in opts]}


@app.post("/api/adopt")
def api_adopt(req: AdoptReq, request: Request) -> dict:
    """采用某个方案，返回该方案的结构化行程。"""
    from gdt.agent import tool_adopt_option
    ag = _session_agent(request)
    with ag.lock:
        reply = tool_adopt_option(ag.ctx, req.letter)
        if not ag.ctx.itinerary:
            return {"ok": False, "message": reply}
        payload = _itinerary_payload(ag.ctx.itinerary)
        tid = _save_trip(payload)
    return {"ok": True, "message": reply, "trip_id": tid,
            "trip_url": f"/trip/{tid}", **payload}


def _plan_event(ag: TripAgent, trip_id: str | None) -> dict:
    """行程被工具改过之后要发给前端的东西：最新数据 + 存档 id。"""
    it = ag.ctx.itinerary
    if not it:
        return {}
    payload = _itinerary_payload(it)
    tid = _save_trip(payload, trip_id)
    return {"trip_id": tid, "trip_url": f"/trip/{tid}", **payload}


def _export_files(text: str, last_export) -> list[dict]:
    """导出文件按钮：以本次实际写出的 md/html/pdf 为准，兜底按文字里的文件名找。"""
    out = _out_dir()
    files: list[dict] = []
    seen: set[str] = set()

    def _add_file(name: str) -> None:
        if name in seen or not (out / name).is_file():
            return
        kind = name.rsplit(".", 1)[-1].lower()
        if kind not in ("pdf", "html", "md"):
            return
        seen.add(name)
        files.append({"kind": kind, "path": name, "url": f"/api/file?path={quote(name)}"})

    exported = last_export if isinstance(last_export, (tuple, list)) else ()
    for p in exported:
        if p:
            _add_file(Path(str(p)).name)
    if not files:
        # 调用方替身只回文字（或 last_export 缺失）时按文字里的导出文件名找，
        # 只认导出目录里真实存在的文件，别把对话里随口提到的路径也变成链接。
        for m in re.finditer(r"([^\\/\s，。）\"']+\.(?:pdf|html|md))", text or ""):
            _add_file(m.group(1))
    # pdf 排前面，用户最想要的就是它
    files.sort(key=lambda f: {"pdf": 0, "html": 1, "md": 2}.get(f["kind"], 3))
    return files


_URL_IN_TEXT = re.compile(r"https?://[^\s，。；、）】\"'>]+")


def _strip_local_paths(text: str) -> str:
    """正文里的本地导出路径只留文件名；http(s):// 链接一律不动。

    以前的 re.sub 会把 https://you.ctrip.com/tickets/107540.html 里的
    /tickets/107540.html 当成目录+文件名剥掉，整条携程比价链接变成
    “https:/107540.html”。先把 URL 占位保护起来，只清理本地盘符/目录路径。
    """
    keep: list[str] = []

    def _stash(m):
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    t = _URL_IN_TEXT.sub(_stash, text or "")
    t = re.sub(r"(?:[A-Za-z]:)?[\\/](?:[^\\/\s：]+[\\/])*([^\\/\s：]+\.(?:pdf|html|md))",
               r"\1", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], t)


@app.post("/api/chat")
def api_chat(req: ChatReq, request: Request) -> dict:
    ag = _session_agent(request)
    with ag.lock:
        if req.trip_id:
            # 带着存档 id 来的对话先认领那条行程，否则服务重启后第一句
            # "把某某加到第二天"会发现会话里没有行程，白绕一圈模型
            _current_itinerary(ag, req.trip_id)
        rev_before = ag.ctx.rev
        exp_before = getattr(ag.ctx, "last_export", None)
        reply = ag.handle(req.text)
        out = {"reply": reply}
        if ag.ctx.rev != rev_before:
            # 对话把行程改了（加/撤景点、规划），一并把新行程回给前端
            plan = _plan_event(ag, req.trip_id)
            if plan:
                out["plan"] = plan
        last_export = getattr(ag.ctx, "last_export", None)
        if last_export and last_export != exp_before:
            # 聊天里说了“导出”：和 /api/export 一样给文件直开按钮 + 后台补 PDF
            out["reply"] = _strip_local_paths(reply)
            out["files"] = _export_files(out["reply"], last_export)
            job = ""
            bundle = getattr(ag.ctx, "bundle", None)
            if bundle is not None and len(last_export) > 1 and len(last_export) < 3:
                job = _start_pdf_job(getattr(request.state, "sid", ""), bundle, str(last_export[1]))
            out["pdf_job"] = job
    return out


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatReq, request: Request):
    """SSE 流式对话：event data: {"type":"status"/"text"/"plan","..."}"""
    import json as _json

    ag = _session_agent(request)
    with ag.lock:
        if req.trip_id:
            _current_itinerary(ag, req.trip_id)   # 同上：先认领存档再动嘴

    def gen():
        exp_before = getattr(ag.ctx, "last_export", None)
        try:
            for kind, payload in ag.handle_stream(req.text):
                if kind == "status":
                    yield f'data: {_json.dumps({"type": "status", "text": payload}, ensure_ascii=False)}\n\n'
                elif kind == "text":
                    yield f'data: {_json.dumps({"type": "text", "delta": payload}, ensure_ascii=False)}\n\n'
                elif kind == "thinking":
                    yield f'data: {_json.dumps({"type": "thinking", "delta": payload}, ensure_ascii=False)}\n\n'
                elif kind == "plan":
                    ev = _plan_event(ag, req.trip_id)
                    if ev:
                        yield f'data: {_json.dumps({"type": "plan", **ev}, ensure_ascii=False)}\n\n'
        except Exception as e:
            yield f'data: {_json.dumps({"type": "text", "delta": f"(流式异常:{e})"}, ensure_ascii=False)}\n\n'
        # 这轮对话里导出过行程书：补一条 files 事件，前端在文本末尾挂直开按钮、等 PDF
        last_export = getattr(ag.ctx, "last_export", None)
        if last_export and last_export != exp_before:
            files = _export_files("", last_export)
            job = ""
            bundle = getattr(ag.ctx, "bundle", None)
            if bundle is not None and len(last_export) > 1 and len(last_export) < 3:
                sid = getattr(request.state, "sid", "") or request.cookies.get("sid", "")
                job = _start_pdf_job(sid, bundle, str(last_export[1]))
            yield f'data: {_json.dumps({"type": "files", "files": files, "pdf_job": job}, ensure_ascii=False)}\n\n'
        yield f'data: {_json.dumps({"type": "done"}, ensure_ascii=False)}\n\n'

    from fastapi.responses import StreamingResponse
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/weather")
def api_weather(req: WeatherReq) -> dict:
    return {"text": city_weather(req.city, req.date)}


@app.post("/api/trains")
def api_trains(req: TrainsReq) -> dict:
    return {"text": query_trains(req.from_city, req.to_city, req.date)}


@app.post("/api/hotels")
def api_hotels(req: HotelsReq, request: Request) -> dict:
    from gdt.agent import tool_hotels
    return {"text": tool_hotels(_session_agent(request).ctx, req.city)}


@app.post("/api/export")
def api_export(request: Request) -> dict:
    """导出行程书：md/html 立刻给，PDF 丢后台，好了由 /api/export/pdf 推回来。

    以前整条链路同步等 PDF（打印 1~3 秒，冷启动还要拉浏览器 3 秒+），用户点了
    按钮只看见"正在导出…"干等；PDF 一失败连 md/html 都拿不到。
    """
    from gdt.agent import tool_export_report
    if not _token_ok(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    ag = _session_agent(request)
    # 导出会读整条行程（还要写文件），别和同一标签的加/撤景点并行跑
    with ag.lock:
        text = tool_export_report(ag.ctx, with_pdf=False)
        bundle = ag.ctx.bundle
        md_html = ag.ctx.last_export        # (md, html)
    # 文件按钮以本次导出实际写出的文件为准（last_export 里的 md/html），
    # 回复文字使用文本版行程书，文件列表直接从 ctx.last_export 构造。
    files = _export_files(text, md_html)
    # 正文里若还残留本地绝对路径，只留文件名（按钮已经给了）；URL 不动
    text = _strip_local_paths(text)
    job = ""
    if bundle is not None and md_html and len(md_html) > 1:
        job = _start_pdf_job(getattr(request.state, "sid", ""), bundle, str(md_html[1]))
    return {"text": text, "files": files, "pdf_job": job}


@app.get("/api/export/pdf")
def api_export_pdf(request: Request, job: str = "") -> Response:
    """长连接等 PDF：好了发一条 data，90 秒还没好就告诉前端别等了。"""
    from fastapi.responses import StreamingResponse

    if not _token_ok(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    sid = getattr(request.state, "sid", "") or request.cookies.get("sid", "")
    with _EXPORT_LOCK:
        j = _EXPORT_JOBS.get(job)
    # 任务号本身是随机的，但还是认一下会话：别的标签页不该看到别人的 PDF
    if not j or (j["sid"] and j["sid"] != sid):
        return JSONResponse({"error": "no such job"}, status_code=404)

    async def gen():
        deadline = time.time() + 90
        while not j["done"]:
            if time.time() > deadline:
                yield 'data: {"type":"error","error":"PDF 超过 90 秒还没打完，先下载网页版吧"}\n\n'
                return
            yield ": ping\n\n"                 # 注释帧：只保活，前端不会当结果
            await asyncio.sleep(0.5)
        payload = ({"type": "pdf", "files": j["files"]} if j["files"]
                   else {"type": "error", "error": j["error"] or "PDF 没生成出来"})
        yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/file")
def api_file(request: Request, path: str):
    """把导出的行程书发回浏览器。只放行导出目录里的文件，挡掉任意文件读取。"""
    if not _token_ok(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    root = _out_dir().resolve()
    target = (root / Path(path).name).resolve()
    if target.parent != root:
        return Response(status_code=403)
    if not target.is_file():
        return Response(status_code=404)
    media = {"pdf": "application/pdf", "html": "text/html; charset=utf-8",
             "md": "text/plain; charset=utf-8"}.get(target.suffix.lstrip("."), "application/octet-stream")
    return FileResponse(target, media_type=media)


@app.post("/api/kb")
def api_kb(req: KBReq) -> dict:
    if req.spots:
        return {"text": build_kb(req.spots)}
    if req.question:
        return {"text": kb_answer(req.question, req.spot)}
    return {"text": kb_stats()}


@app.get("/api/spot_images")
def api_spot_images(id: str, count: int = 3) -> dict:
    spot = next((s for s in SPOTS if s.id == id), None) or match_spot(id)[0]
    if not spot:
        return {"images": []}
    # 走代理地址，避免第三方图源防盗链/CORS。图源 URL 自带 & 参数，必须编码，
    # 否则 ?url= 只截到第一个 & 之前，代理拿到的地址是残的。
    from urllib.parse import quote
    return {"images": [
        {"thumb": f"/api/img?url={quote(i['thumb'], safe='')}",
         "full": f"/api/img?url={quote(i['full'], safe='')}"}
        for i in spot_images(spot, count)]}


_ROUTE_MAX_POINTS = 12      # 一天最多 11 段，再多就是滥用而不是行程


@app.get("/api/route_geometry")
def api_route_geometry(pts: str) -> dict:
    """真实驾车路径折线（GCJ02）。pts="lat,lng;lat,lng;..."（WGS84，按游览顺序）。

    返回 {ok, paths:[[[lat,lng],...], ...], source:"amap"}；失败 ok=false（前端回退直线）。
    """
    from gdt.geo import amap_driving_polyline
    points = []
    for pair in (pts or "").split(";"):
        if "," in pair:
            a, b = pair.split(",")[:2]
            try:
                points.append((float(a), float(b)))
            except ValueError:
                pass
    if len(points) < 2:
        return {"ok": False, "paths": []}
    # 这个接口每段都要打一次高德，段数不设上限等于给别人一个免费刷配额、
    # 把线程池占满的入口（一条 60 点的请求就是 59 次外部调用）。真实行程一天
    # 十几个景点已经到顶，超了就前端退回虚线，别硬算。
    if len(points) > _ROUTE_MAX_POINTS:
        return {"ok": False, "paths": [], "message": f"点数超过 {_ROUTE_MAX_POINTS}，改用直线示意"}
    # 几段路彼此独立，串行发等于把 8 秒的高德超时乘以段数；并发拉，地图不用干等
    segs = list(zip(points, points[1:]))
    with ThreadPoolExecutor(max_workers=min(4, len(segs))) as ex:
        paths = list(ex.map(lambda p: amap_driving_polyline(p[0][0], p[0][1], p[1][0], p[1][1]),
                            segs))
    ok = any(paths)
    return {"ok": ok, "paths": paths, "source": "amap" if ok else "none"}


@app.get("/api/lan")
def api_lan(request: Request) -> dict:
    """局域网访问地址（供“手机访问”按钮展示）。

    端口从当前请求取：`main.py web --port 8011` 是支持的，原来这里写死 8000，
    换端口启动后二维码还指向 8000，扫了打不开。
    """
    from gdt.net import lan_ip
    ip = lan_ip()
    port = request.url.port or 8000
    return {"lan_ip": ip, "url": f"http://{ip}:{port}"}


@app.get("/api/qr")
def api_qr(url: str):
    """生成二维码 SVG（用于手机扫码访问）。"""
    try:
        import qrcode
        import qrcode.image.svg
        img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage)
        import io
        buf = io.BytesIO()
        img.save(buf)
        return Response(content=buf.getvalue(), media_type="image/svg+xml")
    except ImportError:
        return JSONResponse({"error": "pip install qrcode"}, status_code=501)


_IMG_MAX_BYTES = 8 * 1024 * 1024
_IMG_PORTS = {80, 443, 8080}
_IMG_PLACEHOLDER = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000a49444154789c6300010000050001"
    "0d0a2db40000000049454e44ae426082")


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return ip.is_global and not ip.is_multicast


def _public_image_url(url: str) -> bool:
    """只放行指向公网 http(s) 的图片地址。

    这个代理是给前端取第三方图片用的，但它等于一台开放的转发器：不设防的话
    `?url=http://127.0.0.1:8000/api/...`、`http://169.254.169.254/...`（云主机
    元数据）都能从这里被读出来。域名解析到的每个 IP 都必须是公网地址，端口也
    只留常见的那几个。
    """
    try:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        if p.port and p.port not in _IMG_PORTS:
            return False
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except (OSError, ValueError):
        return False
    addrs = [info[4][0] for info in infos]
    return bool(addrs) and all(_is_public_ip(a) for a in addrs)


def _peer_ip(resp) -> str | None:
    """这次响应实际连到哪个 IP；取不到就返回 None。"""
    for getter in (
        lambda: resp.raw._connection.sock.getpeername()[0],      # urllib3 2.x
        lambda: resp.raw._fp.fp.raw._sock.getpeername()[0],      # urllib3 1.x
        lambda: resp.raw._fp.fp._sock.getpeername()[0],
    ):
        try:
            return getter()
        except Exception:
            continue
    return None


@app.get("/api/img")
def api_img(url: str) -> Response:
    """图片代理：只放行公网 http(s) 图片，规避前端直连防盗链。"""
    for _hop in range(3):           # 最多跟三次跳转，每一跳都重新过一遍白名单
        if not _public_image_url(url):
            return Response(status_code=400)
        try:
            r = requests.get(url, timeout=12, allow_redirects=False,
                             headers={"User-Agent": "Mozilla/5.0", "Referer": ""},
                             stream=True)
        except Exception:
            break
        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
            url = requests.compat.urljoin(url, r.headers["Location"])
            r.close()
            continue
        ctype = r.headers.get("Content-Type", "")
        try:
            size = int(r.headers.get("Content-Length") or 0)
        except ValueError:
            size = 0
        # 白名单查的是"解析出来的地址"，真正连的是"第二次解析出来的地址"；
        # 恶意域名可以让第一次回公网、第二次回 127.0.0.1（DNS 重绑定）。
        # 连上之后再核一次对端 IP。走代理时对端是代理本身（可能是内网地址），
        # 目标地址已由白名单验过，这一项跳过。
        try:
            proxied = bool(requests.utils.get_environ_proxies(url))
        except Exception:
            proxied = False
        peer = None if proxied else _peer_ip(r)
        if peer and not _is_public_ip(peer):
            r.close()
            return Response(status_code=400)
        if r.status_code == 200 and ctype.startswith("image/") and size <= _IMG_MAX_BYTES:
            body = b""
            for chunk in r.iter_content(64 * 1024):
                body += chunk
                if len(body) > _IMG_MAX_BYTES:      # 没写 Content-Length 的大文件也挡住
                    body = b""
                    break
            r.close()
            if body:
                return Response(content=body, media_type=ctype,
                                headers={"Cache-Control": "public, max-age=86400"})
        else:
            r.close()
        break
    # 1x1 透明像素兜底，避免前端 broken image
    return Response(content=_IMG_PLACEHOLDER, media_type="image/png")
