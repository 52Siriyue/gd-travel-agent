# 12306 车次余票查询与站点解析
"""12306 高铁/火车查询：余票车次查询 + 智能降级。

- 车站码表从 12306 官方 station_name.js 拉取并缓存（kb/stations.json）；
- 余票查询走 kyfw.12306.cn leftTicket 接口（先请求 init 页拿 Cookie）；
- 接口风控/失败时降级为“12306 查询页深链 + 说明”。
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from urllib.parse import quote

import requests

from .config import PROJECT_ROOT

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
STATION_CACHE = PROJECT_ROOT / "kb" / "stations.json"

# 一趟查询的总时间预算。站点组合 × 4 条接口路径，全试一遍最坏能拖到几十秒；
# 聊天里等半分钟没人受得了，超预算就按"查不到"降级。
_SEARCH_BUDGET_S = 12.0

# 码表的进程内镜像（路径 + mtime 一致才复用）
_STATIONS: dict[str, str] = {}
_STATIONS_MTIME: int | None = None

# 城市 → 优先车站（高铁优先，取到码表后按序尝试）
CITY_STATIONS: dict[str, list[str]] = {
    "广州": ["广州南", "广州", "广州东"], "深圳": ["深圳北", "深圳", "福田"],
    "珠海": ["珠海", "珠海北"], "汕头": ["汕头", "潮汕"], "佛山": ["佛山西", "佛山"],
    "韶关": ["韶关", "韶关南"], "湛江": ["湛江西", "湛江"], "肇庆": ["肇庆东", "肇庆"],
    "江门": ["江门", "新会"], "茂名": ["茂名", "茂名南"], "惠州": ["惠州南", "惠州"],
    "梅州": ["梅州西", "梅州"], "汕尾": ["汕尾"], "河源": ["河源东", "河源"],
    "阳江": ["阳江"], "清远": ["清远"], "东莞": ["虎门", "东莞南", "东莞"],
    "中山": ["中山北", "中山"], "潮州": ["潮汕"], "揭阳": ["潮汕", "揭阳"],
    "云浮": ["云浮东"],
}


def load_stations(refresh: bool = False) -> dict[str, str]:
    """站名 → 电报码。拉取官方 station_name.js，缓存本地。

    码表 60 多 KB、上百个站，每次查车次都重新读盘解码没必要；文件没变就复用
    进程内那份。
    """
    global _STATIONS, _STATIONS_MTIME
    if STATION_CACHE.exists() and not refresh:
        try:
            mtime = STATION_CACHE.stat().st_mtime_ns
            if _STATIONS and _STATIONS_MTIME == mtime:
                return _STATIONS
            table = json.loads(STATION_CACHE.read_text(encoding="utf-8"))
            if isinstance(table, dict) and table:
                _STATIONS, _STATIONS_MTIME = table, mtime
                return table
        except Exception:
            pass
    try:
        r = requests.get("https://kyfw.12306.cn/otn/resources/js/framework/station_name.js",
                         headers=UA, timeout=12)
        r.raise_for_status()
        # 格式: @bjb|北京北|VAP|beijingbei|bjb|0|...
        table = {}
        for m in re.finditer(r"@[a-z]+\|([^|]+)\|([A-Z]+)\|", r.text):
            table[m.group(1)] = m.group(2)
        if len(table) > 100:
            STATION_CACHE.parent.mkdir(parents=True, exist_ok=True)
            STATION_CACHE.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
            _STATIONS, _STATIONS_MTIME = table, STATION_CACHE.stat().st_mtime_ns
            return table
    except Exception:
        pass
    return {}


def _station_codes(city: str, table: dict[str, str]) -> list[tuple[str, str]]:
    """城市 → [(站名, 码), ...]（含 CITY_STATIONS 优先序 + 前缀兜底）。"""
    prefs = CITY_STATIONS.get(city, [])
    out = [(n, table[n]) for n in prefs if n in table]
    if not out:
        out = [(n, c) for n, c in table.items() if n.startswith(city)][:3]
    return out


def _parse_train(row: str, want_to: str, rev: dict[str, str]) -> dict | None:
    f = row.split("|")
    if len(f) < 12 or not f[3]:
        return None
    # 12306 会把"途经该站、但终点在更远处"的车次一并返回，那条的到达时刻是
    # 更远那站的。不按到站码卡一下，广州→潮州会混进终点在潮阳的车，还带错时间。
    if f[7] != want_to:
        return None
    return {
        "code": f[3],                 # 车次 G/S/K...
        "from_station": rev.get(f[6], f[6]),
        "to_station": rev.get(f[7], f[7]),
        "depart": f[8], "arrive": f[9],
        "duration": f[10],
        "second_class": f[30] if len(f) > 30 else "-",   # 二等座 余票信息
        "first_class": f[31] if len(f) > 31 else "-",
    }


def _search(sess: requests.Session, froms: list[tuple[str, str]],
            tos: list[tuple[str, str]], date: str,
            rev: dict[str, str], budget_s: float = _SEARCH_BUDGET_S) -> list[dict] | None:
    """按站名优先序试一遍，返回第一组有车的车次列表。

    站点组合是笛卡尔积（广州 3 站 × 潮州 1 站 = 3 组），再乘 4 条接口路径；
    12306 风控时每条都卡超时，不设预算最坏能拖几十秒。
    """
    deadline = time.monotonic() + budget_s
    fails = 0   # 连续异常计数：一直超时说明被风控了，再试也是白等
    for _fn, fc in froms:
        for _tn, tc in tos:
            if fc == tc:    # 同站到同站：潮州↔揭阳共用潮汕站时就是这种组合，纯浪费
                continue
            for path in ("query", "queryZ", "queryG", "queryU"):
                if time.monotonic() > deadline:
                    return None
                try:
                    r = sess.get(
                        f"https://kyfw.12306.cn/otn/leftTicket/{path}",
                        params={"leftTicketDTO.train_date": date,
                                "leftTicketDTO.from_station": fc,
                                "leftTicketDTO.to_station": tc,
                                "purpose_codes": "ADULT"},
                        timeout=(4, 8))
                    data = r.json().get("data") or {}
                    rows = data.get("result") or []
                    fails = 0
                    trains = [t for t in (_parse_train(x, tc, rev) for x in rows) if t]
                    # 同一车次可能因经停多个站重复出现，按车次+发车时刻去重
                    uniq: dict[tuple[str, str], dict] = {}
                    for t in trains:
                        uniq.setdefault((t["code"], t["depart"]), t)
                    trains = sorted(uniq.values(), key=lambda t: t["depart"])
                    if trains:
                        return trains
                except Exception:
                    fails += 1
                    if fails >= 3:
                        return None
                    continue
    return None


def _norm_city(name: str) -> str:
    """“广州市”和“广州”是同一个地方，别让它们走成两个城市。"""
    s = (name or "").strip()
    if len(s) > 1 and s.endswith("市"):
        s = s[:-1]
    return s


def query_trains(from_city: str, to_city: str, date: str | None = None,
                 top: int = 6) -> str:
    """查询两城之间的车次（含降级兜底），返回可读文本。"""
    now = datetime.now()
    date = date or (now + timedelta(days=1)).strftime("%Y-%m-%d")
    from_city, to_city = _norm_city(from_city), _norm_city(to_city)
    if not from_city or not to_city:
        return "要查哪两座城市之间的车次？例如：广州 到 潮州 的高铁"
    # 同城查询会遍历 3 站 × 3 站组合且多为无效，先过滤同站与同城组合。
    if from_city == to_city:
        return (f"🚄 {from_city} → {from_city}：同城不用坐火车，地铁/城际公交更快。\n"
                f"  想走市内路线就告诉我景点名，例如“{from_city}塔怎么去”。")
    try:
        day = datetime.strptime(date, "%Y-%m-%d").date()
    except ValueError:
        return f"日期“{date}”看不懂，请用 2024-12-05 这种格式，或直接说“明天”。"
    if day < now.date():
        return f"🚄 {date} 已经过去了，查不了余票；说个今天或之后的日期吧。"
    table = load_stations()
    if not table:
        return _fallback(from_city, to_city, date, "站名码表拉取失败")
    rev = {v: k for k, v in table.items()}
    froms, tos = _station_codes(from_city, table), _station_codes(to_city, table)
    if not froms or not tos:
        return _fallback(from_city, to_city, date, "找不到城市的车站码")
    # 潮州↔揭阳 这种：两地共用潮汕站，站码完全重叠，问了也是自己到自己
    if {c for _, c in froms} == {c for _, c in tos}:
        station = "、".join(n for n, _ in froms)
        return (f"🚄 {from_city} → {to_city}：两地共用{station}站，坐火车原地打转，"
                f"直接打车/城际即可。")
    sess = requests.Session()
    sess.headers.update(UA)
    try:  # 预热 Cookie
        sess.get("https://kyfw.12306.cn/otn/leftTicket/init?linktypeid=dc", timeout=(4, 8))
    except Exception:
        pass
    trains = _search(sess, froms, tos, date, rev)
    if not trains:
        return _fallback(from_city, to_city, date, "余票接口暂不可用（常见风控）")
    # 晚上问"今天还有几点的车"时，列表里全是已经开走的班次，等于没用。
    # 全开走了就问明天，并在标题上说清楚换了一天。
    note = ""
    if date == now.strftime("%Y-%m-%d"):
        hhmm = now.strftime("%H:%M")
        alive = [t for t in trains if t["depart"] > hhmm]
        if alive:
            trains = alive
        else:
            nxt = (now + timedelta(days=1)).strftime("%Y-%m-%d")
            nxt_trains = _search(sess, froms, tos, nxt, rev)
            if nxt_trains:
                trains = nxt_trains
                date = nxt
                note = "今天的班次已经全部开出，下面是明天的："
    return _format(from_city, to_city, date, trains, note=note, top=top)


def _fmt_dur(hhmm: str) -> str:
    """12306 的历时是 02:07，写成人话。"""
    m = re.match(r"^(\d{1,2}):(\d{2})$", (hhmm or "").strip())
    if not m:
        return hhmm or "-"
    h, mm = int(m.group(1)), int(m.group(2))
    return f"{h}小时{mm}分" if h else f"{mm}分"


def _ticket(v: str) -> str:
    """余票字段：'有' 有票，'无' 售完，数字 剩余张数。"""
    v = (v or "").strip()
    if v in ("有", "无"):
        return v + "票"
    if v.isdigit():
        return f"剩{v}张"
    return "未开售" if v in ("*", "") else v


def _format(fn: str, tn: str, date: str, trains: list[dict], note: str = "",
            top: int | None = None) -> str:
    shown = trains if top is None else trains[:max(1, top)]
    total = len(trains)
    head = f"🚄 {date} {fn} → {tn} 车次（共 {total} 班"
    if len(shown) < total:      # 只列前几班，但"共 N 班"得是真实总数
        head += f"，列出最早的 {len(shown)} 班"
    lines = [head + "，按发车时间）\n"]
    if note:
        lines.append(f"  {note}\n")
    for t in shown:
        lines.append(f"  {t['code']}  {t['depart']} {t['from_station']} → "
                     f"{t['arrive']} {t['to_station']} · {_fmt_dur(t['duration'])} · "
                     f"二等{_ticket(t['second_class'])} 一等{_ticket(t['first_class'])}")
    lines.append("\n（余票动态变化，下单请在 12306 App 完成）")
    return "\n".join(lines)


def _fallback(from_city: str, to_city: str, date: str, reason: str) -> str:
    link = (f"https://www.12306.cn/index/?"
            f"departDate={quote(date)}&from={quote(from_city)}&to={quote(to_city)}")
    return (f"🚄 {date} {from_city} → {to_city}：{reason}，请直达 12306 查询：\n  {link}\n"
            f"（广东城际经验：广深珠莞佛间高铁公交化发车，随到随走；"
            f"广州↔潮汕约2.5-3h，广州↔韶关约1h，深圳↔珠海需中转或船）")
