"""订票对接：订单草稿 → 用户确认 → 移交平台完成支付（附四平台比价直达）。

边界说明（诚实设计）：
- 美团/携程/抖音/大众点评没有对个人开放的购票 API，本模块做到“准备好订单 +
  一键跳转到对应平台/站内搜索的比价直达入口”；支付环节由用户在平台内完成
  （这也符合支付安全与实名要求）。
- 订单草稿持久化在 orders/ 下，状态机：pending → confirmed(用户确认)
  → handed_off(已移交平台) / cancelled。
- 草稿创建时一次 compare_data 取齐实时参考价、来源与四平台比价直达链接并随
  草稿保存；旧订单 JSON 缺少 compare_links 时兼容加载并按需补查。
- 预留 BookingProvider 接口：若日后接入美团开放平台 API 或浏览器自动化，
  只需实现该接口即可升级为全自动下单。
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

from .config import PROJECT_ROOT, get
from .data_spots import Spot

ORDER_STATUS_CN = {
    "pending": "待确认",
    "confirmed": "已确认待支付",
    "handed_off": "已移交平台(请在平台完成支付)",
    "cancelled": "已取消",
}


@dataclass
class OrderDraft:
    order_id: str
    spot_id: str
    spot_name: str
    city: str
    date: str                      # YYYY-MM-DD
    count: int
    unit_price_est: float          # 参考单价（库内）
    total_est: float
    platforms: list[str] = field(default_factory=list)
    status: str = "pending"
    links: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    live_price: float | None = None    # 联网实时参考价
    live_price_src: str = ""           # 价格来源（平台+标题+链接）
    live_price_stale: bool = False     # True=只是过期缓存兜底，不是刚查的实时价
    live_price_checked_at: str = ""    # 上次查询时间（MM-DD HH:MM）
    compare_links: dict[str, str] = field(default_factory=dict)  # 四平台比价直达（meituan/ctrip/douyin/dianping）

    def status_cn(self) -> str:
        return ORDER_STATUS_CN.get(self.status, self.status)


def _record_price(spot_name: str, price: float) -> list[float]:
    """把实时价记入 kb/price_history.json（每景点留最近8次），返回历史序列。"""
    import json as _json
    # 以 PROJECT_ROOT 为基准，避免从其他目录启动时写错缓存位置
    path = PROJECT_ROOT / "kb" / "price_history.json"
    hist: dict = {}
    try:
        if path.exists():
            hist = _json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        hist = {}
    from datetime import datetime as _dt
    seq: list = hist.get(spot_name, [])
    seq.append({"d": _dt.now().strftime("%m-%d"), "p": price})
    hist[spot_name] = seq[-8:]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps(hist, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return [x["p"] for x in hist[spot_name]]


_FREE_RE = re.compile(r"免门票|门票免费|免费开放|免收门票|不收门票|(?<![\d.])0\s*元门票")
# "儿童/老人/军人免门票"是特定人群优惠，不是景区整体免票——免票词前面紧挨这些人时不算。
_FREE_GUARD = re.compile(r"(?:儿童|小孩|老人|长者|学生|军人|残疾|周岁|身高|以下)")


# 数字后面紧跟这些词：是餐券/保险/押金/停车这类附加消费，不是票价本身
_NOT_TICKET_AFTER = re.compile(
    r"^(?:餐|券|优惠券|代金券|抵扣|抵用|红包|立减|满减|保险|押金|寄存|停车|导览|讲解|租|照片|购物|矿泉水)")
_NOT_TICKET_BEFORE = re.compile(
    r"(?:餐券|代金券|优惠券|押金|保险|寄存|停车|导览|讲解|照片|购物)[^，。；;\n]{0,4}$")
# 数字后面（同一个小句内）跟着优惠票种，说明这是儿童/青少年/长者/夜场价，不是全价成人票
_DISCOUNT_AFTER = re.compile(
    r"^[^，。；;、\n]{0,5}(?:儿童|小孩|青少年|学生|长者|老人|老年|优待|特惠|优惠票|优惠|半价|半票|"
    r"团体|团队|夜场|夜游|年卡|月卡|市民|本地|亲子|家庭|双人|套票|联票)")
# 数字前面的小句里是优惠票种/折扣
_DISCOUNT_BEFORE = re.compile(
    r"(?:儿童|小孩|青少年|学生|长者|老人|老年|优待|优惠价|特惠|半价|半票|团体|团队|夜场|年卡|月卡|市民|本地|折后)"
    r"[^，。；;\n]{0,6}$")


def _bad_price_context(t: str, m: re.Match) -> bool:
    """抽到的数字是不是不该当门票/船票价：餐券、押金、优惠票种、“船票+10元餐券”式拼接。

    以金额本身（第 1 个捕获组）的位置为准，不是整段匹配的起点（整段可能从“门票”开始）。
    """
    g0 = m.start(1)
    after = t[m.end():m.end() + 10].lstrip("元块 ")
    if _NOT_TICKET_AFTER.match(after) or _DISCOUNT_AFTER.match(after):
        return True
    before = t[max(0, g0 - 10):g0]
    if _DISCOUNT_BEFORE.search(before) or _NOT_TICKET_BEFORE.search(before):
        return True
    # “船票+10元餐券”：数字紧贴加号，是拼单里的附加项，不是票价
    if g0 > 0 and t[g0 - 1] in "+＋":
        return True
    return False


def _price_from_text(text: str, *, allow_free: bool = True) -> tuple[float, str] | None:
    """从一段文本里抽门票价：金额要贴着门票/票价这类词才算（挡掉酒店价、飞索价）。
    明确写"免门票/门票免费/免费开放"的返回 (0.0, "免门票")；
    allow_free=False 时跳过免票判断（搜索摘要里的免门票多半是网友感叹或人群优惠）。
    数字上下文校验："船票+10元餐券169元"里的 10 元、"168元青少年票"这类优惠票种价
    都会被拒绝，只有贴着门票/船票/索道等票种词且像正价票的金额才收。"""
    t = (text or "").replace("\n", " ")
    if allow_free:
        for m in _FREE_RE.finditer(t):
            before = t[max(0, m.start() - 12):m.start()]
            if _FREE_GUARD.search(before):
                continue
            return 0.0, "免门票"
    for pat, tag in _PRICE_PATTERNS:
        for m in pat.finditer(t):
            v = float(m.group(1))
            if 10 <= v <= 800 and not _bad_price_context(t, m):
                return v, tag
    return None


# 票种词：门票之外，船票/索道/缆车/观光车这类交通票也是"票价"的合法问法
_TICKET_NOUN = (r"(?:门票|成人票|成人全票|全票|全价票|普通票|标准票|观光票|大门票|平日票|"
                r"船票|索道票|缆车票|观光车票|摆渡车票|票价)")

_PRICE_PATTERNS = [
    # "220元全天成人票"：数字在前、票种在后，优先于"成人票，168元青少年票"那种串行写法
    (re.compile(r"(\d{2,4})(?:\.\d+)?\s*元(?:\s*/\s*人)?\s*(?:的)?\s*"
                r"(?:全天|成人|普通|标准|大门|景区|全价)?\s*"
                r"(?:成人票|成人全票|全票|门票|大门票|全价票)"), "门票价"),
    (re.compile(rf"(?:{_TICKET_NOUN}|最低)[^\n¥￥+＋。；]{{0,40}}?[¥￥]\s*(\d{{2,4}})(?:\.\d+)?"), "门票价"),
    (re.compile(rf"(?:{_TICKET_NOUN}|最低)[^\n¥￥+＋\d。；]{{0,20}}?(\d{{2,4}})(?:\.\d+)?\s*元"), "门票价"),
    (re.compile(r"[¥￥]\s*(\d{2,4})(?:\.\d+)?\s*(?:/人|起)?\s*(?:门票|成人票|船票)"), "门票价"),
    # "索道单程25元""缆车往返45元"这类交通票常不带"票价"二字
    (re.compile(r"(?:索道|缆车|观光车|摆渡车)(?:票)?[^\n¥￥\d。；，,]{0,10}?(\d{2,4})(?:\.\d+)?\s*元"), "交通票"),
]

# 问句里的票种词 → 检索词（"白云山索道多少钱"不能拿"白云山 门票"去搜，搜回来的是门票价）
_TICKET_TOPIC_RE = re.compile(
    r"(门票|成人票|儿童票|船票|索道票|缆车票|观光车票|摆渡车票|索道|缆车|观光车|摆渡车|套票|夜场票|夜场)")


def _ticket_topic(ask: str) -> str:
    m = _TICKET_TOPIC_RE.search(ask or "")
    if not m:
        return ""
    w = m.group(1)
    return "门票" if w in ("成人票", "儿童票") else w


# 实时查价时允许抓取的页面：百科/文库/地图/图片这类没有票价的壳站跳过；
# 不含 search._ok_url 里的 gov.cn——景区官网常挂在政务域名下（如丹霞山官网）。
_LIVE_SKIP_HOSTS = ("baike.baidu.com", "wenku.baidu.com", "baijiahao.baidu.com",
                    "wenku.so.com", "map.360.cn", "image.baidu.com")


def _live_url_ok(url: str) -> bool:
    return url.startswith("http") and not any(h in url for h in _LIVE_SKIP_HOSTS)


_LIVE_PRICE_ATTEMPT_TIMEOUT = 10.0
_LIVE_PRICE_MAX_TOTAL = 25.0


def _call_bounded(fn, args: tuple = (), kwargs: dict | None = None,
                  timeout: float = 10.0):
    """在 daemon 线程里执行 fn，最多等 timeout 秒；超时抛 TimeoutError。

    不用 ThreadPoolExecutor 的 with 块：它退出时会等所有线程结束，
    慢网络调用仍会把调用方卡住，起不到硬超时作用。
    """
    box: dict = {}

    def _run() -> None:
        try:
            box["value"] = fn(*args, **(kwargs or {}))
        except Exception as e:  # 交给调用方按“这一次没查到”处理
            box["error"] = e

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.01, float(timeout)))
    if th.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', 'call')} 超过 {timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def fetch_live_price(spot_name: str, ask: str = "", budget: float = 10.0) -> tuple[float | None, str]:
    """实时联网查门票参考价（时效信息，**不查本地 RAG 知识库**）。

    本地库只收攻略（开放时间/交通/路线/玩法/避坑/季节/住宿），票价会过期，
    所以这里走实时链路：搜索引擎结果（标题+摘要）先找 → 摘要里没有就解析跳转
    链接、抓候选页正文再找。单次调用总预算默认 10 秒（上限 25 秒），取不到就
    返回 (None, "")，由 compare_data / 上层兜底（stale 缓存或平台入口）。
    ask 是用户的原始问句，只用来取票种（船票/索道/门票…）拼检索词。
    """
    from .rag_kb import extract_article_detail, norm_url, platform_of, resolve_link
    from .search import online_search

    limit = max(0.1, min(float(budget or _LIVE_PRICE_ATTEMPT_TIMEOUT),
                         _LIVE_PRICE_MAX_TOTAL))
    deadline = time.monotonic() + limit

    def _left() -> float:
        return deadline - time.monotonic()

    topic = _ticket_topic(ask)
    if topic and topic != "门票":
        queries = (f"{spot_name} {topic} 多少钱", f"{spot_name} {topic} 价格")
    else:
        queries = (f"{spot_name} 门票 多少钱", f"{spot_name} 成人票 价格")
    pages: list = []
    for q in queries:
        if _left() <= 0.05:
            break
        try:
            results = _call_bounded(online_search, (q, 8), timeout=_left()) or []
        except Exception:
            results = []
        for r in results:
            if spot_name not in (r.title + " " + r.snippet):
                continue
            # 摘要里的"免门票"多半是感叹/人群优惠，只认金额；免票判断留到正文里做
            hit = _price_from_text(r.title + " " + r.snippet, allow_free=False)
            if hit:
                v, tag = hit
                src = f"{r.title[:30]}（实时搜索·{tag}）{r.url}"
                if v > 0:
                    _record_price(spot_name, v)
                return v, src
            pages.append(r)
    tried: set[str] = set()
    for r in pages:
        if len(tried) >= 4 or _left() <= 0.05:
            break
        try:
            real = (_call_bounded(resolve_link, (r.url,), timeout=_left())
                    if "/link" in r.url else r.url)
        except Exception:
            continue
        if not real or not _live_url_ok(real):
            continue
        nu = norm_url(real)
        if nu in tried:
            continue
        tried.add(nu)
        try:
            art, _why = _call_bounded(extract_article_detail, (real,),
                                      {"pace": False}, timeout=_left())
        except Exception:
            continue
        if not art:
            continue
        if spot_name not in (art["title"] + art["text"][:3000]):
            continue
        hit = _price_from_text(art["title"] + " " + art["text"])
        if hit:
            v, tag = hit
            src = f"{platform_of(real)}《{art['title'][:24]}》（实时联网·{tag}）{real}"
            if v > 0:
                hist = _record_price(spot_name, v)
                if len(set(hist)) > 1:
                    src += f" · 近{len(hist)}次参考：¥{'/'.join(f'{x:g}' for x in hist[-4:])}"
            return v, src
    return None, ""


# 各平台“正确购买入口”：平台站内搜索（不再绕搜索引擎），另可解析真实内容页直达
PLATFORMS: dict[str, dict] = {
    "meituan": {
        "name": "美团",
        "portal": "https://vacation.meituan.com/",
        "search": "https://i.meituan.com/s/{kw}/",
    },
    "ctrip": {
        "name": "携程",
        "portal": "https://vacation.ctrip.com/",
        "search": "https://you.ctrip.com/searchsite/all/?query={kw}",
    },
    "douyin": {
        "name": "抖音",
        "portal": "https://www.douyin.com/",
        "search": "https://www.douyin.com/search/{kw}+%E9%97%A8%E7%A5%A8%E5%9B%A2%E8%B4%AD",
    },
    "dianping": {
        "name": "大众点评",
        "portal": "https://www.dianping.com/",
        "search": "https://m.dianping.com/search/keyword/0/0_{kw}",
    },
    "12306": {
        "name": "铁路12306(城际交通)",
        "portal": "https://www.12306.cn/index/",
        "search": "https://www.12306.cn/index/",
    },
}


def _search_links(name: str) -> dict[str, str]:
    """四个比价平台的站内搜索直达链接（美团/携程/抖音/大众点评）。"""
    kw = quote_plus(name)
    return {
        "meituan": PLATFORMS["meituan"]["search"].format(kw=kw),
        "ctrip": PLATFORMS["ctrip"]["search"].format(kw=kw),
        "douyin": PLATFORMS["douyin"]["search"].format(kw=kw),
        "dianping": PLATFORMS["dianping"]["search"].format(kw=kw),
    }


def build_links(spot: Spot) -> dict[str, str]:
    kw = quote_plus(spot.name)
    return {
        "meituan_search": PLATFORMS["meituan"]["search"].format(kw=kw),
        "meituan_portal": PLATFORMS["meituan"]["portal"],
        "ctrip_search": PLATFORMS["ctrip"]["search"].format(kw=kw),
        "ctrip_portal": PLATFORMS["ctrip"]["portal"],
        "douyin_search": PLATFORMS["douyin"]["search"].format(kw=kw),
        "dianping_search": PLATFORMS["dianping"]["search"].format(kw=kw),
    }


def _resolve_one_platform(spot_name: str, key: str, query: str, ok_url) -> tuple[str, str]:
    from .rag_kb import resolve_link
    from .search import online_search
    try:
        for r in online_search(query, 8):
            real = resolve_link(r.url) if ("/link" in r.url or "baidu" in r.url) else r.url
            if not real or not ok_url(real):
                continue
            blob = r.title + " " + r.snippet
            if spot_name not in blob:
                # 携程 gs 景点页标题常是纯链接，按页面形态放行
                if not (key == "ctrip" and "gs.ctrip.com/html5/you/sight/" in real):
                    continue
            if key == "dianping":
                # 点评结果常落在图片/相册子页，收敛回商户主页
                real = real.split("?")[0].split("/photos")[0]
            return key, real
    except Exception:
        pass
    return key, ""


def resolve_direct_links(spot_name: str) -> dict[str, str]:
    """解析各平台真实内容页直达链接（比价板块用，两平台并发查）。

    只收有景点名佐证的内容页：携程景点页 /sight、点评商户页 /shop。
    美团商品页搜索引擎只索引到泛跟团页（与景点无关），所以美团和抖音不解析，
    由调用方统一回退到平台站内搜索直达链接。
    """
    from concurrent.futures import ThreadPoolExecutor
    checks = [
        ("ctrip", f"site:ctrip.com {spot_name} 门票",
         lambda u: "ctrip.com" in u and "/sight" in u),
        ("dianping", f"site:dianping.com {spot_name}",
         lambda u: "dianping.com" in u and "/shop/" in u),
    ]
    out: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_resolve_one_platform, spot_name, k, q, ok) for k, q, ok in checks]
        for f in futs:
            key, url = f.result()
            if url:
                out[key] = url
    return out


# 门票比价缓存：tool_live_price 与行程书比价板块共用。
# 一次比价 = 实时查价（1~2s）+ 携程/点评直达解析（1~2s）。
# 30 分钟内为 fresh 直接返回；超过 30 分钟仍保留到 24 小时作 stale
# 兜底（联网失败/超时立刻用旧价并注明上次查询时间），避免两次 30s 超时白等。
_COMPARE_TTL = 1800.0
_COMPARE_STALE_MAX = 86400.0
_COMPARE_TOTAL_BUDGET = 25.0
_DIRECT_LINK_TIMEOUT = 5.0
_LIVE_PRICE_ATTEMPTS = 2
_COMPARE_CACHE: dict[str, tuple[float, dict]] = {}


def clear_compare_cache() -> None:
    _COMPARE_CACHE.clear()


def _clone_compare(data: dict, stale: bool) -> dict:
    out = dict(data)
    out["stale"] = bool(stale)
    out["links"] = dict(data.get("links") or {})
    return out


def compare_data(spot_name: str, ask: str = "") -> dict:
    """门票比价数据：实时参考价 + 来源 + 四平台直达链接，带 30 分钟 fresh 缓存。

    返回 {"spot", "price"(float|None), "source", "checked_at", "stale",
          "links": {meituan, ctrip, douyin, dianping}}。
    - fresh（30 分钟内）：不重复联网，stale=False；
    - 仅有 stale（30 分钟~24 小时）：最多再联网 10 秒，失败/超时立即返回旧价，
      stale=True 且 checked_at 保留上次查询时间，不冒充刚查；
    - 没有缓存：最多两次 10 秒短尝试（总预算 ≤25s），仍无结果 price=None、
      source=""（不拿 data_spots 的旧价冒充实时价），由上层给降级文本与链接。
    """
    name = (spot_name or "").strip()
    key = f"{name}|{ask}"
    started = time.monotonic()
    total_deadline = started + _COMPARE_TOTAL_BUDGET
    hit = _COMPARE_CACHE.get(key)
    stale_hit: dict | None = None
    if hit:
        age = started - hit[0]
        cached = hit[1]
        if age <= _COMPARE_TTL:
            return _clone_compare(cached, False)
        if age <= _COMPARE_STALE_MAX and cached.get("price") is not None:
            stale_hit = _clone_compare(cached, True)

    def _try_price(limit: float) -> tuple[float | None, str]:
        remaining = min(float(limit), total_deadline - time.monotonic())
        if remaining <= 0.05:
            return None, ""
        try:
            res = _call_bounded(fetch_live_price, (name, ask), timeout=remaining)
        except Exception:
            return None, ""
        if isinstance(res, tuple) and len(res) >= 2:
            return res[0], res[1]
        return None, ""

    if stale_hit is not None:
        # 有 stale 时最多花 10s 尝试刷新；失败立即返回旧价，不再为直达链接等待
        price, src = _try_price(_LIVE_PRICE_ATTEMPT_TIMEOUT)
        if price is None:
            return stale_hit          # 旧价 + 上次查询时间，stale=True
        wait = min(_DIRECT_LINK_TIMEOUT, total_deadline - time.monotonic())
        try:
            direct = (_call_bounded(resolve_direct_links, (name,), timeout=wait) or {}
                      if wait > 0.05 else {})
        except Exception:
            direct = {}
    else:
        # 无缓存：直达解析与最多两次 10s 查价并发；解析最多等 5 秒
        direct_box: dict = {}

        def _resolve_direct() -> None:
            try:
                direct_box["value"] = resolve_direct_links(name)
            except Exception:
                direct_box["value"] = {}

        t_direct = threading.Thread(target=_resolve_direct, daemon=True)
        t_direct.start()
        price, src = None, ""
        for _ in range(_LIVE_PRICE_ATTEMPTS):
            price, src = _try_price(_LIVE_PRICE_ATTEMPT_TIMEOUT)
            if price is not None:
                break
            if total_deadline - time.monotonic() <= 0.1:
                break
        wait = min(_DIRECT_LINK_TIMEOUT - (time.monotonic() - started),
                   total_deadline - time.monotonic())
        if t_direct.is_alive() and wait > 0:
            t_direct.join(wait)
        direct = {} if t_direct.is_alive() else (direct_box.get("value") or {})

    base = _search_links(name)
    data = {
        "spot": name,
        "price": price,
        "source": src,
        "checked_at": datetime.now().strftime("%m-%d %H:%M"),
        "stale": False,
        "links": {
            "meituan": direct.get("meituan") or base["meituan"],
            "ctrip": direct.get("ctrip") or base["ctrip"],
            "douyin": direct.get("douyin") or base["douyin"],
            "dianping": direct.get("dianping") or base["dianping"],
        },
    }
    if len(_COMPARE_CACHE) > 256:
        _COMPARE_CACHE.clear()
    _COMPARE_CACHE[key] = (time.monotonic(), data)
    return _clone_compare(data, False)


def resolve_meituan_urls(spot_name: str, n: int = 2) -> list[str]:
    """搜索并解析出真实的美团商品/门店页直达链接（失败返回空列表）。"""
    from .rag_kb import resolve_link
    from .search import online_search
    urls: list[str] = []
    try:
        for r in online_search(f"site:meituan.com {spot_name} 门票", 8):
            real = resolve_link(r.url) if "/link" in r.url else r.url
            if real and "meituan.com" in real and real not in urls:
                urls.append(real)
            if len(urls) >= n:
                break
    except Exception:
        pass
    return urls


def _order_dir() -> Path:
    d = Path(get("ORDER_DIR"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _new_order_id(date: str) -> str:
    return f"GD-{date.replace('-', '')}-{random.randint(1000, 9999)}"


def create_order(spot: Spot, date: str, count: int = 1) -> OrderDraft:
    """创建订单草稿（pending 状态，等待用户确认）。

    一次 compare_data 同时取实时参考价、价格来源与四平台（美团/携程/抖音/大众点评）
    直达链接，带 30 分钟缓存；不再额外调用 fetch_live_price 查第二遍。
    """
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        raise ValueError("日期格式应为 YYYY-MM-DD")
    try:
        count = int(count)
    except (TypeError, ValueError):
        raise ValueError("人数要写整数，比如 2")
    if count < 1 or count > 99:
        raise ValueError("人数要在 1~99 之间")
    try:
        cmp = compare_data(spot.name)
    except Exception:
        cmp = {}
    live = cmp.get("price")
    live_src = cmp.get("source") or ""
    cmp_links = dict(cmp.get("links") or {})
    if not cmp_links:
        cmp_links = _search_links(spot.name)
    unit = live if live is not None else spot.ticket
    draft = OrderDraft(
        order_id=_new_order_id(date),
        spot_id=spot.id, spot_name=spot.name, city=spot.city,
        date=date, count=count,
        unit_price_est=spot.ticket, total_est=unit * count,
        platforms=["美团旅行", "携程"],
        links=build_links(spot),
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        live_price=live, live_price_src=live_src,
        live_price_stale=bool(cmp.get("stale")),
        live_price_checked_at=str(cmp.get("checked_at") or ""),
        compare_links=cmp_links,
    )
    _save(draft)
    return draft


def _save(draft: OrderDraft) -> None:
    path = _order_dir() / f"{draft.order_id}.json"
    # 写一半被中断会留下半个 JSON，之后 list_orders 整批读的时候就炸
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(asdict(draft), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_order(order_id: str) -> OrderDraft | None:
    path = _order_dir() / f"{order_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return OrderDraft(**data)


def list_orders() -> list[OrderDraft]:
    """所有订单草稿，新→旧。

    单份文件损坏（半截 JSON、手工改错字段）只跳过那一份：以前解析异常会一路
    冒到 /api/export 和确认订单，一个坏文件就让整个列表打不开。
    """
    orders = []
    for p in _order_dir().glob("*.json"):
        try:
            orders.append(load_order(p.stem))
        except Exception:
            continue
    return sorted((o for o in orders if o), key=lambda o: o.created_at, reverse=True)


COMPARE_PLATFORMS = _COMPARE_PLATFORMS = (
    ("meituan", "美团"),
    ("ctrip", "携程"),
    ("douyin", "抖音"),
    ("dianping", "大众点评"),
)


def compare_link_lines(links: dict[str, str], *, skip_empty: bool = True) -> list[str]:
    """四平台比价直达行（“- 平台：URL”）；skip_empty=False 时保留空链接占位。"""
    out: list[str] = []
    for key, label in COMPARE_PLATFORMS:
        url = (links or {}).get(key) or ""
        if url or not skip_empty:
            out.append(f"- {label}：{url}")
    return out


def order_compare_links(draft: OrderDraft) -> dict[str, str]:
    """订单草稿的四平台直达链接；旧订单缺字段时回退站内搜索链接，保证四条齐全。"""
    saved = draft.compare_links or {}
    legacy = draft.links or {}
    base = _search_links(draft.spot_name)
    out: dict[str, str] = {}
    for key, _ in COMPARE_PLATFORMS:
        out[key] = (saved.get(key)
                    or legacy.get(f"{key}_search")
                    or base.get(key)
                    or "")
    return out


def format_compare_links(links: dict[str, str],
                         title: str = "💰 多平台比价直达（实时联网参考）") -> list[str]:
    """四平台比价直达文本块（订单草稿与确认页共用）。"""
    return [title, *compare_link_lines(links)]


def confirm_order(order_id: str, open_browser: bool = False) -> str:
    """确认订单并移交平台支付：美团直达优先，并列携程/抖音/大众点评直达入口。"""
    draft = load_order(order_id)
    if not draft:
        return f"❌ 未找到订单 {order_id}"
    if draft.status == "cancelled":
        return "❌ 订单已取消，请重新下单。"
    draft.status = "handed_off"
    # 旧订单 JSON 可能没有 compare_links：缺项时用 compare_data 补查（30 分钟缓存）
    need = [k for k, _ in COMPARE_PLATFORMS]
    cur_links = dict(draft.compare_links or {})
    if any(not cur_links.get(k) for k in need):
        try:
            fresh = compare_data(draft.spot_name).get("links") or {}
            for k in need:
                if not cur_links.get(k) and fresh.get(k):
                    cur_links[k] = fresh[k]
            draft.compare_links = cur_links
        except Exception:
            pass
    cmp_links = order_compare_links(draft)
    # 尝试解析真实的美团直达页（搜狗 site: 定向 + 跳转解析）
    direct = resolve_meituan_urls(draft.spot_name)
    if direct:
        draft.links["meituan_direct"] = direct[0]
    _save(draft)

    lines = [
        f"✅ 订单已确认并移交平台（订单号 {draft.order_id}）",
        "",
        f"  景点：{draft.spot_name}（{draft.city}）× {draft.count} 人",
        f"  日期：{draft.date} · 预估总价：¥{draft.total_est:g}（参考价，以平台实价为准）",
        "",
        "👉 购票入口（按顺序操作即可完成下单支付）：",
    ]
    if direct:
        lines.append(f"  ① 美团-商品页直达：{direct[0]}")
        if len(direct) > 1:
            lines.append(f"     备选：{direct[1]}")
        lines.append(f"  ② 美团-站内搜索（找其它票种）：{draft.links['meituan_search']}")
    else:
        lines.append(f"  ① 美团-站内搜索直达：{draft.links['meituan_search']}")
        lines.append(f"     美团旅行首页（备用）：{draft.links['meituan_portal']}")
    lines.append(f"  ③ 携程-直达：{cmp_links['ctrip']}")
    lines.append(f"  ④ 抖音-直达：{cmp_links['douyin']}")
    lines.append(f"  ⑤ 大众点评-直达：{cmp_links['dianping']}")
    lines.append("")
    lines.append("ℹ️ 直达链接若非目标票种，用美团站内搜索入口选其它票型；")
    lines.append("    支付需在平台内完成（登录你的美团/携程账号），成功即出票。")
    if open_browser:
        try:
            webbrowser.open(direct[0] if direct else draft.links["meituan_search"])
            lines.append("🌐 已在浏览器打开购买入口。")
        except Exception:
            pass
    return "\n".join(lines)


def format_order(draft: OrderDraft) -> str:
    lines = [
        f"🎫 订单草稿 {draft.order_id}（{draft.status_cn()}）",
        f"  {draft.spot_name}（{draft.city}）× {draft.count} 人 · {draft.date}",
    ]
    if draft.live_price is not None:
        if draft.live_price_stale:
            when = draft.live_price_checked_at or "未知时间"
            money = ("免门票" if draft.live_price <= 0
                     else f"上次查询参考价 ¥{draft.live_price:g}/人")
            lines.append(f"  💰 总价 ¥{draft.total_est:g}（{money}；上次查询时间 {when}，"
                         f"价格可能变动，以平台当日实价为准）· 库内参考 ¥{draft.unit_price_est:g}/人")
        elif draft.live_price > 0:
            lines.append(f"  💰 总价 ¥{draft.total_est:g}（实时参考价 ¥{draft.live_price:g}/人）"
                         f" · 库内参考 ¥{draft.unit_price_est:g}/人")
        else:
            lines.append(f"  💰 实时查到免门票（总价 ¥0）· 库内参考 ¥{draft.unit_price_est:g}/人")
        lines.append(f"     价格来源：{draft.live_price_src}")
        if 0 < draft.live_price < draft.unit_price_est * 0.5:
            lines.append("     ⚠ 实时价明显低于套票参考价，可能为大门票（漂流等项目另收费），下单注意票种")
    else:
        lines.append(f"  预估总价 ¥{draft.total_est:g}（库内参考价 ¥{draft.unit_price_est:g}/人，以平台实价为准）")
    lines.append(f"  下单平台：{' / '.join(draft.platforms)}")
    lines.extend(format_compare_links(order_compare_links(draft)))
    if draft.status == "pending":
        lines.append("  → 回复“确认 {order_id}”即可移交平台支付".format(order_id=draft.order_id))
    return "\n".join(lines)


# ------------------------------------------------- 预留的自动化下单扩展点
class BookingProvider:
    """自动化下单提供方接口（未来接入美团开放平台 API / 浏览器自动化时实现）。"""

    def place_order(self, draft: OrderDraft, payer_token: str) -> dict:
        raise NotImplementedError(
            "全自动下单需要平台商业授权 API；当前版本走到“移交支付”为止。")
