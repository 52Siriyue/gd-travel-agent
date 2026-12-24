"""粤游通 Agent：统一编排 规划 / 美食 / 攻略 / 订票 / 报告 五大工具。

- 配置了 LLM_API_KEY：走 OpenAI 兼容的 function-calling 循环，模型自主
  决定调用哪个工具、传什么参数；
- 未配置：降级为规则路由（关键词 + 景点名扫描），功能一致。
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from urllib.parse import unquote, urlsplit

from . import booking, companion, report
from .data_food import CITY_FOOD, city_food_line
from .data_spots import CITY_CENTER, SPOTS, match_spot, match_spots_in_text, recommend, spots_by_location, location_label
from .geo import GeoPoint, clean_origin_address, geocode_city, haversine_km, resolve_origin_point
from .hotels import overnight_cities, suggest_hotels
from .images import format_images, spot_images
from .planner import (Itinerary, _fmt_duration, budget_check_line, budget_overview,
                      food_budget_per_day, format_itinerary, format_options, origin_label,
                      plan_options, plan_route, refresh_budget_check, stay_hint, transport_line,
                      TICKET_PRICE_NOTE)
from .rag_kb import build_kb, kb_answer
from .search import format_food, search_food_online, search_guides_online
from .summarizer import get_llm, summarize_food, summarize_guides
from .trains import query_trains
from .weather import cached_weather


# 整轮预算与工具轮数上限提取为模块常量，实例属性仍可覆盖（测试用）。
MAX_TURN_SECONDS = 120.0
MAX_TOOL_ROUNDS = 3
TURN_MIN_REMAIN_SECONDS = 3.0   # 剩余预算不足这个数就不再派发新工具，直接收尾
TURN_LIMIT_STATUS = "⏱ 已达到本轮时长上限，先停在这里"

# 城市+天数直通排程（_direct_city_plan）可选点配置
DIRECT_MAX_SPOTS_PER_DAY = 3        # 一天最多排几个点（含空档补点）
DIRECT_DAY_RESERVE_MINUTES = 60     # 每天至少留出的自由活动余量
DIRECT_GAP_SUPPLEMENT_MINUTES = 120 # 白天空档超过这个分钟数就再补 1 个顺路点

_URL_RE = re.compile(r"https?://[^\s<>\"'\u4e00-\u9fff，。；、：！？（）【】《》)\]]+")
_TRAILING_URL_PUNCT = ".,;:!?。，；：！？"


def _extract_urls(text: str) -> list[str]:
    """抽取文本里的 http(s) 链接，去掉句末标点并去重（保持出现顺序）。"""
    out: list[str] = []
    for m in _URL_RE.finditer(text or ""):
        url = m.group(0).rstrip(_TRAILING_URL_PUNCT)
        if url and url not in out:
            out.append(url)
    return out


def _url_host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _edit_distance(a: str, b: str, cap: int = 4) -> int:
    """Levenshtein 编辑距离，超过 cap 直接返回 cap+1（链接修复只关心 ≤3）。"""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fix_urls_in_answer(text: str, tool_texts: list[str] | tuple[str, ...] | str) -> str:
    """把模型复述时改错的链接修回本轮工具原文。

    只修“同域名且编辑距离 ≤3（原始 / URL 解码后 / 编码大小写归一后）”的链接：
    - 与工具原文完全一致的链接不动；
    - 同域名近似但被模型改了一两个字符（如“珠江夜游”写成“班江夜游”）的修回最相近原文；
    - 找不到同域名近似链接（例如模型自己补充的来源页）保持原样，宁可少修不乱改。
    """
    if not text:
        return text
    if isinstance(tool_texts, str):
        tool_texts = [tool_texts]
    trusted: list[str] = []
    for t in tool_texts or []:
        for u in _extract_urls(t):
            if u not in trusted:
                trusted.append(u)
    if not trusted:
        return text
    trusted_exact = set(trusted)
    hosts = {_url_host(u) for u in trusted if _url_host(u)}
    host_map: dict[str, list[str]] = {}
    for u in trusted:
        h = _url_host(u)
        if h:
            host_map.setdefault(h, []).append(u)

    def _replace(m: re.Match) -> str:
        raw = m.group(0)
        tail = ""
        while raw and raw[-1] in _TRAILING_URL_PUNCT:
            tail = raw[-1] + tail
            raw = raw[:-1]
        if not raw or raw in trusted_exact:
            return raw + tail
        host = _url_host(raw)
        if host not in hosts:
            return raw + tail
        best, best_d = "", 99
        raw_dec, raw_norm = unquote(raw), re.sub(
            r"%[0-9a-fA-F]{2}", lambda x: x.group(0).upper(), raw)
        for cand in host_map.get(host, []):
            if cand == raw:
                best, best_d = cand, 0
                break
            d = _edit_distance(raw, cand)
            if d > 3:
                cand_dec = unquote(cand)
                cand_norm = re.sub(
                    r"%[0-9a-fA-F]{2}", lambda x: x.group(0).upper(), cand)
                d = min(d, _edit_distance(raw_dec, cand_dec),
                        _edit_distance(raw_norm, cand_norm))
            if d <= 3 and d < best_d:
                best, best_d = cand, d
        if best and best != raw:
            print(f"[链接] 修正链接 {raw}→{best}", flush=True)
            return best + tail
        return raw + tail

    return _URL_RE.sub(_replace, text)


def build_system_prompt() -> str:
    """系统提示带上当天日期。

    以前这个字符串在 import 时拼一次，服务跑过午夜之后"今天是 11-24"还停在
    昨天，模型算"明天/后天"就全错一天。每次建会话时现拼。
    """
    today = datetime.now().strftime("%Y-%m-%d")
    return f"""你是“粤游通”，一位专业的广东省旅游规划助手。今天是 {today}。

你的工作流：用户给出想去的景点后，依次考虑——
0) 意图型需求（只说地点+玩法，如"三水区一日游，想漂流爬山"）：不要只列景点清单！
   直接调用 plan_options 生成 2-3 个排好时间轴的完整方案，让用户挑；用户选定后调用
   adopt_plan，再继续后续流程。注意：用户一旦点名了具体景点（哪怕只有两三个），
   就是要这条路线的行程，直接 plan_trip 出唯一结果，不要拿方案来问；
1) 调用 plan_trip 规划多日路线（用户没说天数就自行估算合适天数）；
   **出发城市必须先确认**：用户没说“从哪出发”时，先别调 plan_trip，先问一句“从哪个城市出发？”
   并给 2-3 个省内城市选项（如 广州/深圳/首站城市当地），用户回答后把城市填进 origin 再调
   plan_trip；用户说“不用管/就在当地”就把 origin 留空并告诉用户起点按首站城市算。
   origin 必须从用户说的城市里来，不许自己假定；
2) 对行程涉及的城市调用 search_food 推荐美食；
3) 对重点景点调用 search_guides 聚合小红书等平台攻略；
4) 需要深度细节（几点人少/带娃适不适合/开放时间/路线/避坑）时，直接用 kb_ask 基于已有
   攻略知识库回答（带引用更可信）；只有用户明确说“入库某景点/更新知识库/重建索引”时才用
   kb_build 抓文章入库，普通问答、票务、开放时间、学生优惠、几点去严禁调用 kb_build。
   **时效信息不要用 kb_ask**：门票价格/票价、学生票/优惠票、免票政策、是否要门票等会随日期
   和人群变化的信息，优先用 live_ticket_price 实时联网查（把问句原文放进 question 参数，
   便于按学生票/优惠票检索）；kb_ask 只答开放时间/交通/路线/玩法/避坑等稳定攻略。
   组合问句（如“要门票吗、学生有没有优惠、几点去合适”）允许按顺序同时调用
   live_ticket_price（答门票/优惠）和 kb_ask（答几点去/开放时间等稳定攻略），
   但每个工具都受超时约束，且不要调用 kb_build；
   **超大范围请求不要长时间思考**：遇到“一次讲完 150 个景点 / 全省所有景区 / 逐个讲透”
   这类请求，不要先长时间思考再逐个调工具；直接用文字给出分批方案和第一批（少量深度内容，
   如先讲 3-5 个核心景点），再让用户按城市/分批继续问（如回“继续”或只问广州）。
5) 出行日期相关：get_weather 查天气和客流预警；跨城时 search_trains 查高铁车次；
6) 对需提前订票的景点，主动用 prepare_ticket_order 生成订单草稿，等用户确认日期人数；
7) 用户满意后调用 export_report 导出行程书；想看景区可 spot_images；
8) 行程排好以后只有用户明确要求改时，才用 add_spot / remove_spot：说“把某景点加到第N天”
   就调用 add_spot，说“撤掉/去掉某景点”就调用 remove_spot。已经排好的行程绝不要自己通过
   remove_spot / add_spot 反复纠错或调整；觉得选点不合适就直接向用户说明，等用户决定。
   一轮最多调用 3 轮工具，到上限就如实告诉用户，不要循环重试。
9) 人群画像（不要弹问卷、不要反问“你是亲子还是情侣”）：用户明确说了“带娃/亲子/情侣/带爸妈/
   同学/一个人”等就按其来（优先级最高），plan_trip 的 companion 参数填上；用户没说时系统会从
   点名的景点和玩法自动推断（动物园/海洋王国→亲子，情侣路/夜景/摩天轮→情侣，欢乐世界/漂流/
   滑雪→同学朋友，园林古镇/索道代步→带老人，可复合），行程里会带“已按XX出行调整（依据…）”，
   你在回复里自然带一句即可，不要反问确认。用户后续改口（“其实有人带娃”“改成情侣游”）
   或补偏好（“不想去主题乐园”“多安排夜景”“预算再省点”）时，调用 set_companion 更新并重排，
   回复里说清改了什么（去掉/换掉了哪个景点、节奏怎么变）。

规则：始终用中文回复；景点名要精确匹配工具返回的结果；工具结果中的所有 URL 必须逐字符原样复制，
禁止改写、截断、转义或改动中文百分号编码（例如 %E7%8F%A0 不能写成 %E7%8F%AD），也不要凭记忆重写链接；
订票必须先出草稿、经用户确认后才能 confirm_order；金额都是参考价，要向用户说明。
不要在回复里凭空出现方案编号（方案A/B/C）：只有 plan_options 真的返回过多个方案才能提，
而且要一次摆出全部候选加上各自特色，让用户自己挑，不许替用户选一个再说它很适合。
用户点名景点要行程时，直接把那一天几点到几点说清楚，不要反问要不要看方案。
信息不足时（缺目的地/天数/出发城市），先用一句话收集要素再行动：出发城市 · 目的地（市或区）· 几天 ·
玩法偏好 · 人均预算 · 出行日期，不要连珠炮式提问。
回复简洁友好，多用列表。
数据边界：天气/客流/排队这类接口没提供的数据不要编造（如“客流中等偏高”）；要提就说“周末建议提前订/到现场看”，不要写没有出处的客流判断。"""


# 兼容老调用方（测试/脚本可能 import 过这个名字），内容仍按 import 当天生成
SYSTEM_PROMPT = build_system_prompt()


# ------------------------------------------------------------------ 新增工具
def tool_kb_build(ctx: TripContext, spots: str) -> str:
    names = _split_spot_names(spots)
    if not names:
        return "要入库哪些景点？例如：入库 广州塔 长隆野生动物世界"
    return build_kb(names)


def tool_kb_ask(ctx: TripContext, question: str, spot: str = "") -> str:
    spot_hint = spot.strip()
    if not spot_hint:
        found = match_spots_in_text(question)
        spot_hint = found[0].name if found else ""
    return kb_answer(question, spot_hint or None)


# 票价/票务政策属时效信息：只走实时联网（booking.compare_data），不进 RAG 知识库。
# 不仅“多少钱”，是否要门票、学生票/优惠票、免票政策也一并走实时价工具。
# RAG 库只收攻略类稳定信息（开放时间/交通/路线/玩法/避坑/季节/住宿）。
_PRICE_Q_RE = re.compile(r"门票|票价|船票|多少钱|价格|收费|要票|学生票|学生证|"
                         r"学生.{0,4}优惠|优惠票|半票|免票")
_PRICE_NOT_Q_RE = re.compile(r"怎么选|怎么买|哪个|选票|订票|买票|下单|购票|预订")


def tool_live_price(ctx: TripContext, spot: str, ask: str = "") -> str:
    """实时联网查景点门票参考价，给出来源与购票入口。"""
    name = (spot or "").strip()
    m, alts = match_spot(name)
    if not m:
        return f"❌ 未找到景点“{name}”，相近：{'、'.join(a.name for a in alts) or '无'}"
    # 实时参考价 + 四平台直达链接统一走 booking.compare_data（30 分钟 fresh 缓存，
    # 30 分钟~24 小时 stale 兜底），与行程书比价板块共用一份，别两处各维护一套。
    data = booking.compare_data(m.name, ask)
    price, src = data["price"], data["source"]
    links = data["links"]
    plate_links = [
        ("美团", links["meituan"]),
        ("携程", links["ctrip"]),
        ("抖音", links["douyin"]),
        ("大众点评", links["dianping"]),
    ]
    compare_lines = "\n".join(f"- {label}：{url}" for label, url in plate_links)
    tail = (f"\n票价随季节/票种波动，以平台当日实价为准。\n"
            f"📊 多平台比价直达：\n{compare_lines}\n"
            f"- 要下单就说订票 {m.name} 日期 人数，我生成订单草稿并打开美团购票页。")
    when = data.get("checked_at") or datetime.now().strftime("%m-%d %H:%M")
    stale = bool(data.get("stale"))
    if price is None:
        ref = ("免费/免门票（库内参考）" if not m.ticket
               else f"¥{m.ticket:g}/人（库内参考，非实时，仅供参考）")
        return (f"💰 实时票价暂时查不到 {m.name} 的公开实时价（这次联网查询没拿到可靠结果）。"
                f"库内参考价：{ref}；建议直接看购票平台的当日实价：" + tail)
    if stale:
        # 过期缓存兜底：明确标上次查询时间，绝不冒充刚查到的实时价
        if price <= 0:
            return (f"💰 {m.name} 上次查询：免门票/免费开放"
                    f"（上次查询时间 {when}，价格可能变动，以平台当日实价为准；"
                    f"来源：{src}）。" + tail)
        return (f"💰 {m.name} 上次查询参考价 ¥{price:g}/人"
                f"（上次查询时间 {when}，价格可能变动，以平台当日实价为准；"
                f"来源：{src}）。" + tail)
    if price <= 0:
        return f"💰 {m.name} 实时查到：免门票/免费开放（联网查询 {when}，来源：{src}）。" + tail
    return f"💰 {m.name} 实时参考价 ¥{price:g}/人（联网查询 {when}，来源：{src}）。" + tail


def tool_weather(ctx: TripContext, city: str, date: str = "") -> str:
    city = city.strip() or _itinerary_city(ctx)
    d = date.strip()
    return cached_weather(city, d if d else None)


def _itinerary_city(ctx: TripContext) -> str:
    if ctx.itinerary and ctx.itinerary.days:
        return ctx.itinerary.days[0].cities[0]
    return "广州"


def tool_trains(ctx: TripContext, from_city: str = "", to_city: str = "", date: str = "") -> str:
    from_city = from_city.strip()
    to_city = to_city.strip()
    if ctx.itinerary:
        cities = list(dict.fromkeys(c for d in ctx.itinerary.days for c in d.cities))
        if len(cities) >= 2:
            from_city = from_city or cities[0]
            to_city = to_city or cities[1]
    if not from_city or not to_city:
        return "请告诉我出发城市和到达城市，例如：查高铁 广州 到 潮州 11月1日"
    return query_trains(from_city, to_city, date.strip() or None)


def tool_images(ctx: TripContext, spot: str) -> str:
    m, alts = match_spot(spot)
    if not m:
        return f"❌ 未找到景点“{spot}”，相近：{'、'.join(a.name for a in alts) or '无'}"
    return format_images(m)


def tool_plan_options(ctx: TripContext, location: str, tags: str = "",
                      days: int = 1, date: str = "", budget: float = 0.0,
                      companion_arg: str = "") -> str:
    """意图 → 3个成型方案。tags 支持顿号/逗号/空格分隔。

    人群画像：用户明确说过的人群优先；否则从玩法标签隐式推断（如“漂流/爬山”→同学朋友），
    据此过滤踩雷景点、按契合分排候选，不反问用户。
    """
    dm = re.search(r"(\d{4}-\d{2}-\d{2})", date or "")
    start_date = dm.group(1) if dm else None
    tag_list = [t for t in re.split(r"[，,、/ ]+", (tags or "").strip()) if t]
    loc = location.strip()
    if not loc:
        return "想去哪个城市/区县玩？例如：三水区一日游 漂流 爬山"
    if not spots_by_location(loc):
        near = [c for c in CITY_CENTER if c in loc]
        if near:
            loc = near[0]
    ks = companion.normalize_keys(companion_arg)
    if ks:
        ctx.companion_keys, ctx.companion = ks, ks[0]
        ctx.companion_explicit, ctx.companion_said = True, "、".join(companion.PROFILES_MAP[k].label for k in ks)
    if ctx.companion_explicit and ctx.companion_keys:
        info = companion.explicit_info(ctx.companion_keys, ctx.companion_said)
    else:
        extra = " ".join(tag_list) + " " + (tags or "")
        info = companion.infer([], extra_text=extra)
    opts = plan_options(loc, tag_list, days=days or 1, start_date=start_date,
                        budget=float(budget or 0), companion=info.get("primary", ""),
                        companion_info=info, companion_prefs=ctx.companion_prefs)
    if not opts:
        return f"在“{loc}”没找到能成行的景点组合。试试换个区县，或告诉我具体景点名。"
    ctx.options = opts
    if not ctx.companion_explicit and info.get("primary"):
        ctx.companion = info["primary"]
    label = location_label(loc)
    head = (f"收到！为“{label}”{days}日游生成了 {len(opts)} 个现成方案"
            + (f"（玩法：{'、'.join(tag_list)}）" if tag_list else "") + "，看中哪个直接说：\n")
    cnote = opts[0][2].companion_note if opts else ""
    if cnote:
        head += cnote + "\n"
    return head + format_options(opts)


def tool_adopt_option(ctx: TripContext, letter: str = "") -> str:
    """采用方案 A/B/C。"""
    if not ctx.options:
        return "当前没有可选方案。先告诉我你的想法，例如：三水区一日游 想漂流爬山"
    m = re.search(r"[ABCabc]", (letter or "").strip())
    want = m.group(0).upper() if m else ctx.options[0][0]
    for lt, desc, it in ctx.options:
        if lt == want:
            ctx.itinerary = it
            ctx.bundle = report.ReportBundle(itinerary=it)
            ctx.rev += 1
            _activate_trip(ctx, it)
            return (f"✅ 已采用方案 {lt}（{desc.split('·')[0].strip()}）\n\n"
                    + format_itinerary(it) +
                    "\n\n接下来可以查美食、入库景点、订票、查高铁，或者直接导出行程书")
    return f"没有方案 {want}，当前可选：{'、'.join(l for l, _, _ in ctx.options)}"


def extract_location(text: str) -> str:
    """从文本中提取市/区县名（最长匹配，区县优先）。"""
    cands = sorted({s.district for s in SPOTS} | set(CITY_CENTER), key=len, reverse=True)
    for c in cands:
        if c and c in text:
            return c
    return ""


_TAG_VOCAB = ["漂流", "登山", "爬山", "徒步", "海滩", "海边", "温泉", "古镇", "夜游",
              "亲子", "瀑布", "云海", "银杏", "红叶", "骑行", "露营", "游乐园", "海岛",
              "摄影", "美食", "博物馆", "寺庙", "游船", "湿地", "观鸟", "避暑"]


def extract_tags(text: str) -> list[str]:
    return [t for t in _TAG_VOCAB if t in text]


def tool_hotels(ctx: TripContext, city: str = "") -> str:
    city = city.strip()
    if not city and ctx.itinerary:
        citys = overnight_cities(ctx.itinerary)
        if citys:
            # 两个过夜城市的搜索和总结互不依赖，并发执行。
            picked = citys[:2]
            if len(picked) == 1:
                return f"本行程需在 {picked[0]} 过夜：\n\n{suggest_hotels(picked[0])}"
            with ThreadPoolExecutor(max_workers=len(picked)) as ex:
                texts = list(ex.map(suggest_hotels, picked))
            return f"本行程需在 {'、'.join(picked)} 过夜：\n\n" + "\n\n".join(texts)
        return ("这趟行程当天往返，中间没有要过夜的城市，不用订房。\n"
                "想单独看某个城市的住宿，说城市名就行，例如：广州 住宿推荐")
    if not city:
        return "想住哪个城市？例如：广州 住宿推荐"
    return suggest_hotels(city)


@dataclass
class TripContext:
    """一次会话内的共享状态。"""
    itinerary: Itinerary | None = None
    bundle: report.ReportBundle | None = None
    # 最近一次导出的产物路径 (md, html[, pdf])：Web 端拿它把 md/html 先给用户，
    # PDF 交给后台线程慢慢磨，磨完再单独推一条消息。
    last_export: tuple | None = None
    # True（Web 会话）：聊天里导出只出 md/html，PDF 交后台任务，前端长连接推回
    defer_pdf: bool = False
    last_reply_food: dict[str, str] = field(default_factory=dict)
    last_order_id: str | None = None
    options: list = field(default_factory=list)   # 方案直达: [(letter, desc, Itinerary)]
    # 行程版本号：每被工具改一次就 +1。Web 端靠它判断"要不要把右侧重画一遍"，
    # 比自己猜用户说了什么关键词靠谱。
    rev: int = 0
    # 出发起点：规划前会问一句（见 _ask_origin），用户回答后记在这里，之后重排/再规划沿用。
    origin_city: str = ""
    origin_local: bool = False        # 用户明说"就在当地/不用管"：起点按首站城市算，行程书要标明
    # 起点地标坐标（WGS84）：如华南农业大学出发，用于首日首段真实距离/车程
    origin_point: dict | None = None
    pending_plan: dict | None = None  # 等用户回答出发地的规划请求（spots/days/date/pace/budget）
    # 出行人群画像：用户明确说过的（显式，优先级最高）和偏好微调；没说时由行程景点隐式推断
    companion: str = ""
    companion_keys: list[str] = field(default_factory=list)   # 显式人群（可复合）
    companion_explicit: bool = False
    companion_said: str = ""
    companion_prefs: dict = field(default_factory=dict)       # 偏好微调（避开/多安排/省预算）
    # 餐饮预算追问状态：同一会话只询问一次，用户回复金额或明确不含后关闭
    dining_asked: bool = False       # 已经问过餐饮预算（只问一次）
    dining_decided: bool = False     # 用户已给餐饮金额或明确不含餐饮
    dining_prompt_open: bool = False # 上一轮刚补过询问句，等这一句回应（回别的句子即关闭）


# ------------------------------------------------------------------ 工具实现
def _split_spot_names(spots: str) -> list[str]:
    return [x for x in re.split(r"[，,、;；/ \n]+", spots.strip()) if x]


_CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _days_from_text(t: str) -> int | None:
    """从一句话里读出玩几天。

    用户说“广州塔 沙面 两天”时，原来只认阿拉伯数字，`两天` 读不到，于是排成
    “已为 2 个景点规划 1 天行程”，两天变一天。中文数字同样常见，得一起认。
    """
    m = re.search(r"(\d+)\s*[天日]", t)
    if m:
        return int(m.group(1))
    m = re.search(r"([一二两三四五六七八九十]{1,2})\s*[天日]", t)
    if not m:
        return None
    s = m.group(1)
    if s == "十":
        return 10
    if s.startswith("十"):
        return 10 + _CN_NUM.get(s[1:], 0)
    if s.endswith("十"):
        return _CN_NUM.get(s[0], 1) * 10
    if len(s) == 2:             # 十二、二十这种两字组合
        return _CN_NUM.get(s[0], 1) * 10 + _CN_NUM.get(s[1], 0)
    return _CN_NUM.get(s)


def _text_pref_boost(spot, text: str) -> float:
    """用户原话里明说的玩法偏好 → 景点加分（保证“晚上想去江边看夜景”优先选中珠江夜游）。"""
    t = text or ""
    blob = f"{spot.name} {' '.join(getattr(spot, 'tags', []) or [])} {getattr(spot, 'note', '') or ''}"

    def _pos(pattern: str) -> bool:
        for m in re.finditer(pattern, t):
            pre = t[max(0, m.start() - 3):m.start()]
            if not re.search(r"不想|不要|不用|无需|避开|别|不", pre):
                return True
        return False

    score = 0.0
    if _pos(r"夜景|江边|江景|夜游|看夜|晚上.*(?:江|景)"):
        if "夜游" in blob or "夜景" in blob:
            score += 3.0
        if _pos(r"江边|江景|珠江|晚上.*江") and ("江" in blob or "游船" in blob):
            score += 4.0
    if _pos(r"看海|海边|海滩|沙滩|海岛|赶海"):
        if re.search(r"海|沙滩|海岛", blob):
            score += 4.0
    if _pos(r"古镇|老街|历史|人文|古建|古村"):
        if re.search(r"古镇|老街|历史|人文|古建|古村", blob):
            score += 2.0
    if _pos(r"拍照|出片|打卡|欧式"):
        if re.search(r"拍照|出片|打卡|欧式|地标", blob):
            score += 2.0
    if _pos(r"爬山|登山|自然|森林|公园"):
        if re.search(r"山|森林|自然|公园", blob):
            score += 2.0
    if _pos(r"亲子|带娃|溜娃|动物园|乐园"):
        if re.search(r"亲子|动物园|乐园", blob):
            score += 2.0
    return score


def _pace_from_text(t: str) -> str:
    """从一句话里读出节奏偏好：紧凑 / 从容 / 未指定。"""
    if re.search(r"紧凑|特种兵|赶一点", t or ""):
        return "compact"
    if re.search(r"从容|悠闲|慢一点|轻松|度假|休闲|不想太赶|别太赶|不太赶|不赶|别太紧|不要太紧", t or ""):
        return "relaxed"
    return ""


def _small_count(s: str) -> int:
    """把“两 / 2 / 十二”这类小数字转成 int，认不出返回 0。"""
    s = (s or "").strip()
    if s.isdigit():
        return int(s)
    if s in _CN_NUM:
        return _CN_NUM[s]
    if len(s) == 2 and s[0] == "十":
        return 10 + _CN_NUM.get(s[1], 0)
    if len(s) == 2 and s[1] == "十":
        return _CN_NUM.get(s[0], 1) * 10
    if len(s) == 3 and s[1] == "十":
        return _CN_NUM.get(s[0], 1) * 10 + _CN_NUM.get(s[2], 0)
    return 0


def _budget_from_text(t: str) -> float:
    """从一句话里读出「人均预算」（元）；没写数字返回 0。

    口径（行程里的 budget 字段统一是人均预算）：
    - 明说“人均 / 每人” → 金额直接当人均，如“人均300”=300；
    - 明说“总预算”或“N 个人预算 X”且有明确人数 → 按人数折算成人均，
      如“两个人预算800”=800/2=400；
    - 只给金额没给人数（“预算400”“控制在400”“400以内”）→ 拿不准就按人均处理。
    - “别太贵 / 省点 / 预算别太高”这类没有金额的说法只走省预算偏好，这里返回 0。
    """
    s = str(t or "").replace(",", "").replace("，", "")
    if not s:
        return 0.0
    amt = r"(\d{2,6})"
    opt = r"(?:约|大概|大约|控制在|压到|压一下到|不超过|最多)?"
    cur = r"(?:元|块钱|块)?"
    # 1) 明说人均/每人：金额就是人均预算
    m = re.search(r"(?:人均|每个人?|平均每人|每人平均)\s*(?:预算)?\s*[：:]?\s*" + opt
                  + r"\s*[¥￥]?\s*" + amt + r"\s*" + cur, s)
    if m:
        return float(m.group(1))
    # 2) 明确总预算 / N 个人预算 X：按人数折算成人均
    m = re.search(r"(\d+|[一二两三四五六七八九十]{1,2})\s*(?:个)?人\s*(?:的)?\s*"
                  r"(?:总)?\s*预算\s*" + opt + r"\s*[¥￥]?\s*" + amt + r"\s*" + cur, s)
    if m:
        n = _small_count(m.group(1))
        total = float(m.group(2))
        return round(total / n, 2) if n >= 1 else total
    m = re.search(r"总预算\s*" + opt + r"\s*[¥￥]?\s*" + amt + r"\s*" + cur, s)
    if m:
        total = float(m.group(1))
        pm = re.search(r"(\d+|[一二两三四五六七八九十]{1,2})\s*(?:个)?人", s)
        n = _small_count(pm.group(1)) if pm else 0
        return round(total / n, 2) if n >= 2 else total
    # 3) 带预算动词/上限词的金额
    m = re.search(r"(?:预算|控制在|压到|压一下到|不超过|最多)\s*" + opt
                  + r"\s*[¥￥]?\s*" + amt + r"\s*" + cur + r"(?:\s*(?:以内|以下))?", s)
    if m:
        return float(m.group(1))
    # 4) 光秃秃的“400以内/400以下”：只认 3 位以上整数，避免把“10元以内”门票当预算
    m = re.search(r"(?<![\d:.\-])" + r"(\d{3,6})" + r"\s*" + cur
                  + r"\s*(?:以内|以下)", s)
    if m:
        return float(m.group(1))
    return 0.0


DINING_ASK_TEXT = ("ℹ 餐饮还没算进预算，想算的话回我一句‘餐饮 100’（按人均每天），"
                   "不回就按不含餐饮算。")
_DINING_KW = r"(?:餐饮|吃饭|餐费|伙食|用餐)"
_DINING_DECLINE_RE = re.compile(
    r"(?:不含|不算|不用算|不计入?|不计|别算|去掉|排除|不用考虑)\s*"
    + _DINING_KW
    + r"|" + _DINING_KW + r"\s*(?:就?不用|不用算|不算|不计|不含|先不用|跳过)"
    + r"|^(?:不用算|不用了?|不用|跳过|免了|算了|不吃|不含餐饮|不算餐饮)[。.!！~]*$")


def _people_from_text(text: str) -> int:
    """从句子里读人数：“两个人 / 2人 / 三位” → 2/2/3；没写返回 0。"""
    m = re.search(r"(\d+|[一二两三四五六七八九十]{1,2})\s*(?:个|位)?人", text or "")
    if not m:
        return 0
    n = _small_count(m.group(1))
    return n if n >= 1 else 0


def _parse_dining_budget(text: str, days: int = 1, people_hint: int = 1):
    """解析用户回复里的餐饮预算，返回 (per_day, total_per_person, people, is_total) 或 None。

    口径：默认“餐饮 100”= 人均每天 ¥100（全程合计 = 100 × 天数）；
    带“总共/一共/总计”时按 总金额 / 人数 / 天数 折算成人均每天。
    没有餐饮关键词或读不出金额时返回 None，绝不把“预算 400”误当餐饮回答。
    """
    s = str(text or "").replace(",", "").replace("，", "")
    if not s or not re.search(_DINING_KW, s):
        return None
    amt_pat = r"[¥￥]?\s*(\d{1,6})\s*(?:元|块钱|块)?"
    opt = r"(?:预算|费用|钱|花销|开销)?\s*(?:人均|每人|平均每人|每个人)?\s*(?:每天|每日|一天)?\s*(?:预算|费用|标准)?\s*"
    m = re.search(_DINING_KW + r"\s*" + opt + amt_pat, s)
    if not m:
        m = re.search(r"(?:人均|每人|平均每人|每个人)\s*" + _DINING_KW + r"\s*" + amt_pat, s)
    if not m:
        # “两个人餐饮总共 600”这类把“总共”夹在关键词后的也认
        m = re.search(_DINING_KW + r"\s*(?:总共|一共|总计|全部)\s*" + amt_pat, s)
    if not m:
        return None
    amount = float(m.group(1))
    if amount <= 0:
        return None
    is_total = bool(re.search(
        r"(?:总共|一共|总计|全部)[^，。；!?！？]{0,10}" + _DINING_KW
        + r"|" + _DINING_KW + r"[^，。；!?！？]{0,10}(?:总共|一共|总计|全部)", s))
    people = _people_from_text(s) or max(1, int(people_hint or 1))
    days = max(1, int(days or 1))
    if is_total:
        total_per_person = round(amount / people, 2)
        per_day = round(total_per_person / days, 2)
    else:
        per_day = round(amount, 2)
        total_per_person = round(per_day * days, 2)
    return per_day, total_per_person, people, is_total


def _dining_ask_suffix(ctx: TripContext, it: Itinerary | None) -> str:
    """首次给出数字预算且用户还没回答过餐饮预算时，在回复末尾补一句询问。

    同一会话只问一次；设 dining_prompt_open=True，下一句若答非所问就关闭，
    不再重复追问。无预算（budget<=0）不问，也不打扰普通行程。
    """
    if not it or not it.days or it.budget <= 0:
        return ""
    if ctx.dining_asked or ctx.dining_decided or ctx.dining_prompt_open:
        return ""
    ctx.dining_asked = True
    ctx.dining_prompt_open = True
    return DINING_ASK_TEXT


def _match_or_hint(name: str, fallback: str = "") -> tuple[object | None, str]:
    """按名字认景点；认不出就返回一句带相近项的话，调用方直接拿去回复。

    加景点和撤景点都要这一步，提示文案也只该有一份。
    """
    hit, alts = match_spot(name)
    if hit:
        return hit, ""
    hint = f"相近的有：{'、'.join(a.name for a in alts)}" if alts else fallback
    return None, f"没找到“{name}”。{hint}"


def _origin_city(text: str) -> str:
    """从"从广州出发""潮州出发"里取出发城市；没提就返回空串。

    用户点名景点时，出发地往往不写在景点列表里——"从广州出发去潮州玩三天"
    这句话里只有潮州的景点，排出来第 1 天就从潮州起手，等于人在广州却被排到
    400 公里外吃早饭。认得出来就按他说的城市出发。
    """
    for c in CITY_CENTER:
        if re.search(rf"[从由]\s*{c}\s*(出发|开始|启程|动身)", text) or re.search(rf"{c}\s*出发", text):
            return c
    return ""


_ORIGIN_SKIP_RE = re.compile(
    r"就在.{0,6}(当地|本地)|当地出发|本地出发|就在当地|就在本地|不用管|不用问|无所谓|随便|跳过")

# 离线地标小表：高校/机场/车站/校区/大学城，覆盖广东 21 市高频起点。
# 只用于“地名→城市”，不联网；匹配时长词优先（如“中山大学珠海校区”先于“中山大学”）。
_ORIGIN_LANDMARKS: dict[str, str] = {
    # 高校及简称
    "中山大学珠海校区": "珠海", "中山大学珠海": "珠海", "中大珠海": "珠海",
    "中山大学": "广州", "中大": "广州",
    "华南理工大学": "广州", "华南理工": "广州", "华工": "广州",
    "华南农业大学": "广州", "华农": "广州",
    "暨南大学": "广州", "暨大": "广州",
    "华南师范大学": "广州", "华南师范": "广州", "华师": "广州",
    "广东工业大学": "广州", "广东工业": "广州", "广工": "广州",
    "广东外语外贸大学": "广州", "广东外语外贸": "广州", "广外": "广州",
    "南方医科大学": "广州", "广州医科大学": "广州", "广州中医药大学": "广州",
    "广州大学": "广州", "广东财经大学": "广州", "广东药科大学": "广州",
    "深圳大学": "深圳", "深大": "深圳",
    "南方科技大学": "深圳", "南科大": "深圳",
    "深圳技术大学": "深圳", "哈尔滨工业大学深圳": "深圳", "港中大深圳": "深圳",
    "北京师范大学珠海": "珠海", "暨南大学珠海": "珠海", "珠海科技学院": "珠海",
    "汕头大学": "汕头", "汕大": "汕头",
    "佛山大学": "佛山", "佛山科学技术学院": "佛山", "顺德职业技术学院": "佛山",
    "韶关学院": "韶关", "嘉应学院": "梅州", "惠州学院": "惠州",
    "韩山师范学院": "潮州", "五邑大学": "江门", "肇庆学院": "肇庆",
    "广东海洋大学": "湛江", "岭南师范学院": "湛江", "广东医科大学": "湛江",
    "广东石油化工学院": "茂名", "东莞理工学院": "东莞",
    "电子科技大学中山学院": "中山", "阳江职业技术学院": "阳江",
    "河源职业技术学院": "河源", "清远职业技术学院": "清远",
    "汕尾职业技术学院": "汕尾", "揭阳职业技术学院": "揭阳",
    "罗定职业技术学院": "云浮",
    # 机场
    "广州白云国际机场": "广州", "白云机场": "广州", "广州机场": "广州",
    "深圳宝安国际机场": "深圳", "宝安机场": "深圳", "深圳机场": "深圳",
    "珠海金湾机场": "珠海", "金湾机场": "珠海", "珠海机场": "珠海",
    "揭阳潮汕国际机场": "揭阳", "揭阳潮汕机场": "揭阳", "潮汕机场": "揭阳",
    "湛江吴川机场": "湛江", "吴川机场": "湛江",
    "惠州平潭机场": "惠州", "平潭机场": "惠州",
    "佛山沙堤机场": "佛山", "沙堤机场": "佛山",
    "韶关丹霞机场": "韶关", "梅州梅县机场": "梅州", "梅县机场": "梅州",
    "汕头外砂机场": "汕头",
    # 火车站 / 高铁站
    "广州南站": "广州", "广州东站": "广州", "广州站": "广州",
    "广州白云站": "广州", "白云站": "广州", "广州北站": "广州", "庆盛站": "广州",
    "深圳北站": "深圳", "福田站": "深圳", "深圳站": "深圳", "深圳东站": "深圳",
    "光明城站": "深圳", "坪山站": "深圳",
    "珠海站": "珠海", "珠海北站": "珠海", "唐家湾站": "珠海", "横琴站": "珠海",
    "佛山西站": "佛山", "佛山站": "佛山", "顺德站": "佛山", "三水南站": "佛山", "容桂站": "佛山",
    "潮汕站": "潮州", "潮州站": "潮州", "饶平站": "潮州",
    "汕头站": "汕头", "汕头南站": "汕头", "潮阳站": "汕头",
    "揭阳站": "揭阳", "揭阳机场站": "揭阳", "普宁站": "揭阳",
    "惠州北站": "惠州", "惠州站": "惠州", "惠州南站": "惠州", "惠阳站": "惠州",
    "东莞站": "东莞", "东莞南站": "东莞", "虎门站": "东莞", "常平站": "东莞",
    "中山站": "中山", "中山北站": "中山", "小榄站": "中山",
    "江门站": "江门", "江门东站": "江门", "新会站": "江门", "开平南站": "江门",
    "肇庆东站": "肇庆", "肇庆站": "肇庆", "四会站": "肇庆",
    "清远站": "清远", "英德西站": "清远",
    "韶关站": "韶关", "韶关东站": "韶关", "丹霞山站": "韶关",
    "梅州西站": "梅州", "梅州站": "梅州", "兴宁站": "梅州",
    "河源东站": "河源", "河源站": "河源", "龙川西站": "河源",
    "汕尾站": "汕尾", "鲘门站": "汕尾",
    "阳江站": "阳江", "阳西站": "阳江",
    "湛江西站": "湛江", "湛江站": "湛江", "吴川站": "湛江",
    "茂名站": "茂名", "茂名西站": "茂名", "电白站": "茂名",
    "云浮东站": "云浮", "云浮站": "云浮",
    "大学城": "广州", "广州大学城": "广州",
    "北京路": "广州", "北京路步行街": "广州",
}
_ORIGIN_LANDMARK_KEYS = sorted(_ORIGIN_LANDMARKS, key=len, reverse=True)

# 外省城市/省份提示：只用于给“只能按省内算”的明确提示，不作为起点。
_OUTSIDE_ORIGIN_HINTS = (
    "北京", "上海", "天津", "重庆", "香港", "澳门", "台湾", "内蒙古",
    "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏", "浙江", "安徽",
    "福建", "江西", "山东", "河南", "湖北", "湖南", "广西", "海南",
    "四川", "贵州", "云南", "西藏", "陕西", "甘肃", "青海", "宁夏", "新疆",
    "石家庄", "太原", "呼和浩特", "沈阳", "大连", "长春", "哈尔滨",
    "南京", "苏州", "无锡", "杭州", "宁波", "温州", "合肥", "福州", "厦门",
    "泉州", "南昌", "济南", "青岛", "郑州", "武汉", "长沙", "南宁", "桂林",
    "海口", "三亚", "成都", "贵阳", "昆明", "拉萨", "西安", "兰州", "西宁",
    "银川", "乌鲁木齐", "台北",
)


def _build_district_city_map() -> dict[str, str]:
    """从 SPOTS 的 district 字段建“区县→城市”映射；多市同名标空串（不猜）。"""
    raw: dict[str, set[str]] = {}
    for s in SPOTS:
        d = (s.district or "").strip()
        if not d:
            continue
        variants = {d}
        cur = d
        for _ in range(2):
            nxt = re.sub(r"(街道|区|县|市|镇)$", "", cur)
            if nxt == cur:
                break
            cur = nxt
            variants.add(nxt)
        for v in variants:
            if len(v) >= 2:
                raw.setdefault(v, set()).add(s.city)
    return {k: (next(iter(v)) if len(v) == 1 else "") for k, v in raw.items()}


_DISTRICT_CITY: dict[str, str] = _build_district_city_map()
_DISTRICT_KEYS = sorted(_DISTRICT_CITY, key=len, reverse=True)


def _landmark_city(text: str) -> str:
    for k in _ORIGIN_LANDMARK_KEYS:
        if k in text:
            return _ORIGIN_LANDMARKS[k]
    return ""


def _district_city(text: str) -> tuple[str, bool]:
    """返回 (城市, 是否命中区县)；命中多市同名区但无法消歧时返回 ("", True)。"""
    for k in _DISTRICT_KEYS:
        if k in text:
            return _DISTRICT_CITY[k], True
    return "", False


def _outside_origin_hint(text: str) -> bool:
    s = clean_origin_address(text)
    if not s:
        return False
    # 广州“北京路”是本市地标，不是外省
    if s.startswith("北京路"):
        return False
    return any(h in s for h in _OUTSIDE_ORIGIN_HINTS)


def _origin_pick(text: str) -> tuple[str, bool]:
    """解析用户对“从哪个城市出发”的回答：返回 (城市, 是否明确就在当地)。

    优先级：原有城市出发 → 景点 → 区县 → 离线地标（高校/机场/车站）→
    高德地理编码兜底；原有“广州出发/从佛山出发/城市名”行为不变。
    """
    t = (text or "").strip()
    if _ORIGIN_SKIP_RE.search(t) or re.fullmatch(r"(不用|不用了|算了|跳过|不了)[。.!！~]*", t):
        return "", True
    # 1) 原有显式城市出发：“从广州出发”“潮州出发”
    city = _origin_city(t)
    if city:
        return city, False
    # 2) 景点名：“广州塔出发”“潮州古城出发”
    for sp in match_spots_in_text(t):
        if sp.city in CITY_CENTER:
            return sp.city, False
    # 3) 文本里直接写了广东城市名：先看是否被地标包住（“中山大学”不能当成中山市）
    in_text = next((c for c in CITY_CENTER if c in t), "")
    if in_text:
        lm = _landmark_city(t)
        return (lm or in_text), False
    # 4) 区县（“天河区出发/天河出发/南山出发”）；多市同名不猜
    dcity, dmatch = _district_city(t)
    if dmatch:
        return (dcity, False) if dcity else ("", False)
    # 5) 离线地标：高校/机场/车站/大学城
    lm = _landmark_city(t)
    if lm:
        return lm, False
    # 6) 明确的外省地名：安静回落为没认出（由 _resolve_pending 给专门提示）
    if _outside_origin_hint(t):
        return "", False
    # 7) 高德地理编码兜底（省内 + 缓存 + 1.8s 超时，失败安静回落）
    gcity = geocode_city(t)
    if gcity:
        return gcity, False
    return "", False


_ORIGIN_DEPART_RE = re.compile(
    r"(?:从|由|在|于)?\s*([\u4e00-\u9fa5A-Za-z0-9]{2,20}?)\s*(?:出发|开始|启程|动身)")


def _origin_point_for_text(text: str, city: str) -> dict | None:
    """从用户原话里解析起点地标坐标；纯城市名/解析失败返回 None（回退市中心）。"""
    if not city:
        return None
    cleaned = clean_origin_address(text)
    if not cleaned or cleaned in (city, city + "市"):
        return None
    p = resolve_origin_point(text)
    if p and p.get("city") == city:
        return p
    return None


def _origin_from_text(text: str) -> tuple[str, dict | None]:
    """从一句话里同时取出发城市和起点坐标。

    先认“从广州出发/广州出发”等原有城市写法（纯城市不取坐标，走市中心）；
    再认“华南农业大学出发/天河客运站出发”这类地标/区县写法，能拿到坐标就带上。
    """
    t = (text or "").strip()
    org = _origin_city(t)
    if org:
        return org, _origin_point_for_text(t, org)
    m = _ORIGIN_DEPART_RE.search(t)
    if not m:
        return "", None
    cand = clean_origin_address(m.group(1)) or m.group(1).strip()
    city = _landmark_city(cand)
    if not city:
        city = next((c for c in CITY_CENTER if c in cand), "")
    if not city:
        hit, _ = match_spot(cand)
        if hit:
            city = hit.city
    if not city:
        p = resolve_origin_point(cand)
        if p:
            city = p.get("city") or ""
    if city in CITY_CENTER:
        return city, _origin_point_for_text(cand, city)
    return "", None


def _ask_origin(ctx: TripContext, req: dict) -> str:
    """规划前的起点闸门：没给出发城市就先问一句，绝不静默假定起点。

    给 2~3 个快捷选项（Web 端把【点选】行渲染成可点胶囊），也允许回“就在当地/不用管”，
    那就在行程总览里标明起点按首站城市算。
    """
    ctx.pending_plan = dict(req)
    first_city = ""
    for n in _split_spot_names(req.get("spots", "")):
        hit, _ = match_spot(n)
        if hit:
            first_city = hit.city
            break
    opts = ["广州出发", "深圳出发"]
    if first_city and first_city not in ("广州", "深圳"):
        opts.append(f"就在{first_city}当地")
        local_hint = f"按首站（{first_city}）当地出发算，行程里会标明"
    else:
        opts.append("就在当地")
        local_hint = "按首站城市当地出发算，行程里会标明"
    return ("先确认一下：你们从哪个城市出发？（跨城第 1 天的高铁/车程和路线都按起点算）\n"
            "- 直接回城市名就行，例如“佛山出发”\n"
            f"- 不想说起点就回“就在当地”，我{local_hint}\n"
            f"【点选】{'｜'.join(opts)}")


def _plan_guard(ctx: TripContext, spots_str: str, days, date: str = "", pace: str = "",
                budget: float = 0.0, origin: str = "", text: str = "",
                companion_arg: str = "") -> str:
    """所有规划入口的统一闸门：起点明确（句子里说了 / 本会话确认过 / 用户选了就在当地）才排。

    规则路由（_direct_plan、_rule_turn）和 LLM 工具调用（_dispatch 的 plan_trip）
    都走这里，别各写一套。人群画像和偏好微调也在这里统一从用户原话里记下来
    （显式说了就覆盖旧的，没说就留给 tool_plan_trip 从景点隐式推断）。
    """
    t = text or ""
    keys, said = companion.detect_explicit(t)
    ks_arg = companion.normalize_keys(companion_arg)
    if ks_arg:
        ctx.companion_keys, ctx.companion, ctx.companion_explicit = ks_arg, ks_arg[0], True
        ctx.companion_said = said or "、".join(companion.PROFILES_MAP[k].label for k in ks_arg)
    elif keys:
        ctx.companion_keys, ctx.companion = keys, keys[0]
        ctx.companion_explicit, ctx.companion_said = True, said
    pref = companion.parse_pref_changes(t)
    if pref:
        ctx.companion_prefs = companion.merge_prefs(ctx.companion_prefs, pref)
    org_text, org_point = _origin_from_text(t)
    org = (origin or "").strip() or org_text or ctx.origin_city
    if org in CITY_CENTER:
        if org_point:
            ctx.origin_point = org_point
        elif org_text or (origin and origin != ctx.origin_city):
            # 明确只说了城市名（没给地标）：清掉旧地标坐标，按市中心算
            ctx.origin_point = None
        if origin and origin == ctx.origin_city and ctx.origin_point:
            # 沿用会话里同城已确认的起点地标（如后续只说“广州出发”重排）
            pass
        ctx.origin_city, ctx.origin_local, ctx.pending_plan = org, False, None
        return tool_plan_trip(ctx, spots_str, days, date, pace, budget, origin=org,
                              companion_arg=companion_arg)
    if org:      # LLM 给了个广东省外的城市：不能当地图锚点，退回问一句
        ctx.origin_city, ctx.origin_point = "", None
        msg = _ask_origin(ctx, {"spots": spots_str, "days": days, "date": date or "",
                                "pace": pace, "budget": budget})
        return f"“{org}”不在广东 21 个地级市里，起点暂时只能按省内城市算。\n" + msg
    if not ctx.origin_local:
        return _ask_origin(ctx, {"spots": spots_str, "days": days,
                                 "date": date or "", "pace": pace, "budget": budget})
    ctx.pending_plan = None
    return tool_plan_trip(ctx, spots_str, days, date, pace, budget, origin="",
                          companion_arg=companion_arg)


def _ctx_companion_prefs(ctx: TripContext) -> dict | None:
    """当前会话生效的人群适配参数（显式人群优先，否则沿用行程上的隐式画像）。"""
    info = None
    if ctx.companion_explicit and ctx.companion_keys:
        info = companion.explicit_info(ctx.companion_keys, ctx.companion_said)
    elif ctx.itinerary is not None and getattr(ctx.itinerary, "companion_info", None):
        info = ctx.itinerary.companion_info
    if not info and not ctx.companion_prefs:
        return None
    eff = companion.effective(info or {}, ctx.companion_prefs)
    return {"prefer_tags": eff["prefer_tags"], "prefer_kw": eff["prefer_kw"],
            "avoid_tags": eff["avoid_tags"], "avoid_kw": eff["avoid_kw"],
            "save_money": eff["save_money"]}


def _activate_trip(ctx: TripContext, it: Itinerary) -> None:
    """采用已有方案/恢复存档后，把起点和人群状态同步回会话。"""
    local = bool(getattr(it, "origin_local", False))
    ctx.origin_local = local
    ctx.origin_city = "" if local else (it.origin_city or "")
    ctx.origin_point = None if local else getattr(it, "origin_point", None)
    _sync_ctx_companion(ctx, it)


def _sync_ctx_companion(ctx: TripContext, it: Itinerary) -> None:
    """把行程上的人群画像同步回会话状态（采用方案/恢复存档后用）。"""
    info = getattr(it, "companion_info", None) or {}
    ctx.companion = getattr(it, "companion", "") or ""
    ctx.companion_prefs = dict(getattr(it, "companion_prefs", None) or {})
    if info.get("mode") == "explicit" and info.get("members"):
        ctx.companion_keys = [m["key"] for m in info["members"]]
        ctx.companion_explicit = True
        ctx.companion_said = info.get("said", "") or "、".join(m["label"] for m in info["members"])
    elif info.get("members"):
        ctx.companion_keys, ctx.companion_explicit, ctx.companion_said = [], False, ""


def tool_plan_trip(ctx: TripContext, spots: str, days: int | None = None,
                   date: str = "", pace: str = "", budget: float = 0.0,
                   origin: str = "", companion_arg: str = "") -> str:
    names = _split_spot_names(spots)
    if not names:
        return ("还没说去哪些景点。在地图上点几个，或者说“推荐 广州”，"
                "我先列一串出来给你挑。")
    dm = re.search(r"(\d{4}-\d{2}-\d{2})", date or "")
    start_date = dm.group(1) if dm else None
    pace_given = pace in ("compact", "standard", "relaxed")
    pace = pace if pace_given else "standard"
    resolved: list = []
    miss_detail: list[str] = []
    for n in names:
        spot, alts = match_spot(n)
        if spot:
            resolved.append(spot)
        else:
            miss_detail.append(f"{n}→{'/'.join(a.name for a in alts) or '无相近项'}")
    if not resolved:
        return ("❌ 没有匹配到任何景点。未识别："
                f"{'; '.join(miss_detail)}。可先说“推荐 城市”让我列出该市景点。")
    out = []
    if miss_detail:
        out.append(f"⚠ 未识别（已跳过）：{'; '.join(miss_detail)}")
    # 人群画像：显式说法优先，否则根据已选景点隐式推断
    ks = companion.normalize_keys(companion_arg)
    if ks:
        ctx.companion_keys, ctx.companion = ks, ks[0]
        ctx.companion_explicit, ctx.companion_said = True, "、".join(companion.PROFILES_MAP[k].label for k in ks)
    info = (companion.explicit_info(ctx.companion_keys, ctx.companion_said)
            if ctx.companion_explicit and ctx.companion_keys
            else companion.infer(resolved))
    start_point = None
    if origin in CITY_CENTER and not ctx.origin_local and ctx.origin_point:
        op = ctx.origin_point
        if op.get("city") == origin:
            try:
                start_point = GeoPoint(f"{origin}出发地", origin,
                                       float(op["lat"]), float(op["lng"]))
            except (KeyError, TypeError, ValueError):
                start_point = None
    it = plan_route(resolved, days=days, start_date=start_date, pace=pace,
                    start_city=origin or None, budget=float(budget or 0),
                    start_point=start_point,
                    companion=info.get("primary", ""), companion_info=info,
                    companion_prefs=ctx.companion_prefs)
    it.pace_user_set = pace_given
    # 显式人群会替换冲突景点并调整节奏；隐式推断只做标注，不替换用户选的点。
    # 首次展示给用户（ctx.itinerary 还是空/旧行程不会在附件里出现）：内部换点只记结果，
    # 不写“去掉X，换成Y”，避免用户还没见过 X 就看到“去掉了 X”。
    first_show = ctx.itinerary is None
    it, _ = companion.annotate(it, info, ctx.companion_prefs,
                               allow_swap=bool(ctx.companion_explicit and ctx.companion_keys),
                               allow_pace=not pace_given, first_result=first_show)
    if origin and origin in CITY_CENTER:
        ctx.origin_city, ctx.origin_local = origin, False
        ctx.origin_point = it.origin_point if getattr(it, "origin_point", None) else None
    elif ctx.origin_local:
        ctx.origin_point = None
    # 起点按首站城市算时（用户说"就在当地"）要留在行程上，行程书总览里标明
    it.origin_local = bool(ctx.origin_local and not (origin or ""))
    it.pace_user_set = pace_given
    ctx.itinerary = it
    ctx.bundle = report.ReportBundle(itinerary=it)
    if not ctx.companion_explicit and info.get("primary"):
        ctx.companion = info["primary"]
    ctx.rev += 1
    start_note = (f"（起点按首站 {it.origin_city} 当地算）" if it.origin_local
                  else f"（从 {it.origin_city} 出发）")
    out.insert(0, f"已为 {len(resolved)} 个景点规划 {len(it.days)} 天行程{start_note}：")
    out.append(format_itinerary(it))
    # 有日期时逐日附上天气+客流（快接口，失败不影响行程）
    if it.start_date:
        days = it.days[:4]

        def _wx(d) -> str:
            try:
                return re.sub(r"\s+", " ", cached_weather(d.cities[0], d.date).split("\n")[0])
            except Exception:
                return ""

        # 逐日天气彼此独立，串行查一天要等一次往返；并发完再按日期顺序拼
        with ThreadPoolExecutor(max_workers=min(4, len(days))) as ex:
            wx_lines = [x for x in ex.map(_wx, days) if x]
        if wx_lines:
            out.append("\n🌦 逐日天气：\n  " + "\n  ".join(wx_lines))
    ask = _dining_ask_suffix(ctx, it)
    if ask:
        out.append(ask)
    return "\n".join(out)


def tool_set_companion(ctx: TripContext, companion_arg: str = "", prefer: str = "",
                       avoid: str = "", save_money: bool = False, text: str = "",
                       budget: float = 0.0) -> str:
    """后续对话改人群 / 改偏好 / 改预算：以最新明确说法为准，立刻重排当前行程并说清改了什么。

    还没行程时只记下，等规划时生效。
    """
    keys, said = companion.detect_explicit(text or "")
    ks = companion.normalize_keys(companion_arg)
    if ks:
        keys, said = ks, (text or "、".join(companion.PROFILES_MAP[k].label for k in ks))
    pref = companion.merge_prefs(companion.prefs_from_keywords(prefer, avoid, save_money),
                                 companion.parse_pref_changes(text or ""))
    budget = float(budget or 0) or _budget_from_text(text or "")
    if not keys and not pref and not ctx.companion_keys and budget <= 0:
        return ("要改成哪类人群？可选：亲子 / 情侣 / 同学朋友 / 带老人 / 独自；"
                "也可以补偏好，比如“不想去主题乐园”“多安排夜景”“预算省点”。")
    if keys:
        ctx.companion_keys, ctx.companion = keys, keys[0]
        ctx.companion_explicit, ctx.companion_said = True, said
    if pref:
        ctx.companion_prefs = companion.merge_prefs(ctx.companion_prefs, pref)
    it = ctx.itinerary
    if not (it and it.days):
        labs = "+".join(companion.PROFILES_MAP[k].label for k in ctx.companion_keys) or ctx.companion or "当前偏好"
        extra = ("；偏好：" + "、".join(ctx.companion_prefs.get("labels") or [])) if ctx.companion_prefs.get("labels") else ""
        extra += (f"；预算 ¥{budget:g}/人" if budget > 0 else "")
        return f"已记下：之后排行程按{labs}出行来安排{extra}。告诉我景点和天数就能排。"
    keep = keys or (ctx.companion_keys if ctx.companion_explicit else None)
    new_it, line, _ = companion.revise(it, ctx.companion_prefs,
                                       explicit_keys=keep,
                                       explicit_text=said or ctx.companion_said, new_pref=pref,
                                       budget=budget)
    ctx.itinerary = new_it
    ctx.bundle = report.ReportBundle(itinerary=new_it)
    ctx.companion = new_it.companion or ctx.companion
    ctx.rev += 1
    reply = line + "\n\n" + format_itinerary(new_it)
    ask = _dining_ask_suffix(ctx, new_it) if budget > 0 else ""
    if ask:
        reply += "\n\n" + ask
    return reply


def tool_add_spot(ctx: TripContext, spot: str = "", day: int = 0) -> str:
    """把景点加进当前行程的某一天；day 为空时挑景点最少的那天。

    和 UI 上的“一键加进行程”走同一个 planner.insert_spot，只重排目标那天，
    这样对话改和点按钮改的结果不会对不上。
    """
    from .planner import insert_spot

    it = ctx.itinerary
    if not it or not it.days:
        return "现在还没有行程。先告诉我景点和天数，路线排好之后再加会更稳。"
    name = (spot or "").strip()
    if not name:
        return "要加哪个景点？说个名字就行。"
    hit, miss = _match_or_hint(name, "可以先用“推荐 城市”看看当地有哪些景点")
    if not hit:
        return miss
    if not day:
        day = min(it.days, key=lambda d: len(d.visits)).index
    try:
        it, msg = insert_spot(it, int(day), hit)
    except ValueError as e:
        return f"加不进去：{e}"
    ctx.itinerary = it
    ctx.bundle = report.ReportBundle(itinerary=it)
    ctx.rev += 1
    d = next((x for x in it.days if x.index == int(day)), None)
    tail = (f"当天：{' → '.join(v.spot.name for v in d.visits)}"
            f"（{d.start_time}-{d.end_time}）") if d else ""
    out = f"{msg}。{tail}"
    if companion.refresh(it) and it.companion_note:
        out += f"\n{it.companion_note}"
    return out


def tool_remove_spot(ctx: TripContext, spot: str = "", day: int = 0) -> str:
    """把景点从行程里撤掉；不给 day 就自动找它在哪一天。"""
    from .planner import remove_spot

    it = ctx.itinerary
    if not it or not it.days:
        return "现在还没有行程可改。"
    name = (spot or "").strip()
    if not name:
        return "要撤掉哪个景点？说个名字就行。"
    hit, miss = _match_or_hint(name)
    if not hit:
        return miss
    if not day:
        day = next((d.index for d in it.days if any(v.spot.id == hit.id for v in d.visits)), 0)
        if not day:
            now = "、".join(v.spot.name for d in it.days for v in d.visits)
            return f"“{hit.name}”不在当前行程里。现在是：{now}"
    try:
        it, msg = remove_spot(it, int(day), hit.id)
    except ValueError as e:
        return f"撤不掉：{e}"
    ctx.itinerary = it
    ctx.bundle = report.ReportBundle(itinerary=it)
    ctx.rev += 1
    if companion.refresh(it) and it.companion_note:
        msg += f"\n{it.companion_note}"
    return msg


def tool_recommend(ctx: TripContext, city: str = "", tag: str = "") -> str:
    city = city.strip() or None
    spots = recommend(city=city, tag=tag.strip() or None, limit=8)
    if not spots:
        return f"没有找到{city or ''}的景点，试试其他城市。"
    prefs = _ctx_companion_prefs(ctx)
    if prefs:
        from .companion import score_spot
        scored = [(score_spot(s, prefs), s) for s in spots]
        safe = [x for x in scored if x[0] > -50]
        if safe:
            safe.sort(key=lambda x: -x[0])
            spots = [s for _, s in safe]
    lines = [f"📍 {city or '广东'}推荐景点" + (f"（标签：{tag}）" if tag else "") + "："]
    for s in spots:
        lines.append(f"  - {s.name}（{s.city}）· {s.duration_h:g}h · {s.ticket_str} · {'/'.join(s.tags[:3])}")
    lines.append("\n把想去的景点发给我，我来规划路线～")
    return "\n".join(lines)


def tool_search_food(ctx: TripContext, city: str) -> str:
    city = city.strip()
    if city not in CITY_FOOD and len(city) >= 2:
        # 景点名 → 城市
        hit = {s.city for s in SPOTS if city in s.name or city in s.city}
        city = sorted(hit)[0] if len(hit) == 1 else city
    results = search_food_online(city)
    summary = summarize_food(city, results, city_food_line(city, 4))
    if ctx.bundle:
        ctx.bundle.food_blocks.append((city, summary))
    return format_food(city, results, summary, city_food_line(city, 4))


def tool_search_guides(ctx: TripContext, spot: str) -> str:
    spot = spot.strip()
    m, alts = match_spot(spot)
    name = m.name if m else spot
    results, site_links = search_guides_online(name)
    summary = summarize_guides(name, results)
    if ctx.bundle:
        ctx.bundle.guide_blocks.append((name, summary, [r.url for r in results[:3]]))
    lines = [f"📖 “{name}”攻略聚合（来源：小红书/马蜂窝/携程/知乎）\n", summary]
    if results:
        lines.append("\n相关链接：")
        lines.extend(f"  - {r.title}\n    {r.url}" for r in results[:4])
    lines.append("\n站内直达：")
    lines.extend(f"  - {n}：{u}" for n, u in site_links)
    return "\n".join(lines)


def tool_prepare_order(ctx: TripContext, spot: str, date: str = "", count: int = 1) -> str:
    m, alts = match_spot(spot)
    if not m:
        return f"❌ 未找到景点“{spot}”，相近：{'、'.join(a.name for a in alts) or '无'}"
    if not date:
        date = (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d")
    try:
        draft = booking.create_order(m, date, count)
    except ValueError as e:
        return f"❌ {e}"
    ctx.last_order_id = draft.order_id
    return booking.format_order(draft)


def tool_confirm_order(ctx: TripContext, order_id: str = "") -> str:
    oid = order_id.strip() or ctx.last_order_id or ""
    if not oid:
        drafts = booking.list_orders()
        if not drafts:
            return "当前没有订单。先用“订票 景点名”生成订单草稿。"
        oid = drafts[0].order_id
    return booking.confirm_order(oid, open_browser=False)


def _chat_report_text(it: Itinerary, bundle: report.ReportBundle, exported: tuple,
                      pdf_pending: bool = False) -> str:
    """对话里直接读的文本版行程书（总览 + 逐日 + 比价 + 订票清单 + 提示 + 文件）。

    Web 端 md() 只认 **加粗** / # 标题 / - 列表，裸链接由 linkify 变成可点，
    所以不用 Markdown 表格语法，明细用 “- 时间 景点｜门票｜说明” 一行一条。
    文本里只写导出文件名（直开按钮由 /api/export 的 files 字段给）。
    """
    from pathlib import Path

    lines: list[str] = ["# 🌏 广东行程规划书"]
    span = f" · {it.start_date} 出发" if it.start_date else ""
    route = " → ".join(dict.fromkeys(c for d in it.days for c in d.cities))
    lines.append(f"**{len(it.days)} 天 · {len(it.spot_list())} 个景点 · 约 {it.total_km:g} km · "
                 f"门票预估 ¥{it.ticket_total:g}/人（{TICKET_PRICE_NOTE}）{span}**"
                 + (f"\n- 💰 {budget_overview(it)}" if it.budget > 0 else ""))
    org = origin_label(it)
    if org:
        lines.append(f"- 起点：{org}")
    if route:
        lines.append(f"- 线路：{route}")
    if getattr(it, "companion_note", ""):
        lines.append(f"- {it.companion_note}")

    lines.append("")
    lines.append("# 🗺 逐日安排")
    for d in it.days:
        date_tag = f"{d.date_label} · " if d.date_label else ""
        lines.append(f"**第 {d.index} 天**（{date_tag}{d.start_time}-{d.end_time} · {d.km:g}km · {d.route_label}）")
        for v in d.visits:
            note = v.spot.note + ("；需提前订票" if v.spot.need_book else "")
            lines.append(f"- {v.arrive}-{v.leave} **{v.spot.name}**（{v.spot.city}）"
                         f"｜门票 {v.spot.ticket_str}｜{note}")
            tline = transport_line(v.seg)
            if tline:
                lines.append(f"  - {tline}")
        if d.transfer_to:
            when = d.transfer_span or "次日一早"
            lines.append(f"- {when} ⇢ 转场 {d.transfer_to}｜车程约 {_fmt_duration(d.transfer_min)}"
                         f" / {d.transfer_km:g}km，建议高铁")
        if d.lunch:
            lines.append(f"- 🍜 午餐：{d.lunch}")
        if d.dinner:
            lines.append(f"- 🍚 晚餐：{d.dinner}")
        stay = stay_hint(d, it.days[d.index] if d.index < len(it.days) else None)
        if stay:
            lines.append(f"- 🏨 {stay['text']}")

    if bundle.compare_blocks:
        lines.append("")
        lines.append("# 💰 门票比价（实时联网参考）")
        for b in bundle.compare_blocks:
            links = b.get("links") or {}
            plat = " ｜ ".join(f"{label} {links[k]}" for k, label in report.COMPARE_PLATFORMS
                               if links.get(k))
            lines.append(f"- {b.get('spot', '')}｜{report.compare_price_text(b)}｜{plat}")
        lines.append("（实时价随季节/票种波动，以平台当日实价为准）")

    if it.book_spots:
        lines.append("")
        lines.append("# 🎫 订票清单")
        lines.extend(f"- {n}" for n in dict.fromkeys(it.book_spots))
    if it.warnings:
        lines.append("")
        lines.append("# ⚠️ 提示")
        lines.extend(f"- {w}" for w in it.warnings)

    lines.append("")
    lines.append("# 📎 已导出文件")
    for p in exported or ():
        if not p:
            continue
        kind = Path(p).suffix.lstrip(".").lower()
        label = {"html": "网页版", "md": "Markdown 版", "pdf": "PDF 版"}.get(kind, kind)
        lines.append(f"- {label}： {Path(p).name}")
    if pdf_pending:
        lines.append("- PDF 版：后台生成中，好了会单独发你一条带打开按钮的消息")
    lines.append("（网页版 / PDF 可直接转发给同行伙伴；价格与车次以平台当日为准）")
    return "\n".join(lines)


def tool_export_report(ctx: TripContext, with_pdf: bool = True) -> str:
    """导出行程书。with_pdf=False 只出 md/html，PDF 交给调用方后台补。"""
    if not ctx.itinerary:
        if ctx.options:   # 有方案未采用 → 自动采用第一个
            tool_adopt_option(ctx, ctx.options[0][0])
        else:
            return "还没有行程。先发给我一些景点（或说“三水区一日游 漂流爬山”拿现成方案）"
    it = ctx.itinerary
    bundle = ctx.bundle
    if bundle is None:
        # 记回会话里：导一次已经抓过天气/高铁/配图/住宿，再导一次不该重抓。
        # 行程一改（规划/加景点/撤景点/重排）都会换新的 bundle，不会用旧块。
        bundle = ctx.bundle = report.ReportBundle(itinerary=it)

    def _weather_blocks() -> list[tuple[str, str]]:
        if bundle.weather_blocks or not it.start_date:
            return []
        days = it.days[:5]

        def one(d):
            try:
                return (f"第{d.index}天 · {d.cities[0]} · {d.date}",
                        cached_weather(d.cities[0], d.date))
            except Exception:
                return None

        # 逐日天气彼此独立，串行一条就是一次往返
        with ThreadPoolExecutor(max_workers=min(4, len(days) or 1)) as ex:
            return [x for x in ex.map(one, days) if x]

    def _train_blocks() -> list[str]:
        if bundle.train_blocks:
            return []
        seq = list(dict.fromkeys(c for d in it.days for c in d.cities))
        legs: list[tuple[str, str, str | None]] = []
        for a, b in zip(seq, seq[1:]):
            if len(legs) >= 3:      # 四城三天以内够用；再多行程书里也读不下去
                break
            date = next((d.date for d in it.days if b in d.cities and d.date), "")
            legs.append((a, b, date or None))
        if not legs:
            return []

        def one(leg: tuple[str, str, str | None]) -> str:
            a, b, date = leg
            try:
                return query_trains(a, b, date)
            except Exception as e:
                return f"{a} → {b} 查询失败：{e}"

        # 多段城际查询互不依赖，并发执行。
        # 最多三路：12306 按出口 IP 限流，再多就是自己撞风控。
        with ThreadPoolExecutor(max_workers=min(3, len(legs))) as ex:
            return list(ex.map(one, legs))

    def _image_blocks() -> list[tuple[str, str]]:
        if bundle.image_blocks:
            return []
        spots = list({s.id: s for s in it.spot_list()}.values())

        def _thumb(s) -> tuple[str, str] | None:
            try:
                imgs = spot_images(s, 1)
                return (s.name, imgs[0]["thumb"]) if imgs else None
            except Exception:
                return None

        # 每个景点一次图搜（冷启动 1 秒级），8 个景点串着抓要等到怀疑没反应
        with ThreadPoolExecutor(max_workers=min(4, len(spots) or 1)) as ex:
            return [x for x in ex.map(_thumb, spots) if x]

    def _hotel_scope() -> str:
        """住宿缓存键里的"日期 + 偏好"：同一座城市换日期、换节奏就该重算。"""
        ds = [d.date for d in it.days if d.date]
        bits: list[str] = []
        if ds:
            bits.append(f"{ds[0]}~{ds[-1]}" if len(ds) > 1 else ds[0])
        if it.pace and it.pace != "standard":
            bits.append(f"节奏:{it.pace}")
        if it.budget:
            bits.append(f"预算:{int(it.budget)}")
        return " ".join(bits)

    def _hotel_blocks() -> list[tuple[str, str]]:
        if bundle.hotel_blocks:
            return []
        scope = _hotel_scope()
        cities = overnight_cities(it)[:2]

        def one(c: str):
            try:
                return (c, suggest_hotels(c, scope=scope))
            except Exception:
                return None

        # 两城过夜的搜索与总结互不依赖，并发查询。
        if len(cities) > 1:
            with ThreadPoolExecutor(max_workers=len(cities)) as ex:
                return [x for x in ex.map(one, cities) if x]
        return [x for x in (one(c) for c in cities) if x]

    def _compare_blocks() -> list[dict]:
        """门票比价板块：只列收费景点（ticket>0），去重，保留行程里的出现顺序。"""
        if bundle.compare_blocks:
            return []
        spots = list({s.id: s for s in it.spot_list()}.values())
        paid = [s for s in spots if s.ticket > 0]
        if not paid:
            return []

        def one(s):
            try:
                return booking.compare_data(s.name)
            except Exception:
                return None

        # 每个景点一次实时查价 + 直达解析（单次 2~3 秒），景点间并发；
        # 同一景点 30 分钟内走 compare_data 缓存，重复导出/先问过价都不再联网。
        with ThreadPoolExecutor(max_workers=min(4, len(paid))) as ex:
            return [x for x in ex.map(one, paid) if x]

    # 天气、高铁、配图、住宿、比价互不依赖，并发执行。
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(f) for f in (_weather_blocks, _train_blocks,
                                       _image_blocks, _hotel_blocks, _compare_blocks)]
        weather_b, train_b, image_b, hotel_b, compare_b = (f.result() for f in futs)
    bundle.weather_blocks = bundle.weather_blocks or weather_b
    bundle.train_blocks = bundle.train_blocks or train_b
    bundle.image_blocks = bundle.image_blocks or image_b
    bundle.hotel_blocks = bundle.hotel_blocks or hotel_b
    bundle.compare_blocks = bundle.compare_blocks or compare_b

    drafts = booking.list_orders()
    if drafts:
        bundle.order_lines = [
            f"{d.order_id} {d.spot_name} ×{d.count} {d.date} ¥{d.total_est:g}（{d.status_cn()}）"
            for d in drafts
        ]
    result = report.export_report(bundle, with_pdf=with_pdf)
    md, htmlp = result[0], result[1]
    pdfp = result[2] if len(result) > 2 else None
    ctx.last_export = (md, htmlp) if pdfp is None else (md, htmlp, pdfp)
    # 对话里直接给可读的文本版行程书，不只给本机文件路径；
    # HTML/PDF/MD 的直开按钮由调用方（/api/export 的 files 字段）按导出文件给。
    return _chat_report_text(it, bundle, ctx.last_export,
                             pdf_pending=(not with_pdf and pdfp is None))


# ------------------------------------------------------------------ 工具注册
def _spec(name: str, desc: str, params: dict, required: list[str]) -> dict:
    return {"type": "function",
            "function": {"name": name, "description": desc,
                         "parameters": {"type": "object", "properties": params, "required": required}}}


TOOL_SPECS = [
    _spec("plan_trip", "规划广东多日游路线。spots为景点名列表；days为天数；date为出发日期YYYY-MM-DD；"
          "pace为节奏: compact/standard/relaxed；budget为人均预算(元)；"
          "origin为出发城市（用户说“从广州出发”/“广州出发”时填广州）。"
          "用户没说从哪出发时先别调本工具，先问一句从哪个城市出发并给 2-3 个选项，"
          "用户回答后再把城市填进 origin 调用；用户说“不用管/就在当地”时 origin 留空。"
          "companion 为同行人群（可选）：用户明确说了才填（亲子/情侣/同学朋友/带老人/独自），没说就留空由系统推断，不要问",
          {"spots": {"type": "string"}, "days": {"type": "integer"},
           "date": {"type": "string"}, "pace": {"type": "string",
           "enum": ["compact", "standard", "relaxed"]},
           "budget": {"type": "number"}, "origin": {"type": "string"},
           "companion": {"type": "string"}}, ["spots"]),
    _spec("recommend_spots", "按城市/标签推荐广东景点。tag如：海滩、亲子、古镇、夜游",
          {"city": {"type": "string"}, "tag": {"type": "string"}}, []),
    _spec("search_food", "联网搜索某城市的必吃美食并总结", {"city": {"type": "string"}}, ["city"]),
    _spec("search_guides", "联网搜索某景点在小红书/马蜂窝/携程/知乎的攻略并总结要点",
          {"spot": {"type": "string"}}, ["spot"]),
    _spec("prepare_ticket_order", "为景点生成门票订单草稿（待用户确认）。date格式YYYY-MM-DD，count为人数",
          {"spot": {"type": "string"}, "date": {"type": "string"}, "count": {"type": "integer"}}, ["spot"]),
    _spec("confirm_order", "用户确认后，移交美团/携程完成购票支付", {"order_id": {"type": "string"}}, []),
    _spec("export_report", "把当前行程+美食+攻略+订单导出为行程书(Markdown+HTML)。"
          "返回的比价/购票链接必须逐字符原样复制，禁止改写", {}, []),
    _spec("kb_build", "仅在用户明确说“入库某景点/更新知识库/重建索引”时使用，用于抓取攻略文章构建/更新RAG知识库。"
          "普通问答、票务、开放时间、学生优惠、几点去等攻略问答严禁调用（直接改用 kb_ask 或 live_ticket_price）。"
          "spots为景点名列表",
          {"spots": {"type": "string"}}, ["spots"]),
    _spec("kb_ask", "基于本地攻略知识库回答稳定攻略问题（开放时间/交通/路线/玩法/避坑/最佳季节/住宿区域），带引用。"
          "门票价格/是否要门票/学生票/优惠票/免票政策属时效信息，不要用本工具，改用 live_ticket_price。"
          "回答里引用的 URL 必须逐字符原样复制，禁止改写编码",
          {"question": {"type": "string"}, "spot": {"type": "string"}}, ["question"]),
    _spec("live_ticket_price", "实时联网查询景点当前门票参考价、是否要门票、学生票/优惠票/免票政策等时效信息"
          "（用户问'XX门票多少钱/要门票吗/学生有优惠吗/免票吗'时用本工具；把原问句放进question）。"
          "返回的四平台链接必须逐字符原样复制，禁止改写或改动中文百分号编码",
          {"spot": {"type": "string"}, "question": {"type": "string"}}, ["spot"]),
    _spec("get_weather", "查询城市某日天气+客流预警。date格式YYYY-MM-DD（16天内）",
          {"city": {"type": "string"}, "date": {"type": "string"}}, []),
    _spec("search_trains", "查询两城之间的12306高铁/火车车次余票",
          {"from_city": {"type": "string"}, "to_city": {"type": "string"}, "date": {"type": "string"}}, []),
    _spec("spot_images", "获取景区实拍图片链接", {"spot": {"type": "string"}}, ["spot"]),
    _spec("suggest_hotels", "联网搜索城市/行程的酒店住宿建议（推荐区域+比价入口）。city为空则按当前行程",
          {"city": {"type": "string"}}, []),
    _spec("plan_options", "只在用户“没有点名具体景点”、只说地点+玩法时用（如'三水区一日游想漂流爬山'），"
          "生成2-3个候选路线供用户挑。location支持市/区县；tags为玩法（顿号分隔）；days天数；date出发日期；budget人均预算(元)。"
          "用户已经点名了景点（哪怕只有两三个）就别用本工具——那种请求直接 plan_trip 出唯一行程",
          {"location": {"type": "string"}, "tags": {"type": "string"},
           "days": {"type": "integer"}, "date": {"type": "string"},
           "budget": {"type": "number"}, "companion": {"type": "string"}}, ["location"]),
    _spec("adopt_plan", "用户选定某个方案后采用它（letter为A/B/C），之后的美食/订票/导出都基于它",
          {"letter": {"type": "string"}}, []),
    _spec("add_spot", "把某个景点加进当前行程的某一天（用户说'把白云山加到第二天'）。"
          "spot为景点名；day为第几天从1开始，用户没说就留空，会自动挑最空的一天。"
          "只重排那一天，其余天不动",
          {"spot": {"type": "string"}, "day": {"type": "integer"}}, ["spot"]),
    _spec("remove_spot", "把某个景点从当前行程里撤掉（用户说'撤掉沙面''第二天不去白云山了'）。"
          "spot为景点名；day为第几天，用户没说就留空，会自动找它在哪一天",
          {"spot": {"type": "string"}, "day": {"type": "integer"}}, ["spot"]),
    _spec("set_companion", "改同行人群或出行偏好（用户改口'其实有人带娃''改成情侣游''这次带爸妈'，"
          "或补偏好'不想去主题乐园''多安排夜景''预算省点'时用）。会立刻按新画像重排当前行程。"
          "companion为人群（亲子/情侣/同学朋友/带老人/独自，可留空）；prefer为想多安排的玩法；"
          "avoid为想避开的玩法/景点；save_money=true 表示省预算；budget 为人均预算（元，可留空）；用户原话可放 text",
          {"companion": {"type": "string"}, "prefer": {"type": "string"},
           "avoid": {"type": "string"}, "save_money": {"type": "boolean"},
           "budget": {"type": "number"}, "text": {"type": "string"}}, []),
]


def _dispatch(ctx: TripContext, name: str, args: dict) -> str:
    fn = {
        "plan_trip": lambda: _plan_guard(ctx, args.get("spots", ""),
                                         args.get("days") or None,
                                         args.get("date", ""),
                                         args.get("pace", ""),
                                         float(args.get("budget", 0) or 0),
                                         origin=args.get("origin", ""),
                                         companion_arg=args.get("companion", "")),
        "recommend_spots": lambda: tool_recommend(ctx, args.get("city", ""),
                                                  args.get("tag", "")),
        "search_food": lambda: tool_search_food(ctx, args.get("city", "")),
        "search_guides": lambda: tool_search_guides(ctx, args.get("spot", "")),
        "prepare_ticket_order": lambda: tool_prepare_order(
            ctx, args.get("spot", ""), args.get("date", ""), int(args.get("count", 1) or 1)),
        "confirm_order": lambda: tool_confirm_order(ctx, args.get("order_id", "")),
        "export_report": lambda: tool_export_report(ctx, with_pdf=not getattr(ctx, "defer_pdf", False)),
        "kb_build": lambda: tool_kb_build(ctx, args.get("spots", "")),
        "kb_ask": lambda: tool_kb_ask(ctx, args.get("question", ""), args.get("spot", "")),
        "live_ticket_price": lambda: tool_live_price(
            ctx, args.get("spot", ""),
            args.get("question", "") or args.get("ask", "")),
        "get_weather": lambda: tool_weather(ctx, args.get("city", ""), args.get("date", "")),
        "search_trains": lambda: tool_trains(ctx, args.get("from_city", ""),
                                             args.get("to_city", ""), args.get("date", "")),
        "spot_images": lambda: tool_images(ctx, args.get("spot", "")),
        "suggest_hotels": lambda: tool_hotels(ctx, args.get("city", "")),
        "plan_options": lambda: tool_plan_options(ctx, args.get("location", ""),
                                                  args.get("tags", ""),
                                                  int(args.get("days", 1) or 1),
                                                  args.get("date", ""),
                                                  float(args.get("budget", 0) or 0),
                                                  companion_arg=args.get("companion", "")),
        "adopt_plan": lambda: tool_adopt_option(ctx, args.get("letter", "")),
        "add_spot": lambda: tool_add_spot(ctx, args.get("spot", ""),
                                          int(args.get("day", 0) or 0)),
        "remove_spot": lambda: tool_remove_spot(ctx, args.get("spot", ""),
                                                int(args.get("day", 0) or 0)),
        "set_companion": lambda: tool_set_companion(
            ctx, args.get("companion", ""), args.get("prefer", ""), args.get("avoid", ""),
            bool(args.get("save_money", False)), args.get("text", ""),
            float(args.get("budget", 0) or 0)),
    }.get(name)
    if not fn:
        return f"未知工具 {name}"
    try:
        return fn()
    except Exception as e:  # 工具失败不炸会话，返回给模型自行处理
        return f"工具 {name} 执行失败：{e}"


# ------------------------------------------------------------------ Agent 本体
class _TurnDeadlineExceeded(TimeoutError):
    """整轮对话超过总时长上限（由流式等待循环主动抛出）。"""


class TripAgent:
    _MAX_TURNS = 24      # 保留最近 24 条消息（约 12 轮），够接住"刚才那个"这类指代
    _MAX_TOOL_ROUNDS = MAX_TOOL_ROUNDS  # 模型工具轮次上限：避免无休止自纠错循环
    _HEARTBEAT_SEC = 2.0 # 等待模型/工具时每 2 秒推一次已用时心跳
    _EDIT_TOOLS = ("add_spot", "remove_spot")
    _KB_BUILD_TOOLS = ("kb_build", "kb_refresh")
    _PLAN_TOOLS = ("plan_trip", "plan_options", "adopt_plan")
    _ORDER_TOOLS = ("prepare_ticket_order", "confirm_order")
    # 工具级超时（秒）。kb_ask 内部是检索+LLM 生成，给 25s；
    # 实时联网类 30s；纯本地/规则类 10s。实例可覆盖（测试用）。
    _TOOL_TIMEOUTS = {
        "kb_ask": 25.0,
        "live_ticket_price": 30.0,
        "suggest_hotels": 30.0,
        "search_trains": 30.0,
        "get_weather": 30.0,
        "kb_build": 30.0,
    }
    _DEFAULT_TOOL_TIMEOUT = 10.0
    _MAX_TURN_SECONDS = MAX_TURN_SECONDS   # 整轮对话总上限，避免任何环节无限等待
    _MIN_TOOL_REMAIN_SECONDS = TURN_MIN_REMAIN_SECONDS  # 剩余预算不足就不再派发新工具
    _EDIT_INTENT = re.compile(
        r"加上|加进|加到|添加|增补|再加|顺便去|安排进去|撤掉|去掉|删掉|移除|不去了|别去|不要去|不要了|"
        r"换掉|换一?下|调整|挪到|挪一下")
    # kb_build/kb_refresh 属入库/构建类工具，只有用户明确表达入库意图才放行；
    # 普通问答里模型误选它曾白耗 25s。
    _KB_BUILD_INTENT = re.compile(
        r"入库|更新.{0,6}知识库|知识库.{0,6}(?:更新|重建|刷新)|重建索引|刷新索引|"
        r"建库|知识库建|补库|收录进知识库")

    def __init__(self) -> None:
        self.ctx = TripContext()
        self.llm = get_llm()
        self.history: list[dict] = [{"role": "system", "content": build_system_prompt()}]
        # 会话级锁：Web 端每个浏览器一个 agent，同标签并发请求要串行改 ctx/history
        self.lock = threading.RLock()

    def _trim_history(self) -> None:
        """只留最近的对话，防止长会话把上下文撑爆。

        每句话都会往 history 里追加，聊上几十轮后整个历史会一路带进模型请求：
        越聊越慢、越聊越贵，最后还会因为超出上下文长度直接报错。裁剪时从
        一条 user 消息开始，别把 assistant 的 tool_calls 和它的 tool 结果切开
        （切开后请求本身就不合法）。
        """
        excess = len(self.history) - 1 - self._MAX_TURNS
        if excess <= 0:
            return
        cut = 1 + excess
        while cut < len(self.history) and self.history[cut].get("role") != "user":
            cut += 1
        if cut >= len(self.history):
            return
        self.history = [self.history[0]] + self.history[cut:]

    @property
    def mode(self) -> str:
        return "LLM工具调用" if self.llm.available else "规则模式(离线)"

    # 查攻略/票价/天气/订票这类句子不算改人群（"带娃适合去吗"归知识库）
    _COMP_SKIP = re.compile(
        r"攻略|适合吗|合适吗|开放时间|怎么玩|避坑|天气|下雨|气温|高铁|火车|住宿|酒店|导出|美食|小吃|"
        r"图片|照片|入库|知识库|订票|买票|下单|门票|多少钱|票价|在哪")
    _COMP_MODIFY_SPOT = re.compile(r"加到|加进|加上|添加|增补|撤掉|去掉|删掉|移除|安排进去|顺便去")

    def _people_hint(self) -> int:
        """餐饮“总共”折算人数：先看近期用户原话，再看显式人群（情侣按 2 人）。"""
        for msg in reversed(self.history[-12:]):
            if msg.get("role") == "user":
                n = _people_from_text(msg.get("content", ""))
                if n:
                    return n
        keys = list(self.ctx.companion_keys or [])
        info = getattr(self.ctx.itinerary, "companion_info", {}) or {}
        keys += [m.get("key", "") for m in info.get("members") or []]
        if "couple" in keys:
            return 2
        return 1

    def _dining_decline_reply(self, t: str) -> str:
        self.ctx.dining_decided = True
        self.ctx.dining_prompt_open = False
        self.ctx.dining_asked = True
        self.history.append({"role": "user", "content": t})
        it = self.ctx.itinerary
        if it and it.days and it.food_budget > 0:
            it.food_budget = 0.0
            refresh_budget_check(it)
            self.ctx.bundle = report.ReportBundle(itinerary=it)
            self.ctx.rev += 1
            out = "已改为不含餐饮，预算不再计餐饮。"
            if it.budget > 0:
                out += "\n" + budget_check_line(it, it.budget)
        else:
            out = "好的，预算按不含餐饮来算，之后不再追问。"
            if it and it.days and it.budget > 0:
                out += "\n" + budget_check_line(it, it.budget)
        self.history.append({"role": "assistant", "content": out})
        return out

    def _dining_amount_reply(self, t: str, parsed: tuple, it: Itinerary) -> str:
        per_day, total_pp, people, is_total = parsed
        it.food_budget = round(float(total_pp), 2)
        self.ctx.dining_decided = True
        self.ctx.dining_prompt_open = False
        self.ctx.dining_asked = True
        refresh_budget_check(it)
        self.ctx.bundle = report.ReportBundle(itinerary=it)
        self.ctx.rev += 1
        self.history.append({"role": "user", "content": t})
        days = max(1, len(it.days))
        if is_total:
            head = (f"已按餐饮总共 ¥{round(per_day * people * days, 2):g}"
                    f"（{people}人×{days}天，折合 ¥{per_day:g}/人/天）计入：")
        else:
            head = f"已按餐饮 ¥{per_day:g}/人/天 计入："
        line = budget_check_line(it, it.budget if it.budget > 0 else None)
        body = line.split("：", 1)[1] if line.startswith("💰 预算核查：") else line
        out = head + body
        self.history.append({"role": "assistant", "content": out})
        return out

    def _direct_dining(self, text: str) -> str | None:
        """处理用户对餐饮预算追问的回答（或后续主动指定/取消餐饮预算）。

        只认带“餐饮/吃饭/餐费/伙食/用餐”的句子或紧接着追问的短句拒绝
        （不用/不用算/跳过），普通句子返回 None 走原路由，绝不把“预算 400”
        或“把沙面加到第二天”误当餐饮回答。
        """
        t = text.strip()
        has_kw = bool(re.search(_DINING_KW, t))
        decline = bool(_DINING_DECLINE_RE.search(t))
        if not has_kw:
            # “不用/跳过”这类短句只有上一轮刚问过餐饮预算时才算回答
            if decline and self.ctx.dining_prompt_open:
                return self._dining_decline_reply(t)
            return None
        if decline:
            return self._dining_decline_reply(t)
        it = self.ctx.itinerary
        if not (it and it.days):
            return None
        days = max(1, len(it.days))
        parsed = _parse_dining_budget(t, days, self._people_hint())
        if parsed is None:
            return None
        return self._dining_amount_reply(t, parsed, it)

    def _direct_companion(self, text: str) -> str | None:
        """改人群 / 改偏好直通：规则与 LLM 模式都先过这里。

        - "其实有人带娃 / 改成情侣游 / 这次带爸妈 / 不跟朋友了，带小孩" → 显式改人群，覆盖旧画像；
        - "不想去主题乐园 / 多安排夜景 / 老人腿脚不好别爬台阶 / 预算再省点 / 不想去长隆欢乐世界" → 改偏好；
        - 有当前行程：立刻重排并回一句"已按XX出行重排：去掉…换成…"；
        - 还没有行程：把人群/偏好记进 ctx，等规划时生效；
        - 句子里要点名景点去规划/加减景点：交给 _direct_plan / _direct_edit（它们会带上刚记下的人群）。
        """
        t = text.strip()
        if self._COMP_SKIP.search(t):
            return None
        keys, said = companion.detect_explicit(t)
        pref = companion.parse_pref_changes(t)
        new_budget = _budget_from_text(t)
        if not keys and not pref and new_budget <= 0:
            return None
        if keys:
            self.ctx.companion_keys, self.ctx.companion = keys, keys[0]
            self.ctx.companion_explicit, self.ctx.companion_said = True, said
        if pref:
            self.ctx.companion_prefs = companion.merge_prefs(self.ctx.companion_prefs, pref)
        named = match_spots_in_text(t)
        has_plan_word = bool(re.search(
            r"规划|路线|行程|一日游|两日游|\d+\s*天|[一二两三四五六七八九十]{1,2}\s*[天日]|出发|去玩", t))
        if named and (has_plan_word or self._COMP_MODIFY_SPOT.search(t)):
            return None
        it = self.ctx.itinerary
        if it and it.days:
            # 只改偏好没提人群时，沿用会话里已确认的显式人群（别让推断把用户明确说过的人群冲掉）
            keep = keys or (self.ctx.companion_keys if self.ctx.companion_explicit else None)
            new_it, line, _ = companion.revise(
                it, self.ctx.companion_prefs, explicit_keys=keep,
                explicit_text=said or self.ctx.companion_said, new_pref=pref,
                budget=new_budget)
            self.ctx.itinerary = new_it
            self.ctx.bundle = report.ReportBundle(itinerary=new_it)
            self.ctx.companion = new_it.companion or self.ctx.companion
            self.ctx.rev += 1
            self.history.append({"role": "user", "content": t})
            out = line + "\n\n" + format_itinerary(new_it)
            ask = _dining_ask_suffix(self.ctx, new_it) if new_budget > 0 else ""
            if ask:
                out += "\n\n" + ask
            self.history.append({"role": "assistant", "content": out})
            return out
        # 还没有行程：记下了，规划时生效
        if not (has_plan_word or re.search(r"游|玩|去", t)):
            labs = "+".join(companion.PROFILES_MAP[k].label for k in self.ctx.companion_keys) \
                or self.ctx.companion or "当前偏好"
            extra = ("；偏好：" + "、".join(self.ctx.companion_prefs.get("labels") or [])) \
                if self.ctx.companion_prefs.get("labels") else ""
            if new_budget > 0:
                extra += f"；预算 ¥{new_budget:g}/人"
            return f"已记下：之后排行程按{labs}出行来安排{extra}。告诉我景点和天数就能排。"
        return None

    def _direct_edit(self, text: str) -> str | None:
        """加景点/撤景点句式明确时直接改，不绕模型。

        模型处理"把白云山加到第二天"时倾向于调 plan_trip，把手里所有景点
        重新规划一遍——用户只想动那一天，结果整条行程的分配都变了。
        规则模式下更糟：这句话会掉进规划分支，变成"只排白云山一天"。

        手里还没有行程时也要接住：交给模型的话，它会把工具返回的“现在还没有
        行程”润色成“好的，我已经把白云山加到了第一天”，用户以为改成了。
        """
        t = text.strip()
        # 库里叫“开元寺潮州”，用户只会说“开元寺”，整句匹配认不出来；
        # 而“广州塔和沙面”这种一句话点两个的，得挡住交给模型逐个处理
        clean = re.sub(
            r"^[加]|第\s*[一二三四五六七八九十\d]+\s*天|把|帮我|请|一下|安排进去|顺便去|"
            r"加到|加进|加上|添加|增补|再加|撤掉|去掉|删掉|移除|不去了|不去|"
            r"别再?去|不要了|撤了|删了|和|跟|与", " ", t)
        alt: list = []
        for c in _split_spot_names(clean):
            if len(c) < 2:
                continue
            hit, _ = match_spot(c)
            if hit and all(h.id != hit.id for h in alt):
                alt.append(hit)
        spots = match_spots_in_text(t)
        if len(spots) > 1 or len(alt) > 1:
            return None
        pick = spots or alt
        if not pick:
            return None
        name = pick[0].name
        removing = bool(re.search(r"撤掉|去掉|删掉|移除|不去了|不去|不再去|别去|不要了|撤了|删了", t))
        adding = bool(re.search(r"加到|加进|加上|添加|增补|再加|顺便去|安排进去", t)) or t.startswith("加")
        if not (removing or adding):     # 只提到景点、没说怎么动，不算改行程
            return None
        if not self.ctx.itinerary or not self.ctx.itinerary.days:
            if removing:
                return ("现在还没有排好的行程，没有可撤的地方。先把要去的景点和天数告诉我"
                        "（比如：广州塔 沙面 2天），排出来之后再加加减减。")
            return (f"现在还没有行程，暂时没地方安置“{name}”。先告诉我景点和天数"
                    f"（比如：广州塔 沙面 2天），排好之后我再把它加进去。")
        day = 0
        m = re.search(r"第\s*([一二三四五六七八九十\d]+)\s*天", t)
        if m:
            s = m.group(1)
            day = (int(s) if s.isdigit()
                   else "一二三四五六七八九十".index(s) + 1 if s in "一二三四五六七八九十" else 0)
        if removing:
            return tool_remove_spot(self.ctx, name, day)
        return tool_add_spot(self.ctx, name, day)

    # 模型把工具返回的失败润色成“已经改好了”时用的兜底判据
    _CLAIM_EDIT = re.compile(r"(已经|已)(把|将|为您|给你)?[^。，\n]{0,14}(加|撤|移除|删|去掉)")

    # 天气 / 车次 / 住宿这类"查一下"的问题，工具本身就吐成稿文本（车次表、
    # 逐日天气、带比价链接的住宿建议），再让模型复述一遍只是多花二十秒。
    _LOOKUP_CATS = (
        ("hotel", re.compile(r"住宿|酒店|住哪|过夜|民宿")),
        ("weather", re.compile(r"天气|下雨|气温|冷不冷|热不热|台风")),
        ("train", re.compile(r"高铁|火车|车次|动车|铁路|怎么去")),
    )
    _LOOKUP_STOP = re.compile(
        r"规划|路线|行程|安排|预算|订票|买票|下单|攻略|导出|加进|加到|撤掉|去掉|"
        r"图片|照片|美食|小吃")

    def _direct_lookup(self, text: str) -> str | None:
        """只问一件事（天气/车次/住宿）时直连工具，不绕模型复述。"""
        t = text.strip()
        if self._LOOKUP_STOP.search(t):
            return None
        cats = [name for name, pat in self._LOOKUP_CATS if pat.search(t)]
        if len(cats) != 1:      # 一句话问两三件事，交给模型编排
            return None
        kind = cats[0]
        dm = re.search(r"(\d{4}-\d{2}-\d{2})", t)
        cities = [c for c in CITY_CENTER if c in t]
        if kind == "hotel":
            return tool_hotels(self.ctx, cities[0] if cities else "")
        if kind == "weather":
            city = (cities[0] if cities else "") or _itinerary_city(self.ctx)
            return tool_weather(self.ctx, city, dm.group(1) if dm else "")
        if len(cities) >= 2:
            return tool_trains(self.ctx, cities[0], cities[1], dm.group(1) if dm else "")
        return None             # 只有一座城市，说不清从哪到哪，退回模型

    # 上一轮刚问完“从哪出发”，这句如果是答非所问（改问门票/天气/改行程）就放行给常规路由
    _PENDING_OTHER = re.compile(
        r"规划|行程|门票|天气|攻略|订票|住宿|导出|高铁|美食|推荐|图片|入库|知识库|怎么|几点|"
        r"票价|方案|撤掉|加进|加到|酒店")

    def _resolve_pending(self, text: str) -> str | None:
        """有待确认的规划请求（等用户回出发城市）时，先看这句是不是在回答它。

        回答了就按确认的起点直接排；说“就在当地/不用管”就按首站城市算并在行程里标明；
        短句又认不出城市就再问一次；明显是换话题的就把待确认丢掉，交给常规路由。
        """
        pend = self.ctx.pending_plan
        if not pend:
            return None
        t = text.strip()
        # 带明显别的话题词、又不是短短一句城市名（如“广州塔门票多少钱”里也有“广州”），
        # 不能当成起点回答，按换话题处理
        if self._PENDING_OTHER.search(t) and len(t) > 6:
            self.ctx.pending_plan = None
            return None
        city, local = _origin_pick(t)
        if not city and not local:
            if _outside_origin_hint(t):
                return ("起点暂时只能按广东省内城市算～回个省内城市名就行，比如“广州出发”；"
                        "不想说起点就回“就在当地”。")
            if len(t) <= 10 and not self._PENDING_OTHER.search(t):
                return ("没认出这个出发地～回个城市名就行，比如“广州出发”；"
                        "不想说起点就回“就在当地”。")
            self.ctx.pending_plan = None
            return None
        self.ctx.pending_plan = None
        if local:
            self.ctx.origin_city, self.ctx.origin_local = "", True
            self.ctx.origin_point = None
        else:
            self.ctx.origin_city, self.ctx.origin_local = city, False
            self.ctx.origin_point = _origin_point_for_text(t, city)
        self.history.append({"role": "user", "content": t})
        out = tool_plan_trip(self.ctx, pend.get("spots", ""), pend.get("days"),
                             pend.get("date", ""), pend.get("pace", "") or "standard",
                             float(pend.get("budget", 0) or 0),
                             origin="" if local else city)
        self.history.append({"role": "assistant", "content": out})
        return out

    @contextmanager
    def _session_lock(self, where: str = "对话"):
        """会话锁 + 等锁/拿锁/放锁日志；任何异常/生成器 close 都走 finally 释放。"""
        print(f"[锁] 等待{where}会话锁…", flush=True)
        t0 = time.monotonic()
        self.lock.acquire()
        try:
            print(f"[锁] 获得{where}会话锁 等待={time.monotonic()-t0:.2f}s", flush=True)
            yield
        finally:
            self.lock.release()
            print(f"[锁] 释放{where}会话锁", flush=True)

    def handle(self, text: str) -> str:
        # 同一个浏览器开两个标签各发一句时，两个请求会同时改 ctx/history：
        # 一个正在 plan_route 写 itinerary，另一个已经在读——轻则回答张冠李戴，
        # 重则把刚排的行程覆盖掉。整轮加锁，RLock 允许内部再嵌套调用。
        with self._session_lock("对话"):
            pend = self._resolve_pending(text)
            if pend is not None:
                return pend
            dining = self._direct_dining(text)
            if dining is not None:
                return dining
            if self.ctx.dining_prompt_open:
                # 上一轮问过餐饮预算，这一句答了别的：不重复追问
                self.ctx.dining_prompt_open = False
            direct = (self._direct_export(text) or self._direct_order(text)
                      or self._direct_city_plan(text)
                      or self._direct_companion(text)
                      or self._direct_edit(text) or self._direct_plan(text)
                      or self._direct_lookup(text))
            if direct is not None:
                return direct
            if self.llm.available:
                rev = self.ctx.rev
                try:
                    out = self._llm_turn(text)
                except Exception as e:
                    return f"（LLM 调用异常，已降级规则模式：{e}）\n{self._rule_turn(text)}"
                if self.ctx.rev == rev and self._CLAIM_EDIT.search(out):
                    # 行程一步没动，回复却说“已经把某某加进去了”。工具返回的
                    # "现在还没有行程"被模型润色成了成功，这种话不能留着。
                    if self.ctx.itinerary and self.ctx.itinerary.days:
                        return ("刚才那句没改成功，行程没有变化。换个说法再试，"
                                "比如：把白云山加到第二天。")
                    return ("现在还没有排好的行程，这句话没有改动任何东西。"
                            "先告诉我景点和天数（比如：广州塔 沙面 2天），排出来之后我再往里加减。")
                return out
            return self._rule_turn(text)

    # 点名景点要行程，这件事没有歧义，不该让模型去猜该调哪个工具。
    _DIRECT_ASK = re.compile(
        r"规划|路线|行程|安排|排一?下|怎么走|"
        r"\d+\s*[天日]游?|[一二两三四五六七八九十]{1,2}\s*[天日]游?")
    _DIRECT_STOP = re.compile(
        r"订票|买票|下单|天气|高铁|车次|住宿|酒店|民宿|导出|攻略|推荐|有什么|哪个好|好玩吗"
        r"|值不值|门票|开放时间|几点|怎么买|避坑|撤掉|去掉|加到")
    # 直通回复时用来剥掉句子里的非景点成分，剩下的就是没认出来的名字
    _DIRECT_NOISE = re.compile(
        r"规划|路线|行程|安排|排一下|怎么走|帮我|帮忙|麻烦|一下|游玩|看看|"
        r"预算\s*\d+|出发|开始|"
        r"\d{4}-\d{2}-\d{2}|\d+\s*[天日]游?|[一二两三四五六七八九十]{1,2}\s*[天日]游?")

    _EXPORT_INTENT = re.compile(
        r"导出|行程书|计划书|生成.{0,6}(?:文档|报告|pdf|markdown|md)|(?:出|给我|发我).{0,4}(?:行程书|计划书|文档)")
    _EXPORT_OTHER = re.compile(
        r"订票|买票|下单|天气|高铁|车次|住宿|酒店|民宿|攻略|推荐|有什么|门票|开放时间|几点|避坑|"
        r"撤掉|去掉|加到|加进|规划|重排|改节奏|改日期|亲子|情侣|带娃|带爸妈|预算|夜景|主题乐园|省点")

    def _direct_export(self, text: str) -> str | None:
        """说“导出 / 出计划书 / 行程书”就直接把完整文本行程书给用户。

        以前规则模式直接调工具，但 LLM 模式会让模型把工具返回的整份行程书
        再压缩成两百字摘要，文件按钮也丢了。导出结果本身就是给用户读的成品，
        两条路径都不该再过一遍模型。
        """
        t = text.strip()
        if self._EXPORT_OTHER.search(t) or not self._EXPORT_INTENT.search(t):
            return None
        self.history.append({"role": "user", "content": t})
        out = tool_export_report(self.ctx, with_pdf=not getattr(self.ctx, "defer_pdf", False))
        self.history.append({"role": "assistant", "content": out})
        return out

    _ORDER_INTENT = re.compile(r"订票|买票|下单|购票|预订")

    def _direct_order(self, text: str) -> str | None:
        """明确点名景点的订票句直接出订单草稿原文，不交给模型压缩改写。

        “订票 珠江夜游 2人”“订票 珠江夜游 2026-12-19 2人”这类句子结果本身就是
        成品（含四平台比价直达），规则直通与 LLM 路径都不该再让模型复述一遍。
        “订票吧”这种没点景点、要从上下文挑的句子不走这里，交给 LLM 选景点。
        """
        t = text.strip()
        if not t or not self._ORDER_INTENT.search(t):
            return None
        if re.search(r"GD-\d{8}-\d{4}|确认订单|取消订单|退票|改签", t):
            return None
        spots = match_spots_in_text(t)
        if not spots:
            return None
        dm = re.search(r"(\d{4}-\d{2}-\d{2})", t)
        cm = re.search(r"(\d+)\s*(人|张|位|份)", t)
        self.history.append({"role": "user", "content": t})
        out = tool_prepare_order(self.ctx, spots[0].name,
                                 dm.group(1) if dm else "",
                                 int(cm.group(1)) if cm else 1)
        self.history.append({"role": "assistant", "content": out})
        return out

    _CITY_PLAN_STOP = re.compile(
        r"订票|买票|下单|购票|预订|天气|下雨|气温|冷不冷|热不热|台风|高铁|火车|车次|动车|铁路|怎么去|"
        r"住宿|酒店|住哪|过夜|民宿|导出|报告|行程书|攻略|小红书|避坑|笔记|怎么玩|推荐|有什么|哪个好|"
        r"好玩吗|值不值|适合吗|合适吗|门票|开放时间|几点|怎么买|多少钱|票价|价格|报价|图片|照片|"
        r"长什么样|实拍|入库|知识库|美食|小吃|餐厅|觅食|撤掉|去掉|删掉|移除|加到|加进|加上|添加|"
        r"安排进去|顺便去|在哪")

    def _direct_city_plan(self, text: str) -> str | None:
        """句子里只有“城市 + 天数”（可带同行/节奏/预算）、没点名具体景点时直接排行程。

        这类问句不需要模型去猜工具：按目的地城市筛景点，带上同行画像与偏好，走
        recommend / plan_route 的确定性流程一次出稿。只从目的地城市取点，绝不跨市凑数。
        """
        t = text.strip()
        if not t or self._DIRECT_STOP.search(t) or self._CITY_PLAN_STOP.search(t):
            return None
        if match_spots_in_text(t):
            return None
        days = _days_from_text(t)
        if not days or days < 1:
            return None
        city_names = sorted({c for c in CITY_CENTER if c in t}, key=lambda c: t.find(c))
        if not city_names:
            return None
        origin, origin_point = _origin_from_text(t)
        if not origin:
            m_org = re.search(r"[从由]\s*(" + "|".join(city_names) + r")\s*(?:出发|到|去|往)", t)
            if m_org:
                origin = m_org.group(1)
                origin_point = None
        dest = ""
        m_dst = re.search(r"(?:去|到|往)\s*([\u4e00-\u9fa5]{2,4})", t)
        if m_dst:
            seg = m_dst.group(1)
            dest = next((c for c in sorted(CITY_CENTER, key=len, reverse=True)
                         if seg.startswith(c)), "")
        if not dest:
            others = [c for c in city_names if c != origin]
            if len(others) == 1:
                dest = others[0]
            elif len(city_names) == 1 and (city_names[0] != origin or origin_point):
                dest = city_names[0]
        if not dest or dest not in CITY_CENTER:
            return None
        pool = spots_by_location(dest)
        if not pool:
            return None
        keys, said = companion.detect_explicit(t)
        pref = companion.parse_pref_changes(t)
        info = companion.explicit_info(keys, said) if keys else {}
        eff = companion.effective(info, pref) if (keys or pref) else None
        safe = [s for s in pool if not (eff and companion.conflict(s, eff))] or list(pool)
        if re.search(r"不想爬山|不爬山|别爬山|不要爬山|不想登山|不登山|不徒步|不想徒步", t):
            safe = [s for s in safe if not re.search(
                r"爬山|登山|上山|徒步|云海|日出|茶田|山|峰|天池",
                s.name + " " + " ".join(s.tags) + " " + s.note)] or safe
        order_idx = {s.id: i for i, s in enumerate(pool)}

        def _rank(s) -> tuple:
            sc = companion.pref_score(s, eff, bool((eff or {}).get("save_money"))) if eff else 0.0
            return (-_text_pref_boost(s, t), -sc, order_idx.get(s.id, 999))

        ordered = sorted(safe, key=_rank)
        pace = _pace_from_text(t)
        eff_pace = pace or ((eff or {}).get("default_pace") or "standard")
        pace_min = {"relaxed": 330, "standard": 480, "compact": 600}.get(eff_pace, 480)
        # 按天吃满时间预算，但每天至少留 60 分钟自由活动余量，别排到深夜。
        # 从容节奏（relaxed）每天最多 2 个点，主动留白，不通过补点凑满。
        daily_max = 2 if eff_pace == "relaxed" else DIRECT_MAX_SPOTS_PER_DAY
        day_budget = max(60, pace_min - DIRECT_DAY_RESERVE_MINUTES)
        minutes_budget = days * day_budget
        max_spots = max(1, min(len(ordered), days * daily_max))
        picked: list = []
        used = 0
        for s in ordered:
            if len(picked) >= max_spots:
                break
            # 从容节奏默认不排纯夜间项目（夜游船/灯光秀，避免排到 20:00 收工）；
            # 用户明说夜景/夜游才保留并优先选中，对应“晚上想去江边看夜景→珠江夜游在内”。
            night_only = ("夜游" in s.name
                          or bool({"游船", "灯光秀"} & set(getattr(s, "tags", []) or [])))
            if eff_pace == "relaxed" and night_only and _text_pref_boost(s, t) <= 0:
                continue
            dur = int(round(s.duration_h * 60))
            add = dur + (30 if picked else 0)
            if not picked and dur > minutes_budget + 60:
                continue
            if picked and used + add > minutes_budget:
                continue
            picked.append(s)
            used += add
            if used >= minutes_budget:
                break
        if not picked:
            picked = ordered[:1]
        if not picked:
            return None
        d8 = re.search(r"(\d{4}-\d{2}-\d{2})", t)
        start_date = d8.group(1) if d8 else ""

        preview_point = None
        if origin in CITY_CENTER and origin_point and origin_point.get("city") == origin:
            try:
                preview_point = GeoPoint(f"{origin}出发地", origin,
                                         float(origin_point["lat"]),
                                         float(origin_point["lng"]))
            except (KeyError, TypeError, ValueError):
                preview_point = None

        def _preview(spots: list):
            """先按当前已选点排一版，用它的真实空档判断要不要补第 3 个点。"""
            return plan_route(spots, days=days, start_date=start_date or None,
                              pace=eff_pace, start_city=origin or dest,
                              start_point=preview_point,
                              companion=(info.get("primary", "") if info else ""),
                              companion_info=info or None,
                              companion_prefs=pref or None,
                              enrich_transit=False)

        # 选完点后白天仍有 >120 分钟空档：从 ordered 里按顺序补 1 个顺路点。
        # ordered 已经过滤了 companion.conflict 和“不想爬山”等偏好；闭馆日跳过；
        # 时长 + 30 分钟车程 <= 空档 + 60 才补；一天最多 daily_max 个。
        # 从容节奏（relaxed）不走补点逻辑，空档就留成自由活动/歇脚。
        picked_ids = {s.id for s in picked}
        if eff_pace != "relaxed":
            for _ in range(days):
                if len(picked) >= days * daily_max:
                    break
                it_prev = _preview(picked)
                target = None
                for d in it_prev.days:
                    if len(d.visits) >= daily_max:
                        continue
                    gap = next((x for x in d.idles
                                if x.minutes > DIRECT_GAP_SUPPLEMENT_MINUTES), None)
                    if gap:
                        target = (d, gap)
                        break
                if not target:
                    break
                day, gap = target
                wd = None
                if day.date:
                    try:
                        wd = datetime.strptime(day.date, "%Y-%m-%d").weekday()
                    except ValueError:
                        wd = None
                day_spots = [v.spot for v in day.visits]
                add_s = None
                for s in ordered:
                    if s.id in picked_ids:
                        continue
                    if wd is not None and wd in s.closed:
                        continue
                    if getattr(s, "best_time", "") == "晚上":
                        continue
                    # 补位讲究顺路：离当天已有点太远的郊野点不往里塞
                    if day_spots and min(haversine_km(s.lat, s.lng, x.lat, x.lng)
                                         for x in day_spots) > 30:
                        continue
                    dur = int(round(s.duration_h * 60))
                    if dur + 30 <= gap.minutes + 60:
                        add_s = s
                        break
                if not add_s:
                    break
                picked.append(add_s)
                picked_ids.add(add_s.id)
        self.history.append({"role": "user", "content": t})
        out = _plan_guard(self.ctx, "、".join(s.name for s in picked), days,
                          start_date, pace, _budget_from_text(t),
                          origin=origin, text=t)
        self.history.append({"role": "assistant", "content": out})
        return out

    def _direct_plan(self, text: str) -> str | None:
        """点名了景点又要排行程时，直接排，不绕模型。

        模型看到"点名三个景点 + 一天"会理解成意图型需求，去调 plan_options
        吐出 A/B/C 三个候选，然后回一句"方案 B 很适合您"——用户既没要过方案，
        也没见过 A 和 C，看着像是系统凭空空投了一个方案。这类请求本来就没有歧义，
        交给模型只是多一层选错工具的机会。
        """
        t = text.strip()
        if self._DIRECT_STOP.search(t) or not self._DIRECT_ASK.search(t):
            return None
        spots = match_spots_in_text(t)
        if len(spots) < 2:          # 只点一个景点就"规划"，多半是想聊这个景点
            return None
        days = _days_from_text(t)
        d8 = re.search(r"(\d{4}-\d{2}-\d{2})", t)
        bm = _budget_from_text(t)
        pace = _pace_from_text(t)
        self.history.append({"role": "user", "content": t})
        out = _plan_guard(self.ctx, "、".join(s.name for s in spots),
                          days, d8.group(1) if d8 else "", pace,
                          bm, text=t)
        # 句子里还提到了库里没有的地方，得说一声，不然用户以为排进去了。
        # 逐个候选词过一遍模糊匹配：用户写"沙面"，库里叫"沙面岛"，这属于认出来了
        noise = self._DIRECT_NOISE.sub(" ", t)
        org = _origin_city(t)
        if org:                     # "从广州出发"里的城市不是景点，别报成没认出
            noise = re.sub(rf"[从由]?\s*{org}\s*(出发|开始|启程|动身)", " ", noise)
        cands = [x for x in _split_spot_names(noise) if len(x) >= 2]
        lost = [x for x in cands if not match_spot(x)[0]]
        if lost:
            out += f"\n\n（{'、'.join(lost)} 没在景点库里，这趟先跳过。可以换个说法，或先问一句推荐）"
        self.history.append({"role": "assistant", "content": out})
        return out

    # ---- 工具线程隔离 + 统一超时 + 心跳 ----
    def _tool_timeout(self, name: str) -> float:
        return float(self._TOOL_TIMEOUTS.get(name, self._DEFAULT_TOOL_TIMEOUT))

    @staticmethod
    def _tool_timeout_text(name: str, limit: float, final: bool = False) -> str:
        if name == "kb_ask":
            if final:
                return (f"⏱ kb_ask 执行超时（{limit:g}s），本轮已重试一次仍失败，先跳过知识库这一步；"
                        "请把问题拆成更短、更具体的一句再问。")
            return (f"⏱ kb_ask 执行超时（{limit:g}s），先按已检索到的原文/可联网信息简单回答，"
                    "建议拆成更短的问题。")
        if final:
            return (f"⏱ {name} 执行超时（{limit:g}s），本轮已重试一次仍失败，先跳过这一步；"
                    "请把需求拆短或换个工具再试。")
        return (f"⏱ {name} 执行超时（{limit:g}s），已先跳过这一步；"
                "请把需求拆成更短的一句，或改用其他工具。")

    def _turn_timeout_text(self, has_partial: bool = False) -> str:
        """整轮到点的收尾句；有部分正文时作为追加收尾，没有正文时单独成句。"""
        limit = f"{self._MAX_TURN_SECONDS:g}"
        if has_partial:
            return (f"\n\n（这轮已到 {limit} 秒上限，时间到了，先把上面已查到的内容给你；"
                    "剩下的请按城市/分批继续问，比如回“继续”或只问广州。）")
        return (f"这轮已到 {limit} 秒上限，时间到了，先停在这里；"
                "剩下的请按城市/分批继续问（比如回“继续”或只问广州）。")

    def _start_tool_thread(self, name: str, args: dict):
        """把一次 _dispatch 放进 daemon 线程，立刻返回（queue, 起始时间）。

        超时后主流程不再等这个线程；daemon 线程不会阻止进程退出。日志里打出
        开始/结束/耗时，下次再挂住时至少知道卡在哪个工具、卡了多久。
        """
        q: queue.Queue = queue.Queue()   # 不设上限：超时后 worker 仍能 put 完并自行结束
        ctx = self.ctx

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                res = _dispatch(ctx, name, args)
            except Exception as exc:   # _dispatch 内部已兜底，这里再兜一层防线程静默死掉
                res = f"工具 {name} 执行失败：{exc}"
            cost = time.monotonic() - t0
            print(f"[工具] 结束 {name} 耗时={cost:.2f}s", flush=True)
            q.put(("ok", res, cost))

        print(f"[工具] 开始 {name}", flush=True)
        threading.Thread(target=_worker, name=f"tool-{name}", daemon=True).start()
        return q, time.monotonic()

    def _stream_tool(self, name: str, args: dict, deadline: float | None = None,
                     timeout_counts: dict[str, int] | None = None):
        """生成器版工具执行：yield status（开始/心跳/完成/超时），return 工具文本。

        整轮预算到点时抛 _TurnDeadlineExceeded，由上层统一收尾（只发一条上限状态），
        这里不再自己发重复状态。
        """
        base_limit = self._tool_timeout(name)
        if timeout_counts is not None and timeout_counts.get(name, 0) >= 2:
            yield ("status", f"🔧 调用 {name} …")
            msg = self._tool_timeout_text(name, base_limit, final=True)
            print(f"[工具] 跳过 {name}（同一工具本轮超时重试已达上限）", flush=True)
            yield ("status", f"⏱ {name} 本轮已重试仍超时，跳过")
            return msg
        limit = base_limit
        if deadline is not None:
            remain = deadline - time.monotonic()
            if remain <= 0:
                print(f"[工具] 跳过 {name}（本轮总时长已用尽）", flush=True)
                raise _TurnDeadlineExceeded("turn deadline exceeded before tool start")
            limit = min(limit, remain)
        yield ("status", f"🔧 调用 {name} …")
        q, start = self._start_tool_thread(name, args)
        last_hb = 0.0
        while True:
            now = time.monotonic()
            elapsed = now - start
            if deadline is not None and now >= deadline:
                print(f"[工具] 本轮总超时 {name} 已用时={elapsed:.2f}s", flush=True)
                raise _TurnDeadlineExceeded(f"turn deadline exceeded during {name}")
            if elapsed >= limit:
                if timeout_counts is not None:
                    timeout_counts[name] = timeout_counts.get(name, 0) + 1
                final = timeout_counts is not None and timeout_counts.get(name, 0) >= 2
                msg = self._tool_timeout_text(name, base_limit, final=final)
                print(f"[工具] 超时 {name} 已用时={elapsed:.2f}s 上限={base_limit:g}s",
                      flush=True)
                yield ("status", f"⏱ {name} 超时（已用时 {elapsed:.1f}s）")
                return msg
            try:
                item = q.get(timeout=min(0.2, max(0.01, limit - elapsed)))
            except queue.Empty:
                if elapsed - last_hb >= self._HEARTBEAT_SEC:
                    last_hb = elapsed
                    yield ("status", f"🔧 调用 {name} 已用时 {int(elapsed)}s")
                continue
            res = item[1]
            failed = res.startswith("工具 ") and "执行失败" in res
            yield ("status", f"⚠ {name} 失败" if failed else f"✅ {name} 完成")
            return res

    def _call_tool(self, name: str, args: dict, deadline: float | None = None,
                   timeout_counts: dict[str, int] | None = None) -> str:
        """阻塞版工具执行（非流式 handle 用）：同样线程隔离 + 超时 + 最多重试一次。"""
        base_limit = self._tool_timeout(name)
        if timeout_counts is not None and timeout_counts.get(name, 0) >= 2:
            msg = self._tool_timeout_text(name, base_limit, final=True)
            print(f"[工具] 跳过 {name}（同一工具本轮超时重试已达上限）", flush=True)
            return msg
        limit = base_limit
        if deadline is not None:
            remain = deadline - time.monotonic()
            if remain <= 0:
                print(f"[工具] 跳过 {name}（本轮总时长已用尽）", flush=True)
                raise _TurnDeadlineExceeded("turn deadline exceeded before tool start")
            limit = min(limit, remain)
        q, start = self._start_tool_thread(name, args)
        while True:
            now = time.monotonic()
            elapsed = now - start
            if deadline is not None and now >= deadline:
                print(f"[工具] 本轮总超时 {name} 已用时={elapsed:.2f}s", flush=True)
                raise _TurnDeadlineExceeded(f"turn deadline exceeded during {name}")
            if elapsed >= limit:
                if timeout_counts is not None:
                    timeout_counts[name] = timeout_counts.get(name, 0) + 1
                final = timeout_counts is not None and timeout_counts.get(name, 0) >= 2
                msg = self._tool_timeout_text(name, base_limit, final=final)
                print(f"[工具] 超时 {name} 已用时={elapsed:.2f}s 上限={base_limit:g}s",
                      flush=True)
                return msg
            try:
                item = q.get(timeout=min(0.2, max(0.01, limit - elapsed)))
            except queue.Empty:
                continue
            return item[1]

    # ---- 流式对话（SSE）：yield ("status", s) / ("text", delta) ----
    def _chat_with_deadline(self, deadline: float) -> dict:
        """非流式 llm.chat 也放进后台线程，整轮到点立即抛 _TurnDeadlineExceeded。"""
        q: queue.Queue = queue.Queue()
        messages = list(self.history)

        def _worker() -> None:
            try:
                q.put(("ok", self.llm.chat(messages, tools=TOOL_SPECS)))
            except Exception as exc:
                q.put(("err", exc))

        threading.Thread(target=_worker, name="llm-chat", daemon=True).start()
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                print(f"[LLM] 非流式本轮总时长达到上限 {self._MAX_TURN_SECONDS:g}s", flush=True)
                raise _TurnDeadlineExceeded("turn deadline exceeded in chat")
            try:
                tag, payload = q.get(timeout=min(0.2, remain))
            except queue.Empty:
                continue
            if tag == "err":
                raise payload
            return payload

    def _stream_llm_with_status(self, deadline: float | None = None):
        """把阻塞的 LLM 流放进后台线程，主线程按心跳节奏 yield 状态/事件。

        requests 的 iter_lines 在模型长时间思考时一个字节都不吐；如果直接在生成器里
        等，SSE 连接会安静两分钟，前端只能顶着省略号。这里先立刻发一条“思考中 0s”，
        之后每 _HEARTBEAT_SEC 推一次已用时；模型一旦出 reasoning_content 也原样转发。
        """
        q: queue.Queue = queue.Queue()
        # 快照历史：整轮超时后主流程会返回，daemon worker 可能还在读 messages，
        # 传 list 副本避免和后续轮次追加 history 互相踩。
        messages = list(self.history)

        def _worker() -> None:
            try:
                for item in self.llm.chat_stream(messages, tools=TOOL_SPECS):
                    q.put(("ev", item))
            except Exception as exc:      # 交给主生成器统一降级
                q.put(("err", exc))
            finally:
                q.put(("done", None))

        t0 = time.monotonic()
        yield ("status", "🤔 思考中 已用时 0s")
        threading.Thread(target=_worker, daemon=True).start()
        last_hb = 0.0
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                print(f"[LLM] 本轮总时长达到上限 {self._MAX_TURN_SECONDS:g}s，停止等待主模型流",
                      flush=True)
                raise _TurnDeadlineExceeded("turn deadline exceeded")
            try:
                tag, payload = q.get(timeout=0.2)
            except queue.Empty:
                elapsed = time.monotonic() - t0
                if elapsed - last_hb >= self._HEARTBEAT_SEC:
                    last_hb = elapsed
                    yield ("status", f"🤔 思考中 已用时 {int(elapsed)}s")
                continue
            if tag == "done":
                break
            if tag == "err":
                raise payload
            ev_kind, ev_payload = payload
            yield (ev_kind, ev_payload)

    def handle_stream(self, text: str):
        # 锁要罩住整个生成过程（工具调用、history 追加都在里面）。客户端中途断开、
        # 工具超时或任何异常都会走 finally，锁照常释放。日志打出等锁/拿锁/放锁，
        # 下一次卡住能直接看出是不是在等锁。
        with self._session_lock("流式"):
            yield from self._handle_stream(text)

    def _handle_stream(self, text: str):
        rev_pend = self.ctx.rev
        pend = self._resolve_pending(text)
        if pend is not None:
            yield ("text", pend)
            if self.ctx.rev != rev_pend:
                yield ("plan", {"rev": self.ctx.rev})
            return
        dining = self._direct_dining(text)
        if dining is not None:
            yield ("text", dining)
            if self.ctx.rev != rev_pend:
                yield ("plan", {"rev": self.ctx.rev})
            return
        if self.ctx.dining_prompt_open:
            # 上一轮问过餐饮预算，这一句答了别的：不重复追问
            self.ctx.dining_prompt_open = False
        if not self.llm.available:
            # 规则模式也先经过直接修改与直接排程分支，避免把整条行程重排。
            rev_before = self.ctx.rev
            yield ("status", "规则模式")
            direct = self._direct_export(text)
            if direct is None:
                direct = self._direct_order(text)
            if direct is None:
                direct = self._direct_city_plan(text)
            if direct is None:
                direct = self._direct_companion(text)
            if direct is None:
                direct = self._direct_edit(text)
            if direct is None:
                direct = self._direct_plan(text)
            yield ("text", direct if direct is not None else self._rule_turn(text))
            if self.ctx.rev != rev_before:
                yield ("plan", {"rev": self.ctx.rev})
            return
        rev0 = self.ctx.rev
        direct = self._direct_export(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_order(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_city_plan(text)
        if direct is not None:
            if self.ctx.rev != rev0:
                yield ("status", "⚡ 规则直通：已在目的地城市内完成排程")
            else:
                # 没给出发地时 _direct_city_plan 只设置了 pending_plan 在补问起点，不能报“已完成排程”
                yield ("status", "⚡ 先确认出发地")
            yield ("text", direct)
            if self.ctx.rev != rev0:
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_companion(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:      # 没改动就不用把右侧重画一遍
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_edit(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:      # 没改动就不用把右侧重画一遍
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_plan(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:
                yield ("plan", {"rev": self.ctx.rev})
            return
        direct = self._direct_lookup(text)
        if direct is not None:
            yield ("text", direct)
            if self.ctx.rev != rev0:
                yield ("plan", {"rev": self.ctx.rev})
            return
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        edit_intent = bool(self._EDIT_INTENT.search(text))
        build_intent = bool(self._KB_BUILD_INTENT.search(text))
        planned_this_turn = False
        edit_executed = 0
        turn_deadline = time.monotonic() + float(self._MAX_TURN_SECONDS)
        timeout_counts: dict[str, int] = {}
        tool_texts: list[str] = []
        turn_has_text = False

        def _finish_at_limit(prefix: str = "") -> list[tuple[str, str]]:
            """整轮预算到点的唯一收尾出口：一条状态 + 完整收尾句（保留已输出正文）。"""
            events = [("status", TURN_LIMIT_STATUS)]
            if prefix:
                events.append(("text", prefix))
                has_partial = True
            else:
                has_partial = turn_has_text
            closing = self._turn_timeout_text(has_partial=has_partial)
            hist = (prefix + "\n\n" + closing).strip() if prefix else closing
            self.history.append({"role": "assistant", "content": hist})
            events.append(("text", closing))
            return events

        for _round in range(self._MAX_TOOL_ROUNDS):
            if time.monotonic() >= turn_deadline:
                for ev in _finish_at_limit():
                    yield ev
                return
            final_text = ""
            calls: list[dict] = []
            round_parts: list[str] = []
            try:
                for kind, payload in self._stream_llm_with_status(deadline=turn_deadline):
                    if kind == "status":
                        yield ("status", payload)
                    elif kind == "text":
                        # 先攒着，流结束后统一修链接再输出，避免模型改错 URL 已发给前端
                        round_parts.append(payload)
                    elif kind == "reasoning":
                        yield ("thinking", payload)
                    elif kind == "tool_calls":
                        calls = payload or []
                    elif kind == "final":
                        final_text = payload
            except _TurnDeadlineExceeded:
                partial = "".join(round_parts) or final_text
                fixed_partial = fix_urls_in_answer(partial, tool_texts) if partial else ""
                for ev in _finish_at_limit(fixed_partial):
                    yield ev
                return
            except Exception as e:
                yield ("text", f"（LLM 流式异常，降级规则模式：{e}）\n{self._rule_turn(text)}")
                return
            round_final = final_text if final_text else "".join(round_parts)
            round_out = fix_urls_in_answer(round_final, tool_texts) if round_final else ""
            if round_out:
                turn_has_text = True
            if not calls:
                self.history.append({"role": "assistant", "content": round_out})
                if round_out:
                    yield ("text", round_out)
                return
            # 准备调工具前先看剩余预算；不足 3s 直接收尾，
            # 不发起这一批工具、也不让每个工具挨个被拒刷重复状态。
            if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                for ev in _finish_at_limit(round_out):
                    yield ev
                return
            # 组装 assistant 消息（含 tool_calls）并执行工具
            self.history.append({"role": "assistant", "content": round_out,
                                 "tool_calls": [{"id": c["id"], "type": "function",
                                                 "function": {"name": c["name"],
                                                              "arguments": c["args"]}}
                                                for c in calls]})
            if round_out:
                yield ("text", round_out)
            blocked = False
            order_results: list[str] = []
            for idx, c in enumerate(calls):
                if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                    for cc in calls[idx:]:
                        self.history.append({"role": "tool", "tool_call_id": cc["id"],
                                             "content": "（本轮时长已用尽，未执行）"})
                    for ev in _finish_at_limit():
                        yield ev
                    return
                name = c["name"]
                if name in self._KB_BUILD_TOOLS and not build_intent:
                    msg = (f"当前不是入库请求，不要调用 {name}。"
                           "普通问答请直接用 kb_ask（稳定攻略）或 live_ticket_price（门票/优惠）回答。")
                    self.history.append({"role": "tool", "tool_call_id": c["id"], "content": msg})
                    yield ("status", f"⏹ 跳过 {name}（非入库意图）")
                    continue
                if name in self._EDIT_TOOLS and (not edit_intent or planned_this_turn or edit_executed >= 1):
                    msg = ("（本轮已排好/改过行程，禁止继续自行增删景点。"
                           "当前行程保持不变，等用户明确指定加/撤哪个景点。）")
                    self.history.append({"role": "tool", "tool_call_id": c["id"], "content": msg})
                    yield ("status", f"⏹ 跳过自行增删 {name}（已排好行程不再自纠错）")
                    blocked = True
                    continue
                try:
                    args = json.loads(c["args"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                rev_before = self.ctx.rev
                try:
                    result = yield from self._stream_tool(
                        name, args, deadline=turn_deadline, timeout_counts=timeout_counts)
                except _TurnDeadlineExceeded:
                    for cc in calls[idx:]:
                        self.history.append({"role": "tool", "tool_call_id": cc["id"],
                                             "content": "（本轮时长已用尽，未执行）"})
                    for ev in _finish_at_limit():
                        yield ev
                    return
                tool_content = result[:4000]
                self.history.append({"role": "tool", "tool_call_id": c["id"],
                                     "content": tool_content})
                tool_texts.append(tool_content)
                if name == "export_report" and result.startswith("# 🌏"):
                    # 导出结果是给用户读的完整文本行程书，别让模型再压缩成摘要
                    fixed_result = fix_urls_in_answer(result, tool_texts)
                    self.history.append({"role": "assistant", "content": fixed_result})
                    yield ("text", fixed_result)
                    return
                if name in self._ORDER_TOOLS:
                    # 订票草稿/确认结果是成品（含四平台比价直达），原样透传，不让模型重写删减
                    order_results.append(result)
                if name in self._PLAN_TOOLS and self.ctx.rev != rev_before:
                    planned_this_turn = True
                if name in self._EDIT_TOOLS:
                    edit_executed += 1
                if self.ctx.rev != rev_before:
                    # 行程被工具改了：告诉前端重画右侧，webapp 负责存盘
                    yield ("plan", {"rev": self.ctx.rev})
            if order_results:
                final = fix_urls_in_answer("\n\n".join(order_results), tool_texts)
                self.history.append({"role": "assistant", "content": final})
                yield ("text", final)
                return
            if blocked:
                final = ("行程已排好，不再自动增删景点。如需调整，请直接说"
                         "“把某景点加到第N天”或“撤掉某景点”。")
                self.history.append({"role": "assistant", "content": final})
                yield ("text", final)
                return
        if time.monotonic() >= turn_deadline:
            for ev in _finish_at_limit():
                yield ev
            return
        final = (f"（本轮工具调用已达 {self._MAX_TOOL_ROUNDS} 轮上限，先停在这里；"
                 "需要继续操作请把需求拆成一句更明确的话再发给我。）")
        self.history.append({"role": "assistant", "content": final})
        yield ("text", final)

    # ---- LLM function-calling 循环 ----
    def _llm_turn(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        edit_intent = bool(self._EDIT_INTENT.search(text))
        build_intent = bool(self._KB_BUILD_INTENT.search(text))
        planned_this_turn = False
        edit_executed = 0
        turn_deadline = time.monotonic() + float(self._MAX_TURN_SECONDS)
        timeout_counts: dict[str, int] = {}
        tool_texts: list[str] = []
        turn_preambles: list[str] = []

        def _timeout_final(prefix: str = "") -> str:
            has_partial = bool(prefix)
            closing = self._turn_timeout_text(has_partial=has_partial)
            final = (prefix + "\n\n" + closing).strip() if prefix else closing
            self.history.append({"role": "assistant", "content": final})
            return final

        for _ in range(self._MAX_TOOL_ROUNDS):
            if time.monotonic() >= turn_deadline:
                return _timeout_final("\n\n".join(turn_preambles))
            try:
                msg = self._chat_with_deadline(turn_deadline)
            except _TurnDeadlineExceeded:
                return _timeout_final("\n\n".join(turn_preambles))
            calls = msg.get("tool_calls") or []
            raw_content = (msg.get("content") or "").strip()
            preamble = fix_urls_in_answer(raw_content, tool_texts) if raw_content else ""
            if not calls:
                self.history.append({"role": "assistant", "content": preamble})
                return preamble
            # 整轮预算不足 3s 时不再把这一批工具排队执行，直接完整收尾
            if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                return _timeout_final("\n\n".join(turn_preambles + ([preamble] if preamble else [])))
            msg_to_append = dict(msg)
            msg_to_append["content"] = preamble
            self.history.append(msg_to_append)
            if preamble:
                turn_preambles.append(preamble)
            blocked = False
            order_results: list[str] = []
            for idx, tc in enumerate(calls):
                if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                    for tc2 in calls[idx:]:
                        self.history.append({"role": "tool", "tool_call_id": tc2.get("id", ""),
                                             "content": "（本轮时长已用尽，未执行）"})
                    return _timeout_final("\n\n".join(turn_preambles))
                fn = tc.get("function", {})
                name = fn.get("name", "")
                if name in self._KB_BUILD_TOOLS and not build_intent:
                    msg_block = (f"当前不是入库请求，不要调用 {name}。"
                                 "普通问答请直接用 kb_ask（稳定攻略）或 live_ticket_price（门票/优惠）回答。")
                    self.history.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                         "content": msg_block})
                    continue
                if name in self._EDIT_TOOLS and (not edit_intent or planned_this_turn or edit_executed >= 1):
                    msg_block = ("（本轮已排好/改过行程，禁止继续自行增删景点。"
                                 "当前行程保持不变，等用户明确指定加/撤哪个景点。）")
                    self.history.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                         "content": msg_block})
                    blocked = True
                    continue
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                rev_before = self.ctx.rev
                try:
                    result = self._call_tool(name, args, deadline=turn_deadline,
                                             timeout_counts=timeout_counts)
                except _TurnDeadlineExceeded:
                    for tc2 in calls[idx:]:
                        self.history.append({"role": "tool", "tool_call_id": tc2.get("id", ""),
                                             "content": "（本轮时长已用尽，未执行）"})
                    return _timeout_final("\n\n".join(turn_preambles))
                tool_content = result[:4000]
                self.history.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                     "content": tool_content})
                tool_texts.append(tool_content)
                if name == "export_report" and result.startswith("# 🌏"):
                    fixed_result = fix_urls_in_answer(result, tool_texts)
                    self.history.append({"role": "assistant", "content": fixed_result})
                    return fixed_result
                if name in self._ORDER_TOOLS:
                    # 订票草稿/确认结果是成品，原样返回，不让模型压缩掉比价链接
                    order_results.append(result)
                if name in self._PLAN_TOOLS and self.ctx.rev != rev_before:
                    planned_this_turn = True
                if name in self._EDIT_TOOLS:
                    edit_executed += 1
            if order_results:
                final = fix_urls_in_answer("\n\n".join(order_results), tool_texts)
                self.history.append({"role": "assistant", "content": final})
                return final
            if blocked:
                final = ("行程已排好，不再自动增删景点。如需调整，请直接说"
                         "“把某景点加到第N天”或“撤掉某景点”。")
                self.history.append({"role": "assistant", "content": final})
                return final
        final = (f"（本轮工具调用已达 {self._MAX_TOOL_ROUNDS} 轮上限，先停在这里；"
                 "需要继续操作请把需求拆成一句更明确的话再发给我。）")
        self.history.append({"role": "assistant", "content": final})
        return final

    # ---- 规则降级路由 ----
    def _rule_turn(self, text: str) -> str:
        t = text.strip()
        # 采用方案
        if re.search(r"采用|选定?|就要?|换", t) and re.search(r"方案\s*[ABCabc]|方案[ABCabc]", t):
            return tool_adopt_option(self.ctx, t)
        m_adopt = re.fullmatch("[ABCabc](\u3010.*?\u3011)?[。!！.]*", t)
        if m_adopt and self.ctx.options:
            return tool_adopt_option(self.ctx, t)
        # 订单确认：带订单号，或已有草稿时的简单肯定语
        m_oid = re.search(r"GD-\d{8}-\d{4}", t)
        if m_oid or (self.ctx.last_order_id and
                     re.fullmatch(r"(好的?|嗯+|行|可以|确认[!！。.]*|下单吧?[!！。.]*|去下单|支付[!！。.]*)", t)):
            return tool_confirm_order(self.ctx, m_oid.group(0) if m_oid else "")
        # 票价（时效信息）：实时联网，不进 RAG 知识库；"门票怎么选/怎么买"仍算攻略问题
        # 走下面的 kb 分支。票务问句必须排在攻略与规划分支之前，避免因句子里有景点名被当成规划请求。
        if _PRICE_Q_RE.search(t) and not _PRICE_NOT_Q_RE.search(t):
            spots = match_spots_in_text(t)
            if spots:
                return tool_live_price(self.ctx, spots[0].name, t)
        # 知识库（深度问题优先于订票/攻略分支）
        if self._KB_BUILD_INTENT.search(t):
            spots = match_spots_in_text(t)
            if spots:
                return tool_kb_build(self.ctx, " ".join(s.name for s in spots))
            return "要入库哪些景点？例如：入库 广州塔 潮州古城"
        if re.search(r"知识库|门票怎么|几点.{0,4}人少|值不值得|带娃|老人.{0,4}适合|怎么买.{0,4}划算|避坑指南|开放时间", t):
            spots = match_spots_in_text(t)
            return tool_kb_ask(self.ctx, t, spots[0].name if spots else "")
        # 订票
        if re.search(r"订票|买票|下单|购票|预订", t):
            spots = match_spots_in_text(t)
            if spots:
                dm = re.search(r"(\d{4}-\d{2}-\d{2})", t)
                cm = re.search(r"(\d+)\s*(人|张|位|份)", t)
                return tool_prepare_order(self.ctx, spots[0].name,
                                          dm.group(1) if dm else "",
                                          int(cm.group(1)) if cm else 1)
            return "想订哪个景点的票？例如：订票 广州塔 2026-11-01 2人"
        # 天气
        if re.search(r"天气|下雨|气温|冷不冷|热不热|台风", t):
            city = next((c for c in CITY_CENTER if c in t), "") or _itinerary_city(self.ctx)
            dm = re.search(r"(\d{4}-\d{2}-\d{2})", t)
            return tool_weather(self.ctx, city, dm.group(1) if dm else "")
        # 高铁
        if re.search(r"高铁|火车|车次|动车|铁路|怎么去", t):
            dm = re.search(r"(\d{4}-\d{2}-\d{2})", t)
            cities = [c for c in CITY_CENTER if c in t]
            if len(cities) >= 2:
                return tool_trains(self.ctx, cities[0], cities[1], dm.group(1) if dm else "")
            return tool_trains(self.ctx, "", "", dm.group(1) if dm else "")
        # 住宿
        if re.search(r"住宿|酒店|住哪|过夜|民宿", t):
            city = next((c for c in CITY_CENTER if c in t), "")
            return tool_hotels(self.ctx, city)
        # 图片
        if re.search(r"图片|照片|长什么样|实拍|图", t):
            spots_img = match_spots_in_text(t)
            if spots_img:
                return tool_images(self.ctx, spots_img[0].name)
        # 导出报告
        if re.search(r"导出|报告|行程书|生成.*文档", t):
            return tool_export_report(self.ctx)
        # 攻略
        if re.search(r"攻略|小红书|避坑|笔记|怎么玩", t):
            spots = match_spots_in_text(t)
            if spots:
                return tool_search_guides(self.ctx, spots[0].name)
            return "想看哪个景点的攻略？例如：广州塔 攻略"
        # 美食
        if re.search(r"美食|吃|小吃|餐厅|觅食", t):
            for city in CITY_FOOD:
                if city in t:
                    return tool_search_food(self.ctx, city)
            spots = match_spots_in_text(t)
            if spots:
                return tool_search_food(self.ctx, spots[0].city)
            return "想了解哪个城市的美食？广东21市我都熟～"
        # 推荐 / 方案直达（地点+玩法意图）
        spots = match_spots_in_text(t)
        intent_loc = extract_location(t)
        intent_tags = extract_tags(t)
        dm_days = re.search(r"(\d+|[一二两三四五六七八九十]{1,2})\s*[日天]游", t)
        days_val = _days_from_text(dm_days.group(0)) if dm_days else 1
        days_val = days_val or 1
        if not spots and intent_loc and (intent_tags or dm_days or "玩" in t or "游" in t):
            d8i = re.search(r"(\d{4}-\d{2}-\d{2})", t)
            return tool_plan_options(self.ctx, intent_loc, "、".join(intent_tags),
                                     days_val, d8i.group(1) if d8i else "",
                                     _budget_from_text(t))
        if re.search(r"推荐|有什么.*去|哪里好玩|建议", t):
            city = next((c for c in CITY_CENTER if c in t), "") or intent_loc
            tag = intent_tags[0] if intent_tags else ""
            if tag and city:
                return tool_plan_options(self.ctx, city, tag, days_val)
            return tool_recommend(self.ctx, city, tag)
        # 规划
        spots = match_spots_in_text(t)
        dm_days = _days_from_text(t)
        d8 = re.search(r"(\d{4}-\d{2}-\d{2})", t)
        pace = ("compact" if re.search(r"紧凑|特种兵|赶一点", t)
                else "relaxed" if re.search(r"从容|悠闲|慢一点|轻松|度假", t) else "")
        budget = _budget_from_text(t)
        if spots or "规划" in t or "路线" in t or "行程" in t:
            if spots:
                return _plan_guard(self.ctx, "、".join(s.name for s in spots),
                                   dm_days, d8.group(1) if d8 else "", pace, budget, text=t)
            return ("把想去的景点发给我即可规划，例如：\n"
                    "  规划 广州塔 陈家祠 沙面 北京路 2天\n"
                    "  潮州古城 广济桥 韩文公祠 攻略\n"
                    "  订票 长隆野生动物世界 2026-11-01 2人\n"
                    "  惠州有什么海滩推荐")
        return ("我可以帮你：①规划广东多日路线 ②查城市美食 ③聚合小红书等平台攻略 "
                "④订票（生成订单→确认→跳转美团/携程支付）⑤导出行程书。\n"
                "试试：规划 广州塔 陈家祠 沙面 白云山 2天")
