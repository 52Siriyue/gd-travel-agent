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
                      format_itinerary, format_options, origin_label,
                      plan_options, plan_route, refresh_budget_check, stay_hint,
                      ticket_estimate_text, transport_line, TICKET_PRICE_NOTE)
from .rag_kb import build_kb, kb_answer
from .search import format_food, search_food_online, search_guides_online
from .summarizer import get_llm, summarize_food, summarize_guides
from .trains import query_trains
from .weather import cached_weather


from .agent_direct import (  # noqa: E402  (旧符号从 gdt.agent 继续可访问)
    _ORIGIN_DEPART_RE, _ORIGIN_LANDMARK_KEYS, _ORIGIN_LANDMARKS, _ORIGIN_SKIP_RE,
    _OUTSIDE_ORIGIN_HINTS, _ask_origin, _build_district_city_map, _district_city,
    _landmark_city, _origin_city, _outside_origin_hint,
    _origin_from_text as _origin_from_text_impl, _origin_pick as _origin_pick_impl,
    _origin_point_for_text as _origin_point_for_text_impl,
)
from .agent_prompts import SYSTEM_PROMPT, build_system_prompt  # noqa: E402
from .agent_text import (  # noqa: E402
    DINING_ASK_TEXT, _CN_NUM, _DINING_DECLINE_RE, _DINING_KW, _TAG_VOCAB,
    _TRAILING_URL_PUNCT, _URL_RE, _budget_from_text, _days_from_text, _dining_ask_suffix,
    _edit_distance, _extract_urls, _match_or_hint, _pace_from_text, _parse_dining_budget,
    _people_from_text, _small_count, _split_spot_names, _text_pref_boost, _url_host,
    extract_location, extract_tags, fix_urls_in_answer,
)
from .agent_types import TripContext  # noqa: E402


def _origin_pick(text: str) -> tuple[str, bool]:
    return _origin_pick_impl(text, geocode_city=geocode_city)


def _origin_point_for_text(text: str, city: str) -> dict | None:
    return _origin_point_for_text_impl(text, city, resolve_origin_point=resolve_origin_point)


def _origin_from_text(text: str) -> tuple[str, dict | None]:
    return _origin_from_text_impl(text, geocode_city=geocode_city,
                                  resolve_origin_point=resolve_origin_point)

from . import agent_export
from .agent_tools import (  # noqa: E402  (旧符号继续从 gdt.agent 可访问)
    TOOL_SPECS, _PRICE_NOT_Q_RE, _PRICE_Q_RE, _activate_trip, _chat_report_text,
    _ctx_companion_prefs, _spec, _sync_ctx_companion, tool_add_spot, tool_adopt_option,
    tool_confirm_order, tool_live_price, tool_plan_options, tool_prepare_order,
    tool_recommend, tool_remove_spot, tool_search_food, tool_search_guides,
    tool_set_companion,
)


def tool_export_report(ctx: TripContext, with_pdf: bool = True) -> str:
    return agent_export.tool_export_report(
        ctx, with_pdf, weather_fn=cached_weather, train_fn=query_trains,
        image_fn=spot_images, hotel_fn=suggest_hotels, overnight_fn=overnight_cities,
        compare_fn=booking.compare_data, chat_fn=_chat_report_text,
        adopt_fn=tool_adopt_option)


# 整轮预算与工具轮数上限提取为模块常量，实例属性仍可覆盖（测试用）。
MAX_TURN_SECONDS = 120.0
MAX_TOOL_ROUNDS = 3
TURN_MIN_REMAIN_SECONDS = 3.0   # 剩余预算不足这个数就不再派发新工具，直接收尾
TURN_LIMIT_STATUS = "⏱ 已达到本轮时长上限，先停在这里"

# 城市+天数直通排程（_direct_city_plan）可选点配置
DIRECT_MAX_SPOTS_PER_DAY = 3        # 一天最多排几个点（含空档补点）
DIRECT_DAY_RESERVE_MINUTES = 60     # 每天至少留出的自由活动余量
DIRECT_GAP_SUPPLEMENT_MINUTES = 120 # 白天空档超过这个分钟数就再补 1 个顺路点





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




# ------------------------------------------------------------------ 工具实现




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








# ------------------------------------------------------------------ 工具注册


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
