# 会话入口与路由：维护 TripContext，分发规则直通与模型工具调用，处理流式输出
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

from datetime import datetime

from . import agent_direct, agent_tools, booking, companion, report
from .data_food import CITY_FOOD
from .data_spots import CITY_CENTER, match_spot, match_spots_in_text
from .geo import GeoPoint, geocode_city, resolve_origin_point
from .hotels import overnight_cities, suggest_hotels
from .images import format_images, spot_images
from .planner import (Itinerary, budget_check_line, format_itinerary,
                      plan_route, refresh_budget_check)
from .rag_kb import build_kb, kb_answer
from .summarizer import get_llm
from .trains import query_trains
from .weather import cached_weather

from .agent_direct import (
    _ask_origin, _origin_city, _outside_origin_hint,
    _origin_from_text as _origin_from_text_impl,
    _origin_pick as _origin_pick_impl,
    _origin_point_for_text as _origin_point_for_text_impl,
)
from .agent_text import (
    _DINING_DECLINE_RE, _DINING_KW, _budget_from_text, _days_from_text,
    _dining_ask_suffix, _pace_from_text, _parse_dining_budget,
    _people_from_text, _split_spot_names, extract_location, extract_tags,
    fix_urls_in_answer,
)
from .agent_tools import (
    TOOL_SPECS, _PRICE_NOT_Q_RE, _PRICE_Q_RE, _apply_companion_arg,
    _chat_report_text, tool_add_spot, tool_adopt_option, tool_confirm_order,
    tool_live_price, tool_plan_options, tool_prepare_order, tool_recommend,
    tool_remove_spot, tool_search_food, tool_search_guides, tool_set_companion,
    TripContext,
)


def build_system_prompt() -> str:
    """系统提示带上当天日期。"""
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


def _origin_pick(text: str) -> tuple[str, bool]:
    return _origin_pick_impl(text, geocode_city=geocode_city)


def _origin_point_for_text(text: str, city: str) -> dict | None:
    return _origin_point_for_text_impl(text, city, resolve_origin_point=resolve_origin_point)


def _origin_from_text(text: str) -> tuple[str, dict | None]:
    return _origin_from_text_impl(text, geocode_city=geocode_city,
                                  resolve_origin_point=resolve_origin_point)


def tool_export_report(ctx: TripContext, with_pdf: bool = True) -> str:
    return agent_tools.tool_export_report(
        ctx, with_pdf, weather_fn=cached_weather, train_fn=query_trains,
        image_fn=spot_images, hotel_fn=suggest_hotels, overnight_fn=overnight_cities,
        compare_fn=booking.compare_data, chat_fn=_chat_report_text,
        adopt_fn=tool_adopt_option)


# 整轮预算与工具轮数上限提取为模块常量，实例属性仍可覆盖（测试用）。
MAX_TURN_SECONDS = 120.0
MAX_TOOL_ROUNDS = 3
TURN_MIN_REMAIN_SECONDS = 3.0   # 剩余预算不足这个数就不再派发新工具，直接收尾
TURN_LIMIT_STATUS = "⏱ 已达到本轮时长上限，先停在这里"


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
    """所有规划入口的统一闸门：起点明确（句子里说了 / 本会话确认过 / 用户选了就在当地）才排。"""
    t = text or ""
    keys, said = companion.detect_explicit(t)
    ks_arg = _apply_companion_arg(ctx, companion_arg, said)
    if not ks_arg and keys:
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
    _apply_companion_arg(ctx, companion_arg)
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
    # 直通路由的正则与常量统一放在 agent_direct（旧类属性名保留为别名）
    _COMP_SKIP = agent_direct.COMP_SKIP
    _COMP_MODIFY_SPOT = agent_direct.COMP_MODIFY_SPOT
    _DIRECT_ASK = agent_direct.DIRECT_ASK
    _DIRECT_STOP = agent_direct.DIRECT_STOP
    _DIRECT_NOISE = agent_direct.DIRECT_NOISE
    _CITY_PLAN_STOP = agent_direct.CITY_PLAN_STOP
    _MAX_TURNS = 24      # 保留最近 24 条消息（约 12 轮），够接住"刚才那个"这类指代
    _MAX_TOOL_ROUNDS = MAX_TOOL_ROUNDS  # 模型工具轮次上限：避免无休止自纠错循环
    _HEARTBEAT_SEC = 2.0 # 等待模型/工具时每 2 秒推一次已用时心跳
    _EDIT_TOOLS = ("add_spot", "remove_spot")
    _KB_BUILD_TOOLS = ("kb_build", "kb_refresh")
    _PLAN_TOOLS = ("plan_trip", "plan_options", "adopt_plan")
    _ORDER_TOOLS = ("prepare_ticket_order", "confirm_order")
    # 工具级超时（秒）。kb_ask 内部是检索+LLM 生成，给 25s；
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
        """只留最近的对话，防止长会话把上下文撑爆。"""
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
        """处理用户对餐饮预算追问的回答（或后续主动指定/取消餐饮预算）。"""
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


    # 模型把工具返回的失败润色成“已经改好了”时用的兜底判据
    _CLAIM_EDIT = re.compile(r"(已经|已)(把|将|为您|给你)?[^。，\n]{0,14}(加|撤|移除|删|去掉)")

    # 天气 / 车次 / 住宿这类"查一下"的问题，工具本身就吐成稿文本（车次表、
    _LOOKUP_CATS = (
        ("hotel", re.compile(r"住宿|酒店|住哪|过夜|民宿")),
        ("weather", re.compile(r"天气|下雨|气温|冷不冷|热不热|台风")),
        ("train", re.compile(r"高铁|火车|车次|动车|铁路|怎么去")),
    )
    _LOOKUP_STOP = re.compile(
        r"规划|路线|行程|安排|预算|订票|买票|下单|攻略|导出|加进|加到|撤掉|去掉|"
        r"图片|照片|美食|小吃")

    def _direct_companion(self, text: str) -> str | None:
        return agent_direct.direct_companion(self, text)

    def _direct_edit(self, text: str) -> str | None:
        return agent_direct.direct_edit(self, text)

    def _direct_city_plan(self, text: str) -> str | None:
        return agent_direct.direct_city_plan(
            self, text, plan_guard=_plan_guard, origin_from_text=_origin_from_text)

    def _direct_steps(self):
        return (("export", self._direct_export), ("order", self._direct_order),
                ("city_plan", self._direct_city_plan),
                ("companion", self._direct_companion), ("edit", self._direct_edit),
                ("plan", self._direct_plan), ("lookup", self._direct_lookup))

    def _direct_result(self, text: str, *, with_lookup: bool = True,
                       truthy: bool = False) -> str | None:
        for name, fn in self._direct_steps():
            if name == "lookup" and not with_lookup:
                break
            out = fn(text)
            if (out if truthy else out is not None):
                return out
        return None

    def _text_events(self, text: str, rev_before: int):
        events = [("text", text)]
        if self.ctx.rev != rev_before:
            events.append(("plan", {"rev": self.ctx.rev}))
        return events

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
        """有待确认的规划请求（等用户回出发城市）时，先看这句是不是在回答它。"""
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
            direct = self._direct_result(text, truthy=True)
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

    _EXPORT_INTENT = re.compile(
        r"导出|行程书|计划书|生成.{0,6}(?:文档|报告|pdf|markdown|md)|(?:出|给我|发我).{0,4}(?:行程书|计划书|文档)")
    _EXPORT_OTHER = re.compile(
        r"订票|买票|下单|天气|高铁|车次|住宿|酒店|民宿|攻略|推荐|有什么|门票|开放时间|几点|避坑|"
        r"撤掉|去掉|加到|加进|规划|重排|改节奏|改日期|亲子|情侣|带娃|带爸妈|预算|夜景|主题乐园|省点")

    def _direct_export(self, text: str) -> str | None:
        """说“导出 / 出计划书 / 行程书”就直接把完整文本行程书给用户。"""
        t = text.strip()
        if self._EXPORT_OTHER.search(t) or not self._EXPORT_INTENT.search(t):
            return None
        self.history.append({"role": "user", "content": t})
        out = tool_export_report(self.ctx, with_pdf=not getattr(self.ctx, "defer_pdf", False))
        self.history.append({"role": "assistant", "content": out})
        return out

    _ORDER_INTENT = re.compile(r"订票|买票|下单|购票|预订")

    def _direct_order(self, text: str) -> str | None:
        """明确点名景点的订票句直接出订单草稿原文，不交给模型压缩改写。"""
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


    def _direct_plan(self, text: str) -> str | None:
        """点名了景点又要排行程时，直接排，不绕模型。"""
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

    def _blocked_tool(self, name: str, *, build_intent: bool, edit_intent: bool,
                      planned: bool, edit_count: int):
        if name in self._KB_BUILD_TOOLS and not build_intent:
            return "skip", (f"当前不是入库请求，不要调用 {name}。"
                            "普通问答请直接用 kb_ask（稳定攻略）或 live_ticket_price（门票/优惠）回答。")
        if name in self._EDIT_TOOLS and (not edit_intent or planned or edit_count >= 1):
            return "blocked", ("（本轮已排好/改过行程，禁止继续自行增删景点。"
                               "当前行程保持不变，等用户明确指定加/撤哪个景点。）")
        return None

    def _finish_tool_round(self, order_results: list[str], blocked: bool,
                           tool_texts: list[str]) -> str | None:
        if order_results:
            final = fix_urls_in_answer("\n\n".join(order_results), tool_texts)
        elif blocked:
            final = ("行程已排好，不再自动增删景点。如需调整，请直接说"
                     "“把某景点加到第N天”或“撤掉某景点”。")
        else:
            return None
        self.history.append({"role": "assistant", "content": final})
        return final

    def _mark_calls_unrun(self, call_ids) -> None:
        for cid in call_ids:
            self.history.append({"role": "tool", "tool_call_id": cid,
                                 "content": "（本轮时长已用尽，未执行）"})

    def _start_tool_thread(self, name: str, args: dict):
        """把一次 _dispatch 放进 daemon 线程，立刻返回（queue, 起始时间）。"""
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
        """生成器版工具执行：yield status（开始/心跳/完成/超时），return 工具文本。"""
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
        """阻塞版工具执行（非流式 handle 用）：直接消费流式版本的返回值。"""
        gen = self._stream_tool(name, args, deadline=deadline, timeout_counts=timeout_counts)
        try:
            while True:
                next(gen)
        except StopIteration as done:
            return done.value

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
        """把阻塞的 LLM 流放进后台线程，主线程按心跳节奏 yield 状态/事件。"""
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
        with self._session_lock("流式"):
            yield from self._handle_stream(text)

    def _handle_stream(self, text: str):
        pre = self._stream_pre_route(text)
        if pre is not None:
            for ev in pre:
                yield ev
            return
        yield from self._stream_online(text)

    def _stream_pre_route(self, text: str):
        """待确认/餐饮/规则模式的直通阶段；返回事件列表表示已处理完，None 继续 LLM。"""
        rev_pend = self.ctx.rev
        pend = self._resolve_pending(text)
        if pend is not None:
            return self._text_events(pend, rev_pend)
        dining = self._direct_dining(text)
        if dining is not None:
            return self._text_events(dining, rev_pend)
        if self.ctx.dining_prompt_open:
            # 上一轮问过餐饮预算，这一句答了别的：不重复追问
            self.ctx.dining_prompt_open = False
        if not self.llm.available:
            # 规则模式也先经过直接修改与直接排程分支，避免把整条行程重排。
            rev_before = self.ctx.rev
            direct = self._direct_result(text, with_lookup=False)
            events: list[tuple[str, str]] = [("status", "规则模式")]
            events.append(("text", direct if direct is not None else self._rule_turn(text)))
            if self.ctx.rev != rev_before:
                events.append(("plan", {"rev": self.ctx.rev}))
            return events
        return None

    def _stream_online(self, text: str):
        direct_events = self._online_direct_events(text)
        if direct_events is not None:
            for ev in direct_events:
                yield ev
            return
        yield from self._stream_llm_loop(text)

    def _online_direct_events(self, text: str):
        """LLM 模式下的规则直通链；命中返回事件列表，未命中返回 None。"""
        rev0 = self.ctx.rev
        for name, fn in self._direct_steps():
            direct = fn(text)
            if direct is None:
                continue
            statuses = ()
            if name == "city_plan":
                statuses = ("⚡ 规则直通：已在目的地城市内完成排程" if self.ctx.rev != rev0
                            else "⚡ 先确认出发地",)
            events = [("status", s) for s in statuses]
            events.append(("text", direct))
            if self.ctx.rev != rev0:
                events.append(("plan", {"rev": self.ctx.rev}))
            return events
        return None

    def _stream_llm_call(self, c: dict, calls: list[dict], idx: int, *, turn_deadline: float,
                         timeout_counts: dict, tool_texts: list[str], edit_intent: bool,
                         build_intent: bool, state: dict, finish_at_limit):
        """执行一批工具调用里的一个；yield 事件，返回 ok/blocked/end/export 控制码。"""
        if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
            self._mark_calls_unrun(cc["id"] for cc in calls[idx:])
            for ev in finish_at_limit():
                yield ev
            return "end"
        name = c["name"]
        block = self._blocked_tool(name, build_intent=build_intent, edit_intent=edit_intent,
                                   planned=state["planned_this_turn"],
                                   edit_count=state["edit_executed"])
        if block:
            code, msg = block
            self.history.append({"role": "tool", "tool_call_id": c["id"], "content": msg})
            if code == "skip":
                yield ("status", f"⏹ 跳过 {name}（非入库意图）")
                return "ok"
            yield ("status", f"⏹ 跳过自行增删 {name}（已排好行程不再自纠错）")
            return "blocked"
        try:
            args = json.loads(c["args"] or "{}")
        except json.JSONDecodeError:
            args = {}
        rev_before = self.ctx.rev
        try:
            result = yield from self._stream_tool(
                name, args, deadline=turn_deadline, timeout_counts=timeout_counts)
        except _TurnDeadlineExceeded:
            self._mark_calls_unrun(cc["id"] for cc in calls[idx:])
            for ev in finish_at_limit():
                yield ev
            return "end"
        tool_content = result[:4000]
        self.history.append({"role": "tool", "tool_call_id": c["id"],
                             "content": tool_content})
        tool_texts.append(tool_content)
        if name == "export_report" and result.startswith("# 🌏"):
            # 导出结果是给用户读的完整文本行程书，别让模型再压缩成摘要
            fixed_result = fix_urls_in_answer(result, tool_texts)
            self.history.append({"role": "assistant", "content": fixed_result})
            yield ("text", fixed_result)
            return "export"
        if name in self._ORDER_TOOLS:
            # 订票草稿/确认结果是成品（含四平台比价直达），原样透传，不让模型重写删减
            state["order_results"].append(result)
        if name in self._PLAN_TOOLS and self.ctx.rev != rev_before:
            state["planned_this_turn"] = True
        if name in self._EDIT_TOOLS:
            state["edit_executed"] += 1
        if self.ctx.rev != rev_before:
            # 行程被工具改了：告诉前端重画右侧，webapp 负责存盘
            yield ("plan", {"rev": self.ctx.rev})
        return "ok"

    def _limit_events(self, prefix: str = "", *, turn_has_text: bool = False):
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

    def _stream_llm_loop(self, text: str):
        self.history.append({"role": "user", "content": text})
        self._trim_history()
        edit_intent = bool(self._EDIT_INTENT.search(text))
        build_intent = bool(self._KB_BUILD_INTENT.search(text))
        state = {"planned_this_turn": False, "edit_executed": 0, "order_results": []}
        turn_deadline = time.monotonic() + float(self._MAX_TURN_SECONDS)
        timeout_counts: dict[str, int] = {}
        tool_texts: list[str] = []
        turn_has_text = False

        for _round in range(self._MAX_TOOL_ROUNDS):
            if time.monotonic() >= turn_deadline:
                for ev in self._limit_events(turn_has_text=turn_has_text):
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
                for ev in self._limit_events(fixed_partial, turn_has_text=turn_has_text):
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
                for ev in self._limit_events(round_out, turn_has_text=turn_has_text):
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
            state["order_results"] = []
            for idx, c in enumerate(calls):
                code = yield from self._stream_llm_call(
                    c, calls, idx, turn_deadline=turn_deadline, timeout_counts=timeout_counts,
                    tool_texts=tool_texts, edit_intent=edit_intent, build_intent=build_intent,
                    state=state, finish_at_limit=lambda prefix="": self._limit_events(prefix, turn_has_text=turn_has_text))
                if code == "end" or code == "export":
                    return
                if code == "blocked":
                    blocked = True
            final = self._finish_tool_round(state["order_results"], blocked, tool_texts)
            if final is not None:
                yield ("text", final)
                return
        if time.monotonic() >= turn_deadline:
            for ev in self._limit_events(turn_has_text=turn_has_text):
                yield ev
            return
        final = (f"（本轮工具调用已达 {self._MAX_TOOL_ROUNDS} 轮上限，先停在这里；"
                 "需要继续操作请把需求拆成一句更明确的话再发给我。）")
        self.history.append({"role": "assistant", "content": final})
        yield ("text", final)


    def _timeout_final_commit(self, prefix: str = "") -> str:
        has_partial = bool(prefix)
        closing = self._turn_timeout_text(has_partial=has_partial)
        final = (prefix + "\n\n" + closing).strip() if prefix else closing
        self.history.append({"role": "assistant", "content": final})
        return final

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

        for _ in range(self._MAX_TOOL_ROUNDS):
            if time.monotonic() >= turn_deadline:
                return self._timeout_final_commit("\n\n".join(turn_preambles))
            try:
                msg = self._chat_with_deadline(turn_deadline)
            except _TurnDeadlineExceeded:
                return self._timeout_final_commit("\n\n".join(turn_preambles))
            calls = msg.get("tool_calls") or []
            raw_content = (msg.get("content") or "").strip()
            preamble = fix_urls_in_answer(raw_content, tool_texts) if raw_content else ""
            if not calls:
                self.history.append({"role": "assistant", "content": preamble})
                return preamble
            # 整轮预算不足 3s 时不再把这一批工具排队执行，直接完整收尾
            if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                return self._timeout_final_commit("\n\n".join(turn_preambles + ([preamble] if preamble else [])))
            msg_to_append = dict(msg)
            msg_to_append["content"] = preamble
            self.history.append(msg_to_append)
            if preamble:
                turn_preambles.append(preamble)
            blocked = False
            order_results: list[str] = []
            for idx, tc in enumerate(calls):
                if turn_deadline - time.monotonic() < self._MIN_TOOL_REMAIN_SECONDS:
                    self._mark_calls_unrun(tc2.get("id", "") for tc2 in calls[idx:])
                    return self._timeout_final_commit("\n\n".join(turn_preambles))
                fn = tc.get("function", {})
                name = fn.get("name", "")
                block = self._blocked_tool(name, build_intent=build_intent,
                                           edit_intent=edit_intent,
                                           planned=planned_this_turn,
                                           edit_count=edit_executed)
                if block:
                    code, msg_block = block
                    self.history.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                         "content": msg_block})
                    blocked = blocked or code == "blocked"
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
                    self._mark_calls_unrun(tc2.get("id", "") for tc2 in calls[idx:])
                    return self._timeout_final_commit("\n\n".join(turn_preambles))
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
            final = self._finish_tool_round(order_results, blocked, tool_texts)
            if final is not None:
                return final
        final = (f"（本轮工具调用已达 {self._MAX_TOOL_ROUNDS} 轮上限，先停在这里；"
                 "需要继续操作请把需求拆成一句更明确的话再发给我。）")
        self.history.append({"role": "assistant", "content": final})
        return final


    def _rule_lookup(self, t: str) -> str | None:
        """规则模式的“查一下”分支（天气/高铁/住宿/图片/导出/攻略/美食）。"""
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
        hit = self._rule_lookup(t)
        if hit is not None:
            return hit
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

