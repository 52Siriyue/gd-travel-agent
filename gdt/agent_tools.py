# 19 个对话工具的实现：排程、推荐、天气、车次、住宿、攻略、票价、订单与导出
"""Agent 工具实现：票价、方案、人群修改、加减景点、美食攻略、订票与文本行程书。"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import booking, companion, report
from .agent_text import _budget_from_text, _dining_ask_suffix, _match_or_hint
from .data_food import CITY_FOOD, city_food_line
from .data_spots import CITY_CENTER, SPOTS, location_label, match_spot, recommend, spots_by_location
from .planner import (Itinerary, _fmt_duration, budget_overview, format_itinerary, format_options,
                      origin_label, plan_options, stay_hint, ticket_estimate_text, transport_line)
from .search import format_food, search_food_online, search_guides_online
from .summarizer import summarize_food, summarize_guides


@dataclass
class TripContext:
    """一次会话内的共享状态。"""
    itinerary: Itinerary | None = None
    bundle: report.ReportBundle | None = None
    # 最近一次导出的产物路径 (md, html[, pdf])：Web 端拿它把 md/html 先给用户，
    last_export: tuple | None = None
    # True（Web 会话）：聊天里导出只出 md/html，PDF 交后台任务，前端长连接推回
    defer_pdf: bool = False
    last_reply_food: dict[str, str] = field(default_factory=dict)
    last_order_id: str | None = None
    options: list = field(default_factory=list)   # 方案直达: [(letter, desc, Itinerary)]
    # 行程版本号：每被工具改一次就 +1。Web 端靠它判断"要不要把右侧重画一遍"，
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
    data = booking.compare_data(m.name, ask)
    price, src = data["price"], data["source"]
    links = data["links"]
    compare_lines = "\n".join(booking.compare_link_lines(links, skip_empty=False))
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


def _apply_companion_arg(ctx: TripContext, companion_arg: str, said: str = "") -> list[str]:
    ks = companion.normalize_keys(companion_arg)
    if ks:
        ctx.companion_keys, ctx.companion = ks, ks[0]
        ctx.companion_explicit = True
        ctx.companion_said = said or "、".join(companion.PROFILES_MAP[k].label for k in ks)
    return ks


def tool_plan_options(ctx: TripContext, location: str, tags: str = "",
                      days: int = 1, date: str = "", budget: float = 0.0,
                      companion_arg: str = "") -> str:
    """意图 → 3个成型方案。tags 支持顿号/逗号/空格分隔。"""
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
    _apply_companion_arg(ctx, companion_arg)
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


def _companion_saved_reply(ctx: TripContext, budget: float) -> str:
    labs = "+".join(companion.PROFILES_MAP[k].label for k in ctx.companion_keys) or ctx.companion or "当前偏好"
    labels = ctx.companion_prefs.get("labels") or []
    extra = ("；偏好：" + "、".join(labels)) if labels else ""
    if budget > 0:
        extra += f"；预算 ¥{budget:g}/人"
    return f"已记下：之后排行程按{labs}出行来安排{extra}。告诉我景点和天数就能排。"


def _apply_companion_revision(ctx: TripContext, it: Itinerary, *, keep, explicit_text: str,
                              pref: dict, budget: float) -> tuple[Itinerary, str]:
    new_it, line, _ = companion.revise(
        it, ctx.companion_prefs, explicit_keys=keep, explicit_text=explicit_text,
        new_pref=pref, budget=budget)
    ctx.itinerary = new_it
    ctx.bundle = report.ReportBundle(itinerary=new_it)
    ctx.companion = new_it.companion or ctx.companion
    ctx.rev += 1
    reply = line + "\n\n" + format_itinerary(new_it)
    ask = _dining_ask_suffix(ctx, new_it) if budget > 0 else ""
    if ask:
        reply += "\n\n" + ask
    return new_it, reply


def tool_set_companion(ctx: TripContext, companion_arg: str = "", prefer: str = "",
                       avoid: str = "", save_money: bool = False, text: str = "",
                       budget: float = 0.0) -> str:
    """后续对话改人群 / 改偏好 / 改预算：以最新明确说法为准，立刻重排当前行程并说清改了什么。"""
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
        return _companion_saved_reply(ctx, budget)
    keep = keys or (ctx.companion_keys if ctx.companion_explicit else None)
    _, reply = _apply_companion_revision(
        ctx, it, keep=keep, explicit_text=said or ctx.companion_said, pref=pref, budget=budget)
    return reply


def tool_add_spot(ctx: TripContext, spot: str = "", day: int = 0) -> str:
    """把景点加进当前行程的某一天；day 为空时挑景点最少的那天。"""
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
    """对话里直接读的文本版行程书（总览 + 逐日 + 比价 + 订票清单 + 提示 + 文件）。"""
    from pathlib import Path

    lines: list[str] = ["# 🌏 广东行程规划书"]
    span = f" · {it.start_date} 出发" if it.start_date else ""
    route = " → ".join(dict.fromkeys(c for d in it.days for c in d.cities))
    lines.append(f"**{len(it.days)} 天 · {len(it.spot_list())} 个景点 · 约 {it.total_km:g} km · "
                 f"{ticket_estimate_text(it)}{span}**"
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


def _parallel_map(fn, items, *, max_workers: int = 4) -> list:
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items) or 1)) as ex:
        return list(ex.map(fn, items))


def _weather_blocks(it, bundle, weather_fn) -> list[tuple[str, str]]:
    if bundle.weather_blocks or not it.start_date:
        return []

    def one(d):
        try:
            return (f"第{d.index}天 · {d.cities[0]} · {d.date}",
                    weather_fn(d.cities[0], d.date))
        except Exception:
            return None

    # 逐日天气彼此独立，串行一条就是一次往返
    return [x for x in _parallel_map(one, it.days[:5]) if x]


def _train_blocks(it, bundle, train_fn) -> list[str]:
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
            return train_fn(a, b, date)
        except Exception as e:
            return f"{a} → {b} 查询失败：{e}"

    # 多段城际查询互不依赖，并发执行。
    # 最多三路：12306 按出口 IP 限流，再多就是自己撞风控。
    return _parallel_map(one, legs, max_workers=3)


def _image_blocks(it, bundle, image_fn) -> list[tuple[str, str]]:
    if bundle.image_blocks:
        return []
    spots = list({s.id: s for s in it.spot_list()}.values())

    def _thumb(s) -> tuple[str, str] | None:
        try:
            imgs = image_fn(s, 1)
            return (s.name, imgs[0]["thumb"]) if imgs else None
        except Exception:
            return None

    # 每个景点一次图搜（冷启动 1 秒级），8 个景点串着抓要等到怀疑没反应
    return [x for x in _parallel_map(_thumb, spots) if x]


def _hotel_scope(it) -> str:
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


def _hotel_blocks(it, bundle, hotel_fn, overnight_fn) -> list[tuple[str, str]]:
    if bundle.hotel_blocks:
        return []
    scope = _hotel_scope(it)
    cities = overnight_fn(it)[:2]

    def one(c: str):
        try:
            return (c, hotel_fn(c, scope=scope))
        except Exception:
            return None

    # 两城过夜的搜索与总结互不依赖，并发查询。
    if len(cities) > 1:
        return [x for x in _parallel_map(one, cities, max_workers=len(cities)) if x]
    return [x for x in (one(c) for c in cities) if x]


def _compare_blocks(it, bundle, compare_fn) -> list[dict]:
    """门票比价板块：只列收费景点（ticket>0），去重，保留行程里的出现顺序。"""
    if bundle.compare_blocks:
        return []
    spots = list({s.id: s for s in it.spot_list()}.values())
    paid = [s for s in spots if s.ticket > 0]
    if not paid:
        return []

    def one(s):
        try:
            return compare_fn(s.name)
        except Exception:
            return None

    # 每个景点一次实时查价 + 直达解析（单次 2~3 秒），景点间并发；
    # 同一景点 30 分钟内走 compare_data 缓存，重复导出/先问过价都不再联网。
    return [x for x in _parallel_map(one, paid) if x]


def tool_export_report(ctx: TripContext, with_pdf: bool = True, *, weather_fn=None,
                      train_fn=None, image_fn=None, hotel_fn=None, overnight_fn=None,
                      compare_fn=None, chat_fn=None, adopt_fn=None) -> str:
    """导出行程书。with_pdf=False 只出 md/html，PDF 交给调用方后台补。"""
    if not ctx.itinerary:
        if ctx.options:   # 有方案未采用 → 自动采用第一个
            adopt_fn(ctx, ctx.options[0][0])
        else:
            return "还没有行程。先发给我一些景点（或说“三水区一日游 漂流爬山”拿现成方案）"
    it = ctx.itinerary
    bundle = ctx.bundle
    if bundle is None:
        # 记回会话里：导一次已经抓过天气/高铁/配图/住宿，再导一次不该重抓。
        # 行程一改（规划/加景点/撤景点/重排）都会换新的 bundle，不会用旧块。
        bundle = ctx.bundle = report.ReportBundle(itinerary=it)

    jobs = (
        lambda: _weather_blocks(it, bundle, weather_fn),
        lambda: _train_blocks(it, bundle, train_fn),
        lambda: _image_blocks(it, bundle, image_fn),
        lambda: _hotel_blocks(it, bundle, hotel_fn, overnight_fn),
        lambda: _compare_blocks(it, bundle, compare_fn),
    )
    # 天气、高铁、配图、住宿、比价互不依赖，并发执行。
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(f) for f in jobs]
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
    return chat_fn(it, bundle, ctx.last_export,
                             pdf_pending=(not with_pdf and pdfp is None))
