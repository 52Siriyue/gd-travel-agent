"""起点解析与规划直通辅助（不反向依赖 gdt.agent）。"""
from __future__ import annotations

import re
from datetime import datetime

from . import companion, report
from .agent_text import (_budget_from_text, _days_from_text, _dining_ask_suffix, _pace_from_text,
                         _split_spot_names, _text_pref_boost)
from .agent_tools import tool_add_spot, tool_remove_spot
from .data_spots import CITY_CENTER, SPOTS, match_spot, match_spots_in_text, spots_by_location
from .geo import GeoPoint, clean_origin_address, haversine_km
from .planner import format_itinerary, plan_route


def _split_spot_names(spots: str) -> list[str]:
    return [x for x in re.split(r"[，,、;；/ \n]+", spots.strip()) if x]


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


def _origin_pick(text: str, *, geocode_city=None) -> tuple[str, bool]:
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
    gcity = geocode_city(t) if geocode_city else ""
    if gcity:
        return gcity, False
    return "", False


_ORIGIN_DEPART_RE = re.compile(
    r"(?:从|由|在|于)?\s*([\u4e00-\u9fa5A-Za-z0-9]{2,20}?)\s*(?:出发|开始|启程|动身)")


def _origin_point_for_text(text: str, city: str, *, resolve_origin_point=None) -> dict | None:
    """从用户原话里解析起点地标坐标；纯城市名/解析失败返回 None（回退市中心）。"""
    if not city:
        return None
    cleaned = clean_origin_address(text)
    if not cleaned or cleaned in (city, city + "市"):
        return None
    p = resolve_origin_point(text) if resolve_origin_point else None
    if p and p.get("city") == city:
        return p
    return None


def _origin_from_text(text: str, *, geocode_city=None, resolve_origin_point=None) -> tuple[str, dict | None]:
    """从一句话里同时取出发城市和起点坐标。

    先认“从广州出发/广州出发”等原有城市写法（纯城市不取坐标，走市中心）；
    再认“华南农业大学出发/天河客运站出发”这类地标/区县写法，能拿到坐标就带上。
    """
    t = (text or "").strip()
    org = _origin_city(t)
    if org:
        return org, _origin_point_for_text(t, org, resolve_origin_point=resolve_origin_point)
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
        p = resolve_origin_point(cand) if resolve_origin_point else None
        if p:
            city = p.get("city") or ""
    if city in CITY_CENTER:
        return city, _origin_point_for_text(cand, city, resolve_origin_point=resolve_origin_point)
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


# ---- 规则直通：改人群/改偏好、加减景点、城市+天数排程 ----
COMP_SKIP = re.compile(
r"攻略|适合吗|合适吗|开放时间|怎么玩|避坑|天气|下雨|气温|高铁|火车|住宿|酒店|导出|美食|小吃|"
r"图片|照片|入库|知识库|订票|买票|下单|门票|多少钱|票价|在哪")
COMP_MODIFY_SPOT = re.compile(r"加到|加进|加上|添加|增补|撤掉|去掉|删掉|移除|安排进去|顺便去")
DIRECT_ASK = re.compile(
r"规划|路线|行程|安排|排一?下|怎么走|"
r"\d+\s*[天日]游?|[一二两三四五六七八九十]{1,2}\s*[天日]游?")
DIRECT_STOP = re.compile(
r"订票|买票|下单|天气|高铁|车次|住宿|酒店|民宿|导出|攻略|推荐|有什么|哪个好|好玩吗"
r"|值不值|门票|开放时间|几点|怎么买|避坑|撤掉|去掉|加到")
DIRECT_NOISE = re.compile(
r"规划|路线|行程|安排|排一下|怎么走|帮我|帮忙|麻烦|一下|游玩|看看|"
r"预算\s*\d+|出发|开始|"
r"\d{4}-\d{2}-\d{2}|\d+\s*[天日]游?|[一二两三四五六七八九十]{1,2}\s*[天日]游?")
CITY_PLAN_STOP = re.compile(
r"订票|买票|下单|购票|预订|天气|下雨|气温|冷不冷|热不热|台风|高铁|火车|车次|动车|铁路|怎么去|"
r"住宿|酒店|住哪|过夜|民宿|导出|报告|行程书|攻略|小红书|避坑|笔记|怎么玩|推荐|有什么|哪个好|"
r"好玩吗|值不值|适合吗|合适吗|门票|开放时间|几点|怎么买|多少钱|票价|价格|报价|图片|照片|"
r"长什么样|实拍|入库|知识库|美食|小吃|餐厅|觅食|撤掉|去掉|删掉|移除|加到|加进|加上|添加|"
r"安排进去|顺便去|在哪")
DIRECT_MAX_SPOTS_PER_DAY = 3
DIRECT_DAY_RESERVE_MINUTES = 60
DIRECT_GAP_SUPPLEMENT_MINUTES = 120


def direct_companion(agent, text: str) -> str | None:
    """改人群 / 改偏好直通：规则与 LLM 模式都先过这里。

    - "其实有人带娃 / 改成情侣游 / 这次带爸妈 / 不跟朋友了，带小孩" → 显式改人群，覆盖旧画像；
    - "不想去主题乐园 / 多安排夜景 / 老人腿脚不好别爬台阶 / 预算再省点 / 不想去长隆欢乐世界" → 改偏好；
    - 有当前行程：立刻重排并回一句"已按XX出行重排：去掉…换成…"；
    - 还没有行程：把人群/偏好记进 ctx，等规划时生效；
    - 句子里要点名景点去规划/加减景点：交给 _direct_plan / _direct_edit（它们会带上刚记下的人群）。
    """
    t = text.strip()
    if agent._COMP_SKIP.search(t):
        return None
    keys, said = companion.detect_explicit(t)
    pref = companion.parse_pref_changes(t)
    new_budget = _budget_from_text(t)
    if not keys and not pref and new_budget <= 0:
        return None
    if keys:
        agent.ctx.companion_keys, agent.ctx.companion = keys, keys[0]
        agent.ctx.companion_explicit, agent.ctx.companion_said = True, said
    if pref:
        agent.ctx.companion_prefs = companion.merge_prefs(agent.ctx.companion_prefs, pref)
    named = match_spots_in_text(t)
    has_plan_word = bool(re.search(
        r"规划|路线|行程|一日游|两日游|\d+\s*天|[一二两三四五六七八九十]{1,2}\s*[天日]|出发|去玩", t))
    if named and (has_plan_word or agent._COMP_MODIFY_SPOT.search(t)):
        return None
    it = agent.ctx.itinerary
    if it and it.days:
        # 只改偏好没提人群时，沿用会话里已确认的显式人群（别让推断把用户明确说过的人群冲掉）
        keep = keys or (agent.ctx.companion_keys if agent.ctx.companion_explicit else None)
        new_it, line, _ = companion.revise(
            it, agent.ctx.companion_prefs, explicit_keys=keep,
            explicit_text=said or agent.ctx.companion_said, new_pref=pref,
            budget=new_budget)
        agent.ctx.itinerary = new_it
        agent.ctx.bundle = report.ReportBundle(itinerary=new_it)
        agent.ctx.companion = new_it.companion or agent.ctx.companion
        agent.ctx.rev += 1
        agent.history.append({"role": "user", "content": t})
        out = line + "\n\n" + format_itinerary(new_it)
        ask = _dining_ask_suffix(agent.ctx, new_it) if new_budget > 0 else ""
        if ask:
            out += "\n\n" + ask
        agent.history.append({"role": "assistant", "content": out})
        return out
    # 还没有行程：记下了，规划时生效
    if not (has_plan_word or re.search(r"游|玩|去", t)):
        labs = "+".join(companion.PROFILES_MAP[k].label for k in agent.ctx.companion_keys) \
            or agent.ctx.companion or "当前偏好"
        extra = ("；偏好：" + "、".join(agent.ctx.companion_prefs.get("labels") or [])) \
            if agent.ctx.companion_prefs.get("labels") else ""
        if new_budget > 0:
            extra += f"；预算 ¥{new_budget:g}/人"
        return f"已记下：之后排行程按{labs}出行来安排{extra}。告诉我景点和天数就能排。"
    return None


def direct_edit(agent, text: str) -> str | None:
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
    if not agent.ctx.itinerary or not agent.ctx.itinerary.days:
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
        return tool_remove_spot(agent.ctx, name, day)
    return tool_add_spot(agent.ctx, name, day)


def direct_city_plan(agent, text: str, *, plan_guard, origin_from_text) -> str | None:
    """句子里只有“城市 + 天数”（可带同行/节奏/预算）、没点名具体景点时直接排行程。

    这类问句不需要模型去猜工具：按目的地城市筛景点，带上同行画像与偏好，走
    recommend / plan_route 的确定性流程一次出稿。只从目的地城市取点，绝不跨市凑数。
    """
    t = text.strip()
    if not t or agent._DIRECT_STOP.search(t) or agent._CITY_PLAN_STOP.search(t):
        return None
    if match_spots_in_text(t):
        return None
    days = _days_from_text(t)
    if not days or days < 1:
        return None
    city_names = sorted({c for c in CITY_CENTER if c in t}, key=lambda c: t.find(c))
    if not city_names:
        return None
    origin, origin_point = origin_from_text(t)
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
    picked = _pick_city_spots(ordered, t, days=days, daily_max=daily_max,
                              max_spots=max_spots, minutes_budget=minutes_budget,
                              eff_pace=eff_pace)
    if not picked:
        picked = ordered[:1]
    if not picked:
        return None
    d8 = re.search(r"(\d{4}-\d{2}-\d{2})", t)
    start_date = d8.group(1) if d8 else ""

    picked = _supplement_city_picks(
        picked, ordered, days=days, daily_max=daily_max, eff_pace=eff_pace,
        origin=origin, origin_point=origin_point, dest=dest, start_date=start_date,
        info=info, pref=pref)
    agent.history.append({"role": "user", "content": t})
    out = plan_guard(agent.ctx, "、".join(s.name for s in picked), days,
                      start_date, pace, _budget_from_text(t),
                      origin=origin, text=t)
    agent.history.append({"role": "assistant", "content": out})
    return out


def _supplement_city_picks(picked, ordered, *, days, daily_max, eff_pace, origin, origin_point,
                           dest, start_date, info, pref):
    """选完点后按真实空档补 1 个顺路点（从容节奏留白不补）。"""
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
    return picked


def _pick_city_spots(ordered, t, *, days, daily_max, max_spots, minutes_budget, eff_pace):
    """按节奏与日预算从候选里依次取点；从容节奏跳过未明说的纯夜游。"""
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
    return picked
