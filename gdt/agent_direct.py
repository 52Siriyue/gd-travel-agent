"""起点解析与规划直通辅助（不反向依赖 gdt.agent）。"""
from __future__ import annotations

import re

from .data_spots import CITY_CENTER, SPOTS, match_spot, match_spots_in_text
from .geo import clean_origin_address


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
