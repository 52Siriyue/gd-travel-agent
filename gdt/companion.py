"""出行人群画像：显式说法优先、隐式从景点/玩法推断，支持复合画像和偏好微调。

数据层只在这里维护一份：各人群的偏好标签、要避开的标签/关键词、选点与节奏、
提示和清单都在下面的映射表里，planner / agent / report 只查表，不散落 if。

两种来源：
- 显式（explicit）：用户自己说了"带娃 / 情侣 / 带爸妈 / 同学游 / 一个人"，
  置信度 1.0，优先级最高，后续推断不能覆盖它；
- 隐式（inferred）：用户没说，就从点名的景点、加的景点、想玩的玩法里打分推断，
  允许复合画像（如亲子+带老人），带置信度和依据景点，不反问用户。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data_spots import SPOTS, Spot, match_spots_in_text
from .geo import haversine_km


@dataclass(frozen=True)
class CompanionProfile:
    key: str
    label: str                      # 显示名，拼成“已按{label}出行调整”
    emoji: str
    words: tuple[str, ...]          # 显式说法（用户明确提到的词）
    prefer_tags: tuple[str, ...]    # 适配时想多排的标签
    avoid_tags: tuple[str, ...]     # 适配时要避开的标签
    prefer_kw: tuple[str, ...]      # 适配时想多排的关键词（景点名/说明）
    avoid_kw: tuple[str, ...]       # 适配时要避开的关键词
    spot_tags: tuple[tuple[str, float], ...]   # 推断：景点标签 → 权重
    spot_kw: tuple[tuple[str, float], ...]     # 推断：景点名/说明关键词 → 权重
    activity_kw: tuple[tuple[str, float], ...]  # 推断：玩法词 → 权重
    default_pace: str = ""          # 没指定节奏时使用（亲子/带老人放慢）
    adjust: str = ""                # 一句话说明这趟按该人群怎么调了
    tips: tuple[str, ...] = ()
    packing: tuple[str, ...] = ()


# 顺序即显式匹配优先级：带老人 > 亲子 > 情侣 > 同学朋友 > 独自
PROFILES: tuple[CompanionProfile, ...] = (
    CompanionProfile(
        key="elders", label="带老人", emoji="👴",
        words=("带爸妈", "陪爸妈", "带我妈", "带我爸", "带我爸妈", "带父母", "陪父母",
               "带老人", "陪老人", "带长辈", "带爷爷奶奶", "带外公", "带外婆", "老两口",
               "带岳父", "带岳母", "带公婆", "长辈同行", "银发", "爸妈", "父母",
               "爷爷奶奶", "外公", "外婆", "岳父", "岳母", "公婆", "老人"),
        prefer_tags=("园林", "游船", "古镇", "古城", "寺庙", "公园", "湖泊", "人文", "古建", "温泉", "漫步"),
        avoid_tags=("刺激", "漂流", "徒步", "登高", "登山"),
        prefer_kw=("电瓶车", "游船", "平缓"),
        avoid_kw=("爬山", "徒步", "漂流", "过山车", "蹦极", "夜爬", "攀岩", "溯溪", "台阶", "长爬升"),
        spot_tags=(("古镇", 1.5), ("园林", 1.5), ("游船", 1.5), ("寺庙", 1.0), ("古城", 1.0),
                   ("古建", 1.0), ("温泉", 1.0), ("湖泊", 0.8), ("公园", 0.6)),
        spot_kw=(("索道", 2.0), ("代步", 2.0), ("平缓", 2.0), ("名园", 2.0), ("古镇", 1.0),
                 ("古村", 1.0), ("名镇", 1.5)),
        activity_kw=(("喝茶", 2.0), ("早茶", 1.0), ("古镇", 1.0), ("园林", 1.0),
                     ("泡温泉", 1.5), ("慢游", 2.0), ("平缓", 2.0), ("索道", 2.0), ("短徒步", 1.5)),
        default_pace="relaxed",
        adjust="放慢节奏，多排园林/古镇/游船这类平缓路线，避开长台阶和长爬升",
        tips=("行程已放慢节奏，少排爬坡和长台阶，多选园林/游船/古镇这类平缓路线",
              "午后留出休息时间，随身带常用药，景区优先坐索道/电瓶车代步"),
        packing=("老人常用药", "折叠小凳", "遮阳帽", "轻便防滑鞋"),
    ),
    CompanionProfile(
        key="family", label="亲子", emoji="🧒",
        words=("带娃", "带小孩", "带孩子", "带宝宝", "亲子游", "亲子", "宝宝", "孩子",
               "小朋友", "儿童", "儿子", "女儿", "全家", "一家人", "家庭",
               "带孙子", "带外孙", "带侄子", "带侄女"),
        prefer_tags=("动物园", "海洋公园", "亲子", "主题公园", "园林", "海滩", "湿地",
                     "游船", "博物馆", "植物园", "公园"),
        avoid_tags=("刺激", "漂流", "徒步", "登高"),
        prefer_kw=("亲子", "海洋馆", "动物", "园林", "沙滩"),
        avoid_kw=("过山车", "蹦极", "夜爬", "徒步", "漂流", "溯溪", "攀岩"),
        spot_tags=(("动物园", 3.0), ("海洋公园", 3.0), ("亲子", 3.0), ("主题公园", 1.0),
                   ("湿地", 0.8), ("植物园", 1.0), ("园林", 0.8), ("海滩", 0.8), ("博物馆", 0.6)),
        spot_kw=(("野生动物", 2.5), ("海洋王国", 3.0), ("海洋馆", 3.0), ("亲子农场", 3.0),
                 ("农场", 1.0), ("儿童", 2.0), ("科技馆", 2.0)),
        activity_kw=(("动物园", 2.0), ("海洋馆", 2.0), ("亲子", 2.0), ("农场", 2.0),
                     ("带娃", 3.0), ("带孩子", 3.0)),
        default_pace="relaxed",
        adjust="多排动物园/海洋馆/园林等亲子友好点位，避开高强度登山、夜爬和刺激项目，节奏放慢",
        tips=("节奏已放慢，避开高强度登山、夜爬和刺激项目，午后留出午休空档",
              "带推车、防晒、换洗衣物和防蚊用品，园区内按孩子作息分段玩"),
        packing=("儿童水杯", "防晒霜", "防蚊液", "换洗衣物", "湿巾"),
    ),
    CompanionProfile(
        key="couple", label="情侣", emoji="💑",
        words=("情侣游", "情侣", "男朋友", "女朋友", "男友", "女友", "老婆", "老公",
               "对象", "恋人", "蜜月", "夫妻", "二人世界", "约会", "我俩", "我们俩"),
        prefer_tags=("夜景", "夜游", "海滨", "海滩", "滨海", "漫步", "拍照", "观景",
                     "灯光秀", "游船", "摩天轮", "温泉", "日落", "欧式建筑", "文创"),
        avoid_tags=("刺激",),
        prefer_kw=("夜景", "摩天轮", "灯光秀", "日落", "海滨", "观景台", "温泉", "浪漫", "情侣"),
        avoid_kw=("过山车", "蹦极", "夜爬"),
        spot_tags=(("夜景", 3.0), ("夜游", 2.0), ("摩天轮", 3.0), ("灯光秀", 2.5),
                   ("海滨", 1.5), ("海滩", 1.2), ("滨海", 1.5), ("漫步", 2.0), ("拍照", 1.0),
                   ("观景", 1.5), ("游船", 1.0), ("温泉", 1.5), ("日落", 2.0),
                   ("欧式建筑", 1.0), ("文创", 1.0)),
        spot_kw=(("情侣路", 3.0), ("夜景", 2.0), ("摩天轮", 2.5), ("灯光秀", 2.0),
                 ("日落", 2.0), ("海滨", 1.0), ("观景台", 1.5), ("温泉", 1.0),
                 ("浪漫", 2.0), ("烟花", 1.5)),
        activity_kw=(("夜景", 2.0), ("看夜景", 2.5), ("海滨漫步", 2.5), ("漫步", 1.0),
                     ("温泉", 1.5), ("日落", 2.0), ("约会", 2.0), ("游船", 1.0), ("摩天轮", 2.5)),
        adjust="夜景/海滨漫步/观景排在傍晚到夜间，白天留出拍照漫步的慢节奏，优先选景观位",
        tips=("夜景、海滨漫步排在傍晚到夜间时段，白天留出拍照/漫步的慢节奏",
              "傍晚可订景观位；热门观景位提前预约",
              "住宿选夜景或海滨一带"),
        packing=("防晒霜", "相机/手机广角", "薄外套(夜风)"),
    ),
    CompanionProfile(
        key="friends", label="同学朋友", emoji="🧑‍🤝‍🧑",
        words=("同学游", "同学", "朋友游", "朋友", "闺蜜", "室友", "舍友", "死党", "兄弟",
               "姐妹", "哥们", "基友", "毕业旅行", "毕业游", "搭子", "聚会", "团建", "一帮人"),
        prefer_tags=("主题公园", "游乐园", "刺激", "滑雪", "漂流", "夜游", "夜景",
                     "美食", "海滩", "骑行", "徒步", "摩天轮", "步行街"),
        avoid_tags=(),
        prefer_kw=("欢乐世界", "欢乐谷", "过山车", "漂流", "夜市", "蹦极", "刺激", "欢乐海岸"),
        avoid_kw=(),
        spot_tags=(("游乐园", 3.0), ("刺激", 3.0), ("主题公园", 1.5), ("滑雪", 3.0),
                   ("漂流", 3.0), ("夜游", 1.0), ("夜市", 2.0), ("美食", 0.8), ("海滩", 0.8),
                   ("徒步", 0.8), ("骑行", 0.8), ("摩天轮", 0.8), ("步行街", 1.0)),
        spot_kw=(("欢乐世界", 3.0), ("欢乐谷", 3.0), ("过山车", 3.0), ("漂流", 2.5),
                 ("滑雪", 2.0), ("夜市", 2.0), ("蹦极", 2.5), ("欢乐海岸", 1.0)),
        activity_kw=(("漂流", 3.0), ("过山车", 3.0), ("刺激", 2.5), ("滑雪", 2.5),
                     ("夜爬", 2.0), ("夜市", 2.0), ("徒步", 1.0), ("骑行", 1.0),
                     ("烧烤", 1.5), ("蹦极", 3.0)),
        adjust="多排主题乐园/刺激项目和夜市街区，刺激性项目放体力好的时段，晚上留夜景/宵夜，性价比优先",
        tips=("多排主题乐园/刺激项目和夜市街区，性价比优先（学生证常有优惠）",
              "刺激性项目放体力最好的时段，先看身高/健康限制，节假日尽早入园或买早鸟票"),
        packing=("学生证", "运动鞋", "换洗衣物(玩水)", "充电宝"),
    ),
    CompanionProfile(
        key="solo", label="独自", emoji="🎒",
        words=("一个人", "独自", "自己一个人", "单人", "独行", "一人游", "solo", "自己玩", "单独"),
        prefer_tags=("人文", "博物馆", "漫步", "老城", "文创", "公园", "步行街", "拍照", "古城"),
        avoid_tags=(),
        prefer_kw=("博物馆", "老城", "文创"),
        avoid_kw=(),
        spot_tags=(("博物馆", 1.5), ("人文", 0.8), ("老城", 1.0), ("文创", 1.0), ("步行街", 0.8)),
        spot_kw=(("老街", 1.0), ("文创", 1.0)),
        activity_kw=(("一个人", 2.0), ("独自", 2.0), ("慢游", 1.0)),
        adjust="多排博物馆/老城漫步/文创街区，节奏自由",
        tips=("节奏自由，多排博物馆/老城漫步/文创街区",
              "夜景时段注意回路安全，别把贵重物品落在馆内",
              "住宿选地铁沿线或青旅"),
        packing=("充电宝", "耳机", "证件复印件"),
    ),
)

PROFILES_MAP: dict[str, CompanionProfile] = {p.key: p for p in PROFILES}

# LLM 可能传英文 key 或中文说法
COMPANION_ALIAS = {
    "elders": "elders", "elder": "elders", "old": "elders", "带老人": "elders", "老人": "elders", "带爸妈": "elders",
    "family": "family", "kids": "family", "亲子": "family", "带娃": "family", "亲子游": "family",
    "couple": "couple", "情侣": "couple", "情侣游": "couple", "夫妻": "couple",
    "friends": "friends", "friend": "friends", "同学": "friends", "朋友": "friends", "同学游": "friends",
    "solo": "solo", "独自": "solo", "一个人": "solo",
}


def normalize_keys(value: str | list[str] | None) -> list[str]:
    """把 LLM/规则传进来的 companion 规整为 profile key 列表（保序去重）。"""
    if not value:
        return []
    items = value if isinstance(value, (list, tuple)) else re.split(r"[,，、+/ 　]+", str(value))
    out: list[str] = []
    for x in items:
        s = str(x).strip()
        k = COMPANION_ALIAS.get(s.lower()) or COMPANION_ALIAS.get(s)
        if k:
            if k not in out:
                out.append(k)
            continue
        # "同学出游""亲子家庭"这类带后缀的说法，走显式识别兜底
        for k2 in detect_explicit(s)[0]:
            if k2 not in out:
                out.append(k2)
    return out


# ------------------------------------------------------------------ 显式识别
# "不跟朋友了，带小孩"：先抹掉被否定的旧同行人，免得同时命中朋友
_NEGATED_COMPANY = re.compile(
    r"(?:不跟|不和|不再和|不是和|没和|不带着?|别再叫上|不带).{0,3}"
    r"(?:朋友|同学|闺蜜|室友|舍友|兄弟|姐妹|情侣|老婆|老公|对象|女友|男友)")


def detect_explicit(text: str) -> tuple[list[str], str]:
    """从用户原话里认明确说的人群，返回 (keys 按优先级, 命中的说法)。

    "女朋友"只算情侣不算朋友（命中的词会被抹掉再往下匹配）；
    "带孩子和爸妈"→ [family, elders]；"不跟朋友了，带小孩"→ [family]。
    """
    t = text or ""
    t = _NEGATED_COMPANY.sub("□", t)
    # 景点名先抹掉："情侣路""长隆野生动物世界"是景点，不是用户在说同行人群
    for s in match_spots_in_text(t):
        for nm in [s.name, *s.aliases]:
            if nm and len(nm) >= 2 and nm in t:
                t = t.replace(nm, "□" * len(nm))
    keys: list[str] = []
    hits: list[str] = []
    for p in PROFILES:
        matched = [w for w in p.words if w and w in t]
        # 长词优先："带孩子" 命中后不再把里面的 "孩子" 单独算一条
        matched = [w for w in matched if not any(w != o and w in o for o in matched)]
        if not matched:
            continue
        keys.append(p.key)
        hits.extend(matched)
        for w in matched:
            t = t.replace(w, "□" * len(w))
    return keys, "、".join(dict.fromkeys(hits))


# ------------------------------------------------------------------ 偏好微调
# (触发词正则, 想多排的标签, 想多排的关键词, 想避开的标签, 想避开的关键词, 显示名)
def _p(tags=(), kw=(), avoid_tags=(), avoid_kw=(), label=""):
    return (tuple(tags), tuple(kw), tuple(avoid_tags), tuple(avoid_kw), label)


_PREF_VOCAB = [
    (re.compile(r"主题乐园|主题公园|游乐园|过山车"), _p(("主题公园", "游乐园"), ("欢乐世界", "欢乐谷", "过山车"),
                                                ("主题公园", "游乐园"), ("欢乐世界", "欢乐谷", "过山车"), "主题乐园")),
    (re.compile(r"夜景|夜游|灯光秀|摩天轮"), _p(("夜景", "夜游", "灯光秀", "摩天轮"), ("夜景", "灯光秀", "摩天轮"), label="夜景")),
    (re.compile(r"海滨|海边|海滩|沙滩"), _p(("海滨", "海滩", "滨海"), ("海滨", "沙滩", "情侣路"), label="海滨")),
    (re.compile(r"漫步|散步|逛街"), _p(("漫步",), ("漫步", "老街"), label="漫步")),
    (re.compile(r"爬山|登山|徒步|爬台阶|台阶|爬坡|爬升|索道"), _p(("登山", "登高", "徒步"), ("登山", "爬山", "上山", "徒步", "台阶"),
                                                       label="爬山/爬台阶")),
    (re.compile(r"漂流"), _p(("漂流",), ("漂流",), ("漂流",), ("漂流",), "漂流")),
    (re.compile(r"温泉"), _p(("温泉",), ("温泉",), label="温泉")),
    (re.compile(r"博物馆|展馆"), _p(("博物馆",), ("博物馆",), label="博物馆")),
    (re.compile(r"古镇|古城|古村"), _p(("古镇", "古城"), ("古镇", "古城", "古村"), label="古镇")),
    (re.compile(r"园林|公园|花园"), _p(("园林", "公园"), ("园林", "公园"), label="园林")),
    (re.compile(r"拍照|打卡|出片"), _p(("拍照",), ("拍照", "打卡"), label="拍照")),
    (re.compile(r"刺激|蹦极|过山车"), _p(("刺激",), ("过山车", "蹦极"), ("刺激",), ("过山车", "蹦极"), "刺激项目")),
    (re.compile(r"动物园|海洋馆|海洋王国"), _p(("动物园", "海洋公园"), ("动物园", "海洋王国", "海洋馆"), label="动物园/海洋馆")),
    (re.compile(r"美食|小吃|好吃"), _p(("美食",), ("美食", "小吃", "夜市"), label="美食")),
    (re.compile(r"游船|坐船|游湖"), _p(("游船",), ("游船",), label="游船")),
    (re.compile(r"海滩|沙滩"), _p(("海滩",), ("沙滩",), label="海滩")),
]

_AVOID_CUE = re.compile(r"(?:不想去|不要去|别去|不去|不想要|别安排|不要安排|不要排|别排|避开|不想再?|不要再?|去掉|删掉|不爬|别爬)([^，。,.!?！？；;]{0,12})")
# "不想去/不要去" 里的 "想去" 不算想多安排：用负向后顾挡住
# 只认"多安排/多排/喜欢/增加"这类改口信号；"想玩漂流爬山"是规划意图，不算偏好微调
_PREFER_CUE = re.compile(r"(?:多安排|多排|多点|多去|多玩|喜欢|最好有|安排点|增加一点|增加)([^，。,.!?！？；;]{0,12})")
_LEG_RE = re.compile(r"腿脚不好|走不动|膝盖不好|膝盖受不了|体力不好|腿不好|爬不动")
_PREFER_FALLBACK = re.compile(r"老人腿脚不好别爬台阶")   # 兜底整句（含“别爬台阶”不放 cue 列表）

_SAVE_RE = re.compile(r"预算(?:再)?省|预算别太高|预算不高|预算不要太?高|省点钱|省点|省钱|穷游|学生党|便宜点|性价比|预算紧|经费有限|少花点|别太贵|不要太贵")
_BUDGET_TIP = "已开启省预算：优先免费/低价景点和地铁沿线经济型住宿，学生证/早鸟票常有优惠"
_BUDGET_TIP_DAY = "已开启省预算：优先免费/低价景点和公共交通，学生证/早鸟票常有优惠"


def parse_pref_changes(text: str) -> dict:
    """从一句话里抠出人群内的偏好微调：不想去X / 多安排X / 腿脚不好别爬台阶 / 预算省点。

    返回 {} 或 {"avoid_tags": [...], "avoid_kw": [...], "prefer_tags": [...], "prefer_kw": [...],
               "save_money": bool, "labels": [...]}（都是并集语义，同义写法去重）。
    """
    out: dict = {}
    labels: list[str] = []

    def add(key: str, items) -> None:
        cur = out.setdefault(key, [])
        for it in items:
            if it and it not in cur:
                cur.append(it)

    for m in _AVOID_CUE.finditer(text or ""):
        seg = m.group(1)
        hit_vocab = False
        for pat, (pt, pk, at, ak, label) in _PREF_VOCAB:
            if pat.search(seg):
                hit_vocab = True
                add("avoid_tags", at)
                add("avoid_kw", ak)
                if label and f"避开{label}" not in labels:
                    labels.append(f"避开{label}")
        if not hit_vocab:
            # "不想去长隆欢乐世界"：直接点名某个景点的，按景点名避开（换点时会换掉它）
            for s in match_spots_in_text(seg):
                add("avoid_kw", (s.name,))
                if f"避开{s.name}" not in labels:
                    labels.append(f"避开{s.name}")
    for m in _PREFER_CUE.finditer(text or ""):
        seg = m.group(1)
        for pat, (pt, pk, at, ak, label) in _PREF_VOCAB:
            if pat.search(seg):
                add("prefer_tags", pt)
                add("prefer_kw", pk)
                if label and f"多安排{label}" not in labels:
                    labels.append(f"多安排{label}")
    if _LEG_RE.search(text or ""):
        add("avoid_tags", ("登山", "登高", "徒步"))
        add("avoid_kw", ("登山", "爬山", "台阶", "徒步", "爬升"))
        if "少爬坡少爬台阶" not in labels:
            labels.append("少爬坡少爬台阶")
    if _SAVE_RE.search(text or ""):
        out["save_money"] = True
        if "省预算" not in labels:
            labels.append("省预算")
    # 只留非空字段
    out = {k: v for k, v in out.items() if v}
    if labels:
        out["labels"] = labels
    return out


def prefs_from_keywords(prefer: str = "", avoid: str = "", save_money: bool = False) -> dict:
    """LLM 工具参数版偏好微调：prefer/avoid 用顿号或逗号分隔的玩法词，如 prefer="夜景、温泉"。"""
    out: dict = {}
    labels: list[str] = []
    for raw, is_avoid in ((avoid or "", True), (prefer or "", False)):
        segs = [x for x in re.split(r"[，,、/;；\s]+", raw) if x]
        for seg in segs:
            matched = False
            for pat, (pt, pk, at, ak, label) in _PREF_VOCAB:
                if pat.search(seg):
                    matched = True
                    if is_avoid:
                        out.setdefault("avoid_tags", []).extend(at)
                        out.setdefault("avoid_kw", []).extend(ak)
                        lab = f"避开{label}"
                    else:
                        out.setdefault("prefer_tags", []).extend(pt)
                        out.setdefault("prefer_kw", []).extend(pk)
                        lab = f"多安排{label}"
                    if lab not in labels:
                        labels.append(lab)
            if not matched and not is_avoid:
                # 没命中词表的写法当成关键词直接加
                out.setdefault("prefer_kw", []).append(seg)
                lab = f"多安排{seg}"
                if lab not in labels:
                    labels.append(lab)
    out = {k: _union(v) for k, v in out.items() if v and k != "labels"}
    if save_money:
        out["save_money"] = True
        if "省预算" not in labels:
            labels.append("省预算")
    if labels:
        out["labels"] = labels
    return out


def merge_prefs(base: dict | None, new: dict | None) -> dict:
    """把新的微调并入已有偏好（并集，不丢用户之前明确说过的约束）。"""
    out: dict = {}
    for key in ("avoid_tags", "avoid_kw", "prefer_tags", "prefer_kw"):
        cur: list[str] = []
        for src in (base or {}, new or {}):
            for it in src.get(key) or []:
                if it not in cur:
                    cur.append(it)
        if cur:
            out[key] = cur
    out["save_money"] = bool((base or {}).get("save_money") or (new or {}).get("save_money"))
    labs: list[str] = []
    for src in (base or {}, new or {}):
        for it in src.get("labels") or []:
            if it not in labs:
                labs.append(it)
    if labs:
        out["labels"] = labs
    return out


# ------------------------------------------------------------------ 隐式推断
_MIN_SCORE = 2.0


def infer(spots: list[Spot], extra_text: str = "") -> dict:
    """从景点 + 玩法文本推断人群画像，给复合成员、置信度和依据景点。"""
    scores: dict[str, float] = {}
    evid: dict[str, list[str]] = {}
    text = extra_text or ""
    for p in PROFILES:
        sc = 0.0
        ev: list[str] = []
        for s in spots:
            tags = set(s.tags)
            for tag, w in p.spot_tags:
                if tag in tags and f"{s.name}·{tag}" not in ev:
                    sc += w
                    ev.append(f"{s.name}·{tag}")
            for kw, w in p.spot_kw:
                if (kw in s.name or kw in s.note) and not any(kw in e for e in ev):
                    sc += w
                    ev.append(f"{s.name}·{kw}")
        for kw, w in p.activity_kw:
            if kw and kw in text:
                sc += w
                ev.append(f"想玩「{kw}」")
        if sc > 0:
            scores[p.key] = round(sc, 2)
            evid[p.key] = ev
    if not scores:
        return {"mode": "inferred", "primary": "", "members": [], "confidence": 0.0}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top_key, top_sc = ranked[0]
    members: list[dict] = []
    for k, sc in ranked:
        if sc < _MIN_SCORE:
            continue
        if k != top_key and sc < max(_MIN_SCORE, top_sc * 0.40):
            continue
        p = PROFILES_MAP[k]
        members.append({"key": k, "label": p.label, "emoji": p.emoji, "score": sc,
                        "confidence": round(min(1.0, sc / 7.0), 2), "evidence": evid[k][:4]})
    if not members:
        return {"mode": "inferred", "primary": "", "members": [], "confidence": 0.0}
    return {"mode": "inferred", "primary": members[0]["key"], "members": members,
            "confidence": members[0]["confidence"]}


def explicit_info(keys: list[str], said: str = "") -> dict:
    """用户明确说的人群：成员按优先级排，置信度 1.0，依据是原话。"""
    ks = [k for k in keys if k in PROFILES_MAP]
    members = [{"key": k, "label": PROFILES_MAP[k].label, "emoji": PROFILES_MAP[k].emoji,
                "score": 99.0, "confidence": 1.0, "evidence": [f"你明确说了：{said or PROFILES_MAP[k].label}"]}
               for k in ks]
    return {"mode": "explicit", "primary": ks[0] if ks else "", "members": members,
            "confidence": 1.0 if ks else 0.0, "said": said}


# ------------------------------------------------------------------ 生效画像
def _union(seq) -> list[str]:
    out: list[str] = []
    for x in seq:
        if x and x not in out:
            out.append(x)
    return out


def effective(info: dict | None, prefs: dict | None = None) -> dict:
    """把画像成员 + 用户微调合成一份生效规则（planner/报告/换点都读这一个）。"""
    info = info or {}
    prefs = prefs or {}
    keys = [m["key"] for m in info.get("members") or [] if m.get("key") in PROFILES_MAP]
    eff = {"keys": keys, "labels": [], "emoji": "", "prefer_tags": [], "prefer_kw": [],
           "avoid_tags": [], "avoid_kw": [], "default_pace": "", "tips": [], "packing": [],
           "adjust": [], "save_money": bool(prefs.get("save_money")),
           "pref_labels": list(prefs.get("labels") or []), "mode": info.get("mode", "")}
    for k in keys:
        p = PROFILES_MAP[k]
        eff["labels"].append(p.label)
        eff["emoji"] = eff["emoji"] or p.emoji
        eff["prefer_tags"] = _union(eff["prefer_tags"] + list(p.prefer_tags))
        eff["prefer_kw"] = _union(eff["prefer_kw"] + list(p.prefer_kw))
        eff["avoid_tags"] = _union(eff["avoid_tags"] + list(p.avoid_tags))
        eff["avoid_kw"] = _union(eff["avoid_kw"] + list(p.avoid_kw))
        eff["tips"] = _union(eff["tips"] + list(p.tips))
        eff["packing"] = _union(eff["packing"] + list(p.packing))
        if p.adjust and p.adjust not in eff["adjust"]:
            eff["adjust"].append(p.adjust)
        if p.default_pace == "relaxed":
            eff["default_pace"] = "relaxed"
    eff["avoid_tags"] = _union(eff["avoid_tags"] + list(prefs.get("avoid_tags") or []))
    eff["avoid_kw"] = _union(eff["avoid_kw"] + list(prefs.get("avoid_kw") or []))
    eff["prefer_tags"] = _union(eff["prefer_tags"] + list(prefs.get("prefer_tags") or []))
    eff["prefer_kw"] = _union(eff["prefer_kw"] + list(prefs.get("prefer_kw") or []))
    return eff


def conflict(spot: Spot, eff: dict) -> bool:
    """景点是否踩了该人群/偏好的雷（要避开的标签或关键词）。"""
    if any(t in eff.get("avoid_tags", ()) for t in spot.tags):
        return True
    hay = f"{spot.name} {spot.note} {' '.join(spot.tags)}"
    return any(k and k in hay for k in eff.get("avoid_kw", ()))


def pref_score(spot: Spot, eff: dict, save_money: bool = False) -> float:
    """景点和生效偏好的契合分：多排的标签/关键词命中加分，省预算时高价扣分。"""
    tags = set(spot.tags)
    hay = f"{spot.name} {spot.note}"
    sc = 3.0 * sum(1 for t in eff.get("prefer_tags", ()) if t in tags)
    sc += 2.0 * sum(1 for k in eff.get("prefer_kw", ()) if k and k in hay)
    if save_money:
        sc -= spot.ticket / 80.0
        if spot.ticket == 0:
            sc += 1.0
    return sc


def gap_prefs(it) -> dict | None:
    """给 planner 的空档补位用：把行程上的人群/偏好折算成过滤与加分参数。"""
    info = getattr(it, "companion_info", None) or {}
    prefs = getattr(it, "companion_prefs", None) or {}
    if not info.get("members") and not prefs:
        return None
    eff = effective(info, prefs)
    return {"prefer_tags": eff["prefer_tags"], "prefer_kw": eff["prefer_kw"],
            "avoid_tags": eff["avoid_tags"], "avoid_kw": eff["avoid_kw"],
            "save_money": eff["save_money"]}


def score_spot(spot: Spot, prefs: dict | None) -> float:
    """通用加分：供 recommend / plan_options / 空档补位复用。"""
    if not prefs:
        return 0.0
    if any(t in prefs.get("avoid_tags", ()) for t in spot.tags):
        return -100.0
    hay = f"{spot.name} {spot.note}"
    if any(k and k in hay for k in prefs.get("avoid_kw", ())):
        return -100.0
    tags = set(spot.tags)
    sc = 3.0 * sum(1 for t in prefs.get("prefer_tags", ()) if t in tags)
    sc += 2.0 * sum(1 for k in prefs.get("prefer_kw", ()) if k and k in hay)
    if prefs.get("save_money"):
        sc -= spot.ticket / 80.0
        if spot.ticket == 0:
            sc += 1.0
    return sc


# ------------------------------------------------------------------ 落到行程
def _compose_note(info: dict, eff: dict, changes: list[str], pace_note: str, pace: str) -> str:
    labels = "+".join(eff["labels"])
    if info.get("mode") == "explicit":
        said = info.get("said") or "、".join(eff["labels"])
        head = f"👥 已按{labels}出行调整（你明确说的：{said}）"
    else:
        items: list[str] = []
        for m in info.get("members") or []:
            for e in (m.get("evidence") or [])[:2]:
                if e not in items:
                    items.append(e)
        conf = info.get("confidence", 0.0)
        head = (f"👥 已按{labels}出行调整（根据你选的 {'、'.join(items[:4])} 推断，"
                f"置信度 {conf:.2f}）")
    parts: list[str] = list(changes)
    if pace_note:
        parts.append(pace_note)
    pref_labels = eff.get("pref_labels") or []
    parts.extend(pref_labels)
    # 没换点也没补偏好时补一句「按这个人群怎么调了」，别只说一句节奏变了
    if not changes and not pref_labels:
        parts.append("；".join(eff["adjust"]))
    return head + "：" + "；".join(parts)


def _strip_comp_tips(it) -> None:
    if it.warnings:
        it.warnings[:] = [w for w in it.warnings if not w.startswith("💡 ")]


def _tips_for_days(tips, days: int) -> list[str]:
    """一日游不输出任何“住宿”提示（当天来回不用订房）；多日保留全部。"""
    out = list(tips or [])
    if int(days or 0) <= 1:
        out = [t for t in out if "住宿" not in t]
    return out


def _candidates_for(spot: Spot, eff: dict, used: set[str], save_money: bool, replace: bool = True) -> list[tuple[float, Spot]]:
    out: list[tuple[float, Spot]] = []
    has_prefer = bool(eff.get("prefer_tags") or eff.get("prefer_kw"))
    for c in SPOTS:
        if c.city != spot.city or c.id in used or c.id == spot.id:
            continue
        if conflict(c, eff):
            continue
        hits = pref_score(c, eff, False)
        if has_prefer and hits <= 0:
            continue
        sc = pref_score(c, eff, save_money)
        if replace:
            sc -= abs(c.duration_h - spot.duration_h) * 0.15
            # 同分时优先离原景点更近的（同区换点，别把白云山换成 60 公里外的郊野公园）
            sc -= haversine_km(spot.lat, spot.lng, c.lat, c.lng) / 80.0
        out.append((sc, c))
    out.sort(key=lambda x: -x[0])
    return out


def _swap_groups(groups, eff: dict, prefs: dict, changes: list[str],
                 prefer_only: bool = False, first_result: bool = False) -> list[list[Spot]]:
    """把冲突景点换成同城更契合人群的候选；省预算时把玩法相近的高价点换成免费点。

    first_result=True：首次给用户展示行程时内部换点只记结果（“已选XX”），不写
    “去掉X，换成Y”的过程说明——用户还没见过旧点，谈不上“调整已给行程”。
    """
    save_money = bool((prefs or {}).get("save_money"))
    used = {s.id for g in groups for s in g}
    for g in groups:
        for i, s in enumerate(g):
            bad = conflict(s, eff)
            pricey = save_money and s.ticket >= 150
            if not (bad or pricey):
                continue
            if pricey and not bad:
                # 省预算：只换「免费候选同样契合」的高价点，别把核心景点换掉
                cands = [c for c in SPOTS if c.city == s.city and c.id not in used
                         and c.id != s.id and c.ticket == 0 and not conflict(c, eff)]
                base = pref_score(s, eff, False)
                # 免费候选只要「八成契合」就换：省预算优先，但别把核心景点换成完全不搭的
                cands = [(pref_score(c, eff, False) - c.ticket / 80.0
                          - haversine_km(s.lat, s.lng, c.lat, c.lng) / 80.0, c) for c in cands
                         if base > 0 and pref_score(c, eff, False) >= base * 0.8]
                cands.sort(key=lambda x: -x[0])
                if not cands:
                    continue
                c = cands[0][1]
                used.discard(s.id); used.add(c.id); g[i] = c
                if first_result:
                    changes.append(f"优先免费/契合景点，已选{c.name}")
                else:
                    changes.append(f"去掉{s.name}（¥{s.ticket:g}），换成{c.name}（免费）")
                continue
            cands = _candidates_for(s, eff, used, save_money)
            if cands:
                c = cands[0][1]
                used.discard(s.id); used.add(c.id); g[i] = c
                why = "避开雷点" if not bad else ""
                if first_result:
                    changes.append(f"优先人群契合景点，已选{c.name}")
                else:
                    changes.append(f"去掉{s.name}，换成{c.name}" + (f"（{why}）" if why else ""))
            else:
                used.discard(s.id)
                g[i] = None
                changes.append(f"已避开{s.name}" if first_result else f"去掉{s.name}")
        g[:] = [s for s in g if s is not None]
    return groups


def _swap_for_new_prefer(groups, eff: dict, prefs: dict, new_prefer_tags: set[str],
                         new_prefer_kw: set[str], changes: list[str],
                         first_result: bool = False) -> None:
    """新加的"多安排X"如果当前行程里一个都没有：把最不契合的点换成同城契合的点。"""
    if not new_prefer_tags and not new_prefer_kw:
        return
    used = {s.id for g in groups for s in g}

    def hits(s: Spot) -> bool:
        hay = f"{s.name} {s.note} {' '.join(s.tags)}"
        return any(t in s.tags for t in new_prefer_tags) or any(k and k in hay for k in new_prefer_kw)

    if any(hits(s) for g in groups for s in g):
        return
    for g in groups:
        # 当天最不契合的一个点（不换最后剩下的那个）
        for i, s in enumerate(g):
            if len(g) <= 1:
                break
            cands = [c for c in SPOTS if c.city == s.city and c.id not in used and c.id != s.id
                     and c.id not in {x.id for x in g} and not conflict(c, eff) and hits(c)]
            if not cands:
                continue
            cands.sort(key=lambda c: -pref_score(c, eff, bool((prefs or {}).get("save_money"))))
            c = cands[0]
            used.discard(s.id); used.add(c.id); g[i] = c
            changes.append(f"优先新增偏好，已选{c.name}" if first_result
                           else f"去掉{s.name}，换成{c.name}")
            break


def annotate(it, info: dict, prefs: dict | None = None, *, allow_swap: bool = False,
             allow_pace: bool = False, explicit_text: str = "",
             new_prefer: dict | None = None, budget: float | None = None,
             first_result: bool = False):
    """把画像落到一份行程上：按需换点/调节奏，写 companion_* 字段、备注和提示。

    allow_swap=True：换掉踩雷景点（只用于「用户明确说的人群」和后续改口/改偏好，隐式推断不换用户自己选的点）；
    allow_pace=True：用户没手动锁节奏时，按人群默认节奏调（亲子/带老人→从容）。
    budget>0：同时按新的人均预算重算并输出“💰 预算核查”行；None/0 保持原预算不动。
    first_result=True：首次展示给用户的行程，内部换点只在备注里写结果（“已选XX”），
    不写“去掉X，换成Y”；后续改预算/改偏好/改人群才保留前后对比。
    """
    from . import planner  # 延迟导入，避免 planner 与 companion 相互 import

    prefs = dict(prefs or {})
    budget_val = it.budget if budget is None else float(budget)
    if not info or not info.get("members"):
        if budget_val > 0 and abs(budget_val - it.budget) > 1e-9:
            groups0 = [[v.spot for v in d.visits] for d in it.days]
            it = planner.rebuild_itinerary(
                groups0, start_date=it.start_date or "", pace=it.pace, budget=budget_val,
                origin_city=it.origin_city, origin_local=bool(getattr(it, "origin_local", False)),
                origin_point=getattr(it, "origin_point", None),
                pace_user_set=bool(getattr(it, "pace_user_set", False)),
                food_budget=float(getattr(it, "food_budget", 0) or 0))
        it.companion, it.companion_info, it.companion_note = "", {}, ""
        it.companion_auto_pace = False
        _strip_comp_tips(it)
        return it, []
    eff = effective(info, prefs)
    groups = [[v.spot for v in d.visits] for d in it.days]
    changes: list[str] = []
    if allow_swap:
        groups = _swap_groups(groups, eff, prefs, changes, first_result=first_result)
        if new_prefer:
            _swap_for_new_prefer(groups, eff, prefs,
                                 set(new_prefer.get("prefer_tags") or []),
                                 set(new_prefer.get("prefer_kw") or []), changes,
                                 first_result=first_result)
        groups = [g for g in groups if g] or groups
    pace = it.pace
    pace_note = ""
    if allow_pace and not getattr(it, "pace_user_set", False):
        target = eff["default_pace"] or ("standard" if getattr(it, "companion_auto_pace", False) else pace)
        if target != pace:
            pace_note = f"节奏改为{planner.PACE_CN.get(target, target)}"
            pace = target
    need_rebuild = bool(changes) or pace != it.pace or abs(budget_val - it.budget) > 1e-9
    it.companion = info["primary"]
    it.companion_info = info
    it.companion_prefs = prefs
    it.companion_auto_pace = bool(eff["default_pace"]) and pace == eff["default_pace"]
    if need_rebuild:
        it = planner.rebuild_itinerary(
            groups, start_date=it.start_date or "", pace=pace, budget=budget_val,
            origin_city=it.origin_city, origin_local=bool(getattr(it, "origin_local", False)),
            origin_point=getattr(it, "origin_point", None),
            companion=it.companion, companion_info=it.companion_info,
            companion_prefs=it.companion_prefs, companion_note="",
            companion_auto_pace=it.companion_auto_pace,
            pace_user_set=bool(getattr(it, "pace_user_set", False)),
            food_budget=float(getattr(it, "food_budget", 0) or 0))
    it.companion_note = _compose_note(info, eff, changes, pace_note, pace)
    _strip_comp_tips(it)
    n_days = len(getattr(it, "days", []) or [])
    it.warnings.extend(f"💡 {t}" for t in _tips_for_days(eff["tips"], n_days))
    if eff.get("save_money"):
        it.warnings.append(f"💡 {_BUDGET_TIP_DAY if n_days <= 1 else _BUDGET_TIP}")
    return it, changes


def revise(it, prefs: dict, explicit_keys: list[str] | None = None, explicit_text: str = "",
           new_pref: dict | None = None, budget: float = 0.0):
    """后续对话里改人群 / 改偏好 / 改人均预算：以最新明确说法为准，重排行程并回一句改了什么。

    返回 (it, reply_line, changes)。没有明确改人群时按当前景点重算隐式画像（隐式画像跟着变）。
    明确改口时：旧人群的偏好整份丢掉，不残留；临时微调（不想去X/多安排Y）保留，
    但新增的"多安排Y"要把行程里最不契合的点换掉。budget>0 时按新人均预算重算，
    回复开头改成“已按预算 ¥400/人 重排：…”，行程里带 planner._validate 的预算核查行。
    """
    if explicit_keys:
        info = explicit_info(explicit_keys, explicit_text)
    else:
        info = infer(it.spot_list(), "")
        if not info.get("members"):
            info = getattr(it, "companion_info", None) or info
    eff = effective(info, prefs) if info.get("members") else {}
    labels = "+".join(eff.get("labels") or ["当前"])
    it2, changes = annotate(it, info, prefs, allow_swap=True, allow_pace=True,
                            explicit_text=explicit_text, new_prefer=new_pref,
                            budget=(budget if budget > 0 else None))
    note = it2.companion_note
    # 备注格式是 "👥 已按…调整（依据）：改了什么"；依据里也有全角冒号，按 "）：" 切
    detail = note.split("）：", 1)[1] if "）：" in note else (note.split("：", 1)[1] if "：" in note else "")
    if not detail:
        detail = "；".join(eff.get("adjust") or []) or "按当前偏好保留原行程"
    if budget > 0:
        line = f"已按预算 ¥{budget:g}/人 重排：{detail}"
    else:
        line = f"已按{labels}出行重排：{detail}"
    return it2, line, changes


def refresh(it, extra_text: str = "") -> bool:
    """加/撤景点后重算隐式画像（显式画像不被推断覆盖）；画像变了就地更新并返回 True。"""
    info = getattr(it, "companion_info", None) or {}
    if info.get("mode") == "explicit":
        return False
    prefs = getattr(it, "companion_prefs", None) or {}
    new = infer(it.spot_list(), extra_text)
    old_keys = [m.get("key") for m in info.get("members") or []]
    new_keys = [m.get("key") for m in new.get("members") or []]
    if new_keys == old_keys:
        return False
    if not new.get("members"):
        it.companion, it.companion_info, it.companion_note = "", {}, ""
        it.companion_auto_pace = False
        _strip_comp_tips(it)
        return True
    # 只更新画像与说明/提示，不换用户刚加的景点
    it, _ = annotate(it, new, prefs, allow_swap=False, allow_pace=False)
    return True