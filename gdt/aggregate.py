"""聚合统计通道：全库盘点类问题（哪些 / 列举 / 名单 / 多少个 / 哪个城市最多）。

背景：难题集 e2e_hard_eval 暴露出朴素 RAG 的天花板——H04「广东
有哪些 5A 景区」、H06「哪些景点周一闭馆」全库有证据，但 top6 取块只能覆盖一
两个景点，单轮检索做不了全库盘点。这里单独开一条聚合路径，由 kb_answer 入口
分流：

1) detect_aggregate(question)：纯规则识别聚合意图（列举词 + 清单维度：5A/4A、
   免费/收费、周一闭馆、需要预约、适合老人、适合带娃、哪个城市最多等）。
   判断不了、问题点了单个景点、或明显是行程规划（怎么走/路线/住宿/安排先后）
   一律返回 None，回退现有 kb_answer 检索生成链路，不影响普通问答。
2) 先按 gdt/data_spots.py 的 150 个景点结构化字段筛（city、ticket==0 免费、
   need_book、closed、tags），再对 kb/docs.jsonl 全库扫描证据块补佐证与出典：
   - 免费 / 周一闭馆 / 预约 / 带老人 / 带娃：结构化初筛 + 块正文肯定语境证据，
     证据不足的不列；
   - 5A / 4A：台账没有等级字段，直接按景点名 + 等级关键词在块里找证据，同句
     要求景点名（或“景区特色/该景区”紧接上一句点名），排除“按5A标准规划 / 正在
     创建 / 从夯到拉 / 大全”等噪声；只认“5A级旅游景区/5A景区/AAAAA/旅游区”，
     不认“5A级风景区”；
   - 收费 5A：等级证据 + 结构化 ticket > 0；
   - 哪个城市免费景点最多：按城市统计证据通过的免费景点数。
3) 把筛选出的全部条目（不截断，>10 条也全列）连同证据块交给现有同一套模型
   glm-5.3-flash，按 KB_SYSTEM_PROMPT 口径整理成带 [编号] 引用的回答，末尾
   附来源 URL；无 LLM 或调用失败时退化为确定性列表，不编造。条目为 0 时如实
   说明库里没有证据，不列任何景点。

用法（自查）：
  python -m gdt.aggregate "广东省内有哪些国家5A级旅游景区？"
  python -m gdt.aggregate "哪些景点需要提前预约？" --no-llm
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .config import PROJECT_ROOT
from .data_spots import SPOTS, match_spots_in_text

DOCS_PATH = PROJECT_ROOT / "kb" / "docs.jsonl"
CITY_NAMES = sorted({s.city for s in SPOTS}, key=len, reverse=True)
_CN_NUM = r"\d+|[一二两三四五六七八九十]+"

# ---------------------------------------------------------------- 意图识别
# “哪些/列举/名单/盘点/几个/多少个/哪个城市最多”等列举或计数信号
_CUE_LIST = re.compile(
    r"哪些|有哪些|列举|列出|名单|盘点|汇总|哪几个|哪几处|什么地方|哪座山|哪家|"
    r"哪个(?:城市|市|地级市)|哪座城市|哪座城|最多|最少|排名|"
    rf"推荐\s*.{{0,8}}{_CN_NUM}\s*个|给出\s*.{{0,8}}{_CN_NUM}\s*个|"
    rf"说出\s*.{{0,8}}{_CN_NUM}\s*个|列出\s*.{{0,8}}{_CN_NUM}\s*个"
)
_CUE_COUNT = re.compile(
    rf"多少(?:个|座|家|处|间)|几(?:个|座|家|处)(?:景点|景区|地方|5A|4A|免费)|"
    rf"有\s*{_CN_NUM}\s*(?:个|座|家)(?:景点|景区|地方|5A|4A|免费)"
)
# 行程规划类信号：这类问题要排路线/给先后/推荐住宿，不是全库盘点，回退 RAG
_ITINERARY_RE = re.compile(
    r"怎么走|怎么安排|怎么玩|行程|路线|住宿|住哪|住哪里|玩一天|玩两天|玩整天|"
    r"天一夜|两天一夜|三日游|多日游|安排先后|先后顺序|第[一二三1-3]天"
)

_LEVEL_5A_RE = re.compile(r"(?<![0-9A-Za-z])5A|AAAAA|国家5A|5A级", re.I)
_LEVEL_4A_RE = re.compile(r"(?<![0-9A-Za-z])4A|(?<!A)AAAA(?!A)|国家4A|4A级", re.I)
_FREE_RE = re.compile(r"免费|免门票|免票|不要门票|不收费|0\s*元|零元|不用买票|不想买票|不想买门票|不买门票")
_PAID_RE = re.compile(r"收费|要门票|买门票|付费|要买票")
_CLOSED_RE = re.compile(r"周一.{0,4}(?:闭馆|不开放|休息|休馆)|闭馆|星期[一1].{0,4}(?:闭馆|不开放)|周1")
_BOOK_RE = re.compile(r"预约|提前订票|提前购票")
_ELDER_RE = re.compile(r"老人|长者|爸妈|父母|腿脚|银发|老年|长辈")
_FAMILY_RE = re.compile(r"带娃|带小孩|带小朋友|适合小孩|适合孩子|适合儿童|亲子|儿童")


def detect_aggregate(question: str) -> dict | None:
    """规则识别聚合意图；返回 spec 或 None（None 一律回退原 kb_answer 链路）。"""
    q = (question or "").strip()
    if not q or len(q) > 160:
        return None
    # 点了单个/多个具体景点的追问不归聚合（“世界之窗有哪些项目”回退 RAG）
    if match_spots_in_text(q):
        return None
    # 行程规划（多约束行程/比较）回退 RAG，避免把“带老人广州玩一天怎么走”当清单
    if _ITINERARY_RE.search(q):
        return None
    has_count = bool(_CUE_COUNT.search(q))
    has_list = bool(_CUE_LIST.search(q)) or has_count
    if not has_list:
        return None

    dims: list[str] = []
    if "4A以上" in q or "4A及以上" in q or "4A或以上" in q:
        dims.append("level_5a")
        dims.append("level_4a")
    elif _LEVEL_5A_RE.search(q):
        dims.append("level_5a")
    elif _LEVEL_4A_RE.search(q):
        dims.append("level_4a")
    free = bool(_FREE_RE.search(q))
    if free:
        dims.append("free")
    elif _PAID_RE.search(q):
        dims.append("paid")
    if _CLOSED_RE.search(q):
        dims.append("closed_monday")
    if _BOOK_RE.search(q):
        dims.append("booking")
    if _ELDER_RE.search(q):
        dims.append("elder")
    if _FAMILY_RE.search(q):
        dims.append("family")
    # 至少一个清单维度；纯“广东有哪些景点”没维度不回（150 条全列没有意义）
    if not dims:
        return None

    city = None
    for c in CITY_NAMES:
        if c in q:
            city = c
            break
    city_rank = bool(re.search(r"哪个(?:城市|市|地级市)|哪座城市|哪座城", q)) and bool(
        re.search(r"最多|最少|排名", q))
    kind = "city_rank" if city_rank else ("count" if has_count else "list")
    m = re.search(rf"至少\s*(?:列出?|说出?)?\s*({_CN_NUM})\s*个", q)
    min_count = _cn_to_int(m.group(1)) if m else None
    return {
        "kind": kind, "dims": dims, "city": city, "city_rank": city_rank,
        "min_count": min_count, "original": q,
    }


def _cn_to_int(s: str) -> int | None:
    if s.isdigit():
        return int(s)
    mp = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
          "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if s in mp:
        return mp[s]
    if len(s) == 2 and s[0] == "十" and s[1] in mp:
        return 10 + mp[s[1]]
    if len(s) == 2 and s[0] in mp and s[1] == "十":
        return mp[s[0]] * 10
    return None


# ---------------------------------------------------------------- KB 证据扫描
_DOCS_CACHE: dict = {"key": None, "by_spot": {}, "n": 0}

# 免费证据：只认全票/大门票免费，排除儿童/老人/学生/军人/本地居民等条件免票，
# 以及寄存/停车/讲解/茶水等“免费”噪声
_FREE_POS = re.compile(
    r"免费开放|免费参观|免费入园|免门票|免票开放|门票(?:价格|费用)?\s*[：:是为]?\s*(?:免费|0\s*元)|"
    r"免费进园|无需门票|不要门票|不收费|不收门票|门票免费|门票全免|大门票免费"
)
_FREE_EXCL = re.compile(
    r"儿童|小孩|学生|老人|长者|军人|医护|教师|记者|残障|残疾|生日|本地|居民|在读|"
    r"身高|周岁|以下|免票政策|免费寄存|免费停车|免费行李|免费讲解|免费WiFi|免费茶水|"
    r"免费接驳|免费接送|免费租|免费借用|免费领取|免费送"
)

# 周一闭馆证据
_CLOSED_POS = re.compile(r"逢?周[一1](?:全天)?闭馆|星期[一1]闭馆|周[一1](?:不开放|休馆|休息)|每月最后一周的周[一1]")
_CLOSED_EXCL = re.compile(r"并非周[一1]|不是周[一1]|周[二2]闭馆|说法不一|说法矛盾|是否闭馆|不确定|需(?:电话|再)?确认|未提周[一1]")

# 等级证据：只认旅游景区的等级表述，不认“5A级风景区”（库内石室噪声）与规划/创建
_LEVEL_PATTERNS = {
    "5A": re.compile(r"国家5A级(?:旅游)?(?:景区|旅游区)|(?<![0-9A-Za-z])5A级(?:旅游)?(?:景区|旅游区)|"
                     r"5A景区|5A级旅游区|国家AAAAA级旅游景区|AAAAA(?:级)?(?:旅游景区|景区|旅游区)?"),
    "4A": re.compile(r"国家4A级(?:旅游)?(?:景区|旅游区)|(?<![0-9A-Za-z])4A级(?:旅游)?(?:景区|旅游区)|"
                     r"4A景区|4A级旅游区|(?<!A)AAAA(?!A)(?:级)?(?:旅游景区|景区|旅游区)?"),
}
_LEVEL_EXCL = re.compile(r"创建|按.{0,6}标准|标准进行规划|规划|打造|力争|候选|大全|从夯到拉|视频|vlog|评论|营收|目标")
_GENERIC_SUBJ = re.compile(r"^(?:景区特色|景区|该景区|公园|其|这里|它是|为国家)")

# 预约证据（结构化 need_book=True 前提下的正文佐证）
_BOOK_POS = re.compile(
    r"预约|提前.{0,3}(?:订票|购票|买票|预约)|实名(?:预约|制预约)|"
    r"(?<!部)分时段(?:预约|入园|购票|参观)"
)
_BOOK_EXCL = re.compile(r"无需预约|不用预约|不需要预约|免预约|不必预约|无须预约|可直接(?:入园|进入|参观)|现场购票即可")
_BOOK_CTX = re.compile(r"门票|入园|参观|购票|买票|订票|票务|实名|公众号|小程序|官方|限流|场次|时段|预约入口|景区")
_BOOK_BAD_CTX = re.compile(
    r"酒店|民宿|客栈|住宿|接驳|停车|停放|车位|车辆|接送|餐厅|房间|免费预约的码头|"
    r"导游|旅行社|出团|集合|接团"
)
_BOOK_FOREIGN = re.compile(
    r"莆田|福建|浙江|江苏|山东|云南|贵州|四川|新疆|西藏|内蒙古|"
    r"黑龙江|吉林|辽宁|河北|河南|安徽|湖北|湖南|江西|广西|海南"
)
_BOOK_OTHER_SUBJ = re.compile(r"[\u4e00-\u9fa5]{2,6}(?:禅寺|寺|教堂|博物馆|美术馆|纪念馆)")

# 带老人/带娃证据：同一句里要有“适合主体”的正面表述，否定语境不算
_ELDER_TERM = re.compile(r"老人|长者|爸妈|父母|腿脚|银发|老年|长辈")
_ELDER_GOOD = re.compile(
    r"适合(?:带|和|与)?(?:老人|老年|长辈|父母|长者|腿脚)|对(?:老人|老年|长辈|父母|孩子).{0,6}友好|"
    r"(?:老人|长辈|老年)(?:和)?(?:小孩|孩子|儿童|低龄娃)?(?:也|都)?(?:能玩|可以玩|适合|友好|走得动|轻松|没问题|跟得上)|"
    r"适合(?:家庭与)?老年(?:游客|人)|非常适合老人|适合.{0,6}带父母|带(?:老人|父母|爸妈).{0,30}(?:选|优先|推荐|适合|省心|舒适|轻松|平缓|节奏不紧)|"
    r"(?:平缓|平路|平地|无需登山).{0,15}(?:适合|老人)|老人.{0,12}(?:走平路|平路|休闲|休闲区|活动区)"
)
_NEG_GOOD = re.compile(r"不适合|不宜|谢绝|不建议|老人不要|老人不安全|慎|危险|陡|台阶多|要爬山|需爬山")
_ELDER_BAD_CTX = re.compile(
    r"跟团|旅行社|导游|酒店|民宿|客栈|住宿|电梯房|楼层|免票|半价|优惠|门票|票价|联票|"
    r"儿童票|长者票|优惠票|餐厅|美食|小吃"
)

_FAMILY_TERM = re.compile(r"亲子|带娃|小孩|孩子|儿童|小朋友")
_FAMILY_GOOD = re.compile(
    r"适合(?:带)?(?:娃|小孩|孩子|儿童|小朋友|亲子)|亲子(?:游|家庭|友好|推荐)|"
    r"带娃|溜娃|遛娃|(?:小孩|孩子|儿童|小朋友).{0,8}(?:喜欢|能玩|可以玩|都开心|都接受|跟得上|友好)|"
    r"(?:主题公园|动物园|海洋王国|科技馆|乐园|海滩|水乐园)"
)
_FAMILY_BAD = re.compile(r"不适合(?:小孩|孩子|儿童|低龄)|刺激项目多|身高限制严格|惊险|高危")
_FAMILY_BAD_CTX = re.compile(r"酒店|民宿|客栈|住宿|公众号|对话框|发送|回复|酒店榜|温泉酒店|度假酒店")


def _docs_index() -> tuple[dict, int]:
    """读 kb/docs.jsonl 按景点分组；按文件 mtime+size 缓存，文件不变不重复解析。"""
    try:
        st = DOCS_PATH.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}, 0
    if _DOCS_CACHE["key"] == key:
        return _DOCS_CACHE["by_spot"], _DOCS_CACHE["n"]
    by_spot: dict[str, list[dict]] = defaultdict(list)
    n = 0
    if DOCS_PATH.exists():
        with DOCS_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                by_spot[d.get("spot", "")].append(d)
                n += 1
    _DOCS_CACHE["key"] = key
    _DOCS_CACHE["by_spot"] = dict(by_spot)
    _DOCS_CACHE["n"] = n
    return _DOCS_CACHE["by_spot"], n


def clear_cache() -> None:
    _DOCS_CACHE["key"] = None
    _DOCS_CACHE["by_spot"] = {}
    _DOCS_CACHE["n"] = 0


def _sentences(text: str):
    """按句号/问号/叹号/分号/换行切句，返回 (start, end, sentence)。"""
    for m in re.finditer(r"[^。！？!?\n；;]+[。！？!?；;]?", text):
        s, e = m.start(), m.end()
        if m.group(0).strip():
            yield s, e, m.group(0)


def _clip(text: str, start: int, end: int, width: int = 48) -> str:
    s = max(0, start - width)
    e = min(len(text), end + width)
    return re.sub(r"\s+", " ", text[s:e]).strip()


def _spot_aliases(s) -> list[str]:
    names = [s.name] + list(getattr(s, "aliases", []) or [])
    # 长名景点允许用前 3 字识别（如 海陵岛大角湾 → 海陵岛），但至少 3 字
    out = []
    for n in names:
        if n:
            out.append(n)
            if len(n) > 3:
                out.append(n[:3])
    return sorted(set(out), key=len, reverse=True)


def _is_other_spot_sentence(se: str, s) -> bool:
    """整句讲的是别的景点（当前景点名不在句里）→ 不能当本景点的证据。"""
    if s is None:
        return False
    if any(n in se for n in _spot_aliases(s)):
        return False
    return bool(match_spots_in_text(se))


def _ev_free(text: str, s=None) -> str | None:
    for _, _, se in _sentences(text):
        for m in _FREE_POS.finditer(se):
            win = se[max(0, m.start() - 10):min(len(se), m.end() + 10)]
            if _FREE_EXCL.search(win):
                continue
            if _is_other_spot_sentence(se, s):
                continue
            return se.strip()[:140]
    return None


def _ev_closed_monday(text: str, s=None) -> str | None:
    for _, _, se in _sentences(text):
        if _CLOSED_POS.search(se) and not _CLOSED_EXCL.search(se):
            if _is_other_spot_sentence(se, s):
                continue
            return se.strip()[:140]
    return None


def _ev_level(text: str, s, level: str) -> str | None:
    pat = _LEVEL_PATTERNS[level]
    names = _spot_aliases(s)
    sents = list(_sentences(text))
    for idx, (s0, e0, se) in enumerate(sents):
        for m in pat.finditer(se):
            # 排除“创建5A/按5A标准规划/从夯到拉/大全”等噪声句
            if _LEVEL_EXCL.search(se):
                continue
            has_subj = any(n in se for n in names)
            if not has_subj and _GENERIC_SUBJ.search(se.strip()) and idx > 0:
                prev = sents[idx - 1][2]
                has_subj = any(n in prev[-60:] for n in names)
            if has_subj:
                return _clip(text, s0 + m.start(), s0 + m.end(), 42)
    return None


def _ev_booking(text: str, s=None) -> str | None:
    names = _spot_aliases(s) if s is not None else []
    for _, _, se in _sentences(text):
        if not (_BOOK_POS.search(se) and _BOOK_CTX.search(se)):
            continue
        if _BOOK_EXCL.search(se) or _BOOK_BAD_CTX.search(se) or _BOOK_FOREIGN.search(se):
            continue
        if _is_other_spot_sentence(se, s):
            continue
        # 句子讲的是别的主体（如云门山玻璃桥的指南里夹着“南华禅寺需要实名预约”）
        # 且当前景点名不在句里 → 不算本景点证据
        other = _BOOK_OTHER_SUBJ.search(se)
        if other and not any(n in other.group(0) for n in names):
            continue
        return se.strip()[:140]
    return None


def _ev_elder(text: str, s=None) -> str | None:
    for _, _, se in _sentences(text):
        if se.rstrip().endswith(("？", "?")):
            continue
        if not _ELDER_TERM.search(se):
            continue
        if _NEG_GOOD.search(se) or _ELDER_BAD_CTX.search(se):
            continue
        if _is_other_spot_sentence(se, s):
            continue
        if _ELDER_GOOD.search(se):
            return se.strip()[:140]
    return None


def _ev_family(text: str, s=None) -> str | None:
    for _, _, se in _sentences(text):
        if se.rstrip().endswith(("？", "?")):
            continue
        if (_FAMILY_TERM.search(se) and _FAMILY_GOOD.search(se)
                and not _FAMILY_BAD.search(se) and not _FAMILY_BAD_CTX.search(se)
                and not _is_other_spot_sentence(se, s)):
            return se.strip()[:140]
    return None


# ---------------------------------------------------------------- 筛选
@dataclass
class AggItem:
    spot: str
    city: str
    ticket: float
    need_book: bool
    closed: list[int]
    tags: list[str] = field(default_factory=list)
    reason: str = ""
    snippet: str = ""
    title: str = ""
    url: str = ""
    platform: str = ""
    doc_id: str = ""

    def brief(self) -> dict:
        return {"spot": self.spot, "city": self.city, "ticket": self.ticket,
                "need_book": self.need_book, "closed": self.closed, "tags": self.tags,
                "reason": self.reason, "snippet": self.snippet,
                "title": self.title, "url": self.url, "platform": self.platform,
                "doc_id": self.doc_id}


def _city_match(s, city: str | None) -> bool:
    return (not city) or s.city == city


def _first_ev(s, by_spot: dict, fn) -> tuple[str, dict] | None:
    for d in by_spot.get(s.name, []):
        ev = fn(d.get("text", ""), s)
        if ev:
            return ev, d
    return None


def _mk_item(s, ev: str, d: dict, reason: str) -> AggItem:
    return AggItem(
        spot=s.name, city=s.city, ticket=s.ticket, need_book=s.need_book,
        closed=list(s.closed), tags=list(s.tags), reason=reason, snippet=ev,
        title=d.get("title", ""), url=d.get("url", ""), platform=d.get("platform", ""),
        doc_id=d.get("id", ""),
    )


def _filter_free(by_spot, city=None, require_city=False) -> list[AggItem]:
    out = []
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        if s.ticket != 0:
            continue
        hit = _first_ev(s, by_spot, _ev_free)
        if hit:
            ev, d = hit
            out.append(_mk_item(s, ev, d, "结构化 ticket=0 + 正文免费佐证"))
    return out


def _filter_closed(by_spot, city=None) -> list[AggItem]:
    out = []
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        hit = _first_ev(s, by_spot, _ev_closed_monday)
        if hit:
            ev, d = hit
            tag = "结构化 closed=周一 + 正文" if 0 in s.closed else "正文周一闭馆佐证"
            out.append(_mk_item(s, ev, d, tag))
    return out


def _filter_level(by_spot, level: str, city=None, ticket_mode: str | None = None) -> list[AggItem]:
    out = []
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        if ticket_mode == "free" and s.ticket != 0:
            continue
        if ticket_mode == "paid" and s.ticket <= 0:
            continue
        hit = None
        for d in by_spot.get(s.name, []):
            ev = _ev_level(d.get("text", ""), s, level)
            if ev:
                hit = (ev, d)
                break
        if hit:
            ev, d = hit
            reason = f"正文等级证据（{level}）"
            if ticket_mode == "paid":
                reason += f" + 结构化 ticket={s.ticket:g}>0"
            elif ticket_mode == "free":
                reason += " + 结构化 ticket=0"
            out.append(_mk_item(s, ev, d, reason))
    return out


def _filter_booking(by_spot, city=None) -> list[AggItem]:
    out = []
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        if not s.need_book:
            continue
        hit = _first_ev(s, by_spot, _ev_booking)
        if hit:
            ev, d = hit
            out.append(_mk_item(s, ev, d, "结构化 need_book=True + 正文预约佐证"))
    return out


def _filter_elder(by_spot, city=None) -> list[AggItem]:
    out = []
    bad_tags = {"漂流", "刺激", "玻璃桥"}
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        if bad_tags & set(s.tags):
            continue
        hit = _first_ev(s, by_spot, _ev_elder)
        if hit:
            ev, d = hit
            out.append(_mk_item(s, ev, d, "结构化排除刺激/登山高风险标签 + 正文适合老人佐证"))
    return out


def _filter_family(by_spot, city=None) -> list[AggItem]:
    out = []
    for s in SPOTS:
        if not _city_match(s, city):
            continue
        # 结构化初筛：tags 带“亲子”，或属于主题公园/博物馆/海滩/动物园/海洋馆等亲子向标签
        tags = set(s.tags)
        pre = ("亲子" in tags or bool(tags & {"主题公园", "博物馆", "海滩", "滨海", "湿地", "动物园", "海洋馆", "公园"}))
        if not pre:
            continue
        if {"漂流", "刺激", "玻璃桥"} & tags:
            continue
        hit = _first_ev(s, by_spot, _ev_family)
        if hit:
            ev, d = hit
            out.append(_mk_item(s, ev, d, "结构化 tags 亲子向 + 正文适合带娃佐证"))
    return out


# ---------------------------------------------------------------- 组装结果
def _run_filters(by_spot: dict, dims: list[str], city: str | None) -> dict:
    """按 dims 组合过滤，返回 {items, ranking?, note}。"""
    level = None
    if "level_5a" in dims:
        level = "5A"
    elif "level_4a" in dims:
        level = "4A"
    ticket_mode = "free" if "free" in dims else ("paid" if "paid" in dims else None)

    if "closed_monday" in dims:
        items = _filter_closed(by_spot, city)
        label = "周一闭馆"
    elif "booking" in dims:
        items = _filter_booking(by_spot, city)
        label = "需要提前预约"
    elif level:
        items = _filter_level(by_spot, level, city, ticket_mode)
        label = f"{'免费' if ticket_mode == 'free' else '收费' if ticket_mode == 'paid' else ''}{level}级景区"
    elif "elder" in dims:
        items = _filter_elder(by_spot, city)
        label = "适合带老人"
    elif "family" in dims:
        items = _filter_family(by_spot, city)
        label = "适合带娃/亲子"
    elif "free" in dims:
        items = _filter_free(by_spot, city)
        label = "免费开放"
    else:
        return {"items": [], "label": "", "note": ""}
    return {"items": items, "label": label, "note": ""}


def _city_rank(by_spot: dict, dims: list[str]) -> dict:
    if "free" in dims:
        items = _filter_free(by_spot)
        label = "免费景点"
    elif "paid" in dims:
        # 收费景点不要求免费证据，直接用结构化 ticket>0，且要有正文佐证（任一攻略块）
        items = []
        for s in SPOTS:
            if s.ticket > 0 and by_spot.get(s.name):
                d = by_spot[s.name][0]
                items.append(_mk_item(s, (d.get("text", "") or "")[:110], d,
                                      f"结构化 ticket={s.ticket:g}>0 + 正文攻略佐证"))
        label = "收费景点"
    else:
        return {"items": [], "ranking": [], "label": "", "top_city": None, "note": ""}
    by_city: dict[str, list[AggItem]] = defaultdict(list)
    for it in items:
        by_city[it.city].append(it)
    ranking = sorted(by_city.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    top_n = len(ranking[0][1]) if ranking else 0
    top_cities = [c for c, its in ranking if len(its) == top_n]
    return {"items": items, "ranking": [(c, len(its)) for c, its in ranking],
            "top_cities": top_cities, "top_items": [it for c, its in ranking
                                                    if c in top_cities for it in its],
            "label": label, "note": ""}


def _build_context(items: list[AggItem]) -> str:
    blocks = []
    for i, it in enumerate(items, 1):
        closed = "、".join("一二三四五六日"[w] for w in it.closed) if it.closed else "无"
        struct = (f"城市={it.city}；参考门票={'免费' if it.ticket == 0 else f'{it.ticket:g}元'}；"
                  f"需预约={'是' if it.need_book else '否'}；固定闭馆日={closed}；标签={'/'.join(it.tags)}")
        blocks.append(
            f"[{i}] 《{it.title}》（{it.platform}·{it.spot}）{it.url}\n"
            f"结构化：{struct}\n证据：{it.snippet}")
    return "\n\n".join(blocks)


def _sources_block(items: list[AggItem]) -> str:
    return "\n\n来源：\n" + "\n".join(
        f"[{i}] {it.title}（{it.platform}）{it.url}" for i, it in enumerate(items, 1))


AGG_SYSTEM_EXTRA = (
    "本题已由全库聚合通道筛出全部符合条件的条目（见结构化筛选与证据）。"
    "必须把给出的条目全部列出，一条不能少、不能截断、不能合并，也不许补充清单之外的景点；"
    "如果是问数量，先给出准确总数；每条后用 [编号] 标注来源；"
    "最后可简短说明筛选口径与证据边界。"
)


def _fallback_text(question: str, items: list[AggItem], label: str, extra_head: str = "") -> str:
    if not items:
        return (f"按现有结构化台账与知识库证据，没有找到符合「{question}」的景点。"
                f"为避免编造不列出；可能是这类信息库里尚未收录，建议以官方最新名录为准。")
    lines = [f"按全库聚合筛选（{label}），共 {len(items)} 条："]
    if extra_head:
        lines.insert(0, extra_head)
    for i, it in enumerate(items, 1):
        price = "免费" if it.ticket == 0 else f"参考门票{it.ticket:g}元"
        lines.append(f"{i}. {it.spot}（{it.city}，{price}）——{it.snippet} [{i}]")
    return "\n".join(lines) + _sources_block(items)


def aggregate_answer_detail(question: str, spec: dict | None = None, llm=None,
                            docs_index: dict | None = None) -> dict:
    """执行聚合查询并生成回答；返回明细（含耗时、条目、来源）供评测与调试。"""
    t0 = time.perf_counter()
    spec = spec or detect_aggregate(question)
    if not spec:
        return {"handled": False, "text": "", "spec": None, "error": ""}
    by_spot, n_docs = docs_index if docs_index is not None else _docs_index()
    t_scan0 = time.perf_counter()
    city = spec.get("city")
    dims = list(spec.get("dims") or [])
    extra_head = ""
    if spec.get("city_rank"):
        rk = _city_rank(by_spot, dims)
        label = rk["label"]
        top_cities = rk.get("top_cities") or []
        items = rk.get("top_items") or []
        ranking = rk.get("ranking") or []
        if ranking:
            rank_txt = "、".join(f"{c}{n}个" for c, n in ranking[:10])
            extra_head = (f"按结构化台账 + 正文证据统计，{label}最多的城市是："
                          f"{'、'.join(top_cities)}（{ranking[0][1]}个）；"
                          f"各城市数量：{rank_txt}。下面列出该城市的{label}：")
    else:
        res = _run_filters(by_spot, dims, city)
        items = res["items"]
        label = res["label"]
        if city:
            label = f"{city}·{label}"
    scan_s = time.perf_counter() - t_scan0

    # 去重（同景点只留第一条，防止多维度拼接重复）
    seen = set()
    uniq: list[AggItem] = []
    for it in items:
        if it.spot in seen:
            continue
        seen.add(it.spot)
        uniq.append(it)
    items = uniq

    t_gen0 = time.perf_counter()
    error = ""
    answer = ""
    if not items:
        answer = _fallback_text(question, items, label)
    else:
        if llm is None:
            try:
                from .summarizer import get_llm
                llm = get_llm()
            except Exception:
                llm = None
        ctx = _build_context(items)
        prompt_ctx = (f"{extra_head}\n\n" if extra_head else "") + ctx
        if llm is not None and getattr(llm, "available", False):
            try:
                from .rag_kb import KB_SYSTEM_PROMPT
                msg = llm.chat([
                    {"role": "system", "content": KB_SYSTEM_PROMPT + AGG_SYSTEM_EXTRA},
                    {"role": "user", "content":
                        f"问题：{question}\n\n结构化筛选结果（共 {len(items)} 条，全部列出）：\n{prompt_ctx}"}],
                    temperature=0.2, timeout=90, retries=2)
                ans = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
                if ans:
                    answer = ans + _sources_block(items)
                else:
                    error = "LLM 返回空回答"
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:160]}"
        if not answer:
            answer = _fallback_text(question, items, label, extra_head=extra_head)
    gen_s = time.perf_counter() - t_gen0
    return {
        "handled": True, "text": answer, "spec": spec, "error": error,
        "label": label, "n_items": len(items),
        "items": [it.brief() for it in items],
        "n_docs": n_docs,
        "scan_s": round(scan_s, 4), "gen_s": round(gen_s, 3),
        "total_s": round(time.perf_counter() - t0, 3),
    }


def aggregate_answer(question: str) -> str | None:
    """kb_answer 入口分流用：识别为聚合意图并答出返回文本；否则返回 None。"""
    spec = detect_aggregate(question)
    if not spec:
        return None
    res = aggregate_answer_detail(question, spec=spec)
    return res.get("text") or None


def _main(argv: list[str] | None = None) -> int:
    import sys
    args = sys.argv[1:] if argv is None else argv
    no_llm = "--no-llm" in args
    q = " ".join(a for a in args if a != "--no-llm").strip()
    if not q:
        print("用法: python -m gdt.aggregate '哪些景点周一闭馆？' [--no-llm]")
        return 1
    spec = detect_aggregate(q)
    print("spec:", json.dumps(spec, ensure_ascii=False))
    if not spec:
        print("→ 未识别为聚合意图，回退 kb_answer 常规检索链路")
        return 0
    llm = None
    if no_llm:
        class _NoLLM:
            available = False
        llm = _NoLLM()
    res = aggregate_answer_detail(q, spec=spec, llm=llm)
    print(f"items={res['n_items']} scan={res['scan_s']}s gen={res['gen_s']}s total={res['total_s']}s")
    print(res["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())