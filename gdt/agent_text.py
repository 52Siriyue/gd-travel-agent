"""Agent 的无状态文本工具：URL 修复、天数/预算/餐饮/节奏解析与标签提取。"""
from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit

from .data_spots import CITY_CENTER, SPOTS, match_spot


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
