# 离线评测脚本：端到端问答，检查回答里是否含真答案值
"""端到端评测：检索 → 大模型生成 → 判最终回答里有没有真答案值。

口径修正：RAG 只考"攻略类"稳定信息（开放时间/交通/路线/玩法/避坑/
最佳季节/住宿），25 题，才是 RAG 主指标；11 道票价题（type=门票价格 或问句带
多少钱/票价）是时效信息，移出 RAG 分母单独列出（summary.price_questions），
票价该由实时联网链路回答（scripts/live_price_eval.py 单测那条链路）。

前面的评测只测到"块有没有被检索出来"，不测模型拿这些块说了什么。检索命中
的块里明明写着"9:00-17:30"，模型仍可能答成"需提前预约"甚至编一个时间。
这里把最后一段也验掉。

题目与检索命中口径**直接复用 scripts/kb_eval.py**（同一份 QUESTIONS、同一个
chunk_result/_row_hits），两边数字可以并排放着对比，不是两套尺子。

判定顺序（顺序本身是口径的一部分，错了数字就虚）：
  1) 检索没中 → 检索未命中，后面模型说什么都不改变这件事；
  2) LLM 报错/超时 → LLM调用失败，单列，不进正确率分母；
  3) **拒答关**：回答开头就是拒答（未能找到/未查到/无法得知/资料未提供/没有找到）
     → 不算答对，哪怕句子里出现了"门票""开放时间"这些 gold 词。实测踩过：
     "根据所提供的资料，未能找到世界之窗的门票价格信息" 只因含"门票价格"就被
     判对，第 4、13、17、23、29、35 题都是这一类；
  4) gold 关：点名/别名/同名干扰看 gold 词是否出现在**回答**里；比较题要两个
     景点都出现；不点名题要同城且达到 min_spots 个景点。票价/开放时间题还要求
     出现可核对的值（"元/¥/免费"或"9:00/17点"），光提一句"看开放时间"不算；
  5) 免费是合法答案：票价题回答"免费/免门票/不收费/0元"且检索块里有对应依据，
     判答对——西樵山 2024 免门票、大梅沙免费预约就是这类题的正确答案值。

答错再细分三类，用来指导下一步是补库还是改生成：
  库缺数据    检索到的块正文里没有答案值（模型只能说没查到，扩库方向缺这类内容）
  生成失误    块里有答案值，模型没用上（漏写）或写错/编造了块里没有的值
  真答错      块里有值、回答也用了块里的值，但答偏了（答的不是这题问的那件事）

用法：
  python scripts/e2e_eval.py              # 跑全部 36 题，打印汇总并写 JSON
  python scripts/e2e_eval.py --limit 3    # 先小样本试跑
  python scripts/e2e_eval.py --json       # stdout 只输出 JSON
  python scripts/e2e_eval.py --no-save    # 不写 kb/e2e_eval.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdt.rag_kb import CTX_CHARS as KB_CTX_CHARS, KB_SYSTEM_PROMPT, kb_query  # noqa: E402
from gdt.summarizer import get_llm  # noqa: E402

OUT_PATH = ROOT / "kb" / "e2e_eval.json"
# 与线上 kb_answer 共用同一个截断长度，评测不能自己写死 280 跟线上错开
CTX_CHARS = KB_CTX_CHARS   # 直接用 rag_kb 的值，评测与线上保持一致
SYSTEM_PROMPT = KB_SYSTEM_PROMPT   # 与线上 kb_answer 共用同一份提示词，评测不另写一套

CAT_CORRECT = "答案正确"
CAT_KB_MISSING = "库缺数据"
CAT_GEN_ERROR = "生成失误"
CAT_WRONG = "真答错"
CAT_MISS = "检索未命中"
CAT_LLM_ERROR = "LLM调用失败"
WRONG_CATS = (CAT_KB_MISSING, CAT_GEN_ERROR, CAT_WRONG)

DIAG_NO_VALUE = "检索块没写答案值"
DIAG_REFUSED = "块里有值却拒答"
DIAG_OMITTED = "漏写（块里有值没写出来）"
DIAG_FABRICATED = "写错/编造（值不在块里）"
DIAG_OFF_TARGET = "答偏（用了块里的值但不是这题问的）"

# 时间（9:00 / 17：30 / 17点）与票价（5 元 / ¥35 / 免费）这类"可核对的值"
_TIME_RE = re.compile(r"\d{1,2}\s*[:：]\s*\d{2}|\d{1,2}\s*点|\d{1,2}时\d{1,2}分")
_PRICE_RE = re.compile(r"免费|免门票|不收费|0\s*元|¥\s*\d+|\d+(?:\.\d+)?\s*元")
_VALUE_RE = re.compile(rf"{_TIME_RE.pattern}|{_PRICE_RE.pattern}")
# 拒答句式：回答开头出现这些，就是"我没查到"，后面出现什么 gold 词都不算答上。
# 用"否定词 + 动作词"组合，而不是一个个枚举整句——枚举总会漏（"没有查到""无法查到"
# 就漏过一轮，把拒答算成了答对）。"没有提到/没列出/没写到"同属拒答说法，一并收进来。
_NEG = r"(?:未能|没有|未|无法|没法|查不|找不到)"
_ACT = r"(?:找到|查到|查得|获取|得知|确认|回答|给出|提供|确定|提到|列出|写到)"
_REFUSAL_RE = re.compile(
    rf"{_NEG}[^。；\n]{{0,6}}{_ACT}"
    r"|资料(?:中|里)?(?:并)?未(?:包含|提及|给出|提供)|未提及|未包含|资料不足|无法核实"
    r"|建议(?:您)?(?:自行|通过\S{0,6})查询")


def _load_kb_eval():
    """按文件路径加载 kb_eval，题目和命中判定只维护一份。"""
    p = ROOT / "scripts" / "kb_eval.py"
    spec = importlib.util.spec_from_file_location("kb_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load_kb_eval()
QUESTIONS = E.QUESTIONS


def _values(text: str) -> set[str]:
    return {t.replace("：", ":").replace(" ", "") for t in _VALUE_RE.findall(text or "")}


def _spot_names_in(text: str) -> set[str]:
    from gdt.data_spots import match_spots_in_text
    return {s.name for s in match_spots_in_text(text or "")}


def _value_kind(question: dict) -> str:
    """这道题要的是哪种"可核对的值"：price / clock / 空（不要求具体值）。"""
    t = question.get("type", "")
    gold = question.get("gold", [])
    if t == "门票价格" or "元" in gold:
        return "price"
    if t == "开放时间" or "开放时间" in gold:
        return "clock"
    return ""


def _has_value_shape(question: dict, text: str) -> bool:
    kind = _value_kind(question)
    if kind == "price":
        return bool(_PRICE_RE.search(text or ""))
    if kind == "clock":
        return bool(_TIME_RE.search(text or ""))
    return True


def _block_evidence(question: dict, text: str) -> bool:
    """块里有没有"能当答案用"的值（比回答的判定更严一点）。

    票价题要求金额贴着门票/票价/船票这类词，或者明确写"免门票/不收费"。
    裸的"免费"不算——世界之窗那题的块里"门口免费的梅拉日亚小镇"是镇子免费，
    不是门票免费，按裸免费算就会把缺数据误判成有数据。
    """
    kind = _value_kind(question)
    text = text or ""
    tick = r"(门票|票价|船票|索道票|观光票)"
    money = r"(?:¥\s*\d+|\d+(?:\.\d+)?\s*元)"
    openw = r"(开放|开馆|开桥|闭馆|闭桥|营业|售票)"
    if kind == "price":
        # 金额要贴着门票/票价这类词：世界之窗那块是酒店"¥35 起"和"门票"分开写的，
        # 同一块里各出现一次不算票价依据
        if re.search(rf"{money}[^。；\n]{{0,12}}{tick}|{tick}[^。；\n]{{0,12}}{money}", text):
            return True
        if re.search(r"免门票|不收费|(?<![\d.])0\s*元", text):
            return True
        return bool(re.search(rf"免费[^。；\n]{{0,12}}{tick}|{tick}[^。；\n]{{0,12}}免费", text))
    if kind == "clock":
        # 时刻要贴着开放/开馆/闭馆这类说法：灯光秀 20:00 不等于开放时间
        return bool(re.search(
            rf"{_TIME_RE.pattern}[^。；\n]{{0,12}}{openw}|{openw}[^。；\n]{{0,12}}{_TIME_RE.pattern}",
            text))
    return True


def _is_refusal(text: str) -> bool:
    """只看开头第一句：真拒答都开门见山，边界说明写在后面不算拒答。

    第 14 题给了"110 路公交"、第二句才补"资料中未提供其他线路"，按全文或前 100
    字匹配都会把答对的判成答错，所以只扫第一句（按句末标点切）。
    """
    head = re.split(r"[。！？!?\n]", (text or "").strip(), maxsplit=1)[0]
    return bool(_REFUSAL_RE.search(head[:120]))


def answer_has_value(question: dict, answer: str) -> bool:
    """回答里有没有真答案值。拒答关先过，再过 gold 关。"""
    if _is_refusal(answer):
        return False
    kind = E._question_kind(question)
    if kind == "compare":
        got = _spot_names_in(answer)
        return all(s in got for s in question.get("spots", []))
    if kind == "city":
        city_spots = E._CITY_SPOTS.get(question.get("city_scope", ""), set())
        got = _spot_names_in(answer) & city_spots
        return len(got) >= question.get("min_spots", 2)
    return (any(g in (answer or "") for g in question.get("gold", []))
            and _has_value_shape(question, answer))


def chunk_covers(question: dict, chunks: list) -> bool:
    """检索到的这些块合起来，够不够回答这道题（块里到底有没有答案值）。"""
    kind = E._question_kind(question)
    if kind == "compare":
        got = {E._get(c, "spot") for c in chunks}
        return all(s in got for s in question.get("spots", []))
    if kind == "city":
        city_spots = E._CITY_SPOTS.get(question.get("city_scope", ""), set())
        got = {E._get(c, "spot") for c in chunks} & city_spots
        return len(got) >= question.get("min_spots", 2)
    # 票价/时间题：块里得真有贴近门票的金额/时间/免门票，光有"开放时间"四个字不算
    for c in chunks:
        if E._get(c, "spot") != question["spot"]:
            continue
        text = E._get(c, "text")
        if (any(g in text for g in question.get("gold", []))
                and _block_evidence(question, text)):
            return True
    return False


def _ctx_text(chunks: list) -> str:
    return "\n".join(E._get(c, "text") for c in chunks)


def classify(question: dict, chunks: list, answer: str,
             top3_hit: bool, error: str) -> tuple[str, str]:
    """返回 (分类, 细分原因)。顺序见模块 docstring，改顺序等于改口径。

    拒答本身一律不算答对。但责任要分清：模型只看得见喂进去的前 3 块，前 3 块
    里就有答案值却还说"没查到"，那是生成端的事（生成失误）；前 3 块里没有，
    才记库缺数据（库里到底有没有，detail_for 再回查一次区分"没召回"和"真缺"）。
    """
    if not top3_hit:
        return CAT_MISS, ""
    if error:
        return CAT_LLM_ERROR, ""
    covers = chunk_covers(question, chunks)
    if _is_refusal(answer):
        # 只有票价/开放时间这种"能对着关键词验一遍"的题，才敢说是模型没答出来。
        # 住哪儿、怎么去、路线这类题，块里出现"住宿""骑行"不等于给了具体建议，
        # 拿关键词断定"块里有值"会把内容缺口错记成生成失误。
        if covers and _value_kind(question):
            return CAT_GEN_ERROR, DIAG_REFUSED
        return CAT_KB_MISSING, DIAG_REFUSED
    if answer_has_value(question, answer):
        return CAT_CORRECT, ""
    if not covers:
        return CAT_KB_MISSING, DIAG_NO_VALUE
    ans_vals = _values(answer)
    ctx_vals = _values(_ctx_text(chunks))
    if not ans_vals:
        return CAT_GEN_ERROR, DIAG_OMITTED
    if ans_vals - ctx_vals:
        return CAT_GEN_ERROR, DIAG_FABRICATED
    return CAT_WRONG, DIAG_OFF_TARGET


def _load_docs() -> list[dict]:
    from gdt import rag_kb as R
    if not R.DOCS_PATH.exists():
        return []
    return [json.loads(ln) for ln in
            R.DOCS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]


def kb_value_stats(question: dict, docs: list[dict] | None = None) -> tuple[int, int] | None:
    """库内这个景点一共几块、其中几块真含答案值。

    "前 3 块没含答案值"有两种完全不同的原因：库里就没有（数据缺口，要补抓），
    或者库里有但没排进前 3（召回问题，补抓没用）。不查这一下就会把后者写成
    前者，结论是错的——七星岩就是库里 13 块写了价格、top3 一块没进。
    """
    if E._question_kind(question) != "spot":
        return None
    docs = _load_docs() if docs is None else docs
    rows = [d for d in docs if d.get("spot") == question["spot"]]
    gold = question.get("gold", [])
    if _value_kind(question):
        n_value = sum(1 for d in rows
                      if any(g in d.get("text", "") for g in gold)
                      and _block_evidence(question, d.get("text", "")))
    else:
        n_value = sum(1 for d in rows if any(g in d.get("text", "") for g in gold))
    return len(rows), n_value


def detail_for(question: dict, category: str, diagnosis: str,
               docs: list[dict] | None = None) -> str:
    """答错题的证据补充：库内到底有没有这个答案值。"""
    if category != CAT_KB_MISSING or not diagnosis:
        return ""
    stats = kb_value_stats(question, docs)
    if not stats:
        return "比较/城市题不做库内核查"
    total, with_value = stats
    if diagnosis == DIAG_REFUSED:
        if with_value:
            return (f"回答是拒答句；库内{question['spot']}共 {total} 块，"
                    f"其中 {with_value} 块写到了答案值，但都没进前 3 块——"
                    f"是没召回，不是缺数据")
        return (f"回答是拒答句；库内{question['spot']}共 {total} 块，"
                f"没有一块写到答案值——确实缺内容，需补抓")
    if with_value:
        return (f"前 3 块没含答案值；库内{question['spot']}共 {total} 块，"
                f"其中 {with_value} 块写到了答案值——是没召回，不是缺数据")
    return (f"前 3 块没含答案值；库内{question['spot']}共 {total} 块，"
            f"没有一块写到答案值——数据缺口，需补抓")


def _context(chunks: list) -> str:
    return "\n\n".join(
        f"[{i + 1}] 《{c.title}》({c.platform}·{c.spot})\n{c.text[:CTX_CHARS]}"
        for i, c in enumerate(chunks))


def ask_llm(llm, question: str, ctx: str) -> tuple[str, str]:
    """返回 (回答, 错误原因)。失败不抛，交给上层记进 JSON。"""
    if llm is None or not getattr(llm, "available", False):
        return "", "LLM 未配置（缺 API key）"
    try:
        msg = llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"问题：{question}\n\n资料：\n{ctx}"}],
                       temperature=0.2, timeout=90, retries=2)
    except Exception as exc:                       # 网络/限流/内容风控都归这里
        return "", f"{type(exc).__name__}: {str(exc)[:200]}"
    ans = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
    if not ans:
        return "", "LLM 返回空回答（可能被风控拦截）"
    return ans, ""


def run_one(question: dict, query=None, llm=None, top_k: int = 3) -> dict:
    query = query or (lambda q: kb_query(q, top_k=top_k))
    t0 = time.perf_counter()
    chunks = list(query(question["q"]) or [])
    retrieve_s = time.perf_counter() - t0

    tops = [E.chunk_result(c, question) for c in chunks[:top_k]]
    top1_hit, top3_hit = E._row_hits(question, tops)

    t1 = time.perf_counter()
    # 检索为空就不必调模型（kb_answer 同样直接降级），省一次调用也省得把
    # "没素材"错记成"模型失败"。
    used = chunks[:top_k]
    answer, error = ask_llm(llm, question["q"], _context(used)) if used else ("", "")
    gen_s = time.perf_counter() - t1

    category, diagnosis = classify(question, used, answer, bool(top3_hit), error)
    return {
        "id": question["id"], "group": E._question_group(question),
        "kind": E._question_kind(question), "city": question.get("city", ""),
        "type": question.get("type", ""), "q": question["q"],
        "gold": question.get("gold", []),
        "answerable": question.get("answerable", True),
        "top1_hit": bool(top1_hit), "top3_hit": bool(top3_hit),
        "elapsed_s": round(retrieve_s + gen_s, 3),
        "retrieve_s": round(retrieve_s, 3), "gen_s": round(gen_s, 3),
        "top3": tops,
        "answer": answer, "llm_error": error,
        "category": category,
        "diagnosis": diagnosis,
        "diagnosis_detail": detail_for(question, category, diagnosis) if diagnosis else "",
        "diagnosis_auto": category in WRONG_CATS,
    }


def run(questions: list[dict], query=None, llm=None, top_k: int = 3,
        limit: int | None = None) -> list[dict]:
    rows = []
    for q in questions[:limit] if limit else questions:
        rows.append(run_one(q, query=query, llm=llm, top_k=top_k))
    return rows


def _sum_block(rows: list[dict]) -> dict:
    """一组题的统计；正确率只在判过的题里算，LLM 失败单列不进分母。"""
    answerable = [r for r in rows if r.get("answerable", True)]
    judged = [r for r in answerable if r["category"] != CAT_LLM_ERROR]
    n = len(judged) or 1
    counts = {c: 0 for c in (CAT_CORRECT, CAT_KB_MISSING, CAT_GEN_ERROR, CAT_WRONG,
                             CAT_MISS, CAT_LLM_ERROR)}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    diags: dict[str, int] = {}
    for r in rows:
        if r["category"] in WRONG_CATS:
            d = r.get("diagnosis") or ""
            diags[d] = diags.get(d, 0) + 1
    groups: dict[str, dict] = {}
    for r in answerable:
        g = groups.setdefault(r["group"], {
            "total": 0, "judged": 0, "top3_hits": 0,
            CAT_CORRECT: 0, CAT_KB_MISSING: 0, CAT_GEN_ERROR: 0,
            CAT_WRONG: 0, CAT_MISS: 0, CAT_LLM_ERROR: 0})
        g["total"] += 1
        g[r["category"]] = g.get(r["category"], 0) + 1
        g["top3_hits"] += 1 if r["top3_hit"] else 0
        if r["category"] != CAT_LLM_ERROR:
            g["judged"] += 1
    for g in groups.values():
        k = g["judged"] or 1
        g["correct_rate"] = round(g[CAT_CORRECT] / k, 4)
        g["retrieval_top3_rate"] = round(g["top3_hits"] / (g["total"] or 1), 4)
    times = [r["elapsed_s"] for r in answerable]
    return {
        "total": len(rows), "answerable": len(answerable),
        "judged": len(judged), "llm_errors": counts[CAT_LLM_ERROR],
        "correct": counts[CAT_CORRECT], "correct_rate": round(counts[CAT_CORRECT] / n, 4),
        "kb_missing": counts[CAT_KB_MISSING],
        "gen_error": counts[CAT_GEN_ERROR],
        "wrong_answer": counts[CAT_WRONG],
        "retrieval_miss": counts[CAT_MISS],
        "wrong_total": (counts[CAT_KB_MISSING] + counts[CAT_GEN_ERROR]
                        + counts[CAT_WRONG]),
        "retrieval_top3_hits": sum(1 for r in answerable if r["top3_hit"]),
        "retrieval_top3_rate": round(sum(1 for r in answerable if r["top3_hit"])
                                     / (len(answerable) or 1), 4),
        "diagnosis": diags,
        "mean_s": round(statistics.fmean(times), 3) if times else 0.0,
        "groups": groups,
        "wrong_ids": [r["id"] for r in rows if r["category"] in WRONG_CATS],
        "miss_ids": [r["id"] for r in rows if r["category"] == CAT_MISS],
        "error_ids": [r["id"] for r in rows if r["category"] == CAT_LLM_ERROR],
    }


def summarize(rows: list[dict]) -> dict:
    """RAG 主指标只算攻略类；票价类（时效信息）单独成块，不进 RAG 分母。

    顶层所有字段都是攻略类的（答案正确/库缺数据/生成失误/真答错/检索未命中/
    LLM失败、分组、检索 top3）；price_questions 是票价类走 RAG 时的样子，仅供参考——
    票价本该由实时联网链路回答（scripts/live_price_eval.py）。
    """
    rag_rows = [r for r in rows if not E.is_price_question(r)]
    price_rows = [r for r in rows if E.is_price_question(r)]
    out = _sum_block(rag_rows)
    out["scope"] = "RAG 攻略类（票价类已移出分母，走实时联网链路）"
    out["rag_ids"] = [r["id"] for r in rag_rows]
    pq = _sum_block(price_rows)
    pq["ids"] = [r["id"] for r in price_rows]
    out["price_questions"] = pq
    return out


_MARK = {CAT_CORRECT: "✅", CAT_KB_MISSING: "📕", CAT_GEN_ERROR: "🛠",
         CAT_WRONG: "⚠️", CAT_MISS: "❌", CAT_LLM_ERROR: "💥"}


def _print_human(rows: list[dict], s: dict) -> None:
    for r in rows:
        tag = "【票价类·移出RAG分母】" if E.is_price_question(r) else ""
        print(f"\n[{r['id']:02d}]（{r['group']}）{r['q']}  "
              f"检索{'中' if r['top3_hit'] else '未中'} / {r['elapsed_s']:.1f}s  "
              f"{_MARK.get(r['category'], '?')} {r['category']}{tag}")
        if r["llm_error"]:
            print(f"   错误：{r['llm_error']}")
        elif r["answer"]:
            print(f"   回答：{r['answer'][:160].replace(chr(10), ' ')}")
        if r["diagnosis"]:
            print(f"   原因（自动初判）：{r['diagnosis']}")
        if r["diagnosis_detail"]:
            print(f"   库内核查：{r['diagnosis_detail']}")
    pq = s.get("price_questions")
    print(f"\n端到端（RAG 攻略类）：{s['correct']}/{s['judged']} 答对（{s['correct_rate'] * 100:.1f}%），"
          f"判错 {s['wrong_total']}（库缺数据 {s['kb_missing']} / 生成失误 {s['gen_error']}"
          f" / 真答错 {s['wrong_answer']}），检索未命中 {s['retrieval_miss']}，"
          f"LLM 失败 {s['llm_errors']}")
    print(f"检索侧 top3 命中 {s['retrieval_top3_hits']}/{s['answerable']}"
          f"（{s['retrieval_top3_rate'] * 100:.1f}%）——端到端与它的差就是生成段丢的")
    if s["diagnosis"]:
        print("细分原因：" + "，".join(f"{k} {v} 道" for k, v in s["diagnosis"].items()))
    print("分组（RAG 攻略类，各组自己算，不混算平均）：")
    for g, d in s["groups"].items():
        print(f"  {g}：{d[CAT_CORRECT]}/{d['judged']} 答对（{d['correct_rate'] * 100:.1f}%），"
              f"库缺 {d[CAT_KB_MISSING]} / 生成失误 {d[CAT_GEN_ERROR]} / 真答错 {d[CAT_WRONG]}"
              f"，检索未中 {d[CAT_MISS]}，LLM 失败 {d[CAT_LLM_ERROR]}")
    if pq:
        print(f"票价类（移出 RAG 分母，本应由实时联网链路回答——见 scripts/live_price_eval.py）："
              f"{pq['answerable']} 题 {pq.get('ids')}；用 RAG 答时 {pq['correct']}/{pq['judged']}"
              f" 正确、库缺 {pq['kb_missing']}、生成失误 {pq['gen_error']}、"
              f"真答错 {pq['wrong_answer']}、检索未中 {pq['retrieval_miss']}（仅参考）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="端到端评测（检索 → LLM → 判答案）")
    ap.add_argument("--json", action="store_true", help="stdout 只输出 JSON")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 = 全部）")
    ap.add_argument("--top", type=int, default=3, help="检索取前 N 块（默认 3）")
    ap.add_argument("--out", default=str(OUT_PATH), help="结果 JSON 路径")
    ap.add_argument("--no-save", action="store_true", help="不写结果文件")
    args = ap.parse_args(argv)

    llm = get_llm()
    if not llm.available and not args.json:
        print("⚠️ 没有 LLM API key，全部题都会记成 LLM 失败——这不是模型答错。")

    rows = run(QUESTIONS, llm=llm, top_k=max(args.top, 3), limit=args.limit or None)
    summary = summarize(rows)
    payload = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "model": getattr(llm, "model", ""), "summary": summary, "questions": rows}

    if not args.no_save:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_human(rows, summary)
        if not args.no_save:
            print(f"\n明细已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())