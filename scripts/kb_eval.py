# 离线评测脚本：36 题知识库检索命中评测
"""知识库检索离线评测：36 个真实问题 + 人工 gold 关键词，结果可重复。

口径修正：36 题里 25 道是攻略类（开放时间/交通/路线/玩法/避坑/季节/
住宿），才是 RAG 的主指标；另 11 道票价题（type=门票价格 或问句带多少钱/票价）属
时效信息，移出 RAG 分母、单独列出，归实时联网链路（scripts/live_price_eval.py）。

判定不经过模型：一条检索结果要同时满足
  1) 命中块属于这道题该问的景点（spot 完全一致）；
  2) 块正文里出现至少一个 gold 关键词（人工按题型写：门票题写"元/票价/门票"，
     开放时间题写"开放时间/9:00/17:00"……）。
两条都满足才算命中，避免"语义差不多"这种没法比较的判断。

用法：
  python scripts/kb_eval.py                 # 跑一遍，打印明细与汇总
  python scripts/kb_eval.py --json          # 机器可读（stdout 只有 JSON）
  python scripts/kb_eval.py --update-baseline   # 把这次结果写成新基线

基线默认 kb/eval_baseline.json：第一次跑自动写入，之后每次跑自动对比，列出
top1/top3 命中情况变好或变差的题号。只比命中，不比耗时（耗时随机器波动）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:        # 允许 python scripts/kb_eval.py 直接跑
    sys.path.insert(0, str(ROOT))

from gdt.data_spots import BY_CITY  # noqa: E402
from gdt.rag_kb import kb_query  # noqa: E402

BASELINE_PATH = ROOT / "kb" / "eval_baseline.json"
GROUPS = ("点名", "别名", "不点名", "比较", "同名干扰")
_CITY_SPOTS = {city: {s.name for s in spots} for city, spots in BY_CITY.items()}

# 评测口径修正：RAG 知识库只承担"攻略类"稳定信息（开放时间/交通/路线/
# 玩法/避坑/最佳季节/住宿区域）。门票价格、船票这类票价是时效信息，归实时联网链路
# （scripts/live_price_eval.py），移出 RAG 主指标的分母。题目和 gold 本身不改，只分组报数。
PRICE_HINTS = ("多少钱", "票价", "价格")


def is_price_question(q: dict) -> bool:
    """这道题是不是"要一个时效价格"：RAG 不管，走实时联网。"""
    if q.get("type") == "门票价格":
        return True
    if any(h in (q.get("q") or "") for h in PRICE_HINTS):
        return True
    return "元" in (q.get("gold") or [])

# id / 城市 / 题型 / 问题 / 期望景点 / 人工 gold 关键词（命中任一即可，但仍要求景点对上）
QUESTIONS: list[dict] = [
    {"id": 1, "city": "广州", "type": "门票价格", "q": "广州塔门票多少钱",
     "spot": "广州塔", "gold": ["元", "票价", "门票"]},
    {"id": 2, "city": "广州", "type": "开放时间", "q": "陈家祠开放时间",
     "spot": "陈家祠", "gold": ["开放时间", "9:00", "17:00", "逢周一"]},
    {"id": 3, "city": "广州", "type": "怎么去", "q": "白云山怎么去",
     "spot": "白云山", "gold": ["地铁", "公交", "云台花园", "索道"]},
    {"id": 4, "city": "深圳", "type": "门票价格", "q": "世界之窗门票价格",
     "spot": "世界之窗", "gold": ["元", "票价", "门票"]},
    {"id": 5, "city": "深圳", "type": "徒步路线", "q": "深圳湾公园骑行路线",
     "spot": "深圳湾公园", "gold": ["骑行", "绿道", "自行车"]},
    {"id": 6, "city": "深圳", "type": "避坑提醒", "q": "大梅沙海滨公园有什么要注意的",
     "spot": "大梅沙海滨公园", "gold": ["预约", "免费", "旺季", "限流"]},
    {"id": 7, "city": "珠海", "type": "怎么去", "q": "情侣路怎么去",
     "spot": "情侣路", "gold": ["公交", "观光", "9路", "步行"]},
    {"id": 8, "city": "珠海", "type": "门票价格", "q": "外伶仃岛船票多少钱",
     "spot": "外伶仃岛", "gold": ["船票", "香洲", "码头", "元"]},
    {"id": 9, "city": "佛山", "type": "开放时间", "q": "佛山祖庙开放时间",
     "spot": "佛山祖庙", "gold": ["开放时间", "8:30", "18:00", "门票"]},
    {"id": 10, "city": "佛山", "type": "徒步路线", "q": "西樵山徒步路线",
     "spot": "西樵山", "gold": ["徒步", "登山", "路线", "步道"]},
    {"id": 11, "city": "佛山", "type": "门票价格", "q": "清晖园门票多少钱",
     "spot": "清晖园", "gold": ["元", "门票", "票价"]},
    {"id": 12, "city": "潮州", "type": "特色小吃", "q": "潮州古城有什么特色小吃",
     "spot": "潮州古城", "gold": ["小吃", "牛肉丸", "粿条", "蚝烙"]},
    {"id": 13, "city": "潮州", "type": "开放时间", "q": "广济桥开放时间",
     "spot": "广济桥", "gold": ["开放时间", "浮桥", "17:00", "灯光"]},
    {"id": 14, "city": "潮州", "type": "怎么去", "q": "韩文公祠怎么去",
     "spot": "韩文公祠", "gold": ["公交", "韩江", "桥东", "步行"]},
    {"id": 15, "city": "韶关", "type": "徒步路线", "q": "丹霞山徒步路线",
     "spot": "丹霞山", "gold": ["徒步", "登山", "路线", "长老峰"]},
    {"id": 16, "city": "韶关", "type": "最佳季节", "q": "南华寺什么时候去最好",
     "spot": "南华寺", "gold": ["秋", "春", "季节", "银杏"]},
    {"id": 17, "city": "惠州", "type": "住哪儿", "q": "巽寮湾住哪儿",
     "spot": "巽寮湾", "gold": ["酒店", "民宿", "住宿"]},
    {"id": 18, "city": "惠州", "type": "怎么去", "q": "罗浮山怎么去",
     "spot": "罗浮山", "gold": ["高铁", "大巴", "自驾", "惠州"]},
    {"id": 19, "city": "肇庆", "type": "门票价格", "q": "七星岩门票价格",
     "spot": "七星岩", "gold": ["元", "门票", "票价"]},
    {"id": 20, "city": "肇庆", "type": "最佳季节", "q": "鼎湖山什么季节去最好",
     "spot": "鼎湖山", "gold": ["秋", "春", "季节", "避暑"]},
    # ---------------- 别名题：只给俗称，看能不能对到正式景点 ----------------
    {"id": 21, "group": "别名", "city": "广州", "type": "门票价格", "q": "小蛮腰门票多少钱",
     "spot": "广州塔", "gold": ["元", "票价", "门票"]},
    {"id": 22, "group": "别名", "city": "广州", "type": "门票价格", "q": "香江野生动物世界门票多少钱",
     "spot": "长隆野生动物世界", "gold": ["元", "票价", "门票"]},
    {"id": 23, "group": "别名", "city": "珠海", "type": "门票价格", "q": "珠海长隆门票多少钱",
     "spot": "珠海长隆海洋王国", "gold": ["元", "票价", "门票"]},
    {"id": 24, "group": "别名", "city": "广州", "type": "怎么去", "q": "白云山风景区怎么去",
     "spot": "白云山", "gold": ["地铁", "公交", "索道", "云台花园"]},
    # ---------------- 不点名题：只说城市，看能不能按城市出多景点 ----------------
    {"id": 25, "group": "不点名", "kind": "city", "city": "广州", "city_scope": "广州",
     "type": "城市聚合", "q": "带小孩去广州玩哪几个地方", "min_spots": 2, "gold": []},
    {"id": 26, "group": "不点名", "kind": "city", "city": "深圳", "city_scope": "深圳",
     "type": "城市聚合", "q": "深圳有哪些适合看海的地方", "min_spots": 2, "gold": []},
    {"id": 27, "group": "不点名", "kind": "city", "city": "佛山", "city_scope": "佛山",
     "type": "城市聚合", "q": "佛山一日游去哪里", "min_spots": 2, "gold": []},
    {"id": 28, "group": "不点名", "kind": "city", "city": "珠海", "city_scope": "珠海",
     "type": "城市聚合", "q": "珠海带娃玩什么", "min_spots": 2, "gold": []},
    # ---------------- 比较题：两个景点，top3 必须两边都有 ----------------
    {"id": 29, "group": "比较", "kind": "compare", "city": "广州", "type": "比较",
     "q": "长隆和广州塔哪个先去", "spots": ["长隆野生动物世界", "广州塔"],
     "spot": "长隆野生动物世界", "gold": []},
    {"id": 30, "group": "比较", "kind": "compare", "city": "深圳", "type": "比较",
     "q": "世界之窗和深圳湾公园哪个更值得", "spots": ["世界之窗", "深圳湾公园"],
     "spot": "世界之窗", "gold": []},
    {"id": 31, "group": "比较", "kind": "compare", "city": "韶关", "type": "比较",
     "q": "丹霞山和南华寺两天怎么排", "spots": ["丹霞山", "南华寺"],
     "spot": "丹霞山", "gold": []},
    {"id": 32, "group": "比较", "kind": "compare", "city": "珠海", "type": "比较",
     "q": "珠海长隆海洋王国和情侣路怎么安排", "spots": ["珠海长隆海洋王国", "情侣路"],
     "spot": "珠海长隆海洋王国", "gold": []},
    # ---------------- 同名干扰题：外地也有同名景点，只能出广东这个 ----------------
    {"id": 33, "group": "同名干扰", "city": "广州", "type": "避坑提醒", "q": "白云山看日出要几点起",
     "spot": "白云山", "gold": ["日出", "清晨", "几点", "早上", "索道"]},
    {"id": 34, "group": "同名干扰", "city": "肇庆", "type": "门票价格", "q": "七星岩门票价格",
     "spot": "七星岩", "gold": ["元", "门票", "票价"]},
    {"id": 35, "group": "同名干扰", "city": "韶关", "type": "门票价格", "q": "丹霞山门票多少钱",
     "spot": "丹霞山", "gold": ["元", "门票", "票价"]},
    {"id": 36, "group": "同名干扰", "city": "广州", "type": "门票价格", "q": "白云山索道多少钱",
     "spot": "白云山", "gold": ["索道", "元", "票价"]},
]


def _question_group(q: dict) -> str:
    return q.get("group", "点名")


def _question_kind(q: dict) -> str:
    return q.get("kind", "spot")


def _get(obj, name: str) -> str:
    """兼容 Chunk 对象和 dict（测试里用 dict 造数据）。"""
    if isinstance(obj, dict):
        return str(obj.get(name, "") or "")
    return str(getattr(obj, name, "") or "")


def chunk_result(chunk, question: dict) -> dict:
    """单条结果的展示字段 + 命中判定（按题型各判各的）。

    点名/别名/同名干扰：景点对上且正文含 gold 词；
    比较题：属于被比较的任一景点即可（两边都出现才叫整题命中）；
    不点名题：属于目标城市即可（按城市多景点召回才算整题命中）。
    """
    domain = urlparse(_get(chunk, "url")).netloc.lower()
    text = _get(chunk, "text")
    spot = _get(chunk, "spot")
    kind = _question_kind(question)
    if kind == "compare":
        ok = spot in question.get("spots", [])
    elif kind == "city":
        ok = spot in _CITY_SPOTS.get(question.get("city_scope", ""), set())
    else:
        ok = spot == question["spot"] and any(g in text for g in question["gold"])
    return {"spot": spot, "title": _get(chunk, "title"),
            "domain": domain, "score": getattr(chunk, "score", None)
            if not isinstance(chunk, dict) else chunk.get("score"),
            "hit": bool(ok)}


def _row_hits(question: dict, tops: list[dict]) -> tuple[bool, bool]:
    """整题口径：比较题要两边都有，城市题要同城且不止一个景点。"""
    kind = _question_kind(question)
    if kind == "compare":
        got = {t["spot"] for t in tops}
        top1 = bool(tops) and tops[0]["spot"] in question.get("spots", [])
        return top1, all(s in got for s in question.get("spots", []))
    if kind == "city":
        names = _CITY_SPOTS.get(question.get("city_scope", ""), set())
        spots = [t["spot"] for t in tops]
        top1 = bool(spots) and spots[0] in names
        top3 = (len(spots) >= question.get("min_spots", 2)
                and all(s in names for s in spots)
                and len(set(spots)) >= question.get("min_spots", 2))
        return top1, top3
    return bool(tops and tops[0]["hit"]), any(t["hit"] for t in tops)


def evaluate(questions: list[dict], query=None, top_k: int = 3) -> list[dict]:
    """逐题检索并判命中；query 可注入（测试用），默认走线上 kb_query。"""
    query = query or (lambda q: kb_query(q, top_k=top_k))
    rows: list[dict] = []
    for q in questions:
        t0 = time.perf_counter()
        chunks = list(query(q["q"]) or [])
        elapsed = time.perf_counter() - t0
        tops = [chunk_result(c, q) for c in chunks[:top_k]]
        top1_hit, top3_hit = _row_hits(q, tops)
        rows.append({
            "id": q["id"], "group": _question_group(q), "kind": _question_kind(q),
            "city": q.get("city", ""), "type": q.get("type", ""),
            "q": q["q"], "spot": q.get("spot", ""), "gold": q.get("gold", []),
            "answerable": q.get("answerable", True),
            "no_answer_reason": q.get("no_answer_reason", ""),
            "elapsed_s": round(elapsed, 3),
            "top3": tops,
            "top1_hit": bool(top1_hit),
            "top3_hit": bool(top3_hit),
        })
    return rows


def _group_summary(items: list[dict]) -> dict:
    ans = [r for r in items if r.get("answerable", True)]
    n = len(ans) or 1
    times = [r["elapsed_s"] for r in ans]
    top1 = sum(1 for r in ans if r["top1_hit"])
    top3 = sum(1 for r in ans if r["top3_hit"])
    return {"total": len(items), "answerable": len(ans),
            "top1_hits": top1, "top1_rate": round(top1 / n, 4),
            "top3_hits": top3, "top3_rate": round(top3 / n, 4),
            "mean_s": round(statistics.fmean(times), 3) if times else 0.0,
            "median_s": round(statistics.median(times), 3) if times else 0.0}


def _hit_summary(items: list[dict]) -> dict:
    ans = [r for r in items if r.get("answerable", True)]
    n = len(ans) or 1
    times = [r.get("elapsed_s", 0.0) for r in ans]
    top1 = sum(1 for r in ans if r.get("top1_hit"))
    top3 = sum(1 for r in ans if r.get("top3_hit"))
    return {"total": len(items), "answerable": len(ans),
            "top1_hits": top1, "top1_rate": round(top1 / n, 4),
            "top3_hits": top3, "top3_rate": round(top3 / n, 4),
            "mean_s": round(statistics.fmean(times), 3) if times else 0.0,
            "median_s": round(statistics.median(times), 3) if times else 0.0}


def summarize(rows: list[dict]) -> dict:
    """RAG 主指标只算攻略类；票价类（时效信息）单独成块，不进 RAG 分母。

    顶层 top1/top3/groups 都是攻略类的数；price_questions 只是参考（RAG 本来就
    不该承担票价，这部分看 scripts/live_price_eval.py 的实时链路结果）。
    0 篇的题单列，不拿来凑分母。
    """
    rag_rows = [r for r in rows if not is_price_question(r)]
    price_rows = [r for r in rows if is_price_question(r)]
    skipped = [{"id": r["id"], "q": r.get("q", ""), "reason": r.get("no_answer_reason", "")}
               for r in rag_rows if not r.get("answerable", True)]
    groups: dict[str, list[dict]] = {}
    for r in rag_rows:
        groups.setdefault(r.get("group", "点名"), []).append(r)
    out = _hit_summary(rag_rows)
    out["no_answer"] = skipped
    out["groups"] = {g: _group_summary(items) for g, items in groups.items()}
    out["rag_ids"] = [r["id"] for r in rag_rows]
    out["price_questions"] = {**_hit_summary(price_rows),
                              "ids": [r["id"] for r in price_rows]}
    return out


def compare(baseline: dict | None, rows: list[dict]) -> dict:
    """只比命中：top3 由没命中变命中算提升，反向算回退。题号按 id 排序。

    无答案题（库里 0 篇）不进对比：它本来就不该算命中率。
    """
    if not baseline or not baseline.get("questions"):
        return {"compared": False, "improved": [], "regressed": [],
                "baseline_at": ""}
    old = {int(q["id"]): q for q in baseline["questions"]}
    improved, regressed = [], []
    for r in sorted(rows, key=lambda x: x["id"]):
        if not r.get("answerable", True):
            continue
        prev = old.get(int(r["id"]))
        if not prev or not prev.get("answerable", True):
            continue
        if is_price_question(r) or is_price_question(prev):
            continue        # 票价类已移出 RAG 指标，不参与检索基线对比
        was, now = bool(prev.get("top3_hit")), bool(r["top3_hit"])
        if now and not was:
            improved.append(r["id"])
        elif was and not now:
            regressed.append(r["id"])
    return {"compared": True, "improved": improved, "regressed": regressed,
            "baseline_at": baseline.get("generated_at", "")}


def make_baseline(rows: list[dict]) -> dict:
    return {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total": len(rows), "summary": summarize(rows),
            "questions": [{"id": r["id"], "group": r.get("group", "点名"),
                           "kind": r.get("kind", "spot"),
                           "q": r["q"], "spot": r["spot"],
                           "answerable": r.get("answerable", True),
                           "top1_hit": r["top1_hit"], "top3_hit": r["top3_hit"],
                           "elapsed_s": r["elapsed_s"]} for r in rows]}


def _print_human(rows: list[dict], summary: dict, comp: dict, baseline_path: Path) -> None:
    for r in rows:
        if not r.get("answerable", True):
            mark = "—"      # 库里 0 篇，不计入分母
        elif is_price_question(r):
            mark = "¥（票价·不计RAG）"
        else:
            mark = "✅" if r["top3_hit"] else "❌"
        print(f"\n[{r['id']:02d}]（{r.get('group', '点名')}）{r['q']}"
              f"（{r['city']}·{r['type']}）  {r['elapsed_s']:.2f}s  {mark}")
        for i, t in enumerate(r["top3"], 1):
            flag = "命中" if t["hit"] else "未中"
            print(f"   #{i} {t['spot'] or '-'} | {t['title'][:44] or '-'} | "
                  f"{t['domain'] or '-'} | {t['score']} | {flag}")
        if not r["top3"]:
            print("   （没有检索结果）")
    pq = summary.get("price_questions", {})
    print(f"\n分组汇总（RAG 攻略类 {summary['answerable']}/{summary['total']} 道能答，"
          f"跨组不混算）：")
    for group, g in summary["groups"].items():
        print(f"  {group}：top1 {g['top1_hits']}/{g['answerable']} "
              f"({g['top1_rate'] * 100:.1f}%)，top3 {g['top3_hits']}/{g['answerable']} "
              f"({g['top3_rate'] * 100:.1f}%)，平均 {g['mean_s']:.2f}s，"
              f"中位 {g['median_s']:.2f}s")
    print(f"  RAG 攻略类合计：top1 {summary['top1_hits']}/{summary['answerable']} "
          f"({summary['top1_rate'] * 100:.1f}%)，top3 {summary['top3_hits']}/{summary['answerable']} "
          f"({summary['top3_rate'] * 100:.1f}%)")
    if pq:
        print(f"  票价类（移出 RAG 分母，走实时联网链路，见 scripts/live_price_eval.py）："
              f"{pq.get('answerable', 0)} 题 {pq.get('ids')}，检索参考 top1 "
              f"{pq.get('top1_hits', 0)}/{pq.get('answerable', 0)}、top3 "
              f"{pq.get('top3_hits', 0)}/{pq.get('answerable', 0)}")
    for item in summary["no_answer"]:
        print(f"  不计入分母：[{item['id']:02d}] {item['q']}——{item['reason']}")
    if comp["compared"]:
        print(f"对比基线 {baseline_path}（{comp['baseline_at']}）："
              f"提升 {comp['improved'] or '无'}；回退 {comp['regressed'] or '无'}")
    else:
        print(f"本次未做基线对比（无旧基线或已 --no-compare）：{baseline_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="知识库检索离线评测")
    ap.add_argument("--json", action="store_true", help="stdout 只输出 JSON")
    ap.add_argument("--top", type=int, default=3, help="展示前 N 条（默认 3）")
    ap.add_argument("--baseline", default=str(BASELINE_PATH))
    ap.add_argument("--update-baseline", action="store_true", help="把本次结果写成新基线")
    ap.add_argument("--no-save", action="store_true", help="不写基线文件")
    ap.add_argument("--no-compare", action="store_true", help="不读旧基线做对比")
    args = ap.parse_args(argv)

    rows = evaluate(QUESTIONS, top_k=max(args.top, 3))
    summary = summarize(rows)
    bpath = Path(args.baseline)
    baseline = None
    if bpath.is_file() and not args.no_compare:
        try:
            baseline = json.loads(bpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            baseline = None
    comp = compare(baseline, rows)

    if args.json:
        payload = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "baseline": str(bpath), "comparison": comp,
                   "summary": summary, "questions": rows}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_human(rows, summary, comp, bpath)

    if not args.no_save and (args.update_baseline or baseline is None):
        bpath.parent.mkdir(parents=True, exist_ok=True)
        bpath.write_text(json.dumps(make_baseline(rows), ensure_ascii=False, indent=2),
                         encoding="utf-8")
        if not args.json:
            print(f"基线已写入 {bpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
