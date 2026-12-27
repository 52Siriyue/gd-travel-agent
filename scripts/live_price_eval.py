# 离线评测脚本：11 道实时票价题联网抽价评测
"""实时票价链路评测：原 36 题里的 11 道票价题（时效信息）改走实时联网，看能不能拿到价。

票价不进 RAG 知识库（库只收攻略：开放时间/交通/路线/玩法/避坑/季节/住宿），
由 gdt.booking.fetch_live_price 实时联网查；本脚本只量这条链路：
  1) 有没有拿到一个可信的参考价（含"免门票"= 0 元）；
  2) 来源描述（平台/标题/链接）有没有一起带回来，方便用户核对；
  3) 单题耗时。拿不到价返回 None 也算如实记录，不拿库里的旧价充数。

用法：
  python scripts/live_price_eval.py              # 跑 11 题，打印明细并写 JSON
  python scripts/live_price_eval.py --json       # stdout 只输出 JSON
  python scripts/live_price_eval.py --no-save    # 不写文件
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdt.booking import fetch_live_price  # noqa: E402
from gdt.data_spots import match_spot  # noqa: E402

OUT_PATH = ROOT / "kb" / "live_price_eval.json"


def _load_kb_eval():
    p = ROOT / "scripts" / "kb_eval.py"
    spec = importlib.util.spec_from_file_location("kb_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load_kb_eval()
PRICE_QUESTIONS = [q for q in E.QUESTIONS if E.is_price_question(q)]


def run_one(question: dict, fetcher=None) -> dict:
    fetcher = fetcher or fetch_live_price
    m, _ = match_spot(question["spot"])
    name = m.name if m else question["spot"]
    t0 = time.perf_counter()
    try:
        price, src = fetcher(name, question.get("q", ""))
        err = ""
    except Exception as exc:                     # 单题异常不中断整轮，如实记
        price, src, err = None, "", f"{type(exc).__name__}: {exc}"[:200]
    return {"id": question["id"], "group": question.get("group", "点名"),
            "q": question["q"], "spot": name,
            "price": price, "source": src, "error": err,
            "ok": price is not None,
            "elapsed_s": round(time.perf_counter() - t0, 2)}


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    ok = sum(1 for r in rows if r.get("ok"))
    ts = [r["elapsed_s"] for r in rows]
    return {"total": len(rows), "ok": ok, "hit_rate": round(ok / n, 4),
            "miss_ids": [r["id"] for r in rows if not r.get("ok")],
            "error_ids": [r["id"] for r in rows if r.get("error")],
            "mean_s": round(statistics.fmean(ts), 2) if ts else 0.0,
            "median_s": round(statistics.median(ts), 2) if ts else 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="实时票价链路评测（不走 RAG）")
    ap.add_argument("--json", action="store_true", help="stdout 只输出 JSON")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    rows = [run_one(q) for q in PRICE_QUESTIONS]
    summary = summarize(rows)
    payload = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "scope": "实时联网票价链路（RAG 不承担票价，11 题单列）",
               "summary": summary, "questions": rows}
    if not args.no_save:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    for r in rows:
        got = f"¥{r['price']:g}" if r.get("price") is not None else "没拿到"
        print(f"[{r['id']:02d}] {r['q']} → {r['spot']}：{got}  ({r['elapsed_s']}s)"
              + (f"  ⚠ {r['error']}" if r["error"] else ""))
        if r["source"]:
            print(f"     来源：{r['source'][:140]}")
    print(f"\n实时链路：{summary['ok']}/{summary['total']} 拿到价"
          f"（{summary['hit_rate'] * 100:.1f}%），平均 {summary['mean_s']}s，"
          f"中位 {summary['median_s']}s；没拿到：{summary['miss_ids'] or '无'}")
    if not args.no_save:
        print(f"明细已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())