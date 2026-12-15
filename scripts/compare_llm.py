"""Compare the classic pipeline with Claude on the same eval texts: F1, latency and cost.

This costs money, so it never runs in CI. Usage:
    pip install -e ".[llm]"
    ant auth login            # or export ANTHROPIC_API_KEY
    python scripts/compare_llm.py --model claude-opus-5-5 --limit 80
Results go to results/llm_comparison.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from doculens.evaluate import score
from doculens.llm import extract_with_claude


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/eval")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--limit", type=int, default=80)
    args = ap.parse_args()
    root = Path(args.root)
    labels = {json.loads(line)["doc_id"]: json.loads(line) for line in open(root / "labels.jsonl")}
    out: dict = {"model": args.model, "effort": args.effort}
    budget = args.limit
    for kind, fname in (("digital", "text_digital.jsonl"), ("scanned", "ocr_default.jsonl")):
        rows = [json.loads(line) for line in open(root / fname)][: max(budget, 0)]
        budget -= len(rows)
        preds, golds, lat, cost = [], [], [], 0.0
        for r in rows:
            res = extract_with_claude(r["text"], model=args.model, effort=args.effort)
            preds.append(res.fields.model_dump() if res.fields else {})
            golds.append(labels[r["doc_id"]])
            lat.append(res.latency_s)
            cost += res.cost_usd
        if rows:
            out[kind] = {"docs": len(rows), "scores": score(preds, golds),
                         "latency_s_median": round(statistics.median(lat), 2),
                         "cost_usd_total": round(cost, 4), "cost_usd_per_doc": round(cost / len(rows), 5)}
            print(kind, out[kind]["scores"]["_summary"], out[kind]["latency_s_median"], out[kind]["cost_usd_per_doc"])
    Path("results").mkdir(exist_ok=True)
    Path("results/llm_comparison.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
