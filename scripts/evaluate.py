"""Evaluate every method on the held out eval split and write results/metrics.json and figures.

Reads the cached texts from scripts/cache_text.py, so OCR is not repeated.
With --latency it also times the full pipeline (PDF bytes to JSON) per document.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from doculens.evaluate import cer, score
from doculens.extract import FIELDS
from doculens.pipeline import extract_pdf, extract_text

METHODS = ["regex", "ner", "hybrid"]
VARIANT_ORDER = ["none", "deskew", "deskew+denoise", "deskew+denoise+flatten", "default", "default+otsu",
                 "default+adaptive", "default+upscale"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def run(rows: list[dict], labels: dict, method: str) -> tuple[list[dict], list[dict], float]:
    preds, golds = [], []
    t0 = time.perf_counter()
    for r in rows:
        fields, _, _ = extract_text(r["text"], method)
        preds.append(fields.model_dump())
        golds.append(labels[r["doc_id"]])
    return preds, golds, (time.perf_counter() - t0) * 1000 / max(len(rows), 1)


def subset(preds, golds, keep) -> dict:
    idx = [i for i, g in enumerate(golds) if keep(g)]
    return score([preds[i] for i in idx], [golds[i] for i in idx])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/eval")
    ap.add_argument("--out", default="results")
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = {r["doc_id"]: r for r in load_jsonl(root / "labels.jsonl")}
    severity = {r["doc_id"]: r["severity"] for r in load_jsonl(root / "scan_meta.jsonl")}
    digital = load_jsonl(root / "text_digital.jsonl")
    digital_by_id = {r["doc_id"]: r["text"] for r in digital}

    results: dict = {"n_invoices": len(labels), "methods": {}, "ablation": {}, "by_severity": {}}

    sets = {"digital": digital, "scanned": load_jsonl(root / "ocr_default.jsonl")}
    for kind, rows in sets.items():
        for method in METHODS:
            preds, golds, ms = run(rows, labels, method)
            results["methods"][f"{kind}/{method}"] = {
                "all": score(preds, golds),
                "seen_layouts_A_D": subset(preds, golds, lambda g: g["layout"] != "E")["_summary"],
                "held_out_layout_E": subset(preds, golds, lambda g: g["layout"] == "E")["_summary"],
                "extract_ms_per_doc": round(ms, 1),
            }
            if kind == "scanned" and method == "hybrid":
                cut = sorted(severity.values())
                lo, hi = cut[len(cut) // 3], cut[2 * len(cut) // 3]
                buckets = {"low": lambda g, lo=lo: severity[g["doc_id"]] < lo,
                           "medium": lambda g, lo=lo, hi=hi: lo <= severity[g["doc_id"]] < hi,
                           "high": lambda g, hi=hi: severity[g["doc_id"]] >= hi}
                results["by_severity"] = {k: subset(preds, golds, f)["_summary"] for k, f in buckets.items()}
                results["by_severity"]["thresholds"] = [lo, hi]

    for variant in VARIANT_ORDER:
        path = root / f"ocr_{variant}.jsonl"
        if not path.exists():
            continue
        rows = load_jsonl(path)
        preds, golds, _ = run(rows, labels, "hybrid")
        s = score(preds, golds)
        results["ablation"][variant] = {
            "cer": round(statistics.mean(cer(r["text"], digital_by_id[r["doc_id"]]) for r in rows), 4),
            "ocr_confidence": round(statistics.mean(r["ocr_confidence"] for r in rows), 2),
            "ocr_seconds_per_page": round(statistics.mean(r["seconds"] for r in rows), 2),
            "hybrid_macro_f1": s["_summary"]["macro_f1"],
            "hybrid_doc_exact_match": s["_summary"]["doc_exact_match"],
            "field_f1": {k: s[k]["f1"] for k in FIELDS + ["conceptos"]},
        }

    if args.latency:
        lat: dict = {"digital": [], "scanned": []}
        for kind in lat:
            for pdf in sorted((root / kind).glob("*.pdf")):
                t0 = time.perf_counter()
                extract_pdf(pdf, method="hybrid")
                lat[kind].append((time.perf_counter() - t0) * 1000)
        results["latency_ms_end_to_end"] = {
            k: {"median": round(statistics.median(v), 1), "p90": round(sorted(v)[int(0.9 * (len(v) - 1))], 1)}
            for k, v in lat.items()
        }

    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print_summary(results)
    make_figures(results, out)


def print_summary(r: dict) -> None:
    for key, v in r["methods"].items():
        a = v["all"]
        print(f"{key:18s} macroF1={a['_summary']['macro_f1']:.3f} exact={a['_summary']['doc_exact_match']:.3f} "
              f"E={v['held_out_layout_E']['macro_f1']:.3f} " + " ".join(f"{k}={a[k]['f1']:.2f}" for k in FIELDS + ["conceptos"]))
    for k, v in r["ablation"].items():
        print(f"ablation {k:24s} CER={v['cer']:.3f} F1={v['hybrid_macro_f1']:.3f} exact={v['hybrid_doc_exact_match']:.3f} "
              f"t={v['ocr_seconds_per_page']}s")
    print("by severity", r["by_severity"])
    if "latency_ms_end_to_end" in r:
        print("latency", r["latency_ms_end_to_end"])


def make_figures(r: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, text, muted, grid = "#191919", "#efefef", "#9c9c9c", "#333333"
    series = ["#338ced", "#e76624", "#00a888"]
    plt.rcParams.update({"font.size": 10, "text.color": text, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": text, "axes.edgecolor": grid, "figure.facecolor": surface,
                         "axes.facecolor": surface, "savefig.facecolor": surface})

    variants = list(r["ablation"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title, fmt in ((axes[0], "cer", "Character error rate (lower is better)", "{:.3f}"),
                                (axes[1], "hybrid_macro_f1", "Field macro F1, hybrid extractor", "{:.3f}")):
        vals = [r["ablation"][v][key] for v in variants]
        colors = [series[0] if v == "default" else "#4a5a70" for v in variants]
        ax.barh(range(len(variants)), vals, color=colors, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.01, i, fmt.format(v), va="center", fontsize=9, color=text)
        ax.set_title(title, loc="left", fontsize=11, color=text)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.grid(axis="x", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(variants)), variants)
    axes[0].invert_yaxis()
    fig.suptitle("OpenCV preprocessing ablation on 40 scanned eval invoices (Tesseract 5, spa)",
                 x=0.01, ha="left", fontsize=12, color=text)
    fig.tight_layout()
    fig.savefig(out / "preprocessing_ablation.png", dpi=160)
    plt.close(fig)

    fields = FIELDS + ["conceptos"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = 0.26
    for j, m in enumerate(METHODS):
        vals = [r["methods"][f"scanned/{m}"]["all"][f]["f1"] for f in fields]
        ax.bar([i + (j - 1) * width for i in range(len(fields))], vals, width=width - 0.03, color=series[j], label=m)
    ax.set_xticks(range(len(fields)), fields)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.grid(axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("F1 per field on 40 scanned eval invoices", loc="left", fontsize=12, color=text, pad=28)
    fig.tight_layout()
    fig.savefig(out / "f1_per_field_scanned.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
