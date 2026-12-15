"""Generate the synthetic train, dev and eval sets.

train: 240 invoices, layouts A to D, digital, plus scanned copies of the first 120.
dev:   20 invoices, layouts A to D, scanned. Used only to tune preprocessing.
eval:  40 invoices, layouts A to E (8 each), every one in digital and scanned form.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from doculens.synth.generate import LAYOUTS, TRAIN_LAYOUTS, generate
from doculens.synth.scan import scan_pdf

SPLITS = {
    "train": dict(n=240, seed=11, layouts=TRAIN_LAYOUTS, prefix="tr", scanned=120),
    "dev": dict(n=20, seed=23, layouts=TRAIN_LAYOUTS, prefix="dv", scanned=20),
    "eval": dict(n=40, seed=2027, layouts=LAYOUTS, prefix="ev", scanned=40),
}


def build(root: Path, split: str) -> None:
    cfg = SPLITS[split]
    out = root / split
    labels = generate(out / "digital", cfg["n"], cfg["seed"], cfg["layouts"], cfg["prefix"])
    (out / "digital" / "labels.jsonl").rename(out / "labels.jsonl")
    rng = random.Random(cfg["seed"] + 1)
    meta = []
    for row in labels[: cfg["scanned"]]:
        src = out / "digital" / f"{row['doc_id']}.pdf"
        sev = scan_pdf(src, out / "scanned" / f"{row['doc_id']}.pdf", rng)
        meta.append({"doc_id": row["doc_id"], "severity": round(sev, 3)})
    with open(out / "scan_meta.jsonl", "w") as fh:
        for m in meta:
            fh.write(json.dumps(m) + "\n")
    print(f"{split}: {len(labels)} digital, {len(meta)} scanned")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()
    for s in args.splits:
        build(Path(args.root), s)
