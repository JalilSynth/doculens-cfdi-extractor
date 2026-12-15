"""Compare preprocessing settings on the dev split only (never on eval)."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import pymupdf  # noqa: E402

from doculens.clean import clean_text  # noqa: E402
from doculens.evaluate import cer, score  # noqa: E402
from doculens.extract import regex_candidates, resolve  # noqa: E402
from doculens.ocr import ocr_page  # noqa: E402
from doculens.preprocess import PreprocessConfig  # noqa: E402

CONFIGS = {
    "none": None,
    "deskew": PreprocessConfig(invert_dark=False, denoise=False, flatten_light=False),
    "deskew+denoise": PreprocessConfig(invert_dark=False, flatten_light=False),
    "deskew+denoise+flatten": PreprocessConfig(invert_dark=False),
    "default": PreprocessConfig(),
    "default+otsu": PreprocessConfig(binarize=True),
    "default+adaptive": PreprocessConfig(binarize=True, binarize_method="adaptive"),
    "default+upscale": PreprocessConfig(upscale=True),
    "default+nlm5": PreprocessConfig(denoise_strength=5),
}


def run(args):
    name, path, ref = args
    cfg = CONFIGS[name]
    page = pymupdf.open(path)[0]
    r = ocr_page(page, use_preprocessing=cfg is not None, cfg=cfg)
    text = clean_text(r.text)
    fields, _, _ = resolve(regex_candidates(text), None, primary_name="regex")
    return name, Path(path).stem, cer(text, ref), fields.model_dump()


def main(split: str = "dev") -> None:
    root = Path("data") / split
    labels = {json.loads(line)["doc_id"]: json.loads(line) for line in open(root / "labels.jsonl")}
    refs = {d: clean_text(pymupdf.open(root / "digital" / f"{d}.pdf")[0].get_text("text", sort=True)) for d in labels}
    jobs = [(n, str(root / "scanned" / f"{d}.pdf"), refs[d]) for n in CONFIGS for d in labels
            if (root / "scanned" / f"{d}.pdf").exists()]
    res: dict = {}
    with ProcessPoolExecutor(4) as ex:
        for name, doc, c, f in ex.map(run, jobs):
            res.setdefault(name, []).append((doc, c, f))
    for name, rows in res.items():
        preds = [f for _, _, f in rows]
        golds = [labels[d] for d, _, _ in rows]
        s = score(preds, golds)["_summary"]
        print(f"{name:26s} CER={sum(c for _, c, _ in rows) / len(rows):.4f} macroF1={s['macro_f1']:.3f} "
              f"exact={s['doc_exact_match']:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
