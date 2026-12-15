"""Extract text once and cache it: digital text layers and OCR under each preprocessing variant."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import pymupdf  # noqa: E402

from doculens.clean import clean_text  # noqa: E402
from doculens.ocr import ocr_page  # noqa: E402
from doculens.preprocess import PreprocessConfig  # noqa: E402

VARIANTS: dict[str, PreprocessConfig | None] = {
    "none": None,
    "deskew": PreprocessConfig(invert_dark=False, denoise=False, flatten_light=False),
    "deskew+denoise": PreprocessConfig(invert_dark=False, flatten_light=False),
    "deskew+denoise+flatten": PreprocessConfig(invert_dark=False),
    "default": PreprocessConfig(),
    "default+otsu": PreprocessConfig(binarize=True),
    "default+adaptive": PreprocessConfig(binarize=True, binarize_method="adaptive"),
    "default+upscale": PreprocessConfig(upscale=True),
}


def _ocr(args):
    variant, path = args
    cfg = VARIANTS[variant]
    t0 = time.perf_counter()
    doc = pymupdf.open(path)
    texts, confs, info = [], [], {}
    for page in doc:
        r = ocr_page(page, use_preprocessing=cfg is not None, cfg=cfg)
        texts.append(r.text)
        confs.append(r.mean_confidence)
        info = r.info
    return {
        "doc_id": Path(path).stem,
        "variant": variant,
        "text": clean_text("\n".join(texts)),
        "ocr_confidence": round(sum(confs) / len(confs), 2),
        "info": info,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--variants", nargs="+", default=["default"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root = Path("data") / args.split

    with open(root / "text_digital.jsonl", "w") as fh:
        for pdf in sorted((root / "digital").glob("*.pdf")):
            t0 = time.perf_counter()
            text = clean_text("\n".join(p.get_text("text", sort=True) for p in pymupdf.open(pdf)))
            fh.write(json.dumps({"doc_id": pdf.stem, "variant": "digital", "text": text,
                                 "seconds": round(time.perf_counter() - t0, 4)}, ensure_ascii=False) + "\n")

    scans = sorted((root / "scanned").glob("*.pdf"))
    for variant in args.variants:
        with ProcessPoolExecutor(args.workers) as ex, open(root / f"ocr_{variant}.jsonl", "w") as fh:
            for row in ex.map(_ocr, [(variant, str(p)) for p in scans]):
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{args.split} {variant}: {len(scans)} pages")


if __name__ == "__main__":
    main()
