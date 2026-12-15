"""End to end extraction: PDF bytes in, validated JSON out."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from doculens.clean import clean_text
from doculens.detect import page_kind, pdf_kind
from doculens.extract import regex_candidates, resolve
from doculens.ocr import ocr_page
from doculens.preprocess import PreprocessConfig
from doculens.schema import ExtractionResult

METHODS = ("hybrid", "ner", "regex")


@dataclass
class PageText:
    text: str
    source: str
    ocr_confidence: float | None
    info: dict


def read_pdf_text(data: bytes, use_preprocessing: bool = True, cfg: PreprocessConfig | None = None,
                  force_ocr: bool = False) -> tuple[str, str, float | None, dict]:
    doc = pymupdf.open(stream=data, filetype="pdf")
    kind = "scanned" if force_ocr else pdf_kind(doc)
    pages: list[PageText] = []
    for page in doc:
        if not force_ocr and page_kind(page) == "digital":
            pages.append(PageText(page.get_text("text", sort=True), "digital", None, {}))
        else:
            r = ocr_page(page, use_preprocessing=use_preprocessing, cfg=cfg)
            pages.append(PageText(r.text, "scanned", r.mean_confidence, r.info))
    text = clean_text("\n".join(p.text for p in pages))
    confs = [p.ocr_confidence for p in pages if p.ocr_confidence is not None]
    info = pages[0].info if pages else {}
    return text, kind, (round(sum(confs) / len(confs), 1) if confs else None), info


def extract_text(text: str, method: str = "hybrid", model_dir: str | None = None) -> tuple:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    regex = regex_candidates(text)
    if method == "regex":
        return resolve(regex, None, primary_name="regex")
    from doculens.ner import load, ner_candidates

    ner = ner_candidates(text, load(model_dir))
    if method == "ner":
        return resolve(ner, None, primary_name="ner")
    return resolve(ner, regex, primary_name="ner", fallback_name="regex")


def extract_pdf(source: bytes | str | Path, method: str = "hybrid", use_preprocessing: bool = True,
                model_dir: str | None = None) -> ExtractionResult:
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    t0 = time.perf_counter()
    text, kind, conf, info = read_pdf_text(data, use_preprocessing=use_preprocessing)
    t1 = time.perf_counter()
    fields, validation, sources = extract_text(text, method=method, model_dir=model_dir)
    t2 = time.perf_counter()
    warnings = []
    for name in ("rfc_emisor", "rfc_receptor", "uuid", "fecha", "subtotal", "iva", "total"):
        if getattr(fields, name) is None:
            warnings.append(f"{name} not found")
    for name, ok in validation.model_dump().items():
        if ok is False:
            warnings.append(f"validation failed: {name}")
    return ExtractionResult(
        fields=fields,
        validation=validation,
        field_sources=sources,
        source=kind,
        method=method,
        ocr_mean_confidence=conf,
        preprocessing=info if kind != "digital" else {},
        timings_ms={"read": round((t1 - t0) * 1000, 1), "extract": round((t2 - t1) * 1000, 1)},
        warnings=warnings,
    )
