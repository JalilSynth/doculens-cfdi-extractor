"""Field level precision, recall and F1, plus character error rate for OCR."""

from __future__ import annotations

import re
from decimal import Decimal

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from doculens.extract import FIELDS, normalize_desc

CONCEPT_DESC_MIN_SIMILARITY = 90


def _norm(name: str, value) -> str | None:
    if value in (None, ""):
        return None
    if name in ("subtotal", "iva", "total"):
        return str(Decimal(str(value)).quantize(Decimal("0.01")))
    return str(value).strip().upper()


def match_conceptos(pred: list[dict], gold: list[dict]) -> tuple[int, int, int]:
    """Greedy one to one matching. A predicted line item is correct when its
    description is at least 90 percent similar to an unmatched gold item and
    its importe is exactly equal."""
    used = set()
    tp = 0
    for p in pred:
        p_imp = _norm("total", p.get("importe")) if p.get("importe") not in (None, "None") else None
        for j, g in enumerate(gold):
            if j in used:
                continue
            sim = fuzz.ratio(normalize_desc(p.get("descripcion", "")), normalize_desc(g["descripcion"]))
            if sim >= CONCEPT_DESC_MIN_SIMILARITY and p_imp == _norm("total", g["importe"]):
                used.add(j)
                tp += 1
                break
    return tp, len(pred) - tp, len(gold) - tp


def score(preds: list[dict], golds: list[dict]) -> dict:
    """preds and golds are aligned lists of field dicts (InvoiceFields.model_dump()).

    For each field: a prediction equal to the gold value is a true positive; a
    wrong prediction counts as a false positive and also a false negative; a
    missing prediction is a false negative.
    """
    out: dict = {}
    for name in FIELDS:
        tp = fp = fn = 0
        for p, g in zip(preds, golds, strict=True):
            pv, gv = _norm(name, p.get(name)), _norm(name, g.get(name))
            if pv is not None and pv == gv:
                tp += 1
            else:
                if pv is not None:
                    fp += 1
                if gv is not None:
                    fn += 1
        out[name] = _prf(tp, fp, fn)
    tp = fp = fn = 0
    for p, g in zip(preds, golds, strict=True):
        a, b, c = match_conceptos(p.get("conceptos", []), g.get("conceptos", []))
        tp, fp, fn = tp + a, fp + b, fn + c
    out["conceptos"] = _prf(tp, fp, fn)
    exact = sum(all(_norm(n, p.get(n)) == _norm(n, g.get(n)) for n in FIELDS) for p, g in zip(preds, golds, strict=True))
    f1s = [out[n]["f1"] for n in FIELDS + ["conceptos"]]
    out["_summary"] = {
        "docs": len(golds),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "doc_exact_match": round(exact / len(golds), 4) if golds else 0.0,
    }
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def body_for_cer(text: str) -> str:
    m = re.search(r"(?i)sello digital", text)
    body = text[: m.start()] if m else text
    return re.sub(r"\s+", " ", body).strip()


def cer(hypothesis: str, reference: str) -> float:
    return Levenshtein.normalized_distance(body_for_cer(hypothesis), body_for_cer(reference))
