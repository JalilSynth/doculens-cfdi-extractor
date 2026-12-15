"""Annotate the cached training texts with entity spans and train the CFDI NER.

Gold values come from the generator. Their position in the text is found by
exact search on digital text and by fuzzy alignment on OCR text, so the model
also learns from OCR noise. Only layouts A to D are used.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from decimal import Decimal
from pathlib import Path

import spacy
from rapidfuzz import fuzz
from spacy.training import Example
from spacy.util import compounding, minibatch

from doculens.ner import new_pipeline, save
from doculens.synth.generate import MONTH_NAMES

DATE_EXCLUDE = re.compile(r"(?i)certific|timbr")


def _money(v: str) -> str:
    return f"{Decimal(v):,.2f}"


def find(text: str, needle: str, start: int = 0, end: int | None = None, fuzzy: bool = False,
         min_score: float = 88.0) -> tuple[int, int] | None:
    end = len(text) if end is None else end
    i = text.find(needle, start, end)
    if i != -1:
        return i, i + len(needle)
    if not fuzzy or end - start < len(needle):
        return None
    res = fuzz.partial_ratio_alignment(needle, text[start:end], score_cutoff=min_score)
    if res is None:
        return None
    s, e = start + res.dest_start, start + res.dest_end
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if e > s else None


def date_strings(iso: str) -> list[str]:
    y, m, d = iso.split("-")
    return [iso, f"{d}/{m}/{y}", f"{int(d)} de {MONTH_NAMES[int(m) - 1]} de {y}"]


def annotate(text: str, gold: dict, fuzzy: bool) -> list[tuple[int, int, str]]:
    body_end = re.search(r"(?i)sello digital", text)
    body_end = body_end.start() if body_end else len(text)
    spans: list[tuple[int, int, str]] = []

    for field, label in (("rfc_emisor", "RFC_EMISOR"), ("rfc_receptor", "RFC_RECEPTOR"), ("uuid", "UUID")):
        sp = find(text, gold[field], 0, body_end, fuzzy)
        if sp:
            spans.append((*sp, label))

    for ds in date_strings(gold["fecha"]):
        pos = 0
        found = None
        while True:
            sp = find(text, ds, pos, body_end, fuzzy=False)
            if not sp and fuzzy:
                sp = find(text, ds, pos, body_end, fuzzy=True, min_score=90)
            if not sp:
                break
            if not DATE_EXCLUDE.search(text[max(0, sp[0] - 60): sp[0]]):
                found = sp
                break
            pos = sp[1]
            if not fuzzy:
                continue
            break
        if found:
            spans.append((*found, "FECHA"))
            break

    last_concept_end = 0
    for c in gold["conceptos"]:
        sp = find(text, c["descripcion"], 0, body_end, fuzzy, min_score=85)
        if sp:
            spans.append((*sp, "CONCEPTO"))
            last_concept_end = max(last_concept_end, sp[1])

    pos = last_concept_end
    for field, label in (("subtotal", "SUBTOTAL"), ("iva", "IVA"), ("total", "TOTAL")):
        sp = find(text, _money(gold[field]), pos, body_end, fuzzy, min_score=90)
        if sp:
            spans.append((*sp, label))
            pos = sp[1]

    spans.sort()
    clean, last = [], -1
    for s, e, lab in spans:
        if s >= last:
            clean.append((s, e, lab))
            last = e
    return clean


def build_examples(nlp, rows: list[tuple[str, dict, bool]]) -> tuple[list[Example], dict]:
    examples, stats = [], {"spans": 0, "dropped": 0, "expected": 0}
    for text, gold, fuzzy in rows:
        doc = nlp.make_doc(text)
        ents = []
        spans = annotate(text, gold, fuzzy)
        stats["expected"] += 7 + len(gold["conceptos"])
        for s, e, lab in spans:
            span = doc.char_span(s, e, label=lab, alignment_mode="expand")
            if span is None:
                stats["dropped"] += 1
                continue
            ents.append(span)
        ents = spacy.util.filter_spans(ents)
        stats["spans"] += len(ents)
        pred = nlp.make_doc(text)
        examples.append(Example.from_dict(pred, {"entities": [(s.start_char, s.end_char, s.label_) for s in ents]}))
    return examples, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", default="models/cfdi_ner")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    spacy.util.fix_random_seed(args.seed)

    root = Path(args.data)
    labels = {json.loads(line)["doc_id"]: json.loads(line) for line in open(root / "labels.jsonl")}
    rows = [(r["text"], labels[r["doc_id"]], False) for r in map(json.loads, open(root / "text_digital.jsonl"))]
    rows += [(r["text"], labels[r["doc_id"]], True) for r in map(json.loads, open(root / "ocr_default.jsonl"))]

    nlp = new_pipeline()
    examples, stats = build_examples(nlp, rows)
    print(f"annotated {len(examples)} docs, {stats['spans']} of {stats['expected']} expected spans, "
          f"{stats['dropped']} misaligned")

    random.shuffle(examples)
    n_val = max(10, len(examples) // 10)
    val, train = examples[:n_val], examples[n_val:]

    ner = nlp.get_pipe("cfdi_ner")
    ner.initialize(lambda: train, nlp=nlp)
    optimizer = nlp.create_optimizer()
    best, best_bytes = -1.0, None
    for epoch in range(args.epochs):
        t0 = time.time()
        random.shuffle(train)
        losses: dict = {}
        for batch in minibatch(train, size=compounding(4.0, 16.0, 1.001)):
            nlp.update(batch, sgd=optimizer, drop=0.25, losses=losses)
        scores = nlp.evaluate(val)
        f = scores["ents_f"] or 0.0
        print(f"epoch {epoch:2d} loss={losses.get('cfdi_ner', 0):9.1f} val_ents_f={f:.4f} ({time.time() - t0:.0f}s)")
        if f > best:
            best, best_bytes = f, ner.to_bytes()
    ner.from_bytes(best_bytes)
    save(nlp, Path(args.out))
    per_type = nlp.evaluate(val)["ents_per_type"]
    report = {"best_val_ents_f": round(best, 4), "per_type": per_type, "annotation": stats,
              "train_docs": len(train), "val_docs": len(val)}
    Path(args.out, "training_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["per_type"], indent=1))


if __name__ == "__main__":
    main()
