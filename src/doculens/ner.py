"""Custom spaCy NER for CFDI fields, built on top of es_core_news_md.

Only the tokenizer, vocabulary and static word vectors of es_core_news_md are
kept. A fresh entity recognizer is trained on top of them, so the generic
PER/ORG/LOC labels of the base model are replaced with invoice labels.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.language import Language

from doculens.extract import Candidates, concept_from_line

BASE_MODEL = "es_core_news_md"
PIPE_NAME = "cfdi_ner"
DEFAULT_MODEL_DIR = Path(
    os.environ.get("DOCULENS_MODEL_DIR", Path(__file__).resolve().parents[2] / "models" / "cfdi_ner")
)

LABELS = ["RFC_EMISOR", "RFC_RECEPTOR", "UUID", "FECHA", "SUBTOTAL", "IVA", "TOTAL", "CONCEPTO"]
LABEL_TO_FIELD = {
    "RFC_EMISOR": "rfc_emisor",
    "RFC_RECEPTOR": "rfc_receptor",
    "UUID": "uuid",
    "FECHA": "fecha",
    "SUBTOTAL": "subtotal",
    "IVA": "iva",
    "TOTAL": "total",
}

NER_CONFIG = {
    "model": {
        "@architectures": "spacy.TransitionBasedParser.v2",
        "state_type": "ner",
        "extra_state_tokens": False,
        "hidden_width": 64,
        "maxout_pieces": 2,
        "use_upper": True,
        "nO": None,
        "tok2vec": {
            "@architectures": "spacy.HashEmbedCNN.v2",
            "pretrained_vectors": True,
            "width": 96,
            "depth": 4,
            "embed_size": 2000,
            "window_size": 1,
            "maxout_pieces": 3,
            "subword_features": True,
        },
    }
}


def base_pipeline() -> Language:
    nlp = spacy.load(BASE_MODEL)
    for name in list(nlp.pipe_names):
        nlp.remove_pipe(name)
    return nlp


def new_pipeline() -> Language:
    nlp = base_pipeline()
    ner = nlp.add_pipe("ner", name=PIPE_NAME, config=NER_CONFIG)
    for label in LABELS:
        ner.add_label(label)
    return nlp


@lru_cache(maxsize=2)
def load(model_dir: str | None = None) -> Language:
    path = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    nlp = base_pipeline()
    ner = nlp.add_pipe("ner", name=PIPE_NAME, config=NER_CONFIG)
    ner.from_disk(path, exclude=["vocab"])
    return nlp


def save(nlp: Language, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    nlp.get_pipe(PIPE_NAME).to_disk(model_dir, exclude=["vocab"])


def ner_candidates(text: str, nlp: Language) -> Candidates:
    cands = Candidates()
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "CONCEPTO":
            line_start = text.rfind("\n", 0, ent.start_char) + 1
            line_end = text.find("\n", ent.end_char)
            line = text[line_start: line_end if line_end != -1 else len(text)]
            cands.conceptos.append(concept_from_line(ent.text, line))
        elif ent.label_ in LABEL_TO_FIELD:
            cands.add(LABEL_TO_FIELD[ent.label_], ent.text)
    return cands
