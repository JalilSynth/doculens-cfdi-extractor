"""Decide whether a PDF has a usable text layer (digital) or needs OCR (scanned)."""

from __future__ import annotations

import re

import pymupdf

MIN_CHARS_PER_PAGE = 80
MIN_ALNUM_RATIO = 0.5


def page_kind(page: pymupdf.Page) -> str:
    """Classify one page as digital or scanned.

    A page counts as digital when it carries enough extractable characters and
    most of them are letters or digits. Pages that are one big image with no
    text, or whose text layer is garbage (broken font encodings), go to OCR.
    """
    text = page.get_text("text")
    chars = len(text.strip())
    if chars < MIN_CHARS_PER_PAGE:
        return "scanned"
    alnum = len(re.findall(r"[A-Za-z0-9]", text))
    visible = len(re.findall(r"\S", text)) or 1
    if alnum / visible < MIN_ALNUM_RATIO:
        return "scanned"
    return "digital"


def pdf_kind(doc: pymupdf.Document) -> str:
    kinds = [page_kind(p) for p in doc]
    if all(k == "digital" for k in kinds):
        return "digital"
    if all(k == "scanned" for k in kinds):
        return "scanned"
    return "mixed"
