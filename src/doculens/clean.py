"""Text cleanup shared by the digital and OCR paths.

The same function runs on training text and at inference, so the NER model
always sees text in one canonical shape.
"""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-",
                         " ": " ", "‐": "-", "‑": "-", "−": "-", "|": "|"})


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_QUOTES)
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"(?<=[A-Za-zÀ-ÿ.)]):(?=\S)", ": ", text)
    text = re.sub(r"\$\s+(?=\d)", "$", text)
    text = re.sub(r"(?<=\d),\s(?=\d{3}\b)", ",", text)
    text = re.sub(r"(?<=\d)\s\.(?=\d{2}\b)", ".", text)
    text = re.sub(r"(?<=\d)\.\s(?=\d{2}\b)", ".", text)
    text = re.sub(r"(?<=[0-9A-Fa-f])\s?-\s?(?=[0-9A-Fa-f]{4})", "-", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]{2,}", "  ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)
