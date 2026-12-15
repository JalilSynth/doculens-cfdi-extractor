"""Regular expressions and parsers for CFDI fields.

These are used in two ways: as a standalone fallback extractor, and to
normalize the raw spans that the NER model returns.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

# Character classes are widened with the letters OCR confuses with digits (O for 0,
# S for 5, G for 6...). Matches are repaired and validated afterwards, so the
# looser pattern raises recall without letting invalid values through.
_D = "[0-9OQDILZSBGT]"
_H = "[0-9A-FOQILSGZT]"
RFC_IN_TEXT = re.compile(rf"(?<![A-Z0-9Ñ&])([A-ZÑ&0-9]{{3,4}}\s?{_D}{{6}}\s?[A-Z0-9]{{3}})(?![A-Z0-9])")
UUID_IN_TEXT = re.compile(
    rf"(?<![0-9A-F])({_H}{{8}}\s?-\s?{_H}{{4}}\s?-\s?{_H}{{4}}\s?-\s?{_H}{{4}}\s?-\s?{_H}{{12}})(?![0-9A-F])",
    re.IGNORECASE,
)
UUID_STRICT = re.compile(r"^[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}$")
AMOUNT_IN_TEXT = re.compile(r"(?<![\d.,])\$?\s?(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})|\d+\.\d{2})(?![\d])")

MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}
MONTHS_SHORT = {k[:3]: v for k, v in MONTHS.items()}

DATE_ISO = re.compile(r"(20\d{2})-(\d{2})-(\d{2})(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?")
DATE_DMY = re.compile(r"(\d{1,2})[/.-](\d{1,2})[/.-](20\d{2})")
DATE_LONG = re.compile(r"(\d{1,2})\s+de\s+([a-záéíóú]+)\s+(?:de|del)\s+(20\d{2})", re.IGNORECASE)
DATE_SHORT_MONTH = re.compile(r"(\d{1,2})[\s/-]([A-Za-z]{3})[a-z]*[\s/-](20\d{2})")


def strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def parse_amount(text: str | None) -> Decimal | None:
    if not text:
        return None
    cleaned = re.sub(r"[^\d.,]", "", text)
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        head, _, tail = cleaned.rpartition(",")
        cleaned = head.replace(",", "") + ("." + tail if len(tail) == 2 else tail)
    if cleaned.count(".") > 1:
        head, _, tail = cleaned.rpartition(".")
        cleaned = head.replace(".", "") + "." + tail
    try:
        return Decimal(cleaned).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    t = text.strip()
    m = DATE_ISO.search(t)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = DATE_DMY.search(t)
    if m:
        return _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = DATE_LONG.search(t)
    if m:
        month = MONTHS.get(strip_accents(m.group(2).lower()))
        if month:
            return _safe_date(int(m.group(3)), month, int(m.group(1)))
    m = DATE_SHORT_MONTH.search(t)
    if m:
        month = MONTHS_SHORT.get(strip_accents(m.group(2).lower())[:3])
        if month:
            return _safe_date(int(m.group(3)), month, int(m.group(1)))
    return None


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return datetime(y, m, d).date()
    except ValueError:
        return None


_UUID_FIX = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "G": "6", "Z": "2", "T": "7"})


def normalize_uuid(text: str | None) -> str | None:
    if not text:
        return None
    raw = re.sub(r"\s", "", text).upper().strip(".,;:")
    raw = raw.translate(_UUID_FIX)
    if UUID_STRICT.match(raw):
        return raw
    compact = re.sub(r"[^0-9A-F]", "", raw)
    if len(compact) == 32:
        return f"{compact[:8]}-{compact[8:12]}-{compact[12:16]}-{compact[16:20]}-{compact[20:]}"
    return None
