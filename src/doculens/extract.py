"""Field extraction: regex rules, NER spans, and the validation that reconciles them.

Every extractor returns a ``Candidates`` object: for each field, an ordered
list of raw strings. ``resolve`` then normalizes them, keeps the first value
that validates, and uses the arithmetic of the invoice (IVA is 16 percent of
the subtotal, total is subtotal plus IVA) to choose between conflicting
amounts or to derive one that is missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

from doculens import rfc as rfc_mod
from doculens.patterns import (
    AMOUNT_IN_TEXT,
    RFC_IN_TEXT,
    UUID_IN_TEXT,
    normalize_uuid,
    parse_amount,
    parse_date,
    strip_accents,
)
from doculens.schema import Concepto, InvoiceFields, Validation

IVA_RATE = Decimal("0.16")
TOLERANCE = Decimal("0.02")

FIELDS = ["rfc_emisor", "rfc_receptor", "uuid", "fecha", "subtotal", "iva", "total"]


@dataclass
class Candidates:
    values: dict[str, list[str]] = field(default_factory=lambda: {f: [] for f in FIELDS})
    conceptos: list[Concepto] = field(default_factory=list)

    def add(self, name: str, value: str) -> None:
        if value and value not in self.values[name]:
            self.values[name].append(value)


EMISOR_HINT = re.compile(r"emisor|proveedor|expedido por|vendedor", re.IGNORECASE)
RECEPTOR_HINT = re.compile(r"receptor|cliente|facturar a|adquiriente|comprador", re.IGNORECASE)
SUBTOTAL_LABEL = re.compile(r"sub\s?-?\s?total|importe\s+neto|importe\s+antes\s+de\s+impuestos", re.IGNORECASE)
IVA_LABEL = re.compile(r"(?<![a-z])[il1|][.,]?\s?v[.,]?\s?a(?![a-z])|impuestos?\s+trasladados?", re.IGNORECASE)
TOTAL_LABEL = re.compile(r"(?<![a-z])(?<!sub)(?<!sub-)(?<!sub )total(?!\s+de\s+conceptos)", re.IGNORECASE)
DATE_LABEL = re.compile(r"fecha", re.IGNORECASE)
DATE_EXCLUDE = re.compile(r"timbr|certific|vencim|pago", re.IGNORECASE)
CADENA = re.compile(r"cadena original|sello digital", re.IGNORECASE)
ROW_RE = re.compile(
    r"^(?:(?P<clave>\d{8})\s+)?(?P<cant>\d+(?:\.\d+)?)\s+(?:(?P<unidad>[A-Z0-9]{2,3})\s+)?"
    r"(?P<desc>[A-Za-zÀ-ÿ][^$]*?)\s+(?:\$|MXN)?\s?(?P<vu>[\d,]+\.\d{2})\s+(?:\$|MXN)?\s?(?P<imp>[\d,]+\.\d{2})$"
)


def _body(text: str) -> str:
    """Drop the seals and the cadena original: they hold base64 noise and a second, unrelated RFC."""
    m = CADENA.search(text)
    return text[: m.start()] if m else text


def _assign_side_by_side(body: str, rfcs: list, assigned_e: list, assigned_r: list) -> list:
    """Handle two column layouts where both RFCs share one text line.

    The column headers (EMISOR ... RECEPTOR) sit on an earlier line in the same
    left to right order, so the order of the hints decides which RFC is which.
    Returns the RFCs that were not assigned here.
    """
    lines = body.splitlines(keepends=True)
    offsets, acc = [], 0
    for ln in lines:
        offsets.append(acc)
        acc += len(ln)

    def line_of(pos: int) -> int:
        lo = 0
        for i, off in enumerate(offsets):
            if off <= pos:
                lo = i
        return lo

    by_line: dict[int, list] = {}
    for pos, value in rfcs:
        by_line.setdefault(line_of(pos), []).append((pos, value))
    rest = []
    for idx, items in by_line.items():
        if len(items) != 2:
            rest.extend(items)
            continue
        order = None
        for back in range(1, 4):
            if idx - back < 0:
                break
            hdr = lines[idx - back]
            e, r = EMISOR_HINT.search(hdr), RECEPTOR_HINT.search(hdr)
            if e and r:
                order = "er" if e.start() < r.start() else "re"
                break
        if order is None:
            rest.extend(items)
            continue
        first, second = sorted(items)
        (assigned_e if order == "er" else assigned_r).append(first[1])
        (assigned_r if order == "er" else assigned_e).append(second[1])
    return sorted(rest)


def regex_candidates(text: str) -> Candidates:
    cands = Candidates()
    body = _body(text)

    for m in UUID_IN_TEXT.finditer(body):
        cands.add("uuid", m.group(1))
    for m in UUID_IN_TEXT.finditer(text[len(body):]):
        cands.add("uuid", m.group(1))

    rfcs = [(m.start(), m.group(1).replace(" ", "")) for m in RFC_IN_TEXT.finditer(body.upper())]
    assigned_e, assigned_r, unassigned = [], [], []
    rfcs = _assign_side_by_side(body, rfcs, assigned_e, assigned_r)
    for pos, value in rfcs:
        start = pos
        for _ in range(3):
            start = body.rfind("\n", 0, max(start, 0))
            if start <= 0:
                break
        context = body[max(start, pos - 200, 0): pos]
        e = EMISOR_HINT.search(context)
        r = RECEPTOR_HINT.search(context)
        if e and (not r or e.end() > r.end()):
            assigned_e.append(value)
        elif r:
            assigned_r.append(value)
        else:
            unassigned.append(value)
    for v in assigned_e:
        cands.add("rfc_emisor", v)
    for v in assigned_r:
        cands.add("rfc_receptor", v)
    if unassigned:
        if not assigned_e:
            cands.add("rfc_emisor", unassigned[0])
            unassigned = unassigned[1:]
        if not assigned_r and unassigned:
            cands.add("rfc_receptor", unassigned[0])

    for line in body.splitlines():
        if DATE_LABEL.search(line):
            for chunk in re.split(r"(?i)(?=fecha)", line):
                if DATE_LABEL.search(chunk) and not DATE_EXCLUDE.search(chunk) and parse_date(chunk):
                    cands.add("fecha", chunk)
    if not cands.values["fecha"] and parse_date(body):
        cands.add("fecha", body)

    for name, label in (("subtotal", SUBTOTAL_LABEL), ("iva", IVA_LABEL), ("total", TOTAL_LABEL)):
        for line in body.splitlines():
            for lm in label.finditer(line):
                if name == "iva" and re.search(r"(?i)iva\s+(incluido|exento)", line):
                    continue
                am = AMOUNT_IN_TEXT.search(line, lm.end(), min(len(line), lm.end() + 60))
                if am:
                    cands.add(name, am.group(1))
    for name in ("subtotal", "iva", "total"):
        cands.values[name].reverse()

    for line in body.splitlines():
        m = ROW_RE.match(line.strip())
        if m:
            cands.conceptos.append(
                Concepto(
                    descripcion=m.group("desc").strip(),
                    cantidad=m.group("cant"),
                    valor_unitario=str(parse_amount(m.group("vu"))),
                    importe=str(parse_amount(m.group("imp"))),
                )
            )
    return cands


def concept_from_line(desc: str, line: str) -> Concepto:
    """Attach quantity and amounts to a description found by NER, using the rest of its line."""
    after = line[line.find(desc) + len(desc):] if desc in line else ""
    before = line[: line.find(desc)] if desc in line else ""
    amounts = [parse_amount(a) for a in AMOUNT_IN_TEXT.findall(after)]
    amounts = [a for a in amounts if a is not None]
    qty = None
    nums = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", before)
    small = [n for n in nums if len(n.split(".")[0]) <= 4]
    if small:
        qty = small[-1]
    return Concepto(
        descripcion=desc.strip(),
        cantidad=qty,
        valor_unitario=str(amounts[-2]) if len(amounts) >= 2 else None,
        importe=str(amounts[-1]) if amounts else None,
    )


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= TOLERANCE


def _amount_options(raw: list[str]) -> list[Decimal]:
    out: list[Decimal] = []
    for r in raw:
        v = parse_amount(r)
        if v is not None and v > 0 and v not in out:
            out.append(v)
    return out


def resolve(primary: Candidates, fallback: Candidates | None = None,
            primary_name: str = "ner", fallback_name: str = "regex") -> tuple[InvoiceFields, Validation, dict]:
    sources: dict[str, str] = {}
    out = InvoiceFields()

    def ordered(name: str) -> list[tuple[str, str]]:
        items = [(v, primary_name) for v in primary.values[name]]
        if fallback is not None:
            items += [(v, fallback_name) for v in fallback.values[name]]
        return items

    for name in ("rfc_emisor", "rfc_receptor"):
        best = None
        for raw, src in ordered(name):
            fixed = rfc_mod.repair(raw)
            if rfc_mod.is_valid(fixed):
                best = (fixed, src)
                break
            if best is None and rfc_mod.has_valid_format(fixed):
                best = (fixed, src)
        if best:
            setattr(out, name, best[0])
            sources[name] = best[1]
    if out.rfc_emisor and out.rfc_emisor == out.rfc_receptor:
        others = [rfc_mod.repair(r) for r, _ in ordered("rfc_receptor")]
        others = [o for o in others if o != out.rfc_emisor and rfc_mod.has_valid_format(o)]
        out.rfc_receptor = others[0] if others else None

    for raw, src in ordered("uuid"):
        u = normalize_uuid(raw)
        if u:
            out.uuid, sources["uuid"] = u, src
            break

    for raw, src in ordered("fecha"):
        d = parse_date(raw)
        if d:
            out.fecha, sources["fecha"] = d.isoformat(), src
            break

    opts = {n: _amount_options([r for r, _ in ordered(n)]) for n in ("subtotal", "iva", "total")}
    src_of = {}
    for n in ("subtotal", "iva", "total"):
        for raw, src in ordered(n):
            v = parse_amount(raw)
            if v is not None and v not in src_of.get(n, {}):
                src_of.setdefault(n, {})[v] = src

    chosen = None
    for s, i, t in product(opts["subtotal"][:4], opts["iva"][:4], opts["total"][:4]):
        if _close(s * IVA_RATE, i) and _close(s + i, t):
            chosen = (s, i, t)
            break
    if chosen:
        out.subtotal, out.iva, out.total = (str(x) for x in chosen)
        for n, v in zip(("subtotal", "iva", "total"), chosen, strict=True):
            sources[n] = src_of[n][v]
    else:
        s, i, t = _best_pair(opts, sources)
        for n, v in (("subtotal", s), ("iva", i), ("total", t)):
            if v is not None:
                setattr(out, n, str(v))
                sources.setdefault(n, src_of.get(n, {}).get(v, "derived"))

    conceptos = primary.conceptos or (fallback.conceptos if fallback else [])
    out.conceptos = conceptos
    if conceptos:
        sources["conceptos"] = primary_name if primary.conceptos else fallback_name

    return out, validate(out), sources


def _best_pair(opts: dict[str, list[Decimal]], sources: dict) -> tuple:
    """No consistent triple: look for any consistent pair and derive the third
    amount from it. If no pair agrees either, keep the first candidate of each."""
    cent = Decimal("0.01")
    for s in opts["subtotal"]:
        for t in opts["total"]:
            if _close(s * (1 + IVA_RATE), t):
                sources["iva"] = "derived"
                return s, (t - s).quantize(cent), t
        for i in opts["iva"]:
            if _close(s * IVA_RATE, i):
                sources["total"] = "derived"
                return s, i, s + i
    for i in opts["iva"]:
        for t in opts["total"]:
            if _close((t - i) * IVA_RATE, i):
                sources["subtotal"] = "derived"
                return t - i, i, t
    first = [opts[n][0] if opts[n] else None for n in ("subtotal", "iva", "total")]
    return tuple(first)


def validate(f: InvoiceFields) -> Validation:
    v = Validation()
    if f.rfc_emisor:
        v.rfc_emisor_format = rfc_mod.has_valid_format(f.rfc_emisor)
        v.rfc_emisor_check_digit = rfc_mod.has_valid_check_digit(f.rfc_emisor)
    if f.rfc_receptor:
        v.rfc_receptor_format = rfc_mod.has_valid_format(f.rfc_receptor)
        v.rfc_receptor_check_digit = rfc_mod.has_valid_check_digit(f.rfc_receptor)
    if f.uuid:
        v.uuid_format = normalize_uuid(f.uuid) == f.uuid
    s, i, t = (parse_amount(x) for x in (f.subtotal, f.iva, f.total))
    if s is not None and i is not None:
        v.iva_is_16_percent = _close(s * IVA_RATE, i)
    if s is not None and i is not None and t is not None:
        v.total_equals_subtotal_plus_iva = _close(s + i, t)
    if s is not None and f.conceptos and all(c.importe for c in f.conceptos):
        v.conceptos_sum_equals_subtotal = _close(sum(Decimal(c.importe) for c in f.conceptos), s)
    return v


def normalize_desc(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()
