import random
from pathlib import Path

import pymupdf
import pytest
from faker import Faker

from doculens.clean import clean_text
from doculens.extract import Candidates, regex_candidates, resolve
from doculens.synth.generate import LAYOUTS, make_invoice, render


@pytest.mark.parametrize("layout", LAYOUTS)
def test_regex_extracts_every_layout_from_digital_text(tmp_path: Path, layout: str):
    rng = random.Random(42)
    fake = Faker("es_MX")
    fake.seed_instance(42)
    inv = make_invoice(rng, fake, "t", layout)
    pdf = tmp_path / "inv.pdf"
    render(inv, pdf, rng)
    text = clean_text(pymupdf.open(pdf)[0].get_text("text", sort=True))
    fields, validation, _ = resolve(regex_candidates(text), None, primary_name="regex")
    gold = inv.labels()
    for name in ("rfc_emisor", "rfc_receptor", "uuid", "fecha", "subtotal", "iva", "total"):
        assert str(getattr(fields, name)) == gold[name], name
    assert len(fields.conceptos) == len(gold["conceptos"])
    assert validation.iva_is_16_percent and validation.total_equals_subtotal_plus_iva


def test_missing_iva_is_derived_from_subtotal_and_total():
    c = Candidates()
    c.add("subtotal", "1,000.00")
    c.add("total", "1,160.00")
    fields, validation, sources = resolve(c, None, primary_name="regex")
    assert fields.iva == "160.00"
    assert sources["iva"] == "derived"
    assert validation.iva_is_16_percent


def test_consistent_triple_beats_first_candidate():
    ner, regex = Candidates(), Candidates()
    ner.add("subtotal", "100.00")
    ner.add("total", "999.99")
    regex.add("subtotal", "100.00")
    regex.add("iva", "16.00")
    regex.add("total", "116.00")
    fields, _, sources = resolve(ner, regex)
    assert (fields.subtotal, fields.iva, fields.total) == ("100.00", "16.00", "116.00")
    assert sources["total"] == "regex"


def test_validation_flags_wrong_iva():
    c = Candidates()
    for name, value in (("subtotal", "100.00"), ("iva", "20.00"), ("total", "120.00")):
        c.add(name, value)
    _, validation, _ = resolve(c, None)
    assert validation.iva_is_16_percent is False
