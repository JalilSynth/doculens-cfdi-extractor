import pymupdf

from doculens.detect import pdf_kind
from doculens.pipeline import extract_pdf

from .conftest import SAMPLES, requires_ner, requires_tesseract


def test_detects_digital_and_scanned():
    assert pdf_kind(pymupdf.open(SAMPLES / "digital_layout_A.pdf")) == "digital"
    assert pdf_kind(pymupdf.open(SAMPLES / "scanned_layout_B.pdf")) == "scanned"


def test_regex_pipeline_on_digital_sample(sample_labels):
    gold = sample_labels["digital_layout_E"]
    r = extract_pdf(SAMPLES / "digital_layout_E.pdf", method="regex")
    assert r.source == "digital"
    assert r.fields.rfc_emisor == gold["rfc_emisor"]
    assert r.fields.rfc_receptor == gold["rfc_receptor"]
    assert r.fields.total == gold["total"]


@requires_ner
def test_hybrid_pipeline_on_digital_sample(sample_labels):
    gold = sample_labels["digital_layout_A"]
    r = extract_pdf(SAMPLES / "digital_layout_A.pdf", method="hybrid")
    for name in ("rfc_emisor", "rfc_receptor", "uuid", "fecha", "subtotal", "iva", "total"):
        assert getattr(r.fields, name) == gold[name]


@requires_tesseract
def test_scanned_sample_goes_through_ocr(sample_labels):
    gold = sample_labels["scanned_layout_D"]
    r = extract_pdf(SAMPLES / "scanned_layout_D.pdf", method="regex")
    assert r.source == "scanned"
    assert r.ocr_mean_confidence is not None and r.ocr_mean_confidence > 50
    assert "skew_deg" in r.preprocessing
    assert r.fields.total == gold["total"]
