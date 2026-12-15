from fastapi.testclient import TestClient

from doculens.api import app

from .conftest import SAMPLES

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_demo_page_served():
    r = client.get("/")
    assert r.status_code == 200 and "DocuLens" in r.text


def test_extract_digital_pdf(sample_labels):
    with open(SAMPLES / "digital_layout_A.pdf", "rb") as fh:
        r = client.post("/extract?method=regex", files={"file": ("a.pdf", fh, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert body["fields"]["uuid"] == sample_labels["digital_layout_A"]["uuid"]
    assert body["validation"]["total_equals_subtotal_plus_iva"] is True


def test_rejects_non_pdf():
    r = client.post("/extract", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_unknown_method():
    with open(SAMPLES / "digital_layout_A.pdf", "rb") as fh:
        r = client.post("/extract?method=magic", files={"file": ("a.pdf", fh, "application/pdf")})
    assert r.status_code == 422
