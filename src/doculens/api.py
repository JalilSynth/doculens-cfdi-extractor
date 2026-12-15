"""FastAPI service: POST a PDF to /extract and get the invoice fields as JSON."""

from __future__ import annotations

from importlib.resources import files

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from doculens import __version__
from doculens.pipeline import METHODS, extract_pdf
from doculens.schema import ExtractionResult

MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(
    title="DocuLens",
    version=__version__,
    description="Extract RFCs, folio fiscal, date, amounts and line items from Mexican CFDI invoice PDFs.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/extract", response_model=ExtractionResult)
async def extract(
    file: UploadFile = File(..., description="Invoice PDF, digital or scanned"),
    method: str = Query("hybrid", description="hybrid, ner or regex"),
    preprocess: bool = Query(True, description="OpenCV preprocessing before OCR"),
) -> ExtractionResult:
    if method not in METHODS:
        raise HTTPException(422, f"method must be one of {list(METHODS)}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file larger than 15 MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "only PDF files are accepted")
    try:
        return extract_pdf(data, method=method, use_preprocessing=preprocess)
    except Exception as exc:
        raise HTTPException(422, f"could not process the PDF: {exc}") from exc


@app.get("/", response_class=HTMLResponse)
def demo() -> str:
    return files("doculens").joinpath("static/index.html").read_text(encoding="utf-8")
