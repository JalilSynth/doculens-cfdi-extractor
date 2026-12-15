# DocuLens: CFDI invoice extraction from digital and scanned PDFs

DocuLens reads Mexican electronic invoices (CFDI) in PDF form and returns validated JSON: issuer and receiver RFC, folio fiscal (UUID), issue date, subtotal, IVA, total and line items (conceptos). It handles both PDFs with a text layer and image-only scans.

```
POST /extract  (multipart PDF)  ->  {"fields": {...}, "validation": {...}, "field_sources": {...}, ...}
```

The stack is Python 3.11, PyMuPDF, OpenCV, Tesseract 5 (`spa`), spaCy with a custom NER on top of `es_core_news_md`, regex fallbacks with fiscal validation, and FastAPI.

## Results

All numbers below come from `scripts/evaluate.py` on a held-out set of **40 synthetic invoices**, each one as a digital PDF and as a scanned PDF (80 documents). They are stored in [`results/metrics.json`](results/metrics.json). Read the [limitations](#limitations) before quoting them.

### F1 per field (hybrid extractor)

| Field | Digital PDFs | Scanned PDFs |
|---|---:|---:|
| rfc_emisor | 1.00 | 0.91 |
| rfc_receptor | 1.00 | 0.84 |
| uuid (folio fiscal) | 1.00 | 0.58 |
| fecha | 1.00 | 1.00 |
| subtotal | 1.00 | 1.00 |
| iva | 1.00 | 1.00 |
| total | 1.00 | 1.00 |
| conceptos (line items) | 1.00 | 0.90 |
| **macro F1** | **1.000** | **0.903** |
| invoices with every header field right | 100 % | 37.5 % |

Precision and recall for every field and method are in `results/metrics.json`. A field counts as a true positive only when it matches exactly (amounts are compared as decimals). A wrong value counts as both a false positive and a false negative. A line item is correct when its description is at least 90 % similar to an unmatched gold item and its importe is exactly equal.

### Regex vs NER vs hybrid

| Method | Digital macro F1 | Scanned macro F1 | Scanned, held-out layout E |
|---|---:|---:|---:|
| regex + validation | 1.000 | 0.886 | 0.920 |
| spaCy NER only | 0.914 | 0.790 | 0.453 |
| hybrid (NER first, regex fallback, arithmetic reconciliation) | 1.000 | **0.903** | 0.921 |

![F1 per field on scanned invoices](results/f1_per_field_scanned.png)

What this says:

* **The NER adds value on noisy text for entity-like fields.** On scans it beats regex on RFC emisor (0.91 vs 0.87), RFC receptor (0.86 vs 0.79) and line items (0.90 vs 0.85), because it learned from OCR noise and from context instead of exact labels.
* **The NER alone does not generalize to an unseen layout.** Layout E (different labels such as *Importe neto* or *Gran total*, a long-form date, receiver printed before issuer) was never seen in training. NER-only macro F1 drops to 0.62 on its digital PDFs and 0.45 on its scans. It mostly misses the date and the amounts.
* **Validation does most of the work for amounts.** The resolver only accepts a subtotal, IVA and total that satisfy `IVA = 16 % of subtotal` and `total = subtotal + IVA` (2 cent tolerance). When no consistent triple exists, it looks for a consistent pair and derives the third amount. That is why subtotal, IVA and total reach 1.00 on scans even though OCR errors are common.
* **RFCs are repaired with the SAT check digit.** OCR often confuses O/0/Q, I/1/T, S/5 or B/8. The repairer fixes characters by position (letters in the name block, digits in the date) and then tries single confusions in the homoclave, keeping a fix only when exactly one candidate passes the check digit.
* **The folio fiscal is the weak spot on scans (F1 0.58).** A UUID has no checksum, so a single misread hex character (8/B, C/0) cannot be detected or fixed.

### OpenCV preprocessing ablation (scanned PDFs)

The preprocessing was tuned on a separate **dev split of 20 scans** ([`results/dev_preprocessing.txt`](results/dev_preprocessing.txt)) and then measured once on the 40 eval scans. CER is the character error rate of the OCR text against the true text layer of the same invoice.

| Variant | CER | Mean Tesseract confidence | OCR s/page | Hybrid macro F1 | All header fields right |
|---|---:|---:|---:|---:|---:|
| none (raw image) | 0.330 | 63.4 | 1.45 | 0.731 | 32.5 % |
| deskew | 0.305 | 63.4 | 1.50 | 0.765 | 40.0 % |
| deskew + denoise | 0.282 | 72.6 | 1.46 | 0.791 | 30.0 % |
| deskew + denoise + flatten lighting | 0.114 | 72.6 | 1.75 | 0.887 | 35.0 % |
| **default** (above + invert dark bands) | **0.101** | **74.0** | 1.61 | **0.903** | 37.5 % |
| default + Otsu binarization | 0.213 | 61.8 | 1.17 | 0.729 | 22.5 % |
| default + adaptive binarization | 0.483 | 41.7 | 1.37 | 0.455 | 0.0 % |
| default + upscale to 300 dpi | 0.202 | 67.7 | 2.79 | 0.816 | 35.0 % |

![Preprocessing ablation](results/preprocessing_ablation.png)

Preprocessing cuts the OCR character error rate by 69 % (0.330 to 0.101) and raises field macro F1 from 0.731 to 0.903. The largest single gain comes from flattening the lighting (dividing by a morphological estimate of the paper background), which removes the shadow gradients and paper tint of phone and office scans.

Two findings went against the original plan:

* **Binarization hurts Tesseract 5.** Both Otsu and adaptive thresholding made results worse on dev and on eval. Tesseract's LSTM engine thresholds internally and loses the anti-aliasing detail of thin 7 to 9 pt glyphs when given a hard black and white image. Binarization is still implemented (`PreprocessConfig(binarize=True)`) but off by default.
* **Upscaling 150 dpi scans to 300 dpi hurts too.** Cubic interpolation also enlarges the JPEG and sensor noise, and OCR time almost doubles.

Effect of scan quality (hybrid, default preprocessing, eval scans split in thirds by degradation severity): macro F1 0.941 for the mildest third, 0.902 for the middle third and 0.871 for the harshest third.

### Latency

Measured end to end (PDF bytes to JSON, hybrid method) on a 4 vCPU cloud container without GPU: median **24 ms** per digital invoice (p90 32 ms) and median **1.75 s** per scanned page (p90 2.9 s), almost all of it Tesseract.

## Pipeline

```mermaid
flowchart LR
    A[PDF] --> B{Text layer?<br/>chars per page and<br/>alphanumeric ratio}
    B -- digital --> C[PyMuPDF text<br/>layout-ordered]
    B -- scanned --> D[Page image at<br/>native resolution]
    D --> E[OpenCV<br/>invert dark bands<br/>median denoise<br/>flatten lighting<br/>deskew]
    E --> F[Tesseract 5 spa<br/>LSTM, psm 4]
    C --> G[Text cleanup]
    F --> G
    G --> H[spaCy NER<br/>cfdi_ner on es_core_news_md]
    G --> I[Regex rules<br/>OCR-tolerant patterns]
    H --> J[Resolver]
    I --> J
    J --> K[RFC repair with check digit<br/>UUID normalization<br/>IVA = 16 %, total = subtotal + IVA<br/>derive a missing amount]
    K --> L[JSON + validation flags<br/>+ source of each field]
```

1. **Detection** (`detect.py`): a page is digital when it has at least 80 extractable characters and at least half of its visible characters are letters or digits. Otherwise it goes to OCR.
2. **Preprocessing** (`preprocess.py`): invert large dark regions (white text on colored header bands), 3x3 median filter for salt and pepper noise, divide by a morphological background estimate to remove shadows and tint, and deskew with the weighted median angle of text-line blobs (tested to recover rotations of plus or minus 3 degrees within 0.3 degrees).
3. **OCR** (`ocr.py`): Tesseract 5 with the Spanish model, rebuilt line by line from `image_to_data`, plus mean word confidence.
4. **Cleanup** (`clean.py`): Unicode normalization and repair of split amounts and UUIDs. Training text and inference text go through the same function.
5. **Extraction** (`extract.py`, `ner.py`): the NER and the regex rules each propose ordered candidates for each field. The resolver keeps the first candidate that validates and reconciles the amounts arithmetically. `field_sources` in the response says whether each field came from `ner`, `regex` or was `derived`.
6. **Serving** (`api.py`): `POST /extract`, `GET /health` and a small demo page at `/`.

## Data

There are no real invoices and no third-party data in this repository. `src/doculens/synth/` generates CFDI 4.0 style invoices with ReportLab: Faker `es_MX` names, random RFCs with a valid structure and check digit, random UUID4 folios, 1 to 5 line items, 16 % IVA, plus the noise a real CFDI carries (serie and folio, certificate numbers, a certification date that differs from the issue date, the amount in words, digital seals and the cadena original that repeats the UUID next to another RFC).

Five layouts are included. **A to D are used for training; E is held out** and only appears in evaluation. `synth/scan.py` turns a digital PDF into an image-only scan with random severity: 150 to 300 dpi, up to 4 degrees of skew, shadow gradient, paper tint, Gaussian and salt and pepper noise, blur and JPEG compression.

| Split | Invoices | Layouts | Use |
|---|---:|---|---|
| train | 240 digital + 120 scanned | A to D | NER training (10 % held for early stopping) |
| dev | 20 scanned | A to D | preprocessing choices only |
| eval | 40 digital + the same 40 scanned | A to E, 8 each | every number in this README |

Labels come from the generator, so they are exact by construction. For NER training, gold values are located in the text by exact search on digital text and by fuzzy alignment (rapidfuzz) on OCR text. 3,436 of 3,590 expected spans were found; the rest were unreadable in the OCR output and were left unlabeled.

## Quick start

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-spa     # macOS: brew install tesseract tesseract-lang
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download es_core_news_md

doculens extract samples/scanned_layout_B.pdf             # JSON to stdout
doculens serve                                            # API and demo on http://127.0.0.1:8000
pytest -q
```

With Docker:

```bash
docker build -t doculens .
docker run -p 8000:8000 doculens
curl -F "file=@samples/digital_layout_A.pdf" "http://localhost:8000/extract?method=hybrid"
```

`/extract` takes `method=hybrid|ner|regex` and `preprocess=true|false`, so the demo page can show the effect of each choice on the same file.

### Reproduce the numbers

```bash
pip install -e ".[dev]"
make data     # generate train, dev and eval PDFs (about 40 s)
make cache    # text layers and OCR under 8 preprocessing variants (about 3.5 min on 4 cores)
make train    # spaCy NER (about 3.5 min on CPU)
make eval     # results/metrics.json and figures
python scripts/tune_preprocessing.py   # dev split comparison
```

## Optional: classic pipeline vs Claude

`src/doculens/llm.py` and `scripts/compare_llm.py` send the same cleaned text to Claude with structured outputs (a Pydantic schema) and score the answers with the same metric, recording latency and cost from the reported token usage. The script uses `claude-opus-5-5` by default (`--model` changes it) with low effort and server-side refusal fallback enabled.

**This comparison has not been run yet**, because the project runs on a zero budget, so there are no LLM numbers here. To run it: `pip install -e ".[llm]"`, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`, then `python scripts/compare_llm.py`. At list prices (USD 4 per million input tokens and 20 per million output tokens for Claude Opus 5.5), an invoice text of about 1,600 characters (roughly 1,000 input tokens with the prompt) and about 400 output tokens would cost around one US cent. That is a back-of-the-envelope estimate, not a measurement; the script reports the real usage.

## Limitations

* **Synthetic data.** Real invoices have more layouts, logos, stamps, handwriting, multi-page tables, photos taken at an angle and low-quality faxes. The scan simulator covers some of that, not all of it. The next step is a hand-labeled set of real invoices of my own.
* **The regex rules were written by someone who had seen every layout,** including E. Their perfect score on digital PDFs is therefore optimistic. The held-out layout is a fair test for the NER only.
* **Small eval set.** 40 invoices per condition means one invoice moves a field's F1 by about 2 to 3 points.
* **16 % IVA only.** The border-region 8 % rate, IEPS, withholdings (retenciones) and foreign currency are not handled yet.
* **Single-page invoices.** Multi-page PDFs are read page by page and concatenated, but line items split across pages were not evaluated.

## Repository layout

```
src/doculens/          detect, preprocess, ocr, clean, patterns, rfc, extract, ner, pipeline, api, llm, evaluate
src/doculens/synth/    invoice generator and scan simulator
scripts/               build_dataset, cache_text, tune_preprocessing, train_ner, evaluate, compare_llm
models/cfdi_ner/       trained NER weights (3.9 MB, uses es_core_news_md vectors at load time)
results/               metrics.json, figures, dev preprocessing comparison
samples/               4 synthetic invoices (2 digital, 2 scanned) with labels
tests/                 pytest suite
```

## License

MIT
