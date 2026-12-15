"""Page rendering and Tesseract OCR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymupdf
import pytesseract

from doculens.preprocess import PreprocessConfig, preprocess

TESS_CONFIG = "--oem 1 --psm 4 -c preserve_interword_spaces=1"


@dataclass
class OcrResult:
    text: str
    mean_confidence: float
    info: dict


def page_image(page: pymupdf.Page, dpi: int | None = None) -> tuple[np.ndarray, int]:
    """Return the page as a grayscale array.

    For a scanned page that holds a single image, the image is extracted at its
    native resolution so no detail is lost or invented by resampling.
    """
    if dpi is None:
        images = page.get_images(full=True)
        if len(images) == 1:
            xref = images[0][0]
            pix = pymupdf.Pixmap(page.parent, xref)
            if pix.n - pix.alpha != 1:
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
            native_dpi = int(round(pix.width / (page.rect.width / 72)))
            return arr.copy(), native_dpi
        dpi = 300
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy(), dpi


def ocr_image(gray: np.ndarray, lang: str = "spa") -> OcrResult:
    data = pytesseract.image_to_data(gray, lang=lang, config=TESS_CONFIG, output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, w in zip(data["conf"], data["text"], strict=True) if w.strip() and float(c) >= 0]
    lines: dict[tuple, list[str]] = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
    return OcrResult(text=text, mean_confidence=float(np.mean(confs)) if confs else 0.0, info={})


def ocr_page(page: pymupdf.Page, use_preprocessing: bool = True, cfg: PreprocessConfig | None = None,
             lang: str = "spa") -> OcrResult:
    gray, dpi = page_image(page)
    info: dict = {"source_dpi": dpi}
    if use_preprocessing:
        gray, pinfo = preprocess(gray, dpi=dpi, cfg=cfg)
        info.update(pinfo)
    result = ocr_image(gray, lang=lang)
    result.info = info
    return result
