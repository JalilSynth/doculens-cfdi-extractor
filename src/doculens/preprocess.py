"""OpenCV preprocessing for scanned pages before OCR.

Steps: grayscale, denoise, flatten lighting, deskew, and optional binarization. Each step can be
switched off so its effect on OCR can be measured on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    """Defaults were chosen on the dev split (see scripts/tune_preprocessing.py).

    Binarization and upscaling are available but off by default: on the dev
    scans both made Tesseract worse, because its LSTM engine runs its own
    thresholding and loses detail when given a hard black and white image.
    """

    upscale: bool = False
    invert_dark: bool = True
    denoise: bool = True
    flatten_light: bool = True
    deskew: bool = True
    binarize: bool = False
    denoise_strength: int = 0
    binarize_method: str = "otsu"
    binarize_c: int = 10
    upscale_below_dpi: int = 250


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, strength: int = 7) -> np.ndarray:
    """Remove salt and pepper specks, then smooth sensor noise while keeping strokes."""
    out = cv2.medianBlur(gray, 3)
    if strength <= 0:
        return out
    return cv2.fastNlMeansDenoising(out, None, h=strength, templateWindowSize=7, searchWindowSize=21)


def invert_dark_regions(gray: np.ndarray, threshold: int = 110) -> np.ndarray:
    """Invert large dark areas such as colored header bands, so light text on a
    dark background becomes dark text on a light one before flattening."""
    small = cv2.resize(gray, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(small, 9)
    mask_small = (background < threshold).astype(np.uint8)
    if not mask_small.any():
        return gray
    mask = cv2.resize(mask_small, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = gray.copy()
    out[mask] = 255 - out[mask]
    return out


def flatten_light(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper background to remove shadows and tint."""
    k = max(15, (gray.shape[1] // 40) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    background = cv2.medianBlur(background, 21)
    norm = cv2.divide(gray, background, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def estimate_skew(gray: np.ndarray) -> float:
    """Estimate the text angle in degrees from the dominant direction of text lines.

    Text pixels are smeared horizontally into line blobs, and the median angle
    of the long, thin blobs gives the skew. This is more robust than a single
    minAreaRect over the whole page, which borders and logos can dominate.
    """
    small = gray
    scale = 1.0
    if gray.shape[1] > 1400:
        scale = 1400 / gray.shape[1]
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    smear = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
    contours, _ = cv2.findContours(smear, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles, weights = [], []
    for c in contours:
        (_, _), (w, h), a = cv2.minAreaRect(c)
        if w < h:
            w, h = h, w
        if w < 60 or h < 3 or w / max(h, 1) < 5:
            continue
        angles.append(((a + 45) % 90) - 45)
        weights.append(w)
    if not angles:
        return 0.0
    order = np.argsort(angles)
    cum = np.cumsum(np.array(weights)[order])
    return float(np.array(angles)[order][np.searchsorted(cum, cum[-1] / 2)])


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def binarize(gray: np.ndarray, method: str = "otsu", c: int = 10) -> np.ndarray:
    """Global Otsu threshold (works well once lighting is flattened) or adaptive Gaussian."""
    if method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw
    block = max(31, (gray.shape[1] // 50) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def preprocess(img: np.ndarray, dpi: int = 300, cfg: PreprocessConfig | None = None) -> tuple[np.ndarray, dict]:
    cfg = cfg or PreprocessConfig()
    info: dict = {}
    gray = to_gray(img)
    if cfg.upscale and dpi < cfg.upscale_below_dpi:
        factor = 300 / dpi
        gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        info["upscaled_from_dpi"] = dpi
    if cfg.invert_dark:
        gray = invert_dark_regions(gray)
    if cfg.denoise:
        gray = denoise(gray, cfg.denoise_strength)
    if cfg.flatten_light:
        gray = flatten_light(gray)
    if cfg.deskew:
        angle = estimate_skew(gray)
        info["skew_deg"] = round(angle, 2)
        if abs(angle) > 0.15:
            gray = rotate(gray, angle)
    if cfg.binarize:
        gray = binarize(gray, cfg.binarize_method, cfg.binarize_c)
    return gray, info
