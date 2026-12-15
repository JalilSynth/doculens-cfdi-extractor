"""Turn a digital PDF into a realistic scanned PDF (image only, no text layer).

Degradations: lower resolution, rotation (skew), uneven lighting from a
shadow gradient, paper tint, Gaussian and salt and pepper noise, blur and
JPEG compression. Each scan gets a random severity so the set covers clean
office scans and poor phone captures.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pymupdf


def degrade(gray: np.ndarray, rng: random.Random, severity: float) -> np.ndarray:
    h, w = gray.shape
    img = gray.astype(np.float32)

    tint = rng.uniform(0, 25) * severity
    img = img * (1 - tint / 255) + tint * 0.6

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(angle) * xx / w + np.sin(angle) * yy / h)
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-6)
    shadow = 1 - severity * rng.uniform(0.25, 0.6) * ramp
    img = img * shadow

    img += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4 + 14 * severity, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    if severity > 0.3:
        k = rng.choice([3, 3, 5]) if severity > 0.7 else 3
        img = cv2.GaussianBlur(img, (k, k), 0)

    nrng = np.random.default_rng(rng.randrange(1 << 30))
    amount = 0.001 + 0.006 * severity
    mask = nrng.random(img.shape)
    img[mask < amount / 2] = 0
    img[mask > 1 - amount / 2] = 255

    skew = rng.uniform(-1, 1) * (0.5 + 3.5 * severity)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
    border = int(np.median(img[:20, :20]))
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)

    quality = int(85 - 45 * severity)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def scan_pdf(src: Path, dst: Path, rng: random.Random, severity: float | None = None) -> float:
    """Write an image only version of src to dst. Returns the severity used."""
    if severity is None:
        severity = rng.uniform(0.1, 1.0)
    dpi = int(rng.choice([150, 200, 200, 300]) if severity < 0.6 else rng.choice([150, 200]))
    doc = pymupdf.open(src)
    out = pymupdf.open()
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        noisy = degrade(gray, rng, severity)
        ok, jpg = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        new_page = out.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, stream=jpg.tobytes())
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, deflate=True)
    return severity
