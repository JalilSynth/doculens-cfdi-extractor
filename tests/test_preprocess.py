import cv2
import numpy as np
import pymupdf
import pytest

from doculens.preprocess import PreprocessConfig, estimate_skew, invert_dark_regions, preprocess

from .conftest import SAMPLES


def _page() -> np.ndarray:
    pix = pymupdf.open(SAMPLES / "digital_layout_A.pdf")[0].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


@pytest.mark.parametrize("angle", [-3.0, -1.0, 0.0, 1.5, 3.0])
def test_estimate_skew_recovers_rotation(angle: float):
    g = _page()
    h, w = g.shape
    rotated = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1), (w, h), borderValue=255)
    assert abs(estimate_skew(rotated) + angle) < 0.3


def test_invert_dark_regions_turns_band_light():
    g = np.full((400, 400), 240, np.uint8)
    g[:100] = 30
    g[40:60, 50:300] = 250
    out = invert_dark_regions(g)
    assert out[10, 10] > 200
    assert out[50, 100] < 60
    assert out[300, 300] == 240


def test_preprocess_returns_same_shape_without_upscale():
    g = _page()
    out, info = preprocess(g, dpi=150, cfg=PreprocessConfig())
    assert out.shape == g.shape
    assert "skew_deg" in info
