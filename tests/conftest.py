import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
MODEL_DIR = ROOT / "models" / "cfdi_ner"

requires_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def _has_spacy_model() -> bool:
    try:
        import spacy

        return spacy.util.is_package("es_core_news_md") and (MODEL_DIR / "model").exists()
    except Exception:
        return False


requires_ner = pytest.mark.skipif(not _has_spacy_model(), reason="es_core_news_md or trained model missing")


@pytest.fixture(scope="session")
def sample_labels() -> dict:
    return json.loads((SAMPLES / "labels.json").read_text(encoding="utf-8"))
