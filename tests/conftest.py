# SortSmart - shared pytest fixtures
# Member 3: Amirreza Naseri Dalfard
#
# Backend tests use a tiny stand-in model with the SAME input/output
# contract as sortsmart.keras (224x224x3 -> 6 softmax), so they run fast
# and do not depend on the large trained model. The real model is tested
# separately in test_backend_model_reload.py.

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REAL_MODEL_PATH = PROJECT_ROOT / "models" / "sortsmart.keras"


@pytest.fixture(scope="session")
def dummy_model_path(tmp_path_factory) -> Path:
    from tensorflow import keras

    keras.utils.set_random_seed(42)
    inputs = keras.Input(shape=(224, 224, 3))
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(6, activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    path = tmp_path_factory.mktemp("models") / "dummy.keras"
    model.save(str(path))
    return path


@pytest.fixture(scope="session")
def real_model_path() -> Path:
    if not REAL_MODEL_PATH.is_file():
        pytest.skip("models/sortsmart.keras is not present")
    return REAL_MODEL_PATH


@pytest.fixture
def make_image():
    """Return image bytes, e.g. make_image("JPEG", (512, 384), "RGB")."""

    def _make(fmt: str = "JPEG", size=(512, 384), mode: str = "RGB", exif=None) -> bytes:
        background = {"RGB": (200, 120, 40), "RGBA": (200, 120, 40, 128), "L": 150}[mode]
        block = {"RGB": (20, 60, 220), "RGBA": (20, 60, 220, 255), "L": 0}[mode]
        image = Image.new(mode, size, background)
        # draw a block so the picture is not a single flat colour
        box = (size[0] // 4, size[1] // 4, size[0] // 2, size[1] // 2)
        ImageDraw.Draw(image).rectangle(box, fill=block)
        buffer = io.BytesIO()
        kwargs = {"exif": exif} if exif is not None else {}
        image.save(buffer, format=fmt, **kwargs)
        return buffer.getvalue()

    return _make
