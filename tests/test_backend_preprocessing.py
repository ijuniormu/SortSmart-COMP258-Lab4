# SortSmart - Backend preprocessing tests
# Member 3: Amirreza Naseri Dalfard
#
# These guard the most dangerous silent bug: a preprocessing mismatch
# between training (Member 2) and the backend (Member 3).
# Run: python -m pytest tests/test_backend_preprocessing.py -v

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.backend.config import CLASS_NAMES
from src.backend.model_service import ImageValidationError, ModelService, load_rgb_image


@pytest.fixture(scope="module")
def service(dummy_model_path):
    model_service = ModelService(dummy_model_path)
    model_service.load()
    return model_service


def test_class_names_match_member2():
    from src.training.member2_predict import CLASS_NAMES as MEMBER2_CLASS_NAMES

    assert list(CLASS_NAMES) == list(MEMBER2_CLASS_NAMES)


def test_preprocess_shape_and_dtype(service, make_image):
    batch = service.preprocess(make_image("JPEG", size=(512, 384)))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32


def test_preprocess_keeps_0_to_255_range(service, make_image):
    # The saved model normalises internally, so the backend must NOT.
    batch = service.preprocess(make_image("PNG", size=(300, 300)))
    assert batch.min() >= 0.0
    assert batch.max() <= 255.0
    assert batch.max() > 1.5, "pixels look already normalised - double normalisation bug"


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_non_rgb_images_become_three_channels(service, make_image, mode):
    batch = service.preprocess(make_image("PNG", mode=mode))
    assert batch.shape[-1] == 3


def test_transparent_areas_become_white():
    import io

    image = Image.new("RGBA", (10, 10), (0, 0, 0, 0))  # fully transparent
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    rgb = load_rgb_image(buffer.getvalue())
    assert rgb.mode == "RGB"
    assert rgb.getpixel((5, 5)) == (255, 255, 255)


def test_exif_rotation_is_applied(make_image):
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation tag: "rotate 90 degrees" (typical phone photo)
    data = make_image("JPEG", size=(400, 200), exif=exif.tobytes())
    rgb = load_rgb_image(data)
    assert rgb.size == (200, 400)  # width and height swapped = upright


def test_backend_matches_member2_reference_preprocessing(service, make_image):
    """PNG is lossless, so backend pixels must equal Member 2's TensorFlow pipeline."""
    import tensorflow as tf

    data = make_image("PNG", size=(512, 384))
    reference = tf.io.decode_image(data, channels=3, expand_animations=False)
    reference = tf.image.resize(reference, (224, 224), method="bilinear")
    reference = tf.expand_dims(tf.cast(reference, tf.float32), 0).numpy()

    np.testing.assert_allclose(service.preprocess(data), reference, atol=1e-3)


def test_empty_bytes_rejected():
    with pytest.raises(ImageValidationError):
        load_rgb_image(b"")
