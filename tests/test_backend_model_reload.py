# SortSmart - Real saved-model reload tests
# Member 3: Amirreza Naseri Dalfard
#
# Uses the real models/sortsmart.keras from Member 2 (skipped if absent).
# Run: python -m pytest tests/test_backend_model_reload.py -v

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.backend.config import CLASS_NAMES
from src.backend.model_service import ModelService

EXPECTED_SHA256 = "e69c047f954ba19410e19d78610b5159716ceb53e5f114085b8d2dbc55c01b3f"


@pytest.fixture(scope="module")
def real_service(real_model_path):
    service = ModelService(real_model_path)
    service.load()
    return service


def test_model_file_is_member2_final_model(real_model_path):
    digest = hashlib.sha256(real_model_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256


def test_real_model_contract(real_service):
    assert real_service.is_loaded
    assert real_service.image_size == (224, 224)
    assert tuple(real_service.model.input_shape) == (None, 224, 224, 3)
    assert tuple(real_service.model.output_shape) == (None, 6)


def test_real_model_returns_valid_probabilities(real_service, make_image):
    result = real_service.predict(make_image("JPEG"))
    probabilities = np.array([result["probabilities"][name] for name in CLASS_NAMES])
    assert probabilities.shape == (6,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert abs(probabilities.sum() - 1.0) < 1e-4
    assert result["class"] in CLASS_NAMES


def test_inference_is_deterministic(real_service, make_image):
    # Augmentation layers inside the model must be OFF at inference time.
    data = make_image("PNG")
    first = real_service.predict(data)["probabilities"]
    second = real_service.predict(data)["probabilities"]
    assert first == pytest.approx(second, abs=1e-6)


def test_second_independent_load_gives_same_result(real_model_path, real_service, make_image):
    data = make_image("PNG")
    fresh = ModelService(real_model_path)
    fresh.load()
    assert fresh.predict(data)["probabilities"] == pytest.approx(
        real_service.predict(data)["probabilities"], abs=1e-6
    )


def test_backend_matches_member2_reference_predictor(real_model_path, real_service, make_image):
    from src.training.member2_predict import SortSmartPredictor

    data = make_image("PNG")  # lossless, so both decoders see identical pixels
    reference = SortSmartPredictor(real_model_path).predict(data)
    ours = real_service.predict(data)
    assert ours["class"] == reference["class"]
    assert ours["probabilities"] == pytest.approx(reference["probabilities"], abs=1e-4)
