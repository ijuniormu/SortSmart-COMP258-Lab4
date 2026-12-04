# SortSmart - Backend API tests
# Member 3: Amirreza Naseri Dalfard
#
# Run: python -m pytest tests/test_backend_api.py -v

from __future__ import annotations

import io
import math

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.backend.config import CLASS_NAMES, Settings
from src.backend.main import create_app
from src.backend.model_service import ModelService


def make_client(model_path, **settings_overrides) -> TestClient:
    settings = Settings(model_path=model_path, **settings_overrides)
    service = ModelService(
        settings.model_path, CLASS_NAMES, settings.low_confidence_threshold
    )
    return TestClient(create_app(settings=settings, model_service=service))


@pytest.fixture
def client(dummy_model_path):
    # "with" runs the startup code, which loads the model once
    with make_client(dummy_model_path) as test_client:
        yield test_client


# ---------- /health ----------

def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["input_size"] == [224, 224]
    assert body["classes"] == list(CLASS_NAMES)


def test_health_reports_missing_model(tmp_path):
    with make_client(tmp_path / "missing.keras") as test_client:
        response = test_client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


# ---------- /predict: valid uploads ----------

def assert_valid_prediction(body: dict, threshold: float = 0.60) -> None:
    assert set(body) == {
        "class",
        "confidence",
        "low_confidence",
        "low_confidence_threshold",
        "probabilities",
    }
    probabilities = body["probabilities"]
    assert list(probabilities) == list(CLASS_NAMES)  # same order as training
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-4)
    assert body["class"] == max(probabilities, key=probabilities.get)
    assert math.isclose(body["confidence"], probabilities[body["class"]])
    assert body["low_confidence"] == (body["confidence"] < threshold)


def test_predict_jpeg(client, make_image):
    files = {"file": ("bottle.jpg", make_image("JPEG"), "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    assert_valid_prediction(response.json())


def test_predict_png_with_transparency(client, make_image):
    files = {"file": ("item.png", make_image("PNG", mode="RGBA"), "image/png")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    assert_valid_prediction(response.json())


def test_predict_grayscale_png(client, make_image):
    files = {"file": ("item.png", make_image("PNG", mode="L"), "image/png")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    assert_valid_prediction(response.json())


def test_low_confidence_flag_uses_threshold(dummy_model_path, make_image):
    # threshold 1.01 can never be reached, so every result is "low confidence"
    with make_client(dummy_model_path, low_confidence_threshold=1.01) as test_client:
        files = {"file": ("a.jpg", make_image("JPEG"), "image/jpeg")}
        body = test_client.post("/predict", files=files).json()
    assert body["low_confidence"] is True
    assert body["low_confidence_threshold"] == 1.01


# ---------- /predict: invalid uploads ----------

def test_predict_without_file_is_rejected(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_predict_rejects_non_image_content_type(client):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 415


def test_predict_rejects_empty_file(client):
    files = {"file": ("empty.jpg", b"", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400


def test_predict_rejects_corrupted_image(client):
    files = {"file": ("broken.jpg", b"this is not really a jpeg", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "detail" in response.json()


def test_predict_rejects_truncated_image(client, make_image):
    data = make_image("JPEG", size=(800, 600))
    files = {"file": ("cut.jpg", data[: len(data) // 2], "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400


def test_predict_rejects_gif_disguised_as_png(client):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buffer, format="GIF")
    files = {"file": ("fake.png", buffer.getvalue(), "image/png")}
    response = client.post("/predict", files=files)
    assert response.status_code == 415


def test_predict_rejects_oversized_file(dummy_model_path, make_image):
    with make_client(dummy_model_path, max_upload_bytes=100) as test_client:
        files = {"file": ("big.png", make_image("PNG", size=(400, 400)), "image/png")}
        response = test_client.post("/predict", files=files)
    assert response.status_code == 413


def test_predict_when_model_missing_returns_503(tmp_path, make_image):
    with make_client(tmp_path / "missing.keras") as test_client:
        files = {"file": ("a.jpg", make_image("JPEG"), "image/jpeg")}
        response = test_client.post("/predict", files=files)
    assert response.status_code == 503


# ---------- frontend access ----------

def test_cors_allows_vite_dev_server(client):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_model_is_loaded_once_not_per_request(dummy_model_path, make_image):
    settings = Settings(model_path=dummy_model_path)
    service = ModelService(dummy_model_path)
    calls = {"count": 0}
    original_load = service.load

    def counting_load():
        calls["count"] += 1
        original_load()

    service.load = counting_load
    with TestClient(create_app(settings=settings, model_service=service)) as test_client:
        for _ in range(3):
            files = {"file": ("a.jpg", make_image("JPEG"), "image/jpeg")}
            assert test_client.post("/predict", files=files).status_code == 200
    assert calls["count"] == 1
