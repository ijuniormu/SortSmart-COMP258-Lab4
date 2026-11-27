# SortSmart - Backend API and Model Persistence (Member 3)

**Author:** Amirreza Naseri Dalfard
**Role:** Backend & Model-Persistence Engineer
**Course:** COMP258 Neural Networks - Group 5

## 1. What this part does

A FastAPI service loads Member 2's saved model (`models/sortsmart.keras`)
**once at startup** and serves predictions to the React frontend (Member 4)
and the GenAI feature (Member 5). The model is never retrained by the backend.

| File | Responsibility |
|---|---|
| `src/backend/config.py` | All settings (model path, upload limit, 60% threshold, CORS) |
| `src/backend/model_service.py` | Model loading, image validation, preprocessing, inference |
| `src/backend/schemas.py` | JSON response formats (the API contract) |
| `src/backend/main.py` | HTTP endpoints and error handling only |
| `src/training/verify_reload.py` | Saved-model reload verification and evidence |
| `tests/test_backend_*.py` | Automated tests |

Model loading/inference (`model_service.py`) is separated from request
handling (`main.py`), as the project requirements ask.

## 2. Run

From the project root, with the virtual environment active:

    python -m uvicorn src.backend.main:app --reload --port 8000

- Health check: http://127.0.0.1:8000/health
- Interactive docs (try `/predict` in the browser): http://127.0.0.1:8000/docs

## 3. API contract

### GET /health

`200` when the model is loaded:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_file": "sortsmart.keras",
  "input_size": [224, 224],
  "classes": ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
}
```

`503` with `"status": "model_not_loaded"` and `"model_loaded": false` if the
model could not be loaded. The server still starts, so the problem is visible.

### POST /predict

Request: `multipart/form-data` with one field named **`file`** (JPEG or PNG, max 5 MB).

`200` response:

```json
{
  "class": "plastic",
  "confidence": 0.94,
  "low_confidence": false,
  "low_confidence_threshold": 0.6,
  "probabilities": {
    "cardboard": 0.01, "glass": 0.03, "metal": 0.01,
    "paper": 0.005, "plastic": 0.94, "trash": 0.005
  }
}
```

- `confidence` is the highest probability (0-1). Multiply by 100 for a percentage.
- `low_confidence` is `true` when `confidence < 0.60`. Frontend and GenAI
  should use this flag instead of hard-coding their own threshold.
- `probabilities` always contains all six classes in training order.

Errors always return `{"detail": "<message>"}`:

| Code | When |
|---|---|
| 400 | Empty, corrupted or truncated image |
| 413 | File larger than 5 MB |
| 415 | Not JPEG/PNG (checked from the file bytes, not only the header) |
| 422 | No `file` field in the request |
| 503 | Model not loaded |

Frontend example:

```js
const form = new FormData();
form.append("file", selectedFile);
const res = await fetch("http://127.0.0.1:8000/predict", { method: "POST", body: form });
const data = await res.json();
if (!res.ok) showError(data.detail); else showResult(data.class, data.confidence);
```

## 4. Preprocessing contract (matches Member 2)

Verified by opening `models/sortsmart.keras`: input `(None, 224, 224, 3)`;
the MobileNetV2 normalisation (`x / 127.5 - 1`) and augmentation layers are
inside the model. The backend therefore:

1. validates the file is a real JPEG/PNG and fully decodable;
2. applies EXIF orientation (phone photos), converts to RGB
   (transparent areas become white);
3. resizes to 224 x 224 with `tf.image.resize(method="bilinear")`, the same call as training;
4. sends float32 pixels **0-255 without normalising** (to avoid double normalisation);
5. runs the model with `training=False`, so augmentation is off and results are deterministic.

## 5. Model persistence evidence

    python -m src.training.verify_reload

or, without the dataset:

    python -m src.training.verify_reload --images path/to/photo1.jpg path/to/photo2.png

It checks the SHA-256 against Member 2's record, loads the model from disk
twice, confirms six valid probabilities summing to 1, identical results
after the second load, and agreement with Member 2's reference predictor.
Evidence: `outputs/member3_reload_verification.json`.

## 6. Tests

    python -m pytest tests/test_backend_api.py tests/test_backend_preprocessing.py tests/test_backend_model_reload.py -v

API tests use a tiny stand-in model with the same input/output contract, so
they run quickly; `test_backend_model_reload.py` uses the real model.

## 7. AI-assisted development (Specify -> Generate -> Inspect -> Test -> Refine)

- **Specify:** contract taken from Member 2's final deployment spec and
  confirmed against the saved model's own configuration.
- **Generate:** initial code drafted with an AI assistant.
- **Inspect:** reviewed by Member 3; issues found in review: EXIF rotation,
  double-normalisation risk, `assert`-based validation in the reference code.
- **Test:** automated tests above plus manual `curl`/Swagger checks.
- **Refine:** <add anything you changed after running the tests>

## 8. Known limitations

- Single-process server; suitable for the demo, not production load.
- The model only knows six TrashNet classes; any other object is still
  forced into one of them (low confidence helps flag this).
- Upload limit and threshold are configurable in `.env` (see `.env.example`).
