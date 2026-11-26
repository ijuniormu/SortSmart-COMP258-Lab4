# SortSmart - COMP258 Neural Networks Group Project
# Member 3: Amirreza Naseri Dalfard - Backend & Model-Persistence Engineer
#
# FastAPI application: request handling only.
# Model loading and inference live in model_service.py.
#
# Run from the project root:
#     python -m uvicorn src.backend.main:app --reload --port 8000
# Interactive API docs: http://127.0.0.1:8000/docs

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import ALLOWED_CONTENT_TYPES, CLASS_NAMES, Settings
from .model_service import ImageValidationError, ModelNotLoadedError, ModelService
from .schemas import ErrorResponse, HealthResponse, PredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sortsmart.api")


def create_app(
    settings: Settings | None = None,
    model_service: ModelService | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own settings/model_service."""
    settings = settings or Settings()
    service = model_service or ModelService(
        settings.model_path,
        CLASS_NAMES,
        settings.low_confidence_threshold,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The model is loaded ONCE, when the server starts,
        # never inside a request.
        if not service.is_loaded:
            try:
                service.load()
            except Exception as exc:  # server still starts; /health reports it
                service.load_error = str(exc)
                logger.exception("Model failed to load")
        app.state.model_service = service
        yield

    app = FastAPI(
        title="SortSmart API",
        description="Household waste material classifier (COMP258, Group 5).",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.exception("Unexpected error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        loaded = service.is_loaded
        body = HealthResponse(
            status="ok" if loaded else "model_not_loaded",
            model_loaded=loaded,
            model_file=service.model_path.name,
            input_size=list(service.image_size) if service.image_size else None,
            classes=list(service.class_names),
        )
        if not loaded:
            return JSONResponse(status_code=503, content=body.model_dump())
        return body

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            400: {"model": ErrorResponse, "description": "Empty or corrupted image"},
            413: {"model": ErrorResponse, "description": "File too large"},
            415: {"model": ErrorResponse, "description": "Not a JPEG/PNG image"},
            503: {"model": ErrorResponse, "description": "Model not loaded"},
        },
    )
    def predict(file: UploadFile = File(..., description="JPEG or PNG photo")):
        # A plain "def" endpoint runs in a worker thread, so slow
        # inference does not block other requests.
        if not service.is_loaded:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "The model is not loaded. Check /health and the server log.",
            )

        content_type = (file.content_type or "").lower()
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "Only JPEG and PNG images are accepted.",
            )

        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            limit_mb = settings.max_upload_bytes / (1024 * 1024)
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"The image is larger than {limit_mb:g} MB.",
            )

        try:
            result = service.predict(data)
        except ImageValidationError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

        logger.info(
            "Prediction: %s (%.1f%%)", result["class"], result["confidence"] * 100
        )
        return result

    return app


app = create_app()
