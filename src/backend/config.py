# SortSmart - COMP258 Neural Networks Group Project
# Member 3: Amirreza Naseri Dalfard - Backend & Model-Persistence Engineer
#
# All backend settings live here, so no value is duplicated across files.
# Every setting can be overridden with an environment variable (see .env.example).

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Must match the order used by Member 2 during training
# (image_dataset_from_directory sorts class folders alphabetically).
CLASS_NAMES: tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)

# Only these real image formats are accepted (checked from the file bytes,
# not only from the Content-Type header sent by the browser).
ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png"}
)

# Protects the server from "decompression bomb" images
# (tiny files that expand to huge pixel arrays).
MAX_IMAGE_PIXELS = 40_000_000


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def _env_list(name: str, default: str) -> list[str]:
    value = os.getenv(name) or default
    return [item.strip() for item in value.split(",") if item.strip()]


def _default_model_path() -> Path:
    value = os.getenv("MODEL_PATH")
    if not value:
        return PROJECT_ROOT / "models" / "sortsmart.keras"
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    model_path: Path = field(default_factory=_default_model_path)
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env_float("MAX_UPLOAD_MB", 5) * 1024 * 1024)
    )
    low_confidence_threshold: float = field(
        default_factory=lambda: _env_float("LOW_CONFIDENCE_THRESHOLD", 0.60)
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _env_list(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        )
    )
