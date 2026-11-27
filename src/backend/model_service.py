# SortSmart - COMP258 Neural Networks Group Project
# Member 3: Amirreza Naseri Dalfard - Backend & Model-Persistence Engineer
#
# Model loading, image preprocessing and inference.
# This module knows nothing about HTTP; main.py handles requests.
#
# Input contract (verified against models/sortsmart.keras from Member 2):
#   - shape (1, 224, 224, 3), float32, RGB pixel values 0..255
#   - MobileNetV2 normalisation (x / 127.5 - 1) is INSIDE the saved model,
#     so this module must NOT normalise the pixels again
#   - augmentation layers are inside the model too; they are inactive
#     because inference always runs with training=False

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import ALLOWED_IMAGE_FORMATS, CLASS_NAMES, MAX_IMAGE_PIXELS

logger = logging.getLogger("sortsmart.model")


class ImageValidationError(ValueError):
    """Raised when uploaded bytes are not a usable JPEG/PNG image."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class ModelNotLoadedError(RuntimeError):
    """Raised when prediction is requested before the model is loaded."""


def load_rgb_image(image_bytes: bytes) -> Image.Image:
    """Decode bytes into an upright RGB PIL image, or raise ImageValidationError."""
    if not image_bytes:
        raise ImageValidationError("The uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError("The file is not a valid image.") from exc

    if image.format not in ALLOWED_IMAGE_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{image.format}'. Use JPEG or PNG.",
            status_code=415,
        )

    width, height = image.size
    if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
        raise ImageValidationError("The image dimensions are not supported.")

    try:
        image.load()  # forces full decoding, so truncated files fail here
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("The image file is corrupted.") from exc

    # Phone photos store rotation in EXIF metadata; apply it so the
    # model sees the object the right way up.
    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        # Put transparent areas on white instead of black
        # (TrashNet photos have light backgrounds).
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background

    return image.convert("RGB")


class ModelService:
    """Loads the saved Keras model once and runs predictions with it."""

    def __init__(
        self,
        model_path: Path | str,
        class_names: Sequence[str] = CLASS_NAMES,
        low_confidence_threshold: float = 0.60,
    ):
        self.model_path = Path(model_path)
        self.class_names = tuple(class_names)
        self.low_confidence_threshold = low_confidence_threshold
        self.model = None
        self.image_size: tuple[int, int] | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Load the model from disk and check that it matches the contract."""
        from tensorflow import keras  # imported here to keep module import light

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        model = keras.models.load_model(str(self.model_path), compile=False)

        input_shape = tuple(model.input_shape)
        output_shape = tuple(model.output_shape)
        if len(input_shape) != 4 or input_shape[-1] != 3:
            raise ValueError(f"Unexpected model input shape: {input_shape}")
        if output_shape != (None, len(self.class_names)):
            raise ValueError(
                f"Model output shape {output_shape} does not match "
                f"{len(self.class_names)} classes"
            )

        self.model = model
        self.image_size = (int(input_shape[1]), int(input_shape[2]))
        self.load_error = None
        logger.info(
            "Model loaded from %s (input %s, output %s)",
            self.model_path,
            input_shape,
            output_shape,
        )

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Bytes -> float32 array of shape (1, H, W, 3) with values 0..255."""
        import tensorflow as tf

        if self.image_size is None:
            raise ModelNotLoadedError("Model is not loaded.")

        image = load_rgb_image(image_bytes)
        array = np.asarray(image, dtype=np.uint8)

        # Same resize call as Member 2's training/reference code.
        resized = tf.image.resize(array, self.image_size, method="bilinear")
        resized = tf.cast(resized, tf.float32)
        return tf.expand_dims(resized, axis=0).numpy()

    def predict(self, image_bytes: bytes) -> dict:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded.")

        batch = self.preprocess(image_bytes)
        probabilities = np.asarray(
            self.model(batch, training=False), dtype=np.float64
        )[0]

        if probabilities.shape != (len(self.class_names),):
            raise RuntimeError(f"Unexpected prediction shape {probabilities.shape}")
        if not np.all(np.isfinite(probabilities)):
            raise RuntimeError("Model returned non-finite probabilities.")
        if abs(float(probabilities.sum()) - 1.0) > 1e-3:
            raise RuntimeError("Model probabilities do not sum to 1.")

        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])

        return {
            "class": self.class_names[index],
            "confidence": confidence,
            "low_confidence": confidence < self.low_confidence_threshold,
            "low_confidence_threshold": self.low_confidence_threshold,
            "probabilities": {
                name: float(value)
                for name, value in zip(self.class_names, probabilities)
            },
        }
