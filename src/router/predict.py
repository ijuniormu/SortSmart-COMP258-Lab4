import json
import os
from pathlib import Path

os.environ["USE_TF"] = "0"

import numpy as np
import tensorflow as tf
from sentence_transformers import SentenceTransformer


class NeuralRouter:
    """Keras MLP route selector using sentence embeddings as input."""

    def __init__(self) -> None:
        root = Path(__file__).resolve().parents[2]
        folder = root / "artifacts" / "router"
        self.metadata = json.loads(
            (folder / "router_metadata.json").read_text(encoding="utf-8")
        )
        self.model = tf.keras.models.load_model(folder / "router.keras", compile=False)
        self.encoder = SentenceTransformer(self.metadata["embedding_model"])

    def route(self, text: str) -> dict:
        vector = self.encoder.encode([text], normalize_embeddings=True)
        probabilities = self.model.predict(
            np.asarray(vector, dtype="float32"), verbose=0
        )[0]
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        label = self.metadata["labels"][index]

        if confidence < self.metadata["confidence_threshold"]:
            label = "safe_fallback"

        return {
            "route": label,
            "confidence": round(confidence, 4),
            "probabilities": {
                name: round(float(value), 4)
                for name, value in zip(self.metadata["labels"], probabilities)
            },
        }
