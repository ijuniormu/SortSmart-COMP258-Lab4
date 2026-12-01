import csv
import json
import os
from pathlib import Path

os.environ["USE_TF"] = "0"

import numpy as np
import tensorflow as tf
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["rag", "project_info", "safe_fallback"]


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [row["text"] for row in rows], [row["label"] for row in rows]


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    texts, labels = load_csv(ROOT / "data" / "router_examples.csv")
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    y = np.array([label_to_id[label] for label in labels], dtype="int32")

    embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    encoder = SentenceTransformer(embedding_model)
    x = np.asarray(encoder.encode(texts, normalize_embeddings=True), dtype="float32")
    order = np.random.default_rng(42).permutation(len(x))
    x, y = x[order], y[order]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(x.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        x,
        y,
        validation_split=0.2,
        epochs=80,
        batch_size=8,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )
        ],
    )

    output = ROOT / "artifacts" / "router"
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "router.keras")
    metadata = {
        "labels": LABELS,
        "embedding_model": embedding_model,
        "training_examples": len(texts),
        "embedding_dimension": int(x.shape[1]),
        "confidence_threshold": 0.55,
    }
    (output / "router_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved trained router with {len(texts)} examples to {output}")


if __name__ == "__main__":
    main()
