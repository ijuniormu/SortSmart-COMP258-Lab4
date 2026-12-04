# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Reference inference implementation for backend integration

from pathlib import Path
import argparse
import json
import numpy as np
import tensorflow as tf

from tensorflow import keras


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "sortsmart.keras"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

IMG_SIZE = (224, 224)


class SortSmartPredictor:

    def __init__(self, model_path=MODEL_PATH):

        self.model = keras.models.load_model(
            model_path,
            compile=False
        )

        input_shape = self.model.input_shape

        if (
            len(input_shape) != 4
            or input_shape[-1] != 3
            or tuple(input_shape[1:3]) not in (
                (128, 128),
                (224, 224)
            )
        ):
            raise ValueError(
                f"Unsupported model input shape: {input_shape}"
            )

        self.image_size = tuple(input_shape[1:3])

        assert self.model.output_shape == (
            None, 6
        )

    def preprocess(self, image_bytes):

        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )

        image = tf.image.resize(
            image,
            self.image_size,
            method="bilinear"
        )

        image = tf.cast(image, tf.float32)

        return tf.expand_dims(image, axis=0)

    def predict(self, image_bytes):

        image = self.preprocess(image_bytes)

        probabilities = self.model(
            image,
            training=False
        ).numpy()[0]

        assert np.all(np.isfinite(probabilities))
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

        np.testing.assert_allclose(
            probabilities.sum(),
            1.0,
            atol=1e-5
        )

        index = int(np.argmax(probabilities))

        return {
            "class": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {
                name: float(value)
                for name, value in zip(
                    CLASS_NAMES,
                    probabilities
                )
            }
        }


def main():

    parser = argparse.ArgumentParser(
        description="SortSmart reference prediction"
    )

    parser.add_argument(
        "image",
        type=Path
    )

    args = parser.parse_args()

    predictor = SortSmartPredictor()

    result = predictor.predict(
        args.image.read_bytes()
    )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))


if __name__ == "__main__":
    main()
