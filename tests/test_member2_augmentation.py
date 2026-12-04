# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Augmentation and backend compatibility tests

import json
import numpy as np
import pytest

from src.training.train import (
    CLASS_NAMES,
    IMG_SIZE,
    NUM_CLASSES,
    MODEL_PATH,
    create_augmentation,
    build_model,
    keras
)


@pytest.fixture(scope="module")
def augmented_model():

    model, backbone = build_model(
        use_augmentation=True
    )

    return model, backbone


@pytest.fixture(scope="module")
def sample_images():

    rng = np.random.default_rng(42)

    return rng.uniform(
        0, 255,
        size=(4, *IMG_SIZE, 3)
    ).astype(np.float32)


# Test 1: Required augmentation layers

def test_augmentation_layers():

    augmentation = create_augmentation()

    names = [
        type(layer).__name__
        for layer in augmentation.layers
    ]

    assert names == [
        "RandomFlip",
        "RandomRotation",
        "RandomZoom"
    ]


# Test 2: Training images are transformed

def test_training_augmentation(sample_images):

    augmentation = create_augmentation()

    transformed = augmentation(
        sample_images,
        training=True
    ).numpy()

    assert transformed.shape == sample_images.shape

    assert not np.allclose(
        transformed,
        sample_images
    )

    assert np.all(np.isfinite(transformed))


# Test 3: Validation and inference remain unchanged

def test_inference_augmentation_disabled(sample_images):

    augmentation = create_augmentation()

    transformed = augmentation(
        sample_images,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        transformed,
        sample_images,
        atol=1e-6
    )


# Test 4: Augmented model architecture

def test_augmented_architecture(augmented_model):

    model, backbone = augmented_model

    assert backbone.trainable is False

    assert model.input_shape == (
        None, 128, 128, 3
    )

    assert model.output_shape == (
        None, NUM_CLASSES
    )

    assert model.get_layer(
        "data_augmentation"
    ) is not None

    trainable_parameters = sum(
        np.prod(weight.shape)
        for weight in model.trainable_weights
    )

    assert trainable_parameters == 7686


# Test 5: Augmented model prediction probabilities

def test_augmented_probabilities(
    augmented_model,
    sample_images
):

    model, _ = augmented_model

    predictions = model(
        sample_images,
        training=False
    ).numpy()

    assert predictions.shape == (4, 6)

    assert np.all(np.isfinite(predictions))

    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)

    np.testing.assert_allclose(
        predictions.sum(axis=1),
        np.ones(4),
        atol=1e-5
    )


# Test 6: Deterministic augmented model inference

def test_augmented_deterministic_inference(
    augmented_model,
    sample_images
):

    model, _ = augmented_model

    first = model(
        sample_images,
        training=False
    ).numpy()

    second = model(
        sample_images,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        first,
        second,
        atol=1e-6
    )


# Test 7: Augmented model persistence

def test_augmented_save_reload(
    tmp_path,
    augmented_model,
    sample_images
):

    model, _ = augmented_model

    original = model(
        sample_images,
        training=False
    ).numpy()

    path = tmp_path / "augmented_verification.keras"

    model.save(path)

    reloaded = keras.models.load_model(
        path,
        compile=False
    )

    restored = reloaded(
        sample_images,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        original,
        restored,
        rtol=1e-5,
        atol=1e-6
    )


# Test 8: Selected model backend prediction contract

def test_selected_model_backend_contract(
    sample_images
):

    assert MODEL_PATH.is_file()

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    assert model.input_shape == (
        None, 224, 224, 3
    )

    assert model.output_shape == (
        None, 6
    )

    probabilities = model(
        np.random.default_rng(42).uniform(0, 255, size=(1, 224, 224, 3)).astype(np.float32),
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

    result = {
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

    assert result["class"] in CLASS_NAMES

    assert 0 <= result["confidence"] <= 1

    assert list(
        result["probabilities"]
    ) == CLASS_NAMES

    assert result["confidence"] == max(
        result["probabilities"].values()
    )

    json.dumps(result, allow_nan=False)
