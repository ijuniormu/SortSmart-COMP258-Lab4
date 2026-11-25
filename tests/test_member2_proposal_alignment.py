# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Final proposal alignment and compatibility tests

import numpy as np
import pytest

from src.training.train import (
    IMG_SIZE,
    PROPOSAL_IMG_SIZE,
    CONTRAST_FACTOR,
    CLASS_NAMES,
    NUM_CLASSES,
    TRAIN_CSV,
    VAL_CSV,
    load_manifest,
    create_dataset,
    create_augmentation,
    build_model,
    keras
)


# Section 1: Shared testing fixtures

@pytest.fixture(scope="module")
def proposal_model():

    model, backbone = build_model(
        use_augmentation=True,
        image_size=PROPOSAL_IMG_SIZE,
        use_contrast=True
    )

    return model, backbone


@pytest.fixture(scope="module")
def proposal_images():

    rng = np.random.default_rng(42)

    return rng.uniform(
        0, 255,
        size=(2, 224, 224, 3)
    ).astype(np.float32)


# Test 1: Supported image resolutions

def test_supported_resolutions():

    assert IMG_SIZE == (128, 128)

    assert PROPOSAL_IMG_SIZE == (224, 224)

    assert NUM_CLASSES == 6

    assert len(CLASS_NAMES) == 6


# Test 2: Approved dataset training batch

def test_proposal_training_batch():

    paths, labels = load_manifest(TRAIN_CSV)

    assert len(paths) == 1764

    dataset = create_dataset(
        paths,
        labels,
        training=True,
        image_size=PROPOSAL_IMG_SIZE
    )

    images, batch_labels = next(iter(dataset))

    assert images.shape == (32, 224, 224, 3)

    assert batch_labels.shape == (32,)

    assert np.all(np.isfinite(images.numpy()))

    assert np.min(images.numpy()) >= 0

    assert np.max(images.numpy()) <= 255


# Test 3: Approved dataset validation batch

def test_proposal_validation_batch():

    paths, labels = load_manifest(VAL_CSV)

    assert len(paths) == 378

    dataset = create_dataset(
        paths,
        labels,
        training=False,
        image_size=PROPOSAL_IMG_SIZE
    )

    images, batch_labels = next(iter(dataset))

    assert images.shape == (32, 224, 224, 3)

    assert batch_labels.shape == (32,)

    np.testing.assert_array_equal(
        batch_labels.numpy(),
        labels[:32]
    )


# Test 4: All four proposed augmentation layers

def test_proposal_augmentation_layers():

    augmentation = create_augmentation(
        use_contrast=True
    )

    names = [
        type(layer).__name__
        for layer in augmentation.layers
    ]

    assert names == [
        "RandomFlip",
        "RandomRotation",
        "RandomZoom",
        "RandomContrast"
    ]

    assert CONTRAST_FACTOR == 0.1


# Test 5: Random contrast transforms training images

def test_random_contrast_training(proposal_images):

    augmentation = create_augmentation(
        use_contrast=True
    )

    contrast = augmentation.layers[-1]

    transformed = contrast(
        proposal_images,
        training=True
    ).numpy()

    assert transformed.shape == proposal_images.shape

    assert np.all(np.isfinite(transformed))

    assert not np.allclose(
        transformed,
        proposal_images
    )


# Test 6: Augmentation disabled during inference

def test_proposal_inference_augmentation_disabled(
    proposal_images
):

    augmentation = create_augmentation(
        use_contrast=True
    )

    transformed = augmentation(
        proposal_images,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        transformed,
        proposal_images,
        atol=1e-6
    )


# Test 7: Proposal model architecture

def test_proposal_model_architecture(proposal_model):

    model, backbone = proposal_model

    assert model.input_shape == (
        None, 224, 224, 3
    )

    assert model.output_shape == (
        None, 6
    )

    assert backbone.trainable is False

    assert model.count_params() == 2265670

    trainable_parameters = sum(
        np.prod(weight.shape)
        for weight in model.trainable_weights
    )

    assert trainable_parameters == 7686

    augmentation = model.get_layer(
        "data_augmentation"
    )

    assert len(augmentation.layers) == 4

    dropout_layers = [
        layer for layer in model.layers
        if isinstance(layer, keras.layers.Dropout)
    ]

    assert len(dropout_layers) == 1

    assert dropout_layers[0].rate == 0.30


# Test 8: Valid classification probabilities

def test_proposal_prediction_probabilities(
    proposal_model,
    proposal_images
):

    model, _ = proposal_model

    probabilities = model(
        proposal_images,
        training=False
    ).numpy()

    assert probabilities.shape == (2, 6)

    assert np.all(np.isfinite(probabilities))

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(2),
        atol=1e-5
    )


# Test 9: Deterministic inference

def test_proposal_deterministic_inference(
    proposal_model,
    proposal_images
):

    model, _ = proposal_model

    first = model(
        proposal_images,
        training=False
    ).numpy()

    second = model(
        proposal_images,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        first,
        second,
        atol=1e-6
    )


# Test 10: Model persistence and reload

def test_proposal_model_save_reload(
    tmp_path,
    proposal_model,
    proposal_images
):

    model, _ = proposal_model

    original = model(
        proposal_images,
        training=False
    ).numpy()

    model_path = tmp_path / "proposal_model.keras"

    model.save(model_path)

    restored_model = keras.models.load_model(
        model_path,
        compile=False
    )

    restored = restored_model(
        proposal_images,
        training=False
    ).numpy()

    assert restored_model.input_shape == (
        None, 224, 224, 3
    )

    np.testing.assert_allclose(
        original,
        restored,
        rtol=1e-5,
        atol=1e-6
    )


# Test 11: Reject invalid configurations

def test_invalid_model_configurations():

    with pytest.raises(ValueError):

        build_model(
            image_size=(100, 100)
        )

    with pytest.raises(ValueError):

        build_model(
            use_augmentation=False,
            image_size=PROPOSAL_IMG_SIZE,
            use_contrast=True
        )
