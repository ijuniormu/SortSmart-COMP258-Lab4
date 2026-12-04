# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Automated model and dataset verification

import csv
import numpy as np
import pytest

from src.training.train import (
    CLASS_NAMES,
    NUM_CLASSES,
    IMG_SIZE,
    MANIFEST_DIR,
    TRAIN_CSV,
    VAL_CSV,
    load_manifest,
    create_dataset,
    build_model,
    keras
)


@pytest.fixture(scope="module")
def model_bundle():
    return build_model()


def test_class_configuration():

    assert NUM_CLASSES == 6

    assert CLASS_NAMES == [
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash"
    ]


def test_manifest_sizes():

    train_paths, train_labels = load_manifest(TRAIN_CSV)
    val_paths, val_labels = load_manifest(VAL_CSV)

    assert len(train_paths) == 1764
    assert len(val_paths) == 378

    assert len(train_paths) == len(train_labels)
    assert len(val_paths) == len(val_labels)


def test_no_duplicate_hashes():

    hashes = []

    for split in ["train", "validation", "test"]:

        path = MANIFEST_DIR / f"{split}.csv"

        with open(path, newline="", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:
                hashes.append(row["sha256"])

    assert len(hashes) == 2521
    assert len(hashes) == len(set(hashes))


def test_no_overlapping_image_paths():

    paths = []

    for split in ["train", "validation", "test"]:

        path = MANIFEST_DIR / f"{split}.csv"

        with open(path, newline="", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:
                paths.append(row["relative_path"])

    assert len(paths) == 2521
    assert len(paths) == len(set(paths))


def test_training_class_distribution():

    _, labels = load_manifest(TRAIN_CSV)

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    expected = [282, 348, 286, 416, 336, 96]

    np.testing.assert_array_equal(
        counts,
        expected
    )


def test_training_batch():

    paths, labels = load_manifest(TRAIN_CSV)

    dataset = create_dataset(
        paths,
        labels,
        training=False
    )

    images, labels = next(iter(dataset))

    assert images.shape == (32, 128, 128, 3)
    assert labels.shape == (32,)

    assert np.min(images.numpy()) >= 0
    assert np.max(images.numpy()) <= 255

    assert np.min(labels.numpy()) >= 0
    assert np.max(labels.numpy()) < NUM_CLASSES


def test_model_architecture(model_bundle):

    model, base_model = model_bundle

    assert base_model.trainable is False

    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 6)

    assert model.count_params() == 2265670

    trainable_parameters = sum(
        np.prod(weight.shape)
        for weight in model.trainable_weights
    )

    assert trainable_parameters == 7686

    assert not any(
        layer.name == "data_augmentation"
        for layer in model.layers
    )


def test_dropout_configuration(model_bundle):

    model, _ = model_bundle

    dropout_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, keras.layers.Dropout)
    ]

    assert len(dropout_layers) == 1
    assert dropout_layers[0].rate == 0.30


def test_prediction_probabilities(model_bundle):

    model, _ = model_bundle

    sample = np.zeros(
        (2, *IMG_SIZE, 3),
        dtype=np.float32
    )

    predictions = model(
        sample,
        training=False
    ).numpy()

    assert predictions.shape == (2, NUM_CLASSES)

    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)

    np.testing.assert_allclose(
        predictions.sum(axis=1),
        np.ones(2),
        atol=1e-5
    )


def test_deterministic_inference(model_bundle):

    model, _ = model_bundle

    sample = np.full(
        (2, *IMG_SIZE, 3),
        127.5,
        dtype=np.float32
    )

    first_prediction = model(
        sample,
        training=False
    ).numpy()

    second_prediction = model(
        sample,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        first_prediction,
        second_prediction,
        rtol=1e-5,
        atol=1e-6
    )


def test_model_save_and_reload(tmp_path, model_bundle):

    model, _ = model_bundle

    sample = np.zeros(
        (2, *IMG_SIZE, 3),
        dtype=np.float32
    )

    original_predictions = model(
        sample,
        training=False
    ).numpy()

    model_path = tmp_path / "verification.keras"

    model.save(model_path)

    reloaded_model = keras.models.load_model(
        model_path,
        compile=False
    )

    reloaded_predictions = reloaded_model(
        sample,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        original_predictions,
        reloaded_predictions,
        rtol=1e-5,
        atol=1e-6
    )
