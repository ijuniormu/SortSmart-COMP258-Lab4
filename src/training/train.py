# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# MobileNetV2 Training and Evaluation

# Section 1: Import required libraries

from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Section 2: Configuration and random seed

SEED = 42
IMG_SIZE = (128, 128)
PROPOSAL_IMG_SIZE = (224, 224)
SUPPORTED_IMAGE_SIZES = (
    IMG_SIZE,
    PROPOSAL_IMG_SIZE
)
CONTRAST_FACTOR = 0.1
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001

np.random.seed(SEED)
tf.random.set_seed(SEED)

# Section 3: Dataset paths and class labels

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = PROJECT_ROOT / "data" / "member2_manifests"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

TRAIN_CSV = MANIFEST_DIR / "train.csv"
VAL_CSV = MANIFEST_DIR / "validation.csv"

MODEL_PATH = MODEL_DIR / "sortsmart.keras"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

NUM_CLASSES = len(CLASS_NAMES)


# Section 4: Load dataset manifests

import json
import time

keras.utils.set_random_seed(SEED)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_manifest(csv_path):
    image_paths = []
    labels = []

    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_path = PROJECT_ROOT / row["relative_path"]
            label = CLASS_NAMES.index(row["label"])

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            image_paths.append(str(image_path))
            labels.append(label)

    return image_paths, np.array(labels, dtype=np.int32)


# Section 5: Image loading and preprocessing

def load_image(image_path, label, image_size=IMG_SIZE):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(
    image_paths,
    labels,
    training=False,
    image_size=IMG_SIZE
):
    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=SEED
        )

    dataset = dataset.map(
        lambda path, label: load_image(
            path, label, image_size
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# Section 6: Configurable data augmentation

def create_augmentation(use_contrast=False):

    augmentation_layers = [
        layers.RandomFlip(
            "horizontal", seed=SEED
        ),
        layers.RandomRotation(
            0.1, seed=SEED + 1
        ),
        layers.RandomZoom(
            0.1, seed=SEED + 2
        )
    ]

    if use_contrast:
        augmentation_layers.append(
            layers.RandomContrast(
                CONTRAST_FACTOR,
                value_range=(0, 255),
                seed=SEED + 3
            )
        )

    return keras.Sequential(
        augmentation_layers,
        name="data_augmentation"
    )


# Section 7: MobileNetV2 model architecture

def build_model(
    use_augmentation=False,
    image_size=IMG_SIZE,
    use_contrast=False
):

    image_size = tuple(image_size)

    if image_size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(
            "Supported resolutions are 128 and 224."
        )

    if use_contrast and not use_augmentation:
        raise ValueError(
            "Contrast requires augmentation."
        )

    base_model = MobileNetV2(
        input_shape=(*image_size, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = keras.Input(shape=(*image_size, 3))

    x = inputs

    if use_augmentation:
        x = create_augmentation(
            use_contrast=use_contrast
        )(x)

    x = preprocess_input(x)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30, seed=SEED)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = keras.Model(
        inputs,
        outputs,
        name=(
            "SortSmart_MobileNetV2_Augmented"
            if use_augmentation
            else "SortSmart_MobileNetV2"
        )
    )

    # Section 8: Compile model

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model, base_model


# Section 9: Training callbacks

def create_callbacks(model_path=MODEL_PATH):
    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(model_path),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    return [checkpoint, early_stopping]


# Section 12: Generate learning curves

def plot_learning_curves(history, figure_dir=FIGURE_DIR):
    epochs = range(
        1, len(history["accuracy"]) + 1
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["accuracy"],
        label="Training accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation accuracy"
    )

    plt.title("SortSmart Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        figure_dir / "training_accuracy.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["loss"],
        label="Training loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation loss"
    )

    plt.title("SortSmart Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        figure_dir / "training_loss.png",
        dpi=150
    )

    plt.close()


# Section 10: Train and validate model

def main(
    use_augmentation=True,
    image_size=IMG_SIZE,
    use_contrast=False
):

    image_size = tuple(image_size)

    if image_size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError("Unsupported image resolution.")

    if use_contrast and not use_augmentation:
        raise ValueError("Contrast requires augmentation.")


    keras.utils.set_random_seed(SEED)

    mode = (
        "augmented"
        if use_augmentation
        else "baseline"
    )

    mode = mode + "_" + str(image_size[0])

    if use_contrast:
        mode = mode + "_contrast"

    run_root = OUTPUT_DIR / "training_runs"
    run_root.mkdir(parents=True, exist_ok=True)

    run_dir = run_root / (
        mode + "_" + str(time.time_ns())
    )

    run_dir.mkdir(exist_ok=False)

    model_dir = run_dir / "models"
    figure_dir = run_dir / "figures"

    model_dir.mkdir()
    figure_dir.mkdir()

    model_path = model_dir / "sortsmart.keras"

    print("Training mode:", mode)
    print("Augmentation enabled:", use_augmentation)
    print("Image resolution:", image_size)
    print("Random contrast enabled:", use_contrast)
    print("Run directory:", run_dir)
    print("SortSmart MobileNetV2 Training")
    print("Class names:", CLASS_NAMES)

    train_paths, train_labels = load_manifest(TRAIN_CSV)
    val_paths, val_labels = load_manifest(VAL_CSV)

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))

    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True,
        image_size=image_size
    )

    val_ds = create_dataset(
        val_paths,
        val_labels,
        training=False,
        image_size=image_size
    )

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Minimum pixel value:", float(tf.reduce_min(images)))
        print("Maximum pixel value:", float(tf.reduce_max(images)))

    model, base_model = build_model(
        use_augmentation=use_augmentation,
        image_size=image_size,
        use_contrast=use_contrast
    )

    model.summary()

    total_params = model.count_params()

    trainable_params = int(sum(
        np.prod(w.shape)
        for w in model.trainable_weights
    ))

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    backbone_weights_before = [
        w.numpy().copy()
        for w in base_model.weights
    ]

    start_time = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=create_callbacks(model_path)
    )

    training_seconds = time.time() - start_time

    backbone_unchanged = all(
        np.array_equal(before, after.numpy())
        for before, after in zip(
            backbone_weights_before,
            base_model.weights
        )
    )

    print("Backbone unchanged:", backbone_unchanged)

    assert backbone_unchanged, "Frozen backbone weights changed"


    # Section 11: Save model and training results

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    best_epoch = int(np.argmin(
        history_data["val_loss"]
    ))

    summary = {
        "problem_type": "Multiclass image classification",
        "dataset": "TrashNet",
        "model": "MobileNetV2",
        "seed": SEED,
        "class_names": CLASS_NAMES,
        "training_images": len(train_paths),
        "validation_images": len(val_paths),
        "input_shape": [*image_size, 3],
        "output_shape": [NUM_CLASSES],
        "parameters_total": total_params,
        "parameters_trainable": trainable_params,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "loss": "sparse_categorical_crossentropy",
        "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "epochs_completed": len(history_data["loss"]),
        "best_epoch": best_epoch + 1,
        "best_validation_loss": history_data["val_loss"][best_epoch],
        "best_validation_accuracy": history_data["val_accuracy"][best_epoch],
        "training_seconds": training_seconds,
        "dropout_rate": 0.30,
        "backbone_unchanged": backbone_unchanged,
        "augmentation": {
            "enabled": use_augmentation,
            "horizontal_flip": use_augmentation,
            "rotation_factor": (
                0.1 if use_augmentation else 0.0
            ),
            "zoom_factor": (
                0.1 if use_augmentation else 0.0
            ),
            "contrast_factor": (
                CONTRAST_FACTOR if use_contrast else 0.0
            ),
            "training_only": use_augmentation
        },
        "saved_model": str(
            model_path.relative_to(PROJECT_ROOT)
        )
    }

    with open(
        run_dir / "training_history.json",
        "w"
    ) as file:
        json.dump(history_data, file, indent=4)

    with open(
        run_dir / "training_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    plot_learning_curves(history_data, figure_dir)

    print("\nTraining completed successfully.")
    print("Best model saved to:", model_path)
    print("Training results saved to:", run_dir)


def cli():

    parser = argparse.ArgumentParser(
        description="SortSmart configurable training pipeline"
    )

    options = parser.add_mutually_exclusive_group()

    options.add_argument(
        "--augmentation",
        dest="augmentation",
        action="store_true",
        help="Enable image augmentation"
    )

    options.add_argument(
        "--no-augmentation",
        dest="augmentation",
        action="store_false",
        help="Train the baseline model"
    )

    parser.add_argument(
        "--image-size",
        type=int,
        choices=[128, 224],
        default=128,
        help="Select image resolution"
    )

    parser.add_argument(
        "--contrast",
        action="store_true",
        help="Enable random contrast augmentation"
    )

    parser.set_defaults(augmentation=True)

    args = parser.parse_args()

    if args.contrast and not args.augmentation:
        parser.error(
            "--contrast requires augmentation"
        )

    main(
        use_augmentation=args.augmentation,
        image_size=(args.image_size, args.image_size),
        use_contrast=args.contrast
    )


if __name__ == "__main__":
    cli()
