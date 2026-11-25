# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# MobileNetV2 Training and Evaluation

# Section 1: Import required libraries

from pathlib import Path
import csv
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

def load_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(image_paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# Section 6: Data augmentation


# Section 7: MobileNetV2 model architecture

def build_model():
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))

    x = preprocess_input(inputs)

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
        name="SortSmart_MobileNetV2"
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

def create_callbacks():
    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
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

def plot_learning_curves(history):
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
        FIGURE_DIR / "training_accuracy.png",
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
        FIGURE_DIR / "training_loss.png",
        dpi=150
    )

    plt.close()


# Section 10: Train and validate model

def main():
    print("SortSmart MobileNetV2 Training")
    print("Class names:", CLASS_NAMES)

    train_paths, train_labels = load_manifest(TRAIN_CSV)
    val_paths, val_labels = load_manifest(VAL_CSV)

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))

    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_dataset(
        val_paths,
        val_labels,
        training=False
    )

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Minimum pixel value:", float(tf.reduce_min(images)))
        print("Maximum pixel value:", float(tf.reduce_max(images)))

    model, base_model = build_model()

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
        callbacks=create_callbacks()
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
        "input_shape": [128, 128, 3],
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
        "saved_model": "models/sortsmart.keras"
    }

    with open(
        OUTPUT_DIR / "training_history.json",
        "w"
    ) as file:
        json.dump(history_data, file, indent=4)

    with open(
        OUTPUT_DIR / "training_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    plot_learning_curves(history_data)

    print("\nTraining completed successfully.")
    print("Best model saved to:", MODEL_PATH)
    print("Training results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
