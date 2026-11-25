
# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# MobileNetV2 Final Model Evaluation

# Section 1: Import required libraries

import csv
import json
import numpy as np
import matplotlib.pyplot as plt

from tensorflow import keras

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from train import (
    PROJECT_ROOT,
    MANIFEST_DIR,
    MODEL_PATH,
    OUTPUT_DIR,
    FIGURE_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    IMG_SIZE,
    load_manifest,
    create_dataset
)


# Section 2: Evaluation configuration

TEST_CSV = MANIFEST_DIR / "test.csv"

PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"

SUMMARY_PATH = OUTPUT_DIR / "evaluation_summary.json"

REPORT_PATH = OUTPUT_DIR / "classification_report.csv"


# Section 3: Generate confusion matrix

def plot_confusion_matrix(y_true, y_pred):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title("SortSmart Test Confusion Matrix")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    return matrix


# Section 4: Save classification report

def save_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1_score",
            "support"
        ])

        for class_name in CLASS_NAMES + [
            "macro avg",
            "weighted avg"
        ]:

            metrics = report[class_name]

            writer.writerow([
                class_name,
                metrics["precision"],
                metrics["recall"],
                metrics["f1-score"],
                metrics["support"]
            ])

    return report


# Section 5: Plot per-class performance

def plot_class_metrics(report):

    precision = [
        report[name]["precision"]
        for name in CLASS_NAMES
    ]

    recall = [
        report[name]["recall"]
        for name in CLASS_NAMES
    ]

    f1_scores = [
        report[name]["f1-score"]
        for name in CLASS_NAMES
    ]

    x = np.arange(NUM_CLASSES)

    width = 0.25

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width,
        precision,
        width,
        label="Precision"
    )

    plt.bar(
        x,
        recall,
        width,
        label="Recall"
    )

    plt.bar(
        x + width,
        f1_scores,
        width,
        label="F1-score"
    )

    plt.xticks(x, CLASS_NAMES, rotation=30)

    plt.ylabel("Score")
    plt.ylim(0, 1.05)

    plt.title("SortSmart Per-Class Performance")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "class_metrics.png",
        dpi=150
    )

    plt.close()


# Section 6: Save test predictions

def save_predictions(
    image_paths,
    y_true,
    y_pred,
    probabilities
):

    with open(
        PREDICTIONS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "index",
            "relative_image_path",
            "true_label",
            "predicted_label",
            "confidence",
            "correct"
        ] + [
            f"probability_{name}"
            for name in CLASS_NAMES
        ])

        for i, image_path in enumerate(image_paths):

            relative_path = (
                PROJECT_ROOT /
                image_path
            ).relative_to(PROJECT_ROOT)

            writer.writerow([
                i,
                relative_path.as_posix(),
                CLASS_NAMES[int(y_true[i])],
                CLASS_NAMES[int(y_pred[i])],
                float(np.max(probabilities[i])),
                bool(y_true[i] == y_pred[i])
            ] + [
                float(value)
                for value in probabilities[i]
            ])


# Section 7: Display prediction examples

def plot_prediction_examples(
    image_paths,
    y_true,
    y_pred,
    probabilities,
    correct=True
):

    if correct:

        indices = np.where(
            y_true == y_pred
        )[0]

        title = "Correct Predictions"

        filename = "correct_predictions.png"

    else:

        indices = np.where(
            y_true != y_pred
        )[0]

        title = "Incorrect Predictions"

        filename = "incorrect_predictions.png"

    indices = indices[:6]

    if len(indices) == 0:

        print("No examples available:", title)

        return

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 8)
    )

    axes = axes.flatten()

    for ax in axes:

        ax.axis("off")

    for ax, index in zip(axes, indices):

        image = keras.utils.load_img(
            image_paths[index],
            target_size=IMG_SIZE
        )

        confidence = float(
            np.max(probabilities[index])
        )

        actual = CLASS_NAMES[int(y_true[index])]

        predicted = CLASS_NAMES[int(y_pred[index])]

        ax.imshow(image)

        ax.set_title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence:.2%}"
        )

        ax.axis("off")

    fig.suptitle(title)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=150
    )

    plt.close()


# Section 8: Final test evaluation

def main():

    raise SystemExit(
        "Historical 128x128 evaluator. "
        "Use python -m src.training.evaluate_selected "
        "for the final 224x224 deployment model."
    )


def historical_evaluation():

    print("SortSmart Final Model Evaluation")

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load saved model without retraining

    model = keras.models.load_model(
    MODEL_PATH,
    compile=False
)

    print("Saved model loaded successfully.")

    model.summary()

    # Load previously evaluated test dataset

    test_paths, y_true = load_manifest(TEST_CSV)

    print("Test images:", len(test_paths))

    test_ds = create_dataset(
        test_paths,
        y_true,
        training=False
    )

    # Generate predictions

    probabilities = model.predict(
        test_ds,
        verbose=1
    )

    assert probabilities.shape == (
        len(y_true),
        NUM_CLASSES
    ), "Unexpected prediction shape"

    assert np.all(
        np.isfinite(probabilities)
    ), "Invalid prediction values"

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    ), "Probabilities do not sum to one"

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    # Calculate test loss and accuracy

    test_loss = float(
        keras.losses.SparseCategoricalCrossentropy()(
            y_true,
            probabilities
        ).numpy()
    )

    test_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    print("\nTest loss:", test_loss)

    print("Test accuracy:", test_accuracy)

    # Generate evaluation outputs

    matrix = plot_confusion_matrix(
        y_true,
        y_pred
    )

    report = save_classification_report(
        y_true,
        y_pred
    )

    plot_class_metrics(report)

    save_predictions(
        test_paths,
        y_true,
        y_pred,
        probabilities
    )

    plot_prediction_examples(
        test_paths,
        y_true,
        y_pred,
        probabilities,
        correct=True
    )

    plot_prediction_examples(
        test_paths,
        y_true,
        y_pred,
        probabilities,
        correct=False
    )

    # Section 9: Save evaluation summary

    summary = {
        "problem_type": "Multiclass image classification",
        "dataset": "TrashNet",
        "model": "MobileNetV2",
        "saved_model": "models/sortsmart.keras",
        "class_names": CLASS_NAMES,
        "test_images": len(test_paths),
        "test_loss": test_loss,
        "test_accuracy": float(test_accuracy),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "correct_predictions": int(np.sum(y_true == y_pred)),
        "incorrect_predictions": int(np.sum(y_true != y_pred)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "saved_model_loaded": True
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFinal evaluation completed successfully.")

    print("Results saved to:", OUTPUT_DIR)

    print("Figures saved to:", FIGURE_DIR)


if __name__ == "__main__":

    main()
