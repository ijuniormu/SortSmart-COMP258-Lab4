# SortSmart - COMP258 Neural Networks
# Group 5
# Member 2: Akinola Adebayo
# Role: ML Engineer and Evaluation Lead
# Final proposal-aligned model evaluation

from pathlib import Path
import csv
import json
import hashlib
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    ConfusionMatrixDisplay
)

if __package__:
    from .train import (
        keras,
        CLASS_NAMES,
        load_manifest,
        create_dataset
    )
else:
    from train import (
        keras,
        CLASS_NAMES,
        load_manifest,
        create_dataset
    )


ROOT = Path(__file__).resolve().parents[2]

TEST_CSV = ROOT / "data/member2_manifests/test.csv"

SELECTION_PATH = (
    ROOT / "outputs/member2_final_model_selection.json"
)

OUTPUT_DIR = ROOT / "outputs" / f"evaluation_reproduction_{time.time_ns()}"

FIGURE_DIR = OUTPUT_DIR / "figures"


def main():

    print("=== SORTSMART FINAL MODEL EVALUATION ===")
    print("Member 2: Akinola Adebayo")

    # Section 1: Load recorded model selection

    selection = json.loads(
        SELECTION_PATH.read_text()
    )

    selected = selection["selected_model"]

    assert (
        selection["selected_model_configuration"]
        == "augmented_224"
    )

    model_path = ROOT / "models/sortsmart.keras"

    assert model_path.is_file()

    checksum = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    assert checksum == selected["sha256"]

    print("Selected model:", model_path)
    print("Model checksum: VERIFIED")

    # Section 2: Load saved model

    model = keras.models.load_model(model_path)

    assert model.input_shape == (
        None, 224, 224, 3
    )

    assert model.output_shape == (None, 6)

    image_size = tuple(model.input_shape[1:3])

    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    # Section 3: Load existing test manifest

    paths, labels = load_manifest(TEST_CSV)

    labels = np.asarray(labels, dtype=np.int64)

    assert len(labels) == 379

    dataset = create_dataset(
        paths,
        labels,
        training=False,
        image_size=image_size
    )

    print("Test images:", len(labels))
    print("Training augmentation: DISABLED")
    print("Test set previously evaluated: YES")

    # Section 4: Evaluate selected model

    results = model.evaluate(
        dataset,
        verbose=1,
        return_dict=True
    )

    probabilities = model.predict(
        dataset,
        verbose=1
    )

    assert probabilities.shape == (379, 6)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(labels)),
        atol=1e-5
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    np.testing.assert_allclose(
        accuracy,
        results["accuracy"],
        atol=1e-5
    )

    correct = int(
        np.sum(labels == predictions)
    )

    incorrect = int(
        np.sum(labels != predictions)
    )

    # Section 5: Calculate evaluation metrics

    class_indices = list(
        range(len(CLASS_NAMES))
    )

    macro = precision_recall_fscore_support(
        labels,
        predictions,
        labels=class_indices,
        average="macro",
        zero_division=0
    )

    weighted = precision_recall_fscore_support(
        labels,
        predictions,
        labels=class_indices,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        labels,
        predictions,
        labels=class_indices,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=class_indices
    )

    assert int(matrix.sum()) == 379

    # Section 6: Create separate output directory

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Section 7: Save classification report

    report_path = (
        OUTPUT_DIR / "classification_report.csv"
    )

    with report_path.open(
        "w",
        newline=""
    ) as file:

        writer = csv.writer(
            file,
            lineterminator="\n"
        )

        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1_score",
            "support"
        ])

        for name in CLASS_NAMES:

            row = report[name]

            writer.writerow([
                name,
                row["precision"],
                row["recall"],
                row["f1-score"],
                int(row["support"])
            ])

    # Section 8: Save individual predictions

    predictions_path = (
        OUTPUT_DIR / "test_predictions.csv"
    )

    examples = {
        "correct": [],
        "incorrect": []
    }

    with predictions_path.open(
        "w",
        newline=""
    ) as file:

        writer = csv.writer(
            file,
            lineterminator="\n"
        )

        writer.writerow([
            "image",
            "actual_class",
            "predicted_class",
            "confidence",
            "correct",
            *CLASS_NAMES
        ])

        for i in range(len(labels)):

            image_path = Path(paths[i])

            try:
                image_name = str(
                    image_path.resolve().relative_to(ROOT)
                )
            except ValueError:
                image_name = image_path.name

            actual = CLASS_NAMES[labels[i]]

            predicted = CLASS_NAMES[
                predictions[i]
            ]

            is_correct = bool(
                labels[i] == predictions[i]
            )

            writer.writerow([
                image_name,
                actual,
                predicted,
                float(confidence[i]),
                is_correct,
                *probabilities[i].tolist()
            ])

            category = (
                "correct"
                if is_correct
                else "incorrect"
            )

            if len(examples[category]) < 6:

                examples[category].append({
                    "image": image_name,
                    "actual_class": actual,
                    "predicted_class": predicted,
                    "confidence": float(confidence[i])
                })

    # Section 9: Generate confusion matrix

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        "SortSmart - Final 224 Augmented Model"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # Section 10: Generate per-class metrics chart

    positions = np.arange(
        len(CLASS_NAMES)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(
        positions - width,
        [report[c]["precision"] for c in CLASS_NAMES],
        width,
        label="Precision"
    )

    ax.bar(
        positions,
        [report[c]["recall"] for c in CLASS_NAMES],
        width,
        label="Recall"
    )

    ax.bar(
        positions + width,
        [report[c]["f1-score"] for c in CLASS_NAMES],
        width,
        label="F1-score"
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Score")

    ax.set_title(
        "SortSmart - Final Model Class Metrics"
    )

    ax.legend()

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "class_metrics.png",
        dpi=200
    )

    plt.close(fig)

    # Section 11: Save prediction examples

    examples_path = (
        OUTPUT_DIR / "prediction_examples.json"
    )

    examples_path.write_text(
        json.dumps(examples, indent=4) + "\n"
    )

    # Section 12: Save standardized evaluation summary

    summary = {
        "project": "SortSmart",
        "course": "COMP258 Neural Networks",
        "group": "Group 5",
        "author": "Akinola Adebayo",
        "member": 2,

        "problem_type": "Multiclass image classification",
        "dataset": "TrashNet",

        "selected_configuration": "augmented_224",

        "model_path": "models/sortsmart.keras",
        "model_sha256": checksum,

        "input_shape": [224, 224, 3],
        "output_shape": [6],

        "class_names": CLASS_NAMES,

        "training_images": 1764,
        "validation_images": 378,
        "test_images": len(labels),

        "seed": 42,

        "validation_accuracy":
            selected["validation_accuracy"],

        "validation_loss":
            selected["validation_loss"],

        "test_accuracy": float(accuracy),
        "test_loss": float(results["loss"]),

        "correct_predictions": correct,
        "incorrect_predictions": incorrect,

        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),

        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),

        "per_class_metrics": {
            name: report[name]
            for name in CLASS_NAMES
        },

        "confusion_matrix": matrix.tolist(),

        "augmentation": selected["augmentation"],

        "model_checksum_verified": True,
        "model_reload_verified": True,
        "probability_verification": "PASSED",

        "test_set_previously_evaluated": True,

        "selection_recorded_before_this_evaluation": True,

        "limitations": selection["limitations"]
    }

    summary_path = (
        OUTPUT_DIR / "evaluation_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4) + "\n"
    )

    # Section 13: Display final results

    print("\n=== FINAL TEST RESULTS ===")

    print("Test images:", len(labels))
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)

    print(
        "Test accuracy:",
        f"{accuracy * 100:.4f}%"
    )

    print(
        "Test loss:",
        results["loss"]
    )

    print(
        "Macro F1:",
        f"{macro[2]:.4f}"
    )

    print(
        "Weighted F1:",
        f"{weighted[2]:.4f}"
    )

    print("\n=== CLASSIFICATION REPORT ===")

    print(classification_report(
        labels,
        predictions,
        labels=class_indices,
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("=== CONFUSION MATRIX ===")
    print(matrix)

    print("\nResults saved to:", OUTPUT_DIR)

    print("=== FINAL EVALUATION COMPLETED ===")


if __name__ == "__main__":
    main()
