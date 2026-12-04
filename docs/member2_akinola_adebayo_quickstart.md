# SortSmart - Member 2 Quick Start


> **FINAL DEPLOYMENT UPDATE**
>
> This document contains historical development evidence.
> Earlier 128 x 128 specifications and 83.11% test accuracy
> describe the original model, not the current deployment.
>
> Current model: models/sortsmart.keras
>
> Current input: 224 x 224 x 3.
>
> Current test accuracy: 83.64%.
>
> For current instructions, metrics and backend integration,
> use the [Final Deployment Specification](member2_akinola_adebayo_final_deployment.md).
>
> The final evaluation uses a previously evaluated test split.



Author: Akinola Adebayo
Role: ML Engineer and Evaluation Lead

## 1. Environment

The verified development environment used Python 3.13.0.

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install Member 2 dependencies:

    python -m pip install -r requirements-member2.txt

    python -m pip check

These dependencies support Member 2's ML contribution.
Backend and frontend dependencies are managed separately.

## 2. Selected Model

    models/sortsmart.keras

No retraining or dataset download is required for
inference using the existing saved model.

## 3. Reference Prediction

From the project root:

    python src/training/member2_predict.py /path/to/image.jpg

Replace /path/to/image.jpg with an actual image path.

The output contains:

- Predicted class
- Confidence between zero and one
- All six class probabilities

## 4. Backend Integration

Import the reference predictor:

    from src.training.member2_predict import SortSmartPredictor

Create one predictor instance during backend startup:

    predictor = SortSmartPredictor()

Perform inference:

    result = predictor.predict(image_bytes)

Input images are resized to 128 x 128 RGB.

Do not divide pixel values by 255.
MobileNetV2 preprocessing is already inside the model.

Class order:

    cardboard, glass, metal, paper, plastic, trash

Member 3 remains responsible for HTTP endpoints,
upload limits, supported file types and API error handling.

## 5. Reproduce Training

Download the authorized TrashNet dataset using the
dataset preparation documentation.

Use the reviewed manifests under:

    data/member2_manifests/

Run either configuration:

    python src/training/train.py --augmentation

    python src/training/train.py --no-augmentation

New training results are saved separately under:

    outputs/training_runs/

The existing selected model is not overwritten.

## 6. Automated Tests

With the required local dataset available:

    python -m pytest tests/test_member2_ml.py tests/test_member2_augmentation.py -v

Verified result: 19 tests passed.

## 7. Model Integrity

On macOS:

    shasum -a 256 -c outputs/member2_model_sha256.txt

## 8. Supporting Documentation

- member2_akinola_adebayo_dataset.md
- member2_akinola_adebayo_results.md
- member2_akinola_adebayo_model_card.md
- member2_akinola_adebayo_backend_handover.md
- member2_akinola_adebayo_augmentation.md
- member2_akinola_adebayo_prediction_examples.md

## 9. Limitations

The selected baseline model achieved 83.11% test accuracy.

The augmented alternative achieved lower validation
accuracy and was not evaluated on the test set.

Raw dataset images and experimental checkpoints
are not included in this contribution.

Formal team acceptance and dataset redistribution
permissions remain unconfirmed.

The reference predictor has been verified locally.
Actual backend integration requires Member 3's testing.

## Formal Handover

See the [Formal Member 2 Handover](member2_akinola_adebayo_formal_handover.md)
for the delivery record and recipient acceptance checklist.
