# SortSmart - Final Deployment Specification

**Author:** Akinola Adebayo

**Member:** 2

**Role:** ML Engineer and Evaluation Lead

**Course:** COMP258 Neural Networks

**Group:** Group 5

## 1. Final Deployment Status

The final model uses the TrashNet dataset specified
in the group proposal.

The 224 x 224 augmented MobileNetV2 model supersedes
the original 128 x 128 deployment model.

The original experiments remain historical evidence.

## 2. Final Model Configuration

| Parameter | Value |
|---|---|
| Dataset | TrashNet |
| Architecture | MobileNetV2 |
| Input shape | 224 x 224 x 3 |
| Output classes | 6 |
| Total parameters | 2265670 |
| Trainable parameters | 7686 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse categorical crossentropy |
| Batch size | 32 |
| Epochs | 8 |
| Best epoch | 8 |
| Random seed | 42 |
| Dropout | 30% |
| Backbone | Frozen |
| Training images | 1764 |
| Validation images | 378 |
| Test images | 379 |

## 3. Data Augmentation

- Random horizontal flip.
- Random rotation with factor 0.1.
- Random zoom with factor 0.1.
- Random contrast with factor 0.1.

Augmentation is active only during training.

## 4. Final Evaluation

| Metric | Result |
|---|---:|
| Validation accuracy | 81.48% |
| Validation loss | 0.54784 |
| Test accuracy | 83.64% |
| Test loss | 0.46253 |
| Macro precision | 83.98% |
| Macro recall | 79.80% |
| Macro F1 | 81.23% |
| Weighted F1 | 83.45% |
| Correct predictions | 317 |
| Incorrect predictions | 62 |

## 5. Model Selection

The 224 x 224 augmented model was selected to align
with the group proposal.

The original 128 x 128 model achieved 83.11% test
accuracy. The final model achieved 83.64%.

The selected configuration did not achieve the lowest
validation loss. Proposal alignment was prioritized.

Selection was recorded before the final evaluation.

The test split had previously been evaluated using
the original model. The final results therefore do
not represent a fresh independent test estimate.

## 6. Backend Integration Contract

Permanent model:

    models/sortsmart.keras

Input requirements:

- RGB images.
- Resize to 224 x 224 pixels.
- Float32 pixel values from 0 to 255.
- Batch shape: (1, 224, 224, 3).
- No external MobileNetV2 normalization.
- MobileNetV2 preprocessing is embedded in the model.
- Use training=False during inference.

Class order:

1. cardboard
2. glass
3. metal
4. paper
5. plastic
6. trash

Output contract:

- class: predicted class name.
- confidence: highest softmax score.
- probabilities: all six class scores.

Reference implementation:

    src/training/member2_predict.py

The reference predictor automatically detects
the saved model input dimensions.

Member 3 can use the following Python code:

    from src.training.member2_predict import SortSmartPredictor

    predictor = SortSmartPredictor()

    result = predictor.predict(image_bytes)

Load the predictor once during backend initialization.

## 7. Reproduce Final Training

From the project root:

    python -m src.training.train --augmentation --image-size 224 --contrast

The reviewed TrashNet manifests and original dataset
images are required for training.

## 8. Model Integrity

SHA256:

    e69c047f954ba19410e19d78610b5159716ceb53e5f114085b8d2dbc55c01b3f

Verification command:

    shasum -a 256 -c outputs/member2_model_sha256.txt

Verified:

- Model loading and persistence.
- JPEG and PNG reference inference.
- Valid classification probabilities.
- Deterministic inference.
- Invalid image rejection.

## 9. Authoritative Evidence

- outputs/member2_final_results_summary.json
- outputs/member2_final_model_selection.json
- outputs/final_training/training_summary.json
- outputs/final_training/training_history.json
- outputs/final_training/figures/training_accuracy.png
- outputs/final_training/figures/training_loss.png
- outputs/final_evaluation/evaluation_summary.json
- outputs/final_evaluation/classification_report.csv
- outputs/final_evaluation/test_predictions.csv
- outputs/final_evaluation/prediction_examples.json
- outputs/final_evaluation/figures/confusion_matrix.png
- outputs/final_evaluation/figures/class_metrics.png
- docs/member2_akinola_adebayo_final_failure_analysis.md

## 10. Limitations

- The existing test split was previously evaluated using the original 128 model.
- The selected model did not achieve the lowest validation loss.
- The smaller training-validation gap does not independently establish superior generalization.
- Formal team approval of the duplicate review remains unconfirmed.
- Dataset usage permissions require final team verification.
- Random contrast factor 0.1 was an experimental implementation decision.

## 11. Formal Handover

Prepared by Akinola Adebayo, Member 2.

Receiving member: Amirreza Naseri Dalfard, Member 3.

The final model and reference inference implementation
are prepared for backend integration.

Actual FastAPI integration and formal team acceptance
remain pending.

The group leader will coordinate final review and
merging into the main branch.


## 12. Final Automated Verification

All 30 Member 2 automated tests passed.

- Original ML implementation: 11/11.
- Augmentation implementation: 8/8.
- Proposal alignment: 11/11.
- Total: 30/30.
- Execution time: 6.50 seconds.
- Python dependency check: passed.
- Final model checksum: verified.
- Test warnings: 840; details not inspected.

The authoritative reproducibility summary is:

    outputs/member2_reproducibility_summary.json

Experimental checkpoint paths in historical records
describe local development artifacts.

The permanent deployment artifact is:

    models/sortsmart.keras

The original 128 x 128 model remains available
through the previous Git commit acf39ae.

A fresh environment installation and actual backend
integration remain subject to team verification.
