# SortSmart Final Model Failure Analysis

**Author:** Akinola Adebayo
**Member:** 2
**Role:** ML Engineer and Evaluation Lead
**Course:** COMP258 Neural Networks
**Group:** Group 5

## 1. Final Model Configuration

- Dataset: TrashNet
- Architecture: MobileNetV2 transfer learning
- Input shape: 224 x 224 x 3
- Output classes: 6
- Random seed: 42
- Training images: 1764
- Validation images: 378
- Test images: 379
- Horizontal flip, rotation, zoom and contrast
- Dropout: 30%
- Frozen pretrained backbone
- Augmentation disabled during inference

## 2. Final Evaluation Results

| Metric | Result |
|---|---:|
| Validation accuracy | 81.48% |
| Test accuracy | 83.64% |
| Macro precision | 83.98% |
| Macro recall | 79.80% |
| Macro F1 | 81.23% |
| Weighted F1 | 83.45% |
| Validation loss | 0.54784 |
| Test loss | 0.46253 |
| Correct predictions | 317 |
| Incorrect predictions | 62 |

## 3. Per-Class Evaluation

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 91.23% | 86.67% | 88.89% | 60 |
| glass | 78.48% | 81.58% | 80.00% | 76 |
| metal | 82.54% | 85.25% | 83.87% | 61 |
| paper | 86.17% | 91.01% | 88.52% | 89 |
| plastic | 80.82% | 81.94% | 81.38% | 72 |
| trash | 84.62% | 52.38% | 64.71% | 21 |

## 4. Most Frequent Classification Errors

| Actual class | Predicted class | Count |
|---|---|---:|
| glass | plastic | 9 |
| plastic | glass | 8 |
| cardboard | paper | 7 |
| metal | glass | 6 |
| paper | cardboard | 4 |
| plastic | metal | 4 |
| glass | metal | 3 |
| trash | paper | 3 |
| glass | paper | 2 |
| metal | plastic | 2 |

## 5. Failure Analysis

- Highest recall category: paper.
- Lowest recall category: trash.
- Trash has limited representation compared with the other categories.
- Glass and plastic classification errors may reflect similarities in transparency, colour and surface appearance.
- Cardboard and paper may share similar textures.
- Lighting, background, orientation and object condition are possible sources of error.
- These explanations are hypotheses, not experimentally established causes.
- Incorrect predictions with confidence of at least 90%: 6.
- Softmax confidence should not be interpreted as a calibrated probability of correctness.

## 6. Correct Prediction Examples

| Image | Actual | Predicted | Confidence |
|---|---|---|---:|
| cardboard10.jpg | cardboard | cardboard | 99.96% |
| cardboard102.jpg | cardboard | cardboard | 96.95% |
| cardboard110.jpg | cardboard | cardboard | 51.27% |
| cardboard111.jpg | cardboard | cardboard | 93.73% |
| cardboard147.jpg | cardboard | cardboard | 98.92% |
| cardboard148.jpg | cardboard | cardboard | 98.91% |

## 7. Incorrect Prediction Examples

| Image | Actual | Predicted | Confidence |
|---|---|---|---:|
| cardboard117.jpg | cardboard | paper | 49.92% |
| cardboard128.jpg | cardboard | paper | 91.40% |
| cardboard143.jpg | cardboard | paper | 44.27% |
| cardboard163.jpg | cardboard | paper | 92.68% |
| cardboard191.jpg | cardboard | paper | 51.17% |
| cardboard220.jpg | cardboard | trash | 64.94% |

## 8. Model Selection Rationale

The 224 x 224 augmented MobileNetV2 configuration was selected to prioritize alignment with the group proposal, including horizontal flip, rotation, zoom and contrast. The baseline achieved lower validation loss and slightly higher validation accuracy. This trade-off is explicitly acknowledged.

The selected configuration was recorded before its test evaluation.

The original 128 x 128 model achieved 83.11% test accuracy. The selected 224 x 224 model achieved 83.64% on the same test split.

This observed improvement does not establish statistical significance or independent real-world generalization.

## 9. Recommended Future Improvements

- Improve representation of the trash category.
- Assess performance under different lighting and background conditions.
- Investigate confidence calibration.
- Consider validation-based class weighting.
- Evaluate future model changes using an independent test dataset, subject to team approval.

## 10. Known Limitations

- The existing test split was previously evaluated using the original 128 model.
- The selected model did not achieve the lowest validation loss.
- The smaller training-validation gap does not independently establish superior generalization.
- Formal team approval of the duplicate review remains unconfirmed.
- Dataset usage permissions require final team verification.
- Random contrast factor 0.1 was an experimental implementation decision.

## 11. Model Integrity

- Selected checkpoint: `outputs/training_runs/augmented_224_contrast_1795579475276115000/models/sortsmart.keras`
- SHA256: `e69c047f954ba19410e19d78610b5159716ceb53e5f114085b8d2dbc55c01b3f`
- Model reload: PASSED
- Probability verification: PASSED

## 12. Evaluation Evidence

- outputs/final_evaluation/evaluation_summary.json
- outputs/final_evaluation/classification_report.csv
- outputs/final_evaluation/test_predictions.csv
- outputs/final_evaluation/prediction_examples.json
- outputs/final_evaluation/figures/confusion_matrix.png
- outputs/final_evaluation/figures/class_metrics.png

No additional training or test inference was performed during this failure analysis.
