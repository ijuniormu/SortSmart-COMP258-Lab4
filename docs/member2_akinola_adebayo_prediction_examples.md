# SortSmart Prediction Examples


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



**Author:** Akinola Adebayo

**Role:** Member 2 - ML Engineer and Evaluation Lead

These examples were extracted from the existing
test_predictions.csv evaluation results.

No additional test evaluation was performed.

Total predictions: 379

Correct predictions: 315

Incorrect predictions: 64

## Correct Predictions

| Image | Actual | Predicted | Confidence |
|---|---|---|---:|
| data/dataset-resized/cardboard/cardboard10.jpg | cardboard | cardboard | 99.92% |
| data/dataset-resized/cardboard/cardboard102.jpg | cardboard | cardboard | 96.35% |
| data/dataset-resized/cardboard/cardboard110.jpg | cardboard | cardboard | 69.11% |
| data/dataset-resized/cardboard/cardboard111.jpg | cardboard | cardboard | 95.72% |
| data/dataset-resized/cardboard/cardboard117.jpg | cardboard | cardboard | 78.33% |
| data/dataset-resized/cardboard/cardboard147.jpg | cardboard | cardboard | 99.84% |

## Incorrect Predictions

| Image | Actual | Predicted | Confidence |
|---|---|---|---:|
| data/dataset-resized/cardboard/cardboard128.jpg | cardboard | paper | 48.54% |
| data/dataset-resized/cardboard/cardboard143.jpg | cardboard | paper | 82.16% |
| data/dataset-resized/cardboard/cardboard163.jpg | cardboard | paper | 81.89% |
| data/dataset-resized/cardboard/cardboard302.jpg | cardboard | paper | 72.79% |
| data/dataset-resized/cardboard/cardboard392.jpg | cardboard | paper | 96.52% |
| data/dataset-resized/cardboard/cardboard41.jpg | cardboard | paper | 98.35% |

## Supporting Visual Evidence

The original evaluation generated:

- outputs/figures/correct_predictions.png
- outputs/figures/incorrect_predictions.png

These images remain local pending confirmation
of dataset redistribution permissions.

The prediction records above allow group members
with authorized dataset access to identify the
corresponding images without rerunning inference.
