# SortSmart - Formal Member 2 Handover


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



## 1. Project Information

- Project: SortSmart
- Course: COMP258 - Neural Networks
- Semester: Fall 2026
- Group: 5
- Prepared by: Akinola Adebayo
- Role: Member 2 - ML Engineer and Evaluation Lead
- Receiving member: Amirreza Naseri Dalfard
- Receiving role: Member 3 - Backend and Model Integration
- Branch: feature/member2-ml
- Pull request: https://github.com/midelros72/sort-smart-comp258/pull/2
- Handover status: Prepared for review and integration
- Acceptance status: Pending recipient confirmation

## 2. Completed Responsibilities

I have completed the following technical responsibilities:

- Dataset verification and independent duplicate review.
- MobileNetV2 transfer learning implementation.
- Training, validation and test evaluation.
- Configurable image augmentation.
- Dropout regularization.
- Early stopping and model checkpointing.
- Training accuracy and loss visualization.
- Confusion matrix and per-class evaluation.
- Correct and incorrect prediction evidence.
- Model persistence and reload verification.
- Reference backend inference implementation.
- Automated testing.
- Reproducibility verification.
- Technical documentation and integration instructions.

## 3. Final Model Performance

| Metric | Result |
|---|---:|
| Training accuracy | 88.55% |
| Validation accuracy | 81.75% |
| Recorded test accuracy | 83.11% |
| Macro F1-score | 80.20% |
| Weighted F1-score | 82.91% |
| Test images | 379 |
| Correct predictions | 315 |
| Incorrect predictions | 64 |
| Automated tests | 19/19 passed |
| Model reload | Passed |

## 4. Model Selection

Both baseline and augmented training configurations
were implemented and successfully reproduced.

The baseline model achieved 81.75% validation accuracy,
while the augmented model achieved 77.78%.

I retained the baseline model because it achieved
higher validation accuracy and lower validation loss.

Image augmentation remains available in the main
training pipeline as a configurable option.

The selected model is:

models/sortsmart.keras

Member 3 does not need to retrain the model.

## 5. Deliverable Locations

| Deliverable | Location |
|---|---|
| Selected model | models/sortsmart.keras |
| Training pipeline | src/training/train.py |
| Augmentation entry point | src/training/train_augmented.py |
| Evaluation pipeline | src/training/evaluate.py |
| Reference inference | src/training/member2_predict.py |
| Reviewed manifests | data/member2_manifests/ |
| Evaluation results | outputs/evaluation_summary.json |
| Reproducibility evidence | outputs/member2_reproducibility_summary.json |
| Model checksum | outputs/member2_model_sha256.txt |
| Dependencies | requirements-member2.txt |
| Original tests | tests/test_member2_ml.py |
| Additional tests | tests/test_member2_augmentation.py |

## 6. Backend Integration Contract

The receiving member should use the following configuration:

- Model format: Keras
- Input dimensions: 128 x 128 x 3
- Input colour format: RGB
- Input data type: float32
- Input pixel range: 0 to 255
- Resize method: Bilinear
- Output: Six softmax probabilities
- Load model with compile=False
- Load model once during backend initialization

MobileNetV2 normalization is already included in
the saved model. Do not apply additional normalization
or divide the input pixels by 255.

Class order:

1. cardboard
2. glass
3. metal
4. paper
5. plastic
6. trash

The prediction response should contain:

- class
- confidence
- probabilities for all six classes

JPEG and PNG preprocessing, deterministic inference,
probability output and invalid image rejection were
verified using the reference inference implementation.

## 7. Supporting Documentation

Please review these documents before integration:

- [Quick Start Guide](member2_akinola_adebayo_quickstart.md)
- [Backend Handover](member2_akinola_adebayo_backend_handover.md)
- [Results Summary](member2_akinola_adebayo_results.md)
- [Model Card](member2_akinola_adebayo_model_card.md)
- [Augmentation Report](member2_akinola_adebayo_augmentation.md)
- [Dataset Information](member2_akinola_adebayo_dataset.md)
- [Prediction Examples](member2_akinola_adebayo_prediction_examples.md)
- [ML Framework](member2_ml_framework.md)

## 8. Member 3 Acceptance Checklist

The receiving member should confirm the following:

- [ ] Access Member 2's branch and pull request.
- [ ] Review the technical handover and quick-start guide.
- [ ] Install compatible dependencies.
- [ ] Verify the selected model checksum.
- [ ] Load the saved model without retraining.
- [ ] Confirm the input dimensions and preprocessing.
- [ ] Confirm the six-class output order.
- [ ] Implement and verify the health endpoint.
- [ ] Implement and verify the prediction endpoint.
- [ ] Validate image file types and upload sizes.
- [ ] Confirm structured JSON prediction responses.
- [ ] Handle invalid image uploads appropriately.
- [ ] Confirm compatibility with the frontend.
- [ ] Report any integration issues to Member 2.
- [ ] Confirm formal acceptance of the handover.

## 9. Known Limitations and Outstanding Items

- Formal group approval of the independently reviewed
  dataset remains unconfirmed.
- Kaggle-specific redistribution terms remain unconfirmed.
- Raw dataset images and duplicate experimental models
  are excluded from this contribution.
- Image augmentation was investigated after the original
  test evaluation. The augmented model was not evaluated
  on the test set.
- The recorded test accuracy belongs to the original
  selected model and is not a new independent evaluation
  following the augmentation experiment.
- The trash class has comparatively low recall.
- Installation in a fresh environment remains unverified.
- Actual backend API and frontend integration require
  verification by the responsible group members.
- The augmentation layers use standard Keras techniques
  not verified against the lecturer's course materials.
- AI assistance was used for implementation, inspection,
  testing and documentation.

## 10. Handover Declaration

I have prepared the trained model, source code,
evaluation results, verification evidence and supporting
documentation for the next stage of the SortSmart project.

The selected model is ready for backend integration
testing without additional training.

I remain available to clarify the model architecture,
preprocessing requirements and evaluation results.

Prepared by:

Akinola Adebayo

Member 2 - ML Engineer and Evaluation Lead

COMP258 - SortSmart Group 5

Recipient acceptance: Pending

Integration verification: Pending

Group review and merge approval: Pending
