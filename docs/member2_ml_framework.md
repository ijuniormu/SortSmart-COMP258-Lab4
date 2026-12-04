# SortSmart - Member 2 Machine Learning Framework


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



## Project Information

Course: COMP258 Neural Networks

Project: SortSmart

Group: Group 5

Member: Akinola Adebayo

Role: ML Engineer and Evaluation Lead

## 1. Problem Definition

SortSmart is a multiclass image classification
application designed to classify waste materials
into six categories.

The model provides a predicted class and a
probability for each waste category.

## 2. Dataset

Dataset: TrashNet

Source:
https://www.kaggle.com/datasets/feyzazkefe/trashnet

The original dataset contains 2,527 images.

The original group audit identified three
duplicate image groups with conflicting labels.

An independent review excluded the remaining
images associated with these conflicting groups.

The reviewed dataset contains 2,521 images.

| Split | Images |
|---|---:|
| Training | 1764 |
| Validation | 378 |
| Testing | 379 |
| Total | 2521 |

The original group manifests were preserved.

The reviewed manifests are stored in:

data/member2_manifests/

The original test split remains unchanged.

All retained image hashes are checked by the
reviewed manifest preparation script.

No duplicate image hashes are permitted across
the dataset splits.

Random seed: 42

Dataset review approval: Pending

Dataset license: Not independently verified

## 3. Model Architecture

The proposed model uses MobileNetV2 transfer
learning with pretrained ImageNet weights.

The MobileNetV2 backbone is frozen.

The classification head contains global average
pooling, dropout and a six-unit dense layer
with softmax activation.

| Parameter | Configuration |
|---|---|
| Input shape | 128 x 128 x 3 |
| Output shape | 6 probabilities |
| Total parameters | 2265670 |
| Trainable parameters | 7686 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse categorical crossentropy |
| Batch size | 32 |
| Maximum epochs | 8 |
| Dropout | 0.30 |
| Early stopping patience | 3 |
| Checkpoint monitor | Validation loss |
| Random seed | 42 |

The transfer learning implementation follows
the verified MobileNetV2 pattern from Lab 3.

The binary classification head from Lab 3
was adapted for six-class classification.

The proposed augmentation layers were removed
because their exact APIs were not verified
in the available lecturer examples.

This is a deviation from the original group
augmentation plan and requires group review.

## 4. Backend Integration Contract

Model location:

models/sortsmart.keras

Input:

- RGB image
- Resized to 128 x 128 pixels
- Float32 data type
- Pixel values between 0 and 255
- Batch dimension required

MobileNetV2 preprocessing is performed inside
the model.

The backend must not normalize the input twice.

Class index mapping:

| Index | Class |
|---|---|
| 0 | cardboard |
| 1 | glass |
| 2 | metal |
| 3 | paper |
| 4 | plastic |
| 5 | trash |

The model returns six probabilities.

The predicted class is the index with the
highest probability.

The confidence is the highest probability.

The backend integration contract is proposed
and requires confirmation through integration
testing with Member 3.

## 5. Training and Evaluation

Training and validation data are used for
model development.

The test dataset is reserved for final
evaluation after model selection.

The best model is selected using validation loss.

The evaluation script will report:

- Test accuracy
- Test loss
- Precision
- Recall
- F1-score
- Confusion matrix
- Correct and incorrect prediction examples

Actual performance metrics will be recorded
after training and final evaluation.

No performance results are claimed before
training has been completed.

## 6. Model Verification

Automated tests cover:

- Class configuration
- Manifest sizes
- Duplicate image hashes
- Overlapping image paths
- Training class distribution
- Training batch dimensions
- Model architecture
- Dropout configuration
- Prediction probabilities
- Deterministic inference
- Model save and reload

The test results will be recorded after
executing the test suite.

## 7. Known Limitations

The dataset contains an unequal number of
images in each class.

The trash class has fewer training images
than the other classes.

Images may not represent all real-world
lighting conditions and backgrounds.

The model is restricted to six categories.

The model should not be considered a definitive
authority on local recycling regulations.

Dataset licensing remains unverified.

## 8. AI-Assisted Development

AI assistance was used to generate and refine
the training pipeline, evaluation script,
dataset verification script and automated tests.

The development process follows:

Specify, Generate, Inspect, Test and Refine.

Generated code is inspected and tested before
being accepted.

The MobileNetV2 transfer learning pattern
was compared with the completed Lab 3 notebook.

Dataset preparation and automated verification
code are project-specific adaptations.

## 9. Reproduction Commands

Prepare reviewed manifests:

.venv/bin/python src/training/prepare_reviewed_manifests.py

Run automated tests:

.venv/bin/python -m pytest tests/test_member2_ml.py -v

Train the model after dataset authorization:

.venv/bin/python src/training/train.py

Run final evaluation after model selection:

.venv/bin/python src/training/evaluate.py

## 10. Current Status

Dataset preparation: Implemented

Training pipeline: Implemented

Evaluation pipeline: Implemented

Automated verification: Awaiting execution

Dataset authorization: Pending

Model training: Pending

Final evaluation: Pending

Backend integration: Pending



## Final Implementation - Akinola Adebayo

Member: Member 2
Group: Group 5
Role: ML Engineer and Evaluation Lead

Model training: Completed.
Final evaluation: Completed.
Test accuracy: 83.11%.
Validation accuracy: 81.75%.
Automated tests: 11 passed.
Model reload verification: Passed.

Final documentation:

- member2_akinola_adebayo_results.md
- member2_akinola_adebayo_model_card.md
- member2_akinola_adebayo_backend_handover.md

Dataset approval and licensing remain unverified.

The trained model remains available at:

models/sortsmart.keras

Prepared by Akinola Adebayo, Member 2.


## Exact Dataset Source and Identification

Dataset: TrashNet

Kaggle identifier: feyzazkefe/trashnet

Exact source:
https://www.kaggle.com/datasets/feyzazkefe/trashnet

Reported downloaded version: Version 1

Original dataset: 2527 images.

Original deduplicated dataset: 2524 images.

Independently reviewed dataset: 2521 images.

Training: 1764 images.
Validation: 378 images.
Testing: 379 images.

The original TrashNet dataset was retained.
No alternative dataset was introduced.

The reviewed manifests were prepared by
Akinola Adebayo, Member 2.

Original group manifests:
data/manifests/

Reviewed Member 2 manifests:
data/member2_manifests/

The original test split remained unchanged.

Full dataset provenance:
docs/member2_akinola_adebayo_dataset.md

Machine-readable dataset information:
outputs/member2_akinola_adebayo_dataset_info.json

Dataset licensing and formal team approval
remain unverified.

## Original Dataset Attribution and License Verification

Original dataset: TrashNet

Original authors: Gary Thung and Mindy Yang

Original repository:
https://github.com/garythung/trashnet

Original license:
https://github.com/garythung/trashnet/blob/master/LICENSE

Original repository license: MIT

Exact download source:
https://www.kaggle.com/datasets/feyzazkefe/trashnet

### SHA256 Source Verification

The local Kaggle dataset was compared against the
original authors' dataset-resized.zip archive.

Verification results:

- Original images: 2527
- Local Kaggle images: 2527
- Matching image fingerprints: 2527
- Missing images: 0
- Extra or different images: 0
- Source verification: PASSED

All image file fingerprints matched.

The comparison did not modify the training dataset,
reviewed manifests, saved model or evaluation results.

The original repository license is preserved in:

docs/member2_trashnet_license.txt

The original MIT license provides licensing evidence
for the source repository. Kaggle-specific terms and
their applicability remain unverified.

Formal group approval remains unconfirmed.

The Member 2 contribution is intended for private
academic collaboration, subject to applicable terms.

Raw dataset images are excluded from the Git commits.

Verification performed by Akinola Adebayo,
Member 2 - ML Engineer and Evaluation Lead.


## Image Augmentation Experiment

**Author:** Akinola Adebayo

**Role:** Member 2 - ML Engineer and Evaluation Lead

### Implementation

I implemented three Keras image augmentation layers:

- RandomFlip: horizontal flipping.
- RandomRotation: factor of 0.1.
- RandomZoom: factor of 0.1.

The augmentation layers were placed before MobileNetV2
preprocessing and were active only during training.

The original dataset splits, random seed, batch size,
learning rate, dropout and frozen backbone were retained.

### Experimental Results

| Metric | Original | Augmented |
|---|---:|---:|
| Training accuracy | 88.55% | 80.27% |
| Validation accuracy | 81.75% | 77.78% |
| Validation loss | 0.5323 | 0.6201 |
| Training duration | 37.31 seconds | 40.56 seconds |
| Epochs completed | 8 | 8 |
| Trainable parameters | 7686 | 7686 |
| Test accuracy | 83.11% | Not evaluated |

### Verification

- Augmented model reload: Passed.
- Input and output shapes: Passed.
- Training image transformation: Passed.
- Augmentation disabled during inference: Passed.
- Deterministic inference: Passed.
- Prediction probability verification: Passed.
- Original model integrity: Passed.
- Original automated tests: 11 out of 11 passed.

### Observation and Model Selection

The augmented model achieved a smaller difference between
training and validation accuracy. However, its validation
accuracy was lower than the original model.

Based on validation accuracy and validation loss, I retained
the original MobileNetV2 model for backend integration.

The smaller accuracy gap alone does not establish better
generalization, especially because training accuracy was
measured on transformed images.

### Reproducibility

Training script:

src/training/train_augmented.py

Experimental results:

outputs/augmentation_experiment/

Selected production candidate:

models/sortsmart.keras

### Limitations and AI-Assisted Development

The augmentation experiment was conducted after the original
model's test evaluation. The test set was not accessed during
the augmentation experiment or its verification.

The three augmentation layers are standard Keras techniques
authorized by Member 2 but not verified against the lecturer's
course materials.

AI assistance was used to implement the experimental code,
inspect results and develop verification checks.

The original model was preserved and no additional test-set
evaluation was performed.

Formal team approval and Kaggle-specific sharing terms remain
unconfirmed.


## Final Implementation and Reproducibility Update

Author: Akinola Adebayo
Member 2 - ML Engineer and Evaluation Lead
COMP258 Fall 2026 - Group 5

Image augmentation is now implemented directly in the
configurable training pipeline, src/training/train.py.

Earlier statements about omitted augmentation describe
the original baseline development stage only.

The unified pipeline supports both configurations:

- python src/training/train.py --augmentation
- python src/training/train.py --no-augmentation

Both configurations were executed successfully and
reproduced their previous validation results.

| Metric | Baseline | Augmented |
|---|---:|---:|
| Validation accuracy | 81.75% | 77.78% |
| Validation loss | 0.5323 | 0.6201 |
| Epochs completed | 8 | 8 |
| Model reload | Passed | Passed |

The original baseline model remains selected because
it achieved better validation performance.

Selected model: models/sortsmart.keras

New training runs are saved separately under
outputs/training_runs/ and do not replace the
selected model.

Verification results:

- Automated tests: 19 out of 19 passed.
- Both training configurations reproduced.
- JPEG and PNG preprocessing verified.
- Deterministic inference verified.
- Invalid image rejection verified.
- Structured prediction output verified.
- Original model and evaluation checksums preserved.

Reference inference implementation:

src/training/member2_predict.py

Prediction evidence:

docs/member2_akinola_adebayo_prediction_examples.md

The original test accuracy remains 83.11%.
No additional test evaluation was performed.

Formal team approval and dataset redistribution
permissions remain unconfirmed.

The augmentation experiment was conducted after
the original baseline test evaluation.
