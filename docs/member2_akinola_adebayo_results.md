# SortSmart - Final Model Results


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


## Member 2 - Akinola Adebayo


**Name:** Akinola Adebayo
**Member:** Member 2
**Group:** Group 5
**Role:** ML Engineer and Evaluation Lead
**Course:** COMP258 Neural Networks
**Semester:** Fall 2026
**Project:** SortSmart


## Standardized Results Summary

| Parameter | Result |
|---|---|
| Problem type | Multiclass image classification |
| Dataset | TrashNet |
| Total images | 2521 |
| Training images | 1764 |
| Validation images | 378 |
| Test images | 379 |
| Split | Approximately 70/15/15 |
| Random seed | 42 |
| Model | MobileNetV2 |
| Input shape | 128 x 128 x 3 |
| Output shape | 6 |
| Total parameters | 2265670 |
| Trainable parameters | 7686 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | sparse_categorical_crossentropy |
| Batch size | 32 |
| Epochs completed | 8 |
| Best epoch | 8 |
| Validation accuracy | 81.75% |
| Validation loss | 0.5323 |
| Test accuracy | 83.11% |
| Test loss | 0.5188 |
| Macro F1-score | 80.20% |
| Weighted F1-score | 82.91% |
| Correct predictions | 315 |
| Incorrect predictions | 64 |
| Training duration | 37.31 seconds |
| Saved model | models/sortsmart.keras |
| Reload verification | PASSED |
| Automated tests | 11 passed |

## Model Architecture

The model uses a frozen MobileNetV2 backbone
with pretrained ImageNet weights.

The architecture consists of:

- RGB input of 128 x 128 x 3.
- Internal MobileNetV2 preprocessing.
- Frozen MobileNetV2 feature extraction.
- Global average pooling.
- Dropout regularization of 30%.
- Dense output layer with six neurons.
- Softmax activation.

## Per-Class Performance

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| cardboard | 0.9000 | 0.9000 | 0.9000 | 60.0 |
| glass | 0.7867 | 0.7763 | 0.7815 | 76.0 |
| metal | 0.7183 | 0.8361 | 0.7727 | 61.0 |
| paper | 0.8941 | 0.8539 | 0.8736 | 89.0 |
| plastic | 0.8553 | 0.9028 | 0.8784 | 72.0 |
| trash | 0.8333 | 0.4762 | 0.6061 | 21.0 |
| macro avg | 0.8313 | 0.7909 | 0.8020 | 379.0 |
| weighted avg | 0.8345 | 0.8311 | 0.8291 | 379.0 |


## Results Interpretation

The model performed well in identifying cardboard,
paper and plastic.

Some glass images were incorrectly classified as
metal because of similarities in visual features.

The trash category achieved the lowest recall.
The limited number of training examples may have
contributed to this result.

## Dataset Governance

Three conflicting duplicate image groups were
excluded from independently reviewed manifests.

The original group manifests were preserved.

All 2521 retained image hashes were verified.
No exact duplicate hashes were found across splits.
The original test split remained unchanged.

Formal team approval and dataset licensing
remain unverified.

## Generalization Methods

- Transfer learning.
- Frozen pretrained backbone.
- Dropout regularization.
- Early stopping configuration.
- Best validation-loss checkpoint.
- Separate training, validation and test sets.

Data augmentation was not implemented because
the specific methods were not verified in the
reviewed lecturer materials.

## Model Persistence

The trained model was saved in Keras format.

The saved model was loaded without retraining.
Repeated loads produced consistent predictions
on eight verification samples.

## AI-Assisted Development

The development workflow followed:

Specify, Generate, Inspect, Test and Refine.

AI assistance supported code generation,
troubleshooting, testing and documentation.

All eleven automated tests passed.

## Limitations

- Unequal class distributions.
- Low recall for the trash category.
- Possible generalization gap.
- Near-duplicate images were not assessed.
- Real-world performance remains unverified.
- Dataset approval and licensing remain pending.
- Image augmentation was omitted from the original baseline model only.
- Backend integration requires team testing.

## Contribution

Prepared by Akinola Adebayo,
Member 2 - ML Engineer and Evaluation Lead.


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
