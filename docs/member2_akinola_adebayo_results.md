# SortSmart - Final Model Results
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
- Image augmentation was omitted.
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
