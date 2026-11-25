# SortSmart - Model Card Contribution
## Member 2 - Akinola Adebayo


Name: Akinola Adebayo
Member: Member 2
Group: Group 5
Role: ML Engineer and Evaluation Lead
Course: COMP258 Neural Networks
Project: SortSmart
Semester: Fall 2026


## Model Details

Model: MobileNetV2 transfer learning
Framework: TensorFlow and Keras
Saved model: models/sortsmart.keras

## Intended Use

SortSmart is an educational waste classification
prototype designed to identify six waste categories.

It should not replace local recycling regulations
or professional waste assessment.

## Training Data

Dataset: TrashNet

Source:
https://www.kaggle.com/datasets/feyzazkefe/trashnet

Training images: 1764
Validation images: 378
Test images: 379
Total retained images: 2521
Random seed: 42

Conflicting duplicate groups were excluded.
Original group manifests were preserved.

Dataset licensing and team approval remain
unverified.

## Architecture

Frozen MobileNetV2 backbone with ImageNet weights.
Global average pooling.
Dropout of 30%.
Dense layer with six softmax outputs.

## Training Configuration

Optimizer: Adam
Learning rate: 0.001
Batch size: 32
Epochs: 8
Loss: Sparse categorical crossentropy

## Evaluation

Test accuracy: 83.11%
Macro F1-score: 80.20%
Weighted F1-score: 82.91%

Correct predictions: 315
Incorrect predictions: 64

## Limitations and Responsible Use

The model has limited performance for the trash
category and may misclassify similar materials.

Confidence scores do not guarantee correctness.

Image augmentation was omitted.

Real-world generalization has not been established.

The model remains a provisional educational
prototype.

## Author

Akinola Adebayo
Member 2 - ML Engineer and Evaluation Lead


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
