# SortSmart - Exact Dataset Identification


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

Group: Group 5
Course: COMP258 Neural Networks
Semester: Fall 2026
Role: ML Engineer and Evaluation Lead

## 1. Original Dataset Source

Dataset name: TrashNet

Dataset provider: Kaggle

Kaggle uploader: feyzazkefe

Exact dataset identifier: feyzazkefe/trashnet

Reported downloaded version: Version 1

Dataset source:
https://www.kaggle.com/datasets/feyzazkefe/trashnet

Local dataset directory:
data/dataset-resized/

The original TrashNet dataset was retained to
maintain compatibility with the SortSmart group
project and its six waste classification categories.

No replacement dataset was introduced.

## 2. Independent Dataset Review

The original dataset contained 2527 images.

The original group preparation process removed
three duplicate copies, leaving 2524 images.

Three conflicting duplicate image groups were
identified:

- glass115.jpg and metal91.jpg
- glass176.jpg and plastic152.jpg
- glass389.jpg and plastic332.jpg

The remaining images associated with these
conflicting hashes were excluded from separate
Member 2 manifests.

This resulted in 2521 retained images.

The original group manifests were preserved.

Original manifests:
data/manifests/

Independently reviewed manifests:
data/member2_manifests/

No original dataset images were deleted.

## 3. Final Dataset Distribution

| Split | Images | Percentage |
|---|---:|---:|
| Train | 1764 | 69.97% |
| Validation | 378 | 14.99% |
| Test | 379 | 15.03% |
| Total | 2521 | 100% |


## 4. Class Distribution

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| cardboard | 282 | 61 | 60 | 403 |
| glass | 348 | 74 | 76 | 498 |
| metal | 286 | 62 | 61 | 409 |
| paper | 416 | 89 | 89 | 594 |
| plastic | 336 | 72 | 72 | 480 |
| trash | 96 | 20 | 21 | 137 |


## 5. Dataset Integrity and Reproducibility

The original split was generated using random seed 42.

The independently reviewed manifests preserve
the original split assignments of retained images.

No repeated SHA256 hashes were found across
the reviewed training, validation and test splits.

The original test manifest remained unchanged.

The reviewed manifests and their SHA256 fingerprints
are recorded in:

outputs/member2_akinola_adebayo_dataset_info.json

## 6. Model Compatibility

The dataset supports the six SortSmart classes:

0. cardboard
1. glass
2. metal
3. paper
4. plastic
5. trash

Images are resized to 128 x 128 RGB pixels.

The saved MobileNetV2 model includes its own
preprocessing.

The trained model is located at:

models/sortsmart.keras

## 7. Dataset Governance

The independent review was completed by
Akinola Adebayo, Member 2.

Formal team approval remains unconfirmed.

The Kaggle dataset license remains unverified.

The implementation is a provisional academic
prototype.

Raw dataset images are not included in the
Member 2 Git commit.

Permission to redistribute dataset images and
share derived model artifacts must be established
under the applicable dataset terms.

## 8. Contribution

Prepared by Akinola Adebayo.

Member 2 - ML Engineer and Evaluation Lead.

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
