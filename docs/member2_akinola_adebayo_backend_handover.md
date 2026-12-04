# SortSmart - Backend Integration Handover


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


Name: Akinola Adebayo
Member: Member 2
Group: Group 5
Role: ML Engineer and Evaluation Lead
Course: COMP258 Neural Networks
Project: SortSmart
Semester: Fall 2026


## Saved Model

models/sortsmart.keras

TensorFlow: 2.21.0
Keras: 3.12.4

Final test accuracy: 83.11%

The model is trained and can be loaded without
retraining.

## Input Contract

- Image dimensions: 128 x 128 pixels.
- Three RGB channels.
- TensorFlow bilinear resizing.
- Data type: float32.
- Pixel values: 0 to 255.
- Batch shape: (1, 128, 128, 3).

MobileNetV2 preprocessing is already included
inside the saved model.

Do not apply external normalization.

## Output Contract

Output shape: (1, 6).

| Index | Class |
|---|---|
| 0 | cardboard |
| 1 | glass |
| 2 | metal |
| 3 | paper |
| 4 | plastic |
| 5 | trash |

The predicted class is the index of the highest
softmax probability.

Confidence is the highest probability.

## Reference Inference Code

    import numpy as np
    import tensorflow as tf
    from tensorflow import keras

    CLASS_NAMES = [
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash"
    ]

    model = keras.models.load_model(
        "models/sortsmart.keras",
        compile=False
    )

    def predict_image(image_bytes):

        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )

        image = tf.image.resize(
            image,
            (128, 128),
            method="bilinear"
        )

        image = tf.cast(image, tf.float32)
        image = tf.expand_dims(image, axis=0)

        probabilities = model(
            image,
            training=False
        ).numpy()[0]

        index = int(np.argmax(probabilities))

        return {
            "class": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {
                name: float(probabilities[i])
                for i, name in enumerate(CLASS_NAMES)
            }
        }

## Backend Responsibilities

- Load the trained model once during startup.
- Validate uploaded image types and sizes.
- Handle invalid images.
- Return all six probabilities.
- Provide health and prediction endpoints.
- Test frontend compatibility.

The reference code requires integration testing
by Member 3.

## Verification

Eleven automated Member 2 tests passed.

Trained model reload verification passed.

Dataset licensing and formal approval remain
unverified.

## Prepared By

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


## Augmentation Experiment Update

An alternative model with image augmentation was trained
and verified successfully.

The original model remains selected because it achieved
higher validation accuracy and lower validation loss.

Member 3 should continue using models/sortsmart.keras.

The existing preprocessing and prediction contract
remain unchanged.

See docs/member2_akinola_adebayo_augmentation.md
for the experimental results.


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
