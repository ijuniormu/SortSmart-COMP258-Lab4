# SortSmart - Backend Integration Handover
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
