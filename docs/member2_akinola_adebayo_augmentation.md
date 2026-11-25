# SortSmart - Image Augmentation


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
