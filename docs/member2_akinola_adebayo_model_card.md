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
