# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Compatibility entry point for augmented training

if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main(use_augmentation=True)
