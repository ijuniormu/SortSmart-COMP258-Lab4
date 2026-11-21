# SortSmart — Dataset and Data Pipeline Specification

## Purpose
SortSmart is a waste-image classification project. Member 1 owns the dataset
governance and reproducible preparation pipeline used by downstream training,
validation, test, and model-evaluation work.

## Dataset
- **Source:** Kaggle dataset `feyzazkefe/trashnet` (TrashNet).
- **Expected classes:** `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.
- **Raw-data location:** `data/raw/` (ignored by Git because image files are large).
- **Licence status:** the linked Kaggle entry reports its licence as `Unknown`.
  The team must verify the original dataset's permitted use before publication,
  redistribution, or commercial deployment.

## Reproducibility contract
`src/data/prepare_data.py` uses seed **42**, verifies images with Pillow,
records SHA-256 hashes, detects byte-identical duplicates, and creates a
stratified **70/15/15** train/validation/test split.

## Outputs
- `data/manifests/train.csv`, `validation.csv`, `test.csv`, `all_images.csv`
- `data/manifests/audit_summary.json`, `corrupt_files.csv`, `duplicates.csv`
- `outputs/figures/class_counts.png`, `split_distribution.png`, `sample_images.png`

## Data-governance rule
Do not train or evaluate until `audit_summary.json` reports zero corrupt files
and the team has reviewed duplicate groups. Exact duplicates must not cross
split boundaries because they inflate evaluation scores.
