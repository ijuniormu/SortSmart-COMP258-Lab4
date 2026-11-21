"""Audit TrashNet and create reproducible seed-42, 70/15/15 manifests.

Run from the project root:
    python src/data/prepare_data.py --raw-dir data/raw

The raw directory may contain the class folders directly or inside a single
dataset folder such as ``data/raw/dataset-resized``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


SEED = 42
EXPECTED_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic", "trash"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_class_root(raw_dir: Path) -> Path:
    """Find the directory whose child folders are the six TrashNet classes."""
    candidates = [raw_dir, *[p for p in raw_dir.rglob("*") if p.is_dir()]]
    for candidate in candidates:
        names = {child.name.lower() for child in candidate.iterdir() if child.is_dir()}
        if EXPECTED_CLASSES.issubset(names):
            return candidate
    raise FileNotFoundError(
        f"Could not find {sorted(EXPECTED_CLASSES)} below {raw_dir}."
    )


def audit_images(class_root: Path, project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_rows, corrupt_rows = [], []
    for class_dir in sorted(p for p in class_root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height, mode = *image.size, image.mode
                valid_rows.append({
                    "relative_path": path.relative_to(project_root).as_posix(),
                    "label": class_dir.name.lower(),
                    "sha256": file_hash(path),
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "file_size_bytes": path.stat().st_size,
                })
            except (UnidentifiedImageError, OSError, ValueError) as error:
                corrupt_rows.append({
                    "relative_path": path.relative_to(project_root).as_posix(),
                    "label": class_dir.name.lower(),
                    "error": str(error),
                })
    return pd.DataFrame(valid_rows), pd.DataFrame(corrupt_rows)


def make_splits(data: pd.DataFrame) -> pd.DataFrame:
    train, remaining = train_test_split(
        data, test_size=0.30, random_state=SEED, stratify=data["label"]
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=SEED, stratify=remaining["label"]
    )
    return pd.concat([
        train.assign(split="train"),
        validation.assign(split="validation"),
        test.assign(split="test"),
    ], ignore_index=True).sort_values(["split", "label", "relative_path"])


def save_figures(data: pd.DataFrame, root: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    counts = data["label"].value_counts().sort_index()
    ax = counts.plot.bar(figsize=(9, 5), color="#1f77b4")
    ax.set(title="TrashNet images per class", xlabel="Class", ylabel="Images")
    plt.tight_layout(); plt.savefig(figures_dir / "class_counts.png", dpi=200); plt.close()

    split_counts = pd.crosstab(data["label"], data["split"]).reindex(
        index=sorted(EXPECTED_CLASSES), columns=["train", "validation", "test"], fill_value=0
    )
    ax = split_counts.plot.bar(figsize=(10, 5), color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set(title="Stratified split distribution", xlabel="Class", ylabel="Images")
    ax.legend(title="Split")
    plt.tight_layout(); plt.savefig(figures_dir / "split_distribution.png", dpi=200); plt.close()

    examples = data.groupby("label", group_keys=False).sample(n=1, random_state=SEED)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for axis, (_, row) in zip(axes.ravel(), examples.sort_values("label").iterrows()):
        with Image.open(root / row["relative_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(row["label"].title()); axis.axis("off")
    fig.suptitle("One audited TrashNet sample per class")
    plt.tight_layout(); plt.savefig(figures_dir / "sample_images.png", dpi=200, bbox_inches="tight"); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    root = Path.cwd().resolve()
    raw_dir = (root / args.raw_dir).resolve() if not args.raw_dir.is_absolute() else args.raw_dir
    manifest_dir = (root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    figures_dir = (root / args.figures_dir).resolve() if not args.figures_dir.is_absolute() else args.figures_dir
    manifest_dir.mkdir(parents=True, exist_ok=True)

    class_root = find_class_root(raw_dir)
    found_classes = {p.name.lower() for p in class_root.iterdir() if p.is_dir()}
    valid, corrupt = audit_images(class_root, root)
    if valid.empty:
        raise RuntimeError("No readable images were found.")
    # Keep one deterministic canonical file per byte-identical image. This stops
    # identical images from leaking across train/validation/test boundaries.
    valid = valid.sort_values("relative_path").reset_index(drop=True)
    duplicates = valid[valid.duplicated("sha256", keep=False)].sort_values("sha256")
    split_input = valid.drop_duplicates("sha256", keep="first").copy()
    split_data = make_splits(split_input)

    valid.to_csv(manifest_dir / "all_images.csv", index=False)
    corrupt.to_csv(manifest_dir / "corrupt_files.csv", index=False)
    duplicates.to_csv(manifest_dir / "duplicates.csv", index=False)
    for split in ("train", "validation", "test"):
        split_data[split_data["split"] == split].to_csv(manifest_dir / f"{split}.csv", index=False)
    save_figures(split_data, root, figures_dir)

    summary = {
        "seed": SEED,
        "class_root": class_root.relative_to(root).as_posix(),
        "expected_classes": sorted(EXPECTED_CLASSES),
        "found_classes": sorted(found_classes),
        "missing_expected_classes": sorted(EXPECTED_CLASSES - found_classes),
        "unexpected_class_directories": sorted(found_classes - EXPECTED_CLASSES),
        "valid_images": int(len(valid)),
        "images_used_for_splits": int(len(split_input)),
        "duplicate_copies_excluded_from_splits": int(len(valid) - len(split_input)),
        "corrupt_images": int(len(corrupt)),
        "exact_duplicate_files": int(len(duplicates)),
        "exact_duplicate_hash_groups": int(duplicates["sha256"].nunique()) if not duplicates.empty else 0,
        "class_counts_before_deduplication": valid["label"].value_counts().sort_index().astype(int).to_dict(),
        "class_counts_used_for_splits": split_input["label"].value_counts().sort_index().astype(int).to_dict(),
        "split_counts": split_data["split"].value_counts().sort_index().astype(int).to_dict(),
    }
    (manifest_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Manifests: {manifest_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
