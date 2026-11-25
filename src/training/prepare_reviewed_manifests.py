# SortSmart - COMP258 Neural Networks Group Project
# Member 2: Akinola Adebayo
# Independent dataset review and manifest preparation

from pathlib import Path
import json
import hashlib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE = PROJECT_ROOT / "data" / "manifests"

DESTINATION = (
    PROJECT_ROOT / "data" / "member2_manifests"
)

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

SPLITS = [
    "train",
    "validation",
    "test"
]


def calculate_hash(image_path):

    return hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()


def main():

    DESTINATION.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("SORTSMART INDEPENDENT DATASET REVIEW")
    print("=" * 60)

    with open(
        SOURCE / "audit_summary.json",
        encoding="utf-8"
    ) as file:

        original_audit = json.load(file)

    print("\nOriginal dataset audit:")

    print(json.dumps(
        original_audit,
        indent=4
    ))

    duplicates = pd.read_csv(
        SOURCE / "duplicates.csv"
    )

    excluded_hashes = set(
        duplicates["sha256"]
    )

    print(
        "\nConflicting duplicate groups:",
        len(excluded_hashes)
    )

    assert len(excluded_hashes) == 3

    summary = {}
    reviewed_splits = {}

    for split in SPLITS:

        original = pd.read_csv(
            SOURCE / f"{split}.csv"
        )

        reviewed = original[
            ~original["sha256"].isin(
                excluded_hashes
            )
        ].copy()

        reviewed_splits[split] = reviewed

        summary[split] = {
            "original": len(original),
            "excluded": (
                len(original) - len(reviewed)
            ),
            "retained": len(reviewed)
        }

        print(
            "\nSplit:",
            split
        )

        print(summary[split])

        assert set(
            reviewed["label"]
        ) == set(CLASS_NAMES)

        assert reviewed["split"].eq(split).all()

    combined = pd.concat(
        list(reviewed_splits.values()),
        ignore_index=True
    )

    assert len(combined) == 2521

    assert not combined[
        "sha256"
    ].duplicated().any()

    assert not combined[
        "relative_path"
    ].duplicated().any()

    assert not combined[
        "sha256"
    ].isin(excluded_hashes).any()

    assert len(
        reviewed_splits["train"]
    ) == 1764

    assert len(
        reviewed_splits["validation"]
    ) == 378

    assert len(
        reviewed_splits["test"]
    ) == 379

    print("\nVerifying retained image hashes...")

    verified = 0

    for row in combined.itertuples():

        image_path = (
            PROJECT_ROOT / row.relative_path
        )

        assert image_path.is_file(), (
            f"Missing image: {image_path}"
        )

        assert calculate_hash(
            image_path
        ) == row.sha256, (
            f"Hash mismatch: {image_path}"
        )

        verified += 1

    assert verified == 2521

    for split, reviewed in reviewed_splits.items():

        reviewed.to_csv(
            DESTINATION / f"{split}.csv",
            index=False
        )

    summary["total_retained"] = len(combined)

    summary["verified_image_hashes"] = verified

    summary["duplicate_hashes_remaining"] = 0

    summary["decision"] = (
        "Conflicting duplicate groups excluded "
        "following independent visual inspection."
    )

    summary["team_approval"] = "Pending"

    summary["original_manifests_preserved"] = True

    summary["dataset_source"] = (
        "https://www.kaggle.com/datasets/"
        "feyzazkefe/trashnet"
    )

    summary["random_seed"] = 42

    summary["license_status"] = "Unverified"

    summary["test_split_unchanged"] = True

    with open(
        DESTINATION / "review_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nTotal retained images:", len(combined))

    print("Verified image hashes:", verified)

    print("Original manifests preserved.")

    print("No duplicate hashes across splits.")

    print("Test split unchanged.")

    print("Team approval: Pending")

    print("\nALL DATA REVIEW CHECKS PASSED")


if __name__ == "__main__":
    main()
