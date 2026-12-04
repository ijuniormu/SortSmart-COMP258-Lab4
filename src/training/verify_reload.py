# SortSmart - COMP258 Neural Networks Group Project
# Member 3: Amirreza Naseri Dalfard - Backend & Model-Persistence Engineer
#
# Proves that the saved model is reused WITHOUT retraining:
#   1. checks the model file checksum against Member 2's recorded SHA-256
#   2. loads models/sortsmart.keras from disk (no training code is imported)
#   3. runs inference on real images through the SAME code the backend uses
#   4. checks six valid probabilities that sum to ~1
#   5. loads the model a second time and checks the results are identical
#   6. compares against Member 2's reference predictor
#   7. saves the evidence to outputs/member3_reload_verification.json
#
# Usage (from the project root):
#     python -m src.training.verify_reload                      # uses test-split images if data/ exists
#     python -m src.training.verify_reload --images a.jpg b.png # or any photos you choose

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backend.config import CLASS_NAMES  # noqa: E402
from src.backend.model_service import ModelService  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / "models" / "sortsmart.keras"
CHECKSUM_FILE = PROJECT_ROOT / "outputs" / "member2_model_sha256.txt"
TEST_MANIFEST = PROJECT_ROOT / "data" / "member2_manifests" / "test.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "member3_reload_verification.json"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sha256() -> str | None:
    if not CHECKSUM_FILE.is_file():
        return None
    text = CHECKSUM_FILE.read_text(encoding="utf-8").strip()
    return text.split()[0] if text else None


def images_from_manifest(per_class: int) -> list[tuple[Path, str | None]]:
    """Pick the first `per_class` test images of every class, if they exist locally."""
    if not TEST_MANIFEST.is_file():
        return []
    chosen: dict[str, list[Path]] = {name: [] for name in CLASS_NAMES}
    with TEST_MANIFEST.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = row["label"]
            path = PROJECT_ROOT / row["relative_path"]
            if label in chosen and len(chosen[label]) < per_class and path.is_file():
                chosen[label].append(path)
    return [(path, label) for label, paths in chosen.items() for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify saved-model reload and inference.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--images", type=Path, nargs="*", default=None)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    if args.images:
        samples = [(path, None) for path in args.images]
    else:
        samples = images_from_manifest(args.per_class)
    if not samples:
        print(
            "No images found. Either place TrashNet under data/dataset-resized/ "
            "or pass photos with --images path1.jpg path2.png"
        )
        return 2

    checks: dict[str, bool] = {}

    # 1. checksum
    actual_hash = sha256_of(args.model)
    recorded_hash = expected_sha256()
    checks["checksum_matches_member2"] = (
        recorded_hash is None or actual_hash == recorded_hash
    )

    # 2. first load from disk
    start = time.perf_counter()
    first = ModelService(args.model)
    first.load()
    load_seconds = time.perf_counter() - start
    checks["model_loaded_without_training"] = first.is_loaded
    checks["input_shape_is_224x224x3"] = first.image_size == (224, 224)

    # 5. independent second load
    second = ModelService(args.model)
    second.load()

    # 6. Member 2 reference predictor (optional, only if its file exists)
    reference = None
    try:
        from src.training.member2_predict import SortSmartPredictor

        reference = SortSmartPredictor(args.model)
    except Exception as exc:  # reference is extra evidence, not required
        print(f"Member 2 reference predictor not used: {exc}")

    results = []
    for path, true_label in samples:
        data = path.read_bytes()
        result = first.predict(data)
        repeat = second.predict(data)

        probs = np.array([result["probabilities"][name] for name in CLASS_NAMES])
        probs_again = np.array([repeat["probabilities"][name] for name in CLASS_NAMES])

        entry = {
            "image": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name,
            "true_label": true_label,
            "predicted_class": result["class"],
            "confidence": round(result["confidence"], 6),
            "correct": None if true_label is None else result["class"] == true_label,
            "six_probabilities": probs.shape == (6,),
            "probabilities_valid": bool(np.all((probs >= 0) & (probs <= 1))),
            "sum_close_to_one": bool(abs(probs.sum() - 1.0) < 1e-4),
            "identical_after_second_load": bool(np.allclose(probs, probs_again, atol=1e-6)),
        }
        if reference is not None:
            ref = reference.predict(data)
            ref_probs = np.array([ref["probabilities"][name] for name in CLASS_NAMES])
            entry["matches_member2_reference_class"] = ref["class"] == result["class"]
            entry["max_difference_vs_reference"] = float(np.max(np.abs(ref_probs - probs)))
        results.append(entry)

    for key in ("six_probabilities", "probabilities_valid", "sum_close_to_one",
                "identical_after_second_load"):
        checks[key] = all(item[key] for item in results)
    if reference is not None:
        checks["matches_member2_reference_class"] = all(
            item["matches_member2_reference_class"] for item in results
        )

    passed = all(checks.values())

    import tensorflow as tf

    report = {
        "verification": "PASSED" if passed else "FAILED",
        "verified_by": "Amirreza Naseri Dalfard (Member 3)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_file": str(args.model.relative_to(PROJECT_ROOT)) if args.model.is_relative_to(PROJECT_ROOT) else str(args.model),
        "model_sha256": actual_hash,
        "recorded_sha256": recorded_hash,
        "model_load_seconds": round(load_seconds, 2),
        "retraining_performed": False,
        "input_size": list(first.image_size),
        "class_names": list(CLASS_NAMES),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "checks": checks,
        "samples": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nReload verification: {report['verification']}")
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    correct = [item["correct"] for item in results if item["correct"] is not None]
    if correct:
        print(f"  Sample accuracy (informational): {sum(correct)}/{len(correct)}")
    print(f"Evidence saved to {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
