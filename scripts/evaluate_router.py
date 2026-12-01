import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.router.predict import NeuralRouter


def main() -> None:
    with (ROOT / "data" / "router_test.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    router = NeuralRouter()
    results = []
    correct = 0

    for row in rows:
        prediction = router.route(row["text"])
        is_correct = prediction["route"] == row["label"]
        correct += int(is_correct)
        results.append({
            "text": row["text"],
            "expected": row["label"],
            "predicted": prediction["route"],
            "confidence": prediction["confidence"],
            "correct": is_correct,
        })
        print(
            f"expected={row['label']} predicted={prediction['route']} "
            f"confidence={prediction['confidence']} | {row['text']}"
        )

    accuracy = correct / len(rows)
    report = {"total": len(rows), "correct": correct, "accuracy": round(accuracy, 4), "results": results}
    output = ROOT / "outputs" / "router_evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Accuracy: {accuracy:.2%} ({correct}/{len(rows)})")


if __name__ == "__main__":
    main()
