import argparse
import json
import os
import re
from pathlib import Path

os.environ["USE_TF"] = "0"

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "docs" / "retrieval_validation_questions.md"


def load_questions() -> list[str]:
    lines = QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [re.sub(r"^\d+\.\s*", "", line) for line in lines if re.match(r"^\d+\.\s+", line)]


def compare(name: str) -> None:
    folder = ROOT / "artifacts" / "embeddings" / name
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(folder / "index.faiss"))
    model = SentenceTransformer(metadata["model"])

    questions = load_questions()
    vectors = model.encode(questions, normalize_embeddings=True, show_progress_bar=True)
    scores, positions = index.search(np.asarray(vectors, dtype="float32"), 1)

    results = []
    for question, score, position in zip(questions, scores, positions):
        chunk = metadata["chunks"][int(position[0])]
        result = {
            "question": question,
            "score": round(float(score[0]), 4),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "preview": chunk["text"][:300],
        }
        results.append(result)
        print(f"{result['score']:.4f} | {result['source']} | {question}")

    output = {
        "setting": name,
        "chunk_size_words": metadata["chunk_size_words"],
        "overlap_words": metadata["overlap_words"],
        "average_top1_score": round(float(np.mean(scores)), 4),
        "results": results,
    }
    (folder / "retrieval_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(f"Average top-1 score: {output['average_top1_score']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    compare(parser.parse_args().name)
