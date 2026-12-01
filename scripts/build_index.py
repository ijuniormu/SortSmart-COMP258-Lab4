import argparse
import json
import os
import sys
from pathlib import Path

os.environ["USE_TF"] = "0"

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.chunking import load_markdown_documents, make_chunks


def build_index(chunk_size: int, overlap: int, name: str) -> None:
    documents = load_markdown_documents(ROOT / "knowledge_base")
    chunks = make_chunks(documents, chunk_size, overlap)
    if not chunks:
        raise RuntimeError("No Markdown documents found in knowledge_base")

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    output_dir = ROOT / "artifacts" / "embeddings" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "index.faiss"))
    np.save(output_dir / "embeddings.npy", embeddings)

    metadata = {
        "model": model_name,
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Built {len(chunks)} chunks in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--overlap", type=int, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    build_index(args.chunk_size, args.overlap, args.name)