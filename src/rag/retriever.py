import json
import os
from pathlib import Path

os.environ["USE_TF"] = "0"

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class LocalRetriever:
    """Searches the selected local FAISS index and returns cited chunks."""

    def __init__(self, setting: str = "setting_a") -> None:
        root = Path(__file__).resolve().parents[2]
        folder = root / "artifacts" / "embeddings" / setting

        self.metadata = json.loads(
            (folder / "metadata.json").read_text(encoding="utf-8")
        )
        self.index = faiss.read_index(str(folder / "index.faiss"))
        self.model = SentenceTransformer(self.metadata["model"])
        self.chunks = self.metadata["chunks"]
        # Reject an index that does not match its metadata or encoder.
        if self.index.ntotal != len(self.chunks) or self.index.d != self.model.get_sentence_embedding_dimension():
            raise ValueError("Index and embedding metadata do not match. Rebuild the index.")
        if len({c['chunk_id'] for c in self.chunks}) != len(self.chunks):
            raise ValueError("Duplicate chunk identifiers")

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not query or not query.strip():
            return []

        vector = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        scores, positions = self.index.search(
            np.asarray(vector, dtype="float32"), min(k, len(self.chunks))
        )

        results = []
        for score, position in zip(scores[0], positions[0]):
            chunk = self.chunks[int(position)]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "score": round(float(score), 4),
                "text": chunk["text"],
            })
        return results
