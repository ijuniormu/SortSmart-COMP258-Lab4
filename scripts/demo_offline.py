import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.retriever import LocalRetriever


if __name__ == "__main__":
    question = "Can a glass jar be recycled?"
    retriever = LocalRetriever(setting="setting_a")
    results = retriever.search(question, k=2)

    print(f"Question: {question}")
    for number, result in enumerate(results, start=1):
        print(f"Result {number}")
        print(f"Source: {result['source']}")
        print(f"Score: {result['score']}")
        print(f"Text: {result['text']}")