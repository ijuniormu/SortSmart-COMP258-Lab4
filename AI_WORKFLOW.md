# SortSmart AI Workflow

## Local RAG Retrieval
SortSmart uses approved Markdown documents in `knowledge_base/` as its local retrieval corpus. The documents are embedded with `sentence-transformers/all-MiniLM-L6-v2` and searched with FAISS cosine-style inner-product similarity over normalized embeddings.

## Chunking Experiment
Two word-based chunking configurations were compared using the eight questions in `docs/retrieval_validation_questions.md`.

| Setting | Chunk size | Overlap | Chunks | Average top-1 score |
|---|---:|---:|---:|---:|
| A (chosen) | 120 words | 20 words | 17 | 0.5419 |
| B | 220 words | 40 words | 10 | 0.4979 |

Setting A was selected because it achieved the higher average top-1 retrieval score. Manual inspection also showed that it selected the expected project or waste-sorting source for all eight validation questions.

## Reproducibility
Build an index with:

```powershell
python scripts/build_index.py --chunk-size 120 --overlap 20 --name setting_a

Compare it with:
python scripts/compare_chunking.py --name setting_a