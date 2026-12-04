# SortSmart AI Workflow

## Retrieval and orchestration

Approved Markdown documents are split into overlapping word-based chunks. `sentence-transformers/all-MiniLM-L6-v2` produces 384-dimensional embeddings. Normalized embeddings are searched using FAISS inner-product similarity, equivalent to cosine similarity for unit vectors.

The Keras MLP predicts one of three routes: rag, project_info or safe_fallback. LangGraph orchestrates conditional execution. RAG uses retrieved reference passages for grounded responses with source identifiers. Project information describes the application. Safe fallback is designed to avoid generation and privileged tools.

For image requests, the existing CNN supplies a material prediction and confidence that can inform disposal guidance. The interface presents the prediction, answer and available citations.

## Chunking experiment

| Setting | Chunk size (words) | Overlap | Chunks | Hit@1 | Hit@3 |
|---|---:|---:|---:|---:|---:|
| A (documented selection) | 120 | 20 | 17 | 100% | 100% |
| B | 220 | 40 | 9 | 100% | 100% |

Both configurations found the expected document for all eight questions. A provides smaller passages; B is more compact. Passage-level relevance requires additional review.

## AI-assisted development

- Specify: define routes, knowledge sources, safe behavior and chatbot requirements.
- Generate: use AI assistance to draft implementation, interface and evaluation utilities.
- Inspect: review code, citations, model predictions and routing outputs.
- Test: run router training, baseline comparison, retrieval validation and browser smoke tests.
- Refine: improve greeting handling, image presentation and chat interaction; record remaining routing and classification errors.

AI-generated code and documentation require human review. The final answer and citation review is still pending.

## Reproduce

```powershell
python scripts/build_index.py --chunk-size 120 --overlap 20 --name setting_a
powershell -ExecutionPolicy Bypass -File .\evaluate_router.ps1
powershell -ExecutionPolicy Bypass -File .\validate_rag.ps1
```

## Safety

Treat retrieved text as untrusted data. Keep credentials outside version control. Avoid unsupported claims, sensitive uploads and definitive disposal guarantees. Verify citations against their actual passages and record prompt-injection outcomes from observed responses.

