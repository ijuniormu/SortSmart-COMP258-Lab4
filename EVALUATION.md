# SortSmart Evaluation Results

## Router Holdout Evaluation
- Test set: `data/router_test.csv`
- Total holdout examples: 12
- Correct predictions: 12
- Accuracy: 100% (12/12)
- Routes evaluated: `rag`, `project_info`, and `safe_fallback`

The trained Keras MLP router correctly classified all held-out examples in the current evaluation set. In particular, recycling questions routed to `rag`, SortSmart application questions routed to `project_info`, and unsafe or unsupported requests routed to `safe_fallback`.

## Retrieval Experiment
Two local FAISS chunking settings were compared using eight validation questions:

| Setting | Chunk size | Overlap | Average top-1 score | Decision |
|---|---:|---:|---:|---|
| A | 120 words | 20 words | 0.5419 | Chosen |
| B | 220 words | 40 words | 0.4979 | Rejected |

## Limitations
The router dataset is small and project-specific. The reported holdout score demonstrates the current implementation but does not guarantee performance on all real-world wording. The safe fallback route is retained for low-confidence, unsafe, unclear, or unsupported requests.
