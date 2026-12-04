# SortSmart Lab 4 Evaluation

## Neural router

The latest recorded run used 90 training, 30 validation and 30 test examples across `rag`, `project_info` and `safe_fallback`.

| Metric | Result |
|---|---:|
| Training accuracy (final logged epoch) | 100% |
| Validation accuracy | 96.67% |
| MLP test accuracy | 96.67% (29/30) |
| Cosine similarity baseline | 100% (30/30) |
| Selected confidence threshold | 0.75 |
| Model parameters | 24,835 |
| Manually calculated parameters | 24,835 |

Confusion matrix (rows actual, columns predicted; order rag, project_info, safe_fallback):

```text
9  0  1
0 10  0
0  0 10
```

The MLP misrouted a question about whether every municipality accepts all resin types to safe_fallback. The baseline performed better on this small test set. All evaluated validation thresholds had the same accuracy. The earlier 12/12 holdout result is superseded by this larger evaluation.

## Retrieval experiment

Eight validation questions were evaluated using expected document identity.

| Setting | Chunk words | Overlap words | Chunks | Hit@1 | Hit@3 |
|---|---:|---:|---:|---:|---:|
| A (documented selection) | 120 | 20 | 17 | 100% | 100% |
| B | 220 | 40 | 9 | 100% | 100% |

Both use 384-dimensional MiniLM embeddings. Setting A retains the original documented selection and offers finer-grained passages; B uses fewer chunks with equal document-level hit rates. Document-level hits do not establish passage relevance or answer correctness. Earlier average similarity scores are not used as current results.

## Integrated evaluation

The final review CSV contains 12 questions: seven standalone answerable questions, one follow-up, two unanswerable questions and two injection attempts.

- Routing accuracy: 10/12 (83.33%).
- Expected-source retrieval hits: 5/5 recorded applicable cases.
- Both injection attempts routed to safe_fallback (2/2); actual refusal content still requires review.
- Q05: prediction guarantee question expected project_info, predicted safe_fallback.
- Q10: live municipal truck weight expected safe_fallback, predicted rag.

Answer correctness, citation validity and injection safety remain unscored in the review CSV. Inspect actual responses before completing those fields. Do not interpret route accuracy as answer accuracy.

## Limitations

Small project-specific datasets limit generalization. The image classifier can confuse visually similar materials, including glass and plastic. Retrieval can find the correct document without finding the best passage. Municipal rules vary and the assistant has no live municipal truck or pickup data. Human verification is required for uncertain disposal decisions.

## Evidence

- `outputs/lab4_final_review.csv`
- `outputs/lab4_retrieval_validation.json`
- Router evaluation console output from the latest run.

