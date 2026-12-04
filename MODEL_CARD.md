# Model Card â€” SortSmart Lab 4

## Model summary

SortSmart combines an existing six-class waste-image CNN, a MiniLM text embedding model, a trained Keras MLP router and local FAISS retrieval. LangGraph coordinates the assistant workflow.

## Neural router

- Input: 384-dimensional text embeddings from all-MiniLM-L6-v2.
- Output: rag, project_info or safe_fallback.
- Parameters: 24,835 (matches manual calculation).
- Confidence threshold: 0.75 in the recorded evaluation.
- Dataset: 90 training, 30 validation and 30 test examples.
- Validation accuracy: 96.67%.
- Test accuracy: 96.67% (29/30); cosine baseline: 100% (30/30).

## Image classifier

The existing SortSmart CNN estimates cardboard, glass, metal, paper, plastic or trash from a photo. Image classification is separate from neural routing. Browser tests demonstrated successful image processing but also confusion between glass and plastic. No new CNN holdout accuracy is claimed for Lab 4.

## Intended use

Educational household waste identification, project information and general disposal guidance supported by approved local documents. Not intended for definitive municipal decisions, hazardous waste identification, live collection tracking or production deployment without additional validation.

## Data and knowledge sources

The router uses project-specific labeled text examples. The retrieval corpus includes original SortSmart documentation and paraphrased City of Toronto waste guidance. Raw private data, personal images and credentials should not be committed.

## Risks and limitations

Small datasets may not represent unfamiliar phrasing. Confidence scores do not guarantee correctness. Mixed materials, lighting and contamination may affect image predictions. Retrieval document hits do not guarantee grounded answers. Integrated routing achieved 83.33% (10/12), with errors on prediction guarantees and live truck data. Human review of answer correctness, citation validity and injection safety is pending.

## Responsible use

Use official local disposal guidance for final decisions. Do not upload sensitive images or rely on the system for hazardous items. The safe fallback is designed to avoid LLM calls and privileged tools. Test actual refusals before claiming security effectiveness.

