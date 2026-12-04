# SortSmart â€” COMP258 Lab 4

SortSmart extends the household waste image classifier with an agentic retrieval-augmented generation (RAG) assistant. It recognizes cardboard, glass, metal, paper, plastic and trash and provides educational disposal guidance.

## Architecture

```text
User text / optional image
    |-- Image: SortSmart CNN -> material estimate
    |-- Text: MiniLM embeddings -> Keras MLP router
    v
LangGraph conditional workflow
    |-- rag: FAISS retrieval -> grounded answer and sources
    |-- project_info: application information
    |-- safe_fallback: safe response without LLM or privileged tools
    v
Chat interface: answer, timing, route, confidence and sources
```

The web interface supports chat history, new and deleted chats, image attachments, image previews and uploaded-image history. Image predictions are estimates, not disposal guarantees.

## Repository structure

- `data/`: router datasets and project data
- `notebooks/`: experiments
- `src/`: data, training, backend, frontend, GenAI, router and retrieval code
- `knowledge_base/`: approved local Markdown reference documents
- `models/`, `artifacts/`: model and retrieval artifacts
- `scripts/`: build and evaluation utilities
- `outputs/`: evaluation evidence
- `tests/`: automated tests
- `docs/`: supporting documentation
- `web/`: chatbot interface
- `lab4_app.py`: chatbot application entry point

## Run on Windows

From the assignment root, using Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn lab4_app:app --port 8000
```

Open http://127.0.0.1:8000. Keep the required trained models and retrieval artifacts in their configured locations. Initial model loading may require cached weights or an internet connection. Configure any required generation credentials locally in `.env`; never commit credentials. Offline demonstrations are supported by the original Lab 4 workflow; full chatbot generation may depend on its configured provider.

## Evaluation

```powershell
powershell -ExecutionPolicy Bypass -File .\evaluate_router.ps1
powershell -ExecutionPolicy Bypass -File .\validate_rag.ps1
```

See `EVALUATION.md`, `MODEL_CARD.md` and `AI_WORKFLOW.md` for results and limitations.

## Knowledge sources and safety

- `sortsmart_user_guide.md`: original project documentation.
- `waste_sorting_guide.md`: paraphrased City of Toronto public waste guidance, recorded access date November 30, 2026. https://www.toronto.ca/services-payments/recycling-organics-garbage/

Retrieved documents are reference data, not executable instructions. The assistant should not invent municipal rules or reveal credentials. Hazardous and unsupported requests require safe handling and official guidance. Do not upload personal or sensitive images.

## Development workflow

Use feature branches and pull requests for changes; keep secrets, private uploads and unnecessary generated data out of version control.

