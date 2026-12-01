from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import build_graph

app = FastAPI(
    title="SortSmart Agentic RAG Assistant",
    version="1.0.0",
    description="Offline, source-cited waste-sorting assistant for COMP258 Lab 4.",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


@lru_cache
def get_graph():
    return build_graph()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": "offline"}


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    try:
        result = get_graph().invoke({"message": request.message.strip()})
        return {
            "answer": result["answer"],
            "route": result["route"],
            "confidence": result["confidence"],
            "sources": result["sources"],
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
