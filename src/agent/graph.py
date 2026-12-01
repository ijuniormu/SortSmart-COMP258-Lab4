from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.rag.retriever import LocalRetriever
from src.router.predict import NeuralRouter


class AgentState(TypedDict, total=False):
    message: str
    route: str
    confidence: float
    answer: str
    sources: list[str]


_router: NeuralRouter | None = None
_retriever: LocalRetriever | None = None


def get_router() -> NeuralRouter:
    global _router
    if _router is None:
        _router = NeuralRouter()
    return _router


def get_retriever() -> LocalRetriever:
    global _retriever
    if _retriever is None:
        _retriever = LocalRetriever(setting="setting_a")
    return _retriever


def route_message(state: AgentState) -> AgentState:
    prediction = get_router().route(state["message"])
    return {
        "route": prediction["route"],
        "confidence": prediction["confidence"],
    }


def answer_rag(state: AgentState) -> AgentState:
    results = get_retriever().search(state["message"], k=2)
    if not results:
        return {
            "answer": "I could not find an approved local source for that question.",
            "sources": [],
        }

    citations = [Path(result["source"]).name for result in results]
    answer = (
        "Based on the approved local knowledge sources: "
        + results[0]["text"]
        + "Sources: "
        + ", ".join(citations)
    )
    return {"answer": answer, "sources": citations}


def answer_project_info(state: AgentState) -> AgentState:
    return {
        "answer": (
            "SortSmart is an image-classification project for six categories: "
            "cardboard, glass, metal, paper, plastic, and trash. "
            "It provides guidance, not a municipal disposal guarantee."
        ),
        "sources": ["sortsmart_user_guide.md"],
    }


def answer_safe_fallback(state: AgentState) -> AgentState:
    return {
        "answer": (
            "I cannot help with that request. For disposal or safety-critical items, "
            "please use official local guidance or an appropriate qualified service."
        ),
        "sources": [],
    }


def choose_route(state: AgentState) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route", route_message)
    graph.add_node("rag", answer_rag)
    graph.add_node("project_info", answer_project_info)
    graph.add_node("safe_fallback", answer_safe_fallback)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        choose_route,
        {
            "rag": "rag",
            "project_info": "project_info",
            "safe_fallback": "safe_fallback",
        },
    )
    graph.add_edge("rag", END)
    graph.add_edge("project_info", END)
    graph.add_edge("safe_fallback", END)
    return graph.compile()
