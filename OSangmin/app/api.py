"""FastAPI endpoints; core functions are also callable without FastAPI."""
import sys
from pathlib import Path
from dataclasses import dataclass
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.indexing import load_or_build_index
from ragkit.llm import LLMConfig
from ragkit.pipeline import RAGPipeline

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(load_or_build_index())
    return _pipeline


def health():
    pipeline = get_pipeline()
    config = pipeline.config
    return {"index_loaded": True, "chunk_count": len(pipeline.index.chunks), "provider": "openai_compat" if config.base_url and config.provider != "mock" else config.provider, "model": config.model, "has_api_key": bool(config.api_key)}


def candidates():
    return ["lee_doyoon", "han_seojin", "all"]


def search(body):
    return get_pipeline().run(body.question, body.candidate, body.top_k, True)["contexts"]


def ask(body):
    return get_pipeline().run(body.question, body.candidate, body.top_k, body.search_only)


try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
    from typing import Literal
except ImportError:
    app = None
    @dataclass
    class SearchRequest:
        question: str
        candidate: str = "all"
        top_k: int = 5
    @dataclass
    class AskRequest(SearchRequest):
        search_only: bool = False
else:
    class SearchRequest(BaseModel):
        question: str = Field(min_length=1)
        candidate: Literal["lee_doyoon", "han_seojin", "all"] = "all"
        top_k: int = Field(default=5, ge=1, le=100)
    class AskRequest(SearchRequest):
        search_only: bool = False

    app = FastAPI(title="Portfolio RAG API")
    @app.on_event("startup")
    def startup():
        get_pipeline()
    search.__annotations__["body"] = SearchRequest
    ask.__annotations__["body"] = AskRequest
    app.get("/health")(health)
    app.get("/candidates")(candidates)
    app.post("/search")(search)
    app.post("/ask")(ask)
    # Annotate request bodies before FastAPI inspects the endpoints.


