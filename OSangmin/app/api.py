"""FastAPI endpoints; core functions are also callable without FastAPI."""
import sys
from pathlib import Path
from dataclasses import dataclass
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.indexing import load_or_build_index
from ragkit.llm import LLMConfig
from ragkit.pipeline import RAGPipeline
from ragkit.agent import PortfolioAgent
from ragkit.hybrid import BM25Index, HybridRetriever
from ragkit.rerank import LexicalOverlapReranker, RerankingRetriever

_pipeline = None
_mode_pipelines = {}


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(load_or_build_index())
    return _pipeline


def get_mode_pipeline(mode):
    base = get_pipeline()
    if mode == "vector":
        return base
    if mode not in ("bm25", "hybrid", "hybrid_rerank"):
        raise ValueError(f"Unknown retriever mode: {mode}")
    cached = _mode_pipelines.get(mode)
    if cached is None or cached[0] is not base:
        bm25 = BM25Index(base.index.chunks)
        retriever = bm25
        if mode in ("hybrid", "hybrid_rerank"):
            retriever = HybridRetriever(base.index, bm25)
        if mode == "hybrid_rerank":
            retriever = RerankingRetriever(retriever, LexicalOverlapReranker())
        cached = (base, RAGPipeline(retriever, base.config))
        _mode_pipelines[mode] = cached
    return cached[1]

def health():
    pipeline = get_pipeline()
    config = pipeline.config
    return {"index_loaded": True, "chunk_count": len(pipeline.index.chunks), "provider": "openai_compat" if config.base_url and config.provider != "mock" else config.provider, "model": config.model, "has_api_key": bool(config.api_key)}


def candidates():
    return ["lee_doyoon", "han_seojin", "all"]


def search(body):
    return get_mode_pipeline(body.retriever_mode).run(body.question, body.candidate, body.top_k, True, vector_index=get_pipeline().index)["contexts"]


def ask(body):
    return get_mode_pipeline(body.retriever_mode).run(body.question, body.candidate, body.top_k, body.search_only, vector_index=get_pipeline().index)


def agent(body):
    base = get_pipeline()
    hybrid = get_mode_pipeline("hybrid").index
    return PortfolioAgent(base.index, hybrid, base.config).run(body.question, body.candidate, body.search_only)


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
        retriever_mode: str = 'hybrid'
    @dataclass
    class AgentRequest:
        question: str
        candidate: str = "all"
        search_only: bool = False
    @dataclass
    class AskRequest(SearchRequest):
        search_only: bool = False
else:
    class SearchRequest(BaseModel):
        question: str = Field(min_length=1)
        candidate: Literal["lee_doyoon", "han_seojin", "all"] = "all"
        top_k: int = Field(default=5, ge=1, le=100)
        retriever_mode: Literal['vector', 'bm25', 'hybrid', 'hybrid_rerank'] = 'hybrid'
    class AskRequest(SearchRequest):
        search_only: bool = False
    class AgentRequest(BaseModel):
        question: str
        candidate: Literal["lee_doyoon", "han_seojin", "all"] = "all"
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
    agent.__annotations__["body"] = AgentRequest
    app.post("/agent")(agent)
    # Annotate request bodies before FastAPI inspects the endpoints.


