import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from ragkit.chunking import chunk_documents
from ragkit.documents import load_documents
from ragkit.embed import TfidfEmbedder
from ragkit.retrieve import VectorIndex
from ragkit.llm import LLMConfig
from ragkit.pipeline import RAGPipeline


def make_pipeline():
    index = VectorIndex().build(chunk_documents(load_documents()), TfidfEmbedder())
    return RAGPipeline(index, LLMConfig(provider="mock"))


def test_mock_pipeline_and_candidate_filter():
    result = make_pipeline().run("한서진 RAG 챗봇 평가", "han_seojin", 3)
    assert result["answer"] and result["citations"]
    assert len(result["citations"]) <= 3
    assert all(c["candidate"] == "han_seojin" for c in result["citations"])
    assert result["provider"] == "mock" and result["latency_ms"] >= 0


def test_search_only_does_not_generate():
    with patch("ragkit.pipeline.generate_answer", side_effect=AssertionError("called")):
        result = make_pipeline().run("이도윤 프로젝트", "lee_doyoon", 2, True)
    assert result["search_only"] and result["answer"] and result["citations"]
    assert all(c["candidate"] == "lee_doyoon" for c in result["citations"])


def test_config_from_env():
    with patch.dict(os.environ, {"LLM_PROVIDER": "openai_compat", "LLM_MODEL": "local", "LLM_BASE_URL": "http://localhost:8001/v1", "GEMINI_API_KEY": "secret", "LLM_ALLOW_FALLBACK": "false"}):
        config = LLMConfig.from_env()
    assert (config.provider, config.model, config.base_url, config.api_key, config.allow_fallback) == ("openai_compat", "local", "http://localhost:8001/v1", "secret", False)


def test_api_routes_direct():
    from app import api
    with patch.object(api, "_pipeline", make_pipeline()):
        assert api.health()["index_loaded"] and api.health()["chunk_count"] > 0
        assert "secret" not in str(api.health())
        assert "all" in api.candidates()
        assert api.search(api.SearchRequest(question="한서진 RAG", candidate="han_seojin", top_k=2))
        result = api.ask(api.AskRequest(question="이도윤 프로젝트", candidate="lee_doyoon", top_k=2, search_only=True))
        assert result["search_only"] and result["citations"]
