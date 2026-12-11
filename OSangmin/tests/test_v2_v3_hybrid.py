import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ragkit.hybrid import BM25Index, HybridRetriever, rrf_fuse, tokenize_ko
from ragkit.rerank import LexicalOverlapReranker, RerankingRetriever


def chunks():
    return [dict(chunk_id='a', candidate='lee_doyoon', section='검색 시스템', text='한국어 검색 엔진 개발'),
            dict(chunk_id='b', candidate='han_seojin', section='분석', text='데이터 분석 프로젝트')]


def test_bm25_and_candidate():
    index = BM25Index(chunks())
    assert index.search('검색')[0]['chunk_id'] == 'a'
    assert all(h['candidate'] == 'han_seojin' for h in index.search('검색', candidate='han_seojin'))
    assert index.search('') == []
    with pytest.raises(ValueError):
        index.search('검색', candidate='invalid')
    assert tokenize_ko('검색에서')


def test_rrf_scores_and_deduplication():
    a, b = chunks()
    result = rrf_fuse([[a, b, a], [b, a]], k=60)
    assert result[0]['chunk_id'] == 'a'
    assert result[0]['score'] == pytest.approx(1/61 + 1/62)
    assert result[1]['score'] == pytest.approx(1/62 + 1/61)


def test_hybrid_candidate_and_fetch():
    class Fake:
        def search(self, query, top_k=5, candidate=None):
            return [{**c, 'score': 1.0} for c in chunks() if candidate is None or c['candidate'] == candidate][:top_k]
    hybrid = HybridRetriever(Fake(), BM25Index(chunks()), fetch_k=1)
    hits = hybrid.search('검색', top_k=2, candidate='lee_doyoon')
    assert len(hits) == 1 and hits[0]['chunk_id'] == 'a'
    assert hits[0]['score'] == pytest.approx(2/61)


def test_reranking_and_filter_forwarding():
    class Fake:
        def search(self, query, top_k=5, candidate=None):
            assert candidate == 'lee_doyoon' and top_k == 15
            a = {**chunks()[0], 'score': 0.02}
            b = {**a, 'chunk_id': 'other', 'section': '기타', 'text': '관련 없는 내용', 'score': 0.03}
            return [b, a]
    hits = RerankingRetriever(Fake(), LexicalOverlapReranker()).search('검색 엔진', top_k=1, candidate='lee_doyoon')
    assert hits[0]['chunk_id'] == 'a'
