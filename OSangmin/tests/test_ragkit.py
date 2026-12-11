from collections import Counter
from pathlib import Path
import re
import pytest
from ragkit.chunking import chunk_documents
from ragkit.config import DOCS_DIR
from ragkit.documents import load_documents
from ragkit.embed import TfidfEmbedder
from ragkit.eval import evaluate, is_hit, load_questions
from ragkit.retrieve import VectorIndex


def test_header_only_sections_are_skipped():
    content = '# 제목\n\n## 빈 섹션\n### 내용\n실제 본문\n## 마지막 빈 섹션\n'
    doc = {'doc_id': 'sample', 'title': '제목', 'candidate': 'sample',
           'candidate_name': '예시', 'doc_type': 'resume', 'rel_path': 'sample.md',
           'content': content}
    chunks = chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0]['section'] == '제목 > 빈 섹션 > 내용'
    assert chunks[0]['text'] == '### 내용\n실제 본문'
    assert chunks[0]['text'] in content
    doc['content'] = '# 제목\n## 빈 섹션\n\n### 끝\n'
    assert chunk_documents([doc]) == []


def test_documents_and_chunk_metadata():
    docs = load_documents()
    assert len(docs) == 14
    assert Counter(d['candidate'] for d in docs) == {'lee_doyoon': 7, 'han_seojin': 7}
    assert all(Path(d['rel_path']).name != 'SOURCE.md' for d in docs)
    chunks = chunk_documents(docs)
    assert len({c['chunk_id'] for c in chunks}) == len(chunks)
    by_id = {d['doc_id']: d for d in docs}
    for c in chunks:
        doc = by_id[c['doc_id']]
        assert c['candidate'] == doc['candidate']
        assert c['candidate_name'] == doc['candidate_name']
        assert c['source_doc'] == doc['rel_path']
        assert c['doc_type'] == doc['doc_type']
        assert c['text'] in doc['content'] and c['section']
        assert any(line.strip() and not re.match(r'^#{1,3}\s+', line)
                   for line in c['text'].splitlines())


def test_index_roundtrip_and_filter(tmp_path):
    chunks = chunk_documents(load_documents())
    index = VectorIndex().build(chunks, TfidfEmbedder())
    index.save(tmp_path)
    restored = VectorIndex.load(tmp_path)
    query = '한서진 RAG 챗봇 평가 지표'
    before = index.search(query, 5)
    after = restored.search(query, 5)
    assert [r['chunk_id'] for r in before] == [r['chunk_id'] for r in after]
    assert [r['score'] for r in before] == pytest.approx([r['score'] for r in after])
    assert all(r['candidate'] == 'han_seojin' for r in restored.search(query, 5, 'han_seojin'))
    assert all(r['candidate'] == 'lee_doyoon' for r in restored.search(query, 5, 'lee_doyoon'))


def test_questions():
    questions = load_questions()
    assert len(questions) == 30 and len({q['id'] for q in questions}) == 30
    assert set(questions[0]) == {'id','candidate','question','answer','keywords','source_doc','evidence','type'}
    assert Counter(q['type'] for q in questions)['multi_hop'] == 5
    assert Counter(q['type'] for q in questions)['unanswerable'] == 5
    assert Counter(q['candidate'] for q in questions if q['type'] in {'fact','numeric','project'}) == {'lee_doyoon': 10, 'han_seojin': 10}
    for q in questions:
        assert q['question'] and q['answer']
        if q['type'] != 'unanswerable':
            source = DOCS_DIR / q['source_doc']
            assert source.is_file() and 15 <= len(q['evidence']) <= 50
            assert q['evidence'] in source.read_text(encoding='utf-8')


def test_scoring_and_aggregation():
    q = {'id':'1', 'type':'fact', 'candidate':'both', 'question':'질문', 'evidence':'정확한 근거 문장', 'source_doc':'a', 'keywords':'하나;둘;셋'}
    assert is_hit(q, {'text':'정확한  근거\n문장', 'source_doc':'b'}, 'evidence_exact')
    assert is_hit(q, {'text':'하나 둘', 'source_doc':'a'})
    assert not is_hit(q, {'text':'하나 둘', 'source_doc':'b'})
    assert not is_hit(q, {'text':'하나', 'source_doc':'a'})
    class FakeIndex:
        def search(self, query, top_k, candidate):
            assert candidate is None
            return [{'text':'하나 둘', 'source_doc':'a', 'score':0.5}]
    summary = evaluate(FakeIndex(), [q], True)['overall']
    assert summary['evidence_or_keywords']['hit@1'] == 1
    assert summary['evidence_exact']['hit@1'] == 0
