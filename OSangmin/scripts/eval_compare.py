import argparse
import json
from pathlib import Path
from time import perf_counter
import _bootstrap  # noqa: F401
from ragkit.config import EVAL_PATH, INDEX_DIR
from ragkit.eval import is_hit, load_questions
from ragkit.hybrid import BM25Index, HybridRetriever
from ragkit.rerank import LexicalOverlapReranker, RerankingRetriever
from ragkit.retrieve import VectorIndex

ROOT = Path(__file__).resolve().parents[1]


def evaluate(retriever, questions, filtered):
    rows = []
    for q in questions:
        candidate = q['candidate'] if filtered and q['candidate'] != 'both' else None
        start = perf_counter()
        hits = retriever.search(q['question'], top_k=5, candidate=candidate)
        elapsed = (perf_counter() - start) * 1000
        rank = next((i for i, hit in enumerate(hits, 1) if is_hit(q, hit)), None) if q['type'] != 'unanswerable' else None
        rows.append({'id': q['id'], 'type': q['type'], 'rank': rank,
                     'top1_score': hits[0]['score'] if hits else 0.0, 'latency_ms': elapsed})
    answerable = [r for r in rows if r['type'] != 'unanswerable']
    unanswered = [r for r in rows if r['type'] == 'unanswerable']
    ranks = [r['rank'] for r in answerable]
    return {'count': len(rows), 'answerable_count': len(ranks), 'unanswerable_count': len(unanswered),
            **{f'hit@{k}': sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else None for k in (1, 3, 5)},
            'mrr@5': sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else None,
            'unanswerable_top1_mean': sum(r['top1_score'] for r in unanswered) / len(unanswered) if unanswered else None,
            'mean_latency_ms': sum(r['latency_ms'] for r in rows) / len(rows) if rows else None, 'questions': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-dir', type=Path, default=INDEX_DIR)
    parser.add_argument('--questions', type=Path, default=EVAL_PATH)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/eval_compare.json')
    args = parser.parse_args()
    vector = VectorIndex.load(args.index_dir)
    bm25 = BM25Index(vector.chunks)
    hybrid = HybridRetriever(vector, bm25)
    modes = {'v0_vector': vector, 'v2_bm25': bm25, 'v2_hybrid_rrf': hybrid,
             'v3_hybrid_rerank': RerankingRetriever(hybrid, LexicalOverlapReranker())}
    questions = load_questions(args.questions)
    results = {'criterion': 'evidence_or_keywords', 'modes': {}}
    print('mode                 filter       hit@1   hit@3   hit@5   MRR@5   unans top1   latency ms')
    for name, retriever in modes.items():
        results['modes'][name] = {}
        for label, filtered in [('unfiltered', False), ('filtered', True)]:
            result = evaluate(retriever, questions, filtered)
            results['modes'][name][label] = result
            values = [result[k] for k in ('hit@1', 'hit@3', 'hit@5', 'mrr@5', 'unanswerable_top1_mean', 'mean_latency_ms')]
            print(f'{name:20} {label:10} ' + ' '.join(f'{v:10.4f}' if v is not None else f'{"-":>10}' for v in values))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {args.output}')


if __name__ == '__main__':
    main()
