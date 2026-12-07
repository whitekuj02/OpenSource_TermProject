"""Analyze hybrid retrieval failures and v4 guardrails on the golden set."""
import argparse
import json
from pathlib import Path
import _bootstrap  # noqa: F401
from ragkit.agent import PortfolioAgent
from ragkit.config import EVAL_PATH, INDEX_DIR
from ragkit.eval import is_hit, load_questions
from ragkit.guardrails import should_abstain
from ragkit.hybrid import BM25Index, HybridRetriever
from ragkit.llm import LLMConfig
from ragkit.retrieve import VectorIndex

ROOT = Path(__file__).resolve().parents[1]


def analyze(vector, questions):
    hybrid = HybridRetriever(vector, BM25Index(vector.chunks))
    agent = PortfolioAgent(vector, hybrid, LLMConfig(provider="mock"))
    failures, guardrails, multi_hop = [], [], []
    for q in questions:
        candidate = None if q['candidate'] in ('both', 'all', '') else q['candidate']
        hits = hybrid.search(q['question'], top_k=5, candidate=candidate)
        vector_hits = vector.search(q['question'], top_k=1, candidate=candidate)
        score = vector_hits[0]['score'] if vector_hits else 0.0
        abstained, reason = should_abstain(q['question'], hits, score)
        guardrails.append({'id': q['id'], 'type': q['type'], 'abstained': abstained, 'reason': reason, 'vector_top1_score': score})
        if q['type'] != 'unanswerable' and not any(is_hit(q, h) for h in hits):
            failures.append({**{k: q[k] for k in ('id', 'type', 'candidate', 'question')}, 'top1_document': hits[0]['source_doc'] if hits else None})
        if q['type'] == 'multi_hop':
            routed = agent.run(q['question'], candidate=candidate, search_only=True)
            contexts = routed['contexts']
            multi_hop.append({'id': q['id'], 'question': q['question'],
                              'tool_trace': routed['tool_trace'],
                              'evidence_retrieved': any(is_hit(q, h) for h in contexts),
                              'retrieved_candidates': sorted({h['candidate'] for h in contexts}),
                              'context_count': len(contexts), 'abstained': routed['abstained']})
    positive = [r for r in guardrails if r['type'] == 'unanswerable']
    negative = [r for r in guardrails if r['type'] != 'unanswerable']
    rate = lambda rows: sum(r['abstained'] for r in rows) / len(rows) if rows else None
    return {'retrieval': {'mode': 'v2_hybrid_rrf', 'candidate_filter': True, 'criterion': 'evidence_or_keywords', 'failures': failures},
            'guardrails': {'true_positive_rate': rate(positive), 'false_positive_rate': rate(negative),
                           'unanswerable_count': len(positive), 'answerable_count': len(negative), 'questions': guardrails},
            'multi_hop': {'criterion': 'evidence_or_keywords', 'questions': multi_hop}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-dir', type=Path, default=INDEX_DIR)
    parser.add_argument('--questions', type=Path, default=EVAL_PATH)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/error_analysis.json')
    args = parser.parse_args()
    result = analyze(VectorIndex.load(args.index_dir), load_questions(args.questions))
    print('Answerable hit@5 failures (id | type | candidate | question | top1 document):')
    for row in result['retrieval']['failures']:
        print(f"{row['id']} | {row['type']} | {row['candidate']} | {row['question']} | {row['top1_document']}")
    g = result['guardrails']
    print(f"Guardrails: TP={g['true_positive_rate']:.1%} (n={g['unanswerable_count']}), "
          f"FP={g['false_positive_rate']:.1%} (n={g['answerable_count']})")
    for row in result['multi_hop']['questions']:
        print(f"{row['id']}: tool_trace={row['tool_trace']}, evidence={row['evidence_retrieved']}, "
              f"candidates={row['retrieved_candidates']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Saved: {args.output}")


if __name__ == '__main__':
    main()
