"""골든셋 기반 검색 평가. MRR은 상위 5개 결과로 제한한다."""
import csv
from collections import defaultdict
from .config import EVAL_PATH


def load_questions(path=EVAL_PATH):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _normalized(text):
    return " ".join(text.split()).casefold()


def is_hit(question, chunk, mode="evidence_or_keywords"):
    if mode not in {"evidence_exact", "evidence_or_keywords"}:
        raise ValueError(f"알 수 없는 평가 기준: {mode}")
    text = _normalized(chunk["text"])
    evidence = _normalized(question["evidence"])
    exact = bool(evidence and evidence in text)
    keywords = [_normalized(k) for k in question["keywords"].split(";") if k.strip()]
    keyword_hit = (chunk["source_doc"] == question["source_doc"] and keywords
                   and sum(k in text for k in keywords) > len(keywords) / 2)
    return bool(exact or (mode == "evidence_or_keywords" and keyword_hit))


def _summary(rows):
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswered = [r for r in rows if r["type"] == "unanswerable"]
    result = {"count": len(rows), "answerable_count": len(answerable),
              "unanswerable_count": len(unanswered),
              "avg_top1_score": (sum(r["top1_score"] for r in unanswered) / len(unanswered)
                                 if unanswered else None)}
    for mode in ("evidence_exact", "evidence_or_keywords"):
        ranks = [r[mode + "_rank"] for r in answerable]
        result[mode] = {**{f"hit@{k}": sum(rank is not None and rank <= k for rank in ranks) / len(ranks) if ranks else None for k in (1, 3, 5)},
                        "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else None}
    return result


def evaluate(index, questions, use_candidate_filter=False):
    rows = []
    for question in questions:
        candidate = question["candidate"] if use_candidate_filter and question["candidate"] != "both" else None
        chunks = index.search(question["question"], top_k=5, candidate=candidate)
        row = {"id": question["id"], "type": question["type"],
               "top1_score": chunks[0]["score"] if chunks else 0.0}
        for mode in ("evidence_exact", "evidence_or_keywords"):
            row[mode + "_rank"] = next((i for i, c in enumerate(chunks, 1) if is_hit(question, c, mode)), None) if question["type"] != "unanswerable" else None
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row["type"]].append(row)
    return {"use_candidate_filter": use_candidate_filter, "overall": _summary(rows),
            "by_type": {key: _summary(value) for key, value in sorted(groups.items())}, "questions": rows}
