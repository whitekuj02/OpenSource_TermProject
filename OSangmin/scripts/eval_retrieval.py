import argparse
import json
import sys
import _bootstrap  # noqa: F401
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.config import EVAL_PATH, INDEX_DIR
from ragkit.eval import evaluate, load_questions
from ragkit.retrieve import VectorIndex


def main():
    parser = argparse.ArgumentParser(description="검색 평가")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--questions", type=Path, default=EVAL_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eval_v0.json")
    args = parser.parse_args()
    index, questions = VectorIndex.load(args.index_dir), load_questions(args.questions)
    results = {name: evaluate(index, questions, use_filter) for name, use_filter in (("unfiltered", False), ("filtered", True))}
    for mode in ("evidence_or_keywords", "evidence_exact"):
        print(f"\n기준: {mode} (MRR@5)")
        print("필터       유형             수   hit@1  hit@3  hit@5    MRR")
        for name, result in results.items():
            for label, group in [("overall", result["overall"]), *result["by_type"].items()]:
                metrics = group[mode]
                values = " ".join(f"{metrics[key]:6.3f}" if metrics[key] is not None else "     -" for key in ("hit@1", "hit@3", "hit@5", "mrr"))
                print(f"{name:10} {label:13} {group['answerable_count']:3} {values}")
            group = result["overall"]
            score = group["avg_top1_score"]
            print(f"  unanswerable: {group['unanswerable_count']}개, 평균 최고 점수: {score:.4f}" if score is not None else "  unanswerable: 0개")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {args.output}")


if __name__ == "__main__":
    main()
