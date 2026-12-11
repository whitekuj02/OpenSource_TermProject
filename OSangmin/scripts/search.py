import argparse
import sys
import _bootstrap  # noqa: F401
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.config import INDEX_DIR
from ragkit.retrieve import VectorIndex


def main():
    parser = argparse.ArgumentParser(description="포트폴리오 검색")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate", choices=("lee_doyoon", "han_seojin"))
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()
    for rank, hit in enumerate(VectorIndex.load(args.index_dir).search(args.question, args.top_k, args.candidate), 1):
        print(f"{rank}. 점수 {hit['score']:.4f} | {hit['candidate_name']} ({hit['candidate']}) | {hit['source_doc']} | {hit['section']}")
        print("   " + " ".join(hit["text"].split())[:300])


if __name__ == "__main__":
    main()
