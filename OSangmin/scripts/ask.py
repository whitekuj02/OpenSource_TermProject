import argparse
import sys
from pathlib import Path
from dataclasses import replace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.indexing import load_or_build_index
from ragkit.llm import LLMConfig
from ragkit.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="포트폴리오 질의응답")
    parser.add_argument("question")
    parser.add_argument("--candidate", choices=("all", "lee_doyoon", "han_seojin"), default="all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--provider", choices=("mock", "gemini", "openai_compat"))
    args = parser.parse_args()
    config = LLMConfig.from_env()
    if args.provider:
        config = replace(config, provider=args.provider, base_url="" if args.provider != "openai_compat" else config.base_url)
    result = RAGPipeline(load_or_build_index(), config).run(args.question, args.candidate, args.top_k, args.search_only)
    print(result["answer"])
    for c in result["citations"]:
        print(f"\n{c['source_doc']} | {c['section']} | {c['score']:.4f}\n{c['snippet']}")
    print(f"\n{result['latency_ms']} ms")

if __name__ == "__main__":
    main()
