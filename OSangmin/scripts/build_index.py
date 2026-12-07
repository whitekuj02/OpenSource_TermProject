import argparse
import sys
import _bootstrap  # noqa: F401
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragkit.config import DOCS_DIR, INDEX_DIR, Settings
from ragkit.documents import load_documents
from ragkit.chunking import chunk_documents
from ragkit.embed import create_embedder
from ragkit.retrieve import VectorIndex


def main():
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="문서 검색 인덱스 생성")
    parser.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--backend", choices=("tfidf", "st"), default=settings.embedding_backend)
    parser.add_argument("--model", default=settings.embedding_model)
    args = parser.parse_args()
    documents = load_documents(args.docs_dir)
    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
    VectorIndex().build(chunks, create_embedder(args.backend, args.model)).save(args.index_dir)
    print(f"문서 {len(documents)}개, 청크 {len(chunks)}개 인덱싱: {args.index_dir}")


if __name__ == "__main__":
    main()
