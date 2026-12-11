"""Load an index or build the default offline index."""
from .config import DOCS_DIR, INDEX_DIR, Settings
from .documents import load_documents
from .chunking import chunk_documents
from .embed import TfidfEmbedder
from .retrieve import VectorIndex


def load_or_build_index(index_dir=INDEX_DIR, docs_dir=DOCS_DIR):
    if (index_dir / "index.json").exists() and (index_dir / "vectors.npz").exists():
        return VectorIndex.load(index_dir)
    settings = Settings.from_env()
    chunks = chunk_documents(load_documents(docs_dir), settings.chunk_size, settings.chunk_overlap)
    index = VectorIndex().build(chunks, TfidfEmbedder())
    index.save(index_dir)
    return index
