"""외부 의존성이 없는 경로와 환경 설정."""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
INDEX_DIR = PROJECT_ROOT / "data" / "index"
EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "questions.csv"


def load_env(path: Path | str = PROJECT_ROOT / ".env") -> None:
    """단순 KEY=value, export, 따옴표, 인라인 주석 지원. 기존 환경 우선.

    변수 치환/명령 실행/여러 줄 값은 지원하지 않는다.
    """
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.isidentifier():
            continue
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        else:
            value = "" if value.startswith("#") else value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 450
    chunk_overlap: int = 80
    embedding_backend: str = "tfidf"
    embedding_model: str = "nlpai-lab/KURE-v1"

    @classmethod
    def from_env(cls):
        load_env()
        return cls(int(os.getenv("CHUNK_SIZE", "450")),
                   int(os.getenv("CHUNK_OVERLAP", "80")),
                   os.getenv("EMBEDDING_BACKEND", "tfidf"),
                   os.getenv("EMBEDDING_MODEL", "nlpai-lab/KURE-v1"))
