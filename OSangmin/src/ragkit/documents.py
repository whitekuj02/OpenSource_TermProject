"""Markdown 원문과 문서 메타데이터 로딩."""
import re
from pathlib import Path
from .config import DOCS_DIR

CANDIDATES = {"lee_doyoon": "이도윤", "han_seojin": "한서진"}


def load_documents(docs_dir: Path | str = DOCS_DIR) -> list[dict]:
    root = Path(docs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"문서 디렉터리가 없습니다: {root}")
    documents = []
    for path in sorted(root.rglob("*.md")):
        if path.name.lower() == "source.md":
            continue
        rel = path.relative_to(root)
        candidate = rel.parts[0]
        if candidate not in CANDIDATES:
            raise ValueError(f"알 수 없는 인물 폴더: {rel}")
        doc_type = "project" if "projects" in rel.parts else path.stem
        if doc_type not in {"resume", "cover_letter", "skills_timeline", "project"}:
            raise ValueError(f"알 수 없는 문서 유형: {rel}")
        content = path.read_text(encoding="utf-8-sig")
        title = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        documents.append(dict(doc_id=rel.with_suffix("").as_posix(),
                              candidate=candidate, candidate_name=CANDIDATES[candidate],
                              doc_type=doc_type, rel_path=rel.as_posix(),
                              title=title.group(1).strip() if title else path.stem,
                              content=content))
    return documents
