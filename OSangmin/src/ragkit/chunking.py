"""헤더별 청킹. 길이/중첩 단위는 Python 문자열 문자 수."""
import re


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("0 <= chunk_overlap < chunk_size 이어야 합니다")
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 조각 끝 절반에서 문단, 줄 경계 순으로 찾고 없으면 문자 경계 사용.
            for delimiter in ("\n\n", "\n"):
                boundary = text.rfind(delimiter, start + size // 2, end)
                if boundary >= 0:
                    end = boundary + len(delimiter)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        # 중첩 시작도 가능한 경우 줄 시작에 맞춘다. 중첩은 최대 overlap.
        boundary = text.find("\n", next_start, end)
        start = boundary + 1 if boundary >= 0 else next_start
    return pieces


def chunk_documents(documents: list[dict], chunk_size: int = 450,
                    chunk_overlap: int = 80) -> list[dict]:
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("0 <= chunk_overlap < chunk_size 이어야 합니다")
    chunks = []
    def has_body(lines: list[str]) -> bool:
        return any(line.strip() and not re.match(r"^#{1,3}\s+", line) for line in lines)

    for doc in documents:
        sections, headings, lines = [], [], []
        for line in doc["content"].splitlines(keepends=True):
            match = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
            if match:
                if has_body(lines):
                    sections.append((" > ".join(headings) or doc["title"], "".join(lines)))
                depth, heading = len(match[1]), match[2]
                headings = headings[:depth - 1] + [heading]
                lines = [line]
            else:
                lines.append(line)
        if has_body(lines):
            sections.append((" > ".join(headings) or doc["title"], "".join(lines)))
        number = 0
        for section, text in sections:
            for piece in split_text(text, chunk_size, chunk_overlap):
                chunks.append(dict(chunk_id=f"{doc['doc_id']}::{number:04d}",
                                   doc_id=doc["doc_id"], candidate=doc["candidate"],
                                   candidate_name=doc["candidate_name"], doc_type=doc["doc_type"],
                                   source_doc=doc["rel_path"], section=section, text=piece))
                number += 1
    return chunks
