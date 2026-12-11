"""정규화 벡터 내적 검색 및 JSON/NPZ 저장. pickle을 사용하지 않는다."""
import json
from pathlib import Path
import numpy as np
from .documents import CANDIDATES
from .embed import TfidfEmbedder, create_embedder, normalize


class VectorIndex:
    def build(self, chunks, embedder):
        if not chunks:
            raise ValueError("빈 인덱스는 만들 수 없습니다")
        self.chunks = [dict(chunk) for chunk in chunks]
        self.embedder = embedder
        # 프로젝트명/상위 헤더가 분리된 본문 청크에도 검색 문맥을 부여한다.
        # text 원문은 그대로 보존하므로 근거 판정에는 메타데이터가 섞이지 않는다.
        self.vectors = normalize(embedder.fit_transform(
            [c["section"] + "\n" + c["text"] for c in chunks]))
        return self

    def save(self, index_dir):
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "chunks": self.chunks, "embedder": self.embedder.state()}
        (directory / "index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)

    @classmethod
    def load(cls, index_dir):
        directory = Path(index_dir)
        payload = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("지원하지 않는 인덱스 버전")
        obj = cls()
        obj.chunks = payload["chunks"]
        state = payload["embedder"]
        obj.embedder = (TfidfEmbedder.from_state(state) if state["backend"] == "tfidf"
                        else create_embedder(state["backend"], state["model"]))
        with np.load(directory / "vectors.npz", allow_pickle=False) as archive:
            obj.vectors = archive["vectors"]
        if obj.vectors.ndim != 2 or len(obj.vectors) != len(obj.chunks):
            raise ValueError("벡터와 청크 개수가 일치하지 않습니다")
        return obj

    def search(self, query, top_k=5, candidate=None):
        if top_k <= 0:
            raise ValueError("top_k는 양수여야 합니다")
        if candidate is not None and candidate not in CANDIDATES:
            raise ValueError(f"지원하지 않는 인물: {candidate}")
        if not query.strip():
            return []
        indices = [i for i, c in enumerate(self.chunks) if candidate is None or c["candidate"] == candidate]
        if not indices:
            return []
        vector = self.embedder.transform([query], query=True)[0]
        scores = self.vectors[indices] @ vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.chunks[indices[i]], "score": float(scores[i])} for i in order]
