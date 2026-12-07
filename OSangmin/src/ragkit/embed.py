"""numpy TF-IDF와 선택적 sentence-transformers 임베딩."""
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
import json
import numpy as np


def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class Embedder(ABC):
    @abstractmethod
    def fit_transform(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def transform(self, texts: list[str], *, query: bool = False) -> np.ndarray: ...

    @abstractmethod
    def state(self) -> dict: ...


class TfidfEmbedder(Embedder):
    def __init__(self):
        self.vocabulary = {}
        self.idf = np.empty(0, dtype=np.float32)

    @staticmethod
    def features(text):
        words = re.findall(r"[\w]+", text.lower())
        features = ["w:" + word for word in words]
        for word in words:
            features.extend("c:" + word[i:i+n] for n in (2, 3, 4)
                            for i in range(len(word) - n + 1))
        return Counter(features)

    def fit_transform(self, texts):
        if not texts:
            raise ValueError("임베딩할 문서가 없습니다")
        frequency = Counter()
        for text in texts:
            frequency.update(self.features(text).keys())
        if not frequency:
            raise ValueError("TF-IDF 특징이 없습니다")
        self.vocabulary = {term: i for i, term in enumerate(sorted(frequency))}
        self.idf = np.array([math.log((1 + len(texts)) / (1 + frequency[t])) + 1
                             for t in self.vocabulary], dtype=np.float32)
        return self.transform(texts)

    def transform(self, texts, *, query=False):
        if not self.vocabulary:
            raise ValueError("fit_transform 또는 상태 복원이 필요합니다")
        vectors = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float32)
        for row, text in enumerate(texts):
            for term, count in self.features(text).items():
                col = self.vocabulary.get(term)
                if col is not None:
                    vectors[row, col] = (1 + math.log(count)) * self.idf[col]
        return normalize(vectors)

    def state(self):
        return {"backend": "tfidf", "vocabulary": self.vocabulary, "idf": self.idf.tolist()}

    @classmethod
    def from_state(cls, state):
        obj = cls()
        obj.vocabulary = state["vocabulary"]
        obj.idf = np.asarray(state["idf"], dtype=np.float32)
        return obj

    def save(self, path: Path | str):
        Path(path).write_text(json.dumps(self.state(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str):
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model="nlpai-lab/KURE-v1"):
        self.model_name = model
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("ST 백엔드는 pip install -r requirements-full.txt 필요") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit_transform(self, texts):
        return self.transform(texts)

    def transform(self, texts, *, query=False):
        if "multilingual-e5" in self.model_name.lower():
            prefix = "query: " if query else "passage: "
            texts = [prefix + text for text in texts]
        return normalize(np.asarray(self._get_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))

    def state(self):
        return {"backend": "sentence_transformers", "model": self.model_name}


def create_embedder(backend="tfidf", model="nlpai-lab/KURE-v1") -> Embedder:
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend in {"st", "sentence_transformers"}:
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"지원하지 않는 임베딩 백엔드: {backend}")
