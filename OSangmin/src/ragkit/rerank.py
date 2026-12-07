import math
from .hybrid import tokenize_ko


class LexicalOverlapReranker:
    def rerank(self, query, hits, top_k=5):
        terms = set(tokenize_ko(query))
        max_score = max((h['score'] for h in hits), default=0)
        results = []
        for hit in hits:
            body = set(tokenize_ko(hit['text']))
            section = set(tokenize_ko(hit.get('section', '')))
            overlap = len(terms & body) / len(terms) if terms else 0
            header = len(terms & section) / len(terms) if terms else 0
            prior = hit['score'] / max_score if max_score > 0 else 0
            results.append({**hit, 'score': 0.50 * prior + 0.30 * overlap + 0.20 * header})
        return sorted(results, key=lambda h: -h['score'])[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name='dragonkue/bge-reranker-v2-m3-ko'):
        self.model_name = model_name
        self._model = None

    def rerank(self, query, hits, top_k=5):
        if not hits:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        scores = self._model.predict([(query, h.get('section', '') + '\n' + h['text']) for h in hits])
        return sorted(({**h, 'score': 1 / (1 + math.exp(-max(-700.0, min(700.0, float(s)))))} for h, s in zip(hits, scores)), key=lambda h: -h['score'])[:top_k]


class RerankingRetriever:
    def __init__(self, base_retriever, reranker, fetch_k=15):
        self.base_retriever, self.reranker, self.fetch_k = base_retriever, reranker, fetch_k

    def search(self, query, top_k=5, candidate=None):
        if top_k <= 0:
            raise ValueError('top_k must be positive')
        hits = self.base_retriever.search(query, top_k=max(top_k, self.fetch_k), candidate=candidate)
        return self.reranker.rerank(query, hits, top_k=top_k)
