import math
import re
from collections import Counter
from functools import lru_cache

from .documents import CANDIDATES


@lru_cache(maxsize=1)
def _kiwi():
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        return None
    return Kiwi()


def tokenize_ko(text):
    kiwi = _kiwi()
    if kiwi is not None:
        return [t.form.lower() for t in kiwi.tokenize(text)
                if t.tag.startswith(('N', 'VV', 'VA', 'SL', 'SN'))]
    tokens = []
    for word in re.findall(r'[가-힣]+|[a-zA-Z]+|[0-9]+', text.lower()):
        tokens.append(word)
        if re.fullmatch(r'[가-힣]+', word):
            stem = word
            for suffix in ('에서', '으로', '은', '는', '이', '가', '을', '를', '에', '로', '의', '와', '과', '도', '만'):
                if stem.endswith(suffix) and len(stem) - len(suffix) >= 2:
                    stem = stem[:-len(suffix)]
                    tokens.append(stem)
                    break
            tokens.extend(stem[i:i+2] for i in range(len(stem)-1))
    return tokens


class BM25Index:
    def __init__(self, chunks=None, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.build(chunks or [])

    def build(self, chunks):
        self.chunks = [dict(c) for c in chunks]
        self.frequencies = [Counter(tokenize_ko(c.get('section', '') + '\n' + c['text'])) for c in self.chunks]
        self.lengths = [sum(f.values()) for f in self.frequencies]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0
        df = Counter(t for f in self.frequencies for t in f)
        self.idf = {t: math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        return self

    def search(self, query, top_k=5, candidate=None):
        if top_k <= 0:
            raise ValueError('top_k must be positive')
        if candidate is not None and candidate not in CANDIDATES:
            raise ValueError(f'Unknown candidate: {candidate}')
        terms = set(tokenize_ko(query))
        if not terms:
            return []
        results = []
        for i, chunk in enumerate(self.chunks):
            if candidate is not None and chunk['candidate'] != candidate:
                continue
            freq = self.frequencies[i]
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length) if self.avg_length else self.k1
            score = sum(self.idf.get(t, 0) * freq[t] * (self.k1 + 1) / (freq[t] + norm) for t in terms if freq[t])
            if score > 0:
                results.append({**chunk, 'score': score})
        return sorted(results, key=lambda x: -x['score'])[:top_k]


def rrf_fuse(rankings, k=60, top_k=5):
    if k < 0 or top_k <= 0:
        raise ValueError('k must be nonnegative and top_k positive')
    fused = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit['chunk_id']
            if key in seen:
                continue
            seen.add(key)
            if key not in fused:
                fused[key] = {**hit, 'score': 0.0}
            fused[key]['score'] += 1 / (k + rank)
    return sorted(fused.values(), key=lambda x: -x['score'])[:top_k]


class HybridRetriever:
    def __init__(self, vector_index, bm25_index, rrf_k=60, fetch_k=15):
        self.vector_index, self.bm25_index = vector_index, bm25_index
        self.rrf_k, self.fetch_k = rrf_k, fetch_k

    def search(self, query, top_k=5, candidate=None):
        if top_k <= 0:
            raise ValueError('top_k must be positive')
        n = max(top_k, self.fetch_k)
        rankings = [index.search(query, top_k=n, candidate=candidate) for index in (self.vector_index, self.bm25_index)]
        # Do not turn zero-evidence hits into positive RRF evidence.
        return rrf_fuse([[h for h in ranking if h['score'] > 0] for ranking in rankings], self.rrf_k, top_k)
