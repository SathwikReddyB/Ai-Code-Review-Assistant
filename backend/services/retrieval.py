import re

from rank_bm25 import BM25Okapi

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "be", "how", "do", "does", "did",
    "what", "which", "when", "where", "why", "of", "to", "in", "on", "and",
    "or", "for", "it", "its", "this", "that", "with", "by", "can", "i",
    "from", "as", "at", "if", "so", "into",
}


def tokenize(text):
    """Lowercase words; identifiers are also split (snake_case and camelCase)."""
    tokens = []

    for word in _WORD.findall(text):
        low = word.lower()
        parts = [p.lower() for p in _PARTS.findall(word.replace("_", " "))]

        if low not in _STOPWORDS:
            tokens.append(low)

        if len(parts) > 1:
            tokens.extend(p for p in parts if p not in _STOPWORDS)

    return tokens


class BM25Index:

    def __init__(self, texts):
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query, top_k):
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:top_k] if scores[i] > 0]


def rrf_fuse(rankings, top_k, k=60):
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over all rankings."""
    scores = {}

    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)

    fused = sorted(scores, key=lambda i: scores[i], reverse=True)
    return fused[:top_k]

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def rerank(question, texts, ids, top_k):
    """Re-order candidate chunk ids with a cross-encoder; keep the best top_k."""
    global _reranker
    if not ids:
        return []
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    scores = _reranker.predict([(question, t) for t in texts])
    order = sorted(range(len(ids)), key=lambda j: -scores[j])
    return [ids[j] for j in order[:top_k]]