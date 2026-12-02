import re

import numpy as np
from rank_bm25 import BM25Okapi

from dissent.retrieval.chunking import Chunk

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "and", "or", "to", "is", "are", "was",
    "were", "be", "by", "for", "with", "as", "at", "that", "this", "it", "from",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def search(self, query: str, k: int = 50) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]