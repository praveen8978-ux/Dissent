from dissent.retrieval.bm25 import BM25Retriever
from dissent.retrieval.chunking import Chunk
from dissent.retrieval.fusion import reciprocal_rank_fusion

METHODS = ["bm25", "dense", "hybrid", "hybrid_rerank", "dense_rerank"]


class RetrievalPipeline:
    def __init__(self, bm25: BM25Retriever, dense=None, reranker=None,
                 pool: int = 200, rrf_k: int = 60, rerank_top: int = 50):
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.pool = pool
        self.rrf_k = rrf_k
        self.rerank_top = rerank_top

    def search(self, query: str, method: str = "hybrid_rerank") -> list[tuple[Chunk, float]]:
        if method == "bm25":
            return self.bm25.search(query, self.pool)
        if method == "dense":
            return self.dense.search(query, self.pool)
        if method == "dense_rerank":
            return self.reranker.rerank(query, self.dense.search(query, self.pool), top_n=self.rerank_top)
        fused = reciprocal_rank_fusion(
            [self.bm25.search(query, self.pool), self.dense.search(query, self.pool)], k=self.rrf_k
        )
        if method == "hybrid":
            return fused
        if method == "hybrid_rerank":
            return self.reranker.rerank(query, fused, top_n=self.rerank_top)
        raise ValueError(f"Unknown method: {method}")