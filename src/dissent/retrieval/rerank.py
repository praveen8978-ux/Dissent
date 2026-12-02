import numpy as np
from sentence_transformers import CrossEncoder

from dissent.retrieval.chunking import Chunk


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.model = CrossEncoder(model_name)
        self.batch_size = batch_size

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], top_n: int = 50) -> list[tuple[Chunk, float]]:
        head, tail = hits[:top_n], hits[top_n:]
        if not head:
            return hits
        pairs = [(query, chunk.index_text) for chunk, _ in head]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        order = np.argsort(-scores)
        reranked = [(head[i][0], float(scores[i])) for i in order]
        # Chunks beyond top_n keep their fused order so deeper recall@k is still measurable
        return reranked + tail