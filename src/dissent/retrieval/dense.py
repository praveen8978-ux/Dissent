from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from dissent.retrieval.chunking import Chunk

# bge models expect this prefix on queries (not on passages)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str, cache_path: Path | None = None, batch_size: int = 64):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        embeddings = self._load_or_encode(cache_path, batch_size)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine on normalized vectors
        self.index.add(embeddings)

    def _load_or_encode(self, cache_path: Path | None, batch_size: int) -> np.ndarray:
        ids = [c.chunk_id for c in self.chunks]
        if cache_path is not None and cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            if list(data["ids"]) == ids:
                print(f"Loaded cached embeddings from {cache_path.name}")
                return data["emb"]
            print("Cached embeddings are out of date, re-encoding...")

        print(f"Encoding {len(self.chunks)} chunks (one-time, takes a few minutes on CPU)...")
        emb = self.model.encode(
            [c.index_text for c in self.chunks],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype("float32")

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, emb=emb, ids=np.array(ids))
        return emb

    def search(self, query: str, k: int = 50) -> list[tuple[Chunk, float]]:
        q = self.model.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, idx = self.index.search(q, k)
        return [(self.chunks[i], float(s)) for i, s in zip(idx[0], scores[0]) if i != -1]