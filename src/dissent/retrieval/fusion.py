from dissent.retrieval.chunking import Chunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Chunk, float]]], k: int = 60
) -> list[tuple[Chunk, float]]:
    """Each chunk scores sum(1 / (k + rank)) over every list it appears in."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for hits in ranked_lists:
        for rank, (chunk, _) in enumerate(hits, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            chunks[chunk.chunk_id] = chunk
    order = sorted(scores, key=scores.get, reverse=True)
    return [(chunks[cid], scores[cid]) for cid in order]