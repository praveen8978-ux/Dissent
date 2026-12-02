from dissent.retrieval.chunking import Chunk
from dissent.retrieval.fusion import reciprocal_rank_fusion


def make(cid):
    return Chunk(chunk_id=cid, doc_id=cid, start=0, end=1, title="", text="")


def test_rrf_rewards_agreement():
    a, b, c = make("a"), make("b"), make("c")
    list1 = [(a, 9.0), (b, 5.0)]
    list2 = [(c, 0.9), (a, 0.8)]
    fused = [chunk.chunk_id for chunk, _ in reciprocal_rank_fusion([list1, list2], k=60)]
    assert fused[0] == "a"            # appears in both lists
    assert set(fused) == {"a", "b", "c"}


def test_rrf_ignores_raw_scores():
    a, b = make("a"), make("b")
    fused = reciprocal_rank_fusion([[(a, 1000.0), (b, 0.001)]], k=60)
    assert fused[0][1] == 1 / 61 and fused[1][1] == 1 / 62