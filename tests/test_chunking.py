from dissent.data.scifact import Doc
from dissent.retrieval.chunking import chunk_doc


def test_overlapping_chunks():
    doc = Doc("1", "T", [f"s{i}" for i in range(5)])
    chunks = chunk_doc(doc, size=3, overlap=1)
    assert [(c.start, c.end) for c in chunks] == [(0, 3), (2, 5)]


def test_short_doc_is_one_chunk():
    doc = Doc("1", "T", ["a", "b"])
    assert [(c.start, c.end) for c in chunk_doc(doc, 3, 1)] == [(0, 2)]


def test_empty_doc():
    assert chunk_doc(Doc("1", "T", []), 3, 1) == []