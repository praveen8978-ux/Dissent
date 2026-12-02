from dataclasses import dataclass

from dissent.data.scifact import Doc


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    start: int  # first sentence index (inclusive)
    end: int    # last sentence index (exclusive)
    title: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.title}. {self.text}"


def chunk_doc(doc: Doc, size: int, overlap: int) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    n = len(doc.sentences)
    if n == 0:
        return []

    stride = size - overlap
    chunks, start = [], 0
    while True:
        end = min(start + size, n)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{start}",
                doc_id=doc.doc_id,
                start=start,
                end=end,
                title=doc.title,
                text=" ".join(doc.sentences[start:end]),
            )
        )
        if end >= n:
            break
        start += stride
    return chunks


def chunk_corpus(docs: dict[str, Doc], size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for doc in docs.values():
        chunks.extend(chunk_doc(doc, size, overlap))
    return chunks