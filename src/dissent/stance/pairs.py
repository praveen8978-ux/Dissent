from dataclasses import dataclass

from dissent.data.scifact import Claim, Doc
from dissent.retrieval.chunking import Chunk, chunk_doc
from dissent.stance.base import NEUTRAL, SCIFACT_TO_STANCE


@dataclass
class StancePair:
    claim_id: int
    claim: str
    passage: str
    gold: str
    doc_id: str


def best_rationale_chunk(doc: Doc, rationale: set[int], size: int, overlap: int) -> Chunk:
    chunks = chunk_doc(doc, size, overlap)
    return max(chunks, key=lambda c: len(rationale & set(range(c.start, c.end))))


def build_stance_pairs(claims: list[Claim], docs: dict[str, Doc], size: int, overlap: int) -> list[StancePair]:
    pairs = []
    for claim in claims:
        if claim.evidence:
            for doc_id, label in claim.evidence.items():
                doc = docs.get(doc_id)
                if doc is None or not doc.sentences:
                    continue
                chunk = best_rationale_chunk(doc, claim.rationale_sentences[doc_id], size, overlap)
                pairs.append(StancePair(claim.claim_id, claim.text, chunk.index_text,
                                        SCIFACT_TO_STANCE[label], doc_id))
        else:
            for doc_id in claim.cited_doc_ids:
                doc = docs.get(doc_id)
                if doc is None or not doc.sentences:
                    continue
                chunk = chunk_doc(doc, size, overlap)[0]
                pairs.append(StancePair(claim.claim_id, claim.text, chunk.index_text, NEUTRAL, doc_id))
    return pairs