from collections import Counter

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, RETRIEVAL_POOL, VERDICT_TOP_K,
)
from dissent.data.climate_fever import load_climate_fever, split_claims
from dissent.data.labels import CONTESTED
from dissent.evaluation.metrics import bootstrap_ci, recall_at_k, reciprocal_rank, unique_in_order
from dissent.evaluation.results import save_result
from dissent.retrieval.bm25 import BM25Retriever
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.retrieval.pipeline import RetrievalPipeline

KS = [5, 10, 20]


def main():
    docs, claims = load_climate_fever()
    tune, test = split_claims(claims)
    print(f"{len(claims)} claims, {len(docs)} evidence sentences")
    print(f"tune: {dict(Counter(c.verdict for c in tune))}")
    print(f"test: {dict(Counter(c.verdict for c in test))}")

    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_climatefever_{DENSE_MODEL.replace('/', '_')}.npz")
    pipeline = RetrievalPipeline(bm25, dense, pool=RETRIEVAL_POOL)

    with_evidence = [c for c in test if c.evidence]
    disputed = [c for c in test if c.verdict == CONTESTED]

    print(f"\nTest claims with gold evidence: {len(with_evidence)}; disputed: {len(disputed)}")
    print(f"{'method':<8}" + "".join(f"{f'recall@{k}':>11}" for k in KS)
          + f"{'mrr':>8}{f'both sides@{VERDICT_TOP_K}':>16}")

    for method in ["bm25", "dense"]:
        scores = {f"recall@{k}": [] for k in KS}
        scores["mrr"] = []
        for claim in with_evidence:
            ranked = unique_in_order(ch.doc_id for ch, _ in pipeline.search(claim.text, method))
            gold = set(claim.evidence)
            for k in KS:
                scores[f"recall@{k}"].append(recall_at_k(ranked, gold, k))
            scores["mrr"].append(reciprocal_rank(ranked, gold))

        both = []
        for claim in disputed:
            top = unique_in_order(ch.doc_id for ch, _ in pipeline.search(claim.text, method))[:VERDICT_TOP_K]
            labels = {claim.evidence[d] for d in top if d in claim.evidence}
            both.append(float(labels == {"SUPPORT", "CONTRADICT"}))
        scores["both_sides@5"] = both

        means = {m: sum(v) / len(v) for m, v in scores.items()}
        print(f"{method:<8}" + "".join(f"{means[f'recall@{k}']:>11.3f}" for k in KS)
              + f"{means['mrr']:>8.3f}{means['both_sides@5']:>16.3f}")
        for metric, values in scores.items():
            lo, hi = bootstrap_ci(values)
            save_result("retrieval", method, "climate_fever", "test", metric, means[metric], lo, hi, len(values))

    print("\nSaved to results/metrics.csv")


if __name__ == "__main__":
    main()