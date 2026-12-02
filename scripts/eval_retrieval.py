import argparse
import time

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR,
    RERANK_MODEL, RERANK_TOP, RETRIEVAL_POOL, RRF_K,
)
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_ci, recall_at_k, reciprocal_rank, unique_in_order
from dissent.evaluation.results import save_result
from dissent.retrieval.bm25 import BM25Retriever
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.pipeline import METHODS, RetrievalPipeline

KS = [5, 10, 20]


def evaluate(pipeline, method, claims):
    scores = {f"recall@{k}": [] for k in KS}
    scores["mrr"] = []
    t0 = time.time()
    for claim in claims:
        hits = pipeline.search(claim.text, method)
        ranked_docs = unique_in_order(chunk.doc_id for chunk, _ in hits)
        gold = set(claim.evidence)
        for k in KS:
            scores[f"recall@{k}"].append(recall_at_k(ranked_docs, gold, k))
        scores["mrr"].append(reciprocal_rank(ranked_docs, gold))
    ms_per_claim = (time.time() - t0) / len(claims) * 1000
    return scores, ms_per_claim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["train", "dev"])
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N claims")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()

    docs = load_corpus()
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    claims = [c for c in load_claims(args.split) if c.evidence]
    if args.limit:
        claims = claims[: args.limit]
    print(f"{len(docs)} docs -> {len(chunks)} chunks | evaluating {len(claims)} claims ({args.split})")

    bm25 = BM25Retriever(chunks)

    dense = None
    if any(m != "bm25" for m in args.methods):
        from dissent.retrieval.dense import DenseRetriever
        cache = INDEX_DIR / f"dense_{DENSE_MODEL.replace('/', '_')}.npz"
        dense = DenseRetriever(chunks, DENSE_MODEL, cache_path=cache)

    reranker = None
    if any(m.endswith("_rerank") for m in args.methods):
        from dissent.retrieval.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(RERANK_MODEL)

    pipeline = RetrievalPipeline(bm25, dense, reranker,
                                 pool=RETRIEVAL_POOL, rrf_k=RRF_K, rerank_top=RERANK_TOP)

    summary = {}
    for method in args.methods:
        print(f"Running {method}...")
        scores, ms = evaluate(pipeline, method, claims)
        summary[method] = {"latency_ms": ms}
        for metric, values in scores.items():
            mean = sum(values) / len(values)
            lo, hi = bootstrap_ci(values)
            summary[method][metric] = (mean, lo, hi)
            if args.limit is None:
                save_result("retrieval", method, "scifact", args.split, metric, mean, lo, hi, len(values))
        if args.limit is None:
            save_result("retrieval", method, "scifact", args.split, "latency_ms", ms, ms, ms, len(claims))

    cols = [f"recall@{k}" for k in KS] + ["mrr"]
    print(f"\n{'method':<15}" + "".join(f"{c:>11}" for c in cols) + f"{'ms/claim':>11}")
    for method, row in summary.items():
        print(f"{method:<15}" + "".join(f"{row[c][0]:>11.3f}" for c in cols) + f"{row['latency_ms']:>11.1f}")

    print("\n95% confidence intervals:")
    for method, row in summary.items():
        print(f"  {method:<15}" + "  ".join(f"{c} [{row[c][1]:.3f}, {row[c][2]:.3f}]" for c in cols))

    print("\nSaved to results/metrics.csv" if args.limit is None else "\n(--limit run: not saved)")


if __name__ == "__main__":
    main()