import json

import numpy as np

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, NLI_MODEL, RESULTS_DIR,
    STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.climate_fever import load_climate_fever, split_claims
from dissent.data.labels import CONTESTED
from dissent.evaluation.metrics import bootstrap_ci, recall_at_k
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.retrieval.diversify import diversify
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import probs_matrix
from dissent.stance.nli import NLIStanceClassifier

K = VERDICT_TOP_K
MAX_POOL = 20
POOLS = [10, 15, 20]
TAUS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
RECALL_TOLERANCE = 0.01  # fixed in advance


def pool_stances(claims, dense, nli, label):
    ids, pairs = [], []
    for claim in claims:
        hits = dense.search(claim.text, k=MAX_POOL)
        ids.append([chunk.doc_id for chunk, _ in hits])
        pairs.extend((claim.text, chunk.index_text) for chunk, _ in hits)
    print(f"Labelling {len(pairs)} {label} pairs with NLI (cached after the first run)...")
    P = probs_matrix(nli.classify(pairs)).reshape(len(claims), MAX_POOL, 3)  # raw, uncalibrated
    return ids, P


def evaluate(claims, ids, P, pool, tau):
    recall, both = [], []
    for claim, doc_ids, probs in zip(claims, ids, P):
        idx = list(range(K)) if tau is None else diversify(probs[:pool], K, tau)
        top = [doc_ids[i] for i in idx]
        recall.append(recall_at_k(top, set(claim.evidence), K))
        if claim.verdict == CONTESTED:
            labels = {claim.evidence[d] for d in top if d in claim.evidence}
            both.append(float(labels == {"SUPPORT", "CONTRADICT"}))
    return recall, both


def ceiling(claims, ids):
    """Share of disputed claims with both sides anywhere in the 20-passage pool."""
    hits = []
    for claim, doc_ids in zip(claims, ids):
        if claim.verdict == CONTESTED:
            labels = {claim.evidence[d] for d in doc_ids if d in claim.evidence}
            hits.append(float(labels == {"SUPPORT", "CONTRADICT"}))
    return float(np.mean(hits))


def main():
    docs, claims = load_climate_fever()
    tune, test = split_claims(claims)
    tune = [c for c in tune if c.evidence]
    test = [c for c in test if c.evidence]

    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_climatefever_{DENSE_MODEL.replace('/', '_')}.npz")
    nli = NLIStanceClassifier(NLI_MODEL, cache=StanceCache(STANCE_CACHE))

    ids_tu, P_tu = pool_stances(tune, dense, nli, "tune")
    ids_te, P_te = pool_stances(test, dense, nli, "test")

    # 1. Choose pool size and tau on tune
    base_r, base_b = evaluate(tune, ids_tu, P_tu, K, None)
    floor = np.mean(base_r) - RECALL_TOLERANCE
    print(f"\nTUNE plain top-{K}: recall@{K} {np.mean(base_r):.3f}, both sides@{K} {np.mean(base_b):.3f}")
    print(f"TUNE ceiling (both sides anywhere in top {MAX_POOL}): {ceiling(tune, ids_tu):.3f}")

    best = None
    for pool in POOLS:
        for tau in TAUS:
            r, b = evaluate(tune, ids_tu, P_tu, pool, tau)
            if np.mean(r) >= floor and (best is None or np.mean(b) > best[0]):
                best = (float(np.mean(b)), pool, tau, float(np.mean(r)))

    if best is None or best[0] <= np.mean(base_b):
        print("\nDiversification did not beat plain top-k on tune. Keeping plain retrieval.")
        return
    _, pool, tau, _ = best
    print(f"Chosen on tune: pool {pool}, tau {tau}  ->  both sides@{K} {best[0]:.3f}, recall@{K} {best[3]:.3f}")
    with open(RESULTS_DIR / "diversify_params.json", "w") as f:
        json.dump({"pool": pool, "tau": tau, "k": K, "stance": "nli_raw", "fit_on": "climate_fever_tune"}, f, indent=2)

    # 2. Apply once to test
    print(f"\nTEST (ceiling: both sides anywhere in top {MAX_POOL} = {ceiling(test, ids_te):.3f})")
    print(f"{'method':<20}{f'recall@{K}':>10}{'95% CI':>18}{f'both sides@{K}':>16}{'95% CI':>18}")
    for name, p, t in [("dense", K, None), ("dense_diversified", pool, tau)]:
        r, b = evaluate(test, ids_te, P_te, p, t)
        r_lo, r_hi = bootstrap_ci(r)
        b_lo, b_hi = bootstrap_ci(b)
        print(f"{name:<20}{np.mean(r):>10.3f}   [{r_lo:.3f}, {r_hi:.3f}]{np.mean(b):>16.3f}   [{b_lo:.3f}, {b_hi:.3f}]")
        save_result("diversify", name, "climate_fever", "test", f"recall@{K}", float(np.mean(r)), r_lo, r_hi, len(r))
        save_result("diversify", name, "climate_fever", "test", f"both_sides@{K}", float(np.mean(b)), b_lo, b_hi, len(b))

    print("\nSaved to results/metrics.csv and results/diversify_params.json")


if __name__ == "__main__":
    main()