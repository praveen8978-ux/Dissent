import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, LLM_MIN_INTERVAL, LLM_MODEL,
    NLI_MODEL, RESULTS_DIR, SEED, STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.labels import NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.base import REFUTES, SUPPORTS
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import calibrated_probs, probs_matrix
from dissent.stance.llm_batch import BatchLLMStanceJudge
from dissent.stance.nli import NLIStanceClassifier

LABELS = [SUPPORTED, REFUTED, NOT_ENOUGH_INFO]
TOLERANCE = 0.02      # fixed in advance: allowed F1 drop vs pure LLM
TRAIN_SAMPLE = 150    # same sample as eval_verdict_llm.py


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def predict(S, R, min_mass):
    out = np.where(S >= R, SUPPORTED, REFUTED).astype(object)
    out[(S + R) < min_mass] = NOT_ENOUGH_INFO
    return out


def nli_masses(claims, dense, nli, bias, k):
    pairs, owner = [], []
    for i, claim in enumerate(claims):
        for chunk, _ in dense.search(claim.text, k=k):
            pairs.append((claim.text, chunk.index_text))
            owner.append(i)
    P = calibrated_probs(probs_matrix(nli.classify(pairs)), bias)
    owner = np.array(owner)
    S = np.bincount(owner, weights=P[:, 0], minlength=len(claims))
    R = np.bincount(owner, weights=P[:, 1], minlength=len(claims))
    return S, R


def llm_masses(claims, dense, judge, k):
    S, R = np.zeros(len(claims)), np.zeros(len(claims))
    for i, claim in enumerate(claims):
        passages = [chunk.index_text for chunk, _ in dense.search(claim.text, k=k)]
        for r in judge.classify_claim(claim.text, passages):
            if r.label == SUPPORTS:
                S[i] += r.confidence
            elif r.label == REFUTES:
                R[i] += r.confidence
    return S, R


def both_predictions(claims, dense, nli, judge, nli_params, llm_params):
    S_n, R_n = nli_masses(claims, dense, nli, np.array(nli_params["bias"]), VERDICT_TOP_K)
    S_l, R_l = llm_masses(claims, dense, judge, VERDICT_TOP_K)
    m = nli_params["min_mass"]
    margin = np.minimum(np.abs(S_n + R_n - m), np.abs(S_n - R_n))  # small = NLI is unsure
    return predict(S_n, R_n, m), predict(S_l, R_l, llm_params["min_mass"]), margin


def route(nli_pred, llm_pred, use_llm):
    return list(np.where(use_llm, llm_pred, nli_pred))


def main():
    docs = load_corpus()
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_{DENSE_MODEL.replace('/', '_')}.npz")
    cache = StanceCache(STANCE_CACHE)
    nli = NLIStanceClassifier(NLI_MODEL, cache=cache)
    judge = BatchLLMStanceJudge(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
    nli_params = json.load(open(RESULTS_DIR / "verdict_params.json"))
    llm_params = json.load(open(RESULTS_DIR / "verdict_params_llm.json"))

    # 1. Choose the routing threshold on the train sample
    train = random.Random(SEED).sample(load_claims("train"), TRAIN_SAMPLE)
    y_tr = [c.verdict for c in train]
    nli_tr, llm_tr, margin_tr = both_predictions(train, dense, nli, judge, nli_params, llm_params)
    target = macro_f1(y_tr, list(llm_tr)) - TOLERANCE

    threshold = None
    for t in np.concatenate(([0.0], np.sort(margin_tr) + 1e-9)):
        if macro_f1(y_tr, route(nli_tr, llm_tr, margin_tr < t)) >= target:
            threshold = float(t)
            break
    print(f"Train: pure-LLM F1 {target + TOLERANCE:.3f}; chose threshold {threshold:.3f} "
          f"(routes {np.mean(margin_tr < threshold):.0%} of train claims to the LLM)")

    # 2. Apply once to dev
    dev = load_claims("dev")
    y_dev = [c.verdict for c in dev]
    nli_dev, llm_dev, margin_dev = both_predictions(dev, dense, nli, judge, nli_params, llm_params)
    use_llm = margin_dev < threshold
    y_pred = route(nli_dev, llm_dev, use_llm)
    routed = float(use_llm.mean())

    f1 = macro_f1(y_dev, y_pred)
    f1_lo, f1_hi = bootstrap_metric(y_dev, y_pred, macro_f1)
    acc = accuracy_score(y_dev, y_pred)
    acc_lo, acc_hi = bootstrap_metric(y_dev, y_pred, accuracy_score)
    print(f"\nDEV hybrid macro-F1: {f1:.3f}  95% CI [{f1_lo:.3f}, {f1_hi:.3f}]   accuracy {acc:.3f}")
    print(f"Claims sent to LLM: {routed:.0%}  ->  {routed * 1000:.0f} LLM calls per 1,000 claims "
          f"({1 - routed:.0%} fewer than pure LLM)")

    # 3. Describe the whole trade-off curve on dev (for the README; nothing is chosen from it)
    order = np.argsort(margin_dev)
    fractions = np.linspace(0, 1, 11)
    curve = []
    print("\n% sent to LLM   dev macro-F1")
    for frac in fractions:
        mask = np.zeros(len(dev), dtype=bool)
        mask[order[: int(round(frac * len(dev)))]] = True
        score = macro_f1(y_dev, route(nli_dev, llm_dev, mask))
        curve.append(score)
        print(f"{frac:>12.0%}   {score:.3f}")

    plots = RESULTS_DIR / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(fractions * 100, curve, marker="o", label="Hybrid (route least-certain NLI claims)")
    plt.scatter([routed * 100], [f1], color="red", zorder=3, label="Chosen on train")
    plt.xlabel("% of claims sent to the LLM")
    plt.ylabel("Verdict macro-F1 (SciFact dev)")
    plt.title("Accuracy vs LLM cost")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "hybrid_curve.png", dpi=150)

    if judge.calls:
        print(f"\nWARNING: {judge.calls} API calls were made (some LLM labels were not cached).")

    method = "dense_hybrid"
    save_result("verdict", method, "scifact", "dev", "macro_f1", f1, f1_lo, f1_hi, len(dev))
    save_result("verdict", method, "scifact", "dev", "accuracy", acc, acc_lo, acc_hi, len(dev))
    save_result("verdict", method, "scifact", "dev", "llm_calls_per_1000_claims",
                routed * 1000, routed * 1000, routed * 1000, len(dev))
    print("\nSaved to results/metrics.csv and results/plots/hybrid_curve.png")


if __name__ == "__main__":
    main()