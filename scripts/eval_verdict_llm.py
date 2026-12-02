import argparse
import json
import random

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, LLM_MIN_INTERVAL, LLM_MODEL,
    RESULTS_DIR, SEED, STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.labels import NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.base import REFUTES, SUPPORTS
from dissent.stance.cache import StanceCache
from dissent.stance.llm_batch import BatchLLMStanceJudge

LABELS = [SUPPORTED, REFUTED, NOT_ENOUGH_INFO]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def predict(S, R, min_mass):
    out = np.where(S >= R, SUPPORTED, REFUTED).astype(object)
    out[(S + R) < min_mass] = NOT_ENOUGH_INFO
    return list(out)


def llm_masses(claims, dense, judge, k, label):
    S, R = np.zeros(len(claims)), np.zeros(len(claims))
    for i, claim in enumerate(claims):
        passages = [chunk.index_text for chunk, _ in dense.search(claim.text, k=k)]
        for r in judge.classify_claim(claim.text, passages):
            if r.label == SUPPORTS:
                S[i] += r.confidence
            elif r.label == REFUTES:
                R[i] += r.confidence
        if (i + 1) % 25 == 0:
            print(f"  {label}: {i + 1}/{len(claims)} claims ({judge.calls} API calls this run)")
    return S, R


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-sample", type=int, default=150)
    args = parser.parse_args()

    docs = load_corpus()
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_{DENSE_MODEL.replace('/', '_')}.npz")
    judge = BatchLLMStanceJudge(LLM_MODEL, cache=StanceCache(STANCE_CACHE), min_interval=LLM_MIN_INTERVAL)

    # 1. Tune min_mass on a fixed train sample
    train = random.Random(SEED).sample(load_claims("train"), args.train_sample)
    S_tr, R_tr = llm_masses(train, dense, judge, VERDICT_TOP_K, "train")
    y_tr = [c.verdict for c in train]
    grid = np.round(np.arange(0.0, VERDICT_TOP_K + 0.001, 0.1), 2)
    min_mass = max(grid, key=lambda m: macro_f1(y_tr, predict(S_tr, R_tr, m)))
    print(f"Best min_mass on train sample: {min_mass}  "
          f"(train macro-F1 {macro_f1(y_tr, predict(S_tr, R_tr, min_mass)):.3f})")

    with open(RESULTS_DIR / "verdict_params_llm.json", "w") as f:
        json.dump({"min_mass": float(min_mass), "top_k": VERDICT_TOP_K, "stance": f"llm_batch_{LLM_MODEL}",
                   "fit_on": f"train_sample{args.train_sample}"}, f, indent=2)

    # 2. Evaluate on all dev claims
    dev = load_claims("dev")
    S_dev, R_dev = llm_masses(dev, dense, judge, VERDICT_TOP_K, "dev")
    y_dev = [c.verdict for c in dev]
    y_pred = predict(S_dev, R_dev, min_mass)

    f1 = macro_f1(y_dev, y_pred)
    f1_lo, f1_hi = bootstrap_metric(y_dev, y_pred, macro_f1)
    acc = accuracy_score(y_dev, y_pred)
    acc_lo, acc_hi = bootstrap_metric(y_dev, y_pred, accuracy_score)

    print(f"\nDEV verdict macro-F1: {f1:.3f}  95% CI [{f1_lo:.3f}, {f1_hi:.3f}]")
    print(f"DEV verdict accuracy: {acc:.3f}  95% CI [{acc_lo:.3f}, {acc_hi:.3f}]")
    print(f"Incomplete LLM replies this run (retried next run): {judge.incomplete}\n")
    print(classification_report(y_dev, y_pred, labels=LABELS, zero_division=0, digits=3))
    print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(y_dev, y_pred, labels=LABELS))

    if judge.incomplete == 0:
        method = "dense_llm_batch"
        save_result("verdict", method, "scifact", "dev", "macro_f1", f1, f1_lo, f1_hi, len(dev))
        save_result("verdict", method, "scifact", "dev", "accuracy", acc, acc_lo, acc_hi, len(dev))
        save_result("verdict", method, "scifact", "dev", "llm_calls_per_1000_claims", 1000, 1000, 1000, len(dev))
        print("\nSaved to results/metrics.csv")
    else:
        print("\nNot saved: some replies were incomplete. Rerun to retry them.")


if __name__ == "__main__":
    main()
    