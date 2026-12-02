import json

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, NLI_MODEL,
    RESULTS_DIR, STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.labels import NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import calibrated_probs, load_bias, probs_matrix
from dissent.stance.nli import NLIStanceClassifier

LABELS = [SUPPORTED, REFUTED, NOT_ENOUGH_INFO]  # SciFact has no CONTESTED claims


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def raw_stance_probs(claims, dense, classifier, k):
    """Retrieve k passages per claim and return raw NLI probs plus which claim each row belongs to."""
    pairs, owner = [], []
    for i, claim in enumerate(claims):
        for chunk, _ in dense.search(claim.text, k=k):
            pairs.append((claim.text, chunk.index_text))
            owner.append(i)
    results = classifier.classify(pairs)  # cached
    return probs_matrix(results), np.array(owner)


def masses(P_raw, owner, n_claims, bias):
    P = calibrated_probs(P_raw, bias)
    S = np.bincount(owner, weights=P[:, 0], minlength=n_claims)
    R = np.bincount(owner, weights=P[:, 1], minlength=n_claims)
    return S, R


def predict(S, R, min_mass):
    """Same rules as verdict/aggregate.py (contested disabled), vectorised for fast tuning."""
    out = np.where(S >= R, SUPPORTED, REFUTED).astype(object)
    out[(S + R) < min_mass] = NOT_ENOUGH_INFO
    return list(out)


def report(title, y_true, y_pred):
    print(f"\n{title}")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=3))
    print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(y_true, y_pred, labels=LABELS))


def main():
    docs = load_corpus()
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_{DENSE_MODEL.replace('/', '_')}.npz")
    classifier = NLIStanceClassifier(NLI_MODEL, cache=StanceCache(STANCE_CACHE))

    train, dev = load_claims("train"), load_claims("dev")
    y_tr, y_dev = [c.verdict for c in train], [c.verdict for c in dev]
    P_tr, own_tr = raw_stance_probs(train, dense, classifier, VERDICT_TOP_K)
    P_dev, own_dev = raw_stance_probs(dev, dense, classifier, VERDICT_TOP_K)

    # 0. Check the diagnosis on TRAIN: does the old (pair-calibrated) setup over-predict on NEI claims?
    old_bias = load_bias(RESULTS_DIR / "nli_calibration.json")
    old_params = json.load(open(RESULTS_DIR / "verdict_params.json"))
    S, R = masses(P_tr, own_tr, len(train), old_bias)
    report("TRAIN with pair-calibrated bias (Stage 3a v1):", y_tr, predict(S, R, old_params["min_mass"]))

    # 1. Joint search on train: stance bonus + evidence threshold, end to end
    bias_grid = np.arange(0.0, 10.01, 0.5)
    mass_grid = np.round(np.arange(0.0, VERDICT_TOP_K + 0.001, 0.1), 2)
    best = (-1.0, None, None)
    print("\nSearching bias x min_mass on train...")
    for b_sup in bias_grid:
        for b_ref in bias_grid:
            bias = np.array([b_sup, b_ref, 0.0])
            S, R = masses(P_tr, own_tr, len(train), bias)
            for m in mass_grid:
                score = macro_f1(y_tr, predict(S, R, m))
                if score > best[0]:
                    best = (score, bias, m)
    train_f1, bias, min_mass = best
    print(f"Best on train: SUPPORTS +{bias[0]:.1f}, REFUTES +{bias[1]:.1f}, "
          f"min_mass {min_mass}  ->  train macro-F1 {train_f1:.3f}")
    if bias[0] in (bias_grid[0], bias_grid[-1]) or bias[1] in (bias_grid[0], bias_grid[-1]) \
            or min_mass in (mass_grid[0], mass_grid[-1]):
        print("NOTE: a best value sits on the edge of its search range; widen that range.")

    with open(RESULTS_DIR / "verdict_params.json", "w") as f:
        json.dump({"bias": bias.tolist(), "min_mass": float(min_mass), "top_k": VERDICT_TOP_K,
                   "stance": "nli_joint_calibrated", "fit_on": "train"}, f, indent=2)

    # 2. Apply once to dev
    S, R = masses(P_dev, own_dev, len(dev), bias)
    y_pred = predict(S, R, min_mass)
    f1 = macro_f1(y_dev, y_pred)
    f1_lo, f1_hi = bootstrap_metric(y_dev, y_pred, macro_f1)
    acc = accuracy_score(y_dev, y_pred)
    acc_lo, acc_hi = bootstrap_metric(y_dev, y_pred, accuracy_score)

    print(f"\nDEV verdict macro-F1: {f1:.3f}  95% CI [{f1_lo:.3f}, {f1_hi:.3f}]")
    print(f"DEV verdict accuracy: {acc:.3f}  95% CI [{acc_lo:.3f}, {acc_hi:.3f}]")
    report("DEV (joint-calibrated):", y_dev, y_pred)

    method = "dense_nli_joint"
    save_result("verdict", method, "scifact", "dev", "macro_f1", f1, f1_lo, f1_hi, len(dev))
    save_result("verdict", method, "scifact", "dev", "accuracy", acc, acc_lo, acc_hi, len(dev))
    print("\nSaved to results/metrics.csv and results/verdict_params.json")


if __name__ == "__main__":
    main()