import json

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, NLI_MODEL, RESULTS_DIR,
    STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.climate_fever import load_climate_fever, split_claims
from dissent.data.labels import CONTESTED, NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import calibrated_probs, probs_matrix
from dissent.stance.nli import NLIStanceClassifier

LABELS = [SUPPORTED, REFUTED, CONTESTED, NOT_ENOUGH_INFO]
K = VERDICT_TOP_K

BIAS_GRID = np.arange(0.0, 6.01, 1.0)
MASS_GRID = np.round(np.arange(0.0, K + 0.001, 0.25), 2)
CONFLICT_GRID = [None, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
SIDE_GRID = [0.25, 0.5, 1.0]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def predict(S, R, min_mass, conflict_t, min_side):
    """Same rules as verdict/aggregate.py decide_verdict, vectorised."""
    out = np.where(S >= R, SUPPORTED, REFUTED).astype(object)
    if conflict_t is not None:
        total = S + R
        conflict = np.where(total > 0, 1 - np.abs(S - R) / np.where(total > 0, total, 1), 0.0)
        out[(conflict >= conflict_t) & (np.minimum(S, R) >= min_side)] = CONTESTED
    out[(S + R) < min_mass] = NOT_ENOUGH_INFO
    return list(out)


def raw_probs(claims, dense, nli, label):
    pairs = []
    for claim in claims:
        pairs.extend((claim.text, chunk.index_text) for chunk, _ in dense.search(claim.text, k=K))
    print(f"Stance for {len(pairs)} {label} pairs (mostly cached)...")
    return probs_matrix(nli.classify(pairs)).reshape(len(claims), K, 3)


def masses(P_raw, bias):
    P = calibrated_probs(P_raw.reshape(-1, 3), bias).reshape(P_raw.shape)
    return P[:, :, 0].sum(axis=1), P[:, :, 1].sum(axis=1)


def contested_scores(y_true, y_pred):
    tp = sum(t == CONTESTED and p == CONTESTED for t, p in zip(y_true, y_pred))
    pred_c = sum(p == CONTESTED for p in y_pred)
    gold_c = sum(t == CONTESTED for t in y_true)
    precision = tp / pred_c if pred_c else 0.0
    recall = tp / gold_c if gold_c else 0.0
    return precision, recall


def confidently_wrong_on_disputed(y_true, y_pred):
    disputed = [p for t, p in zip(y_true, y_pred) if t == CONTESTED]
    return float(np.mean([p in (SUPPORTED, REFUTED) for p in disputed]))


def main():
    docs, claims = load_climate_fever()
    tune, test = split_claims(claims)
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_climatefever_{DENSE_MODEL.replace('/', '_')}.npz")
    nli = NLIStanceClassifier(NLI_MODEL, cache=StanceCache(STANCE_CACHE))

    P_tu, P_te = raw_probs(tune, dense, nli, "tune"), raw_probs(test, dense, nli, "test")
    y_tu, y_te = [c.verdict for c in tune], [c.verdict for c in test]

    # 1. Tune everything jointly on the tune half
    print("\nSearching settings on tune...")
    best = (-1.0, None)
    for b_sup in BIAS_GRID:
        for b_ref in BIAS_GRID:
            bias = np.array([b_sup, b_ref, 0.0])
            S, R = masses(P_tu, bias)
            for m in MASS_GRID:
                for c in CONFLICT_GRID:
                    for side in (SIDE_GRID if c is not None else [0.0]):
                        score = macro_f1(y_tu, predict(S, R, m, c, side))
                        if score > best[0]:
                            best = (score, (bias, m, c, side))
    tune_f1, (bias, min_mass, conflict_t, min_side) = best
    print(f"Chosen: bias SUP +{bias[0]:.0f} REF +{bias[1]:.0f}, min_mass {min_mass}, "
          f"conflict >= {conflict_t}, min_side {min_side}  ->  tune macro-F1 {tune_f1:.3f}")

    with open(RESULTS_DIR / "verdict_params_cf_nli.json", "w") as f:
        json.dump({"bias": bias.tolist(), "min_mass": float(min_mass), "conflict_threshold": conflict_t,
                   "min_side": min_side, "top_k": K, "stance": "nli", "fit_on": "climate_fever_tune"}, f, indent=2)

    # 2. Apply once to test
    S, R = masses(P_te, bias)
    y_pred = predict(S, R, min_mass, conflict_t, min_side)
    f1 = macro_f1(y_te, y_pred)
    lo, hi = bootstrap_metric(y_te, y_pred, macro_f1)
    acc = accuracy_score(y_te, y_pred)
    c_prec, c_rec = contested_scores(y_te, y_pred)
    cw = confidently_wrong_on_disputed(y_te, y_pred)

    print(f"\nTEST 4-class macro-F1: {f1:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   accuracy {acc:.3f}")
    print(f"CONTESTED detection: precision {c_prec:.3f}, recall {c_rec:.3f}")
    print(f"Confidently wrong on disputed claims (picks a side): {cw:.1%}\n")
    print(classification_report(y_te, y_pred, labels=LABELS, zero_division=0, digits=3))
    print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(y_te, y_pred, labels=LABELS))

    method = "dense_nli"
    n = len(test)
    save_result("verdict", method, "climate_fever", "test", "macro_f1", f1, lo, hi, n)
    save_result("verdict", method, "climate_fever", "test", "accuracy", acc, acc, acc, n)
    save_result("verdict", method, "climate_fever", "test", "contested_precision", c_prec, c_prec, c_prec, n)
    save_result("verdict", method, "climate_fever", "test", "contested_recall", c_rec, c_rec, c_rec, n)
    save_result("verdict", method, "climate_fever", "test", "confidently_wrong_disputed", cw, cw, cw, n)
    print("\nSaved to results/metrics.csv and results/verdict_params_cf_nli.json")


if __name__ == "__main__":
    main()
    