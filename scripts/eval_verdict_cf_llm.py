import json
import random

import numpy as np
from sklearn.metrics import f1_score

from dissent.baseline.rag import SingleAnswerRAG
from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, LLM_MIN_INTERVAL, LLM_MODEL,
    NLI_MODEL, RESULTS_DIR, SEED, STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.climate_fever import load_climate_fever, split_claims
from dissent.data.labels import CONTESTED, NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.evaluation.metrics import bootstrap_ci, bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.base import REFUTES, SUPPORTS
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import calibrated_probs, probs_matrix
from dissent.stance.llm_batch import BatchLLMStanceJudge
from dissent.stance.nli import NLIStanceClassifier

LABELS = [SUPPORTED, REFUTED, CONTESTED, NOT_ENOUGH_INFO]
K = VERDICT_TOP_K
TUNE_N, TEST_N = 150, 200
MASS_GRID = np.round(np.arange(0.0, K + 0.001, 0.1), 2)
CONFLICT_GRID = [None, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
SIDE_GRID = [0.25, 0.5, 1.0]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def enriched_sample(claims, n, seed):
    """All disputed claims plus a seeded random sample of the rest."""
    disputed = [c for c in claims if c.verdict == CONTESTED]
    others = [c for c in claims if c.verdict != CONTESTED]
    picked = random.Random(seed).sample(others, n - len(disputed))
    return disputed + picked, len(others) / len(picked)  # weight for reweighting precision


def predict(S, R, min_mass, conflict_t, min_side):
    out = np.where(S >= R, SUPPORTED, REFUTED).astype(object)
    if conflict_t is not None:
        total = S + R
        conflict = np.where(total > 0, 1 - np.abs(S - R) / np.where(total > 0, total, 1), 0.0)
        out[(conflict >= conflict_t) & (np.minimum(S, R) >= min_side)] = CONTESTED
    out[(S + R) < min_mass] = NOT_ENOUGH_INFO
    return list(out)


def retrieve(claims, dense):
    return [[ch.index_text for ch, _ in dense.search(c.text, k=K)] for c in claims]


def llm_masses(claims, passages, judge, label):
    S, R = np.zeros(len(claims)), np.zeros(len(claims))
    for i, (claim, ps) in enumerate(zip(claims, passages)):
        for r in judge.classify_claim(claim.text, ps):
            if r.label == SUPPORTS:
                S[i] += r.confidence
            elif r.label == REFUTES:
                R[i] += r.confidence
        if (i + 1) % 25 == 0:
            print(f"  Dissent {label}: {i + 1}/{len(claims)} ({judge.calls} calls, {judge.tokens} tokens this run)")
    return S, R


def nli_predictions(claims, passages, nli, params):
    pairs = [(c.text, p) for c, ps in zip(claims, passages) for p in ps]
    P = calibrated_probs(probs_matrix(nli.classify(pairs)), np.array(params["bias"])).reshape(len(claims), K, 3)
    return predict(P[:, :, 0].sum(1), P[:, :, 1].sum(1), params["min_mass"],
                   params["conflict_threshold"], params["min_side"])


def summarise(name, y, pred, weight):
    y, pred = np.asarray(y), np.asarray(pred)
    disputed = y == CONTESTED
    picks_side = np.isin(pred[disputed], [SUPPORTED, REFUTED]).astype(float)
    tp = int(np.sum((pred == CONTESTED) & disputed))
    fp = int(np.sum((pred == CONTESTED) & ~disputed))
    prec = tp / (tp + fp) if tp + fp else 0.0
    prec_nat = tp / (tp + fp * weight) if tp + fp else 0.0
    rec = tp / disputed.sum()
    f1 = macro_f1(y, pred)
    f1_lo, f1_hi = bootstrap_metric(y, pred, macro_f1)
    cw_lo, cw_hi = bootstrap_ci(picks_side)
    return {"name": name, "f1": f1, "f1_ci": (f1_lo, f1_hi), "picks_side": picks_side.mean(),
            "picks_side_ci": (cw_lo, cw_hi), "prec": prec, "prec_nat": prec_nat, "rec": rec}


def paired_picks_side_diff(y, pred_a, pred_b, n_resamples=1000, seed=42):
    """(a - b) in 'picks a side on disputed claims', resampling the same disputed claims."""
    y = np.asarray(y)
    idx_disputed = np.where(y == CONTESTED)[0]
    a = np.isin(np.asarray(pred_a)[idx_disputed], [SUPPORTED, REFUTED]).astype(float)
    b = np.isin(np.asarray(pred_b)[idx_disputed], [SUPPORTED, REFUTED]).astype(float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(a), size=len(a))
        diffs.append(a[idx].mean() - b[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi), len(a)


def main():
    docs, claims = load_climate_fever()
    tune_all, test_all = split_claims(claims)
    tune, _ = enriched_sample(tune_all, TUNE_N, SEED)
    test, weight = enriched_sample(test_all, TEST_N, SEED + 1)
    print(f"Tune subset: {len(tune)} claims, test subset: {len(test)} claims (77 disputed in each)")

    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_climatefever_{DENSE_MODEL.replace('/', '_')}.npz")
    cache = StanceCache(STANCE_CACHE)
    judge = BatchLLMStanceJudge(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
    baseline = SingleAnswerRAG(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
    nli = NLIStanceClassifier(NLI_MODEL, cache=cache)
    nli_params = json.load(open(RESULTS_DIR / "verdict_params_cf_nli.json"))

    pass_tu, pass_te = retrieve(tune, dense), retrieve(test, dense)

    # 1. Tune Dissent-LLM thresholds on the tune subset
    S_tu, R_tu = llm_masses(tune, pass_tu, judge, "tune")
    y_tu = [c.verdict for c in tune]
    best = (-1.0, None)
    for m in MASS_GRID:
        for c in CONFLICT_GRID:
            for side in (SIDE_GRID if c is not None else [0.0]):
                score = macro_f1(y_tu, predict(S_tu, R_tu, m, c, side))
                if score > best[0]:
                    best = (score, (float(m), c, side))
    tune_f1, (min_mass, conflict_t, min_side) = best
    print(f"Dissent-LLM chosen on tune: min_mass {min_mass}, conflict >= {conflict_t}, "
          f"min_side {min_side}  ->  tune macro-F1 {tune_f1:.3f}")
    with open(RESULTS_DIR / "verdict_params_cf_llm.json", "w") as f:
        json.dump({"min_mass": min_mass, "conflict_threshold": conflict_t, "min_side": min_side,
                   "top_k": K, "stance": f"llm_batch_{LLM_MODEL}", "fit_on": f"cf_tune_enriched{TUNE_N}"}, f, indent=2)

    # 2. Test: Dissent-LLM, baseline, and Dissent-NLI on the same 200 claims
    S_te, R_te = llm_masses(test, pass_te, judge, "test")
    dissent_llm = predict(S_te, R_te, min_mass, conflict_t, min_side)

    base = []
    for i, (claim, ps) in enumerate(zip(test, pass_te), start=1):
        base.append(baseline.answer(claim.text, ps))
        if i % 25 == 0:
            print(f"  baseline test: {i}/{len(test)} ({baseline.calls} calls, {baseline.tokens} tokens this run)")

    dissent_nli = nli_predictions(test, pass_te, nli, nli_params)
    y_te = [c.verdict for c in test]

    if judge.incomplete or baseline.incomplete:
        print(f"\nNot finished: {judge.incomplete + baseline.incomplete} malformed replies. Rerun to retry them.")
        return

    rows = [summarise("single-answer RAG", y_te, base, weight),
            summarise("Dissent (NLI stance)", y_te, dissent_nli, weight),
            summarise("Dissent (LLM stance)", y_te, dissent_llm, weight)]

    print(f"\nTEST subset: {len(test)} claims, 77 disputed (contested precision also shown at natural ~10% prevalence)")
    print(f"{'system':<22}{'picks a side on disputed':>26}{'contested P / P@10% / R':>28}{'4-class F1':>12}")
    for r in rows:
        lo, hi = r["picks_side_ci"]
        print(f"{r['name']:<22}{r['picks_side']:>9.1%}  [{lo:.0%}, {hi:.0%}]"
              f"{r['prec']:>13.2f} / {r['prec_nat']:.2f} / {r['rec']:.2f}{r['f1']:>12.3f}")

    # 3. Paired test: does Dissent-LLM pick a side on disputed claims less often than the baseline?
    d, d_lo, d_hi, n_disp = paired_picks_side_diff(y_te, base, dissent_llm)
    significant = d_lo > 0 or d_hi < 0
    print(f"\nBaseline minus Dissent-LLM, picks a side on disputed: {d:+.1%}  "
          f"95% CI [{d_lo:+.1%}, {d_hi:+.1%}]  ({'significant' if significant else 'not significant'})")

    for r, method in zip(rows, ["single_answer_rag", "dense_nli", "dense_llm_batch"]):
        n = len(test)
        lo, hi = r["picks_side_ci"]
        save_result("cf_llm", method, "climate_fever", "test_enriched200", "picks_side_on_disputed",
                    r["picks_side"], lo, hi, 77)
        save_result("cf_llm", method, "climate_fever", "test_enriched200", "contested_precision",
                    r["prec"], r["prec"], r["prec"], n)
        save_result("cf_llm", method, "climate_fever", "test_enriched200", "contested_precision_at_10pct",
                    r["prec_nat"], r["prec_nat"], r["prec_nat"], n)
        save_result("cf_llm", method, "climate_fever", "test_enriched200", "contested_recall",
                    r["rec"], r["rec"], r["rec"], n)
        save_result("cf_llm", method, "climate_fever", "test_enriched200", "macro_f1",
                    r["f1"], r["f1_ci"][0], r["f1_ci"][1], n)
    save_result("comparison", "baseline_minus_dissent_llm", "climate_fever", "test_enriched200",
                "picks_side_on_disputed_diff", d, d_lo, d_hi, n_disp)
    print("\nSaved to results/metrics.csv and results/verdict_params_cf_llm.json")


if __name__ == "__main__":
    main()