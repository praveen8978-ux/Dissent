import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from dissent.baseline.rag import SingleAnswerRAG
from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DENSE_MODEL, INDEX_DIR, LLM_MIN_INTERVAL, LLM_MODEL,
    RESULTS_DIR, STANCE_CACHE, VERDICT_TOP_K,
)
from dissent.data.labels import NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric, paired_bootstrap_diff
from dissent.evaluation.results import save_result
from dissent.retrieval.chunking import chunk_corpus
from dissent.retrieval.dense import DenseRetriever
from dissent.stance.base import REFUTES, SUPPORTS
from dissent.stance.cache import StanceCache
from dissent.stance.llm_batch import BatchLLMStanceJudge

LABELS = [SUPPORTED, REFUTED, NOT_ENOUGH_INFO]
DEFINITE = {SUPPORTED, REFUTED}


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def confidently_wrong(y_true, y_pred) -> float:
    """Share of claims where the system gives a definite verdict and it is wrong."""
    return float(np.mean([(p in DEFINITE) and (p != t) for t, p in zip(y_true, y_pred)]))


def main():
    docs = load_corpus()
    chunks = chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    dense = DenseRetriever(chunks, DENSE_MODEL,
                           cache_path=INDEX_DIR / f"dense_{DENSE_MODEL.replace('/', '_')}.npz")
    cache = StanceCache(STANCE_CACHE)
    baseline = SingleAnswerRAG(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
    judge = BatchLLMStanceJudge(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
    min_mass = json.load(open(RESULTS_DIR / "verdict_params_llm.json"))["min_mass"]

    dev = load_claims("dev")
    y = [c.verdict for c in dev]
    base_pred, dissent_pred = [], []
    for i, claim in enumerate(dev, start=1):
        passages = [chunk.index_text for chunk, _ in dense.search(claim.text, k=VERDICT_TOP_K)]
        base_pred.append(baseline.answer(claim.text, passages))

        stances = judge.classify_claim(claim.text, passages)  # cached from Stage 3b
        S = sum(r.confidence for r in stances if r.label == SUPPORTS)
        R = sum(r.confidence for r in stances if r.label == REFUTES)
        dissent_pred.append(NOT_ENOUGH_INFO if S + R < min_mass else (SUPPORTED if S >= R else REFUTED))

        if i % 25 == 0:
            print(f"  {i}/{len(dev)} claims ({baseline.calls} baseline calls, {baseline.tokens} tokens this run)")

    # Overall comparison
    print(f"\n{'system':<22}{'macro-F1':>10}{'95% CI':>18}{'accuracy':>10}{'conf. wrong':>13}")
    rows = {}
    for name, pred in [("single-answer RAG", base_pred), ("Dissent (LLM stance)", dissent_pred)]:
        f1 = macro_f1(y, pred)
        lo, hi = bootstrap_metric(y, pred, macro_f1)
        rows[name] = (f1, lo, hi, accuracy_score(y, pred), confidently_wrong(y, pred))
        print(f"{name:<22}{f1:>10.3f}   [{lo:.3f}, {hi:.3f}]{rows[name][3]:>10.3f}{rows[name][4]:>12.1%}")

    diff, d_lo, d_hi = paired_bootstrap_diff(y, dissent_pred, base_pred, macro_f1)
    significant = d_lo > 0 or d_hi < 0
    print(f"\nDissent minus baseline, macro-F1: {diff:+.3f}  95% CI [{d_lo:+.3f}, {d_hi:+.3f}]"
          f"  ({'significant' if significant else 'not significant'})")

    # Definite verdicts on NOT-ENOUGH-INFO claims (answering when evidence is insufficient)
    nei = [i for i, t in enumerate(y) if t == NOT_ENOUGH_INFO]
    for name, pred in [("single-answer RAG", base_pred), ("Dissent", dissent_pred)]:
        rate = np.mean([pred[i] in DEFINITE for i in nei])
        print(f"{name}: gives a definite verdict on {rate:.0%} of NOT-ENOUGH-INFO claims")

    base_def = np.array([base_pred[i] in DEFINITE for i in nei], dtype=float)
    dis_def = np.array([dissent_pred[i] in DEFINITE for i in nei], dtype=float)
    rng = np.random.default_rng(42)
    nei_diffs = []
    for _ in range(1000):
        idx = rng.integers(0, len(nei), size=len(nei))
        nei_diffs.append(base_def[idx].mean() - dis_def[idx].mean())
    nei_diff = base_def.mean() - dis_def.mean()
    nei_lo, nei_hi = np.percentile(nei_diffs, [2.5, 97.5])
    nei_sig = nei_lo > 0 or nei_hi < 0
    print(f"Baseline minus Dissent, definite verdicts on NEI claims: {nei_diff:+.1%}  "
          f"95% CI [{nei_lo:+.1%}, {nei_hi:+.1%}]  ({'significant' if nei_sig else 'not significant'})")

    print("\nBaseline confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(y, base_pred, labels=LABELS))

    if judge.calls:
        print(f"\nWARNING: Dissent made {judge.calls} new API calls (expected 0, all cached).")
    if baseline.incomplete:
        print(f"\nNot saved: {baseline.incomplete} baseline replies were malformed. Rerun to retry them.")
        return

    f1, lo, hi, acc, cw = rows["single-answer RAG"]
    save_result("baseline", "single_answer_rag", "scifact", "dev", "macro_f1", f1, lo, hi, len(dev))
    save_result("baseline", "single_answer_rag", "scifact", "dev", "accuracy", acc, acc, acc, len(dev))
    save_result("baseline", "single_answer_rag", "scifact", "dev", "confidently_wrong_rate", cw, cw, cw, len(dev))
    cw_d = rows["Dissent (LLM stance)"][4]
    save_result("verdict", "dense_llm_batch", "scifact", "dev", "confidently_wrong_rate", cw_d, cw_d, cw_d, len(dev))
    save_result("comparison", "dissent_minus_baseline", "scifact", "dev", "macro_f1_diff", diff, d_lo, d_hi, len(dev))
    save_result("comparison", "baseline_minus_dissent", "scifact", "dev", "definite_on_nei_diff",
                float(nei_diff), float(nei_lo), float(nei_hi), len(nei))
    print("\nSaved to results/metrics.csv")


if __name__ == "__main__":
    main()