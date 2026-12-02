import argparse
import random
import time
from collections import Counter

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from dissent.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, LLM_MIN_INTERVAL, LLM_MODEL, NLI_MODEL, SEED, STANCE_CACHE,
)
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.stance.base import STANCES
from dissent.stance.cache import StanceCache
from dissent.stance.pairs import build_stance_pairs


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=STANCES, average="macro", zero_division=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="nli", choices=["nli", "llm"])
    parser.add_argument("--split", default="train", choices=["train", "dev"])
    parser.add_argument("--limit", type=int, default=None, help="first N pairs (smoke test, not saved)")
    parser.add_argument("--sample", type=int, default=None, help="fixed random subset of N pairs (saved)")
    args = parser.parse_args()

    docs = load_corpus()
    pairs = build_stance_pairs(load_claims(args.split), docs, CHUNK_SIZE, CHUNK_OVERLAP)
    if args.sample:
        pairs = random.Random(SEED).sample(pairs, min(args.sample, len(pairs)))
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"{len(pairs)} stance pairs ({args.split}): {dict(Counter(p.gold for p in pairs))}")

    cache = StanceCache(STANCE_CACHE)
    if args.method == "nli":
        from dissent.stance.nli import NLIStanceClassifier
        classifier = NLIStanceClassifier(NLI_MODEL, cache=cache)
        method_name, calls_per_1000 = "nli_deberta_base", 0
    else:
        from dissent.stance.llm_judge import LLMStanceJudge
        classifier = LLMStanceJudge(LLM_MODEL, cache=cache, min_interval=LLM_MIN_INTERVAL)
        method_name, calls_per_1000 = f"llm_{LLM_MODEL}", 1000

    t0 = time.time()
    results = classifier.classify([(p.claim, p.passage) for p in pairs])
    print(f"Classified in {time.time() - t0:.1f}s")

    y_true = [p.gold for p in pairs]
    y_pred = [r.label for r in results]
    parse_errors = sum(r.reason == "parse_error" for r in results)

    f1 = macro_f1(y_true, y_pred)
    lo, hi = bootstrap_metric(y_true, y_pred, macro_f1)
    print(f"\nMacro-F1: {f1:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   "
          f"Accuracy: {accuracy_score(y_true, y_pred):.3f}   Parse errors: {parse_errors}\n")
    print(classification_report(y_true, y_pred, labels=STANCES, zero_division=0, digits=3))
    print("Confusion matrix (rows = gold, cols = predicted):", STANCES)
    print(confusion_matrix(y_true, y_pred, labels=STANCES))

    if args.limit is None:
        split_name = f"{args.split}_sample{args.sample}" if args.sample else args.split
        save_result("stance", method_name, "scifact", split_name, "macro_f1", f1, lo, hi, len(pairs))
        save_result("stance", method_name, "scifact", split_name, "llm_calls_per_1000",
                    calls_per_1000, calls_per_1000, calls_per_1000, len(pairs))
        print("\nSaved to results/metrics.csv")
    else:
        print("\n(--limit run: not saved)")


if __name__ == "__main__":
    main()