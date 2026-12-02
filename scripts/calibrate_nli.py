import json

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from dissent.config import CHUNK_OVERLAP, CHUNK_SIZE, NLI_MODEL, RESULTS_DIR, STANCE_CACHE
from dissent.data.scifact import load_claims, load_corpus
from dissent.evaluation.metrics import bootstrap_metric
from dissent.evaluation.results import save_result
from dissent.stance.base import STANCES
from dissent.stance.cache import StanceCache
from dissent.stance.calibrate import apply_bias, fit_bias, probs_matrix
from dissent.stance.nli import NLIStanceClassifier
from dissent.stance.pairs import build_stance_pairs


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=STANCES, average="macro", zero_division=0)


def classify(classifier, docs, split):
    pairs = build_stance_pairs(load_claims(split), docs, CHUNK_SIZE, CHUNK_OVERLAP)
    results = classifier.classify([(p.claim, p.passage) for p in pairs])  # cached: instant
    return [p.gold for p in pairs], probs_matrix(results)


def main():
    docs = load_corpus()
    classifier = NLIStanceClassifier(NLI_MODEL, cache=StanceCache(STANCE_CACHE))

    # 1. Fit on train only
    y_train, P_train = classify(classifier, docs, "train")
    bias, train_f1 = fit_bias(P_train, y_train, macro_f1)
    print(f"Learned bonus on train: SUPPORTS +{bias[0]:.2f}, REFUTES +{bias[1]:.2f}")
    print(f"Train macro-F1 after calibration: {train_f1:.3f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "nli_calibration.json", "w") as f:
        json.dump({"stances": STANCES, "bias": bias.tolist(), "fit_on": "train"}, f, indent=2)

    # 2. Apply once to dev
    y_dev, P_dev = classify(classifier, docs, "dev")
    y_pred = apply_bias(P_dev, bias)
    f1 = macro_f1(y_dev, y_pred)
    lo, hi = bootstrap_metric(y_dev, y_pred, macro_f1)

    print(f"\nDEV macro-F1: {f1:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   Accuracy: {accuracy_score(y_dev, y_pred):.3f}\n")
    print(classification_report(y_dev, y_pred, labels=STANCES, zero_division=0, digits=3))
    print("Confusion matrix (rows = gold, cols = predicted):", STANCES)
    print(confusion_matrix(y_dev, y_pred, labels=STANCES))

    save_result("stance", "nli_calibrated", "scifact", "dev", "macro_f1", f1, lo, hi, len(y_dev))
    save_result("stance", "nli_calibrated", "scifact", "dev", "llm_calls_per_1000", 0, 0, 0, len(y_dev))
    print("\nSaved to results/metrics.csv and results/nli_calibration.json")


if __name__ == "__main__":
    main()