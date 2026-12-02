from typing import Iterable

import numpy as np


def unique_in_order(items: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        raise ValueError("gold set is empty")
    return len(set(ranked[:k]) & gold) / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, item in enumerate(ranked, start=1):
        if item in gold:
            return 1.0 / i
    return 0.0


def bootstrap_ci(values, n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def bootstrap_metric(y_true, y_pred, metric_fn, n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        values.append(metric_fn(y_true[idx], y_pred[idx]))
    return float(np.percentile(values, 100 * alpha / 2)), float(np.percentile(values, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric_fn, n_resamples: int = 1000,
                          seed: int = 42, alpha: float = 0.05):
    """Returns (metric(a) - metric(b), CI low, CI high), resampling the same claims for both."""
    y, a, b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y), size=len(y))
        diffs.append(metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx]))
    point = metric_fn(y, a) - metric_fn(y, b)
    return (float(point),
            float(np.percentile(diffs, 100 * alpha / 2)),
            float(np.percentile(diffs, 100 * (1 - alpha / 2))))