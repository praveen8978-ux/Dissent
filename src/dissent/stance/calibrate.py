import json

import numpy as np

from dissent.stance.base import STANCES


def probs_matrix(results) -> np.ndarray:
    """One row per pair, columns in STANCES order: SUPPORTS, REFUTES, NEUTRAL."""
    return np.array([[r.probs[s] for s in STANCES] for r in results])


def apply_bias(P: np.ndarray, bias: np.ndarray) -> list[str]:
    """Add a bonus to each class's log-probability, then pick the highest."""
    scores = np.log(P + 1e-12) + bias
    return [STANCES[i] for i in scores.argmax(axis=1)]


def fit_bias(P: np.ndarray, y_true: list[str], metric_fn, grid=None):
    """Try every (SUPPORTS bonus, REFUTES bonus) pair; keep the one with the best metric."""
    if grid is None:
        grid = np.arange(0.0, 12.01, 0.25)
    best_score, best_bias = -1.0, np.zeros(3)
    for b_sup in grid:
        for b_ref in grid:
            bias = np.array([b_sup, b_ref, 0.0])  # NEUTRAL stays at 0
            score = metric_fn(y_true, apply_bias(P, bias))
            if score > best_score:
                best_score, best_bias = score, bias
    return best_bias, best_score


def calibrated_probs(P: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Probabilities after applying the learned bonus (rows still sum to 1)."""
    scores = np.log(P + 1e-12) + bias
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def load_bias(path) -> np.ndarray:
    with open(path) as f:
        data = json.load(f)
    if data["stances"] != STANCES:
        raise ValueError("Calibration file uses a different label order")
    return np.array(data["bias"])