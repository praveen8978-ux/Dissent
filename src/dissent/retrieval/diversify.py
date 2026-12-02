import numpy as np


def _slot_to_replace(top: list[int], probs: np.ndarray, tau: float) -> int | None:
    """Lowest-ranked slot whose passage is not the only carrier of a stance in the top-k."""
    for slot in reversed(range(len(top))):
        i = top[slot]
        sole_carrier = any(
            probs[i, c] >= tau and sum(probs[j, c] >= tau for j in top) == 1
            for c in (0, 1)  # SUPPORTS, REFUTES
        )
        if not sole_carrier:
            return slot
    return None


def diversify(probs: np.ndarray, k: int, tau: float) -> list[int]:
    """
    probs: (pool, 3) stance probabilities [SUPPORTS, REFUTES, NEUTRAL] for a ranked pool.
    Returns pool indices (in rank order) of the final top-k, making sure each stance
    that appears confidently anywhere in the pool is represented.
    """
    n = len(probs)
    top = list(range(min(k, n)))
    for col in (0, 1):
        if any(probs[i, col] >= tau for i in top):
            continue
        outside = [i for i in range(n) if i not in top and probs[i, col] >= tau]
        if not outside:
            continue
        best = max(outside, key=lambda i: probs[i, col])
        slot = _slot_to_replace(top, probs, tau)
        if slot is not None:
            top[slot] = best
    return sorted(top)
    