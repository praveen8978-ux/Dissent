from dissent.data.labels import CONTESTED, NOT_ENOUGH_INFO, REFUTED, SUPPORTED


def conflict_score(S: float, R: float) -> float:
    """0 = evidence is one-sided, 1 = evenly split."""
    total = S + R
    return 0.0 if total == 0 else 1.0 - abs(S - R) / total


def decide_verdict(S: float, R: float, min_mass: float,
                   conflict_threshold: float | None = None, min_side: float = 0.0) -> str:
    if S + R < min_mass:
        return NOT_ENOUGH_INFO
    if (conflict_threshold is not None
            and conflict_score(S, R) >= conflict_threshold
            and min(S, R) >= min_side):
        return CONTESTED
    return SUPPORTED if S >= R else REFUTED