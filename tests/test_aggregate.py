from dissent.verdict.aggregate import conflict_score, decide_verdict


def test_conflict_score():
    assert conflict_score(3.0, 0.0) == 0.0
    assert conflict_score(2.0, 2.0) == 1.0
    assert conflict_score(0.0, 0.0) == 0.0


def test_not_enough_info_below_min_mass():
    assert decide_verdict(0.2, 0.1, min_mass=1.0) == "NOT_ENOUGH_INFO"


def test_larger_mass_wins():
    assert decide_verdict(2.0, 0.5, min_mass=1.0) == "SUPPORTED"
    assert decide_verdict(0.5, 2.0, min_mass=1.0) == "REFUTED"


def test_contested_when_split():
    assert decide_verdict(1.5, 1.4, min_mass=1.0, conflict_threshold=0.8, min_side=1.0) == "CONTESTED"