import numpy as np

from dissent.retrieval.diversify import diversify


def test_brings_in_missing_refute():
    probs = np.array([[0.9, 0.0, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]])
    assert diversify(probs, k=3, tau=0.5) == [0, 1, 3]


def test_does_not_evict_the_only_supporter():
    probs = np.array([[0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.1, 0.85, 0.05]])
    assert diversify(probs, k=2, tau=0.5) == [1, 2]


def test_no_change_when_nothing_qualifies():
    probs = np.array([[0.1, 0.1, 0.8]] * 4)
    assert diversify(probs, k=2, tau=0.5) == [0, 1]
    