import numpy as np

from dissent.stance.calibrate import apply_bias


def test_zero_bias_is_argmax():
    P = np.array([[0.2, 0.1, 0.7], [0.6, 0.3, 0.1]])
    assert apply_bias(P, np.zeros(3)) == ["NEUTRAL", "SUPPORTS"]


def test_bias_can_flip_neutral_to_supports():
    P = np.array([[0.3, 0.1, 0.6]])
    assert apply_bias(P, np.array([1.0, 0.0, 0.0])) == ["SUPPORTS"]