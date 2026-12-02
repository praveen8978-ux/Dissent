import numpy as np

from dissent.baseline.rag import parse_answer
from dissent.evaluation.metrics import paired_bootstrap_diff

def test_parse_answer():
    assert parse_answer('{"answer": "YES"}') == "SUPPORTED"
    assert parse_answer('{"answer": "no"}') == "REFUTED"
    assert parse_answer('{"answer": "UNSURE"}') == "NOT_ENOUGH_INFO"

def test_parse_answer_bad():
    assert parse_answer("nope") is None
    assert parse_answer('{"answer": "MAYBE"}') is None
6
def test_paired_diff_identical_is_zero():
    acc = lambda t, p: float(np.mean(t == p))
    d, lo, hi = paired_bootstrap_diff(["A", "B", "A"], ["A", "B", "B"], ["A", "B", "B"], acc)
    assert d == 0 and lo == 0 and hi == 0