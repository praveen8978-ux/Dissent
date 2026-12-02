from dissent.evaluation.metrics import recall_at_k, reciprocal_rank, unique_in_order


def test_recall():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_unique_in_order():
    assert unique_in_order(["a", "b", "a", "c"]) == ["a", "b", "c"]