from dissent.data.labels import scifact_verdict


def test_verdicts():
    assert scifact_verdict({}) == "NOT_ENOUGH_INFO"
    assert scifact_verdict({"1": "SUPPORT"}) == "SUPPORTED"
    assert scifact_verdict({"1": "CONTRADICT"}) == "REFUTED"
    assert scifact_verdict({"1": "SUPPORT", "2": "CONTRADICT"}) == "CONTESTED"