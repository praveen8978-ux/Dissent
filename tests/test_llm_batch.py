from dissent.stance.llm_batch import parse_batch


def test_full_batch():
    text = '{"stances": [{"id": 1, "label": "SUPPORTS", "confidence": 0.9}, {"id": 2, "label": "NEUTRAL", "confidence": 0.6}]}'
    results, incomplete = parse_batch(text, 2)
    assert [r.label for r in results] == ["SUPPORTS", "NEUTRAL"]
    assert not incomplete


def test_missing_id_is_flagged():
    results, incomplete = parse_batch('{"stances": [{"id": 1, "label": "REFUTES", "confidence": 1}]}', 2)
    assert results[0].label == "REFUTES" and results[1].label == "NEUTRAL"
    assert incomplete


def test_garbage():
    results, incomplete = parse_batch("oops", 3)
    assert len(results) == 3 and incomplete