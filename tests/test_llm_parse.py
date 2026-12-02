from dissent.stance.llm_judge import parse_response


def test_valid_json():
    r = parse_response('{"label": "REFUTES", "confidence": 0.8, "reason": "x"}')
    assert r.label == "REFUTES" and r.confidence == 0.8


def test_singular_label_is_accepted():
    assert parse_response('{"label": "support", "confidence": 1}').label == "SUPPORTS"


def test_garbage_falls_back_to_neutral():
    r = parse_response("not json")
    assert r.label == "NEUTRAL" and r.reason == "parse_error"


def test_confidence_is_clamped():
    assert parse_response('{"label": "NEUTRAL", "confidence": 7}').confidence == 1.0