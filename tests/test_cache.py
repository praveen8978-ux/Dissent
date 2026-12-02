from dissent.stance.cache import StanceCache


def test_cache_roundtrip(tmp_path):
    cache = StanceCache(tmp_path / "c.sqlite")
    key = StanceCache.key("m", "claim", "passage")
    assert cache.get(key) is None
    cache.put_many({key: {"label": "SUPPORTS", "confidence": 0.9}})
    assert cache.get(key)["label"] == "SUPPORTS"


def test_key_depends_on_model():
    assert StanceCache.key("a", "c", "p") != StanceCache.key("b", "c", "p")