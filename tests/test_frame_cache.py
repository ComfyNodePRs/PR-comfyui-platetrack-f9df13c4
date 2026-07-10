"""FrameCache: LRU behaviour, bounds, key coercion (pure stdlib, no ComfyUI)."""

from server.frame_cache import FrameCache


def test_put_get_roundtrip():
    c = FrameCache(max_shots=2)
    c.put("3", [b"a", b"b", b"c"])
    assert c.get("3", 0) == b"a"
    assert c.get("3", 2) == b"c"
    assert c.count("3") == 3


def test_int_and_str_keys_are_same_shot():
    c = FrameCache()
    c.put(3, [b"x"])
    assert c.get("3", 0) == b"x"  # route sees query strings


def test_out_of_range_and_missing():
    c = FrameCache()
    c.put("3", [b"x"])
    assert c.get("3", 1) is None
    assert c.get("3", -1) is None
    assert c.get("nope", 0) is None


def test_lru_evicts_oldest_shot():
    c = FrameCache(max_shots=2)
    c.put("1", [b"1"])
    c.put("2", [b"2"])
    c.get("1", 0)  # touch 1 -> 2 is now oldest
    c.put("3", [b"3"])
    assert c.get("2", 0) is None  # evicted
    assert c.get("1", 0) == b"1"
    assert c.get("3", 0) == b"3"


def test_reput_refreshes_frames():
    c = FrameCache()
    c.put("3", [b"old"])
    c.put("3", [b"new0", b"new1"])
    assert c.get("3", 0) == b"new0"
    assert c.count("3") == 2
