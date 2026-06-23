from dexcharge.v20_episode import stable_hash


def test_stable_hash_is_repeatable():
    payload = {"state": ["A", "B"], "command": [1.0, 2.0]}
    assert stable_hash(payload) == stable_hash(payload)
