import json

import numpy as np
import pytest

from faceauth.templates import TemplateError, TemplateStore


def _vec(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def test_roundtrip_and_reopen(tmp_path):
    path = tmp_path / "t.json"
    store = TemplateStore(path, "correct horse")
    store.enroll("alice", _vec(1))
    reopened = TemplateStore(path, "correct horse")
    assert reopened.users() == ["alice"]
    np.testing.assert_allclose(reopened.templates("alice")[0], _vec(1))


def test_nothing_readable_on_disk(tmp_path):
    path = tmp_path / "t.json"
    store = TemplateStore(path, "pw")
    vec = _vec(2)
    store.enroll("alice", vec)
    raw = path.read_bytes()
    assert vec.tobytes() not in raw
    assert "0." not in json.loads(raw)["users"]["alice"][0]["ct"]


def test_wrong_passphrase_rejected(tmp_path):
    path = tmp_path / "t.json"
    TemplateStore(path, "right").enroll("alice", _vec(3))
    with pytest.raises(TemplateError):
        TemplateStore(path, "wrong")


def test_swapped_record_fails_authentication(tmp_path):
    path = tmp_path / "t.json"
    store = TemplateStore(path, "pw")
    store.enroll("alice", _vec(4))
    store.enroll("mallory", _vec(5))
    data = json.loads(path.read_text())
    data["users"]["alice"] = data["users"]["mallory"]  # attacker copies own template
    path.write_text(json.dumps(data))
    with pytest.raises(TemplateError):
        TemplateStore(path, "pw").templates("alice")


def test_identify_ranks_correct_user_first(tmp_path):
    store = TemplateStore(tmp_path / "t.json", "pw")
    for i, name in enumerate(["alice", "bob", "carol"]):
        store.enroll(name, _vec(10 + i))
    probe = _vec(11) + 0.1 * _vec(99)
    ranking = store.identify(probe)
    assert ranking[0][0] == "bob"


def test_sample_cap(tmp_path):
    store = TemplateStore(tmp_path / "t.json", "pw")
    for i in range(8):
        count = store.enroll("alice", _vec(i), max_samples=5)
    assert count == 5
    np.testing.assert_allclose(store.templates("alice")[-1], _vec(7))
