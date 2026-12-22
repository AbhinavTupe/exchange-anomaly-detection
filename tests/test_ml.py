import numpy as np
import pytest

from eval import ml
from eval.metrics import runs


def test_rolling_alarms_adapts_to_level_shift():
    rng = np.random.default_rng(0)
    val = rng.normal(0, 1, 3000)
    test = np.concatenate([rng.normal(0, 1, 1000), rng.normal(4, 1, 3000)])  # permanent drift
    static = ml.static_alarms(val, test, 60)
    rolling = ml.rolling_alarms(val, test, 60, window=720)
    assert static[1500:].mean() > 0.9  # static threshold is in alarm after the drift
    assert rolling[2500:].mean() < 0.1  # rolling threshold adapts


def test_rolling_alarms_catches_spike():
    rng = np.random.default_rng(1)
    val, test = rng.normal(0, 1, 3000), rng.normal(0, 1, 2000)
    test[1000:1005] += 12
    assert ml.rolling_alarms(val, test, 60, window=720)[1000:1006].any()


def test_hit_rates_perfect_and_random():
    labels = np.zeros(100, dtype=int)
    labels[20:30] = 1
    ch = np.zeros((100, 6))
    ch[20:30, [1, 4]] = 5.0
    assert ml.hit_rates(ch, labels, [[1, 4]], 1.0) == [1.0]
    assert ml.hit_rates(ch, labels, [[0, 2]], 1.0) == [0.0]


def test_fusion_features_shape_and_scale_free():
    n = 400
    rng = np.random.default_rng(2)
    c = {"labels": np.zeros(n)}
    for d in ml.BASE:
        c[f"{d}/val"], c[f"{d}/test"] = rng.random(n), rng.random(n)
    f, nv = ml.fusion_features(c)
    assert nv == n and f.shape == (2 * n, 3 * len(ml.BASE) + 2)
    c2 = {k: v * 1000 for k, v in c.items()}
    c2["labels"] = c["labels"]
    assert np.allclose(f, ml.fusion_features(c2)[0], atol=1e-6)


def test_service_scores_and_explains(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    import pickle

    from fastapi.testclient import TestClient

    from eval.detectors import RobustZ
    from service import app as svc

    rng = np.random.default_rng(3)
    train = rng.normal(0, 1, (500, 4)).astype(np.float32)
    det = RobustZ(smooth=1).fit(train)
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps({"detector": det, "threshold": 6.0, "n_channels": 4, "machine": "t"}))
    monkeypatch.setattr(svc, "MODEL_PATH", path)
    monkeypatch.setattr(svc, "_bundle", None)
    x = rng.normal(0, 1, (30, 4))
    x[10:15, 2] += 30
    r = TestClient(svc.app).post("/score", json={"values": x.tolist(), "top_channels": 1})
    assert r.status_code == 200
    j = r.json()
    assert any(j["alarms"][10:15]) and j["top_channels"] == [2]
    assert TestClient(svc.app).post("/score", json={"values": [[1.0, 2.0]]}).status_code == 422
