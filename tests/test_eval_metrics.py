import numpy as np

import pytest

from eval.detectors import Autoencoder, ForecastResidual, IForest, RobustZ, SeasonalRobustZ
from eval.metrics import event_counts, summarize
from eval.protocol import calibrate_threshold, run_detector


def _arr(n, *spans):
    a = np.zeros(n, dtype=bool)
    for s, e in spans:
        a[s : e + 1] = True
    return a


def test_event_metrics_detection_delay_and_false_alarms():
    labels = _arr(200, (50, 69), (120, 129))
    alarms = _arr(200, (55, 56), (10, 11), (180, 181))  # hit #1 late; 2 false; miss #2
    c = event_counts(alarms, labels, step_seconds=60)
    assert (c.n_events, c.n_detected) == (2, 1)
    assert (c.n_true_alarms, c.n_false_alarms) == (1, 2)
    assert c.delays == [5.0]
    s = summarize(c, 60)
    assert s["event_recall"] == 0.5 and abs(s["event_precision"] - 1 / 3) < 1e-9
    assert abs(s["false_alarms_per_hour"] - 2 / (200 / 60)) < 1e-9


def test_alarm_gap_merging_counts_one_event():
    labels = _arr(100)
    alarms = _arr(100, (10, 10), (14, 14))  # gap of 3 <= merge_gap 5
    assert event_counts(alarms, labels, 60).n_alarms == 1


def test_no_point_adjustment_long_event_one_alarm_step_is_not_inflated():
    labels = _arr(100, (20, 60))
    alarms = _arr(100, (20, 20))
    s = summarize(event_counts(alarms, labels, 60), 60)
    assert s["event_recall"] == 1.0 and s["median_delay_min"] == 0.0
    # point-level recall would be 1/41; we never report it as event recall inflation
    assert event_counts(alarms, labels, 60).n_alarms == 1


def test_threshold_uses_only_validation_scores_and_respects_budget():
    rng = np.random.default_rng(0)
    val = rng.normal(size=3600)  # 1 hour at 1 s
    thr = calibrate_threshold(val, 1, fa_budget_per_hour=0.0)
    assert not (val > thr).any()
    thr2 = calibrate_threshold(val, 1, fa_budget_per_hour=5)
    assert (val > thr2).any()


def _synthetic(seed=0, n_train=3000, n_test=1500, ch=4):
    rng = np.random.default_rng(seed)
    f = lambda n, o: np.sin(2 * np.pi * (np.arange(n) + o) / 100)[:, None] + 0.1 * rng.normal(size=(n, ch))
    train, test = f(n_train, 0), f(n_test, n_train)
    labels = np.zeros(n_test, dtype=np.int8)
    test[600:640] += 3.0
    labels[600:640] = 1
    return train.astype(np.float32), test.astype(np.float32), labels


def test_detectors_find_obvious_shift():
    train, test, labels = _synthetic()
    for det in (RobustZ(), SeasonalRobustZ(period=100, half_width=2), IForest(n_estimators=30)):
        r = run_detector(det, train, test, labels, 60, fa_budget_per_hour=0.1)
        assert r.counts.n_detected == 1, det.name
        if det.name == "seasonal_robust_z":  # the others ignore the daily cycle
            assert r.counts.n_false_alarms <= 5, det.name


def test_forecast_residual_detects_shift_and_is_deterministic():
    train, test, labels = _synthetic()
    a = run_detector(ForecastResidual(period=100, n_estimators=30), train, test, labels, 60, 0.1)
    b = run_detector(ForecastResidual(period=100, n_estimators=30), train, test, labels, 60, 0.1)
    assert a.counts.n_detected == 1
    assert np.allclose(a.test_scores, b.test_scores)


def test_autoencoder_detects_shift():
    pytest.importorskip("torch")
    train, test, labels = _synthetic()
    r = run_detector(Autoencoder(epochs=8), train, test, labels, 60, 0.1)
    assert r.counts.n_detected == 1


def test_persistence_delays_alarm_and_drops_short_runs():
    from eval.metrics import apply_persistence

    m = np.zeros(30, dtype=bool)
    m[5:7] = True      # run of 2: dropped for m=3
    m[10:20] = True    # run of 10: alarm starts at its 3rd step
    out = apply_persistence(m, 3)
    assert not out[5:7].any() and not out[10:12].any() and out[12:20].all() and out.sum() == 8
    assert (apply_persistence(m, 1) == m).all()


def test_aggregate_top_k_between_mean_and_max():
    from eval.detectors import aggregate

    ch = np.array([[1.0, 2.0, 9.0, 4.0]])
    assert aggregate(ch, "max", smooth=1)[0] == 9.0
    assert aggregate(ch, "top", 2, 1)[0] == 6.5
    assert aggregate(ch, "mean", smooth=1)[0] == 4.0
    assert aggregate(ch, "top", 10, 1)[0] == 4.0  # k clipped to the channel count
