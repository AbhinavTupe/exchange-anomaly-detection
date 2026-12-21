import numpy as np
import pandas as pd

from eval.analysis import ABLATION, tag_records
from eval.datasets.nab import build_series
from eval.datasets.smd import parse_interpretation
from eval.detectors import IForest
from eval.metrics import event_records


def test_parse_interpretation_counts_channels_per_event():
    text = "15849-16368:1,9,10\n16963-17517:1,2,3,4,5,6\n"
    assert parse_interpretation(text) == [3, 6]


def _nab_df(n=1000):
    ts = pd.date_range("2014-01-01", periods=n, freq="5min")
    return pd.DataFrame({"timestamp": ts.astype(str), "value": np.arange(n, dtype=float)})


def test_nab_split_is_chronological_labels_only_in_test_and_train_is_cleaned():
    df = _nab_df()
    df.loc[100:120, "value"] = 1e6  # anomaly inside the train period, labeled
    w = [[str(df.timestamp[100]), str(df.timestamp[120])], [str(df.timestamp[700]), str(df.timestamp[720])]]
    s = build_series("x", df, w, train_frac=0.4)
    assert len(s.train) == 400 and len(s.test) == 600 and s.train.max() < 1e5  # spike interpolated away
    assert s.labels.sum() == 21 and s.labels[700 - 400] == 1  # only the test-period window labels the test
    assert s.step_seconds == 300 and s.period == 288


def test_event_records_and_tagging():
    labels = np.zeros(100, dtype=int)
    labels[10:15] = 1
    labels[50:90] = 1
    alarms = np.zeros(100, dtype=bool)
    alarms[52] = True
    recs = tag_records(event_records(alarms, labels), 60, [2, 8])
    assert [r["detected"] for r in recs] == [False, True]
    assert recs[1]["delay_min"] == 2.0
    assert recs[0]["duration_bin"].startswith("short") and recs[1]["duration_bin"].startswith("medium")
    assert recs[0]["breadth_bin"].startswith("narrow") and recs[1]["breadth_bin"].startswith("broad")


def test_iforest_feature_flags_change_feature_width():
    x = np.random.default_rng(0).normal(size=(200, 3)).astype(np.float32)
    widths = {n: IForest(**kw)._features(x, 0).shape[1] for n, kw in ABLATION.items()}
    assert widths["raw only"] == 3
    assert widths["+ rolling mean"] == 6 and widths["+ lags (t-1, t-5)"] == 9
    assert widths["+ time of day"] == 5
    assert widths["all features"] == 3 * 5 + 2


def test_single_channel_event_is_narrow():
    recs = tag_records(event_records(np.zeros(10, dtype=bool), np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0])), 60, [1])
    assert recs[0]["breadth_bin"].startswith("narrow")
