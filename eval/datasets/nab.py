"""Numenta Anomaly Benchmark (NAB), AWS CloudWatch server-metric series.

NAB has no separate normal training period, so the split is chronological:
the first ``train_frac`` of each series is the training period (fit + validation
inside the protocol) and the rest is the held-out test. Labeled anomaly windows
that fall inside the training period are removed from it by linear
interpolation: labels are used only to clean training data, never for scoring or
threshold choice. Test labels are the NAB combined anomaly windows (point label
1 inside a window); each window is one event.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Series, download

BASE_URL = "https://raw.githubusercontent.com/numenta/NAB/master"
GROUP = "realAWSCloudwatch"
STEP_SECONDS = 300
PERIOD = 288  # 5-minute samples per day
DEFAULT_CACHE = Path("data") / "nab"


def _windows(cache: Path) -> dict:
    path = cache / "combined_windows.json"
    if not path.exists():
        download(f"{BASE_URL}/labels/combined_windows.json", path)
    return json.loads(path.read_text())


def list_series(cache: Path | str = DEFAULT_CACHE) -> list[str]:
    return sorted(k for k in _windows(Path(cache)) if k.startswith(GROUP + "/"))


def build_series(name: str, df: pd.DataFrame, windows: list[list[str]], train_frac: float = 0.4) -> Series:
    ts = pd.to_datetime(df["timestamp"])
    values = df["value"].to_numpy(dtype=np.float64)
    point = np.zeros(len(df), dtype=np.int8)
    for start, end in windows:
        point[((ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))).to_numpy()] = 1
    n_train = int(len(df) * train_frac)
    train = values[:n_train].copy()
    bad = point[:n_train].astype(bool)
    if bad.any() and (~bad).any():
        idx = np.arange(n_train)
        train[bad] = np.interp(idx[bad], idx[~bad], train[~bad])
    return Series(
        name=name,
        train=train[:, None].astype(np.float32),
        test=values[n_train:, None].astype(np.float32),
        labels=point[n_train:],
        step_seconds=STEP_SECONDS,
        period=PERIOD,
    )


def load_series(name: str, cache: Path | str = DEFAULT_CACHE, train_frac: float = 0.4) -> Series:
    cache = Path(cache)
    path = cache / name
    if not path.exists():
        download(f"{BASE_URL}/data/{name}", path)
    return build_series(name, pd.read_csv(path), _windows(cache)[name], train_frac)
