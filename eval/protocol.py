"""Leakage-free protocol shared by every detector and dataset.

1. ``train`` (assumed normal) is split in time: first ``1 - val_frac`` fits the
   detector, the last ``val_frac`` is validation.
2. The alarm threshold is calibrated on validation scores ONLY, as the smallest
   threshold whose validation false-alarm rate is <= ``fa_budget_per_hour``.
3. The held-out test period is scored exactly once with that frozen threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detectors import Detector
from .metrics import EventCounts, event_counts, merge_runs, runs

MERGE_GAP = 5


def calibrate_threshold(
    val_scores: np.ndarray, step_seconds: int, fa_budget_per_hour: float
) -> float:
    hours = len(val_scores) * step_seconds / 3600.0
    max_alarms = int(np.floor(fa_budget_per_hour * hours))
    cands = np.unique(val_scores)
    # alarm-event count is non-increasing in the threshold -> binary search
    lo, hi = 0, len(cands) - 1
    best = float(cands[-1])
    while lo <= hi:
        mid = (lo + hi) // 2
        n = len(merge_runs(runs(val_scores > cands[mid]), MERGE_GAP))
        if n <= max_alarms:
            best, hi = float(cands[mid]), mid - 1
        else:
            lo = mid + 1
    return best


@dataclass
class RunResult:
    counts: EventCounts
    threshold: float
    test_scores: np.ndarray
    alarms: np.ndarray


def run_detector(
    det: Detector,
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    step_seconds: int,
    fa_budget_per_hour: float = 0.2,
    val_frac: float = 0.2,
) -> RunResult:
    cut = int(len(train) * (1 - val_frac))
    fit, val = train[:cut], train[cut:]
    det.fit(fit, offset=0)
    thr = calibrate_threshold(det.score(val, offset=cut), step_seconds, fa_budget_per_hour)
    scores = det.score(test, offset=len(train))  # test follows train in time
    alarms = scores > thr
    counts = event_counts(alarms, labels, step_seconds, MERGE_GAP)
    return RunResult(counts, thr, scores, alarms)
