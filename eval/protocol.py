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
from .metrics import EventCounts, apply_persistence, event_counts, merge_runs, runs

MERGE_GAP = 5


def calibrate_threshold(
    val_scores: np.ndarray, step_seconds: int, fa_budget_per_hour: float, persist: int = 1
) -> float:
    hours = len(val_scores) * step_seconds / 3600.0
    max_alarms = int(np.floor(fa_budget_per_hour * hours))
    cands = np.unique(val_scores)
    # alarm-event count is non-increasing in the threshold -> binary search
    lo, hi = 0, len(cands) - 1
    best = float(cands[-1])
    while lo <= hi:
        mid = (lo + hi) // 2
        n = len(merge_runs(runs(apply_persistence(val_scores > cands[mid], persist)), MERGE_GAP))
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


def score_split(det: Detector, train: np.ndarray, test: np.ndarray, val_frac: float = 0.2):
    """Fit on the early train period; return (validation scores, test scores)."""
    cut = int(len(train) * (1 - val_frac))
    det.fit(train[:cut], offset=0)
    val_scores = det.score(train[cut:], offset=cut)
    test_scores = det.score(test, offset=len(train))  # test follows train in time
    return val_scores, test_scores


def evaluate_scores(val_scores, test_scores, labels, step_seconds, fa_budget_per_hour) -> RunResult:
    """Threshold from validation scores only; apply once to the test scores."""
    thr = calibrate_threshold(val_scores, step_seconds, fa_budget_per_hour)
    alarms = test_scores > thr
    return RunResult(event_counts(alarms, labels, step_seconds, MERGE_GAP), thr, test_scores, alarms)


def run_detector(
    det: Detector,
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    step_seconds: int,
    fa_budget_per_hour: float = 0.2,
    val_frac: float = 0.2,
) -> RunResult:
    val, tst = score_split(det, train, test, val_frac)
    return evaluate_scores(val, tst, labels, step_seconds, fa_budget_per_hour)
