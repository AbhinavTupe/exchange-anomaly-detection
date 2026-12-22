"""Event-based metrics. Deliberately no point-adjusted F1.

Definitions (one step = one sample; ``step_seconds`` converts to time):
* Labeled event: a maximal run of label==1.
* Alarm event: a maximal run of alarms; alarm runs separated by <= ``merge_gap``
  quiet steps are merged.
* A labeled event is *detected* if any alarm event overlaps it.
* An alarm event is a *true alarm* if it overlaps a labeled event, otherwise a
  *false alarm*.
* Detection delay: steps from labeled-event start to the first alarm step inside
  it, for detected events only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    padded = np.concatenate(([False], m, [False])).astype(np.int8)
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def apply_persistence(mask: np.ndarray, m: int) -> np.ndarray:
    """Alarm only after ``m`` consecutive exceedances; the alarm starts at the m-th step of a run."""
    if m <= 1:
        return np.asarray(mask, dtype=bool)
    out = np.zeros(len(mask), dtype=bool)
    for s, e in runs(mask):
        if e - s + 1 >= m:
            out[s + m - 1 : e + 1] = True
    return out


def merge_runs(events: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for s, e in events:
        if merged and s - merged[-1][1] - 1 <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


@dataclass
class EventCounts:
    n_events: int = 0
    n_detected: int = 0
    n_alarms: int = 0
    n_true_alarms: int = 0
    n_false_alarms: int = 0
    hours: float = 0.0
    n_alarm_steps: int = 0
    n_steps: int = 0
    delays: list[float] = field(default_factory=list)  # in steps

    def __iadd__(self, o: "EventCounts") -> "EventCounts":
        self.n_events += o.n_events
        self.n_detected += o.n_detected
        self.n_alarms += o.n_alarms
        self.n_true_alarms += o.n_true_alarms
        self.n_false_alarms += o.n_false_alarms
        self.hours += o.hours
        self.n_alarm_steps += o.n_alarm_steps
        self.n_steps += o.n_steps
        self.delays += o.delays
        return self


def event_counts(
    alarms: np.ndarray, labels: np.ndarray, step_seconds: int, merge_gap: int = 5
) -> EventCounts:
    alarms = np.asarray(alarms, dtype=bool)
    labels = np.asarray(labels).astype(bool)
    if alarms.shape != labels.shape:
        raise ValueError("alarms and labels must have the same shape")
    truth = runs(labels)
    alarm_events = merge_runs(runs(alarms), merge_gap)
    c = EventCounts(
        n_events=len(truth),
        n_alarms=len(alarm_events),
        hours=len(labels) * step_seconds / 3600.0,
        n_alarm_steps=int(alarms.sum()),
        n_steps=len(alarms),
    )
    for ts, te in truth:
        hit = np.flatnonzero(alarms[ts : te + 1])
        if hit.size:
            c.n_detected += 1
            c.delays.append(float(hit[0]))
    for a_s, a_e in alarm_events:
        if labels[a_s : a_e + 1].any():
            c.n_true_alarms += 1
        else:
            c.n_false_alarms += 1
    return c


def event_records(alarms: np.ndarray, labels: np.ndarray) -> list[dict]:
    """One record per labeled event: span, whether detected, delay in steps."""
    alarms = np.asarray(alarms, dtype=bool)
    out = []
    for ts, te in runs(np.asarray(labels).astype(bool)):
        hit = np.flatnonzero(alarms[ts : te + 1])
        out.append({"start": ts, "end": te, "length": te - ts + 1,
                    "detected": bool(hit.size), "delay_steps": float(hit[0]) if hit.size else None})
    return out


def summarize(c: EventCounts, step_seconds: int) -> dict[str, float | int | None]:
    p = c.n_true_alarms / c.n_alarms if c.n_alarms else None
    r = c.n_detected / c.n_events if c.n_events else None
    f1 = (2 * p * r / (p + r)) if p and r else (0.0 if p is not None and r is not None else None)
    delay_min = [d * step_seconds / 60.0 for d in c.delays]
    return {
        "events": c.n_events,
        "detected": c.n_detected,
        "alarms": c.n_alarms,
        "event_precision": p,
        "event_recall": r,
        "event_f1": f1,
        "false_alarms_per_hour": c.n_false_alarms / c.hours if c.hours else None,
        "alarm_time_fraction": c.n_alarm_steps / c.n_steps if c.n_steps else None,
        "median_delay_min": float(np.median(delay_min)) if delay_min else None,
        "mean_delay_min": float(np.mean(delay_min)) if delay_min else None,
    }
