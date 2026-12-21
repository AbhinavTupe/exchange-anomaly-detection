"""Error analysis, operating curves and feature ablation helpers."""
from __future__ import annotations

import numpy as np

from .metrics import EventCounts, event_records, summarize

BUDGETS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]  # validation false alarms per hour
MAIN_BUDGET = 0.2
DURATION_BINS = [("short (<=10 min)", 0, 10), ("medium (11-60 min)", 10, 60), ("long (>60 min)", 60, 10**9)]
BREADTH_BINS = [("narrow (1-3 channels)", 0, 3), ("broad (4+ channels)", 3, 10**9)]


def tag_records(records: list[dict], step_seconds: int, event_dims: list[int] | None) -> list[dict]:
    for i, r in enumerate(records):
        minutes = r["length"] * step_seconds / 60.0
        r["duration_bin"] = next(n for n, lo, hi in DURATION_BINS if lo < minutes <= hi)
        r["breadth_bin"] = None
        if event_dims is not None:
            d = event_dims[i]
            r["breadth_bin"] = next(n for n, lo, hi in BREADTH_BINS if lo < d <= hi)
        r["delay_min"] = None if r["delay_steps"] is None else r["delay_steps"] * step_seconds / 60.0
    return records


def recall_by(records: list[dict], key: str, bins: list[tuple]) -> dict[str, tuple[int, int]]:
    out = {}
    for name, *_ in bins:
        sel = [r for r in records if r.get(key) == name]
        out[name] = (sum(r["detected"] for r in sel), len(sel))
    return out


def delay_stats(records: list[dict]) -> dict[str, float | None]:
    d = np.array([r["delay_min"] for r in records if r["delay_min"] is not None])
    if not d.size:
        return {"p50": None, "p90": None, "mean": None, "immediate": None}
    return {"p50": float(np.percentile(d, 50)), "p90": float(np.percentile(d, 90)),
            "mean": float(d.mean()), "immediate": float((d == 0).mean())}


def pooled_curve(per_budget: dict[float, EventCounts], step_seconds: int) -> list[dict]:
    return [{"budget": b, **summarize(c, step_seconds)} for b, c in sorted(per_budget.items())]


def plot_operating_curves(curves: dict[str, list[dict]], path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, pts in curves.items():
        fa = [p["false_alarms_per_hour"] for p in pts]
        ax[0].plot(fa, [p["event_recall"] for p in pts], marker="o", label=name)
        ax[1].plot([p["budget"] for p in pts], [p["event_f1"] for p in pts], marker="o", label=name)
    ax[0].set(xlabel="test false alarms / hour", ylabel="event recall", title="Recall vs false-alarm rate")
    ax[1].set(xlabel="validation false-alarm budget / hour", ylabel="event F1", xscale="log", title="Event F1 vs budget")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# Isolation Forest feature ablation: name -> IForest kwargs
ABLATION = {
    "raw only": dict(roll=False, diff=False, lags=False, tod=False),
    "+ rolling mean": dict(roll=True, diff=False, lags=False, tod=False),
    "+ first difference": dict(roll=False, diff=True, lags=False, tod=False),
    "+ lags (t-1, t-5)": dict(roll=False, diff=False, lags=True, tod=False),
    "+ time of day": dict(roll=False, diff=False, lags=False, tod=True),
    "benchmark default (rolling + diff)": dict(roll=True, diff=True, lags=False, tod=False),
    "all features": dict(roll=True, diff=True, lags=True, tod=True),
    "all - rolling mean": dict(roll=False, diff=True, lags=True, tod=True),
    "all - first difference": dict(roll=True, diff=False, lags=True, tod=True),
    "all - lags": dict(roll=True, diff=True, lags=False, tod=True),
    "all - time of day": dict(roll=True, diff=True, lags=True, tod=False),
}
