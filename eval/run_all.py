"""Reproduce the benchmark table:  python -m eval.run_all

Writes reports/benchmark/results.json and results.md. All randomness is seeded.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .datasets import smd
from .detectors import REGISTRY
from .metrics import EventCounts, summarize
from .protocol import run_detector

SEED = 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="*", default=smd.MACHINES)
    ap.add_argument("--detectors", nargs="*", default=list(REGISTRY))
    ap.add_argument("--fa-budget", type=float, default=0.2, help="validation false alarms/hour")
    ap.add_argument("--cache", default=str(smd.DEFAULT_CACHE))
    ap.add_argument("--out", default="reports/benchmark")
    a = ap.parse_args(argv)
    np.random.seed(SEED)

    pooled = {d: EventCounts() for d in a.detectors}
    per_machine: dict[str, dict] = {}
    t0 = time.time()
    for m in a.machines:
        s = smd.load_machine(m, a.cache)
        per_machine[m] = {}
        for d in a.detectors:
            res = run_detector(REGISTRY[d](), s.train, s.test, s.labels, s.step_seconds, a.fa_budget)
            pooled[d] += res.counts
            per_machine[m][d] = summarize(res.counts, s.step_seconds)
        print(f"{m} done ({time.time() - t0:.0f}s)", flush=True)

    table = {d: summarize(c, smd.STEP_SECONDS) for d, c in pooled.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"dataset": "SMD", "protocol": {"fa_budget_per_hour_on_validation": a.fa_budget,
         "val_frac": 0.2, "merge_gap_steps": 5, "seed": SEED},
         "pooled": table, "per_machine": per_machine}, indent=2))

    f = lambda v, nd=3: "-" if v is None else f"{v:.{nd}f}"
    lines = ["| Detector | Dataset | Event P | Event R | Event F1 | False alarms/h | Median delay (min) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for d, r in sorted(table.items(), key=lambda kv: -(kv[1]["event_f1"] or 0)):
        lines.append(f"| {d} | SMD ({len(a.machines)} machines) | {f(r['event_precision'])} | "
                     f"{f(r['event_recall'])} | {f(r['event_f1'])} | {f(r['false_alarms_per_hour'])} | "
                     f"{f(r['median_delay_min'], 1)} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
