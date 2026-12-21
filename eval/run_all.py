"""Reproduce every benchmark table:  python -m eval.run_all

Writes reports/benchmark/{results.json,results.md,analysis.md,operating_curves.png}.
All randomness is seeded. Takes about 15 minutes on CPU the first time
(SMD/NAB downloads are cached under data/).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import analysis as an
from .datasets import nab, smd
from .detectors import REGISTRY, IForest, make
from .metrics import EventCounts, event_counts, event_records, summarize
from .protocol import MERGE_GAP, evaluate_scores, score_split

SEED = 0
f3 = lambda v: "-" if v is None else f"{v:.3f}"
f1 = lambda v: "-" if v is None else f"{v:.1f}"


def run_dataset(label, series_iter, detectors, budgets, keep_records):
    """Score each series once per detector; threshold at every budget."""
    pooled = {d: {b: EventCounts() for b in budgets} for d in detectors}
    records = {d: [] for d in detectors}
    t0 = time.time()
    for s in series_iter:
        for d in detectors:
            val, tst = score_split(make(d, s.period), s.train, s.test)
            for b in budgets:
                res = evaluate_scores(val, tst, s.labels, s.step_seconds, b)
                pooled[d][b] += res.counts
                if keep_records and b == an.MAIN_BUDGET:
                    records[d] += an.tag_records(event_records(res.alarms, s.labels), s.step_seconds, s.event_dims)
        print(f"[{label}] {s.name} done ({time.time() - t0:.0f}s)", flush=True)
    return pooled, records


def ablation(machines, cache):
    pooled = {k: EventCounts() for k in an.ABLATION}
    for m in machines:
        s = smd.load_machine(m, cache)
        for name, kw in an.ABLATION.items():
            det = IForest(period=s.period, **kw)
            val, tst = score_split(det, s.train, s.test)
            pooled[name] += evaluate_scores(val, tst, s.labels, s.step_seconds, an.MAIN_BUDGET).counts
        print(f"[ablation] {m} done", flush=True)
    return {k: summarize(c, smd.STEP_SECONDS) for k, c in pooled.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="*", default=smd.MACHINES)
    ap.add_argument("--nab-series", nargs="*", default=None, help="default: all realAWSCloudwatch series")
    ap.add_argument("--detectors", nargs="*", default=list(REGISTRY))
    ap.add_argument("--smd-cache", default=str(smd.DEFAULT_CACHE))
    ap.add_argument("--nab-cache", default=str(nab.DEFAULT_CACHE))
    ap.add_argument("--no-nab", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--out", default="reports/benchmark")
    a = ap.parse_args(argv)
    np.random.seed(SEED)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    smd_pooled, smd_rec = run_dataset(
        "SMD", (smd.load_machine(m, a.smd_cache) for m in a.machines), a.detectors, an.BUDGETS, True)
    datasets = {f"SMD ({len(a.machines)} machines)": (smd_pooled, smd.STEP_SECONDS)}
    if not a.no_nab:
        names = a.nab_series or nab.list_series(a.nab_cache)
        nab_pooled, _ = run_dataset(
            "NAB", (nab.load_series(n, a.nab_cache) for n in names), a.detectors, [an.MAIN_BUDGET], False)
        datasets[f"NAB AWS CloudWatch ({len(names)} series)"] = (nab_pooled, nab.STEP_SECONDS)

    # ---- headline table
    head = {ds: {d: summarize(p[d][an.MAIN_BUDGET], step) for d in a.detectors} for ds, (p, step) in datasets.items()}
    lines = ["| Detector | Dataset | Events | Event P | Event R | Event F1 | False alarms/h | Median delay (min) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds, rows in head.items():
        for d, r in sorted(rows.items(), key=lambda kv: -(kv[1]["event_f1"] or 0)):
            lines.append(f"| {d} | {ds} | {r['events']} | {f3(r['event_precision'])} | {f3(r['event_recall'])} | "
                         f"{f3(r['event_f1'])} | {f3(r['false_alarms_per_hour'])} | {f1(r['median_delay_min'])} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")

    # ---- error analysis (SMD)
    md = [f"# Error analysis (SMD, {len(a.machines)} machines, 0.2 validation false alarms/hour)\n"]
    md.append("## Recall by event duration\n")
    md.append("| Detector | " + " | ".join(n for n, *_ in an.DURATION_BINS) + " |\n|---|" + "---:|" * len(an.DURATION_BINS))
    for d in a.detectors:
        r = an.recall_by(smd_rec[d], "duration_bin", an.DURATION_BINS)
        md.append(f"| {d} | " + " | ".join(f"{k}/{n} ({k / n:.0%})" if n else "-" for k, n in r.values()) + " |")
    md.append("\n## Recall by number of affected channels\n")
    md.append("| Detector | " + " | ".join(n for n, *_ in an.BREADTH_BINS) + " |\n|---|" + "---:|" * len(an.BREADTH_BINS))
    for d in a.detectors:
        r = an.recall_by(smd_rec[d], "breadth_bin", an.BREADTH_BINS)
        md.append(f"| {d} | " + " | ".join(f"{k}/{n} ({k / n:.0%})" if n else "-" for k, n in r.values()) + " |")
    md.append("\n## Detection delay among detected events (minutes)\n")
    md.append("| Detector | Median | 90th pct | Mean | Detected immediately |\n|---|---:|---:|---:|---:|")
    delays = {}
    for d in a.detectors:
        s_ = delays[d] = an.delay_stats(smd_rec[d])
        md.append(f"| {d} | {f1(s_['p50'])} | {f1(s_['p90'])} | {f1(s_['mean'])} | "
                  f"{'-' if s_['immediate'] is None else format(s_['immediate'], '.0%')} |")
    curves = {d: an.pooled_curve(smd_pooled[d], smd.STEP_SECONDS) for d in a.detectors}
    md.append("\n## Threshold sensitivity (pooled over machines)\n")
    md.append("Threshold is calibrated on validation to the budget in the second column; test numbers follow. "
              "At loose budgets the alarm is on for much of the time and alarm runs merge, so false alarms/hour fall and "
              "precision/F1 rise artificially: read those rows with the \"Time in alarm\" column.\n")
    md.append("| Detector | Budget/h | Test false alarms/h | Time in alarm | Event P | Event R | Event F1 |\n|---|---:|---:|---:|---:|---:|---:|")
    for d, pts in curves.items():
        for p in pts:
            md.append(f"| {d} | {p['budget']} | {f3(p['false_alarms_per_hour'])} | {p['alarm_time_fraction']:.1%} | {f3(p['event_precision'])} | "
                      f"{f3(p['event_recall'])} | {f3(p['event_f1'])} |")
    an.plot_operating_curves(curves, str(out / "operating_curves.png"), "SMD operating curves")
    md.append("\n![Operating curves](operating_curves.png)\n")

    abl = None
    if not a.no_ablation:
        abl = ablation(a.machines, a.smd_cache)
        md.append("## Isolation Forest feature ablation (SMD, 0.2/h budget)\n")
        md.append("| Features | Event P | Event R | Event F1 | False alarms/h |\n|---|---:|---:|---:|---:|")
        for k, r in abl.items():
            md.append(f"| {k} | {f3(r['event_precision'])} | {f3(r['event_recall'])} | {f3(r['event_f1'])} | "
                      f"{f3(r['false_alarms_per_hour'])} |")
    (out / "analysis.md").write_text("\n".join(md) + "\n")

    (out / "results.json").write_text(json.dumps({
        "protocol": {"fa_budget_per_hour_on_validation": an.MAIN_BUDGET, "val_frac": 0.2,
                     "merge_gap_steps": MERGE_GAP, "seed": SEED, "nab_train_frac": 0.4},
        "headline": head, "smd_operating_curves": curves, "smd_delay_stats": delays,
        "ablation_isolation_forest": abl}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
