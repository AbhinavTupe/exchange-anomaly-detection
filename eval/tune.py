"""Reduce false alarms without peeking at the test data:  python -m eval.tune

* Variants: how channel scores are combined (max / top-k mean / mean), smoothing
  window, and alarm persistence (alarm only after m consecutive exceedances).
* The variant for each detector is chosen on DEV machines only (SMD machine-1-*).
* It is then reported on HELD-OUT machines (SMD machine-2-* and machine-3-*) and
  on NAB, neither of which influenced the choice, with 95% cluster-bootstrap
  confidence intervals (resampling whole machines / series).
Same leakage-free protocol and 0.2 false alarms/hour validation budget as run_all.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from .datasets import nab, smd
from .detectors import REGISTRY, aggregate, make
from .metrics import EventCounts, apply_persistence, event_counts, summarize
from .protocol import MERGE_GAP, calibrate_threshold, score_split, evaluate_scores

BUDGET = 0.2
DEV_PREFIX = "machine-1-"
CHANNEL_DETECTORS = ["robust_z", "seasonal_robust_z", "forecast_residual", "autoencoder"]
# (agg, k, smooth, persist)
GRID = [(a, k, s, p) for (a, k) in [("max", 1), ("top", 3), ("top", 5), ("mean", 0)]
        for s in (1, 3, 10) for p in (1, 3, 5)]
BASELINE = {d: ("max", 1, 3, 1) for d in CHANNEL_DETECTORS}
BASELINE["autoencoder"] = ("mean", 0, 1, 1)


def cfg_name(c) -> str:
    agg, k, s, p = c
    a = {"max": "max", "mean": "mean", "top": f"top{k}"}[agg]
    return f"{a}, smooth {s}, persist {p}"


def run_series(series, counts):
    """counts[(detector, cfg)][series.name] = EventCounts"""
    cut = int(len(series.train) * 0.8)
    for d in CHANNEL_DETECTORS:
        det = make(d, series.period)
        det.fit(series.train[:cut], offset=0)
        val_ch = det.channel_scores(series.train[cut:], cut)
        tst_ch = det.channel_scores(series.test, len(series.train))
        for cfg in GRID:
            agg, k, s, p = cfg
            v, t = aggregate(val_ch, agg, k, s), aggregate(tst_ch, agg, k, s)
            thr = calibrate_threshold(v, series.step_seconds, BUDGET, p)
            alarms = apply_persistence(t > thr, p)
            counts.setdefault((d, cfg), {})[series.name] = event_counts(alarms, series.labels, series.step_seconds, MERGE_GAP)
    det = make("isolation_forest", series.period)
    val, tst = score_split(det, series.train, series.test)
    counts.setdefault(("isolation_forest", None), {})[series.name] = evaluate_scores(
        val, tst, series.labels, series.step_seconds, BUDGET).counts


def pool(by_series: dict[str, EventCounts], names) -> EventCounts:
    tot = EventCounts()
    for n in names:
        tot += by_series[n]
    return tot


def _stat(c: EventCounts, step: int) -> dict:
    return summarize(c, step)


def bootstrap(by_series, names, step, key, B=2000, seed=0):
    """95% percentile CI of a pooled metric, resampling whole series with replacement."""
    rng = np.random.default_rng(seed)
    names = list(names)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(names), len(names))
        v = _stat(pool(by_series, [names[i] for i in pick]), step)[key]
        if v is not None:
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_delta_f1(a, b, names, step, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    names = list(names)
    ds = []
    for _ in range(B):
        pick = [names[i] for i in rng.choice(len(names), len(names))]
        fa, fb = _stat(pool(a, pick), step)["event_f1"], _stat(pool(b, pick), step)["event_f1"]
        if fa is not None and fb is not None:
            ds.append(fa - fb)
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def fmt(x, ci=None, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if ci is None else f"{x:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="*", default=smd.MACHINES)
    ap.add_argument("--smd-cache", default=str(smd.DEFAULT_CACHE))
    ap.add_argument("--nab-cache", default=str(nab.DEFAULT_CACHE))
    ap.add_argument("--no-nab", action="store_true")
    ap.add_argument("--out", default="reports/benchmark")
    a = ap.parse_args(argv)
    np.random.seed(0)
    counts: dict = {}
    t0 = time.time()
    for m in a.machines:
        run_series(smd.load_machine(m, a.smd_cache), counts)
        print(f"[SMD] {m} ({time.time() - t0:.0f}s)", flush=True)
    nab_names = []
    if not a.no_nab:
        nab_names = nab.list_series(a.nab_cache)
        for n in nab_names:
            run_series(nab.load_series(n, a.nab_cache), counts)
        print(f"[NAB] {len(nab_names)} series ({time.time() - t0:.0f}s)", flush=True)

    dev = [m for m in a.machines if m.startswith(DEV_PREFIX)]
    held = [m for m in a.machines if not m.startswith(DEV_PREFIX)]
    # ---- choose per detector on DEV only (max F1; ties -> fewer false alarms, then simpler)
    chosen = {}
    for d in CHANNEL_DETECTORS:
        def key(cfg):
            r = _stat(pool(counts[(d, cfg)], dev), smd.STEP_SECONDS)
            return (-(r["event_f1"] or 0), r["false_alarms_per_hour"] or 0, cfg[3], cfg[2])
        chosen[d] = min(GRID, key=key)

    md = ["# False-alarm reduction: dev-selected variants with confidence intervals\n",
          f"Selection set (SMD machine-1-*, {len(dev)} machines) chose one variant per detector. "
          f"Numbers below are on machines that played no part in the choice. Brackets are 95% cluster-bootstrap "
          f"intervals over machines/series (2000 resamples). Budget: {BUDGET} validation false alarms/hour.\n",
          "## Selected variants\n", "| Detector | Baseline | Selected on dev |\n|---|---|---|"]
    for d in CHANNEL_DETECTORS:
        md.append(f"| {d} | {cfg_name(BASELINE[d])} | {cfg_name(chosen[d])} |")

    out_json = {"budget": BUDGET, "dev": dev, "held_out": held, "chosen": {d: cfg_name(c) for d, c in chosen.items()}, "results": {}}

    def table(title, names, step, label):
        md.append(f"\n## {title}\n")
        md.append("| Detector | Variant | Event P | Event R | Event F1 | False alarms/h | Delta F1 vs baseline |\n|---|---|---|---|---|---|---|")
        out_json["results"][label] = {}
        rows = []
        for d in CHANNEL_DETECTORS:
            for tag, cfg in (("baseline", BASELINE[d]), ("tuned", chosen[d])):
                if tag == "tuned" and cfg == BASELINE[d]:
                    continue
                by = counts[(d, cfg)]
                r = _stat(pool(by, names), step)
                cis = {k: bootstrap(by, names, step, k) for k in ("event_precision", "event_recall", "event_f1", "false_alarms_per_hour")}
                delta = "" if tag == "baseline" else fmt(
                    r["event_f1"] - _stat(pool(counts[(d, BASELINE[d])], names), step)["event_f1"],
                    paired_delta_f1(by, counts[(d, BASELINE[d])], names, step))
                md.append(f"| {d} | {tag}: {cfg_name(cfg)} | {fmt(r['event_precision'], cis['event_precision'])} | "
                          f"{fmt(r['event_recall'], cis['event_recall'])} | {fmt(r['event_f1'], cis['event_f1'])} | "
                          f"{fmt(r['false_alarms_per_hour'], cis['false_alarms_per_hour'])} | {delta} |")
                out_json["results"][label][f"{d} / {tag}"] = {"config": cfg_name(cfg), **r,
                    **{f"{k}_ci": v for k, v in cis.items()}}
        by = counts[("isolation_forest", None)]
        r = _stat(pool(by, names), step)
        cis = {k: bootstrap(by, names, step, k) for k in ("event_precision", "event_recall", "event_f1", "false_alarms_per_hour")}
        md.append(f"| isolation_forest | baseline | {fmt(r['event_precision'], cis['event_precision'])} | "
                  f"{fmt(r['event_recall'], cis['event_recall'])} | {fmt(r['event_f1'], cis['event_f1'])} | "
                  f"{fmt(r['false_alarms_per_hour'], cis['false_alarms_per_hour'])} | |")

    table(f"Held-out SMD machines ({len(held)})", held, smd.STEP_SECONDS, "smd_held_out")
    if nab_names:
        table(f"NAB AWS CloudWatch ({len(nab_names)} series, 21 events: wide intervals expected)", nab_names, nab.STEP_SECONDS, "nab")
    md.append("\n## Is the winner real? Paired F1 difference, robust_z minus each other detector (baseline variants)\n")
    md.append("Positive = robust_z better. If the interval contains 0 the ranking is not established.\n")
    md.append("| Comparison | Held-out SMD machines | NAB series |\n|---|---|---|")
    for other in ["seasonal_robust_z", "forecast_residual", "autoencoder", "isolation_forest"]:
        cells = []
        for names, step in ((held, smd.STEP_SECONDS), (nab_names, nab.STEP_SECONDS)):
            if not names:
                cells.append("-")
                continue
            ca = counts[("robust_z", BASELINE["robust_z"])]
            cb = counts[(other, BASELINE.get(other))]
            d = _stat(pool(ca, names), step)["event_f1"] - _stat(pool(cb, names), step)["event_f1"]
            cells.append(fmt(d, paired_delta_f1(ca, cb, names, step)))
        md.append(f"| robust_z - {other} | {cells[0]} | {cells[1]} |")
    md.append(f"\n## Dev machines (selection set, optimistic by construction)\n")
    md.append("| Detector | Variant | Event F1 | False alarms/h |\n|---|---|---|---|")
    for d in CHANNEL_DETECTORS:
        for tag, cfg in (("baseline", BASELINE[d]), ("selected", chosen[d])):
            r = _stat(pool(counts[(d, cfg)], dev), smd.STEP_SECONDS)
            md.append(f"| {d} | {tag}: {cfg_name(cfg)} | {fmt(r['event_f1'])} | {fmt(r['false_alarms_per_hour'])} |")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "tuning.md").write_text("\n".join(md) + "\n")
    (Path(a.out) / "tuning.json").write_text(json.dumps(out_json, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
