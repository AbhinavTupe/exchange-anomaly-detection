"""Learned fusion, drift-aware thresholds and alert explanations on cached scores.

Run after ``python -m eval.cache_scores``:   python -m eval.ml
Writes reports/benchmark/ml.{md,json}.

* Fusion: LightGBM over normalised detector scores, trained with
  leave-machines-out cross-validation (never sees the machine it is scored on).
* Rolling threshold: alarm when the score exceeds a rolling quantile of recent
  history, with the quantile level fixed on validation data only.
* Explanation: rank channels by their score during each event and compare to
  the SMD ground-truth channel lists (HitRate@100% / @150%).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import nab, smd
from .detectors import aggregate
from .metrics import EventCounts, event_counts, summarize
from .protocol import MERGE_GAP, calibrate_threshold
from .tune import BUDGET, DEV_PREFIX, bootstrap, paired_delta_f1, pool

CACHE = Path("cache")


def safe(name: str) -> str:
    return name.replace("/", "__")
BASE = ["robust_z", "seasonal_robust_z", "isolation_forest", "forecast_residual", "autoencoder"]
SEED = 0


# ---------------------------------------------------------------- data
def load_cache(name: str) -> dict:
    z = np.load(CACHE / f"{safe(name)}.npz")
    return {k: z[k] for k in z.files}


def _roll(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def fusion_features(c: dict) -> tuple[np.ndarray, int]:
    """Scale-free features on concat(val, test); returns (features, n_val)."""
    nv = len(c[f"{BASE[0]}/val"])
    cols = []
    for d in BASE:
        v, t = c[f"{d}/val"], c[f"{d}/test"]
        s = np.concatenate([v, t]).astype(np.float64)
        s = s / (np.quantile(v, 0.99) + 1e-9)  # per-series scale from validation only
        s = np.log1p(np.clip(s, 0, None))
        cols += [s, _roll(s, 5), _roll(s, 15)]
    base = np.stack(cols[0::3], axis=1)
    cols += [base.max(axis=1), base.mean(axis=1)]
    return np.stack(cols, axis=1), nv


MODEL = "lgbm"  # "lgbm" or "logreg"


def _lgb():
    if MODEL == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=500)
    import lightgbm as lgb

    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=2)


def fuse_cv(names: list[str], n_folds: int = 4):
    """Leave-machines-out predictions: {name: (val_scores, test_scores)}."""
    data = {n: load_cache(n) for n in names}
    feats = {n: fusion_features(data[n]) for n in names}
    folds = [names[i::n_folds] for i in range(n_folds)]
    out = {}
    for held in folds:
        train = [n for n in names if n not in held]
        X = np.concatenate([feats[n][0][feats[n][1]:] for n in train])
        y = np.concatenate([data[n]["labels"] for n in train])
        model = _lgb().fit(X, y)
        for n in held:
            p = model.predict_proba(feats[n][0])[:, 1]
            p = _roll(p, 3)
            out[n] = (p[: feats[n][1]], p[feats[n][1]:])
    return out, data, feats


def fuse_zero_shot(train_names, target_names):
    """Fit on all train_names (SMD), score other series untouched."""
    td = {n: load_cache(n) for n in train_names}
    tf = {n: fusion_features(td[n]) for n in train_names}
    X = np.concatenate([tf[n][0][tf[n][1]:] for n in train_names])
    y = np.concatenate([td[n]["labels"] for n in train_names])
    model = _lgb().fit(X, y)
    out = {}
    for n in target_names:
        c = load_cache(n)
        f, nv = fusion_features(c)
        p = _roll(model.predict_proba(f)[:, 1], 3)
        out[n] = (p[:nv], p[nv:])
    return out, model


# ---------------------------------------------------------------- thresholds
def static_alarms(val, test, step, budget=BUDGET):
    return test > calibrate_threshold(val, step, budget)


def rolling_alarms(val, test, step, window, budget=BUDGET, q_grid=None):
    """Alarm if score > rolling quantile (level q) of the previous ``window`` scores.

    q is the smallest level of a fixed grid whose validation alarm count fits the
    budget; the same q is then applied to the test period (history = val + test).
    """
    q_grid = q_grid if q_grid is not None else 1 - np.geomspace(0.1, 0.0005, 30)
    hist = np.concatenate([val, test])
    nv = len(val)
    hours = nv * step / 3600.0
    max_alarms = int(np.floor(budget * hours))
    from .metrics import merge_runs, runs

    s = pd.Series(hist)
    best_alarm = None
    for q in q_grid:  # increasing q = stricter
        thr = s.rolling(window, min_periods=min(window, 200)).quantile(q).shift(1).to_numpy()
        thr = np.where(np.isnan(thr), np.inf, thr)
        alarms = hist > thr
        n = len(merge_runs(runs(alarms[:nv]), MERGE_GAP))
        best_alarm = alarms
        if n <= max_alarms:
            break
    return best_alarm[nv:]


def counts_for(alarms, s_labels, step):
    return event_counts(alarms, s_labels, step, MERGE_GAP)


# ---------------------------------------------------------------- explanation
def hit_rates(ch_scores: np.ndarray, labels: np.ndarray, event_channels: list[list[int]], ratio: float):
    from .metrics import runs

    ev = runs(labels.astype(bool))
    hits = []
    for (a, b), gt in zip(ev, event_channels):
        seg = ch_scores[a:b + 1]
        order = np.argsort(-seg.mean(axis=0))
        k = int(np.ceil(len(gt) * ratio))
        hits.append(len(set(order[:k].tolist()) & set(gt)) / len(gt))
    return hits


# ---------------------------------------------------------------- main
def _fmt(v):
    return "-" if v is None else f"{v:.3f}"


def main():
    smd_names = list(smd.MACHINES)
    nab_names = nab.list_series()
    steps = {**{n: smd.STEP_SECONDS for n in smd_names}, **{n: nab.STEP_SECONDS for n in nab_names}}
    dev = [n for n in smd_names if n.startswith(DEV_PREFIX)]
    held = [n for n in smd_names if n not in dev]
    res, md = {}, []

    # ---- fusion vs single detectors (SMD, leave-machines-out)
    global MODEL
    MODEL = "logreg"
    fused_lr, _, _ = fuse_cv(smd_names)
    zs_lr, _ = fuse_zero_shot(smd_names, nab_names)
    MODEL = "lgbm"
    fused, data, _ = fuse_cv(smd_names)
    by = {}
    for d in BASE:
        by[d] = {n: counts_for(static_alarms(data[n][f"{d}/val"], data[n][f"{d}/test"], 60), data[n]["labels"], 60) for n in smd_names}
    by["fusion (logistic)"] = {n: counts_for(static_alarms(*fused_lr[n], 60), data[n]["labels"], 60) for n in smd_names}
    by["fusion"] = {n: counts_for(static_alarms(*fused[n], 60), data[n]["labels"], 60) for n in smd_names}
    zs, _ = fuse_zero_shot(smd_names, nab_names)
    nab_data = {n: load_cache(n) for n in nab_names}
    nby = {d: {n: counts_for(static_alarms(nab_data[n][f"{d}/val"], nab_data[n][f"{d}/test"], 300), nab_data[n]["labels"], 300) for n in nab_names} for d in BASE}
    nby["fusion (logistic, zero-shot)"] = {n: counts_for(static_alarms(*zs_lr[n], 300), nab_data[n]["labels"], 300) for n in nab_names}
    nby["fusion (zero-shot from SMD)"] = {n: counts_for(static_alarms(*zs[n], 300), nab_data[n]["labels"], 300) for n in nab_names}

    md += ["# Learned fusion, drift-aware thresholds, explanations", "",
           f"Budget {BUDGET} false alarms/hour. Event-level metrics, 95% cluster-bootstrap CIs over series.", "",
           "## 1. Fusion (LightGBM and logistic regression over detector scores, leave-machines-out CV, 4 folds; fusion = LightGBM)", "",
           "| Dataset | Detector | Event F1 [95% CI] | Precision | Recall | FA/h |", "|---|---|---|---|---|---|"]
    res["fusion"] = {}
    for label, table, names, step in (("SMD (28 machines)", by, smd_names, 60), ("NAB (17 series)", nby, nab_names, 300)):
        for d, bs in table.items():
            s = summarize(pool(bs, names), step)
            lo, hi = bootstrap(bs, names, step, "event_f1")
            res["fusion"][f"{label}/{d}"] = {**s, "f1_ci": [lo, hi]}
            md.append(f"| {label} | {d} | {_fmt(s['event_f1'])} [{lo:.3f}, {hi:.3f}] | {_fmt(s['event_precision'])} | {_fmt(s['event_recall'])} | {_fmt(s['false_alarms_per_hour'])} |")
    md.append("")
    md += ["Paired ΔF1 (fusion − baseline), 95% CI:", ""]
    for other in ("robust_z", "forecast_residual", "autoencoder"):
        lo, hi = paired_delta_f1(by["fusion"], by[other], smd_names, 60)
        res["fusion"][f"delta_vs_{other}"] = [lo, hi]
        md.append(f"- SMD vs {other}: [{lo:+.3f}, {hi:+.3f}]")
    for other in ("robust_z",):
        lo, hi = paired_delta_f1(nby["fusion (zero-shot from SMD)"], nby[other], nab_names, 300)
        res["fusion"][f"nab_delta_vs_{other}"] = [lo, hi]
        md.append(f"- NAB (zero-shot) vs {other}: [{lo:+.3f}, {hi:+.3f}]")
    md.append("")

    # ---- rolling threshold
    md += ["## 2. Drift-aware rolling threshold vs static validation threshold", "",
           "Window selected on dev machines (machine-1-*), reported on held-out machines and NAB.", "",
           "| Scorer | Threshold | Window | Dataset | F1 | Precision | Recall | FA/h (target 0.2) | Time in alarm |", "|---|---|---|---|---|---|---|---|---|"]
    res["rolling"] = {}
    windows = [360, 1440, 4320]
    scorers = {"robust_z": lambda c: (c["robust_z/val"], c["robust_z/test"]),
               "fusion": None}
    for sc in ("robust_z", "fusion"):
        def series_scores(n, c=None):
            if sc == "fusion":
                return fused[n] if n in fused else zs[n]
            return (data[n] if n in data else nab_data[n])[f"{sc}/val"], (data[n] if n in data else nab_data[n])[f"{sc}/test"]
        dev_f1 = {}
        for w in windows:
            b = {n: counts_for(rolling_alarms(*series_scores(n), 60, w), data[n]["labels"], 60) for n in dev}
            dev_f1[w] = summarize(pool(b, dev), 60)["event_f1"] or 0.0
        wbest = max(dev_f1, key=dev_f1.get)
        for label, names, lab, step in (("SMD held-out (20 machines)", held, data, 60), ("NAB (17 series)", nab_names, nab_data, 300)):
            ws = lambda n: series_scores(n)
            sb = {n: counts_for(static_alarms(*ws(n), step), lab[n]["labels"], step) for n in names}
            rb = {n: counts_for(rolling_alarms(*ws(n), step, wbest if step == 60 else max(2, wbest // 5)), lab[n]["labels"], step) for n in names}
            for tname, bs, win in (("static", sb, "-"), ("rolling", rb, wbest if step == 60 else max(2, wbest // 5))):
                s = summarize(pool(bs, names), step)
                lo, hi = bootstrap(bs, names, step, "event_f1")
                res["rolling"][f"{sc}/{tname}/{label}"] = {**s, "f1_ci": [lo, hi], "window": win}
                md.append(f"| {sc} | {tname} | {win} | {label} | {_fmt(s['event_f1'])} [{lo:.3f}, {hi:.3f}] | {_fmt(s['event_precision'])} | {_fmt(s['event_recall'])} | {_fmt(s['false_alarms_per_hour'])} | {_fmt(s['alarm_time_fraction'])} |")
            lo, hi = paired_delta_f1(rb, sb, names, step)
            res["rolling"][f"{sc}/delta/{label}"] = [lo, hi]
            md.append(f"| | ΔF1 rolling − static | | {label} | [{lo:+.3f}, {hi:+.3f}] | | | | |")
    md.append("")

    # ---- explanation
    md += ["## 3. Alert explanation: do top-ranked channels match SMD's labelled channels?", "",
           "Per labelled event, channels ranked by mean score inside the event; HitRate@P% = share of the true channels recovered in the top P% × |true| channels. Random = random channel scores (simulated).", "",
           "| Scorer | HitRate@100% | HitRate@150% | Events |", "|---|---|---|---|"]
    res["explain"] = {}
    rng = np.random.default_rng(SEED)
    allhits = {"robust_z": {1.0: [], 1.5: []}, "forecast_residual": {1.0: [], 1.5: []}, "random": {1.0: [], 1.5: []}}
    for n in smd_names:
        s = smd.load_machine(n)
        if s.event_channels is None:
            continue
        for d in ("robust_z", "forecast_residual"):
            ch = data[n][f"{d}/ch_test"]
            for r in (1.0, 1.5):
                allhits[d][r] += hit_rates(ch, s.labels, s.event_channels, r)
        rnd = rng.random(data[n]["robust_z/ch_test"].shape)
        for r in (1.0, 1.5):
            allhits["random"][r] += hit_rates(rnd, s.labels, s.event_channels, r)
    for d, h in allhits.items():
        res["explain"][d] = {"hit100": float(np.mean(h[1.0])), "hit150": float(np.mean(h[1.5])), "events": len(h[1.0])}
        md.append(f"| {d} | {np.mean(h[1.0]):.3f} | {np.mean(h[1.5]):.3f} | {len(h[1.0])} |")
    md.append("")

    out = Path("reports/benchmark")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ml.md").write_text("\n".join(md) + "\n")
    (out / "ml.json").write_text(json.dumps(res, indent=2, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
