# Server Anomaly Detection: a leakage-free benchmark on SMD and NAB

Anomaly detection for server telemetry. Five detectors (robust z-score, seasonal z-score, Isolation Forest,
LightGBM forecast-residual, PyTorch autoencoder), a learned fusion model, drift-aware thresholds, per-alert channel
explanations and a small scoring API, all evaluated with one leakage-free, event-based protocol on two public datasets.

**Headline findings** (95% bootstrap CIs over machines are in the tables below):

1. A **drift-aware rolling threshold** lifts held-out SMD event F1 from 0.225 to 0.402 (paired ΔF1 CI [+0.07, +0.24]) and cuts time spent in alarm from 14% to 1.4%. It does **not** help on NAB (F1 0.328 to 0.213), so it is not a free win.
2. **Learned fusion did not beat the simplest detector** (SMD F1 0.177 LightGBM, 0.216 logistic vs 0.288 for the robust z-score).
3. **Channel explanations work:** the forecast-residual scorer recovers 71% of the truly affected channels at top-k (random: 20%).
4. A median/MAD z-score is hard to beat; the paper-style point-adjusted F1 is deliberately not used.

## Benchmark on real public data

Two public datasets, five detectors, one protocol:

- **SMD** (Server Machine Dataset): 28 machines, 38 metrics each, 327 labeled anomaly events.
- **NAB** (AWS CloudWatch series, server metrics): 17 univariate series, 21 labeled anomaly windows. NAB has no
  separate normal period, so the first 40% of each series is the training period (labeled windows inside it are
  interpolated away; labels are never used for scoring or thresholds) and the remaining 60% is the held-out test.

Protocol for every detector: fit on the first 80% of the training period, calibrate the alarm threshold on the
remaining 20% only (budget: 0.2 false alarms/hour), score the held-out test period once. Metrics are event-based
(an event is detected if any alarm overlaps it); point-adjusted F1 is deliberately not reported.

| Detector | Dataset | Events | Event P | Event R | Event F1 | False alarms/h | Median delay (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| robust_z | SMD (28 machines) | 327 | 0.171 | 0.927 | 0.288 | 0.263 | 0.0 |
| forecast_residual | SMD (28 machines) | 327 | 0.138 | 0.936 | 0.240 | 0.268 | 0.0 |
| autoencoder | SMD (28 machines) | 327 | 0.105 | 0.948 | 0.190 | 0.317 | 0.0 |
| seasonal_robust_z | SMD (28 machines) | 327 | 0.100 | 0.844 | 0.180 | 0.387 | 0.0 |
| isolation_forest | SMD (28 machines) | 327 | 0.079 | 0.728 | 0.142 | 0.406 | 0.0 |
| robust_z | NAB AWS CloudWatch (17 series) | 21 | 0.200 | 0.905 | 0.328 | 0.084 | 35.0 |
| seasonal_robust_z | NAB AWS CloudWatch (17 series) | 21 | 0.157 | 0.905 | 0.267 | 0.124 | 55.0 |
| autoencoder | NAB AWS CloudWatch (17 series) | 21 | 0.145 | 0.905 | 0.250 | 0.073 | 0.0 |
| isolation_forest | NAB AWS CloudWatch (17 series) | 21 | 0.128 | 0.905 | 0.225 | 0.148 | 5.0 |
| forecast_residual | NAB AWS CloudWatch (17 series) | 21 | 0.113 | 0.905 | 0.202 | 0.125 | 20.0 |

Reproduce (about 15 minutes on CPU; downloads SMD and NAB into `data/` on first run):

```bash
pip install -r requirements-eval.txt   # adds PyTorch and matplotlib
python -m eval.run_all   # writes reports/benchmark/{results.md,analysis.md,operating_curves.png,results.json}
```

What the numbers say (details and all tables in [reports/benchmark/analysis.md](reports/benchmark/analysis.md)):

- **Nothing beats the simplest detector, and some are reliably worse.** The robust z-score (per-channel
  median/MAD) has the best point estimate of event F1 on both datasets (SMD 0.288, NAB 0.328). With 95% bootstrap
  intervals over machines it is reliably better than Isolation Forest (both datasets), the seasonal variant (SMD) and
  forecast-residual (NAB). Against the autoencoder, and forecast-residual on SMD, the gap is within noise
  ([paired comparison](reports/benchmark/tuning.md)).
- **The autoencoder is the fastest.** On SMD its detection delay has a 90th percentile of 6.1 min (robust z-score:
  13.4 min) and it has the highest recall (0.948), but it pays in precision.
- **Isolation Forest misses short and narrow events.** Recall is 57% on events of 10 minutes or less (robust
  z-score, forecast-residual and autoencoder 91-94%; seasonal 79%) and 61% on events touching 3 or fewer channels (others 91-93%). The cause has not been tested.
- **The seasonal baseline did not help**, on SMD or on NAB. Why is not investigated.
- **NAB differences are about precision, not recall.** All five detectors catch 19 of 21 windows, so only false alarms
  separate them. With 21 events, treat NAB as a sanity check, not a ranking.
- **Isolation Forest feature ablation** (SMD): rolling mean and lag features each lift event F1 from 0.145 to about
  0.176; time-of-day adds nothing (0.144). The best variant (all features except first difference, 0.199) was found
  by looking at test results, so it is not the headline configuration, and it is still well below the robust z-score.
  Single seed, pooled over 327 events: do not read differences of about 0.02 as real.
- **The threshold does not transfer perfectly.** Test false alarms/hour exceed the 0.2/hour validation budget for
  every detector, consistent with the test period drifting from training (not verified). F1 is highest (or tied) at the
  tightest budget (0.05/hour) for every detector. At loose budgets the alarm is on for much of the time and the
  numbers become meaningless (the autoencoder at 2/hour alarms 100% of the time); the analysis tables show a
  "time in alarm" column for exactly this reason.

### Can the false-alarm rate be cut? (negative result)

I tried the obvious levers: how the 38 channel scores are combined (max, top-3/top-5 mean, mean), the smoothing window,
and requiring several consecutive exceedances before alarming (36 variants per detector). For each detector one variant
was chosen using only SMD machine-1-* (8 machines) and then evaluated on the other 20 SMD machines and on NAB, which
played no part in the choice, with 95% bootstrap intervals over machines.

- **No variant gave a statistically reliable improvement.** Every F1-difference interval includes zero (for example
  robust z-score: +0.030, 95% CI [-0.026, 0.133] on held-out SMD). Alarm persistence was never selected.
- **The held-out machines are harder than the selection machines:** robust z-score F1 is 0.48 on the 8 selection
  machines but 0.225 [0.141, 0.361] on the 20 held-out ones. The intervals are wide, so quote them, not the point values.
- **Takeaway:** the false alarms are not an aggregation or smoothing problem. The threshold calibrated on the
  validation slice does not carry over cleanly to the test period. The drift-aware threshold below addresses exactly that.

Reproduce (about 10 minutes): `python -m eval.tune` writes `reports/benchmark/tuning.md` and `tuning.json`.

![Operating curves](reports/benchmark/operating_curves.png)

## ML additions: fusion, drift-aware thresholds, explanations

Scores for every detector and series are cached once (`python -m eval.cache_scores`, about 10 minutes), then
`python -m eval.ml` (under a minute) writes [reports/benchmark/ml.md](reports/benchmark/ml.md).

**Learned fusion (negative result).** A LightGBM (and a logistic regression) takes the five normalised detector scores
plus 5- and 15-step rolling means, trained on point labels of *other* machines (4-fold leave-machines-out CV; the
held-out machine is never seen in training). On SMD it is worse than the robust z-score alone (paired ΔF1 CI
[-0.23, -0.02]), and zero-shot transfer to NAB is worse too. Likely cause (untested): the point-label classifier
overfits machine-specific score scales; the simpler logistic model loses less.

**Drift-aware threshold (positive on SMD, negative on NAB).** Instead of one threshold frozen on validation, alarm when a
score exceeds a rolling quantile of the previous *W* scores (causal). The quantile level is fixed on validation only
and *W* ∈ {360, 1440, 4320} is chosen on machine-1-* only. On the 20 held-out machines:

| Scorer | Threshold | F1 [95% CI] | Recall | False alarms/h (target 0.2) | Time in alarm |
|---|---|---|---|---|---|
| robust_z | static | 0.225 [0.141, 0.361] | 0.944 | 0.299 | 14.2% |
| robust_z | rolling (W=4320) | 0.402 [0.319, 0.478] | 0.809 | 0.103 | 1.4% |

Paired ΔF1 (rolling - static) is +0.070 to +0.244. Costs and caveats: recall drops (0.94 to 0.81), the realised alarm
rate (0.10/h) undershoots the budget because the quantile grid is coarse, and a long incident inflates its own rolling
history. On NAB (17 series, 21 events) the rolling threshold is worse for robust_z (0.328 to 0.213, CI
[-0.20, -0.03]), possibly because NAB events are long relative to the window.

**Explanations.** For every labelled SMD event, channels are ranked by mean score inside the event and compared with the
dataset's ground-truth channel list (HitRate@100% / @150%, 279 events):

| Scorer | HitRate@100% | HitRate@150% |
|---|---|---|
| forecast_residual | 0.709 | 0.862 |
| robust_z | 0.646 | 0.801 |
| random channel scores | 0.203 | 0.300 |

## Scoring API

```bash
pip install -r requirements.txt
python -m service.train --machine machine-1-1      # fits robust_z, calibrates a 0.2 false-alarms/hour threshold
uvicorn service.app:app
# POST /score  {"values": [[...38 numbers...], ...], "top_channels": 3}
#   -> {"scores": [...], "threshold": ..., "alarms": [...], "top_channels": [24, 31, 0]}
```

It serves the static-threshold robust z-score for one machine (single-machine model, no state between calls). The
rolling threshold and fusion are evaluated offline only. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Repository layout

- `eval/`: datasets (`datasets/`), protocol, metrics, detectors, `run_all.py` (benchmark), `tune.py` (tuning study with CIs), `cache_scores.py` + `ml.py` (fusion, rolling threshold, explanations)
- `service/`: training script and FastAPI scoring app
- `reports/benchmark/`: every generated table (`results`, `analysis`, `tuning`, `ml`)
- `tests/`: metric, loader, ML and API tests (run in CI)

## Limitations

- Single seed throughout; SMD has 28 machines and NAB only 21 events, so differences of a few F1 points are noise.
- SMD labels and test periods come from one company's servers; results may not carry to other fleets.
- The best-performing detector is a median/MAD z-score. The deep and learned models add cost without a measured gain here.
