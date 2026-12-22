# Learned fusion, drift-aware thresholds, explanations

Budget 0.2 false alarms/hour. Event-level metrics, 95% cluster-bootstrap CIs over series.

## 1. Fusion (LightGBM and logistic regression over detector scores, leave-machines-out CV, 4 folds; fusion = LightGBM)

| Dataset | Detector | Event F1 [95% CI] | Precision | Recall | FA/h |
|---|---|---|---|---|---|
| SMD (28 machines) | robust_z | 0.288 [0.186, 0.435] | 0.171 | 0.927 | 0.263 |
| SMD (28 machines) | seasonal_robust_z | 0.180 [0.117, 0.282] | 0.100 | 0.844 | 0.387 |
| SMD (28 machines) | isolation_forest | 0.142 [0.098, 0.209] | 0.079 | 0.728 | 0.406 |
| SMD (28 machines) | forecast_residual | 0.240 [0.164, 0.338] | 0.138 | 0.936 | 0.268 |
| SMD (28 machines) | autoencoder | 0.190 [0.126, 0.271] | 0.105 | 0.948 | 0.317 |
| SMD (28 machines) | fusion (logistic) | 0.216 [0.147, 0.307] | 0.123 | 0.881 | 0.264 |
| SMD (28 machines) | fusion | 0.177 [0.122, 0.249] | 0.098 | 0.881 | 0.320 |
| NAB (17 series) | robust_z | 0.328 [0.245, 0.426] | 0.200 | 0.905 | 0.084 |
| NAB (17 series) | seasonal_robust_z | 0.267 [0.199, 0.355] | 0.157 | 0.905 | 0.124 |
| NAB (17 series) | isolation_forest | 0.225 [0.180, 0.285] | 0.128 | 0.905 | 0.148 |
| NAB (17 series) | forecast_residual | 0.202 [0.123, 0.300] | 0.113 | 0.905 | 0.125 |
| NAB (17 series) | autoencoder | 0.250 [0.185, 0.378] | 0.145 | 0.905 | 0.073 |
| NAB (17 series) | fusion (logistic, zero-shot) | 0.168 [0.124, 0.221] | 0.092 | 0.952 | 0.146 |
| NAB (17 series) | fusion (zero-shot from SMD) | 0.204 [0.145, 0.277] | 0.114 | 0.952 | 0.133 |

Paired ΔF1 (fusion − baseline), 95% CI:

- SMD vs robust_z: [-0.228, -0.016]
- SMD vs forecast_residual: [-0.132, -0.005]
- SMD vs autoencoder: [-0.060, +0.031]
- NAB (zero-shot) vs robust_z: [-0.238, -0.027]

## 2. Drift-aware rolling threshold vs static validation threshold

Window selected on dev machines (machine-1-*), reported on held-out machines and NAB.

| Scorer | Threshold | Window | Dataset | F1 | Precision | Recall | FA/h (target 0.2) | Time in alarm |
|---|---|---|---|---|---|---|---|---|
| robust_z | static | - | SMD held-out (20 machines) | 0.225 [0.141, 0.361] | 0.128 | 0.944 | 0.299 | 0.142 |
| robust_z | rolling | 4320 | SMD held-out (20 machines) | 0.402 [0.319, 0.478] | 0.267 | 0.809 | 0.103 | 0.014 |
| | ΔF1 rolling − static | | SMD held-out (20 machines) | [+0.070, +0.244] | | | | |
| robust_z | static | - | NAB (17 series) | 0.328 [0.245, 0.426] | 0.200 | 0.905 | 0.084 | 0.350 |
| robust_z | rolling | 864 | NAB (17 series) | 0.213 [0.137, 0.315] | 0.121 | 0.905 | 0.234 | 0.098 |
| | ΔF1 rolling − static | | NAB (17 series) | [-0.203, -0.030] | | | | |
| fusion | static | - | SMD held-out (20 machines) | 0.155 [0.096, 0.250] | 0.085 | 0.860 | 0.348 | 0.168 |
| fusion | rolling | 4320 | SMD held-out (20 machines) | 0.307 [0.233, 0.391] | 0.193 | 0.744 | 0.131 | 0.027 |
| | ΔF1 rolling − static | | SMD held-out (20 machines) | [+0.072, +0.215] | | | | |
| fusion | static | - | NAB (17 series) | 0.204 [0.145, 0.277] | 0.114 | 0.952 | 0.133 | 0.593 |
| fusion | rolling | 864 | NAB (17 series) | 0.213 [0.158, 0.279] | 0.121 | 0.905 | 0.135 | 0.120 |
| | ΔF1 rolling − static | | NAB (17 series) | [-0.050, +0.073] | | | | |

## 3. Alert explanation: do top-ranked channels match SMD's labelled channels?

Per labelled event, channels ranked by mean score inside the event; HitRate@P% = share of the true channels recovered in the top P% × |true| channels. Random = random channel scores (simulated).

| Scorer | HitRate@100% | HitRate@150% | Events |
|---|---|---|---|
| robust_z | 0.646 | 0.801 | 279 |
| forecast_residual | 0.709 | 0.862 | 279 |
| random | 0.203 | 0.300 | 279 |

