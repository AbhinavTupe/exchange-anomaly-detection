# Error analysis (SMD, 28 machines, 0.2 validation false alarms/hour)

## Recall by event duration

| Detector | short (<=10 min) | medium (11-60 min) | long (>60 min) |
|---|---:|---:|---:|
| robust_z | 148/158 (94%) | 68/80 (85%) | 87/89 (98%) |
| seasonal_robust_z | 125/158 (79%) | 65/80 (81%) | 86/89 (97%) |
| isolation_forest | 90/158 (57%) | 63/80 (79%) | 85/89 (96%) |
| forecast_residual | 143/158 (91%) | 76/80 (95%) | 87/89 (98%) |
| autoencoder | 149/158 (94%) | 74/80 (92%) | 87/89 (98%) |

## Recall by number of affected channels

| Detector | narrow (1-3 channels) | broad (4+ channels) |
|---|---:|---:|
| robust_z | 82/89 (92%) | 181/190 (95%) |
| seasonal_robust_z | 82/89 (92%) | 168/190 (88%) |
| isolation_forest | 54/89 (61%) | 161/190 (85%) |
| forecast_residual | 81/89 (91%) | 179/190 (94%) |
| autoencoder | 83/89 (93%) | 183/190 (96%) |

## Detection delay among detected events (minutes)

| Detector | Median | 90th pct | Mean | Detected immediately |
|---|---:|---:|---:|---:|
| robust_z | 0.0 | 13.4 | 7.4 | 58% |
| seasonal_robust_z | 0.0 | 12.5 | 6.2 | 61% |
| isolation_forest | 0.0 | 25.2 | 12.1 | 53% |
| forecast_residual | 0.0 | 7.5 | 6.1 | 65% |
| autoencoder | 0.0 | 6.1 | 2.9 | 67% |

## Threshold sensitivity (pooled over machines)

Threshold is calibrated on validation to the budget in the second column; test numbers follow. At loose budgets the alarm is on for much of the time and alarm runs merge, so false alarms/hour fall and precision/F1 rise artificially: read those rows with the "Time in alarm" column.

| Detector | Budget/h | Test false alarms/h | Time in alarm | Event P | Event R | Event F1 |
|---|---:|---:|---:|---:|---:|---:|
| robust_z | 0.05 | 0.068 | 9.7% | 0.277 | 0.633 | 0.385 |
| robust_z | 0.1 | 0.157 | 11.7% | 0.197 | 0.826 | 0.318 |
| robust_z | 0.2 | 0.263 | 13.1% | 0.171 | 0.927 | 0.288 |
| robust_z | 0.5 | 0.547 | 27.0% | 0.080 | 0.957 | 0.148 |
| robust_z | 1.0 | 0.605 | 46.9% | 0.058 | 0.985 | 0.109 |
| robust_z | 2.0 | 0.352 | 84.6% | 0.058 | 1.000 | 0.110 |
| seasonal_robust_z | 0.05 | 0.155 | 11.7% | 0.182 | 0.596 | 0.279 |
| seasonal_robust_z | 0.1 | 0.247 | 13.7% | 0.140 | 0.743 | 0.236 |
| seasonal_robust_z | 0.2 | 0.387 | 17.0% | 0.100 | 0.844 | 0.180 |
| seasonal_robust_z | 0.5 | 0.710 | 25.8% | 0.060 | 0.896 | 0.112 |
| seasonal_robust_z | 1.0 | 0.765 | 41.8% | 0.054 | 0.969 | 0.103 |
| seasonal_robust_z | 2.0 | 0.403 | 81.9% | 0.047 | 0.991 | 0.089 |
| isolation_forest | 0.05 | 0.229 | 5.1% | 0.110 | 0.532 | 0.182 |
| isolation_forest | 0.1 | 0.296 | 9.0% | 0.105 | 0.627 | 0.179 |
| isolation_forest | 0.2 | 0.406 | 12.8% | 0.079 | 0.728 | 0.142 |
| isolation_forest | 0.5 | 0.698 | 19.5% | 0.071 | 0.887 | 0.132 |
| isolation_forest | 1.0 | 0.999 | 32.0% | 0.045 | 0.945 | 0.086 |
| isolation_forest | 2.0 | 0.111 | 96.7% | 0.030 | 1.000 | 0.058 |
| forecast_residual | 0.05 | 0.148 | 11.5% | 0.179 | 0.602 | 0.276 |
| forecast_residual | 0.1 | 0.202 | 22.9% | 0.165 | 0.835 | 0.276 |
| forecast_residual | 0.2 | 0.268 | 26.7% | 0.138 | 0.936 | 0.240 |
| forecast_residual | 0.5 | 0.521 | 38.6% | 0.071 | 0.979 | 0.132 |
| forecast_residual | 1.0 | 0.660 | 51.0% | 0.050 | 0.991 | 0.094 |
| forecast_residual | 2.0 | 0.326 | 85.7% | 0.053 | 0.997 | 0.100 |
| autoencoder | 0.05 | 0.131 | 15.1% | 0.178 | 0.771 | 0.290 |
| autoencoder | 0.1 | 0.208 | 20.0% | 0.146 | 0.859 | 0.250 |
| autoencoder | 0.2 | 0.317 | 28.7% | 0.105 | 0.948 | 0.190 |
| autoencoder | 0.5 | 0.460 | 47.0% | 0.072 | 0.994 | 0.135 |
| autoencoder | 1.0 | 0.498 | 66.4% | 0.047 | 0.997 | 0.089 |
| autoencoder | 2.0 | 0.000 | 100.0% | 0.967 | 1.000 | 0.983 |

![Operating curves](operating_curves.png)

## Isolation Forest feature ablation (SMD, 0.2/h budget)

| Features | Event P | Event R | Event F1 | False alarms/h |
|---|---:|---:|---:|---:|
| raw only | 0.081 | 0.731 | 0.145 | 0.458 |
| + rolling mean | 0.100 | 0.801 | 0.178 | 0.360 |
| + first difference | 0.099 | 0.676 | 0.173 | 0.400 |
| + lags (t-1, t-5) | 0.101 | 0.719 | 0.176 | 0.321 |
| + time of day | 0.080 | 0.743 | 0.144 | 0.475 |
| benchmark default (rolling + diff) | 0.079 | 0.728 | 0.142 | 0.406 |
| all features | 0.099 | 0.743 | 0.175 | 0.334 |
| all - rolling mean | 0.103 | 0.725 | 0.181 | 0.322 |
| all - first difference | 0.114 | 0.786 | 0.199 | 0.299 |
| all - lags | 0.081 | 0.746 | 0.146 | 0.428 |
| all - time of day | 0.103 | 0.752 | 0.181 | 0.343 |
