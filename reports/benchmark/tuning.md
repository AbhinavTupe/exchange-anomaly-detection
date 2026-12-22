# False-alarm reduction: dev-selected variants with confidence intervals

Selection set (SMD machine-1-*, 8 machines) chose one variant per detector. Numbers below are on machines that played no part in the choice. Brackets are 95% cluster-bootstrap intervals over machines/series (2000 resamples). Budget: 0.2 validation false alarms/hour.

## Selected variants

| Detector | Baseline | Selected on dev |
|---|---|---|
| robust_z | max, smooth 3, persist 1 | max, smooth 1, persist 1 |
| seasonal_robust_z | max, smooth 3, persist 1 | top5, smooth 1, persist 1 |
| forecast_residual | max, smooth 3, persist 1 | max, smooth 1, persist 1 |
| autoencoder | mean, smooth 1, persist 1 | mean, smooth 10, persist 1 |

## Held-out SMD machines (20)

| Detector | Variant | Event P | Event R | Event F1 | False alarms/h | Delta F1 vs baseline |
|---|---|---|---|---|---|---|
| robust_z | baseline: max, smooth 3, persist 1 | 0.128 [0.076, 0.224] | 0.944 [0.909, 0.978] | 0.225 [0.141, 0.361] | 0.299 [0.176, 0.454] |  |
| robust_z | tuned: max, smooth 1, persist 1 | 0.148 [0.077, 0.298] | 0.930 [0.886, 0.970] | 0.255 [0.143, 0.454] | 0.201 [0.087, 0.354] | 0.030 [-0.026, 0.133] |
| seasonal_robust_z | baseline: max, smooth 3, persist 1 | 0.071 [0.041, 0.128] | 0.860 [0.702, 0.978] | 0.132 [0.079, 0.225] | 0.463 [0.281, 0.666] |  |
| seasonal_robust_z | tuned: top5, smooth 1, persist 1 | 0.077 [0.045, 0.143] | 0.916 [0.837, 0.971] | 0.141 [0.086, 0.247] | 0.485 [0.262, 0.725] | 0.009 [-0.033, 0.057] |
| forecast_residual | baseline: max, smooth 3, persist 1 | 0.110 [0.067, 0.178] | 0.935 [0.860, 0.983] | 0.197 [0.126, 0.300] | 0.333 [0.227, 0.448] |  |
| forecast_residual | tuned: max, smooth 1, persist 1 | 0.111 [0.065, 0.188] | 0.935 [0.870, 0.982] | 0.198 [0.121, 0.313] | 0.380 [0.234, 0.533] | 0.000 [-0.037, 0.039] |
| autoencoder | baseline: mean, smooth 1, persist 1 | 0.097 [0.054, 0.160] | 0.972 [0.947, 0.995] | 0.176 [0.102, 0.275] | 0.349 [0.251, 0.446] |  |
| autoencoder | tuned: mean, smooth 10, persist 1 | 0.106 [0.064, 0.163] | 0.986 [0.970, 1.000] | 0.191 [0.121, 0.280] | 0.293 [0.220, 0.372] | 0.016 [-0.027, 0.041] |
| isolation_forest | baseline | 0.063 [0.039, 0.109] | 0.670 [0.488, 0.881] | 0.116 [0.074, 0.186] | 0.481 [0.309, 0.687] | |

## NAB AWS CloudWatch (17 series, 21 events: wide intervals expected)

| Detector | Variant | Event P | Event R | Event F1 | False alarms/h | Delta F1 vs baseline |
|---|---|---|---|---|---|---|
| robust_z | baseline: max, smooth 3, persist 1 | 0.200 [0.143, 0.274] | 0.905 [0.800, 1.000] | 0.328 [0.245, 0.426] | 0.084 [0.052, 0.118] |  |
| robust_z | tuned: max, smooth 1, persist 1 | 0.206 [0.143, 0.290] | 0.905 [0.800, 1.000] | 0.336 [0.244, 0.447] | 0.071 [0.036, 0.110] | 0.008 [-0.030, 0.071] |
| seasonal_robust_z | baseline: max, smooth 3, persist 1 | 0.157 [0.112, 0.219] | 0.905 [0.800, 1.000] | 0.267 [0.199, 0.355] | 0.124 [0.078, 0.171] |  |
| seasonal_robust_z | tuned: top5, smooth 1, persist 1 | 0.192 [0.149, 0.258] | 0.905 [0.800, 1.000] | 0.316 [0.252, 0.406] | 0.080 [0.046, 0.118] | 0.049 [-0.008, 0.123] |
| forecast_residual | baseline: max, smooth 3, persist 1 | 0.113 [0.066, 0.179] | 0.905 [0.800, 1.000] | 0.202 [0.123, 0.300] | 0.125 [0.073, 0.183] |  |
| forecast_residual | tuned: max, smooth 1, persist 1 | 0.128 [0.082, 0.222] | 0.905 [0.800, 1.000] | 0.225 [0.149, 0.360] | 0.098 [0.036, 0.177] | 0.023 [-0.067, 0.167] |
| autoencoder | baseline: mean, smooth 1, persist 1 | 0.145 [0.103, 0.235] | 0.905 [0.800, 1.000] | 0.250 [0.185, 0.378] | 0.073 [0.027, 0.131] |  |
| autoencoder | tuned: mean, smooth 10, persist 1 | 0.154 [0.084, 0.250] | 0.952 [0.850, 1.000] | 0.265 [0.154, 0.398] | 0.055 [0.026, 0.091] | 0.014 [-0.132, 0.146] |
| isolation_forest | baseline | 0.128 [0.100, 0.168] | 0.905 [0.800, 1.000] | 0.225 [0.180, 0.285] | 0.148 [0.085, 0.225] | |

## Is the winner real? Paired F1 difference, robust_z minus each other detector (baseline variants)

Positive = robust_z better. If the interval contains 0 the ranking is not established.

| Comparison | Held-out SMD machines | NAB series |
|---|---|---|
| robust_z - seasonal_robust_z | 0.093 [0.036, 0.173] | 0.061 [-0.006, 0.140] |
| robust_z - forecast_residual | 0.028 [-0.013, 0.091] | 0.126 [0.038, 0.231] |
| robust_z - autoencoder | 0.050 [-0.026, 0.143] | 0.077 [-0.018, 0.158] |
| robust_z - isolation_forest | 0.110 [0.040, 0.207] | 0.103 [0.016, 0.210] |

## Dev machines (selection set, optimistic by construction)

| Detector | Variant | Event F1 | False alarms/h |
|---|---|---|---|
| robust_z | baseline: max, smooth 3, persist 1 | 0.478 | 0.168 |
| robust_z | selected: max, smooth 1, persist 1 | 0.514 | 0.068 |
| seasonal_robust_z | baseline: max, smooth 3, persist 1 | 0.386 | 0.186 |
| seasonal_robust_z | selected: top5, smooth 1, persist 1 | 0.407 | 0.219 |
| forecast_residual | baseline: max, smooth 3, persist 1 | 0.489 | 0.094 |
| forecast_residual | selected: max, smooth 1, persist 1 | 0.607 | 0.082 |
| autoencoder | baseline: mean, smooth 1, persist 1 | 0.241 | 0.235 |
| autoencoder | selected: mean, smooth 10, persist 1 | 0.261 | 0.177 |
