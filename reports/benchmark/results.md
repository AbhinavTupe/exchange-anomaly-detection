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
