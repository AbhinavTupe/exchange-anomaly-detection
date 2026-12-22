# Model card: robust z-score scoring service

**What it is.** Per-channel median/MAD z-score fitted on one machine's normal period (first 80% of SMD `train`); score = max channel score; alarm when it exceeds a threshold calibrated on the last 20% of train for 0.2 false alarms/hour. `/score` also returns the channels with the highest mean score during alarms.

**Intended use.** Portfolio demonstration and baseline for server-metric anomaly detection. Not a production monitor.

**Data.** Server Machine Dataset (OmniAnomaly, 38 channels, 1-minute samples). One model per machine; it cannot score other machines or channel layouts (requests with the wrong width get HTTP 422).

**Measured performance** (SMD, 28 machines, event-based, 0.2/h budget): event F1 0.288 (95% CI 0.186-0.435), precision 0.171, recall 0.927, realised false alarms 0.263/h (above target). Explanation HitRate@100% for the related forecast-residual scorer is 0.71; for robust_z 0.65.

**Known limits.** Static thresholds drift: on held-out machines the alarm is on 14% of the time. The offline rolling threshold fixes this on SMD but hurts on NAB and is not in the service. No retraining or drift monitoring. Pickle model file: only load files you produced yourself.
