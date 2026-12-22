"""Fit robust_z on one SMD machine and save the model bundle."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from eval.datasets import smd
from eval.detectors import RobustZ
from eval.protocol import calibrate_threshold


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="machine-1-1")
    ap.add_argument("--budget", type=float, default=0.2, help="false alarms per hour")
    ap.add_argument("--out", default="models/model.pkl")
    a = ap.parse_args(argv)
    s = smd.load_machine(a.machine)
    cut = int(len(s.train) * 0.8)
    det = RobustZ(smooth=1).fit(s.train[:cut])
    val = det.channel_scores(s.train[cut:], offset=cut).max(axis=1)
    thr = calibrate_threshold(val, s.step_seconds, a.budget)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"detector": det, "threshold": thr, "n_channels": s.train.shape[1], "machine": a.machine}, f)
    print(f"saved {a.out} (threshold {thr:.3f})")


if __name__ == "__main__":
    main()
