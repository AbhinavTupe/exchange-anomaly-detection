"""Score every series once with every detector and cache to disk (cache/*.npz).

Fusion, rolling thresholds and explanations all reuse these scores:
python -m eval.cache_scores
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .datasets import nab, smd
from .detectors import make
from .protocol import score_split

DETECTORS = ["robust_z", "seasonal_robust_z", "isolation_forest", "forecast_residual", "autoencoder"]
CACHE = Path("cache")


def safe(name: str) -> str:
    return name.replace("/", "__")


def cache_series(s, force=False):
    out = CACHE / f"{safe(s.name)}.npz"
    if out.exists() and not force:
        return out
    data = {"labels": s.labels}
    cut = int(len(s.train) * 0.8)
    for d in DETECTORS:
        det = make(d, s.period)
        det.fit(s.train[:cut], offset=0)
        data[f"{d}/val"] = det.score(s.train[cut:], offset=cut)
        data[f"{d}/test"] = det.score(s.test, offset=len(s.train))
        if d in ("robust_z", "forecast_residual"):
            data[f"{d}/ch_test"] = det.channel_scores(s.test, offset=len(s.train)).astype(np.float32)
    np.savez_compressed(out, **data)
    return out


def main():
    CACHE.mkdir(exist_ok=True)
    t0 = time.time()
    for m in smd.MACHINES:
        cache_series(smd.load_machine(m))
        print(m, f"{time.time() - t0:.0f}s", flush=True)
    for name in nab.list_series():
        cache_series(nab.load_series(name))
        print(name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
