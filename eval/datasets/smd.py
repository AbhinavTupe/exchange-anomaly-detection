"""Server Machine Dataset (SMD) loader.

SMD (Su et al., KDD 2019, OmniAnomaly) has 28 machines with 38 server metrics
sampled once a minute. ``train`` is assumed normal; ``test`` follows ``train``
in time and carries point labels. Files are downloaded once and cached under
``data/smd`` (git-ignored).
"""
from __future__ import annotations

import os
import ssl
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = (
    "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/"
    "ServerMachineDataset"
)
MACHINES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)
STEP_SECONDS = 60
DEFAULT_CACHE = Path("data") / "smd"


@dataclass
class Series:
    name: str
    train: np.ndarray  # (T_train, channels), assumed normal
    test: np.ndarray  # (T_test, channels), follows train in time
    labels: np.ndarray  # (T_test,) 0/1 point labels
    step_seconds: int = STEP_SECONDS


def _ssl_context() -> ssl.SSLContext:
    bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=bundle) if bundle else ssl.create_default_context()


def _download(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60, context=_ssl_context()) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def _fetch(kind: str, machine: str, cache: Path) -> Path:
    path = cache / kind / f"{machine}.txt"
    if not path.exists():
        _download(f"{BASE_URL}/{kind}/{machine}.txt", path)
    return path


def load_machine(machine: str, cache: Path | str = DEFAULT_CACHE) -> Series:
    cache = Path(cache)
    train = np.loadtxt(_fetch("train", machine, cache), delimiter=",", dtype=np.float32)
    test = np.loadtxt(_fetch("test", machine, cache), delimiter=",", dtype=np.float32)
    labels = np.loadtxt(_fetch("test_label", machine, cache), dtype=np.int8)
    if len(test) != len(labels):
        raise ValueError(f"{machine}: test/label length mismatch")
    return Series(machine, train, test, labels)
