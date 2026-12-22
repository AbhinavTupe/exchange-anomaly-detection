"""Server Machine Dataset (SMD) loader.

SMD (Su et al., KDD 2019, OmniAnomaly) has 28 machines with 38 server metrics
sampled once a minute. ``train`` is assumed normal; ``test`` follows ``train``
in time and carries point labels. ``interpretation_label`` lists the channels
involved in each labeled event (used for breadth analysis). Files are cached
under ``data/smd`` (git-ignored).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..metrics import runs
from .base import Series, download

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
PERIOD = 1440
DEFAULT_CACHE = Path("data") / "smd"


def _fetch(kind: str, machine: str, cache: Path) -> Path:
    path = cache / kind / f"{machine}.txt"
    if not path.exists():
        download(f"{BASE_URL}/{kind}/{machine}.txt", path)
    return path


def parse_interpretation(text: str) -> list[int]:
    """Number of affected channels per event, in file order ('s-e:1,2,3' lines)."""
    return [len(line.split(":")[1].split(",")) for line in text.splitlines() if ":" in line]


def parse_interpretation_dims(text: str) -> list[list[int]]:
    """Channel indices (0-based) per event, in file order."""
    return [[int(c) - 1 for c in line.split(":")[1].split(",")] for line in text.splitlines() if ":" in line]


def load_machine(machine: str, cache: Path | str = DEFAULT_CACHE) -> Series:
    cache = Path(cache)
    train = np.loadtxt(_fetch("train", machine, cache), delimiter=",", dtype=np.float32)
    test = np.loadtxt(_fetch("test", machine, cache), delimiter=",", dtype=np.float32)
    labels = np.loadtxt(_fetch("test_label", machine, cache), dtype=np.int8)
    if len(test) != len(labels):
        raise ValueError(f"{machine}: test/label length mismatch")
    itext = _fetch("interpretation_label", machine, cache).read_text()
    dims = parse_interpretation(itext)
    channels = parse_interpretation_dims(itext)
    if len(dims) != len(runs(labels.astype(bool))):
        dims = channels = None  # cannot pair events with their channel lists
    return Series(machine, train, test, labels, STEP_SECONDS, PERIOD, dims, channels)
