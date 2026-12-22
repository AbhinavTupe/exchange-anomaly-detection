"""Shared dataset container and download helper."""
from __future__ import annotations

import os
import ssl
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Series:
    name: str
    train: np.ndarray  # (T_train, channels), treated as normal
    test: np.ndarray  # (T_test, channels), follows train in time
    labels: np.ndarray  # (T_test,) 0/1 point labels
    step_seconds: int
    period: int  # samples per day, for time-of-day features
    event_dims: list[int] | None = field(default=None)  # channels affected per labeled event, if known
    event_channels: list[list[int]] | None = field(default=None)  # which channels, per labeled event


def _ssl_context() -> ssl.SSLContext:
    bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=bundle) if bundle else ssl.create_default_context()


def download(url: str, dest: Path, retries: int = 3) -> None:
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
