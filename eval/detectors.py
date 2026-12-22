"""Detectors share one interface: ``fit(normal)`` then ``score(x, offset)``.

``offset`` is the absolute index of ``x[0]`` on the same clock as the training
data (needed by the seasonal detector). Higher score = more anomalous.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def _rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return a
    pad = np.concatenate([np.repeat(a[:1], w - 1, axis=0), a], axis=0)
    c = np.cumsum(pad, axis=0, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), c], axis=0)
    return ((c[w:] - c[:-w]) / w).astype(np.float32)


def _mad_scale(x: np.ndarray, med: np.ndarray, axis: int = 0) -> np.ndarray:
    mad = np.median(np.abs(x - med), axis=axis)
    return np.maximum.reduce(
        [1.4826 * mad, 0.05 * x.std(axis=axis), np.full_like(mad, 1e-3)]
    )


def aggregate(ch: np.ndarray, agg: str = "max", k: int = 3, smooth: int = 3) -> np.ndarray:
    """Collapse (T, channels) scores to (T,): max, mean, or mean of the top-k channels; then smooth."""
    if agg == "max":
        s = ch.max(axis=1)
    elif agg == "mean":
        s = ch.mean(axis=1)
    elif agg == "top":
        kk = min(k, ch.shape[1])
        s = np.partition(ch, -kk, axis=1)[:, -kk:].mean(axis=1)
    else:
        raise ValueError(agg)
    return _rolling_mean(s[:, None], smooth)[:, 0]


class Detector:
    name = "base"
    agg, k, smooth = "max", 3, 3
    has_channels = False

    def channel_scores(self, x: np.ndarray, offset: int) -> np.ndarray:
        raise NotImplementedError

    def score(self, x, offset):
        return aggregate(self.channel_scores(x, offset), self.agg, self.k, self.smooth)

    def fit(self, normal: np.ndarray, offset: int = 0) -> "Detector":
        raise NotImplementedError


class RobustZ(Detector):
    """Global per-channel median/MAD z-score; score = max over channels."""

    name = "robust_z"

    def __init__(self, smooth: int = 3):
        self.smooth = smooth

    def fit(self, normal, offset=0):
        self.med = np.median(normal, axis=0)
        self.scale = _mad_scale(normal, self.med)
        return self

    has_channels = True

    def channel_scores(self, x, offset):
        return np.abs(x - self.med) / self.scale


class SeasonalRobustZ(Detector):
    """Median/MAD per time-of-day slot (pooled over neighbouring slots)."""

    name = "seasonal_robust_z"

    def __init__(self, period: int = 1440, half_width: int = 5, smooth: int = 3):
        self.period, self.h, self.smooth = period, half_width, smooth

    def fit(self, normal, offset=0):
        p, h = self.period, self.h
        slots = (np.arange(len(normal)) + offset) % p
        self.med = np.zeros((p, normal.shape[1]), np.float32)
        self.scale = np.zeros_like(self.med)
        fallback_med = np.median(normal, axis=0)
        fallback_scale = _mad_scale(normal, fallback_med)
        for s in range(p):
            sel = np.isin(slots, [(s + k) % p for k in range(-h, h + 1)])
            if sel.sum() < 10:
                self.med[s], self.scale[s] = fallback_med, fallback_scale
                continue
            v = normal[sel]
            m = np.median(v, axis=0)
            self.med[s] = m
            self.scale[s] = np.maximum(_mad_scale(v, m), 0.5 * fallback_scale)
        return self

    has_channels = True

    def channel_scores(self, x, offset):
        slots = (np.arange(len(x)) + offset) % self.period
        return np.abs(x - self.med[slots]) / self.scale[slots]


class IForest(Detector):
    """Isolation Forest on raw values plus optional engineered features.

    Default (rolling mean + first difference) is the benchmark configuration.
    ``lags`` adds x[t-1], x[t-5]; ``tod`` adds time-of-day sin/cos.
    """

    name = "isolation_forest"

    def __init__(self, window: int = 10, n_estimators: int = 100, seed: int = 0,
                 roll: bool = True, diff: bool = True, lags: bool = False, tod: bool = False,
                 period: int = 1440):
        self.window, self.n, self.seed = window, n_estimators, seed
        self.roll, self.diff, self.lags, self.tod, self.period = roll, diff, lags, tod, period

    def _features(self, x, offset=0):
        parts = [x]
        if self.roll:
            parts.append(_rolling_mean(x, self.window))
        if self.diff:
            parts.append(np.diff(x, axis=0, prepend=x[:1]))
        if self.lags:
            for l in (1, 5):
                parts.append(np.concatenate([np.repeat(x[:1], l, axis=0), x[:-l]]))
        if self.tod:
            ang = 2 * np.pi * ((np.arange(len(x)) + offset) % self.period) / self.period
            parts.append(np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32))
        return np.hstack(parts)

    def fit(self, normal, offset=0):
        self.model = IsolationForest(
            n_estimators=self.n, random_state=self.seed, n_jobs=-1
        ).fit(self._features(normal, offset))
        return self

    def score(self, x, offset):
        return -self.model.score_samples(self._features(x, offset))


class ForecastResidual(Detector):
    """One LightGBM one-step-ahead forecaster per channel; score = max scaled residual.

    Features are causal: own lags, past rolling mean/std, time-of-day sin/cos.
    The model trains on the first 75% of the fit period; residual scale (MAD) is
    measured on the remaining 25% so it is out-of-sample.
    """

    name = "forecast_residual"
    LAGS = (1, 2, 3, 5, 10)

    def __init__(self, period: int = 1440, n_estimators: int = 60, smooth: int = 3, seed: int = 0):
        self.period, self.n, self.smooth, self.seed = period, n_estimators, smooth, seed

    def _feats(self, x, offset, c):
        col = x[:, c]
        padded = np.concatenate([np.repeat(col[:1], max(self.LAGS)), col])
        T = len(col)
        f = [padded[max(self.LAGS) - l : max(self.LAGS) - l + T] for l in self.LAGS]
        prev = f[0]  # x[t-1]
        rm = _rolling_mean(prev[:, None], 10)[:, 0]
        rv = _rolling_mean(((prev - rm) ** 2)[:, None], 10)[:, 0] ** 0.5
        ang = 2 * np.pi * ((np.arange(T) + offset) % self.period) / self.period
        return np.column_stack(f + [rm, rv, np.sin(ang), np.cos(ang)])

    def fit(self, normal, offset=0):
        import lightgbm as lgb

        cut = int(len(normal) * 0.75)
        self.models, self.scale = [], np.zeros(normal.shape[1], np.float32)
        for c in range(normal.shape[1]):
            X = self._feats(normal, offset, c)
            m = lgb.LGBMRegressor(
                n_estimators=self.n, num_leaves=15, learning_rate=0.1, subsample=0.8,
                subsample_freq=1, random_state=self.seed, n_jobs=4, verbose=-1,
            ).fit(X[:cut], normal[:cut, c])
            r = normal[cut:, c] - m.predict(X[cut:])
            self.scale[c] = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.05 * normal[:, c].std(), 1e-3)
            self.models.append(m)
        return self

    has_channels = True

    def channel_scores(self, x, offset):
        return np.column_stack([
            np.abs(x[:, c] - m.predict(self._feats(x, offset, c))) for c, m in enumerate(self.models)
        ]) / self.scale


class Autoencoder(Detector):
    """Small dense autoencoder (PyTorch) on flattened sliding windows.

    Score = reconstruction MSE of the window ending at t. Seeded, CPU only.
    """

    name = "autoencoder"

    def __init__(self, window: int = 10, hidden: int = 64, latent: int = 16,
                 epochs: int = 30, seed: int = 0):
        self.w, self.hidden, self.latent, self.epochs, self.seed = window, hidden, latent, epochs, seed

    def _windows(self, z):
        pad = np.concatenate([np.repeat(z[:1], self.w - 1, axis=0), z])
        idx = np.arange(len(z))[:, None] + np.arange(self.w)[None, :]
        return pad[idx].reshape(len(z), -1)

    def fit(self, normal, offset=0):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        self.mu, self.sd = normal.mean(0), np.maximum(normal.std(0), 1e-3)
        W = torch.from_numpy(self._windows((normal - self.mu) / self.sd).astype(np.float32))
        d = W.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.latent), nn.ReLU(),
            nn.Linear(self.latent, self.hidden), nn.ReLU(), nn.Linear(self.hidden, d),
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(W), generator=g)
            for i in range(0, len(W), 256):
                b = W[perm[i : i + 256]]
                opt.zero_grad()
                nn.functional.mse_loss(self.net(b), b).backward()
                opt.step()
        self.net.eval()
        return self

    has_channels = True
    agg, smooth = "mean", 1  # benchmark default: mean reconstruction error over all inputs

    def channel_scores(self, x, offset):
        import torch

        W = torch.from_numpy(self._windows((x - self.mu) / self.sd).astype(np.float32))
        with torch.no_grad():
            err = ((self.net(W) - W) ** 2).numpy()
        return err.reshape(len(x), self.w, -1).mean(axis=1)  # (T, channels)


REGISTRY = {c.name: c for c in (RobustZ, SeasonalRobustZ, IForest, ForecastResidual, Autoencoder)}


def make(name: str, period: int, **kwargs) -> Detector:
    """Instantiate a registered detector, passing the dataset's daily period if it takes one."""
    import inspect

    cls = REGISTRY[name]
    if "period" in inspect.signature(cls.__init__).parameters:
        kwargs.setdefault("period", period)
    return cls(**kwargs)
