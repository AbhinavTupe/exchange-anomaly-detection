"""Minimal scoring API around the robust_z detector.

    python -m service.train --machine machine-1-1      # writes models/model.pkl
    uvicorn service.app:app                             # serves /health, /score
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/model.pkl"))
app = FastAPI(title="Server anomaly scoring", version="1.0")
_bundle: dict | None = None


def load_bundle() -> dict:
    global _bundle
    path = MODEL_PATH
    if _bundle is None:
        if not path.exists():
            raise HTTPException(503, f"model not found at {path}; run python -m service.train")
        with open(path, "rb") as f:
            _bundle = pickle.load(f)  # trusted, locally produced file
    return _bundle


class ScoreRequest(BaseModel):
    values: list[list[float]]  # (T, channels), consecutive 1-minute samples
    top_channels: int = 3


class ScoreResponse(BaseModel):
    scores: list[float]
    threshold: float
    alarms: list[bool]
    top_channels: list[int]  # channels with the highest mean score over the alarm steps (or whole window)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None or MODEL_PATH.exists()}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    b = load_bundle()
    x = np.asarray(req.values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != b["n_channels"]:
        raise HTTPException(422, f"expected rows of {b['n_channels']} values")
    ch = b["detector"].channel_scores(x, offset=0)
    s = ch.max(axis=1)
    alarms = s > b["threshold"]
    sel = alarms if alarms.any() else np.ones(len(s), bool)
    top = np.argsort(-ch[sel].mean(axis=0))[: req.top_channels]
    return ScoreResponse(scores=s.tolist(), threshold=b["threshold"], alarms=alarms.tolist(), top_channels=top.tolist())
