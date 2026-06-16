"""
FastAPI prediction service for the trained signal model.

Endpoints:
    GET  /health   -- liveness/readiness probe
    GET  /model    -- metadata about the loaded model
    POST /predict  -- {"prices": [...]} -> {"signal", "prob_up", ...}

The model is loaded once at startup. If ``MODEL_PATH`` points to a saved
artifact it is loaded; otherwise a default model is trained on a deterministic
synthetic series so the service (and Docker image) is fully self-contained.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.serving import model_store
from src.serving.model_store import MIN_PRICES, ServedModel

_state: dict[str, Optional[ServedModel]] = {"served": None}


def _load_or_train() -> ServedModel:
    path = os.environ.get("MODEL_PATH")
    if path and Path(path).exists():
        return model_store.load(path)
    name = os.environ.get("MODEL_NAME", "ml_logistic")
    return model_store.train(model_store.synthetic_prices(), model_name=name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["served"] = _load_or_train()
    yield
    _state["served"] = None


app = FastAPI(
    title="finlib signal service",
    version="0.1.0",
    description="Serves the trained next-bar direction model over HTTP.",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    prices: List[float] = Field(
        ...,
        min_length=MIN_PRICES,
        description=f"Recent close prices, oldest to newest (>= {MIN_PRICES}).",
    )


class PredictResponse(BaseModel):
    signal: int
    prob_up: float
    model: str
    horizon: int
    n_prices: int


def _served() -> ServedModel:
    served = _state["served"]
    if served is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return served


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state["served"] is not None}


@app.get("/model")
def model_info() -> dict:
    served = _served()
    return {
        "model": served.model_name,
        "horizon": served.horizon,
        "features": served.feature_names,
        "trained_at": served.trained_at,
        "n_train": served.n_train,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict:
    served = _served()
    import pandas as pd

    try:
        return model_store.predict_from_prices(served, pd.Series(req.prices))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
