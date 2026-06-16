"""
Train, persist, load, and query a direction model for serving.

The served model is the same ``SklearnDirectionModel`` used by the walk-forward
backtest strategies, fitted once on a price history and saved with joblib. At
serve time we build causal features from incoming prices and predict the most
recent bar — no retraining, no lookahead (features use past prices only).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.ml import (
    FEATURE_NAMES,
    SklearnDirectionModel,
    gradient_boost_factory,
    logistic_factory,
    make_features,
    make_labels,
)

# Models that can be served (torch-free, so the image stays small).
FACTORIES = {
    "ml_logistic": logistic_factory,
    "ml_gradient_boost": gradient_boost_factory,
}

# Minimum prices needed to form at least one complete feature row (longest
# look-back is the 50-bar moving average).
MIN_PRICES = 60


@dataclass
class ServedModel:
    """A fitted model plus the metadata needed to serve and describe it."""

    model: SklearnDirectionModel
    model_name: str
    horizon: int
    feature_names: List[str]
    trained_at: str
    n_train: int


def synthetic_prices(n: int = 600, seed: int = 0) -> pd.Series:
    """Deterministic AR(1)-momentum price series (no network needed).

    Used as the default training data so the service is self-contained and the
    Docker image builds offline.
    """
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 0.01, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.15 * r[t - 1] + eps[t]
    px = 100.0 * np.exp(np.cumsum(r))
    return pd.Series(px, index=pd.date_range("2014-01-01", periods=n, freq="B"))


def train(prices: pd.Series, model_name: str = "ml_logistic",
          horizon: int = 1, seed: int = 0) -> ServedModel:
    """Fit a direction model on a price history."""
    if model_name not in FACTORIES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(FACTORIES)}"
        )
    feats = make_features(prices).dropna()
    labels = make_labels(prices, horizon).reindex(feats.index)
    train_pos = np.where(labels.notna().to_numpy())[0]
    if len(train_pos) < MIN_PRICES:
        raise ValueError("not enough labeled history to train a model")

    model = SklearnDirectionModel(FACTORIES[model_name], seed=seed)
    model.fit(feats, labels, train_pos)
    return ServedModel(
        model=model,
        model_name=model_name,
        horizon=horizon,
        feature_names=list(FEATURE_NAMES),
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        n_train=int(len(train_pos)),
    )


def save(served: ServedModel, path: str | Path) -> None:
    import joblib

    joblib.dump(served, Path(path))


def load(path: str | Path) -> ServedModel:
    import joblib

    return joblib.load(Path(path))


def predict_from_prices(served: ServedModel, prices: pd.Series,
                        band: float = 0.0) -> dict:
    """Predict the next-bar direction from a recent price window.

    Returns a dict with the signal in {-1, 0, +1}, P(up), and context. ``band``
    sends low-confidence predictions (|P(up) - 0.5| <= band) to flat.
    """
    if len(prices) < MIN_PRICES:
        raise ValueError(f"need at least {MIN_PRICES} prices, got {len(prices)}")

    feats = make_features(pd.Series(np.asarray(prices, dtype=float))).dropna()
    if feats.empty:
        raise ValueError("not enough valid price history to form features")

    last = np.array([len(feats) - 1])
    prob_up = float(served.model.predict(feats, last)[0])
    if prob_up > 0.5 + band:
        signal = 1
    elif prob_up < 0.5 - band:
        signal = -1
    else:
        signal = 0
    return {
        "signal": signal,
        "prob_up": prob_up,
        "model": served.model_name,
        "horizon": served.horizon,
        "n_prices": int(len(prices)),
    }
