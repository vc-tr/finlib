#!/usr/bin/env python3
"""
Train and persist a signal model for the serving API.

Usage:
    # Train on real data (Yahoo) and save an artifact
    python scripts/train_model.py --model ml_gradient_boost --symbol SPY --period 10y --out model.joblib

    # Train offline on a deterministic synthetic series (used in the Docker build)
    python scripts/train_model.py --synthetic --out model.joblib

The serving app loads the artifact when MODEL_PATH points to it.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.serving import model_store


def _fetch_prices(symbol: str, period: str):
    from src.pipeline.data_fetcher_yahoo import YahooDataFetcher

    fetcher = YahooDataFetcher(max_retries=2, retry_delay=1)
    df = fetcher.fetch_ohlcv(symbol, interval="1d", period=period).dropna()
    if df.empty:
        print(f"[ERROR] No data for {symbol} {period}")
        sys.exit(1)
    return df["close"]


def main() -> None:
    p = argparse.ArgumentParser(description="Train and save a signal model")
    p.add_argument("--model", default="ml_logistic",
                   choices=sorted(model_store.FACTORIES))
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--period", default="10y")
    p.add_argument("--synthetic", action="store_true",
                   help="Train on a deterministic offline series instead of Yahoo data")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--out", default="model.joblib")
    args = p.parse_args()

    if args.synthetic:
        prices = model_store.synthetic_prices()
        label = "synthetic AR(1) series"
    else:
        prices = _fetch_prices(args.symbol, args.period)
        label = f"{args.symbol} ({args.period})"

    served = model_store.train(prices, model_name=args.model, horizon=args.horizon)
    model_store.save(served, args.out)
    print(f"Trained {args.model} on {label}: {served.n_train} samples "
          f"({len(served.feature_names)} features) -> {args.out}")


if __name__ == "__main__":
    main()
