"""Tests for the pairs-trading (statistical arbitrage) strategy."""

import numpy as np
import pandas as pd
import pytest

from src.strategies.stats.pairs_trading import PairsTradingStrategy


def test_single_asset_interface_raises() -> None:
    """The single-asset interface is unsupported and must fail loudly."""
    strat = PairsTradingStrategy()
    prices = pd.Series(np.arange(100, dtype=float))
    with pytest.raises(NotImplementedError):
        strat.generate_signals(prices)


def test_generate_pair_signals_on_cointegrated_pair() -> None:
    """Pair signals are produced and bounded to {-1, 0, 1}."""
    rng = np.random.RandomState(0)
    n = 300
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    base = np.cumsum(rng.normal(0, 1, n)) + 100.0
    price_a = pd.Series(base + rng.normal(0, 0.5, n), index=idx)
    price_b = pd.Series(base + rng.normal(0, 0.5, n), index=idx)

    strat = PairsTradingStrategy(lookback=30)
    signals, spread, hedge_ratio = strat.generate_pair_signals(price_a, price_b)

    assert set(signals.unique()).issubset({-1.0, 0.0, 1.0})
    assert len(signals) == n
    assert np.isfinite(hedge_ratio)
