"""Unit tests for the data module (Step 1)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raopa.config import ALL_ASSETS, CASH_COL, DEFAULT_SNAPSHOT_DIR, ETF_TICKERS
from raopa.data import (
    compute_simple_returns,
    load_snapshot,
    sha256_file,
    tbill_yield_to_daily_return,
)


def _make_synthetic_data():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            ticker: np.linspace(100.0 + i, 104.0 + i, len(dates))
            for i, ticker in enumerate(ETF_TICKERS)
        },
        index=dates,
    )
    prices.index.name = "Date"
    # T-bill with a bond holiday (missing on day 3)
    tbill = pd.Series(
        [5.0, 5.0, np.nan, 4.0, 4.0],
        index=dates,
        name="DGS3MO",
    )
    return prices, tbill


def test_tbill_conversion_forward_fills_and_lags_without_lookahead():
    prices, tbill = _make_synthetic_data()
    daily_cash = tbill_yield_to_daily_return(tbill, prices.index, trading_days_per_year=252)

    # First day must be NaN because there is no t-1 rate
    assert np.isnan(daily_cash.iloc[0])

    # Day 1 uses Day 0 rate (5.0%)
    expected_5pct = (1.0 + 0.05) ** (1.0 / 252) - 1.0
    assert np.isclose(daily_cash.iloc[1], expected_5pct, rtol=1e-12)

    # Day 3 uses Day 2's forward-filled rate (still 5.0%, NOT Day 3's 4.0%)
    assert np.isclose(daily_cash.iloc[3], expected_5pct, rtol=1e-12)

    # Day 4 uses Day 3's rate (4.0%)
    expected_4pct = (1.0 + 0.04) ** (1.0 / 252) - 1.0
    assert np.isclose(daily_cash.iloc[4], expected_4pct, rtol=1e-12)


def test_compute_simple_returns_exact_and_no_nans():
    prices, tbill = _make_synthetic_data()
    returns = compute_simple_returns(prices, tbill)

    assert list(returns.columns) == list(ALL_ASSETS)
    assert len(returns) == len(prices) - 1
    assert not returns.isna().any().any()

    # Hand-check SPY simple return on second date: 101 / 100 - 1 = 0.01
    assert np.isclose(returns.loc[prices.index[1], "SPY"], 0.01, rtol=1e-12)


def test_snapshot_hash_verification_catches_tampering(tmp_path: Path):
    prices, tbill = _make_synthetic_data()
    prices_path = tmp_path / "prices.csv"
    tbill_path = tmp_path / "tbill.csv"
    meta_path = tmp_path / "metadata.json"

    prices.to_csv(prices_path)
    tbill.to_frame().to_csv(tbill_path)
    meta = {
        "sha256": {
            "prices.csv": sha256_file(prices_path),
            "tbill.csv": sha256_file(tbill_path),
        }
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Loads cleanly when untouched
    loaded_prices, loaded_returns, _ = load_snapshot(tmp_path, verify_hash=True)
    assert len(loaded_prices) == 5
    assert len(loaded_returns) == 4

    # Tamper with prices.csv -> must raise ValueError
    prices_path.write_text(prices_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_snapshot(tmp_path, verify_hash=True)


@pytest.mark.skipif(
    not (DEFAULT_SNAPSHOT_DIR / "metadata.json").exists(),
    reason="Frozen snapshot not yet downloaded",
)
def test_frozen_snapshot_integrity_and_coverage():
    prices, returns, meta = load_snapshot(DEFAULT_SNAPSHOT_DIR, verify_hash=True)
    assert list(prices.columns) == list(ETF_TICKERS)
    assert list(returns.columns) == list(ALL_ASSETS)
    assert not prices.isna().any().any()
    assert not returns.isna().any().any()
    assert (prices > 0).all().all()
    assert prices.index.is_monotonic_increasing
    assert prices.index.is_unique
    # Covers warm-up, dev, and locked test through 2026-11-30
    assert prices.index.min() <= pd.Timestamp("2005-01-03")
    assert prices.index.max() >= pd.Timestamp("2026-11-25")
    assert "survivorship_note" in meta
