"""Data acquisition, snapshot freezing, and return calculation.

Rules enforced here:
- Daily adjusted close prices from Yahoo Finance for the 10 ETFs.
- Daily 3-month US Treasury bill yield (DGS3MO) from FRED.
- No interpolation of missing ETF prices (drop incomplete dates).
- T-bill rate is forward-filled onto equity trading days (bond holidays)
  and lagged by 1 day when computing day-t simple cash return:
      r_cash,t = (1 + R_ann,t-1)^(1/252) - 1
- Frozen snapshot stores retrieval timestamp, tickers, and SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from raopa.config import (
    ALL_ASSETS,
    CASH_COL,
    DATA_END,
    DATA_START,
    DEFAULT_SNAPSHOT_DIR,
    ETF_TICKERS,
    FRED_CSV_URL,
    FRED_TBILL_SERIES,
    TRADING_DAYS_PER_YEAR,
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_etf_prices(
    tickers: tuple[str, ...] = ETF_TICKERS,
    start: str = DATA_START,
    end: str = DATA_END,
) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance.

    Note: yfinance treats `end` as exclusive, so we add 1 calendar day.
    Missing prices are NOT interpolated; rows with any missing/non-positive
    ETF price are dropped.
    """
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        list(tickers),
        start=start,
        end=end_exclusive,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" not in raw.columns.get_level_values(0):
            raise KeyError("'Adj Close' not found in Yahoo Finance response.")
        prices = raw["Adj Close"].copy()
    else:
        prices = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})

    prices = prices.loc[:, list(tickers)]
    failed = [c for c in tickers if prices[c].isna().all()]
    if failed:
        raise RuntimeError(f"Failed to download prices for tickers: {failed}")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"
    prices = prices.sort_index()
    prices = prices.loc[(prices.index >= pd.Timestamp(start)) & (prices.index <= pd.Timestamp(end))]

    # Drop any date with missing or non-positive prices (no interpolation).
    prices = prices.dropna(how="any")
    if (prices <= 0).any().any():
        bad_mask = (prices <= 0).any(axis=1)
        prices = prices.loc[~bad_mask]

    return prices.astype(float)


def download_fred_tbill(
    url: str = FRED_CSV_URL,
    series_id: str = FRED_TBILL_SERIES,
    timeout: int = 30,
) -> pd.Series:
    """Download daily annualized 3-month T-bill yield (%) from FRED."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), na_values=["."])
    date_col = df.columns[0]
    val_col = series_id if series_id in df.columns else df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    series = df.set_index(date_col)[val_col].astype(float).sort_index()
    series.index.name = "Date"
    series.name = series_id
    return series


def tbill_yield_to_daily_return(
    tbill_annual_pct: pd.Series,
    trading_dates: pd.DatetimeIndex,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Align annualized T-bill yield (%) to equity trading dates and convert to daily simple return.

    Steps:
    1. Reindex onto the union of FRED dates and equity trading dates, then
       forward-fill (so bond-market holidays carry the last known rate; never backfill).
    2. Select `trading_dates`.
    3. Shift by 1 trading day so day t's cash return uses the yield known at close t-1:
           r_cash,t = (1 + R_ann,t-1)^(1/252) - 1.
    """
    union_idx = tbill_annual_pct.index.union(trading_dates).sort_values()
    aligned = tbill_annual_pct.reindex(union_idx).ffill().reindex(trading_dates)
    lagged_decimal = aligned.shift(1) / 100.0
    if (1.0 + lagged_decimal.dropna() <= 0).any():
        raise ValueError("Invalid annualized T-bill yield <= -100%.")
    daily_ret = (1.0 + lagged_decimal) ** (1.0 / trading_days_per_year) - 1.0
    daily_ret.name = CASH_COL
    return daily_ret


def compute_simple_returns(
    prices: pd.DataFrame,
    tbill_annual_pct: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Compute aligned daily simple returns for all 10 ETFs plus CASH.

    Returns a DataFrame with columns ALL_ASSETS and no NaNs (the first price
    date is dropped because simple return requires P_{t-1}).
    """
    missing_cols = [c for c in ETF_TICKERS if c not in prices.columns]
    if missing_cols:
        raise ValueError(f"Missing ETF columns in prices: {missing_cols}")

    etf_ret = prices.loc[:, list(ETF_TICKERS)].pct_change()
    cash_ret = tbill_yield_to_daily_return(
        tbill_annual_pct,
        prices.index,
        trading_days_per_year=trading_days_per_year,
    )
    returns = etf_ret.copy()
    returns[CASH_COL] = cash_ret
    returns = returns.loc[:, list(ALL_ASSETS)].dropna(how="any")
    return returns


def fetch_and_save_snapshot(
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    tickers: tuple[str, ...] = ETF_TICKERS,
    start: str = DATA_START,
    end: str = DATA_END,
) -> dict[str, Any]:
    """Download fresh Yahoo Finance & FRED data and save a frozen snapshot."""
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    prices = download_etf_prices(tickers=tickers, start=start, end=end)
    tbill = download_fred_tbill()
    returns = compute_simple_returns(prices, tbill)

    prices_path = snapshot_dir / "prices.csv"
    tbill_path = snapshot_dir / "tbill.csv"
    meta_path = snapshot_dir / "metadata.json"

    prices.to_csv(prices_path)
    tbill.to_frame().to_csv(tbill_path)

    metadata: dict[str, Any] = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "etf_tickers": list(tickers),
        "fred_series": FRED_TBILL_SERIES,
        "requested_start": start,
        "requested_end": end,
        "actual_price_start": prices.index.min().strftime("%Y-%m-%d"),
        "actual_price_end": prices.index.max().strftime("%Y-%m-%d"),
        "actual_return_start": returns.index.min().strftime("%Y-%m-%d"),
        "actual_return_end": returns.index.max().strftime("%Y-%m-%d"),
        "n_price_days": int(len(prices)),
        "n_return_days": int(len(returns)),
        "sha256": {
            "prices.csv": sha256_file(prices_path),
            "tbill.csv": sha256_file(tbill_path),
        },
        "survivorship_note": (
            "Choosing 10 liquid ETFs known to survive today introduces selection "
            "and survivorship bias. Results must be interpreted accordingly."
        ),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_snapshot(
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    verify_hash: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load the frozen snapshot and return (prices, returns, metadata)."""
    snapshot_dir = Path(snapshot_dir)
    prices_path = snapshot_dir / "prices.csv"
    tbill_path = snapshot_dir / "tbill.csv"
    meta_path = snapshot_dir / "metadata.json"

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if verify_hash:
        expected = metadata.get("sha256", {})
        for fname, path in [("prices.csv", prices_path), ("tbill.csv", tbill_path)]:
            actual = sha256_file(path)
            if expected.get(fname) != actual:
                raise ValueError(
                    f"Snapshot integrity check failed for {fname}: "
                    f"expected {expected.get(fname)}, got {actual}"
                )

    prices = pd.read_csv(prices_path, index_col="Date", parse_dates=True).sort_index()
    tbill_df = pd.read_csv(tbill_path, index_col="Date", parse_dates=True).sort_index()
    tbill = tbill_df.iloc[:, 0].astype(float)
    returns = compute_simple_returns(prices, tbill)
    return prices, returns, metadata
