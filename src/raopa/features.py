"""Market context features x_t and warm-up-only standardization.

Raw features at close t (using only data <= t):
  1. SPY 21-day cumulative return:  prod_{s=t-20..t}(1 + r_SPY,s) - 1
  2. SPY 21-day realized volatility: sample std (ddof=1) of r_SPY over t-20..t
  3. Average 63-day pairwise ETF correlation: mean of 45 off-diagonal pairs over t-62..t
  4. SPY drawdown from 252-day high: P_SPY,t / max_{s in [t-251, t]} P_SPY,s - 1

Standardization:
  Mean and std of the 4 raw features are fit strictly on the warm-up period
  (WARMUP_START..WARMUP_END, after 252-day lookbacks become valid).
  Then an intercept 1.0 is prepended so x_t in R^5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from raopa.backtester import N_ETFS
from raopa.config import ALL_ASSETS, ETF_TICKERS, WARMUP_END, WARMUP_START

FEATURE_NAMES: tuple[str, ...] = (
    "intercept",
    "spy_ret_21d",
    "spy_vol_21d",
    "avg_corr_63d",
    "spy_dd_252d",
)
SPY_IDX: int = ETF_TICKERS.index("SPY")
FEATURE_LOOKBACK: int = 252


def compute_raw_features_at_t(
    etf_returns_upto_t: np.ndarray,
    spy_prices_upto_t: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 4 raw market-context features strictly from data <= t.

    Parameters
    ----------
    etf_returns_upto_t:
        2D array of shape (T_so_far, 10) of ETF simple returns through close t.
        Must have T_so_far >= 252.
    spy_prices_upto_t:
        Optional 1D array of SPY prices aligned to `etf_returns_upto_t`.
        If omitted, reconstructed cumulatively from `etf_returns_upto_t[:, SPY_IDX]`,
        which yields the exact same 252-day drawdown ratio.
    """
    n_obs = etf_returns_upto_t.shape[0]
    if n_obs < FEATURE_LOOKBACK:
        raise ValueError(
            f"Need at least {FEATURE_LOOKBACK} return rows for features, got {n_obs}"
        )

    spy_r = etf_returns_upto_t[:, SPY_IDX]

    # 1. SPY 21-day cumulative return
    spy_ret_21d = float(np.prod(1.0 + spy_r[-21:]) - 1.0)

    # 2. SPY 21-day realized volatility (sample std)
    spy_vol_21d = float(np.std(spy_r[-21:], ddof=1))

    # 3. Average 63-day pairwise ETF correlation (45 off-diagonal pairs)
    corr_mat = np.corrcoef(etf_returns_upto_t[-63:], rowvar=False)
    iu = np.triu_indices(N_ETFS, k=1)
    avg_corr_63d = float(np.mean(corr_mat[iu]))

    # 4. SPY drawdown from 252-day high (using prices or cumulative wealth over last 252 days)
    if spy_prices_upto_t is not None:
        p_win = spy_prices_upto_t[-FEATURE_LOOKBACK:]
    else:
        p_win = np.cumprod(1.0 + spy_r[-FEATURE_LOOKBACK:])
    spy_dd_252d = float(p_win[-1] / np.max(p_win) - 1.0)

    return np.array([spy_ret_21d, spy_vol_21d, avg_corr_63d, spy_dd_252d], dtype=float)


class ContextEngine:
    """Causal market-context provider with warm-up-only standardization."""

    def __init__(
        self,
        returns: pd.DataFrame,
        prices: pd.DataFrame | None = None,
        warmup_start: str | pd.Timestamp = WARMUP_START,
        warmup_end: str | pd.Timestamp = WARMUP_END,
        intercept_only: bool = False,
    ) -> None:
        if list(returns.columns) != list(ALL_ASSETS):
            raise ValueError(f"Expected columns {list(ALL_ASSETS)}, got {list(returns.columns)}")
        self.intercept_only = bool(intercept_only)
        self.dim = 1 if self.intercept_only else len(FEATURE_NAMES)
        self._etf_returns = returns.iloc[:, :N_ETFS].to_numpy(dtype=float)
        self._spy_prices = (
            prices.reindex(returns.index)["SPY"].to_numpy(dtype=float)
            if prices is not None
            else None
        )
        self._dates = returns.index
        self._cache: dict[int, np.ndarray] = {}

        # Fit standardization strictly on valid warm-up dates
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        if not self.intercept_only:
            self._fit_warmup_scaler(pd.Timestamp(warmup_start), pd.Timestamp(warmup_end))

    def _fit_warmup_scaler(
        self,
        warmup_start: pd.Timestamp,
        warmup_end: pd.Timestamp,
    ) -> None:
        mask = (self._dates >= warmup_start) & (self._dates <= warmup_end)
        positions = [int(i) for i in np.flatnonzero(mask) if i >= FEATURE_LOOKBACK - 1]
        if len(positions) < 2:
            raise ValueError(
                f"Insufficient valid warm-up observations ({len(positions)}) "
                f"in [{warmup_start.date()}, {warmup_end.date()}] after {FEATURE_LOOKBACK}-day lookback."
            )
        raw_mat = np.vstack([self._compute_raw(pos) for pos in positions])
        self.mean_ = np.mean(raw_mat, axis=0)
        self.std_ = np.std(raw_mat, axis=0, ddof=1)
        if np.any(self.std_ <= 0.0):
            raise ValueError(f"Zero variance warm-up feature encountered: std={self.std_}")

    def _compute_raw(self, t_idx: int) -> np.ndarray:
        spy_p = self._spy_prices[: t_idx + 1] if self._spy_prices is not None else None
        return compute_raw_features_at_t(self._etf_returns[: t_idx + 1], spy_p)

    def get_context(self, t_idx: int) -> np.ndarray:
        """Return context vector x_t (length 5, or length 1 if intercept_only)."""
        if self.intercept_only:
            return np.array([1.0], dtype=float)
        if t_idx in self._cache:
            return self._cache[t_idx].copy()
        raw = self._compute_raw(t_idx)
        assert self.mean_ is not None and self.std_ is not None
        standardized = (raw - self.mean_) / self.std_
        x = np.concatenate(([1.0], standardized))
        self._cache[t_idx] = x
        return x.copy()
