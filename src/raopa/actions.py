"""Candidate action portfolios (all long-only, fully invested across 10 ETFs + Cash).

Actions (K = 4):
  0: EW   - Equal weight across the 10 ETFs (0% cash).
  1: MV   - Minimum variance over the 10 ETFs only (252-day Ledoit-Wolf covariance, 0% cash).
  2: MOM  - Equal weight (1/3 each) in the 3 ETFs with highest return from t-252 to t-21 (0% cash).
  3: CASH - 100% in the 3-month US Treasury bill instrument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from raopa.backtester import N_ASSETS, N_ETFS, validate_weights
from raopa.config import ALL_ASSETS, CASH_COL, TRADING_DAYS_PER_YEAR

ACTION_NAMES: tuple[str, ...] = ("EW", "MV", "MOM", "CASH")
ACTION_EW: int = 0
ACTION_MV: int = 1
ACTION_MOM: int = 2
ACTION_CASH: int = 3
N_ACTIONS: int = len(ACTION_NAMES)

CASH_IDX: int = ALL_ASSETS.index(CASH_COL)
MIN_LOOKBACK: int = TRADING_DAYS_PER_YEAR  # 252 trading days


def equal_weight_portfolio() -> np.ndarray:
    """Action 0: Equal weight across the 10 ETFs, 0 in cash."""
    w = np.zeros(N_ASSETS, dtype=float)
    w[:N_ETFS] = 1.0 / N_ETFS
    return w


def cash_portfolio() -> np.ndarray:
    """Action 3: 100% in cash (3-month T-bill)."""
    w = np.zeros(N_ASSETS, dtype=float)
    w[CASH_IDX] = 1.0
    return w


def min_variance_portfolio(etf_returns_window: np.ndarray) -> np.ndarray:
    """Action 1: Long-only minimum-variance portfolio over the 10 ETFs only.

    Uses Ledoit-Wolf shrinkage covariance on `etf_returns_window` (shape: N x 10).
    Cash weight is strictly 0.
    """
    if etf_returns_window.ndim != 2 or etf_returns_window.shape[1] != N_ETFS:
        raise ValueError(f"Expected shape (N, {N_ETFS}), got {etf_returns_window.shape}")
    if etf_returns_window.shape[0] < 2:
        raise ValueError("Need at least 2 observations to estimate covariance.")

    lw = LedoitWolf().fit(etf_returns_window)
    cov = np.asarray(lw.covariance_, dtype=float)
    # Symmetrize for numerical cleanliness
    cov = 0.5 * (cov + cov.T)

    # Scale covariance so SLSQP tolerances work well on small daily variances (~1e-4)
    scale = float(np.trace(cov)) / N_ETFS
    cov_scaled = cov / scale if scale > 0 else cov

    def obj(w_etf: np.ndarray) -> float:
        return float(w_etf @ cov_scaled @ w_etf)

    def grad(w_etf: np.ndarray) -> np.ndarray:
        return 2.0 * (cov_scaled @ w_etf)

    w0 = np.full(N_ETFS, 1.0 / N_ETFS, dtype=float)
    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N_ETFS,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Min-variance optimization failed: {res.message}")

    w_full = np.zeros(N_ASSETS, dtype=float)
    w_full[:N_ETFS] = np.clip(res.x, 0.0, 1.0)
    w_full[:N_ETFS] /= w_full[:N_ETFS].sum()
    return validate_weights(w_full)


def momentum_portfolio(
    etf_returns_upto_t: np.ndarray,
    lookback_start: int = 252,
    lookback_end: int = 21,
    top_k: int = 3,
) -> np.ndarray:
    """Action 2: Equal weight in the top-3 ETFs by cumulative return from t-252 to t-21.

    If `etf_returns_upto_t` has rows 0..t (inclusive), the product of (1 + r_s)
    over s = t - 251 .. t - 21 equals P_{t-21} / P_{t-252}.
    """
    n_obs = etf_returns_upto_t.shape[0]
    if n_obs < lookback_start:
        raise ValueError(
            f"Need at least {lookback_start} return rows for momentum, got {n_obs}"
        )
    # Rows corresponding to returns from t-252 close to t-21 close:
    # index t = n_obs - 1; start = t - (lookback_start - 1); stop (exclusive) = t - lookback_end + 1
    t = n_obs - 1
    start_idx = t - (lookback_start - 1)
    stop_idx = t - lookback_end + 1
    window = etf_returns_upto_t[start_idx:stop_idx]
    cum_ret = np.prod(1.0 + window, axis=0) - 1.0

    # Deterministic tie-breaking: stable sort descending by return
    top_indices = np.argsort(-cum_ret, kind="mergesort")[:top_k]
    w_full = np.zeros(N_ASSETS, dtype=float)
    w_full[top_indices] = 1.0 / top_k
    return validate_weights(w_full)


def compute_all_actions_at_t(etf_returns_upto_t: np.ndarray) -> np.ndarray:
    """Compute all 4 action weight vectors (shape: 4 x 11) using only ETF returns <= t."""
    if etf_returns_upto_t.shape[0] < MIN_LOOKBACK:
        raise ValueError(
            f"Need at least {MIN_LOOKBACK} return observations, got {etf_returns_upto_t.shape[0]}"
        )
    weights = np.zeros((N_ACTIONS, N_ASSETS), dtype=float)
    weights[ACTION_EW] = equal_weight_portfolio()
    weights[ACTION_MV] = min_variance_portfolio(etf_returns_upto_t[-MIN_LOOKBACK:])
    weights[ACTION_MOM] = momentum_portfolio(etf_returns_upto_t)
    weights[ACTION_CASH] = cash_portfolio()
    return weights


class ActionEngine:
    """Causal provider of the 4 candidate action portfolios at any index `t_idx`.

    Optionally caches computed weights per `t_idx` within a single `returns` DataFrame
    so multiple strategies on the same dataset do not redundantly solve Ledoit-Wolf + QP.
    """

    def __init__(self, returns: pd.DataFrame, cache: bool = True) -> None:
        if list(returns.columns) != list(ALL_ASSETS):
            raise ValueError(f"Expected columns {list(ALL_ASSETS)}, got {list(returns.columns)}")
        self._etf_returns = returns.iloc[:, :N_ETFS].to_numpy(dtype=float)
        self._cache_enabled = cache
        self._cache: dict[int, np.ndarray] = {}

    def get_action_weights(self, t_idx: int) -> np.ndarray:
        """Return (4, 11) array of action weights computed strictly from rows <= t_idx."""
        if self._cache_enabled and t_idx in self._cache:
            return self._cache[t_idx].copy()
        w = compute_all_actions_at_t(self._etf_returns[: t_idx + 1])
        if self._cache_enabled:
            self._cache[t_idx] = w
        return w.copy()
