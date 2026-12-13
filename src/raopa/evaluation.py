"""Performance metrics and paired block bootstrap inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from raopa.config import TRADING_DAYS_PER_YEAR
from raopa.risk import empirical_cvar


def compute_sharpe(net_returns: np.ndarray, cash_returns: np.ndarray) -> float:
    """Annualised Sharpe ratio over T-bills."""
    excess = np.asarray(net_returns, dtype=float) - np.asarray(cash_returns, dtype=float)
    std = float(np.std(excess, ddof=1))
    if std <= 0.0 or not np.isfinite(std):
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_max_drawdown(net_returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (<= 0) computed from simple net returns."""
    wealth = np.cumprod(1.0 + np.asarray(net_returns, dtype=float))
    running_max = np.maximum.accumulate(wealth)
    dd = wealth / running_max - 1.0
    return float(np.min(dd))


def compute_metrics(
    daily_df: pd.DataFrame,
    cash_returns: pd.Series,
    alpha: float = 0.95,
) -> dict[str, float]:
    """Compute all required portfolio performance and risk metrics."""
    net_ret = daily_df["net_return"].to_numpy(dtype=float)
    cash_ret = cash_returns.reindex(daily_df.index).to_numpy(dtype=float)
    losses = -net_ret
    n_days = len(net_ret)

    total_growth = float(np.prod(1.0 + net_ret))
    ann_ret = total_growth ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0 if total_growth > 0 else -1.0
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = compute_sharpe(net_ret, cash_ret)
    max_dd = compute_max_drawdown(net_ret)
    cvar_95 = empirical_cvar(losses, alpha=alpha)
    avg_daily_to = float(daily_df["turnover"].mean())
    ann_to = avg_daily_to * TRADING_DAYS_PER_YEAR
    avg_daily_cost_bps = float(daily_df["exec_cost"].mean() * 10_000.0)

    if "sa_exceeded" in daily_df.columns:
        exc_series = daily_df["sa_exceeded"].dropna()
        exceedance_rate = float(exc_series.mean()) if len(exc_series) > 0 else float("nan")
    else:
        exceedance_rate = float("nan")

    return {
        "n_days": float(n_days),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "cvar_95": cvar_95,
        "avg_daily_turnover": avg_daily_to,
        "ann_turnover": ann_to,
        "avg_daily_cost_bps": avg_daily_cost_bps,
        "exceedance_rate": exceedance_rate,
    }


def paired_block_bootstrap(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    cash_ret: np.ndarray,
    n_boot: int = 2000,
    block_len: int = 21,
    alpha_cvar: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired circular block bootstrap for differences in Sharpe ratio and daily 95% CVaR.

    Computes diff = metric(A) - metric(B).
    - Positive sharpe_diff means A has higher Sharpe than B.
    - Negative cvar_diff means A has lower (better) daily 95% CVaR than B.
    """
    a = np.asarray(ret_a, dtype=float)
    b = np.asarray(ret_b, dtype=float)
    c = np.asarray(cash_ret, dtype=float)
    n = len(a)
    if not (len(b) == n and len(c) == n):
        raise ValueError("ret_a, ret_b, and cash_ret must have equal length.")

    point_sharpe_diff = compute_sharpe(a, c) - compute_sharpe(b, c)
    point_cvar_diff = empirical_cvar(-a, alpha=alpha_cvar) - empirical_cvar(-b, alpha=alpha_cvar)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len)

    sharpe_diffs = np.empty(n_boot, dtype=float)
    cvar_diffs = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        a_b, b_b, c_b = a[idx], b[idx], c[idx]
        sharpe_diffs[i] = compute_sharpe(a_b, c_b) - compute_sharpe(b_b, c_b)
        cvar_diffs[i] = empirical_cvar(-a_b, alpha=alpha_cvar) - empirical_cvar(
            -b_b, alpha=alpha_cvar
        )

    s_lo, s_hi = np.percentile(sharpe_diffs, [2.5, 97.5])
    c_lo, c_hi = np.percentile(cvar_diffs, [2.5, 97.5])

    # Two-sided bootstrap p-value around zero
    s_p = float(2.0 * min(np.mean(sharpe_diffs <= 0.0), np.mean(sharpe_diffs >= 0.0)))
    c_p = float(2.0 * min(np.mean(cvar_diffs <= 0.0), np.mean(cvar_diffs >= 0.0)))

    return {
        "sharpe_diff": float(point_sharpe_diff),
        "sharpe_ci_lo": float(s_lo),
        "sharpe_ci_hi": float(s_hi),
        "sharpe_p": min(1.0, s_p),
        "cvar_diff": float(point_cvar_diff),
        "cvar_ci_lo": float(c_lo),
        "cvar_ci_hi": float(c_hi),
        "cvar_p": min(1.0, c_p),
    }
