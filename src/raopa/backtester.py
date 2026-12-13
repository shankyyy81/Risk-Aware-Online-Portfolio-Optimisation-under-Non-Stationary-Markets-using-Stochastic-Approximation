"""Event-driven daily backtester with 1-day execution delay and 2-day feedback delay.

Timing convention (close-to-close):
- Decision made at close t uses only data <= t.
- Trade executes at close t+1 against drifted weights w_tilde_{t+1},
  incurring cost_{t+1} = c * sum_{i in ETFs} |w_target_{t,i} - w_tilde_{t+1,i}|.
- The position earns return r_{t+2} from close t+1 to close t+2:
      R_net_{t+2} = (1 - cost_{t+1}) * (1 + w_target_t^T r_{t+2}) - 1
      L_{t+2}     = -R_net_{t+2}
- Feedback (r_{t+2}, R_net_{t+2}, L_{t+2}) is delivered to the strategy at close t+2.
  Therefore, at close t, the strategy learns only from decisions made at t-2 or earlier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from raopa.config import ALL_ASSETS, CASH_COL, DEFAULT_COST_BPS, ETF_TICKERS

N_ASSETS: int = len(ALL_ASSETS)
N_ETFS: int = len(ETF_TICKERS)
ETF_MASK: np.ndarray = np.array([a != CASH_COL for a in ALL_ASSETS], dtype=bool)


def validate_weights(w: np.ndarray, n_assets: int = N_ASSETS, tol: float = 1e-8) -> np.ndarray:
    """Validate that weights are finite, non-negative, and sum to 1."""
    arr = np.asarray(w, dtype=float)
    if arr.shape != (n_assets,):
        raise ValueError(f"Expected weight vector of shape ({n_assets},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Weights contain NaN or infinite values.")
    if np.any(arr < -tol):
        raise ValueError(f"Weights contain negative entry: min={arr.min():.3e}")
    total = float(arr.sum())
    if abs(total - 1.0) > tol:
        raise ValueError(f"Weights must sum to 1.0, got {total:.10f}")
    arr = np.clip(arr, 0.0, 1.0)
    return arr / arr.sum()


def drift_weights(w_prev: np.ndarray, asset_returns: np.ndarray) -> np.ndarray:
    """Compute pre-trade drifted weights after asset returns r:

        w_tilde = (w_prev * (1 + r)) / (1 + w_prev^T r).
    """
    w = np.asarray(w_prev, dtype=float)
    r = np.asarray(asset_returns, dtype=float)
    gross_factor = 1.0 + float(np.dot(w, r))
    if gross_factor <= 0.0:
        raise ValueError(f"Portfolio wiped out: 1 + w^T r = {gross_factor:.6f} <= 0")
    drifted = w * (1.0 + r) / gross_factor
    return drifted


def compute_turnover(w_new: np.ndarray, w_old: np.ndarray) -> float:
    """Compute one-way turnover across all instruments (ETFs + Cash):

        TO = 0.5 * sum_i |w_new,i - w_old,i|  in [0, 1].
    """
    return 0.5 * float(np.abs(np.asarray(w_new) - np.asarray(w_old)).sum())


def compute_transaction_cost(
    w_new: np.ndarray,
    w_old: np.ndarray,
    cost_rate: float,
    etf_mask: np.ndarray = ETF_MASK,
) -> float:
    """Compute fractional transaction cost on ETF legs only (0 cost on cash):

        cost = c * sum_{i in ETFs} |w_new,i - w_old,i|.

    Examples with c = 5 bps (0.0005):
    - 100% ETF A -> 100% Cash: 1x ETF traded -> cost = 5 bps (TO = 1.0).
    - 100% ETF A -> 100% ETF B: 2x ETF traded -> cost = 10 bps (TO = 1.0).
    """
    if cost_rate < 0.0:
        raise ValueError(f"cost_rate must be non-negative, got {cost_rate}")
    etf_traded = float(np.abs(np.asarray(w_new)[etf_mask] - np.asarray(w_old)[etf_mask]).sum())
    return float(cost_rate) * etf_traded


@dataclass
class Decision:
    """Output of a strategy at close t, queued for execution at close t+1."""

    target_weights: np.ndarray
    action_id: int | None = None
    decision_date: pd.Timestamp | None = None
    info: dict[str, Any] = field(default_factory=dict)


class Strategy(Protocol):
    """Interface implemented by all benchmarks and learning allocators."""

    def on_feedback(
        self,
        decision: Decision,
        realized_date: pd.Timestamp,
        asset_returns: np.ndarray,
        net_return: float,
        net_loss: float,
    ) -> None:
        """Receive delayed feedback at close t for the decision made at t-2."""
        ...

    def decide(
        self,
        date: pd.Timestamp,
        t_idx: int,
        held_weights: np.ndarray,
        cost_rate: float,
    ) -> Decision:
        """Choose target weights at close t using only data <= t."""
        ...


@dataclass
class BacktestResult:
    """Full daily log and weight histories produced by `run_backtest`."""

    daily: pd.DataFrame
    held_weights: pd.DataFrame
    target_weights: pd.DataFrame


def run_backtest(
    returns: pd.DataFrame,
    strategy: Strategy,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    cost_bps: float = DEFAULT_COST_BPS,
    initial_weights: np.ndarray | None = None,
) -> BacktestResult:
    """Run a leak-free daily backtest over [start_date, end_date].

    Parameters
    ----------
    returns:
        Full aligned DataFrame of simple returns with columns ALL_ASSETS.
        May include history prior to `start_date` for lookback windows.
    strategy:
        Object implementing `on_feedback` and `decide`.
    start_date, end_date:
        Inclusive evaluation date range.
    cost_bps:
        One-way ETF trading cost in basis points (default 5.0 bps = 0.0005).
    initial_weights:
        Portfolio weights held entering `start_date`. Defaults to 100% CASH.
    """
    if list(returns.columns) != list(ALL_ASSETS):
        raise ValueError(f"Expected columns {list(ALL_ASSETS)}, got {list(returns.columns)}")

    cost_rate = float(cost_bps) / 10_000.0
    if initial_weights is None:
        w_held = np.zeros(N_ASSETS, dtype=float)
        w_held[ALL_ASSETS.index(CASH_COL)] = 1.0
    else:
        w_held = validate_weights(initial_weights)

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    eval_mask = (returns.index >= start_ts) & (returns.index <= end_ts)
    eval_positions = np.flatnonzero(eval_mask)
    if len(eval_positions) == 0:
        raise ValueError(f"No trading dates in [{start_date}, {end_date}].")

    ret_values = returns.to_numpy(dtype=float)
    dates = returns.index

    wealth = 1.0  # Pre-trade wealth V_t^-
    pending_exec: Decision | None = None
    pending_feedback: Decision | None = None
    last_exec_cost: float = 0.0

    daily_records: list[dict[str, Any]] = []
    held_weight_rows: list[np.ndarray] = []
    target_weight_rows: list[np.ndarray] = []

    for pos in eval_positions:
        date_t = dates[pos]
        r_t = ret_values[pos]

        # 1. Portfolio gross return and drift over (t-1 -> t)
        gross_ret = float(np.dot(w_held, r_t))
        w_drifted = drift_weights(w_held, r_t)

        # 2. Realised net return & loss pairing execution cost at t-1 with return at t
        net_ret = (1.0 - last_exec_cost) * (1.0 + gross_ret) - 1.0
        net_loss = -net_ret
        wealth *= 1.0 + net_ret

        # 3. Deliver delayed feedback for decision made at t-2 (executed at t-1)
        if pending_feedback is not None:
            strategy.on_feedback(
                decision=pending_feedback,
                realized_date=date_t,
                asset_returns=r_t.copy(),
                net_return=net_ret,
                net_loss=net_loss,
            )

        # 4. Execute yesterday's pending decision (made at t-1) at today's close t
        if pending_exec is not None:
            w_exec = validate_weights(pending_exec.target_weights)
            exec_cost = compute_transaction_cost(w_exec, w_drifted, cost_rate)
            turnover = compute_turnover(w_exec, w_drifted)
            w_held = w_exec.copy()
            executed_action = pending_exec.action_id
            pending_feedback = pending_exec
            last_exec_cost = exec_cost
        else:
            exec_cost = 0.0
            turnover = 0.0
            w_held = w_drifted.copy()
            executed_action = None
            pending_feedback = None
            last_exec_cost = 0.0

        # 5. Make today's decision at close t (queued for execution at close t+1)
        decision = strategy.decide(
            date=date_t,
            t_idx=int(pos),
            held_weights=w_held.copy(),
            cost_rate=cost_rate,
        )
        decision.target_weights = validate_weights(decision.target_weights)
        if decision.decision_date is None:
            decision.decision_date = date_t
        pending_exec = decision

        # 6. Record daily log
        rec: dict[str, Any] = {
            "date": date_t,
            "gross_return": gross_ret,
            "net_return": net_ret,
            "net_loss": net_loss,
            "exec_cost": exec_cost,
            "turnover": turnover,
            "wealth": wealth,
            "executed_action": executed_action,
            "decided_action": decision.action_id,
        }
        if decision.info:
            for k, v in decision.info.items():
                if k not in rec:
                    rec[k] = v
        daily_records.append(rec)
        held_weight_rows.append(w_held.copy())
        target_weight_rows.append(decision.target_weights.copy())

    eval_dates = dates[eval_positions]
    daily_df = pd.DataFrame(daily_records).set_index("date")
    held_df = pd.DataFrame(held_weight_rows, index=eval_dates, columns=list(ALL_ASSETS))
    target_df = pd.DataFrame(target_weight_rows, index=eval_dates, columns=list(ALL_ASSETS))

    return BacktestResult(daily=daily_df, held_weights=held_df, target_weights=target_df)
