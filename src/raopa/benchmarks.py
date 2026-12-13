"""Benchmark strategies: single-action portfolios and non-contextual Hedge."""

from __future__ import annotations

import numpy as np
import pandas as pd

from raopa.actions import ACTION_NAMES, CASH_IDX, N_ACTIONS, ActionEngine
from raopa.backtester import Decision


class SingleActionStrategy:
    """Always allocates to one fixed candidate action (EW, MV, MOM, or CASH)."""

    def __init__(self, action_id: int, action_engine: ActionEngine) -> None:
        if not (0 <= action_id < N_ACTIONS):
            raise ValueError(f"action_id must be in 0..{N_ACTIONS - 1}, got {action_id}")
        self.action_id = int(action_id)
        self.name = ACTION_NAMES[self.action_id]
        self.action_engine = action_engine

    def on_feedback(
        self,
        decision: Decision,
        realized_date: pd.Timestamp,
        asset_returns: np.ndarray,
        net_return: float,
        net_loss: float,
    ) -> None:
        # Static benchmark does not learn from feedback.
        pass

    def decide(
        self,
        date: pd.Timestamp,
        t_idx: int,
        held_weights: np.ndarray,
        cost_rate: float,
    ) -> Decision:
        action_weights = self.action_engine.get_action_weights(t_idx)
        return Decision(
            target_weights=action_weights[self.action_id].copy(),
            action_id=self.action_id,
            decision_date=date,
        )


def hedge_update(probs: np.ndarray, rewards: np.ndarray, eta: float) -> np.ndarray:
    """Multiplicative-weights (Hedge) update with log-sum-exp numerical stability:

        p_k <- p_k * exp(eta * y_k) / sum_j p_j * exp(eta * y_j).
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(rewards, dtype=float)
    log_p = np.log(np.clip(p, 1e-300, 1.0)) + float(eta) * y
    log_p -= np.max(log_p)
    unnorm = np.exp(log_p)
    return unnorm / np.sum(unnorm)


class HedgeStrategy:
    """Non-contextual online learning (Hedge) over the 4 actions.

    Maintains a probability vector p in Delta^4 and outputs the convex blend
        w_target_t = sum_k p_k * w_{k,t}.
    Updates p using 2-day delayed full-information excess returns y_{k,t-2}.
    """

    def __init__(self, action_engine: ActionEngine, eta: float = 10.0) -> None:
        if eta < 0.0:
            raise ValueError(f"Hedge learning rate eta must be >= 0, got {eta}")
        self.action_engine = action_engine
        self.eta = float(eta)
        self.probs = np.full(N_ACTIONS, 1.0 / N_ACTIONS, dtype=float)

    def on_feedback(
        self,
        decision: Decision,
        realized_date: pd.Timestamp,
        asset_returns: np.ndarray,
        net_return: float,
        net_loss: float,
    ) -> None:
        action_weights = decision.info["action_weights"]
        r_cash = float(asset_returns[CASH_IDX])
        # Full-information excess return of every action k
        excess_rewards = action_weights @ asset_returns - r_cash
        self.probs = hedge_update(self.probs, excess_rewards, self.eta)

    def decide(
        self,
        date: pd.Timestamp,
        t_idx: int,
        held_weights: np.ndarray,
        cost_rate: float,
    ) -> Decision:
        action_weights = self.action_engine.get_action_weights(t_idx)
        blended = self.probs @ action_weights  # shape (11,)
        dominant_action = int(np.argmax(self.probs))
        info = {
            "action_weights": action_weights,
            "hedge_p_ew": float(self.probs[0]),
            "hedge_p_mv": float(self.probs[1]),
            "hedge_p_mom": float(self.probs[2]),
            "hedge_p_cash": float(self.probs[3]),
        }
        return Decision(
            target_weights=blended,
            action_id=dominant_action,
            decision_date=date,
            info=info,
        )
