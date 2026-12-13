"""Online linear learners (full-information and bandit) and contextual allocator strategy.

Models implemented:
1. DiscountedRidgeLearner (full-information):
   - Shared matrix A updated ONCE per newly observed context x:
       A   <- gamma * A + x x^T + (1 - gamma) * mu * I
   - Per-action reward vector b_k updated for every action k:
       b_k <- gamma * b_k + y_k * x
       theta_k = A^{-1} b_k
2. BanditDiscountedRidgeLearner (bandit feedback, optional LinUCB exploration):
   - Per-action matrix A_k and vector b_k.
   - On each observed step, all arms decay stale history at calendar rate gamma,
     while ONLY the chosen arm k receives the new observation (x, y_k):
       A_j <- gamma * A_j + (1 - gamma) * mu * I   for all j
       b_j <- gamma * b_j                          for all j
       A_k <- A_k + x x^T,   b_k <- b_k + y_k * x  for chosen k only
   - Prediction: x^T theta_k + ucb_alpha * sqrt(x^T A_k^{-1} x).
     * ucb_alpha == 0.0 -> strict Bandit Discounted Ridge ablation (H4).
     * ucb_alpha >  0.0 -> Discounted LinUCB baseline.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from raopa.actions import CASH_IDX, N_ACTIONS, ActionEngine
from raopa.backtester import Decision, compute_transaction_cost
from raopa.features import ContextEngine


class RiskControllerProtocol(Protocol):
    """Optional risk-control hook attached in Step 5."""

    @property
    def current_lambda(self) -> float: ...

    def update(self, net_loss: float) -> dict[str, float]: ...

    def action_penalties(self, t_idx: int, action_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (penalties, estimated_action_cvars), each of shape (K,)."""
        ...


class DiscountedRidgeLearner:
    """Full-information discounted ridge regression with shared design matrix A."""

    is_bandit: bool = False

    def __init__(
        self,
        dim: int,
        n_actions: int = N_ACTIONS,
        gamma: float = 0.995,
        mu: float = 10.0,
    ) -> None:
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if mu <= 0.0:
            raise ValueError(f"mu must be > 0, got {mu}")
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.mu = float(mu)

        self._eye = np.eye(self.dim, dtype=float)
        self.A: np.ndarray = self.mu * self._eye.copy()
        self.B: np.ndarray = np.zeros((self.n_actions, self.dim), dtype=float)
        self.theta: np.ndarray = np.zeros((self.n_actions, self.dim), dtype=float)
        self.n_updates: int = 0

    def update_full_info(self, x: np.ndarray, rewards: np.ndarray) -> None:
        """Update shared A once and all K action vectors b_k."""
        x_vec = np.asarray(x, dtype=float).reshape(self.dim)
        y_vec = np.asarray(rewards, dtype=float).reshape(self.n_actions)

        self.A = self.gamma * self.A + np.outer(x_vec, x_vec) + (1.0 - self.gamma) * self.mu * self._eye
        self.B = self.gamma * self.B + np.outer(y_vec, x_vec)
        # Solve A @ theta^T = B^T
        self.theta = np.linalg.solve(self.A, self.B.T).T
        self.n_updates += 1

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predicted excess return x^T theta_k for each action k."""
        x_vec = np.asarray(x, dtype=float).reshape(self.dim)
        return self.theta @ x_vec


class BanditDiscountedRidgeLearner:
    """Bandit-feedback discounted ridge learner (and Discounted LinUCB when ucb_alpha > 0)."""

    is_bandit: bool = True

    def __init__(
        self,
        dim: int,
        n_actions: int = N_ACTIONS,
        gamma: float = 0.995,
        mu: float = 10.0,
        ucb_alpha: float = 0.0,
    ) -> None:
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if mu <= 0.0:
            raise ValueError(f"mu must be > 0, got {mu}")
        if ucb_alpha < 0.0:
            raise ValueError(f"ucb_alpha must be >= 0, got {ucb_alpha}")
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.mu = float(mu)
        self.ucb_alpha = float(ucb_alpha)

        self._eye = np.eye(self.dim, dtype=float)
        self.A: np.ndarray = np.array([self.mu * self._eye.copy() for _ in range(self.n_actions)])
        self.B: np.ndarray = np.zeros((self.n_actions, self.dim), dtype=float)
        self.theta: np.ndarray = np.zeros((self.n_actions, self.dim), dtype=float)
        self.n_updates: int = 0

    def update_bandit(self, x: np.ndarray, action_id: int, reward: float) -> None:
        """Decay all arms at rate gamma, and incorporate (x, reward) into chosen arm only."""
        x_vec = np.asarray(x, dtype=float).reshape(self.dim)
        k = int(action_id)
        y_k = float(reward)

        # Uniform calendar discounting across all arms
        if self.gamma < 1.0:
            self.A = self.gamma * self.A + (1.0 - self.gamma) * self.mu * self._eye[None, :, :]
            self.B = self.gamma * self.B

        # Only the chosen arm observes (x, y_k)
        self.A[k] += np.outer(x_vec, x_vec)
        self.B[k] += y_k * x_vec

        # Recompute theta for all arms (if gamma < 1 all A_j/B_j changed; if gamma == 1 only arm k)
        arms_to_solve = range(self.n_actions) if self.gamma < 1.0 else (k,)
        for j in arms_to_solve:
            self.theta[j] = np.linalg.solve(self.A[j], self.B[j])
        self.n_updates += 1

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return x^T theta_k + ucb_alpha * sqrt(x^T A_k^{-1} x) for each action k."""
        x_vec = np.asarray(x, dtype=float).reshape(self.dim)
        mean_pred = self.theta @ x_vec
        if self.ucb_alpha == 0.0:
            return mean_pred
        bonus = np.zeros(self.n_actions, dtype=float)
        for k in range(self.n_actions):
            a_inv_x = np.linalg.solve(self.A[k], x_vec)
            quad = max(0.0, float(np.dot(x_vec, a_inv_x)))
            bonus[k] = self.ucb_alpha * np.sqrt(quad)
        return mean_pred + bonus


class ContextualAllocatorStrategy:
    """Online contextual (or intercept-only / bandit) allocator with optional risk control.

    Decision rule at close t:
        k_t = argmax_k { score_pred_k(x_t) - kappa * est_cost_k - risk_penalty_k }.
    """

    def __init__(
        self,
        action_engine: ActionEngine,
        context_engine: ContextEngine,
        learner: DiscountedRidgeLearner | BanditDiscountedRidgeLearner,
        kappa: float = 1.0,
        risk_controller: RiskControllerProtocol | None = None,
    ) -> None:
        if kappa < 0.0:
            raise ValueError(f"kappa must be >= 0, got {kappa}")
        self.action_engine = action_engine
        self.context_engine = context_engine
        self.learner = learner
        self.kappa = float(kappa)
        self.risk_controller = risk_controller
        self._last_risk_log: dict[str, float] = {}

    def on_feedback(
        self,
        decision: Decision,
        realized_date: pd.Timestamp,
        asset_returns: np.ndarray,
        net_return: float,
        net_loss: float,
    ) -> None:
        x_old = decision.info["context"]
        action_weights = decision.info["action_weights"]
        r_cash = float(asset_returns[CASH_IDX])
        excess_rewards = action_weights @ asset_returns - r_cash

        if self.learner.is_bandit:
            assert isinstance(self.learner, BanditDiscountedRidgeLearner)
            assert decision.action_id is not None
            self.learner.update_bandit(x_old, decision.action_id, float(excess_rewards[decision.action_id]))
        else:
            assert isinstance(self.learner, DiscountedRidgeLearner)
            self.learner.update_full_info(x_old, excess_rewards)

        if self.risk_controller is not None:
            self._last_risk_log = self.risk_controller.update(net_loss)

    def decide(
        self,
        date: pd.Timestamp,
        t_idx: int,
        held_weights: np.ndarray,
        cost_rate: float,
    ) -> Decision:
        x_t = self.context_engine.get_context(t_idx)
        action_weights = self.action_engine.get_action_weights(t_idx)
        pred = self.learner.predict(x_t)

        est_costs = np.array(
            [
                compute_transaction_cost(action_weights[k], held_weights, cost_rate)
                for k in range(N_ACTIONS)
            ],
            dtype=float,
        )

        if self.risk_controller is not None:
            risk_penalties, action_cvars = self.risk_controller.action_penalties(
                t_idx, action_weights
            )
        else:
            risk_penalties = np.zeros(N_ACTIONS, dtype=float)
            action_cvars = np.full(N_ACTIONS, np.nan, dtype=float)

        scores = pred - self.kappa * est_costs - risk_penalties
        chosen_k = int(np.argmax(scores))

        info: dict[str, object] = {
            "context": x_t,
            "action_weights": action_weights,
            "pred_ew": float(pred[0]),
            "pred_mv": float(pred[1]),
            "pred_mom": float(pred[2]),
            "pred_cash": float(pred[3]),
            "est_cost_chosen": float(est_costs[chosen_k]),
            "risk_pen_chosen": float(risk_penalties[chosen_k]),
            "action_cvar_chosen": float(action_cvars[chosen_k]),
        }
        info.update(self._last_risk_log)

        return Decision(
            target_weights=action_weights[chosen_k].copy(),
            action_id=chosen_k,
            decision_date=date,
            info=info,
        )
