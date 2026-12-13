"""Empirical CVaR estimation and online stochastic-approximation risk control.

Two distinct risk quantities are computed here:
1. Ex-ante action risk C_hat_{k,t}:
   Empirical 95% CVaR of hypothetical gross losses from applying action k's
   current weights w_{k,t} to the last 252 days of asset returns <= t.
2. Ex-post strategy risk C_t:
   Tracked online via constant-step-size stochastic approximation from the
   strategy's own realised net losses L_t:
       h   = eta + max(L - eta, 0) / (1 - alpha)      [using eta before update]
       C   <- C + beta_C * (h - C)
       eta <- eta + beta_eta * (1{L > eta} - (1 - alpha))
       lam <- clip(lam + rho * (C - B), 0, lam_max)

Note: The resulting penalty `lam * max(0, C_hat_{k,t} - B)` in the decision rule
is a heuristic with no theoretical guarantee of convergence or CVaR feasibility.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from raopa.actions import equal_weight_portfolio
from raopa.config import ALL_ASSETS, TRADING_DAYS_PER_YEAR, WARMUP_END, WARMUP_START


def empirical_var(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Exact finite-sample VaR at level alpha: l_(ceil(alpha * N))."""
    arr = np.asarray(losses, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1D array.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    sorted_l = np.sort(arr)
    m = int(np.ceil(alpha * sorted_l.size))  # 1-indexed order statistic
    return float(sorted_l[m - 1])


def empirical_cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Exact finite-sample Rockafellar-Uryasev empirical CVaR at level alpha.

    Matches min_eta { eta + (1 / ((1 - alpha) * N)) * sum_i max(l_i - eta, 0) }:
        CVaR_alpha = (1 / ((1 - alpha) * N)) * [ sum_{j=m+1}^N l_(j) + (m - alpha * N) * l_(m) ],
    where m = ceil(alpha * N).
    """
    arr = np.asarray(losses, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1D array.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    n = arr.size
    sorted_l = np.sort(arr)
    m = int(np.ceil(alpha * n))  # 1-indexed; 0-indexed boundary is m - 1
    tail_mass = (1.0 - alpha) * n
    boundary_weight = m - alpha * n
    tail_sum = float(np.sum(sorted_l[m:])) + boundary_weight * float(sorted_l[m - 1])
    return tail_sum / tail_mass


def warmup_ew_risk_init(
    returns: pd.DataFrame,
    alpha: float = 0.95,
    warmup_start: str | pd.Timestamp = WARMUP_START,
    warmup_end: str | pd.Timestamp = WARMUP_END,
) -> tuple[float, float]:
    """Compute initial (eta_0, C_0) from Equal-Weight daily gross losses over warm-up."""
    mask = (returns.index >= pd.Timestamp(warmup_start)) & (
        returns.index <= pd.Timestamp(warmup_end)
    )
    warm_ret = returns.loc[mask, list(ALL_ASSETS)].to_numpy(dtype=float)
    if warm_ret.shape[0] < 20:
        raise ValueError(f"Too few warm-up rows ({warm_ret.shape[0]}) for risk initialization.")
    w_ew = equal_weight_portfolio()
    ew_losses = -(warm_ret @ w_ew)
    return empirical_var(ew_losses, alpha=alpha), empirical_cvar(ew_losses, alpha=alpha)


class OnlineCVaRController:
    """Stochastic-approximation CVaR tracker and action-risk penalty module."""

    def __init__(
        self,
        returns: pd.DataFrame,
        eta_init: float,
        c_init: float,
        budget: float = 0.012,
        alpha: float = 0.95,
        beta_c: float = 0.02,
        beta_eta: float = 0.002,
        rho: float = 2.0,
        lambda_max: float = 5.0,
        lambda_init: float = 0.0,
        action_cvar_window: int = TRADING_DAYS_PER_YEAR,
    ) -> None:
        if list(returns.columns) != list(ALL_ASSETS):
            raise ValueError(f"Expected columns {list(ALL_ASSETS)}, got {list(returns.columns)}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if budget <= 0.0:
            raise ValueError(f"budget must be > 0, got {budget}")
        if beta_c <= 0.0 or beta_eta <= 0.0 or rho < 0.0 or lambda_max < 0.0:
            raise ValueError("Step sizes must be positive and rho, lambda_max >= 0.")

        self._returns = returns.to_numpy(dtype=float)
        self.alpha = float(alpha)
        self.budget = float(budget)
        self.beta_c = float(beta_c)
        self.beta_eta = float(beta_eta)
        self.rho = float(rho)
        self.lambda_max = float(lambda_max)
        self.action_cvar_window = int(action_cvar_window)

        self.eta: float = float(eta_init)
        self.cvar: float = float(c_init)
        self.lam: float = float(np.clip(lambda_init, 0.0, self.lambda_max))
        self._loss_window: deque[float] = deque(maxlen=self.action_cvar_window)

    @property
    def current_lambda(self) -> float:
        return self.lam

    def update(self, net_loss: float) -> dict[str, float]:
        """Update (C, eta, lambda) from one newly observed realised strategy net loss L."""
        L = float(net_loss)
        eta_prev = self.eta
        exceeded = 1.0 if L > eta_prev else 0.0

        # 1. Rockafellar-Uryasev sample h using eta BEFORE its update
        h = eta_prev + max(L - eta_prev, 0.0) / (1.0 - self.alpha)

        # 2. Constant-step-size SA updates
        self.cvar = self.cvar + self.beta_c * (h - self.cvar)
        self.eta = eta_prev + self.beta_eta * (exceeded - (1.0 - self.alpha))
        self.lam = float(np.clip(self.lam + self.rho * (self.cvar - self.budget), 0.0, self.lambda_max))

        # 3. Diagnostic 252-day rolling empirical CVaR
        self._loss_window.append(L)
        if len(self._loss_window) == self.action_cvar_window:
            rolling_cvar = empirical_cvar(np.array(self._loss_window, dtype=float), alpha=self.alpha)
        else:
            rolling_cvar = float("nan")

        return {
            "sa_eta": self.eta,
            "sa_cvar": self.cvar,
            "sa_lambda": self.lam,
            "sa_exceeded": exceeded,
            "rolling_cvar_252": rolling_cvar,
        }

    def action_penalties(
        self,
        t_idx: int,
        action_weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ex-ante action 95% CVaRs C_hat_{k,t} and risk penalties lam * max(0, C_hat - B)."""
        if t_idx + 1 < self.action_cvar_window:
            raise ValueError(
                f"Need {self.action_cvar_window} return rows for action CVaR, got {t_idx + 1}"
            )
        ret_win = self._returns[t_idx - self.action_cvar_window + 1 : t_idx + 1]
        n_actions = action_weights.shape[0]
        action_cvars = np.zeros(n_actions, dtype=float)
        for k in range(n_actions):
            hyp_losses = -(ret_win @ action_weights[k])
            action_cvars[k] = empirical_cvar(hyp_losses, alpha=self.alpha)

        penalties = self.lam * np.maximum(0.0, action_cvars - self.budget)
        return penalties, action_cvars
