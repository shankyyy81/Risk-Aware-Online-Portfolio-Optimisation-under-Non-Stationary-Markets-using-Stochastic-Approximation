"""Unit tests for empirical CVaR and online SA risk control (Step 5)."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from raopa.actions import ACTION_CASH, ActionEngine
from raopa.backtester import N_ETFS, run_backtest
from raopa.config import ALL_ASSETS
from raopa.features import ContextEngine
from raopa.learner import ContextualAllocatorStrategy, DiscountedRidgeLearner
from raopa.risk import (
    OnlineCVaRController,
    empirical_cvar,
    empirical_var,
    warmup_ew_risk_init,
)


def _make_synthetic_returns(n_days: int = 360, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2005-01-03", periods=n_days)
    etf_ret = rng.normal(0.0003, 0.015, size=(n_days, N_ETFS))
    cash_ret = np.full((n_days, 1), 0.0001)
    return pd.DataFrame(np.hstack([etf_ret, cash_ret]), index=dates, columns=list(ALL_ASSETS))


def test_empirical_cvar_hand_worked_integer_and_fractional_tails():
    # Case 1 (integer tail): N=10, alpha=0.80 -> (1-alpha)*N = 2 worst losses: 9 and 10 -> mean = 9.5
    losses_10 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    assert np.isclose(empirical_var(losses_10, alpha=0.80), 8.0)
    assert np.isclose(empirical_cvar(losses_10, alpha=0.80), 9.5, rtol=1e-12)

    # Case 2 (fractional tail): N=10, alpha=0.95 -> (1-alpha)*N = 0.5 -> only worst loss 10
    assert np.isclose(empirical_cvar(losses_10, alpha=0.95), 10.0, rtol=1e-12)

    # Case 3 (N=252, alpha=0.95 -> 12.6 tail): verify exact match with Rockafellar-Uryasev min_eta
    rng = np.random.default_rng(123)
    losses_252 = rng.normal(0.0, 0.012, size=252)
    cvar_closed = empirical_cvar(losses_252, alpha=0.95)

    def ru_obj(eta: float) -> float:
        return eta + float(np.mean(np.maximum(losses_252 - eta, 0.0))) / 0.05

    res = minimize_scalar(ru_obj, bounds=(-0.1, 0.1), method="bounded", options={"xatol": 1e-12})
    assert np.isclose(cvar_closed, res.fun, rtol=1e-9, atol=1e-12)


def test_sa_update_equations_hand_worked_and_clipping():
    ret_df = _make_synthetic_returns(300)
    ctrl = OnlineCVaRController(
        returns=ret_df,
        eta_init=0.010,
        c_init=0.015,
        budget=0.012,
        alpha=0.95,
        beta_c=0.1,
        beta_eta=0.01,
        rho=10.0,
        lambda_max=0.5,
        lambda_init=0.0,
    )

    # Step 1: Tail loss L = 0.030 > eta_0 (0.010)
    # h = 0.010 + (0.030 - 0.010) / 0.05 = 0.010 + 0.40 = 0.410
    # C_1 = 0.015 + 0.1 * (0.410 - 0.015) = 0.0545
    # eta_1 = 0.010 + 0.01 * (1 - 0.05) = 0.0195
    # lam_1 = clip(0.0 + 10.0 * (0.0545 - 0.012), 0, 0.5) = 0.425
    log1 = ctrl.update(0.030)
    assert np.isclose(log1["sa_cvar"], 0.0545, rtol=1e-12)
    assert np.isclose(log1["sa_eta"], 0.0195, rtol=1e-12)
    assert np.isclose(log1["sa_lambda"], 0.425, rtol=1e-12)
    assert log1["sa_exceeded"] == 1.0

    # Step 2: Another big tail loss clips lambda at lambda_max = 0.5
    log2 = ctrl.update(0.050)
    assert np.isclose(log2["sa_lambda"], 0.5, rtol=1e-12)

    # Step 3: Non-tail loss L = -0.01 < eta_prev; h = eta_prev, exceeded = 0
    eta_before = ctrl.eta
    c_before = ctrl.cvar
    log3 = ctrl.update(-0.01)
    assert log3["sa_exceeded"] == 0.0
    assert np.isclose(log3["sa_cvar"], c_before + 0.1 * (eta_before - c_before), rtol=1e-12)
    assert np.isclose(log3["sa_eta"], eta_before + 0.01 * (0.0 - 0.05), rtol=1e-12)


def test_action_penalties_zero_for_cash_and_positive_for_risky_etfs():
    ret_df = _make_synthetic_returns(300, seed=7)
    engine = ActionEngine(ret_df, cache=False)
    action_weights = engine.get_action_weights(280)

    ctrl = OnlineCVaRController(
        returns=ret_df,
        eta_init=0.01,
        c_init=0.02,
        budget=0.005,  # tight 0.5% budget so ETFs exceed it
        lambda_init=2.0,
    )
    penalties, action_cvars = ctrl.action_penalties(280, action_weights)

    # Cash has negative loss (-0.0001) < budget -> zero penalty
    assert action_cvars[ACTION_CASH] < 0.0
    assert penalties[ACTION_CASH] == 0.0
    # Equal weight (action 0) has ~1.5% daily vol -> 95% CVaR > 0.5% -> positive penalty
    assert action_cvars[0] > 0.005
    assert penalties[0] > 0.0


def test_risk_controlled_allocator_no_lookahead():
    ret_orig = _make_synthetic_returns(360, seed=77)
    warmup_start, warmup_end = ret_orig.index[0], ret_orig.index[300]
    eval_start, cutoff, eval_end = ret_orig.index[301], ret_orig.index[330], ret_orig.index[-1]

    ret_mut = ret_orig.copy()
    ret_mut.loc[ret_mut.index > cutoff, :] = -0.30

    def _run(df: pd.DataFrame):
        eta0, c0 = warmup_ew_risk_init(df, warmup_start=warmup_start, warmup_end=warmup_end)
        ctrl = OnlineCVaRController(df, eta_init=eta0, c_init=c0, budget=0.012)
        strat = ContextualAllocatorStrategy(
            ActionEngine(df, cache=False),
            ContextEngine(df, warmup_start=warmup_start, warmup_end=warmup_end),
            DiscountedRidgeLearner(dim=5, gamma=0.99, mu=10.0),
            kappa=1.0,
            risk_controller=ctrl,
        )
        return run_backtest(df, strat, eval_start, eval_end)

    res_orig = _run(ret_orig)
    res_mut = _run(ret_mut)

    pd.testing.assert_frame_equal(res_orig.daily.loc[:cutoff], res_mut.daily.loc[:cutoff])
    pd.testing.assert_frame_equal(
        res_orig.target_weights.loc[:cutoff], res_mut.target_weights.loc[:cutoff]
    )
