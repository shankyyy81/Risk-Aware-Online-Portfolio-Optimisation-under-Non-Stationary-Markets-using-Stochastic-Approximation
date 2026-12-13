"""Unit tests for market context features and online learners (Step 4)."""

import numpy as np
import pandas as pd

from raopa.actions import ACTION_CASH, N_ACTIONS, ActionEngine
from raopa.backtester import N_ASSETS, N_ETFS, run_backtest
from raopa.config import ALL_ASSETS, CASH_COL
from raopa.features import ContextEngine, compute_raw_features_at_t
from raopa.learner import (
    BanditDiscountedRidgeLearner,
    ContextualAllocatorStrategy,
    DiscountedRidgeLearner,
)


def _make_synthetic_returns(n_days: int = 360, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2005-01-03", periods=n_days)
    etf_ret = rng.normal(0.0004, 0.01, size=(n_days, N_ETFS))
    cash_ret = np.full((n_days, 1), 0.0001)
    return pd.DataFrame(np.hstack([etf_ret, cash_ret]), index=dates, columns=list(ALL_ASSETS))


def test_raw_features_hand_worked_properties():
    n_days = 260
    etf_ret = np.zeros((n_days, N_ETFS), dtype=float)
    # Set SPY (col 0) to +1% for first 239 days, then -1% for last 21 days
    etf_ret[:239, 0] = 0.01
    etf_ret[239:, 0] = -0.01
    # Make all ETFs identical to SPY over last 63 days so pairwise correlation == 1.0
    for j in range(1, N_ETFS):
        etf_ret[-63:, j] = etf_ret[-63:, 0]

    raw = compute_raw_features_at_t(etf_ret)
    # 1. 21-day return: (0.99)^21 - 1
    assert np.isclose(raw[0], 0.99**21 - 1.0, rtol=1e-12)
    # 2. 21-day vol of constant -1% returns is 0
    assert np.isclose(raw[1], 0.0, atol=1e-15)
    # 3. Perfect correlation across all 10 ETFs -> avg pairwise corr == 1.0
    assert np.isclose(raw[2], 1.0, rtol=1e-12)
    # 4. Drawdown from 252-day high: peaked 21 days ago, fell 0.99^21 - 1
    assert np.isclose(raw[3], 0.99**21 - 1.0, rtol=1e-12)


def test_warmup_standardization_ignores_future_data():
    ret_orig = _make_synthetic_returns(360, seed=21)
    # Warm-up ends at day 300; days 301..359 are post-warm-up
    warmup_start = ret_orig.index[0]
    warmup_end = ret_orig.index[300]

    ret_mut = ret_orig.copy()
    ret_mut.iloc[301:, :] = 0.50  # Massive post-warmup shock

    ce_orig = ContextEngine(ret_orig, warmup_start=warmup_start, warmup_end=warmup_end)
    ce_mut = ContextEngine(ret_mut, warmup_start=warmup_start, warmup_end=warmup_end)

    assert np.allclose(ce_orig.mean_, ce_mut.mean_, rtol=1e-14, atol=1e-15)
    assert np.allclose(ce_orig.std_, ce_mut.std_, rtol=1e-14, atol=1e-15)
    assert np.allclose(ce_orig.get_context(300), ce_mut.get_context(300), rtol=1e-14, atol=1e-15)


def test_discounted_ridge_shared_A_updated_once_hand_worked():
    """Verify A is updated ONCE per step (not K times) and matches hand arithmetic."""
    gamma = 0.9
    mu = 2.0
    learner = DiscountedRidgeLearner(dim=2, n_actions=4, gamma=gamma, mu=mu)

    x1 = np.array([1.0, 2.0])
    y1 = np.array([0.02, -0.01, 0.05, 0.0])  # Cash excess return = 0
    learner.update_full_info(x1, y1)

    # Hand-worked A1 = 0.9 * (2I) + x1 x1^T + 0.1 * (2I) = 2I + x1 x1^T
    expected_A1 = mu * np.eye(2) + np.outer(x1, x1)
    expected_B1 = np.outer(y1, x1)
    expected_theta1 = np.linalg.solve(expected_A1, expected_B1.T).T

    assert np.allclose(learner.A, expected_A1, rtol=1e-12)
    assert np.allclose(learner.B, expected_B1, rtol=1e-12)
    assert np.allclose(learner.theta, expected_theta1, rtol=1e-12)
    # Cash action theta must be identically zero
    assert np.allclose(learner.theta[ACTION_CASH], 0.0, atol=1e-15)

    # Second step checks actual discounting (gamma < 1)
    x2 = np.array([1.0, -1.0])
    y2 = np.array([-0.01, 0.03, 0.0, 0.0])
    learner.update_full_info(x2, y2)

    expected_A2 = gamma * expected_A1 + np.outer(x2, x2) + (1.0 - gamma) * mu * np.eye(2)
    expected_B2 = gamma * expected_B1 + np.outer(y2, x2)
    expected_theta2 = np.linalg.solve(expected_A2, expected_B2.T).T

    assert np.allclose(learner.A, expected_A2, rtol=1e-12)
    assert np.allclose(learner.theta, expected_theta2, rtol=1e-12)


def test_bandit_ridge_and_linucb_update_only_chosen_arm():
    gamma = 1.0
    mu = 4.0
    alpha = 0.5
    learner = BanditDiscountedRidgeLearner(
        dim=2, n_actions=4, gamma=gamma, mu=mu, ucb_alpha=alpha
    )
    x = np.array([1.0, 3.0])
    learner.update_bandit(x, action_id=1, reward=0.05)

    # Arm 1 updated; arms 0, 2, 3 untouched (since gamma=1.0)
    expected_A1 = mu * np.eye(2) + np.outer(x, x)
    assert np.allclose(learner.A[1], expected_A1, rtol=1e-12)
    assert np.allclose(learner.B[1], 0.05 * x, rtol=1e-12)
    for j in (0, 2, 3):
        assert np.allclose(learner.A[j], mu * np.eye(2), rtol=1e-12)
        assert np.allclose(learner.B[j], 0.0, atol=1e-15)

    # Check UCB bonus on a test context
    x_test = np.array([1.0, 0.0])
    preds = learner.predict(x_test)
    # For untouched arm 0: theta_0 = 0, bonus = 0.5 * sqrt(1/4) = 0.25
    assert np.isclose(preds[0], 0.25, rtol=1e-12)
    # For updated arm 1: x^T theta_1 + 0.5 * sqrt(x^T A_1^{-1} x)
    expected_p1 = float(x_test @ learner.theta[1]) + alpha * np.sqrt(
        float(x_test @ np.linalg.solve(expected_A1, x_test))
    )
    assert np.isclose(preds[1], expected_p1, rtol=1e-12)


def test_contextual_allocator_no_lookahead_full_and_bandit():
    ret_orig = _make_synthetic_returns(360, seed=55)
    warmup_start, warmup_end = ret_orig.index[0], ret_orig.index[300]
    eval_start, cutoff, eval_end = ret_orig.index[301], ret_orig.index[330], ret_orig.index[-1]

    ret_mut = ret_orig.copy()
    ret_mut.loc[ret_mut.index > cutoff, :] = -0.35

    for learner_fn in [
        lambda: DiscountedRidgeLearner(dim=5, gamma=0.99, mu=10.0),
        lambda: BanditDiscountedRidgeLearner(dim=5, gamma=0.99, mu=10.0, ucb_alpha=0.1),
    ]:
        s_orig = ContextualAllocatorStrategy(
            ActionEngine(ret_orig, cache=False),
            ContextEngine(ret_orig, warmup_start=warmup_start, warmup_end=warmup_end),
            learner_fn(),
            kappa=1.0,
        )
        s_mut = ContextualAllocatorStrategy(
            ActionEngine(ret_mut, cache=False),
            ContextEngine(ret_mut, warmup_start=warmup_start, warmup_end=warmup_end),
            learner_fn(),
            kappa=1.0,
        )
        res_orig = run_backtest(ret_orig, s_orig, eval_start, eval_end)
        res_mut = run_backtest(ret_mut, s_mut, eval_start, eval_end)

        pd.testing.assert_frame_equal(res_orig.daily.loc[:cutoff], res_mut.daily.loc[:cutoff])
        pd.testing.assert_frame_equal(
            res_orig.target_weights.loc[:cutoff], res_mut.target_weights.loc[:cutoff]
        )
