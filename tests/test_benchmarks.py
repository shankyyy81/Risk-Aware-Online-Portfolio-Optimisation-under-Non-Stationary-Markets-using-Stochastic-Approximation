"""Unit tests for candidate actions and benchmark strategies (Step 3)."""

import numpy as np
import pandas as pd
import pytest

from raopa.actions import (
    ACTION_CASH,
    ACTION_EW,
    ACTION_MOM,
    ACTION_MV,
    CASH_IDX,
    N_ACTIONS,
    ActionEngine,
    compute_all_actions_at_t,
    momentum_portfolio,
)
from raopa.backtester import N_ASSETS, N_ETFS, run_backtest
from raopa.benchmarks import HedgeStrategy, SingleActionStrategy, hedge_update
from raopa.config import ALL_ASSETS, CASH_COL, DEFAULT_SNAPSHOT_DIR, ETF_TICKERS
from raopa.data import load_snapshot


def _make_synthetic_returns(n_days: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    # Give ETF 3 (TLT) much lower volatility than others so Min-Var prefers it
    vols = np.full(N_ETFS, 0.015)
    vols[3] = 0.002
    vols[7] = 0.003
    etf_ret = rng.normal(0.0003, vols, size=(n_days, N_ETFS))
    cash_ret = np.full((n_days, 1), 0.0001)
    data = np.hstack([etf_ret, cash_ret])
    return pd.DataFrame(data, index=dates, columns=list(ALL_ASSETS))


def test_action_weights_properties_and_min_var_excludes_cash():
    ret_df = _make_synthetic_returns(300)
    etf_ret = ret_df.iloc[:, :N_ETFS].to_numpy()
    W = compute_all_actions_at_t(etf_ret)

    assert W.shape == (N_ACTIONS, N_ASSETS)
    assert np.all(W >= 0.0)
    assert np.allclose(W.sum(axis=1), 1.0)

    # EW: 0.1 each ETF, 0 cash
    assert np.allclose(W[ACTION_EW, :N_ETFS], 0.1)
    assert W[ACTION_EW, CASH_IDX] == 0.0

    # MV: 0 cash, lower sample variance than EW on the window
    assert W[ACTION_MV, CASH_IDX] == 0.0
    window = etf_ret[-252:]
    mv_var = np.var(window @ W[ACTION_MV, :N_ETFS])
    ew_var = np.var(window @ W[ACTION_EW, :N_ETFS])
    assert mv_var < ew_var

    # MOM: 0 cash, exactly 3 ETFs with weight 1/3
    assert W[ACTION_MOM, CASH_IDX] == 0.0
    assert np.sum(np.isclose(W[ACTION_MOM, :N_ETFS], 1.0 / 3.0)) == 3

    # CASH: 100% cash
    assert W[ACTION_CASH, CASH_IDX] == 1.0
    assert np.allclose(W[ACTION_CASH, :N_ETFS], 0.0)


def test_momentum_matches_exact_price_ratio_t_minus_252_to_t_minus_21():
    """Verify cumulative return from return slice matches P_{t-21} / P_{t-252} - 1."""
    rng = np.random.default_rng(123)
    n_prices = 270
    dates = pd.bdate_range("2018-01-01", periods=n_prices)
    # Construct prices where ETFs 0, 4, 9 clearly win from t-252 to t-21,
    # while ETF 1 surges ONLY in the last 20 days (must be excluded by skip-21 rule!).
    daily_r = rng.normal(0.0, 0.002, size=(n_prices - 1, N_ETFS))
    daily_r[:231, [0, 4, 9]] += 0.004   # strong over t-252..t-21
    daily_r[-20:, 1] += 0.05            # huge surge in last 20 days (should be ignored)

    prices = np.vstack([np.ones((1, N_ETFS)), np.cumprod(1.0 + daily_r, axis=0)])
    # At last price index t_p = n_prices - 1, return index t_r = n_prices - 2
    price_ratio = prices[-1 - 21] / prices[-1 - 252] - 1.0
    expected_top3 = set(np.argsort(-price_ratio)[:3])
    assert expected_top3 == {0, 4, 9}

    w_mom = momentum_portfolio(daily_r)
    chosen = set(np.flatnonzero(w_mom[:N_ETFS] > 0.1))
    assert chosen == expected_top3
    assert np.allclose(w_mom[list(chosen)], 1.0 / 3.0)


def test_hedge_update_hand_worked():
    p0 = np.array([0.25, 0.25, 0.25, 0.25])
    rewards = np.array([0.02, -0.01, 0.0, 0.0])
    eta = 10.0
    p1 = hedge_update(p0, rewards, eta)

    expected_unnorm = np.array([np.exp(0.2), np.exp(-0.1), 1.0, 1.0])
    expected = expected_unnorm / expected_unnorm.sum()
    assert np.allclose(p1, expected, rtol=1e-12)
    assert np.isclose(p1.sum(), 1.0)


def test_benchmarks_no_lookahead():
    ret_orig = _make_synthetic_returns(300, seed=99)
    start_date = ret_orig.index[260]
    cutoff = ret_orig.index[275]
    end_date = ret_orig.index[-1]

    ret_mut = ret_orig.copy()
    ret_mut.loc[ret_mut.index > cutoff, :] = -0.30

    for strat_fn in [
        lambda eng: SingleActionStrategy(ACTION_MV, eng),
        lambda eng: SingleActionStrategy(ACTION_MOM, eng),
        lambda eng: HedgeStrategy(eng, eta=20.0),
    ]:
        res_orig = run_backtest(
            ret_orig, strat_fn(ActionEngine(ret_orig, cache=False)), start_date, end_date
        )
        res_mut = run_backtest(
            ret_mut, strat_fn(ActionEngine(ret_mut, cache=False)), start_date, end_date
        )
        pd.testing.assert_frame_equal(res_orig.daily.loc[:cutoff], res_mut.daily.loc[:cutoff])
        pd.testing.assert_frame_equal(
            res_orig.target_weights.loc[:cutoff], res_mut.target_weights.loc[:cutoff]
        )


@pytest.mark.skipif(
    not (DEFAULT_SNAPSHOT_DIR / "metadata.json").exists(),
    reason="Frozen snapshot not yet downloaded",
)
def test_benchmarks_run_cleanly_on_real_snapshot_slice():
    _, returns, _ = load_snapshot(DEFAULT_SNAPSHOT_DIR, verify_hash=True)
    engine = ActionEngine(returns, cache=True)
    # Run a short 2008 slice (1 month) across all 4 single actions + Hedge
    for action_id in range(N_ACTIONS):
        res = run_backtest(
            returns,
            SingleActionStrategy(action_id, engine),
            start_date="2008-01-02",
            end_date="2008-01-31",
        )
        assert not res.daily["net_return"].isna().any()
        assert (res.daily["wealth"] > 0).all()

    res_hedge = run_backtest(
        returns,
        HedgeStrategy(engine, eta=10.0),
        start_date="2008-01-02",
        end_date="2008-01-31",
    )
    assert not res_hedge.daily["net_return"].isna().any()
    assert np.allclose(res_hedge.target_weights.sum(axis=1), 1.0)
