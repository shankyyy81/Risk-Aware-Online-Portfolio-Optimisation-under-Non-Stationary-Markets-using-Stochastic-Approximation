"""Unit tests for the backtester engine (Step 2)."""

import numpy as np
import pandas as pd
import pytest

from raopa.backtester import (
    N_ASSETS,
    Decision,
    compute_transaction_cost,
    compute_turnover,
    drift_weights,
    run_backtest,
    validate_weights,
)
from raopa.config import ALL_ASSETS, CASH_COL


def _one_hot(asset_name: str) -> np.ndarray:
    w = np.zeros(N_ASSETS, dtype=float)
    w[ALL_ASSETS.index(asset_name)] = 1.0
    return w


def test_validate_weights_checks_non_negative_and_unit_sum():
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    out = validate_weights(w)
    assert np.all(out >= 0.0)
    assert np.isclose(out.sum(), 1.0)

    # Rejects negative weight
    w_neg = w.copy()
    w_neg[0] = -0.05
    w_neg[1] += 0.05
    with pytest.raises(ValueError, match="negative"):
        validate_weights(w_neg)

    # Rejects sum != 1
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_weights(w * 0.9)


def test_drift_weights_hand_worked_example():
    # 50% SPY (+10%), 50% CASH (0%) -> gross return = +5%
    # Drifted: SPY = 0.5*1.1 / 1.05 = 11/21, CASH = 0.5*1.0 / 1.05 = 10/21
    w = np.zeros(N_ASSETS)
    w[ALL_ASSETS.index("SPY")] = 0.5
    w[ALL_ASSETS.index(CASH_COL)] = 0.5

    r = np.zeros(N_ASSETS)
    r[ALL_ASSETS.index("SPY")] = 0.10

    drifted = drift_weights(w, r)
    assert np.isclose(drifted[ALL_ASSETS.index("SPY")], 11.0 / 21.0, rtol=1e-12)
    assert np.isclose(drifted[ALL_ASSETS.index(CASH_COL)], 10.0 / 21.0, rtol=1e-12)
    assert np.isclose(drifted.sum(), 1.0, rtol=1e-12)


def test_turnover_and_transaction_cost_hand_worked():
    c = 5.0 / 10_000.0  # 5 bps
    w_spy = _one_hot("SPY")
    w_qqq = _one_hot("QQQ")
    w_cash = _one_hot(CASH_COL)

    # 100% SPY -> 100% Cash: TO = 1.0, ETF traded = 1.0 -> cost = 5 bps
    assert np.isclose(compute_turnover(w_cash, w_spy), 1.0)
    assert np.isclose(compute_transaction_cost(w_cash, w_spy, c), c)

    # 100% SPY -> 100% QQQ: TO = 1.0, ETF traded = 2.0 -> cost = 10 bps
    assert np.isclose(compute_turnover(w_qqq, w_spy), 1.0)
    assert np.isclose(compute_transaction_cost(w_qqq, w_spy, c), 2.0 * c)

    # 100% Cash -> 100% Cash: TO = 0.0, cost = 0.0
    assert np.isclose(compute_turnover(w_cash, w_cash), 0.0)
    assert np.isclose(compute_transaction_cost(w_cash, w_cash, c), 0.0)


class _ScriptedStrategy:
    """Test strategy that follows a pre-defined schedule of target weights and records feedback."""

    def __init__(self, schedule: dict[pd.Timestamp, tuple[int, np.ndarray]]):
        self.schedule = schedule
        self.feedback_log: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []

    def on_feedback(self, decision, realized_date, asset_returns, net_return, net_loss):
        self.feedback_log.append((decision.decision_date, realized_date, net_return))

    def decide(self, date, t_idx, held_weights, cost_rate):
        action_id, w = self.schedule[date]
        return Decision(target_weights=w, action_id=action_id, decision_date=date)


def test_execution_delay_feedback_delay_and_wealth_hand_worked():
    """Verify exact 1-day execution delay, 2-day feedback delay, and cost-adjusted wealth.

    Day 0: Start in 100% Cash (r_cash=0). Decide SPY (action 1).
    Day 1: Still hold Cash over 0->1 (net_ret=0). Execute Day 0 decision at close 1
           (Cash -> SPY, cost = c = 10 bps = 0.001). Decide Cash (action 0).
    Day 2: Hold SPY over 1->2 (SPY return = +2%).
           Realised net_ret = (1 - 0.001)*(1 + 0.02) - 1 = 0.01898.
           Feedback arrives at close 2 for Day 0's decision!
           Execute Day 1 decision at close 2 (SPY -> Cash, cost = 0.001). Decide Cash.
    Day 3: Hold Cash over 2->3 (r_cash = +1%).
           Realised net_ret = (1 - 0.001)*(1 + 0.01) - 1 = 0.00899.
           Feedback arrives at close 3 for Day 1's decision!
    """
    dates = pd.bdate_range("2020-01-01", periods=4)
    returns = pd.DataFrame(0.0, index=dates, columns=list(ALL_ASSETS))
    returns.loc[dates[1], "SPY"] = 0.50  # Must NOT be earned on Day 1 (we haven't executed yet!)
    returns.loc[dates[2], "SPY"] = 0.02
    returns.loc[dates[3], CASH_COL] = 0.01

    w_spy = _one_hot("SPY")
    w_cash = _one_hot(CASH_COL)
    schedule = {
        dates[0]: (1, w_spy),
        dates[1]: (0, w_cash),
        dates[2]: (0, w_cash),
        dates[3]: (0, w_cash),
    }
    strat = _ScriptedStrategy(schedule)
    res = run_backtest(
        returns=returns,
        strategy=strat,
        start_date=dates[0],
        end_date=dates[3],
        cost_bps=10.0,  # c = 0.001
    )

    # Day 0: held Cash, gross=0, net=0, no trade executed
    assert np.isclose(res.daily.loc[dates[0], "net_return"], 0.0)
    assert np.isclose(res.daily.loc[dates[0], "exec_cost"], 0.0)

    # Day 1: STILL held Cash over 0->1 (ignores SPY +50%!), executes SPY at close 1 (cost=0.001)
    assert np.isclose(res.daily.loc[dates[1], "net_return"], 0.0)
    assert np.isclose(res.daily.loc[dates[1], "exec_cost"], 0.001)

    # Day 2: held SPY over 1->2 (+2%), paired with Day 1 exec_cost (0.001)
    expected_net_2 = (1.0 - 0.001) * 1.02 - 1.0
    assert np.isclose(res.daily.loc[dates[2], "net_return"], expected_net_2, rtol=1e-12)
    assert np.isclose(res.daily.loc[dates[2], "net_loss"], -expected_net_2, rtol=1e-12)
    assert np.isclose(res.daily.loc[dates[2], "exec_cost"], 0.001)

    # Day 3: held Cash over 2->3 (+1%), paired with Day 2 exec_cost (0.001)
    expected_net_3 = (1.0 - 0.001) * 1.01 - 1.0
    assert np.isclose(res.daily.loc[dates[3], "net_return"], expected_net_3, rtol=1e-12)

    # Wealth compounds exact net returns
    expected_wealth_3 = (1.0 + expected_net_2) * (1.0 + expected_net_3)
    assert np.isclose(res.daily.loc[dates[3], "wealth"], expected_wealth_3, rtol=1e-12)

    # Feedback timing: Day 0 decision observed at Day 2; Day 1 decision observed at Day 3
    assert len(strat.feedback_log) == 2
    assert strat.feedback_log[0][0] == dates[0]
    assert strat.feedback_log[0][1] == dates[2]
    assert np.isclose(strat.feedback_log[0][2], expected_net_2, rtol=1e-12)
    assert strat.feedback_log[1][0] == dates[1]
    assert strat.feedback_log[1][1] == dates[3]
    assert np.isclose(strat.feedback_log[1][2], expected_net_3, rtol=1e-12)


class _AdaptiveLookbackStrategy:
    """Simple causal strategy that uses returns up to t_idx and received feedback."""

    def __init__(self, returns_df: pd.DataFrame):
        self.returns_df = returns_df
        self.seen_sum = 0.0

    def on_feedback(self, decision, realized_date, asset_returns, net_return, net_loss):
        self.seen_sum += net_return

    def decide(self, date, t_idx, held_weights, cost_rate):
        # Strictly causal: looks only at returns.iloc[:t_idx + 1]
        spy_mean = float(self.returns_df["SPY"].iloc[: t_idx + 1].mean())
        if spy_mean + self.seen_sum >= 0:
            return Decision(target_weights=_one_hot("SPY"), action_id=1)
        return Decision(target_weights=_one_hot(CASH_COL), action_id=0)


def test_no_lookahead_future_mutation_does_not_affect_past():
    """Mutating future returns after t* must not change any decision or result <= t*."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=30)
    ret_orig = pd.DataFrame(
        rng.normal(0.0005, 0.01, size=(len(dates), N_ASSETS)),
        index=dates,
        columns=list(ALL_ASSETS),
    )
    ret_orig[CASH_COL] = 0.0001

    cutoff = dates[14]
    ret_mutated = ret_orig.copy()
    ret_mutated.loc[ret_mutated.index > cutoff, :] = -0.25  # Extreme future shock

    res_orig = run_backtest(ret_orig, _AdaptiveLookbackStrategy(ret_orig), dates[0], dates[-1])
    res_mut = run_backtest(ret_mutated, _AdaptiveLookbackStrategy(ret_mutated), dates[0], dates[-1])

    pd.testing.assert_frame_equal(
        res_orig.daily.loc[:cutoff],
        res_mut.daily.loc[:cutoff],
    )
    pd.testing.assert_frame_equal(
        res_orig.held_weights.loc[:cutoff],
        res_mut.held_weights.loc[:cutoff],
    )
    pd.testing.assert_frame_equal(
        res_orig.target_weights.loc[:cutoff],
        res_mut.target_weights.loc[:cutoff],
    )
