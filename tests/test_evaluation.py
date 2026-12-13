"""Unit tests for evaluation metrics and paired block bootstrap (Step 6)."""

import numpy as np
import pandas as pd

from raopa.evaluation import (
    compute_max_drawdown,
    compute_metrics,
    compute_sharpe,
    paired_block_bootstrap,
)


def test_metrics_hand_worked():
    dates = pd.bdate_range("2020-01-01", periods=4)
    # Wealth path: 1.0 -> 1.10 -> 0.88 (-20% from peak 1.10) -> 0.968 -> 0.968
    net_ret = np.array([0.10, -0.20, 0.10, 0.0])
    cash_ret = pd.Series(0.0, index=dates)
    daily = pd.DataFrame(
        {
            "net_return": net_ret,
            "turnover": [0.5, 0.0, 0.5, 0.0],
            "exec_cost": [0.0005, 0.0, 0.0005, 0.0],
            "sa_exceeded": [0.0, 1.0, 0.0, 0.0],
        },
        index=dates,
    )

    m = compute_metrics(daily, cash_ret)
    assert np.isclose(m["max_drawdown"], -0.20, rtol=1e-12)
    assert np.isclose(m["avg_daily_turnover"], 0.25, rtol=1e-12)
    assert np.isclose(m["exceedance_rate"], 0.25, rtol=1e-12)
    assert np.isclose(m["sharpe"], compute_sharpe(net_ret, cash_ret.to_numpy()), rtol=1e-12)
    assert np.isclose(compute_max_drawdown(net_ret), -0.20, rtol=1e-12)


def test_paired_block_bootstrap_detects_clear_difference_and_is_deterministic():
    rng = np.random.default_rng(10)
    n = 500
    cash = np.zeros(n)
    # Strategy A has clearly higher mean and much lower tail risk than B
    ret_a = rng.normal(0.0012, 0.004, size=n)
    ret_b = rng.normal(0.0000, 0.020, size=n)

    b1 = paired_block_bootstrap(ret_a, ret_b, cash, n_boot=500, block_len=21, seed=42)
    b2 = paired_block_bootstrap(ret_a, ret_b, cash, n_boot=500, block_len=21, seed=42)
    assert b1 == b2
    assert b1["sharpe_diff"] > 0.0
    assert b1["sharpe_ci_lo"] > 0.0
    assert b1["cvar_diff"] < 0.0
    assert b1["cvar_ci_hi"] < 0.0
