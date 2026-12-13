"""Unit tests for the dashboard data-loading module and dev-only re-run guard."""

import numpy as np
import pytest

from raopa.config import DEV_END, TEST_START
from raopa.dashboard_data import (
    STRATEGY_ORDER,
    compute_action_shares,
    load_context_features,
    load_daily_strategy,
    load_frozen_artifacts,
    run_dev_only_experiment,
)


def test_load_frozen_artifacts_contains_all_expected_keys():
    art = load_frozen_artifacts()
    expected = {
        "frozen_config",
        "diagnostics",
        "snapshot_meta",
        "dev_metrics",
        "test_metrics",
        "test_regimes",
        "bootstrap",
        "sens_costs",
        "sens_budget",
        "sens_gamma",
    }
    assert expected == set(art.keys())
    assert art["frozen_config"]["n_configs_tried"] == 112
    assert set(art["test_metrics"]["strategy"]) == set(STRATEGY_ORDER)


def test_load_daily_strategy_rebases_wealth_and_drawdown_per_split():
    test_df = load_daily_strategy("Contextual_Risk", split="test")
    assert (test_df["split"] == "test").all()
    assert test_df.index.min() >= np.datetime64(TEST_START)
    # First day's rebased wealth equals 1 + net_return[0]
    assert np.isclose(test_df["wealth_rebased"].iloc[0], 1.0 + test_df["net_return"].iloc[0])
    assert (test_df["drawdown"] <= 1e-12).all()

    shares = compute_action_shares(test_df)
    assert np.isclose(shares.sum(), 1.0)
    assert shares["MV"] > 0.6


def test_load_context_features_filters_by_split():
    dev_ctx = load_context_features(split="dev")
    test_ctx = load_context_features(split="test")
    assert dev_ctx.index.max() <= np.datetime64(DEV_END)
    assert test_ctx.index.min() >= np.datetime64(TEST_START)


def test_dev_only_experiment_rejects_test_period_dates():
    with pytest.raises(ValueError, match="prevent test-set snooping"):
        run_dev_only_experiment(end_date="2019-01-02")

    with pytest.raises(ValueError, match="prevent test-set snooping"):
        run_dev_only_experiment(end_date="2026-11-30")


def test_dev_only_experiment_reproduces_frozen_dev_metrics():
    art = load_frozen_artifacts()
    cfg = art["frozen_config"]
    expected = art["dev_metrics"].set_index("strategy").loc["Contextual_Risk"]

    daily, metrics = run_dev_only_experiment(
        gamma=cfg["gamma"],
        mu=cfg["mu"],
        kappa=cfg["kappa"],
        budget=cfg["budget"],
        beta_c=cfg["beta_c"],
        beta_eta=cfg["beta_eta"],
        rho=cfg["rho"],
        lambda_max=cfg["lambda_max"],
        cost_bps=5.0,
        use_risk_control=True,
        end_date=DEV_END,
    )
    assert daily.index.max() <= np.datetime64(DEV_END)
    assert np.isclose(metrics["sharpe"], expected["sharpe"], rtol=1e-10, atol=1e-12)
    assert np.isclose(metrics["cvar_95"], expected["cvar_95"], rtol=1e-10, atol=1e-12)
