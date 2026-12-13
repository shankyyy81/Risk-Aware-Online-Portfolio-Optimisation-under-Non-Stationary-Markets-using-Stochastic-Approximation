"""Read-only data loaders and dev-only re-run helper for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from raopa.actions import ACTION_NAMES, ActionEngine
from raopa.backtester import run_backtest
from raopa.config import (
    CASH_COL,
    DEFAULT_COST_BPS,
    DEFAULT_SNAPSHOT_DIR,
    DEV_END,
    DEV_START,
    PROJECT_ROOT,
    WARMUP_END,
    WARMUP_START,
)
from raopa.data import load_snapshot
from raopa.evaluation import compute_metrics
from raopa.features import ContextEngine
from raopa.learner import ContextualAllocatorStrategy, DiscountedRidgeLearner
from raopa.risk import OnlineCVaRController, warmup_ew_risk_init

RESULTS_DIR: Path = PROJECT_ROOT / "results"

STRATEGY_ORDER: tuple[str, ...] = (
    "Contextual_Risk",
    "Contextual_NoRisk",
    "Contextual_Risk_Gamma1",
    "Bandit_Ridge_Risk",
    "LinUCB_Risk",
    "Hedge",
    "Intercept_Ridge",
    "EW",
    "MV",
    "MOM",
    "CASH",
)


def load_frozen_artifacts(
    results_dir: Path = RESULTS_DIR,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> dict[str, Any]:
    """Load all frozen JSON and CSV artifacts produced by the v1 study."""
    return {
        "frozen_config": json.loads((results_dir / "frozen_config.json").read_text(encoding="utf-8")),
        "diagnostics": json.loads((results_dir / "diagnostics.json").read_text(encoding="utf-8")),
        "snapshot_meta": json.loads((snapshot_dir / "metadata.json").read_text(encoding="utf-8")),
        "dev_metrics": pd.read_csv(results_dir / "dev_metrics.csv"),
        "test_metrics": pd.read_csv(results_dir / "test_metrics.csv"),
        "test_regimes": pd.read_csv(results_dir / "test_regimes.csv"),
        "bootstrap": pd.read_csv(results_dir / "bootstrap_comparisons.csv"),
        "sens_costs": pd.read_csv(results_dir / "dev_sensitivity_costs.csv"),
        "sens_budget": pd.read_csv(results_dir / "dev_sensitivity_budget.csv"),
        "sens_gamma": pd.read_csv(results_dir / "dev_sensitivity_gamma.csv"),
    }


def load_daily_strategy(
    strategy_name: str,
    split: str = "all",
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Load a strategy's daily log and compute split-rebased wealth and drawdown."""
    if split not in {"all", "dev", "test"}:
        raise ValueError(f"split must be 'all', 'dev', or 'test', got '{split}'")

    path = results_dir / "daily" / f"{strategy_name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No exported daily Parquet found at {path}")

    df = pd.read_parquet(path)
    if split != "all":
        df = df.loc[df["split"] == split].copy()
    else:
        df = df.copy()

    rebased = np.cumprod(1.0 + df["net_return"].to_numpy(dtype=float))
    running_peak = np.maximum.accumulate(rebased)
    df["wealth_rebased"] = rebased
    df["drawdown"] = rebased / running_peak - 1.0
    return df


def load_context_features(
    split: str = "all",
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Load standardized market-context features aligned to dev/test dates."""
    if split not in {"all", "dev", "test"}:
        raise ValueError(f"split must be 'all', 'dev', or 'test', got '{split}'")
    df = pd.read_parquet(results_dir / "daily" / "context_features.parquet")
    return df.loc[df["split"] == split].copy() if split != "all" else df.copy()


def compute_action_shares(daily_df: pd.DataFrame) -> pd.Series:
    """Return fraction of days allocated to each of the 4 actions (EW, MV, MOM, CASH)."""
    counts = daily_df["decided_action"].dropna().astype(int).value_counts(normalize=True)
    return pd.Series(
        {ACTION_NAMES[i]: float(counts.get(i, 0.0)) for i in range(len(ACTION_NAMES))},
        name="share",
    )


def run_dev_only_experiment(
    gamma: float = 0.999,
    mu: float = 100.0,
    kappa: float = 2.0,
    budget: float = 0.012,
    beta_c: float = 0.05,
    beta_eta: float = 0.003,
    rho: float = 50.0,
    lambda_max: float = 2.0,
    cost_bps: float = DEFAULT_COST_BPS,
    use_risk_control: bool = True,
    end_date: str | pd.Timestamp = DEV_END,
    action_engine: ActionEngine | None = None,
    context_engine: ContextEngine | None = None,
    returns: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run a custom contextual configuration strictly on the 2008-2018 dev period.

    Raises ValueError if `end_date` extends past DEV_END (2018-12-31) to prevent
    interactive test-set snooping.
    """
    if pd.Timestamp(end_date) > pd.Timestamp(DEV_END):
        raise ValueError(
            f"Interactive re-runs are locked to the development period (<= {DEV_END}) "
            "to prevent test-set snooping."
        )

    if returns is None:
        prices, returns, _ = load_snapshot(verify_hash=True)
    else:
        prices = None

    if action_engine is None:
        action_engine = ActionEngine(returns, cache=True)
    if context_engine is None:
        context_engine = ContextEngine(
            returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END
        )

    risk_ctrl = None
    if use_risk_control:
        eta0, c0 = warmup_ew_risk_init(
            returns, alpha=0.95, warmup_start=WARMUP_START, warmup_end=WARMUP_END
        )
        risk_ctrl = OnlineCVaRController(
            returns=returns,
            eta_init=eta0,
            c_init=c0,
            budget=budget,
            alpha=0.95,
            beta_c=beta_c,
            beta_eta=beta_eta,
            rho=rho,
            lambda_max=lambda_max,
        )

    strat = ContextualAllocatorStrategy(
        action_engine=action_engine,
        context_engine=context_engine,
        learner=DiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu),
        kappa=kappa,
        risk_controller=risk_ctrl,
    )
    res = run_backtest(
        returns, strat, start_date=DEV_START, end_date=end_date, cost_bps=cost_bps
    )
    daily = res.daily.copy()
    rebased = np.cumprod(1.0 + daily["net_return"].to_numpy(dtype=float))
    daily["wealth_rebased"] = rebased
    daily["drawdown"] = rebased / np.maximum.accumulate(rebased) - 1.0
    metrics = compute_metrics(daily, returns[CASH_COL])
    return daily, metrics
