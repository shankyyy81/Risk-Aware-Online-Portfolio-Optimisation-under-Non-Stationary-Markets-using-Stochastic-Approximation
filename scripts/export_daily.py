"""Export deterministic per-strategy daily logs from frozen_config.json to Parquet.

Rules enforced:
- Reads frozen hyperparameters from `results/frozen_config.json` (no tuning, no changes).
- Runs the exact same causal 2008-2026 backtests as `scripts/run_experiments.py`.
- Writes clean scalar-only Parquet files to `results/daily/`.
- Verifies bit-for-bit / machine-precision parity against `results/dev_metrics.csv`
  and `results/test_metrics.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from raopa.actions import (
    ACTION_CASH,
    ACTION_EW,
    ACTION_MOM,
    ACTION_MV,
    ActionEngine,
)
from raopa.backtester import run_backtest
from raopa.benchmarks import HedgeStrategy, SingleActionStrategy
from raopa.config import (
    CASH_COL,
    DEFAULT_COST_BPS,
    DEV_END,
    DEV_START,
    PROJECT_ROOT,
    TEST_END,
    TEST_START,
    WARMUP_END,
    WARMUP_START,
)
from raopa.data import load_snapshot
from raopa.evaluation import compute_metrics
from raopa.features import FEATURE_NAMES, ContextEngine
from raopa.learner import (
    BanditDiscountedRidgeLearner,
    ContextualAllocatorStrategy,
    DiscountedRidgeLearner,
)
from raopa.risk import OnlineCVaRController

RESULTS_DIR: Path = PROJECT_ROOT / "results"
DAILY_DIR: Path = RESULTS_DIR / "daily"

DROP_OBJECT_COLS: tuple[str, ...] = ("context", "action_weights")


def _build_frozen_strategies(
    returns: pd.DataFrame,
    action_engine: ActionEngine,
    ctx_full: ContextEngine,
    ctx_intercept: ContextEngine,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    eta0 = float(cfg["eta_init_warmup_ew"])
    c0 = float(cfg["c_init_warmup_ew"])
    gamma = float(cfg["gamma"])
    mu = float(cfg["mu"])
    kappa = float(cfg["kappa"])
    budget = float(cfg["budget"])
    beta_c = float(cfg["beta_c"])
    beta_eta = float(cfg["beta_eta"])
    rho = float(cfg["rho"])
    lambda_max = float(cfg["lambda_max"])
    hedge_eta = float(cfg["hedge_eta"])
    ucb_alpha = float(cfg["ucb_alpha"])

    def make_risk_ctrl() -> OnlineCVaRController:
        return OnlineCVaRController(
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

    return {
        "EW": SingleActionStrategy(ACTION_EW, action_engine),
        "MV": SingleActionStrategy(ACTION_MV, action_engine),
        "MOM": SingleActionStrategy(ACTION_MOM, action_engine),
        "CASH": SingleActionStrategy(ACTION_CASH, action_engine),
        "Hedge": HedgeStrategy(action_engine, eta=hedge_eta),
        "Intercept_Ridge": ContextualAllocatorStrategy(
            action_engine,
            ctx_intercept,
            DiscountedRidgeLearner(dim=1, gamma=gamma, mu=mu),
            kappa=kappa,
            risk_controller=None,
        ),
        "Contextual_NoRisk": ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            DiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu),
            kappa=kappa,
            risk_controller=None,
        ),
        "Contextual_Risk": ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            DiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu),
            kappa=kappa,
            risk_controller=make_risk_ctrl(),
        ),
        "Contextual_Risk_Gamma1": ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            DiscountedRidgeLearner(dim=5, gamma=1.0, mu=mu),
            kappa=kappa,
            risk_controller=make_risk_ctrl(),
        ),
        "Bandit_Ridge_Risk": ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            BanditDiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu, ucb_alpha=0.0),
            kappa=kappa,
            risk_controller=make_risk_ctrl(),
        ),
        "LinUCB_Risk": ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            BanditDiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu, ucb_alpha=ucb_alpha),
            kappa=kappa,
            risk_controller=make_risk_ctrl(),
        ),
    }


def _clean_daily_frame(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.drop(columns=[c for c in DROP_OBJECT_COLS if c in daily.columns]).copy()
    df["split"] = np.where(df.index <= pd.Timestamp(DEV_END), "dev", "test")
    # Ensure nullable integer columns serialize cleanly to Parquet
    for col in ("executed_action", "decided_action"):
        if col in df.columns:
            df[col] = df[col].astype("float64")
    return df


def export_all_daily(results_dir: Path = RESULTS_DIR) -> list[str]:
    """Export per-strategy daily Parquet logs and context_features.parquet, then verify parity."""
    daily_dir = results_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((results_dir / "frozen_config.json").read_text(encoding="utf-8"))
    prices, returns, _ = load_snapshot(verify_hash=True)
    cash_series = returns[CASH_COL]

    action_engine = ActionEngine(returns, cache=True)
    ctx_full = ContextEngine(
        returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END, intercept_only=False
    )
    ctx_intercept = ContextEngine(
        returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END, intercept_only=True
    )

    eval_positions = np.flatnonzero(
        (returns.index >= pd.Timestamp(DEV_START)) & (returns.index <= pd.Timestamp(TEST_END))
    )
    ctx_rows = []
    for pos in eval_positions:
        action_engine.get_action_weights(int(pos))
        x_t = ctx_full.get_context(int(pos))
        ctx_rows.append(x_t[1:])  # 4 standardized non-intercept features

    ctx_df = pd.DataFrame(
        ctx_rows,
        index=returns.index[eval_positions],
        columns=list(FEATURE_NAMES[1:]),
    )
    ctx_df.index.name = "date"
    ctx_df["cash_return"] = cash_series.reindex(ctx_df.index)
    ctx_df["split"] = np.where(ctx_df.index <= pd.Timestamp(DEV_END), "dev", "test")
    ctx_df.to_parquet(daily_dir / "context_features.parquet")

    strategies = _build_frozen_strategies(returns, action_engine, ctx_full, ctx_intercept, cfg)
    dev_expected = pd.read_csv(results_dir / "dev_metrics.csv").set_index("strategy")
    test_expected = pd.read_csv(results_dir / "test_metrics.csv").set_index("strategy")

    exported: list[str] = []
    for name, strat in strategies.items():
        res = run_backtest(
            returns, strat, start_date=DEV_START, end_date=TEST_END, cost_bps=DEFAULT_COST_BPS
        )
        clean_df = _clean_daily_frame(res.daily)
        out_path = daily_dir / f"{name}.parquet"
        clean_df.to_parquet(out_path)
        exported.append(name)

        # Immediate parity verification against frozen summary CSVs
        reloaded = pd.read_parquet(out_path)
        for split_name, s_start, s_end, expected_df in [
            ("dev", DEV_START, DEV_END, dev_expected),
            ("test", TEST_START, TEST_END, test_expected),
        ]:
            m = compute_metrics(reloaded.loc[s_start:s_end], cash_series)
            for key, val in m.items():
                exp_val = float(expected_df.loc[name, key])
                if np.isnan(val) and np.isnan(exp_val):
                    continue
                if not np.isclose(val, exp_val, rtol=1e-10, atol=1e-12):
                    raise AssertionError(
                        f"Parity mismatch for {name} ({split_name}) metric '{key}': "
                        f"exported={val}, expected={exp_val}"
                    )

    print(f"Exported {len(exported)} strategy daily Parquet files + context_features.parquet.")
    print("Parity check PASSED: all dev and locked test metrics match frozen CSVs exactly.")
    return exported


if __name__ == "__main__":
    export_all_daily()
