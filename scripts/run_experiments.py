"""Reproducible experiment runner for dev tuning, sensitivity checks, and locked test evaluation.

Protocol enforced strictly:
1. Phase 1 (Dev tuning on 2008-01-01 .. 2018-12-31 ONLY):
   - Tune Hedge learning rate eta.
   - Tune Contextual Discounted Ridge (gamma, mu, kappa) without risk control.
   - Tune SA CVaR step sizes (beta_c, beta_eta, rho, lambda_max) for B = 1.2%.
   - Tune Discounted LinUCB exploration bonus ucb_alpha.
   - Record exact count of all configurations tried.
2. Phase 2 (Dev sensitivity analyses on 2008-01-01 .. 2018-12-31 ONLY):
   - Transaction costs: 0, 5, 10, 20 bps.
   - CVaR budget B: 0.8%, 1.2%, 1.8%.
   - Discount factor gamma: 0.98, 0.99, 0.995, 0.999, 1.0.
3. Phase 3 (Freeze hyperparameters & run locked test ONCE on 2019-01-01 .. 2026-11-30):
   - Models run continuously and causally from 2008-01-01 through 2026-11-30,
     and the locked test slice [2019-01-01, 2026-11-30] is evaluated once.
   - Compute full metrics, paired block bootstrap CIs (H1-H4), calm/stressed
     regime splits (including 2020 and 2022), and SA CVaR vs rolling 252-day CVaR check.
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
from raopa.backtester import BacktestResult, run_backtest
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
from raopa.evaluation import compute_metrics, paired_block_bootstrap
from raopa.features import ContextEngine
from raopa.learner import (
    BanditDiscountedRidgeLearner,
    ContextualAllocatorStrategy,
    DiscountedRidgeLearner,
)
from raopa.risk import OnlineCVaRController, warmup_ew_risk_init

RESULTS_DIR: Path = PROJECT_ROOT / "results"


def build_all_strategies(
    returns: pd.DataFrame,
    action_engine: ActionEngine,
    ctx_full: ContextEngine,
    ctx_intercept: ContextEngine,
    eta0: float,
    c0: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Instantiate fresh copies of all benchmark, main, and ablation strategies."""
    gamma = cfg["gamma"]
    mu = cfg["mu"]
    kappa = cfg["kappa"]
    budget = cfg["budget"]
    beta_c = cfg["beta_c"]
    beta_eta = cfg["beta_eta"]
    rho = cfg["rho"]
    lambda_max = cfg["lambda_max"]
    hedge_eta = cfg["hedge_eta"]
    ucb_alpha = cfg["ucb_alpha"]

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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prices, returns, snapshot_meta = load_snapshot(verify_hash=True)
    cash_series = returns[CASH_COL]

    # Causal pre-engines (ActionEngine caches per-date MV/MOM weights strictly from <= t)
    print("Initializing ActionEngine and ContextEngines (warm-up standardization only)...")
    action_engine = ActionEngine(returns, cache=True)
    ctx_full = ContextEngine(
        returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END, intercept_only=False
    )
    ctx_intercept = ContextEngine(
        returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END, intercept_only=True
    )
    eta0, c0 = warmup_ew_risk_init(returns, alpha=0.95, warmup_start=WARMUP_START, warmup_end=WARMUP_END)
    print(f"Warm-up EW init: eta_0 (95% VaR) = {eta0:.5f}, C_0 (95% CVaR) = {c0:.5f}")

    # Pre-warm ActionEngine cache over dev+test dates once (strictly causal per t_idx)
    dev_test_pos = np.flatnonzero(
        (returns.index >= pd.Timestamp(DEV_START)) & (returns.index <= pd.Timestamp(TEST_END))
    )
    for pos in dev_test_pos:
        action_engine.get_action_weights(int(pos))
        ctx_full.get_context(int(pos))
    print(f"Precomputed causal actions & contexts for {len(dev_test_pos)} trading days.")

    # =========================================================================
    # PHASE 1: DEVELOPMENT TUNING (2008-01-01 to 2018-12-31 ONLY)
    # =========================================================================
    n_configs_tried = 0
    tuning_log: dict[str, list[dict[str, Any]]] = {
        "hedge": [],
        "contextual_norisk": [],
        "risk_control": [],
        "linucb": [],
    }

    # 1a. Tune Hedge eta
    best_hedge = None
    for eta in [5.0, 10.0, 25.0, 50.0, 100.0]:
        n_configs_tried += 1
        res = run_backtest(returns, HedgeStrategy(action_engine, eta=eta), DEV_START, DEV_END, DEFAULT_COST_BPS)
        m = compute_metrics(res.daily, cash_series)
        row = {"eta": eta, **m}
        tuning_log["hedge"].append(row)
        if best_hedge is None or m["sharpe"] > best_hedge["sharpe"]:
            best_hedge = row
    assert best_hedge is not None
    print(f"[Dev] Best Hedge eta={best_hedge['eta']} (Sharpe={best_hedge['sharpe']:.3f})")

    # 1b. Tune Contextual Discounted Ridge (no risk control)
    best_ctx = None
    for gamma in [0.98, 0.99, 0.995, 0.999]:
        for mu in [1.0, 10.0, 100.0]:
            for kappa in [0.0, 0.5, 1.0, 2.0]:
                n_configs_tried += 1
                strat = ContextualAllocatorStrategy(
                    action_engine,
                    ctx_full,
                    DiscountedRidgeLearner(dim=5, gamma=gamma, mu=mu),
                    kappa=kappa,
                    risk_controller=None,
                )
                res = run_backtest(returns, strat, DEV_START, DEV_END, DEFAULT_COST_BPS)
                m = compute_metrics(res.daily, cash_series)
                row = {"gamma": gamma, "mu": mu, "kappa": kappa, **m}
                tuning_log["contextual_norisk"].append(row)
                if best_ctx is None or m["sharpe"] > best_ctx["sharpe"]:
                    best_ctx = row
    assert best_ctx is not None
    print(
        f"[Dev] Best Contextual (no risk): gamma={best_ctx['gamma']}, mu={best_ctx['mu']}, "
        f"kappa={best_ctx['kappa']} (Sharpe={best_ctx['sharpe']:.3f}, CVaR={best_ctx['cvar_95']*100:.2f}%)"
    )

    # 1c. Tune SA CVaR step sizes on dev for B = 1.2%
    default_budget = 0.012
    for beta_c in [0.01, 0.03, 0.05]:
        for beta_eta in [0.001, 0.003, 0.005]:
            for rho in [2.0, 10.0, 50.0]:
                for lambda_max in [2.0, 10.0]:
                    n_configs_tried += 1
                    ctrl = OnlineCVaRController(
                        returns=returns,
                        eta_init=eta0,
                        c_init=c0,
                        budget=default_budget,
                        alpha=0.95,
                        beta_c=beta_c,
                        beta_eta=beta_eta,
                        rho=rho,
                        lambda_max=lambda_max,
                    )
                    strat = ContextualAllocatorStrategy(
                        action_engine,
                        ctx_full,
                        DiscountedRidgeLearner(dim=5, gamma=best_ctx["gamma"], mu=best_ctx["mu"]),
                        kappa=best_ctx["kappa"],
                        risk_controller=ctrl,
                    )
                    res = run_backtest(returns, strat, DEV_START, DEV_END, DEFAULT_COST_BPS)
                    m = compute_metrics(res.daily, cash_series)
                    tuning_log["risk_control"].append(
                        {
                            "beta_c": beta_c,
                            "beta_eta": beta_eta,
                            "rho": rho,
                            "lambda_max": lambda_max,
                            **m,
                        }
                    )

    # Selection Rule 5: highest dev Sharpe among configs with dev CVaR <= 1.05 * B;
    # fallback to lowest dev CVaR if none satisfies.
    feasible = [r for r in tuning_log["risk_control"] if r["cvar_95"] <= 1.05 * default_budget]
    if feasible:
        best_risk = max(feasible, key=lambda r: r["sharpe"])
        risk_selection_note = f"{len(feasible)}/{len(tuning_log['risk_control'])} configs met dev CVaR <= 1.05*B"
    else:
        best_risk = min(tuning_log["risk_control"], key=lambda r: r["cvar_95"])
        risk_selection_note = "No config met dev CVaR <= 1.05*B; selected lowest dev CVaR"
    print(
        f"[Dev] Best Risk Control ({risk_selection_note}): "
        f"beta_c={best_risk['beta_c']}, beta_eta={best_risk['beta_eta']}, "
        f"rho={best_risk['rho']}, lambda_max={best_risk['lambda_max']} "
        f"(Sharpe={best_risk['sharpe']:.3f}, CVaR={best_risk['cvar_95']*100:.2f}%)"
    )

    # 1d. Tune Discounted LinUCB ucb_alpha on dev
    best_ucb = None
    for ucb_alpha in [0.001, 0.005, 0.01, 0.05, 0.1]:
        n_configs_tried += 1
        ctrl = OnlineCVaRController(
            returns=returns,
            eta_init=eta0,
            c_init=c0,
            budget=default_budget,
            alpha=0.95,
            beta_c=best_risk["beta_c"],
            beta_eta=best_risk["beta_eta"],
            rho=best_risk["rho"],
            lambda_max=best_risk["lambda_max"],
        )
        strat = ContextualAllocatorStrategy(
            action_engine,
            ctx_full,
            BanditDiscountedRidgeLearner(
                dim=5, gamma=best_ctx["gamma"], mu=best_ctx["mu"], ucb_alpha=ucb_alpha
            ),
            kappa=best_ctx["kappa"],
            risk_controller=ctrl,
        )
        res = run_backtest(returns, strat, DEV_START, DEV_END, DEFAULT_COST_BPS)
        m = compute_metrics(res.daily, cash_series)
        row = {"ucb_alpha": ucb_alpha, **m}
        tuning_log["linucb"].append(row)
        if best_ucb is None or m["sharpe"] > best_ucb["sharpe"]:
            best_ucb = row
    assert best_ucb is not None
    print(f"[Dev] Best LinUCB ucb_alpha={best_ucb['ucb_alpha']} (Sharpe={best_ucb['sharpe']:.3f})")
    print(f"[Dev] Total tuning configurations evaluated: {n_configs_tried}")

    frozen_cfg = {
        "hedge_eta": best_hedge["eta"],
        "gamma": best_ctx["gamma"],
        "mu": best_ctx["mu"],
        "kappa": best_ctx["kappa"],
        "budget": default_budget,
        "beta_c": best_risk["beta_c"],
        "beta_eta": best_risk["beta_eta"],
        "rho": best_risk["rho"],
        "lambda_max": best_risk["lambda_max"],
        "ucb_alpha": best_ucb["ucb_alpha"],
        "eta_init_warmup_ew": eta0,
        "c_init_warmup_ew": c0,
        "n_configs_tried": n_configs_tried,
        "risk_selection_note": risk_selection_note,
    }
    (RESULTS_DIR / "frozen_config.json").write_text(
        json.dumps(frozen_cfg, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(tuning_log["risk_control"]).to_csv(
        RESULTS_DIR / "dev_tuning_risk_control.csv", index=False
    )

    # =========================================================================
    # PHASE 2: DEV SENSITIVITY ANALYSES (2008-2018 ONLY)
    # =========================================================================
    print("Running dev sensitivity analyses (costs, budgets, gamma)...")

    # 2a. Cost sensitivity: 0, 5, 10, 20 bps
    cost_rows = []
    for cost_bps in [0.0, 5.0, 10.0, 20.0]:
        strats = build_all_strategies(
            returns, action_engine, ctx_full, ctx_intercept, eta0, c0, frozen_cfg
        )
        for name, strat in strats.items():
            res = run_backtest(returns, strat, DEV_START, DEV_END, cost_bps=cost_bps)
            m = compute_metrics(res.daily, cash_series)
            cost_rows.append({"cost_bps": cost_bps, "strategy": name, **m})
    pd.DataFrame(cost_rows).to_csv(RESULTS_DIR / "dev_sensitivity_costs.csv", index=False)

    # 2b. Budget sensitivity: B in {0.8%, 1.2%, 1.8%}
    budget_rows = []
    for B in [0.008, 0.012, 0.018]:
        cfg_b = {**frozen_cfg, "budget": B}
        strat = build_all_strategies(
            returns, action_engine, ctx_full, ctx_intercept, eta0, c0, cfg_b
        )["Contextual_Risk"]
        res = run_backtest(returns, strat, DEV_START, DEV_END, DEFAULT_COST_BPS)
        m = compute_metrics(res.daily, cash_series)
        budget_rows.append({"budget": B, **m})
    pd.DataFrame(budget_rows).to_csv(RESULTS_DIR / "dev_sensitivity_budget.csv", index=False)

    # 2c. Gamma sensitivity: {0.98, 0.99, 0.995, 0.999, 1.0}
    gamma_rows = []
    for g in [0.98, 0.99, 0.995, 0.999, 1.0]:
        cfg_g = {**frozen_cfg, "gamma": g}
        strat = build_all_strategies(
            returns, action_engine, ctx_full, ctx_intercept, eta0, c0, cfg_g
        )["Contextual_Risk"]
        res = run_backtest(returns, strat, DEV_START, DEV_END, DEFAULT_COST_BPS)
        m = compute_metrics(res.daily, cash_series)
        gamma_rows.append({"gamma": g, **m})
    pd.DataFrame(gamma_rows).to_csv(RESULTS_DIR / "dev_sensitivity_gamma.csv", index=False)

    # =========================================================================
    # PHASE 3: LOCKED TEST RUN (ONCE, 2008-01-01 -> 2026-11-30 CONTINUOUS CAUSAL)
    # =========================================================================
    print("Running locked continuous causal backtest (2008-2026) with frozen hyperparameters...")
    final_strats = build_all_strategies(
        returns, action_engine, ctx_full, ctx_intercept, eta0, c0, frozen_cfg
    )
    full_results: dict[str, BacktestResult] = {}
    for name, strat in final_strats.items():
        full_results[name] = run_backtest(
            returns, strat, start_date=DEV_START, end_date=TEST_END, cost_bps=DEFAULT_COST_BPS
        )

    # Evaluate Dev (2008-2018) and Locked Test (2019-2026) metrics
    dev_metrics = []
    test_metrics = []
    for name, res in full_results.items():
        dev_slice = res.daily.loc[DEV_START:DEV_END]
        test_slice = res.daily.loc[TEST_START:TEST_END]
        dev_metrics.append({"strategy": name, **compute_metrics(dev_slice, cash_series)})
        test_metrics.append({"strategy": name, **compute_metrics(test_slice, cash_series)})

    dev_df = pd.DataFrame(dev_metrics)
    test_df = pd.DataFrame(test_metrics)
    dev_df.to_csv(RESULTS_DIR / "dev_metrics.csv", index=False)
    test_df.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)

    # Regime breakdown on locked test set: 2020 (COVID), 2022 (Rate-Hike), Calm Test Years
    regime_rows = []
    for name, res in full_results.items():
        ts = res.daily.loc[TEST_START:TEST_END]
        regimes = {
            "Test_2020_COVID": ts.loc["2020-01-01":"2020-12-31"],
            "Test_2022_RateHike": ts.loc["2022-01-01":"2022-12-31"],
            "Test_Calm_OtherYears": ts.loc[
                ~ts.index.year.isin([2020, 2022])
            ],
        }
        for reg_name, reg_df in regimes.items():
            regime_rows.append(
                {"regime": reg_name, "strategy": name, **compute_metrics(reg_df, cash_series)}
            )
    pd.DataFrame(regime_rows).to_csv(RESULTS_DIR / "test_regimes.csv", index=False)

    # Paired block bootstrap CIs for H1, H2, H3, H4 (both dev and locked test)
    comparisons = [
        ("H1_vs_Hedge", "Contextual_NoRisk", "Hedge"),
        ("H1_vs_Intercept", "Contextual_NoRisk", "Intercept_Ridge"),
        ("H2_Risk_vs_NoRisk", "Contextual_Risk", "Contextual_NoRisk"),
        ("H3_Discount_vs_Gamma1", "Contextual_Risk", "Contextual_Risk_Gamma1"),
        ("H4_FullInfo_vs_Bandit", "Contextual_Risk", "Bandit_Ridge_Risk"),
        ("H4_FullInfo_vs_LinUCB", "Contextual_Risk", "LinUCB_Risk"),
        ("Main_vs_EW", "Contextual_Risk", "EW"),
        ("Main_vs_MV", "Contextual_Risk", "MV"),
        ("Main_vs_MOM", "Contextual_Risk", "MOM"),
    ]
    boot_rows = []
    for split_name, s_start, s_end in [("dev", DEV_START, DEV_END), ("test", TEST_START, TEST_END)]:
        for label, strat_a, strat_b in comparisons:
            df_a = full_results[strat_a].daily.loc[s_start:s_end]
            df_b = full_results[strat_b].daily.loc[s_start:s_end]
            cash_sub = cash_series.reindex(df_a.index).to_numpy(dtype=float)
            boot = paired_block_bootstrap(
                df_a["net_return"].to_numpy(dtype=float),
                df_b["net_return"].to_numpy(dtype=float),
                cash_sub,
                n_boot=2000,
                block_len=21,
                seed=42,
            )
            boot_rows.append(
                {"split": split_name, "comparison": label, "A": strat_a, "B": strat_b, **boot}
            )
    pd.DataFrame(boot_rows).to_csv(RESULTS_DIR / "bootstrap_comparisons.csv", index=False)

    # Diagnostic check: SA CVaR tracker C_t vs 252-day rolling empirical CVaR + action mix
    main_test = full_results["Contextual_Risk"].daily.loc[TEST_START:TEST_END]
    valid_diag = main_test[["sa_cvar", "rolling_cvar_252", "sa_lambda", "sa_eta"]].dropna()
    action_counts_dev = (
        full_results["Contextual_Risk"].daily.loc[DEV_START:DEV_END, "decided_action"]
        .value_counts(normalize=True)
        .to_dict()
    )
    action_counts_test = (
        main_test["decided_action"].value_counts(normalize=True).to_dict()
    )
    diagnostics = {
        "test_sa_vs_rolling_cvar_corr": float(valid_diag["sa_cvar"].corr(valid_diag["rolling_cvar_252"])),
        "test_sa_vs_rolling_cvar_mae": float(
            np.mean(np.abs(valid_diag["sa_cvar"] - valid_diag["rolling_cvar_252"]))
        ),
        "test_mean_sa_cvar": float(valid_diag["sa_cvar"].mean()),
        "test_mean_rolling_cvar_252": float(valid_diag["rolling_cvar_252"].mean()),
        "test_mean_lambda": float(valid_diag["sa_lambda"].mean()),
        "test_frac_lambda_positive": float((valid_diag["sa_lambda"] > 0).mean()),
        "dev_action_shares": {str(int(k)): float(v) for k, v in action_counts_dev.items()},
        "test_action_shares": {str(int(k)): float(v) for k, v in action_counts_test.items()},
        "snapshot_retrieved_at_utc": snapshot_meta["retrieved_at_utc"],
    }
    (RESULTS_DIR / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== LOCKED TEST RESULTS (2019-01-01 to 2026-11-30, 5 bps) ===")
    cols = ["strategy", "ann_return", "ann_vol", "sharpe", "max_drawdown", "cvar_95", "ann_turnover", "exceedance_rate"]
    print(test_df[cols].to_string(index=False))
    print("\nSaved all experiment outputs to results/.")


if __name__ == "__main__":
    main()
