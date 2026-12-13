"""Read-only quantitative research dashboard for RAOPA (v1.1).

Run locally:
    .venv/bin/streamlit run app/dashboard.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from raopa.actions import ACTION_NAMES, ActionEngine
from raopa.config import DEV_END, DEV_START, WARMUP_END, WARMUP_START
from raopa.dashboard_data import (
    STRATEGY_ORDER,
    compute_action_shares,
    load_context_features,
    load_daily_strategy,
    load_frozen_artifacts,
    run_dev_only_experiment,
)
from raopa.data import load_snapshot
from raopa.features import ContextEngine

# Restrained editorial color palette (colorblind-considerate, zero neon)
PALETTE = {
    "Contextual_Risk": "#1E3A5F",
    "Contextual_NoRisk": "#2F6F4E",
    "Contextual_Risk_Gamma1": "#5B7C99",
    "Bandit_Ridge_Risk": "#9CA3AF",
    "LinUCB_Risk": "#B45309",
    "Hedge": "#7C3AED",
    "Intercept_Ridge": "#A1A1AA",
    "EW": "#18181B",
    "MV": "#0F766E",
    "MOM": "#991B1B",
    "CASH": "#71717A",
}

ACTION_COLORS = {
    "EW": "#18181B",
    "MV": "#0F766E",
    "MOM": "#991B1B",
    "CASH": "#A1A1AA",
}

SPLIT_LABELS = {
    "Locked Test (2019–2026)": "test",
    "Development (2008–2018)": "dev",
    "Full Causal Run (2008–2026)": "all",
}


def _style_fig(fig: go.Figure, height: int = 380, y_title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=20, t=36, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color="#18181B"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ECECEE", zeroline=False, linecolor="#D4D4D8")
    fig.update_yaxes(
        title_text=y_title,
        showgrid=True,
        gridcolor="#ECECEE",
        zeroline=True,
        zerolinecolor="#D4D4D8",
        linecolor="#D4D4D8",
    )
    return fig


@st.cache_data(show_spinner=False)
def _get_artifacts() -> dict:
    return load_frozen_artifacts()


@st.cache_data(show_spinner=False)
def _get_daily(strategy: str, split: str) -> pd.DataFrame:
    return load_daily_strategy(strategy, split=split)


@st.cache_data(show_spinner=False)
def _get_context(split: str) -> pd.DataFrame:
    return load_context_features(split=split)


@st.cache_resource(show_spinner="Precomputing causal dev actions (2008–2018)...")
def _get_dev_engines():
    prices, returns, _ = load_snapshot(verify_hash=True)
    action_engine = ActionEngine(returns, cache=True)
    context_engine = ContextEngine(
        returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END
    )
    dev_pos = np.flatnonzero(
        (returns.index >= pd.Timestamp(DEV_START)) & (returns.index <= pd.Timestamp(DEV_END))
    )
    for pos in dev_pos:
        action_engine.get_action_weights(int(pos))
        context_engine.get_context(int(pos))
    return returns, action_engine, context_engine


def _format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    order_map = {name: i for i, name in enumerate(STRATEGY_ORDER)}
    out["_ord"] = out["strategy"].map(lambda s: order_map.get(s, 99))
    out = out.sort_values("_ord").drop(columns=["_ord"])
    return pd.DataFrame(
        {
            "Strategy": out["strategy"],
            "Ann. Return": out["ann_return"].map(lambda v: f"{v*100:+.2f}%"),
            "Ann. Vol": out["ann_vol"].map(lambda v: f"{v*100:.2f}%"),
            "Sharpe": out["sharpe"].map(lambda v: f"{v:.3f}"),
            "Max DD": out["max_drawdown"].map(lambda v: f"{v*100:.2f}%"),
            "Daily 95% CVaR": out["cvar_95"].map(lambda v: f"{v*100:.2f}%"),
            "Ann. Turnover": out["ann_turnover"].map(lambda v: f"{v:.2f}x"),
            "Exceedance": out["exceedance_rate"].map(
                lambda v: "—" if pd.isna(v) else f"{v*100:.2f}%"
            ),
        }
    )


def render_overview(art: dict) -> None:
    cfg = art["frozen_config"]
    meta = art["snapshot_meta"]
    test_m = art["test_metrics"].set_index("strategy")

    st.header("Overview")
    st.markdown(
        "Can contextual online learning with stochastic-approximation CVaR control improve the "
        "trade-off between net return, tail risk, and turnover when allocating daily among four "
        "long-only portfolios (`EW`, `MV`, `MOM`, `CASH`) across 10 liquid ETFs and 3-month US T-bills?"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Locked Test Period", "2019–2026", "Run once, frozen")
    c2.metric("Dev Configs Tried", f"{cfg['n_configs_tried']}", "2008–2018 only")
    c3.metric(
        "Contextual_NoRisk Sharpe",
        f"{test_m.loc['Contextual_NoRisk', 'sharpe']:.3f}",
        f"CVaR {test_m.loc['Contextual_NoRisk', 'cvar_95']*100:.2f}%",
    )
    c4.metric(
        "Contextual_Risk CVaR",
        f"{test_m.loc['Contextual_Risk', 'cvar_95']*100:.2f}%",
        f"Budget {cfg['budget']*100:.1f}% | Sharpe {test_m.loc['Contextual_Risk', 'sharpe']:.3f}",
    )

    st.subheader("Hypothesis Verdicts (Locked Test, 2019–2026)")
    verdicts = pd.DataFrame(
        [
            {
                "Hypothesis": "H1 — Market context",
                "Verdict": "Inconclusive",
                "Evidence (Locked Test)": (
                    "Contextual_NoRisk achieved the highest test Sharpe (0.604 vs 0.508 Hedge) "
                    "and lower CVaR (-0.51%, p < 0.001) with 6x lower turnover, but the Sharpe "
                    "difference (+0.096, 95% CI [-0.18, +0.37]) is not statistically significant."
                ),
            },
            {
                "Hypothesis": "H2 — Online CVaR control",
                "Verdict": "Confirmed (tail risk) / Rejected (Sharpe)",
                "Evidence (Locked Test)": (
                    "Halved daily 95% CVaR from 1.66% to 0.84% (p < 0.001) with 5.08% exceedance, "
                    "but Sharpe fell to 0.029 because 66.4% allocation to bond-heavy MV suffered "
                    "during the 2022 rate-hike sell-off (-18.5%)."
                ),
            },
            {
                "Hypothesis": "H3 — Discounting old data",
                "Verdict": "Rejected",
                "Evidence (Locked Test)": (
                    "Dev tuning selected gamma = 0.999 (minimal forgetting); test Sharpe (0.029) "
                    "and CVaR (0.84%) were indistinguishable from gamma = 1.0 (0.081, p = 0.753)."
                ),
            },
            {
                "Hypothesis": "H4 — Full info vs. bandit",
                "Verdict": "Mechanistically supported",
                "Evidence (Locked Test)": (
                    "Greedy bandit ridge locked into 100% CASH due to switching-cost inertia; "
                    "LinUCB escaped CASH but doubled turnover (3.66x/yr) and scored -0.372 Sharpe "
                    "(vs +0.029 full-info, p = 0.274)."
                ),
            },
        ]
    )
    st.dataframe(verdicts, use_container_width=True, hide_index=True)

    st.caption(
        "Methodological note: Choosing 10 ETFs known to survive in 2026 introduces selection/survivorship "
        "bias. The CVaR penalty in the decision rule is a heuristic with no convergence or feasibility guarantee."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander("Frozen Hyperparameters (tuned on 2008–2018 dev only)"):
            st.json(cfg)
    with col_b:
        with st.expander("Frozen Data Snapshot Provenance"):
            st.json(meta)


def render_performance(art: dict) -> None:
    st.header("Performance")
    c_split, c_strats = st.columns([1, 2])
    split_label = c_split.selectbox("Evaluation window", list(SPLIT_LABELS.keys()), index=0)
    split = SPLIT_LABELS[split_label]

    default_strats = ["Contextual_Risk", "Contextual_NoRisk", "EW", "MV", "Hedge"]
    selected = c_strats.multiselect(
        "Strategies to plot",
        list(STRATEGY_ORDER),
        default=default_strats,
    )

    if selected:
        fig_w = go.Figure()
        fig_dd = go.Figure()
        for name in selected:
            df = _get_daily(name, split)
            color = PALETTE.get(name, "#3F3F46")
            width = 2.4 if name in {"Contextual_Risk", "Contextual_NoRisk"} else 1.5
            fig_w.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["wealth_rebased"],
                    name=name,
                    mode="lines",
                    line=dict(color=color, width=width),
                )
            )
            fig_dd.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["drawdown"] * 100.0,
                    name=name,
                    mode="lines",
                    line=dict(color=color, width=width),
                )
            )

        if split == "all":
            for fig in (fig_w, fig_dd):
                fig.add_vline(
                    x="2019-01-01",
                    line_dash="dot",
                    line_color="#71717A",
                    annotation_text="Locked test start",
                    annotation_position="top right",
                )

        st.subheader("Rebased Cumulative Wealth (start = 1.00)")
        st.plotly_chart(_style_fig(fig_w, height=380, y_title="Wealth"), use_container_width=True)

        st.subheader("Drawdown (%)")
        st.plotly_chart(_style_fig(fig_dd, height=280, y_title="Drawdown (%)"), use_container_width=True)

    st.subheader("Summary Metrics (5 bps ETF cost)")
    if split == "dev":
        st.dataframe(_format_metrics_table(art["dev_metrics"]), use_container_width=True, hide_index=True)
    elif split == "test":
        st.dataframe(_format_metrics_table(art["test_metrics"]), use_container_width=True, hide_index=True)
    else:
        tab_t, tab_d = st.tabs(["Locked Test (2019–2026)", "Development (2008–2018)"])
        with tab_t:
            st.dataframe(_format_metrics_table(art["test_metrics"]), use_container_width=True, hide_index=True)
        with tab_d:
            st.dataframe(_format_metrics_table(art["dev_metrics"]), use_container_width=True, hide_index=True)


def render_risk_control(art: dict) -> None:
    st.header("Online SA CVaR Risk Control")
    cfg = art["frozen_config"]
    budget_pct = cfg["budget"] * 100.0

    c1, c2 = st.columns(2)
    strat_name = c1.selectbox(
        "Risk-controlled strategy",
        ["Contextual_Risk", "Contextual_Risk_Gamma1", "LinUCB_Risk", "Bandit_Ridge_Risk"],
        index=0,
    )
    split_label = c2.selectbox(
        "Window",
        ["Locked Test (2019–2026)", "Development (2008–2018)", "Full Causal Run (2008–2026)"],
        index=0,
    )
    split = SPLIT_LABELS[split_label]
    df = _get_daily(strat_name, split)

    valid = df[["sa_cvar", "rolling_cvar_252", "sa_eta", "sa_lambda", "sa_exceeded"]].dropna()
    corr = float(valid["sa_cvar"].corr(valid["rolling_cvar_252"])) if len(valid) > 2 else np.nan
    mae = float(np.mean(np.abs(valid["sa_cvar"] - valid["rolling_cvar_252"]))) * 100.0 if len(valid) else np.nan
    exc_rate = float(df["sa_exceeded"].dropna().mean()) * 100.0
    pos_lam = float((df["sa_lambda"].dropna() > 0).mean()) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exceedance Rate", f"{exc_rate:.2f}%", "Target: 5.00%")
    m2.metric("SA vs 252d Rolling Corr", f"{corr:.3f}" if np.isfinite(corr) else "—")
    m3.metric("SA vs 252d Rolling MAE", f"{mae:.2f}%" if np.isfinite(mae) else "—")
    m4.metric("Days with lambda > 0", f"{pos_lam:.1f}%")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=("Daily 95% CVaR & VaR Tracking (%)", "Risk Multiplier lambda_t"),
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["sa_cvar"] * 100.0,
            name="SA CVaR (C_t)",
            line=dict(color="#1E3A5F", width=2.0),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["rolling_cvar_252"] * 100.0,
            name="252d Rolling CVaR",
            line=dict(color="#0F766E", width=1.6, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["sa_eta"] * 100.0,
            name="SA VaR (eta_t)",
            line=dict(color="#71717A", width=1.2),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=budget_pct,
        line_dash="dot",
        line_color="#991B1B",
        annotation_text=f"Budget B = {budget_pct:.1f}%",
        row=1,
        col=1,
    )

    exc_days = df.loc[df["sa_exceeded"] == 1.0]
    fig.add_trace(
        go.Scatter(
            x=exc_days.index,
            y=exc_days["net_loss"] * 100.0,
            name="Realised exceedance (L_t > eta_{t-1})",
            mode="markers",
            marker=dict(color="#991B1B", size=4, opacity=0.55),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["sa_lambda"],
            name="lambda_t",
            line=dict(color="#B45309", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(180, 83, 9, 0.12)",
        ),
        row=2,
        col=1,
    )

    _style_fig(fig, height=560)
    fig.update_yaxes(title_text="Daily loss (%)", row=1, col=1)
    fig.update_yaxes(title_text="lambda", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


def render_decisions(art: dict) -> None:
    st.header("Decisions & Market Context")
    c1, c2 = st.columns(2)
    strat_name = c1.selectbox(
        "Strategy",
        ["Contextual_Risk", "Contextual_NoRisk", "Contextual_Risk_Gamma1", "LinUCB_Risk", "Hedge"],
        index=0,
    )
    split_label = c2.selectbox(
        "Window",
        ["Locked Test (2019–2026)", "Development (2008–2018)", "Full Causal Run (2008–2026)"],
        index=0,
    )
    split = SPLIT_LABELS[split_label]

    df = _get_daily(strat_name, split)
    ctx = _get_context(split)
    shares = compute_action_shares(df)

    cols = st.columns(4)
    for idx, action_name in enumerate(ACTION_NAMES):
        cols[idx].metric(f"{action_name} Share", f"{shares[action_name]*100:.1f}%")

    # Action timeline
    fig_act = go.Figure()
    for action_idx, action_name in enumerate(ACTION_NAMES):
        sub = df.loc[df["decided_action"] == action_idx]
        fig_act.add_trace(
            go.Scatter(
                x=sub.index,
                y=[action_name] * len(sub),
                mode="markers",
                name=action_name,
                marker=dict(color=ACTION_COLORS[action_name], size=5, symbol="square"),
            )
        )
    st.subheader("Daily Chosen Action")
    _style_fig(fig_act, height=240, y_title="Action")
    fig_act.update_yaxes(categoryorder="array", categoryarray=list(reversed(ACTION_NAMES)))
    st.plotly_chart(fig_act, use_container_width=True)

    # Context features
    st.subheader("Standardized Market Context Features (warm-up z-scores)")
    feat_labels = {
        "spy_ret_21d": "SPY 21d Return (z)",
        "spy_vol_21d": "SPY 21d Volatility (z)",
        "avg_corr_63d": "Avg 63d ETF Correlation (z)",
        "spy_dd_252d": "SPY 252d Drawdown (z)",
    }
    feat_colors = ["#1E3A5F", "#991B1B", "#B45309", "#0F766E"]
    fig_ctx = go.Figure()
    for (col_name, label), color in zip(feat_labels.items(), feat_colors):
        fig_ctx.add_trace(
            go.Scatter(
                x=ctx.index,
                y=ctx[col_name],
                name=label,
                line=dict(color=color, width=1.4),
            )
        )
    st.plotly_chart(_style_fig(fig_ctx, height=340, y_title="z-score"), use_container_width=True)


def render_hypothesis_tests(art: dict) -> None:
    st.header("Paired Block Bootstrap Tests")
    st.caption(
        "Circular paired block bootstrap (2,000 resamples, 21-trading-day blocks). "
        "Positive delta Sharpe favors A; negative delta CVaR favors A (lower tail loss)."
    )

    split_choice = st.radio(
        "Evaluation split",
        ["Locked Test (2019–2026)", "Development (2008–2018)"],
        horizontal=True,
    )
    split_key = "test" if "Test" in split_choice else "dev"
    boot = art["bootstrap"].loc[art["bootstrap"]["split"] == split_key].copy()
    boot["label"] = boot["comparison"] + " (" + boot["A"] + " vs " + boot["B"] + ")"

    col1, col2 = st.columns(2)

    # Sharpe difference forest plot
    fig_s = go.Figure()
    fig_s.add_trace(
        go.Scatter(
            x=boot["sharpe_diff"],
            y=boot["label"],
            mode="markers",
            marker=dict(color="#1E3A5F", size=8),
            error_x=dict(
                type="data",
                symmetric=False,
                array=boot["sharpe_ci_hi"] - boot["sharpe_diff"],
                arrayminus=boot["sharpe_diff"] - boot["sharpe_ci_lo"],
                color="#1E3A5F",
                thickness=1.6,
            ),
            showlegend=False,
        )
    )
    fig_s.add_vline(x=0.0, line_dash="dot", line_color="#991B1B")
    _style_fig(fig_s, height=400)
    fig_s.update_xaxes(title_text="Delta Sharpe (A - B, 95% CI)")
    fig_s.update_yaxes(autorange="reversed")
    col1.plotly_chart(fig_s, use_container_width=True)

    # CVaR difference forest plot
    fig_c = go.Figure()
    fig_c.add_trace(
        go.Scatter(
            x=boot["cvar_diff"] * 100.0,
            y=boot["label"],
            mode="markers",
            marker=dict(color="#0F766E", size=8),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(boot["cvar_ci_hi"] - boot["cvar_diff"]) * 100.0,
                arrayminus=(boot["cvar_diff"] - boot["cvar_ci_lo"]) * 100.0,
                color="#0F766E",
                thickness=1.6,
            ),
            showlegend=False,
        )
    )
    fig_c.add_vline(x=0.0, line_dash="dot", line_color="#991B1B")
    _style_fig(fig_c, height=400)
    fig_c.update_xaxes(title_text="Delta Daily 95% CVaR (%, A - B, 95% CI)")
    fig_c.update_yaxes(autorange="reversed", showticklabels=False)
    col2.plotly_chart(fig_c, use_container_width=True)

    table = pd.DataFrame(
        {
            "Comparison": boot["comparison"],
            "A": boot["A"],
            "B": boot["B"],
            "Delta Sharpe": boot["sharpe_diff"].map(lambda v: f"{v:+.3f}"),
            "Sharpe 95% CI": [
                f"[{lo:+.3f}, {hi:+.3f}]" for lo, hi in zip(boot["sharpe_ci_lo"], boot["sharpe_ci_hi"])
            ],
            "Sharpe p": boot["sharpe_p"].map(lambda v: f"{v:.3f}"),
            "Delta CVaR": boot["cvar_diff"].map(lambda v: f"{v*100:+.2f}%"),
            "CVaR 95% CI": [
                f"[{lo*100:+.2f}%, {hi*100:+.2f}%]"
                for lo, hi in zip(boot["cvar_ci_lo"], boot["cvar_ci_hi"])
            ],
            "CVaR p": boot["cvar_p"].map(lambda v: f"{v:.3f}"),
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def render_regimes_and_sensitivity(art: dict) -> None:
    st.header("Regimes & Development Sensitivity")

    st.subheader("Locked Test Regime Breakdown (2019–2026)")
    reg = art["test_regimes"]
    focus_strats = ["EW", "MV", "Hedge", "Contextual_NoRisk", "Contextual_Risk", "LinUCB_Risk"]
    reg_sub = reg.loc[reg["strategy"].isin(focus_strats)].copy()

    c1, c2 = st.columns(2)
    fig_rs = go.Figure()
    fig_rc = go.Figure()
    for reg_name, color in [
        ("Test_2020_COVID", "#B45309"),
        ("Test_2022_RateHike", "#991B1B"),
        ("Test_Calm_OtherYears", "#1E3A5F"),
    ]:
        sub = reg_sub.loc[reg_sub["regime"] == reg_name].set_index("strategy").reindex(focus_strats)
        label = reg_name.replace("Test_", "").replace("_", " ")
        fig_rs.add_trace(go.Bar(x=focus_strats, y=sub["sharpe"], name=label, marker_color=color))
        fig_rc.add_trace(
            go.Bar(x=focus_strats, y=sub["cvar_95"] * 100.0, name=label, marker_color=color)
        )

    fig_rs.update_layout(barmode="group")
    fig_rc.update_layout(barmode="group")
    c1.plotly_chart(_style_fig(fig_rs, height=340, y_title="Sharpe Ratio"), use_container_width=True)
    c2.plotly_chart(_style_fig(fig_rc, height=340, y_title="Daily 95% CVaR (%)"), use_container_width=True)

    st.divider()
    st.subheader("Development Sensitivity Checks (2008–2018 Only)")
    s_tab1, s_tab2, s_tab3 = st.tabs(["Transaction Costs", "CVaR Budget (B)", "Discount Factor (gamma)"])

    with s_tab1:
        sc = art["sens_costs"]
        fig_cost = go.Figure()
        for name in ["Contextual_Risk", "Contextual_NoRisk", "EW", "MV", "Hedge", "LinUCB_Risk"]:
            sub = sc.loc[sc["strategy"] == name]
            fig_cost.add_trace(
                go.Scatter(
                    x=sub["cost_bps"],
                    y=sub["sharpe"],
                    name=name,
                    mode="lines+markers",
                    line=dict(color=PALETTE.get(name, "#3F3F46"), width=2),
                )
            )
        fig_cost.update_xaxes(title_text="One-way ETF cost (bps)", tickvals=[0, 5, 10, 20])
        st.plotly_chart(_style_fig(fig_cost, height=340, y_title="Dev Sharpe"), use_container_width=True)

    with s_tab2:
        sb = art["sens_budget"]
        fig_b = make_subplots(specs=[[{"secondary_y": True}]])
        fig_b.add_trace(
            go.Bar(
                x=[f"{b*100:.1f}%" for b in sb["budget"]],
                y=sb["cvar_95"] * 100.0,
                name="Realised Dev 95% CVaR (%)",
                marker_color="#1E3A5F",
            ),
            secondary_y=False,
        )
        fig_b.add_trace(
            go.Scatter(
                x=[f"{b*100:.1f}%" for b in sb["budget"]],
                y=sb["sharpe"],
                name="Dev Sharpe",
                mode="lines+markers",
                line=dict(color="#B45309", width=2.2),
            ),
            secondary_y=True,
        )
        _style_fig(fig_b, height=340)
        fig_b.update_yaxes(title_text="Realised CVaR (%)", secondary_y=False)
        fig_b.update_yaxes(title_text="Dev Sharpe", secondary_y=True)
        st.plotly_chart(fig_b, use_container_width=True)

    with s_tab3:
        sg = art["sens_gamma"]
        fig_g = make_subplots(specs=[[{"secondary_y": True}]])
        fig_g.add_trace(
            go.Scatter(
                x=sg["gamma"].astype(str),
                y=sg["sharpe"],
                name="Dev Sharpe",
                mode="lines+markers",
                line=dict(color="#1E3A5F", width=2.2),
            ),
            secondary_y=False,
        )
        fig_g.add_trace(
            go.Scatter(
                x=sg["gamma"].astype(str),
                y=sg["ann_turnover"],
                name="Annualised Turnover",
                mode="lines+markers",
                line=dict(color="#991B1B", width=1.8, dash="dash"),
            ),
            secondary_y=True,
        )
        _style_fig(fig_g, height=340)
        fig_g.update_xaxes(title_text="Discount factor gamma")
        fig_g.update_yaxes(title_text="Dev Sharpe", secondary_y=False)
        fig_g.update_yaxes(title_text="Annualised Turnover (x)", secondary_y=True)
        st.plotly_chart(fig_g, use_container_width=True)

    st.divider()
    st.subheader("Interactive Sensitivity Sandbox (Development 2008–2018 Only)")
    st.caption(
        "Re-runs are hard-locked in code to end_date <= 2018-12-31. "
        "Locked test results (2019–2026) cannot be re-run or snooped from this panel."
    )

    cfg = art["frozen_config"]
    with st.form("dev_sandbox"):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        gamma = r1c1.slider("Discount gamma", 0.950, 1.000, float(cfg["gamma"]), step=0.001, format="%.3f")
        mu = r1c2.select_slider("Ridge penalty mu", options=[1.0, 5.0, 10.0, 50.0, 100.0, 250.0], value=float(cfg["mu"]))
        kappa = r1c3.slider("Turnover penalty kappa", 0.0, 4.0, float(cfg["kappa"]), step=0.25)
        cost_bps = r1c4.slider("ETF cost (bps)", 0.0, 25.0, 5.0, step=1.0)

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
        use_risk = r2c1.checkbox("Enable SA CVaR control", value=True)
        budget_pct = r2c2.slider("CVaR budget B (%)", 0.5, 2.5, float(cfg["budget"] * 100.0), step=0.1)
        beta_c = r2c3.slider("Step size beta_C", 0.005, 0.100, float(cfg["beta_c"]), step=0.005, format="%.3f")
        beta_eta = r2c4.slider("Step size beta_eta", 0.001, 0.010, float(cfg["beta_eta"]), step=0.001, format="%.3f")
        rho = r2c5.slider("Multiplier step rho", 0.0, 100.0, float(cfg["rho"]), step=5.0)

        submitted = st.form_submit_button("Run 2008–2018 Dev Backtest")

    if submitted:
        returns, action_engine, context_engine = _get_dev_engines()
        custom_daily, custom_m = run_dev_only_experiment(
            gamma=gamma,
            mu=mu,
            kappa=kappa,
            budget=budget_pct / 100.0,
            beta_c=beta_c,
            beta_eta=beta_eta,
            rho=rho,
            lambda_max=float(cfg["lambda_max"]),
            cost_bps=cost_bps,
            use_risk_control=use_risk,
            end_date=DEV_END,
            action_engine=action_engine,
            context_engine=context_engine,
            returns=returns,
        )
        frozen_dev = art["dev_metrics"].set_index("strategy").loc["Contextual_Risk"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Dev Sharpe", f"{custom_m['sharpe']:.3f}", f"{custom_m['sharpe'] - frozen_dev['sharpe']:+.3f} vs frozen")
        k2.metric("Dev 95% CVaR", f"{custom_m['cvar_95']*100:.2f}%", f"{(custom_m['cvar_95'] - frozen_dev['cvar_95'])*100:+.2f}%")
        k3.metric("Dev Max DD", f"{custom_m['max_drawdown']*100:.2f}%")
        k4.metric("Ann. Turnover", f"{custom_m['ann_turnover']:.2f}x")
        exc_str = "—" if np.isnan(custom_m["exceedance_rate"]) else f"{custom_m['exceedance_rate']*100:.2f}%"
        k5.metric("Exceedance", exc_str)

        ref_risk = _get_daily("Contextual_Risk", "dev")
        ref_ew = _get_daily("EW", "dev")
        fig_sb = go.Figure()
        fig_sb.add_trace(
            go.Scatter(
                x=custom_daily.index,
                y=custom_daily["wealth_rebased"],
                name="Custom Dev Run",
                line=dict(color="#B45309", width=2.4),
            )
        )
        fig_sb.add_trace(
            go.Scatter(
                x=ref_risk.index,
                y=ref_risk["wealth_rebased"],
                name="Frozen Contextual_Risk (Dev)",
                line=dict(color="#1E3A5F", width=1.6, dash="dash"),
            )
        )
        fig_sb.add_trace(
            go.Scatter(
                x=ref_ew.index,
                y=ref_ew["wealth_rebased"],
                name="EW (Dev)",
                line=dict(color="#18181B", width=1.2, dash="dot"),
            )
        )
        st.plotly_chart(_style_fig(fig_sb, height=340, y_title="Dev Wealth (start = 1.00)"), use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="RAOPA — Research Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }
        h1, h2, h3 { letter-spacing: -0.02em; font-weight: 600; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-size: 1.55rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    art = _get_artifacts()

    st.sidebar.title("RAOPA v1.1")
    st.sidebar.caption("Risk-Aware Online Portfolio Allocation")
    page = st.sidebar.radio(
        "Section",
        [
            "Overview",
            "Performance",
            "Risk Control",
            "Decisions & Context",
            "Hypothesis Tests",
            "Regimes & Sensitivity",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Read-only view of frozen v1 results. Test period (2019–2026) was run once and is locked."
    )

    if page == "Overview":
        render_overview(art)
    elif page == "Performance":
        render_performance(art)
    elif page == "Risk Control":
        render_risk_control(art)
    elif page == "Decisions & Context":
        render_decisions(art)
    elif page == "Hypothesis Tests":
        render_hypothesis_tests(art)
    elif page == "Regimes & Sensitivity":
        render_regimes_and_sensitivity(art)


if __name__ == "__main__":
    main()
