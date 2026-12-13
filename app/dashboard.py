"""Read-only research dashboard for the frozen v1 study (v1.1).

Run locally:
    .venv/bin/streamlit run app/dashboard.py

Everything on the test window (2019-2026) is read from frozen files in results/.
Only the "Development sandbox" page runs new backtests, and it is locked in code to
dates on or before 2018-12-31.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402

from raopa.actions import ACTION_NAMES, ActionEngine  # noqa: E402
from raopa.config import DEV_END, DEV_START, WARMUP_END, WARMUP_START  # noqa: E402
from raopa.dashboard_data import (  # noqa: E402
    STRATEGY_ORDER,
    compute_action_shares,
    load_context_features,
    load_daily_strategy,
    load_frozen_artifacts,
    run_dev_only_experiment,
)
from raopa.data import load_snapshot  # noqa: E402
from raopa.features import ContextEngine  # noqa: E402

WINDOWS = {
    "Test 2019–2026": "test",
    "Development 2008–2018": "dev",
    "Full 2008–2026": "all",
}

COMPARISON_LABELS = {
    "H1_vs_Hedge": "H1 · Contextual vs Hedge",
    "H1_vs_Intercept": "H1 · Contextual vs intercept-only",
    "H2_Risk_vs_NoRisk": "H2 · With vs without CVaR control",
    "H3_Discount_vs_Gamma1": "H3 · γ = 0.999 vs γ = 1",
    "H4_FullInfo_vs_Bandit": "H4 · Full information vs bandit",
    "H4_FullInfo_vs_LinUCB": "H4 · Full information vs LinUCB",
    "Main_vs_EW": "Main method vs equal weight",
    "Main_vs_MV": "Main method vs minimum variance",
    "Main_vs_MOM": "Main method vs momentum",
}


# ---------------------------------------------------------------- formatting
def pct(value: float, digits: int = 2, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "—"
    v = float(value) * 100.0
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def pp(value: float) -> str:
    """Difference of two percentages, in percentage points."""
    return f"{float(value) * 100.0:+.2f} pp"


# ---------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def get_artifacts() -> dict:
    return load_frozen_artifacts()


@st.cache_data(show_spinner=False)
def get_daily(strategy: str, split: str) -> pd.DataFrame:
    return load_daily_strategy(strategy, split=split)


@st.cache_data(show_spinner=False)
def get_context(split: str) -> pd.DataFrame:
    return load_context_features(split=split)


@st.cache_resource(show_spinner="Preparing development-period inputs…")
def get_dev_engines():
    prices, returns, _ = load_snapshot(verify_hash=True)
    action_engine = ActionEngine(returns, cache=True)
    context_engine = ContextEngine(returns, prices=prices, warmup_start=WARMUP_START, warmup_end=WARMUP_END)
    dev_pos = np.flatnonzero((returns.index >= pd.Timestamp(DEV_START)) & (returns.index <= pd.Timestamp(DEV_END)))
    for pos in dev_pos:
        action_engine.get_action_weights(int(pos))
        context_engine.get_context(int(pos))
    return returns, action_engine, context_engine


# ---------------------------------------------------------------- shared pieces
def window_picker(key: str, default: str = "Test 2019–2026") -> str:
    choice = st.radio("Window", list(WINDOWS), index=list(WINDOWS).index(default),
                      horizontal=True, key=key, label_visibility="collapsed")
    return WINDOWS[choice]


def metrics_table(df: pd.DataFrame) -> None:
    df = df.set_index("strategy").reindex(list(STRATEGY_ORDER))
    rows, ids, classes, negs = [], [], [], []
    for name, r in df.iterrows():
        rows.append([
            ui.label(name),
            pct(r["ann_return"], signed=True),
            pct(r["ann_vol"]),
            f"{r['sharpe']:.3f}",
            pct(r["max_drawdown"]),
            pct(r["cvar_95"]),
            f"{r['ann_turnover']:.2f}×",
            pct(r["exceedance_rate"]),
        ])
        ids.append(name)
        classes.append("hl" if name == "Contextual_Risk" else "hl2" if name == "Contextual_NoRisk" else "")
        negs.append([r["ann_return"] < 0, False, r["sharpe"] < 0, False, False, False, False])
    ui.table(
        ["Strategy", "Return p.a.", "Volatility", "Sharpe", "Max drawdown", "95% CVaR (daily)",
         "Turnover p.a.", "Days loss > η"],
        rows, row_ids=ids, row_classes=classes, negative_cells=negs,
    )


def wealth_chart(series: dict[str, pd.Series], log_axis: bool, height: int = 400,
                 shade: bool = True) -> go.Figure:
    fig = go.Figure()
    # Grey lines first so the coloured ones sit on top.
    ordered = sorted(series, key=lambda n: ui.color(n) != ui.GREY)
    labels, all_vals = [], []
    for name in ordered:
        s = series[name]
        accent = ui.color(name) != ui.GREY
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=ui.label(name), mode="lines",
            line=dict(color=ui.color(name), width=2.2 if accent else 1.3),
            hovertemplate="%{y:.3f}",
        ))
        labels.append((ui.label(name), float(s.iloc[-1]), ui.color(name) if accent else ui.MUTED))
        all_vals.append(s.values)
    vals = np.concatenate(all_vals)
    span = (np.log10(vals.max()) - np.log10(vals.min())) if log_axis else (vals.max() - vals.min())
    x_min = min(s.index.min() for s in series.values())
    x_max = max(s.index.max() for s in series.values())
    ui.add_end_labels(fig, labels, x_max, max(span, 1e-6), log_axis=log_axis)
    if shade:
        ui.shade_years(fig, x_min, x_max)
    ui.style(fig, height=height, right_margin=170)
    fig.add_hline(y=1.0, line_color=ui.INK, line_width=0.8)
    if log_axis:
        fig.update_yaxes(type="log")
    return fig


# ---------------------------------------------------------------- pages
def page_summary(art: dict) -> None:
    cfg, meta = art["frozen_config"], art["snapshot_meta"]
    test = art["test_metrics"].set_index("strategy")
    boot = art["bootstrap"].query("split == 'test'").set_index("comparison")

    ui.page_title(
        "Research summary",
        "Does market context plus online CVaR control buy a better trade-off?",
        "Each day the model picks one of four long-only portfolios — equal weight, minimum "
        "variance, momentum or T-bills — across ten ETFs. Settings were tuned on 2008–2018. "
        "The 2019–2026 test window was then run once with those settings frozen.",
    )

    main, nr, ew = test.loc["Contextual_Risk"], test.loc["Contextual_NoRisk"], test.loc["EW"]
    ui.key_figures([
        ("Test Sharpe, contextual + CVaR", f"{main['sharpe']:.3f}", f"{nr['sharpe']:.3f} without CVaR control"),
        ("Test 95% CVaR, contextual + CVaR", pct(main["cvar_95"]), f"{pct(nr['cvar_95'])} without · budget {pct(cfg['budget'], 1)}"),
        ("Test Sharpe, equal weight", f"{ew['sharpe']:.3f}", "the simplest benchmark"),
        ("Configurations tried", f"{cfg['n_configs_tried']}", "all on development data"),
    ])

    def stat(comp: str) -> str:
        b = boot.loc[comp]
        return (f"ΔSharpe {b['sharpe_diff']:+.3f} [{b['sharpe_ci_lo']:+.3f}, {b['sharpe_ci_hi']:+.3f}]  ·  "
                f"ΔCVaR {pp(b['cvar_diff'])} [{pp(b['cvar_ci_lo'])}, {pp(b['cvar_ci_hi'])}]")

    ui.section("Findings on the test window")
    ui.findings([
        dict(h="H1", title="Market context helps", verdict="Inconclusive", verdict_color=ui.OCHRE,
             text=("The contextual model had the best test Sharpe and lower tail loss than Hedge, "
                   "with far less turnover. The Sharpe interval still spans zero."),
             stat="Contextual vs Hedge · " + stat("H1_vs_Hedge")),
        dict(h="H2", title="CVaR control cuts tail loss", verdict="Tail risk: yes · Sharpe: no",
             verdict_color=ui.OCHRE,
             text=("Daily CVaR roughly halved and the VaR tracker was exceeded on about 5% of days. "
                   "But the controller sat mostly in minimum variance and T-bills, and lost money "
                   "in 2022 when bonds and stocks fell together."),
             stat="With vs without control · " + stat("H2_Risk_vs_NoRisk")),
        dict(h="H3", title="Discounting old data helps", verdict="Not supported", verdict_color=ui.RED,
             text=("Development tuning chose γ = 0.999, which forgets very slowly. On the test "
                   "window it was indistinguishable from γ = 1."),
             stat="γ = 0.999 vs γ = 1 · " + stat("H3_Discount_vs_Gamma1")),
        dict(h="H4", title="Full information beats bandit feedback", verdict="Inconclusive",
             verdict_color=ui.OCHRE,
             text=("The greedy bandit never left T-bills because switching cost outweighed its zero "
                   "starting estimates. LinUCB explored, but traded about twice as much and scored a "
                   "lower Sharpe. Neither gap is statistically clear."),
             stat="Full info vs LinUCB · " + stat("H4_FullInfo_vs_LinUCB")),
    ])
    ui.small_note("Brackets are 95% paired block-bootstrap intervals (2,000 resamples, 21-day blocks). "
                  "pp = percentage points.")

    ui.section("Read with care")
    ui.caveats([
        "The ten ETFs were chosen knowing they still exist in 2026. That is survivorship and selection bias.",
        "The CVaR penalty is a heuristic. Nothing guarantees the budget is met or that η, C and λ converge.",
        "A 252-day window holds only about 12.6 days in the 5% tail, so each CVaR estimate is noisy.",
        "No Sharpe difference on the test window has a 95% interval that excludes zero.",
    ])

    ui.section("Provenance")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.table(["Data snapshot", ""], [
            ["Retrieved (UTC)", meta["retrieved_at_utc"][:19].replace("T", " ")],
            ["Price range", f"{meta['actual_price_start']} → {meta['actual_price_end']}"],
            ["Trading days", f"{meta['n_price_days']:,}"],
            ["T-bill series", f"FRED {meta['fred_series']}"],
            ["prices.csv SHA-256", meta["sha256"]["prices.csv"][:16] + "…"],
            ["tbill.csv SHA-256", meta["sha256"]["tbill.csv"][:16] + "…"],
        ])
    with c2:
        ui.table(["Frozen setting", "Value"], [
            ["Discount γ", f"{cfg['gamma']}"],
            ["Ridge penalty μ", f"{cfg['mu']:g}"],
            ["Turnover penalty κ", f"{cfg['kappa']:g}"],
            ["CVaR budget B", pct(cfg["budget"], 1)],
            ["Step sizes β_C, β_η, ρ", f"{cfg['beta_c']:g}, {cfg['beta_eta']:g}, {cfg['rho']:g}"],
            ["λ_max", f"{cfg['lambda_max']:g}"],
            ["Hedge η · LinUCB α", f"{cfg['hedge_eta']:g} · {cfg['ucb_alpha']:g}"],
            ["Initial η₀, C₀ (warm-up EW)", f"{pct(cfg['eta_init_warmup_ew'], 3)}, {pct(cfg['c_init_warmup_ew'], 3)}"],
        ])


def page_performance(art: dict) -> None:
    ui.page_title("Performance", "Net wealth and drawdowns after 5 bp trading costs")
    c1, c2, c3 = st.columns([1.3, 2.4, 0.7])
    with c1:
        split = window_picker("perf_window")
    with c2:
        selected = st.multiselect(
            "Strategies", list(STRATEGY_ORDER),
            default=["Contextual_Risk", "Contextual_NoRisk", "EW", "MV", "Hedge"],
            format_func=ui.label, label_visibility="collapsed",
        )
    with c3:
        log_axis = st.toggle("Log scale", value=False)

    if not selected:
        ui.reading_note("Pick at least one strategy.")
        return

    data = {n: get_daily(n, split) for n in selected}
    ui.reading_note("Wealth starts at 1.00 at the beginning of the chosen window. "
                    "Shaded bands are the two stress years examined in the study.")
    ui.show(wealth_chart({n: d["wealth_rebased"] for n, d in data.items()}, log_axis))

    ui.section("Drawdown from previous peak")
    fig_dd = go.Figure()
    for name in sorted(data, key=lambda n: ui.color(n) != ui.GREY):
        d = data[name]
        accent = ui.color(name) != ui.GREY
        fig_dd.add_trace(go.Scatter(x=d.index, y=d["drawdown"], name=ui.label(name), mode="lines",
                                    line=dict(color=ui.color(name), width=1.8 if accent else 1.1),
                                    hovertemplate="%{y:.1%}"))
    ui.style(fig_dd, height=230, y_format=".0%", right_margin=170)
    ui.show(fig_dd)

    ui.section("Summary statistics")
    if split == "dev":
        metrics_table(art["dev_metrics"])
    else:
        metrics_table(art["test_metrics"])
        if split == "all":
            ui.small_note("Statistics shown are for the test window. Choose the development window to see 2008–2018.")
    ui.small_note("Sharpe is annualised over T-bills. CVaR is the mean of the worst 5% of daily net losses. "
                  "'Days loss > η' applies only to strategies that run the online risk tracker.")


def page_risk(art: dict) -> None:
    cfg = art["frozen_config"]
    ui.page_title("Risk control", "Does the online tracker follow realised tail risk?")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        split = window_picker("risk_window")
    with c2:
        name = st.selectbox("Strategy", ["Contextual_Risk", "Contextual_Risk_Gamma1", "LinUCB_Risk", "Bandit_Ridge_Risk"],
                            format_func=ui.label, label_visibility="collapsed")
    df = get_daily(name, split)
    valid = df[["sa_cvar", "rolling_cvar_252", "sa_lambda"]].dropna()

    exc = float(df["sa_exceeded"].dropna().mean())
    corr = float(valid["sa_cvar"].corr(valid["rolling_cvar_252"])) if len(valid) > 2 else float("nan")
    mae = float((valid["sa_cvar"] - valid["rolling_cvar_252"]).abs().mean()) if len(valid) else float("nan")
    ui.key_figures([
        ("Days with loss above η", pct(exc), "about 5.00% if η tracks the 95% VaR"),
        ("Correlation, C vs 252-day CVaR", f"{corr:.2f}" if np.isfinite(corr) else "—", "on days where both exist"),
        ("Mean gap, C vs 252-day CVaR", pct(mae), "mean absolute difference"),
        ("Days with λ > 0", pct(float((df["sa_lambda"].dropna() > 0).mean()), 1), "risk penalty switched on"),
    ])

    ui.reading_note("C is the stochastic-approximation CVaR estimate built from the strategy's own losses. "
                    "The dashed line is the plain 252-day empirical CVaR, used only as a check. "
                    "Red ticks along the bottom mark days when the loss exceeded η.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["rolling_cvar_252"], name="252-day empirical CVaR",
                             line=dict(color=ui.TEAL, width=1.3, dash="dash"), hovertemplate="%{y:.2%}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["sa_eta"], name="η (VaR tracker)",
                             line=dict(color=ui.GREY, width=1.2), hovertemplate="%{y:.2%}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["sa_cvar"], name="C (CVaR tracker)",
                             line=dict(color=ui.NAVY, width=2.0), hovertemplate="%{y:.2%}"))
    hits = df.loc[df["sa_exceeded"] == 1.0]
    fig.add_trace(go.Scatter(x=hits.index, y=np.zeros(len(hits)), name="Loss > η", mode="markers",
                             marker=dict(symbol="line-ns-open", size=9, color=ui.RED, line=dict(width=1)),
                             hoverinfo="skip"))
    fig.add_hline(y=cfg["budget"], line_color=ui.RED, line_dash="dot", line_width=1,
                  annotation_text=f"budget B = {pct(cfg['budget'], 1)}", annotation_position="top right",
                  annotation_font=dict(size=10, color=ui.RED))
    ui.style(fig, height=380, y_format=".1%", legend=True)
    fig.update_yaxes(rangemode="tozero")
    ui.show(fig)

    ui.section("Risk multiplier λ")
    ui.reading_note(f"λ rises while C is above the budget and falls when it is below, clipped to [0, {cfg['lambda_max']:g}].")
    fig_l = go.Figure(go.Scatter(x=df.index, y=df["sa_lambda"], mode="lines", line=dict(color=ui.NAVY, width=1.4),
                                 fill="tozeroy", fillcolor="rgba(31,58,95,0.10)", hovertemplate="%{y:.2f}"))
    ui.style(fig_l, height=200)
    fig_l.update_yaxes(range=[0, cfg["lambda_max"] * 1.05])
    ui.show(fig_l)


def page_decisions(art: dict) -> None:
    ui.page_title("Decisions", "What the model held, and the market context it saw")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        split = window_picker("dec_window")
    with c2:
        name = st.selectbox("Strategy", ["Contextual_Risk", "Contextual_NoRisk", "Contextual_Risk_Gamma1",
                                         "LinUCB_Risk", "Bandit_Ridge_Risk", "Intercept_Ridge"],
                            format_func=ui.label, label_visibility="collapsed")
    df, ctx = get_daily(name, split), get_context(split)
    shares = compute_action_shares(df)
    ui.key_figures([(f"Days in {ui.label(a).lower()}", pct(shares[a], 1), a) for a in ACTION_NAMES])

    ui.reading_note("Share of the last 63 trading days spent in each portfolio.")
    onehot = pd.DataFrame({a: (df["decided_action"] == i).astype(float) for i, a in enumerate(ACTION_NAMES)},
                          index=df.index)
    rolling = onehot.rolling(63, min_periods=1).mean()
    fig = go.Figure()
    for a in ACTION_NAMES:
        fig.add_trace(go.Scatter(x=rolling.index, y=rolling[a], name=ui.label(a), mode="lines", stackgroup="one",
                                 line=dict(width=0), fillcolor=ui.ACTION_COLORS[a], hovertemplate="%{y:.0%}"))
    ui.style(fig, height=280, y_format=".0%", legend=True)
    fig.update_yaxes(range=[0, 1])
    ui.show(fig)

    ui.section("Context features (z-scores against the 2005–2007 warm-up)")
    titles = {"spy_ret_21d": "SPY 21-day return", "spy_vol_21d": "SPY 21-day volatility",
              "avg_corr_63d": "Average 63-day correlation across the ten ETFs",
              "spy_dd_252d": "SPY drawdown from its 252-day high"}
    figc = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=list(titles.values()))
    for i, col in enumerate(titles, start=1):
        figc.add_trace(go.Scatter(x=ctx.index, y=ctx[col], mode="lines", line=dict(color=ui.INK, width=1),
                                  name=titles[col], hovertemplate="%{y:.2f}"), row=i, col=1)
        figc.add_hline(y=0, line_color=ui.GREY, line_width=0.8, row=i, col=1)
    ui.style(figc, height=520)
    for ann in figc.layout.annotations:
        ann.update(x=0, xanchor="left", font=dict(size=11, color=ui.MUTED))
    ui.show(figc)


def page_tests(art: dict) -> None:
    ui.page_title("Hypothesis tests", "Paired differences with bootstrap intervals",
                  "Each row compares strategy A with strategy B on the same days. A filled dot means "
                  "the 95% interval excludes zero; a hollow dot means it does not.")
    split = WINDOWS[st.radio("Window", ["Test 2019–2026", "Development 2008–2018"], horizontal=True,
                             label_visibility="collapsed", key="tests_window")]
    boot = art["bootstrap"].query("split == @split").copy()
    boot["label"] = boot["comparison"].map(COMPARISON_LABELS)

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Δ Sharpe (A − B)", "Δ daily 95% CVaR, pp (A − B)"))
    for col, (mid, lo, hi, scale, c) in enumerate([
        ("sharpe_diff", "sharpe_ci_lo", "sharpe_ci_hi", 1.0, ui.NAVY),
        ("cvar_diff", "cvar_ci_lo", "cvar_ci_hi", 100.0, ui.TEAL),
    ], start=1):
        sig = (boot[lo] > 0) | (boot[hi] < 0)
        fig.add_trace(go.Scatter(
            x=boot[mid] * scale, y=boot["label"], mode="markers",
            marker=dict(size=9, color=c, symbol=np.where(sig, "circle", "circle-open"), line=dict(width=1.5, color=c)),
            error_x=dict(type="data", symmetric=False, array=(boot[hi] - boot[mid]) * scale,
                         arrayminus=(boot[mid] - boot[lo]) * scale, color=c, thickness=1.3, width=0),
            hovertemplate="%{x:+.3f}<extra></extra>",
        ), row=1, col=col)
        fig.add_vline(x=0, line_color=ui.INK, line_width=0.8, row=1, col=col)
    ui.style(fig, height=60 + 38 * len(boot))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=ui.RULE)
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=11, color=ui.MUTED))
    fig.update_layout(hovermode="closest")
    ui.show(fig)
    ui.small_note("Lower CVaR is better, so a negative ΔCVaR favours A.")

    rows, negs = [], []
    for _, b in boot.iterrows():
        rows.append([b["label"], f"{b['sharpe_diff']:+.3f}", f"[{b['sharpe_ci_lo']:+.3f}, {b['sharpe_ci_hi']:+.3f}]",
                     f"{b['sharpe_p']:.3f}", pp(b["cvar_diff"]), f"[{pp(b['cvar_ci_lo'])}, {pp(b['cvar_ci_hi'])}]",
                     f"{b['cvar_p']:.3f}"])
        negs.append([b["sharpe_diff"] < 0, False, False, False, False, False])
    ui.table(["Comparison", "Δ Sharpe", "95% interval", "p", "Δ CVaR", "95% interval", "p"],
             rows, row_ids=[f"{a} vs {b}" for a, b in zip(boot["A"], boot["B"])], negative_cells=negs)


def page_regimes(art: dict) -> None:
    ui.page_title("Regimes", "Two stress years inside the test window",
                  "2020 brought the COVID crash and rebound. In 2022, rate rises pushed bonds and "
                  "stocks down together, which removed the usual hedge that minimum variance relies on.")
    focus = ["Contextual_Risk", "Contextual_NoRisk", "Hedge", "LinUCB_Risk", "EW", "MV", "MOM"]
    reg = art["test_regimes"].set_index(["regime", "strategy"])
    keys = [("Test_2020_COVID", "2020"), ("Test_2022_RateHike", "2022"), ("Test_Calm_OtherYears", "Other years")]

    rows, negs, classes = [], [], []
    for name in focus:
        row, neg = [ui.label(name)], []
        for k, _ in keys:
            r = reg.loc[(k, name)]
            row += [pct(r["ann_return"], 1, signed=True), pct(r["max_drawdown"], 1), pct(r["cvar_95"])]
            neg += [r["ann_return"] < 0, False, False]
        rows.append(row)
        negs.append(neg)
        classes.append("hl" if name == "Contextual_Risk" else "hl2" if name == "Contextual_NoRisk" else "")
    header = ["Strategy"] + [f"{lbl} {m}" for _, lbl in keys for m in ("return", "max DD", "CVaR")]
    ui.table(header, rows, row_ids=focus, row_classes=classes, negative_cells=negs)
    ui.small_note("Returns are annualised. 'Other years' covers 2019, 2021 and 2023–2026 (to 30 November).")

    ui.section("2022 close up")
    ui.reading_note("Wealth rebased to 1.00 on the first trading day of 2022.")
    series = {}
    for name in ["Contextual_Risk", "Contextual_NoRisk", "EW", "MV"]:
        d = get_daily(name, "test").loc["2022-01-01":"2022-12-31"]
        series[name] = (1.0 + d["net_return"]).cumprod()
    ui.show(wealth_chart(series, log_axis=False, height=320, shade=False))


def page_sensitivity(art: dict) -> None:
    ui.page_title("Sensitivity", "How fragile are the development results?",
                  "All checks on this page use 2008–2018 only. They were not used to pick the frozen "
                  "settings beyond what is recorded in the configuration count.")
    ui.section("Trading cost")
    ui.reading_note("Development Sharpe at four cost levels. Jumps in the CVaR-controlled model come from "
                    "the hard switching rule: a small change in cost can flip a single entry or exit decision.")
    sc = art["sens_costs"]
    names = ["Contextual_Risk", "Contextual_NoRisk", "EW", "MV", "Hedge", "LinUCB_Risk"]
    fig = go.Figure()
    labels, vals = [], []
    for name in sorted(names, key=lambda n: ui.color(n) != ui.GREY):
        s = sc.loc[sc["strategy"] == name].sort_values("cost_bps")
        accent = ui.color(name) != ui.GREY
        fig.add_trace(go.Scatter(x=s["cost_bps"], y=s["sharpe"], mode="lines+markers", name=ui.label(name),
                                 line=dict(color=ui.color(name), width=2.0 if accent else 1.2),
                                 marker=dict(size=6), hovertemplate="%{y:.3f}"))
        labels.append((ui.label(name), float(s["sharpe"].iloc[-1]), ui.color(name) if accent else ui.MUTED))
        vals.extend(s["sharpe"].tolist())
    ui.add_end_labels(fig, labels, 20, max(vals) - min(vals))
    ui.style(fig, height=340, y_title="Development Sharpe", right_margin=170)
    fig.update_xaxes(tickvals=[0, 5, 10, 20], ticksuffix=" bp")
    fig.add_hline(y=0, line_color=ui.INK, line_width=0.8)
    ui.show(fig)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("CVaR budget B")
        sb = art["sens_budget"]
        ui.table(["Budget", "Realised CVaR", "Sharpe", "Turnover p.a."],
                 [[pct(r["budget"], 1), pct(r["cvar_95"]), f"{r['sharpe']:.3f}", f"{r['ann_turnover']:.2f}×"]
                  for _, r in sb.iterrows()],
                 row_classes=["hl" if np.isclose(r["budget"], 0.012) else "" for _, r in sb.iterrows()])
        ui.small_note("Realised CVaR stays below every budget tried, so the budget is rarely the binding constraint.")
    with c2:
        ui.section("Discount factor γ")
        sg = art["sens_gamma"]
        ui.table(["γ", "Sharpe", "CVaR", "Turnover p.a."],
                 [[f"{r['gamma']:g}", f"{r['sharpe']:.3f}", pct(r["cvar_95"]), f"{r['ann_turnover']:.2f}×"]
                  for _, r in sg.iterrows()],
                 row_classes=["hl" if np.isclose(r["gamma"], 0.999) else "" for _, r in sg.iterrows()])
        ui.small_note("Faster forgetting (smaller γ) mostly adds turnover. γ = 0.999 and γ = 1 give identical results here.")


def page_sandbox(art: dict) -> None:
    cfg = art["frozen_config"]
    ui.page_title("Development sandbox", "Try other settings on 2008–2018",
                  "This page runs new backtests, so it is locked to the development period. The code "
                  "refuses any end date after 2018-12-31; the test window cannot be reached from here.")
    with st.form("dev_sandbox"):
        c1, c2, c3, c4 = st.columns(4)
        gamma = c1.slider("Discount γ", 0.950, 1.000, float(cfg["gamma"]), step=0.001, format="%.3f")
        mu = c2.select_slider("Ridge penalty μ", options=[1.0, 5.0, 10.0, 50.0, 100.0, 250.0], value=float(cfg["mu"]))
        kappa = c3.slider("Turnover penalty κ", 0.0, 4.0, float(cfg["kappa"]), step=0.25)
        cost_bps = c4.slider("Cost per unit traded (bp)", 0.0, 25.0, 5.0, step=1.0)
        d1, d2, d3, d4, d5 = st.columns(5)
        use_risk = d1.checkbox("CVaR control", value=True)
        budget_pct = d2.slider("Budget B (%)", 0.5, 2.5, float(cfg["budget"] * 100.0), step=0.1)
        beta_c = d3.slider("β_C", 0.005, 0.100, float(cfg["beta_c"]), step=0.005, format="%.3f")
        beta_eta = d4.slider("β_η", 0.001, 0.010, float(cfg["beta_eta"]), step=0.001, format="%.3f")
        rho = d5.slider("ρ", 0.0, 100.0, float(cfg["rho"]), step=5.0)
        submitted = st.form_submit_button("Run on 2008–2018")

    if not submitted:
        ui.small_note("With the defaults unchanged, the run reproduces the frozen development result exactly "
                      "(this is checked by a unit test).")
        return

    returns, action_engine, context_engine = get_dev_engines()
    daily, m = run_dev_only_experiment(
        gamma=gamma, mu=mu, kappa=kappa, budget=budget_pct / 100.0, beta_c=beta_c, beta_eta=beta_eta,
        rho=rho, lambda_max=float(cfg["lambda_max"]), cost_bps=cost_bps, use_risk_control=use_risk,
        end_date=DEV_END, action_engine=action_engine, context_engine=context_engine, returns=returns,
    )
    ref = art["dev_metrics"].set_index("strategy").loc["Contextual_Risk"]
    ui.key_figures([
        ("Sharpe", f"{m['sharpe']:.3f}", f"frozen: {ref['sharpe']:.3f}"),
        ("95% CVaR (daily)", pct(m["cvar_95"]), f"frozen: {pct(ref['cvar_95'])}"),
        ("Max drawdown", pct(m["max_drawdown"]), f"frozen: {pct(ref['max_drawdown'])}"),
        ("Turnover p.a.", f"{m['ann_turnover']:.2f}×", f"frozen: {ref['ann_turnover']:.2f}×"),
    ])
    series = {
        "Contextual_Risk": get_daily("Contextual_Risk", "dev")["wealth_rebased"],
        "EW": get_daily("EW", "dev")["wealth_rebased"],
    }
    fig = wealth_chart(series, log_axis=False, height=340, shade=False)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["wealth_rebased"], mode="lines", name="This run",
                             line=dict(color=ui.OCHRE, width=2.2), hovertemplate="%{y:.3f}"))
    fig.add_annotation(x=daily.index[-1], y=float(daily["wealth_rebased"].iloc[-1]), text="This run",
                       xanchor="left", xshift=6, yshift=-14, showarrow=False, font=dict(size=11, color=ui.OCHRE))
    ui.show(fig)
    ui.small_note("Remember that every extra setting you try here is another look at the development data. "
                  "Settings chosen this way would need a fresh, untouched test period to be judged fairly.")


PAGES = {
    "Summary": page_summary,
    "Performance": page_performance,
    "Risk control": page_risk,
    "Decisions": page_decisions,
    "Hypothesis tests": page_tests,
    "Regimes": page_regimes,
    "Sensitivity": page_sensitivity,
    "Development sandbox": page_sandbox,
}


def main() -> None:
    st.set_page_config(page_title="Risk-aware online allocation", layout="wide", initial_sidebar_state="expanded")
    ui.inject_css()
    art = get_artifacts()

    with st.sidebar:
        st.markdown('<div class="brand">Risk-aware online portfolio allocation</div>'
                    '<div class="brand-sub">Contextual online learning with stochastic-approximation '
                    'CVaR control · v1.1</div>', unsafe_allow_html=True)
        page = st.radio("Section", list(PAGES), label_visibility="collapsed")
        retrieved = art["snapshot_meta"]["retrieved_at_utc"][:10]
        st.markdown(f'<div class="side-foot" style="margin-top:2rem">Frozen results. The test window '
                    f'was run once and is read from disk.<br><br>Data snapshot <code>{retrieved}</code><br>'
                    f'Cost <code>5 bp</code> per unit of ETF traded</div>', unsafe_allow_html=True)

    PAGES[page](art)


main()
