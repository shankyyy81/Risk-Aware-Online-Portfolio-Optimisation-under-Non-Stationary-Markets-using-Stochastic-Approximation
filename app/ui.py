"""Presentation helpers for the dashboard: palette, CSS, HTML tables and Plotly styling.

Design rules:
- Two accent colours only: navy for the main method, green for the contextual model
  without risk control. Every other strategy is grey, so the eye goes to the comparison
  that matters.
- Serif headings, sans body text, monospaced tabular numbers.
- Lines are labelled at their right-hand end instead of with a legend.
- No metric "delta" arrows: a green arrow next to a drawdown is misleading.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- palette
INK = "#1A1A1A"
MUTED = "#6B6A64"
RULE = "#E3E1DA"
PAPER = "#FBFAF7"
PANEL = "#F3F1EC"
NAVY = "#1F3A5F"
GREEN = "#3D6B4F"
RED = "#9B2C2C"
OCHRE = "#A86B12"
TEAL = "#2F6F73"
GREY = "#B8B6AF"
DARK_GREY = "#55534E"

SERIF = '"Iowan Old Style", "Charter", "Source Serif Pro", Georgia, serif'
SANS = '-apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif'
MONO = '"SF Mono", "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace'

STRATEGY_COLORS = {
    "Contextual_Risk": NAVY,
    "Contextual_NoRisk": GREEN,
    "EW": DARK_GREY,
}

ACTION_COLORS = {"EW": DARK_GREY, "MV": TEAL, "MOM": OCHRE, "CASH": "#CFCBC2"}

DISPLAY_NAMES = {
    "Contextual_Risk": "Contextual + CVaR",
    "Contextual_NoRisk": "Contextual",
    "Contextual_Risk_Gamma1": "Contextual + CVaR, γ = 1",
    "Bandit_Ridge_Risk": "Bandit ridge + CVaR",
    "LinUCB_Risk": "LinUCB + CVaR",
    "Hedge": "Hedge",
    "Intercept_Ridge": "Intercept-only ridge",
    "EW": "Equal weight",
    "MV": "Minimum variance",
    "MOM": "Momentum",
    "CASH": "T-bills",
}

PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def label(strategy: str) -> str:
    """Human-readable strategy name used in charts and tables."""
    return DISPLAY_NAMES.get(strategy, strategy)


def color(strategy: str) -> str:
    """Accent colour for the two compared models and equal weight; grey otherwise."""
    return STRATEGY_COLORS.get(strategy, GREY)


# ---------------------------------------------------------------- CSS
_CSS = """
<style>
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: @SANS; }
.stApp { background: @PAPER; color: @INK; }
.block-container { max-width: 1160px; padding-top: 2.4rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stHeaderActionElements"] { display: none !important; }

h1, h2, h3 { font-family: @SERIF !important; color: @INK; font-weight: 600 !important;
             letter-spacing: -0.012em; }
h2 { font-size: 2.0rem !important; line-height: 1.18 !important; padding: 0 0 0.2rem 0 !important; }

section[data-testid="stSidebar"] { background: @PANEL; border-right: 1px solid @RULE; }
section[data-testid="stSidebar"] .brand { font-family: @SERIF; font-size: 1.25rem;
             line-height: 1.25; color: @INK; margin: 0.2rem 0 0.3rem; }
section[data-testid="stSidebar"] .brand-sub { font-size: 0.78rem; color: @MUTED;
             line-height: 1.45; margin-bottom: 1.4rem; }
section[data-testid="stSidebar"] .side-foot { font-size: 0.74rem; color: @MUTED; line-height: 1.5; }
section[data-testid="stSidebar"] .side-foot code { font-family: @MONO; font-size: 0.7rem;
             background: transparent; color: @DARK_GREY; padding: 0; }

.kicker { font-size: 0.7rem; font-weight: 600; letter-spacing: 0.13em; text-transform: uppercase;
          color: @MUTED; margin: 0 0 0.25rem; }
.dek { font-family: @SERIF; font-size: 1.1rem; line-height: 1.6; color: #34332F;
       max-width: 44rem; margin: 0.15rem 0 1.7rem; }
.sec { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
       color: @INK; border-top: 1px solid @INK; padding-top: 0.55rem; margin: 2.3rem 0 0.35rem; }
.read { font-size: 0.86rem; color: @MUTED; line-height: 1.55; max-width: 46rem; margin: 0 0 0.5rem; }
.note { font-size: 0.8rem; color: @MUTED; line-height: 1.55; max-width: 46rem; }

.figs { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        border-top: 2px solid @INK; border-bottom: 1px solid @RULE; margin: 0.2rem 0 1.4rem; }
.fig { padding: 0.85rem 1rem 0.95rem 0; }
.fig + .fig { border-left: 1px solid @RULE; padding-left: 1rem; }
.fig .l { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
          color: @MUTED; margin-bottom: 0.45rem; line-height: 1.3; }
.fig .v { font-family: @MONO; font-size: 1.6rem; font-weight: 500; line-height: 1.1;
          font-variant-numeric: tabular-nums; color: @INK; }
.fig .n { font-size: 0.78rem; color: @MUTED; margin-top: 0.4rem; line-height: 1.4; }

table.rt { border-collapse: collapse; width: 100%; font-size: 0.85rem; margin: 0.35rem 0 1.2rem; }
table.rt th { font-size: 0.66rem; font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase;
              color: @MUTED; text-align: right; padding: 0.5rem 0.6rem; border-bottom: 1px solid @INK;
              vertical-align: bottom; }
table.rt td { padding: 0.5rem 0.6rem; border-bottom: 1px solid @RULE; text-align: right;
              font-family: @MONO; font-variant-numeric: tabular-nums; font-size: 0.82rem; }
table.rt th:first-child, table.rt td:first-child { text-align: left; font-family: @SANS; font-size: 0.85rem; }
table.rt tr.hl td { background: #EDF0F4; }
table.rt tr.hl2 td { background: #EDF2EE; }
table.rt td.neg { color: @RED; }
table.rt .id { display: block; font-family: @MONO; font-size: 0.68rem; color: @MUTED; margin-top: 0.1rem; }

.find { display: grid; grid-template-columns: 2.6rem 13rem 1fr; column-gap: 1.2rem;
        padding: 1rem 0; border-bottom: 1px solid @RULE; }
.find .h { font-family: @SERIF; font-size: 1.15rem; font-weight: 600; color: @INK; }
.find .t { font-weight: 600; font-size: 0.92rem; color: @INK; margin-bottom: 0.3rem; }
.find .verdict { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; }
.find .e { font-size: 0.9rem; line-height: 1.6; color: #34332F; }
.find .e .stat { display: block; font-family: @MONO; font-size: 0.76rem; color: @MUTED; margin-top: 0.35rem; }

ul.caveats { padding-left: 1.1rem; margin: 0.4rem 0 0; }
ul.caveats li { font-size: 0.88rem; line-height: 1.6; color: #34332F; margin-bottom: 0.35rem; max-width: 46rem; }

div[data-testid="stForm"] { border: 1px solid @RULE; border-radius: 2px; background: #FFFFFF; }
.stButton button, div[data-testid="stFormSubmitButton"] button {
    border-radius: 2px; border: 1px solid @INK; background: @INK; color: #FFFFFF; font-weight: 500; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 2px; }
</style>
"""


def inject_css() -> None:
    css = _CSS
    for token, value in {
        "@SERIF": SERIF, "@SANS": SANS, "@MONO": MONO, "@PAPER": PAPER, "@PANEL": PANEL,
        "@INK": INK, "@MUTED": MUTED, "@RULE": RULE, "@RED": RED, "@DARK_GREY": DARK_GREY,
    }.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------- text blocks
def page_title(kicker: str, title: str, dek: str | None = None) -> None:
    st.markdown(f'<div class="kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.header(title, anchor=False)
    if dek:
        st.markdown(f'<p class="dek">{html.escape(dek)}</p>', unsafe_allow_html=True)


def section(text: str) -> None:
    st.markdown(f'<div class="sec">{html.escape(text)}</div>', unsafe_allow_html=True)


def reading_note(text: str) -> None:
    """One sentence telling the reader what to look for in the next chart."""
    st.markdown(f'<p class="read">{html.escape(text)}</p>', unsafe_allow_html=True)


def small_note(text: str) -> None:
    st.markdown(f'<p class="note">{html.escape(text)}</p>', unsafe_allow_html=True)


def key_figures(items: Sequence[tuple[str, str, str]]) -> None:
    """Row of key figures: (label, value, note)."""
    cells = "".join(
        f'<div class="fig"><div class="l">{html.escape(l)}</div>'
        f'<div class="v">{html.escape(v)}</div><div class="n">{html.escape(n)}</div></div>'
        for l, v, n in items
    )
    st.markdown(f'<div class="figs">{cells}</div>', unsafe_allow_html=True)


def findings(rows: Sequence[dict[str, str]]) -> None:
    """Hypothesis findings: keys h, title, verdict, verdict_color, text, stat."""
    blocks = []
    for r in rows:
        blocks.append(
            '<div class="find">'
            f'<div class="h">{html.escape(r["h"])}</div>'
            f'<div><div class="t">{html.escape(r["title"])}</div>'
            f'<div class="verdict" style="color:{r["verdict_color"]}">{html.escape(r["verdict"])}</div></div>'
            f'<div class="e">{html.escape(r["text"])}<span class="stat">{html.escape(r["stat"])}</span></div>'
            "</div>"
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def caveats(items: Sequence[str]) -> None:
    lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
    st.markdown(f'<ul class="caveats">{lis}</ul>', unsafe_allow_html=True)


# ---------------------------------------------------------------- tables
def table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    row_ids: Sequence[str | None] | None = None,
    row_classes: Sequence[str] | None = None,
    negative_cells: Sequence[Sequence[bool]] | None = None,
) -> None:
    """Render a compact research table. First column is text, the rest are numbers.

    row_ids: optional identifier shown in small mono text under the first cell
    (e.g. the strategy name used in code and in the report).
    """
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = []
    for i, row in enumerate(rows):
        cls = f' class="{row_classes[i]}"' if row_classes and row_classes[i] else ""
        first = html.escape(row[0])
        if row_ids and row_ids[i]:
            first += f'<span class="id">{html.escape(row_ids[i])}</span>'
        cells = [f"<td>{first}</td>"]
        for j, cell in enumerate(row[1:]):
            neg = negative_cells is not None and negative_cells[i][j]
            td_open = '<td class="neg">' if neg else "<td>"
            cells.append(f"{td_open}{html.escape(cell)}</td>")
        body.append(f"<tr{cls}>{''.join(cells)}</tr>")
    st.markdown(
        f'<table class="rt"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Plotly
def style(
    fig: go.Figure,
    height: int = 360,
    y_title: str | None = None,
    y_format: str | None = None,
    legend: bool = False,
    right_margin: int = 24,
) -> go.Figure:
    fig.update_layout(
        template="simple_white",
        height=height,
        margin=dict(l=8, r=right_margin, t=14, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=12, color=INK),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=11)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=RULE, font=dict(family=MONO, size=11, color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=INK, tickcolor=INK, ticks="outside", ticklen=4,
                     tickfont=dict(size=11, color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=RULE, gridwidth=1, showline=False, ticks="",
                     zeroline=False, tickfont=dict(size=11, color=MUTED), tickformat=y_format,
                     title_text=y_title, title_font=dict(size=11, color=MUTED))
    return fig


def show(fig: go.Figure) -> None:
    """Render with our own styling (theme=None stops Streamlit overriding it)."""
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG)


def add_end_labels(
    fig: go.Figure,
    labels: Sequence[tuple[str, float, str]],
    x_end,
    y_span: float,
    log_axis: bool = False,
    min_gap_frac: float = 0.045,
) -> None:
    """Label each line at its right-hand end, nudging labels apart so they do not overlap.

    labels: (text, last y value, colour). y_span: full vertical range of the plotted data,
    used to convert the minimum gap from a fraction of the chart into data units.
    """
    if not labels:
        return
    to_axis = (lambda v: float(np.log10(v))) if log_axis else float
    gap = min_gap_frac * y_span
    placed: list[float] = []
    for text, y_end, col in sorted(labels, key=lambda t: to_axis(t[1])):
        y = to_axis(y_end)
        if placed and y < placed[-1] + gap:
            y = placed[-1] + gap
        placed.append(y)
        fig.add_annotation(x=x_end, y=y, text=text, xanchor="left", xshift=6, showarrow=False,
                           font=dict(size=11, color=col), align="left")


def shade_years(fig: go.Figure, x_min, x_max, years: Sequence[int] = (2020, 2022), row=None, col=None) -> None:
    """Shade the calendar years used as stress regimes in the study."""
    kwargs = {} if row is None else {"row": row, "col": col}
    for yr in years:
        start, end = np.datetime64(f"{yr}-01-01"), np.datetime64(f"{yr}-12-31")
        if end < np.datetime64(x_min) or start > np.datetime64(x_max):
            continue
        fig.add_vrect(x0=str(start), x1=str(end), fillcolor="#ECE9E2", opacity=0.6, line_width=0,
                      layer="below", annotation_text=str(yr), annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED), **kwargs)
