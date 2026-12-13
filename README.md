# Risk-Aware Online Portfolio Allocation under Non-Stationary Markets

A reproducible Python research package investigating contextual online learning (full-information and bandit discounted ridge regression / Discounted LinUCB) with constant-step-size stochastic-approximation (SA) CVaR risk control across 10 liquid ETFs and 3-month US Treasury bills (`2004-11-18` to `2026-11-30`).

## Repository Structure

- `src/raopa/` — Core package:
  - `config.py` — Universe, FRED series (`DGS3MO`), and warm-up/dev/test splits.
  - `data.py` — Yahoo Finance & FRED downloaders, T-bill conversion, and SHA-256-verified snapshot loader.
  - `backtester.py` — Leak-free daily backtester with 1-day execution delay, 2-day feedback delay, portfolio drift, and ETF-only transaction costs.
  - `actions.py` — Four long-only actions: Equal Weight (`EW`), 10-ETF Ledoit–Wolf Minimum Variance (`MV`), 12-1 Momentum (`MOM`), and `CASH`.
  - `benchmarks.py` — Single-action benchmarks and non-contextual `Hedge`.
  - `features.py` — 4 market-context features standardized strictly on warm-up data (`2005–2007`).
  - `learner.py` — Full-information `DiscountedRidgeLearner`, `BanditDiscountedRidgeLearner` / Discounted LinUCB, and `ContextualAllocatorStrategy`.
  - `risk.py` — Exact finite-sample Rockafellar–Uryasev empirical CVaR and `OnlineCVaRController`.
  - `evaluation.py` — Performance metrics and paired circular block bootstrap CIs.
  - `dashboard_data.py` — Read-only artifact loaders and dev-only re-run guard (`<= 2018-12-31`).
- `app/dashboard.py` — Read-only Streamlit research dashboard (v1.1) with a dev-only interactive sensitivity sandbox.
- `data/snapshot/` — Frozen Yahoo Finance + FRED dataset with SHA-256 checksums (`metadata.json`).
- `results/` — Frozen summary metrics, bootstrap CIs, regime tables, and daily Parquet logs (`results/daily/`).
- `scripts/fetch_data.py` — Fetches and freezes the data snapshot.
- `scripts/run_experiments.py` — Runs dev tuning (`2008–2018`), dev sensitivity checks, and the one-time locked test evaluation (`2019–2026`).
- `scripts/export_daily.py` — Exports frozen daily Parquet logs and verifies exact parity with summary CSVs.
- `tests/` — Unit tests covering weight constraints, drift, costs, CVaR, update equations, bootstrap, no-look-ahead, export parity, and dashboard smoke tests.
- `report/report.md` — Full research report with verified results, bootstrap CIs, regime analysis, and limitations.

## Quickstart

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev,app]"
.venv/bin/pytest -v

# Launch the interactive research dashboard (reads frozen v1 artifacts)
.venv/bin/streamlit run app/dashboard.py

# Optional: reproduce full dev tuning + locked test from the frozen snapshot
.venv/bin/python scripts/run_experiments.py
.venv/bin/python scripts/export_daily.py
```
