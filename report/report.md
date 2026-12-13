# Risk-Aware Online Portfolio Allocation under Non-Stationary Markets using Contextual Online Learning and Stochastic Approximation

## 1. Abstract & Research Question

This study evaluates whether contextual online learning paired with a constant-step-size stochastic-approximation (SA) Conditional Value-at-Risk (CVaR) controller improves the trade-off between net return, tail risk, and turnover when allocating daily among four long-only portfolios across 10 liquid ETFs and 3-month US Treasury bills.

Using a frozen dataset from November 2004 to November 2026 with strict 1-day execution delay, 2-day feedback delay, warm-up-only standardization (2005–2007), development tuning (2008–2018; 112 configurations evaluated), and a locked out-of-sample test period (1 January 2019 – 30 November 2026, run once), we test four falsifiable hypotheses:

- **H1 (Context):** Weakly positive point estimate on test (`Contextual_NoRisk` achieved the highest test Sharpe of `0.604` vs. `0.508` for `Hedge`, with significantly lower daily 95% CVaR, `-0.51%`, $p < 0.001$, and 6× lower turnover), but the Sharpe difference (`+0.096`, 95% CI $[-0.18, +0.37]$, $p = 0.542$) is **not statistically significant**.
- **H2 (CVaR Control):** **Confirmed for tail risk, rejected for Sharpe on test.** Adding online SA CVaR control (`B = 1.2%`) halved test daily 95% CVaR from `1.66%` to `0.84%` (95% CI $[-0.98\%, -0.67\%]$, $p < 0.001$) with accurate VaR tracking (`5.08%` exceedance vs. `5.0%` target). However, test Sharpe fell from `0.604` to `0.029` ($\Delta = -0.574$, $p = 0.091$) because the risk-controlled portfolio spent `66.4%` of test days in bond-heavy Minimum Variance (`MV`) and `32.6%` in `CASH`, which protected well during the 2020 COVID shock but lost `-18.5%` in 2022 when bonds and equities sold off simultaneously.
- **H3 (Discounting):** **Rejected.** Development tuning selected $\gamma = 0.999$ (minimal forgetting), and locked test performance was statistically indistinguishable from $\gamma = 1.0$ ($\Delta\text{Sharpe} = -0.051$, $p = 0.753$).
- **H4 (Full Information vs. Bandit):** **Mechanistically supported, statistically noisy on test Sharpe.** Pure greedy bandit ridge (`Bandit_Ridge_Risk`) became permanently trapped in `CASH` due to switching costs exceeding initial zero return estimates. Adding UCB exploration (`LinUCB_Risk`) escaped `CASH` but doubled turnover (`3.66×/yr` vs. `1.79×/yr`) and lowered Sharpe on both dev (`0.492` vs. `0.963`) and test (`-0.372` vs. `+0.029`, $p = 0.274$).

---

## 2. Data, Timing, and Cost Model

### 2.1 Frozen Dataset & Survivorship Bias
Daily adjusted close prices for 10 ETFs (`SPY`, `QQQ`, `IWM`, `TLT`, `GLD`, `EFA`, `EEM`, `IEF`, `LQD`, `VNQ`) were retrieved from Yahoo Finance and daily 3-month US Treasury constant-maturity yields (`DGS3MO`) from FRED on `2026-12-13T08:43:41Z`, then frozen in `data/snapshot/` with SHA-256 checksums (`5,542` price days from `2004-11-18` to `2026-11-30`; `5,541` aligned simple return days from `2004-11-19` to `2026-11-30`).

- **No price interpolation:** Incomplete ETF dates are dropped.
- **T-bill conversion:** `DGS3MO` is forward-filled onto equity trading days (for bond-market holidays, never backfilled) and lagged by one day:
  $$r_{\text{cash},t} = \left(1 + \frac{\text{DGS3MO}_{t-1}}{100}\right)^{1/252} - 1.$$
- **Warm-up inception constraint:** Because `GLD` launched on `2004-11-18` and `VNQ` on `2004-09-23`, 252-day lookbacks become valid in late November 2005, leaving ~2 full years of valid warm-up data through `2007-12-31`.
- **Selection / survivorship bias:** Selecting 10 liquid ETFs known in 2026 to have survived since 2004 introduces survivorship and selection bias; all results must be interpreted with this caveat.

### 2.2 Timing, Drift, and Transaction Costs
- **Execution & feedback delay:** A decision made at close $t$ uses only data $\le t$, executes at close $t+1$ against pre-trade drifted weights $\tilde{w}_{t+1}$, and earns returns over $t+1 \to t+2$. Its reward and net loss are first observed at close $t+2$. Thus, at close $t$, the learner updates only from decisions made at $t-2$ or earlier.
- **Drift:** Before trading at close $t$, prior holdings $w^{\text{held}}_{t-1}$ drift to
  $$\tilde{w}_t = \frac{w^{\text{held}}_{t-1} \circ (1 + r_t)}{1 + (w^{\text{held}}_{t-1})^\top r_t}.$$
- **Turnover & cost:** One-way turnover is $\text{TO}_t = \frac{1}{2}\sum_{i=1}^{11}|w_{\text{new},i} - \tilde{w}_{t,i}| \in [0, 1]$. Transaction cost charges $c$ (default `5 bps` $= 0.0005$) per dollar of **ETF** traded and zero on cash:
  $$\text{cost}_t = c \sum_{i \in \text{ETFs}} |w_{\text{new},i} - \tilde{w}_{t,i}|.$$
  At decision time $t$, switching costs $\widehat{\text{cost}}_{k,t}$ are estimated against current post-trade holdings $w^{\text{held}}_t$ (distinct from realised $\text{cost}_{t+1}$ against $\tilde{w}_{t+1}$). Realised net return pairing trade $t-1$ with return $r_t$ is $R^{\text{net}}_t = (1 - \text{cost}_{t-1})(1 + (w^{\text{target}}_{t-2})^\top r_t) - 1$, and realised net loss is $L_t = -R^{\text{net}}_t$.

---

## 3. Methodology

### 3.1 Actions ($K = 4$, long-only, fully invested)
1. **Equal Weight (`EW`):** $1/10$ in each ETF, $0$ in cash.
2. **Minimum Variance (`MV`):** Long-only minimum-variance weights over the **10 ETFs only** ($w_{\text{cash}} = 0$) using a 252-day Ledoit–Wolf shrinkage covariance matrix (Ledoit & Wolf, 2004).
3. **Momentum (`MOM`):** Equal weight ($1/3$ each) in the 3 ETFs with highest cumulative return from $t-252$ to $t-21$, $0$ in cash.
4. **Cash (`CASH`):** $100\%$ in 3-month T-bills.

### 3.2 Context Features & Online Learners
At close $t$, context $x_t \in \mathbb{R}^5$ stacks an intercept `1.0` with four raw features standardized strictly using warm-up mean and std: `SPY` 21-day return, `SPY` 21-day realized volatility, average 63-day pairwise ETF correlation, and `SPY` drawdown from its 252-day high.

- **Full-Information Discounted Ridge (`DiscountedRidgeLearner`):** Under full-information feedback, every action observes the same context $x_{t-2}$ with excess reward $y_{k,t-2} = w_{k,t-2}^\top r_t - r_{\text{cash},t}$. The shared design matrix $A$ is updated **once** per step, and each $b_k$ is updated with its own reward:
  $$A \leftarrow \gamma A + x_{t-2} x_{t-2}^\top + (1 - \gamma)\mu I, \qquad b_k \leftarrow \gamma b_k + y_{k,t-2} x_{t-2}, \qquad \theta_k = A^{-1} b_k.$$
- **Bandit Ablations:** `Bandit_Ridge_Risk` maintains per-action $(A_k, b_k)$, decays all arms at rate $\gamma$, and adds $+x x^\top$ and $+y_k x$ only to the chosen arm. `LinUCB_Risk` adds the exploration bonus $+\alpha_{\text{UCB}}\sqrt{x_t^\top A_k^{-1} x_t}$ (Li et al., 2010).
- **Non-Contextual Baselines:** Standard `Hedge` (Freund & Schapire, 1997) over the 4 actions (convex blend) and `Intercept_Ridge` ($x_t = [1]$, hard-switching ablation).

### 3.3 Ex-Ante Action Risk vs. Ex-Post Online CVaR Control
- **Ex-ante action risk $\hat{C}_{k,t}$:** Exact finite-sample Rockafellar–Uryasev empirical 95% CVaR (Rockafellar & Uryasev, 2000) of hypothetical gross losses from applying current weights $w_{k,t}$ to the trailing 252 days of asset returns ($\le t$).
- **Ex-post strategy risk $C_t$:** Updated online from realised strategy net losses $L_t$ using constant step sizes:
  $$h_t = \eta_{t-1} + \frac{\max(L_t - \eta_{t-1}, 0)}{1-\alpha}, \quad C_t = C_{t-1} + \beta_C(h_t - C_{t-1}),$$
  $$\eta_t = \eta_{t-1} + \beta_\eta\bigl(\mathbf{1}\{L_t > \eta_{t-1}\} - (1-\alpha)\bigr), \quad \lambda_t = \text{clip}\bigl(\lambda_{t-1} + \rho(C_t - B),\, 0,\, \lambda_{\max}\bigr).$$
  Initialized from warm-up `EW` losses ($\eta_0 = 1.118\%$, $C_0 = 1.415\%$) and $\lambda_0 = 0$.
- **Decision rule:**
  $$k_t = \arg\max_k \bigl\{ \hat{y}_{k,t} - \kappa\,\widehat{\text{cost}}_{k,t} - \lambda_t \max(0, \hat{C}_{k,t} - B) \bigr\}.$$
  *Disclaimer:* This is a **penalty heuristic** with no theoretical guarantee of convergence or CVaR feasibility.

---

## 4. Experimental Protocol & Development Tuning

All hyperparameter tuning was restricted strictly to `2008-01-01` – `2018-12-31`. In total, **112 configurations** were evaluated:
- `Hedge`: 5 values of $\eta \implies \eta^* = 5.0$ (dev Sharpe `0.441`).
- `Contextual_NoRisk`: $4 \times 3 \times 4 = 48$ configs over $(\gamma, \mu, \kappa) \implies \gamma^* = 0.999, \mu^* = 100.0, \kappa^* = 2.0$ (dev Sharpe `0.540`, CVaR `1.21%`).
- `Contextual_Risk` ($B = 1.2\%$): $3 \times 3 \times 3 \times 2 = 54$ configs over $(\beta_C, \beta_\eta, \rho, \lambda_{\max}) \implies \beta_C^* = 0.05, \beta_\eta^* = 0.003, \rho^* = 50.0, \lambda_{\max}^* = 2.0$ (dev Sharpe `0.963`, CVaR `0.73%`; all 54 configs met dev CVaR $\le 1.05 B$).
- `LinUCB_Risk`: 5 values of $\alpha_{\text{UCB}} \implies \alpha_{\text{UCB}}^* = 0.005$ (dev Sharpe `0.492`).

After freezing these settings in `results/frozen_config.json`, all strategies were run once continuously and causally from `2008-01-01` to `2026-11-30`, and the locked `2019-01-01` – `2026-11-30` test slice was evaluated once.

---

## 5. Empirical Results

### 5.1 Development (2008–2018) vs. Locked Test (2019–2026) at 5 bps

| Strategy | Dev Sharpe | Dev CVaR | Test Ann. Ret | Test Ann. Vol | Test Sharpe | Test Max DD | Test CVaR | Test Ann. TO | Test Exceed % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EW` | 0.485 | 2.10% | 9.57% | 12.85% | 0.557 | -25.58% | 1.88% | 0.77× | — |
| `MV` | 0.812 | 0.78% | 3.95% | 6.89% | 0.188 | -21.49% | 0.99% | 1.56× | — |
| `MOM` | 0.331 | 2.27% | 10.69% | 16.41% | 0.529 | -30.78% | 2.51% | 14.76× | — |
| `CASH` | 0.000 | 0.00% | 2.86% | 0.12% | 0.000 | 0.00% | 0.00% | 0.00× | — |
| `Hedge` | 0.441 | 1.39% | 9.41% | 14.15% | 0.508 | -28.19% | 2.17% | 8.69× | — |
| `Intercept_Ridge` | 0.000 | 0.00% | 2.86% | 0.12% | 0.000 | 0.00% | 0.00% | 0.00× | — |
| `Contextual_NoRisk` | 0.540 | 1.21% | 9.41% | 11.30% | **0.604** | -25.58% | 1.66% | 1.42× | — |
| `Contextual_Risk` | **0.963** | 0.73% | 2.88% | 5.00% | 0.029 | -20.67% | **0.84%** | 1.79× | 5.08% |
| `Contextual_Risk_Gamma1` | 0.963 | 0.73% | 3.15% | 5.28% | 0.081 | -20.67% | 0.87% | 1.63× | 5.08% |
| `Bandit_Ridge_Risk` | 0.000 | 0.00% | 2.86% | 0.12% | 0.000 | 0.00% | 0.00% | 0.00× | 4.98% |
| `LinUCB_Risk` | 0.492 | 1.03% | 0.85% | 4.97% | -0.372 | -17.90% | 0.86% | 3.66× | 4.83% |

### 5.2 Paired Block Bootstrap Comparisons on Locked Test (`n_boot=2000`, `block_len=21`)

| Hypothesis / Comparison ($A$ vs. $B$) | $\Delta\text{Sharpe}$ | 95% CI | $p$ | $\Delta\text{CVaR}_{95}$ | 95% CI | $p$ |
|---|---:|---|---:|---:|---|---:|
| **H1:** `Contextual_NoRisk` vs `Hedge` | +0.096 | $[-0.175, +0.371]$ | 0.542 | **-0.51%** | $[-0.82\%, -0.28\%]$ | <0.001 |
| **H1:** `Contextual_NoRisk` vs `Intercept_Ridge` | +0.604 | $[-0.093, +1.308]$ | 0.089 | +1.66% | $[+1.47\%, +1.84\%]$ | <0.001 |
| **H2:** `Contextual_Risk` vs `Contextual_NoRisk` | -0.574 | $[-1.188, +0.099]$ | 0.091 | **-0.82%** | $[-0.98\%, -0.67\%]$ | <0.001 |
| **H3:** `Contextual_Risk` ($\gamma=0.999$) vs $\gamma=1$ | -0.051 | $[-0.244, +0.102]$ | 0.753 | -0.03% | $[-0.10\%, +0.00\%]$ | 0.707 |
| **H4:** `Contextual_Risk` vs `Bandit_Ridge_Risk` | +0.029 | $[-0.802, +0.903]$ | 0.926 | +0.84% | $[+0.68\%, +1.00\%]$ | <0.001 |
| **H4:** `Contextual_Risk` vs `LinUCB_Risk` | +0.401 | $[-0.332, +1.064]$ | 0.274 | -0.02% | $[-0.15\%, +0.12\%]$ | 0.761 |
| Main vs `EW` | -0.528 | $[-1.174, +0.102]$ | 0.094 | **-1.05%** | $[-1.45\%, -0.75\%]$ | <0.001 |
| Main vs `MV` | -0.159 | $[-0.707, +0.428]$ | 0.542 | **-0.16%** | $[-0.25\%, -0.08\%]$ | <0.001 |

### 5.3 Calm vs. Stressed Regimes on Locked Test

| Regime | Strategy | Ann. Ret | Sharpe | Max DD | Daily 95% CVaR |
|---|---|---:|---:|---:|---:|
| **2020 COVID Stress** | `EW` | +19.10% | 0.939 | -21.91% | 3.54% |
| | `Contextual_NoRisk` | +27.52% | 1.985 | -7.68% | 1.96% |
| | `Contextual_Risk` | +6.32% | 0.920 | -7.68% | **1.06%** |
| **2022 Rate-Hike Stress** | `EW` | -19.44% | -1.363 | -24.90% | 2.09% |
| | `MV` | -15.56% | -1.881 | -19.66% | 1.29% |
| | `Contextual_NoRisk` | -19.44% | -1.363 | -24.90% | 2.09% |
| | `Contextual_Risk` | -18.50% | -2.854 | -18.82% | **1.26%** |
| **Calm Test Years** (`19,21,23–26`) | `EW` | +13.79% | 0.989 | -10.55% | 1.44% |
| | `Contextual_NoRisk` | +12.26% | 0.875 | -10.55% | 1.43% |
| | `Contextual_Risk` | +6.41% | 0.741 | -5.93% | **0.60%** |

### 5.4 Development Sensitivity & SA Risk Diagnostics
- **Budget $B$ (dev):** Realised daily 95% CVaR moved monotonically with $B$: `0.61%` ($B=0.8\%$, Sharpe `0.615`), `0.73%` ($B=1.2\%$, Sharpe `0.963`), and `0.80%` ($B=1.8\%$, Sharpe `0.472`).
- **Discount $\gamma$ (dev):** Aggressive forgetting hurt performance due to higher turnover and noise: $\gamma=0.98$ (Sharpe `0.477`, TO `5.08×`), $\gamma=0.99$ (`0.457`, `3.69×`), $\gamma=0.995$ (`0.576`, `3.69×`), $\gamma=0.999$ (`0.963`, `2.02×`), $\gamma=1.0$ (`0.963`, `2.02×`).
- **Transaction costs (dev):** At `0 bps`, `Contextual_Risk` traded heavily (`28.4×/yr`, Sharpe `0.508`), while `Intercept_Ridge` (`0.304`) and `Bandit_Ridge_Risk` (`0.312`) traded actively. At `5–20 bps`, hard-switching (`argmax`) exhibited discontinuous jumps (e.g., `Contextual_Risk` Sharpe `-0.121` at `10 bps` vs. `0.971` at `20 bps`) as small cost shifts altered discrete switching thresholds.
- **SA tracker vs. 252-day rolling CVaR (test):** On test, $C_t$ tracked the 252-day rolling empirical CVaR with correlation `0.572`, mean absolute error `0.28%`, mean $C_t = 0.69\%$ vs. mean rolling CVaR $= 0.63\%$, and $\lambda_t > 0$ on `18.6%` of test days (mean $\lambda_t = 0.265$).

---

## 6. Limitations, Weaknesses & Future Work

1. **2022 Bond–Equity Regime Breakdown:** `Contextual_Risk` relied heavily on `MV` (`91.0%` of dev, `66.4%` of test). While `MV` hedged equities well in 2008–2020, 2022's inflation/rate-hike shock caused bonds and equities to fall simultaneously, exposing the backward-looking nature of 252-day covariance and 252-day CVaR.
2. **Small Tail Sample Size in 252-Day CVaR:** At $\alpha = 0.95$, only $12.6$ daily observations lie in the tail, causing high estimation variance, delayed crash detection, and cliff effects when crisis days exit the window.
3. **1-Day Return vs. Full Switching Cost Mismatch:** Comparing a single day's heavily shrunk excess return ($\sim 2\text{ bps/day}$) against the full one-time switching cost ($\kappa \cdot c = 10\text{ bps}$) caused `Intercept_Ridge` and greedy `Bandit_Ridge_Risk` to lock into `CASH` at `5 bps`. Amortizing switching costs over an expected holding horizon or using smooth softmax/convex allocations would address this.
4. **Hard-Switching Discontinuity & Zero Market Impact:** Discrete `argmax` switching creates sensitivity to small parameter or cost perturbations. Real execution also incurs slippage and bid-ask widening during stressed regimes.
5. **Survivorship Bias:** All 10 ETFs were selected with hindsight in 2026.

**Future Work (explicitly out of scope for v1):** Soft/convex allocation rules (e.g., mirror descent / regularized portfolio weights), multi-horizon return targets to match switching cost scale, GARCH/EWMA volatility-scaled CVaR estimates, and regime-aware extensions such as hidden Markov models, online change-point detection, market-state clustering, or risk-constrained reinforcement learning.

---

## 7. Verified References

- Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139. https://doi.org/10.1006/jcss.1997.1504
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4
- Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859. https://doi.org/10.1016/j.jempfin.2008.03.002
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW 2010* / arXiv:1003.0146. https://doi.org/10.1145/1772690.1772758
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. *The Journal of Risk*, 2(3), 21–41. https://doi.org/10.21314/JOR.2000.038

---

## 8. Reproducibility

```bash
# Run all 25 unit tests (weights, drift, costs, CVaR, updates, no look-ahead)
.venv/bin/pytest -v

# Reproduce dev tuning, sensitivity tables, and locked test evaluation from frozen snapshot
.venv/bin/python scripts/run_experiments.py
```
