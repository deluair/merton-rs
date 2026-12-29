# PhD Econometrics & Corporate Finance Guide (`merton-rs`)

A rigorous practitioner and doctoral research manual for structural credit risk estimation, finite-sample inference, policy counterfactuals, and migrating empirical Stata/R/Python replication pipelines to pure zero-dependency Rust (`merton-core` + `merton-cli`).

All equations match [`docs/MATH_SPEC.md`](MATH_SPEC.md) verbatim; all code signatures match `crates/merton-core/src/*.rs`, `crates/merton-cli/src/main.rs`, and `wrappers/{stata,r,python}/`. All empirical and Monte Carlo tables below are exact outputs from:

```bash
cargo run --release --example phd_replication
```

*(Executed 2026-12-29, 16 threads, seed `0x4D4552544F4E5048`, total runtime `7.95 s`.)*

---

## 1. Structural Credit Model Selection Matrix

| Model | Observables Required | Identified Latents | Default Trigger | Frictions | Canonical Use Case | Rust / CLI Entry Point |
|---|---|---|---|---|---|---|
| **Merton (1974, *JF*)** | $E, \sigma_E, F, T, r, \delta$ | $V^*, \sigma_A^*, \text{DD}, \text{EDF}, s, \text{LGD}_Q, 5\text{ Greeks}$ | Maturity only ($V_T < F$) | Frictionless | Cross-sectional corporate credit risk, 2×2 asset inversion, benchmark pricing | `solve_merton_2x2` / `solve_merton_flat_parallel` / `merton merton` |
| **Bharath–Shumway (2008) / KMV** | Firm-window $\{E_j, F_j, r_j, \delta_j\}_{j=0}^{M-1}$ | Path $\{V_j^*\}, \hat{\sigma}_A, \hat{\mu}_A, \text{DD}_P, \text{DD}_Q, \operatorname{SE}(\hat{\sigma}_A), \operatorname{SE}(\text{DD})$ | Horizon $T$ ($V_T < F$) | Frictionless; $F = \text{STD} + \omega \text{LTD}$ | Rolling CRSP/Compustat default-forecasting panels, hazard regressions | `solve_kmv_window_with_workspace` / `solve_kmv_panel_flat_parallel` / `merton estimate --mode kmv` |
| **Naive DD (BS 2008)** | $E, \sigma_E, F, r_{i,t-1}, T$ | $\sigma_{V,\text{naive}}, \text{DD}_{\text{naive}}, \text{EDF}_{\text{naive}}$ | Horizon $T$ | Heuristic $\sigma_D = 0.05 + 0.25\sigma_E$ | Fast reduced-form baseline, default-prediction horse races | `compute_naive_dd` / `merton parity` |
| **Black & Cox (1976, *JF*)** | $V_0, \sigma_A, F, K, \gamma, T, r, \delta, \alpha$ | $P_{\text{hit}}, P_{\text{total}}, E_{\text{BC}}, D_1{+}D_2{+}D_3, s_{\text{BC}}, \Delta_{\text{BC}}$ | First passage $V_t \le K e^{-\gamma(T-t)}$ or $V_T < F$ | Bankruptcy cost $\alpha$, safety covenant $K(t)$ | Debt covenants, early reorganization risk, term structure of survival | `price_black_cox` / `black_cox_term_structure` / `merton black-cox` |
| **Leland (1994, *JF*)** | $V, \sigma, r, \delta, C, \tau, \alpha$ | $V_B^*, D, E, TB, BC, v, L^*, C^*, s^*$ | Endogenous smooth pasting $V_t \le V_B^*$ | Taxes $\tau$, bankruptcy $\alpha$, covenants | Perpetual capital-structure policy, TCJA tax counterfactuals | `price_leland` / `optimize_leland_capital` / `merton leland` |
| **Leland & Toft (1996, *JF*)** | $V, \sigma, r, \delta, C, P, T, \tau, \alpha$ | $V_B^*(T), \mathcal{I}(T), \mathcal{J}(T), D, E, y(T), s(T), P^*$ | Endogenous $V_B^*(T)$ with rollover | Taxes $\tau$, bankruptcy $\alpha$, finite maturity $T$ | Short-term rollover risk, maturity-structure & spread-curve studies | `price_leland_toft` / `optimize_leland_toft_capital` / `merton leland-toft` |
| **Vasicek (2002) Stress Sweep** | Cross-section + macro scenarios | $\text{EL}, \text{DaR}, \text{DW-EDF}, \text{DW-Spread}, \text{VaR}_q, \text{ES}_q$ | Selected model (`Merton` / `BlackCox` / `Leland`) | Single-factor correlation $\rho$ | Macroprudential bank/corporate stress tests, tail capital allocation | `run_stress_sweep` / `run_stress_sweep_flat` / `merton stress` |

---

## 2. Exact Mathematical Specifications & Identification

All models share the filtered probability space $(\Omega, \mathcal{F}, \{\mathcal{F}_t\}_{t \ge 0}, \mathbb{P})$ with equivalent martingale measure $\mathbb{Q}$ and geometric Brownian motion (GBM) firm asset dynamics:

$$dV_t = (\mu_A - \delta)V_t\,dt + \sigma_A V_t\,dW_t^{\mathbb{P}} = (r - \delta)V_t\,dt + \sigma_A V_t\,dW_t^{\mathbb{Q}}.$$

### 2.1 Merton (1974) Forward Valuation & Exact $2 \times 2$ Inversion

Equity is a European call on unlevered firm assets $V$ with strike $F$ and maturity $T$:

$$E(V, \sigma_A) = V e^{-\delta T}\Phi(d_1) - F e^{-rT}\Phi(d_2), \qquad D(V, \sigma_A) = V e^{-\delta T} - E(V, \sigma_A),$$

$$d_1 = \frac{\ln(V/F) + \left(r - \delta + \tfrac{1}{2}\sigma_A^2\right)T}{\sigma_A\sqrt{T}}, \qquad d_2 = d_1 - \sigma_A\sqrt{T}.$$

With quasi-leverage $d_{\text{lev}} = \frac{F e^{-rT}}{V e^{-\delta T}}$, credit spread, distance-to-default, expected default frequency, and risk-neutral LGD are:

$$s = -\frac{1}{T}\ln\!\left(\Phi(d_2) + \frac{1}{d_{\text{lev}}}\Phi(-d_1)\right), \qquad \text{DD}_Q = d_2, \qquad \text{DD}_P = \frac{\ln(V/F) + \left(\mu_A - \delta - \tfrac{1}{2}\sigma_A^2\right)T}{\sigma_A\sqrt{T}},$$

$$\text{EDF}_P = \Phi(-\text{DD}_P), \qquad \text{LGD}_Q = 1 - \frac{V e^{(r-\delta)T}}{F}\frac{\Phi(-d_1)}{\Phi(-d_2)}.$$

**Point identification from $(E_{\text{obs}}, \sigma_{E,\text{obs}})$.** Rather than dividing by $E_{\text{obs}}$, `solve_merton_2x2` solves the singularity-free product system in log coordinates $(\ln V, \ln \sigma_A)$:

$$f_1(V, \sigma_A) = E(V, \sigma_A) - E_{\text{obs}} = 0, \qquad f_2(V, \sigma_A) = V e^{-\delta T}\Phi(d_1)\sigma_A - \sigma_{E,\text{obs}} E_{\text{obs}} = 0.$$

By Theorem 2.1 of `docs/MATH_SPEC.md`, the unscaled Jacobian satisfies $\det J(V, \sigma_A) = V e^{-2\delta T}[\Phi(d_1)^2 - d_1\Phi(d_1)\phi(d_1) - \phi(d_1)^2] > 0$ globally, guaranteeing local uniqueness. For ill-conditioned distressed regimes (`cond(J) > cond_fallback_threshold`), the solver switches to a guaranteed 1D Brent reduction over the strict analytic bracket (Theorem 2.2):

$$\sigma_{A,\min} = \frac{E_{\text{obs}}}{E_{\text{obs}} + F e^{-rT}}\sigma_{E,\text{obs}} < \sigma_A^* < \sigma_{E,\text{obs}},$$

followed by Newton polish.

### 2.2 Bharath & Shumway (2008) / KMV Iterative Panel Solver & Naive DD

- **Default point:** $F = \text{STD} + \omega_{\text{LTD}}\cdot\text{LTD}$ (default $\omega_{\text{LTD}} = 0.5$).
- **Iterative fixed point:** Given a trailing window of $M \ge 3$ observations ($n = M - 1$ returns, $N_{\text{ppy}} = 252$ daily or $12$ monthly), alternate strictly monotone 1D Black–Scholes inversion $E_{\text{BS}}(V_j^{(k)}; \sigma_A^{(k)}) = E_j$ with Welford/Chan–Golub–LeVeque annualized asset volatility:

$$\sigma_A^{(k+1)} = \frac{1}{c_4^{\text{eff}}(n)}\sqrt{\frac{N_{\text{ppy}}}{\text{dof}}\sum_{j=1}^n \left(g_{A,j}^{(k)} - \bar{g}_A^{(k)}\right)^2}, \qquad g_{A,j}^{(k)} = \ln\!\frac{V_j^{(k)}}{V_{j-1}^{(k)}},$$

where $\text{dof} = n - 1$ (`VarianceKind::Sample`, default) or $n$ (`VarianceKind::Mle`), and exact small-sample unbiasedness correction uses $c_4(n) = \sqrt{\frac{2}{n-1}}\frac{\Gamma(n/2)}{\Gamma((n-1)/2)}$ when `small_sample_bias_correction = true`. Convergence stops when $|\sigma_A^{(k+1)} - \sigma_A^{(k)}| < \varepsilon_{\text{kmv}}$ (default `1e-12`).

- **Drift estimators (`DriftEstimator`):**
  - `LogReturnIto`: $\hat{\mu}_A = \frac{N_{\text{ppy}}}{n}\ln(V_{M-1}^*/V_0^*) + \delta_{M-1} + \tfrac{1}{2}\hat{\sigma}_A^2$ (exact GBM MLE).
  - `ArithmeticMean`: $\hat{\mu}_A = \frac{N_{\text{ppy}}}{n}\sum_{j=1}^n (V_j^* - V_{j-1}^*)/V_{j-1}^*$ (Vassalou–Xing 2004).
  - `FloorAtRiskFree`: $\hat{\mu}_A = \max(\hat{\mu}_{A,\text{LogReturnIto}}, r_{M-1})$.
  - `RiskFree`: $\hat{\mu}_A = r_{M-1}$ ($\mathbb{Q}$-measure, removes drift estimation noise).
- **Analytic oracle standard errors:** With calendar span $\mathcal{T} = n / N_{\text{ppy}}$ years and $n - 1$ degrees of freedom:

$$\operatorname{SE}_{\text{oracle}}(\hat{\sigma}_A) = \frac{\hat{\sigma}_A}{\sqrt{2(n - 1)}}, \qquad \operatorname{SE}(\widehat{\text{DD}}_P) = \sqrt{\frac{T}{\mathcal{T}} + \frac{\widehat{\text{DD}}_P^2}{2(n - 1)}}.$$

*(See Section 4.2 for the critical Duan (1994) $(1 - \rho)^{-1}$ variance-inflation correction to $\operatorname{SE}_{\text{oracle}}(\hat{\sigma}_A)$ under high leverage.)*

- **Closed-form Naive DD (Bharath & Shumway 2008, Eqs. 9–12):**

$$\sigma_{V,\text{naive}} = \frac{E}{E+F}\sigma_E + \frac{F}{E+F}(0.05 + 0.25\sigma_E), \qquad \text{DD}_{\text{naive}} = \frac{\ln((E+F)/F) + (\mu_{\text{naive}} - \tfrac{1}{2}\sigma_{V,\text{naive}}^2)T}{\sigma_{V,\text{naive}}\sqrt{T}}.$$

### 2.3 Black & Cox (1976) First-Passage Safety Covenant

Under exponential barrier $K(t) = K e^{-\gamma(T - t)} = H_0 e^{\gamma t}$ ($H_0 = K e^{-\gamma T}$), log-distance $b = \ln(V_0 / H_0) > 0$, $\nu = \alpha_{\text{drift}} - \gamma - \tfrac{1}{2}\sigma_A^2$, $\theta = \nu / \sigma_A^2$, and $y = \max(\ln(F / K), 0)$:

$$P_{\text{hit}}(T) = \Phi\!\left(\frac{-b - \nu T}{\sigma_A\sqrt{T}}\right) + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b + \nu T}{\sigma_A\sqrt{T}}\right),$$

$$P_{\text{def}}^{\text{BC}}(T) = \Phi\!\left(\frac{y - b - \nu T}{\sigma_A\sqrt{T}}\right) + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b - y + \nu T}{\sigma_A\sqrt{T}}\right).$$

Risky debt decomposes into three exact components $D_{\text{BC}} = D_1 + D_2 + D_3$ (survival repayment, maturity-insolvency recovery when $K < F$, and early-breach rebate requiring discriminant $\nu_Q^2 + 2(r - \gamma)\sigma_A^2 \ge 0$), with credit spread $s_{\text{BC}} = -\frac{1}{T}\ln(D_{\text{BC}}/F) - r$. Every reflection term uses completed-square $\operatorname{erfcx}$ evaluation to prevent $\infty \times 0 = \text{NaN}$.

### 2.4 Leland (1994) Perpetual & Leland–Toft (1996) Finite-Maturity Endogenous Default

Define characteristic exponents $a = \frac{r - \delta - \tfrac{1}{2}\sigma^2}{\sigma^2}$, $z = \sqrt{a^2 + \frac{2r}{\sigma^2}}$, and $x = a + z > 0$ (evaluated via conjugate $x = (2r/\sigma^2)/(z - a)$ when $a < 0$).

- **Leland (1994) perpetual firm value & smooth-pasting boundary:**

$$v(V; V_B) = V + \frac{\tau C}{r}\!\left[1 - \left(\frac{V}{V_B}\right)^{-x}\right] - \alpha V_B\left(\frac{V}{V_B}\right)^{-x}, \qquad V_B^* = \frac{x}{1 + x}\frac{(1 - \tau)C}{r}.$$

  Optimal unprotected capital structure ($\tau > 0$) has closed form $h = V_B^*/V = [1 + x + \alpha x(1-\tau)/\tau]^{-1/x}$. Protected net-worth covenants impose $V_B = C / r$ with optimal coupon $C_{\text{prot}}^* = rV[\tau / ((1+x)(\tau+\alpha))]^{1/x}$.
- **Leland & Toft (1996) stationary rollover debt:** With constant aggregate principal $P$, coupon flow $C$, and cohort maturity $T$, exact normalized integrals $\mathcal{I}(T) = \frac{1}{rT}(G(T) - e^{-rT}F(T))$ and $\mathcal{J}(T)$ yield the closed-form smooth-pasting boundary:

$$V_B^*(T) = \frac{\frac{C}{r}\bigl(B_0(T) - A_0(T) - x\tau\bigr) + P\,A_0(T)}{1 + x\alpha + (1 - \alpha)B_0(T)}.$$

  Boundary limits: as $T \to \infty$, $V_B^*(T) \to \frac{x}{1+x}\frac{(1-\tau)C}{r}$ (Leland 1994); as $T \to 0^+$, $V_B^*(T) \to \frac{P}{1-\alpha}$ (rollover-run fragility).

### 2.5 Vasicek (2002) Single-Factor Portfolio Tail Risk

For asset correlation $\rho \in (0, 1)$ and confidence quantile $q \in (0, 1)$, stressed conditional default probability is:

$$\text{PD}_i^{\text{cond}}(q; \rho) = \Phi\!\left(\frac{\Phi^{-1}(\text{PD}_i(\omega)) + \sqrt{\rho}\,\Phi^{-1}(q)}{\sqrt{1 - \rho}}\right), \qquad \text{VaR}_q(\omega) = \sum_{i=1}^N F_i\,\text{LGD}_i(\omega)\,\text{PD}_i^{\text{cond}}(q; \rho),$$

with Expected Shortfall $\text{ES}_q(\omega) = \frac{1}{1-q}\int_q^1 \text{VaR}_u(\omega)\,du$ computed via 32-point Gauss–Legendre quadrature up to exact Gaussian cutoff $z_{\text{hi}} = \sqrt{\max(z_q, 0)^2 + 80}$ (tail truncation $\le e^{-40} \approx 4.25 \times 10^{-18}$).

---

## 3. Core Identification Assumptions & Empirical Failure Modes

| Assumption | Required For | What Fails Empirically | Symptom & Recommended Mitigation |
|---|---|---|---|
| **Constant-volatility GBM** | Merton, KMV, Black–Cox, Leland | Stochastic volatility, leverage-effect skew, earnings-day jumps | Underpredicts short-maturity investment-grade spreads (*credit spread puzzle*, Huang & Huang 2012). Cross-check with Black–Cox, Leland–Toft, or CDS-implied spreads. |
| **No Poisson jumps in $V_t$** | Closed-form Gaussian CDFs & continuous barrier hitting | Sudden accounting fraud, litigation, or macro crashes | Zero short-end spreads for low-leverage firms ($s \to 0$ as $T \to 0$). Use `BlackCox` / `LelandToft` for nonzero short-end risk or add empirical calibration layer. |
| **Exact default point $F = \text{STD} + 0.5\,\text{LTD}$** | Default threshold & quasi-leverage | Off-balance-sheet leases, pension obligations, revolving credit lines drawn before default | Misaligned DD ranking across industries. Run sensitivity checks over `ltd_weight` $\in \{0.25, 0.50, 0.75, 1.00\}$. |
| **Continuous, frictionless equity trading** | Observing true $E_t$ and $\sigma_E$ | Microstructure bounce, bid-ask spread, illiquid micro-caps | Upward bias in daily $\hat{\sigma}_E$ and $\hat{\sigma}_A$. Filter penny stocks/illiquid names or compare daily vs. weekly/monthly sampling. |
| **Known physical drift $\mu_A$** | $\text{DD}_P$ and $\text{EDF}_P$ | Sample asset mean has $\operatorname{SE}(\hat{\mu}_A) = \sigma_A / \sqrt{\mathcal{T}}$ (Merton 1980) | Wild $\text{DD}_P$ swings after 1-year crashes or rallies. Use `DriftEstimator::FloorAtRiskFree`, report $\text{DD}_Q$ alongside $\text{DD}_P$, or use long-span windows. |
| **Non-financial balance-sheet structure** | Debt-equity option interpretation | Banks, insurers, utilities (deposits/regulatory capital act as operating liabilities, not debt) | Spurious near-zero DD for healthy banks. Exclude SIC `6000–6999` (financials) and `4900–4999` (utilities), or model regulatory equity thresholds explicitly. |
| **Perpetual debt & constant $r > 0$** | Leland (1994) | Negative/zero nominal rates or short-term maturing debt walls | `Err(InvalidInput)` for $r \le 0$; understates refinancing risk on rate hikes. Use `LelandToft` with firm-specific weighted-average maturity $T$. |

---

## 4. Finite-Sample Econometrics & Worked Replication Walkthrough

Run the self-contained study directly from the repository root (zero external CSV files or crates required):

```bash
cargo run --release --example phd_replication
```

### 4.1 Five Econometric Principles Demonstrated in [`examples/phd_replication.rs`](../examples/phd_replication.rs)

1. **Infill vs. Long-Span Asymptotics (Merton 1980):** Holding calendar span fixed at $\mathcal{T} = 1.0$ year, moving from monthly (`n = 12`) to daily (`n = 252`) cuts $\operatorname{RMSE}(\hat{\sigma}_A)$ by **4.72×** (`0.0524 -> 0.0111`). By contrast, $\operatorname{RMSE}(\widehat{\text{DD}}_P)$ cannot fall below the drift-uncertainty floor $\sqrt{T / \mathcal{T}} = 1.00$ (`1.5282 -> 1.0067`). Only lengthening the calendar span $\mathcal{T}$ (to 2Y/4Y) reduces $\operatorname{RMSE}(\widehat{\text{DD}}_P)$ below `1.0` (`0.7232` at 2Y, `0.5066` at 4Y).
2. **Jensen Bias & $c_4(n)$ Correction:** Uncorrected sample volatility has small negative bias `-sigma_A / (4(n-1))` in short windows (`-0.00448` at `n = 12`, `-0.00228` at `n = 21`). Enabling `small_sample_bias_correction = true` eliminates the bias (`+0.00121` at `n = 12`, `+0.00084` at `n = 21`, `-0.00006` at `n = 63`).
3. **Exact $\chi^2_{n-1}$ Pivotal Intervals vs. Symmetric Wald CIs:** On short windows, $\hat{\sigma}_A$ is right-skewed. At `n = 12` (1Y monthly), symmetric Wald 95% CI coverage drops to **91.6%**, while exact $\chi^2_{n-1}$ pivotal bounds $\bigl[\hat{\sigma}_A\sqrt{(n-1)/\chi^2_{n-1,0.975}},\;\hat{\sigma}_A\sqrt{(n-1)/\chi^2_{n-1,0.025}}\bigr]$ maintain exact **95.5%** nominal coverage.
4. **Duan (1994) Leverage-Feedback Variance Inflation:** In KMV, $\hat{\sigma}_A$ is a fixed point of $\sigma_A(V(\sigma_A))$. Under low leverage, the outer contraction ratio $\rho \approx 0$ and the oracle formula $\sigma_A / \sqrt{2(n-1)}$ is exact. Under high leverage, estimation error in $\hat{\sigma}_A$ feeds back through inverted asset values $V_j(\hat{\sigma}_A)$, pushing $\rho$ upward and inflating empirical $\operatorname{SD}(\hat{\sigma}_A)$ strictly above the oracle formula. Scaling by the fixed-point multiplier $(1 - \rho)^{-1}$ restores ~95% coverage across all leverage regimes (see Part I-C below).
5. **Power Penalty of Physical Drift ($\text{DD}_P$ vs. $\text{DD}_Q$):** Testing a $-0.30$ log-asset solvency shock at `n = 252` (1Y daily) yields only **21.7%** power with $\widehat{\text{DD}}_P$ (drowned by $\sqrt{T/\mathcal{T}}$ drift noise) versus **100.0%** power with risk-neutral $\widehat{\text{DD}}_Q$. For difference-in-differences or event studies detecting sudden balance-sheet shocks, test $\widehat{\text{DD}}_Q$ or $\hat{\sigma}_A$ alongside $\widehat{\text{DD}}_P$.

*(Note on `n = 1008` in Part I-B: over 4-year backward-anchored paths, stochastic excursions into higher leverage slightly elevate KMV's $\rho$, giving mild size distortion for unadjusted oracle tests at `n = 1008`: `7.3%` for $\hat{\sigma}_A$ and `8.7%` for $\widehat{\text{DD}}_Q$ vs. `5.2%` for $\widehat{\text{DD}}_P$.)*

### 4.2 Verified Live Output Snapshots ($R = 2{,}000$, `V* = 260, F = 100, sigma_A = 0.25, mu_A = 0.08, r = 0.04, delta = 0.01, T = 1.0`)

**Part I-A — Finite-Sample Bias, RMSE & 95% CI Coverage (`1,139.0 ms`, true $\text{DD}_P = 3.9770, \text{DD}_Q = 3.8170$):**

| Window | $n$ | $c_4(n)$ | $\hat{\sigma}_A$ Bias | $\hat{\sigma}_A$ RMSE | SE/SD | Wald% | $\chi^2$% | $c_4$ Bias | $\text{DD}_P$ RMSE | dSE/SD | dCov% | Naive DD Bias | Naive DD RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M (daily) | 21 | 0.98758 | −0.00228 | 0.03966 | 0.989 | 93.2 | 94.9 | +0.00084 | 3.5762 | 0.997 | 95.8 | −0.7377 | 4.6079 |
| 3M (daily) | 63 | 0.99598 | −0.00106 | 0.02271 | 0.985 | 93.9 | 94.5 | −0.00006 | 2.0413 | 1.001 | 95.5 | −0.6719 | 2.6133 |
| 6M (daily) | 126 | 0.99800 | −0.00076 | 0.01551 | 1.017 | 94.8 | 95.8 | −0.00026 | 1.4559 | 0.988 | 95.1 | −0.8073 | 1.9002 |
| 1Y (daily) | 252 | 0.99900 | −0.00004 | 0.01110 | 1.005 | 95.5 | 95.5 | +0.00021 | 1.0067 | 1.011 | 95.4 | −0.8058 | 1.3337 |
| 2Y (daily) | 504 | 0.99950 | −0.00001 | 0.00812 | 0.971 | 94.4 | 94.4 | +0.00011 | 0.7232 | 0.994 | 94.9 | −0.9524 | 1.1240 |
| 4Y (daily) | 1008 | 0.99975 | +0.00008 | 0.00593 | 0.939 | 94.2 | 94.5 | +0.00014 | 0.5066 | 1.002 | 95.4 | −1.1528 | 1.2279 |
| 1Y (monthly) | 12 | 0.97756 | −0.00448 | 0.05244 | 1.002 | 91.6 | 95.5 | +0.00121 | 1.5282 | 0.907 | 95.8 | −0.6559 | 1.5735 |

**Part I-C — Leverage-Feedback & Fixed-Point Variance Inflation (`n = 252`, `501.1 ms`, `2,000/2,000` converged at every level):**

| $V^*$ | Quasi-Lev (%) | Mean Iter | Mean $\rho$ | Empirical $\operatorname{SD}(\hat{\sigma}_A)$ | Oracle SE/SD | Oracle 95% Cov | $(1-\rho)^{-1}$-Adj SE/SD | $(1-\rho)^{-1}$-Adj 95% Cov |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 260.0 | 37.32 | 5.15 | 0.0044 | 0.01105 | 1.008 | 95.4% | **1.013** | **95.5%** |
| 180.0 | 53.91 | 10.47 | 0.0777 | 0.01219 | 0.915 | 92.5% | **1.001** | **95.0%** |
| 150.0 | 64.70 | 16.37 | 0.1921 | 0.01424 | 0.784 | 87.5% | **0.998** | **94.7%** |
| 130.0 | 74.65 | 23.54 | 0.3152 | 0.01748 | 0.638 | 80.0% | **0.983** | **94.4%** |

**Part II-A — SEC EDGAR FSDS (FY 2009–2025) Calibration & Policy Counterfactuals (`1.71 ms`, max 2×2 round-trip residual `6.520e-15`):**
- All 17 embedded annual cohorts match `benchmarks/results.json` identically (e.g., FY 2010 `DD_P = 3.9157`, `Merton Spr = 0.05 bps`, `Leland L* = 56.24%`, `V_B* = 81.33`; FY 2020 `DD_P = 0.2906`, `Merton Spr = 1,144.65 bps`, `Leland L* = 44.92%`, `V_B* = 22.05`; FY 2025 `DD_P = 0.9261`, `Merton Spr = 385.23 bps`, `Leland L* = 47.19%`, `V_B* = 30.50`).
- **TCJA counterfactual (`tau: 0.35 -> 0.21`):** Optimal perpetual leverage drops ~12–17 pp across cohorts (FY 2010: `68.70% -> 56.24%`; FY 2020: `61.55% -> 44.92%`), cutting tax-shield net firm value gain roughly two-thirds (`21.18% -> 8.50%` in FY 2010; `14.85% -> 4.99%` in FY 2020).
- **Covenant & maturity contrast (FY 2020, `tau = 0.21`):** Unprotected perpetual (`L* = 44.92%`, `s* = 345.9 bps`) vs. 5Y Leland–Toft rollover (`L* = 14.93%`, `s* = 47.4 bps`) vs. protected net-worth covenant (`L* = 2.72%`, `s* = 42.4 bps`).

**Part II-B — 500-Firm Macroprudential Stress Sweep (`2.30 ms`):**
- Under `Severe GFC Shock`, `Black-Cox` captures early barrier breach (`Mean DD = -0.14`, `DW-EDF = 54.64%`, `DW-Spread = 1,588.8 bps`, `Vasicek 99.9% VaR / ES = $48,331M / $49,119M`) vs. `Merton` (`Mean DD = 0.24`, `DW-EDF = 41.38%`, `DW-Spread = 922.2 bps`, `VaR / ES = $35,147M / $35,907M`).
- **Rate-hike asymmetry:** Under `Rate Hike +300bp` (only `-8%` asset shock), `Merton` and `Black-Cox` deteriorate (`DaR`: `17.2% -> 39.9%` and `21.8% -> 45.3%`), whereas perpetual `Leland` endogenously lowers $V_B^* = \frac{x}{1+x}\frac{(1-\tau)C}{r}$, tightening `DW-Spread` from `178.3` to `131.9 bps` and lowering `DW-EDF` from `2.03%` to `1.63%`.

### 4.3 Importing the Printed LaTeX Tables

Redirect the stdout block after `PUBLICATION-READY LATEX TABLES` into `tables/merton_tables.tex` (requires `\usepackage{booktabs,threeparttable,amsmath}` in your paper preamble). The four emitted labels are:
- `tab:mc_finite_sample` (Bias, RMSE, Wald vs. $\chi^2$ coverage, infill diagnostic, Duan 1994 note)
- `tab:mc_size_power` (Empirical size and power for $\sigma_A$, $\text{DD}_P$, and $\text{DD}_Q$)
- `tab:edgar_policy` (TCJA tax-rate, protected net-worth covenant, and 5Y Leland–Toft counterfactuals)
- `tab:macro_stress` (500-firm Merton vs. Black–Cox vs. Leland stress sweep and Vasicek 99.9% VaR/ES)

---

## 5. Diagnostic Interpretation & Solver Quality Control

| Diagnostic Field | Healthy Range | Warning Sign | Root Cause & Remediation |
|---|---|---|---|
| `residual_norm` (`MertonInverseSolution`) | `< 1e-12` (default `1e-12`; scale bench `1e-13`) | `> 1e-10` | Extreme distress or unit underflow. Tighten `MertonSolverConfig { residual_tol: 1e-13, step_tol: 1e-13, .. }`. |
| `method` (`MertonSolverMethod`) | `Newton2x2` (>99% of firm-months) | Frequent `BracketedBrent1dFallback` | High leverage ($E \ll F$) or very low vol. Confirm inputs are scaled consistently and inspect `jacobian_det`. |
| `jacobian_det` | Strictly $> 0$ (Theorem 2.1) | Very small (`< 1e-10`) | Deep-OTM equity call ($\Phi(d_1) \approx 0$). Verify firm has not already defaulted / delisted. |
| KMV `iterations` & `contraction_ratio` ($\rho$) | `4–10` iters, $\rho < 0.15$ | `> 15` iters or $\rho > 0.25$ | High leverage feedback (Part I-C). Raise `max_iter` (e.g. `400–500`) and adjust standard errors using `se_asset_vol / (1.0 - rho)`. |
| `se_asset_vol` & `se_dd` | Finite, positive | Large `se_dd` (`> 1.5`) | Short calendar span $\mathcal{T} < 0.5\text{ yr}$. Lengthen window or report $\text{DD}_Q$ / Naive DD alongside $\text{DD}_P$. |
| `barrier_breached` (`BlackCoxValuation`) | `false` | `true` ($V_0 \le H_0$) | Immediate covenant violation ($E = 0$, $D = (1-\alpha)V_0$, `PD = 1`). Flag separately rather than pooling with live firms in regressions. |
| `Err(MertonError::NonFiniteInput)` | Never | Any NaN / `±Inf` | Dirty merge from Compustat/CRSP. Drop or impute missing values explicitly before calling `merton`. |
| `Err(MertonError::InvalidInput)` | Never | $r \le 0$ in Leland, discriminant $< 0$ in Black–Cox, $M < 3$ in KMV | Domain violation (e.g., negative nominal rate in perpetual Leland, zero-variance equity window from halted stock). Route to finite-maturity model or drop halted series. |
| `Err(MertonError::ConvergenceFailure)` | Never | Exceeds `max_iter` | Near-singular distress path ($V_j \approx 0$) or flat equity prices. Inspect `iterations` and `residual` returned inside the error variant. |

---

## 6. Common Empirical Pitfalls in CRSP / Compustat / EDGAR Panels

1. **Reporting-lag look-ahead bias:** Compustat quarterly balance-sheet debt (`dlcq`, `dlttq`) is released weeks after fiscal quarter-end (`rdq`). Lag debt by at least one quarter (or `rdq`, typically 45–90 days post-`datadate`) before merging with CRSP monthly/daily market equity.
2. **Unit mismatch (classic 1,000× bug):** CRSP market cap `abs(prc) * shrout` is in **thousands of USD**, whereas Compustat `dlcq`/`dlttq` are in **millions of USD**. Multiply CRSP market cap by `1e-3` (or Compustat debt by `1e3`) so $E$ and $F$ share identical units.
3. **Confusing raw $\sigma_E$ with de-levered $\sigma_A$:** Equity volatility scales with leverage ($\sigma_E = \frac{V}{E}\Delta_E\sigma_A$). Never plug $\sigma_E$ into forward `price_merton` or `price_black_cox`.
4. **Mixing $\text{DD}_P$ and $\text{DD}_Q$:** Credit spreads and CDS pricing require $\mathbb{Q}$-measure ($\mu_A = r$). Physical default forecasting (`stcox`, hazard logit) requires $\mathbb{P}$-measure (`LogReturnIto` or `FloorAtRiskFree`).
5. **Crash-window negative drift under `LogReturnIto`:** After a −60% 1-year drawdown, raw historical $\hat{\mu}_A$ can be sharply negative, mechanically driving $\text{EDF}_P \to 100\%$. Compare `LogReturnIto`, `FloorAtRiskFree`, and `RiskFree` as a robustness table.
6. **`periods_per_year` & `VarianceKind` mismatches:** Using `periods_per_year = 252.0` on monthly CRSP returns inflates $\hat{\sigma}_A$ by $\sqrt{21} \approx 4.58\times$. Always match `12.0` (monthly), `52.0` (weekly), or `252.0` (daily).
7. **Overflow in reflection-principle formulas:** Naive `exp(A) * norm.cdf(z)` in Black–Cox / Leland–Toft produces `inf * 0 = NaN` in distressed regimes. Always use `merton-rs` (completed-square `erfcx` identities).
8. **Interleaved / unsorted panel CSVs:** Rolling KMV windows assume observations within each `firm_id` are chronologically ordered. Sort by `(firm_id, period)` before passing to `solve_kmv_panel_parallel` or `merton estimate --mode kmv`. (Note: `merton-cli` already maps `orig_row_map` safely for interleaved firm IDs after Reviewer 2 Fix #9, but chronological order within each firm remains essential.)
9. **Forgetting to exclude financials & utilities:** Always drop SIC `6000–6999` and `4900–4999` (or report them separately) for corporate capital-structure and default-risk studies.

---

## 7. Migrating Existing Replication Code (Stata, R, Python $\to$ `merton-rs`)

First compile the zero-dependency Rust binary once:

```bash
cargo build --release   # builds target/release/merton
```

All three wrappers (`wrappers/stata/merton.ado`, `wrappers/r/merton.R`, `wrappers/python/merton_py.py`) auto-discover `target/release/merton` (or `MERTON_BIN` / `PATH`) with zero extra Rust crates and zero FFI build toolchains.

### 7.1 Stata (`wrappers/stata/merton.ado`)

**Before (slow Mata / `nl` loop, `1,519 ms` warm / `2,302 ms` e2e on 600k rows):**
```stata
* Legacy row-by-row nonlinear solver inside Stata
gen double v_hat = .
gen double sig_a = .
forvalues i = 1/`=_N' {
    * repeated nl / Mata call per firm-month ...
}
```

**After (pure-Rust `merton` CLI via `wrappers/stata/merton.ado`, `53.64 ms` warm / `189.43 ms` e2e on `mm4` — 28.32× warm / 12.15× e2e speedup):**
```stata
adopath ++ "wrappers/stata"

* Option 1: Direct CSV path (avoids Stata export overhead on large panels)
merton, input("benchmarks/data/scale.csv") mode(merton) threads(8)
display "Mean V = " e(mean_asset_value) " | Mean DD_P = " e(mean_dd_p) " | Max resid = " r(max_newton_residual)

* Option 2: Active dataset in memory (full multi-model summary)
import delimited "benchmarks/data/parity.csv", clear
merton, mode(full) threads(8) savejson("out_full.json")

* Option 3: Single-firm Merton (1974) 2x2 inversion into e() / r() scalars
merton, equity(62.5) eqvol(0.48) debt(100) rate(0.045) payout(0.01) maturity(1.0) drift(0.08)
```

For downstream panel regressions (`reghdfe`, `stcox`), run `merton parity --input panel.csv --threads 8 --output parity.json` or call the single-row / Python/R wrapper to write firm-month columns back into your merged panel.

### 7.2 R (`wrappers/r/merton.R`)

**Before (row-wise `nleqslv` / `uniroot` loop, `587 ms` vectorized Merton / `3,173 ms` `parity.csv` on `m5`):**
```r
# Legacy row-wise R solver
res <- lapply(seq_len(nrow(df)), function(i) {
  uniroot(function(sig) eq_resid(sig, df$equity[i], df$debt_face[i]), c(1e-4, 5))
})
```

**After (`wrappers/r/merton.R` — `data.table::fwrite` + zero-dependency base-R JSON fallback):**
```r
source("wrappers/r/merton.R")
df <- data.table::fread("benchmarks/data/parity.csv")

# Vectorized Merton (1974) 2x2 asset inversion
sol <- merton_solve(
  equity = df$equity, eq_vol = df$equity_vol, debt = df$debt_face,
  rate = df$risk_free_rate, payout = df$payout_yield,
  maturity = df$maturity, drift = df$asset_drift
)

# Full multi-model panel (returns tidy pan$rows & pan$kmv_rows data.frames)
pan <- merton_panel(df, threads = 8L)
est <- merton_estimate(df, mode = "full", threads = 8L)
stress_df <- merton_stress(df, model = "black-cox", threads = 8L)

# Downstream econometrics
# library(fixest); feols(spread_bps ~ dd_p + asset_vol | firm_id + period, data = pan$rows)
# library(survival); coxph(Surv(t0, t1, default) ~ dd_p + naive_dd, data = merged_df)
```

### 7.3 Python (`wrappers/python/merton_py.py`)

**Before (`pandas.DataFrame.apply` + `scipy.optimize.root`, `2,426 ms` on `parity.csv` on `b2`):**
```python
from scipy.optimize import root
df[["v", "sig_a"]] = df.apply(lambda r: solve_one(r.equity, r.equity_vol, r.debt_face), axis=1)
```

**After (`wrappers/python/merton_py.py` — returns 1D NumPy arrays; `3.89 ms` internal / `21.43 ms` wall on `parity.csv` on `b2`):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import merton_py as mp

# Vectorized Merton (1974) 2x2 inversion -> NumPy arrays
sol = mp.solve_merton(
    equity=df["equity"], equity_vol=df["equity_vol"], debt=df["debt_face"],
    rate=df["risk_free_rate"], payout=df["payout_yield"],
    maturity=df["maturity"], drift=df["asset_drift"],
)

# Rolling KMV, Black-Cox, Leland, Leland-Toft, and stress tests
est = mp.estimate("benchmarks/data/parity.csv", mode="full", threads=8)
panel = mp.solve_panel("benchmarks/data/parity.csv", threads=8)
bc = mp.price_black_cox(asset=150.0, vol=0.28, debt=100.0, barrier=80.0,
                        rate=0.045, payout=0.01, maturity=5.0, alpha=0.35)
lel = mp.price_leland(asset=100.0, vol=0.20, rate=0.06, tax=0.35, alpha=0.50, optimize=True)
lt = mp.price_leland_toft(asset=100.0, vol=0.25, rate=0.05, payout=0.01,
                          maturity=5.0, tax=0.21, alpha=0.35, optimize=True)
stress = mp.stress_test("benchmarks/data/parity.csv", model="black-cox", threads=8)

# Downstream econometrics: statsmodels / linearmodels PanelOLS / lifelines CoxPHFitter
```

### 7.4 Direct Embedded Rust (`merton-core`) for Zero-CSV-Overhead Panels

On `scale.csv` (600,000 rows), single-threaded CSV parsing consumes `60%–78%` of `merton-cli` wall time. Embedding `merton-core` directly over in-memory contiguous slices captures the full **9.0M–19.7M firm-months/sec** deterministic multi-core compute throughput:

```rust
use merton_core::kmv::{solve_kmv_panel_flat_parallel, FlatKmvPanel, KmvConfig};
use merton_core::merton::{solve_merton_flat_parallel, FlatMertonInverseBatch, MertonSolverConfig};
use merton_core::stress::{run_stress_sweep_flat, FlatStressPortfolio, StressSweepConfig};

// All three accept Structure-of-Arrays inputs and reduce thread-local KahanSum
// accumulators in fixed chunk index order (bit-identical across thread counts).
let merton_out = solve_merton_flat_parallel(&batch, &MertonSolverConfig::default(), 0)?;
let kmv_out = solve_kmv_panel_flat_parallel(&kmv_panel, 12, &KmvConfig::default(), 0)?;
let stress_out = run_stress_sweep_flat(&portfolio, &scenarios, &StressSweepConfig::default())?;
```

---

## 8. Reproducibility, Local CI & Cross-Engine Parity Verification

Run the complete local verification suite (zero `.github/workflows` files, zero external crates):

```bash
# 1. Release test suite (55/55 tests: CLI + core rigor + analytical/FD/MC/invariance)
cargo test --workspace --release

# 2. Worked PhD empirical replication, Monte Carlo power study & LaTeX tables
cargo run --release --example phd_replication

# 3. Full local CI gate (no workflows, rustfmt, clippy -D warnings, release tests)
bash scripts/verify.sh

# 4. Cross-language parity check vs. Python/SciPy (<= 1e-10 target)
python3 benchmarks/compare_parity.py

# 5. Python wrapper doctests
python3 -m doctest -v wrappers/python/merton_py.py
```

---

## References

- Bharath, S. T., & Shumway, T. (2008). Forecasting Default with the Merton Distance to Default Model. *Review of Financial Studies*, 21(3), 1339–1369.
- Black, F., & Cox, J. C. (1976). Valuing Corporate Securities: Some Effects of Bond Indenture Provisions. *Journal of Finance*, 31(2), 351–367.
- Duan, J.-C. (1994). Maximum Likelihood Estimation Using Price Data of the Derivative Contract. *Mathematical Finance*, 4(2), 155–167.
- Huang, J.-Z., & Huang, M. (2012). How Much of the Corporate-Treasury Yield Spread Is Due to Credit Risk? *Review of Asset Pricing Studies*, 2(2), 153–202.
- Leland, H. E. (1994). Corporate Debt Value, Bond Covenants, and Optimal Capital Structure. *Journal of Finance*, 49(4), 1213–1252.
- Leland, H. E., & Toft, K. B. (1996). Optimal Capital Structure, Endogenous Bankruptcy, and the Term Structure of Credit Spreads. *Journal of Finance*, 51(3), 987–1019.
- Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. *Journal of Finance*, 29(2), 449–470.
- Merton, R. C. (1980). On Estimating the Expected Return on the Market: An Exploratory Investigation. *Journal of Financial Economics*, 8(4), 323–361.
- Vasicek, O. A. (2002). Loan Portfolio Value. *Risk*, 15(12), 160–162.
- Vassalou, M., & Xing, Y. (2004). Default Risk in Equity Returns. *Journal of Finance*, 59(2), 831–868.
