# merton-rs

**Structural Credit Risk: Merton (1974) Distance-to-Default, Black–Cox (1976) First-Passage Barriers, Leland (1994) / Leland–Toft (1996) Endogenous Default, and Bharath–Shumway (2008) KMV Panels in Pure Base Rust**

`merton-rs` solves the core numerical bottleneck in empirical corporate credit research: inverting latent firm asset value $V$, asset volatility $\sigma_A$, distance-to-default ($\text{DD}$), expected default frequency ($\text{EDF}$), first-passage safety-covenant credit spreads, and smooth-pasting endogenous default boundaries across large CRSP/Compustat/EDGAR/FDIC firm-period panels.

In standard empirical workflows, computing structural credit risk across hundreds of thousands of firm-months requires solving coupled $2 \times 2$ nonlinear systems, nested fixed-point rolling loops, overflow-prone reflection-principle barrier terms ($e^A\Phi(z)$ with $A > 709$ and $\Phi(z) < 10^{-308}$), and finite-maturity rollover bond yields. Interpreted loops stall on heterogeneous models; naive vectorized scripts silently lose tail precision or overflow into `NaN` in distressed regimes.

**Why pure base Rust matters for researchers:**

- **Zero external dependencies:** [`crates/merton-core/Cargo.toml`](crates/merton-core/Cargo.toml) has an empty `[dependencies]` table (`std` only, including `std::thread::scope`). [`crates/merton-cli/Cargo.toml`](crates/merton-cli/Cargo.toml) depends exclusively on `merton-core`—no `serde`, `clap`, `ndarray`, `rayon`, or `rand`.
- **Reproducibility without dependency rot:** Every special function (`erf`, `erfc`, `erfcx`, $\log \Phi$, $\Phi^{-1}$), linear solver, compensated accumulator (Kahan–Babuška–Neumaier, Welford, Chan–Golub–LeVeque), and CSV/JSON helper lives in auditable IEEE-754 `f64` Rust source.
- **Memory and panic safety:** Both crates enforce `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used)]`. All fallible routines return `Result<T, MertonError>`.
- **Deterministic multi-core throughput:** `std::thread::scope` partitions firms across worker threads and reduces thread-local compensated accumulators in deterministic index order, producing bit-identical aggregates (`0.000e+00` discrepancy) across all 4 Rust hosts (`m4`, `mm4`, `m5`, `ms5`) and thread counts (10T–18T) at **12.36M–30.78M firm-months/sec** warm compute.

---

## Live Measured Benchmarks

All primary numbers below are taken verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc = 2026-12-29T17:23:21Z`, `primary_host = b2`). The scale workload (`benchmarks/data/scale.csv`) is **5,000 firms × 120 months = 600,000 firm-months**, generated deterministically (see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)). Every engine solved the exact same `merton_2x2` system to identical tolerances (`tol = 1e-13`, `max_iter = 64`), reported as the median of 3 runs.

### Table 1: Scale Benchmark (`scale.csv`, 600,000 firm-months) — from [`benchmarks/results.json`](benchmarks/results.json)

| Engine Key (`results.json`) | Host & Runtime | Threads | Warm Compute (ms) | Warm Throughput (rows/s) | CSV I/O (ms) | Median E2E (ms) | Cold E2E (ms) | Intra-Host Thread Scaling / Same-Host Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `rust_ms5` | `ms5` | 18 | **19.49** (min 19.48) | **30,781,595** | 9.14 | **28.98** | 30.91 | 1T `159.99 ms` → 18T `19.49 ms` (**8.21×** scaling; `20,700,511` rows/s e2e) |
| `rust_m5` | `m5` | 10 | **32.68** (min 32.40) | **18,359,034** | 19.41 | **52.58** | 58.13 | **16.86×** warm / **10.82×** e2e vs. `r_m5` (`4.92×` 1T→10T scaling) |
| `rust_m4` | `m4` | 10 | **41.26** (min 39.53) | **14,540,549** | 21.23 | **59.37** | 60.62 | **8.64×** warm / **6.70×** e2e vs. `python_m4` (`4.44×` 1T→10T scaling) |
| `rust_mm4` | `mm4` | 10 | **48.54** (min 47.79) | **12,360,568** | 27.09 | **81.77** | 85.05 | **29.50×** warm / **28.62×** e2e vs. `stata_mm4` (`4.32×` 1T→10T scaling) |
| `python_m4` | `m4` (NumPy 2.6.0 / Pandas 3.1.2 / SciPy) | vectorized | 356.47 | 1,683,179 | 79.26 | 397.58 | 481.15 | 1.00× (`m4` baseline; `1,509,114` rows/s e2e) |
| `python_b2` | `b2` (NumPy 2.6.0 / Pandas 3.1.2 / SciPy) | vectorized | 504.71 | 1,188,796 | 101.74 | 622.94 | 716.73 | `576.31 MB` peak RSS (`963,179` rows/s e2e) |
| `r_m5` | `m5` (R 4.6.2, 2026-10-29) | vectorized | 551.00 | 1,088,929 | 20.00 | 569.00 | 744.00 | 1.00× (`m5` baseline; `1,054,482` rows/s e2e) |
| `stata_mm4` | `mm4` (StataNow 19.5 SE) | vectorized Mata | 1,432.00 | 418,994 | 871.00 | 2,340.00 | 2,340.00 | 1.00× (`mm4` baseline; `256,410` rows/s e2e) |

- **Convergence telemetry (`benchmarks/results.json`):** Rust (`rust_ms5`, `rust_m5`, `rust_mm4`, `rust_m4`) `mean_iterations = 2.815901666666667`, `max_newton_residual = 9.986154402246247e-14`; Python (`python_m4`, `python_b2`), R (`r_m5`), and StataNow (`stata_mm4`) `max_newton_residual = 9.999072419950196e-14`.
- **Null slots in `benchmarks/results.json`:** `rust_b2` and `rust_parity` are `null` in `benchmarks/results.json` because those primary-host aggregator fields were not populated during that fleet run. No values are invented or extrapolated for them in Tables 1–2; the separate `b2` Rust run is reported below in the companion [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) artifact.

### Table 2: Multi-Model `parity.csv` (1,000 firm-months + 450 KMV rolling windows) & Real SEC EDGAR Timings — from [`benchmarks/results.json`](benchmarks/results.json)

| Engine Key (`results.json`) | `parity.csv` E2E (ms) | `parity.csv` Compute (ms) | `parity.csv` I/O (ms) | `parity.csv` Max Residual | `edgar_real` (17 cohorts, ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `stata_mm4` | 631.00 | 415.00 | 216.00 | `9.999e-14` | 8.00 | — |
| `python_m4` | 1,284.72 | 1,283.80 | 0.92 | `2.414e-15` | 5.87 | see RSS note |
| `python_b2` | 2,427.31 | 2,425.45 | 1.86 | `2.414e-15` | 6.54 | 131.52 |
| `r_m5` | 2,792.00 | — | — | `9.999e-14` | — | — |

*(Note: `rust_b2` and `rust_parity` are `null` in `benchmarks/results.json`; `r_m5` reports combined `parity_ms = 2792.00` without an I/O/compute split or `edgar_real` timing.)*

### Companion Standalone Benchmark Artifact (`b2` Primary Host)

One companion verified JSON artifact sits alongside [`benchmarks/results.json`](benchmarks/results.json) (reported distinctly, not merged into Table 1):

- **[`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)** (`b2`, 16-thread Rust binary compared against the exact `python_b2` run in `results.json`):
  - Rust `scale.csv`: **33.77 ms** warm compute (**17,768,295 rows/s**), **97.23 ms** median e2e (`39.14 ms` CSV I/O, `102.44 ms` cold e2e), **193.95 MB** peak RSS — **14.95×** warm compute / **6.41×** e2e speedup and **2.97×** lower peak RSS than `python_b2` (`576.31 MB`).
  - Rust `parity.csv`: **4.06 ms** internal (`20.71 ms` wall process time) vs. `python_b2` `2,427.31 ms` (**598.42×** internal speedup).

### Real Empirical Validation Snapshot (`corporate_debt_at_risk_real.csv`, SEC EDGAR FSDS FY 2009–2025)

Evaluated directly from U.S. SEC EDGAR Financial Statement Data Sets via FinObservatory `corporate_debt_at_risk.parquet` (17 annual cohorts; full provenance and additional FDIC Call Reports / ACM / U.S. Treasury / Cboe VIX empirical studies in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md)). Across all 17 cohorts in [`benchmarks/results.json`](benchmarks/results.json): mean implied $\text{DD}_P = 0.9281$, mean implied $\text{EDF}_P = 26.20\%$, mean Merton spread $= 687.35\text{ bps}$, mean Leland $V_B^* = 32.08$, and mean Leland optimal leverage $L^* = 47.57\%$.

Selected milestone cohorts from [`benchmarks/results.json`](benchmarks/results.json) (`engines.python_b2.edgar_real.annual_cohorts`, matching `stata_mm4` to `2.501e-12` max abs / `6.493e-15` max scaled diff in `results.json`, and Rust in `parity_summary.json` to `2.728e-12` max abs / `6.493e-15` max scaled diff):

| Fiscal Year | Covered Filers | Median ICR | Share ICR < 1 (%) | Implied $\text{DD}_P$ | Implied $\text{EDF}_P$ | Merton Spread (bps) | Black–Cox $P_{\text{hit},Q}$ | Leland $L^*$ | Leland $V_B^*$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010 | 628 | 5.97 | 12.10% | 3.9157 | 0.000045 | 0.05 | 0.0284 | 0.5624 | 81.33 |
| 2014 | 2,584 | 1.03 | 49.88% | 0.6476 | 0.2586 | 623.35 | 0.6254 | 0.4678 | 27.06 |
| 2016 | 2,254 | 0.54 | 52.48% | 0.3819 | 0.3513 | 945.13 | 0.7052 | 0.4635 | 24.00 |
| 2020 | 2,069 | −1.20 | 62.25% | 0.2906 | 0.3857 | 1,144.65 | 0.7528 | 0.4492 | 22.05 |
| 2025 | 438 | 1.57 | 47.49% | 0.9261 | 0.1772 | 385.23 | 0.5436 | 0.4719 | 30.50 |

---

## Mathematical Formulation & Implemented Estimators

Full derivations, overflow-free `erfcx` identities, proofs, and error taxonomy are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Merton (1974, *JF*) — Forward Valuation & Exact $2 \times 2$ Inverse Solver

Under geometric Brownian motion $dV_t = (r - \delta)V_t\,dt + \sigma_A V_t\,dW_t^{\mathbb{Q}}$, equity is a European call option on unlevered firm assets $V$ struck at debt face value $F$ with maturity $T$:

$$E(V, \sigma_A) = V e^{-\delta T}\Phi(d_1) - F e^{-rT}\Phi(d_2), \qquad D(V, \sigma_A) = V e^{-\delta T} - E(V, \sigma_A),$$

$$d_1 = \frac{\ln(V/F) + (r - \delta + \tfrac{1}{2}\sigma_A^2)T}{\sigma_A\sqrt{T}}, \qquad d_2 = d_1 - \sigma_A\sqrt{T}.$$

With quasi-leverage $d_{\text{lev}} = \frac{F e^{-rT}}{V e^{-\delta T}}$, credit spread, distance-to-default, expected default frequency, and risk-neutral LGD are:

$$s = -\frac{1}{T}\ln\!\left(\Phi(d_2) + \frac{1}{d_{\text{lev}}}\Phi(-d_1)\right), \qquad \text{DD}_Q = d_2, \qquad \text{DD}_P = \frac{\ln(V/F) + (\mu_A - \delta - \tfrac{1}{2}\sigma_A^2)T}{\sigma_A\sqrt{T}},$$

$$\text{EDF}_P = \Phi(-\text{DD}_P), \qquad \text{LGD}_Q = 1 - \frac{V e^{(r-\delta)T}}{F}\frac{\Phi(-d_1)}{\Phi(-d_2)}.$$

Inverting $(V, \sigma_A)$ from $(E_{\text{obs}}, \sigma_{E,\text{obs}})$ solves the singularity-free product system $f_1 = E(V,\sigma_A) - E_{\text{obs}} = 0$, $f_2 = V e^{-\delta T}\Phi(d_1)\sigma_A - \sigma_{E,\text{obs}} E_{\text{obs}} = 0$ in log coordinates $(\ln V, \ln \sigma_A)$ with complete-pivoted $2 \times 2$ Newton–Raphson and Armijo backtracking. Its Jacobian satisfies $\det J(V,\sigma_A) = V e^{-2\delta T}[\Phi(d_1)^2 - d_1\Phi(d_1)\phi(d_1) - \phi(d_1)^2] > 0$ globally (Theorem 2.1 in `MATH_SPEC.md`). When extreme distress ($d_1 \ll -5$) makes $J$ ill-conditioned, the solver automatically falls back to a guaranteed 1D Brent reduction over the strict analytic bracket $\sigma_{A,\min} = \frac{E_{\text{obs}}}{E_{\text{obs}} + F e^{-rT}}\sigma_{E,\text{obs}} < \sigma_A^* < \sigma_{E,\text{obs}}$ (Theorem 2.2) followed by Newton polish. All five analytical Greeks ($\Delta, \Gamma, \mathcal{V}, \rho, \Theta$) are returned.

### 2. Bharath & Shumway (2008, *RFS*) / Moody's KMV Panel Solver & Naive DD

- **Default point:** $F = \text{STD} + \omega_{\text{LTD}}\cdot\text{LTD}$ (default $\omega_{\text{LTD}} = 0.5$).
- **Iterative fixed point:** Over a trailing firm window of $M \ge 3$ dates ($n = M - 1$ returns), alternate strictly monotone 1D Black–Scholes inversion $E_{\text{BS}}(V_j^{(k)}; \sigma_A^{(k)}) = E_j$ with Welford/Bessel annualized asset volatility $\sigma_A^{(k+1)} = \sqrt{\frac{N_{\text{ppy}}}{\text{dof}}\sum_{j=1}^n (g_{A,j}^{(k)} - \bar{g}_A^{(k)})^2}$ ($\text{dof} = n - 1$ unbiased sample or $n$ MLE) until $|\sigma_A^{(k+1)} - \sigma_A^{(k)}| < 10^{-12}$.
- **Drift & inference:** Supports `LogReturnIto`, `ArithmeticMean`, `FloorAtRiskFree`, and `RiskFree` drift estimators, exact $c_4(n)$ small-sample bias correction, $\operatorname{SE}(\hat{\sigma}_A) = \hat{\sigma}_A / \sqrt{2(n - 1)}$, and Delta-method $\operatorname{SE}(\text{DD}) = \sqrt{\frac{T}{n/N_{\text{ppy}}} + \frac{\text{DD}^2}{2(n - 1)}}$.
- **Closed-form naive DD proxy** (Bharath & Shumway 2008, Eqs. 9–12):
  $$\sigma_{V,\text{naive}} = \frac{E}{E+F}\sigma_E + \frac{F}{E+F}(0.05 + 0.25\sigma_E), \qquad \text{DD}_{\text{naive}} = \frac{\ln((E+F)/F) + (\mu_{\text{naive}} - \tfrac{1}{2}\sigma_{V,\text{naive}}^2)T}{\sigma_{V,\text{naive}}\sqrt{T}}.$$

### 3. Black & Cox (1976, *JF*) — First-Passage Safety Covenant Barrier

With exponential safety covenant $K(t) = K e^{-\gamma(T - t)} = H_0 e^{\gamma t}$, log-distance $b = \ln(V_0 / H_0) > 0$, $\nu = \alpha_{\text{drift}} - \gamma - \tfrac{1}{2}\sigma_A^2$, $\theta = \nu / \sigma_A^2$, and $y = \max(\ln(F/K), 0)$:

$$P_{\text{hit}}(T) = \Phi\!\left(\frac{-b - \nu T}{\sigma_A\sqrt{T}}\right) + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b + \nu T}{\sigma_A\sqrt{T}}\right),$$

$$P_{\text{def}}^{\text{BC}}(T) = \Phi\!\left(\frac{y - b - \nu T}{\sigma_A\sqrt{T}}\right) + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b - y + \nu T}{\sigma_A\sqrt{T}}\right).$$

Values down-and-out call equity $E_{\text{BC}}$ and 3-component risky debt $D_{\text{BC}} = D_1 + D_2 + D_3$ (survival repayment, maturity-insolvency recovery, and early-breach rebate PV with proportional bankruptcy cost $\alpha$), credit spread $s_{\text{BC}} = -\frac{1}{T}\ln(D_{\text{BC}}/F) - r$, and analytical barrier equity Delta. Every reflection term uses completed-square $\operatorname{erfcx}$ evaluation to eliminate $\infty \times 0 = \text{NaN}$ overflow.

### 4. Leland (1994, *JF*) & Leland–Toft (1996, *JF*) — Endogenous Default & Optimal Capital Structure

With characteristic parameters $a = \frac{r - \delta - \tfrac{1}{2}\sigma^2}{\sigma^2}$, $z = \sqrt{a^2 + \frac{2r}{\sigma^2}}$, and $x = a + z > 0$, the perpetual Leland (1994) firm value, Arrow–Debreu default claim $(V/V_B)^{-x}$, and smooth-pasting endogenous default boundary are:

$$v(V; V_B) = V + \frac{\tau C}{r}\left[1 - \left(\frac{V}{V_B}\right)^{-x}\right] - \alpha V_B\left(\frac{V}{V_B}\right)^{-x}, \qquad V_B^* = \frac{x}{1 + x}\frac{(1 - \tau)C}{r}.$$

Closed-form optimal capital structure maximizes $v(V; C)$ over unprotected debt ($h = V_B^*/V = [1 + x + \alpha x(1-\tau)/\tau]^{-1/x}$), protected positive net-worth covenants ($V_B = C/r$), and arbitrary exogenous floors. For finite maturity $T$, Leland & Toft (1996) continuously rolls over debt cohorts at principal $P$ and coupon $C$, computing the exact normalized integrals $\mathcal{I}(T), \mathcal{J}(T)$, closed-form endogenous boundary $V_B^*(T)$, continuous cohort yield $y(T)$, spread term structure $s(T) = y(T) - r$, and par-issued optimal leverage $(P^*, C_{\text{par}}(P^*), L^*)$.

### 5. Parallel Credit-Cycle Stress Sweeps & Vasicek (2002) Systemic Tail Risk

Applies multi-factor scenario shocks $V_i(\omega) = V_i \exp(\Delta_{\ln V}(\omega)\beta_i)$, $\sigma_{A,i}(\omega) = m_\sigma(\omega)\sigma_{A,i}$, $r_i(\omega) = r_i + \Delta r(\omega)$ (plus optional $\Delta\delta, \Delta\alpha, \Delta\tau, m_K$) across `Merton`, `BlackCox`, or `Leland` models in parallel via `std::thread::scope`. Outputs equal- and debt-weighted aggregates, Expected Loss, Debt-at-Risk, and asymptotic single-factor Vasicek (2002) portfolio Credit VaR and Expected Shortfall integrated via 32-point Gauss–Legendre quadrature with exact Gaussian tail cutoff.

### Academic References

1. **Merton, R. C. (1974).** On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. *Journal of Finance*, 29(2), 449–470.
2. **Black, F., & Cox, J. C. (1976).** Valuing Corporate Securities: Some Effects of Bond Indenture Provisions. *Journal of Finance*, 31(2), 351–367.
3. **Leland, H. E. (1994).** Corporate Debt Value, Bond Covenants, and Optimal Capital Structure. *Journal of Finance*, 49(4), 1213–1252.
4. **Leland, H. E., & Toft, K. B. (1996).** Optimal Capital Structure, Endogenous Bankruptcy, and the Term Structure of Credit Spreads. *Journal of Finance*, 51(3), 987–1019.
5. **Bharath, S. T., & Shumway, T. (2008).** Forecasting Default with the Merton Distance to Default Model. *Review of Financial Studies*, 21(3), 1339–1369.
6. **Vassalou, M., & Xing, Y. (2004).** Default Risk in Equity Returns. *Journal of Finance*, 59(2), 831–868.
7. **Vasicek, O. A. (2002).** Loan Portfolio Value. *Risk*, 15(12), 160–162.
8. **Cody, W. J. (1969).** Rational Chebyshev Approximations for the Error Function. *Mathematics of Computation*, 23(107), 631–637.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Produces target/release/merton with fat LTO and zero external crates
```

### CLI Commands (`estimate`, `parity`, `bench`, `demo` + Single-Model Commands)

```bash
# Self-contained synthetic showcase across all models and 1,000-firm stress sweep
./target/release/merton demo
./target/release/merton demo --threads 8 --json

# Full structural panel estimation (modes: auto, merton, kmv, full, stress, edgar)
./target/release/merton estimate \
  --input benchmarks/data/parity.csv --mode full --threads 8 --output out.json

./target/release/merton estimate \
  --input benchmarks/data/parity.csv --mode kmv --window 12 --threads 8 --output kmv.json

# Multi-model parity suite (Merton, BS Naive, KMV, Black-Cox, Leland, Leland-Toft)
./target/release/merton parity \
  --input benchmarks/data/parity.csv --threads 8 --output parity_out.json

# Cold + warm multi-threaded timing benchmark on the 600,000-row scale panel
./target/release/merton bench \
  --input benchmarks/data/scale.csv --runs 3 --threads 8 --output bench_out.json

# Direct single-model subcommands
./target/release/merton merton --equity 45 --eq-vol 0.55 --debt 100 --rate 0.045 --maturity 1.0
./target/release/merton black-cox --asset 150 --vol 0.30 --debt 100 --barrier 75 --rate 0.045 --maturity 3.0
./target/release/merton leland --asset 150 --vol 0.30 --rate 0.05 --optimize
./target/release/merton leland-toft --asset 150 --vol 0.30 --rate 0.05 --maturity 5.0 --optimize
./target/release/merton stress --input benchmarks/data/parity.csv --model black-cox --threads 8
```

### Rust Library API Example

```rust
use merton_core::black_cox::{price_black_cox, BlackCoxParams};
use merton_core::error::Result;
use merton_core::leland::{optimize_leland_capital, LelandCovenant};
use merton_core::merton::{solve_merton_2x2, MertonInverseInput, MertonSolverConfig};

fn main() -> Result<()> {
    // 1. Merton (1974) exact 2x2 Newton-Raphson asset inversion
    let inv = solve_merton_2x2(
        &MertonInverseInput {
            equity_value: 62.5,
            equity_vol: 0.48,
            debt_face: 100.0,
            maturity: 1.0,
            risk_free_rate: 0.045,
            payout_yield: 0.01,
            asset_drift: Some(0.08),
        },
        &MertonSolverConfig::default(),
    )?;

    // 2. Black & Cox (1976) first-passage barrier valuation
    let bc = price_black_cox(&BlackCoxParams {
        asset_value: inv.asset_value,
        asset_vol: inv.asset_vol,
        debt_face: 100.0,
        barrier: 75.0,
        barrier_growth: 0.0,
        maturity: 3.0,
        risk_free_rate: 0.045,
        payout_yield: 0.01,
        bankruptcy_cost: 0.30,
        asset_drift: Some(0.08),
    })?;

    // 3. Leland (1994) optimal capital structure & endogenous default boundary
    let lel = optimize_leland_capital(
        inv.asset_value,
        inv.asset_vol,
        0.05,
        0.01,
        0.21,
        0.35,
        LelandCovenant::Unprotected,
    )?;

    println!(
        "V={:.4}, sigma_A={:.4}, DD_P={:.4}, BC_PD_hit_Q={:.4}, Leland_VB*={:.4}, L*={:.4}",
        inv.asset_value,
        inv.asset_vol,
        inv.valuation.dd_p,
        bc.pd_hit_q,
        lel.default_boundary,
        lel.optimal_leverage
    );
    Ok(())
}
```

See [`examples/phd_replication.rs`](examples/phd_replication.rs) and [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) for a full Monte Carlo finite-sample power study and FDIC/EDGAR policy replication.

---

## Foreign-Language Wrappers (Python, R & Stata)

Call the compiled pure-Rust `merton` (`merton-cli`) binary directly from Python, R, or Stata with zero extra Rust crates and zero FFI build toolchains. All three wrappers automatically locate `target/release/merton` (or `MERTON_BIN` / `CARGO_TARGET_DIR` / `PATH`).

### Python ([`wrappers/python/merton_py.py`](wrappers/python/merton_py.py))

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import merton_py as mp

sol = mp.solve_merton(
    equity=np.array([62.5, 45.0, 120.0]),
    equity_vol=np.array([0.48, 0.55, 0.30]),
    debt=np.array([100.0, 100.0, 100.0]),
    rate=0.045, payout=0.01, maturity=1.0, drift=0.08,
)
panel = mp.solve_panel("benchmarks/data/parity.csv", threads=8)
est = mp.estimate("benchmarks/data/parity.csv", mode="full", threads=8)
```

### R ([`wrappers/r/merton.R`](wrappers/r/merton.R))

```r
source("wrappers/r/merton.R")

df     <- data.table::fread("benchmarks/data/parity.csv")
est    <- merton_estimate(df, mode = "full", threads = 8L)
pan    <- merton_panel(df, threads = 8L)
sol    <- merton_solve(equity = c(62.5, 45.0), eq_vol = c(0.48, 0.55), debt = 100.0, rate = 0.045)
str_df <- merton_stress(df, model = "black-cox", threads = 8L)
```

### Stata ([`wrappers/stata/merton.ado`](wrappers/stata/merton.ado))

```stata
adopath ++ "wrappers/stata"
import delimited "benchmarks/data/parity.csv", clear

merton, mode(full) threads(8)
display "Mean DD_P = " e(mean_dd_p) " | Mean EDF_P = " r(mean_edf_p)

merton, input("benchmarks/data/scale.csv") mode(merton) threads(8)
merton, equity(62.5) eqvol(0.48) debt(100) rate(0.045) payout(0.01) maturity(1.0) drift(0.08)
```

---

## Numerical Parity & Verification

Target tolerance: **`<= 1e-10`** on latent asset value $V$, asset volatility $\sigma_A$, $\text{DD}$, $\text{EDF}$, Black–Cox barrier probabilities/spreads, and Leland $V_B^*$.

### Table 3: Cross-Engine Parity Directly from [`benchmarks/results.json`](benchmarks/results.json)

| Comparison | Dataset & Scope | Max Abs Diff | Max Scaled Diff | Status |
|---|---|---:|---:|---|
| Rust (`m5`/`mm4`/`m4`/`ms5`) vs. Python (`b2`/`m4`) | `scale.csv` (600,000 rows, 13 aggregates) | `2.160e-12` (`debt_weighted_spread_bps`) | `5.109e-14` (`median_dd_p`) | **PASS** |
| Rust (`m5`/`mm4`/`m4`/`ms5`) vs. R 4.6.2 (`m5`) | `scale.csv` (600,000 rows, 13 aggregates) | `1.603e-11` (`debt_weighted_spread_bps`) | `5.730e-14` (`debt_weighted_spread_bps`) | **PASS** |
| Rust (`mm4`) vs. StataNow 19.5 SE (`mm4`) | `scale.csv` (600,000 rows, 13 aggregates) | `1.592e-11` (`debt_weighted_spread_bps`) | `5.689e-14` (`debt_weighted_spread_bps`) | **PASS** |
| Python (`b2`) vs. R 4.6.2 (`m5`) | `scale.csv` (600,000 rows, 13 aggregates) | `1.387e-11` (`debt_weighted_spread_bps`) | `4.958e-14` (`debt_weighted_spread_bps`) | **PASS** |
| Python (`b2`) vs. StataNow 19.5 SE (`mm4`) | `scale.csv` (600,000 rows, 13 aggregates) | `1.376e-11` (`debt_weighted_spread_bps`) | `4.917e-14` (`debt_weighted_spread_bps`) | **PASS** |
| R 4.6.2 (`m5`) vs. StataNow 19.5 SE (`mm4`) | `scale.csv` (600,000 rows, 13 aggregates) | `2.387e-12` (`mean_credit_spread_bps`) | `7.221e-15` (`mean_credit_spread_bps`) | **PASS** |
| Python (`b2`) vs. R 4.6.2 (`m5`) | `parity.csv` (10-metric summary) | `1.478e-12` (`mean_asset_value`) | `1.066e-14` (`mean_dd_q`) | **PASS** |
| Python (`b2`) vs. StataNow 19.5 SE (`mm4`) | `parity.csv` (10-metric summary) | `1.592e-12` (`mean_asset_value`) | `1.055e-14` (`mean_dd_q`) | **PASS** |
| R 4.6.2 (`m5`) vs. StataNow 19.5 SE (`mm4`) | `parity.csv` (10-metric summary) | `1.137e-13` (`mean_asset_value`) | `1.489e-16` (`mean_asset_value`) | **PASS** |
| R 4.6.2 (`m5`) vs. StataNow 19.5 SE (`mm4`) | `parity.csv` KMV (450 windows, 4 metrics) | `4.434e-12` (`mean_asset_value`) | `1.188e-14` (`mean_dd_p`) | **PASS** |
| Python (`b2`) vs. StataNow 19.5 SE (`mm4`) | `edgar_real` (17 cohorts × 6 metrics) | `2.501e-12` (`FY2013.merton_spread_bps`) | `6.493e-15` (`FY2025.merton_spread_bps`) | **PASS** |
| Rust cross-host (`m5` 10T vs. `mm4` 10T vs. `m4` 10T vs. `ms5` 18T) | `scale.csv` (all 15 reported aggregates) | `0.000e+00` | `0.000e+00` | **PASS** |

### Companion Row-Level Parity Cross-Checks ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), `b2`, 16T Rust vs. Python/SciPy)

| Comparison | Rows × Fields | Max Abs Diff | Max Scaled Diff | Status |
|---|---|---:|---:|---|
| Rust vs. Python/SciPy (`parity.csv`, all 5 models) | 1,000 × 58 | `5.230e-11` | `3.309e-13` | **PASS** |
| Rust vs. Python/SciPy (`parity.csv`, 12 core target fields) | 1,000 × 12 | `2.046e-11` | `3.309e-13` | **PASS** |
| Rust vs. Python/SciPy (KMV 12-month rolling windows) | 450 × 11 | `4.161e-10` | `1.437e-12` | **PASS** |
| Rust vs. Python/SciPy (`scale.csv`, 13 aggregates) | 600,000 × 13 | `2.160e-12` | `5.109e-14` | **PASS** |
| Rust vs. Python/SciPy (real SEC EDGAR FY 2009–2025) | 17 × 8 | `2.728e-12` | `6.493e-15` | **PASS** |

*(Note: on dollar-scale asset values ~$768 in KMV rolling windows, `4.161e-10` absolute equals `1.437e-12` scaled relative difference, satisfying `abs_diff <= 1e-10 * max(1.0, |ref|)`.)*

### Run Local CI & Parity Suite

CI is 100% local via [`scripts/verify.sh`](scripts/verify.sh) (zero `.github/workflows/` files):

```bash
# 1. Verify zero .github/workflows, rustfmt, clippy (-D warnings), and 56/56 release tests
bash scripts/verify.sh

# 2. Re-run live Rust vs. Python/SciPy parity across parity.csv, scale.csv, and real EDGAR data
python3 benchmarks/compare_parity.py
```

The adversarial Reviewer 2 audit — including 11 defects and fairness gaps found and resolved — is documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Compute vs. CSV I/O bottleneck:** `merton-cli`'s zero-dependency, single-threaded CSV parser reads the 600,000-row `scale.csv` in `9.14–27.09 ms` on the Apple Silicon hosts (`ms5`, `m5`, `m4`, `mm4`), representing `31.5%–36.9%` of end-to-end runtime (`39.14 ms` / `40.3%` on `b2` in `parity_summary.json`). By comparison, R's multi-threaded C `data.table::fread` reads the same file in `20.00 ms` on `m5`, Pandas' C parser reads it in `79.26 ms` on `m4` (`101.74 ms` on `b2`), and StataNow's `import delimited` reads it in `871.00 ms` on `mm4`. Rust's largest advantage is pure computation (**8.64×** vs. Python on `m4`, **16.86×** vs. R on `m5`, **29.50×** vs. StataNow on `mm4`; **598.42×** internal on heterogeneous multi-model `parity.csv` vs. `python_b2` in `parity_summary.json`), whereas end-to-end speedup on CSV batch jobs is bounded by I/O (**6.70×** vs. Python on `m4`, **10.82×** vs. R on `m5`, **28.62×** vs. StataNow on `mm4`). Callers embedding `merton-core` over in-memory slices capture the full **12.36M–30.78M rows/sec** compute throughput.
- **Single-core vs. multi-core scaling:** On `scale.csv`, warm compute scales across threads and hosts (`209.88 ms` 1T → `48.54 ms` 10T on `mm4`, `4.32×`; `183.05 ms` 1T → `41.26 ms` 10T on `m4`, `4.44×`; `160.85 ms` 1T → `32.68 ms` 10T on `m5`, `4.92×`; `159.99 ms` 1T → `19.49 ms` 18T on `ms5`, `8.21×`). For small panels (< 1,000 rows), `std::thread::scope` spawn overhead can exceed compute time; pass `--threads 1` when latency on tiny inputs matters.
- **Model assumptions & domain guards:** All models assume constant-volatility GBM asset dynamics (no stochastic volatility or Poisson jumps). Leland (1994) perpetual valuation requires $r > 0$ (cash flows diverge for $r \le 0$); Black–Cox rebate requires $\nu_Q^2 + 2(r - \gamma)\sigma_A^2 \ge 0$; KMV windows require $M \ge 3$ and positive equity return variance. Invalid domains return typed `Err(MertonError)` rather than panicking or producing silent `NaN`s.
- **RSS reporting quirk in `results.json`:** Python's `resource.getrusage(RUSAGE_SELF).ru_maxrss` reports bytes on macOS and kilobytes on Linux. Consequently, Linux `python_b2.peak_rss_mb` (`576.31 MB` scale, `131.52 MB` parity) is true megabytes, while macOS `python_m4.peak_rss_mb` (`732400.0` scale, `131776.0` parity) reflects the unscaled macOS unit (`1024×` larger) and is intentionally omitted from Table 2.

---

## Workspace Layout

```text
merton-rs/
├── Cargo.toml                  # Workspace config (LTO fat, opt-level 3, codegen-units 1)
├── crates/
│   ├── merton-core/            # Zero-dependency pure Rust core library ([dependencies] empty)
│   │   ├── src/                # math, linalg, rng, io, error, merton, kmv, black_cox, leland, stress
│   │   └── tests/              # core_rigor.rs + integration_tests.rs
│   └── merton-cli/             # Zero-dependency CLI binary (depends only on merton-core)
│       ├── src/main.rs         # demo, estimate, parity, bench, merton, kmv, black-cox, leland, leland-toft, stress
│       └── tests/cli_tests.rs  # End-to-end CLI tests
├── benchmarks/
│   ├── generate_data.py        # Deterministic parity.csv (1k) and scale.csv (600k) generator
│   ├── bench_python.py         # NumPy/Pandas/SciPy oracle benchmark
│   ├── bench_r.R               # R 4.6.2 vectorized benchmark
│   ├── bench_stata.do          # StataNow 19.5 SE Mata benchmark
│   ├── compare_parity.py       # Cross-language parity verifier (<= 1e-10)
│   ├── results.json            # Live fleet benchmark results (8 non-null engine entries)
│   └── parity_summary.json     # Companion Rust vs. Python row-level parity report
├── docs/
│   ├── MATH_SPEC.md            # Complete derivations, theorems, and overflow-free identities
│   ├── AUDIT_REPORT.md         # Adversarial Reviewer 2 audit & 11 resolved findings
│   ├── DATA_PROVENANCE.md      # SEC EDGAR, FDIC Call Reports, ACM, U.S. Treasury, Cboe VIX provenance
│   ├── EMPIRICAL_RESULTS.md    # Live FDIC Call Reports & SEC EDGAR empirical replication
│   └── PHD_GUIDE.md            # Doctoral econometrics & structural credit risk guide
├── examples/
│   ├── phd_replication.rs      # Zero-dependency Monte Carlo power & policy counterfactual suite
│   └── real_data_analysis.py   # Live FDIC & SEC EDGAR empirical replication runner
├── wrappers/
│   ├── python/merton_py.py     # Zero-extra-crate Python + NumPy wrapper with runnable doctests
│   ├── r/merton.R              # Tidy R wrapper using data.table::fwrite + base-R JSON fallback
│   └── stata/merton.ado        # Stata .ado command (temp CSV + shell + pure Mata e()/r() scalars)
└── scripts/
    └── verify.sh               # 100% local CI gate (no workflows, fmt, clippy, release tests)
```

## License

MIT License — see [`LICENSE`](LICENSE).
