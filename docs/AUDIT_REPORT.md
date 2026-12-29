# Adversarial Reviewer 2 Audit Report (`merton-rs`)

**Audit Date:** 2026-12-29  
**Scope:** Full mathematical, numerical stability, safety/zero-dependency, and cross-language benchmark fairness audit of `docs/MATH_SPEC.md`, `crates/merton-core/src/*.rs`, `crates/merton-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Executive Verdict

**PASS.** All 55 workspace release tests (`7` CLI + `10` core rigor + `38` integration/property/regression tests) and all 90 cross-language parity fields across `parity.csv` (1,000 firm-months + 450 KMV rolling windows), `scale.csv` (600,000 firm-months), and real SEC EDGAR `corporate_debt_at_risk_real.csv` (17 cohorts, FY 2009–2025) pass cleanly well inside the $10^{-10}$ parity target.

Eleven concrete defects and fairness gaps were identified during the adversarial pass and fixed directly in code, improving parity by **3.8×–74×** across groups (`scale.csv` max scaled diff: $4.24 \times 10^{-13} \to 5.11 \times 10^{-14}$; `parity.csv` max scaled diff: $1.24 \times 10^{-12} \to 3.31 \times 10^{-13}$; real EDGAR max scaled diff: $4.83 \times 10^{-13} \to 6.49 \times 10^{-15}$).

---

## 2. Zero-Dependency, Safety & Local CI Audit

| Check | Status | Evidence |
|---|---|---|
| `crates/merton-core/Cargo.toml` external deps | **PASS** | `[dependencies]` is strictly empty (`std` only, including `std::thread::scope`). |
| `crates/merton-cli/Cargo.toml` external deps | **PASS** | Depends strictly on `merton-core = { path = "../merton-core" }`. |
| `unwrap()` / `expect()` / `panic!()` / `todo!()` in library & CLI `src/` | **PASS** | `0` occurrences (`#![deny(clippy::unwrap_used, clippy::expect_used)]` enforced in both crates). |
| `unsafe` code | **PASS** | `0` occurrences (`#![forbid(unsafe_code)]` enforced in both crates and tests). |
| `.github/workflows/` | **PASS** | Absent; 100% local CI verified via `bash scripts/verify.sh` (`fmt`, `clippy -D warnings`, `cargo test --workspace --release`). |

---

## 3. Mathematical & Econometric Rigor Audit

Every closed-form formula, derivative, sign, degrees-of-freedom divisor, and limit identity in `docs/MATH_SPEC.md` was independently re-derived and checked against `crates/merton-core/src/*.rs`:

- **Special functions (`math.rs`):** Cody (1969) CALERF coefficients for `erf`/`erfc`/`erfcx`, Acklam + 2 Halley refinements for `norm_inv_cdf` (exact log-tail derivative $-\sqrt{2/\pi}/\operatorname{erfcx}(z/\sqrt{2})$ for $|x| > 25$), Welford online variance (`n - 1` for `Sample`, `n` for `Mle`), Chan–Golub–LeVeque 2-pass compensated variance (`mean_variance_4x`), exact $c_4(n)$ bias-correction factor, and Neumaier compensated `KahanSum`.
- **Merton (1974) (`merton.rs`):** Forward call/debt pricing with deep-OTM `erfcx` cancellation-free branch (`d1 < -3`), cancellation-free credit spread (`d2 > 2`) and `LGD_Q` (`d2 > 1`), exact 5 Greeks, exact $2 \times 2$ Jacobian (Theorem 2.1 $\det J > 0$), complete-pivoted log-domain Newton–Raphson, and Theorem 2.2 1D `d2` Brent fallback (with exact $-\frac{1}{2}d_2^2$ exponent cancellation).
- **Bharath–Shumway (2008) / KMV (`kmv.rs`):** Exact default point $F = \text{STD} + 0.5\,\text{LTD}$, exact Bessel DOF `n - 1` in sample variance, `effective_c4` matching both `Sample` and `Mle` conventions, telescoping mean log asset return $\frac{1}{n}\ln(V_{M-1}/V_0)$, finite-sample $\operatorname{SE}(\hat{\sigma}_A) = \hat{\sigma}_A/\sqrt{2(n-1)}$ and Delta-method $\operatorname{SE}(\text{DD}) = \sqrt{T / (n/N_{\text{ppy}}) + \text{DD}^2 / (2(n-1))}$, and exact Bharath–Shumway naive DD (`0.05 + 0.25 * sigma_E`).
- **Black & Cox (1976) (`black_cox.rs`):** Exact exponential covenant $K(t) = H_0 e^{\gamma t}$, reflection-principle $P_{\text{hit}}$ and $P_{\text{def}}^{\text{BC}}$, completed-square exponents on `refl_h3`, `refl_h4`, `refl_k3`, and rebate $D_3$, frictionless conservation $E + D_1 + D_2 + D_3 = V_0$, exact Merton limit ($K \to 0^+$), and exact analytical barrier equity Delta including the $K > F$ boundary term $2(K-F)e^{-rT}\phi(h_2)/(V_0\sigma\sqrt{T})$ (verified invariant to $\delta, \gamma > 0$).
- **Leland (1994) & Leland–Toft (1996) (`leland.rs`):** Conjugate form $x = (2r/\sigma^2)/(z - a)$ for $a < 0$, exact smooth-pasting $V_B^*$, exact optimal coupon for unprotected, protected net-worth ($V_B = C/r$), and exogenous floor ($\max(C_{\text{unprot}}, V_B^{\text{cov}}/\beta)$), exact Leland–Toft integrals $\mathcal{I}(T), \mathcal{J}(T)$ (verified $\frac{d}{dT}[T\mathcal{J}(T)] = G(T)$), exact $A_0(T), B_0(T)$ cancellation-free forms, and exact limits $T \to \infty$ (Leland 1994) and $T \to 0^+$ ($P/(1-\alpha)$).
- **Linear Algebra (`linalg.rs`):** Verified complete pivoting and determinant sign in `solve_2x2`, partial pivoting in `lu_factorize`, symmetry/PD checks in `cholesky_factorize`, column-scaled Householder reflections and exact $Q^\top b$ transpose in `qr_factorize`/`qr_solve`, and Givens rotation signs in `jacobi_symmetric_eigen`.

---

## 4. Defects & Fairness Issues Found and Fixed

| # | Severity | Location | Finding | Fix Applied |
|---|---|---|---|---|
| 1 | **High (Fairness)** | `crates/merton-cli/src/main.rs` | `compute_panel_estimate` (used by `bench` and `estimate` on `scale.csv`) ran Rust at `tol = 1e-12` (`MertonSolverConfig::default()`), while Python, R, and StataNow all solved `scale.csv` to `tol = 1e-13` (`max_iter = 50`). | Standardized Rust, Python, R, and StataNow `scale.csv` solvers to identical **`tol = 1e-13`, `max_iter = 64`**. |
| 2 | **Medium (Accuracy)** | `crates/merton-core/src/merton.rs` | `solve_merton_2x2` had dead outer `|| (step_inf <= ...)` logic and stopped solely on `res_inf <= residual_tol` without checking forward parameter error `cond(J) * res_inf <= step_tol`, risking $>10^{-10}$ parameter error on ill-conditioned distressed firms. | Required `res_inf <= residual_tol && (step_inf <= step_tol \|\| cond_estimate * res_inf <= step_tol)` (and clean IEEE-754 floor handling). |
| 3 | **Medium (Precision)** | `crates/merton-core/src/merton.rs` | `MertonInversePrecomp::valuation_at` reconstructed `delta_yield = self.r - self.r_minus_delta`, losing precision whenever $\delta \ll |r|$. | Stored `delta: f64` directly in `MertonInversePrecomp`. |
| 4 | **Medium (Invariance)** | `crates/merton-core/src/merton.rs`, `kmv.rs` | `invert_asset_value_1d_precomp` and KMV workspace used `tol * equity.max(1.0)` and `tol * v.max(1.0)`, breaking degree-1 scale homogeneity for small-unit inputs ($E, V \ll 1$). | Changed to `(tol * equity).max(1e-300)` and `(tol * v).max(1e-300)`. |
| 5 | **Medium (Stability)** | `crates/merton-core/src/black_cox.rs` | `price_black_cox` rebate $D_3$ evaluated `0.5 * cs_exp.exp() * erfcx(...)` without guarding `cs_exp > 700.0` (reachable when $\gamma > r$, i.e., $\rho < 0$, and $T$ is large). | Added log-domain overflow guard `(cs_exp + (0.5 * ex).ln()).exp()` when `cs_exp > 700.0`. |
| 6 | **Medium (Stability)** | `crates/merton-core/src/leland.rs` (+ Py/R/Stata) | `solve_continuous_bond_yield` decremented lower yield bracket `lo -= 1.0`, which overflows `exp(-lo * T)` to `Inf` when $T$ is large (e.g., $T = 100$). | Scaled lower-bracket stepping to `(0.5 / t).min(1.0)` with floor `-650.0 / t` across Rust, Python, R, and Stata. |
| 7 | **Medium (Accuracy)** | `crates/merton-core/src/stress.rs` | `VasicekQuad::new` integrated over `[z_q, max(z_q, 0) + 10.0]`, limiting 32-pt Gauss–Legendre ES accuracy to $4.4 \times 10^{-11}$ at $q = 0.95$. | Replaced with exact analytic Gaussian-decay cutoff `z_hi = (z_q.max(0.0).powi(2) + 80.0).sqrt()` ($\phi(z_{\text{hi}})/\phi(z_q) = e^{-40} \approx 4.25 \times 10^{-18}$), tightening ES accuracy to **$6.7 \times 10^{-16}$**. |
| 8 | **Medium (Safety)** | `crates/merton-core/src/linalg.rs`, `math.rs` | `matvec_into`, `lu_solve_into`, `cholesky_solve_into`, and `qr_solve` did not verify output finiteness on extreme overflow; `brent_maximize` returned `Ok(...)` silently on `max_iter` exhaustion. | Added output finiteness checks in `linalg.rs` and returned `Err(ConvergenceFailure)` on non-convergence in `brent_maximize`. |
| 9 | **Medium (CLI Bug)** | `crates/merton-cli/src/main.rs` | `cmd_estimate --mode kmv` indexed `data.periods` with firm-grouped `out.obs_index[i]`, which misaligns period labels on non-firm-sorted (interleaved) panel CSVs. | Returned `orig_row_map` from `build_flat_kmv_panel` and mapped `src_row = orig_row_map[o_idx]`. |
| 10 | **Medium (Stability)** | `benchmarks/bench_python.py`, `bench_r.R`, `bench_stata.do` | Python & Stata vectorized `scale.csv` Newton solvers lacked deep-OTM `erfcx` in backtracking, singular-determinant guards, and post-loop residual verification + 1D fallback; Python/R/Stata Black–Cox lacked completed-square reflection exponents for `h3`, `h4`, `k3`. | Added deep-OTM `erfcx` backtracking, singular-`det` guards, post-loop residual verification + 1D fallback in Python & Stata, and completed-square Black–Cox reflection exponents across Python, R, and Stata. |
| 11 | **Low (Lint)** | `crates/merton-core/src/rng.rs` | Clippy 1.101 `manual_slice_fill` lint in `next_dirichlet` (2 sites). | Replaced manual fill loops with `samples.fill(uniform)`. |

---

## 5. Final Verification & Cross-Language Parity Summary

### Local CI (`bash scripts/verify.sh`)
- `[1/4]` Zero `.github/workflows` files: **PASS**
- `[2/4]` `cargo fmt --all -- --check`: **PASS**
- `[3/4]` `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `[4/4]` `cargo test --workspace --release`: **PASS** (`55/55` tests passed, including 4 new Reviewer 2 regression tests in `crates/merton-core/tests/integration_tests.rs`).

### Cross-Language Parity (`benchmarks/compare_parity.py`, target $\le 10^{-10}$)

| Suite | Rows × Fields | Max Abs Diff | Max Scaled Diff | Status |
|---|---|---|---|---|
| `parity.csv` (Merton, BS Naive, Black–Cox, Leland, Leland–Toft) | 1,000 × 58 | `5.23e-11` | `3.31e-13` | **PASS** |
| `parity.csv` Core Target Fields (`V, sigma_A, DD, EDF, BC, Leland V_B*`) | 1,000 × 12 | `2.05e-11` | `3.31e-13` | **PASS** |
| `parity.csv` KMV Rolling Windows (12-month) | 450 × 11 | `4.16e-10` | `1.44e-12` | **PASS** |
| `scale.csv` Aggregates (600,000 firm-months, identical `tol=1e-13, max_iter=64`) | 600,000 × 13 | `1.07e-11` | `5.11e-14` | **PASS** |
| Real SEC EDGAR `corporate_debt_at_risk_real.csv` (FY 2009–2025) | 17 × 8 | `2.73e-12` | `6.49e-15` | **PASS** |
| StataNow 19.5 SE vs Python/SciPy (`benchmarks/stata_results.json` cross-check) | 1,000 + 600k + 17 | `1.37e-11` | `4.90e-14` | **PASS** |

### Fair Scale Performance (`scale.csv`, 600,000 firm-months, median of 3 runs, `tol = 1e-13, max_iter = 64`)
- **Rust (`merton bench`, 16 threads):** `66.42 ms` warm compute (**9.03M rows/sec**), `279.22 ms` end-to-end (`207.59 ms` CSV I/O).
- **Python (`bench_python.py`, vectorized NumPy/SciPy):** `572.61 ms` warm compute (**1.05M rows/sec**), `705.14 ms` end-to-end (`113.19 ms` CSV I/O).
- **Verified Speedup (Rust vs Python):** **8.62×** warm compute, **2.53×** end-to-end, **500.2×** on `parity.csv` (`5.03 ms` vs `2,516.15 ms`).
