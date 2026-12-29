//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study for `merton-rs`.
//!
//! Run from the repository root with zero external dependencies:
//!
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Structure:
//! - Part I-A: Monte Carlo finite-sample bias, RMSE, SE/SD calibration, and 95% CI coverage
//!   (Wald vs. exact chi-square pivotal intervals) for KMV (`sigma_A`, `DD_P`), `c4(n)`-corrected
//!   KMV, and Bharath-Shumway (2008) Naive DD across daily windows `n in {21, 63, 126, 252, 504, 1008}`
//!   plus an infill vs. long-span contrast (`n = 12` monthly vs. `n = 252` daily over 1 year).
//! - Part I-B: Monte Carlo finite-sample size & power of two-sided 5% Wald tests for asset
//!   volatility risk shifts and leverage/solvency shocks (`DD_P` vs. `DD_Q`).
//! - Part I-C: Leverage-feedback & fixed-point variance-inflation diagnostic (Duan 1994) comparing
//!   oracle `se_asset_vol` against `(1 - rho)^{-1}` fixed-point-adjusted SE across `V* in {260, 180, 150, 130}`.
//! - Part II-A: Worked U.S. corporate credit cycle calibration on the 17 verified annual
//!   SEC EDGAR FSDS cohorts (FY 2009-2025) with Merton 2x2 round-trip verification and
//!   TCJA corporate tax-rate / covenant / finite-maturity Leland-Toft policy counterfactuals.
//! - Part II-B: Deterministic 500-firm macroprudential stress sweep comparing Merton (1974),
//!   Black-Cox (1976), and Leland (1994) with Vasicek (2002) 99.9% Credit VaR and ES.
//! - LaTeX Output: Four publication-ready `threeparttable` + `booktabs` tables.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::thread;
use std::time::Instant;

use merton_core::black_cox::{price_black_cox, BlackCoxParams};
use merton_core::error::{MertonError, Result};
use merton_core::kmv::{
    compute_naive_dd, solve_kmv_window_with_workspace, DriftEstimator, KmvConfig, KmvObservation,
    KmvWorkspace, NaiveDdInput,
};
use merton_core::leland::{
    optimize_leland_capital, optimize_leland_toft_capital, LelandCovenant, LelandToftFirm,
};
use merton_core::math::{
    brent_root, c4_bias_correction, chi2_cdf, norm_inv_cdf, resolve_thread_count, KahanSum,
    RootConfig, VarianceKind,
};
use merton_core::merton::{
    price_merton, solve_merton_2x2, MertonInverseInput, MertonParams, MertonSolverConfig,
};
use merton_core::rng::Xoshiro256PlusPlus;
use merton_core::stress::{
    run_stress_sweep, FirmStressProfile, ScenarioSummary, StressModelKind, StressScenario,
    StressSweepConfig,
};

// ---------------------------------------------------------------------------
// Global Simulation & Baseline DGP Constants
// ---------------------------------------------------------------------------

const BASE_SEED: u64 = 0x4D45_5254_4F4E_5048; // "MERTONPH"
const N_REPS: usize = 2_000;
const DAILY_PPY: f64 = 252.0;
const MONTHLY_PPY: f64 = 12.0;
const SAMPLE_SIZES: [usize; 6] = [21, 63, 126, 252, 504, 1_008];

const BASE_V_TERM: f64 = 260.0;
const BASE_DEBT_FACE: f64 = 100.0;
const BASE_SIGMA_A: f64 = 0.25;
const BASE_MU_A: f64 = 0.08;
const BASE_RATE: f64 = 0.04;
const BASE_PAYOUT: f64 = 0.01;
const BASE_HORIZON: f64 = 1.0;

const SIGMA_SHIFTS: [f64; 4] = [0.00, 0.02, 0.05, 0.10];
const LOG_V_SHOCKS: [f64; 4] = [0.00, -0.15, -0.30, -0.45];
const LEVERAGE_V_LEVELS: [f64; 4] = [260.0, 180.0, 150.0, 130.0];

// ---------------------------------------------------------------------------
// Verified SEC EDGAR FSDS Annual Cohorts (FY 2009-2025)
// Source: U.S. SEC EDGAR FSDS via FinObservatory corporate_debt_at_risk.parquet
//         (identical to docs/DATA_PROVENANCE.md & benchmarks/results.json).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct EdgarCohort {
    fiscal_year: u32,
    eligible_filers: u64,
    covered_filers: u64,
    median_interest_coverage: f64,
    share_below_1_pct: f64,
}

const EDGAR_COHORTS: [EdgarCohort; 17] = [
    EdgarCohort {
        fiscal_year: 2009,
        eligible_filers: 350,
        covered_filers: 196,
        median_interest_coverage: 5.660877,
        share_below_1_pct: 15.816327,
    },
    EdgarCohort {
        fiscal_year: 2010,
        eligible_filers: 1_028,
        covered_filers: 628,
        median_interest_coverage: 5.973945,
        share_below_1_pct: 12.101911,
    },
    EdgarCohort {
        fiscal_year: 2011,
        eligible_filers: 4_773,
        covered_filers: 2_407,
        median_interest_coverage: 1.912618,
        share_below_1_pct: 42.750312,
    },
    EdgarCohort {
        fiscal_year: 2012,
        eligible_filers: 5_204,
        covered_filers: 2_584,
        median_interest_coverage: 1.507860,
        share_below_1_pct: 46.633127,
    },
    EdgarCohort {
        fiscal_year: 2013,
        eligible_filers: 5_233,
        covered_filers: 2_607,
        median_interest_coverage: 1.321176,
        share_below_1_pct: 47.756041,
    },
    EdgarCohort {
        fiscal_year: 2014,
        eligible_filers: 5_166,
        covered_filers: 2_584,
        median_interest_coverage: 1.032308,
        share_below_1_pct: 49.883901,
    },
    EdgarCohort {
        fiscal_year: 2015,
        eligible_filers: 4_888,
        covered_filers: 2_450,
        median_interest_coverage: 0.690349,
        share_below_1_pct: 51.510204,
    },
    EdgarCohort {
        fiscal_year: 2016,
        eligible_filers: 4_527,
        covered_filers: 2_254,
        median_interest_coverage: 0.543915,
        share_below_1_pct: 52.484472,
    },
    EdgarCohort {
        fiscal_year: 2017,
        eligible_filers: 4_475,
        covered_filers: 2_254,
        median_interest_coverage: 0.687207,
        share_below_1_pct: 52.129547,
    },
    EdgarCohort {
        fiscal_year: 2018,
        eligible_filers: 4_367,
        covered_filers: 2_166,
        median_interest_coverage: 0.860181,
        share_below_1_pct: 50.600185,
    },
    EdgarCohort {
        fiscal_year: 2019,
        eligible_filers: 4_244,
        covered_filers: 2_082,
        median_interest_coverage: 0.241063,
        share_below_1_pct: 53.890490,
    },
    EdgarCohort {
        fiscal_year: 2020,
        eligible_filers: 4_265,
        covered_filers: 2_069,
        median_interest_coverage: -1.198184,
        share_below_1_pct: 62.252296,
    },
    EdgarCohort {
        fiscal_year: 2021,
        eligible_filers: 4_660,
        covered_filers: 2_207,
        median_interest_coverage: -0.260110,
        share_below_1_pct: 54.870865,
    },
    EdgarCohort {
        fiscal_year: 2022,
        eligible_filers: 4_542,
        covered_filers: 2_090,
        median_interest_coverage: -0.614319,
        share_below_1_pct: 55.789474,
    },
    EdgarCohort {
        fiscal_year: 2023,
        eligible_filers: 4_283,
        covered_filers: 1_982,
        median_interest_coverage: -0.265384,
        share_below_1_pct: 55.802220,
    },
    EdgarCohort {
        fiscal_year: 2024,
        eligible_filers: 3_999,
        covered_filers: 634,
        median_interest_coverage: 0.427196,
        share_below_1_pct: 53.154574,
    },
    EdgarCohort {
        fiscal_year: 2025,
        eligible_filers: 3_327,
        covered_filers: 438,
        median_interest_coverage: 1.574509,
        share_below_1_pct: 47.488584,
    },
];

// ---------------------------------------------------------------------------
// Statistical & Simulation Helpers
// ---------------------------------------------------------------------------

/// Exact chi-square quantile via Wilson-Hilferty initialization and Brent root-finding.
fn chi2_quantile(prob: f64, df: f64) -> Result<f64> {
    if !(prob > 0.0 && prob < 1.0) {
        return Err(MertonError::InvalidInput {
            name: "prob",
            reason: format!("must lie in (0, 1), got {prob}"),
        });
    }
    let z = norm_inv_cdf(prob)?;
    let t = 2.0 / (9.0 * df);
    let wh = (1.0 - t + z * t.sqrt()).max(0.05);
    let guess = (df * wh * wh * wh).max(1e-8);

    let mut lo = (0.5 * guess).max(1e-12);
    let mut hi = (1.5 * guess).max(lo + 1.0);
    for _ in 0..80 {
        if chi2_cdf(lo, df)? < prob {
            break;
        }
        lo *= 0.5;
    }
    for _ in 0..80 {
        if chi2_cdf(hi, df)? > prob {
            break;
        }
        hi *= 2.0;
    }

    let root = brent_root(
        |x| Ok(chi2_cdf(x, df)? - prob),
        lo,
        hi,
        RootConfig {
            abs_tol: 1e-13,
            rel_tol: 1e-13,
            fn_tol: 1e-13,
            max_iter: 200,
        },
    )?;
    Ok(root.root)
}

/// Reusable buffer for simulated backward-anchored GBM equity paths.
struct SimulatedPathBuffers {
    asset_path: Vec<f64>,
    observations: Vec<KmvObservation>,
    trailing_eq_ret: f64,
    sample_eq_vol: f64,
}

impl SimulatedPathBuffers {
    fn with_returns(n_returns: usize) -> Self {
        let m = n_returns + 1;
        Self {
            asset_path: vec![0.0; m],
            observations: vec![
                KmvObservation {
                    equity: 1.0,
                    debt_face: BASE_DEBT_FACE,
                    risk_free_rate: BASE_RATE,
                    payout_yield: BASE_PAYOUT,
                };
                m
            ],
            trailing_eq_ret: 0.0,
            sample_eq_vol: 0.0,
        }
    }

    /// Generates an exact backward-anchored GBM asset path ending at `v_term` so true
    /// terminal `(sigma_A, DD_P, DD_Q, EDF_P)` are strictly fixed across all replications.
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &mut self,
        v_term: f64,
        sigma_a: f64,
        mu_a: f64,
        debt_face: f64,
        rate: f64,
        payout: f64,
        horizon: f64,
        n_returns: usize,
        ppy: f64,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<()> {
        let dt = 1.0 / ppy;
        let drift_step = (mu_a - payout - 0.5 * sigma_a * sigma_a) * dt;
        let vol_step = sigma_a * dt.sqrt();

        self.asset_path[n_returns] = v_term;
        for j in (1..=n_returns).rev() {
            let g = drift_step + vol_step * rng.next_standard_normal();
            self.asset_path[j - 1] = self.asset_path[j] * (-g).exp();
        }

        let m = n_returns + 1;
        for j in 0..m {
            let val = price_merton(&MertonParams {
                asset_value: self.asset_path[j],
                asset_vol: sigma_a,
                debt_face,
                maturity: horizon,
                risk_free_rate: rate,
                payout_yield: payout,
                asset_drift: Some(mu_a),
            })?;
            self.observations[j] = KmvObservation {
                equity: val.equity_value.max(1e-12),
                debt_face,
                risk_free_rate: rate,
                payout_yield: payout,
            };
        }

        let e0 = self.observations[0].equity;
        let em = self.observations[n_returns].equity;
        self.trailing_eq_ret = (ppy / (n_returns as f64)) * (em / e0).ln();

        // Welford sample variance of equity log returns for Bharath-Shumway Naive DD
        let mut mean = 0.0;
        let mut m2 = 0.0;
        for j in 0..n_returns {
            let r_j = (self.observations[j + 1].equity / self.observations[j].equity).ln();
            let k = (j + 1) as f64;
            let delta = r_j - mean;
            mean += delta / k;
            let delta2 = r_j - mean;
            m2 += delta * delta2;
        }
        let eq_var = m2 / ((n_returns - 1) as f64);
        self.sample_eq_vol = (ppy * eq_var).sqrt().max(1e-12);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Part I-A: Monte Carlo Finite-Sample Estimation & CI Coverage
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct EstAccum {
    sum_sig: KahanSum,
    sum_sig_err2: KahanSum,
    sum_sig_sq: KahanSum,
    sum_se_sig: KahanSum,
    cov_sig_wald: usize,
    cov_sig_chi2: usize,

    sum_sig_c4: KahanSum,
    sum_sig_c4_err2: KahanSum,

    sum_dd: KahanSum,
    sum_dd_err2: KahanSum,
    sum_dd_sq: KahanSum,
    sum_se_dd: KahanSum,
    cov_dd_delta: usize,

    sum_naive_dd: KahanSum,
    sum_naive_dd_err2: KahanSum,

    sum_iters: usize,
}

impl EstAccum {
    fn merge(&mut self, other: Self) {
        self.sum_sig.merge(other.sum_sig);
        self.sum_sig_err2.merge(other.sum_sig_err2);
        self.sum_sig_sq.merge(other.sum_sig_sq);
        self.sum_se_sig.merge(other.sum_se_sig);
        self.cov_sig_wald += other.cov_sig_wald;
        self.cov_sig_chi2 += other.cov_sig_chi2;

        self.sum_sig_c4.merge(other.sum_sig_c4);
        self.sum_sig_c4_err2.merge(other.sum_sig_c4_err2);

        self.sum_dd.merge(other.sum_dd);
        self.sum_dd_err2.merge(other.sum_dd_err2);
        self.sum_dd_sq.merge(other.sum_dd_sq);
        self.sum_se_dd.merge(other.sum_se_dd);
        self.cov_dd_delta += other.cov_dd_delta;

        self.sum_naive_dd.merge(other.sum_naive_dd);
        self.sum_naive_dd_err2.merge(other.sum_naive_dd_err2);

        self.sum_iters += other.sum_iters;
    }
}

#[derive(Debug, Clone)]
struct EstimationRow {
    label: String,
    n_returns: usize,
    span_years: f64,
    c4: f64,
    sig_bias: f64,
    sig_rmse: f64,
    sig_se_sd_ratio: f64,
    sig_cov_wald: f64,
    sig_cov_chi2: f64,
    sig_c4_bias: f64,
    sig_c4_rmse: f64,
    dd_bias: f64,
    dd_rmse: f64,
    dd_se_sd_ratio: f64,
    dd_cov_delta: f64,
    naive_dd_bias: f64,
    naive_dd_rmse: f64,
    mean_iters: f64,
}

fn run_single_est_setting(
    label: &str,
    n_returns: usize,
    ppy: f64,
    stream_offset: u64,
    true_dd_p: f64,
    z_crit: f64,
) -> Result<EstimationRow> {
    let dof = (n_returns - 1) as f64;
    let chi2_lo = chi2_quantile(0.025, dof)?;
    let chi2_hi = chi2_quantile(0.975, dof)?;
    let c4 = c4_bias_correction(n_returns)?;

    let cfg_std = KmvConfig {
        periods_per_year: ppy,
        horizon: BASE_HORIZON,
        ltd_weight: 0.5,
        tol: 1e-12,
        inner_tol: 1e-13,
        max_iter: 400,
        variance_kind: VarianceKind::Sample,
        drift_estimator: DriftEstimator::LogReturnIto,
        small_sample_bias_correction: false,
    };
    let cfg_c4 = KmvConfig {
        small_sample_bias_correction: true,
        ..cfg_std
    };

    let workers = resolve_thread_count(0, N_REPS);
    let chunk_size = N_REPS.div_ceil(workers);

    let worker_res: Vec<Result<EstAccum>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= N_REPS {
                break;
            }
            let end = (start + chunk_size).min(N_REPS);
            handles.push(scope.spawn(move || -> Result<EstAccum> {
                let mut acc = EstAccum::default();
                let mut path = SimulatedPathBuffers::with_returns(n_returns);
                let mut ws = KmvWorkspace::with_capacity(n_returns + 1);
                let mut rng =
                    Xoshiro256PlusPlus::for_stream(BASE_SEED, stream_offset + (w as u64) * 97 + 1);

                for _ in start..end {
                    path.simulate(
                        BASE_V_TERM,
                        BASE_SIGMA_A,
                        BASE_MU_A,
                        BASE_DEBT_FACE,
                        BASE_RATE,
                        BASE_PAYOUT,
                        BASE_HORIZON,
                        n_returns,
                        ppy,
                        &mut rng,
                    )?;

                    let res_std =
                        solve_kmv_window_with_workspace(&path.observations, &cfg_std, &mut ws)?;
                    let res_c4 =
                        solve_kmv_window_with_workspace(&path.observations, &cfg_c4, &mut ws)?;

                    let e_term = path.observations[n_returns].equity;
                    let naive = compute_naive_dd(&NaiveDdInput {
                        equity: e_term,
                        equity_vol: path.sample_eq_vol,
                        debt_face: BASE_DEBT_FACE,
                        trailing_equity_return: path.trailing_eq_ret,
                        maturity: BASE_HORIZON,
                    })?;

                    let sig_err = res_std.asset_vol - BASE_SIGMA_A;
                    acc.sum_sig.add(res_std.asset_vol);
                    acc.sum_sig_err2.add(sig_err * sig_err);
                    acc.sum_sig_sq.add(res_std.asset_vol * res_std.asset_vol);
                    acc.sum_se_sig.add(res_std.se_asset_vol);
                    if sig_err.abs() <= z_crit * res_std.se_asset_vol {
                        acc.cov_sig_wald += 1;
                    }
                    let ci_lo = res_std.asset_vol * (dof / chi2_hi).sqrt();
                    let ci_hi = res_std.asset_vol * (dof / chi2_lo).sqrt();
                    if BASE_SIGMA_A >= ci_lo && BASE_SIGMA_A <= ci_hi {
                        acc.cov_sig_chi2 += 1;
                    }

                    let sig_c4_err = res_c4.asset_vol - BASE_SIGMA_A;
                    acc.sum_sig_c4.add(res_c4.asset_vol);
                    acc.sum_sig_c4_err2.add(sig_c4_err * sig_c4_err);

                    let dd_err = res_std.dd_p - true_dd_p;
                    acc.sum_dd.add(res_std.dd_p);
                    acc.sum_dd_err2.add(dd_err * dd_err);
                    acc.sum_dd_sq.add(res_std.dd_p * res_std.dd_p);
                    acc.sum_se_dd.add(res_std.se_dd);
                    if dd_err.abs() <= z_crit * res_std.se_dd {
                        acc.cov_dd_delta += 1;
                    }

                    let ndd_err = naive.naive_dd - true_dd_p;
                    acc.sum_naive_dd.add(naive.naive_dd);
                    acc.sum_naive_dd_err2.add(ndd_err * ndd_err);

                    acc.sum_iters += res_std.iterations;
                }
                Ok(acc)
            }));
        }

        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker panic in run_single_est_setting".to_string(),
                })),
            }
        }
        out
    });

    let mut total = EstAccum::default();
    for res in worker_res {
        total.merge(res?);
    }

    let r_f = N_REPS as f64;
    let sig_mean = total.sum_sig.total() / r_f;
    let sig_sd = ((total.sum_sig_sq.total() / r_f - sig_mean * sig_mean) * (r_f / (r_f - 1.0)))
        .max(1e-30)
        .sqrt();
    let dd_mean = total.sum_dd.total() / r_f;
    let dd_sd = ((total.sum_dd_sq.total() / r_f - dd_mean * dd_mean) * (r_f / (r_f - 1.0)))
        .max(1e-30)
        .sqrt();

    Ok(EstimationRow {
        label: label.to_string(),
        n_returns,
        span_years: (n_returns as f64) / ppy,
        c4,
        sig_bias: sig_mean - BASE_SIGMA_A,
        sig_rmse: (total.sum_sig_err2.total() / r_f).sqrt(),
        sig_se_sd_ratio: (total.sum_se_sig.total() / r_f) / sig_sd,
        sig_cov_wald: 100.0 * (total.cov_sig_wald as f64) / r_f,
        sig_cov_chi2: 100.0 * (total.cov_sig_chi2 as f64) / r_f,
        sig_c4_bias: total.sum_sig_c4.total() / r_f - BASE_SIGMA_A,
        sig_c4_rmse: (total.sum_sig_c4_err2.total() / r_f).sqrt(),
        dd_bias: dd_mean - true_dd_p,
        dd_rmse: (total.sum_dd_err2.total() / r_f).sqrt(),
        dd_se_sd_ratio: (total.sum_se_dd.total() / r_f) / dd_sd,
        dd_cov_delta: 100.0 * (total.cov_dd_delta as f64) / r_f,
        naive_dd_bias: total.sum_naive_dd.total() / r_f - true_dd_p,
        naive_dd_rmse: (total.sum_naive_dd_err2.total() / r_f).sqrt(),
        mean_iters: (total.sum_iters as f64) / r_f,
    })
}

fn run_mc_estimation_study(
    true_dd_p: f64,
    z_crit: f64,
) -> Result<(Vec<EstimationRow>, EstimationRow)> {
    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (idx, &n) in SAMPLE_SIZES.iter().enumerate() {
        let label = match n {
            21 => "1M (daily)",
            63 => "3M (daily)",
            126 => "6M (daily)",
            252 => "1Y (daily)",
            504 => "2Y (daily)",
            1_008 => "4Y (daily)",
            _ => "daily",
        };
        rows.push(run_single_est_setting(
            label,
            n,
            DAILY_PPY,
            10_000 + (idx as u64) * 1_000,
            true_dd_p,
            z_crit,
        )?);
    }
    let monthly_1y =
        run_single_est_setting("1Y (monthly)", 12, MONTHLY_PPY, 99_000, true_dd_p, z_crit)?;
    Ok((rows, monthly_1y))
}

// ---------------------------------------------------------------------------
// Part I-B: Monte Carlo Finite-Sample Size & Power Study (Two-Sided 5% Wald)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SizePowerRow {
    n_returns: usize,
    sig_reject_pct: [f64; 4],
    dd_p_reject_pct: [f64; 4],
    dd_q_reject_pct: [f64; 4],
}

fn run_rejection_rate_sig(
    n_returns: usize,
    delta_sig: f64,
    z_crit: f64,
    stream_offset: u64,
) -> Result<f64> {
    let sigma_true = BASE_SIGMA_A + delta_sig;
    let cfg = KmvConfig {
        periods_per_year: DAILY_PPY,
        horizon: BASE_HORIZON,
        max_iter: 400,
        small_sample_bias_correction: true,
        variance_kind: VarianceKind::Sample,
        drift_estimator: DriftEstimator::LogReturnIto,
        ..KmvConfig::default()
    };

    let workers = resolve_thread_count(0, N_REPS);
    let chunk_size = N_REPS.div_ceil(workers);

    let worker_res: Vec<Result<usize>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= N_REPS {
                break;
            }
            let end = (start + chunk_size).min(N_REPS);
            handles.push(scope.spawn(move || -> Result<usize> {
                let mut rej = 0usize;
                let mut path = SimulatedPathBuffers::with_returns(n_returns);
                let mut ws = KmvWorkspace::with_capacity(n_returns + 1);
                let mut rng =
                    Xoshiro256PlusPlus::for_stream(BASE_SEED, stream_offset + (w as u64) * 131 + 3);
                for _ in start..end {
                    path.simulate(
                        BASE_V_TERM,
                        sigma_true,
                        BASE_MU_A,
                        BASE_DEBT_FACE,
                        BASE_RATE,
                        BASE_PAYOUT,
                        BASE_HORIZON,
                        n_returns,
                        DAILY_PPY,
                        &mut rng,
                    )?;
                    let est = solve_kmv_window_with_workspace(&path.observations, &cfg, &mut ws)?;
                    if ((est.asset_vol - BASE_SIGMA_A) / est.se_asset_vol).abs() > z_crit {
                        rej += 1;
                    }
                }
                Ok(rej)
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker panic in run_rejection_rate_sig".to_string(),
                })),
            }
        }
        out
    });

    let mut total_rej = 0usize;
    for res in worker_res {
        total_rej += res?;
    }
    Ok(100.0 * (total_rej as f64) / (N_REPS as f64))
}

fn run_rejection_rate_dd(
    n_returns: usize,
    log_v_shock: f64,
    dd_p_null: f64,
    dd_q_null: f64,
    z_crit: f64,
    stream_offset: u64,
) -> Result<(f64, f64)> {
    let v_true = BASE_V_TERM * log_v_shock.exp();
    let dof = (n_returns - 1) as f64;
    let cfg = KmvConfig {
        periods_per_year: DAILY_PPY,
        horizon: BASE_HORIZON,
        max_iter: 400,
        small_sample_bias_correction: false,
        variance_kind: VarianceKind::Sample,
        drift_estimator: DriftEstimator::LogReturnIto,
        ..KmvConfig::default()
    };

    let workers = resolve_thread_count(0, N_REPS);
    let chunk_size = N_REPS.div_ceil(workers);

    let worker_res: Vec<Result<(usize, usize)>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= N_REPS {
                break;
            }
            let end = (start + chunk_size).min(N_REPS);
            handles.push(scope.spawn(move || -> Result<(usize, usize)> {
                let mut rej_p = 0usize;
                let mut rej_q = 0usize;
                let mut path = SimulatedPathBuffers::with_returns(n_returns);
                let mut ws = KmvWorkspace::with_capacity(n_returns + 1);
                let mut rng =
                    Xoshiro256PlusPlus::for_stream(BASE_SEED, stream_offset + (w as u64) * 149 + 7);
                for _ in start..end {
                    path.simulate(
                        v_true,
                        BASE_SIGMA_A,
                        BASE_MU_A,
                        BASE_DEBT_FACE,
                        BASE_RATE,
                        BASE_PAYOUT,
                        BASE_HORIZON,
                        n_returns,
                        DAILY_PPY,
                        &mut rng,
                    )?;
                    let est = solve_kmv_window_with_workspace(&path.observations, &cfg, &mut ws)?;
                    if ((est.dd_p - dd_p_null) / est.se_dd).abs() > z_crit {
                        rej_p += 1;
                    }
                    // Volatility-only Delta-method SE for DD_Q (no physical drift estimation noise)
                    let se_dd_q = ((est.dd_q * est.dd_q) / (2.0 * dof)).sqrt().max(1e-12);
                    if ((est.dd_q - dd_q_null) / se_dd_q).abs() > z_crit {
                        rej_q += 1;
                    }
                }
                Ok((rej_p, rej_q))
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker panic in run_rejection_rate_dd".to_string(),
                })),
            }
        }
        out
    });

    let mut total_p = 0usize;
    let mut total_q = 0usize;
    for res in worker_res {
        let (rp, rq) = res?;
        total_p += rp;
        total_q += rq;
    }
    let r_f = N_REPS as f64;
    Ok((
        100.0 * (total_p as f64) / r_f,
        100.0 * (total_q as f64) / r_f,
    ))
}

fn run_mc_size_power_study(
    dd_p_null: f64,
    dd_q_null: f64,
    z_crit: f64,
) -> Result<Vec<SizePowerRow>> {
    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (i, &n) in SAMPLE_SIZES.iter().enumerate() {
        let mut sig_reject_pct = [0.0; 4];
        let mut dd_p_reject_pct = [0.0; 4];
        let mut dd_q_reject_pct = [0.0; 4];

        for (j, &ds) in SIGMA_SHIFTS.iter().enumerate() {
            let offset = 200_000 + (i as u64) * 10_000 + (j as u64) * 1_000;
            sig_reject_pct[j] = run_rejection_rate_sig(n, ds, z_crit, offset)?;
        }
        for (j, &lv) in LOG_V_SHOCKS.iter().enumerate() {
            let offset = 400_000 + (i as u64) * 10_000 + (j as u64) * 1_000;
            let (rp, rq) = run_rejection_rate_dd(n, lv, dd_p_null, dd_q_null, z_crit, offset)?;
            dd_p_reject_pct[j] = rp;
            dd_q_reject_pct[j] = rq;
        }

        rows.push(SizePowerRow {
            n_returns: n,
            sig_reject_pct,
            dd_p_reject_pct,
            dd_q_reject_pct,
        });
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Part I-C: Leverage-Feedback & Fixed-Point Variance-Inflation (Duan 1994)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct LevAccum {
    sum_sig: KahanSum,
    sum_sig_sq: KahanSum,
    sum_se_oracle: KahanSum,
    sum_se_fp: KahanSum,
    sum_rho: KahanSum,
    sum_iters: usize,
    cov_oracle: usize,
    cov_fp: usize,
    converged: usize,
}

impl LevAccum {
    fn merge(&mut self, other: Self) {
        self.sum_sig.merge(other.sum_sig);
        self.sum_sig_sq.merge(other.sum_sig_sq);
        self.sum_se_oracle.merge(other.sum_se_oracle);
        self.sum_se_fp.merge(other.sum_se_fp);
        self.sum_rho.merge(other.sum_rho);
        self.sum_iters += other.sum_iters;
        self.cov_oracle += other.cov_oracle;
        self.cov_fp += other.cov_fp;
        self.converged += other.converged;
    }
}

#[derive(Debug, Clone)]
struct LeverageFeedbackRow {
    v_term: f64,
    quasi_leverage_pct: f64,
    mean_iters: f64,
    mean_rho: f64,
    sig_sd: f64,
    oracle_se_sd: f64,
    oracle_cov_pct: f64,
    fp_se_sd: f64,
    fp_cov_pct: f64,
    converged: usize,
}

fn run_leverage_feedback_study(z_crit: f64) -> Result<Vec<LeverageFeedbackRow>> {
    let n_returns = 252usize;
    let cfg = KmvConfig {
        periods_per_year: DAILY_PPY,
        horizon: BASE_HORIZON,
        tol: 1e-12,
        inner_tol: 1e-13,
        max_iter: 500,
        small_sample_bias_correction: false,
        variance_kind: VarianceKind::Sample,
        drift_estimator: DriftEstimator::LogReturnIto,
        ..KmvConfig::default()
    };

    let workers = resolve_thread_count(0, N_REPS);
    let chunk_size = N_REPS.div_ceil(workers);
    let mut rows = Vec::with_capacity(LEVERAGE_V_LEVELS.len());

    for (idx, &v_term) in LEVERAGE_V_LEVELS.iter().enumerate() {
        let quasi_lev = 100.0 * (BASE_DEBT_FACE * (-BASE_RATE * BASE_HORIZON).exp())
            / (v_term * (-BASE_PAYOUT * BASE_HORIZON).exp());
        let stream_offset = 700_000 + (idx as u64) * 5_000;

        let worker_res: Vec<Result<LevAccum>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for w in 0..workers {
                let start = w * chunk_size;
                if start >= N_REPS {
                    break;
                }
                let end = (start + chunk_size).min(N_REPS);
                handles.push(scope.spawn(move || -> Result<LevAccum> {
                    let mut acc = LevAccum::default();
                    let mut path = SimulatedPathBuffers::with_returns(n_returns);
                    let mut ws = KmvWorkspace::with_capacity(n_returns + 1);
                    let mut rng = Xoshiro256PlusPlus::for_stream(
                        BASE_SEED,
                        stream_offset + (w as u64) * 163 + 11,
                    );

                    for _ in start..end {
                        path.simulate(
                            v_term,
                            BASE_SIGMA_A,
                            BASE_MU_A,
                            BASE_DEBT_FACE,
                            BASE_RATE,
                            BASE_PAYOUT,
                            BASE_HORIZON,
                            n_returns,
                            DAILY_PPY,
                            &mut rng,
                        )?;
                        let res =
                            solve_kmv_window_with_workspace(&path.observations, &cfg, &mut ws)?;
                        let rho = res.contraction_ratio.unwrap_or(0.0).clamp(0.0, 0.95);
                        let se_fp = res.se_asset_vol / (1.0 - rho);
                        let err = (res.asset_vol - BASE_SIGMA_A).abs();

                        acc.converged += 1;
                        acc.sum_sig.add(res.asset_vol);
                        acc.sum_sig_sq.add(res.asset_vol * res.asset_vol);
                        acc.sum_se_oracle.add(res.se_asset_vol);
                        acc.sum_se_fp.add(se_fp);
                        acc.sum_rho.add(rho);
                        acc.sum_iters += res.iterations;
                        if err <= z_crit * res.se_asset_vol {
                            acc.cov_oracle += 1;
                        }
                        if err <= z_crit * se_fp {
                            acc.cov_fp += 1;
                        }
                    }
                    Ok(acc)
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(r) => out.push(r),
                    Err(_) => out.push(Err(MertonError::Io {
                        message: "worker panic in run_leverage_feedback_study".to_string(),
                    })),
                }
            }
            out
        });

        let mut total = LevAccum::default();
        for res in worker_res {
            total.merge(res?);
        }

        let n_f = total.converged as f64;
        let mean_sig = total.sum_sig.total() / n_f;
        let sd_sig = ((total.sum_sig_sq.total() / n_f - mean_sig * mean_sig) * (n_f / (n_f - 1.0)))
            .max(1e-30)
            .sqrt();

        rows.push(LeverageFeedbackRow {
            v_term,
            quasi_leverage_pct: quasi_lev,
            mean_iters: (total.sum_iters as f64) / n_f,
            mean_rho: total.sum_rho.total() / n_f,
            sig_sd: sd_sig,
            oracle_se_sd: (total.sum_se_oracle.total() / n_f) / sd_sig,
            oracle_cov_pct: 100.0 * (total.cov_oracle as f64) / n_f,
            fp_se_sd: (total.sum_se_fp.total() / n_f) / sd_sig,
            fp_cov_pct: 100.0 * (total.cov_fp as f64) / n_f,
            converged: total.converged,
        });
    }

    Ok(rows)
}

// ---------------------------------------------------------------------------
// Part II-A: SEC EDGAR FSDS (FY 2009-2025) & Policy Counterfactuals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct EdgarResultRow {
    fiscal_year: u32,
    eligible_filers: u64,
    covered_filers: u64,
    median_icr: f64,
    share_below_1_pct: f64,
    v_rep: f64,
    sigma_rep: f64,
    dd_p: f64,
    edf_p: f64,
    merton_spread_bps: f64,
    bc_pd_hit_q: f64,
    leland_opt_lev: f64,
    leland_vb: f64,
    roundtrip_resid: f64,
}

#[derive(Debug, Clone)]
struct PolicyCounterfactualRow {
    fiscal_year: u32,
    regime: &'static str,
    opt_leverage_pct: f64,
    default_boundary: f64,
    opt_spread_bps: f64,
    value_gain_pct: f64,
}

fn run_edgar_policy_study() -> Result<(Vec<EdgarResultRow>, Vec<PolicyCounterfactualRow>, f64)> {
    let f = 100.0;
    let r = 0.04;
    let delta = 0.01;
    let mu = r + 0.04;
    let alpha = 0.35;
    let solver_cfg = MertonSolverConfig {
        residual_tol: 1e-13,
        step_tol: 1e-13,
        max_iter: 64,
        cond_fallback_threshold: 1e12,
    };

    let mut rows = Vec::with_capacity(EDGAR_COHORTS.len());
    let mut max_rt_resid = 0.0_f64;

    for c in &EDGAR_COHORTS {
        let sigma = (0.20 + 0.004 * c.share_below_1_pct).clamp(0.18, 0.55);
        let icr_pos = c.median_interest_coverage.max(0.5);
        let v_rep = f * (1.05 + 0.25 * icr_pos);

        let m = price_merton(&MertonParams {
            asset_value: v_rep,
            asset_vol: sigma,
            debt_face: f,
            maturity: 1.0,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(mu),
        })?;

        let inv = solve_merton_2x2(
            &MertonInverseInput {
                equity_value: m.equity_value,
                equity_vol: m.equity_vol,
                debt_face: f,
                maturity: 1.0,
                risk_free_rate: r,
                payout_yield: delta,
                asset_drift: Some(mu),
            },
            &solver_cfg,
        )?;
        let rt_err = ((inv.asset_value - v_rep).abs() / v_rep)
            .max((inv.asset_vol - sigma).abs() / sigma)
            .max(inv.residual_norm);
        max_rt_resid = max_rt_resid.max(rt_err);

        let bc = price_black_cox(&BlackCoxParams {
            asset_value: v_rep,
            asset_vol: sigma,
            debt_face: f,
            barrier: 0.75 * f,
            barrier_growth: 0.0,
            maturity: 5.0,
            risk_free_rate: r,
            payout_yield: delta,
            bankruptcy_cost: alpha,
            asset_drift: Some(mu),
        })?;

        let lel = optimize_leland_capital(
            v_rep,
            sigma,
            r,
            delta,
            0.21,
            alpha,
            LelandCovenant::Unprotected,
        )?;

        rows.push(EdgarResultRow {
            fiscal_year: c.fiscal_year,
            eligible_filers: c.eligible_filers,
            covered_filers: c.covered_filers,
            median_icr: c.median_interest_coverage,
            share_below_1_pct: c.share_below_1_pct,
            v_rep,
            sigma_rep: sigma,
            dd_p: m.dd_p,
            edf_p: m.edf_p,
            merton_spread_bps: m.credit_spread * 10_000.0,
            bc_pd_hit_q: bc.pd_hit_q,
            leland_opt_lev: lel.optimal_leverage,
            leland_vb: lel.default_boundary,
            roundtrip_resid: rt_err,
        });
    }

    // Policy counterfactuals on 4 landmark cohorts
    let landmark_years = [2010u32, 2014, 2020, 2025];
    let mut counterfactuals = Vec::with_capacity(landmark_years.len() * 5);

    for &yr in &landmark_years {
        let Some(row) = rows.iter().find(|x| x.fiscal_year == yr) else {
            return Err(MertonError::InvalidInput {
                name: "fiscal_year",
                reason: format!("missing landmark year {yr}"),
            });
        };
        let v = row.v_rep;
        let sigma = row.sigma_rep;

        let regimes = [
            (
                "Pre-TCJA ($\\tau=0.35$, Unprot.)",
                0.35,
                LelandCovenant::Unprotected,
            ),
            (
                "Post-TCJA ($\\tau=0.21$, Unprot.)",
                0.21,
                LelandCovenant::Unprotected,
            ),
            (
                "Proposed ($\\tau=0.28$, Unprot.)",
                0.28,
                LelandCovenant::Unprotected,
            ),
            (
                "Post-TCJA ($\\tau=0.21$, Prot. NW)",
                0.21,
                LelandCovenant::ProtectedNetWorth,
            ),
        ];

        for (name, tau, cov) in regimes {
            let opt = optimize_leland_capital(v, sigma, r, delta, tau, alpha, cov)?;
            let (spread_bps, gain_pct) = match opt.valuation {
                Some(val) => (
                    val.credit_spread * 10_000.0,
                    100.0 * (val.firm_value - v) / v,
                ),
                None => (0.0, 0.0),
            };
            counterfactuals.push(PolicyCounterfactualRow {
                fiscal_year: yr,
                regime: name,
                opt_leverage_pct: 100.0 * opt.optimal_leverage,
                default_boundary: opt.default_boundary,
                opt_spread_bps: spread_bps,
                value_gain_pct: gain_pct,
            });
        }

        let lt_opt = optimize_leland_toft_capital(&LelandToftFirm {
            asset_value: v,
            asset_vol: sigma,
            risk_free_rate: r,
            payout_yield: delta,
            maturity: 5.0,
            tax_rate: 0.21,
            bankruptcy_cost: alpha,
        })?;
        counterfactuals.push(PolicyCounterfactualRow {
            fiscal_year: yr,
            regime: "Post-TCJA ($\\tau=0.21$, LT 5Y)",
            opt_leverage_pct: 100.0 * lt_opt.optimal_leverage,
            default_boundary: lt_opt.valuation.default_boundary,
            opt_spread_bps: lt_opt.optimal_spread * 10_000.0,
            value_gain_pct: 100.0 * (lt_opt.valuation.firm_value - v) / v,
        });
    }

    Ok((rows, counterfactuals, max_rt_resid))
}

// ---------------------------------------------------------------------------
// Part II-B: 500-Firm Macroprudential Stress Sweep
// ---------------------------------------------------------------------------

fn build_macro_portfolio(n_firms: usize) -> Result<Vec<FirmStressProfile>> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(20_261_229);
    let mut firms = Vec::with_capacity(n_firms);

    for i in 0..n_firms {
        let debt_face = rng.next_lognormal(5.0, 0.55)?.clamp(50.0, 500.0);
        let buffer = 1.35 + 1.85 * rng.next_f64();
        let asset_value = debt_face * buffer;
        let asset_vol = 0.18 + 0.27 * rng.next_f64();
        let cycle_beta = 0.65 + 0.90 * rng.next_f64();
        let barrier_to_face = 0.65 + 0.20 * rng.next_f64();
        let risk_free_rate = 0.042;
        let coupon = debt_face * (risk_free_rate + 0.015 + 0.03 * rng.next_f64());

        firms.push(FirmStressProfile {
            firm_id: format!("CORP-{i:04}"),
            asset_value,
            asset_vol,
            debt_face,
            maturity: 3.0,
            risk_free_rate,
            payout_yield: 0.015,
            asset_drift: 0.082,
            cycle_beta,
            barrier_to_face,
            barrier_growth: 0.0,
            coupon,
            tax_rate: 0.21,
            bankruptcy_cost: 0.35,
        });
    }
    Ok(firms)
}

fn run_macro_stress_study() -> Result<(
    Vec<ScenarioSummary>,
    Vec<ScenarioSummary>,
    Vec<ScenarioSummary>,
)> {
    let portfolio = build_macro_portfolio(500)?;
    let scenarios = vec![
        StressScenario {
            name: "Baseline".to_string(),
            log_asset_shock: 0.0,
            vol_multiplier: 1.0,
            rate_shift: 0.0,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.0,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "Rate Hike +300bp".to_string(),
            log_asset_shock: -0.08,
            vol_multiplier: 1.15,
            rate_shift: 0.03,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.0,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "Mild Recession".to_string(),
            log_asset_shock: -0.18,
            vol_multiplier: 1.35,
            rate_shift: -0.01,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.05,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "Severe GFC Shock".to_string(),
            log_asset_shock: -0.35,
            vol_multiplier: 1.75,
            rate_shift: -0.02,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.15,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "Stagflation Shock".to_string(),
            log_asset_shock: -0.25,
            vol_multiplier: 1.50,
            rate_shift: 0.025,
            payout_shift: 0.005,
            bankruptcy_cost_shift: 0.10,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
    ];

    let base_cfg = StressSweepConfig {
        num_threads: 0,
        distress_dd_threshold: 1.0,
        distress_pd_threshold: 0.05,
        vasicek_correlation: 0.20,
        tail_confidence: 0.999,
        ..StressSweepConfig::default()
    };

    let merton = run_stress_sweep(
        &portfolio,
        &scenarios,
        &StressSweepConfig {
            model: StressModelKind::Merton,
            ..base_cfg
        },
    )?;
    let black_cox = run_stress_sweep(
        &portfolio,
        &scenarios,
        &StressSweepConfig {
            model: StressModelKind::BlackCox,
            ..base_cfg
        },
    )?;
    let leland = run_stress_sweep(
        &portfolio,
        &scenarios,
        &StressSweepConfig {
            model: StressModelKind::LelandPerpetual,
            ..base_cfg
        },
    )?;

    Ok((merton, black_cox, leland))
}

// ---------------------------------------------------------------------------
// Console & Publication-Ready LaTeX Printers
// ---------------------------------------------------------------------------

struct LatexReport<'a> {
    est_rows: &'a [EstimationRow],
    monthly_1y: &'a EstimationRow,
    lev_rows: &'a [LeverageFeedbackRow],
    power_rows: &'a [SizePowerRow],
    counterfactuals: &'a [PolicyCounterfactualRow],
    merton_stress: &'a [ScenarioSummary],
    bc_stress: &'a [ScenarioSummary],
    leland_stress: &'a [ScenarioSummary],
    true_dd_p: f64,
    true_dd_q: f64,
}

fn print_latex_tables(report: &LatexReport<'_>) {
    let LatexReport {
        est_rows,
        monthly_1y,
        lev_rows,
        power_rows,
        counterfactuals,
        merton_stress,
        bc_stress,
        leland_stress,
        true_dd_p,
        true_dd_q,
    } = *report;
    println!();
    println!("==========================================================================================");
    println!("PUBLICATION-READY LATEX TABLES (copy-pasteable; requires booktabs, threeparttable)");
    println!("==========================================================================================");
    println!();

    // Table 1: Finite-Sample Bias, RMSE, SE/SD, and 95% CI Coverage
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance of KMV, $c_4$-Corrected KMV, and Naive DD ($R = {N_REPS}$ Replications)}}"
    );
    println!(r"\label{{tab:mc_finite_sample}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r" & \multicolumn{{4}}{{c}}{{$\hat{{\sigma}}_A$ (KMV, uncorr.)}} & \multicolumn{{2}}{{c}}{{$\hat{{\sigma}}_A$ ($c_4$-corr.)}} & \multicolumn{{2}}{{c}}{{$\widehat{{\text{{DD}}}}_P$ (KMV)}} & \multicolumn{{2}}{{c}}{{Naive DD}} \\"
    );
    println!(r"\cmidrule(lr){{2-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}\cmidrule(lr){{10-11}}");
    println!(
        r"Window ($n$) & Bias & RMSE & Wald & $\chi^2$ & Bias & RMSE & RMSE & Cov. & Bias & RMSE \\"
    );
    println!(r"\midrule");
    for r in est_rows {
        println!(
            "{} ({}) & {:+.4} & {:.4} & {:.1}\\% & {:.1}\\% & {:+.4} & {:.4} & {:.4} & {:.1}\\% & {:+.4} & {:.4} \\\\",
            r.label,
            r.n_returns,
            r.sig_bias,
            r.sig_rmse,
            r.sig_cov_wald,
            r.sig_cov_chi2,
            r.sig_c4_bias,
            r.sig_c4_rmse,
            r.dd_rmse,
            r.dd_cov_delta,
            r.naive_dd_bias,
            r.naive_dd_rmse
        );
    }
    println!(r"\midrule");
    println!(
        "{} ({}) & {:+.4} & {:.4} & {:.1}\\% & {:.1}\\% & {:+.4} & {:.4} & {:.4} & {:.1}\\% & {:+.4} & {:.4} \\\\",
        monthly_1y.label,
        monthly_1y.n_returns,
        monthly_1y.sig_bias,
        monthly_1y.sig_rmse,
        monthly_1y.sig_cov_wald,
        monthly_1y.sig_cov_chi2,
        monthly_1y.sig_c4_bias,
        monthly_1y.sig_c4_rmse,
        monthly_1y.dd_rmse,
        monthly_1y.dd_cov_delta,
        monthly_1y.naive_dd_bias,
        monthly_1y.naive_dd_rmse
    );
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Backward-anchored GBM paths ending at $V^*={BASE_V_TERM:.0}$, $F={BASE_DEBT_FACE:.0}$, $\sigma_A={BASE_SIGMA_A:.2}$, $\mu_A={BASE_MU_A:.2}$, $r={BASE_RATE:.2}$, $\delta={BASE_PAYOUT:.2}$, $T={BASE_HORIZON:.1}$ (true $\text{{DD}}_P={true_dd_p:.4}$, $\text{{DD}}_Q={true_dd_q:.4}$). Wald and $\chi^2$ columns report empirical 95\% CI coverage rates for $\sigma_A$; Cov.\ reports 95\% Delta-method CI coverage for $\text{{DD}}_P$. Comparing \texttt{{1Y (monthly)}} ($n=12$) against \texttt{{1Y (daily)}} ($n=252$) illustrates Merton's (1980) drift-uncertainty floor on $\text{{DD}}_P$. At higher leverage ($n=252$, $R={N_REPS}$), Duan (1994) fixed-point feedback inflates empirical $\operatorname{{SD}}(\hat{{\sigma}}_A)$: quasi-lev.\ {q0:.1}\% ($\rho={r0:.3}$, oracle cov.\ {oc0:.1}\%, $(1-\rho)^{{-1}}$-adj.\ cov.\ {fc0:.1}\%) vs.\ {q3:.1}\% ($\rho={r3:.3}$, oracle cov.\ {oc3:.1}\%, $(1-\rho)^{{-1}}$-adj.\ cov.\ {fc3:.1}\%).",
        q0 = lev_rows[0].quasi_leverage_pct,
        r0 = lev_rows[0].mean_rho,
        oc0 = lev_rows[0].oracle_cov_pct,
        fc0 = lev_rows[0].fp_cov_pct,
        q3 = lev_rows[3].quasi_leverage_pct,
        r3 = lev_rows[3].mean_rho,
        oc3 = lev_rows[3].oracle_cov_pct,
        fc3 = lev_rows[3].fp_cov_pct,
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();

    // Table 2: Size and Power of Two-Sided 5% Wald Tests
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Empirical Size ($\Delta=0$) and Power (\%) of Two-Sided 5\% Wald Tests ($R = {N_REPS}$ Replications)}}"
    );
    println!(r"\label{{tab:mc_size_power}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{r|rrrr|rrrr|rrrr}}");
    println!(r"\toprule");
    println!(
        r" & \multicolumn{{4}}{{c|}}{{$H_0:\sigma_A=0.25$ ($\Delta\sigma_A$)}} & \multicolumn{{4}}{{c|}}{{$H_0:\text{{DD}}_P=\text{{DD}}_{{P,0}}$ ($\Delta\ln V$)}} & \multicolumn{{4}}{{c}}{{$H_0:\text{{DD}}_Q=\text{{DD}}_{{Q,0}}$ ($\Delta\ln V$)}} \\"
    );
    println!(
        r"$n$ & $0.00$ & $+0.02$ & $+0.05$ & $+0.10$ & $0.00$ & $-0.15$ & $-0.30$ & $-0.45$ & $0.00$ & $-0.15$ & $-0.30$ & $-0.45$ \\"
    );
    println!(r"\midrule");
    for r in power_rows {
        println!(
            "{} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} \\\\",
            r.n_returns,
            r.sig_reject_pct[0], r.sig_reject_pct[1], r.sig_reject_pct[2], r.sig_reject_pct[3],
            r.dd_p_reject_pct[0], r.dd_p_reject_pct[1], r.dd_p_reject_pct[2], r.dd_p_reject_pct[3],
            r.dd_q_reject_pct[0], r.dd_q_reject_pct[1], r.dd_q_reject_pct[2], r.dd_q_reject_pct[3]
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} All tests reject when $|t|>z_{{0.975}}=1.9600$. Asset volatility tests use $c_4(n)$-corrected KMV with $\operatorname{{SE}}(\hat{{\sigma}}_A)=\hat{{\sigma}}_A/\sqrt{{2(n-1)}}$. Solvency shock tests use $V_{{\text{{alt}}}}={BASE_V_TERM:.0}\,e^{{\Delta\ln V}}$; $\text{{DD}}_P$ uses the full Delta-method SE (including physical drift uncertainty $\sqrt{{T/(n/252)}}$), whereas $\text{{DD}}_Q$ replaces $\mu_A$ with known $r$ and drops the drift variance term."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();

    // Table 3: SEC EDGAR TCJA & Covenant Policy Counterfactuals
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Corporate Tax-Rate, Covenant, and Debt-Maturity Counterfactuals on SEC EDGAR Cohorts}}"
    );
    println!(r"\label{{tab:edgar_policy}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{rlrrrr}}");
    println!(r"\toprule");
    println!(
        r"FY & Policy / Contract Regime & $L^*$ (\%) & $V_B^*$ & $s^*$ (bps) & $(v^*-V)/V$ (\%) \\"
    );
    println!(r"\midrule");
    let mut prev_yr = 0u32;
    for r in counterfactuals {
        if prev_yr != 0 && prev_yr != r.fiscal_year {
            println!(r"\midrule");
        }
        prev_yr = r.fiscal_year;
        println!(
            "{} & {} & {:.2} & {:.2} & {:.1} & {:.2} \\\\",
            r.fiscal_year,
            r.regime,
            r.opt_leverage_pct,
            r.default_boundary,
            r.opt_spread_bps,
            r.value_gain_pct
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Calibrated to U.S.\ SEC EDGAR FSDS annual cohorts ($F=100$, $r=0.04$, $\delta=0.01$, $\alpha=0.35$). Leland (1994) perpetual unprotected and protected net-worth covenants ($V_B=C/r$) are compared against Leland--Toft (1996) 5-year stationary rollover debt at $\tau=0.21$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();

    // Table 4: Macroprudential Stress Sweep Comparison
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{500-Firm Macroprudential Stress Sweep: Merton (1974), Black--Cox (1976), and Leland (1994)}}"
    );
    println!(r"\label{{tab:macro_stress}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{llrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"Scenario & Model & Mean DD & DW-EDF (\%) & DW-Spr.\ (bp) & DaR (\%) & EL (\$M) & VaR$_{{99.9}}$ / ES (\$M) \\"
    );
    println!(r"\midrule");
    for i in 0..merton_stress.len() {
        let triples = [
            ("Merton", &merton_stress[i]),
            ("Black--Cox", &bc_stress[i]),
            ("Leland", &leland_stress[i]),
        ];
        for (m_name, s) in triples {
            println!(
                "{} & {} & {:.2} & {:.2} & {:.1} & {:.1} & {:.0} & {:.0} / {:.0} \\\\",
                s.scenario_name,
                m_name,
                s.mean_dd,
                100.0 * s.debt_weighted_edf,
                10_000.0 * s.debt_weighted_spread,
                100.0 * s.debt_at_risk_dd_share,
                s.expected_loss / 1.0,
                s.vasicek_credit_var / 1.0,
                s.vasicek_expected_shortfall / 1.0
            );
        }
        if i + 1 < merton_stress.len() {
            println!(r"\midrule");
        }
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Deterministic 500-firm corporate cross-section ($T=3$\,yr, $r=4.2\%$, $\delta=1.5\%$, $\tau=21\%$, $\alpha=35\%$). DaR = share of debt face value with $\text{{DD}}<1.0$. Vasicek (2002) portfolio tail losses assume asset correlation $\rho=0.20$ and confidence $q=99.9\%$, integrated via 32-point Gauss--Legendre quadrature."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
}

// ---------------------------------------------------------------------------
// Entry Point
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let t_start = Instant::now();
    let z_crit = norm_inv_cdf(0.975)?;

    let true_val = price_merton(&MertonParams {
        asset_value: BASE_V_TERM,
        asset_vol: BASE_SIGMA_A,
        debt_face: BASE_DEBT_FACE,
        maturity: BASE_HORIZON,
        risk_free_rate: BASE_RATE,
        payout_yield: BASE_PAYOUT,
        asset_drift: Some(BASE_MU_A),
    })?;

    println!("==========================================================================================");
    println!("merton-rs: Worked PhD Empirical Replication & Monte Carlo Power Study");
    println!("==========================================================================================");
    println!(
        "Baseline DGP: V*={BASE_V_TERM:.1}, F={BASE_DEBT_FACE:.1}, sigma_A={BASE_SIGMA_A:.2}, mu_A={BASE_MU_A:.2}, r={BASE_RATE:.2}, delta={BASE_PAYOUT:.2}, T={BASE_HORIZON:.1}"
    );
    println!(
        "Ground Truth: E={:.4}, sigma_E={:.4}, DD_P={:.4}, EDF_P={:.6}, DD_Q={:.4}, PD_Q={:.6}",
        true_val.equity_value,
        true_val.equity_vol,
        true_val.dd_p,
        true_val.edf_p,
        true_val.dd_q,
        true_val.pd_q
    );
    println!(
        "Monte Carlo : R={N_REPS} replications/cell, z_0.975={z_crit:.6}, seed=0x{BASE_SEED:016X}, threads={}",
        resolve_thread_count(0, N_REPS)
    );
    println!();

    // Part I-A
    let t_ia = Instant::now();
    let (est_rows, monthly_1y) = run_mc_estimation_study(true_val.dd_p, z_crit)?;
    let ia_ms = t_ia.elapsed().as_secs_f64() * 1e3;

    println!(
        "--- Part I-A: Finite-Sample Bias, RMSE, SE/SD, and 95% CI Coverage ({ia_ms:.1} ms) ---"
    );
    println!(
        "{:<13} {:>5} {:>7} {:>8} {:>7} {:>6} {:>6} {:>6} {:>8} {:>8} {:>7} {:>6} {:>6} {:>8} {:>7} {:>5}",
        "Window", "n", "c4(n)", "sigBias", "sigRMSE", "SE/SD", "Wald%", "Chi2%",
        "c4Bias", "ddBias", "ddRMSE", "dSE/SD", "dCov%", "nDDBias", "nDDRMSE", "iter"
    );
    for r in est_rows.iter().chain(std::iter::once(&monthly_1y)) {
        println!(
            "{:<13} {:>5} {:>7.5} {:>+8.5} {:>7.5} {:>6.3} {:>6.1} {:>6.1} {:>+8.5} {:>+8.4} {:>7.4} {:>6.3} {:>6.1} {:>+8.4} {:>7.4} {:>5.2}",
            r.label, r.n_returns, r.c4, r.sig_bias, r.sig_rmse, r.sig_se_sd_ratio,
            r.sig_cov_wald, r.sig_cov_chi2, r.sig_c4_bias, r.dd_bias, r.dd_rmse, r.dd_se_sd_ratio,
            r.dd_cov_delta, r.naive_dd_bias, r.naive_dd_rmse, r.mean_iters
        );
    }
    if let Some(daily_1y) = est_rows.iter().find(|r| r.n_returns == 252) {
        println!(
            "Infill Check (span={:.1} yr): monthly n=12 -> daily n=252 cuts sigma_A RMSE {:.4} -> {:.4} ({:.2}x),",
            daily_1y.span_years,
            monthly_1y.sig_rmse,
            daily_1y.sig_rmse,
            monthly_1y.sig_rmse / daily_1y.sig_rmse
        );
        println!(
            "  while DD_P RMSE remains near the Merton (1980) drift floor sqrt(T/span)=1.00: {:.4} -> {:.4}.",
            monthly_1y.dd_rmse, daily_1y.dd_rmse
        );
    }
    println!();

    // Part I-B
    let t_ib = Instant::now();
    let power_rows = run_mc_size_power_study(true_val.dd_p, true_val.dd_q, z_crit)?;
    let ib_ms = t_ib.elapsed().as_secs_f64() * 1e3;

    println!("--- Part I-B: Empirical Size & Power (Two-Sided alpha = 5%, {ib_ms:.1} ms) ---");
    println!(
        "{:>5} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6}",
        "n",
        "s+0.00",
        "s+0.02",
        "s+0.05",
        "s+0.10",
        "P:0.00",
        "P:-.15",
        "P:-.30",
        "P:-.45",
        "Q:0.00",
        "Q:-.15",
        "Q:-.30",
        "Q:-.45"
    );
    for r in &power_rows {
        println!(
            "{:>5} | {:>6.1} {:>6.1} {:>6.1} {:>6.1} | {:>6.1} {:>6.1} {:>6.1} {:>6.1} | {:>6.1} {:>6.1} {:>6.1} {:>6.1}",
            r.n_returns,
            r.sig_reject_pct[0], r.sig_reject_pct[1], r.sig_reject_pct[2], r.sig_reject_pct[3],
            r.dd_p_reject_pct[0], r.dd_p_reject_pct[1], r.dd_p_reject_pct[2], r.dd_p_reject_pct[3],
            r.dd_q_reject_pct[0], r.dd_q_reject_pct[1], r.dd_q_reject_pct[2], r.dd_q_reject_pct[3]
        );
    }
    println!();

    // Part I-C: Leverage-Feedback & Fixed-Point Variance-Inflation Diagnostic (Duan 1994)
    let t_ic = Instant::now();
    let lev_rows = run_leverage_feedback_study(z_crit)?;
    let ic_ms = t_ic.elapsed().as_secs_f64() * 1e3;

    println!(
        "--- Part I-C: Leverage-Feedback & Fixed-Point Variance Inflation (n=252, {ic_ms:.1} ms) ---"
    );
    println!(
        "{:>6} {:>8} {:>6} {:>7} {:>8} {:>9} {:>9} {:>9} {:>9} {:>6}",
        "V*",
        "QLev%",
        "Iter",
        "rho",
        "SD(sig)",
        "OracSE/SD",
        "OracCov%",
        "FP_SE/SD",
        "FP_Cov%",
        "Conv"
    );
    for r in &lev_rows {
        println!(
            "{:>6.1} {:>8.2} {:>6.2} {:>7.4} {:>8.5} {:>9.3} {:>9.1} {:>9.3} {:>9.1} {:>6}",
            r.v_term,
            r.quasi_leverage_pct,
            r.mean_iters,
            r.mean_rho,
            r.sig_sd,
            r.oracle_se_sd,
            r.oracle_cov_pct,
            r.fp_se_sd,
            r.fp_cov_pct,
            r.converged
        );
    }
    println!();

    // Part II-A
    let t_iia = Instant::now();
    let (edgar_rows, counterfactuals, max_rt_resid) = run_edgar_policy_study()?;
    let iia_ms = t_iia.elapsed().as_secs_f64() * 1e3;

    println!(
        "--- Part II-A: SEC EDGAR FSDS (FY 2009-2025) Calibration ({iia_ms:.2} ms, max 2x2 RT resid = {max_rt_resid:.3e}) ---"
    );
    println!(
        "{:>4} {:>12} {:>7} {:>8} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>9}",
        "FY",
        "Cov/Elig",
        "MedICR",
        "ICR<1%",
        "DD_P",
        "EDF_P%",
        "Spr(bps)",
        "BC_PD_Q",
        "Lel_L*",
        "Lel_VB*",
        "RT_resid"
    );
    for r in &edgar_rows {
        let cov_elig = format!("{}/{}", r.covered_filers, r.eligible_filers);
        println!(
            "{:>4} {:>12} {:>7.2} {:>8.2} {:>8.4} {:>8.4} {:>10.2} {:>8.4} {:>8.4} {:>8.2} {:>9.2e}",
            r.fiscal_year,
            cov_elig,
            r.median_icr,
            r.share_below_1_pct,
            r.dd_p,
            100.0 * r.edf_p,
            r.merton_spread_bps,
            r.bc_pd_hit_q,
            r.leland_opt_lev,
            r.leland_vb,
            r.roundtrip_resid
        );
    }
    println!();
    println!(
        "Policy Counterfactuals (TCJA Tax Rate, Protected Net-Worth Covenant, Leland-Toft 5Y):"
    );
    println!(
        "{:>4}  {:<35} {:>8} {:>8} {:>10} {:>9}",
        "FY", "Regime", "L*(%)", "VB*", "s*(bps)", "Gain(%)"
    );
    for r in &counterfactuals {
        println!(
            "{:>4}  {:<35} {:>8.2} {:>8.2} {:>10.2} {:>9.2}",
            r.fiscal_year,
            r.regime.replace('$', "").replace("\\tau=", "tau="),
            r.opt_leverage_pct,
            r.default_boundary,
            r.opt_spread_bps,
            r.value_gain_pct
        );
    }
    println!();

    // Part II-B
    let t_iib = Instant::now();
    let (merton_stress, bc_stress, leland_stress) = run_macro_stress_study()?;
    let iib_ms = t_iib.elapsed().as_secs_f64() * 1e3;

    println!("--- Part II-B: 500-Firm Macroprudential Stress Sweep ({iib_ms:.2} ms) ---");
    println!(
        "{:<18} {:<10} {:>7} {:>8} {:>9} {:>7} {:>8} {:>10} {:>10}",
        "Scenario", "Model", "MeanDD", "DW-EDF%", "DW-SprBP", "DaR%", "EL($M)", "VaR99.9", "ES99.9"
    );
    for i in 0..merton_stress.len() {
        for (m_name, s) in [
            ("Merton", &merton_stress[i]),
            ("Black-Cox", &bc_stress[i]),
            ("Leland", &leland_stress[i]),
        ] {
            println!(
                "{:<18} {:<10} {:>7.2} {:>8.2} {:>9.1} {:>7.1} {:>8.0} {:>10.0} {:>10.0}",
                s.scenario_name,
                m_name,
                s.mean_dd,
                100.0 * s.debt_weighted_edf,
                10_000.0 * s.debt_weighted_spread,
                100.0 * s.debt_at_risk_dd_share,
                s.expected_loss,
                s.vasicek_credit_var,
                s.vasicek_expected_shortfall
            );
        }
    }

    print_latex_tables(&LatexReport {
        est_rows: &est_rows,
        monthly_1y: &monthly_1y,
        lev_rows: &lev_rows,
        power_rows: &power_rows,
        counterfactuals: &counterfactuals,
        merton_stress: &merton_stress,
        bc_stress: &bc_stress,
        leland_stress: &leland_stress,
        true_dd_p: true_val.dd_p,
        true_dd_q: true_val.dd_q,
    });

    let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
    println!();
    println!("DONE: completed full PhD replication & Monte Carlo power study in {total_ms:.1} ms.");
    Ok(())
}
