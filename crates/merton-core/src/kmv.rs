//! Bharath & Shumway (2008) / Moody's KMV iterative asset-value and asset-volatility solver
//! across firm-month panels, plus the Bharath–Shumway naive DD estimator.
//!
//! References:
//! - Bharath, S. T., & Shumway, T. (2008), *Review of Financial Studies*, 21(3), 1339–1369.
//! - Vassalou, M., & Xing, Y. (2004), *Journal of Finance*, 59(2), 831–868.
//! - Crosbie, P., & Bohn, J. (2003), Moody's KMV Technical Document.
//!
//! Mathematical derivation: `docs/MATH_SPEC.md`, Section 3.

use std::thread;

use crate::error::{require_finite, require_non_negative, require_positive, MertonError, Result};
use crate::math::{
    c4_bias_correction, mean_variance_4x, norm_sf_fast, resolve_thread_count, KahanSum,
    VarianceKind,
};
use crate::merton::invert_asset_value_1d_precomp;

/// Physical asset drift estimator used to compute KMV distance-to-default and EDF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftEstimator {
    /// Exact GBM log-return MLE with Itô correction: `mu = nu + delta + 0.5 * sigma_A^2`.
    LogReturnIto,
    /// Annualized arithmetic mean of simple implied asset returns (Vassalou–Xing 2004).
    ArithmeticMean,
    /// `max(mu_LogReturnIto, r)` to prevent negative historical drifts in booms/busts.
    FloorAtRiskFree,
    /// Risk-neutral measure `mu = r`.
    RiskFree,
}

/// Configuration for the iterative KMV / Bharath–Shumway solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmvConfig {
    /// Observations per year (`252.0` for daily windows, `12.0` for monthly windows).
    pub periods_per_year: f64,
    /// Default forecasting horizon `T` in years (standard `1.0`).
    pub horizon: f64,
    /// Weight on long-term debt in default point `F = STD + ltd_weight * LTD` (standard `0.5`).
    pub ltd_weight: f64,
    /// Outer fixed-point convergence tolerance `|sigma_A^{(k+1)} - sigma_A^{(k)}| < tol`.
    pub tol: f64,
    /// Inner 1D Black–Scholes inversion tolerance.
    pub inner_tol: f64,
    /// Maximum outer fixed-point iterations.
    pub max_iter: usize,
    /// Variance degrees-of-freedom convention (`Sample` = `n - 1`, `Mle` = `n`).
    pub variance_kind: VarianceKind,
    /// Physical drift estimator for `DD_P` and `EDF_P`.
    pub drift_estimator: DriftEstimator,
    /// Whether to apply small-sample `c4(n)` unbiasedness correction to `sigma_A`.
    pub small_sample_bias_correction: bool,
}

impl Default for KmvConfig {
    fn default() -> Self {
        Self {
            periods_per_year: 252.0,
            horizon: 1.0,
            ltd_weight: 0.5,
            tol: 1e-12,
            inner_tol: 1e-13,
            max_iter: 200,
            variance_kind: VarianceKind::Sample,
            drift_estimator: DriftEstimator::LogReturnIto,
            small_sample_bias_correction: false,
        }
    }
}

impl KmvConfig {
    /// Validates configuration parameters.
    pub fn validate(&self) -> Result<()> {
        require_positive("periods_per_year", self.periods_per_year)?;
        require_positive("horizon", self.horizon)?;
        require_non_negative("ltd_weight", self.ltd_weight)?;
        require_positive("tol", self.tol)?;
        require_positive("inner_tol", self.inner_tol)?;
        if self.max_iter == 0 {
            return Err(MertonError::InvalidInput {
                name: "max_iter",
                reason: "must be >= 1".to_string(),
            });
        }
        Ok(())
    }
}

/// Single observation inside a firm's trailing KMV estimation window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmvObservation {
    /// Observed market equity value `E_j > 0`.
    pub equity: f64,
    /// Default point / debt face value `F_j > 0`.
    pub debt_face: f64,
    /// Continuously compounded risk-free rate `r_j`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta_j >= 0`.
    pub payout_yield: f64,
}

impl KmvObservation {
    /// Validates domain constraints on a single window observation.
    pub fn validate(&self) -> Result<()> {
        require_positive("equity", self.equity)?;
        require_positive("debt_face", self.debt_face)?;
        require_finite("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        Ok(())
    }
}

/// Internal precomputed series and window scratch buffers for [`KmvWorkspace`].
#[derive(Debug, Clone, Default)]
struct KmvInnerScratch {
    r_minus_delta: Vec<f64>,
    disc_d: Vec<f64>,
    disc_r: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    scale_tol: Vec<f64>,
    asset_path: Vec<f64>,
    ln_asset_path: Vec<f64>,
    log_returns: Vec<f64>,
    eq_log_returns: Vec<f64>,
}

impl KmvInnerScratch {
    const fn new() -> Self {
        Self {
            r_minus_delta: Vec::new(),
            disc_d: Vec::new(),
            disc_r: Vec::new(),
            lo: Vec::new(),
            hi: Vec::new(),
            scale_tol: Vec::new(),
            asset_path: Vec::new(),
            ln_asset_path: Vec::new(),
            log_returns: Vec::new(),
            eq_log_returns: Vec::new(),
        }
    }

    fn with_capacity(cap: usize) -> Self {
        Self {
            r_minus_delta: Vec::with_capacity(cap),
            disc_d: Vec::with_capacity(cap),
            disc_r: Vec::with_capacity(cap),
            lo: Vec::with_capacity(cap),
            hi: Vec::with_capacity(cap),
            scale_tol: Vec::with_capacity(cap),
            asset_path: Vec::with_capacity(cap),
            ln_asset_path: Vec::with_capacity(cap),
            log_returns: Vec::with_capacity(cap),
            eq_log_returns: Vec::with_capacity(cap),
        }
    }

    fn prepare_series_len(&mut self, n: usize) {
        self.r_minus_delta.resize(n, 0.0);
        self.disc_d.resize(n, 0.0);
        self.disc_r.resize(n, 0.0);
        self.lo.resize(n, 0.0);
        self.hi.resize(n, 0.0);
        self.scale_tol.resize(n, 0.0);
        self.eq_log_returns.resize(n.saturating_sub(1), 0.0);
    }

    fn prepare_window_len(&mut self, m: usize) {
        self.asset_path.resize(m, 0.0);
        self.ln_asset_path.resize(m, 0.0);
        self.log_returns.resize(m.saturating_sub(1), 0.0);
    }
}

/// Reusable contiguous flat `Vec<f64>` workspace eliminating heap allocations inside KMV loops.
#[derive(Debug, Clone, Default)]
pub struct KmvWorkspace {
    inner: KmvInnerScratch,
    eq_scratch: Vec<f64>,
    f_scratch: Vec<f64>,
    r_scratch: Vec<f64>,
    d_scratch: Vec<f64>,
}

impl KmvWorkspace {
    /// Creates an empty KMV workspace.
    pub const fn new() -> Self {
        Self {
            inner: KmvInnerScratch::new(),
            eq_scratch: Vec::new(),
            f_scratch: Vec::new(),
            r_scratch: Vec::new(),
            d_scratch: Vec::new(),
        }
    }

    /// Creates a KMV workspace pre-allocated for series length `cap`.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            inner: KmvInnerScratch::with_capacity(cap),
            eq_scratch: Vec::with_capacity(cap),
            f_scratch: Vec::with_capacity(cap),
            r_scratch: Vec::with_capacity(cap),
            d_scratch: Vec::with_capacity(cap),
        }
    }

    fn prepare_input_scratch(&mut self, n: usize) {
        self.eq_scratch.resize(n, 0.0);
        self.f_scratch.resize(n, 0.0);
        self.r_scratch.resize(n, 0.0);
        self.d_scratch.resize(n, 0.0);
        self.inner.prepare_series_len(n);
    }
}

/// Converged result of the KMV / Bharath–Shumway iterative solver for one firm window.
#[derive(Debug, Clone, PartialEq)]
pub struct KmvWindowResult {
    /// Terminal implied firm asset value `V_{M-1}^*`.
    pub asset_value: f64,
    /// Converged annualized asset volatility `sigma_A^*`.
    pub asset_vol: f64,
    /// Estimated physical expected asset return `mu_A`.
    pub asset_drift: f64,
    /// Annualized equity volatility `sigma_E` computed from the input equity window.
    pub equity_vol: f64,
    /// Physical distance-to-default `DD_P`.
    pub dd_p: f64,
    /// Physical expected default frequency `EDF_P = Phi(-DD_P)`.
    pub edf_p: f64,
    /// Risk-neutral distance-to-default `DD_Q`.
    pub dd_q: f64,
    /// Risk-neutral default probability `PD_Q = Phi(-DD_Q)`.
    pub pd_q: f64,
    /// Finite-sample standard error of `sigma_A` (`sigma_A / sqrt(2 * (n - 1))`).
    pub se_asset_vol: f64,
    /// First-order Delta-method standard error of `DD_P`.
    pub se_dd: f64,
    /// Number of outer fixed-point iterations executed.
    pub iterations: usize,
    /// Final outer step `|sigma_A^{(k)} - sigma_A^{(k-1)}|`.
    pub final_delta: f64,
    /// Empirical contraction ratio of the last two outer steps (if `iterations >= 2`).
    pub contraction_ratio: Option<f64>,
    /// Full implied asset-value path `{V_j^*}` across the estimation window.
    pub asset_path: Vec<f64>,
}

/// Stack-allocated scalar KMV window output (no `asset_path` heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
struct KmvScalarOutput {
    asset_value: f64,
    asset_vol: f64,
    asset_drift: f64,
    equity_vol: f64,
    dd_p: f64,
    edf_p: f64,
    dd_q: f64,
    pd_q: f64,
    se_asset_vol: f64,
    se_dd: f64,
    iterations: usize,
    final_delta: f64,
    contraction_ratio: Option<f64>,
}

/// Input parameters for the Bharath & Shumway (2008, RFS) closed-form naive DD estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaiveDdInput {
    /// Market value of equity `E > 0`.
    pub equity: f64,
    /// Annualized equity volatility `sigma_E > 0`.
    pub equity_vol: f64,
    /// Debt face value / default point `F > 0`.
    pub debt_face: f64,
    /// Prior-year equity return (or risk-free rate fallback) `mu_naive`.
    pub trailing_equity_return: f64,
    /// Forecasting horizon `T > 0` (years).
    pub maturity: f64,
}

impl NaiveDdInput {
    /// Validates domain constraints on naive DD inputs.
    pub fn validate(&self) -> Result<()> {
        require_positive("equity", self.equity)?;
        require_positive("equity_vol", self.equity_vol)?;
        require_positive("debt_face", self.debt_face)?;
        require_finite("trailing_equity_return", self.trailing_equity_return)?;
        require_positive("maturity", self.maturity)?;
        Ok(())
    }
}

/// Output of the Bharath & Shumway (2008) closed-form naive DD estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaiveDdResult {
    /// Naive total asset value `E + F`.
    pub naive_asset_value: f64,
    /// Naive debt volatility `0.05 + 0.25 * sigma_E`.
    pub naive_debt_vol: f64,
    /// Naive asset volatility `w_E * sigma_E + w_D * naive_debt_vol`.
    pub naive_asset_vol: f64,
    /// Naive distance-to-default.
    pub naive_dd: f64,
    /// Naive expected default frequency `Phi(-naive_dd)`.
    pub naive_edf: f64,
}

/// Time series of observations for a single firm in a multi-firm panel.
#[derive(Debug, Clone, PartialEq)]
pub struct FirmSeries {
    /// Firm identifier.
    pub firm_id: String,
    /// Ordered period labels corresponding to `observations`.
    pub periods: Vec<String>,
    /// Chronologically ordered firm observations.
    pub observations: Vec<KmvObservation>,
}

/// Single firm-month panel estimation output record.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelKmvRow {
    /// Firm identifier.
    pub firm_id: String,
    /// Evaluation period label.
    pub period: String,
    /// Terminal implied asset value `V*`.
    pub asset_value: f64,
    /// Converged annualized asset volatility `sigma_A*`.
    pub asset_vol: f64,
    /// Estimated physical asset drift `mu_A`.
    pub asset_drift: f64,
    /// Physical distance-to-default `DD_P`.
    pub dd_p: f64,
    /// Physical expected default frequency `EDF_P`.
    pub edf_p: f64,
    /// Risk-neutral distance-to-default `DD_Q`.
    pub dd_q: f64,
    /// Risk-neutral default probability `PD_Q`.
    pub pd_q: f64,
    /// Bharath–Shumway naive DD evaluated on the same window.
    pub naive_dd: f64,
    /// Bharath–Shumway naive EDF evaluated on the same window.
    pub naive_edf: f64,
    /// Outer KMV iterations executed.
    pub iterations: usize,
}

/// Contiguous Structure-of-Arrays (SoA) multi-firm panel for high-throughput scale KMV solves.
///
/// Firm `f` occupies the contiguous slice `firm_offsets[f]..firm_offsets[f + 1]` in every
/// numeric column. Zero per-row heap allocations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatKmvPanel {
    /// Unique firm identifiers (`len == num_firms`).
    pub firm_ids: Vec<String>,
    /// CSR-style prefix offsets (`len == num_firms + 1`, last element == total rows).
    pub firm_offsets: Vec<usize>,
    /// Market equity values `E > 0`.
    pub equity: Vec<f64>,
    /// Debt default points `F > 0`.
    pub debt_face: Vec<f64>,
    /// Continuously compounded risk-free rates `r`.
    pub risk_free_rate: Vec<f64>,
    /// Continuous firm payout yields `delta >= 0`.
    pub payout_yield: Vec<f64>,
}

impl FlatKmvPanel {
    /// Number of firms in the flat panel.
    #[inline]
    pub fn num_firms(&self) -> usize {
        self.firm_ids.len()
    }

    /// Total number of firm-period observations in the flat panel.
    #[inline]
    pub fn total_observations(&self) -> usize {
        self.equity.len()
    }

    /// Validates CSR offset monotonicity and domain constraints across all observations.
    pub fn validate(&self) -> Result<()> {
        let n_firms = self.firm_ids.len();
        let n_obs = self.equity.len();
        if self.firm_offsets.len() != n_firms + 1 {
            return Err(MertonError::DimensionMismatch {
                expected: format!("firm_offsets length {}", n_firms + 1),
                actual: format!("firm_offsets length {}", self.firm_offsets.len()),
            });
        }
        if self.debt_face.len() != n_obs
            || self.risk_free_rate.len() != n_obs
            || self.payout_yield.len() != n_obs
        {
            return Err(MertonError::DimensionMismatch {
                expected: format!("all flat KMV columns of length {n_obs}"),
                actual: format!(
                    "debt_face={}, risk_free_rate={}, payout_yield={}",
                    self.debt_face.len(),
                    self.risk_free_rate.len(),
                    self.payout_yield.len()
                ),
            });
        }
        if self.firm_offsets[0] != 0 || self.firm_offsets[n_firms] != n_obs {
            return Err(MertonError::InvalidInput {
                name: "firm_offsets",
                reason: format!(
                    "firm_offsets must start at 0 and end at {n_obs}, got [{}, .., {}]",
                    self.firm_offsets[0], self.firm_offsets[n_firms]
                ),
            });
        }
        for w in self.firm_offsets.windows(2) {
            if w[1] < w[0] {
                return Err(MertonError::InvalidInput {
                    name: "firm_offsets",
                    reason: "firm_offsets must be non-decreasing".to_string(),
                });
            }
        }
        for i in 0..n_obs {
            require_positive("equity", self.equity[i])?;
            require_positive("debt_face", self.debt_face[i])?;
            require_finite("risk_free_rate", self.risk_free_rate[i])?;
            require_non_negative("payout_yield", self.payout_yield[i])?;
        }
        Ok(())
    }
}

/// Contiguous Structure-of-Arrays (SoA) output from [`solve_kmv_panel_flat_parallel`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatKmvPanelOutput {
    /// Index of the firm in `FlatKmvPanel::firm_ids`.
    pub firm_index: Vec<usize>,
    /// Index of the terminal observation in the flat panel columns.
    pub obs_index: Vec<usize>,
    /// Terminal implied firm asset values `V*`.
    pub asset_value: Vec<f64>,
    /// Converged annualized asset volatilities `sigma_A*`.
    pub asset_vol: Vec<f64>,
    /// Estimated physical asset drifts `mu_A`.
    pub asset_drift: Vec<f64>,
    /// Physical distance-to-default `DD_P`.
    pub dd_p: Vec<f64>,
    /// Physical expected default frequency `EDF_P`.
    pub edf_p: Vec<f64>,
    /// Risk-neutral distance-to-default `DD_Q`.
    pub dd_q: Vec<f64>,
    /// Risk-neutral default probability `PD_Q`.
    pub pd_q: Vec<f64>,
    /// Bharath–Shumway naive DD.
    pub naive_dd: Vec<f64>,
    /// Bharath–Shumway naive EDF.
    pub naive_edf: Vec<f64>,
    /// Finite-sample standard error of `sigma_A`.
    pub se_asset_vol: Vec<f64>,
    /// Delta-method standard error of `DD_P`.
    pub se_dd: Vec<f64>,
    /// Outer KMV iteration count per window.
    pub iterations: Vec<usize>,
}

impl FlatKmvPanelOutput {
    /// Number of estimated firm-window rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.asset_value.len()
    }

    /// Whether the output contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.asset_value.is_empty()
    }

    fn with_capacity(cap: usize) -> Self {
        Self {
            firm_index: Vec::with_capacity(cap),
            obs_index: Vec::with_capacity(cap),
            asset_value: Vec::with_capacity(cap),
            asset_vol: Vec::with_capacity(cap),
            asset_drift: Vec::with_capacity(cap),
            dd_p: Vec::with_capacity(cap),
            edf_p: Vec::with_capacity(cap),
            dd_q: Vec::with_capacity(cap),
            pd_q: Vec::with_capacity(cap),
            naive_dd: Vec::with_capacity(cap),
            naive_edf: Vec::with_capacity(cap),
            se_asset_vol: Vec::with_capacity(cap),
            se_dd: Vec::with_capacity(cap),
            iterations: Vec::with_capacity(cap),
        }
    }

    fn extend_from(&mut self, other: Self) {
        self.firm_index.extend(other.firm_index);
        self.obs_index.extend(other.obs_index);
        self.asset_value.extend(other.asset_value);
        self.asset_vol.extend(other.asset_vol);
        self.asset_drift.extend(other.asset_drift);
        self.dd_p.extend(other.dd_p);
        self.edf_p.extend(other.edf_p);
        self.dd_q.extend(other.dd_q);
        self.pd_q.extend(other.pd_q);
        self.naive_dd.extend(other.naive_dd);
        self.naive_edf.extend(other.naive_edf);
        self.se_asset_vol.extend(other.se_asset_vol);
        self.se_dd.extend(other.se_dd);
        self.iterations.extend(other.iterations);
    }
}

/// Constructs the Moody's KMV / Bharath–Shumway default point `F = STD + ltd_weight * LTD`.
pub fn default_point(short_term_debt: f64, long_term_debt: f64, ltd_weight: f64) -> Result<f64> {
    require_non_negative("short_term_debt", short_term_debt)?;
    require_non_negative("long_term_debt", long_term_debt)?;
    require_non_negative("ltd_weight", ltd_weight)?;
    let f = short_term_debt + ltd_weight * long_term_debt;
    require_positive("default_point", f)
}

/// Core zero-allocation KMV fixed-point solver over a precomputed slice `[start..start + m]`
/// inside `ws`. Writes final converged asset path into `ws.asset_path[..m]`.
#[allow(clippy::too_many_arguments)]
fn solve_kmv_precomp_slice(
    equity: &[f64],
    debt_face: &[f64],
    risk_free_rate: &[f64],
    payout_yield: &[f64],
    start: usize,
    m: usize,
    c4: f64,
    sqrt_t: f64,
    sigma_hint: Option<f64>,
    config: &KmvConfig,
    ws: &mut KmvInnerScratch,
) -> Result<KmvScalarOutput> {
    let n_returns = m - 1;
    let (_, eq_var) = mean_variance_4x(
        &ws.eq_log_returns[start..start + n_returns],
        config.variance_kind,
    )?;
    if eq_var <= 0.0 || !eq_var.is_finite() {
        return Err(MertonError::InvalidInput {
            name: "observations",
            reason: "zero equity return variance across KMV window".to_string(),
        });
    }
    let equity_vol = (config.periods_per_year * eq_var).sqrt();

    let last_idx = start + m - 1;
    let last_e = equity[last_idx];
    let last_f = debt_face[last_idx];
    let last_r = risk_free_rate[last_idx];
    let last_delta = payout_yield[last_idx];

    let mut sigma_a = match sigma_hint {
        Some(s) if s.is_finite() && s > 1e-6 => s,
        _ => (equity_vol * last_e / (last_e + last_f)).max(1e-6),
    };

    ws.prepare_window_len(m);
    for j in 0..m {
        ws.asset_path[j] = ws.hi[start + j];
    }

    let mut prev_delta: Option<f64> = None;
    let mut final_delta = f64::INFINITY;
    let mut contraction_ratio: Option<f64> = None;
    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 1..=config.max_iter {
        iterations = iter;
        let s_sqrt_t = sigma_a * sqrt_t;
        let half_s2 = 0.5 * sigma_a * sigma_a;

        for j in 0..m {
            let idx = start + j;
            let v_sol = invert_asset_value_1d_precomp(
                equity[idx],
                debt_face[idx],
                config.horizon,
                ws.r_minus_delta[idx],
                s_sqrt_t,
                half_s2,
                ws.disc_d[idx],
                ws.disc_r[idx],
                ws.lo[idx],
                ws.hi[idx],
                ws.asset_path[j],
                config.inner_tol,
                ws.scale_tol[idx],
            )?;
            ws.asset_path[j] = v_sol;
            ws.ln_asset_path[j] = v_sol.ln();
        }

        for j in 0..n_returns {
            ws.log_returns[j] = ws.ln_asset_path[j + 1] - ws.ln_asset_path[j];
        }
        let (_, asset_var) = mean_variance_4x(&ws.log_returns[..n_returns], config.variance_kind)?;
        if asset_var <= 0.0 || !asset_var.is_finite() {
            return Err(MertonError::ConvergenceFailure {
                solver: "kmv::solve_kmv_window",
                iterations: iter,
                residual: final_delta,
            });
        }
        let sigma_next = (config.periods_per_year * asset_var).sqrt() / c4;
        let delta = (sigma_next - sigma_a).abs();
        if let Some(pd) = prev_delta {
            if pd > 0.0 {
                contraction_ratio = Some(delta / pd);
            }
        }
        prev_delta = Some(delta);
        final_delta = delta;
        sigma_a = sigma_next;

        if delta < config.tol {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(MertonError::ConvergenceFailure {
            solver: "kmv::solve_kmv_window",
            iterations,
            residual: final_delta,
        });
    }

    // Final exact warm-started asset path consistent with converged sigma_a.
    let s_sqrt_t = sigma_a * sqrt_t;
    let half_s2 = 0.5 * sigma_a * sigma_a;
    for j in 0..m {
        let idx = start + j;
        ws.asset_path[j] = invert_asset_value_1d_precomp(
            equity[idx],
            debt_face[idx],
            config.horizon,
            ws.r_minus_delta[idx],
            s_sqrt_t,
            half_s2,
            ws.disc_d[idx],
            ws.disc_r[idx],
            ws.lo[idx],
            ws.hi[idx],
            ws.asset_path[j],
            config.inner_tol,
            ws.scale_tol[idx],
        )?;
    }

    let asset_value = ws.asset_path[m - 1];
    let mean_log_ret = (ws.asset_path[m - 1] / ws.asset_path[0]).ln() / (n_returns as f64);
    let nu_a = config.periods_per_year * mean_log_ret;
    let mu_log_ito = nu_a + last_delta + half_s2;

    let asset_drift = match config.drift_estimator {
        DriftEstimator::LogReturnIto => mu_log_ito,
        DriftEstimator::ArithmeticMean => {
            let mut sum_arith = KahanSum::new();
            for j in 1..m {
                sum_arith.add((ws.asset_path[j] - ws.asset_path[j - 1]) / ws.asset_path[j - 1]);
            }
            config.periods_per_year * sum_arith.total() / (n_returns as f64)
        }
        DriftEstimator::FloorAtRiskFree => mu_log_ito.max(last_r),
        DriftEstimator::RiskFree => last_r,
    };

    let t = config.horizon;
    let ln_v_f = (asset_value / last_f).ln();

    let dd_p = (ln_v_f + (asset_drift - last_delta - half_s2) * t) / s_sqrt_t;
    let edf_p = norm_sf_fast(dd_p);
    let dd_q = (ln_v_f + (last_r - last_delta - half_s2) * t) / s_sqrt_t;
    let pd_q = norm_sf_fast(dd_q);

    let dof = (n_returns - 1) as f64;
    let se_asset_vol = sigma_a / (2.0 * dof).sqrt();
    let span_years = (n_returns as f64) / config.periods_per_year;
    let se_dd = (t / span_years + (dd_p * dd_p) / (2.0 * dof)).sqrt();

    Ok(KmvScalarOutput {
        asset_value,
        asset_vol: sigma_a,
        asset_drift,
        equity_vol,
        dd_p,
        edf_p,
        dd_q,
        pd_q,
        se_asset_vol,
        se_dd,
        iterations,
        final_delta,
        contraction_ratio,
    })
}

/// Computes the exact finite-sample standard-deviation unbiasedness factor matching `variance_kind`.
#[inline]
fn effective_c4(n_returns: usize, config: &KmvConfig) -> Result<f64> {
    if !config.small_sample_bias_correction {
        return Ok(1.0);
    }
    let c4 = c4_bias_correction(n_returns)?;
    match config.variance_kind {
        VarianceKind::Sample => Ok(c4),
        VarianceKind::Mle => Ok(c4 * (((n_returns - 1) as f64) / (n_returns as f64)).sqrt()),
    }
}

/// Runs the Bharath–Shumway (2008) / KMV iterative asset-value and volatility solver on one window,
/// reusing caller-supplied contiguous scratch buffers in `ws` (zero inner loop allocations).
pub fn solve_kmv_window_with_workspace(
    observations: &[KmvObservation],
    config: &KmvConfig,
    ws: &mut KmvWorkspace,
) -> Result<KmvWindowResult> {
    config.validate()?;
    let m = observations.len();
    if m < 3 {
        return Err(MertonError::InvalidInput {
            name: "observations",
            reason: format!("KMV window requires at least 3 observations (2 returns), got {m}"),
        });
    }
    for obs in observations {
        obs.validate()?;
    }

    let n_returns = m - 1;
    let c4 = effective_c4(n_returns, config)?;

    let t = config.horizon;
    let sqrt_t = t.sqrt();
    ws.prepare_input_scratch(m);

    // Populate precomputed flat arrays once for the window (zero heap allocations on reuse).
    for (j, obs) in observations.iter().enumerate() {
        let r_m_d = obs.risk_free_rate - obs.payout_yield;
        let disc_d = (-obs.payout_yield * t).exp();
        let disc_r = (-obs.risk_free_rate * t).exp();
        let lo = obs.equity * (obs.payout_yield * t).exp();
        let hi = lo + obs.debt_face * (-r_m_d * t).exp();
        ws.inner.r_minus_delta[j] = r_m_d;
        ws.inner.disc_d[j] = disc_d;
        ws.inner.disc_r[j] = disc_r;
        ws.inner.lo[j] = lo;
        ws.inner.hi[j] = hi;
        ws.inner.scale_tol[j] = (config.inner_tol * obs.equity).max(1e-300);
        ws.eq_scratch[j] = obs.equity;
        ws.f_scratch[j] = obs.debt_face;
        ws.r_scratch[j] = obs.risk_free_rate;
        ws.d_scratch[j] = obs.payout_yield;
    }
    for j in 0..n_returns {
        ws.inner.eq_log_returns[j] = (ws.eq_scratch[j + 1] / ws.eq_scratch[j]).ln();
    }

    let out = solve_kmv_precomp_slice(
        &ws.eq_scratch[..m],
        &ws.f_scratch[..m],
        &ws.r_scratch[..m],
        &ws.d_scratch[..m],
        0,
        m,
        c4,
        sqrt_t,
        None,
        config,
        &mut ws.inner,
    )?;

    Ok(KmvWindowResult {
        asset_value: out.asset_value,
        asset_vol: out.asset_vol,
        asset_drift: out.asset_drift,
        equity_vol: out.equity_vol,
        dd_p: out.dd_p,
        edf_p: out.edf_p,
        dd_q: out.dd_q,
        pd_q: out.pd_q,
        se_asset_vol: out.se_asset_vol,
        se_dd: out.se_dd,
        iterations: out.iterations,
        final_delta: out.final_delta,
        contraction_ratio: out.contraction_ratio,
        asset_path: ws.inner.asset_path[..m].to_vec(),
    })
}

/// Runs the Bharath–Shumway (2008) / KMV iterative asset-value and volatility solver on one window.
pub fn solve_kmv_window(
    observations: &[KmvObservation],
    config: &KmvConfig,
) -> Result<KmvWindowResult> {
    let mut ws = KmvWorkspace::with_capacity(observations.len());
    solve_kmv_window_with_workspace(observations, config, &mut ws)
}

/// Fast crate-internal naive DD calculation for pre-validated inputs.
#[inline]
fn compute_naive_dd_fast(
    equity: f64,
    equity_vol: f64,
    debt_face: f64,
    trailing_equity_return: f64,
    maturity: f64,
    sqrt_t: f64,
) -> (f64, f64) {
    let naive_v = equity + debt_face;
    let naive_debt_vol = 0.05 + 0.25 * equity_vol;
    let naive_asset_vol = (equity * equity_vol + debt_face * naive_debt_vol) / naive_v;
    let naive_dd = ((naive_v / debt_face).ln()
        + (trailing_equity_return - 0.5 * naive_asset_vol * naive_asset_vol) * maturity)
        / (naive_asset_vol * sqrt_t);
    (naive_dd, norm_sf_fast(naive_dd))
}

/// Computes the Bharath & Shumway (2008, RFS, Eqs. 9–12) closed-form naive DD and naive EDF.
pub fn compute_naive_dd(input: &NaiveDdInput) -> Result<NaiveDdResult> {
    input.validate()?;

    let naive_asset_value = input.equity + input.debt_face;
    let naive_debt_vol = 0.05 + 0.25 * input.equity_vol;
    let w_e = input.equity / naive_asset_value;
    let w_d = input.debt_face / naive_asset_value;
    let naive_asset_vol = w_e * input.equity_vol + w_d * naive_debt_vol;

    let t = input.maturity;
    let naive_dd = ((naive_asset_value / input.debt_face).ln()
        + (input.trailing_equity_return - 0.5 * naive_asset_vol * naive_asset_vol) * t)
        / (naive_asset_vol * t.sqrt());
    let naive_edf = norm_sf_fast(naive_dd);

    Ok(NaiveDdResult {
        naive_asset_value,
        naive_debt_vol,
        naive_asset_vol,
        naive_dd,
        naive_edf,
    })
}

/// Solves rolling-window KMV estimation across a multi-firm panel in parallel via `std::thread::scope`.
///
/// Precomputes per-firm discount factors and equity log returns once per firm, reuses a single
/// [`KmvWorkspace`] per worker thread, and concatenates rows in deterministic firm and chronological
/// order regardless of `num_threads`.
pub fn solve_kmv_panel_parallel(
    firms: &[FirmSeries],
    window_len: usize,
    config: &KmvConfig,
    num_threads: usize,
) -> Result<Vec<PanelKmvRow>> {
    config.validate()?;
    if window_len < 3 {
        return Err(MertonError::InvalidInput {
            name: "window_len",
            reason: format!("must be >= 3, got {window_len}"),
        });
    }
    for firm in firms {
        if firm.periods.len() != firm.observations.len() {
            return Err(MertonError::DimensionMismatch {
                expected: format!(
                    "periods.len() == observations.len() for firm `{}` ({})",
                    firm.firm_id,
                    firm.observations.len()
                ),
                actual: format!("periods.len() = {}", firm.periods.len()),
            });
        }
        for obs in &firm.observations {
            obs.validate()?;
        }
    }

    if firms.is_empty() {
        return Ok(Vec::new());
    }

    let c4 = effective_c4(window_len - 1, config)?;
    let workers = resolve_thread_count(num_threads, firms.len());
    let chunk_size = firms.len().div_ceil(workers);
    let t = config.horizon;
    let sqrt_t = t.sqrt();
    let ann_exp = config.periods_per_year / ((window_len - 1) as f64);

    let chunk_results: Vec<Result<Vec<PanelKmvRow>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in firms.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<PanelKmvRow>> {
                let est_rows: usize = chunk
                    .iter()
                    .map(|f| f.observations.len().saturating_sub(window_len - 1))
                    .sum();
                let mut rows = Vec::with_capacity(est_rows);
                let mut ws = KmvWorkspace::with_capacity(window_len);

                for firm in chunk {
                    let n_obs = firm.observations.len();
                    if n_obs < window_len {
                        continue;
                    }
                    ws.prepare_input_scratch(n_obs);

                    for (j, obs) in firm.observations.iter().enumerate() {
                        let r_m_d = obs.risk_free_rate - obs.payout_yield;
                        ws.inner.r_minus_delta[j] = r_m_d;
                        ws.inner.disc_d[j] = (-obs.payout_yield * t).exp();
                        ws.inner.disc_r[j] = (-obs.risk_free_rate * t).exp();
                        let lo = obs.equity * (obs.payout_yield * t).exp();
                        ws.inner.lo[j] = lo;
                        ws.inner.hi[j] = lo + obs.debt_face * (-r_m_d * t).exp();
                        ws.inner.scale_tol[j] = (config.inner_tol * obs.equity).max(1e-300);
                        ws.eq_scratch[j] = obs.equity;
                        ws.f_scratch[j] = obs.debt_face;
                        ws.r_scratch[j] = obs.risk_free_rate;
                        ws.d_scratch[j] = obs.payout_yield;
                    }
                    for j in 0..(n_obs - 1) {
                        ws.inner.eq_log_returns[j] = (ws.eq_scratch[j + 1] / ws.eq_scratch[j]).ln();
                    }

                    let mut prev_sigma: Option<f64> = None;
                    for end in window_len..=n_obs {
                        let start = end - window_len;
                        let kmv = solve_kmv_precomp_slice(
                            &ws.eq_scratch[..n_obs],
                            &ws.f_scratch[..n_obs],
                            &ws.r_scratch[..n_obs],
                            &ws.d_scratch[..n_obs],
                            start,
                            window_len,
                            c4,
                            sqrt_t,
                            prev_sigma,
                            config,
                            &mut ws.inner,
                        )?;
                        prev_sigma = Some(kmv.asset_vol);

                        let first_e = ws.eq_scratch[start];
                        let last_e = ws.eq_scratch[end - 1];
                        let last_f = ws.f_scratch[end - 1];
                        let trailing_ret = (last_e / first_e).powf(ann_exp) - 1.0;
                        let (naive_dd, naive_edf) = compute_naive_dd_fast(
                            last_e,
                            kmv.equity_vol,
                            last_f,
                            trailing_ret,
                            t,
                            sqrt_t,
                        );

                        rows.push(PanelKmvRow {
                            firm_id: firm.firm_id.clone(),
                            period: firm.periods[end - 1].clone(),
                            asset_value: kmv.asset_value,
                            asset_vol: kmv.asset_vol,
                            asset_drift: kmv.asset_drift,
                            dd_p: kmv.dd_p,
                            edf_p: kmv.edf_p,
                            dd_q: kmv.dd_q,
                            pd_q: kmv.pd_q,
                            naive_dd,
                            naive_edf,
                            iterations: kmv.iterations,
                        });
                    }
                }
                Ok(rows)
            }));
        }

        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => out.push(res),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker thread panicked in kmv::solve_kmv_panel_parallel".to_string(),
                })),
            }
        }
        out
    });

    let total_rows: usize = chunk_results
        .iter()
        .filter_map(|r| r.as_ref().ok().map(Vec::len))
        .sum();
    let mut combined = Vec::with_capacity(total_rows);
    for chunk_res in chunk_results {
        combined.extend(chunk_res?);
    }
    Ok(combined)
}

/// High-throughput parallel rolling-window KMV solver over a contiguous [`FlatKmvPanel`].
///
/// Eliminates all per-row `String` allocations and reuses a single [`KmvWorkspace`] per thread
/// across all firms and rolling windows. Output order is bit-deterministic across thread counts.
pub fn solve_kmv_panel_flat_parallel(
    panel: &FlatKmvPanel,
    window_len: usize,
    config: &KmvConfig,
    num_threads: usize,
) -> Result<FlatKmvPanelOutput> {
    config.validate()?;
    panel.validate()?;
    if window_len < 3 {
        return Err(MertonError::InvalidInput {
            name: "window_len",
            reason: format!("must be >= 3, got {window_len}"),
        });
    }
    let n_firms = panel.num_firms();
    if n_firms == 0 {
        return Ok(FlatKmvPanelOutput::default());
    }

    let c4 = effective_c4(window_len - 1, config)?;
    let workers = resolve_thread_count(num_threads, n_firms);
    let chunk_size = n_firms.div_ceil(workers);
    let t = config.horizon;
    let sqrt_t = t.sqrt();
    let ann_exp = config.periods_per_year / ((window_len - 1) as f64);

    let chunk_results: Vec<Result<FlatKmvPanelOutput>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w_idx in 0..workers {
            let f_start = w_idx * chunk_size;
            if f_start >= n_firms {
                break;
            }
            let f_end = (f_start + chunk_size).min(n_firms);
            handles.push(scope.spawn(move || -> Result<FlatKmvPanelOutput> {
                let mut est_rows = 0usize;
                for f_idx in f_start..f_end {
                    let len = panel.firm_offsets[f_idx + 1] - panel.firm_offsets[f_idx];
                    est_rows += len.saturating_sub(window_len - 1);
                }
                let mut out = FlatKmvPanelOutput::with_capacity(est_rows);
                let mut ws = KmvInnerScratch::with_capacity(window_len);

                for f_idx in f_start..f_end {
                    let o_start = panel.firm_offsets[f_idx];
                    let o_end = panel.firm_offsets[f_idx + 1];
                    let n_obs = o_end - o_start;
                    if n_obs < window_len {
                        continue;
                    }

                    let eq = &panel.equity[o_start..o_end];
                    let df = &panel.debt_face[o_start..o_end];
                    let rf = &panel.risk_free_rate[o_start..o_end];
                    let py = &panel.payout_yield[o_start..o_end];

                    ws.prepare_series_len(n_obs);
                    for j in 0..n_obs {
                        let r_m_d = rf[j] - py[j];
                        ws.r_minus_delta[j] = r_m_d;
                        ws.disc_d[j] = (-py[j] * t).exp();
                        ws.disc_r[j] = (-rf[j] * t).exp();
                        let lo = eq[j] * (py[j] * t).exp();
                        ws.lo[j] = lo;
                        ws.hi[j] = lo + df[j] * (-r_m_d * t).exp();
                        ws.scale_tol[j] = (config.inner_tol * eq[j]).max(1e-300);
                    }
                    for j in 0..(n_obs - 1) {
                        ws.eq_log_returns[j] = (eq[j + 1] / eq[j]).ln();
                    }

                    let mut prev_sigma: Option<f64> = None;
                    for end in window_len..=n_obs {
                        let start = end - window_len;
                        let kmv = solve_kmv_precomp_slice(
                            eq, df, rf, py, start, window_len, c4, sqrt_t, prev_sigma, config,
                            &mut ws,
                        )?;
                        prev_sigma = Some(kmv.asset_vol);

                        let first_e = eq[start];
                        let last_e = eq[end - 1];
                        let last_f = df[end - 1];
                        let trailing_ret = (last_e / first_e).powf(ann_exp) - 1.0;
                        let (naive_dd, naive_edf) = compute_naive_dd_fast(
                            last_e,
                            kmv.equity_vol,
                            last_f,
                            trailing_ret,
                            t,
                            sqrt_t,
                        );

                        out.firm_index.push(f_idx);
                        out.obs_index.push(o_start + end - 1);
                        out.asset_value.push(kmv.asset_value);
                        out.asset_vol.push(kmv.asset_vol);
                        out.asset_drift.push(kmv.asset_drift);
                        out.dd_p.push(kmv.dd_p);
                        out.edf_p.push(kmv.edf_p);
                        out.dd_q.push(kmv.dd_q);
                        out.pd_q.push(kmv.pd_q);
                        out.naive_dd.push(naive_dd);
                        out.naive_edf.push(naive_edf);
                        out.se_asset_vol.push(kmv.se_asset_vol);
                        out.se_dd.push(kmv.se_dd);
                        out.iterations.push(kmv.iterations);
                    }
                }
                Ok(out)
            }));
        }

        let mut joined = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in kmv::solve_kmv_panel_flat_parallel"
                        .to_string(),
                })),
            }
        }
        joined
    });

    let total_rows: usize = chunk_results
        .iter()
        .filter_map(|r| r.as_ref().ok().map(FlatKmvPanelOutput::len))
        .sum();
    let mut combined = FlatKmvPanelOutput::with_capacity(total_rows);
    for chunk_res in chunk_results {
        combined.extend_from(chunk_res?);
    }
    Ok(combined)
}
