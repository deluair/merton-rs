//! Parallel multi-firm credit-cycle stress sweeps using `std::thread::scope`.
//!
//! Evaluates cross-sectional corporate credit portfolios across joint macro-financial
//! stress grids (asset drawdown, volatility scaling, rate shifts, covenant/bankruptcy shocks)
//! with deterministic compensated reductions and Vasicek (2002) portfolio tail risk.
//!
//! Mathematical derivation: `docs/MATH_SPEC.md`, Section 6.

use std::thread;

use crate::black_cox::{price_black_cox, BlackCoxParams};
use crate::error::{
    require_finite, require_fraction_open_upper, require_non_negative, require_positive,
    require_probability_open, MertonError, Result,
};
use crate::leland::{
    leland_endogenous_boundary, leland_horizon_default_prob, price_leland, LelandCovenant,
    LelandParams,
};
use crate::math::{
    gauss_legendre_into, norm_cdf, norm_cdf_fast, norm_inv_cdf, norm_inv_cdf_fast, norm_pdf,
    resolve_thread_count, KahanSum,
};
use crate::merton::price_merton_stress_fast;

/// Structural pricing model applied during a multi-firm credit-cycle stress sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StressModelKind {
    /// Merton (1974) zero-coupon maturity default model.
    Merton,
    /// Black & Cox (1976) first-passage barrier model.
    BlackCox,
    /// Leland (1994) perpetual endogenous default model.
    LelandPerpetual,
}

/// Baseline firm balance-sheet and structural state entering a stress sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct FirmStressProfile {
    /// Firm identifier.
    pub firm_id: String,
    /// Baseline unlevered asset value `V > 0`.
    pub asset_value: f64,
    /// Baseline annualized asset volatility `sigma_A > 0`.
    pub asset_vol: f64,
    /// Debt face value / default point `F > 0`.
    pub debt_face: f64,
    /// Debt maturity / horizon `T > 0` (years).
    pub maturity: f64,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta >= 0`.
    pub payout_yield: f64,
    /// Physical expected asset return `mu_A`.
    pub asset_drift: f64,
    /// Firm sensitivity (beta) to the common macro log-asset shock (default `1.0`).
    pub cycle_beta: f64,
    /// Barrier ratio `K / F` used under [`StressModelKind::BlackCox`].
    pub barrier_to_face: f64,
    /// Exponential barrier growth rate `gamma >= 0` for Black–Cox.
    pub barrier_growth: f64,
    /// Continuous annual coupon flow `C > 0` used under [`StressModelKind::LelandPerpetual`].
    pub coupon: f64,
    /// Corporate tax rate `tau in [0, 1)`.
    pub tax_rate: f64,
    /// Proportional bankruptcy cost `alpha in [0, 1)`.
    pub bankruptcy_cost: f64,
}

impl FirmStressProfile {
    /// Validates domain constraints on all baseline firm fields.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("debt_face", self.debt_face)?;
        require_positive("maturity", self.maturity)?;
        require_finite("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        require_finite("asset_drift", self.asset_drift)?;
        require_finite("cycle_beta", self.cycle_beta)?;
        require_positive("barrier_to_face", self.barrier_to_face)?;
        require_non_negative("barrier_growth", self.barrier_growth)?;
        require_positive("coupon", self.coupon)?;
        require_fraction_open_upper("tax_rate", self.tax_rate)?;
        require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost)?;
        Ok(())
    }
}

/// Joint macro-financial stress scenario specification.
#[derive(Debug, Clone, PartialEq)]
pub struct StressScenario {
    /// Scenario name (e.g., `"baseline"`, `"gfc_2008"`, `"covid_2020"`, `"rate_shock_300bps"`).
    pub name: String,
    /// Common log-asset shock `Delta_ln_V` (multiplied by each firm's `cycle_beta`).
    pub log_asset_shock: f64,
    /// Multiplicative asset-volatility scaling factor `m_sigma > 0` (e.g., `1.5` for +50% vol).
    pub vol_multiplier: f64,
    /// Additive parallel shift to risk-free rate `Delta_r` (in decimals, e.g., `0.02` = +200 bps).
    pub rate_shift: f64,
    /// Additive shift to payout yield `Delta_delta`.
    pub payout_shift: f64,
    /// Additive shift to proportional bankruptcy cost `Delta_alpha`.
    pub bankruptcy_cost_shift: f64,
    /// Additive shift to corporate tax rate `Delta_tau`.
    pub tax_rate_shift: f64,
    /// Multiplicative shift to Black–Cox safety covenant barrier `m_K > 0`.
    pub barrier_multiplier: f64,
}

impl StressScenario {
    /// Validates domain constraints on scenario shock parameters.
    pub fn validate(&self) -> Result<()> {
        require_finite("log_asset_shock", self.log_asset_shock)?;
        require_positive("vol_multiplier", self.vol_multiplier)?;
        require_finite("rate_shift", self.rate_shift)?;
        require_finite("payout_shift", self.payout_shift)?;
        require_finite("bankruptcy_cost_shift", self.bankruptcy_cost_shift)?;
        require_finite("tax_rate_shift", self.tax_rate_shift)?;
        require_positive("barrier_multiplier", self.barrier_multiplier)?;
        Ok(())
    }
}

/// Execution and portfolio tail-risk settings for a parallel stress sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StressSweepConfig {
    /// Structural valuation model to evaluate in each scenario.
    pub model: StressModelKind,
    /// Number of worker threads (`0` selects `std::thread::available_parallelism()`).
    pub num_threads: usize,
    /// Distance-to-default threshold defining distressed debt-at-risk (default `1.0`).
    pub distress_dd_threshold: f64,
    /// Default-probability threshold defining high-risk debt share (default `0.05`).
    pub distress_pd_threshold: f64,
    /// Vasicek (2002) common asset correlation `rho in (0, 1)` (default `0.20`).
    pub vasicek_correlation: f64,
    /// Confidence quantile `q in (0, 1)` for Vasicek Credit VaR and ES (default `0.999`).
    pub tail_confidence: f64,
}

impl Default for StressSweepConfig {
    fn default() -> Self {
        Self {
            model: StressModelKind::Merton,
            num_threads: 0,
            distress_dd_threshold: 1.0,
            distress_pd_threshold: 0.05,
            vasicek_correlation: 0.20,
            tail_confidence: 0.999,
        }
    }
}

impl StressSweepConfig {
    /// Validates sweep configuration parameters.
    pub fn validate(&self) -> Result<()> {
        require_finite("distress_dd_threshold", self.distress_dd_threshold)?;
        require_probability_open("distress_pd_threshold", self.distress_pd_threshold)?;
        require_probability_open("vasicek_correlation", self.vasicek_correlation)?;
        require_probability_open("tail_confidence", self.tail_confidence)?;
        Ok(())
    }
}

/// Cross-sectional portfolio credit summary for one stress scenario.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioSummary {
    /// Scenario name.
    pub scenario_name: String,
    /// Number of firms evaluated.
    pub firm_count: usize,
    /// Count of firms already in barrier/boundary default under this scenario.
    pub breached_count: usize,
    /// Total face value of debt `sum_i F_i`.
    pub total_debt_face: f64,
    /// Total market value of risky debt `sum_i D_i`.
    pub total_debt_market: f64,
    /// Total market value of equity `sum_i E_i`.
    pub total_equity_market: f64,
    /// Equal-weighted cross-sectional mean distance-to-default.
    pub mean_dd: f64,
    /// Cross-sectional median distance-to-default.
    pub median_dd: f64,
    /// Equal-weighted mean physical default probability (EDF).
    pub mean_edf: f64,
    /// Debt-weighted mean physical default probability.
    pub debt_weighted_edf: f64,
    /// Debt-weighted mean credit spread (in decimals; multiply by `10_000` for bps).
    pub debt_weighted_spread: f64,
    /// Aggregate expected loss `sum_i F_i * PD_i * LGD_i`.
    pub expected_loss: f64,
    /// Fraction of total debt face value in firms with `DD < distress_dd_threshold`.
    pub debt_at_risk_dd_share: f64,
    /// Fraction of total debt face value in firms with `EDF > distress_pd_threshold`.
    pub debt_at_risk_pd_share: f64,
    /// Vasicek (2002) single-factor portfolio Credit VaR at `tail_confidence`.
    pub vasicek_credit_var: f64,
    /// Vasicek (2002) single-factor portfolio Expected Shortfall above `tail_confidence`.
    pub vasicek_expected_shortfall: f64,
}

/// Computes the Vasicek (2002) single-factor conditional default probability at quantile `q`.
pub fn vasicek_conditional_pd(
    unconditional_pd: f64,
    correlation: f64,
    confidence: f64,
) -> Result<f64> {
    require_probability_open("unconditional_pd", unconditional_pd)?;
    require_probability_open("correlation", correlation)?;
    require_probability_open("confidence", confidence)?;

    let z_pd = norm_inv_cdf(unconditional_pd)?;
    let z_q = norm_inv_cdf(confidence)?;
    let arg = (z_pd + correlation.sqrt() * z_q) / (1.0 - correlation).sqrt();
    norm_cdf(arg)
}

/// Precomputed 32-point Gauss–Legendre quadrature over the standard normal tail `[z_q, z_q + 10]`
/// stored inline on the stack (zero heap allocation) with 4x-unrolled Expected Shortfall reduction.
struct VasicekQuad {
    z_q: f64,
    sqrt_rho: f64,
    inv_sqrt_one_minus_rho: f64,
    scaled_z_nodes: [f64; 32],
    norm_weights: [f64; 32],
}

impl VasicekQuad {
    fn new(correlation: f64, confidence: f64) -> Result<Self> {
        let z_q = norm_inv_cdf(confidence)?;
        let mut xi = [0.0f64; 32];
        let mut wi = [0.0f64; 32];
        gauss_legendre_into(&mut xi, &mut wi)?;

        let sqrt_rho = correlation.sqrt();
        let inv_sqrt_one_minus_rho = 1.0 / (1.0 - correlation).sqrt();
        let rho_scale = sqrt_rho * inv_sqrt_one_minus_rho;

        // Exact analytic Gaussian-decay cutoff: 0.5 * (z_hi^2 - max(z_q, 0)^2) = 40,
        // so phi(z_hi) / phi(max(z_q, 0)) = exp(-40) ~= 4.25e-18 (machine precision for 32-pt GL).
        let z_hi = (z_q.max(0.0).powi(2) + 80.0).sqrt();
        let half_len = 0.5 * (z_hi - z_q);
        let mut scaled_z_nodes = [0.0f64; 32];
        let mut norm_weights = [0.0f64; 32];
        let mut w_sum = KahanSum::new();
        for i in 0..32 {
            let z = z_q + half_len * (xi[i] + 1.0);
            let wt = half_len * wi[i] * norm_pdf(z);
            scaled_z_nodes[i] = rho_scale * z;
            norm_weights[i] = wt;
            w_sum.add(wt);
        }
        let total_w = w_sum.total();
        for w in &mut norm_weights {
            *w /= total_w;
        }

        Ok(Self {
            z_q,
            sqrt_rho,
            inv_sqrt_one_minus_rho,
            scaled_z_nodes,
            norm_weights,
        })
    }

    #[inline]
    fn var_and_es_pd(&self, pd: f64) -> (f64, f64) {
        if pd >= 1.0 - 1e-15 {
            return (1.0, 1.0);
        }
        if pd <= 1e-300 {
            return (0.0, 0.0);
        }
        let z_pd = norm_inv_cdf_fast(pd);
        let pd_var = norm_cdf_fast((z_pd + self.sqrt_rho * self.z_q) * self.inv_sqrt_one_minus_rho);

        // 4x-unrolled reduction over the 32 stack-resident pre-scaled Gauss-Legendre tail nodes.
        let z_pd_scaled = z_pd * self.inv_sqrt_one_minus_rho;
        let mut acc0 = 0.0;
        let mut acc1 = 0.0;
        let mut acc2 = 0.0;
        let mut acc3 = 0.0;
        let mut k = 0usize;
        while k < 32 {
            acc0 += self.norm_weights[k] * norm_cdf_fast(z_pd_scaled + self.scaled_z_nodes[k]);
            acc1 +=
                self.norm_weights[k + 1] * norm_cdf_fast(z_pd_scaled + self.scaled_z_nodes[k + 1]);
            acc2 +=
                self.norm_weights[k + 2] * norm_cdf_fast(z_pd_scaled + self.scaled_z_nodes[k + 2]);
            acc3 +=
                self.norm_weights[k + 3] * norm_cdf_fast(z_pd_scaled + self.scaled_z_nodes[k + 3]);
            k += 4;
        }
        let es_total = (acc0 + acc1) + (acc2 + acc3);
        (pd_var, es_total.clamp(pd_var, 1.0))
    }
}

/// Contiguous Structure-of-Arrays (SoA) corporate portfolio for cache-optimal stress sweeps.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatStressPortfolio {
    /// Baseline unlevered asset values `V > 0`.
    pub asset_value: Vec<f64>,
    /// Baseline annualized asset volatilities `sigma_A > 0`.
    pub asset_vol: Vec<f64>,
    /// Debt face values / default points `F > 0`.
    pub debt_face: Vec<f64>,
    /// Debt maturities / horizons `T > 0`.
    pub maturity: Vec<f64>,
    /// Continuously compounded risk-free rates `r`.
    pub risk_free_rate: Vec<f64>,
    /// Continuous firm payout yields `delta >= 0`.
    pub payout_yield: Vec<f64>,
    /// Physical expected asset returns `mu_A`.
    pub asset_drift: Vec<f64>,
    /// Firm sensitivities (beta) to common macro log-asset shocks.
    pub cycle_beta: Vec<f64>,
    /// Barrier ratios `K / F` for Black–Cox.
    pub barrier_to_face: Vec<f64>,
    /// Exponential barrier growth rates `gamma >= 0` for Black–Cox.
    pub barrier_growth: Vec<f64>,
    /// Continuous annual coupon flows `C > 0` for Leland.
    pub coupon: Vec<f64>,
    /// Corporate tax rates `tau in [0, 1)`.
    pub tax_rate: Vec<f64>,
    /// Proportional bankruptcy costs `alpha in [0, 1)`.
    pub bankruptcy_cost: Vec<f64>,
}

impl FlatStressPortfolio {
    /// Pre-allocates empty contiguous columns with capacity `cap`.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            asset_value: Vec::with_capacity(cap),
            asset_vol: Vec::with_capacity(cap),
            debt_face: Vec::with_capacity(cap),
            maturity: Vec::with_capacity(cap),
            risk_free_rate: Vec::with_capacity(cap),
            payout_yield: Vec::with_capacity(cap),
            asset_drift: Vec::with_capacity(cap),
            cycle_beta: Vec::with_capacity(cap),
            barrier_to_face: Vec::with_capacity(cap),
            barrier_growth: Vec::with_capacity(cap),
            coupon: Vec::with_capacity(cap),
            tax_rate: Vec::with_capacity(cap),
            bankruptcy_cost: Vec::with_capacity(cap),
        }
    }

    /// Number of firms in the flat portfolio.
    #[inline]
    pub fn len(&self) -> usize {
        self.asset_value.len()
    }

    /// Whether the portfolio contains zero firms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.asset_value.is_empty()
    }

    /// Converts a slice of [`FirmStressProfile`] structs into a contiguous [`FlatStressPortfolio`].
    pub fn from_profiles(firms: &[FirmStressProfile]) -> Result<Self> {
        let mut flat = Self::with_capacity(firms.len());
        for firm in firms {
            firm.validate()?;
            flat.asset_value.push(firm.asset_value);
            flat.asset_vol.push(firm.asset_vol);
            flat.debt_face.push(firm.debt_face);
            flat.maturity.push(firm.maturity);
            flat.risk_free_rate.push(firm.risk_free_rate);
            flat.payout_yield.push(firm.payout_yield);
            flat.asset_drift.push(firm.asset_drift);
            flat.cycle_beta.push(firm.cycle_beta);
            flat.barrier_to_face.push(firm.barrier_to_face);
            flat.barrier_growth.push(firm.barrier_growth);
            flat.coupon.push(firm.coupon);
            flat.tax_rate.push(firm.tax_rate);
            flat.bankruptcy_cost.push(firm.bankruptcy_cost);
        }
        Ok(flat)
    }

    /// Validates column lengths and domain constraints across all flat buffers.
    pub fn validate(&self) -> Result<()> {
        let n = self.asset_value.len();
        if n == 0 {
            return Err(MertonError::InvalidInput {
                name: "firms",
                reason: "firm portfolio must not be empty".to_string(),
            });
        }
        let lengths = [
            self.asset_vol.len(),
            self.debt_face.len(),
            self.maturity.len(),
            self.risk_free_rate.len(),
            self.payout_yield.len(),
            self.asset_drift.len(),
            self.cycle_beta.len(),
            self.barrier_to_face.len(),
            self.barrier_growth.len(),
            self.coupon.len(),
            self.tax_rate.len(),
            self.bankruptcy_cost.len(),
        ];
        if lengths.iter().any(|&l| l != n) {
            return Err(MertonError::DimensionMismatch {
                expected: format!("all flat stress columns of length {n}"),
                actual: format!("column lengths {lengths:?}"),
            });
        }
        for i in 0..n {
            require_positive("asset_value", self.asset_value[i])?;
            require_positive("asset_vol", self.asset_vol[i])?;
            require_positive("debt_face", self.debt_face[i])?;
            require_positive("maturity", self.maturity[i])?;
            require_finite("risk_free_rate", self.risk_free_rate[i])?;
            require_non_negative("payout_yield", self.payout_yield[i])?;
            require_finite("asset_drift", self.asset_drift[i])?;
            require_finite("cycle_beta", self.cycle_beta[i])?;
            require_positive("barrier_to_face", self.barrier_to_face[i])?;
            require_non_negative("barrier_growth", self.barrier_growth[i])?;
            require_positive("coupon", self.coupon[i])?;
            require_fraction_open_upper("tax_rate", self.tax_rate[i])?;
            require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost[i])?;
        }
        Ok(())
    }
}

/// Thread-local deterministic compensated accumulators for one stress scenario.
#[derive(Debug, Clone)]
struct ScenarioAccumulator {
    breached_count: usize,
    total_debt_face: KahanSum,
    total_debt_market: KahanSum,
    total_equity_market: KahanSum,
    sum_dd: KahanSum,
    sum_edf: KahanSum,
    debt_weighted_edf_num: KahanSum,
    debt_weighted_spread_num: KahanSum,
    expected_loss: KahanSum,
    debt_at_risk_dd_num: KahanSum,
    debt_at_risk_pd_num: KahanSum,
    vasicek_var: KahanSum,
    vasicek_es: KahanSum,
    dds: Vec<f64>,
}

impl ScenarioAccumulator {
    fn with_capacity(cap: usize) -> Self {
        Self {
            breached_count: 0,
            total_debt_face: KahanSum::new(),
            total_debt_market: KahanSum::new(),
            total_equity_market: KahanSum::new(),
            sum_dd: KahanSum::new(),
            sum_edf: KahanSum::new(),
            debt_weighted_edf_num: KahanSum::new(),
            debt_weighted_spread_num: KahanSum::new(),
            expected_loss: KahanSum::new(),
            debt_at_risk_dd_num: KahanSum::new(),
            debt_at_risk_pd_num: KahanSum::new(),
            vasicek_var: KahanSum::new(),
            vasicek_es: KahanSum::new(),
            dds: Vec::with_capacity(cap),
        }
    }

    fn merge(&mut self, other: Self) {
        self.breached_count += other.breached_count;
        self.total_debt_face.merge(other.total_debt_face);
        self.total_debt_market.merge(other.total_debt_market);
        self.total_equity_market.merge(other.total_equity_market);
        self.sum_dd.merge(other.sum_dd);
        self.sum_edf.merge(other.sum_edf);
        self.debt_weighted_edf_num
            .merge(other.debt_weighted_edf_num);
        self.debt_weighted_spread_num
            .merge(other.debt_weighted_spread_num);
        self.expected_loss.merge(other.expected_loss);
        self.debt_at_risk_dd_num.merge(other.debt_at_risk_dd_num);
        self.debt_at_risk_pd_num.merge(other.debt_at_risk_pd_num);
        self.vasicek_var.merge(other.vasicek_var);
        self.vasicek_es.merge(other.vasicek_es);
        self.dds.extend(other.dds);
    }
}

/// Evaluates one firm under one scenario for the selected structural model.
struct FirmScenarioMetrics {
    breached: bool,
    debt_market: f64,
    equity_market: f64,
    dd: f64,
    edf: f64,
    lgd: f64,
    spread: f64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_firm_scenario_scalar(
    asset_value: f64,
    asset_vol: f64,
    debt_face: f64,
    maturity: f64,
    risk_free_rate: f64,
    payout_yield: f64,
    asset_drift: f64,
    cycle_beta: f64,
    barrier_to_face: f64,
    barrier_growth: f64,
    coupon: f64,
    tax_rate: f64,
    bankruptcy_cost: f64,
    scenario: &StressScenario,
    model: StressModelKind,
) -> Result<FirmScenarioMetrics> {
    let v = asset_value * (scenario.log_asset_shock * cycle_beta).exp();
    let sigma = asset_vol * scenario.vol_multiplier;
    require_positive("stressed_asset_value", v)?;
    require_positive("stressed_asset_vol", sigma)?;
    let r = risk_free_rate + scenario.rate_shift;
    let delta = (payout_yield + scenario.payout_shift).max(0.0);
    let alpha = (bankruptcy_cost + scenario.bankruptcy_cost_shift).clamp(0.0, 1.0 - 1e-9);
    let tau = (tax_rate + scenario.tax_rate_shift).clamp(0.0, 1.0 - 1e-9);
    let f = debt_face;
    let t = maturity;

    match model {
        StressModelKind::Merton => {
            let (equity_market, debt_market, dd, edf, lgd, spread) =
                price_merton_stress_fast(v, sigma, f, t, r, delta, asset_drift);
            Ok(FirmScenarioMetrics {
                breached: false,
                debt_market,
                equity_market,
                dd,
                edf,
                lgd,
                spread,
            })
        }
        StressModelKind::BlackCox => {
            let k = barrier_to_face * f * scenario.barrier_multiplier;
            let val = price_black_cox(&BlackCoxParams {
                asset_value: v,
                asset_vol: sigma,
                debt_face: f,
                barrier: k,
                barrier_growth,
                maturity: t,
                risk_free_rate: r,
                payout_yield: delta,
                bankruptcy_cost: alpha,
                asset_drift: Some(asset_drift),
            })?;

            let dd = if val.barrier_breached || val.pd_total_p >= 1.0 - 1e-15 {
                ((v / val.initial_barrier).ln()
                    + (asset_drift - delta - barrier_growth - 0.5 * sigma * sigma) * t)
                    / (sigma * t.sqrt())
            } else if val.pd_total_p <= 1e-300 {
                ((v / f.max(k)).ln() + (asset_drift - delta - 0.5 * sigma * sigma) * t)
                    / (sigma * t.sqrt())
            } else {
                -norm_inv_cdf_fast(val.pd_total_p)
            };

            let lgd = if val.barrier_breached {
                (1.0 - (1.0 - alpha) * v / f).clamp(0.0, 1.0)
            } else if val.pd_total_q > 1e-15 {
                let pv_f = f * (-r * t).exp();
                ((1.0 - val.debt_value / pv_f) / val.pd_total_q).clamp(0.0, 1.0)
            } else {
                alpha
            };

            let spread = if val.credit_spread.is_finite() {
                val.credit_spread
            } else {
                0.0
            };

            Ok(FirmScenarioMetrics {
                breached: val.barrier_breached,
                debt_market: val.debt_value,
                equity_market: val.equity_value,
                dd,
                edf: val.pd_total_p,
                lgd,
                spread,
            })
        }
        StressModelKind::LelandPerpetual => {
            let r_pos = require_positive("stressed_risk_free_rate", r)?;
            let vb = leland_endogenous_boundary(r_pos, delta, sigma, coupon, tau)?;
            let dd = ((v / vb).ln() + (asset_drift - delta - 0.5 * sigma * sigma) * t)
                / (sigma * t.sqrt());
            if v <= vb {
                let recovery = (1.0 - alpha) * v;
                let lgd = (1.0 - recovery / f).clamp(0.0, 1.0);
                let spread = if recovery > 0.0 {
                    (coupon / recovery - r_pos).max(0.0)
                } else {
                    0.0
                };
                Ok(FirmScenarioMetrics {
                    breached: true,
                    debt_market: recovery,
                    equity_market: 0.0,
                    dd,
                    edf: 1.0,
                    lgd,
                    spread,
                })
            } else {
                let val = price_leland(&LelandParams {
                    asset_value: v,
                    asset_vol: sigma,
                    risk_free_rate: r_pos,
                    payout_yield: delta,
                    coupon,
                    tax_rate: tau,
                    bankruptcy_cost: alpha,
                    covenant: LelandCovenant::Unprotected,
                })?;
                let edf = leland_horizon_default_prob(v, vb, sigma, t, asset_drift - delta)?;
                let lgd = (1.0 - (1.0 - alpha) * vb / f).clamp(0.0, 1.0);
                Ok(FirmScenarioMetrics {
                    breached: false,
                    debt_market: val.debt_value,
                    equity_market: val.equity_value,
                    dd,
                    edf,
                    lgd,
                    spread: val.credit_spread,
                })
            }
        }
    }
}

/// Runs a parallel multi-firm credit-cycle stress sweep over a contiguous [`FlatStressPortfolio`]
/// using `std::thread::scope` with zero per-firm allocations.
pub fn run_stress_sweep_flat(
    portfolio: &FlatStressPortfolio,
    scenarios: &[StressScenario],
    config: &StressSweepConfig,
) -> Result<Vec<ScenarioSummary>> {
    config.validate()?;
    portfolio.validate()?;
    if scenarios.is_empty() {
        return Err(MertonError::InvalidInput {
            name: "scenarios",
            reason: "scenario list must not be empty".to_string(),
        });
    }
    for scenario in scenarios {
        scenario.validate()?;
    }

    let quad = VasicekQuad::new(config.vasicek_correlation, config.tail_confidence)?;
    let n_firms = portfolio.len();
    let n_scenarios = scenarios.len();
    let workers = resolve_thread_count(config.num_threads, n_firms);
    let chunk_size = n_firms.div_ceil(workers);

    let quad_ref = &quad;
    let worker_results: Vec<Result<Vec<ScenarioAccumulator>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk_idx in 0..workers {
            let start = chunk_idx * chunk_size;
            if start >= n_firms {
                break;
            }
            let end = (start + chunk_size).min(n_firms);
            let len = end - start;
            handles.push(scope.spawn(move || -> Result<Vec<ScenarioAccumulator>> {
                let mut accs: Vec<ScenarioAccumulator> = (0..n_scenarios)
                    .map(|_| ScenarioAccumulator::with_capacity(len))
                    .collect();

                for (s_idx, scenario) in scenarios.iter().enumerate() {
                    let acc = &mut accs[s_idx];
                    for i in start..end {
                        let f = portfolio.debt_face[i];
                        let m = eval_firm_scenario_scalar(
                            portfolio.asset_value[i],
                            portfolio.asset_vol[i],
                            f,
                            portfolio.maturity[i],
                            portfolio.risk_free_rate[i],
                            portfolio.payout_yield[i],
                            portfolio.asset_drift[i],
                            portfolio.cycle_beta[i],
                            portfolio.barrier_to_face[i],
                            portfolio.barrier_growth[i],
                            portfolio.coupon[i],
                            portfolio.tax_rate[i],
                            portfolio.bankruptcy_cost[i],
                            scenario,
                            config.model,
                        )?;
                        if m.breached {
                            acc.breached_count += 1;
                        }
                        acc.total_debt_face.add(f);
                        acc.total_debt_market.add(m.debt_market);
                        acc.total_equity_market.add(m.equity_market);
                        acc.sum_dd.add(m.dd);
                        acc.sum_edf.add(m.edf);
                        acc.debt_weighted_edf_num.add(f * m.edf);
                        acc.debt_weighted_spread_num.add(f * m.spread);
                        acc.expected_loss.add(f * m.edf * m.lgd);
                        if m.dd < config.distress_dd_threshold {
                            acc.debt_at_risk_dd_num.add(f);
                        }
                        if m.edf > config.distress_pd_threshold {
                            acc.debt_at_risk_pd_num.add(f);
                        }
                        let (pd_var, pd_es) = quad_ref.var_and_es_pd(m.edf);
                        acc.vasicek_var.add(f * m.lgd * pd_var);
                        acc.vasicek_es.add(f * m.lgd * pd_es);
                        acc.dds.push(m.dd);
                    }
                }
                Ok(accs)
            }));
        }

        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => out.push(res),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker thread panicked in stress::run_stress_sweep_flat".to_string(),
                })),
            }
        }
        out
    });

    // Deterministic reduction in fixed chunk index order 0..workers.
    let mut merged: Vec<ScenarioAccumulator> = (0..n_scenarios)
        .map(|_| ScenarioAccumulator::with_capacity(n_firms))
        .collect();
    for res in worker_results {
        let local_accs = res?;
        for (dst, src) in merged.iter_mut().zip(local_accs) {
            dst.merge(src);
        }
    }

    let mut summaries = Vec::with_capacity(n_scenarios);
    let nf = n_firms as f64;
    for (s_idx, mut acc) in merged.into_iter().enumerate() {
        let mid = n_firms / 2;
        let (left, med_hi, _) = acc.dds.select_nth_unstable_by(mid, f64::total_cmp);
        let median_dd = if n_firms % 2 == 1 {
            *med_hi
        } else {
            let mut left_max = f64::NEG_INFINITY;
            for &v in left.iter() {
                if v.total_cmp(&left_max).is_gt() {
                    left_max = v;
                }
            }
            0.5 * (left_max + *med_hi)
        };

        let total_f = acc.total_debt_face.total();
        summaries.push(ScenarioSummary {
            scenario_name: scenarios[s_idx].name.clone(),
            firm_count: n_firms,
            breached_count: acc.breached_count,
            total_debt_face: total_f,
            total_debt_market: acc.total_debt_market.total(),
            total_equity_market: acc.total_equity_market.total(),
            mean_dd: acc.sum_dd.total() / nf,
            median_dd,
            mean_edf: acc.sum_edf.total() / nf,
            debt_weighted_edf: acc.debt_weighted_edf_num.total() / total_f,
            debt_weighted_spread: acc.debt_weighted_spread_num.total() / total_f,
            expected_loss: acc.expected_loss.total(),
            debt_at_risk_dd_share: acc.debt_at_risk_dd_num.total() / total_f,
            debt_at_risk_pd_share: acc.debt_at_risk_pd_num.total() / total_f,
            vasicek_credit_var: acc.vasicek_var.total(),
            vasicek_expected_shortfall: acc.vasicek_es.total(),
        });
    }

    Ok(summaries)
}

/// Runs a parallel multi-firm credit-cycle stress sweep over all `scenarios` using `std::thread::scope`.
///
/// Worker threads process disjoint firm chunks into thread-local compensated accumulators and
/// merge in fixed index order for bit-deterministic portfolio summaries.
pub fn run_stress_sweep(
    firms: &[FirmStressProfile],
    scenarios: &[StressScenario],
    config: &StressSweepConfig,
) -> Result<Vec<ScenarioSummary>> {
    config.validate()?;
    if firms.is_empty() {
        return Err(MertonError::InvalidInput {
            name: "firms",
            reason: "firm portfolio must not be empty".to_string(),
        });
    }
    if scenarios.is_empty() {
        return Err(MertonError::InvalidInput {
            name: "scenarios",
            reason: "scenario list must not be empty".to_string(),
        });
    }
    let flat = FlatStressPortfolio::from_profiles(firms)?;
    run_stress_sweep_flat(&flat, scenarios, config)
}
