//! Merton (1974) structural credit risk model: forward valuation, analytical Greeks,
//! credit spreads, and exact 2×2 Newton–Raphson inversion of latent asset value `V`
//! and asset volatility `sigma_A`.
//!
//! Reference: Merton, R. C. (1974), *Journal of Finance*, 29(2), 449–470.
//! Mathematical derivation: `docs/MATH_SPEC.md`, Section 2.

use std::thread;

use crate::error::{require_finite, require_non_negative, require_positive, MertonError, Result};
use crate::linalg::solve_2x2;
use crate::math::{
    brent_root, erfcx_fast, log_norm_cdf_fast, norm_cdf_fast, norm_cdf_sf_ext_fast, norm_pdf,
    norm_sf_fast, resolve_thread_count, RootConfig, INV_SQRT_2, INV_SQRT_2PI,
};

/// Forward valuation inputs for the Merton (1974) zero-coupon corporate debt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonParams {
    /// Total unlevered firm asset value `V > 0`.
    pub asset_value: f64,
    /// Instantaneous asset volatility `sigma_A > 0` (annualized).
    pub asset_vol: f64,
    /// Debt face value / default point `F > 0`.
    pub debt_face: f64,
    /// Debt maturity / default horizon `T > 0` (years).
    pub maturity: f64,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta >= 0` (0.0 in standard Merton 1974).
    pub payout_yield: f64,
    /// Optional physical expected asset return `mu_A` for `P`-measure DD and EDF.
    pub asset_drift: Option<f64>,
}

impl MertonParams {
    /// Validates finiteness and domain constraints on all Merton parameters.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("debt_face", self.debt_face)?;
        require_positive("maturity", self.maturity)?;
        require_finite("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        if let Some(mu) = self.asset_drift {
            require_finite("asset_drift", mu)?;
        }
        Ok(())
    }
}

/// Analytical Black–Scholes–Merton equity sensitivities (Greeks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonGreeks {
    /// Equity delta `dE / dV = exp(-delta * T) * Phi(d1)`.
    pub delta: f64,
    /// Equity gamma `d^2E / dV^2`.
    pub gamma: f64,
    /// Equity vega `dE / d(sigma_A)`.
    pub vega: f64,
    /// Equity rho `dE / dr`.
    pub rho: f64,
    /// Equity theta `-dE / dT`.
    pub theta: f64,
}

/// Complete forward valuation output of the Merton (1974) structural model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonValuation {
    /// Market value of equity `E`.
    pub equity_value: f64,
    /// Market value of risky zero-coupon debt `D`.
    pub debt_value: f64,
    /// Implied instantaneous equity volatility `sigma_E`.
    pub equity_vol: f64,
    /// Black–Scholes `d1`.
    pub d1: f64,
    /// Black–Scholes `d2` (equals risk-neutral distance-to-default `DD_Q`).
    pub d2: f64,
    /// Risk-neutral distance-to-default `DD_Q = d2`.
    pub dd_q: f64,
    /// Risk-neutral default probability `PD_Q = Phi(-d2)`.
    pub pd_q: f64,
    /// Physical distance-to-default `DD_P` (equals `DD_Q` if `asset_drift` is `None`).
    pub dd_p: f64,
    /// Physical expected default frequency `EDF_P = Phi(-DD_P)`.
    pub edf_p: f64,
    /// Continuously compounded risky debt yield `y = -(1/T) * ln(D / F)`.
    pub debt_yield: f64,
    /// Credit spread `s = y - r`.
    pub credit_spread: f64,
    /// Risk-neutral expected loss given default `LGD_Q in (0, 1)`.
    pub lgd_q: f64,
    /// Quasi-leverage ratio `F * exp(-r*T) / (V * exp(-delta*T))`.
    pub quasi_leverage: f64,
    /// Analytical equity Greeks.
    pub greeks: MertonGreeks,
}

/// Observable market inputs for solving the Merton (1974) 2×2 inverse system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonInverseInput {
    /// Observed market value of equity `E_obs > 0`.
    pub equity_value: f64,
    /// Observed annualized equity volatility `sigma_E > 0`.
    pub equity_vol: f64,
    /// Face value of debt / default point `F > 0`.
    pub debt_face: f64,
    /// Horizon / debt maturity `T > 0` (years).
    pub maturity: f64,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta >= 0`.
    pub payout_yield: f64,
    /// Optional physical expected asset return `mu_A` for reporting `DD_P` and `EDF_P`.
    pub asset_drift: Option<f64>,
}

impl MertonInverseInput {
    /// Validates finiteness and positivity constraints on observable market inputs.
    pub fn validate(&self) -> Result<()> {
        require_positive("equity_value", self.equity_value)?;
        require_positive("equity_vol", self.equity_vol)?;
        require_positive("debt_face", self.debt_face)?;
        require_positive("maturity", self.maturity)?;
        require_finite("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        if let Some(mu) = self.asset_drift {
            require_finite("asset_drift", mu)?;
        }
        Ok(())
    }
}

/// Configuration for the exact 2×2 Newton–Raphson Merton inverse solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonSolverConfig {
    /// Relative residual tolerance on scaled equations `(f1 / E, f2 / (sigma_E * E))`.
    pub residual_tol: f64,
    /// Step tolerance on log-parameter updates `max(|d ln V|, |d ln sigma_A|)`.
    pub step_tol: f64,
    /// Maximum 2×2 Newton–Raphson iterations before safeguarded 1D Brent fallback.
    pub max_iter: usize,
    /// Condition-number threshold above which the 1D analytic bracket fallback activates.
    pub cond_fallback_threshold: f64,
}

impl Default for MertonSolverConfig {
    fn default() -> Self {
        Self {
            residual_tol: 1e-12,
            step_tol: 1e-12,
            max_iter: 64,
            cond_fallback_threshold: 1e12,
        }
    }
}

/// Solver method that produced the converged inverse Merton solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MertonSolverMethod {
    /// Exact 2×2 damped Newton–Raphson in log-transformed coordinates.
    Newton2x2,
    /// Exact 1D bracketed Brent reduction over `(sigma_A_min, sigma_E)` with Newton polish.
    BracketedBrent1dFallback,
}

/// Converged solution from the Merton (1974) inverse solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonInverseSolution {
    /// Implied firm asset value `V*`.
    pub asset_value: f64,
    /// Implied asset volatility `sigma_A*`.
    pub asset_vol: f64,
    /// Full forward valuation evaluated at `(V*, sigma_A*)`.
    pub valuation: MertonValuation,
    /// Final infinity-norm of scaled residuals `max(|f1 / E|, |f2 / (sigma_E * E)|)`.
    pub residual_norm: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Exact determinant of the unscaled 2×2 Jacobian at the solution.
    pub jacobian_det: f64,
    /// Which solver path converged.
    pub method: MertonSolverMethod,
}

/// Fast precomputed core Black–Scholes equity evaluator for validated finite inputs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bs_equity_precomp(
    v: f64,
    f: f64,
    t: f64,
    r_minus_delta: f64,
    s_sqrt_t: f64,
    half_s2: f64,
    disc_d: f64,
    disc_r: f64,
) -> (f64, f64, f64, f64, f64) {
    let ln_v_f = (v / f).ln();
    bs_equity_precomp_ln(
        v,
        f,
        t,
        ln_v_f,
        r_minus_delta,
        s_sqrt_t,
        half_s2,
        disc_d,
        disc_r,
    )
}

/// Fast precomputed core Black–Scholes equity evaluator accepting precomputed `ln(V / F)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bs_equity_precomp_ln(
    v: f64,
    f: f64,
    t: f64,
    ln_v_f: f64,
    r_minus_delta: f64,
    s_sqrt_t: f64,
    half_s2: f64,
    disc_d: f64,
    disc_r: f64,
) -> (f64, f64, f64, f64, f64) {
    let d1 = (ln_v_f + (r_minus_delta + half_s2) * t) / s_sqrt_t;
    let d2 = d1 - s_sqrt_t;
    let phi_d1 = norm_cdf_fast(d1);
    let phi_d2 = norm_cdf_fast(d2);

    let equity = if d1 < -3.0 {
        // Cancellation-free deep out-of-the-money call using V*e^{-delta T}*phi(d1) = F*e^{-r T}*phi(d2).
        let exp_arg = -0.5 * d1 * d1;
        if exp_arg < -745.0 {
            0.0
        } else {
            let ex1 = erfcx_fast(-d1 * INV_SQRT_2);
            let ex2 = erfcx_fast(-d2 * INV_SQRT_2);
            (0.5 * v * disc_d * exp_arg.exp() * (ex1 - ex2)).max(0.0)
        }
    } else {
        (v * disc_d * phi_d1 - f * disc_r * phi_d2).max(0.0)
    };

    (equity, d1, d2, phi_d1, phi_d2)
}

/// Fast crate-internal Merton (1974) stress evaluator skipping redundant validation and unused Greeks.
/// Returns `(equity_value, debt_value, dd_p, edf_p, lgd_q, credit_spread)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn price_merton_stress_fast(
    v: f64,
    sigma: f64,
    f: f64,
    t: f64,
    r: f64,
    delta_yield: f64,
    asset_drift: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let sqrt_t = t.sqrt();
    let s_sqrt_t = sigma * sqrt_t;
    let half_s2 = 0.5 * sigma * sigma;
    let disc_d = (-delta_yield * t).exp();
    let disc_r = (-r * t).exp();
    let ln_v_f = (v / f).ln();
    let r_minus_d = r - delta_yield;
    let d1 = (ln_v_f + (r_minus_d + half_s2) * t) / s_sqrt_t;
    let d2 = d1 - s_sqrt_t;
    let (phi_d1, sf_d1, exp_d1, ex_d1_abs) = norm_cdf_sf_ext_fast(d1);
    let (phi_d2, _, exp_d2, ex_d2_abs) = norm_cdf_sf_ext_fast(d2);

    let equity_value = if d1 < -3.0 {
        if exp_d1 == 0.0 {
            0.0
        } else {
            (0.5 * v * disc_d * exp_d1 * (ex_d1_abs - ex_d2_abs)).max(0.0)
        }
    } else {
        (v * disc_d * phi_d1 - f * disc_r * phi_d2).max(0.0)
    };
    let debt_value = f * disc_r * phi_d2 + v * disc_d * sf_d1;
    let ln_d_lev = -ln_v_f - r_minus_d * t;

    let credit_spread = if d2 > 2.0 {
        if exp_d2 == 0.0 {
            0.0
        } else {
            // d2 > 2.0 and d1 > d2 > 0, so ex_d*_abs == erfcx(d* / sqrt(2)).
            let diff = 0.5 * exp_d2 * (ex_d1_abs - ex_d2_abs);
            (-diff.ln_1p() / t).max(0.0)
        }
    } else {
        -(debt_value / f).ln() / t - r
    };

    let lgd_q = if d2 > 1.0 {
        (1.0 - ex_d1_abs / ex_d2_abs).clamp(0.0, 1.0)
    } else {
        let log_ratio = -ln_d_lev + log_norm_cdf_fast(-d1) - log_norm_cdf_fast(-d2);
        (1.0 - log_ratio.exp()).clamp(0.0, 1.0)
    };

    let dd_p = (ln_v_f + (asset_drift - delta_yield - half_s2) * t) / s_sqrt_t;
    let edf_p = norm_sf_fast(dd_p);

    (equity_value, debt_value, dd_p, edf_p, lgd_q, credit_spread)
}

/// Evaluates `E_BS(V, sigma_A)` with cancellation-free far-left tail handling.
#[inline]
fn bs_equity_core(
    v: f64,
    sigma: f64,
    f: f64,
    t: f64,
    r: f64,
    delta: f64,
) -> (f64, f64, f64, f64, f64) {
    let sqrt_t = t.sqrt();
    let s_sqrt_t = sigma * sqrt_t;
    let half_s2 = 0.5 * sigma * sigma;
    let disc_d = (-delta * t).exp();
    let disc_r = (-r * t).exp();
    bs_equity_precomp(v, f, t, r - delta, s_sqrt_t, half_s2, disc_d, disc_r)
}

/// Evaluates the forward Merton (1974) model for equity, debt, credit spread, DD, EDF, and Greeks.
pub fn price_merton(params: &MertonParams) -> Result<MertonValuation> {
    params.validate()?;

    let v = params.asset_value;
    let sigma = params.asset_vol;
    let f = params.debt_face;
    let t = params.maturity;
    let r = params.risk_free_rate;
    let delta_yield = params.payout_yield;

    let sqrt_t = t.sqrt();
    let s_sqrt_t = sigma * sqrt_t;
    let half_s2 = 0.5 * sigma * sigma;
    let disc_d = (-delta_yield * t).exp();
    let disc_r = (-r * t).exp();
    let ln_v_f = (v / f).ln();
    let r_minus_d = r - delta_yield;
    let d1 = (ln_v_f + (r_minus_d + half_s2) * t) / s_sqrt_t;
    let d2 = d1 - s_sqrt_t;
    let (phi_d1, sf_d1, exp_d1, ex_d1_abs) = norm_cdf_sf_ext_fast(d1);
    let (phi_d2, sf_d2, exp_d2, ex_d2_abs) = norm_cdf_sf_ext_fast(d2);
    let equity_value = if d1 < -3.0 {
        if exp_d1 == 0.0 {
            0.0
        } else {
            (0.5 * v * disc_d * exp_d1 * (ex_d1_abs - ex_d2_abs)).max(0.0)
        }
    } else {
        (v * disc_d * phi_d1 - f * disc_r * phi_d2).max(0.0)
    };
    let pdf_d1 = INV_SQRT_2PI * exp_d1;

    let debt_value = f * disc_r * phi_d2 + v * disc_d * sf_d1;
    let quasi_leverage = (f * disc_r) / (v * disc_d);
    let ln_d_lev = -ln_v_f - r_minus_d * t;

    // Cancellation-free credit spread evaluation reusing erfcx(|d|/sqrt(2)) from Cody pass.
    let (debt_yield, credit_spread) = if d2 > 2.0 {
        if exp_d2 == 0.0 {
            (r, 0.0)
        } else {
            let diff = 0.5 * exp_d2 * (ex_d1_abs - ex_d2_abs);
            let s = (-diff.ln_1p() / t).max(0.0);
            (r + s, s)
        }
    } else {
        let y = -(debt_value / f).ln() / t;
        (y, y - r)
    };

    // Risk-neutral LGD_Q = 1 - (1 / d_lev) * Phi(-d1) / Phi(-d2), exact in extreme tails.
    let lgd_q = if d2 > 1.0 {
        (1.0 - ex_d1_abs / ex_d2_abs).clamp(0.0, 1.0)
    } else {
        let log_ratio = -ln_d_lev + log_norm_cdf_fast(-d1) - log_norm_cdf_fast(-d2);
        (1.0 - log_ratio.exp()).clamp(0.0, 1.0)
    };

    let dd_q = d2;
    let pd_q = sf_d2;
    let (dd_p, edf_p) = match params.asset_drift {
        Some(mu) => {
            let d = (ln_v_f + (mu - delta_yield - half_s2) * t) / s_sqrt_t;
            (d, norm_sf_fast(d))
        }
        None => (dd_q, pd_q),
    };

    let delta = disc_d * phi_d1;
    let gamma = disc_d * pdf_d1 / (v * s_sqrt_t);
    let vega = v * disc_d * pdf_d1 * sqrt_t;
    let rho = f * t * disc_r * phi_d2;
    let theta = -(v * disc_d * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * f * disc_r * phi_d2
        + delta_yield * v * disc_d * phi_d1;

    let equity_vol = if equity_value > 0.0 {
        (v * delta / equity_value) * sigma
    } else {
        0.0
    };

    Ok(MertonValuation {
        equity_value,
        debt_value,
        equity_vol,
        d1,
        d2,
        dd_q,
        pd_q,
        dd_p,
        edf_p,
        debt_yield,
        credit_spread,
        lgd_q,
        quasi_leverage,
        greeks: MertonGreeks {
            delta,
            gamma,
            vega,
            rho,
            theta,
        },
    })
}

/// Computes the exact 2×2 Merton analytical Jacobian `J(V, sigma_A)` (MATH_SPEC Section 2.2).
pub fn merton_jacobian(params: &MertonParams) -> Result<[[f64; 2]; 2]> {
    params.validate()?;

    let v = params.asset_value;
    let sigma = params.asset_vol;
    let f = params.debt_face;
    let t = params.maturity;
    let r = params.risk_free_rate;
    let delta = params.payout_yield;

    let sqrt_t = t.sqrt();
    let s_sqrt_t = sigma * sqrt_t;
    let d1 = ((v / f).ln() + (r - delta + 0.5 * sigma * sigma) * t) / s_sqrt_t;
    let d2 = d1 - s_sqrt_t;
    let disc_d = (-delta * t).exp();
    let phi_d1 = norm_cdf_fast(d1);
    let pdf_d1 = norm_pdf(d1);

    let j11 = disc_d * phi_d1;
    let j12 = v * disc_d * pdf_d1 * sqrt_t;
    let j21 = disc_d * (sigma * phi_d1 + pdf_d1 / sqrt_t);
    let j22 = v * disc_d * (phi_d1 - d2 * pdf_d1);

    Ok([[j11, j12], [j21, j22]])
}

/// Cached Black–Scholes state produced by a single fused residual evaluation.
#[derive(Clone, Copy)]
struct BsEvalState {
    res: [f64; 2],
    e_model: f64,
    d1: f64,
    d2: f64,
    phi_d1: f64,
    sf_d1: f64,
    phi_d2: f64,
    sf_d2: f64,
    exp_d1: f64,
    exp_d2: f64,
    ex_d1_abs: f64,
    ex_d2_abs: f64,
}

/// Precomputed invariant constants across Newton–Raphson iterations of a single 2×2 solve.
#[derive(Clone, Copy)]
struct MertonInversePrecomp {
    f: f64,
    ln_f: f64,
    t: f64,
    r: f64,
    delta: f64,
    r_minus_delta: f64,
    sqrt_t: f64,
    inv_sqrt_t: f64,
    disc_d: f64,
    inv_disc_d: f64,
    disc_r: f64,
    pv_f: f64,
    e_obs: f64,
    inv_e_obs: f64,
    se_obs: f64,
    se_e_obs: f64,
    inv_se_e_obs: f64,
}

impl MertonInversePrecomp {
    #[inline]
    fn from_input(input: &MertonInverseInput) -> Self {
        let t = input.maturity;
        let r = input.risk_free_rate;
        let delta = input.payout_yield;
        let sqrt_t = if t == 1.0 { 1.0 } else { t.sqrt() };
        let disc_d = (-delta * t).exp();
        let disc_r = (-r * t).exp();
        let f = input.debt_face;
        let e_obs = input.equity_value;
        let se_obs = input.equity_vol;
        let se_e_obs = se_obs * e_obs;
        Self {
            f,
            ln_f: f.ln(),
            t,
            r,
            delta,
            r_minus_delta: r - delta,
            sqrt_t,
            inv_sqrt_t: 1.0 / sqrt_t,
            disc_d,
            inv_disc_d: 1.0 / disc_d,
            disc_r,
            pv_f: f * disc_r,
            e_obs,
            inv_e_obs: 1.0 / e_obs,
            se_obs,
            se_e_obs,
            inv_se_e_obs: 1.0 / se_e_obs,
        }
    }

    /// Evaluates scaled residuals and full reusable BS state in a single fused Cody pass per `d_i`.
    #[inline]
    fn eval_state_ln(&self, v: f64, ln_v: f64, sigma: f64) -> BsEvalState {
        let s_sqrt_t = sigma * self.sqrt_t;
        let half_s2 = 0.5 * sigma * sigma;
        let d1 = (ln_v - self.ln_f + (self.r_minus_delta + half_s2) * self.t) / s_sqrt_t;
        let d2 = d1 - s_sqrt_t;
        let (phi_d1, sf_d1, exp_d1, ex_d1_abs) = norm_cdf_sf_ext_fast(d1);
        let (phi_d2, sf_d2, exp_d2, ex_d2_abs) = norm_cdf_sf_ext_fast(d2);

        let pv_v = v * self.disc_d;
        let e_model = if d1 < -3.0 {
            if exp_d1 == 0.0 {
                0.0
            } else {
                (0.5 * pv_v * exp_d1 * (ex_d1_abs - ex_d2_abs)).max(0.0)
            }
        } else {
            (pv_v * phi_d1 - self.pv_f * phi_d2).max(0.0)
        };

        let f1 = (e_model - self.e_obs) * self.inv_e_obs;
        let f2 = (pv_v * phi_d1 * sigma - self.se_e_obs) * self.inv_se_e_obs;
        BsEvalState {
            res: [f1, f2],
            e_model,
            d1,
            d2,
            phi_d1,
            sf_d1,
            phi_d2,
            sf_d2,
            exp_d1,
            exp_d2,
            ex_d1_abs,
            ex_d2_abs,
        }
    }

    /// Builds the scaled log-coordinate 2×2 Jacobian reusing `exp(-0.5 * d1^2)` from [`BsEvalState`].
    #[inline]
    fn jacobian_scaled_from_state(&self, v: f64, sigma: f64, st: &BsEvalState) -> [[f64; 2]; 2] {
        let pdf_d1 = INV_SQRT_2PI * st.exp_d1;
        let pv_v = v * self.disc_d;
        let p1 = pv_v * st.phi_d1;
        let q1 = pv_v * pdf_d1;
        let jt11 = p1 * self.inv_e_obs;
        let jt12 = q1 * (sigma * self.sqrt_t) * self.inv_e_obs;
        let jt21 = (p1 * sigma + q1 * self.inv_sqrt_t) * self.inv_se_e_obs;
        let jt22 = (p1 - st.d2 * q1) * sigma * self.inv_se_e_obs;
        [[jt11, jt12], [jt21, jt22]]
    }

    /// Computes exact unscaled 2×2 Jacobian determinant from cached [`BsEvalState`].
    #[inline]
    fn unscaled_det_from_state(&self, v: f64, sigma: f64, st: &BsEvalState) -> f64 {
        let pdf_d1 = INV_SQRT_2PI * st.exp_d1;
        let j11 = self.disc_d * st.phi_d1;
        let j12 = v * self.disc_d * pdf_d1 * self.sqrt_t;
        let j21 = self.disc_d * (sigma * st.phi_d1 + pdf_d1 * self.inv_sqrt_t);
        let j22 = v * self.disc_d * (st.phi_d1 - st.d2 * pdf_d1);
        j11 * j22 - j12 * j21
    }

    /// Evaluates scaled residuals and scaled log-coordinate Jacobian at `(v, sigma)`.
    #[inline]
    fn eval_scaled_system(&self, v: f64, sigma: f64) -> ([f64; 2], [[f64; 2]; 2], f64) {
        let st = self.eval_state_ln(v, v.ln(), sigma);
        let jt = self.jacobian_scaled_from_state(v, sigma, &st);
        let det = self.unscaled_det_from_state(v, sigma, &st);
        (st.res, jt, det)
    }

    /// Computes lean `(dd_q, pd_q, dd_p, edf_p, credit_spread, lgd_q)` directly from cached [`BsEvalState`].
    #[inline]
    fn summary_from_state(
        &self,
        v: f64,
        ln_v: f64,
        sigma: f64,
        st: &BsEvalState,
        asset_drift: Option<f64>,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let s_sqrt_t = sigma * self.sqrt_t;
        let half_s2 = 0.5 * sigma * sigma;
        let ln_v_f = ln_v - self.ln_f;
        let debt_value = self.pv_f * st.phi_d2 + v * self.disc_d * st.sf_d1;
        let ln_d_lev = -ln_v_f - self.r_minus_delta * self.t;

        let credit_spread = if st.d2 > 2.0 {
            if st.exp_d2 == 0.0 {
                0.0
            } else {
                let diff = 0.5 * st.exp_d2 * (st.ex_d1_abs - st.ex_d2_abs);
                (-diff.ln_1p() / self.t).max(0.0)
            }
        } else {
            -(debt_value / self.f).ln() / self.t - self.r
        };

        let lgd_q = if st.d2 > 1.0 {
            (1.0 - st.ex_d1_abs / st.ex_d2_abs).clamp(0.0, 1.0)
        } else {
            let log_ratio = -ln_d_lev + log_norm_cdf_fast(-st.d1) - log_norm_cdf_fast(-st.d2);
            (1.0 - log_ratio.exp()).clamp(0.0, 1.0)
        };

        let dd_q = st.d2;
        let pd_q = st.sf_d2;
        let (dd_p, edf_p) = match asset_drift {
            Some(mu) => {
                let d = (ln_v_f + (mu - self.delta - half_s2) * self.t) / s_sqrt_t;
                (d, norm_sf_fast(d))
            }
            None => (dd_q, pd_q),
        };
        (dd_q, pd_q, dd_p, edf_p, credit_spread, lgd_q)
    }

    /// Builds full [`MertonValuation`] directly from cached [`BsEvalState`] (zero redundant CDF/PDF/erfcx calls).
    #[inline]
    fn valuation_from_state(
        &self,
        v: f64,
        ln_v: f64,
        sigma: f64,
        st: &BsEvalState,
        asset_drift: Option<f64>,
    ) -> MertonValuation {
        let s_sqrt_t = sigma * self.sqrt_t;
        let pdf_d1 = INV_SQRT_2PI * st.exp_d1;
        let pv_v = v * self.disc_d;
        let debt_value = self.pv_f * st.phi_d2 + pv_v * st.sf_d1;
        let quasi_leverage = self.pv_f / pv_v;
        let (dd_q, pd_q, dd_p, edf_p, credit_spread, lgd_q) =
            self.summary_from_state(v, ln_v, sigma, st, asset_drift);
        let debt_yield = self.r + credit_spread;

        let delta = self.disc_d * st.phi_d1;
        let gamma = self.disc_d * pdf_d1 / (v * s_sqrt_t);
        let vega = pv_v * pdf_d1 * self.sqrt_t;
        let rho = self.pv_f * self.t * st.phi_d2;
        let theta = -(pv_v * pdf_d1 * sigma) / (2.0 * self.sqrt_t) - self.r * self.pv_f * st.phi_d2
            + self.delta * pv_v * st.phi_d1;

        let equity_vol = if st.e_model > 0.0 {
            (v * delta / st.e_model) * sigma
        } else {
            0.0
        };

        MertonValuation {
            equity_value: st.e_model,
            debt_value,
            equity_vol,
            d1: st.d1,
            d2: st.d2,
            dd_q,
            pd_q,
            dd_p,
            edf_p,
            debt_yield,
            credit_spread,
            lgd_q,
            quasi_leverage,
            greeks: MertonGreeks {
                delta,
                gamma,
                vega,
                rho,
                theta,
            },
        }
    }
}

/// Exact 1D analytic reduction (Theorem 2.2) parameterized by `d2` for overflow-free
/// global convergence across extreme distress and near-zero-leverage regimes.
fn solve_merton_1d_fallback(
    pre: &MertonInversePrecomp,
    config: &MertonSolverConfig,
) -> Result<(f64, f64, usize)> {
    let pv_f = pre.f * pre.disc_r;
    let ratio_f_e = pv_f / pre.e_obs;
    let ln_f = pre.f.ln();
    let ln_pv_f = ln_f - pre.r * pre.t;
    let target_ln = pre.se_e_obs.ln();

    // Residual psi(d2) = ln(V(d2)*e^{-delta*T}*Phi(d1)*sigma_A(d2)) - ln(sigma_E * E_obs).
    let psi = |d2: f64| -> Result<f64> {
        let phi_d2 = norm_cdf_fast(d2);
        let sigma_a = pre.se_obs / (1.0 + ratio_f_e * phi_d2);
        let s = sigma_a * pre.sqrt_t;
        let d1 = d2 + s;
        let log_term = if d1 < -1.0 {
            let ex = erfcx_fast(-d1 * INV_SQRT_2);
            -0.5 * d2 * d2 + (0.5 * ex).ln()
        } else {
            d2 * s + 0.5 * s * s + log_norm_cdf_fast(d1)
        };
        Ok(ln_pv_f + log_term + sigma_a.ln() - target_ln)
    };

    let mut lo = -8.0;
    let mut hi = 8.0;
    let mut f_lo = psi(lo)?;
    let mut f_hi = psi(hi)?;
    for _ in 0..32 {
        if f_lo <= 0.0 && f_hi >= 0.0 {
            break;
        }
        if f_lo > 0.0 {
            lo *= 2.0;
            f_lo = psi(lo)?;
        }
        if f_hi < 0.0 {
            hi *= 2.0;
            f_hi = psi(hi)?;
        }
    }

    let root = brent_root(
        psi,
        lo,
        hi,
        RootConfig {
            abs_tol: 1e-14,
            rel_tol: 1e-14,
            fn_tol: config.residual_tol.min(1e-13),
            max_iter: 200,
        },
    )?;

    let d2_star = root.root;
    let phi_d2 = norm_cdf_fast(d2_star);
    let mut sigma_a = pre.se_obs / (1.0 + ratio_f_e * phi_d2);
    let ln_v = ln_f - pre.r_minus_delta * pre.t
        + d2_star * sigma_a * pre.sqrt_t
        + 0.5 * sigma_a * sigma_a * pre.t;
    let mut v = ln_v.exp();

    let mut total_iters = root.iterations;
    for _ in 0..4 {
        let (res, jt, _) = pre.eval_scaled_system(v, sigma_a);
        let res_inf = res[0].abs().max(res[1].abs());
        if res_inf <= config.residual_tol * 0.1 {
            break;
        }
        let Ok(sol) = solve_2x2(jt, [-res[0], -res[1]]) else {
            break;
        };
        if sol.cond_estimate > config.cond_fallback_threshold {
            break;
        }
        let step_inf = sol.x[0].abs().max(sol.x[1].abs());
        if step_inf > 1.0 {
            break;
        }
        let v_try = (v.ln() + sol.x[0]).exp();
        let s_try = (sigma_a.ln() + sol.x[1]).exp();
        if v_try.is_finite() && s_try.is_finite() && v_try > 0.0 && s_try > 0.0 {
            let (res_try, _, _) = pre.eval_scaled_system(v_try, s_try);
            if res_try[0].abs().max(res_try[1].abs()) < res_inf {
                v = v_try;
                sigma_a = s_try;
                total_iters += 1;
                continue;
            }
        }
        break;
    }

    Ok((v, sigma_a, total_iters))
}

/// Internal result struct from the core 2×2 Newton–Raphson solver.
struct MertonCoreSolution {
    pre: MertonInversePrecomp,
    asset_value: f64,
    ln_v: f64,
    asset_vol: f64,
    final_st: BsEvalState,
    residual_norm: f64,
    iterations: usize,
    method: MertonSolverMethod,
}

/// Internal core 2×2 Newton–Raphson solver returning converged state without redundant recomputation.
fn solve_merton_2x2_core(
    input: &MertonInverseInput,
    config: &MertonSolverConfig,
) -> Result<MertonCoreSolution> {
    let pre = MertonInversePrecomp::from_input(input);
    let e_undisc = input.equity_value * pre.inv_disc_d;
    let v_init = e_undisc + pre.pv_f * pre.inv_disc_d;
    let sigma_init = (input.equity_vol * e_undisc / v_init).max(1e-6);

    let mut u = [v_init.ln(), sigma_init.ln()];
    let mut v = v_init;
    let mut sigma = sigma_init;
    let mut st = pre.eval_state_ln(v, u[0], sigma);
    let mut res_inf = st.res[0].abs().max(st.res[1].abs());
    let mut newton_converged = res_inf <= config.residual_tol;
    let mut iters_used = usize::from(newton_converged);

    if !newton_converged {
        for iter in 1..=config.max_iter {
            iters_used = iter;
            if !v.is_finite() || !sigma.is_finite() || v <= 0.0 || sigma <= 0.0 {
                break;
            }

            let jt = pre.jacobian_scaled_from_state(v, sigma, &st);
            let sol = match solve_2x2(jt, [-st.res[0], -st.res[1]]) {
                Ok(s) if s.cond_estimate <= config.cond_fallback_threshold => s,
                _ => break,
            };

            let mut du = sol.x;
            let raw_step = du[0].abs().max(du[1].abs());
            if raw_step > 4.0 {
                let scale = 4.0 / raw_step;
                du[0] *= scale;
                du[1] *= scale;
            }

            let merit = 0.5 * (st.res[0] * st.res[0] + st.res[1] * st.res[1]);
            let mut eta = 1.0;
            let mut accepted = false;
            let mut next_u = u;
            let mut next_v = v;
            let mut next_s = sigma;
            let mut next_st = st;
            let mut next_res_inf = res_inf;

            for _ in 0..30 {
                let cand = [u[0] + eta * du[0], u[1] + eta * du[1]];
                let vc = cand[0].exp();
                let sc = cand[1].exp();
                if vc.is_finite() && sc.is_finite() && vc > 0.0 && sc > 0.0 {
                    let cs = pre.eval_state_ln(vc, cand[0], sc);
                    let mc = 0.5 * (cs.res[0] * cs.res[0] + cs.res[1] * cs.res[1]);
                    let r_inf = cs.res[0].abs().max(cs.res[1].abs());
                    if mc <= (1.0 - 1e-4 * eta) * merit || r_inf <= config.residual_tol {
                        next_u = cand;
                        next_v = vc;
                        next_s = sc;
                        next_st = cs;
                        next_res_inf = r_inf;
                        accepted = true;
                        break;
                    }
                }
                eta *= 0.5;
            }

            if !accepted {
                break;
            }

            let step_inf = (next_u[0] - u[0]).abs().max((next_u[1] - u[1]).abs());
            u = next_u;
            v = next_v;
            sigma = next_s;
            st = next_st;
            res_inf = next_res_inf;

            let cond_floor = (v * pre.disc_d * pre.inv_e_obs) * 64.0 * f64::EPSILON;
            let eff_res_tol = config.residual_tol.max(cond_floor);
            if res_inf <= config.residual_tol
                && (step_inf <= config.step_tol || sol.cond_estimate * res_inf <= config.step_tol)
            {
                newton_converged = true;
                break;
            }
            if step_inf <= config.step_tol && res_inf <= eff_res_tol {
                newton_converged = true;
                break;
            }
        }
    }

    let (asset_value, ln_v, asset_vol, final_st, iterations, method, residual_norm) =
        if newton_converged {
            (
                v,
                u[0],
                sigma,
                st,
                iters_used,
                MertonSolverMethod::Newton2x2,
                res_inf,
            )
        } else {
            let (v_fb, s_fb, it_fb) = solve_merton_1d_fallback(&pre, config)?;
            let ln_v_fb = v_fb.ln();
            let st_fb = pre.eval_state_ln(v_fb, ln_v_fb, s_fb);
            let rn = st_fb.res[0].abs().max(st_fb.res[1].abs());
            (
                v_fb,
                ln_v_fb,
                s_fb,
                st_fb,
                it_fb,
                MertonSolverMethod::BracketedBrent1dFallback,
                rn,
            )
        };

    // Enforce requested residual_tol, bounded below only by IEEE-754 forward conditioning floor (eps * V / E).
    let cond_floor = (asset_value * pre.disc_d * pre.inv_e_obs) * 64.0 * f64::EPSILON;
    let eff_tol = config.residual_tol.max(cond_floor);
    if !residual_norm.is_finite() || residual_norm > eff_tol {
        return Err(MertonError::ConvergenceFailure {
            solver: "merton::solve_merton_2x2",
            iterations,
            residual: residual_norm,
        });
    }

    Ok(MertonCoreSolution {
        pre,
        asset_value,
        ln_v,
        asset_vol,
        final_st,
        residual_norm,
        iterations,
        method,
    })
}

/// Solves for latent `(V, sigma_A)` from observed `(E, sigma_E)` using exact 2×2 Newton–Raphson
/// with log-coordinate Armijo backtracking and guaranteed 1D analytic bracket fallback.
pub fn solve_merton_2x2(
    input: &MertonInverseInput,
    config: &MertonSolverConfig,
) -> Result<MertonInverseSolution> {
    input.validate()?;
    require_positive("residual_tol", config.residual_tol)?;
    require_positive("step_tol", config.step_tol)?;
    if config.max_iter == 0 {
        return Err(MertonError::InvalidInput {
            name: "max_iter",
            reason: "must be >= 1".to_string(),
        });
    }

    let core = solve_merton_2x2_core(input, config)?;
    let jacobian_det =
        core.pre
            .unscaled_det_from_state(core.asset_value, core.asset_vol, &core.final_st);
    let valuation = core.pre.valuation_from_state(
        core.asset_value,
        core.ln_v,
        core.asset_vol,
        &core.final_st,
        input.asset_drift,
    );

    Ok(MertonInverseSolution {
        asset_value: core.asset_value,
        asset_vol: core.asset_vol,
        valuation,
        residual_norm: core.residual_norm,
        iterations: core.iterations,
        jacobian_det,
        method: core.method,
    })
}

/// Solves a contiguous batch of Merton 2×2 inverse systems in parallel using `std::thread::scope`
/// directly into caller-allocated `out` (zero inner allocations).
pub fn solve_merton_batch_into(
    inputs: &[MertonInverseInput],
    config: &MertonSolverConfig,
    num_threads: usize,
    out: &mut [MertonInverseSolution],
) -> Result<()> {
    if inputs.len() != out.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("output slice of length {}", inputs.len()),
            actual: format!("output slice of length {}", out.len()),
        });
    }
    if inputs.is_empty() {
        return Ok(());
    }

    let workers = resolve_thread_count(num_threads, inputs.len());
    if workers == 1 {
        for (inp, slot) in inputs.iter().zip(out.iter_mut()) {
            *slot = solve_merton_2x2(inp, config)?;
        }
        return Ok(());
    }

    let chunk_size = inputs.len().div_ceil(workers);
    let results: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (in_chunk, out_chunk) in inputs.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (inp, slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = solve_merton_2x2(inp, config)?;
                }
                Ok(())
            }));
        }
        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in merton::solve_merton_batch_into"
                        .to_string(),
                })),
            }
        }
        joined
    });

    for r in results {
        r?;
    }
    Ok(())
}

/// Solves a contiguous batch of Merton 2×2 inverse systems in parallel using `std::thread::scope`.
pub fn solve_merton_batch_parallel(
    inputs: &[MertonInverseInput],
    config: &MertonSolverConfig,
    num_threads: usize,
) -> Result<Vec<MertonInverseSolution>> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let dummy_val = MertonValuation {
        equity_value: 0.0,
        debt_value: 0.0,
        equity_vol: 0.0,
        d1: 0.0,
        d2: 0.0,
        dd_q: 0.0,
        pd_q: 0.0,
        dd_p: 0.0,
        edf_p: 0.0,
        debt_yield: 0.0,
        credit_spread: 0.0,
        lgd_q: 0.0,
        quasi_leverage: 0.0,
        greeks: MertonGreeks {
            delta: 0.0,
            gamma: 0.0,
            vega: 0.0,
            rho: 0.0,
            theta: 0.0,
        },
    };
    let mut out = vec![
        MertonInverseSolution {
            asset_value: 0.0,
            asset_vol: 0.0,
            valuation: dummy_val,
            residual_norm: 0.0,
            iterations: 0,
            jacobian_det: 0.0,
            method: MertonSolverMethod::Newton2x2,
        };
        inputs.len()
    ];
    solve_merton_batch_into(inputs, config, num_threads, &mut out)?;
    Ok(out)
}

/// Evaluates forward Merton (1974) valuations across a contiguous slice in parallel via `std::thread::scope`.
pub fn price_merton_batch_parallel(
    params: &[MertonParams],
    num_threads: usize,
) -> Result<Vec<MertonValuation>> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let workers = resolve_thread_count(num_threads, params.len());
    if workers == 1 {
        let mut out = Vec::with_capacity(params.len());
        for p in params {
            out.push(price_merton(p)?);
        }
        return Ok(out);
    }

    let dummy = MertonValuation {
        equity_value: 0.0,
        debt_value: 0.0,
        equity_vol: 0.0,
        d1: 0.0,
        d2: 0.0,
        dd_q: 0.0,
        pd_q: 0.0,
        dd_p: 0.0,
        edf_p: 0.0,
        debt_yield: 0.0,
        credit_spread: 0.0,
        lgd_q: 0.0,
        quasi_leverage: 0.0,
        greeks: MertonGreeks {
            delta: 0.0,
            gamma: 0.0,
            vega: 0.0,
            rho: 0.0,
            theta: 0.0,
        },
    };
    let mut out = vec![dummy; params.len()];
    let chunk_size = params.len().div_ceil(workers);
    let results: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (in_chunk, out_chunk) in params.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (p, slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = price_merton(p)?;
                }
                Ok(())
            }));
        }
        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in merton::price_merton_batch_parallel"
                        .to_string(),
                })),
            }
        }
        joined
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Contiguous Structure-of-Arrays (SoA) batch of Merton (1974) 2×2 inverse inputs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatMertonInverseBatch {
    /// Observed equity values `E_obs > 0`.
    pub equity_value: Vec<f64>,
    /// Observed equity volatilities `sigma_E > 0`.
    pub equity_vol: Vec<f64>,
    /// Debt face values / default points `F > 0`.
    pub debt_face: Vec<f64>,
    /// Debt maturities `T > 0`.
    pub maturity: Vec<f64>,
    /// Continuously compounded risk-free rates `r`.
    pub risk_free_rate: Vec<f64>,
    /// Continuous firm payout yields `delta >= 0`.
    pub payout_yield: Vec<f64>,
    /// Optional physical asset drifts `mu_A` (if empty, `DD_P = DD_Q`).
    pub asset_drift: Vec<f64>,
}

impl FlatMertonInverseBatch {
    /// Pre-allocates contiguous columns with capacity `cap`.
    pub fn with_capacity(cap: usize, with_drift: bool) -> Self {
        Self {
            equity_value: Vec::with_capacity(cap),
            equity_vol: Vec::with_capacity(cap),
            debt_face: Vec::with_capacity(cap),
            maturity: Vec::with_capacity(cap),
            risk_free_rate: Vec::with_capacity(cap),
            payout_yield: Vec::with_capacity(cap),
            asset_drift: if with_drift {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
        }
    }

    /// Number of observations in the flat batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.equity_value.len()
    }

    /// Whether the batch is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.equity_value.is_empty()
    }
}

/// Contiguous Structure-of-Arrays (SoA) output of a parallel Merton 2×2 inverse solve.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatMertonInverseOutput {
    /// Implied firm asset values `V*`.
    pub asset_value: Vec<f64>,
    /// Implied asset volatilities `sigma_A*`.
    pub asset_vol: Vec<f64>,
    /// Risk-neutral distance-to-default `DD_Q`.
    pub dd_q: Vec<f64>,
    /// Risk-neutral default probability `PD_Q`.
    pub pd_q: Vec<f64>,
    /// Physical distance-to-default `DD_P`.
    pub dd_p: Vec<f64>,
    /// Physical expected default frequency `EDF_P`.
    pub edf_p: Vec<f64>,
    /// Credit spreads `s = y - r`.
    pub credit_spread: Vec<f64>,
    /// Risk-neutral loss given default `LGD_Q`.
    pub lgd_q: Vec<f64>,
    /// Scaled Newton residual infinity-norms.
    pub residual_norm: Vec<f64>,
    /// Solver iteration counts.
    pub iterations: Vec<usize>,
}

impl FlatMertonInverseOutput {
    /// Resizes all contiguous SoA columns to `n`, reusing existing heap allocations without zero-faulting.
    pub fn prepare_len(&mut self, n: usize) {
        self.asset_value.resize(n, 0.0);
        self.asset_vol.resize(n, 0.0);
        self.dd_q.resize(n, 0.0);
        self.pd_q.resize(n, 0.0);
        self.dd_p.resize(n, 0.0);
        self.edf_p.resize(n, 0.0);
        self.credit_spread.resize(n, 0.0);
        self.lgd_q.resize(n, 0.0);
        self.residual_norm.resize(n, 0.0);
        self.iterations.resize(n, 0);
    }
}

/// Reusable contiguous workspace buffers eliminating heap allocations across repeated
/// parallel Merton 2×2 batch solves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MertonBatchWorkspace {
    /// Reusable SoA output arrays.
    pub output: FlatMertonInverseOutput,
}

impl MertonBatchWorkspace {
    /// Creates an empty Merton batch workspace.
    pub const fn new() -> Self {
        Self {
            output: FlatMertonInverseOutput {
                asset_value: Vec::new(),
                asset_vol: Vec::new(),
                dd_q: Vec::new(),
                pd_q: Vec::new(),
                dd_p: Vec::new(),
                edf_p: Vec::new(),
                credit_spread: Vec::new(),
                lgd_q: Vec::new(),
                residual_norm: Vec::new(),
                iterations: Vec::new(),
            },
        }
    }

    /// Pre-allocates contiguous output arrays for `n` observations.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            output: FlatMertonInverseOutput {
                asset_value: Vec::with_capacity(n),
                asset_vol: Vec::with_capacity(n),
                dd_q: Vec::with_capacity(n),
                pd_q: Vec::with_capacity(n),
                dd_p: Vec::with_capacity(n),
                edf_p: Vec::with_capacity(n),
                credit_spread: Vec::with_capacity(n),
                lgd_q: Vec::with_capacity(n),
                residual_norm: Vec::with_capacity(n),
                iterations: Vec::with_capacity(n),
            },
        }
    }
}

/// Solves contiguous Structure-of-Arrays (SoA) Merton 2×2 inverse slices in parallel directly
/// into reusable `ws` buffers (zero heap allocation on repeated calls, skips unused Greeks).
#[allow(clippy::too_many_arguments)]
pub fn solve_merton_slices_with_workspace(
    equity_value: &[f64],
    equity_vol: &[f64],
    debt_face: &[f64],
    maturity: &[f64],
    risk_free_rate: &[f64],
    payout_yield: &[f64],
    asset_drift: &[f64],
    config: &MertonSolverConfig,
    num_threads: usize,
    ws: &mut MertonBatchWorkspace,
) -> Result<()> {
    solve_merton_slices_into(
        equity_value,
        equity_vol,
        debt_face,
        maturity,
        risk_free_rate,
        payout_yield,
        asset_drift,
        config,
        num_threads,
        &mut ws.output,
    )
}

/// Solves contiguous Structure-of-Arrays (SoA) Merton 2×2 inverse slices in parallel directly
/// into reusable `out` buffers (zero heap allocation on repeated calls, skips unused Greeks).
#[allow(clippy::too_many_arguments)]
pub fn solve_merton_slices_into(
    equity_value: &[f64],
    equity_vol: &[f64],
    debt_face: &[f64],
    maturity: &[f64],
    risk_free_rate: &[f64],
    payout_yield: &[f64],
    asset_drift: &[f64],
    config: &MertonSolverConfig,
    num_threads: usize,
    out: &mut FlatMertonInverseOutput,
) -> Result<()> {
    let n = equity_value.len();
    if equity_vol.len() != n
        || debt_face.len() != n
        || maturity.len() != n
        || risk_free_rate.len() != n
        || payout_yield.len() != n
        || (!asset_drift.is_empty() && asset_drift.len() != n)
    {
        return Err(MertonError::DimensionMismatch {
            expected: format!("all flat Merton batch columns of length {n}"),
            actual: format!(
                "vol={}, debt={}, mat={}, r={}, delta={}, drift={}",
                equity_vol.len(),
                debt_face.len(),
                maturity.len(),
                risk_free_rate.len(),
                payout_yield.len(),
                asset_drift.len()
            ),
        });
    }
    require_positive("residual_tol", config.residual_tol)?;
    require_positive("step_tol", config.step_tol)?;
    if config.max_iter == 0 {
        return Err(MertonError::InvalidInput {
            name: "max_iter",
            reason: "must be >= 1".to_string(),
        });
    }
    out.prepare_len(n);
    if n == 0 {
        return Ok(());
    }

    let has_drift = !asset_drift.is_empty();
    let workers = resolve_thread_count(num_threads, n);
    let chunk_size = n.div_ceil(workers);

    let results: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut v_chunks = out.asset_value.chunks_mut(chunk_size);
        let mut s_chunks = out.asset_vol.chunks_mut(chunk_size);
        let mut ddq_chunks = out.dd_q.chunks_mut(chunk_size);
        let mut pdq_chunks = out.pd_q.chunks_mut(chunk_size);
        let mut ddp_chunks = out.dd_p.chunks_mut(chunk_size);
        let mut edfp_chunks = out.edf_p.chunks_mut(chunk_size);
        let mut sp_chunks = out.credit_spread.chunks_mut(chunk_size);
        let mut lgd_chunks = out.lgd_q.chunks_mut(chunk_size);
        let mut res_chunks = out.residual_norm.chunks_mut(chunk_size);
        let mut it_chunks = out.iterations.chunks_mut(chunk_size);

        let mut start = 0usize;
        while let (
            Some(vc),
            Some(sc),
            Some(ddqc),
            Some(pdqc),
            Some(ddpc),
            Some(edfpc),
            Some(spc),
            Some(lgdc),
            Some(resc),
            Some(itc),
        ) = (
            v_chunks.next(),
            s_chunks.next(),
            ddq_chunks.next(),
            pdq_chunks.next(),
            ddp_chunks.next(),
            edfp_chunks.next(),
            sp_chunks.next(),
            lgd_chunks.next(),
            res_chunks.next(),
            it_chunks.next(),
        ) {
            let len = vc.len();
            let end = start + len;
            let eq = &equity_value[start..end];
            let eqv = &equity_vol[start..end];
            let df = &debt_face[start..end];
            let mat = &maturity[start..end];
            let rf = &risk_free_rate[start..end];
            let py = &payout_yield[start..end];
            let dr = if has_drift {
                Some(&asset_drift[start..end])
            } else {
                None
            };
            start = end;

            handles.push(scope.spawn(move || -> Result<()> {
                for i in 0..len {
                    let input = MertonInverseInput {
                        equity_value: eq[i],
                        equity_vol: eqv[i],
                        debt_face: df[i],
                        maturity: mat[i],
                        risk_free_rate: rf[i],
                        payout_yield: py[i],
                        asset_drift: dr.map(|d| d[i]),
                    };
                    input.validate()?;
                    let core = solve_merton_2x2_core(&input, config)?;
                    let (dd_q, pd_q, dd_p, edf_p, credit_spread, lgd_q) =
                        core.pre.summary_from_state(
                            core.asset_value,
                            core.ln_v,
                            core.asset_vol,
                            &core.final_st,
                            input.asset_drift,
                        );
                    vc[i] = core.asset_value;
                    sc[i] = core.asset_vol;
                    ddqc[i] = dd_q;
                    pdqc[i] = pd_q;
                    ddpc[i] = dd_p;
                    edfpc[i] = edf_p;
                    spc[i] = credit_spread;
                    lgdc[i] = lgd_q;
                    resc[i] = core.residual_norm;
                    itc[i] = core.iterations;
                }
                Ok(())
            }));
        }

        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in merton::solve_merton_slices_into"
                        .to_string(),
                })),
            }
        }
        joined
    });

    for r in results {
        r?;
    }
    Ok(())
}

/// Solves contiguous Structure-of-Arrays (SoA) Merton 2×2 inverse slices in parallel via
/// `std::thread::scope` without copying input columns (zero input clones, zero per-row allocations).
#[allow(clippy::too_many_arguments)]
pub fn solve_merton_slices_parallel(
    equity_value: &[f64],
    equity_vol: &[f64],
    debt_face: &[f64],
    maturity: &[f64],
    risk_free_rate: &[f64],
    payout_yield: &[f64],
    asset_drift: &[f64],
    config: &MertonSolverConfig,
    num_threads: usize,
) -> Result<FlatMertonInverseOutput> {
    let mut out = FlatMertonInverseOutput::default();
    solve_merton_slices_into(
        equity_value,
        equity_vol,
        debt_face,
        maturity,
        risk_free_rate,
        payout_yield,
        asset_drift,
        config,
        num_threads,
        &mut out,
    )?;
    Ok(out)
}

/// Solves a contiguous [`FlatMertonInverseBatch`] in parallel via `std::thread::scope`
/// writing directly into contiguous SoA output vectors (zero per-row heap allocations).
pub fn solve_merton_flat_parallel(
    batch: &FlatMertonInverseBatch,
    config: &MertonSolverConfig,
    num_threads: usize,
) -> Result<FlatMertonInverseOutput> {
    solve_merton_slices_parallel(
        &batch.equity_value,
        &batch.equity_vol,
        &batch.debt_face,
        &batch.maturity,
        &batch.risk_free_rate,
        &batch.payout_yield,
        &batch.asset_drift,
        config,
        num_threads,
    )
}

/// Fast crate-internal 1D Black–Scholes asset-value inversion using precomputed discount factors,
/// bounds, and an optional warm-start `v_hint` (zero redundant `exp` / `sqrt` / validation inside KMV loops).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn invert_asset_value_1d_precomp(
    equity_value: f64,
    debt_face: f64,
    maturity: f64,
    r_minus_delta: f64,
    s_sqrt_t: f64,
    half_s2: f64,
    disc_d: f64,
    disc_r: f64,
    mut lo: f64,
    mut hi: f64,
    v_hint: f64,
    tol: f64,
    scale_tol: f64,
) -> Result<f64> {
    let drift_t = (r_minus_delta + half_s2) * maturity;
    let inv_s_sqrt_t = 1.0 / s_sqrt_t;
    let ln_f = debt_face.ln();
    let pv_f = debt_face * disc_r;

    let mut v = if v_hint > lo && v_hint < hi {
        v_hint
    } else {
        let d1 = (hi.ln() - ln_f + drift_t) * inv_s_sqrt_t;
        let d2 = d1 - s_sqrt_t;
        let (phi_d1, _, exp_d1, ex_d1_abs) = norm_cdf_sf_ext_fast(d1);
        let (phi_d2, _, _, ex_d2_abs) = norm_cdf_sf_ext_fast(d2);
        let e_hi = if d1 < -3.0 {
            if exp_d1 == 0.0 {
                0.0
            } else {
                (0.5 * hi * disc_d * exp_d1 * (ex_d1_abs - ex_d2_abs)).max(0.0)
            }
        } else {
            (hi * disc_d * phi_d1 - pv_f * phi_d2).max(0.0)
        };
        if (e_hi - equity_value).abs() <= scale_tol {
            return Ok(hi);
        }
        hi
    };

    for _ in 0..64 {
        let d1 = (v.ln() - ln_f + drift_t) * inv_s_sqrt_t;
        let d2 = d1 - s_sqrt_t;
        let (phi_d1, _, exp_d1, ex_d1_abs) = norm_cdf_sf_ext_fast(d1);
        let (phi_d2, _, _, ex_d2_abs) = norm_cdf_sf_ext_fast(d2);
        let e_val = if d1 < -3.0 {
            if exp_d1 == 0.0 {
                0.0
            } else {
                (0.5 * v * disc_d * exp_d1 * (ex_d1_abs - ex_d2_abs)).max(0.0)
            }
        } else {
            (v * disc_d * phi_d1 - pv_f * phi_d2).max(0.0)
        };
        let diff = e_val - equity_value;
        if diff.abs() <= scale_tol {
            return Ok(v);
        }
        if diff > 0.0 {
            hi = hi.min(v);
        } else {
            lo = lo.max(v);
        }

        let deriv = disc_d * phi_d1;
        let next_v = if deriv > 1e-14 {
            let cand = v - diff / deriv;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };

        let v_scale = (tol * v).max(1e-300);
        if (next_v - v).abs() <= v_scale || (hi - lo) <= v_scale {
            return Ok(next_v);
        }
        v = next_v;
    }

    let root = brent_root(
        |x| {
            let (e_val, _, _, _, _) = bs_equity_precomp(
                x,
                debt_face,
                maturity,
                r_minus_delta,
                s_sqrt_t,
                half_s2,
                disc_d,
                disc_r,
            );
            Ok(e_val - equity_value)
        },
        lo,
        hi,
        RootConfig {
            abs_tol: tol,
            rel_tol: tol,
            fn_tol: scale_tol,
            max_iter: 128,
        },
    )?;
    Ok(root.root)
}

/// Solves the 1D strictly convex Black–Scholes equity equation `E_BS(V; sigma_A) = E_obs` for `V`.
///
/// Used as the inner asset-value inversion step inside the Bharath–Shumway (2008) KMV iteration
/// (Theorem 3.1: global monotone quadratic convergence on `[E*e^{delta*T}, E*e^{delta*T} + F*e^{-(r-delta)*T}]`).
pub fn invert_asset_value_1d(
    equity_value: f64,
    asset_vol: f64,
    debt_face: f64,
    maturity: f64,
    risk_free_rate: f64,
    payout_yield: f64,
    tol: f64,
) -> Result<f64> {
    require_positive("equity_value", equity_value)?;
    require_positive("asset_vol", asset_vol)?;
    require_positive("debt_face", debt_face)?;
    require_positive("maturity", maturity)?;
    require_finite("risk_free_rate", risk_free_rate)?;
    require_non_negative("payout_yield", payout_yield)?;
    require_positive("tol", tol)?;

    let _ = bs_equity_core; // preserve helper availability
    let disc_d = (-payout_yield * maturity).exp();
    let disc_r = (-risk_free_rate * maturity).exp();
    let r_minus_delta = risk_free_rate - payout_yield;
    let lo = equity_value * (payout_yield * maturity).exp();
    let hi = lo + debt_face * (-r_minus_delta * maturity).exp();
    let s_sqrt_t = asset_vol * maturity.sqrt();
    let half_s2 = 0.5 * asset_vol * asset_vol;
    let scale_tol = (tol * equity_value).max(1e-300);

    invert_asset_value_1d_precomp(
        equity_value,
        debt_face,
        maturity,
        r_minus_delta,
        s_sqrt_t,
        half_s2,
        disc_d,
        disc_r,
        lo,
        hi,
        hi,
        tol,
        scale_tol,
    )
}
