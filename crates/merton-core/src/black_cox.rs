//! Black & Cox (1976) first-passage safety-covenant barrier structural credit model:
//! early-breach and combined default probabilities, down-and-out call equity valuation,
//! risky debt pricing, credit spreads, survival curves, and barrier calibration.
//!
//! Reference: Black, F., & Cox, J. C. (1976), *Journal of Finance*, 31(2), 351–367.
//! Mathematical derivation: `docs/MATH_SPEC.md`, Section 4.

use std::thread;

use crate::error::{
    require_finite, require_fraction_open_upper, require_non_negative, require_positive,
    MertonError, Result,
};
use crate::math::{
    erfcx_fast, exp_times_norm_cdf_fast, norm_cdf_fast, norm_pdf, resolve_thread_count, INV_SQRT_2,
};

/// Input parameters for the Black & Cox (1976) first-passage barrier model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackCoxParams {
    /// Current firm asset value `V_0 > 0`.
    pub asset_value: f64,
    /// Instantaneous annualized asset volatility `sigma_A > 0`.
    pub asset_vol: f64,
    /// Zero-coupon debt face value `F > 0`.
    pub debt_face: f64,
    /// Terminal safety covenant barrier `K > 0` at `t = T`, where `K(t) = K * exp(-gamma * (T - t))`.
    pub barrier: f64,
    /// Exponential safety-covenant growth rate `gamma >= 0` (`0.0` for constant barrier `K`).
    pub barrier_growth: f64,
    /// Debt maturity / horizon `T > 0` (years).
    pub maturity: f64,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta >= 0`.
    pub payout_yield: f64,
    /// Proportional bankruptcy cost `alpha in [0, 1)` (`0.0` in frictionless Black–Cox 1976).
    pub bankruptcy_cost: f64,
    /// Optional physical expected asset return `mu_A` for `P`-measure hitting/default probabilities.
    pub asset_drift: Option<f64>,
}

impl BlackCoxParams {
    /// Initial barrier level `H_0 = K * exp(-gamma * T)` at `t = 0`.
    #[inline]
    pub fn initial_barrier(&self) -> f64 {
        self.barrier * (-self.barrier_growth * self.maturity).exp()
    }

    /// Validates finiteness, parameter domains, and non-negativity of the rebate discriminant.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("debt_face", self.debt_face)?;
        require_positive("barrier", self.barrier)?;
        require_non_negative("barrier_growth", self.barrier_growth)?;
        require_positive("maturity", self.maturity)?;
        require_finite("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost)?;
        if let Some(mu) = self.asset_drift {
            require_finite("asset_drift", mu)?;
        }
        let nu_q = self.risk_free_rate
            - self.payout_yield
            - self.barrier_growth
            - 0.5 * self.asset_vol * self.asset_vol;
        let disc = nu_q * nu_q
            + 2.0 * (self.risk_free_rate - self.barrier_growth) * self.asset_vol * self.asset_vol;
        if disc < 0.0 {
            return Err(MertonError::InvalidInput {
                name: "barrier_growth",
                reason: format!("rebate discriminant nu_Q^2 + 2*(r - gamma)*sigma^2 = {disc} < 0"),
            });
        }
        Ok(())
    }
}

/// Complete valuation and default-probability output of the Black & Cox (1976) model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackCoxValuation {
    /// Initial barrier `H_0 = K * exp(-gamma * T)` at `t = 0`.
    pub initial_barrier: f64,
    /// Whether `V_0 <= H_0` (immediate covenant breach).
    pub barrier_breached: bool,
    /// Down-and-out call equity value `E_BC`.
    pub equity_value: f64,
    /// Total risky debt value `D_BC = D1 + D2 + D3`.
    pub debt_value: f64,
    /// Present value of survival face-value repayment `D1`.
    pub debt_survival_pv: f64,
    /// Present value of maturity-insolvency recovery `D2`.
    pub debt_maturity_recovery_pv: f64,
    /// Present value of early barrier-breach rebate `D3`.
    pub debt_early_rebate_pv: f64,
    /// Continuously compounded risky debt yield `y_BC`.
    pub debt_yield: f64,
    /// Credit spread `s_BC = y_BC - r`.
    pub credit_spread: f64,
    /// Risk-neutral probability of early barrier breach on `[0, T]`.
    pub pd_hit_q: f64,
    /// Risk-neutral combined default probability (early breach or maturity `V_T < F`).
    pub pd_total_q: f64,
    /// Physical probability of early barrier breach on `[0, T]`.
    pub pd_hit_p: f64,
    /// Physical combined default probability (early breach or maturity `V_T < F`).
    pub pd_total_p: f64,
    /// Analytical barrier equity delta `dE_BC / dV_0`.
    pub equity_delta: f64,
    /// Implied instantaneous equity volatility `sigma_E = (V_0 / E_BC) * delta * sigma_A`.
    pub equity_vol: f64,
}

/// Single point on a Black–Cox survival and credit-spread term structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackCoxTermPoint {
    /// Horizon `t` in years.
    pub horizon: f64,
    /// Risk-neutral cumulative first-passage probability `P_hit_Q(t)`.
    pub pd_hit_q: f64,
    /// Physical cumulative first-passage probability `P_hit_P(t)`.
    pub pd_hit_p: f64,
    /// Risk-neutral survival probability `1 - P_total_Q(t)`.
    pub survival_q: f64,
    /// Credit spread `s_BC(t)` for zero-coupon maturity `t`.
    pub credit_spread: f64,
}

#[inline]
fn first_passage_prob_fast(
    b: f64,
    s2: f64,
    s_sqrt_t: f64,
    maturity: f64,
    alpha_drift: f64,
    barrier_growth: f64,
) -> f64 {
    let nu = alpha_drift - barrier_growth - 0.5 * s2;
    let z1 = (-b - nu * maturity) / s_sqrt_t;
    let z2 = (-b + nu * maturity) / s_sqrt_t;

    let term1 = norm_cdf_fast(z1);
    let term2 = if z2 < 0.0 {
        let exp_arg = -(b + nu * maturity).powi(2) / (2.0 * s2 * maturity);
        if exp_arg < -745.0 {
            0.0
        } else {
            0.5 * exp_arg.exp() * erfcx_fast(-z2 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast(-2.0 * (nu / s2) * b, z2)
    };

    (term1 + term2).clamp(0.0, 1.0)
}

#[inline]
fn combined_default_prob_fast(
    b: f64,
    y: f64,
    s2: f64,
    s_sqrt_t: f64,
    maturity: f64,
    alpha_drift: f64,
    barrier_growth: f64,
) -> f64 {
    let nu = alpha_drift - barrier_growth - 0.5 * s2;
    let z1 = (y - b - nu * maturity) / s_sqrt_t;
    let z2 = (-b - y + nu * maturity) / s_sqrt_t;

    let term1 = norm_cdf_fast(z1);
    let term2 = if z2 < 0.0 {
        let exp_arg = -((b - y + nu * maturity).powi(2) + 4.0 * b * y) / (2.0 * s2 * maturity);
        if exp_arg < -745.0 {
            0.0
        } else {
            0.5 * exp_arg.exp() * erfcx_fast(-z2 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast(-2.0 * (nu / s2) * b, z2)
    };

    (term1 + term2).clamp(0.0, 1.0)
}

/// Computes the exact first-passage barrier-breach probability `P(tau <= T)` under drift `alpha_drift`.
///
/// Uses the overflow-free `erfcx` reflection-principle representation (`docs/MATH_SPEC.md`, Section 4.2).
pub fn first_passage_prob(
    asset_value: f64,
    initial_barrier: f64,
    asset_vol: f64,
    maturity: f64,
    alpha_drift: f64,
    barrier_growth: f64,
) -> Result<f64> {
    require_positive("asset_value", asset_value)?;
    require_positive("initial_barrier", initial_barrier)?;
    require_positive("asset_vol", asset_vol)?;
    require_positive("maturity", maturity)?;
    require_finite("alpha_drift", alpha_drift)?;
    require_non_negative("barrier_growth", barrier_growth)?;

    if asset_value <= initial_barrier {
        return Ok(1.0);
    }

    let b = (asset_value / initial_barrier).ln();
    let s2 = asset_vol * asset_vol;
    let s_sqrt_t = asset_vol * maturity.sqrt();
    Ok(first_passage_prob_fast(
        b,
        s2,
        s_sqrt_t,
        maturity,
        alpha_drift,
        barrier_growth,
    ))
}

/// Computes the combined Black–Cox default probability on `[0, T]` (early breach OR `V_T < F`).
pub fn combined_default_prob(
    asset_value: f64,
    debt_face: f64,
    barrier: f64,
    barrier_growth: f64,
    asset_vol: f64,
    maturity: f64,
    alpha_drift: f64,
) -> Result<f64> {
    require_positive("asset_value", asset_value)?;
    require_positive("debt_face", debt_face)?;
    require_positive("barrier", barrier)?;
    require_non_negative("barrier_growth", barrier_growth)?;
    require_positive("asset_vol", asset_vol)?;
    require_positive("maturity", maturity)?;
    require_finite("alpha_drift", alpha_drift)?;

    let h0 = barrier * (-barrier_growth * maturity).exp();
    if asset_value <= h0 {
        return Ok(1.0);
    }

    let b = (asset_value / h0).ln();
    let y = (debt_face / barrier).ln().max(0.0);
    let s2 = asset_vol * asset_vol;
    let s_sqrt_t = asset_vol * maturity.sqrt();
    Ok(combined_default_prob_fast(
        b,
        y,
        s2,
        s_sqrt_t,
        maturity,
        alpha_drift,
        barrier_growth,
    ))
}

/// Evaluates the full Black & Cox (1976) structural credit model.
///
/// When `V_0 <= H_0`, returns a valuation with `barrier_breached = true`, `equity_value = 0.0`,
/// `debt_value = (1 - alpha) * V_0`, and unit default probabilities.
pub fn price_black_cox(params: &BlackCoxParams) -> Result<BlackCoxValuation> {
    params.validate()?;

    let v0 = params.asset_value;
    let sigma = params.asset_vol;
    let f = params.debt_face;
    let k = params.barrier;
    let gamma = params.barrier_growth;
    let t = params.maturity;
    let r = params.risk_free_rate;
    let delta = params.payout_yield;
    let alpha = params.bankruptcy_cost;
    let h0 = params.initial_barrier();

    if v0 <= h0 {
        let recovery = (1.0 - alpha) * v0;
        let debt_yield = if recovery > 0.0 {
            -(recovery / f).ln() / t
        } else {
            f64::INFINITY
        };
        let credit_spread = debt_yield - r;
        return Ok(BlackCoxValuation {
            initial_barrier: h0,
            barrier_breached: true,
            equity_value: 0.0,
            debt_value: recovery,
            debt_survival_pv: 0.0,
            debt_maturity_recovery_pv: 0.0,
            debt_early_rebate_pv: recovery,
            debt_yield,
            credit_spread,
            pd_hit_q: 1.0,
            pd_total_q: 1.0,
            pd_hit_p: 1.0,
            pd_total_p: 1.0,
            equity_delta: 0.0,
            equity_vol: 0.0,
        });
    }

    let b = (v0 / h0).ln();
    let y = (f / k).ln().max(0.0);
    let s2 = sigma * sigma;
    let s_sqrt_t = sigma * t.sqrt();
    let disc_d = (-delta * t).exp();
    let disc_r = (-r * t).exp();

    let alpha_q = r - delta;
    let nu_q = alpha_q - gamma - 0.5 * s2;
    let theta_q = nu_q / s2;
    let lambda = theta_q + 1.0;

    let h1 = (b - y + (nu_q + s2) * t) / s_sqrt_t;
    let h2 = h1 - s_sqrt_t;
    let h3 = (-b - y + (nu_q + s2) * t) / s_sqrt_t;
    let h4 = h3 - s_sqrt_t;

    let k1 = (b + (nu_q + s2) * t) / s_sqrt_t;
    let k3 = (-b + (nu_q + s2) * t) / s_sqrt_t;

    let phi_h1 = norm_cdf_fast(h1);
    let phi_h2 = norm_cdf_fast(h2);
    // Exact completed-square exponents eliminate cancellation when sigma is tiny and drift < 0:
    //   -2*lambda*b - 0.5*h3^2 = -0.5*h1^2 - 2*b*y/(s2*t) <= 0
    //   -2*theta_q*b - 0.5*h4^2 = -0.5*h2^2 - 2*b*y/(s2*t) <= 0
    let cross_by = 2.0 * b * y / (s2 * t);
    let refl_h3 = if h3 < 0.0 {
        let cs = -0.5 * h1 * h1 - cross_by;
        if cs < -745.0 {
            0.0
        } else {
            0.5 * cs.exp() * erfcx_fast(-h3 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast(-2.0 * lambda * b, h3)
    };
    let refl_h4 = if h4 < 0.0 {
        let cs = -0.5 * h2 * h2 - cross_by;
        if cs < -745.0 {
            0.0
        } else {
            0.5 * cs.exp() * erfcx_fast(-h4 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast(-2.0 * theta_q * b, h4)
    };

    let equity_value =
        (v0 * disc_d * (phi_h1 - refl_h3) - f * disc_r * (phi_h2 - refl_h4)).max(0.0);

    // D1: survival face-value repayment
    let d1_pv = (f * disc_r * (phi_h2 - refl_h4)).max(0.0);

    // D2: maturity-insolvency recovery (nonzero only when K < F)
    let d2_pv = if k < f {
        let phi_k1 = norm_cdf_fast(k1);
        let refl_k3 = if k3 < 0.0 {
            let cs = -0.5 * k1 * k1;
            if cs < -745.0 {
                0.0
            } else {
                0.5 * cs.exp() * erfcx_fast(-k3 * INV_SQRT_2)
            }
        } else {
            exp_times_norm_cdf_fast(-2.0 * lambda * b, k3)
        };
        let bracket = (phi_k1 - refl_k3 - phi_h1 + refl_h3).max(0.0);
        (1.0 - alpha) * v0 * disc_d * bracket
    } else {
        0.0
    };

    // D3: early barrier-breach rebate PV using completed-square overflow-free form
    let rho = r - gamma;
    let kappa = (nu_q * nu_q + 2.0 * rho * s2).max(0.0).sqrt();
    let z_m = (-b - kappa * t) / s_sqrt_t;
    let z_p = (-b + kappa * t) / s_sqrt_t;
    let exp_m = (nu_q - kappa) / s2;
    let exp_p = (nu_q + kappa) / s2;
    let cs_exp = -(b + nu_q * t).powi(2) / (2.0 * s2 * t) - rho * t;

    let term_m = if z_m < 0.0 {
        if cs_exp < -745.0 {
            0.0
        } else {
            let ex = erfcx_fast(-z_m * INV_SQRT_2);
            if cs_exp > 700.0 {
                (cs_exp + (0.5 * ex).ln()).exp()
            } else {
                0.5 * cs_exp.exp() * ex
            }
        }
    } else {
        exp_times_norm_cdf_fast(-exp_m * b, z_m)
    };
    let term_p = if z_p < 0.0 {
        if cs_exp < -745.0 {
            0.0
        } else {
            let ex = erfcx_fast(-z_p * INV_SQRT_2);
            if cs_exp > 700.0 {
                (cs_exp + (0.5 * ex).ln()).exp()
            } else {
                0.5 * cs_exp.exp() * ex
            }
        }
    } else {
        exp_times_norm_cdf_fast(-exp_p * b, z_p)
    };
    let d3_pv = ((1.0 - alpha) * h0 * (term_m + term_p)).max(0.0);

    let debt_value = d1_pv + d2_pv + d3_pv;
    let debt_yield = if debt_value > 0.0 {
        -(debt_value / f).ln() / t
    } else {
        f64::INFINITY
    };
    let credit_spread = debt_yield - r;

    let pd_hit_q = first_passage_prob_fast(b, s2, s_sqrt_t, t, alpha_q, gamma);
    let pd_total_q = combined_default_prob_fast(b, y, s2, s_sqrt_t, t, alpha_q, gamma);

    let (pd_hit_p, pd_total_p) = match params.asset_drift {
        Some(mu_a) => {
            let alpha_p = mu_a - delta;
            (
                first_passage_prob_fast(b, s2, s_sqrt_t, t, alpha_p, gamma),
                combined_default_prob_fast(b, y, s2, s_sqrt_t, t, alpha_p, gamma),
            )
        }
        None => (pd_hit_q, pd_total_q),
    };

    // Exact analytical barrier equity delta (MATH_SPEC Section 4.3, including K > F boundary term)
    let mut equity_delta = disc_d * (phi_h1 + (2.0 * lambda - 1.0) * refl_h3)
        - 2.0 * theta_q * (f * disc_r / v0) * refl_h4;
    if k > f {
        equity_delta += 2.0 * (k - f) * disc_r * norm_pdf(h2) / (v0 * s_sqrt_t);
    }

    let equity_vol = if equity_value > 0.0 {
        (v0 / equity_value) * equity_delta * sigma
    } else {
        0.0
    };

    Ok(BlackCoxValuation {
        initial_barrier: h0,
        barrier_breached: false,
        equity_value,
        debt_value,
        debt_survival_pv: d1_pv,
        debt_maturity_recovery_pv: d2_pv,
        debt_early_rebate_pv: d3_pv,
        debt_yield,
        credit_spread,
        pd_hit_q,
        pd_total_q,
        pd_hit_p,
        pd_total_p,
        equity_delta,
        equity_vol,
    })
}

/// Evaluates Black–Cox valuations across a contiguous batch in parallel using `std::thread::scope`.
pub fn price_black_cox_batch_parallel(
    params: &[BlackCoxParams],
    num_threads: usize,
) -> Result<Vec<BlackCoxValuation>> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let workers = resolve_thread_count(num_threads, params.len());
    if workers == 1 {
        let mut out = Vec::with_capacity(params.len());
        for p in params {
            out.push(price_black_cox(p)?);
        }
        return Ok(out);
    }

    let dummy = BlackCoxValuation {
        initial_barrier: 0.0,
        barrier_breached: false,
        equity_value: 0.0,
        debt_value: 0.0,
        debt_survival_pv: 0.0,
        debt_maturity_recovery_pv: 0.0,
        debt_early_rebate_pv: 0.0,
        debt_yield: 0.0,
        credit_spread: 0.0,
        pd_hit_q: 0.0,
        pd_total_q: 0.0,
        pd_hit_p: 0.0,
        pd_total_p: 0.0,
        equity_delta: 0.0,
        equity_vol: 0.0,
    };
    let mut out = vec![dummy; params.len()];
    let chunk_size = params.len().div_ceil(workers);
    let results: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (in_chunk, out_chunk) in params.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (p, slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = price_black_cox(p)?;
                }
                Ok(())
            }));
        }
        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in black_cox::price_black_cox_batch_parallel"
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

/// Evaluates Black–Cox survival probabilities and credit spreads across a vector of horizons.
pub fn black_cox_term_structure(
    base_params: &BlackCoxParams,
    horizons: &[f64],
) -> Result<Vec<BlackCoxTermPoint>> {
    base_params.validate()?;
    for &t in horizons {
        require_positive("horizon", t)?;
    }

    let mut out = Vec::with_capacity(horizons.len());
    for &t in horizons {
        let mut p = *base_params;
        p.maturity = t;
        let val = price_black_cox(&p)?;
        out.push(BlackCoxTermPoint {
            horizon: t,
            pd_hit_q: val.pd_hit_q,
            pd_hit_p: val.pd_hit_p,
            survival_q: (1.0 - val.pd_total_q).clamp(0.0, 1.0),
            credit_spread: val.credit_spread,
        });
    }
    Ok(out)
}
