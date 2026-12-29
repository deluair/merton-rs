//! Leland (1994) perpetual endogenous-default capital structure model and
//! Leland & Toft (1996) finite-maturity stationary rollover debt model.
//!
//! References:
//! - Leland, H. E. (1994), *Journal of Finance*, 49(4), 1213–1252.
//! - Leland, H. E., & Toft, K. B. (1996), *Journal of Finance*, 51(3), 987–1019.
//!
//! Mathematical derivation: `docs/MATH_SPEC.md`, Section 5.

use std::thread;

use crate::black_cox::first_passage_prob;
use crate::error::{
    require_fraction_open_upper, require_non_negative, require_positive, MertonError, Result,
};
use crate::math::{
    brent_maximize, brent_root, erf_fast, erfcx_fast, exp_times_norm_cdf_fast, norm_cdf_fast,
    norm_pdf, resolve_thread_count, OptConfig, RootConfig, INV_SQRT_2,
};

/// Covenant specification for the Leland (1994) perpetual debt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LelandCovenant {
    /// Unprotected debt: equity holders choose the smooth-pasting endogenous boundary `V_B*`.
    Unprotected,
    /// Positive net-worth covenant (Leland 1994, Section V): default triggered at `V_B = C / r`.
    ProtectedNetWorth,
    /// Exogenous covenant floor `V_B_cov`; effective boundary is `max(V_B*, V_B_cov)`.
    ExogenousFloor(f64),
}

/// Input parameters for the Leland (1994) perpetual debt valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandParams {
    /// Unlevered firm asset value `V > 0`.
    pub asset_value: f64,
    /// Annualized asset volatility `sigma > 0`.
    pub asset_vol: f64,
    /// Continuously compounded risk-free rate `r > 0`.
    pub risk_free_rate: f64,
    /// Continuous asset payout rate `delta >= 0` (`0.0` in original Leland 1994).
    pub payout_yield: f64,
    /// Continuous annual coupon flow `C > 0`.
    pub coupon: f64,
    /// Corporate tax rate `tau in [0, 1)`.
    pub tax_rate: f64,
    /// Proportional bankruptcy cost `alpha in [0, 1)`.
    pub bankruptcy_cost: f64,
    /// Debt covenant structure.
    pub covenant: LelandCovenant,
}

impl LelandParams {
    /// Validates domain constraints on all Leland (1994) inputs.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        require_positive("coupon", self.coupon)?;
        require_fraction_open_upper("tax_rate", self.tax_rate)?;
        require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost)?;
        if let LelandCovenant::ExogenousFloor(vb) = self.covenant {
            require_positive("covenant_floor", vb)?;
        }
        Ok(())
    }
}

/// Complete valuation output of the Leland (1994) perpetual model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandValuation {
    /// Characteristic decay exponent `x = a + z > 0` (`2*r / sigma^2` when `delta = 0`).
    pub exponent_x: f64,
    /// Active default boundary `V_B` (endogenous `V_B*` for unprotected debt).
    pub default_boundary: f64,
    /// Arrow–Debreu default claim `(V / V_B)^{-x}`.
    pub default_claim_pv: f64,
    /// Market value of perpetual risky debt `D(V)`.
    pub debt_value: f64,
    /// Market value of levered equity `E(V)`.
    pub equity_value: f64,
    /// Present value of debt tax shields `TB(V)`.
    pub tax_benefit: f64,
    /// Present value of expected bankruptcy costs `BC(V)`.
    pub bankruptcy_cost_pv: f64,
    /// Total levered firm value `v(V) = V + TB(V) - BC(V) = D(V) + E(V)`.
    pub firm_value: f64,
    /// Market leverage ratio `L = D(V) / v(V)`.
    pub leverage: f64,
    /// Perpetual debt yield `C / D(V)`.
    pub debt_yield: f64,
    /// Credit spread `s = C / D(V) - r`.
    pub credit_spread: f64,
    /// Equity delta `dE / dV`.
    pub equity_delta: f64,
    /// Instantaneous equity volatility `sigma_E = (V / E) * (dE / dV) * sigma`.
    pub equity_vol: f64,
}

/// Optimal capital structure solution for the Leland (1994) perpetual model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandOptimalCapital {
    /// Optimal continuous coupon `C*`.
    pub optimal_coupon: f64,
    /// Optimal market leverage `L* = D(V; C*) / v(V; C*)`.
    pub optimal_leverage: f64,
    /// Optimal default boundary `V_B*`.
    pub default_boundary: f64,
    /// Full valuation evaluated at `C*` (when `C* > 0`; `None` if corner solution `tau = 0`).
    pub valuation: Option<LelandValuation>,
}

/// Input parameters for the Leland & Toft (1996) finite-maturity stationary rollover debt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandToftParams {
    /// Unlevered firm asset value `V > 0`.
    pub asset_value: f64,
    /// Annualized asset volatility `sigma > 0`.
    pub asset_vol: f64,
    /// Continuously compounded risk-free rate `r > 0`.
    pub risk_free_rate: f64,
    /// Continuous asset payout rate `delta >= 0`.
    pub payout_yield: f64,
    /// Aggregate continuous annual coupon flow `C > 0` across all cohorts.
    pub coupon: f64,
    /// Aggregate debt principal `P > 0` across all cohorts.
    pub principal: f64,
    /// Debt maturity `T > 0` (years) of each newly issued cohort.
    pub maturity: f64,
    /// Corporate tax rate `tau in [0, 1)`.
    pub tax_rate: f64,
    /// Proportional bankruptcy cost `alpha in [0, 1)`.
    pub bankruptcy_cost: f64,
}

impl LelandToftParams {
    /// Validates domain constraints on all Leland–Toft (1996) inputs.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        require_positive("coupon", self.coupon)?;
        require_positive("principal", self.principal)?;
        require_positive("maturity", self.maturity)?;
        require_fraction_open_upper("tax_rate", self.tax_rate)?;
        require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost)?;
        Ok(())
    }
}

/// Valuation output of the Leland & Toft (1996) finite-maturity rollover debt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandToftValuation {
    /// Characteristic drift ratio `a = (r - delta - 0.5*sigma^2) / sigma^2`.
    pub param_a: f64,
    /// Characteristic root `z = sqrt(a^2 + 2*r / sigma^2)`.
    pub param_z: f64,
    /// Decay exponent `x = a + z > 0`.
    pub exponent_x: f64,
    /// Exact closed-form endogenous default boundary `V_B*(T)`.
    pub default_boundary: f64,
    /// Unweighted first-passage probability `F(T)` under `Q`.
    pub first_passage_q: f64,
    /// Discounted hitting-time transform `G(T)` under `Q`.
    pub discounted_hitting_q: f64,
    /// Value of a newly issued cohort `d(V; V_B*, T)` (rate per unit maturity; scaled by `T` for full principal `P`).
    pub new_issue_value_scaled: f64,
    /// Aggregate debt market value `D(V; V_B*, T)`.
    pub debt_value: f64,
    /// Levered equity market value `E(V; V_B*, T)`.
    pub equity_value: f64,
    /// Tax shield present value `TB(V; V_B*)`.
    pub tax_benefit: f64,
    /// Bankruptcy cost present value `BC(V; V_B*)`.
    pub bankruptcy_cost_pv: f64,
    /// Total levered firm value `v(V; V_B*)`.
    pub firm_value: f64,
    /// Market leverage `D(V) / v(V)`.
    pub leverage: f64,
    /// Yield to maturity `y(T)` of newly issued debt.
    pub debt_yield: f64,
    /// Credit spread `s(T) = y(T) - r`.
    pub credit_spread: f64,
}

/// Optimal par-issued capital structure for the Leland & Toft (1996) model at maturity `T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandToftOptimalCapital {
    /// Optimal aggregate debt principal `P*`.
    pub optimal_principal: f64,
    /// Par coupon `C_par(P*)` such that newly issued debt trades at par.
    pub optimal_coupon: f64,
    /// Optimal market leverage `L* = D(V) / v(V)`.
    pub optimal_leverage: f64,
    /// Optimal credit spread `s*(T) = C_par(P*) / P* - r`.
    pub optimal_spread: f64,
    /// Full Leland–Toft valuation at `(P*, C_par(P*))`.
    pub valuation: LelandToftValuation,
}

/// Firm environment parameters shared by Leland–Toft (1996) par-coupon and capital-structure solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandToftFirm {
    /// Unlevered firm asset value `V > 0`.
    pub asset_value: f64,
    /// Annualized asset volatility `sigma > 0`.
    pub asset_vol: f64,
    /// Continuously compounded risk-free rate `r > 0`.
    pub risk_free_rate: f64,
    /// Continuous asset payout rate `delta >= 0`.
    pub payout_yield: f64,
    /// Debt maturity `T > 0` (years) of each newly issued cohort.
    pub maturity: f64,
    /// Corporate tax rate `tau in [0, 1)`.
    pub tax_rate: f64,
    /// Proportional bankruptcy cost `alpha in [0, 1)`.
    pub bankruptcy_cost: f64,
}

impl LelandToftFirm {
    /// Validates domain constraints on all firm environment inputs.
    pub fn validate(&self) -> Result<()> {
        require_positive("asset_value", self.asset_value)?;
        require_positive("asset_vol", self.asset_vol)?;
        require_positive("risk_free_rate", self.risk_free_rate)?;
        require_non_negative("payout_yield", self.payout_yield)?;
        require_positive("maturity", self.maturity)?;
        require_fraction_open_upper("tax_rate", self.tax_rate)?;
        require_fraction_open_upper("bankruptcy_cost", self.bankruptcy_cost)?;
        Ok(())
    }

    /// Combines this firm environment with `(coupon, principal)` into [`LelandToftParams`].
    pub const fn with_debt(&self, coupon: f64, principal: f64) -> LelandToftParams {
        LelandToftParams {
            asset_value: self.asset_value,
            asset_vol: self.asset_vol,
            risk_free_rate: self.risk_free_rate,
            payout_yield: self.payout_yield,
            coupon,
            principal,
            maturity: self.maturity,
            tax_rate: self.tax_rate,
            bankruptcy_cost: self.bankruptcy_cost,
        }
    }
}

/// Characteristic exponents `(a, z, x)` of the Leland / Leland–Toft ODE without cancellation.
#[inline]
fn characteristic_exponents(r: f64, delta: f64, sigma: f64) -> (f64, f64, f64) {
    let s2 = sigma * sigma;
    let a = (r - delta - 0.5 * s2) / s2;
    let two_r_over_s2 = 2.0 * r / s2;
    let z = (a * a + two_r_over_s2).sqrt();
    // Avoid cancellation when a < 0 via algebraic conjugate (a + z) = (2*r/s^2) / (z - a).
    let x = if a >= 0.0 {
        a + z
    } else {
        two_r_over_s2 / (z - a)
    };
    (a, z, x)
}

/// Computes `(A_0(T), B_0(T))` boundary derivatives for Leland & Toft (1996, Eq. 11).
#[inline]
fn leland_toft_a0_b0(a: f64, z: f64, r: f64, sigma: f64, maturity: f64) -> (f64, f64) {
    let s2 = sigma * sigma;
    let s_sqrt_t = sigma * maturity.sqrt();
    let zs = z * s_sqrt_t;
    let a_s = a * s_sqrt_t;
    let rt = r * maturity;
    let exp_neg_rt = (-rt).exp();

    let erf_zs = erf_fast(zs * INV_SQRT_2);
    let erf_as = erf_fast(a_s * INV_SQRT_2);

    // Cancellation-free form of a - z + 2*z*Phi(zs) - 2*a*e^{-rT}*Phi(as):
    // = -a * exp_m1(-rT) + z * erf(zs/sqrt(2)) - a * e^{-rT} * erf(as/sqrt(2)).
    let a0_num = -a * (-rt).exp_m1() + z * erf_zs - a * exp_neg_rt * erf_as;
    let a0 = a0_num / rt;

    let b0 = a + (z + 1.0 / (z * s2 * maturity)) * erf_zs + 2.0 * norm_pdf(zs) / s_sqrt_t;
    (a0, b0)
}

/// Computes the exact Leland (1994) endogenous default boundary `V_B*` for unprotected perpetual debt.
pub fn leland_endogenous_boundary(
    risk_free_rate: f64,
    payout_yield: f64,
    asset_vol: f64,
    coupon: f64,
    tax_rate: f64,
) -> Result<f64> {
    require_positive("risk_free_rate", risk_free_rate)?;
    require_non_negative("payout_yield", payout_yield)?;
    require_positive("asset_vol", asset_vol)?;
    require_positive("coupon", coupon)?;
    require_fraction_open_upper("tax_rate", tax_rate)?;

    let (_, _, x) = characteristic_exponents(risk_free_rate, payout_yield, asset_vol);
    Ok((x / (1.0 + x)) * ((1.0 - tax_rate) * coupon / risk_free_rate))
}

/// Evaluates the Leland (1994) perpetual debt structural model.
pub fn price_leland(params: &LelandParams) -> Result<LelandValuation> {
    params.validate()?;

    let v = params.asset_value;
    let sigma = params.asset_vol;
    let r = params.risk_free_rate;
    let delta = params.payout_yield;
    let c = params.coupon;
    let tau = params.tax_rate;
    let alpha = params.bankruptcy_cost;

    let (_, _, x) = characteristic_exponents(r, delta, sigma);
    let vb_star = (x / (1.0 + x)) * ((1.0 - tau) * c / r);
    let default_boundary = match params.covenant {
        LelandCovenant::Unprotected => vb_star,
        LelandCovenant::ProtectedNetWorth => c / r,
        LelandCovenant::ExogenousFloor(floor) => vb_star.max(floor),
    };

    if v <= default_boundary {
        return Err(MertonError::BarrierBreached {
            asset_value: v,
            barrier: default_boundary,
        });
    }

    let p_b = (-x * (v / default_boundary).ln()).exp();
    let debt_value = (c / r) * (1.0 - p_b) + (1.0 - alpha) * default_boundary * p_b;
    let tax_benefit = (tau * c / r) * (1.0 - p_b);
    let bankruptcy_cost_pv = alpha * default_boundary * p_b;
    let firm_value = v + tax_benefit - bankruptcy_cost_pv;
    let equity_value = firm_value - debt_value;
    let leverage = debt_value / firm_value;
    let debt_yield = c / debt_value;
    let credit_spread = debt_yield - r;

    // General dE/dV = 1 - (x / V) * ((1 - tau)*C/r - V_B) * (V / V_B)^{-x}.
    // Simplifies to 1 - (V / V_B*)^{-(x + 1)} at smooth-pasting V_B*.
    let equity_delta = 1.0 - (x / v) * ((1.0 - tau) * c / r - default_boundary) * p_b;
    let equity_vol = if equity_value > 0.0 {
        (v / equity_value) * equity_delta * sigma
    } else {
        0.0
    };

    Ok(LelandValuation {
        exponent_x: x,
        default_boundary,
        default_claim_pv: p_b,
        debt_value,
        equity_value,
        tax_benefit,
        bankruptcy_cost_pv,
        firm_value,
        leverage,
        debt_yield,
        credit_spread,
        equity_delta,
        equity_vol,
    })
}

/// Computes the exact closed-form optimal capital structure `(C*, L*, V_B*, v*)` in Leland (1994).
pub fn optimize_leland_capital(
    asset_value: f64,
    asset_vol: f64,
    risk_free_rate: f64,
    payout_yield: f64,
    tax_rate: f64,
    bankruptcy_cost: f64,
    covenant: LelandCovenant,
) -> Result<LelandOptimalCapital> {
    require_positive("asset_value", asset_value)?;
    require_positive("asset_vol", asset_vol)?;
    require_positive("risk_free_rate", risk_free_rate)?;
    require_non_negative("payout_yield", payout_yield)?;
    require_fraction_open_upper("tax_rate", tax_rate)?;
    require_fraction_open_upper("bankruptcy_cost", bankruptcy_cost)?;
    if let LelandCovenant::ExogenousFloor(vb) = covenant {
        require_positive("covenant_floor", vb)?;
        if vb >= asset_value {
            return Err(MertonError::BarrierBreached {
                asset_value,
                barrier: vb,
            });
        }
    }

    // Without tax shields, risky debt cannot improve firm value (corner solution C* = 0).
    if tax_rate == 0.0 {
        return Ok(LelandOptimalCapital {
            optimal_coupon: 0.0,
            optimal_leverage: 0.0,
            default_boundary: 0.0,
            valuation: None,
        });
    }

    let (_, _, x) = characteristic_exponents(risk_free_rate, payout_yield, asset_vol);

    let optimal_coupon = match covenant {
        LelandCovenant::Unprotected => {
            let denom = 1.0 + x + bankruptcy_cost * x * (1.0 - tax_rate) / tax_rate;
            let h = denom.powf(-1.0 / x);
            asset_value * (risk_free_rate * (1.0 + x) / (x * (1.0 - tax_rate))) * h
        }
        LelandCovenant::ProtectedNetWorth => {
            let ratio = tax_rate / ((1.0 + x) * (tax_rate + bankruptcy_cost));
            risk_free_rate * asset_value * ratio.powf(1.0 / x)
        }
        LelandCovenant::ExogenousFloor(vb_cov) => {
            let denom = 1.0 + x + bankruptcy_cost * x * (1.0 - tax_rate) / tax_rate;
            let h = denom.powf(-1.0 / x);
            let beta = (x * (1.0 - tax_rate)) / (risk_free_rate * (1.0 + x));
            let c_unprot = (asset_value * h) / beta;
            let c_kink = vb_cov / beta;
            c_unprot.max(c_kink)
        }
    };

    let val = price_leland(&LelandParams {
        asset_value,
        asset_vol,
        risk_free_rate,
        payout_yield,
        coupon: optimal_coupon,
        tax_rate,
        bankruptcy_cost,
        covenant,
    })?;

    Ok(LelandOptimalCapital {
        optimal_coupon,
        optimal_leverage: val.leverage,
        default_boundary: val.default_boundary,
        valuation: Some(val),
    })
}

/// Computes the exact closed-form Leland & Toft (1996, Eq. 11) endogenous default boundary `V_B*(T)`.
pub fn leland_toft_boundary(params: &LelandToftParams) -> Result<f64> {
    params.validate()?;
    let (a, z, x) =
        characteristic_exponents(params.risk_free_rate, params.payout_yield, params.asset_vol);
    let (a0, b0) = leland_toft_a0_b0(
        a,
        z,
        params.risk_free_rate,
        params.asset_vol,
        params.maturity,
    );

    let num = (params.coupon / params.risk_free_rate) * (b0 - a0 - x * params.tax_rate)
        + params.principal * a0;
    let den = 1.0 + x * params.bankruptcy_cost + (1.0 - params.bankruptcy_cost) * b0;
    let vb = num / den;
    if !vb.is_finite() || vb <= 0.0 {
        return Err(MertonError::InvalidInput {
            name: "leland_toft_boundary",
            reason: format!("computed non-positive endogenous boundary V_B* = {vb}"),
        });
    }
    Ok(vb)
}

/// Solves for continuously compounded yield `y` of a coupon bond with continuous annual coupon `C`,
/// principal `P`, maturity `T`, and market price `price`.
fn solve_continuous_bond_yield(c: f64, p: f64, t: f64, price: f64, r_hint: f64) -> Result<f64> {
    if price <= 0.0 || !price.is_finite() {
        return Err(MertonError::InvalidInput {
            name: "price",
            reason: format!("bond price must be > 0 to compute yield, got {price}"),
        });
    }

    let eval_price_and_deriv = |y: f64| -> (f64, f64) {
        let yt = y * t;
        let e = (-yt).exp();
        if yt.abs() < 1e-6 {
            // Stable Taylor series around y = 0:
            // (1 - e^{-yt})/y = t * (1 - yt/2 + (yt)^2/6 - (yt)^3/24 + (yt)^4/120)
            let phi = t * (1.0 - 0.5 * yt + yt * yt / 6.0 - yt.powi(3) / 24.0 + yt.powi(4) / 120.0);
            let dphi = -t * t * (0.5 - yt / 3.0 + yt * yt / 8.0 - yt.powi(3) / 30.0);
            (c * phi + p * e, c * dphi - p * t * e)
        } else {
            let one_minus_e = -(-yt).exp_m1();
            let phi = one_minus_e / y;
            let dphi = (yt * e - one_minus_e) / (y * y);
            (c * phi + p * e, c * dphi - p * t * e)
        }
    };

    // Initial guess: exact par yield C/P or risk-free hint.
    let mut y = (c / price).max(r_hint).max(-0.5 / t);
    let scale = price.max(1.0);
    for _ in 0..64 {
        let (pv, dpv) = eval_price_and_deriv(y);
        let diff = pv - price;
        if diff.abs() <= 1e-13 * scale {
            return Ok(y);
        }
        if dpv.abs() < 1e-30 {
            break;
        }
        let step = (diff / dpv).clamp(-5.0, 5.0);
        y -= step;
        if step.abs() <= 1e-14 * (1.0 + y.abs()) {
            return Ok(y);
        }
    }

    // Fallback bracketed Brent solve (price(y) is strictly decreasing in y).
    // Step `lo` safely relative to 1/T so `-lo * T` never overflows `exp()`.
    let lo_floor = -650.0 / t;
    let lo_step = (0.5 / t).min(1.0);
    let mut lo = (r_hint - lo_step).max(lo_floor);
    let mut hi = (c / price + 1.0).max(r_hint + 1.0);
    for _ in 0..40 {
        if eval_price_and_deriv(lo).0 - price >= 0.0 || lo <= lo_floor {
            break;
        }
        lo = (lo - lo_step.max(0.5 * lo.abs())).max(lo_floor);
    }
    for _ in 0..40 {
        if eval_price_and_deriv(hi).0 - price <= 0.0 {
            break;
        }
        hi *= 2.0;
    }
    let root = brent_root(
        |yv| Ok(eval_price_and_deriv(yv).0 - price),
        lo,
        hi,
        RootConfig::default(),
    )?;
    Ok(root.root)
}

/// Evaluates the Leland & Toft (1996) finite-maturity stationary rollover debt model.
pub fn price_leland_toft(params: &LelandToftParams) -> Result<LelandToftValuation> {
    params.validate()?;

    let v = params.asset_value;
    let sigma = params.asset_vol;
    let r = params.risk_free_rate;
    let delta = params.payout_yield;
    let c = params.coupon;
    let p = params.principal;
    let t = params.maturity;
    let tau = params.tax_rate;
    let alpha = params.bankruptcy_cost;

    let (a, z, x) = characteristic_exponents(r, delta, sigma);
    let vb = leland_toft_boundary(params)?;

    if v <= vb {
        return Err(MertonError::BarrierBreached {
            asset_value: v,
            barrier: vb,
        });
    }

    let b = (v / vb).ln();
    let s2 = sigma * sigma;
    let s_sqrt_t = sigma * t.sqrt();
    let rt = r * t;
    let exp_neg_rt = (-rt).exp();

    let h1 = (-b - a * s2 * t) / s_sqrt_t;
    let h2 = (-b + a * s2 * t) / s_sqrt_t;
    let q1 = (-b - z * s2 * t) / s_sqrt_t;
    let q2 = (-b + z * s2 * t) / s_sqrt_t;

    // F(T) with completed-square overflow protection
    let f_term1 = norm_cdf_fast(h1);
    let f_term2 = if h2 < 0.0 {
        let exp_arg = -(b + a * s2 * t).powi(2) / (2.0 * s2 * t);
        if exp_arg < -745.0 {
            0.0
        } else {
            0.5 * exp_arg.exp() * erfcx_fast(-h2 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast(-2.0 * a * b, h2)
    };
    let f_t = (f_term1 + f_term2).clamp(0.0, 1.0);

    // G(T) = g1 + g2 with completed-square overflow protection:
    // both terms share completed-square exponent -(b + a*s2*t)^2 / (2*s2*t) - r*t.
    let g_cs_exp = -(b + a * s2 * t).powi(2) / (2.0 * s2 * t) - rt;
    let g1 = if q1 < 0.0 {
        if g_cs_exp < -745.0 {
            0.0
        } else {
            0.5 * g_cs_exp.exp() * erfcx_fast(-q1 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast((-a + z) * b, q1)
    };
    let g2 = if q2 < 0.0 {
        if g_cs_exp < -745.0 {
            0.0
        } else {
            0.5 * g_cs_exp.exp() * erfcx_fast(-q2 * INV_SQRT_2)
        }
    } else {
        exp_times_norm_cdf_fast((-a - z) * b, q2)
    };
    let g_t = (g1 + g2).clamp(0.0, 1.0);

    // Exact normalized integrals I(T) and J(T) (MATH_SPEC Section 5.3)
    let i_t = ((g_t - exp_neg_rt * f_t) / rt).max(0.0);
    let j_t = ((-g1 * q1 + g2 * q2) / (z * s_sqrt_t)).clamp(0.0, 1.0);

    // Newly issued cohort scaled by T (so at par issuance, new_issue_value_scaled == P)
    let new_issue_value_scaled =
        (c / r) + exp_neg_rt * (p - c / r) * (1.0 - f_t) + ((1.0 - alpha) * vb - c / r) * g_t;

    // Aggregate debt value across stationary rollover cohorts
    let disc_avg = -(-rt).exp_m1() / rt;
    let debt_value = (c / r) + (p - c / r) * (disc_avg - i_t) + ((1.0 - alpha) * vb - c / r) * j_t;

    // Stationary firm value, tax benefit, bankruptcy cost, and equity
    let p_b = (-x * b).exp();
    let tax_benefit = (tau * c / r) * (1.0 - p_b);
    let bankruptcy_cost_pv = alpha * vb * p_b;
    let firm_value = v + tax_benefit - bankruptcy_cost_pv;
    let equity_value = firm_value - debt_value;
    let leverage = debt_value / firm_value;

    let debt_yield = solve_continuous_bond_yield(c, p, t, new_issue_value_scaled, r)?;
    let credit_spread = debt_yield - r;

    Ok(LelandToftValuation {
        param_a: a,
        param_z: z,
        exponent_x: x,
        default_boundary: vb,
        first_passage_q: f_t,
        discounted_hitting_q: g_t,
        new_issue_value_scaled,
        debt_value,
        equity_value,
        tax_benefit,
        bankruptcy_cost_pv,
        firm_value,
        leverage,
        debt_yield,
        credit_spread,
    })
}

/// Precomputed firm-invariant Leland & Toft (1996) constants for fast par-coupon & capital-structure search.
#[derive(Clone, Copy)]
struct LelandToftPrecomp {
    v: f64,
    r: f64,
    tau: f64,
    alpha: f64,
    a: f64,
    z: f64,
    x: f64,
    a0: f64,
    b0: f64,
    den: f64,
    c1: f64,
    a_s2_t: f64,
    z_s2_t: f64,
    inv_s_sqrt_t: f64,
    inv_2s2t: f64,
    rt: f64,
    exp_neg_rt: f64,
}

impl LelandToftPrecomp {
    #[inline]
    fn from_firm(firm: &LelandToftFirm) -> Self {
        let (a, z, x) =
            characteristic_exponents(firm.risk_free_rate, firm.payout_yield, firm.asset_vol);
        let (a0, b0) = leland_toft_a0_b0(a, z, firm.risk_free_rate, firm.asset_vol, firm.maturity);
        let den = 1.0 + x * firm.bankruptcy_cost + (1.0 - firm.bankruptcy_cost) * b0;
        let c1 = (b0 - a0 - x * firm.tax_rate) / (firm.risk_free_rate * den);
        let s2 = firm.asset_vol * firm.asset_vol;
        let s2_t = s2 * firm.maturity;
        let s_sqrt_t = firm.asset_vol * firm.maturity.sqrt();
        let rt = firm.risk_free_rate * firm.maturity;
        let exp_neg_rt = (-rt).exp();
        Self {
            v: firm.asset_value,
            r: firm.risk_free_rate,
            tau: firm.tax_rate,
            alpha: firm.bankruptcy_cost,
            a,
            z,
            x,
            a0,
            b0,
            den,
            c1,
            a_s2_t: a * s2_t,
            z_s2_t: z * s2_t,
            inv_s_sqrt_t: 1.0 / s_sqrt_t,
            inv_2s2t: 0.5 / s2_t,
            rt,
            exp_neg_rt,
        }
    }

    /// Evaluates `new_issue_value_scaled(c, principal) - principal` without recomputing `erf` or bond yields.
    #[inline]
    fn par_gap(&self, c: f64, principal: f64, c0: f64) -> Result<f64> {
        let vb = c0 + self.c1 * c;
        if !vb.is_finite() || vb <= 0.0 {
            return Err(MertonError::InvalidInput {
                name: "leland_toft_boundary",
                reason: format!("computed non-positive endogenous boundary V_B* = {vb}"),
            });
        }
        if self.v <= vb {
            return Err(MertonError::BarrierBreached {
                asset_value: self.v,
                barrier: vb,
            });
        }
        let b = (self.v / vb).ln();
        let h1 = (-b - self.a_s2_t) * self.inv_s_sqrt_t;
        let h2 = (-b + self.a_s2_t) * self.inv_s_sqrt_t;
        let q1 = (-b - self.z_s2_t) * self.inv_s_sqrt_t;
        let q2 = (-b + self.z_s2_t) * self.inv_s_sqrt_t;

        let f_term1 = norm_cdf_fast(h1);
        let b_plus = b + self.a_s2_t;
        let cs_base = -(b_plus * b_plus) * self.inv_2s2t;
        let f_term2 = if h2 < 0.0 {
            if cs_base < -745.0 {
                0.0
            } else {
                0.5 * cs_base.exp() * erfcx_fast(-h2 * INV_SQRT_2)
            }
        } else {
            exp_times_norm_cdf_fast(-2.0 * self.a * b, h2)
        };
        let f_t = (f_term1 + f_term2).clamp(0.0, 1.0);

        let g_cs_exp = cs_base - self.rt;
        let g1 = if q1 < 0.0 {
            if g_cs_exp < -745.0 {
                0.0
            } else {
                0.5 * g_cs_exp.exp() * erfcx_fast(-q1 * INV_SQRT_2)
            }
        } else {
            exp_times_norm_cdf_fast((-self.a + self.z) * b, q1)
        };
        let g2 = if q2 < 0.0 {
            if g_cs_exp < -745.0 {
                0.0
            } else {
                0.5 * g_cs_exp.exp() * erfcx_fast(-q2 * INV_SQRT_2)
            }
        } else {
            exp_times_norm_cdf_fast((-self.a - self.z) * b, q2)
        };
        let g_t = (g1 + g2).clamp(0.0, 1.0);

        let c_over_r = c / self.r;
        let new_issue = c_over_r
            + self.exp_neg_rt * (principal - c_over_r) * (1.0 - f_t)
            + ((1.0 - self.alpha) * vb - c_over_r) * g_t;
        Ok(new_issue - principal)
    }

    /// Evaluates levered firm value `v(V; V_B*)` directly for a given `(c, principal)` (no yield solve).
    #[inline]
    fn firm_value(&self, c: f64, c0: f64) -> Result<f64> {
        let vb = c0 + self.c1 * c;
        if !vb.is_finite() || vb <= 0.0 || self.v <= vb {
            return Err(MertonError::BarrierBreached {
                asset_value: self.v,
                barrier: vb,
            });
        }
        let p_b = (-self.x * (self.v / vb).ln()).exp();
        let tb = (self.tau * c / self.r) * (1.0 - p_b);
        let bc = self.alpha * vb * p_b;
        Ok(self.v + tb - bc)
    }

    fn solve_par_coupon(&self, principal: f64) -> Result<f64> {
        let c0 = principal * self.a0 / self.den;
        let (c_lo, c_max) = if self.c1 > 0.0 {
            if c0 >= self.v {
                return Err(MertonError::BarrierBreached {
                    asset_value: self.v,
                    barrier: c0,
                });
            }
            (self.r * principal, ((self.v - c0) / self.c1) * (1.0 - 1e-7))
        } else if self.c1 < 0.0 {
            // When B0 - A0 - x*tau < 0, V_B*(C) = c0 + c1*C decreases in C:
            // enforce both solvency V_B*(C) < V and positivity V_B*(C) > 0.
            let c_solv_lo = if c0 >= self.v {
                ((self.v - c0) / self.c1) * (1.0 + 1e-7)
            } else {
                0.0
            };
            let c_pos_hi = (-c0 / self.c1) * (1.0 - 1e-7);
            ((self.r * principal).max(c_solv_lo), c_pos_hi)
        } else {
            if c0 >= self.v {
                return Err(MertonError::BarrierBreached {
                    asset_value: self.v,
                    barrier: c0,
                });
            }
            (
                self.r * principal,
                (self.r * principal * 100.0).max(self.v * 10.0),
            )
        };

        if c_lo >= c_max {
            return Err(MertonError::InvalidInput {
                name: "principal",
                reason: format!(
                    "principal {principal} exceeds solvent par debt capacity (c_lo={c_lo:.6e} >= c_max={c_max:.6e})"
                ),
            });
        }

        let par_gap = |c: f64| -> Result<f64> { self.par_gap(c, principal, c0) };
        let f_lo = par_gap(c_lo)?;
        if f_lo.abs() <= 1e-13 * principal.max(1.0) {
            return Ok(c_lo);
        }

        let mut prev_c = c_lo;
        let mut prev_f = f_lo;
        let n_grid = 64usize;
        let mut bracket: Option<(f64, f64)> = None;
        let mut best_c = c_lo;
        let mut best_f = f_lo;

        for i in 1..=n_grid {
            let frac = (i as f64) / (n_grid as f64);
            let c_try = c_lo + (c_max - c_lo) * frac * frac;
            let Ok(f_try) = par_gap(c_try) else {
                break;
            };
            if f_try > best_f {
                best_f = f_try;
                best_c = c_try;
            }
            if (prev_f <= 0.0 && f_try >= 0.0) || (prev_f >= 0.0 && f_try <= 0.0) {
                bracket = Some((prev_c, c_try));
                break;
            }
            prev_c = c_try;
            prev_f = f_try;
        }

        let (lo, hi) = if let Some(b) = bracket {
            b
        } else {
            let left = (best_c * 0.5).max(c_lo);
            let right = (best_c * 1.5).min(c_max);
            if left >= right {
                return Err(MertonError::InvalidInput {
                    name: "principal",
                    reason: format!(
                        "principal {principal} exceeds maximum par debt capacity (peak gap = {best_f:.6e})"
                    ),
                });
            }
            let opt = brent_maximize(
                par_gap,
                left,
                right,
                OptConfig {
                    tol: 1e-10,
                    max_iter: 64,
                },
            )?;
            if opt.value < 0.0 {
                return Err(MertonError::InvalidInput {
                    name: "principal",
                    reason: format!(
                        "principal {principal} exceeds maximum par debt capacity (peak gap = {:.6e})",
                        opt.value
                    ),
                });
            }
            (c_lo, opt.argmax)
        };

        let root = brent_root(
            par_gap,
            lo,
            hi,
            RootConfig {
                abs_tol: 1e-13,
                rel_tol: 1e-13,
                fn_tol: 1e-12 * principal.max(1.0),
                max_iter: 128,
            },
        )?;
        Ok(root.root)
    }
}

/// Solves for the par coupon `C_par` at which newly issued Leland–Toft debt trades at par `principal`.
pub fn solve_leland_toft_par_coupon(firm: &LelandToftFirm, principal: f64) -> Result<f64> {
    firm.validate()?;
    require_positive("principal", principal)?;
    let pre = LelandToftPrecomp::from_firm(firm);
    pre.solve_par_coupon(principal)
}

/// Maximizes levered firm value over par-issued debt principal `P` in Leland & Toft (1996).
pub fn optimize_leland_toft_capital(firm: &LelandToftFirm) -> Result<LelandToftOptimalCapital> {
    firm.validate()?;
    if firm.tax_rate <= 0.0 {
        return Err(MertonError::InvalidInput {
            name: "tax_rate",
            reason: "interior optimal par-issued debt in Leland–Toft requires tax_rate > 0"
                .to_string(),
        });
    }

    let pre = LelandToftPrecomp::from_firm(firm);
    let slope_p = (pre.b0 - pre.x * firm.tax_rate) / pre.den;
    let p_solv_bound = if slope_p > 0.0 {
        (firm.asset_value / slope_p) * 0.99
    } else {
        firm.asset_value * 2.0
    };

    // Find maximum feasible par-issuable principal p_cap <= p_solv_bound via bisection.
    let mut p_ok = 1e-4 * firm.asset_value;
    let mut p_fail = p_solv_bound;
    if pre.solve_par_coupon(p_fail).is_ok() {
        p_ok = p_fail;
    } else {
        while pre.solve_par_coupon(p_ok).is_err() && p_ok > 1e-9 * firm.asset_value {
            p_ok *= 0.25;
        }
        for _ in 0..40 {
            let mid = 0.5 * (p_ok + p_fail);
            if pre.solve_par_coupon(mid).is_ok() {
                p_ok = mid;
            } else {
                p_fail = mid;
            }
        }
    }

    let p_min = 1e-4 * firm.asset_value.min(p_ok);
    let p_max = p_ok * (1.0 - 1e-6);

    let obj = |p: f64| -> Result<f64> {
        let c_par = pre.solve_par_coupon(p)?;
        let c0 = p * pre.a0 / pre.den;
        pre.firm_value(c_par, c0)
    };

    // Coarse grid scan on fixed stack array (zero heap allocation) to guarantee unimodal bracket.
    const N_SCAN: usize = 24;
    let mut best_idx = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut grid_p = [0.0f64; N_SCAN + 1];
    for (i, slot) in grid_p.iter_mut().enumerate() {
        let p = p_min + (p_max - p_min) * (i as f64) / (N_SCAN as f64);
        *slot = p;
        if let Ok(fv) = obj(p) {
            if fv > best_v {
                best_v = fv;
                best_idx = i;
            }
        }
    }

    let lo = if best_idx == 0 {
        p_min
    } else {
        grid_p[best_idx - 1]
    };
    let hi = if best_idx == N_SCAN {
        p_max
    } else {
        grid_p[best_idx + 1]
    };

    let opt = brent_maximize(
        obj,
        lo,
        hi,
        OptConfig {
            tol: 1e-10,
            max_iter: 80,
        },
    )?;

    let optimal_principal = opt.argmax;
    let optimal_coupon = pre.solve_par_coupon(optimal_principal)?;
    let valuation = price_leland_toft(&firm.with_debt(optimal_coupon, optimal_principal))?;
    let optimal_spread = optimal_coupon / optimal_principal - firm.risk_free_rate;

    Ok(LelandToftOptimalCapital {
        optimal_principal,
        optimal_coupon,
        optimal_leverage: valuation.leverage,
        optimal_spread,
        valuation,
    })
}

/// Evaluates the horizon-`T` first-passage default probability of a Leland / Leland–Toft firm
/// under physical or risk-neutral drift `alpha_drift`.
pub fn leland_horizon_default_prob(
    asset_value: f64,
    default_boundary: f64,
    asset_vol: f64,
    horizon: f64,
    alpha_drift: f64,
) -> Result<f64> {
    first_passage_prob(
        asset_value,
        default_boundary,
        asset_vol,
        horizon,
        alpha_drift,
        0.0,
    )
}

/// Evaluates Leland (1994) perpetual valuations across a contiguous batch in parallel via `std::thread::scope`.
pub fn price_leland_batch_parallel(
    params: &[LelandParams],
    num_threads: usize,
) -> Result<Vec<LelandValuation>> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let workers = resolve_thread_count(num_threads, params.len());
    if workers == 1 {
        let mut out = Vec::with_capacity(params.len());
        for p in params {
            out.push(price_leland(p)?);
        }
        return Ok(out);
    }

    let dummy = LelandValuation {
        exponent_x: 0.0,
        default_boundary: 0.0,
        default_claim_pv: 0.0,
        debt_value: 0.0,
        equity_value: 0.0,
        tax_benefit: 0.0,
        bankruptcy_cost_pv: 0.0,
        firm_value: 0.0,
        leverage: 0.0,
        debt_yield: 0.0,
        credit_spread: 0.0,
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
                    *slot = price_leland(p)?;
                }
                Ok(())
            }));
        }
        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in leland::price_leland_batch_parallel"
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

/// Solves Leland (1994) optimal capital structures across flat contiguous firm arrays in parallel via `std::thread::scope`.
#[allow(clippy::too_many_arguments)]
pub fn optimize_leland_batch_parallel(
    asset_values: &[f64],
    asset_vols: &[f64],
    risk_free_rates: &[f64],
    payout_yields: &[f64],
    tax_rate: f64,
    bankruptcy_cost: f64,
    covenant: LelandCovenant,
    num_threads: usize,
) -> Result<Vec<LelandOptimalCapital>> {
    let n = asset_values.len();
    if asset_vols.len() != n || risk_free_rates.len() != n || payout_yields.len() != n {
        return Err(MertonError::DimensionMismatch {
            expected: format!("all flat slices of length {n}"),
            actual: format!(
                "vols={}, rates={}, payouts={}",
                asset_vols.len(),
                risk_free_rates.len(),
                payout_yields.len()
            ),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let workers = resolve_thread_count(num_threads, n);
    if workers == 1 {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(optimize_leland_capital(
                asset_values[i],
                asset_vols[i],
                risk_free_rates[i],
                payout_yields[i],
                tax_rate,
                bankruptcy_cost,
                covenant,
            )?);
        }
        return Ok(out);
    }

    let dummy = LelandOptimalCapital {
        optimal_coupon: 0.0,
        optimal_leverage: 0.0,
        default_boundary: 0.0,
        valuation: None,
    };
    let mut out = vec![dummy; n];
    let chunk_size = n.div_ceil(workers);
    let results: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut start = 0usize;
        for out_chunk in out.chunks_mut(chunk_size) {
            let end = (start + out_chunk.len()).min(n);
            let v_s = &asset_values[start..end];
            let s_s = &asset_vols[start..end];
            let r_s = &risk_free_rates[start..end];
            let d_s = &payout_yields[start..end];
            start = end;
            handles.push(scope.spawn(move || -> Result<()> {
                for i in 0..out_chunk.len() {
                    out_chunk[i] = optimize_leland_capital(
                        v_s[i],
                        s_s[i],
                        r_s[i],
                        d_s[i],
                        tax_rate,
                        bankruptcy_cost,
                        covenant,
                    )?;
                }
                Ok(())
            }));
        }
        let mut joined = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => joined.push(res),
                Err(_) => joined.push(Err(MertonError::Io {
                    message: "worker thread panicked in leland::optimize_leland_batch_parallel"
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
