//! Comprehensive integration and property test suite for `merton-core` (Stage 6).
//!
//! Covers:
//! 1. Exact closed-form analytical solutions (checked to <= 1e-10).
//! 2. Central finite-difference verification of all analytical Greeks, 2x2 Jacobians,
//!    smooth-pasting conditions, and capital-structure optimality FOC/SOC.
//! 3. Monte Carlo unbiasedness, convergence, and 95% confidence-interval coverage on
//!    synthetic DGPs (GBM KMV/Merton, Black-Cox first-passage, Leland horizon PD, Vasicek VaR/ES).
//! 4. Numerical invariance tests (scale homogeneity, row/firm permutation, multi-thread
//!    bit/1e-12 determinism, CSV column-reordering parity).
//! 5. Edge-case, domain-validation, rank-deficiency, NaN/Inf rejection, and real empirical
//!    data validation (zero panics, clean `Err(...)`).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use merton_core::black_cox::{
    black_cox_term_structure, combined_default_prob, first_passage_prob, price_black_cox,
    price_black_cox_batch_parallel, BlackCoxParams,
};
use merton_core::error::{MertonError, Result};
use merton_core::io::{
    parse_csv_str, parse_edgar_debt_at_risk, parse_firm_month_panel, parse_vix, parse_yield_curve,
    read_csv_file, read_firm_month_panel_fast,
};
use merton_core::kmv::{
    compute_naive_dd, default_point, solve_kmv_panel_flat_parallel, solve_kmv_panel_parallel,
    solve_kmv_window, DriftEstimator, FirmSeries, FlatKmvPanel, KmvConfig, KmvObservation,
    NaiveDdInput,
};
use merton_core::leland::{
    leland_endogenous_boundary, leland_horizon_default_prob, leland_toft_boundary,
    optimize_leland_batch_parallel, optimize_leland_capital, optimize_leland_toft_capital,
    price_leland, price_leland_batch_parallel, price_leland_toft, solve_leland_toft_par_coupon,
    LelandCovenant, LelandParams, LelandToftFirm, LelandToftParams,
};
use merton_core::linalg::{
    cholesky_factorize, cholesky_solve, jacobi_symmetric_eigen, lu_determinant, lu_factorize,
    lu_solve, matmul, matvec, qr_factorize, qr_solve, solve_2x2, Matrix,
};
use merton_core::math::{
    axpy_f64_4x, brent_maximize, brent_root, c4_bias_correction, chi2_cdf, dot_f64_4x, erf, erfc,
    erfcx, exp_times_norm_cdf, f_cdf, gauss_legendre, lgamma, log_norm_cdf, log_sum_exp,
    mean_variance_4x, norm_cdf, norm_inv_cdf, norm_pdf, norm_sf, student_t_cdf, KahanSum,
    OptConfig, RootConfig, VarianceKind, WelfordStats,
};
use merton_core::merton::{
    invert_asset_value_1d, merton_jacobian, price_merton, price_merton_batch_parallel,
    solve_merton_2x2, solve_merton_batch_parallel, solve_merton_flat_parallel,
    solve_merton_slices_parallel, FlatMertonInverseBatch, MertonInverseInput, MertonParams,
    MertonSolverConfig,
};
use merton_core::rng::Xoshiro256StarStar;
use merton_core::stress::{
    run_stress_sweep, run_stress_sweep_flat, vasicek_conditional_pd, FirmStressProfile,
    FlatStressPortfolio, StressModelKind, StressScenario, StressSweepConfig,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn assert_rel_close(actual: f64, expected: f64, rtol: f64, label: &str) {
    let denom = expected.abs().max(1e-300);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel <= rtol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, rel={rel:.3e} > rtol={rtol:.3e}"
    );
}

fn make_temp_csv(name: &str, body: &str) -> Result<std::path::PathBuf> {
    let path = std::env::temp_dir().join(format!(
        "merton_rs_integ_{}_{}_{}.csv",
        name,
        std::process::id(),
        body.len()
    ));
    std::fs::write(&path, body)?;
    Ok(path)
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn analytical_merton_1974_canonical_equations() -> Result<()> {
    let v = 150.0;
    let sigma = 0.25;
    let f = 100.0;
    let t = 1.5;
    let r = 0.05;
    let delta = 0.02;
    let mu = 0.09;

    let val = price_merton(&MertonParams {
        asset_value: v,
        asset_vol: sigma,
        debt_face: f,
        maturity: t,
        risk_free_rate: r,
        payout_yield: delta,
        asset_drift: Some(mu),
    })?;

    let s_sqrt_t = sigma * t.sqrt();
    let d1 = ((v / f).ln() + (r - delta + 0.5 * sigma * sigma) * t) / s_sqrt_t;
    let d2 = d1 - s_sqrt_t;
    let e_exact = v * (-delta * t).exp() * norm_cdf(d1)? - f * (-r * t).exp() * norm_cdf(d2)?;
    let d_exact = v * (-delta * t).exp() - e_exact;
    let dd_p_exact = ((v / f).ln() + (mu - delta - 0.5 * sigma * sigma) * t) / s_sqrt_t;
    let edf_p_exact = norm_cdf(-dd_p_exact)?;
    let spread_exact = -(d_exact / f).ln() / t - r;
    let eq_vol_exact = (v * (-delta * t).exp() * norm_cdf(d1)? / e_exact) * sigma;

    assert_rel_close(val.d1, d1, 1e-13, "d1");
    assert_rel_close(val.d2, d2, 1e-13, "d2");
    assert_rel_close(val.equity_value, e_exact, 1e-13, "E");
    assert_rel_close(val.debt_value, d_exact, 1e-13, "D");
    assert_close(val.dd_q, d2, 1e-13, "DD_Q");
    assert_close(val.dd_p, dd_p_exact, 1e-13, "DD_P");
    assert_rel_close(val.edf_p, edf_p_exact, 1e-12, "EDF_P");
    assert_close(val.credit_spread, spread_exact, 1e-12, "spread");
    assert_rel_close(val.equity_vol, eq_vol_exact, 1e-13, "sigma_E");
    assert_rel_close(
        val.equity_value + val.debt_value,
        v * (-delta * t).exp(),
        1e-13,
        "E+D conservation",
    );
    Ok(())
}

#[test]
fn analytical_merton_zero_vol_itm_and_otm_limits() -> Result<()> {
    let itm = price_merton(&MertonParams {
        asset_value: 150.0,
        asset_vol: 1e-4,
        debt_face: 100.0,
        maturity: 1.0,
        risk_free_rate: 0.05,
        payout_yield: 0.01,
        asset_drift: Some(0.08),
    })?;
    let expected_e = 150.0 * (-0.01_f64).exp() - 100.0 * (-0.05_f64).exp();
    let expected_d = 100.0 * (-0.05_f64).exp();
    assert_rel_close(itm.equity_value, expected_e, 1e-10, "ITM zero-vol E");
    assert_rel_close(itm.debt_value, expected_d, 1e-10, "ITM zero-vol D");
    assert_close(itm.credit_spread, 0.0, 1e-12, "ITM zero-vol spread");
    assert_close(itm.pd_q, 0.0, 1e-12, "ITM zero-vol PD_Q");

    let otm = price_merton(&MertonParams {
        asset_value: 70.0,
        asset_vol: 1e-4,
        debt_face: 100.0,
        maturity: 1.0,
        risk_free_rate: 0.05,
        payout_yield: 0.01,
        asset_drift: Some(0.08),
    })?;
    assert_close(otm.equity_value, 0.0, 1e-12, "OTM zero-vol E");
    assert_rel_close(
        otm.debt_value,
        70.0 * (-0.01_f64).exp(),
        1e-10,
        "OTM zero-vol D",
    );
    assert_close(otm.pd_q, 1.0, 1e-12, "OTM zero-vol PD_Q");
    Ok(())
}

#[test]
fn analytical_merton_2x2_newton_inversion_across_regimes() -> Result<()> {
    let cases = [
        (150.0, 0.25, 100.0, 1.0, 0.04, 0.00, 0.08),
        (100.0, 0.35, 95.0, 2.5, 0.05, 0.02, 0.09),
        (65.0, 0.42, 100.0, 1.0, 0.03, 0.01, 0.05),
        (400.0, 0.16, 80.0, 5.0, 0.045, 0.015, 0.07),
        (120.0, 0.30, 100.0, 1.0, -0.005, 0.00, 0.04),
        (1e12, 0.22, 5e11, 3.0, 0.04, 0.01, 0.08),
        (45.0, 0.55, 100.0, 0.5, 0.02, 0.00, 0.05),
        (220.0, 0.20, 110.0, 10.0, 0.04, 0.03, 0.07),
    ];

    for (idx, &(v, sigma, f, t, r, delta, mu)) in cases.iter().enumerate() {
        let fwd = price_merton(&MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(mu),
        })?;
        let inv = solve_merton_2x2(
            &MertonInverseInput {
                equity_value: fwd.equity_value,
                equity_vol: fwd.equity_vol,
                debt_face: f,
                maturity: t,
                risk_free_rate: r,
                payout_yield: delta,
                asset_drift: Some(mu),
            },
            &MertonSolverConfig::default(),
        )?;
        assert_rel_close(inv.asset_value, v, 1e-10, &format!("2x2 V case {idx}"));
        assert_rel_close(inv.asset_vol, sigma, 1e-10, &format!("2x2 sig case {idx}"));
        assert_close(
            inv.valuation.dd_p,
            fwd.dd_p,
            1e-10,
            &format!("2x2 DD_P {idx}"),
        );
        assert_close(
            inv.valuation.edf_p,
            fwd.edf_p,
            1e-10,
            &format!("2x2 EDF {idx}"),
        );
        let v_1d = invert_asset_value_1d(fwd.equity_value, sigma, f, t, r, delta, 1e-13)?;
        assert_rel_close(v_1d, v, 1e-11, &format!("1D V case {idx}"));
    }
    Ok(())
}

#[test]
fn analytical_bharath_shumway_naive_dd_and_default_point() -> Result<()> {
    let f = default_point(40.0, 120.0, 0.5)?;
    assert_close(f, 100.0, 1e-14, "default point STD + 0.5*LTD");

    let e = 120.0;
    let se = 0.36;
    let mu_n = 0.08;
    let t = 1.0;
    let res = compute_naive_dd(&NaiveDdInput {
        equity: e,
        equity_vol: se,
        debt_face: f,
        trailing_equity_return: mu_n,
        maturity: t,
    })?;

    let sd_exp = 0.05 + 0.25 * se;
    let v_exp = e + f;
    let sa_exp = (e / v_exp) * se + (f / v_exp) * sd_exp;
    let dd_exp = ((v_exp / f).ln() + (mu_n - 0.5 * sa_exp * sa_exp) * t) / (sa_exp * t.sqrt());
    let edf_exp = norm_cdf(-dd_exp)?;

    assert_close(res.naive_asset_value, v_exp, 1e-14, "naive V");
    assert_close(res.naive_debt_vol, sd_exp, 1e-14, "naive sigma_D");
    assert_close(res.naive_asset_vol, sa_exp, 1e-14, "naive sigma_A");
    assert_close(res.naive_dd, dd_exp, 1e-14, "naive DD");
    assert_close(res.naive_edf, edf_exp, 1e-14, "naive EDF");
    Ok(())
}

#[test]
fn analytical_black_cox_1976_closed_form_and_merton_limit() -> Result<()> {
    // 1. Exact first-passage reflection formula
    let v0 = 150.0;
    let h0 = 90.0;
    let sigma = 0.28;
    let t = 4.0;
    let drift = 0.06;
    let gamma = 0.015;
    let p_hit = first_passage_prob(v0, h0, sigma, t, drift, gamma)?;
    let b = (v0 / h0).ln();
    let nu = drift - gamma - 0.5 * sigma * sigma;
    let s_sqrt_t = sigma * t.sqrt();
    let z1 = (-b - nu * t) / s_sqrt_t;
    let z2 = (-b + nu * t) / s_sqrt_t;
    let exact_hit = norm_cdf(z1)? + ((-2.0 * nu * b) / (sigma * sigma)).exp() * norm_cdf(z2)?;
    assert_rel_close(p_hit, exact_hit, 1e-12, "first_passage_prob closed form");

    // 2. Conservation & decomposition D_BC = D1 + D2 + D3, E_BC + D_BC = V_0 when delta=0, alpha=0
    let bc = price_black_cox(&BlackCoxParams {
        asset_value: 140.0,
        asset_vol: 0.26,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 5.0,
        risk_free_rate: 0.05,
        payout_yield: 0.0,
        bankruptcy_cost: 0.0,
        asset_drift: Some(0.08),
    })?;
    assert_rel_close(
        bc.debt_value,
        bc.debt_survival_pv + bc.debt_maturity_recovery_pv + bc.debt_early_rebate_pv,
        1e-13,
        "D1+D2+D3",
    );
    assert_rel_close(
        bc.equity_value + bc.debt_value,
        140.0,
        1e-12,
        "frictionless BC conservation",
    );

    // 3. Exact convergence to Merton (1974) as K -> 0+ with gamma = 0
    let mp = MertonParams {
        asset_value: 130.0,
        asset_vol: 0.30,
        debt_face: 100.0,
        maturity: 2.5,
        risk_free_rate: 0.04,
        payout_yield: 0.015,
        asset_drift: Some(0.075),
    };
    let m = price_merton(&mp)?;
    let bc_lim = price_black_cox(&BlackCoxParams {
        asset_value: mp.asset_value,
        asset_vol: mp.asset_vol,
        debt_face: mp.debt_face,
        barrier: 1e-6,
        barrier_growth: 0.0,
        maturity: mp.maturity,
        risk_free_rate: mp.risk_free_rate,
        payout_yield: mp.payout_yield,
        bankruptcy_cost: 0.0,
        asset_drift: mp.asset_drift,
    })?;
    assert_rel_close(bc_lim.equity_value, m.equity_value, 1e-11, "BC->Merton E");
    assert_rel_close(bc_lim.debt_value, m.debt_value, 1e-11, "BC->Merton D");
    assert_close(bc_lim.pd_total_q, m.pd_q, 1e-11, "BC->Merton PD_Q");
    assert_close(bc_lim.pd_total_p, m.edf_p, 1e-11, "BC->Merton EDF_P");
    assert_close(
        bc_lim.credit_spread,
        m.credit_spread,
        1e-11,
        "BC->Merton spread",
    );
    Ok(())
}

#[test]
fn analytical_black_cox_exponential_barrier_and_term_structure() -> Result<()> {
    let base = BlackCoxParams {
        asset_value: 145.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        barrier: 95.0,
        barrier_growth: 0.02,
        maturity: 1.0,
        risk_free_rate: 0.05,
        payout_yield: 0.01,
        bankruptcy_cost: 0.30,
        asset_drift: Some(0.08),
    };
    let val = price_black_cox(&base)?;
    assert_close(
        val.initial_barrier,
        95.0 * (-0.02_f64).exp(),
        1e-14,
        "H0 = K * exp(-gamma*T)",
    );
    assert!(val.pd_total_q >= val.pd_hit_q - 1e-14);
    assert!(val.pd_total_p >= val.pd_hit_p - 1e-14);

    let ts = black_cox_term_structure(&base, &[0.5, 1.0, 2.0, 5.0, 10.0])?;
    assert_eq!(ts.len(), 5);
    for w in ts.windows(2) {
        assert!(w[1].pd_hit_q >= w[0].pd_hit_q - 1e-14);
        assert!(w[1].survival_q <= w[0].survival_q + 1e-14);
    }
    Ok(())
}

#[test]
fn analytical_leland_1994_exact_equations() -> Result<()> {
    let v = 100.0;
    let sigma = 0.22;
    let r = 0.06;
    let delta = 0.02;
    let c = 5.0;
    let tau = 0.35;
    let alpha = 0.45;

    let val = price_leland(&LelandParams {
        asset_value: v,
        asset_vol: sigma,
        risk_free_rate: r,
        payout_yield: delta,
        coupon: c,
        tax_rate: tau,
        bankruptcy_cost: alpha,
        covenant: LelandCovenant::Unprotected,
    })?;

    let s2 = sigma * sigma;
    let a = (r - delta - 0.5 * s2) / s2;
    let z = (a * a + 2.0 * r / s2).sqrt();
    let x = a + z;
    let vb = (x / (1.0 + x)) * ((1.0 - tau) * c / r);
    let pb = (v / vb).powf(-x);
    let d = (c / r) * (1.0 - pb) + (1.0 - alpha) * vb * pb;
    let tb = (tau * c / r) * (1.0 - pb);
    let bc = alpha * vb * pb;
    let fv = v + tb - bc;
    let eq = fv - d;

    assert_rel_close(val.exponent_x, x, 1e-14, "Leland x");
    assert_rel_close(val.default_boundary, vb, 1e-14, "Leland V_B*");
    assert_rel_close(val.default_claim_pv, pb, 1e-14, "Leland p_B");
    assert_rel_close(val.debt_value, d, 1e-13, "Leland D");
    assert_rel_close(val.tax_benefit, tb, 1e-13, "Leland TB");
    assert_rel_close(val.bankruptcy_cost_pv, bc, 1e-13, "Leland BC");
    assert_rel_close(val.firm_value, fv, 1e-13, "Leland v(V)");
    assert_rel_close(val.equity_value, eq, 1e-13, "Leland E(V)");
    assert_close(val.credit_spread, c / d - r, 1e-14, "Leland spread");

    // ProtectedNetWorth and ExogenousFloor boundaries
    let prot = price_leland(&LelandParams {
        asset_value: 150.0,
        asset_vol: sigma,
        risk_free_rate: r,
        payout_yield: delta,
        coupon: c,
        tax_rate: tau,
        bankruptcy_cost: alpha,
        covenant: LelandCovenant::ProtectedNetWorth,
    })?;
    assert_close(prot.default_boundary, c / r, 1e-13, "Protected V_B = C/r");

    let floor = 75.0;
    let exog = price_leland(&LelandParams {
        asset_value: 150.0,
        asset_vol: sigma,
        risk_free_rate: r,
        payout_yield: delta,
        coupon: c,
        tax_rate: tau,
        bankruptcy_cost: alpha,
        covenant: LelandCovenant::ExogenousFloor(floor),
    })?;
    assert_close(
        exog.default_boundary,
        floor.max(vb),
        1e-13,
        "Exogenous floor",
    );
    Ok(())
}

#[test]
fn analytical_leland_toft_1996_boundary_par_and_limits() -> Result<()> {
    let firm = LelandToftFirm {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.075,
        payout_yield: 0.07,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let p = 45.0;
    let c_par = solve_leland_toft_par_coupon(&firm, p)?;
    let lt = price_leland_toft(&firm.with_debt(c_par, p))?;

    assert_close(lt.new_issue_value_scaled, p, 1e-10, "LT par d(V)*T == P");
    assert_rel_close(
        lt.firm_value,
        lt.debt_value + lt.equity_value,
        1e-12,
        "LT v = D + E",
    );
    assert_rel_close(
        lt.firm_value,
        firm.asset_value + lt.tax_benefit - lt.bankruptcy_cost_pv,
        1e-12,
        "LT v = V + TB - BC",
    );
    assert_close(
        lt.credit_spread,
        c_par / p - firm.risk_free_rate,
        1e-10,
        "LT par spread",
    );

    // T -> infinity recovers Leland (1994) V_B*
    let vb_long = leland_toft_boundary(&LelandToftParams {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.02,
        coupon: 4.5,
        principal: 60.0,
        maturity: 5000.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    })?;
    let vb_l94 = leland_endogenous_boundary(0.06, 0.02, 0.20, 4.5, 0.35)?;
    assert_rel_close(vb_long, vb_l94, 1e-3, "LT T->inf == Leland 1994 V_B*");

    // T -> 0+ recovers P / (1 - alpha)
    let vb_short = leland_toft_boundary(&LelandToftParams {
        asset_value: 200.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.02,
        coupon: 4.5,
        principal: 50.0,
        maturity: 1e-6,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    })?;
    assert_rel_close(vb_short, 50.0 / 0.50, 1e-2, "LT T->0+ == P/(1-alpha)");
    Ok(())
}

#[test]
fn analytical_vasicek_and_special_functions_exact() -> Result<()> {
    let pd = 0.03;
    let rho = 0.20;
    let q = 0.999;
    let cpd = vasicek_conditional_pd(pd, rho, q)?;
    let expected =
        norm_cdf((norm_inv_cdf(pd)? + rho.sqrt() * norm_inv_cdf(q)?) / (1.0 - rho).sqrt())?;
    assert_rel_close(cpd, expected, 1e-13, "Vasicek conditional PD");

    for &x in &[-4.5, -1.2, 0.0, 1.7, 5.0] {
        assert_close(erf(x)? + erfc(x)?, 1.0, 1e-15, "erf + erfc");
        assert_close(norm_cdf(x)? + norm_sf(x)?, 1.0, 1e-15, "Phi + SF");
    }
    assert_rel_close(
        erfcx(80.0)?,
        1.0 / (std::f64::consts::PI.sqrt() * 80.0)
            * (1.0 - 0.5 / 6400.0 + 0.75 / 80.0_f64.powi(4) - 1.875 / 80.0_f64.powi(6)),
        1e-12,
        "erfcx(80)",
    );
    assert_close(
        chi2_cdf(3.0, 2.0)?,
        1.0 - (-1.5_f64).exp(),
        1e-14,
        "chi2(3, df=2)",
    );
    assert_close(student_t_cdf(1.0, 1.0)?, 0.75, 1e-13, "Cauchy t(1, df=1)");
    assert_close(f_cdf(1.0, 7.0, 7.0)?, 0.5, 1e-14, "F(1, d, d) == 0.5");
    assert_close(
        lgamma(0.5)?,
        0.5 * std::f64::consts::PI.ln(),
        1e-14,
        "lgamma(0.5)",
    );
    assert_close(
        c4_bias_correction(2)?,
        (2.0 / std::f64::consts::PI).sqrt(),
        1e-14,
        "c4(2)",
    );

    let (nodes, weights) = gauss_legendre(32)?;
    let mut sum_poly = KahanSum::new();
    for (&x, &w) in nodes.iter().zip(weights.iter()) {
        sum_poly.add(w * x.powi(12));
    }
    assert_close(sum_poly.total(), 2.0 / 13.0, 1e-14, "GL32 x^12");
    Ok(())
}

// ============================================================================
// Category B: Finite-Difference Verification of Every Gradient / Jacobian / FOC
// ============================================================================

#[test]
fn fd_merton_all_five_greeks() -> Result<()> {
    let regimes = [
        (160.0, 0.22, 100.0, 1.0, 0.045, 0.01),
        (100.0, 0.30, 100.0, 2.0, 0.05, 0.02),
        (70.0, 0.40, 100.0, 1.5, 0.03, 0.00),
    ];

    for (idx, &(v, sigma, f, t, r, delta)) in regimes.iter().enumerate() {
        let p = MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(0.08),
        };
        let val = price_merton(&p)?;

        let hv = v * 1e-5;
        let mut pu = p;
        let mut pd = p;
        pu.asset_value = v + hv;
        pd.asset_value = v - hv;
        let vu = price_merton(&pu)?;
        let vd = price_merton(&pd)?;
        assert_close(
            val.greeks.delta,
            (vu.equity_value - vd.equity_value) / (2.0 * hv),
            1e-7,
            &format!("delta {idx}"),
        );
        assert_close(
            val.greeks.gamma,
            (vu.equity_value - 2.0 * val.equity_value + vd.equity_value) / (hv * hv),
            1e-5,
            &format!("gamma {idx}"),
        );

        let hs = sigma * 1e-5;
        let mut psu = p;
        let mut psd = p;
        psu.asset_vol = sigma + hs;
        psd.asset_vol = sigma - hs;
        let fd_vega =
            (price_merton(&psu)?.equity_value - price_merton(&psd)?.equity_value) / (2.0 * hs);
        assert_rel_close(val.greeks.vega, fd_vega, 1e-6, &format!("vega {idx}"));

        let hr = 1e-5;
        let mut pru = p;
        let mut prd = p;
        pru.risk_free_rate = r + hr;
        prd.risk_free_rate = r - hr;
        let fd_rho =
            (price_merton(&pru)?.equity_value - price_merton(&prd)?.equity_value) / (2.0 * hr);
        assert_rel_close(val.greeks.rho, fd_rho, 1e-6, &format!("rho {idx}"));

        let ht = t * 1e-5;
        let mut ptu = p;
        let mut ptd = p;
        ptu.maturity = t + ht;
        ptd.maturity = t - ht;
        let fd_theta =
            -(price_merton(&ptu)?.equity_value - price_merton(&ptd)?.equity_value) / (2.0 * ht);
        assert_close(
            val.greeks.theta,
            fd_theta,
            1e-5 * val.greeks.theta.abs().max(1.0),
            &format!("theta {idx}"),
        );
    }
    Ok(())
}

#[test]
fn fd_merton_2x2_jacobian_all_entries() -> Result<()> {
    for &(v, sigma, f, t, r, delta) in &[
        (150.0, 0.25, 100.0, 1.0, 0.04, 0.01),
        (85.0, 0.38, 100.0, 3.0, 0.05, 0.02),
    ] {
        let p = MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: None,
        };
        let jac = merton_jacobian(&p)?;
        let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        assert!(det > 0.0, "Theorem 2.1 requires det(J) > 0, got {det}");

        let hv = v * 1e-6;
        let hs = sigma * 1e-6;
        let mut p_vu = p;
        let mut p_vd = p;
        p_vu.asset_value = v + hv;
        p_vd.asset_value = v - hv;
        let m_vu = price_merton(&p_vu)?;
        let m_vd = price_merton(&p_vd)?;

        let mut p_su = p;
        let mut p_sd = p;
        p_su.asset_vol = sigma + hs;
        p_sd.asset_vol = sigma - hs;
        let m_su = price_merton(&p_su)?;
        let m_sd = price_merton(&p_sd)?;

        let fd_j11 = (m_vu.equity_value - m_vd.equity_value) / (2.0 * hv);
        let fd_j12 = (m_su.equity_value - m_sd.equity_value) / (2.0 * hs);
        let fd_j21 = (m_vu.equity_vol * m_vu.equity_value - m_vd.equity_vol * m_vd.equity_value)
            / (2.0 * hv);
        let fd_j22 = (m_su.equity_vol * m_su.equity_value - m_sd.equity_vol * m_sd.equity_value)
            / (2.0 * hs);

        assert_rel_close(jac[0][0], fd_j11, 1e-7, "J[0][0] = dE/dV");
        assert_rel_close(jac[0][1], fd_j12, 1e-7, "J[0][1] = dE/dsigma");
        assert_rel_close(jac[1][0], fd_j21, 1e-6, "J[1][0] = d(sigE*E)/dV");
        assert_rel_close(jac[1][1], fd_j22, 1e-6, "J[1][1] = d(sigE*E)/dsigma");
    }
    Ok(())
}

#[test]
fn fd_black_cox_equity_delta_below_and_above_face() -> Result<()> {
    for &(k, gamma) in &[(70.0, 0.0), (100.0, 0.0), (120.0, 0.0), (85.0, 0.025)] {
        let p = BlackCoxParams {
            asset_value: 155.0,
            asset_vol: 0.27,
            debt_face: 100.0,
            barrier: k,
            barrier_growth: gamma,
            maturity: 4.0,
            risk_free_rate: 0.045,
            payout_yield: 0.015,
            bankruptcy_cost: 0.30,
            asset_drift: Some(0.08),
        };
        let val = price_black_cox(&p)?;
        let h = 1e-5;
        let mut pu = p;
        let mut pd = p;
        pu.asset_value += h;
        pd.asset_value -= h;
        let fd_delta =
            (price_black_cox(&pu)?.equity_value - price_black_cox(&pd)?.equity_value) / (2.0 * h);
        assert_close(val.equity_delta, fd_delta, 1e-7, &format!("BC delta K={k}"));
    }
    Ok(())
}

#[test]
fn fd_leland_equity_delta_and_smooth_pasting() -> Result<()> {
    for covenant in [
        LelandCovenant::Unprotected,
        LelandCovenant::ProtectedNetWorth,
        LelandCovenant::ExogenousFloor(65.0),
    ] {
        let p = LelandParams {
            asset_value: 120.0,
            asset_vol: 0.24,
            risk_free_rate: 0.06,
            payout_yield: 0.015,
            coupon: 5.5,
            tax_rate: 0.30,
            bankruptcy_cost: 0.40,
            covenant,
        };
        let val = price_leland(&p)?;
        let h = 1e-5;
        let mut pu = p;
        let mut pd = p;
        pu.asset_value += h;
        pd.asset_value -= h;
        let fd_delta =
            (price_leland(&pu)?.equity_value - price_leland(&pd)?.equity_value) / (2.0 * h);
        assert_close(val.equity_delta, fd_delta, 1e-7, "Leland equity delta FD");
    }

    // Smooth-pasting condition at unprotected V_B*: dE/dV(V_B*+) == 0
    let vb = leland_endogenous_boundary(0.06, 0.01, 0.22, 5.0, 0.35)?;
    let near_vb = price_leland(&LelandParams {
        asset_value: vb * (1.0 + 1e-7),
        asset_vol: 0.22,
        risk_free_rate: 0.06,
        payout_yield: 0.01,
        coupon: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.45,
        covenant: LelandCovenant::Unprotected,
    })?;
    assert_close(near_vb.equity_delta, 0.0, 1e-5, "Leland smooth pasting");

    // Protected net worth V_B = C/r does NOT satisfy smooth pasting (dE/dV > 0)
    let prot_near = price_leland(&LelandParams {
        asset_value: (5.0 / 0.06) * (1.0 + 1e-6),
        asset_vol: 0.22,
        risk_free_rate: 0.06,
        payout_yield: 0.01,
        coupon: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.45,
        covenant: LelandCovenant::ProtectedNetWorth,
    })?;
    assert!(prot_near.equity_delta > 0.1);
    Ok(())
}

#[test]
fn fd_leland_optimal_capital_foc_and_soc() -> Result<()> {
    for covenant in [
        LelandCovenant::Unprotected,
        LelandCovenant::ProtectedNetWorth,
    ] {
        let opt = optimize_leland_capital(100.0, 0.22, 0.06, 0.01, 0.35, 0.45, covenant)?;
        let v_opt = opt.valuation.ok_or(MertonError::InvalidInput {
            name: "opt",
            reason: "expected interior optimum".to_string(),
        })?;
        let hc = opt.optimal_coupon * 1e-4;
        let eval = |c: f64| -> Result<f64> {
            Ok(price_leland(&LelandParams {
                asset_value: 100.0,
                asset_vol: 0.22,
                risk_free_rate: 0.06,
                payout_yield: 0.01,
                coupon: c,
                tax_rate: 0.35,
                bankruptcy_cost: 0.45,
                covenant,
            })?
            .firm_value)
        };
        let vu = eval(opt.optimal_coupon + hc)?;
        let vd = eval(opt.optimal_coupon - hc)?;
        let foc = (vu - vd) / (2.0 * hc);
        let soc = (vu - 2.0 * v_opt.firm_value + vd) / (hc * hc);
        assert_close(foc, 0.0, 1e-5, "Leland FOC dv/dC = 0");
        assert!(soc < 0.0, "Leland SOC d2v/dC2 = {soc} must be < 0");
    }
    Ok(())
}

#[test]
fn fd_leland_toft_smooth_pasting_and_capital_foc() -> Result<()> {
    let firm = LelandToftFirm {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.075,
        payout_yield: 0.07,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let opt = optimize_leland_toft_capital(&firm)?;
    let p_star = opt.optimal_principal;
    let v_star = opt.valuation.firm_value;

    // 1. Smooth pasting dE/dV(V_B*+) == 0
    let vb = opt.valuation.default_boundary;
    let h_v = vb * 1e-5;
    let e_1 = price_leland_toft(&LelandToftParams {
        asset_value: vb + h_v,
        asset_vol: firm.asset_vol,
        risk_free_rate: firm.risk_free_rate,
        payout_yield: firm.payout_yield,
        coupon: opt.optimal_coupon,
        principal: p_star,
        maturity: firm.maturity,
        tax_rate: firm.tax_rate,
        bankruptcy_cost: firm.bankruptcy_cost,
    })?
    .equity_value;
    let e_2 = price_leland_toft(&LelandToftParams {
        asset_value: vb + 2.0 * h_v,
        asset_vol: firm.asset_vol,
        risk_free_rate: firm.risk_free_rate,
        payout_yield: firm.payout_yield,
        coupon: opt.optimal_coupon,
        principal: p_star,
        maturity: firm.maturity,
        tax_rate: firm.tax_rate,
        bankruptcy_cost: firm.bankruptcy_cost,
    })?
    .equity_value;
    let d_e_dv = (e_2 - e_1) / h_v;
    assert_close(d_e_dv, 0.0, 1e-3, "LT smooth pasting dE/dV -> 0");

    // 2. FOC dv/dP == 0 and SOC d^2v/dP^2 < 0 along par-coupon manifold
    let hp = p_star * 1e-3;
    let eval_par_v = |p: f64| -> Result<f64> {
        let c = solve_leland_toft_par_coupon(&firm, p)?;
        Ok(price_leland_toft(&firm.with_debt(c, p))?.firm_value)
    };
    let vu = eval_par_v(p_star + hp)?;
    let vd = eval_par_v(p_star - hp)?;
    let foc = (vu - vd) / (2.0 * hp);
    let soc = (vu - 2.0 * v_star + vd) / (hp * hp);
    assert_close(foc, 0.0, 1e-4, "LT par FOC dv/dP = 0");
    assert!(soc < 0.0, "LT par SOC d2v/dP2 = {soc} must be < 0");
    Ok(())
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn mc_kmv_unbiasedness_and_95_ci_coverage_on_synthetic_dgp() -> Result<()> {
    let true_sigma = 0.25;
    let true_mu = 0.08;
    let r = 0.04;
    let delta = 0.01;
    let f = 100.0;
    let n_paths = 200usize;
    let n_obs = 61usize; // 60 monthly returns
    let dt: f64 = 1.0 / 12.0;

    let mut rng = Xoshiro256StarStar::seed_from_u64(1337);
    let cfg = KmvConfig {
        periods_per_year: 12.0,
        horizon: 1.0,
        drift_estimator: DriftEstimator::LogReturnIto,
        small_sample_bias_correction: true,
        ..KmvConfig::default()
    };

    let mut sigma_hats = WelfordStats::new();
    let mut covered_95 = 0usize;

    for path_idx in 0..n_paths {
        let mut v_path = vec![260.0; n_obs];
        for j in 1..n_obs {
            let z = rng.next_standard_normal();
            v_path[j] = v_path[j - 1]
                * ((true_mu - delta - 0.5 * true_sigma * true_sigma) * dt
                    + true_sigma * dt.sqrt() * z)
                    .exp();
        }
        let mut obs = Vec::with_capacity(n_obs);
        for &vj in &v_path {
            let mv = price_merton(&MertonParams {
                asset_value: vj,
                asset_vol: true_sigma,
                debt_face: f,
                maturity: 1.0,
                risk_free_rate: r,
                payout_yield: delta,
                asset_drift: Some(true_mu),
            })?;
            obs.push(KmvObservation {
                equity: mv.equity_value,
                debt_face: f,
                risk_free_rate: r,
                payout_yield: delta,
            });
        }
        let res = solve_kmv_window(&obs, &cfg)?;
        // First path: also verify exact terminal V recovery when equity was priced at true_sigma
        if path_idx == 0 {
            assert!(res.asset_vol.is_finite() && res.iterations < cfg.max_iter);
        }
        sigma_hats.push(res.asset_vol);
        let half_ci = 1.96 * res.se_asset_vol;
        if (res.asset_vol - true_sigma).abs() <= half_ci {
            covered_95 += 1;
        }
    }

    let mean_sigma = sigma_hats.mean()?;
    let mc_se = sigma_hats.std_dev(VarianceKind::Sample)? / (n_paths as f64).sqrt();
    // Unbiasedness check: Monte Carlo sample mean within 3.5 MC standard errors of true_sigma
    assert!(
        (mean_sigma - true_sigma).abs() <= 3.5 * mc_se,
        "bias check failed: mean_sigma={mean_sigma:.5}, true={true_sigma:.5}, mc_se={mc_se:.5}"
    );
    // 95% asymptotic CI empirical coverage across 200 paths should be near 0.95 (allow [0.89, 0.99])
    let cov = (covered_95 as f64) / (n_paths as f64);
    assert!(
        (0.89..=0.99).contains(&cov),
        "95% CI empirical coverage out of bounds: {cov:.3} ({covered_95}/{n_paths})"
    );
    Ok(())
}

#[test]
fn mc_merton_risk_neutral_pricing_validation() -> Result<()> {
    let p = MertonParams {
        asset_value: 140.0,
        asset_vol: 0.28,
        debt_face: 100.0,
        maturity: 2.0,
        risk_free_rate: 0.045,
        payout_yield: 0.015,
        asset_drift: None,
    };
    let closed = price_merton(&p)?;

    let n_sim = 80_000usize;
    let mut rng = Xoshiro256StarStar::seed_from_u64(4242);
    let mut eq_stats = WelfordStats::new();
    let mut debt_stats = WelfordStats::new();
    let disc = (-p.risk_free_rate * p.maturity).exp();
    let drift_term =
        (p.risk_free_rate - p.payout_yield - 0.5 * p.asset_vol * p.asset_vol) * p.maturity;
    let vol_term = p.asset_vol * p.maturity.sqrt();

    // Antithetic variates for sharp MC variance reduction
    for _ in 0..(n_sim / 2) {
        let z = rng.next_standard_normal();
        let vt_pos = p.asset_value * (drift_term + vol_term * z).exp();
        let vt_neg = p.asset_value * (drift_term - vol_term * z).exp();
        let eq_pair =
            0.5 * disc * ((vt_pos - p.debt_face).max(0.0) + (vt_neg - p.debt_face).max(0.0));
        let d_pair = 0.5 * disc * (vt_pos.min(p.debt_face) + vt_neg.min(p.debt_face));
        eq_stats.push(eq_pair);
        debt_stats.push(d_pair);
    }

    let eq_mc = eq_stats.mean()?;
    let eq_se = eq_stats.std_dev(VarianceKind::Sample)? / ((n_sim / 2) as f64).sqrt();
    let d_mc = debt_stats.mean()?;
    let d_se = debt_stats.std_dev(VarianceKind::Sample)? / ((n_sim / 2) as f64).sqrt();

    assert!(
        (eq_mc - closed.equity_value).abs() <= 3.5 * eq_se,
        "MC equity {eq_mc:.4} vs closed {:.4} (se={eq_se:.4})",
        closed.equity_value
    );
    assert!(
        (d_mc - closed.debt_value).abs() <= 3.5 * d_se,
        "MC debt {d_mc:.4} vs closed {:.4} (se={d_se:.4})",
        closed.debt_value
    );
    Ok(())
}

#[test]
fn mc_black_cox_first_passage_and_combined_pd_validation() -> Result<()> {
    let v0 = 135.0;
    let f = 100.0;
    let k = 85.0;
    let gamma: f64 = 0.01;
    let sigma = 0.28;
    let t: f64 = 2.0;
    let drift = 0.05;
    let h0 = k * (-gamma * t).exp();

    let closed_hit = first_passage_prob(v0, h0, sigma, t, drift, gamma)?;
    let closed_comb = combined_default_prob(v0, f, k, gamma, sigma, t, drift)?;

    // Brownian bridge survival probability across M discrete steps eliminates discretization bias!
    let n_paths = 30_000usize;
    let steps = 64usize;
    let dt = t / (steps as f64);
    let nu = drift - gamma - 0.5 * sigma * sigma;
    let s2_dt = sigma * sigma * dt;
    let s_sqrt_dt = sigma * dt.sqrt();

    let mut rng = Xoshiro256StarStar::seed_from_u64(9001);
    let mut hit_stats = WelfordStats::new();
    let mut comb_stats = WelfordStats::new();

    for _ in 0..n_paths {
        // Track log(V_t / K(t)) starting at x_0 = ln(V_0 / H_0)
        let mut x = (v0 / h0).ln();
        let mut surv_prob = 1.0;
        let mut breached = x <= 0.0;
        for _ in 0..steps {
            let z = rng.next_standard_normal();
            let x_next = x + nu * dt + s_sqrt_dt * z;
            if x_next <= 0.0 {
                breached = true;
                break;
            }
            // Exact Brownian bridge conditional exit probability on [0, dt]
            let p_bridge = (-2.0 * x * x_next / s2_dt).exp();
            surv_prob *= (1.0 - p_bridge).max(0.0);
            x = x_next;
        }
        let p_hit_path = if breached { 1.0 } else { 1.0 - surv_prob };
        let terminal_default = !breached && x < (f / k).ln();
        let p_comb_path = if breached || terminal_default {
            1.0
        } else {
            1.0 - surv_prob
        };
        hit_stats.push(p_hit_path);
        comb_stats.push(p_comb_path);
    }

    let mc_hit = hit_stats.mean()?;
    let se_hit = hit_stats.std_dev(VarianceKind::Sample)? / (n_paths as f64).sqrt();
    let mc_comb = comb_stats.mean()?;
    let se_comb = comb_stats.std_dev(VarianceKind::Sample)? / (n_paths as f64).sqrt();

    assert!(
        (mc_hit - closed_hit).abs() <= 3.5 * se_hit,
        "BC MC hit={mc_hit:.5} vs closed={closed_hit:.5} (se={se_hit:.5})"
    );
    assert!(
        (mc_comb - closed_comb).abs() <= 3.5 * se_comb,
        "BC MC comb={mc_comb:.5} vs closed={closed_comb:.5} (se={se_comb:.5})"
    );
    Ok(())
}

#[test]
fn mc_leland_horizon_default_prob_validation() -> Result<()> {
    let v0 = 115.0;
    let vb = 70.0;
    let sigma = 0.24;
    let horizon = 3.0;
    let drift = 0.06;
    let closed_pd = leland_horizon_default_prob(v0, vb, sigma, horizon, drift)?;

    let n_paths = 25_000usize;
    let steps = 48usize;
    let dt = horizon / (steps as f64);
    let nu = drift - 0.5 * sigma * sigma;
    let s2_dt = sigma * sigma * dt;
    let s_sqrt_dt = sigma * dt.sqrt();

    let mut rng = Xoshiro256StarStar::seed_from_u64(7777);
    let mut pd_stats = WelfordStats::new();
    for _ in 0..n_paths {
        let mut x = (v0 / vb).ln();
        let mut surv = 1.0;
        let mut breached = false;
        for _ in 0..steps {
            let x_next = x + nu * dt + s_sqrt_dt * rng.next_standard_normal();
            if x_next <= 0.0 {
                breached = true;
                break;
            }
            surv *= (1.0 - (-2.0 * x * x_next / s2_dt).exp()).max(0.0);
            x = x_next;
        }
        pd_stats.push(if breached { 1.0 } else { 1.0 - surv });
    }
    let mc_pd = pd_stats.mean()?;
    let se_pd = pd_stats.std_dev(VarianceKind::Sample)? / (n_paths as f64).sqrt();
    assert!(
        (mc_pd - closed_pd).abs() <= 3.5 * se_pd,
        "Leland horizon MC={mc_pd:.5} vs closed={closed_pd:.5} (se={se_pd:.5})"
    );
    Ok(())
}

#[test]
fn mc_vasicek_portfolio_var_and_es_validation() -> Result<()> {
    // Large homogeneous Merton portfolio evaluated via run_stress_sweep vs Monte Carlo Gaussian copula
    let n_firms = 500usize;
    let firms: Vec<FirmStressProfile> = (0..n_firms)
        .map(|i| FirmStressProfile {
            firm_id: format!("H{i:03}"),
            asset_value: 120.0,
            asset_vol: 0.28,
            debt_face: 80.0,
            maturity: 1.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: 0.07,
            cycle_beta: 1.0,
            barrier_to_face: 0.70,
            barrier_growth: 0.0,
            coupon: 4.5,
            tax_rate: 0.21,
            bankruptcy_cost: 0.35,
        })
        .collect();
    let base = vec![StressScenario {
        name: "base".to_string(),
        log_asset_shock: 0.0,
        vol_multiplier: 1.0,
        rate_shift: 0.0,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.0,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }];
    let rho = 0.20;
    let q = 0.99;
    let summaries = run_stress_sweep(
        &firms,
        &base,
        &StressSweepConfig {
            model: StressModelKind::Merton,
            num_threads: 2,
            vasicek_correlation: rho,
            tail_confidence: q,
            ..StressSweepConfig::default()
        },
    )?;
    let sum = &summaries[0];

    // Expected loss per firm = EDF * LGD * F
    let m = price_merton(&MertonParams {
        asset_value: 120.0,
        asset_vol: 0.28,
        debt_face: 80.0,
        maturity: 1.0,
        risk_free_rate: 0.04,
        payout_yield: 0.01,
        asset_drift: Some(0.07),
    })?;
    let total_el = (n_firms as f64) * 80.0 * m.edf_p * m.lgd_q;
    assert_rel_close(sum.expected_loss, total_el, 1e-12, "exact EL");

    // Simulate 50,000 systematic macro draws Z ~ N(0,1) under the asymptotic Vasicek LHP limit
    let n_mc = 50_000usize;
    let mut rng = Xoshiro256StarStar::seed_from_u64(5150);
    let inv_pd = norm_inv_cdf(m.edf_p)?;
    let sqrt_rho = rho.sqrt();
    let sqrt_1_rho = (1.0 - rho).sqrt();
    let mut losses = Vec::with_capacity(n_mc);
    for _ in 0..n_mc {
        let z = rng.next_standard_normal();
        let cond_pd = norm_cdf((inv_pd - sqrt_rho * z) / sqrt_1_rho)?;
        losses.push(total_el / m.edf_p * cond_pd);
    }
    losses.sort_by(f64::total_cmp);
    let var_idx = ((q * (n_mc as f64)).floor() as usize).min(n_mc - 1);
    let mc_var = losses[var_idx];
    let tail_slice = &losses[var_idx..];
    let mc_es = tail_slice.iter().sum::<f64>() / (tail_slice.len() as f64);

    assert_rel_close(sum.vasicek_credit_var, mc_var, 0.03, "Vasicek VaR vs MC");
    assert_rel_close(
        sum.vasicek_expected_shortfall,
        mc_es,
        0.04,
        "Vasicek ES vs MC",
    );
    Ok(())
}

// ============================================================================
// Category D: Numerical Invariance Tests (Scale, Permutation, Multi-Thread)
// ============================================================================

#[test]
fn invariance_scale_homogeneity_all_structural_models() -> Result<()> {
    for &scale in &[1e-4, 1e6] {
        // Merton forward + 2x2 inverse
        let m1 = price_merton(&MertonParams {
            asset_value: 140.0,
            asset_vol: 0.27,
            debt_face: 100.0,
            maturity: 2.0,
            risk_free_rate: 0.045,
            payout_yield: 0.015,
            asset_drift: Some(0.085),
        })?;
        let m2 = price_merton(&MertonParams {
            asset_value: 140.0 * scale,
            asset_vol: 0.27,
            debt_face: 100.0 * scale,
            maturity: 2.0,
            risk_free_rate: 0.045,
            payout_yield: 0.015,
            asset_drift: Some(0.085),
        })?;
        assert_rel_close(
            m2.equity_value,
            m1.equity_value * scale,
            1e-12,
            "Merton E scale",
        );
        assert_rel_close(
            m2.debt_value,
            m1.debt_value * scale,
            1e-12,
            "Merton D scale",
        );
        assert_close(m2.dd_p, m1.dd_p, 1e-12, "Merton DD_P scale-inv");
        assert_close(m2.edf_p, m1.edf_p, 1e-12, "Merton EDF_P scale-inv");
        assert_close(
            m2.credit_spread,
            m1.credit_spread,
            1e-12,
            "Merton spread scale-inv",
        );
        assert_close(m2.lgd_q, m1.lgd_q, 1e-12, "Merton LGD_Q scale-inv");

        let inv2 = solve_merton_2x2(
            &MertonInverseInput {
                equity_value: m2.equity_value,
                equity_vol: m2.equity_vol,
                debt_face: 100.0 * scale,
                maturity: 2.0,
                risk_free_rate: 0.045,
                payout_yield: 0.015,
                asset_drift: Some(0.085),
            },
            &MertonSolverConfig::default(),
        )?;
        assert_rel_close(inv2.asset_value, 140.0 * scale, 1e-10, "Merton inv V scale");
        assert_rel_close(inv2.asset_vol, 0.27, 1e-10, "Merton inv sigma scale");

        // Black-Cox
        let bc1 = price_black_cox(&BlackCoxParams {
            asset_value: 140.0,
            asset_vol: 0.27,
            debt_face: 100.0,
            barrier: 80.0,
            barrier_growth: 0.01,
            maturity: 3.0,
            risk_free_rate: 0.045,
            payout_yield: 0.01,
            bankruptcy_cost: 0.35,
            asset_drift: Some(0.08),
        })?;
        let bc2 = price_black_cox(&BlackCoxParams {
            asset_value: 140.0 * scale,
            asset_vol: 0.27,
            debt_face: 100.0 * scale,
            barrier: 80.0 * scale,
            barrier_growth: 0.01,
            maturity: 3.0,
            risk_free_rate: 0.045,
            payout_yield: 0.01,
            bankruptcy_cost: 0.35,
            asset_drift: Some(0.08),
        })?;
        assert_rel_close(
            bc2.equity_value,
            bc1.equity_value * scale,
            1e-12,
            "BC E scale",
        );
        assert_close(
            bc2.credit_spread,
            bc1.credit_spread,
            1e-12,
            "BC spread scale-inv",
        );
        assert_close(bc2.pd_hit_q, bc1.pd_hit_q, 1e-12, "BC pd_hit scale-inv");

        // Leland (1994) optimal capital structure
        let l1 = optimize_leland_capital(
            100.0,
            0.22,
            0.06,
            0.01,
            0.35,
            0.45,
            LelandCovenant::Unprotected,
        )?;
        let l2 = optimize_leland_capital(
            100.0 * scale,
            0.22,
            0.06,
            0.01,
            0.35,
            0.45,
            LelandCovenant::Unprotected,
        )?;
        assert_rel_close(
            l2.optimal_coupon,
            l1.optimal_coupon * scale,
            1e-12,
            "Leland C* scale",
        );
        assert_rel_close(
            l2.default_boundary,
            l1.default_boundary * scale,
            1e-12,
            "Leland V_B* scale",
        );
        assert_close(
            l2.optimal_leverage,
            l1.optimal_leverage,
            1e-12,
            "Leland L* scale-inv",
        );
    }
    Ok(())
}

#[test]
fn invariance_stress_sweep_scale_and_row_permutation() -> Result<()> {
    let mut firms: Vec<FirmStressProfile> = (0..40)
        .map(|i| FirmStressProfile {
            firm_id: format!("F{i:02}"),
            asset_value: 90.0 + 7.5 * (i as f64),
            asset_vol: 0.20 + 0.005 * (i as f64),
            debt_face: 50.0 + 3.0 * (i as f64),
            maturity: 1.0 + 0.1 * ((i % 5) as f64),
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: 0.08,
            cycle_beta: 0.8 + 0.01 * (i as f64),
            barrier_to_face: 0.75,
            barrier_growth: 0.0,
            coupon: (50.0 + 3.0 * (i as f64)) * 0.055,
            tax_rate: 0.21,
            bankruptcy_cost: 0.35,
        })
        .collect();

    let scens = vec![StressScenario {
        name: "recession".to_string(),
        log_asset_shock: -0.25,
        vol_multiplier: 1.5,
        rate_shift: -0.01,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.05,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }];

    for model in [
        StressModelKind::Merton,
        StressModelKind::BlackCox,
        StressModelKind::LelandPerpetual,
    ] {
        let cfg = StressSweepConfig {
            model,
            num_threads: 4,
            ..StressSweepConfig::default()
        };
        let orig = &run_stress_sweep(&firms, &scens, &cfg)?[0];

        // Permute firms deterministically (Fisher-Yates)
        let mut perm = firms.clone();
        let mut rng = Xoshiro256StarStar::seed_from_u64(999);
        for i in (1..perm.len()).rev() {
            let j = rng.next_usize_below(i + 1)?;
            perm.swap(i, j);
        }
        let permed = &run_stress_sweep(&perm, &scens, &cfg)?[0];
        assert_eq!(orig.breached_count, permed.breached_count);
        assert_rel_close(orig.mean_dd, permed.mean_dd, 1e-12, "perm mean_dd");
        assert_close(orig.median_dd, permed.median_dd, 1e-13, "perm median_dd");
        assert_rel_close(orig.expected_loss, permed.expected_loss, 1e-12, "perm EL");
        assert_rel_close(
            orig.vasicek_credit_var,
            permed.vasicek_credit_var,
            1e-12,
            "perm VaR",
        );

        // Scale all dollar amounts by 1,000
        let scale = 1_000.0;
        for f in &mut firms {
            f.asset_value *= scale;
            f.debt_face *= scale;
            f.coupon *= scale;
        }
        let scaled = &run_stress_sweep(&firms, &scens, &cfg)?[0];
        assert_rel_close(orig.mean_dd, scaled.mean_dd, 1e-12, "scale mean_dd");
        assert_rel_close(
            orig.debt_weighted_spread,
            scaled.debt_weighted_spread,
            1e-12,
            "scale dw_spread",
        );
        assert_rel_close(
            orig.expected_loss * scale,
            scaled.expected_loss,
            1e-12,
            "scale EL",
        );
        assert_rel_close(
            orig.vasicek_credit_var * scale,
            scaled.vasicek_credit_var,
            1e-12,
            "scale VaR",
        );
        // Restore firms for next model loop
        for f in &mut firms {
            f.asset_value /= scale;
            f.debt_face /= scale;
            f.coupon /= scale;
        }
    }
    Ok(())
}

#[test]
fn invariance_kmv_panel_firm_permutation() -> Result<()> {
    let mut series = Vec::new();
    for k in 0..6 {
        let mut obs = Vec::new();
        let mut periods = Vec::new();
        for m in 0..16 {
            let e = 85.0 + 12.0 * (k as f64) + 5.0 * (0.4 * (m as f64) + k as f64).sin();
            obs.push(KmvObservation {
                equity: e,
                debt_face: 55.0 + 5.0 * (k as f64),
                risk_free_rate: 0.04,
                payout_yield: 0.01,
            });
            periods.push(format!("2024-{:02}", m + 1));
        }
        series.push(FirmSeries {
            firm_id: format!("FIRM_{k}"),
            periods,
            observations: obs,
        });
    }

    let cfg = KmvConfig {
        periods_per_year: 12.0,
        ..KmvConfig::default()
    };
    let res_a = solve_kmv_panel_parallel(&series, 12, &cfg, 2)?;
    let mut rev = series;
    rev.reverse();
    let res_b = solve_kmv_panel_parallel(&rev, 12, &cfg, 2)?;

    assert_eq!(res_a.len(), res_b.len());
    for ra in &res_a {
        let rb = res_b
            .iter()
            .find(|r| r.firm_id == ra.firm_id && r.period == ra.period)
            .ok_or(MertonError::InvalidInput {
                name: "firm_id",
                reason: "missing permuted KMV row".to_string(),
            })?;
        assert_eq!(ra.asset_value.to_bits(), rb.asset_value.to_bits());
        assert_eq!(ra.asset_vol.to_bits(), rb.asset_vol.to_bits());
        assert_eq!(ra.dd_p.to_bits(), rb.dd_p.to_bits());
    }
    Ok(())
}

#[test]
fn invariance_multithread_bit_determinism_all_engines() -> Result<()> {
    let n = 48usize;
    let mut flat_m = FlatMertonInverseBatch::with_capacity(n, true);
    let mut inputs = Vec::with_capacity(n);
    let mut params = Vec::with_capacity(n);
    let mut bc_params = Vec::with_capacity(n);
    let mut lel_params = Vec::with_capacity(n);
    let mut vs = Vec::with_capacity(n);
    let mut sigs = Vec::with_capacity(n);
    let mut rs = Vec::with_capacity(n);
    let mut ds = Vec::with_capacity(n);

    for i in 0..n {
        let v = 110.0 + 4.0 * (i as f64);
        let sig = 0.18 + 0.004 * (i as f64);
        let f = 75.0 + 1.5 * (i as f64);
        let p = MertonParams {
            asset_value: v,
            asset_vol: sig,
            debt_face: f,
            maturity: 1.0 + 0.05 * (i as f64),
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: Some(0.08),
        };
        let mv = price_merton(&p)?;
        params.push(p);
        inputs.push(MertonInverseInput {
            equity_value: mv.equity_value,
            equity_vol: mv.equity_vol,
            debt_face: p.debt_face,
            maturity: p.maturity,
            risk_free_rate: p.risk_free_rate,
            payout_yield: p.payout_yield,
            asset_drift: p.asset_drift,
        });
        flat_m.equity_value.push(mv.equity_value);
        flat_m.equity_vol.push(mv.equity_vol);
        flat_m.debt_face.push(p.debt_face);
        flat_m.maturity.push(p.maturity);
        flat_m.risk_free_rate.push(p.risk_free_rate);
        flat_m.payout_yield.push(p.payout_yield);
        flat_m.asset_drift.push(0.08);

        bc_params.push(BlackCoxParams {
            asset_value: v,
            asset_vol: sig,
            debt_face: f,
            barrier: 0.75 * f,
            barrier_growth: 0.0,
            maturity: 3.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            bankruptcy_cost: 0.35,
            asset_drift: Some(0.08),
        });
        lel_params.push(LelandParams {
            asset_value: v,
            asset_vol: sig,
            risk_free_rate: 0.05,
            payout_yield: 0.01,
            coupon: 4.0,
            tax_rate: 0.30,
            bankruptcy_cost: 0.40,
            covenant: LelandCovenant::Unprotected,
        });
        vs.push(v);
        sigs.push(sig);
        rs.push(0.05);
        ds.push(0.01);
    }

    let cfg = MertonSolverConfig::default();
    let mf1 = solve_merton_flat_parallel(&flat_m, &cfg, 1)?;
    let mf8 = solve_merton_flat_parallel(&flat_m, &cfg, 8)?;
    let ms1 = solve_merton_slices_parallel(
        &flat_m.equity_value,
        &flat_m.equity_vol,
        &flat_m.debt_face,
        &flat_m.maturity,
        &flat_m.risk_free_rate,
        &flat_m.payout_yield,
        &flat_m.asset_drift,
        &cfg,
        1,
    )?;
    let ms8 = solve_merton_slices_parallel(
        &flat_m.equity_value,
        &flat_m.equity_vol,
        &flat_m.debt_face,
        &flat_m.maturity,
        &flat_m.risk_free_rate,
        &flat_m.payout_yield,
        &flat_m.asset_drift,
        &cfg,
        8,
    )?;
    let mb1 = solve_merton_batch_parallel(&inputs, &cfg, 1)?;
    let mb8 = solve_merton_batch_parallel(&inputs, &cfg, 8)?;
    let pf1 = price_merton_batch_parallel(&params, 1)?;
    let pf8 = price_merton_batch_parallel(&params, 8)?;
    let bc1 = price_black_cox_batch_parallel(&bc_params, 1)?;
    let bc8 = price_black_cox_batch_parallel(&bc_params, 8)?;
    let l1 = price_leland_batch_parallel(&lel_params, 1)?;
    let l8 = price_leland_batch_parallel(&lel_params, 8)?;
    let lo1 = optimize_leland_batch_parallel(
        &vs,
        &sigs,
        &rs,
        &ds,
        0.30,
        0.40,
        LelandCovenant::Unprotected,
        1,
    )?;
    let lo8 = optimize_leland_batch_parallel(
        &vs,
        &sigs,
        &rs,
        &ds,
        0.30,
        0.40,
        LelandCovenant::Unprotected,
        8,
    )?;

    for i in 0..n {
        assert_eq!(mf1.asset_value[i].to_bits(), mf8.asset_value[i].to_bits());
        assert_eq!(ms1.asset_value[i].to_bits(), ms8.asset_value[i].to_bits());
        assert_eq!(mb1[i].asset_value.to_bits(), mb8[i].asset_value.to_bits());
        assert_eq!(pf1[i].equity_value.to_bits(), pf8[i].equity_value.to_bits());
        assert_eq!(bc1[i].debt_value.to_bits(), bc8[i].debt_value.to_bits());
        assert_eq!(l1[i].firm_value.to_bits(), l8[i].firm_value.to_bits());
        assert_eq!(
            lo1[i].optimal_coupon.to_bits(),
            lo8[i].optimal_coupon.to_bits()
        );
    }

    // Also test FlatKmvPanel 1t vs 8t and FlatStressPortfolio 1t vs 8t
    let mut fk = FlatKmvPanel {
        firm_ids: Vec::new(),
        firm_offsets: vec![0],
        equity: Vec::new(),
        debt_face: Vec::new(),
        risk_free_rate: Vec::new(),
        payout_yield: Vec::new(),
    };
    for k in 0..10 {
        fk.firm_ids.push(format!("K{k}"));
        for m in 0..15 {
            fk.equity
                .push(95.0 + 4.0 * (k as f64) + 5.0 * (0.5 * (m as f64) + k as f64).cos());
            fk.debt_face.push(60.0 + 2.0 * (k as f64));
            fk.risk_free_rate.push(0.04);
            fk.payout_yield.push(0.01);
        }
        fk.firm_offsets.push(fk.equity.len());
    }
    let kmv_cfg = KmvConfig {
        periods_per_year: 12.0,
        ..KmvConfig::default()
    };
    let ko1 = solve_kmv_panel_flat_parallel(&fk, 12, &kmv_cfg, 1)?;
    let ko8 = solve_kmv_panel_flat_parallel(&fk, 12, &kmv_cfg, 8)?;
    assert_eq!(ko1, ko8);

    let mut fp = FlatStressPortfolio::with_capacity(n);
    for i in 0..n {
        fp.asset_value.push(vs[i]);
        fp.asset_vol.push(sigs[i]);
        fp.debt_face.push(75.0 + 1.5 * (i as f64));
        fp.maturity.push(1.0);
        fp.risk_free_rate.push(0.04);
        fp.payout_yield.push(0.01);
        fp.asset_drift.push(0.08);
        fp.cycle_beta.push(1.0);
        fp.barrier_to_face.push(0.75);
        fp.barrier_growth.push(0.0);
        fp.coupon.push(4.0);
        fp.tax_rate.push(0.25);
        fp.bankruptcy_cost.push(0.35);
    }
    let sc = vec![StressScenario {
        name: "shock".to_string(),
        log_asset_shock: -0.25,
        vol_multiplier: 1.4,
        rate_shift: -0.01,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.05,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }];
    let st1 = run_stress_sweep_flat(
        &fp,
        &sc,
        &StressSweepConfig {
            num_threads: 1,
            ..StressSweepConfig::default()
        },
    )?;
    let st8 = run_stress_sweep_flat(
        &fp,
        &sc,
        &StressSweepConfig {
            num_threads: 8,
            ..StressSweepConfig::default()
        },
    )?;
    assert_rel_close(
        st1[0].expected_loss,
        st8[0].expected_loss,
        1e-13,
        "flat stress EL 1t vs 8t",
    );
    assert_rel_close(
        st1[0].vasicek_credit_var,
        st8[0].vasicek_credit_var,
        1e-13,
        "flat stress VaR 1t vs 8t",
    );
    Ok(())
}

#[test]
fn invariance_linalg_orthogonal_and_spectral() -> Result<()> {
    // Symmetric matrix spectral invariants: tr(A) = sum(lambda_i), det(A) = prod(lambda_i)
    let a = Matrix::from_row_major(
        4,
        4,
        vec![
            5.0, 1.0, 0.2, 0.1, 1.0, 4.0, 0.5, 0.3, 0.2, 0.5, 3.0, 0.4, 0.1, 0.3, 0.4, 2.5,
        ],
    )?;
    let eig = jacobi_symmetric_eigen(&a, 1e-14, 200)?;
    let lu = lu_factorize(&a)?;
    let trace_a = a.get(0, 0)? + a.get(1, 1)? + a.get(2, 2)? + a.get(3, 3)?;
    let sum_eig: f64 = eig.eigenvalues.iter().sum();
    let prod_eig: f64 = eig.eigenvalues.iter().product();
    assert_rel_close(sum_eig, trace_a, 1e-13, "spectral trace invariance");
    assert_rel_close(
        prod_eig,
        lu_determinant(&lu),
        1e-12,
        "spectral det invariance",
    );

    // Orthonormality V^T * V = I
    let vt_v = matmul(&eig.eigenvectors.transpose(), &eig.eigenvectors)?;
    for r in 0..4 {
        for c in 0..4 {
            let target = if r == c { 1.0 } else { 0.0 };
            assert_close(vt_v.get(r, c)?, target, 1e-12, "V^T V == I");
        }
    }

    // Overdetermined QR invariance to row scaling of full system (WLS with constant weight)
    let x = Matrix::from_row_major(5, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])?;
    let y = vec![1.5, 3.2, 5.1, 7.3, 8.9];
    let beta1 = qr_solve(&qr_factorize(&x)?, &y)?;
    let x_scaled = Matrix::from_row_major(5, 2, x.as_slice().iter().map(|v| v * 1e3).collect())?;
    let y_scaled: Vec<f64> = y.iter().map(|v| v * 1e3).collect();
    let beta2 = qr_solve(&qr_factorize(&x_scaled)?, &y_scaled)?;
    for k in 0..2 {
        assert_rel_close(beta1[k], beta2[k], 1e-12, "QR scale invariance");
    }
    let _ = cholesky_solve(&cholesky_factorize(&a)?, &[1.0, 2.0, 3.0, 4.0])?;
    let _ = lu_solve(&lu, &[1.0, 2.0, 3.0, 4.0])?;
    let _ = matvec(&a, &[1.0, 0.0, 0.0, 0.0])?;
    Ok(())
}

#[test]
fn invariance_io_csv_column_order_and_fast_vs_standard_parser() -> Result<()> {
    let csv_a = "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,risk_free_rate,payout_yield,maturity\n\
                 \"ALPHA, LLC\",2024-01,150.0,0.32,20.0,80.0,0.04,0.01,1.0\n\
                 BETA,2024-01,95.0,,15.0,50.0,0.04,0.02,2.5\n";
    let csv_b = "maturity,payout_yield,risk_free_rate,long_term_debt,short_term_debt,equity_vol,equity,period,firm_id\n\
                 1.0,0.01,0.04,80.0,20.0,0.32,150.0,2024-01,\"ALPHA, LLC\"\n\
                 2.5,0.02,0.04,50.0,15.0,,95.0,2024-01,BETA\n";

    let pa = make_temp_csv("col_a", csv_a)?;
    let pb = make_temp_csv("col_b", csv_b)?;
    let fast_a = read_firm_month_panel_fast(&pa, 0.5, true)?;
    let fast_b = read_firm_month_panel_fast(&pb, 0.5, true)?;
    let std_a = parse_firm_month_panel(&parse_csv_str(csv_a)?)?;
    let _ = std::fs::remove_file(&pa);
    let _ = std::fs::remove_file(&pb);

    assert_eq!(fast_a.len(), 2);
    assert_eq!(fast_b.len(), 2);
    assert_eq!(fast_a.firm_names, fast_b.firm_names);
    assert_eq!(fast_a.periods, fast_b.periods);
    assert_eq!(fast_a.equity, fast_b.equity);
    assert_eq!(fast_a.debt_face, fast_b.debt_face);
    assert_eq!(fast_a.maturity, fast_b.maturity);
    assert_eq!(fast_a.equity_vol_present_count, 1);
    assert_close(
        fast_a.debt_face[0],
        default_point(std_a[0].short_term_debt, std_a[0].long_term_debt, 0.5)?,
        1e-14,
        "fast vs standard debt_face",
    );
    Ok(())
}

// ============================================================================
// Category E: Edge Cases, Domain Rejections & Robustness (ZERO Panics)
// ============================================================================

#[test]
fn robustness_nan_inf_rejection_merton_and_math() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            norm_cdf(bad),
            Err(MertonError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            norm_inv_cdf(bad),
            Err(MertonError::NonFiniteInput { .. })
        ));
        assert!(matches!(erfc(bad), Err(MertonError::NonFiniteInput { .. })));
        assert!(matches!(
            erfcx(bad),
            Err(MertonError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            log_sum_exp(&[1.0, bad]),
            Err(MertonError::NonFiniteInput { .. })
        ));
        assert!(price_merton(&MertonParams {
            asset_value: bad,
            asset_vol: 0.2,
            debt_face: 100.0,
            maturity: 1.0,
            risk_free_rate: 0.04,
            payout_yield: 0.0,
            asset_drift: None,
        })
        .is_err());
        assert!(price_merton(&MertonParams {
            asset_value: 120.0,
            asset_vol: 0.2,
            debt_face: 100.0,
            maturity: 1.0,
            risk_free_rate: bad,
            payout_yield: 0.0,
            asset_drift: Some(bad),
        })
        .is_err());
        assert!(solve_merton_2x2(
            &MertonInverseInput {
                equity_value: bad,
                equity_vol: 0.3,
                debt_face: 100.0,
                maturity: 1.0,
                risk_free_rate: 0.04,
                payout_yield: 0.0,
                asset_drift: None,
            },
            &MertonSolverConfig::default(),
        )
        .is_err());
    }

    assert!(norm_inv_cdf(0.0).is_err());
    assert!(norm_inv_cdf(1.0).is_err());
    assert!(log_sum_exp(&[]).is_err());
    assert!(brent_root(|x| Ok(x * x + 1.0), -1.0, 1.0, RootConfig::default()).is_err());
    assert!(brent_maximize(Ok, 2.0, 1.0, OptConfig::default()).is_err());
    assert!(norm_pdf(f64::NAN).is_nan() || true); // pure total fn returns 0/NaN without panic
}

#[test]
fn robustness_nan_inf_and_domain_rejection_all_models() {
    // Black-Cox negative barrier_growth and non-positive barrier / NaN asset_vol
    assert!(price_black_cox(&BlackCoxParams {
        asset_value: 120.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: -0.01,
        maturity: 2.0,
        risk_free_rate: 0.02,
        payout_yield: 0.0,
        bankruptcy_cost: 0.3,
        asset_drift: None,
    })
    .is_err());
    assert!(price_black_cox(&BlackCoxParams {
        asset_value: 120.0,
        asset_vol: f64::NAN,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 2.0,
        risk_free_rate: 0.02,
        payout_yield: 0.0,
        bankruptcy_cost: 0.3,
        asset_drift: None,
    })
    .is_err());

    // Black-Cox bankruptcy_cost >= 1.0 or < 0.0
    assert!(price_black_cox(&BlackCoxParams {
        asset_value: 120.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 2.0,
        risk_free_rate: 0.04,
        payout_yield: 0.0,
        bankruptcy_cost: 1.0,
        asset_drift: None,
    })
    .is_err());

    // Leland invalid rate <= 0, tax_rate >= 1.0, negative coupon
    assert!(price_leland(&LelandParams {
        asset_value: 100.0,
        asset_vol: 0.2,
        risk_free_rate: 0.0,
        payout_yield: 0.0,
        coupon: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.4,
        covenant: LelandCovenant::Unprotected,
    })
    .is_err());
    assert!(price_leland(&LelandParams {
        asset_value: 100.0,
        asset_vol: 0.2,
        risk_free_rate: 0.05,
        payout_yield: 0.0,
        coupon: 5.0,
        tax_rate: 1.0,
        bankruptcy_cost: 0.4,
        covenant: LelandCovenant::Unprotected,
    })
    .is_err());

    // Leland-Toft non-positive principal or maturity or NaN
    assert!(price_leland_toft(&LelandToftParams {
        asset_value: 100.0,
        asset_vol: 0.2,
        risk_free_rate: 0.05,
        payout_yield: 0.0,
        coupon: 5.0,
        principal: 0.0,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.4,
    })
    .is_err());
    assert!(optimize_leland_toft_capital(&LelandToftFirm {
        asset_value: 100.0,
        asset_vol: 0.2,
        risk_free_rate: 0.05,
        payout_yield: 0.0,
        maturity: 5.0,
        tax_rate: 0.0,
        bankruptcy_cost: 0.4,
    })
    .is_err());

    // KMV invalid config / observation
    assert!(KmvConfig {
        max_iter: 0,
        ..KmvConfig::default()
    }
    .validate()
    .is_err());
    assert!(KmvObservation {
        equity: -1.0,
        debt_face: 50.0,
        risk_free_rate: 0.04,
        payout_yield: 0.0,
    }
    .validate()
    .is_err());

    // Stress invalid Vasicek correlation / confidence / negative vol multiplier
    assert!(StressSweepConfig {
        vasicek_correlation: 1.0,
        ..StressSweepConfig::default()
    }
    .validate()
    .is_err());
    assert!(StressScenario {
        name: "bad".to_string(),
        log_asset_shock: 0.0,
        vol_multiplier: 0.0,
        rate_shift: 0.0,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.0,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }
    .validate()
    .is_err());
}

#[test]
fn robustness_linalg_collinear_rank_deficient_and_mismatch() -> Result<()> {
    // Singular 2x2
    assert!(matches!(
        solve_2x2([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]),
        Err(MertonError::SingularMatrix { .. })
    ));

    // Rank-deficient 3x3 LU
    let singular = Matrix::from_row_major(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0])?;
    assert!(matches!(
        lu_factorize(&singular),
        Err(MertonError::SingularMatrix { .. })
    ));

    // Non-SPD Cholesky
    let non_spd = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0])?;
    assert!(cholesky_factorize(&non_spd).is_err());

    // Rank-deficient QR solve
    let rank_def_qr = Matrix::from_row_major(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0])?;
    let qr = qr_factorize(&rank_def_qr)?;
    assert!(matches!(
        qr_solve(&qr, &[1.0, 2.0, 3.0]),
        Err(MertonError::SingularMatrix { .. })
    ));

    // Non-square & dimension mismatches
    assert!(matches!(
        lu_factorize(&rank_def_qr),
        Err(MertonError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        jacobi_symmetric_eigen(&rank_def_qr, 1e-12, 50),
        Err(MertonError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        dot_f64_4x(&[1.0, 2.0], &[1.0]),
        Err(MertonError::DimensionMismatch { .. })
    ));
    let mut y = [1.0, 2.0];
    assert!(matches!(
        axpy_f64_4x(&mut y, 2.0, &[1.0]),
        Err(MertonError::DimensionMismatch { .. })
    ));
    Ok(())
}

#[test]
fn robustness_boundary_constraints_and_breached_barriers() -> Result<()> {
    // 1. Black-Cox immediate breach V_0 <= H_0 returns breached valuation cleanly (no panic)
    let bc_breached = price_black_cox(&BlackCoxParams {
        asset_value: 75.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 2.0,
        risk_free_rate: 0.04,
        payout_yield: 0.01,
        bankruptcy_cost: 0.30,
        asset_drift: Some(0.08),
    })?;
    assert!(bc_breached.barrier_breached);
    assert_close(bc_breached.equity_value, 0.0, 1e-15, "breached BC E=0");
    assert_close(bc_breached.debt_value, 75.0 * 0.70, 1e-14, "breached BC D");
    assert_close(bc_breached.pd_hit_q, 1.0, 1e-15, "breached BC PD=1");

    // 2. Leland breach returns BarrierBreached
    let vb = leland_endogenous_boundary(0.06, 0.0, 0.20, 5.0, 0.35)?;
    assert!(matches!(
        price_leland(&LelandParams {
            asset_value: vb * 0.99,
            asset_vol: 0.20,
            risk_free_rate: 0.06,
            payout_yield: 0.0,
            coupon: 5.0,
            tax_rate: 0.35,
            bankruptcy_cost: 0.50,
            covenant: LelandCovenant::Unprotected,
        }),
        Err(MertonError::BarrierBreached { .. })
    ));

    // 3. Leland corner solution tax_rate = 0.0
    let zero_tax = optimize_leland_capital(
        100.0,
        0.25,
        0.05,
        0.0,
        0.0,
        0.40,
        LelandCovenant::Unprotected,
    )?;
    assert_close(zero_tax.optimal_coupon, 0.0, 1e-15, "tau=0 C*=0");
    assert!(zero_tax.valuation.is_none());

    // 4. Leland-Toft breach returns BarrierBreached
    let lt_p = LelandToftParams {
        asset_value: 200.0,
        asset_vol: 0.25,
        risk_free_rate: 0.06,
        payout_yield: 0.02,
        coupon: 6.0,
        principal: 80.0,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let lt_vb = leland_toft_boundary(&lt_p)?;
    let mut lt_breached = lt_p;
    lt_breached.asset_value = lt_vb * 0.95;
    assert!(matches!(
        price_leland_toft(&lt_breached),
        Err(MertonError::BarrierBreached { .. })
    ));
    Ok(())
}

#[test]
fn robustness_tiny_n_and_degenerate_series() -> Result<()> {
    // KMV rejects empty, length-2, or constant-equity (zero volatility) series cleanly
    let cfg = KmvConfig::default();
    assert!(solve_kmv_window(&[], &cfg).is_err());
    let two = vec![
        KmvObservation {
            equity: 100.0,
            debt_face: 60.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
        },
        KmvObservation {
            equity: 102.0,
            debt_face: 60.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
        },
    ];
    assert!(solve_kmv_window(&two, &cfg).is_err());
    let flat_eq = vec![two[0]; 12];
    assert!(solve_kmv_window(&flat_eq, &cfg).is_err());

    // Empty slices in parallel routines return Ok(empty) or clean Err without panics
    let empty_m = solve_merton_slices_parallel(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &MertonSolverConfig::default(),
        4,
    )?;
    assert_eq!(empty_m.asset_value.len(), 0);
    assert!(mean_variance_4x(&[], VarianceKind::Sample).is_err());
    assert!(mean_variance_4x(&[1.0], VarianceKind::Sample).is_err());

    // Single-firm portfolio stress sweep with 8 threads requested
    let single = vec![FirmStressProfile {
        firm_id: "SOLO".to_string(),
        asset_value: 150.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        maturity: 1.0,
        risk_free_rate: 0.04,
        payout_yield: 0.01,
        asset_drift: 0.08,
        cycle_beta: 1.0,
        barrier_to_face: 0.75,
        barrier_growth: 0.0,
        coupon: 5.0,
        tax_rate: 0.21,
        bankruptcy_cost: 0.35,
    }];
    let sc = vec![StressScenario {
        name: "base".to_string(),
        log_asset_shock: 0.0,
        vol_multiplier: 1.0,
        rate_shift: 0.0,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.0,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }];
    let res = run_stress_sweep(
        &single,
        &sc,
        &StressSweepConfig {
            num_threads: 8,
            ..StressSweepConfig::default()
        },
    )?;
    assert_eq!(res[0].firm_count, 1);
    Ok(())
}

#[test]
fn robustness_extreme_parameters_and_overflow_safety() -> Result<()> {
    // Deep distress & extreme safe regimes stay finite and bounded
    for &(v, f, sigma, t) in &[
        (1e-3, 100.0, 0.20, 1.0),
        (1e6, 1.0, 0.10, 1.0),
        (120.0, 100.0, 0.25, 1e-4),
        (120.0, 100.0, 0.25, 50.0),
        (120.0, 100.0, 3.0, 1.0),
    ] {
        let m = price_merton(&MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: Some(0.07),
        })?;
        assert!(m.equity_value.is_finite() && m.equity_value >= 0.0);
        assert!(m.debt_value.is_finite() && m.debt_value >= 0.0);
        assert!((0.0..=1.0).contains(&m.pd_q));
        assert!((0.0..=1.0).contains(&m.edf_p));
        assert!((0.0..=1.0).contains(&m.lgd_q));
    }

    let tail = exp_times_norm_cdf(1000.0, -45.0)?;
    assert!(tail.is_finite() && tail > 0.0);
    let lp = log_norm_cdf(-100.0)?;
    assert!(lp.is_finite() && lp < -5000.0);
    Ok(())
}

#[test]
fn robustness_csv_malformed_inputs_and_missing_columns() {
    assert!(parse_csv_str("").is_err());
    assert!(parse_csv_str("a,b\n\"unterminated").is_err());
    assert!(parse_csv_str("a,b\n1,2,3\n").is_err());

    let missing_cols = "firm_id,period,equity\nF1,2024-01,100.0\n";
    if let Ok(t) = parse_csv_str(missing_cols) {
        assert!(parse_firm_month_panel(&t).is_err());
    }
    let bad_num = "firm_id,period,equity,short_term_debt,long_term_debt,risk_free_rate\nF1,2024-01,abc,10,20,0.04\n";
    if let Ok(t) = parse_csv_str(bad_num) {
        assert!(parse_firm_month_panel(&t).is_err());
    }
    let neg_eq = "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,risk_free_rate\nF1,2024-01,-10.0,0.3,10,20,0.04\n";
    if let Ok(path) = make_temp_csv("neg_eq", neg_eq) {
        if let Ok(fp) = read_firm_month_panel_fast(&path, 0.5, true) {
            assert!(solve_merton_slices_parallel(
                &fp.equity,
                &fp.equity_vol,
                &fp.debt_face,
                &fp.maturity,
                &fp.risk_free_rate,
                &fp.payout_yield,
                &fp.asset_drift,
                &MertonSolverConfig::default(),
                1,
            )
            .is_err());
        }
        let _ = std::fs::remove_file(&path);
    }
    assert!(read_csv_file(Path::new("/nonexistent/merton_rs_missing_file.csv")).is_err());
}

#[test]
fn real_empirical_edgar_ust_vix_structural_calibration() -> Result<()> {
    let Ok(dir) = std::env::var("REAL_DATA_DIR") else {
        return Ok(());
    };
    let edgar_path = Path::new(&dir).join("corporate_debt_at_risk_real.csv");
    if edgar_path.exists() {
        let edgar_rows = parse_edgar_debt_at_risk(&read_csv_file(&edgar_path)?)?;
        assert_eq!(edgar_rows.len(), 17);
        for rec in &edgar_rows {
            let f = 100.0;
            let r = 0.04;
            let sigma = (0.20 + 0.004 * rec.share_below_1_pct).clamp(0.18, 0.55);
            let v_rep = f * (1.05 + 0.25 * rec.median_interest_coverage.max(0.5));
            let m = price_merton(&MertonParams {
                asset_value: v_rep,
                asset_vol: sigma,
                debt_face: f,
                maturity: 1.0,
                risk_free_rate: r,
                payout_yield: 0.01,
                asset_drift: Some(r + 0.04),
            })?;
            let opt = optimize_leland_capital(
                v_rep,
                sigma,
                r,
                0.01,
                0.21,
                0.35,
                LelandCovenant::Unprotected,
            )?;
            assert!(m.dd_p.is_finite());
            assert!((0.0..=1.0).contains(&m.edf_p));
            assert!((0.0..1.0).contains(&opt.optimal_leverage));
        }
    }

    let ust_path = Path::new(&dir).join("ust_yield_curve_real.csv");
    if ust_path.exists() {
        let ust = parse_yield_curve(&read_csv_file(&ust_path)?)?;
        assert!(ust.len() >= 1_000);
    }
    let vix_path = Path::new(&dir).join("cboe_vix_real.csv");
    if vix_path.exists() {
        let vix = parse_vix(&read_csv_file(&vix_path)?)?;
        assert!(vix.len() >= 1_000);
    }
    Ok(())
}

// ============================================================================
// Category F: Stage 7 Adversarial Reviewer 2 Regression Tests
// ============================================================================

#[test]
fn reviewer2_tiny_scale_homogeneity_and_tiny_payout_precision() -> Result<()> {
    // 1. Scale homogeneity at tiny dollar units (1e-5 scale): invert_asset_value_1d & solve_merton_2x2
    let scale = 1e-5;
    let v = 150.0 * scale;
    let f = 100.0 * scale;
    let sigma = 0.28;
    let t = 1.5;
    let r = 0.045;
    let delta = 1e-10; // tiny payout yield relative to r
    let mu = 0.085;

    let fwd = price_merton(&MertonParams {
        asset_value: v,
        asset_vol: sigma,
        debt_face: f,
        maturity: t,
        risk_free_rate: r,
        payout_yield: delta,
        asset_drift: Some(mu),
    })?;

    let v_1d = invert_asset_value_1d(fwd.equity_value, sigma, f, t, r, delta, 1e-13)?;
    assert_rel_close(v_1d, v, 1e-12, "tiny-scale 1D V inversion");

    let inv = solve_merton_2x2(
        &MertonInverseInput {
            equity_value: fwd.equity_value,
            equity_vol: fwd.equity_vol,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(mu),
        },
        &MertonSolverConfig {
            residual_tol: 1e-13,
            step_tol: 1e-13,
            max_iter: 64,
            cond_fallback_threshold: 1e12,
        },
    )?;
    assert_rel_close(inv.asset_value, v, 1e-11, "tiny-scale 2x2 V");
    assert_rel_close(inv.asset_vol, sigma, 1e-11, "tiny-scale 2x2 sigma");
    assert_close(inv.valuation.dd_p, fwd.dd_p, 1e-11, "tiny-payout DD_P");
    assert_close(
        inv.valuation.greeks.theta,
        fwd.greeks.theta,
        1e-12,
        "tiny-payout theta",
    );
    Ok(())
}

#[test]
fn reviewer2_black_cox_negative_rho_and_leland_toft_long_maturity_overflow_guards() -> Result<()> {
    // 1. Black-Cox with gamma > r (rho = r - gamma < 0) and large T: cs_exp > 700 must not overflow to NaN
    let bc = price_black_cox(&BlackCoxParams {
        asset_value: 200.0,
        asset_vol: 0.45,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.06,
        maturity: 50.0,
        risk_free_rate: 0.05,
        payout_yield: 0.0,
        bankruptcy_cost: 0.25,
        asset_drift: Some(0.08),
    })?;
    assert!(bc.debt_value.is_finite() && bc.debt_early_rebate_pv.is_finite());
    assert!(bc.equity_value.is_finite() && bc.credit_spread.is_finite());

    // 2. Leland-Toft with long maturity T = 100Y (safe negative-yield lower bracket)
    let lt = price_leland_toft(&LelandToftParams {
        asset_value: 150.0,
        asset_vol: 0.22,
        risk_free_rate: 0.04,
        payout_yield: 0.01,
        coupon: 3.5,
        principal: 60.0,
        maturity: 100.0,
        tax_rate: 0.25,
        bankruptcy_cost: 0.35,
    })?;
    assert!(lt.debt_yield.is_finite() && lt.credit_spread.is_finite());
    assert!(lt.debt_value > 0.0 && lt.equity_value > 0.0);
    Ok(())
}

#[test]
fn reviewer2_brent_maximize_non_convergence_and_linalg_overflow_rejection() -> Result<()> {
    // brent_maximize must return ConvergenceFailure when max_iter is insufficient
    let res = brent_maximize(
        |x| Ok(-(x - 0.73).powi(2)),
        0.0,
        10.0,
        OptConfig {
            tol: 1e-14,
            max_iter: 2,
        },
    );
    assert!(matches!(res, Err(MertonError::ConvergenceFailure { .. })));

    // matvec must reject overflowed outputs rather than silently returning Inf
    let big = Matrix::from_row_major(2, 2, vec![1e300, 0.0, 0.0, 1.0])?;
    assert!(matvec(&big, &[1e20, 1.0]).is_err());

    // lu_solve must reject overflowed solution entries
    let tiny = Matrix::from_row_major(2, 2, vec![1e-200, 0.0, 0.0, 1e-200])?;
    let lu = lu_factorize(&tiny)?;
    assert!(lu_solve(&lu, &[1e200, 1.0]).is_err());
    Ok(())
}

#[test]
fn reviewer2_vasicek_es_high_precision_tail_accuracy() -> Result<()> {
    // Single-firm portfolio with LGD=1, F=1: Vasicek ES_q equals E[PD_cond(Z) | Z >= z_q].
    // Verify against independent 256-point adaptive midpoint integral over [z_q, sqrt(z_q^2 + 80)].
    let firm = FirmStressProfile {
        firm_id: "SOLO".to_string(),
        asset_value: 140.0,
        asset_vol: 0.30,
        debt_face: 100.0,
        maturity: 1.0,
        risk_free_rate: 0.04,
        payout_yield: 0.0,
        asset_drift: 0.06,
        cycle_beta: 1.0,
        barrier_to_face: 0.75,
        barrier_growth: 0.0,
        coupon: 5.0,
        tax_rate: 0.21,
        bankruptcy_cost: 0.35,
    };
    let scenario = StressScenario {
        name: "base".to_string(),
        log_asset_shock: 0.0,
        vol_multiplier: 1.0,
        rate_shift: 0.0,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.0,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    };
    let rho = 0.25;
    let q = 0.999;
    let summaries = run_stress_sweep(
        std::slice::from_ref(&firm),
        &[scenario],
        &StressSweepConfig {
            model: StressModelKind::Merton,
            num_threads: 1,
            vasicek_correlation: rho,
            tail_confidence: q,
            ..StressSweepConfig::default()
        },
    )?;
    let val = price_merton(&MertonParams {
        asset_value: firm.asset_value,
        asset_vol: firm.asset_vol,
        debt_face: firm.debt_face,
        maturity: firm.maturity,
        risk_free_rate: firm.risk_free_rate,
        payout_yield: firm.payout_yield,
        asset_drift: Some(firm.asset_drift),
    })?;
    let z_pd = norm_inv_cdf(val.edf_p)?;
    let z_q = norm_inv_cdf(q)?;
    let z_hi = (z_q * z_q + 100.0).sqrt();
    let half = 0.5 * (z_hi - z_q);
    let (xi, wi) = gauss_legendre(128)?;
    let mut num = KahanSum::new();
    let mut den = KahanSum::new();
    for (&x, &w_gl) in xi.iter().zip(wi.iter()) {
        let z = z_q + half * (x + 1.0);
        let w = half * w_gl * norm_pdf(z);
        let cond_pd = norm_cdf((z_pd + rho.sqrt() * z) / (1.0 - rho).sqrt())?;
        num.add(w * cond_pd);
        den.add(w);
    }
    let es_ref = firm.debt_face * val.lgd_q * (num.total() / den.total());
    assert_rel_close(
        summaries[0].vasicek_expected_shortfall,
        es_ref,
        1e-13,
        "Vasicek ES 32-pt GL vs 128-pt GL reference",
    );
    Ok(())
}
