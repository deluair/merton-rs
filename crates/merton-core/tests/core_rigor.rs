//! Comprehensive mathematical rigor, identity, finite-difference, convergence,
//! extreme-tail, parallel determinism, and real-data I/O test suite for `merton-core`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use merton_core::black_cox::{
    black_cox_term_structure, combined_default_prob, first_passage_prob, price_black_cox,
    BlackCoxParams,
};
use merton_core::error::{MertonError, Result};
use merton_core::io::{
    parse_csv_str, parse_edgar_debt_at_risk, parse_firm_month_panel, parse_vix, parse_yield_curve,
    read_csv_file, write_csv_file, CsvTable, CsvWriteOptions, JsonWriter,
};
use merton_core::kmv::{
    compute_naive_dd, default_point, solve_kmv_panel_parallel, solve_kmv_window, DriftEstimator,
    FirmSeries, KmvConfig, KmvObservation, NaiveDdInput,
};
use merton_core::leland::{
    leland_endogenous_boundary, leland_horizon_default_prob, leland_toft_boundary,
    optimize_leland_capital, optimize_leland_toft_capital, price_leland, price_leland_toft,
    solve_leland_toft_par_coupon, LelandCovenant, LelandParams, LelandToftFirm, LelandToftParams,
};
use merton_core::linalg::{
    cholesky_factorize, cholesky_solve, jacobi_symmetric_eigen, lu_determinant, lu_factorize,
    lu_solve, matmul, matvec, qr_factorize, qr_solve, solve_2x2, Matrix,
};
use merton_core::math::{
    brent_maximize, brent_root, c4_bias_correction, chi2_cdf, erf, erfc, erfcx, exp_times_norm_cdf,
    f_cdf, gauss_legendre, lgamma, log_norm_cdf, log_sum_exp, norm_cdf, norm_inv_cdf, norm_sf,
    student_t_cdf, KahanSum, OptConfig, RootConfig, VarianceKind, WelfordStats,
};
use merton_core::merton::{
    invert_asset_value_1d, merton_jacobian, price_merton, solve_merton_2x2, MertonInverseInput,
    MertonParams, MertonSolverConfig,
};
use merton_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
use merton_core::stress::{
    run_stress_sweep, vasicek_conditional_pd, FirmStressProfile, StressModelKind, StressScenario,
    StressSweepConfig,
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

#[test]
fn test_special_functions_precision_and_tails() -> Result<()> {
    // Verified reference values of erfc(x) (from IEEE-754 libm / Cody 1969)
    let erfc_refs = [
        (0.0, 1.0),
        (0.25, 0.723_673_609_831_763_1),
        (0.5, 0.479_500_122_186_953_5),
        (1.0, 0.157_299_207_050_285_13),
        (2.0, 4.677_734_981_047_266e-3),
        (3.0, 2.209_049_699_858_544e-5),
        (5.0, 1.537_459_794_428_035e-12),
        (10.0, 2.088_487_583_762_545e-45),
        (-1.0, 1.842_700_792_949_714_8),
    ];
    for &(x, expected) in &erfc_refs {
        assert_rel_close(erfc(x)?, expected, 1e-14, &format!("erfc({x})"));
        assert_close(erf(x)? + erfc(x)?, 1.0, 1e-15, &format!("erf+erfc({x})"));
    }

    // Scaled erfcx(x) at huge x (overflow-free)
    let ex100 = erfcx(100.0)?;
    // Asymptotic: 1/(sqrt(pi)*x) * (1 - 1/(2x^2) + 3/(4x^4))
    let asymp = (1.0 / (std::f64::consts::PI.sqrt() * 100.0))
        * (1.0 - 0.5 / 1e4 + 0.75 / 1e8 - 1.875 / 1e12);
    assert_rel_close(ex100, asymp, 1e-14, "erfcx(100)");

    // norm_cdf / norm_inv_cdf round-trip across [1e-300, 1 - 1e-15]
    let probs = [
        1e-300,
        1e-100,
        1e-20,
        1e-10,
        1e-4,
        0.01,
        0.1,
        0.5,
        0.9,
        0.99,
        1.0 - 1e-6,
        1.0 - 1e-12,
        1.0 - 1e-15,
    ];
    for &p in &probs {
        let z = norm_inv_cdf(p)?;
        if (1e-15..=1.0 - 1e-15).contains(&p) {
            let p_rt = norm_cdf(z)?;
            assert_rel_close(p_rt, p, 1e-13, &format!("Phi(Phi^-1({p}))"));
        } else {
            let log_p_rt = log_norm_cdf(z)?;
            assert_rel_close(log_p_rt, p.ln(), 1e-13, &format!("log_Phi(Phi^-1({p}))"));
        }
    }

    // Overflow-free exp(A) * Phi(z) when A = 1000 > 709 and z = -45
    let prod = exp_times_norm_cdf(1000.0, -45.0)?;
    assert!(prod.is_finite() && prod > 0.0);
    let expected_log = 1000.0 + log_norm_cdf(-45.0)?;
    assert_rel_close(
        prod,
        expected_log.exp(),
        1e-13,
        "exp_times_norm_cdf(1000,-45)",
    );

    // lgamma and c4_bias_correction
    assert_close(lgamma(1.0)?, 0.0, 1e-14, "lgamma(1)");
    assert_close(lgamma(5.0)?, 24.0_f64.ln(), 1e-14, "lgamma(5)");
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

    // chi2_cdf, student_t_cdf, f_cdf sanity
    assert_close(
        chi2_cdf(2.0, 2.0)?,
        1.0 - (-1.0_f64).exp(),
        1e-14,
        "chi2(2, df=2)",
    );
    assert_close(student_t_cdf(0.0, 10.0)?, 0.5, 1e-14, "t(0, df=10)");
    // t(df=1) is Cauchy: CDF(1) = 0.75
    assert_close(student_t_cdf(1.0, 1.0)?, 0.75, 1e-13, "t(1, df=1)");
    assert_close(f_cdf(1.0, 5.0, 5.0)?, 0.5, 1e-14, "F(1, 5, 5)");

    // Gauss-Legendre 32-point exactness on polynomials up to degree 62
    let (nodes, weights) = gauss_legendre(32)?;
    let mut sum_x10 = KahanSum::new();
    for (&x, &w) in nodes.iter().zip(weights.iter()) {
        sum_x10.add(w * x.powi(10));
    }
    assert_close(sum_x10.total(), 2.0 / 11.0, 1e-14, "GL32 x^10");

    // KahanSum, WelfordStats, log_sum_exp
    let mut w = WelfordStats::new();
    for &x in &[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0] {
        w.push(x);
    }
    assert_close(
        w.variance(VarianceKind::Sample)?,
        1.0,
        1e-12,
        "Welford shifted var",
    );
    assert_close(
        log_sum_exp(&[1000.0, 1000.0])?,
        1000.0 + 2.0_f64.ln(),
        1e-13,
        "lse",
    );

    // Brent root and maximize
    let r = brent_root(|x| Ok(x * x - 2.0), 1.0, 2.0, RootConfig::default())?;
    assert_close(r.root, std::f64::consts::SQRT_2, 1e-13, "brent sqrt(2)");
    let opt = brent_maximize(
        |x| Ok(-(x - 0.73).powi(2) + 5.0),
        0.0,
        2.0,
        OptConfig::default(),
    )?;
    assert_close(opt.argmax, 0.73, 1e-11, "brent_maximize");
    assert_close(opt.value, 5.0, 1e-13, "brent_maximize val");

    assert_close(norm_sf(0.0)?, 0.5, 1e-15, "norm_sf(0)");
    Ok(())
}

#[test]
fn test_linalg_solvers_and_decompositions() -> Result<()> {
    // 2x2 complete pivoting
    let sol = solve_2x2([[1e-12, 1.0], [1.0, 1.0]], [1.0, 2.0])?;
    assert_close(sol.x[0], 1.0, 1e-11, "2x2 x0");
    assert_close(sol.x[1], 1.0, 1e-11, "2x2 x1");

    // 3x3 LU
    let a = Matrix::from_row_major(3, 3, vec![2.0, 1.0, 1.0, 4.0, -6.0, 0.0, -2.0, 7.0, 2.0])?;
    let b = vec![5.0, -2.0, 9.0];
    let lu = lu_factorize(&a)?;
    let x = lu_solve(&lu, &b)?;
    assert_close(x[0], 1.0, 1e-13, "LU x0");
    assert_close(x[1], 1.0, 1e-13, "LU x1");
    assert_close(x[2], 2.0, 1e-13, "LU x2");
    assert_close(lu_determinant(&lu), -16.0, 1e-12, "LU det");
    let ax = matvec(&a, &x)?;
    for i in 0..3 {
        assert_close(ax[i], b[i], 1e-13, "LU residual");
    }

    // Cholesky SPD
    let spd = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0])?;
    let chol = cholesky_factorize(&spd)?;
    let llt = matmul(&chol.lower, &chol.lower.transpose())?;
    for r in 0..3 {
        for c in 0..3 {
            assert_close(llt.get(r, c)?, spd.get(r, c)?, 1e-13, "L*L^T == A");
        }
    }
    let xc = cholesky_solve(&chol, &[1.0, 2.0, 3.0])?;
    let axc = matvec(&spd, &xc)?;
    assert_close(axc[0], 1.0, 1e-13, "chol solve 0");
    assert_close(axc[1], 2.0, 1e-13, "chol solve 1");
    assert_close(axc[2], 3.0, 1e-13, "chol solve 2");

    // Householder QR overdetermined least squares (exact fit for y = 2 + 3x)
    let x_mat = Matrix::from_row_major(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])?;
    let qr = qr_factorize(&x_mat)?;
    let beta = qr_solve(&qr, &[2.0, 5.0, 8.0, 11.0])?;
    assert_close(beta[0], 2.0, 1e-13, "QR beta0");
    assert_close(beta[1], 3.0, 1e-13, "QR beta1");

    // Symmetric Jacobi eigensolver: verify A * V = V * diag(lambda)
    let eig = jacobi_symmetric_eigen(&spd, 1e-13, 100)?;
    let av = matmul(&spd, &eig.eigenvectors)?;
    for col in 0..3 {
        let lam = eig.eigenvalues[col];
        for row in 0..3 {
            assert_close(
                av.get(row, col)?,
                lam * eig.eigenvectors.get(row, col)?,
                1e-12,
                "A*v = lam*v",
            );
        }
    }
    Ok(())
}

#[test]
fn test_rng_samplers_reproducibility_and_moments() -> Result<()> {
    let mut r1 = Xoshiro256StarStar::seed_from_u64(42);
    let mut r2 = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    let n = 40_000usize;
    for _ in 0..n {
        g_stats.push(r1.next_gamma(3.0, 2.0)?);
        b_stats.push(r1.next_beta(2.0, 5.0)?);
    }
    // Gamma(3, 2): mean = 6, var = 12
    assert_close(g_stats.mean()?, 6.0, 0.1, "Gamma mean");
    assert_close(
        g_stats.variance(VarianceKind::Sample)?,
        12.0,
        0.4,
        "Gamma var",
    );
    // Beta(2, 5): mean = 2/7
    assert_close(b_stats.mean()?, 2.0 / 7.0, 0.01, "Beta mean");

    let mut rpp = Xoshiro256PlusPlus::for_stream(7, 3);
    let dir = rpp.next_dirichlet(&[1.0, 2.0, 3.0])?;
    assert_close(dir.iter().sum::<f64>(), 1.0, 1e-14, "Dirichlet simplex sum");
    let t_val = rpp.next_student_t(5.0)?;
    assert!(t_val.is_finite());
    Ok(())
}

#[test]
fn test_merton_forward_greeks_jacobian_and_2x2_roundtrip() -> Result<()> {
    let regimes = [
        // (V, sigma_A, F, T, r, delta, mu)
        (150.0, 0.25, 100.0, 1.0, 0.04, 0.0, 0.08),
        (100.0, 0.35, 95.0, 2.5, 0.05, 0.02, 0.09),
        (60.0, 0.40, 100.0, 1.0, 0.03, 0.01, 0.05), // distressed
        (500.0, 0.18, 80.0, 5.0, 0.045, 0.015, 0.07), // investment-grade low leverage
        (25.0, 0.50, 100.0, 0.5, 0.02, 0.0, 0.04),  // deep distress (triggers tail precision)
        (1e11, 0.22, 6e10, 3.0, 0.04, 0.01, 0.08),  // mega-cap scale
    ];

    for (idx, &(v, sigma, f, t, r, delta, mu)) in regimes.iter().enumerate() {
        let params = MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(mu),
        };
        let val = price_merton(&params)?;

        // Conservation identity: E + D = V * exp(-delta * T)
        assert_rel_close(
            val.equity_value + val.debt_value,
            v * (-delta * t).exp(),
            1e-13,
            &format!("Merton conservation regime {idx}"),
        );

        // Verify analytical Greeks against central finite differences
        let eps_v = v * 1e-5;
        let eps_s = sigma * 1e-4;
        let eps_r = 1e-5;
        let eps_t = t * 1e-5;
        let mut p_up = params;
        let mut p_dn = params;
        p_up.asset_value = v + eps_v;
        p_dn.asset_value = v - eps_v;
        let m_up = price_merton(&p_up)?;
        let m_dn = price_merton(&p_dn)?;
        let fd_delta = (m_up.equity_value - m_dn.equity_value) / (2.0 * eps_v);
        assert_close(
            val.greeks.delta,
            fd_delta,
            1e-7,
            &format!("delta regime {idx}"),
        );
        let fd_gamma = (m_up.greeks.delta - m_dn.greeks.delta) / (2.0 * eps_v);
        assert_close(
            val.greeks.gamma,
            fd_gamma,
            1e-6 * val.greeks.gamma.abs().max(1e-8),
            &format!("gamma regime {idx}"),
        );

        let mut p_su = params;
        let mut p_sd = params;
        p_su.asset_vol = sigma + eps_s;
        p_sd.asset_vol = sigma - eps_s;
        let fd_vega =
            (price_merton(&p_su)?.equity_value - price_merton(&p_sd)?.equity_value) / (2.0 * eps_s);
        assert_rel_close(
            val.greeks.vega,
            fd_vega,
            1e-5,
            &format!("vega regime {idx}"),
        );

        let mut p_ru = params;
        let mut p_rd = params;
        p_ru.risk_free_rate = r + eps_r;
        p_rd.risk_free_rate = r - eps_r;
        let fd_rho =
            (price_merton(&p_ru)?.equity_value - price_merton(&p_rd)?.equity_value) / (2.0 * eps_r);
        assert_close(
            val.greeks.rho,
            fd_rho,
            1e-5 * val.greeks.rho.abs().max(1.0),
            &format!("rho regime {idx}"),
        );

        let mut p_tu = params;
        let mut p_td = params;
        p_tu.maturity = t + eps_t;
        p_td.maturity = t - eps_t;
        let fd_theta = -(price_merton(&p_tu)?.equity_value - price_merton(&p_td)?.equity_value)
            / (2.0 * eps_t);
        assert_close(
            val.greeks.theta,
            fd_theta,
            1e-5 * val.greeks.theta.abs().max(1.0),
            &format!("theta regime {idx}"),
        );

        // Verify Theorem 2.1: det(J) > 0 everywhere
        let jac = merton_jacobian(&params)?;
        let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        assert!(det >= 0.0, "regime {idx}: det(J) = {det} must be >= 0");

        // Exact 2x2 Newton-Raphson inversion round-trip to 1e-11
        if val.equity_value > 1e-12 * v {
            let sol = solve_merton_2x2(
                &MertonInverseInput {
                    equity_value: val.equity_value,
                    equity_vol: val.equity_vol,
                    debt_face: f,
                    maturity: t,
                    risk_free_rate: r,
                    payout_yield: delta,
                    asset_drift: Some(mu),
                },
                &MertonSolverConfig::default(),
            )?;
            assert_rel_close(sol.asset_value, v, 1e-10, &format!("inv V regime {idx}"));
            assert_rel_close(
                sol.asset_vol,
                sigma,
                1e-10,
                &format!("inv sigma regime {idx}"),
            );
            assert_close(
                sol.valuation.dd_p,
                val.dd_p,
                1e-10,
                &format!("inv DD_P regime {idx}"),
            );
            assert_close(
                sol.valuation.edf_p,
                val.edf_p,
                1e-10,
                &format!("inv EDF_P regime {idx}"),
            );

            // Inner 1D inversion round-trip
            let v_1d = invert_asset_value_1d(val.equity_value, sigma, f, t, r, delta, 1e-13)?;
            assert_rel_close(v_1d, v, 1e-11, &format!("1D V regime {idx}"));
        }
    }
    Ok(())
}

#[test]
fn test_kmv_iterative_recovery_and_parallel_determinism() -> Result<()> {
    // Generate synthetic GBM asset path, price equity via Merton, recover exact asset path & sigma_A!
    let true_sigma = 0.28;
    let true_mu = 0.09;
    let r = 0.04;
    let delta = 0.01;
    let f = 100.0;
    let n_obs = 60usize;
    let dt: f64 = 1.0 / 12.0;

    let mut rng = Xoshiro256StarStar::seed_from_u64(2026);
    let mut true_v = vec![160.0; n_obs];
    for j in 1..n_obs {
        let z = rng.next_standard_normal();
        true_v[j] = true_v[j - 1]
            * ((true_mu - delta - 0.5 * true_sigma * true_sigma) * dt + true_sigma * dt.sqrt() * z)
                .exp();
    }

    // Compute exact realized asset vol of this path
    let mut v_stats = WelfordStats::new();
    for j in 1..n_obs {
        v_stats.push((true_v[j] / true_v[j - 1]).ln());
    }
    let realized_asset_vol = (12.0 * v_stats.variance(VarianceKind::Sample)?).sqrt();

    // Generate exact Merton equity observations using realized_asset_vol
    let mut obs = Vec::with_capacity(n_obs);
    for &vj in &true_v {
        let m = price_merton(&MertonParams {
            asset_value: vj,
            asset_vol: realized_asset_vol,
            debt_face: f,
            maturity: 1.0,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: Some(true_mu),
        })?;
        obs.push(KmvObservation {
            equity: m.equity_value,
            debt_face: f,
            risk_free_rate: r,
            payout_yield: delta,
        });
    }

    let cfg = KmvConfig {
        periods_per_year: 12.0,
        horizon: 1.0,
        drift_estimator: DriftEstimator::LogReturnIto,
        ..KmvConfig::default()
    };
    let res = solve_kmv_window(&obs, &cfg)?;

    // KMV fixed point must recover exact realized_asset_vol and terminal true_v to 1e-10!
    assert_rel_close(
        res.asset_vol,
        realized_asset_vol,
        1e-10,
        "KMV exact sigma_A recovery",
    );
    assert_rel_close(
        res.asset_value,
        true_v[n_obs - 1],
        1e-10,
        "KMV exact V recovery",
    );
    assert!(res.se_asset_vol > 0.0 && res.se_dd > 0.0);

    // Bharath-Shumway naive DD
    let naive = compute_naive_dd(&NaiveDdInput {
        equity: obs[n_obs - 1].equity,
        equity_vol: res.equity_vol,
        debt_face: f,
        trailing_equity_return: 0.08,
        maturity: 1.0,
    })?;
    assert_close(
        naive.naive_debt_vol,
        0.05 + 0.25 * res.equity_vol,
        1e-15,
        "naive debt vol",
    );
    assert!(naive.naive_edf > 0.0 && naive.naive_edf < 1.0);
    assert_close(
        default_point(40.0, 120.0, 0.5)?,
        100.0,
        1e-15,
        "default point",
    );

    // Multi-firm parallel panel determinism (1 thread vs 4 threads bit-identical)
    let firms: Vec<FirmSeries> = (0..8)
        .map(|k| FirmSeries {
            firm_id: format!("FIRM_{k:02}"),
            periods: (0..24)
                .map(|m| format!("2024-{:02}", (m % 12) + 1))
                .collect(),
            observations: obs[0..24].to_vec(),
        })
        .collect();
    let seq = solve_kmv_panel_parallel(&firms, 12, &cfg, 1)?;
    let par = solve_kmv_panel_parallel(&firms, 12, &cfg, 4)?;
    assert_eq!(seq.len(), 8 * 13);
    assert_eq!(seq, par);
    Ok(())
}

#[test]
fn test_black_cox_identities_limits_and_delta() -> Result<()> {
    // 1. Frictionless Black-Cox (delta=0, alpha=0): E_BC + D1 + D2 + D3 == V_0 identically
    for &(k, gamma) in &[(70.0, 0.0), (100.0, 0.0), (120.0, 0.0), (85.0, 0.02)] {
        let p = BlackCoxParams {
            asset_value: 150.0,
            asset_vol: 0.28,
            debt_face: 100.0,
            barrier: k,
            barrier_growth: gamma,
            maturity: 5.0,
            risk_free_rate: 0.05,
            payout_yield: 0.0,
            bankruptcy_cost: 0.0,
            asset_drift: Some(0.08),
        };
        let val = price_black_cox(&p)?;
        assert_rel_close(
            val.equity_value + val.debt_value,
            p.asset_value,
            1e-12,
            &format!("BC conservation K={k}, gamma={gamma}"),
        );
        assert!(val.pd_total_q >= val.pd_hit_q - 1e-14);
        assert!(val.pd_total_p >= val.pd_hit_p - 1e-14);

        // Verify analytical barrier equity delta vs central finite differences (for both K<=F and K>F)
        let eps = 1e-5;
        let mut pu = p;
        let mut pd = p;
        pu.asset_value += eps;
        pd.asset_value -= eps;
        let fd_delta =
            (price_black_cox(&pu)?.equity_value - price_black_cox(&pd)?.equity_value) / (2.0 * eps);
        assert_close(
            val.equity_delta,
            fd_delta,
            1e-7,
            &format!("BC delta K={k}, gamma={gamma}"),
        );
    }

    // 2. Merton limit: as K -> 0+ with gamma = 0, Black-Cox recovers Merton (1974) exactly!
    let mp = MertonParams {
        asset_value: 140.0,
        asset_vol: 0.30,
        debt_face: 100.0,
        maturity: 3.0,
        risk_free_rate: 0.04,
        payout_yield: 0.01,
        asset_drift: Some(0.07),
    };
    let m_val = price_merton(&mp)?;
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
    assert_rel_close(
        bc_lim.equity_value,
        m_val.equity_value,
        1e-11,
        "BC->Merton E",
    );
    assert_rel_close(bc_lim.debt_value, m_val.debt_value, 1e-11, "BC->Merton D");
    assert_close(bc_lim.pd_total_q, m_val.pd_q, 1e-11, "BC->Merton PD_Q");
    assert_close(bc_lim.pd_total_p, m_val.edf_p, 1e-11, "BC->Merton EDF_P");
    assert_close(
        bc_lim.credit_spread,
        m_val.credit_spread,
        1e-11,
        "BC->Merton spread",
    );

    // 3. Overflow-free extreme first-passage (high drift, large b)
    let p_hit = first_passage_prob(1000.0, 10.0, 0.15, 10.0, 0.10, 0.0)?;
    assert!(p_hit.is_finite() && (0.0..=1.0).contains(&p_hit));
    let p_comb = combined_default_prob(1000.0, 50.0, 10.0, 0.0, 0.15, 10.0, 0.10)?;
    assert!(p_comb >= p_hit);

    // 4. Term structure monotonicity of hitting probability
    let base = BlackCoxParams {
        asset_value: 150.0,
        asset_vol: 0.25,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 1.0,
        risk_free_rate: 0.05,
        payout_yield: 0.01,
        bankruptcy_cost: 0.30,
        asset_drift: Some(0.07),
    };
    let ts = black_cox_term_structure(&base, &[1.0, 3.0, 5.0, 10.0])?;
    for w in ts.windows(2) {
        assert!(w[1].pd_hit_q >= w[0].pd_hit_q);
    }
    Ok(())
}

#[test]
fn test_leland_and_leland_toft_rigor_and_limits() -> Result<()> {
    // 1. Leland (1994) baseline: V = 100, sigma = 0.20, r = 0.06, delta = 0, tau = 0.35, alpha = 0.50
    let opt = optimize_leland_capital(
        100.0,
        0.20,
        0.06,
        0.0,
        0.35,
        0.50,
        LelandCovenant::Unprotected,
    )?;
    let val = opt.valuation.ok_or(MertonError::InvalidInput {
        name: "opt",
        reason: "expected interior valuation".to_string(),
    })?;
    assert_close(
        val.exponent_x,
        2.0 * 0.06 / 0.04,
        1e-14,
        "Leland x = 2r/sigma^2",
    );
    assert_close(
        val.firm_value,
        val.debt_value + val.equity_value,
        1e-12,
        "v = D + E",
    );

    // Verify optimal coupon C* satisfies first-order optimality dv/dC = 0 numerically!
    let eps_c = opt.optimal_coupon * 1e-5;
    let v_up = price_leland(&LelandParams {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.0,
        coupon: opt.optimal_coupon + eps_c,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
        covenant: LelandCovenant::Unprotected,
    })?
    .firm_value;
    let v_dn = price_leland(&LelandParams {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.0,
        coupon: opt.optimal_coupon - eps_c,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
        covenant: LelandCovenant::Unprotected,
    })?
    .firm_value;
    assert!(
        val.firm_value >= v_up && val.firm_value >= v_dn,
        "C* maximizes v(C)"
    );
    assert_close((v_up - v_dn) / (2.0 * eps_c), 0.0, 1e-6, "dv/dC == 0 at C*");

    // Verify smooth-pasting: dE/dV -> 0 as V -> V_B*+
    let vb = leland_endogenous_boundary(0.06, 0.0, 0.20, opt.optimal_coupon, 0.35)?;
    let near_vb = price_leland(&LelandParams {
        asset_value: vb * (1.0 + 1e-7),
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.0,
        coupon: opt.optimal_coupon,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
        covenant: LelandCovenant::Unprotected,
    })?;
    assert_close(
        near_vb.equity_delta,
        0.0,
        1e-5,
        "smooth pasting dE/dV(V_B*) = 0",
    );

    // Verify ProtectedNetWorth optimum dv/dC = 0
    let opt_prot = optimize_leland_capital(
        100.0,
        0.20,
        0.06,
        0.0,
        0.35,
        0.50,
        LelandCovenant::ProtectedNetWorth,
    )?;
    let v_prot = opt_prot.valuation.ok_or(MertonError::InvalidInput {
        name: "opt_prot",
        reason: "expected interior valuation".to_string(),
    })?;
    assert_close(
        opt_prot.default_boundary,
        opt_prot.optimal_coupon / 0.06,
        1e-12,
        "protected V_B = C/r",
    );
    assert!(v_prot.firm_value > 100.0);

    // 2. Leland & Toft (1996) T -> infinity limit recovers Leland (1994) V_B*!
    let lt_long = LelandToftParams {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.02,
        coupon: 4.0,
        principal: 60.0,
        maturity: 5000.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let vb_lt_long = leland_toft_boundary(&lt_long)?;
    let vb_l94 = leland_endogenous_boundary(0.06, 0.02, 0.20, 4.0, 0.35)?;
    assert_rel_close(
        vb_lt_long,
        vb_l94,
        1e-3,
        "LT T->inf recovers Leland 1994 V_B*",
    );

    // 3. Leland & Toft (1996) T -> 0+ limit recovers P / (1 - alpha)!
    let lt_short = LelandToftParams {
        asset_value: 200.0,
        asset_vol: 0.20,
        risk_free_rate: 0.06,
        payout_yield: 0.02,
        coupon: 4.0,
        principal: 50.0,
        maturity: 1e-6,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let vb_lt_short = leland_toft_boundary(&lt_short)?;
    assert_rel_close(
        vb_lt_short,
        50.0 / 0.5,
        1e-2,
        "LT T->0+ recovers P/(1-alpha)",
    );

    // 4. Leland & Toft par coupon and optimal capital structure
    let firm = LelandToftFirm {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.075,
        payout_yield: 0.07,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    };
    let c_par = solve_leland_toft_par_coupon(&firm, 40.0)?;
    let lt_val = price_leland_toft(&firm.with_debt(c_par, 40.0))?;
    assert_close(
        lt_val.new_issue_value_scaled,
        40.0,
        1e-10,
        "par bond trades at P",
    );
    assert_close(
        lt_val.credit_spread,
        c_par / 40.0 - firm.risk_free_rate,
        1e-10,
        "par spread = C/P - r",
    );

    let lt_opt = optimize_leland_toft_capital(&firm)?;
    assert!(lt_opt.valuation.firm_value > firm.asset_value);
    assert!(lt_opt.optimal_leverage > 0.2 && lt_opt.optimal_leverage < 0.8);
    assert!(lt_opt.optimal_spread > 0.0);

    // Horizon default probability for Leland firm
    let pd5 = leland_horizon_default_prob(100.0, vb, 0.20, 5.0, 0.06)?;
    assert!(pd5 > 0.0 && pd5 < 1.0);
    Ok(())
}

#[test]
fn test_stress_sweep_all_models_and_vasicek() -> Result<()> {
    let firms: Vec<FirmStressProfile> = (0..64)
        .map(|i| {
            let lev = 0.30 + 0.006 * (i as f64);
            let v = 100.0 + 10.0 * (i as f64);
            let f = v * lev;
            FirmStressProfile {
                firm_id: format!("F{i:03}"),
                asset_value: v,
                asset_vol: 0.22 + 0.002 * (i as f64),
                debt_face: f,
                maturity: 1.0,
                risk_free_rate: 0.04,
                payout_yield: 0.01,
                asset_drift: 0.08,
                cycle_beta: 0.8 + 0.01 * (i as f64),
                barrier_to_face: 0.70,
                barrier_growth: 0.0,
                coupon: f * 0.05,
                tax_rate: 0.25,
                bankruptcy_cost: 0.35,
            }
        })
        .collect();

    let scenarios = vec![
        StressScenario {
            name: "baseline".to_string(),
            log_asset_shock: 0.0,
            vol_multiplier: 1.0,
            rate_shift: 0.0,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.0,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "severe".to_string(),
            log_asset_shock: -0.35,
            vol_multiplier: 1.8,
            rate_shift: -0.015,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.10,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
    ];

    for model in [
        StressModelKind::Merton,
        StressModelKind::BlackCox,
        StressModelKind::LelandPerpetual,
    ] {
        let s1 = run_stress_sweep(
            &firms,
            &scenarios,
            &StressSweepConfig {
                model,
                num_threads: 1,
                ..StressSweepConfig::default()
            },
        )?;
        let s4 = run_stress_sweep(
            &firms,
            &scenarios,
            &StressSweepConfig {
                model,
                num_threads: 4,
                ..StressSweepConfig::default()
            },
        )?;
        assert_eq!(s1.len(), 2);
        // Parallel vs sequential must agree to 1e-12
        for (a, b) in s1.iter().zip(s4.iter()) {
            assert_eq!(a.breached_count, b.breached_count);
            assert_rel_close(a.mean_dd, b.mean_dd, 1e-12, "stress mean_dd parity");
            assert_close(a.median_dd, b.median_dd, 1e-14, "stress median_dd parity");
            assert_rel_close(a.expected_loss, b.expected_loss, 1e-12, "stress EL parity");
            assert_rel_close(
                a.vasicek_credit_var,
                b.vasicek_credit_var,
                1e-12,
                "stress VaR",
            );
            assert_rel_close(
                a.vasicek_expected_shortfall,
                b.vasicek_expected_shortfall,
                1e-12,
                "stress ES",
            );
        }
        // Severe crisis must strictly worsen credit risk vs baseline
        assert!(s1[1].mean_dd < s1[0].mean_dd);
        assert!(s1[1].expected_loss > s1[0].expected_loss);
        assert!(s1[1].vasicek_expected_shortfall >= s1[1].vasicek_credit_var);
    }

    let cpd = vasicek_conditional_pd(0.02, 0.20, 0.999)?;
    assert!(cpd > 0.02 && cpd < 1.0);
    Ok(())
}

#[test]
fn test_csv_json_io_and_real_empirical_datasets() -> Result<()> {
    // Round-trip CSV with quoted fields
    let raw = "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,risk_free_rate,payout_yield,maturity\n\
               \"ACME, Inc.\",2024-01,120.5,0.32,30.0,100.0,0.045,0.01,1.0\n\
               BETA,2024-01,80.0,,20.0,60.0,0.045,,2.0\n";
    let table = parse_csv_str(raw)?;
    let panel = parse_firm_month_panel(&table)?;
    assert_eq!(panel.len(), 2);
    assert_eq!(panel[0].firm_id, "ACME, Inc.");
    assert_eq!(panel[0].equity_vol, Some(0.32));
    assert_eq!(panel[1].equity_vol, None);
    assert_close(panel[1].payout_yield, 0.0, 1e-15, "default payout");
    assert_close(panel[1].maturity, 2.0, 1e-15, "maturity");

    // Write & re-read CSV round-trip
    let tmp_path = std::env::temp_dir().join("merton_rs_io_roundtrip_test.csv");
    write_csv_file(&tmp_path, &table, CsvWriteOptions::default())?;
    let reloaded = read_csv_file(&tmp_path)?;
    assert_eq!(
        reloaded,
        CsvTable {
            headers: table.headers,
            rows: table.rows
        }
    );
    let _ = std::fs::remove_file(&tmp_path);

    // JSON serializer structure check
    let mut jw = JsonWriter::new();
    jw.begin_object()
        .field_str("model", "merton")
        .field_usize("iters", 5)
        .field_bool("ok", true)
        .begin_array_field("vals")
        .elem_f64(1.5)
        .elem_f64(f64::NAN)
        .end_array()
        .end_object();
    let json = jw.into_string();
    assert!(json.contains("\"model\":\"merton\""));
    assert!(json.contains("null"));

    // Real empirical fleet datasets (when present in $REAL_DATA_DIR)
    if let Ok(dir) = std::env::var("REAL_DATA_DIR") {
        let edgar_path = Path::new(&dir).join("corporate_debt_at_risk_real.csv");
        if edgar_path.exists() {
            let t = read_csv_file(&edgar_path)?;
            let rows = parse_edgar_debt_at_risk(&t)?;
            assert!(rows.len() >= 15);
            assert_eq!(rows[0].fiscal_year, 2009);
        }
        let ust_path = Path::new(&dir).join("ust_yield_curve_real.csv");
        if ust_path.exists() {
            let t = read_csv_file(&ust_path)?;
            let rows = parse_yield_curve(&t)?;
            assert!(!rows.is_empty());
        }
        let vix_path = Path::new(&dir).join("cboe_vix_real.csv");
        if vix_path.exists() {
            let t = read_csv_file(&vix_path)?;
            let rows = parse_vix(&t)?;
            assert!(!rows.is_empty());
        }
    }
    Ok(())
}

#[test]
fn test_stage3_simd_workspace_and_flat_parallel_parity() -> Result<()> {
    use merton_core::black_cox::price_black_cox_batch_parallel;
    use merton_core::io::read_firm_month_panel_fast;
    use merton_core::kmv::{
        solve_kmv_panel_flat_parallel, solve_kmv_window_with_workspace, FlatKmvPanel, KmvWorkspace,
    };
    use merton_core::leland::{optimize_leland_batch_parallel, price_leland_batch_parallel};
    use merton_core::linalg::{
        cholesky_solve_into, lu_solve_into, matmul_with_workspace, LinalgWorkspace,
    };
    use merton_core::math::{axpy_f64_4x, dot_f64_4x, mean_variance_4x, sum_f64_4x};
    use merton_core::merton::{
        price_merton_batch_parallel, solve_merton_batch_parallel, solve_merton_flat_parallel,
        FlatMertonInverseBatch,
    };
    use merton_core::stress::{run_stress_sweep_flat, FlatStressPortfolio};

    // 1. 4x-unrolled math primitives vs Kahan/Welford reference across non-multiple-of-4 length
    let a: Vec<f64> = (0..103).map(|i| 1.0 + 0.17 * (i as f64).sin()).collect();
    let b: Vec<f64> = (0..103).map(|i| -0.5 + 0.23 * (i as f64).cos()).collect();
    let mut k_sum = KahanSum::new();
    let mut k_dot = KahanSum::new();
    let mut welf = WelfordStats::new();
    for i in 0..a.len() {
        k_sum.add(a[i]);
        k_dot.add(a[i] * b[i]);
        welf.push(a[i]);
    }
    assert_rel_close(sum_f64_4x(&a), k_sum.total(), 1e-14, "sum_f64_4x");
    assert_rel_close(dot_f64_4x(&a, &b)?, k_dot.total(), 1e-14, "dot_f64_4x");
    let (m4, v4) = mean_variance_4x(&a, VarianceKind::Sample)?;
    assert_rel_close(m4, welf.mean()?, 1e-14, "mean_variance_4x mean");
    assert_rel_close(
        v4,
        welf.variance(VarianceKind::Sample)?,
        1e-13,
        "mean_variance_4x var",
    );

    let mut y = a.clone();
    axpy_f64_4x(&mut y, 2.5, &b)?;
    for i in 0..a.len() {
        assert_close(y[i], a[i] + 2.5 * b[i], 1e-14, "axpy_f64_4x");
    }

    // 2. Zero-allocation LinalgWorkspace reuse
    let spd = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 0.5, 1.0, 3.5, 0.25, 0.5, 0.25, 2.5])?;
    let rhs = [1.0, -2.0, 3.0];
    let mut lws = LinalgWorkspace::with_capacity(3);
    let lu = lu_factorize(&spd)?;
    let chol = cholesky_factorize(&spd)?;
    let mut x_lu = [0.0; 3];
    let mut x_ch = [0.0; 3];
    lu_solve_into(&lu, &rhs, &mut lws, &mut x_lu)?;
    cholesky_solve_into(&chol, &rhs, &mut lws, &mut x_ch)?;
    for i in 0..3 {
        assert_close(
            x_lu[i],
            x_ch[i],
            1e-13,
            "lu_solve_into vs cholesky_solve_into",
        );
    }
    let mut prod = Matrix::zeros(3, 3)?;
    matmul_with_workspace(&spd, &spd, &mut lws, &mut prod)?;
    let prod_ref = matmul(&spd, &spd)?;
    for (&x, &y_ref) in prod.as_slice().iter().zip(prod_ref.as_slice().iter()) {
        assert_close(x, y_ref, 1e-14, "matmul_with_workspace");
    }

    // 3. Flat SoA Merton parallel parity (1t vs 4t vs scalar)
    let mut flat_m = FlatMertonInverseBatch::with_capacity(32, true);
    let mut inputs_m = Vec::with_capacity(32);
    let mut fwd_params = Vec::with_capacity(32);
    for i in 0..32 {
        let p = MertonParams {
            asset_value: 110.0 + 5.0 * (i as f64),
            asset_vol: 0.20 + 0.005 * (i as f64),
            debt_face: 80.0 + 2.0 * (i as f64),
            maturity: 1.0 + 0.1 * (i as f64),
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: Some(0.08),
        };
        let mv = price_merton(&p)?;
        fwd_params.push(p);
        inputs_m.push(MertonInverseInput {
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
    }
    let cfg_m = MertonSolverConfig::default();
    let out1 = solve_merton_flat_parallel(&flat_m, &cfg_m, 1)?;
    let out4 = solve_merton_flat_parallel(&flat_m, &cfg_m, 4)?;
    let batch4 = solve_merton_batch_parallel(&inputs_m, &cfg_m, 4)?;
    let fwd4 = price_merton_batch_parallel(&fwd_params, 4)?;
    for i in 0..32 {
        assert_eq!(out1.asset_value[i].to_bits(), out4.asset_value[i].to_bits());
        assert_eq!(out1.asset_vol[i].to_bits(), out4.asset_vol[i].to_bits());
        assert_rel_close(
            out4.asset_value[i],
            fwd_params[i].asset_value,
            1e-11,
            "flat merton V",
        );
        assert_rel_close(
            out4.asset_vol[i],
            fwd_params[i].asset_vol,
            1e-11,
            "flat merton sigma_A",
        );
        assert_rel_close(
            batch4[i].asset_value,
            out4.asset_value[i],
            1e-14,
            "batch merton V",
        );
        assert_rel_close(
            fwd4[i].equity_value,
            flat_m.equity_value[i],
            1e-14,
            "batch fwd E",
        );
    }

    // 4. Flat SoA KMV parallel parity vs FirmSeries parallel + workspace reuse
    let mut flat_kmv = FlatKmvPanel {
        firm_ids: Vec::new(),
        firm_offsets: vec![0],
        equity: Vec::new(),
        debt_face: Vec::new(),
        risk_free_rate: Vec::new(),
        payout_yield: Vec::new(),
    };
    let mut series_vec = Vec::new();
    for f_idx in 0..8 {
        let fid = format!("K{f_idx:02}");
        flat_kmv.firm_ids.push(fid.clone());
        let mut obs_v = Vec::new();
        let mut per_v = Vec::new();
        for m in 0..18 {
            let e = 90.0 + 10.0 * (f_idx as f64) + 6.0 * (0.45 * (m as f64) + f_idx as f64).sin();
            let d = 60.0 + 4.0 * (f_idx as f64);
            flat_kmv.equity.push(e);
            flat_kmv.debt_face.push(d);
            flat_kmv.risk_free_rate.push(0.04);
            flat_kmv.payout_yield.push(0.01);
            obs_v.push(KmvObservation {
                equity: e,
                debt_face: d,
                risk_free_rate: 0.04,
                payout_yield: 0.01,
            });
            per_v.push(format!("2024-{m:02}"));
        }
        flat_kmv.firm_offsets.push(flat_kmv.equity.len());
        series_vec.push(FirmSeries {
            firm_id: fid,
            periods: per_v,
            observations: obs_v,
        });
    }
    let kmv_cfg = KmvConfig {
        periods_per_year: 12.0,
        ..KmvConfig::default()
    };
    let mut ws = KmvWorkspace::with_capacity(18);
    let w_res =
        solve_kmv_window_with_workspace(&series_vec[0].observations[..12], &kmv_cfg, &mut ws)?;
    let flat_out1 = solve_kmv_panel_flat_parallel(&flat_kmv, 12, &kmv_cfg, 1)?;
    let flat_out4 = solve_kmv_panel_flat_parallel(&flat_kmv, 12, &kmv_cfg, 4)?;
    let panel_ref = solve_kmv_panel_parallel(&series_vec, 12, &kmv_cfg, 4)?;
    assert_eq!(flat_out1.len(), panel_ref.len());
    assert_rel_close(
        flat_out1.asset_vol[0],
        w_res.asset_vol,
        1e-13,
        "kmv workspace match",
    );
    for i in 0..flat_out1.len() {
        assert_eq!(
            flat_out1.asset_value[i].to_bits(),
            flat_out4.asset_value[i].to_bits()
        );
        assert_rel_close(
            flat_out4.asset_value[i],
            panel_ref[i].asset_value,
            1e-13,
            "kmv flat vs panel V",
        );
        assert_rel_close(
            flat_out4.asset_vol[i],
            panel_ref[i].asset_vol,
            1e-13,
            "kmv flat vs panel sigma_A",
        );
    }

    // 5. Parallel Black-Cox, Leland, and FlatStressPortfolio sweeps
    let bc_params: Vec<BlackCoxParams> = (0..16)
        .map(|i| BlackCoxParams {
            asset_value: 120.0 + 4.0 * (i as f64),
            asset_vol: 0.25,
            debt_face: 80.0,
            barrier: 60.0,
            barrier_growth: 0.0,
            maturity: 3.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            bankruptcy_cost: 0.35,
            asset_drift: Some(0.08),
        })
        .collect();
    let bc1 = price_black_cox_batch_parallel(&bc_params, 1)?;
    let bc4 = price_black_cox_batch_parallel(&bc_params, 4)?;
    for i in 0..16 {
        assert_eq!(bc1[i].debt_value.to_bits(), bc4[i].debt_value.to_bits());
    }

    let lel_params: Vec<LelandParams> = (0..16)
        .map(|i| LelandParams {
            asset_value: 100.0 + 5.0 * (i as f64),
            asset_vol: 0.22,
            risk_free_rate: 0.06,
            payout_yield: 0.0,
            coupon: 5.0,
            tax_rate: 0.35,
            bankruptcy_cost: 0.50,
            covenant: LelandCovenant::Unprotected,
        })
        .collect();
    let lel1 = price_leland_batch_parallel(&lel_params, 1)?;
    let lel4 = price_leland_batch_parallel(&lel_params, 4)?;
    let vs: Vec<f64> = lel_params.iter().map(|p| p.asset_value).collect();
    let sigs = vec![0.22; 16];
    let rs = vec![0.06; 16];
    let ds = vec![0.0; 16];
    let opt1 = optimize_leland_batch_parallel(
        &vs,
        &sigs,
        &rs,
        &ds,
        0.35,
        0.50,
        LelandCovenant::Unprotected,
        1,
    )?;
    let opt4 = optimize_leland_batch_parallel(
        &vs,
        &sigs,
        &rs,
        &ds,
        0.35,
        0.50,
        LelandCovenant::Unprotected,
        4,
    )?;
    for i in 0..16 {
        assert_eq!(lel1[i].firm_value.to_bits(), lel4[i].firm_value.to_bits());
        assert_eq!(
            opt1[i].optimal_coupon.to_bits(),
            opt4[i].optimal_coupon.to_bits()
        );
    }

    let profiles: Vec<FirmStressProfile> = (0..16)
        .map(|i| FirmStressProfile {
            firm_id: format!("S{i:02}"),
            asset_value: 120.0 + 5.0 * (i as f64),
            asset_vol: 0.25,
            debt_face: 80.0,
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
        })
        .collect();
    let flat_port = FlatStressPortfolio::from_profiles(&profiles)?;
    let scens = vec![StressScenario {
        name: "shock".to_string(),
        log_asset_shock: -0.25,
        vol_multiplier: 1.5,
        rate_shift: -0.01,
        payout_shift: 0.0,
        bankruptcy_cost_shift: 0.05,
        tax_rate_shift: 0.0,
        barrier_multiplier: 1.0,
    }];
    let st_ref = run_stress_sweep(
        &profiles,
        &scens,
        &StressSweepConfig {
            num_threads: 1,
            ..StressSweepConfig::default()
        },
    )?;
    let st_flat = run_stress_sweep_flat(
        &flat_port,
        &scens,
        &StressSweepConfig {
            num_threads: 4,
            ..StressSweepConfig::default()
        },
    )?;
    assert_rel_close(
        st_ref[0].expected_loss,
        st_flat[0].expected_loss,
        1e-13,
        "flat stress EL",
    );

    // 6. Fast streaming CSV reader
    let tmp_fast = std::env::temp_dir().join("merton_rs_fast_csv_test.csv");
    std::fs::write(
        &tmp_fast,
        "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,risk_free_rate,payout_yield,maturity\n\
         \"ACME, Corp\",2024-01,120.0,0.30,20.0,80.0,0.04,0.01,1.0\n\
         BETA,2024-01,90.0,,10.0,60.0,0.04,0.00,2.0\n",
    )?;
    let fp = read_firm_month_panel_fast(&tmp_fast, 0.5, true)?;
    let _ = std::fs::remove_file(&tmp_fast);
    assert_eq!(fp.len(), 2);
    assert_eq!(fp.firm_names[0], "ACME, Corp");
    assert_eq!(fp.equity_vol_present_count, 1);
    assert_close(fp.debt_face[0], 60.0, 1e-14, "fast csv default point 0");
    assert_close(fp.debt_face[1], 40.0, 1e-14, "fast csv default point 1");

    Ok(())
}

#[test]
fn test_deepening_pass2_tiled_matmul_qr_workspace_and_merton_ws() -> Result<()> {
    use merton_core::io::read_firm_month_panel_fast;
    use merton_core::linalg::{
        matmul_with_workspace, qr_factorize_with_workspace, qr_solve, LinalgWorkspace,
    };
    use merton_core::merton::{solve_merton_slices_with_workspace, MertonBatchWorkspace};

    // 1. Cache-blocked 32x64x32 matmul with 4x4 register micro-kernel on odd dims (71x67 * 67x73).
    let (m, k, n) = (71usize, 67usize, 73usize);
    let a_data: Vec<f64> = (0..m * k)
        .map(|idx| 0.5 * ((idx as f64) * 0.13).sin() + 0.1)
        .collect();
    let b_data: Vec<f64> = (0..k * n)
        .map(|idx| 0.5 * ((idx as f64) * 0.17).cos() - 0.05)
        .collect();
    let a = Matrix::from_row_major(m, k, a_data.clone())?;
    let b = Matrix::from_row_major(k, n, b_data.clone())?;
    let mut lws = LinalgWorkspace::with_capacity(73);
    let mut c = Matrix::zeros(m, n)?;
    matmul_with_workspace(&a, &b, &mut lws, &mut c)?;
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc += a_data[i * k + p] * b_data[p * n + j];
            }
            assert_close(c.get(i, j)?, acc, 1e-12, "tiled matmul 71x67x73");
        }
    }

    // 2. Reused LinalgWorkspace for Householder QR factorization across repeated calls.
    let x = Matrix::from_row_major(5, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0])?;
    let qr1 = qr_factorize_with_workspace(&x, &mut lws)?;
    let qr2 = qr_factorize_with_workspace(&x, &mut lws)?;
    let beta1 = qr_solve(&qr1, &[3.0, 5.0, 7.0, 9.0, 11.0])?;
    let beta2 = qr_solve(&qr2, &[3.0, 5.0, 7.0, 9.0, 11.0])?;
    assert_close(beta1[0], 1.0, 1e-13, "qr ws intercept");
    assert_close(beta1[1], 2.0, 1e-13, "qr ws slope");
    assert_eq!(beta1[0].to_bits(), beta2[0].to_bits());
    assert_eq!(beta1[1].to_bits(), beta2[1].to_bits());

    // 3. Reused MertonBatchWorkspace across different batch sizes.
    let mut mws = MertonBatchWorkspace::with_capacity(8);
    let cfg = MertonSolverConfig::default();
    let mut eq = Vec::new();
    let mut eqv = Vec::new();
    let mut df = Vec::new();
    let mut mat = Vec::new();
    let mut rf = Vec::new();
    let mut py = Vec::new();
    let mut dr = Vec::new();
    for i in 0..8 {
        let p = MertonParams {
            asset_value: 120.0 + 10.0 * (i as f64),
            asset_vol: 0.22 + 0.01 * (i as f64),
            debt_face: 80.0,
            maturity: 1.0,
            risk_free_rate: 0.04,
            payout_yield: 0.01,
            asset_drift: Some(0.08),
        };
        let mv = price_merton(&p)?;
        eq.push(mv.equity_value);
        eqv.push(mv.equity_vol);
        df.push(p.debt_face);
        mat.push(p.maturity);
        rf.push(p.risk_free_rate);
        py.push(p.payout_yield);
        dr.push(0.08);
    }
    solve_merton_slices_with_workspace(&eq, &eqv, &df, &mat, &rf, &py, &dr, &cfg, 2, &mut mws)?;
    assert_eq!(mws.output.asset_value.len(), 8);
    let v0 = mws.output.asset_value[0];
    solve_merton_slices_with_workspace(
        &eq[..3],
        &eqv[..3],
        &df[..3],
        &mat[..3],
        &rf[..3],
        &py[..3],
        &dr[..3],
        &cfg,
        1,
        &mut mws,
    )?;
    assert_eq!(mws.output.asset_value.len(), 3);
    assert_eq!(mws.output.asset_value[0].to_bits(), v0.to_bits());

    // 4. Bit-exact Clinger fast-decimal + scientific fallback in parallel CSV reader.
    let tmp_path = std::env::temp_dir().join("merton_rs_pass2_csv_parse.csv");
    let mut buf = String::from(
        "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,risk_free_rate,payout_yield,maturity,asset_drift\n",
    );
    for i in 0..4000 {
        buf.push_str(&format!(
            "F{:03},2024-01,{:.6},{:.6},50.123456,120.654321,4.1234e-2,0.015000,1.0,-0.02500000000000123\n",
            i % 20,
            150.123456 + (i as f64) * 0.01,
            0.25 + ((i % 7) as f64) * 0.02
        ));
    }
    std::fs::write(&tmp_path, &buf)?;
    let fp = read_firm_month_panel_fast(&tmp_path, 0.5, false)?;
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(fp.len(), 4000);
    assert_eq!(fp.firm_names.len(), 20);
    assert_eq!(fp.risk_free_rate[0].to_bits(), 4.1234e-2_f64.to_bits());
    assert_eq!(
        fp.asset_drift[0].to_bits(),
        (-0.02500000000000123_f64).to_bits()
    );
    assert_close(
        fp.equity[3999],
        150.123456 + 3999.0 * 0.01,
        1e-12,
        "fast csv parallel row 3999",
    );

    Ok(())
}
