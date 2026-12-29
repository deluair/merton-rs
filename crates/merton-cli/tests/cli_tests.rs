//! End-to-end integration tests for the `merton` CLI binary.
//!
//! Exercises `demo`, `estimate`, `parity`, `bench`, direct model subcommands,
//! help/version flags, and invalid-argument error exit codes.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use merton_core::error::{MertonError, Result};
use merton_core::merton::{price_merton, MertonParams};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_merton")
}

fn run_cli(args: &[&str]) -> Result<Output> {
    let out = Command::new(bin_path()).args(args).output()?;
    Ok(out)
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "merton_cli_test_{}_{}_{}.{}",
        stem,
        std::process::id(),
        nanos,
        ext
    ))
}

/// Builds a realistic, exact forward-priced multi-firm monthly panel CSV for CLI tests.
fn build_synthetic_panel_csv(n_firms: usize, n_months: usize) -> Result<String> {
    let mut csv = String::from(
        "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,debt_face,risk_free_rate,payout_yield,maturity,asset_drift,barrier,barrier_growth,coupon,principal,tax_rate,bankruptcy_cost,trailing_equity_return\n",
    );
    for f_idx in 0..n_firms {
        let std_debt = 30.0 + 10.0 * (f_idx as f64);
        let ltd_debt = 80.0 + 20.0 * (f_idx as f64);
        let f = std_debt + 0.5 * ltd_debt;
        let sigma = 0.24 + 0.03 * (f_idx as f64);
        let r = 0.045;
        let delta = 0.01;
        let mu = 0.085;
        let t = 1.0 + 0.5 * ((f_idx % 3) as f64);
        for m in 0..n_months {
            let wave = (0.35 * (m as f64) + (f_idx as f64)).sin();
            let v = f * (1.55 + 0.15 * wave + 0.10 * (f_idx as f64));
            let val = price_merton(&MertonParams {
                asset_value: v,
                asset_vol: sigma,
                debt_face: f,
                maturity: t,
                risk_free_rate: r,
                payout_yield: delta,
                asset_drift: Some(mu),
            })?;
            let period = format!("2024-{:02}", m + 1);
            let barrier = 0.72 * f;
            let coupon = f * 0.055;
            csv.push_str(&format!(
                "FIRM_{f_idx:02},{period},{:.10},{:.10},{std_debt:.4},{ltd_debt:.4},{f:.4},{r:.4},{delta:.4},{t:.2},{mu:.4},{barrier:.4},0.0,{coupon:.4},{f:.4},0.21,0.35,{mu:.4}\n",
                val.equity_value, val.equity_vol
            ));
        }
    }
    Ok(csv)
}

fn extract_json_number(json: &str, key: &str) -> Result<f64> {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .ok_or_else(|| MertonError::InvalidInput {
            name: "json",
            reason: format!("missing key `{key}` in JSON output"),
        })?;
    let rest = json[pos + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    let num_str = &rest[..end];
    num_str
        .parse::<f64>()
        .map_err(|_| MertonError::InvalidInput {
            name: "json_number",
            reason: format!("cannot parse `{num_str}` for key `{key}`"),
        })
}

fn remove_if_exists(path: &Path) {
    let _ = fs::remove_file(path);
}

#[test]
fn cli_help_version_and_empty_args() -> Result<()> {
    for args in [&[][..], &["help"][..], &["--help"][..], &["-h"][..]] {
        let out = run_cli(args)?;
        assert!(out.status.success(), "help command failed: {args:?}");
        let s = stdout_str(&out);
        assert!(s.contains("USAGE:"));
        assert!(s.contains("estimate"));
        assert!(s.contains("parity"));
        assert!(s.contains("bench"));
        assert!(s.contains("demo"));
    }

    for args in [&["version"][..], &["--version"][..], &["-V"][..]] {
        let out = run_cli(args)?;
        assert!(out.status.success());
        let s = stdout_str(&out);
        assert!(s.starts_with("merton "));
    }
    Ok(())
}

#[test]
fn cli_demo_text_and_json_modes() -> Result<()> {
    let out_txt = run_cli(&["demo", "--threads", "2"])?;
    assert!(
        out_txt.status.success(),
        "demo text failed: {}",
        stderr_str(&out_txt)
    );
    let txt = stdout_str(&out_txt);
    assert!(txt.contains("Merton (1974) Exact 2x2 Newton-Raphson"));
    assert!(txt.contains("Bharath-Shumway (2008) / KMV"));
    assert!(txt.contains("Black & Cox (1976)"));
    assert!(txt.contains("Leland (1994)"));
    assert!(txt.contains("Parallel Multi-Firm Credit-Cycle Stress Sweep"));

    let out_json = run_cli(&["demo", "--threads", "2", "--json"])?;
    assert!(
        out_json.status.success(),
        "demo --json failed: {}",
        stderr_str(&out_json)
    );
    let js = stdout_str(&out_json);
    assert!(js.contains("\"command\": \"demo\""));
    assert!(js.contains("\"merton_1974\""));
    assert!(js.contains("\"kmv_bharath_shumway_2008\""));
    assert!(js.contains("\"black_cox_1976\""));
    assert!(js.contains("\"leland_1994_and_1996\""));
    assert!(js.contains("\"stress_sweep_1000_firms\""));

    let rec_v = extract_json_number(&js, "recovered_v")?;
    let true_v = extract_json_number(&js, "true_v")?;
    let rec_sig = extract_json_number(&js, "recovered_sigma_a")?;
    let true_sig = extract_json_number(&js, "true_sigma_a")?;
    assert!((rec_v - true_v).abs() <= 1e-10);
    assert!((rec_sig - true_sig).abs() <= 1e-10);
    Ok(())
}

#[test]
fn cli_estimate_all_modes_and_edgar_schema() -> Result<()> {
    let csv_body = build_synthetic_panel_csv(3, 14)?;
    let csv_path = unique_temp_path("estimate_panel", "csv");
    fs::write(&csv_path, &csv_body)?;
    let csv_str = csv_path.to_string_lossy().into_owned();

    for (mode, expected_mode_tag) in [
        ("auto", "merton_2x2"),
        ("merton", "merton_2x2"),
        ("kmv", "kmv_panel"),
        ("full", "full_structural"),
        ("stress", "stress_sweep"),
    ] {
        let out_path = unique_temp_path(&format!("est_{mode}"), "json");
        let out_str = out_path.to_string_lossy().into_owned();
        let out = run_cli(&[
            "estimate",
            "--input",
            &csv_str,
            "--mode",
            mode,
            "--threads",
            "2",
            "--window",
            "12",
            "--output",
            &out_str,
        ])?;
        assert!(
            out.status.success(),
            "estimate --mode {mode} failed: {}",
            stderr_str(&out)
        );
        let stdout_json = stdout_str(&out);
        let file_json = fs::read_to_string(&out_path)?;
        remove_if_exists(&out_path);

        assert_eq!(stdout_json.trim(), file_json.trim());
        assert!(stdout_json.contains("\"command\": \"estimate\""));
        assert!(stdout_json.contains(&format!("\"mode\": \"{expected_mode_tag}\"")));
        assert!(stdout_json.contains("\"estimates\""));
        let n_rows = extract_json_number(&stdout_json, "n_rows")?;
        assert!((n_rows - 42.0).abs() < 1e-9);
    }
    remove_if_exists(&csv_path);

    // EDGAR corporate_debt_at_risk schema test (auto-detected and explicit --mode edgar)
    let edgar_csv =
        "fiscal_year,eligible_filers,covered_filers,coverage_rate_pct,median_interest_coverage,share_below_1_pct,share_below_2_pct,share_negative_operating_income_pct\n\
         2009,1500,1420,94.67,4.20,18.5,25.1,14.2\n\
         2020,1800,1750,97.22,3.10,27.4,34.8,21.0\n\
         2025,1900,1860,97.89,4.85,16.2,22.0,12.5\n";
    let edgar_path = unique_temp_path("edgar", "csv");
    fs::write(&edgar_path, edgar_csv)?;
    let edgar_str = edgar_path.to_string_lossy().into_owned();
    let out = run_cli(&["estimate", "--input", &edgar_str, "--mode", "auto"])?;
    remove_if_exists(&edgar_path);
    assert!(
        out.status.success(),
        "estimate edgar failed: {}",
        stderr_str(&out)
    );
    let js = stdout_str(&out);
    assert!(js.contains("\"mode\": \"edgar_corporate_debt_at_risk\""));
    assert!(js.contains("\"annual_cohorts\""));
    assert!((extract_json_number(&js, "n_rows")? - 3.0).abs() < 1e-9);
    Ok(())
}

#[test]
fn cli_parity_command_produces_valid_output() -> Result<()> {
    let csv_body = build_synthetic_panel_csv(2, 14)?;
    let csv_path = unique_temp_path("parity_in", "csv");
    let out_path = unique_temp_path("parity_out", "json");
    fs::write(&csv_path, &csv_body)?;

    let out = run_cli(&[
        "parity",
        "--input",
        &csv_path.to_string_lossy(),
        "--output",
        &out_path.to_string_lossy(),
        "--threads",
        "2",
        "--window",
        "12",
    ])?;
    let status = out.status;
    let err = stderr_str(&out);
    let stdout_json = stdout_str(&out);
    let payload = fs::read_to_string(&out_path)?;
    remove_if_exists(&csv_path);
    remove_if_exists(&out_path);

    assert!(status.success(), "parity command failed: {err}");
    assert!(stdout_json.contains("\"command\": \"parity\""));
    assert!(payload.contains("\"rows\":["));
    assert!(payload.contains("\"kmv_rows\":["));
    assert!(payload.contains("\"bc_equity_value\""));
    assert!(payload.contains("\"leland_opt_boundary\""));
    assert!(payload.contains("\"leland_toft_default_boundary\""));

    let max_res = extract_json_number(&stdout_json, "max_newton_residual")?;
    assert!(
        max_res < 1e-10,
        "parity max_newton_residual too high: {max_res:.3e}"
    );
    Ok(())
}

#[test]
fn cli_bench_command_cold_and_warm_timings() -> Result<()> {
    let csv_body = build_synthetic_panel_csv(3, 12)?;
    let csv_path = unique_temp_path("bench_in", "csv");
    let out_path = unique_temp_path("bench_out", "json");
    fs::write(&csv_path, &csv_body)?;

    let out = run_cli(&[
        "bench",
        "--input",
        &csv_path.to_string_lossy(),
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &out_path.to_string_lossy(),
    ])?;
    let status = out.status;
    let err = stderr_str(&out);
    let js = stdout_str(&out);
    let file_js = fs::read_to_string(&out_path)?;
    remove_if_exists(&csv_path);
    remove_if_exists(&out_path);

    assert!(status.success(), "bench failed: {err}");
    assert_eq!(js.trim(), file_js.trim());
    assert!(js.contains("\"command\": \"bench\""));
    assert!(js.contains("\"scale_ms_median\""));
    assert!(js.contains("\"threads_scaling\""));
    assert!(js.contains("\"threads_1_ms\""));
    assert!(js.contains("\"threads_n_ms\""));
    assert!(js.contains("\"cold_e2e_ms\""));
    assert!(js.contains("\"median_e2e_ms\""));
    assert!(js.contains("\"median_warm_compute_ms\""));
    assert!(js.contains("\"rows_per_sec_warm\""));
    assert!(extract_json_number(&js, "scale_ms_median")? > 0.0);
    assert!(extract_json_number(&js, "threads_1_ms")? > 0.0);
    assert!(extract_json_number(&js, "threads_n_ms")? > 0.0);
    assert!(extract_json_number(&js, "rows_per_sec_warm")? > 0.0);
    Ok(())
}

#[test]
fn cli_direct_model_subcommands() -> Result<()> {
    // 1. merton forward + inverse
    let mf = run_cli(&[
        "merton", "--asset", "150", "--vol", "0.25", "--debt", "100", "--rate", "0.04",
    ])?;
    assert!(
        mf.status.success(),
        "merton fwd failed: {}",
        stderr_str(&mf)
    );
    let mf_js = stdout_str(&mf);
    let e = extract_json_number(&mf_js, "equity_value")?;
    let se = extract_json_number(&mf_js, "equity_vol")?;

    let mi = run_cli(&[
        "merton",
        "--equity",
        &format!("{e:.12}"),
        "--eq-vol",
        &format!("{se:.12}"),
        "--debt",
        "100",
        "--rate",
        "0.04",
    ])?;
    assert!(
        mi.status.success(),
        "merton inv failed: {}",
        stderr_str(&mi)
    );
    let mi_js = stdout_str(&mi);
    assert!((extract_json_number(&mi_js, "asset_value")? - 150.0).abs() < 1e-8);
    assert!((extract_json_number(&mi_js, "asset_vol")? - 0.25).abs() < 1e-8);

    // 2. black-cox
    let bc = run_cli(&[
        "black-cox",
        "--asset",
        "150",
        "--vol",
        "0.28",
        "--debt",
        "100",
        "--barrier",
        "80",
    ])?;
    assert!(bc.status.success(), "black-cox failed: {}", stderr_str(&bc));
    assert!(stdout_str(&bc).contains("\"pd_hit_q\""));

    // 3. leland valuation + optimize
    let lel_v = run_cli(&[
        "leland", "--asset", "100", "--vol", "0.20", "--rate", "0.06", "--coupon", "5.0",
    ])?;
    assert!(lel_v.status.success());
    let lel_o = run_cli(&[
        "leland",
        "--asset",
        "100",
        "--vol",
        "0.20",
        "--rate",
        "0.06",
        "--optimize",
    ])?;
    assert!(lel_o.status.success());
    assert!(stdout_str(&lel_o).contains("\"optimal_leverage\""));

    // 4. leland-toft valuation + optimize
    let lt_v = run_cli(&[
        "leland-toft",
        "--asset",
        "100",
        "--vol",
        "0.20",
        "--coupon",
        "4.0",
        "--principal",
        "45.0",
    ])?;
    assert!(lt_v.status.success());
    let lt_o = run_cli(&[
        "leland-toft",
        "--asset",
        "100",
        "--vol",
        "0.20",
        "--optimize",
    ])?;
    assert!(lt_o.status.success());
    assert!(stdout_str(&lt_o).contains("\"optimal_principal\""));

    // 5. kmv & stress CSV commands
    let csv_body = build_synthetic_panel_csv(2, 14)?;
    let csv_path = unique_temp_path("direct_panel", "csv");
    fs::write(&csv_path, &csv_body)?;
    let csv_str = csv_path.to_string_lossy().into_owned();

    let kmv = run_cli(&[
        "kmv",
        "--input",
        &csv_str,
        "--window",
        "12",
        "--threads",
        "2",
    ])?;
    assert!(kmv.status.success(), "kmv failed: {}", stderr_str(&kmv));
    assert!(stdout_str(&kmv).contains("\"panel_rows\""));

    for model in ["merton", "black-cox", "leland"] {
        let st = run_cli(&[
            "stress",
            "--input",
            &csv_str,
            "--model",
            model,
            "--threads",
            "2",
        ])?;
        assert!(
            st.status.success(),
            "stress {model} failed: {}",
            stderr_str(&st)
        );
        assert!(stdout_str(&st).contains("\"vasicek_credit_var\""));
    }
    remove_if_exists(&csv_path);
    Ok(())
}

#[test]
fn cli_invalid_arguments_and_error_exit_codes() -> Result<()> {
    let csv_body = build_synthetic_panel_csv(1, 5)?;
    let csv_path = unique_temp_path("invalid_arg_helper", "csv");
    fs::write(&csv_path, &csv_body)?;
    let csv_str = csv_path.to_string_lossy().into_owned();

    let bad_cases: Vec<Vec<&str>> = vec![
        vec!["unknown-subcommand"],
        vec!["demo", "unexpected_positional"],
        vec!["estimate"],
        vec!["estimate", "--input", &csv_str, "--mode", "invalid_mode"],
        vec![
            "estimate",
            "--input",
            "/nonexistent/does_not_exist_12345.csv",
        ],
        vec!["parity"],
        vec!["parity", "--input", "/nonexistent/does_not_exist_12345.csv"],
        vec!["bench"],
        vec!["bench", "--input", &csv_str, "--runs", "0"],
        vec!["merton", "--debt", "100"],
        vec![
            "merton",
            "--debt",
            "not_a_float",
            "--asset",
            "100",
            "--vol",
            "0.2",
        ],
        vec!["merton", "--debt", "100", "--asset", "-50", "--vol", "0.2"],
        vec!["merton", "--debt", "100", "--asset", "NaN", "--vol", "0.2"],
        vec!["stress", "--input", &csv_str, "--model", "invalid_model"],
        vec!["leland", "--asset", "100", "--vol", "0.2"], // missing --coupon or --optimize
    ];

    for case in &bad_cases {
        let out = run_cli(case)?;
        assert!(
            !out.status.success(),
            "expected non-zero exit for invalid args {case:?}, got success with stdout={}",
            stdout_str(&out)
        );
        let err = stderr_str(&out);
        assert!(
            err.contains("error:"),
            "expected `error:` on stderr for {case:?}, got `{err}`"
        );
    }

    remove_if_exists(&csv_path);
    Ok(())
}
