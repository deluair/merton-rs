//! Zero-dependency production command-line interface for `merton-rs`.
//!
//! Supports full structural credit risk estimation, cross-language parity suites,
//! cold/warm multi-threaded benchmarking, self-contained synthetic demo, and
//! direct single-model commands (`merton`, `kmv`, `black-cox`, `leland`, `leland-toft`, `stress`).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use merton_core::black_cox::{price_black_cox, BlackCoxParams, BlackCoxValuation};
use merton_core::error::MertonError;
use merton_core::io::{
    parse_edgar_debt_at_risk, parse_firm_month_panel, read_csv_file, read_firm_month_panel_fast,
    write_json_file, FlatPanelData, JsonWriter,
};
use merton_core::kmv::{
    compute_naive_dd, default_point, solve_kmv_panel_flat_parallel, solve_kmv_panel_parallel,
    solve_kmv_window, DriftEstimator, FirmSeries, FlatKmvPanel, KmvConfig, KmvObservation,
    NaiveDdInput, NaiveDdResult,
};
use merton_core::leland::{
    optimize_leland_capital, optimize_leland_toft_capital, price_leland, price_leland_toft,
    LelandCovenant, LelandOptimalCapital, LelandParams, LelandToftFirm, LelandToftParams,
    LelandToftValuation, LelandValuation,
};
use merton_core::math::{resolve_thread_count, sum_f64_4x, KahanSum, VarianceKind, WelfordStats};
use merton_core::merton::{
    price_merton, solve_merton_2x2, solve_merton_slices_with_workspace, MertonBatchWorkspace,
    MertonInverseInput, MertonInverseSolution, MertonParams, MertonSolverConfig,
};
use merton_core::rng::Xoshiro256StarStar;
use merton_core::stress::{
    run_stress_sweep, run_stress_sweep_flat, FirmStressProfile, FlatStressPortfolio,
    ScenarioSummary, StressModelKind, StressScenario, StressSweepConfig,
};

const USAGE: &str = "\
merton - Structural Credit Risk CLI (pure zero-dependency Rust)

USAGE:
    merton <COMMAND> [OPTIONS]

PRODUCTION WORKFLOW COMMANDS:
    estimate      Run structural credit estimator on CSV (--input <csv> [--output <json>] [--threads N] [--mode auto|merton|kmv|full|stress|edgar])
    parity        Run exact multi-model parity suite on CSV (--input <csv> [--output <json>] [--threads N])
    bench         Run cold + warm timing benchmark on CSV (--input <csv> [--runs 3] [--threads N] [--output <json>])
    demo          Run self-contained synthetic structural credit showcase ([--threads N] [--json])

DIRECT MODEL COMMANDS:
    merton        Merton (1974) forward pricing (--asset, --vol) or 2x2 inversion (--equity, --eq-vol)
    kmv           Bharath-Shumway (2008) / KMV panel solver from CSV (--input <file> --window <M>)
    black-cox     Black & Cox (1976) first-passage barrier pricing (--asset, --vol, --debt, --barrier)
    leland        Leland (1994) perpetual endogenous default (--asset, --vol, --rate, --coupon|--optimize)
    leland-toft   Leland & Toft (1996) rollover debt (--asset, --vol, --rate, --maturity, --coupon/--principal|--optimize)
    stress        Parallel multi-firm credit-cycle stress sweep (--input <csv> [--model merton|black-cox|leland])
    version       Print version information
    help          Show this help message
";

/// Minimal zero-dependency `--key value` and `--flag` option map.
struct Opts {
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

impl Opts {
    fn parse(args: &[String]) -> Result<Self, MertonError> {
        let mut kv = HashMap::new();
        let mut flags = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let tok = &args[i];
            if let Some(rest) = tok.strip_prefix("--") {
                if let Some((k, v)) = rest.split_once('=') {
                    kv.insert(k.to_string(), v.to_string());
                    i += 1;
                } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    kv.insert(rest.to_string(), args[i + 1].clone());
                    i += 2;
                } else {
                    flags.push(rest.to_string());
                    i += 1;
                }
            } else {
                return Err(MertonError::InvalidInput {
                    name: "cli_arg",
                    reason: format!("unexpected positional argument `{tok}`"),
                });
            }
        }
        Ok(Self { kv, flags })
    }

    fn has_flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    fn get_str(&self, name: &str) -> Option<&str> {
        self.kv.get(name).map(String::as_str)
    }

    fn req_str(&self, name: &'static str) -> Result<&str, MertonError> {
        self.get_str(name).ok_or_else(|| MertonError::InvalidInput {
            name,
            reason: format!("missing required option `--{name}`"),
        })
    }

    fn req_f64(&self, name: &'static str) -> Result<f64, MertonError> {
        let raw = self.req_str(name)?;
        raw.parse::<f64>().map_err(|_| MertonError::InvalidInput {
            name,
            reason: format!("invalid f64 for `--{name}`: `{raw}`"),
        })
    }

    fn opt_f64(&self, name: &'static str, default: f64) -> Result<f64, MertonError> {
        match self.get_str(name) {
            Some(raw) => raw.parse::<f64>().map_err(|_| MertonError::InvalidInput {
                name,
                reason: format!("invalid f64 for `--{name}`: `{raw}`"),
            }),
            None => Ok(default),
        }
    }

    fn opt_usize(&self, name: &'static str, default: usize) -> Result<usize, MertonError> {
        match self.get_str(name) {
            Some(raw) => raw.parse::<usize>().map_err(|_| MertonError::InvalidInput {
                name,
                reason: format!("invalid usize for `--{name}`: `{raw}`"),
            }),
            None => Ok(default),
        }
    }
}

/// Computes exact median of a non-empty `f64` slice in `O(n)` in place (zero heap allocation).
fn median_f64_in_place(buf: &mut [f64]) -> f64 {
    if buf.is_empty() {
        return f64::NAN;
    }
    let n = buf.len();
    let mid = n / 2;
    let (left, med_hi, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        *med_hi
    } else {
        let mut left_max = f64::NEG_INFINITY;
        for &v in left.iter() {
            if v.total_cmp(&left_max).is_gt() {
                left_max = v;
            }
        }
        0.5 * (left_max + *med_hi)
    }
}

/// Computes exact median of a non-empty `f64` slice in `O(n)` using a cloned scratch buffer.
fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut buf = values.to_vec();
    median_f64_in_place(&mut buf)
}

/// Reads the first non-empty header line of a CSV file to detect schema without loading all rows.
fn peek_csv_header(path: &Path) -> Result<String, MertonError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(MertonError::CsvParse {
                line: 1,
                message: "CSV input contains no header row".to_string(),
            });
        }
        let trimmed = line
            .trim_end_matches(&['\r', '\n'][..])
            .trim_start_matches('\u{feff}')
            .trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
}

fn is_edgar_debt_at_risk_header(header: &str) -> bool {
    header.contains("fiscal_year")
        && header.contains("median_interest_coverage")
        && header.contains("share_below_1_pct")
}

/// Builds a CSR `FlatKmvPanel` from `FlatPanelData` in `O(N)` (preserving chronological order per firm),
/// returning the flat panel alongside `orig_row_map[flat_idx] -> original_csv_row_idx`.
fn build_flat_kmv_panel(data: &FlatPanelData) -> (FlatKmvPanel, Vec<usize>) {
    let n_firms = data.firm_names.len();
    let n_rows = data.len();
    let mut counts = vec![0usize; n_firms];
    for &fi in &data.firm_idx {
        counts[fi] += 1;
    }
    let mut firm_offsets = vec![0usize; n_firms + 1];
    for f in 0..n_firms {
        firm_offsets[f + 1] = firm_offsets[f] + counts[f];
    }

    let mut cursor = firm_offsets[..n_firms].to_vec();
    let mut equity = vec![0.0; n_rows];
    let mut debt_face = vec![0.0; n_rows];
    let mut risk_free_rate = vec![0.0; n_rows];
    let mut payout_yield = vec![0.0; n_rows];
    let mut orig_row_map = vec![0usize; n_rows];

    for i in 0..n_rows {
        let f = data.firm_idx[i];
        let pos = cursor[f];
        cursor[f] += 1;
        equity[pos] = data.equity[i];
        debt_face[pos] = data.debt_face[i];
        risk_free_rate[pos] = data.risk_free_rate[i];
        payout_yield[pos] = data.payout_yield[i];
        orig_row_map[pos] = i;
    }

    (
        FlatKmvPanel {
            firm_ids: data.firm_names.clone(),
            firm_offsets,
            equity,
            debt_face,
            risk_free_rate,
            payout_yield,
        },
        orig_row_map,
    )
}

/// Standard 3-scenario credit-cycle stress grid.
fn default_stress_scenarios() -> Vec<StressScenario> {
    vec![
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
            name: "moderate_recession".to_string(),
            log_asset_shock: -0.20,
            vol_multiplier: 1.4,
            rate_shift: -0.01,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.05,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
        StressScenario {
            name: "severe_crisis".to_string(),
            log_asset_shock: -0.40,
            vol_multiplier: 2.0,
            rate_shift: -0.02,
            payout_shift: 0.0,
            bankruptcy_cost_shift: 0.10,
            tax_rate_shift: 0.0,
            barrier_multiplier: 1.0,
        },
    ]
}

/// Aggregated cross-sectional estimates produced by `estimate` and `bench`.
struct EstimateSummary {
    mode: &'static str,
    n_rows: usize,
    n_firms: usize,
    n_estimated: usize,
    threads_used: usize,
    mean_asset_value: f64,
    median_asset_value: f64,
    mean_asset_vol: f64,
    median_asset_vol: f64,
    mean_dd_q: f64,
    mean_dd_p: f64,
    median_dd_p: f64,
    mean_edf_p: f64,
    debt_weighted_edf: f64,
    mean_credit_spread_bps: f64,
    debt_weighted_spread_bps: f64,
    mean_lgd_q: f64,
    debt_at_risk_dd_share: f64,
    max_newton_residual: f64,
    mean_iterations: f64,
    mean_naive_dd: Option<f64>,
    mean_se_asset_vol: Option<f64>,
    mean_se_dd: Option<f64>,
    mean_black_cox_pd_hit_q: Option<f64>,
    mean_black_cox_spread_bps: Option<f64>,
    mean_leland_vb: Option<f64>,
    mean_leland_opt_leverage: Option<f64>,
    stress_summaries: Vec<ScenarioSummary>,
    sample_rows: Vec<SampleEstimateRow>,
}

struct SampleEstimateRow {
    firm_id: String,
    period: String,
    asset_value: f64,
    asset_vol: f64,
    dd_p: f64,
    edf_p: f64,
    credit_spread_bps: f64,
    iterations: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EstimateMode {
    Auto,
    Merton,
    Kmv,
    Full,
    Stress,
    Edgar,
}

impl EstimateMode {
    fn parse(s: &str) -> Result<Self, MertonError> {
        match s {
            "auto" => Ok(Self::Auto),
            "merton" => Ok(Self::Merton),
            "kmv" => Ok(Self::Kmv),
            "full" => Ok(Self::Full),
            "stress" => Ok(Self::Stress),
            "edgar" => Ok(Self::Edgar),
            other => Err(MertonError::InvalidInput {
                name: "mode",
                reason: format!(
                    "unknown mode `{other}`; expected auto|merton|kmv|full|stress|edgar"
                ),
            }),
        }
    }
}

/// Core compute engine shared by `estimate` and `bench` on an already-parsed `FlatPanelData`,
/// reusing `merton_ws` to eliminate repeated large heap allocations and page faults.
#[allow(clippy::too_many_arguments)]
fn compute_panel_estimate_with_ws(
    data: &FlatPanelData,
    mode: EstimateMode,
    threads: usize,
    window: usize,
    ppy: f64,
    horizon: f64,
    ltd_weight: f64,
    collect_samples: bool,
    merton_ws: &mut MertonBatchWorkspace,
) -> Result<EstimateSummary, MertonError> {
    let n_rows = data.len();
    let n_firms = data.firm_names.len();
    if n_rows == 0 {
        return Err(MertonError::InvalidInput {
            name: "input",
            reason: "CSV dataset contains zero data rows".to_string(),
        });
    }

    let resolved_mode = match mode {
        EstimateMode::Auto => {
            if !data.equity.is_empty() && data.equity_vol_present_count == n_rows {
                EstimateMode::Merton
            } else if !data.equity.is_empty() {
                EstimateMode::Kmv
            } else {
                EstimateMode::Stress
            }
        }
        other => other,
    };

    match resolved_mode {
        EstimateMode::Merton | EstimateMode::Full => {
            let threads_used = resolve_thread_count(threads, n_rows);
            let solver_cfg = MertonSolverConfig {
                residual_tol: 1e-13,
                step_tol: 1e-13,
                max_iter: 64,
                cond_fallback_threshold: 1e12,
            };
            solve_merton_slices_with_workspace(
                &data.equity,
                &data.equity_vol,
                &data.debt_face,
                &data.maturity,
                &data.risk_free_rate,
                &data.payout_yield,
                &data.asset_drift,
                &solver_cfg,
                threads,
                merton_ws,
            )?;
            let out = &mut merton_ws.output;

            let nf = n_rows as f64;
            // Capture sample rows before in-place median selection mutates output columns.
            let mut sample_rows = Vec::new();
            if collect_samples {
                let cap = n_rows.min(20);
                sample_rows.reserve(cap);
                for i in 0..cap {
                    sample_rows.push(SampleEstimateRow {
                        firm_id: data.firm_names[data.firm_idx[i]].clone(),
                        period: data
                            .periods
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| i.to_string()),
                        asset_value: out.asset_value[i],
                        asset_vol: out.asset_vol[i],
                        dd_p: out.dd_p[i],
                        edf_p: out.edf_p[i],
                        credit_spread_bps: out.credit_spread[i] * 10_000.0,
                        iterations: out.iterations[i],
                    });
                }
            }

            // Parallel fused KahanSum reductions + deterministic merge in fixed chunk order.
            struct MertonReduceAcc {
                sum_v: KahanSum,
                sum_sa: KahanSum,
                sum_dd_q: KahanSum,
                sum_dd_p: KahanSum,
                sum_edf_p: KahanSum,
                sum_sp: KahanSum,
                sum_lgd: KahanSum,
                total_f: KahanSum,
                dw_edf: KahanSum,
                dw_sp: KahanSum,
                dar_dd: KahanSum,
                max_res: f64,
                sum_it: usize,
            }
            let red_workers = resolve_thread_count(threads, n_rows);
            let red_chunk = n_rows.div_ceil(red_workers);
            let red_parts: Vec<Result<MertonReduceAcc, MertonError>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(red_workers);
                for w in 0..red_workers {
                    let start = w * red_chunk;
                    if start >= n_rows {
                        break;
                    }
                    let end = (start + red_chunk).min(n_rows);
                    let av = &out.asset_value[start..end];
                    let sa = &out.asset_vol[start..end];
                    let ddq = &out.dd_q[start..end];
                    let ddp = &out.dd_p[start..end];
                    let edf = &out.edf_p[start..end];
                    let sp = &out.credit_spread[start..end];
                    let lgd = &out.lgd_q[start..end];
                    let df = &data.debt_face[start..end];
                    let res = &out.residual_norm[start..end];
                    let it = &out.iterations[start..end];
                    handles.push(scope.spawn(move || {
                        let mut acc = MertonReduceAcc {
                            sum_v: KahanSum::new(),
                            sum_sa: KahanSum::new(),
                            sum_dd_q: KahanSum::new(),
                            sum_dd_p: KahanSum::new(),
                            sum_edf_p: KahanSum::new(),
                            sum_sp: KahanSum::new(),
                            sum_lgd: KahanSum::new(),
                            total_f: KahanSum::new(),
                            dw_edf: KahanSum::new(),
                            dw_sp: KahanSum::new(),
                            dar_dd: KahanSum::new(),
                            max_res: 0.0,
                            sum_it: 0,
                        };
                        for i in 0..(end - start) {
                            let f = df[i];
                            let d = ddp[i];
                            let e = edf[i];
                            let s = sp[i];
                            acc.sum_v.add(av[i]);
                            acc.sum_sa.add(sa[i]);
                            acc.sum_dd_q.add(ddq[i]);
                            acc.sum_dd_p.add(d);
                            acc.sum_edf_p.add(e);
                            acc.sum_sp.add(s);
                            acc.sum_lgd.add(lgd[i]);
                            acc.total_f.add(f);
                            acc.dw_edf.add(f * e);
                            acc.dw_sp.add(f * s);
                            if d < 1.0 {
                                acc.dar_dd.add(f);
                            }
                            let rn = res[i];
                            if rn > acc.max_res {
                                acc.max_res = rn;
                            }
                            acc.sum_it += it[i];
                        }
                        acc
                    }));
                }
                let mut joined = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok(acc) => joined.push(Ok(acc)),
                        Err(_) => joined.push(Err(MertonError::Io {
                            message: "worker panicked in merton reduction".to_string(),
                        })),
                    }
                }
                joined
            });

            let mut sum_v = KahanSum::new();
            let mut sum_sa = KahanSum::new();
            let mut sum_dd_q = KahanSum::new();
            let mut sum_dd_p = KahanSum::new();
            let mut sum_edf_p = KahanSum::new();
            let mut sum_sp = KahanSum::new();
            let mut sum_lgd = KahanSum::new();
            let mut total_f = KahanSum::new();
            let mut dw_edf = KahanSum::new();
            let mut dw_sp = KahanSum::new();
            let mut dar_dd = KahanSum::new();
            let mut max_res = 0.0f64;
            let mut sum_it = 0usize;
            for pr in red_parts {
                let p = pr?;
                sum_v.merge(p.sum_v);
                sum_sa.merge(p.sum_sa);
                sum_dd_q.merge(p.sum_dd_q);
                sum_dd_p.merge(p.sum_dd_p);
                sum_edf_p.merge(p.sum_edf_p);
                sum_sp.merge(p.sum_sp);
                sum_lgd.merge(p.sum_lgd);
                total_f.merge(p.total_f);
                dw_edf.merge(p.dw_edf);
                dw_sp.merge(p.dw_sp);
                dar_dd.merge(p.dar_dd);
                if p.max_res > max_res {
                    max_res = p.max_res;
                }
                sum_it += p.sum_it;
            }

            let mean_v = sum_v.total() / nf;
            let mean_sa = sum_sa.total() / nf;
            let mean_dd_q = sum_dd_q.total() / nf;
            let mean_dd_p = sum_dd_p.total() / nf;
            let mean_edf_p = sum_edf_p.total() / nf;
            let mean_sp_bps = (sum_sp.total() / nf) * 10_000.0;
            let mean_lgd = sum_lgd.total() / nf;
            let tot_f = total_f.total();
            let (bc_hit, bc_sp, lel_vb, lel_lev, stress_summaries) =
                if resolved_mode == EstimateMode::Full {
                    struct FullEstimatePartial {
                        hit: KahanSum,
                        spread: KahanSum,
                        vb: KahanSum,
                        lev: KahanSum,
                        count: usize,
                    }
                    let workers = resolve_thread_count(threads, n_rows);
                    let chunk_size = n_rows.div_ceil(workers);
                    let partials: Vec<Result<FullEstimatePartial, MertonError>> =
                        thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(workers);
                            for w in 0..workers {
                                let start = w * chunk_size;
                                if start >= n_rows {
                                    break;
                                }
                                let end = (start + chunk_size).min(n_rows);
                                let v_ref = &out.asset_value[start..end];
                                let s_ref = &out.asset_vol[start..end];
                                let f_ref = &data.debt_face[start..end];
                                let t_ref = &data.maturity[start..end];
                                let r_ref = &data.risk_free_rate[start..end];
                                let d_ref = &data.payout_yield[start..end];
                                let bar_ref = if data.barrier.len() == n_rows {
                                    Some(&data.barrier[start..end])
                                } else {
                                    None
                                };
                                let gam_ref = if data.barrier_growth.len() == n_rows {
                                    Some(&data.barrier_growth[start..end])
                                } else {
                                    None
                                };
                                let tau_ref = if data.tax_rate.len() == n_rows {
                                    Some(&data.tax_rate[start..end])
                                } else {
                                    None
                                };
                                let alp_ref = if data.bankruptcy_cost.len() == n_rows {
                                    Some(&data.bankruptcy_cost[start..end])
                                } else {
                                    None
                                };
                                handles.push(scope.spawn(move || {
                                    let mut s_hit = KahanSum::new();
                                    let mut s_sp = KahanSum::new();
                                    let mut s_vb = KahanSum::new();
                                    let mut s_lev = KahanSum::new();
                                    let mut n_ok = 0usize;
                                    for j in 0..(end - start) {
                                        let v = v_ref[j];
                                        let sig = s_ref[j];
                                        let f = f_ref[j];
                                        let t = t_ref[j];
                                        let r = r_ref[j];
                                        let delta = d_ref[j];
                                        let k = bar_ref.map_or(0.75 * f, |b| b[j]);
                                        let gamma = gam_ref.map_or(0.0, |g| g[j]);
                                        let tau = tau_ref.map_or(0.21, |x| x[j]);
                                        let alpha = alp_ref.map_or(0.35, |x| x[j]);
                                        let bc = price_black_cox(&BlackCoxParams {
                                            asset_value: v,
                                            asset_vol: sig,
                                            debt_face: f,
                                            barrier: k,
                                            barrier_growth: gamma,
                                            maturity: t,
                                            risk_free_rate: r,
                                            payout_yield: delta,
                                            bankruptcy_cost: alpha,
                                            asset_drift: None,
                                        })?;
                                        s_hit.add(bc.pd_hit_q);
                                        if bc.credit_spread.is_finite() {
                                            s_sp.add(bc.credit_spread);
                                        }
                                        if r > 0.0 {
                                            let opt = optimize_leland_capital(
                                                v,
                                                sig,
                                                r,
                                                delta,
                                                tau,
                                                alpha,
                                                LelandCovenant::Unprotected,
                                            )?;
                                            s_vb.add(opt.default_boundary);
                                            s_lev.add(opt.optimal_leverage);
                                            n_ok += 1;
                                        }
                                    }
                                    Ok(FullEstimatePartial {
                                        hit: s_hit,
                                        spread: s_sp,
                                        vb: s_vb,
                                        lev: s_lev,
                                        count: n_ok,
                                    })
                                }));
                            }
                            let mut res = Vec::with_capacity(handles.len());
                            for h in handles {
                                match h.join() {
                                    Ok(r) => res.push(r),
                                    Err(_) => res.push(Err(MertonError::Io {
                                        message: "worker panicked in full estimate".to_string(),
                                    })),
                                }
                            }
                            res
                        });
                    let mut m_hit = KahanSum::new();
                    let mut m_sp = KahanSum::new();
                    let mut m_vb = KahanSum::new();
                    let mut m_lev = KahanSum::new();
                    let mut m_ok = 0usize;
                    for p in partials {
                        let part = p?;
                        m_hit.merge(part.hit);
                        m_sp.merge(part.spread);
                        m_vb.merge(part.vb);
                        m_lev.merge(part.lev);
                        m_ok += part.count;
                    }

                    let mut flat_port = FlatStressPortfolio::with_capacity(n_rows);
                    for i in 0..n_rows {
                        let f = data.debt_face[i];
                        let r = data.risk_free_rate[i];
                        flat_port.asset_value.push(out.asset_value[i]);
                        flat_port.asset_vol.push(out.asset_vol[i]);
                        flat_port.debt_face.push(f);
                        flat_port.maturity.push(data.maturity[i]);
                        flat_port.risk_free_rate.push(r);
                        flat_port.payout_yield.push(data.payout_yield[i]);
                        flat_port
                            .asset_drift
                            .push(if data.asset_drift.len() == n_rows {
                                data.asset_drift[i]
                            } else {
                                r + 0.04
                            });
                        flat_port.cycle_beta.push(1.0);
                        flat_port
                            .barrier_to_face
                            .push(if data.barrier.len() == n_rows {
                                (data.barrier[i] / f).max(1e-4)
                            } else {
                                0.75
                            });
                        flat_port
                            .barrier_growth
                            .push(if data.barrier_growth.len() == n_rows {
                                data.barrier_growth[i]
                            } else {
                                0.0
                            });
                        flat_port.coupon.push(if data.coupon.len() == n_rows {
                            data.coupon[i]
                        } else {
                            f * (r + 0.02).max(0.03)
                        });
                        flat_port.tax_rate.push(if data.tax_rate.len() == n_rows {
                            data.tax_rate[i]
                        } else {
                            0.21
                        });
                        flat_port
                            .bankruptcy_cost
                            .push(if data.bankruptcy_cost.len() == n_rows {
                                data.bankruptcy_cost[i]
                            } else {
                                0.35
                            });
                    }
                    let stress = run_stress_sweep_flat(
                        &flat_port,
                        &default_stress_scenarios(),
                        &StressSweepConfig {
                            model: StressModelKind::Merton,
                            num_threads: threads,
                            ..StressSweepConfig::default()
                        },
                    )?;

                    (
                        Some(m_hit.total() / nf),
                        Some((m_sp.total() / nf) * 10_000.0),
                        if m_ok > 0 {
                            Some(m_vb.total() / (m_ok as f64))
                        } else {
                            None
                        },
                        if m_ok > 0 {
                            Some(m_lev.total() / (m_ok as f64))
                        } else {
                            None
                        },
                        stress,
                    )
                } else {
                    (None, None, None, None, Vec::new())
                };

            let (med_v, med_sa, med_dd_p) = if n_rows >= 4096 && threads_used >= 2 {
                let av_mut = &mut out.asset_value;
                let sa_mut = &mut out.asset_vol;
                let ddp_mut = &mut out.dd_p;
                let (rv, rsa, m_dd) = thread::scope(|scope| {
                    let h_v = scope.spawn(move || median_f64_in_place(av_mut));
                    let h_sa = scope.spawn(move || median_f64_in_place(sa_mut));
                    let m_dd = median_f64_in_place(ddp_mut);
                    (h_v.join(), h_sa.join(), m_dd)
                });
                let m_v = rv.map_err(|_| MertonError::Io {
                    message: "worker panicked in asset_value median".to_string(),
                })?;
                let m_sa = rsa.map_err(|_| MertonError::Io {
                    message: "worker panicked in asset_vol median".to_string(),
                })?;
                (m_v, m_sa, m_dd)
            } else {
                (
                    median_f64_in_place(&mut out.asset_value),
                    median_f64_in_place(&mut out.asset_vol),
                    median_f64_in_place(&mut out.dd_p),
                )
            };

            Ok(EstimateSummary {
                mode: if resolved_mode == EstimateMode::Full {
                    "full_structural"
                } else {
                    "merton_2x2"
                },
                n_rows,
                n_firms,
                n_estimated: n_rows,
                threads_used,
                mean_asset_value: mean_v,
                median_asset_value: med_v,
                mean_asset_vol: mean_sa,
                median_asset_vol: med_sa,
                mean_dd_q,
                mean_dd_p,
                median_dd_p: med_dd_p,
                mean_edf_p,
                debt_weighted_edf: dw_edf.total() / tot_f,
                mean_credit_spread_bps: mean_sp_bps,
                debt_weighted_spread_bps: (dw_sp.total() / tot_f) * 10_000.0,
                mean_lgd_q: mean_lgd,
                debt_at_risk_dd_share: dar_dd.total() / tot_f,
                max_newton_residual: max_res,
                mean_iterations: (sum_it as f64) / nf,
                mean_naive_dd: None,
                mean_se_asset_vol: None,
                mean_se_dd: None,
                mean_black_cox_pd_hit_q: bc_hit,
                mean_black_cox_spread_bps: bc_sp,
                mean_leland_vb: lel_vb,
                mean_leland_opt_leverage: lel_lev,
                stress_summaries,
                sample_rows,
            })
        }
        EstimateMode::Kmv => {
            let (panel, orig_row_map) = build_flat_kmv_panel(data);
            let cfg = KmvConfig {
                periods_per_year: ppy,
                horizon,
                ltd_weight,
                ..KmvConfig::default()
            };
            let threads_used = resolve_thread_count(threads, panel.num_firms());
            let out = solve_kmv_panel_flat_parallel(&panel, window, &cfg, threads)?;
            let n_est = out.len();
            if n_est == 0 {
                return Err(MertonError::InvalidInput {
                    name: "window",
                    reason: format!(
                        "no firm has at least {window} observations (n_firms={n_firms}, n_rows={n_rows})"
                    ),
                });
            }
            let nf = n_est as f64;
            let mean_v = sum_f64_4x(&out.asset_value) / nf;
            let med_v = median_f64(&out.asset_value);
            let mean_sa = sum_f64_4x(&out.asset_vol) / nf;
            let med_sa = median_f64(&out.asset_vol);
            let mean_dd_q = sum_f64_4x(&out.dd_q) / nf;
            let mean_dd_p = sum_f64_4x(&out.dd_p) / nf;
            let med_dd_p = median_f64(&out.dd_p);
            let mean_edf_p = sum_f64_4x(&out.edf_p) / nf;
            let mean_naive_dd = sum_f64_4x(&out.naive_dd) / nf;
            let mean_se_vol = sum_f64_4x(&out.se_asset_vol) / nf;
            let mean_se_dd = sum_f64_4x(&out.se_dd) / nf;

            let mut total_f = KahanSum::new();
            let mut dw_edf = KahanSum::new();
            let mut dar_dd = KahanSum::new();
            let mut sum_it = 0usize;
            for i in 0..n_est {
                let f = panel.debt_face[out.obs_index[i]];
                total_f.add(f);
                dw_edf.add(f * out.edf_p[i]);
                if out.dd_p[i] < 1.0 {
                    dar_dd.add(f);
                }
                sum_it += out.iterations[i];
            }
            let tot_f = total_f.total();

            let mut sample_rows = Vec::new();
            if collect_samples {
                let cap = n_est.min(20);
                sample_rows.reserve(cap);
                for i in 0..cap {
                    let f_idx = out.firm_index[i];
                    let o_idx = out.obs_index[i];
                    let src_row = orig_row_map.get(o_idx).copied().unwrap_or(o_idx);
                    sample_rows.push(SampleEstimateRow {
                        firm_id: panel.firm_ids[f_idx].clone(),
                        period: data
                            .periods
                            .get(src_row)
                            .cloned()
                            .unwrap_or_else(|| src_row.to_string()),
                        asset_value: out.asset_value[i],
                        asset_vol: out.asset_vol[i],
                        dd_p: out.dd_p[i],
                        edf_p: out.edf_p[i],
                        credit_spread_bps: 0.0,
                        iterations: out.iterations[i],
                    });
                }
            }

            Ok(EstimateSummary {
                mode: "kmv_panel",
                n_rows,
                n_firms,
                n_estimated: n_est,
                threads_used,
                mean_asset_value: mean_v,
                median_asset_value: med_v,
                mean_asset_vol: mean_sa,
                median_asset_vol: med_sa,
                mean_dd_q,
                mean_dd_p,
                median_dd_p: med_dd_p,
                mean_edf_p,
                debt_weighted_edf: dw_edf.total() / tot_f,
                mean_credit_spread_bps: 0.0,
                debt_weighted_spread_bps: 0.0,
                mean_lgd_q: 0.0,
                debt_at_risk_dd_share: dar_dd.total() / tot_f,
                max_newton_residual: cfg.tol,
                mean_iterations: (sum_it as f64) / nf,
                mean_naive_dd: Some(mean_naive_dd),
                mean_se_asset_vol: Some(mean_se_vol),
                mean_se_dd: Some(mean_se_dd),
                mean_black_cox_pd_hit_q: None,
                mean_black_cox_spread_bps: None,
                mean_leland_vb: None,
                mean_leland_opt_leverage: None,
                stress_summaries: Vec::new(),
                sample_rows,
            })
        }
        EstimateMode::Stress => {
            let mut flat_port = FlatStressPortfolio::with_capacity(n_rows);
            for i in 0..n_rows {
                let f = data.debt_face[i];
                let r = data.risk_free_rate[i];
                let (v, sa) = if data.asset_value.len() == n_rows && data.asset_vol.len() == n_rows
                {
                    (data.asset_value[i], data.asset_vol[i])
                } else {
                    let e = data.equity[i];
                    let v_approx = e + f;
                    let se = if data.equity_vol[i].is_finite() && data.equity_vol[i] > 0.0 {
                        data.equity_vol[i]
                    } else {
                        0.35
                    };
                    (v_approx, (se * e / v_approx).max(0.05))
                };
                flat_port.asset_value.push(v);
                flat_port.asset_vol.push(sa);
                flat_port.debt_face.push(f);
                flat_port.maturity.push(data.maturity[i]);
                flat_port.risk_free_rate.push(r);
                flat_port.payout_yield.push(data.payout_yield[i]);
                flat_port
                    .asset_drift
                    .push(if data.asset_drift.len() == n_rows {
                        data.asset_drift[i]
                    } else {
                        r + 0.04
                    });
                flat_port.cycle_beta.push(1.0);
                flat_port
                    .barrier_to_face
                    .push(if data.barrier.len() == n_rows {
                        (data.barrier[i] / f).max(1e-4)
                    } else {
                        0.75
                    });
                flat_port
                    .barrier_growth
                    .push(if data.barrier_growth.len() == n_rows {
                        data.barrier_growth[i]
                    } else {
                        0.0
                    });
                flat_port.coupon.push(if data.coupon.len() == n_rows {
                    data.coupon[i]
                } else {
                    f * (r + 0.02).max(0.03)
                });
                flat_port.tax_rate.push(if data.tax_rate.len() == n_rows {
                    data.tax_rate[i]
                } else {
                    0.21
                });
                flat_port
                    .bankruptcy_cost
                    .push(if data.bankruptcy_cost.len() == n_rows {
                        data.bankruptcy_cost[i]
                    } else {
                        0.35
                    });
            }
            let threads_used = resolve_thread_count(threads, n_rows);
            let stress = run_stress_sweep_flat(
                &flat_port,
                &default_stress_scenarios(),
                &StressSweepConfig {
                    model: StressModelKind::Merton,
                    num_threads: threads,
                    ..StressSweepConfig::default()
                },
            )?;
            let base = &stress[0];
            let nf = n_rows as f64;
            let mean_v = sum_f64_4x(&flat_port.asset_value) / nf;
            let med_v = median_f64(&flat_port.asset_value);
            let mean_sa = sum_f64_4x(&flat_port.asset_vol) / nf;
            let med_sa = median_f64(&flat_port.asset_vol);
            Ok(EstimateSummary {
                mode: "stress_sweep",
                n_rows,
                n_firms,
                n_estimated: n_rows,
                threads_used,
                mean_asset_value: mean_v,
                median_asset_value: med_v,
                mean_asset_vol: mean_sa,
                median_asset_vol: med_sa,
                mean_dd_q: base.mean_dd,
                mean_dd_p: base.mean_dd,
                median_dd_p: base.median_dd,
                mean_edf_p: base.mean_edf,
                debt_weighted_edf: base.debt_weighted_edf,
                mean_credit_spread_bps: base.debt_weighted_spread * 10_000.0,
                debt_weighted_spread_bps: base.debt_weighted_spread * 10_000.0,
                mean_lgd_q: 0.0,
                debt_at_risk_dd_share: base.debt_at_risk_dd_share,
                max_newton_residual: 0.0,
                mean_iterations: 0.0,
                mean_naive_dd: None,
                mean_se_asset_vol: None,
                mean_se_dd: None,
                mean_black_cox_pd_hit_q: None,
                mean_black_cox_spread_bps: None,
                mean_leland_vb: None,
                mean_leland_opt_leverage: None,
                stress_summaries: stress,
                sample_rows: Vec::new(),
            })
        }
        EstimateMode::Auto | EstimateMode::Edgar => Err(MertonError::InvalidInput {
            name: "mode",
            reason: "EDGAR mode requires SEC EDGAR corporate_debt_at_risk CSV schema".to_string(),
        }),
    }
}

fn write_estimate_summary_fields(jw: &mut JsonWriter, est: &EstimateSummary) {
    jw.begin_object_field("estimates")
        .field_f64_clean("mean_asset_value", est.mean_asset_value)
        .field_f64_clean("median_asset_value", est.median_asset_value)
        .field_f64_clean("mean_asset_vol", est.mean_asset_vol)
        .field_f64_clean("median_asset_vol", est.median_asset_vol)
        .field_f64_clean("mean_dd_q", est.mean_dd_q)
        .field_f64_clean("mean_dd_p", est.mean_dd_p)
        .field_f64_clean("median_dd_p", est.median_dd_p)
        .field_f64_clean("mean_edf_p", est.mean_edf_p)
        .field_f64_clean("debt_weighted_edf", est.debt_weighted_edf)
        .field_f64_clean("mean_credit_spread_bps", est.mean_credit_spread_bps)
        .field_f64_clean("debt_weighted_spread_bps", est.debt_weighted_spread_bps)
        .field_f64_clean("mean_lgd_q", est.mean_lgd_q)
        .field_f64_clean("debt_at_risk_dd_share", est.debt_at_risk_dd_share)
        .field_f64("max_newton_residual", est.max_newton_residual)
        .field_f64_clean("mean_iterations", est.mean_iterations);
    if let Some(v) = est.mean_naive_dd {
        jw.field_f64_clean("mean_naive_dd", v);
    }
    if let Some(v) = est.mean_se_asset_vol {
        jw.field_f64_clean("mean_se_asset_vol", v);
    }
    if let Some(v) = est.mean_se_dd {
        jw.field_f64_clean("mean_se_dd", v);
    }
    if let Some(v) = est.mean_black_cox_pd_hit_q {
        jw.field_f64_clean("mean_black_cox_pd_hit_q", v);
    }
    if let Some(v) = est.mean_black_cox_spread_bps {
        jw.field_f64_clean("mean_black_cox_spread_bps", v);
    }
    if let Some(v) = est.mean_leland_vb {
        jw.field_f64_clean("mean_leland_vb", v);
    }
    if let Some(v) = est.mean_leland_opt_leverage {
        jw.field_f64_clean("mean_leland_optimal_leverage", v);
    }
    jw.end_object();
}

/// Runs SEC EDGAR `corporate_debt_at_risk_real.csv` empirical structural credit calibration.
fn run_edgar_estimate(
    input_path: &Path,
    output_path: Option<&str>,
    threads: usize,
) -> Result<(), MertonError> {
    let t_total = Instant::now();
    let t_io = Instant::now();
    let table = read_csv_file(input_path)?;
    let records = parse_edgar_debt_at_risk(&table)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1e3;

    let t_comp = Instant::now();
    let mut sum_dd = KahanSum::new();
    let mut sum_edf = KahanSum::new();
    let mut sum_sp = KahanSum::new();
    let mut sum_vb = KahanSum::new();
    let mut sum_opt_lev = KahanSum::new();

    struct EdgarRowOut {
        fiscal_year: u32,
        eligible_filers: u64,
        covered_filers: u64,
        median_icr: f64,
        share_below_1_pct: f64,
        implied_dd: f64,
        implied_edf: f64,
        merton_spread_bps: f64,
        black_cox_pd_hit_q: f64,
        leland_opt_leverage: f64,
        leland_vb: f64,
    }

    let mut rows_out = Vec::with_capacity(records.len());
    for rec in &records {
        // Map observed ICR & distress fraction to a representative firm (F = 100, r = 0.04, T = 5Y)
        let f = 100.0;
        let r = 0.04;
        let coupon = f * (r + 0.015);
        let sigma = (0.20 + 0.004 * rec.share_below_1_pct).clamp(0.18, 0.55);
        // Asset buffer implied by interest coverage ratio (floored above distress for finite valuation)
        let icr_pos = rec.median_interest_coverage.max(0.5);
        let v_rep = f * (1.05 + 0.25 * icr_pos);

        let m = price_merton(&MertonParams {
            asset_value: v_rep,
            asset_vol: sigma,
            debt_face: f,
            maturity: 1.0,
            risk_free_rate: r,
            payout_yield: 0.01,
            asset_drift: Some(r + 0.04),
        })?;
        let bc = price_black_cox(&BlackCoxParams {
            asset_value: v_rep,
            asset_vol: sigma,
            debt_face: f,
            barrier: 0.75 * f,
            barrier_growth: 0.0,
            maturity: 5.0,
            risk_free_rate: r,
            payout_yield: 0.01,
            bankruptcy_cost: 0.35,
            asset_drift: Some(r + 0.04),
        })?;
        let lel = optimize_leland_capital(
            v_rep,
            sigma,
            r,
            0.01,
            0.21,
            0.35,
            LelandCovenant::Unprotected,
        )?;
        let _ = coupon;

        sum_dd.add(m.dd_p);
        sum_edf.add(m.edf_p);
        sum_sp.add(m.credit_spread * 10_000.0);
        sum_vb.add(lel.default_boundary);
        sum_opt_lev.add(lel.optimal_leverage);

        rows_out.push(EdgarRowOut {
            fiscal_year: rec.fiscal_year,
            eligible_filers: rec.eligible_filers,
            covered_filers: rec.covered_filers,
            median_icr: rec.median_interest_coverage,
            share_below_1_pct: rec.share_below_1_pct,
            implied_dd: m.dd_p,
            implied_edf: m.edf_p,
            merton_spread_bps: m.credit_spread * 10_000.0,
            black_cox_pd_hit_q: bc.pd_hit_q,
            leland_opt_leverage: lel.optimal_leverage,
            leland_vb: lel.default_boundary,
        });
    }
    let compute_ms = t_comp.elapsed().as_secs_f64() * 1e3;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let n = rows_out.len().max(1) as f64;

    let mut jw = JsonWriter::pretty();
    jw.begin_object()
        .field_str("command", "estimate")
        .field_str("mode", "edgar_corporate_debt_at_risk")
        .field_str("input", &input_path.display().to_string())
        .field_usize("threads", resolve_thread_count(threads, rows_out.len()))
        .field_usize("n_rows", rows_out.len())
        .field_f64_clean("io_ms", io_ms)
        .field_f64_clean("compute_ms", compute_ms)
        .field_f64_clean("elapsed_ms", elapsed_ms)
        .begin_object_field("estimates")
        .field_f64_clean("mean_implied_dd_p", sum_dd.total() / n)
        .field_f64_clean("mean_implied_edf_p", sum_edf.total() / n)
        .field_f64_clean("mean_merton_spread_bps", sum_sp.total() / n)
        .field_f64_clean("mean_leland_vb", sum_vb.total() / n)
        .field_f64_clean("mean_leland_optimal_leverage", sum_opt_lev.total() / n)
        .end_object()
        .begin_array_field("annual_cohorts");

    for r in &rows_out {
        jw.begin_object()
            .field_u64("fiscal_year", u64::from(r.fiscal_year))
            .field_u64("eligible_filers", r.eligible_filers)
            .field_u64("covered_filers", r.covered_filers)
            .field_f64_clean("median_interest_coverage", r.median_icr)
            .field_f64_clean("share_below_1_pct", r.share_below_1_pct)
            .field_f64_clean("implied_dd_p", r.implied_dd)
            .field_f64_clean("implied_edf_p", r.implied_edf)
            .field_f64_clean("merton_spread_bps", r.merton_spread_bps)
            .field_f64_clean("black_cox_pd_hit_q", r.black_cox_pd_hit_q)
            .field_f64_clean("leland_optimal_leverage", r.leland_opt_leverage)
            .field_f64_clean("leland_default_boundary", r.leland_vb)
            .end_object();
    }
    jw.end_array().end_object();

    let json = jw.into_string();
    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    println!("{json}");
    Ok(())
}

/// `estimate --input <csv> [--output <json>] [--threads N] [--mode auto|merton|kmv|full|stress|edgar]`
fn cmd_estimate(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let input_str = opts.req_str("input")?;
    let input_path = Path::new(input_str);
    let output_path = opts.get_str("output");
    let threads = opts.opt_usize("threads", 0)?;
    let window = opts.opt_usize("window", 12)?;
    let ppy = opts.opt_f64("ppy", 12.0)?;
    let horizon = opts.opt_f64("horizon", 1.0)?;
    let ltd_weight = opts.opt_f64("ltd-weight", 0.5)?;
    let mode = EstimateMode::parse(opts.get_str("mode").unwrap_or("auto"))?;

    let header = peek_csv_header(input_path)?;
    if mode == EstimateMode::Edgar
        || (mode == EstimateMode::Auto && is_edgar_debt_at_risk_header(&header))
    {
        return run_edgar_estimate(input_path, output_path, threads);
    }

    let t_total = Instant::now();
    let t_io = Instant::now();
    let data = read_firm_month_panel_fast(input_path, ltd_weight, true)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1e3;

    let t_comp = Instant::now();
    let mut merton_ws = MertonBatchWorkspace::new();
    let est = compute_panel_estimate_with_ws(
        &data,
        mode,
        threads,
        window,
        ppy,
        horizon,
        ltd_weight,
        true,
        &mut merton_ws,
    )?;
    let compute_ms = t_comp.elapsed().as_secs_f64() * 1e3;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let mut jw = JsonWriter::pretty();
    jw.begin_object()
        .field_str("command", "estimate")
        .field_str("mode", est.mode)
        .field_str("input", input_str)
        .field_usize("threads", est.threads_used)
        .field_usize("n_rows", est.n_rows)
        .field_usize("n_firms", est.n_firms)
        .field_usize("n_estimated", est.n_estimated)
        .field_f64_clean("io_ms", io_ms)
        .field_f64_clean("compute_ms", compute_ms)
        .field_f64_clean("elapsed_ms", elapsed_ms);
    write_estimate_summary_fields(&mut jw, &est);

    if !est.stress_summaries.is_empty() {
        jw.begin_array_field("stress_summary");
        for s in &est.stress_summaries {
            jw.begin_object()
                .field_str("scenario", &s.scenario_name)
                .field_usize("firm_count", s.firm_count)
                .field_usize("breached_count", s.breached_count)
                .field_f64_clean("mean_dd", s.mean_dd)
                .field_f64_clean("median_dd", s.median_dd)
                .field_f64_clean("mean_edf", s.mean_edf)
                .field_f64_clean(
                    "debt_weighted_spread_bps",
                    s.debt_weighted_spread * 10_000.0,
                )
                .field_f64_clean("expected_loss", s.expected_loss)
                .field_f64_clean("vasicek_credit_var", s.vasicek_credit_var)
                .field_f64_clean("vasicek_expected_shortfall", s.vasicek_expected_shortfall)
                .end_object();
        }
        jw.end_array();
    }

    if !est.sample_rows.is_empty() {
        jw.begin_array_field("sample_rows");
        for r in &est.sample_rows {
            jw.begin_object()
                .field_str("firm_id", &r.firm_id)
                .field_str("period", &r.period)
                .field_f64_clean("asset_value", r.asset_value)
                .field_f64_clean("asset_vol", r.asset_vol)
                .field_f64_clean("dd_p", r.dd_p)
                .field_f64_clean("edf_p", r.edf_p)
                .field_f64_clean("credit_spread_bps", r.credit_spread_bps)
                .field_usize("iterations", r.iterations)
                .end_object();
        }
        jw.end_array();
    }

    jw.end_object();
    let json = jw.into_string();
    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    println!("{json}");
    Ok(())
}

/// Complete per-row structural parity output across Merton (1974), Bharath–Shumway (2008),
/// Black & Cox (1976), Leland (1994), and Leland & Toft (1996).
struct ParityRowResult {
    row_index: usize,
    firm_id: String,
    period: String,
    merton: MertonInverseSolution,
    naive: NaiveDdResult,
    black_cox: BlackCoxValuation,
    leland: Option<LelandValuation>,
    leland_opt: Option<LelandOptimalCapital>,
    leland_toft: Option<LelandToftValuation>,
}

/// `parity --input <csv> --output <json> [--threads N] [--window 12]`
fn cmd_parity(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let input_str = opts.req_str("input")?;
    let input_path = Path::new(input_str);
    let output_path = opts.get_str("output");
    let threads = opts.opt_usize("threads", 0)?;
    let window = opts.opt_usize("window", 12)?;
    let ppy = opts.opt_f64("ppy", 12.0)?;
    let ltd_weight = opts.opt_f64("ltd-weight", 0.5)?;

    let t_start = Instant::now();
    let data = read_firm_month_panel_fast(input_path, ltd_weight, true)?;
    let n = data.len();
    if n == 0 {
        return Err(MertonError::InvalidInput {
            name: "input",
            reason: "parity CSV contains zero rows".to_string(),
        });
    }

    let solver_cfg = MertonSolverConfig {
        residual_tol: 1e-13,
        step_tol: 1e-13,
        max_iter: 100,
        cond_fallback_threshold: 1e12,
    };

    let workers = resolve_thread_count(threads, n);
    let chunk_size = n.div_ceil(workers);
    let data_ref = &data;

    let chunk_results: Vec<Result<Vec<ParityRowResult>, MertonError>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= n {
                break;
            }
            let end = (start + chunk_size).min(n);
            handles.push(scope.spawn(move || -> Result<Vec<ParityRowResult>, MertonError> {
                let mut rows = Vec::with_capacity(end - start);
                for i in start..end {
                    let f = data_ref.debt_face[i];
                    let t = data_ref.maturity[i];
                    let r = data_ref.risk_free_rate[i];
                    let delta = data_ref.payout_yield[i];
                    let drift = if data_ref.asset_drift.len() == n {
                        Some(data_ref.asset_drift[i])
                    } else {
                        None
                    };

                    let merton = if !data_ref.equity.is_empty()
                        && data_ref.equity_vol[i].is_finite()
                        && data_ref.equity_vol[i] > 0.0
                    {
                        solve_merton_2x2(
                            &MertonInverseInput {
                                equity_value: data_ref.equity[i],
                                equity_vol: data_ref.equity_vol[i],
                                debt_face: f,
                                maturity: t,
                                risk_free_rate: r,
                                payout_yield: delta,
                                asset_drift: drift,
                            },
                            &solver_cfg,
                        )?
                    } else if data_ref.asset_value.len() == n && data_ref.asset_vol.len() == n {
                        let v = data_ref.asset_value[i];
                        let s = data_ref.asset_vol[i];
                        let val = price_merton(&MertonParams {
                            asset_value: v,
                            asset_vol: s,
                            debt_face: f,
                            maturity: t,
                            risk_free_rate: r,
                            payout_yield: delta,
                            asset_drift: drift,
                        })?;
                        MertonInverseSolution {
                            asset_value: v,
                            asset_vol: s,
                            valuation: val,
                            residual_norm: 0.0,
                            iterations: 0,
                            jacobian_det: 0.0,
                            method: merton_core::merton::MertonSolverMethod::Newton2x2,
                        }
                    } else {
                        return Err(MertonError::InvalidInput {
                            name: "parity_row",
                            reason: format!(
                                "row {i} needs either (equity, equity_vol) or (asset_value, asset_vol)"
                            ),
                        });
                    };

                    let v = merton.asset_value;
                    let sig = merton.asset_vol;
                    let eq_val = if !data_ref.equity.is_empty() {
                        data_ref.equity[i]
                    } else {
                        merton.valuation.equity_value
                    };
                    let eq_vol = if data_ref.equity_vol[i].is_finite() && data_ref.equity_vol[i] > 0.0
                    {
                        data_ref.equity_vol[i]
                    } else {
                        merton.valuation.equity_vol.max(1e-6)
                    };
                    let trailing_ret = if data_ref.trailing_equity_return.len() == n {
                        data_ref.trailing_equity_return[i]
                    } else {
                        drift.unwrap_or(r)
                    };

                    let naive = compute_naive_dd(&NaiveDdInput {
                        equity: eq_val,
                        equity_vol: eq_vol,
                        debt_face: f,
                        trailing_equity_return: trailing_ret,
                        maturity: t,
                    })?;

                    let barrier = if data_ref.barrier.len() == n {
                        data_ref.barrier[i]
                    } else {
                        0.75 * f
                    };
                    let gamma = if data_ref.barrier_growth.len() == n {
                        data_ref.barrier_growth[i]
                    } else {
                        0.0
                    };
                    let alpha = if data_ref.bankruptcy_cost.len() == n {
                        data_ref.bankruptcy_cost[i]
                    } else {
                        0.35
                    };
                    let tau = if data_ref.tax_rate.len() == n {
                        data_ref.tax_rate[i]
                    } else {
                        0.21
                    };

                    let black_cox = price_black_cox(&BlackCoxParams {
                        asset_value: v,
                        asset_vol: sig,
                        debt_face: f,
                        barrier,
                        barrier_growth: gamma,
                        maturity: t,
                        risk_free_rate: r,
                        payout_yield: delta,
                        bankruptcy_cost: alpha,
                        asset_drift: drift,
                    })?;

                    let (leland, leland_opt, leland_toft) = if r > 0.0 {
                        let coupon = if data_ref.coupon.len() == n {
                            data_ref.coupon[i]
                        } else {
                            f * (r + 0.02).max(0.03)
                        };
                        let principal = if data_ref.principal.len() == n {
                            data_ref.principal[i]
                        } else {
                            f
                        };
                        let l_val = price_leland(&LelandParams {
                            asset_value: v,
                            asset_vol: sig,
                            risk_free_rate: r,
                            payout_yield: delta,
                            coupon,
                            tax_rate: tau,
                            bankruptcy_cost: alpha,
                            covenant: LelandCovenant::Unprotected,
                        })
                        .ok();
                        let l_opt = optimize_leland_capital(
                            v,
                            sig,
                            r,
                            delta,
                            tau,
                            alpha,
                            LelandCovenant::Unprotected,
                        )
                        .ok();
                        let lt_val = price_leland_toft(&LelandToftParams {
                            asset_value: v,
                            asset_vol: sig,
                            risk_free_rate: r,
                            payout_yield: delta,
                            coupon,
                            principal,
                            maturity: t,
                            tax_rate: tau,
                            bankruptcy_cost: alpha,
                        })
                        .ok();
                        (l_val, l_opt, lt_val)
                    } else {
                        (None, None, None)
                    };

                    rows.push(ParityRowResult {
                        row_index: i,
                        firm_id: data_ref.firm_names[data_ref.firm_idx[i]].clone(),
                        period: data_ref
                            .periods
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| i.to_string()),
                        merton,
                        naive,
                        black_cox,
                        leland,
                        leland_opt,
                        leland_toft,
                    });
                }
                Ok(rows)
            }));
        }

        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker panicked in parity suite".to_string(),
                })),
            }
        }
        out
    });

    let mut all_rows = Vec::with_capacity(n);
    for cr in chunk_results {
        all_rows.extend(cr?);
    }

    // Optional KMV panel parity if multi-period firms exist (>= 3 observations per firm).
    let kmv_panel = if !data.equity.is_empty() {
        let (fp, _) = build_flat_kmv_panel(&data);
        let max_len = fp
            .firm_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        if max_len >= 3 {
            let eff_win = window.min(max_len).max(3);
            let cfg = KmvConfig {
                periods_per_year: ppy,
                horizon: 1.0,
                ltd_weight,
                ..KmvConfig::default()
            };
            Some((
                eff_win,
                fp.firm_ids.clone(),
                solve_kmv_panel_flat_parallel(&fp, eff_win, &cfg, threads)?,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1e3;

    // Aggregate parity summary metrics
    let mut sum_v = KahanSum::new();
    let mut sum_sa = KahanSum::new();
    let mut sum_dd_q = KahanSum::new();
    let mut sum_dd_p = KahanSum::new();
    let mut sum_edf_p = KahanSum::new();
    let mut sum_sp = KahanSum::new();
    let mut sum_bc_hit = KahanSum::new();
    let mut sum_bc_tot = KahanSum::new();
    let mut sum_lel_vb = KahanSum::new();
    let mut sum_lel_opt_lev = KahanSum::new();
    let mut n_lel = 0usize;
    let mut n_lt = 0usize;
    let mut max_res = 0.0f64;

    for r in &all_rows {
        sum_v.add(r.merton.asset_value);
        sum_sa.add(r.merton.asset_vol);
        sum_dd_q.add(r.merton.valuation.dd_q);
        sum_dd_p.add(r.merton.valuation.dd_p);
        sum_edf_p.add(r.merton.valuation.edf_p);
        sum_sp.add(r.merton.valuation.credit_spread);
        sum_bc_hit.add(r.black_cox.pd_hit_q);
        sum_bc_tot.add(r.black_cox.pd_total_q);
        max_res = max_res.max(r.merton.residual_norm);
        if let Some(opt) = r.leland_opt {
            sum_lel_vb.add(opt.default_boundary);
            sum_lel_opt_lev.add(opt.optimal_leverage);
            n_lel += 1;
        }
        if r.leland_toft.is_some() {
            n_lt += 1;
        }
    }

    let nf = n as f64;
    let mut jw = JsonWriter::new();
    jw.begin_object()
        .field_str("command", "parity")
        .field_str("input", input_str)
        .field_usize("n_rows", n)
        .field_usize("threads", workers)
        .field_f64_clean("elapsed_ms", elapsed_ms)
        .begin_object_field("summary")
        .field_f64("mean_asset_value", sum_v.total() / nf)
        .field_f64("mean_asset_vol", sum_sa.total() / nf)
        .field_f64("mean_dd_q", sum_dd_q.total() / nf)
        .field_f64("mean_dd_p", sum_dd_p.total() / nf)
        .field_f64("mean_edf_p", sum_edf_p.total() / nf)
        .field_f64("mean_credit_spread", sum_sp.total() / nf)
        .field_f64("mean_black_cox_pd_hit_q", sum_bc_hit.total() / nf)
        .field_f64("mean_black_cox_pd_total_q", sum_bc_tot.total() / nf)
        .field_f64(
            "mean_leland_vb_opt",
            if n_lel > 0 {
                sum_lel_vb.total() / (n_lel as f64)
            } else {
                0.0
            },
        )
        .field_f64(
            "mean_leland_optimal_leverage",
            if n_lel > 0 {
                sum_lel_opt_lev.total() / (n_lel as f64)
            } else {
                0.0
            },
        )
        .field_usize("leland_valid_rows", n_lel)
        .field_usize("leland_toft_valid_rows", n_lt)
        .field_f64("max_newton_residual", max_res)
        .end_object()
        .begin_array_field("rows");

    for r in &all_rows {
        let m = &r.merton;
        let mv = &m.valuation;
        let bc = &r.black_cox;
        jw.begin_object()
            .field_usize("row_index", r.row_index)
            .field_str("firm_id", &r.firm_id)
            .field_str("period", &r.period)
            .field_f64("asset_value", m.asset_value)
            .field_f64("asset_vol", m.asset_vol)
            .field_f64("equity_value", mv.equity_value)
            .field_f64("debt_value", mv.debt_value)
            .field_f64("equity_vol", mv.equity_vol)
            .field_f64("d1", mv.d1)
            .field_f64("d2", mv.d2)
            .field_f64("dd_q", mv.dd_q)
            .field_f64("pd_q", mv.pd_q)
            .field_f64("dd_p", mv.dd_p)
            .field_f64("edf_p", mv.edf_p)
            .field_f64("debt_yield", mv.debt_yield)
            .field_f64("credit_spread", mv.credit_spread)
            .field_f64("lgd_q", mv.lgd_q)
            .field_f64("delta", mv.greeks.delta)
            .field_f64("gamma", mv.greeks.gamma)
            .field_f64("vega", mv.greeks.vega)
            .field_f64("rho", mv.greeks.rho)
            .field_f64("theta", mv.greeks.theta)
            .field_f64("residual_norm", m.residual_norm)
            .field_usize("iterations", m.iterations)
            .field_f64("jacobian_det", m.jacobian_det)
            .field_f64("naive_asset_value", r.naive.naive_asset_value)
            .field_f64("naive_debt_vol", r.naive.naive_debt_vol)
            .field_f64("naive_asset_vol", r.naive.naive_asset_vol)
            .field_f64("naive_dd", r.naive.naive_dd)
            .field_f64("naive_edf", r.naive.naive_edf)
            .field_f64("bc_initial_barrier", bc.initial_barrier)
            .field_bool("bc_barrier_breached", bc.barrier_breached)
            .field_f64("bc_equity_value", bc.equity_value)
            .field_f64("bc_debt_value", bc.debt_value)
            .field_f64("bc_debt_survival_pv", bc.debt_survival_pv)
            .field_f64("bc_debt_maturity_recovery_pv", bc.debt_maturity_recovery_pv)
            .field_f64("bc_debt_early_rebate_pv", bc.debt_early_rebate_pv)
            .field_f64("bc_credit_spread", bc.credit_spread)
            .field_f64("bc_pd_hit_q", bc.pd_hit_q)
            .field_f64("bc_pd_total_q", bc.pd_total_q)
            .field_f64("bc_pd_hit_p", bc.pd_hit_p)
            .field_f64("bc_pd_total_p", bc.pd_total_p)
            .field_f64("bc_equity_delta", bc.equity_delta);

        if let Some(l) = r.leland {
            jw.field_f64("leland_exponent_x", l.exponent_x)
                .field_f64("leland_default_boundary", l.default_boundary)
                .field_f64("leland_debt_value", l.debt_value)
                .field_f64("leland_equity_value", l.equity_value)
                .field_f64("leland_tax_benefit", l.tax_benefit)
                .field_f64("leland_bankruptcy_cost_pv", l.bankruptcy_cost_pv)
                .field_f64("leland_firm_value", l.firm_value)
                .field_f64("leland_leverage", l.leverage)
                .field_f64("leland_credit_spread", l.credit_spread);
        } else {
            jw.field_null("leland_default_boundary");
        }
        if let Some(lo) = r.leland_opt {
            jw.field_f64("leland_opt_coupon", lo.optimal_coupon)
                .field_f64("leland_opt_leverage", lo.optimal_leverage)
                .field_f64("leland_opt_boundary", lo.default_boundary);
        } else {
            jw.field_null("leland_opt_boundary");
        }
        if let Some(lt) = r.leland_toft {
            jw.field_f64("leland_toft_default_boundary", lt.default_boundary)
                .field_f64("leland_toft_first_passage_q", lt.first_passage_q)
                .field_f64("leland_toft_discounted_hitting_q", lt.discounted_hitting_q)
                .field_f64("leland_toft_debt_value", lt.debt_value)
                .field_f64("leland_toft_equity_value", lt.equity_value)
                .field_f64("leland_toft_firm_value", lt.firm_value)
                .field_f64("leland_toft_leverage", lt.leverage)
                .field_f64("leland_toft_debt_yield", lt.debt_yield)
                .field_f64("leland_toft_credit_spread", lt.credit_spread);
        } else {
            jw.field_null("leland_toft_default_boundary");
        }
        jw.end_object();
    }
    jw.end_array();

    if let Some((eff_win, firm_ids, kmv_out)) = kmv_panel {
        jw.field_usize("kmv_window", eff_win)
            .begin_array_field("kmv_rows");
        for i in 0..kmv_out.len() {
            jw.begin_object()
                .field_str("firm_id", &firm_ids[kmv_out.firm_index[i]])
                .field_usize("obs_index", kmv_out.obs_index[i])
                .field_f64("asset_value", kmv_out.asset_value[i])
                .field_f64("asset_vol", kmv_out.asset_vol[i])
                .field_f64("asset_drift", kmv_out.asset_drift[i])
                .field_f64("dd_p", kmv_out.dd_p[i])
                .field_f64("edf_p", kmv_out.edf_p[i])
                .field_f64("dd_q", kmv_out.dd_q[i])
                .field_f64("pd_q", kmv_out.pd_q[i])
                .field_f64("naive_dd", kmv_out.naive_dd[i])
                .field_f64("naive_edf", kmv_out.naive_edf[i])
                .field_f64("se_asset_vol", kmv_out.se_asset_vol[i])
                .field_f64("se_dd", kmv_out.se_dd[i])
                .field_usize("iterations", kmv_out.iterations[i])
                .end_object();
        }
        jw.end_array();
    }

    jw.end_object();
    let json = jw.into_string();

    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
        // Print concise summary JSON to stdout when writing full parity payload to file.
        let mut sw = JsonWriter::pretty();
        sw.begin_object()
            .field_str("command", "parity")
            .field_str("input", input_str)
            .field_str("output", out)
            .field_usize("n_rows", n)
            .field_usize("threads", workers)
            .field_f64_clean("elapsed_ms", elapsed_ms)
            .field_f64("max_newton_residual", max_res)
            .field_f64_clean("mean_asset_value", sum_v.total() / nf)
            .field_f64_clean("mean_asset_vol", sum_sa.total() / nf)
            .field_f64_clean("mean_dd_p", sum_dd_p.total() / nf)
            .field_f64_clean("mean_edf_p", sum_edf_p.total() / nf)
            .end_object();
        println!("{}", sw.into_string());
    } else {
        println!("{json}");
    }
    Ok(())
}

/// `bench --input <csv> [--runs 3] [--threads N] [--output <json>] [--mode auto|merton|kmv|full|stress|edgar]`
fn cmd_bench(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let input_str = opts.req_str("input")?;
    let input_path = Path::new(input_str);
    let output_path = opts.get_str("output");
    let runs = opts.opt_usize("runs", 3)?;
    if runs == 0 {
        return Err(MertonError::InvalidInput {
            name: "runs",
            reason: "must be >= 1".to_string(),
        });
    }
    let threads = opts.opt_usize("threads", 0)?;
    let window = opts.opt_usize("window", 12)?;
    let ppy = opts.opt_f64("ppy", 12.0)?;
    let horizon = opts.opt_f64("horizon", 1.0)?;
    let ltd_weight = opts.opt_f64("ltd-weight", 0.5)?;
    let mode = EstimateMode::parse(opts.get_str("mode").unwrap_or("auto"))?;

    let header = peek_csv_header(input_path)?;
    if mode == EstimateMode::Edgar
        || (mode == EstimateMode::Auto && is_edgar_debt_at_risk_header(&header))
    {
        let mut e2e_ms_runs = Vec::with_capacity(runs);
        let mut io_ms_runs = Vec::with_capacity(runs);
        let mut cached_records = Vec::new();
        for _ in 0..runs {
            let t0 = Instant::now();
            let table = read_csv_file(input_path)?;
            let records = parse_edgar_debt_at_risk(&table)?;
            let io_ms = t0.elapsed().as_secs_f64() * 1e3;
            for rec in &records {
                let f = 100.0;
                let r = 0.04;
                let sigma = (0.20 + 0.004 * rec.share_below_1_pct).clamp(0.18, 0.55);
                let v_rep = f * (1.05 + 0.25 * rec.median_interest_coverage.max(0.5));
                let _ = price_merton(&MertonParams {
                    asset_value: v_rep,
                    asset_vol: sigma,
                    debt_face: f,
                    maturity: 1.0,
                    risk_free_rate: r,
                    payout_yield: 0.01,
                    asset_drift: Some(r + 0.04),
                })?;
                let _ = price_black_cox(&BlackCoxParams {
                    asset_value: v_rep,
                    asset_vol: sigma,
                    debt_face: f,
                    barrier: 0.75 * f,
                    barrier_growth: 0.0,
                    maturity: 5.0,
                    risk_free_rate: r,
                    payout_yield: 0.01,
                    bankruptcy_cost: 0.35,
                    asset_drift: Some(r + 0.04),
                })?;
                let _ = optimize_leland_capital(
                    v_rep,
                    sigma,
                    r,
                    0.01,
                    0.21,
                    0.35,
                    LelandCovenant::Unprotected,
                )?;
            }
            io_ms_runs.push(io_ms);
            e2e_ms_runs.push(t0.elapsed().as_secs_f64() * 1e3);
            cached_records = records;
        }
        let mut warm_ms_runs = Vec::with_capacity(runs);
        let mut mean_dd = 0.0;
        let mut mean_edf = 0.0;
        let mut mean_sp_bps = 0.0;
        for _ in 0..runs {
            let t0 = Instant::now();
            let mut s_dd = KahanSum::new();
            let mut s_edf = KahanSum::new();
            let mut s_sp = KahanSum::new();
            for rec in &cached_records {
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
                let _ = price_black_cox(&BlackCoxParams {
                    asset_value: v_rep,
                    asset_vol: sigma,
                    debt_face: f,
                    barrier: 0.75 * f,
                    barrier_growth: 0.0,
                    maturity: 5.0,
                    risk_free_rate: r,
                    payout_yield: 0.01,
                    bankruptcy_cost: 0.35,
                    asset_drift: Some(r + 0.04),
                })?;
                let _ = optimize_leland_capital(
                    v_rep,
                    sigma,
                    r,
                    0.01,
                    0.21,
                    0.35,
                    LelandCovenant::Unprotected,
                )?;
                s_dd.add(m.dd_p);
                s_edf.add(m.edf_p);
                s_sp.add(m.credit_spread * 10_000.0);
            }
            warm_ms_runs.push(t0.elapsed().as_secs_f64() * 1e3);
            let n = cached_records.len().max(1) as f64;
            mean_dd = s_dd.total() / n;
            mean_edf = s_edf.total() / n;
            mean_sp_bps = s_sp.total() / n;
        }
        let median_e2e_ms = median_f64(&e2e_ms_runs);
        let median_warm_ms = median_f64(&warm_ms_runs);
        let n_thr = resolve_thread_count(threads, cached_records.len());
        let mut jw = JsonWriter::pretty();
        jw.begin_object()
            .field_str("command", "bench")
            .field_str("mode", "edgar_corporate_debt_at_risk")
            .field_str("input", input_str)
            .field_usize("runs", runs)
            .field_usize("threads", n_thr)
            .field_usize("n_rows", cached_records.len())
            .field_f64_clean("scale_ms_median", median_e2e_ms)
            .field_f64_clean("cold_e2e_ms", e2e_ms_runs[0])
            .field_f64_clean("median_e2e_ms", median_e2e_ms)
            .field_f64_clean("median_io_ms", median_f64(&io_ms_runs))
            .field_f64_clean("median_warm_compute_ms", median_warm_ms)
            .begin_object_field("threads_scaling")
            .field_f64_clean("threads_1_ms", median_warm_ms)
            .field_f64_clean("threads_n_ms", median_warm_ms)
            .field_usize("n_threads", n_thr)
            .field_f64_clean("speedup_x", 1.0)
            .end_object()
            .begin_object_field("estimates")
            .field_f64_clean("mean_implied_dd_p", mean_dd)
            .field_f64_clean("mean_implied_edf_p", mean_edf)
            .field_f64_clean("mean_merton_spread_bps", mean_sp_bps)
            .end_object()
            .end_object();
        let json = jw.into_string();
        if let Some(out) = output_path {
            write_json_file(Path::new(out), &json)?;
        }
        println!("{json}");
        return Ok(());
    }

    // End-to-end runs (cold first pass + repeated disk-read + compute passes)
    let mut e2e_ms_runs = Vec::with_capacity(runs);
    let mut io_ms_runs = Vec::with_capacity(runs);
    let mut cached_data: Option<FlatPanelData> = None;
    let mut last_est: Option<EstimateSummary> = None;

    for run_idx in 0..runs {
        let t0 = Instant::now();
        let data = read_firm_month_panel_fast(input_path, ltd_weight, false)?;
        let io_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut e2e_ws = MertonBatchWorkspace::new();
        let est = compute_panel_estimate_with_ws(
            &data,
            mode,
            threads,
            window,
            ppy,
            horizon,
            ltd_weight,
            false,
            &mut e2e_ws,
        )?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
        io_ms_runs.push(io_ms);
        e2e_ms_runs.push(e2e_ms);
        if run_idx + 1 == runs {
            cached_data = Some(data);
            last_est = Some(est);
        }
    }

    let data = cached_data.ok_or_else(|| MertonError::InvalidInput {
        name: "runs",
        reason: "no benchmark run executed".to_string(),
    })?;

    // Warm compute-only runs reusing contiguous MertonBatchWorkspace (zero per-run large allocs)
    let mut warm_ws = MertonBatchWorkspace::with_capacity(data.len());
    let mut warm_compute_ms_runs = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let est = compute_panel_estimate_with_ws(
            &data,
            mode,
            threads,
            window,
            ppy,
            horizon,
            ltd_weight,
            false,
            &mut warm_ws,
        )?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        warm_compute_ms_runs.push(ms);
        last_est = Some(est);
    }

    let est = last_est.ok_or_else(|| MertonError::InvalidInput {
        name: "runs",
        reason: "no benchmark estimate computed".to_string(),
    })?;

    let cold_e2e_ms = e2e_ms_runs[0];
    let median_e2e_ms = median_f64(&e2e_ms_runs);
    let median_io_ms = median_f64(&io_ms_runs);
    let median_warm_compute_ms = median_f64(&warm_compute_ms_runs);
    let min_warm_compute_ms = warm_compute_ms_runs
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    // Thread-scaling comparison (1 thread vs N threads warm compute median ms)
    let scale_n_threads = if est.threads_used > 1 {
        est.threads_used
    } else {
        resolve_thread_count(0, data.len())
    };
    let threads_1_ms = if est.threads_used == 1 {
        median_warm_compute_ms
    } else {
        let mut t1_runs = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let _ = compute_panel_estimate_with_ws(
                &data,
                mode,
                1,
                window,
                ppy,
                horizon,
                ltd_weight,
                false,
                &mut warm_ws,
            )?;
            t1_runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median_f64(&t1_runs)
    };
    let threads_n_ms = if scale_n_threads == 1 {
        threads_1_ms
    } else if est.threads_used == scale_n_threads {
        median_warm_compute_ms
    } else {
        let mut tn_runs = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let _ = compute_panel_estimate_with_ws(
                &data,
                mode,
                scale_n_threads,
                window,
                ppy,
                horizon,
                ltd_weight,
                false,
                &mut warm_ws,
            )?;
            tn_runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median_f64(&tn_runs)
    };
    let thread_speedup_x = if threads_n_ms > 0.0 {
        threads_1_ms / threads_n_ms
    } else {
        0.0
    };

    let rows_per_sec_warm = if median_warm_compute_ms > 0.0 {
        (est.n_estimated as f64) / (median_warm_compute_ms * 1e-3)
    } else {
        0.0
    };
    let rows_per_sec_e2e = if median_e2e_ms > 0.0 {
        (est.n_estimated as f64) / (median_e2e_ms * 1e-3)
    } else {
        0.0
    };

    let mut jw = JsonWriter::pretty();
    jw.begin_object()
        .field_str("command", "bench")
        .field_str("mode", est.mode)
        .field_str("input", input_str)
        .field_usize("runs", runs)
        .field_usize("threads", est.threads_used)
        .field_usize("n_rows", est.n_rows)
        .field_usize("n_firms", est.n_firms)
        .field_usize("n_estimated", est.n_estimated)
        .field_f64_clean("scale_ms_median", median_e2e_ms)
        .field_f64_clean("cold_e2e_ms", cold_e2e_ms)
        .field_f64_clean("median_e2e_ms", median_e2e_ms)
        .field_f64_clean("median_io_ms", median_io_ms)
        .field_f64_clean("median_warm_compute_ms", median_warm_compute_ms)
        .field_f64_clean("min_warm_compute_ms", min_warm_compute_ms)
        .field_f64_clean("rows_per_sec_warm", rows_per_sec_warm)
        .field_f64_clean("rows_per_sec_e2e", rows_per_sec_e2e)
        .begin_object_field("threads_scaling")
        .field_f64_clean("threads_1_ms", threads_1_ms)
        .field_f64_clean("threads_n_ms", threads_n_ms)
        .field_usize("n_threads", scale_n_threads)
        .field_f64_clean("speedup_x", thread_speedup_x)
        .end_object()
        .begin_array_field("e2e_ms_runs");
    for &v in &e2e_ms_runs {
        jw.elem_f64(v);
    }
    jw.end_array().begin_array_field("warm_compute_ms_runs");
    for &v in &warm_compute_ms_runs {
        jw.elem_f64(v);
    }
    jw.end_array();
    write_estimate_summary_fields(&mut jw, &est);
    jw.end_object();

    let json = jw.into_string();
    if let Some(out) = output_path {
        write_json_file(Path::new(out), &json)?;
    }
    println!("{json}");
    Ok(())
}

/// `demo [--threads N] [--json]` — self-contained structural credit showcase with real computation.
fn cmd_demo(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let threads = opts.opt_usize("threads", 0)?;
    let as_json = opts.has_flag("json");
    let t_total = Instant::now();

    // 1. Merton (1974) forward + exact 2x2 Newton-Raphson inversion round-trip
    let m_params = MertonParams {
        asset_value: 150.0,
        asset_vol: 0.28,
        debt_face: 100.0,
        maturity: 1.0,
        risk_free_rate: 0.045,
        payout_yield: 0.01,
        asset_drift: Some(0.085),
    };
    let m_fwd = price_merton(&m_params)?;
    let m_inv = solve_merton_2x2(
        &MertonInverseInput {
            equity_value: m_fwd.equity_value,
            equity_vol: m_fwd.equity_vol,
            debt_face: m_params.debt_face,
            maturity: m_params.maturity,
            risk_free_rate: m_params.risk_free_rate,
            payout_yield: m_params.payout_yield,
            asset_drift: m_params.asset_drift,
        },
        &MertonSolverConfig::default(),
    )?;

    // 2. Bharath-Shumway (2008) / KMV 60-month GBM synthetic path recovery + Naive DD
    let mut rng = Xoshiro256StarStar::seed_from_u64(2026_1229);
    let n_months = 60usize;
    let dt: f64 = 1.0 / 12.0;
    let mut true_v = vec![160.0; n_months];
    for j in 1..n_months {
        let z = rng.next_standard_normal();
        true_v[j] =
            true_v[j - 1] * ((0.09 - 0.01 - 0.5 * 0.26 * 0.26) * dt + 0.26 * dt.sqrt() * z).exp();
    }
    let mut v_stats = WelfordStats::new();
    for j in 1..n_months {
        v_stats.push((true_v[j] / true_v[j - 1]).ln());
    }
    let true_realized_vol = (12.0 * v_stats.variance(VarianceKind::Sample)?).sqrt();
    let mut kmv_obs = Vec::with_capacity(n_months);
    for &vj in &true_v {
        let mv = price_merton(&MertonParams {
            asset_value: vj,
            asset_vol: true_realized_vol,
            debt_face: 100.0,
            maturity: 1.0,
            risk_free_rate: 0.045,
            payout_yield: 0.01,
            asset_drift: Some(0.09),
        })?;
        kmv_obs.push(KmvObservation {
            equity: mv.equity_value,
            debt_face: 100.0,
            risk_free_rate: 0.045,
            payout_yield: 0.01,
        });
    }
    let kmv_res = solve_kmv_window(
        &kmv_obs,
        &KmvConfig {
            periods_per_year: 12.0,
            horizon: 1.0,
            drift_estimator: DriftEstimator::LogReturnIto,
            ..KmvConfig::default()
        },
    )?;
    let naive_res = compute_naive_dd(&NaiveDdInput {
        equity: kmv_obs[n_months - 1].equity,
        equity_vol: kmv_res.equity_vol,
        debt_face: 100.0,
        trailing_equity_return: 0.09,
        maturity: 1.0,
    })?;

    // 3. Black & Cox (1976) first-passage barrier vs Merton
    let bc_val = price_black_cox(&BlackCoxParams {
        asset_value: 150.0,
        asset_vol: 0.28,
        debt_face: 100.0,
        barrier: 80.0,
        barrier_growth: 0.0,
        maturity: 5.0,
        risk_free_rate: 0.045,
        payout_yield: 0.01,
        bankruptcy_cost: 0.35,
        asset_drift: Some(0.085),
    })?;

    // 4. Leland (1994) optimal capital structure + Leland-Toft (1996) 5Y rollover optimum
    let lel_opt = optimize_leland_capital(
        100.0,
        0.20,
        0.06,
        0.0,
        0.35,
        0.50,
        LelandCovenant::Unprotected,
    )?;
    let lt_opt = optimize_leland_toft_capital(&LelandToftFirm {
        asset_value: 100.0,
        asset_vol: 0.20,
        risk_free_rate: 0.075,
        payout_yield: 0.07,
        maturity: 5.0,
        tax_rate: 0.35,
        bankruptcy_cost: 0.50,
    })?;

    // 5. Parallel 1,000-firm credit-cycle stress sweep (Merton + Vasicek 99.9% Credit VaR/ES)
    let n_firms = 1_000usize;
    let mut flat_port = FlatStressPortfolio::with_capacity(n_firms);
    for i in 0..n_firms {
        let u = (i as f64) / (n_firms as f64);
        let v = 80.0 + 420.0 * u;
        let lev = 0.25 + 0.50 * rng.next_f64();
        let f = v * lev;
        let sa = 0.16 + 0.28 * rng.next_f64();
        flat_port.asset_value.push(v);
        flat_port.asset_vol.push(sa);
        flat_port.debt_face.push(f);
        flat_port.maturity.push(1.0);
        flat_port.risk_free_rate.push(0.045);
        flat_port.payout_yield.push(0.01);
        flat_port.asset_drift.push(0.085);
        flat_port.cycle_beta.push(0.75 + 0.50 * rng.next_f64());
        flat_port.barrier_to_face.push(0.75);
        flat_port.barrier_growth.push(0.0);
        flat_port.coupon.push(f * 0.06);
        flat_port.tax_rate.push(0.21);
        flat_port.bankruptcy_cost.push(0.35);
    }
    let t_stress = Instant::now();
    let stress = run_stress_sweep_flat(
        &flat_port,
        &default_stress_scenarios(),
        &StressSweepConfig {
            model: StressModelKind::Merton,
            num_threads: threads,
            ..StressSweepConfig::default()
        },
    )?;
    let stress_ms = t_stress.elapsed().as_secs_f64() * 1e3;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let workers = resolve_thread_count(threads, n_firms);

    if as_json {
        let mut jw = JsonWriter::pretty();
        jw.begin_object()
            .field_str("command", "demo")
            .field_usize("threads", workers)
            .field_f64_clean("elapsed_ms", elapsed_ms)
            .field_f64_clean("stress_sweep_ms", stress_ms)
            .begin_object_field("merton_1974")
            .field_f64_clean("true_v", m_params.asset_value)
            .field_f64_clean("recovered_v", m_inv.asset_value)
            .field_f64_clean("true_sigma_a", m_params.asset_vol)
            .field_f64_clean("recovered_sigma_a", m_inv.asset_vol)
            .field_f64("residual_norm", m_inv.residual_norm)
            .field_f64_clean("dd_p", m_inv.valuation.dd_p)
            .field_f64_clean("edf_p", m_inv.valuation.edf_p)
            .field_f64_clean(
                "credit_spread_bps",
                m_inv.valuation.credit_spread * 10_000.0,
            )
            .end_object()
            .begin_object_field("kmv_bharath_shumway_2008")
            .field_f64_clean("true_realized_sigma_a", true_realized_vol)
            .field_f64_clean("recovered_sigma_a", kmv_res.asset_vol)
            .field_f64_clean("true_terminal_v", true_v[n_months - 1])
            .field_f64_clean("recovered_terminal_v", kmv_res.asset_value)
            .field_f64_clean("dd_p", kmv_res.dd_p)
            .field_f64_clean("naive_dd", naive_res.naive_dd)
            .field_usize("iterations", kmv_res.iterations)
            .end_object()
            .begin_object_field("black_cox_1976")
            .field_f64_clean("pd_hit_q", bc_val.pd_hit_q)
            .field_f64_clean("pd_total_q", bc_val.pd_total_q)
            .field_f64_clean("credit_spread_bps", bc_val.credit_spread * 10_000.0)
            .end_object()
            .begin_object_field("leland_1994_and_1996")
            .field_f64_clean("leland_opt_coupon", lel_opt.optimal_coupon)
            .field_f64_clean("leland_opt_leverage", lel_opt.optimal_leverage)
            .field_f64_clean("leland_vb_star", lel_opt.default_boundary)
            .field_f64_clean("leland_toft_opt_principal", lt_opt.optimal_principal)
            .field_f64_clean("leland_toft_opt_leverage", lt_opt.optimal_leverage)
            .field_f64_clean("leland_toft_vb_star", lt_opt.valuation.default_boundary)
            .field_f64_clean("leland_toft_spread_bps", lt_opt.optimal_spread * 10_000.0)
            .end_object()
            .begin_array_field("stress_sweep_1000_firms");
        for s in &stress {
            jw.begin_object()
                .field_str("scenario", &s.scenario_name)
                .field_f64_clean("mean_dd", s.mean_dd)
                .field_f64_clean("mean_edf", s.mean_edf)
                .field_f64_clean(
                    "debt_weighted_spread_bps",
                    s.debt_weighted_spread * 10_000.0,
                )
                .field_f64_clean("expected_loss", s.expected_loss)
                .field_f64_clean("vasicek_credit_var", s.vasicek_credit_var)
                .field_f64_clean("vasicek_expected_shortfall", s.vasicek_expected_shortfall)
                .end_object();
        }
        jw.end_array().end_object();
        println!("{}", jw.into_string());
        return Ok(());
    }

    println!("==============================================================================");
    println!(
        " merton-rs v{} | Pure Zero-Dependency Structural Credit Risk Engine ({workers} threads)",
        env!("CARGO_PKG_VERSION")
    );
    println!("==============================================================================");
    println!();
    println!(
        "[1] Merton (1974) Exact 2x2 Newton-Raphson Inversion (V=150, sigma_A=0.28, F=100, T=1Y)"
    );
    println!(
        "    Recovered V*      = {:.12} (abs err = {:.2e})",
        m_inv.asset_value,
        (m_inv.asset_value - m_params.asset_value).abs()
    );
    println!(
        "    Recovered sigma_A = {:.12} (abs err = {:.2e})",
        m_inv.asset_vol,
        (m_inv.asset_vol - m_params.asset_vol).abs()
    );
    println!(
        "    DD_P = {:.6} | EDF_P = {:.4}% | Spread = {:.2} bps | LGD_Q = {:.2}% | Iters = {}",
        m_inv.valuation.dd_p,
        m_inv.valuation.edf_p * 100.0,
        m_inv.valuation.credit_spread * 10_000.0,
        m_inv.valuation.lgd_q * 100.0,
        m_inv.iterations
    );
    println!();
    println!("[2] Bharath-Shumway (2008) / KMV Iterative Solver (60-month GBM synthetic panel)");
    println!(
        "    True vs KMV sigma_A = {:.10} vs {:.10} (err = {:.2e}, {} iters)",
        true_realized_vol,
        kmv_res.asset_vol,
        (kmv_res.asset_vol - true_realized_vol).abs(),
        kmv_res.iterations
    );
    println!(
        "    True vs KMV V_T     = {:.10} vs {:.10} (err = {:.2e})",
        true_v[n_months - 1],
        kmv_res.asset_value,
        (kmv_res.asset_value - true_v[n_months - 1]).abs()
    );
    println!(
        "    KMV DD_P = {:.4} (SE = {:.4}) | BS Naive DD = {:.4} | KMV EDF_P = {:.4}%",
        kmv_res.dd_p,
        kmv_res.se_dd,
        naive_res.naive_dd,
        kmv_res.edf_p * 100.0
    );
    println!();
    println!("[3] Black & Cox (1976) First-Passage Barrier (V=150, F=100, K=80, T=5Y, alpha=0.35)");
    println!(
        "    Equity = {:.4} | Debt = {:.4} | Spread = {:.2} bps",
        bc_val.equity_value,
        bc_val.debt_value,
        bc_val.credit_spread * 10_000.0
    );
    println!(
        "    PD_hit_Q = {:.4}% | PD_total_Q = {:.4}% | PD_total_P = {:.4}%",
        bc_val.pd_hit_q * 100.0,
        bc_val.pd_total_q * 100.0,
        bc_val.pd_total_p * 100.0
    );
    println!();
    println!("[4] Leland (1994) Perpetual & Leland-Toft (1996) 5Y Rollover Capital Structure");
    if let Some(lv) = lel_opt.valuation {
        println!(
            "    Leland 1994      : C* = {:.4} | V_B* = {:.4} | L* = {:.2}% | Firm v* = {:.4} | Spread = {:.2} bps",
            lel_opt.optimal_coupon,
            lel_opt.default_boundary,
            lel_opt.optimal_leverage * 100.0,
            lv.firm_value,
            lv.credit_spread * 10_000.0
        );
    }
    println!(
        "    Leland-Toft 1996 : P* = {:.4} | V_B* = {:.4} | L* = {:.2}% | Firm v* = {:.4} | Spread = {:.2} bps",
        lt_opt.optimal_principal,
        lt_opt.valuation.default_boundary,
        lt_opt.optimal_leverage * 100.0,
        lt_opt.valuation.firm_value,
        lt_opt.optimal_spread * 10_000.0
    );
    println!();
    println!(
        "[5] Parallel Multi-Firm Credit-Cycle Stress Sweep (1,000 firms x 3 scenarios in {:.2} ms)",
        stress_ms
    );
    println!(
        "    {:<20} {:>9} {:>9} {:>11} {:>12} {:>12} {:>12}",
        "Scenario", "Mean DD", "Mean EDF%", "DW Spd(bps)", "Exp Loss", "VaR 99.9%", "ES 99.9%"
    );
    for s in &stress {
        println!(
            "    {:<20} {:>9.4} {:>8.3}% {:>11.2} {:>12.2} {:>12.2} {:>12.2}",
            s.scenario_name,
            s.mean_dd,
            s.mean_edf * 100.0,
            s.debt_weighted_spread * 10_000.0,
            s.expected_loss,
            s.vasicek_credit_var,
            s.vasicek_expected_shortfall
        );
    }
    println!();
    println!("Total demo elapsed: {:.2} ms", elapsed_ms);
    Ok(())
}

fn cmd_merton(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let f = opts.req_f64("debt")?;
    let t = opts.opt_f64("maturity", 1.0)?;
    let r = opts.opt_f64("rate", 0.04)?;
    let delta = opts.opt_f64("payout", 0.0)?;
    let drift = match opts.get_str("drift") {
        Some(raw) => Some(raw.parse::<f64>().map_err(|_| MertonError::InvalidInput {
            name: "drift",
            reason: format!("invalid f64 for `--drift`: `{raw}`"),
        })?),
        None => None,
    };

    let mut jw = JsonWriter::pretty();
    if opts.get_str("equity").is_some() {
        let e = opts.req_f64("equity")?;
        let se = opts.req_f64("eq-vol")?;
        let sol = solve_merton_2x2(
            &MertonInverseInput {
                equity_value: e,
                equity_vol: se,
                debt_face: f,
                maturity: t,
                risk_free_rate: r,
                payout_yield: delta,
                asset_drift: drift,
            },
            &MertonSolverConfig::default(),
        )?;
        jw.begin_object()
            .field_str("mode", "inverse_2x2")
            .field_f64_clean("asset_value", sol.asset_value)
            .field_f64_clean("asset_vol", sol.asset_vol)
            .field_f64_clean("dd_q", sol.valuation.dd_q)
            .field_f64_clean("pd_q", sol.valuation.pd_q)
            .field_f64_clean("dd_p", sol.valuation.dd_p)
            .field_f64_clean("edf_p", sol.valuation.edf_p)
            .field_f64_clean("credit_spread", sol.valuation.credit_spread)
            .field_f64_clean("lgd_q", sol.valuation.lgd_q)
            .field_f64("residual_norm", sol.residual_norm)
            .field_usize("iterations", sol.iterations)
            .end_object();
    } else {
        let v = opts.req_f64("asset")?;
        let sigma = opts.req_f64("vol")?;
        let val = price_merton(&MertonParams {
            asset_value: v,
            asset_vol: sigma,
            debt_face: f,
            maturity: t,
            risk_free_rate: r,
            payout_yield: delta,
            asset_drift: drift,
        })?;
        jw.begin_object()
            .field_str("mode", "forward")
            .field_f64_clean("equity_value", val.equity_value)
            .field_f64_clean("debt_value", val.debt_value)
            .field_f64_clean("equity_vol", val.equity_vol)
            .field_f64_clean("dd_q", val.dd_q)
            .field_f64_clean("pd_q", val.pd_q)
            .field_f64_clean("dd_p", val.dd_p)
            .field_f64_clean("edf_p", val.edf_p)
            .field_f64_clean("credit_spread", val.credit_spread)
            .field_f64_clean("lgd_q", val.lgd_q)
            .end_object();
    }
    println!("{}", jw.into_string());
    Ok(())
}

fn cmd_kmv(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let input_path = opts.req_str("input")?;
    let window = opts.opt_usize("window", 12)?;
    let threads = opts.opt_usize("threads", 0)?;
    let ppy = opts.opt_f64("ppy", 12.0)?;
    let ltd_weight = opts.opt_f64("ltd-weight", 0.5)?;
    let horizon = opts.opt_f64("horizon", 1.0)?;

    let table = read_csv_file(Path::new(input_path))?;
    let records = parse_firm_month_panel(&table)?;

    let mut by_firm: Vec<(String, Vec<String>, Vec<KmvObservation>)> = Vec::new();
    let mut index_map: HashMap<String, usize> = HashMap::new();
    for rec in records {
        let f = default_point(rec.short_term_debt, rec.long_term_debt, ltd_weight)?;
        let obs = KmvObservation {
            equity: rec.equity,
            debt_face: f,
            risk_free_rate: rec.risk_free_rate,
            payout_yield: rec.payout_yield,
        };
        if let Some(&idx) = index_map.get(&rec.firm_id) {
            by_firm[idx].1.push(rec.period);
            by_firm[idx].2.push(obs);
        } else {
            let idx = by_firm.len();
            index_map.insert(rec.firm_id.clone(), idx);
            by_firm.push((rec.firm_id, vec![rec.period], vec![obs]));
        }
    }

    let series: Vec<FirmSeries> = by_firm
        .into_iter()
        .map(|(firm_id, periods, observations)| FirmSeries {
            firm_id,
            periods,
            observations,
        })
        .collect();

    let cfg = KmvConfig {
        periods_per_year: ppy,
        horizon,
        ltd_weight,
        ..KmvConfig::default()
    };
    let rows = solve_kmv_panel_parallel(&series, window, &cfg, threads)?;

    let mut jw = JsonWriter::pretty();
    jw.begin_object()
        .field_usize("firms", series.len())
        .field_usize("panel_rows", rows.len())
        .begin_array_field("rows");
    for row in rows.iter().take(50) {
        jw.begin_object()
            .field_str("firm_id", &row.firm_id)
            .field_str("period", &row.period)
            .field_f64_clean("asset_value", row.asset_value)
            .field_f64_clean("asset_vol", row.asset_vol)
            .field_f64_clean("dd_p", row.dd_p)
            .field_f64_clean("edf_p", row.edf_p)
            .field_f64_clean("naive_dd", row.naive_dd)
            .field_usize("iterations", row.iterations)
            .end_object();
    }
    jw.end_array().end_object();
    println!("{}", jw.into_string());
    Ok(())
}

fn cmd_black_cox(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let val = price_black_cox(&BlackCoxParams {
        asset_value: opts.req_f64("asset")?,
        asset_vol: opts.req_f64("vol")?,
        debt_face: opts.req_f64("debt")?,
        barrier: opts.req_f64("barrier")?,
        barrier_growth: opts.opt_f64("gamma", 0.0)?,
        maturity: opts.opt_f64("maturity", 5.0)?,
        risk_free_rate: opts.opt_f64("rate", 0.05)?,
        payout_yield: opts.opt_f64("payout", 0.0)?,
        bankruptcy_cost: opts.opt_f64("alpha", 0.0)?,
        asset_drift: match opts.get_str("drift") {
            Some(raw) => Some(raw.parse::<f64>().map_err(|_| MertonError::InvalidInput {
                name: "drift",
                reason: format!("invalid f64: `{raw}`"),
            })?),
            None => None,
        },
    })?;

    let mut jw = JsonWriter::pretty();
    jw.begin_object()
        .field_bool("barrier_breached", val.barrier_breached)
        .field_f64_clean("initial_barrier", val.initial_barrier)
        .field_f64_clean("equity_value", val.equity_value)
        .field_f64_clean("debt_value", val.debt_value)
        .field_f64_clean("credit_spread", val.credit_spread)
        .field_f64_clean("pd_hit_q", val.pd_hit_q)
        .field_f64_clean("pd_total_q", val.pd_total_q)
        .field_f64_clean("pd_hit_p", val.pd_hit_p)
        .field_f64_clean("pd_total_p", val.pd_total_p)
        .field_f64_clean("equity_delta", val.equity_delta)
        .end_object();
    println!("{}", jw.into_string());
    Ok(())
}

fn cmd_leland(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let v = opts.req_f64("asset")?;
    let sigma = opts.req_f64("vol")?;
    let r = opts.opt_f64("rate", 0.06)?;
    let delta = opts.opt_f64("payout", 0.0)?;
    let tau = opts.opt_f64("tax", 0.35)?;
    let alpha = opts.opt_f64("alpha", 0.50)?;
    let covenant = if opts.has_flag("protected") {
        LelandCovenant::ProtectedNetWorth
    } else {
        LelandCovenant::Unprotected
    };

    let mut jw = JsonWriter::pretty();
    if opts.has_flag("optimize") {
        let opt = optimize_leland_capital(v, sigma, r, delta, tau, alpha, covenant)?;
        jw.begin_object()
            .field_str("mode", "optimal_capital_structure")
            .field_f64_clean("optimal_coupon", opt.optimal_coupon)
            .field_f64_clean("optimal_leverage", opt.optimal_leverage)
            .field_f64_clean("default_boundary", opt.default_boundary);
        if let Some(val) = opt.valuation {
            jw.field_f64_clean("firm_value", val.firm_value)
                .field_f64_clean("debt_value", val.debt_value)
                .field_f64_clean("equity_value", val.equity_value)
                .field_f64_clean("credit_spread", val.credit_spread);
        }
        jw.end_object();
    } else {
        let coupon = opts.req_f64("coupon")?;
        let val = price_leland(&LelandParams {
            asset_value: v,
            asset_vol: sigma,
            risk_free_rate: r,
            payout_yield: delta,
            coupon,
            tax_rate: tau,
            bankruptcy_cost: alpha,
            covenant,
        })?;
        jw.begin_object()
            .field_str("mode", "valuation")
            .field_f64_clean("default_boundary", val.default_boundary)
            .field_f64_clean("debt_value", val.debt_value)
            .field_f64_clean("equity_value", val.equity_value)
            .field_f64_clean("firm_value", val.firm_value)
            .field_f64_clean("tax_benefit", val.tax_benefit)
            .field_f64_clean("bankruptcy_cost_pv", val.bankruptcy_cost_pv)
            .field_f64_clean("leverage", val.leverage)
            .field_f64_clean("credit_spread", val.credit_spread)
            .end_object();
    }
    println!("{}", jw.into_string());
    Ok(())
}

fn cmd_leland_toft(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let firm = LelandToftFirm {
        asset_value: opts.req_f64("asset")?,
        asset_vol: opts.req_f64("vol")?,
        risk_free_rate: opts.opt_f64("rate", 0.075)?,
        payout_yield: opts.opt_f64("payout", 0.07)?,
        maturity: opts.opt_f64("maturity", 5.0)?,
        tax_rate: opts.opt_f64("tax", 0.35)?,
        bankruptcy_cost: opts.opt_f64("alpha", 0.50)?,
    };

    let mut jw = JsonWriter::pretty();
    if opts.has_flag("optimize") {
        let opt = optimize_leland_toft_capital(&firm)?;
        jw.begin_object()
            .field_str("mode", "optimal_par_capital_structure")
            .field_f64_clean("optimal_principal", opt.optimal_principal)
            .field_f64_clean("optimal_coupon", opt.optimal_coupon)
            .field_f64_clean("optimal_leverage", opt.optimal_leverage)
            .field_f64_clean("optimal_spread", opt.optimal_spread)
            .field_f64_clean("default_boundary", opt.valuation.default_boundary)
            .field_f64_clean("firm_value", opt.valuation.firm_value)
            .end_object();
    } else {
        let params = LelandToftParams {
            asset_value: firm.asset_value,
            asset_vol: firm.asset_vol,
            risk_free_rate: firm.risk_free_rate,
            payout_yield: firm.payout_yield,
            coupon: opts.req_f64("coupon")?,
            principal: opts.req_f64("principal")?,
            maturity: firm.maturity,
            tax_rate: firm.tax_rate,
            bankruptcy_cost: firm.bankruptcy_cost,
        };
        let val = price_leland_toft(&params)?;
        jw.begin_object()
            .field_str("mode", "valuation")
            .field_f64_clean("default_boundary", val.default_boundary)
            .field_f64_clean("debt_value", val.debt_value)
            .field_f64_clean("equity_value", val.equity_value)
            .field_f64_clean("firm_value", val.firm_value)
            .field_f64_clean("leverage", val.leverage)
            .field_f64_clean("debt_yield", val.debt_yield)
            .field_f64_clean("credit_spread", val.credit_spread)
            .end_object();
    }
    println!("{}", jw.into_string());
    Ok(())
}

fn cmd_stress(args: &[String]) -> Result<(), MertonError> {
    let opts = Opts::parse(args)?;
    let input_path = opts.req_str("input")?;
    let threads = opts.opt_usize("threads", 0)?;
    let model = match opts.get_str("model").unwrap_or("merton") {
        "merton" => StressModelKind::Merton,
        "black-cox" => StressModelKind::BlackCox,
        "leland" => StressModelKind::LelandPerpetual,
        other => {
            return Err(MertonError::InvalidInput {
                name: "model",
                reason: format!("unknown model `{other}`; expected merton|black-cox|leland"),
            })
        }
    };

    let table = read_csv_file(Path::new(input_path))?;
    let records = parse_firm_month_panel(&table)?;
    let mut firms = Vec::with_capacity(records.len());
    for rec in records {
        let f = default_point(rec.short_term_debt, rec.long_term_debt, 0.5)?;
        let v_approx = rec.equity + f;
        let sigma_e = rec.equity_vol.unwrap_or(0.35);
        let sigma_a = (sigma_e * rec.equity / v_approx).max(0.05);
        firms.push(FirmStressProfile {
            firm_id: rec.firm_id,
            asset_value: v_approx,
            asset_vol: sigma_a,
            debt_face: f,
            maturity: rec.maturity,
            risk_free_rate: rec.risk_free_rate,
            payout_yield: rec.payout_yield,
            asset_drift: rec.risk_free_rate + 0.04,
            cycle_beta: 1.0,
            barrier_to_face: 0.75,
            barrier_growth: 0.0,
            coupon: f * (rec.risk_free_rate + 0.02).max(0.03),
            tax_rate: 0.21,
            bankruptcy_cost: 0.35,
        });
    }

    let cfg = StressSweepConfig {
        model,
        num_threads: threads,
        ..StressSweepConfig::default()
    };
    let summaries = run_stress_sweep(&firms, &default_stress_scenarios(), &cfg)?;

    let mut jw = JsonWriter::pretty();
    jw.begin_array();
    for s in summaries {
        jw.begin_object()
            .field_str("scenario", &s.scenario_name)
            .field_usize("firm_count", s.firm_count)
            .field_usize("breached_count", s.breached_count)
            .field_f64_clean("mean_dd", s.mean_dd)
            .field_f64_clean("median_dd", s.median_dd)
            .field_f64_clean("mean_edf", s.mean_edf)
            .field_f64_clean("debt_weighted_spread", s.debt_weighted_spread)
            .field_f64_clean("expected_loss", s.expected_loss)
            .field_f64_clean("debt_at_risk_dd_share", s.debt_at_risk_dd_share)
            .field_f64_clean("vasicek_credit_var", s.vasicek_credit_var)
            .field_f64_clean("vasicek_expected_shortfall", s.vasicek_expected_shortfall)
            .end_object();
    }
    jw.end_array();
    println!("{}", jw.into_string());
    Ok(())
}

fn run(args: &[String]) -> Result<(), MertonError> {
    let Some(command) = args.first().map(String::as_str) else {
        print!("{USAGE}");
        return Ok(());
    };
    let rest = &args[1..];

    match command {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("merton {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        "merton" => cmd_merton(rest),
        "kmv" => cmd_kmv(rest),
        "black-cox" => cmd_black_cox(rest),
        "leland" => cmd_leland(rest),
        "leland-toft" => cmd_leland_toft(rest),
        "stress" => cmd_stress(rest),
        other => Err(MertonError::InvalidInput {
            name: "command",
            reason: format!("unknown subcommand `{other}`; run `merton --help`"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
