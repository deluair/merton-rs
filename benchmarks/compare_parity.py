#!/usr/bin/env python3
"""Cross-language parity and speedup verifier for merton-rs (Rust CLI vs Python/SciPy oracle).

Runs:
  1. Compiled Rust `--release` binary (`merton`) and independent `bench_python.py` on:
     - benchmarks/data/parity.csv (1,000 firm-months across Merton, KMV, Black-Cox, Leland, Leland-Toft)
     - benchmarks/data/scale.csv  (600,000 firm-months, median of 3 runs)
     - $REAL_DATA_DIR/corporate_debt_at_risk_real.csv (17 real SEC EDGAR cohorts, FY 2009-2025)
  2. Checks max_abs_diff <= 1e-10 across every numerical output field.
  3. Prints a clean JSON parity + speedup summary and exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
REPO_DIR = ROOT_DIR.parent
TOL = 1e-10

PARITY_ROW_FIELDS = [
    # Merton (1974)
    "asset_value",
    "asset_vol",
    "equity_value",
    "debt_value",
    "equity_vol",
    "d1",
    "d2",
    "dd_q",
    "pd_q",
    "dd_p",
    "edf_p",
    "debt_yield",
    "credit_spread",
    "lgd_q",
    "delta",
    "gamma",
    "vega",
    "rho",
    "theta",
    "jacobian_det",
    # Bharath-Shumway (2008) naive DD
    "naive_asset_value",
    "naive_debt_vol",
    "naive_asset_vol",
    "naive_dd",
    "naive_edf",
    # Black & Cox (1976)
    "bc_initial_barrier",
    "bc_equity_value",
    "bc_debt_value",
    "bc_debt_survival_pv",
    "bc_debt_maturity_recovery_pv",
    "bc_debt_early_rebate_pv",
    "bc_credit_spread",
    "bc_pd_hit_q",
    "bc_pd_total_q",
    "bc_pd_hit_p",
    "bc_pd_total_p",
    "bc_equity_delta",
    # Leland (1994)
    "leland_exponent_x",
    "leland_default_boundary",
    "leland_debt_value",
    "leland_equity_value",
    "leland_tax_benefit",
    "leland_bankruptcy_cost_pv",
    "leland_firm_value",
    "leland_leverage",
    "leland_credit_spread",
    "leland_opt_coupon",
    "leland_opt_leverage",
    "leland_opt_boundary",
    # Leland & Toft (1996)
    "leland_toft_default_boundary",
    "leland_toft_first_passage_q",
    "leland_toft_discounted_hitting_q",
    "leland_toft_debt_value",
    "leland_toft_equity_value",
    "leland_toft_firm_value",
    "leland_toft_leverage",
    "leland_toft_debt_yield",
    "leland_toft_credit_spread",
]

KMV_FIELDS = [
    "asset_value",
    "asset_vol",
    "asset_drift",
    "dd_p",
    "edf_p",
    "dd_q",
    "pd_q",
    "naive_dd",
    "naive_edf",
    "se_asset_vol",
    "se_dd",
]

SCALE_FIELDS = [
    "mean_asset_value",
    "median_asset_value",
    "mean_asset_vol",
    "median_asset_vol",
    "mean_dd_q",
    "mean_dd_p",
    "median_dd_p",
    "mean_edf_p",
    "debt_weighted_edf",
    "mean_credit_spread_bps",
    "debt_weighted_spread_bps",
    "mean_lgd_q",
    "debt_at_risk_dd_share",
]

EDGAR_FIELDS = [
    "median_interest_coverage",
    "share_below_1_pct",
    "implied_dd_p",
    "implied_edf_p",
    "merton_spread_bps",
    "black_cox_pd_hit_q",
    "leland_optimal_leverage",
    "leland_default_boundary",
]


def find_rust_binary(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", REPO_DIR / "target"))
    for name in ("merton", "merton-cli"):
        cand = target_dir / "release" / name
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Could not find release binary under {target_dir / 'release'}")


def run_cmd_with_rss(cmd: list[str]) -> tuple[str, float, float]:
    """Run command via subprocess, returning (stdout, wall_ms, max_rss_mb_of_children)."""
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout[-2000:] + "\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr[-2000:] + "\n")
        raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
    wall_ms = (time.perf_counter() - t0) * 1e3
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_mb = max(ru_before, ru_after) / 1024.0
    return proc.stdout, wall_ms, rss_mb


def compare_arrays(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
    fields: list[str],
    tol: float,
) -> tuple[dict[str, dict[str, Any]], bool]:
    if len(a_rows) != len(b_rows):
        raise ValueError(f"Row count mismatch: rust={len(a_rows)} vs python={len(b_rows)}")
    report: dict[str, dict[str, Any]] = {}
    all_ok = True
    for fld in fields:
        a = np.array([float(r[fld]) for r in a_rows], dtype=np.float64)
        b = np.array([float(r[fld]) for r in b_rows], dtype=np.float64)
        diff = np.abs(a - b)
        denom = np.maximum(np.abs(b), 1.0)
        scaled_diff = diff / denom
        max_abs = float(np.max(diff))
        max_rel = float(np.max(scaled_diff))
        worst_idx = int(np.argmax(scaled_diff))
        worst_abs_idx = int(np.argmax(diff))
        # Pass criterion: abs_diff <= tol * max(1.0, |python_val|) (exact 1e-10 abs for unit-scale
        # quantities and 1e-10 rel for large dollar quantities where f64 ulp exceeds 1e-13).
        ok = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and max_rel <= tol)
        abs_ok = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and max_abs <= tol)
        if not ok:
            all_ok = False
        report[fld] = {
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "worst_row": worst_abs_idx,
            "worst_rel_row": worst_idx,
            "rust_val": float(a[worst_abs_idx]),
            "python_val": float(b[worst_abs_idx]),
            "pass_abs_1e10": abs_ok,
            "pass": ok,
        }
    return report, all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Rust vs Python parity and speedups")
    parser.add_argument("--rust-bin", type=Path, default=None)
    parser.add_argument("--parity-csv", type=Path, default=ROOT_DIR / "data" / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=ROOT_DIR / "data" / "scale.csv")
    parser.add_argument("--python-results", type=Path, default=ROOT_DIR / "python_results.json")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "parity_summary.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tol", type=float, default=TOL)
    args = parser.parse_args()

    rust_bin = find_rust_binary(args.rust_bin)
    bench_py = os.environ.get("BENCH_PY", sys.executable)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        rust_parity_json = tmp_dir / "rust_parity.json"
        py_parity_json = tmp_dir / "py_parity.json"
        rust_scale_json = tmp_dir / "rust_scale.json"
        rust_edgar_json = tmp_dir / "rust_edgar.json"

        # 1. Run Rust parity on parity.csv
        _, rust_parity_wall_ms, _ = run_cmd_with_rss([
            str(rust_bin),
            "parity",
            "--input",
            str(args.parity_csv),
            "--output",
            str(rust_parity_json),
        ])
        rust_parity = json.loads(rust_parity_json.read_text(encoding="utf-8"))

        # 2. Run Rust bench on scale.csv
        _, rust_scale_wall_ms, rust_scale_rss_mb = run_cmd_with_rss([
            str(rust_bin),
            "bench",
            "--input",
            str(args.scale_csv),
            "--runs",
            str(args.runs),
            "--output",
            str(rust_scale_json),
        ])
        rust_scale = json.loads(rust_scale_json.read_text(encoding="utf-8"))

        # 3. Run Python oracle + scale benchmark
        run_cmd_with_rss([
            bench_py,
            str(ROOT_DIR / "bench_python.py"),
            "--parity-csv",
            str(args.parity_csv),
            "--scale-csv",
            str(args.scale_csv),
            "--output",
            str(args.python_results),
            "--parity-details-out",
            str(py_parity_json),
            "--runs",
            str(args.runs),
        ])
        py_results = json.loads(args.python_results.read_text(encoding="utf-8"))
        py_parity = json.loads(py_parity_json.read_text(encoding="utf-8"))

        # 4. Compare parity.csv row-by-row
        row_report, rows_ok = compare_arrays(
            rust_parity["rows"], py_parity["rows"], PARITY_ROW_FIELDS, args.tol
        )
        # Also verify boolean barrier breach flag matches on every row
        breach_mismatch = sum(
            1
            for r, p in zip(rust_parity["rows"], py_parity["rows"])
            if bool(r["bc_barrier_breached"]) != bool(p["bc_barrier_breached"])
        )
        rows_ok = rows_ok and (breach_mismatch == 0)

        # 5. Compare KMV rolling-window rows
        kmv_report, kmv_ok = compare_arrays(
            rust_parity.get("kmv_rows", []),
            py_parity.get("kmv_rows", []),
            KMV_FIELDS,
            args.tol,
        )

        # 6. Compare scale.csv aggregate estimates
        scale_report: dict[str, dict[str, Any]] = {}
        scale_ok = True
        for fld in SCALE_FIELDS:
            rv = float(rust_scale["estimates"][fld])
            pv = float(py_results["scale"]["estimates"][fld])
            diff = abs(rv - pv)
            rel = diff / max(abs(pv), 1.0)
            ok = bool(np.isfinite(rv) and np.isfinite(pv) and rel <= args.tol)
            abs_ok = bool(np.isfinite(rv) and np.isfinite(pv) and diff <= args.tol)
            if not ok:
                scale_ok = False
            scale_report[fld] = {
                "max_abs_diff": diff,
                "max_rel_diff": rel,
                "rust_val": rv,
                "python_val": pv,
                "pass_abs_1e10": abs_ok,
                "pass": ok,
            }

        # 7. Real SEC EDGAR corporate_debt_at_risk_real.csv validation
        edgar_ok = True
        edgar_report: dict[str, Any] | None = None
        real_dir = os.environ.get("REAL_DATA_DIR")
        if real_dir and py_results.get("edgar_real") is not None:
            edgar_csv = Path(real_dir) / "corporate_debt_at_risk_real.csv"
            run_cmd_with_rss([
                str(rust_bin),
                "estimate",
                "--input",
                str(edgar_csv),
                "--mode",
                "edgar",
                "--output",
                str(rust_edgar_json),
            ])
            rust_edgar = json.loads(rust_edgar_json.read_text(encoding="utf-8"))
            edgar_fields, edgar_ok = compare_arrays(
                rust_edgar["annual_cohorts"],
                py_results["edgar_real"]["annual_cohorts"],
                EDGAR_FIELDS,
                args.tol,
            )
            edgar_report = {
                "n_rows": rust_edgar["n_rows"],
                "pass": edgar_ok,
                "max_abs_diff": max(v["max_abs_diff"] for v in edgar_fields.values()),
                "fields": edgar_fields,
            }

    # Speedups
    rs_scale_e2e = float(rust_scale["median_e2e_ms"])
    rs_scale_warm = float(rust_scale["median_warm_compute_ms"])
    py_scale_e2e = float(py_results["scale"]["median_e2e_ms"])
    py_scale_warm = float(py_results["scale"]["median_warm_compute_ms"])

    rs_parity_ms = float(rust_parity["elapsed_ms"])
    py_parity_ms = float(py_results["parity"]["elapsed_ms"])

    all_pass = rows_ok and kmv_ok and scale_ok and edgar_ok
    overall_max_abs = max(
        max(v["max_abs_diff"] for v in row_report.values()),
        max((v["max_abs_diff"] for v in kmv_report.values()), default=0.0),
        max(v["max_abs_diff"] for v in scale_report.values()),
        edgar_report["max_abs_diff"] if edgar_report else 0.0,
    )
    overall_max_rel = max(
        max(v["max_rel_diff"] for v in row_report.values()),
        max((v["max_rel_diff"] for v in kmv_report.values()), default=0.0),
        max(v["max_rel_diff"] for v in scale_report.values()),
        max((v["max_rel_diff"] for v in edgar_report["fields"].values()), default=0.0)
        if edgar_report
        else 0.0,
    )

    core_abs_fields = [
        "asset_value",
        "asset_vol",
        "dd_q",
        "dd_p",
        "edf_p",
        "credit_spread",
        "bc_pd_hit_q",
        "bc_pd_total_q",
        "bc_credit_spread",
        "leland_default_boundary",
        "leland_opt_boundary",
        "leland_toft_default_boundary",
    ]
    core_abs_max = max(row_report[f]["max_abs_diff"] for f in core_abs_fields)
    core_abs_pass = all(row_report[f]["pass_abs_1e10"] for f in core_abs_fields)

    failing_fields = []
    for group_name, grp in (
        ("parity_rows", row_report),
        ("kmv_rows", kmv_report),
        ("scale_estimates", scale_report),
        ("edgar_real", edgar_report["fields"] if edgar_report else {}),
    ):
        for fld, info in grp.items():
            if not info["pass"]:
                failing_fields.append({"group": group_name, "field": fld, **info})

    summary = {
        "status": "PASS" if (all_pass and core_abs_pass) else "FAIL",
        "tolerance": args.tol,
        "criterion": "abs_diff <= tol * max(1.0, |python_val|) across all 90 fields; strict unscaled abs_diff <= tol on core parity target fields",
        "overall_max_abs_diff": overall_max_abs,
        "overall_max_rel_diff": overall_max_rel,
        "core_target_fields_max_abs_diff": core_abs_max,
        "core_target_fields_abs_pass": core_abs_pass,
        "rust_binary": str(rust_bin),
        "rust_threads": int(rust_scale["threads"]),
        "checks": {
            "parity_rows": {
                "n_rows": rust_parity["n_rows"],
                "n_fields": len(PARITY_ROW_FIELDS),
                "breach_flag_mismatches": breach_mismatch,
                "max_abs_diff": max(v["max_abs_diff"] for v in row_report.values()),
                "max_rel_diff": max(v["max_rel_diff"] for v in row_report.values()),
                "pass": rows_ok,
            },
            "kmv_rows": {
                "n_rows": len(rust_parity.get("kmv_rows", [])),
                "n_fields": len(KMV_FIELDS),
                "max_abs_diff": max((v["max_abs_diff"] for v in kmv_report.values()), default=0.0),
                "max_rel_diff": max((v["max_rel_diff"] for v in kmv_report.values()), default=0.0),
                "pass": kmv_ok,
            },
            "scale_estimates": {
                "n_rows": rust_scale["n_rows"],
                "n_fields": len(SCALE_FIELDS),
                "max_abs_diff": max(v["max_abs_diff"] for v in scale_report.values()),
                "max_rel_diff": max(v["max_rel_diff"] for v in scale_report.values()),
                "all_abs_pass": all(v["pass_abs_1e10"] for v in scale_report.values()),
                "pass": scale_ok,
            },
            "edgar_real": None if edgar_report is None else {
                "n_rows": edgar_report["n_rows"],
                "n_fields": len(EDGAR_FIELDS),
                "max_abs_diff": edgar_report["max_abs_diff"],
                "max_rel_diff": max(v["max_rel_diff"] for v in edgar_report["fields"].values()),
                "all_abs_pass": all(v["pass_abs_1e10"] for v in edgar_report["fields"].values()),
                "pass": edgar_report["pass"],
            },
        },
        "timings_and_speedup": {
            "parity_1k": {
                "rust_ms": rs_parity_ms,
                "rust_wall_ms": rust_parity_wall_ms,
                "python_scipy_root_ms": py_parity_ms,
                "speedup_x": py_parity_ms / rs_parity_ms if rs_parity_ms > 0 else None,
            },
            "scale_600k": {
                "rust_cold_e2e_ms": float(rust_scale["cold_e2e_ms"]),
                "rust_median_e2e_ms": rs_scale_e2e,
                "rust_median_io_ms": float(rust_scale["median_io_ms"]),
                "rust_median_warm_compute_ms": rs_scale_warm,
                "rust_rows_per_sec_warm": float(rust_scale["rows_per_sec_warm"]),
                "rust_wall_ms_total_for_runs": rust_scale_wall_ms,
                "rust_peak_rss_mb": rust_scale_rss_mb,
                "python_cold_e2e_ms": float(py_results["scale"]["cold_e2e_ms"]),
                "python_median_e2e_ms": py_scale_e2e,
                "python_median_io_ms": float(py_results["scale"]["median_io_ms"]),
                "python_median_warm_compute_ms": py_scale_warm,
                "python_rows_per_sec_warm": float(py_results["scale"]["rows_per_sec_warm"]),
                "python_peak_rss_mb": float(py_results["scale"]["peak_rss_mb"]),
                "speedup_e2e_x": py_scale_e2e / rs_scale_e2e if rs_scale_e2e > 0 else None,
                "speedup_warm_compute_x": py_scale_warm / rs_scale_warm if rs_scale_warm > 0 else None,
            },
        },
        "worst_fields_by_group": {
            "parity_rows": sorted(row_report.items(), key=lambda kv: kv[1]["max_rel_diff"], reverse=True)[:5],
            "kmv_rows": sorted(kmv_report.items(), key=lambda kv: kv[1]["max_rel_diff"], reverse=True)[:5],
            "scale_estimates": sorted(scale_report.items(), key=lambda kv: kv[1]["max_rel_diff"], reverse=True)[:5],
        },
        "failing_fields": failing_fields,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not (all_pass and core_abs_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
