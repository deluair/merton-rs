# Data Provenance (`merton-rs`)

## 1. Real Empirical Datasets (`$REAL_DATA_DIR`)

| File | Agency / Source | Coverage & Row Count | Use in `merton-rs` |
|---|---|---|---|
| `fdic_call_reports_real.csv` | FDIC / FFIEC Consolidated Reports of Condition and Income (Call Reports) | 2006-06-30 to 2026-03-31, 20,000 rows (80 quarters, 500 banks; 440 banks / 19,613 rows with $\ge 12$ solvent quarters) | Primary firm-quarter micro-panel for pure-Rust Bharath–Shumway (2008) / KMV rolling 12-quarter estimation, external regulatory validation, and 2026-Q1 multi-model stress sweeps in `examples/real_data_analysis.py` (see [`docs/EMPIRICAL_RESULTS.md`](EMPIRICAL_RESULTS.md)). |
| `bank_wholesale_funding_real.csv` | FDIC / FFIEC Call Reports Wholesale Funding (Fed Funds Purchased, Repo Borrowings, FHLB Advances) | 2025-06-30 to 2026-03-31, 15,000 rows (4,455 banks) | Merged by `(idrssd, report_date)` to quantify short-term wholesale funding reliance in the 2026-Q1 banking profile (`examples/real_data_analysis.py`). |
| `corporate_debt_at_risk_real.csv` | U.S. SEC EDGAR Financial Statement Data Sets (FSDS), aggregated via FinObservatory `corporate_debt_at_risk.parquet` | FY 2009–2025, 17 annual cohorts (1,225 bytes) | Direct end-to-end empirical structural credit calibration (`merton estimate --mode edgar`), TCJA Leland/Leland–Toft counterfactuals (`docs/EMPIRICAL_RESULTS.md`), and cross-language Rust vs. Python parity validation (`<= 1e-10`). |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York Adrian–Crump–Moench (ACM) Fitted Treasury Yield Curve & Term Premia | 1961-06-30 to 2026-11-30 (monthly 1Y–10Y), 15,000 rows | Exact quarter-end 1Y risk-free rate for 2006-Q2–2022-Q1 FDIC Call Reports and annual 10Y benchmark yields in `examples/real_data_analysis.py`. |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury Daily Treasury Par Yield Curve Rates | 2022-06-10 to 2026-12-14, 15,000 rows (14 tenors; 1Y tenor: 1,125 obs, range 2.77%–5.49%, mean 4.36%) | Exact quarter-end 1Y risk-free rate for 2022-Q2–2026-Q1 FDIC Call Reports (`examples/real_data_analysis.py`) and synthetic rate cycle grounding in `benchmarks/generate_data.py`. |
| `cboe_vix_real.csv` | Cboe Global Markets (`VIX`, `VIX9D`, `VVIX` closing indices) | 2003-12-11 to 2026-12-14, 15,000 rows (`VIX`: 5,823 obs, range 9.14%–82.69%, median 16.64%) | Observed market-implied volatility benchmark across 2009–2026 banking & corporate credit cycles (`examples/real_data_analysis.py`) and volatility regime grounding in `benchmarks/generate_data.py`. |

## 2. Deterministic Benchmark & Parity Datasets (`benchmarks/data/`, gitignored)

Generated deterministically by `benchmarks/generate_data.py` with fixed NumPy seed `42` (`np.random.default_rng(42)`):

- **`parity.csv`**: 50 firms × 20 months = **1,000 firm-month rows** (2024-01 to 2025-08). Includes `firm_id`, `period`, `equity`, `equity_vol`, `short_term_debt`, `long_term_debt`, `debt_face` (`= STD + 0.5 * LTD`), `risk_free_rate`, `payout_yield`, `maturity` (1Y–5Y), `asset_drift`, `barrier` (including ~5% protective covenants with `K >= F`), `barrier_growth`, `coupon`, `principal`, `tax_rate`, `bankruptcy_cost`, and `trailing_equity_return`. Exercises Merton (1974) 2×2 inversion, Bharath–Shumway (2008) KMV rolling 12-month panels (450 firm-month windows) and naive DD, Black & Cox (1976), Leland (1994), and Leland & Toft (1996).
- **`scale.csv`**: 5,000 firms × 120 months = **600,000 firm-month rows** (2016-01 to 2025-12). Simulates 10-year monthly GBM asset paths with realistic leverage, volatility, payout, and Treasury rate cycles, priced via exact forward Merton (1974) equations. Gitignored via `.gitignore` (`benchmarks/data/*.csv`) to avoid committing large files to git.
