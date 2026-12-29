# Real-Data Empirical Replication & Provenance (`merton-rs`)

All numbers in this report were computed live on **2026-12-29** by invoking the compiled pure-Rust `merton` CLI binary (`crates/merton-cli`) via [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) on verified public U.S. government and market datasets in `$REAL_DATA_DIR`. Zero synthetic or hardcoded estimates are used anywhere in this document.

## 1. Primary Agency Data Provenance

| Dataset File | Primary Agency / Source | Observed Vintage / Date Span | Raw Rows | Role in Replication |
|---|---|---|---:|---|
| `fdic_call_reports_real.csv` | Federal Deposit Insurance Corporation (FDIC) / FFIEC Consolidated Reports of Condition and Income (Call Reports) | `2006-06-30` to `2026-03-31` (80 quarters; 500 banks) | 20,000 | Primary firm-quarter micro-panel for Bharath–Shumway (2008) / Moody's KMV rolling 12-quarter structural estimation, external regulatory validation, and 2026-Q1 multi-model stress testing. |
| `bank_wholesale_funding_real.csv` | FDIC / FFIEC Call Reports — Schedule RC-E / RC-M Wholesale Funding (Fed Funds Purchased, Repo Borrowings, FHLB Advances) | `2025-06-30` to `2026-03-31` (4,455 banks) | 15,000 | Merged by exact `(idrssd, report_date)` to quantify short-term wholesale funding reliance in the 2026-Q1 institutional profile and risk quartiles. |
| `corporate_debt_at_risk_real.csv` | U.S. Securities and Exchange Commission (SEC) EDGAR Financial Statement Data Sets (FSDS), aggregated via FinObservatory `corporate_debt_at_risk.parquet` | FY 2009–2025 (17 annual cohorts; 350–5,233 eligible corporate filers/year) | 17 | Direct non-financial corporate structural credit cycle calibration (`merton estimate --mode edgar`) and Leland (1994) / Leland–Toft (1996) TCJA tax-rate counterfactuals. |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury — Daily Treasury Par Yield Curve Rates (14 tenors) | `2022-06-10` to `2026-12-14` | 15,000 | Exact quarter-end 1-year Treasury par yield ($r = \ln(1+y_{1Y})$) matched to 2022-Q2 through 2026-Q1 FDIC Call Reports. |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York — Adrian–Crump–Moench (ACM) Fitted Treasury Yield Curve & Term Premia | `1961-06-30` to `2026-11-30` (monthly 1Y–10Y) | 15,000 | Exact quarter-end 1-year fitted Treasury yield for 2006-Q2 through 2022-Q1 FDIC Call Reports, plus annual 10Y benchmark yields for SEC EDGAR cohorts. |
| `cboe_vix_real.csv` | Cboe Global Markets — Volatility Index (`VIX`, `VIX9D`, `VVIX` daily closes) | `2003-12-11` to `2026-12-14` (5,823 `VIX` trading days) | 15,000 | Observed annual-mean and quarter-end market-implied equity volatility benchmark alongside structural credit-cycle indicators. |

## 2. Study I: U.S. Commercial Banking Structural Credit Risk (FDIC Call Reports, 2006–2026)

### 2.1 Econometric Specification & Pure-Rust KMV Execution

From the 20,000 raw FDIC Call Report rows, we retain every institution with valid solvent balance sheets (`total_assets > total_equity > 0`), strictly positive equity variation, and at least 12 quarterly observations, yielding **440 unique U.S. commercial banks** and **19,613 bank-quarters**. For each bank $i$ and quarter $t$, book equity is $E_{i,t} = \text{total\_equity}_{i,t}$, total debt face value (regulatory solvency default barrier) is $F_{i,t} = \text{total\_assets}_{i,t} - \text{total\_equity}_{i,t}$, and the continuously compounded risk-free rate $r_t = \ln(1 + y_{1Y,t})$ is matched by exact quarter-end date to U.S. Treasury 1Y par yields (2022-Q2–2026-Q1) and NY Fed ACM 1Y fitted Treasury yields (2006-Q2–2022-Q1).

Running `merton estimate --mode kmv --window 12 --ppy 4 --horizon 1.0` across all **14,773 rolling 12-quarter bank windows** completed in **37.82 ms** (5.95 ms CSV I/O + 31.87 ms compute on 16 threads), averaging **8.17 KMV fixed-point iterations** per window to tolerance `1e-12` (maximum cross-check discrepancy vs. `merton parity --window 12 --ppy 4`: `2.22e-15`):

- **Panel-wide KMV Asset Volatility ($\hat{\sigma}_A$):** mean **13.91%**, median **10.11%**, mean asymptotic SE **3.11%**.
- **Panel-wide Distance-to-Default:** mean $\text{DD}_Q = 2.65$, mean $\text{DD}_P = 3.99$ (median **2.37**, mean Delta-method SE **1.19**), Bharath–Shumway Naive DD mean **4.98**.
- **Panel-wide Expected Default Frequency & Debt-at-Risk:** equal-weighted mean $\text{EDF}_P = 7.39\%$, liability-weighted $\text{EDF}_P = 7.77\%$, liability share with $\text{DD}_P < 1$ (**Debt-at-Risk**) = **15.66%**.

### 2.2 Table 1 — 18-Year U.S. Banking Credit Cycle (Pure-Rust 12-Quarter Rolling KMV, 2009–2026)

| Year | Bank-Qtrs | Unique Banks | Cboe VIX (Mean) | 1Y Treasury (%) | Median $\hat{\sigma}_A$ (%) | Median $\text{DD}_Q$ | Median $\text{DD}_P$ | Mean $\text{EDF}_P$ (%) | Liability-Wtd $\text{EDF}_P$ (%) | Debt-at-Risk ($\text{DD}_P<1$, %) | Median Tier 1 Lev (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2009 | 205 | 104 | 31.48 | 0.49 | 22.56 | 0.14 | 2.35 | 6.73 | 4.71 | 7.89 | 10.99 |
| 2010 | 785 | 256 | 22.55 | 0.32 | 20.30 | 0.28 | 2.30 | 6.36 | 5.48 | 10.24 | 10.73 |
| 2011 | 1,137 | 308 | 24.20 | 0.22 | 15.29 | 0.57 | 2.33 | 7.41 | 16.18 | 32.17 | 11.13 |
| 2012 | 1,207 | 313 | 17.80 | 0.24 | 11.06 | 0.98 | 2.51 | 7.97 | 14.85 | 34.22 | 11.12 |
| 2013 | 1,177 | 303 | 14.23 | 0.16 | 9.23 | 1.23 | 2.63 | 7.88 | 10.81 | 22.50 | 11.01 |
| 2014 | 1,162 | 307 | 14.18 | 0.16 | 8.73 | 1.30 | 2.66 | 6.83 | 7.98 | 14.83 | 10.81 |
| 2015 | 1,121 | 292 | 16.67 | 0.42 | 8.46 | 1.34 | 2.77 | 5.78 | 9.20 | 21.04 | 10.60 |
| 2016 | 1,038 | 268 | 15.83 | 0.65 | 8.08 | 1.31 | 2.81 | 4.70 | 9.33 | 23.75 | 10.32 |
| 2017 | 959 | 248 | 11.09 | 1.33 | 7.90 | 1.38 | 2.63 | 5.09 | 7.29 | 18.94 | 10.44 |
| 2018 | 846 | 226 | 16.64 | 2.39 | 7.76 | 1.51 | 2.54 | 6.38 | 3.91 | 7.58 | 10.64 |
| 2019 | 762 | 199 | 15.39 | 1.94 | 7.80 | 1.56 | 2.66 | 5.48 | 2.67 | 3.74 | 10.83 |
| 2020 | 704 | 185 | 29.25 | 0.17 | 10.74 | 0.94 | 2.32 | 5.49 | 4.62 | 7.09 | 10.04 |
| 2021 | 688 | 177 | 19.66 | 0.16 | 12.06 | 0.75 | 2.19 | 5.62 | 5.65 | 10.08 | 9.76 |
| 2022 | 684 | 179 | 25.64 | 3.33 | 13.33 | 0.64 | 1.60 | 10.82 | 6.66 | 13.63 | 10.35 |
| 2023 | 687 | 179 | 16.85 | 5.07 | 9.95 | 1.00 | 1.45 | 14.28 | 12.04 | 26.49 | 10.72 |
| 2024 | 708 | 185 | 15.55 | 4.57 | 9.01 | 1.23 | 1.65 | 13.09 | 12.93 | 22.66 | 10.87 |
| 2025 | 723 | 189 | 18.93 | 3.79 | 8.31 | 1.39 | 2.19 | 8.72 | 9.39 | 14.79 | 11.05 |
| 2026 | 180 | 180 | 18.72 | 3.68 | 8.49 | 1.49 | 2.30 | 7.17 | 6.87 | 11.83 | 11.18 |

**Observed Economic Regimes in Table 1:**

1. **Post-GFC Distress Wave (2009–2012):** Implied bank asset volatility peaked at **22.56%** (2009) and **20.30%** (2010), compressing median $\text{DD}_Q$ to **0.14–0.28** and lifting liability-weighted $\text{EDF}_P$ to **16.18%** (2011) with **34.22%** of banking liabilities in Debt-at-Risk ($\text{DD}_P < 1$) by 2012.
2. **Basel III Stabilization & Expansion (2014–2019):** Median $\hat{\sigma}_A$ fell monotonically to **7.76%–7.80%** (2018–2019), median $\text{DD}_Q$ climbed to **1.56** (2019), and liability-weighted $\text{EDF}_P$ hit its cycle trough of **2.67%** (Debt-at-Risk down to **3.74%**).
3. **COVID Balance-Sheet Expansion & 2022–2023 Rate-Shock Regional Bank Stress:** Pandemic deposit inflows pushed median Tier 1 leverage to a sample low of **9.76%** (2021) while median $\hat{\sigma}_A$ jumped to **13.33%** (2022). During the 2023 Fed tightening / regional bank turmoil (1Y Treasury mean **5.07%**), median $\text{DD}_P$ fell to an 18-year trough of **1.45**, equal-weighted $\text{EDF}_P$ surged to **14.28%**, and Debt-at-Risk jumped **7.1×** from 2019 to **26.49%**.
4. **2025–2026-Q1 Normalization:** As balance-sheet volatility eased back to **8.31%–8.49%** and median Tier 1 leverage rebuilt to **11.18%**, median $\text{DD}_P$ recovered to **2.30** and Debt-at-Risk declined to **11.83%**.

### 2.3 Table 2 — External Validation Against Independent FDIC Regulatory & Performance Metrics

To verify that `merton-rs` KMV estimates capture genuine balance-sheet solvency rather than mechanical artifacts, Table 2 reports Spearman rank correlations ($\rho_s$) between KMV Distance-to-Default and independent FDIC Call Report regulatory capital and profitability ratios not supplied to the structural solver:

| Structural Risk Metric vs. Independent FDIC Variable | Full Panel (2009–2026) $\rho_s$ | Full Panel $t$-stat ($n$) | 2026-Q1 Cross-Section $\rho_s$ | 2026-Q1 $t$-stat ($n$) |
|---|---:|---:|---:|---:|
| KMV $\text{DD}_Q$ vs. Tier 1 Leverage Ratio (%) | +0.3536 | +45.95 (14,773) | +0.4271 | +6.30 (180) |
| KMV $\text{DD}_P$ vs. Tier 1 Leverage Ratio (%) | +0.2184 | +27.20 (14,773) | +0.3130 | +4.40 (180) |
| Bharath–Shumway Naive DD vs. Tier 1 Leverage Ratio (%) | +0.3199 | +41.04 (14,773) | +0.4223 | +6.22 (180) |
| KMV $\text{DD}_Q$ vs. Total Risk-Based Capital Ratio (%) | +0.1921 | +22.87 (13,644) | +0.2073 | +2.30 (120) |
| KMV $\text{DD}_P$ vs. Total Risk-Based Capital Ratio (%) | +0.1031 | +12.10 (13,644) | +0.0639 | +0.70 (120) |
| KMV $\text{DD}_P$ vs. Annualized ROA (%) | +0.1680 | +20.71 (14,773) | +0.1980 | +2.69 (180) |
| KMV $\text{DD}_P$ vs. Bharath–Shumway Naive DD | +0.4205 | +56.32 (14,773) | +0.4756 | +7.21 (180) |
| KMV $\text{DD}_P$ vs. Nonaccrual Loans / Net Loans (%) | -0.0162 | -1.31 (6,540) | -0.0229 | -0.29 (164) |

#### Table 2B — 2026-Q1 Cross-Sectional Quartile Validation ($n = 180$ Active Banks, Sorted by KMV $\text{DD}_Q$)

| Risk Quartile | Banks ($n$) | Median $\text{DD}_Q$ | Median $\text{DD}_P$ | Median $\hat{\sigma}_A$ (%) | Mean $\text{EDF}_P$ (%) | Median Tier 1 Lev (%) | Median Total RBC (%) | Median NPL (%) | Mean Wholesale Funding (% Liab) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 45 | 0.42 | 1.26 | 15.97 | 20.57 | 9.86 | 14.26 | 0.28 | 4.74 |
| Q2 | 45 | 1.14 | 2.16 | 9.50 | 5.64 | 11.27 | 14.44 | 0.06 | 5.19 |
| Q3 | 45 | 1.76 | 2.54 | 6.06 | 2.10 | 10.86 | 13.86 | 0.39 | 5.74 |
| Q4 | 45 | 3.59 | 4.37 | 4.77 | 0.39 | 13.95 | 16.65 | 0.78 | 4.42 |

*(Note: Q1 = lowest Distance-to-Default / highest structural risk; Q4 = highest Distance-to-Default / safest capitalization. Medians are reported for regulatory capital and NPL ratios to prevent niche trust/de-novo outliers from distorting means.)*

### 2.4 Table 3 — Institution-Level 2026-Q1 Multi-Model Structural Profile (12 Largest Banks in Sample)

Feeding the 180 active 2026-Q1 banks' KMV-estimated $(V_i, \hat{\sigma}_{A,i}, \hat{\mu}_{A,i})$ (aggregate assets **$296.13B**, aggregate liabilities **$265.51B**, matched to 2026-03-31 U.S. Treasury 1Y par yield **3.68%** / continuous **3.614%** and Cboe VIX close **25.25**) through `merton parity` completed in **1.45 ms** (mean Merton spread **179.67 bps**, mean Black–Cox total default probability **13.66%**, mean Leland optimal leverage **80.34%** across all 180 banks):

| Bank Name (FDIC Call Report) | State | Assets ($B) | Tier 1 Lev (%) | Wholesale Fund (% Liab) | NPL (%) | KMV $\hat{\sigma}_A$ (%) | $\text{DD}_Q$ | $\text{DD}_P$ | $\text{EDF}_P$ (%) | Merton Spread (bps) | Black–Cox $\text{PD}_{\text{tot}}^Q$ (%) | Leland $L^*$ (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BANKUNITED, NATIONAL ASSOCIATION | FL | 35.34 | 9.41 | 5.5 | 1.15 | 2.95 | 3.30 | 2.13 | 1.66 | 0.0 | 0.05 | 95.98 |
| AMERIPRISE BANK, FSB | MN | 25.51 | 7.28 | 0.0 | 0.13 | 4.25 | 1.43 | 2.09 | 1.84 | 14.5 | 7.69 | 93.11 |
| TRISTATE CAPITAL BANK | PA | 23.25 | 7.45 | 0.0 | 0.37 | 6.22 | 1.13 | 2.40 | 0.82 | 38.9 | 12.82 | 88.42 |
| LIVE OAK BANKING COMPANY | NC | 15.23 | 7.81 | 0.0 | 4.21 | 4.00 | 2.05 | 4.51 | 0.00 | 3.0 | 2.04 | 93.70 |
| NBH BANK | CO | 12.56 | 10.17 | 0.2 | 0.32 | 14.95 | 0.79 | 1.26 | 10.30 | 173.3 | 21.61 | 69.84 |
| FIRST FOUNDATION BANK | CA | 11.34 | 9.10 | 13.8 | 0.57 | 7.36 | 1.31 | 0.33 | 36.96 | 32.1 | 9.56 | 85.69 |
| STELLAR BANK | TX | 10.89 | 10.86 | 1.5 | 0.81 | 3.50 | 4.78 | 4.03 | 0.00 | 0.0 | 0.00 | 94.82 |
| CHARLES SCHWAB TRUST BANK | TX | 10.42 | 10.54 | 0.0 | — | 9.62 | 0.64 | -0.02 | 50.76 | 146.9 | 26.23 | 80.42 |
| RBC BANK (GEORGIA), NATIONAL ASSOCIATION | GA | 8.79 | 10.81 | 0.0 | 0.49 | 7.18 | 1.52 | 2.79 | 0.26 | 19.7 | 6.45 | 86.11 |
| CROSS RIVER BANK | NJ | 8.71 | 12.82 | 5.8 | 4.42 | 8.37 | 1.50 | 1.33 | 9.25 | 24.0 | 6.72 | 83.29 |
| THIRD COAST BANK | TX | 6.58 | 11.84 | 0.1 | 0.56 | 12.39 | 0.92 | 2.21 | 1.35 | 114.9 | 17.98 | 74.58 |
| SMARTBANK | TN | 5.90 | 9.88 | 0.2 | 0.27 | 4.70 | 2.52 | 3.59 | 0.02 | 0.9 | 0.58 | 92.07 |

### 2.5 Table 4 — 2026-Q1 Macroprudential Credit-Cycle Stress Sweep & Vasicek (2002) 99.9% Tail Risk

We stress-test all **180 real 2026-Q1 U.S. banks** ($265.51B in total liabilities) under the standard three-scenario macroprudential grid (`baseline`, `moderate_recession`: $\Delta\ln V=-20\%,\;1.4\times\sigma,\;-100\text{ bp } r$, and `severe_crisis`: $\Delta\ln V=-40\%,\;2.0\times\sigma,\;-200\text{ bp } r$). Panel A executes `merton estimate --mode stress` using exact bank-level KMV $(V_i, \hat{\sigma}_{A,i}, \hat{\mu}_{A,i})$; Panel B compares Merton (1974), Black–Cox (1976), and Leland (1994) via `merton stress --model <model>`:

| Panel / Model | Scenario | Breached | Median DD | Mean $\text{EDF}_P$ (%) | Liability-Wtd Spread (bps) | Expected Loss ($B) | Vasicek 99.9% VaR ($B) | Vasicek 99.9% ES ($B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Panel A:** Exact KMV Merton | `baseline` | 0 | 2.30 | 7.17 | 103.3 | 1.43 | 4.26 | 4.57 |
| **Panel A:** Exact KMV Merton | `moderate_recession` | 0 | -0.22 | 53.27 | 1253.5 | 24.98 | 33.47 | 33.75 |
| **Panel A:** Exact KMV Merton | `severe_crisis` | 0 | -1.36 | 78.26 | 3294.9 | 70.32 | 75.68 | 75.79 |
| **Panel B:** CLI `stress --model merton` | `baseline` | 0 | 2.47 | 4.99 | 49.1 | 0.90 | 3.22 | 3.52 |
| **Panel B:** CLI `stress --model merton` | `moderate_recession` | 0 | -0.17 | 51.33 | 937.4 | 18.97 | 29.30 | 29.55 |
| **Panel B:** CLI `stress --model merton` | `severe_crisis` | 0 | -1.25 | 82.47 | 2915.6 | 64.92 | 69.73 | 69.76 |
| **Panel B:** CLI `stress --model black-cox` | `baseline` | 0 | 2.47 | 5.14 | 220.8 | 3.19 | 17.22 | 19.68 |
| **Panel B:** CLI `stress --model black-cox` | `moderate_recession` | 0 | -0.19 | 52.26 | 4590.6 | 76.66 | 118.67 | 119.76 |
| **Panel B:** CLI `stress --model black-cox` | `severe_crisis` | 87 | -0.05 | 90.14 | 8698.1 | 154.19 | 156.24 | 156.25 |
| **Panel B:** CLI `stress --model leland` | `baseline` | 78 | 1.12 | 57.93 | 374.2 | 61.91 | 71.66 | 72.62 |
| **Panel B:** CLI `stress --model leland` | `moderate_recession` | 135 | -2.15 | 82.06 | 761.5 | 115.77 | 120.44 | 120.78 |
| **Panel B:** CLI `stress --model leland` | `severe_crisis` | 135 | -2.93 | 82.14 | 1202.4 | 149.80 | 156.46 | 156.88 |

*(Note: Because commercial banks operate at ~88–90% book leverage, a uniform $-20\%$ or $-40\%$ unhedged asset shock wipes out accounting equity across most institutions, explaining the rapid non-linear escalation in Expected Loss and Vasicek 99.9% tail risk from baseline to crisis—illustrating why bank macroprudential stress tests target smaller asset shocks of 2%–8% of RWA or require Tier 1 capital buffers.)*

## 3. Study II: U.S. Non-Financial Corporate Debt-at-Risk (SEC EDGAR FSDS, FY 2009–2025)

### 3.1 Table 5 — Direct Pure-Rust Calibration (`merton estimate --mode edgar`)

Running `merton estimate --input $REAL_DATA_DIR/corporate_debt_at_risk_real.csv --mode edgar` across all **17 annual SEC EDGAR FSDS cohorts** completed in **0.083 ms** (0.051 ms I/O + 0.032 ms compute). Across FY 2009–2025, mean implied $\text{DD}_P = 0.9281$, mean $\text{EDF}_P = 26.20\%$, mean Merton spread $= 687.35\text{ bps}$, mean Leland optimal default boundary $V_B^* = 32.08$, and mean Leland optimal leverage $L^* = 47.57\%$:

| Fiscal Year | Eligible Filers | Covered Filers | Median ICR | ICR $<1$ (%) | Neg. EBIT (%) | Cboe VIX (Mean) | ACM 10Y (%) | Implied $\text{DD}_P$ | Implied $\text{EDF}_P$ (%) | Merton Spread (bps) | Black–Cox 5Y $\text{PD}_{\text{hit}}^Q$ (%) | Leland $L^*$ (%) | Leland $V_B^*$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2009 | 350 | 196 | 5.661 | 15.82 | 12.76 | 31.48 | 3.78 | 3.5615 | 0.02 | 0.21 | 4.68 | 54.94 | 74.67 |
| 2010 | 1,028 | 628 | 5.974 | 12.10 | 8.76 | 22.55 | 3.41 | 3.9157 | 0.00 | 0.05 | 2.84 | 56.24 | 81.33 |
| 2011 | 4,773 | 2,407 | 1.913 | 42.75 | 37.27 | 24.20 | 2.93 | 1.1462 | 12.59 | 248.84 | 47.17 | 48.06 | 33.74 |
| 2012 | 5,204 | 2,584 | 1.508 | 46.63 | 40.75 | 17.80 | 1.78 | 0.9077 | 18.20 | 395.51 | 54.58 | 47.34 | 30.38 |
| 2013 | 5,233 | 2,607 | 1.321 | 47.76 | 41.81 | 14.23 | 2.48 | 0.8077 | 20.96 | 473.10 | 57.58 | 47.15 | 29.10 |
| 2014 | 5,166 | 2,584 | 1.032 | 49.88 | 44.16 | 14.18 | 2.60 | 0.6476 | 25.86 | 623.35 | 62.54 | 46.78 | 27.06 |
| 2015 | 4,888 | 2,450 | 0.690 | 51.51 | 47.06 | 16.67 | 2.20 | 0.4643 | 32.12 | 833.44 | 68.01 | 46.51 | 24.95 |
| 2016 | 4,527 | 2,254 | 0.544 | 52.48 | 47.56 | 15.83 | 1.90 | 0.3819 | 35.13 | 945.13 | 70.52 | 46.35 | 24.00 |
| 2017 | 4,475 | 2,254 | 0.687 | 52.13 | 46.01 | 11.09 | 2.38 | 0.4575 | 32.37 | 845.44 | 68.36 | 46.41 | 24.80 |
| 2018 | 4,367 | 2,166 | 0.860 | 50.60 | 45.61 | 16.64 | 2.90 | 0.5570 | 28.88 | 720.99 | 65.22 | 46.66 | 26.01 |
| 2019 | 4,244 | 2,082 | 0.241 | 53.89 | 48.90 | 15.39 | 2.09 | 0.3487 | 36.36 | 999.89 | 71.79 | 46.13 | 23.51 |
| 2020 | 4,265 | 2,069 | -1.198 | 62.25 | 56.84 | 29.25 | 0.84 | 0.2906 | 38.57 | 1144.65 | 75.28 | 44.92 | 22.05 |
| 2021 | 4,660 | 2,207 | -0.260 | 54.87 | 51.16 | 19.66 | 1.54 | 0.3416 | 36.63 | 1016.67 | 72.23 | 45.98 | 23.32 |
| 2022 | 4,542 | 2,090 | -0.614 | 55.79 | 52.34 | 25.64 | 3.04 | 0.3350 | 36.88 | 1032.43 | 72.63 | 45.84 | 23.15 |
| 2023 | 4,283 | 1,982 | -0.265 | 55.80 | 51.06 | 16.85 | 4.00 | 0.3349 | 36.89 | 1032.65 | 72.64 | 45.84 | 23.15 |
| 2024 | 3,999 | 634 | 0.427 | 53.15 | 48.42 | 15.55 | 4.23 | 0.3542 | 36.16 | 987.34 | 71.45 | 46.25 | 23.65 |
| 2025 | 3,327 | 438 | 1.575 | 47.49 | 43.38 | 18.93 | 4.28 | 0.9261 | 17.72 | 385.23 | 54.36 | 47.19 | 30.50 |

*(Note on SEC EDGAR coverage vintage: FY 2024–2025 covered-filer counts reflect partial XBRL filing completeness in the latest FinObservatory SEC EDGAR FSDS extract (`coverage_rate_pct` = 15.85% in FY 2024 and 13.17% in FY 2025 vs. 46.0%–50.4% in FY 2011–2023). Peak corporate distress occurred in FY 2020: median ICR plunged to `-1.198`, 62.25% of covered filers had ICR $< 1$, implied $\text{EDF}_P$ peaked at **38.57%**, and Merton spread reached **1144.65 bps**.)*

### 3.2 Table 6 — Leland (1994) & Leland–Toft (1996) TCJA Tax-Rate & Covenant Counterfactuals

Evaluated via direct Rust CLI invocations (`merton leland --optimize [--protected]` and `merton leland-toft --maturity 5 --optimize`) at the observed SEC EDGAR cohort parameters ($r = 4\%,\;\delta = 1\%,\;\alpha = 35\%$):

| Policy / Regime Specification | Cohort $V$ | Cohort $\sigma_A$ (%) | Tax $\tau$ (%) | Covenant | Leland $L^*$ (%) | Leland $V_B^*$ | Leland Spread (bps) | Leland Firm $v^*$ | Leland–Toft 5Y $L^*$ (%) | Leland–Toft 5Y $V_B^*$ | Leland–Toft 5Y Spread (bps) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| FY 2017 Pre-TCJA (Actual tau=35%) | 122.18 | 40.85 | 35 | Unprotected | 62.46 | 35.40 | 404.9 | 141.24 | 72.64 | 68.11 | 1096.3 |
| FY 2017 Post-TCJA Counterfactual (tau=21%) | 122.18 | 40.85 | 21 | Unprotected | 46.41 | 24.80 | 284.9 | 128.77 | 16.47 | 13.77 | 34.6 |
| FY 2020 COVID Shock (Unprotected, tau=21%) | 117.50 | 44.90 | 21 | Unprotected | 44.92 | 22.05 | 345.9 | 123.36 | 14.93 | 11.34 | 47.4 |
| FY 2020 COVID Shock (Protected Covenant, tau=21%) | 117.50 | 44.90 | 21 | Protected | 2.72 | 3.54 | 42.4 | 117.70 | — | — | — |
| FY 2025 Latest Cohort (Actual tau=21%) | 144.36 | 39.00 | 21 | Unprotected | 47.19 | 30.50 | 258.8 | 152.47 | 17.50 | 17.74 | 30.7 |
| FY 2025 Pre-TCJA Counterfactual (tau=35%) | 144.36 | 39.00 | 35 | Unprotected | 62.94 | 42.91 | 368.9 | 167.47 | 73.69 | 83.17 | 1072.8 |

Cutting the federal corporate tax rate from 35% to 21% under the 2017 Tax Cuts and Jobs Act (TCJA) reduces optimal perpetual tax-shield leverage $L^*$ by **16.05 percentage points** on the FY 2017 cohort (from **62.46%** to **46.41%**) and by **15.75 percentage points** on the FY 2025 cohort (**62.94%** vs. **47.19%**), lowering optimal perpetual credit spreads by **120.0 bps** (FY 2017) and **110.1 bps** (FY 2025). Imposing a positive net-worth covenant (`--protected`) in the FY 2020 COVID shock ($\sigma_A = 44.90\%$) makes high leverage prohibitively costly, slashing optimal perpetual leverage from **44.92%** to **2.72%**, lowering the optimal dollar default boundary from **22.05** to **3.54**, and compressing perpetual credit spreads from **345.9 bps** to **42.4 bps**.

## 4. Numerical Convergence, Parity & Execution Performance

| Rust CLI Workload | Real Dataset | Rows / Windows | Threads | Elapsed (ms) | Convergence / Parity Diagnostic |
|---|---|---:|---:|---:|---|
| `merton estimate --mode kmv --window 12 --ppy 4` | FDIC Call Reports + ACM/UST 1Y | 19,613 rows / 14,773 windows | 16 | 37.82 | Mean 8.17 KMV iters; tol `1e-12`; parity vs `merton parity`: `2.22e-15` |
| `merton parity` (Merton + BS Naive + Black–Cox + Leland + LT) | 2026-Q1 FDIC Bank Cross-Section | 180 banks | 16 | 1.45 | All 180 banks solved; max residual `0.00e+00` |
| `merton estimate --mode stress` (3 scenarios + Vasicek 99.9%) | 2026-Q1 FDIC Bank Cross-Section | 180 banks × 3 | 16 | 1.05 | Exact KMV $(V, \sigma_A, \mu_A)$ stress sweep |
| `merton estimate --mode edgar` | SEC EDGAR FSDS Debt-at-Risk | 17 annual cohorts | 16 | 0.083 | Merton + Black–Cox + Leland optimal capital solved for FY 2009–2025 |

## 5. Reproducibility

```bash
cargo build --release
python3 examples/real_data_analysis.py
```

The script reads directly from `$REAL_DATA_DIR`, stages all intermediate CSV/JSON payloads inside an OS temporary directory (keeping `benchmarks/data/` gitignored and committing zero >1 MB CSVs), runs the compiled pure-Rust `merton` executable, prints all summary tables to stdout, and regenerates this file.
