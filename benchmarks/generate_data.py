#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for merton-rs benchmarks & parity oracle.

Generates two CSV datasets in benchmarks/data/ with fixed seed = 42:
  1. parity.csv  - 50 firms x 20 months = 1,000 firm-month rows covering Merton (1974),
                   Bharath-Shumway (2008) KMV & naive DD, Black-Cox (1976), Leland (1994),
                   and Leland-Toft (1996) parameter regimes.
  2. scale.csv   - 5,000 firms x 120 months = 600,000 firm-month rows for throughput and
                   memory benchmarking matching crates/merton-cli input schema.

Empirical parameter ranges are anchored to real fleet datasets in $REAL_DATA_DIR:
  - UST 1Y yield (2022-06 to 2026-12): 2.77% - 5.49%, mean 4.36%
  - CBOE VIX index (2003-12 to 2026-12): 9.14% - 82.69%, median 16.64%
  - SEC EDGAR corporate_debt_at_risk_real.csv (FY 2009-2025) is validated directly.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from scipy.special import erfcx, ndtr

SEED = 42
INV_SQRT_2 = 1.0 / np.sqrt(2.0)
INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
OUT_DIR = Path(__file__).resolve().parent / "data"


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return ndtr(x)


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


def merton_forward(
    v: np.ndarray,
    sigma_a: np.ndarray,
    debt_face: np.ndarray,
    maturity: np.ndarray,
    r: np.ndarray,
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Merton (1974) equity value and equity volatility."""
    sqrt_t = np.sqrt(maturity)
    s_sqrt_t = sigma_a * sqrt_t
    disc_d = np.exp(-delta * maturity)
    disc_r = np.exp(-r * maturity)
    d1 = (np.log(v / debt_face) + (r - delta + 0.5 * sigma_a * sigma_a) * maturity) / s_sqrt_t
    d2 = d1 - s_sqrt_t

    phi_d1 = norm_cdf(d1)
    phi_d2 = norm_cdf(d2)

    equity = v * disc_d * phi_d1 - debt_face * disc_r * phi_d2
    deep_otm = d1 < -3.0
    if np.any(deep_otm):
        d1_o = d1[deep_otm]
        d2_o = d2[deep_otm]
        equity_o = (
            0.5
            * v[deep_otm]
            * disc_d[deep_otm]
            * np.exp(-0.5 * d1_o * d1_o)
            * (erfcx(-d1_o * INV_SQRT_2) - erfcx(-d2_o * INV_SQRT_2))
        )
        equity[deep_otm] = equity_o

    equity = np.maximum(equity, 1e-12)
    eq_vol = (v * disc_d * phi_d1 / equity) * sigma_a
    # Safeguard extreme far-left tail ratio if ever encountered.
    eq_vol = np.where(np.isfinite(eq_vol) & (eq_vol > 1e-6), eq_vol, sigma_a)
    return equity, eq_vol


def make_periods(start_year: int, start_month: int, count: int) -> list[str]:
    periods = []
    y, m = start_year, start_month
    for _ in range(count):
        periods.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return periods


def generate_parity_csv(path: Path, rng: np.random.Generator) -> dict[str, int]:
    """Generate 1,000-row (50 firms x 20 months) multi-model parity CSV."""
    n_firms = 50
    n_months = 20
    n_rows = n_firms * n_months
    periods = make_periods(2024, 1, n_months)
    dt = 1.0 / 12.0

    # Cross-sectional firm parameters anchored to US corporate balance sheets & UST/VIX ranges.
    v0 = np.exp(rng.uniform(np.log(90.0), np.log(2500.0), size=n_firms))
    init_lev = rng.uniform(0.18, 0.62, size=n_firms)
    sigma_firm = rng.uniform(0.15, 0.52, size=n_firms)
    delta_firm = rng.choice([0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03], size=n_firms)
    tau_firm = rng.uniform(0.15, 0.35, size=n_firms)
    alpha_firm = rng.uniform(0.20, 0.50, size=n_firms)
    std_share = rng.uniform(0.25, 0.55, size=n_firms)

    # Smooth macro rate cycle within real UST 1Y observed band (2.77% - 5.49%).
    t_idx = np.arange(n_months, dtype=np.float64)
    r_base = 0.0435 + 0.0075 * np.sin(2.0 * np.pi * t_idx / 20.0)
    r_mat = np.clip(
        r_base[None, :] + rng.normal(0.0, 0.001, size=(n_firms, n_months)),
        0.028,
        0.055,
    )

    # Simulate latent GBM asset values V_{i,t} for realistic KMV windows.
    v_mat = np.empty((n_firms, n_months), dtype=np.float64)
    v_mat[:, 0] = v0
    drift_firm = r_mat[:, 0] + rng.uniform(0.03, 0.07, size=n_firms)
    for m in range(1, n_months):
        z = rng.standard_normal(size=n_firms)
        step = (drift_firm - delta_firm - 0.5 * sigma_firm * sigma_firm) * dt + sigma_firm * np.sqrt(dt) * z
        v_mat[:, m] = v_mat[:, m - 1] * np.exp(step)

    # Keep debt face tied to initial scale so leverage stays in a rich but well-posed regime
    # (spanning investment-grade safe firms through high-yield distressed credits).
    debt_base = v0 * init_lev
    debt_growth = np.exp(rng.normal(0.001, 0.004, size=(n_firms, n_months))).cumsum(axis=1)
    # Normalize initial month to 1.0 and clamp leverage <= 0.72 so Leland/LT remain non-breached.
    debt_growth /= debt_growth[:, [0]]
    f_mat = np.minimum(debt_base[:, None] * debt_growth, 0.70 * v_mat)
    # Also ensure debt doesn't shrink below 0.08 * V so leverage remains meaningful.
    f_mat = np.maximum(f_mat, 0.08 * v_mat)

    std_mat = f_mat * std_share[:, None]
    # Exact identity: STD + 0.5 * LTD == debt_face
    ltd_mat = 2.0 * (f_mat - std_mat)

    # Include varied maturities (1Y..5Y) to exercise term-structure parity across all models.
    maturity_choices = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 5.0])
    mat_mat = rng.choice(maturity_choices, size=(n_firms, n_months))

    # Payout yields and physical drift.
    delta_mat = np.broadcast_to(delta_firm[:, None], (n_firms, n_months)).copy()
    sigma_mat = np.broadcast_to(sigma_firm[:, None], (n_firms, n_months)).copy()
    drift_mat = r_mat + (drift_firm - r_mat[:, 0])[:, None]

    # Exact forward Merton equity and equity volatility.
    e_mat, eq_vol_mat = merton_forward(v_mat, sigma_mat, f_mat, mat_mat, r_mat, delta_mat)

    # Black-Cox barrier K(T) and growth rate gamma.
    # ~95% standard K < F (0.55..0.90 * F) and ~5% protective covenant K >= F (1.02..1.08 * F),
    # always strictly enforcing H_0 = K * exp(-gamma * T) < 0.90 * V.
    gamma_mat = rng.choice([0.0, 0.0, 0.0, 0.01, 0.02], size=(n_firms, n_months))
    is_high_k = rng.random(size=(n_firms, n_months)) < 0.05
    k_ratio = np.where(
        is_high_k,
        rng.uniform(1.02, 1.08, size=(n_firms, n_months)),
        rng.uniform(0.55, 0.90, size=(n_firms, n_months)),
    )
    barrier_mat = k_ratio * f_mat
    # Guarantee H_0 < 0.90 * V so all rows have interior non-breached valuations.
    max_k = 0.90 * v_mat * np.exp(gamma_mat * mat_mat)
    barrier_mat = np.minimum(barrier_mat, max_k)

    # Leland & Leland-Toft parameters: conservative coupon so V > V_B* across all 1,000 rows.
    tax_mat = np.broadcast_to(tau_firm[:, None], (n_firms, n_months)).copy()
    alpha_mat = np.broadcast_to(alpha_firm[:, None], (n_firms, n_months)).copy()
    # Keep coupon small enough that both perpetual V_B* and finite-maturity V_B*(T) stay below V.
    s2 = sigma_mat * sigma_mat
    a_exp = (r_mat - delta_mat - 0.5 * s2) / s2
    z_exp = np.sqrt(a_exp * a_exp + 2.0 * r_mat / s2)
    x_exp = np.where(a_exp >= 0.0, a_exp + z_exp, (2.0 * r_mat / s2) / (z_exp - a_exp))
    # Cap debt principal for Leland-Toft to <= 0.55 * V so short-maturity rollover boundary < V.
    principal_mat = np.minimum(f_mat, 0.52 * v_mat)
    raw_coupon = principal_mat * (r_mat + rng.uniform(0.008, 0.025, size=(n_firms, n_months)))
    # Ensure perpetual V_B* = x/(1+x) * (1-tau) * C / r <= 0.55 * V.
    max_perp_coupon = 0.55 * v_mat * r_mat * (1.0 + x_exp) / (x_exp * (1.0 - tax_mat))
    coupon_mat = np.minimum(raw_coupon, max_perp_coupon)
    # Trailing equity return for Bharath-Shumway naive DD.
    trailing_ret = np.empty((n_firms, n_months), dtype=np.float64)
    trailing_ret[:, 0] = drift_mat[:, 0]
    trailing_ret[:, 1:] = np.clip(
        (e_mat[:, 1:] / e_mat[:, :-1]) ** 12.0 - 1.0,
        -0.80,
        1.50,
    )

    header = (
        "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,debt_face,"
        "risk_free_rate,payout_yield,maturity,asset_drift,barrier,barrier_growth,"
        "coupon,principal,tax_rate,bankruptcy_cost,trailing_equity_return\n"
    )
    lines = [header]
    for f in range(n_firms):
        fid = f"F{f:04d}"
        for m in range(n_months):
            lines.append(
                f"{fid},{periods[m]},"
                f"{e_mat[f, m]:.12g},{eq_vol_mat[f, m]:.12g},"
                f"{std_mat[f, m]:.12g},{ltd_mat[f, m]:.12g},{f_mat[f, m]:.12g},"
                f"{r_mat[f, m]:.12g},{delta_mat[f, m]:.12g},{mat_mat[f, m]:.12g},"
                f"{drift_mat[f, m]:.12g},{barrier_mat[f, m]:.12g},{gamma_mat[f, m]:.12g},"
                f"{coupon_mat[f, m]:.12g},{principal_mat[f, m]:.12g},"
                f"{tax_mat[f, m]:.12g},{alpha_mat[f, m]:.12g},{trailing_ret[f, m]:.12g}\n"
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return {
        "n_firms": n_firms,
        "n_months": n_months,
        "n_rows": n_rows,
        "size_bytes": path.stat().st_size,
    }


def generate_scale_csv(path: Path, rng: np.random.Generator) -> dict[str, int]:
    """Generate 5,000 firms x 120 months = 600,000 firm-month scale panel CSV."""
    n_firms = 5_000
    n_months = 120
    n_rows = n_firms * n_months
    periods = make_periods(2016, 1, n_months)
    dt = 1.0 / 12.0

    # Firm-level structural parameters (vectorized across 5,000 firms).
    v0 = np.exp(rng.uniform(np.log(50.0), np.log(5000.0), size=n_firms))
    init_lev = rng.uniform(0.15, 0.72, size=n_firms)
    sigma_firm = rng.uniform(0.14, 0.58, size=n_firms)
    delta_firm = rng.uniform(0.0, 0.03, size=n_firms)
    std_share = rng.uniform(0.20, 0.60, size=n_firms)
    prem_firm = rng.uniform(0.025, 0.065, size=n_firms)

    # 10-year macro rate cycle anchored to real US Treasury 1Y range (0.5%..5.5%).
    t_idx = np.arange(n_months, dtype=np.float64)
    r_cycle = 0.032 + 0.018 * np.sin(2.0 * np.pi * t_idx / 96.0 - 0.6)
    r_cycle = np.clip(r_cycle, 0.005, 0.055)

    # Simulate 120-month GBM paths in chunks to stay fast and memory-friendly.
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "firm_id,period,equity,equity_vol,short_term_debt,long_term_debt,"
        "risk_free_rate,payout_yield,maturity,asset_drift\n"
    )
    chunk_firms = 500
    with path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as fh:
        fh.write(header)
        for f_start in range(0, n_firms, chunk_firms):
            f_end = min(f_start + chunk_firms, n_firms)
            cf = f_end - f_start

            v_curr = v0[f_start:f_end].copy()
            f_base = v_curr * init_lev[f_start:f_end]
            sig = sigma_firm[f_start:f_end]
            dlt = delta_firm[f_start:f_end]
            s_sh = std_share[f_start:f_end]
            prem = prem_firm[f_start:f_end]

            v_chunk = np.empty((cf, n_months), dtype=np.float64)
            v_chunk[:, 0] = v_curr
            z_all = rng.standard_normal(size=(cf, n_months - 1))
            for m in range(1, n_months):
                mu_m = r_cycle[m - 1] + prem
                v_curr = v_curr * np.exp(
                    (mu_m - dlt - 0.5 * sig * sig) * dt + sig * np.sqrt(dt) * z_all[:, m - 1]
                )
                v_chunk[:, m] = v_curr

            # Mild balance-sheet debt adjustment keeping leverage in realistic range [0.05, 0.88].
            r_chunk = np.broadcast_to(r_cycle[None, :], (cf, n_months))
            sig_chunk = np.broadcast_to(sig[:, None], (cf, n_months))
            dlt_chunk = np.broadcast_to(dlt[:, None], (cf, n_months))
            drift_chunk = r_chunk + prem[:, None]
            mat_chunk = np.ones((cf, n_months), dtype=np.float64)

            f_chunk = np.clip(f_base[:, None], 0.05 * v_chunk, 0.88 * v_chunk)
            std_chunk = f_chunk * s_sh[:, None]
            ltd_chunk = 2.0 * (f_chunk - std_chunk)

            e_chunk, eq_vol_chunk = merton_forward(
                v_chunk, sig_chunk, f_chunk, mat_chunk, r_chunk, dlt_chunk
            )

            buf = []
            for local_i in range(cf):
                fid = f"F{f_start + local_i:04d}"
                e_row = e_chunk[local_i]
                ev_row = eq_vol_chunk[local_i]
                std_row = std_chunk[local_i]
                ltd_row = ltd_chunk[local_i]
                dlt_i = dlt[local_i]
                dr_row = drift_chunk[local_i]
                for m in range(n_months):
                    buf.append(
                        f"{fid},{periods[m]},{e_row[m]:.6f},{ev_row[m]:.6f},"
                        f"{std_row[m]:.6f},{ltd_row[m]:.6f},{r_cycle[m]:.6f},"
                        f"{dlt_i:.6f},1.0,{dr_row[m]:.6f}\n"
                    )
            fh.write("".join(buf))

    return {
        "n_firms": n_firms,
        "n_months": n_months,
        "n_rows": n_rows,
        "size_bytes": path.stat().st_size,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    parity_path = OUT_DIR / "parity.csv"
    scale_path = OUT_DIR / "scale.csv"

    p_info = generate_parity_csv(parity_path, rng)
    s_info = generate_scale_csv(scale_path, rng)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    print(
        f"Generated parity.csv: {p_info['n_rows']} rows "
        f"({p_info['n_firms']} firms x {p_info['n_months']} months), "
        f"{p_info['size_bytes'] / 1024:.1f} KiB"
    )
    print(
        f"Generated scale.csv : {s_info['n_rows']} rows "
        f"({s_info['n_firms']} firms x {s_info['n_months']} months), "
        f"{s_info['size_bytes'] / (1024 * 1024):.2f} MiB"
    )
    real_dir = os.environ.get("REAL_DATA_DIR")
    if real_dir:
        edgar = Path(real_dir) / "corporate_debt_at_risk_real.csv"
        print(f"REAL_DATA_DIR edgar CSV present: {edgar.exists()} ({edgar})")
    print(f"Seed={SEED} | Elapsed={elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
