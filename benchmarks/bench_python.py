#!/usr/bin/env python3
"""Independent Python reference & benchmark oracle for merton-rs.

Uses scipy.optimize.root, scipy.optimize.brentq, scipy.stats.norm, and scipy.special.erfcx
for independent verification of:
  - Merton (1974) 2x2 inverse solver, forward pricing, credit spreads, LGD_Q, and Greeks
  - Bharath-Shumway (2008) / KMV rolling-window iterative solver & naive DD
  - Black & Cox (1976) first-passage barrier default probabilities, values, spreads, delta
  - Leland (1994) perpetual endogenous default & optimal capital structure
  - Leland & Toft (1996) finite-maturity stationary rollover debt & endogenous V_B*(T)
  - Real SEC EDGAR corporate_debt_at_risk_real.csv cohort calibration (when $REAL_DATA_DIR set)

For scale.csv (600,000 firm-months), runs a fair, fully vectorized NumPy/SciPy 2x2
damped Newton-Raphson baseline (median of 3 end-to-end and warm compute runs) with peak RSS.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import erf, erfcx, log_ndtr, ndtr
from scipy.stats import norm

INV_SQRT_2 = 1.0 / np.sqrt(2.0)
INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
ROOT_DIR = Path(__file__).resolve().parent


def peak_rss_mb() -> float:
    """Return peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / 1024.0


def norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    return ndtr(x)


def norm_sf(x: float | np.ndarray) -> float | np.ndarray:
    return ndtr(-x)


def norm_pdf(x: float | np.ndarray) -> float | np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


def norm_cdf_s(x: float) -> float:
    return float(ndtr(x))


def norm_sf_s(x: float) -> float:
    return float(ndtr(-x))


def norm_pdf_s(x: float) -> float:
    return float(INV_SQRT_2PI * np.exp(-0.5 * x * x))


def exp_times_norm_cdf(a: float, z: float) -> float:
    """Overflow-free exp(a) * Phi(z) using erfcx for negative z."""
    if z < 0.0:
        arg = a - 0.5 * z * z
        if arg < -745.0:
            return 0.0
        return float(0.5 * np.exp(arg) * erfcx(-z * INV_SQRT_2))
    if a > 709.0:
        return float(np.exp(a + float(log_ndtr(z))))
    return float(np.exp(a) * ndtr(z))


# ---------------------------------------------------------------------------
# 1. Merton (1974) Forward & Independent scipy.optimize.root 2x2 Inverse
# ---------------------------------------------------------------------------


def bs_equity_scalar(
    v: float, f: float, t: float, r: float, delta: float, sigma: float
) -> tuple[float, float, float, float, float]:
    sqrt_t = np.sqrt(t)
    s_sqrt_t = sigma * sqrt_t
    disc_d = np.exp(-delta * t)
    disc_r = np.exp(-r * t)
    d1 = (np.log(v / f) + (r - delta + 0.5 * sigma * sigma) * t) / s_sqrt_t
    d2 = d1 - s_sqrt_t
    phi_d1 = norm_cdf_s(d1)
    phi_d2 = norm_cdf_s(d2)
    if d1 < -3.0:
        arg = -0.5 * d1 * d1
        e_val = (
            0.0
            if arg < -745.0
            else max(0.0, 0.5 * v * disc_d * np.exp(arg) * (erfcx(-d1 * INV_SQRT_2) - erfcx(-d2 * INV_SQRT_2)))
        )
    else:
        e_val = max(0.0, v * disc_d * phi_d1 - f * disc_r * phi_d2)
    return float(e_val), float(d1), float(d2), phi_d1, phi_d2


def price_merton_scalar(
    v: float,
    sigma: float,
    f: float,
    t: float,
    r: float,
    delta: float,
    asset_drift: float | None = None,
) -> dict[str, float]:
    e_val, d1, d2, phi_d1, phi_d2 = bs_equity_scalar(v, f, t, r, delta, sigma)
    disc_d = np.exp(-delta * t)
    disc_r = np.exp(-r * t)
    sqrt_t = np.sqrt(t)
    s_sqrt_t = sigma * sqrt_t
    # Use direct norm.cdf / norm.sf on scalars replaced with ndtr for speed (exact same SciPy C impl).
    pdf_d1 = norm_pdf_s(d1)
    sf_d1 = norm_sf_s(d1)

    debt_val = float(f * disc_r * phi_d2 + v * disc_d * sf_d1)
    ln_d_lev = np.log(f / v) - (r - delta) * t

    if d2 > 2.0:
        arg = -0.5 * d2 * d2
        if arg < -745.0:
            credit_spread = 0.0
            debt_yield = r
        else:
            diff = 0.5 * np.exp(arg) * (erfcx(d1 * INV_SQRT_2) - erfcx(d2 * INV_SQRT_2))
            credit_spread = float(max(0.0, -np.log1p(diff) / t))
            debt_yield = r + credit_spread
    else:
        debt_yield = float(-np.log(debt_val / f) / t)
        credit_spread = debt_yield - r

    if d2 > 1.0:
        lgd_q = float(np.clip(1.0 - erfcx(d1 * INV_SQRT_2) / erfcx(d2 * INV_SQRT_2), 0.0, 1.0))
    else:
        log_ratio = -ln_d_lev + float(log_ndtr(-d1)) - float(log_ndtr(-d2))
        lgd_q = float(np.clip(1.0 - np.exp(log_ratio), 0.0, 1.0))

    dd_q = d2
    pd_q = norm_sf_s(d2)
    if asset_drift is not None:
        dd_p = float((np.log(v / f) + (asset_drift - delta - 0.5 * sigma * sigma) * t) / s_sqrt_t)
    else:
        dd_p = dd_q
    edf_p = norm_sf_s(dd_p)

    eq_delta = float(disc_d * phi_d1)
    gamma = float(disc_d * pdf_d1 / (v * s_sqrt_t))
    vega = float(v * disc_d * pdf_d1 * sqrt_t)
    rho = float(f * t * disc_r * phi_d2)
    theta = float(-(v * disc_d * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * f * disc_r * phi_d2 + delta * v * disc_d * phi_d1)
    eq_vol = float((v * eq_delta / e_val) * sigma) if e_val > 0.0 else 0.0

    j11 = disc_d * phi_d1
    j12 = v * disc_d * pdf_d1 * sqrt_t
    j21 = disc_d * (sigma * phi_d1 + pdf_d1 / sqrt_t)
    j22 = v * disc_d * (phi_d1 - d2 * pdf_d1)
    jacobian_det = float(j11 * j22 - j12 * j21)

    return {
        "asset_value": v,
        "asset_vol": sigma,
        "equity_value": e_val,
        "debt_value": debt_val,
        "equity_vol": eq_vol,
        "d1": d1,
        "d2": d2,
        "dd_q": dd_q,
        "pd_q": pd_q,
        "dd_p": dd_p,
        "edf_p": edf_p,
        "debt_yield": debt_yield,
        "credit_spread": credit_spread,
        "lgd_q": lgd_q,
        "delta": eq_delta,
        "gamma": gamma,
        "vega": vega,
        "rho": rho,
        "theta": theta,
        "jacobian_det": jacobian_det,
    }


def solve_merton_scipy_root(
    e_obs: float,
    se_obs: float,
    f: float,
    t: float,
    r: float,
    delta: float,
) -> tuple[float, float, float]:
    """Independent 2x2 root solve using scipy.optimize.root (MINPACK hybr, no custom Jacobian)."""
    disc_d = np.exp(-delta * t)
    v0 = e_obs / disc_d + f * np.exp(-(r - delta) * t)
    s0 = max(se_obs * (e_obs / disc_d) / v0, 1e-6)
    se_e_obs = se_obs * e_obs

    def residuals(u: np.ndarray) -> np.ndarray:
        v = float(np.exp(u[0]))
        sigma = float(np.exp(u[1]))
        e_mod, _, _, phi_d1, _ = bs_equity_scalar(v, f, t, r, delta, sigma)
        r1 = (e_mod - e_obs) / e_obs
        r2 = (v * disc_d * phi_d1 * sigma - se_e_obs) / se_e_obs
        return np.array([r1, r2], dtype=np.float64)

    sol = root(residuals, np.array([np.log(v0), np.log(s0)]), method="hybr", tol=1e-13)
    res_inf = float(np.max(np.abs(residuals(sol.x))))
    if (not sol.success) or res_inf > 1e-11:
        # Fallback to exact 1D reduction in d2 via brentq (Theorem 2.2)
        ratio_f_e = (f * np.exp(-r * t)) / e_obs
        ln_pv_f = np.log(f) - r * t
        target_ln = np.log(se_e_obs)
        sqrt_t = np.sqrt(t)

        def psi(d2: float) -> float:
            sigma_a = se_obs / (1.0 + ratio_f_e * float(norm.cdf(d2)))
            s = sigma_a * sqrt_t
            d1 = d2 + s
            if d1 < -1.0:
                log_term = -0.5 * d2 * d2 + float(np.log(0.5 * erfcx(-d1 * INV_SQRT_2)))
            else:
                log_term = d2 * s + 0.5 * s * s + float(log_ndtr(d1))
            return float(ln_pv_f + log_term + np.log(sigma_a) - target_ln)

        lo, hi = -8.0, 8.0
        for _ in range(12):
            if psi(lo) <= 0.0 <= psi(hi):
                break
            if psi(lo) > 0.0:
                lo *= 2.0
            if psi(hi) < 0.0:
                hi *= 2.0
        d2_star = float(brentq(psi, lo, hi, xtol=1e-14, rtol=1e-14))
        sigma_a = se_obs / (1.0 + ratio_f_e * float(norm.cdf(d2_star)))
        v_star = float(np.exp(np.log(f) - (r - delta) * t + d2_star * sigma_a * sqrt_t + 0.5 * sigma_a * sigma_a * t))
        res_inf = float(np.max(np.abs(residuals(np.array([np.log(v_star), np.log(sigma_a)])))))
        return v_star, float(sigma_a), res_inf

    return float(np.exp(sol.x[0])), float(np.exp(sol.x[1])), res_inf


def solve_merton_vectorized(
    e_obs: np.ndarray,
    se_obs: np.ndarray,
    f: np.ndarray,
    t: np.ndarray,
    r: np.ndarray,
    delta: np.ndarray,
    drift: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 64,
) -> dict[str, np.ndarray]:
    """Fair, fully vectorized NumPy/SciPy 2x2 Newton-Raphson solver for scale benchmarks."""
    n = e_obs.shape[0]
    sqrt_t = np.sqrt(t)
    disc_d = np.exp(-delta * t)
    disc_r = np.exp(-r * t)
    r_minus_d = r - delta
    ln_f = np.log(f)
    se_e_obs = se_obs * e_obs

    e_undisc = e_obs / disc_d
    v = e_undisc + f * np.exp(-r_minus_d * t)
    sigma = np.maximum(se_obs * e_undisc / v, 1e-6)
    u0 = np.log(v)
    u1 = np.log(sigma)

    active = np.ones(n, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        u0_a = u0[idx]
        u1_a = u1[idx]
        v_a = np.exp(u0_a)
        s_a = np.exp(u1_a)
        f_a = f[idx]
        ln_f_a = ln_f[idx]
        t_a = t[idx]
        sqrt_t_a = sqrt_t[idx]
        rmd_a = r_minus_d[idx]
        dd_a = disc_d[idx]
        dr_a = disc_r[idx]
        eo_a = e_obs[idx]
        seo_a = se_e_obs[idx]

        s_sqrt_t = s_a * sqrt_t_a
        d1 = (u0_a - ln_f_a + (rmd_a + 0.5 * s_a * s_a) * t_a) / s_sqrt_t
        d2 = d1 - s_sqrt_t

        phi_d1 = ndtr(d1)
        phi_d2 = ndtr(d2)
        pdf_d1 = INV_SQRT_2PI * np.exp(-0.5 * d1 * d1)

        e_mod = v_a * dd_a * phi_d1 - f_a * dr_a * phi_d2
        otm = d1 < -3.0
        if np.any(otm):
            d1_o = d1[otm]
            d2_o = d2[otm]
            e_mod[otm] = (
                0.5
                * v_a[otm]
                * dd_a[otm]
                * np.exp(-0.5 * d1_o * d1_o)
                * (erfcx(-d1_o * INV_SQRT_2) - erfcx(-d2_o * INV_SQRT_2))
            )

        res1 = (e_mod - eo_a) / eo_a
        res2 = (v_a * dd_a * phi_d1 * s_a - seo_a) / seo_a
        res_inf = np.maximum(np.abs(res1), np.abs(res2))

        done = res_inf <= tol
        if np.any(done):
            active[idx[done]] = False
            keep = ~done
            if not np.any(keep):
                break
            idx = idx[keep]
            u0_a, u1_a = u0_a[keep], u1_a[keep]
            v_a, s_a = v_a[keep], s_a[keep]
            sqrt_t_a, dd_a = sqrt_t_a[keep], dd_a[keep]
            eo_a, seo_a = eo_a[keep], seo_a[keep]
            d2 = d2[keep]
            phi_d1, pdf_d1 = phi_d1[keep], pdf_d1[keep]
            res1, res2 = res1[keep], res2[keep]

        # Log-domain scaled 2x2 Jacobian solve (vectorized Cramer's rule)
        j11 = dd_a * phi_d1 * v_a / eo_a
        j12 = v_a * dd_a * pdf_d1 * sqrt_t_a * s_a / eo_a
        j21 = dd_a * (s_a * phi_d1 + pdf_d1 / sqrt_t_a) * v_a / seo_a
        j22 = v_a * dd_a * (phi_d1 - d2 * pdf_d1) * s_a / seo_a

        det = j11 * j22 - j12 * j21
        sing = (~np.isfinite(det)) | (np.abs(det) < 1e-300)
        if np.any(sing):
            active[idx[sing]] = False
            ok_det = ~sing
            if not np.any(ok_det):
                break
            idx = idx[ok_det]
            u0_a, u1_a = u0_a[ok_det], u1_a[ok_det]
            sqrt_t_a, dd_a = sqrt_t_a[ok_det], dd_a[ok_det]
            eo_a, seo_a = eo_a[ok_det], seo_a[ok_det]
            res1, res2 = res1[ok_det], res2[ok_det]
            j11, j12, j21, j22, det = j11[ok_det], j12[ok_det], j21[ok_det], j22[ok_det], det[ok_det]
        du0 = (-res1 * j22 + res2 * j12) / det
        du1 = (-j11 * res2 + j21 * res1) / det

        step_inf = np.maximum(np.abs(du0), np.abs(du1))
        clip_scale = np.where(step_inf > 4.0, 4.0 / np.maximum(step_inf, 1e-30), 1.0)
        du0 *= clip_scale
        du1 *= clip_scale

        # Vectorized backtrack for any element failing to decrease residual norm
        eta = np.ones_like(du0)
        u0_next = u0_a + du0
        u1_next = u1_a + du1
        merit0 = 0.5 * (res1 * res1 + res2 * res2)

        f_k = f[idx]
        ln_f_k = ln_f[idx]
        t_k = t[idx]
        rmd_k = r_minus_d[idx]
        dr_k = disc_r[idx]
        bad = np.ones(idx.size, dtype=bool)
        for _bt in range(12):
            b_idx = np.flatnonzero(bad)
            if b_idx.size == 0:
                break
            u0_c = u0_a[b_idx] + eta[b_idx] * du0[b_idx]
            u1_c = u1_a[b_idx] + eta[b_idx] * du1[b_idx]
            v_c = np.exp(u0_c)
            s_c = np.exp(u1_c)
            st_c = s_c * sqrt_t_a[b_idx]
            d1_c = (u0_c - ln_f_k[b_idx] + (rmd_k[b_idx] + 0.5 * s_c * s_c) * t_k[b_idx]) / st_c
            d2_c = d1_c - st_c
            pd1_c = ndtr(d1_c)
            pd2_c = ndtr(d2_c)
            ec = v_c * dd_a[b_idx] * pd1_c - f_k[b_idx] * dr_k[b_idx] * pd2_c
            otm_c = d1_c < -3.0
            if np.any(otm_c):
                d1_co = d1_c[otm_c]
                d2_co = d2_c[otm_c]
                ec[otm_c] = (
                    0.5
                    * v_c[otm_c]
                    * dd_a[b_idx[otm_c]]
                    * np.exp(-0.5 * d1_co * d1_co)
                    * (erfcx(-d1_co * INV_SQRT_2) - erfcx(-d2_co * INV_SQRT_2))
                )
            r1_c = (ec - eo_a[b_idx]) / eo_a[b_idx]
            r2_c = (v_c * dd_a[b_idx] * pd1_c * s_c - seo_a[b_idx]) / seo_a[b_idx]
            mc = 0.5 * (r1_c * r1_c + r2_c * r2_c)
            ok = np.isfinite(mc) & (
                (mc <= (1.0 - 1e-4 * eta[b_idx]) * merit0[b_idx])
                | (np.maximum(np.abs(r1_c), np.abs(r2_c)) <= tol)
            )
            if np.any(ok):
                ok_pos = b_idx[ok]
                u0_next[ok_pos] = u0_c[ok]
                u1_next[ok_pos] = u1_c[ok]
                bad[ok_pos] = False
            eta[b_idx[~ok]] *= 0.5

        u0[idx] = u0_next
        u1[idx] = u1_next
        step_done = step_inf <= tol
        # Re-check only converged candidates
        if np.any(step_done):
            active[idx[step_done]] = False

    v_star = np.exp(u0)
    s_star = np.exp(u1)

    # Final exact residual verification + 1D fallback for any unconverged/ill-conditioned rows
    s_sqrt_t = s_star * sqrt_t
    ln_v_f = u0 - ln_f
    d1 = (ln_v_f + (r_minus_d + 0.5 * s_star * s_star) * t) / s_sqrt_t
    d2 = d1 - s_sqrt_t
    phi_d1 = ndtr(d1)
    phi_d2 = ndtr(d2)
    e_chk = v_star * disc_d * phi_d1 - f * disc_r * phi_d2
    otm_chk = d1 < -3.0
    if np.any(otm_chk):
        d1_o = d1[otm_chk]
        d2_o = d2[otm_chk]
        e_chk[otm_chk] = (
            0.5
            * v_star[otm_chk]
            * disc_d[otm_chk]
            * np.exp(-0.5 * d1_o * d1_o)
            * (erfcx(-d1_o * INV_SQRT_2) - erfcx(-d2_o * INV_SQRT_2))
        )
    res_norm = np.maximum(
        np.abs(e_chk - e_obs) / e_obs,
        np.abs(v_star * disc_d * phi_d1 * s_star - se_e_obs) / se_e_obs,
    )
    bad_rows = np.flatnonzero((~np.isfinite(res_norm)) | (res_norm > 1e-11))
    if bad_rows.size > 0:
        for k in bad_rows:
            v_k, s_k, r_k = solve_merton_scipy_root(
                float(e_obs[k]), float(se_obs[k]), float(f[k]), float(t[k]), float(r[k]), float(delta[k])
            )
            v_star[k] = v_k
            s_star[k] = s_k
            u0[k] = np.log(v_k)
            res_norm[k] = r_k
        s_sqrt_t = s_star * sqrt_t
        ln_v_f = u0 - ln_f
        d1 = (ln_v_f + (r_minus_d + 0.5 * s_star * s_star) * t) / s_sqrt_t
        d2 = d1 - s_sqrt_t
        phi_d2 = ndtr(d2)

    sf_d1 = ndtr(-d1)

    debt_val = f * disc_r * phi_d2 + v_star * disc_d * sf_d1
    credit_spread = -np.log(debt_val / f) / t - r
    high_d2 = d2 > 2.0
    if np.any(high_d2):
        d1_h = d1[high_d2]
        d2_h = d2[high_d2]
        t_h = t[high_d2]
        diff = 0.5 * np.exp(-0.5 * d2_h * d2_h) * (erfcx(d1_h * INV_SQRT_2) - erfcx(d2_h * INV_SQRT_2))
        credit_spread[high_d2] = np.maximum(0.0, -np.log1p(diff) / t_h)

    ln_d_lev = -ln_v_f - r_minus_d * t
    lgd_q = np.clip(1.0 - np.exp(-ln_d_lev + log_ndtr(-d1) - log_ndtr(-d2)), 0.0, 1.0)
    hi_lgd = d2 > 1.0
    if np.any(hi_lgd):
        lgd_q[hi_lgd] = np.clip(
            1.0 - erfcx(d1[hi_lgd] * INV_SQRT_2) / erfcx(d2[hi_lgd] * INV_SQRT_2),
            0.0,
            1.0,
        )

    dd_q = d2
    if drift is not None:
        dd_p = (ln_v_f + (drift - delta - 0.5 * s_star * s_star) * t) / s_sqrt_t
    else:
        dd_p = dd_q
    edf_p = ndtr(-dd_p)

    return {
        "asset_value": v_star,
        "asset_vol": s_star,
        "dd_q": dd_q,
        "dd_p": dd_p,
        "edf_p": edf_p,
        "credit_spread": credit_spread,
        "lgd_q": lgd_q,
        "residual_norm": res_norm,
    }


# ---------------------------------------------------------------------------
# 2. Bharath-Shumway (2008) Naive DD & Iterative KMV Panel Solver
# ---------------------------------------------------------------------------


def compute_naive_dd(e: float, se: float, f: float, trailing_ret: float, t: float) -> dict[str, float]:
    naive_v = e + f
    naive_sd = 0.05 + 0.25 * se
    naive_sa = (e / naive_v) * se + (f / naive_v) * naive_sd
    naive_dd = (np.log(naive_v / f) + (trailing_ret - 0.5 * naive_sa * naive_sa) * t) / (naive_sa * np.sqrt(t))
    return {
        "naive_asset_value": float(naive_v),
        "naive_debt_vol": float(naive_sd),
        "naive_asset_vol": float(naive_sa),
        "naive_dd": float(naive_dd),
        "naive_edf": float(norm.sf(naive_dd)),
    }


def solve_kmv_window_scipy(
    eq: np.ndarray,
    df: np.ndarray,
    rf: np.ndarray,
    py: np.ndarray,
    ppy: float = 12.0,
    horizon: float = 1.0,
    tol: float = 1e-12,
    inner_tol: float = 1e-13,
    max_iter: int = 200,
) -> dict[str, float]:
    m = len(eq)
    n_ret = m - 1
    eq_lr = np.diff(np.log(eq))
    sigma_e = float(np.sqrt(ppy * np.var(eq_lr, ddof=1)))
    sigma_a = float(max(sigma_e * eq[-1] / (eq[-1] + df[-1]), 1e-6))

    v_path = np.empty(m, dtype=np.float64)
    def _invert_1d(j: int, sa: float) -> float:
        lo = float(eq[j] * np.exp(py[j] * horizon))
        hi = float(lo + df[j] * np.exp(-(rf[j] - py[j]) * horizon))
        target = float(eq[j])
        _df, _rf, _py = float(df[j]), float(rf[j]), float(py[j])

        def fn(v: float) -> float:
            return bs_equity_scalar(v, _df, horizon, _rf, _py, sa)[0] - target

        scale_tol = inner_tol * max(target, 1.0)
        f_lo = fn(lo)
        if abs(f_lo) <= scale_tol:
            return lo
        f_hi = fn(hi)
        if abs(f_hi) <= scale_tol:
            return hi
        if f_lo > 0.0 or f_hi < 0.0:
            raise ValueError(
                f"KMV bracket failed at j={j}: sigma_a={sa}, lo={lo}, hi={hi}, f_lo={f_lo}, f_hi={f_hi}"
            )
        return float(brentq(fn, lo, hi, xtol=inner_tol, rtol=inner_tol))

    for _it in range(1, max_iter + 1):
        for j in range(m):
            v_path[j] = _invert_1d(j, sigma_a)
        a_lr = np.diff(np.log(v_path))
        sigma_next = float(np.sqrt(ppy * np.var(a_lr, ddof=1)))
        if abs(sigma_next - sigma_a) < tol:
            sigma_a = sigma_next
            break
        sigma_a = sigma_next

    # Final consistent asset path
    for j in range(m):
        v_path[j] = _invert_1d(j, sigma_a)

    v_star = float(v_path[-1])
    nu_a = float(ppy * np.log(v_path[-1] / v_path[0]) / n_ret)
    half_s2 = 0.5 * sigma_a * sigma_a
    asset_drift = float(nu_a + py[-1] + half_s2)
    s_sqrt_t = sigma_a * np.sqrt(horizon)
    ln_vf = np.log(v_star / df[-1])

    dd_p = float((ln_vf + (asset_drift - py[-1] - half_s2) * horizon) / s_sqrt_t)
    edf_p = float(norm.sf(dd_p))
    dd_q = float((ln_vf + (rf[-1] - py[-1] - half_s2) * horizon) / s_sqrt_t)
    pd_q = float(norm.sf(dd_q))

    dof = float(n_ret - 1)
    se_asset_vol = float(sigma_a / np.sqrt(2.0 * dof))
    span_years = n_ret / ppy
    se_dd = float(np.sqrt(horizon / span_years + (dd_p * dd_p) / (2.0 * dof)))

    trailing_ret = float((eq[-1] / eq[0]) ** (ppy / n_ret) - 1.0)
    naive = compute_naive_dd(float(eq[-1]), sigma_e, float(df[-1]), trailing_ret, horizon)

    return {
        "asset_value": v_star,
        "asset_vol": sigma_a,
        "asset_drift": asset_drift,
        "dd_p": dd_p,
        "edf_p": edf_p,
        "dd_q": dd_q,
        "pd_q": pd_q,
        "naive_dd": naive["naive_dd"],
        "naive_edf": naive["naive_edf"],
        "se_asset_vol": se_asset_vol,
        "se_dd": se_dd,
    }


# ---------------------------------------------------------------------------
# 3. Black & Cox (1976) First-Passage Barrier Model
# ---------------------------------------------------------------------------


def first_passage_prob(v0: float, h0: float, sigma: float, t: float, alpha_drift: float, gamma: float) -> float:
    if v0 <= h0:
        return 1.0
    b = np.log(v0 / h0)
    s2 = sigma * sigma
    s_sqrt_t = sigma * np.sqrt(t)
    nu = alpha_drift - gamma - 0.5 * s2
    z1 = (-b - nu * t) / s_sqrt_t
    z2 = (-b + nu * t) / s_sqrt_t
    t1 = float(norm.cdf(z1))
    if z2 < 0.0:
        arg = -((b + nu * t) ** 2) / (2.0 * s2 * t)
        t2 = 0.0 if arg < -745.0 else float(0.5 * np.exp(arg) * erfcx(-z2 * INV_SQRT_2))
    else:
        t2 = exp_times_norm_cdf(-2.0 * (nu / s2) * b, z2)
    return float(np.clip(t1 + t2, 0.0, 1.0))


def combined_default_prob(
    v0: float, f: float, k: float, gamma: float, sigma: float, t: float, alpha_drift: float
) -> float:
    h0 = k * np.exp(-gamma * t)
    if v0 <= h0:
        return 1.0
    b = np.log(v0 / h0)
    y = max(np.log(f / k), 0.0)
    s2 = sigma * sigma
    s_sqrt_t = sigma * np.sqrt(t)
    nu = alpha_drift - gamma - 0.5 * s2
    z1 = (y - b - nu * t) / s_sqrt_t
    z2 = (-b - y + nu * t) / s_sqrt_t
    t1 = float(norm.cdf(z1))
    if z2 < 0.0:
        arg = -((b - y + nu * t) ** 2 + 4.0 * b * y) / (2.0 * s2 * t)
        t2 = 0.0 if arg < -745.0 else float(0.5 * np.exp(arg) * erfcx(-z2 * INV_SQRT_2))
    else:
        t2 = exp_times_norm_cdf(-2.0 * (nu / s2) * b, z2)
    return float(np.clip(t1 + t2, 0.0, 1.0))


def price_black_cox_scalar(
    v0: float,
    sigma: float,
    f: float,
    k: float,
    gamma: float,
    t: float,
    r: float,
    delta: float,
    alpha: float,
    asset_drift: float | None = None,
) -> dict[str, Any]:
    h0 = float(k * np.exp(-gamma * t))
    if v0 <= h0:
        rec = (1.0 - alpha) * v0
        y_bc = -np.log(rec / f) / t if rec > 0.0 else float("inf")
        return {
            "bc_initial_barrier": h0,
            "bc_barrier_breached": True,
            "bc_equity_value": 0.0,
            "bc_debt_value": float(rec),
            "bc_debt_survival_pv": 0.0,
            "bc_debt_maturity_recovery_pv": 0.0,
            "bc_debt_early_rebate_pv": float(rec),
            "bc_credit_spread": float(y_bc - r),
            "bc_pd_hit_q": 1.0,
            "bc_pd_total_q": 1.0,
            "bc_pd_hit_p": 1.0,
            "bc_pd_total_p": 1.0,
            "bc_equity_delta": 0.0,
        }

    b = np.log(v0 / h0)
    y = max(np.log(f / k), 0.0)
    s2 = sigma * sigma
    s_sqrt_t = sigma * np.sqrt(t)
    disc_d = np.exp(-delta * t)
    disc_r = np.exp(-r * t)
    alpha_q = r - delta
    nu_q = alpha_q - gamma - 0.5 * s2
    theta_q = nu_q / s2
    lam = theta_q + 1.0

    h1 = (b - y + (nu_q + s2) * t) / s_sqrt_t
    h2 = h1 - s_sqrt_t
    h3 = (-b - y + (nu_q + s2) * t) / s_sqrt_t
    h4 = h3 - s_sqrt_t
    k1 = (b + (nu_q + s2) * t) / s_sqrt_t
    k3 = (-b + (nu_q + s2) * t) / s_sqrt_t

    phi_h1 = float(norm.cdf(h1))
    phi_h2 = float(norm.cdf(h2))
    cross_by = 2.0 * b * y / (s2 * t)
    if h3 < 0.0:
        cs = -0.5 * h1 * h1 - cross_by
        refl_h3 = 0.0 if cs < -745.0 else float(0.5 * np.exp(cs) * erfcx(-h3 * INV_SQRT_2))
    else:
        refl_h3 = exp_times_norm_cdf(-2.0 * lam * b, h3)
    if h4 < 0.0:
        cs = -0.5 * h2 * h2 - cross_by
        refl_h4 = 0.0 if cs < -745.0 else float(0.5 * np.exp(cs) * erfcx(-h4 * INV_SQRT_2))
    else:
        refl_h4 = exp_times_norm_cdf(-2.0 * theta_q * b, h4)

    eq_val = float(max(0.0, v0 * disc_d * (phi_h1 - refl_h3) - f * disc_r * (phi_h2 - refl_h4)))
    d1_pv = float(max(0.0, f * disc_r * (phi_h2 - refl_h4)))

    if k < f:
        phi_k1 = float(norm.cdf(k1))
        if k3 < 0.0:
            cs = -0.5 * k1 * k1
            refl_k3 = 0.0 if cs < -745.0 else float(0.5 * np.exp(cs) * erfcx(-k3 * INV_SQRT_2))
        else:
            refl_k3 = exp_times_norm_cdf(-2.0 * lam * b, k3)
        d2_pv = float((1.0 - alpha) * v0 * disc_d * max(0.0, phi_k1 - refl_k3 - phi_h1 + refl_h3))
    else:
        d2_pv = 0.0

    rho = r - gamma
    kappa = np.sqrt(max(0.0, nu_q * nu_q + 2.0 * rho * s2))
    z_m = (-b - kappa * t) / s_sqrt_t
    z_p = (-b + kappa * t) / s_sqrt_t
    cs_exp = -((b + nu_q * t) ** 2) / (2.0 * s2 * t) - rho * t
    if z_m < 0.0:
        tm = 0.0 if cs_exp < -745.0 else float(0.5 * np.exp(cs_exp) * erfcx(-z_m * INV_SQRT_2))
    else:
        tm = exp_times_norm_cdf(-((nu_q - kappa) / s2) * b, z_m)
    if z_p < 0.0:
        tp = 0.0 if cs_exp < -745.0 else float(0.5 * np.exp(cs_exp) * erfcx(-z_p * INV_SQRT_2))
    else:
        tp = exp_times_norm_cdf(-((nu_q + kappa) / s2) * b, z_p)
    d3_pv = float(max(0.0, (1.0 - alpha) * h0 * (tm + tp)))

    debt_val = d1_pv + d2_pv + d3_pv
    y_bc = -np.log(debt_val / f) / t if debt_val > 0.0 else float("inf")
    sp_bc = float(y_bc - r)

    pd_hit_q = first_passage_prob(v0, h0, sigma, t, alpha_q, gamma)
    pd_tot_q = combined_default_prob(v0, f, k, gamma, sigma, t, alpha_q)
    if asset_drift is not None:
        alpha_p = asset_drift - delta
        pd_hit_p = first_passage_prob(v0, h0, sigma, t, alpha_p, gamma)
        pd_tot_p = combined_default_prob(v0, f, k, gamma, sigma, t, alpha_p)
    else:
        pd_hit_p, pd_tot_p = pd_hit_q, pd_tot_q

    eq_delta = float(disc_d * (phi_h1 + (2.0 * lam - 1.0) * refl_h3) - 2.0 * theta_q * (f * disc_r / v0) * refl_h4)
    if k > f:
        eq_delta += float(2.0 * (k - f) * disc_r * norm.pdf(h2) / (v0 * s_sqrt_t))

    return {
        "bc_initial_barrier": h0,
        "bc_barrier_breached": False,
        "bc_equity_value": eq_val,
        "bc_debt_value": float(debt_val),
        "bc_debt_survival_pv": d1_pv,
        "bc_debt_maturity_recovery_pv": d2_pv,
        "bc_debt_early_rebate_pv": d3_pv,
        "bc_credit_spread": sp_bc,
        "bc_pd_hit_q": pd_hit_q,
        "bc_pd_total_q": pd_tot_q,
        "bc_pd_hit_p": pd_hit_p,
        "bc_pd_total_p": pd_tot_p,
        "bc_equity_delta": eq_delta,
    }


# ---------------------------------------------------------------------------
# 4. Leland (1994) Perpetual & Leland-Toft (1996) Rollover Debt
# ---------------------------------------------------------------------------


def char_exponents(r: float, delta: float, sigma: float) -> tuple[float, float, float]:
    s2 = sigma * sigma
    a = (r - delta - 0.5 * s2) / s2
    two_r_s2 = 2.0 * r / s2
    z = float(np.sqrt(a * a + two_r_s2))
    x = float(a + z) if a >= 0.0 else float(two_r_s2 / (z - a))
    return float(a), z, x


def price_leland_scalar(
    v: float, sigma: float, r: float, delta: float, coupon: float, tau: float, alpha: float
) -> dict[str, float]:
    _, _, x = char_exponents(r, delta, sigma)
    vb = (x / (1.0 + x)) * ((1.0 - tau) * coupon / r)
    p_b = float(np.exp(-x * np.log(v / vb)))
    debt_val = (coupon / r) * (1.0 - p_b) + (1.0 - alpha) * vb * p_b
    tb = (tau * coupon / r) * (1.0 - p_b)
    bc = alpha * vb * p_b
    firm_val = v + tb - bc
    eq_val = firm_val - debt_val
    lev = debt_val / firm_val
    spread = coupon / debt_val - r
    return {
        "leland_exponent_x": x,
        "leland_default_boundary": float(vb),
        "leland_debt_value": float(debt_val),
        "leland_equity_value": float(eq_val),
        "leland_tax_benefit": float(tb),
        "leland_bankruptcy_cost_pv": float(bc),
        "leland_firm_value": float(firm_val),
        "leland_leverage": float(lev),
        "leland_credit_spread": float(spread),
    }


def optimize_leland_scalar(
    v: float, sigma: float, r: float, delta: float, tau: float, alpha: float
) -> dict[str, float]:
    if tau == 0.0:
        return {"leland_opt_coupon": 0.0, "leland_opt_leverage": 0.0, "leland_opt_boundary": 0.0}
    _, _, x = char_exponents(r, delta, sigma)
    h = (1.0 + x + alpha * x * (1.0 - tau) / tau) ** (-1.0 / x)
    c_star = v * (r * (1.0 + x) / (x * (1.0 - tau))) * h
    lv = price_leland_scalar(v, sigma, r, delta, c_star, tau, alpha)
    return {
        "leland_opt_coupon": float(c_star),
        "leland_opt_leverage": lv["leland_leverage"],
        "leland_opt_boundary": lv["leland_default_boundary"],
    }


def price_leland_toft_scalar(
    v: float,
    sigma: float,
    r: float,
    delta: float,
    coupon: float,
    principal: float,
    t: float,
    tau: float,
    alpha: float,
) -> dict[str, float]:
    a, z, x = char_exponents(r, delta, sigma)
    s2 = sigma * sigma
    s_sqrt_t = sigma * np.sqrt(t)
    rt = r * t
    exp_neg_rt = np.exp(-rt)
    zs = z * s_sqrt_t
    a_s = a * s_sqrt_t
    erf_zs = float(erf(zs * INV_SQRT_2))
    erf_as = float(erf(a_s * INV_SQRT_2))

    a0 = float((-a * np.expm1(-rt) + z * erf_zs - a * exp_neg_rt * erf_as) / rt)
    b0 = float(a + (z + 1.0 / (z * s2 * t)) * erf_zs + 2.0 * norm.pdf(zs) / s_sqrt_t)

    num = (coupon / r) * (b0 - a0 - x * tau) + principal * a0
    den = 1.0 + x * alpha + (1.0 - alpha) * b0
    vb = float(num / den)

    b = np.log(v / vb)
    h1 = (-b - a * s2 * t) / s_sqrt_t
    h2 = (-b + a * s2 * t) / s_sqrt_t
    q1 = (-b - z * s2 * t) / s_sqrt_t
    q2 = (-b + z * s2 * t) / s_sqrt_t

    f_t1 = float(norm.cdf(h1))
    cs_base = -((b + a * s2 * t) ** 2) / (2.0 * s2 * t)
    if h2 < 0.0:
        f_t2 = 0.0 if cs_base < -745.0 else float(0.5 * np.exp(cs_base) * erfcx(-h2 * INV_SQRT_2))
    else:
        f_t2 = exp_times_norm_cdf(-2.0 * a * b, h2)
    f_t = float(np.clip(f_t1 + f_t2, 0.0, 1.0))

    g_cs = cs_base - rt
    if q1 < 0.0:
        g1 = 0.0 if g_cs < -745.0 else float(0.5 * np.exp(g_cs) * erfcx(-q1 * INV_SQRT_2))
    else:
        g1 = exp_times_norm_cdf((-a + z) * b, q1)
    if q2 < 0.0:
        g2 = 0.0 if g_cs < -745.0 else float(0.5 * np.exp(g_cs) * erfcx(-q2 * INV_SQRT_2))
    else:
        g2 = exp_times_norm_cdf((-a - z) * b, q2)
    g_t = float(np.clip(g1 + g2, 0.0, 1.0))

    i_t = max(0.0, (g_t - exp_neg_rt * f_t) / rt)
    j_t = float(np.clip((-g1 * q1 + g2 * q2) / (z * s_sqrt_t), 0.0, 1.0))

    new_issue = (coupon / r) + exp_neg_rt * (principal - coupon / r) * (1.0 - f_t) + ((1.0 - alpha) * vb - coupon / r) * g_t
    disc_avg = -np.expm1(-rt) / rt
    debt_val = (coupon / r) + (principal - coupon / r) * (disc_avg - i_t) + ((1.0 - alpha) * vb - coupon / r) * j_t

    p_b = float(np.exp(-x * b))
    tb = (tau * coupon / r) * (1.0 - p_b)
    bc = alpha * vb * p_b
    firm_val = v + tb - bc
    eq_val = firm_val - debt_val
    lev = debt_val / firm_val

    def bond_gap(y: float) -> float:
        yt = y * t
        if abs(yt) < 1e-6:
            phi = t * (1.0 - 0.5 * yt + yt * yt / 6.0 - yt**3 / 24.0 + yt**4 / 120.0)
        else:
            phi = -np.expm1(-yt) / y
        return float(coupon * phi + principal * np.exp(-yt) - new_issue)

    lo_floor = -650.0 / t
    lo_step = min(0.5 / t, 1.0)
    lo = max(r - lo_step, lo_floor)
    hi = max(coupon / new_issue + 1.0, r + 1.0)
    while bond_gap(lo) < 0.0 and lo > lo_floor:
        lo = max(lo - max(lo_step, 0.5 * abs(lo)), lo_floor)
    while bond_gap(hi) > 0.0:
        hi *= 2.0
    debt_yield = float(brentq(bond_gap, lo, hi, xtol=1e-14, rtol=1e-14))
    spread = debt_yield - r

    return {
        "leland_toft_default_boundary": vb,
        "leland_toft_first_passage_q": f_t,
        "leland_toft_discounted_hitting_q": g_t,
        "leland_toft_debt_value": float(debt_val),
        "leland_toft_equity_value": float(eq_val),
        "leland_toft_firm_value": float(firm_val),
        "leland_toft_leverage": float(lev),
        "leland_toft_debt_yield": debt_yield,
        "leland_toft_credit_spread": float(spread),
    }


# ---------------------------------------------------------------------------
# Benchmarks & Payload Builders
# ---------------------------------------------------------------------------


def run_parity_oracle(parity_csv: Path, kmv_window: int = 12) -> dict[str, Any]:
    t_total = time.perf_counter()
    t_io = time.perf_counter()
    df = pd.read_csv(parity_csv)
    io_ms = (time.perf_counter() - t_io) * 1e3

    t_comp = time.perf_counter()
    rows = []
    max_res = 0.0
    for idx, row in enumerate(df.itertuples(index=False)):
        e = float(row.equity)
        se = float(row.equity_vol)
        f = float(row.debt_face)
        t = float(row.maturity)
        r = float(row.risk_free_rate)
        delta = float(row.payout_yield)
        drift = float(row.asset_drift)
        barrier = float(row.barrier)
        gamma = float(row.barrier_growth)
        coupon = float(row.coupon)
        principal = float(row.principal)
        tau = float(row.tax_rate)
        alpha = float(row.bankruptcy_cost)
        tr_ret = float(row.trailing_equity_return)

        v, sa, res_norm = solve_merton_scipy_root(e, se, f, t, r, delta)
        max_res = max(max_res, res_norm)
        m_val = price_merton_scalar(v, sa, f, t, r, delta, drift)
        naive = compute_naive_dd(e, se, f, tr_ret, t)
        bc = price_black_cox_scalar(v, sa, f, barrier, gamma, t, r, delta, alpha, drift)
        lel = price_leland_scalar(v, sa, r, delta, coupon, tau, alpha) if r > 0.0 else {}
        lel_opt = optimize_leland_scalar(v, sa, r, delta, tau, alpha) if r > 0.0 else {}
        lt = price_leland_toft_scalar(v, sa, r, delta, coupon, principal, t, tau, alpha) if r > 0.0 else {}

        rec: dict[str, Any] = {
            "row_index": idx,
            "firm_id": str(row.firm_id),
            "period": str(row.period),
            "residual_norm": res_norm,
        }
        rec.update(m_val)
        rec.update(naive)
        rec.update(bc)
        rec.update(lel)
        rec.update(lel_opt)
        rec.update(lt)
        rows.append(rec)

    # KMV rolling-window oracle matching build_flat_kmv_panel in Rust CLI
    kmv_rows = []
    firm_order = df["firm_id"].drop_duplicates().tolist()
    grouped = {fid: grp for fid, grp in df.groupby("firm_id", sort=False)}
    max_len = max(len(g) for g in grouped.values())
    if max_len >= 3:
        eff_win = max(3, min(kmv_window, max_len))
        global_offset = 0
        for fid in firm_order:
            g = grouped[fid]
            eq_arr = g["equity"].to_numpy(dtype=np.float64)
            f_arr = (g["debt_face"].to_numpy(dtype=np.float64)
                     if "debt_face" in g.columns
                     else g["short_term_debt"].to_numpy(dtype=np.float64) + 0.5 * g["long_term_debt"].to_numpy(dtype=np.float64))
            r_arr = g["risk_free_rate"].to_numpy(dtype=np.float64)
            d_arr = g["payout_yield"].to_numpy(dtype=np.float64)
            n_obs = len(eq_arr)
            for end in range(eff_win, n_obs + 1):
                start = end - eff_win
                res = solve_kmv_window_scipy(
                    eq_arr[start:end],
                    f_arr[start:end],
                    r_arr[start:end],
                    d_arr[start:end],
                    ppy=12.0,
                    horizon=1.0,
                )
                res["firm_id"] = str(fid)
                res["obs_index"] = global_offset + end - 1
                kmv_rows.append(res)
            global_offset += n_obs

    compute_ms = (time.perf_counter() - t_comp) * 1e3
    elapsed_ms = (time.perf_counter() - t_total) * 1e3

    return {
        "input": str(parity_csv),
        "n_rows": len(rows),
        "n_kmv_rows": len(kmv_rows),
        "io_ms": io_ms,
        "compute_ms": compute_ms,
        "elapsed_ms": elapsed_ms,
        "peak_rss_mb": peak_rss_mb(),
        "max_residual": max_res,
        "summary": {
            "mean_asset_value": float(np.mean([r["asset_value"] for r in rows])),
            "mean_asset_vol": float(np.mean([r["asset_vol"] for r in rows])),
            "mean_dd_q": float(np.mean([r["dd_q"] for r in rows])),
            "mean_dd_p": float(np.mean([r["dd_p"] for r in rows])),
            "mean_edf_p": float(np.mean([r["edf_p"] for r in rows])),
            "mean_credit_spread": float(np.mean([r["credit_spread"] for r in rows])),
            "mean_black_cox_pd_hit_q": float(np.mean([r["bc_pd_hit_q"] for r in rows])),
            "mean_black_cox_pd_total_q": float(np.mean([r["bc_pd_total_q"] for r in rows])),
            "mean_leland_vb_opt": float(np.mean([r["leland_opt_boundary"] for r in rows])),
            "mean_leland_optimal_leverage": float(np.mean([r["leland_opt_leverage"] for r in rows])),
        },
        "rows": rows,
        "kmv_rows": kmv_rows,
    }


def summarize_scale_output(out: dict[str, np.ndarray], f: np.ndarray) -> dict[str, float]:
    tot_f = float(np.sum(f))
    return {
        "mean_asset_value": float(np.mean(out["asset_value"])),
        "median_asset_value": float(np.median(out["asset_value"])),
        "mean_asset_vol": float(np.mean(out["asset_vol"])),
        "median_asset_vol": float(np.median(out["asset_vol"])),
        "mean_dd_q": float(np.mean(out["dd_q"])),
        "mean_dd_p": float(np.mean(out["dd_p"])),
        "median_dd_p": float(np.median(out["dd_p"])),
        "mean_edf_p": float(np.mean(out["edf_p"])),
        "debt_weighted_edf": float(np.sum(f * out["edf_p"]) / tot_f),
        "mean_credit_spread_bps": float(np.mean(out["credit_spread"]) * 10_000.0),
        "debt_weighted_spread_bps": float(np.sum(f * out["credit_spread"]) / tot_f * 10_000.0),
        "mean_lgd_q": float(np.mean(out["lgd_q"])),
        "debt_at_risk_dd_share": float(np.sum(f[out["dd_p"] < 1.0]) / tot_f),
        "max_newton_residual": float(np.max(out["residual_norm"])),
    }


def run_scale_benchmark(scale_csv: Path, runs: int = 3) -> dict[str, Any]:
    e2e_runs = []
    io_runs = []
    cached = None
    last_out = None

    for _ in range(runs):
        t0 = time.perf_counter()
        df = pd.read_csv(
            scale_csv,
            usecols=[
                "equity",
                "equity_vol",
                "short_term_debt",
                "long_term_debt",
                "risk_free_rate",
                "payout_yield",
                "maturity",
                "asset_drift",
            ],
            dtype=np.float64,
        )
        eq = df["equity"].to_numpy()
        eqv = df["equity_vol"].to_numpy()
        f = df["short_term_debt"].to_numpy() + 0.5 * df["long_term_debt"].to_numpy()
        r = df["risk_free_rate"].to_numpy()
        dlt = df["payout_yield"].to_numpy()
        t = df["maturity"].to_numpy()
        drift = df["asset_drift"].to_numpy()
        io_ms = (time.perf_counter() - t0) * 1e3

        out = solve_merton_vectorized(eq, eqv, f, t, r, dlt, drift, tol=1e-13, max_iter=64)
        e2e_ms = (time.perf_counter() - t0) * 1e3
        io_runs.append(io_ms)
        e2e_runs.append(e2e_ms)
        cached = (eq, eqv, f, t, r, dlt, drift)
        last_out = out

    assert cached is not None and last_out is not None
    eq, eqv, f, t, r, dlt, drift = cached

    warm_runs = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = solve_merton_vectorized(eq, eqv, f, t, r, dlt, drift, tol=1e-13, max_iter=64)
        warm_runs.append((time.perf_counter() - t0) * 1e3)

    n_rows = int(eq.shape[0])
    med_e2e = float(np.median(e2e_runs))
    med_io = float(np.median(io_runs))
    med_warm = float(np.median(warm_runs))
    return {
        "input": str(scale_csv),
        "mode": "merton_2x2_vectorized",
        "runs": runs,
        "n_rows": n_rows,
        "cold_e2e_ms": float(e2e_runs[0]),
        "median_e2e_ms": med_e2e,
        "median_io_ms": med_io,
        "median_warm_compute_ms": med_warm,
        "rows_per_sec_warm": float(n_rows / (med_warm * 1e-3)),
        "rows_per_sec_e2e": float(n_rows / (med_e2e * 1e-3)),
        "e2e_ms_runs": [float(x) for x in e2e_runs],
        "warm_compute_ms_runs": [float(x) for x in warm_runs],
        "peak_rss_mb": peak_rss_mb(),
        "estimates": summarize_scale_output(last_out, f),
    }


def run_edgar_oracle(edgar_csv: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.read_csv(edgar_csv)
    cohorts = []
    for row in df.itertuples(index=False):
        f = 100.0
        r = 0.04
        sigma = float(np.clip(0.20 + 0.004 * float(row.share_below_1_pct), 0.18, 0.55))
        v_rep = f * (1.05 + 0.25 * max(float(row.median_interest_coverage), 0.5))
        m = price_merton_scalar(v_rep, sigma, f, 1.0, r, 0.01, r + 0.04)
        bc = price_black_cox_scalar(v_rep, sigma, f, 0.75 * f, 0.0, 5.0, r, 0.01, 0.35, r + 0.04)
        lel_opt = optimize_leland_scalar(v_rep, sigma, r, 0.01, 0.21, 0.35)
        cohorts.append({
            "fiscal_year": int(row.fiscal_year),
            "eligible_filers": int(row.eligible_filers),
            "covered_filers": int(row.covered_filers),
            "median_interest_coverage": float(row.median_interest_coverage),
            "share_below_1_pct": float(row.share_below_1_pct),
            "implied_dd_p": m["dd_p"],
            "implied_edf_p": m["edf_p"],
            "merton_spread_bps": m["credit_spread"] * 10_000.0,
            "black_cox_pd_hit_q": bc["bc_pd_hit_q"],
            "leland_optimal_leverage": lel_opt["leland_opt_leverage"],
            "leland_default_boundary": lel_opt["leland_opt_boundary"],
        })
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "input": str(edgar_csv),
        "n_rows": len(cohorts),
        "elapsed_ms": elapsed_ms,
        "estimates": {
            "mean_implied_dd_p": float(np.mean([c["implied_dd_p"] for c in cohorts])),
            "mean_implied_edf_p": float(np.mean([c["implied_edf_p"] for c in cohorts])),
            "mean_merton_spread_bps": float(np.mean([c["merton_spread_bps"] for c in cohorts])),
            "mean_leland_vb": float(np.mean([c["leland_default_boundary"] for c in cohorts])),
            "mean_leland_optimal_leverage": float(np.mean([c["leland_optimal_leverage"] for c in cohorts])),
        },
        "annual_cohorts": cohorts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python benchmark & parity oracle for merton-rs")
    parser.add_argument("--parity-csv", type=Path, default=ROOT_DIR / "data" / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=ROOT_DIR / "data" / "scale.csv")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "python_results.json")
    parser.add_argument("--parity-details-out", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    parity = run_parity_oracle(args.parity_csv)
    scale = run_scale_benchmark(args.scale_csv, runs=args.runs)

    edgar = None
    real_dir = os.environ.get("REAL_DATA_DIR")
    if real_dir:
        edgar_path = Path(real_dir) / "corporate_debt_at_risk_real.csv"
        if edgar_path.exists():
            edgar = run_edgar_oracle(edgar_path)

    if args.parity_details_out is not None:
        args.parity_details_out.parent.mkdir(parents=True, exist_ok=True)
        args.parity_details_out.write_text(json.dumps(parity), encoding="utf-8")

    # Save concise benchmark & parity summary to python_results.json (no huge per-row dump).
    results = {
        "engine": "python_numpy_scipy",
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scale_ms_median": float(scale["median_e2e_ms"]),
        "parity": {k: v for k, v in parity.items() if k not in ("rows", "kmv_rows")},
        "scale": scale,
        "edgar_real": edgar,
        "peak_rss_mb": peak_rss_mb(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
