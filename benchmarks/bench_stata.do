*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for merton-rs
*
* Uses strictly built-in Stata 19.5 SE commands (import delimited, timer, file,
* summarize) and Mata (vectorized 2x2 damped Newton-Raphson, Cody 1969 erfcx,
* Brent 1D fallback, KMV iterative solver, Black-Cox, Leland, Leland-Toft) —
* zero external SSC packages required.
*
* Implements the exact mathematical specification in docs/MATH_SPEC.md
* (matching benchmarks/bench_python.py):
*   1. Parity suite on benchmarks/data/parity.csv (1,000 firm-months + 450 KMV windows)
*   2. Scale benchmark on benchmarks/data/scale.csv (5,000 firms x 120 months = 600,000 rows)
*   3. Optional real SEC EDGAR validation on $REAL_DATA_DIR/corporate_debt_at_risk_real.csv
*
* Writes clean valid JSON to benchmarks/stata_results.json.

clear all
set more off
set seed 42
timer clear
set type double

* ---------------------------------------------------------------------------
* Mata Numerical & Structural Credit Risk Engine
* ---------------------------------------------------------------------------
mata:
mata set matastrict off

real scalar inv_sqrt_2()  return(0.7071067811865475244)
real scalar inv_sqrt_pi() return(0.56418958354775628695)
real scalar inv_sqrt_2pi() return(0.39894228040143267794)

string scalar jescape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(out)
}

string scalar jquote(string scalar s)
{
    return(char(34) + jescape(s) + char(34))
}

string scalar jnum(real scalar x)
{
    string scalar s, head, tail
    real scalar epos
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    epos = strpos(s, "e")
    if (epos == 0) epos = strpos(s, "E")
    if (epos > 0) {
        head = substr(s, 1, epos - 1)
        tail = substr(s, epos, .)
        if (substr(head, strlen(head), 1) == ".") head = head + "0"
        s = head + tail
    }
    else {
        if (substr(s, strlen(s), 1) == ".") s = s + "0"
    }
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

real scalar clamp_s(real scalar x, real scalar lo, real scalar hi)
{
    if (x < lo) return(lo)
    if (x > hi) return(hi)
    return(x)
}

real colvector clamp_v(real colvector x, real scalar lo, real scalar hi)
{
    real colvector r
    r = x
    r = r :+ (lo :- r) :* (r :< lo)
    r = r :+ (hi :- r) :* (r :> hi)
    return(r)
}

real scalar median_colvec(real colvector x)
{
    real colvector sx
    real scalar n
    n = rows(x)
    if (n <= 0) return(.)
    sx = sort(x, 1)
    if (mod(n, 2) == 1) return(sx[(n + 1) / 2])
    return(0.5 * (sx[n / 2] + sx[n / 2 + 1]))
}

/* ---------------------------------------------------------------------------
 * Cody (1969) Rational Chebyshev erf / erfc / erfcx (scalar & vectorized)
 * --------------------------------------------------------------------------- */

real scalar calerf_s(real scalar x, real scalar mode)
{
    real scalar y, ysq, xnum, xden, res, del, yhi, val, inv_sqrt_pi_c
    inv_sqrt_pi_c = 0.56418958354775628695
    y = abs(x)

    if (y <= 0.46875) {
        ysq = (y > 1.11e-16 ? y * y : 0.0)
        xnum = (((0.18577770618460315 * ysq + 3.1611237438705656) * ysq + 113.86415415105016) * ysq + 377.48523768530202) * ysq
        xden = (((ysq + 23.601290952344121) * ysq + 244.02463793444417) * ysq + 1282.6165260773723) * ysq
        res = x * (xnum + 3209.3775891384695) / (xden + 2844.2368334391706)
        if (mode != 0) res = 1.0 - res
        if (mode == 2) res = res * exp(y * y)
        return(res)
    }
    else if (y <= 4.0) {
        xnum = (((((((2.1531153547440385e-08 * y + 0.56418849698867009) * y + 8.8831497943883759) * y + 66.119190637141629) * y + 298.63513819740013) * y + 881.95222124176909) * y + 1712.0476126340706) * y + 2051.0783778260715) * y
        xden = (((((((y + 15.744926110709835) * y + 117.69395089131249) * y + 537.18110186200986) * y + 1621.3895745666902) * y + 3290.7992357334596) * y + 4362.6190901432472) * y + 3439.3676741437216) * y
        res = (xnum + 1230.3393547979973) / (xden + 1230.3393548037494)
        if (mode != 2) {
            yhi = trunc(y * 16.0) / 16.0
            del = (y - yhi) * (y + yhi)
            res = res * exp(-yhi * yhi) * exp(-del)
        }
    }
    else if (mode != 2 && y >= 26.543) {
        res = 0.0
    }
    else if (y >= 1.0e154) {
        res = inv_sqrt_pi_c / y
    }
    else {
        ysq = 1.0 / (y * y)
        xnum = ((((0.016315387137302098 * ysq + 0.30532663496123234) * ysq + 0.36034489994980444) * ysq + 0.12578172611122925) * ysq + 0.016083785148742277) * ysq
        xden = ((((ysq + 2.5685201922898224) * ysq + 1.8729528499234605) * ysq + 0.52790510295142841) * ysq + 0.060518341312441319) * ysq
        res = ysq * (xnum + 6.5874916152983780e-04) / (xden + 2.3352049762686919e-03)
        res = (inv_sqrt_pi_c - res) / y
        if (mode != 2) {
            yhi = trunc(y * 16.0) / 16.0
            del = (y - yhi) * (y + yhi)
            res = res * exp(-yhi * yhi) * exp(-del)
        }
    }

    if (mode == 0) {
        val = (0.5 - res) + 0.5
        return(x < 0.0 ? -val : val)
    }
    if (mode == 1) {
        return(x < 0.0 ? 2.0 - res : res)
    }
    if (x < 0.0) {
        if (y >= 26.628) return(.)
        yhi = trunc(y * 16.0) / 16.0
        del = (y - yhi) * (y + yhi)
        return(2.0 * exp(yhi * yhi) * exp(del) - res)
    }
    return(res)
}

real scalar erf_s(real scalar x)   return(calerf_s(x, 0))
real scalar erfcx_s(real scalar x) return(calerf_s(x, 2))

real colvector erfcx_vec(real colvector x)
{
    real colvector absx, out, xsub, ysub, ysq, xnum, xden, yhi, del
    real colvector idx1, idx2, idx3, idx4, idx_neg
    real scalar n, inv_sqrt_pi_c

    inv_sqrt_pi_c = 0.56418958354775628695
    n = rows(x)
    out = J(n, 1, 0.0)
    if (n == 0) return(out)
    absx = abs(x)

    idx1 = selectindex(absx :<= 0.46875)
    if (rows(idx1) > 0) {
        xsub = x[idx1]
        ysub = absx[idx1]
        ysq = ysub :* ysub :* (ysub :> 1.11e-16)
        xnum = (((0.18577770618460315 :* ysq :+ 3.1611237438705656) :* ysq :+ 113.86415415105016) :* ysq :+ 377.48523768530202) :* ysq
        xden = (((ysq :+ 23.601290952344121) :* ysq :+ 244.02463793444417) :* ysq :+ 1282.6165260773723) :* ysq
        out[idx1] = (1.0 :- xsub :* (xnum :+ 3209.3775891384695) :/ (xden :+ 2844.2368334391706)) :* exp(ysub :* ysub)
    }

    idx2 = selectindex(absx :> 0.46875 :& absx :<= 4.0)
    if (rows(idx2) > 0) {
        ysub = absx[idx2]
        xnum = (((((((2.1531153547440385e-08 :* ysub :+ 0.56418849698867009) :* ysub :+ 8.8831497943883759) :* ysub :+ 66.119190637141629) :* ysub :+ 298.63513819740013) :* ysub :+ 881.95222124176909) :* ysub :+ 1712.0476126340706) :* ysub :+ 2051.0783778260715) :* ysub
        xden = (((((((ysub :+ 15.744926110709835) :* ysub :+ 117.69395089131249) :* ysub :+ 537.18110186200986) :* ysub :+ 1621.3895745666902) :* ysub :+ 3290.7992357334596) :* ysub :+ 4362.6190901432472) :* ysub :+ 3439.3676741437216) :* ysub
        out[idx2] = (xnum :+ 1230.3393547979973) :/ (xden :+ 1230.3393548037494)
    }

    idx3 = selectindex(absx :> 4.0 :& absx :< 1.0e154)
    if (rows(idx3) > 0) {
        ysub = absx[idx3]
        ysq = 1.0 :/ (ysub :* ysub)
        xnum = ((((0.016315387137302098 :* ysq :+ 0.30532663496123234) :* ysq :+ 0.36034489994980444) :* ysq :+ 0.12578172611122925) :* ysq :+ 0.016083785148742277) :* ysq
        xden = ((((ysq :+ 2.5685201922898224) :* ysq :+ 1.8729528499234605) :* ysq :+ 0.52790510295142841) :* ysq :+ 0.060518341312441319) :* ysq
        out[idx3] = (inv_sqrt_pi_c :- ysq :* (xnum :+ 6.5874916152983780e-04) :/ (xden :+ 2.3352049762686919e-03)) :/ ysub
    }

    idx4 = selectindex(absx :>= 1.0e154)
    if (rows(idx4) > 0) {
        out[idx4] = inv_sqrt_pi_c :/ absx[idx4]
    }

    idx_neg = selectindex(x :< 0.0 :& absx :> 0.46875)
    if (rows(idx_neg) > 0) {
        ysub = absx[idx_neg]
        yhi = trunc(ysub :* 16.0) :/ 16.0
        del = (ysub :- yhi) :* (ysub :+ yhi)
        out[idx_neg] = 2.0 :* exp(yhi :* yhi) :* exp(del) :- out[idx_neg]
    }
    return(out)
}

real scalar exp_times_norm_cdf_s(real scalar a, real scalar z)
{
    real scalar arg
    if (z < 0.0) {
        arg = a - 0.5 * z * z
        if (arg < -745.0) return(0.0)
        return(0.5 * exp(arg) * erfcx_s(-z * inv_sqrt_2()))
    }
    if (a > 709.0) {
        return(exp(a + lnnormal(z)))
    }
    return(exp(a) * normal(z))
}

/* ---------------------------------------------------------------------------
 * 1. Merton (1974) Forward Valuation & 2x2 Newton + 1D Brent Fallback
 * --------------------------------------------------------------------------- */

struct BsOut {
    real scalar equity
    real scalar d1
    real scalar d2
    real scalar phi_d1
    real scalar phi_d2
}

struct MertonVal {
    real scalar asset_value
    real scalar asset_vol
    real scalar equity_value
    real scalar debt_value
    real scalar equity_vol
    real scalar d1
    real scalar d2
    real scalar dd_q
    real scalar pd_q
    real scalar dd_p
    real scalar edf_p
    real scalar debt_yield
    real scalar credit_spread
    real scalar lgd_q
    real scalar delta
    real scalar gamma
    real scalar vega
    real scalar rho
    real scalar theta
    real scalar jacobian_det
    real scalar residual_norm
}

struct BsOut scalar bs_equity_s(
    real scalar v,
    real scalar f,
    real scalar t,
    real scalar r,
    real scalar delta,
    real scalar sigma
)
{
    struct BsOut scalar out
    real scalar sqrt_t, s_sqrt_t, disc_d, disc_r, arg, e_val
    sqrt_t = sqrt(t)
    s_sqrt_t = sigma * sqrt_t
    disc_d = exp(-delta * t)
    disc_r = exp(-r * t)
    out.d1 = (ln(v / f) + (r - delta + 0.5 * sigma * sigma) * t) / s_sqrt_t
    out.d2 = out.d1 - s_sqrt_t
    out.phi_d1 = normal(out.d1)
    out.phi_d2 = normal(out.d2)
    if (out.d1 < -3.0) {
        arg = -0.5 * out.d1 * out.d1
        if (arg < -745.0) {
            e_val = 0.0
        }
        else {
            e_val = 0.5 * v * disc_d * exp(arg) * (erfcx_s(-out.d1 * inv_sqrt_2()) - erfcx_s(-out.d2 * inv_sqrt_2()))
            if (e_val < 0.0) e_val = 0.0
        }
    }
    else {
        e_val = v * disc_d * out.phi_d1 - f * disc_r * out.phi_d2
        if (e_val < 0.0) e_val = 0.0
    }
    out.equity = e_val
    return(out)
}

struct MertonVal scalar price_merton_s(
    real scalar v,
    real scalar sigma,
    real scalar f,
    real scalar t,
    real scalar r,
    real scalar delta,
    real scalar drift
)
{
    struct BsOut scalar bs
    struct MertonVal scalar m
    real scalar disc_d, disc_r, sqrt_t, s_sqrt_t, pdf_d1, sf_d1, ln_d_lev
    real scalar arg, diff, log_ratio, j11, j12, j21, j22

    bs = bs_equity_s(v, f, t, r, delta, sigma)
    disc_d = exp(-delta * t)
    disc_r = exp(-r * t)
    sqrt_t = sqrt(t)
    s_sqrt_t = sigma * sqrt_t
    pdf_d1 = normalden(bs.d1)
    sf_d1 = normal(-bs.d1)

    m.asset_value = v
    m.asset_vol = sigma
    m.equity_value = bs.equity
    m.debt_value = f * disc_r * bs.phi_d2 + v * disc_d * sf_d1
    m.d1 = bs.d1
    m.d2 = bs.d2

    ln_d_lev = ln(f / v) - (r - delta) * t
    if (bs.d2 > 2.0) {
        arg = -0.5 * bs.d2 * bs.d2
        if (arg < -745.0) {
            m.credit_spread = 0.0
            m.debt_yield = r
        }
        else {
            diff = 0.5 * exp(arg) * (erfcx_s(bs.d1 * inv_sqrt_2()) - erfcx_s(bs.d2 * inv_sqrt_2()))
            m.credit_spread = -ln1p(diff) / t
            if (m.credit_spread < 0.0) m.credit_spread = 0.0
            m.debt_yield = r + m.credit_spread
        }
    }
    else {
        m.debt_yield = -ln(m.debt_value / f) / t
        m.credit_spread = m.debt_yield - r
    }

    if (bs.d2 > 1.0) {
        m.lgd_q = clamp_s(1.0 - erfcx_s(bs.d1 * inv_sqrt_2()) / erfcx_s(bs.d2 * inv_sqrt_2()), 0.0, 1.0)
    }
    else {
        log_ratio = -ln_d_lev + lnnormal(-bs.d1) - lnnormal(-bs.d2)
        m.lgd_q = clamp_s(1.0 - exp(log_ratio), 0.0, 1.0)
    }

    m.dd_q = bs.d2
    m.pd_q = normal(-bs.d2)
    m.dd_p = (!missing(drift) ? (ln(v / f) + (drift - delta - 0.5 * sigma * sigma) * t) / s_sqrt_t : m.dd_q)
    m.edf_p = normal(-m.dd_p)

    m.delta = disc_d * bs.phi_d1
    m.gamma = disc_d * pdf_d1 / (v * s_sqrt_t)
    m.vega = v * disc_d * pdf_d1 * sqrt_t
    m.rho = f * t * disc_r * bs.phi_d2
    m.theta = -(v * disc_d * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * f * disc_r * bs.phi_d2 + delta * v * disc_d * bs.phi_d1
    m.equity_vol = (bs.equity > 0.0 ? (v * m.delta / bs.equity) * sigma : 0.0)

    j11 = disc_d * bs.phi_d1
    j12 = v * disc_d * pdf_d1 * sqrt_t
    j21 = disc_d * (sigma * bs.phi_d1 + pdf_d1 / sqrt_t)
    j22 = v * disc_d * (bs.phi_d1 - bs.d2 * pdf_d1)
    m.jacobian_det = j11 * j22 - j12 * j21
    m.residual_norm = 0.0
    return(m)
}

real scalar merton_psi_d2(
    real scalar d2,
    real scalar se_obs,
    real scalar ratio_f_e,
    real scalar ln_pv_f,
    real scalar target_ln,
    real scalar sqrt_t
)
{
    real scalar sigma_a, s, d1, log_term
    sigma_a = se_obs / (1.0 + ratio_f_e * normal(d2))
    s = sigma_a * sqrt_t
    d1 = d2 + s
    if (d1 < -1.0) {
        log_term = -0.5 * d2 * d2 + ln(0.5 * erfcx_s(-d1 * inv_sqrt_2()))
    }
    else {
        log_term = d2 * s + 0.5 * s * s + lnnormal(d1)
    }
    return(ln_pv_f + log_term + ln(sigma_a) - target_ln)
}

real rowvector solve_merton_1d_brent_s(
    real scalar e_obs,
    real scalar se_obs,
    real scalar f,
    real scalar t,
    real scalar r,
    real scalar delta
)
{
    real scalar pv_f, ratio_f_e, ln_pv_f, target_ln, sqrt_t
    real scalar lo, hi, f_lo, f_hi, a, b, c, fa, fb, fc, d, e, xm, p, q, r1, s, tol1
    real scalar d2_star, sigma_a, v_star, disc_d, res1, res2, res_inf
    struct BsOut scalar bs
    real scalar k

    pv_f = f * exp(-r * t)
    ratio_f_e = pv_f / e_obs
    ln_pv_f = ln(f) - r * t
    target_ln = ln(se_obs * e_obs)
    sqrt_t = sqrt(t)

    lo = -8.0
    hi = 8.0
    f_lo = merton_psi_d2(lo, se_obs, ratio_f_e, ln_pv_f, target_ln, sqrt_t)
    f_hi = merton_psi_d2(hi, se_obs, ratio_f_e, ln_pv_f, target_ln, sqrt_t)
    for (k = 1; k <= 12; k++) {
        if (f_lo <= 0.0 && f_hi >= 0.0) break
        if (f_lo > 0.0) {
            lo = lo * 2.0
            f_lo = merton_psi_d2(lo, se_obs, ratio_f_e, ln_pv_f, target_ln, sqrt_t)
        }
        if (f_hi < 0.0) {
            hi = hi * 2.0
            f_hi = merton_psi_d2(hi, se_obs, ratio_f_e, ln_pv_f, target_ln, sqrt_t)
        }
    }

    a = lo; b = hi; c = b
    fa = f_lo; fb = f_hi; fc = fb
    d = b - a; e = d
    for (k = 1; k <= 200; k++) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a; fc = fa; d = b - a; e = d
        }
        if (abs(fc) < abs(fb)) {
            a = b; b = c; c = a
            fa = fb; fb = fc; fc = fa
        }
        tol1 = 2.0 * 2.2204460492503131e-16 * abs(b) + 0.5 * 1e-14
        xm = 0.5 * (c - b)
        if (abs(xm) <= tol1 || fb == 0.0) break
        if (abs(e) >= tol1 && abs(fa) > abs(fb)) {
            s = fb / fa
            if (a == c) {
                p = 2.0 * xm * s
                q = 1.0 - s
            }
            else {
                q = fa / fc
                r1 = fb / fc
                p = s * (2.0 * xm * q * (q - r1) - (b - a) * (r1 - 1.0))
                q = (q - 1.0) * (r1 - 1.0) * (s - 1.0)
            }
            if (p > 0.0) q = -q
            p = abs(p)
            if (2.0 * p < min((3.0 * xm * q - abs(tol1 * q), abs(e * q)))) {
                e = d
                d = p / q
            }
            else {
                d = xm; e = d
            }
        }
        else {
            d = xm; e = d
        }
        a = b; fa = fb
        b = b + (abs(d) > tol1 ? d : (xm >= 0.0 ? tol1 : -tol1))
        fb = merton_psi_d2(b, se_obs, ratio_f_e, ln_pv_f, target_ln, sqrt_t)
    }

    d2_star = b
    sigma_a = se_obs / (1.0 + ratio_f_e * normal(d2_star))
    v_star = exp(ln(f) - (r - delta) * t + d2_star * sigma_a * sqrt_t + 0.5 * sigma_a * sigma_a * t)
    disc_d = exp(-delta * t)
    bs = bs_equity_s(v_star, f, t, r, delta, sigma_a)
    res1 = (bs.equity - e_obs) / e_obs
    res2 = (v_star * disc_d * bs.phi_d1 * sigma_a - se_obs * e_obs) / (se_obs * e_obs)
    res_inf = max((abs(res1), abs(res2)))
    return((v_star, sigma_a, res_inf))
}

real rowvector solve_merton_2x2_s(
    real scalar e_obs,
    real scalar se_obs,
    real scalar f,
    real scalar t,
    real scalar r,
    real scalar delta,
    real scalar tol,
    real scalar max_iter
)
{
    real scalar sqrt_t, disc_d, disc_r, rmd, se_e_obs, e_undisc
    real scalar v0, s0, u0, u1, v, sigma, pdf_d1, res1, res2, res_inf
    real scalar j11, j12, j21, j22, jt11, jt12, jt21, jt22, det, du0, du1, step_inf, scale
    real scalar merit, eta, cand0, cand1, vc, sc, rc1, rc2, mc, accepted, converged
    real scalar it, bt
    struct BsOut scalar bs

    sqrt_t = sqrt(t)
    disc_d = exp(-delta * t)
    disc_r = exp(-r * t)
    rmd = r - delta
    se_e_obs = se_obs * e_obs
    e_undisc = e_obs / disc_d
    v0 = e_undisc + f * exp(-rmd * t)
    s0 = max((se_obs * e_undisc / v0, 1e-6))

    u0 = ln(v0)
    u1 = ln(s0)
    converged = 0
    res_inf = .

    for (it = 1; it <= max_iter; it++) {
        v = exp(u0)
        sigma = exp(u1)
        if (missing(v) || missing(sigma) || v <= 0.0 || sigma <= 0.0) break

        bs = bs_equity_s(v, f, t, r, delta, sigma)
        pdf_d1 = normalden(bs.d1)
        res1 = (bs.equity - e_obs) / e_obs
        res2 = (v * disc_d * bs.phi_d1 * sigma - se_e_obs) / se_e_obs
        res_inf = max((abs(res1), abs(res2)))
        if (res_inf <= tol) {
            converged = 1
            break
        }

        j11 = disc_d * bs.phi_d1
        j12 = v * disc_d * pdf_d1 * sqrt_t
        j21 = disc_d * (sigma * bs.phi_d1 + pdf_d1 / sqrt_t)
        j22 = v * disc_d * (bs.phi_d1 - bs.d2 * pdf_d1)

        jt11 = (j11 * v) / e_obs
        jt12 = (j12 * sigma) / e_obs
        jt21 = (j21 * v) / se_e_obs
        jt22 = (j22 * sigma) / se_e_obs

        det = jt11 * jt22 - jt12 * jt21
        if (missing(det) || abs(det) < 1e-300) break
        du0 = (-res1 * jt22 + res2 * jt12) / det
        du1 = (-jt11 * res2 + jt21 * res1) / det
        if (missing(du0) || missing(du1)) break

        step_inf = max((abs(du0), abs(du1)))
        if (step_inf > 4.0) {
            scale = 4.0 / step_inf
            du0 = du0 * scale
            du1 = du1 * scale
        }

        merit = 0.5 * (res1 * res1 + res2 * res2)
        eta = 1.0
        accepted = 0
        for (bt = 1; bt <= 30; bt++) {
            cand0 = u0 + eta * du0
            cand1 = u1 + eta * du1
            vc = exp(cand0)
            sc = exp(cand1)
            if (!missing(vc) && !missing(sc) && vc > 0.0 && sc > 0.0) {
                bs = bs_equity_s(vc, f, t, r, delta, sc)
                rc1 = (bs.equity - e_obs) / e_obs
                rc2 = (vc * disc_d * bs.phi_d1 * sc - se_e_obs) / se_e_obs
                mc = 0.5 * (rc1 * rc1 + rc2 * rc2)
                if (!missing(mc) && (mc <= (1.0 - 1e-4 * eta) * merit || max((abs(rc1), abs(rc2))) <= tol)) {
                    u0 = cand0
                    u1 = cand1
                    res_inf = max((abs(rc1), abs(rc2)))
                    accepted = 1
                    break
                }
            }
            eta = eta * 0.5
        }
        if (!accepted) break
        if (res_inf <= tol) {
            converged = 1
            break
        }
    }

    if (!converged) {
        return(solve_merton_1d_brent_s(e_obs, se_obs, f, t, r, delta))
    }
    return((exp(u0), exp(u1), res_inf))
}

/* ---------------------------------------------------------------------------
 * 2. Vectorized Merton 2x2 Newton-Raphson Solver for 600k Scale Panel
 * --------------------------------------------------------------------------- */

struct MertonScaleStats {
    real scalar n_rows
    real scalar mean_asset_value
    real scalar median_asset_value
    real scalar mean_asset_vol
    real scalar median_asset_vol
    real scalar mean_dd_q
    real scalar mean_dd_p
    real scalar median_dd_p
    real scalar mean_edf_p
    real scalar debt_weighted_edf
    real scalar mean_credit_spread_bps
    real scalar debt_weighted_spread_bps
    real scalar mean_lgd_q
    real scalar debt_at_risk_dd_share
    real scalar max_newton_residual
}

struct MertonScaleStats scalar solve_merton_scale_vec(
    real colvector e_obs,
    real colvector se_obs,
    real colvector f,
    real colvector t,
    real colvector r,
    real colvector delta,
    real colvector drift,
    real scalar tol,
    real scalar max_iter
)
{
    real scalar n, it, bt, i, is2, is2pi, tot_f
    real colvector sqrt_t, disc_d, disc_r, rmd, ln_f, se_e_obs, e_undisc
    real colvector v, sigma, u0, u1, active_idx, keep_mask
    real colvector u0_a, u1_a, v_a, s_a, f_a, ln_f_a, t_a, sqrt_t_a, rmd_a, dd_a, dr_a, eo_a, seo_a
    real colvector s_sqrt_t, d1, d2, phi_d1, phi_d2, pdf_d1, e_mod
    real colvector otm, d1_o, d2_o, res1, res2, res_inf, done
    real colvector j11, j12, j21, j22, det, du0, du1, step_inf, clip_scale
    real colvector eta, u0_next, u1_next, merit0, bad_pos, b_idx
    real colvector u0_c, u1_c, v_c, s_c, st_c, d1_c, d2_c, pd1_c, pd2_c, ec, r1_c, r2_c, mc, ok
    real colvector v_star, s_star, ln_v_f, sf_d1, debt_val, credit_spread, high_d2, d1_h, d2_h, t_h, diff
    real colvector ln_d_lev, lgd_q, hi_lgd, dd_q, dd_p, edf_p, e_chk, res_norm, dar_mask
    real rowvector fb_sol
    struct MertonScaleStats scalar stats

    is2 = inv_sqrt_2()
    is2pi = inv_sqrt_2pi()
    n = rows(e_obs)

    sqrt_t = sqrt(t)
    disc_d = exp(-delta :* t)
    disc_r = exp(-r :* t)
    rmd = r :- delta
    ln_f = ln(f)
    se_e_obs = se_obs :* e_obs

    e_undisc = e_obs :/ disc_d
    v = e_undisc :+ f :* exp(-rmd :* t)
    sigma = se_obs :* e_undisc :/ v
    sigma = sigma :+ (1e-6 :- sigma) :* (sigma :< 1e-6)
    u0 = ln(v)
    u1 = ln(sigma)

    active_idx = (1::n)

    for (it = 1; it <= max_iter; it++) {
        if (rows(active_idx) == 0) break

        u0_a = u0[active_idx]
        u1_a = u1[active_idx]
        v_a = exp(u0_a)
        s_a = exp(u1_a)
        f_a = f[active_idx]
        ln_f_a = ln_f[active_idx]
        t_a = t[active_idx]
        sqrt_t_a = sqrt_t[active_idx]
        rmd_a = rmd[active_idx]
        dd_a = disc_d[active_idx]
        dr_a = disc_r[active_idx]
        eo_a = e_obs[active_idx]
        seo_a = se_e_obs[active_idx]

        s_sqrt_t = s_a :* sqrt_t_a
        d1 = (u0_a :- ln_f_a :+ (rmd_a :+ 0.5 :* s_a :* s_a) :* t_a) :/ s_sqrt_t
        d2 = d1 :- s_sqrt_t

        phi_d1 = normal(d1)
        phi_d2 = normal(d2)
        pdf_d1 = is2pi :* exp(-0.5 :* d1 :* d1)

        e_mod = v_a :* dd_a :* phi_d1 :- f_a :* dr_a :* phi_d2
        otm = selectindex(d1 :< -3.0)
        if (rows(otm) > 0) {
            d1_o = d1[otm]
            d2_o = d2[otm]
            e_mod[otm] = 0.5 :* v_a[otm] :* dd_a[otm] :* exp(-0.5 :* d1_o :* d1_o) :* (erfcx_vec(-d1_o :* is2) :- erfcx_vec(-d2_o :* is2))
        }

        res1 = (e_mod :- eo_a) :/ eo_a
        res2 = (v_a :* dd_a :* phi_d1 :* s_a :- seo_a) :/ seo_a
        res_inf = rowmax((abs(res1), abs(res2)))

        done = (res1 :< .) :& (res2 :< .) :& (res_inf :<= tol)
        keep_mask = !done
        if (sum(keep_mask) == 0) break

        if (sum(done) > 0) {
            active_idx = select(active_idx, keep_mask)
            u0_a = select(u0_a, keep_mask)
            u1_a = select(u1_a, keep_mask)
            v_a = select(v_a, keep_mask)
            s_a = select(s_a, keep_mask)
            f_a = select(f_a, keep_mask)
            ln_f_a = select(ln_f_a, keep_mask)
            t_a = select(t_a, keep_mask)
            sqrt_t_a = select(sqrt_t_a, keep_mask)
            rmd_a = select(rmd_a, keep_mask)
            dd_a = select(dd_a, keep_mask)
            dr_a = select(dr_a, keep_mask)
            eo_a = select(eo_a, keep_mask)
            seo_a = select(seo_a, keep_mask)
            d2 = select(d2, keep_mask)
            phi_d1 = select(phi_d1, keep_mask)
            pdf_d1 = select(pdf_d1, keep_mask)
            res1 = select(res1, keep_mask)
            res2 = select(res2, keep_mask)
        }

        j11 = dd_a :* phi_d1 :* v_a :/ eo_a
        j12 = v_a :* dd_a :* pdf_d1 :* sqrt_t_a :* s_a :/ eo_a
        j21 = dd_a :* (s_a :* phi_d1 :+ pdf_d1 :/ sqrt_t_a) :* v_a :/ seo_a
        j22 = v_a :* dd_a :* (phi_d1 :- d2 :* pdf_d1) :* s_a :/ seo_a

        det = j11 :* j22 :- j12 :* j21
        keep_mask = (det :< .) :& (abs(det) :>= 1e-300)
        if (sum(keep_mask) == 0) break
        if (sum(!keep_mask) > 0) {
            active_idx = select(active_idx, keep_mask)
            u0_a = select(u0_a, keep_mask)
            u1_a = select(u1_a, keep_mask)
            f_a = select(f_a, keep_mask)
            ln_f_a = select(ln_f_a, keep_mask)
            t_a = select(t_a, keep_mask)
            sqrt_t_a = select(sqrt_t_a, keep_mask)
            rmd_a = select(rmd_a, keep_mask)
            dd_a = select(dd_a, keep_mask)
            dr_a = select(dr_a, keep_mask)
            eo_a = select(eo_a, keep_mask)
            seo_a = select(seo_a, keep_mask)
            res1 = select(res1, keep_mask)
            res2 = select(res2, keep_mask)
            j11 = select(j11, keep_mask)
            j12 = select(j12, keep_mask)
            j21 = select(j21, keep_mask)
            j22 = select(j22, keep_mask)
            det = select(det, keep_mask)
        }
        du0 = (-res1 :* j22 :+ res2 :* j12) :/ det
        du1 = (-j11 :* res2 :+ j21 :* res1) :/ det

        step_inf = rowmax((abs(du0), abs(du1)))
        clip_scale = 1.0 :+ ((4.0 :/ (step_inf :+ (step_inf :< 1e-30))) :- 1.0) :* (step_inf :> 4.0)
        du0 = du0 :* clip_scale
        du1 = du1 :* clip_scale

        eta = J(rows(active_idx), 1, 1.0)
        u0_next = u0_a :+ du0
        u1_next = u1_a :+ du1
        merit0 = 0.5 :* (res1 :* res1 :+ res2 :* res2)
        bad_pos = (1::rows(active_idx))

        for (bt = 1; bt <= 12; bt++) {
            if (rows(bad_pos) == 0) break
            u0_c = u0_a[bad_pos] :+ eta[bad_pos] :* du0[bad_pos]
            u1_c = u1_a[bad_pos] :+ eta[bad_pos] :* du1[bad_pos]
            v_c = exp(u0_c)
            s_c = exp(u1_c)
            st_c = s_c :* sqrt_t_a[bad_pos]
            d1_c = (u0_c :- ln_f_a[bad_pos] :+ (rmd_a[bad_pos] :+ 0.5 :* s_c :* s_c) :* t_a[bad_pos]) :/ st_c
            d2_c = d1_c :- st_c
            pd1_c = normal(d1_c)
            pd2_c = normal(d2_c)
            ec = v_c :* dd_a[bad_pos] :* pd1_c :- f_a[bad_pos] :* dr_a[bad_pos] :* pd2_c
            otm = selectindex(d1_c :< -3.0)
            if (rows(otm) > 0) {
                d1_o = d1_c[otm]
                d2_o = d2_c[otm]
                ec[otm] = 0.5 :* v_c[otm] :* dd_a[bad_pos[otm]] :* exp(-0.5 :* d1_o :* d1_o) :* (erfcx_vec(-d1_o :* is2) :- erfcx_vec(-d2_o :* is2))
            }
            r1_c = (ec :- eo_a[bad_pos]) :/ eo_a[bad_pos]
            r2_c = (v_c :* dd_a[bad_pos] :* pd1_c :* s_c :- seo_a[bad_pos]) :/ seo_a[bad_pos]
            mc = 0.5 :* (r1_c :* r1_c :+ r2_c :* r2_c)
            ok = (mc :< .) :& (r1_c :< .) :& (r2_c :< .) :& ((mc :<= (1.0 :- 1e-4 :* eta[bad_pos]) :* merit0[bad_pos]) :| (rowmax((abs(r1_c), abs(r2_c))) :<= tol))
            if (sum(ok) > 0) {
                b_idx = select(bad_pos, ok)
                u0_next[b_idx] = select(u0_c, ok)
                u1_next[b_idx] = select(u1_c, ok)
            }
            if (sum(!ok) == 0) break
            bad_pos = select(bad_pos, !ok)
            eta[bad_pos] = eta[bad_pos] :* 0.5
        }

        u0[active_idx] = u0_next
        u1[active_idx] = u1_next
        active_idx = select(active_idx, step_inf :> tol)
    }

    v_star = exp(u0)
    s_star = exp(u1)

    s_sqrt_t = s_star :* sqrt_t
    ln_v_f = u0 :- ln_f
    d1 = (ln_v_f :+ (rmd :+ 0.5 :* s_star :* s_star) :* t) :/ s_sqrt_t
    d2 = d1 :- s_sqrt_t
    phi_d1 = normal(d1)
    phi_d2 = normal(d2)
    e_chk = v_star :* disc_d :* phi_d1 :- f :* disc_r :* phi_d2
    otm = selectindex(d1 :< -3.0)
    if (rows(otm) > 0) {
        d1_o = d1[otm]
        d2_o = d2[otm]
        e_chk[otm] = 0.5 :* v_star[otm] :* disc_d[otm] :* exp(-0.5 :* d1_o :* d1_o) :* (erfcx_vec(-d1_o :* is2) :- erfcx_vec(-d2_o :* is2))
    }
    res_norm = rowmax((abs(e_chk :- e_obs) :/ e_obs, abs(v_star :* disc_d :* phi_d1 :* s_star :- se_e_obs) :/ se_e_obs))
    active_idx = selectindex((e_chk :>= .) :| (phi_d1 :>= .) :| (res_norm :>= .) :| (res_norm :> 1e-11))
    if (rows(active_idx) > 0) {
        for (i = 1; i <= rows(active_idx); i++) {
            bt = active_idx[i]
            fb_sol = solve_merton_2x2_s(e_obs[bt], se_obs[bt], f[bt], t[bt], r[bt], delta[bt], tol, 64)
            u0[bt] = ln(fb_sol[1])
            u1[bt] = ln(fb_sol[2])
            v_star[bt] = fb_sol[1]
            s_star[bt] = fb_sol[2]
            res_norm[bt] = fb_sol[3]
        }
        s_sqrt_t = s_star :* sqrt_t
        ln_v_f = u0 :- ln_f
        d1 = (ln_v_f :+ (rmd :+ 0.5 :* s_star :* s_star) :* t) :/ s_sqrt_t
        d2 = d1 :- s_sqrt_t
        phi_d1 = normal(d1)
        phi_d2 = normal(d2)
    }
    sf_d1 = normal(-d1)

    debt_val = f :* disc_r :* phi_d2 :+ v_star :* disc_d :* sf_d1
    credit_spread = -ln(debt_val :/ f) :/ t :- r
    high_d2 = selectindex(d2 :> 2.0)
    if (rows(high_d2) > 0) {
        d1_h = d1[high_d2]
        d2_h = d2[high_d2]
        t_h = t[high_d2]
        diff = 0.5 :* exp(-0.5 :* d2_h :* d2_h) :* (erfcx_vec(d1_h :* is2) :- erfcx_vec(d2_h :* is2))
        diff = -ln1p(diff) :/ t_h
        diff = diff :* (diff :> 0.0)
        credit_spread[high_d2] = diff
    }

    ln_d_lev = -ln_v_f :- rmd :* t
    lgd_q = clamp_v(1.0 :- exp(-ln_d_lev :+ lnnormal(-d1) :- lnnormal(-d2)), 0.0, 1.0)
    hi_lgd = selectindex(d2 :> 1.0)
    if (rows(hi_lgd) > 0) {
        lgd_q[hi_lgd] = clamp_v(1.0 :- erfcx_vec(d1[hi_lgd] :* is2) :/ erfcx_vec(d2[hi_lgd] :* is2), 0.0, 1.0)
    }

    dd_q = d2
    dd_p = (ln_v_f :+ (drift :- delta :- 0.5 :* s_star :* s_star) :* t) :/ s_sqrt_t
    edf_p = normal(-dd_p)

    tot_f = sum(f)
    dar_mask = (dd_p :< 1.0)

    stats.n_rows = n
    stats.mean_asset_value = mean(v_star)
    stats.median_asset_value = median_colvec(v_star)
    stats.mean_asset_vol = mean(s_star)
    stats.median_asset_vol = median_colvec(s_star)
    stats.mean_dd_q = mean(dd_q)
    stats.mean_dd_p = mean(dd_p)
    stats.median_dd_p = median_colvec(dd_p)
    stats.mean_edf_p = mean(edf_p)
    stats.debt_weighted_edf = sum(f :* edf_p) / tot_f
    stats.mean_credit_spread_bps = mean(credit_spread) * 10000.0
    stats.debt_weighted_spread_bps = (sum(f :* credit_spread) / tot_f) * 10000.0
    stats.mean_lgd_q = mean(lgd_q)
    stats.debt_at_risk_dd_share = sum(f :* dar_mask) / tot_f
    stats.max_newton_residual = max(res_norm)
    return(stats)
}

/* ---------------------------------------------------------------------------
 * 3. Bharath-Shumway (2008) Naive DD & Iterative KMV Panel Solver
 * --------------------------------------------------------------------------- */

struct NaiveOut {
    real scalar naive_asset_value
    real scalar naive_debt_vol
    real scalar naive_asset_vol
    real scalar naive_dd
    real scalar naive_edf
}

struct NaiveOut scalar compute_naive_dd_s(
    real scalar e,
    real scalar se,
    real scalar f,
    real scalar trailing_ret,
    real scalar t
)
{
    struct NaiveOut scalar out
    out.naive_asset_value = e + f
    out.naive_debt_vol = 0.05 + 0.25 * se
    out.naive_asset_vol = (e / out.naive_asset_value) * se + (f / out.naive_asset_value) * out.naive_debt_vol
    out.naive_dd = (ln(out.naive_asset_value / f) + (trailing_ret - 0.5 * out.naive_asset_vol * out.naive_asset_vol) * t) / (out.naive_asset_vol * sqrt(t))
    out.naive_edf = normal(-out.naive_dd)
    return(out)
}

real scalar invert_bs_1d_s(
    real scalar target_e,
    real scalar f,
    real scalar t,
    real scalar r,
    real scalar delta,
    real scalar sigma,
    real scalar v_guess,
    real scalar inner_tol
)
{
    real scalar lo, hi, v, scale_tol, disc_d, gap, deriv, v_next
    real scalar a, b, c, fa, fb, fc, d, e, xm, p, q, r1, s, tol1
    struct BsOut scalar bs
    real scalar k

    lo = target_e * exp(delta * t)
    hi = lo + f * exp(-(r - delta) * t)
    scale_tol = inner_tol * max((target_e, 1.0))
    disc_d = exp(-delta * t)

    v = clamp_s(v_guess, lo, hi)
    for (k = 1; k <= 30; k++) {
        bs = bs_equity_s(v, f, t, r, delta, sigma)
        gap = bs.equity - target_e
        if (abs(gap) <= scale_tol) return(v)
        deriv = disc_d * bs.phi_d1
        if (deriv <= 1e-30) break
        v_next = v - gap / deriv
        if (v_next < lo || v_next > hi) break
        if (abs(v_next - v) <= inner_tol * max((1.0, abs(v)))) return(v_next)
        v = v_next
    }

    /* Bracketed Brent fallback on [lo, hi] */
    a = lo; b = hi
    bs = bs_equity_s(a, f, t, r, delta, sigma)
    fa = bs.equity - target_e
    if (abs(fa) <= scale_tol) return(a)
    bs = bs_equity_s(b, f, t, r, delta, sigma)
    fb = bs.equity - target_e
    if (abs(fb) <= scale_tol) return(b)
    c = b; fc = fb; d = b - a; e = d
    for (k = 1; k <= 200; k++) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a; fc = fa; d = b - a; e = d
        }
        if (abs(fc) < abs(fb)) {
            a = b; b = c; c = a
            fa = fb; fb = fc; fc = fa
        }
        tol1 = 2.0 * 2.2204460492503131e-16 * abs(b) + 0.5 * inner_tol
        xm = 0.5 * (c - b)
        if (abs(xm) <= tol1 || abs(fb) <= scale_tol) break
        if (abs(e) >= tol1 && abs(fa) > abs(fb)) {
            s = fb / fa
            if (a == c) {
                p = 2.0 * xm * s; q = 1.0 - s
            }
            else {
                q = fa / fc; r1 = fb / fc
                p = s * (2.0 * xm * q * (q - r1) - (b - a) * (r1 - 1.0))
                q = (q - 1.0) * (r1 - 1.0) * (s - 1.0)
            }
            if (p > 0.0) q = -q
            p = abs(p)
            if (2.0 * p < min((3.0 * xm * q - abs(tol1 * q), abs(e * q)))) {
                e = d; d = p / q
            }
            else {
                d = xm; e = d
            }
        }
        else {
            d = xm; e = d
        }
        a = b; fa = fb
        b = b + (abs(d) > tol1 ? d : (xm >= 0.0 ? tol1 : -tol1))
        bs = bs_equity_s(b, f, t, r, delta, sigma)
        fb = bs.equity - target_e
    }
    return(b)
}

struct KmvOut {
    real scalar asset_value
    real scalar asset_vol
    real scalar asset_drift
    real scalar dd_p
    real scalar edf_p
    real scalar dd_q
    real scalar pd_q
    real scalar naive_dd
    real scalar naive_edf
    real scalar se_asset_vol
    real scalar se_dd
}

struct KmvOut scalar solve_kmv_window_s(
    real colvector eq,
    real colvector df,
    real colvector rf,
    real colvector py,
    real scalar ppy,
    real scalar horizon,
    real scalar tol,
    real scalar inner_tol,
    real scalar max_iter
)
{
    real scalar m, n_ret, var_e, sigma_e, sigma_a, sigma_next, it, j
    real scalar v_star, nu_a, half_s2, s_sqrt_t, ln_vf, dof, span_years, trailing_ret
    real colvector eq_lr, a_lr, v_path, dev_e, dev_a
    struct NaiveOut scalar nv
    struct KmvOut scalar out

    m = rows(eq)
    n_ret = m - 1
    eq_lr = ln(eq[2::m] :/ eq[1::n_ret])
    dev_e = eq_lr :- mean(eq_lr)
    var_e = sum(dev_e :* dev_e) / (n_ret - 1)
    sigma_e = sqrt(ppy * var_e)
    sigma_a = max((sigma_e * eq[m] / (eq[m] + df[m]), 1e-6))

    v_path = eq :* exp(py :* horizon) :+ df :* exp(-(rf :- py) :* horizon)
    for (it = 1; it <= max_iter; it++) {
        for (j = 1; j <= m; j++) {
            v_path[j] = invert_bs_1d_s(eq[j], df[j], horizon, rf[j], py[j], sigma_a, v_path[j], inner_tol)
        }
        a_lr = ln(v_path[2::m] :/ v_path[1::n_ret])
        dev_a = a_lr :- mean(a_lr)
        sigma_next = sqrt(ppy * sum(dev_a :* dev_a) / (n_ret - 1))
        if (abs(sigma_next - sigma_a) < tol) {
            sigma_a = sigma_next
            break
        }
        sigma_a = sigma_next
    }
    for (j = 1; j <= m; j++) {
        v_path[j] = invert_bs_1d_s(eq[j], df[j], horizon, rf[j], py[j], sigma_a, v_path[j], inner_tol)
    }

    v_star = v_path[m]
    nu_a = ppy * ln(v_path[m] / v_path[1]) / n_ret
    half_s2 = 0.5 * sigma_a * sigma_a
    out.asset_value = v_star
    out.asset_vol = sigma_a
    out.asset_drift = nu_a + py[m] + half_s2
    s_sqrt_t = sigma_a * sqrt(horizon)
    ln_vf = ln(v_star / df[m])

    out.dd_p = (ln_vf + (out.asset_drift - py[m] - half_s2) * horizon) / s_sqrt_t
    out.edf_p = normal(-out.dd_p)
    out.dd_q = (ln_vf + (rf[m] - py[m] - half_s2) * horizon) / s_sqrt_t
    out.pd_q = normal(-out.dd_q)

    dof = n_ret - 1
    out.se_asset_vol = sigma_a / sqrt(2.0 * dof)
    span_years = n_ret / ppy
    out.se_dd = sqrt(horizon / span_years + (out.dd_p * out.dd_p) / (2.0 * dof))

    trailing_ret = (eq[m] / eq[1])^(ppy / n_ret) - 1.0
    nv = compute_naive_dd_s(eq[m], sigma_e, df[m], trailing_ret, horizon)
    out.naive_dd = nv.naive_dd
    out.naive_edf = nv.naive_edf
    return(out)
}

/* ---------------------------------------------------------------------------
 * 4. Black & Cox (1976) First-Passage Barrier Model
 * --------------------------------------------------------------------------- */

real scalar first_passage_prob_s(
    real scalar v0,
    real scalar h0,
    real scalar sigma,
    real scalar t,
    real scalar alpha_drift,
    real scalar gamma
)
{
    real scalar b, s2, s_sqrt_t, nu, z1, z2, t1, t2, arg
    if (v0 <= h0) return(1.0)
    b = ln(v0 / h0)
    s2 = sigma * sigma
    s_sqrt_t = sigma * sqrt(t)
    nu = alpha_drift - gamma - 0.5 * s2
    z1 = (-b - nu * t) / s_sqrt_t
    z2 = (-b + nu * t) / s_sqrt_t
    t1 = normal(z1)
    if (z2 < 0.0) {
        arg = -((b + nu * t)^2) / (2.0 * s2 * t)
        t2 = (arg < -745.0 ? 0.0 : 0.5 * exp(arg) * erfcx_s(-z2 * inv_sqrt_2()))
    }
    else {
        t2 = exp_times_norm_cdf_s(-2.0 * (nu / s2) * b, z2)
    }
    return(clamp_s(t1 + t2, 0.0, 1.0))
}

real scalar combined_default_prob_s(
    real scalar v0,
    real scalar f,
    real scalar k,
    real scalar gamma,
    real scalar sigma,
    real scalar t,
    real scalar alpha_drift
)
{
    real scalar h0, b, y, s2, s_sqrt_t, nu, z1, z2, t1, t2, arg
    h0 = k * exp(-gamma * t)
    if (v0 <= h0) return(1.0)
    b = ln(v0 / h0)
    y = max((ln(f / k), 0.0))
    s2 = sigma * sigma
    s_sqrt_t = sigma * sqrt(t)
    nu = alpha_drift - gamma - 0.5 * s2
    z1 = (y - b - nu * t) / s_sqrt_t
    z2 = (-b - y + nu * t) / s_sqrt_t
    t1 = normal(z1)
    if (z2 < 0.0) {
        arg = -((b - y + nu * t)^2 + 4.0 * b * y) / (2.0 * s2 * t)
        t2 = (arg < -745.0 ? 0.0 : 0.5 * exp(arg) * erfcx_s(-z2 * inv_sqrt_2()))
    }
    else {
        t2 = exp_times_norm_cdf_s(-2.0 * (nu / s2) * b, z2)
    }
    return(clamp_s(t1 + t2, 0.0, 1.0))
}

struct BlackCoxVal {
    real scalar initial_barrier
    real scalar barrier_breached
    real scalar equity_value
    real scalar debt_value
    real scalar debt_survival_pv
    real scalar debt_maturity_recovery_pv
    real scalar debt_early_rebate_pv
    real scalar credit_spread
    real scalar pd_hit_q
    real scalar pd_total_q
    real scalar pd_hit_p
    real scalar pd_total_p
    real scalar equity_delta
}

struct BlackCoxVal scalar price_black_cox_s(
    real scalar v0,
    real scalar sigma,
    real scalar f,
    real scalar k,
    real scalar gamma,
    real scalar t,
    real scalar r,
    real scalar delta,
    real scalar alpha,
    real scalar drift
)
{
    struct BlackCoxVal scalar bc
    real scalar h0, rec, y_bc, b, y, s2, s_sqrt_t, disc_d, disc_r
    real scalar alpha_q, nu_q, theta_q, lam, h1, h2, h3, h4, k1, k3
    real scalar phi_h1, phi_h2, refl_h3, refl_h4, phi_k1, refl_k3
    real scalar rho, kappa, z_m, z_p, cs_exp, tm, tp, alpha_p

    h0 = k * exp(-gamma * t)
    bc.initial_barrier = h0
    if (v0 <= h0) {
        rec = (1.0 - alpha) * v0
        y_bc = (rec > 0.0 ? -ln(rec / f) / t : .)
        bc.barrier_breached = 1
        bc.equity_value = 0.0
        bc.debt_value = rec
        bc.debt_survival_pv = 0.0
        bc.debt_maturity_recovery_pv = 0.0
        bc.debt_early_rebate_pv = rec
        bc.credit_spread = y_bc - r
        bc.pd_hit_q = 1.0
        bc.pd_total_q = 1.0
        bc.pd_hit_p = 1.0
        bc.pd_total_p = 1.0
        bc.equity_delta = 0.0
        return(bc)
    }

    bc.barrier_breached = 0
    b = ln(v0 / h0)
    y = max((ln(f / k), 0.0))
    s2 = sigma * sigma
    s_sqrt_t = sigma * sqrt(t)
    disc_d = exp(-delta * t)
    disc_r = exp(-r * t)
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

    phi_h1 = normal(h1)
    phi_h2 = normal(h2)
    cs_exp = 2.0 * b * y / (s2 * t)
    if (h3 < 0.0) {
        tm = -0.5 * h1 * h1 - cs_exp
        refl_h3 = (tm < -745.0 ? 0.0 : 0.5 * exp(tm) * erfcx_s(-h3 * inv_sqrt_2()))
    }
    else {
        refl_h3 = exp_times_norm_cdf_s(-2.0 * lam * b, h3)
    }
    if (h4 < 0.0) {
        tm = -0.5 * h2 * h2 - cs_exp
        refl_h4 = (tm < -745.0 ? 0.0 : 0.5 * exp(tm) * erfcx_s(-h4 * inv_sqrt_2()))
    }
    else {
        refl_h4 = exp_times_norm_cdf_s(-2.0 * theta_q * b, h4)
    }

    bc.equity_value = max((0.0, v0 * disc_d * (phi_h1 - refl_h3) - f * disc_r * (phi_h2 - refl_h4)))
    bc.debt_survival_pv = max((0.0, f * disc_r * (phi_h2 - refl_h4)))

    if (k < f) {
        phi_k1 = normal(k1)
        if (k3 < 0.0) {
            tm = -0.5 * k1 * k1
            refl_k3 = (tm < -745.0 ? 0.0 : 0.5 * exp(tm) * erfcx_s(-k3 * inv_sqrt_2()))
        }
        else {
            refl_k3 = exp_times_norm_cdf_s(-2.0 * lam * b, k3)
        }
        bc.debt_maturity_recovery_pv = (1.0 - alpha) * v0 * disc_d * max((0.0, phi_k1 - refl_k3 - phi_h1 + refl_h3))
    }
    else {
        bc.debt_maturity_recovery_pv = 0.0
    }

    rho = r - gamma
    kappa = sqrt(max((0.0, nu_q * nu_q + 2.0 * rho * s2)))
    z_m = (-b - kappa * t) / s_sqrt_t
    z_p = (-b + kappa * t) / s_sqrt_t
    cs_exp = -((b + nu_q * t)^2) / (2.0 * s2 * t) - rho * t
    if (z_m < 0.0) {
        tm = (cs_exp < -745.0 ? 0.0 : 0.5 * exp(cs_exp) * erfcx_s(-z_m * inv_sqrt_2()))
    }
    else {
        tm = exp_times_norm_cdf_s(-((nu_q - kappa) / s2) * b, z_m)
    }
    if (z_p < 0.0) {
        tp = (cs_exp < -745.0 ? 0.0 : 0.5 * exp(cs_exp) * erfcx_s(-z_p * inv_sqrt_2()))
    }
    else {
        tp = exp_times_norm_cdf_s(-((nu_q + kappa) / s2) * b, z_p)
    }
    bc.debt_early_rebate_pv = max((0.0, (1.0 - alpha) * h0 * (tm + tp)))
    bc.debt_value = bc.debt_survival_pv + bc.debt_maturity_recovery_pv + bc.debt_early_rebate_pv
    y_bc = (bc.debt_value > 0.0 ? -ln(bc.debt_value / f) / t : .)
    bc.credit_spread = y_bc - r

    bc.pd_hit_q = first_passage_prob_s(v0, h0, sigma, t, alpha_q, gamma)
    bc.pd_total_q = combined_default_prob_s(v0, f, k, gamma, sigma, t, alpha_q)
    if (!missing(drift)) {
        alpha_p = drift - delta
        bc.pd_hit_p = first_passage_prob_s(v0, h0, sigma, t, alpha_p, gamma)
        bc.pd_total_p = combined_default_prob_s(v0, f, k, gamma, sigma, t, alpha_p)
    }
    else {
        bc.pd_hit_p = bc.pd_hit_q
        bc.pd_total_p = bc.pd_total_q
    }

    bc.equity_delta = disc_d * (phi_h1 + (2.0 * lam - 1.0) * refl_h3) - 2.0 * theta_q * (f * disc_r / v0) * refl_h4
    if (k > f) {
        bc.equity_delta = bc.equity_delta + 2.0 * (k - f) * disc_r * normalden(h2) / (v0 * s_sqrt_t)
    }
    return(bc)
}

/* ---------------------------------------------------------------------------
 * 5. Leland (1994) Perpetual & Leland-Toft (1996) Rollover Debt
 * --------------------------------------------------------------------------- */

real rowvector char_exponents_s(real scalar r, real scalar delta, real scalar sigma)
{
    real scalar s2, a, two_r_s2, z, x
    s2 = sigma * sigma
    a = (r - delta - 0.5 * s2) / s2
    two_r_s2 = 2.0 * r / s2
    z = sqrt(a * a + two_r_s2)
    x = (a >= 0.0 ? a + z : two_r_s2 / (z - a))
    return((a, z, x))
}

struct LelandVal {
    real scalar exponent_x
    real scalar default_boundary
    real scalar debt_value
    real scalar equity_value
    real scalar tax_benefit
    real scalar bankruptcy_cost_pv
    real scalar firm_value
    real scalar leverage
    real scalar credit_spread
    real scalar opt_coupon
    real scalar opt_leverage
    real scalar opt_boundary
}

struct LelandVal scalar price_and_opt_leland_s(
    real scalar v,
    real scalar sigma,
    real scalar r,
    real scalar delta,
    real scalar coupon,
    real scalar tau,
    real scalar alpha
)
{
    real rowvector azx
    real scalar x, vb, p_b, h, c_star, vb_opt, pb_opt, d_opt, tb_opt, bc_opt, v_opt
    struct LelandVal scalar lv

    azx = char_exponents_s(r, delta, sigma)
    x = azx[3]
    vb = (x / (1.0 + x)) * ((1.0 - tau) * coupon / r)
    p_b = exp(-x * ln(v / vb))

    lv.exponent_x = x
    lv.default_boundary = vb
    lv.debt_value = (coupon / r) * (1.0 - p_b) + (1.0 - alpha) * vb * p_b
    lv.tax_benefit = (tau * coupon / r) * (1.0 - p_b)
    lv.bankruptcy_cost_pv = alpha * vb * p_b
    lv.firm_value = v + lv.tax_benefit - lv.bankruptcy_cost_pv
    lv.equity_value = lv.firm_value - lv.debt_value
    lv.leverage = lv.debt_value / lv.firm_value
    lv.credit_spread = coupon / lv.debt_value - r

    if (tau == 0.0) {
        lv.opt_coupon = 0.0
        lv.opt_leverage = 0.0
        lv.opt_boundary = 0.0
    }
    else {
        h = (1.0 + x + alpha * x * (1.0 - tau) / tau)^(-1.0 / x)
        c_star = v * (r * (1.0 + x) / (x * (1.0 - tau))) * h
        vb_opt = (x / (1.0 + x)) * ((1.0 - tau) * c_star / r)
        pb_opt = exp(-x * ln(v / vb_opt))
        d_opt = (c_star / r) * (1.0 - pb_opt) + (1.0 - alpha) * vb_opt * pb_opt
        tb_opt = (tau * c_star / r) * (1.0 - pb_opt)
        bc_opt = alpha * vb_opt * pb_opt
        v_opt = v + tb_opt - bc_opt
        lv.opt_coupon = c_star
        lv.opt_boundary = vb_opt
        lv.opt_leverage = d_opt / v_opt
    }
    return(lv)
}

real rowvector lt_bond_pv_deriv_s(real scalar y, real scalar c, real scalar p, real scalar t)
{
    real scalar yt, e, phi, dphi, one_minus_e
    yt = y * t
    e = exp(-yt)
    if (abs(yt) < 1e-6) {
        phi = t * (1.0 - 0.5 * yt + yt * yt / 6.0 - (yt^3) / 24.0 + (yt^4) / 120.0)
        dphi = -t * t * (0.5 - yt / 3.0 + yt * yt / 8.0 - (yt^3) / 30.0)
        return((c * phi + p * e, c * dphi - p * t * e))
    }
    one_minus_e = -expm1(-yt)
    phi = one_minus_e / y
    dphi = (yt * e - one_minus_e) / (y * y)
    return((c * phi + p * e, c * dphi - p * t * e))
}

real scalar solve_continuous_bond_yield_s(real scalar c, real scalar p, real scalar t, real scalar price, real scalar r_hint)
{
    real scalar y, scale, step, k, lo, hi, a, b, cc, fa, fb, fc, d, e, xm, pp, q, r1, s, tol1
    real scalar lo_floor, lo_step
    real rowvector pv_dpv

    y = max((c / price, r_hint, -0.5 / t))
    scale = max((price, 1.0))
    for (k = 1; k <= 64; k++) {
        pv_dpv = lt_bond_pv_deriv_s(y, c, p, t)
        if (abs(pv_dpv[1] - price) <= 1e-13 * scale) return(y)
        if (abs(pv_dpv[2]) < 1e-30) break
        step = clamp_s((pv_dpv[1] - price) / pv_dpv[2], -5.0, 5.0)
        y = y - step
        if (abs(step) <= 1e-14 * (1.0 + abs(y))) return(y)
    }

    lo_floor = -650.0 / t
    lo_step = min((0.5 / t, 1.0))
    lo = max((r_hint - lo_step, lo_floor))
    hi = max((c / price + 1.0, r_hint + 1.0))
    for (k = 1; k <= 40; k++) {
        pv_dpv = lt_bond_pv_deriv_s(lo, c, p, t)
        if (pv_dpv[1] - price >= 0.0 || lo <= lo_floor) break
        lo = max((lo - max((lo_step, 0.5 * abs(lo))), lo_floor))
    }
    for (k = 1; k <= 40; k++) {
        pv_dpv = lt_bond_pv_deriv_s(hi, c, p, t)
        if (pv_dpv[1] - price <= 0.0) break
        hi = hi * 2.0
    }
    a = lo; b = hi
    pv_dpv = lt_bond_pv_deriv_s(a, c, p, t)
    fa = pv_dpv[1] - price
    pv_dpv = lt_bond_pv_deriv_s(b, c, p, t)
    fb = pv_dpv[1] - price
    cc = b; fc = fb; d = b - a; e = d
    for (k = 1; k <= 200; k++) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            cc = a; fc = fa; d = b - a; e = d
        }
        if (abs(fc) < abs(fb)) {
            a = b; b = cc; cc = a
            fa = fb; fb = fc; fc = fa
        }
        tol1 = 2.0 * 2.2204460492503131e-16 * abs(b) + 0.5 * 1e-14
        xm = 0.5 * (cc - b)
        if (abs(xm) <= tol1 || fb == 0.0) break
        if (abs(e) >= tol1 && abs(fa) > abs(fb)) {
            s = fb / fa
            if (a == cc) {
                pp = 2.0 * xm * s; q = 1.0 - s
            }
            else {
                q = fa / fc; r1 = fb / fc
                pp = s * (2.0 * xm * q * (q - r1) - (b - a) * (r1 - 1.0))
                q = (q - 1.0) * (r1 - 1.0) * (s - 1.0)
            }
            if (pp > 0.0) q = -q
            pp = abs(pp)
            if (2.0 * pp < min((3.0 * xm * q - abs(tol1 * q), abs(e * q)))) {
                e = d; d = pp / q
            }
            else {
                d = xm; e = d
            }
        }
        else {
            d = xm; e = d
        }
        a = b; fa = fb
        b = b + (abs(d) > tol1 ? d : (xm >= 0.0 ? tol1 : -tol1))
        pv_dpv = lt_bond_pv_deriv_s(b, c, p, t)
        fb = pv_dpv[1] - price
    }
    return(b)
}

struct LelandToftVal {
    real scalar default_boundary
    real scalar first_passage_q
    real scalar discounted_hitting_q
    real scalar debt_value
    real scalar equity_value
    real scalar firm_value
    real scalar leverage
    real scalar debt_yield
    real scalar credit_spread
}

struct LelandToftVal scalar price_leland_toft_s(
    real scalar v,
    real scalar sigma,
    real scalar r,
    real scalar delta,
    real scalar coupon,
    real scalar principal,
    real scalar t,
    real scalar tau,
    real scalar alpha
)
{
    real rowvector azx
    real scalar a, z, x, s2, s_sqrt_t, rt, exp_neg_rt, zs, a_s, erf_zs, erf_as, a0, b0
    real scalar num, den, vb, b, h1, h2, q1, q2, f_t1, cs_base, f_t2, f_t
    real scalar g_cs, g1, g2, g_t, i_t, j_t, new_issue, disc_avg, p_b, tb, bc
    struct LelandToftVal scalar lt

    azx = char_exponents_s(r, delta, sigma)
    a = azx[1]; z = azx[2]; x = azx[3]
    s2 = sigma * sigma
    s_sqrt_t = sigma * sqrt(t)
    rt = r * t
    exp_neg_rt = exp(-rt)
    zs = z * s_sqrt_t
    a_s = a * s_sqrt_t
    erf_zs = erf_s(zs * inv_sqrt_2())
    erf_as = erf_s(a_s * inv_sqrt_2())

    a0 = (-a * expm1(-rt) + z * erf_zs - a * exp_neg_rt * erf_as) / rt
    b0 = a + (z + 1.0 / (z * s2 * t)) * erf_zs + 2.0 * normalden(zs) / s_sqrt_t

    num = (coupon / r) * (b0 - a0 - x * tau) + principal * a0
    den = 1.0 + x * alpha + (1.0 - alpha) * b0
    vb = num / den

    b = ln(v / vb)
    h1 = (-b - a * s2 * t) / s_sqrt_t
    h2 = (-b + a * s2 * t) / s_sqrt_t
    q1 = (-b - z * s2 * t) / s_sqrt_t
    q2 = (-b + z * s2 * t) / s_sqrt_t

    f_t1 = normal(h1)
    cs_base = -((b + a * s2 * t)^2) / (2.0 * s2 * t)
    if (h2 < 0.0) {
        f_t2 = (cs_base < -745.0 ? 0.0 : 0.5 * exp(cs_base) * erfcx_s(-h2 * inv_sqrt_2()))
    }
    else {
        f_t2 = exp_times_norm_cdf_s(-2.0 * a * b, h2)
    }
    f_t = clamp_s(f_t1 + f_t2, 0.0, 1.0)

    g_cs = cs_base - rt
    if (q1 < 0.0) {
        g1 = (g_cs < -745.0 ? 0.0 : 0.5 * exp(g_cs) * erfcx_s(-q1 * inv_sqrt_2()))
    }
    else {
        g1 = exp_times_norm_cdf_s((-a + z) * b, q1)
    }
    if (q2 < 0.0) {
        g2 = (g_cs < -745.0 ? 0.0 : 0.5 * exp(g_cs) * erfcx_s(-q2 * inv_sqrt_2()))
    }
    else {
        g2 = exp_times_norm_cdf_s((-a - z) * b, q2)
    }
    g_t = clamp_s(g1 + g2, 0.0, 1.0)

    i_t = max((0.0, (g_t - exp_neg_rt * f_t) / rt))
    j_t = clamp_s((-g1 * q1 + g2 * q2) / (z * s_sqrt_t), 0.0, 1.0)

    new_issue = (coupon / r) + exp_neg_rt * (principal - coupon / r) * (1.0 - f_t) + ((1.0 - alpha) * vb - coupon / r) * g_t
    disc_avg = -expm1(-rt) / rt
    lt.debt_value = (coupon / r) + (principal - coupon / r) * (disc_avg - i_t) + ((1.0 - alpha) * vb - coupon / r) * j_t

    p_b = exp(-x * b)
    tb = (tau * coupon / r) * (1.0 - p_b)
    bc = alpha * vb * p_b
    lt.firm_value = v + tb - bc
    lt.equity_value = lt.firm_value - lt.debt_value
    lt.leverage = lt.debt_value / lt.firm_value
    lt.default_boundary = vb
    lt.first_passage_q = f_t
    lt.discounted_hitting_q = g_t
    lt.debt_yield = solve_continuous_bond_yield_s(coupon, principal, t, new_issue, r)
    lt.credit_spread = lt.debt_yield - r
    return(lt)
}

/* ---------------------------------------------------------------------------
 * 6. Parity, Scale, and EDGAR Orchestrators
 * --------------------------------------------------------------------------- */

struct ParitySummary {
    real scalar n_rows
    real scalar n_kmv_rows
    real scalar max_residual
    real scalar mean_asset_value
    real scalar mean_asset_vol
    real scalar mean_dd_q
    real scalar mean_dd_p
    real scalar mean_edf_p
    real scalar mean_credit_spread
    real scalar mean_black_cox_pd_hit_q
    real scalar mean_black_cox_pd_total_q
    real scalar mean_leland_vb_opt
    real scalar mean_leland_optimal_leverage
    real scalar mean_naive_dd
    real scalar mean_bc_credit_spread
    real scalar mean_leland_default_boundary
    real scalar mean_leland_leverage
    real scalar mean_lt_default_boundary
    real scalar mean_leland_toft_credit_spread
    real scalar mean_leland_toft_leverage
    real scalar kmv_mean_asset_value
    real scalar kmv_mean_asset_vol
    real scalar kmv_mean_dd_p
    real scalar kmv_mean_edf_p
    real scalar kmv_mean_naive_dd
}

struct ParitySummary scalar run_parity_loaded(real scalar kmv_window)
{
    real matrix D
    string colvector fids
    real scalar n, i, max_res, eff_win, f_start, f_end, n_obs, w_end, w_start, n_kmv
    real colvector v_arr, sa_arr, ddq_arr, ddp_arr, edfp_arr, sp_arr, nv_dd_arr
    real colvector bc_hit_arr, bc_tot_arr, bc_sp_arr
    real colvector lel_vb_opt_arr, lel_lev_opt_arr, lel_vb_arr, lel_lev_arr
    real colvector lt_vb_arr, lt_sp_arr, lt_lev_arr
    real colvector kmv_v, kmv_sa, kmv_ddp, kmv_edfp, kmv_nvdd
    real rowvector inv_sol
    struct MertonVal scalar mv
    struct NaiveOut scalar nv
    struct BlackCoxVal scalar bc
    struct LelandVal scalar lv
    struct LelandToftVal scalar lt
    struct KmvOut scalar ko
    struct ParitySummary scalar ps
    real scalar n_lel, k_cap

    /* Columns:
       1 equity, 2 equity_vol, 3 debt_face, 4 risk_free_rate, 5 payout_yield,
       6 maturity, 7 asset_drift, 8 barrier, 9 barrier_growth,
       10 coupon, 11 principal, 12 tax_rate, 13 bankruptcy_cost, 14 trailing_equity_return */
    D = st_data(., ("equity", "equity_vol", "debt_face", "risk_free_rate", "payout_yield", "maturity", "asset_drift", "barrier", "barrier_growth", "coupon", "principal", "tax_rate", "bankruptcy_cost", "trailing_equity_return"))
    fids = st_sdata(., "firm_id")
    n = rows(D)

    v_arr = J(n, 1, 0.0); sa_arr = J(n, 1, 0.0)
    ddq_arr = J(n, 1, 0.0); ddp_arr = J(n, 1, 0.0)
    edfp_arr = J(n, 1, 0.0); sp_arr = J(n, 1, 0.0)
    nv_dd_arr = J(n, 1, 0.0)
    bc_hit_arr = J(n, 1, 0.0); bc_tot_arr = J(n, 1, 0.0); bc_sp_arr = J(n, 1, 0.0)
    lel_vb_opt_arr = J(n, 1, 0.0); lel_lev_opt_arr = J(n, 1, 0.0)
    lel_vb_arr = J(n, 1, 0.0); lel_lev_arr = J(n, 1, 0.0)
    lt_vb_arr = J(n, 1, 0.0); lt_sp_arr = J(n, 1, 0.0); lt_lev_arr = J(n, 1, 0.0)

    max_res = 0.0
    n_lel = 0
    for (i = 1; i <= n; i++) {
        inv_sol = solve_merton_2x2_s(D[i,1], D[i,2], D[i,3], D[i,6], D[i,4], D[i,5], 1e-13, 64)
        if (inv_sol[3] > max_res) max_res = inv_sol[3]
        mv = price_merton_s(inv_sol[1], inv_sol[2], D[i,3], D[i,6], D[i,4], D[i,5], D[i,7])
        nv = compute_naive_dd_s(D[i,1], D[i,2], D[i,3], D[i,14], D[i,6])
        bc = price_black_cox_s(inv_sol[1], inv_sol[2], D[i,3], D[i,8], D[i,9], D[i,6], D[i,4], D[i,5], D[i,13], D[i,7])

        v_arr[i] = mv.asset_value
        sa_arr[i] = mv.asset_vol
        ddq_arr[i] = mv.dd_q
        ddp_arr[i] = mv.dd_p
        edfp_arr[i] = mv.edf_p
        sp_arr[i] = mv.credit_spread
        nv_dd_arr[i] = nv.naive_dd
        bc_hit_arr[i] = bc.pd_hit_q
        bc_tot_arr[i] = bc.pd_total_q
        bc_sp_arr[i] = bc.credit_spread

        if (D[i,4] > 0.0) {
            n_lel++
            lv = price_and_opt_leland_s(inv_sol[1], inv_sol[2], D[i,4], D[i,5], D[i,10], D[i,12], D[i,13])
            lt = price_leland_toft_s(inv_sol[1], inv_sol[2], D[i,4], D[i,5], D[i,10], D[i,11], D[i,6], D[i,12], D[i,13])
            lel_vb_opt_arr[n_lel] = lv.opt_boundary
            lel_lev_opt_arr[n_lel] = lv.opt_leverage
            lel_vb_arr[n_lel] = lv.default_boundary
            lel_lev_arr[n_lel] = lv.leverage
            lt_vb_arr[n_lel] = lt.default_boundary
            lt_sp_arr[n_lel] = lt.credit_spread
            lt_lev_arr[n_lel] = lt.leverage
        }
    }

    /* KMV rolling-window oracle across contiguous firm blocks */
    k_cap = n
    kmv_v = J(k_cap, 1, 0.0)
    kmv_sa = J(k_cap, 1, 0.0)
    kmv_ddp = J(k_cap, 1, 0.0)
    kmv_edfp = J(k_cap, 1, 0.0)
    kmv_nvdd = J(k_cap, 1, 0.0)
    n_kmv = 0
    eff_win = kmv_window

    f_start = 1
    while (f_start <= n) {
        f_end = f_start
        while (f_end < n) {
            if (fids[f_end + 1] != fids[f_start]) break
            f_end++
        }
        n_obs = f_end - f_start + 1
        if (n_obs >= eff_win) {
            for (w_end = f_start + eff_win - 1; w_end <= f_end; w_end++) {
                w_start = w_end - eff_win + 1
                ko = solve_kmv_window_s(D[w_start::w_end, 1], D[w_start::w_end, 3], D[w_start::w_end, 4], D[w_start::w_end, 5], 12.0, 1.0, 1e-12, 1e-13, 200)
                n_kmv++
                kmv_v[n_kmv] = ko.asset_value
                kmv_sa[n_kmv] = ko.asset_vol
                kmv_ddp[n_kmv] = ko.dd_p
                kmv_edfp[n_kmv] = ko.edf_p
                kmv_nvdd[n_kmv] = ko.naive_dd
            }
        }
        f_start = f_end + 1
    }

    ps.n_rows = n
    ps.n_kmv_rows = n_kmv
    ps.max_residual = max_res
    ps.mean_asset_value = mean(v_arr)
    ps.mean_asset_vol = mean(sa_arr)
    ps.mean_dd_q = mean(ddq_arr)
    ps.mean_dd_p = mean(ddp_arr)
    ps.mean_edf_p = mean(edfp_arr)
    ps.mean_credit_spread = mean(sp_arr)
    ps.mean_black_cox_pd_hit_q = mean(bc_hit_arr)
    ps.mean_black_cox_pd_total_q = mean(bc_tot_arr)
    ps.mean_leland_vb_opt = (n_lel > 0 ? mean(lel_vb_opt_arr[1::n_lel]) : 0.0)
    ps.mean_leland_optimal_leverage = (n_lel > 0 ? mean(lel_lev_opt_arr[1::n_lel]) : 0.0)
    ps.mean_naive_dd = mean(nv_dd_arr)
    ps.mean_bc_credit_spread = mean(bc_sp_arr)
    ps.mean_leland_default_boundary = (n_lel > 0 ? mean(lel_vb_arr[1::n_lel]) : 0.0)
    ps.mean_leland_leverage = (n_lel > 0 ? mean(lel_lev_arr[1::n_lel]) : 0.0)
    ps.mean_lt_default_boundary = (n_lel > 0 ? mean(lt_vb_arr[1::n_lel]) : 0.0)
    ps.mean_leland_toft_credit_spread = (n_lel > 0 ? mean(lt_sp_arr[1::n_lel]) : 0.0)
    ps.mean_leland_toft_leverage = (n_lel > 0 ? mean(lt_lev_arr[1::n_lel]) : 0.0)
    ps.kmv_mean_asset_value = (n_kmv > 0 ? mean(kmv_v[1::n_kmv]) : 0.0)
    ps.kmv_mean_asset_vol = (n_kmv > 0 ? mean(kmv_sa[1::n_kmv]) : 0.0)
    ps.kmv_mean_dd_p = (n_kmv > 0 ? mean(kmv_ddp[1::n_kmv]) : 0.0)
    ps.kmv_mean_edf_p = (n_kmv > 0 ? mean(kmv_edfp[1::n_kmv]) : 0.0)
    ps.kmv_mean_naive_dd = (n_kmv > 0 ? mean(kmv_nvdd[1::n_kmv]) : 0.0)
    return(ps)
}

struct EdgarCohort {
    real scalar fiscal_year
    real scalar eligible_filers
    real scalar covered_filers
    real scalar median_interest_coverage
    real scalar share_below_1_pct
    real scalar implied_dd_p
    real scalar implied_edf_p
    real scalar merton_spread_bps
    real scalar black_cox_pd_hit_q
    real scalar leland_optimal_leverage
    real scalar leland_default_boundary
}

struct EdgarOut {
    real scalar n_rows
    real scalar mean_implied_dd_p
    real scalar mean_implied_edf_p
    real scalar mean_merton_spread_bps
    real scalar mean_leland_vb
    real scalar mean_leland_optimal_leverage
    struct EdgarCohort colvector cohorts
}

struct EdgarOut scalar run_edgar_loaded()
{
    real matrix D
    real scalar n, i, f, r, sigma, v_rep
    struct MertonVal scalar m
    struct BlackCoxVal scalar bc
    struct LelandVal scalar lv
    struct EdgarOut scalar eo
    real colvector dd_v, edf_v, sp_v, vb_v, lev_v

    D = st_data(., ("fiscal_year", "eligible_filers", "covered_filers", "median_interest_coverage", "share_below_1_pct"))
    n = rows(D)
    eo.n_rows = n
    eo.cohorts = EdgarCohort(n, 1)
    dd_v = J(n, 1, 0.0); edf_v = J(n, 1, 0.0); sp_v = J(n, 1, 0.0); vb_v = J(n, 1, 0.0); lev_v = J(n, 1, 0.0)

    for (i = 1; i <= n; i++) {
        f = 100.0
        r = 0.04
        sigma = clamp_s(0.20 + 0.004 * D[i, 5], 0.18, 0.55)
        v_rep = f * (1.05 + 0.25 * max((D[i, 4], 0.5)))

        m = price_merton_s(v_rep, sigma, f, 1.0, r, 0.01, r + 0.04)
        bc = price_black_cox_s(v_rep, sigma, f, 0.75 * f, 0.0, 5.0, r, 0.01, 0.35, r + 0.04)
        lv = price_and_opt_leland_s(v_rep, sigma, r, 0.01, f * (r + 0.015), 0.21, 0.35)

        eo.cohorts[i].fiscal_year = D[i, 1]
        eo.cohorts[i].eligible_filers = D[i, 2]
        eo.cohorts[i].covered_filers = D[i, 3]
        eo.cohorts[i].median_interest_coverage = D[i, 4]
        eo.cohorts[i].share_below_1_pct = D[i, 5]
        eo.cohorts[i].implied_dd_p = m.dd_p
        eo.cohorts[i].implied_edf_p = m.edf_p
        eo.cohorts[i].merton_spread_bps = m.credit_spread * 10000.0
        eo.cohorts[i].black_cox_pd_hit_q = bc.pd_hit_q
        eo.cohorts[i].leland_optimal_leverage = lv.opt_leverage
        eo.cohorts[i].leland_default_boundary = lv.opt_boundary

        dd_v[i] = m.dd_p
        edf_v[i] = m.edf_p
        sp_v[i] = m.credit_spread * 10000.0
        vb_v[i] = lv.opt_boundary
        lev_v[i] = lv.opt_leverage
    }

    eo.mean_implied_dd_p = mean(dd_v)
    eo.mean_implied_edf_p = mean(edf_v)
    eo.mean_merton_spread_bps = mean(sp_v)
    eo.mean_leland_vb = mean(vb_v)
    eo.mean_leland_optimal_leverage = mean(lev_v)
    return(eo)
}

end

* ---------------------------------------------------------------------------
* Resolve Paths (works from repo root or from benchmarks/ directory)
* ---------------------------------------------------------------------------
local bench_prefix "benchmarks"
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local bench_prefix "."
    }
}
local parity_csv "`bench_prefix'/data/parity.csv"
local scale_csv "`bench_prefix'/data/scale.csv"
local out_json "`bench_prefix'/stata_results.json"

* ---------------------------------------------------------------------------
* Stage 1: Parity Suite on benchmarks/data/parity.csv
* ---------------------------------------------------------------------------
timer on 1
import delimited using `"`parity_csv'"', clear
timer on 3
mata:
_PAR = run_parity_loaded(12)
end
timer off 3
timer off 1

quietly timer list 1
local parity_ms = r(t1) * 1000.0
quietly timer list 3
local parity_compute_ms = r(t3) * 1000.0
local parity_io_ms = `parity_ms' - `parity_compute_ms'

* ---------------------------------------------------------------------------
* Stage 2: Scale Benchmark on benchmarks/data/scale.csv (3 warm + 1 e2e check)
* ---------------------------------------------------------------------------
* First measure 1 end-to-end (import + compute) via timer 2 to check budget (<60s).
timer on 2
import delimited using `"`scale_csv'"', clear
timer on 4
mata:
_S_EQ  = st_data(., "equity")
_S_EV  = st_data(., "equity_vol")
_S_STD = st_data(., "short_term_debt")
_S_LTD = st_data(., "long_term_debt")
_S_F   = _S_STD :+ 0.5 :* _S_LTD
_S_R   = st_data(., "risk_free_rate")
_S_DLT = st_data(., "payout_yield")
_S_T   = st_data(., "maturity")
_S_DR  = st_data(., "asset_drift")
_S_ST  = solve_merton_scale_vec(_S_EQ, _S_EV, _S_F, _S_T, _S_R, _S_DLT, _S_DR, 1e-13, 64)
end
timer off 4
timer off 2

quietly timer list 2
local scale_cold_e2e_ms = r(t2) * 1000.0
quietly timer list 4
local scale_w1_ms = r(t4) * 1000.0
local scale_io_ms = `scale_cold_e2e_ms' - `scale_w1_ms'

* Run 2 additional warm compute passes (plus additional e2e passes if fast)
local scale_runs = 3
local scale_note "Uncapped: full 600,000 rows in scale.csv (1 cold e2e + 3 warm compute runs)"
local scale_e2e_runs_str "`scale_cold_e2e_ms'"

if `scale_w1_ms' < 15000.0 {
    timer clear 5
    timer on 5
    mata: _S_ST = solve_merton_scale_vec(_S_EQ, _S_EV, _S_F, _S_T, _S_R, _S_DLT, _S_DR, 1e-13, 64)
    timer off 5
    quietly timer list 5
    local scale_w2_ms = r(t5) * 1000.0

    timer clear 6
    timer on 6
    mata: _S_ST = solve_merton_scale_vec(_S_EQ, _S_EV, _S_F, _S_T, _S_R, _S_DLT, _S_DR, 1e-13, 64)
    timer off 6
    quietly timer list 6
    local scale_w3_ms = r(t6) * 1000.0
}
else {
    local scale_runs = 1
    local scale_w2_ms = `scale_w1_ms'
    local scale_w3_ms = `scale_w1_ms'
    local scale_note "Capped to 1 run on full 600,000 scale.csv rows to stay within 60s Stata SE budget"
}

* If total e2e time allows 2 more full disk imports under 45s total, run them for fair median_e2e_ms
if `scale_cold_e2e_ms' < 12000.0 {
    timer clear 7
    timer on 7
    import delimited using `"`scale_csv'"', clear
    mata:
    _S_EQ  = st_data(., "equity")
    _S_EV  = st_data(., "equity_vol")
    _S_STD = st_data(., "short_term_debt")
    _S_LTD = st_data(., "long_term_debt")
    _S_F   = _S_STD :+ 0.5 :* _S_LTD
    _S_R   = st_data(., "risk_free_rate")
    _S_DLT = st_data(., "payout_yield")
    _S_T   = st_data(., "maturity")
    _S_DR  = st_data(., "asset_drift")
    _S_ST  = solve_merton_scale_vec(_S_EQ, _S_EV, _S_F, _S_T, _S_R, _S_DLT, _S_DR, 1e-13, 64)
    end
    timer off 7
    quietly timer list 7
    local scale_e2e2_ms = r(t7) * 1000.0

    timer clear 8
    timer on 8
    import delimited using `"`scale_csv'"', clear
    mata:
    _S_EQ  = st_data(., "equity")
    _S_EV  = st_data(., "equity_vol")
    _S_STD = st_data(., "short_term_debt")
    _S_LTD = st_data(., "long_term_debt")
    _S_F   = _S_STD :+ 0.5 :* _S_LTD
    _S_R   = st_data(., "risk_free_rate")
    _S_DLT = st_data(., "payout_yield")
    _S_T   = st_data(., "maturity")
    _S_DR  = st_data(., "asset_drift")
    _S_ST  = solve_merton_scale_vec(_S_EQ, _S_EV, _S_F, _S_T, _S_R, _S_DLT, _S_DR, 1e-13, 64)
    end
    timer off 8
    quietly timer list 8
    local scale_e2e3_ms = r(t8) * 1000.0
    local scale_note "Uncapped: full 600,000 rows in scale.csv (3 cold/warm e2e + 3 warm compute runs)"
}
else {
    local scale_e2e2_ms = `scale_cold_e2e_ms'
    local scale_e2e3_ms = `scale_cold_e2e_ms'
}

* ---------------------------------------------------------------------------
* Stage 3: Optional Real SEC EDGAR Cohort Calibration
* ---------------------------------------------------------------------------
local has_edgar = 0
local edgar_path ""
local edgar_ms = 0.0
local real_dir : environment REAL_DATA_DIR
if `"`real_dir'"' != "" {
    capture confirm file `"`real_dir'/corporate_debt_at_risk_real.csv"'
    if _rc == 0 {
        local has_edgar = 1
        local edgar_path `"`real_dir'/corporate_debt_at_risk_real.csv"'
    }
}
if `has_edgar' == 0 {
    capture confirm file "real_data/corporate_debt_at_risk_real.csv"
    if _rc == 0 {
        local has_edgar = 1
        local edgar_path "real_data/corporate_debt_at_risk_real.csv"
    }
}
if `has_edgar' == 0 {
    capture confirm file "../real_data/corporate_debt_at_risk_real.csv"
    if _rc == 0 {
        local has_edgar = 1
        local edgar_path "../real_data/corporate_debt_at_risk_real.csv"
    }
}
if `has_edgar' == 0 {
    capture confirm file "../../real_data/corporate_debt_at_risk_real.csv"
    if _rc == 0 {
        local has_edgar = 1
        local edgar_path "../../real_data/corporate_debt_at_risk_real.csv"
    }
}
if `has_edgar' == 0 {
    capture confirm file "../../../real_data/corporate_debt_at_risk_real.csv"
    if _rc == 0 {
        local has_edgar = 1
        local edgar_path "../../../real_data/corporate_debt_at_risk_real.csv"
    }
}

mata:
_EDGAR = EdgarOut()
_EDGAR.n_rows = 0
end

if `has_edgar' == 1 {
    timer clear 9
    timer on 9
    import delimited using `"`edgar_path'"', clear
    mata: _EDGAR = run_edgar_loaded()
    timer off 9
    quietly timer list 9
    local edgar_ms = r(t9) * 1000.0
}

* ---------------------------------------------------------------------------
* Stage 4: Build & Emit Clean JSON to benchmarks/stata_results.json
* ---------------------------------------------------------------------------
mata:
string colvector build_stata_json(struct ParitySummary scalar par, struct MertonScaleStats scalar sc, struct EdgarOut scalar ed, real scalar has_edgar, string scalar edgar_path, real scalar edgar_ms, real scalar par_ms, real scalar par_io_ms, real scalar par_comp_ms, real scalar sc_cold_e2e, real scalar sc_e2e_med, real scalar sc_io_ms, real scalar sc_warm_med, real colvector sc_e2e_runs, real colvector sc_warm_runs, real scalar sc_runs, string scalar sc_note, real scalar rps_warm, real scalar rps_e2e)
{
    string colvector L
    real scalar i
    string scalar sep

    L = ("{")
    L = L \ ("  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
    L = L \ ("  " + jquote("stata_version") + ": " + jquote(strtrim(strofreal(c("stata_version"))) + " " + c("edition_real")) + ",")
    L = L \ ("  " + jquote("parity_ms") + ": " + jnum(par_ms) + ",")
    L = L \ ("  " + jquote("scale_ms_median") + ": " + jnum(sc_e2e_med) + ",")
    L = L \ ("  " + jquote("scale_warm_ms_median") + ": " + jnum(sc_warm_med) + ",")
    L = L \ ("  " + jquote("scale_note") + ": " + jquote(sc_note) + ",")

    /* parity_metrics: exact same metric keys as python_results.json["parity"]["summary"] + extended structural fields */
    L = L \ ("  " + jquote("parity_metrics") + ": {")
    L = L \ ("    " + jquote("mean_asset_value") + ": " + jnum(par.mean_asset_value) + ",")
    L = L \ ("    " + jquote("mean_asset_vol") + ": " + jnum(par.mean_asset_vol) + ",")
    L = L \ ("    " + jquote("mean_dd_q") + ": " + jnum(par.mean_dd_q) + ",")
    L = L \ ("    " + jquote("mean_dd_p") + ": " + jnum(par.mean_dd_p) + ",")
    L = L \ ("    " + jquote("mean_edf_p") + ": " + jnum(par.mean_edf_p) + ",")
    L = L \ ("    " + jquote("mean_credit_spread") + ": " + jnum(par.mean_credit_spread) + ",")
    L = L \ ("    " + jquote("mean_black_cox_pd_hit_q") + ": " + jnum(par.mean_black_cox_pd_hit_q) + ",")
    L = L \ ("    " + jquote("mean_black_cox_pd_total_q") + ": " + jnum(par.mean_black_cox_pd_total_q) + ",")
    L = L \ ("    " + jquote("mean_leland_vb_opt") + ": " + jnum(par.mean_leland_vb_opt) + ",")
    L = L \ ("    " + jquote("mean_leland_optimal_leverage") + ": " + jnum(par.mean_leland_optimal_leverage) + ",")
    L = L \ ("    " + jquote("n_rows") + ": " + jint(par.n_rows) + ",")
    L = L \ ("    " + jquote("n_kmv_rows") + ": " + jint(par.n_kmv_rows) + ",")
    L = L \ ("    " + jquote("max_residual") + ": " + jnum(par.max_residual) + ",")
    L = L \ ("    " + jquote("mean_naive_dd") + ": " + jnum(par.mean_naive_dd) + ",")
    L = L \ ("    " + jquote("mean_bc_credit_spread") + ": " + jnum(par.mean_bc_credit_spread) + ",")
    L = L \ ("    " + jquote("mean_leland_default_boundary") + ": " + jnum(par.mean_leland_default_boundary) + ",")
    L = L \ ("    " + jquote("mean_leland_leverage") + ": " + jnum(par.mean_leland_leverage) + ",")
    L = L \ ("    " + jquote("mean_leland_toft_default_boundary") + ": " + jnum(par.mean_lt_default_boundary) + ",")
    L = L \ ("    " + jquote("mean_leland_toft_credit_spread") + ": " + jnum(par.mean_leland_toft_credit_spread) + ",")
    L = L \ ("    " + jquote("mean_leland_toft_leverage") + ": " + jnum(par.mean_leland_toft_leverage) + ",")
    L = L \ ("    " + jquote("kmv_mean_asset_value") + ": " + jnum(par.kmv_mean_asset_value) + ",")
    L = L \ ("    " + jquote("kmv_mean_asset_vol") + ": " + jnum(par.kmv_mean_asset_vol) + ",")
    L = L \ ("    " + jquote("kmv_mean_dd_p") + ": " + jnum(par.kmv_mean_dd_p) + ",")
    L = L \ ("    " + jquote("kmv_mean_edf_p") + ": " + jnum(par.kmv_mean_edf_p) + ",")
    L = L \ ("    " + jquote("kmv_mean_naive_dd") + ": " + jnum(par.kmv_mean_naive_dd))
    L = L \ ("  },")

    /* parity block matching python_results.json */
    L = L \ ("  " + jquote("parity") + ": {")
    L = L \ ("    " + jquote("input") + ": " + jquote("benchmarks/data/parity.csv") + ",")
    L = L \ ("    " + jquote("n_rows") + ": " + jint(par.n_rows) + ",")
    L = L \ ("    " + jquote("n_kmv_rows") + ": " + jint(par.n_kmv_rows) + ",")
    L = L \ ("    " + jquote("io_ms") + ": " + jnum(par_io_ms) + ",")
    L = L \ ("    " + jquote("compute_ms") + ": " + jnum(par_comp_ms) + ",")
    L = L \ ("    " + jquote("elapsed_ms") + ": " + jnum(par_ms) + ",")
    L = L \ ("    " + jquote("max_residual") + ": " + jnum(par.max_residual) + ",")
    L = L \ ("    " + jquote("summary") + ": {")
    L = L \ ("      " + jquote("mean_asset_value") + ": " + jnum(par.mean_asset_value) + ",")
    L = L \ ("      " + jquote("mean_asset_vol") + ": " + jnum(par.mean_asset_vol) + ",")
    L = L \ ("      " + jquote("mean_dd_q") + ": " + jnum(par.mean_dd_q) + ",")
    L = L \ ("      " + jquote("mean_dd_p") + ": " + jnum(par.mean_dd_p) + ",")
    L = L \ ("      " + jquote("mean_edf_p") + ": " + jnum(par.mean_edf_p) + ",")
    L = L \ ("      " + jquote("mean_credit_spread") + ": " + jnum(par.mean_credit_spread) + ",")
    L = L \ ("      " + jquote("mean_black_cox_pd_hit_q") + ": " + jnum(par.mean_black_cox_pd_hit_q) + ",")
    L = L \ ("      " + jquote("mean_black_cox_pd_total_q") + ": " + jnum(par.mean_black_cox_pd_total_q) + ",")
    L = L \ ("      " + jquote("mean_leland_vb_opt") + ": " + jnum(par.mean_leland_vb_opt) + ",")
    L = L \ ("      " + jquote("mean_leland_optimal_leverage") + ": " + jnum(par.mean_leland_optimal_leverage))
    L = L \ ("    }")
    L = L \ ("  },")

    /* scale block matching python_results.json */
    L = L \ ("  " + jquote("scale") + ": {")
    L = L \ ("    " + jquote("input") + ": " + jquote("benchmarks/data/scale.csv") + ",")
    L = L \ ("    " + jquote("mode") + ": " + jquote("merton_2x2_vectorized") + ",")
    L = L \ ("    " + jquote("runs") + ": " + jint(sc_runs) + ",")
    L = L \ ("    " + jquote("n_rows") + ": " + jint(sc.n_rows) + ",")
    L = L \ ("    " + jquote("cold_e2e_ms") + ": " + jnum(sc_cold_e2e) + ",")
    L = L \ ("    " + jquote("median_e2e_ms") + ": " + jnum(sc_e2e_med) + ",")
    L = L \ ("    " + jquote("median_io_ms") + ": " + jnum(sc_io_ms) + ",")
    L = L \ ("    " + jquote("median_warm_compute_ms") + ": " + jnum(sc_warm_med) + ",")
    L = L \ ("    " + jquote("rows_per_sec_warm") + ": " + jnum(rps_warm) + ",")
    L = L \ ("    " + jquote("rows_per_sec_e2e") + ": " + jnum(rps_e2e) + ",")
    L = L \ ("    " + jquote("e2e_ms_runs") + ": [")
    for (i = 1; i <= rows(sc_e2e_runs); i++) {
        sep = (i < rows(sc_e2e_runs) ? "," : "")
        L = L \ ("      " + jnum(sc_e2e_runs[i]) + sep)
    }
    L = L \ ("    ],")
    L = L \ ("    " + jquote("warm_compute_ms_runs") + ": [")
    for (i = 1; i <= rows(sc_warm_runs); i++) {
        sep = (i < rows(sc_warm_runs) ? "," : "")
        L = L \ ("      " + jnum(sc_warm_runs[i]) + sep)
    }
    L = L \ ("    ],")
    L = L \ ("    " + jquote("estimates") + ": {")
    L = L \ ("      " + jquote("mean_asset_value") + ": " + jnum(sc.mean_asset_value) + ",")
    L = L \ ("      " + jquote("median_asset_value") + ": " + jnum(sc.median_asset_value) + ",")
    L = L \ ("      " + jquote("mean_asset_vol") + ": " + jnum(sc.mean_asset_vol) + ",")
    L = L \ ("      " + jquote("median_asset_vol") + ": " + jnum(sc.median_asset_vol) + ",")
    L = L \ ("      " + jquote("mean_dd_q") + ": " + jnum(sc.mean_dd_q) + ",")
    L = L \ ("      " + jquote("mean_dd_p") + ": " + jnum(sc.mean_dd_p) + ",")
    L = L \ ("      " + jquote("median_dd_p") + ": " + jnum(sc.median_dd_p) + ",")
    L = L \ ("      " + jquote("mean_edf_p") + ": " + jnum(sc.mean_edf_p) + ",")
    L = L \ ("      " + jquote("debt_weighted_edf") + ": " + jnum(sc.debt_weighted_edf) + ",")
    L = L \ ("      " + jquote("mean_credit_spread_bps") + ": " + jnum(sc.mean_credit_spread_bps) + ",")
    L = L \ ("      " + jquote("debt_weighted_spread_bps") + ": " + jnum(sc.debt_weighted_spread_bps) + ",")
    L = L \ ("      " + jquote("mean_lgd_q") + ": " + jnum(sc.mean_lgd_q) + ",")
    L = L \ ("      " + jquote("debt_at_risk_dd_share") + ": " + jnum(sc.debt_at_risk_dd_share) + ",")
    L = L \ ("      " + jquote("max_newton_residual") + ": " + jnum(sc.max_newton_residual))
    L = L \ ("    }")
    L = L \ ("  },")

    if (has_edgar == 1) {
        L = L \ ("  " + jquote("edgar_real") + ": {")
        L = L \ ("    " + jquote("input") + ": " + jquote(edgar_path) + ",")
        L = L \ ("    " + jquote("n_rows") + ": " + jint(ed.n_rows) + ",")
        L = L \ ("    " + jquote("elapsed_ms") + ": " + jnum(edgar_ms) + ",")
        L = L \ ("    " + jquote("estimates") + ": {")
        L = L \ ("      " + jquote("mean_implied_dd_p") + ": " + jnum(ed.mean_implied_dd_p) + ",")
        L = L \ ("      " + jquote("mean_implied_edf_p") + ": " + jnum(ed.mean_implied_edf_p) + ",")
        L = L \ ("      " + jquote("mean_merton_spread_bps") + ": " + jnum(ed.mean_merton_spread_bps) + ",")
        L = L \ ("      " + jquote("mean_leland_vb") + ": " + jnum(ed.mean_leland_vb) + ",")
        L = L \ ("      " + jquote("mean_leland_optimal_leverage") + ": " + jnum(ed.mean_leland_optimal_leverage))
        L = L \ ("    },")
        L = L \ ("    " + jquote("annual_cohorts") + ": [")
        for (i = 1; i <= ed.n_rows; i++) {
            sep = (i < ed.n_rows ? "," : "")
            L = L \ ("      {")
            L = L \ ("        " + jquote("fiscal_year") + ": " + jint(ed.cohorts[i].fiscal_year) + ",")
            L = L \ ("        " + jquote("eligible_filers") + ": " + jint(ed.cohorts[i].eligible_filers) + ",")
            L = L \ ("        " + jquote("covered_filers") + ": " + jint(ed.cohorts[i].covered_filers) + ",")
            L = L \ ("        " + jquote("median_interest_coverage") + ": " + jnum(ed.cohorts[i].median_interest_coverage) + ",")
            L = L \ ("        " + jquote("share_below_1_pct") + ": " + jnum(ed.cohorts[i].share_below_1_pct) + ",")
            L = L \ ("        " + jquote("implied_dd_p") + ": " + jnum(ed.cohorts[i].implied_dd_p) + ",")
            L = L \ ("        " + jquote("implied_edf_p") + ": " + jnum(ed.cohorts[i].implied_edf_p) + ",")
            L = L \ ("        " + jquote("merton_spread_bps") + ": " + jnum(ed.cohorts[i].merton_spread_bps) + ",")
            L = L \ ("        " + jquote("black_cox_pd_hit_q") + ": " + jnum(ed.cohorts[i].black_cox_pd_hit_q) + ",")
            L = L \ ("        " + jquote("leland_optimal_leverage") + ": " + jnum(ed.cohorts[i].leland_optimal_leverage) + ",")
            L = L \ ("        " + jquote("leland_default_boundary") + ": " + jnum(ed.cohorts[i].leland_default_boundary))
            L = L \ ("      }" + sep)
        }
        L = L \ ("    ]")
        L = L \ ("  }")
    }
    else {
        L = L \ ("  " + jquote("edgar_real") + ": null")
    }
    L = L \ ("}")
    return(L)
}

void write_json_lines(string scalar out_path, string colvector lines)
{
    real scalar fh, i
    (void) unlink(out_path)
    fh = fopen(out_path, "w")
    for (i = 1; i <= rows(lines); i++) {
        fput(fh, lines[i])
    }
    fclose(fh)
}

_scale_warm_vec = (`scale_w1_ms' \ `scale_w2_ms' \ `scale_w3_ms')
_scale_e2e_vec  = (`scale_cold_e2e_ms' \ `scale_e2e2_ms' \ `scale_e2e3_ms')
_scale_warm_med = median_colvec(_scale_warm_vec)
_scale_e2e_med  = median_colvec(_scale_e2e_vec)
_rows_per_sec_warm = (_scale_warm_med > 0 ? _S_ST.n_rows / (_scale_warm_med * 1e-3) : 0.0)
_rows_per_sec_e2e  = (_scale_e2e_med > 0 ? _S_ST.n_rows / (_scale_e2e_med * 1e-3) : 0.0)

_json_lines = build_stata_json(_PAR, _S_ST, _EDGAR, `has_edgar', st_local("edgar_path"), `edgar_ms', `parity_ms', `parity_io_ms', `parity_compute_ms', `scale_cold_e2e_ms', _scale_e2e_med, `scale_io_ms', _scale_warm_med, _scale_e2e_vec, _scale_warm_vec, `scale_runs', st_local("scale_note"), _rows_per_sec_warm, _rows_per_sec_e2e)
write_json_lines(st_local("out_json"), _json_lines)
end

display as text "StataNow 19.5 SE benchmark complete:"
display as text "  parity_ms           = " %12.3f `parity_ms'
display as text "  scale_cold_e2e_ms   = " %12.3f `scale_cold_e2e_ms'
display as text "  scale_warm_1_ms     = " %12.3f `scale_w1_ms'
display as text "  scale_warm_2_ms     = " %12.3f `scale_w2_ms'
display as text "  scale_warm_3_ms     = " %12.3f `scale_w3_ms'

exit, clear
