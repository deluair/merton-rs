#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for merton-rs.
#
# Uses ONLY base R, stats, utils, and data.table (zero install.packages() calls,
# zero jsonlite dependency). Implements exact IEEE-754 f64 specifications matching
# docs/MATH_SPEC.md and benchmarks/bench_python.py:
#   - Merton (1974) 2x2 log-domain damped Newton-Raphson + Theorem 2.2 uniroot fallback
#   - Forward Merton pricing, credit spreads, LGD_Q, DD/EDF, and analytical Greeks
#   - Bharath-Shumway (2008) naive DD and rolling-window KMV solver (stats::uniroot)
#   - Black & Cox (1976) first-passage barrier default probabilities, values, delta
#   - Leland (1994) perpetual endogenous default boundary & optimal capital structure
#   - Leland & Toft (1996) finite-maturity rollover debt & endogenous V_B*(T)
#
# Run from repo root:
#   Rscript benchmarks/bench_r.R
# Outputs:
#   benchmarks/r_results.json

# ---------------------------------------------------------------------------
# 1. Constants & Overflow-Safe Special Functions (Cody 1969 CALERF in base R)
# ---------------------------------------------------------------------------

INV_SQRT_2   <- 1.0 / sqrt(2.0)
SQRT_2       <- sqrt(2.0)
INV_SQRT_2PI <- 1.0 / sqrt(2.0 * pi)
INV_SQRT_PI  <- 1.0 / sqrt(pi)
CODY_THRESH  <- 0.46875

# Region 1: |x| <= 0.46875 (erf)
CODY_A <- c(
  3.1611237438705656e+00,
  1.1386415415105016e+02,
  3.7748523768530202e+02,
  3.2093775891384695e+03,
  1.8577770618460315e-01
)
CODY_B <- c(
  2.3601290952344121e+01,
  2.4402463793444417e+02,
  1.2826165260773723e+03,
  2.8442368334391706e+03
)

# Region 2: 0.46875 < |x| <= 4.0 (erfcx)
CODY_C <- c(
  5.6418849698867009e-01,
  8.8831497943883759e+00,
  6.6119190637141629e+01,
  2.9863513819740013e+02,
  8.8195222124176909e+02,
  1.7120476126340706e+03,
  2.0510783778260715e+03,
  1.2303393547979973e+03,
  2.1531153547440385e-08
)
CODY_D <- c(
  1.5744926110709835e+01,
  1.1769395089131249e+02,
  5.3718110186200986e+02,
  1.6213895745666902e+03,
  3.2907992357334596e+03,
  4.3626190901432472e+03,
  3.4393676741437216e+03,
  1.2303393548037494e+03
)

# Region 3: |x| > 4.0 (erfcx)
CODY_P <- c(
  3.0532663496123234e-01,
  3.6034489994980444e-01,
  1.2578172611122925e-01,
  1.6083785148742277e-02,
  6.5874916152983780e-04,
  1.6315387137302098e-02
)
CODY_Q <- c(
  2.5685201922898224e+00,
  1.8729528499234605e+00,
  5.2790510295142841e-01,
  6.0518341312441319e-02,
  2.3352049762686919e-03
)

erfcx_pos_scalar <- function(y) {
  # Scaled complementary error function exp(y^2) * erfc(y) for y >= 0.
  # Matches scipy.special.erfcx to < 2e-15 relative error across [0, Inf).
  if (y <= CODY_THRESH) {
    ysq <- if (y > 1.11e-16) y * y else 0.0
    xnum <- (((CODY_A[5L] * ysq + CODY_A[1L]) * ysq + CODY_A[2L]) * ysq + CODY_A[3L]) * ysq
    xden <- (((ysq + CODY_B[1L]) * ysq + CODY_B[2L]) * ysq + CODY_B[3L]) * ysq
    erf_val <- y * (xnum + CODY_A[4L]) / (xden + CODY_B[4L])
    return((1.0 - erf_val) * exp(y * y))
  } else if (y <= 4.0) {
    xnum <- (((((((CODY_C[9L] * y + CODY_C[1L]) * y + CODY_C[2L]) * y + CODY_C[3L]) * y +
      CODY_C[4L]) * y + CODY_C[5L]) * y + CODY_C[6L]) * y + CODY_C[7L]) * y
    xden <- (((((((y + CODY_D[1L]) * y + CODY_D[2L]) * y + CODY_D[3L]) * y +
      CODY_D[4L]) * y + CODY_D[5L]) * y + CODY_D[6L]) * y + CODY_D[7L]) * y
    return((xnum + CODY_C[8L]) / (xden + CODY_D[8L]))
  } else if (y >= 1.0e154) {
    return(INV_SQRT_PI / y)
  } else {
    ysq <- 1.0 / (y * y)
    xnum <- ((((CODY_P[6L] * ysq + CODY_P[1L]) * ysq + CODY_P[2L]) * ysq +
      CODY_P[3L]) * ysq + CODY_P[4L]) * ysq
    xden <- ((((ysq + CODY_Q[1L]) * ysq + CODY_Q[2L]) * ysq +
      CODY_Q[3L]) * ysq + CODY_Q[4L]) * ysq
    res <- ysq * (xnum + CODY_P[5L]) / (xden + CODY_Q[5L])
    return((INV_SQRT_PI - res) / y)
  }
}

erfcx_pos_vec <- function(x) {
  # Vectorized erfcx(x) for x >= 0.
  n <- length(x)
  out <- numeric(n)
  if (n == 0L) return(out)

  i1 <- which(x <= CODY_THRESH)
  if (length(i1) > 0L) {
    y <- x[i1]
    ysq <- y * y
    ysq[y <= 1.11e-16] <- 0.0
    xnum <- (((CODY_A[5L] * ysq + CODY_A[1L]) * ysq + CODY_A[2L]) * ysq + CODY_A[3L]) * ysq
    xden <- (((ysq + CODY_B[1L]) * ysq + CODY_B[2L]) * ysq + CODY_B[3L]) * ysq
    erf_val <- y * (xnum + CODY_A[4L]) / (xden + CODY_B[4L])
    out[i1] <- (1.0 - erf_val) * exp(y * y)
  }

  i2 <- which(x > CODY_THRESH & x <= 4.0)
  if (length(i2) > 0L) {
    y <- x[i2]
    xnum <- (((((((CODY_C[9L] * y + CODY_C[1L]) * y + CODY_C[2L]) * y + CODY_C[3L]) * y +
      CODY_C[4L]) * y + CODY_C[5L]) * y + CODY_C[6L]) * y + CODY_C[7L]) * y
    xden <- (((((((y + CODY_D[1L]) * y + CODY_D[2L]) * y + CODY_D[3L]) * y +
      CODY_D[4L]) * y + CODY_D[5L]) * y + CODY_D[6L]) * y + CODY_D[7L]) * y
    out[i2] <- (xnum + CODY_C[8L]) / (xden + CODY_D[8L])
  }

  i3 <- which(x > 4.0 & x < 1.0e154)
  if (length(i3) > 0L) {
    y <- x[i3]
    ysq <- 1.0 / (y * y)
    xnum <- ((((CODY_P[6L] * ysq + CODY_P[1L]) * ysq + CODY_P[2L]) * ysq +
      CODY_P[3L]) * ysq + CODY_P[4L]) * ysq
    xden <- ((((ysq + CODY_Q[1L]) * ysq + CODY_Q[2L]) * ysq +
      CODY_Q[3L]) * ysq + CODY_Q[4L]) * ysq
    res <- ysq * (xnum + CODY_P[5L]) / (xden + CODY_Q[5L])
    out[i3] <- (INV_SQRT_PI - res) / y
  }

  i4 <- which(x >= 1.0e154)
  if (length(i4) > 0L) {
    out[i4] <- INV_SQRT_PI / x[i4]
  }
  out
}

erf_scalar <- function(x) {
  # Full 53-bit precision erf(x) across all real x (no cancellation near 0).
  y <- abs(x)
  if (y <= CODY_THRESH) {
    ysq <- if (y > 1.11e-16) y * y else 0.0
    xnum <- (((CODY_A[5L] * ysq + CODY_A[1L]) * ysq + CODY_A[2L]) * ysq + CODY_A[3L]) * ysq
    xden <- (((ysq + CODY_B[1L]) * ysq + CODY_B[2L]) * ysq + CODY_B[3L]) * ysq
    return(x * (xnum + CODY_A[4L]) / (xden + CODY_B[4L]))
  }
  val <- 1.0 - 2.0 * stats::pnorm(-y * SQRT_2)
  if (x < 0.0) -val else val
}

exp_times_norm_cdf <- function(a, z) {
  # Overflow-free exp(a) * Phi(z) using erfcx for negative z.
  if (z < 0.0) {
    arg <- a - 0.5 * z * z
    if (arg < -745.0) return(0.0)
    return(0.5 * exp(arg) * erfcx_pos_scalar(-z * INV_SQRT_2))
  }
  if (a > 709.0) {
    return(exp(a + stats::pnorm(z, log.p = TRUE)))
  }
  exp(a) * stats::pnorm(z)
}

read_table_fast <- function(path, cols = NULL) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    if (is.null(cols)) {
      return(data.table::fread(path, data.table = FALSE, showProgress = FALSE))
    }
    return(data.table::fread(path, select = cols, data.table = FALSE, showProgress = FALSE))
  }
  df <- utils::read.csv(path, stringsAsFactors = FALSE)
  if (!is.null(cols)) {
    df <- df[, cols, drop = FALSE]
  }
  df
}

# ---------------------------------------------------------------------------
# 2. Merton (1974) Forward Pricing & 2x2 Newton / uniroot Inverse Solver
# ---------------------------------------------------------------------------

bs_equity_scalar <- function(v, f, t, r, delta, sigma) {
  sqrt_t <- sqrt(t)
  s_sqrt_t <- sigma * sqrt_t
  disc_d <- exp(-delta * t)
  disc_r <- exp(-r * t)
  d1 <- (log(v / f) + (r - delta + 0.5 * sigma * sigma) * t) / s_sqrt_t
  d2 <- d1 - s_sqrt_t
  phi_d1 <- stats::pnorm(d1)
  phi_d2 <- stats::pnorm(d2)
  if (d1 < -3.0) {
    arg <- -0.5 * d1 * d1
    if (arg < -745.0) {
      e_val <- 0.0
    } else {
      e_val <- max(
        0.0,
        0.5 * v * disc_d * exp(arg) * (erfcx_pos_scalar(-d1 * INV_SQRT_2) - erfcx_pos_scalar(-d2 * INV_SQRT_2))
      )
    }
  } else {
    e_val <- max(0.0, v * disc_d * phi_d1 - f * disc_r * phi_d2)
  }
  list(e_val = e_val, d1 = d1, d2 = d2, phi_d1 = phi_d1, phi_d2 = phi_d2)
}

price_merton_scalar <- function(v, sigma, f, t, r, delta, asset_drift = NA_real_) {
  bs <- bs_equity_scalar(v, f, t, r, delta, sigma)
  e_val <- bs$e_val
  d1 <- bs$d1
  d2 <- bs$d2
  phi_d1 <- bs$phi_d1
  phi_d2 <- bs$phi_d2
  disc_d <- exp(-delta * t)
  disc_r <- exp(-r * t)
  sqrt_t <- sqrt(t)
  s_sqrt_t <- sigma * sqrt_t
  pdf_d1 <- INV_SQRT_2PI * exp(-0.5 * d1 * d1)
  sf_d1 <- stats::pnorm(d1, lower.tail = FALSE)

  debt_val <- f * disc_r * phi_d2 + v * disc_d * sf_d1
  ln_d_lev <- log(f / v) - (r - delta) * t

  if (d2 > 2.0) {
    arg <- -0.5 * d2 * d2
    if (arg < -745.0) {
      credit_spread <- 0.0
      debt_yield <- r
    } else {
      diff_erfcx <- 0.5 * exp(arg) * (erfcx_pos_scalar(d1 * INV_SQRT_2) - erfcx_pos_scalar(d2 * INV_SQRT_2))
      credit_spread <- max(0.0, -log1p(diff_erfcx) / t)
      debt_yield <- r + credit_spread
    }
  } else {
    debt_yield <- -log(debt_val / f) / t
    credit_spread <- debt_yield - r
  }

  if (d2 > 1.0) {
    lgd_q <- 1.0 - erfcx_pos_scalar(d1 * INV_SQRT_2) / erfcx_pos_scalar(d2 * INV_SQRT_2)
  } else {
    log_ratio <- -ln_d_lev + stats::pnorm(-d1, log.p = TRUE) - stats::pnorm(-d2, log.p = TRUE)
    lgd_q <- 1.0 - exp(log_ratio)
  }
  if (lgd_q < 0.0) lgd_q <- 0.0
  if (lgd_q > 1.0) lgd_q <- 1.0

  dd_q <- d2
  pd_q <- stats::pnorm(d2, lower.tail = FALSE)
  if (!is.na(asset_drift)) {
    dd_p <- (log(v / f) + (asset_drift - delta - 0.5 * sigma * sigma) * t) / s_sqrt_t
  } else {
    dd_p <- dd_q
  }
  edf_p <- stats::pnorm(dd_p, lower.tail = FALSE)

  eq_delta <- disc_d * phi_d1
  gamma <- disc_d * pdf_d1 / (v * s_sqrt_t)
  vega <- v * disc_d * pdf_d1 * sqrt_t
  rho <- f * t * disc_r * phi_d2
  theta <- -(v * disc_d * pdf_d1 * sigma) / (2.0 * sqrt_t) -
    r * f * disc_r * phi_d2 + delta * v * disc_d * phi_d1
  eq_vol <- if (e_val > 0.0) (v * eq_delta / e_val) * sigma else 0.0

  j11 <- disc_d * phi_d1
  j12 <- v * disc_d * pdf_d1 * sqrt_t
  j21 <- disc_d * (sigma * phi_d1 + pdf_d1 / sqrt_t)
  j22 <- v * disc_d * (phi_d1 - d2 * pdf_d1)
  jacobian_det <- j11 * j22 - j12 * j21

  list(
    asset_value = v,
    asset_vol = sigma,
    equity_value = e_val,
    debt_value = debt_val,
    equity_vol = eq_vol,
    d1 = d1,
    d2 = d2,
    dd_q = dd_q,
    pd_q = pd_q,
    dd_p = dd_p,
    edf_p = edf_p,
    debt_yield = debt_yield,
    credit_spread = credit_spread,
    lgd_q = lgd_q,
    delta = eq_delta,
    gamma = gamma,
    vega = vega,
    rho = rho,
    theta = theta,
    jacobian_det = jacobian_det
  )
}

solve_merton_uniroot_1d <- function(e_obs, se_obs, f, t, r, delta) {
  # Exact 1D reduction in d2 (Theorem 2.2) solved via stats::uniroot.
  disc_d <- exp(-delta * t)
  se_e_obs <- se_obs * e_obs
  ratio_f_e <- (f * exp(-r * t)) / e_obs
  ln_pv_f <- log(f) - r * t
  target_ln <- log(se_e_obs)
  sqrt_t <- sqrt(t)

  psi <- function(d2) {
    sigma_a <- se_obs / (1.0 + ratio_f_e * stats::pnorm(d2))
    s <- sigma_a * sqrt_t
    d1 <- d2 + s
    if (d1 < -1.0) {
      log_term <- -0.5 * d2 * d2 + log(0.5 * erfcx_pos_scalar(-d1 * INV_SQRT_2))
    } else {
      log_term <- d2 * s + 0.5 * s * s + stats::pnorm(d1, log.p = TRUE)
    }
    ln_pv_f + log_term + log(sigma_a) - target_ln
  }

  lo <- -8.0
  hi <- 8.0
  for (k in seq_len(16L)) {
    f_lo <- psi(lo)
    f_hi <- psi(hi)
    if (f_lo <= 0.0 && f_hi >= 0.0) break
    if (f_lo > 0.0) lo <- lo * 2.0
    if (f_hi < 0.0) hi <- hi * 2.0
  }

  ur <- stats::uniroot(psi, interval = c(lo, hi), tol = 1e-14, maxiter = 200L)
  d2_star <- ur$root
  sigma_a <- se_obs / (1.0 + ratio_f_e * stats::pnorm(d2_star))
  v_star <- exp(log(f) - (r - delta) * t + d2_star * sigma_a * sqrt_t + 0.5 * sigma_a * sigma_a * t)

  bs <- bs_equity_scalar(v_star, f, t, r, delta, sigma_a)
  r1 <- (bs$e_val - e_obs) / e_obs
  r2 <- (v_star * disc_d * bs$phi_d1 * sigma_a - se_e_obs) / se_e_obs
  list(v = v_star, sigma = sigma_a, res = max(abs(r1), abs(r2)))
}

solve_merton_scalar <- function(e_obs, se_obs, f, t, r, delta, tol = 1e-13, max_iter = 64L) {
  # Exact 2x2 log-domain damped Newton-Raphson with Armijo backtracking
  # and Theorem 2.2 stats::uniroot fallback.
  disc_d <- exp(-delta * t)
  sqrt_t <- sqrt(t)
  se_e_obs <- se_obs * e_obs

  v0 <- e_obs / disc_d + f * exp(-(r - delta) * t)
  s0 <- max(se_obs * (e_obs / disc_d) / v0, 1e-6)
  u0 <- log(v0)
  u1 <- log(s0)

  for (it in seq_len(max_iter)) {
    v <- exp(u0)
    sigma <- exp(u1)
    bs <- bs_equity_scalar(v, f, t, r, delta, sigma)
    r1 <- (bs$e_val - e_obs) / e_obs
    r2 <- (v * disc_d * bs$phi_d1 * sigma - se_e_obs) / se_e_obs
    res_inf <- max(abs(r1), abs(r2))
    if (is.finite(res_inf) && res_inf <= tol) {
      return(list(v = v, sigma = sigma, res = res_inf))
    }

    pdf_d1 <- INV_SQRT_2PI * exp(-0.5 * bs$d1 * bs$d1)
    j11 <- disc_d * bs$phi_d1 * v / e_obs
    j12 <- v * disc_d * pdf_d1 * sqrt_t * sigma / e_obs
    j21 <- disc_d * (sigma * bs$phi_d1 + pdf_d1 / sqrt_t) * v / se_e_obs
    j22 <- v * disc_d * (bs$phi_d1 - bs$d2 * pdf_d1) * sigma / se_e_obs

    det <- j11 * j22 - j12 * j21
    if (!is.finite(det) || abs(det) < 1e-300) {
      return(solve_merton_uniroot_1d(e_obs, se_obs, f, t, r, delta))
    }

    du0 <- (-r1 * j22 + r2 * j12) / det
    du1 <- (-j11 * r2 + j21 * r1) / det
    step_inf <- max(abs(du0), abs(du1))
    if (!is.finite(step_inf)) {
      return(solve_merton_uniroot_1d(e_obs, se_obs, f, t, r, delta))
    }
    if (step_inf > 4.0) {
      sc <- 4.0 / step_inf
      du0 <- du0 * sc
      du1 <- du1 * sc
    }

    merit0 <- 0.5 * (r1 * r1 + r2 * r2)
    eta <- 1.0
    accepted <- FALSE
    for (bt in seq_len(16L)) {
      u0_c <- u0 + eta * du0
      u1_c <- u1 + eta * du1
      v_c <- exp(u0_c)
      s_c <- exp(u1_c)
      bs_c <- bs_equity_scalar(v_c, f, t, r, delta, s_c)
      r1_c <- (bs_c$e_val - e_obs) / e_obs
      r2_c <- (v_c * disc_d * bs_c$phi_d1 * s_c - se_e_obs) / se_e_obs
      mc <- 0.5 * (r1_c * r1_c + r2_c * r2_c)
      if (is.finite(mc) && (mc <= (1.0 - 1e-4 * eta) * merit0 || max(abs(r1_c), abs(r2_c)) <= tol)) {
        u0 <- u0_c
        u1 <- u1_c
        accepted <- TRUE
        break
      }
      eta <- eta * 0.5
    }

    if (!accepted) {
      return(solve_merton_uniroot_1d(e_obs, se_obs, f, t, r, delta))
    }
    if (step_inf <= tol) {
      v <- exp(u0)
      sigma <- exp(u1)
      bs <- bs_equity_scalar(v, f, t, r, delta, sigma)
      r1 <- (bs$e_val - e_obs) / e_obs
      r2 <- (v * disc_d * bs$phi_d1 * sigma - se_e_obs) / se_e_obs
      res_inf <- max(abs(r1), abs(r2))
      if (is.finite(res_inf) && res_inf <= 1e-11) {
        return(list(v = v, sigma = sigma, res = res_inf))
      }
      return(solve_merton_uniroot_1d(e_obs, se_obs, f, t, r, delta))
    }
  }

  solve_merton_uniroot_1d(e_obs, se_obs, f, t, r, delta)
}

solve_merton_vec <- function(e_obs, se_obs, f, t, r, delta, drift = NULL, tol = 1e-13, max_iter = 64L) {
  # Fully vectorized 2x2 log-domain damped Newton-Raphson for scale benchmarks.
  n <- length(e_obs)
  sqrt_t <- sqrt(t)
  disc_d <- exp(-delta * t)
  disc_r <- exp(-r * t)
  r_minus_d <- r - delta
  ln_f <- log(f)
  se_e_obs <- se_obs * e_obs

  e_undisc <- e_obs / disc_d
  v <- e_undisc + f * exp(-r_minus_d * t)
  sigma <- pmax(se_obs * e_undisc / v, 1e-6)
  u0 <- log(v)
  u1 <- log(sigma)

  active <- rep(TRUE, n)
  for (it in seq_len(max_iter)) {
    idx <- which(active)
    if (length(idx) == 0L) break

    u0_a <- u0[idx]
    u1_a <- u1[idx]
    v_a <- exp(u0_a)
    s_a <- exp(u1_a)
    f_a <- f[idx]
    ln_f_a <- ln_f[idx]
    t_a <- t[idx]
    sqrt_t_a <- sqrt_t[idx]
    rmd_a <- r_minus_d[idx]
    dd_a <- disc_d[idx]
    dr_a <- disc_r[idx]
    eo_a <- e_obs[idx]
    seo_a <- se_e_obs[idx]

    s_sqrt_t <- s_a * sqrt_t_a
    d1 <- (u0_a - ln_f_a + (rmd_a + 0.5 * s_a * s_a) * t_a) / s_sqrt_t
    d2 <- d1 - s_sqrt_t

    phi_d1 <- stats::pnorm(d1)
    phi_d2 <- stats::pnorm(d2)
    pdf_d1 <- INV_SQRT_2PI * exp(-0.5 * d1 * d1)

    e_mod <- v_a * dd_a * phi_d1 - f_a * dr_a * phi_d2
    otm <- which(d1 < -3.0)
    if (length(otm) > 0L) {
      d1_o <- d1[otm]
      d2_o <- d2[otm]
      e_mod[otm] <- 0.5 * v_a[otm] * dd_a[otm] * exp(-0.5 * d1_o * d1_o) *
        (erfcx_pos_vec(-d1_o * INV_SQRT_2) - erfcx_pos_vec(-d2_o * INV_SQRT_2))
    }

    res1 <- (e_mod - eo_a) / eo_a
    res2 <- (v_a * dd_a * phi_d1 * s_a - seo_a) / seo_a
    res_inf <- pmax(abs(res1), abs(res2))

    done <- which(is.finite(res_inf) & res_inf <= tol)
    if (length(done) > 0L) {
      active[idx[done]] <- FALSE
      keep <- which(!(is.finite(res_inf) & res_inf <= tol))
      if (length(keep) == 0L) break
      idx <- idx[keep]
      u0_a <- u0_a[keep]
      u1_a <- u1_a[keep]
      v_a <- v_a[keep]
      s_a <- s_a[keep]
      sqrt_t_a <- sqrt_t_a[keep]
      dd_a <- dd_a[keep]
      eo_a <- eo_a[keep]
      seo_a <- seo_a[keep]
      d2 <- d2[keep]
      phi_d1 <- phi_d1[keep]
      pdf_d1 <- pdf_d1[keep]
      res1 <- res1[keep]
      res2 <- res2[keep]
    }

    j11 <- dd_a * phi_d1 * v_a / eo_a
    j12 <- v_a * dd_a * pdf_d1 * sqrt_t_a * s_a / eo_a
    j21 <- dd_a * (s_a * phi_d1 + pdf_d1 / sqrt_t_a) * v_a / seo_a
    j22 <- v_a * dd_a * (phi_d1 - d2 * pdf_d1) * s_a / seo_a

    det <- j11 * j22 - j12 * j21
    sing <- which(!is.finite(det) | abs(det) < 1e-300)
    if (length(sing) > 0L) {
      active[idx[sing]] <- FALSE
      ok_det <- which(is.finite(det) & abs(det) >= 1e-300)
      if (length(ok_det) == 0L) break
      idx <- idx[ok_det]
      u0_a <- u0_a[ok_det]
      u1_a <- u1_a[ok_det]
      sqrt_t_a <- sqrt_t_a[ok_det]
      dd_a <- dd_a[ok_det]
      eo_a <- eo_a[ok_det]
      seo_a <- seo_a[ok_det]
      res1 <- res1[ok_det]
      res2 <- res2[ok_det]
      j11 <- j11[ok_det]
      j12 <- j12[ok_det]
      j21 <- j21[ok_det]
      j22 <- j22[ok_det]
      det <- det[ok_det]
    }

    du0 <- (-res1 * j22 + res2 * j12) / det
    du1 <- (-j11 * res2 + j21 * res1) / det

    step_inf <- pmax(abs(du0), abs(du1))
    big <- which(step_inf > 4.0)
    if (length(big) > 0L) {
      sc <- 4.0 / step_inf[big]
      du0[big] <- du0[big] * sc
      du1[big] <- du1[big] * sc
    }

    eta <- rep(1.0, length(du0))
    u0_next <- u0_a + du0
    u1_next <- u1_a + du1
    merit0 <- 0.5 * (res1 * res1 + res2 * res2)

    f_k <- f[idx]
    ln_f_k <- ln_f[idx]
    t_k <- t[idx]
    rmd_k <- r_minus_d[idx]
    dr_k <- disc_r[idx]
    bad <- rep(TRUE, length(idx))
    for (bt in seq_len(12L)) {
      b_idx <- which(bad)
      if (length(b_idx) == 0L) break
      u0_c <- u0_a[b_idx] + eta[b_idx] * du0[b_idx]
      u1_c <- u1_a[b_idx] + eta[b_idx] * du1[b_idx]
      v_c <- exp(u0_c)
      s_c <- exp(u1_c)
      st_c <- s_c * sqrt_t_a[b_idx]
      d1_c <- (u0_c - ln_f_k[b_idx] + (rmd_k[b_idx] + 0.5 * s_c * s_c) * t_k[b_idx]) / st_c
      d2_c <- d1_c - st_c
      pd1_c <- stats::pnorm(d1_c)
      pd2_c <- stats::pnorm(d2_c)
      ec <- v_c * dd_a[b_idx] * pd1_c - f_k[b_idx] * dr_k[b_idx] * pd2_c
      otm_c <- which(d1_c < -3.0)
      if (length(otm_c) > 0L) {
        d1_co <- d1_c[otm_c]
        d2_co <- d2_c[otm_c]
        ec[otm_c] <- 0.5 * v_c[otm_c] * dd_a[b_idx[otm_c]] * exp(-0.5 * d1_co * d1_co) *
          (erfcx_pos_vec(-d1_co * INV_SQRT_2) - erfcx_pos_vec(-d2_co * INV_SQRT_2))
      }
      r1_c <- (ec - eo_a[b_idx]) / eo_a[b_idx]
      r2_c <- (v_c * dd_a[b_idx] * pd1_c * s_c - seo_a[b_idx]) / seo_a[b_idx]
      mc <- 0.5 * (r1_c * r1_c + r2_c * r2_c)
      ok <- is.finite(mc) & (
        (mc <= (1.0 - 1e-4 * eta[b_idx]) * merit0[b_idx]) |
        (pmax(abs(r1_c), abs(r2_c)) <= tol)
      )
      ok_i <- which(ok)
      if (length(ok_i) > 0L) {
        ok_pos <- b_idx[ok_i]
        u0_next[ok_pos] <- u0_c[ok_i]
        u1_next[ok_pos] <- u1_c[ok_i]
        bad[ok_pos] <- FALSE
      }
      fail_i <- which(!ok)
      if (length(fail_i) > 0L) {
        eta[b_idx[fail_i]] <- eta[b_idx[fail_i]] * 0.5
      }
    }

    u0[idx] <- u0_next
    u1[idx] <- u1_next
    step_done <- which(step_inf <= tol)
    if (length(step_done) > 0L) {
      active[idx[step_done]] <- FALSE
    }
  }

  v_star <- exp(u0)
  s_star <- exp(u1)

  # Final valuation outputs & exact residual check
  s_sqrt_t <- s_star * sqrt_t
  ln_v_f <- u0 - ln_f
  d1 <- (ln_v_f + (r_minus_d + 0.5 * s_star * s_star) * t) / s_sqrt_t
  d2 <- d1 - s_sqrt_t
  phi_d1 <- stats::pnorm(d1)
  phi_d2 <- stats::pnorm(d2)
  sf_d1 <- stats::pnorm(d1, lower.tail = FALSE)

  e_chk <- v_star * disc_d * phi_d1 - f * disc_r * phi_d2
  otm_chk <- which(d1 < -3.0)
  if (length(otm_chk) > 0L) {
    d1_o <- d1[otm_chk]
    d2_o <- d2[otm_chk]
    e_chk[otm_chk] <- 0.5 * v_star[otm_chk] * disc_d[otm_chk] * exp(-0.5 * d1_o * d1_o) *
      (erfcx_pos_vec(-d1_o * INV_SQRT_2) - erfcx_pos_vec(-d2_o * INV_SQRT_2))
  }
  res_norm <- pmax(
    abs(e_chk - e_obs) / e_obs,
    abs(v_star * disc_d * phi_d1 * s_star - se_e_obs) / se_e_obs
  )

  # Exact scalar uniroot fallback for any non-converged rows
  fix_idx <- which(!is.finite(res_norm) | res_norm > 1e-11)
  if (length(fix_idx) > 0L) {
    for (k in fix_idx) {
      sol_k <- solve_merton_uniroot_1d(e_obs[k], se_obs[k], f[k], t[k], r[k], delta[k])
      v_star[k] <- sol_k$v
      s_star[k] <- sol_k$sigma
      u0[k] <- log(sol_k$v)
      res_norm[k] <- sol_k$res
    }
    s_sqrt_t <- s_star * sqrt_t
    ln_v_f <- u0 - ln_f
    d1 <- (ln_v_f + (r_minus_d + 0.5 * s_star * s_star) * t) / s_sqrt_t
    d2 <- d1 - s_sqrt_t
    phi_d2 <- stats::pnorm(d2)
    sf_d1 <- stats::pnorm(d1, lower.tail = FALSE)
  }

  debt_val <- f * disc_r * phi_d2 + v_star * disc_d * sf_d1
  credit_spread <- -log(debt_val / f) / t - r
  high_d2 <- which(d2 > 2.0)
  if (length(high_d2) > 0L) {
    d1_h <- d1[high_d2]
    d2_h <- d2[high_d2]
    t_h <- t[high_d2]
    diff_h <- 0.5 * exp(-0.5 * d2_h * d2_h) *
      (erfcx_pos_vec(d1_h * INV_SQRT_2) - erfcx_pos_vec(d2_h * INV_SQRT_2))
    credit_spread[high_d2] <- pmax(0.0, -log1p(diff_h) / t_h)
  }

  ln_d_lev <- -ln_v_f - r_minus_d * t
  lgd_q <- pmin(
    pmax(1.0 - exp(-ln_d_lev + stats::pnorm(-d1, log.p = TRUE) - stats::pnorm(-d2, log.p = TRUE)), 0.0),
    1.0
  )
  hi_lgd <- which(d2 > 1.0)
  if (length(hi_lgd) > 0L) {
    lgd_q[hi_lgd] <- pmin(
      pmax(1.0 - erfcx_pos_vec(d1[hi_lgd] * INV_SQRT_2) / erfcx_pos_vec(d2[hi_lgd] * INV_SQRT_2), 0.0),
      1.0
    )
  }

  dd_q <- d2
  dd_p <- if (!is.null(drift)) {
    (ln_v_f + (drift - delta - 0.5 * s_star * s_star) * t) / s_sqrt_t
  } else {
    dd_q
  }
  edf_p <- stats::pnorm(dd_p, lower.tail = FALSE)

  list(
    asset_value = v_star,
    asset_vol = s_star,
    dd_q = dd_q,
    dd_p = dd_p,
    edf_p = edf_p,
    credit_spread = credit_spread,
    lgd_q = lgd_q,
    residual_norm = res_norm
  )
}

# ---------------------------------------------------------------------------
# 3. Bharath-Shumway (2008) Naive DD & Iterative KMV Window Solver
# ---------------------------------------------------------------------------

compute_naive_dd <- function(e, se, f, trailing_ret, t) {
  naive_v <- e + f
  naive_sd <- 0.05 + 0.25 * se
  naive_sa <- (e / naive_v) * se + (f / naive_v) * naive_sd
  naive_dd <- (log(naive_v / f) + (trailing_ret - 0.5 * naive_sa * naive_sa) * t) / (naive_sa * sqrt(t))
  list(
    naive_asset_value = naive_v,
    naive_debt_vol = naive_sd,
    naive_asset_vol = naive_sa,
    naive_dd = naive_dd,
    naive_edf = stats::pnorm(naive_dd, lower.tail = FALSE)
  )
}

solve_kmv_window_r <- function(eq, df, rf, py, ppy = 12.0, horizon = 1.0,
                               tol = 1e-12, inner_tol = 1e-13, max_iter = 200L) {
  m <- length(eq)
  n_ret <- m - 1L
  eq_lr <- diff(log(eq))
  sigma_e <- sqrt(ppy * stats::var(eq_lr))
  sigma_a <- max(sigma_e * eq[m] / (eq[m] + df[m]), 1e-6)

  invert_1d <- function(j, sa) {
    lo <- eq[j] * exp(py[j] * horizon)
    hi <- lo + df[j] * exp(-(rf[j] - py[j]) * horizon)
    target <- eq[j]
    df_j <- df[j]
    rf_j <- rf[j]
    py_j <- py[j]

    fn <- function(v) {
      bs_equity_scalar(v, df_j, horizon, rf_j, py_j, sa)$e_val - target
    }

    scale_tol <- inner_tol * max(target, 1.0)
    f_lo <- fn(lo)
    if (abs(f_lo) <= scale_tol) return(lo)
    f_hi <- fn(hi)
    if (abs(f_hi) <= scale_tol) return(hi)
    if (f_lo > 0.0 || f_hi < 0.0) {
      stop(sprintf("KMV bracket failed at j=%d: sigma_a=%.6g, f_lo=%.6g, f_hi=%.6g", j, sa, f_lo, f_hi))
    }
    stats::uniroot(fn, interval = c(lo, hi), tol = inner_tol, maxiter = 200L)$root
  }

  v_path <- numeric(m)
  for (it in seq_len(max_iter)) {
    for (j in seq_len(m)) {
      v_path[j] <- invert_1d(j, sigma_a)
    }
    a_lr <- diff(log(v_path))
    sigma_next <- sqrt(ppy * stats::var(a_lr))
    if (abs(sigma_next - sigma_a) < tol) {
      sigma_a <- sigma_next
      break
    }
    sigma_a <- sigma_next
  }

  for (j in seq_len(m)) {
    v_path[j] <- invert_1d(j, sigma_a)
  }

  v_star <- v_path[m]
  nu_a <- ppy * log(v_path[m] / v_path[1L]) / n_ret
  half_s2 <- 0.5 * sigma_a * sigma_a
  asset_drift <- nu_a + py[m] + half_s2
  s_sqrt_t <- sigma_a * sqrt(horizon)
  ln_vf <- log(v_star / df[m])

  dd_p <- (ln_vf + (asset_drift - py[m] - half_s2) * horizon) / s_sqrt_t
  edf_p <- stats::pnorm(dd_p, lower.tail = FALSE)
  dd_q <- (ln_vf + (rf[m] - py[m] - half_s2) * horizon) / s_sqrt_t
  pd_q <- stats::pnorm(dd_q, lower.tail = FALSE)

  dof <- as.double(n_ret - 1L)
  se_asset_vol <- sigma_a / sqrt(2.0 * dof)
  span_years <- n_ret / ppy
  se_dd <- sqrt(horizon / span_years + (dd_p * dd_p) / (2.0 * dof))

  trailing_ret <- (eq[m] / eq[1L])^(ppy / n_ret) - 1.0
  naive <- compute_naive_dd(eq[m], sigma_e, df[m], trailing_ret, horizon)

  list(
    asset_value = v_star,
    asset_vol = sigma_a,
    asset_drift = asset_drift,
    dd_p = dd_p,
    edf_p = edf_p,
    dd_q = dd_q,
    pd_q = pd_q,
    naive_dd = naive$naive_dd,
    naive_edf = naive$naive_edf,
    se_asset_vol = se_asset_vol,
    se_dd = se_dd
  )
}

# ---------------------------------------------------------------------------
# 4. Black & Cox (1976) First-Passage Barrier Model
# ---------------------------------------------------------------------------

first_passage_prob <- function(v0, h0, sigma, t, alpha_drift, gamma) {
  if (v0 <= h0) return(1.0)
  b <- log(v0 / h0)
  s2 <- sigma * sigma
  s_sqrt_t <- sigma * sqrt(t)
  nu <- alpha_drift - gamma - 0.5 * s2
  z1 <- (-b - nu * t) / s_sqrt_t
  z2 <- (-b + nu * t) / s_sqrt_t
  t1 <- stats::pnorm(z1)
  if (z2 < 0.0) {
    arg <- -((b + nu * t)^2) / (2.0 * s2 * t)
    t2 <- if (arg < -745.0) 0.0 else 0.5 * exp(arg) * erfcx_pos_scalar(-z2 * INV_SQRT_2)
  } else {
    t2 <- exp_times_norm_cdf(-2.0 * (nu / s2) * b, z2)
  }
  min(max(t1 + t2, 0.0), 1.0)
}

combined_default_prob <- function(v0, f, k, gamma, sigma, t, alpha_drift) {
  h0 <- k * exp(-gamma * t)
  if (v0 <= h0) return(1.0)
  b <- log(v0 / h0)
  y <- max(log(f / k), 0.0)
  s2 <- sigma * sigma
  s_sqrt_t <- sigma * sqrt(t)
  nu <- alpha_drift - gamma - 0.5 * s2
  z1 <- (y - b - nu * t) / s_sqrt_t
  z2 <- (-b - y + nu * t) / s_sqrt_t
  t1 <- stats::pnorm(z1)
  if (z2 < 0.0) {
    arg <- -((b - y + nu * t)^2 + 4.0 * b * y) / (2.0 * s2 * t)
    t2 <- if (arg < -745.0) 0.0 else 0.5 * exp(arg) * erfcx_pos_scalar(-z2 * INV_SQRT_2)
  } else {
    t2 <- exp_times_norm_cdf(-2.0 * (nu / s2) * b, z2)
  }
  min(max(t1 + t2, 0.0), 1.0)
}

price_black_cox_scalar <- function(v0, sigma, f, k, gamma, t, r, delta, alpha, asset_drift = NA_real_) {
  h0 <- k * exp(-gamma * t)
  if (v0 <= h0) {
    rec <- (1.0 - alpha) * v0
    y_bc <- if (rec > 0.0) -log(rec / f) / t else Inf
    return(list(
      bc_initial_barrier = h0,
      bc_barrier_breached = TRUE,
      bc_equity_value = 0.0,
      bc_debt_value = rec,
      bc_debt_survival_pv = 0.0,
      bc_debt_maturity_recovery_pv = 0.0,
      bc_debt_early_rebate_pv = rec,
      bc_credit_spread = y_bc - r,
      bc_pd_hit_q = 1.0,
      bc_pd_total_q = 1.0,
      bc_pd_hit_p = 1.0,
      bc_pd_total_p = 1.0,
      bc_equity_delta = 0.0
    ))
  }

  b <- log(v0 / h0)
  y <- max(log(f / k), 0.0)
  s2 <- sigma * sigma
  s_sqrt_t <- sigma * sqrt(t)
  disc_d <- exp(-delta * t)
  disc_r <- exp(-r * t)
  alpha_q <- r - delta
  nu_q <- alpha_q - gamma - 0.5 * s2
  theta_q <- nu_q / s2
  lam <- theta_q + 1.0

  h1 <- (b - y + (nu_q + s2) * t) / s_sqrt_t
  h2 <- h1 - s_sqrt_t
  h3 <- (-b - y + (nu_q + s2) * t) / s_sqrt_t
  h4 <- h3 - s_sqrt_t
  k1 <- (b + (nu_q + s2) * t) / s_sqrt_t
  k3 <- (-b + (nu_q + s2) * t) / s_sqrt_t

  phi_h1 <- stats::pnorm(h1)
  phi_h2 <- stats::pnorm(h2)
  cross_by <- 2.0 * b * y / (s2 * t)
  if (h3 < 0.0) {
    cs <- -0.5 * h1 * h1 - cross_by
    refl_h3 <- if (cs < -745.0) 0.0 else 0.5 * exp(cs) * erfcx_pos_scalar(-h3 * INV_SQRT_2)
  } else {
    refl_h3 <- exp_times_norm_cdf(-2.0 * lam * b, h3)
  }
  if (h4 < 0.0) {
    cs <- -0.5 * h2 * h2 - cross_by
    refl_h4 <- if (cs < -745.0) 0.0 else 0.5 * exp(cs) * erfcx_pos_scalar(-h4 * INV_SQRT_2)
  } else {
    refl_h4 <- exp_times_norm_cdf(-2.0 * theta_q * b, h4)
  }

  eq_val <- max(0.0, v0 * disc_d * (phi_h1 - refl_h3) - f * disc_r * (phi_h2 - refl_h4))
  d1_pv <- max(0.0, f * disc_r * (phi_h2 - refl_h4))

  if (k < f) {
    phi_k1 <- stats::pnorm(k1)
    if (k3 < 0.0) {
      cs <- -0.5 * k1 * k1
      refl_k3 <- if (cs < -745.0) 0.0 else 0.5 * exp(cs) * erfcx_pos_scalar(-k3 * INV_SQRT_2)
    } else {
      refl_k3 <- exp_times_norm_cdf(-2.0 * lam * b, k3)
    }
    d2_pv <- (1.0 - alpha) * v0 * disc_d * max(0.0, phi_k1 - refl_k3 - phi_h1 + refl_h3)
  } else {
    d2_pv <- 0.0
  }

  rho <- r - gamma
  kappa <- sqrt(max(0.0, nu_q * nu_q + 2.0 * rho * s2))
  z_m <- (-b - kappa * t) / s_sqrt_t
  z_p <- (-b + kappa * t) / s_sqrt_t
  cs_exp <- -((b + nu_q * t)^2) / (2.0 * s2 * t) - rho * t
  if (z_m < 0.0) {
    tm <- if (cs_exp < -745.0) 0.0 else 0.5 * exp(cs_exp) * erfcx_pos_scalar(-z_m * INV_SQRT_2)
  } else {
    tm <- exp_times_norm_cdf(-((nu_q - kappa) / s2) * b, z_m)
  }
  if (z_p < 0.0) {
    tp <- if (cs_exp < -745.0) 0.0 else 0.5 * exp(cs_exp) * erfcx_pos_scalar(-z_p * INV_SQRT_2)
  } else {
    tp <- exp_times_norm_cdf(-((nu_q + kappa) / s2) * b, z_p)
  }
  d3_pv <- max(0.0, (1.0 - alpha) * h0 * (tm + tp))

  debt_val <- d1_pv + d2_pv + d3_pv
  y_bc <- if (debt_val > 0.0) -log(debt_val / f) / t else Inf
  sp_bc <- y_bc - r

  pd_hit_q <- first_passage_prob(v0, h0, sigma, t, alpha_q, gamma)
  pd_tot_q <- combined_default_prob(v0, f, k, gamma, sigma, t, alpha_q)
  if (!is.na(asset_drift)) {
    alpha_p <- asset_drift - delta
    pd_hit_p <- first_passage_prob(v0, h0, sigma, t, alpha_p, gamma)
    pd_tot_p <- combined_default_prob(v0, f, k, gamma, sigma, t, alpha_p)
  } else {
    pd_hit_p <- pd_hit_q
    pd_tot_p <- pd_tot_q
  }

  eq_delta <- disc_d * (phi_h1 + (2.0 * lam - 1.0) * refl_h3) -
    2.0 * theta_q * (f * disc_r / v0) * refl_h4
  if (k > f) {
    eq_delta <- eq_delta + 2.0 * (k - f) * disc_r * stats::dnorm(h2) / (v0 * s_sqrt_t)
  }

  list(
    bc_initial_barrier = h0,
    bc_barrier_breached = FALSE,
    bc_equity_value = eq_val,
    bc_debt_value = debt_val,
    bc_debt_survival_pv = d1_pv,
    bc_debt_maturity_recovery_pv = d2_pv,
    bc_debt_early_rebate_pv = d3_pv,
    bc_credit_spread = sp_bc,
    bc_pd_hit_q = pd_hit_q,
    bc_pd_total_q = pd_tot_q,
    bc_pd_hit_p = pd_hit_p,
    bc_pd_total_p = pd_tot_p,
    bc_equity_delta = eq_delta
  )
}

# ---------------------------------------------------------------------------
# 5. Leland (1994) Perpetual & Leland-Toft (1996) Rollover Debt
# ---------------------------------------------------------------------------

char_exponents <- function(r, delta, sigma) {
  s2 <- sigma * sigma
  a <- (r - delta - 0.5 * s2) / s2
  two_r_s2 <- 2.0 * r / s2
  z <- sqrt(a * a + two_r_s2)
  x <- if (a >= 0.0) a + z else two_r_s2 / (z - a)
  list(a = a, z = z, x = x)
}

price_leland_scalar <- function(v, sigma, r, delta, coupon, tau, alpha) {
  ce <- char_exponents(r, delta, sigma)
  x <- ce$x
  vb <- (x / (1.0 + x)) * ((1.0 - tau) * coupon / r)
  p_b <- exp(-x * log(v / vb))
  debt_val <- (coupon / r) * (1.0 - p_b) + (1.0 - alpha) * vb * p_b
  tb <- (tau * coupon / r) * (1.0 - p_b)
  bc <- alpha * vb * p_b
  firm_val <- v + tb - bc
  eq_val <- firm_val - debt_val
  lev <- debt_val / firm_val
  spread <- coupon / debt_val - r
  list(
    leland_exponent_x = x,
    leland_default_boundary = vb,
    leland_debt_value = debt_val,
    leland_equity_value = eq_val,
    leland_tax_benefit = tb,
    leland_bankruptcy_cost_pv = bc,
    leland_firm_value = firm_val,
    leland_leverage = lev,
    leland_credit_spread = spread
  )
}

optimize_leland_scalar <- function(v, sigma, r, delta, tau, alpha) {
  if (tau == 0.0) {
    return(list(leland_opt_coupon = 0.0, leland_opt_leverage = 0.0, leland_opt_boundary = 0.0))
  }
  ce <- char_exponents(r, delta, sigma)
  x <- ce$x
  h <- (1.0 + x + alpha * x * (1.0 - tau) / tau)^(-1.0 / x)
  c_star <- v * (r * (1.0 + x) / (x * (1.0 - tau))) * h
  lv <- price_leland_scalar(v, sigma, r, delta, c_star, tau, alpha)
  list(
    leland_opt_coupon = c_star,
    leland_opt_leverage = lv$leland_leverage,
    leland_opt_boundary = lv$leland_default_boundary
  )
}

price_leland_toft_scalar <- function(v, sigma, r, delta, coupon, principal, t, tau, alpha) {
  ce <- char_exponents(r, delta, sigma)
  a <- ce$a
  z <- ce$z
  x <- ce$x
  s2 <- sigma * sigma
  s_sqrt_t <- sigma * sqrt(t)
  rt <- r * t
  exp_neg_rt <- exp(-rt)
  zs <- z * s_sqrt_t
  a_s <- a * s_sqrt_t
  erf_zs <- erf_scalar(zs * INV_SQRT_2)
  erf_as <- erf_scalar(a_s * INV_SQRT_2)

  a0 <- (-a * expm1(-rt) + z * erf_zs - a * exp_neg_rt * erf_as) / rt
  b0 <- a + (z + 1.0 / (z * s2 * t)) * erf_zs + 2.0 * stats::dnorm(zs) / s_sqrt_t

  num <- (coupon / r) * (b0 - a0 - x * tau) + principal * a0
  den <- 1.0 + x * alpha + (1.0 - alpha) * b0
  vb <- num / den

  b <- log(v / vb)
  h1 <- (-b - a * s2 * t) / s_sqrt_t
  h2 <- (-b + a * s2 * t) / s_sqrt_t
  q1 <- (-b - z * s2 * t) / s_sqrt_t
  q2 <- (-b + z * s2 * t) / s_sqrt_t

  f_t1 <- stats::pnorm(h1)
  cs_base <- -((b + a * s2 * t)^2) / (2.0 * s2 * t)
  if (h2 < 0.0) {
    f_t2 <- if (cs_base < -745.0) 0.0 else 0.5 * exp(cs_base) * erfcx_pos_scalar(-h2 * INV_SQRT_2)
  } else {
    f_t2 <- exp_times_norm_cdf(-2.0 * a * b, h2)
  }
  f_t <- min(max(f_t1 + f_t2, 0.0), 1.0)

  g_cs <- cs_base - rt
  if (q1 < 0.0) {
    g1 <- if (g_cs < -745.0) 0.0 else 0.5 * exp(g_cs) * erfcx_pos_scalar(-q1 * INV_SQRT_2)
  } else {
    g1 <- exp_times_norm_cdf((-a + z) * b, q1)
  }
  if (q2 < 0.0) {
    g2 <- if (g_cs < -745.0) 0.0 else 0.5 * exp(g_cs) * erfcx_pos_scalar(-q2 * INV_SQRT_2)
  } else {
    g2 <- exp_times_norm_cdf((-a - z) * b, q2)
  }
  g_t <- min(max(g1 + g2, 0.0), 1.0)

  i_t <- max(0.0, (g_t - exp_neg_rt * f_t) / rt)
  j_t <- min(max((-g1 * q1 + g2 * q2) / (z * s_sqrt_t), 0.0), 1.0)

  new_issue <- (coupon / r) + exp_neg_rt * (principal - coupon / r) * (1.0 - f_t) +
    ((1.0 - alpha) * vb - coupon / r) * g_t
  disc_avg <- -expm1(-rt) / rt
  debt_val <- (coupon / r) + (principal - coupon / r) * (disc_avg - i_t) +
    ((1.0 - alpha) * vb - coupon / r) * j_t

  p_b <- exp(-x * b)
  tb <- (tau * coupon / r) * (1.0 - p_b)
  bc <- alpha * vb * p_b
  firm_val <- v + tb - bc
  eq_val <- firm_val - debt_val
  lev <- debt_val / firm_val

  bond_gap <- function(y) {
    yt <- y * t
    if (abs(yt) < 1e-6) {
      phi <- t * (1.0 - 0.5 * yt + yt * yt / 6.0 - yt^3 / 24.0 + yt^4 / 120.0)
    } else {
      phi <- -expm1(-yt) / y
    }
    coupon * phi + principal * exp(-yt) - new_issue
  }

  lo_floor <- -650.0 / t
  lo_step <- min(0.5 / t, 1.0)
  lo <- max(r - lo_step, lo_floor)
  hi <- max(coupon / new_issue + 1.0, r + 1.0)
  while (bond_gap(lo) < 0.0 && lo > lo_floor) lo <- max(lo - max(lo_step, 0.5 * abs(lo)), lo_floor)
  while (bond_gap(hi) > 0.0) hi <- hi * 2.0
  debt_yield <- stats::uniroot(bond_gap, interval = c(lo, hi), tol = 1e-14, maxiter = 200L)$root

  list(
    leland_toft_default_boundary = vb,
    leland_toft_first_passage_q = f_t,
    leland_toft_discounted_hitting_q = g_t,
    leland_toft_debt_value = debt_val,
    leland_toft_equity_value = eq_val,
    leland_toft_firm_value = firm_val,
    leland_toft_leverage = lev,
    leland_toft_debt_yield = debt_yield,
    leland_toft_credit_spread = debt_yield - r
  )
}

# ---------------------------------------------------------------------------
# 6. Parity & Scale Benchmark Drivers
# ---------------------------------------------------------------------------

run_parity_oracle <- function(parity_csv, kmv_window = 12L) {
  t0 <- proc.time()[["elapsed"]]
  df <- read_table_fast(parity_csv)
  n <- nrow(df)

  asset_value <- numeric(n)
  asset_vol <- numeric(n)
  dd_q <- numeric(n)
  dd_p <- numeric(n)
  edf_p <- numeric(n)
  credit_spread <- numeric(n)
  bc_pd_hit_q <- numeric(n)
  bc_pd_total_q <- numeric(n)
  leland_opt_boundary <- numeric(n)
  leland_opt_leverage <- numeric(n)
  max_res <- 0.0

  eq_col <- as.double(df$equity)
  se_col <- as.double(df$equity_vol)
  f_col <- as.double(df$debt_face)
  t_col <- as.double(df$maturity)
  r_col <- as.double(df$risk_free_rate)
  d_col <- as.double(df$payout_yield)
  dr_col <- as.double(df$asset_drift)
  bar_col <- as.double(df$barrier)
  gam_col <- as.double(df$barrier_growth)
  cpn_col <- as.double(df$coupon)
  pri_col <- as.double(df$principal)
  tau_col <- as.double(df$tax_rate)
  alp_col <- as.double(df$bankruptcy_cost)
  tr_col <- as.double(df$trailing_equity_return)

  for (i in seq_len(n)) {
    sol <- solve_merton_scalar(eq_col[i], se_col[i], f_col[i], t_col[i], r_col[i], d_col[i])
    v <- sol$v
    sa <- sol$sigma
    if (sol$res > max_res) max_res <- sol$res

    m_val <- price_merton_scalar(v, sa, f_col[i], t_col[i], r_col[i], d_col[i], dr_col[i])
    compute_naive_dd(eq_col[i], se_col[i], f_col[i], tr_col[i], t_col[i])
    bc <- price_black_cox_scalar(v, sa, f_col[i], bar_col[i], gam_col[i], t_col[i],
                                 r_col[i], d_col[i], alp_col[i], dr_col[i])
    if (r_col[i] > 0.0) {
      price_leland_scalar(v, sa, r_col[i], d_col[i], cpn_col[i], tau_col[i], alp_col[i])
      lel_opt <- optimize_leland_scalar(v, sa, r_col[i], d_col[i], tau_col[i], alp_col[i])
      price_leland_toft_scalar(v, sa, r_col[i], d_col[i], cpn_col[i], pri_col[i],
                               t_col[i], tau_col[i], alp_col[i])
      leland_opt_boundary[i] <- lel_opt$leland_opt_boundary
      leland_opt_leverage[i] <- lel_opt$leland_opt_leverage
    } else {
      leland_opt_boundary[i] <- NA_real_
      leland_opt_leverage[i] <- NA_real_
    }

    asset_value[i] <- m_val$asset_value
    asset_vol[i] <- m_val$asset_vol
    dd_q[i] <- m_val$dd_q
    dd_p[i] <- m_val$dd_p
    edf_p[i] <- m_val$edf_p
    credit_spread[i] <- m_val$credit_spread
    bc_pd_hit_q[i] <- bc$bc_pd_hit_q
    bc_pd_total_q[i] <- bc$bc_pd_total_q
  }

  # Rolling-window KMV oracle matching benchmarks/bench_python.py
  firm_order <- unique(df$firm_id)
  max_len <- max(tabulate(match(df$firm_id, firm_order)))
  kmv_asset_value <- numeric(0)
  kmv_asset_vol <- numeric(0)
  kmv_dd_p <- numeric(0)
  kmv_edf_p <- numeric(0)

  if (max_len >= 3L) {
    eff_win <- max(3L, min(kmv_window, max_len))
    n_kmv_est <- sum(pmax(0L, tabulate(match(df$firm_id, firm_order)) - eff_win + 1L))
    kmv_asset_value <- numeric(n_kmv_est)
    kmv_asset_vol <- numeric(n_kmv_est)
    kmv_dd_p <- numeric(n_kmv_est)
    kmv_edf_p <- numeric(n_kmv_est)
    ptr <- 0L
    has_df <- "debt_face" %in% names(df)
    for (fid in firm_order) {
      idx <- which(df$firm_id == fid)
      n_obs <- length(idx)
      if (n_obs < eff_win) next
      eq_arr <- eq_col[idx]
      f_arr <- if (has_df) f_col[idx] else as.double(df$short_term_debt[idx]) + 0.5 * as.double(df$long_term_debt[idx])
      r_arr <- r_col[idx]
      d_arr <- d_col[idx]
      for (end_i in seq.int(eff_win, n_obs)) {
        start_i <- end_i - eff_win + 1L
        k_res <- solve_kmv_window_r(
          eq_arr[start_i:end_i],
          f_arr[start_i:end_i],
          r_arr[start_i:end_i],
          d_arr[start_i:end_i],
          ppy = 12.0,
          horizon = 1.0
        )
        ptr <- ptr + 1L
        kmv_asset_value[ptr] <- k_res$asset_value
        kmv_asset_vol[ptr] <- k_res$asset_vol
        kmv_dd_p[ptr] <- k_res$dd_p
        kmv_edf_p[ptr] <- k_res$edf_p
      }
    }
    if (ptr < n_kmv_est) {
      keep <- seq_len(ptr)
      kmv_asset_value <- kmv_asset_value[keep]
      kmv_asset_vol <- kmv_asset_vol[keep]
      kmv_dd_p <- kmv_dd_p[keep]
      kmv_edf_p <- kmv_edf_p[keep]
    }
  }

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  # Exact same 10 keys as benchmarks/python_results.json["parity"]["summary"]
  parity_metrics <- c(
    mean_asset_value = mean(asset_value),
    mean_asset_vol = mean(asset_vol),
    mean_dd_q = mean(dd_q),
    mean_dd_p = mean(dd_p),
    mean_edf_p = mean(edf_p),
    mean_credit_spread = mean(credit_spread),
    mean_black_cox_pd_hit_q = mean(bc_pd_hit_q),
    mean_black_cox_pd_total_q = mean(bc_pd_total_q),
    mean_leland_vb_opt = mean(leland_opt_boundary, na.rm = TRUE),
    mean_leland_optimal_leverage = mean(leland_opt_leverage, na.rm = TRUE)
  )

  kmv_summary <- if (length(kmv_asset_value) > 0L) {
    c(
      mean_asset_value = mean(kmv_asset_value),
      mean_asset_vol = mean(kmv_asset_vol),
      mean_dd_p = mean(kmv_dd_p),
      mean_edf_p = mean(kmv_edf_p)
    )
  } else {
    numeric(0)
  }

  list(
    parity_metrics = parity_metrics,
    parity_ms = elapsed_ms,
    max_residual = max_res,
    kmv_n_rows = length(kmv_asset_value),
    kmv_summary = kmv_summary
  )
}

summarize_scale_output <- function(out, f) {
  tot_f <- sum(f)
  c(
    mean_asset_value = mean(out$asset_value),
    median_asset_value = stats::median(out$asset_value),
    mean_asset_vol = mean(out$asset_vol),
    median_asset_vol = stats::median(out$asset_vol),
    mean_dd_q = mean(out$dd_q),
    mean_dd_p = mean(out$dd_p),
    median_dd_p = stats::median(out$dd_p),
    mean_edf_p = mean(out$edf_p),
    debt_weighted_edf = sum(f * out$edf_p) / tot_f,
    mean_credit_spread_bps = mean(out$credit_spread) * 10000.0,
    debt_weighted_spread_bps = (sum(f * out$credit_spread) / tot_f) * 10000.0,
    mean_lgd_q = mean(out$lgd_q),
    debt_at_risk_dd_share = sum(f[out$dd_p < 1.0]) / tot_f,
    max_newton_residual = max(out$residual_norm)
  )
}

run_scale_benchmark <- function(scale_csv, max_runs = 3L, single_run_cap_ms = 15000.0, total_cap_ms = 50000.0) {
  scale_cols <- c(
    "equity",
    "equity_vol",
    "short_term_debt",
    "long_term_debt",
    "risk_free_rate",
    "payout_yield",
    "maturity",
    "asset_drift"
  )

  e2e_runs <- numeric(0)
  io_runs <- numeric(0)
  compute_runs <- numeric(0)
  last_out <- NULL
  last_f <- NULL
  n_rows <- 0L
  total_ms <- 0.0

  for (r_idx in seq_len(max_runs)) {
    t_start <- proc.time()[["elapsed"]]
    df <- read_table_fast(scale_csv, cols = scale_cols)
    eq <- as.double(df$equity)
    eqv <- as.double(df$equity_vol)
    f <- as.double(df$short_term_debt) + 0.5 * as.double(df$long_term_debt)
    rf <- as.double(df$risk_free_rate)
    dlt <- as.double(df$payout_yield)
    t_mat <- as.double(df$maturity)
    drift <- as.double(df$asset_drift)
    io_ms <- (proc.time()[["elapsed"]] - t_start) * 1000.0

    t_comp <- proc.time()[["elapsed"]]
    out <- solve_merton_vec(eq, eqv, f, t_mat, rf, dlt, drift = drift, tol = 1e-13, max_iter = 64L)
    comp_ms <- (proc.time()[["elapsed"]] - t_comp) * 1000.0
    e2e_ms <- (proc.time()[["elapsed"]] - t_start) * 1000.0

    n_rows <- length(eq)
    io_runs <- c(io_runs, io_ms)
    compute_runs <- c(compute_runs, comp_ms)
    e2e_runs <- c(e2e_runs, e2e_ms)
    last_out <- out
    last_f <- f
    total_ms <- total_ms + e2e_ms

    # Safety cap: keep 1 run if a single run exceeds 15s, or stop before 50s total
    if (r_idx == 1L && e2e_ms > single_run_cap_ms) break
    if (total_ms > total_cap_ms) break
  }

  list(
    scale_n = n_rows,
    scale_runs_ms = e2e_runs,
    scale_ms_median = stats::median(e2e_runs),
    scale_io_ms_median = stats::median(io_runs),
    scale_compute_ms_median = stats::median(compute_runs),
    scale_metrics = summarize_scale_output(last_out, last_f)
  )
}

# ---------------------------------------------------------------------------
# 7. Zero-Dependency Base R JSON Writer
# ---------------------------------------------------------------------------

json_escape <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  s
}

json_num <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  val <- as.double(x)
  if (val == 0.0) return("0.0")
  sprintf("%.17g", val)
}

json_named_num_obj <- function(vec, indent = "  ") {
  if (length(vec) == 0L) return("{}")
  nms <- names(vec)
  entries <- character(length(vec))
  for (i in seq_along(vec)) {
    entries[i] <- sprintf("%s  \"%s\": %s", indent, json_escape(nms[i]), json_num(vec[[i]]))
  }
  paste0("{\n", paste(entries, collapse = ",\n"), "\n", indent, "}")
}

json_num_array <- function(vec) {
  if (length(vec) == 0L) return("[]")
  vals <- vapply(vec, json_num, character(1L))
  paste0("[", paste(vals, collapse = ", "), "]")
}

write_results_json <- function(path, parity_res, scale_res) {
  lines <- c(
    "{",
    "  \"engine\": \"R\",",
    sprintf("  \"r_version\": \"%s\",", json_escape(R.version.string)),
    sprintf("  \"parity_metrics\": %s,", json_named_num_obj(parity_res$parity_metrics, "  ")),
    sprintf("  \"parity_ms\": %s,", json_num(parity_res$parity_ms)),
    sprintf("  \"scale_ms_median\": %s,", json_num(scale_res$scale_ms_median)),
    sprintf("  \"scale_runs_ms\": %s,", json_num_array(scale_res$scale_runs_ms)),
    sprintf("  \"scale_n\": %d,", as.integer(scale_res$scale_n)),
    sprintf("  \"scale_io_ms_median\": %s,", json_num(scale_res$scale_io_ms_median)),
    sprintf("  \"scale_compute_ms_median\": %s,", json_num(scale_res$scale_compute_ms_median)),
    sprintf("  \"scale_metrics\": %s,", json_named_num_obj(scale_res$scale_metrics, "  ")),
    sprintf("  \"kmv_n_rows\": %d,", as.integer(parity_res$kmv_n_rows)),
    sprintf("  \"kmv_summary\": %s,", json_named_num_obj(parity_res$kmv_summary, "  ")),
    sprintf("  \"max_residual\": %s", json_num(parity_res$max_residual)),
    "}"
  )
  out_dir <- dirname(path)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
  writeLines(lines, con = path, useBytes = TRUE)
}

# ---------------------------------------------------------------------------
# 8. Main Execution (paths relative to repo root)
# ---------------------------------------------------------------------------

main <- function() {
  bench_dir <- if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    "benchmarks"
  } else if (file.exists(file.path("data", "parity.csv"))) {
    "."
  } else {
    "benchmarks"
  }
  parity_csv <- file.path(bench_dir, "data", "parity.csv")
  scale_csv  <- file.path(bench_dir, "data", "scale.csv")
  output_json <- file.path(bench_dir, "r_results.json")

  if (!file.exists(parity_csv)) {
    stop(sprintf("Missing parity dataset: %s (run from repo root or benchmarks/)", parity_csv))
  }
  if (!file.exists(scale_csv)) {
    stop(sprintf("Missing scale dataset: %s (run from repo root or benchmarks/)", scale_csv))
  }

  parity_res <- run_parity_oracle(parity_csv, kmv_window = 12L)
  scale_res  <- run_scale_benchmark(scale_csv, max_runs = 3L, single_run_cap_ms = 15000.0, total_cap_ms = 50000.0)
  write_results_json(output_json, parity_res, scale_res)

  cat(sprintf(
    "R benchmark complete (%s): parity_ms=%.2f (max_res=%.2e), scale_n=%d, scale_ms_median=%.2f (%d runs), wrote %s\n",
    R.version.string,
    parity_res$parity_ms,
    parity_res$max_residual,
    scale_res$scale_n,
    scale_res$scale_ms_median,
    length(scale_res$scale_runs_ms),
    output_json
  ))
}

main()
