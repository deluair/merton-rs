//! IEEE-754 `f64` special functions, compensated summation, online moments,
//! statistical distributions, Gauss–Legendre quadrature, and bracketed 1D
//! root-finding / optimization primitives.
//!
//! See `docs/MATH_SPEC.md`, Section 1.2 for exact rational approximation tolerances
//! and overflow-free reflection-principle identities.

use crate::error::{
    require_finite, require_positive, require_probability_open, MertonError, Result,
};

/// Constant `1 / sqrt(2 * pi)` in IEEE-754 `f64`.
pub const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Constant `1 / sqrt(2)` in IEEE-754 `f64`.
pub const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Constant `1 / sqrt(pi)` in IEEE-754 `f64`.
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// Variance denominator convention for sample vs. maximum-likelihood estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarianceKind {
    /// Unbiased sample variance with Bessel correction (`n - 1` degrees of freedom).
    Sample,
    /// Gaussian maximum-likelihood variance (`n` denominator).
    Mle,
}

/// Kahan–Babuška–Neumaier compensated floating-point accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KahanSum {
    sum: f64,
    comp: f64,
}

impl KahanSum {
    /// Creates a zero-initialized compensated accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Incorporates a single value using Neumaier's improved Kahan step.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Merges another compensated accumulator deterministically.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.comp);
    }

    /// Returns the compensated total.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Online mean and variance accumulator via Welford's single-pass algorithm.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty Welford accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Updates the running mean and sum of squared deviations with `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Returns the number of observations pushed.
    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the sample mean, or `Err` if no observations have been pushed or non-finite values were pushed.
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(MertonError::InvalidInput {
                name: "welford",
                reason: "cannot compute mean of empty series".to_string(),
            });
        }
        require_finite("welford.mean", self.mean)
    }

    /// Returns the variance under the specified [`VarianceKind`] degrees-of-freedom rule.
    pub fn variance(&self, kind: VarianceKind) -> Result<f64> {
        let min_n = match kind {
            VarianceKind::Sample => 2,
            VarianceKind::Mle => 1,
        };
        if self.count < min_n {
            return Err(MertonError::InvalidInput {
                name: "welford",
                reason: format!("need at least {min_n} observations, got {}", self.count),
            });
        }
        require_finite("welford.mean", self.mean)?;
        require_finite("welford.m2", self.m2)?;
        let denom = match kind {
            VarianceKind::Sample => (self.count - 1) as f64,
            VarianceKind::Mle => self.count as f64,
        };
        Ok((self.m2 / denom).max(0.0))
    }

    /// Returns the standard deviation under the specified [`VarianceKind`].
    pub fn std_dev(&self, kind: VarianceKind) -> Result<f64> {
        Ok(self.variance(kind)?.sqrt())
    }
}

/// Configuration for 1D bracketed root-finding routines (Brent's method).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootConfig {
    /// Absolute tolerance on the root location.
    pub abs_tol: f64,
    /// Relative tolerance on the root location.
    pub rel_tol: f64,
    /// Function-value tolerance `|f(x)| <= fn_tol`.
    pub fn_tol: f64,
    /// Maximum number of iterations.
    pub max_iter: usize,
}

impl Default for RootConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-13,
            rel_tol: 1e-13,
            fn_tol: 1e-13,
            max_iter: 128,
        }
    }
}

/// Result returned by 1D root-finding solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult {
    /// Converged root value `x*`.
    pub root: f64,
    /// Residual `f(x*)`.
    pub residual: f64,
    /// Number of iterations performed.
    pub iterations: usize,
}

/// Configuration for 1D scalar maximization routines (golden-section / Brent's method).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptConfig {
    /// Tolerance on the maximizer location.
    pub tol: f64,
    /// Maximum number of iterations.
    pub max_iter: usize,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iter: 128,
        }
    }
}

/// Result returned by 1D scalar maximization routines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptResult {
    /// Maximizer location `x*`.
    pub argmax: f64,
    /// Objective value `f(x*)`.
    pub value: f64,
    /// Number of iterations performed.
    pub iterations: usize,
}

/// Standard normal probability density function `phi(x) = exp(-x^2 / 2) / sqrt(2 * pi)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

// ============================================================================
// Cody (1969) Rational Chebyshev Approximations for erf, erfc, erfcx
// Reference: W. J. Cody, Math. Comp. 23(107), 631-637 (1969), SPECFUN CALERF.
// Relative error < 2e-15 across the entire IEEE-754 f64 domain.
// ============================================================================

const CODY_THRESH: f64 = 0.46875;

// Region 1: |x| <= 0.46875 (erf)
#[allow(clippy::excessive_precision)]
const CODY_A: [f64; 5] = [
    3.161_123_743_870_565_6e00,
    1.138_641_541_510_501_6e02,
    3.774_852_376_853_020_2e02,
    3.209_377_589_138_469_5e03,
    1.857_777_061_846_031_5e-01,
];
#[allow(clippy::excessive_precision)]
const CODY_B: [f64; 4] = [
    2.360_129_095_234_412_1e01,
    2.440_246_379_344_441_7e02,
    1.282_616_526_077_372_3e03,
    2.844_236_833_439_170_6e03,
];

// Region 2: 0.46875 < |x| <= 4.0 (erfcx)
#[allow(clippy::excessive_precision)]
const CODY_C: [f64; 9] = [
    5.641_884_969_886_700_9e-01,
    8.883_149_794_388_375_9e00,
    6.611_919_063_714_162_9e01,
    2.986_351_381_974_001_3e02,
    8.819_522_212_417_690_9e02,
    1.712_047_612_634_070_6e03,
    2.051_078_377_826_071_5e03,
    1.230_339_354_797_997_3e03,
    2.153_115_354_744_038_5e-08,
];
#[allow(clippy::excessive_precision)]
const CODY_D: [f64; 8] = [
    1.574_492_611_070_983_5e01,
    1.176_939_508_913_124_9e02,
    5.371_811_018_620_098_6e02,
    1.621_389_574_566_690_2e03,
    3.290_799_235_733_459_6e03,
    4.362_619_090_143_247_2e03,
    3.439_367_674_143_721_6e03,
    1.230_339_354_803_749_4e03,
];

// Region 3: |x| > 4.0 (erfcx)
#[allow(clippy::excessive_precision)]
const CODY_P: [f64; 6] = [
    3.053_266_349_612_323_4e-01,
    3.603_448_999_498_044_4e-01,
    1.257_817_261_112_292_5e-01,
    1.608_378_514_874_227_7e-02,
    6.587_491_615_298_378_0e-04,
    1.631_538_713_730_209_8e-02,
];
#[allow(clippy::excessive_precision)]
const CODY_Q: [f64; 5] = [
    2.568_520_192_289_822_4e00,
    1.872_952_849_923_460_5e00,
    5.279_051_029_514_284_1e-01,
    6.051_834_131_244_131_9e-02,
    2.335_204_976_268_691_9e-03,
];

/// Internal CALERF evaluator: `mode = 0` for `erf`, `1` for `erfc`, `2` for `erfcx`.
#[inline]
fn calerf(x: f64, mode: u8) -> f64 {
    let y = x.abs();
    let mut result;

    if y <= CODY_THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let xnum = (((CODY_A[4] * ysq + CODY_A[0]) * ysq + CODY_A[1]) * ysq + CODY_A[2]) * ysq;
        let xden = (((ysq + CODY_B[0]) * ysq + CODY_B[1]) * ysq + CODY_B[2]) * ysq;
        result = x * (xnum + CODY_A[3]) / (xden + CODY_B[3]);
        if mode != 0 {
            result = 1.0 - result;
        }
        if mode == 2 {
            result *= (y * y).exp();
        }
        return result;
    } else if y <= 4.0 {
        let xnum = (((((((CODY_C[8] * y + CODY_C[0]) * y + CODY_C[1]) * y + CODY_C[2]) * y
            + CODY_C[3])
            * y
            + CODY_C[4])
            * y
            + CODY_C[5])
            * y
            + CODY_C[6])
            * y;
        let xden = (((((((y + CODY_D[0]) * y + CODY_D[1]) * y + CODY_D[2]) * y + CODY_D[3]) * y
            + CODY_D[4])
            * y
            + CODY_D[5])
            * y
            + CODY_D[6])
            * y;
        result = (xnum + CODY_C[7]) / (xden + CODY_D[7]);
        if mode != 2 {
            // Single exp(-y^2) for |y| <= 4.0 preserves ~15 digits (rel err < 2e-15) while
            // avoiding trunc + div + second exp() on the hot domain |d| <= 5.66.
            result *= (-y * y).exp();
        }
    } else if mode != 2 && y >= 27.3 {
        result = 0.0;
    } else if y >= 1.0e154 {
        result = INV_SQRT_PI / y;
    } else {
        let ysq = 1.0 / (y * y);
        let xnum = ((((CODY_P[5] * ysq + CODY_P[0]) * ysq + CODY_P[1]) * ysq + CODY_P[2]) * ysq
            + CODY_P[3])
            * ysq;
        let xden =
            ((((ysq + CODY_Q[0]) * ysq + CODY_Q[1]) * ysq + CODY_Q[2]) * ysq + CODY_Q[3]) * ysq;
        result = ysq * (xnum + CODY_P[4]) / (xden + CODY_Q[4]);
        result = (INV_SQRT_PI - result) / y;
        if mode != 2 {
            let ysq_hi = (y * 16.0).trunc() / 16.0;
            let del = (y - ysq_hi) * (y + ysq_hi);
            result *= (-ysq_hi * ysq_hi).exp() * (-del).exp();
        }
    }

    match mode {
        0 => {
            // erf(x) = sign(x) * (1 - erfc(|x|))
            let val = (0.5 - result) + 0.5;
            if x < 0.0 {
                -val
            } else {
                val
            }
        }
        1 => {
            // erfc(-y) = 2 - erfc(y)
            if x < 0.0 {
                2.0 - result
            } else {
                result
            }
        }
        _ => {
            // erfcx(-y) = 2 * exp(y^2) - erfcx(y); overflow occurs at sqrt(ln(f64::MAX / 2)) ~= 26.6287357
            if x < 0.0 {
                if y >= 26.62873 {
                    f64::INFINITY
                } else {
                    let ysq_hi = (y * 16.0).trunc() / 16.0;
                    let del = (y - ysq_hi) * (y + ysq_hi);
                    2.0 * (ysq_hi * ysq_hi).exp() * del.exp() - result
                }
            } else {
                result
            }
        }
    }
}

/// Fast crate-internal `erf(x)` for pre-validated finite `x`.
#[inline(always)]
pub(crate) fn erf_fast(x: f64) -> f64 {
    calerf(x, 0)
}

/// Fast crate-internal `Phi(x)` for pre-validated finite `x`.
#[inline(always)]
pub(crate) fn norm_cdf_fast(x: f64) -> f64 {
    0.5 * calerf(-x * INV_SQRT_2, 1)
}

/// Fast crate-internal `1 - Phi(x) = Phi(-x)` for pre-validated finite `x`.
#[inline(always)]
pub(crate) fn norm_sf_fast(x: f64) -> f64 {
    0.5 * calerf(x * INV_SQRT_2, 1)
}

/// Fused crate-internal evaluator returning `(Phi(x), Phi(-x), exp(-0.5 * x^2), erfcx(|x| / sqrt(2)))`
/// for pre-validated finite `x` in a single Cody (1969) rational pass.
///
/// Reuses `exp(-0.5 * x^2)` for `norm_pdf(x) = INV_SQRT_2PI * exp(-0.5 * x^2)` and reuses
/// `erfcx(|x| / sqrt(2))` for cancellation-free credit spreads and LGD without recomputing `calerf`.
#[inline(always)]
pub(crate) fn norm_cdf_sf_ext_fast(x: f64) -> (f64, f64, f64, f64) {
    let u = x * INV_SQRT_2;
    let y = u.abs();
    let (half_erfc_y, exp_neg_y2, ex) = if y <= CODY_THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let xnum = (((CODY_A[4] * ysq + CODY_A[0]) * ysq + CODY_A[1]) * ysq + CODY_A[2]) * ysq;
        let xden = (((ysq + CODY_B[0]) * ysq + CODY_B[1]) * ysq + CODY_B[2]) * ysq;
        let erf_y = y * (xnum + CODY_A[3]) / (xden + CODY_B[3]);
        let erfc_y = 1.0 - erf_y;
        let e = (-y * y).exp();
        (0.5 * erfc_y, e, erfc_y / e)
    } else if y <= 4.0 {
        let xnum = (((((((CODY_C[8] * y + CODY_C[0]) * y + CODY_C[1]) * y + CODY_C[2]) * y
            + CODY_C[3])
            * y
            + CODY_C[4])
            * y
            + CODY_C[5])
            * y
            + CODY_C[6])
            * y;
        let xden = (((((((y + CODY_D[0]) * y + CODY_D[1]) * y + CODY_D[2]) * y + CODY_D[3]) * y
            + CODY_D[4])
            * y
            + CODY_D[5])
            * y
            + CODY_D[6])
            * y;
        let ex_y = (xnum + CODY_C[7]) / (xden + CODY_D[7]);
        let e = (-y * y).exp();
        (0.5 * ex_y * e, e, ex_y)
    } else if y >= 1.0e154 {
        (0.0, 0.0, INV_SQRT_PI / y)
    } else {
        let ysq = 1.0 / (y * y);
        let xnum = ((((CODY_P[5] * ysq + CODY_P[0]) * ysq + CODY_P[1]) * ysq + CODY_P[2]) * ysq
            + CODY_P[3])
            * ysq;
        let xden =
            ((((ysq + CODY_Q[0]) * ysq + CODY_Q[1]) * ysq + CODY_Q[2]) * ysq + CODY_Q[3]) * ysq;
        let frac = ysq * (xnum + CODY_P[4]) / (xden + CODY_Q[4]);
        let ex_y = (INV_SQRT_PI - frac) / y;
        if y >= 27.3 {
            (0.0, 0.0, ex_y)
        } else {
            let ysq_hi = (y * 16.0).trunc() / 16.0;
            let del = (y - ysq_hi) * (y + ysq_hi);
            let e = (-ysq_hi * ysq_hi).exp() * (-del).exp();
            (0.5 * ex_y * e, e, ex_y)
        }
    };

    if x >= 0.0 {
        (1.0 - half_erfc_y, half_erfc_y, exp_neg_y2, ex)
    } else {
        (half_erfc_y, 1.0 - half_erfc_y, exp_neg_y2, ex)
    }
}

/// Fused crate-internal `(Phi(x), Phi(-x))` evaluator for pre-validated finite `x`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn norm_cdf_sf_fast(x: f64) -> (f64, f64) {
    let (cdf, sf, _, _) = norm_cdf_sf_ext_fast(x);
    (cdf, sf)
}

/// Fast crate-internal `erfcx(x)` for pre-validated finite `x`.
#[inline(always)]
pub(crate) fn erfcx_fast(x: f64) -> f64 {
    calerf(x, 2)
}

/// Fast crate-internal `ln Phi(x)` for pre-validated finite `x`.
#[inline]
pub(crate) fn log_norm_cdf_fast(x: f64) -> f64 {
    if x > 3.0 {
        let sf = 0.5 * calerf(x * INV_SQRT_2, 1);
        (-sf).ln_1p()
    } else if x >= -1.0 {
        let cdf = 0.5 * calerf(-x * INV_SQRT_2, 1);
        cdf.ln()
    } else {
        let u = -x * INV_SQRT_2;
        let ex = calerf(u, 2);
        -0.5 * x * x + (0.5 * ex).ln()
    }
}

/// Fast crate-internal `exp(log_scale) * Phi(z)` for pre-validated finite inputs.
#[inline]
pub(crate) fn exp_times_norm_cdf_fast(log_scale: f64, z: f64) -> f64 {
    if z < 0.0 {
        let exponent = log_scale - 0.5 * z * z;
        if exponent < -745.0 {
            return 0.0;
        }
        let ex = calerf(-z * INV_SQRT_2, 2);
        if exponent > 700.0 {
            (exponent + (0.5 * ex).ln()).exp()
        } else {
            0.5 * exponent.exp() * ex
        }
    } else if log_scale > 700.0 {
        (log_scale + log_norm_cdf_fast(z)).exp()
    } else {
        let cdf = 0.5 * calerf(-z * INV_SQRT_2, 1);
        log_scale.exp() * cdf
    }
}

/// Error function `erf(x)` to full IEEE-754 `f64` precision.
pub fn erf(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    Ok(calerf(x, 0))
}

/// Complementary error function `erfc(x)` to full IEEE-754 `f64` precision.
pub fn erfc(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    Ok(calerf(x, 1))
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for overflow-free tails.
pub fn erfcx(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    Ok(calerf(x, 2))
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn norm_cdf(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    Ok(0.5 * calerf(-x * INV_SQRT_2, 1))
}

/// Standard normal survival function `1 - Phi(x) = Phi(-x)`.
#[inline]
pub fn norm_sf(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    Ok(0.5 * calerf(x * INV_SQRT_2, 1))
}

/// Natural logarithm of the standard normal CDF, `ln Phi(x)`, accurate far into the left tail.
pub fn log_norm_cdf(x: f64) -> Result<f64> {
    require_finite("x", x)?;
    if x > 3.0 {
        // Avoid cancellation near 1 using ln(1 - Phi(-x)).
        let sf = 0.5 * calerf(x * INV_SQRT_2, 1);
        Ok((-sf).ln_1p())
    } else if x >= -1.0 {
        let cdf = 0.5 * calerf(-x * INV_SQRT_2, 1);
        Ok(cdf.ln())
    } else {
        // Overflow/underflow-free far-left tail: ln Phi(x) = -x^2/2 + ln(0.5 * erfcx(-x/sqrt(2))).
        let u = -x * INV_SQRT_2;
        let ex = calerf(u, 2);
        Ok(-0.5 * x * x + (0.5 * ex).ln())
    }
}

/// Fast crate-internal `Phi^{-1}(p)` for pre-validated `p in (0, 1)`.
#[inline]
pub(crate) fn norm_inv_cdf_fast(p: f64) -> f64 {
    #[allow(clippy::excessive_precision)]
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    for _ in 0..2 {
        let pdf = norm_pdf(x);
        if x.abs() > 25.0 || pdf == 0.0 {
            let log_p = if p <= 0.5 { p.ln() } else { (1.0 - p).ln() };
            let z = x.abs();
            let u = z * INV_SQRT_2;
            let ex = calerf(u, 2);
            let log_tail = -0.5 * z * z + (0.5 * ex).ln();
            let deriv = -(2.0 / std::f64::consts::PI).sqrt() / ex;
            let dz = (log_tail - log_p) / deriv;
            let z_new = z - dz;
            x = if p <= 0.5 { -z_new } else { z_new };
        } else {
            let err = if p <= 0.5 {
                0.5 * calerf(-x * INV_SQRT_2, 1) - p
            } else {
                (1.0 - p) - 0.5 * calerf(x * INV_SQRT_2, 1)
            };
            let u = err / pdf;
            // Halley's method for f(x) = Phi(x) - p: f''/(2*f') = -x/2,
            // so x_{k+1} = x_k - u / (1 - (f''/(2*f')) * u) = x_k - u / (1 + 0.5 * x * u).
            let denom = 1.0 + 0.5 * x * u;
            if denom.abs() > 1e-12 {
                x -= u / denom;
            } else {
                x -= u;
            }
        }
    }

    x
}

/// Inverse standard normal CDF (probit) `Phi^{-1}(p)` for `p in (0, 1)`.
///
/// Uses Acklam's rational minimax approximation followed by two Halley refinement
/// steps to achieve `< 1e-15` relative error across `[1e-300, 1 - 1e-16]`.
pub fn norm_inv_cdf(p: f64) -> Result<f64> {
    require_probability_open("p", p)?;
    Ok(norm_inv_cdf_fast(p))
}

/// Evaluates `exp(log_scale) * Phi(z)` without intermediate overflow or `inf * 0 = NaN`.
///
/// Whenever `z < 0`, evaluates `0.5 * exp(log_scale - 0.5 * z^2) * erfcx(-z / sqrt(2))`.
#[inline]
pub fn exp_times_norm_cdf(log_scale: f64, z: f64) -> Result<f64> {
    require_finite("log_scale", log_scale)?;
    require_finite("z", z)?;
    Ok(exp_times_norm_cdf_fast(log_scale, z))
}

/// Numerically stable `log(sum_i exp(values[i]))` with 4x-unrolled reduction.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(MertonError::InvalidInput {
            name: "values",
            reason: "cannot compute log_sum_exp of empty slice".to_string(),
        });
    }
    for &v in values {
        require_finite("values", v)?;
    }

    let mut m0 = f64::NEG_INFINITY;
    let mut m1 = f64::NEG_INFINITY;
    let mut m2 = f64::NEG_INFINITY;
    let mut m3 = f64::NEG_INFINITY;
    let (chunks, rem) = values.as_chunks::<4>();
    for c in chunks {
        m0 = m0.max(c[0]);
        m1 = m1.max(c[1]);
        m2 = m2.max(c[2]);
        m3 = m3.max(c[3]);
    }
    let mut max_v = m0.max(m1).max(m2.max(m3));
    for &v in rem {
        max_v = max_v.max(v);
    }

    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for c in chunks {
        s0 += (c[0] - max_v).exp();
        s1 += (c[1] - max_v).exp();
        s2 += (c[2] - max_v).exp();
        s3 += (c[3] - max_v).exp();
    }
    let mut tail = 0.0;
    for &v in rem {
        tail += (v - max_v).exp();
    }
    let total = ((s0 + s1) + (s2 + s3)) + tail;
    Ok(max_v + total.ln())
}

/// Resolves the worker thread count for `std::thread::scope` parallel loops.
///
/// When `requested == 0`, queries `std::thread::available_parallelism()` (falling back to `1`).
/// Always clamps to `[1, work_items.max(1)]`.
#[inline]
pub fn resolve_thread_count(requested: usize, work_items: usize) -> usize {
    let base = if requested == 0 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        requested
    };
    base.min(work_items.max(1)).max(1)
}

/// 4x-unrolled pairwise sum of a contiguous `f64` slice for LLVM NEON / AVX2 auto-vectorization.
#[inline]
pub fn sum_f64_4x(xs: &[f64]) -> f64 {
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    let mut acc2 = 0.0;
    let mut acc3 = 0.0;
    let (chunks, rem) = xs.as_chunks::<4>();
    for c in chunks {
        acc0 += c[0];
        acc1 += c[1];
        acc2 += c[2];
        acc3 += c[3];
    }
    let mut tail = 0.0;
    for &v in rem {
        tail += v;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Crate-internal 4x-unrolled dot product of equal-length contiguous slices (no length check).
#[inline]
pub(crate) fn dot_f64_4x_unchecked(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    let mut acc2 = 0.0;
    let mut acc3 = 0.0;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }
    let mut tail = 0.0;
    for (&va, &vb) in a_rem.iter().zip(b_rem.iter()) {
        tail += va * vb;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Computes the inner dot product `a · b` of two contiguous `f64` slices using 4x-unrolled
/// independent accumulators for NEON / AVX2 auto-vectorization.
pub fn dot_f64_4x(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("slice of length {}", a.len()),
            actual: format!("slice of length {}", b.len()),
        });
    }
    for &v in a {
        require_finite("a", v)?;
    }
    for &v in b {
        require_finite("b", v)?;
    }
    Ok(dot_f64_4x_unchecked(a, b))
}

/// Crate-internal 4x-unrolled AXPY `y[i] += alpha * x[i]` on equal-length contiguous slices.
#[inline]
pub(crate) fn axpy_f64_4x_unchecked(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (cy, cx) in y_chunks.iter_mut().zip(x_chunks.iter()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (vy, &vx) in y_rem.iter_mut().zip(x_rem.iter()) {
        *vy += alpha * vx;
    }
}

/// Performs 4x-unrolled in-place AXPY `y[i] += alpha * x[i]` with bounds and finiteness validation.
pub fn axpy_f64_4x(y: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    if y.len() != x.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("slice of length {}", y.len()),
            actual: format!("slice of length {}", x.len()),
        });
    }
    require_finite("alpha", alpha)?;
    for &v in y.iter() {
        require_finite("y", v)?;
    }
    for &v in x {
        require_finite("x", v)?;
    }
    axpy_f64_4x_unchecked(y, alpha, x);
    Ok(())
}

/// Computes sample mean and variance of a contiguous `f64` slice via Chan–Golub–LeVeque (1983)
/// corrected two-pass 4x-unrolled summation (`O(eps^2)` shifted stability + full SIMD throughput).
#[inline]
pub fn mean_variance_4x(xs: &[f64], kind: VarianceKind) -> Result<(f64, f64)> {
    let n = xs.len();
    let min_n = match kind {
        VarianceKind::Sample => 2,
        VarianceKind::Mle => 1,
    };
    if n < min_n {
        return Err(MertonError::InvalidInput {
            name: "xs",
            reason: format!("need at least {min_n} observations, got {n}"),
        });
    }
    let nf = n as f64;
    let mean = sum_f64_4x(xs) / nf;
    require_finite("xs", mean)?;

    let mut sq0 = 0.0;
    let mut sq1 = 0.0;
    let mut sq2 = 0.0;
    let mut sq3 = 0.0;
    let mut e0 = 0.0;
    let mut e1 = 0.0;
    let mut e2 = 0.0;
    let mut e3 = 0.0;

    let (chunks, rem) = xs.as_chunks::<4>();
    for c in chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        sq0 += d0 * d0;
        sq1 += d1 * d1;
        sq2 += d2 * d2;
        sq3 += d3 * d3;
        e0 += d0;
        e1 += d1;
        e2 += d2;
        e3 += d3;
    }
    let mut sq_tail = 0.0;
    let mut e_tail = 0.0;
    for &v in rem {
        let d = v - mean;
        sq_tail += d * d;
        e_tail += d;
    }

    let sum_sq = ((sq0 + sq1) + (sq2 + sq3)) + sq_tail;
    let sum_err = ((e0 + e1) + (e2 + e3)) + e_tail;
    require_finite("xs", sum_sq)?;
    require_finite("xs", sum_err)?;
    let m2 = (sum_sq - (sum_err * sum_err) / nf).max(0.0);
    let denom = match kind {
        VarianceKind::Sample => (n - 1) as f64,
        VarianceKind::Mle => nf,
    };
    Ok((mean, m2 / denom))
}

/// Natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0`
/// using the 9-term Lanczos approximation (`g = 7`, relative error `< 2e-15`).
pub fn lgamma(x: f64) -> Result<f64> {
    require_positive("x", x)?;
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    Ok(0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + acc.ln())
}

/// Exact small-sample bias-correction factor `c4(n)` for sample standard deviation:
/// `c4(n) = sqrt(2 / (n - 1)) * Gamma(n / 2) / Gamma((n - 1) / 2)` for `n >= 2`.
pub fn c4_bias_correction(n: usize) -> Result<f64> {
    if n < 2 {
        return Err(MertonError::InvalidInput {
            name: "n",
            reason: format!("c4 bias correction requires n >= 2, got {n}"),
        });
    }
    let nf = n as f64;
    let log_c4 = 0.5 * (2.0 / (nf - 1.0)).ln() + lgamma(0.5 * nf)? - lgamma(0.5 * (nf - 1.0))?;
    Ok(log_c4.exp())
}

/// Regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)` for `a > 0, x >= 0`.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    require_positive("a", a)?;
    require_finite("x", x)?;
    if x < 0.0 {
        return Err(MertonError::InvalidInput {
            name: "x",
            reason: format!("must be >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        gamma_series(a, x)
    } else {
        Ok(1.0 - gamma_cf(a, x)?)
    }
}

/// Regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)` for `a > 0, x >= 0`.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    require_positive("a", a)?;
    require_finite("x", x)?;
    if x < 0.0 {
        return Err(MertonError::InvalidInput {
            name: "x",
            reason: format!("must be >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok(1.0 - gamma_series(a, x)?)
    } else {
        gamma_cf(a, x)
    }
}

fn gamma_series(a: f64, x: f64) -> Result<f64> {
    let gln = lgamma(a)?;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..500 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() < sum.abs() * 1e-15 {
            return Ok((sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0));
        }
    }
    Err(MertonError::ConvergenceFailure {
        solver: "math::gamma_series",
        iterations: 500,
        residual: term.abs(),
    })
}

fn gamma_cf(a: f64, x: f64) -> Result<f64> {
    let gln = lgamma(a)?;
    let fpmin = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / fpmin;
    let mut d = if b.abs() < fpmin {
        1.0 / fpmin
    } else {
        1.0 / b
    };
    let mut h = d;
    for i in 1..=500 {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = b + an / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            return Ok(((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0));
        }
    }
    Err(MertonError::ConvergenceFailure {
        solver: "math::gamma_cf",
        iterations: 500,
        residual: 1.0,
    })
}

/// Chi-square cumulative distribution function `P(chi2_df <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    require_finite("x", x)?;
    require_positive("df", df)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Regularized incomplete beta function `I_x(a, b)` for `a > 0, b > 0, x in [0, 1]`.
pub fn regularized_beta_inc(a: f64, b: f64, x: f64) -> Result<f64> {
    require_positive("a", a)?;
    require_positive("b", b)?;
    require_finite("x", x)?;
    if !(0.0..=1.0).contains(&x) {
        return Err(MertonError::InvalidInput {
            name: "x",
            reason: format!("must lie in [0, 1], got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let log_bt = lgamma(a + b)? - lgamma(a)? - lgamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * beta_cf(a, b, x)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * beta_cf(b, a, 1.0 - x)? / b).clamp(0.0, 1.0))
    }
}

fn beta_cf(a: f64, b: f64, x: f64) -> Result<f64> {
    let fpmin = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            return Ok(h);
        }
    }
    Err(MertonError::ConvergenceFailure {
        solver: "math::beta_cf",
        iterations: 500,
        residual: 1.0,
    })
}

/// Student's `t` cumulative distribution function `P(T_df <= t)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    require_finite("t", t)?;
    require_positive("df", df)?;
    let x = df / (df + t * t);
    let ib = regularized_beta_inc(0.5 * df, 0.5, x)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Snedecor's `F` cumulative distribution function `P(F_{d1, d2} <= x)` for `d1 > 0, d2 > 0`.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    require_finite("x", x)?;
    require_positive("d1", d1)?;
    require_positive("d2", d2)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    let dx = d1 * x;
    if !dx.is_finite() {
        return Ok(1.0);
    }
    let z = dx / (dx + d2);
    regularized_beta_inc(0.5 * d1, 0.5 * d2, z)
}

/// Computes `n`-point Gauss–Legendre quadrature nodes and weights on `[-1, 1]`
/// into caller-provided buffers (zero heap allocation).
pub fn gauss_legendre_into(nodes: &mut [f64], weights: &mut [f64]) -> Result<()> {
    let n = nodes.len();
    if n == 0 {
        return Err(MertonError::InvalidInput {
            name: "n",
            reason: "Gauss–Legendre order n must be >= 1".to_string(),
        });
    }
    if weights.len() != n {
        return Err(MertonError::DimensionMismatch {
            expected: format!("weights length {n}"),
            actual: format!("weights length {}", weights.len()),
        });
    }

    let m = n.div_ceil(2);
    let nf = n as f64;

    for i in 0..m {
        // Tricomi asymptotic initial guess
        let mut z = (std::f64::consts::PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..64 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            dp = nf * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() <= 1e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - z * z) * dp * dp);
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }

    Ok(())
}

/// Computes `n`-point Gauss–Legendre quadrature nodes and weights on `[-1, 1]`
/// to full IEEE-754 `f64` precision via Newton–Raphson on Legendre polynomials `P_n(x)`.
pub fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(MertonError::InvalidInput {
            name: "n",
            reason: "Gauss–Legendre order n must be >= 1".to_string(),
        });
    }
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    gauss_legendre_into(&mut nodes, &mut weights)?;
    Ok((nodes, weights))
}

/// Finds a root of continuous function `f` on bracket `[a, b]` using Brent's method.
pub fn brent_root<F>(mut f: F, a: f64, b: f64, config: RootConfig) -> Result<RootResult>
where
    F: FnMut(f64) -> Result<f64>,
{
    require_finite("a", a)?;
    require_finite("b", b)?;
    require_positive("abs_tol", config.abs_tol)?;
    require_positive("rel_tol", config.rel_tol)?;
    require_positive("fn_tol", config.fn_tol)?;
    if config.max_iter == 0 {
        return Err(MertonError::InvalidInput {
            name: "max_iter",
            reason: "must be >= 1".to_string(),
        });
    }

    let mut ax = a;
    let mut bx = b;
    let mut fa = f(ax)?;
    let mut fb = f(bx)?;
    require_finite("f(a)", fa)?;
    require_finite("f(b)", fb)?;

    if fa.abs() <= config.fn_tol {
        return Ok(RootResult {
            root: ax,
            residual: fa,
            iterations: 0,
        });
    }
    if fb.abs() <= config.fn_tol {
        return Ok(RootResult {
            root: bx,
            residual: fb,
            iterations: 0,
        });
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MertonError::InvalidInput {
            name: "bracket",
            reason: format!("f(a)={fa:.3e} and f(b)={fb:.3e} do not bracket a root"),
        });
    }

    let mut cx = ax;
    let mut fc = fa;
    let mut d = bx - ax;
    let mut e = d;

    for iter in 1..=config.max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            cx = ax;
            fc = fa;
            d = bx - ax;
            e = d;
        }
        if fc.abs() < fb.abs() {
            ax = bx;
            bx = cx;
            cx = ax;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 =
            2.0 * f64::EPSILON * bx.abs() + 0.5 * (config.abs_tol + config.rel_tol * bx.abs());
        let xm = 0.5 * (cx - bx);

        if xm.abs() <= tol1 || fb.abs() <= config.fn_tol {
            return Ok(RootResult {
                root: bx,
                residual: fb,
                iterations: iter,
            });
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (ax - cx).abs() == 0.0 {
                // Secant step
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation
                let q_r = fa / fc;
                let r = fb / fc;
                let p_num = s * (2.0 * xm * q_r * (q_r - r) - (bx - ax) * (r - 1.0));
                let q_den = (q_r - 1.0) * (r - 1.0) * (s - 1.0);
                (p_num, q_den)
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let cond1 = 2.0 * p < 3.0 * xm * q - (tol1 * q).abs();
            let cond2 = 2.0 * p < (e * q).abs();
            if cond1 && cond2 {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        ax = bx;
        fa = fb;
        if d.abs() > tol1 {
            bx += d;
        } else {
            bx += tol1.copysign(xm);
        }
        fb = f(bx)?;
        require_finite("f(x)", fb)?;
    }

    Err(MertonError::ConvergenceFailure {
        solver: "math::brent_root",
        iterations: config.max_iter,
        residual: fb.abs(),
    })
}

/// Maximizes a unimodal scalar function `f` on `[a, b]` using Brent's parabolic /
/// golden-section search.
pub fn brent_maximize<F>(mut f: F, a: f64, b: f64, config: OptConfig) -> Result<OptResult>
where
    F: FnMut(f64) -> Result<f64>,
{
    require_finite("a", a)?;
    require_finite("b", b)?;
    require_positive("tol", config.tol)?;
    if config.max_iter == 0 {
        return Err(MertonError::InvalidInput {
            name: "max_iter",
            reason: "must be >= 1".to_string(),
        });
    }
    if a >= b {
        return Err(MertonError::InvalidInput {
            name: "interval",
            reason: format!("require a < b, got [{a}, {b}]"),
        });
    }

    // Golden ratio complement (3 - sqrt(5)) / 2
    const CGOLD: f64 = 0.381_966_011_250_105_1;

    let mut lo = a;
    let mut hi = b;
    let mut x = lo + CGOLD * (hi - lo);
    let mut w = x;
    let mut v = x;
    // Minimize g(t) = -f(t)
    let mut fx = -f(x)?;
    require_finite("f(x)", fx)?;
    let mut fw = fx;
    let mut fv = fx;

    let mut d: f64 = 0.0;
    let mut e: f64 = 0.0;

    for iter in 1..=config.max_iter {
        let xm = 0.5 * (lo + hi);
        let tol1 = config.tol * x.abs() + 1e-15;
        let tol2 = 2.0 * tol1;

        if (x - xm).abs() <= tol2 - 0.5 * (hi - lo) {
            return Ok(OptResult {
                argmax: x,
                value: -fx,
                iterations: iter,
            });
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (lo - x) && p < q * (hi - x) {
                d = p / q;
                let u = x + d;
                if u - lo < tol2 || hi - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                use_golden = false;
            }
        }

        if use_golden {
            e = if x >= xm { lo - x } else { hi - x };
            d = CGOLD * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = -f(u)?;
        require_finite("f(u)", fu)?;

        if fu <= fx {
            if u >= x {
                lo = x;
            } else {
                hi = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                lo = u;
            } else {
                hi = u;
            }
            if fu <= fw || (w - x).abs() == 0.0 {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || (v - x).abs() == 0.0 || (v - w).abs() == 0.0 {
                v = u;
                fv = fu;
            }
        }
    }

    Err(MertonError::ConvergenceFailure {
        solver: "math::brent_maximize",
        iterations: config.max_iter,
        residual: hi - lo,
    })
}
