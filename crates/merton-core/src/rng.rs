//! Deterministic zero-dependency pseudo-random number generators and distribution samplers.
//!
//! Uses `SplitMix64` for state seeding and per-worker stream derivation, and provides both
//! `Xoshiro256++` and `Xoshiro256**` generators with Box–Muller Normal and Marsaglia–Tsang
//! Gamma, Beta, Dirichlet, Log-Normal, and Student-`t` samplers.

use crate::error::{require_finite, require_positive, MertonError, Result};

/// 64-bit `SplitMix64` generator used for seed expansion and deterministic thread splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes `SplitMix64` from an arbitrary 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the state and returns the next 64-bit pseudo-random word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Deterministic `Xoshiro256++` pseudo-random number generator with cached Box–Muller normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seeds the generator from a single `u64` via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent deterministic generator for parallel worker `stream_id`.
    pub fn for_stream(base_seed: u64, stream_id: u64) -> Self {
        let mixed = base_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0, 1)` with full 53 bits of significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a strictly open uniform `f64` in `(0, 1)`.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a uniform integer in `0..upper` using rejection sampling (zero modulo bias).
    pub fn next_usize_below(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(MertonError::InvalidInput {
                name: "upper",
                reason: "upper bound must be >= 1".to_string(),
            });
        }
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return Ok((v % u) as usize);
            }
        }
    }

    /// Generates a standard normal variate `Z ~ N(0, 1)` via the Box–Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Fills `out` with independent standard normal variates.
    pub fn fill_standard_normal(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_standard_normal();
        }
    }

    /// Generates a `Gamma(shape, scale)` variate via Marsaglia–Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        require_positive("shape", shape)?;
        require_positive("scale", scale)?;
        Ok(scale * sample_gamma_unit(shape, self))
    }

    /// Generates a `Beta(alpha, beta)` variate on `(0, 1)`.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 {
            Ok(0.5)
        } else {
            Ok(g1 / sum)
        }
    }

    /// Generates a `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(MertonError::InvalidInput {
                name: "alphas",
                reason: "Dirichlet concentration vector must not be empty".to_string(),
            });
        }
        let mut samples = Vec::with_capacity(alphas.len());
        let mut total = 0.0;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            total += g;
            samples.push(g);
        }
        if total <= 0.0 || !total.is_finite() {
            let uniform = 1.0 / (samples.len() as f64);
            samples.fill(uniform);
        } else {
            for v in &mut samples {
                *v /= total;
            }
        }
        Ok(samples)
    }

    /// Generates a Student-`t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        require_positive("df", df)?;
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a `LogNormal(mu, sigma)` variate.
    pub fn next_lognormal(&mut self, mu: f64, sigma: f64) -> Result<f64> {
        require_finite("mu", mu)?;
        require_positive("sigma", sigma)?;
        Ok((mu + sigma * self.next_standard_normal()).exp())
    }
}

/// Deterministic `Xoshiro256**` pseudo-random number generator with cached Box–Muller normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seeds the generator from a single `u64` via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent deterministic generator for parallel worker `stream_id`.
    pub fn for_stream(base_seed: u64, stream_id: u64) -> Self {
        let mixed = base_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next 64-bit unsigned integer via the `Xoshiro256**` scrambler.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0, 1)` with full 53 bits of significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a strictly open uniform `f64` in `(0, 1)`.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a uniform integer in `0..upper` without modulo bias.
    pub fn next_usize_below(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(MertonError::InvalidInput {
                name: "upper",
                reason: "upper bound must be >= 1".to_string(),
            });
        }
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return Ok((v % u) as usize);
            }
        }
    }

    /// Generates a standard normal variate `Z ~ N(0, 1)` via Box–Muller.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Fills `out` with independent standard normal variates.
    pub fn fill_standard_normal(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_standard_normal();
        }
    }

    /// Generates a `Gamma(shape, scale)` variate via Marsaglia–Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        require_positive("shape", shape)?;
        require_positive("scale", scale)?;
        Ok(scale * sample_gamma_unit(shape, self))
    }

    /// Generates a `Beta(alpha, beta)` variate on `(0, 1)`.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 {
            Ok(0.5)
        } else {
            Ok(g1 / sum)
        }
    }

    /// Generates a `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(MertonError::InvalidInput {
                name: "alphas",
                reason: "Dirichlet concentration vector must not be empty".to_string(),
            });
        }
        let mut samples = Vec::with_capacity(alphas.len());
        let mut total = 0.0;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            total += g;
            samples.push(g);
        }
        if total <= 0.0 || !total.is_finite() {
            let uniform = 1.0 / (samples.len() as f64);
            samples.fill(uniform);
        } else {
            for v in &mut samples {
                *v /= total;
            }
        }
        Ok(samples)
    }

    /// Generates a Student-`t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        require_positive("df", df)?;
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a `LogNormal(mu, sigma)` variate.
    pub fn next_lognormal(&mut self, mu: f64, sigma: f64) -> Result<f64> {
        require_finite("mu", mu)?;
        require_positive("sigma", sigma)?;
        Ok((mu + sigma * self.next_standard_normal()).exp())
    }
}

/// Internal helper trait unifying distribution samplers across PRNG engines.
trait CoreRng {
    fn open01(&mut self) -> f64;
    fn std_normal(&mut self) -> f64;
}

impl CoreRng for Xoshiro256PlusPlus {
    #[inline]
    fn open01(&mut self) -> f64 {
        self.next_open01()
    }
    #[inline]
    fn std_normal(&mut self) -> f64 {
        self.next_standard_normal()
    }
}

impl CoreRng for Xoshiro256StarStar {
    #[inline]
    fn open01(&mut self) -> f64 {
        self.next_open01()
    }
    #[inline]
    fn std_normal(&mut self) -> f64 {
        self.next_standard_normal()
    }
}

/// Marsaglia & Tsang (2000) unit-scale `Gamma(shape, 1)` sampler (handles `shape < 1` via boost).
fn sample_gamma_unit<R: CoreRng>(shape: f64, rng: &mut R) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma_unit(shape + 1.0, rng);
        let u = rng.open01();
        return g * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.std_normal();
        let v_base = 1.0 + c * x;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u = rng.open01();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}
