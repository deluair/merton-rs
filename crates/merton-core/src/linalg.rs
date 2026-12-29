//! Zero-dependency dense linear algebra primitives for `merton-core`.
//!
//! Includes exact 2×2 complete-pivoting elimination (used in the Merton 1974 and
//! Black–Cox 1976 inverse Newton–Raphson solvers), general `n × n` LU decomposition
//! with partial pivoting, Cholesky factorization for correlated credit-cycle shocks,
//! Householder QR least-squares factorization, and symmetric Jacobi eigensolver.

use crate::error::{require_finite, require_positive, MertonError, Result};
use crate::math::{axpy_f64_4x_unchecked, dot_f64_4x_unchecked};

/// Row-major dense matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows × cols` matrix filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(MertonError::InvalidInput {
                name: "matrix_shape",
                reason: format!("matrix dimensions must be positive, got {rows}x{cols}"),
            });
        }
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        })
    }

    /// Creates an `n × n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Constructs a matrix from a flat row-major vector, verifying length and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(MertonError::InvalidInput {
                name: "matrix_shape",
                reason: format!("matrix dimensions must be positive, got {rows}x{cols}"),
            });
        }
        let expected = rows * cols;
        if data.len() != expected {
            return Err(MertonError::DimensionMismatch {
                expected: format!("{expected} elements ({rows}x{cols})"),
                actual: format!("{} elements", data.len()),
            });
        }
        for &v in &data {
            require_finite("matrix_entry", v)?;
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Immutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns entry `(row, col)` with bounds validation.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(MertonError::DimensionMismatch {
                expected: format!("index in 0..{} x 0..{}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets entry `(row, col)` after checking bounds and finiteness.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        require_finite("matrix_entry", value)?;
        if row >= self.rows || col >= self.cols {
            return Err(MertonError::DimensionMismatch {
                expected: format!("index in 0..{} x 0..{}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Mutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Writes the transpose `A^T` into `out_buf` (resizing `out_buf` to `rows * cols` if needed).
    pub fn transpose_into_buf(&self, out_buf: &mut Vec<f64>) {
        let total = self.rows * self.cols;
        out_buf.resize(total, 0.0);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            for (c, &val) in row.iter().enumerate() {
                out_buf[c * self.rows + r] = val;
            }
        }
    }

    /// Returns the transpose `A^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        self.transpose_into_buf(&mut out);
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }
}

/// Reusable contiguous scratch buffers for zero-allocation repeated linear algebra solves.
#[derive(Debug, Clone, Default)]
pub struct LinalgWorkspace {
    scratch_a: Vec<f64>,
    scratch_b: Vec<f64>,
}

impl LinalgWorkspace {
    /// Creates an empty linear algebra workspace.
    pub const fn new() -> Self {
        Self {
            scratch_a: Vec::new(),
            scratch_b: Vec::new(),
        }
    }

    /// Creates a workspace pre-allocated for dimension `n`.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            scratch_a: Vec::with_capacity(n * n),
            scratch_b: Vec::with_capacity(n),
        }
    }
}

/// Solution and conditioning diagnostics from the exact 2×2 pivoted linear solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Linear2x2Solution {
    /// Solution vector `[x0, x1]`.
    pub x: [f64; 2],
    /// Exact determinant `a00 * a11 - a01 * a10`.
    pub determinant: f64,
    /// Frobenius/infinity-norm condition estimate (for ill-conditioning fallback detection).
    pub cond_estimate: f64,
}

/// LU factorization `P * A = L * U` with partial pivoting.
#[derive(Debug, Clone, PartialEq)]
pub struct LuFactorization {
    /// Matrix dimension `n`.
    pub n: usize,
    /// Combined `L` (unit lower) and `U` (upper) storage in row-major order.
    pub lu: Vec<f64>,
    /// Row permutation vector of length `n`.
    pub pivot: Vec<usize>,
    /// Sign of the permutation (`+1` or `-1`).
    pub sign: i8,
}

/// Lower-triangular Cholesky factor `L` such that `A = L * L^T`.
#[derive(Debug, Clone, PartialEq)]
pub struct CholeskyFactor {
    /// Lower-triangular factor matrix `L`.
    pub lower: Matrix,
}

/// Householder QR factorization `A = Q * R` for tall or square matrices (`rows >= cols`).
#[derive(Debug, Clone, PartialEq)]
pub struct QrFactorization {
    /// Orthogonal matrix `Q` (`rows × rows`).
    pub q: Matrix,
    /// Upper-triangular factor `R` (`rows × cols`).
    pub r: Matrix,
}

/// Eigendecomposition `A = V * diag(eigenvalues) * V^T` of a real symmetric matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Matrix whose columns are the corresponding orthonormal eigenvectors.
    pub eigenvectors: Matrix,
    /// Number of Jacobi sweeps executed.
    pub sweeps: usize,
}

/// Solves a 2×2 linear system `A * x = b` using complete pivoting.
///
/// Returns [`MertonError::SingularMatrix`] if the largest pivot or determinant is
/// numerically degenerate.
pub fn solve_2x2(a: [[f64; 2]; 2], b: [f64; 2]) -> Result<Linear2x2Solution> {
    for row in a {
        for v in row {
            require_finite("a", v)?;
        }
    }
    for v in b {
        require_finite("b", v)?;
    }

    // Complete pivoting: locate maximum-magnitude entry (p_row, p_col).
    let mut p_row = 0usize;
    let mut p_col = 0usize;
    let mut max_abs = a[0][0].abs();
    for (r, row) in a.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            if val.abs() > max_abs {
                max_abs = val.abs();
                p_row = r;
                p_col = c;
            }
        }
    }

    if max_abs < 1e-300 {
        return Err(MertonError::SingularMatrix {
            context: "linalg::solve_2x2",
            pivot: max_abs,
        });
    }

    let r1 = p_row;
    let r2 = 1 - p_row;
    let c1 = p_col;
    let c2 = 1 - p_col;

    // Permuted system:
    //   m00 * y0 + m01 * y1 = rhs0
    //   m10 * y0 + m11 * y1 = rhs1
    // where y0 = x[c1], y1 = x[c2].
    let m00 = a[r1][c1];
    let m01 = a[r1][c2];
    let m10 = a[r2][c1];
    let m11 = a[r2][c2];
    let rhs0 = b[r1];
    let rhs1 = b[r2];

    let mult = m10 / m00;
    let schur = m11 - mult * m01;
    let det_sign = if p_row == p_col { 1.0 } else { -1.0 };
    let det_signed = det_sign * m00 * schur;

    if !schur.is_finite() || schur.abs() < 1e-300 || (schur.abs() / max_abs) < 1e-300 {
        return Err(MertonError::SingularMatrix {
            context: "linalg::solve_2x2",
            pivot: schur.abs(),
        });
    }

    let y1 = (rhs1 - mult * rhs0) / schur;
    let y0 = (rhs0 - m01 * y1) / m00;

    let mut x = [0.0; 2];
    x[c1] = y0;
    x[c2] = y1;

    if !x[0].is_finite() || !x[1].is_finite() {
        return Err(MertonError::SingularMatrix {
            context: "linalg::solve_2x2",
            pivot: schur.abs(),
        });
    }

    // Scale-invariant exact Frobenius condition number: ||A||_F^2 / |det(A)| = ||A/s||_F^2 / (|schur|/s).
    let inv_s = 1.0 / max_abs;
    let s00 = a[0][0] * inv_s;
    let s01 = a[0][1] * inv_s;
    let s10 = a[1][0] * inv_s;
    let s11 = a[1][1] * inv_s;
    let scaled_frob_sq = s00 * s00 + s01 * s01 + s10 * s10 + s11 * s11;
    let cond_estimate = scaled_frob_sq / (schur.abs() * inv_s);

    Ok(Linear2x2Solution {
        x,
        determinant: det_signed,
        cond_estimate,
    })
}

/// Computes matrix-vector product `A * x` into caller-supplied `out` using 4x-unrolled dot products.
pub fn matvec_into(a: &Matrix, x: &[f64], out: &mut [f64]) -> Result<()> {
    if a.cols() != x.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("vector of length {}", a.cols()),
            actual: format!("vector of length {}", x.len()),
        });
    }
    if a.rows() != out.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("output slice of length {}", a.rows()),
            actual: format!("output slice of length {}", out.len()),
        });
    }
    for &v in x {
        require_finite("x", v)?;
    }
    let cols = a.cols();
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &a.data[r * cols..(r + 1) * cols];
        let val = dot_f64_4x_unchecked(row, x);
        require_finite("matvec_out", val)?;
        *slot = val;
    }
    Ok(())
}

/// Computes matrix-vector product `A * x` using 4x-unrolled dot products.
pub fn matvec(a: &Matrix, x: &[f64]) -> Result<Vec<f64>> {
    let mut out = vec![0.0; a.rows()];
    matvec_into(a, x, &mut out)?;
    Ok(out)
}

/// Computes dense matrix-matrix product `A * B` into `out` reusing `ws` scratch storage
/// (zero inner allocation). Uses an L1 cache-blocked `32×64×32` kernel with a `4×4`
/// register-tiled micro-kernel for larger matrices (`m * k * n > 4096`) and a cache-friendly
/// transposed 4x-unrolled dot-product kernel for small matrices.
pub fn matmul_with_workspace(
    a: &Matrix,
    b: &Matrix,
    ws: &mut LinalgWorkspace,
    out: &mut Matrix,
) -> Result<()> {
    if a.cols() != b.rows() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rhs rows = {}", a.cols()),
            actual: format!("rhs rows = {}", b.rows()),
        });
    }
    let m = a.rows();
    let k = a.cols();
    let n = b.cols();
    if out.rows() != m || out.cols() != n {
        return Err(MertonError::DimensionMismatch {
            expected: format!("output matrix {m}x{n}"),
            actual: format!("output matrix {}x{}", out.rows(), out.cols()),
        });
    }

    if m.saturating_mul(k).saturating_mul(n) <= 4096 {
        // Small-matrix fast path: transpose B into contiguous rows for unit-stride 4x-unrolled dots.
        b.transpose_into_buf(&mut ws.scratch_a);
        let bt = &ws.scratch_a[..n * k];
        for r in 0..m {
            let a_row = &a.data[r * k..(r + 1) * k];
            let out_row = &mut out.data[r * n..(r + 1) * n];
            for (c, slot) in out_row.iter_mut().enumerate() {
                let bt_row = &bt[c * k..(c + 1) * k];
                let val = dot_f64_4x_unchecked(a_row, bt_row);
                require_finite("matrix_entry", val)?;
                *slot = val;
            }
        }
        return Ok(());
    }

    // L1 cache-blocked & 4x4 register-tiled micro-kernel with packed B panel (16 KiB <= L1d).
    const BM: usize = 32;
    const BK: usize = 64;
    const BN: usize = 32;

    out.data.fill(0.0);
    ws.scratch_a.resize(BK * BN, 0.0);
    let b_pack = &mut ws.scratch_a[..BK * BN];

    let mut kk = 0usize;
    while kk < k {
        let k_end = (kk + BK).min(k);
        let bk_len = k_end - kk;
        let mut jj = 0usize;
        while jj < n {
            let j_end = (jj + BN).min(n);
            let bn_len = j_end - jj;

            // Pack B[kk..k_end, jj..j_end] contiguously into L1-resident scratch panel.
            for p in 0..bk_len {
                let src_row = &b.data[(kk + p) * n + jj..(kk + p) * n + j_end];
                let dst_row = &mut b_pack[p * bn_len..(p + 1) * bn_len];
                dst_row.copy_from_slice(src_row);
            }

            let mut ii = 0usize;
            while ii < m {
                let i_end = (ii + BM).min(m);
                let mut i = ii;
                while i + 4 <= i_end {
                    let r0 = &a.data[i * k + kk..i * k + k_end];
                    let r1 = &a.data[(i + 1) * k + kk..(i + 1) * k + k_end];
                    let r2 = &a.data[(i + 2) * k + kk..(i + 2) * k + k_end];
                    let r3 = &a.data[(i + 3) * k + kk..(i + 3) * k + k_end];

                    let mut jc = 0usize;
                    while jc + 4 <= bn_len {
                        let col = jj + jc;
                        let mut c00 = out.data[i * n + col];
                        let mut c01 = out.data[i * n + col + 1];
                        let mut c02 = out.data[i * n + col + 2];
                        let mut c03 = out.data[i * n + col + 3];
                        let mut c10 = out.data[(i + 1) * n + col];
                        let mut c11 = out.data[(i + 1) * n + col + 1];
                        let mut c12 = out.data[(i + 1) * n + col + 2];
                        let mut c13 = out.data[(i + 1) * n + col + 3];
                        let mut c20 = out.data[(i + 2) * n + col];
                        let mut c21 = out.data[(i + 2) * n + col + 1];
                        let mut c22 = out.data[(i + 2) * n + col + 2];
                        let mut c23 = out.data[(i + 2) * n + col + 3];
                        let mut c30 = out.data[(i + 3) * n + col];
                        let mut c31 = out.data[(i + 3) * n + col + 1];
                        let mut c32 = out.data[(i + 3) * n + col + 2];
                        let mut c33 = out.data[(i + 3) * n + col + 3];

                        for p in 0..bk_len {
                            let bp = &b_pack[p * bn_len + jc..p * bn_len + jc + 4];
                            let b0 = bp[0];
                            let b1 = bp[1];
                            let b2 = bp[2];
                            let b3 = bp[3];
                            let a0 = r0[p];
                            let a1 = r1[p];
                            let a2 = r2[p];
                            let a3 = r3[p];
                            c00 += a0 * b0;
                            c01 += a0 * b1;
                            c02 += a0 * b2;
                            c03 += a0 * b3;
                            c10 += a1 * b0;
                            c11 += a1 * b1;
                            c12 += a1 * b2;
                            c13 += a1 * b3;
                            c20 += a2 * b0;
                            c21 += a2 * b1;
                            c22 += a2 * b2;
                            c23 += a2 * b3;
                            c30 += a3 * b0;
                            c31 += a3 * b1;
                            c32 += a3 * b2;
                            c33 += a3 * b3;
                        }

                        out.data[i * n + col] = c00;
                        out.data[i * n + col + 1] = c01;
                        out.data[i * n + col + 2] = c02;
                        out.data[i * n + col + 3] = c03;
                        out.data[(i + 1) * n + col] = c10;
                        out.data[(i + 1) * n + col + 1] = c11;
                        out.data[(i + 1) * n + col + 2] = c12;
                        out.data[(i + 1) * n + col + 3] = c13;
                        out.data[(i + 2) * n + col] = c20;
                        out.data[(i + 2) * n + col + 1] = c21;
                        out.data[(i + 2) * n + col + 2] = c22;
                        out.data[(i + 2) * n + col + 3] = c23;
                        out.data[(i + 3) * n + col] = c30;
                        out.data[(i + 3) * n + col + 1] = c31;
                        out.data[(i + 3) * n + col + 2] = c32;
                        out.data[(i + 3) * n + col + 3] = c33;
                        jc += 4;
                    }

                    while jc < bn_len {
                        let col = jj + jc;
                        let mut c0 = out.data[i * n + col];
                        let mut c1 = out.data[(i + 1) * n + col];
                        let mut c2 = out.data[(i + 2) * n + col];
                        let mut c3 = out.data[(i + 3) * n + col];
                        for p in 0..bk_len {
                            let bv = b_pack[p * bn_len + jc];
                            c0 += r0[p] * bv;
                            c1 += r1[p] * bv;
                            c2 += r2[p] * bv;
                            c3 += r3[p] * bv;
                        }
                        out.data[i * n + col] = c0;
                        out.data[(i + 1) * n + col] = c1;
                        out.data[(i + 2) * n + col] = c2;
                        out.data[(i + 3) * n + col] = c3;
                        jc += 1;
                    }
                    i += 4;
                }

                while i < i_end {
                    let a_row = &a.data[i * k + kk..i * k + k_end];
                    let out_slice = &mut out.data[i * n + jj..i * n + j_end];
                    for (p, &av) in a_row.iter().enumerate() {
                        axpy_f64_4x_unchecked(out_slice, av, &b_pack[p * bn_len..(p + 1) * bn_len]);
                    }
                    i += 1;
                }
                ii += BM;
            }
            jj += BN;
        }
        kk += BK;
    }

    for &val in &out.data {
        require_finite("matrix_entry", val)?;
    }
    Ok(())
}

/// Computes dense matrix-matrix product `A * B` using cache-friendly transpose + 4x-unrolled dot products.
pub fn matmul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.cols() != b.rows() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rhs rows = {}", a.cols()),
            actual: format!("rhs rows = {}", b.rows()),
        });
    }
    let mut out = Matrix::zeros(a.rows(), b.cols())?;
    let mut ws = LinalgWorkspace::with_capacity(b.rows().max(b.cols()));
    matmul_with_workspace(a, b, &mut ws, &mut out)?;
    Ok(out)
}

/// Computes the LU factorization with partial pivoting of a square matrix `A`.
pub fn lu_factorize(a: &Matrix) -> Result<LuFactorization> {
    if a.rows() != a.cols() {
        return Err(MertonError::DimensionMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    let max_entry = a.data.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let pivot_tol = (16.0 * f64::EPSILON * (n as f64) * max_entry).max(1e-300);
    let mut lu = a.data.clone();
    let mut pivot: Vec<usize> = (0..n).collect();
    let mut sign: i8 = 1;

    for k in 0..n {
        let mut max_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_val <= pivot_tol {
            return Err(MertonError::SingularMatrix {
                context: "linalg::lu_factorize",
                pivot: max_val,
            });
        }
        if max_row != k {
            pivot.swap(k, max_row);
            sign = -sign;
            let (first, second) = if k < max_row {
                let (top, bot) = lu.split_at_mut(max_row * n);
                (&mut top[k * n..(k + 1) * n], &mut bot[..n])
            } else {
                let (top, bot) = lu.split_at_mut(k * n);
                (&mut bot[..n], &mut top[max_row * n..(max_row + 1) * n])
            };
            first.swap_with_slice(second);
        }
        let diag = lu[k * n + k];
        if k + 1 < n {
            let (top, bot) = lu.split_at_mut((k + 1) * n);
            let row_k_tail = &top[k * n + k + 1..(k + 1) * n];
            for row_i in bot.chunks_exact_mut(n) {
                let factor = row_i[k] / diag;
                row_i[k] = factor;
                axpy_f64_4x_unchecked(&mut row_i[k + 1..n], -factor, row_k_tail);
            }
        }
    }

    Ok(LuFactorization { n, lu, pivot, sign })
}

/// Computes the determinant of a matrix from its [`LuFactorization`].
pub fn lu_determinant(factor: &LuFactorization) -> f64 {
    let mut det = factor.sign as f64;
    for i in 0..factor.n {
        det *= factor.lu[i * factor.n + i];
    }
    det
}

/// Solves `A * x = b` into caller-supplied `x` reusing `ws` (zero heap allocation).
pub fn lu_solve_into(
    factor: &LuFactorization,
    b: &[f64],
    ws: &mut LinalgWorkspace,
    x: &mut [f64],
) -> Result<()> {
    let n = factor.n;
    if n != b.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rhs length {n}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    if n != x.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("solution slice length {n}"),
            actual: format!("solution slice length {}", x.len()),
        });
    }
    for &v in b {
        require_finite("b", v)?;
    }

    ws.scratch_b.resize(n, 0.0);
    let y = &mut ws.scratch_b[..n];
    for i in 0..n {
        let lu_row = &factor.lu[i * n..i * n + i];
        let dot = dot_f64_4x_unchecked(lu_row, &y[..i]);
        y[i] = b[factor.pivot[i]] - dot;
    }

    for i in (0..n).rev() {
        let diag = factor.lu[i * n + i];
        if diag.abs() < 1e-300 {
            return Err(MertonError::SingularMatrix {
                context: "linalg::lu_solve",
                pivot: diag.abs(),
            });
        }
        let dot = if i + 1 < n {
            dot_f64_4x_unchecked(&factor.lu[i * n + i + 1..(i + 1) * n], &x[i + 1..n])
        } else {
            0.0
        };
        let xi = (y[i] - dot) / diag;
        if !xi.is_finite() {
            return Err(MertonError::SingularMatrix {
                context: "linalg::lu_solve",
                pivot: diag.abs(),
            });
        }
        x[i] = xi;
    }

    Ok(())
}

/// Solves `A * x = b` given a precomputed [`LuFactorization`].
pub fn lu_solve(factor: &LuFactorization, b: &[f64]) -> Result<Vec<f64>> {
    let mut x = vec![0.0; factor.n];
    let mut ws = LinalgWorkspace::with_capacity(factor.n);
    lu_solve_into(factor, b, &mut ws, &mut x)?;
    Ok(x)
}

/// Computes the Cholesky factorization `A = L * L^T` of a symmetric positive-definite matrix.
pub fn cholesky_factorize(a: &Matrix) -> Result<CholeskyFactor> {
    if a.rows() != a.cols() {
        return Err(MertonError::DimensionMismatch {
            expected: "square symmetric positive-definite matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    // Verify numerical symmetry.
    for i in 0..n {
        for j in (i + 1)..n {
            let aij = a.data[i * n + j];
            let aji = a.data[j * n + i];
            let scale = aij.abs().max(aji.abs()).max(1.0);
            if (aij - aji).abs() > 1e-10 * scale {
                return Err(MertonError::InvalidInput {
                    name: "a",
                    reason: format!("matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"),
                });
            }
        }
    }

    let mut lower = Matrix::zeros(n, n)?;
    for i in 0..n {
        for j in 0..=i {
            let dot = if j > 0 {
                dot_f64_4x_unchecked(&lower.data[i * n..i * n + j], &lower.data[j * n..j * n + j])
            } else {
                0.0
            };
            if i == j {
                let diag_sq = a.data[i * n + i] - dot;
                if diag_sq <= 0.0 || !diag_sq.is_finite() {
                    return Err(MertonError::SingularMatrix {
                        context: "linalg::cholesky_factorize",
                        pivot: diag_sq,
                    });
                }
                lower.data[i * n + j] = diag_sq.sqrt();
            } else {
                let l_jj = lower.data[j * n + j];
                lower.data[i * n + j] = (a.data[i * n + j] - dot) / l_jj;
            }
        }
    }

    Ok(CholeskyFactor { lower })
}

/// Solves `A * x = b` into `x` using a precomputed [`CholeskyFactor`] and reusable [`LinalgWorkspace`].
pub fn cholesky_solve_into(
    factor: &CholeskyFactor,
    b: &[f64],
    ws: &mut LinalgWorkspace,
    x: &mut [f64],
) -> Result<()> {
    let n = factor.lower.rows();
    if n != b.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rhs length {n}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    if n != x.len() {
        return Err(MertonError::DimensionMismatch {
            expected: format!("solution length {n}"),
            actual: format!("solution length {}", x.len()),
        });
    }
    for &v in b {
        require_finite("b", v)?;
    }

    // Transpose L once into scratch_a so back-substitution is also unit-stride 4x-unrolled SIMD.
    factor.lower.transpose_into_buf(&mut ws.scratch_a);
    let lt = &ws.scratch_a[..n * n];

    ws.scratch_b.resize(n, 0.0);
    let y = &mut ws.scratch_b[..n];

    // Forward substitution: L * y = b
    for i in 0..n {
        let diag = factor.lower.data[i * n + i];
        if diag.abs() < 1e-300 {
            return Err(MertonError::SingularMatrix {
                context: "linalg::cholesky_solve",
                pivot: diag.abs(),
            });
        }
        let dot = if i > 0 {
            dot_f64_4x_unchecked(&factor.lower.data[i * n..i * n + i], &y[..i])
        } else {
            0.0
        };
        y[i] = (b[i] - dot) / diag;
    }

    // Back substitution: L^T * x = y
    for i in (0..n).rev() {
        let diag = lt[i * n + i];
        let dot = if i + 1 < n {
            dot_f64_4x_unchecked(&lt[i * n + i + 1..(i + 1) * n], &x[i + 1..n])
        } else {
            0.0
        };
        let xi = (y[i] - dot) / diag;
        if !xi.is_finite() {
            return Err(MertonError::SingularMatrix {
                context: "linalg::cholesky_solve",
                pivot: diag.abs(),
            });
        }
        x[i] = xi;
    }

    Ok(())
}

/// Solves `A * x = b` using a precomputed [`CholeskyFactor`].
pub fn cholesky_solve(factor: &CholeskyFactor, b: &[f64]) -> Result<Vec<f64>> {
    let n = factor.lower.rows();
    let mut x = vec![0.0; n];
    let mut ws = LinalgWorkspace::with_capacity(n);
    cholesky_solve_into(factor, b, &mut ws, &mut x)?;
    Ok(x)
}

/// Computes the Householder QR factorization `A = Q * R` for `rows >= cols`
/// reusing `ws` scratch buffers (zero inner temporary vector allocations).
pub fn qr_factorize_with_workspace(
    a: &Matrix,
    ws: &mut LinalgWorkspace,
) -> Result<QrFactorization> {
    let m = a.rows();
    let n = a.cols();
    if m < n {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rows >= cols (cols={n})"),
            actual: format!("{m}x{n}"),
        });
    }

    let mut r = a.clone();
    let mut q = Matrix::identity(m)?;
    ws.scratch_a.resize(m, 0.0);
    ws.scratch_b.resize(n, 0.0);
    let v = &mut ws.scratch_a[..m];
    let dot_scratch = &mut ws.scratch_b[..n];

    for k in 0..n {
        let mut col_max = 0.0_f64;
        for i in k..m {
            col_max = col_max.max(r.data[i * n + k].abs());
        }
        if col_max == 0.0 {
            continue;
        }
        let inv_scale = 1.0 / col_max;
        let mut norm_sq_scaled = 0.0;
        for i in k..m {
            let s = r.data[i * n + k] * inv_scale;
            norm_sq_scaled += s * s;
        }
        let norm_x = col_max * norm_sq_scaled.sqrt();
        let x0 = r.data[k * n + k];
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };

        v[k] = (x0 - alpha) * inv_scale;
        for i in (k + 1)..m {
            v[i] = r.data[i * n + k] * inv_scale;
        }
        let v_tail = &v[k..m];
        let v_norm_sq = dot_f64_4x_unchecked(v_tail, v_tail);
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H_k = I - beta * v * v^T from the left to R[k..m, k..n] via unit-stride row passes.
        dot_scratch[k..n].fill(0.0);
        for (offset, &vi) in v_tail.iter().enumerate() {
            let i = k + offset;
            let r_row = &r.data[i * n + k..(i + 1) * n];
            axpy_f64_4x_unchecked(&mut dot_scratch[k..n], vi, r_row);
        }
        for (offset, &vi) in v_tail.iter().enumerate() {
            let i = k + offset;
            let r_row = &mut r.data[i * n + k..(i + 1) * n];
            axpy_f64_4x_unchecked(r_row, -beta * vi, &dot_scratch[k..n]);
        }
        for i in (k + 1)..m {
            r.data[i * n + k] = 0.0;
        }

        // Accumulate Q = Q * H_k from the right via unit-stride 4x-unrolled row dot & AXPY.
        for i in 0..m {
            let q_row = &mut q.data[i * m + k..(i + 1) * m];
            let dot = dot_f64_4x_unchecked(q_row, v_tail);
            axpy_f64_4x_unchecked(q_row, -beta * dot, v_tail);
        }
    }

    Ok(QrFactorization { q, r })
}

/// Computes the Householder QR factorization `A = Q * R` for `rows >= cols`
/// using unit-stride 4x-unrolled row reductions and reusable workspace buffers.
pub fn qr_factorize(a: &Matrix) -> Result<QrFactorization> {
    let mut ws = LinalgWorkspace::with_capacity(a.rows().max(a.cols()));
    qr_factorize_with_workspace(a, &mut ws)
}

/// Solves the linear least-squares problem `min_x ||A * x - b||_2` using [`QrFactorization`].
pub fn qr_solve(qr: &QrFactorization, b: &[f64]) -> Result<Vec<f64>> {
    let m = qr.q.rows();
    let n = qr.r.cols();
    if b.len() != m {
        return Err(MertonError::DimensionMismatch {
            expected: format!("rhs length {m}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    for &v in b {
        require_finite("b", v)?;
    }

    // Compute y = Q^T * b (first n entries) via unit-stride row updates.
    let mut y = vec![0.0; n];
    for (i, &bi) in b.iter().enumerate() {
        axpy_f64_4x_unchecked(&mut y, bi, &qr.q.data[i * m..i * m + n]);
    }

    // Back-substitution R[0..n, 0..n] * x = y with scale-invariant rank check
    let mut max_r_diag = 0.0_f64;
    for i in 0..n {
        max_r_diag = max_r_diag.max(qr.r.data[i * n + i].abs());
    }
    let diag_tol = (1e-13 * max_r_diag).max(1e-300);
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let diag = qr.r.data[i * n + i];
        if diag.abs() <= diag_tol {
            return Err(MertonError::SingularMatrix {
                context: "linalg::qr_solve",
                pivot: diag.abs(),
            });
        }
        let dot = if i + 1 < n {
            dot_f64_4x_unchecked(&qr.r.data[i * n + i + 1..i * n + n], &x[i + 1..n])
        } else {
            0.0
        };
        let xi = (y[i] - dot) / diag;
        if !xi.is_finite() {
            return Err(MertonError::SingularMatrix {
                context: "linalg::qr_solve",
                pivot: diag.abs(),
            });
        }
        x[i] = xi;
    }
    Ok(x)
}

/// Computes all eigenvalues and orthonormal eigenvectors of a real symmetric matrix
/// via cyclic Jacobi rotations to tolerance `tol`.
pub fn jacobi_symmetric_eigen(a: &Matrix, tol: f64, max_sweeps: usize) -> Result<SymmetricEigen> {
    if a.rows() != a.cols() {
        return Err(MertonError::DimensionMismatch {
            expected: "square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    require_positive("tol", tol)?;
    if max_sweeps == 0 {
        return Err(MertonError::InvalidInput {
            name: "max_sweeps",
            reason: "must be >= 1".to_string(),
        });
    }

    let n = a.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let aij = a.data[i * n + j];
            let aji = a.data[j * n + i];
            let scale = aij.abs().max(aji.abs()).max(1.0);
            if (aij - aji).abs() > 1e-10 * scale {
                return Err(MertonError::InvalidInput {
                    name: "a",
                    reason: format!("matrix is not symmetric at ({i}, {j})"),
                });
            }
        }
    }

    let mut work = a.data.clone();
    let mut v = Matrix::identity(n)?;

    let mut sweeps_done = 0usize;
    let mut converged = false;

    for sweep in 1..=max_sweeps {
        sweeps_done = sweep;
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(work[p * n + q].abs());
            }
        }
        if max_off <= tol {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = work[p * n + q];
                if apq.abs() <= tol * 1e-2 {
                    continue;
                }
                let app = work[p * n + p];
                let aqq = work[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                work[p * n + p] = app - t * apq;
                work[q * n + q] = aqq + t * apq;
                work[p * n + q] = 0.0;
                work[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = work[k * n + p];
                        let akq = work[k * n + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        work[k * n + p] = np;
                        work[p * n + k] = np;
                        work[k * n + q] = nq;
                        work[q * n + k] = nq;
                    }
                    let vkp = v.data[k * n + p];
                    let vkq = v.data[k * n + q];
                    v.data[k * n + p] = c * vkp - s * vkq;
                    v.data[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    if !converged {
        let mut residual = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                residual = residual.max(work[p * n + q].abs());
            }
        }
        if residual > tol {
            return Err(MertonError::ConvergenceFailure {
                solver: "linalg::jacobi_symmetric_eigen",
                iterations: max_sweeps,
                residual,
            });
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| work[j * n + j].total_cmp(&work[i * n + i]));

    let eigenvalues: Vec<f64> = order.iter().map(|&idx| work[idx * n + idx]).collect();
    let mut eigvecs = Matrix::zeros(n, n)?;
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            eigvecs.data[r * n + new_col] = v.data[r * n + old_col];
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors: eigvecs,
        sweeps: sweeps_done,
    })
}
