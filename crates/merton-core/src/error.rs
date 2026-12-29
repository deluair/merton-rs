//! Structured error types and domain validation helpers for `merton-core`.

use std::fmt;

/// Convenience result alias returning [`MertonError`].
pub type Result<T> = std::result::Result<T, MertonError>;

/// Unified error taxonomy for all structural credit risk solvers and I/O routines.
#[derive(Debug, Clone, PartialEq)]
pub enum MertonError {
    /// A numeric parameter was `NaN` or infinite.
    NonFiniteInput {
        /// Parameter name.
        name: &'static str,
        /// Observed non-finite value.
        value: f64,
    },
    /// A parameter violated its mathematical domain constraint.
    InvalidInput {
        /// Parameter name.
        name: &'static str,
        /// Explanation of the violated constraint.
        reason: String,
    },
    /// Matrix or vector dimensions did not match the operation contract.
    DimensionMismatch {
        /// Expected dimensions description.
        expected: String,
        /// Observed dimensions description.
        actual: String,
    },
    /// A linear system or Jacobian was singular or numerically degenerate.
    SingularMatrix {
        /// Context where singularity occurred.
        context: &'static str,
        /// Determinant or pivot magnitude.
        pivot: f64,
    },
    /// Firm asset value is at or below the active default barrier.
    BarrierBreached {
        /// Asset value `V`.
        asset_value: f64,
        /// Active barrier level `H_0` or `V_B`.
        barrier: f64,
    },
    /// An iterative nonlinear solver failed to reach tolerance within its iteration budget.
    ConvergenceFailure {
        /// Solver identifier.
        solver: &'static str,
        /// Number of iterations executed.
        iterations: usize,
        /// Final residual norm.
        residual: f64,
    },
    /// Underlying filesystem or stream I/O failure.
    Io {
        /// Human-readable error message from `std::io::Error`.
        message: String,
    },
    /// Malformed CSV header, row width, or field value.
    CsvParse {
        /// 1-based line number in the CSV input.
        line: usize,
        /// Explanation of the parse failure.
        message: String,
    },
    /// Placeholder error returned by scaffolded routines prior to full implementation.
    NotImplemented {
        /// Name of the unimplemented routine.
        feature: &'static str,
    },
}

impl fmt::Display for MertonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput { name, value } => {
                write!(f, "non-finite input for `{name}`: {value}")
            }
            Self::InvalidInput { name, reason } => {
                write!(f, "invalid input for `{name}`: {reason}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::SingularMatrix { context, pivot } => {
                write!(f, "singular matrix in {context} (pivot={pivot:.3e})")
            }
            Self::BarrierBreached {
                asset_value,
                barrier,
            } => {
                write!(
                    f,
                    "default barrier breached: asset_value={asset_value:.6e} <= barrier={barrier:.6e}"
                )
            }
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
            } => {
                write!(
                    f,
                    "{solver} failed to converge after {iterations} iterations (residual={residual:.3e})"
                )
            }
            Self::Io { message } => write!(f, "I/O error: {message}"),
            Self::CsvParse { line, message } => {
                write!(f, "CSV parse error at line {line}: {message}")
            }
            Self::NotImplemented { feature } => {
                write!(f, "not yet implemented: {feature}")
            }
        }
    }
}

impl std::error::Error for MertonError {}

impl From<std::io::Error> for MertonError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}

/// Validates that `value` is finite (`!NaN` and `!infinite`).
#[inline]
pub fn require_finite(name: &'static str, value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MertonError::NonFiniteInput { name, value })
    }
}

/// Validates that `value` is finite and strictly positive (`value > 0.0`).
#[inline]
pub fn require_positive(name: &'static str, value: f64) -> Result<f64> {
    require_finite(name, value)?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err(MertonError::InvalidInput {
            name,
            reason: format!("must be > 0, got {value}"),
        })
    }
}

/// Validates that `value` is finite and non-negative (`value >= 0.0`).
#[inline]
pub fn require_non_negative(name: &'static str, value: f64) -> Result<f64> {
    require_finite(name, value)?;
    if value >= 0.0 {
        Ok(value)
    } else {
        Err(MertonError::InvalidInput {
            name,
            reason: format!("must be >= 0, got {value}"),
        })
    }
}

/// Validates that `value` is finite and lies in `[0.0, 1.0)`.
#[inline]
pub fn require_fraction_open_upper(name: &'static str, value: f64) -> Result<f64> {
    require_finite(name, value)?;
    if (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err(MertonError::InvalidInput {
            name,
            reason: format!("must lie in [0, 1), got {value}"),
        })
    }
}

/// Validates that `value` is finite and lies strictly in `(0.0, 1.0)`.
#[inline]
pub fn require_probability_open(name: &'static str, value: f64) -> Result<f64> {
    require_finite(name, value)?;
    if value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err(MertonError::InvalidInput {
            name,
            reason: format!("must lie strictly in (0, 1), got {value}"),
        })
    }
}
