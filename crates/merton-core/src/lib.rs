//! Structural credit risk models in pure zero-dependency Rust.
//!
//! `merton-core` provides exact IEEE-754 `f64` implementations and public types for:
//!
//! - **Merton (1974)** forward valuation, Greeks, distance-to-default (`DD`),
//!   expected default frequency (`EDF`), and exact 2×2 Newton–Raphson asset-value
//!   and asset-volatility inversion ([`merton`]).
//! - **Bharath & Shumway (2008) / Moody's KMV** iterative asset-value and asset-volatility
//!   estimation across firm-month panels, plus the Bharath–Shumway naive DD proxy ([`kmv`]).
//! - **Black & Cox (1976)** first-passage safety-covenant barrier default probabilities,
//!   down-and-out equity valuation, risky debt pricing, and credit spreads ([`black_cox`]).
//! - **Leland (1994)** perpetual endogenous-default debt, tax-shield vs. bankruptcy-cost
//!   trade-off, protected/unprotected covenants, and **Leland & Toft (1996)** finite-maturity
//!   stationary rollover debt and spread term structures ([`leland`]).
//! - **Parallel multi-firm credit-cycle stress sweeps** using `std::thread::scope` with
//!   deterministic compensated reductions and Vasicek (2002) portfolio tail risk ([`stress`]).
//!
//! # Design Guarantees
//!
//! - Zero external crate dependencies (`std` only).
//! - No `unsafe` code (`#![forbid(unsafe_code)]`).
//! - Fallible APIs return `Result<T, MertonError>` without `unwrap()` or `expect()`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod black_cox;
pub mod error;
pub mod io;
pub mod kmv;
pub mod leland;
pub mod linalg;
pub mod math;
pub mod merton;
pub mod rng;
pub mod stress;

pub use error::{MertonError, Result};
