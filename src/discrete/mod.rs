//! Discrete choice models (`statsmodels.discrete`).
//!
//! [`Logit`] and [`Probit`] are fitted by Newton-Raphson maximum likelihood and
//! mirror `sm.Logit(y, X).fit()` / `sm.Probit(y, X).fit()` with default options.

pub mod binary;

pub use binary::{BinaryResults, Logit, Probit};
