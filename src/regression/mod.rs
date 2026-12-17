//! Linear regression models (`statsmodels.regression`).
//!
//! * [`Ols`], [`Wls`], [`Gls`]: ordinary, weighted and generalized least squares.
//! * [`CovType`]: robust covariance estimators (HC0-HC3, HAC) selected with
//!   `fit_cov(...)`, like `fit(cov_type=...)` in statsmodels.
//! * [`RegressionResults::summary`]: a text table in the style of statsmodels.

mod gls;
mod linear_model;
mod ols;
mod summary;
mod wls;

pub use gls::{Gls, GlsResults};
pub use linear_model::{CovType, RegressionResults};
pub use ols::{Ols, OlsResults};
pub use wls::{Wls, WlsResults};
