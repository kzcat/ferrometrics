//! Linear regression models (`statsmodels.regression`).
//!
//! * [`Ols`], [`Wls`], [`Gls`]: ordinary, weighted and generalized least squares.
//! * [`CovType`]: robust covariance estimators (HC0-HC3, HAC) selected with
//!   `fit_cov(...)`, like `fit(cov_type=...)` in statsmodels.
//! * [`RegressionResults::summary`]: a text table in the style of statsmodels.
//! * [`RegressionResults::t_test`], [`RegressionResults::f_test`] and
//!   [`RegressionResults::wald_test`]: tests of linear restrictions on the parameters
//!   (the `_with` variants take `cov_p`, `invcov` and `df_constraints`).
//!
//! All three models take the response `y` as a `DVector<f64>` and the design
//! matrix `x` as a `DMatrix<f64>`. As with NumPy arrays in statsmodels, no
//! intercept is added: use [`crate::tools::add_constant`]. `fit()` returns a
//! [`RegressionResults`] (aliased as [`OlsResults`], [`WlsResults`] and
//! [`GlsResults`]) with the statsmodels attribute names (`params`, `bse`,
//! `tvalues`, `pvalues`, `rsquared`, `llf`, `aic`, ...).
//!
//! ```
//! use ferrometrics::regression::{CovType, Ols};
//! use ferrometrics::tools::add_constant;
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python:
//! //   X = sm.add_constant(x)
//! //   res = sm.OLS(y, X).fit()
//! //   robust = sm.OLS(y, X).fit(cov_type="HC3")
//! let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
//! let y = DVector::from_vec(vec![
//!     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
//! ]);
//! let model = Ols::new(y, add_constant(&x))?;
//!
//! let res = model.fit()?;
//! assert!((res.params[1] - 1.997_575_757_6).abs() < 1e-9);
//! assert!((res.bse[1] - 0.041_111_731_7).abs() < 1e-9);
//!
//! // Heteroskedasticity-robust standard errors; the estimates do not change.
//! let robust = model.fit_cov(CovType::Hc3)?;
//! assert_eq!(robust.params, res.params);
//! assert!((robust.bse[1] - 0.043_725_711_4).abs() < 1e-9);
//! # Ok(())
//! # }
//! ```

mod gls;
mod linear_model;
mod ols;
mod summary;
mod wls;

pub use gls::{Gls, GlsResults};
pub use linear_model::{ClusterOptions, CovType, RegressionResults};
pub use ols::{Ols, OlsResults};
pub use wls::{Wls, WlsResults};
