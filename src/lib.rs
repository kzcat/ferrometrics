//! Statistical models for Rust whose results match Python's
//! [statsmodels](https://www.statsmodels.org/).
//!
//! ferrometrics reimplements the estimation and inference parts of statsmodels
//! that are used most often (linear regression, generalized linear models,
//! logit and probit, ANOVA, regression diagnostics, time series tests and
//! ARIMA/SARIMAX models, and patsy-style formulas) in pure Rust. The goal is
//! that the numbers agree with statsmodels: every model is tested against
//! reference values produced by statsmodels itself (the fixtures in
//! `tests/fixtures` are written by `tools/gen_fixtures.py`).
//!
//! This is an independent project. It is not affiliated with, endorsed by or
//! part of statsmodels or its developers; "statsmodels" is named here only to
//! say which results the numbers are compared with.
//!
//! # Getting started
//!
//! Add the crate and `nalgebra`, whose `DMatrix<f64>` and `DVector<f64>` are
//! used for the design matrix and the response:
//!
//! ```toml
//! [dependencies]
//! ferrometrics = "0.1"
//! nalgebra = "0.35"
//! ```
//!
//! A first regression, next to the Python it mirrors:
//!
//! ```
//! use ferrometrics::{regression::Ols, tools::add_constant};
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: res = sm.OLS(y, sm.add_constant(x)).fit()
//! let x = DMatrix::from_column_slice(5, 1, &[1.0, 2.0, 3.0, 4.0, 5.0]);
//! let y = DVector::from_vec(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
//! let res = Ols::new(y, add_constant(&x))?.fit()?;
//! println!("{} {} {}", res.params, res.pvalues, res.rsquared);
//! assert!(res.rsquared > 0.99);
//! # Ok(())
//! # }
//! ```
//!
//! # Where to find what
//!
//! | statsmodels | ferrometrics |
//! |---|---|
//! | `sm.OLS`, `sm.WLS`, `sm.GLS` and `.fit()` | [`regression::Ols`], [`regression::Wls`], [`regression::Gls`], giving [`regression::RegressionResults`] |
//! | `fit(cov_type="HC3")`, `"HAC"`, `get_robustcov_results` | [`regression::CovType`], `fit_cov`, [`regression::RegressionResults::get_robustcov_results`] |
//! | `fit(cov_type="cluster", cov_kwds={"groups": g})`, `get_robustcov_results("cluster", groups=g)` | [`regression::ClusterOptions`], `fit_cluster`, [`regression::RegressionResults::get_robustcov_results_cluster`] |
//! | `results.summary()` | [`regression::RegressionResults::summary`], [`genmod::GlmResults::summary`] |
//! | `sm.GLM`, `sm.families`, `sm.families.links` | [`genmod::Glm`], [`genmod::Family`], [`genmod::Link`] |
//! | `sm.Logit`, `sm.Probit` | [`discrete::Logit`], [`discrete::Probit`] |
//! | `statsmodels.stats.anova.anova_lm` | [`stats::anova`] |
//! | `het_breuschpagan`, `het_white` | [`stats::diagnostic`] |
//! | `durbin_watson`, `jarque_bera`, `omni_normtest` | [`stats::stattools`] |
//! | `variance_inflation_factor` | [`stats::outliers_influence`] |
//! | `ttest_ind`, `ztest` | [`stats::weightstats`] |
//! | `multipletests` | [`stats::multitest`] |
//! | `proportion_confint`, `proportions_ztest` | [`stats::proportion`] |
//! | `acf`, `pacf`, `adfuller`, `kpss`, `acorr_ljungbox` | [`tsa`] |
//! | `AutoReg`, `ARIMA`, `SARIMAX` | [`tsa::AutoReg`], [`tsa::Arima`], [`tsa::Sarimax`] |
//! | `statsmodels.formula.api`, `patsy.dmatrices` | [`formula`] |
//! | `lowess` | [`nonparametric::lowess`] |
//! | `sm.add_constant` | [`tools::add_constant`] |
//!
//! # Array API and formula API
//!
//! The array API takes data directly. Regression-type models take the
//! response as a `DVector<f64>` and the design matrix as a `DMatrix<f64>`;
//! like `sm.OLS` with NumPy arrays, they do not add an intercept, so call
//! [`tools::add_constant`] if you want one. Time series functions take `&[f64]`.
//! Parameters are named `const`, `x1`, `x2`, ... as in statsmodels.
//!
//! The formula API in [`formula`] builds the same model structs from a
//! patsy-style formula and a [`formula::DataFrame`] (or a Polars data frame,
//! see below). The intercept is added by the formula and the coefficients are
//! named after the formula terms (`Intercept`, `C(g)[T.b]`, ...). Fitting,
//! results and `summary()` are the same as for the array API.
//!
//! ```
//! use ferrometrics::formula::{self, Column, DataFrame};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: smf.ols("y ~ x", data=df).fit()
//! let df = DataFrame::from_columns([
//!     ("y", Column::float([2.1, 3.9, 6.2, 7.8, 10.1])),
//!     ("x", Column::float([1.0, 2.0, 3.0, 4.0, 5.0])),
//! ])?;
//! let res = formula::ols("y ~ x", &df)?.fit()?;
//! assert_eq!(res.exog_names, ["Intercept", "x"]);
//! # Ok(())
//! # }
//! ```
//!
//! # Errors, not panics
//!
//! No public function panics on invalid input. Empty data, mismatched shapes,
//! NaN or infinite values, out-of-domain arguments (an `alpha` outside
//! (0, 1), a non-positive weight or variance, ...) and degenerate fits return
//! an [`Error`]. An `Ok` result does not contain NaN or infinite numbers
//! caused by invalid input. A field is NaN only where statsmodels also returns
//! NaN for valid input (for example the F statistic of a model with only a
//! constant); the documentation of the field says so.
//!
//! ```
//! use ferrometrics::{Error, regression::Ols};
//! use nalgebra::{DMatrix, DVector};
//!
//! let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
//! let x = DMatrix::from_column_slice(4, 1, &[1.0, 1.0, 1.0, 1.0]);
//! // Three responses but four design rows.
//! assert!(matches!(
//!     Ols::new(y, x),
//!     Err(Error::DimensionMismatch { y: 3, x: 4 })
//! ));
//! ```
//!
//! Every function returns [`Result`], an alias of `std::result::Result<_, Error>`,
//! so `?` works in code that returns `ferrometrics::Result<T>`. The examples in
//! this documentation use a hidden `fn main() -> ferrometrics::Result<()>`
//! wrapper for that reason.
//!
//! # Differences from statsmodels
//!
//! The numbers agree with statsmodels 0.14.6: the parity tests use a relative
//! tolerance of 1e-7 by default and 1e-8 for GLM and Logit/Probit. A few fields
//! use a looser bound, each justified next to its constant: those where
//! statsmodels itself is measurably less accurate (for example the HAC
//! covariance of the ill-conditioned Longley data or the Tweedie
//! log-likelihood), and ARIMA/SARIMAX estimates from this crate's own
//! optimizer, whose likelihood at statsmodels' parameters is checked at 1e-7.
//! The API differs in the following ways.
//!
//! * Where statsmodels returns NaN or infinity for a degenerate input, this
//!   crate usually returns an [`Error`] (for example a constant series, a
//!   zero WLS weight or a perfectly fitting model). Each such case is
//!   documented on the function; search the documentation for "statsmodels
//!   returns" and "Divergence from statsmodels".
//! * Results are structs with public fields (`res.params`, `res.bse`,
//!   `res.pvalues`, ...) and methods for quantities that take an argument
//!   (`res.conf_int(0.05)?`). Public result structs are `#[non_exhaustive]`.
//! * Type names use Rust casing (`Hc0`, `Hac`, `Ols`). Covariance types are
//!   enums ([`regression::CovType`], [`genmod::CovType`]) rather than strings.
//! * `summary()` returns a `String` that follows the layout of statsmodels'
//!   text summary but is not identical: date and time rows and the omnibus
//!   test are left out.
//! * Formulas support a documented subset of patsy; see [`formula`].
//! * There is no pandas. Names come from formulas, or default to `y`, `const`
//!   and `x1`, `x2`, ... for arrays (see [`regression::Ols::with_names`]).
//!
//! # Feature flags
//!
//! * `polars` (off by default): the formula API also accepts a
//!   `polars::prelude::DataFrame` as data source. The rest of the crate does
//!   not depend on Polars.
//!
//! The default features compile with Rust 1.90 or newer.

#![warn(missing_docs)]

pub mod discrete;
pub mod error;
pub mod formula;
pub mod genmod;
mod linalg;
pub mod nonparametric;
pub mod regression;
pub mod stats;
pub mod tools;
pub mod tsa;
mod validate;

pub use error::{Error, Result};

/// The `nalgebra` version whose `DMatrix` / `DVector` the API takes and returns.
/// Use `ferrometrics::nalgebra` to avoid a version mismatch.
pub use nalgebra;
/// The `polars` version accepted by the formula API (feature `polars`).
#[cfg(feature = "polars")]
pub use polars;
