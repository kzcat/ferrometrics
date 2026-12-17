//! R-style model formulas (`statsmodels.formula.api`, patsy).
//!
//! ```
//! use ferrometrics::formula::{Column, DataFrame, ols};
//!
//! let df = DataFrame::from_columns([
//!     ("y", Column::float([1.0, 3.2, 2.9, 5.1, 7.2, 6.8])),
//!     ("x", Column::float([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
//!     ("g", Column::categorical(["a", "b", "a", "b", "a", "b"])),
//! ])
//! .unwrap();
//! let res = ols("y ~ x + C(g)", &df).unwrap().fit().unwrap();
//! assert_eq!(res.exog_names, ["Intercept", "C(g)[T.b]", "x"]);
//! println!("{}", res.summary());
//! ```
//!
//! Formulas follow [patsy](https://patsy.readthedocs.io/): column names and
//! column order of the design matrix are the same as in `patsy.dmatrices`
//! (for example categorical columns come before numeric ones), so results can
//! be compared with statsmodels coefficient by coefficient.
//!
//! Supported syntax:
//!
//! * `y ~ a + b`, `a:b` (interaction), `a*b` (`a + b + a:b`), `a/b`
//!   (`a + a:b`), `(a + b)**2`, grouping with parentheses, `-` to remove terms;
//! * `1`, `+ 0`, `- 1` to add or drop the intercept;
//! * `C(g)` and string, boolean or categorical columns: categorical factors
//!   use Treatment coding with the first level (in sorted order) as the
//!   reference, switching to full dummy coding where patsy does;
//! * Python-style expressions over columns: `np.log(x)`, `np.exp(x)`,
//!   `np.sqrt(x)`, `I(x ** 2)` and arithmetic (`+ - * / **`) inside them;
//! * rows with missing values (`NaN`, `None`) are dropped, like
//!   `missing='drop'`.
//!
//! Not supported: contrast arguments of `C()` (`Treatment(reference=...)`,
//! `Sum`, `Poly`), stateful transforms (`center`, `standardize`, `bs`, `cr`),
//! `Q()`, `%in%`, other functions, and categorical responses.

mod data;
mod design;
mod parse;
#[cfg(feature = "polars")]
mod polars_source;
mod pyexpr;

pub use data::{Column, DataFrame, DataSource};
pub use design::{DesignMatrices, DesignMatrix, dmatrices, dmatrix};

use crate::discrete::{Logit, Probit};
use crate::error::Result;
use crate::genmod::{Family, Glm};
use crate::regression::{Ols, Wls};
use nalgebra::DVector;

fn two_sided<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<DesignMatrices> {
    dmatrices(formula, data)
}

/// Ordinary least squares from a formula, like `statsmodels.formula.api.ols`.
///
/// The fitted results carry the design matrix column names in `exog_names`,
/// and `summary()` uses them.
pub fn ols<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Ols> {
    let d = two_sided(formula, data)?;
    Ols::new(d.y, d.x)?.with_names(d.y_name, d.x_names)
}

/// Weighted least squares from a formula, like
/// `statsmodels.formula.api.wls(formula, data, weights=weights)`.
///
/// `weights` has one entry per row of `data`. Rows with missing values in the
/// formula variables or in `weights` are dropped.
pub fn wls<D: DataSource + ?Sized>(formula: &str, data: &D, weights: &[f64]) -> Result<Wls> {
    let b = design::build(formula, data, true, &[weights])?;
    let (y_name, y) = b.y.expect("two-sided formula");
    let w = DVector::from_vec(b.extra.into_iter().next().expect("one extra array"));
    Wls::new(DVector::from_vec(y), b.x, w)?.with_names(y_name, b.names)
}

/// Generalized linear model from a formula, like `statsmodels.formula.api.glm`.
/// The family's default link is used; call [`Glm::link`] to change it.
pub fn glm<D: DataSource + ?Sized>(formula: &str, data: &D, family: Family) -> Result<Glm> {
    let d = two_sided(formula, data)?;
    Glm::new(d.y, d.x, family)?.with_names(d.y_name, d.x_names)
}

/// Logit model from a formula, like `statsmodels.formula.api.logit`.
/// The response must be numeric (0/1).
pub fn logit<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Logit> {
    let d = two_sided(formula, data)?;
    Logit::new(d.y, d.x)?.with_names(d.y_name, d.x_names)
}

/// Probit model from a formula, like `statsmodels.formula.api.probit`.
/// The response must be numeric (0/1).
pub fn probit<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Probit> {
    let d = two_sided(formula, data)?;
    Probit::new(d.y, d.x)?.with_names(d.y_name, d.x_names)
}
