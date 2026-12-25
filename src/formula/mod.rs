//! R-style model formulas (`statsmodels.formula.api`, patsy).
//!
//! The functions [`ols`], [`wls`], [`glm`], [`logit`] and [`probit`] return the
//! same model structs as the array API, with the response and column names filled
//! in from the formula. Fit them as usual; `summary()` shows the formula names.
//!
//! ```
//! use ferrometrics::formula::{Column, DataFrame, ols};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: smf.ols("y ~ x + C(g)", data=df).fit()
//! let df = DataFrame::from_columns([
//!     ("y", Column::float([1.0, 3.2, 2.9, 5.1, 7.2, 6.8])),
//!     ("x", Column::float([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
//!     ("g", Column::categorical(["a", "b", "a", "b", "a", "b"])),
//! ])?;
//! let res = ols("y ~ x + C(g)", &df)?.fit()?;
//! assert_eq!(res.exog_names, ["Intercept", "C(g)[T.b]", "x"]);
//! println!("{}", res.summary());
//! # Ok(())
//! # }
//! ```
//!
//! Contrasts, level order and stateful transforms use the patsy spelling:
//!
//! ```
//! use ferrometrics::formula::{Column, DataFrame, dmatrix};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: patsy.dmatrix("center(x) + C(g, Sum) + C(g, Treatment('b')):x", df)
//! let df = DataFrame::from_columns([
//!     ("x", Column::float([1.0, 2.0, 4.0, 7.0, 8.0, 10.0])),
//!     ("g", Column::categorical(["a", "b", "c", "a", "b", "c"])),
//! ])?;
//! let d = dmatrix("center(x) + C(g, Sum) + C(g, Treatment('b')):x", &df)?;
//! assert_eq!(
//!     d.names,
//!     [
//!         "Intercept",
//!         "C(g, Sum)[S.a]",
//!         "C(g, Sum)[S.b]",
//!         "center(x)",
//!         "C(g, Treatment('b'))[a]:x",
//!         "C(g, Treatment('b'))[b]:x",
//!         "C(g, Treatment('b'))[c]:x",
//!     ]
//! );
//! # Ok(())
//! # }
//! ```
//!
//! # New observations
//!
//! `dmatrix` returns the design it fitted in `design_info` (`dmatrices`: `x_design_info`).
//! [`build_design_matrices`] applies it to new rows with the levels, contrasts and the means
//! and standard deviations of `center(x)` and `standardize(x)` of the fitted data, as
//! `patsy.build_design_matrices` does; a level that was not in the fitted data is an error.
//!
//! ```
//! use ferrometrics::formula::{Column, DataFrame, build_design_matrices, dmatrix};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: d = patsy.dmatrix("C(g) + center(x)", train)
//! //         patsy.build_design_matrices([d.design_info], new)[0]
//! let train = DataFrame::from_columns([
//!     ("g", Column::categorical(["A", "B"])),
//!     ("x", Column::float([10.0, 20.0])),
//! ])?;
//! let design = dmatrix("C(g) + center(x)", &train)?;
//! let new = DataFrame::from_columns([
//!     ("g", Column::categorical(["B"])),
//!     ("x", Column::float([20.0])),
//! ])?;
//! let row = build_design_matrices(&design.design_info, &new)?;
//! assert_eq!(row.x.row(0).iter().copied().collect::<Vec<_>>(), [1.0, 1.0, 5.0]);
//! # Ok(())
//! # }
//! ```
//!
//! The results of [`ols`], [`wls`], [`glm`], [`logit`] and [`probit`] keep the design too, in
//! their `design_info` field (patsy's `model.data.design_info`): [`DesignInfo::term_names`] and
//! [`DesignInfo::term_name_slices`] give the terms of the formula and their columns, which
//! `wald_test_terms` and `t_test_pairwise` of the results use.
//!
//! # Polars data frames (feature `polars`)
//!
//! With the cargo feature enabled, a `polars::prelude::DataFrame` can be passed
//! wherever a [`DataFrame`] is accepted. Float and integer columns become numeric
//! columns, and string, boolean, categorical and enum columns become categorical
//! ones; `null` is a missing value.
//!
//! ```
//! # #[cfg(feature = "polars")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use ferrometrics::formula::ols;
//! use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
//!
//! // Python: smf.ols("y ~ x", data=df).fit(), with `df` a pandas data frame
//! let df = DataFrame::new_infer_height(vec![
//!     Series::new("y".into(), [1.0, 3.2, 2.9, 5.1, 7.2, 6.8]).into_column(),
//!     Series::new("x".into(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).into_column(),
//! ])?;
//! let res = ols("y ~ x", &df)?.fit()?;
//! assert_eq!(res.exog_names, ["Intercept", "x"]);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "polars"))]
//! # fn main() {}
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
//! * contrasts and level order in `C(g, contrast, levels=[...])`: `Treatment`,
//!   `Treatment(reference='b')` (a level, or a position for integers), `Sum`,
//!   `Sum(omit=...)`, `Helmert`, `Poly`, `Poly(scores=[...])` and `Diff`. A
//!   contrast switches to its full-rank form (`[mean]`, `[H.intercept]`,
//!   `.Constant`, ...) wherever patsy does, for example without an intercept
//!   or in an interaction whose lower-order term is missing;
//! * the stateful transforms `center(x)`, `standardize(x, center=True,
//!   rescale=True, ddof=0)` and its alias `scale(x)`. As in patsy, the mean
//!   and standard deviation are taken over all rows of the data, including
//!   rows that are dropped later for a missing value in another column, and a
//!   missing value inside `x` itself turns the whole transformed column into
//!   `NaN` (so every row is dropped);
//! * `Q('weird name')` for column names that are not Python identifiers;
//! * Python-style expressions over columns: `np.log(x)`, `np.exp(x)`,
//!   `np.sqrt(x)`, `I(x ** 2)` and arithmetic (`+ - * / **`) inside them;
//! * rows with missing values (`NaN`, `None`) are dropped, like
//!   `missing='drop'`;
//! * new observations from a fitted design: `build_design_matrices` (see above).
//!
//! Limits (every violation is an [`Error::Formula`] that names the requested size,
//! never a panic or an out-of-memory abort):
//!
//! * at most 20 000 tokens in a formula and 64 levels of nested parentheses or
//!   unary signs; one operand such as `np.log(...)` has at most 1 000 elements
//!   and 64 levels of nesting;
//! * a formula side expands to at most 10 000 terms (so `(a + b + ...) ** 8` over
//!   many variables is rejected), and a term has at most 16 factors;
//! * at most [`MAX_CATEGORICAL_FACTORS_IN_TERM`] categorical factors in one term
//!   (an interaction of `k` of them needs `2^k` subterms);
//! * at most [`MAX_DESIGN_CELLS`] cells (rows kept times columns) and
//!   [`MAX_DESIGN_COLUMNS`] columns in a design matrix, and a categorical factor
//!   whose contrast matrix would exceed [`MAX_DESIGN_CELLS`] (about 7 000 levels;
//!   `Poly` allows at most 500 levels);
//! * a response or design value that is infinite (for example `np.log(0)`) is an
//!   error. patsy passes it on and the model then fails; `NaN` still means
//!   "missing" and drops the row.
//!
//! Not supported: contrast matrices given as arrays, the splines `bs` and `cr`,
//! `%in%`, other functions, and categorical responses. patsy expands a string,
//! boolean or `C()` response into one column per level, and statsmodels'
//! `logit`, `probit` and `ols` reject that ("endog has evaluated to an array with
//! multiple columns"). This module returns an error naming the response in every
//! formula function. (`statsmodels.formula.api.glm` with the Binomial family
//! accepts a two-level response as `[successes, failures]` counts; that is not
//! supported here, so convert the response to 0/1 first.)

mod contrast;
mod data;
mod design;
mod parse;
#[cfg(feature = "polars")]
mod polars_source;
mod pyexpr;

pub use data::{Column, DataFrame, DataSource};
pub use design::{
    DesignInfo, DesignMatrices, DesignMatrix, MAX_CATEGORICAL_FACTORS_IN_TERM, MAX_DESIGN_CELLS,
    MAX_DESIGN_COLUMNS, build_design_matrices, dmatrices, dmatrix,
};

use crate::discrete::{Logit, Probit};
use crate::error::{Error, Result};
use crate::genmod::{Family, Glm, Link};
use crate::regression::{Ols, Wls};
use nalgebra::DVector;

fn two_sided<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<DesignMatrices> {
    dmatrices(formula, data)
}

/// Ordinary least squares from a formula, like `statsmodels.formula.api.ols`.
///
/// The fitted results carry the design matrix column names in `exog_names`,
/// and `summary()` uses them.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, ols};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.ols("y ~ C(g) + x", data=df).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
/// ])?;
/// let res = ols("y ~ C(g) + x", &df)?.fit()?;
///
/// // Column order follows patsy: categorical terms before numeric ones here.
/// assert_eq!(res.exog_names, ["Intercept", "C(g)[T.b]", "C(g)[T.c]", "x"]);
/// assert!((res.params[1] - 1.933_189_655_2).abs() < 1e-9);
/// assert!((res.bse[3] - 0.190_313_290_9).abs() < 1e-9);
/// assert!((res.rsquared - 0.826_681_126_6).abs() < 1e-9);
///
/// // An unknown variable is an error, not a panic.
/// assert!(ols("y ~ C(g) + z", &df).is_err());
/// # Ok(())
/// # }
/// ```
pub fn ols<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Ols> {
    let d = two_sided(formula, data)?;
    Ok(Ols::new(d.y, d.x)?
        .with_names(d.y_name, d.x_names)?
        .with_design_info(d.x_design_info))
}

/// Weighted least squares from a formula, like
/// `statsmodels.formula.api.wls(formula, data, weights=weights)`.
///
/// `weights` has one entry per row of `data`. Rows with missing values in the
/// formula variables or in `weights` are dropped.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, wls};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.wls("y ~ C(g) + x", data=df, weights=w).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
/// ])?;
/// let w = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
/// let res = wls("y ~ C(g) + x", &df, &w)?.fit()?;
/// assert!((res.params[0] - 5.187_445_360_1).abs() < 1e-9);
/// assert!((res.bse[0] - 0.314_689_345_2).abs() < 1e-9);
///
/// // One weight per row of the data.
/// assert!(wls("y ~ C(g) + x", &df, &w[..5]).is_err());
/// # Ok(())
/// # }
/// ```
pub fn wls<D: DataSource + ?Sized>(formula: &str, data: &D, weights: &[f64]) -> Result<Wls> {
    let b = design::build(formula, data, true, &[weights])?;
    let Some((y_name, y)) = b.y else {
        return Err(Error::Formula(
            "the formula has no left-hand side ('y ~ ...')".into(),
        ));
    };
    let Some(w) = b.extra.into_iter().next() else {
        return Err(Error::Formula("the weights were not evaluated".into()));
    };
    let w = DVector::from_vec(w);
    Ok(Wls::new(DVector::from_vec(y), b.x, w)?
        .with_names(y_name, b.names)?
        .with_design_info(b.info))
}

/// Generalized linear model from a formula, like `statsmodels.formula.api.glm`.
/// The family's default link is used; call [`Glm::link`] to change it.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, glm};
/// use ferrometrics::genmod::Family;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.glm("y ~ x", data=df, family=sm.families.Poisson()).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0])),
///     ("x", Column::float((1..=10).map(|i| 0.2 * f64::from(i)))),
/// ])?;
/// let res = glm("y ~ x", &df, Family::Poisson)?.fit()?;
/// assert_eq!(res.exog_names, ["Intercept", "x"]);
/// assert!((res.params[1] - 1.354_828_282).abs() < 1e-7);
/// assert!((res.deviance - 1.527_348_320_6).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
pub fn glm<D: DataSource + ?Sized>(formula: &str, data: &D, family: Family) -> Result<Glm> {
    let d = two_sided(formula, data)?;
    Ok(Glm::new(d.y, d.x, family)?
        .with_names(d.y_name, d.x_names)?
        .with_design_info(d.x_design_info))
}

/// Extra per-row inputs of a GLM formula, aligned with the rows of the data.
///
/// Rows with a missing (`NaN`) value in an extra array are dropped together with
/// the rows that have a missing value in the formula, like `missing='drop'`.
/// Every other value of `offset` must be finite and of `exposure` finite and
/// positive: an infinite offset, and a zero or negative exposure, are errors.
/// (statsmodels takes `log(exposure)`, so a negative exposure becomes `NaN` and
/// the row is silently dropped there; this crate refuses to drop data that way.)
///
/// The struct is `#[non_exhaustive]` so that more inputs can be added: start from
/// [`GlmExtras::new`] and use the builder methods.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct GlmExtras<'a> {
    /// Added to the linear predictor (`offset=` in statsmodels).
    pub offset: Option<&'a [f64]>,
    /// `exposure=` in statsmodels: `ln(exposure)` is added to the linear
    /// predictor. Like statsmodels, this needs the log link, and an error is
    /// returned for a family whose default link is another one (pass
    /// `offset = ln(exposure)` and call [`Glm::link`] instead).
    pub exposure: Option<&'a [f64]>,
}

impl<'a> GlmExtras<'a> {
    /// No offset and no exposure.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `offset` array (one value per row of the data).
    pub fn offset(mut self, offset: &'a [f64]) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Set the `exposure` array (one value per row of the data).
    pub fn exposure(mut self, exposure: &'a [f64]) -> Self {
        self.exposure = Some(exposure);
        self
    }
}

/// Generalized linear model from a formula with an offset and/or exposure,
/// like `statsmodels.formula.api.glm(formula, data, family=..., offset=...,
/// exposure=...)`.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, GlmExtras, glm_with};
/// use ferrometrics::genmod::Family;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.glm("y ~ x", data=df, family=sm.families.Poisson(), exposure=t).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([1.0, 3.0, 2.0, 6.0, 9.0, 8.0])),
///     ("x", Column::float([0.0, 1.0, 0.5, 1.5, 2.0, 1.2])),
/// ])?;
/// let t = [1.0, 2.0, 1.0, 3.0, 4.0, 2.0];
/// let extras = GlmExtras::new().exposure(&t);
/// let res = glm_with("y ~ x", &df, Family::Poisson, &extras)?.fit()?;
/// assert_eq!(res.exog_names, ["Intercept", "x"]);
///
/// // The exposure needs one value per row.
/// let short = GlmExtras::new().exposure(&t[..3]);
/// assert!(glm_with("y ~ x", &df, Family::Poisson, &short).is_err());
/// # Ok(())
/// # }
/// ```
pub fn glm_with<D: DataSource + ?Sized>(
    formula: &str,
    data: &D,
    family: Family,
    extras: &GlmExtras,
) -> Result<Glm> {
    let n = data.height();
    for (what, arr) in [("offset", extras.offset), ("exposure", extras.exposure)] {
        if let Some(a) = arr
            && a.len() != n
        {
            return Err(Error::InvalidInput(format!(
                "{what} has {} values but the data has {n} rows",
                a.len()
            )));
        }
    }
    if let Some(a) = extras.offset
        && let Some(i) = a.iter().position(|v| v.is_infinite())
    {
        return Err(Error::InvalidInput(format!(
            "offset[{i}] is infinite ({})",
            a[i]
        )));
    }
    if let Some(a) = extras.exposure
        && let Some(i) = a
            .iter()
            .position(|v| !v.is_nan() && !(v.is_finite() && *v > 0.0))
    {
        return Err(Error::InvalidInput(format!(
            "exposure must be positive and finite (or NaN for a missing row), but exposure[{i}] is {}",
            a[i]
        )));
    }
    if extras.exposure.is_some() && family.default_link() != Link::Log {
        return Err(Error::InvalidInput(
            "exposure can only be used with the log link function".into(),
        ));
    }
    // statsmodels takes the log of the exposure first and adds it to the offset;
    // a NaN in either drops the row.
    let combined: Option<Vec<f64>> = match (extras.offset, extras.exposure) {
        (None, None) => None,
        (o, e) => Some(
            (0..n)
                .map(|i| o.map_or(0.0, |o| o[i]) + e.map_or(0.0, |e| e[i].ln()))
                .collect(),
        ),
    };
    let b = match &combined {
        Some(c) => design::build(formula, data, true, &[c.as_slice()])?,
        None => design::build(formula, data, true, &[])?,
    };
    let Some((y_name, y)) = b.y else {
        return Err(Error::Formula(
            "the formula has no left-hand side ('y ~ ...')".into(),
        ));
    };
    let mut model = Glm::new(DVector::from_vec(y), b.x, family)?
        .with_names(y_name, b.names)?
        .with_design_info(b.info);
    if let Some(off) = b.extra.into_iter().next() {
        model = model.offset(DVector::from_vec(off))?;
    }
    Ok(model)
}

/// Logit model from a formula, like `statsmodels.formula.api.logit`.
/// The response must be numeric (0/1).
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, logit};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.logit("y ~ x", data=df).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])),
///     ("x", Column::float((1..=12).map(f64::from))),
/// ])?;
/// let res = logit("y ~ x", &df)?.fit()?;
/// assert_eq!(res.exog_names, ["Intercept", "x"]);
/// assert!((res.params[1] - 0.592_559_521_1).abs() < 1e-7);
/// assert!((res.llf - -5.027_135_214_5).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
pub fn logit<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Logit> {
    let d = two_sided(formula, data)?;
    Ok(Logit::new(d.y, d.x)?
        .with_names(d.y_name, d.x_names)?
        .with_design_info(d.x_design_info))
}

/// Probit model from a formula, like `statsmodels.formula.api.probit`.
/// The response must be numeric (0/1).
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, probit};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.probit("y ~ x", data=df).fit()
/// let df = DataFrame::from_columns([
///     ("y", Column::float([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])),
///     ("x", Column::float((1..=12).map(f64::from))),
/// ])?;
/// let res = probit("y ~ x", &df)?.fit()?;
/// assert!((res.params[1] - 0.358_299_387_7).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
pub fn probit<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<Probit> {
    let d = two_sided(formula, data)?;
    Ok(Probit::new(d.y, d.x)?
        .with_names(d.y_name, d.x_names)?
        .with_design_info(d.x_design_info))
}
