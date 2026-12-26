//! Analysis of variance tables for OLS fits (`statsmodels.stats.anova`).
//!
//! statsmodels derives the terms from a patsy formula. Here the caller lists
//! each term explicitly as a group of design-matrix columns, or takes them from a
//! model fitted with the [`formula`](crate::formula) functions.
//!
//! * [`anova_lm`] / [`anova_lm_robust`]: one model, type I, II or III sums of squares.
//! * [`anova_lm_results`] / [`anova_terms`]: the same for a formula-fitted
//!   [`RegressionResults`], with the terms read from its design.
//! * [`anova_lm_models`]: nested F tests across several fitted models.
//!
//! ```
//! use ferrometrics::stats::anova::{AnovaTerm, AnovaType, anova_lm};
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: sm.stats.anova_lm(smf.ols("y ~ C(g) + x", df).fit(), typ=2)
//! let g = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
//! let x = [0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1];
//! let y = DVector::from_vec(vec![
//!     4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1,
//! ]);
//! // Columns: intercept, dummies for groups 1 and 2, covariate.
//! let design = DMatrix::from_fn(12, 4, |i, j| match j {
//!     0 => 1.0,
//!     1 => f64::from(g[i] == 1),
//!     2 => f64::from(g[i] == 2),
//!     _ => x[i],
//! });
//! let terms = [
//!     AnovaTerm::new("C(g)", vec![1, 2], &["g"]),
//!     AnovaTerm::new("x", vec![3], &["x"]),
//! ];
//! let table = anova_lm(&y, &design, &terms, AnovaType::II)?;
//! assert_eq!(table.rows[0].name, "C(g)");
//! assert!((table.rows[0].f_value - 19.019_652).abs() < 1e-5);
//! assert!((table.rows[0].pvalue - 0.000_912).abs() < 1e-6);
//! assert_eq!(table.rows[2].name, "Residual");
//! # Ok(())
//! # }
//! ```

use nalgebra::{DMatrix, DVector};

use super::f_sf;
use crate::error::{Error, Result};
use crate::regression::{CovType, Ols, RegressionResults};

/// One term of the model: a named group of design-matrix columns.
#[derive(Debug, Clone, PartialEq)]
pub struct AnovaTerm {
    /// Row label in the table (e.g. `"C(A):C(B)"`).
    pub name: String,
    /// Indices of the design-matrix columns that belong to this term.
    pub columns: Vec<usize>,
    /// Names of the factors in the term (`["A"]`, `["A", "B"]` for an
    /// interaction). Used by type II to find terms that contain this one.
    pub factors: Vec<String>,
}

impl AnovaTerm {
    /// Build a term from its name, columns and factor names.
    pub fn new(name: &str, columns: Vec<usize>, factors: &[&str]) -> Self {
        Self {
            name: name.to_string(),
            columns,
            factors: factors.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// Type of sums of squares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnovaType {
    /// Sequential sums of squares, in the order the terms are given.
    I,
    /// Each term adjusted for all terms that do not contain it.
    II,
    /// Each term adjusted for all other terms, tested with a Wald F test that
    /// the term's coefficients are zero. The result depends on the contrast
    /// coding of the design (use sum coding for meaningful tests of main effects).
    ///
    /// Like statsmodels, the table has a row for every term in `terms`, so pass
    /// an `"Intercept"` term (the constant column, no factors) to get its row.
    III,
}

/// One row of the ANOVA table.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AnovaRow {
    /// Term name, or `"Residual"` for the last row.
    pub name: String,
    /// Degrees of freedom (number of columns of the term).
    pub df: f64,
    /// Sum of squares (`sum_sq`).
    pub sum_sq: f64,
    /// `sum_sq / df` (`mean_sq`).
    pub mean_sq: f64,
    /// F statistic; NaN for the residual row.
    pub f_value: f64,
    /// p-value of the F statistic (`PR(>F)`); NaN for the residual row.
    pub pvalue: f64,
}

/// ANOVA table: one row per term followed by the `Residual` row.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AnovaTable {
    /// Table rows; the last one is the residual.
    pub rows: Vec<AnovaRow>,
}

/// Residual sum of squares of the regression of `y` on the given columns of `x`.
fn ssr_subset(y: &DVector<f64>, x: &DMatrix<f64>, cols: &[usize]) -> Result<f64> {
    if cols.is_empty() {
        return Ok(y.norm_squared());
    }
    let sub = x.select_columns(cols.iter());
    Ok(Ols::new(y.clone(), sub)?.fit()?.ssr)
}

/// ANOVA table for an OLS fit of `y` on `x`, like `statsmodels.stats.anova.anova_lm`
/// for a single model with `typ=1`, `2` or `3`.
///
/// Columns of `x` that belong to no term (typically the intercept) are always kept
/// in the model and get no row. Degrees of freedom of a term are its number of
/// columns, so the design must have full column rank. See [`AnovaType::III`] for
/// how to get an intercept row.
///
/// Returns [`Error::InvalidInput`] if
/// * a term has no columns, a column index is out of range, or a column belongs
///   to more than one term;
/// * `x` is rank deficient. statsmodels reports `df` as the number of columns
///   even then, and its sums of squares depend on QR round-off, so the table
///   would be meaningless. Drop the redundant columns first;
/// * the model fits the data exactly (`ssr = 0`), where the F statistics are
///   infinite or NaN in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::anova::{AnovaTerm, AnovaType, anova_lm};
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.stats.anova_lm(smf.ols("y ~ C(g) + x", df).fit(), typ=1)
/// let g = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
/// let x = [0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1];
/// let y = DVector::from_vec(vec![
///     4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1,
/// ]);
/// // Columns: intercept, dummies for groups 1 and 2, covariate. Terms list
/// // the columns that belong to each factor; the intercept belongs to none.
/// let design = DMatrix::from_fn(12, 4, |i, j| match j {
///     0 => 1.0,
///     1 => f64::from(g[i] == 1),
///     2 => f64::from(g[i] == 2),
///     _ => x[i],
/// });
/// let terms = [
///     AnovaTerm::new("C(g)", vec![1, 2], &["g"]),
///     AnovaTerm::new("x", vec![3], &["x"]),
/// ];
/// let table = anova_lm(&y, &design, &terms, AnovaType::I)?;
///
/// // One row per term, then "Residual".
/// let names: Vec<&str> = table.rows.iter().map(|r| r.name.as_str()).collect();
/// assert_eq!(names, ["C(g)", "x", "Residual"]);
/// assert_eq!(table.rows[0].df, 2.0);
/// assert!((table.rows[0].sum_sq - 7.221_667).abs() < 1e-6);
/// assert!((table.rows[0].f_value - 18.582_300).abs() < 1e-5);
/// assert!((table.rows[1].pvalue - 0.348_170).abs() < 1e-6);
/// assert!((table.rows[2].sum_sq - 1.554_526).abs() < 1e-6);
/// // The residual row has no F statistic.
/// assert!(table.rows[2].f_value.is_nan());
/// # Ok(())
/// # }
/// ```
pub fn anova_lm(
    y: &DVector<f64>,
    x: &DMatrix<f64>,
    terms: &[AnovaTerm],
    typ: AnovaType,
) -> Result<AnovaTable> {
    anova_lm_robust(y, x, terms, typ, None)
}

/// Like [`anova_lm`] with the `robust` option of statsmodels: the Wald F tests of
/// type II and III use a heteroskedasticity-robust covariance of the parameters.
///
/// `robust` is `None` (classical covariance, also written
/// [`CovType::NonRobust`]) or one of [`CovType::Hc0`] to [`CovType::Hc3`]
/// (statsmodels' `robust="hc0"`..`"hc3"`); other values are an error. Type I ignores `robust`, as in statsmodels. Type II with `robust`
/// builds the same hypotheses as statsmodels (the part of the term orthogonal to
/// the higher-order terms that contain it, under the robust covariance).
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::CovType;
/// use ferrometrics::stats::anova::{AnovaTerm, AnovaType, anova_lm_robust};
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.stats.anova_lm(model, typ=2, robust="hc3")
/// let g = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
/// let x = [0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1];
/// let y = DVector::from_vec(vec![
///     4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1,
/// ]);
/// let design = DMatrix::from_fn(12, 4, |i, j| match j {
///     0 => 1.0,
///     1 => f64::from(g[i] == 1),
///     2 => f64::from(g[i] == 2),
///     _ => x[i],
/// });
/// let terms = [
///     AnovaTerm::new("C(g)", vec![1, 2], &["g"]),
///     AnovaTerm::new("x", vec![3], &["x"]),
/// ];
/// let table = anova_lm_robust(&y, &design, &terms, AnovaType::II, Some(CovType::Hc3))?;
/// assert!((table.rows[0].f_value - 15.071_715).abs() < 1e-5);
/// assert!((table.rows[0].pvalue - 0.001_935).abs() < 1e-6);
///
/// // Only HC0 to HC3 are accepted.
/// let hac = CovType::Hac { maxlags: 1, use_correction: false };
/// assert!(anova_lm_robust(&y, &design, &terms, AnovaType::II, Some(hac)).is_err());
/// # Ok(())
/// # }
/// ```
pub fn anova_lm_robust(
    y: &DVector<f64>,
    x: &DMatrix<f64>,
    terms: &[AnovaTerm],
    typ: AnovaType,
    robust: Option<CovType>,
) -> Result<AnovaTable> {
    anova_core(y, x, terms, typ, robust, None)
}

/// The terms of a formula-fitted result, in the order of its design, as [`anova_lm`] takes
/// them: names, columns and factor names come from
/// [`RegressionResults::design_info`], like statsmodels reads them from
/// `res.model.data.design_info`.
///
/// The list is the set of rows of statsmodels' table for `typ`: the `Intercept` term (the
/// term without factors) is left out for [`AnovaType::I`] and [`AnovaType::II`] and comes
/// first for [`AnovaType::III`], as in `anova_lm(res, typ=...)`. A formula without an
/// intercept has no such term.
///
/// Returns [`Error::InvalidInput`] if `res` has no design (it was not fitted from a
/// formula) or the design does not match the parameters of `res`.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, ols};
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::anova::{AnovaType, anova_terms};
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: smf.ols("y ~ C(g) * x", df).fit().model.data.design_info.terms
/// let df = DataFrame::from_columns([
///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
/// ])?;
/// let res = ols("y ~ C(g) * x", &df)?.fit()?;
///
/// let terms = anova_terms(&res, AnovaType::II)?;
/// assert_eq!(terms.len(), 3);
/// assert_eq!(terms[2].name, "C(g):x");
/// assert_eq!(terms[2].columns, [4, 5]);
/// assert_eq!(terms[2].factors, ["C(g)", "x"]);
/// // Type III also has the Intercept row.
/// assert_eq!(anova_terms(&res, AnovaType::III)?[0].name, "Intercept");
///
/// // A result without a formula has no terms.
/// let x = DMatrix::from_column_slice(4, 1, &[1.0, 2.0, 3.0, 5.0]);
/// let y = DVector::from_vec(vec![1.0, 2.0, 4.0, 3.0]);
/// let plain = Ols::new(y, add_constant(&x))?.fit()?;
/// assert!(anova_terms(&plain, AnovaType::I).is_err());
/// # Ok(())
/// # }
/// ```
pub fn anova_terms(res: &RegressionResults, typ: AnovaType) -> Result<Vec<AnovaTerm>> {
    let Some(info) = res.design_info.as_ref() else {
        return Err(Error::InvalidInput(
            "the result has no formula design (design_info is None); fit the model with the \
             formula functions, or pass the terms to anova_lm"
                .into(),
        ));
    };
    let slices = info.term_name_slices();
    let k = res.params.len();
    if slices.last().map_or(0, |(_, r)| r.end) != k {
        return Err(Error::InvalidInput(format!(
            "the design of the result covers {} columns but the model has {k} parameters",
            slices.last().map_or(0, |(_, r)| r.end)
        )));
    }
    let mut terms = Vec::with_capacity(slices.len());
    for ((name, range), (_, factors)) in slices.into_iter().zip(info.term_factors()) {
        // patsy's INTERCEPT is the term without factors.
        if factors.is_empty() && typ != AnovaType::III {
            continue;
        }
        terms.push(AnovaTerm {
            name: name.to_string(),
            columns: range.collect(),
            factors: factors.into_iter().map(str::to_string).collect(),
        });
    }
    Ok(terms)
}

/// ANOVA table of a formula-fitted regression, like `sm.stats.anova_lm(res, typ=...,
/// robust=...)`: the terms are read from the design of `res` ([`anova_terms`]), so
/// nothing is listed by hand.
///
/// The table has a row per term in the order of the formula's design, then `Residual`;
/// the `Intercept` row appears for type III only. `res` can come from `ols` or `wls` of
/// [`formula`](crate::formula) (a weighted fit is tested on the whitened data, as in
/// statsmodels).
///
/// Type I of a weighted fit (`wls`) is an `Err`: statsmodels computes its sums of squares
/// from the unweighted data but divides by the weighted residual scale, so the table is
/// not the table of any weighted model. Types II and III of a weighted fit follow
/// statsmodels (whitened data).
///
/// `robust` is as in [`anova_lm_robust`]. Without it, the Wald tests of type II and III use
/// the covariance of `res` (`res.cov_params()`), so a result from
/// [`get_robustcov_results`](RegressionResults::get_robustcov_results) is tested with its
/// own covariance, as statsmodels does after `fit(cov_type=...)`. Type I does not use a
/// covariance.
///
/// Returns [`Error::InvalidInput`] if `res` has no design, for type I of a weighted fit,
/// and in the cases of [`anova_lm`] (a rank-deficient design, a perfect fit).
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, ols};
/// use ferrometrics::stats::anova::{AnovaType, anova_lm_results};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.stats.anova_lm(smf.ols("y ~ C(g) + x", df).fit(), typ=2)
/// let df = DataFrame::from_columns([
///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
/// ])?;
/// let res = ols("y ~ C(g) + x", &df)?.fit()?;
/// let table = anova_lm_results(&res, AnovaType::II, None)?;
///
/// let names: Vec<&str> = table.rows.iter().map(|r| r.name.as_str()).collect();
/// assert_eq!(names, ["C(g)", "x", "Residual"]);
/// assert!((table.rows[0].f_value - 19.019_652).abs() < 1e-5);
/// assert!((table.rows[0].pvalue - 0.000_912).abs() < 1e-6);
/// # Ok(())
/// # }
/// ```
pub fn anova_lm_results(
    res: &RegressionResults,
    typ: AnovaType,
    robust: Option<CovType>,
) -> Result<AnovaTable> {
    let terms = anova_terms(res, typ)?;
    if typ == AnovaType::I && res.model != "OLS" {
        return Err(Error::InvalidInput(format!(
            "type I of a {} fit is not supported: statsmodels sums the squares of the \
             unweighted effects and divides them by the weighted residual scale, so its \
             table matches no weighted model (anova1_lm_single: \"these need to take \
             into account weights\")",
            res.model
        )));
    }
    // A weighted fit is an OLS fit of the whitened data, and `wexog` is the design the
    // fit used: statsmodels' effects, ssr and covariances all refer to it.
    let x = &res.wexog;
    let y = x * &res.params + &res.wresid;
    let fitted_cov = (res.cov_type != CovType::NonRobust).then_some(&res.cov_params);
    anova_core(&y, x, &terms, typ, robust, fitted_cov)
}

/// The table of [`anova_lm_robust`]. `fitted_cov` is the covariance of a fitted result
/// that is not the classical one: statsmodels' type II and III tests use
/// `res.cov_params()` when `robust` is not given, so a result fitted with `cov_type="HC1"`
/// is tested with HC1.
fn anova_core(
    y: &DVector<f64>,
    x: &DMatrix<f64>,
    terms: &[AnovaTerm],
    typ: AnovaType,
    robust: Option<CovType>,
    fitted_cov: Option<&DMatrix<f64>>,
) -> Result<AnovaTable> {
    if let Some(c) = robust
        && !matches!(
            c,
            CovType::NonRobust | CovType::Hc0 | CovType::Hc1 | CovType::Hc2 | CovType::Hc3
        )
    {
        return Err(Error::InvalidInput(format!(
            "robust must be HC0, HC1, HC2 or HC3, got {}",
            c.name()
        )));
    }
    let robust = robust.filter(|c| *c != CovType::NonRobust);

    crate::validate::check_design(y, x)?;
    let k = x.ncols();
    let mut in_term = vec![false; k];
    for t in terms {
        if t.columns.is_empty() {
            return Err(Error::InvalidInput(format!(
                "term {} has no columns",
                t.name
            )));
        }
        for &c in &t.columns {
            if c >= k {
                return Err(Error::InvalidInput(format!(
                    "term {} refers to column {c} but x has {k} columns",
                    t.name
                )));
            }
            if in_term[c] {
                return Err(Error::InvalidInput(format!(
                    "column {c} belongs to more than one term"
                )));
            }
            in_term[c] = true;
        }
    }
    let base: Vec<usize> = (0..k).filter(|c| !in_term[*c]).collect();

    let rank = crate::tools::matrix_rank(x)?;
    if rank < k {
        return Err(Error::InvalidInput(format!(
            "the design matrix is rank deficient (rank {rank} for {k} columns); \
             remove the redundant columns before computing an ANOVA table"
        )));
    }
    let full = Ols::new(y.clone(), x.clone())?.fit()?;
    let resid_scale = full.ssr / full.df_resid;
    if resid_scale <= 0.0 {
        return Err(Error::InvalidInput(
            "the model fits the data exactly (zero residual sum of squares), \
             so the F statistics are undefined"
                .into(),
        ));
    }

    // (df, sum_sq, f_value) per term.
    let mut stats: Vec<(f64, f64, f64)> = Vec::with_capacity(terms.len());
    match typ {
        AnovaType::I => {
            let mut cols = base.clone();
            let mut prev = ssr_subset(y, x, &cols)?;
            for t in terms {
                cols.extend(&t.columns);
                let cur = ssr_subset(y, x, &cols)?;
                let ss = prev - cur;
                let df = t.columns.len() as f64;
                stats.push((df, ss, ss / df / resid_scale));
                prev = cur;
            }
        }
        AnovaType::II if robust.is_none() && fitted_cov.is_none() => {
            for (i, t) in terms.iter().enumerate() {
                let mut with = base.clone();
                for (j, o) in terms.iter().enumerate() {
                    if j == i || !contains_term(t, o) {
                        with.extend(&o.columns);
                    }
                }
                let without: Vec<usize> = with
                    .iter()
                    .copied()
                    .filter(|c| !t.columns.contains(c))
                    .collect();
                let ss = ssr_subset(y, x, &without)? - ssr_subset(y, x, &with)?;
                let df = t.columns.len() as f64;
                stats.push((df, ss, ss / df / resid_scale));
            }
        }
        AnovaType::II | AnovaType::III => {
            let cov = match robust {
                Some(c) => full.get_robustcov_results(c, None)?.cov_params,
                None => fitted_cov.unwrap_or(&full.cov_params).clone(),
            };
            for t in terms {
                let (df, f) = if typ == AnovaType::III {
                    let n = t.columns.len();
                    (
                        n as f64,
                        wald_f(&full.params, &cov, &t.columns, &identity(n))?,
                    )
                } else {
                    let (df, rot, idx) = type2_hypothesis(&cov, terms, t)?;
                    (df, wald_f(&full.params, &cov, &idx, &rot)?)
                };
                // statsmodels backs the sum of squares out of the F statistic.
                stats.push((df, f * df * resid_scale, f));
            }
        }
    }

    let mut rows = Vec::with_capacity(terms.len() + 1);
    for (t, (df, ss, f_value)) in terms.iter().zip(stats) {
        rows.push(AnovaRow {
            name: t.name.clone(),
            df,
            sum_sq: ss,
            mean_sq: ss / df,
            f_value,
            pvalue: f_sf(f_value, df, full.df_resid)?,
        });
    }
    rows.push(AnovaRow {
        name: "Residual".to_string(),
        df: full.df_resid,
        sum_sq: full.ssr,
        mean_sq: resid_scale,
        f_value: f64::NAN,
        pvalue: f64::NAN,
    });
    Ok(AnovaTable { rows })
}

/// True if `o` has all factors of `t` and more (a higher-order term containing `t`).
fn contains_term(t: &AnovaTerm, o: &AnovaTerm) -> bool {
    o.factors.len() > t.factors.len() && t.factors.iter().all(|f| o.factors.contains(f))
}

fn identity(n: usize) -> DMatrix<f64> {
    DMatrix::identity(n, n)
}

/// Wald F statistic for `H0: R b = 0` where `R` is `rot' * E[idx]`, i.e. `rot`
/// (`idx.len()` by `q`, columns are the contrasts) acts on the parameters in `idx`.
/// `F = (R b)' (R V R')^-1 (R b) / q`.
fn wald_f(
    params: &DVector<f64>,
    cov: &DMatrix<f64>,
    idx: &[usize],
    rot: &DMatrix<f64>,
) -> Result<f64> {
    let b = DVector::from_iterator(idx.len(), idx.iter().map(|&i| params[i]));
    let v = DMatrix::from_fn(idx.len(), idx.len(), |i, j| cov[(idx[i], idx[j])]);
    let rb = rot.transpose() * b;
    let rvr = rot.transpose() * v * rot;
    let sol = rvr
        .lu()
        .solve(&rb)
        .ok_or_else(|| Error::LinAlg("singular covariance in Wald test".into()))?;
    Ok(rb.dot(&sol) / rot.ncols() as f64)
}

/// Type II hypothesis for `t` as `(df, rot, idx)` (see [`wald_f`]), following
/// `anova2_lm_single`: test the term's columns `L1` together with those of the
/// terms that contain it (`L2`), restricted to the part not already implied by
/// `L2 = 0` under the covariance `cov`.
fn type2_hypothesis(
    cov: &DMatrix<f64>,
    terms: &[AnovaTerm],
    t: &AnovaTerm,
) -> Result<(f64, DMatrix<f64>, Vec<usize>)> {
    let mut l2: Vec<usize> = Vec::new();
    for o in terms {
        if contains_term(t, o) {
            l2.extend(&o.columns);
        }
    }
    let mut l1 = t.columns.clone();
    l1.extend(&l2);
    let (m1, m2) = (l1.len(), l2.len());
    if l2.is_empty() {
        return Ok((m1 as f64, identity(m1), l1));
    }
    // Orthogonal complement of the columns of L1 V L2' (full QR, like scipy.linalg.qr).
    let lvl = DMatrix::from_fn(
        m1,
        m1,
        |i, j| {
            if j < m2 { cov[(l1[i], l2[j])] } else { 0.0 }
        },
    );
    let q = lvl.qr().q();
    let r = m1 - m2;
    if r == 0 {
        return Err(Error::InvalidInput(format!(
            "term {} has no degrees of freedom left after its higher-order terms",
            t.name
        )));
    }
    let rot = q.columns(m2, r).into_owned();
    Ok((r as f64, rot, l1))
}

/// One row of the model-comparison table of [`anova_lm_models`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelComparisonRow {
    /// Residual degrees of freedom of the model (`df_resid`).
    pub df_resid: f64,
    /// Residual sum of squares of the model (`ssr`).
    pub ssr: f64,
    /// Decrease of `df_resid` from the previous model (`df_diff`). statsmodels
    /// leaves it at 0 for the first model, and so does this.
    pub df_diff: f64,
    /// Decrease of `ssr` from the previous model (`ss_diff`); NaN for the first.
    pub ss_diff: f64,
    /// F statistic of the step from the previous model; NaN for the first.
    pub f_value: f64,
    /// p-value of `f_value` (`Pr(>F)`); NaN for the first.
    pub pvalue: f64,
}

/// Table of nested-model F tests, one row per model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelComparisonTable {
    /// Rows in the order of the models.
    pub rows: Vec<ModelComparisonRow>,
}

/// Compare fitted models, like `anova_lm(m1, m2, ...)` in statsmodels.
///
/// Models are listed from smallest to largest. Each row tests the step from the
/// previous model with `F = ss_diff / df_diff / scale`. `scale` defaults to the
/// `scale` of the last (largest) model; statsmodels also treats 0 as unset.
/// As in statsmodels, the p-value uses the `df_resid` of the row's own model as
/// denominator degrees of freedom.
///
/// Returns [`Error::InvalidInput`] if no model is given, the models have
/// different `nobs`, `scale` (or the default scale) is not finite and positive,
/// or `df_resid` does not strictly decrease from one model to the next. For
/// the last case statsmodels returns an infinite or NaN F statistic and a NaN
/// p-value.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::anova::anova_lm_models;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.stats.anova_lm(restricted, full)
/// let g = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
/// let x = [0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1];
/// let y = DVector::from_vec(vec![
///     4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1,
/// ]);
/// // "y ~ x" (restricted) and "y ~ C(g) + x" (full).
/// let restricted = DMatrix::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { x[i] });
/// let full = DMatrix::from_fn(12, 4, |i, j| match j {
///     0 => 1.0,
///     1 => f64::from(g[i] == 1),
///     2 => f64::from(g[i] == 2),
///     _ => x[i],
/// });
/// let m0 = Ols::new(y.clone(), restricted)?.fit()?;
/// let m1 = Ols::new(y, full)?.fit()?;
///
/// // List the models from the smallest to the largest.
/// let table = anova_lm_models(&[&m0, &m1], None)?;
/// assert_eq!(table.rows[1].df_diff, 2.0);
/// assert!((table.rows[1].f_value - 19.019_652).abs() < 1e-5);
/// assert!((table.rows[1].pvalue - 0.000_912).abs() < 1e-6);
/// // The first row has no test.
/// assert!(table.rows[0].f_value.is_nan());
/// # Ok(())
/// # }
/// ```
pub fn anova_lm_models(
    models: &[&RegressionResults],
    scale: Option<f64>,
) -> Result<ModelComparisonTable> {
    let Some(last) = models.last() else {
        return Err(Error::InvalidInput("no models to compare".into()));
    };
    let scale = scale.filter(|s| *s != 0.0).unwrap_or(last.scale);
    crate::validate::check_positive("scale", scale)?;
    if let Some(m) = models.iter().find(|m| m.nobs != last.nobs) {
        return Err(Error::InvalidInput(format!(
            "models must be fitted to the same data: nobs {} vs {}",
            m.nobs, last.nobs
        )));
    }
    let mut rows: Vec<ModelComparisonRow> = Vec::with_capacity(models.len());
    for (i, m) in models.iter().enumerate() {
        let mut row = ModelComparisonRow {
            df_resid: m.df_resid,
            ssr: m.ssr,
            df_diff: 0.0,
            ss_diff: f64::NAN,
            f_value: f64::NAN,
            pvalue: f64::NAN,
        };
        if i > 0 {
            let prev = &rows[i - 1];
            row.df_diff = prev.df_resid - m.df_resid;
            if row.df_diff <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "model {i} must have fewer residual degrees of freedom than model {} \
                     (list the models from smallest to largest), got {} and {}",
                    i - 1,
                    m.df_resid,
                    prev.df_resid
                )));
            }
            row.ss_diff = prev.ssr - m.ssr;
            row.f_value = row.ss_diff / row.df_diff / scale;
            row.pvalue = if row.f_value.is_nan() || m.df_resid <= 0.0 {
                f64::NAN
            } else {
                f_sf(row.f_value, row.df_diff, m.df_resid)?
            };
        }
        rows.push(row);
    }
    Ok(ModelComparisonTable { rows })
}
