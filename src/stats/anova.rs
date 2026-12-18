//! Analysis of variance tables for OLS fits (`statsmodels.stats.anova`).
//!
//! statsmodels derives the terms from a patsy formula. Here the caller lists
//! each term explicitly as a group of design-matrix columns.
//!
//! * [`anova_lm`] / [`anova_lm_robust`]: one model, type I, II or III sums of squares.
//! * [`anova_lm_models`]: nested F tests across several fitted models.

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
/// `robust` is `None` (classical covariance) or one of [`CovType::Hc0`] to
/// [`CovType::Hc3`] (statsmodels' `robust="hc0"`..`"hc3"`); other values are an
/// error. Type I ignores `robust`, as in statsmodels. Type II with `robust`
/// builds the same hypotheses as statsmodels (the part of the term orthogonal to
/// the higher-order terms that contain it, under the robust covariance).
pub fn anova_lm_robust(
    y: &DVector<f64>,
    x: &DMatrix<f64>,
    terms: &[AnovaTerm],
    typ: AnovaType,
    robust: Option<CovType>,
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
        AnovaType::II if robust.is_none() => {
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
                None => full.cov_params.clone(),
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
