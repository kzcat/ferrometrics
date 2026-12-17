//! Analysis of variance tables for OLS fits (`statsmodels.stats.anova`).
//!
//! statsmodels derives the terms from a patsy formula. Here the caller lists
//! each term explicitly as a group of design-matrix columns.

use nalgebra::{DMatrix, DVector};

use super::f_sf;
use crate::error::{Error, Result};
use crate::regression::Ols;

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
pub enum AnovaType {
    /// Sequential sums of squares, in the order the terms are given.
    I,
    /// Each term adjusted for all terms that do not contain it.
    II,
}

/// One row of the ANOVA table.
#[derive(Debug, Clone, PartialEq)]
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
/// for a single model with `typ=1` or `typ=2`.
///
/// Columns of `x` that belong to no term (typically the intercept) are always kept
/// in the model and get no row. Degrees of freedom of a term are its number of
/// columns, so the design must have full column rank.
pub fn anova_lm(
    y: &DVector<f64>,
    x: &DMatrix<f64>,
    terms: &[AnovaTerm],
    typ: AnovaType,
) -> Result<AnovaTable> {
    let k = x.ncols();
    let mut in_term = vec![false; k];
    for t in terms {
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

    let full = Ols::new(y.clone(), x.clone())?.fit()?;
    let resid_scale = full.ssr / full.df_resid;

    let mut sums = Vec::with_capacity(terms.len());
    match typ {
        AnovaType::I => {
            let mut cols = base.clone();
            let mut prev = ssr_subset(y, x, &cols)?;
            for t in terms {
                cols.extend(&t.columns);
                let cur = ssr_subset(y, x, &cols)?;
                sums.push(prev - cur);
                prev = cur;
            }
        }
        AnovaType::II => {
            for (i, t) in terms.iter().enumerate() {
                // Terms whose factors strictly contain this term's factors.
                let contains = |o: &AnovaTerm| {
                    o.factors.len() > t.factors.len()
                        && t.factors.iter().all(|f| o.factors.contains(f))
                };
                let mut with = base.clone();
                for (j, o) in terms.iter().enumerate() {
                    if j == i || !contains(o) {
                        with.extend(&o.columns);
                    }
                }
                let without: Vec<usize> = with
                    .iter()
                    .copied()
                    .filter(|c| !t.columns.contains(c))
                    .collect();
                sums.push(ssr_subset(y, x, &without)? - ssr_subset(y, x, &with)?);
            }
        }
    }

    let mut rows = Vec::with_capacity(terms.len() + 1);
    for (t, ss) in terms.iter().zip(sums) {
        let df = t.columns.len() as f64;
        let f_value = ss / df / resid_scale;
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
