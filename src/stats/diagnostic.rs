//! Regression diagnostics (`statsmodels.stats.diagnostic`).

use nalgebra::{DMatrix, DVector};

use super::chi2_sf;
use crate::error::{Error, Result};
use crate::regression::Ols;

/// Result of a heteroskedasticity test: the Lagrange multiplier statistic and
/// the F statistic of the auxiliary regression, each with its p-value.
///
/// All four fields are finite. Where statsmodels would return NaN because the
/// auxiliary regression is degenerate (for example all residuals are zero or the
/// squared residuals are constant), the test functions return an error instead.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HetTestResult {
    /// Lagrange multiplier statistic (`lm`).
    pub lm: f64,
    /// p-value of the Lagrange multiplier test (`lm_pvalue`).
    pub lm_pvalue: f64,
    /// F statistic of the hypothesis that the error variance does not depend on x (`fvalue`).
    pub fvalue: f64,
    /// p-value of the F statistic (`f_pvalue`).
    pub f_pvalue: f64,
}

/// The statistics are finite; otherwise the auxiliary regression is degenerate.
fn finite_result(r: HetTestResult, name: &str) -> Result<HetTestResult> {
    if [r.lm, r.lm_pvalue, r.fvalue, r.f_pvalue]
        .iter()
        .all(|v| v.is_finite())
    {
        Ok(r)
    } else {
        Err(Error::InvalidInput(format!(
            "the {name} auxiliary regression is degenerate (for example all residuals are \
             zero, the squared residuals are constant, or exog is rank deficient)"
        )))
    }
}

/// Same requirement as statsmodels' `_check_het_test`: at least two columns,
/// one of which is a non-zero constant.
fn check_het_test(x: &DMatrix<f64>, resid: &DVector<f64>, name: &str) -> Result<()> {
    if x.nrows() != resid.len() {
        return Err(Error::DimensionMismatch {
            y: resid.len(),
            x: x.nrows(),
        });
    }
    if x.nrows() == 0 {
        return Err(Error::InvalidInput(format!(
            "{name} test needs at least one observation"
        )));
    }
    if resid.iter().chain(x.iter()).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let has_const = x.column_iter().any(|c| {
        let first = c[0];
        first != 0.0 && c.iter().all(|v| *v == first)
    });
    if !has_const || x.ncols() < 2 {
        return Err(Error::InvalidInput(format!(
            "{name} test requires exog to have at least two columns where one is a constant"
        )));
    }
    Ok(())
}

/// Breusch-Pagan Lagrange multiplier test for heteroskedasticity,
/// like `statsmodels.stats.diagnostic.het_breuschpagan`.
///
/// `resid` are the residuals of a regression and `exog_het` the variables
/// suspected of driving the error variance; it must contain a constant column.
/// With `robust = true` (the statsmodels default) the Koenker studentized
/// version is used; with `false` the original normal-theory version.
pub fn het_breuschpagan(
    resid: &DVector<f64>,
    exog_het: &DMatrix<f64>,
    robust: bool,
) -> Result<HetTestResult> {
    check_het_test(exog_het, resid, "The Breusch-Pagan")?;
    let mut y = resid.map(|r| r * r);
    if !robust {
        let mean = y.mean();
        y /= mean;
    }
    let (nobs, nvars) = exog_het.shape();
    let res = Ols::new(y.clone(), exog_het.clone())?.fit()?;
    let lm = if robust {
        nobs as f64 * res.rsquared
    } else {
        // The design has a constant, so the explained sum of squares is centered.
        let ymean = y.mean();
        let tss: f64 = y.iter().map(|v| (v - ymean).powi(2)).sum();
        (tss - res.ssr) / 2.0
    };
    finite_result(
        HetTestResult {
            lm,
            lm_pvalue: chi2_sf(lm, (nvars - 1) as f64)?,
            fvalue: res.fvalue,
            f_pvalue: res.f_pvalue,
        },
        "Breusch-Pagan",
    )
}

/// White's Lagrange multiplier test for heteroskedasticity,
/// like `statsmodels.stats.diagnostic.het_white`.
///
/// `exog` must contain a constant column. Squares and cross-products of its
/// columns are added automatically in the auxiliary regression.
pub fn het_white(resid: &DVector<f64>, exog: &DMatrix<f64>) -> Result<HetTestResult> {
    check_het_test(exog, resid, "White's heteroskedasticity")?;
    let (nobs, k) = exog.shape();
    // Same column order as numpy.triu_indices.
    let mut pairs = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in i..k {
            pairs.push((i, j));
        }
    }
    let aux = DMatrix::from_fn(nobs, pairs.len(), |r, c| {
        let (i, j) = pairs[c];
        exog[(r, i)] * exog[(r, j)]
    });
    let y = resid.map(|r| r * r);
    let res = Ols::new(y, aux)?.fit()?;
    let lm = nobs as f64 * res.rsquared;
    finite_result(
        HetTestResult {
            lm,
            lm_pvalue: chi2_sf(lm, res.df_model)?,
            fvalue: res.fvalue,
            f_pvalue: res.f_pvalue,
        },
        "White",
    )
}
