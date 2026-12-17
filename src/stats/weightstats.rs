//! Tests on means (`statsmodels.stats.weightstats`).

use nalgebra::DVector;
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

use super::{Alternative, norm_sf, t_sf};
use crate::error::{Error, Result};

/// Variance assumption for two-sample tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseVar {
    /// `pooled`: both samples share one variance.
    Pooled,
    /// `unequal`: separate variances (Welch / Satterthwaite).
    Unequal,
}

/// Result of [`ttest_ind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TTestResult {
    /// t statistic.
    pub statistic: f64,
    /// p-value for the chosen alternative.
    pub pvalue: f64,
    /// Degrees of freedom (Satterthwaite for `UseVar::Unequal`).
    pub df: f64,
}

/// Result of [`ztest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZTestResult {
    /// z statistic.
    pub statistic: f64,
    /// p-value for the chosen alternative.
    pub pvalue: f64,
}

/// Sum of squared deviations from the mean.
fn sumsquares(x: &DVector<f64>) -> f64 {
    let m = x.mean();
    x.iter().map(|v| (v - m).powi(2)).sum()
}

fn check_len(x: &DVector<f64>, min: usize) -> Result<()> {
    if x.len() < min {
        return Err(Error::InvalidInput(format!(
            "need at least {min} observations, got {}",
            x.len()
        )));
    }
    Ok(())
}

fn pvalue_t(stat: f64, df: f64, alt: Alternative) -> Result<f64> {
    Ok(match alt {
        Alternative::TwoSided => t_sf(stat.abs(), df)? * 2.0,
        Alternative::Larger => t_sf(stat, df)?,
        Alternative::Smaller => StudentsT::new(0.0, 1.0, df)
            .map_err(|e| Error::InvalidInput(e.to_string()))?
            .cdf(stat),
    })
}

fn pvalue_z(stat: f64, alt: Alternative) -> f64 {
    match alt {
        Alternative::TwoSided => norm_sf(stat.abs()) * 2.0,
        Alternative::Larger => norm_sf(stat),
        Alternative::Smaller => Normal::standard().cdf(stat),
    }
}

/// Two-sample t-test for the difference of means,
/// like `statsmodels.stats.weightstats.ttest_ind` (unweighted).
///
/// Tests `mean(x1) - mean(x2) = value` against `alternative`.
pub fn ttest_ind(
    x1: &DVector<f64>,
    x2: &DVector<f64>,
    alternative: Alternative,
    usevar: UseVar,
    value: f64,
) -> Result<TTestResult> {
    check_len(x1, 2)?;
    check_len(x2, 2)?;
    let (n1, n2) = (x1.len() as f64, x2.len() as f64);
    let (ss1, ss2) = (sumsquares(x1), sumsquares(x2));
    let (stdm, df) = match usevar {
        UseVar::Pooled => {
            let var_pooled = (ss1 + ss2) / (n1 - 1.0 + n2 - 1.0);
            (
                (var_pooled * (1.0 / n1 + 1.0 / n2)).sqrt(),
                n1 - 1.0 + n2 - 1.0,
            )
        }
        UseVar::Unequal => {
            // `_var` in statsmodels has ddof=0, so sem = ss / n / (n - 1).
            let sem1 = ss1 / n1 / (n1 - 1.0);
            let sem2 = ss2 / n2 / (n2 - 1.0);
            let semsum = sem1 + sem2;
            let z1 = (sem1 / semsum).powi(2) / (n1 - 1.0);
            let z2 = (sem2 / semsum).powi(2) / (n2 - 1.0);
            (semsum.sqrt(), 1.0 / (z1 + z2))
        }
    };
    let statistic = (x1.mean() - x2.mean() - value) / stdm;
    Ok(TTestResult {
        statistic,
        pvalue: pvalue_t(statistic, df, alternative)?,
        df,
    })
}

/// z-test for the mean of one sample or the difference of two means,
/// like `statsmodels.stats.weightstats.ztest`.
///
/// With `x2 = None` tests `mean(x1) = value`. `ddof` is the delta degrees of
/// freedom used for the variance (statsmodels default: 1).
pub fn ztest(
    x1: &DVector<f64>,
    x2: Option<&DVector<f64>>,
    value: f64,
    alternative: Alternative,
    usevar: UseVar,
    ddof: f64,
) -> Result<ZTestResult> {
    check_len(x1, 1)?;
    let n1 = x1.len() as f64;
    let x1_mean = x1.mean();
    let x1_var = sumsquares(x1) / n1;
    let (var, x2_mean) = match x2 {
        Some(x2) => {
            check_len(x2, 1)?;
            let n2 = x2.len() as f64;
            let x2_var = sumsquares(x2) / n2;
            let var = match usevar {
                UseVar::Pooled => {
                    (n1 * x1_var + n2 * x2_var) / (n1 + n2 - 2.0 * ddof) * (1.0 / n1 + 1.0 / n2)
                }
                UseVar::Unequal => x1_var / (n1 - ddof) + x2_var / (n2 - ddof),
            };
            (var, x2.mean())
        }
        None => (x1_var / (n1 - ddof), 0.0),
    };
    let statistic = (x1_mean - x2_mean - value) / var.sqrt();
    Ok(ZTestResult {
        statistic,
        pvalue: pvalue_z(statistic, alternative),
    })
}
