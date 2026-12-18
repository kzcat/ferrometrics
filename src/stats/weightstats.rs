//! Tests on means (`statsmodels.stats.weightstats`).

use nalgebra::DVector;
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

use super::{Alternative, norm_sf, t_sf};
use crate::error::{Error, Result};
use crate::validate::check_finite;

/// Variance assumption for two-sample tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UseVar {
    /// `pooled`: both samples share one variance.
    Pooled,
    /// `unequal`: separate variances (Welch / Satterthwaite).
    Unequal,
}

/// Result of [`ttest_ind`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct ZTestResult {
    /// z statistic.
    pub statistic: f64,
    /// p-value for the chosen alternative.
    pub pvalue: f64,
}

/// Sum of squared deviations from the mean.
/// Sum of squared deviations from the mean. Exactly 0 for a constant sample:
/// the computed mean of equal values can be off by an ulp, which would leave
/// rounding noise (numpy's variance does) and turn a zero variance into a
/// huge test statistic instead of the documented error.
fn sumsquares(x: &DVector<f64>) -> f64 {
    if let Some(&first) = x.iter().next()
        && x.iter().all(|v| *v == first)
    {
        return 0.0;
    }
    let m = x.mean();
    x.iter().map(|v| (v - m).powi(2)).sum()
}

fn check_len(name: &str, x: &DVector<f64>, min: usize) -> Result<()> {
    if x.len() < min {
        return Err(Error::InvalidInput(format!(
            "{name} needs at least {min} observations, got {}",
            x.len()
        )));
    }
    check_finite(name, x.as_slice())
}

/// A degrees-of-freedom divisor must be strictly positive.
fn check_dof(dof: f64, what: &str) -> Result<()> {
    if dof > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "ddof is too large: {what} = {dof} must be positive"
        )))
    }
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
///
/// Each sample needs at least 2 finite observations and `value` must be finite.
/// If the standard error is zero (both samples constant) the statistic is
/// undefined and an error is returned, where statsmodels returns NaN or `inf`.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::Alternative;
/// use ferrometrics::stats::weightstats::{UseVar, ttest_ind};
/// use nalgebra::DVector;
///
/// # fn main() -> ferrometrics::Result<()> {
/// let a = DVector::from_vec(vec![5.1, 4.9, 5.6, 5.8, 6.0, 5.2]);
/// let b = DVector::from_vec(vec![4.1, 4.8, 5.0, 4.4, 4.9, 5.3, 4.6]);
///
/// // Python: ttest_ind(a, b, alternative="two-sided", usevar="pooled", value=0)
/// let pooled = ttest_ind(&a, &b, Alternative::TwoSided, UseVar::Pooled, 0.0)?;
/// assert!((pooled.statistic - 3.057_979_409).abs() < 1e-8);
/// assert!((pooled.pvalue - 0.010_891_188).abs() < 1e-8);
/// assert_eq!(pooled.df, 11.0);
///
/// // Python: ttest_ind(a, b, usevar="unequal"), Welch's test
/// let welch = ttest_ind(&a, &b, Alternative::TwoSided, UseVar::Unequal, 0.0)?;
/// assert!((welch.df - 10.363_670_600).abs() < 1e-8);
///
/// // Python: ttest_ind(a, b, alternative="larger")
/// let larger = ttest_ind(&a, &b, Alternative::Larger, UseVar::Pooled, 0.0)?;
/// assert!((larger.pvalue - 0.005_445_594).abs() < 1e-8);
/// # Ok(())
/// # }
/// ```
pub fn ttest_ind(
    x1: &DVector<f64>,
    x2: &DVector<f64>,
    alternative: Alternative,
    usevar: UseVar,
    value: f64,
) -> Result<TTestResult> {
    check_len("x1", x1, 2)?;
    check_len("x2", x2, 2)?;
    check_finite("value", &[value])?;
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
    if !(stdm > 0.0 && df.is_finite()) {
        return Err(Error::InvalidInput(
            "the standard error of the difference is zero (both samples are constant)".into(),
        ));
    }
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
///
/// Returns an error if a sample is empty or non-finite, `value` or `ddof` is not
/// finite, `ddof` leaves no degrees of freedom (`ddof >= n` of a sample, or
/// `2 * ddof >= n1 + n2` for the pooled two-sample test), or the variance of the
/// mean is zero (constant data). statsmodels returns NaN or `inf` in those cases.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::Alternative;
/// use ferrometrics::stats::weightstats::{UseVar, ztest};
/// use nalgebra::DVector;
///
/// # fn main() -> ferrometrics::Result<()> {
/// let a = DVector::from_vec(vec![5.1, 4.9, 5.6, 5.8, 6.0, 5.2]);
/// let b = DVector::from_vec(vec![4.1, 4.8, 5.0, 4.4, 4.9, 5.3, 4.6]);
///
/// // Python: ztest(a, value=5.0)
/// let one = ztest(&a, None, 5.0, Alternative::TwoSided, UseVar::Pooled, 1.0)?;
/// assert!((one.statistic - 2.456_769_075).abs() < 1e-8);
/// assert!((one.pvalue - 0.014_019_277).abs() < 1e-8);
///
/// // Python: ztest(a, b)
/// let two = ztest(&a, Some(&b), 0.0, Alternative::TwoSided, UseVar::Pooled, 1.0)?;
/// assert!((two.pvalue - 0.002_228_349).abs() < 1e-8);
/// # Ok(())
/// # }
/// ```
pub fn ztest(
    x1: &DVector<f64>,
    x2: Option<&DVector<f64>>,
    value: f64,
    alternative: Alternative,
    usevar: UseVar,
    ddof: f64,
) -> Result<ZTestResult> {
    check_len("x1", x1, 1)?;
    check_finite("value", &[value])?;
    check_finite("ddof", &[ddof])?;
    let n1 = x1.len() as f64;
    let x1_mean = x1.mean();
    let x1_var = sumsquares(x1) / n1;
    let (var, x2_mean) = match x2 {
        Some(x2) => {
            check_len("x2", x2, 1)?;
            let n2 = x2.len() as f64;
            let x2_var = sumsquares(x2) / n2;
            let var = match usevar {
                UseVar::Pooled => {
                    check_dof(n1 + n2 - 2.0 * ddof, "n1 + n2 - 2 * ddof")?;
                    (n1 * x1_var + n2 * x2_var) / (n1 + n2 - 2.0 * ddof) * (1.0 / n1 + 1.0 / n2)
                }
                UseVar::Unequal => {
                    check_dof(n1 - ddof, "n1 - ddof")?;
                    check_dof(n2 - ddof, "n2 - ddof")?;
                    x1_var / (n1 - ddof) + x2_var / (n2 - ddof)
                }
            };
            (var, x2.mean())
        }
        None => {
            check_dof(n1 - ddof, "n - ddof")?;
            (x1_var / (n1 - ddof), 0.0)
        }
    };
    if !(var > 0.0 && var.is_finite()) {
        return Err(Error::InvalidInput(
            "the variance of the mean is zero (the data are constant)".into(),
        ));
    }
    let statistic = (x1_mean - x2_mean - value) / var.sqrt();
    Ok(ZTestResult {
        statistic,
        pvalue: pvalue_z(statistic, alternative),
    })
}
