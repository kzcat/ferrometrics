//! Statistical tests and diagnostics (`statsmodels.stats`).
//!
//! | module | statsmodels counterpart |
//! |---|---|
//! | [`diagnostic`] | `statsmodels.stats.diagnostic` (`het_breuschpagan`, `het_white`) |
//! | [`stattools`] | `statsmodels.stats.stattools` (`durbin_watson`, `jarque_bera`, `omni_normtest`) |
//! | [`outliers_influence`] | `statsmodels.stats.outliers_influence` (`variance_inflation_factor`) |
//! | [`weightstats`] | `statsmodels.stats.weightstats` (`ttest_ind`, `ztest`) |
//! | [`anova`] | `statsmodels.stats.anova` (`anova_lm` types I, II and III with optional robust covariance, model comparison) |

pub mod anova;
pub mod diagnostic;
pub mod outliers_influence;
pub mod stattools;
pub mod weightstats;

use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal, StudentsT};

use crate::error::{Error, Result};

/// Survival function of the chi-squared distribution, like `scipy.stats.chi2.sf`.
pub(crate) fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    // statrs panics on NaN arguments; scipy propagates NaN.
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    let dist = ChiSquared::new(df).map_err(|e| Error::InvalidInput(e.to_string()))?;
    Ok(dist.sf(x))
}

/// Survival function of the F distribution, like `scipy.stats.f.sf`.
pub(crate) fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    let dist = FisherSnedecor::new(df1, df2).map_err(|e| Error::InvalidInput(e.to_string()))?;
    Ok(dist.sf(x))
}

/// Survival function of the standard normal, like `scipy.stats.norm.sf`.
pub(crate) fn norm_sf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    Normal::standard().sf(x)
}

/// Survival function of Student's t, like `scipy.stats.t.sf`.
pub(crate) fn t_sf(x: f64, df: f64) -> Result<f64> {
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    let dist = StudentsT::new(0.0, 1.0, df).map_err(|e| Error::InvalidInput(e.to_string()))?;
    Ok(dist.sf(x))
}

/// Alternative hypothesis of a one- or two-sample test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Alternative {
    /// `two-sided`: the difference is not equal to `value`.
    TwoSided,
    /// `larger`: the difference is larger than `value`.
    Larger,
    /// `smaller`: the difference is smaller than `value`.
    Smaller,
}
