//! Statistical tests and diagnostics (`statsmodels.stats`).
//!
//! | module | statsmodels counterpart |
//! |---|---|
//! | [`diagnostic`] | `statsmodels.stats.diagnostic` (`het_breuschpagan`, `het_white`, `het_arch`, `linear_reset`) |
//! | [`stattools`] | `statsmodels.stats.stattools` (`durbin_watson`, `jarque_bera`, `omni_normtest`) |
//! | [`outliers_influence`] | `statsmodels.stats.outliers_influence` (`variance_inflation_factor`) |
//! | [`weightstats`] | `statsmodels.stats.weightstats` (`ttest_ind`, `ztest`) |
//! | [`contrast`] | `statsmodels.stats.contrast` (the results of `t_test`, `f_test` and `wald_test`) |
//! | [`multitest`] | `statsmodels.stats.multitest` (`multipletests`: Bonferroni, Sidak, Holm, Holm-Sidak, Simes-Hochberg, Hommel, FDR Benjamini-Hochberg and Benjamini-Yekutieli, two-stage FDR, `fdr_gbs`) |
//! | [`proportion`] | `statsmodels.stats.proportion` (`proportion_confint`, `proportions_ztest`) |
//! | [`anova`] | `statsmodels.stats.anova` (`anova_lm` types I, II and III with optional robust covariance, model comparison) |
//!
//! Residual diagnostics take the residuals (a `DVector<f64>`) and, where needed,
//! the design matrix of a fitted model. Tests of means take plain vectors and an
//! [`Alternative`]. Every test returns a [`crate::Result`]: invalid input (too few
//! observations, NaN, a missing constant column, ...) is an `Err`.
//!
//! ```
//! use ferrometrics::regression::Ols;
//! use ferrometrics::stats::diagnostic::het_breuschpagan;
//! use ferrometrics::stats::stattools::durbin_watson;
//! use ferrometrics::tools::add_constant;
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python:
//! //   res = sm.OLS(y, X).fit()
//! //   durbin_watson(res.resid)
//! //   het_breuschpagan(res.resid, X)
//! let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
//! let y = DVector::from_vec(vec![
//!     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
//! ]);
//! let exog = add_constant(&x);
//! let res = Ols::new(y, exog.clone())?.fit()?;
//!
//! assert!((durbin_watson(&res.resid)? - 3.745_456_521_1).abs() < 1e-9);
//! let bp = het_breuschpagan(&res.resid, &exog, true)?;
//! assert!(bp.lm_pvalue > 0.05); // no evidence of heteroskedasticity
//! # Ok(())
//! # }
//! ```

pub mod anova;
mod constraint;
pub mod contrast;
pub mod diagnostic;
pub mod multitest;
pub mod outliers_influence;
pub mod proportion;
mod special;
pub mod stattools;
mod term_tests;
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

/// Alternative hypothesis of a one- or two-sample test, the `alternative`
/// argument of statsmodels (`"two-sided"`, `"larger"`, `"smaller"`).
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
