//! Outlier and influence diagnostics (`statsmodels.stats.outliers_influence`).

use nalgebra::DMatrix;

use crate::error::{Error, Result};
use crate::regression::Ols;

/// Variance inflation factor of column `exog_idx` of the design matrix `exog`,
/// like `statsmodels.stats.outliers_influence.variance_inflation_factor`.
///
/// Regresses that column on all the others and returns `1 / (1 - R^2)`.
pub fn variance_inflation_factor(exog: &DMatrix<f64>, exog_idx: usize) -> Result<f64> {
    if exog_idx >= exog.ncols() {
        return Err(Error::InvalidInput(format!(
            "exog_idx {exog_idx} out of range for {} columns",
            exog.ncols()
        )));
    }
    if exog.ncols() < 2 {
        return Err(Error::InvalidInput(
            "exog needs at least two columns".into(),
        ));
    }
    let x_i = exog.column(exog_idx).into_owned();
    let x_noti = exog.clone().remove_column(exog_idx);
    let r2 = Ols::new(x_i, x_noti)?.fit()?.rsquared;
    Ok(1.0 / (1.0 - r2))
}
