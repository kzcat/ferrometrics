//! Outlier and influence diagnostics (`statsmodels.stats.outliers_influence`).

use nalgebra::DMatrix;

use crate::error::{Error, Result};
use crate::regression::Ols;

/// Variance inflation factor of column `exog_idx` of the design matrix `exog`,
/// like `statsmodels.stats.outliers_influence.variance_inflation_factor`.
///
/// Regresses that column on all the others and returns `1 / (1 - R^2)`.
///
/// Returns an error if `exog_idx` is out of range, `exog` has fewer than two
/// columns, `exog` is empty or non-finite, or there are not more rows than
/// columns. The result is `inf` when the column is an exact linear combination
/// of the others (`R^2 = 1`), as in statsmodels. If `R^2` is undefined (the
/// column is constant while the others contain a constant) an error is returned,
/// where statsmodels returns NaN.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::outliers_influence::variance_inflation_factor;
/// use nalgebra::DMatrix;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: [variance_inflation_factor(exog, i) for i in range(exog.shape[1])]
/// let x1: Vec<f64> = (1..=10).map(f64::from).collect();
/// let x2 = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0, 10.0, 9.5];
/// // Columns: constant, x1, x2 (the constant is part of exog, as in statsmodels).
/// let exog = DMatrix::from_fn(10, 3, |i, j| match j {
///     0 => 1.0,
///     1 => x1[i],
///     _ => x2[i],
/// });
/// let vif_x1 = variance_inflation_factor(&exog, 1)?;
/// let vif_x2 = variance_inflation_factor(&exog, 2)?;
/// assert!((vif_x1 - 9.440_693_430_7).abs() < 1e-8);
/// assert!((vif_x2 - 9.440_693_430_7).abs() < 1e-8);
/// assert!((variance_inflation_factor(&exog, 0)? - 4.726_277_372_3).abs() < 1e-8);
///
/// // An index past the last column is an error.
/// assert!(variance_inflation_factor(&exog, 3).is_err());
/// # Ok(())
/// # }
/// ```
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
    if exog.nrows() <= exog.ncols() {
        return Err(Error::InsufficientObservations {
            nobs: exog.nrows(),
            rank: exog.ncols(),
        });
    }
    let x_i = exog.column(exog_idx).into_owned();
    let x_noti = exog.clone().remove_column(exog_idx);
    let r2 = Ols::new(x_i, x_noti)?.fit()?.rsquared;
    if r2.is_nan() {
        return Err(Error::InvalidInput(format!(
            "R-squared of column {exog_idx} on the others is undefined \
             (the column is constant)"
        )));
    }
    Ok(1.0 / (1.0 - r2))
}
