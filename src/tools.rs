//! Helpers corresponding to `statsmodels.tools`.

use nalgebra::DMatrix;

/// Prepend a column of ones, like `statsmodels.api.add_constant(x, prepend=True)`.
pub fn add_constant(x: &DMatrix<f64>) -> DMatrix<f64> {
    x.clone().insert_column(0, 1.0)
}

/// Number of columns that are constant and non-zero (statsmodels' `k_constant`).
///
/// statsmodels treats a model as "having a constant" when at least one column
/// is constant; R-squared is then computed around the mean.
pub(crate) fn k_constant(x: &DMatrix<f64>) -> usize {
    let found = x.column_iter().any(|c| {
        let first = c[0];
        first != 0.0 && c.iter().all(|v| *v == first)
    });
    usize::from(found)
}
