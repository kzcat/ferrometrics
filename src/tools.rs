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

/// Variable names of a fitted model, as used by statsmodels for `endog_names`
/// and `exog_names`. Formula interfaces fill them from the formula.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelNames {
    /// Name of the response variable.
    pub endog: String,
    /// Names of the columns of the design matrix.
    pub exog: Vec<String>,
}

impl ModelNames {
    /// statsmodels' default names for array input: `y`, `const` for a constant
    /// column and `x1`, `x2`, ... for the others.
    pub(crate) fn default_for(x: &DMatrix<f64>) -> Self {
        let const_idx = x
            .column_iter()
            .position(|c| c[0] != 0.0 && c.iter().all(|v| *v == c[0]));
        let mut k = 0;
        let exog = (0..x.ncols())
            .map(|i| {
                if Some(i) == const_idx {
                    "const".to_string()
                } else {
                    k += 1;
                    format!("x{k}")
                }
            })
            .collect();
        Self {
            endog: "y".into(),
            exog,
        }
    }

    /// Check that there is one name per column of `x`.
    pub(crate) fn checked(
        endog: impl Into<String>,
        exog: Vec<String>,
        x: &DMatrix<f64>,
    ) -> crate::Result<Self> {
        if exog.len() != x.ncols() {
            return Err(crate::Error::InvalidInput(format!(
                "got {} exog names for {} columns",
                exog.len(),
                x.ncols()
            )));
        }
        Ok(Self {
            endog: endog.into(),
            exog,
        })
    }
}
