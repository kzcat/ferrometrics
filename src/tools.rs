//! Helpers corresponding to `statsmodels.tools`.
//!
//! [`add_constant`] prepends the intercept column that the array API of the
//! models expects, and [`matrix_rank`] mirrors `numpy.linalg.matrix_rank`.
//! [`ModelNames`] holds the response and column names that a fitted model
//! carries.
//!
//! ```
//! use ferrometrics::tools::{add_constant, matrix_rank};
//! use nalgebra::DMatrix;
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: X = sm.add_constant(x)
//! let x = DMatrix::from_column_slice(3, 1, &[1.0, 2.0, 3.0]);
//! let with_const = add_constant(&x);
//! assert_eq!(with_const.shape(), (3, 2));
//! assert_eq!(with_const.column(0).iter().copied().collect::<Vec<_>>(), [1.0, 1.0, 1.0]);
//!
//! // Python: np.linalg.matrix_rank(X)
//! assert_eq!(matrix_rank(&with_const)?, 2);
//! # Ok(())
//! # }
//! ```

use nalgebra::DMatrix;

/// Prepend a column of ones, like `statsmodels.api.add_constant(x, prepend=True)`.
///
/// Unlike statsmodels (`has_constant="skip"` by default), a column of ones is
/// always added, even when `x` already contains a constant column. Adding a
/// second constant makes the design rank deficient.
///
/// # Examples
///
/// ```
/// use ferrometrics::tools::add_constant;
/// use nalgebra::DMatrix;
///
/// let x = DMatrix::from_row_slice(2, 2, &[10.0, 20.0, 30.0, 40.0]);
/// let x1 = add_constant(&x);
/// assert_eq!(x1, DMatrix::from_row_slice(2, 3, &[1.0, 10.0, 20.0, 1.0, 30.0, 40.0]));
/// ```
pub fn add_constant(x: &DMatrix<f64>) -> DMatrix<f64> {
    x.clone().insert_column(0, 1.0)
}

/// Matrix rank by singular values, like `numpy.linalg.matrix_rank`: singular
/// values at or below `S.max() * max(nrows, ncols) * f64::EPSILON` count as zero.
///
/// An empty matrix has rank 0. Returns [`crate::Error::NonFinite`] if `x`
/// contains NaN or infinite values (numpy fails to compute the SVD there).
///
/// # Examples
///
/// ```
/// use ferrometrics::tools::matrix_rank;
/// use nalgebra::DMatrix;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // The second column is twice the first.
/// let x = DMatrix::from_column_slice(3, 2, &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
/// assert_eq!(matrix_rank(&x)?, 1);
/// assert!(matrix_rank(&DMatrix::from_element(1, 1, f64::NAN)).is_err());
/// # Ok(())
/// # }
/// ```
pub fn matrix_rank(x: &DMatrix<f64>) -> crate::Result<usize> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(crate::Error::NonFinite);
    }
    matrix_rank_finite(x)
}

/// [`matrix_rank`] for a matrix already known to be finite.
fn matrix_rank_finite(x: &DMatrix<f64>) -> crate::Result<usize> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Ok(0);
    }
    let sv = crate::linalg::svd(x)?.singular_values;
    let tol = sv.max() * x.nrows().max(x.ncols()) as f64 * f64::EPSILON;
    Ok(sv.iter().filter(|s| **s > tol).count())
}

/// Constant detected in a design matrix (statsmodels' `k_constant` and `const_idx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConstantInfo {
    /// 1 if the model has a constant (explicit or implicit), else 0.
    pub k_constant: usize,
    /// Column index of an explicit constant; `None` if there is none or it is implicit.
    pub const_idx: Option<usize>,
}

/// Port of `ModelData._handle_constant` in `statsmodels.base.data` with
/// `hasconst=None`.
///
/// 1. Columns with `max == min` are constant. One nonzero constant column, or
///    among several the first column of ones (else the first nonzero one), is the
///    explicit constant.
/// 2. If there is none (no constant column, or only all-zero ones), look for an
///    implicit constant: a linear combination of columns equal to a column of
///    ones, e.g. a full set of dummies. That holds when adding a column of ones
///    does not raise the rank.
pub(crate) fn detect_constant(x: &DMatrix<f64>) -> ConstantInfo {
    let none = ConstantInfo {
        k_constant: 0,
        const_idx: None,
    };
    if x.nrows() == 0 {
        return none;
    }
    let const_cols: Vec<usize> = (0..x.ncols())
        .filter(|&j| {
            let c = x.column(j);
            c.iter().all(|v| *v == c[0])
        })
        .collect();
    let mean_of = |j: usize| x.column(j).mean();
    let explicit = if let [j] = const_cols[..] {
        (mean_of(j) != 0.0).then_some(j)
    } else {
        const_cols
            .iter()
            .copied()
            .find(|&j| mean_of(j) == 1.0)
            .or_else(|| const_cols.iter().copied().find(|&j| mean_of(j) != 0.0))
    };
    if let Some(j) = explicit {
        return ConstantInfo {
            k_constant: 1,
            const_idx: Some(j),
        };
    }
    let augmented = x.clone().insert_column(0, 1.0);
    // A matrix beyond the range of `f64` has no rank to compare; the fit rejects
    // such a design on its own, so report no implicit constant here.
    let same_rank = match (matrix_rank_finite(x), matrix_rank_finite(&augmented)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    ConstantInfo {
        k_constant: usize::from(same_rank),
        const_idx: None,
    }
}

/// statsmodels' `k_constant`: 1 when the design has an explicit constant column
/// or an implicit one (see [`detect_constant`]), else 0. R-squared and the F
/// statistic are computed around the mean when it is 1.
pub(crate) fn k_constant(x: &DMatrix<f64>) -> usize {
    detect_constant(x).k_constant
}

/// Variable names of a fitted model, as used by statsmodels for `endog_names`
/// and `exog_names`. Formula interfaces fill them from the formula.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelNames {
    /// Name of the response variable.
    pub endog: String,
    /// Names of the columns of the design matrix.
    pub exog: Vec<String>,
    /// The fitted formula design (patsy's `model.data.design_info`), set by the formula
    /// functions and passed on to the results.
    pub(crate) design_info: Option<crate::formula::DesignInfo>,
}

impl ModelNames {
    /// statsmodels' default names for array input: `y`, `const` for a constant
    /// column and `x1`, `x2`, ... for the others.
    pub(crate) fn default_for(x: &DMatrix<f64>) -> Self {
        let const_idx = x
            .column_iter()
            .position(|c| c.nrows() > 0 && c[0] != 0.0 && c.iter().all(|v| *v == c[0]));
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
            design_info: None,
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
            design_info: None,
        })
    }
}
