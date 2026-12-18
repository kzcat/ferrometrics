//! Shared input checks. Every public entry point validates its inputs here so
//! invalid input returns an [`Error`] instead of panicking or producing
//! non-finite statistics.

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};

/// `y` and `x` describe a non-empty design: same number of rows, at least one
/// row and one column, all values finite.
pub(crate) fn check_design(y: &DVector<f64>, x: &DMatrix<f64>) -> Result<()> {
    if y.len() != x.nrows() {
        return Err(Error::DimensionMismatch {
            y: y.len(),
            x: x.nrows(),
        });
    }
    if x.nrows() == 0 {
        return Err(Error::InvalidInput("the data has no observations".into()));
    }
    if x.ncols() == 0 {
        return Err(Error::InvalidInput(
            "the design matrix has no columns".into(),
        ));
    }
    if y.iter().chain(x.iter()).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// Significance level for confidence intervals: finite and strictly between 0 and 1.
pub(crate) fn check_alpha(alpha: f64) -> Result<()> {
    if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "alpha must be strictly between 0 and 1, got {alpha}"
        )))
    }
}

/// Every value of `values` is finite.
// Used by the module workers of the hardening pass; the allow is removed after they land.
#[allow(dead_code)]
pub(crate) fn check_finite(name: &str, values: &[f64]) -> Result<()> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(Error::InvalidInput(format!(
            "{name}[{i}] is not finite ({})",
            values[i]
        ))),
    }
}

/// A scalar parameter is finite and strictly positive.
// Used by the module workers of the hardening pass; the allow is removed after they land.
#[allow(dead_code)]
pub(crate) fn check_positive(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn design_rejects_empty_and_mismatch() {
        let y = DVector::<f64>::zeros(0);
        assert!(check_design(&y, &DMatrix::zeros(0, 2)).is_err());
        assert!(check_design(&DVector::zeros(3), &DMatrix::zeros(3, 0)).is_err());
        assert!(check_design(&DVector::zeros(2), &DMatrix::zeros(3, 1)).is_err());
        assert!(check_design(&DVector::zeros(3), &DMatrix::zeros(3, 1)).is_ok());
    }

    #[test]
    fn alpha_bounds() {
        for bad in [0.0, 1.0, -0.1, 2.0, f64::NAN, f64::INFINITY] {
            assert!(check_alpha(bad).is_err(), "{bad}");
        }
        assert!(check_alpha(0.05).is_ok());
    }

    #[test]
    fn finite_and_positive() {
        assert!(check_finite("p", &[1.0, f64::NAN]).is_err());
        assert!(check_finite("p", &[1.0, 2.0]).is_ok());
        assert!(check_positive("s", 0.0).is_err());
        assert!(check_positive("s", f64::NAN).is_err());
        assert!(check_positive("s", 1e-300).is_ok());
    }
}
