//! MacKinnon approximate p-values and critical values for the (augmented)
//! Dickey-Fuller test (`statsmodels.tsa.adfvalues`, `N = 1` only).
//!
//! The p-value surface is MacKinnon (1994); the critical values use the
//! updated response surfaces of MacKinnon (2010), except for the no-constant
//! case which keeps the 1996 values, as in statsmodels.

use statrs::distribution::{ContinuousCDF, Normal};

use crate::error::{Error, Result};

/// Deterministic terms in the Dickey-Fuller regression
/// (`regression` argument of `adfuller`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdfRegression {
    /// `"n"`: no constant, no trend.
    N,
    /// `"c"`: constant only.
    C,
    /// `"ct"`: constant and linear trend.
    Ct,
    /// `"ctt"`: constant, linear and quadratic trend.
    Ctt,
}

impl AdfRegression {
    /// Number of deterministic regressors (`ntrend` in statsmodels).
    pub(crate) fn ntrend(self) -> usize {
        match self {
            Self::N => 0,
            Self::C => 1,
            Self::Ct => 2,
            Self::Ctt => 3,
        }
    }

    fn tables(self) -> &'static Tables {
        match self {
            Self::N => &NC,
            Self::C => &C,
            Self::Ct => &CT,
            Self::Ctt => &CTT,
        }
    }
}

/// Coefficients of one regression type for `N = 1`. Polynomial coefficients
/// are in ascending order, i.e. `c[0] + c[1] x + c[2] x^2 + ...`.
struct Tables {
    tau_max: f64,
    tau_min: f64,
    tau_star: f64,
    small_p: [f64; 3],
    large_p: [f64; 4],
    /// MacKinnon (2010) rows for the 1%, 5%, 10% levels: `[inf, 1/n, 1/n^2, 1/n^3]`.
    crit: [[f64; 4]; 3],
}

const NC: Tables = Tables {
    tau_max: f64::INFINITY,
    tau_min: -19.04,
    tau_star: -1.04,
    small_p: [0.6344, 1.2378, 0.032496],
    large_p: [0.4797, 0.93557, -0.06999, 0.033066],
    crit: [
        [-2.56574, -2.2358, -3.627, 0.0],
        [-1.941, -0.2686, -3.365, 31.223],
        [-1.61682, 0.2656, -2.714, 25.364],
    ],
};

const C: Tables = Tables {
    tau_max: 2.74,
    tau_min: -18.83,
    tau_star: -1.61,
    small_p: [2.1659, 1.4412, 0.038269],
    large_p: [1.7339, 0.93202, -0.12745, -0.010368],
    crit: [
        [-3.43035, -6.5393, -16.786, -79.433],
        [-2.86154, -2.8903, -4.234, -40.040],
        [-2.56677, -1.5384, -2.809, 0.0],
    ],
};

const CT: Tables = Tables {
    tau_max: 0.7,
    tau_min: -16.18,
    tau_star: -2.89,
    small_p: [3.2512, 1.6047, 0.049588],
    large_p: [2.5261, 0.61654, -0.37956, -0.060285],
    crit: [
        [-3.95877, -9.0531, -28.428, -134.155],
        [-3.41049, -4.3904, -9.036, -45.374],
        [-3.12705, -2.5856, -3.925, -22.38],
    ],
};

const CTT: Tables = Tables {
    tau_max: 0.54,
    tau_min: -17.17,
    tau_star: -3.21,
    small_p: [4.0003, 1.658, 0.048288],
    large_p: [3.0778, 0.49529, -0.41477, -0.059359],
    crit: [
        [-4.37113, -11.5882, -35.819, -334.047],
        [-3.83239, -5.9057, -12.49, -118.284],
        [-3.55326, -3.6596, -5.293, -63.559],
    ],
};

/// Horner evaluation of an ascending-order polynomial.
fn polyval(coef: &[f64], x: f64) -> f64 {
    coef.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

/// MacKinnon's approximate p-value for an ADF test statistic
/// (`mackinnonp(teststat, regression, N=1)`).
///
/// Statistics above the table's upper bound (including `+inf`) give `1.0`,
/// below the lower bound (including `-inf`) `0.0`. A NaN statistic is an error.
pub fn mackinnonp(teststat: f64, regression: AdfRegression) -> Result<f64> {
    if teststat.is_nan() {
        return Err(Error::InvalidInput("teststat is NaN".into()));
    }
    let t = regression.tables();
    if teststat > t.tau_max || teststat == f64::INFINITY {
        return Ok(1.0);
    }
    if teststat < t.tau_min {
        return Ok(0.0);
    }
    let z = if teststat <= t.tau_star {
        polyval(&t.small_p, teststat)
    } else {
        polyval(&t.large_p, teststat)
    };
    Ok(Normal::new(0.0, 1.0).expect("standard normal").cdf(z))
}

/// MacKinnon (2010) critical values at the 1%, 5% and 10% levels
/// (`mackinnoncrit(N=1, regression, nobs)`).
///
/// Pass `f64::INFINITY` for `nobs` to get the asymptotic values. `nobs` must
/// be positive and not NaN.
pub fn mackinnoncrit(regression: AdfRegression, nobs: f64) -> Result<[f64; 3]> {
    if nobs.is_nan() || nobs <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "nobs must be positive, got {nobs}"
        )));
    }
    let t = regression.tables();
    let mut out = [0.0; 3];
    for (o, row) in out.iter_mut().zip(&t.crit) {
        *o = if nobs.is_infinite() {
            row[0]
        } else {
            polyval(row, 1.0 / nobs)
        };
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "critical values are not finite for nobs = {nobs}"
        )));
    }
    Ok(out)
}
