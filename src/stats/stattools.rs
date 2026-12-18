//! Assorted statistics for residuals (`statsmodels.stats.stattools`).

use nalgebra::DVector;

use super::chi2_sf;
use crate::error::{Error, Result};
use crate::validate::check_finite;

/// Durbin-Watson statistic, like `statsmodels.stats.stattools.durbin_watson`.
///
/// `sum((e[t] - e[t-1])^2) / sum(e[t]^2)`.
///
/// Returns an error if `resids` has fewer than 2 elements or contains NaN or
/// infinite values. If all residuals are exactly zero the statistic is 0/0 and
/// NaN is returned, as in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::stattools::durbin_watson;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: durbin_watson(res.resid)
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let res = Ols::new(y, add_constant(&x))?.fit()?;
/// let dw = durbin_watson(&res.resid)?;
/// assert!((dw - 3.745_456_521_1).abs() < 1e-9);
///
/// // Fewer than two residuals is an error.
/// assert!(durbin_watson(&DVector::from_vec(vec![1.0])).is_err());
/// # Ok(())
/// # }
/// ```
pub fn durbin_watson(resids: &DVector<f64>) -> Result<f64> {
    check_resids(resids, 2)?;
    let num: f64 = resids
        .as_slice()
        .windows(2)
        .map(|w| (w[1] - w[0]).powi(2))
        .sum();
    Ok(num / resids.norm_squared())
}

/// At least `min` elements, all finite.
fn check_resids(resids: &DVector<f64>, min: usize) -> Result<()> {
    if resids.len() < min {
        return Err(Error::InvalidInput(format!(
            "resids must contain at least {min} elements, got {}",
            resids.len()
        )));
    }
    check_finite("resids", resids.as_slice())
}

/// Result of [`jarque_bera`].
///
/// All fields are NaN if the residuals are constant (zero variance), as in statsmodels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct JarqueBera {
    /// Test statistic (`JB`).
    pub jb: f64,
    /// p-value under the chi-squared(2) null (`JBpv`).
    pub pvalue: f64,
    /// Sample skewness (biased estimator, as `scipy.stats.skew`).
    pub skew: f64,
    /// Sample kurtosis, not excess (`3 + scipy.stats.kurtosis`).
    pub kurtosis: f64,
}

/// Central moments `(m2, m3, m4)` with divisor `n`.
fn central_moments(x: &DVector<f64>) -> (f64, f64, f64) {
    let n = x.len() as f64;
    let mean = x.mean();
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    for v in x.iter() {
        let d = v - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    (m2 / n, m3 / n, m4 / n)
}

/// Biased sample skewness and (non-excess) kurtosis.
fn skew_kurtosis(x: &DVector<f64>) -> (f64, f64) {
    let (m2, m3, m4) = central_moments(x);
    (m3 / m2.powf(1.5), m4 / (m2 * m2))
}

/// Jarque-Bera test of normality, like `statsmodels.stats.stattools.jarque_bera`.
///
/// Returns an error if `resids` has fewer than 2 elements or contains NaN or
/// infinite values. For constant residuals the skewness is 0/0, and every field
/// of the result is NaN, as in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::stattools::jarque_bera;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: jb, jb_pv, skew, kurtosis = jarque_bera(res.resid)
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let res = Ols::new(y, add_constant(&x))?.fit()?;
/// let jb = jarque_bera(&res.resid)?;
/// assert!((jb.jb - 1.143_095_681_8).abs() < 1e-9);
/// assert!((jb.pvalue - 0.564_650_772_3).abs() < 1e-9);
/// assert!((jb.skew - 0.052_770_769_5).abs() < 1e-9);
/// assert!((jb.kurtosis - 1.347_035_808_0).abs() < 1e-9);
/// # Ok(())
/// # }
/// ```
pub fn jarque_bera(resids: &DVector<f64>) -> Result<JarqueBera> {
    check_resids(resids, 2)?;
    let (skew, kurtosis) = skew_kurtosis(resids);
    let n = resids.len() as f64;
    let jb = (n / 6.0) * (skew * skew + 0.25 * (kurtosis - 3.0).powi(2));
    Ok(JarqueBera {
        jb,
        pvalue: chi2_sf(jb, 2.0)?,
        skew,
        kurtosis,
    })
}

/// D'Agostino's skewness z-score (`scipy.stats.skewtest`), for `n >= 8`.
fn skewtest_z(x: &DVector<f64>) -> f64 {
    let n = x.len() as f64;
    let (skew, _) = skew_kurtosis(x);
    let y = skew * (((n + 1.0) * (n + 3.0)) / (6.0 * (n - 2.0))).sqrt();
    let beta2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + (2.0 * (beta2 - 1.0)).sqrt();
    let delta = 1.0 / (0.5 * w2.ln()).sqrt();
    let alpha = (2.0 / (w2 - 1.0)).sqrt();
    let y = if y == 0.0 { 1.0 } else { y };
    delta * (y / alpha + ((y / alpha).powi(2) + 1.0).sqrt()).ln()
}

/// Anscombe-Glynn kurtosis z-score (`scipy.stats.kurtosistest`).
fn kurtosistest_z(x: &DVector<f64>) -> f64 {
    let n = x.len() as f64;
    let (_, b2) = skew_kurtosis(x);
    let e = 3.0 * (n - 1.0) / (n + 1.0);
    let varb2 = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let xx = (b2 - e) / varb2.sqrt();
    let sqrtbeta1 = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * ((6.0 * (n + 3.0) * (n + 5.0)) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a =
        6.0 + 8.0 / sqrtbeta1 * (2.0 / sqrtbeta1 + (1.0 + 4.0 / (sqrtbeta1 * sqrtbeta1)).sqrt());
    let term1 = 1.0 - 2.0 / (9.0 * a);
    let denom = 1.0 + xx * (2.0 / (a - 4.0)).sqrt();
    let term2 = if denom == 0.0 {
        f64::NAN
    } else {
        denom.signum() * ((1.0 - 2.0 / a) / denom.abs()).cbrt()
    };
    (term1 - term2) / (2.0 / (9.0 * a)).sqrt()
}

/// Omnibus normality test (D'Agostino-Pearson), like
/// `statsmodels.stats.stattools.omni_normtest`. Returns `(statistic, pvalue)`.
///
/// With fewer than 8 observations the test is not valid and, as in
/// statsmodels, `(NaN, NaN)` is returned. Constant residuals also give NaN, as
/// in statsmodels. Returns an error if `resids` contains NaN or infinite values.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::stattools::omni_normtest;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: statistic, pvalue = omni_normtest(res.resid)
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let res = Ols::new(y, add_constant(&x))?.fit()?;
/// let (statistic, pvalue) = omni_normtest(&res.resid)?;
/// assert!((statistic - 4.523_851_587_4).abs() < 1e-8);
/// assert!((pvalue - 0.104_149_720_6).abs() < 1e-8);
///
/// // With fewer than 8 observations the test is not valid and returns NaN.
/// let (statistic, _) = omni_normtest(&DVector::from_vec(vec![1.0, 2.0, 4.0]))?;
/// assert!(statistic.is_nan());
/// # Ok(())
/// # }
/// ```
pub fn omni_normtest(resids: &DVector<f64>) -> Result<(f64, f64)> {
    check_finite("resids", resids.as_slice())?;
    if resids.len() < 8 {
        return Ok((f64::NAN, f64::NAN));
    }
    let s = skewtest_z(resids);
    let k = kurtosistest_z(resids);
    let stat = s * s + k * k;
    Ok((stat, chi2_sf(stat, 2.0)?))
}
