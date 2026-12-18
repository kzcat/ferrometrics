//! Autocorrelation estimates and unit-root tests
//! (`statsmodels.tsa.stattools`).

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

use super::adfvalues::{AdfRegression, mackinnoncrit, mackinnonp};
use crate::error::{Error, Result};
use crate::regression::{Ols, OlsResults};
use crate::validate::check_alpha;

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

fn check_finite(x: &[f64]) -> Result<()> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// Reject a series whose values are all equal: the sample variance is zero
/// and every correlation-based statistic is 0/0. (statsmodels returns NaN
/// with a warning; this crate returns an error instead.)
pub(crate) fn check_not_constant(x: &[f64], what: &str) -> Result<()> {
    if x.windows(2).all(|w| w[0] == w[1]) {
        return Err(Error::InvalidInput(format!(
            "{what}: the series is constant (zero variance)"
        )));
    }
    Ok(())
}

/// A statistic computed from valid-looking input came out non-finite (for
/// example because of overflow or a perfect fit).
fn check_result(what: &str, values: &[f64]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "{what} is not finite: the series is degenerate or overflowed"
        )))
    }
}

/// Least-squares solution like `numpy.linalg.lstsq(rcond=None)`.
///
/// Full-rank problems (the usual case) go through a QR decomposition; a
/// numerically rank-deficient design falls back to the minimum-norm SVD solution.
fn lstsq(x: &DMatrix<f64>, y: &DVector<f64>) -> Result<DVector<f64>> {
    let rcond = f64::EPSILON * x.nrows().max(x.ncols()) as f64;
    if x.nrows() >= x.ncols() {
        let (q, r) = x.clone().qr().unpack();
        let diag: Vec<f64> = (0..r.ncols()).map(|i| r[(i, i)].abs()).collect();
        let max = diag.iter().copied().fold(0.0, f64::max);
        let min = diag.iter().copied().fold(f64::INFINITY, f64::min);
        if min > rcond * max * 10.0
            && let Some(sol) = r.solve_upper_triangular(&q.tr_mul(y))
        {
            return Ok(sol);
        }
    }
    let svd = crate::linalg::svd(x)?;
    let tol = rcond * svd.singular_values.max();
    svd.solve(y, tol).map_err(|e| Error::LinAlg(e.to_string()))
}

/// OLS fit that refuses an exact fit.
///
/// When the regression reproduces `y` up to rounding (`ssr` below about
/// `(eps * |y|)^2`), the t-statistics are 0/0 and `Ols` would hand back
/// NaN or meaningless values; the callers' statistics are undefined there.
pub(crate) fn checked_ols(y: DVector<f64>, x: DMatrix<f64>, what: &str) -> Result<OlsResults> {
    let yy = y.norm_squared();
    let beta = lstsq(&x, &y)?;
    let ssr = (&y - &x * beta).norm_squared();
    if !ssr.is_finite() || ssr <= 1e-24 * yy {
        return Err(Error::InvalidInput(format!(
            "{what}: the regression fits the data exactly (or overflowed), so the \
             statistic is undefined"
        )));
    }
    Ols::new(y, x)?.fit()
}

// ---------------------------------------------------------------------------
// acf
// ---------------------------------------------------------------------------

/// Options for [`acf`]; `Default` matches the statsmodels defaults.
///
/// The struct is `#[non_exhaustive]` so options can be added without a
/// breaking change; build it with [`AcfOptions::new`] and the chained setters
/// (struct literals are not available outside this crate).
///
/// ```
/// use ferrometrics::tsa::AcfOptions;
///
/// let opts = AcfOptions::new().nlags(5).alpha(0.05).adjusted(true);
/// assert_eq!(opts.nlags, Some(5));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct AcfOptions {
    /// Use denominators `n - k` instead of `n` for the autocovariances.
    pub adjusted: bool,
    /// Number of lags; `None` uses `min(int(10 * log10(nobs)), nobs - 1)`.
    pub nlags: Option<usize>,
    /// If set, also compute `(1 - alpha)` confidence intervals.
    pub alpha: Option<f64>,
    /// Use Bartlett's formula for the standard errors (otherwise `1/sqrt(nobs)`).
    pub bartlett_confint: bool,
}

impl AcfOptions {
    /// The statsmodels defaults (same as `AcfOptions::default()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Use denominators `n - k` instead of `n` for the autocovariances.
    pub fn adjusted(mut self, adjusted: bool) -> Self {
        self.adjusted = adjusted;
        self
    }

    /// Number of lags (must be smaller than the number of observations).
    pub fn nlags(mut self, nlags: usize) -> Self {
        self.nlags = Some(nlags);
        self
    }

    /// Also compute `(1 - alpha)` confidence intervals (`0 < alpha < 1`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// Use Bartlett's formula for the confidence interval widths.
    pub fn bartlett_confint(mut self, bartlett: bool) -> Self {
        self.bartlett_confint = bartlett;
        self
    }
}

impl Default for AcfOptions {
    fn default() -> Self {
        Self {
            adjusted: false,
            nlags: None,
            alpha: None,
            bartlett_confint: true,
        }
    }
}

/// Result of [`acf`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AcfResult {
    /// Autocorrelations for lags `0..=nlags`.
    pub acf: Vec<f64>,
    /// `(lower, upper)` confidence bands per lag, centred on the estimate;
    /// present when `alpha` was given.
    pub confint: Option<Vec<(f64, f64)>>,
}

/// Autocovariances for lags `0..=nlag` of the demeaned series (`acovf`).
fn acovf(x: &[f64], adjusted: bool, nlag: usize) -> Vec<f64> {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let xo: Vec<f64> = x.iter().map(|v| v - mean).collect();
    (0..=nlag)
        .map(|k| {
            let s: f64 = xo[k..].iter().zip(&xo[..n - k]).map(|(a, b)| a * b).sum();
            if adjusted {
                s / (n - k) as f64
            } else {
                s / n as f64
            }
        })
        .collect()
}

/// Sample autocorrelation function, like `statsmodels.tsa.stattools.acf`
/// (the FFT and direct estimators agree up to rounding, so the direct one is used).
///
/// Errors: fewer than two observations, NaN or infinite values, a constant
/// series (statsmodels returns NaN there), `nlags >= nobs`, or an `alpha`
/// outside `(0, 1)`. Every returned value is finite.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{AcfOptions, acf};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: acf(y, nlags=5, alpha=0.05, fft=False)
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // `y` is a simulated AR(1) series with 100 observations (the noise generator is hidden).
/// let mut y = Vec::new();
/// let mut prev = 0.0;
/// for _ in 0..100 {
///     prev = 0.7 * prev + noise();
///     y.push(prev);
/// }
/// let res = acf(&y, &AcfOptions::new().nlags(5).alpha(0.05))?;
/// assert_eq!(res.acf.len(), 6);
/// assert_eq!(res.acf[0], 1.0);
/// assert!((res.acf[1] - 0.687_810_958_5).abs() < 1e-9);
/// // `confint` has one (lower, upper) pair per lag, centred on the estimate.
/// let (lower, upper) = res.confint.as_ref().expect("alpha was given")[1];
/// assert!((lower - 0.491_814_560_1).abs() < 1e-8);
/// assert!((upper - 0.883_807_357_0).abs() < 1e-8);
/// # Ok(())
/// # }
/// ```
pub fn acf(x: &[f64], opts: &AcfOptions) -> Result<AcfResult> {
    check_finite(x)?;
    if let Some(alpha) = opts.alpha {
        check_alpha(alpha)?;
    }
    let nobs = x.len();
    if nobs < 2 {
        return Err(Error::InsufficientObservations { nobs, rank: 2 });
    }
    check_not_constant(x, "acf")?;
    let nlags = opts
        .nlags
        .unwrap_or_else(|| ((10.0 * (nobs as f64).log10()) as usize).min(nobs - 1));
    if nlags > nobs - 1 {
        return Err(Error::InvalidInput(format!(
            "nlags ({nlags}) must be smaller than nobs - 1 ({})",
            nobs - 1
        )));
    }
    let avf = acovf(x, opts.adjusted, nlags);
    let acf: Vec<f64> = avf.iter().map(|v| v / avf[0]).collect();
    check_result("acf", &acf)?;

    let confint: Option<Vec<(f64, f64)>> = opts.alpha.map(|alpha| {
        let n = nobs as f64;
        let mut var = vec![1.0 / n; nlags + 1];
        if opts.bartlett_confint {
            var[0] = 0.0;
            let mut cum = 0.0;
            // varacf[k] = (1 + 2 * sum_{j=1}^{k-1} acf[j]^2) / n for k >= 2
            for k in 2..=nlags {
                cum += acf[k - 1].powi(2);
                var[k] *= 1.0 + 2.0 * cum;
            }
        }
        let z = std_normal().inverse_cdf(1.0 - alpha / 2.0);
        acf.iter()
            .zip(&var)
            .map(|(a, v)| {
                let w = z * v.sqrt();
                (a - w, a + w)
            })
            .collect()
    });
    if let Some(ci) = &confint {
        let flat: Vec<f64> = ci.iter().flat_map(|&(a, b)| [a, b]).collect();
        check_result("acf confint", &flat)?;
    }
    Ok(AcfResult { acf, confint })
}

// ---------------------------------------------------------------------------
// pacf
// ---------------------------------------------------------------------------

/// Estimation method for [`pacf`] (`method` argument in statsmodels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PacfMethod {
    /// `"ywadjusted"` / `"yw"`: Yule-Walker with `n - k` autocovariance
    /// denominators. The default in statsmodels 0.14.
    #[default]
    YwAdjusted,
    /// `"ywm"` / `"ywmle"`: Yule-Walker with `n` denominators.
    YwMle,
    /// `"ols"`: regression on a constant and lags, using all available observations.
    Ols,
    /// `"ols-inefficient"`: demeaned series, one common sample for every lag.
    OlsInefficient,
    /// `"ols-adjusted"`: `"ols"` scaled by `n / (n - lag)`.
    OlsAdjusted,
}

/// Result of [`pacf`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PacfResult {
    /// Partial autocorrelations for lags `0..=nlags`.
    pub pacf: Vec<f64>,
    /// `(lower, upper)` bands `pacf +- z / sqrt(nobs)`; the lag-0 band is
    /// degenerate. Present when `alpha` was given.
    pub confint: Option<Vec<(f64, f64)>>,
}

fn pacf_yw(x: &[f64], nlags: usize, adjusted: bool) -> Result<Vec<f64>> {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let xo: Vec<f64> = x.iter().map(|v| v - mean).collect();
    // r[k] as in `yule_walker`: r[0] uses n, r[k] uses n - k (adjusted) or n.
    let r: Vec<f64> = (0..=nlags)
        .map(|k| {
            let s: f64 = xo[k..].iter().zip(&xo[..n - k]).map(|(a, b)| a * b).sum();
            if k == 0 || !adjusted {
                s / n as f64
            } else {
                s / (n - k) as f64
            }
        })
        .collect();
    let mut out = vec![1.0];
    for k in 1..=nlags {
        let toep = DMatrix::from_fn(k, k, |i, j| r[i.abs_diff(j)]);
        let rhs = DVector::from_fn(k, |i, _| r[i + 1]);
        let rho = match toep.clone().lu().solve(&rhs) {
            Some(s) if s.iter().all(|v| v.is_finite()) => s,
            // numpy falls back to the pseudo-inverse for a singular matrix.
            _ => lstsq(&toep, &rhs)?,
        };
        out.push(rho[k - 1]);
    }
    Ok(out)
}

fn pacf_ols(x: &[f64], nlags: usize, efficient: bool, adjusted: bool) -> Result<Vec<f64>> {
    let n = x.len();
    let mut out = vec![1.0];
    if efficient {
        for k in 1..=nlags {
            // rows t = k..n, columns [1, x[t-1], ..., x[t-k]]
            let rows = n - k;
            let design =
                DMatrix::from_fn(rows, k + 1, |i, j| if j == 0 { 1.0 } else { x[k + i - j] });
            let y = DVector::from_fn(rows, |i, _| x[k + i]);
            let params = lstsq(&design, &y)?;
            out.push(params[k]);
        }
    } else {
        let mean = x.iter().sum::<f64>() / n as f64;
        let xo: Vec<f64> = x.iter().map(|v| v - mean).collect();
        let rows = n - nlags;
        let lags = DMatrix::from_fn(rows, nlags, |i, j| xo[nlags + i - (j + 1)]);
        let y = DVector::from_fn(rows, |i, _| xo[nlags + i]);
        for k in 1..=nlags {
            let design = lags.columns(0, k).into_owned();
            let params = lstsq(&design, &y)?;
            out.push(params[k - 1]);
        }
    }
    if adjusted {
        let nf = n as f64;
        for (k, v) in out.iter_mut().enumerate() {
            *v *= nf / (nf - k as f64);
        }
    }
    Ok(out)
}

/// Sample partial autocorrelation function, like `statsmodels.tsa.stattools.pacf`.
///
/// `nlags = None` uses `min(int(10 * log10(nobs)), nobs / 2 - 1)` (at least 1).
/// `alpha = Some(a)` adds `(1 - a)` confidence bands based on `1 / sqrt(nobs)`.
///
/// Errors: fewer than four observations, NaN or infinite values, a constant
/// series (statsmodels returns NaN there), `nlags` above half the sample
/// size, or an `alpha` outside `(0, 1)`. Every returned value is finite.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{PacfMethod, pacf};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: pacf(y, nlags=5, method="ywadjusted", alpha=0.05)
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // `y` is a simulated AR(1) series with 100 observations (the noise generator is hidden).
/// let mut y = Vec::new();
/// let mut prev = 0.0;
/// for _ in 0..100 {
///     prev = 0.7 * prev + noise();
///     y.push(prev);
/// }
/// let res = pacf(&y, Some(5), PacfMethod::YwAdjusted, Some(0.05))?;
/// assert_eq!(res.pacf.len(), 6);
/// assert!((res.pacf[1] - 0.694_758_543_99).abs() < 1e-9);
/// // An AR(1) series has partial autocorrelations near zero after lag 1.
/// assert!(res.pacf[2].abs() < 0.1);
/// let (lower, upper) = res.confint.as_ref().expect("alpha was given")[1];
/// assert!((lower - 0.498_762_145_5).abs() < 1e-8);
/// assert!((upper - 0.890_754_942_4).abs() < 1e-8);
/// # Ok(())
/// # }
/// ```
pub fn pacf(
    x: &[f64],
    nlags: Option<usize>,
    method: PacfMethod,
    alpha: Option<f64>,
) -> Result<PacfResult> {
    check_finite(x)?;
    if let Some(alpha) = alpha {
        check_alpha(alpha)?;
    }
    let nobs = x.len();
    if nobs < 4 {
        return Err(Error::InsufficientObservations { nobs, rank: 4 });
    }
    check_not_constant(x, "pacf")?;
    let half = nobs / 2;
    let nlags = nlags
        .unwrap_or_else(|| ((10.0 * (nobs as f64).log10()) as usize).min(half.saturating_sub(1)))
        .max(1);
    if nlags > half {
        return Err(Error::InvalidInput(format!(
            "can only compute partial correlations for lags up to 50% of the sample size; \
             nlags {nlags} must be <= {half}"
        )));
    }
    let pacf = match method {
        PacfMethod::YwAdjusted => pacf_yw(x, nlags, true)?,
        PacfMethod::YwMle => pacf_yw(x, nlags, false)?,
        PacfMethod::Ols => pacf_ols(x, nlags, true, false)?,
        PacfMethod::OlsInefficient => pacf_ols(x, nlags, false, false)?,
        PacfMethod::OlsAdjusted => pacf_ols(x, nlags, true, true)?,
    };
    check_result("pacf", &pacf)?;
    let confint: Option<Vec<(f64, f64)>> = alpha.map(|alpha| {
        let w = std_normal().inverse_cdf(1.0 - alpha / 2.0) / (nobs as f64).sqrt();
        pacf.iter()
            .enumerate()
            .map(|(k, p)| if k == 0 { (*p, *p) } else { (p - w, p + w) })
            .collect()
    });
    if let Some(ci) = &confint {
        let flat: Vec<f64> = ci.iter().flat_map(|&(a, b)| [a, b]).collect();
        check_result("pacf confint", &flat)?;
    }
    Ok(PacfResult { pacf, confint })
}

// ---------------------------------------------------------------------------
// adfuller
// ---------------------------------------------------------------------------

/// Lag-length selection for [`adfuller`] (`autolag` argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AutoLag {
    /// Minimise the AIC over `0..=maxlag` (statsmodels default).
    #[default]
    Aic,
    /// Minimise the BIC over `0..=maxlag`.
    Bic,
    /// Start at `maxlag` and drop lags until the last lag has `|t| >= 1.645`.
    TStat,
}

/// Result of [`adfuller`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AdfResult {
    /// The test statistic (t-ratio of the lagged level).
    pub adfstat: f64,
    /// MacKinnon's approximate p-value.
    pub pvalue: f64,
    /// Number of lagged differences used.
    pub usedlag: usize,
    /// Observations used in the final regression.
    pub nobs: usize,
    /// Critical values at the 1%, 5% and 10% levels.
    pub critical_values: [f64; 3],
    /// Best information criterion (or |t|) when `autolag` is used.
    pub icbest: Option<f64>,
}

/// Regressor matrix for the ADF regression with `lags` lagged differences.
///
/// Columns: deterministic terms, lagged level, then `lags` lagged differences.
/// Rows are the `n - 1 - lags` usable observations. Returns `(y, X)`.
fn adf_design(
    x: &[f64],
    lags: usize,
    reg: AdfRegression,
    first_row: usize,
) -> (DVector<f64>, DMatrix<f64>) {
    let n = x.len();
    let xdiff: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let rows = n - 1 - first_row;
    let ntrend = reg.ntrend();
    let y = DVector::from_fn(rows, |i, _| xdiff[first_row + i]);
    let design = DMatrix::from_fn(rows, ntrend + 1 + lags, |i, j| {
        let t = first_row + i;
        if j < ntrend {
            // [1, t, t^2] with t = 1..=rows
            ((i + 1) as f64).powi(j as i32)
        } else if j == ntrend {
            x[t]
        } else {
            xdiff[t - (j - ntrend)]
        }
    });
    (y, design)
}

/// Augmented Dickey-Fuller unit-root test, like `statsmodels.tsa.stattools.adfuller`.
///
/// `maxlag = None` uses `ceil(12 * (nobs / 100)^(1/4))`, capped as in
/// statsmodels. With `autolag = None` the regression uses exactly `maxlag` lags.
///
/// Errors: NaN or infinite values, a constant or too short series, `maxlag`
/// above `nobs / 2 - 1 - ntrend`, and degenerate regressions (a perfect fit
/// or zero residual degrees of freedom, where the statsmodels statistic is
/// NaN or infinite). The returned statistics are always finite.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{AdfRegression, AutoLag, adfuller};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: adfuller(y, regression="c", autolag="AIC")
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // `y` is a simulated random walk with 100 observations (the noise generator is hidden).
/// let mut y = Vec::new();
/// let mut prev = 0.0;
/// for _ in 0..100 {
///     prev += noise();
///     y.push(prev);
/// }
/// let res = adfuller(&y, None, AdfRegression::C, Some(AutoLag::Aic))?;
/// assert!((res.adfstat - -1.237_229_523_7).abs() < 1e-8);
/// assert!((res.pvalue - 0.657_379_065_5).abs() < 1e-8);
/// assert_eq!((res.usedlag, res.nobs), (0, 99));
/// // Critical values at the 1%, 5% and 10% levels.
/// assert!((res.critical_values[1] - -2.891_208_211_9).abs() < 1e-8);
/// // A random walk has a unit root: the null is not rejected at 5%.
/// assert!(res.adfstat > res.critical_values[1]);
/// # Ok(())
/// # }
/// ```
pub fn adfuller(
    x: &[f64],
    maxlag: Option<usize>,
    regression: AdfRegression,
    autolag: Option<AutoLag>,
) -> Result<AdfResult> {
    check_finite(x)?;
    let n = x.len();
    let (min, max) = x
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(*v), b.max(*v))
        });
    if n == 0 || max == min {
        return Err(Error::InvalidInput("x is constant or empty".into()));
    }
    let ntrend = regression.ntrend() as isize;
    let cap = (n / 2) as isize - ntrend - 1;
    let maxlag = match maxlag {
        None => {
            let m = (12.0 * (n as f64 / 100.0).powf(0.25)).ceil() as isize;
            let m = cap.min(m);
            if m < 0 {
                return Err(Error::InvalidInput(
                    "sample size is too short to use selected regression component".into(),
                ));
            }
            m as usize
        }
        Some(m) if cap < 0 || m > cap as usize => {
            return Err(Error::InvalidInput(
                "maxlag must be less than (nobs/2 - 1 - ntrend) where ntrend is the number \
                 of included deterministic regressors"
                    .into(),
            ));
        }
        Some(m) => m,
    };

    let mut icbest = None;
    let usedlag = match autolag {
        None => maxlag,
        Some(method) => {
            // All candidate models share the sample that is valid for `maxlag`.
            let (y, full) = adf_design(x, maxlag, regression, maxlag);
            let ntr = regression.ntrend();
            let mut best: Option<(f64, usize)> = None;
            match method {
                AutoLag::Aic | AutoLag::Bic => {
                    for lag in 0..=maxlag {
                        let xs = full.columns(0, ntr + 1 + lag).into_owned();
                        let res = checked_ols(y.clone(), xs, "adfuller")?;
                        let ic = if method == AutoLag::Aic {
                            res.aic
                        } else {
                            res.bic
                        };
                        // min over (ic, lag) tuples: ties go to the smaller lag.
                        if best.is_none_or(|(b, _)| ic < b) {
                            best = Some((ic, lag));
                        }
                    }
                }
                AutoLag::TStat => {
                    let stop = 1.644_853_626_951_472_2;
                    for lag in (0..=maxlag).rev() {
                        let xs = full.columns(0, ntr + 1 + lag).into_owned();
                        // A candidate that fits exactly has no usable t statistic (NaN in
                        // statsmodels, which is never "significant" and so moves on to the
                        // next smaller lag).
                        let res = match checked_ols(y.clone(), xs, "adfuller") {
                            Ok(res) => res,
                            Err(Error::InvalidInput(_)) => continue,
                            Err(e) => return Err(e),
                        };
                        let t = res.tvalues[ntr + lag].abs();
                        best = Some((t, lag));
                        if t >= stop {
                            break;
                        }
                    }
                }
            }
            let Some((ic, lag)) = best else {
                return Err(Error::InvalidInput(
                    "adfuller: every candidate lag fits the data exactly, so none has a t statistic"
                        .into(),
                ));
            };
            icbest = Some(ic);
            lag
        }
    };

    // Final regression uses every observation available for `usedlag`.
    let (y, design) = adf_design(x, usedlag, regression, usedlag);
    let nobs = y.len();
    let res = checked_ols(y, design, "adfuller")?;
    let adfstat = res.tvalues[regression.ntrend()];
    check_result("adfuller statistic", &[adfstat])?;
    if let Some(ic) = icbest {
        check_result("adfuller information criterion", &[ic])?;
    }
    Ok(AdfResult {
        adfstat,
        pvalue: mackinnonp(adfstat, regression)?,
        usedlag,
        nobs,
        critical_values: mackinnoncrit(regression, nobs as f64)?,
        icbest,
    })
}

// ---------------------------------------------------------------------------
// kpss
// ---------------------------------------------------------------------------

/// Null hypothesis of [`kpss`]: stationarity around a level or a linear trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum KpssRegression {
    /// `"c"`: level stationarity (default).
    #[default]
    C,
    /// `"ct"`: trend stationarity.
    Ct,
}

/// Bandwidth choice for [`kpss`] (`nlags` argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum KpssLags {
    /// `"auto"`: Hobijn, Franses and Ooms (1998) data-dependent bandwidth (default).
    #[default]
    Auto,
    /// `"legacy"`: `int(ceil(12 * (nobs / 100)^(1/4)))`.
    Legacy,
    /// A fixed number of lags.
    Fixed(usize),
}

/// Result of [`kpss`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct KpssResult {
    /// The KPSS test statistic.
    pub stat: f64,
    /// P-value interpolated from the critical-value table. It is clipped to
    /// `[0.01, 0.10]`: at the ends the true p-value is smaller or larger.
    pub pvalue: f64,
    /// Number of lags used for the long-run variance.
    pub lags: usize,
    /// Critical values at the 10%, 5%, 2.5% and 1% levels.
    pub crit: [f64; 4],
}

/// Equation 10 of Kwiatkowski et al. (1992): Bartlett-kernel long-run variance.
fn sigma_est_kpss(resids: &[f64], lags: usize) -> f64 {
    let n = resids.len();
    let mut s = resids.iter().map(|r| r * r).sum::<f64>();
    for i in 1..=lags {
        let prod: f64 = resids[i..]
            .iter()
            .zip(&resids[..n - i])
            .map(|(a, b)| a * b)
            .sum();
        s += 2.0 * prod * (1.0 - i as f64 / (lags as f64 + 1.0));
    }
    s / n as f64
}

fn kpss_autolag(resids: &[f64]) -> usize {
    let n = resids.len();
    let nf = n as f64;
    let covlags = nf.powf(2.0 / 9.0) as usize;
    let mut s0 = resids.iter().map(|r| r * r).sum::<f64>() / nf;
    let mut s1 = 0.0;
    for i in 1..=covlags {
        let prod: f64 = resids[i..]
            .iter()
            .zip(&resids[..n - i])
            .map(|(a, b)| a * b)
            .sum();
        let prod = prod / (nf / 2.0);
        s0 += prod;
        s1 += i as f64 * prod;
    }
    let s_hat = s1 / s0;
    let gamma_hat = 1.1447 * (s_hat * s_hat).powf(1.0 / 3.0);
    (gamma_hat * nf.powf(1.0 / 3.0)) as usize
}

/// `numpy.interp` for increasing `xp`, clamped at both ends.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let i = xp.partition_point(|v| *v <= x) - 1;
    fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / (xp[i + 1] - xp[i])
}

/// KPSS stationarity test, like `statsmodels.tsa.stattools.kpss`.
///
/// The null hypothesis is that the series is stationary around a level
/// (`C`) or a deterministic trend (`Ct`).
///
/// Errors: NaN or infinite values, fewer than two observations (three for
/// `Ct`), `Fixed(l)` with `l >= nobs`, and degenerate series (constant, or
/// perfectly explained by the trend) whose statistic would be NaN.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{KpssLags, KpssRegression, kpss};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: kpss(y, regression="c", nlags="auto")
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // `y` is a simulated AR(1) series with 100 observations (the noise generator is hidden).
/// let mut y = Vec::new();
/// let mut prev = 0.0;
/// for _ in 0..100 {
///     prev = 0.7 * prev + noise();
///     y.push(prev);
/// }
/// let res = kpss(&y, KpssRegression::C, KpssLags::Auto)?;
/// assert!((res.stat - 0.344_867_668_9).abs() < 1e-8);
/// assert_eq!(res.lags, 5);
/// // The p-value is interpolated from a table and clipped to [0.01, 0.10].
/// assert_eq!(res.pvalue, 0.1);
/// // Critical values at the 10%, 5%, 2.5% and 1% levels.
/// assert_eq!(res.crit, [0.347, 0.463, 0.574, 0.739]);
/// # Ok(())
/// # }
/// ```
pub fn kpss(x: &[f64], regression: KpssRegression, nlags: KpssLags) -> Result<KpssResult> {
    check_finite(x)?;
    let nobs = x.len();
    if nobs < 2 {
        return Err(Error::InsufficientObservations { nobs, rank: 2 });
    }
    check_not_constant(x, "kpss")?;
    let (resids, crit): (Vec<f64>, [f64; 4]) = match regression {
        KpssRegression::Ct => {
            let design =
                DMatrix::from_fn(nobs, 2, |i, j| if j == 0 { 1.0 } else { (i + 1) as f64 });
            let res = checked_ols(DVector::from_column_slice(x), design, "kpss")?;
            (
                res.resid.iter().copied().collect(),
                [0.119, 0.146, 0.176, 0.216],
            )
        }
        KpssRegression::C => {
            let mean = x.iter().sum::<f64>() / nobs as f64;
            (
                x.iter().map(|v| v - mean).collect(),
                [0.347, 0.463, 0.574, 0.739],
            )
        }
    };
    let lags = match nlags {
        KpssLags::Legacy => {
            let l = (12.0 * (nobs as f64 / 100.0).powf(0.25)).ceil() as usize;
            l.min(nobs - 1)
        }
        KpssLags::Auto => kpss_autolag(&resids).min(nobs - 1),
        KpssLags::Fixed(l) => {
            if l >= nobs {
                return Err(Error::InvalidInput(format!(
                    "lags ({l}) must be < number of observations ({nobs})"
                )));
            }
            l
        }
    };
    let eta = resids
        .iter()
        .scan(0.0, |acc, r| {
            *acc += r;
            Some(*acc * *acc)
        })
        .sum::<f64>()
        / (nobs as f64).powi(2);
    let stat = eta / sigma_est_kpss(&resids, lags);
    check_result("kpss statistic", &[stat])?;
    let pvalue = interp(stat, &crit, &[0.10, 0.05, 0.025, 0.01]);
    Ok(KpssResult {
        stat,
        pvalue,
        lags,
        crit,
    })
}
