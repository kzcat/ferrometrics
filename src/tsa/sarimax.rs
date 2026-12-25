//! Seasonal ARIMA with deterministic trend, estimated by exact maximum
//! likelihood through the Kalman filter
//! (`statsmodels.tsa.statespace.sarimax.SARIMAX`).

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use statrs::distribution::{ContinuousCDF, Normal};

use super::ar_model::{MAX_FORECAST_STEPS, Trend};
use super::optimize::lbfgs;
use super::statespace::{
    FilterOutput, KRON_MAX_ORDER, Scalar, Ssm, forecast, kalman_filter, kron_lyapunov_wide, solve,
    solve_discrete_lyapunov,
};
use crate::error::{Error, Result};
use crate::validate::{check_alpha, check_finite, check_positive};

/// Largest state vector the filter accepts. The state-space matrices are
/// dense (`m x m`), so this only guards against absurd orders such as
/// `s = usize::MAX`; every realistic seasonal model is far below it.
const MAX_STATES: usize = 2048;

/// Variance of the approximate diffuse initialization (`initial_variance`).
const DIFFUSE_VARIANCE: f64 = 1e6;

/// Ratio of the largest variance of the stationary initialization to `sigma2` above
/// which the Kalman filter runs in double-double arithmetic (issue #94).
///
/// The filter subtracts covariances of the size of the initial variance to get forecast
/// error variances of the size of `sigma2`, and the rounding of the initialization to
/// `f64` alone moves those by `eps` times the initial variance. Measured against a
/// 100-digit filter (`tools/differential/kalman_mpref.py`; AR(2) with one root at
/// `1 - 1e-k`, k = 4 to 15, the other at 0.5 or 0.9, on two series; findings (o) in
/// `tools/differential/findings/README.md`), the relative error of the `f64` log-likelihood
/// is up to 7e-18 times this ratio: at most 1.8e-9 below 1e9 (largest term error 1.5e-7),
/// 8.5e-9 at 5e9, 1e-3 at 5e14, and the log-likelihood is not finite at 4.5e16. The
/// double-double filter is within 1e-15 of the reference over the whole range. Below the
/// threshold the conventional `f64` filter of statsmodels runs unchanged, bit for bit.
/// The diffuse states of the approximate diffuse initialization are not counted (their
/// rounding is measured separately, findings (n)). Below the threshold the double-double
/// filter also runs where the conventional one breaks down
/// ([`Sarimax::filter_with_fallback`]).
const HUGE_INIT_RATIO: f64 = 1e9;

/// The stationary initialization in double-double arithmetic when its largest
/// variance is more than [`HUGE_INIT_RATIO`] times `sigma2`, or always with `force`
/// (`pb` is the `f64` solution; the block has `ko` states). `None` below the threshold,
/// or when the wide solve is not available (more than 20 states) or fails.
fn huge_init_wide<T: Scalar>(
    tb: &[T],
    qb: &[T],
    pb: &[T],
    sigma2: T,
    ko: usize,
    force: bool,
) -> Option<Vec<T::Wide>> {
    let largest = (0..ko).fold(0.0_f64, |acc, i| acc.max(pb[i * ko + i].re()));
    if !(force || largest > HUGE_INIT_RATIO * sigma2.re()) || ko * ko > KRON_MAX_ORDER {
        return None;
    }
    kron_lyapunov_wide(tb, qb, ko)
}

/// Parameter blocks of a (constrained or unconstrained) parameter vector.
struct Blocks<'a, T> {
    trend: &'a [T],
    exog: &'a [T],
    ar: &'a [T],
    ma: &'a [T],
    sar: &'a [T],
    sma: &'a [T],
    /// Measurement error variance (or signal-to-noise ratio).
    measurement: Option<&'a T>,
    /// Innovation variance (absent when the scale is concentrated out).
    variance: Option<&'a T>,
}

/// Regressors of a deterministic trend at zero-based time `t` (`trend_offset=1`).
fn trend_row(trend: Trend, t: usize) -> Vec<f64> {
    let mut row = Vec::with_capacity(2);
    if matches!(trend, Trend::C | Trend::Ct) {
        row.push(1.0);
    }
    if matches!(trend, Trend::T | Trend::Ct) {
        row.push((t + 1) as f64);
    }
    row
}

fn trend_count(trend: Trend) -> usize {
    trend_row(trend, 0).len()
}

/// Coefficients of `a(L) b(L)` (both in increasing powers of the lag).
fn polymul<T: Scalar>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = vec![T::from_f64(0.0); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Monahan (1984) / Jones (1980) map from the real line to the stationary
/// region, as `constrain_stationary_univariate` in statsmodels.
pub(crate) fn constrain_stationary<T: Scalar>(x: &[T]) -> Vec<T> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let one = T::from_f64(1.0);
    let r: Vec<T> = x.iter().map(|&v| v / (one + v * v).sqrt()).collect();
    let mut y = vec![vec![T::from_f64(0.0); n]; n];
    for k in 0..n {
        for i in 0..k {
            y[k][i] = y[k - 1][i] + r[k] * y[k - 1][k - i - 1];
        }
        y[k][k] = r[k];
    }
    y[n - 1].iter().map(|&v| -v).collect()
}

/// Inverse of [`constrain_stationary`] (`unconstrain_stationary_univariate`).
pub(crate) fn unconstrain_stationary(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    if n == 0 {
        return Vec::new();
    }
    let mut y = vec![vec![0.0; n]; n];
    y[n - 1] = c.iter().map(|v| -v).collect();
    for k in (1..n).rev() {
        for i in 0..k {
            y[k - 1][i] = (y[k][i] - y[k][k] * y[k][k - i - 1]) / (1.0 - y[k][k] * y[k][k]);
        }
    }
    (0..n)
        .map(|i| {
            let r = y[i][i];
            r / (1.0 - r * r).sqrt()
        })
        .collect()
}

/// `is_invertible` from statsmodels: all roots of the companion matrix of
/// `poly` (`[1, c_1, ..., c_n]`) lie inside the unit circle.
///
/// statsmodels computes the companion eigenvalues; we use the equivalent
/// Schur-Cohn step-down recursion (all reflection coefficients inside the
/// unit interval), which avoids eigenvalue iterations that can stall on
/// sparse seasonal polynomials. The two agree except for roots within
/// rounding of the unit circle.
fn is_invertible(poly: &[f64]) -> bool {
    is_invertible_tol(poly, 1e-10)
}

/// [`is_invertible`] with a margin: every reflection coefficient must be
/// smaller than `1 - tol` in absolute value (`tol = 0` is the strict test).
fn is_invertible_tol(poly: &[f64], tol: f64) -> bool {
    let n = poly.len() - 1;
    if n == 0 {
        return true;
    }
    // AR form: x_t = phi_1 x_{t-1} + ... with phi_i = -c_i / c_0.
    let mut a: Vec<f64> = poly[1..].iter().map(|c| -c / poly[0]).collect();
    for k in (0..n).rev() {
        let r = a[k];
        if r.is_nan() || r.abs() >= 1.0 - tol {
            return false;
        }
        let denom = 1.0 - r * r;
        a = (0..k).map(|i| (a[i] + r * a[k - 1 - i]) / denom).collect();
    }
    true
}

/// `np.linalg.pinv(x) @ y` with numpy's default cutoff `1e-15 * max(sv)`.
fn lstsq(x: &DMatrix<f64>, y: &DVector<f64>) -> Result<DVector<f64>> {
    if x.ncols() == 0 {
        return Ok(DVector::zeros(0));
    }
    let svd = crate::linalg::svd(x)?;
    let tol = 1e-15 * svd.singular_values.max();
    svd.solve(y, tol).map_err(|e| Error::LinAlg(e.to_string()))
}

/// Seasonal and simple differencing as `statsmodels.tsa.statespace.tools.diff`
/// (seasonal differences first).
fn difference(x: &[f64], d: usize, big_d: usize, s: usize) -> Vec<f64> {
    let mut v = x.to_vec();
    for _ in 0..big_d {
        v = (s..v.len()).map(|t| v[t] - v[t - s]).collect();
    }
    for _ in 0..d {
        v = (1..v.len()).map(|t| v[t] - v[t - 1]).collect();
    }
    v
}

/// Conditional-sum-of-squares starting values, as
/// `SARIMAX._conditional_sum_squares`. Lags are one-based lag numbers.
/// Returns `(trend, ar, ma, variance)`.
#[allow(clippy::type_complexity)]
fn conditional_sum_squares(
    y: &[f64],
    ar_lags: &[usize],
    ma_lags: &[usize],
    trend_rows: &[Vec<f64>],
    k_trend: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Option<f64>)> {
    let k_ar = ar_lags.last().copied().unwrap_or(0);
    let k_ma = ma_lags.last().copied().unwrap_or(0);
    if k_ar + k_ma + k_trend == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), None));
    }
    let n = y.len();
    let k = 2 * k_ma;
    let r = (k + k_ma).max(k_ar);
    let ncols = k_trend + ar_lags.len() + ma_lags.len();
    if n <= r.max(k) || n - r < ncols {
        return Err(Error::InsufficientObservations {
            nobs: n,
            rank: r + ncols,
        });
    }
    let mut resid_ar = Vec::new();
    if k_ma > 0 {
        let rows = n - k;
        let x = DMatrix::from_fn(rows, k, |i, j| y[i + k - 1 - j]);
        let yy = DVector::from_column_slice(&y[k..]);
        let b = lstsq(&x, &yy)?;
        resid_ar = (&yy - &x * b).iter().copied().collect();
    }
    let rows = n - r;
    let x = DMatrix::from_fn(rows, ncols, |i, j| {
        let t = r + i;
        if j < k_trend {
            trend_rows[i][j]
        } else if j < k_trend + ar_lags.len() {
            y[t - ar_lags[j - k_trend]]
        } else {
            let lag = ma_lags[j - k_trend - ar_lags.len()];
            // Residual of time t - lag; resid_ar[0] is time k.
            (t - lag).checked_sub(k).map_or(0.0, |idx| resid_ar[idx])
        }
    });
    let yy = DVector::from_column_slice(&y[r..]);
    let b = lstsq(&x, &yy)?;
    let resid = &yy - &x * &b;
    let b: Vec<f64> = b.iter().copied().collect();
    let kma = ma_lags.len();
    let variance = if resid.len() > kma.max(1) {
        resid.iter().skip(kma).map(|v| v * v).sum::<f64>() / (resid.len() - kma) as f64
    } else {
        let m = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64
    };
    Ok((
        b[..k_trend].to_vec(),
        b[k_trend..k_trend + ar_lags.len()].to_vec(),
        b[k_trend + ar_lags.len()..].to_vec(),
        Some(variance),
    ))
}

/// Seasonal ARIMA model `SARIMAX(endog, order, seasonal_order, trend)` with
/// the statsmodels defaults: no exogenous regressors, no measurement error,
/// `simple_differencing=False` (differencing is part of the state vector,
/// whose states get an approximate diffuse prior with variance `1e6` and are
/// burned from the likelihood), `enforce_stationarity=True`,
/// `enforce_invertibility=True` and `concentrate_scale=False`.
///
/// Parameters are ordered as in statsmodels: trend, regression coefficients
/// (the trend of [`Arima`](super::Arima) and user `exog`), AR, MA, seasonal
/// AR, seasonal MA, measurement error variance, `sigma2`.
///
/// Optional extensions, each a builder method:
/// * [`Sarimax::with_exog`]: regression with SARIMA errors,
///   `y_t = x_t b + u_t`, as `SARIMAX(..., exog=X)` with its default
///   `mle_regression=True` (the regression sits in the observation
///   intercept, so differencing applies to the errors `u_t`, not to `x_t`).
///   Forecasts then need future regressors
///   ([`SarimaxResults::forecast_exog`]).
/// * Missing values: `NaN` in `endog` is allowed. The filter skips the
///   update at those periods; they add nothing to the likelihood, their
///   residual is `NaN`, and `nobs_effective` still only subtracts the burn.
/// * [`Sarimax::measurement_error`]: adds an observation noise variance.
/// * [`Sarimax::concentrate_scale`]: concentrates `sigma2` out of the
///   likelihood.
///
/// The likelihood follows statsmodels' filter exactly, including its
/// steady-state shortcut for models without intercept terms (the covariance
/// recursion is frozen once it changes by less than `1e-19`). Estimation
/// maximizes the likelihood without that shortcut, so the objective stays
/// smooth. Not supported: time-varying regression, `simple_differencing`,
/// and lag lists with gaps.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{Sarimax, Trend};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: SARIMAX(y, order=(1, 0, 0), trend="c").fit(); res.get_forecast(4)
/// let y: Vec<f64> = (0..120)
///     .map(|t| (t as f64 * 0.5).sin() + 0.01 * (t * t % 7) as f64)
///     .collect();
/// let res = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::C)?.fit()?;
/// assert_eq!(res.param_names, ["intercept", "ar.L1", "sigma2"]);
///
/// let fc = res.get_forecast(4)?;
/// assert_eq!(fc.predicted_mean.len(), 4);
/// // Python: fc.conf_int(alpha=0.05)
/// let (lower, upper) = fc.conf_int(0.05)?;
/// assert!(lower[0] < fc.predicted_mean[0] && fc.predicted_mean[0] < upper[0]);
/// # Ok(())
/// # }
/// ```
///
/// A seasonal model uses the `(P, D, Q, s)` tuple; `(0, 0, 0, 0)` means no
/// seasonal part. Regression with SARIMA errors is shown at
/// [`Sarimax::with_exog`].
#[derive(Debug, Clone)]
pub struct Sarimax {
    endog: Vec<f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Trend,
    /// Trend entering as exogenous regressors (`mle_regression`), as
    /// `statsmodels.tsa.arima.model.ARIMA` does.
    reg_trend: Trend,
    /// User regressors, one row per observation.
    exog: Vec<Vec<f64>>,
    k_user_exog: usize,
    measurement_error: bool,
    concentrate_scale: bool,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
}

/// Fitted [`Sarimax`] (or [`Arima`](super::Arima)) model, mirroring
/// `SARIMAXResults`. Standard errors use statsmodels' default
/// `cov_type="opg"` (outer product of complex-step scores).
///
/// `llf`, the information criteria, `params`, `sigma2`, `scale`,
/// `fittedvalues` and `llf_obs` are finite. Where statsmodels returns an
/// infinite `llf` or criteria (finite terms whose sum overflows, or `-2 llf`
/// above `f64::MAX`), the constructors of this struct return an error
/// instead. Three kinds of `NaN` remain:
///
/// * `resid` at missing observations, as in statsmodels;
/// * `bse`, `zvalues` and `pvalues` of a parameter whose OPG covariance
///   diagonal is not positive (a flat or unidentified likelihood, e.g. a
///   redundant AR/MA pair), as in statsmodels;
/// * `cov_params`, `bse`, `zvalues` and `pvalues` at parameters where a lag
///   polynomial has a root on the unit circle (the cases measured are 1e-12
///   to 2e-7 from it), and the bounds of [`SarimaxResults::conf_int`].
///   Here ferrometrics gives `NaN` and statsmodels does not: the complex
///   step of the scores moves the roots past the circle, where the
///   stationary initialization is not defined. statsmodels returns finite
///   standard errors there with its direct Lyapunov solver, but they are
///   noise: at the end point of issue #45 they change by a factor of 100 or
///   more when the step of the scores is multiplied by 0.1 or 10 (the
///   fixture `tsa_diff_sarimax_unit_root` records it). Everything else,
///   including the log-likelihood, residuals and forecasts, is returned and
///   matches statsmodels. statsmodels itself sets `cov_params` to `NaN`
///   when its covariance raises `LinAlgError`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SarimaxResults {
    /// Estimated parameters (see [`Sarimax::param_names`] for the order).
    pub params: DVector<f64>,
    /// Parameter names as in statsmodels.
    pub param_names: Vec<String>,
    /// OPG covariance matrix of the parameters.
    pub cov_params: DMatrix<f64>,
    /// Standard errors.
    pub bse: DVector<f64>,
    /// `params / bse`.
    pub zvalues: DVector<f64>,
    /// Two-sided p-values from the normal distribution.
    pub pvalues: DVector<f64>,
    /// Log-likelihood (excluding the burned diffuse periods).
    pub llf: f64,
    /// Per-observation log-likelihood, zero for the burned periods
    /// (`model.loglikeobs`).
    pub llf_obs: Vec<f64>,
    /// `-2 llf + 2 k`.
    pub aic: f64,
    /// `-2 llf + k ln(nobs_effective)`.
    pub bic: f64,
    /// `-2 llf + 2 k ln(ln(nobs_effective))`.
    pub hqic: f64,
    /// Innovation variance: the last parameter, or the concentrated-out
    /// scale (`scale`) when `concentrate_scale` is on.
    pub sigma2: f64,
    /// Scale of the filter: one unless the scale is concentrated out.
    pub scale: f64,
    /// One-step-ahead forecast errors for every observation (`NaN` at
    /// missing observations).
    pub resid: Vec<f64>,
    /// One-step-ahead predictions (`endog - resid` at observed periods; the
    /// prediction itself at missing ones).
    pub fittedvalues: Vec<f64>,
    /// Number of observations, including missing ones.
    pub nobs: usize,
    /// `nobs` minus the burned diffuse periods (missing values are not
    /// subtracted, as in statsmodels).
    pub nobs_effective: usize,
    /// Number of estimated parameters (plus one for a concentrated scale).
    pub df_model: usize,
    /// Whether the optimizer converged (`mle_retvals["converged"]`); `true`
    /// for results evaluated at given parameters.
    pub converged: bool,
    /// Optimizer iterations (zero for results at given parameters).
    pub iterations: usize,
    model: Sarimax,
    final_state: Vec<f64>,
    final_cov: Vec<f64>,
}

/// Out-of-sample forecast with its uncertainty (`PredictionResults`).
///
/// Both vectors are finite and every variance is non-negative.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Forecast {
    /// Forecast means (`predicted_mean`).
    pub predicted_mean: Vec<f64>,
    /// Forecast error variances (`var_pred_mean`).
    pub var_pred_mean: Vec<f64>,
}

impl Forecast {
    /// Normal confidence intervals `mean +- z sqrt(var)`, as `conf_int(alpha)`.
    /// Returns `(lower, upper)`; `alpha` must lie strictly between 0 and 1.
    pub fn conf_int(&self, alpha: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        check_alpha(alpha)?;
        let z = Normal::new(0.0, 1.0)
            .expect("standard normal")
            .inverse_cdf(1.0 - alpha / 2.0);
        Ok(self
            .predicted_mean
            .iter()
            .zip(&self.var_pred_mean)
            .map(|(m, v)| (m - z * v.sqrt(), m + z * v.sqrt()))
            .unzip())
    }
}

impl Sarimax {
    /// `SARIMAX(endog, order=(p, d, q), seasonal_order=(P, D, Q, s), trend=trend)`.
    /// Use `(0, 0, 0, 0)` for no seasonal component.
    ///
    /// A lag that is in both the seasonal and the non-seasonal polynomial is
    /// an error, for AR and MA separately, as in statsmodels: for example
    /// `(4, 0, 0)` with `(1, 0, 0, 4)` has AR lag 4 twice, while `(3, 0, 0)`
    /// with `(1, 0, 0, 4)` is allowed.
    pub fn new(
        endog: &[f64],
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
        trend: Trend,
    ) -> Result<Self> {
        Self::build(endog, order, seasonal_order, trend, Trend::N)
    }

    pub(crate) fn build(
        endog: &[f64],
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
        trend: Trend,
        reg_trend: Trend,
    ) -> Result<Self> {
        // NaN marks a missing observation; infinities are rejected.
        if endog.iter().any(|v| v.is_infinite()) {
            return Err(Error::NonFinite);
        }
        if endog.iter().all(|v| v.is_nan()) {
            return Err(Error::InvalidInput("endog has no observed values".into()));
        }
        let (sp, sd, sq, s) = seasonal_order;
        if s == 1 || (s == 0 && (sp > 0 || sd > 0 || sq > 0)) {
            return Err(Error::InvalidInput(
                "seasonal periodicity must be greater than 1".into(),
            ));
        }
        Self::check_sizes(order, seasonal_order)?;
        Self::check_overlapping_lags(order, seasonal_order)?;
        let model = Self {
            endog: endog.to_vec(),
            order,
            seasonal_order,
            trend,
            reg_trend,
            exog: vec![Vec::new(); endog.len()],
            k_user_exog: 0,
            measurement_error: false,
            concentrate_scale: false,
            enforce_stationarity: true,
            enforce_invertibility: true,
        };
        if endog.len() <= model.k_states_diff() {
            return Err(Error::InsufficientObservations {
                nobs: endog.len(),
                rank: model.k_states_diff() + 1,
            });
        }
        Ok(model)
    }

    /// Reject a lag that is in both the seasonal and the non-seasonal polynomial, for AR and
    /// MA separately (`SARIMAXSpecification`: "Invalid model: autoregressive lag(s) ... are in
    /// both the seasonal and non-seasonal autoregressive components"). The non-seasonal lags
    /// are `1..=p` and the seasonal ones `s, 2s, ..., P s`.
    fn check_overlapping_lags(
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
    ) -> Result<()> {
        let (p, _, q) = order;
        let (sp, _, sq, s) = seasonal_order;
        if s < 2 {
            return Ok(());
        }
        let overlap = |name: &str, plain: usize, seasonal: usize| {
            // The seasonal lags k s up to the non-seasonal order, k = 1..=min(seasonal, plain / s).
            let k_max = seasonal.min(plain / s);
            if k_max == 0 {
                return Ok(());
            }
            let lags: Vec<String> = (1..=k_max).map(|k| (k * s).to_string()).collect();
            Err(Error::InvalidInput(format!(
                "invalid model: {name} lag(s) {} are in both the seasonal and non-seasonal \
                 {name} components",
                lags.join(", ")
            )))
        };
        overlap("autoregressive", p, sp)?;
        overlap("moving average", q, sq)
    }

    /// Reject orders whose state vector would overflow `usize` or exceed
    /// [`MAX_STATES`].
    fn check_sizes(
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
    ) -> Result<()> {
        let too_big = || {
            Error::InvalidInput(format!(
                "the model order is too large (the state vector would exceed {MAX_STATES})"
            ))
        };
        let (p, d, q) = order;
        let (sp, sd, sq, s) = seasonal_order;
        let seasonal = |k: usize| k.checked_mul(s).ok_or_else(too_big);
        let k_diff = d.checked_add(seasonal(sd)?).ok_or_else(too_big)?;
        let k_ar = p.checked_add(seasonal(sp)?).ok_or_else(too_big)?;
        let k_ma = q.checked_add(seasonal(sq)?).ok_or_else(too_big)?;
        let k_order = k_ar.max(k_ma.checked_add(1).ok_or_else(too_big)?);
        let states = k_diff.checked_add(k_order).ok_or_else(too_big)?;
        if states > MAX_STATES {
            return Err(too_big());
        }
        Ok(())
    }

    /// Add exogenous regressors (`exog`), one column per regressor and one
    /// row per observation: regression with SARIMA errors,
    /// `y_t = x_t b + u_t`. The coefficients are named `x1`, `x2`, ...
    /// (after the trend regressors of [`Arima`](super::Arima), which take
    /// the first names) and sit between the trend and the AR parameters.
    ///
    /// As in statsmodels, an `exog` column that is a nonzero constant is an
    /// error when the trend already has a constant term (`Trend::C` or
    /// `Trend::Ct`; for [`Arima`](super::Arima) that includes the default
    /// trend without integration), because the two are not identified.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::tsa::{Sarimax, Trend};
    /// use nalgebra::DMatrix;
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// # let mut state = 12345_u64;
    /// # let mut noise = move || {
    /// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    /// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    /// # };
    /// // Python:
    /// //   res = SARIMAX(y, exog=x[:n], order=(1, 0, 0)).fit()
    /// //   fc = res.get_forecast(5, exog=x[n:n + 5])
    /// let n = 100;
    /// // One regressor, observed for the n sample periods and the 5 future periods.
    /// let x = DMatrix::from_fn(n + 5, 1, |t, _| {
    ///     let t = t as f64;
    ///     (0.3 * t).sin() + 0.5 * (0.11 * t * t).cos()
    /// });
    /// // The response is 2 * x plus AR(1) errors with coefficient 0.6.
    /// let mut u = 0.0;
    /// let y: Vec<f64> = (0..n)
    ///     .map(|t| {
    ///         u = 0.6 * u + noise();
    ///         2.0 * x[(t, 0)] + u
    ///     })
    ///     .collect();
    ///
    /// let model = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::N)?
    ///     .with_exog(&x.rows(0, n).into_owned())?;
    /// let res = model.fit()?;
    /// assert_eq!(res.param_names, ["x1", "ar.L1", "sigma2"]);
    /// // Maximum likelihood is iterative, so compare with a looser tolerance.
    /// assert!((res.params[0] - 2.075_557_693).abs() < 1e-3);
    /// assert!((res.llf - -22.086_334_642).abs() < 1e-3);
    ///
    /// // Forecasts need the future regressors, one row per forecast period.
    /// let future = x.rows(n, 5).into_owned();
    /// let fc = res.get_forecast_exog(5, &future)?;
    /// assert!((fc.predicted_mean[0] - -0.843_612_976).abs() < 1e-3);
    /// let (lower, upper) = fc.conf_int(0.05)?;
    /// assert!(lower[0] < fc.predicted_mean[0] && fc.predicted_mean[0] < upper[0]);
    /// // `forecast_exog` returns only the means.
    /// assert_eq!(res.forecast_exog(5, &future)?.len(), 5);
    ///
    /// // `get_forecast` without regressors is an error for this model.
    /// assert!(res.get_forecast(5).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_exog(mut self, exog: &DMatrix<f64>) -> Result<Self> {
        if exog.nrows() != self.endog.len() {
            return Err(Error::DimensionMismatch {
                y: self.endog.len(),
                x: exog.nrows(),
            });
        }
        if exog.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        // `SARIMAXSpecification`: a trend with a constant term next to an `exog` column that
        // is a nonzero constant (`ptp == 0` exactly and a nonzero first row) is not
        // identified. `Sarimax` has this trend only when asked for one; `Arima` has it by
        // default.
        let has_constant_trend = matches!(self.trend, Trend::C | Trend::Ct)
            || matches!(self.reg_trend, Trend::C | Trend::Ct);
        if has_constant_trend
            && exog.nrows() > 0
            && (0..exog.ncols()).any(|j| {
                let col = exog.column(j);
                col[0] != 0.0 && col.iter().all(|&v| v == col[0])
            })
        {
            return Err(Error::InvalidInput(
                "a constant trend was included in the model specification, but the `exog` \
                 data already contains a column of constants"
                    .into(),
            ));
        }
        self.k_user_exog = exog.ncols();
        self.exog = (0..exog.nrows())
            .map(|i| exog.row(i).iter().copied().collect())
            .collect();
        Ok(self)
    }

    /// Add a measurement error variance (`measurement_error=True`), the
    /// parameter `var.measurement_error` (`snr.measurement_error` with
    /// concentrated scale).
    pub fn measurement_error(mut self, value: bool) -> Self {
        self.measurement_error = value;
        self
    }

    /// Concentrate the scale `sigma2` out of the likelihood
    /// (`concentrate_scale=True`): `sigma2` is no longer a parameter, it is
    /// estimated in closed form (`SarimaxResults::scale`).
    pub fn concentrate_scale(mut self, value: bool) -> Self {
        self.concentrate_scale = value;
        self
    }

    /// Set `enforce_stationarity` (default `true`). When `false`, every state
    /// gets the approximate diffuse prior and is burned from the likelihood.
    pub fn enforce_stationarity(mut self, value: bool) -> Self {
        self.enforce_stationarity = value;
        self
    }

    /// Set `enforce_invertibility` (default `true`).
    pub fn enforce_invertibility(mut self, value: bool) -> Self {
        self.enforce_invertibility = value;
        self
    }

    fn s(&self) -> usize {
        self.seasonal_order.3
    }
    fn k_trend(&self) -> usize {
        trend_count(self.trend)
    }
    /// Number of regression coefficients (regression trend and user exog).
    fn k_exog(&self) -> usize {
        trend_count(self.reg_trend) + self.k_user_exog
    }
    fn k_variance(&self) -> usize {
        usize::from(!self.concentrate_scale)
    }
    fn k_states_diff(&self) -> usize {
        self.order.1 + self.s() * self.seasonal_order.1
    }
    fn k_ar(&self) -> usize {
        self.order.0 + self.seasonal_order.0 * self.s()
    }
    fn k_ma(&self) -> usize {
        self.order.2 + self.seasonal_order.2 * self.s()
    }
    fn k_order(&self) -> usize {
        self.k_ar().max(self.k_ma() + 1)
    }
    fn k_states(&self) -> usize {
        self.k_states_diff() + self.k_order()
    }

    /// Periods excluded from the likelihood (`loglikelihood_burn`).
    pub fn loglikelihood_burn(&self) -> usize {
        if self.enforce_stationarity {
            self.k_states_diff()
        } else {
            self.k_states()
        }
    }

    /// Number of parameters, including `sigma2`.
    pub fn k_params(&self) -> usize {
        self.k_trend()
            + self.k_exog()
            + self.order.0
            + self.order.2
            + self.seasonal_order.0
            + self.seasonal_order.2
            + usize::from(self.measurement_error)
            + self.k_variance()
    }

    /// Number of observations.
    pub fn nobs(&self) -> usize {
        self.endog.len()
    }

    /// Parameter names in statsmodels' order and spelling.
    pub fn param_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        if matches!(self.trend, Trend::C | Trend::Ct) {
            names.push("intercept".to_string());
        }
        if matches!(self.trend, Trend::T | Trend::Ct) {
            names.push("drift".to_string());
        }
        if matches!(self.reg_trend, Trend::C | Trend::Ct) {
            names.push("const".to_string());
        }
        let k_reg = self.k_exog() - usize::from(matches!(self.reg_trend, Trend::C | Trend::Ct));
        names.extend((1..=k_reg).map(|i| format!("x{i}")));
        let s = self.s();
        names.extend((1..=self.order.0).map(|i| format!("ar.L{i}")));
        names.extend((1..=self.order.2).map(|i| format!("ma.L{i}")));
        names.extend((1..=self.seasonal_order.0).map(|i| format!("ar.S.L{}", i * s)));
        names.extend((1..=self.seasonal_order.2).map(|i| format!("ma.S.L{}", i * s)));
        if self.measurement_error {
            names.push(
                if self.concentrate_scale {
                    "snr.measurement_error"
                } else {
                    "var.measurement_error"
                }
                .to_string(),
            );
        }
        if !self.concentrate_scale {
            names.push("sigma2".to_string());
        }
        names
    }

    /// Regressors at zero-based time `t`: the regression trend, then the
    /// user exog.
    fn reg_row(&self, t: usize) -> Vec<f64> {
        let mut row = trend_row(self.reg_trend, t);
        row.extend_from_slice(&self.exog[t]);
        row
    }

    /// Split a parameter vector into its blocks.
    fn split<'a, T>(&self, p: &'a [T]) -> Blocks<'a, T> {
        let (trend, rest) = p.split_at(self.k_trend());
        let (exog, rest) = rest.split_at(self.k_exog());
        let (ar, rest) = rest.split_at(self.order.0);
        let (ma, rest) = rest.split_at(self.order.2);
        let (sar, rest) = rest.split_at(self.seasonal_order.0);
        let (sma, rest) = rest.split_at(self.seasonal_order.2);
        let (measurement, rest) = if self.measurement_error {
            (Some(&rest[0]), &rest[1..])
        } else {
            (None, rest)
        };
        Blocks {
            trend,
            exog,
            ar,
            ma,
            sar,
            sma,
            measurement,
            variance: rest.first(),
        }
    }

    fn check_len(&self, len: usize) -> Result<()> {
        if len != self.k_params() {
            return Err(Error::InvalidInput(format!(
                "expected {} parameters, got {len}",
                self.k_params()
            )));
        }
        Ok(())
    }

    /// Validate a vector of constrained (model) parameters: right length,
    /// all finite, `sigma2 > 0`, a measurement error variance (or
    /// signal-to-noise ratio) `>= 0`, and, when `enforce_stationarity` /
    /// `enforce_invertibility` are on, stationary AR and invertible MA
    /// polynomials (strictly inside the unit circle). With a concentrated
    /// scale there is no `sigma2` parameter.
    fn check_params(&self, params: &[f64]) -> Result<()> {
        self.check_len(params.len())?;
        check_finite("params", params)?;
        let b = self.split(params);
        if let Some(&v) = b.measurement
            && v < 0.0
        {
            return Err(Error::InvalidInput(format!(
                "the measurement error parameter must be non-negative, got {v}"
            )));
        }
        if let Some(&v) = b.variance {
            check_positive("sigma2", v)?;
        }
        let poly = |coefs: &[f64], sign: f64| -> Vec<f64> {
            std::iter::once(1.0)
                .chain(coefs.iter().map(|c| sign * c))
                .collect()
        };
        if self.enforce_stationarity {
            if !is_invertible_tol(&poly(b.ar, -1.0), 0.0) {
                return Err(Error::InvalidInput(
                    "the AR parameters are not stationary (enforce_stationarity is on)".into(),
                ));
            }
            if !is_invertible_tol(&poly(b.sar, -1.0), 0.0) {
                return Err(Error::InvalidInput(
                    "the seasonal AR parameters are not stationary \
                     (enforce_stationarity is on)"
                        .into(),
                ));
            }
        }
        if self.enforce_invertibility {
            if !is_invertible_tol(&poly(b.ma, 1.0), 0.0) {
                return Err(Error::InvalidInput(
                    "the MA parameters are not invertible (enforce_invertibility is on)".into(),
                ));
            }
            if !is_invertible_tol(&poly(b.sma, 1.0), 0.0) {
                return Err(Error::InvalidInput(
                    "the seasonal MA parameters are not invertible \
                     (enforce_invertibility is on)"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// The sample must have observed periods after the burn-in:
    /// `loglikelihood_burn() + min_effective <= nobs` and at least one of
    /// the periods after the burn is not missing.
    fn check_estimable(&self, min_effective: usize) -> Result<()> {
        let burn = self.loglikelihood_burn();
        let n = self.nobs();
        if n < burn + min_effective {
            return Err(Error::InsufficientObservations {
                nobs: n,
                rank: burn + min_effective,
            });
        }
        if self.endog[burn..].iter().all(|v| v.is_nan()) {
            return Err(Error::InvalidInput(format!(
                "every observation after the first {burn} (burned) periods is missing"
            )));
        }
        Ok(())
    }

    /// Map unconstrained optimizer parameters to model parameters
    /// (`transform_params`): stationary AR, invertible MA, positive variance.
    pub fn transform_params(&self, unconstrained: &[f64]) -> Result<Vec<f64>> {
        self.check_len(unconstrained.len())?;
        check_finite("unconstrained", unconstrained)?;
        let out = self.transform_generic(unconstrained);
        check_finite("transformed parameters", &out)?;
        Ok(out)
    }

    fn transform_generic<T: Scalar>(&self, u: &[T]) -> Vec<T> {
        let b = self.split(u);
        let neg = |v: Vec<T>| v.into_iter().map(|x| -x).collect::<Vec<T>>();
        let stat = |v: &[T]| {
            if self.enforce_stationarity {
                constrain_stationary(v)
            } else {
                v.to_vec()
            }
        };
        let inv = |v: &[T]| {
            if self.enforce_invertibility {
                neg(constrain_stationary(v))
            } else {
                v.to_vec()
            }
        };
        let mut out = Vec::with_capacity(u.len());
        out.extend_from_slice(b.trend);
        out.extend_from_slice(b.exog);
        out.extend(stat(b.ar));
        out.extend(inv(b.ma));
        out.extend(stat(b.sar));
        out.extend(inv(b.sma));
        out.extend(b.measurement.map(|&v| v * v));
        out.extend(b.variance.map(|&v| v * v));
        out
    }

    /// Inverse of [`Sarimax::transform_params`] (`untransform_params`).
    ///
    /// The input must be valid constrained parameters (see
    /// [`Sarimax::loglike`]): where statsmodels would return `NaN` for a
    /// non-stationary or non-invertible input or a non-positive variance,
    /// this returns an error.
    pub fn untransform_params(&self, constrained: &[f64]) -> Result<Vec<f64>> {
        self.check_params(constrained)?;
        let b = self.split(constrained);
        let neg = |v: &[f64]| v.iter().map(|x| -x).collect::<Vec<f64>>();
        let stat = |v: &[f64]| {
            if self.enforce_stationarity {
                unconstrain_stationary(v)
            } else {
                v.to_vec()
            }
        };
        let inv = |v: &[f64]| {
            if self.enforce_invertibility {
                unconstrain_stationary(&neg(v))
            } else {
                v.to_vec()
            }
        };
        let mut out = Vec::with_capacity(constrained.len());
        out.extend_from_slice(b.trend);
        out.extend_from_slice(b.exog);
        out.extend(stat(b.ar));
        out.extend(inv(b.ma));
        out.extend(stat(b.sar));
        out.extend(inv(b.sma));
        out.extend(b.measurement.map(|v| v.sqrt()));
        out.extend(b.variance.map(|v| v.sqrt()));
        check_finite("untransformed parameters", &out)?;
        Ok(out)
    }

    /// Starting parameters (`start_params`): OLS for the regression trend,
    /// then conditional sum of squares on the differenced series for the
    /// trend and ARMA terms, and separately for the seasonal ARMA terms.
    /// Non-stationary / non-invertible estimates are replaced by zeros.
    pub fn start_params(&self) -> Result<Vec<f64>> {
        let d = self.order.1;
        let (_, sd, _, s) = self.seasonal_order;
        let n = self.nobs();
        let mut y = difference(&self.endog, d, sd, s);
        let ny = y.len();

        // Regressors (regression trend and user exog) and the state trend,
        // differenced / trimmed to the length of `y`.
        let reg_cols: Vec<Vec<f64>> = (0..self.k_exog())
            .map(|j| {
                let col: Vec<f64> = (0..n).map(|t| self.reg_row(t)[j]).collect();
                difference(&col, d, sd, s)
            })
            .collect();
        let mut trend_rows: Vec<Vec<f64>> = (0..ny).map(|t| trend_row(self.trend, t)).collect();

        // Conditional sum of squares cannot handle missing values: drop them.
        if y.iter().any(|v| v.is_nan()) {
            let keep: Vec<usize> = (0..ny).filter(|&i| !y[i].is_nan()).collect();
            y = keep.iter().map(|&i| y[i]).collect();
            trend_rows = keep.iter().map(|&i| trend_rows[i].clone()).collect();
            let reg_cols_kept: Vec<Vec<f64>> = reg_cols
                .iter()
                .map(|c| keep.iter().map(|&i| c[i]).collect())
                .collect();
            return self.start_params_from(y, trend_rows, reg_cols_kept);
        }
        self.start_params_from(y, trend_rows, reg_cols)
    }

    fn start_params_from(
        &self,
        mut y: Vec<f64>,
        trend_rows: Vec<Vec<f64>>,
        reg_cols: Vec<Vec<f64>>,
    ) -> Result<Vec<f64>> {
        let (p, _, q) = self.order;
        let (sp, _, sq, s) = self.seasonal_order;
        let ny = y.len();
        if ny == 0 {
            return Err(Error::InsufficientObservations {
                nobs: 0,
                rank: self.k_params().max(1),
            });
        }

        // Regression effects via OLS.
        let mut params_exog = Vec::new();
        if self.k_exog() > 0 {
            let x = DMatrix::from_fn(ny, self.k_exog(), |i, j| reg_cols[j][i]);
            let b = lstsq(&x, &DVector::from_column_slice(&y))?;
            let fitted = &x * &b;
            for (v, f) in y.iter_mut().zip(fitted.iter()) {
                *v -= f;
            }
            params_exog = b.iter().copied().collect();
        }

        let ar_lags: Vec<usize> = (1..=p).collect();
        let ma_lags: Vec<usize> = (1..=q).collect();
        let (params_trend, mut params_ar, mut params_ma, var) =
            conditional_sum_squares(&y, &ar_lags, &ma_lags, &trend_rows, self.k_trend())?;
        let ar_poly: Vec<f64> = std::iter::once(1.0)
            .chain(params_ar.iter().map(|v| -v))
            .collect();
        if p > 0 && self.enforce_stationarity && !is_invertible(&ar_poly) {
            params_ar.iter_mut().for_each(|v| *v = 0.0);
        }
        let ma_poly: Vec<f64> = std::iter::once(1.0)
            .chain(params_ma.iter().copied())
            .collect();
        if q > 0 && self.enforce_invertibility && !is_invertible(&ma_poly) {
            params_ma.iter_mut().for_each(|v| *v = 0.0);
        }

        let sar_lags: Vec<usize> = (1..=sp).map(|i| i * s).collect();
        let sma_lags: Vec<usize> = (1..=sq).map(|i| i * s).collect();
        let (_, mut params_sar, mut params_sma, svar) =
            conditional_sum_squares(&y, &sar_lags, &sma_lags, &[], 0)?;
        let seasonal_poly = |lags: &[usize], v: &[f64], sign: f64| {
            let mut poly = vec![0.0; lags.last().copied().unwrap_or(0) + 1];
            poly[0] = 1.0;
            for (l, c) in lags.iter().zip(v) {
                poly[*l] = sign * c;
            }
            poly
        };
        if sp > 0
            && self.enforce_stationarity
            && !is_invertible(&seasonal_poly(&sar_lags, &params_sar, -1.0))
        {
            params_sar.iter_mut().for_each(|v| *v = 0.0);
        }
        if sq > 0
            && self.enforce_invertibility
            && !is_invertible(&seasonal_poly(&sma_lags, &params_sma, 1.0))
        {
            params_sma.iter_mut().for_each(|v| *v = 0.0);
        }

        let inner: f64 = y.iter().map(|v| v * v).sum();
        let variance = var.or(svar).unwrap_or(if self.k_exog() > 0 {
            inner
        } else {
            inner / self.nobs() as f64
        });

        let mut out = params_trend;
        out.extend(params_exog);
        out.extend(params_ar);
        out.extend(params_ma);
        out.extend(params_sar);
        out.extend(params_sma);
        if self.measurement_error {
            out.push(1.0);
        }
        if !self.concentrate_scale {
            out.push(variance.max(1e-10));
        }
        Ok(out)
    }

    /// State-space matrices at the (constrained) parameters. The intercept
    /// vectors cover the sample and `future_exog.len()` further periods
    /// (rows of future user regressors).
    pub(crate) fn ssm<T: Scalar>(&self, params: &[T], future_exog: &[Vec<f64>]) -> Result<Ssm<T>> {
        self.ssm_init(params, future_exog, false)
    }

    /// [`Sarimax::ssm`]; with `force_wide` the stationary initialization is carried in
    /// double-double arithmetic whatever its size (see [`Sarimax::filter_with_fallback`]).
    fn ssm_init<T: Scalar>(
        &self,
        params: &[T],
        future_exog: &[Vec<f64>],
        force_wide: bool,
    ) -> Result<Ssm<T>> {
        let len = self.nobs() + future_exog.len();
        let zero = T::from_f64(0.0);
        let one = T::from_f64(1.0);
        let blocks = self.split(params);
        let (trend, exog, ar, ma, sar, sma) = (
            blocks.trend,
            blocks.exog,
            blocks.ar,
            blocks.ma,
            blocks.sar,
            blocks.sma,
        );
        // With a concentrated scale the filter runs with unit variance.
        let sigma2 = blocks.variance.copied().unwrap_or(one);
        let obs_cov = blocks.measurement.copied().unwrap_or(zero);
        let (_, d, _) = self.order;
        let (_, sd, _, s) = self.seasonal_order;
        let kd = self.k_states_diff();
        let ko = self.k_order();
        let m = kd + ko;

        let mut ar_poly = vec![one];
        ar_poly.extend(ar.iter().map(|&v| -v));
        let mut ma_poly = vec![one];
        ma_poly.extend_from_slice(ma);
        let mut sar_poly = vec![zero; self.seasonal_order.0 * s + 1];
        sar_poly[0] = one;
        for (i, &v) in sar.iter().enumerate() {
            sar_poly[(i + 1) * s] = -v;
        }
        let mut sma_poly = vec![zero; self.seasonal_order.2 * s + 1];
        sma_poly[0] = one;
        for (i, &v) in sma.iter().enumerate() {
            sma_poly[(i + 1) * s] = v;
        }
        let red_ar: Vec<T> = polymul(&ar_poly, &sar_poly)
            .into_iter()
            .map(|v| -v)
            .collect();
        let red_ma = polymul(&ma_poly, &sma_poly);

        let mut tm = vec![zero; m * m];
        // Stationary ARMA block (companion form).
        for i in 0..self.k_ar() {
            tm[(kd + i) * m + kd] = red_ar[i + 1];
        }
        for i in 0..ko - 1 {
            tm[(kd + i) * m + kd + i + 1] = one;
        }
        // Seasonal differencing blocks.
        for blk in 0..sd {
            let start = d + blk * s;
            let end = start + s;
            for i in 0..s - 1 {
                tm[(start + i + 1) * m + start + i] = one;
            }
            tm[start * m + start + s - 1] = one;
            if blk + 1 < sd {
                tm[start * m + end + s - 1] = one;
            }
            tm[start * m + kd] = one;
        }
        // Simple differencing.
        for i in 0..d {
            for j in i..d {
                tm[i * m + j] = one;
            }
            for blk in 0..sd {
                tm[i * m + d + blk * s + s - 1] = one;
            }
            tm[i * m + kd] = one;
        }
        let transition: Vec<(usize, usize, T)> = (0..m * m)
            .filter(|&k| !tm[k].is_zero())
            .map(|k| (k / m, k % m, tm[k]))
            .collect();

        let mut selection = vec![zero; m];
        selection[kd] = one;
        for i in 0..self.k_ma() {
            selection[kd + 1 + i] = red_ma[i + 1];
        }

        let mut design: Vec<usize> = (0..d).collect();
        design.extend((0..sd).map(|blk| d + blk * s + s - 1));
        design.push(kd);

        let obs_intercept: Vec<T> = if self.k_exog() > 0 {
            (0..len)
                .map(|t| {
                    let row = if t < self.nobs() {
                        self.reg_row(t)
                    } else {
                        let mut r = trend_row(self.reg_trend, t);
                        r.extend_from_slice(&future_exog[t - self.nobs()]);
                        r
                    };
                    row.iter()
                        .zip(exog)
                        .fold(zero, |acc, (&x, &b)| acc + T::from_f64(x) * b)
                })
                .collect()
        } else {
            Vec::new()
        };
        let state_intercept: Vec<T> = if self.k_trend() > 0 {
            (0..len)
                .map(|t| {
                    trend_row(self.trend, t)
                        .iter()
                        .zip(trend)
                        .fold(zero, |acc, (&x, &b)| acc + T::from_f64(x) * b)
                })
                .collect()
        } else {
            Vec::new()
        };

        // Initialization.
        let mut a0 = vec![zero; m];
        let mut p0 = vec![zero; m * m];
        let mut p0_wide = None;
        let diffuse_end = if self.enforce_stationarity { kd } else { m };
        for i in 0..diffuse_end {
            p0[i * m + i] = T::from_f64(DIFFUSE_VARIANCE);
        }
        if self.enforce_stationarity {
            let tb: Vec<T> = (0..ko * ko)
                .map(|k| tm[(kd + k / ko) * m + kd + k % ko])
                .collect();
            let rb = &selection[kd..];
            let qb: Vec<T> = (0..ko * ko)
                .map(|k| rb[k / ko] * rb[k % ko] * sigma2)
                .collect();
            let pb = solve_discrete_lyapunov(&tb, &qb, ko).ok_or_else(|| {
                Error::InvalidInput("non-stationary parameters: cannot initialize".into())
            })?;
            for i in 0..ko {
                for j in 0..ko {
                    p0[(kd + i) * m + kd + j] = pb[i * ko + j];
                }
            }
            p0_wide = huge_init_wide(&tb, &qb, &pb, sigma2, ko, force_wide).map(|pbw| {
                let mut w: Vec<T::Wide> = p0.iter().map(|v| v.widen()).collect();
                for i in 0..ko {
                    for j in 0..ko {
                        w[(kd + i) * m + kd + j] = pbw[i * ko + j];
                    }
                }
                w
            });
            if let Some(&c0) = state_intercept.first() {
                let ia: Vec<T> = (0..ko * ko)
                    .map(|k| {
                        let eye = if k / ko == k % ko { one } else { zero };
                        eye - tb[k]
                    })
                    .collect();
                let mut cb = vec![zero; ko];
                cb[0] = c0;
                let mean = solve(ia, cb).ok_or_else(|| {
                    Error::LinAlg("singular I - T in stationary initialization".into())
                })?;
                a0[kd..].copy_from_slice(&mean);
            }
        }

        Ok(Ssm {
            m,
            design,
            obs_intercept,
            intercept_state: kd,
            state_intercept,
            transition,
            selection,
            sigma2,
            obs_cov,
            a0,
            p0,
            p0_wide,
        })
    }

    fn filter_generic<T: Scalar>(&self, params: &[T]) -> Result<FilterOutput<T>> {
        self.filter_with_fallback(params, true)
    }

    /// The Kalman filter at `params`. The conventional `f64` filter runs unless the
    /// stationary initial covariance is huge ([`HUGE_INIT_RATIO`]); when it breaks down (a
    /// log-likelihood term after the burn-in or a prediction that is not finite, which
    /// `loglikeobs` and `results_at` report as an error), the filter runs again in
    /// double-double arithmetic from a double-double stationary initialization. This
    /// changes only results that were an error before.
    /// This catches a doubling solution of the Lyapunov equation that is far too small at a
    /// nearly defective transition matrix (a double root 3e-11 inside the unit circle: the
    /// doubling algorithm gave a largest variance of 4.5e8, below the threshold, where the
    /// exact one is 4.7e11; findings (o)).
    fn filter_with_fallback<T: Scalar>(
        &self,
        params: &[T],
        steady_state: bool,
    ) -> Result<FilterOutput<T>> {
        let ssm = self.ssm(params, &[])?;
        let out = kalman_filter(&ssm, &self.endog, steady_state);
        if !self.filter_broken(&out) || ssm.p0_wide.is_some() {
            return Ok(out);
        }
        let wide = self.ssm_init(params, &[], true)?;
        Ok(if wide.p0_wide.is_some() {
            kalman_filter(&wide, &self.endog, steady_state)
        } else {
            out
        })
    }

    /// Whether the filter broke down: a log-likelihood term after the burn-in or a
    /// prediction is not finite, or a forecast error variance of an observed period after
    /// the burn-in is not positive.
    ///
    /// The last test is what catches a breakdown of the complex-step objective of the fit:
    /// in real arithmetic a negative variance makes its log-likelihood term `NaN`, but the
    /// complex logarithm of a negative number is finite (`ln|F| + i pi`), so the term is a
    /// finite, meaningless number, and a large one when `v^2 / F` is negative. Issue #104
    /// (seed 20261225, arima index 213): at a trial point of the line search 2e-11 from a
    /// double AR unit root, the doubling solution of the initialization was 1e4 times too
    /// small, the real filter broke down (and fell back to double-double arithmetic: llf
    /// -103146.46, as a 100-digit filter gives), but the complex one returned llf +1195043,
    /// and the fit moved there.
    fn filter_broken<T: Scalar>(&self, out: &FilterOutput<T>) -> bool {
        let finite = |v: &T| v.re().is_finite() && v.im().is_finite();
        let burn = self.loglikelihood_burn().min(out.forecast_error_cov.len());
        let negative_variance = (burn..out.forecast_error_cov.len()).any(|t| {
            let f = out.forecast_error_cov[t].re();
            !out.forecast_error[t].re().is_nan() && (f.is_nan() || f <= 0.0)
        });
        negative_variance
            || !self.finish_llf(out).0.iter().all(finite)
            || !out.forecast.iter().all(finite)
    }

    /// Per-observation log-likelihood and the scale, from filter output with
    /// unit scale. Without concentration this is the filter's own
    /// `llf_obs` and a scale of one. With concentration the scale is
    /// `sum(v_t^2 / F_t) / nobs_observed` over the periods after the burn,
    /// and `llf_obs` is rebuilt as statsmodels'
    /// `-0.5 (log 2 pi + log F_t + log scale + v_t^2 / (F_t scale))`.
    /// Burned periods are set to zero.
    fn finish_llf<T: Scalar>(&self, out: &FilterOutput<T>) -> (Vec<T>, T) {
        let zero = T::from_f64(0.0);
        let mut llf = out.llf_obs.clone();
        let burn = self.loglikelihood_burn().min(llf.len());
        let mut scale = T::from_f64(1.0);
        if self.concentrate_scale {
            let n = llf.len();
            let obs: Vec<bool> = out
                .forecast_error
                .iter()
                .map(|v| !v.re().is_nan())
                .collect();
            let scale_obs: Vec<T> = (0..n)
                .map(|t| {
                    if obs[t] {
                        out.forecast_error[t] * out.forecast_error[t] / out.forecast_error_cov[t]
                    } else {
                        zero
                    }
                })
                .collect();
            let count = (burn..n).filter(|&t| obs[t]).count() as f64;
            let total = scale_obs[burn..].iter().fold(zero, |a, &b| a + b);
            scale = total / T::from_f64(count);
            let half = T::from_f64(0.5);
            let ln2pi = T::from_f64((2.0 * std::f64::consts::PI).ln());
            for t in 0..n {
                llf[t] = if obs[t] {
                    -half
                        * (ln2pi
                            + out.forecast_error_cov[t].ln()
                            + scale.ln()
                            + scale_obs[t] / scale)
                } else {
                    zero
                };
            }
        }
        llf[..burn].fill(zero);
        (llf, scale)
    }

    /// Per-observation log-likelihood at the given parameters, zero for the
    /// burned periods and for missing observations (`model.loglikeobs(params)`).
    ///
    /// Errors, where statsmodels would return `NaN`: a wrong number of
    /// parameters, non-finite parameters, `sigma2 <= 0`, a negative
    /// measurement error variance, parameters outside the stationary /
    /// invertible region while `enforce_stationarity` / `enforce_invertibility`
    /// is on, a sample with no observed period after the burn-in
    /// ([`Sarimax::loglikelihood_burn`]), or a likelihood that is not finite
    /// at the parameters (for example a concentrated scale of zero).
    pub fn loglikeobs(&self, params: &[f64]) -> Result<Vec<f64>> {
        self.check_params(params)?;
        self.check_estimable(1)?;
        let llf = self.finish_llf(&self.filter_generic(params)?).0;
        if llf.iter().any(|v| !v.is_finite()) {
            return Err(non_finite_llf());
        }
        Ok(llf)
    }

    /// Log-likelihood at the given (constrained) parameters (`model.loglike(params)`).
    /// Errors as [`Sarimax::loglikeobs`], and also when the terms are finite
    /// but their sum overflows (statsmodels returns `-inf` there; this crate
    /// returns an error, so an `Ok` value is always finite).
    pub fn loglike(&self, params: &[f64]) -> Result<f64> {
        let llf: f64 = self.loglikeobs(params)?.iter().sum();
        if !llf.is_finite() {
            return Err(non_finite_llf());
        }
        Ok(llf)
    }

    /// Log-likelihood without the steady-state shortcut, used as the
    /// optimization objective (smooth in the parameters).
    ///
    /// Errors where the filter broke down ([`Sarimax::filter_broken`]) and the
    /// double-double fallback could not run, as [`Sarimax::loglike`] does at a real point.
    fn loglike_complex(&self, params: &[Complex64]) -> Result<Complex64> {
        let out = self.filter_with_fallback(params, false)?;
        if self.filter_broken(&out) {
            return Err(non_finite_llf());
        }
        Ok(self
            .finish_llf(&out)
            .0
            .iter()
            .fold(Complex64::new(0.0, 0.0), |a, &b| a + b))
    }

    /// Fit by maximum likelihood from [`Sarimax::start_params`], maximizing
    /// over unconstrained parameters with L-BFGS (statsmodels' default
    /// `method="lbfgs"`, scipy's L-BFGS-B without bounds, including its line
    /// search, with two differences: a trial step where the likelihood is
    /// not finite is halved, and when a line search ends on a rounding
    /// warning at a worse point the current point is kept, where scipy moves
    /// to the worse point before it stops).
    /// The objective is `-llf / nobs` with complex-step gradients
    /// (statsmodels' default uses forward differences with step 1e-5) and
    /// tighter stopping rules than statsmodels' `maxiter=50`, `factr=1e7`,
    /// `pgtol=1e-5`.
    ///
    /// Errors when the sample is too short for the burn-in
    /// ([`Sarimax::loglikelihood_burn`], which is the whole state vector
    /// when `enforce_stationarity` is off) or when the likelihood, or an
    /// information criterion derived from it, is not finite at the optimum.
    /// A trial point of the search where the likelihood overflows is not an
    /// error: the line search steps back from it. An optimum with a root on
    /// the unit circle is returned, with `NaN` standard errors (see
    /// [`SarimaxResults`]).
    pub fn fit(&self) -> Result<SarimaxResults> {
        self.check_estimable(2)?;
        self.fit_from(&self.start_params()?)
    }

    /// Fit by maximum likelihood starting from the given (constrained) parameters.
    ///
    /// `start_params` must be valid constrained parameters, see
    /// [`Sarimax::untransform_params`].
    pub fn fit_from(&self, start_params: &[f64]) -> Result<SarimaxResults> {
        self.check_estimable(2)?;
        let x0 = self.untransform_params(start_params)?;
        let nobs = self.nobs() as f64;
        const H: f64 = 1e-20;
        let fg = |x: &[f64]| -> (f64, Vec<f64>) {
            let mut grad = Vec::with_capacity(x.len());
            let mut f = f64::NAN;
            for i in 0..x.len() {
                let xc: Vec<Complex64> = x
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| Complex64::new(v, if i == j { H } else { 0.0 }))
                    .collect();
                match self.loglike_complex(&self.transform_generic(&xc)) {
                    Ok(l) => {
                        f = -l.re / nobs;
                        grad.push(-l.im / H / nobs);
                    }
                    Err(_) => return (f64::INFINITY, vec![0.0; x.len()]),
                }
            }
            (f, grad)
        };
        let res = lbfgs(fg, &x0, 500, 1e-9, 1e-15);
        let params = self.transform_generic(&res.x);
        let mut out = self.results_at_unchecked(&params)?;
        out.converged = res.converged;
        out.iterations = res.iterations;
        Ok(out)
    }

    /// Complex-step derivatives of [`Sarimax::loglikeobs`] with respect to the
    /// (constrained) parameters, one row per observation (zero rows for the
    /// burned periods), like `model.score_obs(params)`.
    ///
    /// Errors as [`Sarimax::loglikeobs`].
    pub fn score_obs(&self, params: &[f64]) -> Result<DMatrix<f64>> {
        self.check_params(params)?;
        self.check_estimable(1)?;
        self.score_obs_unchecked(params)
    }

    fn score_obs_unchecked(&self, params: &[f64]) -> Result<DMatrix<f64>> {
        let burn = self.loglikelihood_burn();
        let n = self.nobs();
        let k = params.len();
        let mut scores = DMatrix::<f64>::zeros(n, k);
        for i in 0..k {
            // Step as in statsmodels' score_obs: sqrt(eps) * max(|x|, 0.1).
            let h = f64::EPSILON.sqrt() * params[i].abs().max(0.1);
            let pc: Vec<Complex64> = params
                .iter()
                .enumerate()
                .map(|(j, &v)| Complex64::new(v, if i == j { h } else { 0.0 }))
                .collect();
            let obs = self.finish_llf(&self.filter_generic(&pc)?).0;
            for t in burn..n {
                scores[(t, i)] = obs[t].im / h;
            }
        }
        if scores.iter().any(|v| !v.is_finite()) {
            return Err(non_finite_llf());
        }
        Ok(scores)
    }

    /// Results evaluated at the given (constrained) parameters without
    /// estimation, like `model.smooth(params)` / `model.filter(params)`
    /// (OPG covariance included).
    ///
    /// Errors as [`Sarimax::loglikeobs`], and additionally when fewer than
    /// two periods remain after the burn-in (`nobs_effective < 2`, where
    /// `hqic` would be `-inf`), and when the total log-likelihood or one of
    /// `aic`, `bic` and `hqic` is not finite although every term of
    /// `llf_obs` is (the sum, or `-2 llf + ...`, overflows; statsmodels
    /// returns the infinity there). It does not fail where only the OPG
    /// covariance cannot be computed (a root of a lag polynomial on the unit
    /// circle): the covariance, `bse`, `zvalues` and `pvalues` are `NaN`
    /// there, see [`SarimaxResults`].
    pub fn results_at(&self, params: &[f64]) -> Result<SarimaxResults> {
        self.check_params(params)?;
        self.check_estimable(2)?;
        self.results_at_unchecked(params)
    }

    /// OPG covariance matrix, standard errors, z-values and p-values at
    /// `params`. Where the complex-step scores cannot be computed or are not
    /// finite, all four are `NaN`, as statsmodels' `MLEResults` sets
    /// `cov_params` to `NaN` when the covariance raises `LinAlgError`.
    ///
    /// This happens at a point with a lag polynomial root on the unit
    /// circle: the complex step moves the roots past it, and the stationary
    /// initialization (an analytic function of the parameters with a
    /// singularity there) is not defined on the step. statsmodels, whose
    /// Lyapunov solver is a direct one, returns finite numbers there, but
    /// they are noise: they move by orders of magnitude when the step is
    /// scaled by 0.1 or 10, and so do central differences of the real-arithmetic
    /// likelihood.
    fn opg_inference(
        &self,
        params: &[f64],
    ) -> (DMatrix<f64>, DVector<f64>, DVector<f64>, DVector<f64>) {
        let k = params.len();
        let nan_all = || {
            (
                DMatrix::from_element(k, k, f64::NAN),
                DVector::from_element(k, f64::NAN),
                DVector::from_element(k, f64::NAN),
                DVector::from_element(k, f64::NAN),
            )
        };
        // A model without parameters (concentrated scale, no ARMA terms)
        // has an empty covariance matrix.
        let cov_params = if k == 0 {
            DMatrix::zeros(0, 0)
        } else {
            let Ok(scores) = self.score_obs_unchecked(params) else {
                return nan_all();
            };
            let info = scores.transpose() * &scores;
            if info.iter().any(|v| !v.is_finite()) {
                return nan_all();
            }
            let Ok(svd) = crate::linalg::svd(&info) else {
                return nan_all();
            };
            let tol = 1e-15 * svd.singular_values.max();
            match svd.pseudo_inverse(tol) {
                Ok(c) if c.iter().all(|v| v.is_finite()) => c,
                _ => return nan_all(),
            }
        };
        let bse = cov_params.diagonal().map(f64::sqrt);
        let pvec = DVector::from_column_slice(params);
        let zvalues = pvec.component_div(&bse);
        let norm = Normal::new(0.0, 1.0).expect("standard normal");
        let pvalues = zvalues.map(|z| 2.0 * norm.cdf(-z.abs()));
        (cov_params, bse, zvalues, pvalues)
    }

    /// [`Sarimax::results_at`] without parameter validation: the optimizer's
    /// own result may sit numerically on the boundary of the stationary region.
    fn results_at_unchecked(&self, params: &[f64]) -> Result<SarimaxResults> {
        let out = self.filter_generic(params)?;
        let burn = self.loglikelihood_burn();
        let n = self.nobs();
        let k = params.len();
        let (llf_obs, scale) = self.finish_llf(&out);
        let llf: f64 = llf_obs.iter().sum();
        // The sum of finite terms can still overflow, and so can `-2 llf` below.
        if !llf.is_finite()
            || llf_obs.iter().any(|v| !v.is_finite())
            || out.forecast.iter().any(|v| !v.is_finite())
        {
            return Err(non_finite_llf());
        }

        let (cov_params, bse, zvalues, pvalues) = self.opg_inference(params);
        let pvec = DVector::from_column_slice(params);

        let nobs_effective = n - burn;
        let ne = nobs_effective as f64;
        // A concentrated scale counts as one more parameter (`df_model`).
        let df_model = k + usize::from(self.concentrate_scale);
        let kf = df_model as f64;
        let resid: Vec<f64> = out.forecast_error.clone();
        let fittedvalues = out.forecast.clone();
        // The filter ran with unit scale; covariances scale linearly.
        let final_cov: Vec<f64> = out.p.iter().map(|v| v * scale).collect();
        let aic = -2.0 * llf + 2.0 * kf;
        let bic = -2.0 * llf + kf * ne.ln();
        let hqic = -2.0 * llf + 2.0 * kf * ne.ln().ln();
        if !(aic.is_finite() && bic.is_finite() && hqic.is_finite()) {
            return Err(non_finite_llf());
        }
        Ok(SarimaxResults {
            params: pvec,
            param_names: self.param_names(),
            cov_params,
            bse,
            zvalues,
            pvalues,
            llf,
            llf_obs,
            aic,
            bic,
            hqic,
            sigma2: if self.concentrate_scale {
                scale
            } else {
                params[k - 1]
            },
            scale,
            resid,
            fittedvalues,
            nobs: n,
            nobs_effective,
            df_model,
            converged: true,
            iterations: 0,
            model: self.clone(),
            final_state: out.a,
            final_cov,
        })
    }
}

/// Forecast horizon: at least one step, at most [`MAX_FORECAST_STEPS`].
fn check_steps(steps: usize) -> Result<()> {
    if steps == 0 || steps > MAX_FORECAST_STEPS {
        return Err(Error::InvalidInput(format!(
            "steps must be between 1 and {MAX_FORECAST_STEPS}, got {steps}"
        )));
    }
    Ok(())
}

/// The likelihood (or its derivative) is not finite at otherwise valid parameters.
fn non_finite_llf() -> Error {
    Error::InvalidInput(
        "the log-likelihood is not finite at these parameters (degenerate model or overflow)"
            .into(),
    )
}

impl SarimaxResults {
    /// Normal confidence intervals for the parameters, `conf_int(alpha)`.
    /// Returns `(lower, upper)`; `alpha` must lie strictly between 0 and 1.
    /// The bounds of a parameter whose `bse` is `NaN` are `NaN`.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        check_alpha(alpha)?;
        let q = Normal::new(0.0, 1.0)
            .expect("standard normal")
            .inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }

    /// Forecast means and variances for `steps` periods after the sample
    /// (`get_forecast(steps)`). Models with user exog need
    /// [`SarimaxResults::get_forecast_exog`] instead.
    ///
    /// `steps` must be between 1 and 1,000,000.
    pub fn get_forecast(&self, steps: usize) -> Result<Forecast> {
        check_steps(steps)?;
        self.forecast_with(steps, &[])
    }

    /// Like [`SarimaxResults::get_forecast`] for a model with exogenous
    /// regressors: `exog_future` has one row per forecast period and one
    /// column per regressor (`get_forecast(steps, exog=exog_future)`). The
    /// trend regressors of [`Arima`](super::Arima) are generated internally
    /// and are not part of `exog_future`.
    pub fn get_forecast_exog(&self, steps: usize, exog_future: &DMatrix<f64>) -> Result<Forecast> {
        check_steps(steps)?;
        if exog_future.nrows() != steps || exog_future.ncols() != self.model.k_user_exog {
            return Err(Error::InvalidInput(format!(
                "exog_future must be {steps} x {}, got {} x {}",
                self.model.k_user_exog,
                exog_future.nrows(),
                exog_future.ncols()
            )));
        }
        if exog_future.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let rows: Vec<Vec<f64>> = (0..steps)
            .map(|i| exog_future.row(i).iter().copied().collect())
            .collect();
        self.forecast_with(steps, &rows)
    }

    fn forecast_with(&self, steps: usize, future: &[Vec<f64>]) -> Result<Forecast> {
        if future.is_empty() && self.model.k_user_exog > 0 && steps > 0 {
            return Err(Error::InvalidInput(
                "the model has exogenous regressors: pass exog_future (get_forecast_exog)".into(),
            ));
        }
        let n = self.nobs;
        let params: Vec<f64> = self.params.iter().copied().collect();
        // Periods beyond the sample need regressor rows even without user
        // exog (the regression trend), so pad with empty rows.
        let rows: Vec<Vec<f64>> = if future.is_empty() {
            vec![Vec::new(); steps]
        } else {
            future.to_vec()
        };
        let mut ssm = self.model.ssm(&params, &rows)?;
        // The filter ran with unit scale; forecasts use the estimated one.
        ssm.sigma2 *= self.scale;
        ssm.obs_cov *= self.scale;
        let (predicted_mean, var_pred_mean) =
            forecast(&ssm, &self.final_state, &self.final_cov, n, steps);
        if predicted_mean.iter().any(|v| !v.is_finite())
            || var_pred_mean.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::InvalidInput(
                "the forecast is not finite (degenerate model or overflow)".into(),
            ));
        }
        Ok(Forecast {
            predicted_mean,
            var_pred_mean,
        })
    }

    /// Point forecasts for `steps` periods after the sample (`forecast(steps)`).
    pub fn forecast(&self, steps: usize) -> Result<Vec<f64>> {
        Ok(self.get_forecast(steps)?.predicted_mean)
    }

    /// Point forecasts with future regressors (`forecast(steps, exog=exog_future)`).
    pub fn forecast_exog(&self, steps: usize, exog_future: &DMatrix<f64>) -> Result<Vec<f64>> {
        Ok(self.get_forecast_exog(steps, exog_future)?.predicted_mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The series of the fixture `tsa_diff_sarimax_near_defective` (a level of 3413).
    fn series() -> Vec<f64> {
        let path = format!(
            "{}/tests/fixtures/tsa_diff_sarimax_near_defective.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        v["cases"][0]["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    /// The objective of `fit` and its complex-step gradient (step 1e-20, as `fit_from` takes
    /// it) with respect to the constrained parameters.
    fn objective_and_gradient(m: &Sarimax, p: &[f64]) -> (f64, Vec<f64>) {
        const H: f64 = 1e-20;
        let mut f = f64::NAN;
        let mut g = Vec::new();
        for i in 0..p.len() {
            let pc: Vec<Complex64> = p
                .iter()
                .enumerate()
                .map(|(j, &v)| Complex64::new(v, if i == j { H } else { 0.0 }))
                .collect();
            let l = m.loglike_complex(&pc).unwrap();
            f = l.re;
            g.push(l.im / H);
        }
        (f, g)
    }

    /// AR(2) with one root at `1 - 1e-k` and the other at 0.9 (`sigma2 = 0.01`): the largest
    /// initial variance is 5e13 (k = 12) and 4.5e16 (k = 15) times `sigma2`, above
    /// `HUGE_INIT_RATIO`. The objective of the fit and its complex-step gradient run through
    /// the double-double filter too, and agree with a 100-digit filter
    /// (`uv run tools/differential/kalman_mpref.py <fixture> <params> --grad`; the gradient by
    /// central differences of step 1e-40). Measured: objective 2.5e-13, gradient 2e-13 (k = 12)
    /// and 2.7e-9 (k = 15) relative. Without the double-double filter the objective was 8e-6
    /// (k = 12) off and not finite (k = 15).
    #[test]
    #[allow(clippy::excessive_precision)]
    fn fit_objective_and_gradient_are_accurate_at_a_huge_initial_covariance() {
        let x = series();
        let m = Sarimax::new(&x, (2, 0, 0), (0, 0, 0, 0), Trend::N).unwrap();
        let cases: [([f64; 3], f64, [f64; 3]); 2] = [
            (
                [1.899999999999, -0.8999999999991001, 0.01],
                -331.315298272960530618670367443,
                [
                    -4998329274242.08192761340193508,
                    -4998329273727.26748293657929434,
                    42870.3972270136121778334247105,
                ],
            ),
            (
                [1.899999999999999, -0.8999999999999991, 0.01],
                -334.717039263227199234264224717,
                [
                    -4503599510887390.15547765326183,
                    -4503599510886875.34091652345114,
                    42870.3960631589880592425720704,
                ],
            ),
        ];
        for (p, llf, grad) in cases {
            let (f, g) = objective_and_gradient(&m, &p);
            let err = ((f - llf) / llf).abs();
            assert!(err < 1e-12, "llf {f} against {llf} ({err:e})");
            for i in 0..3 {
                let err = ((g[i] - grad[i]) / grad[i]).abs();
                assert!(
                    err < 1e-8,
                    "gradient {i}: {} against {} ({err:e})",
                    g[i],
                    grad[i]
                );
            }
        }
    }

    /// ARIMA (2,0,2) with trend "t" at a trial point of the line search of the fit of seed
    /// 20261225, arima index 213 (issue #104), 2e-11 from a double AR unit root. The doubling
    /// solution of the initialization is 1e4 times too small there (largest variance 33 where
    /// the exact one is 3.2e5, 5e10 times `sigma2`), so the conventional filter gives a
    /// negative forecast error variance. In real arithmetic that makes the log-likelihood `NaN`
    /// and the filter falls back to double-double arithmetic, but the complex-step objective of
    /// the fit took the complex logarithm of the negative variance, which is finite, and
    /// returned +1195043; the optimizer moved there. Reference: the 100-digit filter of
    /// `tools/differential/kalman_mpref.py` with the observation intercept `fl(t * beta)`
    /// subtracted in 100 digits, -103146.473595164 (with or without the steady-state shortcut).
    #[test]
    #[allow(clippy::excessive_precision)]
    fn complex_objective_falls_back_where_the_variance_turns_negative() {
        let path = format!(
            "{}/tests/fixtures/tsa_diff_arima_double_unit_root.json",
            env!("CARGO_MANIFEST_DIR")
        );
        // The series parsed with `str::parse`: serde_json without `float_roundtrip` can round a
        // decimal to a neighbouring double (tests/parity_tsa_diff_arima_double_unit_root.rs).
        let text = std::fs::read_to_string(path).unwrap();
        let start = text.find("\"x\": [").unwrap() + "\"x\": [".len();
        let end = start + text[start..].find(']').unwrap();
        let x: Vec<f64> = text[start..end]
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect();
        assert_eq!(x.len(), 94);
        // `Arima`'s model: the trend is a regressor.
        let m = Sarimax::build(&x, (2, 0, 2), (0, 0, 0, 0), Trend::N, Trend::T).unwrap();
        let p = [
            -3.6247336573157733,
            1.9999999997662687,
            -0.9999999999624208,
            -4.204104534144548e-5,
            -0.9999579589298784,
            6.095677459262764e-6,
        ];
        // `loglike` rejects these parameters (its stationarity check); `fit` reaches them.
        let real: f64 = m.finish_llf(&m.filter_generic(&p).unwrap()).0.iter().sum();
        let (f, g) = objective_and_gradient(&m, &p);
        assert!(g.iter().all(|v| v.is_finite()));
        let err = ((f - real) / real).abs();
        assert!(
            err < 1e-12,
            "objective {f} against loglike {real} ({err:e})"
        );
        // Measured: 1.05e-7 (relative); the double-double filter's error 2e-11 from a double
        // root (findings (o) measured 3.9e-11 at 3e-11, with the double-double solve of the
        // initialization as the limit).
        let reference = -103146.473595164108;
        let err = ((f - reference) / reference).abs();
        assert!(err < 1e-6, "objective {f} against {reference} ({err:e})");
    }

    /// ARMA(2, 1) at the end point of the fit of seed 20261224, sarimax index 46: the AR
    /// polynomial has a double complex root 3e-11 inside the unit circle, and the MA root sits
    /// near it. The doubling algorithm's largest initial variance is 4.5e8 (below
    /// `HUGE_INIT_RATIO` times `sigma2`) where the exact one is 4.7e11, and the conventional
    /// filter gives a negative forecast error variance at t = 2. `loglikeobs` rejects these
    /// parameters (its stationarity check), but `fit` reaches them and returned an error
    /// there after its path changed with the double-double filter. The fallback runs the
    /// filter in double-double arithmetic and agrees with the 100-digit filter
    /// (`uv run tools/differential/kalman_mpref.py <case> <params>` on this series).
    #[test]
    #[allow(clippy::excessive_precision)]
    fn broken_conventional_filter_falls_back_to_double_double() {
        let x = series();
        let m = Sarimax::new(&x, (2, 0, 1), (0, 0, 0, 0), Trend::N).unwrap();
        let p = [
            1.9999999994590394,
            -0.9999999999416566,
            -0.9998310694009708,
            0.9044209176071423,
        ];
        let ssm = m.ssm(&p, &[]).unwrap();
        assert!(ssm.p0_wide.is_none() && ssm.p0[0] < 1e9);
        let conventional = kalman_filter(&ssm, &m.endog, true);
        assert!(conventional.forecast_error_cov[2] < 0.0);
        let llf: f64 = m.finish_llf(&m.filter_generic(&p).unwrap()).0.iter().sum();
        // Measured: 3.9e-11 (relative). The double-double solve of the initialization limits
        // it here (the doubling algorithm is 1000 times off).
        let reference = -132.764065603675617940215655184;
        let err = ((llf - reference) / reference).abs();
        assert!(err < 1e-9, "llf {llf} against {reference} ({err:e})");
    }
}
