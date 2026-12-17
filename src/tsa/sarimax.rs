//! Seasonal ARIMA with deterministic trend, estimated by exact maximum
//! likelihood through the Kalman filter
//! (`statsmodels.tsa.statespace.sarimax.SARIMAX`).

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use statrs::distribution::{ContinuousCDF, Normal};

use super::ar_model::Trend;
use super::optimize::lbfgs;
use super::statespace::{
    FilterOutput, Scalar, Ssm, forecast, kalman_filter, solve, solve_discrete_lyapunov,
};
use crate::error::{Error, Result};

/// Variance of the approximate diffuse initialization (`initial_variance`).
const DIFFUSE_VARIANCE: f64 = 1e6;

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
    let n = poly.len() - 1;
    if n == 0 {
        return true;
    }
    // AR form: x_t = phi_1 x_{t-1} + ... with phi_i = -c_i / c_0.
    let mut a: Vec<f64> = poly[1..].iter().map(|c| -c / poly[0]).collect();
    for k in (0..n).rev() {
        let r = a[k];
        if r.is_nan() || r.abs() >= 1.0 - 1e-10 {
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
    let svd = x.clone().svd(true, true);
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
    trend: &dyn Fn(usize) -> Vec<f64>,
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
            trend(i)[j]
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
/// Parameters are ordered as in statsmodels: trend, regression trend (only
/// for [`Arima`](super::Arima)), AR, MA, seasonal AR, seasonal MA, `sigma2`.
///
/// The likelihood follows statsmodels' filter exactly, including its
/// steady-state shortcut for models without trend terms (the covariance
/// recursion is frozen once it changes by less than `1e-19`). Estimation
/// maximizes the likelihood without that shortcut, so the objective stays
/// smooth. Not supported: user exogenous regressors, measurement error,
/// `concentrate_scale`, `simple_differencing`, lag lists with gaps, and
/// missing values.
///
/// ```
/// use ferrometrics::tsa::{Sarimax, Trend};
///
/// let y: Vec<f64> = (0..120)
///     .map(|t| (t as f64 * 0.5).sin() + 0.01 * (t * t % 7) as f64)
///     .collect();
/// let res = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::C)
///     .unwrap()
///     .fit()
///     .unwrap();
/// assert_eq!(res.param_names, ["intercept", "ar.L1", "sigma2"]);
/// let fc = res.get_forecast(4).unwrap();
/// assert_eq!(fc.predicted_mean.len(), 4);
/// ```
#[derive(Debug, Clone)]
pub struct Sarimax {
    endog: Vec<f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Trend,
    /// Trend entering as exogenous regressors (`mle_regression`), as
    /// `statsmodels.tsa.arima.model.ARIMA` does.
    reg_trend: Trend,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
}

/// Fitted [`Sarimax`] (or [`Arima`](super::Arima)) model, mirroring
/// `SARIMAXResults`. Standard errors use statsmodels' default
/// `cov_type="opg"` (outer product of complex-step scores).
#[derive(Debug, Clone)]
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
    /// Innovation variance (last parameter).
    pub sigma2: f64,
    /// One-step-ahead forecast errors for every observation.
    pub resid: Vec<f64>,
    /// One-step-ahead predictions, `endog - resid`.
    pub fittedvalues: Vec<f64>,
    /// Number of observations.
    pub nobs: usize,
    /// `nobs` minus the burned diffuse periods.
    pub nobs_effective: usize,
    /// Number of estimated parameters.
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
#[derive(Debug, Clone)]
pub struct Forecast {
    /// Forecast means (`predicted_mean`).
    pub predicted_mean: Vec<f64>,
    /// Forecast error variances (`var_pred_mean`).
    pub var_pred_mean: Vec<f64>,
}

impl Forecast {
    /// Normal confidence intervals `mean +- z sqrt(var)`, as `conf_int(alpha)`.
    /// Returns `(lower, upper)`.
    pub fn conf_int(&self, alpha: f64) -> (Vec<f64>, Vec<f64>) {
        let z = Normal::new(0.0, 1.0)
            .expect("standard normal")
            .inverse_cdf(1.0 - alpha / 2.0);
        self.predicted_mean
            .iter()
            .zip(&self.var_pred_mean)
            .map(|(m, v)| (m - z * v.sqrt(), m + z * v.sqrt()))
            .unzip()
    }
}

impl Sarimax {
    /// `SARIMAX(endog, order=(p, d, q), seasonal_order=(P, D, Q, s), trend=trend)`.
    /// Use `(0, 0, 0, 0)` for no seasonal component.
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
        if endog.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let (sp, sd, sq, s) = seasonal_order;
        if s == 1 || (s == 0 && sp + sd + sq > 0) {
            return Err(Error::InvalidInput(
                "seasonal periodicity must be greater than 1".into(),
            ));
        }
        let model = Self {
            endog: endog.to_vec(),
            order,
            seasonal_order,
            trend,
            reg_trend,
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
    fn k_exog(&self) -> usize {
        trend_count(self.reg_trend)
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
            + 1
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
        if matches!(self.reg_trend, Trend::T | Trend::Ct) {
            names.push("x1".to_string());
        }
        let s = self.s();
        names.extend((1..=self.order.0).map(|i| format!("ar.L{i}")));
        names.extend((1..=self.order.2).map(|i| format!("ma.L{i}")));
        names.extend((1..=self.seasonal_order.0).map(|i| format!("ar.S.L{}", i * s)));
        names.extend((1..=self.seasonal_order.2).map(|i| format!("ma.S.L{}", i * s)));
        names.push("sigma2".to_string());
        names
    }

    /// Split a parameter vector into its blocks.
    #[allow(clippy::type_complexity)]
    fn split<'a, T>(
        &self,
        p: &'a [T],
    ) -> (&'a [T], &'a [T], &'a [T], &'a [T], &'a [T], &'a [T], &'a T) {
        let (trend, rest) = p.split_at(self.k_trend());
        let (exog, rest) = rest.split_at(self.k_exog());
        let (ar, rest) = rest.split_at(self.order.0);
        let (ma, rest) = rest.split_at(self.order.2);
        let (sar, rest) = rest.split_at(self.seasonal_order.0);
        let (sma, rest) = rest.split_at(self.seasonal_order.2);
        (trend, exog, ar, ma, sar, sma, &rest[0])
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

    /// Map unconstrained optimizer parameters to model parameters
    /// (`transform_params`): stationary AR, invertible MA, positive variance.
    pub fn transform_params(&self, unconstrained: &[f64]) -> Result<Vec<f64>> {
        self.check_len(unconstrained.len())?;
        Ok(self.transform_generic(unconstrained))
    }

    fn transform_generic<T: Scalar>(&self, u: &[T]) -> Vec<T> {
        let (trend, exog, ar, ma, sar, sma, var) = self.split(u);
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
        out.extend_from_slice(trend);
        out.extend_from_slice(exog);
        out.extend(stat(ar));
        out.extend(inv(ma));
        out.extend(stat(sar));
        out.extend(inv(sma));
        out.push(*var * *var);
        out
    }

    /// Inverse of [`Sarimax::transform_params`] (`untransform_params`).
    pub fn untransform_params(&self, constrained: &[f64]) -> Result<Vec<f64>> {
        self.check_len(constrained.len())?;
        let (trend, exog, ar, ma, sar, sma, var) = self.split(constrained);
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
        out.extend_from_slice(trend);
        out.extend_from_slice(exog);
        out.extend(stat(ar));
        out.extend(inv(ma));
        out.extend(stat(sar));
        out.extend(inv(sma));
        out.push(var.sqrt());
        Ok(out)
    }

    /// Starting parameters (`start_params`): OLS for the regression trend,
    /// then conditional sum of squares on the differenced series for the
    /// trend and ARMA terms, and separately for the seasonal ARMA terms.
    /// Non-stationary / non-invertible estimates are replaced by zeros.
    pub fn start_params(&self) -> Result<Vec<f64>> {
        let (p, d, q) = self.order;
        let (sp, sd, sq, s) = self.seasonal_order;
        let mut y = difference(&self.endog, d, sd, s);
        let ny = y.len();

        let mut params_exog = Vec::new();
        if self.k_exog() > 0 {
            let ke = self.k_exog();
            let cols: Vec<Vec<f64>> = (0..ke)
                .map(|j| {
                    let col: Vec<f64> = (0..self.nobs())
                        .map(|t| trend_row(self.reg_trend, t)[j])
                        .collect();
                    difference(&col, d, sd, s)
                })
                .collect();
            let x = DMatrix::from_fn(ny, ke, |i, j| cols[j][i]);
            let b = lstsq(&x, &DVector::from_column_slice(&y))?;
            let fitted = &x * &b;
            for (v, f) in y.iter_mut().zip(fitted.iter()) {
                *v -= f;
            }
            params_exog = b.iter().copied().collect();
        }

        let trend = self.trend;
        let ar_lags: Vec<usize> = (1..=p).collect();
        let ma_lags: Vec<usize> = (1..=q).collect();
        let (params_trend, mut params_ar, mut params_ma, var) = conditional_sum_squares(
            &y,
            &ar_lags,
            &ma_lags,
            &|i| trend_row(trend, i),
            self.k_trend(),
        )?;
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
            conditional_sum_squares(&y, &sar_lags, &sma_lags, &|_| Vec::new(), 0)?;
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
        out.push(variance.max(1e-10));
        Ok(out)
    }

    /// State-space matrices at the (constrained) parameters; the intercept
    /// vectors cover `len` periods.
    pub(crate) fn ssm<T: Scalar>(&self, params: &[T], len: usize) -> Result<Ssm<T>> {
        let zero = T::from_f64(0.0);
        let one = T::from_f64(1.0);
        let (trend, exog, ar, ma, sar, sma, &sigma2) = self.split(params);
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
                    trend_row(self.reg_trend, t)
                        .iter()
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
            a0,
            p0,
        })
    }

    fn filter_generic<T: Scalar>(&self, params: &[T]) -> Result<FilterOutput<T>> {
        let ssm = self.ssm(params, self.nobs())?;
        Ok(kalman_filter(&ssm, &self.endog, true))
    }

    /// Per-observation log-likelihood at the given parameters, zero for the
    /// burned periods (`model.loglikeobs(params)`).
    pub fn loglikeobs(&self, params: &[f64]) -> Result<Vec<f64>> {
        self.check_len(params.len())?;
        let mut obs = self.filter_generic(params)?.llf_obs;
        obs[..self.loglikelihood_burn()].fill(0.0);
        Ok(obs)
    }

    /// Log-likelihood at the given (constrained) parameters (`model.loglike(params)`).
    pub fn loglike(&self, params: &[f64]) -> Result<f64> {
        Ok(self.loglikeobs(params)?.iter().sum())
    }

    /// Log-likelihood without the steady-state shortcut, used as the
    /// optimization objective (smooth in the parameters).
    fn loglike_complex(&self, params: &[Complex64]) -> Result<Complex64> {
        let ssm = self.ssm(params, self.nobs())?;
        let obs = kalman_filter(&ssm, &self.endog, false).llf_obs;
        Ok(obs[self.loglikelihood_burn()..]
            .iter()
            .fold(Complex64::new(0.0, 0.0), |a, &b| a + b))
    }

    /// Fit by maximum likelihood from [`Sarimax::start_params`], maximizing
    /// over unconstrained parameters with L-BFGS (statsmodels' default
    /// `method="lbfgs"`). The objective is `-llf / nobs` with complex-step
    /// gradients.
    pub fn fit(&self) -> Result<SarimaxResults> {
        self.fit_from(&self.start_params()?)
    }

    /// Fit by maximum likelihood starting from the given (constrained) parameters.
    pub fn fit_from(&self, start_params: &[f64]) -> Result<SarimaxResults> {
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
        let mut out = self.results_at(&params)?;
        out.converged = res.converged;
        out.iterations = res.iterations;
        Ok(out)
    }

    /// Complex-step derivatives of [`Sarimax::loglikeobs`] with respect to the
    /// (constrained) parameters, one row per observation (zero rows for the
    /// burned periods), like `model.score_obs(params)`.
    pub fn score_obs(&self, params: &[f64]) -> Result<DMatrix<f64>> {
        self.check_len(params.len())?;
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
            let obs = self.filter_generic(&pc)?.llf_obs;
            for t in burn..n {
                scores[(t, i)] = obs[t].im / h;
            }
        }
        Ok(scores)
    }

    /// Results evaluated at the given (constrained) parameters without
    /// estimation, like `model.smooth(params)` / `model.filter(params)`
    /// (OPG covariance included).
    pub fn results_at(&self, params: &[f64]) -> Result<SarimaxResults> {
        self.check_len(params.len())?;
        let out = self.filter_generic(params)?;
        let burn = self.loglikelihood_burn();
        let n = self.nobs();
        let k = params.len();
        let mut llf_obs: Vec<f64> = out.llf_obs.clone();
        llf_obs[..burn].fill(0.0);
        let llf: f64 = llf_obs.iter().sum();

        let scores = self.score_obs(params)?;
        let info = scores.transpose() * &scores;
        let svd = info.svd(true, true);
        let tol = 1e-15 * svd.singular_values.max();
        let cov_params = svd
            .pseudo_inverse(tol)
            .map_err(|e| Error::LinAlg(e.to_string()))?;
        let bse = cov_params.diagonal().map(f64::sqrt);
        let pvec = DVector::from_column_slice(params);
        let zvalues = pvec.component_div(&bse);
        let norm = Normal::new(0.0, 1.0).expect("standard normal");
        let pvalues = zvalues.map(|z| 2.0 * norm.cdf(-z.abs()));

        let nobs_effective = n - burn;
        let ne = nobs_effective as f64;
        let kf = k as f64;
        let resid: Vec<f64> = out.forecast_error.clone();
        let fittedvalues = self.endog.iter().zip(&resid).map(|(y, v)| y - v).collect();
        Ok(SarimaxResults {
            params: pvec,
            param_names: self.param_names(),
            cov_params,
            bse,
            zvalues,
            pvalues,
            llf,
            llf_obs,
            aic: -2.0 * llf + 2.0 * kf,
            bic: -2.0 * llf + kf * ne.ln(),
            hqic: -2.0 * llf + 2.0 * kf * ne.ln().ln(),
            sigma2: params[k - 1],
            resid,
            fittedvalues,
            nobs: n,
            nobs_effective,
            df_model: k,
            converged: true,
            iterations: 0,
            model: self.clone(),
            final_state: out.a,
            final_cov: out.p,
        })
    }
}

impl SarimaxResults {
    /// Normal confidence intervals for the parameters, `conf_int(alpha)`.
    /// Returns `(lower, upper)`.
    pub fn conf_int(&self, alpha: f64) -> (DVector<f64>, DVector<f64>) {
        let q = Normal::new(0.0, 1.0)
            .expect("standard normal")
            .inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        (&self.params - &half, &self.params + &half)
    }

    /// Forecast means and variances for `steps` periods after the sample
    /// (`get_forecast(steps)`).
    pub fn get_forecast(&self, steps: usize) -> Result<Forecast> {
        let n = self.nobs;
        let params: Vec<f64> = self.params.iter().copied().collect();
        let ssm = self.model.ssm(&params, n + steps)?;
        let (predicted_mean, var_pred_mean) =
            forecast(&ssm, &self.final_state, &self.final_cov, n, steps);
        Ok(Forecast {
            predicted_mean,
            var_pred_mean,
        })
    }

    /// Point forecasts for `steps` periods after the sample (`forecast(steps)`).
    pub fn forecast(&self, steps: usize) -> Result<Vec<f64>> {
        Ok(self.get_forecast(steps)?.predicted_mean)
    }
}
