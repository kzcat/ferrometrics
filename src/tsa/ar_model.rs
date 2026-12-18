//! Autoregressive model fitted by conditional least squares
//! (`statsmodels.tsa.ar_model.AutoReg`).

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

use super::stattools::checked_ols;
use crate::error::{Error, Result};
use crate::validate::check_alpha;

/// Longest forecast horizon accepted by the forecasting functions of this
/// module and of [`Sarimax`](super::Sarimax). It only bounds memory use for
/// absurd requests (for example `usize::MAX` steps).
pub(crate) const MAX_FORECAST_STEPS: usize = 1_000_000;

/// Deterministic trend (`trend` argument) of [`AutoReg`], [`Sarimax`](super::Sarimax)
/// and [`Arima`](super::Arima).
///
/// In [`Sarimax`](super::Sarimax) the terms are named `intercept` and `drift`; in
/// [`Arima`](super::Arima) they are regressors on the level of the series, named
/// `const` and `x1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Trend {
    /// `"n"`: no deterministic term.
    N,
    /// `"c"`: constant (default in statsmodels).
    #[default]
    C,
    /// `"t"`: linear time trend `1, 2, ..., nobs`.
    T,
    /// `"ct"`: constant and linear time trend.
    Ct,
}

impl Trend {
    fn has_const(self) -> bool {
        matches!(self, Self::C | Self::Ct)
    }

    fn has_trend(self) -> bool {
        matches!(self, Self::T | Self::Ct)
    }

    fn count(self) -> usize {
        usize::from(self.has_const()) + usize::from(self.has_trend())
    }

    /// Deterministic regressors for the observation at zero-based position `t`.
    fn row(self, t: usize) -> impl Iterator<Item = f64> {
        let c = self.has_const().then_some(1.0);
        let tr = self.has_trend().then_some((t + 1) as f64);
        c.into_iter().chain(tr)
    }
}

/// AR(p) model estimated by OLS on the lagged values, mirroring
/// `statsmodels.tsa.ar_model.AutoReg(endog, lags, trend=...)`.
///
/// The regressors are ordered as in statsmodels: constant, trend, then the
/// requested lags in increasing order. Seasonal dummies and exogenous
/// regressors are not supported.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{AutoReg, Trend};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = AutoReg(y, lags=2, trend="c").fit()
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
/// let res = AutoReg::new(&y, 2, Trend::C)?.fit()?;
/// // Parameters: constant, then the coefficients of lags 1 and 2.
/// assert!((res.params[1] - 0.690_140_155_4).abs() < 1e-8);
/// assert!((res.bse[1] - 0.101_048_084_6).abs() < 1e-8);
/// assert!((res.aic - 52.753_920_479_4).abs() < 1e-8);
///
/// // Python: res.forecast(3)
/// let fc = res.forecast(3)?;
/// assert!((fc[0] - 0.286_237_357_8).abs() < 1e-8);
/// assert!((fc[2] - 0.152_455_741_9).abs() < 1e-8);
///
/// // Python: res.predict(start=98, end=101): two in-sample one-step
/// // predictions followed by two forecasts.
/// let pred = res.predict(98, 101)?;
/// assert!((pred[0] - -0.081_667_738_6).abs() < 1e-8);
/// assert!((pred[2] - fc[0]).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// Use [`AutoReg::with_lags`] for a subset of lags such as `[1, 3]`.
#[derive(Debug, Clone)]
pub struct AutoReg {
    endog: Vec<f64>,
    lags: Vec<usize>,
    trend: Trend,
    hold_back: usize,
    y: DVector<f64>,
    x: DMatrix<f64>,
}

/// Fitted [`AutoReg`] model. Field names follow `AutoRegResults`.
///
/// As in statsmodels' default (`use_t=False`), `bse` uses `sigma2 = ssr / nobs`
/// and `pvalues` come from the standard normal distribution.
///
/// Every field is finite: a fit that would produce a non-finite statistic
/// (for example `llf = +inf` for a series the model reproduces exactly) is
/// rejected with an error instead.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AutoRegResults {
    /// Estimated coefficients: trend terms first, then the AR lags.
    pub params: DVector<f64>,
    /// Standard errors of `params`.
    pub bse: DVector<f64>,
    /// Two-sided p-values from the normal distribution.
    pub pvalues: DVector<f64>,
    /// Residuals, aligned with the estimation sample (`hold_back..nobs_total`).
    pub resid: DVector<f64>,
    /// Fitted values over the estimation sample.
    pub fittedvalues: DVector<f64>,
    /// `inv(X'X)`.
    pub normalized_cov_params: DMatrix<f64>,
    /// Observations in the estimation sample (after losing `hold_back`).
    pub nobs: usize,
    /// Number of estimated regression parameters.
    pub df_model: usize,
    /// `nobs - df_model`.
    pub df_resid: usize,
    /// Residual variance `ssr / nobs`.
    pub sigma2: f64,
    /// Conditional Gaussian log-likelihood.
    pub llf: f64,
    /// Akaike information criterion, `-2 llf + 2 (df_model + 1)`.
    pub aic: f64,
    /// Bayesian information criterion, `-2 llf + ln(nobs) (df_model + 1)`.
    pub bic: f64,
    /// Hannan-Quinn information criterion, `-2 llf + 2 ln(ln(nobs)) (df_model + 1)`.
    pub hqic: f64,
    endog: Vec<f64>,
    lags: Vec<usize>,
    trend: Trend,
    hold_back: usize,
}

impl AutoReg {
    /// Model with lags `1..=lags`, like `AutoReg(endog, lags, trend)`.
    pub fn new(endog: &[f64], lags: usize, trend: Trend) -> Result<Self> {
        if lags >= endog.len() {
            return Err(Error::InsufficientObservations {
                nobs: endog.len(),
                rank: lags.saturating_add(1),
            });
        }
        let lag_list: Vec<usize> = (1..=lags).collect();
        Self::with_lags(endog, &lag_list, trend)
    }

    /// Model with an explicit set of lags, like `AutoReg(endog, [1, 3], trend)`.
    /// An empty list gives a model with trend terms only.
    pub fn with_lags(endog: &[f64], lags: &[usize], trend: Trend) -> Result<Self> {
        if endog.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut lag_list = lags.to_vec();
        lag_list.sort_unstable();
        if lag_list.first() == Some(&0) || lag_list.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::InvalidInput(
                "All values in lags must be positive and distinct.".into(),
            ));
        }
        let maxlag = lag_list.last().copied().unwrap_or(0);
        let mut model = Self {
            endog: endog.to_vec(),
            lags: lag_list,
            trend,
            hold_back: maxlag,
            y: DVector::zeros(0),
            x: DMatrix::zeros(0, 0),
        };
        model.setup()?;
        Ok(model)
    }

    /// Drop the first `hold_back` observations from the estimation sample
    /// (must be at least the largest lag), e.g. to compare models of different
    /// order on the same sample.
    pub fn hold_back(mut self, hold_back: usize) -> Result<Self> {
        let maxlag = self.lags.last().copied().unwrap_or(0);
        if hold_back < maxlag {
            return Err(Error::InvalidInput("hold_back must be >= max(lags)".into()));
        }
        self.hold_back = hold_back;
        self.setup()?;
        Ok(self)
    }

    /// Regressor row for observation `t`, reading lagged values from `series`.
    fn regressors(&self, t: usize, series: &[f64]) -> Vec<f64> {
        self.trend
            .row(t)
            .chain(self.lags.iter().map(|l| series[t - l]))
            .collect()
    }

    fn setup(&mut self) -> Result<()> {
        let n = self.endog.len();
        let k = self.trend.count() + self.lags.len();
        if n <= self.hold_back || n - self.hold_back < k {
            return Err(Error::InsufficientObservations {
                nobs: n.saturating_sub(self.hold_back),
                rank: k,
            });
        }
        if k == 0 {
            return Err(Error::InvalidInput(
                "model has no parameters (trend 'n' and no lags)".into(),
            ));
        }
        let rows = n - self.hold_back;
        let data: Vec<f64> = (self.hold_back..n)
            .flat_map(|t| self.regressors(t, &self.endog))
            .collect();
        self.x = DMatrix::from_row_slice(rows, k, &data);
        self.y = DVector::from_column_slice(&self.endog[self.hold_back..]);
        Ok(())
    }

    /// Fit by OLS. Standard errors and p-values follow statsmodels' default
    /// `fit()` (`cov_type="nonrobust"`, `use_t=False`).
    ///
    /// Errors when the design is rank deficient, and when the residual sum
    /// of squares is zero up to rounding (the model reproduces the series
    /// exactly, e.g. a constant series): statsmodels reports
    /// `llf = +inf` and `NaN` standard errors there.
    pub fn fit(&self) -> Result<AutoRegResults> {
        // A collinear design (for example a constant series with a constant
        // term) has no unique solution; statsmodels falls back to the
        // pseudo-inverse and reports `llf = +inf` or meaningless inference.
        let sv = crate::linalg::svd(&self.x)?.singular_values;
        let rank = sv.iter().filter(|&&v| v > 1e-12 * sv.max()).count();
        if rank < self.x.ncols() {
            return Err(Error::InvalidInput(
                "the design matrix is rank deficient (for example a constant series \
                 with a constant term)"
                    .into(),
            ));
        }
        let ols = checked_ols(self.y.clone(), self.x.clone(), "AutoReg")?;
        let nobs = self.y.len();
        let nf = nobs as f64;
        let df_model = self.x.ncols();
        let ssr = ols.ssr;
        let sigma2 = ssr / nf;
        let bse = ols
            .normalized_cov_params
            .diagonal()
            .map(|v| (v * sigma2).sqrt());
        let norm = Normal::new(0.0, 1.0).expect("standard normal");
        let pvalues = ols
            .params
            .component_div(&bse)
            .map(|z| 2.0 * norm.cdf(-z.abs()));
        let llf = -(nf / 2.0) * ((2.0 * std::f64::consts::PI).ln() + (ssr / nf).ln() + 1.0);
        let k = (df_model + 1) as f64;
        let res = AutoRegResults {
            params: ols.params,
            bse,
            pvalues,
            resid: ols.resid,
            fittedvalues: ols.fittedvalues,
            normalized_cov_params: ols.normalized_cov_params,
            nobs,
            df_model,
            df_resid: nobs - df_model,
            sigma2,
            llf,
            aic: -2.0 * llf + 2.0 * k,
            bic: -2.0 * llf + nf.ln() * k,
            hqic: -2.0 * llf + 2.0 * nf.ln().ln() * k,
            endog: self.endog.clone(),
            lags: self.lags.clone(),
            trend: self.trend,
            hold_back: self.hold_back,
        };
        let all_finite = res
            .params
            .iter()
            .chain(&res.bse)
            .chain(&res.pvalues)
            .chain(&res.resid)
            .chain(&res.fittedvalues)
            .chain(&res.normalized_cov_params)
            .chain([&res.sigma2, &res.llf, &res.aic, &res.bic, &res.hqic])
            .all(|v| v.is_finite());
        if !all_finite {
            return Err(Error::NonFinite);
        }
        Ok(res)
    }
}

impl AutoRegResults {
    /// Normal-theory confidence intervals `params +- z * bse`, as
    /// `conf_int(alpha)` does when `use_t=False`. Returns `(lower, upper)`;
    /// `alpha` must lie strictly between 0 and 1.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        check_alpha(alpha)?;
        let norm = Normal::new(0.0, 1.0).expect("standard normal");
        let q = norm.inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }

    /// In-sample predictions and out-of-sample forecasts for the zero-based
    /// observation positions `start..=end` (both inclusive), like
    /// `AutoRegResults.predict(start, end)` with `dynamic=False`.
    ///
    /// In-sample positions use the observed lags (one-step-ahead); positions
    /// before `hold_back` are `NaN`. Positions at or after the sample end are
    /// forecasts that feed earlier forecasts back in. `end` may be at most
    /// 1,000,000 positions past the sample.
    pub fn predict(&self, start: usize, end: usize) -> Result<Vec<f64>> {
        if end < start {
            return Err(Error::InvalidInput("end must be >= start".into()));
        }
        let n = self.endog.len();
        if end >= n.saturating_add(MAX_FORECAST_STEPS) {
            return Err(Error::InvalidInput(format!(
                "end ({end}) is more than {MAX_FORECAST_STEPS} positions past the sample"
            )));
        }
        let mut series = self.endog.clone();
        let mut out = Vec::with_capacity(end - start + 1);
        for t in 0..=end {
            let pred = if t < self.hold_back {
                f64::NAN
            } else {
                let p = self
                    .trend
                    .row(t)
                    .chain(self.lags.iter().map(|l| series[t - l]))
                    .zip(self.params.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                if t >= n {
                    series.push(p);
                }
                p
            };
            if t >= start {
                out.push(pred);
            }
        }
        Ok(out)
    }

    /// Out-of-sample forecasts for `steps` periods after the sample,
    /// like `AutoRegResults.forecast(steps)`. `steps` must be between 1 and
    /// 1,000,000.
    pub fn forecast(&self, steps: usize) -> Result<Vec<f64>> {
        if steps == 0 || steps > MAX_FORECAST_STEPS {
            return Err(Error::InvalidInput(format!(
                "steps must be between 1 and {MAX_FORECAST_STEPS}, got {steps}"
            )));
        }
        let n = self.endog.len();
        self.predict(n, n + steps - 1)
    }
}
