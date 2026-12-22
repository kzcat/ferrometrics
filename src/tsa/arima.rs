//! ARIMA model (`statsmodels.tsa.arima.model.ARIMA`), estimated by the
//! state-space method (the default `method="statespace"`).

use super::ar_model::Trend;
use super::sarimax::{Sarimax, SarimaxResults};
use crate::error::{Error, Result};

/// `ARIMA(endog, order, seasonal_order, trend)` with the statsmodels defaults.
///
/// This is [`Sarimax`] with one difference, as in statsmodels: trend terms
/// enter as regression effects on the level (`y_t = c + b t + u_t` with
/// ARIMA errors `u_t`), so the constant is the process mean rather than the
/// intercept of the ARMA recursion. Without a trend argument the default is
/// a constant for models without integration and no trend otherwise. Trend
/// terms of lower order than the total integration order `d + D` are
/// rejected (e.g. only `Trend::T` is allowed when `d = 1`).
///
/// Exogenous regressors ([`Arima::with_exog`]) are handled the same way as
/// the trend: regressors on the level of the series with ARIMA errors, for
/// every `d`. Missing values (`NaN` in `endog`) are allowed. Forecasts need
/// the future regressors ([`SarimaxResults::forecast_exog`]); the trend
/// regressors are generated internally.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::Arima;
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = ARIMA(y, order=(1, 0, 0)).fit()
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
/// let res = Arima::new(&y, (1, 0, 0), (0, 0, 0, 0), None)?.fit()?;
/// // With d = 0 the default trend is a constant, as in statsmodels.
/// assert_eq!(res.param_names, ["const", "ar.L1", "sigma2"]);
/// // Maximum likelihood is iterative, so compare with a looser tolerance.
/// assert!((res.params[1] - 0.693_107_309).abs() < 1e-4);
/// assert!((res.llf - -22.950_982_857).abs() < 1e-4);
///
/// // Python: res.get_forecast(3), then .predicted_mean, .var_pred_mean, .conf_int()
/// let fc = res.get_forecast(3)?;
/// assert!((fc.predicted_mean[0] - 0.278_615_597).abs() < 1e-4);
/// let (lower, upper) = fc.conf_int(0.05)?;
/// assert!(lower[0] < fc.predicted_mean[0] && fc.predicted_mean[0] < upper[0]);
/// # Ok(())
/// # }
/// ```
///
/// With integration the default trend is none, so a random walk modelled as
/// ARIMA(1, 1, 0) has only the AR coefficient and the innovation variance:
///
/// ```
/// use ferrometrics::tsa::Arima;
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: ARIMA(y, order=(1, 1, 0)).fit()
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
/// let res = Arima::new(&y, (1, 1, 0), (0, 0, 0, 0), None)?.fit()?;
/// assert_eq!(res.param_names, ["ar.L1", "sigma2"]);
/// let forecast = res.forecast(3)?;
/// assert!((forecast[0] - 0.376_703_719).abs() < 1e-3);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Arima {
    model: Sarimax,
}

impl Arima {
    /// `ARIMA(endog, order=(p, d, q), seasonal_order=(P, D, Q, s), trend=trend)`;
    /// `trend=None` picks statsmodels' default. A lag that is in both the
    /// seasonal and the non-seasonal AR (or MA) polynomial is an error, as in
    /// [`Sarimax::new`].
    pub fn new(
        endog: &[f64],
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
        trend: Option<Trend>,
    ) -> Result<Self> {
        let integration = order.1.saturating_add(seasonal_order.1);
        let trend = trend.unwrap_or(if integration == 0 { Trend::C } else { Trend::N });
        let lowest = match trend {
            Trend::N => None,
            Trend::C | Trend::Ct => Some(0),
            Trend::T => Some(1),
        };
        if lowest.is_some_and(|l| l < integration) {
            return Err(Error::InvalidInput(
                "in models with integration, trend terms of lower order than the \
                 integration order are not allowed"
                    .into(),
            ));
        }
        Ok(Self {
            model: Sarimax::build(endog, order, seasonal_order, Trend::N, trend)?,
        })
    }

    /// Add exogenous regressors (`ARIMA(..., exog=X)`): regression with
    /// ARIMA errors on the level of the series. Unlike [`Sarimax`] with a
    /// trend, the trend terms here are regressors too, so the order of the
    /// parameters is trend (`const`, then the time trend `x1`), the user
    /// regressors (`x2`, ... after a time trend, else `x1`, ...), AR, MA,
    /// `sigma2`. The default treatment of `exog` is the same as for
    /// [`Sarimax`]: it sits in the observation intercept, so with `d > 0`
    /// the regression applies to the level and only the errors are
    /// differenced. As in statsmodels, a constant nonzero `exog` column is an
    /// error when the trend has a constant term, which is the default without
    /// integration; pass `Some(Trend::N)` to use such a column instead of the
    /// intercept.
    pub fn with_exog(mut self, exog: &nalgebra::DMatrix<f64>) -> Result<Self> {
        self.model = self.model.with_exog(exog)?;
        Ok(self)
    }

    /// Concentrate the scale `sigma2` out of the likelihood
    /// (`ARIMA(..., concentrate_scale=True)`); see [`Sarimax::concentrate_scale`].
    pub fn concentrate_scale(mut self, value: bool) -> Self {
        self.model = self.model.concentrate_scale(value);
        self
    }

    /// The underlying state-space model (for `loglike`, `start_params`, ...).
    pub fn model(&self) -> &Sarimax {
        &self.model
    }

    /// Fit by maximum likelihood (`ARIMA(...).fit()`).
    pub fn fit(&self) -> Result<SarimaxResults> {
        self.model.fit()
    }

    /// Results at the given parameters without estimation.
    pub fn results_at(&self, params: &[f64]) -> Result<SarimaxResults> {
        self.model.results_at(params)
    }
}
