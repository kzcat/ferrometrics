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
#[derive(Debug, Clone)]
pub struct Arima {
    model: Sarimax,
}

impl Arima {
    /// `ARIMA(endog, order=(p, d, q), seasonal_order=(P, D, Q, s), trend=trend)`;
    /// `trend=None` picks statsmodels' default.
    pub fn new(
        endog: &[f64],
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
        trend: Option<Trend>,
    ) -> Result<Self> {
        let integration = order.1 + seasonal_order.1;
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
