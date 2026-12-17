//! Time series analysis (`statsmodels.tsa`).
//!
//! * [`acf`], [`pacf`]: sample (partial) autocorrelations with confidence bands.
//! * [`adfuller`], [`kpss`]: unit-root and stationarity tests, with the
//!   MacKinnon p-value and critical-value surfaces in [`mackinnonp`] and
//!   [`mackinnoncrit`].
//! * [`AutoReg`]: autoregressive model fitted by conditional least squares.
//! * [`acorr_ljungbox`]: Ljung-Box and Box-Pierce tests
//!   (`statsmodels.stats.diagnostic.acorr_ljungbox`).
//! * [`Arima`], [`Sarimax`]: seasonal ARIMA models estimated by exact
//!   maximum likelihood with the Kalman filter, with forecasts. Both take
//!   exogenous regressors (`with_exog`) and `NaN` for missing observations;
//!   [`Sarimax`] also has `measurement_error` and `concentrate_scale`
//!   ([`Arima`] has `concentrate_scale`).

mod adfvalues;
mod ar_model;
mod arima;
mod ljungbox;
mod optimize;
mod sarimax;
mod statespace;
mod stattools;

pub use adfvalues::{AdfRegression, mackinnoncrit, mackinnonp};
pub use ar_model::{AutoReg, AutoRegResults, Trend};
pub use arima::Arima;
pub use ljungbox::{LjungBoxLags, LjungBoxResult, acorr_ljungbox};
pub use sarimax::{Forecast, Sarimax, SarimaxResults};
pub use stattools::{
    AcfOptions, AcfResult, AdfResult, AutoLag, KpssLags, KpssRegression, KpssResult, PacfMethod,
    PacfResult, acf, adfuller, kpss, pacf,
};
