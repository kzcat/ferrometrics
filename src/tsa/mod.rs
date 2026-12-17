//! Time series analysis (`statsmodels.tsa`).
//!
//! * [`acf`], [`pacf`]: sample (partial) autocorrelations with confidence bands.
//! * [`adfuller`], [`kpss`]: unit-root and stationarity tests, with the
//!   MacKinnon p-value and critical-value surfaces in [`mackinnonp`] and
//!   [`mackinnoncrit`].
//! * [`AutoReg`]: autoregressive model fitted by conditional least squares.
//! * [`acorr_ljungbox`]: Ljung-Box and Box-Pierce tests
//!   (`statsmodels.stats.diagnostic.acorr_ljungbox`).
//!
//! ARIMA (state-space maximum likelihood) is not implemented yet.

mod adfvalues;
mod ar_model;
mod ljungbox;
mod stattools;

pub use adfvalues::{AdfRegression, mackinnoncrit, mackinnonp};
pub use ar_model::{AutoReg, AutoRegResults, Trend};
pub use ljungbox::{LjungBoxLags, LjungBoxResult, acorr_ljungbox};
pub use stattools::{
    AcfOptions, AcfResult, AdfResult, AutoLag, KpssLags, KpssRegression, KpssResult, PacfMethod,
    PacfResult, acf, adfuller, kpss, pacf,
};
