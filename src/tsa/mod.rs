//! Time series analysis (`statsmodels.tsa`).
//!
//! * [`acf`], [`pacf`]: sample (partial) autocorrelations with confidence bands.
//! * [`adfuller`], [`kpss`]: unit-root and stationarity tests, with the
//!   MacKinnon p-value and critical-value surfaces in [`mackinnonp`] and
//!   [`mackinnoncrit`].
//! * [`AutoReg`]: autoregressive model fitted by conditional least squares.
//! * [`acorr_ljungbox`]: Ljung-Box and Box-Pierce tests
//!   (`statsmodels.stats.diagnostic.acorr_ljungbox`).
//! * [`hpfilter`]: the Hodrick-Prescott filter
//!   (`statsmodels.tsa.filters.hp_filter.hpfilter`), a banded O(n) solve.
//! * [`grangercausalitytests`]: four tests for Granger non-causality of two series
//!   (`statsmodels.tsa.stattools.grangercausalitytests`).
//! * [`seasonal_decompose`]: seasonal decomposition by moving averages
//!   (`statsmodels.tsa.seasonal.seasonal_decompose`).
//! * [`Arima`], [`Sarimax`]: seasonal ARIMA models estimated by exact
//!   maximum likelihood with the Kalman filter, with forecasts. Both take
//!   exogenous regressors (`with_exog`) and `NaN` for missing observations;
//!   [`Sarimax`] also has `measurement_error` and `concentrate_scale`
//!   ([`Arima`] has `concentrate_scale`).
//!
//! Series are passed as `&[f64]`. Functions that mirror a statsmodels keyword
//! (`nlags`, `alpha`, `regression`, `autolag`, ...) take it as an argument, an
//! options struct or an enum such as [`AdfRegression`]. Invalid input, for example
//! a constant series or too few observations, returns an `Err`.
//!
//! ```
//! use ferrometrics::tsa::{AutoReg, LjungBoxLags, Trend, acorr_ljungbox};
//! # fn main() -> ferrometrics::Result<()> {
//! // Python:
//! //   res = AutoReg(y, lags=1, trend="c").fit()
//! //   acorr_ljungbox(res.resid, lags=[5], model_df=1)
//! # let mut state = 12345_u64;
//! # let mut noise = move || {
//! #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
//! #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
//! # };
//! // `y` is a simulated AR(1) series with 100 observations (the noise generator is hidden).
//! let mut y = Vec::new();
//! let mut prev = 0.0;
//! for _ in 0..100 {
//!     prev = 0.7 * prev + noise();
//!     y.push(prev);
//! }
//! let res = AutoReg::new(&y, 1, Trend::C)?.fit()?;
//! let resid: Vec<f64> = res.resid.iter().copied().collect();
//! let lb = acorr_ljungbox(&resid, &LjungBoxLags::List(vec![5]), false, 1)?;
//! // The residuals of the correct AR(1) model look like white noise.
//! assert!(lb.lb_pvalue[0] > 0.05);
//! # Ok(())
//! # }
//! ```

mod adfvalues;
mod ar_model;
mod arima;
mod filters;
mod granger;
mod ljungbox;
mod optimize;
mod sarimax;
mod seasonal;
mod statespace;
mod stattools;

pub use adfvalues::{AdfRegression, mackinnoncrit, mackinnonp};
pub use ar_model::{AutoReg, AutoRegResults, Trend};
pub use arima::Arima;
pub use filters::hpfilter;
pub use granger::{
    GrangerChi2Test, GrangerFTest, GrangerLags, GrangerResult, grangercausalitytests,
};
pub use ljungbox::{LjungBoxLags, LjungBoxResult, acorr_ljungbox};
pub use sarimax::{Forecast, Sarimax, SarimaxResults};
pub use seasonal::{
    DecomposeModel, DecomposeResult, ExtrapolateTrend, SeasonalDecomposeOptions, seasonal_decompose,
};
pub use stattools::{
    AcfOptions, AcfResult, AdfResult, AutoLag, KpssLags, KpssRegression, KpssResult, PacfMethod,
    PacfResult, acf, adfuller, kpss, pacf,
};
