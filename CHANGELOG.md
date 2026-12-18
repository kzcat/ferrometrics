# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) (0.x: minor versions may break the API).

## [0.1.0] - 2026-12-18

First public release. Experimental.

### Added

- `regression`: OLS, WLS, GLS; robust covariance HC0-HC3 and HAC; statsmodels-style `summary()`.
- `genmod`: GLM by IRLS with Gaussian, Binomial, Poisson, Gamma, InverseGaussian,
  NegativeBinomial and Tweedie families, 13 links, offset, exposure, frequency and
  variance weights, scale options, HC/HAC covariance and `summary()`.
- `discrete`: Logit and Probit by Newton's method, with a `perfect_separation` flag.
- `stats`: Breusch-Pagan and White tests, Durbin-Watson, Jarque-Bera, omnibus
  normality test, VIF, `ttest_ind`, `ztest`, ANOVA types I-III (classical and
  robust) and nested-model comparison.
- `tsa`: `acf`, `pacf`, `adfuller` (MacKinnon p-values), `kpss`, Ljung-Box,
  AutoReg, ARIMA and SARIMAX (state space, exog, missing values, forecasts).
- `formula`: patsy-compatible formulas (`ols`, `wls`, `glm`, `logit`, `probit`,
  `dmatrices`) with contrasts and stateful transforms; optional Polars input
  (feature `polars`).
- `ferrometrics::nalgebra` (and `ferrometrics::polars` with the feature) re-exports.
- Parity tests against statsmodels 0.14.6, randomized differential testing
  (nightly), and edge-case tests for invalid input.

### Notes

- Minimum supported Rust version: 1.90 (default features).
- Deliberate differences from statsmodels are documented on the affected items.

[0.1.0]: https://github.com/kzcat/ferrometrics/releases/tag/v0.1.0
