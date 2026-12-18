# ferrometrics

Statistical models for Rust, modeled on Python's [statsmodels](https://www.statsmodels.org/).

Goal: the estimation and inference results you get from statsmodels (standard
errors, p-values, confidence intervals, information criteria, diagnostic tests),
in pure Rust, with numbers that match statsmodels.

Status: early (0.1, unreleased). Phases 0-7 below are implemented and
parity-tested; APIs may still change.

## Example

```rust
use nalgebra::{DMatrix, DVector};
use ferrometrics::{regression::Ols, tools::add_constant};

let x = DMatrix::from_column_slice(5, 1, &[1.0, 2.0, 3.0, 4.0, 5.0]);
let y = DVector::from_vec(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
let res = Ols::new(y, add_constant(&x))?.fit()?;
println!("{} {} {}", res.params, res.pvalues, res.rsquared);
```

## How correctness is checked

Every model is tested against statsmodels itself. `tools/gen_fixtures.py`
runs statsmodels and writes reference values to `tests/fixtures/*.json`;
`tests/parity_*.rs` compares the Rust results to them (relative tolerance 1e-7).
The Longley dataset, a standard ill-conditioned regression benchmark, is one
of the cases.

```sh
uv run tools/gen_fixtures.py   # regenerate fixtures (needs uv)
cargo test
```

Invalid input never panics: every public function returns `Err` for empty
data, mismatched shapes, out-of-domain arguments (for example `alpha` outside
(0, 1), non-positive variances or weights) and degenerate fits, instead of
returning NaN or infinite statistics. `tests/edge_*.rs` checks this. Where the
library deliberately differs from statsmodels (for example it rejects zero WLS
weights, for which statsmodels returns `llf = -inf`), the doc comment says so.

## Requirements

- Rust 1.90 or newer (default features). The optional `polars` feature follows
  the MSRV of polars itself.
- Feature `polars`: accept `polars::prelude::DataFrame` in the formula API.

## Roadmap

| Phase | statsmodels module | Scope |
|---|---|---|
| 0 (done) | `regression.linear_model.OLS` | params, bse, t/p values, conf_int, R2, F, llf, AIC/BIC |
| 1 (done) | `regression` | WLS, GLS, robust covariance (HC0-HC3, HAC), `summary()` text |
| 2 (done) | `stats` | Breusch-Pagan, White, Durbin-Watson, Jarque-Bera, omnibus, VIF, ttest_ind, ztest, ANOVA type I/II |
| 3 (done) | `genmod`, `discrete` | GLM (IRLS; Gaussian/Binomial/Poisson/Gamma, offset), Logit, Probit |
| 4 (done) | `tsa` | acf, pacf, adfuller, kpss, AutoReg (predict/forecast) |
| 5 (done) | `formula.api` | patsy-compatible formulas (`ols`, `wls`, `glm`, `logit`, `probit`), optional Polars input (`--features polars`) |
| 6 (done) | `tsa` | ARIMA / SARIMAX (state-space MLE, OPG bse, forecasts), Ljung-Box |
| 7 (done) | gaps | ANOVA type III / robust / model comparison, implicit constant detection, GLM families (InverseGaussian, NegativeBinomial, Tweedie), links, weights, exposure, robust cov, formula contrasts and stateful transforms, SARIMAX exog and missing values |

## Prior art

Checked on crates.io on 2026-12-17:

- [linregress](https://crates.io/crates/linregress): OLS with basic statistics only.
- [anofox-regression](https://crates.io/crates/anofox-regression): regression estimators with inference; the closest project.
- [statrs](https://crates.io/crates/statrs): probability distributions (used here).
- [augurs](https://crates.io/crates/augurs): time series forecasting (Grafana).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
