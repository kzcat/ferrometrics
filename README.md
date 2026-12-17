# statsmodels-rs

Statistical models for Rust, modeled on Python's [statsmodels](https://www.statsmodels.org/).

Goal: the estimation and inference results you get from statsmodels (standard
errors, p-values, confidence intervals, information criteria, diagnostic tests),
in pure Rust, with numbers that match statsmodels.

Status: early. Only OLS is implemented.

## Example

```rust
use nalgebra::{DMatrix, DVector};
use statsmodels_rs::{regression::Ols, tools::add_constant};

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

## Roadmap

| Phase | statsmodels module | Scope |
|---|---|---|
| 0 (done) | `regression.linear_model.OLS` | params, bse, t/p values, conf_int, R2, F, llf, AIC/BIC |
| 1 | `regression` | WLS, GLS, robust covariance (HC0-HC3, HAC), `summary()` text |
| 2 | `stats` | Breusch-Pagan, White, Durbin-Watson, Jarque-Bera, VIF, t-tests, ANOVA |
| 3 | `genmod`, `discrete` | GLM (IRLS; Gaussian/Binomial/Poisson/Gamma), Logit, Probit |
| 4 | `tsa` | ACF/PACF, ADF/KPSS, AR, ARIMA |
| 5 | formula, bindings | R-style formulas, Polars DataFrame input |

## Prior art

Checked on crates.io on 2026-12-17:

- [linregress](https://crates.io/crates/linregress): OLS with basic statistics only.
- [anofox-regression](https://crates.io/crates/anofox-regression): regression estimators with inference; the closest project.
- [statrs](https://crates.io/crates/statrs): probability distributions (used here).
- [augurs](https://crates.io/crates/augurs): time series forecasting (Grafana).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
