# ferrometrics

[![crates.io](https://img.shields.io/crates/v/ferrometrics.svg)](https://crates.io/crates/ferrometrics)
[![docs.rs](https://docs.rs/ferrometrics/badge.svg)](https://docs.rs/ferrometrics)
[![CI](https://github.com/kzcat/ferrometrics/actions/workflows/ci.yml/badge.svg)](https://github.com/kzcat/ferrometrics/actions/workflows/ci.yml)

Statistical models for Rust whose results match Python's
[statsmodels](https://www.statsmodels.org/): estimates, standard errors,
p-values, confidence intervals, information criteria and diagnostic tests,
in pure Rust with no `unsafe`.

> **Status: experimental (0.1).** The API will change before 1.0. Results are
> checked against statsmodels 0.14.6 (see [How correctness is checked](#how-correctness-is-checked)),
> but this is a young, single-maintainer project: verify results that matter.
>
> ferrometrics is an independent project, not affiliated with or endorsed by
> statsmodels, patsy or SciPy.

## Example

```rust
use ferrometrics::nalgebra::{DMatrix, DVector};
use ferrometrics::{regression::Ols, tools::add_constant};

let x = DMatrix::from_column_slice(5, 1, &[1.0, 2.0, 3.0, 4.0, 5.0]);
let y = DVector::from_vec(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
let res = Ols::new(y, add_constant(&x))?.fit()?;
println!("{}", res.summary());
```

With a formula, like `statsmodels.formula.api`:

```rust
use ferrometrics::formula::{self, Column, DataFrame};

let df = DataFrame::from_columns([
    ("y", Column::float([1.2, 2.3, 2.9, 4.1, 5.2, 5.8])),
    ("x", Column::float([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
    ("g", Column::categorical(["a", "b", "a", "b", "a", "b"])),
])?;
let res = formula::ols("y ~ x + g", &df)?.fit()?;
println!("{:?} {}", res.exog_names, res.params); // ["Intercept", "g[T.b]", "x"]
```

See [docs.rs](https://docs.rs/ferrometrics) for a guide and runnable examples
for every model.

## What is implemented

| statsmodels | ferrometrics |
|---|---|
| `regression` | OLS, WLS, GLS; robust covariance HC0-HC3 and HAC; `summary()` |
| `genmod` | GLM by IRLS: Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial, Tweedie; 13 links; offset, exposure, frequency and variance weights; scale options; HC/HAC covariance |
| `discrete` | Logit, Probit (Newton), with perfect-separation flag |
| `stats` | Breusch-Pagan, White, Durbin-Watson, Jarque-Bera, omnibus, VIF, `ttest_ind`, `ztest`, ANOVA types I-III (also robust) and nested-model comparison |
| `tsa` | `acf`, `pacf`, `adfuller`, `kpss`, Ljung-Box, AutoReg, ARIMA and SARIMAX (state space, exog, missing values, forecasts) |
| `formula.api` (patsy) | formulas with interactions, `C()` with Treatment/Sum/Helmert/Poly/Diff contrasts, `center`, `standardize`, `np.log` etc.; optional Polars input |

Not implemented yet, among others: prediction intervals for linear models
(`get_prediction`), influence measures, mixed models, panel models, VAR,
exponential smoothing, quantile regression, robust (M-estimator) regression.

## How correctness is checked

- **Parity tests.** For every feature, `tools/fixtures/*.py` runs statsmodels
  on fixed datasets and stores the results in `tests/fixtures/`; `tests/parity_*.rs`
  compares at a relative tolerance of 1e-7 (1e-8 for most iterative
  estimators). Every looser tolerance is justified next to its constant.
- **Randomized differential testing.** `tools/differential/` generates random
  inputs (tiny samples, extreme scales, collinearity, weights, separation,
  short series, random formulas) and compares ferrometrics with statsmodels.
  It has found and fixed 6 bugs that the parity tests had missed
  ([findings](tools/differential/findings/README.md)), and runs nightly in CI.
  Not every case is a strict comparison: on ill-posed inputs (near separation,
  collinearity at the rank cut-off, likelihood ridges, AR roots at the unit
  circle) the two libraries legitimately differ, and these "gray" cases are
  reported but do not fail. Their share is large for some models: in the
  0.1.1 release run (400 cases for each of 24 functions, seeds 20261219 and
  20261220, no mismatch; numbers for the first seed) it was 55% for Probit, 38% for Logit, 30% for the White test and
  22% for GLM, and below 10% elsewhere.
- **Pinned reference environment.** statsmodels results depend on numpy and
  SciPy, so the generators pin Python 3.11, statsmodels 0.14.6, numpy 2.4.6,
  SciPy 1.17.1, pandas 3.1.2 and patsy 1.0.3 (with `uv` lock files), and every
  fixture records the versions that produced it.
- **No panics, no silent NaN.** Invalid input (empty data, mismatched shapes,
  `alpha` outside (0, 1), non-positive variances or weights, degenerate fits)
  returns `Err` instead of panicking or returning NaN statistics; `tests/edge_*.rs`
  checks this.

Where ferrometrics deliberately differs from statsmodels (for example it
rejects zero WLS weights, for which statsmodels returns `llf = -inf`), the doc
comment of the item says so. Known open points are tracked as
[issues](https://github.com/kzcat/ferrometrics/issues), for example ARIMA
fits that can stop at a lower local maximum on short series
([#18](https://github.com/kzcat/ferrometrics/issues/18)) and slow OLS with
many columns ([#20](https://github.com/kzcat/ferrometrics/issues/20)).

## Requirements

- Rust 1.90 or newer for the default features. The optional `polars` feature
  follows the MSRV of polars.
- Matrices are [nalgebra](https://nalgebra.org) 0.35 `DMatrix<f64>` /
  `DVector<f64>`, re-exported as `ferrometrics::nalgebra`.
- Feature `polars`: accept `polars::prelude::DataFrame` in the formula API.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: [SECURITY.md](SECURITY.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Parts of the code are translations of statsmodels and SciPy (BSD-3-Clause)
and patsy (BSD-2-Clause); those parts stay under their licenses, whose notices
are in [NOTICE](NOTICE). The SPDX expression of the crate is therefore
`(MIT OR Apache-2.0) AND BSD-3-Clause AND BSD-2-Clause`.
