# ferrometrics

[![crates.io](https://img.shields.io/crates/v/ferrometrics.svg)](https://crates.io/crates/ferrometrics)
[![docs.rs](https://docs.rs/ferrometrics/badge.svg)](https://docs.rs/ferrometrics)
[![CI](https://github.com/kzcat/ferrometrics/actions/workflows/ci.yml/badge.svg)](https://github.com/kzcat/ferrometrics/actions/workflows/ci.yml)

**statsmodels' numbers, in pure Rust.** Fit the same linear models, GLMs,
logit/probit, ANOVA, diagnostic tests and ARIMA/SARIMAX models as Python's
[statsmodels](https://www.statsmodels.org/) and get the same estimates,
standard errors, p-values and confidence intervals, without Python: in a Rust
service, a CLI, a single static binary or WebAssembly. No BLAS, no `unsafe`.

Try it in your browser: the [demo page](https://kzcat.github.io/ferrometrics/)
fits OLS, GLM, logit and ARIMA models with ferrometrics compiled to WebAssembly,
then fits the same model with statsmodels (in Pyodide) and compares every number.

## Example

The classic Longley regression, read from a CSV file with an R-style formula
([`examples/ols_longley.rs`](examples/ols_longley.rs), run it with
`cargo run --example ols_longley`):

```rust
use ferrometrics::formula::{self, Column, DataFrame};

let df = DataFrame::from_columns(
    read_csv("examples/data/longley.csv")?          // (name, Vec<f64>) pairs
        .into_iter()
        .map(|(name, values)| (name, Column::float(values))),
)?;
let res = formula::ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", &df)?.fit()?;
println!("{}", res.summary());
```

ferrometrics:

```text
                  coef     std err           t       P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------
Intercept  -3.4823e+06  8.9042e+05      -3.911       0.004 -5.4965e+06 -1.4680e+06
GNPDEFL         15.062      84.915       0.177       0.863     -177.03      207.15
GNP          -0.035819    0.033491      -1.070       0.313    -0.11158    0.039943
UNEMP          -2.0202     0.48840      -4.136       0.003     -3.1251    -0.91539
ARMED          -1.0332     0.21427      -4.822       0.001     -1.5179    -0.54851
POP          -0.051104     0.22607      -0.226       0.826    -0.56252     0.46031
YEAR            1829.2      455.48       4.016       0.003      798.79      2859.5
```

statsmodels 0.14.6, `smf.ols(...).fit().summary()` on the same data:

```text
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept  -3.482e+06    8.9e+05     -3.911      0.004    -5.5e+06   -1.47e+06
GNPDEFL       15.0619     84.915      0.177      0.863    -177.029     207.153
GNP           -0.0358      0.033     -1.070      0.313      -0.112       0.040
UNEMP         -2.0202      0.488     -4.136      0.003      -3.125      -0.915
ARMED         -1.0332      0.214     -4.822      0.001      -1.518      -0.549
POP           -0.0511      0.226     -0.226      0.826      -0.563       0.460
YEAR        1829.1515    455.478      4.016      0.003     798.788    2859.515
```

The full outputs, with R-squared, F statistic, log-likelihood, AIC/BIC and the
residual diagnostics, are in the example and in
[`examples/data/longley_statsmodels_summary.txt`](examples/data/longley_statsmodels_summary.txt).
The Longley design has a condition number of 4.9e9, a standard test of numerical
accuracy. Every number is also available as a field (`res.params`, `res.bse`,
`res.pvalues`, ...).

More examples: [`arima_forecast`](examples/arima_forecast.rs) (ARIMA on US
inflation with forecast intervals), and runnable examples for every model on
[docs.rs](https://docs.rs/ferrometrics).

## When to use it

- You run a model inside a Rust program and want results that anyone can check
  against statsmodels.
- You port an analysis from Python to Rust and need the numbers to stay the same.
- You cannot ship Python: a static binary, a small container, the browser.

Speed is not the selling point: ferrometrics favours accuracy (a Jacobi SVD for
every least-squares fit) and has not been benchmarked against statsmodels.

> **Status: experimental (0.1).** The API will change before 1.0. Results are
> checked against statsmodels 0.14.6 (see [How correctness is checked](#how-correctness-is-checked)),
> but this is a young, single-maintainer project: verify results that matter.
>
> ferrometrics is an independent project, not affiliated with or endorsed by
> statsmodels, patsy or SciPy.

## Array API

Without formulas, models take [nalgebra](https://nalgebra.org) matrices:

```rust
use ferrometrics::nalgebra::{DMatrix, DVector};
use ferrometrics::{regression::Ols, tools::add_constant};

let x = DMatrix::from_column_slice(5, 1, &[1.0, 2.0, 3.0, 4.0, 5.0]);
let y = DVector::from_vec(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
let res = Ols::new(y, add_constant(&x))?.fit()?;
println!("{} {}", res.params, res.pvalues);
```

## What is implemented

| statsmodels | ferrometrics |
|---|---|
| `regression` | OLS, WLS, GLS; robust covariance HC0-HC3, HAC and cluster (one-way and two-way, `use_correction`, `df_correction`; `fit_cluster`); `summary()`; `t_test`, `f_test`, `wald_test` (matrix form, constraint strings such as `"x1 = x2, x3 = 0"`, dictionaries and lists as patsy parses them, dependent restriction rows; with `cov_p`, `invcov` and `df_constraints`; also on GLM, Logit and Probit results); `wald_test_terms` (one Wald test per formula term, `skip_single`, `combine_terms`, `extra_constraints`) and `t_test_pairwise` (pairwise differences between the levels of a categorical term with `multipletests` corrections) on formula models |
| `genmod` | GLM by IRLS: Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial, Tweedie; 13 links; offset, exposure, frequency and variance weights; scale options; HC/HAC covariance |
| `discrete` | Logit, Probit (Newton), with perfect-separation flag; `t_test`, `f_test`, `wald_test` on the results; marginal effects `get_margeff` (`at`, `method`, `atexog`, `dummy`, `count`, delta-method standard errors, `summary_frame`) |
| `stats` | Breusch-Pagan, White, Engle's ARCH test (`het_arch`), Ramsey's RESET (`linear_reset`: powers of the fitted values or of the regressors, chi-squared or F, nonrobust and HC0-HC3), Durbin-Watson, Jarque-Bera, omnibus, VIF, `ttest_ind`, `ztest`, `multipletests` (Bonferroni, Sidak, Holm, Holm-Sidak, Simes-Hochberg, Hommel, FDR BH and BY, two-stage FDR BH and BKY (with `maxiter`), `fdr_gbs`), `proportion_confint` (normal, Agresti-Coull, Clopper-Pearson, Wilson, Jeffreys, `binom_test`), `proportions_ztest`, ANOVA types I-III (also robust; the terms by hand or read from a formula model with `anova_lm_results`) and nested-model comparison |
| `tsa` | `acf`, `pacf`, `adfuller`, `kpss`, Ljung-Box, `grangercausalitytests` (four tests per lag, integer or list `maxlag`, both OLS fits), `hpfilter`, `seasonal_decompose`, AutoReg, ARIMA and SARIMAX (state space, exog, missing values, forecasts) |
| `nonparametric` | `lowess` (`frac`, `it`, `delta`, `xvals`, `is_sorted`, `missing`, `return_sorted`) |
| `formula.api` (patsy) | formulas with interactions, `C()` with Treatment/Sum/Helmert/Poly/Diff contrasts, `center`, `standardize`, `np.log` etc.; `build_design_matrices` builds the rows of new observations from a fitted design (levels, contrasts and `center`/`standardize` statistics of the fitted data); the models fitted from a formula keep their design (`design_info`, with `term_names` and `term_name_slices`); optional Polars input |

Not implemented yet, each tracked as an issue (contributions welcome, the
[good first issues](https://github.com/kzcat/ferrometrics/labels/good%20first%20issue)
are small and well specified): prediction intervals for linear models
([#26](https://github.com/kzcat/ferrometrics/issues/26)), influence measures
([#25](https://github.com/kzcat/ferrometrics/issues/25)), Goldfeld-Quandt and
Breusch-Godfrey tests ([#23](https://github.com/kzcat/ferrometrics/issues/23),
[#24](https://github.com/kzcat/ferrometrics/issues/24)), robust regression
([#27](https://github.com/kzcat/ferrometrics/issues/27)), quantile regression
([#28](https://github.com/kzcat/ferrometrics/issues/28)), exponential smoothing
([#29](https://github.com/kzcat/ferrometrics/issues/29)), VAR
([#30](https://github.com/kzcat/ferrometrics/issues/30)) and mixed models
([#31](https://github.com/kzcat/ferrometrics/issues/31)). Panel models are not planned yet.
[ROADMAP.md](ROADMAP.md) has the full list and the order of the work.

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
