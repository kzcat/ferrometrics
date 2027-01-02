# Differential testing against statsmodels

Randomized comparison of ferrometrics with Python statsmodels, to find bugs in input regions that
the hand-picked parity fixtures (`tests/fixtures`, `tests/parity_*.rs`) do not reach: tiny samples,
column scales from 1e-6 to 1e6, exact and near collinearity, implicit constants, heavy tails,
outliers, weights over many orders of magnitude, separation, short or constant series, and so on.

It runs nightly in CI (`.github/workflows/differential.yml`) and never in pull request checks:
`cargo test` returns immediately unless `FERROMETRICS_DIFF_DIR` is set.

## Run it

```sh
# 1. generate inputs + statsmodels results (uv installs statsmodels 0.14.*); not committed
uv run tools/differential/gen.py --seed 1 --cases 500 --out /tmp/diff
#    one model family:   --models ols,glm      list them:   --list
# 2. compare
FERROMETRICS_DIFF_DIR=/tmp/diff cargo test --release --test differential -- --nocapture
```

The console shows a summary table and the first `FERROMETRICS_DIFF_MAX_PRINT` (15) failures per
model; every failure is in `$FERROMETRICS_DIFF_REPORT` (default `<dir>/report.txt`). The test fails
if there is any failure. Each failure prints a reproducer:

```sh
uv run tools/differential/gen.py --seed 1 --models glm --only-index 922 --out /tmp/diff-repro
```

A case is a pure function of `(seed, model, index)`. Set `FERROMETRICS_DIFF_VERBOSE=1` to print
every field (Rust and statsmodels) of a failing case.

Generation cost: the ARIMA/SARIMAX models fit each series twice in statsmodels (about 1 s per case);
the other models take milliseconds. The Rust side takes seconds.

## Layout

| Path | Role |
|---|---|
| `tools/differential/gen.py` | driver, `uv` script (`statsmodels==0.14.*`) |
| `tools/differential/common.py` | JSONL format, random designs, conditioning |
| `tools/differential/models/<area>.py` | generators: `MODELS = {name: builder(rng, index)}` |
| `tools/differential/mpref.py` | 60-digit mpmath reference for linear regressions: `params`, `bse`, `cov_params` (triage only) |
| `tools/differential/cov_noise_ref.py` | error of every `cov_params` entry of statsmodels and ferrometrics against that reference, in units of `sqrt(c_ii * c_jj)`, with the output of the `cov_params_probe` test (measurement only; findings (aa)) |
| `tools/differential/lowess_mpref.py` | 50-digit mpmath port of the Cython `_lowess` of statsmodels, next to statsmodels' result in the stable and in numpy's order (triage only; findings (v)) |
| `tools/differential/tweedie_llf_ref.py` | 50-digit mpmath check of statsmodels' Tweedie log-likelihood series and of `meta.wright_bessel_llf_error` (triage only) |
| `tools/differential/het_ess_ref.py`, `het_ess_stress.py` | 60-digit reference of `lm` and `fvalue` of the Breusch-Pagan, White and ARCH tests and cases with a tiny auxiliary R-squared, for the factors of findings (t) (measurement only) |
| `tools/differential/kalman_mpref.py` | 100-digit Kalman filter of SARIMAX without trend, exactly initialized (triage and test reference) |
| `tools/differential/kalman_ssm_mpref.py` | 100-digit Kalman filter of statsmodels' own ARIMA/SARIMAX matrices and default (approximate diffuse) initialization, any trend, exog and missing values, against the generator's `diffuse_init_*` measurement (triage only) |
| `tools/differential/findings/` | triage log of what the harness found |
| `tests/differential.rs`, `tests/differential/<area>.rs` | Rust side: one handler per model |

Models: `ols wls gls` (nonrobust, HC0-HC3, HAC; an off-diagonal `cov_params` entry of a robust covariance at condition below 1e3 is compared no tighter than a measured multiple of `eps * meta.resid_amp * cond` times `sqrt(c_ii * c_jj)`, findings (aa)), `ols_cluster wls_cluster gls_cluster` (one-way and two-way cluster covariance with `use_correction`, `df_correction` and `use_t`; an input with fewer than 2 clusters is a documented divergence; findings (y)), `glm` (all families and links, offset, exposure,
freq/var weights, scale options, HC/HAC), `logit probit`, `durbin_watson jarque_bera omni_normtest
ttest_ind ztest het_breuschpagan het_white het_arch linear_reset vif anova` (types 1-3, robust; each case also runs `anova_lm_results` on the formula fit against the same table) `multipletests` (all methods, aliases, `maxiter`, `is_sorted`, `returnsorted`), `constraint` (patsy `linear_constraint`: random and corrupted strings, lists, dictionaries and tuples; `R`, `q` and whether it fails), `acf pacf adfuller kpss
ljungbox autoreg hpfilter seasonal_decompose arima sarimax`, `formula` (patsy design matrices and OLS through the formula API), `formula_reuse` (a design fitted on one random frame and applied to another, `patsy.build_design_matrices`), `formula_terms` (term names and column slices of random formulas, `wald_test_terms` with `skip_single` and `combine_terms`, and `t_test_pairwise` with the corrections whose p-values are continuous). `lowess` (random smooth data with ties, outliers and non-finite values; `frac`, `it`, `delta`, `xvals`, `is_sorted`, `missing`, `return_sorted`; a case whose result depends on numpy's unspecified order of equal `exog`, or on the rounding noise of a local fit with a weighted variance of `exog` near zero, is `meta.gray`; a case whose fits only move by that noise below 1e-9 carries `meta.lowess_noise`, an absolute floor as a fraction of the largest |fit|).

## Case format and verdicts

One JSON object per line, one file per model (see the docstring of `common.py`). All floats are
strings (`repr`), because serde_json does not parse decimals exactly and exact collinearity must
survive the round trip. `expected` is a flat dict of statsmodels results; `sm_error` is set when
statsmodels raised.

| Outcome | Verdict |
|---|---|
| statsmodels ok, all fields equal within tolerance | pass |
| statsmodels ok, Rust `Err` | failure (`rustErr`), unless `divergence` marks a documented rejection |
| statsmodels raised, Rust `Err` or finite `Ok` | pass |
| statsmodels raised, Rust `Ok` with NaN/inf | failure |
| statsmodels NaN/inf in a field | Rust must give the same NaN/inf, or `Err` |
| Rust panics | failure |
| `meta.gray` (rank / convergence cut-off, rounding-noise result) | printed, not failing |

Tolerances follow the parity tests (relative 1e-7, `TOL`). Condition-number dependent loosening is
in `tests/differential/common.rs` (`cond_tol`, `cond2_tol`), each with the measurement that
justifies it; a tolerance above 5% is not applied: the field is skipped and the case counted as
"field skipped" in the summary. Iterative estimators (IRLS, Newton, MLE) say why they are looser
next to their constants. Never loosen one without a cause.
The Breusch-Pagan and ARCH tests compare `lm`, `fvalue` and their p-values no tighter than a measured
multiple of `eps * tss / ess` (the cancellation in `ess = tss - ssr` at a tiny auxiliary R-squared, findings (t)).

## Adding a model

1. `tools/differential/models/<area>.py`: add a builder to `MODELS`; use `common.run_sm`,
   `collect_fields`, `design_info`, `make_design`. Mark ill-posed draws `meta.gray` (and say why).
2. `tests/differential/<area>.rs`: a `fn(&Case) -> Result<Out, Error>` and an entry in `HANDLERS`.
3. When a failure is a real bug: fix it, add a fixture module `tools/fixtures/<area>_diff_*.py`
   and a `tests/parity_*_diff_*.rs` that fails without the fix (see the findings log).
