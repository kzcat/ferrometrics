# Roadmap

ferrometrics ports statsmodels one function at a time. A row moves to Done only
when its results are checked against statsmodels 0.14.6 in the parity tests (see
[CONTRIBUTING.md](CONTRIBUTING.md)).

The Planned table is the order in which work is picked up. Bugs come first, and
issues labeled `priority:high` come before this order. Within the table, small and
widely used functions come before large models, and a row comes after the rows it
builds on. Rows without an issue get one when they come close to the top. Each row
is one pull request or, for a row whose issue is labeled `epic`, several.

Coverage: 30 of 66 tracked statsmodels functions and models (45%). Coverage counts
the Done rows against the Done rows plus the Planned rows that name a statsmodels
function.

## Done

| statsmodels | ferrometrics |
|---|---|
| `OLS` | `regression::Ols` |
| `WLS` | `regression::Wls` |
| `GLS` | `regression::Gls` |
| robust covariance, `cov_type` HC0-HC3 and HAC | `regression::CovType`, `genmod::CovType` |
| `RegressionResults.summary` | `summary()` |
| `GLM`: 7 families, 13 links, offset, exposure, weights, scale | `genmod::Glm` |
| `Logit` | `discrete::Logit` |
| `Probit` | `discrete::Probit` |
| `het_breuschpagan` | `stats::diagnostic::het_breuschpagan` |
| `het_white` | `stats::diagnostic::het_white` |
| `durbin_watson` | `stats::stattools::durbin_watson` |
| `jarque_bera` | `stats::stattools::jarque_bera` |
| `omni_normtest` | `stats::stattools::omni_normtest` |
| `variance_inflation_factor` | `stats::outliers_influence::variance_inflation_factor` |
| `ttest_ind` | `stats::weightstats::ttest_ind` |
| `ztest` | `stats::weightstats::ztest` |
| `proportion_confint`, `proportions_ztest` | `stats::proportion::proportion_confint`, `stats::proportion::proportions_ztest` |
| `anova_lm`: types I-III, robust, nested models | `stats::anova` |
| `acf` | `tsa::acf` |
| `pacf` | `tsa::pacf` |
| `adfuller` | `tsa::adfuller` |
| `kpss` | `tsa::kpss` |
| `acorr_ljungbox` | `tsa::acorr_ljungbox` |
| `hpfilter` | `tsa::hpfilter` |
| `AutoReg` | `tsa::AutoReg` |
| `ARIMA` | `tsa::Arima` |
| `SARIMAX` | `tsa::Sarimax` |
| `statsmodels.formula.api` formulas (patsy), `patsy.build_design_matrices` for new observations | `formula`, `formula::build_design_matrices` |
| `t_test`, `f_test`, `wald_test` (matrix form `R`, `(R, q)`; `cov_p`, `invcov`, `df_constraints`) on OLS, WLS, GLS, GLM, Logit and Probit results | `RegressionResults`, `GlmResults` and `BinaryResults` methods, `stats::contrast` |
| `multipletests`: bonferroni, sidak, holm-sidak, holm, simes-hochberg, hommel, fdr_bh, fdr_by, fdr_tsbh and fdr_tsbky (with `maxiter`), fdr_gbs | `stats::multitest::multipletests` |

## Planned

| # | statsmodels | Issue | Notes |
|---|---|---|---|
| 1 | (extension) `t_test`, `f_test`, `wald_test`: constraint strings and dictionaries | [#75](https://github.com/kzcat/ferrometrics/issues/75) | extends a Done row, not counted |
| 2 | (extension) `wald_test`, `f_test`: restriction matrix with dependent rows (lowered `df_num`) | [#76](https://github.com/kzcat/ferrometrics/issues/76) | extends a Done row, not counted |
| 3 | (extension) `wald_test_terms`, `t_test_pairwise` | [#77](https://github.com/kzcat/ferrometrics/issues/77) | extends a Done row, not counted; `hard` |
| 4 | `seasonal_decompose` | | |
| 5 | `lowess` | | |
| 6 | `het_arch`, `linear_reset` | | |
| 7 | `BinaryResults.get_margeff` | | marginal effects of Logit and Probit |
| 8 | `cov_type="cluster"` | | cluster-robust covariance |
| 9 | (speed) OLS with many columns | [#20](https://github.com/kzcat/ferrometrics/issues/20) | not a statsmodels function |
| 10 | `grangercausalitytests` | | |
| 11 | `coint` | | |
| 12 | `ccf` | | |
| 13 | `Poisson`, `NegativeBinomial` (discrete) | | maximum likelihood, `alpha` estimated |
| 14 | `RollingOLS` | | |
| 15 | `linear_rainbow`, `normal_ad`, `lilliefors` | | |
| 16 | `DescrStatsW` | | |
| 17 | `TTestIndPower` and the other power classes | | |
| 18 | `Table2x2`, `mcnemar` | | |
| 19 | `RegressionResults.compare_lr_test` | | |
| 20 | `RLM` | [#27](https://github.com/kzcat/ferrometrics/issues/27) | epic |
| 21 | `QuantReg` | [#28](https://github.com/kzcat/ferrometrics/issues/28) | epic |
| 22 | `ExponentialSmoothing`, `ETSModel` | [#29](https://github.com/kzcat/ferrometrics/issues/29) | epic |
| 23 | `STL` | | |
| 24 | `VAR` | [#30](https://github.com/kzcat/ferrometrics/issues/30) | epic |
| 25 | `MNLogit` | | |
| 26 | `OrderedModel` | | |
| 27 | `GEE` | | |
| 28 | `MixedLM` | [#31](https://github.com/kzcat/ferrometrics/issues/31) | epic |
| 29 | `SurvfuncRight` | | Kaplan-Meier |
| 30 | `PHReg` | | Cox proportional hazards |
| 31 | `UnobservedComponents` | | |
| 32 | `GLSAR`, `RecursiveLS` | | |
| 33 | `arma_order_select_ic`, `zivot_andrews` | | |
| 34 | `bkfilter`, `cffilter` | | |
| 35 | `KDEUnivariate` | | |
| 36 | spline terms `bs()`, `cr()` in formulas | | |
| 37 | `het_goldfeldquandt` | [#23](https://github.com/kzcat/ferrometrics/issues/23) | good first issue, left for contributors |
| 38 | `acorr_breusch_godfrey` | [#24](https://github.com/kzcat/ferrometrics/issues/24) | good first issue, left for contributors |
| 39 | `OLSInfluence` | [#25](https://github.com/kzcat/ferrometrics/issues/25) | good first issue, left for contributors |
| 40 | `RegressionResults.get_prediction` | [#26](https://github.com/kzcat/ferrometrics/issues/26) | good first issue, left for contributors |

## Decisions waiting for the maintainer

- Unify the two `CovType` types before 1.0, a breaking change:
  [#19](https://github.com/kzcat/ferrometrics/issues/19).

## Not planned

Plotting (`statsmodels.graphics`), dataset loaders, LaTeX and HTML summaries,
multiple imputation, and panel models for now.
