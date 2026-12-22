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
| `statsmodels.formula.api` formulas (patsy) | `formula` |
| `t_test`, `f_test`, `wald_test` (matrix form `R`, `(R, q)`; `cov_p`, `invcov`, `df_constraints`) on OLS, WLS, GLS, GLM, Logit and Probit results | `RegressionResults`, `GlmResults` and `BinaryResults` methods, `stats::contrast` |
| `multipletests`: bonferroni, sidak, holm-sidak, holm, simes-hochberg, hommel, fdr_bh, fdr_by | `stats::multitest::multipletests` |

## Planned

| # | statsmodels | Issue | Notes |
|---|---|---|---|
| 1 | (extension) `t_test`, `f_test`, `wald_test`: constraint strings and dictionaries | [#75](https://github.com/kzcat/ferrometrics/issues/75) | extends a Done row, not counted |
| 2 | (extension) `wald_test`, `f_test`: restriction matrix with dependent rows (lowered `df_num`) | [#76](https://github.com/kzcat/ferrometrics/issues/76) | extends a Done row, not counted |
| 3 | (extension) `wald_test_terms`, `t_test_pairwise` | [#77](https://github.com/kzcat/ferrometrics/issues/77) | extends a Done row, not counted; `hard` |
| 4 | (extension) `multipletests`: `fdr_tsbh`, `fdr_tsbky`, `fdr_gbs` | [#63](https://github.com/kzcat/ferrometrics/issues/63) | extends a Done row, not counted |
| 5 | `seasonal_decompose` | | |
| 6 | `lowess` | | |
| 7 | `het_arch`, `linear_reset` | | |
| 8 | `BinaryResults.get_margeff` | | marginal effects of Logit and Probit |
| 9 | `cov_type="cluster"` | | cluster-robust covariance |
| 10 | (speed) OLS with many columns | [#20](https://github.com/kzcat/ferrometrics/issues/20) | not a statsmodels function |
| 11 | `grangercausalitytests` | | |
| 12 | `coint` | | |
| 13 | `ccf` | | |
| 14 | `Poisson`, `NegativeBinomial` (discrete) | | maximum likelihood, `alpha` estimated |
| 15 | `RollingOLS` | | |
| 16 | `linear_rainbow`, `normal_ad`, `lilliefors` | | |
| 17 | `DescrStatsW` | | |
| 18 | `TTestIndPower` and the other power classes | | |
| 19 | `Table2x2`, `mcnemar` | | |
| 20 | `RegressionResults.compare_lr_test` | | |
| 21 | `RLM` | [#27](https://github.com/kzcat/ferrometrics/issues/27) | epic |
| 22 | `QuantReg` | [#28](https://github.com/kzcat/ferrometrics/issues/28) | epic |
| 23 | `ExponentialSmoothing`, `ETSModel` | [#29](https://github.com/kzcat/ferrometrics/issues/29) | epic |
| 24 | `STL` | | |
| 25 | `VAR` | [#30](https://github.com/kzcat/ferrometrics/issues/30) | epic |
| 26 | `MNLogit` | | |
| 27 | `OrderedModel` | | |
| 28 | `GEE` | | |
| 29 | `MixedLM` | [#31](https://github.com/kzcat/ferrometrics/issues/31) | epic |
| 30 | `SurvfuncRight` | | Kaplan-Meier |
| 31 | `PHReg` | | Cox proportional hazards |
| 32 | `UnobservedComponents` | | |
| 33 | `GLSAR`, `RecursiveLS` | | |
| 34 | `arma_order_select_ic`, `zivot_andrews` | | |
| 35 | `bkfilter`, `cffilter` | | |
| 36 | `KDEUnivariate` | | |
| 37 | spline terms `bs()`, `cr()` in formulas | | |
| 38 | `het_goldfeldquandt` | [#23](https://github.com/kzcat/ferrometrics/issues/23) | good first issue, left for contributors |
| 39 | `acorr_breusch_godfrey` | [#24](https://github.com/kzcat/ferrometrics/issues/24) | good first issue, left for contributors |
| 40 | `OLSInfluence` | [#25](https://github.com/kzcat/ferrometrics/issues/25) | good first issue, left for contributors |
| 41 | `RegressionResults.get_prediction` | [#26](https://github.com/kzcat/ferrometrics/issues/26) | good first issue, left for contributors |

## Decisions waiting for the maintainer

- Unify the two `CovType` types before 1.0, a breaking change:
  [#19](https://github.com/kzcat/ferrometrics/issues/19).

## Not planned

Plotting (`statsmodels.graphics`), dataset loaders, LaTeX and HTML summaries,
multiple imputation, and panel models for now.
