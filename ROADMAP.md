# Roadmap

ferrometrics ports statsmodels one function at a time. A row moves to Done only
when its results are checked against statsmodels 0.14.6 in the parity tests (see
[CONTRIBUTING.md](CONTRIBUTING.md)).

The Planned table is the order in which work is picked up. Bugs come first, and
issues labeled `priority:high` come before this order. Within the table, small and
widely used functions come before large models, and a row comes after the rows it
builds on. Rows without an issue get one when they come close to the top. Each row
is one pull request or, for a row whose issue is labeled `epic`, several.

Coverage: 34 of 66 tracked statsmodels functions and models (52%). Coverage counts
the Done rows against the Done rows plus the Planned rows that name a statsmodels
function.

## Done

| statsmodels | ferrometrics |
|---|---|
| `OLS` | `regression::Ols` |
| `WLS` | `regression::Wls` |
| `GLS` | `regression::Gls` |
| robust covariance, `cov_type` HC0-HC3 and HAC | `regression::CovType`, `genmod::CovType` |
| `cov_type="cluster"` of OLS, WLS and GLS: one-way and two-way clustering, `use_correction`, `df_correction` | `regression::CovType::Cluster`, `regression::ClusterOptions`, `fit_cluster`, `RegressionResults::get_robustcov_results_cluster` |
| `RegressionResults.summary` | `summary()` |
| `GLM`: 7 families, 13 links, offset, exposure, weights, scale | `genmod::Glm` |
| `Logit` | `discrete::Logit` |
| `Probit` | `discrete::Probit` |
| `het_breuschpagan` | `stats::diagnostic::het_breuschpagan` |
| `het_white` | `stats::diagnostic::het_white` |
| `het_arch`, `linear_reset` (`test_type` fitted and exog; `princomp` is not implemented) | `stats::diagnostic::het_arch`, `stats::diagnostic::linear_reset` |
| `durbin_watson` | `stats::stattools::durbin_watson` |
| `jarque_bera` | `stats::stattools::jarque_bera` |
| `omni_normtest` | `stats::stattools::omni_normtest` |
| `variance_inflation_factor` | `stats::outliers_influence::variance_inflation_factor` |
| `ttest_ind` | `stats::weightstats::ttest_ind` |
| `ztest` | `stats::weightstats::ztest` |
| `proportion_confint`, `proportions_ztest` | `stats::proportion::proportion_confint`, `stats::proportion::proportions_ztest` |
| `anova_lm`: types I-III, robust, nested models; the terms of a formula model read from its design (`anova_lm(res, typ=...)`) | `stats::anova` (`anova_lm_results`, `anova_terms`) |
| `acf` | `tsa::acf` |
| `pacf` | `tsa::pacf` |
| `adfuller` | `tsa::adfuller` |
| `kpss` | `tsa::kpss` |
| `acorr_ljungbox` | `tsa::acorr_ljungbox` |
| `hpfilter` | `tsa::hpfilter` |
| `seasonal_decompose`: additive and multiplicative, default and user filter, `two_sided`, `extrapolate_trend` (integer and `"freq"`) | `tsa::seasonal_decompose` |
| `AutoReg` | `tsa::AutoReg` |
| `ARIMA` | `tsa::Arima` |
| `SARIMAX` | `tsa::Sarimax` |
| `statsmodels.formula.api` formulas (patsy), `patsy.build_design_matrices` for new observations | `formula`, `formula::build_design_matrices` |
| `t_test`, `f_test`, `wald_test` (matrix form `R`, `(R, q)`, constraint strings, dictionaries and lists as patsy parses them; `cov_p`, `invcov`, `df_constraints`; dependent rows lower `df_num`) on OLS, WLS, GLS, GLM, Logit and Probit results; `wald_test_terms` (`skip_single`, `combine_terms`, `extra_constraints`) and `t_test_pairwise` (every `multipletests` method, `factor_labels`) on formula models | `RegressionResults`, `GlmResults` and `BinaryResults` methods (`t_test_constraint`, `f_test_constraint`, `wald_test_constraint`, `linear_constraint`, `wald_test_terms`, `t_test_pairwise`), `stats::contrast` (`linear_constraint`) |
| `multipletests`: bonferroni, sidak, holm-sidak, holm, simes-hochberg, hommel, fdr_bh, fdr_by, fdr_tsbh and fdr_tsbky (with `maxiter`), fdr_gbs | `stats::multitest::multipletests` |
| `lowess`: `frac`, `it`, `delta`, `xvals`, `is_sorted`, `missing`, `return_sorted` | `nonparametric::lowess` |

## Planned

| # | statsmodels | Issue | Notes |
|---|---|---|---|
| 1 | `BinaryResults.get_margeff` | [#137](https://github.com/kzcat/ferrometrics/issues/137) | marginal effects of Logit and Probit |
| 2 | `grangercausalitytests` | [#139](https://github.com/kzcat/ferrometrics/issues/139) | |
| 3 | `coint` | | |
| 4 | `ccf` | | |
| 5 | `Poisson`, `NegativeBinomial` (discrete) | | maximum likelihood, `alpha` estimated |
| 6 | `RollingOLS` | | |
| 7 | `linear_rainbow`, `normal_ad`, `lilliefors` | | |
| 8 | `DescrStatsW` | | |
| 9 | `TTestIndPower` and the other power classes | | |
| 10 | `Table2x2`, `mcnemar` | | |
| 11 | `RegressionResults.compare_lr_test` | | |
| 12 | `RLM` | [#27](https://github.com/kzcat/ferrometrics/issues/27) | epic |
| 13 | `QuantReg` | [#28](https://github.com/kzcat/ferrometrics/issues/28) | epic |
| 14 | `ExponentialSmoothing`, `ETSModel` | [#29](https://github.com/kzcat/ferrometrics/issues/29) | epic |
| 15 | `STL` | | |
| 16 | `VAR` | [#30](https://github.com/kzcat/ferrometrics/issues/30) | epic |
| 17 | `MNLogit` | | |
| 18 | `OrderedModel` | | |
| 19 | `GEE` | | |
| 20 | `MixedLM` | [#31](https://github.com/kzcat/ferrometrics/issues/31) | epic |
| 21 | `SurvfuncRight` | | Kaplan-Meier |
| 22 | `PHReg` | | Cox proportional hazards |
| 23 | `UnobservedComponents` | | |
| 24 | `GLSAR`, `RecursiveLS` | | |
| 25 | `arma_order_select_ic`, `zivot_andrews` | | |
| 26 | `bkfilter`, `cffilter` | | |
| 27 | `KDEUnivariate` | | |
| 28 | spline terms `bs()`, `cr()` in formulas | | |
| 29 | `het_goldfeldquandt` | [#23](https://github.com/kzcat/ferrometrics/issues/23) | good first issue, left for contributors |
| 30 | `acorr_breusch_godfrey` | [#24](https://github.com/kzcat/ferrometrics/issues/24) | good first issue, left for contributors |
| 31 | `OLSInfluence` | [#25](https://github.com/kzcat/ferrometrics/issues/25) | good first issue, left for contributors |
| 32 | `RegressionResults.get_prediction` | [#26](https://github.com/kzcat/ferrometrics/issues/26) | good first issue, left for contributors |

## Decisions waiting for the maintainer

- Unify the two `CovType` types before 1.0, a breaking change:
  [#19](https://github.com/kzcat/ferrometrics/issues/19).

## Not planned

Plotting (`statsmodels.graphics`), dataset loaders, LaTeX and HTML summaries,
multiple imputation, and panel models for now.
