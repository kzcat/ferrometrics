# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) (0.x: minor versions may break the API).

## [Unreleased]

## [0.1.3] - 2027-01-02

### Added

- `BinaryResults::get_margeff`, statsmodels' `get_margeff(at, method, atexog, dummy, count)` of
  Logit and Probit results (`statsmodels.discrete.discrete_margins`) (#137): the marginal effects
  of the non-constant columns at `MargeffAt` overall, mean, median or zero, as `MargeffMethod`
  dydx, eyex, dyex or eydx, at user values (`AtExog`, a dictionary of columns or an array), with
  binary (`dummy`) and count (`count`) columns as discrete changes; standard errors by the delta
  method, z statistics, p-values, `conf_int` and `summary_frame` in `DiscreteMargins`.
  `BinaryResults::get_margeff_all` returns the effects at each observation (`at='all'`, which has
  no inference in statsmodels). statsmodels differentiates the effects with complex steps; the
  derivative is analytic here and agrees with it to rounding.
- Cluster-robust covariance, statsmodels' `cov_type="cluster"` of OLS, WLS and GLS (#138):
  `CovType::Cluster` (a variant without data, so `CovType` stays `Copy`), `ClusterOptions`
  (`use_correction`, `df_correction`, `use_t`), `RegressionResults::get_robustcov_results_cluster`
  and `get_robustcov_results_cluster_2groups`, and `fit_cluster` and `fit_cluster_2groups` on
  `Ols`, `Wls` and `Gls`, with the group labels passed as a slice of any `Eq + Hash` type. One-way
  clustering is `cov_cluster` and two-way clustering `cov_cluster_2groups`
  (`cov0 + cov1 - cov01`, whose variance can be negative, giving NaN standard errors as in
  statsmodels). With `df_correction` (the default) the new field
  `RegressionResults::df_resid_inference` is the number of clusters minus one (the smaller one of the
  two for two-way), and it is the degrees of freedom of the p-values, `conf_int`, `t_test`,
  `f_test`, `wald_test` and the robust `f_pvalue`, as in statsmodels. Fewer than two clusters,
  groups of the wrong length and `use_correction` with `nobs <= k` are errors. New differential
  models `ols_cluster`, `wls_cluster` and `gls_cluster`.
- `tsa::grangercausalitytests`, statsmodels' `grangercausalitytests`
  (`statsmodels.tsa.stattools`, #139): the four Granger non-causality tests (`ssr_ftest`,
  `ssr_chi2test`, `lrtest`, `params_ftest`) of a two-column series for `maxlag` as an integer
  or a list (`GrangerLags`), with the restricted and the unrestricted OLS fits and the
  restriction matrix of each lag in `GrangerResult`. As in statsmodels the sample of a lag
  starts at row `lag`, a lagged column that is constant over it is an error
  (`InfeasibleTestError`), and so is a perfect fit. `addconst = false` is an error: statsmodels
  0.14.6 raises `NotImplementedError` for it. The `verbose` printing is not ported. New
  differential model `granger`.
- `nonparametric::lowess`, statsmodels' `lowess` (`statsmodels.nonparametric.smoothers_lowess`), with
  the options `LowessOptions` (`frac`, `it`, `delta`, `xvals`, `is_sorted`, `missing`,
  `return_sorted`) (#114). It is a step by step port of the Cython routine `_lowess` and of the
  Python wrapper (tricube weights, the local weighted linear fit, bisquare robustness weights
  from the median absolute residual, `delta` skipping with linear interpolation, evaluation at
  `xvals`), and agrees with statsmodels to 2.2e-16 relative on the fixtures. Equal `exog` values
  are ordered stably; numpy's `argsort` is not stable and its order depends on the CPU, which
  changes the statsmodels result only where a group of ties with different `endog` straddles the
  edge of a window. Input for which statsmodels returns undefined numbers (NaN or infinity with
  `missing="none"`, a negative `it`, `is_sorted` with unsorted data) is an error here; see the
  documentation of `lowess`. New differential model `lowess`.
- `stats::diagnostic::het_arch` (Engle's Lagrange multiplier test for ARCH effects, through
  `acorr_lm` of statsmodels, with `nlags` and `ddof`) and `stats::diagnostic::linear_reset`
  (Ramsey's RESET test: `power` as an integer or a list through `ResetPower`, `test_type` fitted
  or exog through `ResetTestType`, `use_f`, and `cov_type` nonrobust or HC0-HC3), as in
  statsmodels 0.14.6 (#115). `het_arch` returns `HetTestResult`; `linear_reset` takes the
  response and the design of the OLS fit and returns `WaldTestResults`. Not implemented:
  `test_type="princomp"`, `store=True`, and `acorr_lm` itself. `linear_reset` rejects
  `CovType::Hac`, which statsmodels 0.14.6 fails on with a `KeyError`. `het_arch` multiplies the
  residuals by the power of two that puts their largest absolute value in [1, 2) before squaring,
  so its result does not depend on their units (#143). statsmodels squares the raw residuals: from
  residuals of about 1e8 its auxiliary regression loses the constant to the pseudo-inverse cut-off
  and gives a wrong LM and F statistic, negative or positive (#141), and residuals whose squares
  overflow or underflow give NaN. A negative statistic that remains is still an `Err`, as in
  `het_breuschpagan` and `het_white`.
- `tsa::seasonal_decompose` (`statsmodels.tsa.seasonal.seasonal_decompose`, #113): seasonal
  decomposition by moving averages with the additive and multiplicative models, an explicit
  `period`, the default centered filter or a user filter, `two_sided` true and false, and
  `extrapolate_trend` as an integer or `ExtrapolateTrend::Freq`, with the options in
  `SeasonalDecomposeOptions` and the result `DecomposeResult` (`observed`, `seasonal`, `trend`,
  `resid`, `weights`, `nobs`). The trend, and so the residual, is NaN at the ends where
  statsmodels leaves NaN. Pandas index handling, multi-column input and `plot` are not
  implemented. A period below 2, a filter that leaves a phase of the cycle without a trend
  value and an extrapolation from fewer than two trend values are errors here; statsmodels
  accepts them and returns a trivial result, NaN, or zeros.
- `stats::anova::anova_lm_results` and `anova_terms`: the ANOVA table of a model fitted by the
  `formula` functions with the terms read from its design, as statsmodels'
  `anova_lm(res, typ=1|2|3, robust=...)` reads them from `res.model.data.design_info` (#106).
  `anova_terms(res, typ)` builds the `AnovaTerm` list (names, columns and factor names; the
  `Intercept` term only for type III, as in the statsmodels table) and `anova_lm_results` runs
  the table on it, with the covariance of `res` for the Wald tests of type II and III when
  `robust` is not given (so a result from `get_robustcov_results` is tested with its own
  covariance, as after `fit(cov_type=...)`). `DesignInfo::term_factors` gives the factor names
  of each term. Both functions return `Err` for a result without a formula design. Type I of a
  `wls` fit is an `Err`: statsmodels sums the squares of the unweighted effects there and
  divides by the weighted residual scale. The existing `anova_lm` functions are unchanged.
- `wald_test_terms` (and `wald_test_terms_with`) and `t_test_pairwise` (and
  `t_test_pairwise_with`) on `RegressionResults`, `GlmResults` and `BinaryResults`, as
  statsmodels' `LikelihoodModelResults` has them (#77). `wald_test_terms` runs one Wald test per
  term of the formula (all columns of a categorical factor or an interaction together), with
  `skip_single`, `combine_terms` and `extra_constraints` (`WaldTestTermsOptions`), and returns a
  table of rows with `statistic`, `pvalue`, `df_constraint` and `df_denom`
  (`WaldTestTermsResults`); without a formula design every parameter is its own term, as in
  statsmodels. `t_test_pairwise` tests all pairwise differences between the levels of a
  categorical term from the contrast matrix of its coding, with every `multipletests` correction,
  `alpha` and `factor_labels` (`TTestPairwiseOptions`), and returns statsmodels'
  `MultiCompResult` with a `result_frame` of rows (effect, standard error, t or z, raw and
  corrected p-values, reject flags, 95% interval). To get there, the models fitted by the
  `formula` functions keep their design: the results have a new field `design_info`
  (`Option<DesignInfo>`, patsy's `model.data.design_info`), and `DesignInfo` has `term_names`
  and `term_name_slices`. The new field is on `#[non_exhaustive]` structs, so this is not a
  breaking change.
- `formula::build_design_matrices` (and `DesignInfo::build`) builds the design matrix of new
  observations from a fitted right-hand-side design, as patsy's `build_design_matrices` does.
  `dmatrix` returns the fitted design in the new field `DesignMatrix::design_info`, and
  `dmatrices` in `DesignMatrices::x_design_info`. The levels, the contrasts (and the reference
  level) of categorical factors and the mean and standard deviation of `center(x)` and
  `standardize(x)` come from the fitted data, so a new batch that omits a level, or has other
  moments, or a single row, gets the columns and numbers of the fitted design; a level that
  the fitted design has not seen is an error, as is a categorical-dtype column with other
  categories. Functions without state (`np.log`, `I(...)`) are evaluated on the new data and
  rows with a missing value are dropped (`DesignMatrix::rows`). Works with Polars frames too
  (#90). Both new fields are on `#[non_exhaustive]` structs, so this is not a breaking change.
- Constraint strings, dictionaries and lists for `t_test`, `f_test` and `wald_test`, as
  statsmodels takes them through `patsy.DesignInfo(names).linear_constraint` (patsy 1.0.3). New
  `stats::contrast::linear_constraint(names, constraint)` returns `(R, q)` as a
  `LinearConstraint`, from a `Constraint`: a string such as `"x1 = x2, x3 = 0"` or
  `"x1 + x2 = 2 * x3"`, a list of strings, a dictionary (`("x1", 0.0)`, or an index, negative
  ones counting from the end), a matrix, or an `(R, q)` tuple with a scalar `q` for one row.
  `RegressionResults`, `GlmResults` and `BinaryResults` get `t_test_constraint`,
  `f_test_constraint`, `wald_test_constraint` and `linear_constraint` methods, which use
  `exog_names` as the parameter names; the existing methods are unchanged. The tokenizer, the
  precedence rules, the evaluation and the error messages are patsy's: a parameter name is
  matched as a whole (`C(g)[T.b]`, `x1 + x2`), the longest name wins, and the message of a syntax
  error shows the string and the offending span. `R` and `q` and every error message match
  patsy on 368 constraints (191 accepted, 177 rejected), and the three tests match statsmodels
  on 38 constraints and 266 calls for each of OLS, WLS, GLS, GLM (Poisson and binomial), Logit
  and Probit results with named columns. A new differential model `constraint` compares random
  and corrupted constraints with patsy (9000 cases of two seeds agree).
  Differences: repeated parameter names and an expression nested more than 400 levels deep are
  an `Err` (patsy fails an assertion, and with a `RecursionError` from about 497 levels), and
  `R` or `q` that patsy builds with NaN or infinity (`"x1 / 0 = 1"`) are refused by the tests (#75).
- `multipletests`: the methods `fdr_tsbh` (alias `fdr_2sbh`), `fdr_tsbky` (`fdr_2sbky`,
  `fdr_twostage`) and `fdr_gbs`, so that it covers every `method` of statsmodels. They are the new
  variants `MultiTestMethod::FdrTsbh`, `FdrTsbky` and `FdrGbs`, which `MultiTestMethod::from_str`
  now parses instead of returning a "not implemented" error. The two-stage methods run the
  default `maxiter=1` of statsmodels in `multipletests`; the new `multipletests_with_maxiter`
  takes `maxiter` (0 a single stage, -1 full iteration, any other integer accepted as in
  statsmodels) and keeps the signature of `multipletests`. The corrected p-values of the
  two-stage methods depend on `alpha`. The results match statsmodels 0.14.6 on 22 new fixtures
  and in the `multipletests` differential model (#63).
- `t_test`, `f_test` and `wald_test` on `BinaryResults` (Logit and Probit), in the matrix form of
  statsmodels. Like statsmodels they use the normal and chi-squared distributions by default
  (`use_t` is false) and `df_resid` for the t and F forms. New `t_test_with`, `f_test_with` and
  `wald_test_with` on `RegressionResults`, `GlmResults` and `BinaryResults` take the options
  `cov_p` (an alternative covariance of the parameters), `invcov` (the inverse covariance of the
  restrictions) and `df_constraints` (`stats::contrast::WaldOptions`); `scalar` has no
  counterpart, the statistic is always a number. A non-finite `cov_p` or `invcov`, a wrong shape,
  `cov_p` together with `invcov` and `df_constraints = 0` are errors. Constraint strings, a
  restriction matrix with dependent rows, `wald_test_terms` and `t_test_pairwise` are tracked in
  [#75](https://github.com/kzcat/ferrometrics/issues/75),
  [#76](https://github.com/kzcat/ferrometrics/issues/76) and
  [#77](https://github.com/kzcat/ferrometrics/issues/77) (#43).
- `stats::proportion`: `proportion_confint` with the six methods of statsmodels (`normal`,
  `agresti_coull`, `beta`, `wilson`, `jeffreys` and `binom_test`, as `ConfintMethod`) and
  `proportions_ztest` for one and two samples (`value`, `alternative`, `prop_var`). The
  results match statsmodels 0.14.6 to 1e-7 relative or better. A `count` outside
  `[0, nobs]`, a `nobs` of 0, an `alpha` outside (0, 1) and a variance of zero are an `Err`;
  statsmodels does not check them and returns NaN or an unchecked number (#39).
- `tsa::hpfilter(x, lamb)`: the Hodrick-Prescott filter of
  `statsmodels.tsa.filters.hp_filter.hpfilter`, returning `(cycle, trend)`. statsmodels solves
  `(I + lamb K'K) trend = x` with `scipy.sparse`; the system is pentadiagonal and symmetric
  positive definite, so it is solved on the band in O(n) time with no new dependency. It returns
  an `Err` for fewer than 3 observations, a NaN or infinite value and a `lamb` that is negative,
  NaN or infinite (statsmodels does not check these; with 2 observations it returns the trend
  `x`). The condition number of the system is about `1 + 16 lamb`, so for `lamb` above 1e8 both
  statsmodels and this function lose digits (`tools/differential/hpfilter_precision.py`
  measures it against a 60-digit solution) (#40).
- `stats::multitest::multipletests`, the p-value corrections of
  `statsmodels.stats.multitest.multipletests` for the methods `bonferroni`, `sidak`,
  `holm-sidak` (the statsmodels default), `holm`, `simes-hochberg`, `hommel`, `fdr_bh` and
  `fdr_by`, with `is_sorted` and `returnsorted`. The method is a `MultiTestMethod`, which
  parses the names and aliases of statsmodels (`"hs"`, `"fdr_bh"`, ...); the result is a
  `MultiTestResult` (`reject`, `pvals_corrected`, `alphac_sidak`, `alphac_bonf`). Where
  statsmodels computes with invalid input, this is an `Err`: an empty vector, a p-value that
  is NaN or outside [0, 1], an `alpha` outside (0, 1), and `is_sorted = true` for p-values that
  are not in ascending order. The two-stage methods and `fdr_gbs` follow in #63 (#38).
- `t_test`, `f_test` and `wald_test` on `RegressionResults` (OLS, WLS, GLS) and
  `GlmResults`, in the matrix form `r_matrix` and `(R, q)` of statsmodels, with the
  results types in the new `stats::contrast` module (`TTestResults`,
  `WaldTestResults`). They use the covariance of the results, so a robust `cov_type`
  chosen at fit time applies. A restriction matrix with linearly dependent rows is an
  error, where statsmodels lowers the degrees of freedom
  ([#76](https://github.com/kzcat/ferrometrics/issues/76)). Constraint strings are not
  supported yet ([#75](https://github.com/kzcat/ferrometrics/issues/75)).
- A browser demo at <https://kzcat.github.io/ferrometrics/>: fit a model with
  ferrometrics compiled to WebAssembly and compare every number with statsmodels
  running in Pyodide. The code is in `demo/` (a separate crate, not part of the
  published package), deployed by `.github/workflows/pages.yml`.
- `ROADMAP.md`: what is done and the order of the planned work. CONTRIBUTING.md
  says what to work on and how the AI maintenance agent behaves.

### Changed

- The SVD behind every regression (OLS, WLS, GLS, GLM, Logit/Probit, AutoReg, SARIMAX start
  values, Wald tests) is much faster on large designs: OLS with n = 100,000 and p = 100 took
  6.5 s and now takes well under a second (#20). A design with `n >= 2 p` and `n p^2 >= 1e6`
  now uses a preconditioned Jacobi SVD: a cache-blocked QR finds the right singular vectors,
  and block Jacobi steps on `X V` make the columns orthogonal. The singular values are still
  the column norms of `X V`, computed from `X` itself, so exactly rank-deficient designs keep
  singular values at rounding level and the rank decisions of statsmodels (QR noise of
  `sqrt(n) * eps` never reaches them). Smaller designs use the same algorithm as before,
  bit for bit.
- `wald_test` and `f_test` accept a restriction matrix whose rows are linearly dependent (a
  restriction given twice, or `x1 = 0`, `x2 = 0` and `x1 + x2 = 0`) on `RegressionResults`,
  `GlmResults` and `BinaryResults`; the call returned `Err` before. As in statsmodels (which
  emits a `ValueWarning`), the number of restrictions becomes the rank of `R V R'`: the F
  statistic is divided by it, it is `df_num`, and it is the degrees of freedom of the
  chi-squared distribution. `df_constraints` still overrides it, and `t_test` is unaffected.
  There is no warning channel, so compare `df_num` with the number of rows of `R`. The results
  match statsmodels 0.14.6 on 7 fixtures (OLS, WLS, GLS, GLM Poisson and binomial, Logit and
  Probit) with 9 restriction matrices and 106 calls each (#76).

### Fixed

- HC2 and HC3 of the regression models (`RegressionResults`, and so `linear_reset` and the robust
  ANOVA) no longer return a covariance of rounding noise for an observation whose leverage is 1
  within rounding (#127). `1 - h_ii` of such an observation is rounding noise of either sign, so
  the weights `e_i^2 / (1 - h_ii)` were huge or negative and `linear_reset` returned a chi-squared
  statistic of -1.9e14. A leverage with `1 - h_ii` below `2 * eps * cond` (`cond` the condition of
  the design above the pinv cut-off; the largest error of `h_ii` measured against 60-digit
  leverages on 1231 designs was 1.0 times `eps * max(1, cond)`) now counts as exactly 1, which
  gives the infinite covariance statsmodels returns when its `1 - h_ii` rounds to 0.
- `Logit` and `Probit` with 2 to 4 parameters: the covariance was the inverse of the Hessian
  computed with nalgebra's explicit cofactor formulas, which lose more digits than the LU
  factorization of `numpy.linalg.inv` that statsmodels uses. It now uses LU. A Logit with four
  parameters and a Hessian of condition 3.6e8 had `bse` off by 2e-8 (relative), above the parity
  tolerance of 1e-8, and now agrees to 1e-9. Designs of condition up to 1e6 were already within
  the tolerance (#121).
- GLM robust covariance (`HC0` to `HC3`, `HAC`) with 2 to 4 parameters: the observed Hessian
  was inverted with nalgebra's explicit cofactor formulas, which lose many more digits than the LU
  factorization of `numpy.linalg.inv` that statsmodels uses. An inverse Gaussian fit with four
  parameters and a Hessian of condition 2.9e6 had every `bse` 3.4e-6 (relative) too large; it now
  matches statsmodels within the parity tolerance of 1e-8 (#120).
- `Glm::fit` returned `Ok` with a NaN `llf`, `aic` and `bic_llf` for a Tweedie fit with
  `var_power >= 1` whose fitted mean ended a rounding error below 0 (a maximum on the boundary
  `mu = 0`). It now returns an error, as it already did for the Poisson family; statsmodels
  returns a NaN `llf` there, or raises when an iterate lands on 0 exactly (#120).
- `Sarimax::fit` / `Arima::fit`: the complex-step objective of the fit did not notice a
  breakdown of the Kalman filter. Where the conventional filter gives a negative forecast error
  variance (near a double AR unit root, where the doubling solution of the stationary
  initialization is far too small), the real log-likelihood is `NaN` and the filter falls back
  to double-double arithmetic, but the complex logarithm of a negative number is finite, so the
  objective returned a finite, meaningless value, which can be huge. The line search took such
  a point: on seed 20261225, arima index 213 of the differential harness the fit ended at llf
  -103146 (statsmodels: 482.74) with a trend coefficient of -3.62. A forecast error variance
  that is not positive now counts as a breakdown in complex arithmetic too, so the objective
  falls back to the double-double filter (or reports a non-finite likelihood, from which the
  line search steps back); that fit now ends at llf 502.57. `loglike` and `loglikeobs` are
  unchanged; the complex-step scores of the OPG standard errors (`score_obs`) take the same
  fallback (#104).
- `stats::proportion::proportion_confint` with `beta` and `jeffreys`: a limit close to 0 for a
  `nobs` of 1e9 or more lost digits (a relative error of `1e-16 / limit`: 4e-7 at 2.5e-10, 5e-6
  at 1e-11) because the upper tail was computed from `1 - limit` rounded to a double. The
  continued fraction of the tail now carries the digits of `1 - limit` in double-double
  arithmetic where a double has lost them (`x < 0.25` and the tail much smaller than the
  density), and a quantile target within 1e-4 of 1 (`jeffreys` with `alpha` below 2e-4) is
  solved on the complementary tail. For `nobs` of 1e9 to 1e12 and counts of 0 to 5 the limits
  are within 1.1e-14 of mpmath at 100 digits and within 9.2e-9 of statsmodels, whose scipy
  quantile is itself off by up to 9e-9 for the `beta` upper limit at `nobs` 1e9. The same
  change makes the binomial `cdf` in the deep tail exact (#70).
- `Sarimax` / `Arima`: the Kalman filter lost the forecast error variance when the stationary
  initial covariance is huge relative to `sigma2` (a root of the AR polynomial within about 1e-9
  of the unit circle, or a nearly defective transition matrix as in #79): the covariance update
  subtracts numbers of the size of the initial variance, and rounding the exact initialization
  to `f64` alone moves the later forecast error variances by `eps` times it. The log-likelihood
  was up to 1e-3 off (relative) at a ratio of 5e14, and "not finite" (a negative variance) above
  about 1e16. When the largest initial variance of the stationary block is more than 1e9 times
  `sigma2` (and the model has at most 20 stationary states), the initialization is solved and
  the filter run in double-double arithmetic, for the likelihood and for the complex-step
  derivatives of the fit; the log-likelihood is then within 3e-13 (relative) of a 100-digit
  filter where measured (3.9e-11 at a double AR root 3e-11 inside the unit circle). Below the ratio the conventional filter runs as before, bit for bit, except where it
  breaks down (a log-likelihood that was not finite, an error before): there the double-double
  filter runs instead. Fits whose optimizer passes such points can end elsewhere, mostly at a
  higher log-likelihood. statsmodels has the same loss of precision (its forecast variances at the point of #79 are negative), so it is
  no reference there (#94).
- `Sarimax::loglike`, `results_at`, `fit` and `fit_from` (and the `Arima` wrappers) returned `Ok`
  with an infinite total log-likelihood when every `loglikeobs` term was finite but their sum
  overflowed (for example six terms of about `-5e307`), and `results_at`, `fit` and `fit_from`
  returned `Ok` with infinite `aic`, `bic` and `hqic` when `-2 llf` overflowed (`|llf|` above
  `f64::MAX / 2`). statsmodels returns the infinities there; this crate documents finite results
  and now returns its non-finite-likelihood error. The search of `fit` is unchanged: a trial point
  where the likelihood overflows is still stepped back from (#89).
- `wald_test` with `use_f = false` returned a `NaN` statistic when the covariance of the
  restrictions `R V R'` is zero (a restriction with zero variance). statsmodels takes the
  pseudo-inverse, which is zero, so the statistic is `0` with zero degrees of freedom and a `NaN`
  p-value; the F statistic stays `NaN` (0 / 0) (#86).
- `Sarimax` / `Arima` with an interior missing observation: the Kalman filter took the first
  observed step after the gap for the steady state when the innovation variance was small (the
  squared change of the covariance fell below the absolute `1e-19` cutoff), cached the covariance
  from before that step and kept it for the rest of the series. The log-likelihood and the
  forecast variance were wrong at identical parameters (for example `1.64e-10` instead of `1e-10`
  at `sigma2 = 1e-10`). As in statsmodels, convergence is now not checked at a period whose own or
  previous observation is missing (#84).
- `Sarimax::fit` (and `Arima::fit`) returned the error "the log-likelihood is not finite" at
  parameters where the transition matrix of the stationary initialization is nearly defective
  (eigenvalues within 1e-7 of the unit circle), although statsmodels returns a result (#79). The
  doubling algorithm for the Lyapunov equation overflowed and passed a NaN increment as
  converged. It now reports a non-finite increment as failure and, when doubling does not
  converge, solves the equation in double-double arithmetic (up to 20 states). The complex-step
  scores of the OPG covariance do not use the fallback, so `cov_params`, `bse`, `zvalues` and
  `pvalues` are `NaN` at such a point, as at a unit root (#69). statsmodels' own numbers there
  are not a reference (its bilinear solver is 12% off and it returns negative forecast
  variances); at neighbouring parameter values the Kalman filter itself can still lose all
  digits and return the same error.
- Formula arithmetic on integers now follows patsy's rules for Python ints and NumPy `int64`
  arrays (#85, #87, #88). A literal-only subexpression is a Python `int`, so
  `I(x / (4000000000 * 4000000000))` divides by 1.6e19 instead of by the product wrapped to a
  negative `i64`; against an `int64` column a Python `int` that does not fit `int64` is an
  error, as NumPy's `OverflowError` is, except in a division. Unary minus of `i64::MIN` gives
  the same negative number to a numeric regressor as to `C()` (the float copy was negated
  separately and had the opposite sign). `**` on integer operands stays `int64` and wraps, so
  `C(I(g ** 1))` keeps the levels above 2^53 and `C(I(x ** 2))` names a level `[T.4]` rather than
  `[T.4.0]`, and an `int64` raised to a negative integer is an error, where it returned
  reciprocals. A division by zero and `0 ** -1` between literals are errors, as in Python.
  Python ints are held in 127 bits, so a literal-only subexpression beyond that is an error
  where patsy carries on with a longer integer.
- `Sarimax::results_at`, `Sarimax::fit` and `Arima::fit` returned an error where a lag polynomial
  has a root on the unit circle, although the log-likelihood is finite there (#69, a follow-up of
  #45): the complex step of the OPG scores moves the roots past the circle, where the stationary
  initialization is not defined. They now return the results, which match statsmodels' (the
  log-likelihood, the residuals and the forecasts, within the precision of statsmodels' own
  initialization there), with `NaN` for `cov_params`, `bse`, `zvalues`, `pvalues` and the bounds
  of `conf_int`. statsmodels returns finite standard errors at such points, but they are noise
  (they move by a factor of 100 or more when the step of its scores is multiplied by 0.1 or 10).
- `Sarimax::fit` (and `Arima::fit`) could end at a worse point than statsmodels when the
  likelihood has a maximum near the stationarity or invertibility boundary: on one SARIMAX
  (2,0,2)x(1,1,0,12) series it ran to the boundary where the AR and MA factors cancel and
  returned an error there (#45), on an ARIMA (0,2,2) series it stopped at llf -102.36 against
  statsmodels' -99.01 (#18). The L-BFGS optimizer now uses the line search of scipy's
  L-BFGS-B, which statsmodels calls (Moré-Thuente `dcsrch` with scipy's parameters, a first
  step scaled to unit length, a memory reset when the search fails and scipy's rule for skipping an
  update), instead of a doubling strong-Wolfe search. Both series now reach statsmodels'
  log-likelihood or slightly above it.
- `Probit::new` now rejects a response that is not 0 or 1 (`Error::InvalidInput`), as
  statsmodels does ("endog must be binary, either 0 or 1"). It accepted fractional responses
  such as 0.25 and fitted them, reporting `converged` (#53).
- `Logit` with a fractional response: `llnull` is now the value statsmodels reports, the maximum
  over a constant of `sum(ln Lambda(q c))` with `q = 2y - 1` (it was the closed form for a 0/1
  response). It can be above `llf`, so `llr` can be negative; `llr`, `llr_pvalue` and
  `prsquared` follow. When all responses are on one side of 0.5 there is no maximum and the
  supremum is used, as in statsmodels (`llnull = 0`, `llr < 0`, `llr_pvalue = 1` and an infinite
  `prsquared` for rates that never reach 0.5; the fit itself is unaffected). 0/1 responses are
  unchanged (#54).
- `C(x)` on an integer column converted the values to `f64` before it looked for the levels, so
  integers above 2^53 that differ by 1 (two 64-bit identifiers, for example) became one level and
  the dummy column vanished. Integer columns now keep their `i64` values as levels: the levels,
  their order, their names (`C(group)[T.9007199254740993]`), a reference level given as an
  integer (`Treatment(reference=...)`, `Sum(omit=...)`, `levels=[...]`) and integer arithmetic
  (`C(group + 1)`) match patsy over the whole `i64` range. `+`, `-` and `*` between integers
  now stay integer everywhere in a formula, also in `I()`, and wrap around on overflow like
  numpy's `int64`; below 2^53 the values are unchanged. An integer literal that does not fit
  in 64 bits is an `Error::Formula` instead of silently becoming `i64::MAX` (#51).
- `Glm::fit` compared the number of rows with the rank of the design before the frequency
  weights were counted, so a fit with fewer rows than coefficients but a total `freq_weights`
  above the rank (two rows of weight 5 for two coefficients) returned
  `InsufficientObservations`. statsmodels has no such check and counts
  `wnobs = freq_weights.sum()` observations; the fit now compares `wnobs` with the rank and
  matches statsmodels (and the same data with the rows repeated) for `params`, `bse`,
  `df_resid` and the other results (#52).
- `RegressionResults::get_robustcov_results(cov_type, None)` (OLS, WLS, GLS) now keeps the
  `use_t` of the fitted results, as statsmodels does, instead of switching to the normal
  distribution for every robust `cov_type`. On a plain fit the p-values, confidence
  intervals and `wald_test` / `t_test` / `f_test` statistics of the default call therefore
  use Student t and the F distribution, and change to match statsmodels (the issue's HC1 slope
  p-value is 0.0995, not 0.0326). `fit_cov` is unchanged and still matches
  `fit(cov_type=...)`, which uses the normal distribution. Pass `Some(false)` to get the
  normal distribution from a plain fit. The signature is unchanged (#50).
- `Sarimax` / `Arima` now reject a lag that is in both the seasonal and the non-seasonal AR
  polynomial, or in both MA polynomials, as statsmodels does at construction
  (`(4, 0, 0)` with `(1, 0, 0, 4)`). The overlapping specification was accepted and gave
  duplicated terms such as `ar.L4` and `ar.S.L4` (#56).
- `Arima::with_exog` (and `Sarimax::with_exog` with `Trend::C` or `Trend::Ct`) now returns an
  error for an `exog` column that is a nonzero constant when the trend already has a constant
  term, as statsmodels does. The default trend of `Arima` without integration is a constant,
  so a column of ones was accepted and only the sum of the two coefficients was identified
  (#55).
- `Sarimax` / `Arima` with leading missing observations on a stationary start: the Kalman filter
  took the unchanged covariance during the missing period for the steady state and reused it for
  the observed periods that followed, which kept the unconditional variance. The log-likelihood
  and the forecast variance now match statsmodels (#49).
- A formula with nothing after `~` (`y ~`, `y~`, `~`) is now an `Error::Formula`, as in
  patsy ("expected a noun, but instead the expression ended"). It was accepted as an
  intercept-only model. `y ~ 1`, `y ~ + 1` and `~ x` are unchanged.

## [0.1.2] - 2026-12-19

Documentation and examples only; no change to the library.

### Added

- `examples/ols_longley.rs`: OLS from a CSV file with a formula, printing the
  same table as statsmodels' `summary()`; `examples/arima_forecast.rs`: ARIMA
  with forecast intervals. Both run in CI, with public-domain data in
  `examples/data/`.
- README: the ferrometrics and statsmodels coefficient tables side by side, when
  to use the crate (and that speed is not the point), and every missing feature
  linked to an issue.
- CI builds the library for `wasm32-unknown-unknown`.

## [0.1.1] - 2026-12-19

### Fixed

- Finite but extreme inputs no longer panic or return wrong results. Values
  around 1e154 and above overflowed sums of squares in the SVD, which panicked in
  `SVD::rank` (OLS, WLS, GLS, GLM, Logit, Probit, `het_white`,
  `het_breuschpagan`) or, in release builds, returned `Ok` with all estimates 0.
  The SVD now works on an exactly rescaled copy, and designs whose singular
  values leave [1e-150, 1e150] return `Err` instead of standard errors that
  overflow or underflow.
- `het_breuschpagan` and `het_white` return `Err` instead of a negative LM or F
  statistic when the constant is lost to rounding (columns differing in scale by
  more than about 1e15).
- `ztest` and `ttest_ind` treat a constant sample as having exactly zero
  variance, so the documented `Err` no longer depends on rounding of the mean.
- `tools::matrix_rank` returns `Err` instead of panicking for matrices beyond the
  range of `f64`.

### Changed

- License expression is now `(MIT OR Apache-2.0) AND BSD-3-Clause AND
  BSD-2-Clause`, to state that the parts translated from statsmodels, SciPy and
  patsy keep their BSD licenses (see NOTICE). The ferrometrics-original code is
  still MIT OR Apache-2.0.
- The crates.io package no longer contains `tests/`: the tests need the 9 MB of
  fixtures that are only in the repository, so `cargo test` on the 0.1.0 package
  failed.

### Testing

- The Python environment that generates reference values is pinned (Python
  3.11, statsmodels 0.14.6, numpy 2.4.6, SciPy 1.17.1, pandas 3.1.2, patsy
  1.0.3, with `uv` lock files) and recorded in every fixture. With SciPy 1.18.1
  on macOS statsmodels' GLS was wrong, which would have corrupted regenerated
  fixtures.
- Differential tests: near-unit-root ARIMA/SARIMAX cases, where statsmodels'
  stationary initialization is measurably inaccurate, are reported but not
  failed; OPG standard errors get a bound that grows with the conditioning of
  statsmodels' covariance; constant-sample `ztest`/`ttest_ind` are documented divergences;
  the nightly workflow passes its inputs through the environment.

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

[Unreleased]: https://github.com/kzcat/ferrometrics/compare/v0.1.3...HEAD
[0.1.3]: https://github.com/kzcat/ferrometrics/releases/tag/v0.1.3
[0.1.2]: https://github.com/kzcat/ferrometrics/releases/tag/v0.1.2
[0.1.1]: https://github.com/kzcat/ferrometrics/releases/tag/v0.1.1
[0.1.0]: https://github.com/kzcat/ferrometrics/releases/tag/v0.1.0
