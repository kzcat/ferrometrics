# Findings of the differential harness

Triage log. Verdicts: (a) ferrometrics bug, fixed with a fixture and a test that fails without the
fix; (b) statsmodels quirk or ill-posed input, handled in the generator or documented;
(c) rounding noise on an ill-conditioned input, with the measurement that justifies the tolerance
(sections (d) to (h) are the entries of individual runs and reviews).
A reproducer is `uv run tools/differential/gen.py --seed S --models M --only-index I --out DIR`.

## (a) Bugs in ferrometrics

### 1. `linalg::svd`: nalgebra's SVD is inaccurate, and QR-first variants misjudge rank

Every regression (OLS, WLS, GLS, GLM, AutoReg, SARIMAX start values) goes through `src/linalg.rs`.

* The 4 x 4 triangular factor `R` of a whitened GLS design with condition number 500 (seed 1,
  `gls` 94) was decomposed by nalgebra's `svd` with `U S V'` missing `R` by 2e-7 relative (5.9e-4
  absolute on a norm of 2582), moving coefficients in the 6th digit (802339.88 instead of
  802347.17). The WLS design `diff_wls_svd_accuracy` (seed 1, `wls` 125, n = 45, condition 1.3e3)
  shows it with 3.8e-7 relative error in `params[0]`.
* QR first (the previous fix for rank-deficient inputs) puts `sqrt(n) * eps` rounding noise in the
  zero singular value: `[1, c]` with a constant `c` and n = 351 got a "singular value" of 1.7e-15
  (relative), above the 1e-15 pinv cut-off, was treated as full rank, and the coefficients came out
  as -1.7e8 instead of the minimum-norm 6e-3 (`diff_ols_const_collinear`, seed 1, `ols` 1360).

Fix: one-sided Jacobi SVD on the columns of `X` (`jacobi_svd`), accurate to working precision,
with the singular values of an exactly rank-deficient matrix at rounding level of a column.
Tests: `tests/parity_regression_diff_linalg.rs` (fixtures `diff_wls_svd_accuracy`,
`diff_ols_const_collinear`), both fail on the old code.

Follow-up (#20, speed): Jacobi on the full `X` took 6.5 s for n = 100,000, p = 100. Designs with
`n >= 2 p` and `n p^2 >= 1e6` now use preconditioned Jacobi: `V0` from the Jacobi SVD of the QR
factor `R`, then block Jacobi steps on the Gram matrix of `W = X V0` (`src/linalg.rs`). Only `V`
comes from the QR; the singular values are the column norms of `X V`, formed from `X`, so the QR's
`sqrt(n) * eps` noise is rotated out of the zero columns instead of being reported (at n = 100,000
the zero singular value of `[1, c]` from `R` alone is 6.7e-14 relative; after the first block step
it is below 1e-25). Checks: the rank under both cut-offs (`1e-15 * smax` and `smax * p * eps`)
equals the old kernel's and the exact rank on 73 exactly rank-deficient designs from n = 7 to
100,000 (`linalg::tests::rank_survey`; constant pairs, dummy traps with up to 30 levels,
duplicated columns among up to 40, exact integer combinations, scaled duplicates), with the
smallest relative singular value at most 4.4e-17 (old kernel: 1.2e-16); on ill-conditioned full
rank designs (condition up to 3e19) both kernels are within 1e-6 of a 60-digit mpmath solution,
neither consistently closer; and a local differential run of seed 11 (ols, wls, gls, glm, logit,
probit, vif, anova, het_white, het_breuschpagan, autoreg, adfuller, constraint, formula; 5,600
cases) with the preconditioned path forced for every tall design gives the same summary as the old
kernel (two gls cases swap places in the gray list, no failure). Smaller designs keep the old
kernel bit for bit: with the preconditioned path forced, the HAC variance of the regression case
seed 311 index 617 (exactly 0, (k)) rounds to a negative number and the case fails.

### 2. Robust F test of a rank-deficient design returned garbage

`RegressionResults::robust_f_test` inverted the covariance of the slopes with `try_inverse`.
For a rank-deficient design that matrix is singular up to rounding, and the inverse returned
F = 1.6e16 (n = 83, p = 8, seed 1, `gls` 27) or NaN or a negative F. statsmodels uses `pinv` and
lowers the number of restrictions to the rank of the covariance. Fix: the same in
`robust_f_test`. Tests: `diff_ols_hc3_rankdef`, `diff_ols_hac_rankdef` in the same test file.

### 3. GLM: an intermediate scale estimate aborted a fit that statsmodels completes

With `scale="dev"` or `"X2"` the IRLS checked the estimated scale at every iteration. A
non-canonical link can send one iterate outside the mean's domain (Poisson with the identity link,
negative mean), the scale of that iterate is negative, and the fit returned an error, while
statsmodels carries on, converges, and returns a valid fit (seed 1, `glm` 922). Fix: check only
the scale of the final iterate. Test: `tests/parity_genmod_diff_scale.rs`.

### 4. GLM: robust covariance of a rank-deficient design gave `Err` or NaN depending on noise

The sandwich inverts the observed Hessian with LU. For a rank-deficient design it returned either a
"singular Hessian" error or, when rounding noise made the matrix invertible, `Ok` with NaN or
infinite t statistics (seed 1, `glm` 463). Fix: a deterministic error for a robust covariance with a
rank-deficient design (documented in `Glm::fit_with`; statsmodels returns arbitrary numbers from
`numpy.linalg.inv` there). Test: `tests/edge_genmod_rank.rs` (40 designs; fails on the old code).

### 5. `adfuller(autolag="t-stat")` failed when a candidate lag fitted exactly

The lag search ran every candidate through a checked regression, so a candidate with no residual
degrees of freedom made the whole call fail. In statsmodels such a candidate has a NaN t
statistic, is never "significant", and the search moves to the next smaller lag (seed 1,
`adfuller` 229, n = 8). Fix: skip the candidate. Test: `tests/parity_tsa_diff_adf.rs`.

### 6. `variance_inflation_factor` accepted `nobs <= ncols` (latent)

The documentation says an error is returned, but the check was missing; the existing edge test
passed only because the old SVD mis-ranked a degenerate matrix. After fix 1 that test failed, and
the explicit check was added (`src/stats/outliers_influence.rs`). Test: `tests/edge_stats.rs`
(`vif_inputs`, existing).

## (b) Quirks of statsmodels and ill-posed inputs (generator rules and notes)

* `fvalue` of a robust fit raises `ValueError` when the covariance has NaN (HC2/HC3 with leverage 1):
  recorded as a NaN field (`meta.sm_field_errors`), not as a failed case.
* Leverage 1 (single-observation cells, small n): the residual is rounding noise and HC2/HC3/ANOVA
  robust tests are infinite or NaN in theory; the generator marks them gray (regression, stats).
* Exact fits (`y` in the column space, constant `y` with a constant column): ssr is rounding noise
  and every ratio of it is meaningless: gray.
* Collinear up to rounding (`fp`) or singular value ratios in 4e-16..1e-11: the rank decision is
  made by cut-offs and noise (`design_info`): gray.
* GLM: statsmodels uses `lstsq(rcond=-1)` for the IRLS step and `pinv(X'X)` for the covariance, so
  rank-deficient designs follow different paths (gray). Oscillating or non-converged IRLS paths,
  fits on the boundary of the mean's domain, weights that vanish at the boundary, diverging
  coefficients: gray. Robust covariance with zero weights is NaN in statsmodels (documented
  divergence). A null model with an offset is itself fitted by IRLS and may not have converged in
  statsmodels: the null deviance/likelihood is dropped when it is not the optimum.
* Tweedie 1 < p < 2 log-likelihood: statsmodels' series gives `inf` for some data and is accurate to
  1e-6 (existing documented `WRIGHT_BESSEL_LLF_TOL`).
* Logit/Probit: separation, rare outcomes (<= 5 events), rank deficiency and Newton paths of 20 or
  more steps: gray. statsmodels' Newton can run to a flat region far from the maximum (probit with
  one event in 599: statsmodels' reported llf -92.3 is not the likelihood at its own parameters,
  -747; the true maximum, -215.4, is what ferrometrics returns).
* ARIMA/SARIMAX: with an integrated model and an innovation variance below 1e-3 the approximate
  diffuse prior (variance 1e6) costs `eps * 1e6 / sigma2` relative accuracy in the first filter
  steps in any float64 implementation. These cases used to be gray (`diffuse_ill_conditioned`);
  since issue #98 they are compared, against a tolerance of ten times the generator's own
  measurement of that loss (`diffuse_init_error`, section (n)), and the meta key stays as a note.
  Non-converged statsmodels fits are gray.
* Documented rejections the generator marks as `divergence` or `err_ok`: constant series in
  acf/pacf/kpss/Ljung-Box/AutoReg, `durbin_watson` with fewer than 2 residuals, `ztest` with a
  `ddof` that leaves no degrees of freedom, `adfuller` with a perfect fit, GLM response outside the
  family's support, zero WLS weights, `llr_pvalue` NaN with `df_model = 0`.
* `het_arch` of a heavy-tailed series whose squares reach about 1e17 (issue #141): the constant
  column of the auxiliary regression has a singular value of about 2e-16 of the largest, below the
  pinv cut-off and outside the gray band, so both libraries fit it with a rank one below its column
  count, and `ssr` exceeds the centered `tss`. statsmodels returns a negative LM and F statistic;
  ferrometrics returns its documented `Err`, as `het_breuschpagan` and `het_white` do. Against a
  90-digit least-squares fit of the same design, seed 20270103 index 222 (Cauchy, n 1063, nlags 12)
  has R-squared 1.2e-4, LM 0.128 and F 0.0105, where statsmodels gives -3.40 and -0.305, and seed 11
  index 237 (Cauchy, n 254, nlags 2, ddof 4) has LM 0.0369 and F 0.0185, where statsmodels gives
  -2.30 and -2.30; statsmodels on the series divided by its standard deviation gives the 90-digit
  values to 6 digits. The generator marks the divergence when statsmodels' LM or F is below
  `-1e-9 * nobs` (the floor of `NEGATIVE_STAT_TOL` in `src/stats/diagnostic.rs`) and the design is
  not gray. Over seeds 20270103, 20261227, 11 and 12 (1000 het_arch cases each) that is these two
  cases (both in `tests/differential/regressions/het_arch.jsonl`). Another 266 cases have a negative
  statsmodels statistic inside the gray band (118 of them constant squares, where R-squared is
  0/0); Rust returns `Err` on all of them, which the harness accepts for a gray case, and the rule
  leaves them gray. Where the lost constant leaves the statistic positive, both libraries returned
  the same wrong value (residuals scaled by 1e8: LM 2.60 instead of 5.95): issue #143. Since #143
  ferrometrics normalizes the residuals by a power of two before squaring and returns the 90-digit
  values for both cases, and the generator compares it with statsmodels on the normalized series:
  see (z).

## (c) Tolerances that depend on the input (all in `tests/differential/common.rs`)

* `cond_tol`: `5e-14 * cond` for closed-form least squares (largest observed R-squared error
  1.1e-14 * cond at cond 1.3e7).
* `cond2_tol`: `4e-15 * cond^2` for sandwich covariances, an empirical bound: statsmodels' sandwich
  covariances lose accuracy roughly like `eps * cond^2` (where exactly it loses the digits has not
  been traced). Against a 60-digit mpmath computation (`tools/differential/mpref.py`)
  statsmodels' HAC bse was off by 4e-4 at cond 2.9e6 and its HC3 bse by 2.5e-5 at cond 1.2e6, while
  ferrometrics was within 1e-10. The robust F statistic uses the inverse of the sandwich: for
  cond 2.9e6 statsmodels returned F = 8.1 and another case a negative F where mpmath gives 109 and
  822 (ferrometrics 111 and 823).
  Rechecked for 0.1.1 on cases anyone can regenerate (`gen.py --models ols --seed S`, 1000 cases):
  seed 302 index 289 (HAC, maxlags 12, n = 189, p = 7, cond 1.8e6): largest relative bse error
  against 60 digits 3.8e-4 for statsmodels, 5.4e-11 for ferrometrics; seed 302 index 79 (HAC,
  cond 1.6e6): 1.3e-4 and 8.7e-11; seed 303 index 941 (HAC, cond 3.7e6): 3.3e-5 and 2.6e-11.
* Parameters far below the norm of the parameter vector (rank-3 design: `params[1]` 1e-10 of the
  largest) are only accurate in norm: statsmodels' relative error there was 90%, ferrometrics' 2e-5
  (mpmath); the t statistics of such parameters get the matching absolute floor.
* A tolerance above 5% is not applied; the field is skipped and counted in the summary.

## (d) The end-to-end ARIMA/SARIMAX fit can end below statsmodels

Layer 1 (everything evaluated at statsmodels' parameters) agrees. Layer 2 (our own `fit()`) reached
a lower log-likelihood than statsmodels' fit in 2 of about 400 random cases: SARIMAX (0,2,2), n = 61
(-476.39 vs -475.84) and ARIMA (1,1,2), n = 44 (-69.50 vs -68.76), both short series where the
likelihood has more than one local maximum or a ridge. `E2E_LLF` in `tests/differential/tsa.rs` is
2e-2 for that reason; tightening it needs a better optimizer start or a multi-start fit.

Seed 20261219 (0.1.1 release run) added ARIMA (0,2,2), n = 61, index 311: statsmodels reached
-99.01, ferrometrics -102.36, with an MA root at 1.0029, i.e. an estimate on the invertibility
boundary. Since 0.1.1 the end-to-end layer is not compared when statsmodels' estimate has an AR or
MA root within 1e-2 of the unit circle (`E2E_BOUNDARY` in `tools/differential/models/tsa.py`); the
gap is still printed in the case note. This is a known weakness of the optimizer, not a numerical
mismatch: [issue #18](https://github.com/kzcat/ferrometrics/issues/18).

Seed 20261221, sarimax index 108 (SARIMAX (2,0,2)x(1,1,0,12), n = 245, issue #45): our fit ran to
the point where both lag polynomials have a root on the unit circle and the AR and MA factors
cancel (llf -370.51), and the OPG step there failed, so `fit()` returned `Err`; statsmodels ends
at -367.73. The cause was the line search: the optimizer used a doubling strong-Wolfe search,
scipy's L-BFGS-B (which statsmodels calls) uses Moré-Thuente's `dcsrch`. The path on such a
likelihood is sensitive to every detail; scipy itself with exact (complex-step) gradients ends at
-388.49 on this series, statsmodels' default (forward differences) at -367.73. With scipy's line
search ported (src/tsa/optimize.rs) our fit ends at -367.698 (an MA root on the unit circle) and
index 311 above at -99.0055 (statsmodels -99.0088); both are pinned in
`tests/parity_tsa_diff_sarimax_boundary.rs`. On the CI inputs of seeds 20261221 and 20261222
(1600 cases) the change removed 3 `Err` results (index 108 itself and two gray cases) and left no
new failures. Our fit is above statsmodels' default fit by more than 1e-6 (relative) in 479 of
1513 compared fits (474 before) and below it in 7 (8 before), but it still ends in other local
maxima than statsmodels' and in a few cases in a worse one than before the change (seed 20261221 sarimax index 371, SARIMAX
(2,2,2)x(1,0,0,3): -320.63 against statsmodels' -319.10, and -281.16 before; scipy with
complex-step gradients ends at -322.30 there). A multi-start fit was what remained for #18.

Multi-start, measured (issue #18, 2026-12-25), on 2,244 fits: the CI inputs of seeds 20261221 and
20261224 and seed 20261222 generated locally, arima and sarimax. Our fit ends below statsmodels'
default fit by more than 1e-6 (relative) in 9 of them. Only one of the 9 is compared (not gray and
not `e2e_boundary`): seed 20261221 sarimax index 371, a converged fit with every root far from the
unit circle (distances 0.33 and 0.049). There every extra start, including a refit from
statsmodels' own optimum, ends near -280.7, 37 log-likelihood units above statsmodels. statsmodels
itself ends at -302.8 from a zero ARMA start and between -318.4 and -311.7 from perturbed starts.
The likelihood has many maxima, and statsmodels' single start lands on one of them. The numbers
of statsmodels also depend on the machine: its default fit gives -317.72 on the CI runner and
-319.10 on another Linux machine for index 371, and 46.48 and 47.06 for seed 20261221 arima index
290.

No trigger for extra starts separates the 9 from the fits that match statsmodels now:

| Trigger | Fits it fires on | Of the 9 it catches | Effect |
|---|---|---|---|
| fit not converged | 102 | 6, all gray | keeping the best llf moves most of the other fits it fires on above statsmodels, by up to 73% (relative); misses index 371 |
| a root within 1e-6 of the unit circle | 362 (seeds 20261221, 20261224) | 5 | 72 fits per caught one |
| a root within 1e-2 | 506 (seeds 20261221, 20261224) | 5 | worse |
| `fit()` returns `Err` | 0 | 0 | catches seed 20261225 arima index 213 (#104), where every start that succeeds ends at or above statsmodels' 482.74 |

Extra starts cost +8% (a restart from the end point, which changed nothing) to +151% (a zero ARMA
start and six perturbed starts on every non-converged fit) of the fitting time. Since multi-start
does not bring the fit closer to statsmodels, the fit stays single-start, as statsmodels' is. The
remaining gaps are either gray or a different local maximum of a multimodal likelihood, as for
index 371, and `E2E_LLF` stays 2e-2. The fit that runs away to a degenerate point (seed 20261225
arima index 213: `Err`, or with the double-double filter of #94 a non-converged fit at llf -103146
against statsmodels' 482.74) is [issue #104](https://github.com/kzcat/ferrometrics/issues/104).

Issue #104, measured (2026-12-25). ARIMA (2,0,2) with `trend="t"`, n = 94, on a constant plus
noise. The start parameters (identical in both libraries) already have a double AR root 3.7e-4
outside the unit circle. Our L-BFGS path follows statsmodels' L-BFGS-B iterates (read with
`fit(method_kwargs={"callback": ...})`) closely up to iteration 34, where statsmodels stops with
`converged` false at llf 482.735 and ours is at 482.738; ours continues (tighter stopping rules) and the
likelihood keeps rising towards the boundary: 485.37 at iteration 80, 495.74 at iteration 107
(AR root 1.3e-7 from the circle). A 100-digit Kalman filter (`kalman_mpref.py`, with the
observation intercept `fl(t * beta)` subtracted in 100 digits, without the steady-state shortcut)
agrees with our objective along that path to 3e-7 (relative) or better, so the rise is real: on this series
the likelihood has no interior maximum near statsmodels' point. The defect was one trial point of
the line search at iteration 108, 2e-11 from a double unit root (largest initial variance 5.3e10
times `sigma2`). The doubling solution of the initialization is 1e4 times too small there, the
conventional filter gives a negative forecast error variance, and in real arithmetic the
log-likelihood is `NaN`, so `filter_with_fallback` reruns it in double-double arithmetic (llf
-103146.463; 100-digit reference -103146.474). The complex-step objective of the fit takes the
complex logarithm of the negative variance instead, which is finite (`ln|F| + i pi`): it returned
llf +1195043, the line search accepted that point as a huge decrease of the objective, and the fit
was stuck there. A forecast error variance that is not positive now counts as a breakdown in any
arithmetic (`Sarimax::filter_broken`), which changes nothing in real arithmetic, where such a
variance already made a term `NaN`. The fit now ends at llf 502.57 (not converged; AR and MA
factors both near `(1 - L)^2`, trend 2e-5), above both of statsmodels' fits, pinned in
`tests/parity_tsa_diff_arima_double_unit_root.rs`. (At that end point `results_at`, with the
steady-state shortcut, gives 502.5655 and the 100-digit filter without it 502.5720, 1.3e-5 apart,
with the initial variance 9.6e5 times `sigma2`; not investigated further; statsmodels' `loglike`
returns 0.0 there.) No retry from other starts was needed.

On the CI inputs of seeds 20261221, 20261224 and 20261225 (arima and sarimax, 2,400 cases, 2,296
of them fitted), the change moves 8 fits, and the strict layer (llf and bse at statsmodels'
parameters) is identical in every case. All 8 are `e2e_boundary` or gray: 20261225 arima 213
(-103146 to 502.57), 20261221 arima 178 (926.11 to 1125.49) and sarimax 158 (-376.14 to -52.50),
20261224 arima 198 (-286.21 to -283.76), sarimax 369 (27.73 to 29.62) and 46 (-200.82 to
-199.41), and two at rounding level (20261221 sarimax 256: -1.7e-10 relative, the largest loss;
20261225 arima 352: +3e-12). No fit that succeeded fails now, and the harness reports the same
cases as before (arima 352 and sarimax 383 of 20261221, sarimax 259 of 20261224, all unrelated).

The end-to-end layer of `e2e_boundary` cases is now compared against a loose bound,
`E2E_BOUNDARY_LLF = 0.1` in `tests/differential/tsa.rs`: a fit below statsmodels' default fit by
more than 10% (relative) fails. On the same 2,400 cases, the largest gap of the 467 boundary fits
that are not gray is 7.7e-10 (seed 20261221, sarimax index 38). The largest boundary gap on record
is 3.4e-2 (seed 20261219, arima index 311, before the line search of scipy was ported), a third of
the bound. Three gray boundary cases exceed it and are reported as gray (non-failing): 20261224
arima 331 (a gap of 117; statsmodels' llf is 0.0 at a point it cannot initialize), 20261221
sarimax 87 (2.4, the case of (m)) and 20261224 arima 63 (1.37: ours -978.16, statsmodels -413.52
from a fit that did not converge, with `stationary_init_error` 1.0, so its llf is not a
reference). Only the last had no gray field before. Without the fix, the bound fails 20261225 arima
213 (a gap of 214) and no other case; with it, the harness reports the same failures as without the
bound.

## (e) Found in the 0.1.1 review

* **Unpinned reference environment.** The generators pinned only `statsmodels==0.14.*`. A review
  on macOS resolved SciPy 1.18.1, whose `cholesky(lower=True)` there left the upper triangle
  non-zero for n >= 33, so statsmodels' GLS (2-D sigma) was wrong (50-digit check: ferrometrics
  -0.18256168748, statsmodels -0.18271346960); regenerated `synthetic_gls_*` fixtures would have
  been wrong and 123 of 400 GLS cases failed. Not reproduced on Linux (SciPy 1.18.1 with OpenBLAS
  gives a zero upper triangle). Fix: `tools/pinned_env.py`, exact pins and `uv` lock files for both
  generators, and the versions recorded in every fixture and case.
* **Stationary initialization near a unit root (statsmodels inaccurate).** 5 strict-layer
  ARIMA/SARIMAX mismatches of seed 20261219 all had an AR root with |root| - 1 between 1.7e-10 and
  4.7e-5. Solving the stationary Lyapunov equation with 60 digits and filtering with that
  initialization: SARIMAX index 93, llf 80.628924496; statsmodels 80.632066529 (3.9e-5),
  ferrometrics 80.628910141 (1.8e-7). Index 58: 570.999365056; statsmodels 571.006021294 (1.2e-5),
  ferrometrics 570.999365386 (5.8e-10). Generator rule: such cases (|root| - 1 < 1e-4) are gray
  (`STATIONARY_ILL_CONDITIONED`).
* **OPG standard errors of a nearly singular score cross-product.** Seed 20261220 had two bse
  mismatches: ARIMA (2,1,1)x(1,0,1,3), index 102, bse 27% apart with a correlation-matrix
  condition number of 5e7 for statsmodels' OPG covariance, and SARIMAX (2,0,0), index 88, where
  statsmodels' covariance has a negative variance (bse NaN) and ferrometrics a tiny positive one.
  Inverting the OPG amplifies the relative score error (about 1.6e-8 for statsmodels, see
  `PVALUE_TOL` in tests/parity_tsa_arima.rs) by that condition number, so the bse bound is now at
  least `2e-8 * cond` (`SCORE_REL_ERR` in tests/differential/tsa.rs, condition recorded as
  `opg_corr_cond`). Above 5% the field is skipped and counted: 65 ARIMA and 69 SARIMAX cases of
  400 for seed 20261219 (39 and 33 before the rule).
* **`ztest` / `ttest_ind` with every sample constant.** The exact variance of the mean is 0;
  numpy's variance leaves rounding noise and statsmodels returned z = 1.9e22 (seed 20261219, index
  231). ferrometrics now computes an exact 0 for a constant sample and returns `Err` as documented;
  the generator marks these cases as documented divergences.
* **`jarque_bera` skewness compared relatively.** The skewness of two observations is 0, so both
  sides are rounding noise; it now has an absolute floor equal to the relative tolerance.
* **Overflow (not a harness finding).** Finite inputs near 1e154 overflowed sums of squares in
  `linalg::svd`, giving NaN singular values and a panic in `SVD::rank`, or `Ok` with all estimates
  0. Since 0.1.1 the SVD works on an exactly rescaled copy and designs whose singular values leave
  [1e-150, 1e150] return `Err` (`tests/edge_scale.rs`).

## (f) Nightly seed 20261221: statsmodels' stationary initialization near an eigenvalue of -1

Three mismatches on the CI runner, none of them a ferrometrics bug. Reproduce them from the run's
`differential-inputs-<seed>` artifact rather than by regenerating: for such cases statsmodels'
optimizer ends at different parameters on another machine, so a regenerated case is a different
case.

* **ARIMA (1,1,1)x(1,0,1,12), index 352, and SARIMAX (2,1,1)x(1,0,1,6), index 383.** OPG bse at
  statsmodels' own parameters (layer 1) up to 7 times apart. Both have a seasonal AR coefficient
  close to 1 and an even period, so the ARMA block of the transition matrix has an eigenvalue
  close to -1: -0.99966 and -0.99925 (|lambda + 1| = 3.4e-4 and 7.6e-4, cond(T + I) 7.8e3 and
  3.7e3). statsmodels' bse there are noise:
  * multiplying the complex step of its scores by 0.1 or 10 moves them by 250% and 79%;
  * from the same inputs and pinned versions they differ by up to 23% between the CI runner and
    another Linux machine, and parameters perturbed by 1e-9 (relative) move them by up to 270%;
  * with the same parameters and an approximate-diffuse or known initial covariance instead of
    the stationary one, the step-size spread is 5e-12 to 2e-11, so the noise comes from the
    stationary initialization. (statsmodels solves its Lyapunov equation with a bilinear
    transformation, which inverts `T + I`; ferrometrics uses the doubling algorithm.)

  Reference: 5-point central differences of statsmodels' own real-arithmetic `loglikeobs` (steps
  1e-4 and 3e-5 relative). ARIMA: reference bse (0.07587, 0.0096-0.0099, 0.011261, 0.143884,
  0.1825), ferrometrics (0.075905, 0.009778, 0.011261, 0.143885, 0.182434), statsmodels on the CI
  runner (0.078221, 0.077908, 0.011235, 0.143418, 0.137207). SARIMAX: ferrometrics within 2e-3 of
  the reference for every bse, statsmodels up to 5.6 times off (`ma.L1`: reference 0.014855,
  ferrometrics 0.014825, statsmodels 0.105954).

  The log-likelihood terms are affected too, less. The same statsmodels filter started from a
  doubling-algorithm initialization agrees with ferrometrics to 8e-11; statsmodels' default
  initialization is off by 6.6e-9 at |lambda + 1| = 8.4e-4, 2.7e-7 at 4.2e-4 and 1.6e-6 at
  1.7e-4 (index 352 with its seasonal AR coefficient varied). Index 352 regenerated on the other
  machine also failed on `loglikeobs` and `resid`: residuals up to 1.8e-6 off in absolute terms,
  which is 2.7e-5 relative for a residual of 0.046. There the doubling-initialized filter's
  residuals agree with ferrometrics to 2e-10.

  The distance to -1 alone does not predict that error. In the 33 non-concentrated cases with
  |lambda + 1| < 1e-2 from three seed runs, it went from 1e-13 (at |lambda + 1| = 9e-5) to
  1 (at 2e-8). It was 2e-4 at 3e-4, and still 7e-7 at 2.7e-3. So the generator measures it per
  case (`stationary_init_error`). The method gives 0 to 3.5e-14 on well-conditioned cases, with
  and without a concentrated scale.

  Rules, all measurements of the reference's own precision:
  * `opg_step_spread` (generator) is how far statsmodels' own bse move when the step is scaled
    by 0.1 or 10, about 1e-11 in ordinary cases. `tests/differential/tsa.rs` compares bse no
    tighter than twice that, and skips the field above 5%.
  * `stationary_init_error` (generator): the strict layer (llf, information criteria,
    `loglikeobs`, residuals, forecasts) is compared no tighter than ten times it, relative
    (`layer1_tol`). It is an absolute error for log-likelihood terms below 1 in magnitude, so
    ten times it is also an absolute floor for `loglikeobs` (`layer1_obs_abs`).
  * `stationary_init_resid_error` (generator): the largest absolute difference of the residuals
    between the same two filters. A relative tolerance cannot cover it, because the error is
    spread over the series while some residuals are near zero (the regenerated index 352 above:
    measured 1.8e-6, failures at residuals of 0.077 and 0.046). Ten times it is an absolute
    floor for `resid` (`layer1_obs_abs`). In the two local seed runs (1,514 cases measured) its
    median is 1e-16 and its 90th percentile 1e-13. The floor is above the existing one (1e-10,
    or 1e-6 for integrated or diffuse models) in 5 cases that are not gray: the regenerated
    index 352 and four where it is between 1.1e-10 and 1.2e-9.
  * `stationary_init_forecast_error` (generator): the same for the forecast means and the bounds
    of their 95% intervals, an absolute floor for those fields. 1.7e-6 for the regenerated index
    352, whose forecasts are near 95 and pass on the relative tolerance. In the two local seed
    runs no case that is not gray needed it; one gray case did (seed 20261222, sarimax index
    133: 676.7542 against 676.7541).
  * Failed measurements (1 of 1,515 cases: the doubling algorithm did not converge) leave the
    comparison as strict as before: a tolerance is only widened by a measurement.

  `tests/differential/regressions/` keeps the three CI cases and the regenerated index 352 with
  this metadata, checked on every `cargo test`. Each fails without the rule that covers it; the
  forecast and `loglikeobs` floors have no such case yet.
* **GLM binomial, Cauchy link, HAC (maxlags 5), n = 9, index 59.** The t value of a coefficient
  whose standard error is rounding noise: bse 1.2e-11 next to 0.24 for the largest, a variance
  2.6e-21 times the largest. From identical inputs statsmodels gives t = -7.163751e10 on the CI
  runner and -7.163641e10 on the other machine, which is also ferrometrics' value. The bse itself
  passed on its norm-wise floor (1e-12 times the largest bse); its t value now gets the same
  allowance: the exact largest change of `b / se` when `b` and `se` move by their own floors,
  `(|b| + db) / (se - dse) - |b| / se`, infinite when `dse >= se` (`t_abs_from_bse` in
  `tests/differential/common.rs`, used for GLM, Logit/Probit and the linear models; p-values
  get 0.8 times the `se` part). Entries left with an infinite floor are counted with the
  skipped fields in the run summary.

## (g) Nightly seed 20261222: statsmodels' White test loses digits the design condition does not predict

[Issue #47](https://github.com/kzcat/ferrometrics/issues/47). `het_white`, index 47 (n = 4, p = 2,
explicit constant, one column 7.4e-9 from collinear, `cond` 127.65, an outlier in x). The CI runner
of the branch run 50838035743 and another Linux machine, same inputs and pinned versions, gave
different `lm` and `fvalue`; ferrometrics is the closest to the truth. Reproduce from the run's
`differential-inputs-20261222` artifact (line 48 of `het_white.jsonl`), now committed as
`tests/differential/regressions/het_white.jsonl`.

* 60-digit reference (the auxiliary regression of `het_white` on the squares and cross products,
  solved with mpmath): `lm` 0.91094446008737. ferrometrics 0.9109445205980 (6.6e-8 relative off),
  statsmodels on the CI runner 0.9109430321060 (1.6e-6), on the other machine 0.9109443301715
  (1.4e-7). The harness tolerance was `4e-15 * cond^4` = 1.1e-6.
* The auxiliary design [1, x, x^2] has condition number 2.0e13 (`cond^2` is 1.6e4), so the error
  statsmodels makes cannot be predicted from `cond`. statsmodels' own answer for this input moves
  with the row order alone: over all 24 row permutations `lm` is between 0.9109436942 and
  0.9109447087.
* Over 1,730 well-posed cases (six seeds of 2,000 `het_white` cases, n up to 120, rank-complete
  auxiliary design, non-gray) the relative error of statsmodels' `lm` or `fvalue` against the
  60-digit reference was above 1e-12 in 215 cases and above 1e-7 in 85, up to 2.7e-2 (`cond` 5.9e6).
  The auxiliary condition number does not predict it either: the error is up to 2.1e3 times
  `eps * cond(aux)`, and far below it in most cases.
* `ref_spread` (generator, `het_white_ref_spread`): the largest relative range of `lm` and
  `fvalue` over nine presentations of the same input to statsmodels (reversed rows, six fixed
  random row permutations, reversed columns). Its error against the 60-digit reference was at most
  1.4 times `ref_spread` measured on the same machine in all 215 cases above 1e-12 (median 0.29,
  99th percentile 1.01). For index 47 `ref_spread` is 5.1e-7 and the CI runner's error 1.6e-6 to
  2.1e-6 (4 times), so a different machine can be off by several times what the same machine
  shows.
* Rule: `tests/differential/stats.rs` compares the White test no tighter than
  `10 * ref_spread` (`REF_SPREAD_FACTOR`), on top of the existing `cond2_tol(cond^2)`. A missing
  measurement leaves the comparison as strict as before. A local run of seed 20261222 (400 cases,
  all models) and of 12,000 `het_white` cases (six other seeds) has no failure.
* Not changed: the Breusch-Pagan test, whose auxiliary design is `exog` itself.

## (h) GLM HC standard errors: the IRLS weights make the Hessian far worse conditioned than the design

[Issue #21](https://github.com/kzcat/ferrometrics/issues/21), from the 0.1.0 run and still failing
on 7d3708e. GLM gaussian / inverse-power link / HC2 with `freq_weights` and `scale="X2"`, seed 302
index 423, n = 36, p = 3, explicit constant, one column 3.1e-6 from a combination of the others
except in one row with an x outlier (420), design `cond` 71. ferrometrics' `bse` were 4.9e-3 off
statsmodels' under a tolerance of 1e-6. The 0.1.0 inputs have expired; the case regenerated on a
Linux machine in the pinned environment gives the same numbers and is committed as the second line
of `tests/differential/regressions/glm.jsonl`.

* For GLM, HC1, HC2 and HC3 are all `cov_white_simple(use_correction=False)` in statsmodels
  (`GLMResults` has no `cov_HCx`), i.e. HC0 with no leverage term, as in ferrometrics: there are no
  leverages to compare. The sandwich is `H^-1 S H^-1` with `H = model.hessian(params)` (observed)
  and `S` from `score_obs / sqrt(freq_weights)`, both inverted or multiplied in floating point.
* Independent reference, 80-digit mpmath: Newton on the score to the exact MLE (4 steps, score
  norm 5e-74), then the observed-Hessian sandwich there. The `bse` are 11739.807176, 273850.93385,
  379690.77334. statsmodels is 4.6e-3 off them (4.5e-3 for the third), ferrometrics 2.1e-4 to
  3.2e-4. Both parameter vectors are 7.5e-7 off the MLE (IRLS stops on the deviance), which moves
  the exact `bse` by only 3.7e-6. The difference is rounding in the sandwich, not the fit.
* Where: the IRLS weight of a row is `freq_weight * mu^4`, and `|mu|` goes from 2.5e-9 (the
  outlier row, weight 4e-35) to 3.9, so the weighted design is the near-collinear one without that
  row (whose `cond` is 7.8e5). The condition number of the Hessian is 6.0e13, and
  `eps * cond(H)` is 1.3e-2: rounding the entries of `X' diag(w) X` alone moves its inverse by
  up to that. The same sandwich evaluated exactly on statsmodels' own floating-point factors
  (`hessian_factor`, `score_factor`) is 4.6e-3 from statsmodels' `bse` and 3.7e-6 from the MLE
  value; perturbing those factors by random relative 2.2e-16 moves it by 4e-16. The design `cond` (71) does not see any of this.
* statsmodels' answer moves with the presentation of the same input: over nine presentations
  (rows reversed, six fixed random row permutations, columns reversed) its `bse[0]` is between
  11702.2 and 11808.1. The relative range of each `bse` (`robust_ref_spread`, one per
  coefficient) is 8.8e-3 to 9.0e-3, that of each `cov_params` entry 1.8e-2
  (`robust_ref_spread_cov`, each entry divided by the larger of its own magnitude and the
  harness's `ABS_FLOOR` of 1e-12 times the largest entry).
* Over 1,501 non-gray HC0-HC3 cases (glm seeds 301-312, 1,000 cases each), against the exact
  sandwich on statsmodels' own factors (`tools/differential/glm_sandwich_ref.py`): 232 `bse`
  entries had an error above 1e-12 (4 above 1e-7: the three of index 423 and one at 1.0e-7),
  at most 1.07 times their own spread (median 0.40, 99th percentile 0.94); 1,824 `cov_params`
  entries had an error above 1e-12 (relative, with the same floor), at most 1.36 times their own
  spread (median 0.38). None of them had a spread of 0. The spreads are per entry because one number per case
  does not bound them: the largest `bse` spread of a case was up to 1.3e3 times smaller than the
  error of one of its `cov_params` entries near zero, and in seed 301 index 637 the `bse` spreads
  range over 5e4. The `bse` error was at most 6.5 times `eps * cond(H)`; the design `cond` does
  not bound it: index 423 is 4e9 times `eps * cond^2`.
* Rule: the generator records both spreads for HC0-HC3 (`robust_ref_spread` in models/genmod.py;
  not for HAC, whose estimator depends on the row order; `meta.robust_ref_spread_failed` says why
  when the measurement fails). `tests/differential/genmod.rs` compares each `bse` entry, and the
  `tvalues`, `pvalues` and confidence limits of that coefficient, no tighter than `10` times its
  spread, and each `cov_params` entry no tighter than `10` times its own (`REF_SPREAD_FACTOR`, as
  for the White test in (g)); an entry whose allowance is above 5% is skipped. Entries the spread
  does not loosen keep exactly their earlier comparison. Of the 1,501 cases this loosens the
  three `bse` of index 423 and 24 `cov_params` entries in three cases (index 423, seed 301
  index 637 and seed 304 index 508); 9 entries, all of index 423, are skipped. The parameters,
  fitted values and likelihoods of index 423 are still compared. No comparison of a
  floating-point sandwich with any reference can be tighter there than `eps * cond(H)`, 1.3e-2.
  A missing measurement leaves the comparison as strict as before.
* A local run of the 12,000 glm cases of seeds 301-312 has three failures, none of them HC and none
  touched by this rule (their cases carry no `robust_ref_spread`): seed 304 index 448
  (negative binomial / cloglog / HAC, n = 3, `params` 1.7e-3 apart), seed 305 index 77 (Tweedie /
  log, statsmodels raises on non-finite weights, ferrometrics returns non-finite `llf`) and seed 311
  index 617 (gamma / inverse-power / HAC, n = 7, a `bse` of 5e-8 next to t = 5e7, 87% apart).

## (i) `proportion_confint(method="binom_test")`: limits below 1e-4 are only as exact as `brentq`'s tolerance

statsmodels inverts the exact binomial test with `scipy.optimize.brentq` at its default absolute
tolerance `xtol=2e-12`. For a limit of 1e-11 that is 20%, so the last iterate, and with it the
branch of the "conservative" step that follows (it moves the limit down when the p-value at the
root is above alpha), depends on the last bits of the p-value that scipy computes, which
ferrometrics reproduces to about 1e-13 but not bit by bit. Two measures, both in the generator:

* `meta.low_alt` / `meta.upp_alt` (`tools/binom_roots.py`): where `|p-value - alpha| < 1e-15` at
  the root of `brentq`, the sign decides the branch and is rounding noise (an ulp of alpha is
  1e-19 to 1e-17). Both results are results of statsmodels' algorithm; the generator records the
  one it did not return (statsmodels run once as is, once with `brentq` forced to return a point
  with `func > 0`), and `tests/differential/stats.rs` accepts either. In the fixture
  `stats_proportion` this is 58 of the 272 limits of the 136 `binom_test` cases, in 43 cases with
  `nobs` up to 100 (alpha 1e-6 and `nobs` 1 gives 9.990e-7 or 1.0000000000e-6).
* `meta.ref_spread`, for a `binom_test` case with a limit in (0, 1e-4): the largest relative change
  of a limit when `xtol` is divided or multiplied by 8 (`binom_roots.xtol_spread`), the measure of
  how well statsmodels determines its own answer. `tests/differential/stats.rs` compares no tighter
  than `max(1e-7, ref_spread)` (`clamp_tol`, so a field above 5% is skipped).

Measurement: 845 `binom_test` cases with 1-39 successes (or 0-2) in `nobs` of 1e3 to 1e12 and
random alpha (three seeds of 900 draws of the model, with the draw of `(count, nobs)` replaced;
most limits are then below 1e-4). Without the `ref_spread` rule one case fails
(seed 5 index 349: count 1, nobs 588274148228, alpha 0.001, upper limit 1.7499816e-11 against
1.7517784e-11, relative difference 1.0e-3, `ref_spread` 2.0e-2: the difference is 0.05 times
`ref_spread`); with it none. 516 of the 845 cases have a `ref_spread` above 1e-7, so the rule
loosens the comparison for most of them, and 844 of the 845 agree to 1e-7 without it. In the
standard draw (`nobs` up to 1e6) a limit below 1e-4 is rare (count 1 to 2 and a small alpha).

## (j) GLM with the cloglog link fitted at mu -> 1: the parameters can be rounding noise

[Issue #71](https://github.com/kzcat/ferrometrics/issues/71), from the local run of glm seeds 301-312
in (h). Negative binomial (alpha 0.84) / cloglog / HAC, seed 304 index 448: an intercept and
`y = (0, 2, 1)`. ferrometrics' `params[0]` was 4.299321, statsmodels' 4.292021 (7.3e-3 apart, 1.7e-3 relative);
both report convergence after 3 iterations, and every other field agrees (`df_resid` is 2, so the
covariance fields are not compared).

* No finite MLE. With an intercept only the score is zero where `mu = mean(y) = 1`, and the
  cloglog mean `1 - exp(-exp(b))` reaches 1 only as `b -> inf`. 60-digit mpmath: the deviance
  decreases strictly towards its limit 1.82507905577858920; its derivative is -9.2e-6 at `b = 2`,
  -2.3e-16 at 3, -7.4e-62 at statsmodels' answer and -2.6e-62 at ferrometrics'; the two deviances
  differ by 4.7e-61. In float64 `mu` is exactly 1.0 for every `b` above 3.63.
* Where the digits go: statsmodels' `CLogLog` clips `mu` to `1 - eps` in `deriv`, so the working
  response `eta + g'(mu) (y - mu)` holds terms of `+-g'(1 - eps) = +-1.2e14` that cancel; their
  rounding, `eps * 1.2e14 = 0.028`, is what the weighted least-squares step returns as the
  parameter. statsmodels disagrees with itself at that level: its last IRLS iterate (`lstsq`) is
  4.290868, the parameter it reports (the final WLS refit with `pinv` on the same working response)
  4.292021, and over the six orders of the three rows it reports 4.289574 to 4.305616 (1.6e-2).
  ferrometrics' 4.299321 is inside that range. Neither answer is better: the IRLS deviance that
  the stopping rule compares is the same float at statsmodels' last two iterates (0.2093533), which
  is why it stops after 3. The family's alpha is the same on both sides; the link has none.
* Not a cut-off on `mu`. Seed 312 index 210 (negative binomial / cloglog / HC0, 47 rows, two
  columns) also has fitted means that round to 1, yet statsmodels' parameters are the same to 1e-15
  over seven row orders and ferrometrics agrees: the rows at the clip have IRLS weights of order
  `1 / g'^2 = 1e-28`, so their working-response rounding does not reach the parameters. Whether it
  does depends on the weights of the other rows. A gray rule at `1 - max(mu) < 1e-10` (an earlier
  revision of this change) would have hidden that case too.
* Rule, a per-case measurement: for a non-binomial family with the cloglog link (the only link
  with a mean below 1 that the draw gives a family whose mean is not bounded by 1) and
  `1 - max(mu) < CLOGLOG_NEAR_ONE = 1e-10` (models/genmod.py; the working-response term is
  `g'(mu) = 1 / (d |ln d|)` at `1 - mu = d`, 4e8 at `d = 1e-10`), the generator records
  `params_ref_spread`, the absolute range of each statsmodels parameter over the case and the seven
  row orders of `robust_ref_spread` (the GLM parameters do not depend on the row order).
  `tests/differential/genmod.rs` allows each parameter `REF_SPREAD_FACTOR` (10, as for the other
  spreads; a different arithmetic, such as ferrometrics', is not one of the eight orders) times its
  spread, absolute; the t statistics, p-values and confidence limits keep their comparison.
  Index 448: spread 1.36e-2, the difference 7.3e-3 is 0.54 times it; index 210: 2.5e-15 and
  3.1e-15, below the existing floor of 1e-8, so nothing changes. Both are kept as regression
  lines. Where the measurement fails, the comparison stays as strict as before.
* Over the 12,000 glm cases of seeds 301-312: 108 are a non-binomial family with the cloglog link,
  102 with statsmodels results (statsmodels raised in the other 6), 58 of these 102 with `1 - max(mu)` below 1e-10 (57 at 0 or at the
  clip, one at 4.3e-11), and 56 of the 58 gray already (diverging or chaotic IRLS paths). The two
  others are index 448 and seed 312 index 210. A local run of seeds 304 and 312 with the new
  generator has no mismatch (seed 304: 808 pass, was 807 and one mismatch). Index 448 and seed 312
  index 210 are the third and fourth lines of `tests/differential/regressions/glm.jsonl`.

## (k) GLM HAC standard errors: a variance that is exactly zero, and the spread of the HAC sandwich

[Issue #73](https://github.com/kzcat/ferrometrics/issues/73), from the local run of glm seeds 301-312
in (h). Gamma / inverse-power / HAC (Bartlett, `maxlags` 7), seed 311 index 617: n = 7, an intercept
and a 0/1 column that is 0 only in the first row, var weights, a fixed scale. `bse[0]` was 3.93e-7
in ferrometrics and 5.18e-8 in statsmodels (87% apart), next to `bse[1]` = 0.78 on which both
agree.

* The exact value is 0. The first row alone determines `params[0]` (its fitted mean equals its
  `y`), so its score is zero at the MLE, and the other six rows have `x = (1, 1)`: the HAC middle
  matrix is `sigma (1, 1)' (1, 1)`, and `H^-1 (1, 1)' = (0, 1 / W)`, so `cov_params[0, 0]` and
  `cov_params[0, 1]` are 0. 60-digit mpmath (Newton on the score to 6e-61, then the sandwich as
  `cov_hac_simple` defines it, observed Hessian and `score_obs`): `bse = (0, 0.7805991288)`. At
  statsmodels' own float parameters, 5.8e-15 off the MLE, the exact sandwich gives `bse[0]` =
  5.8e-15. Both 3.9e-7 and 5.2e-8 are rounding: `cov_params[0, 0]` is 2.7e-15 in statsmodels
  and 1.5e-13 in ferrometrics, 20 and 1,100 times `eps` times the largest entry (0.61),
  both below the harness's absolute floor for `cov_params`, but `bse = sqrt(cov)` turns that floor
  into 1e-6 relative to the largest `bse`.
* Why `robust_ref_spread` (h) did not cover it: it was measured for HC0-HC3 only, because the HAC
  estimator depends on the row order. statsmodels' own `bse[0]` moves from 5.2e-8 to 3.1e-7 with
  the rows reversed and to 3.1e-15 with rows and columns reversed; with the columns reversed or
  the design multiplied by 3 the variance comes out negative (`bse` NaN), which the measurement
  treated as a failure.
* Rule: the generator now records the spreads for HAC as well, over the presentations under which
  the HAC estimator is the same number in exact arithmetic: rows reversed (its lag sums
  `sum_t x_t x_{t-l}' + x_{t-l} x_t'` are symmetric in time), columns reversed, both, and the
  design multiplied by 3 and by 0.7 (`bse` and `cov_params` scaled back). The scaled designs are
  needed: with the three reorderings alone, seed 304 index 501 (an intercept, a uniform kernel and
  a middle matrix that is 0 in exact arithmetic) rounded identically, spread 0, while its `bse`
  was 1.2e-4 off the exact sandwich on statsmodels' own factors; with them the spread is 2.1e-4.
  A presentation in which a variance comes out negative (a negative diagonal of `cov_params`)
  gives that `bse` the spread 1: the presentations are equal in exact arithmetic, so a sign
  opposite to the case's own positive variance puts its rounding error at half its size or more,
  whatever the exact value (a uniform kernel can make it negative; then statsmodels' own `bse` is
  NaN and the case is gray). Its `cov_params` entries keep their measured spread.
  HC0-HC3 keep their nine presentations, and none of their 1,501 non-gray spreads changed.
* Measurement (`tools/differential/glm_sandwich_ref.py --hac`, the exact sandwich on statsmodels'
  own factors, now with the kernel, the lags and `use_correction`), over the 813 non-gray HAC cases
  of seeds 301-312, all of which now carry the spreads: 154 `bse` entries had an error above
  1e-12, none of them with a spread of 0; apart from the two of spread 1 (index 617 and seed 301
  index 519, a variance that is 0 up to rounding: `bse[1]` 1.9e-10 next to 0.032, the exact
  sandwich on statsmodels' factors 2e-18), each was at most 0.97 times
  its own spread (median 0.39). 1,192 `cov_params` entries had an error above 1e-12, at
  most 0.99 times their own spread, none with a spread of 0. The two entries of spread 1 are
  skipped by the harness (an allowance of 10 is above 5%).
* Effect in the harness (`REF_SPREAD_FACTOR` 10, as for HC): of the 813 cases the spreads loosen
  7 `bse` and 45 `cov_params` entries in five cases (seed 302 index 240, 306 index 530, 309 index
  551, 311 index 617 and 312 index 214) and skip 1 `bse` and 3 `cov_params` entries, all of index
  617, with its `tvalues`, `pvalues` and confidence limits. Its parameters, fitted values,
  likelihoods and `bse[1]` are still compared. A local run of the 12,000 glm cases of seeds
  301-312 with the new generator: index 617 passes, the only failures are seed 304 index 448
  (#71) and seed 305 index 77 (Tweedie, statsmodels raises on non-finite weights), as before; no
  new failure. The case is kept as the third line of `tests/differential/regressions/glm.jsonl`.

## (l) GLM: statsmodels rejects the whole input because of a row that has weight 0

[Issue #72](https://github.com/kzcat/ferrometrics/issues/72), from the local run of glm seeds 301-312
in (h). Tweedie (`var_power` 3) / log, seed 305 index 77: n = 6, three columns with an x outlier in
row 3, frequency weights `(1, 1, 1, 0, 2, 5)`. statsmodels raised `NaN, inf or invalid value detected
in weights`; `Glm::fit` returned a fit, which the harness counted as a failure (statsmodels raised,
Rust `Ok` with non-finite `llf`).

* statsmodels is the one that is off. Its IRLS passes `iweights * n_trials * family.weights(mu)`
  to `_MinimalWLS(..., check_endog=True, check_weights=True)` (statsmodels/regression/_tools.py),
  which raises when `sqrt(weights)` or the working response is not finite, for every row, also for
  one that has weight 0. Row 3 (weight 0, the outlier) has `mu` falling to 2e-109 during IRLS; the
  Tweedie variance `mu**3` underflows to 0, `family.weights(mu)` is `inf`, and `0 * inf` is NaN.
  A row with weight 0 does not take part in the fit. statsmodels' fit of the same input without
  that row converges (28 iterations; params 0.4220461, -12.5936502, -2389.89581), and
  `Glm::fit` on the full input gives the same numbers. `llf` is NaN in both (the exact Tweedie
  likelihood for `var_power = 3`, `GlmResults::llf`), which the generator already drops for Tweedie
  (`tweedie_llf_dropped`).
* Rule, in the generator: when statsmodels raises one of the two messages of `_MinimalWLS`
  (`weights` or `endog`; `ZERO_WEIGHT_REFIT_ERRORS` in models/genmod.py) and some row has a zero total
  weight, `freq_weights * var_weights` (the `iweights` statsmodels multiplies into the weights;
  `n_trials` of a binomial count is at least 1), the generator fits statsmodels again on the rows
  with a nonzero weight. If that succeeds, it is the expected result of the case, and
  `meta.sm_refit_without_zero_weight_rows` (the number of rows left out) and `meta.sm_refit_error`
  (the first message) record it. If it raises too, the case stays as before, with statsmodels'
  error. Every expected field keeps its length: `fittedvalues` of the rows left out come from
  `predict` of the refit on the full design with the case's own offset and exposure (on the rows
  kept, `predict` and `fittedvalues` are identical, relative difference 0 in the three cases
  below), and `nobs`, which counts the rows of the input (5 in the refit, 6 in the input), is the
  input's. The other fields (`df_resid` and the likelihoods use the sum of the frequency weights,
  the deviances and `pearson_chi2` are weighted sums) do not depend on rows of weight 0. The
  design's `cond` and `rank`, the spread measurements (`robust_ref_spread`, `params_ref_spread`) and
  the boundary rule (`meta.boundary`, which looks at the fitted means) use the rows that took part in
  the fit; a mean of 2e-109 in a row that is not in the fit is an extrapolation, not a boundary
  of the fit, and without that the case was gray.
* How often. In the 12,000 glm cases of seeds 301-312, statsmodels raised one of the two messages in
  748 (719 `weights`, 29 `endog`); 73 of them (57 in seeds 301-308) have a row of weight 0 (68
  `weights`, 5 `endog`); the refit succeeds in 3: seed 305 index 77 (non-gray), seed 301 index 372
  (binomial / logc / HAC, `endog`; gray: a design that is collinear up to rounding noise, and
  HAC with weight 0) and seed 303 index 338 (Poisson / log / HAC, gray: diverging coefficients
  of 1e9). The 70 others raise without the rows too. The other 11,997 cases are byte for byte the
  same as with the generator before this change (the 12 seeds generated with both).
* Effect in the harness: seed 305 index 77 passes (it was the one failure of seed 305), and a run of
  all 12 seeds has no failure; the gray count grows by the one case of seed 301 that is now
  compared (and printed) instead of counted as `statsmodels raised, Rust Err`. Changing one field of
  the case's expected values by hand in a scratch copy makes it fail: `params[0]` or `params[1]`
  by 1%, `fittedvalues` of a row that took part by 1e-4 (relative),
  `deviance` and `nobs` by 0.1%. A value of the row left out (2e-109) is below the field's
  absolute floor, as in every case: it is not compared more tightly than that floor. Seed 305
  index 77 is the sixth line of `tests/differential/regressions/glm.jsonl`.

## (m) SARIMAX at a nearly defective transition matrix: statsmodels' numbers are not a reference

[Issue #79](https://github.com/kzcat/ferrometrics/issues/79), nightly seed 20261221 index 87:
SARIMAX (2,0,1)x(1,0,0,3), n = 129. statsmodels' fit stays at its start parameters
(`sm_converged` false); the AR polynomial has a root 4e-8 inside the unit circle, the seasonal factor
one at 2.3e-7, so the 5 x 5 transition matrix has three eigenvalues within 2e-7 of the unit circle and
is nearly defective. `Sarimax::fit` returned an error.

* ferrometrics. `solve_discrete_lyapunov` (doubling) squared `A` until `A^(2^k)` overflowed. The
  overflowed increment was NaN, the `fold` that takes its maximum ignores NaN, so `imax == 0.0` passed
  the convergence test and the function returned `Some(x)` with `inf`/`NaN` in `x`. It now treats a
  non-finite increment as failure and falls back to the Kronecker system `(I - T (x) T) vec(X) =
  vec(Q)` solved in double-double arithmetic (about 32 digits; the condition number of the system is
  4e21). Real evaluations only: the complex-step scores of the OPG covariance do not use it, so the
  covariance is `NaN` there as at a unit root (#69; its test asserts that, and the doubling-only
  behaviour was kept for it). Checked against a 120-digit mpmath solve of the same system for the same f64 entries:
  the five diagonal entries (7.6e17, 5.2e16, 1.2e4, 7.6e17, 5.2e16) agree to better than 1e-9
  (`near_defective_matrix_is_solved_in_double_double` in src/tsa/statespace.rs).
* statsmodels. Its bilinear solver is 12% off that exact solution (largest entry, relative to the
  largest), the log-likelihood it returns (-38.34 default fit, -38.28 best) is not the one of an
  exactly initialized filter (-131.5 from a 100-digit Kalman filter, -134.5 in ferrometrics), and its
  forecast variances are negative (-1.5e5 to -1.8e5). The issue's acceptance criterion "log-likelihood
  at least as high as statsmodels'" is therefore not meaningful here; the test asserts a result, finite
  numbers and positive forecast variances instead (`tests/parity_tsa_diff_sarimax_near_defective.rs`).
* Open at the time (fixed by (o)). The initialization is extremely sensitive to the last bit of a
  parameter (a relative change of 1e-16 moves a first-state variance of 7.6e17 by 1e-16 * 4e21), and
  the real-arithmetic Kalman filter loses all digits of the forecast error variance after the first
  states have 1e18 variance: at one ulp from the case's parameters `F_4 = -14.0` where the true value
  is positive, and the log-likelihood is NaN. The case stays gray in the harness
  (`stationary_ill_conditioned`).

## (n) Nightly seed 20261224: statsmodels' approximate diffuse filter loses sigma2 to one rounding unit of the prior

[Issue #96](https://github.com/kzcat/ferrometrics/issues/96), nightly run 51565721590, sarimax index 259:
SARIMAX (1,0,2) with `trend="c"`, `enforce_stationarity=False`, n = 43, a constant plus noise, so
statsmodels' `sigma2` is 8.36e-7. Three log-likelihood terms differed by up to 5.9e-6 (relative).
Not a ferrometrics bug in this case; the harness had no rule for it.

* **The reference is off.** A 60-digit Kalman filter of statsmodels' own state-space matrices and
  approximate diffuse initialization (`a0 = 0`, `P0 = 1e6 I`) gives, for the log-likelihood terms
  (t = 3 to 8, error against it): statsmodels -9.4e-7, 2.7e-5, -1.3e-5, 1.7e-6, -2.5e-6, -2.9e-7;
  ferrometrics and statsmodels with `use_exact_diffuse=True` at most 6.7e-13. With
  `enforce_stationarity=False` every state gets the prior variance 1e6 against an innovation
  variance of 8.4e-7, a ratio of 1.2e12, so one rounding unit of the prior (2^-33 = 1.2e-10 for
  1e6) is 1.4e-4 of `sigma2`. After the update at t = 2 statsmodels' filtered variance of
  the observed state is 1.164e-10 where it is 0 in exact arithmetic, and the residue propagates.
  Multiplying the prior 1e6 by 1 + 2^-30 removes it: the error depends on the bit pattern of the
  prior. The existing rule `diffuse_ill_conditioned` (integrated models with `sigma2 < 1e-3`) did
  not apply, and `stationary_init_error` measures the stationary block, which this model lacks.
* **ferrometrics is not generally better than statsmodels here.** Both implement the approximate
  prior in float64 and both lose digits in the same way, with different rounding. Against the
  40-digit reference on 14 measured cases (log-likelihood terms after the burn-in; seed
  20261224, arima and sarimax, `sigma2` 6.5e-8 to 7.1e-4) ferrometrics' error was at most that of
  statsmodels' approximate filter in every case, equal to it to two digits in 5 of them
  (sarimax 300 and 349: 2.6e-5 and 5.4e-5 for both), and from 1.5e-13 (index 259) to 4.3e-4
  (sarimax 129) in the others; statsmodels' exact diffuse filter was within 1.2e-8 of it in 11
  and 4.1e-8, 9.3e-7 and 2.4e-6 off in the other three (table (c) below). So the comparison cannot
  be tight where the approximate filter is ill-conditioned: the two float64 filters differ by about their rounding errors, which the
  exact filter measures.

### The measurement: `diffuse_init_error`

`diffuse_init_error` in `tools/differential/models/tsa.py` runs statsmodels' default model and
the same model under its exact diffuse initialization (`use_exact_diffuse`, set through the
attribute and `initialize_default()` because `ARIMA` does not take it in the constructor; burn-in 0)
at statsmodels' parameters, and records, like `stationary_init_error`, the largest absolute value of
a combination `R` taken entry by entry (the exact filter alone is a reference for the rounding of
the approximate filter only up to the difference between the two *models*, see (a)). With
`D(kappa) = approximate filter at prior variance kappa - exact filter`, `R = D(1e6) - D(1e5) / 10`,
where the second approximate model has the prior variance set through `initialize_default` and
the same burn-in. In exact arithmetic every term of the approximate model is analytic in
`1/kappa`: `L(kappa) = L_exact + a1 / kappa + a2 / kappa^2 + ...`, so `R` has no `a1` term; the
rounding `r(kappa)` of the float filter scales like `eps * kappa / sigma2`, so
`R = r(1e6) - r(1e5) / 10 - 9e-12 a2 + ...` keeps the realization of `r(1e6)` (the part
`r(1e5) / 10` is about `r(1e6) / 100`) and leaves only the second-order model difference.

* `diffuse_init_error`: the largest `R` over the log-likelihood terms after the burn-in, relative
  to max(|exact term|, 1);
* `diffuse_init_resid_error`: the largest `R` over the residuals from the burn-in on (absolute).
  The residuals of the diffuse periods are not measured: there the two filters differ by the
  difference between the models (up to 1.5e-7 in the 197 cases below the threshold), while the
  approximate filter's own error is at most 1.3e-12, below the harness's absolute floors (1e-6
  for models with a burn-in above 1 or integration, 1e-10 otherwise);
* `diffuse_init_forecast_error`: the same for the forecast means and the bounds of their 95%
  intervals;
* `diffuse_init_error_failed`: the reason, when the measurement raises. The one failure seen was
  an exact diffuse phase longer than the burn-in (22 against 12 periods, a seasonally
  differenced model with missing values early on), where the terms between the two cannot be
  paired. Outside the measured range, and for a failure, the comparison stays as strict as before.
  Since (u) such a case is measured: only the periods of that stretch whose observation is still
  diffuse are left out.

It is measured when the case has approximate diffuse states (`loglikelihood_burn > 0`), a scale that
is not concentrated (the filter then runs at scale 1) and `sigma2 <= 3e-3`
(`DIFFUSE_SIGMA2_MAX`). `tests/differential/tsa.rs` uses, in each rule that used a
`stationary_init_*` measurement (`layer1_tol`, and the absolute floors of `resid`, the forecasts and
`loglikeobs`), the larger of it and the matching `diffuse_init_*`, with the factor 10 as before.
Of 3,407 arima and sarimax cases of five seeds, 217 are measured and the rule raises the
tolerance of the strict-layer fields in 185 of them (1,843 of 1,850 fields; median 331 times, up to
3e5 times; in 2 of them it exceeds 5% and the fields are skipped); the other 3,222 are untouched.
Without the combination (the difference `D(1e6)` alone, the first version of this section) it was
186 cases and a median of 356 times.

### Validation

Reference: a 40-digit Kalman filter of statsmodels' state-space matrices and its approximate
initialization at statsmodels' own parameters, with the two things that matter for a comparison.
Missing observations skip the update (term 0). Time-invariant models use statsmodels' (and
ferrometrics') steady-state shortcut: once the sum of squared changes of the predicted covariance
is below 1e-19 the covariance and F stay fixed. Without replicating it the reference differs from
both filters by 1e-3 to 1e-2 from the converged period on (sarimax index 202: 1.1e-2 without, 1.4e-4
with; the exact filter 2.5e-14), which is the shortcut, not rounding. 712 cases of arima and
sarimax with approximate diffuse states, seeds 20261220 (245 arima and 166 sarimax cases),
20261221, 20261222, 20261223 (400 each) and 20261224 (the CI inputs), at most 20 states,
`sigma2` from 1e-8 to 1e2 (above 2e-2 every third case); cases that are gray for another reason
(not converged, near-unit-root stationary initialization) are left out (87). `T` is the true error
of statsmodels' approximate filter against that reference, `R` the measure (`D` is the difference
between the filters before the combination):

| sigma2 | cases | log-likelihood terms: R max / T max / largest T:R | residuals: R max / T max | forecasts: R max / T max |
|---|---|---|---|---|
| up to 1e-6 | 52 | 1.7e-02 / 1.7e-02 / 1.1 | 8.8e-07 / 8.9e-07 | 1.4e-06 / 1.4e-06 |
| 1e-6 to 1e-5 | 70 | 2.0e-04 / 2.0e-04 / 1.1 | 3.7e-07 / 3.7e-07 | 9.1e-08 / 9.1e-08 |
| 1e-5 to 1e-4 | 26 | 7.3e-05 / 7.5e-05 / 1 | 6.5e-08 / 6.5e-08 | 4.5e-07 / 4.6e-07 |
| 1e-4 to 1e-3 | 39 | 2.1e-05 / 8.3e-07 / 1.1 | 4.7e-07 / 7.1e-09 | 4.3e-09 / 4.3e-09 |
| 1e-3 to 3e-3 | 10 | 1.3e-07 / 1.3e-07 / 1 | 3.5e-09 / 3.6e-09 | 9.3e-11 / 9.3e-11 |
| 3e-3 to 1e-2 (not measured) | 14 | 8.1e-06 / 1.9e-08 / 1 | 1.8e-09 / 1.8e-09 | 1.5e-09 / 1.5e-09 |
| 1e-2 to 0.1 (not measured) | 20 | 3.6e-04 / 4.2e-09 / - | 9.5e-10 / 6.7e-10 | 1.3e-10 / 1.3e-10 |
| 0.1 to 1 (not measured) | 105 | 2.9e-01 / 1.7e-10 / - | 8.3e-01 / 1.5e-10 | 2.5e-02 / 2.5e-11 |
| 1 to 10 (not measured) | 311 | 1.7e-01 / 1.3e-10 / - | 2.1e-03 / 5.3e-10 | 4.9e-04 / 3.1e-10 |
| above 10 (not measured) | 65 | 1.6e-02 / 5.9e-12 / - | 8.4e-02 / 6.1e-10 | 1.1e-03 / 2.7e-10 |

* **(a) The threshold.** Below 3e-3, `R` is at least 1/1.11 of the true error `T` in every case
  where `T` exceeds 1e-8 (170 cases; log-likelihood terms; 1/2.1 where `T` exceeds 1e-10, 182
  cases), and for residuals and forecasts over 1e-9 (138 and 34 cases) 1/1.11 as well. Ten times it
  covers the error with a margin of at least 9.0: the smallest of `max(1e-7, 10 R) / T`, which
  is also the smallest for residuals and forecasts against their floors. The difference `D`
  alone was 1/1.8 at worst (margin 5.6). Above 3e-3 the true error is at most 1.9e-8
  (log-likelihood terms), 1.8e-9 (residuals) and 1.5e-9 (forecasts), below the strict tolerance
  1e-7. `R` is still at least 1/1.02 of it there (`D` was 1/16 at 4.3e-3: arima (0,1,1), seed
  20261223 index 368, `T` = 1.8e-8 and the exact filter's own distance from the reference
  1.8e-8, so `D` = 1.1e-9; `R` = 1.8e-8), but it is mostly second-order model difference: up to
  0.29 for log-likelihood terms, and 71 of the 75 cases above the threshold that it would loosen
  have `R` over ten times `T`. The range is therefore not extended. The first estimate of the
  crossover, `sigma2 = 1e6 * sqrt(eps) = 1.5e-2`, is too high; 3e-3 is the largest round value
  below which `T` is above 2e-8 in some case (3.5e-8 at 2.5e-3) and above which it never is.
  The true error of the approximate filter is at most 6.6 times `eps * 1e6 / sigma2` in the 197
  cases below the threshold (at most 0.9 times for `sigma2 >= 1e-4`).
  Statsmodels' exact filter is the reference only up to the model difference: in 162 of the 197
  cases below the threshold it is within 1e-8 of the 1e6-prior reference, in the others it is up
  to 6.6e-4 away (nearly non-invertible MA parts and near-unit roots).
  The forecast variances, which the tolerance also covers although they are not measured, were
  never above 0.34 of it (relative true error of the approximate filter against the tolerance
  `max(1e-7, 10 R)`, over the 197 cases; 50 of them above 1e-8). `bse` has its own tolerance and is
  not widened.
  **Over-loosening.** Of the 171 cases where the rule loosens (10 R > 1e-7), 3 have a measure over
  ten times the true error (9 of 175 with `D`): arima index 333 of seed 20261221
  (R = 2.1e-5, T = 1.8e-8; the exact filter is 6.6e-4 from the 1e6 prior), sarimax index 203 of
  that seed (R = 6.5e-7, T = 1.8e-16; with `D` 1.1e-4, and the residual measure 4.7e-7 instead of
  58) and sarimax index 37 of seed 20261223 (R = 1.5e-7, T = 6e-14). They are compared looser
  than needed. What is left in them is the second-order model difference (an `a2` term of an
  ill-conditioned model), which a third prior variance could take out; that is not done here.
* The exact diffuse filter as a reference, by kind of case (below the threshold; cases with an
  exact-filter error below 1e-8 of the 197): ARIMA 76 of 96, SARIMAX 86 of 101; missing values 26
  of 28, exog 43 of 46; trend `c` 15 of 18, `t` 38 of 43, `ct` 13 of 16, `n` 70 of 86, none 26 of 34;
  seasonal differencing 20 of 21; integrated 155 of 187. No kind of case is systematically off; the others
  are the model-difference cases above. For SARIMAX the attribute and `initialize_default()` give the
  same terms to the bit as the constructor's `use_exact_diffuse=True` (47 of 47 measured cases of
  two seeds). Trends and exog are in the intercepts, not in the states, so the diffuse states are
  the differencing states and, without `enforce_stationarity`, the ARMA states.
* **(b) The harness.** The rule (with `R`) is checked with the real harness on the five seeds, each run once
  with the case's `diffuse_ill_conditioned` gray flag removed (so that a mismatch counts) and
  without the new measurements (the rule of main), and once with them. Failures, without and
  with: seed 20261220 1 and 0, 20261221 11 and 0, 20261222 11 and 0, 20261223 5 and 0, 20261224 9
  and 0; 37 and 0 in all. Of the 37, 36 are integrated models of the `diffuse_ill_conditioned`
  gray rule (103 such cases in the five seeds, all measured, none failed), so the measurement
  covers what that rule hid; the rule was removed afterwards (issue #98, below). 1 is index 259. Cases that stay gray
  for other reasons showed 50 mismatches without the measurements and 3 with them. A full local
  run on the CI inputs of seed 20261224 (all 28 models, the new meta added to arima and sarimax):
  no failure.
* **(c) Who is right.** Seed 20261224, `sigma2` 6.5e-8 to 7.1e-4, error against the 40-digit
  reference (log-likelihood terms after the burn-in, relative; residuals and forecasts absolute):

| case | sigma2 | measure | log-lik: statsmodels / exact / ferrometrics | resid: statsmodels / exact / ferrometrics | forecasts: statsmodels / exact / ferrometrics |
|---|---|---|---|---|---|
| sarimax 259 | 8.4e-07 | 5.8e-06 | 5.9e-06 / 1.5e-13 / 1.5e-13 | 1.1e-08 / 3.7e-16 / 3.7e-16 | 1.1e-16 / 1.1e-16 / 1.1e-16 |
| sarimax 202 | 1.6e-07 | 2.5e-05 | 2.5e-05 / 4.5e-15 / 1.3e-05 | 9.8e-08 / 1.6e-17 / 5.1e-08 | 2.4e-09 / 8.9e-19 / 1.3e-09 |
| sarimax 300 | 1.1e-07 | 2.7e-05 | 2.6e-05 / 1.5e-11 / 2.6e-05 | 1.2e-08 / 6.0e-14 / 1.2e-08 | 2.0e-09 / 3.0e-16 / 2.0e-09 |
| sarimax 368 | 3.6e-06 | 1.7e-06 | 1.7e-06 / 1.2e-13 / 1.2e-06 | 2.9e-10 / 4.9e-16 / 2.0e-10 | 6.5e-18 / 1.3e-18 / 3.9e-18 |
| sarimax 182 | 1.9e-06 | 4.1e-05 | 4.1e-05 / 2.0e-14 / 1.3e-05 | 5.7e-13 / 1.1e-16 / 1.9e-13 | 1.0e-16 / 1.0e-16 / 1.0e-16 |
| sarimax 349 | 6.5e-08 | 5.5e-05 | 5.4e-05 / 4.7e-15 / 5.4e-05 | 2.6e-09 / 6.8e-18 / 2.6e-09 | 2.9e-19 / 2.9e-19 / 1.6e-19 |
| sarimax 129 | 1.5e-07 | 1.7e-03 | 1.7e-03 / 1.2e-08 / 4.3e-04 | 5.3e-07 / 3.4e-12 / 2.4e-07 | 3.2e-12 / 4.9e-16 / 7.9e-11 |
| arima 55 | 3.3e-06 | 3.5e-06 | 3.6e-06 / 6.6e-13 / 9.4e-08 | 3.5e-08 / 7.3e-15 / 9.2e-10 | 1.9e-10 / 5.2e-17 / 5.0e-12 |
| arima 289 | 9.7e-07 | 4.1e-06 | 4.1e-06 / 2.4e-06 / 4.1e-06 | 1.8e-08 / 1.9e-08 / 1.8e-08 | 4.4e-11 / 2.3e-11 / 4.4e-11 |
| arima 372 | 3.2e-07 | 1.2e-04 | 1.2e-04 / 9.3e-07 / 3.9e-05 | 7.3e-08 / 8.8e-09 / 2.3e-08 | 1.3e-07 / 2.2e-12 / 4.1e-08 |
| arima 373 | 1.5e-06 | 1.0e-05 | 1.0e-05 / 8.7e-12 / 1.6e-06 | 4.9e-08 / 6.8e-14 / 7.5e-09 | 1.7e-17 / 1.7e-17 / 1.7e-17 |
| arima 341 | 1.9e-05 | 3.0e-06 | 2.9e-06 / 4.8e-13 / 2.9e-06 | 3.7e-09 / 9.9e-15 / 3.7e-09 | 3.5e-18 / 2.8e-18 / 7.0e-18 |
| arima 351 | 1.7e-06 | 3.2e-08 | 3.5e-08 / 1.3e-11 / 3.5e-08 | 7.6e-11 / 6.5e-13 / 7.6e-11 | 8.9e-17 / 4.7e-17 / 8.9e-17 |
| sarimax 44 | 7.1e-04 | 9.3e-08 | 9.4e-08 / 4.1e-08 / 4.1e-08 | 1.6e-09 / 3.5e-09 / 6.9e-10 | 7.0e-12 / 2.0e-12 / 3.1e-12 |

  The same inputs give the same measurement from `gen.py` as from the annotation of existing
  case files used above (4 of 4 cases regenerated).

`tests/differential/regressions/sarimax.jsonl` keeps the CI line of index 259 with the new meta
(`skip_end_to_end`, `source`); `differential_regressions` now expects 2 sarimax cases and fails
without the rule (1 mismatch).

### The `diffuse_ill_conditioned` gray rule is removed (issue #98)

The generator no longer sets `meta.gray` for an integrated model with `sigma2 < 1e-3`; the key
`diffuse_ill_conditioned` stays in the meta as a note. Those cases are compared on every field:
the strict layer with the tolerance of ten times `diffuse_init_error` (and the matching residual
and forecast floors), `bse` with its own rules, and the end-to-end layer. An integrated model with
`sigma2 < 1e-3` always has approximate diffuse states and a scale that is not concentrated, so it
is always inside the measured range (`sigma2 <= 3e-3`).

Check: the whole harness (all 28 models, 400 cases each) on GitHub, one run of the branch per seed,
nothing gray for this reason and no mismatch:

| seed | arima: pass / mismatch / gray | sarimax: pass / mismatch / gray | all other models |
|---|---|---|---|
| 20261220 | 400 / 0 / 0 | 398 / 0 / 2 | no failure |
| 20261221 | 400 / 0 / 0 | 399 / 0 / 1 | no failure |
| 20261222 | 400 / 0 / 0 | 400 / 0 / 0 | no failure |
| 20261223 | 400 / 0 / 0 | 400 / 0 / 0 | no failure |
| 20261224 | 399 / 0 / 1 | 400 / 0 / 0 | no failure |
| 20261225 | 399 / 0 / 1 | 399 / 0 / 1 | no failure |

All six runs ended `success` (mismatches 0, panics 0 in every model). The six gray arima and sarimax
cases are gray for other reasons: statsmodels' own fit did not converge (`sm_converged` false:
sarimax 76 and 190 of seed 20261220, sarimax 87 of 20261221, sarimax 70 of 20261225) or the draw
is near the stationarity boundary (`e2e_boundary`: arima 331 of 20261224, arima 133 of 20261225).
Only sarimax 76 is integrated; regenerated, its meta has no `diffuse_ill_conditioned` (its
`sigma2` is not below 1e-3) and `diffuse_init_error` is not measured.
Seeds 20261220 to 20261224 are the five of the validation above, where the 103 cases of the old
rule passed the strict layer; this run adds `bse` and the end-to-end layer for them, and a sixth
seed. A run that passes reports only its gray cases, so the number of cases that the rule used to
hide is not in these artifacts (103 in the five seeds, from (b) above, not counted for 20261225).
Where a measurement fails (`diffuse_init_error_failed`), the comparison is as strict as it was
for any other case, and the case would show as a mismatch; none did.

## (o) The Kalman filter at a huge stationary initial covariance: double-double above 1e9 sigma2

[Issue #94](https://github.com/kzcat/ferrometrics/issues/94), the open point of (m). Reference:
`tools/differential/kalman_mpref.py`, a 100-digit Kalman filter of SARIMAX (p,0,q)x(P,0,Q,s)
without trend, with the float64 transition entries, the exact stationary initialization (Kronecker
system solved in mpmath) and the steady-state shortcut. (Read the data as doubles: a decimal string
such as `"3413.938..."` taken as an exact decimal moves the log-likelihood by about 1e-10 here.)

* Cause. Near a unit root, or at the nearly defective matrix of (m), the initial covariance has
  entries of `r = max P0_ii / sigma2` times `sigma2` whose Schur complements (the forecast error
  variances after the first observations) are of the size of `sigma2`. The update `P - K F K'`
  subtracts the large entries, so an `f64` filter loses `eps * r` of them. The arithmetic of the
  filter is not the only problem: rounding the *exact* initialization of the point of (m) at one ulp
  (`ar.L2 = -0.2617187620922224`, `sigma2` of #79) to `f64` and running the 100-digit filter from it
  gives `F_4 = -9.0` (exact: 0.0179) and a complex log-likelihood.
* Candidates at that point, against the reference llf -131.5209829639700 (float64 filters in a
  numpy script and mpmath, not committed; the formulations are standard):

  | formulation | llf | F_4 |
  |---|---|---|
  | conventional filter (statsmodels', ferrometrics' before), from the exact P0 rounded to f64 | NaN | -13.2 |
  | Joseph form of the update, same P0 | -133.98 | 3.70 |
  | square-root (QR array) filter in f64, from the exact Cholesky factor rounded to f64 | -131.520982963971 | 0.017920 |
  | conventional filter in 100 digits from P0 solved in 32-digit arithmetic | -131.5209829 | 0.017920 |
  | ferrometrics now: P0 solved and filter run in double-double | -131.520982963970 | 0.017920 |

  The Joseph form keeps `P` symmetric positive but cannot recover digits lost in `P0`. A square-root
  filter is as accurate, but needs the Cholesky factor of an exactly solved `P0` (so double-double
  arithmetic anyway) and a new QR recursion that also works with complex steps; the double-double
  filter is the existing generic filter (`kalman_filter` over a `Scalar`) on a double-double scalar.
* Fix. When `r` exceeds `HUGE_INIT_RATIO = 1e9` (src/tsa/sarimax.rs; `r` over the stationary block,
  not the approximate diffuse states of (n)), and the block has at most 20 states, the stationary
  initialization is solved again in double-double arithmetic (`kron_lyapunov_wide`, exact products
  of the f64 entries) and the whole filter runs in double-double arithmetic (`Dd`, and `Cdd` for the
  complex-step derivatives of the fit). Below the threshold the conventional filter runs; only when
  it breaks down (a log-likelihood term after the burn-in or a prediction that is not finite, which
  was an error before) does the double-double filter run instead (`filter_with_fallback`). The
  fallback is needed because the size test reads the f64 doubling solution, which can be far too
  small at a nearly defective matrix: at the end point of the fit of sarimax 46 of seed 20261224 (a
  double AR root 3e-11 inside the unit circle) doubling gives a largest variance of 4.5e8 where the
  exact one is 4.7e11, and the conventional filter has `F_2 < 0`; the double-double filter is 3.9e-11
  (relative) from the reference there (`broken_conventional_filter_falls_back_to_double_double`).
* The threshold. AR(2) with one root at `1 - 1e-k` (k = 4 to 15) and the other at 0.5 or 0.9,
  `sigma2 = 0.01`, on the series of (m) (level 3413) and on a random walk around 5 (n = 129): the
  relative error of the f64 log-likelihood is up to 7e-18 r (1.8e-9 at most for r < 1e9, largest
  term error 1.5e-7; 8.5e-9 at r = 5e9, 1e-3 at 5e14, not finite at 4.5e16), the double-double
  filter's at most 7e-16 over the whole range. Below 1e9 the f64 error stays two orders below the
  parity tolerance 1e-7.
* Measured accuracy. The point of (m) and its neighbours (ar.L2 from four ulps below to four above,
  both values of `sigma2`, 18 points): before, 11 errors and 1.7e-2 to 2.3e-2 (relative) off; now
  1.9e-14 at most, terms within 1.9e-12 (`loglikeobs_matches_a_100_digit_filter` in
  tests/parity_tsa_diff_sarimax_near_defective.rs). The objective of the fit and its complex-step
  gradient (step 1e-20) at r = 5e13 and 4.5e16: objective 2.5e-13, gradient 2e-13 and 2.7e-9
  (against central differences of the 100-digit filter; before: 8e-6 off and not finite).
* Not changed. `score_obs` (the OPG covariance) takes a complex step of `sqrt(eps) max(|x|, 0.1)`,
  1.5e-8 here, which crosses the unit circle when a root is closer than that: the stationary
  initialization of the stepped parameters fails and the covariance is `NaN`, as at a unit root
  (#69). At the point of (m) the complex-step Lyapunov solve fails for the same reason (doubling
  overflows, and the fallback serves real inputs only). Where the step stays inside, `score_obs` now
  goes through the double-double filter too (sigma2 score at r = 5e13: 3631.8920001671 against
  3631.8920001673, before 3630.28).
* Harness. The CI inputs of seeds 20261221 and 20261224 (arima and sarimax, 1,600 cases): `loglikeobs`,
  `results_at` (llf, bse, residuals), the forecasts and `score_obs` at statsmodels' parameters are bit
  for bit as before in 1,597 cases. The three that change are above the threshold and gray
  (`stationary_ill_conditioned`): sarimax 87 of 20261221 (the case of (m); llf -134.81 before,
  -131.522484863888 now, reference -131.522484863887), sarimax 46 of 20261224 (ARMA(2,1) with a root
  2e-8 from the unit circle, r = 1.5e11: -203.5214 before, now within 1e-15 of the reference
  -203.531966878332, statsmodels -203.531966875276) and arima 331 of 20261224 (AR(2) with a trend,
  root 2.6e-11 from the circle; statsmodels cannot initialize it). The fit changes in 18 cases whose
  optimizer path passes through points above the threshold or where the conventional filter breaks
  down. 20261221: arima 178 (llf 870.77 to 926.11), sarimax 87 (-134.01 to -131.52), 371 (-320.63
  to -281.03), 16, 296 and 344 (within 4e-10, relative), 110 (-3.5e-7). 20261224: arima 198 (-307.42
  to -286.21), 141 (-5.1e-7), 331 (1.2e-11); sarimax 46 (-203.89 to -200.82), 208 (-161.77 to
  -143.66), 219 (1042.30 to 1067.08), 369 (23.77 to 27.73), 312 (an error before, now -523.93), 130
  (-3.0e-5), 260 and 335 (below 1e-12). No fit that succeeded fails now. No new failure in the
  harness: its three failures (arima 352 and sarimax 383 of 20261221, sarimax 259 of 20261224) are
  cases whose Rust output is identical before and after, so they fail without the change as well
  (259 is (n), whose measurement these older inputs do not carry). The case of (m)
  stays gray: statsmodels' numbers there are not a reference, and no rule is needed.
* Cost. On 368 ordinary arima cases, `loglikeobs` x5 took 625-865 ms before and 612-780 ms after,
  and 40 fits 4.5-5.1 s and 4.6-4.7 s (three alternating runs on a loaded machine, within the
  noise): the added work is one comparison and one pass over the log-likelihood terms per
  evaluation.

## (p) GLM: a fitted value whose linear predictor is rounding noise

[Issue #112](https://github.com/kzcat/ferrometrics/issues/112), from the differential run of seed
7707 on the branch of PR #107 (run 51789953491; the failure is on main). Inverse Gaussian /
inverse_power / nonrobust, index 79 (8 rows, 6 columns, `cond` 14): `fittedvalues[4]` is -9.007e15
in ferrometrics and 1.0008e15 in statsmodels. Every other field agrees, `llf` and `params` included.

* Not a parity defect. Row 4 has the linear predictor `eta_4 = 8.65e-16`, while
  `sum_j |x_4j b_j|` is 1.77, a cancellation of 2.05e15. In double arithmetic `eta_4` is the
  rounding of that sum and nothing else: ferrometrics gets -2^-53 (so `mu_4 = 1 / eta_4 = -2^53`),
  statsmodels 9.99e-16. The optimum sends `mu_4` to infinity, the edge of the inverse_power
  domain, and the likelihood does not see it: its term `(y - mu)^2 / (y mu^2)` tends to `1 / y`.
* statsmodels does not determine the value either. Ten presentations of the same input (rows
  reversed and in six fixed random orders, columns reversed, the design times 3 and times 0.7;
  the fit is the same in exact arithmetic): five of them are rejected by statsmodels' IRLS
  ("NaN, inf or invalid value detected in weights", the same boundary), and over the other five
  and the case's own fit `fittedvalues[4]` ranges over 2.9e15. The difference between the two
  libraries, 1.0e16, is 3.4 times that spread.
* Rule, a per-case measurement (as (j) and (h)). The generator screens each case with
  `eps * sum_j |x_ij b_j| * |d g^-1 / d eta| / |mu_i|` at statsmodels' parameters
  (`fitted_value_screen`, models/genmod.py): above `FV_NOISE_MIN = 1e-9` for some row, it records
  `meta.fv_ref_spread`, the absolute range of each fitted value over those presentations
  (`fitted_ref_spread`; presentations that raise or are not finite are left out, and counted in
  `meta.fv_ref_spread_runs_failed`; fewer than two runs left: no key, the comparison stays as
  strict as before). `tests/differential/genmod.rs` allows each fitted value `FV_SPREAD_FACTOR`
  (10) times its spread as an absolute allowance, and skips it (the rule of `clamp_tol`) when that
  is above 5% of the value. No gray rule, and no other field changes. Seed 7707 index 79: the allowance for row 4 is 2.9e16, above 5% of 1.0e15,
  so that entry is skipped, the other seven keep the usual tolerance (their spreads are below
  1e-8, absolute).
* A milder case of the same kind: seed 412 index 253 of a local run (inverse Gaussian /
  inverse_power / nonrobust, 14 rows, 8 columns, `cond` 6078): `fittedvalues[10]` 3.3515865e6
  against 3.3515827e6 (relative 1.13e-6, tolerance 1e-6); the row's screen value is 2.7e-9; the
  spread over the presentations is 3.8, the difference 3.8 (1.0 times it).
* Measurement. Glm seeds 401-416, 1000 cases each: 1,046 cases have the measurement and 2 more
  pass the screen but fail to measure; 676 of the 1,046 reach the comparison of the fields, and 674
  of those are gray already (diverging or chaotic IRLS paths), two are not (seed 401 index 132, within the tolerance without any allowance, and
  seed 412 index 253 above). Before the change the two non-gray ones were: 1 failure (412/253);
  after: none. A full local run of glm seed 7707 (1,000 cases, index 79 included): 759 pass,
  241 gray, no failure. The only other failures of the 16,000 cases (406/879, 407/383, 409/595) do not
  involve `fittedvalues`, are the same on main, and are not changed by this rule.
* Other fields built from `mu` at such a row (`pearson_chi2`, `deviance`, `llf`) agree to the
  usual tolerance in seed 7707 index 79 (the report lists no other field).
* Open, a behaviour question for the maintainer: ferrometrics returns `Ok` with a negative fitted
  mean (-9.0e15) for an inverse Gaussian model, outside the family's domain. statsmodels' positive
  value is luck of the same rounding. Parity with statsmodels is kept until the maintainer
  decides whether such a boundary result is flagged or rejected.
* Both lines are the seventh and eighth of `tests/differential/regressions/glm.jsonl`;
  `differential_regressions` fails on both without the allowance (`FV_SPREAD_FACTOR` 0).

## (q) Three glm failures of a local run of seeds 401-416

[Issue #120](https://github.com/kzcat/ferrometrics/issues/120), from the local run of glm seeds 401-416
(16,000 cases, pinned environment, Linux) in (p). Two were ferrometrics bugs, one is statsmodels'
reference.

* Seed 407 index 383, inverse Gaussian / identity / HC2 (n = 873, 4 columns, `cond` 3.2, freq
  weights): every `bse` 3.39e-6 (relative) above statsmodels', every `cov_params` entry 6.78e-6.
  ferrometrics was wrong. The sandwich `H^-1 S H^-1` evaluated in numpy on statsmodels' own factors
  (`hessian_factor`, `score_factor`) is within 3.5e-11 of statsmodels' `bse`; on ferrometrics' own
  factors (dumped from `robust_cov`, the same to 1.6e-9 relative) it is within 3.4e-11 of
  statsmodels' too, so the factors were right and the inverse was not. ferrometrics' `H^-1` was
  3.4e-6 (relative) off `numpy.linalg.inv` of its own `H`, and `H^-1 H - I` was 2.4e-4, at a Hessian
  condition of 2.9e6 (`eps * cond(H)` is 6e-10). For square matrices of 2 to 4 rows nalgebra's
  `try_inverse` uses explicit cofactor formulas (`do_inverse4` for 4 x 4) instead of a factorization.
  Fix: `robust_cov` inverts with LU and partial pivoting (`hessian.lu().try_inverse()`), as
  `numpy.linalg.inv` does (statsmodels' `_get_sandwich_arrays`). Parity fixture
  `tools/fixtures/genmod_diff_hessian_inverse.py` (this draw), which fails without the fix
  (`bse[0]` 0.04567586 against 0.04567601 at tolerance 1e-8). The same call in Logit/Probit is
  [issue #121](https://github.com/kzcat/ferrometrics/issues/121).
* Seed 409 index 595, Tweedie (`var_power` 1, `eql`) / identity / HAC, n = 16, a fixed scale and an
  offset: statsmodels raises "NaN, inf or invalid value detected in weights", ferrometrics returned
  `Ok` with NaN `llf`, `aic` and `bic_llf`. Six rows have `y = 0` and the maximum is on the
  boundary `mu = 0` for three of them: ferrometrics' IRLS ended with fitted means -6.9e-17,
  -2.5e-16 and -2.1e-15 there, so `y ln mu` (the Poisson likelihood, which Tweedie with
  `var_power` 1 is) is NaN. statsmodels' 22nd weighted least-squares step put one of them on 0
  exactly, the weight
  `1 / mu` is `inf`, and `_MinimalWLS(check_weights=True)` raises. On a smaller input of the same
  kind (8 rows, a dummy for four rows with `y = 0`) statsmodels returns `Ok` with a fitted mean of
  -2.3e-10 (Tweedie) or -1.4e-9 (Poisson) and `llf` NaN. `check_results` exempted the Tweedie
  family from the finiteness check of `llf` because statsmodels documents NaN outside `[1, 2]`
  and an infinite EQL likelihood at `y = 0`; the exemption also let this through, which the
  Poisson family with the same input rejected. Fix: a Tweedie fit with `var_power >= 1` whose `llf`
  or `llnull` is not finite and whose fitted mean is not positive in some row returns an error
  (`tests/edge_genmod.rs`, `tweedie_fit_with_a_mean_outside_the_domain_is_an_error`, fails without
  it). Over the 16,000 cases the new error is returned in 4 (two in seed 407, two in seed 409, 409
  index 595 among them); the other three passed before (statsmodels raised or gave a NaN `llf`)
  and pass after.
* Seed 406 index 879, Tweedie (`var_power` 1.2) / log / HAC (n = 10, 7 columns, freq and var
  weights, `scale="X2"`): `llf` and `llnull` 1.6998e-5 above statsmodels' (relative 2.3e-6 and
  2.0e-6), `aic` and `bic_llf` 3.3997e-5 below, against the 1e-6 the harness allows Tweedie
  likelihoods for `1 < var_power < 2`. statsmodels is off. Its log-likelihood adds
  `log(wright_bessel(-alpha, 0, x) / y)` for every row with `y > 0`; those terms depend on `y`,
  `scale / var_weights` and `var_power` only, so `llf` and `llnull` carry the same error. Against a
  50-digit mpmath sum of the series, scipy's `wright_bessel(4, 0, x)` is 4.70e-6 and 4.73e-6
  (relative) too small at x = 1.82e5 and 1.80e5 (rows 6 and 9) and within 2.5e-9 elsewhere; the
  weighted sum of the logarithms is 1.69984e-5 below the mpmath one, which is the difference of the
  two libraries' `llf` to 1.7e-13. ferrometrics' log-space series (`ln_wright_bessel`) is right.
* Rule, a per-case measurement of the reference's error. The generator evaluates the same terms
  with an independent float64 log-space series (`ln_wright_bessel_series` in models/genmod.py,
  `gammaln`) and records `meta.wright_bessel_llf_error`, the absolute difference of
  `sum(freq_weights * ln Phi)` between scipy and that series, for every Tweedie case with
  `1 < var_power < 2`, no `eql`, a finite `llf` and a response (`wright_bessel_llf_error_failed`
  says why when a term is not finite; none failed in seeds 401-416). The harness allows `llf` and
  `llnull` `WRIGHT_BESSEL_ERR_FACTOR` (2) times it as an absolute floor, `aic` and `bic_llf` twice
  that. Two, not ten: this is the error of the reference, measured, not a spread; the factor leaves
  room for ferrometrics' own series to be off by as much. Validation
  (`tools/differential/tweedie_llf_ref.py`): over the 251 non-gray cases of seeds 401-416 with the
  measurement (577 with gray ones), the generator's series is within 4.6e-13 of mpmath (relative to
  `ln Phi`, largest over all rows), and the measurement equals statsmodels' error against mpmath to
  that accuracy in every case. statsmodels' `llf` error is above 1e-10 in 52 of them, up to 7.6e-4
  (absolute), almost always inside the existing relative 1e-6. The rule loosens one case of the
  16,000, seed 406 index 879 (allowance 3.4e-5 against the earlier 1.6e-5). No other field changes.
  The case is the ninth line of `tests/differential/regressions/glm.jsonl`; `differential_regressions`
  fails on it with the factor set to 0.
* Effect. With the three changes the 16,000 glm cases of seeds 401-416 run with no failure (the
  issue counted 3 before). Differential runs of the whole harness on the branch (400 cases per model):
  seed 406 passed; seed 409 had no glm failure and one wls failure (index 116, HAC with n = 4 and
  a leverage of 1 - 3.7e-6, `cov_params` off-diagonal entries of 6.7e-22 against 2.9e-23) in code this
  change does not touch; it is [issue #125](https://github.com/kzcat/ferrometrics/issues/125).
## (r) `linear_reset` (issue #115): HC2 and HC3 at a leverage close to 1, and what the harness does not reach

The first local run of the new `linear_reset` model (seed 2, 1000 cases) had two mismatches, both
with a robust covariance on an augmented design that is almost saturated (the refit has 1 or 2
residual degrees of freedom): index 57 (HC3, n = 5, 4 columns, largest leverage `1 - 1.4e-14`,
statistic 5% off) and index 777 (HC2, n = 6, 4 columns, `1 - 2.9e-9`, 3e-4 off). A 60-digit
mpmath computation of the same quantities (OLS fit of the augmented design, the HC2/HC3 sandwich
of statsmodels' formulas, the Wald statistic of the added columns) gave 0.08936725604702 and
0.10553938541719; ferrometrics gave 0.0893672560469 and 0.1055393853675 (relative differences
1.4e-12 and 4.7e-10), statsmodels 0.0940286 and 0.1055061. So statsmodels loses the digits,
as the existing leverage rule (`models/regression.py`, `models/stats.py` anova) already assumes.
The generator now sets `meta.gray` and `meta.leverage1` when a robust case has a largest leverage
above `1 - 1e-6` (computed by QR of the augmented design, as in those models), and
`tests/differential/stats.rs` widens the tolerance of HC2 and HC3 by `1 + k / (1 - h)`, like
`tests/differential/regression.rs`. With these, seeds 2, 3 and 4 (1000 cases each) have no failure.

What the model does not reach: about 30% of the `linear_reset` cases have a tolerance above 5%
(the field is then only compared as NaN/inf; the count is printed as "field skipped"), because
powers of the fitted values or of the columns make the augmented design ill-conditioned and the
tolerance follows `cond2_tol` of that design. The parity fixtures (well-conditioned designs, all
options, relative 1e-7) cover the numbers; the differential model covers the error behaviour
(about 28% of the draws are inputs on which statsmodels raises: `cov_type="HAC"`, an invalid
`power`, a design of constant and binary columns, no residual degrees of freedom) and gross
errors. `het_arch` uses `cond2_tol` of its auxiliary design; its gray cases are series whose
squares are constant in the rows used and auxiliary regressions with no residual degrees of
freedom (Rust returns an error, statsmodels NaN or a nonsensical statistic).

## (s) `lowess`: the result depends on the order of equal `exog`, which numpy's `argsort` does not fix

`lowess` sorts the data with `np.argsort(x)`, which is not stable, and the window of a local fit
is a range of positions. A group of equal `exog` with different `endog` that straddles the edge
of a window therefore gives a result that depends on the order of the group. Measurements, in
the pinned environment on the machine that generated the fixtures (AVX-512):

* `np.argsort(x)` and `np.argsort(x, kind="stable")` differ already for 10 values with ties
  (numpy 2 uses a SIMD sort on AVX-512 and AVX2 CPUs, so the order of ties depends on the CPU,
  and not only above the 16 elements of the insertion sort).
* Of 300 random samples (n = 8 to 59, 3 to 14 distinct values, random `frac`, `it` 0 to 2) the
  statsmodels fit changes with the order of the ties (stable against reversed, 1e-12) in 62.
* The Rust port sorts stably. The 4 order-dependent calls of the parity fixture
  `nonparametric_lowess_ties` take the statsmodels result for the stable order
  (`lowess(y[order], x[order], is_sorted=True)`, which involves no `argsort`).

Generator rule (`tools/differential/models/nonparametric.py`, `order_dependent`): a case with
ties and `is_sorted=False` is `meta.gray` when the statsmodels fit differs between the stable
order, the reversed order and two random orders of the ties (all through `is_sorted=True`),
at 1e-9. The gray cases are printed but do not fail: statsmodels' own number is not defined
there. The cases without a dependence are compared strictly, ties included. Local runs of seeds
1 and 2 (400 cases): 0 failures, 6 and 9 gray mismatches.

## (t) `het_breuschpagan` and `het_arch`: `lm` and `fvalue` are the cancellation of `tss - ssr` at a tiny R-squared

[Issue #130](https://github.com/kzcat/ferrometrics/issues/130), nightly seed 20261227, `het_breuschpagan`
index 285 (classic, n = 84, design `[100, dummy]`, `cond` 235). The auxiliary regression of the
squared residuals (divided by their mean) explains 2.8e-8 of a centered `tss` of 135: R-squared
2.1e-10. Both libraries compute `ess` as `centered_tss - ssr` (statsmodels' `RegressionResults.ess`;
ferrometrics ports it; the robust test has `lm = nobs * (1 - ssr / tss)`), so `lm = ess / 2` and
`fvalue` carry a relative error of about `eps * tss / ess = eps / R^2` = 1.07e-6, whatever the
condition number of the design. Against a 50-digit mpmath solution ferrometrics is 1.13e-6 above
(1.06 times that unit), statsmodels 8.9e-7 below (0.84 times); they differ by 2.02e-6 and the
harness compared at 1e-7. Not a ferrometrics bug and no library change: the formula is
statsmodels'. The CI input is `tests/differential/regressions/het_breuschpagan.jsonl`; it fails
with the floor at 0 and passes with it.

Measurement (`tools/differential/het_ess_ref.py`, mpmath at 60 digits: the pinv fit of the very
doubles both libraries see, `ess` as the sum of squares of the fitted values about their mean, so
without cancellation; ferrometrics' values from the ignored test `het_ess_probe` in
`tests/differential/stats.rs`, statsmodels' from the case's `expected`). The unit is `eps * tss / ess`
with `ess` of the reference. The relevant cases are those where the cancellation is not hidden by
the error the design condition allows: unit above 1e-9 (R-squared below 2e-7) and an old tolerance
(`cond2_tol(cond)`) of at most 1e-5 ("regime" below).

* The generator rarely draws such a case: 5 seeds of 2,000 `het_breuschpagan` cases (10,000; 8,941
  non-gray with a finite statsmodels result and a reference that kept its digits) have 6 cases with
  unit above 1e-9, one above 1e-7 (index 759 of seed 1301, unit 1.55e-7, ferrometrics 2.84 units off,
  4.4e-7 against the old 1e-7: it fails the old harness too). One such failure in 10,000 cases is
  about one night in 25 for 400 cases per model. `het_arch` has none (5 seeds, 4,979 comparable cases,
  largest unit 9.4e-10), `het_white` none (913 comparable cases of seeds 1311-1313 give R-squared
  above 5e-4; unit at most 1.8e-12).
* So `tools/differential/het_ess_stress.py` makes cases with a tiny R-squared on the real statsmodels:
  for Breusch-Pagan and White the explained part of `resid ** 2` (its fit on the auxiliary design)
  is multiplied by `t` between 1e-5 and 1e-1 (R-squared falls by `t ** 2`; design and conditioning are
  those of the drawn case); for ARCH normal series with one lag whose R-squared is below 3e-7
  (rejection sampling). 853 Breusch-Pagan (of 1,601 written; the rest have a rank-deficient design
  for which statsmodels gives NaN), 242 White and 1,164 ARCH comparable cases, units up to 0.2, 1e-4
  and 6.5e-3.
* Error in units, ferrometrics and statsmodels, `lm` and `fvalue` taken together:

  | test | cases in the regime | ferrometrics max / p99 | statsmodels max / p99 | error beyond the old tolerance |
  |---|---|---|---|---|
  | Breusch-Pagan, generator + stress | 261 | 7.7 / 3.6 | 3.4 / 2.7 | ferrometrics 80 `lm` values, at most 3.9 units |
  | ARCH, stress | 873 | 12.6 / 8.8 | 3.5 / 2.5 | ferrometrics 116 `lm` values, at most 10.5 units |
  | White, stress | 43 | 7.4 / 5.9 | 7.4 / 5.3 | none |

  (The 7.7 is index 933 of seed 1303, unit 2.5e-9, error 1.9e-8, below the old tolerance. The
  nightly case is 1.06 and 0.84.) ferrometrics is further off than statsmodels in the ARCH stress
  cases (median 2.1 against 0.5 units); the cause was not investigated, both are within the same
  order of the unit.
* Factors: ten times the largest observed, rounded: `BP_ESS_FACTOR` 80, `ARCH_ESS_FACTOR` 130
  (`tests/differential/stats.rs`). White's test gets none: no error beyond its old tolerance
  (`cond2_tol(cond^2)` and ten times `ref_spread`, (g)) in 242 stress cases and 913 generator cases.
* Rule: `lm`, `fvalue` and both p-values of Breusch-Pagan and ARCH are compared no tighter than
  `factor * eps * tss / ess`, with `tss / ess = 1 / R^2` taken from ferrometrics' result: Breusch-Pagan
  `lm / nobs` (robust) or `2 lm / tss` with `tss` of the normalized squares (classic), ARCH from
  `fvalue` (`F = R^2 / (1 - R^2) * df_resid / df_model`; `lm` has `ddof` in it). A result with
  R-squared not above 0 has an infinite floor, the field is only compared as NaN/inf, as for every
  tolerance above 5% (`MAX_TOL`); the floor passes 5% for R-squared below 3.6e-13 (Breusch-Pagan)
  or 5.8e-13 (ARCH).
* The p-values keep their formulas `tol * (1 + lm)` and `tol * (1 + fvalue)`. A relative error `rho`
  of the statistic changes a tail probability by `rho * x * pdf(x) / sf(x)` (relative). For the
  chi-squared tail `x * pdf / sf` is at most `(1 + x) / 2` for 1 to 55 degrees of freedom (scipy,
  x from 1e-12 to 1e4). For the F tail it is not bounded by `1 + x` for many degrees of freedom
  (up to 17 times at 55 and 1,500, x near 6), but a floor above the old tolerance exists only
  where R-squared is below 2e-7, i.e. `F` below 3e-4 for the degrees of freedom of the draws, and
  there the largest ratio to `1 + x` over 1 to 59 numerator and 1 to 20,000 denominator degrees of
  freedom is 0.007.
* One White stress case (seed 7, index 217: n = 4, `cond` 2.2e7, `ref_spread` 1.6) makes ferrometrics
  return its documented error for an auxiliary statistic that is negative rounding noise where
  statsmodels returns a number. It comes from the stress construction, not from the generator, and
  is not changed here.
* Cases the floor loosens (a floor above the old tolerance), by seed, 400 cases per model, regenerated
  locally from the same seeds as the CI runs: Breusch-Pagan 1 of 360 comparable cases for 20261227
  (index 285, the case of this finding), 0 for 20261228, 20261229 and 20261230; ARCH and White 0.
  In the 10,000 generator cases of seeds 1301-1305: 4 (Breusch-Pagan, one of them failing before) and
  0 (ARCH).

## (u) The approximate diffuse filter when a missing value keeps a state diffuse past the burn-in

[Issue #132](https://github.com/kzcat/ferrometrics/issues/132), manual run 52121805650 of main,
seed 20261229 sarimax index 89: SARIMAX (0,0,2)x(1,1,0,12) with `trend="c"`,
`enforce_stationarity=False`, n = 209, missing values at t = 20, 43, 45, ..., `sigma2` = 1.38e-6,
burn-in 24. Nine `loglikeobs` terms (t = 28 to 31, 33 to 36 and 44) differed by up to 1.39e-6 (relative; tolerance
1e-7). Not a ferrometrics bug: the rounding of statsmodels' approximate diffuse filter of (n), which
the generator did not measure for this case.

* **Why it was not measured.** `sigma2` is below `DIFFUSE_SIGMA2_MAX` (3e-3) and the model has
  approximate diffuse states, but `diffuse_init_differences` raised (`diffuse_init_error_failed`:
  "the exact diffuse periods (33) outlast the burn-in (24)"). The missing value at t = 20 leaves
  the seasonal-differencing state of that season diffuse until its next observation at t = 32, so
  statsmodels' exact filter has 33 diffuse periods. The measurement paired terms only after all
  diffuse periods, so the strict tolerance 1e-7 applied.
* **Who is right.** `tools/differential/kalman_ssm_mpref.py` (new) runs a 100-digit Kalman filter
  of statsmodels' own float64 matrices at its parameters, from its default initialization (prior
  variance 1e6 on the diffuse states; the trend in the state intercept, missing values skipped,
  statsmodels' steady-state shortcut). Against it, over the terms from t = 24 on: statsmodels'
  approximate filter is off by up to 8.61e-7 (relative, t = 30), ferrometrics by up to 5.24e-7
  (t = 30); the two differ by up to 1.39e-6 because their rounding errors have opposite signs.
  statsmodels' exact diffuse filter is within 3.9e-10 of it on those terms (t = 24). Both float filters lose
  `eps * 1e6 / sigma2` = 1.6e-4 of the innovation variance per rounding of the prior, as in (n).
  The term at t = 32, where the last diffuse state is observed (`F` = 1.55e4), is accurate in both
  (1.7e-15 and 9.3e-16).
* **The extension.** Between the burn-in and the end of the exact diffuse phase, statsmodels' exact
  filter uses its diffuse term only at periods whose diffuse forecast error variance
  (`forecasts_error_diffuse_cov`) is above its `tolerance_diffuse` (1e-10); there the approximate
  term holds `log(kappa)`, which the exact filter drops, so the two cannot be paired. At the other
  periods both are ordinary terms and the combination `R` of (n) applies unchanged.
  `diffuse_init_differences` now leaves out only the periods of the first kind (here t = 32) and
  pairs the others, for the log-likelihood terms and the residuals, instead of raising. Where the
  exact diffuse phase ends within the burn-in nothing changes. The harness rule
  (ten times the measurement, `layer1_tol` and `layer1_obs_abs` in tests/differential/tsa.rs) is
  not changed; the periods left out are compared at the same tolerance, which their error does not
  approach (below).
  For index 89: `R` = 8.612e-7 against the true error 8.612e-7, residuals 1.861e-9 against
  1.861e-9; the tolerance becomes 8.6e-6 and the case passes.
* **Validation.** Such cases are rare (one in the 2,400 arima and sarimax cases of the three seeds
  below), so the extension was checked on variants of real cases: each of the 47 measured cases of
  the CI inputs of seeds 20261227 and 20261229 (arima and sarimax, `sigma2` <= 3e-3, not gray) with
  one observation inside its burn-in set missing (up to three positions per case, statsmodels'
  parameters of the original case kept), against the reference above (40 digits; the 100-digit run
  of index 89 gives the same `T` to all printed digits). Of the 99 evaluations, 68 have exact
  diffuse periods past the burn-in, all with at least one period left out, `sigma2` from 2.0e-8
  to 2.0e-3. In all 63 of them with a true error above 1e-8, `R` was at least 0.900 of it
  (log-likelihood terms; residuals: 0.900 in all 57 with an error above 1e-9), so ten times `R`
  covers the error with a margin of at least 9.0, as in (n). None of the 63 cases the rule loosens
  has `R` over ten times the true error. The terms left out were at most 4.9e-13 off.
* **Effect on the harness.** The change only affects cases whose measurement raised before. Seed
  20261228 regenerated locally (arima and sarimax, 800 cases): the 47 measured cases have the
  same three measurements to the bit as main's generator gives them, and none has exact diffuse
  periods past the burn-in. CI inputs of seeds 20261227 and 20261229 (1,600 cases): one case
  raised before, index 89. The harness on these inputs (arima and sarimax, with the end-to-end
  layer), main's measurements and the new ones: 20261229 1 mismatch and 0 (sarimax 399 pass, 1
  gray for another reason; arima 400 pass both times). Seeds 20261227 (CI inputs) and 20261228
  (local), whose measurements are the same under both, have no mismatch: arima 399 and 400 pass,
  sarimax 399 and 398, the others gray for other reasons.
  `tests/differential/regressions/sarimax.jsonl` keeps the CI line of index 89 with the new
  measurements (`skip_end_to_end`, `source`); with main's meta it fails (9 mismatches).

## (v) `lowess`: a local fit whose weighted variance of `exog` is rounding noise (issue #131)

Seed 20261229, lowess index 47 (n 137, `exog` integers times 1613.92 with ties, `endog` step
functions, `frac` 0.092, `it` 3, `xvals` given): `fitted[29]` was 2.996112730897993 in ferrometrics and
-1.7178521126395874e4 in statsmodels. The Rust port is not wrong here; statsmodels' number is rounding
noise that depends on the order numpy's `argsort` gives the ties, and the tie-order check of (s) missed
the case. Measured in the pinned environment:

* The window of the fit at `xvals[29]` = 41136.18 is the points 103 to 114 of the sorted data: 8 tied
  points at x = 40348.02 and 4 tied points at 41961.94. The 4 are exactly at the radius (825.76), so
  their tricube weight is 0, and the 8 positive weights belong to one value of x. The weighted
  variance of x is 0 in exact arithmetic and `calculate_y_fit` clamps it to `1e-12`; `swx`, the
  weighted mean of x, is then x or one unit in the last place (7.3e-12) away from it, and the
  projection weights `p_j = w_j * (1 + (xval - swx) * (x_j - swx) / 1e-12)` multiply that unit by
  `(xval - swx) / 1e-12` = 788 / 1e-12: a fit of about 3 becomes 3 * (1 -/+ 5.7e3 * k), the
  values -1.7178e4, +1.7184e4, -3.436e4, +3.437e4 seen below. The robustness weights of the tied
  points differ with the order of the ties (their `y_fit` changes in the last digits), and with
  them the rounding of `swx`.
* Exact arithmetic: a 50-digit port of the Cython routine (same steps, `mpmath` at 50 digits; all
  passes, the neighborhood, the clamp and the `1e-12` counts included; the new
  `tools/differential/lowess_mpref.py <dir>/lowess.jsonl 1`) gives 2.996112730897993 at index 29, the Rust
  value to all 16 digits, and the same for the stable order statsmodels run through
  `is_sorted=True`. Over all 37 `xvals` the stable-order statsmodels values agree with the exact
  ones to 7.2e-12 relative or better (median 7e-14); the values of numpy's own order do so at
  2.2e-11 relative at the worst, except index 29.
* The Rust port follows the arithmetic step by step (a pairwise `np_sum`, the same loops): for the
  same order of the data it gives the same number, noise included. Checked: index 47 with the data
  in numpy's own order and `is_sorted=True` (statsmodels -1.7178521126395874e4 at index 29) passes
  the harness, so Rust reproduces the -1.7e4 within 1e-7. The only difference between the two is
  the order of the ties, which is the case of (s).
* Of 300 random orders of the ties (`is_sorted=True`, same data), 85 gave a fit of index 29 above
  1e4 in absolute value (a share of 0.28); the numpy `argsort` order is one of them. The check of
  (s) compared the stable order, the reversed one and 2 random orders, which all miss a share
  of 0.28 with probability 0.72^3 = 0.37: the case was missed by chance, not by its construction.

Why not a rule on the input alone: the noise is only present where `swx` rounds away from x, so
it comes and goes with the order of the ties. Other weights do not show it: a window whose tied
weights are equal powers of two (0.125 each) has an exact `swx`. The generator therefore measures
it, as for (s), and makes the measurement more reliable where it is needed:

* `noise_gain` (`tools/differential/models/nonparametric.py`) replays every pass of the Cython
  `_lowess` (its own `update_neighborhood` and `update_indices`, the weights as in
  `calculate_weights`) and returns the largest `|xval - swx| * eps * max|x_j| / max(sq, 1e-12)` of
  the local fits of the case: the factor by which one unit in the last place of `swx` changes the
  projection weights. Index 47 has 7.1e3.
* `order_dependent` compares the stable order, the reversed one and `N_ORDERS` = 2 random orders as
  before, and `N_ORDERS_NOISY` = 300 random orders when the gain of the stable order is above
  `NOISE_GAIN_MIN` = 1e-11. Cases without ties or with `is_sorted=True` are not affected (the order is
  fixed, and the Rust arithmetic is the same).

Measurement behind the two constants (seeds 101 to 106, 1,000 lowess cases each; 1,027 cases with
ties, `is_sorted=False` and a statsmodels result; for each, 100 orders of the ties through
`is_sorted=True`, the stable order as the reference, a spread above 1e-9 of the largest |fit|
counted):

* 61 cases have a gain above 1e-11; in 32 of them some order gives a spread above 1e-9. The
  share of random orders that do is 0.03 to 0.99 (index 47: 0.28). The smallest gain with a spread
  above 1e-9 is 2.8e-10 (share 0.96, spread 6.8e-3); between 1e-11 and 2.8e-10 the spread is
  at most 4 times the gain (6e-12 to 2e-10), which does not reach the check's 1e-9. Above 2.8e-10 the
  spread is not a function of the gain: a noisy fit changes the robustness weights of the next
  pass, which are not continuous in the residuals: spreads of 0.2 to 6 occur at gains of 1.9e-4 and
  3.5e-4, 7e-3 at 4.3e-4, and gains up to 1.5e6 occur with no spread at all, where `swx` stays
  exact. The gain is therefore used only to decide how many orders to try.
* 966 cases have a gain of at most 8.7e-12; 314 of them are order-dependent (all `meta.gray` through the
  check of (s)). For the 116 of them with n <= 40 that the 50-digit port could run, the result
  differs between the stable and the reversed order in exact arithmetic as well, in all 116 (the
  window edge splits a group of ties, as in (s)): none is rounding noise.
* Two random orders are not enough where the share is small, and 100 may not be: the smallest
  share, 0.03 (seed 103, index 818, gain 3.8e-9), has a spread of 1.2e-9 of the largest fit, at the
  1e-9 of the check (`rtol` and `atol` together), so it is not gray either way; for a share of
  0.03, 100 random orders miss with probability 0.97^100 = 0.05 and 300 with 1e-4. The check
  stops at the first difference, so the full cost is paid by the cases without noise: 1.8 s for a
  case of n = 400, `it` 5 and 300 orders, in which the order does not matter.

Effect: seed 20261229 index 47 is `meta.gray`. Of the cases of seeds 101 to 104 (4,000 cases) 4
become gray (101: 38 and 422, 103: 594, 104: 289) and none leaves it; the 4 are printed and not
failing.

### The second case of the family: seed 20261231 index 8 (a smaller noise, no tie-order dependence)

The whole-harness run of seed 20261231 (run 52128461073, on the branch of #132) failed on lowess
index 8 (n 47, `exog` = 54112.785 + 0 to 7, 8 distinct values, `frac` 0.271, `it` 2, no `xvals`):
`fitted[3]`, `[12]`, `[22]` and 4 more entries are 2.4745335951816207e-3 in ferrometrics and
2.4745339527592223e-3 in statsmodels, relative 1.45e-7 against the tolerance of 1e-7.

* Same mechanism, second order. In the second pass the fits at the data points 44 to 46 have a
  window of 12 points with positive weight on one value of x only (54119.785, tied), so the
  weighted variance is 2.1e-22 and clamped to `1e-12`. Here `xval` is itself that tied x, so
  `xval - swx` is the rounding error of `swx` (1.46e-11, two ulps), and the product of two rounding
  errors over `1e-12` is 1.7e-10 (the `noise_gain` of the case), not the 7e3 of index 47. The noise
  of the fits at the points, about 1e-10, enters the robustness weights of the next pass.
* statsmodels' two orders differ, and so do both from the exact value: 50-digit
  `lowess_mpref.py` gives 2.4745339526418e-3 at `fitted[3]`; statsmodels in numpy's order is off by
  1.2e-13 (4.7e-11 relative) and in the stable order, the one of Rust, by 3.6e-10 (1.4e-7 relative).
  The largest fit is 4.0, so the difference is 9e-11 of it. The other fits, near 1 to 4, agree to
  1.2e-10 or better, and 300 random orders of the ties give 35 distinct values of `fitted[3]` and a
  spread of 3.0e-10 of the largest fit, never above the 1e-9 of the order check: it is not `meta.gray`.
* The comparison, not the case, is what is too strict: a relative 1e-7 of a fit of 2.5e-3 is
  2.5e-10, below the rounding noise of the reference (9e-11 of the largest fit and up to 3.0e-10).
  Rule: `meta.lowess_noise` (generator) is an absolute floor of the fits as a fraction of the
  largest |fit|, and `tests/differential/nonparametric.rs` compares with `max(lowess_noise,
  1e-12) * max|fit|` as the absolute floor. For a case with ties, `is_sorted=False` and a
  statsmodels result that is not gray: `10 * noise_gain` if the gain is at most `NOISE_GAIN_MIN`,
  otherwise `3 *` the largest difference to the stable order over the orders tried (the stable and the reversed
  order and 2 random ones, or 300 random ones), which has to be below 1e-9, since it would be gray otherwise. Case 8 gets 9.1e-10, an
  absolute floor of 3.6e-9: the statsmodels difference of 3.6e-10 is a tenth of it.
* Measurement (19 seeds, 1,000 lowess cases each: 101 to 106, 201 to 210, 20261229 to 20261231; 19,000
  cases, 1,572 non-gray ones with ties, `is_sorted=False` and a nonzero gain, 167 of them with a floor
  above the default 1e-12): the largest difference between statsmodels in numpy's own order and in
  the stable order (what the harness sees: the Rust port gives the stable one) over the largest
  |fit| is at most 0.33 of the floor in every case where it exceeds 1e-13; the floor is the 3 x the largest difference
  over the orders tried, which numpy's order is one more draw of, and 10 x the gain where that is
  small (the ratio of the observed differences to the gain was at most 3.7 above). Of the 19,000, one
  case fails the comparison without the floor (this one: tie cases, numpy's order against the
  stable one, relative 1e-7 and absolute 1e-12 of the largest fit), and none with it.
* The gain cannot be used as the floor for gains above `NOISE_GAIN_MIN`: it reaches 1e6 with no
  spread, and the floor would then compare nothing; there the measured spread is used.

Regression lines (`tests/differential/regressions/lowess.jsonl`, 3 cases, checked on every
`cargo test`): index 47 as `meta.gray`, the same data in numpy's own order through `is_sorted=True`,
which Rust reproduces to 1e-7 (-1.7178521126395874e4 at `fitted[29]`: the arithmetic is the same,
only the order of the ties differs), and index 8 with its `meta.lowess_noise`.

Local runs of the lowess model (19 seeds, 19,000 cases, the 3 above included): 0 failures; the gray
count per seed was 14 to 28 (393 in all).


## (w) HC2 and HC3: a leverage that is 1 within rounding (issue #127)

`linear_reset` (PR #123) found a case where statsmodels raised and ferrometrics returned a chi-squared
statistic of -1.9e14: HC2 divides the squared residual by `1 - h_ii`, and for an observation whose
leverage is 1 in exact arithmetic `1 - h_ii` is rounding noise of either sign (seed 3, index 266,
n = 7, condition 2.1e18, rank 2 of 4; index 204, `1 - h` within 3e-8 of 0 at condition 1.2e10).
statsmodels gives `inf` only when its `1 - h` rounds to exactly 0.

Measurement of the error of `1 - h_ii` as ferrometrics computes it (`x_i . pinv(X)[:, i]`, the pinv
cut-off 1e-15): 1231 designs (n 5 to 120, k 2 to 12; condition 1 to 1e15 by construction, designs with
one dominant row, powers of fitted values and dummy designs), against the leverage from the 50-digit
SVD of mpmath with the same singular-value cut-off. The error of a row never exceeded
`1.0 * eps * max(1, cond * h_ii)` (`cond` = largest over smallest singular value above the cut-off;
the largest ratio was 0.2 to 0.8 per decade of `cond` above 10, 1.0 at `cond` near 1, where it is the rounding
of `h_ii` itself, and the median row was 0.02). Without `cond` as the scale the ratio reaches 1e13, so
the error is the conditioning, not `n` or `k`. Computing `h` from the rows of `U` instead of
`pinv` has the same error (1.0 maximum), so the rule below does not depend on that choice.

The rule (`LEVERAGE_ROUNDING` in `src/regression/linear_model.rs`): `1 - h_ii <= 2 * eps * max(1,
cond)` counts as `1 - h_ii = 0`, so that `sq / 0` gives what statsmodels gives for an exact 1. The
generator marks a case `gray` + `leverage1` when `1 - h_max` is below `max(1e-6, 4 * eps * cond)`
(`leverage_one` in `common.py`: twice the library's cut-off, because the QR leverage of the
generator and the pinv leverage of the library may fall on either side of it). That replaces the
fixed `1 - 1e-6` in `models/regression.py` and `models/stats.py` (anova, `linear_reset`). A first
version of the rule with the library change only left one non-gray case failing (seed 2,
`linear_reset` index 1163, condition 5.6e9, `1 - h = 1.2e-6`: statsmodels' own `h` has an error of
the same size there), and 57 more cases, mostly `linear_reset` with condition above 1e13, that
the harness compares only as NaN/finite, became gray.

The parity fixtures `diff_ols_hc2_high_leverage` and `diff_ols_hc3_high_leverage` (`1 - h` of about
2e-4, condition about 1e2) show that a leverage far from the cut-off is not touched; the edge test
`hc2_hc3_treat_a_leverage_of_1_within_rounding_as_1` fails without the rule (finite, arbitrary
standard errors and F 9.4 and 10.7 instead of infinite).

## (x) `grangercausalitytests` (issue #139): the tolerance of the statistics

The model `granger` compares, for every lag, the four tests (statistic, p-value, degrees of
freedom) and the `params`, `ssr`, `llf` and `df_resid` of both fits. Each statistic is a function
of the difference of two sums of squared residuals, `ssr_restricted - ssr_unrestricted`, so an error
of relative size `e` in an `ssr` is an error of `e * ssr_restricted / gap` in the statistic, where
`gap` is that difference (`amp` in the handler). The handler therefore uses `cond_tol(cond) * amp`
for the statistics, `cond` the largest condition number of the designs of the case (`design_info`,
as in the regression models), and a further factor `1 + |stat|` for the p-values (a p-value behaves
like `exp(-stat / 2)`). A lag whose second series adds nothing (the second series equal to the first,
so `gap` is rounding noise) is skipped, and the case is counted as "field skipped".

Measurement (release build, 400 cases per seed, seeds 1 to 4; statsmodels raises in 62, 81, 59 and
63 of them, and ferrometrics returns `Err` in all of those): no mismatch with the tolerance above.
With a flat relative 1e-7 on the same cases, 33, 34, 36 and 31 cases fail. All of them are the
`duplicate` draws (the second series equal to the first: the gap of the two fits is 0 or rounding
noise), except one `draw` case of seed 2, which is an ill-conditioned
design. So the factor `amp` is what the duplicated series needs and `cond_tol` is what the ill-conditioned
draw needs; the parity fixtures (`tsa_grangercausality`) compare at 1e-7 on well-conditioned data and
include the duplicated series with an absolute floor of 1e-9 (`ABS` in the test).

One gray case in seed 1 (index 384, `cond` 2.2e14, n 96, lags up to 12): the unrestricted design has
25 columns, ferrometrics finds rank 25 and statsmodels 24, so `df_resid` is 59 and 60. That is the
rank cut-off class of the other linear models (`meta.gray`, see `design_info` in
`tools/differential/common.py`).

A note on statsmodels' message for a sample that is too short: "Maximum allowable lag is k" uses
`int((n - 1) / 3) - 1`, which is one below the largest lag the check `n <= 3 * maxlag + 1` allows
when `n - 1` is not a multiple of 3 (n = 60: message 18, lag 19 is accepted). The behavior, the
check, is what is ported.

## (y) Cluster covariance (issue #138): a singular slope block, a zero variance, and few clusters

The models `ols_cluster`, `wls_cluster` and `gls_cluster` (tools/differential/models/regression.py)
draw one-way (70%) and two-way (30%) clusterings with `use_correction`, `df_correction` and `use_t`
at random, clusters that are balanced, unbalanced, all of size 1, two or three in number, or a
single one. A single cluster is a documented divergence (`Err`; statsmodels raises with
`use_correction` and otherwise returns a covariance of 1e-16). Seeds 1 to 9, 400 cases per model
(10800 cases), found four things, all in statsmodels' numbers:

1. **The F test of a cluster covariance with too few clusters.** The sandwich of a cluster
   covariance has the rank of the cluster sums of the scores, at most `g - 1` (they sum to zero by
   the normal equations). With fewer clusters than slopes + 1, or a rank-deficient design, the
   block of the slopes that `fvalue` inverts is singular, and both implementations decide its
   numerical rank by rounding noise: statsmodels returned `fvalue` between -1e22 and 1e18 where
   this crate returns 1e1 to 1e4, or the same number times `J / (J - 1)` (gls seed 1 index 47,
   130.3 against 65.1). Every one of the 62 F mismatches of seeds 1 to 7 had a
   smallest-to-largest singular value ratio of that block of statsmodels' own `cov_params` below
   5.9e-11 (`meta.slope_cov_ratio`). The cut-off was moved twice by seeds that were not used to
   choose it (1e-15 from seeds 1 to 3, 1e-11 from seeds 1 to 5, ratios up to 3.7e-13 and then
   5.8e-11 failed), so it is now 1e-9, 17 times the largest ratio that failed, and seeds 8 and 9
   ran clean with it. `fvalue` and `f_pvalue` are not compared below it (`f_noise` in
   `tests/differential/regression.rs`). Cases with a ratio between 1e-13 and 1e-9 that are not
   singular also lose the comparison; they all passed. Of the 10800 cases of seeds 1 to 9, 6015
   have a ratio below 1e-9, and 173 of them lie between 5.9e-11 (the largest ratio of a mismatch)
   and 1e-9: that band is not compared. It holds valid but ill-conditioned covariances as well as
   singular ones: ols seed 7 index 375 (ratio 5.8e-11) has a 60-digit F of 2.2946957701e10 and
   both libraries are 1e-6 off it, a comparison that the noise of such a block cannot settle
   either way, and the ratio alone does not separate the two kinds (no gap in its distribution
   between 1e-13 and 1e-8). At ratio 5.8e-11 (ols seed 7 index 375) the
   60-digit value of `mpref.py` is 2.2946957701e10, this crate gave 2.29469218e10 and statsmodels
   2.29468844e10: both are 1e-6 away, the F statistic is that ill-conditioned.
2. **A variance that is zero in theory.** A one-way cluster covariance is a sum of outer products,
   so a zero, negative or NaN diagonal entry is rounding noise (ols seed 3 index 121: two clusters,
   one of them a single observation; statsmodels' `cov_params[0, 0]` is -9.7e-17, so `bse` is NaN,
   this crate's 7.6e-30). Such a case is `meta.gray` (`meta.cluster_zero_variance`): 289 of the
   10800 cases of seeds 1 to 9.
3. **Two-way clustering cancels a variance to noise.** `cov0 + cov1 - cov01` can be negative for
   real (fixture `cluster2_ols_negative_variance`: NaN `bse` in both), and a diagonal entry can
   cancel to zero when the intersection clustering equals one of the others (wls seed 8 index
   260: `bse[1]` 0 here, 1.7e-7 in statsmodels, `tvalues` -inf against -1.3e10). The generator
   computes `|cov_both_ii| / max(|cov0_ii|, |cov1_ii|, |cov01_ii|)` from `cov_cluster_2groups`; the
   case is gray below 1e-9 (`meta.cluster_cancellation`; that case had 1.2e-16; 119 of the 10800
   cases of seeds 1 to 9 are gray by it). The cut-off is a conservative bound on a difference of three terms
   that each carry the error of `(X'X)^-1`; only this one failure motivated it.
4. **Two clusters and an ill-conditioned design** (wls seed 1 index 162, cond 1.35e6; wls seed 7
   index 285, cond 2.6e5, both with 2 clusters): `mpref.py` at 60 digits gives
   `cov_params[0, 0] = 14001173.7070673` against this crate's 14001173.72 (1e-9 relative) and
   statsmodels' 14250837.57 (1.8e-2), and 1620562.41487 against 1620562.4012 (8e-9) and 1619051.92
   (9.3e-4); statsmodels forms `(X'X)^-1 S (X'X)^-1` from the inverse of the normal equations.
   `cond2_tol` (1.4e-2 and 2.7e-4 for them) is exceeded by 1.25 and 3.8 times, so the cluster
   covariance has a factor 8 on the `4e-15 * cond^2` term only (`cluster_amp`,
   `cond2_tol_scaled`); the floor `cond_tol(cond)`, which decides a well-conditioned design, is
   not multiplied. Reviewed after the first round: with the floor restored, seeds 1 to 9 (10800
   cases, local release build) ran with 0 failures again, so no well-conditioned case needed the
   wider floor. No other `bse` or `cov_params` mismatch.

Both gray rules make the whole case gray (`tests/differential/common.rs` turns every mismatch of
a gray case into Gray), so `params`, `fittedvalues` and the covariance entries that are not the
noisy one are not compared in those 289 + 119 cases (154 of them have no other gray reason):
the handler cannot skip a single index, because a NaN in statsmodels against a finite value here
is compared as a class mismatch, and the parity fixtures cover the same estimates without that
noise.

`mpref.py` learned the cluster covariances (`cluster_cov`), one-way and two-way, for these checks.
Final local runs of the release build: seeds 1 to 9, 400 cases for each of the three models,
0 failures (gray per seed and model 9 to 43, documented divergences 0 to 2).

## (z) `het_arch`: the units of the residuals decide whether the auxiliary constant survives (issue #143)

The auxiliary regression of `het_arch` has a constant and the lagged squares of `resid`, so its
conditioning depends on the units of the data. From squares of about 1e16 (residuals of about 1e8)
the singular value of the constant column falls below the pinv cut-off (1e-15 of the largest) and
the fit drops it; from squares about 1e15 times smaller than 1 the lag columns go the same way;
squares that overflow or underflow give NaN. In exact arithmetic LM and F do not depend on the
scale. statsmodels 0.14.6 squares the raw series: for the 15 residuals of
`tests/edge_stats.rs::het_arch_inputs` times 1e8 with `nlags = 2` it gives LM 2.60 instead of 5.95,
with `nlags = 1` LM 0.902 instead of 3.00 and a NaN F, and for a t(3) series of 120 times 1e9 a
negative LM (-3.28 instead of 5.59, the fixture `stats_het_arch_units_t3`).

The library fix: `het_arch` multiplies `resid` by the power of two that puts `max |resid|` in [1, 2)
before squaring (`pow2_normalizer` in `src/stats/diagnostic.rs`). The multiplication is exact apart
from values that become subnormal, so a well-scaled series gives the same statistic to rounding,
and the parity fixtures `stats_het_arch_units_*` (scales 1e8, 1e9, 1e200, 1e-200 and the t(3)
series times 1e9) expect statsmodels on the unscaled series. The scale is taken from the whole
series, not from the rows that enter the lag columns (the only ones the pinv cut-off sees), so
that no square can overflow; the two differ only where the last residual is more than about 1e7
times all the others. The negative-statistic check of #141 stays as a safety net.

The generator rule (`build_het_arch` in `models/stats.py`): where the raw auxiliary design has a
rank below its column count or is gray, and the design of the series normalized the same way
(`pow2_normalized`) has full rank and is not gray, `expected` is statsmodels on the normalized
series, `meta.reference` is `pow2_normalized`, and statsmodels' raw result (`meta.sm_raw`,
`meta.sm_raw_error`) and design (`meta.raw_rank`, `meta.raw_gray`, `meta.raw_cond`) are kept. A
90-digit least-squares fit of the normal equations, without a cut-off, from the raw doubles
(exactly rescaled by a power of two in mpmath), on 25 cases drawn at random from the 264 such cases
of seeds 20270103, 20261227, 11 and 12, agrees with that reference to 2.6e-11 relative or better
(the 2.6e-11 case has an R-squared of 1.3e-5, where (t) applies; all others 7.4e-14 or better),
while statsmodels' raw LM is NaN, 0, negative or off in most of them. The two cases of (b)
give LM 0.127932 and F 0.0105304 (seed 20270103 index 222) and LM 0.0369028 and F 0.0185285 (seed
11 index 237), the 90-digit values. The divergence rule of #141 (a negative statistic outside the
gray band) no longer fires on these seeds and stays for a negative statistic that survives the
normalization.

Reach: with the scales of `arch_series` alone (`10 ** U(-6, 6)` on 30% of the series) only those
2 of the 4000 cases had a raw design that loses a column outside the gray band, so the nightly run
almost never reached the regime. The generator now multiplies 10% of the non-constant series by
`10 ** U(-150, 150)`, drawn after every other draw of the case so that the other cases keep their
inputs. Over the four seeds (1000 het_arch cases each) 364 cases changed their input; of the
others, 63 changed their verdict (62 gray cases are now compared, the (b) case 222 moved from
the documented divergence to a comparison) and 31 of them their reference. 264 cases (199 with
a rank-deficient raw design, 65 with a gray one) use the normalized reference. A local run of the
four seeds has no mismatch and no unexpected `Err` (seed 20270103: 866 pass, 126 statsmodels
errors, 370 statsmodels NaN, 14 documented, 134 gray). The regression line of seed 11 index 237
is now one of the new wide-scale cases (Cauchy residuals near 1e147, statsmodels NaN); the
generator draws it with the wide scale, so the raw negative statistic of #141 is kept by index
222 alone.

## (aa) `cov_params`: an off-diagonal entry that is 0 in exact arithmetic (issue #125)

The whole-harness run of seed 409 on the branch of #120 failed one case: `wls` index 116, HAC
(`maxlags` 3, `use_correction`), n = 4, two dummy columns (observations 0, 1 and 2, 3), weights
from 3e-3 to 9e2, a leverage of 1 - 3.7e-6, condition 4.4. Only the off-diagonal `cov_params`
entries failed: ferrometrics -6.7e-22, statsmodels -2.9e-23, against a relative tolerance of 4.5e-6.

Who is right: both. `tools/differential/mpref.py` (60 digits, on the inputs as doubles) gives
2.3e-68 for the entry, and by hand it is 0: with `a` and `b` the weighted scores `x_ij * e_i` of the
two groups (`a_1 = -a_0`, `b_3 = -b_2`, because the weighted residuals of a dummy group sum to 0), the
cross term of the HAC sum is `-3/4 ab + ab - 1/4 ab` over lags 1 to 3, which cancels. Each library
forms that sum from residuals that carry rounding noise: `e_0 = 3.7e-7` is the difference of two
numbers of size 0.63, so it has a relative error of `eps * 0.63 / 3.7e-7` = 3.8e-10 (`resid_amp`
1.7e6 below), and the products `ab` that should cancel differ by about that relative amount. The entry
left over is 1.7e-10 (ferrometrics) and 7e-12 (statsmodels) of `sqrt(c_00 * c_11)`; the diagonal of
both libraries is off by the same noise (`c_00`: ferrometrics 2.8e-10, statsmodels 4.6e-11 relative
to the 60-digit value). There is no defect in `src/regression`: the same value comes out of any
implementation that forms `e = y - X b`.

The harness compared that entry relative to itself (relative 4.5e-6) with an absolute floor of 1e-12
of the largest entry of the field (here 1.2e-22, against a difference of 6.4e-22). An entry
that is 0 in exact arithmetic (orthogonal dummy groups, a HAC sum whose terms cancel) can never
pass that way. The leverage rule of (w) does not apply: HAC does not divide by `1 - h`, and the
cut-off of `leverage_one` is 1e-6 at this condition, so the case stays non-gray.

Measurement (`tools/differential/cov_noise_ref.py` with the `cov_params_probe` test of
`tests/differential/regression.rs`, a 60-digit reference of `mpref.py`): seeds 409 to 414, 400
cases each of ols, wls and gls, every full-rank case with a robust covariance (HC0 to HC3, HAC;
gray cases excluded) and every entry, 85,001 entries of 2,332 cases (GLS with n up to 40 only: the
60-digit solve of the larger ones takes minutes). The quantity compared is `|rust - statsmodels| /
sqrt(c_ii * c_jj)` of the entry, against `eps * resid_amp * cond * leverage_amp`, where
`resid_amp = max_i |y_i| / |e_i|` of the weighted response and residuals
(`meta.resid_amp` of the generator, at most `1 / eps`; the relative error of the worst residual
in units of eps), `cond` is the condition number of the design and `leverage_amp = 1 + k / (1 - h_max)`
(k = 1 for HC2, 2 for HC3, 0 otherwise; the factor the handler already uses for `tol_cov`).
Condition below 1e3 (1,330 cases, 32,249 off-diagonal entries; the norm-wise floor
`tol * max|cov|` already covers the rest):

| Covariance | Entries | Largest ratio | Without `leverage_amp` |
|---|---|---|---|
| HAC | 12,154 | 7.4 | 7.4 |
| HC0 | 4,946 | 1.0 | 1.0 |
| HC1 | 3,982 | 0.53 | 0.53 |
| HC2 | 4,627 | 0.15 | 2.6 |
| HC3 | 6,540 | 0.11 | 36 |

The largest ratio over all is 7.4 (ols, HAC, seed 411 index 132, condition 257). The HC3 ratio
without `leverage_amp` reaches 36 (gls seed 413 index 304), which is why the factor of the
handler's `tol_cov` is part of the unit. The floor (`COV_NOISE_FACTOR` in
`tests/differential/regression.rs`, used for off-diagonal entries of robust covariances at
condition below 1e3) is 16 times that unit, about twice the largest ratio:
`clamp_tol(16 * eps * resid_amp * cond * leverage_amp) * sqrt(c_ii * c_jj)`.
For the failing case it is 16 * 2.2e-16 * 1.7e6 * 4.4 = 2.7e-8 of `sqrt(c_00 * c_11)` = 1.1e-19,
against a difference of 6.4e-22. 323 of the 32,249 entries exceed one unit of
`eps * resid_amp * cond` (HC2 and HC3 without `leverage_amp` among them).

`resid_amp` is a maximum over the observations, not an average weighted by how much each
observation's score contributes to the covariance. One residual that is rounding noise (an
observation fitted exactly, a leverage of 1) sets `resid_amp` to its cap `1 / eps` for the whole
case, although its score adds almost nothing to the sandwich. The unit is therefore an upper bound
of the noise of the entries of such a case, and a factor weighted by each observation's score
(`|x_i e_i|` against the sum) would be tighter. That is a note, not done: the floor is sized by what
was measured with this unit.

The fraction is capped at `MAX_TOL` (5%) of `sqrt(c_ii * c_jj)` (`cov_noise_frac` in
`tests/differential/regression.rs`, with a unit test at `resid_amp = 1 / eps`) and never goes
through `clamp_tol`, so that an off-diagonal entry is always compared. A first version passed it
through `clamp_tol` and skipped every off-diagonal entry of a case above 5% (1 more ols case on seed
409, 276 against 275 cases with a skipped field). A noise of more than 5% of `sqrt(c_ii * c_jj)` in
an off-diagonal entry would put the diagonal of that case far outside its own tolerance too, so the
cap adds no failure mode of its own: seeds 409 to 414 (ols, wls and gls, 400 cases each, release,
the generator of this branch) have no mismatch, and in seed 409 the floor reaches the cap in 62
robust cases of condition below 1e3 (`16 * eps * resid_amp * cond * leverage_amp` above 0.05), all of
them `meta.gray`. Cases skipped at 5% in
the seeds 409 to 414 (ols / wls / gls): 275 / 244 / 270, 256 / 247 / 242, 249 / 231 / 265,
270 / 249 / 257, 257 / 234 / 259 and 259 / 225 / 261. The one wls case more than without the floor
on seed 409 (244 against 243) is index 116 itself, which is counted as skipped once it is no longer
a mismatch; its floor is 2.7e-8.

The generator records `meta.resid_amp` for every ols, wls and gls case. The case is kept as
`tests/differential/regressions/wls.jsonl` (CI input regenerated, `meta.source`).

## (ab) Confidence limits of a coefficient far below the norm of the parameters (issue #151)

A pre-release run of seed 20270105 on main (d4cab98, run 53297415254) failed one case,
`gls_cluster` index 42. It is a GLS fit with a diagonal sigma and a two-way cluster covariance
(3 and 15 clusters, `use_t`, `df_correction`, alpha 0.1), n 15, 3 columns of rank 2. Column 1 is
about 1e-12 times the size of the others (`scales` extreme) and lies in their span to rounding
(`collinear` fp: singular values 2.1e7, 1.1e7 and 3.7e-29 of the first). Only `conf_int_lower[1]`
and `conf_int_upper[1]` failed, at 1.2e-4 and 1.4e-4 relative against 1e-5.

Who is right: ferrometrics. The minimum-norm solution makes `params[1]` 5.7e-13, against a
parameter norm of about 1. An 80-digit rank-2 truncated SVD of the same inputs (as doubles, with
`mpmath.svd_r`) gives 5.70397633673e-13. ferrometrics' limits give 5.7039763367e-13
(`(lower + upper) / 2`), 1e-11 relative. statsmodels gives 5.70311e-13 on the runner (1.5e-4) and
5.70363e-13 on this machine (6.0e-5), so its value is not reproducible across machines. The
null vector of the design is (2.1e-29, -1, -6.9e-13), so the two kept right singular vectors have
tiny column-1 entries (5.1e-13 and -4.6e-13), and `params[1]` is built from exactly those. numpy's
SVD gets them to about 0.14 eps absolute (-3.1e-17 and 2.8e-17), a relative error of 6.0e-5, the
error of statsmodels' `params[1]` and `bse[1]` on this machine. ferrometrics' one-sided Jacobi SVD
has an error of order eps per column ((a) 1), so the small column keeps its digits. An
independent read-only check (90 digits, following statsmodels' `pinv_extended`, whitening and
`cov_cluster_2groups`) found ferrometrics' `params[1]` 2.4e-16 and `bse[1]` 1.3e-15 off, and
statsmodels 1.5e-4 and 1.3e-4.

The harness: `params` and `bse` passed. Below condition 1e3 they get the default absolute floor,
`ABS_FLOOR` (1e-12) times their largest entry (statsmodels' error in `params[1]` 8.7e-17 against a floor
of 8.3e-13). The confidence limits set a per-entry floor, `tol_t * (|b| + 2 se)` (1.7e-17 here),
which replaces that default (`abs_each`), so each limit was compared more tightly than the two
numbers it is made of. The limits keep their per-entry floor, but it now never goes below the
floor of `params` plus `q` times the floor of `bse` (`ci_inherited_floor`): below condition 1e3
`ABS_FLOOR * (max|params| + q * max|bse|)`, above it the norm-wise floors of the two fields,
`tol_params * max|params| + q * tol_cov * max|bse|`. `q` is the quantile read off the limits,
`(hi - lo) / (2 se)`; it is 2.92 here, t with 2 degrees of freedom at alpha 0.1. So a limit is
never compared more tightly than the two fields it is made of, and no entry of normal size gets a
wider tolerance than they have. For an entry below that floor the limits are not compared in any
meaningful way (here the floor, 3.2e-12, is 3 times `|lower[1]|`), exactly as `params[1]` and
`bse[1]` are not. The errors measured scale as `eps * (max|params| + q * max|bse|)` (7.1e-16 here,
statsmodels 0.43 of it), so a factor near 1e-14 instead of `ABS_FLOOR` would still check such a
limit to a few percent. That needs a measurement over many cases first, and it would apply to
`params` and `bse` too. The CI input is kept as
`tests/differential/regressions/gls_cluster.jsonl`. It fails without the change (1 mismatch) and
passes with it.

## Run log 0.1.1 (release, pinned environment, Linux)

Seeds 20261219 and 20261220, 400 cases for each of 24 models: no mismatch. Gray share: probit 221, logit 151,
het_white 121, glm 88, durbin_watson 33, wls 25, anova 24, arima 16, sarimax 14, vif 14, ols 10,
gls 7, het_breuschpagan 3, all others 0.

## Run log 0.1.0 (release, statsmodels 0.14.6)

Seeds 301-303, 1000 cases per model and seed (3000 per model); ARIMA and SARIMAX seed 11, 200 cases
each. `pass` counts everything that did not fail; `gray` is a mismatch on an ill-posed input that
is printed but does not fail; `smError` is the number of cases where statsmodels raised.

| model | cases | failures | gray | smError |
|---|---|---|---|---|
| ols | 3000 | 0 | 59 | 0 |
| wls | 3000 | 0 | 209 | 162 |
| gls | 3000 | 0 | 46 | 0 |
| glm | 3000 | 1 | 704 | 378 |
| logit | 3000 | 0 | 1173 | 565 |
| probit | 3000 | 0 | 1707 | 350 |
| durbin_watson, jarque_bera, omni_normtest, ttest_ind, ztest | 3000 each | 0 | 0-268 | 0-257 |
| het_breuschpagan | 3000 | 0 | 31 | 0 |
| het_white | 3000 | 0 | 832 | 122 |
| vif | 3000 | 0 | 76 | 0 |
| anova (types 1-3, classical and robust) | 3000 | 0 | 175 | 62 |
| acf, pacf, adfuller, kpss, ljungbox, autoreg | 3000 each | 0 | 0 | 0-950 |
| arima | 200 | 0 | 6 | 19 |
| sarimax | 200 | 0 | 10 | 3 |
| formula | 3000 | 0 | 0 | 288 |

The single failure left: GLM gaussian / inverse-power link / HC2 (seed 302, index 423), n = 36,
near-collinear design: bse differs by 4.9e-3 although the design condition number is 71 (the near
collinear column is 3e-6 from a combination of the others). Analysed in (h): rounding in
statsmodels' sandwich, whose Hessian is far worse conditioned than the design
([issue #21](https://github.com/kzcat/ferrometrics/issues/21)).
