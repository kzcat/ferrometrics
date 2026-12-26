//! Generalized linear model fitted by IRLS, after
//! `statsmodels.genmod.generalized_linear_model.GLM`.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

use super::cov::CovType;
use super::families::{Family, Link};
use crate::error::{Error, Result};
use crate::stats::contrast::{
    self, Constraint, Inference, LinearConstraint, MultiCompResult, TTestPairwiseOptions,
    TTestResults, WaldOptions, WaldTestResults, WaldTestTermsOptions, WaldTestTermsResults,
    linear_constraint,
};
use crate::tools::ModelNames;

/// Maximum number of IRLS iterations (`maxiter=100` in statsmodels).
const MAXITER: usize = 100;
/// Convergence tolerance on the change in scaled deviance (`tol=1e-8`, absolute,
/// as in `_check_convergence(..., atol=tol, rtol=0)`).
const TOL: f64 = 1e-8;
/// Relative cutoff for small singular values in the weighted least squares step.
const PINV_RCOND: f64 = 1e-15;

/// How the dispersion (`scale`) is estimated, the `scale=` argument of
/// `GLM.fit` in statsmodels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Scale {
    /// `scale=None`: 1 for Binomial, Poisson and Negative Binomial, the
    /// Pearson estimate otherwise.
    #[default]
    Default,
    /// `scale='X2'`: Pearson chi-squared divided by `df_resid`. Fitting returns
    /// an error if `df_resid` is not positive or the estimate is not finite and
    /// positive (for example for a perfect fit).
    X2,
    /// `scale='dev'`: deviance divided by `df_resid`, with the same checks as
    /// [`Scale::X2`].
    Dev,
    /// A fixed value, `scale=2.5`. It must be finite and positive.
    Fixed(f64),
}

/// Options of [`Glm::fit_with`], mirroring the `scale=` and `cov_type=` arguments
/// of `GLM.fit`.
///
/// The struct is `#[non_exhaustive]` so that options such as `maxiter` can be
/// added later: start from [`FitOptions::new`] and use the builder methods.
///
/// ```
/// use ferrometrics::genmod::{CovType, FitOptions, Scale};
///
/// // Python: model.fit(cov_type="HAC", cov_kwds={"maxlags": 2}, scale="X2")
/// let opts = FitOptions::new().cov_type(CovType::hac(2)).scale(Scale::X2);
/// assert_eq!(opts.scale, Scale::X2);
/// assert_eq!(opts.cov_type.name(), "HAC");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct FitOptions {
    /// Covariance estimator for `params` (default: non-robust).
    pub cov_type: CovType,
    /// Dispersion estimator (default: the family's default).
    pub scale: Scale,
}

impl FitOptions {
    /// Default options: `cov_type='nonrobust'`, `scale=None`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the covariance type.
    pub fn cov_type(mut self, cov_type: CovType) -> Self {
        self.cov_type = cov_type;
        self
    }

    /// Set the scale estimator.
    pub fn scale(mut self, scale: Scale) -> Self {
        self.scale = scale;
        self
    }
}

/// Generalized linear model, mirroring `statsmodels.api.GLM(endog, exog, family=...)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]). The default link of the family is used
/// unless [`Glm::link`] is called.
///
/// # Examples
///
/// A Poisson regression with the default log link:
///
/// ```
/// use ferrometrics::genmod::{Family, Glm};
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.GLM(y, sm.add_constant(x), family=sm.families.Poisson()).fit()
/// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
/// let y = DVector::from_vec(vec![1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0]);
/// let res = Glm::new(y, add_constant(&x), Family::Poisson)?.fit()?;
/// assert!(res.converged);
/// assert!((res.params[1] - 1.354_828_282).abs() < 1e-7);
/// assert!((res.bse[1] - 0.291_166_283_7).abs() < 1e-7);
/// assert!((res.deviance - 1.527_348_320_6).abs() < 1e-7);
/// assert!((res.llf - -16.727_642_028_2).abs() < 1e-7);
///
/// // Python: res.conf_int(0.05); GLM uses normal quantiles.
/// let (lower, upper) = res.conf_int(0.05)?;
/// assert!((lower[1] - 0.784_152_852_4).abs() < 1e-7);
/// assert!((upper[1] - 1.925_503_711_5).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
///
/// Grouped binomial data (`successes` and `failures` per row) use
/// [`Glm::binomial_counts`]; offsets, exposure and weights are builder methods
/// ([`Glm::offset`], [`Glm::exposure`], [`Glm::freq_weights`],
/// [`Glm::var_weights`]).
#[derive(Debug, Clone)]
pub struct Glm {
    pub(super) y: DVector<f64>,
    pub(super) x: DMatrix<f64>,
    pub(super) family: Family,
    pub(super) link: Link,
    /// `offset=` argument, if given.
    offset: Option<DVector<f64>>,
    /// `log(exposure)`, if `exposure=` was given.
    log_exposure: Option<DVector<f64>>,
    pub(super) n_trials: DVector<f64>,
    pub(super) freq_weights: DVector<f64>,
    pub(super) var_weights: DVector<f64>,
    names: ModelNames,
}

/// Fitted GLM. Field names follow `GLMResults` in statsmodels.
///
/// A successful fit has finite `params`, `bse`, `cov_params`,
/// `normalized_cov_params`, `fittedvalues`, `scale`, `deviance`,
/// `null_deviance` and `pearson_chi2`. The exceptions, where statsmodels returns
/// the same non-finite numbers for valid input, are documented on `tvalues`,
/// `pvalues` and `llf`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GlmResults {
    /// Estimated coefficients.
    pub params: DVector<f64>,
    /// Standard errors of `params` (robust if a robust `cov_type` was requested).
    pub bse: DVector<f64>,
    /// `params / bse` (z statistics; statsmodels uses the normal distribution for GLM).
    /// NaN or infinite where `bse` is zero (for example a column of zeros), as in
    /// statsmodels.
    pub tvalues: DVector<f64>,
    /// Two-sided p-values from the standard normal distribution. NaN where
    /// `tvalues` is NaN.
    pub pvalues: DVector<f64>,
    /// Covariance matrix of `params`: `normalized_cov_params * scale`, or the
    /// robust sandwich estimate for a robust `cov_type`.
    pub cov_params: DMatrix<f64>,
    /// `(X'WX)^-1` from the last IRLS step.
    pub normalized_cov_params: DMatrix<f64>,
    /// Fitted mean response `mu` (`fittedvalues`).
    pub fittedvalues: DVector<f64>,
    /// Number of observations (rows of the data, ignoring weights).
    pub nobs: f64,
    /// Weighted number of observations: the sum of `freq_weights` (`model.wnobs`).
    pub wnobs: f64,
    /// Model degrees of freedom: `rank(X) - 1`.
    pub df_model: f64,
    /// Residual degrees of freedom: `wnobs - df_model - 1`.
    pub df_resid: f64,
    /// Dispersion: see [`Scale`]. By default 1 for Binomial, Poisson and Negative
    /// Binomial and Pearson chi2 / `df_resid` otherwise.
    pub scale: f64,
    /// Deviance of the fitted model.
    pub deviance: f64,
    /// Deviance of the intercept-only model (with the same offset).
    pub null_deviance: f64,
    /// Pearson chi-squared statistic.
    pub pearson_chi2: f64,
    /// Log-likelihood. For a Gaussian family with identity link this is the
    /// concentrated log-likelihood, as in statsmodels. NaN for a Tweedie family
    /// with `var_power` outside `[1, 2]` unless `eql` is set (statsmodels has no
    /// exact likelihood there), and infinite for the Tweedie EQL likelihood at
    /// `y = 0`. The exact Tweedie likelihood is also NaN where its series does not
    /// converge. For every other family, and for a Tweedie fit with `var_power >= 1`
    /// whose fitted mean is not positive (statsmodels returns NaN or raises there), fitting
    /// returns an error instead of a non-finite log-likelihood. Observations with a zero weight add nothing to it.
    pub llf: f64,
    /// Log-likelihood of the intercept-only model, evaluated at the estimated
    /// `scale`. Non-finite in the same cases as `llf`.
    pub llnull: f64,
    /// Akaike information criterion: `-2 llf + 2 (df_model + 1)`. Non-finite
    /// where `llf` is.
    pub aic: f64,
    /// What `res.bic` returns in statsmodels 0.14: the deviance based
    /// definition, identical to [`GlmResults::bic_deviance`].
    pub bic: f64,
    /// `deviance - df_resid * ln(wnobs)`.
    pub bic_deviance: f64,
    /// `-2 llf + (df_model + 1) ln(wnobs)`. Non-finite where `llf` is.
    pub bic_llf: f64,
    /// Whether the IRLS convergence criterion was met within the iteration limit.
    pub converged: bool,
    /// Number of IRLS iterations performed.
    pub iterations: usize,
    /// Family of the model.
    pub family: Family,
    /// Link function of the model.
    pub link: Link,
    /// Covariance estimator used for `bse`, `cov_params`, `pvalues` and `conf_int`.
    pub cov_type: CovType,
    /// Name of the response (`y` unless the model was built from a formula).
    pub endog_name: String,
    /// Names of the parameters, in the order of `params`: `const`, `x1`, ... by
    /// default, or the design matrix column names of a formula.
    pub exog_names: Vec<String>,
    /// The fitted formula design, patsy's `model.data.design_info`: `Some` for a model built
    /// by the [`formula`](crate::formula) functions, `None` for the array API. It gives the
    /// terms of the formula and their columns
    /// ([`DesignInfo::term_name_slices`](crate::formula::DesignInfo::term_name_slices)), which
    /// `wald_test_terms` and `t_test_pairwise` use, and builds the design of new observations
    /// ([`DesignInfo::build`](crate::formula::DesignInfo::build)).
    pub design_info: Option<crate::formula::DesignInfo>,
}

impl Glm {
    /// Create a model with the family's default link, no offset and a single trial
    /// per observation.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>, family: Family) -> Result<Self> {
        crate::validate::check_design(&y, &x)?;
        let n = y.len();
        family.validate()?;
        if let Some(bad) = y.iter().find(|v| !family.check_endog(**v)) {
            return Err(Error::InvalidInput(format!(
                "response value {bad} is outside the support of the {family:?} family"
            )));
        }
        let names = ModelNames::default_for(&x);
        Ok(Self {
            y,
            x,
            family,
            names,
            link: family.default_link(),
            offset: None,
            log_exposure: None,
            n_trials: DVector::from_element(n, 1.0),
            freq_weights: DVector::from_element(n, 1.0),
            var_weights: DVector::from_element(n, 1.0),
        })
    }

    /// Binomial model for grouped data, like `GLM(np.column_stack([successes, failures]), ...)`.
    ///
    /// The response becomes the proportion `successes / (successes + failures)` and
    /// the number of trials is used as a weight.
    pub fn binomial_counts(
        successes: &DVector<f64>,
        failures: &DVector<f64>,
        x: DMatrix<f64>,
    ) -> Result<Self> {
        if successes.len() != failures.len() {
            return Err(Error::DimensionMismatch {
                y: successes.len(),
                x: failures.len(),
            });
        }
        let n_trials = successes + failures;
        if n_trials.iter().any(|t| t.is_nan() || *t <= 0.0) {
            return Err(Error::InvalidInput(
                "every row needs at least one trial".into(),
            ));
        }
        let y = successes.component_div(&n_trials);
        let mut model = Self::new(y, x, Family::Binomial)?;
        model.n_trials = n_trials;
        Ok(model)
    }

    /// Name the response and the columns of the design matrix, like the
    /// `endog_names` / `exog_names` statsmodels derives from a formula.
    /// The names are carried by the fitted results.
    pub fn with_names(
        mut self,
        endog_name: impl Into<String>,
        exog_names: Vec<String>,
    ) -> Result<Self> {
        self.names = ModelNames::checked(endog_name, exog_names, &self.x)?;
        Ok(self)
    }

    /// Names of the response and of the design matrix columns.
    pub fn names(&self) -> &ModelNames {
        &self.names
    }

    /// Attach the fitted formula design; its columns must be those of the names.
    pub(crate) fn with_design_info(mut self, info: crate::formula::DesignInfo) -> Self {
        debug_assert_eq!(info.column_names(), self.names.exog.as_slice());
        self.names.design_info = Some(info);
        self
    }

    /// Use a non-default link, validated against the family like statsmodels does.
    ///
    /// Also rejects a [`Link::Power`] with a non-finite or zero exponent and a
    /// [`Link::NegativeBinomial`] whose `alpha` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm, Link};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log())).fit()
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![1.2, 1.9, 1.4, 2.8, 3.1, 3.6, 5.0, 5.9, 7.7, 9.6]);
    /// let res = Glm::new(y.clone(), add_constant(&x), Family::Gamma)?
    ///     .link(Link::Log)?
    ///     .fit()?;
    /// assert!((res.params[1] - 1.126_369_392_9).abs() < 1e-7);
    /// // The Gamma family estimates its scale (Pearson chi2 / df_resid).
    /// assert!((res.scale - 0.019_384_969_7).abs() < 1e-7);
    ///
    /// // A link that the family does not accept is an error, as in statsmodels.
    /// assert!(Glm::new(y, add_constant(&x), Family::Gamma)?.link(Link::Logit).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn link(mut self, link: Link) -> Result<Self> {
        link.validate()?;
        self.family.check_link(link)?;
        self.link = link;
        Ok(self)
    }

    /// One value per observation, all finite.
    fn check_len(&self, name: &str, v: &DVector<f64>) -> Result<()> {
        if v.len() != self.y.len() {
            return Err(Error::DimensionMismatch {
                y: self.y.len(),
                x: v.len(),
            });
        }
        crate::validate::check_finite(name, v.as_slice())
    }

    /// Add an offset to the linear predictor (`offset=` in statsmodels). It needs
    /// one finite value per observation.
    pub fn offset(mut self, offset: DVector<f64>) -> Result<Self> {
        self.check_len("offset", &offset)?;
        self.offset = Some(offset);
        Ok(self)
    }

    /// Add `ln(exposure)` to the linear predictor (`exposure=` in statsmodels).
    /// Requires the log link (checked when fitting) and one finite, positive value
    /// per observation. It is added to any `offset`.
    pub fn exposure(mut self, exposure: &DVector<f64>) -> Result<Self> {
        self.check_len("exposure", exposure)?;
        if let Some(i) = exposure.iter().position(|e| *e <= 0.0) {
            return Err(Error::InvalidInput(format!(
                "exposure must be positive, but exposure[{i}] is {}",
                exposure[i]
            )));
        }
        self.log_exposure = Some(exposure.map(f64::ln));
        Ok(self)
    }

    /// Frequency weights (`freq_weights=` in statsmodels): each row counts
    /// `w_i` times in the likelihood, in `nobs` degrees of freedom and in the
    /// covariance matrix. Weights must be finite and non-negative, and at least
    /// one must be positive (checked when fitting). A zero weight removes the
    /// observation from the fit. As in statsmodels, the observations are counted by
    /// their total weight (`wnobs`): two rows of weight 5 can fit two coefficients.
    /// [`Error::InsufficientObservations`] is returned only when the design has
    /// no more rows than its rank and the total weight is not above the rank; with
    /// more rows than the rank, a total weight not above it is an error only for an
    /// estimated scale (no residual degrees of freedom).
    pub fn freq_weights(mut self, weights: DVector<f64>) -> Result<Self> {
        self.check_len("freq_weights", &weights)?;
        if weights.iter().any(|w| *w < 0.0) {
            return Err(Error::InvalidInput(
                "freq_weights must be non-negative".into(),
            ));
        }
        self.freq_weights = weights;
        Ok(self)
    }

    /// Variance (analytic) weights (`var_weights=` in statsmodels): row `i` has
    /// variance `scale * V(mu_i) / w_i`. Weights must be finite and non-negative.
    /// A zero weight removes the observation from the fit.
    pub fn var_weights(mut self, weights: DVector<f64>) -> Result<Self> {
        self.check_len("var_weights", &weights)?;
        if weights.iter().any(|w| *w < 0.0) {
            return Err(Error::InvalidInput(
                "var_weights must be non-negative".into(),
            ));
        }
        self.var_weights = weights;
        Ok(self)
    }

    /// Product of frequency and variance weights (`model.iweights`).
    pub(super) fn iweights(&self) -> DVector<f64> {
        self.freq_weights.component_mul(&self.var_weights)
    }

    /// Offset and log-exposure combined (`_offset_exposure`), `None` if neither was given.
    fn offset_exposure(&self) -> Option<DVector<f64>> {
        match (&self.offset, &self.log_exposure) {
            (None, None) => None,
            (Some(o), None) => Some(o.clone()),
            (None, Some(e)) => Some(e.clone()),
            (Some(o), Some(e)) => Some(o + e),
        }
    }

    /// Fit by IRLS with statsmodels' defaults (`maxiter=100`, `tol=1e-8`, deviance
    /// criterion), a non-robust covariance and the family's default scale.
    /// See [`Glm`] for an example and [`Glm::fit_with`] for the options.
    pub fn fit(&self) -> Result<GlmResults> {
        self.fit_with(&FitOptions::default())
    }

    /// Fit by IRLS with the given `scale` and `cov_type`, like
    /// `GLM.fit(scale=..., cov_type=...)`.
    ///
    /// Returns an error instead of non-finite results when
    ///
    /// * the weights have no positive sum;
    /// * `scale` is [`Scale::Fixed`] with a value that is not finite and positive;
    /// * the scale is estimated (`X2`, `dev`, or the default of the Gamma, Gaussian,
    ///   inverse Gaussian and Tweedie families) but `df_resid` is not positive or
    ///   the estimate is not finite and positive (statsmodels returns `inf`, `nan`
    ///   or 0 there);
    /// * the log-likelihood is not finite, except for the Tweedie cases documented
    ///   on [`GlmResults::llf`];
    /// * a variance of the covariance matrix is negative (statsmodels returns NaN
    ///   standard errors; this happens with the uniform HAC kernel and a window
    ///   close to `nobs`);
    /// * a coefficient, covariance or fitted value is not finite;
    /// * a robust covariance is requested for a rank-deficient design (singular
    ///   Hessian; statsmodels inverts it with `numpy.linalg.inv` and returns
    ///   arbitrary numbers).
    ///
    /// For the robust covariance types observations with a zero weight are left
    /// out of the sums (statsmodels returns NaN, see [`CovType`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{CovType, Family, FitOptions, Glm, Scale};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0]);
    /// let model = Glm::new(y, add_constant(&x), Family::Poisson)?;
    ///
    /// // Python: model.fit(cov_type="HC0")
    /// let robust = model.fit_with(&FitOptions::new().cov_type(CovType::Hc0))?;
    /// assert!((robust.bse[1] - 0.104_518_549_3).abs() < 1e-7);
    ///
    /// // Python: model.fit(scale="X2"), a quasi-Poisson fit
    /// let quasi = model.fit_with(&FitOptions::new().scale(Scale::X2))?;
    /// assert!((quasi.scale - 0.178_348_317_6).abs() < 1e-7);
    /// assert!((quasi.bse[1] - 0.122_963_323_2).abs() < 1e-7);
    ///
    /// // A fixed scale must be positive.
    /// assert!(model.fit_with(&FitOptions::new().scale(Scale::Fixed(-1.0))).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn fit_with(&self, opts: &FitOptions) -> Result<GlmResults> {
        let n = self.y.len();
        if self.log_exposure.is_some() && self.link != Link::Log {
            return Err(Error::InvalidInput(
                "exposure can only be used with the log link function".into(),
            ));
        }
        if let Scale::Fixed(s) = opts.scale {
            crate::validate::check_positive("scale", s)?;
        }
        let svd = crate::linalg::svd(&self.x)?;
        let max_sv = svd.singular_values.max();
        // numpy.linalg.matrix_rank: tol = S.max() * max(M, N) * eps.
        let rank_tol = max_sv * self.x.nrows().max(self.x.ncols()) as f64 * f64::EPSILON;
        crate::linalg::check_scale(&svd.singular_values, rank_tol, "design matrix")?;
        let rank = svd.rank(rank_tol);
        // statsmodels has no check of the number of rows against the rank: it counts
        // `wnobs = freq_weights.sum()` observations (`df_resid = wnobs - df_model - 1`), so
        // fewer rows than parameters are fine when the frequency weights add up to more.
        // More rows than the rank but a total weight not above it (`n > rank`,
        // `wnobs <= rank`) is left to the `df_resid` check below, which only an estimated
        // scale needs.
        let wnobs = self.freq_weights.sum();
        if n <= rank && wnobs <= rank as f64 {
            return Err(Error::InsufficientObservations { nobs: n, rank });
        }
        if rank < self.x.ncols() && opts.cov_type != CovType::NonRobust {
            return Err(Error::LinAlg(format!(
                "a robust covariance needs a full-rank design, but the design matrix has rank \
                 {rank} for {} columns (its Hessian is singular)",
                self.x.ncols()
            )));
        }
        let iw = self.iweights();
        if !(wnobs > 0.0 && wnobs.is_finite() && iw.sum() > 0.0 && iw.sum().is_finite()) {
            return Err(Error::InvalidInput(
                "the weights need a finite, positive sum: all freq_weights * var_weights \
                 are zero or the weights overflow"
                    .into(),
            ));
        }
        let df_model = rank as f64 - 1.0;
        let df_resid = wnobs - df_model - 1.0;
        if self.estimates_scale(opts.scale) && df_resid <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "the scale cannot be estimated: df_resid = {df_resid} is not positive \
                 (weighted nobs {wnobs}, rank {rank})"
            )));
        }
        let offset = self.offset_exposure().unwrap_or_else(|| DVector::zeros(n));

        let fit = self.irls(&self.x, &offset, None, df_resid, opts.scale, true)?;
        let mu = &fit.mu;
        let nobs = n as f64;

        let deviance = self.deviance_of(mu);
        let pearson_chi2 = self
            .active_rows()
            .map(|i| {
                (self.y[i] - mu[i]).powi(2) / self.family.variance(mu[i]) * iw[i] * self.n_trials[i]
            })
            .sum::<f64>();

        let null_mu = self.null_mu(wnobs)?;
        let null_deviance = self.deviance_of(&null_mu);
        let llnull = self.loglike_of(&null_mu, fit.scale);

        let llf_scale = if self.family == Family::Gaussian && self.link.is_identity() {
            // Concentrated Gaussian log-likelihood (scale profiled out).
            self.active_rows()
                .map(|i| (self.y[i] - mu[i]).powi(2) * iw[i])
                .sum::<f64>()
                / wnobs
        } else {
            fit.scale
        };
        let llf = self.loglike_of(mu, llf_scale);

        let k_params = df_model + 1.0;
        let aic = -2.0 * llf + 2.0 * k_params;
        let bic_deviance = deviance - df_resid * wnobs.ln();
        let bic_llf = -2.0 * llf + k_params * (df_model + df_resid + 1.0).ln();

        let cov_params = match opts.cov_type {
            CovType::NonRobust => &fit.normalized_cov_params * fit.scale,
            robust => self.robust_cov(mu, fit.scale, robust)?,
        };
        if let Some(i) = cov_params.diagonal().iter().position(|v| *v < 0.0) {
            // statsmodels takes the square root and returns NaN standard errors.
            return Err(Error::LinAlg(format!(
                "the {} covariance matrix has a negative variance for parameter {i}; \
                 a HAC estimate with the uniform kernel is not positive semi-definite, \
                 so use the Bartlett kernel or a shorter window",
                opts.cov_type.name()
            )));
        }
        let bse = cov_params.diagonal().map(f64::sqrt);
        let tvalues = fit.params.component_div(&bse);
        let normal = Normal::new(0.0, 1.0).map_err(|e| Error::LinAlg(e.to_string()))?;
        let pvalues = tvalues.map(|z| 2.0 * normal.cdf(-z.abs()));

        let results = GlmResults {
            params: fit.params,
            bse,
            tvalues,
            pvalues,
            cov_params,
            normalized_cov_params: fit.normalized_cov_params,
            fittedvalues: fit.mu,
            nobs,
            wnobs,
            df_model,
            df_resid,
            scale: fit.scale,
            deviance,
            null_deviance,
            pearson_chi2,
            llf,
            llnull,
            aic,
            bic: bic_deviance,
            bic_deviance,
            bic_llf,
            converged: fit.converged,
            iterations: fit.iterations,
            family: self.family,
            link: self.link,
            cov_type: opts.cov_type,
            endog_name: self.names.endog.clone(),
            exog_names: self.names.exog.clone(),
            design_info: self.names.design_info.clone(),
        };
        self.check_results(&results)?;
        Ok(results)
    }

    /// Reject non-finite estimates that statsmodels would return as `nan`/`inf`
    /// for input that cannot give a meaningful model.
    fn check_results(&self, r: &GlmResults) -> Result<()> {
        let finite = |name: &str, values: &[f64]| {
            if values.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(Error::LinAlg(format!(
                    "{name} is not finite; the model is degenerate or numerically unstable"
                )))
            }
        };
        finite("params", r.params.as_slice())?;
        finite("bse", r.bse.as_slice())?;
        finite("cov_params", r.cov_params.as_slice())?;
        finite("normalized_cov_params", r.normalized_cov_params.as_slice())?;
        finite("fittedvalues", r.fittedvalues.as_slice())?;
        finite("scale", &[r.scale])?;
        finite("deviance", &[r.deviance])?;
        finite("null_deviance", &[r.null_deviance])?;
        finite("pearson_chi2", &[r.pearson_chi2])?;
        // statsmodels documents NaN (var_power outside [1, 2]) and infinite (EQL at
        // y = 0) log-likelihoods for the Tweedie family only.
        if !matches!(self.family, Family::Tweedie { .. }) {
            finite("llf", &[r.llf])?;
            finite("llnull", &[r.llnull])?;
        }
        // Those are properties of the input. A Tweedie fit with `var_power >= 1` whose fitted mean
        // is not positive (the maximum is on the boundary, `mu -> 0`, and IRLS ends a rounding
        // error beyond it) has a log-likelihood that is not finite because of the fit: reject it,
        // as for the other families. statsmodels returns NaN for `llf` there, or its IRLS fails
        // with "NaN, inf or invalid value detected in weights" when an iterate lands on `mu = 0`
        // exactly (the weight `1 / mu` is infinite).
        if let Family::Tweedie { var_power, .. } = self.family {
            if var_power >= 1.0 && !(r.llf.is_finite() && r.llnull.is_finite()) {
                if let Some(i) = self
                    .active_rows()
                    .find(|&i| r.fittedvalues[i].is_nan() || r.fittedvalues[i] <= 0.0)
                {
                    return Err(Error::LinAlg(format!(
                        "llf is not finite: the fitted mean of observation {i} is {}, outside the \
                         domain (0, inf) of the Tweedie family with var_power {var_power}; the \
                         maximum likelihood estimate is on the boundary of the parameter space",
                        r.fittedvalues[i]
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether the scale is estimated from the residuals (rather than fixed).
    fn estimates_scale(&self, scale: Scale) -> bool {
        match scale {
            Scale::Default => !self.family.fixed_scale(),
            Scale::X2 | Scale::Dev => true,
            Scale::Fixed(_) => false,
        }
    }

    /// Rows with a positive weight (`freq_weights * var_weights`). The others
    /// contribute nothing to sums over observations.
    fn active_rows(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.y.len()).filter(|&i| self.freq_weights[i] * self.var_weights[i] != 0.0)
    }

    /// Unscaled deviance for a given mean vector.
    fn deviance_of(&self, mu: &DVector<f64>) -> f64 {
        self.scaled_deviance(mu, 1.0)
    }

    /// `sum(freq_weights * var_weights * unit_deviance) / scale`.
    fn scaled_deviance(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        self.active_rows()
            .map(|i| {
                self.family
                    .unit_deviance(self.y[i], mu[i], self.n_trials[i])
                    * self.freq_weights[i]
                    * self.var_weights[i]
                    / scale
            })
            .sum()
    }

    /// `sum(freq_weights * loglike_obs)`.
    ///
    /// An observation with `var_weights == 0` has infinite variance, and the
    /// Gaussian, Gamma and inverse Gaussian densities are then `-inf` or NaN in
    /// statsmodels. It contributes 0 here, which is also what statsmodels gives for
    /// the families where the term is finite. The same holds for `freq_weights == 0`.
    fn loglike_of(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        self.active_rows()
            .map(|i| {
                self.family.loglike_obs(
                    self.y[i],
                    mu[i],
                    scale,
                    self.n_trials[i],
                    self.var_weights[i],
                ) * self.freq_weights[i]
            })
            .sum()
    }

    /// Fitted values of the intercept-only model (`GLMResults.null`).
    fn null_mu(&self, wnobs: f64) -> Result<DVector<f64>> {
        let n = self.y.len();
        let Some(offset) = self.offset_exposure() else {
            // Weighted mean, as a WLS fit on a constant with weights iweights * n_trials.
            let w = self.iweights().component_mul(&self.n_trials);
            let m = self.y.component_mul(&w).sum() / w.sum();
            return Ok(DVector::from_element(n, m));
        };
        let ones = DMatrix::from_element(n, 1, 1.0);
        let start = DVector::from_element(1, self.link.link(self.y.mean()));
        // The scale only enters the convergence test of this auxiliary fit, so a
        // degenerate estimate is not an error here.
        let fit = self.irls(
            &ones,
            &offset,
            Some(start),
            wnobs - 1.0,
            Scale::Default,
            false,
        )?;
        Ok(fit.mu)
    }

    /// Estimated dispersion at `mu` (`GLM.estimate_scale`).
    fn estimate_scale(&self, mu: &DVector<f64>, df_resid: f64, scale: Scale) -> f64 {
        let x2 = || {
            let iw = self.iweights();
            self.active_rows()
                .map(|i| (self.y[i] - mu[i]).powi(2) * iw[i] / self.family.variance(mu[i]))
                .sum::<f64>()
                / df_resid
        };
        match scale {
            Scale::Default if self.family.fixed_scale() => 1.0,
            Scale::Default | Scale::X2 => x2(),
            Scale::Dev => self.deviance_of(mu) / df_resid,
            Scale::Fixed(s) => s,
        }
    }

    /// [`Glm::estimate_scale`], rejecting an estimated scale that is not finite
    /// and positive when `strict`.
    fn checked_scale(
        &self,
        mu: &DVector<f64>,
        df_resid: f64,
        scale_type: Scale,
        strict: bool,
    ) -> Result<f64> {
        let scale = self.estimate_scale(mu, df_resid, scale_type);
        if strict && self.estimates_scale(scale_type) && !(scale.is_finite() && scale > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the estimated scale is {scale}, which is not finite and positive \
                 (a perfect fit or a degenerate model); pass Scale::Fixed to set it"
            )));
        }
        Ok(scale)
    }

    /// Iteratively reweighted least squares, following `GLM._fit_irls`.
    ///
    /// `strict` makes a non-positive or non-finite estimated scale an error.
    fn irls(
        &self,
        x: &DMatrix<f64>,
        offset: &DVector<f64>,
        start_params: Option<DVector<f64>>,
        df_resid: f64,
        scale_type: Scale,
        strict: bool,
    ) -> Result<IrlsFit> {
        let (n, k) = x.shape();
        let iw = self.iweights();
        let mut lin_pred;
        let mut mu;
        match start_params {
            None => {
                let ybar = self.y.mean();
                mu = self.y.map(|y| self.family.starting_mu(y, ybar));
                lin_pred = mu.map(|m| self.link.link(m));
            }
            Some(p) => {
                lin_pred = x * p + offset;
                mu = lin_pred.map(|e| self.link.inverse(e));
            }
        }
        // Intermediate scale estimates may be nonsense (a non-canonical link can send an
        // iterate outside the mean's domain, statsmodels carries on and converges): only
        // the scale of the final iterate is checked.
        let mut scale = self.estimate_scale(&mu, df_resid, scale_type);
        let dev0 = self.scaled_deviance(&mu, scale);
        if dev0.is_nan() {
            return Err(Error::InvalidInput(
                "the first guess on the deviance function returned NaN".into(),
            ));
        }

        let mut dev_prev = dev0;
        let mut converged = false;
        let mut iterations = 0;
        let mut params = DVector::zeros(k);
        let mut normalized_cov_params = DMatrix::zeros(k, k);
        for iteration in 0..MAXITER {
            iterations = iteration + 1;
            // A zero-weight row has zero weight and a zero working response.
            let weight = |i: usize| iw[i] * self.n_trials[i];
            let sqrt_w = DVector::from_fn(n, |i, _| {
                if weight(i) == 0.0 {
                    0.0
                } else {
                    (weight(i) * self.family.weights(self.link, mu[i])).sqrt()
                }
            });
            let z = DVector::from_fn(n, |i, _| {
                if weight(i) == 0.0 {
                    0.0
                } else {
                    lin_pred[i] + self.link.deriv(mu[i]) * (self.y[i] - mu[i]) - offset[i]
                }
            });
            let mut xw = x.clone();
            for (i, mut row) in xw.row_iter_mut().enumerate() {
                row *= sqrt_w[i];
            }
            let zw = z.component_mul(&sqrt_w);
            if xw.iter().chain(zw.iter()).any(|v| !v.is_finite()) {
                return Err(Error::LinAlg(
                    "non-finite weights in IRLS; the model may be misspecified".into(),
                ));
            }
            let svd = crate::linalg::svd(&xw)?;
            let tol = PINV_RCOND * svd.singular_values.max();
            let pinv = svd
                .pseudo_inverse(tol)
                .map_err(|e| Error::LinAlg(e.to_string()))?;
            params = &pinv * &zw;
            normalized_cov_params = &pinv * pinv.transpose();

            lin_pred = x * &params + offset;
            mu = lin_pred.map(|e| self.link.inverse(e));
            // statsmodels records the deviance with the scale of the previous
            // iterate and only then re-estimates the scale.
            let dev = self.scaled_deviance(&mu, scale);
            scale = self.estimate_scale(&mu, df_resid, scale_type);
            let done = (dev - dev_prev).abs() <= TOL;
            dev_prev = dev;
            if done {
                converged = true;
                break;
            }
        }

        let scale = self.checked_scale(&mu, df_resid, scale_type, strict)?;
        Ok(IrlsFit {
            params,
            normalized_cov_params,
            mu,
            scale,
            converged,
            iterations,
        })
    }
}

struct IrlsFit {
    params: DVector<f64>,
    normalized_cov_params: DMatrix<f64>,
    mu: DVector<f64>,
    scale: f64,
    converged: bool,
    iterations: usize,
}

impl GlmResults {
    fn inference(&self) -> Inference<'_> {
        Inference {
            params: &self.params,
            cov_params: &self.cov_params,
            df_resid: self.df_resid,
            // statsmodels GLM results use the normal and chi-squared distributions.
            use_t: false,
        }
    }

    /// One Wald test per term of the formula, like statsmodels'
    /// `res.wald_test_terms()`: for each term (all the columns of a categorical factor or an
    /// interaction together) the joint test that its coefficients are zero, in the order of
    /// the columns. The statistics are chi-squared, as statsmodels' GLM results use the normal distribution. The terms come from
    /// [`design_info`](Self::design_info); without a formula design every parameter is its
    /// own term, named by `exog_names`, as in statsmodels. See
    /// [`wald_test_terms_with`](Self::wald_test_terms_with) for `skip_single`,
    /// `combine_terms` and `extra_constraints`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::formula::{Column, DataFrame, glm};
    /// use ferrometrics::genmod::Family;
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float([1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0, 2.0, 5.0])),
    ///     ("x", Column::float((0..12).map(|i| 0.2 * f64::from(i)))),
    ///     ("g", Column::categorical(["a", "b"].repeat(6))),
    /// ])?;
    /// // Python: smf.glm("y ~ C(g) * x", df, family=sm.families.Poisson()).fit().wald_test_terms()
    /// let res = glm("y ~ C(g) * x", &df, Family::Poisson)?.fit()?;
    /// let wt = res.wald_test_terms()?;
    /// let names: Vec<&str> = wt.table.iter().map(|r| r.name.as_str()).collect();
    /// assert_eq!(names, ["Intercept", "C(g)", "x", "C(g):x"]);
    /// assert!((wt.table[2].statistic - 3.460_150_147).abs() < 1e-6);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test_terms(&self) -> Result<WaldTestTermsResults> {
        self.wald_test_terms_with(&WaldTestTermsOptions::new())
    }

    /// [`wald_test_terms`](Self::wald_test_terms) with the options of statsmodels'
    /// `wald_test_terms(skip_single, extra_constraints, combine_terms)`
    /// ([`WaldTestTermsOptions`]). The table lists the terms (without the single-column
    /// ones under `skip_single`), then one joint test per `combine_terms` string over every
    /// term whose name contains it, then the `extra_constraints`. A `combine_terms` string
    /// that matches no term, and an extra restriction matrix of the wrong width, are `Err`.
    pub fn wald_test_terms_with(
        &self,
        opts: &WaldTestTermsOptions,
    ) -> Result<WaldTestTermsResults> {
        contrast::wald_test_terms(
            &self.inference(),
            self.design_info.as_ref(),
            &self.exog_names,
            opts,
        )
    }

    /// t tests of all pairwise differences between the levels of a categorical term, with
    /// p-values corrected for multiple testing, like statsmodels'
    /// `res.t_test_pairwise(term_name)` (`method="hs"`, `alpha=0.05`). See
    /// [`t_test_pairwise_with`](Self::t_test_pairwise_with).
    ///
    /// The differences are built from the contrast matrix of the factor in the design, so
    /// every coding (`Treatment`, `Treatment('b')`, `Sum`, ..., or all levels without an
    /// intercept) gives the differences between the level effects. The term must be one
    /// categorical factor of [`design_info`](Self::design_info): a name that is not a term,
    /// an interaction, a numeric term and results without a formula design are `Err`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::formula::{Column, DataFrame, glm};
    /// use ferrometrics::genmod::Family;
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float([1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0, 2.0, 5.0])),
    ///     ("x", Column::float((0..12).map(|i| 0.2 * f64::from(i)))),
    ///     ("g", Column::categorical(["a", "b", "c"].repeat(4))),
    /// ])?;
    /// // Python: smf.glm("y ~ C(g) + x", df, family=sm.families.Poisson()).fit().t_test_pairwise("C(g)")
    /// let res = glm("y ~ C(g) + x", &df, Family::Poisson)?.fit()?;
    /// let pw = res.t_test_pairwise("C(g)")?;
    /// assert_eq!(pw.contrast_labels, ["b-a", "c-a", "c-b"]);
    /// // The difference c-b is the difference of the two coefficients.
    /// assert!((pw.result_frame[2].coef - (res.params[2] - res.params[1])).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test_pairwise(&self, term_name: &str) -> Result<MultiCompResult> {
        self.t_test_pairwise_with(term_name, &TTestPairwiseOptions::new())
    }

    /// [`t_test_pairwise`](Self::t_test_pairwise) with the options of statsmodels'
    /// `t_test_pairwise(term_name, method, alpha, factor_labels)`
    /// ([`TTestPairwiseOptions`]): a list of corrections, the level of their reject
    /// decisions and labels for the levels. The confidence interval is always 95%, as in
    /// statsmodels. An `alpha` outside (0, 1) and `factor_labels` of the wrong length are
    /// `Err`.
    pub fn t_test_pairwise_with(
        &self,
        term_name: &str,
        opts: &TTestPairwiseOptions,
    ) -> Result<MultiCompResult> {
        contrast::t_test_pairwise(
            &self.inference(),
            self.design_info.as_ref(),
            &self.exog_names,
            term_name,
            opts,
        )
    }

    /// z-tests of linear restrictions `r_matrix * params = q`, one per row, like
    /// `t_test` in statsmodels. GLM results use the normal distribution
    /// (`use_t = false`), so `tvalue` is a z statistic unless `use_t = Some(true)`
    /// asks for the t distribution with `df_resid` degrees of freedom.
    ///
    /// The standard errors come from `cov_params`, so a robust `cov_type` chosen at fit
    /// time is used. See [`RegressionResults::t_test`](crate::regression::RegressionResults::t_test)
    /// for the arguments and the errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: res.t_test([[0, 1]])
    /// let t = res.t_test(&DMatrix::from_row_slice(1, 2, &[0.0, 1.0]), None, None)?;
    /// assert!((t.effect[0] - res.params[1]).abs() < 1e-12);
    /// assert!((t.pvalue[0] - res.pvalues[1]).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
    ) -> Result<TTestResults> {
        contrast::t_test(&self.inference(), r_matrix, q, use_t, None)
    }

    /// [`t_test`](Self::t_test) with an alternative covariance of the parameters,
    /// `cov_p` in statsmodels. See
    /// [`RegressionResults::t_test_with`](crate::regression::RegressionResults::t_test_with).
    pub fn t_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
        cov_p: Option<&DMatrix<f64>>,
    ) -> Result<TTestResults> {
        contrast::t_test(&self.inference(), r_matrix, q, use_t, cov_p)
    }

    /// F-test of the joint hypothesis `r_matrix * params = q`, like `f_test` in
    /// statsmodels: [`wald_test`](Self::wald_test) with the F distribution and
    /// `df_resid` as the denominator degrees of freedom.
    pub fn f_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
    ) -> Result<WaldTestResults> {
        self.wald_test(r_matrix, q, Some(true))
    }

    /// Wald test of the joint hypothesis `r_matrix * params = q`, like `wald_test` in
    /// statsmodels. GLM results default to the chi-squared distribution
    /// (`use_f = None` means `false`); `use_f = Some(true)` gives the F test.
    /// See [`RegressionResults::wald_test`](crate::regression::RegressionResults::wald_test)
    /// for the statistic, the degrees of freedom and the differences from statsmodels.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::stats::contrast::WaldDistribution;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: res.wald_test([[0, 1]], scalar=True)
    /// let w = res.wald_test(&DMatrix::from_row_slice(1, 2, &[0.0, 1.0]), None, None)?;
    /// assert_eq!(w.distribution, WaldDistribution::ChiSquared);
    /// // For one restriction the chi-squared statistic is the squared z value.
    /// assert!((w.statistic - res.tvalues[1].powi(2)).abs() < 1e-9);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
    ) -> Result<WaldTestResults> {
        contrast::wald_test(&self.inference(), r_matrix, q, use_f, &WaldOptions::new())
    }

    /// [`f_test`](Self::f_test) with the options `cov_p` and `invcov`. See
    /// [`RegressionResults::f_test_with`](crate::regression::RegressionResults::f_test_with).
    pub fn f_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        cov_p: Option<&DMatrix<f64>>,
        invcov: Option<&DMatrix<f64>>,
    ) -> Result<WaldTestResults> {
        let options = WaldOptions::from_parts(cov_p, invcov);
        self.wald_test_with(r_matrix, q, Some(true), &options)
    }

    /// [`wald_test`](Self::wald_test) with the options `cov_p`, `invcov` and
    /// `df_constraints` ([`WaldOptions`]). See
    /// [`RegressionResults::wald_test_with`](crate::regression::RegressionResults::wald_test_with).
    pub fn wald_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
        options: &WaldOptions,
    ) -> Result<WaldTestResults> {
        contrast::wald_test(&self.inference(), r_matrix, q, use_f, options)
    }

    /// `DesignInfo(exog_names).linear_constraint(constraint)` of patsy, the first step of
    /// `t_test`, `f_test` and `wald_test` in statsmodels: a constraint string, dictionary or
    /// `(R, q)` tuple turned into the matrix form for the parameter names of these results
    /// (`exog_names`). See [`linear_constraint`]
    /// for the language and the errors.
    ///
    /// Use it to combine a string with the options of the `_with` methods:
    /// `res.t_test_with(&lc.coefs, Some(&lc.constants), None, Some(&cov_p))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: DesignInfo(res.model.exog_names).linear_constraint("x1 = 2, const + x1 = 0")
    /// let lc = res.linear_constraint("x1 = 2, const + x1 = 0")?;
    /// assert_eq!(lc.coefs, DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 1.0]));
    /// assert_eq!(lc.constants.as_slice(), &[2.0, 0.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn linear_constraint(&self, constraint: impl Into<Constraint>) -> Result<LinearConstraint> {
        linear_constraint(&self.exog_names, constraint)
    }

    /// [`t_test`](Self::t_test) with a constraint string, dictionary or `(R, q)` tuple, like
    /// `res.t_test("x1 = 2")` in statsmodels. The parameter names are `exog_names`; see
    /// [`linear_constraint`]. `use_t` as in
    /// [`t_test`](Self::t_test).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: res.t_test("x1 = 2")
    /// let t = res.t_test_constraint("x1 = 2", None)?;
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let by_matrix = res.t_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
    /// assert_eq!(t, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test_constraint(
        &self,
        constraint: impl Into<Constraint>,
        use_t: Option<bool>,
    ) -> Result<TTestResults> {
        contrast::t_test_constraint(
            &self.inference(),
            &self.exog_names,
            constraint.into(),
            use_t,
        )
    }

    /// [`f_test`](Self::f_test) with a constraint string, dictionary or `(R, q)` tuple, like
    /// `res.f_test("(const = 0), (x1 = 2)")` in statsmodels. See
    /// [`linear_constraint`].
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: res.f_test("const = 0, x1 = 2")
    /// let f = res.f_test_constraint("const = 0, x1 = 2")?;
    /// assert_eq!(f.df_num, 2.0);
    /// let by_matrix = res.f_test(
    ///     &DMatrix::identity(2, 2),
    ///     Some(&DVector::from_vec(vec![0.0, 2.0])),
    /// )?;
    /// assert_eq!(f, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn f_test_constraint(&self, constraint: impl Into<Constraint>) -> Result<WaldTestResults> {
        self.wald_test_constraint(constraint, Some(true))
    }

    /// [`wald_test`](Self::wald_test) with a constraint string, dictionary or `(R, q)` tuple,
    /// like `res.wald_test({"x1": 2}, scalar=True)` in statsmodels. See
    /// [`linear_constraint`]. `use_f` as in
    /// [`wald_test`](Self::wald_test).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    ///
    /// // Python: res.wald_test({"x1": 2}, scalar=True)
    /// let w = res.wald_test_constraint(vec![("x1", 2.0)], None)?;
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let by_matrix = res.wald_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
    /// assert_eq!(w, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test_constraint(
        &self,
        constraint: impl Into<Constraint>,
        use_f: Option<bool>,
    ) -> Result<WaldTestResults> {
        contrast::wald_test_constraint(
            &self.inference(),
            &self.exog_names,
            constraint.into(),
            use_f,
        )
    }

    /// Confidence intervals for the parameters, like `conf_int(alpha)`
    /// (normal quantiles, since statsmodels GLM uses `use_t=False`).
    /// Returns `(lower, upper)`.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        crate::validate::check_alpha(alpha)?;
        if self.bse.len() != self.params.len() {
            return Err(Error::DimensionMismatch {
                y: self.params.len(),
                x: self.bse.len(),
            });
        }
        let normal = Normal::new(0.0, 1.0).map_err(|e| Error::LinAlg(e.to_string()))?;
        let q = normal.inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }

    /// Pseudo R-squared, `pseudo_rsquared(kind)` in statsmodels: Cox-Snell
    /// ([`PseudoRSquared::CoxSnell`], `"cs"`, the default there) or McFadden
    /// ([`PseudoRSquared::McFadden`], `"mcf"`). NaN where `llf` is NaN
    /// (see [`GlmResults::llf`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{Family, Glm, PseudoRSquared};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    /// let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
    /// // Python: res.pseudo_rsquared(kind="cs"), which the summary prints as 0.3063
    /// assert!((res.pseudo_rsquared(PseudoRSquared::CoxSnell) - 0.3063).abs() < 1e-4);
    /// assert!(res.pseudo_rsquared(PseudoRSquared::McFadden) > 0.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn pseudo_rsquared(&self, kind: PseudoRSquared) -> f64 {
        match kind {
            PseudoRSquared::CoxSnell => 1.0 - ((self.llnull - self.llf) * (2.0 / self.nobs)).exp(),
            PseudoRSquared::McFadden => 1.0 - self.llf / self.llnull,
        }
    }
}

/// Kind of pseudo R-squared for [`GlmResults::pseudo_rsquared`]
/// (the `kind` argument of statsmodels' `pseudo_rsquared`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PseudoRSquared {
    /// `kind="cs"`: Cox-Snell, `1 - exp((llnull - llf) * 2 / nobs)`.
    CoxSnell,
    /// `kind="mcf"`: McFadden, `1 - llf / llnull`.
    McFadden,
}
