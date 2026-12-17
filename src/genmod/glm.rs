//! Generalized linear model fitted by IRLS, after
//! `statsmodels.genmod.generalized_linear_model.GLM`.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

use super::cov::CovType;
use super::families::{Family, Link};
use crate::error::{Error, Result};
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
pub enum Scale {
    /// `scale=None`: 1 for Binomial, Poisson and Negative Binomial, the
    /// Pearson estimate otherwise.
    #[default]
    Default,
    /// `scale='X2'`: Pearson chi-squared divided by `df_resid`.
    X2,
    /// `scale='dev'`: deviance divided by `df_resid`.
    Dev,
    /// A fixed value, `scale=2.5`.
    Fixed(f64),
}

/// Options of [`Glm::fit_with`], mirroring the `scale=` and `cov_type=` arguments
/// of `GLM.fit`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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
#[derive(Debug, Clone)]
pub struct GlmResults {
    /// Estimated coefficients.
    pub params: DVector<f64>,
    /// Standard errors of `params` (robust if a robust `cov_type` was requested).
    pub bse: DVector<f64>,
    /// `params / bse` (z statistics; statsmodels uses the normal distribution for GLM).
    pub tvalues: DVector<f64>,
    /// Two-sided p-values from the standard normal distribution.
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
    /// exact likelihood there).
    pub llf: f64,
    /// Log-likelihood of the intercept-only model, evaluated at the estimated `scale`.
    pub llnull: f64,
    /// Akaike information criterion: `-2 llf + 2 (df_model + 1)`.
    pub aic: f64,
    /// What `res.bic` returns in statsmodels 0.14: the deviance based
    /// definition, identical to [`GlmResults::bic_deviance`].
    pub bic: f64,
    /// `deviance - df_resid * ln(wnobs)`.
    pub bic_deviance: f64,
    /// `-2 llf + (df_model + 1) ln(wnobs)`.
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
}

impl Glm {
    /// Create a model with the family's default link, no offset and a single trial
    /// per observation.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>, family: Family) -> Result<Self> {
        let n = y.len();
        if n != x.nrows() {
            return Err(Error::DimensionMismatch { y: n, x: x.nrows() });
        }
        if y.iter().chain(x.iter()).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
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

    /// Use a non-default link, validated against the family like statsmodels does.
    pub fn link(mut self, link: Link) -> Result<Self> {
        self.family.check_link(link)?;
        self.link = link;
        Ok(self)
    }

    fn check_len(&self, v: &DVector<f64>) -> Result<()> {
        if v.len() != self.y.len() {
            return Err(Error::DimensionMismatch {
                y: self.y.len(),
                x: v.len(),
            });
        }
        if v.iter().any(|a| !a.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    /// Add an offset to the linear predictor (`offset=` in statsmodels).
    pub fn offset(mut self, offset: DVector<f64>) -> Result<Self> {
        self.check_len(&offset)?;
        self.offset = Some(offset);
        Ok(self)
    }

    /// Add `ln(exposure)` to the linear predictor (`exposure=` in statsmodels).
    /// Requires the log link (checked when fitting) and positive exposures.
    /// It is added to any `offset`.
    pub fn exposure(mut self, exposure: &DVector<f64>) -> Result<Self> {
        self.check_len(exposure)?;
        if exposure.iter().any(|e| *e <= 0.0) {
            return Err(Error::InvalidInput("exposure must be positive".into()));
        }
        self.log_exposure = Some(exposure.map(f64::ln));
        Ok(self)
    }

    /// Frequency weights (`freq_weights=` in statsmodels): each row counts
    /// `w_i` times in the likelihood, in `nobs` degrees of freedom and in the
    /// covariance matrix.
    pub fn freq_weights(mut self, weights: DVector<f64>) -> Result<Self> {
        self.check_len(&weights)?;
        if weights.iter().any(|w| *w < 0.0) {
            return Err(Error::InvalidInput(
                "freq_weights must be non-negative".into(),
            ));
        }
        self.freq_weights = weights;
        Ok(self)
    }

    /// Variance (analytic) weights (`var_weights=` in statsmodels): row `i` has
    /// variance `scale * V(mu_i) / w_i`.
    pub fn var_weights(mut self, weights: DVector<f64>) -> Result<Self> {
        self.check_len(&weights)?;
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

    /// Fit by IRLS with statsmodels' defaults (`maxiter=100`, `tol=1e-8`, deviance criterion).
    pub fn fit(&self) -> Result<GlmResults> {
        self.fit_with(&FitOptions::default())
    }

    /// Fit by IRLS with the given `scale` and `cov_type`, like
    /// `GLM.fit(scale=..., cov_type=...)`.
    pub fn fit_with(&self, opts: &FitOptions) -> Result<GlmResults> {
        let n = self.y.len();
        if self.log_exposure.is_some() && self.link != Link::Log {
            return Err(Error::InvalidInput(
                "exposure can only be used with the log link function".into(),
            ));
        }
        if let Scale::Fixed(s) = opts.scale
            && !(s.is_finite() && s > 0.0)
        {
            return Err(Error::InvalidInput("scale must be positive".into()));
        }
        let svd = self.x.clone().svd(false, false);
        let max_sv = svd.singular_values.max();
        // numpy.linalg.matrix_rank: tol = S.max() * max(M, N) * eps.
        let rank_tol = max_sv * self.x.nrows().max(self.x.ncols()) as f64 * f64::EPSILON;
        let rank = svd.rank(rank_tol);
        if n <= rank {
            return Err(Error::InsufficientObservations { nobs: n, rank });
        }
        let wnobs = self.freq_weights.sum();
        let df_model = rank as f64 - 1.0;
        let df_resid = wnobs - df_model - 1.0;
        let offset = self.offset_exposure().unwrap_or_else(|| DVector::zeros(n));

        let fit = self.irls(&self.x, &offset, None, df_resid, opts.scale)?;
        let mu = &fit.mu;
        let nobs = n as f64;
        let iw = self.iweights();

        let deviance = self.deviance_of(mu);
        let pearson_chi2 = (0..n)
            .map(|i| {
                (self.y[i] - mu[i]).powi(2) / self.family.variance(mu[i]) * iw[i] * self.n_trials[i]
            })
            .sum::<f64>();

        let null_mu = self.null_mu(wnobs)?;
        let null_deviance = self.deviance_of(&null_mu);
        let llnull = self.loglike_of(&null_mu, fit.scale);

        let llf_scale = if self.family == Family::Gaussian && self.link.is_identity() {
            // Concentrated Gaussian log-likelihood (scale profiled out).
            (0..n)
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
        let bse = cov_params.diagonal().map(f64::sqrt);
        let tvalues = fit.params.component_div(&bse);
        let normal = Normal::new(0.0, 1.0).map_err(|e| Error::LinAlg(e.to_string()))?;
        let pvalues = tvalues.map(|z| 2.0 * normal.cdf(-z.abs()));

        Ok(GlmResults {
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
        })
    }

    /// Unscaled deviance for a given mean vector.
    fn deviance_of(&self, mu: &DVector<f64>) -> f64 {
        self.scaled_deviance(mu, 1.0)
    }

    /// `sum(freq_weights * var_weights * unit_deviance) / scale`.
    fn scaled_deviance(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        (0..self.y.len())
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
    fn loglike_of(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        (0..self.y.len())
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
        let fit = self.irls(&ones, &offset, Some(start), wnobs - 1.0, Scale::Default)?;
        Ok(fit.mu)
    }

    /// Estimated dispersion at `mu` (`GLM.estimate_scale`).
    fn estimate_scale(&self, mu: &DVector<f64>, df_resid: f64, scale: Scale) -> f64 {
        let x2 = || {
            let iw = self.iweights();
            (0..self.y.len())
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

    /// Iteratively reweighted least squares, following `GLM._fit_irls`.
    fn irls(
        &self,
        x: &DMatrix<f64>,
        offset: &DVector<f64>,
        start_params: Option<DVector<f64>>,
        df_resid: f64,
        scale_type: Scale,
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
            let sqrt_w = DVector::from_fn(n, |i, _| {
                (iw[i] * self.n_trials[i] * self.family.weights(self.link, mu[i])).sqrt()
            });
            let z = DVector::from_fn(n, |i, _| {
                lin_pred[i] + self.link.deriv(mu[i]) * (self.y[i] - mu[i]) - offset[i]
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
            let svd = xw.svd(true, true);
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
    /// Confidence intervals for the parameters, like `conf_int(alpha)`
    /// (normal quantiles, since statsmodels GLM uses `use_t=False`).
    /// Returns `(lower, upper)`.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        let normal = Normal::new(0.0, 1.0).map_err(|e| Error::LinAlg(e.to_string()))?;
        let q = normal.inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }

    /// Pseudo R-squared, `pseudo_rsquared(kind)` in statsmodels: Cox-Snell
    /// (`"cs"`, the default there) or McFadden (`"mcf"`).
    pub fn pseudo_rsquared(&self, kind: &str) -> Result<f64> {
        match kind {
            "cs" => Ok(1.0 - ((self.llnull - self.llf) * (2.0 / self.nobs)).exp()),
            "mcf" => Ok(1.0 - self.llf / self.llnull),
            other => Err(Error::InvalidInput(format!(
                "pseudo R-squared kind must be 'cs' or 'mcf', got {other}"
            ))),
        }
    }
}
