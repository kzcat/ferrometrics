//! Generalized linear model fitted by IRLS, after
//! `statsmodels.genmod.generalized_linear_model.GLM`.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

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

/// Generalized linear model, mirroring `statsmodels.api.GLM(endog, exog, family=...)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]). The default link of the family is used
/// unless [`Glm::link`] is called.
#[derive(Debug, Clone)]
pub struct Glm {
    y: DVector<f64>,
    x: DMatrix<f64>,
    family: Family,
    link: Link,
    offset: DVector<f64>,
    n_trials: DVector<f64>,
    names: ModelNames,
}

/// Fitted GLM. Field names follow `GLMResults` in statsmodels.
#[derive(Debug, Clone)]
pub struct GlmResults {
    /// Estimated coefficients.
    pub params: DVector<f64>,
    /// Standard errors of `params`.
    pub bse: DVector<f64>,
    /// `params / bse` (z statistics; statsmodels uses the normal distribution for GLM).
    pub tvalues: DVector<f64>,
    /// Two-sided p-values from the standard normal distribution.
    pub pvalues: DVector<f64>,
    /// Covariance matrix of `params` (`normalized_cov_params * scale`).
    pub cov_params: DMatrix<f64>,
    /// `(X'WX)^-1` from the last IRLS step.
    pub normalized_cov_params: DMatrix<f64>,
    /// Fitted mean response `mu` (`fittedvalues`).
    pub fittedvalues: DVector<f64>,
    /// Number of observations.
    pub nobs: f64,
    /// Model degrees of freedom: `rank(X) - 1`.
    pub df_model: f64,
    /// Residual degrees of freedom: `nobs - df_model - 1`.
    pub df_resid: f64,
    /// Dispersion: 1 for Binomial and Poisson, Pearson chi2 / `df_resid` otherwise.
    pub scale: f64,
    /// Deviance of the fitted model.
    pub deviance: f64,
    /// Deviance of the intercept-only model (with the same offset).
    pub null_deviance: f64,
    /// Pearson chi-squared statistic.
    pub pearson_chi2: f64,
    /// Log-likelihood. For a Gaussian family with identity link this is the
    /// concentrated log-likelihood, as in statsmodels.
    pub llf: f64,
    /// Log-likelihood of the intercept-only model, evaluated at the estimated `scale`.
    pub llnull: f64,
    /// Akaike information criterion: `-2 llf + 2 (df_model + 1)`.
    pub aic: f64,
    /// What `res.bic` returns in statsmodels 0.14: the deviance based
    /// definition, identical to [`GlmResults::bic_deviance`].
    pub bic: f64,
    /// `deviance - df_resid * ln(nobs)`.
    pub bic_deviance: f64,
    /// `-2 llf + (df_model + 1) ln(nobs)`.
    pub bic_llf: f64,
    /// Whether the IRLS convergence criterion was met within the iteration limit.
    pub converged: bool,
    /// Number of IRLS iterations performed.
    pub iterations: usize,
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
            offset: DVector::zeros(n),
            n_trials: DVector::from_element(n, 1.0),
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

    /// Add an offset to the linear predictor (`offset=` in statsmodels).
    pub fn offset(mut self, offset: DVector<f64>) -> Result<Self> {
        if offset.len() != self.y.len() {
            return Err(Error::DimensionMismatch {
                y: self.y.len(),
                x: offset.len(),
            });
        }
        if offset.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.offset = offset;
        Ok(self)
    }

    /// Fit by IRLS with statsmodels' defaults (`maxiter=100`, `tol=1e-8`, deviance criterion).
    pub fn fit(&self) -> Result<GlmResults> {
        let n = self.y.len();
        let svd = self.x.clone().svd(false, false);
        let max_sv = svd.singular_values.max();
        // numpy.linalg.matrix_rank: tol = S.max() * max(M, N) * eps.
        let rank_tol = max_sv * self.x.nrows().max(self.x.ncols()) as f64 * f64::EPSILON;
        let rank = svd.rank(rank_tol);
        if n <= rank {
            return Err(Error::InsufficientObservations { nobs: n, rank });
        }
        let df_model = rank as f64 - 1.0;
        let df_resid = n as f64 - df_model - 1.0;

        let fit = self.irls(&self.x, &self.offset, None, df_resid)?;
        let mu = &fit.mu;
        let nobs = n as f64;

        let deviance = self.deviance_of(mu);
        let pearson_chi2 = (0..n)
            .map(|i| (self.y[i] - mu[i]).powi(2) / self.family.variance(mu[i]) * self.n_trials[i])
            .sum::<f64>();

        let null_mu = self.null_mu()?;
        let null_deviance = self.deviance_of(&null_mu);
        let llnull = self.loglike_of(&null_mu, fit.scale);

        let llf_scale = if self.family == Family::Gaussian && self.link.is_identity() {
            // Concentrated Gaussian log-likelihood (scale profiled out).
            (0..n).map(|i| (self.y[i] - mu[i]).powi(2)).sum::<f64>() / nobs
        } else {
            fit.scale
        };
        let llf = self.loglike_of(mu, llf_scale);

        let k_params = df_model + 1.0;
        let aic = -2.0 * llf + 2.0 * k_params;
        let bic_deviance = deviance - df_resid * nobs.ln();
        let bic_llf = -2.0 * llf + k_params * (df_model + df_resid + 1.0).ln();

        let cov_params = &fit.normalized_cov_params * fit.scale;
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
            endog_name: self.names.endog.clone(),
            exog_names: self.names.exog.clone(),
        })
    }

    /// Unscaled deviance for a given mean vector.
    fn deviance_of(&self, mu: &DVector<f64>) -> f64 {
        self.scaled_deviance(mu, 1.0)
    }

    fn scaled_deviance(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        (0..self.y.len())
            .map(|i| {
                self.family
                    .unit_deviance(self.y[i], mu[i], self.n_trials[i])
                    / scale
            })
            .sum()
    }

    fn loglike_of(&self, mu: &DVector<f64>, scale: f64) -> f64 {
        (0..self.y.len())
            .map(|i| {
                self.family
                    .loglike_obs(self.y[i], mu[i], scale, self.n_trials[i])
            })
            .sum()
    }

    /// Fitted values of the intercept-only model (`GLMResults.null`).
    fn null_mu(&self) -> Result<DVector<f64>> {
        let n = self.y.len();
        if self.offset.iter().all(|v| *v == 0.0) {
            // Weighted mean with weights n_trials, as a WLS fit on a constant.
            let w = self.n_trials.sum();
            let m = self.y.component_mul(&self.n_trials).sum() / w;
            return Ok(DVector::from_element(n, m));
        }
        let ones = DMatrix::from_element(n, 1, 1.0);
        let start = DVector::from_element(1, self.link.link(self.y.mean()));
        let fit = self.irls(&ones, &self.offset, Some(start), n as f64 - 1.0)?;
        Ok(fit.mu)
    }

    /// Estimated dispersion at `mu`.
    fn estimate_scale(&self, mu: &DVector<f64>, df_resid: f64) -> f64 {
        if self.family.fixed_scale() {
            return 1.0;
        }
        (0..self.y.len())
            .map(|i| (self.y[i] - mu[i]).powi(2) / self.family.variance(mu[i]))
            .sum::<f64>()
            / df_resid
    }

    /// Iteratively reweighted least squares, following `GLM._fit_irls`.
    fn irls(
        &self,
        x: &DMatrix<f64>,
        offset: &DVector<f64>,
        start_params: Option<DVector<f64>>,
        df_resid: f64,
    ) -> Result<IrlsFit> {
        let (n, k) = x.shape();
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
        let mut scale = self.estimate_scale(&mu, df_resid);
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
                (self.n_trials[i] * self.family.weights(self.link, mu[i])).sqrt()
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
            scale = self.estimate_scale(&mu, df_resid);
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
}
