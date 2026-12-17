//! Robust (sandwich) covariance estimators for the GLM, after
//! `GLMResults(cov_type=...)` in statsmodels.
//!
//! Statsmodels evaluates `cov_white_simple(results, use_correction=False)` /
//! `cov_hac_simple` on the GLM score contributions `score_obs` with the observed
//! Hessian as the bread, `H^-1 S H^-1`. For `GLMResults` the `HC1`, `HC2` and `HC3`
//! types fall back to that same White estimator without any small-sample
//! correction (the results class has no `cov_HC1` .. `cov_HC3` attributes), so in
//! statsmodels 0.14 all four give identical numbers. They do here too.

use nalgebra::{DMatrix, DVector};

use super::glm::Glm;
use crate::error::{Error, Result};

/// Kernel for the HAC covariance (`kernel=` / `weights_func` in statsmodels).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum HacKernel {
    /// Bartlett kernel, weights `1 - lag / (maxlags + 1)` (statsmodels default).
    #[default]
    Bartlett,
    /// Uniform kernel, all weights 1.
    Uniform,
}

/// Covariance estimator of the parameters, the `cov_type=` argument of `GLM.fit`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CovType {
    /// `'nonrobust'`: `normalized_cov_params * scale`.
    #[default]
    NonRobust,
    /// `'HC0'`: White's heteroscedasticity robust sandwich.
    Hc0,
    /// `'HC1'`: identical to `Hc0` for GLM in statsmodels 0.14.
    Hc1,
    /// `'HC2'`: identical to `Hc0` for GLM in statsmodels 0.14.
    Hc2,
    /// `'HC3'`: identical to `Hc0` for GLM in statsmodels 0.14.
    Hc3,
    /// `'HAC'`: Newey-West heteroscedasticity and autocorrelation robust sandwich
    /// (`cov_kwds={'maxlags': ..., 'use_correction': ...}`). Observations must be
    /// in time order.
    Hac {
        /// Highest lag of the kernel window (required, as in statsmodels).
        maxlags: usize,
        /// Multiply by `nobs / (nobs - k_params)`.
        use_correction: bool,
        /// Kernel weights.
        kernel: HacKernel,
    },
}

impl CovType {
    /// HAC with the Bartlett kernel and no small-sample correction, the
    /// statsmodels defaults for `cov_kwds={'maxlags': maxlags}`.
    pub fn hac(maxlags: usize) -> Self {
        CovType::Hac {
            maxlags,
            use_correction: false,
            kernel: HacKernel::Bartlett,
        }
    }

    /// Name as reported by statsmodels' `res.cov_type`.
    pub fn name(self) -> &'static str {
        match self {
            CovType::NonRobust => "nonrobust",
            CovType::Hc0 => "HC0",
            CovType::Hc1 => "HC1",
            CovType::Hc2 => "HC2",
            CovType::Hc3 => "HC3",
            CovType::Hac { .. } => "HAC",
        }
    }
}

impl Glm {
    /// Sandwich covariance `H^-1 S H^-1` at the fitted `mu` and `scale`.
    pub(super) fn robust_cov(
        &self,
        mu: &DVector<f64>,
        scale: f64,
        cov_type: CovType,
    ) -> Result<DMatrix<f64>> {
        let n = self.y.len();
        let k = self.x.ncols();
        let iw = self.iweights();
        let fam = self.family;
        let link = self.link;

        // GLM.score_factor with the fitted scale.
        let mut score_factor1 = DVector::zeros(n); // scale = 1
        for i in 0..n {
            score_factor1[i] = (self.y[i] - mu[i]) / link.deriv(mu[i]) / fam.variance(mu[i])
                * iw[i]
                * self.n_trials[i];
        }
        let score_factor = if scale == 1.0 {
            score_factor1.clone()
        } else {
            score_factor1.map(|s| s / scale)
        };

        // GLM.hessian_factor(observed=True).
        let mut oim = DVector::zeros(n);
        for i in 0..n {
            let eim =
                1.0 / (link.deriv(mu[i]).powi(2) * fam.variance(mu[i])) * iw[i] * self.n_trials[i];
            let mut tmp = fam.variance(mu[i]) * link.deriv2(mu[i])
                + fam.variance_deriv(mu[i]) * link.deriv(mu[i]);
            tmp *= score_factor1[i];
            tmp /= iw[i] * self.n_trials[i];
            let mut f = eim * (1.0 + tmp);
            if scale != 1.0 {
                f /= scale;
            }
            oim[i] = f;
        }
        let mut hessian = DMatrix::zeros(k, k);
        for i in 0..n {
            let row = self.x.row(i);
            hessian -= row.transpose() * row * oim[i];
        }
        let hessian_inv = hessian
            .try_inverse()
            .ok_or_else(|| Error::LinAlg("singular Hessian in robust covariance".into()))?;

        // xu = score_obs / sqrt(freq_weights): freq_weights are not squared.
        let mut xu = DMatrix::zeros(n, k);
        for i in 0..n {
            let f = score_factor[i] / self.freq_weights[i].sqrt();
            for j in 0..k {
                xu[(i, j)] = f * self.x[(i, j)];
            }
        }

        let (inner, correction) = match cov_type {
            CovType::NonRobust => unreachable!("handled by the caller"),
            CovType::Hc0 | CovType::Hc1 | CovType::Hc2 | CovType::Hc3 => {
                (xu.transpose() * &xu, 1.0)
            }
            CovType::Hac {
                maxlags,
                use_correction,
                kernel,
            } => {
                let weights: Vec<f64> = (0..=maxlags)
                    .map(|lag| match kernel {
                        HacKernel::Bartlett => 1.0 - lag as f64 / (maxlags as f64 + 1.0),
                        HacKernel::Uniform => 1.0,
                    })
                    .collect();
                let mut s = &xu.transpose() * &xu * weights[0];
                for (lag, w) in weights.iter().enumerate().skip(1) {
                    if lag >= n {
                        break;
                    }
                    let head = xu.rows(lag, n - lag);
                    let tail = xu.rows(0, n - lag);
                    let sl = head.transpose() * tail;
                    s += (&sl + sl.transpose()) * *w;
                }
                let c = if use_correction {
                    n as f64 / (n as f64 - k as f64)
                } else {
                    1.0
                };
                (s, c)
            }
        };
        Ok(&hessian_inv * inner * hessian_inv.transpose() * correction)
    }
}
