//! Robust (sandwich) covariance estimators for the GLM, after
//! `GLMResults(cov_type=...)` in statsmodels.
//!
//! Statsmodels evaluates `cov_white_simple(results, use_correction=False)` /
//! `cov_hac_simple` on the GLM score contributions `score_obs` with the observed
//! Hessian as the bread, `H^-1 S H^-1`. For `GLMResults` the `HC1`, `HC2` and `HC3`
//! types fall back to that same White estimator without any small-sample
//! correction (the results class has no `cov_HC1` .. `cov_HC3` attributes), so in
//! statsmodels 0.14 all four give identical numbers. They do here too.
//!
//! Observations with a zero weight (`freq_weights * var_weights == 0`)
//! contribute nothing to the score or the Hessian and are left out of the sums.
//! statsmodels divides by the weight there (`0 / 0`) and returns NaN standard
//! errors for `HC0` to `HC3` and `HAC`; this crate returns the limit instead. A zero-weight
//! observation keeps its position in time for `HAC`, so the lags of its
//! neighbours are unchanged.

use nalgebra::{DMatrix, DVector};

use super::glm::Glm;
use crate::error::{Error, Result};

/// Kernel for the HAC covariance (`kernel=` / `weights_func` in statsmodels).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum HacKernel {
    /// Bartlett kernel, weights `1 - lag / (maxlags + 1)` (statsmodels default).
    #[default]
    Bartlett,
    /// Uniform kernel, all weights 1.
    Uniform,
}

/// Covariance estimator of the parameters, the `cov_type=` argument of `GLM.fit`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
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
    /// in time order. Lags of `nobs` or more add nothing, so `maxlags` may be
    /// any size; only the Bartlett weights `1 - lag / (maxlags + 1)` depend on it.
    /// `use_correction` needs more observations than parameters. The uniform kernel
    /// does not give a positive semi-definite matrix: if a variance comes out
    /// negative, fitting returns an error (statsmodels returns NaN standard errors).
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
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::genmod::{CovType, Family, FitOptions, Glm};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: sm.GLM(y, X, family=sm.families.Poisson())
    /// //           .fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    /// let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
    /// let y = DVector::from_vec(vec![1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 8.0, 9.0, 13.0]);
    /// let model = Glm::new(y, add_constant(&x), Family::Poisson)?;
    /// let res = model.fit_with(&FitOptions::new().cov_type(CovType::hac(2)))?;
    /// assert!((res.bse[1] - 0.041_535_713_5).abs() < 1e-7);
    /// # Ok(())
    /// # }
    /// ```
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
        // Zero-weight rows drop out of the score and the Hessian.
        let active = |i: usize| iw[i] * self.n_trials[i] != 0.0;

        // GLM.score_factor with the fitted scale.
        let mut score_factor1 = DVector::zeros(n); // scale = 1
        for i in (0..n).filter(|&i| active(i)) {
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
        for i in (0..n).filter(|&i| active(i)) {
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
        for i in (0..n).filter(|&i| active(i)) {
            let row = self.x.row(i);
            hessian -= row.transpose() * row * oim[i];
        }
        // LU with partial pivoting, as `numpy.linalg.inv` in statsmodels. Not `try_inverse`:
        // for 2 to 4 rows nalgebra uses the explicit cofactor formulas, which lose far more
        // digits than LU (a 4 x 4 Hessian of condition 2.9e6 came out with `H^-1 H - I` at 2.4e-4
        // and every `bse` 3.4e-6 too large; tools/differential/findings/README.md (p)).
        let hessian_inv = hessian
            .lu()
            .try_inverse()
            .ok_or_else(|| Error::LinAlg("singular Hessian in robust covariance".into()))?;

        // xu = score_obs / sqrt(freq_weights): freq_weights are not squared.
        let mut xu = DMatrix::zeros(n, k);
        for i in (0..n).filter(|&i| active(i)) {
            let f = score_factor[i] / self.freq_weights[i].sqrt();
            for j in 0..k {
                xu[(i, j)] = f * self.x[(i, j)];
            }
        }

        let (inner, correction) = match cov_type {
            CovType::NonRobust => {
                return Err(Error::InvalidInput(
                    "the non-robust covariance is not a sandwich estimator".into(),
                ));
            }
            CovType::Hc0 | CovType::Hc1 | CovType::Hc2 | CovType::Hc3 => {
                (xu.transpose() * &xu, 1.0)
            }
            CovType::Hac {
                maxlags,
                use_correction,
                kernel,
            } => {
                if use_correction && n <= k {
                    return Err(Error::InsufficientObservations { nobs: n, rank: k });
                }
                // Lags of n or more pair no observations, so only min(maxlags, n - 1)
                // terms are computed. The Bartlett weight still uses the requested
                // `maxlags`, as in statsmodels.
                let weight = |lag: usize| match kernel {
                    HacKernel::Bartlett => 1.0 - lag as f64 / (maxlags as f64 + 1.0),
                    HacKernel::Uniform => 1.0,
                };
                let mut s = &xu.transpose() * &xu * weight(0);
                for lag in 1..=maxlags.min(n.saturating_sub(1)) {
                    let head = xu.rows(lag, n - lag);
                    let tail = xu.rows(0, n - lag);
                    let sl = head.transpose() * tail;
                    s += (&sl + sl.transpose()) * weight(lag);
                }
                let c = if use_correction {
                    n as f64 / (n as f64 - k as f64)
                } else {
                    1.0
                };
                (s, c)
            }
        };
        let cov = &hessian_inv * inner * hessian_inv.transpose() * correction;
        if cov.iter().any(|v| !v.is_finite()) {
            return Err(Error::LinAlg(
                "the robust covariance matrix is not finite".into(),
            ));
        }
        Ok(cov)
    }
}
