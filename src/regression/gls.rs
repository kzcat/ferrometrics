use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::tools::k_constant;

use super::linear_model::{CovType, RegressionResults, Spec, fit_whitened};
use super::ols::check_inputs;

/// Generalized least squares with a known error covariance,
/// mirroring `statsmodels.api.GLS(y, X, sigma=sigma)`.
#[derive(Debug, Clone)]
pub struct Gls {
    y: DVector<f64>,
    x: DMatrix<f64>,
    sigma: DMatrix<f64>,
}

/// Fitted GLS model. It has the same fields as [`super::OlsResults`].
pub type GlsResults = RegressionResults;

impl Gls {
    /// Create a GLS model. `sigma` is the full `nobs x nobs` error covariance
    /// (up to scale) and must be symmetric positive definite.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>, sigma: DMatrix<f64>) -> Result<Self> {
        check_inputs(&y, &x)?;
        let n = y.len();
        if sigma.shape() != (n, n) {
            return Err(Error::InvalidInput(format!(
                "sigma must be {n}x{n}, got {}x{}",
                sigma.nrows(),
                sigma.ncols()
            )));
        }
        if sigma.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self { y, x, sigma })
    }

    /// Fit by least squares on the whitened data. As in statsmodels, with the
    /// Cholesky factorization `sigma = L L'`, data are whitened by `L^-1`, so
    /// whitened residuals (and hence HC/HAC covariances) agree with statsmodels.
    pub fn fit(&self) -> Result<GlsResults> {
        let chol = self.sigma.clone().cholesky().ok_or_else(|| {
            Error::InvalidInput("sigma must be symmetric positive definite".into())
        })?;
        let l = chol.l();
        let log_det_sigma = 2.0 * l.diagonal().iter().map(|d| d.ln()).sum::<f64>();
        let whiten = |m: &DMatrix<f64>| -> Result<DMatrix<f64>> {
            l.solve_lower_triangular(m)
                .ok_or_else(|| Error::LinAlg("sigma is singular".into()))
        };
        let whiten_vec = |v: &DVector<f64>| -> Result<DVector<f64>> {
            let m = whiten(&DMatrix::from_column_slice(v.len(), 1, v.as_slice()))?;
            Ok(m.column(0).into_owned())
        };

        let wy = whiten_vec(&self.y)?;
        let wx = whiten(&self.x)?;

        let centered_tss = if k_constant(&self.x) > 0 {
            let iota = whiten_vec(&DVector::from_element(self.y.len(), 1.0))?;
            let mean = wy.dot(&iota) / iota.dot(&iota);
            whiten_vec(&self.y.map(|v| v - mean))?.norm_squared()
        } else {
            0.0
        };
        fit_whitened(Spec {
            model: "GLS",
            y: &self.y,
            x: &self.x,
            wy,
            wx,
            centered_tss,
            llf_adjust: -0.5 * log_det_sigma,
        })
    }

    /// Fit with a robust covariance, like `fit(cov_type=...)` in statsmodels.
    /// Inference then uses the normal distribution (`use_t=False`).
    pub fn fit_cov(&self, cov_type: CovType) -> Result<GlsResults> {
        self.fit()?.get_robustcov_results(cov_type, None)
    }
}
