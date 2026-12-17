use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::tools::k_constant;

use super::linear_model::{CovType, RegressionResults, Spec, fit_whitened};
use super::ols::check_inputs;

/// Weighted least squares, mirroring `statsmodels.api.WLS(y, X, weights=w)`.
///
/// `weights` are proportional to the inverse variance of each observation.
#[derive(Debug, Clone)]
pub struct Wls {
    y: DVector<f64>,
    x: DMatrix<f64>,
    weights: DVector<f64>,
}

/// Fitted WLS model. It has the same fields as [`super::OlsResults`].
pub type WlsResults = RegressionResults;

impl Wls {
    /// Create a WLS model. `weights` must be finite and non-negative, one per observation.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>, weights: DVector<f64>) -> Result<Self> {
        check_inputs(&y, &x)?;
        if weights.len() != y.len() {
            return Err(Error::InvalidInput(format!(
                "weights has {} elements but y has {}",
                weights.len(),
                y.len()
            )));
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(Error::InvalidInput(
                "weights must be finite and non-negative".into(),
            ));
        }
        Ok(Self { y, x, weights })
    }

    /// Fit by least squares on the data scaled by `sqrt(weights)`.
    /// `resid` and `fittedvalues` are on the original scale, while `ssr`, `scale`
    /// and the log-likelihood use the weighted residuals, as in statsmodels.
    pub fn fit(&self) -> Result<WlsResults> {
        let sqrt_w = self.weights.map(f64::sqrt);
        let wy = self.y.component_mul(&sqrt_w);
        let mut wx = self.x.clone();
        for mut col in wx.column_iter_mut() {
            col.component_mul_assign(&sqrt_w);
        }

        let centered_tss = if k_constant(&self.x) > 0 {
            let wsum = self.weights.sum();
            let mean = self.weights.dot(&self.y) / wsum;
            self.y
                .iter()
                .zip(self.weights.iter())
                .map(|(y, w)| w * (y - mean).powi(2))
                .sum::<f64>()
        } else {
            0.0
        };
        let llf_adjust = 0.5 * self.weights.iter().map(|w| w.ln()).sum::<f64>();
        fit_whitened(Spec {
            model: "WLS",
            y: &self.y,
            x: &self.x,
            wy,
            wx,
            centered_tss,
            llf_adjust,
        })
    }

    /// Fit with a robust covariance, like `fit(cov_type=...)` in statsmodels.
    /// Inference then uses the normal distribution (`use_t=False`).
    pub fn fit_cov(&self, cov_type: CovType) -> Result<WlsResults> {
        self.fit()?.get_robustcov_results(cov_type, None)
    }
}
