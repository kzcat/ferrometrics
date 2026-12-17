use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::tools::{ModelNames, k_constant};

use super::linear_model::{CovType, RegressionResults, Spec, fit_whitened};

/// Ordinary least squares, mirroring `statsmodels.api.OLS(y, X)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]), exactly as in statsmodels.
#[derive(Debug, Clone)]
pub struct Ols {
    y: DVector<f64>,
    x: DMatrix<f64>,
    names: ModelNames,
}

/// Fitted OLS model. Field names follow `RegressionResults` in statsmodels.
pub type OlsResults = RegressionResults;

pub(crate) fn check_inputs(y: &DVector<f64>, x: &DMatrix<f64>) -> Result<()> {
    if y.len() != x.nrows() {
        return Err(Error::DimensionMismatch {
            y: y.len(),
            x: x.nrows(),
        });
    }
    if y.iter().chain(x.iter()).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

impl Ols {
    /// Create an OLS model from the response `y` and the design matrix `x`.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>) -> Result<Self> {
        check_inputs(&y, &x)?;
        let names = ModelNames::default_for(&x);
        Ok(Self { y, x, names })
    }

    /// Name the response and the columns of the design matrix, like the
    /// `endog_names` / `exog_names` statsmodels derives from a formula.
    /// The names are carried by the fitted results and used by `summary()`.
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

    /// Fit with the Moore-Penrose pseudo-inverse, as statsmodels does by default
    /// (`method="pinv"`), so rank-deficient designs still return estimates.
    /// Standard errors assume homoskedastic errors (`cov_type="nonrobust"`).
    pub fn fit(&self) -> Result<OlsResults> {
        let centered_tss = if k_constant(&self.x) > 0 {
            let mean = self.y.mean();
            self.y.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        } else {
            0.0
        };
        let mut res = fit_whitened(Spec {
            model: "OLS",
            y: &self.y,
            x: &self.x,
            wy: self.y.clone(),
            wx: self.x.clone(),
            centered_tss,
            llf_adjust: 0.0,
        })?;
        res.endog_name.clone_from(&self.names.endog);
        res.exog_names.clone_from(&self.names.exog);
        Ok(res)
    }

    /// Fit with a robust covariance, like `fit(cov_type=...)` in statsmodels.
    /// Inference then uses the normal distribution (`use_t=False`).
    pub fn fit_cov(&self, cov_type: CovType) -> Result<OlsResults> {
        self.fit()?.get_robustcov_results(cov_type, None)
    }
}
