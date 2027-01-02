use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::tools::{ModelNames, k_constant};

use super::linear_model::{ClusterOptions, CovType, RegressionResults, Spec, fit_whitened};
use super::ols::check_inputs;

/// Weighted least squares, mirroring `statsmodels.api.WLS(y, X, weights=w)`.
///
/// `weights` are proportional to the inverse variance of each observation.
///
/// Divergence from statsmodels: [`Wls::new`] requires strictly positive weights.
/// statsmodels accepts zero weights, but then `llf` (and `aic`/`bic`) is `-inf`
/// and `df_resid` still counts the zero-weight rows. Drop those rows before
/// building the model instead.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Wls;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: sm.WLS(y, sm.add_constant(x), weights=w).fit()
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let w = DVector::from_vec(vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0]);
/// let res = Wls::new(y.clone(), add_constant(&x), w)?.fit()?;
/// assert!((res.params[1] - 2.003_012_948_2).abs() < 1e-9);
/// assert!((res.bse[1] - 0.050_434_967_9).abs() < 1e-9);
///
/// // A zero weight is rejected (statsmodels accepts it and returns llf = -inf).
/// let zero = DVector::from_element(10, 0.0);
/// assert!(Wls::new(y, add_constant(&x), zero).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Wls {
    y: DVector<f64>,
    x: DMatrix<f64>,
    weights: DVector<f64>,
    names: ModelNames,
}

/// Fitted WLS model. It has the same fields as [`super::OlsResults`].
pub type WlsResults = RegressionResults;

impl Wls {
    /// Create a WLS model. `weights` must be finite and strictly positive, one per
    /// observation.
    ///
    /// Divergence from statsmodels: zero weights are rejected with
    /// [`Error::InvalidInput`]. statsmodels accepts them (giving `llf = -inf`, and
    /// a division by zero when all weights are zero), and negative weights fail
    /// inside its SVD. Drop the rows with zero weight to get the intended fit.
    pub fn new(y: DVector<f64>, x: DMatrix<f64>, weights: DVector<f64>) -> Result<Self> {
        check_inputs(&y, &x)?;
        if weights.len() != y.len() {
            return Err(Error::InvalidInput(format!(
                "weights has {} elements but y has {}",
                weights.len(),
                y.len()
            )));
        }
        crate::validate::check_finite("weights", weights.as_slice())?;
        if let Some(i) = weights.iter().position(|w| *w <= 0.0) {
            return Err(Error::InvalidInput(format!(
                "weights must be strictly positive, but weights[{i}] = {}; \
                 drop the rows with zero weight before fitting",
                weights[i]
            )));
        }
        let names = ModelNames::default_for(&x);
        Ok(Self {
            y,
            x,
            weights,
            names,
        })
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

    /// Attach the fitted formula design; its columns must be those of the names.
    pub(crate) fn with_design_info(mut self, info: crate::formula::DesignInfo) -> Self {
        debug_assert_eq!(info.column_names(), self.names.exog.as_slice());
        self.names.design_info = Some(info);
        self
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
        let mut res = fit_whitened(Spec {
            model: "WLS",
            y: &self.y,
            x: &self.x,
            wy,
            wx,
            centered_tss,
            llf_adjust,
        })?;
        res.endog_name.clone_from(&self.names.endog);
        res.exog_names.clone_from(&self.names.exog);
        res.design_info.clone_from(&self.names.design_info);
        Ok(res)
    }

    /// Fit with a robust covariance, like `fit(cov_type=...)` in statsmodels.
    /// For the robust estimators inference uses the normal distribution
    /// (`use_t=False`), unlike [`RegressionResults::get_robustcov_results`] with `None`,
    /// which keeps the `use_t` of the plain fit; [`CovType::NonRobust`] keeps the t
    /// distribution.
    pub fn fit_cov(&self, cov_type: CovType) -> Result<WlsResults> {
        self.fit()?
            .get_robustcov_results(cov_type, Some(cov_type == CovType::NonRobust))
    }

    /// Fit with a cluster-robust covariance, like `fit(cov_type="cluster",
    /// cov_kwds={"groups": groups, ...})` in statsmodels: one group label per observation
    /// and the options `use_correction` and `df_correction` ([`ClusterOptions`]). As for
    /// `fit_cov`, inference uses the normal distribution unless `options.use_t` is
    /// `Some(true)` (`use_t=True`). See
    /// [`RegressionResults::get_robustcov_results_cluster`] for the covariance and the errors.
    pub fn fit_cluster<G: std::hash::Hash + Eq>(
        &self,
        groups: &[G],
        options: &ClusterOptions,
    ) -> Result<WlsResults> {
        let options = ClusterOptions {
            use_t: Some(options.use_t.unwrap_or(false)),
            ..*options
        };
        self.fit()?.get_robustcov_results_cluster(groups, &options)
    }

    /// Two-way version of [`fit_cluster`](Self::fit_cluster), like `fit(cov_type="cluster",
    /// cov_kwds={"groups": np.column_stack([groups0, groups1])})`; see
    /// [`RegressionResults::get_robustcov_results_cluster_2groups`].
    pub fn fit_cluster_2groups<G0: std::hash::Hash + Eq, G1: std::hash::Hash + Eq>(
        &self,
        groups0: &[G0],
        groups1: &[G1],
        options: &ClusterOptions,
    ) -> Result<WlsResults> {
        let options = ClusterOptions {
            use_t: Some(options.use_t.unwrap_or(false)),
            ..*options
        };
        self.fit()?
            .get_robustcov_results_cluster_2groups(groups0, groups1, &options)
    }
}
