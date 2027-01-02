use nalgebra::{DMatrix, DVector};

use crate::error::Result;
use crate::tools::{ModelNames, k_constant};

use super::linear_model::{ClusterOptions, CovType, RegressionResults, Spec, fit_whitened};

/// Ordinary least squares, mirroring `statsmodels.api.OLS(y, X)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]), exactly as in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = sm.OLS(y, sm.add_constant(x)).fit()
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let res = Ols::new(y, add_constant(&x))?.fit()?;
///
/// // `params`, `bse`, `tvalues`, `pvalues`, `rsquared`, `aic`, ... are
/// // public fields named as in statsmodels.
/// assert!((res.params[0] - 0.133_333_333_3).abs() < 1e-9);
/// assert!((res.params[1] - 1.997_575_757_6).abs() < 1e-9);
/// assert!((res.rsquared - 0.996_622_884_9).abs() < 1e-9);
/// assert!(res.pvalues[1] < 1e-10);
///
/// // Python: res.conf_int(alpha=0.05)
/// let (lower, upper) = res.conf_int(0.05)?;
/// assert!((lower[1] - 1.902_771_934_6).abs() < 1e-9);
/// assert!((upper[1] - 2.092_379_580_6).abs() < 1e-9);
///
/// // An `alpha` outside (0, 1) is an error, not a NaN.
/// assert!(res.conf_int(1.5).is_err());
/// # Ok(())
/// # }
/// ```
///
/// Names for the response and the columns (as a formula would give them) are
/// set with [`Ols::with_names`] and appear in `summary()`:
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// let x = DMatrix::from_fn(6, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![1.1, 2.3, 2.8, 4.2, 4.9, 6.1]);
/// let res = Ols::new(y, add_constant(&x))?
///     .with_names("price", vec!["const".into(), "size".into()])?
///     .fit()?;
/// assert_eq!(res.exog_names, ["const", "size"]);
/// assert!(res.summary().contains("price"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Ols {
    y: DVector<f64>,
    x: DMatrix<f64>,
    names: ModelNames,
}

/// Fitted OLS model. Field names follow `RegressionResults` in statsmodels.
pub type OlsResults = RegressionResults;

pub(crate) fn check_inputs(y: &DVector<f64>, x: &DMatrix<f64>) -> Result<()> {
    crate::validate::check_design(y, x)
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

    /// Attach the fitted formula design; its columns must be those of the names.
    pub(crate) fn with_design_info(mut self, info: crate::formula::DesignInfo) -> Self {
        debug_assert_eq!(info.column_names(), self.names.exog.as_slice());
        self.names.design_info = Some(info);
        self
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
        res.design_info.clone_from(&self.names.design_info);
        Ok(res)
    }

    /// Fit with a robust covariance, like `fit(cov_type=...)` in statsmodels.
    /// For the robust estimators inference uses the normal distribution
    /// (`use_t=False`), unlike [`RegressionResults::get_robustcov_results`] with `None`,
    /// which keeps the `use_t` of the plain fit; [`CovType::NonRobust`] keeps the t
    /// distribution.
    ///
    /// The estimates (`params`) are those of [`Ols::fit`]; `bse`, `tvalues`,
    /// `pvalues`, `cov_params`, `fvalue` and `f_pvalue` use the robust
    /// covariance. This is [`RegressionResults::get_robustcov_results`] applied
    /// to the plain fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::{CovType, Ols};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let model = Ols::new(y, add_constant(&x))?;
    ///
    /// // Python: sm.OLS(y, X).fit(cov_type="HC3")
    /// let hc3 = model.fit_cov(CovType::Hc3)?;
    /// assert!((hc3.bse[1] - 0.043_725_711_4).abs() < 1e-9);
    ///
    /// // Python: sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    /// let hac = model.fit_cov(CovType::Hac { maxlags: 2, use_correction: false })?;
    /// assert!((hac.bse[1] - 0.016_080_079_5).abs() < 1e-9);
    /// assert_eq!(hac.cov_type.name(), "HAC");
    /// # Ok(())
    /// # }
    /// ```
    pub fn fit_cov(&self, cov_type: CovType) -> Result<OlsResults> {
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
    ) -> Result<OlsResults> {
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
    ) -> Result<OlsResults> {
        let options = ClusterOptions {
            use_t: Some(options.use_t.unwrap_or(false)),
            ..*options
        };
        self.fit()?
            .get_robustcov_results_cluster_2groups(groups0, groups1, &options)
    }
}
