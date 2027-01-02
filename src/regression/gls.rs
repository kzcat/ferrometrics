use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::tools::{ModelNames, k_constant};

use super::linear_model::{ClusterOptions, CovType, RegressionResults, Spec, fit_whitened};
use super::ols::check_inputs;

/// Largest tolerated asymmetry of `sigma`, relative to its largest absolute entry.
const SYMMETRY_RTOL: f64 = 1e-8;

/// Generalized least squares with a known error covariance,
/// mirroring `statsmodels.api.GLS(y, X, sigma=sigma)`.
///
/// `sigma` is the full `nobs x nobs` covariance matrix of the errors (up to
/// scale), not a vector of variances; use [`super::Wls`] for the diagonal case.
/// Results carry the default names (`y`, `const`, `x1`, ...) unless set
/// with [`Gls::with_names`].
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Gls;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python:
/// //   sigma = 0.5 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
/// //   sm.GLS(y, sm.add_constant(x), sigma=sigma).fit()
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// // AR(1)-type error covariance with correlation 0.5.
/// let sigma = DMatrix::from_fn(10, 10, |i, j| 0.5_f64.powi(i.abs_diff(j) as i32));
/// let res = Gls::new(y, add_constant(&x), sigma)?.fit()?;
/// assert!((res.params[1] - 1.980_141_844_0).abs() < 1e-9);
/// assert!((res.bse[1] - 0.091_776_516_2).abs() < 1e-9);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Gls {
    y: DVector<f64>,
    x: DMatrix<f64>,
    sigma: DMatrix<f64>,
    names: ModelNames,
}

/// Fitted GLS model. It has the same fields as [`super::OlsResults`].
pub type GlsResults = RegressionResults;

impl Gls {
    /// Create a GLS model. `sigma` is the full `nobs x nobs` error covariance
    /// (up to scale) and must be finite, symmetric and positive definite.
    ///
    /// Symmetry is checked with a tolerance: `|sigma[i,j] - sigma[j,i]|` may be
    /// at most `1e-8 * max|sigma|`. Positive definiteness is checked with a
    /// Cholesky factorization. Any violation returns [`Error::InvalidInput`]
    /// (or [`Error::NonFinite`] for NaN/inf entries). statsmodels does no such
    /// checks and silently uses whatever `pinv(sigma)` gives.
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
        let max_abs = sigma.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for i in 0..n {
            for j in (i + 1)..n {
                if (sigma[(i, j)] - sigma[(j, i)]).abs() > SYMMETRY_RTOL * max_abs {
                    return Err(Error::InvalidInput(format!(
                        "sigma must be symmetric, but sigma[{i},{j}] = {} and sigma[{j},{i}] = {}",
                        sigma[(i, j)],
                        sigma[(j, i)]
                    )));
                }
            }
        }
        // Cholesky reads only the lower triangle, so a tolerated asymmetry is harmless.
        if sigma.clone().cholesky().is_none() {
            return Err(Error::InvalidInput(
                "sigma must be positive definite (Cholesky factorization failed)".into(),
            ));
        }
        let names = ModelNames::default_for(&x);
        Ok(Self { y, x, sigma, names })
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
        let mut res = fit_whitened(Spec {
            model: "GLS",
            y: &self.y,
            x: &self.x,
            wy,
            wx,
            centered_tss,
            llf_adjust: -0.5 * log_det_sigma,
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
    pub fn fit_cov(&self, cov_type: CovType) -> Result<GlsResults> {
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
    ) -> Result<GlsResults> {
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
    ) -> Result<GlsResults> {
        let options = ClusterOptions {
            use_t: Some(options.use_t.unwrap_or(false)),
            ..*options
        };
        self.fit()?
            .get_robustcov_results_cluster_2groups(groups0, groups1, &options)
    }
}
