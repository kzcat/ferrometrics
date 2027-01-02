//! Shared fitting and inference code behind [`super::Ols`], [`super::Wls`] and [`super::Gls`].
//!
//! All three reduce to OLS on whitened data `(wy, wx)`, like `RegressionModel` in statsmodels.

use std::collections::HashMap;
use std::hash::Hash;

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, FisherSnedecor, Normal, StudentsT};

use crate::error::{Error, Result};
use crate::stats::contrast::{
    self, Constraint, Inference, LinearConstraint, MultiCompResult, TTestPairwiseOptions,
    TTestResults, WaldOptions, WaldTestResults, WaldTestTermsOptions, WaldTestTermsResults,
    linear_constraint,
};
use crate::tools::{ModelNames, detect_constant};

/// Covariance estimator for the parameters, like the `cov_type` argument of `fit`.
///
/// Pass it to `fit_cov` of [`super::Ols`], [`super::Wls`] or [`super::Gls`], or to
/// [`RegressionResults::get_robustcov_results`]. [`CovType::Cluster`] needs the group labels,
/// so it is never passed to those: it is the `cov_type` of the results of `fit_cluster`
/// and [`RegressionResults::get_robustcov_results_cluster`].
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::CovType;
///
/// // Python: cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True}
/// let hac = CovType::Hac { maxlags: 4, use_correction: true };
/// assert_eq!(hac.name(), "HAC");
/// assert_eq!(CovType::Hc3.name(), "HC3");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CovType {
    /// Classical covariance `scale * (X'X)^-1`, assuming homoskedastic errors.
    NonRobust,
    /// White's heteroskedasticity-robust covariance, no small-sample correction.
    Hc0,
    /// HC0 scaled by `nobs / df_resid`.
    Hc1,
    /// HC0 with squared residuals divided by `1 - h_ii` (leverage).
    ///
    /// As in statsmodels, an observation with leverage exactly 1 (for example the
    /// only row of a dummy column) makes the covariance NaN or infinite. A leverage that
    /// is 1 within the rounding error of `h_ii` (`1 - h_ii` below `2 * eps * cond`, `cond`
    /// the condition of the design) counts as 1: its residual is rounding noise, and
    /// dividing by a `1 - h_ii` of either sign would give an arbitrary covariance, which
    /// statsmodels returns when its `1 - h_ii` does not round to exactly 0.
    Hc2,
    /// HC0 with squared residuals divided by `(1 - h_ii)^2`.
    ///
    /// As in statsmodels, an observation with leverage exactly 1 makes the
    /// covariance NaN or infinite; so does a leverage that is 1 within rounding (see
    /// [`Hc2`](CovType::Hc2)).
    Hc3,
    /// Newey-West heteroskedasticity and autocorrelation robust covariance
    /// with Bartlett kernel weights.
    Hac {
        /// Highest lag included in the kernel window (`maxlags`).
        maxlags: usize,
        /// Multiply by `nobs / (nobs - k_params)`. statsmodels defaults this to `false`.
        /// Requires `nobs > k_params`, otherwise the covariance is rejected with an error.
        use_correction: bool,
    },
    /// Cluster-robust covariance (`cov_type="cluster"`), one-way or two-way.
    ///
    /// It carries no data, so that `CovType` stays `Copy`: the group labels and the options
    /// are passed to [`RegressionResults::get_robustcov_results_cluster`],
    /// [`RegressionResults::get_robustcov_results_cluster_2groups`] and the `fit_cluster`
    /// methods of [`super::Ols`], [`super::Wls`] and [`super::Gls`], which return results with
    /// this `cov_type`. Passing `CovType::Cluster` to `fit_cov` or
    /// [`RegressionResults::get_robustcov_results`] is an error (no groups).
    Cluster,
}

impl CovType {
    /// Name as used by statsmodels in `cov_type`.
    pub fn name(&self) -> &'static str {
        match self {
            CovType::NonRobust => "nonrobust",
            CovType::Hc0 => "HC0",
            CovType::Hc1 => "HC1",
            CovType::Hc2 => "HC2",
            CovType::Hc3 => "HC3",
            CovType::Hac { .. } => "HAC",
            CovType::Cluster => "cluster",
        }
    }
}

/// Options of the cluster-robust covariance, the `cov_kwds` other than `groups` of
/// `cov_type="cluster"` in statsmodels, and its `use_t`.
///
/// `ClusterOptions::new()` has the defaults of statsmodels: `use_correction` and
/// `df_correction` are true and `use_t` is `None`.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::ClusterOptions;
///
/// // Python: cov_kwds={"groups": g, "use_correction": False, "df_correction": False}
/// let opts = ClusterOptions::new().use_correction(false).df_correction(false);
/// assert!(!opts.use_correction && !opts.df_correction);
/// assert!(ClusterOptions::new().use_correction && ClusterOptions::default().df_correction);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ClusterOptions {
    /// Multiply the covariance by `g / (g - 1) * (nobs - 1) / (nobs - k)` for `g` clusters
    /// and `k` columns, the small-sample correction of `cov_cluster`. Default `true`. It
    /// needs `nobs > k`, otherwise the covariance is rejected with an error. In a two-way
    /// clustering every one of the three covariances is corrected with its own `g`.
    pub use_correction: bool,
    /// Set `df_resid_inference`, the degrees of freedom of the t and F distributions in
    /// `pvalues`, `conf_int`, `t_test` and the F and Wald tests, to the number of clusters
    /// minus one (the smaller of the two numbers of clusters for two-way clustering)
    /// instead of `nobs - rank`. Default `true`. `df_resid` itself is not changed, as in
    /// statsmodels (whose documentation says it is).
    pub df_correction: bool,
    /// Distribution of the inference: `Some(true)` for t, `Some(false)` for normal. `None`
    /// is `use_t=None` of statsmodels: `get_robustcov_results_cluster` keeps the `use_t` of
    /// the results it is called on (true for a plain fit) and `fit_cluster` uses the
    /// normal distribution (`use_t=False`), as `fit(cov_type="cluster")` does.
    pub use_t: Option<bool>,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterOptions {
    /// The defaults of statsmodels: `use_correction=True`, `df_correction=True`,
    /// `use_t=None`.
    pub fn new() -> Self {
        Self {
            use_correction: true,
            df_correction: true,
            use_t: None,
        }
    }

    /// Set `use_correction`.
    pub fn use_correction(mut self, use_correction: bool) -> Self {
        self.use_correction = use_correction;
        self
    }

    /// Set `df_correction`.
    pub fn df_correction(mut self, df_correction: bool) -> Self {
        self.df_correction = df_correction;
        self
    }

    /// Set `use_t`.
    pub fn use_t(mut self, use_t: bool) -> Self {
        self.use_t = Some(use_t);
        self
    }
}

/// Fitted linear model (OLS, WLS or GLS). Field names follow
/// `RegressionResults` in statsmodels.
///
/// With a robust [`CovType`], `bse`, `tvalues`, `pvalues`, `cov_params`,
/// `fvalue` and `f_pvalue` use the robust covariance, as in statsmodels.
///
/// Fields can be NaN only where statsmodels returns NaN for valid input: `fvalue`
/// and `f_pvalue` when there are no slopes (constant-only model) or, with a
/// robust covariance, when the constant is implicit or the slope covariance is
/// singular; and `tvalues`/`pvalues` of a parameter whose standard error is 0
/// and estimate is 0 (an all-zero column). A constant response makes the centered
/// total sum of squares 0, so `rsquared`, `rsquared_adj` and the F statistics are
/// NaN or infinite (statsmodels gives the same). An exact fit (`ssr == 0`) gives
/// `scale == 0`, infinite `tvalues` and an infinite `llf`, as in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let res = Ols::new(y, add_constant(&x))?.fit()?;
///
/// // Counts and degrees of freedom are `f64`, as in statsmodels.
/// assert_eq!((res.nobs, res.df_model, res.df_resid), (10.0, 1.0, 8.0));
/// // Python: res.fvalue, res.f_pvalue, res.llf, res.aic, res.bic
/// assert!((res.fvalue - 2360.885_798_1).abs() < 1e-6);
/// assert!((res.llf - -3.223_041_454_6).abs() < 1e-6);
/// assert!((res.aic - 10.446_082_909_3).abs() < 1e-8);
/// // Residuals are `y - X params`; their sum of squares is `ssr`.
/// assert!((res.resid.norm_squared() - res.ssr).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RegressionResults {
    /// Estimated coefficients.
    pub params: DVector<f64>,
    /// Standard errors of `params`.
    pub bse: DVector<f64>,
    /// `params / bse`.
    pub tvalues: DVector<f64>,
    /// Two-sided p-values (Student t if `use_t`, otherwise normal).
    pub pvalues: DVector<f64>,
    /// Residuals `y - X params` on the original (unwhitened) scale.
    pub resid: DVector<f64>,
    /// Whitened residuals, whose sum of squares is `ssr`.
    pub wresid: DVector<f64>,
    /// Fitted values `X params`.
    pub fittedvalues: DVector<f64>,
    /// `(X'X)^-1` of the whitened design (covariance divided by `scale`).
    pub normalized_cov_params: DMatrix<f64>,
    /// Covariance matrix of `params` for the selected `cov_type`.
    pub cov_params: DMatrix<f64>,
    /// Covariance estimator behind `bse`.
    pub cov_type: CovType,
    /// Whether inference uses the t distribution (`true`) or the normal one.
    pub use_t: bool,
    /// Number of observations.
    pub nobs: f64,
    /// Model degrees of freedom (rank minus constant).
    pub df_model: f64,
    /// Residual degrees of freedom (`nobs - rank`).
    pub df_resid: f64,
    /// Degrees of freedom of the t and F distributions in `pvalues`, `conf_int`, `t_test`,
    /// `f_test`, `wald_test` and the robust `f_pvalue`, when they are not `df_resid`: the
    /// number of clusters minus one for the results of a cluster-robust covariance with
    /// `df_correction`. `None` otherwise, like the missing `df_resid_inference` attribute
    /// of statsmodels, whose inference then falls back on `df_resid`.
    pub df_resid_inference: Option<f64>,
    /// 1 if the design has a constant, else 0. Like statsmodels, a constant that is
    /// only implicit (a linear combination of columns, e.g. a full set of dummies)
    /// counts, and R-squared and the F test are then centered.
    pub k_constant: usize,
    /// Sum of squared (whitened) residuals.
    pub ssr: f64,
    /// Error variance estimate `ssr / df_resid`.
    pub scale: f64,
    /// R-squared (centered if there is a constant).
    pub rsquared: f64,
    /// Adjusted R-squared.
    pub rsquared_adj: f64,
    /// F-statistic that all slopes are zero.
    pub fvalue: f64,
    /// p-value of `fvalue`.
    pub f_pvalue: f64,
    /// Gaussian log-likelihood.
    pub llf: f64,
    /// Akaike information criterion.
    pub aic: f64,
    /// Bayesian information criterion.
    pub bic: f64,
    /// Name of the response (`y` unless the model was built from a formula).
    pub endog_name: String,
    /// Names of the parameters, in the order of `params`: `const`, `x1`, ... by
    /// default, or the design matrix column names of a formula.
    pub exog_names: Vec<String>,
    /// The fitted formula design, patsy's `model.data.design_info`: `Some` for a model built
    /// by the [`formula`](crate::formula) functions, `None` for the array API. It gives the
    /// terms of the formula and their columns
    /// ([`DesignInfo::term_name_slices`](crate::formula::DesignInfo::term_name_slices)), which
    /// `wald_test_terms` and `t_test_pairwise` use, and builds the design of new observations
    /// ([`DesignInfo::build`](crate::formula::DesignInfo::build)).
    pub design_info: Option<crate::formula::DesignInfo>,
    pub(crate) model: &'static str,
    pub(crate) wexog: DMatrix<f64>,
    pub(crate) pinv_wexog: DMatrix<f64>,
    /// Largest over smallest singular value of `wexog` above the pinv cut-off: the
    /// condition that sets the rounding error of the leverages.
    pub(crate) cond_kept: f64,
    pub(crate) const_idx: Option<usize>,
    pub(crate) classic_f: (f64, f64),
}

/// Inputs to the common fitting routine.
pub(crate) struct Spec<'a> {
    /// Model label for the summary header.
    pub model: &'static str,
    pub y: &'a DVector<f64>,
    pub x: &'a DMatrix<f64>,
    /// Whitened response and design.
    pub wy: DVector<f64>,
    pub wx: DMatrix<f64>,
    /// Weighted/whitened total sum of squares about the mean (used only with a constant).
    pub centered_tss: f64,
    /// Model-specific term added to the concentrated log-likelihood
    /// (`0.5 * sum(log w)` for WLS, `-0.5 * log|sigma|` for GLS).
    pub llf_adjust: f64,
}

/// Survival function of the F distribution; NaN in, NaN out (statrs panics on NaN).
fn f_sf(dist: &FisherSnedecor, f: f64) -> f64 {
    if f.is_nan() { f64::NAN } else { dist.sf(f) }
}

/// Multiple of `eps * cond` below which `1 - h_ii` is taken to be 0 in HC2 and HC3.
///
/// The leverages come from the pseudo-inverse, whose rounding error moves `h_ii` by up to
/// about `eps * cond`, `cond` being the ratio of the largest to the smallest singular value
/// above the pinv cut-off (at least 1, the rounding of `h_ii` itself). Measured against
/// 60-digit leverages on 1231 random, spiked, dummy and fitted-value-power designs
/// (n up to 120, k up to 12, `cond` 1 to 1e15), the largest error of `1 - h_ii` was 1.0
/// times `eps * max(1, cond)`. The factor 2 leaves a margin of 2 over that (0.8 times, not 1.0, once `cond` is above 10).
const LEVERAGE_ROUNDING: f64 = 2.0;

fn la(e: impl ToString) -> Error {
    Error::LinAlg(e.to_string())
}

pub(crate) fn fit_whitened(spec: Spec<'_>) -> Result<RegressionResults> {
    let Spec {
        model,
        y,
        x,
        wy,
        wx,
        centered_tss,
        llf_adjust,
    } = spec;
    let n = wx.nrows();
    let svd = crate::linalg::svd(&wx)?;
    let max_sv = svd.singular_values.max();
    // numpy.linalg.pinv default: rcond = 1e-15, relative to the largest singular value.
    let tol = 1e-15 * max_sv;
    crate::linalg::check_scale(&svd.singular_values, tol, "design matrix")?;
    let rank = svd.rank(tol);
    if n <= rank {
        return Err(Error::InsufficientObservations { nobs: n, rank });
    }
    let min_kept_sv = svd
        .singular_values
        .iter()
        .copied()
        .filter(|&s| s > tol)
        .fold(f64::INFINITY, f64::min);
    let cond_kept = max_sv / min_kept_sv;
    let pinv_wexog = svd.pseudo_inverse(tol).map_err(la)?;

    let params = &pinv_wexog * &wy;
    if params.iter().any(|v| !v.is_finite()) {
        return Err(Error::LinAlg(
            "the estimates are not finite (the data are too large to fit in double precision)"
                .into(),
        ));
    }
    let normalized_cov_params = &pinv_wexog * pinv_wexog.transpose();
    let fittedvalues = x * &params;
    let resid = y - &fittedvalues;
    let wresid = &wy - &wx * &params;

    let nobs = n as f64;
    let constant = detect_constant(x);
    let k_const = constant.k_constant;
    let df_model = rank.checked_sub(k_const).ok_or_else(|| {
        Error::LinAlg("the constant is not in the numerical column space of the design".into())
    })? as f64;
    let df_resid = nobs - rank as f64;
    let ssr = wresid.norm_squared();
    if !ssr.is_finite() {
        return Err(Error::LinAlg(
            "the residual sum of squares is not finite (the data are too large to fit in double precision)"
                .into(),
        ));
    }
    let scale = ssr / df_resid;

    let tss = if k_const > 0 {
        centered_tss
    } else {
        wy.norm_squared()
    };
    if !tss.is_finite() {
        return Err(Error::LinAlg(
            "the total sum of squares is not finite (the data are too large to fit in double precision)"
                .into(),
        ));
    }
    let ess = tss - ssr;
    let rsquared = 1.0 - ssr / tss;
    let rsquared_adj = 1.0 - (nobs - k_const as f64) / df_resid * (1.0 - rsquared);

    let classic_f = if df_model > 0.0 {
        let f = (ess / df_model) / scale;
        let dist = FisherSnedecor::new(df_model, df_resid).map_err(la)?;
        (f, f_sf(&dist, f))
    } else {
        (f64::NAN, f64::NAN)
    };

    let nobs2 = nobs / 2.0;
    let llf = -nobs2 * ssr.ln() - nobs2 * (1.0 + (std::f64::consts::PI / nobs2).ln()) + llf_adjust;
    let k_params = df_model + k_const as f64;
    let aic = -2.0 * llf + 2.0 * k_params;
    let bic = -2.0 * llf + nobs.ln() * k_params;

    let const_idx = constant.const_idx;

    let names = ModelNames::default_for(x);
    let mut res = RegressionResults {
        params,
        bse: DVector::zeros(0),
        tvalues: DVector::zeros(0),
        pvalues: DVector::zeros(0),
        resid,
        wresid,
        fittedvalues,
        cov_params: &normalized_cov_params * scale,
        normalized_cov_params,
        cov_type: CovType::NonRobust,
        use_t: true,
        nobs,
        df_model,
        df_resid,
        df_resid_inference: None,
        k_constant: k_const,
        ssr,
        scale,
        rsquared,
        rsquared_adj,
        fvalue: classic_f.0,
        f_pvalue: classic_f.1,
        llf,
        aic,
        bic,
        endog_name: names.endog,
        exog_names: names.exog,
        design_info: None,
        model,
        wexog: wx,
        pinv_wexog,
        cond_kept,
        const_idx,
        classic_f,
    };
    res.update_inference()?;
    Ok(res)
}

impl RegressionResults {
    /// `df_resid_inference` if it is set, else `df_resid`: `getattr(self, "df_resid_inference",
    /// self.df_resid)` of statsmodels.
    fn df_inference(&self) -> f64 {
        self.df_resid_inference.unwrap_or(self.df_resid)
    }

    /// Recompute `bse`, `tvalues` and `pvalues` from `cov_params` and `use_t`.
    fn update_inference(&mut self) -> Result<()> {
        self.bse = self.cov_params.diagonal().map(f64::sqrt);
        self.tvalues = self.params.component_div(&self.bse);
        self.pvalues = if self.use_t {
            let t = StudentsT::new(0.0, 1.0, self.df_inference()).map_err(la)?;
            // statrs panics on NaN (a zero column gives 0/0); scipy returns NaN.
            self.tvalues.map(|tv| {
                if tv.is_nan() {
                    f64::NAN
                } else {
                    2.0 * t.sf(tv.abs())
                }
            })
        } else {
            let z = Normal::new(0.0, 1.0).map_err(la)?;
            self.tvalues.map(|tv| {
                if tv.is_nan() {
                    f64::NAN
                } else {
                    2.0 * z.sf(tv.abs())
                }
            })
        };
        Ok(())
    }

    fn inference(&self) -> Inference<'_> {
        Inference {
            params: &self.params,
            cov_params: &self.cov_params,
            df_resid: self.df_inference(),
            use_t: self.use_t,
        }
    }

    /// One Wald test per term of the formula, like statsmodels'
    /// `res.wald_test_terms()`: for each term (all the columns of a categorical factor or an
    /// interaction together) the joint test that its coefficients are zero, in the order of
    /// the columns. The statistic is an F statistic when the results use the t distribution (`use_t`, the plain fit) and a chi-squared statistic otherwise (a robust `fit_cov`), as in statsmodels. The terms come from
    /// [`design_info`](Self::design_info); without a formula design every parameter is its
    /// own term, named by `exog_names`, as in statsmodels. See
    /// [`wald_test_terms_with`](Self::wald_test_terms_with) for `skip_single`,
    /// `combine_terms` and `extra_constraints`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::stats::contrast::{WaldDistribution, WaldTestTermsOptions};
    /// use ferrometrics::formula::{Column, DataFrame, ols};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
    ///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
    ///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
    /// ])?;
    /// let res = ols("y ~ C(g) + x", &df)?.fit()?;
    ///
    /// // Python: res.wald_test_terms(scalar=True).table
    /// let wt = res.wald_test_terms()?;
    /// assert_eq!(wt.distribution, WaldDistribution::F);
    /// let names: Vec<&str> = wt.table.iter().map(|r| r.name.as_str()).collect();
    /// assert_eq!(names, ["Intercept", "C(g)", "x"]);
    /// let g = &wt.table[1];
    /// assert!((g.statistic - 19.019_651_591_4).abs() < 1e-8);
    /// assert!((g.pvalue - 0.000_911_685_359).abs() < 1e-11);
    /// assert_eq!((g.df_constraint, g.df_denom), (2, Some(8.0)));
    ///
    /// // Python: res.wald_test_terms(skip_single=True, combine_terms=["C(g)"], scalar=True)
    /// let opts = WaldTestTermsOptions::new().skip_single(true).combine_term("C(g)");
    /// let wt = res.wald_test_terms_with(&opts)?;
    /// assert_eq!(wt.table.len(), 2); // the term C(g), then the combined test "C(g)"
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test_terms(&self) -> Result<WaldTestTermsResults> {
        self.wald_test_terms_with(&WaldTestTermsOptions::new())
    }

    /// [`wald_test_terms`](Self::wald_test_terms) with the options of statsmodels'
    /// `wald_test_terms(skip_single, extra_constraints, combine_terms)`
    /// ([`WaldTestTermsOptions`]). The table lists the terms (without the single-column
    /// ones under `skip_single`), then one joint test per `combine_terms` string over every
    /// term whose name contains it, then the `extra_constraints`. A `combine_terms` string
    /// that matches no term, and an extra restriction matrix of the wrong width, are `Err`.
    pub fn wald_test_terms_with(
        &self,
        opts: &WaldTestTermsOptions,
    ) -> Result<WaldTestTermsResults> {
        contrast::wald_test_terms(
            &self.inference(),
            self.design_info.as_ref(),
            &self.exog_names,
            opts,
        )
    }

    /// t tests of all pairwise differences between the levels of a categorical term, with
    /// p-values corrected for multiple testing, like statsmodels'
    /// `res.t_test_pairwise(term_name)` (`method="hs"`, `alpha=0.05`). See
    /// [`t_test_pairwise_with`](Self::t_test_pairwise_with).
    ///
    /// The differences are built from the contrast matrix of the factor in the design, so
    /// every coding (`Treatment`, `Treatment('b')`, `Sum`, ..., or all levels without an
    /// intercept) gives the differences between the level effects. The term must be one
    /// categorical factor of [`design_info`](Self::design_info): a name that is not a term,
    /// an interaction, a numeric term and results without a formula design are `Err`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::stats::contrast::TTestPairwiseOptions;
    /// use ferrometrics::stats::multitest::MultiTestMethod;
    /// use ferrometrics::formula::{Column, DataFrame, ols};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1])),
    ///     ("x", Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1])),
    ///     ("g", Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])),
    /// ])?;
    /// let res = ols("y ~ C(g) + x", &df)?.fit()?;
    ///
    /// // Python: res.t_test_pairwise("C(g)").result_frame
    /// let pw = res.t_test_pairwise("C(g)")?;
    /// assert_eq!(pw.contrast_labels, ["b-a", "c-a", "c-b"]);
    /// let ba = &pw.result_frame[0];
    /// assert!((ba.coef - 1.933_189_655_172).abs() < 1e-10);
    /// assert!((ba.std_err - 0.313_475_800_993).abs() < 1e-10);
    /// assert!((ba.pvalue_corrected[0] - 0.000_806_659_488).abs() < 1e-12); // pvalue-hs
    /// assert!(ba.reject[0]);
    ///
    /// // Python: res.t_test_pairwise("C(g)", method=["bonferroni", "fdr_bh"], alpha=0.01)
    /// let opts = TTestPairwiseOptions::new()
    ///     .method(vec![MultiTestMethod::Bonferroni, MultiTestMethod::FdrBh])
    ///     .alpha(0.01);
    /// let pw = res.t_test_pairwise_with("C(g)", &opts)?;
    /// assert_eq!(pw.result_frame[1].reject, [false, false]);
    ///
    /// // A name that is not a term of the formula is an error.
    /// assert!(res.t_test_pairwise("C(h)").is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test_pairwise(&self, term_name: &str) -> Result<MultiCompResult> {
        self.t_test_pairwise_with(term_name, &TTestPairwiseOptions::new())
    }

    /// [`t_test_pairwise`](Self::t_test_pairwise) with the options of statsmodels'
    /// `t_test_pairwise(term_name, method, alpha, factor_labels)`
    /// ([`TTestPairwiseOptions`]): a list of corrections, the level of their reject
    /// decisions and labels for the levels. The confidence interval is always 95%, as in
    /// statsmodels. An `alpha` outside (0, 1) and `factor_labels` of the wrong length are
    /// `Err`.
    pub fn t_test_pairwise_with(
        &self,
        term_name: &str,
        opts: &TTestPairwiseOptions,
    ) -> Result<MultiCompResult> {
        contrast::t_test_pairwise(
            &self.inference(),
            self.design_info.as_ref(),
            &self.exog_names,
            term_name,
            opts,
        )
    }

    /// t-tests of linear restrictions `r_matrix * params = q`, one per row, like
    /// `t_test` in statsmodels.
    ///
    /// `q` defaults to zeros. `use_t = None` follows the results (`self.use_t`: Student t
    /// for the classical covariance, normal for the robust ones). The standard errors
    /// use `cov_params`, so a robust covariance chosen at fit time is used here.
    /// Returns an error when `r_matrix` has no rows or a number of columns other than
    /// `params.len()`, when `q` has a different length than `r_matrix` has rows, or
    /// when either holds a non-finite value.
    ///
    /// Constraint strings, dictionaries and lists are in
    /// [`t_test_constraint`](Self::t_test_constraint); an alternative covariance `cov_p` is
    /// available through [`t_test_with`](Self::t_test_with).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.t_test(([[0, 1]], [2.0]))
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let t = res.t_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
    /// assert!((t.effect[0] - 1.997_575_757_6).abs() < 1e-9);
    /// assert!((t.sd[0] - 0.041_111_731_7).abs() < 1e-9);
    /// assert!(t.pvalue[0] > 0.9);
    /// let (lower, upper) = t.conf_int(0.05)?;
    /// assert!(lower[0] < 1.997_575_757_6 && 1.997_575_757_6 < upper[0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
    ) -> Result<TTestResults> {
        contrast::t_test(&self.inference(), r_matrix, q, use_t, None)
    }

    /// [`t_test`](Self::t_test) with an alternative covariance of the parameters,
    /// `cov_p` in statsmodels: `res.t_test(r_matrix, cov_p=cov_p)`.
    ///
    /// The standard errors of the restrictions are the square roots of the diagonal of
    /// `R cov_p R'`; `cov_p` is used as given (not multiplied by the scale). It must be
    /// `k x k` for `k` parameters and finite, otherwise the call returns an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.t_test([[0, 1]], cov_p=4 * res.cov_params())
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let t = res.t_test_with(&r, None, None, Some(&(&res.cov_params * 4.0)))?;
    /// let plain = res.t_test(&r, None, None)?;
    /// assert!((t.sd[0] - 2.0 * plain.sd[0]).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
        cov_p: Option<&DMatrix<f64>>,
    ) -> Result<TTestResults> {
        contrast::t_test(&self.inference(), r_matrix, q, use_t, cov_p)
    }

    /// F-test of the joint hypothesis `r_matrix * params = q`, like `f_test` in
    /// statsmodels: [`wald_test`](Self::wald_test) with the F distribution.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.f_test([[0, 1]]) is the test behind res.fvalue
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let f = res.f_test(&r, None)?;
    /// assert!((f.statistic - res.fvalue).abs() < 1e-6);
    /// assert_eq!((f.df_num, f.df_denom), (1.0, Some(8.0)));
    /// # Ok(())
    /// # }
    /// ```
    pub fn f_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
    ) -> Result<WaldTestResults> {
        self.wald_test(r_matrix, q, Some(true))
    }

    /// Wald test of the joint hypothesis `r_matrix * params = q`, like `wald_test` in
    /// statsmodels.
    ///
    /// The statistic is `(R b - q)' pinv(R V R') (R b - q)` with `V = cov_params`.
    /// `use_f = None` follows the results: the F distribution (the statistic divided
    /// by the number of restrictions, `df_denom = df_resid`) when `use_t` is true,
    /// the chi-squared distribution otherwise, so a robust covariance gives chi-squared.
    /// `Some(true)` and `Some(false)` force the F and the chi-squared distribution.
    /// When `R V R'` is singular (a rank-deficient design) the number of restrictions is
    /// lowered to its rank, as statsmodels does; with rank 0 the F statistic is NaN (0 / 0)
    /// and the chi-squared statistic is 0, both with a NaN p-value.
    ///
    /// Rows of `r_matrix` that are linearly dependent (a restriction given twice, or `x1 = 0`,
    /// `x2 = 0` and `x1 + x2 = 0`) are accepted, as in statsmodels, which emits a
    /// `ValueWarning` and uses the rank of `R V R'` as the number of restrictions: the F
    /// statistic is divided by it, and it is `df_num` and the degrees of freedom of the
    /// chi-squared distribution. Compare `df_num` with `r_matrix.nrows()` to detect it.
    /// `q` that contradicts dependent rows is not an error either: the statistic uses the
    /// pseudo-inverse. A covariance of the restrictions that is NaN or infinite is an
    /// error. `cov_p`, `invcov` and `df_constraints` are in
    /// [`wald_test_with`](Self::wald_test_with); constraint strings and dictionaries are in
    /// [`wald_test_constraint`](Self::wald_test_constraint). Invalid shapes are errors as in
    /// [`t_test`](Self::t_test).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::{CovType, Ols};
    /// use ferrometrics::stats::contrast::WaldDistribution;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let model = Ols::new(y, add_constant(&x))?;
    /// let r = DMatrix::identity(2, 2);
    ///
    /// // Python: res.wald_test(np.eye(2), scalar=True)  (F, since use_t is true)
    /// let res = model.fit()?;
    /// assert_eq!(res.wald_test(&r, None, None)?.distribution, WaldDistribution::F);
    ///
    /// // Python: robust.wald_test(np.eye(2), scalar=True)  (chi2, since use_t is false)
    /// let robust = model.fit_cov(CovType::Hc1)?;
    /// let w = robust.wald_test(&r, None, None)?;
    /// assert_eq!(w.distribution, WaldDistribution::ChiSquared);
    /// assert_eq!((w.df_num, w.df_denom), (2.0, None));
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
    ) -> Result<WaldTestResults> {
        contrast::wald_test(&self.inference(), r_matrix, q, use_f, &WaldOptions::new())
    }

    /// [`f_test`](Self::f_test) with the options `cov_p` and `invcov` of statsmodels'
    /// `f_test(r_matrix, cov_p=None, invcov=None)`: [`wald_test_with`](Self::wald_test_with)
    /// with the F distribution. `cov_p` and `invcov` together are an error.
    pub fn f_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        cov_p: Option<&DMatrix<f64>>,
        invcov: Option<&DMatrix<f64>>,
    ) -> Result<WaldTestResults> {
        let options = WaldOptions::from_parts(cov_p, invcov);
        self.wald_test_with(r_matrix, q, Some(true), &options)
    }

    /// [`wald_test`](Self::wald_test) with the options `cov_p`, `invcov` and
    /// `df_constraints` ([`WaldOptions`]); `scalar` of statsmodels has no counterpart.
    ///
    /// With `invcov` the statistic is `(R b - q)' invcov (R b - q)`, `invcov` is
    /// `J x J` for `J` restrictions, and `J` is the number of degrees of freedom of the
    /// numerator. With `cov_p` the covariance of the restrictions is `R cov_p R'`.
    /// `invcov` is used as given: it is not checked against `R` and `cov_p` (it need not
    /// be the inverse of `R V R'`, symmetric or positive definite), as in statsmodels.
    /// `df_constraints` replaces `J` (or the rank of `R cov_p R'`), with `invcov` as well
    /// as without it. A covariance that is not positive definite gives a negative
    /// statistic and, for both distributions, a p-value of 1, as in statsmodels.
    /// `cov_p` and `invcov` together are an error (statsmodels ignores `cov_p` then), and
    /// so is a non-finite `cov_p` or `invcov`, a wrong shape, or `df_constraints = 0`
    /// (statsmodels would return NaN or infinity).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::stats::contrast::WaldOptions;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    /// let r = DMatrix::identity(2, 2);
    ///
    /// // Python: res.wald_test(r, invcov=np.eye(2), use_f=False, scalar=True)
    /// let opts = WaldOptions::new().invcov(DMatrix::identity(2, 2));
    /// let w = res.wald_test_with(&r, None, Some(false), &opts)?;
    /// let sum_sq = res.params.norm_squared();
    /// assert!((w.statistic - sum_sq).abs() < 1e-9 * sum_sq);
    /// assert_eq!(w.df_num, 2.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test_with(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
        options: &WaldOptions,
    ) -> Result<WaldTestResults> {
        contrast::wald_test(&self.inference(), r_matrix, q, use_f, options)
    }

    /// `DesignInfo(exog_names).linear_constraint(constraint)` of patsy, the first step of
    /// `t_test`, `f_test` and `wald_test` in statsmodels: a constraint string, dictionary or
    /// `(R, q)` tuple turned into the matrix form for the parameter names of these results
    /// (`exog_names`). See [`linear_constraint`]
    /// for the language and the errors.
    ///
    /// Use it to combine a string with the options of the `_with` methods:
    /// `res.t_test_with(&lc.coefs, Some(&lc.constants), None, Some(&cov_p))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: DesignInfo(res.model.exog_names).linear_constraint("x1 = 2, const + x1 = 0")
    /// let lc = res.linear_constraint("x1 = 2, const + x1 = 0")?;
    /// assert_eq!(lc.coefs, DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 1.0]));
    /// assert_eq!(lc.constants.as_slice(), &[2.0, 0.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn linear_constraint(&self, constraint: impl Into<Constraint>) -> Result<LinearConstraint> {
        linear_constraint(&self.exog_names, constraint)
    }

    /// [`t_test`](Self::t_test) with a constraint string, dictionary or `(R, q)` tuple, like
    /// `res.t_test("x1 = 2")` in statsmodels. The parameter names are `exog_names`; see
    /// [`linear_constraint`]. `use_t` as in
    /// [`t_test`](Self::t_test).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.t_test("x1 = 2")
    /// let t = res.t_test_constraint("x1 = 2", None)?;
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let by_matrix = res.t_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
    /// assert_eq!(t, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn t_test_constraint(
        &self,
        constraint: impl Into<Constraint>,
        use_t: Option<bool>,
    ) -> Result<TTestResults> {
        contrast::t_test_constraint(
            &self.inference(),
            &self.exog_names,
            constraint.into(),
            use_t,
        )
    }

    /// [`f_test`](Self::f_test) with a constraint string, dictionary or `(R, q)` tuple, like
    /// `res.f_test("(const = 0), (x1 = 2)")` in statsmodels. See
    /// [`linear_constraint`].
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.f_test("const = 0, x1 = 2")
    /// let f = res.f_test_constraint("const = 0, x1 = 2")?;
    /// assert_eq!(f.df_num, 2.0);
    /// let by_matrix = res.f_test(
    ///     &DMatrix::identity(2, 2),
    ///     Some(&DVector::from_vec(vec![0.0, 2.0])),
    /// )?;
    /// assert_eq!(f, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn f_test_constraint(&self, constraint: impl Into<Constraint>) -> Result<WaldTestResults> {
        self.wald_test_constraint(constraint, Some(true))
    }

    /// [`wald_test`](Self::wald_test) with a constraint string, dictionary or `(R, q)` tuple,
    /// like `res.wald_test({"x1": 2}, scalar=True)` in statsmodels. See
    /// [`linear_constraint`]. `use_f` as in
    /// [`wald_test`](Self::wald_test).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::Ols;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.wald_test({"x1": 2}, scalar=True)
    /// let w = res.wald_test_constraint(vec![("x1", 2.0)], None)?;
    /// let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
    /// let by_matrix = res.wald_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
    /// assert_eq!(w, by_matrix);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test_constraint(
        &self,
        constraint: impl Into<Constraint>,
        use_f: Option<bool>,
    ) -> Result<WaldTestResults> {
        contrast::wald_test_constraint(
            &self.inference(),
            &self.exog_names,
            constraint.into(),
            use_f,
        )
    }

    /// Confidence intervals for the parameters, like `conf_int(alpha)`.
    /// Returns `(lower, upper)`. Uses the t distribution if `use_t`, else the normal.
    /// `alpha` must be strictly between 0 and 1 (`alpha = 0.05` gives 95% intervals).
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
    /// let res = Ols::new(y, add_constant(&x))?.fit_cov(CovType::Hc1)?;
    /// let (lower, upper) = res.conf_int(0.05)?;
    /// // With a robust covariance the normal distribution is used.
    /// assert!(!res.use_t);
    /// assert!(lower[1] < res.params[1] && res.params[1] < upper[1]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        crate::validate::check_alpha(alpha)?;
        let p = 1.0 - alpha / 2.0;
        let q = if self.use_t {
            StudentsT::new(0.0, 1.0, self.df_inference())
                .map_err(la)?
                .inverse_cdf(p)
        } else {
            Normal::new(0.0, 1.0).map_err(la)?.inverse_cdf(p)
        };
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }

    /// Re-estimate the covariance of the parameters, like `get_robustcov_results`
    /// in statsmodels. Returns a new result with `bse`, `tvalues`, `pvalues`,
    /// `cov_params`, `fvalue` and `f_pvalue` based on `cov_type`.
    ///
    /// `use_t = None` keeps the `use_t` of `self`, as statsmodels does: a plain fit uses
    /// the Student t distribution, so its robust results do too; a result from
    /// `fit(cov_type=...)` ([`Ols::fit_cov`](crate::regression::Ols::fit_cov)) uses the
    /// normal distribution, and so do the results derived from it. Pass `Some(false)` to
    /// get the normal distribution from a plain fit.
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
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.get_robustcov_results(cov_type="HC1")
    /// let hc1 = res.get_robustcov_results(CovType::Hc1, None)?;
    /// assert!((hc1.bse[1] - 0.036_731_942_6).abs() < 1e-9);
    /// assert!(hc1.use_t); // inherited from the plain fit
    ///
    /// // Python: res.get_robustcov_results(cov_type="HC1", use_t=False)
    /// let hc1_z = res.get_robustcov_results(CovType::Hc1, Some(false))?;
    /// assert_eq!(hc1_z.bse, hc1.bse);
    /// assert!(!hc1_z.use_t);
    /// assert!(hc1.pvalues[0] > hc1_z.pvalues[0]);
    ///
    /// // Back to the classical covariance (the use_t of `hc1_z` is kept).
    /// let classic = hc1_z.get_robustcov_results(CovType::NonRobust, Some(true))?;
    /// assert_eq!(classic.bse, res.bse);
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_robustcov_results(&self, cov_type: CovType, use_t: Option<bool>) -> Result<Self> {
        if let CovType::Hac {
            use_correction: true,
            ..
        } = cov_type
            && self.nobs <= self.wexog.ncols() as f64
        {
            return Err(Error::InvalidInput(format!(
                "HAC with use_correction needs nobs > number of columns, got nobs={} and {} columns",
                self.nobs,
                self.wexog.ncols()
            )));
        }
        if cov_type == CovType::Cluster {
            return Err(Error::InvalidInput(
                "CovType::Cluster needs the group labels: use get_robustcov_results_cluster, \
                 get_robustcov_results_cluster_2groups or fit_cluster"
                    .into(),
            ));
        }
        let mut res = self.clone();
        res.cov_type = cov_type;
        res.use_t = use_t.unwrap_or(self.use_t);
        // statsmodels builds a new results instance, which has no df_resid_inference.
        res.df_resid_inference = None;
        res.cov_params = match cov_type {
            CovType::NonRobust => &self.normalized_cov_params * self.scale,
            _ => self.sandwich(cov_type)?,
        };
        (res.fvalue, res.f_pvalue) = if cov_type == CovType::NonRobust {
            self.classic_f
        } else {
            res.robust_f_test()?
        };
        res.update_inference()?;
        Ok(res)
    }

    /// Cluster-robust covariance with one group label per observation, like
    /// `get_robustcov_results(cov_type="cluster", groups=groups, use_correction=...,
    /// df_correction=...)` in statsmodels (`sandwich_covariance.cov_cluster`).
    ///
    /// `groups` are labels of any type that is `Eq + Hash` (integers, strings, ...), one per
    /// observation, in the order of the rows. The covariance is
    /// `(X'X)^-1 (sum_g s_g s_g') (X'X)^-1`, where `s_g` is the sum of `x_i u_i` over the
    /// observations of cluster `g` (`X` and `u` are the whitened design and residuals, so
    /// WLS and GLS use their transformed data, as statsmodels does). With
    /// `options.use_correction` it is multiplied by `g / (g - 1) * (nobs - 1) / (nobs - k)`.
    /// With `options.df_correction` the distributions of the inference use `g - 1` degrees
    /// of freedom, see [`df_resid_inference`](Self::df_resid_inference); as in statsmodels
    /// this also applies to the F test behind `fvalue` and `f_pvalue` (which are computed
    /// as after reading `fvalue` first) whether `use_t` is true or not. `options.use_t`
    /// `None` keeps the `use_t` of `self`.
    ///
    /// Errors: `groups` of a length other than `nobs`; fewer than two clusters (statsmodels
    /// raises `ZeroDivisionError` with `use_correction` and otherwise returns a
    /// covariance that is zero up to rounding, since the scores of one cluster sum to zero
    /// by the normal equations); `use_correction` with `nobs <= k` (`ZeroDivisionError`
    /// or a negative factor in statsmodels).
    ///
    /// One difference: statsmodels raises in `np.bincount` for integer labels of `int64`
    /// that are negative (and works for the other integer types); labels of any value are
    /// accepted here.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::{ClusterOptions, CovType, Ols};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9, 22.4, 23.5,
    /// ]);
    /// let model = Ols::new(y, add_constant(&x))?;
    /// let res = model.fit()?;
    /// let groups = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
    ///
    /// // Python: res.get_robustcov_results("cluster", groups=groups)
    /// let cl = res.get_robustcov_results_cluster(&groups, &ClusterOptions::new())?;
    /// assert_eq!(cl.cov_type, CovType::Cluster);
    /// assert!(cl.use_t); // inherited from the plain fit
    /// assert_eq!(cl.df_resid_inference, Some(3.0)); // 4 clusters - 1
    /// assert_eq!(cl.df_resid, 10.0); // unchanged
    ///
    /// // Python: sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    /// let fit = model.fit_cluster(&groups, &ClusterOptions::new())?;
    /// assert!(!fit.use_t); // fit(cov_type=...) uses the normal distribution
    /// assert_eq!(fit.bse, cl.bse);
    ///
    /// // Fewer than two clusters, or groups of the wrong length, are errors.
    /// assert!(res.get_robustcov_results_cluster(&[0; 12], &ClusterOptions::new()).is_err());
    /// assert!(res.get_robustcov_results_cluster(&groups[..11], &ClusterOptions::new()).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_robustcov_results_cluster<G: Eq + Hash>(
        &self,
        groups: &[G],
        options: &ClusterOptions,
    ) -> Result<Self> {
        let (ids, n_groups) = self.cluster_ids(groups, "groups")?;
        self.check_cluster_options(options)?;
        let cov = self.cov_cluster(&ids, n_groups, options.use_correction);
        self.with_cluster_cov(cov, n_groups, options)
    }

    /// Two-way cluster-robust covariance, like `get_robustcov_results(cov_type="cluster",
    /// groups=np.column_stack([groups0, groups1]), ...)` in statsmodels
    /// (`sandwich_covariance.cov_cluster_2groups`).
    ///
    /// The covariance is `cov0 + cov1 - cov01`, the one-way covariances of the first
    /// clustering, of the second one and of their intersection (each pair of labels is a
    /// cluster), each with its own small-sample correction. It need not be positive
    /// definite: a negative variance gives a NaN standard error, as in statsmodels.
    /// `df_resid_inference` is the smaller number of clusters of the two clusterings minus
    /// one. The errors are those of
    /// [`get_robustcov_results_cluster`](Self::get_robustcov_results_cluster), for each of
    /// the two clusterings.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::regression::{ClusterOptions, Ols};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9, 22.4, 23.5,
    /// ]);
    /// let res = Ols::new(y, add_constant(&x))?.fit()?;
    /// let firm = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    /// let year = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    ///
    /// // Python: res.get_robustcov_results("cluster", groups=np.column_stack([firm, year]))
    /// let cl = res.get_robustcov_results_cluster_2groups(&firm, &year, &ClusterOptions::new())?;
    /// assert_eq!(cl.df_resid_inference, Some(2.0)); // min(3 firms, 4 years) - 1
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_robustcov_results_cluster_2groups<G0: Eq + Hash, G1: Eq + Hash>(
        &self,
        groups0: &[G0],
        groups1: &[G1],
        options: &ClusterOptions,
    ) -> Result<Self> {
        let (ids0, n0) = self.cluster_ids(groups0, "groups0")?;
        let (ids1, n1) = self.cluster_ids(groups1, "groups1")?;
        self.check_cluster_options(options)?;
        let mut pair_ids: HashMap<(usize, usize), usize> = HashMap::new();
        let ids01: Vec<usize> = ids0
            .iter()
            .zip(&ids1)
            .map(|(a, b)| {
                let next = pair_ids.len();
                *pair_ids.entry((*a, *b)).or_insert(next)
            })
            .collect();
        let n01 = pair_ids.len();
        let uc = options.use_correction;
        let cov = self.cov_cluster(&ids0, n0, uc) + self.cov_cluster(&ids1, n1, uc)
            - self.cov_cluster(&ids01, n01, uc);
        self.with_cluster_cov(cov, n0.min(n1), options)
    }

    /// Integer cluster ids (0..g) of `labels` and the number of clusters `g`; an error unless
    /// there is one label per observation and there are at least two clusters.
    fn cluster_ids<G: Eq + Hash>(&self, labels: &[G], what: &str) -> Result<(Vec<usize>, usize)> {
        let n = self.wexog.nrows();
        if labels.len() != n {
            return Err(Error::InvalidInput(format!(
                "{what} needs one label per observation: got {} labels for {n} observations",
                labels.len()
            )));
        }
        let mut seen: HashMap<&G, usize> = HashMap::new();
        let ids: Vec<usize> = labels
            .iter()
            .map(|l| {
                let next = seen.len();
                *seen.entry(l).or_insert(next)
            })
            .collect();
        if seen.len() < 2 {
            return Err(Error::InvalidInput(format!(
                "{what} needs at least 2 clusters, got {}",
                seen.len()
            )));
        }
        Ok((ids, seen.len()))
    }

    fn check_cluster_options(&self, options: &ClusterOptions) -> Result<()> {
        let k = self.wexog.ncols();
        if options.use_correction && self.nobs <= k as f64 {
            return Err(Error::InvalidInput(format!(
                "cluster covariance with use_correction needs nobs > number of columns, got \
                 nobs={} and {k} columns",
                self.nobs
            )));
        }
        Ok(())
    }

    /// `cov_cluster`: `A (sum_g s_g s_g') A` with `A = (X'X)^-1`, `s_g` the cluster sums of
    /// the scores `x_i u_i`, and the small-sample correction. Since `A x_i u_i` is
    /// column `i` of `pinv(X) diag(u)`, the sums are taken over those well-conditioned
    /// columns (as for HAC).
    fn cov_cluster(&self, ids: &[usize], n_groups: usize, use_correction: bool) -> DMatrix<f64> {
        let k = self.pinv_wexog.nrows();
        let mut sums = DMatrix::<f64>::zeros(k, n_groups);
        for (i, &g) in ids.iter().enumerate() {
            let u = self.wresid[i];
            let mut col = sums.column_mut(g);
            col += self.pinv_wexog.column(i) * u;
        }
        let mut cov = &sums * sums.transpose();
        if use_correction {
            let g = n_groups as f64;
            let kk = self.wexog.ncols() as f64;
            cov *= g / (g - 1.0) * ((self.nobs - 1.0) / (self.nobs - kk));
        }
        cov
    }

    /// The results with the covariance `cov` of `n_groups` clusters (or the smaller of two
    /// clusterings).
    fn with_cluster_cov(
        &self,
        cov: DMatrix<f64>,
        n_groups: usize,
        options: &ClusterOptions,
    ) -> Result<Self> {
        let mut res = self.clone();
        res.cov_type = CovType::Cluster;
        res.use_t = options.use_t.unwrap_or(self.use_t);
        res.df_resid_inference = options.df_correction.then_some(n_groups as f64 - 1.0);
        res.cov_params = cov;
        (res.fvalue, res.f_pvalue) = res.robust_f_test()?;
        res.update_inference()?;
        Ok(res)
    }

    /// Sandwich covariance for HC0-HC3 and HAC.
    fn sandwich(&self, cov_type: CovType) -> Result<DMatrix<f64>> {
        let n = self.wexog.nrows();
        // Leverage h_ii = x_i' (X'X)^-1 x_i = (X pinv(X))_ii, computed without
        // forming the badly conditioned (X'X)^-1.
        let hat_diag = || -> DVector<f64> {
            DVector::from_iterator(
                n,
                (0..n).map(|i| {
                    self.wexog
                        .row(i)
                        .dot(&self.pinv_wexog.column(i).transpose())
                }),
            )
        };
        // HC2 and HC3 divide the squared residual by a power of `1 - h_ii`. A leverage
        // that is 1 within its rounding error has a rounding-noise residual and a
        // `1 - h_ii` of either sign, so the weight is noise (a negative one makes the
        // covariance indefinite). Such an observation is treated as leverage exactly 1,
        // as statsmodels does when `1 - h_ii` rounds to 0: the divisor is 0.
        let one_minus_h = || -> DVector<f64> {
            let bound = LEVERAGE_ROUNDING * f64::EPSILON * self.cond_kept.max(1.0);
            hat_diag().map(|h| if 1.0 - h <= bound { 0.0 } else { 1.0 - h })
        };
        let hc = |scale: DVector<f64>| -> DMatrix<f64> {
            let mut scaled = self.pinv_wexog.clone();
            for (mut col, s) in scaled.column_iter_mut().zip(scale.iter()) {
                col *= *s;
            }
            scaled * self.pinv_wexog.transpose()
        };
        let sq = self.wresid.map(|e| e * e);
        Ok(match cov_type {
            CovType::NonRobust | CovType::Cluster => unreachable!("handled by the caller"),
            CovType::Hc0 => hc(sq),
            CovType::Hc1 => hc(sq * (self.nobs / self.df_resid)),
            CovType::Hc2 => hc(sq.component_div(&one_minus_h())),
            CovType::Hc3 => hc(sq.component_div(&one_minus_h().map(|d| d * d))),
            CovType::Hac {
                maxlags,
                use_correction,
            } => {
                // A * S * A with S = sum_l w_l (xu_l' xu_0 + transpose) and
                // xu = X * resid. Since A X' = pinv(X), A xu' = pinv(X) diag(resid) =: g,
                // so the sandwich is built from g, which is far better conditioned than A.
                let mut g = self.pinv_wexog.clone();
                for (mut col, e) in g.column_iter_mut().zip(self.wresid.iter()) {
                    col *= *e;
                }
                let mut cov = &g * g.transpose();
                for lag in 1..=maxlags.min(n.saturating_sub(1)) {
                    let w = 1.0 - lag as f64 / (maxlags as f64 + 1.0);
                    let lagged = g.columns(lag, n - lag) * g.columns(0, n - lag).transpose();
                    cov += (&lagged + lagged.transpose()) * w;
                }
                if use_correction {
                    let k = self.wexog.ncols() as f64;
                    cov *= self.nobs / (self.nobs - k);
                }
                cov
            }
        })
    }

    /// Wald F-test that all slopes are zero using the current `cov_params`,
    /// the definition statsmodels uses for `fvalue` when the covariance is robust.
    fn robust_f_test(&self) -> Result<(f64, f64)> {
        // statsmodels returns NaN when the constant is implicit (no `const_idx`).
        if self.k_constant == 1 && self.const_idx.is_none() {
            return Ok((f64::NAN, f64::NAN));
        }
        let idx: Vec<usize> = (0..self.params.len())
            .filter(|i| Some(*i) != self.const_idx)
            .collect();
        let q = idx.len();
        if q == 0 {
            return Ok((f64::NAN, f64::NAN));
        }
        let b = DVector::from_iterator(q, idx.iter().map(|&i| self.params[i]));
        let v = DMatrix::from_fn(q, q, |i, j| self.cov_params[(idx[i], idx[j])]);
        if v.iter().any(|e| !e.is_finite()) {
            return Ok((f64::NAN, f64::NAN));
        }
        // Like `wald_test`: `pinv` of the covariance of the restrictions, and the
        // number of restrictions is lowered to its rank when it is singular (a
        // rank-deficient design gives a singular covariance; inverting it would
        // return garbage).
        let svd = crate::linalg::svd(&v)?;
        let smax = svd.singular_values.max();
        let rank_tol = smax * q as f64 * f64::EPSILON;
        let rank = svd
            .singular_values
            .iter()
            .filter(|s| **s > rank_tol)
            .count();
        if rank == 0 {
            return Ok((f64::NAN, f64::NAN));
        }
        let v_pinv = svd.pseudo_inverse(1e-15 * smax).map_err(la)?;
        let f = b.dot(&(v_pinv * &b)) / rank as f64;
        let dist = FisherSnedecor::new(rank as f64, self.df_inference()).map_err(la)?;
        Ok((f, f_sf(&dist, f)))
    }
}
