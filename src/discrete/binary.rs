//! Logit and Probit models, after `statsmodels.discrete.discrete_model`.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ChiSquared, Continuous, ContinuousCDF, Normal};

use super::margins::{self, DiscreteMargins, MargeffOptions, MarginsInput};
use crate::error::{Error, Result};
use crate::stats::contrast::{
    self, Constraint, Inference, LinearConstraint, MultiCompResult, TTestPairwiseOptions,
    TTestResults, WaldOptions, WaldTestResults, WaldTestTermsOptions, WaldTestTermsResults,
    linear_constraint,
};
use crate::tools::ModelNames;

/// Maximum number of Newton iterations (`maxiter=35` in statsmodels).
const MAXITER: usize = 35;
/// Convergence tolerance on the largest absolute parameter change (`tol=1e-8`).
const TOL: f64 = 1e-8;
/// Ridge added to the diagonal of the (per-observation averaged) Hessian, as in
/// statsmodels' Newton solver (`ridge_factor=1e-10`).
const RIDGE: f64 = 1e-10;
/// Smallest value passed to `ln` in the Probit log-likelihood (`np.finfo(float).eps`).
const FLOAT_EPS: f64 = f64::EPSILON;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Logit,
    Probit,
}

#[derive(Debug, Clone)]
struct BinaryModel {
    y: DVector<f64>,
    x: DMatrix<f64>,
    kind: Kind,
    names: ModelNames,
}

/// Logit model, mirroring `statsmodels.api.Logit(y, X)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]).
///
/// Like statsmodels, `Logit` also accepts a fractional response in `[0, 1]`. The
/// estimates are then the quasi-maximum-likelihood ones (the score is `X'(y - p)`).
/// statsmodels' `llf` is `sum(ln Lambda(q x'b))` with `q = 2y - 1`, which is not the
/// binomial log-likelihood, and its `llnull` is the maximum of that same function over
/// a constant (not the value at the sample mean), so `llnull` can be above `llf` and
/// `llr` negative. `llnull` is computed the same way here.
///
/// When no maximum exists (every response is at least 0.5, or every one is at most 0.5)
/// statsmodels returns the supremum, `ln(0.5)` times the number of responses equal to
/// 0.5, and so does ferrometrics. With no response equal to 0.5 (for example rates
/// below 0.5) that is 0: the fit is still fine, but `llnull = 0`, `llr` is negative,
/// `llr_pvalue` is 1 and `prsquared` is infinite, as in statsmodels. [`Probit`]
/// accepts only 0 and 1.
///
/// ```
/// use ferrometrics::discrete::{Logit, Probit};
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: r = sm.Logit(y, sm.add_constant(np.arange(6.0))).fit(disp=False)
/// let x = DMatrix::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
/// let y = DVector::from_vec(vec![0.0, 0.25, 0.5, 1.0, 0.25, 0.0]);
/// let r = Logit::new(y.clone(), x.clone())?.fit()?;
/// assert!((r.llf - -3.656_408_653_461_414).abs() < 1e-9);
/// assert!((r.llnull - -3.556_113_284_5).abs() < 1e-9); // above llf
/// assert!((r.llr - -0.200_590_737_9).abs() < 1e-8);
/// // Python: sm.Probit(y, X) raises "endog must be binary, either 0 or 1"
/// assert!(Probit::new(y, x).is_err());
/// # Ok(())
/// # }
/// ```
///
/// # Examples
///
/// ```
/// use ferrometrics::discrete::Logit;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = sm.Logit(y, sm.add_constant(x)).fit()
/// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
/// ]);
/// let res = Logit::new(y, add_constant(&x))?.fit()?;
/// assert!(res.converged);
/// assert!((res.params[1] - 0.592_559_521_1).abs() < 1e-7);
/// assert!((res.bse[1] - 0.316_476_659_6).abs() < 1e-7);
/// assert!((res.llf - -5.027_135_214_5).abs() < 1e-7);
/// assert!((res.prsquared - 0.395_614_746_4).abs() < 1e-7);
/// assert!(res.llr_pvalue < 0.05);
///
/// // A constant response (all 0 or all 1) is an error here.
/// let zeros = DVector::from_element(12, 0.0);
/// assert!(Logit::new(zeros, add_constant(&x)).is_err());
/// # Ok(())
/// # }
/// ```
///
/// If the classes can be separated perfectly the maximum likelihood estimate
/// does not exist. Fitting still returns `Ok`, as statsmodels does, so check
/// [`BinaryResults::perfect_separation`] and [`BinaryResults::converged`].
#[derive(Debug, Clone)]
pub struct Logit(BinaryModel);

/// Probit model, mirroring `statsmodels.api.Probit(y, X)`.
///
/// `x` must already contain an intercept column if one is wanted
/// (see [`crate::tools::add_constant`]).
///
/// # Examples
///
/// ```
/// use ferrometrics::discrete::Probit;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = sm.Probit(y, sm.add_constant(x)).fit()
/// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
/// ]);
/// let res = Probit::new(y, add_constant(&x))?.fit()?;
/// assert!((res.params[1] - 0.358_299_387_7).abs() < 1e-7);
/// assert!((res.bse[1] - 0.174_473_249_3).abs() < 1e-7);
/// assert!((res.llf - -4.960_575_339_95).abs() < 1e-7);
///
/// // Python: res.conf_int(alpha=0.05); normal quantiles
/// let (lower, upper) = res.conf_int(0.05)?;
/// assert!(lower[1] < res.params[1] && res.params[1] < upper[1]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Probit(BinaryModel);

/// Fitted Logit or Probit model. Field names follow `BinaryResults` in statsmodels.
///
/// `llr_pvalue` is NaN for an intercept-free or intercept-only design with no
/// slopes (`df_model == 0`), as in statsmodels.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BinaryResults {
    /// Maximum likelihood estimates.
    pub params: DVector<f64>,
    /// Standard errors of `params`.
    pub bse: DVector<f64>,
    /// `params / bse` (z statistics).
    pub tvalues: DVector<f64>,
    /// Two-sided p-values from the standard normal distribution.
    pub pvalues: DVector<f64>,
    /// Covariance matrix of `params`: the inverse of the negative Hessian.
    pub cov_params: DMatrix<f64>,
    /// Number of observations.
    pub nobs: f64,
    /// Model degrees of freedom: `rank(X) - 1`.
    pub df_model: f64,
    /// Residual degrees of freedom: `nobs - rank(X)`.
    pub df_resid: f64,
    /// Log-likelihood at the estimates.
    pub llf: f64,
    /// Log-likelihood of the intercept-only model.
    pub llnull: f64,
    /// McFadden pseudo R-squared: `1 - llf / llnull`.
    pub prsquared: f64,
    /// Likelihood ratio statistic: `2 (llf - llnull)`.
    pub llr: f64,
    /// p-value of `llr` from a chi-squared distribution with `df_model` degrees of freedom.
    pub llr_pvalue: f64,
    /// Akaike information criterion: `-2 (llf - (df_model + 1))`.
    pub aic: f64,
    /// Bayesian information criterion: `-2 llf + ln(nobs) (df_model + 1)`.
    pub bic: f64,
    /// Whether the Newton iteration met the tolerance within the iteration limit.
    pub converged: bool,
    /// Number of Newton iterations performed.
    pub iterations: usize,
    /// Perfect separation or perfect prediction was detected.
    ///
    /// This is the condition behind the `PerfectSeparationWarning` of
    /// statsmodels 0.14: after any Newton iteration, every fitted probability
    /// was within `1e-8` of the observed response
    /// (`np.allclose(predict(params) - endog, 0)`). The maximum likelihood
    /// estimate then does not exist; `params` and `bse` are finite but depend on
    /// where the iteration stopped, and are usually not meaningful. Like
    /// statsmodels, fitting still returns `Ok`; check this flag (and
    /// `converged`) before using the estimates.
    pub perfect_separation: bool,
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
    /// Logit or Probit, for the marginal effects.
    kind: Kind,
    /// The design matrix of the model (`model.exog`), for the marginal effects.
    exog: DMatrix<f64>,
}

macro_rules! binary_model {
    ($name:ident, $kind:expr) => {
        impl $name {
            /// Create a model. `y` must lie in the unit interval, as in statsmodels.
            ///
            /// [`Probit`] accepts only 0 and 1 (statsmodels: "endog must be binary,
            /// either 0 or 1"). [`Logit`] also accepts fractional responses; see
            /// [`Logit`] for how its null log-likelihood is then defined.
            ///
            /// Divergence from statsmodels: a constant response of all zeros or all
            /// ones is rejected with [`Error::InvalidInput`]. statsmodels fits it
            /// (without convergence) and reports an infinite `prsquared`. A fractional
            /// [`Logit`] response is fitted like in statsmodels (see [`Logit`]).
            pub fn new(y: DVector<f64>, x: DMatrix<f64>) -> Result<Self> {
                BinaryModel::new(y, x, $kind).map(Self)
            }

            /// Name the response and the columns of the design matrix, like the
            /// `endog_names` / `exog_names` statsmodels derives from a formula.
            /// The names are carried by the fitted results.
            pub fn with_names(
                mut self,
                endog_name: impl Into<String>,
                exog_names: Vec<String>,
            ) -> Result<Self> {
                self.0.names = ModelNames::checked(endog_name, exog_names, &self.0.x)?;
                Ok(self)
            }

            /// Names of the response and of the design matrix columns.
            pub fn names(&self) -> &ModelNames {
                &self.0.names
            }

            /// Attach the fitted formula design; its columns must be those of the names.
            pub(crate) fn with_design_info(mut self, info: crate::formula::DesignInfo) -> Self {
                debug_assert_eq!(info.column_names(), self.0.names.exog.as_slice());
                self.0.names.design_info = Some(info);
                self
            }

            /// Fit by Newton-Raphson starting from zeros (`maxiter=35`, `tol=1e-8`).
            pub fn fit(&self) -> Result<BinaryResults> {
                self.0.fit()
            }
        }
    };
}

binary_model!(Logit, Kind::Logit);
binary_model!(Probit, Kind::Probit);

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal parameters are valid")
}

/// `ln(1 / (1 + exp(-z)))` without overflow.
fn log_logistic(z: f64) -> f64 {
    if z >= 0.0 {
        -(-z).exp().ln_1p()
    } else {
        z - z.exp().ln_1p()
    }
}

/// `llnull` of a Logit model with a fractional response, `None` for a 0/1 response.
///
/// statsmodels' `llnull` fits the constant-only `Logit` with Nelder-Mead, and the BFGS
/// call after it cannot move (its gradient `y - Lambda(c)` is not the gradient of the
/// objective `sum(ln Lambda(q c))`, `q = 2y - 1`, once `y` is fractional). So `llnull`
/// is the maximum over `c` of that objective, to the precision of Nelder-Mead
/// (`xtol=ftol=1e-4`): statsmodels' `llnull` was below the maximum by a relative
/// 1.3e-10 at most in a sweep of 386 random responses (6 to 1000 observations), and by
/// 1.7e-9 (absolute) at most on the parity fixtures. `llr` inherits twice that absolute error.
/// The objective is concave in `c`, with derivative `sum(q Lambda(-q c))`.
///
/// When all `q` are `>= 0` (or all `<= 0`) there is no finite maximum. Nelder-Mead then
/// expands without bound and statsmodels returns the supremum, `ln(0.5)` times the
/// number of responses equal to 0.5.
fn null_loglike_fractional(y: &DVector<f64>) -> Option<f64> {
    if y.iter().all(|&v| v == 0.0 || v == 1.0) {
        return None;
    }
    let q: Vec<f64> = y.iter().map(|v| 2.0 * v - 1.0).collect();
    // `0.0 +` turns the -0.0 of `0 * ln(0.5)` into +0.0, so that `prsquared` is +inf, not -inf.
    let supremum = |q: &[f64]| 0.0 + q.iter().filter(|&&v| v == 0.0).count() as f64 * 0.5_f64.ln();
    if q.iter().all(|&v| v >= 0.0) || q.iter().all(|&v| v <= 0.0) {
        return Some(supremum(&q));
    }
    // d/dc sum(ln Lambda(q c)) = sum(q / (1 + exp(q c))), decreasing in c.
    let slope = |c: f64| q.iter().map(|&v| v / (1.0 + (v * c).exp())).sum::<f64>();
    let (mut lo, mut hi) = (0.0_f64, 0.0_f64);
    let mut width = 1.0;
    if slope(0.0) > 0.0 {
        hi = width;
        while slope(hi) > 0.0 && width < 1e300 {
            lo = hi;
            width *= 2.0;
            hi = width;
        }
    } else if slope(0.0) < 0.0 {
        lo = -width;
        while slope(lo) < 0.0 && width < 1e300 {
            hi = lo;
            width *= 2.0;
            lo = -width;
        }
    }
    // Bisection on the sign of the slope down to adjacent floats.
    for _ in 0..2000 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if slope(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = 0.5 * (lo + hi);
    Some(q.iter().map(|&v| log_logistic(v * c)).sum())
}

impl BinaryModel {
    fn new(y: DVector<f64>, x: DMatrix<f64>, kind: Kind) -> Result<Self> {
        crate::validate::check_design(&y, &x)?;
        if y.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(Error::InvalidInput(
                "endog must be in the unit interval".into(),
            ));
        }
        // statsmodels BinaryModel: `np.any(endog != np.round(endog))` unless the
        // subclass sets `_continuous_ok` (Logit does, Probit does not). Within [0, 1]
        // that is every value other than 0 and 1.
        if kind == Kind::Probit && y.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(Error::InvalidInput(
                "endog must be binary, either 0 or 1".into(),
            ));
        }
        let ysum = y.sum();
        if ysum == 0.0 || ysum == y.len() as f64 {
            return Err(Error::InvalidInput(
                "endog is constant (all zeros or all ones): the model is perfectly \
                 predicted and the null log-likelihood is 0, so the pseudo R-squared is undefined"
                    .into(),
            ));
        }
        let names = ModelNames::default_for(&x);
        Ok(Self { y, x, kind, names })
    }

    /// Fitted probabilities `cdf(X params)`, like `predict` in statsmodels.
    fn predict(&self, params: &DVector<f64>) -> DVector<f64> {
        let xb = &self.x * params;
        match self.kind {
            Kind::Logit => xb.map(|z| 1.0 / (1.0 + (-z).exp())),
            Kind::Probit => {
                let n = std_normal();
                xb.map(|z| n.cdf(z))
            }
        }
    }

    /// statsmodels' `_check_perfect_pred`: `np.allclose(predict(params) - endog, 0)`,
    /// i.e. every absolute difference is at most `atol = 1e-8`.
    fn is_perfect_prediction(&self, params: &DVector<f64>) -> bool {
        self.predict(params)
            .iter()
            .zip(self.y.iter())
            .all(|(p, y)| (p - y).abs() <= 1e-8)
    }

    fn loglike(&self, params: &DVector<f64>) -> f64 {
        let xb = &self.x * params;
        match self.kind {
            Kind::Logit => self
                .y
                .iter()
                .zip(xb.iter())
                .map(|(y, xb)| log_logistic((2.0 * y - 1.0) * xb))
                .sum(),
            Kind::Probit => {
                let n = std_normal();
                self.y
                    .iter()
                    .zip(xb.iter())
                    .map(|(y, xb)| n.cdf((2.0 * y - 1.0) * xb).clamp(FLOAT_EPS, 1.0).ln())
                    .sum()
            }
        }
    }

    fn score(&self, params: &DVector<f64>) -> DVector<f64> {
        let xb = &self.x * params;
        let resid = match self.kind {
            Kind::Logit => DVector::from_fn(self.y.len(), |i, _| {
                self.y[i] - 1.0 / (1.0 + (-xb[i]).exp())
            }),
            Kind::Probit => {
                let n = std_normal();
                DVector::from_fn(self.y.len(), |i, _| {
                    let q = 2.0 * self.y[i] - 1.0;
                    q * n.pdf(q * xb[i]) / n.cdf(q * xb[i])
                })
            }
        };
        self.x.transpose() * resid
    }

    /// Hessian of the log-likelihood (negative definite).
    fn hessian(&self, params: &DVector<f64>) -> DMatrix<f64> {
        let xb = &self.x * params;
        let w = match self.kind {
            Kind::Logit => DVector::from_fn(self.y.len(), |i, _| {
                let p = 1.0 / (1.0 + (-xb[i]).exp());
                p * (1.0 - p)
            }),
            Kind::Probit => {
                let n = std_normal();
                DVector::from_fn(self.y.len(), |i, _| {
                    let q = 2.0 * self.y[i] - 1.0;
                    let l = q * n.pdf(q * xb[i]) / n.cdf(q * xb[i]);
                    l * (l + xb[i])
                })
            }
        };
        let mut xw = self.x.clone();
        for (i, mut row) in xw.row_iter_mut().enumerate() {
            row *= w[i];
        }
        -(self.x.transpose() * xw)
    }

    fn fit(&self) -> Result<BinaryResults> {
        let (n, k) = self.x.shape();
        let nobs = n as f64;
        let svd = crate::linalg::svd(&self.x)?;
        // numpy.linalg.matrix_rank tolerance.
        let rank_tol = svd.singular_values.max() * n.max(k) as f64 * f64::EPSILON;
        crate::linalg::check_scale(&svd.singular_values, rank_tol, "design matrix")?;
        let rank = svd.rank(rank_tol);
        if n <= rank {
            return Err(Error::InsufficientObservations { nobs: n, rank });
        }

        // statsmodels' Newton solver works on the per-observation average objective
        // and adds a small ridge to the Hessian; the fixed point is unaffected.
        let mut params = DVector::zeros(k);
        let mut old = DVector::from_element(k, f64::INFINITY);
        let mut iterations = 0;
        let mut perfect_separation = false;
        while iterations < MAXITER && (&params - &old).iter().any(|d| d.abs() > TOL) {
            let mut h = -self.hessian(&params) / nobs;
            for i in 0..k {
                h[(i, i)] += RIDGE;
            }
            let g = self.score(&params) / nobs;
            let step = h
                .lu()
                .solve(&g)
                .ok_or_else(|| Error::LinAlg("singular Hessian in Newton step".into()))?;
            old = params.clone();
            params += step;
            if params.iter().any(|v| !v.is_finite()) {
                return Err(Error::LinAlg(
                    "non-finite parameters in Newton iteration (perfect separation?)".into(),
                ));
            }
            // statsmodels runs its perfect-prediction check as a callback after
            // every Newton iteration.
            perfect_separation |= self.is_perfect_prediction(&params);
            iterations += 1;
        }
        let converged = iterations < MAXITER;

        // LU with partial pivoting, as `numpy.linalg.inv` in statsmodels. Not `try_inverse`:
        // for 2 to 4 rows nalgebra uses the explicit cofactor formulas, which lose more digits
        // (tests/parity_discrete_binary.rs, `logit_ill_conditioned_four_parameters`).
        let cov_params = (-self.hessian(&params))
            .lu()
            .try_inverse()
            .ok_or_else(|| Error::LinAlg("singular Hessian at the solution".into()))?;
        let bse = cov_params.diagonal().map(f64::sqrt);
        if bse.iter().any(|v| !v.is_finite()) {
            return Err(Error::LinAlg(
                "the covariance of the estimates is not positive definite \
                 (collinear design or no finite maximum likelihood estimate)"
                    .into(),
            ));
        }
        let tvalues = params.component_div(&bse);
        let normal = std_normal();
        let pvalues = tvalues.map(|z| 2.0 * normal.cdf(-z.abs()));

        let llf = self.loglike(&params);
        // For a 0/1 response the intercept-only MLE is the sample mean, so llnull has a
        // closed form. A fractional Logit response needs the constant-only fit of the
        // objective that statsmodels' `llnull` optimizes.
        let ysum = self.y.sum();
        let llnull = match null_loglike_fractional(&self.y) {
            Some(v) => v,
            None => {
                let p = ysum / nobs;
                let xlogy = |a: f64, b: f64| if a == 0.0 { 0.0 } else { a * b.ln() };
                xlogy(ysum, p) + xlogy(nobs - ysum, 1.0 - p)
            }
        };

        let df_model = rank as f64 - 1.0;
        let df_resid = nobs - rank as f64;
        let llr = 2.0 * (llf - llnull);
        let llr_pvalue = if df_model > 0.0 {
            ChiSquared::new(df_model)
                .map_err(|e| Error::LinAlg(e.to_string()))?
                .sf(llr)
        } else {
            f64::NAN
        };
        let k_params = df_model + 1.0;

        Ok(BinaryResults {
            params,
            bse,
            tvalues,
            pvalues,
            cov_params,
            nobs,
            df_model,
            df_resid,
            llf,
            llnull,
            prsquared: 1.0 - llf / llnull,
            llr,
            llr_pvalue,
            aic: -2.0 * (llf - k_params),
            bic: -2.0 * llf + nobs.ln() * k_params,
            converged,
            iterations,
            perfect_separation,
            endog_name: self.names.endog.clone(),
            exog_names: self.names.exog.clone(),
            design_info: self.names.design_info.clone(),
            kind: self.kind,
            exog: self.x.clone(),
        })
    }
}

impl BinaryResults {
    fn inference(&self) -> Inference<'_> {
        Inference {
            params: &self.params,
            cov_params: &self.cov_params,
            df_resid: self.df_resid,
            // statsmodels discrete results use the normal and chi-squared distributions.
            use_t: false,
        }
    }

    /// One Wald test per term of the formula, like statsmodels'
    /// `res.wald_test_terms()`: for each term (all the columns of a categorical factor or an
    /// interaction together) the joint test that its coefficients are zero, in the order of
    /// the columns. The statistics are chi-squared, as statsmodels' discrete models use the normal distribution. The terms come from
    /// [`design_info`](Self::design_info); without a formula design every parameter is its
    /// own term, named by `exog_names`, as in statsmodels. See
    /// [`wald_test_terms_with`](Self::wald_test_terms_with) for `skip_single`,
    /// `combine_terms` and `extra_constraints`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::stats::contrast::WaldDistribution;
    /// use ferrometrics::formula::{Column, DataFrame, logit};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float(y)),
    ///     ("x", Column::float((0..18).map(|i| 0.1 * f64::from(i)))),
    ///     ("g", Column::categorical(["a", "b", "c"].repeat(6))),
    /// ])?;
    /// let res = logit("y ~ C(g) + x", &df)?.fit()?;
    ///
    /// // Python: res.wald_test_terms(scalar=True).table  (chi2: discrete models use the normal)
    /// let wt = res.wald_test_terms()?;
    /// assert_eq!(wt.distribution, WaldDistribution::ChiSquared);
    /// let g = &wt.table[1];
    /// assert_eq!((g.name.as_str(), g.df_constraint, g.df_denom), ("C(g)", 2, None));
    /// assert!((g.statistic - 4.369_533_492).abs() < 1e-6);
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
    /// use ferrometrics::formula::{Column, DataFrame, logit};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    /// let df = DataFrame::from_columns([
    ///     ("y", Column::float(y)),
    ///     ("x", Column::float((0..18).map(|i| 0.1 * f64::from(i)))),
    ///     ("g", Column::categorical(["a", "b", "c"].repeat(6))),
    /// ])?;
    /// let res = logit("y ~ C(g) + x", &df)?.fit()?;
    ///
    /// // Python: res.t_test_pairwise("C(g)").result_frame  (z tests)
    /// let pw = res.t_test_pairwise("C(g)")?;
    /// assert!(!pw.use_t);
    /// let ca = &pw.result_frame[1];
    /// assert_eq!(ca.name, "c-a");
    /// assert!((ca.coef - 3.380_806_572_5).abs() < 1e-6);
    /// assert!((ca.pvalue_corrected[0] - 0.105_794_169_6).abs() < 1e-6);
    /// // x is numeric: there are no levels to compare.
    /// assert!(res.t_test_pairwise("x").is_err());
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

    /// z-tests of linear restrictions `r_matrix * params = q`, one per row, like
    /// `t_test` in statsmodels. Logit and Probit results use the normal distribution
    /// (`use_t` is false), so `tvalue` is a z statistic unless `use_t = Some(true)` asks
    /// for the t distribution with `df_resid` degrees of freedom.
    ///
    /// `use_t = Some(true)` switches `tvalue` to the t distribution, as `t_test(use_t=True)`
    /// does in statsmodels. The standard errors are those of `cov_params` (the inverse of
    /// the negative Hessian). See [`RegressionResults::t_test`](crate::regression::RegressionResults::t_test)
    /// for the arguments and the errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::discrete::Logit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Logit::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.t_test([[0, 1]])
    /// let t = res.t_test(&DMatrix::from_row_slice(1, 2, &[0.0, 1.0]), None, None)?;
    /// assert!((t.effect[0] - res.params[1]).abs() < 1e-12);
    /// assert!((t.pvalue[0] - res.pvalues[1]).abs() < 1e-12);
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
    /// `cov_p` in statsmodels. See
    /// [`RegressionResults::t_test_with`](crate::regression::RegressionResults::t_test_with).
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
    /// statsmodels: [`wald_test`](Self::wald_test) with the F distribution and
    /// `df_resid` as the denominator degrees of freedom.
    pub fn f_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
    ) -> Result<WaldTestResults> {
        self.wald_test(r_matrix, q, Some(true))
    }

    /// [`f_test`](Self::f_test) with the options `cov_p` and `invcov`. See
    /// [`RegressionResults::f_test_with`](crate::regression::RegressionResults::f_test_with).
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

    /// Wald test of the joint hypothesis `r_matrix * params = q`, like `wald_test` in
    /// statsmodels. Logit and Probit results default to the chi-squared distribution
    /// (`use_f = None` means `false`); `use_f = Some(true)` gives the F test with
    /// `df_resid` denominator degrees of freedom.
    /// See [`RegressionResults::wald_test`](crate::regression::RegressionResults::wald_test)
    /// for the statistic, the degrees of freedom and the differences from statsmodels.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::discrete::Probit;
    /// use ferrometrics::stats::contrast::WaldDistribution;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.wald_test([[0, 1]], scalar=True)
    /// let w = res.wald_test(&DMatrix::from_row_slice(1, 2, &[0.0, 1.0]), None, None)?;
    /// assert_eq!(w.distribution, WaldDistribution::ChiSquared);
    /// // For one restriction the chi-squared statistic is the squared z value.
    /// assert!((w.statistic - res.tvalues[1].powi(2)).abs() < 1e-9);
    /// # Ok(())
    /// # }
    /// ```
    pub fn wald_test(
        &self,
        r_matrix: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
    ) -> Result<WaldTestResults> {
        self.wald_test_with(r_matrix, q, use_f, &WaldOptions::new())
    }

    /// [`wald_test`](Self::wald_test) with the options `cov_p`, `invcov` and
    /// `df_constraints` ([`WaldOptions`]). See
    /// [`RegressionResults::wald_test_with`](crate::regression::RegressionResults::wald_test_with).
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
    /// use ferrometrics::discrete::Probit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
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
    /// use ferrometrics::discrete::Probit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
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
    /// use ferrometrics::discrete::Probit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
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
    /// use ferrometrics::discrete::Probit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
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

    fn margins_input(&self) -> MarginsInput<'_> {
        MarginsInput {
            kind: self.kind,
            exog: &self.exog,
            params: &self.params,
            cov_params: &self.cov_params,
            exog_names: &self.exog_names,
        }
    }

    /// Marginal effects, like statsmodels' `res.get_margeff(at, method, atexog, dummy,
    /// count)` ([`MargeffOptions`]): one effect per non-constant column of the design, with
    /// standard errors by the delta method, z statistics, p-values and confidence intervals
    /// ([`DiscreteMargins`]).
    ///
    /// [`MargeffAt::Overall`](crate::discrete::MargeffAt::Overall) averages the effect over the observations; `Mean`, `Median` and
    /// `Zero` evaluate it at one point. The standard errors use `cov_params` and the
    /// derivative of the effects with respect to the parameters, which statsmodels takes with
    /// complex steps (exact to rounding) and which is analytic here. With `dummy` or `count`
    /// the effect of a binary or count column is a discrete change of the prediction
    /// ([`MargeffOptions::dummy`](crate::discrete::MargeffOptions::dummy), [`MargeffOptions::count`](crate::discrete::MargeffOptions::count)).
    ///
    /// `Err` for [`MargeffAt::All`](crate::discrete::MargeffAt::All) (statsmodels has no inference for it; use
    /// [`get_margeff_all`](Self::get_margeff_all)), for `dummy` or `count` with `Eyex`,
    /// `Dyex`, `Median` or `Zero` (statsmodels: "not allowed for discrete variables"), for an
    /// `atexog` that does not fit the design, and when an effect or standard error is not
    /// finite (statsmodels returns NaN or inf there, for example when a Probit prediction
    /// underflows to 0 under an `ey` method), or when a nonzero effect has a zero standard
    /// error (an edited, degenerate `cov_params`; statsmodels gives an infinite z).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::discrete::{AtExog, Logit, MargeffAt, MargeffMethod, MargeffOptions};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let d = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    /// let x = DMatrix::from_fn(12, 2, |i, j| if j == 0 { (i + 1) as f64 } else { d[i] });
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Logit::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: m = res.get_margeff(); m.margeff, m.margeff_se, m.pvalues
    /// let m = res.get_margeff(&MargeffOptions::new())?;
    /// assert_eq!(m.names, ["x1", "x2"]); // the constant has no effect
    /// assert!((m.margeff[0] - 0.087_569_49).abs() < 1e-8);
    /// assert!((m.margeff_se[0] - 0.014_590_71).abs() < 1e-8);
    /// assert!((m.pvalues[1] - 0.407_264_513).abs() < 1e-8);
    ///
    /// // Python: res.get_margeff(at='mean', method='eydx', dummy=True)
    /// let opts = MargeffOptions::new()
    ///     .at(MargeffAt::Mean)
    ///     .method(MargeffMethod::Eydx)
    ///     .dummy(true);
    /// let m = res.get_margeff(&opts)?;
    /// assert_eq!(m.dummy_idx, Some(vec![2]));
    /// assert!((m.margeff[1] - -0.717_880_52).abs() < 1e-7);
    /// assert!((m.margeff_se[1] - 0.952_553_07).abs() < 1e-7);
    ///
    /// // Python: res.get_margeff(atexog={1: 6.0})
    /// let at6 = MargeffOptions::new().atexog(AtExog::Columns(vec![(1, DVector::from_element(1, 6.0))]));
    /// assert!((res.get_margeff(&at6)?.margeff[0] - 0.151_950_93).abs() < 1e-8);
    ///
    /// // Python: res.get_margeff().summary_frame()
    /// let frame = res.get_margeff(&MargeffOptions::new())?.summary_frame(0.05)?;
    /// assert!((frame[0].conf_int_low - 0.058_972).abs() < 1e-6);
    ///
    /// // Python: "zero not allowed for discrete variables"
    /// assert!(res.get_margeff(&MargeffOptions::new().at(MargeffAt::Zero).dummy(true)).is_err());
    /// // Python: at='all' has no standard errors
    /// assert!(res.get_margeff(&MargeffOptions::new().at(MargeffAt::All)).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_margeff(&self, opts: &MargeffOptions) -> Result<DiscreteMargins> {
        margins::get_margeff(&self.margins_input(), opts)
    }

    /// The marginal effects at each observation, statsmodels'
    /// `res.get_margeff(at='all', ...).margeff`: one row per observation (or per row of an
    /// [`AtExog::Array`](crate::discrete::AtExog::Array)) and one column per non-constant
    /// column of the design. statsmodels computes no standard errors for them.
    ///
    /// `opts.at` must be [`MargeffAt::All`](crate::discrete::MargeffAt::All); the other options are those of
    /// [`get_margeff`](Self::get_margeff), with the same errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::discrete::{MargeffAt, MargeffOptions, Probit};
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let d = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    /// let x = DMatrix::from_fn(12, 2, |i, j| if j == 0 { (i + 1) as f64 } else { d[i] });
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Probit::new(y, add_constant(&x))?.fit()?;
    ///
    /// // Python: res.get_margeff(at='all').margeff
    /// let all = res.get_margeff_all(&MargeffOptions::new().at(MargeffAt::All))?;
    /// assert_eq!(all.shape(), (12, 2));
    /// assert!((all[(0, 0)] - 0.029_441_029_77).abs() < 1e-8);
    /// assert!((all[(1, 1)] - -0.022_228_058_62).abs() < 1e-8);
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_margeff_all(&self, opts: &MargeffOptions) -> Result<DMatrix<f64>> {
        margins::get_margeff_all(&self.margins_input(), opts)
    }

    /// Confidence intervals for the parameters, like `conf_int(alpha)`
    /// (normal quantiles). Returns `(lower, upper)`. `alpha` must be strictly
    /// between 0 and 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::discrete::Logit;
    /// use ferrometrics::tools::add_constant;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
    /// let y = DVector::from_vec(vec![
    ///     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    /// ]);
    /// let res = Logit::new(y, add_constant(&x))?.fit()?;
    /// // Python: res.conf_int(alpha=0.05)
    /// let (lower, upper) = res.conf_int(0.05)?;
    /// let half = 1.959_963_984_540_054 * res.bse[1];
    /// assert!((upper[1] - lower[1] - 2.0 * half).abs() < 1e-9);
    /// # Ok(())
    /// # }
    /// ```
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        crate::validate::check_alpha(alpha)?;
        let q = std_normal().inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.bse * q;
        Ok((&self.params - &half, &self.params + &half))
    }
}
