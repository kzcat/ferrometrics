//! Tests of linear restrictions on the parameters (`statsmodels.stats.contrast.ContrastResults`).
//!
//! The tests themselves are methods of the results types:
//! [`RegressionResults::t_test`](crate::regression::RegressionResults::t_test),
//! [`f_test`](crate::regression::RegressionResults::f_test) and
//! [`wald_test`](crate::regression::RegressionResults::wald_test), and the same three on
//! [`GlmResults`](crate::genmod::GlmResults) and
//! [`BinaryResults`](crate::discrete::BinaryResults) (Logit and Probit). Each has a `_with`
//! variant that takes the options `cov_p`, `invcov` and `df_constraints`
//! ([`WaldOptions`]). This module holds what they return.
//!
//! A restriction is a matrix `R` (one row per restriction, one column per parameter) and
//! optionally a vector `q`; the null hypothesis is `R * params = q`, with `q = 0` when it
//! is not given. This is the `r_matrix` and `(R, q)` form of statsmodels.
//!
//! statsmodels also takes a constraint string such as `"x1 = x2, x3 = 0"`, a dictionary or a
//! list of strings and turns it into `(R, q)` with `patsy.DesignInfo(names).linear_constraint`.
//! [`linear_constraint`] is that function (a [`Constraint`] in, a [`LinearConstraint`] with
//! `coefs` and `constants` out), and each results type has `t_test_constraint`,
//! `f_test_constraint`, `wald_test_constraint` and `linear_constraint` methods that use the
//! `exog_names` of the results as the names. They are new methods next to the matrix ones
//! (the signatures of `t_test`, `f_test` and `wald_test` are unchanged), because a string,
//! a dictionary and a matrix are different types in Rust where one Python argument takes them
//! all; the `_with` variants take the options `cov_p`, `invcov` and `df_constraints`, and a
//! constraint reaches them through `linear_constraint`:
//! `res.t_test_with(&lc.coefs, Some(&lc.constants), None, Some(&cov_p))`.
//!
//! Tests per formula term are methods of the same results types too: `wald_test_terms`
//! (one joint Wald test per term, [`WaldTestTermsOptions`], [`WaldTestTermsResults`]) and
//! `t_test_pairwise` (all pairwise differences between the levels of a categorical term with
//! a multiple-testing correction, [`TTestPairwiseOptions`], [`MultiCompResult`]). They read the
//! terms from the `design_info` that the models fitted by the
//! [`formula`](crate::formula) functions keep.
//!
//! A restriction matrix with linearly dependent rows is accepted by `f_test` and
//! `wald_test`, as in statsmodels: the number of restrictions (`df_num`) is then the rank of
//! `R V R'` (see [`WaldTestResults::df_num`]).
//!
//! ```
//! use ferrometrics::regression::Ols;
//! use ferrometrics::tools::add_constant;
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
//! let y = DVector::from_vec(vec![
//!     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
//! ]);
//! let res = Ols::new(y, add_constant(&x))?.fit()?;
//!
//! // Python: res.t_test(([[0, 1]], [2.0]))   # H0: slope = 2
//! let r = DMatrix::from_row_slice(1, 2, &[0.0, 1.0]);
//! let t = res.t_test(&r, Some(&DVector::from_vec(vec![2.0])), None)?;
//! assert!(t.pvalue[0] > 0.5);
//!
//! // Python: res.f_test(np.eye(2))   # all parameters are zero
//! let f = res.f_test(&DMatrix::identity(2, 2), None)?;
//! assert_eq!(f.df_num, 2.0);
//! assert!(f.pvalue < 1e-6);
//! # Ok(())
//! # }
//! ```

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, FisherSnedecor, Normal, StudentsT};

use crate::error::{Error, Result};

pub use super::constraint::{Constraint, ConstraintKey, LinearConstraint, linear_constraint};
pub use super::term_tests::{
    MultiCompResult, MultiCompRow, TTestPairwiseOptions, WaldTestTermsOptions,
    WaldTestTermsResults, WaldTestTermsRow,
};
pub(crate) use super::term_tests::{t_test_pairwise, wald_test_terms};

/// Result of a `t_test`: one row per restriction.
///
/// `statsmodels` returns this as `ContrastResults`; the field names follow it
/// (`effect`, `sd`, `tvalue`, `pvalue`, `df_denom`). When the test uses the normal
/// distribution (`use_t` false) `tvalue` is a z statistic.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TTestResults {
    /// `R * params`, the estimate of each restricted combination.
    pub effect: DVector<f64>,
    /// Standard error of each `effect`, from the results' own covariance.
    pub sd: DVector<f64>,
    /// `(effect - q) / sd`. statsmodels replaces `1 / sd` by 0 when `sd` is 0, so such a
    /// restriction has `tvalue` 0; `tvalue` is NaN where `sd` is NaN.
    pub tvalue: DVector<f64>,
    /// Two-sided p-value from the t distribution with `df_denom` degrees of freedom, or
    /// from the standard normal distribution when `use_t` is false. NaN where `tvalue` is.
    pub pvalue: DVector<f64>,
    /// Residual degrees of freedom of the model.
    pub df_denom: f64,
    /// Whether the t distribution (`true`) or the normal distribution (`false`) was used.
    pub use_t: bool,
}

impl TTestResults {
    /// Confidence intervals for the restricted combinations, like `conf_int(alpha)` on
    /// `ContrastResults`. Returns `(lower, upper)`; `alpha = 0.05` gives 95% intervals.
    /// `alpha` must be strictly between 0 and 1.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        crate::validate::check_alpha(alpha)?;
        let p = 1.0 - alpha / 2.0;
        let q = if self.use_t {
            StudentsT::new(0.0, 1.0, self.df_denom)
                .map_err(la)?
                .inverse_cdf(p)
        } else {
            Normal::new(0.0, 1.0).map_err(la)?.inverse_cdf(p)
        };
        let half = &self.sd * q;
        Ok((&self.effect - &half, &self.effect + &half))
    }
}

/// Reference distribution of a Wald test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WaldDistribution {
    /// The statistic is divided by the number of restrictions and compared with an F
    /// distribution.
    F,
    /// The statistic is compared with a chi-squared distribution.
    ChiSquared,
}

/// Result of an `f_test` or `wald_test` (`ContrastResults` with an F or chi-squared
/// statistic in statsmodels).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WaldTestResults {
    /// The F statistic (`fvalue` in statsmodels) or the chi-squared statistic.
    pub statistic: f64,
    /// Upper-tail probability of `statistic`.
    pub pvalue: f64,
    /// Distribution that gives `pvalue`.
    pub distribution: WaldDistribution,
    /// Number of restrictions. If their covariance `R V R'` is singular this is its rank, as
    /// in statsmodels (which emits a `ValueWarning`; there is no warning channel here, so
    /// compare `df_num` with the number of rows of `R`). That happens for a design that is
    /// rank deficient and for a restriction matrix with linearly dependent rows. For the
    /// chi-squared test statsmodels calls it `df_denom`.
    pub df_num: f64,
    /// Residual degrees of freedom of the model for the F test, `None` for chi-squared.
    pub df_denom: Option<f64>,
}

/// The options of `wald_test` and `f_test` beyond the restrictions: `cov_p`, `invcov` and
/// `df_constraints` of statsmodels. `scalar` has no counterpart, the statistic is always a
/// number.
///
/// ```
/// use ferrometrics::stats::contrast::WaldOptions;
/// use nalgebra::DMatrix;
///
/// // Python: res.wald_test(R, cov_p=cov, df_constraints=2, scalar=True)
/// let opts = WaldOptions::new()
///     .cov_p(DMatrix::identity(2, 2))
///     .df_constraints(2);
/// assert_eq!(opts.df_constraints, Some(2));
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct WaldOptions {
    /// An alternative covariance of the parameters (`k x k`), used instead of the one of
    /// the results and not rescaled. `None`: the covariance of the results.
    pub cov_p: Option<DMatrix<f64>>,
    /// The inverse covariance of the restrictions, a `J x J` matrix for `J` restrictions.
    /// The statistic is `(R b - q)' invcov (R b - q)`, with `J` as the number of
    /// restrictions unless `df_constraints` is given. Exclusive with `cov_p`.
    pub invcov: Option<DMatrix<f64>>,
    /// The number of restrictions to use as the degrees of freedom, instead of `J` or the
    /// rank of the covariance of the restrictions. Must be positive.
    pub df_constraints: Option<usize>,
}

impl WaldOptions {
    /// No options: the covariance of the results and the number of restrictions from the
    /// matrix.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn from_parts(cov_p: Option<&DMatrix<f64>>, invcov: Option<&DMatrix<f64>>) -> Self {
        Self {
            cov_p: cov_p.cloned(),
            invcov: invcov.cloned(),
            df_constraints: None,
        }
    }

    /// Set `cov_p`, the covariance of the parameters.
    pub fn cov_p(mut self, cov_p: DMatrix<f64>) -> Self {
        self.cov_p = Some(cov_p);
        self
    }

    /// Set `invcov`, the inverse covariance of the restrictions.
    pub fn invcov(mut self, invcov: DMatrix<f64>) -> Self {
        self.invcov = Some(invcov);
        self
    }

    /// Set `df_constraints`, the number of restrictions.
    pub fn df_constraints(mut self, df_constraints: usize) -> Self {
        self.df_constraints = Some(df_constraints);
        self
    }
}

fn la(e: impl ToString) -> Error {
    Error::LinAlg(e.to_string())
}

/// What a test needs from a fitted model.
pub(crate) struct Inference<'a> {
    pub params: &'a DVector<f64>,
    /// Covariance of `params`, the one behind `bse`.
    pub cov_params: &'a DMatrix<f64>,
    pub df_resid: f64,
    /// Whether the model's inference is based on the t distribution.
    pub use_t: bool,
}

/// Check `R` and `q` against the model and return `q` (zeros if absent).
fn check_restrictions(
    m: &Inference<'_>,
    r_matrix: &DMatrix<f64>,
    q: Option<&DVector<f64>>,
) -> Result<DVector<f64>> {
    let k_params = m.params.len();
    if k_params == 0 {
        return Err(Error::InvalidInput("the model has no parameters".into()));
    }
    // The result structs have public fields: do not trust them to be consistent.
    if m.cov_params.shape() != (k_params, k_params) {
        return Err(Error::InvalidInput(format!(
            "cov_params must be square with one row per parameter, got {}x{} for {} parameters",
            m.cov_params.nrows(),
            m.cov_params.ncols(),
            k_params
        )));
    }
    if r_matrix.nrows() == 0 {
        return Err(Error::InvalidInput(
            "r_matrix must have at least one row".into(),
        ));
    }
    if r_matrix.ncols() != k_params {
        return Err(Error::InvalidInput(format!(
            "r_matrix and params are not aligned: r_matrix has {} columns, the model has {} parameters",
            r_matrix.ncols(),
            k_params
        )));
    }
    crate::validate::check_finite("r_matrix", r_matrix.as_slice())?;
    match q {
        None => Ok(DVector::zeros(r_matrix.nrows())),
        Some(q) => {
            if q.len() != r_matrix.nrows() {
                return Err(Error::InvalidInput(format!(
                    "r_matrix and q must have the same number of rows, got {} and {}",
                    r_matrix.nrows(),
                    q.len()
                )));
            }
            crate::validate::check_finite("q", q.as_slice())?;
            Ok(q.clone())
        }
    }
}

/// Two-sided p-value of a statistic, NaN in and NaN out (statrs panics on NaN).
fn two_sided_p(use_t: bool, df: f64, t: f64) -> Result<f64> {
    if t.is_nan() {
        return Ok(f64::NAN);
    }
    Ok(if use_t {
        2.0 * StudentsT::new(0.0, 1.0, df).map_err(la)?.sf(t.abs())
    } else {
        2.0 * Normal::new(0.0, 1.0).map_err(la)?.sf(t.abs())
    })
}

/// A covariance given by the caller: `k x k` and finite.
fn check_cov_p(m: &Inference<'_>, name: &str, cov: &DMatrix<f64>) -> Result<()> {
    let k = m.params.len();
    if cov.shape() != (k, k) {
        return Err(Error::InvalidInput(format!(
            "{name} must be {k}x{k} (one row and column per parameter), got {}x{}",
            cov.nrows(),
            cov.ncols()
        )));
    }
    crate::validate::check_finite(name, cov.as_slice())
}

pub(crate) fn t_test(
    m: &Inference<'_>,
    r_matrix: &DMatrix<f64>,
    q: Option<&DVector<f64>>,
    use_t: Option<bool>,
    cov_p: Option<&DMatrix<f64>>,
) -> Result<TTestResults> {
    let q = check_restrictions(m, r_matrix, q)?;
    if let Some(c) = cov_p {
        check_cov_p(m, "cov_p", c)?;
    }
    let use_t = use_t.unwrap_or(m.use_t);
    let effect = r_matrix * m.params;
    let cov_r = r_matrix * cov_p.unwrap_or(m.cov_params) * r_matrix.transpose();
    let sd = cov_r.diagonal().map(f64::sqrt);
    // statsmodels `recipr`: 1 / x for x > 0, 0 for x <= 0 (so a zero standard error gives
    // a t value of 0), NaN stays NaN.
    let tvalue = (&effect - &q).zip_map(&sd, |e, s| {
        let recip = if s.is_nan() {
            f64::NAN
        } else if s > 0.0 {
            1.0 / s
        } else {
            0.0
        };
        e * recip
    });
    let mut pvalue = DVector::zeros(tvalue.len());
    for (p, t) in pvalue.iter_mut().zip(tvalue.iter()) {
        *p = two_sided_p(use_t, m.df_resid, *t)?;
    }
    Ok(TTestResults {
        effect,
        sd,
        tvalue,
        pvalue,
        df_denom: m.df_resid,
        use_t,
    })
}

pub(crate) fn wald_test(
    m: &Inference<'_>,
    r_matrix: &DMatrix<f64>,
    q: Option<&DVector<f64>>,
    use_f: Option<bool>,
    opts: &WaldOptions,
) -> Result<WaldTestResults> {
    let q = check_restrictions(m, r_matrix, q)?;
    let use_f = use_f.unwrap_or(m.use_t);
    if opts.cov_p.is_some() && opts.invcov.is_some() {
        return Err(Error::InvalidInput(
            "give cov_p or invcov, not both (statsmodels ignores cov_p when invcov is given)"
                .into(),
        ));
    }
    if opts.df_constraints == Some(0) {
        return Err(Error::InvalidInput(
            "df_constraints must be positive".into(),
        ));
    }
    if let Some(c) = &opts.cov_p {
        check_cov_p(m, "cov_p", c)?;
    }
    // No check of the rank of `R`: like statsmodels, a restriction matrix with dependent rows
    // (a duplicated or redundant restriction) goes on, and the rank of `R V R'` below lowers
    // the number of restrictions.
    let n_restrictions = r_matrix.nrows();
    let rbq = r_matrix * m.params - &q;
    // The inverse covariance of the restrictions, and the number of restrictions J.
    let (inv, j) = if let Some(invcov) = &opts.invcov {
        if invcov.shape() != (n_restrictions, n_restrictions) {
            return Err(Error::InvalidInput(format!(
                "invcov must be {n_restrictions}x{n_restrictions} (one row and column per restriction), got {}x{}",
                invcov.nrows(),
                invcov.ncols()
            )));
        }
        crate::validate::check_finite("invcov", invcov.as_slice())?;
        (invcov.clone(), n_restrictions)
    } else {
        let cov_r = r_matrix * opts.cov_p.as_ref().unwrap_or(m.cov_params) * r_matrix.transpose();
        if cov_r.iter().any(|v| v.is_nan()) {
            return Err(Error::InvalidInput(
                "the covariance of the restrictions R V R' is NaN (cov_params holds NaN, as with a leverage-one observation in HC2 or HC3)"
                    .into(),
            ));
        }
        if cov_r.iter().any(|v| v.is_infinite()) {
            return Err(Error::NonFinite);
        }
        // numpy: `pinv(cov)` with rcond 1e-15 and `matrix_rank(cov)` with its default tolerance.
        let svd = crate::linalg::svd(&cov_r)?;
        let smax = svd.singular_values.max();
        let rank_tol = smax * n_restrictions as f64 * f64::EPSILON;
        let rank_cov = svd
            .singular_values
            .iter()
            .filter(|s| **s > rank_tol)
            .count();
        let j = rank_cov.min(n_restrictions);
        if rank_cov == 0 && opts.df_constraints.is_none() {
            // statsmodels: `pinv` of a zero matrix is zero, so the quadratic form is 0 (NaN
            // when the restriction values hold a non-finite number) and there are no degrees
            // of freedom left. The F statistic divides by them (0 / 0 = NaN); the chi-squared
            // statistic does not, so it is 0 with a NaN p-value.
            let w = if rbq.iter().all(|v| v.is_finite()) {
                0.0
            } else {
                f64::NAN
            };
            return Ok(WaldTestResults {
                statistic: if use_f { f64::NAN } else { w },
                pvalue: f64::NAN,
                distribution: if use_f {
                    WaldDistribution::F
                } else {
                    WaldDistribution::ChiSquared
                },
                df_num: 0.0,
                df_denom: use_f.then_some(m.df_resid),
            });
        }
        (svd.pseudo_inverse(1e-15 * smax).map_err(la)?, j)
    };
    // `df_constraints` overrides the number of restrictions.
    let j = opts.df_constraints.unwrap_or(j) as f64;
    let w = rbq.dot(&(inv * &rbq));
    if use_f {
        let f = w / j;
        let pvalue = if f.is_nan() {
            f64::NAN
        } else {
            FisherSnedecor::new(j, m.df_resid).map_err(la)?.sf(f)
        };
        Ok(WaldTestResults {
            statistic: f,
            pvalue,
            distribution: WaldDistribution::F,
            df_num: j,
            df_denom: Some(m.df_resid),
        })
    } else {
        Ok(WaldTestResults {
            statistic: w,
            pvalue: super::chi2_sf(w, j)?,
            distribution: WaldDistribution::ChiSquared,
            df_num: j,
            df_denom: None,
        })
    }
}

/// `t_test` with a constraint string, dictionary or tuple: `DesignInfo(names).linear_constraint`
/// first, then the matrix form.
pub(crate) fn t_test_constraint(
    m: &Inference<'_>,
    names: &[String],
    constraint: Constraint,
    use_t: Option<bool>,
) -> Result<TTestResults> {
    let lc = linear_constraint(names, constraint)?;
    t_test(m, &lc.coefs, Some(&lc.constants), use_t, None)
}

/// `wald_test` with a constraint string, dictionary or tuple.
pub(crate) fn wald_test_constraint(
    m: &Inference<'_>,
    names: &[String],
    constraint: Constraint,
    use_f: Option<bool>,
) -> Result<WaldTestResults> {
    let lc = linear_constraint(names, constraint)?;
    wald_test(
        m,
        &lc.coefs,
        Some(&lc.constants),
        use_f,
        &WaldOptions::new(),
    )
}
