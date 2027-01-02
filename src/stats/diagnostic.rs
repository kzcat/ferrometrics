//! Regression diagnostics (`statsmodels.stats.diagnostic`).

use nalgebra::{DMatrix, DVector};

use super::chi2_sf;
use super::contrast::WaldTestResults;
use crate::error::{Error, Result};
use crate::regression::{CovType, Ols};

/// Result of a heteroskedasticity test ([`het_breuschpagan`], [`het_white`],
/// [`het_arch`]): the Lagrange multiplier statistic and the F statistic of the
/// auxiliary regression, each with its p-value.
///
/// All four fields are finite. Where statsmodels would return NaN because the
/// auxiliary regression is degenerate (for example all residuals are zero or the
/// squared residuals are constant), the test functions return an error instead.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HetTestResult {
    /// Lagrange multiplier statistic (`lm`).
    pub lm: f64,
    /// p-value of the Lagrange multiplier test (`lm_pvalue`).
    pub lm_pvalue: f64,
    /// F statistic of the hypothesis that the error variance does not depend on x (`fvalue`).
    pub fvalue: f64,
    /// p-value of the F statistic (`f_pvalue`).
    pub f_pvalue: f64,
}

/// Largest negative LM or F statistic accepted as rounding noise of an
/// auxiliary R-squared that is zero in exact arithmetic, per observation.
const NEGATIVE_STAT_TOL: f64 = 1e-9;

/// The statistics are finite and not negative; otherwise the auxiliary
/// regression is degenerate.
fn finite_result(r: HetTestResult, name: &str, nobs: usize) -> Result<HetTestResult> {
    let floor = -NEGATIVE_STAT_TOL * nobs as f64;
    if r.lm < floor || r.fvalue < floor {
        // A negative R-squared with a constant in the design means the constant
        // fell below the pseudo-inverse cut-off, for example when the other
        // columns are 1e15 times larger. statsmodels returns the negative
        // statistic; a chi-squared or F statistic cannot be negative.
        return Err(Error::InvalidInput(format!(
            "the {name} auxiliary regression gives a negative statistic (LM {}, F {}): the \
             constant is lost to rounding, usually because the columns of exog differ in \
             scale by more than about 1e15; rescale them",
            r.lm, r.fvalue
        )));
    }
    if [r.lm, r.lm_pvalue, r.fvalue, r.f_pvalue]
        .iter()
        .all(|v| v.is_finite())
    {
        Ok(r)
    } else {
        Err(Error::InvalidInput(format!(
            "the {name} auxiliary regression is degenerate (for example all residuals are \
             zero, the squared residuals are constant, or exog is rank deficient)"
        )))
    }
}

/// Same requirement as statsmodels' `_check_het_test`: at least two columns,
/// one of which is a non-zero constant.
fn check_het_test(x: &DMatrix<f64>, resid: &DVector<f64>, name: &str) -> Result<()> {
    if x.nrows() != resid.len() {
        return Err(Error::DimensionMismatch {
            y: resid.len(),
            x: x.nrows(),
        });
    }
    if x.nrows() == 0 {
        return Err(Error::InvalidInput(format!(
            "{name} test needs at least one observation"
        )));
    }
    if resid.iter().chain(x.iter()).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let has_const = x.column_iter().any(|c| {
        let first = c[0];
        first != 0.0 && c.iter().all(|v| *v == first)
    });
    if !has_const || x.ncols() < 2 {
        return Err(Error::InvalidInput(format!(
            "{name} test requires exog to have at least two columns where one is a constant"
        )));
    }
    Ok(())
}

/// Breusch-Pagan Lagrange multiplier test for heteroskedasticity,
/// like `statsmodels.stats.diagnostic.het_breuschpagan`.
///
/// `resid` are the residuals of a regression and `exog_het` the variables
/// suspected of driving the error variance; it must contain a constant column.
/// With `robust = true` (the statsmodels default) the Koenker studentized
/// version is used; with `false` the original normal-theory version. Unlike
/// statsmodels, `robust` has no default value here and must be passed.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::diagnostic::het_breuschpagan;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: lm, lm_p, f, f_p = het_breuschpagan(res.resid, res.model.exog)
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let exog = add_constant(&x);
/// let res = Ols::new(y, exog.clone())?.fit()?;
/// let bp = het_breuschpagan(&res.resid, &exog, true)?;
/// assert!((bp.lm - 2.400_518_589_2).abs() < 1e-7);
/// assert!((bp.lm_pvalue - 0.121_295_034_7).abs() < 1e-7);
/// assert!((bp.fvalue - 2.527_034_106_1).abs() < 1e-7);
///
/// // Python: het_breuschpagan(res.resid, res.model.exog, robust=False)
/// let bp = het_breuschpagan(&res.resid, &exog, false)?;
/// assert!((bp.lm - 0.416_532_954_2).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
pub fn het_breuschpagan(
    resid: &DVector<f64>,
    exog_het: &DMatrix<f64>,
    robust: bool,
) -> Result<HetTestResult> {
    check_het_test(exog_het, resid, "The Breusch-Pagan")?;
    let mut y = resid.map(|r| r * r);
    if !robust {
        let mean = y.mean();
        y /= mean;
    }
    let (nobs, nvars) = exog_het.shape();
    let res = Ols::new(y.clone(), exog_het.clone())?.fit()?;
    let lm = if robust {
        nobs as f64 * res.rsquared
    } else {
        // The design has a constant, so the explained sum of squares is centered.
        let ymean = y.mean();
        let tss: f64 = y.iter().map(|v| (v - ymean).powi(2)).sum();
        (tss - res.ssr) / 2.0
    };
    finite_result(
        HetTestResult {
            lm,
            lm_pvalue: chi2_sf(lm, (nvars - 1) as f64)?,
            fvalue: res.fvalue,
            f_pvalue: res.f_pvalue,
        },
        "Breusch-Pagan",
        nobs,
    )
}

/// White's Lagrange multiplier test for heteroskedasticity,
/// like `statsmodels.stats.diagnostic.het_white`.
///
/// `exog` must contain a constant column. Squares and cross-products of its
/// columns are added automatically in the auxiliary regression.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::Ols;
/// use ferrometrics::stats::diagnostic::het_white;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: lm, lm_p, f, f_p = het_white(res.resid, res.model.exog)
/// let x = DMatrix::from_fn(10, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9,
/// ]);
/// let exog = add_constant(&x);
/// let res = Ols::new(y, exog.clone())?.fit()?;
/// let white = het_white(&res.resid, &exog)?;
/// assert!((white.lm - 3.911_954_138_4).abs() < 1e-7);
/// assert!((white.lm_pvalue - 0.141_426_225_9).abs() < 1e-7);
/// assert!((white.fvalue - 2.248_971_147_0).abs() < 1e-7);
///
/// // exog must contain a constant column.
/// assert!(het_white(&res.resid, &x).is_err());
/// # Ok(())
/// # }
/// ```
pub fn het_white(resid: &DVector<f64>, exog: &DMatrix<f64>) -> Result<HetTestResult> {
    check_het_test(exog, resid, "White's heteroskedasticity")?;
    let (nobs, k) = exog.shape();
    // Same column order as numpy.triu_indices.
    let mut pairs = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in i..k {
            pairs.push((i, j));
        }
    }
    let aux = DMatrix::from_fn(nobs, pairs.len(), |r, c| {
        let (i, j) = pairs[c];
        exog[(r, i)] * exog[(r, j)]
    });
    let y = resid.map(|r| r * r);
    let res = Ols::new(y, aux)?.fit()?;
    let lm = nobs as f64 * res.rsquared;
    finite_result(
        HetTestResult {
            lm,
            lm_pvalue: chi2_sf(lm, res.df_model)?,
            fvalue: res.fvalue,
            f_pvalue: res.f_pvalue,
        },
        "White",
        nobs,
    )
}

/// Engle's Lagrange multiplier test for autoregressive conditional
/// heteroskedasticity (ARCH), like `statsmodels.stats.diagnostic.het_arch`.
///
/// `resid` are the residuals of an estimation or a time series. The squared
/// values are regressed on a constant and their own lags `1..=nlags`; the LM
/// statistic is `(nobs - ddof) * R^2` of that regression, with `nobs` the number
/// of rows left after the first `nlags` are dropped, and its p-value uses the
/// chi-squared distribution with `nlags` degrees of freedom. `fvalue` is the
/// F statistic of the same regression.
///
/// `nlags` is the highest lag; `None` uses statsmodels' default,
/// `min(10, resid.len() / 5)`. `ddof` is the number of degrees of freedom the
/// model that produced `resid` has used (for example `p + q` for an ARMA(p, q)),
/// subtracted from the number of observations in the LM statistic; statsmodels
/// uses 0 by default. `store=True` of statsmodels has no counterpart.
///
/// Where statsmodels returns NaN or a nonsensical statistic, this function
/// returns an error: `nlags` of 0 (also the default for fewer than 5 residuals),
/// `nlags >= resid.len()`, an auxiliary regression with no residual degrees of
/// freedom, squared residuals that are constant in the rows used, a `ddof`
/// larger than the number of rows used (statsmodels gives a negative LM
/// statistic and a p-value of 1), and an auxiliary regression whose constant is
/// lost to rounding because the squared residuals reach about 1e15 (statsmodels
/// gives a negative LM and F statistic). The statistics do not depend on the
/// scale of `resid`, so pass it in units where its squares stay well below
/// 1e15: at larger squares a positive statistic can be wrong as well, in
/// statsmodels too. `nlags` and `ddof` are unsigned here, so the negative
/// values statsmodels fails on or accepts cannot be passed.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::diagnostic::het_arch;
/// use nalgebra::DVector;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: lm, lm_p, f, f_p = het_arch(resid, nlags=2)
/// let resid = DVector::from_vec(vec![
///     0.8, -1.1, 0.3, 2.4, -2.9, 1.9, -0.4, 0.2, -0.1, 0.5, -0.7, 1.6,
///     -2.2, 2.6, -1.3, 0.4, -0.2, 0.9, -1.5, 1.1,
/// ]);
/// let arch = het_arch(&resid, Some(2), 0)?;
/// assert!((arch.lm - 8.469_792_010_3).abs() < 1e-7);
/// assert!((arch.lm_pvalue - 0.014_481_316_1).abs() < 1e-7);
/// assert!((arch.fvalue - 6.665_483_077_1).abs() < 1e-7);
///
/// // Python: het_arch(resid) uses nlags = min(10, nobs // 5) = 4 here.
/// let default = het_arch(&resid, None, 0)?;
/// assert_eq!(default, het_arch(&resid, Some(4), 0)?);
/// assert!((default.lm - 11.322_477_038_6).abs() < 1e-7);
///
/// // Python: het_arch(resid, ddof=2) lowers nobs in the LM statistic only.
/// let adj = het_arch(&resid, Some(2), 2)?;
/// assert!((adj.lm - 7.528_704_009_1).abs() < 1e-7);
/// assert_eq!(adj.fvalue, arch.fvalue);
///
/// // nlags = 0 is an error here (statsmodels returns NaN).
/// assert!(het_arch(&resid, Some(0), 0).is_err());
/// # Ok(())
/// # }
/// ```
pub fn het_arch(resid: &DVector<f64>, nlags: Option<usize>, ddof: usize) -> Result<HetTestResult> {
    let n = resid.len();
    if resid.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let squared = resid.map(|r| r * r);
    if squared.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    // acorr_lm: maxlag = min(10, nobs // 5) unless given.
    let maxlag = nlags.unwrap_or_else(|| (n / 5).min(10));
    if maxlag == 0 {
        return Err(Error::InvalidInput(format!(
            "nlags must be at least 1 (the default min(10, nobs // 5) is 0 for {n} residuals)"
        )));
    }
    if maxlag >= n {
        return Err(Error::InvalidInput(format!(
            "nlags must be smaller than the number of residuals, got nlags={maxlag} and {n} residuals"
        )));
    }
    // lagmat(resid ** 2, maxlag, trim="both"): the rows left are `maxlag..n`, and
    // column `j - 1` holds the value `j` rows earlier.
    let m = n - maxlag;
    if ddof > m {
        return Err(Error::InvalidInput(format!(
            "ddof ({ddof}) must not exceed the {m} observations of the auxiliary regression \
             (statsmodels returns a negative LM statistic)"
        )));
    }
    let y = DVector::from_fn(m, |t, _| squared[maxlag + t]);
    if y.iter().all(|v| *v == y[0]) {
        return Err(Error::InvalidInput(
            "the squared residuals are constant in the rows of the auxiliary regression, so its \
             R-squared and F statistic are undefined"
                .into(),
        ));
    }
    let x = DMatrix::from_fn(m, maxlag + 1, |t, j| {
        if j == 0 { 1.0 } else { squared[maxlag + t - j] }
    });
    let res = Ols::new(y, x)?.fit()?;
    let lm = (m - ddof) as f64 * res.rsquared;
    finite_result(
        HetTestResult {
            lm,
            lm_pvalue: chi2_sf(lm, maxlag as f64)?,
            fvalue: res.fvalue,
            f_pvalue: res.f_pvalue,
        },
        "ARCH",
        m,
    )
}

/// The powers of `linear_reset`: the `power` argument of statsmodels, an
/// integer or a list of integers.
///
/// `usize`, `Vec<usize>` and `&[usize]` convert into it, so
/// `linear_reset(.., 3, ..)` and `linear_reset(.., vec![2, 4], ..)` both work.
///
/// ```
/// use ferrometrics::stats::diagnostic::ResetPower;
///
/// // Python: power=3 and power=[2, 3] are the same.
/// assert_eq!(ResetPower::from(vec![2, 3]), ResetPower::List(vec![2, 3]));
/// assert_eq!(ResetPower::from(3), ResetPower::Max(3));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResetPower {
    /// An integer `power >= 2`: the powers `2, 3, ..., power` are added.
    Max(usize),
    /// A list of distinct integers, each at least 2: these powers are added, in
    /// this order.
    List(Vec<usize>),
}

impl From<usize> for ResetPower {
    fn from(power: usize) -> Self {
        ResetPower::Max(power)
    }
}

impl From<Vec<usize>> for ResetPower {
    fn from(powers: Vec<usize>) -> Self {
        ResetPower::List(powers)
    }
}

impl From<&[usize]> for ResetPower {
    fn from(powers: &[usize]) -> Self {
        ResetPower::List(powers.to_vec())
    }
}

/// The `test_type` of `linear_reset`: which regressors the powers are taken of.
///
/// `test_type="princomp"` of statsmodels is not implemented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResetTestType {
    /// `"fitted"`: powers of the fitted values `X beta`.
    Fitted,
    /// `"exog"`: powers of the columns of `X`, except the constant and binary
    /// columns (columns whose values are all equal to the column's maximum or
    /// minimum, which includes columns with two distinct values other than 0 and 1).
    Exog,
}

/// Ramsey's RESET test for neglected nonlinearity,
/// like `statsmodels.stats.diagnostic.linear_reset`.
///
/// Fits `y ~ exog` by OLS, adds the powers `power` of the fitted values (or of
/// the non-binary columns of `exog`, see [`ResetTestType`]) to `exog`, refits
/// with the covariance `cov_type`, and tests that the added coefficients are zero
/// with the Wald test of the refit. `use_f = false` gives the chi-squared form,
/// `use_f = true` divides the statistic by the number of restrictions and uses
/// the F distribution with the residual degrees of freedom of the refit.
/// The statistic and p-value are those of statsmodels' `ContrastResults`.
///
/// statsmodels takes the OLS results `res`; here the response `y` and the design
/// `exog` of that OLS are given instead, as in [`anova_lm`](super::anova::anova_lm).
/// `power` is an integer (`3` adds the powers 2 and 3) or a list of distinct
/// integers (see [`ResetPower`]); `cov_type` is [`CovType::NonRobust`] or
/// [`CovType::Hc0`] to [`CovType::Hc3`]. [`CovType::Hac`] is an error: statsmodels
/// 0.14.6 raises a `KeyError` for `cov_type="HAC"` whatever `cov_kwargs` holds,
/// because it passes `cov_kwargs` to `OLS.fit` as a keyword argument of that name
/// instead of `cov_kwds`.
///
/// Errors: `exog` with only a constant column, `power` below 2, an empty or
/// repeated `power` list, `ResetTestType::Exog` when every column is constant or
/// binary, and everything the two OLS fits reject (for example no residual
/// degrees of freedom in the refit, where statsmodels raises a `ValueError`).
/// An augmented design with more columns than observations is rejected as well,
/// before it is built; statsmodels would fit it, and only a degenerate one (for
/// example the fitted values taking two distinct values) leaves residual degrees
/// of freedom.
///
/// # Examples
///
/// ```
/// use ferrometrics::regression::CovType;
/// use ferrometrics::stats::diagnostic::{ResetTestType, linear_reset};
/// use ferrometrics::stats::contrast::WaldDistribution;
/// use ferrometrics::tools::add_constant;
/// use nalgebra::{DMatrix, DVector};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: linear_reset(sm.OLS(y, sm.add_constant(x)).fit(), power=3, test_type="fitted")
/// let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
/// let y = DVector::from_vec(vec![
///     2.3, 3.9, 6.4, 7.7, 10.4, 11.8, 14.5, 15.7, 18.6, 19.9, 23.4, 23.9,
/// ]);
/// let exog = add_constant(&x);
/// let r = linear_reset(&y, &exog, 3, ResetTestType::Fitted, false, CovType::NonRobust)?;
/// assert_eq!(r.distribution, WaldDistribution::ChiSquared);
/// assert!((r.statistic - 0.464_533_101_4).abs() < 1e-7);
/// assert!((r.pvalue - 0.792_734_791_1).abs() < 1e-7);
///
/// // Python: linear_reset(res, power=3, use_f=True)
/// let f = linear_reset(&y, &exog, 3, ResetTestType::Fitted, true, CovType::NonRobust)?;
/// assert!((f.statistic - 0.232_266_550_7).abs() < 1e-7);
/// assert_eq!((f.df_num, f.df_denom), (2.0, Some(8.0)));
///
/// // Python: linear_reset(res, power=[2, 4], test_type="exog", use_f=True, cov_type="HC3")
/// let r = linear_reset(&y, &exog, vec![2, 4], ResetTestType::Exog, true, CovType::Hc3)?;
/// assert_eq!(r.distribution, WaldDistribution::F);
/// assert!((r.statistic - 0.397_900_033_2).abs() < 1e-7);
/// assert!((r.pvalue - 0.684_318_926_8).abs() < 1e-7);
///
/// // A design with only a constant column cannot be tested.
/// let only_const = DMatrix::from_element(12, 1, 1.0);
/// assert!(linear_reset(&y, &only_const, 3, ResetTestType::Fitted, false, CovType::NonRobust).is_err());
/// # Ok(())
/// # }
/// ```
pub fn linear_reset(
    y: &DVector<f64>,
    exog: &DMatrix<f64>,
    power: impl Into<ResetPower>,
    test_type: ResetTestType,
    use_f: bool,
    cov_type: CovType,
) -> Result<WaldTestResults> {
    if matches!(cov_type, CovType::Hac { .. }) {
        return Err(Error::InvalidInput(
            "linear_reset supports NonRobust and HC0 to HC3; statsmodels 0.14.6 raises a \
             KeyError for cov_type=\"HAC\""
                .into(),
        ));
    }
    let base = Ols::new(y.clone(), exog.clone())?.fit()?;
    let (nobs, k) = exog.shape();
    if base.k_constant > 0 && k == 1 {
        return Err(Error::InvalidInput(
            "exog contains only a constant column; the RESET test requires at least 1 \
             non-constant column"
                .into(),
        ));
    }
    let power = match power.into() {
        ResetPower::Max(p) if p < 2 => {
            return Err(Error::InvalidInput(format!("power must be >= 2, got {p}")));
        }
        ResetPower::Max(p) => {
            // Checked before the list is built: `power` may be as large as `usize`.
            if p - 1 > nobs {
                return Err(too_many_columns(nobs));
            }
            (2..=p).collect::<Vec<_>>()
        }
        ResetPower::List(list) => {
            let mut sorted = list.clone();
            sorted.sort_unstable();
            if list.is_empty() {
                return Err(Error::InvalidInput(
                    "power must contain at least one integer".into(),
                ));
            }
            if sorted.first().is_some_and(|p| *p < 2) || sorted.windows(2).any(|w| w[0] == w[1]) {
                return Err(Error::InvalidInput(
                    "power must contain distinct integers all >= 2".into(),
                ));
            }
            list
        }
    };
    let aug: DMatrix<f64> = match test_type {
        ResetTestType::Fitted => DMatrix::from_column_slice(nobs, 1, base.fittedvalues.as_slice()),
        ResetTestType::Exog => {
            // statsmodels: binary = all((exog == max) | (exog == min)) per column; the
            // constant columns are binary too.
            let keep: Vec<usize> = (0..k)
                .filter(|&j| {
                    let c = exog.column(j);
                    let (lo, hi) = (c.min(), c.max());
                    !c.iter().all(|v| *v == lo || *v == hi)
                })
                .collect();
            if keep.is_empty() {
                return Err(Error::InvalidInput(
                    "the model contains only constant or binary data".into(),
                ));
            }
            DMatrix::from_fn(nobs, keep.len(), |i, j| exog[(i, keep[j])])
        }
    };
    let added = power
        .len()
        .checked_mul(aug.ncols())
        .filter(|a| k + a <= nobs)
        .ok_or_else(|| too_many_columns(nobs))?;
    // hstack([exog] + [aug ** p for p in power])
    let aug_exog = DMatrix::from_fn(nobs, k + added, |i, c| {
        if c < k {
            exog[(i, c)]
        } else {
            let (pi, j) = ((c - k) / aug.ncols(), (c - k) % aug.ncols());
            let v = aug[(i, j)];
            match power[pi] {
                2 => v * v,
                p => v.powf(p as f64),
            }
        }
    });
    let res = Ols::new(y.clone(), aug_exog)?.fit_cov(cov_type)?;
    // np.eye(nrestr, nparams, k=nparams - nrestr): the added columns.
    let r_mat = DMatrix::from_fn(added, k + added, |i, c| f64::from(c == k + i));
    res.wald_test(&r_mat, None, Some(use_f))
}

fn too_many_columns(nobs: usize) -> Error {
    Error::InvalidInput(format!(
        "the augmented regression would have more columns than the {nobs} observations; \
         use fewer or smaller powers"
    ))
}
