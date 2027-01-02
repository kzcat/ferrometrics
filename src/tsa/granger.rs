//! Granger non-causality tests of two time series
//! (`statsmodels.tsa.stattools.grangercausalitytests`).

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::regression::{Ols, OlsResults};
use crate::stats::{chi2_sf, f_sf};

/// Which lags [`grangercausalitytests`] tests: the `maxlag` argument of statsmodels.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GrangerLags {
    /// `maxlag=k`: the lags `1..=k`, with `k` at least 1.
    UpTo(usize),
    /// `maxlag=[...]`: the listed lags, each at least 1, in the order given. A lag listed
    /// twice is tested once, at its first position (statsmodels keeps the results in a
    /// dictionary keyed by the lag).
    List(Vec<usize>),
}

/// An F test of one lag: `(F, p-value, df_denom, df_num)` in statsmodels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GrangerFTest {
    /// The F statistic.
    pub statistic: f64,
    /// Upper-tail probability of `statistic` under `F(df_num, df_denom)`.
    pub pvalue: f64,
    /// Denominator degrees of freedom: the residual degrees of freedom of the unrestricted
    /// model (`nobs - rank`, a float as in statsmodels).
    pub df_denom: f64,
    /// Numerator degrees of freedom: the lag for `ssr_ftest`; for `params_ftest` the number
    /// of restrictions, lowered to the rank of `R V R'` when the unrestricted design is
    /// rank deficient (see [`RegressionResults::f_test`](crate::regression::RegressionResults::f_test)).
    pub df_num: f64,
}

/// A chi-squared test of one lag: `(chi2, p-value, df)` in statsmodels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GrangerChi2Test {
    /// The chi-squared statistic.
    pub statistic: f64,
    /// Upper-tail probability of `statistic` under `chi2(df)`.
    pub pvalue: f64,
    /// Degrees of freedom: the lag.
    pub df: f64,
}

/// The four tests and the two fits of one lag of [`grangercausalitytests`].
///
/// The response of both fits is `x[lag.., 0]`. The columns of the restricted model
/// (`res2down` in statsmodels) are the lags `1..=lag` of the first series and a constant,
/// in that order. The unrestricted model (`res2djoint`) has the lags of the first series,
/// then the lags `1..=lag` of the second series, then the constant.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GrangerResult {
    /// The number of lags tested (the dictionary key of statsmodels).
    pub lag: usize,
    /// `result["ssr_ftest"]`: F test of the change in the sum of squared residuals.
    pub ssr_ftest: GrangerFTest,
    /// `result["ssr_chi2test"]`: chi-squared version of the same comparison,
    /// `nobs * (ssr_restricted - ssr_unrestricted) / ssr_unrestricted`.
    pub ssr_chi2test: GrangerChi2Test,
    /// `result["lrtest"]`: likelihood ratio test, `-2 (llf_restricted - llf_unrestricted)`.
    /// The statistic is a difference of two log-likelihoods, so it is `-0.0` or a few
    /// units of rounding below 0 when the second series adds nothing.
    pub lrtest: GrangerChi2Test,
    /// `result["params_ftest"]`: F test that the coefficients of the lags of the second
    /// series are zero in the unrestricted model (`res2djoint.f_test(rconstr)`).
    pub params_ftest: GrangerFTest,
    /// The restricted OLS fit (`res2down`), without the lags of the second series.
    pub restricted: OlsResults,
    /// The unrestricted OLS fit (`res2djoint`), with the lags of both series.
    pub unrestricted: OlsResults,
    /// The restriction matrix `rconstr` of `params_ftest`: `lag` rows, `2 lag + 1` columns,
    /// `[0 | I | 0]`.
    pub restriction: DMatrix<f64>,
}

/// Four tests for Granger non-causality of two time series, like
/// `grangercausalitytests(x, maxlag, addconst=True)`.
///
/// `x` has one row per observation and two columns. The null hypothesis is that the second
/// column does not Granger-cause the first: past values of the second series have no effect
/// on the first once its own past is taken into account. For each lag `p` of `maxlag` the
/// first series is regressed on `p` of its own lags and a constant (restricted model), and
/// on those and `p` lags of the second series (unrestricted model). Both fits use the
/// observations `p..n`, so the sample shrinks with the lag. The result has one
/// [`GrangerResult`] per lag, in the order of `maxlag`.
///
/// `addconst` includes a constant in both models. `addconst = false` is an error:
/// statsmodels 0.14.6 raises `NotImplementedError("Not Implemented")` for it. The `verbose`
/// printing of statsmodels is not ported; the results are returned.
///
/// Errors (where statsmodels raises): a column count other than 2; NaN or infinite values;
/// `UpTo(0)`, an empty list or a lag of 0; `addconst = false`; a sample with
/// `n <= 3 * maxlag + 1` rows, with `maxlag` the largest lag. A lagged column that is
/// constant over the observations of a lag (`InfeasibleTestError`), and a perfect fit of the
/// unrestricted model, a zero total sum of squares or `ssr / tss` below the machine epsilon
/// (`InfeasibleTestError`), are errors for the whole call, as in statsmodels, so is an OLS
/// fit that fails (for example a design at the edge of double precision).
///
/// A rank-deficient unrestricted design (for example the second series equal to the first)
/// is not an error: the fits use the pseudo-inverse, `df_denom` is `nobs - rank`, and
/// `params_ftest.df_num` is the rank of `R V R'`, as in statsmodels.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{GrangerLags, grangercausalitytests};
/// use nalgebra::DMatrix;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: grangercausalitytests(x, [1, 2], addconst=True, verbose=False)
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // Column 1 drives column 0 with a lag of one; 200 observations (the noise is hidden).
/// let n = 200;
/// let mut x = DMatrix::zeros(n, 2);
/// for t in 1..n {
///     x[(t, 1)] = 0.5 * x[(t - 1, 1)] + noise();
///     x[(t, 0)] = 0.3 * x[(t - 1, 0)] + 0.8 * x[(t - 1, 1)] + noise();
/// }
/// let res = grangercausalitytests(&x, &GrangerLags::List(vec![1, 2]), true)?;
/// assert_eq!(res.len(), 2);
///
/// // res[0] is `result[1]` in Python: `result[1][0]["ssr_ftest"]` is
/// // (F, p-value, df_denom, df_num), `result[1][1]` the two OLS fits.
/// let lag1 = &res[0];
/// assert_eq!(lag1.lag, 1);
/// assert!(lag1.ssr_ftest.pvalue < 1e-10); // column 1 Granger-causes column 0
/// assert_eq!((lag1.ssr_ftest.df_num, lag1.ssr_ftest.df_denom), (1.0, 196.0));
/// assert_eq!(lag1.unrestricted.params.len(), 3);
///
/// // Column 0 does not drive column 1: swap the columns.
/// let swapped = DMatrix::from_fn(n, 2, |i, j| x[(i, 1 - j)]);
/// let rev = grangercausalitytests(&swapped, &GrangerLags::UpTo(1), true)?;
/// assert!(rev[0].ssr_ftest.pvalue > 0.01);
///
/// // A lag of 0, or a sample that is too short for the lag, is an error.
/// assert!(grangercausalitytests(&x, &GrangerLags::UpTo(0), true).is_err());
/// assert!(grangercausalitytests(&x, &GrangerLags::UpTo(70), true).is_err());
/// # Ok(())
/// # }
/// ```
pub fn grangercausalitytests(
    x: &DMatrix<f64>,
    maxlag: &GrangerLags,
    addconst: bool,
) -> Result<Vec<GrangerResult>> {
    if x.ncols() != 2 {
        return Err(Error::InvalidInput(format!(
            "x must have two columns (the second is tested as a cause of the first), got {}",
            x.ncols()
        )));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let lags: Vec<usize> = match maxlag {
        GrangerLags::UpTo(k) => {
            if *k == 0 {
                return Err(Error::InvalidInput(
                    "maxlag must be a positive integer".into(),
                ));
            }
            // The range is built after the sample-size check: `UpTo(usize::MAX)` must not
            // allocate.
            Vec::new()
        }
        GrangerLags::List(list) => {
            if list.is_empty() || list.contains(&0) {
                return Err(Error::InvalidInput(
                    "maxlag must be a non-empty list containing only positive integers".into(),
                ));
            }
            // A dictionary keyed by the lag keeps the first position of a repeated lag.
            let mut seen = std::collections::HashSet::new();
            list.iter()
                .copied()
                .filter(|lag| seen.insert(*lag))
                .collect()
        }
    };
    let n = x.nrows();
    let largest = match maxlag {
        GrangerLags::UpTo(k) => *k,
        GrangerLags::List(_) => lags.iter().copied().max().unwrap_or(0),
    };
    if n <= largest
        .saturating_mul(3)
        .saturating_add(usize::from(addconst))
    {
        return Err(Error::InvalidInput(format!(
            "insufficient observations: {n} rows are not more than 3 * maxlag + {} for maxlag {largest}",
            usize::from(addconst)
        )));
    }
    if !addconst {
        return Err(Error::InvalidInput(
            "addconst = false is not implemented in statsmodels 0.14.6 (NotImplementedError)"
                .into(),
        ));
    }
    let lags = match maxlag {
        GrangerLags::UpTo(k) => (1..=*k).collect(),
        GrangerLags::List(_) => lags,
    };
    lags.into_iter().map(|lag| granger_one(x, lag)).collect()
}

/// One iteration of the loop of `grangercausalitytests` with a constant.
fn granger_one(x: &DMatrix<f64>, lag: usize) -> Result<GrangerResult> {
    let n = x.nrows();
    let nobs = n - lag;
    // lagmat2ds(x, lag, trim="both", dropex=1): the rows `lag..n`; the column `k` of a series
    // is its value `k` periods earlier.
    let lagged =
        |series: usize, k: usize| -> Vec<f64> { (lag..n).map(|t| x[(t - k, series)]).collect() };
    let y = DVector::from_vec(lagged(0, 0));
    let mut own = Vec::with_capacity(lag);
    let mut other = Vec::with_capacity(lag);
    for k in 1..=lag {
        own.push(lagged(0, k));
        other.push(lagged(1, k));
    }
    if own.iter().chain(other.iter()).any(|c| {
        let lo = c.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = c.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        lo == hi
    }) {
        return Err(Error::InvalidInput(
            "the x values include a column with constant values and so the test statistic \
             cannot be computed"
                .into(),
        ));
    }
    let design = |columns: &[&Vec<f64>]| -> DMatrix<f64> {
        DMatrix::from_fn(nobs, columns.len() + 1, |i, j| {
            if j < columns.len() {
                columns[j][i]
            } else {
                1.0
            }
        })
    };
    let own_cols: Vec<&Vec<f64>> = own.iter().collect();
    let joint_cols: Vec<&Vec<f64>> = own.iter().chain(other.iter()).collect();
    let restricted = Ols::new(y.clone(), design(&own_cols))?.fit()?;
    let unrestricted = Ols::new(y.clone(), design(&joint_cols))?.fit()?;

    let mean = y.mean();
    let tss: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    if tss == 0.0
        || unrestricted.ssr == 0.0
        || (1.0 - unrestricted.ssr / tss).is_nan()
        || unrestricted.ssr / tss < f64::EPSILON
    {
        return Err(Error::InvalidInput(
            "the Granger causality test statistic cannot be computed because the VAR has a \
             perfect fit of the data"
                .into(),
        ));
    }

    let p = lag as f64;
    let df_resid = unrestricted.df_resid;
    let ssr_gap = restricted.ssr - unrestricted.ssr;
    let f = ssr_gap / unrestricted.ssr / p * df_resid;
    let ssr_ftest = GrangerFTest {
        statistic: f,
        pvalue: f_sf(f, p, df_resid)?,
        df_denom: df_resid,
        df_num: p,
    };
    let chi2 = restricted.nobs * ssr_gap / unrestricted.ssr;
    let ssr_chi2test = GrangerChi2Test {
        statistic: chi2,
        pvalue: chi2_sf(chi2, p)?,
        df: p,
    };
    let lr = -2.0 * (restricted.llf - unrestricted.llf);
    let lrtest = GrangerChi2Test {
        statistic: lr,
        pvalue: chi2_sf(lr, p)?,
        df: p,
    };
    // rconstr = [0 (lag x lag) | I | 0 (lag x 1)]
    let restriction = DMatrix::from_fn(
        lag,
        2 * lag + 1,
        |i, j| if j == lag + i { 1.0 } else { 0.0 },
    );
    let wald = unrestricted.f_test(&restriction, None)?;
    let params_ftest = GrangerFTest {
        statistic: wald.statistic,
        pvalue: wald.pvalue,
        df_denom: wald.df_denom.unwrap_or(f64::NAN),
        df_num: wald.df_num,
    };
    Ok(GrangerResult {
        lag,
        ssr_ftest,
        ssr_chi2test,
        lrtest,
        params_ftest,
        restricted,
        unrestricted,
        restriction,
    })
}
