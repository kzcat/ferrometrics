//! Confidence intervals and tests for binomial proportions
//! (`statsmodels.stats.proportion`).
//!
//! * [`proportion_confint`]: the six intervals of statsmodels' `proportion_confint`
//!   ([`ConfintMethod`]).
//! * [`proportions_ztest`]: the z-test for one proportion or for the difference of two.
//!
//! Counts and sizes are `f64`, as statsmodels takes floats for all methods except
//! [`ConfintMethod::BinomTest`], which needs whole numbers.

use super::special::{beta_isf, beta_ppf, binomtest_two_sided, brentq, norm_isf};
use super::{Alternative, norm_sf};
use crate::error::{Error, Result};
use crate::stats::weightstats::ZTestResult;
use crate::validate::check_alpha;

/// The `method` argument of [`proportion_confint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ConfintMethod {
    /// `normal`: the asymptotic normal (Wald) interval, clipped to `[0, 1]`. The default of statsmodels.
    #[default]
    Normal,
    /// `agresti_coull`: the Agresti-Coull interval, clipped to `[0, 1]`.
    AgrestiCoull,
    /// `beta`: the Clopper-Pearson interval, from beta quantiles with `alpha / 2` in each
    /// tail. The lower limit is 0 for a count of 0 and the upper limit is 1 for a count equal
    /// to `nobs` (the other limit is the quantile as usual), and alpha is not adjusted there,
    /// so the coverage at these counts is only `1 - alpha / 2`.
    Beta,
    /// `wilson`: the Wilson score interval (not clipped).
    Wilson,
    /// `jeffreys`: the Jeffreys interval, the quantiles of a Beta(count + 1/2, nobs - count + 1/2)
    /// (not clipped, and not 0 or 1 at the boundaries).
    Jeffreys,
    /// `binom_test`: the numerical inversion of the exact two-sided binomial test.
    /// `count` and `nobs` must be whole numbers.
    BinomTest,
}

/// Beyond 2^53 a count is no longer a whole number in a double, and the beta functions
/// (a continued fraction that needs about `sqrt(nobs)` terms near the mode) lose accuracy.
const MAX_NOBS: f64 = 9_007_199_254_740_992.0; // 2^53

fn check_counts(count: f64, nobs: f64) -> Result<()> {
    if !(nobs.is_finite() && nobs > 0.0) {
        return Err(Error::InvalidInput(format!(
            "nobs must be finite and positive, got {nobs}"
        )));
    }
    if !(count.is_finite() && count >= 0.0 && count <= nobs) {
        return Err(Error::InvalidInput(format!(
            "count must be in [0, nobs] with nobs = {nobs}, got {count}"
        )));
    }
    Ok(())
}

/// Confidence interval `(low, upp)` for a binomial proportion with coverage about `1 - alpha`,
/// like `statsmodels.stats.proportion.proportion_confint(count, nobs, alpha, method)`.
///
/// `normal` and `agresti_coull` are clipped to `[0, 1]`; `wilson` and `jeffreys` are not
/// (the Wilson limit for a count of 0 is 0 up to rounding), and `beta` is set to 0 for a count of
/// 0 and to 1 for a count equal to `nobs`. `beta` and `jeffreys` use `alpha / 2` in each tail
/// and do not adjust alpha at the boundaries. `binom_test` inverts the exact test with a
/// root finder, as statsmodels does (bracketing, `brentq` tolerances, the bisection that makes the
/// limit conservative, and the symmetry `count -> nobs - count`).
///
/// # Precision
///
/// `normal`, `agresti_coull` and `wilson` are closed forms and agree with statsmodels to about
/// 1e-13. `beta` and `jeffreys` (beta quantiles) agree with statsmodels to 5e-10 or better in the
/// fixtures, and to 1e-14 where scipy is exact. scipy is not: its `beta.isf` is off by up to 9e-9
/// for the `beta` upper limit at `nobs` of 1e9 and a count of 1 to 5, where ferrometrics is within
/// 1e-14 of mpmath at 100 digits. `binom_test` (a root finder with the tolerances of scipy) agrees
/// to 5e-10 or better for `nobs` up to 2.5e7. A limit close to 0 for a very large `nobs` (an
/// upper limit of 1e-12 to 1e-8 at `nobs` of 1e9 to 1e12) is computed in double-double
/// arithmetic where the tail needs more digits than `1 - limit` holds in a double, so it keeps
/// full precision. `binom_test` limits below 1e-4 are only determined to `brentq`'s
/// absolute tolerance of 2e-12, in statsmodels as well, and can differ from it by more than 1e-7.
///
/// # Errors
///
/// Returns an error if `nobs` is not finite and positive, `count` is not in `[0, nobs]`,
/// `alpha` is not in `(0, 1)`, `nobs` is above 2^53 for `beta` and `jeffreys` (statsmodels
/// accepts it, but the beta functions are no longer accurate there), `count` or `nobs`
/// is not a whole number (or `nobs` is above 2^53) for `binom_test`, or the root finder of
/// `binom_test` fails (statsmodels raises in these cases too; its documentation notes it for
/// small samples with a limit close to 0 or 1). statsmodels does not check `count`, `nobs` and
/// `alpha`: it returns NaN for most methods and a number for some (`agresti_coull` and
/// `wilson` for a `count` slightly above `nobs`, for example), and ferrometrics returns an `Err`
/// for all of them.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: proportion_confint(5, 20, alpha=0.05, method="wilson")
/// let (low, upp) = proportion_confint(5.0, 20.0, 0.05, ConfintMethod::Wilson)?;
/// assert!((low - 0.111_861_701_4).abs() < 1e-9);
/// assert!((upp - 0.468_700_877_6).abs() < 1e-9);
///
/// // Python: proportion_confint(0, 10, method="beta")
/// let (low, upp) = proportion_confint(0.0, 10.0, 0.05, ConfintMethod::Beta)?;
/// assert_eq!(low, 0.0);
/// assert!((upp - 0.308_497_107_8).abs() < 1e-9);
///
/// // Python: proportion_confint(5, 20, method="binom_test")
/// let (low, upp) = proportion_confint(5.0, 20.0, 0.05, ConfintMethod::BinomTest)?;
/// assert!((low - 0.104_080_835_9).abs() < 1e-7);
/// assert!((upp - 0.474_569_444_9).abs() < 1e-7);
///
/// // The default method of statsmodels is "normal".
/// // Python: proportion_confint(5, 20)
/// let (low, upp) = proportion_confint(5.0, 20.0, 0.05, ConfintMethod::default())?;
/// assert!((low - 0.060_227_303_2).abs() < 1e-9);
/// assert!((upp - 0.439_772_696_8).abs() < 1e-9);
/// # Ok(())
/// # }
/// ```
pub fn proportion_confint(
    count: f64,
    nobs: f64,
    alpha: f64,
    method: ConfintMethod,
) -> Result<(f64, f64)> {
    check_alpha(alpha)?;
    check_counts(count, nobs)?;
    let q = count / nobs;
    let alpha_2 = 0.5 * alpha;
    let (low, upp) = match method {
        ConfintMethod::Normal => {
            let std = (q * (1.0 - q) / nobs).sqrt();
            let dist = norm_isf(alpha / 2.0) * std;
            (q - dist, q + dist)
        }
        ConfintMethod::AgrestiCoull => {
            let crit = norm_isf(alpha / 2.0);
            let nobs_c = nobs + crit * crit;
            let q_c = (count + crit * crit / 2.0) / nobs_c;
            let std_c = (q_c * (1.0 - q_c) / nobs_c).sqrt();
            let dist = crit * std_c;
            (q_c - dist, q_c + dist)
        }
        ConfintMethod::Beta | ConfintMethod::Jeffreys if nobs > MAX_NOBS => {
            return Err(Error::InvalidInput(format!(
                "nobs must be at most 2^53 for the beta and jeffreys methods, got {nobs}"
            )));
        }
        ConfintMethod::Beta => {
            let low = if q == 0.0 {
                0.0
            } else {
                beta_ppf(alpha_2, count, nobs - count + 1.0)
            };
            let upp = if q == 1.0 {
                1.0
            } else {
                beta_isf(alpha_2, count + 1.0, nobs - count)
            };
            (low, upp)
        }
        ConfintMethod::Wilson => {
            let crit = norm_isf(alpha / 2.0);
            let crit2 = crit * crit;
            let denom = 1.0 + crit2 / nobs;
            let center = (q + crit2 / (2.0 * nobs)) / denom;
            let dist = crit * (q * (1.0 - q) / nobs + crit2 / (4.0 * nobs * nobs)).sqrt() / denom;
            (center - dist, center + dist)
        }
        ConfintMethod::Jeffreys => {
            // scipy.stats.beta.interval(1 - alpha, ...)
            let conf = 1.0 - alpha;
            let q1 = (1.0 - conf) / 2.0;
            let q2 = (1.0 + conf) / 2.0;
            let (a, b) = (count + 0.5, nobs - count + 0.5);
            (beta_ppf(q1, a, b), beta_ppf(q2, a, b))
        }
        ConfintMethod::BinomTest => {
            if count.fract() != 0.0 || nobs.fract() != 0.0 || nobs > MAX_NOBS {
                return Err(Error::InvalidInput(
                    "count and nobs must be whole numbers (at most 2^53) for the binom_test method"
                        .into(),
                ));
            }
            binom_test_interval(count as i64, nobs as i64, alpha)?
        }
    };
    if !(low.is_finite() && upp.is_finite()) {
        // Only for a `nobs` so small that the formulas overflow (about 1e-300).
        return Err(Error::InvalidInput(format!(
            "the interval is not finite for count={count}, nobs={nobs}"
        )));
    }
    Ok(match method {
        ConfintMethod::Normal | ConfintMethod::AgrestiCoull => {
            (low.clamp(0.0, 1.0), upp.clamp(0.0, 1.0))
        }
        _ => (low, upp),
    })
}

/// `numpy.sign` (0 for 0, NaN for NaN).
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// `_bound_proportion_confint`: a bound for the search, different from eps and `1 - eps`.
fn bound_proportion_confint(func: &impl Fn(f64) -> f64, qi: f64, lower: bool) -> f64 {
    let default = if lower {
        f64::EPSILON
    } else {
        1.0 - f64::EPSILON
    };
    let step = |v: f64| if lower { v / 8.0 } else { v + (1.0 - v) / 8.0 };
    let mut x = step(qi);
    let mut w = func(x);
    let mut cnt = 1;
    while w > 0.0 && cnt < 10 {
        x = step(x);
        w = func(x);
        cnt += 1;
    }
    if cnt < 10 { x } else { default }
}

/// `_bisection_search_conservative`: the point of `[lb, ub]` where `func` is negative and
/// closest to 0 after 27 bisection steps.
fn bisection_search_conservative(
    func: &impl Fn(f64) -> f64,
    mut lb: f64,
    mut ub: f64,
) -> Result<f64> {
    let mut upper = func(ub);
    let lower = func(lb);
    let mut best = if upper < 0.0 { upper } else { lower };
    let mut best_pt = if upper < 0.0 { ub } else { lb };
    if np_sign(lower) == np_sign(upper) {
        return Err(Error::InvalidInput(
            "binom_test: problem with signs in the search for a conservative limit".into(),
        ));
    }
    let mut mp = (ub + lb) / 2.0;
    let mut mid = func(mp);
    if mid < 0.0 && mid > best {
        best = mid;
        best_pt = mp;
    }
    for _ in 0..27 {
        if np_sign(mid) == np_sign(upper) {
            ub = mp;
            upper = mid;
        } else {
            lb = mp;
        }
        mp = (ub + lb) / 2.0;
        mid = func(mp);
        if mid < 0.0 && mid > best {
            best = mid;
            best_pt = mp;
        }
    }
    Ok(best_pt)
}

/// The `binom_test` method for whole numbers `0 <= count <= nobs`, `nobs >= 1`.
fn binom_test_interval(count: i64, nobs: i64, alpha: f64) -> Result<(f64, f64)> {
    let mut c = count;
    let mut q = count as f64 / nobs as f64;
    // Enforce symmetry
    let reverse = c > nobs / 2;
    if reverse {
        c = nobs - c;
        q = 1.0 - q;
    }
    let func = |qi: f64| binomtest_two_sided(c, nobs, qi) - alpha;
    let low = if c == 0 {
        0.0
    } else {
        let lower_bnd = bound_proportion_confint(&func, q, true);
        let mut val = brentq(func, lower_bnd, q)?;
        if func(val) > 0.0 {
            let mut power = 10;
            let mut new_lb = val - (val - lower_bnd) / 2f64.powi(power);
            while func(new_lb) > 0.0 && power >= 0 {
                power -= 1;
                new_lb = val - (val - lower_bnd) / 2f64.powi(power);
            }
            val = bisection_search_conservative(&func, new_lb, q)?;
        }
        val
    };
    let upp = if c == nobs {
        1.0
    } else {
        let upper_bnd = bound_proportion_confint(&func, q, false);
        let mut val = brentq(func, q, upper_bnd)?;
        if func(val) > 0.0 {
            let mut power = 10;
            let mut new_ub = val + (upper_bnd - val) / 2f64.powi(power);
            while func(new_ub) > 0.0 && power >= 0 {
                power -= 1;
                // As in statsmodels 0.14.6: the sign in this line differs from the one above.
                new_ub = val - (upper_bnd - val) / 2f64.powi(power);
            }
            val = bisection_search_conservative(&func, q, new_ub)?;
        }
        val
    };
    Ok(if reverse {
        (1.0 - upp, 1.0 - low)
    } else {
        (low, upp)
    })
}

/// z-test for one proportion or for the difference of two proportions,
/// like `statsmodels.stats.proportion.proportions_ztest`.
///
/// `count` and `nobs` have one entry (a one-sample test of `count / nobs = value`) or two (the
/// null hypothesis is `count[0] / nobs[0] - count[1] / nobs[1] = value`). `nobs` may have a single
/// entry for two samples, which then applies to both, as in statsmodels. `value` defaults to 0
/// and is required for a single sample. `alternative` refers to the difference of the
/// proportions (`Larger`: `p1 > p2`).
///
/// `prop_var` is the proportion used for the variance of the estimate (a common choice is the
/// proportion under the null hypothesis); `None` uses the sample proportion, pooled over both
/// samples. A value outside `(0, 1)` is an `Err`: statsmodels takes `prop_var=0` as "not given"
/// (`None` here) and gives NaN above 1.
///
/// Returns an error for lengths other than one or two (statsmodels raises
/// `NotImplementedError` for more samples), `count` outside `[0, nobs]`, non-positive or
/// non-finite `nobs` (statsmodels does not check these and mostly returns NaN), a non-finite
/// `value`, and a variance of zero (`prop_var` unset and the pooled proportion 0 or 1), where
/// statsmodels returns NaN or an infinite statistic.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::Alternative;
/// use ferrometrics::stats::proportion::proportions_ztest;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: proportions_ztest(5, 83, 0.05)
/// let one = proportions_ztest(&[5.0], &[83.0], Some(0.05), Alternative::TwoSided, None)?;
/// assert!((one.statistic - 0.392_126_026_3).abs() < 1e-9);
/// assert!((one.pvalue - 0.694_965_098_1).abs() < 1e-9);
///
/// // Python: proportions_ztest(np.array([5, 12]), np.array([83, 99]))
/// let two = proportions_ztest(&[5.0, 12.0], &[83.0, 99.0], None, Alternative::TwoSided, None)?;
/// assert!((two.statistic + 1.407_830_415).abs() < 1e-9);
/// assert!((two.pvalue - 0.159_181_291_8).abs() < 1e-9);
///
/// // Python: proportions_ztest(np.array([5, 12]), np.array([83, 99]), value=0.05,
/// //                           alternative="smaller", prop_var=0.1)
/// let var = proportions_ztest(
///     &[5.0, 12.0],
///     &[83.0, 99.0],
///     Some(0.05),
///     Alternative::Smaller,
///     Some(0.1),
/// )?;
/// assert!((var.statistic + 2.485_477_353).abs() < 1e-9);
/// assert!((var.pvalue - 0.006_468_891).abs() < 1e-9);
/// # Ok(())
/// # }
/// ```
pub fn proportions_ztest(
    count: &[f64],
    nobs: &[f64],
    value: Option<f64>,
    alternative: Alternative,
    prop_var: Option<f64>,
) -> Result<ZTestResult> {
    let k = count.len();
    if k == 0 {
        return Err(Error::InvalidInput("count is empty".into()));
    }
    if k > 2 {
        return Err(Error::InvalidInput(
            "more than two samples are not implemented".into(),
        ));
    }
    if nobs.len() != 1 && nobs.len() != k {
        return Err(Error::InvalidInput(format!(
            "nobs must have one entry or the length of count ({k}), got {}",
            nobs.len()
        )));
    }
    let nobs: Vec<f64> = if nobs.len() == k {
        nobs.to_vec()
    } else {
        vec![nobs[0]; k]
    };
    for (&c, &n) in count.iter().zip(&nobs) {
        check_counts(c, n)?;
    }
    if let Some(v) = value
        && !v.is_finite()
    {
        return Err(Error::InvalidInput(format!(
            "value must be finite, got {v}"
        )));
    }
    if let Some(p) = prop_var
        && !(p > 0.0 && p < 1.0)
    {
        return Err(Error::InvalidInput(format!(
            "prop_var must be strictly between 0 and 1, got {p}"
        )));
    }
    let prop: Vec<f64> = count.iter().zip(&nobs).map(|(c, n)| c / n).collect();
    let value = match (value, k) {
        (Some(v), _) => v,
        (None, 1) => {
            return Err(Error::InvalidInput(
                "value must be provided for a 1-sample test".into(),
            ));
        }
        (None, _) => 0.0,
    };
    let diff = if k == 1 {
        prop[0] - value
    } else {
        prop[0] - prop[1] - value
    };
    let p_pooled = match prop_var {
        Some(p) => p,
        None => count.iter().sum::<f64>() / nobs.iter().sum::<f64>(),
    };
    let nobs_fact: f64 = nobs.iter().map(|n| 1.0 / n).sum();
    let var = p_pooled * (1.0 - p_pooled) * nobs_fact;
    let std_diff = var.sqrt();
    if !(std_diff > 0.0 && std_diff.is_finite()) {
        return Err(Error::InvalidInput(
            "the variance of the proportion estimate is zero (the pooled proportion is 0 or 1); \
             pass prop_var"
                .into(),
        ));
    }
    let statistic = diff / std_diff;
    let pvalue = match alternative {
        Alternative::TwoSided => norm_sf(statistic.abs()) * 2.0,
        Alternative::Larger => norm_sf(statistic),
        Alternative::Smaller => norm_sf(-statistic),
    };
    Ok(ZTestResult { statistic, pvalue })
}
