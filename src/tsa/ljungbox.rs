//! Ljung-Box and Box-Pierce portmanteau tests for residual autocorrelation
//! (`statsmodels.stats.diagnostic.acorr_ljungbox`).

use super::stattools::{AcfOptions, acf};
use crate::error::{Error, Result};
use crate::stats::chi2_sf;

/// Which lags to test in [`acorr_ljungbox`] (`lags`, `period` and
/// `auto_lag` arguments in statsmodels).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum LjungBoxLags {
    /// `lags=None`: lags `1..=min(nobs / 5, 10)`.
    #[default]
    Default,
    /// `lags=k`: lags `1..=k`.
    UpTo(usize),
    /// `lags=[...]`: an explicit list of lags (each at least 1).
    List(Vec<usize>),
    /// `period=s`: lags `1..=min(nobs / 5, 2 s)`; `s` must be at least 2.
    Period(usize),
    /// `auto_lag=True`: lags `1..=k` with `k` chosen by the penalized
    /// criterion of Escanciano and Lobato (2009).
    Auto,
}

/// Result of [`acorr_ljungbox`]: one entry per tested lag.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LjungBoxResult {
    /// Tested lags (the index of the statsmodels data frame).
    pub lags: Vec<usize>,
    /// Ljung-Box statistics.
    pub lb_stat: Vec<f64>,
    /// Ljung-Box p-values; `NaN` where `lag <= model_df`.
    pub lb_pvalue: Vec<f64>,
    /// Box-Pierce statistics, present when requested.
    pub bp_stat: Option<Vec<f64>>,
    /// Box-Pierce p-values, present when requested; `NaN` where `lag <= model_df`.
    pub bp_pvalue: Option<Vec<f64>>,
}

/// Ljung-Box test of no autocorrelation, like
/// `acorr_ljungbox(x, lags, boxpierce, model_df, period, auto_lag)`.
///
/// `model_df` is subtracted from the degrees of freedom of the chi-squared
/// reference distribution (e.g. `p + q` when testing ARMA residuals).
///
/// Errors: fewer than two observations, NaN or infinite values, a constant
/// series (statsmodels returns NaN there), an empty lag set (for example the
/// default lags of a series with fewer than five observations), a lag of 0,
/// or a lag not smaller than the number of observations.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{LjungBoxLags, acorr_ljungbox};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: acorr_ljungbox(y, lags=[1, 2, 3, 5], boxpierce=True)
/// # let mut state = 12345_u64;
/// # let mut noise = move || {
/// #     state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
/// #     (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
/// # };
/// // `y` is a simulated AR(1) series with 100 observations (the noise generator is hidden).
/// let mut y = Vec::new();
/// let mut prev = 0.0;
/// for _ in 0..100 {
///     prev = 0.7 * prev + noise();
///     y.push(prev);
/// }
/// let res = acorr_ljungbox(&y, &LjungBoxLags::List(vec![1, 2, 3, 5]), true, 0)?;
/// assert_eq!(res.lags, [1, 2, 3, 5]);
/// assert!((res.lb_stat[0] - 48.741_979).abs() < 1e-5);
/// assert!((res.lb_pvalue[0] - 2.919_501e-12).abs() < 1e-17);
/// let bp_stat = res.bp_stat.as_ref().expect("boxpierce was requested");
/// assert!((bp_stat[0] - 47.308_391).abs() < 1e-5);
///
/// // For residuals of an ARMA(p, q) model pass `model_df = p + q`. Lags up to
/// // `model_df` then have a NaN p-value.
/// let res = acorr_ljungbox(&y, &LjungBoxLags::UpTo(3), false, 1)?;
/// assert!(res.lb_pvalue[0].is_nan());
/// assert!(res.lb_pvalue[2].is_finite());
/// # Ok(())
/// # }
/// ```
pub fn acorr_ljungbox(
    x: &[f64],
    lags: &LjungBoxLags,
    boxpierce: bool,
    model_df: usize,
) -> Result<LjungBoxResult> {
    let nobs = x.len();
    if nobs < 2 {
        return Err(Error::InsufficientObservations { nobs, rank: 2 });
    }
    let n = nobs as f64;
    let acf_up_to = |nlags: usize| {
        acf(
            x,
            &AcfOptions {
                nlags: Some(nlags),
                ..AcfOptions::default()
            },
        )
        .map(|r| r.acf)
    };
    let lag_list: Vec<usize> = match lags {
        LjungBoxLags::Default => (1..=(nobs / 5).min(10)).collect(),
        LjungBoxLags::UpTo(k) => {
            if *k >= nobs {
                return Err(Error::InvalidInput(format!(
                    "largest lag ({k}) must be smaller than nobs ({nobs})"
                )));
            }
            (1..=*k).collect()
        }
        LjungBoxLags::List(v) => v.clone(),
        LjungBoxLags::Period(s) => {
            if *s <= 1 {
                return Err(Error::InvalidInput("period must be >= 2".into()));
            }
            (1..=(nobs / 5).min(s.saturating_mul(2))).collect()
        }
        LjungBoxLags::Auto => {
            let maxlag = nobs - 1;
            let sacf = acf_up_to(maxlag)?;
            let mut cum = 0.0;
            let mut best = (f64::NEG_INFINITY, 0usize);
            let threshold = (2.4 * n.ln()).sqrt();
            let metric = sacf.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * n.sqrt();
            for (k, r) in sacf.iter().enumerate().skip(1) {
                let r2 = r * r;
                cum += if boxpierce { r2 } else { r2 / (n - k as f64) };
                let q = if boxpierce {
                    n * cum
                } else {
                    n * (n + 2.0) * cum
                };
                let pen = if metric <= threshold {
                    k as f64 * n.ln()
                } else {
                    2.0 * k as f64
                };
                // np.argmax over the zero-based array: first maximum wins.
                if q - pen > best.0 {
                    best = (q - pen, k - 1);
                }
            }
            (1..=best.1.max(1)).collect()
        }
    };
    if lag_list.is_empty() {
        return Err(Error::InvalidInput(format!(
            "no lags to test (nobs = {nobs} is too small for the requested lags)"
        )));
    }
    if lag_list.contains(&0) {
        return Err(Error::InvalidInput("lags must be positive".into()));
    }
    let maxlag = *lag_list.iter().max().expect("non-empty");
    if maxlag >= nobs {
        return Err(Error::InvalidInput(format!(
            "largest lag ({maxlag}) must be smaller than nobs ({nobs})"
        )));
    }
    let sacf = acf_up_to(maxlag)?;
    let mut cum_lb = vec![0.0; maxlag + 1];
    let mut cum_bp = vec![0.0; maxlag + 1];
    for k in 1..=maxlag {
        let r2 = sacf[k] * sacf[k];
        cum_lb[k] = cum_lb[k - 1] + r2 / (n - k as f64);
        cum_bp[k] = cum_bp[k - 1] + r2;
    }
    let pval = |stat: f64, lag: usize| -> Result<f64> {
        if lag > model_df {
            chi2_sf(stat, (lag - model_df) as f64)
        } else {
            Ok(f64::NAN)
        }
    };
    let lb_stat: Vec<f64> = lag_list
        .iter()
        .map(|&l| n * (n + 2.0) * cum_lb[l])
        .collect();
    let lb_pvalue = lb_stat
        .iter()
        .zip(&lag_list)
        .map(|(&s, &l)| pval(s, l))
        .collect::<Result<Vec<_>>>()?;
    let (bp_stat, bp_pvalue) = if boxpierce {
        let s: Vec<f64> = lag_list.iter().map(|&l| n * cum_bp[l]).collect();
        let p = s
            .iter()
            .zip(&lag_list)
            .map(|(&s, &l)| pval(s, l))
            .collect::<Result<Vec<_>>>()?;
        (Some(s), Some(p))
    } else {
        (None, None)
    };
    Ok(LjungBoxResult {
        lags: lag_list,
        lb_stat,
        lb_pvalue,
        bp_stat,
        bp_pvalue,
    })
}
