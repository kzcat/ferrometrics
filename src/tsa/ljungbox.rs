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
