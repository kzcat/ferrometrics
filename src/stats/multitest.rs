//! Multiple testing and p-value correction (`statsmodels.stats.multitest`).
//!
//! [`multipletests`] adjusts a family of p-values for the number of tests, with the
//! one-step, step-down and step-up corrections of statsmodels:
//!
//! | [`MultiTestMethod`] | statsmodels `method` | procedure |
//! |---|---|---|
//! | `Bonferroni` | `bonferroni` (`b`, `bonf`) | one-step |
//! | `Sidak` | `sidak` (`s`) | one-step |
//! | `HolmSidak` | `holm-sidak` (`hs`, the default) | step-down with Sidak adjustments |
//! | `Holm` | `holm` (`h`) | step-down with Bonferroni adjustments |
//! | `SimesHochberg` | `simes-hochberg` (`sh`) | step-up |
//! | `Hommel` | `hommel` (`ho`) | closed method based on Simes tests |
//! | `FdrBh` | `fdr_bh` (`fdr_i`, `fdr_p`, `fdri`, `fdrp`) | Benjamini-Hochberg |
//! | `FdrBy` | `fdr_by` (`fdr_n`, `fdr_c`, `fdrn`, `fdrcorr`) | Benjamini-Yekutieli |
//! | `FdrTsbh` | `fdr_tsbh` (`fdr_2sbh`) | two-stage Benjamini-Hochberg |
//! | `FdrTsbky` | `fdr_tsbky` (`fdr_2sbky`, `fdr_twostage`) | two-stage Benjamini-Krieger-Yekutieli |
//! | `FdrGbs` | `fdr_gbs` | adaptive step-down of Gavrilov, Benjamini and Sarkar |
//!
//! The two-stage methods take the `maxiter` argument of statsmodels' `multipletests` through
//! [`multipletests_with_maxiter`]; [`multipletests`] uses its default, 1.

use std::str::FromStr;

use nalgebra::DVector;

use crate::error::{Error, Result};
use crate::validate::{check_alpha, check_finite};

/// Correction method of [`multipletests`], the `method` argument of statsmodels.
///
/// [`FromStr`] accepts the names and aliases of statsmodels, in any letter case
/// (`"holm-sidak"`, `"hs"`, `"fdr_bh"`, `"Bonferroni"`, ...). The default is
/// [`MultiTestMethod::HolmSidak`], statsmodels' `method="hs"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MultiTestMethod {
    /// `bonferroni`: one-step correction, `p * n`.
    Bonferroni,
    /// `sidak`: one-step correction, `1 - (1 - p)^n`.
    Sidak,
    /// `holm-sidak`: step-down method using Sidak adjustments.
    #[default]
    HolmSidak,
    /// `holm`: step-down method using Bonferroni adjustments.
    Holm,
    /// `simes-hochberg`: step-up method (independent tests).
    SimesHochberg,
    /// `hommel`: closed method based on Simes tests. Quadratic in the number of p-values.
    Hommel,
    /// `fdr_bh`: Benjamini-Hochberg false discovery rate (independent or positively
    /// correlated tests).
    FdrBh,
    /// `fdr_by`: Benjamini-Yekutieli false discovery rate (general or negatively
    /// correlated tests).
    FdrBy,
    /// `fdr_tsbh`: two-stage Benjamini-Hochberg false discovery rate, as
    /// `fdrcorrection_twostage(method="bh")`. The corrected p-values depend on `alpha`: the
    /// decision is `pvals_corrected <= alpha`. [`multipletests`] runs one iteration of the second
    /// stage, `maxiter=1` of statsmodels; [`multipletests_with_maxiter`] chooses it.
    FdrTsbh,
    /// `fdr_tsbky`: two-stage Benjamini-Krieger-Yekutieli false discovery rate, as
    /// `fdrcorrection_twostage(method="bky")` (Definition 6 of the reference). The corrected
    /// p-values depend on `alpha`: the decision is `pvals_corrected <= alpha`. `maxiter` is as
    /// for [`MultiTestMethod::FdrTsbh`].
    FdrTsbky,
    /// `fdr_gbs`: the adaptive step-down procedure of Gavrilov, Benjamini and Sarkar (Annals of
    /// Statistics, 2009), with high power and false discovery rate control for independent tests.
    /// statsmodels notes that its p-values are derived from scratch and not verified against
    /// another package.
    FdrGbs,
}

impl FromStr for MultiTestMethod {
    type Err = Error;

    /// Parses a statsmodels method name or alias, ignoring letter case, as
    /// `method.lower()` does in `multipletests`.
    ///
    /// Unknown names are an error. The two-stage methods (`fdr_tsbh`, `fdr_2sbh`, `fdr_tsbky`,
    /// `fdr_2sbky`, `fdr_twostage`) and `fdr_gbs` are accepted; `maxiter` is not part of the name,
    /// see [`multipletests_with_maxiter`].
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_lowercase().as_str() {
            "b" | "bonf" | "bonferroni" => Self::Bonferroni,
            "s" | "sidak" => Self::Sidak,
            "hs" | "holm-sidak" => Self::HolmSidak,
            "h" | "holm" => Self::Holm,
            "sh" | "simes-hochberg" => Self::SimesHochberg,
            "ho" | "hommel" => Self::Hommel,
            "fdr_bh" | "fdr_i" | "fdr_p" | "fdri" | "fdrp" => Self::FdrBh,
            "fdr_by" | "fdr_n" | "fdr_c" | "fdrn" | "fdrcorr" => Self::FdrBy,
            "fdr_tsbh" | "fdr_2sbh" => Self::FdrTsbh,
            "fdr_tsbky" | "fdr_2sbky" | "fdr_twostage" => Self::FdrTsbky,
            "fdr_gbs" => Self::FdrGbs,
            _ => {
                return Err(Error::InvalidInput(format!(
                    "method {s:?} not recognized (expected bonferroni, sidak, holm-sidak, holm, \
                     simes-hochberg, hommel, fdr_bh, fdr_by, fdr_tsbh, fdr_tsbky or fdr_gbs, or an \
                     alias of statsmodels)"
                )));
            }
        })
    }
}

/// Result of [`multipletests`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MultiTestResult {
    /// `reject`: `true` for the hypotheses that can be rejected at the given `alpha`.
    pub reject: Vec<bool>,
    /// `pvals_corrected`: the p-values corrected for multiple tests, clipped at 1.
    pub pvals_corrected: DVector<f64>,
    /// `alphacSidak`: the Sidak-corrected level `1 - (1 - alpha)^(1/n)`.
    pub alphac_sidak: f64,
    /// `alphacBonf`: the Bonferroni-corrected level `alpha / n`.
    pub alphac_bonf: f64,
}

/// Test results and p-value correction for multiple tests, like
/// `statsmodels.stats.multitest.multipletests`.
///
/// `pvals` are the uncorrected p-values and `alpha` the family-wise error rate (for the FDR
/// methods the false discovery rate). With `is_sorted = false` the p-values are sorted
/// internally (a stable sort, ties keep their order), and the results are returned in the
/// original order unless `returnsorted` is set, which returns them in ascending order of
/// the p-values. With `is_sorted = true` the p-values must already be in ascending order
/// (`returnsorted` has no effect).
///
/// # Differences from statsmodels
///
/// statsmodels does not check its input. Here the following are errors instead:
///
/// * `pvals` is empty (statsmodels raises `ZeroDivisionError` as well);
/// * a p-value is NaN, infinite or outside `[0, 1]` (statsmodels returns NaN or values
///   outside `[0, 1]`);
/// * `alpha` is not strictly between 0 and 1 (statsmodels computes with it);
/// * `is_sorted` is `true` but `pvals` is not in ascending order (statsmodels returns numbers
///   that are no correction of anything).
///
/// The two-stage methods run one iteration of the second stage here, the default `maxiter=1` of
/// statsmodels; [`multipletests_with_maxiter`] takes another `maxiter`. Their `pvals_corrected`
/// are specific to `alpha`, and `alphac_sidak` and `alphac_bonf` are the levels of the one-step
/// methods, as for every method.
///
/// A boundary case is decided by the same floating-point operations as in statsmodels, but the
/// `Sidak` and `HolmSidak` thresholds use `powf`, whose last bit comes from the platform's C
/// library as in numpy: a p-value that equals such a threshold to the last bit may be rejected
/// by one implementation and not by the other.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::multitest::{MultiTestMethod, multipletests};
/// use nalgebra::DVector;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: reject, p_adj, alpha_sidak, alpha_bonf = multipletests(
/// //     [0.01, 0.04, 0.03, 0.005, 0.2], alpha=0.05, method="holm")
/// let pvals = DVector::from_vec(vec![0.01, 0.04, 0.03, 0.005, 0.2]);
/// let res = multipletests(&pvals, 0.05, MultiTestMethod::Holm, false, false)?;
/// assert_eq!(res.reject, [true, false, false, true, false]);
/// let want = [0.04, 0.09, 0.09, 0.025, 0.2];
/// for (got, want) in res.pvals_corrected.iter().zip(want) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// assert!((res.alphac_bonf - 0.01).abs() < 1e-15);
/// assert!((res.alphac_sidak - 0.010_206_218_313_011_495).abs() < 1e-15);
///
/// // Python: multipletests(p, method="fdr_bh") -- the method by its statsmodels name
/// let method: MultiTestMethod = "fdr_bh".parse()?;
/// let res = multipletests(&pvals, 0.05, method, false, false)?;
/// assert_eq!(res.reject, [true, true, true, true, false]);
///
/// // Python: multipletests(p, method="fdr_tsbky") -- two stages, maxiter=1
/// let res = multipletests(&pvals, 0.05, MultiTestMethod::FdrTsbky, false, false)?;
/// assert_eq!(res.reject, [true, true, true, true, false]);
///
/// // A p-value outside [0, 1] is an error.
/// assert!(multipletests(&DVector::from_vec(vec![0.5, 1.5]), 0.05, method, false, false).is_err());
/// # Ok(())
/// # }
/// ```
pub fn multipletests(
    pvals: &DVector<f64>,
    alpha: f64,
    method: MultiTestMethod,
    is_sorted: bool,
    returnsorted: bool,
) -> Result<MultiTestResult> {
    multipletests_with_maxiter(pvals, alpha, method, 1, is_sorted, returnsorted)
}

/// [`multipletests`] with the `maxiter` argument of statsmodels' `multipletests`, the maximum
/// number of iterations of the two-stage methods ([`MultiTestMethod::FdrTsbh`] and
/// [`MultiTestMethod::FdrTsbky`]); the other methods ignore it, as in statsmodels.
///
/// `maxiter = 1` (the default of [`multipletests`]) is the two-stage method, 0 a single stage
/// with the prior fraction of true hypotheses of Benjamini and Hochberg or of Benjamini, Krieger
/// and Yekutieli, and -1 full iteration: the second stage is repeated until the number of
/// rejections stops changing, at most `pvals.len()` times. `maxiter` is an integer, so the
/// non-integer values that statsmodels rejects with a `TypeError` cannot be passed; every integer
/// is accepted, as in statsmodels, where a negative value other than -1 runs no iteration (like
/// 0) and a value above `pvals.len()` is like -1.
///
/// When the iteration rejects every hypothesis, the estimated number of true hypotheses is 0
/// and the level of the next stage is infinite (a division by zero, a warning in numpy);
/// statsmodels then returns corrected p-values of 0, and so does this function.
///
/// # Examples
///
/// ```
/// use ferrometrics::stats::multitest::{MultiTestMethod, multipletests_with_maxiter};
/// use nalgebra::DVector;
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: reject, p_adj, _, _ = multipletests(p, alpha=0.05, method="fdr_tsbh", maxiter=-1)
/// let pvals = DVector::from_vec(vec![
///     0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, 0.222, 0.25, 0.5,
/// ]);
/// let res = multipletests_with_maxiter(&pvals, 0.05, MultiTestMethod::FdrTsbh, -1, false, false)?;
/// assert_eq!(res.reject.iter().filter(|&&r| r).count(), 2);
/// assert!((res.pvals_corrected[0] - 0.011).abs() < 1e-12);
/// // Python: multipletests(p, method="fdr_tsbh", maxiter=0): a single stage
/// let res = multipletests_with_maxiter(&pvals, 0.05, MultiTestMethod::FdrTsbh, 0, false, false)?;
/// assert_eq!(res.reject.iter().filter(|&&r| r).count(), 1);
/// # Ok(())
/// # }
/// ```
pub fn multipletests_with_maxiter(
    pvals: &DVector<f64>,
    alpha: f64,
    method: MultiTestMethod,
    maxiter: i64,
    is_sorted: bool,
    returnsorted: bool,
) -> Result<MultiTestResult> {
    if pvals.is_empty() {
        return Err(Error::InvalidInput("pvals must not be empty".into()));
    }
    check_finite("pvals", pvals.as_slice())?;
    if let Some(i) = pvals.iter().position(|p| !(0.0..=1.0).contains(p)) {
        return Err(Error::InvalidInput(format!(
            "pvals[{i}] = {} is outside [0, 1]",
            pvals[i]
        )));
    }
    check_alpha(alpha)?;

    // `sortind` is `np.argsort(pvals)`. numpy's default sort is not stable above 16 elements, this
    // one is; the order of equal p-values does not change a result (equal p-values get equal
    // corrected p-values and the same decision, for every method), which the differential model
    // `multipletests` checks on p-values rounded to a few decimals.
    let order: Vec<usize> = if is_sorted {
        if pvals.as_slice().windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::InvalidInput(
                "is_sorted is true but pvals are not in ascending order".into(),
            ));
        }
        Vec::new()
    } else {
        let mut idx: Vec<usize> = (0..pvals.len()).collect();
        idx.sort_by(|&a, &b| pvals[a].total_cmp(&pvals[b]));
        idx
    };
    let sorted: Vec<f64> = if is_sorted {
        pvals.as_slice().to_vec()
    } else {
        order.iter().map(|&i| pvals[i]).collect()
    };

    let n = sorted.len();
    let nf = n as f64;
    let alphac_sidak = 1.0 - (1.0 - alpha).powf(1.0 / nf);
    let alphac_bonf = alpha / nf;

    let (reject, mut corrected) = match method {
        MultiTestMethod::Bonferroni => (
            sorted.iter().map(|&p| p <= alphac_bonf).collect(),
            sorted.iter().map(|&p| p * nf).collect(),
        ),
        MultiTestMethod::Sidak => (
            sorted.iter().map(|&p| p <= alphac_sidak).collect(),
            sorted.iter().map(|&p| sidak_adjust(p, nf)).collect(),
        ),
        MultiTestMethod::HolmSidak => {
            let notreject: Vec<bool> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| p > 1.0 - (1.0 - alpha).powf(1.0 / (n - i) as f64))
                .collect();
            let mut raw: Vec<f64> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| sidak_adjust(p, (n - i) as f64))
                .collect();
            cummax(&mut raw);
            (step_down_reject(notreject), raw)
        }
        MultiTestMethod::Holm => {
            let notreject: Vec<bool> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| p > alpha / (n - i) as f64)
                .collect();
            let mut raw: Vec<f64> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| p * (n - i) as f64)
                .collect();
            cummax(&mut raw);
            (step_down_reject(notreject), raw)
        }
        MultiTestMethod::SimesHochberg => {
            let mut reject: Vec<bool> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| p <= alpha / (n - i) as f64)
                .collect();
            fill_before_last_true(&mut reject);
            let mut raw: Vec<f64> = sorted
                .iter()
                .enumerate()
                .map(|(i, &p)| (n - i) as f64 * p)
                .collect();
            reverse_cummin(&mut raw);
            (reject, raw)
        }
        MultiTestMethod::Hommel => {
            let a = hommel(&sorted);
            (a.iter().map(|&v| v <= alpha).collect(), a)
        }
        MultiTestMethod::FdrBh => fdr(&sorted, alpha, false),
        MultiTestMethod::FdrBy => fdr(&sorted, alpha, true),
        MultiTestMethod::FdrTsbh => fdr_two_stage(&sorted, alpha, false, maxiter)?,
        MultiTestMethod::FdrTsbky => fdr_two_stage(&sorted, alpha, true, maxiter)?,
        MultiTestMethod::FdrGbs => {
            // `q = (n + 1 - i) / i * p / (1 - p)`, made monotone as in statsmodels; p = 1 gives
            // infinity (clipped to 1 below) and p = 0 gives 0.
            let mut raw: Vec<f64> = sorted
                .iter()
                .enumerate()
                .map(|(k, &p)| (nf + 1.0 - (k + 1) as f64) / (k + 1) as f64 * p / (1.0 - p))
                .collect();
            cummax(&mut raw);
            reverse_cummin(&mut raw);
            (raw.iter().map(|&v| v <= alpha).collect(), raw)
        }
    };
    for v in &mut corrected {
        if *v > 1.0 {
            *v = 1.0;
        }
    }

    let (reject, corrected) = if is_sorted || returnsorted {
        (reject, corrected)
    } else {
        let mut reject_orig = vec![false; n];
        let mut corrected_orig = vec![0.0; n];
        for (k, &i) in order.iter().enumerate() {
            reject_orig[i] = reject[k];
            corrected_orig[i] = corrected[k];
        }
        (reject_orig, corrected_orig)
    };
    Ok(MultiTestResult {
        reject,
        pvals_corrected: DVector::from_vec(corrected),
        alphac_sidak,
        alphac_bonf,
    })
}

/// `1 - (1 - p)^k` as `-expm1(k * log1p(-p))`, which keeps the precision for small `p`.
fn sidak_adjust(p: f64, k: f64) -> f64 {
    -(k * (-p).ln_1p()).exp_m1()
}

/// `np.maximum.accumulate`.
fn cummax(v: &mut [f64]) {
    for i in 1..v.len() {
        if v[i] < v[i - 1] {
            v[i] = v[i - 1];
        }
    }
}

/// `np.minimum.accumulate(v[::-1])[::-1]`.
fn reverse_cummin(v: &mut [f64]) {
    for i in (0..v.len().saturating_sub(1)).rev() {
        if v[i] > v[i + 1] {
            v[i] = v[i + 1];
        }
    }
}

/// Step-down rejection: everything from the first non-rejection on is not rejected.
fn step_down_reject(mut notreject: Vec<bool>) -> Vec<bool> {
    if let Some(first) = notreject.iter().position(|&b| b) {
        notreject[first..].fill(true);
    }
    notreject.into_iter().map(|b| !b).collect()
}

/// Step-up rejection: everything before the last rejection is rejected.
fn fill_before_last_true(reject: &mut [bool]) {
    if let Some(last) = reject.iter().rposition(|&b| b) {
        reject[..last].fill(true);
    }
}

/// The `hommel` method of `multipletests`, on sorted p-values.
fn hommel(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut a = p.to_vec();
    for m in (2..=n).rev() {
        let mf = m as f64;
        let cim = p[n - m..]
            .iter()
            .enumerate()
            .map(|(k, &v)| mf * v / (k + 1) as f64)
            .fold(f64::INFINITY, f64::min);
        for v in &mut a[n - m..] {
            *v = v.max(cim);
        }
        for (v, &pv) in a[..n - m].iter_mut().zip(&p[..n - m]) {
            *v = v.max((mf * pv).min(cim));
        }
    }
    a
}

/// `fdrcorrection(pvals, alpha, method, is_sorted=True)` for sorted p-values; `negcorr`
/// selects Benjamini-Yekutieli (`method='n'`), otherwise Benjamini-Hochberg (`'indep'`). The
/// corrected p-values are clipped at 1, as `fdrcorrection` does.
fn fdr(p: &[f64], alpha: f64, negcorr: bool) -> (Vec<bool>, Vec<f64>) {
    let n = p.len();
    let nf = n as f64;
    let cm = if negcorr {
        let inv: Vec<f64> = (1..=n).map(|i| 1.0 / i as f64).collect();
        pairwise_sum(&inv)
    } else {
        1.0
    };
    let ecdf: Vec<f64> = (1..=n)
        .map(|i| {
            let e = i as f64 / nf;
            if negcorr { e / cm } else { e }
        })
        .collect();
    let mut reject: Vec<bool> = p.iter().zip(&ecdf).map(|(&v, &e)| v <= e * alpha).collect();
    fill_before_last_true(&mut reject);
    let mut corrected: Vec<f64> = p.iter().zip(&ecdf).map(|(&v, &e)| v / e).collect();
    reverse_cummin(&mut corrected);
    for v in &mut corrected {
        if *v > 1.0 {
            *v = 1.0;
        }
    }
    (reject, corrected)
}

/// `fdrcorrection_twostage(pvals, alpha, method, maxiter, is_sorted=True)[:2]` for sorted
/// p-values; `bky` selects `method='bky'`, otherwise `'bh'`.
///
/// The operations and their order are those of statsmodels, so that the floating-point results
/// are the same: the level of stage `k` is `alpha' * n / n0` with `n0 = n - r` for the `r`
/// rejections of the stage before, and the corrected p-values of the last stage are scaled by
/// `n0 / n` (and by `1 + alpha` for `bky`) after the clipping at 1 of `fdrcorrection`.
fn fdr_two_stage(p: &[f64], alpha: f64, bky: bool, maxiter: i64) -> Result<(Vec<bool>, Vec<f64>)> {
    let n = p.len();
    let nf = n as f64;
    let (fact, alpha_prime) = if bky {
        let fact = 1.0 + alpha;
        (fact, alpha / fact)
    } else {
        (1.0, alpha)
    };
    let count = |r: &[bool]| r.iter().filter(|&&b| b).count();
    let (mut reject, mut corrected) = fdr(p, alpha_prime, false);
    let r1 = count(&reject);
    if r1 == 0 || r1 == n {
        // Nothing to iterate on: the first stage is final and only `fact` is applied (the
        // factor `n0 / n` of the other branch is 1 here).
        for v in &mut corrected {
            *v *= fact;
        }
    } else {
        // `maxiter=-1` is `len(pvals)`; any other negative value gives an empty `range`.
        let maxiter = if maxiter == -1 { n as i64 } else { maxiter };
        let mut ri_old = r1;
        let mut ntests0 = nf;
        for it in 0..maxiter {
            ntests0 = nf - ri_old as f64;
            // 0 rejections left to explain: `alpha_star` is infinite, as in numpy.
            let alpha_star = alpha_prime * nf / ntests0;
            (reject, corrected) = fdr(p, alpha_star, false);
            let ri = count(&reject);
            if it + 1 >= maxiter || ri == ri_old {
                break;
            }
            if ri < ri_old {
                // statsmodels: RuntimeError("oops - should not be here"). The number of
                // rejections cannot fall, because `alpha_star` does not fall and the rejections
                // grow with the level.
                return Err(Error::ConvergenceFailure {
                    iterations: (it + 1) as usize,
                });
            }
            ri_old = ri;
        }
        for v in &mut corrected {
            *v *= ntests0 * 1.0 / nf;
            if bky {
                *v *= 1.0 + alpha;
            }
        }
    }
    for v in &mut corrected {
        if *v > 1.0 {
            *v = 1.0;
        }
    }
    Ok((reject, corrected))
}

/// `np.sum(x)` of a contiguous float64 array, numpy's `DOUBLE_pairwise_sum`: fewer than 8
/// terms in a loop, up to 128 in 8 interleaved accumulators, more split in halves (the first a
/// multiple of 8). A plain loop differs from it in
/// the last bit from 24 terms on, which can move a p-value that lies exactly on a
/// Benjamini-Yekutieli threshold.
fn pairwise_sum(a: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = a.len();
    if n < 8 {
        let mut res = -0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= BLOCK {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `np.sum(1. / np.arange(1, n + 1))` in numpy 2.4.6, to the last bit.
    #[test]
    fn pairwise_sum_matches_numpy_bits() {
        for (n, want) in [
            (1_usize, 1.0_f64),
            (7, 2.5928571428571425),
            (8, 2.7178571428571425),
            (24, 3.775958177753507),
            (127, 5.425334592589172),
            (128, 5.433147092589173),
            (129, 5.440899030573669),
            (130, 5.4485913382659765),
            (200, 5.878030948121444),
            (257, 6.128236013400938),
            (400, 6.569929691176507),
            (1000, 7.485470860550345),
            (3000, 8.583749889959186),
            (5000, 9.094508852984436),
        ] {
            let inv: Vec<f64> = (1..=n).map(|i| 1.0 / i as f64).collect();
            assert_eq!(pairwise_sum(&inv).to_bits(), want.to_bits(), "n = {n}");
        }
    }

    #[test]
    fn method_names() {
        for (name, want) in [
            ("bonferroni", MultiTestMethod::Bonferroni),
            ("HS", MultiTestMethod::HolmSidak),
            ("fdrcorr", MultiTestMethod::FdrBy),
        ] {
            assert_eq!(name.parse::<MultiTestMethod>().unwrap(), want);
        }
        assert_eq!(
            "fdr_tsbh".parse::<MultiTestMethod>().unwrap(),
            MultiTestMethod::FdrTsbh
        );
        assert_eq!(
            "FDR_TWOSTAGE".parse::<MultiTestMethod>().unwrap(),
            MultiTestMethod::FdrTsbky
        );
        assert_eq!(
            "fdr_gbs".parse::<MultiTestMethod>().unwrap(),
            MultiTestMethod::FdrGbs
        );
        assert!("".parse::<MultiTestMethod>().is_err());
        assert_eq!(MultiTestMethod::default(), MultiTestMethod::HolmSidak);
    }
}
