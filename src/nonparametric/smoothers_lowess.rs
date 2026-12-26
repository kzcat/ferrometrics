//! LOWESS (`statsmodels.nonparametric.smoothers_lowess.lowess`).
//!
//! The kernel [`lowess_kernel`] is a step by step port of the Cython routine `_lowess` in
//! `statsmodels/nonparametric/_smoothers_lowess.pyx` (statsmodels 0.14.6), and [`lowess`] is the
//! Python wrapper `smoothers_lowess.py`: the same order of operations, the same constants.

use std::cmp::Ordering;
use std::str::FromStr;

use crate::error::{Error, Result};

/// What to do with NaN and infinite values (the `missing` argument of statsmodels' `lowess`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Missing {
    /// `missing="none"`: statsmodels does no checking and returns undefined numbers (NaN, or
    /// `inf` in the output) for a NaN or infinite input. Here such an input is an error.
    None,
    /// `missing="drop"` (the default): observations with a non-finite `exog` or `endog` are
    /// dropped, and so are non-finite `xvals`.
    #[default]
    Drop,
    /// `missing="raise"`: a non-finite value in `exog` or `endog` is an error. With `xvals`
    /// statsmodels always raises, whether or not `xvals` is finite, and so does this crate.
    Raise,
}

impl FromStr for Missing {
    type Err = Error;

    /// Parses `"none"`, `"drop"` and `"raise"`, the strings statsmodels accepts.
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(Self::None),
            "drop" => Ok(Self::Drop),
            "raise" => Ok(Self::Raise),
            _ => Err(Error::InvalidInput(format!(
                "missing can only be 'none', 'drop' or 'raise', got '{s}'"
            ))),
        }
    }
}

/// Options of [`lowess`], mirroring the keyword arguments
/// `lowess(endog, exog, frac=2/3, it=3, delta=0.0, xvals=None, is_sorted=False,
/// missing='drop', return_sorted=True)`.
///
/// The struct is `#[non_exhaustive]`: start from [`LowessOptions::new`] and use the builder
/// methods.
///
/// ```
/// use ferrometrics::nonparametric::{LowessOptions, Missing};
///
/// // Python: lowess(y, x, frac=0.3, it=0, delta=0.5, missing="raise", return_sorted=False)
/// let opts = LowessOptions::new()
///     .frac(0.3)
///     .it(0)
///     .delta(0.5)
///     .missing(Missing::Raise)
///     .return_sorted(false);
/// assert_eq!(opts.it, 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LowessOptions {
    /// `frac`: the fraction of the data used for each local fit, in `[0, 1]` (default 2/3). The
    /// window has `int(frac * n + 1e-10)` points, at least 2 and at most `n`.
    pub frac: f64,
    /// `it`: the number of residual-based reweightings (default 3). It must not be negative
    /// (statsmodels returns uninitialized memory for a negative `it` without `xvals`).
    pub it: i64,
    /// `delta`: the distance within which the fit is interpolated linearly instead of computed
    /// by a local regression (default 0). It must be non-negative; statsmodels ignores a
    /// negative `delta`, and accepts NaN, which acts as infinity. `xvals` needs `delta == 0`.
    pub delta: f64,
    /// `xvals`: the points at which to evaluate the fit. When given, `return_sorted` is
    /// ignored and the result has one fitted value per entry of `xvals`, in its order.
    pub xvals: Option<Vec<f64>>,
    /// `is_sorted`: the data (and `xvals`) are already in ascending order. Unlike statsmodels,
    /// which then returns meaningless numbers for unsorted data, unsorted data is an error.
    pub is_sorted: bool,
    /// `missing`: see [`Missing`] (default [`Missing::Drop`]).
    pub missing: Missing,
    /// `return_sorted`: return the fit sorted by `exog` with the dropped observations removed
    /// (default `true`), or one fitted value per input observation in the input order.
    pub return_sorted: bool,
}

impl Default for LowessOptions {
    fn default() -> Self {
        Self {
            frac: 2.0 / 3.0,
            it: 3,
            delta: 0.0,
            xvals: None,
            is_sorted: false,
            missing: Missing::Drop,
            return_sorted: true,
        }
    }
}

impl LowessOptions {
    /// The defaults of statsmodels: `frac=2/3, it=3, delta=0.0, xvals=None, is_sorted=False,
    /// missing='drop', return_sorted=True`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `frac`.
    pub fn frac(mut self, frac: f64) -> Self {
        self.frac = frac;
        self
    }

    /// Set `it`.
    pub fn it(mut self, it: i64) -> Self {
        self.it = it;
        self
    }

    /// Set `delta`.
    pub fn delta(mut self, delta: f64) -> Self {
        self.delta = delta;
        self
    }

    /// Set `xvals`.
    pub fn xvals(mut self, xvals: Vec<f64>) -> Self {
        self.xvals = Some(xvals);
        self
    }

    /// Set `is_sorted`.
    pub fn is_sorted(mut self, is_sorted: bool) -> Self {
        self.is_sorted = is_sorted;
        self
    }

    /// Set `missing`.
    pub fn missing(mut self, missing: Missing) -> Self {
        self.missing = missing;
        self
    }

    /// Set `return_sorted`.
    pub fn return_sorted(mut self, return_sorted: bool) -> Self {
        self.return_sorted = return_sorted;
        self
    }
}

/// Result of [`lowess`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LowessResult {
    /// The fitted values (the second column of the array statsmodels returns, or the 1-D array
    /// it returns for `return_sorted=False` and for `xvals`).
    ///
    /// * `xvals` given: one value per entry of `xvals`, in the order of `xvals`. A value is NaN
    ///   where no local regression is possible (fewer than two points with a weight above
    ///   1e-12 in the window of that point), as in statsmodels, which has no observation to
    ///   fall back on there.
    /// * otherwise with `return_sorted = true`: one value per valid observation, in ascending
    ///   order of `exog`.
    /// * otherwise (`return_sorted = false`): one value per input observation in the input
    ///   order, NaN for an observation dropped by `missing = Drop`.
    pub fitted: Vec<f64>,
    /// The first column of the array statsmodels returns for `return_sorted=True`: the sorted
    /// `exog` of the valid observations. `None` for `return_sorted = false` and with `xvals`.
    pub exog: Option<Vec<f64>>,
}

/// LOWESS, locally weighted scatterplot smoothing, like
/// `statsmodels.nonparametric.smoothers_lowess.lowess(endog, exog, ...)`.
///
/// Each fitted value is a weighted linear regression on the `int(frac * n + 1e-10)` nearest
/// observations (at least 2) with tricube weights; `it` further passes weight the observations
/// by a bisquare function of the residuals (6 times the median absolute residual and more
/// gives weight 0); `delta` skips the regressions at points closer than `delta` to the last one
/// and interpolates linearly. See [`LowessOptions`] for the keywords.
///
/// The observations are sorted with a stable sort, so equal `exog` values keep their input
/// order. numpy's `argsort` is not stable, and its order of equal values depends on the CPU. This
/// matters only where a group of equal `exog` values with different `endog` straddles the edge
/// of a window; then the statsmodels result depends on that order, and the crate returns the
/// one for the stable order.
///
/// # Differences from statsmodels
///
/// Invalid input is an error here where statsmodels returns undefined numbers or reads
/// uninitialized memory:
///
/// * `endog` and `exog` of different lengths, or no valid observation (statsmodels returns an
///   empty array);
/// * `frac` outside `[0, 1]` (statsmodels raises as well; `frac = 0` is allowed and gives
///   windows of 2 points), `delta` negative or NaN, `it` negative;
/// * `xvals` with a non-zero `delta` (statsmodels raises as well);
/// * `is_sorted` with data or `xvals` that is not ascending;
/// * NaN or infinity with [`Missing::None`] or [`Missing::Raise`].
///
/// A point whose window has fewer than two positive weights keeps its own `endog` value when
/// `xvals` is not given, and gets NaN when it is. A result that would contain an infinity or,
/// without `xvals`, NaN (an overflow, for values near `1e308`) is an error.
///
/// # Examples
///
/// ```
/// use ferrometrics::nonparametric::{LowessOptions, lowess};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: z = lowess(y, x, frac=0.5)   # a 2-column array: sorted x, fitted y
/// let x = [4.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0];
/// let y = [3.9, 1.2, 1.9, 3.2, 5.3, 5.8, 7.1, 8.2];
/// let fit = lowess(&y, &x, &LowessOptions::new().frac(0.5))?;
/// let sorted_x = fit.exog.as_ref().expect("return_sorted is true");
/// assert_eq!(sorted_x, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
/// assert_eq!(fit.fitted.len(), 8);
///
/// // Python: lowess(y, x, frac=0.5, return_sorted=False)   # input order
/// let same_order = lowess(&y, &x, &LowessOptions::new().frac(0.5).return_sorted(false))?;
/// assert!((same_order.fitted[1] - fit.fitted[0]).abs() < 1e-15);
///
/// // Python: lowess(y, x, frac=0.5, xvals=[2.5, 7.5])   # fit at new points
/// let at = lowess(&y, &x, &LowessOptions::new().frac(0.5).xvals(vec![2.5, 7.5]))?;
/// assert_eq!(at.fitted.len(), 2);
///
/// // Invalid input is an error: frac must be in [0, 1].
/// assert!(lowess(&y, &x, &LowessOptions::new().frac(1.5)).is_err());
/// # Ok(())
/// # }
/// ```
pub fn lowess(endog: &[f64], exog: &[f64], options: &LowessOptions) -> Result<LowessResult> {
    let frac = options.frac;
    if endog.len() != exog.len() {
        return Err(Error::InvalidInput(format!(
            "exog and endog must have same length, got {} and {}",
            exog.len(),
            endog.len()
        )));
    }
    if !(0.0..=1.0).contains(&frac) {
        return Err(Error::InvalidInput(format!(
            "Lowess `frac` must be in the range [0, 1], got {frac}"
        )));
    }
    if options.it < 0 {
        return Err(Error::InvalidInput(format!(
            "it must not be negative, got {}",
            options.it
        )));
    }
    if options.delta.is_nan() || options.delta < 0.0 {
        return Err(Error::InvalidInput(format!(
            "delta must be non-negative, got {}",
            options.delta
        )));
    }
    let it = usize::try_from(options.it).unwrap_or(usize::MAX);
    let given_xvals = options.xvals.is_some();
    if given_xvals && options.delta != 0.0 {
        return Err(Error::InvalidInput(
            "Cannot have non-zero 'delta' and 'xvals' values".into(),
        ));
    }
    let missing = options.missing;

    // `mask_valid = np.isfinite(exog) & np.isfinite(endog)`.
    let mask_valid: Vec<bool> = endog
        .iter()
        .zip(exog)
        .map(|(y, x)| y.is_finite() && x.is_finite())
        .collect();
    let all_valid = mask_valid.iter().all(|&v| v);
    if !all_valid && missing != Missing::Drop {
        return Err(Error::InvalidInput(match missing {
            Missing::Raise => "nan or inf found in data".into(),
            _ => "nan or inf found in data with missing='none' (statsmodels returns undefined \
                  numbers)"
                .into(),
        }));
    }
    let (mut x, mut y): (Vec<f64>, Vec<f64>) = if all_valid {
        (exog.to_vec(), endog.to_vec())
    } else {
        exog.iter()
            .zip(endog)
            .zip(&mask_valid)
            .filter(|&(_, &ok)| ok)
            .map(|((&x, &y), _)| (x, y))
            .unzip()
    };
    if x.is_empty() {
        return Err(Error::InvalidInput(
            "no valid observation: endog and exog are empty or have no finite pair".into(),
        ));
    }

    // `sort_index = np.argsort(x)`; stable here.
    let sort_index = if options.is_sorted {
        if x.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::InvalidInput(
                "is_sorted is true but exog is not in ascending order".into(),
            ));
        }
        None
    } else {
        let idx = stable_argsort(&x);
        x = idx.iter().map(|&i| x[i]).collect();
        y = idx.iter().map(|&i| y[i]).collect();
        Some(idx)
    };

    let Some(xvals_in) = options.xvals.as_deref() else {
        // Run LOWESS on the data points.
        let (yfit, _) = lowess_kernel(
            &y,
            &x,
            &x,
            vec![1.0; x.len()],
            frac,
            it,
            options.delta,
            false,
        )?;
        if options.return_sorted {
            return Ok(LowessResult {
                fitted: yfit,
                exog: Some(x),
            });
        }
        // Rebuild yfitted with the original indices.
        let mut fitted = match &sort_index {
            Some(idx) => unsort(&yfit, idx),
            None => yfit,
        };
        if !all_valid {
            fitted = scatter_valid(&fitted, &mask_valid);
        }
        return Ok(LowessResult { fitted, exog: None });
    };

    // Explicit `xvals`.
    if missing == Missing::Raise {
        // statsmodels raises here for any xvals, finite or not.
        return Err(Error::InvalidInput(
            "NaN values in xvals with missing='raise' (statsmodels raises for every xvals with \
             missing='raise')"
                .into(),
        ));
    }
    let xvals_mask: Vec<bool> = xvals_in.iter().map(|v| v.is_finite()).collect();
    let mut xvals_all_valid = xvals_mask.iter().all(|&v| v);
    if !xvals_all_valid && missing == Missing::None {
        return Err(Error::InvalidInput(
            "nan or inf found in xvals with missing='none' (statsmodels returns undefined \
             numbers)"
                .into(),
        ));
    }
    let mut xvalues: Vec<f64> = if xvals_all_valid {
        xvals_in.to_vec()
    } else {
        xvals_in.iter().copied().filter(|v| v.is_finite()).collect()
    };
    let xvals_sort_index = if options.is_sorted {
        if xvalues.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::InvalidInput(
                "is_sorted is true but xvals is not in ascending order".into(),
            ));
        }
        // statsmodels sets `xvals_all_valid = True` here, so with `is_sorted` the non-finite
        // xvals dropped above are not put back as NaN: the result is shorter than `xvals`.
        xvals_all_valid = true;
        None
    } else {
        let idx = stable_argsort(&xvalues);
        xvalues = idx.iter().map(|&i| xvalues[i]).collect();
        Some(idx)
    };

    // First run LOWESS on the data points to get the weights of the data points using it-1
    // iterations, the last iteration is done next.
    let weights = if it > 0 {
        let (_, w) = lowess_kernel(&y, &x, &x, vec![1.0; x.len()], frac, it - 1, 0.0, false)?;
        w
    } else {
        vec![1.0; x.len()]
    };
    // Then run once more using those weights at the points provided by xvals; no extra
    // iterations are performed here since the weights are fixed.
    let (yfit, _) = lowess_kernel(&y, &x, &xvalues, weights, frac, 0, 0.0, true)?;
    let mut fitted = match &xvals_sort_index {
        Some(idx) => unsort(&yfit, idx),
        None => yfit,
    };
    if !xvals_all_valid {
        fitted = scatter_valid(&fitted, &xvals_mask);
    }
    Ok(LowessResult { fitted, exog: None })
}

/// `np.argsort(x, kind="stable")` of finite values.
fn stable_argsort(x: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(Ordering::Equal));
    idx
}

/// `out = np.empty_like(sorted); out[sort_index] = sorted`.
fn unsort(sorted: &[f64], sort_index: &[usize]) -> Vec<f64> {
    let mut out = vec![f64::NAN; sorted.len()];
    for (&pos, &v) in sort_index.iter().zip(sorted) {
        out[pos] = v;
    }
    out
}

/// `out = np.full(len(mask), nan); out[mask] = values`.
fn scatter_valid(values: &[f64], mask: &[bool]) -> Vec<f64> {
    let mut it = values.iter();
    mask.iter()
        .map(|&ok| {
            if ok {
                it.next().copied().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// The Cython routine `_lowess(endog, exog, xvals, resid_weights, frac, it, delta,
/// given_xvals)`: returns `y_fit` at `xvals` and the final residual weights. `x` and `xvals` are
/// sorted and `x` is not empty; `it` is the argument of the Cython routine, which runs `it + 1`
/// passes.
#[allow(clippy::too_many_arguments)]
fn lowess_kernel(
    y: &[f64],
    x: &[f64],
    xvals: &[f64],
    mut resid_weights: Vec<f64>,
    frac: f64,
    it: usize,
    delta: f64,
    given_xvals: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    let out_n = xvals.len();
    if out_n == 0 {
        return Ok((Vec::new(), resid_weights));
    }

    // The number of neighbors in each regression: round up if close to integer, then
    // conform to 2 <= k <= n.
    let mut k = (frac * n as f64 + 1e-10) as usize;
    if k < 2 {
        k = 2;
    }
    if k > n {
        k = n;
    }

    let mut y_fit = vec![0.0; out_n];
    let mut weights = vec![0.0; k];

    let mut robiter = 0;
    loop {
        let mut i: usize = 0;
        let mut last_fit_i: isize = -1;
        let mut left_end: usize = 0;
        let mut right_end: usize = k;
        // Reinitialize y_fit each iteration.
        y_fit.iter_mut().for_each(|v| *v = 0.0);

        loop {
            // The x value at which we will fit this time.
            let xval = xvals[i];

            // Describe the neighborhood around the current xval.
            let radius;
            (left_end, right_end, radius) = update_neighborhood(x, xval, n, left_end, right_end);

            // Calculate the weights for the regression in this neighborhood, and whether at
            // least some weights are positive, so a regression is ok.
            let w = &mut weights[..right_end - left_end];
            let reg_ok = calculate_weights(x, w, &resid_weights, xval, left_end, right_end, radius);

            // If ok, run the regression.
            calculate_y_fit(
                x,
                y,
                i,
                xval,
                &mut y_fit,
                w,
                left_end,
                right_end,
                reg_ok,
                given_xvals,
            );

            // If we skipped some points (because of how delta was set), go back and fit them
            // by linear interpolation.
            if last_fit_i < i as isize - 1 {
                interpolate_skipped_fits(xvals, &mut y_fit, i, last_fit_i as usize);
            }

            // Update the last fit counter to indicate we've now fit this point. Find the next
            // i for which we'll run a regression.
            let (next_i, last) = update_indices(xvals, &mut y_fit, delta, i, out_n);
            i = next_i;
            last_fit_i = last as isize;

            if last_fit_i >= out_n as isize - 1 {
                break;
            }
        }

        if y_fit
            .iter()
            .any(|v| v.is_infinite() || (!given_xvals && v.is_nan()))
        {
            return Err(Error::NonFinite);
        }

        // Calculate residual weights.
        if !given_xvals {
            resid_weights = calculate_residual_weights(y, &y_fit);
        }
        if robiter == it {
            break;
        }
        robiter += 1;
    }
    Ok((y_fit, resid_weights))
}

/// `update_neighborhood`: the indices `[left_end, right_end)` of the k nearest neighbors of
/// `xval` and the radius of the neighborhood.
fn update_neighborhood(
    x: &[f64],
    xval: f64,
    n: usize,
    mut left_end: usize,
    mut right_end: usize,
) -> (usize, usize, f64) {
    // Shift both ends rightwards by one (so that the neighborhood still contains k points)
    // until the current point is in the center (or just to the left of the center) of the
    // neighborhood. Once the right end hits the end of the data, hold the neighborhood.
    while right_end < n && xval > (x[left_end] + x[right_end]) / 2.0 {
        left_end += 1;
        right_end += 1;
    }
    let radius = (xval - x[left_end]).max(x[right_end - 1] - xval);
    (left_end, right_end, radius)
}

/// numpy's pairwise summation (`np.sum` of a contiguous float64 array).
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0;
        for v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// `calculate_weights`: the tricube weights of the window times the residual weights, normalized
/// to sum 1. `weights` is the window `[left_end, right_end)`. Returns `false` when fewer than two
/// weights are positive (above 1e-12): no regression is possible.
fn calculate_weights(
    x: &[f64],
    weights: &mut [f64],
    resid_weights: &[f64],
    xval: f64,
    left_end: usize,
    right_end: usize,
    radius: f64,
) -> bool {
    for (w, &xj) in weights.iter_mut().zip(&x[left_end..right_end]) {
        // The distance measure, then the tricube function (1 - d^3)^3, as cube, 1 - ., cube.
        let d = (xj - xval).abs() / radius;
        let c = d * d * d;
        let t = 1.0 - c;
        *w = t * t * t;
    }
    for (w, &r) in weights.iter_mut().zip(&resid_weights[left_end..right_end]) {
        *w *= r;
    }
    let sum_weights = np_sum(weights);
    let num_nonzero_weights = weights.iter().filter(|&&w| w > 1e-12).count();
    if num_nonzero_weights < 2 {
        // Need at least 2 non-zero weights to get an okay regression fit.
        return false;
    }
    for w in weights.iter_mut() {
        *w /= sum_weights;
    }
    true
}

/// `calculate_y_fit`: the weighted local linear fit at `xval`, as the sum of the projection
/// vector times `y` over the window; sets `y_fit[i]`.
#[allow(clippy::too_many_arguments)]
fn calculate_y_fit(
    x: &[f64],
    y: &[f64],
    i: usize,
    xval: f64,
    y_fit: &mut [f64],
    weights: &[f64],
    left_end: usize,
    right_end: usize,
    reg_ok: bool,
    fill_with_nans: bool,
) {
    if !reg_ok {
        // A bad regression (weights all zeros): NaN with xvals, otherwise the original value.
        y_fit[i] = if fill_with_nans { f64::NAN } else { y[i] };
        return;
    }
    let xs = &x[left_end..right_end];
    let ys = &y[left_end..right_end];
    let mut sum_weighted_x = 0.0;
    for (w, xj) in weights.iter().zip(xs) {
        sum_weighted_x += w * xj;
    }
    let mut weighted_sqdev_x = 0.0;
    for (w, xj) in weights.iter().zip(xs) {
        let d = xj - sum_weighted_x;
        weighted_sqdev_x += w * (d * d);
    }
    // Force this to always be a positive value.
    let weighted_sqdev_x = weighted_sqdev_x.max(1e-12);
    for ((w, xj), yj) in weights.iter().zip(xs).zip(ys) {
        let p_i_j = w * (1.0 + (xval - sum_weighted_x) * (xj - sum_weighted_x) / weighted_sqdev_x);
        y_fit[i] += p_i_j * yj;
    }
}

/// `interpolate_skipped_fits`: linear interpolation between the fits at `last_fit_i` and `i`.
fn interpolate_skipped_fits(xvals: &[f64], y_fit: &mut [f64], i: usize, last_fit_i: usize) {
    let offset = last_fit_i + 1;
    let denom = xvals[i] - xvals[last_fit_i];
    for j in 0..i - offset {
        let a = (xvals[offset + j] - xvals[last_fit_i]) / denom;
        y_fit[offset + j] = a * y_fit[i] + (1.0 - a) * y_fit[last_fit_i];
    }
}

/// `update_indices`: the next point `i` at which to run a regression and the last point
/// `last_fit_i` whose fit is known (it has moved past the points tied with `i`).
fn update_indices(
    xvals: &[f64],
    y_fit: &mut [f64],
    delta: f64,
    i: usize,
    out_n: usize,
) -> (usize, usize) {
    let mut last_fit_i = i;
    // Points within delta of the current point skip the regression: jump to the last point
    // within delta, fit it, and interpolate in between. Tied x values copy the fit.
    //
    // `k` keeps the value of the last iteration after the loop, as a Cython loop over a C
    // integer does: `out_n - 1` when no point lies outside delta, so the regression is then run
    // at `out_n - 2` first. Without iterations it stays `last_fit_i`.
    let mut k = last_fit_i;
    let cutpoint = xvals[last_fit_i] + delta;
    for kk in last_fit_i + 1..out_n {
        k = kk;
        if xvals[kk] > cutpoint {
            break;
        }
        if xvals[kk] == xvals[last_fit_i] {
            // Tied with the previous x value: use the already fitted y.
            y_fit[kk] = y_fit[last_fit_i];
            last_fit_i = kk;
        }
    }
    // Always step forward.
    let next = k.saturating_sub(1).max(last_fit_i + 1);
    (next, last_fit_i)
}

/// `calculate_residual_weights`: the bisquare weights of the residuals scaled by six times their
/// median absolute value, for the next robustifying iteration.
fn calculate_residual_weights(y: &[f64], y_fit: &[f64]) -> Vec<f64> {
    let mut std_resid: Vec<f64> = y.iter().zip(y_fit).map(|(a, b)| (a - b).abs()).collect();
    let median = median(&std_resid);
    if median == 0.0 {
        for r in std_resid.iter_mut() {
            *r = f64::from(u8::from(*r > 0.0));
        }
    } else {
        let scale = 6.0 * median;
        for r in std_resid.iter_mut() {
            *r /= scale;
        }
    }
    // Some trimming of outlier residuals.
    for r in std_resid.iter_mut() {
        if *r > 1.0 {
            *r = 1.0;
        }
    }
    // bisquare: (1 - r^2)^2
    std_resid
        .iter()
        .map(|&r| {
            let tmp = 1.0 - r * r;
            tmp * tmp
        })
        .collect()
}

/// `np.median` of finite values.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}
