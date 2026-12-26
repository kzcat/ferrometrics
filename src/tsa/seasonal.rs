//! Seasonal decomposition by moving averages
//! (`statsmodels.tsa.seasonal.seasonal_decompose`).

use nalgebra::DMatrix;

use crate::error::{Error, Result};
use crate::validate::check_finite;

/// Type of the seasonal component (`model` argument of `seasonal_decompose`).
///
/// statsmodels takes any string and treats one that starts with `"m"` as multiplicative;
/// here the two models are variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DecomposeModel {
    /// `"additive"`: `Y[t] = T[t] + S[t] + e[t]` (default).
    #[default]
    Additive,
    /// `"multiplicative"`: `Y[t] = T[t] * S[t] * e[t]`. Needs strictly positive data.
    Multiplicative,
}

/// How many points the trend is extrapolated from (`extrapolate_trend` argument of
/// `seasonal_decompose`).
///
/// The NaN values the moving average leaves at the ends of the trend are replaced by a
/// least-squares line through the `n + 1` closest defined points (fewer when there are not
/// that many, and see [`seasonal_decompose`] for the points used).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExtrapolateTrend {
    /// `extrapolate_trend = n`: use `n + 1` points. `Points(0)` (the default) leaves the NaN
    /// values at the ends of the trend. A negative number in Python is the same as 0.
    Points(usize),
    /// `extrapolate_trend = "freq"`: use `period` points, the same as `Points(period - 1)`.
    Freq,
}

impl Default for ExtrapolateTrend {
    fn default() -> Self {
        Self::Points(0)
    }
}

/// Options of [`seasonal_decompose`], with the statsmodels defaults: additive model, the
/// centered moving average of length `period` (or `period + 1` with half weights at the ends
/// when `period` is even), `two_sided = true` and no extrapolation.
///
/// The struct is `#[non_exhaustive]`; build it with [`SeasonalDecomposeOptions::new`] and the
/// chained setters.
///
/// ```
/// use ferrometrics::tsa::{DecomposeModel, ExtrapolateTrend, SeasonalDecomposeOptions};
///
/// let opts = SeasonalDecomposeOptions::new()
///     .model(DecomposeModel::Multiplicative)
///     .extrapolate_trend(ExtrapolateTrend::Freq);
/// assert!(opts.two_sided);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SeasonalDecomposeOptions {
    /// Additive (default) or multiplicative seasonal component.
    pub model: DecomposeModel,
    /// Filter coefficients (`filt`); `None` uses the default moving average of the period.
    pub filt: Option<Vec<f64>>,
    /// `true` (default): a centered moving average. `false`: the coefficients are for past
    /// values only.
    pub two_sided: bool,
    /// Extrapolation of the trend at the ends (default: none).
    pub extrapolate_trend: ExtrapolateTrend,
}

impl Default for SeasonalDecomposeOptions {
    fn default() -> Self {
        Self {
            model: DecomposeModel::Additive,
            filt: None,
            two_sided: true,
            extrapolate_trend: ExtrapolateTrend::Points(0),
        }
    }
}

impl SeasonalDecomposeOptions {
    /// The statsmodels defaults (same as `SeasonalDecomposeOptions::default()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Additive or multiplicative model.
    pub fn model(mut self, model: DecomposeModel) -> Self {
        self.model = model;
        self
    }

    /// Filter coefficients, as `filt` in statsmodels.
    pub fn filt(mut self, filt: Vec<f64>) -> Self {
        self.filt = Some(filt);
        self
    }

    /// Centered (`true`) or one-sided (`false`) moving average.
    pub fn two_sided(mut self, two_sided: bool) -> Self {
        self.two_sided = two_sided;
        self
    }

    /// Extrapolate the trend at the ends.
    pub fn extrapolate_trend(mut self, extrapolate_trend: ExtrapolateTrend) -> Self {
        self.extrapolate_trend = extrapolate_trend;
        self
    }
}

/// Result of [`seasonal_decompose`] (`statsmodels.tsa.seasonal.DecomposeResult`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecomposeResult {
    /// The series that was decomposed.
    pub observed: Vec<f64>,
    /// The seasonal component: the period averages repeated over the series.
    pub seasonal: Vec<f64>,
    /// The trend. NaN at the ends where the moving average is undefined (the first
    /// `ceil(len(filt) / 2) - 1` and last `ceil(len(filt) / 2) - len(filt) % 2` values when
    /// `two_sided`, the first `len(filt) - 1` otherwise), unless `extrapolate_trend` replaces
    /// them.
    pub trend: Vec<f64>,
    /// The residual. NaN where the trend is NaN.
    pub resid: Vec<f64>,
    /// The weights of a robust fit; all ones for this decomposition.
    pub weights: Vec<f64>,
    /// Number of observations.
    pub nobs: usize,
}

/// Sum of `a` in the order of numpy's `np.add.reduce` for a float64 vector: blocks of 8
/// accumulators for 8 to 128 elements, halves (the left one a multiple of 8 long) above that.
fn numpy_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for v in a {
            res += v;
        }
        res
    } else if n <= 128 {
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
        for v in &a[i..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        numpy_sum(&a[..n2]) + numpy_sum(&a[n2..])
    }
}

/// `np.linalg.lstsq(np.c_[np.arange(first, last), np.ones(last - first)], y, rcond=-1)[0]`:
/// the minimum-norm least-squares `(slope, intercept)`, with singular values at or below
/// `eps * largest` treated as zero.
fn fit_line(first: usize, last: usize, y: &[f64]) -> Result<(f64, f64)> {
    let m = last - first;
    let a = DMatrix::from_fn(m, 2, |i, j| if j == 0 { (first + i) as f64 } else { 1.0 });
    let svd = crate::linalg::svd(&a)?;
    let (u, v_t) = match (&svd.u, &svd.v_t) {
        (Some(u), Some(v_t)) => (u, v_t),
        _ => return Err(Error::LinAlg("seasonal_decompose: no SVD factors".into())),
    };
    let cutoff = f64::EPSILON * svd.singular_values.max();
    let mut coef = [0.0; 2];
    for (k, &s) in svd.singular_values.iter().enumerate() {
        if s > cutoff {
            let proj: f64 = (0..m).map(|i| u[(i, k)] * y[i]).sum::<f64>() / s;
            for (j, c) in coef.iter_mut().enumerate() {
                *c += proj * v_t[(k, j)];
            }
        }
    }
    Ok((coef[0], coef[1]))
}

/// `_extrapolate_trend`: replace the NaN at the ends of `trend` (the first `front` and the
/// values after `back`) by the least-squares line through the closest `npoints` points.
fn extrapolate_trend_ends(
    trend: &mut [f64],
    front: usize,
    back: usize,
    npoints: usize,
) -> Result<()> {
    let front_last = front.saturating_add(npoints).min(back);
    let back_first = front.max(back.saturating_sub(npoints));
    if front > 0 {
        let (k, n) = fit_line(front, front_last, &trend[front..front_last])?;
        for (i, t) in trend[..front].iter_mut().enumerate() {
            *t = i as f64 * k + n;
        }
    }
    if back + 1 < trend.len() {
        let (k, n) = fit_line(back_first, back, &trend[back_first..back])?;
        for (i, t) in trend.iter_mut().enumerate().skip(back + 1) {
            *t = i as f64 * k + n;
        }
    }
    Ok(())
}

/// Seasonal decomposition using moving averages, like
/// `statsmodels.tsa.seasonal.seasonal_decompose(x, model, filt, period, two_sided,
/// extrapolate_trend)`.
///
/// The trend is a convolution of `x` with the filter (`convolution_filter`), optionally
/// extrapolated at the ends. It is removed from the series (`x - trend`, or `x / trend` for the
/// multiplicative model), the mean of each phase of the cycle (ignoring the NaN of the ends)
/// is centered (minus its mean, or divided by it) and repeated over the series as the seasonal
/// component, and the residual is what is left: `x - trend - seasonal`, or
/// `x / seasonal / trend`. Operations are in the order of statsmodels.
///
/// `period` is the number of observations per cycle (4 for quarterly, 12 for monthly data).
/// ferrometrics has no pandas index to infer it from, so it is required. The default filter is
/// `[0.5, 1, ..., 1, 0.5] / period` for an even period and `period` weights of `1 / period`
/// for an odd one.
///
/// With `extrapolate_trend = n > 0` the trend at the front is replaced by the line fitted to
/// the points `front .. min(front + n + 1, back)` and at the back by the one through
/// `max(front, back - n - 1) .. back`, where `front` and `back` are the first and last indices
/// of the trend that are not NaN; as in statsmodels the last point (`back`) is not a fit
/// point. A one-sided filter has no NaN at the back. The fit is the minimum-norm least-squares
/// solution of `np.linalg.lstsq(..., rcond=-1)`, so two defined trend values give a line
/// through one point.
///
/// Errors (`Error::InvalidInput`), as statsmodels raises `ValueError` unless noted:
/// * a NaN or infinite value in `x`;
/// * the multiplicative model with a zero or negative value;
/// * fewer than `2 * period` observations;
/// * a filter longer than the series (statsmodels fails with a broadcasting error).
///
/// Divergences from statsmodels, which does none of these:
/// * `period < 2` is an error. statsmodels accepts 1 (the trend is `x`, the seasonal and
///   residual components are 0) and fails with a division or dimension error for 0.
/// * an empty filter or one with a NaN or infinite coefficient is an error (statsmodels fails
///   on an empty one and returns all NaN for the others).
/// * a result that is not finite where statsmodels would give NaN or infinity by accident is
///   an error: an overflow, a multiplicative trend that is zero (a filter with negative
///   coefficients, or an extrapolated trend that crosses zero), or a filter that leaves
///   fewer valid trend values than `period` (a phase of the cycle then has no value, and
///   statsmodels returns NaN for the whole seasonal and residual).
/// * with `extrapolate_trend` and fewer than two defined trend values (a filter as long as
///   the series) statsmodels fits a line to no point and returns 0 for the extrapolated
///   values; here it is an error.
///
/// Rounding: statsmodels adds the products of each filter window with numpy's BLAS dot product,
/// whose summation order depends on the length of the window and on the CPU, and extrapolates
/// with LAPACK's SVD least squares. Here the products are added left to right and the line is
/// fitted with the crate's SVD, so the results agree to a few units in the last place (up to
/// about 15 `eps * max|x|` in the parity fixtures). Without extrapolation the results were
/// bit for bit equal for default filters of 5 and 7 coefficients (periods 4 and 7) in a check
/// of 4 decompositions each of two series, and not for 13 (period 12).
/// scipy switches from this direct sum to an FFT only for inputs of millions of multiply-adds.
///
/// Multi-column input, pandas index handling and `plot` are not implemented.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::{ExtrapolateTrend, SeasonalDecomposeOptions, seasonal_decompose};
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: res = seasonal_decompose(x, model="additive", period=4)
/// let x = [10.0, 14.0, 9.0, 3.0, 12.0, 16.0, 11.0, 5.0, 14.0, 18.0, 13.0, 7.0];
/// let res = seasonal_decompose(&x, 4, &SeasonalDecomposeOptions::new())?;
/// // statsmodels 0.14.6: trend = [nan, nan, 9.25, 9.75, ..., 12.75, nan, nan],
/// //   seasonal = [1.75, 5.25, -0.25, -6.75] repeated, resid = [nan, nan, 0, ..., 0, nan, nan].
/// // The trend is NaN for the first 2 and the last 2 observations.
/// assert!(res.trend[0].is_nan() && res.trend[1].is_nan() && res.trend[11].is_nan());
/// assert!((res.trend[2] - 9.25).abs() < 1e-12 && (res.trend[9] - 12.75).abs() < 1e-12);
/// for (t, s) in res.seasonal.iter().enumerate() {
///     assert!((s - [1.75, 5.25, -0.25, -6.75][t % 4]).abs() < 1e-12);
/// }
/// assert!(res.resid[2].abs() < 1e-12 && res.resid[0].is_nan());
///
/// // Python: seasonal_decompose(x, period=4, extrapolate_trend="freq").trend
/// let opts = SeasonalDecomposeOptions::new().extrapolate_trend(ExtrapolateTrend::Freq);
/// let res = seasonal_decompose(&x, 4, &opts)?;
/// assert!((res.trend[0] - 8.25).abs() < 1e-12 && (res.trend[11] - 13.75).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn seasonal_decompose(
    x: &[f64],
    period: usize,
    options: &SeasonalDecomposeOptions,
) -> Result<DecomposeResult> {
    let nobs = x.len();
    check_finite("x", x)?;
    let multiplicative = options.model == DecomposeModel::Multiplicative;
    if multiplicative && x.iter().any(|&v| v <= 0.0) {
        return Err(Error::InvalidInput(
            "multiplicative seasonality is not appropriate for zero and negative values".into(),
        ));
    }
    if period < 2 {
        return Err(Error::InvalidInput(format!(
            "period must be at least 2, got {period}"
        )));
    }
    if nobs / 2 < period {
        return Err(Error::InvalidInput(format!(
            "x must have 2 complete cycles, which requires {} observations, but x has {nobs}",
            period.saturating_mul(2)
        )));
    }

    let p = period as f64;
    let default_filt: Vec<f64>;
    let filt: &[f64] = match &options.filt {
        Some(f) => f,
        None => {
            default_filt = if period.is_multiple_of(2) {
                // np.array([0.5] + [1] * (period - 1) + [0.5]) / period
                let mut f = vec![1.0 / p; period + 1];
                f[0] = 0.5 / p;
                f[period] = 0.5 / p;
                f
            } else {
                vec![1.0 / p; period]
            };
            &default_filt
        }
    };
    if filt.is_empty() {
        return Err(Error::InvalidInput("filt must not be empty".into()));
    }
    check_finite("filt", filt)?;
    let nfilt = filt.len();
    if nfilt > nobs {
        return Err(Error::InvalidInput(format!(
            "filt has {nfilt} coefficients, more than the {nobs} observations"
        )));
    }

    // convolution_filter(x, filt, nsides): scipy.signal.convolve(x, filt, mode="valid") through
    // np.convolve (scipy picks the FFT only above about 5e6 multiply-adds), padded with NaN.
    // Output i is sum_k x[i + k] * filt[nfilt - 1 - k], k ascending, as np.correlate adds it.
    let (head, tail) = if options.two_sided {
        let half = nfilt.div_ceil(2);
        (half - 1, half - nfilt % 2)
    } else {
        (nfilt - 1, 0)
    };
    let mut trend = vec![f64::NAN; nobs];
    for i in 0..nobs - nfilt + 1 {
        let mut acc = 0.0;
        for k in 0..nfilt {
            acc += x[i + k] * filt[nfilt - 1 - k];
        }
        trend[head + i] = acc;
    }
    let front = head;
    let back = nobs - 1 - tail;
    check_finite("trend", &trend[front..=back])?;

    // statsmodels passes `extrapolate_trend + 1` points to `_extrapolate_trend` when
    // `extrapolate_trend > 0`, and `"freq"` is `period - 1`, so `period` points.
    let fit_points = match options.extrapolate_trend {
        ExtrapolateTrend::Freq => Some(period),
        ExtrapolateTrend::Points(0) => None,
        ExtrapolateTrend::Points(n) => Some(n.saturating_add(1)),
    };
    if let Some(npoints) = fit_points {
        if back - front < 1 {
            return Err(Error::InvalidInput(
                "extrapolate_trend needs at least 2 defined trend values".into(),
            ));
        }
        extrapolate_trend_ends(&mut trend, front, back, npoints)?;
        check_finite("trend", &trend)?;
    }
    let (first, last) = if fit_points.is_some() {
        (0, nobs - 1)
    } else {
        (front, back)
    };

    let detrended: Vec<f64> = if multiplicative {
        x.iter().zip(&trend).map(|(v, t)| v / t).collect()
    } else {
        x.iter().zip(&trend).map(|(v, t)| v - t).collect()
    };
    if detrended[first..=last].iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "the detrended series is not finite (a zero trend in the multiplicative model, \
             or an overflow)"
                .into(),
        ));
    }

    // seasonal_mean: pandas nanmean of detrended[i::period], the NaN counted as 0 and left
    // out of the count.
    let mut period_averages = Vec::with_capacity(period);
    for i in 0..period {
        let class: Vec<f64> = detrended
            .iter()
            .skip(i)
            .step_by(period)
            .map(|&v| if v.is_nan() { 0.0 } else { v })
            .collect();
        let count = detrended
            .iter()
            .skip(i)
            .step_by(period)
            .filter(|v| !v.is_nan())
            .count();
        if count == 0 {
            return Err(Error::InvalidInput(format!(
                "the trend is undefined for every observation of phase {i} of the cycle \
                 (the filter has {nfilt} coefficients for {nobs} observations)"
            )));
        }
        period_averages.push(numpy_sum(&class) / count as f64);
    }
    let mean = numpy_sum(&period_averages) / p;
    for a in period_averages.iter_mut() {
        if multiplicative {
            *a /= mean;
        } else {
            *a -= mean;
        }
    }
    if period_averages.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "the seasonal component is not finite (a zero mean of the period averages, or an \
             overflow)"
                .into(),
        ));
    }

    let seasonal: Vec<f64> = (0..nobs).map(|t| period_averages[t % period]).collect();
    let resid: Vec<f64> = if multiplicative {
        (0..nobs).map(|t| x[t] / seasonal[t] / trend[t]).collect()
    } else {
        (0..nobs).map(|t| detrended[t] - seasonal[t]).collect()
    };
    if resid[first..=last].iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "the residual is not finite (an overflow)".into(),
        ));
    }

    Ok(DecomposeResult {
        observed: x.to_vec(),
        seasonal,
        trend,
        resid,
        weights: vec![1.0; nobs],
        nobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_sum_adds_in_numpy_order() {
        // Below 8 elements: left to right. 1e16 + 1 + 1 loses both ones; 8 accumulators keep
        // the pairs of a longer vector apart.
        assert_eq!(numpy_sum(&[1e16, 1.0, 1.0]), 1e16);
        assert_eq!(numpy_sum(&[]), 0.0);
        let v: Vec<f64> = (0..300).map(|i| 0.1 * i as f64).collect();
        let naive: f64 = v.iter().sum();
        assert!((numpy_sum(&v) - naive).abs() < 1e-9);
        // 8 accumulators: element 8 is added to element 0, not to the running total.
        let mut w = vec![0.0; 16];
        w[0] = 1e16;
        w[8] = 1.0;
        w[1] = -1e16;
        w[9] = 1.0;
        // r0 = 1e16 + 1 = 1e16, r1 = -1e16 + 1 = -1e16 + 1 (exactly representable), sum 1 - 0.
        assert_eq!(numpy_sum(&w), 0.0);
    }

    #[test]
    fn fit_line_is_the_minimum_norm_least_squares_solution() {
        // Exact line y = 2 t + 1 through 4 points.
        let (k, n) = fit_line(3, 7, &[7.0, 9.0, 11.0, 13.0]).unwrap();
        assert!((k - 2.0).abs() < 1e-12 && (n - 1.0).abs() < 1e-12);
        // One point (t = 5, y = 3): the minimum-norm solution of 5 k + n = 3 is
        // (k, n) = 3 * (5, 1) / 26.
        let (k, n) = fit_line(5, 6, &[3.0]).unwrap();
        assert!((k - 15.0 / 26.0).abs() < 1e-12 && (n - 3.0 / 26.0).abs() < 1e-12);
    }
}
