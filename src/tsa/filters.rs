//! Time series filters (`statsmodels.tsa.filters`).
//!
//! Only the Hodrick-Prescott filter, [`hpfilter`], is implemented so far.

use crate::error::{Error, Result};
use crate::validate::check_finite;

/// Hodrick-Prescott filter, like `statsmodels.tsa.filters.hp_filter.hpfilter(x, lamb)`.
///
/// Returns `(cycle, trend)`, in the order of statsmodels. The trend `T` minimizes
/// `sum((x[t] - T[t])^2) + lamb * sum(((T[t+1] - T[t]) - (T[t] - T[t-1]))^2)`, which
/// is the solution of the linear system `(I + lamb * K'K) T = x`, with the
/// `(n - 2) x n` second-difference matrix `K` (rows `[1, -2, 1]`). The cycle is
/// `x - T`.
///
/// statsmodels' default is `lamb = 1600`, for quarterly data. Ravn and Uhlig suggest
/// `6.25` (`1600 / 4^4`) for annual data and `129600` (`1600 * 3^4`) for monthly data.
/// `lamb = 0` gives a trend equal to `x`; `lamb -> infinity` approaches the least-squares
/// line.
///
/// statsmodels builds the matrix with `scipy.sparse` and calls `spsolve`. The system is
/// symmetric positive definite and pentadiagonal, so this function solves it by Gaussian
/// elimination on the band without pivoting, in O(n) time and memory. The condition
/// number of the system is about `1 + 16 * lamb`, so for a very large `lamb` (above
/// roughly 1e8) both implementations lose digits and agree with each other to fewer
/// than 7 digits.
///
/// Errors (`Error::InvalidInput`): fewer than 3 observations, a NaN or infinite value in
/// `x`, a `lamb` that is negative, NaN or infinite, and a solution that is not finite
/// (a `lamb` close to `f64::MAX`).
///
/// Divergences from statsmodels, which does none of these checks: with 2 observations
/// statsmodels returns the trend `x` and a zero cycle, here it is an error. It does not
/// check `lamb` either: a negative `lamb` gives a number (the system is no longer
/// positive definite for a large negative `lamb`) and NaN or infinity gives an array of NaN.
///
/// # Examples
///
/// ```
/// use ferrometrics::tsa::hpfilter;
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: cycle, trend = hpfilter(x, lamb=1600)
/// let x = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0];
/// let (cycle, trend) = hpfilter(&x, 1600.0)?;
/// // statsmodels 0.14.6: trend = [1.08457292, 2.0956245, 3.10662323, 4.11808147,
/// //                              5.12981997, 6.14221066, 7.15491934, 8.16814792]
/// let want = [
///     1.08457292, 2.0956245, 3.10662323, 4.11808147, 5.12981997, 6.14221066, 7.15491934,
///     8.16814792,
/// ];
/// for ((t, w), (c, v)) in trend.iter().zip(&want).zip(cycle.iter().zip(&x)) {
///     assert!((t - w).abs() < 1e-8);
///     // cycle = x - trend
///     assert!((c - (v - t)).abs() < 1e-12);
/// }
/// # Ok(())
/// # }
/// ```
pub fn hpfilter(x: &[f64], lamb: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    if n < 3 {
        return Err(Error::InvalidInput(format!(
            "hpfilter needs at least 3 observations, got {n}"
        )));
    }
    check_finite("x", x)?;
    if !(lamb.is_finite() && lamb >= 0.0) {
        return Err(Error::InvalidInput(format!(
            "lamb must be finite and non-negative, got {lamb}"
        )));
    }

    // A = I + lamb * K'K, symmetric pentadiagonal. K'K is the sum over the rows
    // [1, -2, 1] of K of their outer products, placed at columns r, r + 1, r + 2.
    // `d[i]` is A[i, i], `e[i]` is A[i + 1, i] and `f[i]` is A[i + 2, i].
    let mut d = vec![1.0; n];
    let mut e = vec![0.0; n];
    let mut f = vec![0.0; n];
    for r in 0..n - 2 {
        d[r] += lamb;
        d[r + 1] += 4.0 * lamb;
        d[r + 2] += lamb;
        e[r] -= 2.0 * lamb;
        e[r + 1] -= 2.0 * lamb;
        f[r] += lamb;
    }

    // Forward elimination of the two sub-diagonals. A is symmetric positive
    // definite, so no pivoting is needed. Row `i` keeps `d[i]`, `e[i]`, `f[i]` as its
    // entries on and right of the diagonal. The Schur complement stays symmetric, so
    // the entry shared by (i + 1, i + 2) and (i + 2, i + 1) is updated once.
    let mut t = x.to_vec();
    for i in 0..n - 1 {
        let m1 = e[i] / d[i];
        d[i + 1] -= m1 * e[i];
        t[i + 1] -= m1 * t[i];
        if i + 2 < n {
            e[i + 1] -= m1 * f[i];
            let m2 = f[i] / d[i];
            d[i + 2] -= m2 * f[i];
            t[i + 2] -= m2 * t[i];
        }
    }
    // Back substitution.
    t[n - 1] /= d[n - 1];
    t[n - 2] = (t[n - 2] - e[n - 2] * t[n - 1]) / d[n - 2];
    for i in (0..n - 2).rev() {
        t[i] = (t[i] - e[i] * t[i + 1] - f[i] * t[i + 2]) / d[i];
    }

    if t.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "hpfilter: the solution is not finite for lamb = {lamb}"
        )));
    }
    // The trend can overshoot the range of x, so `x - trend` can overflow even when both are
    // finite (values near `f64::MAX`).
    let cycle: Vec<f64> = x.iter().zip(&t).map(|(v, tr)| v - tr).collect();
    if cycle.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "hpfilter: the cycle is not finite for lamb = {lamb}"
        )));
    }
    Ok((cycle, t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_series_is_its_own_trend() {
        // K x = 0 for a straight line, so T = x for every lamb.
        let x: Vec<f64> = (0..20).map(|i| 3.0 + 0.5 * i as f64).collect();
        for lamb in [0.0, 1.0, 1600.0, 1e6] {
            let (cycle, trend) = hpfilter(&x, lamb).unwrap();
            for i in 0..x.len() {
                assert!(
                    (trend[i] - x[i]).abs() < 1e-9 * (1.0 + lamb.sqrt()),
                    "{lamb}"
                );
                assert!(cycle[i].abs() < 1e-8 * (1.0 + lamb.sqrt()), "{lamb}");
            }
        }
    }

    #[test]
    fn matches_dense_solution() {
        // Compare with a dense Cholesky solve of (I + lamb K'K) T = x.
        let x = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0, 2.0, 8.0];
        let n = x.len();
        for lamb in [0.5, 6.25, 1600.0] {
            let mut a = nalgebra::DMatrix::<f64>::identity(n, n);
            for r in 0..n - 2 {
                let k = [1.0, -2.0, 1.0];
                for (i, ki) in k.iter().enumerate() {
                    for (j, kj) in k.iter().enumerate() {
                        a[(r + i, r + j)] += lamb * ki * kj;
                    }
                }
            }
            let want = a
                .cholesky()
                .unwrap()
                .solve(&nalgebra::DVector::from_column_slice(&x));
            let (_, trend) = hpfilter(&x, lamb).unwrap();
            for i in 0..n {
                assert!(
                    (trend[i] - want[i]).abs() < 1e-10 * want[i].abs().max(1.0),
                    "{lamb} {i} {} {}",
                    trend[i],
                    want[i]
                );
            }
        }
    }
}
