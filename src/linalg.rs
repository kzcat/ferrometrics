//! Linear-algebra helpers shared by the models.

use nalgebra::{DMatrix, DVector, Dyn, SVD};

use crate::error::{Error, Result};

/// Singular value decomposition that is accurate for rank-deficient matrices.
///
/// `nalgebra`'s SVD can return wrong singular values for some exactly
/// rank-deficient inputs. For example, a 19 x 2 matrix whose rows are all
/// `[1, 2]` gets a largest singular value of 10.33 instead of `sqrt(95)` = 9.75,
/// and `U S V'` misses the input by 3.0. Regressions built on it then return
/// wrong coefficients without any error.
///
/// This function uses a one-sided Jacobi SVD, which is accurate to working
/// precision for the singular values of a tall matrix, including the zero ones of
/// an exactly rank-deficient matrix. Wide matrices are handled through the
/// transpose. The result is a regular `nalgebra::SVD` with `u` and `v_t` set, so
/// `rank`, `pseudo_inverse` and `solve` work as usual.
///
/// The input is first divided by a power of two near its largest entry (an exact
/// operation), so sums of squares inside the decomposition cannot overflow or
/// underflow; the singular values are scaled back afterwards. Non-finite input,
/// or singular values beyond the range of `f64`, return an error instead of the
/// NaN singular values that used to make `SVD::rank` panic.
pub(crate) fn svd(x: &DMatrix<f64>) -> Result<SVD<f64, Dyn, Dyn>> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let (n, p) = x.shape();
    if n == 0 || p == 0 {
        return Ok(x.clone().svd(true, true));
    }
    if n < p {
        let t = svd(&x.transpose())?;
        return Ok(SVD {
            u: t.v_t.map(|v| v.transpose()),
            v_t: t.u.map(|u| u.transpose()),
            singular_values: t.singular_values,
        });
    }
    let amax = x.amax();
    if amax == 0.0 {
        let (u, singular_values, v) = jacobi_svd(x);
        return Ok(SVD {
            u: Some(u),
            v_t: Some(v.transpose()),
            singular_values,
        });
    }
    // 2^floor(log2(amax)): dividing by it is exact, entries end up in [-2, 2].
    let scale = 2f64.powi(amax.log2().floor() as i32);
    // nalgebra's own SVD is not accurate enough: for a whitened GLS design with condition
    // number 500 its `U S V'` misses the matrix by 2e-7 (relative), and QR-first variants
    // carry `sqrt(n) * eps` of rounding noise into the smallest singular value, so an
    // exactly rank-deficient design (`[1, c]` with a constant `c`, n = 351) got a "singular
    // value" of 1.7e-15 (relative) and was treated as full rank with coefficients of 1e8.
    // One-sided Jacobi on the columns of `X` has an error of order `eps` per column.
    let (u, scaled, v) = jacobi_svd(&(x / scale));
    let singular_values = scaled * scale;
    if singular_values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "the matrix is too large for double precision; rescale the data".into(),
        ));
    }
    Ok(SVD {
        u: Some(u),
        v_t: Some(v.transpose()),
        singular_values,
    })
}

/// Largest singular value of a design that the estimators accept, and the
/// inverse of the smallest nonzero one. Within this range `X'X`, `pinv(X)` and
/// `pinv(X) pinv(X)'` (the covariance of the estimates) stay finite and keep
/// full precision in double arithmetic; outside it standard errors overflow to
/// infinity or underflow to zero.
pub(crate) const MAX_SINGULAR_VALUE: f64 = 1e150;

/// Reject a design whose singular values (those above the rank cut-off `tol`)
/// are outside `[1 / MAX_SINGULAR_VALUE, MAX_SINGULAR_VALUE]`.
pub(crate) fn check_scale(singular_values: &DVector<f64>, tol: f64, what: &str) -> Result<()> {
    let max = singular_values.max();
    let min_used = singular_values
        .iter()
        .copied()
        .filter(|&s| s > tol)
        .fold(f64::INFINITY, f64::min);
    if max > MAX_SINGULAR_VALUE || (min_used.is_finite() && min_used < 1.0 / MAX_SINGULAR_VALUE) {
        return Err(Error::InvalidInput(format!(
            "the {what} is too large or too small for double precision (singular values \
             between {min_used:e} and {max:e}; supported range 1e-150..1e150); rescale the data"
        )));
    }
    Ok(())
}

/// One-sided (Hestenes) Jacobi SVD of an `n x p` matrix with `n >= p`: `a = U diag(s) V'`,
/// returned as `(U, s, V)` with `s` sorted in decreasing order. Columns of `U`
/// that belong to a zero singular value are zero.
fn jacobi_svd(a: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>) {
    let n = a.ncols();
    let mut w = a.clone();
    let mut v = DMatrix::<f64>::identity(n, n);
    for _sweep in 0..60 {
        let mut rotated = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for k in 0..w.nrows() {
                    let (x, y) = (w[(k, i)], w[(k, j)]);
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if gamma == 0.0 || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for m in [&mut w, &mut v] {
                    for k in 0..m.nrows() {
                        let (x, y) = (m[(k, i)], m[(k, j)]);
                        m[(k, i)] = c * x - s * y;
                        m[(k, j)] = s * x + c * y;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = (0..n).map(|j| w.column(j).norm()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let mut u = DMatrix::zeros(w.nrows(), n);
    let mut v_sorted = DMatrix::zeros(n, n);
    let mut s = DVector::zeros(n);
    for (new, &old) in order.iter().enumerate() {
        s[new] = norms[old];
        if norms[old] > 0.0 {
            u.set_column(new, &(w.column(old) / norms[old]));
        }
        v_sorted.set_column(new, &v.column(old));
    }
    (u, s, v_sorted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruction_error(x: &DMatrix<f64>) -> f64 {
        let s = svd(x).unwrap();
        let r = s.u.as_ref().unwrap()
            * DMatrix::from_diagonal(&s.singular_values)
            * s.v_t.as_ref().unwrap();
        (r - x).abs().max() / x.abs().max().max(1.0)
    }

    fn cases() -> Vec<(&'static str, DMatrix<f64>)> {
        vec![
            (
                "identical rows",
                DMatrix::from_fn(19, 2, |_, j| if j == 0 { 1.0 } else { 2.0 }),
            ),
            (
                "duplicated column",
                DMatrix::from_fn(30, 3, |i, j| if j == 0 { 1.0 } else { i as f64 }),
            ),
            (
                "linear combination",
                DMatrix::from_fn(50, 4, |i, j| {
                    let a = (i as f64 * 0.37).sin();
                    let b = (i as f64 * 0.11).cos();
                    [1.0, a, b, 2.0 * a - 3.0 * b + 1.0][j]
                }),
            ),
            (
                "full dummy set and constant",
                DMatrix::from_fn(40, 4, |i, j| match j {
                    0 => 1.0,
                    k => f64::from(u8::from(i % 3 == k - 1)),
                }),
            ),
            (
                "full rank",
                DMatrix::from_fn(25, 3, |i, j| ((i * 7 + j * 3) % 11) as f64 - 5.0),
            ),
            (
                "wide",
                DMatrix::from_fn(2, 5, |i, j| ((i + 1) * (j + 2)) as f64),
            ),
            ("all zero", DMatrix::zeros(6, 2)),
        ]
    }

    #[test]
    fn reconstructs_rank_deficient_and_full_rank_matrices() {
        for (name, x) in cases() {
            let err = reconstruction_error(&x);
            assert!(err < 1e-13, "{name}: relative reconstruction error {err:e}");
        }
    }

    #[test]
    fn singular_values_are_sorted_and_correct() {
        let x = DMatrix::from_fn(19, 2, |_, j| if j == 0 { 1.0 } else { 2.0 });
        let s = svd(&x).unwrap();
        assert!((s.singular_values[0] - 95f64.sqrt()).abs() < 1e-12);
        assert!(s.singular_values[1] < 1e-12);
        for (_, x) in cases() {
            let sv = svd(&x).unwrap().singular_values;
            assert!(sv.as_slice().windows(2).all(|w| w[0] >= w[1]));
        }
    }

    #[test]
    fn pseudo_inverse_gives_minimum_norm_solution() {
        // y = 2 for rows [1, 2]: minimum-norm solution is (0.4, 0.8), as numpy.linalg.pinv.
        let x = DMatrix::from_fn(19, 2, |_, j| if j == 0 { 1.0 } else { 2.0 });
        let s = svd(&x).unwrap();
        let tol = 1e-15 * s.singular_values.max();
        let b = s.pseudo_inverse(tol).unwrap() * nalgebra::DVector::from_element(19, 2.0);
        assert!(
            (b[0] - 0.4).abs() < 1e-12 && (b[1] - 0.8).abs() < 1e-12,
            "{b}"
        );
    }

    #[test]
    fn scaling_keeps_extreme_magnitudes_finite_and_exact() {
        let base = DMatrix::from_fn(30, 3, |i, j| ((i * 7 + j * 3) % 11) as f64 - 5.0);
        let reference = svd(&base).unwrap().singular_values;
        for scale in [
            2f64.powi(500),
            2f64.powi(-500),
            2f64.powi(1000),
            2f64.powi(-1000),
        ] {
            let s = svd(&(&base * scale)).unwrap().singular_values;
            for (got, want) in s.iter().zip(reference.iter()) {
                // Power-of-two scaling is exact, so the values match bit for bit.
                assert_eq!(*got, want * scale, "scale {scale:e}");
            }
        }
    }

    #[test]
    fn rejects_non_finite_input_and_overflowing_singular_values() {
        let mut x = DMatrix::from_element(4, 2, 1.0);
        x[(0, 0)] = f64::NAN;
        assert!(svd(&x).is_err());
        // Each entry is finite, but the largest singular value exceeds f64::MAX.
        let huge = DMatrix::from_element(100, 2, f64::MAX / 2.0);
        assert!(svd(&huge).is_err());
    }

    #[test]
    fn check_scale_bounds() {
        let ok = DVector::from_vec(vec![1e10, 1.0, 1e-10, 0.0]);
        assert!(check_scale(&ok, 1e-20, "design").is_ok());
        assert!(check_scale(&DVector::from_vec(vec![1e151, 1.0]), 0.0, "design").is_err());
        assert!(check_scale(&DVector::from_vec(vec![1.0, 1e-151]), 1e-200, "design").is_err());
        // A value below the rank cut-off is treated as zero and not checked.
        assert!(check_scale(&DVector::from_vec(vec![1.0, 1e-151]), 1e-15, "design").is_ok());
    }
}
