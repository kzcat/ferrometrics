//! Linear-algebra helpers shared by the models.

use nalgebra::{DMatrix, DVector, Dyn, SVD};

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
pub(crate) fn svd(x: &DMatrix<f64>) -> SVD<f64, Dyn, Dyn> {
    let (n, p) = x.shape();
    if n == 0 || p == 0 {
        return x.clone().svd(true, true);
    }
    if n < p {
        let t = svd(&x.transpose());
        return SVD {
            u: t.v_t.map(|v| v.transpose()),
            v_t: t.u.map(|u| u.transpose()),
            singular_values: t.singular_values,
        };
    }
    // nalgebra's own SVD is not accurate enough: for a whitened GLS design with condition
    // number 500 its `U S V'` misses the matrix by 2e-7 (relative), and QR-first variants
    // carry `sqrt(n) * eps` of rounding noise into the smallest singular value, so an
    // exactly rank-deficient design (`[1, c]` with a constant `c`, n = 351) got a "singular
    // value" of 1.7e-15 (relative) and was treated as full rank with coefficients of 1e8.
    // One-sided Jacobi on the columns of `X` has an error of order `eps` per column.
    let (u, singular_values, v) = jacobi_svd(x);
    SVD {
        u: Some(u),
        v_t: Some(v.transpose()),
        singular_values,
    }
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
        let s = svd(x);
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
        let s = svd(&x);
        assert!((s.singular_values[0] - 95f64.sqrt()).abs() < 1e-12);
        assert!(s.singular_values[1] < 1e-12);
        for (_, x) in cases() {
            let sv = svd(&x).singular_values;
            assert!(sv.as_slice().windows(2).all(|w| w[0] >= w[1]));
        }
    }

    #[test]
    fn pseudo_inverse_gives_minimum_norm_solution() {
        // y = 2 for rows [1, 2]: minimum-norm solution is (0.4, 0.8), as numpy.linalg.pinv.
        let x = DMatrix::from_fn(19, 2, |_, j| if j == 0 { 1.0 } else { 2.0 });
        let s = svd(&x);
        let tol = 1e-15 * s.singular_values.max();
        let b = s.pseudo_inverse(tol).unwrap() * nalgebra::DVector::from_element(19, 2.0);
        assert!(
            (b[0] - 0.4).abs() < 1e-12 && (b[1] - 0.8).abs() < 1e-12,
            "{b}"
        );
    }
}
