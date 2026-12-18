//! Linear-algebra helpers shared by the models.

use nalgebra::{DMatrix, Dyn, SVD};

/// Singular value decomposition that is accurate for rank-deficient matrices.
///
/// `nalgebra`'s SVD can return wrong singular values for some exactly
/// rank-deficient inputs. For example, a 19 x 2 matrix whose rows are all
/// `[1, 2]` gets a largest singular value of 10.33 instead of `sqrt(95)` = 9.75,
/// and `U S V'` misses the input by 3.0. Regressions built on it then return
/// wrong coefficients without any error.
///
/// This function does what LAPACK's `gesvd` does for tall matrices: a
/// column-pivoted QR decomposition `X = Q R` first, then the SVD of the small
/// square factor `R`, so `X = (Q U_r) S V_r'`. Wide matrices are handled through
/// the transpose. The result is a regular `nalgebra::SVD` with `u` and `v_t`
/// set, so `rank`, `pseudo_inverse` and `solve` work as usual.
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
    let qr = x.clone().col_piv_qr();
    let q = qr.q();
    let mut r = qr.r();
    // `col_piv_qr` factors X P = Q R; undo the permutation so that X = Q R.
    qr.p().inv_permute_columns(&mut r);
    let inner = r.svd(true, true);
    SVD {
        u: inner.u.map(|u| q * u),
        v_t: inner.v_t,
        singular_values: inner.singular_values,
    }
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
