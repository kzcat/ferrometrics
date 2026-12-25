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
    svd_with(x, jacobi_svd)
}

type Kernel = fn(&DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>);

fn svd_with(x: &DMatrix<f64>, kernel: Kernel) -> Result<SVD<f64, Dyn, Dyn>> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let (n, p) = x.shape();
    if n == 0 || p == 0 {
        return Ok(x.clone().svd(true, true));
    }
    if n < p {
        let t = svd_with(&x.transpose(), kernel)?;
        return Ok(SVD {
            u: t.v_t.map(|v| v.transpose()),
            v_t: t.u.map(|u| u.transpose()),
            singular_values: t.singular_values,
        });
    }
    let amax = x.amax();
    if amax == 0.0 {
        let (u, singular_values, v) = kernel(x);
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
    let (u, scaled, v) = kernel(&(x / scale));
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

/// Smallest `n / p` for which `jacobi_svd` takes the preconditioned path.
const PRECONDITION_RATIO: usize = 2;

/// Smallest `n * p^2` for which `jacobi_svd` takes the preconditioned path. Below it
/// the plain one-sided Jacobi takes at most a few milliseconds (1,000 x 50, `n p^2` =
/// 2.5e6: 12 ms), and it keeps the rounding of the results for every design up to that
/// size exactly as it was before issue #20. That matters where a result is rounding
/// noise around an exact zero: the HAC variance of the GLM regression case seed 311
/// index 617 (n = 7, findings (k)) is 0 in exact arithmetic, and the preconditioned
/// path rounded it to a negative number where statsmodels and the plain path get a
/// positive one. The differential harness's designs (n <= 2,000, p <= 12) and the
/// parity fixtures stay below it.
const PRECONDITION_WORK: usize = 1_000_000;

/// Jacobi SVD of an `n x p` matrix with `n >= p`: `a = U diag(s) V'`, returned as
/// `(U, s, V)` with `s` sorted in decreasing order. Columns of `U` that belong to a
/// zero singular value are zero.
///
/// In both paths the singular values are the column norms of `W = a V` for an
/// orthogonal `V` that makes the columns of `W` orthogonal to working precision, and
/// `W` is formed from `a` itself, so an exactly rank-deficient `a` gets singular values
/// at the rounding level of its entries (relative `eps`, independent of `n`).
///
/// * Small or nearly square `a` (`n * p^2 < PRECONDITION_WORK` or
///   `n < PRECONDITION_RATIO * p`): one-sided (Hestenes) Jacobi on the columns of `a`
///   (`one_sided_jacobi`).
/// * Otherwise: preconditioned Jacobi (Drmač and Veselić, "New fast and accurate Jacobi
///   SVD algorithm", SIAM J. Matrix Anal. Appl. 29, 2008). The triangular factor `R`
///   of `a = Q R` is decomposed by one-sided Jacobi (a `p x p` problem), its right
///   singular vectors `V0` make `W = a V0` orthogonal up to the rounding of the QR,
///   and block Jacobi steps on the Gram matrix `W'W` (`preconditioned`) remove the
///   rest. Only `V` comes from the QR: its `sqrt(n) * eps` noise, which put a "singular
///   value" of 1.7e-15 (relative) into the exactly rank-deficient `[1, c]` design with
///   n = 351 when the singular values were taken from `R` (findings (a) 1), does not
///   reach the singular values. The cost is two QR-like passes and a few matrix
///   products over `a` instead of about ten Jacobi sweeps over all column pairs
///   (issue #20: 100,000 x 100 went from 6.5 s to well under a second).
fn jacobi_svd(a: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>) {
    let (rows, n) = a.shape();
    if n >= 2 && rows >= PRECONDITION_RATIO * n && rows * n * n >= PRECONDITION_WORK {
        let (w, v) = preconditioned(a);
        return finish(&w, &v);
    }
    one_sided_jacobi(a)
}

/// Most block steps in `preconditioned`. Measured on random, column-scaled and
/// rank-deficient designs from 50 x 5 to 1e6 x 10 (`linalg::tests::rank_survey`,
/// `accuracy_survey`): the first step brings the largest cosine between columns from
/// about 1e-15 to rounding level (2.2e-16 .. 2.8e-16) and the second no longer halves it.
const BLOCK_STEPS: usize = 8;

/// Largest cosine between two columns of `W` at which `preconditioned` stops: the
/// threshold of the one-sided sweeps, `eps`, up to the rounding of `W'W` itself.
const BLOCK_TOL: f64 = 2.0 * f64::EPSILON;

/// `(W, V)` with `W = a V`, `V` orthogonal and the columns of `W` orthogonal, for a tall
/// `a`: `V0` from the Jacobi SVD of the triangular factor of `a`, then block Jacobi
/// steps `W <- W Q`, `V <- V Q` with `Q` the eigenvectors of `W'W` (by two-sided Jacobi,
/// which keeps small eigenvalues of a nearly diagonal matrix accurate: a rotation
/// between a tiny column and a large one has an angle of the size of the tiny one, so
/// it does not leak the large column into it).
fn preconditioned(a: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    let r = triangular_factor(a);
    let p = r.ncols();
    let mut r_w = r;
    let mut v = DMatrix::<f64>::identity(p, p);
    jacobi_sweeps(&mut r_w, &mut v);
    let mut w = a * &v;
    let mut previous = f64::INFINITY;
    for step in 0..BLOCK_STEPS {
        let g = w.transpose() * &w;
        let off = if step == 0 {
            f64::INFINITY
        } else {
            off_diagonal(&g)
        };
        #[cfg(test)]
        tests::OFF_LOG.with(|l| l.borrow_mut().push(off));
        // The first step always runs: a column that belongs to a zero singular value is
        // `sqrt(n) * eps` noise after `a V0` (the QR's noise; 6.7e-14 of the largest
        // singular value for `[1, c]` with n = 100,000) and has to be rotated out, but it
        // is too short to take part in the stopping test (`NOISE_COLUMN`). After it, stop
        // at rounding level, or when a step no longer halves the largest cosine (the
        // floor set by the rounding of the Gram matrix).
        if off <= BLOCK_TOL || off > 0.5 * previous {
            break;
        }
        previous = off;
        let q = symmetric_jacobi(g);
        w = &w * &q;
        v = &v * &q;
    }
    (w, v)
}

/// Columns of `W` shorter than this fraction of the longest one are left out of the
/// stopping test of `preconditioned`. The columns of an exactly rank-deficient matrix
/// that belong to a zero singular value are rounding noise (at most 1.2e-16 of the
/// largest singular value in `linalg::tests::rank_survey`, for both the old and the new
/// kernel), and the cosine between two noise columns is anything up to 1, so it would
/// stop the steps early or never let them converge. They are still rotated with the
/// others; singular values this small are below the 1e-15 pinv cut-off anyway.
const NOISE_COLUMN: f64 = 1e-13;

/// Largest `|g_ij| / sqrt(g_ii g_jj)` over pairs of columns longer than `NOISE_COLUMN`
/// times the longest.
fn off_diagonal(g: &DMatrix<f64>) -> f64 {
    let n = g.ncols();
    let floor = NOISE_COLUMN * NOISE_COLUMN * g.diagonal().max();
    let mut worst: f64 = 0.0;
    for j in 0..n {
        for i in 0..j {
            if g[(i, i)] > floor && g[(j, j)] > floor {
                let d = (g[(i, i)] * g[(j, j)]).sqrt();
                worst = worst.max(g[(i, j)].abs() / d);
            }
        }
    }
    worst
}

/// Eigenvectors of a symmetric matrix by cyclic two-sided Jacobi (as columns).
fn symmetric_jacobi(mut g: DMatrix<f64>) -> DMatrix<f64> {
    let n = g.ncols();
    let mut q = DMatrix::<f64>::identity(n, n);
    for _sweep in 0..60 {
        let mut rotated = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let (alpha, beta, gamma) = (g[(i, i)], g[(j, j)], g[(i, j)]);
                if gamma == 0.0 || gamma.abs() <= f64::EPSILON * (alpha * beta).abs().sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                // g <- J' g J with J the rotation of columns (i, j) as in `one_sweep`.
                for k in 0..n {
                    let (x, y) = (g[(k, i)], g[(k, j)]);
                    g[(k, i)] = c * x - s * y;
                    g[(k, j)] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (g[(i, k)], g[(j, k)]);
                    g[(i, k)] = c * x - s * y;
                    g[(j, k)] = s * x + c * y;
                }
                g[(i, j)] = 0.0;
                g[(j, i)] = 0.0;
                for k in 0..n {
                    let (x, y) = (q[(k, i)], q[(k, j)]);
                    q[(k, i)] = c * x - s * y;
                    q[(k, j)] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    q
}

/// The `p x p` triangular factor `R` of `a = Q R` (`a` is `n x p`, `n >= p`), by a
/// tall-skinny QR: blocks of rows that fit in cache are factored one at a time, and
/// their stacked factors are factored again.
fn triangular_factor(a: &DMatrix<f64>) -> DMatrix<f64> {
    let (rows, p) = a.shape();
    let block = (2 * p).max(BLOCK_ENTRIES / p);
    if rows <= block {
        return a.clone().qr().r();
    }
    let blocks = rows.div_ceil(block);
    let size = rows.div_ceil(blocks);
    let mut stacked = DMatrix::zeros(blocks * p, p);
    let mut filled = 0;
    let mut start = 0;
    while start < rows {
        let len = size.min(rows - start);
        let r = a.rows(start, len).into_owned().qr().r();
        stacked.rows_mut(filled, r.nrows()).copy_from(&r);
        filled += r.nrows();
        start += len;
    }
    triangular_factor(&stacked.rows(0, filled).into_owned())
}

/// Entries of a block of rows in `triangular_factor` (800 KB, within a typical L2 cache).
const BLOCK_ENTRIES: usize = 100_000;

/// The iteration of `one_sided_jacobi` on contiguous column slices with vectorized dot
/// products (about twice as fast; the sums are rounded in a different order): rotate
/// pairs of columns of `w` (and the same pairs of `v`) until every pair is orthogonal
/// to working precision, at most 60 sweeps. Used for the triangular factor in
/// `preconditioned`.
fn jacobi_sweeps(w: &mut DMatrix<f64>, v: &mut DMatrix<f64>) {
    // Cyclic Jacobi converges quadratically, so the cap (the same as in
    // `one_sided_jacobi`) only bounds the work if rounding keeps a pair just above the
    // threshold; the result is then the last iterate, orthogonal to about that threshold.
    for _sweep in 0..60 {
        if !one_sweep(w, v) {
            break;
        }
    }
}

/// One cyclic sweep over all pairs; returns whether any pair was rotated.
fn one_sweep(w: &mut DMatrix<f64>, v: &mut DMatrix<f64>) -> bool {
    let (rows, n) = w.shape();
    let mut rotated = false;
    {
        for i in 0..n {
            for j in (i + 1)..n {
                // Columns are contiguous in nalgebra's column-major storage.
                let (left, right) = w.as_mut_slice().split_at_mut(j * rows);
                let (wi, wj) = (&mut left[i * rows..(i + 1) * rows], &mut right[..rows]);
                let (alpha, beta, gamma) = dots(wi, wj);
                if gamma == 0.0 || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                rotate(wi, wj, c, s);
                let (left, right) = v.as_mut_slice().split_at_mut(j * n);
                rotate(&mut left[i * n..(i + 1) * n], &mut right[..n], c, s);
            }
        }
    }
    rotated
}

/// `(x'x, y'y, x'y)` in one pass, with four partial sums per product so the loop
/// vectorizes.
fn dots(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let mut a = [0.0; 4];
    let mut b = [0.0; 4];
    let mut g = [0.0; 4];
    let (xc, xr) = x.as_chunks::<4>();
    let (yc, yr) = y.as_chunks::<4>();
    for (xs, ys) in xc.iter().zip(yc) {
        for k in 0..4 {
            a[k] += xs[k] * xs[k];
            b[k] += ys[k] * ys[k];
            g[k] += xs[k] * ys[k];
        }
    }
    for (x, y) in xr.iter().zip(yr) {
        a[0] += x * x;
        b[0] += y * y;
        g[0] += x * y;
    }
    (
        (a[0] + a[1]) + (a[2] + a[3]),
        (b[0] + b[1]) + (b[2] + b[3]),
        (g[0] + g[1]) + (g[2] + g[3]),
    )
}

/// `(x, y) <- (c x - s y, s x + c y)`.
fn rotate(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (x, y) in x.iter_mut().zip(y.iter_mut()) {
        let (a, b) = (*x, *y);
        *x = c * a - s * b;
        *y = s * a + c * b;
    }
}

/// Sort the converged columns of `w` by norm: `(U, s, V)`.
fn finish(w: &DMatrix<f64>, v: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>) {
    let n = w.ncols();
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

/// One-sided (Hestenes) Jacobi on the columns of `a`, the implementation of `jacobi_svd`
/// before issue #20 and still its path for small or nearly square matrices.
fn one_sided_jacobi(a: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>) {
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
    finish(&w, &v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bounds of `preconditioned_path_matches_one_sided_jacobi_on_large_tall_designs`: the
    /// singular values of the two kernels within `SV_ULPS` ulps of the largest one, and the
    /// pseudo-inverse solutions within `B_COND_EPS * cond * eps` (relative, 2-norm). Measured
    /// on its four designs: at most 7.1 ulps and 10.9 `cond * eps` (the well-conditioned
    /// designs, where the solution's rounding of order `sqrt(n) * eps` dominates); about 4
    /// to 6 times that is allowed. A wrong rotation sign in the block steps moves both by
    /// orders of magnitude (see the PR of #20).
    const SV_ULPS: f64 = 32.0;
    const B_COND_EPS: f64 = 64.0;

    thread_local! {
        /// The largest cosine before each block step of `preconditioned`, for the surveys.
        pub(super) static OFF_LOG: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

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
    /// Deterministic pseudo-random matrix (xorshift), entries roughly uniform on [-1, 1].
    fn random(n: usize, p: usize, seed: u64) -> DMatrix<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        DMatrix::from_fn(n, p, |_, _| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
    }

    fn cpu_seconds() -> f64 {
        // utime + stime of this process, in clock ticks (100 per second on Linux).
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let fields: Vec<&str> = stat
            .rsplit(')')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        let tick = |i: usize| {
            fields
                .get(i)
                .and_then(|f| f.parse::<f64>().ok())
                .unwrap_or(0.0)
        };
        (tick(11) + tick(12)) / 100.0
    }

    /// Speed of the new kernel against the one before issue #20, interleaved A/B/A/B in
    /// one process. The CPU time is read from `/proc/self/stat` and is 0 on systems
    /// other than Linux. Run with
    /// `cargo test --release --lib linalg::tests::speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn speed_against_reference() {
        let runs: usize = std::env::var("SVD_BENCH_RUNS")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(5);
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        println!("load average before: {}", load.trim());
        for (n, p) in [(1_000_000, 10), (100_000, 100), (10_000, 300), (1_000, 50)] {
            let x = random(n, p, 7);
            let reps = if n * p * p < 10_000_000 { 20 } else { 1 };
            let mut best = [f64::INFINITY; 2];
            let mut cpu = [0.0; 2];
            for _ in 0..runs {
                for (k, kernel) in [one_sided_jacobi as Kernel, jacobi_svd].iter().enumerate() {
                    let (c0, t0) = (cpu_seconds(), std::time::Instant::now());
                    for _ in 0..reps {
                        std::hint::black_box(svd_with(&x, *kernel).unwrap());
                    }
                    best[k] = best[k].min(t0.elapsed().as_secs_f64() / reps as f64);
                    cpu[k] += (cpu_seconds() - c0) / reps as f64;
                }
            }
            println!(
                "{n} x {p}: old min {:.4} s (cpu mean {:.4} s), new min {:.4} s (cpu mean {:.4} s), speedup {:.1}x",
                best[0],
                cpu[0] / runs as f64,
                best[1],
                cpu[1] / runs as f64,
                best[0] / best[1]
            );
        }
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        println!("load average after: {}", load.trim());
    }
    /// Exactly rank-deficient designs of the kinds the regressions see: `(name, x, rank)`.
    fn rank_deficient_designs(sizes: &[usize]) -> Vec<(String, DMatrix<f64>, usize)> {
        let mut out = Vec::new();
        for &n in sizes {
            let seed = n as u64;
            let r = random(n, 40, seed);
            for c in [3.0, -0.37, 1e-3, 1234.5] {
                out.push((
                    format!("[1, c] c={c} n={n}"),
                    DMatrix::from_fn(n, 2, |_, j| if j == 0 { 1.0 } else { c }),
                    1,
                ));
            }
            for (k, extra) in [(3, 2), (10, 5), (30, 10)] {
                // constant + all k dummies (dummy trap) + random slopes
                let x = DMatrix::from_fn(n, 1 + k + extra, |i, j| match j {
                    0 => 1.0,
                    j if j <= k => f64::from(u8::from((i * 7 + i / 3) % k == j - 1)),
                    j => r[(i, j - k - 1)] * 10f64.powi((j as i32 % 5) - 2),
                });
                out.push((
                    format!("dummy trap k={k} extra={extra} n={n}"),
                    x,
                    k + extra,
                ));
            }
            for p in [3, 12, 40] {
                // duplicated (scaled by a power of two and by 3) columns
                let mut x = DMatrix::from_fn(n, p + 2, |i, j| if j < p { r[(i, j)] } else { 0.0 });
                x.set_column(p, &(x.column(0) * 4.0));
                x.set_column(p + 1, &(x.column(p - 1) * 3.0));
                out.push((format!("duplicates p={p} n={n}"), x, p));
            }
            for p in [4, 20] {
                // integer-valued columns, last = exact integer combination
                let mut x = DMatrix::from_fn(n, p, |i, j| (r[(i, j)] * 50.0).round());
                let mut comb = DVector::zeros(n);
                for j in 0..p - 1 {
                    comb += x.column(j) * ((j % 3) as f64 - 1.0);
                }
                x.set_column(p - 1, &comb);
                out.push((format!("integer combination p={p} n={n}"), x, p - 1));
            }
            // scales 1e-6..1e6 with a duplicated column
            let mut x = DMatrix::from_fn(n, 8, |i, j| r[(i, j)] * 10f64.powi(j as i32 * 2 - 6));
            x.set_column(7, &(x.column(1) * 2.0));
            out.push((format!("scaled duplicate n={n}"), x, 7));
        }
        out
    }

    fn ranks(s: &DVector<f64>, p: usize) -> (usize, usize, f64) {
        let smax = s.max();
        let pinv = s.iter().filter(|v| **v > 1e-15 * smax).count();
        let mr = s
            .iter()
            .filter(|v| **v > smax * p as f64 * f64::EPSILON)
            .count();
        (pinv, mr, s.min() / smax)
    }

    /// Prints the smallest relative singular value and both rank decisions of the old and
    /// the new kernel. `cargo test --release --lib linalg::tests::rank_survey -- --ignored --nocapture`
    #[test]
    #[ignore = "survey"]
    fn rank_survey() {
        for (name, x, rank) in rank_deficient_designs(&[7, 20, 351, 1000, 10_000, 100_000]) {
            if x.nrows() < x.ncols() {
                continue;
            }
            let p = x.ncols();
            let old = ranks(&svd_with(&x, one_sided_jacobi).unwrap().singular_values, p);
            OFF_LOG.with(|l| l.borrow_mut().clear());
            let new = ranks(&svd(&x).unwrap().singular_values, p);
            let offs = OFF_LOG.with(|l| {
                l.borrow()
                    .iter()
                    .map(|o| format!("{o:.1e}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            });
            let flag = if old.0 != new.0 || old.1 != new.1 {
                " DIFF"
            } else {
                ""
            };
            println!(
                "{name} (rank {rank}): old {:?} new {:?}{flag} steps [{offs}]",
                old, new
            );
        }
    }
    /// Prints how far the new kernel's singular values and least-squares solution move from
    /// the old one on full-rank, ill-conditioned tall designs.
    #[test]
    #[ignore = "survey"]
    fn accuracy_survey() {
        for &(n, p) in &[(50, 5), (351, 8), (1000, 20), (10_000, 30), (100_000, 10)] {
            for spread in [0, 3, 6] {
                for near in [0.0, 1e-4, 1e-8] {
                    let r = random(n, p, (n * p + spread) as u64);
                    let mut x = DMatrix::from_fn(n, p, |i, j| {
                        r[(i, j)] * 10f64.powi((j as i32 % (2 * spread as i32 + 1)) - spread as i32)
                    });
                    if near > 0.0 {
                        let e = random(n, 1, 5);
                        let c = x.column(1) * 3.0 + e.column(0) * near * x.column(1).amax();
                        x.set_column(p - 1, &c);
                    }
                    let y = random(n, 1, 99).column(0).into_owned();
                    let old = svd_with(&x, one_sided_jacobi).unwrap();
                    let new = svd(&x).unwrap();
                    let ds = old
                        .singular_values
                        .iter()
                        .zip(new.singular_values.iter())
                        .map(|(a, b)| ((a - b) / a).abs())
                        .fold(0.0, f64::max);
                    let tol_o = 1e-15 * old.singular_values.max();
                    let tol_n = 1e-15 * new.singular_values.max();
                    let bo = old.clone().pseudo_inverse(tol_o).unwrap() * &y;
                    let bn = new.clone().pseudo_inverse(tol_n).unwrap() * &y;
                    let db = (&bo - &bn).zip_map(&bo, |d, b| (d / b).abs()).max();
                    let cond = old.singular_values.max() / old.singular_values.min();
                    let u = new.u.as_ref().unwrap();
                    let orth = (u.transpose() * u - DMatrix::<f64>::identity(p, p)).amax();
                    println!(
                        "{n}x{p} spread {spread} near {near:e}: cond {cond:.1e}, max rel sv diff {ds:.1e}, max rel params diff {db:.1e}, new U orth {orth:.1e}, recon old {:.1e} new {:.1e}",
                        reconstruction_error_with(&x, one_sided_jacobi),
                        reconstruction_error(&x)
                    );
                }
            }
        }
    }

    fn reconstruction_error_with(x: &DMatrix<f64>, kernel: Kernel) -> f64 {
        let s = svd_with(x, kernel).unwrap();
        let r = s.u.as_ref().unwrap()
            * DMatrix::from_diagonal(&s.singular_values)
            * s.v_t.as_ref().unwrap();
        (r - x).abs().max() / x.abs().max().max(1.0)
    }
    #[test]
    fn rank_deficient_designs_keep_their_rank_and_the_old_rank_decisions() {
        // Both cut-offs statsmodels uses: the pinv cut-off 1e-15 * smax that decides the
        // solution, and matrix_rank's smax * p * eps that decides `rank` and df.
        for (name, x, rank) in rank_deficient_designs(&[7, 20, 351, 2000]) {
            if x.nrows() < x.ncols() {
                continue;
            }
            let p = x.ncols();
            let old = ranks(&svd_with(&x, one_sided_jacobi).unwrap().singular_values, p);
            let new = ranks(&svd(&x).unwrap().singular_values, p);
            assert_eq!((new.0, new.1), (rank, rank), "{name}: new {new:?}");
            assert_eq!(
                (old.0, old.1),
                (new.0, new.1),
                "{name}: old {old:?} new {new:?}"
            );
        }
    }

    #[test]
    fn constant_pair_with_many_rows_stays_rank_one() {
        // `[1, c]` is the design of findings (a) 1. Singular values taken from the QR
        // factor carry sqrt(n) * eps of noise (6.7e-14 relative here) and would pass the
        // pinv cut-off; the preconditioned Jacobi keeps the zero at rounding level.
        let x = DMatrix::from_fn(100_000, 2, |_, j| if j == 0 { 1.0 } else { -0.37 });
        let s = svd(&x).unwrap().singular_values;
        assert!(s[1] < 1e-20 * s[0], "{s}");
        let r = triangular_factor(&x);
        let from_r = jacobi_svd(&r).1;
        assert!(
            from_r[1] > 1e-15 * from_r[0],
            "the QR factor alone is noisy: {from_r}"
        );
    }
    #[test]
    fn preconditioned_path_matches_one_sided_jacobi_on_large_tall_designs() {
        // Above `PRECONDITION_WORK`, so `svd` takes the preconditioned path (checked with
        // OFF_LOG); `one_sided_jacobi` is the kernel used before issue #20.
        let mut worst_sv: f64 = 0.0;
        let mut worst_b: f64 = 0.0;
        for (n, p, spread) in [(3000, 20, 0), (20_000, 8, 0), (1200, 40, 0), (3000, 20, 4)] {
            assert!(n >= PRECONDITION_RATIO * p && n * p * p >= PRECONDITION_WORK);
            // Columns scaled by 10^-spread .. 10^spread (condition number up to about 1e8).
            let x = random(n, p, (n + p + spread) as u64).map_with_location(|_, j, v| {
                v * 10f64.powi((j as i32 % (2 * spread as i32 + 1)) - spread as i32)
            });
            let y = random(n, 1, 3).column(0).into_owned();
            OFF_LOG.with(|l| l.borrow_mut().clear());
            let new = svd(&x).unwrap();
            assert!(
                OFF_LOG.with(|l| !l.borrow().is_empty()),
                "{n} x {p}: not preconditioned"
            );
            let old = svd_with(&x, one_sided_jacobi).unwrap();
            let smax = old.singular_values.max();
            let cond = smax / old.singular_values.min();
            let sv = (&new.singular_values - &old.singular_values).amax() / (smax * f64::EPSILON);
            let bo = old.pseudo_inverse(1e-15 * smax).unwrap() * &y;
            let bn = new.pseudo_inverse(1e-15 * smax).unwrap() * &y;
            let b = (&bn - &bo).norm() / bo.norm() / (cond * f64::EPSILON);
            println!("{n} x {p}, cond {cond:.1e}: sv {sv:.1} ulp of smax, b {b:.2} cond * eps");
            worst_sv = worst_sv.max(sv);
            worst_b = worst_b.max(b);
        }
        assert!(
            worst_sv <= SV_ULPS,
            "singular values {worst_sv} ulp of the largest apart"
        );
        assert!(
            worst_b <= B_COND_EPS,
            "solutions {worst_b} * cond * eps apart"
        );
    }
}
