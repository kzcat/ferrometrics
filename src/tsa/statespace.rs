//! Univariate linear Gaussian state-space model and Kalman filter, following
//! the conventions of `statsmodels.tsa.statespace` (Harvey form,
//! `filter_timing=0`, conventional filter, forced symmetry of the predicted
//! state covariance).
//!
//! ```text
//! y_t       = d_t + Z alpha_t
//! alpha_t+1 = T alpha_t + c_t + R eta_t,      eta_t ~ N(0, sigma2)
//! alpha_0   ~ N(a0, P0)
//! ```
//!
//! Everything is generic over [`Scalar`] so that the same code runs on `f64`
//! and on complex numbers, which gives complex-step derivatives
//! (statsmodels computes scores and the OPG covariance that way).

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use num_complex::Complex64;

/// Real or complex scalar used by the filter.
pub(crate) trait Scalar:
    Copy
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + 'static
{
    fn from_f64(v: f64) -> Self;
    fn re(self) -> f64;
    /// Imaginary part (zero for reals).
    fn im(self) -> f64;
    /// Largest absolute value of the components (used for pivoting and
    /// convergence checks).
    fn mag(self) -> f64;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn is_zero(self) -> bool;
    /// Modulus (absolute value for reals).
    fn modulus(self) -> f64;
}

impl Scalar for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn re(self) -> f64 {
        self
    }
    fn im(self) -> f64 {
        0.0
    }
    fn mag(self) -> f64 {
        self.abs()
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn is_zero(self) -> bool {
        self == 0.0
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
}

impl Scalar for Complex64 {
    fn from_f64(v: f64) -> Self {
        Complex64::new(v, 0.0)
    }
    fn re(self) -> f64 {
        self.re
    }
    fn im(self) -> f64 {
        self.im
    }
    fn mag(self) -> f64 {
        self.re.abs().max(self.im.abs())
    }
    fn ln(self) -> Self {
        Complex64::ln(self)
    }
    fn sqrt(self) -> Self {
        Complex64::sqrt(self)
    }
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    fn modulus(self) -> f64 {
        self.norm()
    }
}

/// State-space matrices for one parameter vector.
#[derive(Debug, Clone)]
pub(crate) struct Ssm<T> {
    /// Number of states.
    pub m: usize,
    /// Positions where the design row `Z` equals one (all other entries are zero).
    pub design: Vec<usize>,
    /// Observation intercept `d_t` (empty means zero).
    pub obs_intercept: Vec<T>,
    /// State receiving the state intercept.
    pub intercept_state: usize,
    /// State intercept `c_t` for `intercept_state` (empty means zero).
    pub state_intercept: Vec<T>,
    /// Non-zero entries `(row, col, value)` of the transition matrix.
    pub transition: Vec<(usize, usize, T)>,
    /// Selection column `R`.
    pub selection: Vec<T>,
    /// Variance of the state disturbance.
    pub sigma2: T,
    /// Variance of the measurement error (zero when the model has none).
    pub obs_cov: T,
    /// Initial state mean.
    pub a0: Vec<T>,
    /// Initial state covariance, row-major `m x m`.
    pub p0: Vec<T>,
}

/// Output of [`kalman_filter`].
#[derive(Debug, Clone)]
pub(crate) struct FilterOutput<T> {
    /// Log-likelihood contribution of each observation (no burn-in applied).
    pub llf_obs: Vec<T>,
    /// One-step-ahead forecast errors `v_t` (NaN for missing observations).
    pub forecast_error: Vec<T>,
    /// One-step-ahead predictions of the observation, `d_t + Z a_t`
    /// (available for missing observations too).
    pub forecast: Vec<T>,
    /// Forecast error variances `F_t` as used by the filter.
    pub forecast_error_cov: Vec<T>,
    /// Predicted state mean for the period after the sample.
    pub a: Vec<T>,
    /// Predicted state covariance for the period after the sample.
    pub p: Vec<T>,
}

impl<T: Scalar> Ssm<T> {
    fn intercept_at(v: &[T], t: usize) -> T {
        v.get(t).copied().unwrap_or(T::from_f64(0.0))
    }

    /// `T x` for a state vector.
    fn transition_vec(&self, x: &[T]) -> Vec<T> {
        let mut out = vec![T::from_f64(0.0); self.m];
        for &(i, j, v) in &self.transition {
            out[i] += v * x[j];
        }
        out
    }

    /// `T P T' + sigma2 R R'`, symmetrized.
    fn transition_cov(&self, p: &[T]) -> Vec<T> {
        let m = self.m;
        let zero = T::from_f64(0.0);
        // tp = T P
        let mut tp = vec![zero; m * m];
        for &(i, j, v) in &self.transition {
            for k in 0..m {
                tp[i * m + k] += v * p[j * m + k];
            }
        }
        // out = tp T'
        let mut out = vec![zero; m * m];
        for &(l, j, v) in &self.transition {
            for i in 0..m {
                out[i * m + l] += tp[i * m + j] * v;
            }
        }
        for i in 0..m {
            if self.selection[i].is_zero() {
                continue;
            }
            let ri = self.selection[i] * self.sigma2;
            for k in 0..m {
                out[i * m + k] += ri * self.selection[k];
            }
        }
        let half = T::from_f64(0.5);
        for i in 0..m {
            for k in i + 1..m {
                let s = (out[i * m + k] + out[k * m + i]) * half;
                out[i * m + k] = s;
                out[k * m + i] = s;
            }
        }
        out
    }

    /// Mean and variance of the observation given the predicted state.
    fn observe(&self, a: &[T], p: &[T], t: usize) -> (T, Vec<T>, T) {
        let m = self.m;
        let mut mean = Self::intercept_at(&self.obs_intercept, t);
        for &i in &self.design {
            mean += a[i];
        }
        let mut pz = vec![T::from_f64(0.0); m];
        for (k, pzk) in pz.iter_mut().enumerate() {
            for &i in &self.design {
                *pzk += p[k * m + i];
            }
        }
        let mut f = self.obs_cov;
        for &i in &self.design {
            f += pz[i];
        }
        (mean, pz, f)
    }
}

/// Steady-state tolerance of statsmodels' filter (`tolerance=1e-19`).
const CONVERGENCE_TOLERANCE: f64 = 1e-19;

/// Run the Kalman filter over `y`.
///
/// Missing observations (`NaN`) skip the update step, as in statsmodels: the
/// period contributes no likelihood, its forecast error is `NaN`, and the
/// predicted state and covariance are propagated without correction.
///
/// As statsmodels does for time-invariant models (no intercepts here), the
/// filter stops updating the covariance recursions once the predicted state
/// covariance has converged: when the sum of squared changes
/// `|sum (P_t - P_t+1)^2|` drops below `1e-19` at period `t_c >= 1`, every
/// later period reuses `F_tc` and predicts `P_tc` (the first period after
/// convergence still forms its gain from the already computed `P_tc+1`).
/// A missing observation resets the shortcut (the covariance is recomputed
/// and convergence is checked again afterwards). As in statsmodels, convergence is
/// not checked at a period whose own or previous observation is missing: the
/// covariance entering the period after a gap is the one a missing step left
/// behind, so its change over the next step says nothing about the fixed point of
/// the observed recursion.
/// `steady_state = false` disables this shortcut, which keeps the
/// likelihood a smooth function of the parameters (used while optimizing).
pub(crate) fn kalman_filter<T: Scalar>(
    ssm: &Ssm<T>,
    y: &[f64],
    steady_state: bool,
) -> FilterOutput<T> {
    let m = ssm.m;
    let n = y.len();
    let ln2pi = T::from_f64((2.0 * std::f64::consts::PI).ln());
    let half = T::from_f64(0.5);
    let time_invariant =
        steady_state && ssm.obs_intercept.is_empty() && ssm.state_intercept.is_empty();
    let mut converged: Option<(T, Vec<T>)> = None;
    let mut prev_missing = false;
    let mut a = ssm.a0.clone();
    let mut p = ssm.p0.clone();
    let mut llf_obs = Vec::with_capacity(n);
    let mut forecast_error = Vec::with_capacity(n);
    let mut forecast = Vec::with_capacity(n);
    let mut forecast_error_cov = Vec::with_capacity(n);
    for (t, &yt) in y.iter().enumerate() {
        let missing = yt.is_nan();
        if missing {
            converged = None;
        }
        let (mean, pz, f_t) = ssm.observe(&a, &p, t);
        let f = converged.as_ref().map_or(f_t, |c| c.0);
        forecast.push(mean);
        forecast_error_cov.push(f);
        if missing {
            llf_obs.push(T::from_f64(0.0));
            forecast_error.push(T::from_f64(f64::NAN));
        } else {
            let v = T::from_f64(yt) - mean;
            llf_obs.push(-half * (ln2pi + f.ln() + v * v / f));
            forecast_error.push(v);
            // Filtered state.
            let gain = v / f;
            for k in 0..m {
                a[k] += pz[k] * gain;
            }
        }
        // Predicted state for t + 1.
        a = ssm.transition_vec(&a);
        a[ssm.intercept_state] += Ssm::intercept_at(&ssm.state_intercept, t);
        let p_next = match &converged {
            Some((_, pc)) => pc.clone(),
            None => {
                let mut pf = p.clone();
                if !missing {
                    for i in 0..m {
                        let pzi = pz[i] / f;
                        for k in 0..m {
                            pf[i * m + k] -= pzi * pz[k];
                        }
                    }
                }
                ssm.transition_cov(&pf)
            }
        };
        // Only an observed step that follows an observed step can show convergence
        // (statsmodels' `check_convergence` skips a period when it or the previous
        // one is missing). A missing step skips the measurement update, so on a
        // stationary start it leaves the covariance at the unconditional value,
        // which is not the fixed point of the filter recursion on observed steps.
        if time_invariant && converged.is_none() && !missing && !prev_missing && t >= 1 {
            let mut ss = T::from_f64(0.0);
            for (x, y) in p.iter().zip(&p_next) {
                let d = *x - *y;
                ss += d * d;
            }
            if ss.modulus() < CONVERGENCE_TOLERANCE {
                converged = Some((f, p.clone()));
            }
        }
        p = p_next;
        prev_missing = missing;
    }
    FilterOutput {
        llf_obs,
        forecast_error,
        forecast,
        forecast_error_cov,
        a,
        p,
    }
}

/// Out-of-sample forecasts for periods `start..start + steps`, given the
/// predicted state at `start`. Returns `(mean, variance)` per step.
/// `ssm.obs_intercept` and `ssm.state_intercept` are indexed by absolute time.
pub(crate) fn forecast<T: Scalar>(
    ssm: &Ssm<T>,
    a: &[T],
    p: &[T],
    start: usize,
    steps: usize,
) -> (Vec<T>, Vec<T>) {
    let mut a = a.to_vec();
    let mut p = p.to_vec();
    let mut means = Vec::with_capacity(steps);
    let mut vars = Vec::with_capacity(steps);
    for t in start..start + steps {
        let (mean, _, f) = ssm.observe(&a, &p, t);
        means.push(mean);
        vars.push(f);
        a = ssm.transition_vec(&a);
        a[ssm.intercept_state] += Ssm::intercept_at(&ssm.state_intercept, t);
        p = ssm.transition_cov(&p);
    }
    (means, vars)
}

/// Solve `A x = b` in place by Gaussian elimination with partial pivoting
/// (`a` is row-major `n x n`). Returns `None` for a singular matrix.
pub(crate) fn solve<T: Scalar>(mut a: Vec<T>, mut b: Vec<T>) -> Option<Vec<T>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| {
            a[i * n + col]
                .mag()
                .partial_cmp(&a[j * n + col].mag())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[piv * n + col].mag() == 0.0 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(piv * n + k, col * n + k);
            }
            b.swap(piv, col);
        }
        let d = a[col * n + col];
        for r in col + 1..n {
            let factor = a[r * n + col] / d;
            if factor.is_zero() {
                continue;
            }
            for k in col..n {
                let v = a[col * n + k];
                a[r * n + k] -= factor * v;
            }
            let bv = b[col];
            b[r] -= factor * bv;
        }
    }
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in col + 1..n {
            s -= a[col * n + k] * b[k];
        }
        b[col] = s / a[col * n + col];
    }
    Some(b)
}

fn matmul<T: Scalar>(a: &[T], b: &[T], n: usize) -> Vec<T> {
    let mut out = vec![T::from_f64(0.0); n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik.is_zero() {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

fn transpose<T: Scalar>(a: &[T], n: usize) -> Vec<T> {
    let mut out = a.to_vec();
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }
    out
}

/// Solve the discrete Lyapunov equation `X = A X A' + Q` (row-major `n x n`).
///
/// The doubling algorithm runs first. When it does not converge (the
/// iterate leaves the finite range, as it does at a nearly defective `A` with
/// eigenvalues within 1e-7 of the unit circle) the linear system
/// `(I - A (x) A) vec(X) = vec(Q)` is solved in double-double arithmetic, which
/// carries the 1e20 condition number of such a system. The fallback serves
/// real evaluations with at most 20 states (see [`kron_lyapunov`]).
///
/// Returns `None` if neither method gives a finite result. The fallback's
/// result must also look like a covariance matrix (positive semidefinite to a
/// relative 1e-6), which rejects the indefinite solution that an unstable `A` has.
pub(crate) fn solve_discrete_lyapunov<T: Scalar>(a: &[T], q: &[T], n: usize) -> Option<Vec<T>> {
    let finite = |x: &[T]| x.iter().all(|v| v.mag().is_finite());
    if let Some(x) = doubling_lyapunov(a, q, n).filter(|x| finite(x)) {
        return Some(x);
    }
    let x = kron_lyapunov(a, q, n)?;
    (finite(&x) && looks_like_covariance(&x, n)).then_some(x)
}

/// Whether `x` can be a covariance matrix: its symmetric part has no
/// eigenvalue below `-1e-6` times the largest one. (The tolerance is far above the
/// 1e-9 accuracy of the double-double solve of a 1e21-conditioned system; an
/// unstable `A` gives an indefinite solution, whose negative eigenvalues are of
/// the size of the positive ones.)
fn looks_like_covariance<T: Scalar>(x: &[T], n: usize) -> bool {
    let sym =
        nalgebra::DMatrix::from_fn(n, n, |i, j| 0.5 * (x[i * n + j].re() + x[j * n + i].re()));
    let eig = sym.symmetric_eigen().eigenvalues;
    let (lo, hi) = (eig.min(), eig.max());
    lo.is_finite() && hi.is_finite() && lo >= -1e-6 * hi.abs()
}

/// Doubling algorithm: `X_{k+1} = X_k + A_k X_k A_k'`, `A_{k+1} = A_k^2`.
/// `None` when `A` is not stable enough for the iteration to converge to a
/// finite result.
fn doubling_lyapunov<T: Scalar>(a: &[T], q: &[T], n: usize) -> Option<Vec<T>> {
    let mut ak = a.to_vec();
    let mut x = q.to_vec();
    for _ in 0..200 {
        let akt = transpose(&ak, n);
        let inc = matmul(&matmul(&ak, &x, n), &akt, n);
        let xmax = x.iter().fold(0.0_f64, |m, v| m.max(v.mag()));
        // `f64::max` ignores NaN, so a non-finite increment has to be caught
        // on its own: it would otherwise look like a vanishing one.
        let imax = inc.iter().fold(0.0_f64, |m, v| {
            let mag = v.mag();
            if mag.is_nan() {
                f64::INFINITY
            } else {
                m.max(mag)
            }
        });
        if !imax.is_finite() {
            return None;
        }
        for (xi, ii) in x.iter_mut().zip(&inc) {
            *xi += *ii;
        }
        if imax <= 1e-20 * xmax || imax == 0.0 {
            return Some(x);
        }
        ak = matmul(&ak, &ak, n);
        if ak.iter().any(|v| !v.re().is_finite()) {
            return None;
        }
    }
    None
}

/// Double-double number: an unevaluated sum `hi + lo` with about 32 digits.
#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };

    fn new(v: f64) -> Dd {
        Dd { hi: v, lo: 0.0 }
    }

    fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        let bb = s - a;
        Dd {
            hi: s,
            lo: (a - (s - bb)) + (b - bb),
        }
    }

    fn add(self, o: Dd) -> Dd {
        let s = Dd::two_sum(self.hi, o.hi);
        let t = Dd::two_sum(self.lo, o.lo);
        let c = Dd::two_sum(s.hi, s.lo + t.hi);
        let d = Dd::two_sum(c.hi, c.lo + t.lo);
        Dd { hi: d.hi, lo: d.lo }
    }

    fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    fn sub(self, o: Dd) -> Dd {
        self.add(o.neg())
    }

    fn mul(self, o: Dd) -> Dd {
        let p = self.hi * o.hi;
        let e = self.hi.mul_add(o.hi, -p);
        let lo = e + (self.hi * o.lo + self.lo * o.hi);
        Dd::two_sum(p, lo)
    }

    fn div(self, o: Dd) -> Dd {
        let q1 = self.hi / o.hi;
        let r = self.sub(o.mul(Dd::new(q1)));
        let q2 = r.hi / o.hi;
        let r = r.sub(o.mul(Dd::new(q2)));
        let q3 = r.hi / o.hi;
        Dd::two_sum(q1, q2).add(Dd::new(q3))
    }
}

/// Solve the dense row-major system `a x = b` in double-double arithmetic by
/// Gaussian elimination with partial pivoting (`None` if singular).
fn solve_dd(mut a: Vec<Dd>, mut b: Vec<Dd>) -> Option<Vec<Dd>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| {
            a[i * n + col]
                .hi
                .abs()
                .partial_cmp(&a[j * n + col].hi.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[piv * n + col].hi == 0.0 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(piv * n + k, col * n + k);
            }
            b.swap(piv, col);
        }
        let d = a[col * n + col];
        for r in col + 1..n {
            if a[r * n + col].hi == 0.0 {
                continue;
            }
            let factor = a[r * n + col].div(d);
            for k in col..n {
                let v = a[col * n + k];
                a[r * n + k] = a[r * n + k].sub(factor.mul(v));
            }
            b[r] = b[r].sub(factor.mul(b[col]));
        }
    }
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in col + 1..n {
            s = s.sub(a[col * n + k].mul(b[k]));
        }
        b[col] = s.div(a[col * n + col]);
    }
    Some(b)
}

/// Largest system that [`kron_lyapunov`] solves; the cost grows with its cube.
const KRON_MAX_ORDER: usize = 400;

/// Solve `(I - A (x) A) vec(X) = vec(Q)` in double-double arithmetic. `None`
/// when the system is larger than [`KRON_MAX_ORDER`] unknowns or singular.
///
/// Real inputs only: a complex-step evaluation (a non-zero imaginary part)
/// returns `None`, as the doubling algorithm does where it overflows. Near a
/// unit root the stationary initialization is a function with a singularity,
/// and the complex step that the OPG scores take moves the parameters across
/// it, so the scores (and with them the covariance) are reported as `NaN`
/// there (#69).
fn kron_lyapunov<T: Scalar>(a: &[T], q: &[T], n: usize) -> Option<Vec<T>> {
    let nn = n * n;
    if n == 0
        || nn > KRON_MAX_ORDER
        || a.iter()
            .chain(q)
            .any(|v| v.im() != 0.0 || !v.re().is_finite())
    {
        return None;
    }
    // K = I - A (x) A with row-major vec: K[(i,j),(k,l)] = delta - A[i,k] A[j,l].
    let mut mat = vec![Dd::ZERO; nn * nn];
    for i in 0..n {
        for j in 0..n {
            let row = i * n + j;
            for k in 0..n {
                for l in 0..n {
                    let prod = Dd::new(a[i * n + k].re()).mul(Dd::new(a[j * n + l].re()));
                    mat[row * nn + k * n + l] = prod.neg();
                }
            }
            mat[row * nn + row] = mat[row * nn + row].add(Dd::new(1.0));
        }
    }
    let rhs: Vec<Dd> = q.iter().map(|v| Dd::new(v.re())).collect();
    let x = solve_dd(mat, rhs)?;
    Some(x.iter().map(|v| T::from_f64(v.hi + v.lo)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Transition matrix of the ARMA(5, 0) state space of SARIMAX (2,0,1)x(1,0,0,3) with
    /// the start parameters of issue #79 (seed 20261221, index 87): the AR polynomial has a
    /// root 4e-8 inside the unit circle and the seasonal factor one at 2e-7, so the matrix
    /// is nearly defective with three eigenvalues within 2e-7 of the unit circle.
    fn near_defective() -> (Vec<f64>, Vec<f64>) {
        #[rustfmt::skip]
        let t = vec![
            1.2617187345221268, 1.0, 0.0, 0.0, 0.0,
            -0.26171876209222233, 0.0, 1.0, 0.0, 0.0,
            0.9999993214594909, 0.0, 0.0, 1.0, 0.0,
            -1.2617178783948544, 0.0, 0.0, 0.0, 1.0,
            0.2617185845054403, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut q = vec![0.0; 25];
        q[0] = 0.01669250975330082;
        (t, q)
    }

    #[test]
    fn doubling_gives_up_where_it_overflows() {
        let (t, q) = near_defective();
        assert!(doubling_lyapunov(&t, &q, 5).is_none());
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn near_defective_matrix_is_solved_in_double_double() {
        let (t, q) = near_defective();
        let x = solve_discrete_lyapunov(&t, &q, 5).expect("solved by the fallback");
        // The exact solution of the equation for these f64 entries (mpmath, 120 digits, the
        // Kronecker system `(I - T (x) T) vec(X) = vec(Q)`; the condition number of the system
        // is 4e21).
        #[rustfmt::skip]
        let exact = [
            7.6213485550621757e17, -1.9946496991829753e17, 21012122747.650155, -7.6213431735472445e17, 1.9946485558534387e17,
            -1.9946496991829753e17, 52203719508525191.0, -5499266104.2188658, 1.9946482907397226e17, -52203689585437506.0,
            21012122747.650155, -5499266104.2188658, 12298.578209627587, -21012108491.787458, 5499262371.0302751,
            -7.6213431735472445e17, 1.9946482907397226e17, -21012108491.787458, 7.6213377920362304e17, -1.9946471474109991e17,
            1.9946485558534387e17, -52203689585437506.0, 5499262371.0302751, -1.9946471474109991e17, 52203659662378692.0,
        ];
        // Every entry to 1e-9 of the scale of its row and column, sqrt(X_ii X_jj).
        for i in 0..5 {
            for j in 0..5 {
                let scale = (exact[i * 6] * exact[j * 6]).sqrt();
                let err = (x[i * 5 + j] - exact[i * 5 + j]).abs() / scale;
                assert!(
                    err < 1e-9,
                    "entry ({i}, {j}): {} vs {} ({err:e})",
                    x[i * 5 + j],
                    exact[i * 5 + j]
                );
            }
        }
    }

    #[test]
    fn complex_step_input_is_not_solved_by_the_fallback() {
        let (t, q) = near_defective();
        let qc: Vec<Complex64> = q.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        // Zero imaginary parts: the same result as the real evaluation.
        let tc: Vec<Complex64> = t.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let real = solve_discrete_lyapunov(&t, &q, 5).unwrap();
        let x = solve_discrete_lyapunov(&tc, &qc, 5).expect("zero imaginary part");
        for k in 0..25 {
            assert_eq!(x[k].re, real[k]);
        }
        // A complex step (non-zero imaginary part) is reported as a failure (#69).
        let ts: Vec<Complex64> = t.iter().map(|&v| Complex64::new(v, 1e-30 * v)).collect();
        assert!(solve_discrete_lyapunov(&ts, &qc, 5).is_none());
    }

    #[test]
    fn well_conditioned_input_keeps_the_doubling_result() {
        let t = vec![0.5, 0.1, 0.0, 0.3];
        let q = vec![1.0, 0.0, 0.0, 2.0];
        let doubling = doubling_lyapunov(&t, &q, 2).unwrap();
        assert_eq!(solve_discrete_lyapunov(&t, &q, 2).unwrap(), doubling);
        // Same answer from the double-double solve, to rounding.
        let kron = kron_lyapunov(&t, &q, 2).unwrap();
        for k in 0..4 {
            assert!((kron[k] - doubling[k]).abs() < 1e-14);
        }
    }

    #[test]
    fn indefinite_solution_of_an_unstable_matrix_is_rejected() {
        // A = R diag(2, 0.4) R' with a 45 degree rotation: the solution of X = A X A' + I is
        // R diag(-1/3, 25/21) R' = [[0.4286, -0.7619], [-0.7619, 0.4286]], with a positive
        // diagonal but indefinite.
        let a = vec![1.2, 0.8, 0.8, 1.2];
        let q = vec![1.0, 0.0, 0.0, 1.0];
        assert!(doubling_lyapunov(&a, &q, 2).is_none());
        let x = kron_lyapunov(&a, &q, 2).unwrap();
        let (d, o) = (
            (-1.0 / 3.0 + 25.0 / 21.0) / 2.0,
            (-1.0 / 3.0 - 25.0 / 21.0) / 2.0,
        );
        assert!((x[0] - d).abs() < 1e-12 && (x[1] - o).abs() < 1e-12);
        assert!(solve_discrete_lyapunov(&a, &q, 2).is_none());
        // Positive diagonal and small 2 x 2 minors do not make it a covariance: A = 0.4 I +
        // (1.6/3) J (3 x 3, J all ones, eigenvalues 2, 0.4, 0.4) with Q = 1.596 I + (0.804/3) J
        // has the solution X = 1.9 I - 0.9 J, with eigenvalues 1.9, 1.9 and -0.8.
        let (a3, q3): (Vec<f64>, Vec<f64>) = (0..9)
            .map(|k| {
                let d = if k / 3 == k % 3 { 1.0 } else { 0.0 };
                (0.4 * d + 1.6 / 3.0, 1.596 * d + 0.804 / 3.0)
            })
            .unzip();
        let x3 = kron_lyapunov(&a3, &q3, 3).unwrap();
        assert!((x3[0] - 1.0).abs() < 1e-12 && (x3[1] + 0.9).abs() < 1e-12);
        assert!(solve_discrete_lyapunov(&a3, &q3, 3).is_none());
        // A non-finite input is rejected, not solved.
        assert!(solve_discrete_lyapunov(&[f64::NAN, 0.0, 0.0, 0.5], &q, 2).is_none());
    }

    #[test]
    fn unit_root_and_oversized_systems_return_none() {
        // A = I: X = X + Q has no solution.
        let eye = vec![1.0, 0.0, 0.0, 1.0];
        let q = vec![1.0, 0.0, 0.0, 1.0];
        assert!(solve_discrete_lyapunov(&eye, &q, 2).is_none());
        // 21 x 21 real needs a 441 x 441 system, above the limit.
        let n = 21;
        let mut a = vec![0.0; n * n];
        a[0] = 0.5;
        assert!(kron_lyapunov(&a, &vec![0.0; n * n], n).is_none());
    }
}
