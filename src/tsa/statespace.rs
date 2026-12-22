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
/// and convergence is checked again afterwards).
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
        // Only an observed step can show convergence. A missing step skips the
        // measurement update, so on a stationary start it leaves the covariance at
        // the unconditional value, which is not the fixed point of the filter
        // recursion on observed steps.
        if time_invariant && converged.is_none() && !missing && t >= 1 {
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

/// Solve the discrete Lyapunov equation `X = A X A' + Q` (row-major `n x n`)
/// by the doubling algorithm. Returns `None` if `A` is not stable enough for
/// the iteration to converge.
pub(crate) fn solve_discrete_lyapunov<T: Scalar>(a: &[T], q: &[T], n: usize) -> Option<Vec<T>> {
    let mut ak = a.to_vec();
    let mut x = q.to_vec();
    for _ in 0..200 {
        let akt = transpose(&ak, n);
        let inc = matmul(&matmul(&ak, &x, n), &akt, n);
        let xmax = x.iter().fold(0.0_f64, |m, v| m.max(v.mag()));
        let imax = inc.iter().fold(0.0_f64, |m, v| m.max(v.mag()));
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
