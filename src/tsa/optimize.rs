//! Limited-memory BFGS minimizer: the unbounded case of L-BFGS-B (Byrd, Lu,
//! Nocedal and Zhu 1995) as scipy 1.17 implements it in `fmin_l_bfgs_b`,
//! which statsmodels uses to maximize state-space likelihoods.
//!
//! Without bounds, L-BFGS-B's search direction is the quasi-Newton step
//! `-H g` of the limited-memory BFGS matrix with `H0 = (s'y / y'y) I`, which
//! the two-loop recursion computes (Nocedal and Wright, *Numerical
//! Optimization*, algorithm 7.4). The line search is the same as scipy's:
//! Moré and Thuente's `dcsrch` from MINPACK-2 (with `ftol = 1e-3`,
//! `gtol = 0.9`, `xtol = 0.1`, at most 20 evaluations), a first step of
//! `1 / |d|` and then 1, a memory reset when the search fails, and scipy's
//! rule for skipping a curvature update. The two implementations still do
//! not follow bit-identical iterates (they accumulate rounding differently),
//! so only the method, not the path, is shared.

/// Outcome of [`lbfgs`].
#[derive(Debug, Clone)]
pub(crate) struct Minimum {
    pub x: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(x: &[f64], alpha: f64, d: &[f64]) -> Vec<f64> {
    x.iter().zip(d).map(|(a, b)| a + alpha * b).collect()
}

fn sanitize(fg: (f64, Vec<f64>)) -> (f64, Vec<f64>) {
    if fg.0.is_finite() && fg.1.iter().all(|v| v.is_finite()) {
        fg
    } else {
        (f64::INFINITY, fg.1)
    }
}

/// Number of correction pairs kept (scipy's default `m = 10`).
const MEMORY: usize = 10;
/// Most function evaluations in one line search (scipy's default `maxls = 20`).
const MAX_LINE_SEARCH: usize = 20;
/// Largest step of the line search when there are no bounds (`stpmx` in lnsrlb).
const STEP_MAX: f64 = 1e10;

/// Minimize `fg` (returning value and gradient) from `x0`.
///
/// Stops when the largest gradient component falls below `gtol` (scipy's
/// `pgtol`), when the relative decrease in the objective over an iteration
/// falls below `ftol` (scipy's `factr * eps`), when the line search ends on a
/// rounding warning at a worse point (then the current point is kept and
/// counted as converged, where scipy would move there and stop on its
/// relative-reduction test), or after `maxiter` iterations. A line search that
/// fails with an empty memory also ends the run, converged only if the
/// gradient is below `sqrt(gtol)`.
pub(crate) fn lbfgs<F>(fg: F, x0: &[f64], maxiter: usize, gtol: f64, ftol: f64) -> Minimum
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
{
    let mut x = x0.to_vec();
    let (mut f, mut g) = sanitize(fg(&x));
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut converged = false;
    let mut iterations = 0;
    let inf_norm = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
    if !f.is_finite() {
        return Minimum {
            x,
            iterations,
            converged,
        };
    }
    while iterations < maxiter {
        if inf_norm(&g) <= gtol {
            converged = true;
            break;
        }
        // Two-loop recursion for d = -H g (d = -g with an empty memory).
        let mut q = g.clone();
        let mut alphas = Vec::with_capacity(s_hist.len());
        for (s, y) in s_hist.iter().zip(&y_hist).rev() {
            let rho = 1.0 / dot(y, s);
            let a = rho * dot(s, &q);
            q = axpy(&q, -a, y);
            alphas.push((a, rho));
        }
        if let (Some(s), Some(y)) = (s_hist.last(), y_hist.last()) {
            let gamma = dot(s, y) / dot(y, y);
            q.iter_mut().for_each(|v| *v *= gamma);
        }
        for ((s, y), (a, rho)) in s_hist.iter().zip(&y_hist).zip(alphas.into_iter().rev()) {
            let b = rho * dot(y, &q);
            q = axpy(&q, a - b, s);
        }
        let d: Vec<f64> = q.iter().map(|v| -v).collect();
        let dg = dot(&d, &g);
        // lnsrlb: the first iteration starts with a unit-length step, later ones
        // (including those after a memory reset) with the quasi-Newton step.
        let step0 = if iterations == 0 {
            (1.0 / dot(&d, &d).sqrt()).min(STEP_MAX)
        } else {
            1.0
        };
        // A non-finite dg (from a non-finite gradient) is no descent direction either.
        let found = if dg < 0.0 && dg.is_finite() {
            line_search(&fg, &x, f, &d, dg, step0)
        } else {
            None
        };
        let Some((step, fnew, gnew)) = found else {
            if !s_hist.is_empty() {
                // mainlb: refresh the memory and restart from steepest descent.
                s_hist.clear();
                y_hist.clear();
                continue;
            }
            // No acceptable step even along -g: optimum up to rounding.
            converged = inf_norm(&g) <= gtol.sqrt();
            break;
        };
        iterations += 1;
        if fnew > f {
            // Only a warning can end dcsrch here: its convergence test needs a
            // sufficient decrease. dcsrch stopped on a warning (rounding errors, the xtol test)
            // at a point that is
            // worse than the current one. scipy moves there and then stops on
            // its relative-reduction test; keep the better point instead.
            converged = true;
            break;
        }
        let xnew = axpy(&x, step, &d);
        let s: Vec<f64> = xnew.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gnew.iter().zip(&g).map(|(a, b)| a - b).collect();
        let fold = f;
        x = xnew;
        f = fnew;
        g = gnew;
        if inf_norm(&g) <= gtol {
            converged = true;
            break;
        }
        if fold - f <= ftol * fold.abs().max(f.abs()).max(1.0) {
            converged = true;
            break;
        }
        // mainlb: skip the update unless s'y > eps * (-g'd * step).
        if dot(&s, &y) > f64::EPSILON * (-dg * step) {
            s_hist.push(s);
            y_hist.push(y);
            if s_hist.len() > MEMORY {
                s_hist.remove(0);
                y_hist.remove(0);
            }
        }
    }
    if inf_norm(&g) <= gtol {
        converged = true;
    }
    Minimum {
        x,
        iterations,
        converged,
    }
}

/// lnsrlb: Moré-Thuente line search along `d` from `x` (value `f0`,
/// directional derivative `dg0 < 0`), starting with step `step0`. Returns
/// `(step, f, g)` at the accepted point, or `None` when the search failed
/// (too many evaluations, or a step that is no longer finite).
fn line_search<F>(
    fg: &F,
    x: &[f64],
    f0: f64,
    d: &[f64],
    dg0: f64,
    step0: f64,
) -> Option<(f64, f64, Vec<f64>)>
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
{
    let mut search = Dcsrch::new(f0, dg0, step0, 1e-3, 0.9, 0.1, 0.0, STEP_MAX);
    let mut step = step0;
    for _ in 0..MAX_LINE_SEARCH {
        let (f, g) = sanitize(fg(&axpy(x, step, d)));
        if !f.is_finite() {
            // Outside the domain of the objective (statsmodels' objective is
            // finite everywhere it is evaluated): halve the step towards the
            // best point so far. dcstep's interpolation needs finite values.
            step = search.stx + 0.5 * (step - search.stx);
            if !step.is_finite() || step <= 0.0 {
                return None;
            }
            continue;
        }
        let dg = dot(&g, d);
        match search.iterate(step, f, dg) {
            Task::Fg(next) => {
                if !next.is_finite() {
                    return None;
                }
                step = next;
            }
            Task::Done => return Some((step, f, g)),
        }
    }
    None
}

enum Task {
    /// Evaluate the function at this step.
    Fg(f64),
    /// The step just evaluated is accepted (convergence or a warning).
    Done,
}

/// State of MINPACK-2's `dcsrch` (Moré and Thuente 1994), as in scipy's
/// `scipy/optimize/__lbfgsb.c` and `_dcsrch.py`.
struct Dcsrch {
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    brackt: bool,
    stage: u8,
    ginit: f64,
    gtest: f64,
    finit: f64,
    width: f64,
    width1: f64,
    stx: f64,
    fx: f64,
    gx: f64,
    sty: f64,
    fy: f64,
    gy: f64,
    stmin: f64,
    stmax: f64,
}

impl Dcsrch {
    /// The `START` call: `f` and `g` at step 0, `stp` the first trial step.
    #[allow(clippy::too_many_arguments)]
    fn new(
        f: f64,
        g: f64,
        stp: f64,
        ftol: f64,
        gtol: f64,
        xtol: f64,
        stpmin: f64,
        stpmax: f64,
    ) -> Self {
        const XTRAPU: f64 = 4.0;
        let width = stpmax - stpmin;
        Dcsrch {
            gtol,
            xtol,
            stpmin,
            stpmax,
            brackt: false,
            stage: 1,
            ginit: g,
            gtest: ftol * g,
            finit: f,
            width,
            width1: width / 0.5,
            stx: 0.0,
            fx: f,
            gx: g,
            sty: 0.0,
            fy: f,
            gy: g,
            stmin: 0.0,
            stmax: stp + XTRAPU * stp,
        }
    }

    /// One `dcsrch` call with `f` and `g` (the directional derivative) at `stp`.
    fn iterate(&mut self, stp: f64, f: f64, g: f64) -> Task {
        const XTRAPL: f64 = 1.1;
        const XTRAPU: f64 = 4.0;
        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }
        // Warnings (rounding errors, xtol, stpmax, stpmin) and convergence all
        // end the search at the current step.
        if (self.brackt && (stp <= self.stmin || stp >= self.stmax))
            || (self.brackt && self.stmax - self.stmin <= self.xtol * self.stmax)
            || (stp == self.stpmax && f <= ftest && g <= self.gtest)
            || (stp == self.stpmin && (f > ftest || g >= self.gtest))
            || (f <= ftest && g.abs() <= self.gtol * (-self.ginit))
        {
            return Task::Done;
        }
        let mut stp = stp;
        if self.stage == 1 && f <= self.fx && f > ftest {
            // Modified function values (psi of Moré-Thuente) in the first stage.
            let fm = f - stp * self.gtest;
            let mut fxm = self.fx - self.stx * self.gtest;
            let mut fym = self.fy - self.sty * self.gtest;
            let gm = g - self.gtest;
            let mut gxm = self.gx - self.gtest;
            let mut gym = self.gy - self.gtest;
            dcstep(
                &mut self.stx,
                &mut fxm,
                &mut gxm,
                &mut self.sty,
                &mut fym,
                &mut gym,
                &mut stp,
                fm,
                gm,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
            self.fx = fxm + self.stx * self.gtest;
            self.fy = fym + self.sty * self.gtest;
            self.gx = gxm + self.gtest;
            self.gy = gym + self.gtest;
        } else {
            dcstep(
                &mut self.stx,
                &mut self.fx,
                &mut self.gx,
                &mut self.sty,
                &mut self.fy,
                &mut self.gy,
                &mut stp,
                f,
                g,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
        }
        if self.brackt {
            if (self.sty - self.stx).abs() >= 0.66 * self.width1 {
                stp = self.stx + 0.5 * (self.sty - self.stx);
            }
            self.width1 = self.width;
            self.width = (self.sty - self.stx).abs();
            self.stmin = self.stx.min(self.sty);
            self.stmax = self.stx.max(self.sty);
        } else {
            self.stmin = stp + XTRAPL * (stp - self.stx);
            self.stmax = stp + XTRAPU * (stp - self.stx);
        }
        stp = stp.max(self.stpmin).min(self.stpmax);
        if self.brackt
            && (stp <= self.stmin
                || stp >= self.stmax
                || self.stmax - self.stmin <= self.xtol * self.stmax)
        {
            stp = self.stx;
        }
        Task::Fg(stp)
    }
}

/// MINPACK-2 `dcstep`: a safeguarded cubic or quadratic step for `dcsrch`,
/// updating the interval of uncertainty `[stx, sty]`.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) {
    let sign = |v: f64| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let sgnd = sign(dp) * sign(*dx);
    let stpf;
    if fp > *fx {
        // Case 1: higher function value; the minimum is bracketed.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        stpf = if (stpc - *stx).abs() <= (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *brackt = true;
    } else if sgnd < 0.0 {
        // Case 2: lower value, derivatives of opposite sign; bracketed.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        // Case 3: lower value, same sign, derivative decreases in magnitude.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * (0.0_f64.max((theta / s).powi(2) - (*dx / s) * (dp / s))).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if *brackt {
            let f = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = if *stp > *stx {
                (*stp + 0.66 * (*sty - *stp)).min(f)
            } else {
                (*stp + 0.66 * (*sty - *stp)).max(f)
            };
        } else {
            let f = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = f.max(stpmin).min(stpmax);
        }
    } else {
        // Case 4: lower value, same sign, derivative does not decrease.
        stpf = if *brackt {
            let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
            let s = theta.abs().max(dy.abs()).max(dp.abs());
            let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
            if *stp > *sty {
                gamma = -gamma;
            }
            let p = (gamma - dp) + theta;
            let q = ((gamma - dp) + gamma) + *dy;
            let r = p / q;
            *stp + r * (*sty - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Search {
        function: u8,
        ftol: f64,
        gtol: f64,
        xtol: f64,
        steps: Vec<f64>,
        task: String,
    }

    #[derive(Deserialize)]
    struct Run {
        x0: Vec<f64>,
        pgtol: f64,
        factr: f64,
        iterates: Vec<Vec<f64>>,
        x: Vec<f64>,
        nit: usize,
    }

    #[derive(Deserialize)]
    struct Fixture {
        searches: Vec<Search>,
        lbfgsb: Vec<Run>,
    }

    /// scipy's dcsrch and fmin_l_bfgs_b on small problems:
    /// `uv run tools/gen_fixtures.py tsa_optimize_lbfgsb`.
    fn fixture() -> Fixture {
        serde_json::from_str(include_str!(
            "../../tests/fixtures/tsa_optimize_lbfgsb.json"
        ))
        .unwrap()
    }

    /// Moré-Thuente test function `k` and its derivative (as in the fixture module).
    fn phi(k: u8, a: f64) -> (f64, f64) {
        use std::f64::consts::PI;
        match k {
            1 => {
                let b = 2.0;
                (-a / (a * a + b), (a * a - b) / (a * a + b).powi(2))
            }
            2 => {
                let b = 0.004;
                (
                    (a + b).powi(5) - 2.0 * (a + b).powi(4),
                    5.0 * (a + b).powi(4) - 8.0 * (a + b).powi(3),
                )
            }
            3 => {
                let (b, l) = (0.01, 39.0);
                let (f0, g0) = if a <= 1.0 - b {
                    (1.0 - a, -1.0)
                } else if a >= 1.0 + b {
                    (a - 1.0, 1.0)
                } else {
                    ((a - 1.0).powi(2) / (2.0 * b) + b / 2.0, (a - 1.0) / b)
                };
                let c = 2.0 * (1.0 - b) / (l * PI);
                (
                    f0 + c * (l * PI * a / 2.0).sin(),
                    g0 + (1.0 - b) * (l * PI * a / 2.0).cos(),
                )
            }
            _ => {
                let (b1, b2) = match k {
                    4 => (0.001, 0.001),
                    5 => (0.01, 0.001),
                    _ => (0.001, 0.01),
                };
                let gam = |b: f64| (1.0 + b * b).sqrt() - b;
                let r1 = ((1.0 - a).powi(2) + b2 * b2).sqrt();
                let r2 = (a * a + b1 * b1).sqrt();
                (
                    gam(b1) * r1 + gam(b2) * r2,
                    gam(b1) * (a - 1.0) / r1 + gam(b2) * a / r2,
                )
            }
        }
    }

    /// The same trial steps as scipy's dcsrch, in all four cases of dcstep (the fixture module
    /// asserts that the searches cover them) and in both ways a search ends.
    #[test]
    fn dcsrch_matches_scipy() {
        let f = fixture();
        assert_eq!(f.searches.len(), 48);
        for (i, t) in f.searches.iter().enumerate() {
            let (f0, g0) = phi(t.function, 0.0);
            let mut ls = Dcsrch::new(f0, g0, t.steps[0], t.ftol, t.gtol, t.xtol, 0.0, STEP_MAX);
            let mut stp = t.steps[0];
            let mut steps = vec![stp];
            loop {
                let (fv, gv) = phi(t.function, stp);
                match ls.iterate(stp, fv, gv) {
                    Task::Fg(next) => {
                        stp = next;
                        steps.push(stp);
                        assert!(steps.len() <= 100, "search {i}: no end");
                    }
                    Task::Done => break,
                }
            }
            assert_eq!(
                steps.len(),
                t.steps.len(),
                "search {i} ({}): steps {steps:?}",
                t.task
            );
            for (g, w) in steps.iter().zip(&t.steps) {
                assert!(
                    approx::relative_eq!(*g, *w, max_relative = 1e-10),
                    "search {i}: steps {steps:?}, scipy {:?}",
                    t.steps
                );
            }
        }
    }

    fn rosen(x: &[f64]) -> (f64, Vec<f64>) {
        let n = x.len();
        let mut f = 0.0;
        let mut g = vec![0.0; n];
        for i in 0..n - 1 {
            let t = x[i + 1] - x[i] * x[i];
            f += 100.0 * t * t + (1.0 - x[i]).powi(2);
            g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i]);
            g[i + 1] += 200.0 * t;
        }
        (f, g)
    }

    /// The iterates of scipy's fmin_l_bfgs_b without bounds, and its end point.
    #[test]
    fn lbfgs_follows_scipy() {
        for r in &fixture().lbfgsb {
            let (gtol, ftol) = (r.pgtol, r.factr * f64::EPSILON);
            // Iterate k: the run stopped after k iterations.
            for (k, want) in r.iterates.iter().enumerate().take(20) {
                let m = lbfgs(rosen, &r.x0, k + 1, gtol, ftol);
                assert_eq!(m.iterations, k + 1);
                for (g, w) in m.x.iter().zip(want) {
                    assert!(
                        (g - w).abs() < 1e-8,
                        "iterate {}: {:?} vs {want:?}",
                        k + 1,
                        m.x
                    );
                }
            }
            let m = lbfgs(rosen, &r.x0, 1000, gtol, ftol);
            assert!(m.converged);
            assert!(
                m.iterations.abs_diff(r.nit) <= 3,
                "{} vs {}",
                m.iterations,
                r.nit
            );
            for (g, w) in m.x.iter().zip(&r.x) {
                assert!((g - w).abs() < 1e-8, "{:?} vs {:?}", m.x, r.x);
            }
        }
    }

    /// Rosenbrock's function from the usual start (-1.2, 1).
    #[test]
    fn rosenbrock() {
        let fg = |x: &[f64]| {
            let (a, b) = (x[0], x[1]);
            let f = 100.0 * (b - a * a).powi(2) + (1.0 - a).powi(2);
            let g = vec![
                -400.0 * a * (b - a * a) - 2.0 * (1.0 - a),
                200.0 * (b - a * a),
            ];
            (f, g)
        };
        let m = lbfgs(fg, &[-1.2, 1.0], 200, 1e-10, 1e-15);
        assert!(m.converged);
        assert!((m.x[0] - 1.0).abs() < 1e-6 && (m.x[1] - 1.0).abs() < 1e-6);
    }

    /// A first trial step where the objective is not finite is halved (from x = 1.5 the first
    /// step has unit length, to 2.5).
    #[test]
    fn non_finite_first_trial() {
        let fg = |x: &[f64]| {
            if x[0] > 2.0 {
                (f64::INFINITY, vec![0.0])
            } else {
                ((x[0] - 1.99).powi(2), vec![2.0 * (x[0] - 1.99)])
            }
        };
        let m = lbfgs(fg, &[1.5], 100, 1e-10, 1e-15);
        assert!(m.converged);
        assert!((m.x[0] - 1.99).abs() < 1e-6, "{:?}", m.x);
    }

    /// A gradient that points uphill: every line search fails, the memory is reset, and the
    /// run stops where it started, not converged.
    #[test]
    fn failed_line_search() {
        let calls = std::cell::Cell::new(0);
        let fg = |x: &[f64]| {
            calls.set(calls.get() + 1);
            // Correct for the first iterations, then of the wrong sign.
            let sign = if calls.get() <= 3 { 1.0 } else { -1.0 };
            (
                x[0] * x[0] + 4.0 * x[1] * x[1],
                vec![sign * 2.0 * x[0], sign * 8.0 * x[1]],
            )
        };
        let m = lbfgs(fg, &[3.0, 1.0], 100, 1e-12, 1e-15);
        assert!(!m.converged, "{m:?} after {} calls", calls.get());
        assert!(m.iterations >= 1 && m.iterations < 100);
        assert!(m.x.iter().all(|v| v.is_finite()));
    }

    /// The line search steps back from points where the objective is not finite.
    #[test]
    fn non_finite_region() {
        let fg = |x: &[f64]| {
            if x[0] > 2.0 {
                (f64::INFINITY, vec![0.0])
            } else {
                ((x[0] - 1.9).powi(2), vec![2.0 * (x[0] - 1.9)])
            }
        };
        let m = lbfgs(fg, &[-100.0], 100, 1e-10, 1e-15);
        assert!((m.x[0] - 1.9).abs() < 1e-6, "{:?}", m.x);
    }
}
