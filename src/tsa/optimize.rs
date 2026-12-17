//! Limited-memory BFGS minimizer with a strong-Wolfe line search
//! (Nocedal and Wright, *Numerical Optimization*, algorithms 7.4, 3.5, 3.6).
//!
//! statsmodels maximizes state-space likelihoods with scipy's L-BFGS-B; this
//! is the unbounded variant of the same quasi-Newton method. The two do not
//! follow identical iterates, so only the optimum (not the path) is shared.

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

/// Minimize `fg` (returning value and gradient) from `x0`.
///
/// Stops when the largest gradient component falls below `gtol`, when the
/// relative decrease in the objective over an iteration falls below `ftol`,
/// or after `maxiter` iterations.
pub(crate) fn lbfgs<F>(fg: F, x0: &[f64], maxiter: usize, gtol: f64, ftol: f64) -> Minimum
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
{
    const MEMORY: usize = 10;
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
        // Two-loop recursion for d = -H g.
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
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut dg = dot(&d, &g);
        if dg >= 0.0 {
            // Not a descent direction: restart with steepest descent.
            s_hist.clear();
            y_hist.clear();
            d = g.iter().map(|v| -v).collect();
            dg = dot(&d, &g);
        }
        let alpha0 = if s_hist.is_empty() {
            (1.0 / dot(&g, &g).sqrt()).min(1.0)
        } else {
            1.0
        };
        iterations += 1;
        let Some((alpha, fnew, gnew)) = line_search(&fg, &x, f, &d, dg, alpha0) else {
            if !s_hist.is_empty() {
                // Retry from steepest descent with a fresh curvature memory.
                s_hist.clear();
                y_hist.clear();
                continue;
            }
            // No acceptable step even along -g: optimum up to rounding.
            converged = inf_norm(&g) <= gtol.sqrt();
            break;
        };
        let xnew = axpy(&x, alpha, &d);
        let s: Vec<f64> = xnew.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gnew.iter().zip(&g).map(|(a, b)| a - b).collect();
        let fold = f;
        x = xnew;
        f = fnew;
        g = gnew;
        if dot(&s, &y) > 1e-12 * dot(&y, &y).sqrt() * dot(&s, &s).sqrt() {
            s_hist.push(s);
            y_hist.push(y);
            if s_hist.len() > MEMORY {
                s_hist.remove(0);
                y_hist.remove(0);
            }
        }
        if (fold - f).abs() <= ftol * fold.abs().max(f.abs()).max(1.0) {
            converged = true;
            break;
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

/// Strong-Wolfe line search. Returns `(alpha, f, g)` at the accepted step.
fn line_search<F>(
    fg: &F,
    x: &[f64],
    f0: f64,
    d: &[f64],
    dg0: f64,
    alpha0: f64,
) -> Option<(f64, f64, Vec<f64>)>
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
{
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;
    let eval = |a: f64| {
        let (f, g) = sanitize(fg(&axpy(x, a, d)));
        let dg = dot(&g, d);
        (f, g, dg)
    };
    let mut a_prev = 0.0;
    let mut f_prev = f0;
    let mut dg_prev = dg0;
    let mut a = alpha0;
    for i in 0..30 {
        let (f, g, dg) = eval(a);
        if f > f0 + C1 * a * dg0 || (i > 0 && f >= f_prev) || !f.is_finite() {
            return zoom(&eval, f0, dg0, (a_prev, f_prev, dg_prev), (a, f, dg));
        }
        if dg.abs() <= -C2 * dg0 {
            return Some((a, f, g));
        }
        if dg >= 0.0 {
            return zoom(&eval, f0, dg0, (a, f, dg), (a_prev, f_prev, dg_prev));
        }
        a_prev = a;
        f_prev = f;
        dg_prev = dg;
        a *= 2.0;
    }
    None
}

type Point = (f64, f64, f64);

fn zoom<E>(
    eval: &E,
    f0: f64,
    dg0: f64,
    mut lo: Point,
    mut hi: Point,
) -> Option<(f64, f64, Vec<f64>)>
where
    E: Fn(f64) -> (f64, Vec<f64>, f64),
{
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;
    for _ in 0..40 {
        let (alo, flo, dlo) = lo;
        let (ahi, fhi, _) = hi;
        // Quadratic interpolation from (alo, flo, dlo) and (ahi, fhi), safeguarded.
        let width = ahi - alo;
        let mut a = if fhi.is_finite() {
            let denom = 2.0 * (fhi - flo - dlo * width);
            if denom > 0.0 {
                alo - dlo * width * width / denom
            } else {
                alo + 0.5 * width
            }
        } else {
            alo + 0.5 * width
        };
        let (lo_b, hi_b) = if alo < ahi { (alo, ahi) } else { (ahi, alo) };
        let margin = 0.1 * (hi_b - lo_b);
        if !(a > lo_b + margin && a < hi_b - margin) {
            a = alo + 0.5 * width;
        }
        if (hi_b - lo_b).abs() < 1e-16 * alo.abs().max(1e-16) {
            break;
        }
        let (f, g, dg) = eval(a);
        if f > f0 + C1 * a * dg0 || f >= flo || !f.is_finite() {
            hi = (a, f, dg);
        } else {
            if dg.abs() <= -C2 * dg0 {
                return Some((a, f, g));
            }
            if dg * (ahi - alo) >= 0.0 {
                hi = lo;
            }
            lo = (a, f, dg);
        }
    }
    // Accept the best point found if it decreased the objective.
    let (alo, flo, _) = lo;
    if alo > 0.0 && flo < f0 {
        let (f, g, _) = eval(alo);
        return Some((alo, f, g));
    }
    None
}
