//! Logit and Probit.

use ferrometrics::Error;
use ferrometrics::discrete::{BinaryResults, Logit, Probit};

use super::common::{
    ABS_FLOOR, Case, Handler, Out, P_SLOPE, TOL, clamp_tol, cond_tol, cond2_tol, max_abs,
    t_abs_from_bse,
};

pub const HANDLERS: &[(&str, Handler)] = &[("logit", logit), ("probit", probit)];

fn check(c: &Case, res: &BinaryResults) -> Result<Out, Error> {
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    // Newton-Raphson stops when the parameters change by less than 1e-8 (statsmodels'
    // `tol=1e-8` on the parameter vector): the last step is quadratic so the error is far
    // below that, and the two implementations take the same steps. If they stop one iteration
    // apart (rounding decides which side of the threshold they are on) the earlier iterate is
    // off by up to ~1e-4 relative.
    let sm_iter = c
        .expected
        .as_ref()
        .and_then(|e| e["iterations"].as_str())
        .and_then(|s| s.parse::<f64>().ok());
    let one_apart = sm_iter.is_some_and(|k| (k - res.iterations as f64).abs() == 1.0);
    let base = if one_apart { 1e-4 } else { TOL };
    let tol = clamp_tol(cond_tol(cond).max(base));
    // bse comes from the inverse Hessian: its error grows like cond^2 * eps.
    let tol_cov = clamp_tol(cond2_tol(cond).max(base));
    let tmax = max_abs(res.tvalues.as_slice());
    let tol_p = clamp_tol(tol_cov * (1.0 + tmax * tmax));
    let (lo, hi) = res.conf_int(c.f64("alpha"))?;
    let pmax = max_abs(res.params.as_slice());
    let ci_abs: Vec<f64> = res
        .params
        .iter()
        .zip(res.bse.iter())
        .map(|(b, se)| tol_cov * (b.abs() + 2.0 * se.abs()))
        .collect();
    // b is accurate to 1e-8 absolute (see `params` below), se to the bse field's floor.
    let t_noise = t_abs_from_bse(
        res.params.as_slice(),
        res.bse.as_slice(),
        1e-8,
        ABS_FLOOR * max_abs(res.bse.as_slice()),
    );
    let mut o = Out::new();
    o.push_abs(
        "params",
        res.params.iter().copied(),
        tol,
        (tol * pmax).max(1e-8),
    )
    .push("bse", res.bse.iter().copied(), tol_cov)
    .push("tvalues", res.tvalues.iter().copied(), tol_cov)
    // t = b / se: the absolute accuracy of b (1e-8) and the bse field's floor (`t_abs_from_bse`).
    .with_abs_each(
        res.bse
            .iter()
            .zip(&t_noise)
            .map(|(se, noise)| if *se > 0.0 { 1e-8 / se + noise } else { 0.0 })
            .collect(),
    )
    .push("pvalues", res.pvalues.iter().copied(), tol_p)
    .with_abs_each(t_noise.iter().map(|n| (P_SLOPE * n).max(1e-12)).collect())
    .push("conf_int_lower", lo.iter().copied(), tol_cov)
    .with_abs_each(ci_abs.clone())
    .push("conf_int_upper", hi.iter().copied(), tol_cov)
    .with_abs_each(ci_abs)
    .matrix("cov_params", &res.cov_params, tol_cov)
    // An off-diagonal covariance is small next to the variances: floor it at `sqrt(v_i v_j)`.
    .with_abs_each(
        (0..res.cov_params.nrows())
            .flat_map(|i| (0..res.cov_params.ncols()).map(move |j| (i, j)))
            .map(|(i, j)| {
                tol_cov
                    * (res.cov_params[(i, i)] * res.cov_params[(j, j)])
                        .abs()
                        .sqrt()
            })
            .collect(),
    );
    let scale = res.llnull.abs() + res.llf.abs();
    for (name, v) in [
        ("llf", res.llf),
        ("llnull", res.llnull),
        ("prsquared", res.prsquared),
        ("llr", res.llr),
        ("aic", res.aic),
        ("bic", res.bic),
    ] {
        o.push_abs(name, [v], tol, tol * scale);
    }
    // A tail probability: d ln p / d llr is about -1/2 per degree of freedom.
    let tol_llr_p = clamp_tol(tol * (1.0 + res.llr));
    // llr is a difference of two log-likelihoods, accurate to ~1e-7 absolute after the Newton stop.
    // Near llr = 0 the p-value moves like sqrt(llr): an absolute llr error `e` is a p-value error
    // of about `sqrt(e)`.
    o.push_abs(
        "llr_pvalue",
        [res.llr_pvalue],
        tol_llr_p,
        1e-6 + (tol * scale + 1e-12).sqrt(),
    )
    .scalar("df_model", res.df_model, 0.0)
    .scalar("df_resid", res.df_resid, 0.0)
    .scalar("nobs", res.nobs, 1e-12)
    .scalar("converged", f64::from(u8::from(res.converged)), 0.0)
    .push_abs("iterations", [res.iterations as f64], 0.0, 1.0);
    o.notes.push(format!(
        "rust converged={} iterations={} perfect_separation={}",
        res.converged, res.iterations, res.perfect_separation
    ));
    Ok(o)
}

fn logit(c: &Case) -> Result<Out, Error> {
    let res = Logit::new(c.dvec("y"), c.matrix("x"))?.fit()?;
    check(c, &res)
}

fn probit(c: &Case) -> Result<Out, Error> {
    let res = Probit::new(c.dvec("y"), c.matrix("x"))?.fit()?;
    check(c, &res)
}
