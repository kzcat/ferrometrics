//! OLS / WLS / GLS with nonrobust, HC0-HC3 and HAC covariances, and (`*_cluster`) one- and
//! two-way cluster-robust covariances.

use ferrometrics::Error;
use ferrometrics::regression::{ClusterOptions, CovType, Gls, Ols, RegressionResults, Wls};

use super::common::{
    ABS_FLOOR, Case, Handler, Out, P_SLOPE, clamp_tol, cond_tol, cond2_tol, cond2_tol_scaled,
    max_abs, t_abs_from_bse,
};

pub const HANDLERS: &[(&str, Handler)] = &[
    ("ols", ols),
    ("wls", wls),
    ("gls", gls),
    ("ols_cluster", ols),
    ("wls_cluster", wls),
    ("gls_cluster", gls),
];

fn cov_type(c: &Case) -> CovType {
    match c.str("cov_type") {
        "nonrobust" => CovType::NonRobust,
        "hc0" => CovType::Hc0,
        "hc1" => CovType::Hc1,
        "hc2" => CovType::Hc2,
        "hc3" => CovType::Hc3,
        "cluster" | "cluster2" => CovType::Cluster,
        "hac" => CovType::Hac {
            maxlags: c.usize("maxlags"),
            use_correction: c.bool("use_correction"),
        },
        other => panic!("unknown cov_type {other}"),
    }
}

fn fit(c: &Case, which: &str) -> Result<RegressionResults, Error> {
    let (y, x) = (c.dvec("y"), c.matrix("x"));
    let cov = cov_type(c);
    let robust = cov != CovType::NonRobust;
    let use_t = c.opt_bool("use_t");
    let res = match which {
        "ols" => Ols::new(y, x)?.fit()?,
        "wls" => Wls::new(y, x, c.dvec("weights"))?.fit()?,
        _ => Gls::new(y, x, c.matrix("sigma"))?.fit()?,
    };
    if cov == CovType::Cluster {
        // `fit(cov_type="cluster", cov_kwds={...}, use_t=...)`: normal unless use_t is given.
        let opts = ClusterOptions::new()
            .use_correction(c.bool("use_correction"))
            .df_correction(c.bool("df_correction"))
            .use_t(use_t.unwrap_or(false));
        let labels = |key: &str| -> Vec<i64> {
            c.get(key)
                .as_array()
                .unwrap_or_else(|| panic!("input.{key} is not an array"))
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect()
        };
        return if c.str("cov_type") == "cluster" {
            res.get_robustcov_results_cluster(&labels("groups"), &opts)
        } else {
            res.get_robustcov_results_cluster_2groups(&labels("groups0"), &labels("groups1"), &opts)
        };
    }
    if robust {
        // `fit(cov_type=..., use_t=...)`: the normal distribution unless use_t is given.
        res.get_robustcov_results(cov, Some(use_t.unwrap_or(false)))
    } else {
        Ok(res)
    }
}

fn run(c: &Case, which: &str) -> Result<Out, Error> {
    let res = fit(c, which)?;
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    let robust = cov_type(c) != CovType::NonRobust;
    // Everything that uses the residuals (ssr, scale, R-squared, llf, sandwiches) inherits
    // their rounding noise: `e = y - X b` has absolute error ~ eps * cond * |fitted|, so the
    // relative error of `ssr` is multiplied by `|fitted| / |resid|`.
    let amp = (res.fittedvalues.norm() / res.resid.norm()).max(1.0);
    let amp = if amp.is_finite() { amp } else { 1.0 };
    // Sensitivity of a least squares solution: the error of the coefficients is about
    // `eps * cond + eps * cond^2 * |resid| / |fitted|` (Golub and Van Loan, 5.3.7), the second
    // term being the one that matters when the residual is not small. Largest observed
    // statsmodels error at the mpmath solution: 3e-7 at cond 4.5e6, where this crate had 2e-6
    // (the bound gives 1e-4 * |resid| / |fitted|).
    let rho = if res.fittedvalues.norm() > 0.0 {
        (res.resid.norm() / res.fittedvalues.norm()).min(100.0)
    } else {
        1.0
    };
    let tol_params = clamp_tol(cond_tol(cond) + 2e-16 * cond * cond * rho);
    let tol = clamp_tol(cond_tol(cond));
    let tol_ssr = clamp_tol((cond_tol(cond) * amp).max(tol_params));
    // Sandwich covariances: statsmodels' own error grows like cond^2 (see `cond2_tol`).
    // HC2/HC3 divide by `(1 - h)^k`: a leverage error is amplified by `k / (1 - h)`.
    let hmax = c.meta_f64("max_leverage").unwrap_or(0.0).min(1.0 - 1e-9);
    let k_hc = match c.str("cov_type") {
        "hc2" => 1.0,
        "hc3" => 2.0,
        _ => 0.0,
    };
    let leverage_amp = 1.0 + k_hc / (1.0 - hmax);
    // A cluster covariance: statsmodels' error exceeded the `4e-15 * cond^2` term of
    // `cond2_tol` by up to 3.8 in 10800 cases (findings (y): both worst cases have 2 clusters
    // and cond 1.4e6 and 2.6e5; `cov_params[0]` off by 1.75e-2 and 9.3e-4 against the 60-digit
    // value, this crate within 1e-8), so that term gets a factor 8, twice the largest ratio.
    // The floor `cond_tol(cond)` (1e-7 for a well-conditioned design) is not multiplied.
    let cluster_amp = if c.str("cov_type").starts_with("cluster") {
        8.0
    } else {
        1.0
    };
    let cov_base = cond2_tol_scaled(cond, cluster_amp);
    let tol_cov = clamp_tol(if robust {
        cov_base * amp * leverage_amp
    } else {
        tol_ssr
    });
    // R-squared of a nearly collinear design: ssr is exact to second order in the coefficient error,
    // but the centered and uncentered fits both go through the ill-conditioned solve; observed
    // differences 5.7e-5 (n = 5, cond 5e7) and 7.6e-7 (n = 659, cond 6e6) against `cond_tol`.
    let tol_r2 = clamp_tol(tol_ssr.max(cond2_tol(cond)));
    // t, p and confidence limits inherit the error of the coefficients.
    // A rank-deficient design's minimum-norm solution depends on an eps-level cut of the small
    // singular values: observed differences up to 2e-6 in t statistics at cond 4e2.
    let rank_floor = if c.meta["rank"]
        .as_u64()
        .is_some_and(|r| (r as usize) < res.params.len())
    {
        1e-5
    } else {
        0.0
    };
    let tol_t = clamp_tol(tol_cov.max(tol_params).max(rank_floor));
    // The robust F statistic uses the inverse of the sandwich, whose condition number is
    // about cond^2 on top of its own error cond^2: statsmodels' F is off by ~ cond^4 * eps
    // (checked with mpmath: for cond 2.9e6 statsmodels gives F = 8.1 and a negative F in
    // another case, while the true values are 109 and 822, which this crate reproduces to 2e-2 / 1e-3).
    // For a rank-deficient design the covariance of the slopes is singular, its numerical rank
    // (and so the F numerator degrees of freedom) is decided by rounding noise in both
    // implementations: F may differ by the factor J / (J - 1) <= 2, and p not at all
    // meaningfully. Compare F only for gross errors there (the garbage 1e16 that inverting
    // the singular matrix gave is caught).
    let rank_deficient = c.meta["rank"]
        .as_u64()
        .is_some_and(|r| (r as usize) < res.params.len());
    // The F test of a cluster covariance inverts the block of the slopes, which is singular
    // when there are fewer clusters than slopes + 1 (or the design is rank deficient): its
    // numerical rank, and so the statistic, is decided by rounding noise in both
    // implementations (findings (y)). Over seeds 1-7 (8400 cases) every F mismatch had a
    // smallest-to-largest singular value ratio of that block in statsmodels' own covariance
    // (`meta.slope_cov_ratio`) below 5.9e-11; the cut-off 1e-9 is 17 times that.
    let f_noise = c.meta_f64("slope_cov_ratio").is_some_and(|r| r < 1e-9);
    let tol_f = if f_noise {
        f64::INFINITY
    } else if robust && rank_deficient {
        if cond < 1e3 { 0.6 } else { f64::INFINITY }
    } else {
        clamp_tol(if robust {
            (1e-15 * cond.powi(4)).max(cond2_tol(cond)) * amp
        } else {
            tol_ssr
        })
    };
    let alpha = c.f64("alpha");
    let (lo, hi) = res.conf_int(alpha)?;
    // For ill-conditioned designs the error of a pinv-based solution is norm-wise: relative
    // to the largest entry, not to each entry. Below cond 1e3 every entry is checked relative to itself.
    let normwise = cond >= 1e3;
    let nw = |vals: &[f64], t: f64| {
        if normwise {
            Some(t * max_abs(vals))
        } else {
            None
        }
    };
    let tmax = max_abs(res.tvalues.as_slice());
    // p-values in the tail: d ln p / d t = -t, so a relative error `e` in t becomes `t^2 e` in p.
    let tol_p = clamp_tol(tol_t * (1.0 + tmax * tmax));
    let q = res.params.len() as f64;
    let tol_fp = if f_noise || (robust && rank_deficient) {
        f64::INFINITY
    } else if res.fvalue.is_finite() {
        clamp_tol(tol_f * (1.0 + res.fvalue * q))
    } else {
        tol_f
    };
    // Confidence limits are `b -+ t * se`: floor each entry at the size of its own terms.
    let ci_abs: Vec<f64> = res
        .params
        .iter()
        .zip(res.bse.iter())
        .map(|(b, se)| {
            let own = tol_t * (b.abs() + 2.0 * se.abs());
            if normwise {
                own.max(tol_t * max_abs(res.params.as_slice()))
            } else {
                own
            }
        })
        .collect();
    let ymax = max_abs(c.vec("y").as_slice());
    let mut o = Out::new();
    let push = |o: &mut Out, name: &str, vals: &[f64], t: f64, abs: Option<f64>| {
        match abs {
            Some(a) => o.push_abs(name, vals.iter().copied(), t, a),
            None => o.push(name, vals.iter().copied(), t),
        };
    };
    push(
        &mut o,
        "params",
        res.params.as_slice(),
        tol_params,
        nw(res.params.as_slice(), tol_params),
    );
    push(
        &mut o,
        "bse",
        res.bse.as_slice(),
        tol_cov,
        nw(res.bse.as_slice(), tol_cov),
    );
    // t = b / se: an entry of `b` far below the norm of `b` is only accurate to `tol * |b|_max`
    // in absolute terms, so t_i is only accurate to that divided by se_i (checked with
    // mpmath on a rank-3 design whose params[1] is 1e-10 times the largest parameter:
    // statsmodels' relative error there is 90%, this crate's 2e-5).
    let bmax = max_abs(res.params.as_slice());
    let own: Vec<f64> = res
        .bse
        .iter()
        .map(|se| {
            if normwise && *se > 0.0 {
                tol_t * (bmax / se + tmax)
            } else {
                0.0
            }
        })
        .collect();
    // ... and se_i only to the floor of the bse field above (`t_abs_from_bse`, joint with the
    // `tol_t * bmax` of b in `own`; negligible unless a standard error is close to that floor,
    // and infinite, not compared, at or below it).
    let se_abs = if normwise { tol_cov } else { ABS_FLOOR } * max_abs(res.bse.as_slice());
    let b_abs = if normwise { tol_t * bmax } else { 0.0 };
    let noise = t_abs_from_bse(res.params.as_slice(), res.bse.as_slice(), b_abs, se_abs);
    // Below cond 1e3 `own` is zero (t is compared relative to itself) and the floor stays the
    // default one, ABS_FLOOR times the largest t, unless `noise` is larger.
    let t_abs: Vec<f64> = own
        .iter()
        .zip(&noise)
        .map(|(a, n)| {
            let floor = if normwise { 0.0 } else { ABS_FLOOR * tmax };
            (a + n).max(floor)
        })
        .collect();
    o.push("tvalues", res.tvalues.iter().copied(), tol_t)
        .with_abs_each(t_abs);
    // |dp/dt| <= 0.4 for the normal and t densities; P_SLOPE (the two-sided p-value) for the
    // rounding-noise part.
    let p_abs: Vec<f64> = own
        .iter()
        .zip(&noise)
        .map(|(a, n)| (0.4 * a + P_SLOPE * n).max(1e-300))
        .collect();
    o.push("pvalues", res.pvalues.iter().copied(), tol_p)
        .with_abs_each(p_abs);
    o.push("conf_int_lower", lo.iter().copied(), tol_t)
        .with_abs_each(ci_abs.clone());
    o.push("conf_int_upper", hi.iter().copied(), tol_t)
        .with_abs_each(ci_abs);
    // R-squared is a difference `1 - ssr / tss`: an absolute floor, as for p-values.
    o.push_abs("rsquared", [res.rsquared], tol_r2, 1e-12)
        .push_abs(
            "rsquared_adj",
            [res.rsquared_adj],
            tol_r2,
            1e-12 * res.nobs.max(1.0),
        )
        .scalar("fvalue", res.fvalue, tol_f)
        .push_abs("f_pvalue", [res.f_pvalue], tol_fp, 1e-300)
        .scalar("llf", res.llf, tol_ssr)
        .scalar("aic", res.aic, tol_ssr)
        .scalar("bic", res.bic, tol_ssr)
        .scalar("ssr", res.ssr, tol_ssr)
        .scalar("scale", res.scale, tol_ssr)
        .scalar("df_model", res.df_model, 0.0)
        .scalar("df_resid", res.df_resid, 0.0)
        .scalar("nobs", res.nobs, 0.0);
    let cov: Vec<f64> = (0..res.cov_params.nrows())
        .flat_map(|i| (0..res.cov_params.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| res.cov_params[(i, j)])
        .collect();
    push(&mut o, "cov_params", &cov, tol_cov, nw(&cov, tol_cov));
    // Residuals and fitted values are accurate relative to the size of y, not to each entry.
    push(
        &mut o,
        "fittedvalues",
        res.fittedvalues.as_slice(),
        tol,
        Some(tol * ymax),
    );
    push(&mut o, "resid", res.resid.as_slice(), tol, Some(tol * ymax));
    Ok(o)
}

pub fn ols(c: &Case) -> Result<Out, Error> {
    run(c, "ols")
}
pub fn wls(c: &Case) -> Result<Out, Error> {
    run(c, "wls")
}
pub fn gls(c: &Case) -> Result<Out, Error> {
    run(c, "gls")
}
