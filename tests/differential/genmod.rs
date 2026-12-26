//! GLM (all families and links, offset, exposure, weights, scale, HC/HAC).

use ferrometrics::Error;
use ferrometrics::genmod::{CovType, Family, FitOptions, Glm, HacKernel, Link, Scale};
use serde_json::Value;

use super::common::{
    ABS_FLOOR, Case, Handler, MAX_TOL, Out, P_SLOPE, clamp_tol, cond_tol, cond2_tol, flatten,
    max_abs, parse_f64, t_abs_from_bse,
};

pub const HANDLERS: &[(&str, Handler)] = &[("glm", glm)];

fn link_of(spec: &Value) -> Link {
    match spec["name"].as_str().unwrap() {
        "identity" => Link::Identity,
        "log" => Link::Log,
        "logit" => Link::Logit,
        "probit" => Link::Probit,
        "inverse_power" => Link::InversePower,
        "sqrt" => Link::Sqrt,
        "inverse_squared" => Link::InverseSquared,
        "logc" => Link::LogC,
        "cauchy" => Link::Cauchy,
        "cloglog" => Link::CLogLog,
        "loglog" => Link::LogLog,
        "power" => Link::Power(parse_f64(&spec["power"])),
        "nbinom" => Link::NegativeBinomial(parse_f64(&spec["alpha"])),
        other => panic!("unknown link {other}"),
    }
}

fn family_of(spec: &Value) -> Family {
    match spec["name"].as_str().unwrap() {
        "gaussian" => Family::Gaussian,
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        "gamma" => Family::Gamma,
        "inversegaussian" => Family::InverseGaussian,
        "negativebinomial" => Family::negative_binomial(parse_f64(&spec["alpha"])),
        "tweedie" => Family::Tweedie {
            var_power: parse_f64(&spec["var_power"]),
            eql: spec["eql"].as_bool().unwrap_or(false),
        },
        other => panic!("unknown family {other}"),
    }
}

fn cov_of(c: &Case) -> CovType {
    match c.str("cov_type") {
        "nonrobust" => CovType::NonRobust,
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => {
            let kw = c.get("cov_kwds");
            CovType::Hac {
                maxlags: kw["maxlags"].as_u64().unwrap() as usize,
                use_correction: kw["use_correction"].as_bool().unwrap_or(false),
                kernel: match kw["kernel"].as_str() {
                    Some("uniform") => HacKernel::Uniform,
                    _ => HacKernel::Bartlett,
                },
            }
        }
        other => panic!("unknown cov_type {other}"),
    }
}

fn scale_of(c: &Case) -> Scale {
    match c.get("scale") {
        Value::Null => Scale::Default,
        Value::String(s) if s == "X2" => Scale::X2,
        Value::String(s) if s == "dev" => Scale::Dev,
        v => Scale::Fixed(parse_f64(v)),
    }
}

/// The absolute allowance that is the same as a relative tolerance `r` for a value `g`:
/// `|g - e| <= r * max(|g|, |e|)` holds exactly when `|g - e| <= r |g| / (1 - r)`. Infinite (the
/// entry is not compared) when `r` is.
fn rel_as_abs(r: f64, g: f64) -> f64 {
    if r.is_infinite() {
        f64::INFINITY
    } else {
        r * g.abs() / (1.0 - r)
    }
}

/// Factor between the spread of an entry of statsmodels' robust covariance over equivalent
/// presentations of the same input (`meta.robust_ref_spread` per standard error,
/// `meta.robust_ref_spread_cov` per entry of `cov_params`; tools/differential/models/genmod.py) and
/// the tolerance of that entry. In 1,501 non-gray HC cases (glm seeds 301-312, 1,000 cases each),
/// against an exact evaluation of statsmodels' own sandwich
/// (tools/differential/glm_sandwich_ref.py), the error of a `bse` entry was at most 1.07 times its
/// own spread measured on the same machine (232 entries above 1e-12, median 0.40) and that of a
/// `cov_params` entry at most 1.36 times its own (1,824 entries, median 0.38); no entry with an
/// error above 1e-12 had a spread of 0. Ten, as for the White test (stats.rs, findings/README.md
/// (g)), leaves room for a machine that is further off than the one measured. HAC cases carry a
/// spread over the five presentations that leave the HAC estimator unchanged: three reorderings and
/// two scalings of the design (findings/README.md (k), with its own measurement). A case without
/// the measurement (it failed, non-robust) is compared as strictly as before. See
/// tools/differential/findings/README.md (h).
const REF_SPREAD_FACTOR: f64 = 10.0;

/// Multiple of the spread of statsmodels' own fitted value over its presentations of the same input
/// (`meta.fv_ref_spread`, tools/differential/models/genmod.py `fitted_ref_spread`) that is allowed
/// as the absolute difference. Seed 7707 index 79: Rust differs from statsmodels by 3.4 times the
/// spread. Ten, as for the other spreads (`REF_SPREAD_FACTOR`), leaves room for a machine whose
/// rounding is further off than the one measured. tools/differential/findings/README.md (p).
const FV_SPREAD_FACTOR: f64 = 10.0;

/// How many times the measured error of statsmodels' Tweedie log-likelihood terms
/// (`meta.wright_bessel_llf_error`: scipy's `wright_bessel` against the float64 log-space series
/// of the generator) a Tweedie `llf` is allowed to differ by, as an absolute floor. That measurement
/// is the error of the reference itself, not a spread: the generator's series was within 4.6e-13
/// (relative to `ln Phi`) of 50-digit mpmath over the 251 Tweedie cases of glm seeds 401-416
/// (tools/differential/tweedie_llf_ref.py), and in seed 406 index 879 the difference of
/// ferrometrics' `llf` from statsmodels' (1.69984e-5) equals the measured error (1.69984e-5) to 1.7e-13.
/// Two leaves room for ferrometrics' own series to be off by as much as statsmodels' measured
/// error. findings/README.md (q).
const WRIGHT_BESSEL_ERR_FACTOR: f64 = 2.0;

fn glm(c: &Case) -> Result<Out, Error> {
    let x = c.matrix("x");
    let family = family_of(c.get("family"));
    let mut model = if c.has("successes") {
        Glm::binomial_counts(&c.dvec("successes"), &c.dvec("failures"), x)?
    } else {
        Glm::new(c.dvec("y"), x, family)?
    };
    if c.has("link") {
        model = model.link(link_of(c.get("link")))?;
    }
    if c.has("offset") {
        model = model.offset(c.dvec("offset"))?;
    }
    if c.has("exposure") {
        model = model.exposure(&c.dvec("exposure"))?;
    }
    if c.has("freq_weights") {
        model = model.freq_weights(c.dvec("freq_weights"))?;
    }
    if c.has("var_weights") {
        model = model.var_weights(c.dvec("var_weights"))?;
    }
    let opts = FitOptions::new().cov_type(cov_of(c)).scale(scale_of(c));
    let res = model.fit_with(&opts)?;
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    // IRLS stops when the deviance changes by less than 1e-8. If the two implementations stop
    // one iteration apart (rounding decides which side of the threshold they are on), their
    // parameters differ by the error of the earlier iterate, up to ~1e-4 (the deviance is
    // quadratic around the optimum, so a change of 1e-8 means a parameter error up to about
    // sqrt(1e-8)). More than one iteration apart is a real difference.
    let sm_iter = c
        .expected
        .as_ref()
        .and_then(|e| e["iterations"].as_str())
        .and_then(|s| s.parse::<f64>().ok());
    let one_apart = sm_iter.is_some_and(|k| (k - res.iterations as f64).abs() == 1.0);
    // IRLS stops when the deviance changes by less than 1e-8; the contraction rate near the optimum
    // is close to 1 for non-canonical links, so two implementations that stop at the same iteration
    // can still differ by ~1e-7 in the parameters (observed: 1e-7 in params, 1.4e-5 in a t statistic
    // near 0, NB with the sqrt link, cond 3.7) because their iterates differ in the last bits.
    let base = if one_apart { 1e-4 } else { 1e-6 };
    let tol = clamp_tol(cond_tol(cond).max(base));
    // The sandwich uses the inverse of the observed Hessian: statsmodels (and so the
    // reference) loses `cond^2 * eps` digits there, like the HAC covariance of OLS.
    let robust = cov_of(c) != CovType::NonRobust;
    let tol_cov = if robust {
        // IRLS adds its own noise to the `cond^2 * eps` of the Hessian inverse: allow ten times
        // the factor used for OLS (largest observed ratio of the difference to cond^2: 1e-14).
        clamp_tol((10.0 * cond2_tol(cond)).max(base))
    } else {
        tol
    };
    // A sandwich estimated with four or fewer residual degrees of freedom is dominated by single
    // observations (leverages near 1); observed 20% differences at n = 6, p = 2, so skip it.
    let tol_cov = if robust && res.df_resid <= 4.0 {
        f64::INFINITY
    } else {
        tol_cov
    };
    // The Hessian is weighted by the IRLS weights, which can make it far worse conditioned than
    // the design (`cond`). For HC0-HC3 and HAC the generator measures how far statsmodels' own
    // `bse` and `cov_params` move, entry by entry, over equivalent presentations of the same input
    // (reorderings; for HAC also scalings of the design; `robust_ref_spread`,
    // `robust_ref_spread_cov`); each entry is compared no tighter than
    // `REF_SPREAD_FACTOR` times its own spread, and skipped above 5% (`clamp_tol`). Per entry,
    // because one unstable coefficient or an off-diagonal entry near zero moves far more than the
    // others. The t statistics, p-values and confidence limits take the spread of their `bse`.
    // The allowance enters as a per-entry absolute floor equal to that relative tolerance.
    let k = res.params.len();
    let rel_each = |key: &str, len: usize| -> Vec<f64> {
        let v = &c.meta[key];
        let s = if v.is_array() { flatten(v) } else { Vec::new() };
        if s.len() == len {
            s.iter()
                .map(|s| clamp_tol(tol_cov.max(REF_SPREAD_FACTOR * s)))
                .collect()
        } else {
            vec![tol_cov; len]
        }
    };
    let rel_se = rel_each("robust_ref_spread", k);
    let rel_cov = rel_each("robust_ref_spread_cov", k * k);
    // The extra allowance of an entry whose spread loosens it; nothing for the others, which keep
    // exactly the comparison they had (`tol_cov` and the field's default floor).
    let extra = |r: f64, g: f64| if r > tol_cov { rel_as_abs(r, g) } else { 0.0 };
    // The default absolute floor of a field (`compare` in common.rs): ABS_FLOOR times the largest
    // finite expected magnitude.
    let default_floor = |name: &str| {
        let e = c
            .expected
            .as_ref()
            .filter(|e| !e[name].is_null())
            .map(|e| flatten(&e[name]))
            .unwrap_or_default();
        ABS_FLOOR
            * e.iter()
                .filter(|v| v.is_finite())
                .fold(0.0_f64, |m, v| m.max(v.abs()))
    };
    // p-values in the tail: d ln p / d t = -t, so a relative error in t becomes `t^2` times that in p.
    let tmax = max_abs(res.tvalues.as_slice());
    let tol_p = clamp_tol(tol_cov * (1.0 + tmax * tmax));
    // Tweedie 1 < p < 2 without `eql`: statsmodels evaluates the log-likelihood series with
    // `scipy.special.wright_bessel`, whose accuracy limits it to 1e-6 (see
    // tests/parity_genmod_glm_families.rs, WRIGHT_BESSEL_LLF_TOL).
    let wright = matches!(family, Family::Tweedie { var_power, eql: false } if var_power > 1.0 && var_power < 2.0);
    let tol_llf = if wright { tol.max(1e-6) } else { tol };
    // Beyond that, the generator measures the error of scipy's `wright_bessel` terms in this case
    // (`meta.wright_bessel_llf_error`, absolute, in `llf`; the terms do not depend on the fitted
    // mean, so `llnull` carries the same error, and `aic` and `bic_llf` twice it). Zero for every
    // other case. findings/README.md (q).
    let wb_err = c
        .meta_f64("wright_bessel_llf_error")
        .filter(|e| e.is_finite())
        .map_or(0.0, |e| WRIGHT_BESSEL_ERR_FACTOR * e);
    // A cloglog fit with a fitted mean at 1: the generator measures how far statsmodels' own
    // parameters move over eight row orders (`meta.params_ref_spread`, absolute, per parameter;
    // tools/differential/models/genmod.py, findings/README.md (j)). Each parameter gets
    // `REF_SPREAD_FACTOR` times its spread as an absolute allowance (seed 304 index 448: the
    // difference was 0.54 times the spread). Only the parameters: their t statistics, p-values
    // and confidence limits keep their comparison. Zero for every other case.
    let b_spread: Vec<f64> = {
        let v = &c.meta["params_ref_spread"];
        let s = if v.is_array() { flatten(v) } else { Vec::new() };
        if s.len() == k {
            s.iter().map(|s| REF_SPREAD_FACTOR * s).collect()
        } else {
            vec![0.0; k]
        }
    };
    let (lo, hi) = res.conf_int(c.f64("alpha"))?;
    let ci_abs: Vec<f64> = res
        .params
        .iter()
        .zip(res.bse.iter())
        .zip(&rel_se)
        .map(|((b, se), r)| {
            let r = if *r > tol_cov { *r } else { tol_cov };
            if r.is_infinite() {
                f64::INFINITY
            } else {
                r * (b.abs() + 2.0 * se.abs())
            }
        })
        .collect();
    let pmax = max_abs(res.params.as_slice());
    // b is accurate to 1e-8 absolute (see `params` below), se to the bse field's floor.
    let t_noise = t_abs_from_bse(
        res.params.as_slice(),
        res.bse.as_slice(),
        1e-8,
        ABS_FLOOR * max_abs(res.bse.as_slice()),
    );
    // A fitted value whose linear predictor cancels is determined by rounding. For such a case the
    // generator measured how far statsmodels' own fitted values move over ten presentations of the
    // same input (`meta.fv_ref_spread`, absolute, per value; findings/README.md (p)). Each value
    // gets `FV_SPREAD_FACTOR` times its spread as an absolute allowance, and is skipped (the rule
    // of `clamp_tol`) when that is above 5% of the value. Without the measurement the allowance is
    // the field's usual floor.
    let fv_floor = default_floor("fittedvalues");
    let fv_abs: Vec<f64> = {
        let v = &c.meta["fv_ref_spread"];
        let spread = if v.is_array() { flatten(v) } else { Vec::new() };
        if spread.len() == res.fittedvalues.len() {
            spread
                .iter()
                .zip(res.fittedvalues.iter())
                .map(|(s, f)| {
                    let a = FV_SPREAD_FACTOR * s;
                    if a > MAX_TOL * f.abs() {
                        f64::INFINITY
                    } else {
                        a.max(fv_floor)
                    }
                })
                .collect()
        } else {
            vec![fv_floor; res.fittedvalues.len()]
        }
    };
    let mut o = Out::new();
    // The stopping rule (deviance change < 1e-8, absolute) limits the absolute accuracy of
    // coefficients that are close to zero.
    o.push_abs(
        "params",
        res.params.iter().copied(),
        tol,
        (tol * pmax).max(1e-8),
    )
    .with_abs_each(
        b_spread
            .iter()
            .map(|s| (tol * pmax).max(1e-8).max(*s))
            .collect(),
    )
    .push("bse", res.bse.iter().copied(), tol_cov)
    .with_abs_each(
        res.bse
            .iter()
            .zip(&rel_se)
            .map(|(se, r)| extra(*r, *se).max(default_floor("bse")))
            .collect(),
    )
    .push("tvalues", res.tvalues.iter().copied(), tol_cov)
    // t = b / se with b only accurate to 1e-8 absolute (see params), and se only to the bse
    // field's norm-wise floor (`t_abs_from_bse`).
    .with_abs_each(
        res.bse
            .iter()
            .zip(&t_noise)
            .zip(res.tvalues.iter().zip(&rel_se))
            .map(|((se, noise), (t, r))| {
                let b_noise = if *se > 0.0 { 1e-8 / se + noise } else { 0.0 };
                b_noise + extra(*r, *t)
            })
            .collect(),
    )
    .push("pvalues", res.pvalues.iter().copied(), tol_p)
    .with_abs_each(
        t_noise
            .iter()
            .zip(res.tvalues.iter().zip(res.pvalues.iter()))
            .zip(&rel_se)
            .map(|((n, (t, p)), r)| {
                // the p-value of an entry loosened by its spread, as `tol_p` for the field
                let rp = if *r > tol_cov {
                    clamp_tol(r * (1.0 + t * t))
                } else {
                    0.0
                };
                (P_SLOPE * n).max(1e-12) + if rp > 0.0 { rel_as_abs(rp, *p) } else { 0.0 }
            })
            .collect(),
    )
    .push("conf_int_lower", lo.iter().copied(), tol_cov)
    .with_abs_each(ci_abs.clone())
    .push("conf_int_upper", hi.iter().copied(), tol_cov)
    .with_abs_each(ci_abs)
    .matrix("cov_params", &res.cov_params, tol_cov)
    .with_abs_each({
        let cmax = max_abs(res.cov_params.as_slice());
        // row-major, like `Out::matrix` and the generator's list of rows
        (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .zip(&rel_cov)
            .map(|((i, j), r)| {
                rel_as_abs(*r, res.cov_params[(i, j)].abs().max(1e-12 * cmax)).max(ABS_FLOOR * cmax)
            })
            .collect()
    })
    .push("fittedvalues", res.fittedvalues.iter().copied(), tol)
    .with_abs_each(fv_abs);
    for (name, v) in [
        ("llf", res.llf),
        ("llnull", res.llnull),
        ("aic", res.aic),
        ("bic", res.bic),
        ("bic_llf", res.bic_llf),
        ("bic_deviance", res.bic_deviance),
        ("deviance", res.deviance),
        ("null_deviance", res.null_deviance),
        ("pearson_chi2", res.pearson_chi2),
        ("scale", res.scale),
    ] {
        // Likelihoods are sums of terms of either sign: floor at the size of the null model's.
        let t = if matches!(name, "llf" | "llnull" | "aic" | "bic_llf") {
            tol_llf
        } else {
            tol
        };
        let wb = match name {
            "llf" | "llnull" => wb_err,
            "aic" | "bic_llf" => 2.0 * wb_err,
            _ => 0.0,
        };
        o.push_abs(
            name,
            [v],
            t,
            (t * (res.llnull.abs() + res.llf.abs())).max(wb),
        );
    }
    o.scalar("df_model", res.df_model, 0.0)
        .scalar("df_resid", res.df_resid, 0.0)
        .scalar("nobs", res.nobs, 1e-12)
        .scalar("converged", f64::from(u8::from(res.converged)), 0.0)
        .push_abs("iterations", [res.iterations as f64], 0.0, 1.0);
    let e = c.expected.as_ref().unwrap_or(&Value::Null);
    o.notes.push(format!(
        "rust converged={} iterations={}; statsmodels converged={} iterations={}",
        res.converged, res.iterations, e["converged"], e["iterations"]
    ));
    Ok(o)
}
