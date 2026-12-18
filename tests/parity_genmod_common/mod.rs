//! Helpers shared by the `parity_genmod_glm_*` integration tests.
//!
//! The fixtures written by `tools/fixtures/genmod_glm_ext.py` carry the full model
//! specification (family, link, weights, offset, exposure, `scale`, `cov_type`) next
//! to the statsmodels results, so one function can rebuild and check every case.
#![allow(dead_code)]

use ferrometrics::genmod::{CovType, Family, FitOptions, Glm, GlmResults, HacKernel, Link, Scale};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

/// Default relative tolerance for GLM results, as in `parity_genmod_glm.rs`.
pub const TOL: f64 = 1e-8;

/// Absolute floor for values that are exactly zero or vanishingly small
/// (e.g. p-values that underflow to 0 in statsmodels).
const ABS: f64 = 1e-12;

pub fn load(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

pub fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn vector(f: &Value, key: &str) -> DVector<f64> {
    DVector::from_vec(floats(&f[key]))
}

fn link_from(spec: &Value) -> Link {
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
        "power" => Link::Power(spec["power"].as_f64().unwrap()),
        "nbinom" => Link::NegativeBinomial(spec["alpha"].as_f64().unwrap()),
        other => panic!("unknown link {other}"),
    }
}

fn family_from(spec: &Value) -> Family {
    match spec["name"].as_str().unwrap() {
        "gaussian" => Family::Gaussian,
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        "gamma" => Family::Gamma,
        "inversegaussian" => Family::InverseGaussian,
        "negativebinomial" => Family::negative_binomial(spec["alpha"].as_f64().unwrap()),
        "tweedie" => Family::Tweedie {
            var_power: spec["var_power"].as_f64().unwrap(),
            eql: spec["eql"].as_bool().unwrap_or(false),
        },
        other => panic!("unknown family {other}"),
    }
}

fn cov_type_from(f: &Value) -> CovType {
    match f["cov_type"].as_str().unwrap() {
        "nonrobust" => CovType::NonRobust,
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => {
            let kw = &f["cov_kwds"];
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

fn scale_from(f: &Value) -> Scale {
    match &f["scale_arg"] {
        Value::Null => Scale::Default,
        Value::String(s) if s == "X2" => Scale::X2,
        Value::String(s) if s == "dev" => Scale::Dev,
        Value::Number(n) => Scale::Fixed(n.as_f64().unwrap()),
        other => panic!("unknown scale {other}"),
    }
}

/// Rebuild the model of a fixture and fit it with the recorded options.
pub fn fit_fixture(f: &Value) -> GlmResults {
    try_fit_fixture(f).unwrap()
}

/// Like [`fit_fixture`], but returns the error of the fit.
pub fn try_fit_fixture(f: &Value) -> ferrometrics::Result<GlmResults> {
    let rows: Vec<Vec<f64>> = f["x"].as_array().unwrap().iter().map(floats).collect();
    let x = DMatrix::from_row_iterator(rows.len(), rows[0].len(), rows.into_iter().flatten());
    let fam = &f["family"];
    let family = family_from(fam);
    let mut model = if f.get("successes").is_some() {
        Glm::binomial_counts(&vector(f, "successes"), &vector(f, "failures"), x).unwrap()
    } else {
        Glm::new(vector(f, "y"), x, family).unwrap()
    };
    if let Some(link) = fam.get("link") {
        model = model.link(link_from(link)).unwrap();
    }
    if f.get("offset").is_some() {
        model = model.offset(vector(f, "offset")).unwrap();
    }
    if f.get("exposure").is_some() {
        model = model.exposure(&vector(f, "exposure")).unwrap();
    }
    if f.get("freq_weights").is_some() {
        model = model.freq_weights(vector(f, "freq_weights")).unwrap();
    }
    if f.get("var_weights").is_some() {
        model = model.var_weights(vector(f, "var_weights")).unwrap();
    }
    let opts = FitOptions::new()
        .cov_type(cov_type_from(f))
        .scale(scale_from(f));
    model.fit_with(&opts)
}

fn close(g: f64, w: f64, tol: f64) -> bool {
    approx::relative_eq!(g, w, max_relative = tol, epsilon = ABS)
}

pub fn check_vec(name: &str, got: &DVector<f64>, want: &Value, tol: f64) {
    let want = floats(want);
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(close(*g, *w, tol), "{name}[{i}]: got {g}, want {w}");
    }
}

/// Compare with a fixture value that is `null` when statsmodels returned a
/// non-finite number (NaN, or infinity for an EQL likelihood at `y = 0`).
fn check_opt(name: &str, got: f64, want: &Value, tol: f64) {
    match want.as_f64() {
        Some(w) => assert!(close(got, w, tol), "{name}: got {got}, want {w}"),
        None => assert!(
            !got.is_finite(),
            "{name}: got {got}, want a non-finite value"
        ),
    }
}

/// Compare every numeric result of a fitted fixture with statsmodels at `tol`;
/// `llf`, `llnull`, `aic` and `bic_llf` use `llf_tol`.
pub fn check_results(name: &str, f: &Value, res: &GlmResults, tol: f64, llf_tol: f64) {
    let ctx = |what: &str| format!("{name}: {what}");
    assert_eq!(
        res.converged,
        f["converged"].as_bool().unwrap(),
        "{}",
        ctx("converged")
    );
    assert_eq!(
        res.iterations as u64,
        f["iterations"].as_u64().unwrap(),
        "{}",
        ctx("iterations")
    );
    check_vec(&ctx("params"), &res.params, &f["params"], tol);
    check_vec(&ctx("bse"), &res.bse, &f["bse"], tol);
    check_vec(&ctx("tvalues"), &res.tvalues, &f["tvalues"], tol);
    check_vec(&ctx("pvalues"), &res.pvalues, &f["pvalues"], tol);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    // A limit is `params -/+ 1.96 bse`: when it is close to zero the subtraction
    // cancels, and its error is relative to the size of the two terms, not of
    // the result (e.g. 1.1e-4 = 0.0917 - 0.0916 in glm_binomial_star98_hc0).
    for (n, got) in [("conf_int_lower", &lo), ("conf_int_upper", &hi)] {
        let want = floats(&f[n]);
        for i in 0..want.len() {
            let terms = res.params[i].abs() + 1.96 * res.bse[i];
            assert!(
                (got[i] - want[i]).abs() <= tol * terms.max(want[i].abs()) + ABS,
                "{name}: {n}[{i}]: got {}, want {}",
                got[i],
                want[i]
            );
        }
    }
    check_vec(
        &ctx("fittedvalues"),
        &res.fittedvalues,
        &f["fittedvalues"],
        tol,
    );
    for (i, row) in f["cov_params"].as_array().unwrap().iter().enumerate() {
        for (j, w) in floats(row).iter().enumerate() {
            let g = res.cov_params[(i, j)];
            // Off-diagonal covariances can be tiny relative to the diagonal.
            let scale = (res.cov_params[(i, i)] * res.cov_params[(j, j)]).sqrt();
            assert!(
                (g - w).abs() <= tol * scale.max(w.abs()) + ABS,
                "{name}: cov_params[{i}][{j}]: got {g}, want {w}"
            );
        }
    }
    for (n, g) in [
        ("llf", res.llf),
        ("llnull", res.llnull),
        ("aic", res.aic),
        ("bic_llf", res.bic_llf),
    ] {
        check_opt(&ctx(n), g, &f[n], llf_tol);
    }
    for (n, g) in [
        ("bic", res.bic),
        ("bic_deviance", res.bic_deviance),
        ("deviance", res.deviance),
        ("null_deviance", res.null_deviance),
        ("pearson_chi2", res.pearson_chi2),
        ("scale", res.scale),
    ] {
        check_opt(&ctx(n), g, &f[n], tol);
    }
    for (n, g) in [
        ("df_model", res.df_model),
        ("df_resid", res.df_resid),
        ("nobs", res.nobs),
    ] {
        check_opt(&ctx(n), g, &f[n], 1e-12);
    }
    if res.llf.is_finite() {
        let want = f["pseudo_rsquared_cs"].as_f64().unwrap();
        // 1 - exp(...) is a difference of nearly equal numbers for tiny effects.
        let got = res.pseudo_rsquared(ferrometrics::genmod::PseudoRSquared::CoxSnell);
        assert!(
            (got - want).abs() <= 1e2 * tol,
            "{name}: pseudo_rsquared_cs: got {got}, want {want}"
        );
    }
}

/// Fit the fixture `name` and compare everything at `tol`, but the likelihood
/// based quantities (`llf`, `llnull`, `aic`, `bic_llf`) at `llf_tol`.
pub fn run_with_llf_tol(name: &str, tol: f64, llf_tol: f64) -> GlmResults {
    let f = load(name);
    let res = fit_fixture(&f);
    check_results(name, &f, &res, tol, llf_tol);
    res
}

/// Fit the fixture `name` and compare everything at `tol`.
pub fn run_with(name: &str, tol: f64) -> GlmResults {
    run_with_llf_tol(name, tol, tol)
}

/// Fit the fixture `name` and compare everything at the default [`TOL`].
pub fn run(name: &str) -> GlmResults {
    run_with(name, TOL)
}
