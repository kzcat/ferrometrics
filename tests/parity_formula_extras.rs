//! Parity tests for GLM offset / exposure arrays in formulas and for categorical
//! responses, against `statsmodels.formula.api`. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py formula_extras`.

mod parity_formula_common;

use ferrometrics::formula::{GlmExtras, glm, glm_with, logit, ols, probit};
use ferrometrics::genmod::{Family, Link};
use parity_formula_common::*;

/// GLM IRLS stops when the deviance changes by less than 1e-8, as in
/// `parity_formula_models`, which uses the same bound.
const ITERATIVE_TOL: f64 = 1e-8;

fn family(name: &str) -> Family {
    match name {
        "poisson" => Family::Poisson,
        "gaussian" => Family::Gaussian,
        other => panic!("unexpected family {other}"),
    }
}

fn check_glm(name: &str) {
    let f = load(name);
    let df = frame(&f["data"]);
    let formula = f["formula"].as_str().unwrap();
    let offset = (!f["offset"].is_null()).then(|| floats(&f["offset"]));
    let exposure = (!f["exposure"].is_null()).then(|| floats(&f["exposure"]));
    let mut extras = GlmExtras::new();
    if let Some(o) = offset.as_deref() {
        extras = extras.offset(o);
    }
    if let Some(e) = exposure.as_deref() {
        extras = extras.exposure(e);
    }
    let mut model = glm_with(formula, &df, family(f["family"].as_str().unwrap()), &extras).unwrap();
    if f["link"].as_str() == Some("log") {
        model = model.link(Link::Log).unwrap();
    }
    let r = model.fit().unwrap();
    assert_eq!(
        r.exog_names,
        strings(&f["exog_names"]),
        "{name}: exog_names"
    );
    assert_eq!(r.endog_name, f["endog_name"].as_str().unwrap(), "{name}");
    assert_close(
        &format!("{name}: nobs"),
        r.nobs,
        f["nobs"].as_f64().unwrap(),
        ITERATIVE_TOL,
    );
    for (n, got) in [
        ("params", &r.params),
        ("bse", &r.bse),
        ("fittedvalues", &r.fittedvalues),
    ] {
        check_slice(
            &format!("{name}: {n}"),
            got.as_slice(),
            &floats(&f[n]),
            ITERATIVE_TOL,
        );
    }
    for (n, got) in [("deviance", r.deviance), ("llf", r.llf), ("scale", r.scale)] {
        assert_close(
            &format!("{name}: {n}"),
            got,
            f[n].as_f64().unwrap(),
            ITERATIVE_TOL,
        );
    }
}

#[test]
fn exposure_matches_statsmodels() {
    check_glm("formula_extras_glm_exposure");
}

#[test]
fn offset_matches_statsmodels() {
    check_glm("formula_extras_glm_offset");
}

#[test]
fn offset_and_exposure_together_match_statsmodels() {
    check_glm("formula_extras_glm_offset_exposure");
}

#[test]
fn log_link_with_offset_matches_statsmodels() {
    check_glm("formula_extras_glm_gaussian_log_offset");
}

/// Rows with NaN in the data, in the offset or in the exposure are dropped, and
/// the remaining offsets stay aligned with their rows.
#[test]
fn offset_arrays_are_aligned_when_rows_are_dropped() {
    check_glm("formula_extras_glm_missing");
    check_glm("formula_extras_glm_missing_offset_only");
}

#[test]
fn exposure_needs_the_log_link_and_arrays_must_match_the_data() {
    let f = load("formula_extras_glm_exposure");
    let df = frame(&f["data"]);
    let expo = floats(&f["exposure"]);
    // statsmodels: "exposure can only be used with the log link function".
    let extras = GlmExtras::new().exposure(&expo);
    assert!(glm_with("yc ~ x1", &df, Family::Gaussian, &extras).is_err());
    let short = GlmExtras::new().offset(&expo[1..]);
    assert!(glm_with("yc ~ x1", &df, Family::Poisson, &short).is_err());
    // No extras: identical to `glm`.
    let a = glm_with("yc ~ x1", &df, Family::Poisson, &GlmExtras::default())
        .unwrap()
        .fit()
        .unwrap();
    let b = glm("yc ~ x1", &df, Family::Poisson).unwrap().fit().unwrap();
    check_slice("no extras", a.params.as_slice(), b.params.as_slice(), 1e-14);
}

/// statsmodels' `ols`, `logit` and `probit` raise for a string, boolean or `C()`
/// response, so the formula functions return an error too. `glm` with the
/// Binomial family accepts a two-level response as `[successes, failures]`
/// counts; that is not implemented, so it is an error here (and a three-level
/// response is an error in both).
#[test]
fn categorical_responses_are_rejected() {
    let f = load("formula_extras_response_errors");
    let df = frame(&f["data"]);
    for case in f["cases"].as_array().unwrap() {
        let kind = case["kind"].as_str().unwrap();
        let formula = case["formula"].as_str().unwrap();
        let ctx = format!("{kind}: {formula:?}");
        let categorical =
            !case["ok"].as_bool().unwrap() || kind == "glm" && !formula.starts_with("ynum");
        match kind {
            "ols" => {
                let r = ols(formula, &df);
                assert_eq!(r.is_err(), categorical, "{ctx}");
                if let Err(e) = r {
                    assert!(e.to_string().contains("categorical"), "{ctx}: {e}");
                }
            }
            "logit" => {
                let r = logit(formula, &df);
                assert_eq!(r.is_err(), categorical, "{ctx}");
                if let Err(e) = r {
                    assert!(e.to_string().contains("categorical"), "{ctx}: {e}");
                }
            }
            "probit" => assert_eq!(probit(formula, &df).is_err(), categorical, "{ctx}"),
            "glm" => assert_eq!(
                glm(formula, &df, Family::Binomial).is_err(),
                categorical,
                "{ctx}"
            ),
            other => panic!("unexpected kind {other}"),
        }
        if case["ok"].as_bool().unwrap() && formula.starts_with("ynum") {
            // The numeric-response control fits and matches statsmodels.
            let params = match kind {
                "ols" => ols(formula, &df).unwrap().fit().unwrap().params,
                "logit" => logit(formula, &df).unwrap().fit().unwrap().params,
                "probit" => probit(formula, &df).unwrap().fit().unwrap().params,
                _ => {
                    glm(formula, &df, Family::Binomial)
                        .unwrap()
                        .fit()
                        .unwrap()
                        .params
                }
            };
            check_slice(
                &ctx,
                params.as_slice(),
                &floats(&case["params"]),
                ITERATIVE_TOL,
            );
        }
    }
}
