//! Parity tests for `ols`, `wls`, `glm`, `logit` and `probit` formulas against
//! `statsmodels.formula.api`. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py formula_design`.

mod parity_formula_common;

use ferrometrics::formula::{DataSource, glm, logit, ols, probit, wls};
use ferrometrics::genmod::Family;
use nalgebra::DVector;
use parity_formula_common::*;
use serde_json::Value;

/// OLS and WLS are closed-form, so the project default of 1e-7 applies.
const LINEAR_TOL: f64 = 1e-7;

/// GLM (IRLS, stops when the deviance changes by less than 1e-8) and Logit/Probit
/// (Newton, stops at a parameter change below 1e-8) follow the same iteration
/// path as statsmodels, and agree to about 1e-9 in `parity_genmod_glm` and
/// `parity_discrete_binary`. Those tests use 1e-8, so this one does too.
const ITERATIVE_TOL: f64 = 1e-8;

/// The fields every fitted model has in common.
struct Common<'a> {
    exog_names: &'a [String],
    endog_name: &'a str,
    params: &'a DVector<f64>,
    bse: &'a DVector<f64>,
    tvalues: &'a DVector<f64>,
    pvalues: &'a DVector<f64>,
}

fn check_common(f: &Value, got: Common, tol: f64) {
    let formula = f["formula"].as_str().unwrap();
    let ctx = |s: &str| format!("{formula:?}: {s}");
    assert_eq!(
        got.exog_names,
        strings(&f["exog_names"]),
        "{}",
        ctx("exog_names")
    );
    assert_eq!(
        got.endog_name,
        f["endog_name"].as_str().unwrap(),
        "{}",
        ctx("endog_name")
    );
    for (n, g) in [
        ("params", got.params),
        ("bse", got.bse),
        ("tvalues", got.tvalues),
        ("pvalues", got.pvalues),
    ] {
        check_slice(&ctx(n), g.as_slice(), &floats(&f[n]), tol);
    }
}

fn scalar(f: &Value, key: &str) -> f64 {
    f[key].as_f64().unwrap()
}

/// Fit the fixture's model from its formula and compare with statsmodels.
fn check_fixture<D: DataSource>(name: &str, data: &D) {
    let f = load(name);
    let formula = f["formula"].as_str().unwrap();
    let kind = f["kind"].as_str().unwrap();
    match kind {
        "ols" | "wls" => {
            let r = if kind == "ols" {
                ols(formula, data).unwrap().fit().unwrap()
            } else {
                wls(formula, data, &floats(&f["weights"]))
                    .unwrap()
                    .fit()
                    .unwrap()
            };
            check_common(
                &f,
                Common {
                    exog_names: &r.exog_names,
                    endog_name: &r.endog_name,
                    params: &r.params,
                    bse: &r.bse,
                    tvalues: &r.tvalues,
                    pvalues: &r.pvalues,
                },
                LINEAR_TOL,
            );
            for (n, g) in [
                ("nobs", r.nobs),
                ("df_resid", r.df_resid),
                ("scale", r.scale),
                ("llf", r.llf),
                ("aic", r.aic),
                ("bic", r.bic),
            ] {
                assert_close(&format!("{name}: {n}"), g, scalar(&f, n), LINEAR_TOL);
            }
            // R-squared and F need statsmodels' implicit-constant detection when
            // the intercept is dropped; compare them only with an explicit one.
            if f["has_explicit_const"].as_bool().unwrap() {
                assert_close("rsquared", r.rsquared, scalar(&f, "rsquared"), LINEAR_TOL);
                assert_close("fvalue", r.fvalue, scalar(&f, "fvalue"), LINEAR_TOL);
            }
            let s = r.summary();
            for n in &r.exog_names {
                assert!(s.contains(n.as_str()), "{name}: summary lacks {n}\n{s}");
            }
            assert!(
                s.contains(&r.endog_name),
                "{name}: summary lacks endog name"
            );
        }
        "glm" => {
            let family = match f["family"].as_str().unwrap() {
                "poisson" => Family::Poisson,
                "gaussian" => Family::Gaussian,
                "binomial" => Family::Binomial,
                other => panic!("unexpected family {other}"),
            };
            let r = glm(formula, data, family).unwrap().fit().unwrap();
            check_common(
                &f,
                Common {
                    exog_names: &r.exog_names,
                    endog_name: &r.endog_name,
                    params: &r.params,
                    bse: &r.bse,
                    tvalues: &r.tvalues,
                    pvalues: &r.pvalues,
                },
                ITERATIVE_TOL,
            );
            for (n, g) in [
                ("nobs", r.nobs),
                ("df_resid", r.df_resid),
                ("scale", r.scale),
                ("deviance", r.deviance),
                ("llf", r.llf),
            ] {
                assert_close(&format!("{name}: {n}"), g, scalar(&f, n), ITERATIVE_TOL);
            }
        }
        "logit" | "probit" => {
            let r = if kind == "logit" {
                logit(formula, data).unwrap().fit().unwrap()
            } else {
                probit(formula, data).unwrap().fit().unwrap()
            };
            check_common(
                &f,
                Common {
                    exog_names: &r.exog_names,
                    endog_name: &r.endog_name,
                    params: &r.params,
                    bse: &r.bse,
                    tvalues: &r.tvalues,
                    pvalues: &r.pvalues,
                },
                ITERATIVE_TOL,
            );
            for (n, g) in [("nobs", r.nobs), ("df_resid", r.df_resid), ("llf", r.llf)] {
                assert_close(&format!("{name}: {n}"), g, scalar(&f, n), ITERATIVE_TOL);
            }
        }
        other => panic!("unknown model kind {other}"),
    }
}

/// Run every `formula_fit_*` fixture on the in-crate `DataFrame`.
#[test]
fn formula_models_match_statsmodels() {
    let dir = format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.unwrap().file_name().into_string().unwrap();
            n.strip_suffix(".json")
                .filter(|s| s.starts_with("formula_fit_"))
                .map(str::to_string)
        })
        .collect();
    names.sort();
    assert!(names.len() >= 15, "fixtures are missing: {names:?}");
    for name in names {
        let f = load(&name);
        let df = frame(&f["data"]);
        check_fixture(&name, &df);
    }
}
