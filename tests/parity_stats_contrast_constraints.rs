//! Constraint strings, dictionaries and tuples for `t_test`, `f_test` and `wald_test`
//! against statsmodels 0.14.6 and patsy 1.0.3 (#75). Regenerate fixtures with
//! `uv run tools/gen_fixtures.py stats_contrast_constraints`.
//!
//! * `contrast_patsy.json`: the `(R, q)` that `DesignInfo(names).linear_constraint(obj)`
//!   builds, or the exception it raises, for a few hundred constraints on several lists of
//!   parameter names. `R` and `q` are compared for equality (not within a tolerance): both
//!   sides do the same IEEE operations in the same order. An error is compared by its message,
//!   which for a `PatsyError` contains the string and the span below it; the exceptions that
//!   come from the Python runtime (`IndexError: list index out of range` for a string with no
//!   tokens, the `AssertionError` of a `DesignInfo` with repeated names, and the
//!   `RecursionError` of a tree deeper than about 497 levels) are compared as errors only.
//! * `contrast_<model>.json`: `t_test`, `f_test` and `wald_test` called with a constraint on
//!   OLS, WLS, GLS, GLM, Logit and Probit results with named columns, at the project default
//!   of relative 1e-7 (closed-form functions of `params` and `cov_params`).

mod parity_contrast_common;
mod parity_hypothesis_common;
mod parity_regression_common;

use ferrometrics::Error;
use ferrometrics::stats::contrast::linear_constraint;
use parity_contrast_common::*;
use parity_hypothesis_common::{check_t, check_wald};
use parity_regression_common::load;

fn names_of(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn patsy_linear_constraint() {
    let f = load("contrast_patsy");
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 300);
    let (mut ok, mut failed) = (0, 0);
    for (i, case) in cases.iter().enumerate() {
        let names = names_of(&case["names"]);
        let c = constraint_from(&case["constraint"]);
        let what = format!("case {i} {names:?} {c:?}");
        let got = linear_constraint(&names, c);
        if let Some(kind) = case["error"].as_str() {
            let want = case["message"].as_str().unwrap();
            let err = got.expect_err(&format!("{what}: patsy raises {kind}: {want}"));
            let runtime = matches!(kind, "AssertionError" | "RecursionError")
                || want == "list index out of range";
            if !runtime {
                assert_eq!(err, Error::InvalidInput(want.to_string()), "{what}");
            }
            failed += 1;
        } else {
            let lc = got.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(lc.variable_names, names, "{what}");
            check_linear_constraint(&what, &lc, case);
            ok += 1;
        }
    }
    assert!(ok > 150 && failed > 150, "{ok} ok, {failed} errors");
}

fn run(tag: &str) {
    let fixture = format!("contrast_{tag}");
    let f = load(&fixture);
    let names = names_of(&f["exog_names"]);
    let res = fit_spec(&f, Some(&names));
    assert_eq!(res.exog_names(), names.as_slice());
    let tests = f["tests"].as_array().unwrap();
    assert!(tests.len() > 200);
    for (i, t) in tests.iter().enumerate() {
        let kind = t["kind"].as_str().unwrap();
        let name = format!("{fixture} test {i} ({kind}) {}", t["constraint"]);
        let option = t["option"].as_bool();
        let c = constraint_from(&t["constraint"]);
        let lc = res.linear_constraint(c.clone()).unwrap();
        check_linear_constraint(&name, &lc, &t["patsy"]);
        match kind {
            "t" => check_t(&name, &res.t_test_constraint(c, option).unwrap(), t),
            "f" => check_wald(&name, &res.f_test_constraint(c).unwrap(), t),
            _ => check_wald(&name, &res.wald_test_constraint(c, option).unwrap(), t),
        }
    }
}

#[test]
fn ols() {
    run("ols");
}

#[test]
fn wls() {
    run("wls");
}

#[test]
fn gls() {
    run("gls");
}

#[test]
fn glm_poisson() {
    run("glm_poisson");
}

#[test]
fn glm_binomial() {
    run("glm_binomial");
}

#[test]
fn logit() {
    run("logit");
}

#[test]
fn probit() {
    run("probit");
}
