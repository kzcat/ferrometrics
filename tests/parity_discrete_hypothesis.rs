//! `t_test`, `f_test` and `wald_test` on Logit and Probit results, with `cov_p`, `invcov` and
//! `df_constraints`, against statsmodels 0.14.6. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py discrete_hypothesis`.
//!
//! The tests are closed-form functions of `params` and `cov_params`, so the project default
//! of relative 1e-7 applies (the Newton fits agree with statsmodels to 1e-8, see
//! `parity_discrete_binary.rs`; the restriction tests inherit that, with a margin).

mod parity_hypothesis_common;
mod parity_regression_common;

use ferrometrics::discrete::{Logit, Probit};
use parity_hypothesis_common::run_tests;
use parity_regression_common::*;

fn run(fixture: &str) {
    let f = load(fixture);
    let (y, x) = (vector(&f, "y"), matrix(&f, "x"));
    let res = match f["model"].as_str().unwrap() {
        "logit" => Logit::new(y, x).unwrap().fit().unwrap(),
        _ => Probit::new(y, x).unwrap().fit().unwrap(),
    };
    assert_eq!(
        res.df_resid,
        f["df_resid"].as_f64().unwrap(),
        "{fixture}: df_resid"
    );
    assert!(
        !f["use_t"].as_bool().unwrap(),
        "{fixture}: discrete results use the normal"
    );
    assert!(run_tests(fixture, &res, &f) > 30);
}

#[test]
fn logit_spector() {
    run("hypdisc_logit_spector");
}

#[test]
fn probit_spector() {
    run("hypdisc_probit_spector");
}

#[test]
fn logit_synthetic() {
    run("hypdisc_logit_synthetic");
}

#[test]
fn probit_synthetic() {
    run("hypdisc_probit_synthetic");
}

/// A design without an intercept: four parameters, a different `df_resid`.
#[test]
fn logit_noconst() {
    run("hypdisc_logit_noconst");
}
