//! `wald_test` and `f_test` with a restriction matrix whose rows are linearly dependent,
//! against statsmodels 0.14.6 on OLS, WLS, GLS, GLM, Logit and Probit results (#76).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_contrast_dependent`.
//!
//! statsmodels does not look at the rank of `R`: it takes `pinv(R V R')`, uses the rank of
//! `R V R'` as the number of restrictions when it is lower, and warns. The fixtures record
//! `df_num` (the lowered number), the statistic and the p-value of every call; `df_num` is
//! compared exactly, the rest at the project default of relative 1e-7 (closed-form functions
//! of `params` and `cov_params`).

mod parity_contrast_common;
mod parity_hypothesis_common;
mod parity_regression_common;

use parity_contrast_common::fit_spec;
use parity_hypothesis_common::run_tests;
use parity_regression_common::load;

fn run(tag: &str) {
    let fixture = format!("depends_{tag}");
    let f = load(&fixture);
    let res = fit_spec(&f, None);
    let n = run_tests(&fixture, &res, &f);
    assert!(n > 100, "{fixture}: {n} tests");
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
