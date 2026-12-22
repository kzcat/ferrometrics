//! `t_test`, `f_test` and `wald_test` with `cov_p`, `invcov` and `df_constraints` on OLS, WLS
//! and GLM results, against statsmodels 0.14.6. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py regression_hypothesis_options`. The calls without these
//! options are in `parity_regression_hypothesis.rs`.
//!
//! Closed-form functions of `params` and `cov_params`: the project default of relative 1e-7.

mod parity_hypothesis_common;
mod parity_regression_common;

use ferrometrics::genmod::{Family, Glm};
use ferrometrics::regression::{Ols, Wls};
use parity_hypothesis_common::run_tests;
use parity_regression_common::*;

fn run(fixture: &str) {
    let f = load(fixture);
    let (y, x) = (vector(&f, "y"), matrix(&f, "x"));
    let n = match f["model"].as_str().unwrap() {
        "ols" => {
            let model = Ols::new(y, x).unwrap();
            let res = match f["cov_type"].as_str().unwrap() {
                "HC1" => model
                    .fit_cov(ferrometrics::regression::CovType::Hc1)
                    .unwrap(),
                _ => model.fit().unwrap(),
            };
            run_tests(fixture, &res, &f)
        }
        "wls" => {
            let res = Wls::new(y, x, vector(&f, "weights"))
                .unwrap()
                .fit()
                .unwrap();
            run_tests(fixture, &res, &f)
        }
        _ => {
            let family = match f["family"].as_str().unwrap() {
                "poisson" => Family::Poisson,
                _ => Family::Binomial,
            };
            let res = Glm::new(y, x, family).unwrap().fit().unwrap();
            run_tests(fixture, &res, &f)
        }
    };
    assert!(n > 15);
}

#[test]
fn ols_nonrobust() {
    run("hypopt_ols_nonrobust");
}

#[test]
fn ols_hc1() {
    run("hypopt_ols_hc1");
}

#[test]
fn wls_nonrobust() {
    run("hypopt_wls_nonrobust");
}

#[test]
fn glm_binomial() {
    run("hypopt_glm_binomial");
}

#[test]
fn glm_poisson() {
    run("hypopt_glm_poisson");
}
