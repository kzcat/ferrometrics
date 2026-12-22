//! Robust covariance (HC0-HC3, HAC) parity with statsmodels `fit(cov_type=...)`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py regression_robust`.
//!
//! Inference uses the normal distribution unless the fixture says `use_t`.

mod parity_regression_common;

use ferrometrics::regression::{CovType, Gls, Ols, RegressionResults, Wls};
use parity_regression_common::*;
use serde_json::Value;

fn cov_type(f: &Value) -> CovType {
    match f["cov_type"].as_str().unwrap() {
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => CovType::Hac {
            maxlags: f["maxlags"].as_u64().unwrap() as usize,
            // statsmodels defaults to no small-sample correction when it is not given.
            use_correction: f["use_correction"].as_bool().unwrap_or(false),
        },
        other => panic!("unknown cov_type {other}"),
    }
}

fn check(res: &RegressionResults, f: &Value, tol: f64) {
    assert_eq!(res.use_t, f["use_t"].as_bool().unwrap());
    check_fields(res, f, tol);
    let cov = matrix(f, "cov_params");
    for i in 0..cov.nrows() {
        for j in 0..cov.ncols() {
            assert_close(
                &format!("cov_params[{i},{j}]"),
                res.cov_params[(i, j)],
                cov[(i, j)],
                tol,
            );
        }
    }
    check_summary_robust(res, f);
}

fn check_summary_robust(res: &RegressionResults, f: &Value) {
    let s = res.summary();
    assert!(s.contains(f["cov_type"].as_str().unwrap()), "{s}");
    let col = if res.use_t { "P>|t|" } else { "P>|z|" };
    assert!(s.contains(col), "{s}");
    // Standard errors printed in the table are the robust ones.
    let first_bse = floats(&f["bse"])[0];
    let line = s
        .lines()
        .find(|l| l.starts_with("const") || l.starts_with("x1"))
        .unwrap();
    let printed: f64 = line.split_whitespace().nth(2).unwrap().parse().unwrap();
    assert_close("summary bse[0]", printed, first_bse, 1e-4);
}

/// Looser tolerance for the Longley HAC fixture, 1e-5 instead of 1e-7.
///
/// Longley's design has condition number 4.9e9. The HAC sandwich `A S A` loses
/// digits when `A = (X'X)^-1` is formed, as statsmodels does, so its output is only
/// accurate to about 1e-8: against a 60-digit mpmath computation of the same quantity,
/// statsmodels' HAC bse[0] is off by 1.4e-8 and bse[2] by 2.8e-8, while this crate
/// (which builds the sandwich from `pinv(X)` directly) is within 3e-10.
/// The p-value amplifies the bse error to 1.4e-7, and the upper confidence limit of
/// params[2] (-0.00094, from -0.0358 + 1.96 * 0.0178) loses further digits to
/// cancellation (relative difference 1.0e-6), so the default tolerance cannot hold.
const LONGLEY_HAC_TOL: f64 = 1e-5;

fn tol_for(name: &str) -> f64 {
    if name == "longley_ols_hac_lags2_nocorr" {
        LONGLEY_HAC_TOL
    } else {
        TOL
    }
}

fn run_ols(name: &str) {
    let f = load(name);
    let tol = tol_for(name);
    let model = Ols::new(vector(&f, "y"), matrix(&f, "x")).unwrap();
    let use_t = f["use_t"].as_bool().unwrap();
    let res = model
        .fit()
        .unwrap()
        .get_robustcov_results(cov_type(&f), Some(use_t))
        .unwrap();
    check(&res, &f, tol);
    // `fit_cov` is the shortcut that applies the statsmodels default for `use_t`.
    if !use_t {
        check(&model.fit_cov(cov_type(&f)).unwrap(), &f, tol);
    }
}

fn run_wls(name: &str) {
    let f = load(name);
    let res = Wls::new(vector(&f, "y"), matrix(&f, "x"), vector(&f, "weights"))
        .unwrap()
        .fit_cov(cov_type(&f))
        .unwrap();
    check(&res, &f, TOL);
}

fn run_gls(name: &str) {
    let f = load(name);
    let res = Gls::new(vector(&f, "y"), matrix(&f, "x"), matrix(&f, "sigma"))
        .unwrap()
        .fit_cov(cov_type(&f))
        .unwrap();
    check(&res, &f, TOL);
}

macro_rules! ols_cases {
    ($($name:ident),* $(,)?) => {
        $( #[test] fn $name() { run_ols(stringify!($name)); } )*
    };
}

ols_cases!(
    longley_ols_hc0,
    longley_ols_hc1,
    longley_ols_hc2,
    longley_ols_hc3,
    synthetic_ols_hc0,
    synthetic_ols_hc1,
    synthetic_ols_hc2,
    synthetic_ols_hc3,
    synthetic_ols_hc3_noconst,
    synthetic_ols_hc1_use_t,
    synthetic_ols_hac_lags0_nocorr,
    synthetic_ols_hac_lags0_corr,
    synthetic_ols_hac_lags2_nocorr,
    synthetic_ols_hac_lags2_corr,
    synthetic_ols_hac_lags5_nocorr,
    synthetic_ols_hac_lags5_corr,
    longley_ols_hac_lags2_nocorr,
    synthetic_ols_hac_noconst,
    synthetic_ols_hac_default_correction,
);

#[test]
fn synthetic_wls_hc1() {
    run_wls("synthetic_wls_hc1");
}

#[test]
fn synthetic_wls_hc3() {
    run_wls("synthetic_wls_hc3");
}

#[test]
fn synthetic_wls_hac() {
    run_wls("synthetic_wls_hac");
}

#[test]
fn synthetic_gls_hc0() {
    run_gls("synthetic_gls_hc0");
}

#[test]
fn synthetic_gls_hc2() {
    run_gls("synthetic_gls_hc2");
}

#[test]
fn synthetic_gls_hac() {
    run_gls("synthetic_gls_hac");
}

#[test]
fn nonrobust_roundtrip_restores_classical_results() {
    let f = load("synthetic_ols");
    let model = Ols::new(vector(&f, "y"), matrix(&f, "x")).unwrap();
    let back = model
        .fit_cov(CovType::Hc3)
        .unwrap()
        .get_robustcov_results(CovType::NonRobust, Some(true))
        .unwrap();
    check_fields(&back, &f, TOL);
}
