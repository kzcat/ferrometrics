//! Implicit constant detection (`k_constant`) parity with statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py regression_implicit_const`.
//!
//! When no column is constant but a combination of columns is (a full dummy set),
//! statsmodels sets `k_constant=1`, so R-squared, adjusted R-squared, F and the
//! degrees of freedom are centered.

mod parity_regression_common;

use ferrometrics::regression::{CovType, Gls, Ols, RegressionResults, Wls};
use nalgebra::DVector;
use parity_regression_common::*;
use serde_json::Value;

/// Closed-form estimators (OLS, WLS, GLS, HC1), project default. Rank-deficient
/// designs (`two_constant_columns`, `zero_column_and_dummies`) use the pseudo-inverse
/// in both implementations and give the same minimum-norm solution.
const TOL_IC: f64 = 1e-7;

/// A JSON null stands for NaN (statsmodels returns NaN for the robust F test
/// when the constant is implicit).
fn opt(f: &Value, key: &str) -> f64 {
    f[key].as_f64().unwrap_or(f64::NAN)
}

fn same(name: &str, got: f64, want: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{name}: got {got}, want NaN");
    } else {
        assert_close(name, got, want, TOL_IC);
    }
}

/// Vector comparison where JSON null stands for NaN.
fn same_vec(name: &str, got: &DVector<f64>, f: &Value, key: &str) {
    let want = f[key].as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        same(&format!("{name}[{i}]"), *g, w.as_f64().unwrap_or(f64::NAN));
    }
}

fn check(res: &RegressionResults, f: &Value) {
    assert_eq!(res.k_constant as u64, f["k_constant"].as_u64().unwrap());
    same_vec("params", &res.params, f, "params");
    same_vec("bse", &res.bse, f, "bse");
    same_vec("pvalues", &res.pvalues, f, "pvalues");
    let (lo, hi) = res.conf_int(0.05).unwrap();
    same_vec("conf_int_lower", &lo, f, "conf_int_lower");
    same_vec("conf_int_upper", &hi, f, "conf_int_upper");
    for (n, g) in [
        ("rsquared", res.rsquared),
        ("rsquared_adj", res.rsquared_adj),
        ("fvalue", res.fvalue),
        ("f_pvalue", res.f_pvalue),
        ("llf", res.llf),
        ("aic", res.aic),
        ("bic", res.bic),
        ("ssr", res.ssr),
        ("scale", res.scale),
        ("df_model", res.df_model),
        ("df_resid", res.df_resid),
        ("nobs", res.nobs),
    ] {
        same(n, g, opt(f, n));
    }
}

fn run(name: &str) {
    let f = load(name);
    let (y, x) = (vector(&f, "y"), matrix(&f, "x"));
    let res = match f["kind"].as_str().unwrap() {
        "OLS" => Ols::new(y, x).unwrap().fit().unwrap(),
        "WLS" => Wls::new(y, x, vector(&f, "weights"))
            .unwrap()
            .fit()
            .unwrap(),
        "GLS" => Gls::new(y, x, matrix(&f, "sigma")).unwrap().fit().unwrap(),
        k => panic!("unknown kind {k}"),
    };
    let res = match f["cov_type"].as_str().unwrap() {
        "nonrobust" => res,
        "HC1" => res
            .get_robustcov_results(CovType::Hc1, Some(false))
            .unwrap(),
        c => panic!("unknown cov_type {c}"),
    };
    check(&res, &f);
}

#[test]
fn ols_full_dummies() {
    run("implicit_const_ols_dummies");
}

#[test]
fn ols_full_dummies_and_covariate() {
    run("implicit_const_ols_dummies_x");
}

#[test]
fn ols_two_factors() {
    run("implicit_const_ols_two_factors");
}

#[test]
fn wls_full_dummies() {
    run("implicit_const_wls");
}

#[test]
fn gls_full_dummies() {
    run("implicit_const_gls");
}

#[test]
fn robust_f_is_nan_with_implicit_constant() {
    run("implicit_const_ols_hc1");
}

#[test]
fn explicit_constant_with_full_dummies() {
    run("explicit_const_full_dummies");
}

#[test]
fn two_constant_columns() {
    run("two_constant_columns");
}

#[test]
fn zero_column_and_dummies() {
    run("zero_column_and_dummies");
}

#[test]
fn no_constant_of_any_kind() {
    run("no_constant_interactions");
}

#[test]
fn three_level_dummies() {
    run("implicit_const_three_levels");
}
