//! `wald_test` and `f_test` when the covariance of the restrictions is zero (rank 0), against
//! statsmodels 0.14.6. Regenerate the fixture with
//! `uv run tools/gen_fixtures.py regression_hypothesis_zero_variance`.
//!
//! The chi-squared statistic is 0 with a NaN p-value; the F statistic is NaN (0 / 0). NaN is
//! stored as null in the fixture. Closed-form functions of `params`: relative 1e-7.

mod parity_regression_common;

use ferrometrics::regression::Ols;
use ferrometrics::stats::contrast::{WaldDistribution, WaldOptions};
use parity_regression_common::*;

fn same(name: &str, got: f64, want: &serde_json::Value) {
    match want.as_f64() {
        Some(w) => assert_close(name, got, w, TOL),
        None => assert!(got.is_nan(), "{name}: got {got}, want NaN"),
    }
}

#[test]
fn zero_variance_restrictions() {
    let f = load("hypzero_ols");
    let res = Ols::new(vector(&f, "y"), matrix(&f, "x"))
        .unwrap()
        .fit()
        .unwrap();
    let tests = f["tests"].as_array().unwrap();
    assert!(tests.len() > 10);
    for (i, t) in tests.iter().enumerate() {
        let kind = t["kind"].as_str().unwrap();
        let name = format!("hypzero test {i} ({kind})");
        let r = matrix(t, "r");
        let q = t["q"].is_array().then(|| vector(t, "q"));
        let cov_p = matrix(t, "cov_p");
        let got = if kind == "f" {
            res.f_test_with(&r, q.as_ref(), Some(&cov_p), None).unwrap()
        } else {
            let opts = WaldOptions::new().cov_p(cov_p);
            res.wald_test_with(&r, q.as_ref(), t["option"].as_bool(), &opts)
                .unwrap()
        };
        let dist = match t["dist"].as_str().unwrap() {
            "F" => WaldDistribution::F,
            _ => WaldDistribution::ChiSquared,
        };
        assert_eq!(got.distribution, dist, "{name}: distribution");
        same(&format!("{name} statistic"), got.statistic, &t["statistic"]);
        same(&format!("{name} pvalue"), got.pvalue, &t["pvalue"]);
        assert_eq!(got.df_num, t["df_num"].as_f64().unwrap(), "{name}: df_num");
        assert_eq!(got.df_denom, t["df_denom"].as_f64(), "{name}: df_denom");
    }
}
