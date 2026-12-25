//! Shared by `parity_discrete_hypothesis.rs` and `parity_regression_hypothesis_options.rs`:
//! run the recorded `t_test`, `f_test` and `wald_test` calls (see
//! tools/fixtures/regression_hypothesis_options.py for the format) on a fitted model.
#![allow(dead_code)]

use ferrometrics::stats::contrast::{TTestResults, WaldDistribution, WaldOptions, WaldTestResults};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

use crate::parity_regression_common::*;

/// One of the results types, called through the same three methods.
pub trait Tests {
    fn t_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
        cov_p: Option<&DMatrix<f64>>,
    ) -> ferrometrics::Result<TTestResults>;
    fn f_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        cov_p: Option<&DMatrix<f64>>,
        invcov: Option<&DMatrix<f64>>,
    ) -> ferrometrics::Result<WaldTestResults>;
    fn wald_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
        options: &WaldOptions,
    ) -> ferrometrics::Result<WaldTestResults>;
}

macro_rules! impl_tests {
    ($ty:ty) => {
        impl Tests for $ty {
            fn t_test_with(
                &self,
                r: &DMatrix<f64>,
                q: Option<&DVector<f64>>,
                use_t: Option<bool>,
                cov_p: Option<&DMatrix<f64>>,
            ) -> ferrometrics::Result<TTestResults> {
                <$ty>::t_test_with(self, r, q, use_t, cov_p)
            }
            fn f_test_with(
                &self,
                r: &DMatrix<f64>,
                q: Option<&DVector<f64>>,
                cov_p: Option<&DMatrix<f64>>,
                invcov: Option<&DMatrix<f64>>,
            ) -> ferrometrics::Result<WaldTestResults> {
                <$ty>::f_test_with(self, r, q, cov_p, invcov)
            }
            fn wald_test_with(
                &self,
                r: &DMatrix<f64>,
                q: Option<&DVector<f64>>,
                use_f: Option<bool>,
                options: &WaldOptions,
            ) -> ferrometrics::Result<WaldTestResults> {
                <$ty>::wald_test_with(self, r, q, use_f, options)
            }
        }
    };
}

impl_tests!(ferrometrics::regression::RegressionResults);
impl_tests!(ferrometrics::genmod::GlmResults);
impl_tests!(ferrometrics::discrete::BinaryResults);

pub fn check_wald(name: &str, got: &WaldTestResults, t: &Value) {
    let dist = match t["dist"].as_str().unwrap() {
        "F" => WaldDistribution::F,
        _ => WaldDistribution::ChiSquared,
    };
    assert_eq!(got.distribution, dist, "{name}: distribution");
    assert_close(
        &format!("{name} statistic"),
        got.statistic,
        t["statistic"].as_f64().unwrap(),
        TOL,
    );
    assert_close(
        &format!("{name} pvalue"),
        got.pvalue,
        t["pvalue"].as_f64().unwrap(),
        TOL,
    );
    assert_eq!(got.df_num, t["df_num"].as_f64().unwrap(), "{name}: df_num");
    assert_eq!(got.df_denom, t["df_denom"].as_f64(), "{name}: df_denom");
}

pub fn check_t(name: &str, got: &TTestResults, t: &Value) {
    assert_eq!(
        got.use_t,
        t["use_t"].as_bool().unwrap(),
        "{name}: distribution"
    );
    for key in ["effect", "sd", "tvalue", "pvalue"] {
        let got_v = match key {
            "effect" => &got.effect,
            "sd" => &got.sd,
            "tvalue" => &got.tvalue,
            _ => &got.pvalue,
        };
        check_vec(&format!("{name} {key}"), got_v, &floats(&t[key]), TOL);
    }
    if let Some(df) = t["df_denom"].as_f64() {
        assert_eq!(got.df_denom, df, "{name}: df_denom");
    }
    for (alpha, want) in t["conf_int"].as_object().unwrap() {
        let (lo, hi) = got.conf_int(alpha.parse().unwrap()).unwrap();
        let want: Vec<Vec<f64>> = want.as_array().unwrap().iter().map(floats).collect();
        for (i, w) in want.iter().enumerate() {
            assert_close(&format!("{name} ci[{alpha}] lower[{i}]"), lo[i], w[0], TOL);
            assert_close(&format!("{name} ci[{alpha}] upper[{i}]"), hi[i], w[1], TOL);
        }
    }
}

/// Run every recorded test of the fixture `f` on `res` and return how many there were.
pub fn run_tests<M: Tests>(fixture: &str, res: &M, f: &Value) -> usize {
    let tests = f["tests"].as_array().unwrap();
    for (i, t) in tests.iter().enumerate() {
        let kind = t["kind"].as_str().unwrap();
        let name = format!("{fixture} test {i} ({kind})");
        let r = matrix(t, "r");
        let q = t["q"].is_array().then(|| vector(t, "q"));
        let cov_p = t["cov_p"].is_array().then(|| matrix(t, "cov_p"));
        let invcov = t["invcov"].is_array().then(|| matrix(t, "invcov"));
        let option = t["option"].as_bool();
        match kind {
            "t" => {
                let got = res
                    .t_test_with(&r, q.as_ref(), option, cov_p.as_ref())
                    .unwrap();
                check_t(&name, &got, t);
            }
            "f" => {
                let got = res
                    .f_test_with(&r, q.as_ref(), cov_p.as_ref(), invcov.as_ref())
                    .unwrap();
                check_wald(&name, &got, t);
            }
            _ => {
                let mut opts = WaldOptions::new();
                if let Some(c) = cov_p {
                    opts = opts.cov_p(c);
                }
                if let Some(c) = invcov {
                    opts = opts.invcov(c);
                }
                if let Some(d) = t["df_constraints"].as_u64() {
                    opts = opts.df_constraints(d as usize);
                }
                let got = res.wald_test_with(&r, q.as_ref(), option, &opts).unwrap();
                check_wald(&name, &got, t);
            }
        }
    }
    tests.len()
}
