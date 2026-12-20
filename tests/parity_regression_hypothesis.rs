//! `t_test`, `f_test` and `wald_test` (matrix form) parity with statsmodels 0.14.6 on OLS,
//! WLS and GLM results. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py regression_hypothesis`.
//!
//! The tests are closed-form functions of `params` and `cov_params`, so the project
//! default of relative 1e-7 applies to OLS, WLS and GLM alike (the GLM fits agree with
//! statsmodels to 1e-8, see `parity_genmod_glm.rs`).

mod parity_regression_common;

use ferrometrics::genmod::{self, Family, FitOptions, Glm};
use ferrometrics::regression::{CovType, Ols, RegressionResults, Wls};
use ferrometrics::stats::contrast::{TTestResults, WaldDistribution, WaldTestResults};
use nalgebra::{DMatrix, DVector};
use parity_regression_common::*;
use serde_json::Value;

/// A fitted model whose three tests are called through one interface.
enum Fitted {
    Reg(RegressionResults),
    Glm(genmod::GlmResults),
}

impl Fitted {
    fn t_test(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
    ) -> TTestResults {
        match self {
            Fitted::Reg(m) => m.t_test(r, q, use_t),
            Fitted::Glm(m) => m.t_test(r, q, use_t),
        }
        .unwrap()
    }

    fn f_test(&self, r: &DMatrix<f64>, q: Option<&DVector<f64>>) -> WaldTestResults {
        match self {
            Fitted::Reg(m) => m.f_test(r, q),
            Fitted::Glm(m) => m.f_test(r, q),
        }
        .unwrap()
    }

    fn wald_test(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
    ) -> WaldTestResults {
        match self {
            Fitted::Reg(m) => m.wald_test(r, q, use_f),
            Fitted::Glm(m) => m.wald_test(r, q, use_f),
        }
        .unwrap()
    }
}

fn cov_type(f: &Value) -> CovType {
    match f["cov_type"].as_str().unwrap() {
        "nonrobust" => CovType::NonRobust,
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => CovType::Hac {
            maxlags: f["maxlags"].as_u64().unwrap() as usize,
            use_correction: f["use_correction"].as_bool().unwrap(),
        },
        other => panic!("unknown cov_type {other}"),
    }
}

fn glm_cov_type(f: &Value) -> genmod::CovType {
    match f["cov_type"].as_str().unwrap() {
        "nonrobust" => genmod::CovType::NonRobust,
        "HC0" => genmod::CovType::Hc0,
        "HC1" => genmod::CovType::Hc1,
        other => panic!("unknown GLM cov_type {other}"),
    }
}

fn fit(f: &Value) -> Fitted {
    let (y, x) = (vector(f, "y"), matrix(f, "x"));
    match f["model"].as_str().unwrap() {
        "ols" => {
            let model = Ols::new(y, x).unwrap();
            let fit_use_t = f.get("fit_use_t").and_then(Value::as_bool);
            let res = if fit_use_t.is_some() {
                model
                    .fit()
                    .unwrap()
                    .get_robustcov_results(cov_type(f), fit_use_t)
                    .unwrap()
            } else {
                model.fit_cov(cov_type(f)).unwrap()
            };
            Fitted::Reg(res)
        }
        "wls" => Fitted::Reg(
            Wls::new(y, x, vector(f, "weights"))
                .unwrap()
                .fit_cov(cov_type(f))
                .unwrap(),
        ),
        "glm" => {
            let family = match f["family"].as_str().unwrap() {
                "poisson" => Family::Poisson,
                "binomial" => Family::Binomial,
                "gaussian" => Family::Gaussian,
                other => panic!("unknown family {other}"),
            };
            let opts = FitOptions::new().cov_type(glm_cov_type(f));
            Fitted::Glm(Glm::new(y, x, family).unwrap().fit_with(&opts).unwrap())
        }
        other => panic!("unknown model {other}"),
    }
}

fn opt_bool(v: &Value) -> Option<bool> {
    v.as_bool()
}

fn check_wald(name: &str, got: &WaldTestResults, t: &Value) {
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

fn check_t(name: &str, got: &TTestResults, t: &Value) {
    assert_eq!(
        got.use_t,
        t["use_t"].as_bool().unwrap(),
        "{name}: distribution"
    );
    check_vec(
        &format!("{name} effect"),
        &got.effect,
        &floats(&t["effect"]),
        TOL,
    );
    check_vec(&format!("{name} sd"), &got.sd, &floats(&t["sd"]), TOL);
    check_vec(
        &format!("{name} tvalue"),
        &got.tvalue,
        &floats(&t["tvalue"]),
        TOL,
    );
    check_vec(
        &format!("{name} pvalue"),
        &got.pvalue,
        &floats(&t["pvalue"]),
        TOL,
    );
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

fn run(fixture: &str) {
    let f = load(fixture);
    let res = fit(&f);
    if let Fitted::Reg(r) = &res {
        assert_eq!(r.use_t, f["use_t"].as_bool().unwrap(), "{fixture}: use_t");
    }
    for (i, t) in f["tests"].as_array().unwrap().iter().enumerate() {
        let name = format!("{fixture} test {i} ({})", t["kind"].as_str().unwrap());
        let r = matrix(t, "r");
        let q = t["q"].is_array().then(|| vector(t, "q"));
        let q = q.as_ref();
        match t["kind"].as_str().unwrap() {
            "t" => check_t(&name, &res.t_test(&r, q, opt_bool(&t["option"])), t),
            "f" => check_wald(&name, &res.f_test(&r, q), t),
            _ => check_wald(&name, &res.wald_test(&r, q, opt_bool(&t["option"])), t),
        }
    }
}

#[test]
fn ols_nonrobust() {
    run("hyp_ols_nonrobust");
}

#[test]
fn ols_hc0() {
    run("hyp_ols_hc0");
}

#[test]
fn ols_hc1() {
    run("hyp_ols_hc1");
}

#[test]
fn ols_hc3() {
    run("hyp_ols_hc3");
}

#[test]
fn ols_hc1_use_t() {
    run("hyp_ols_hc1_use_t");
}

#[test]
fn ols_hac() {
    run("hyp_ols_hac");
}

#[test]
fn wls_nonrobust() {
    run("hyp_wls_nonrobust");
}

#[test]
fn wls_hc1() {
    run("hyp_wls_hc1");
}

/// The examples of the statsmodels docstrings on the Longley data (condition number 4.9e9).
#[test]
fn ols_longley() {
    run("hyp_ols_longley");
}

/// A singular covariance of the restrictions lowers the number of restrictions.
#[test]
fn ols_rank_deficient() {
    run("hyp_ols_rank_deficient");
}

#[test]
fn glm_poisson_nonrobust() {
    run("hyp_glm_poisson_nonrobust");
}

#[test]
fn glm_poisson_hc0() {
    run("hyp_glm_poisson_hc0");
}

#[test]
fn glm_poisson_hc1() {
    run("hyp_glm_poisson_hc1");
}

#[test]
fn glm_binomial_nonrobust() {
    run("hyp_glm_binomial_nonrobust");
}

#[test]
fn glm_binomial_hc0() {
    run("hyp_glm_binomial_hc0");
}

#[test]
fn glm_binomial_hc1() {
    run("hyp_glm_binomial_hc1");
}

#[test]
fn glm_gaussian_nonrobust() {
    run("hyp_glm_gaussian_nonrobust");
}

#[test]
fn glm_gaussian_hc0() {
    run("hyp_glm_gaussian_hc0");
}

#[test]
fn glm_gaussian_hc1() {
    run("hyp_glm_gaussian_hc1");
}
