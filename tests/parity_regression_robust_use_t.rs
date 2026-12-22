//! `use_t` of robust covariance results, by entry point (issue #50).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py regression_robust_use_t`.
//!
//! statsmodels' `get_robustcov_results(cov_type)` inherits `use_t` from the fitted results
//! (true for a plain fit), while `fit(cov_type=...)` uses the normal distribution.

mod parity_regression_common;

use ferrometrics::regression::{CovType, Gls, Ols, RegressionResults, Wls};
use parity_regression_common::*;
use serde_json::Value;

fn parse_cov(name: &str, f: &Value) -> CovType {
    match name {
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => CovType::Hac {
            maxlags: f["maxlags"].as_u64().unwrap() as usize,
            use_correction: f["use_correction"].as_bool().unwrap_or(false),
        },
        other => panic!("unknown cov_type {other}"),
    }
}

/// Compare `use_t`, `params`, `bse`, `pvalues` and the 95% confidence interval.
fn check(label: &str, res: &RegressionResults, want: &Value) {
    assert_eq!(
        res.use_t,
        want["use_t"].as_bool().unwrap(),
        "{label}: use_t"
    );
    check_vec(
        &format!("{label} params"),
        &res.params,
        &floats(&want["params"]),
        TOL,
    );
    check_vec(
        &format!("{label} bse"),
        &res.bse,
        &floats(&want["bse"]),
        TOL,
    );
    check_vec(
        &format!("{label} pvalues"),
        &res.pvalues,
        &floats(&want["pvalues"]),
        TOL,
    );
    let (lo, hi) = res.conf_int(0.05).unwrap();
    check_vec(
        &format!("{label} ci lower"),
        &lo,
        &floats(&want["conf_int_lower"]),
        TOL,
    );
    check_vec(
        &format!("{label} ci upper"),
        &hi,
        &floats(&want["conf_int_upper"]),
        TOL,
    );
    // The robust F test does not depend on use_t.
    assert_close(
        &format!("{label} fvalue"),
        res.fvalue,
        want["fvalue"].as_f64().unwrap(),
        TOL,
    );
    assert_close(
        &format!("{label} f_pvalue"),
        res.f_pvalue,
        want["f_pvalue"].as_f64().unwrap(),
        TOL,
    );
}

/// The two entry points of one fitted model.
struct Fits {
    plain: RegressionResults,
    /// `fit_cov(cov)`, the counterpart of `fit(cov_type=...)`.
    fit_cov: RegressionResults,
}

fn fits(f: &Value, cov: CovType) -> Fits {
    let (y, x) = (vector(f, "y"), matrix(f, "x"));
    match f["model"].as_str().unwrap() {
        "ols" => {
            let m = Ols::new(y, x).unwrap();
            Fits {
                plain: m.fit().unwrap(),
                fit_cov: m.fit_cov(cov).unwrap(),
            }
        }
        "wls" => {
            let m = Wls::new(y, x, vector(f, "weights")).unwrap();
            Fits {
                plain: m.fit().unwrap(),
                fit_cov: m.fit_cov(cov).unwrap(),
            }
        }
        "gls" => {
            let m = Gls::new(y, x, matrix(f, "sigma")).unwrap();
            Fits {
                plain: m.fit().unwrap(),
                fit_cov: m.fit_cov(cov).unwrap(),
            }
        }
        k => panic!("unknown model {k}"),
    }
}

fn run(name: &str) {
    let f = load(name);
    let cov = parse_cov(f["cov_type"].as_str().unwrap(), &f);
    let chain = parse_cov(f["chain_cov_type"].as_str().unwrap(), &f);
    let Fits { plain, fit_cov } = fits(&f, cov);

    // get_robustcov_results on a plain fit: use_t is inherited, with or without an override.
    let r = plain.get_robustcov_results(cov, None).unwrap();
    check("get_robustcov_results(None)", &r, &f["robustcov_default"]);
    let r = plain.get_robustcov_results(cov, Some(false)).unwrap();
    check(
        "get_robustcov_results(false)",
        &r,
        &f["robustcov_use_t_false"],
    );
    let r = plain.get_robustcov_results(cov, Some(true)).unwrap();
    check(
        "get_robustcov_results(true)",
        &r,
        &f["robustcov_use_t_true"],
    );

    // fit(cov_type=...): the normal distribution; use_t=True is get_robustcov_results(.., true).
    check("fit_cov", &fit_cov, &f["fit_default"]);
    check("fit use_t=True", &r, &f["fit_use_t_true"]);

    // get_robustcov_results on a result of fit(cov_type=...) inherits that result's use_t.
    let r = fit_cov.get_robustcov_results(chain, None).unwrap();
    check("chain from fit", &r, &f["chain_from_fit_default"]);
    let r = plain
        .get_robustcov_results(cov, Some(true))
        .unwrap()
        .get_robustcov_results(chain, None)
        .unwrap();
    check(
        "chain from fit use_t=True",
        &r,
        &f["chain_from_fit_use_t_true"],
    );
}

#[test]
fn issue_ols_hc1() {
    run("robust_use_t_issue_ols_hc1");
}

#[test]
fn ols_hc3() {
    run("robust_use_t_ols_hc3");
}

#[test]
fn ols_hac() {
    run("robust_use_t_ols_hac");
}

#[test]
fn wls_hc2() {
    run("robust_use_t_wls_hc2");
}

#[test]
fn gls_hc1() {
    run("robust_use_t_gls_hc1");
}
