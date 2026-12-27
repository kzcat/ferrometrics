//! Regression tests for linear-algebra bugs found by the differential harness
//! (`tools/differential`, `tests/differential.rs`). Fixtures:
//! `uv run tools/gen_fixtures.py regression_diff_linalg`; see that module for what failed.
//!
//! Tolerance: the project default 1e-7 (closed-form least squares, well-conditioned designs).

mod parity_regression_common;

use ferrometrics::regression::{CovType, Ols, Wls};
use nalgebra::DMatrix;
use parity_regression_common::*;

#[test]
fn wls_svd_is_accurate_on_a_moderately_conditioned_design() {
    let f = load("diff_wls_svd_accuracy");
    let res = Wls::new(vector(&f, "y"), matrix(&f, "x"), vector(&f, "weights"))
        .unwrap()
        .fit()
        .unwrap();
    check_fields(&res, &f, TOL);
}

#[test]
fn exactly_collinear_constant_columns_get_the_minimum_norm_solution() {
    let f = load("diff_ols_const_collinear");
    let res = Ols::new(vector(&f, "y"), matrix(&f, "x"))
        .unwrap()
        .fit()
        .unwrap();
    check_vec("params", &res.params, &floats(&f["params"]), TOL);
    check_vec("bse", &res.bse, &floats(&f["bse"]), TOL);
    check_vec(
        "fittedvalues",
        &res.fittedvalues,
        &floats(&f["fittedvalues"]),
        TOL,
    );
    assert_close("ssr", res.ssr, f["ssr"].as_f64().unwrap(), TOL);
    assert_close(
        "df_resid",
        res.df_resid,
        f["df_resid"].as_f64().unwrap(),
        TOL,
    );
}

fn robust_rank_deficient(name: &str, cov: CovType) {
    let f = load(name);
    let x: DMatrix<f64> = matrix(&f, "x");
    let res = Ols::new(vector(&f, "y"), x).unwrap().fit_cov(cov).unwrap();
    // The covariance of the slopes is singular: F uses its pseudo-inverse and its rank as the
    // number of restrictions, as statsmodels does.
    assert_close("fvalue", res.fvalue, f["fvalue"].as_f64().unwrap(), TOL);
    assert_close(
        "f_pvalue",
        res.f_pvalue,
        f["f_pvalue"].as_f64().unwrap(),
        TOL,
    );
    check_vec("bse", &res.bse, &floats(&f["bse"]), TOL);
}

#[test]
fn robust_f_test_on_a_rank_deficient_design_hc3() {
    robust_rank_deficient("diff_ols_hc3_rankdef", CovType::Hc3);
}

#[test]
fn robust_f_test_on_a_rank_deficient_design_hac() {
    robust_rank_deficient(
        "diff_ols_hac_rankdef",
        CovType::Hac {
            maxlags: 3,
            use_correction: true,
        },
    );
}

fn high_leverage(name: &str, cov: CovType) {
    let f = load(name);
    // 1 - h of about 2e-4 on a design of condition about 1e2: far above the rounding error of h
    // (about 1e-14), so HC2 and HC3 keep dividing by it.
    assert!(f["one_minus_h"].as_f64().unwrap() > 1e-4);
    let res = Ols::new(vector(&f, "y"), matrix(&f, "x"))
        .unwrap()
        .fit_cov(cov)
        .unwrap();
    check_fields(&res, &f, TOL);
    check_vec("bse", &res.bse, &floats(&f["bse"]), TOL);
}

#[test]
fn hc2_keeps_a_leverage_that_is_far_from_1_in_rounding() {
    high_leverage("diff_ols_hc2_high_leverage", CovType::Hc2);
}

#[test]
fn hc3_keeps_a_leverage_that_is_far_from_1_in_rounding() {
    high_leverage("diff_ols_hc3_high_leverage", CovType::Hc3);
}
