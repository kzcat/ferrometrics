//! Invalid input to `wald_test_terms` and `t_test_pairwise` returns `Err`.

use ferrometrics::formula::{Column, DataFrame, logit, ols};
use ferrometrics::regression::{Ols, RegressionResults};
use ferrometrics::stats::contrast::{TTestPairwiseOptions, WaldTestTermsOptions};
use ferrometrics::tools::add_constant;
use nalgebra::{DMatrix, DVector};

fn frame() -> DataFrame {
    let n = 24;
    DataFrame::from_columns([
        (
            "y",
            Column::float((0..n).map(|i| (f64::from(i) * 0.37).sin() + f64::from(i % 3))),
        ),
        (
            "yb",
            Column::float((0..n).map(|i| f64::from(u8::from(i % 5 < 2 || i % 7 == 0)))),
        ),
        ("x", Column::float((0..n).map(|i| f64::from(i) * 0.1))),
        ("g", Column::categorical(["a", "b", "c"].repeat(8))),
        ("h", Column::categorical(["p", "q", "r", "s"].repeat(6))),
    ])
    .unwrap()
}

fn fitted() -> RegressionResults {
    ols("y ~ C(g) * x + C(h)", &frame()).unwrap().fit().unwrap()
}

#[test]
fn t_test_pairwise_rejects_names_that_are_not_categorical_main_effects() {
    let res = fitted();
    for term in [
        "C(nothere)", // not a term
        "",
        "c(g)",      // names are case-sensitive
        "C(g)[T.b]", // a column name, not a term name
        "x",         // numeric
        "C(g):x",    // interaction
        "Intercept",
    ] {
        assert!(res.t_test_pairwise(term).is_err(), "{term:?}");
    }
    assert!(res.t_test_pairwise("C(g)").is_ok());
    assert!(res.t_test_pairwise("C(h)").is_ok());
}

#[test]
fn t_test_pairwise_rejects_bad_options() {
    let res = fitted();
    for alpha in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        let opts = TTestPairwiseOptions::new().alpha(alpha);
        assert!(res.t_test_pairwise_with("C(g)", &opts).is_err(), "{alpha}");
    }
    for labels in [
        vec![],
        vec!["u".to_string(), "v".to_string()],
        vec!["u".into(); 4],
    ] {
        let opts = TTestPairwiseOptions::new().factor_labels(labels.clone());
        assert!(
            res.t_test_pairwise_with("C(g)", &opts).is_err(),
            "{labels:?}"
        );
    }
}

#[test]
fn t_test_pairwise_needs_a_formula_design() {
    let x = DMatrix::from_fn(10, 2, |i, j| ((i * (j + 2)) % 7) as f64);
    let y = DVector::from_fn(10, |i, _| (i as f64 * 0.7).cos());
    let res = Ols::new(y, add_constant(&x)).unwrap().fit().unwrap();
    assert!(res.design_info.is_none());
    assert!(res.t_test_pairwise("x1").is_err());
    assert!(res.t_test_pairwise("const").is_err());
    // wald_test_terms falls back to the parameter names, as statsmodels does.
    assert_eq!(res.wald_test_terms().unwrap().table.len(), 3);
}

#[test]
fn wald_test_terms_rejects_bad_options() {
    let res = fitted();
    let k = res.params.len();
    for opts in [
        WaldTestTermsOptions::new().combine_term("nothere"),
        WaldTestTermsOptions::new()
            .combine_term("C(g)")
            .combine_term("zzz"),
        WaldTestTermsOptions::new().extra_constraint("wide", DMatrix::identity(k + 1, k + 1)),
        WaldTestTermsOptions::new().extra_constraint("narrow", DMatrix::zeros(1, k - 1)),
        WaldTestTermsOptions::new().extra_constraint("empty", DMatrix::zeros(0, k)),
        WaldTestTermsOptions::new().extra_constraint("nan", DMatrix::from_element(1, k, f64::NAN)),
        WaldTestTermsOptions::new()
            .extra_constraint("inf", DMatrix::from_element(1, k, f64::INFINITY)),
    ] {
        assert!(res.wald_test_terms_with(&opts).is_err(), "{opts:?}");
    }
}

#[test]
fn a_design_that_does_not_match_the_parameters_is_an_error() {
    // The results have public fields: a design of another model is caught, not used.
    let mut res = fitted();
    let other = ols("y ~ C(g)", &frame()).unwrap().fit().unwrap();
    res.design_info = other.design_info.clone();
    assert!(res.wald_test_terms().is_err());
    assert!(res.t_test_pairwise("C(g)").is_err());

    let mut res = logit("yb ~ C(g) + x", &frame()).unwrap().fit().unwrap();
    res.design_info = fitted().design_info;
    assert!(res.wald_test_terms().is_err());
    assert!(res.t_test_pairwise("C(g)").is_err());

    // Same number of columns, other names.
    let mut res = fitted();
    res.exog_names[1] = "renamed".into();
    assert!(res.wald_test_terms().is_err());
    assert!(res.t_test_pairwise("C(g)").is_err());

    // Too few exog names for the array fallback.
    let mut res = fitted();
    res.design_info = None;
    res.exog_names.pop();
    assert!(res.wald_test_terms().is_err());
}
