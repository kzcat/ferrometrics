//! WLS and GLS parity with statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py regression_wls_gls`.

mod parity_regression_common;

use ferrometrics::regression::{Gls, Wls};
use parity_regression_common::*;

fn run_wls(name: &str, model_label: &str) {
    let f = load(name);
    let res = Wls::new(vector(&f, "y"), matrix(&f, "x"), vector(&f, "weights"))
        .unwrap()
        .fit()
        .unwrap();
    check_fields(&res, &f, TOL);
    check_summary(&res, &f, model_label);
}

fn run_gls(name: &str) {
    let f = load(name);
    let res = Gls::new(vector(&f, "y"), matrix(&f, "x"), matrix(&f, "sigma"))
        .unwrap()
        .fit()
        .unwrap();
    check_fields(&res, &f, TOL);
    check_summary(&res, &f, "GLS");
}

#[test]
fn longley_wls() {
    run_wls("longley_wls", "WLS");
}

#[test]
fn synthetic_wls() {
    run_wls("synthetic_wls", "WLS");
}

#[test]
fn synthetic_wls_noconst() {
    run_wls("synthetic_wls_noconst", "WLS");
}

#[test]
fn synthetic_gls_ar1() {
    run_gls("synthetic_gls_ar1");
}

#[test]
fn synthetic_gls_ar1_noconst() {
    run_gls("synthetic_gls_ar1_noconst");
}

#[test]
fn synthetic_gls_dense() {
    run_gls("synthetic_gls_dense");
}

#[test]
fn longley_gls_ar1() {
    run_gls("longley_gls_ar1");
}

#[test]
fn wls_with_unit_weights_equals_ols() {
    use ferrometrics::regression::Ols;
    let f = load("synthetic_ols");
    let (y, x) = (vector(&f, "y"), matrix(&f, "x"));
    let ols = Ols::new(y.clone(), x.clone()).unwrap().fit().unwrap();
    let w = nalgebra::DVector::from_element(y.len(), 1.0);
    let wls = Wls::new(y, x, w).unwrap().fit().unwrap();
    check_vec("params", &wls.params, ols.params.as_slice(), TOL);
    check_vec("bse", &wls.bse, ols.bse.as_slice(), TOL);
    assert_close("llf", wls.llf, ols.llf, TOL);
}

#[test]
fn invalid_inputs_are_rejected() {
    use nalgebra::{DMatrix, DVector};
    let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    let x = DMatrix::from_column_slice(3, 1, &[1.0, 1.0, 1.0]);
    assert!(
        Wls::new(
            y.clone(),
            x.clone(),
            DVector::from_vec(vec![1.0, -1.0, 1.0])
        )
        .is_err()
    );
    assert!(Wls::new(y.clone(), x.clone(), DVector::from_vec(vec![1.0, 1.0])).is_err());
    assert!(Gls::new(y.clone(), x.clone(), DMatrix::identity(2, 2)).is_err());
    let not_pd = DMatrix::from_row_slice(3, 3, &[1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(Gls::new(y, x, not_pd).unwrap().fit().is_err());
}

#[test]
fn ols_summary_matches_fixture() {
    use ferrometrics::regression::Ols;
    for name in ["longley_ols", "synthetic_ols", "synthetic_ols_noconst"] {
        let f = load(name);
        let res = Ols::new(vector(&f, "y"), matrix(&f, "x"))
            .unwrap()
            .fit()
            .unwrap();
        check_summary(&res, &f, "OLS");
    }
}
