//! Parity tests: compare against values produced by Python statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py`.

use approx::assert_relative_eq;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use statsmodels_rs::regression::Ols;

#[derive(Deserialize)]
struct Fixture {
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    params: Vec<f64>,
    bse: Vec<f64>,
    tvalues: Vec<f64>,
    pvalues: Vec<f64>,
    conf_int_lower: Vec<f64>,
    conf_int_upper: Vec<f64>,
    rsquared: f64,
    rsquared_adj: f64,
    fvalue: f64,
    f_pvalue: f64,
    llf: f64,
    aic: f64,
    bic: f64,
    ssr: f64,
    scale: f64,
    df_model: f64,
    df_resid: f64,
    nobs: f64,
}

const TOL: f64 = 1e-7;

fn check_vec(name: &str, got: &DVector<f64>, want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            approx::relative_eq!(*g, *w, max_relative = TOL, epsilon = 1e-12),
            "{name}[{i}]: got {g}, want {w}"
        );
    }
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = f.x.len();
    let cols = f.x[0].len();
    let x = DMatrix::from_row_iterator(rows, cols, f.x.into_iter().flatten());
    let res = Ols::new(DVector::from_vec(f.y), x).unwrap().fit().unwrap();

    check_vec("params", &res.params, &f.params);
    check_vec("bse", &res.bse, &f.bse);
    check_vec("tvalues", &res.tvalues, &f.tvalues);
    check_vec("pvalues", &res.pvalues, &f.pvalues);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    check_vec("conf_int_lower", &lo, &f.conf_int_lower);
    check_vec("conf_int_upper", &hi, &f.conf_int_upper);
    for (n, g, w) in [
        ("rsquared", res.rsquared, f.rsquared),
        ("rsquared_adj", res.rsquared_adj, f.rsquared_adj),
        ("fvalue", res.fvalue, f.fvalue),
        ("f_pvalue", res.f_pvalue, f.f_pvalue),
        ("llf", res.llf, f.llf),
        ("aic", res.aic, f.aic),
        ("bic", res.bic, f.bic),
        ("ssr", res.ssr, f.ssr),
        ("scale", res.scale, f.scale),
        ("df_model", res.df_model, f.df_model),
        ("df_resid", res.df_resid, f.df_resid),
        ("nobs", res.nobs, f.nobs),
    ] {
        assert_relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12);
        let _ = n;
    }
}

#[test]
fn longley() {
    run("longley_ols");
}

#[test]
fn synthetic_with_constant() {
    run("synthetic_ols");
}

#[test]
fn synthetic_without_constant() {
    run("synthetic_ols_noconst");
}
