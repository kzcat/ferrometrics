//! OLS on exactly rank-deficient designs against statsmodels' pinv solution.
//! Fixtures: `uv run tools/gen_fixtures.py regression_rank_deficient`.
//!
//! The identical-rows case failed before src/linalg.rs: nalgebra's plain SVD
//! returned wrong singular values, so params were off by about 11%.

use ferrometrics::regression::Ols;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    params: Vec<f64>,
    bse: Vec<f64>,
    fittedvalues: Vec<f64>,
    ssr: f64,
    llf: f64,
    df_resid: f64,
}

/// Project default. The minimum-norm solution is unique, so no looser bound is needed.
const TOL: f64 = 1e-7;

fn close(name: &str, got: f64, want: f64) {
    let scale = want.abs().max(1e-12);
    assert!(
        (got - want).abs() <= TOL * scale,
        "{name}: got {got}, want {want}"
    );
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let x = DMatrix::from_row_iterator(f.x.len(), f.x[0].len(), f.x.into_iter().flatten());
    let res = Ols::new(DVector::from_vec(f.y), x).unwrap().fit().unwrap();
    for (i, (g, w)) in res.params.iter().zip(&f.params).enumerate() {
        close(&format!("{name} params[{i}]"), *g, *w);
    }
    for (i, (g, w)) in res.bse.iter().zip(&f.bse).enumerate() {
        close(&format!("{name} bse[{i}]"), *g, *w);
    }
    for (i, (g, w)) in res.fittedvalues.iter().zip(&f.fittedvalues).enumerate() {
        close(&format!("{name} fittedvalues[{i}]"), *g, *w);
    }
    close(&format!("{name} ssr"), res.ssr, f.ssr);
    close(&format!("{name} llf"), res.llf, f.llf);
    close(&format!("{name} df_resid"), res.df_resid, f.df_resid);
}

#[test]
fn identical_rows() {
    run("ols_rankdef_identical_rows");
}

#[test]
fn constant_twice() {
    run("ols_rankdef_const_twice");
}

#[test]
fn linear_combination() {
    run("ols_rankdef_linear_combination");
}
