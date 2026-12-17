//! Parity tests for `anova_lm(m1, m2, ...)`, the nested-model F tests.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_anova_models`.

use ferrometrics::regression::{Ols, Wls};
use ferrometrics::stats::anova::anova_lm_models;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

/// Relative tolerance: closed-form sums of squares, project default.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Model {
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct Table {
    df_resid: Vec<Option<f64>>,
    ssr: Vec<Option<f64>>,
    df_diff: Vec<Option<f64>>,
    ss_diff: Vec<Option<f64>>,
    #[serde(rename = "F")]
    f: Vec<Option<f64>>,
    #[serde(rename = "Pr(>F)")]
    p: Vec<Option<f64>>,
}

#[derive(Deserialize)]
struct Fixture {
    models: Vec<Model>,
    scale: Option<f64>,
    table: Table,
}

fn close(label: &str, got: f64, want: Option<f64>) {
    match want {
        None => assert!(got.is_nan(), "{label}: got {got}, want NaN"),
        Some(w) => assert!(
            approx::relative_eq!(got, w, max_relative = TOL, epsilon = 1e-12),
            "{label}: got {got}, want {w}"
        ),
    }
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let fits: Vec<_> = f
        .models
        .iter()
        .map(|m| {
            let (rows, cols) = (m.x.len(), m.x[0].len());
            let x = DMatrix::from_row_iterator(rows, cols, m.x.iter().flatten().copied());
            let y = DVector::from_vec(m.y.clone());
            match &m.weights {
                Some(w) => Wls::new(y, x, DVector::from_vec(w.clone()))
                    .unwrap()
                    .fit()
                    .unwrap(),
                None => Ols::new(y, x).unwrap().fit().unwrap(),
            }
        })
        .collect();
    let refs: Vec<_> = fits.iter().collect();
    let got = anova_lm_models(&refs, f.scale).unwrap();
    assert_eq!(got.rows.len(), f.table.ssr.len());
    for (i, r) in got.rows.iter().enumerate() {
        close(&format!("df_resid[{i}]"), r.df_resid, f.table.df_resid[i]);
        close(&format!("ssr[{i}]"), r.ssr, f.table.ssr[i]);
        close(&format!("df_diff[{i}]"), r.df_diff, f.table.df_diff[i]);
        close(&format!("ss_diff[{i}]"), r.ss_diff, f.table.ss_diff[i]);
        close(&format!("F[{i}]"), r.f_value, f.table.f[i]);
        close(&format!("Pr(>F)[{i}]"), r.pvalue, f.table.p[i]);
    }
}

#[test]
fn four_nested_models() {
    run("stats_anova_models_four");
}

#[test]
fn two_models() {
    run("stats_anova_models_two");
}

#[test]
fn explicit_scale() {
    run("stats_anova_models_scale");
}

#[test]
fn wls_models() {
    run("stats_anova_models_wls");
}

#[test]
fn empty_is_error() {
    assert!(anova_lm_models(&[], None).is_err());
}
