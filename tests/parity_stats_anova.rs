//! Parity tests for `statsmodels.stats.anova.anova_lm` (type I and II).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_anova`.

use ferrometrics::stats::anova::{AnovaTable, AnovaTerm, AnovaType, anova_lm};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

/// Relative tolerance: sums of squares come from differences of residual sums
/// of squares of nested OLS fits (statsmodels uses QR effects or F-tests), so
/// cancellation costs a few digits; agreement is still far inside 1e-7.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Term {
    name: String,
    columns: Vec<usize>,
    factors: Vec<String>,
}

#[derive(Deserialize)]
struct Row {
    name: String,
    df: f64,
    sum_sq: f64,
    f: Option<f64>,
    pvalue: Option<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    terms: Vec<Term>,
    typ1: Vec<Row>,
    typ2: Vec<Row>,
}

fn close(label: &str, g: f64, w: f64) {
    assert!(
        approx::relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12),
        "{label}: got {g}, want {w}"
    );
}

fn check(typ: &str, got: &AnovaTable, want: &[Row]) {
    assert_eq!(got.rows.len(), want.len(), "{typ}: row count");
    for (g, w) in got.rows.iter().zip(want) {
        assert_eq!(g.name, w.name);
        let tag = format!("{typ} {}", w.name);
        close(&format!("{tag} df"), g.df, w.df);
        close(&format!("{tag} sum_sq"), g.sum_sq, w.sum_sq);
        match (w.f, w.pvalue) {
            (Some(f), Some(p)) => {
                close(&format!("{tag} F"), g.f_value, f);
                close(&format!("{tag} p"), g.pvalue, p);
            }
            _ => assert!(
                g.f_value.is_nan() && g.pvalue.is_nan(),
                "{tag}: expected NaN"
            ),
        }
    }
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (rows, cols) = (f.x.len(), f.x[0].len());
    let x = DMatrix::from_row_iterator(rows, cols, f.x.into_iter().flatten());
    let y = DVector::from_vec(f.y);
    let terms: Vec<AnovaTerm> = f
        .terms
        .into_iter()
        .map(|t| AnovaTerm {
            name: t.name,
            columns: t.columns,
            factors: t.factors,
        })
        .collect();
    check(
        "typ1",
        &anova_lm(&y, &x, &terms, AnovaType::I).unwrap(),
        &f.typ1,
    );
    check(
        "typ2",
        &anova_lm(&y, &x, &terms, AnovaType::II).unwrap(),
        &f.typ2,
    );
}

#[test]
fn additive_with_covariate() {
    run("stats_anova_additive");
}

#[test]
fn interaction_with_covariate() {
    run("stats_anova_interaction");
}

#[test]
fn unbalanced_two_way() {
    run("stats_anova_unbalanced");
}
