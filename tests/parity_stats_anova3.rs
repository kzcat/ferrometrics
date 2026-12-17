//! Parity tests for `anova_lm` type III and for robust (hc0-hc3) type II/III.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_anova_typ3`.
//!
//! Type III is built from Wald F tests on the design as given, so the Treatment
//! and Sum coded fixtures give different tables, as in statsmodels.

use ferrometrics::regression::CovType;
use ferrometrics::stats::anova::{AnovaTable, AnovaTerm, AnovaType, anova_lm, anova_lm_robust};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

/// Relative tolerance. Classical type III and the robust tables are closed-form
/// linear algebra on the same design as statsmodels, so they agree to about 1e-10;
/// 1e-7 is the project default. Type II robust uses an orthogonal complement from
/// QR (scipy there, nalgebra here); F is invariant to the choice of basis.
const TOL: f64 = 1e-7;

#[derive(Deserialize, Clone)]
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
    intercept: Option<Term>,
    typ3: Vec<Row>,
    typ2_hc0: Vec<Row>,
    typ2_hc1: Vec<Row>,
    typ2_hc2: Vec<Row>,
    typ2_hc3: Vec<Row>,
    typ3_hc0: Vec<Row>,
    typ3_hc1: Vec<Row>,
    typ3_hc2: Vec<Row>,
    typ3_hc3: Vec<Row>,
}

fn close(label: &str, g: f64, w: f64) {
    assert!(
        approx::relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12),
        "{label}: got {g}, want {w}"
    );
}

fn check(tag: &str, got: &AnovaTable, want: &[Row]) {
    assert_eq!(got.rows.len(), want.len(), "{tag}: row count");
    for (g, w) in got.rows.iter().zip(want) {
        assert_eq!(g.name, w.name, "{tag}: row name");
        let tag = format!("{tag} {}", w.name);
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

fn to_terms(ts: &[Term]) -> Vec<AnovaTerm> {
    ts.iter()
        .map(|t| AnovaTerm {
            name: t.name.clone(),
            columns: t.columns.clone(),
            factors: t.factors.clone(),
        })
        .collect()
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (rows, cols) = (f.x.len(), f.x[0].len());
    let x = DMatrix::from_row_iterator(rows, cols, f.x.iter().flatten().copied());
    let y = DVector::from_vec(f.y.clone());
    let terms = to_terms(&f.terms);
    // statsmodels' type III table starts with the Intercept term.
    let mut terms3 = terms.clone();
    if let Some(i) = &f.intercept {
        terms3.insert(0, to_terms(std::slice::from_ref(i)).remove(0));
    }

    check(
        "typ3",
        &anova_lm(&y, &x, &terms3, AnovaType::III).unwrap(),
        &f.typ3,
    );
    let robust = [
        (CovType::HC0, &f.typ2_hc0, &f.typ3_hc0),
        (CovType::HC1, &f.typ2_hc1, &f.typ3_hc1),
        (CovType::HC2, &f.typ2_hc2, &f.typ3_hc2),
        (CovType::HC3, &f.typ2_hc3, &f.typ3_hc3),
    ];
    for (hc, want2, want3) in robust {
        let tag = hc.name();
        check(
            &format!("typ2 {tag}"),
            &anova_lm_robust(&y, &x, &terms, AnovaType::II, Some(hc)).unwrap(),
            want2,
        );
        check(
            &format!("typ3 {tag}"),
            &anova_lm_robust(&y, &x, &terms3, AnovaType::III, Some(hc)).unwrap(),
            want3,
        );
    }
}

#[test]
fn treatment_additive() {
    run("stats_anova3_treatment_additive");
}

#[test]
fn treatment_interaction() {
    run("stats_anova3_treatment_interaction");
}

#[test]
fn sum_additive() {
    run("stats_anova3_sum_additive");
}

#[test]
fn sum_interaction() {
    run("stats_anova3_sum_interaction");
}

#[test]
fn sum_unbalanced() {
    run("stats_anova3_sum_unbalanced");
}

#[test]
fn robust_must_be_hc() {
    let x = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 5.0]);
    let y = DVector::from_vec(vec![1.0, 2.0, 2.5, 6.0]);
    let terms = [AnovaTerm::new("x", vec![1], &["x"])];
    let hac = CovType::Hac {
        maxlags: 1,
        use_correction: false,
    };
    assert!(anova_lm_robust(&y, &x, &terms, AnovaType::III, Some(hac)).is_err());
}
