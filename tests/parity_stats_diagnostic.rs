//! Parity tests for `statsmodels.stats.diagnostic` (het_breuschpagan, het_white).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_diagnostic`.

use ferrometrics::stats::diagnostic::{HetTestResult, het_breuschpagan, het_white};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

/// Relative tolerance (project default). The statistics are closed-form functions
/// of an auxiliary OLS fit, but the Longley White-test design (squares and
/// cross-products of badly scaled columns) is ill-conditioned: the Rust and
/// statsmodels pinv results differ by about 3e-9 relative there, so 1e-7 is kept.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Want {
    lm: f64,
    lm_pvalue: f64,
    fvalue: f64,
    f_pvalue: f64,
}

#[derive(Deserialize)]
struct Fixture {
    resid: Vec<f64>,
    exog: Vec<Vec<f64>>,
    bp_robust: Want,
    bp_classic: Want,
    white: Want,
}

fn check(label: &str, got: HetTestResult, want: &Want) {
    for (n, g, w) in [
        ("lm", got.lm, want.lm),
        ("lm_pvalue", got.lm_pvalue, want.lm_pvalue),
        ("fvalue", got.fvalue, want.fvalue),
        ("f_pvalue", got.f_pvalue, want.f_pvalue),
    ] {
        assert!(
            approx::relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12),
            "{label}.{n}: got {g}, want {w}"
        );
    }
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (rows, cols) = (f.exog.len(), f.exog[0].len());
    let x = DMatrix::from_row_iterator(rows, cols, f.exog.into_iter().flatten());
    let resid = DVector::from_vec(f.resid);
    check(
        "bp_robust",
        het_breuschpagan(&resid, &x, true).unwrap(),
        &f.bp_robust,
    );
    check(
        "bp_classic",
        het_breuschpagan(&resid, &x, false).unwrap(),
        &f.bp_classic,
    );
    check("white", het_white(&resid, &x).unwrap(), &f.white);
}

#[test]
fn longley() {
    run("stats_het_longley");
}

#[test]
fn synthetic_heteroskedastic() {
    run("stats_het_synthetic");
}

#[test]
fn requires_constant() {
    let x = DMatrix::from_row_slice(4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0]);
    let r = DVector::from_vec(vec![0.1, -0.2, 0.3, -0.1]);
    assert!(het_breuschpagan(&r, &x, true).is_err());
    assert!(het_white(&r, &x).is_err());
}
