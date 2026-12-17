//! Parity tests for `statsmodels.stats.outliers_influence.variance_inflation_factor`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_outliers_influence`.

use ferrometrics::stats::outliers_influence::variance_inflation_factor;
use nalgebra::DMatrix;
use serde::Deserialize;

/// Relative tolerance. Longley is badly conditioned (VIFs up to ~1e3, and
/// 1/(1-R^2) amplifies rounding in R^2), but results still agree well inside 1e-7.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Fixture {
    x: Vec<Vec<f64>>,
    vif: Vec<f64>,
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (rows, cols) = (f.x.len(), f.x[0].len());
    let x = DMatrix::from_row_iterator(rows, cols, f.x.into_iter().flatten());
    for (i, w) in f.vif.iter().enumerate() {
        let g = variance_inflation_factor(&x, i).unwrap();
        assert!(
            approx::relative_eq!(g, *w, max_relative = TOL, epsilon = 1e-12),
            "{name}.vif[{i}]: got {g}, want {w}"
        );
    }
}

#[test]
fn longley() {
    run("stats_vif_longley");
}

#[test]
fn synthetic_without_constant() {
    run("stats_vif_synthetic_noconst");
}

#[test]
fn index_out_of_range() {
    let x = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]);
    assert!(variance_inflation_factor(&x, 2).is_err());
}
