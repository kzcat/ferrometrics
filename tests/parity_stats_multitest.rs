//! Parity tests for `statsmodels.stats.multitest.multipletests`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_multitest`.

use ferrometrics::stats::multitest::{MultiTestMethod, multipletests};
use nalgebra::DVector;
use serde::Deserialize;

/// Relative tolerance: closed-form formulas, project default. `reject` is compared exactly.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Fixture {
    results: Vec<Call>,
}

#[derive(Deserialize)]
struct Call {
    pvals: Vec<f64>,
    method: String,
    alpha: f64,
    is_sorted: bool,
    returnsorted: bool,
    reject: Vec<bool>,
    pvals_corrected: Vec<f64>,
    alphac_sidak: f64,
    alphac_bonf: f64,
}

fn close(got: f64, want: f64) -> bool {
    approx::relative_eq!(got, want, max_relative = TOL, epsilon = 1e-12)
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(!f.results.is_empty());
    for c in f.results {
        let what = format!(
            "{name}: method={} alpha={} is_sorted={} returnsorted={}",
            c.method, c.alpha, c.is_sorted, c.returnsorted
        );
        let method: MultiTestMethod = c.method.parse().unwrap();
        let got = multipletests(
            &DVector::from_vec(c.pvals),
            c.alpha,
            method,
            c.is_sorted,
            c.returnsorted,
        )
        .unwrap();
        assert_eq!(got.reject, c.reject, "{what}: reject");
        assert_eq!(got.pvals_corrected.len(), c.pvals_corrected.len(), "{what}");
        for (i, (g, w)) in got
            .pvals_corrected
            .iter()
            .zip(&c.pvals_corrected)
            .enumerate()
        {
            assert!(
                close(*g, *w),
                "{what}: pvals_corrected[{i}] got {g}, want {w}"
            );
        }
        assert!(
            close(got.alphac_sidak, c.alphac_sidak),
            "{what}: alphac_sidak"
        );
        assert!(close(got.alphac_bonf, c.alphac_bonf), "{what}: alphac_bonf");
    }
}

#[test]
fn small() {
    run("stats_multitest_small");
}

#[test]
fn ties() {
    run("stats_multitest_ties");
}

#[test]
fn zero_and_one() {
    run("stats_multitest_zero_one");
    run("stats_multitest_all_ones");
    run("stats_multitest_all_zeros");
}

#[test]
fn single_value() {
    run("stats_multitest_single");
    run("stats_multitest_single_zero");
    run("stats_multitest_single_one");
    run("stats_multitest_two");
}

#[test]
fn all_or_none_rejected() {
    run("stats_multitest_all_reject");
    run("stats_multitest_none_reject");
}

#[test]
fn p_values_on_the_thresholds() {
    run("stats_multitest_boundary");
    run("stats_multitest_boundary_shuffled");
}

#[test]
fn random_vectors() {
    run("stats_multitest_mixed30");
    run("stats_multitest_uniform12");
}

#[test]
fn large_vectors() {
    run("stats_multitest_n200");
    run("stats_multitest_n400");
}

#[test]
fn method_aliases() {
    run("stats_multitest_aliases");
}
