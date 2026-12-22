//! Parity tests for `statsmodels.stats.multitest.multipletests`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_multitest`.

use ferrometrics::stats::multitest::{MultiTestMethod, multipletests, multipletests_with_maxiter};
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
    /// `maxiter` of the two-stage methods; absent for the other methods.
    #[serde(default)]
    maxiter: Option<i64>,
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
            "{name}: method={} maxiter={:?} alpha={} is_sorted={} returnsorted={}",
            c.method, c.maxiter, c.alpha, c.is_sorted, c.returnsorted
        );
        let method: MultiTestMethod = c.method.parse().unwrap();
        let pvals = DVector::from_vec(c.pvals);
        // The fixtures of the two-stage methods name `maxiter`, the others do not (statsmodels'
        // default is 1, which `multipletests` uses).
        let got = match c.maxiter {
            Some(k) => {
                multipletests_with_maxiter(&pvals, c.alpha, method, k, c.is_sorted, c.returnsorted)
            }
            None => multipletests(&pvals, c.alpha, method, c.is_sorted, c.returnsorted),
        }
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

// The methods of #63 (fdr_tsbh and fdr_tsbky for several `maxiter`, fdr_gbs) on the same vectors.

#[test]
fn two_stage_and_gbs_on_the_vectors() {
    for name in [
        "small",
        "ties",
        "zero_one",
        "all_ones",
        "all_zeros",
        "single",
        "single_zero",
        "single_one",
        "two",
        "all_reject",
        "none_reject",
        "boundary",
        "boundary_shuffled",
        "mixed30",
        "uniform12",
        "n200",
        "n400",
    ] {
        run(&format!("stats_multitest_{name}_fdr2"));
    }
}

/// Vectors on which the second stage iterates up to 9 times, ending with some hypotheses not
/// rejected or with all of them rejected (the level of the last stage is infinite and the
/// corrected p-values are 0), `maxiter` 0, 1, 2, 3, 5, -1, -2 and 100.
#[test]
fn two_stage_iterations() {
    for name in [
        "bh_some_left",
        "bh_all_rejected",
        "bky_some_left",
        "bky_all_rejected",
    ] {
        run(&format!("stats_multitest_chain_{name}_fdr2"));
    }
}

#[test]
fn two_stage_and_gbs_aliases() {
    run("stats_multitest_aliases_fdr2");
}
