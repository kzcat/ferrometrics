//! Parity tests for `statsmodels.stats.stattools`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_stattools`.

use ferrometrics::stats::stattools::{durbin_watson, jarque_bera, omni_normtest};
use nalgebra::DVector;
use serde::Deserialize;

/// Relative tolerance: closed-form moment formulas, project default.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Fixture {
    x: Vec<f64>,
    durbin_watson: f64,
    jb: f64,
    jb_pvalue: f64,
    skew: f64,
    kurtosis: f64,
    omni: f64,
    omni_pvalue: f64,
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let x = DVector::from_vec(f.x);
    let jb = jarque_bera(&x).unwrap();
    let (omni, omni_p) = omni_normtest(&x).unwrap();
    for (n, g, w) in [
        ("durbin_watson", durbin_watson(&x).unwrap(), f.durbin_watson),
        ("jb", jb.jb, f.jb),
        ("jb_pvalue", jb.pvalue, f.jb_pvalue),
        ("skew", jb.skew, f.skew),
        ("kurtosis", jb.kurtosis, f.kurtosis),
        ("omni", omni, f.omni),
        ("omni_pvalue", omni_p, f.omni_pvalue),
    ] {
        assert!(
            approx::relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12),
            "{name}.{n}: got {g}, want {w}"
        );
    }
}

#[test]
fn normal() {
    run("stats_stattools_normal");
}

#[test]
fn skewed() {
    run("stats_stattools_skewed");
}

#[test]
fn heavy_tails() {
    run("stats_stattools_heavy_tails");
}

#[test]
fn autocorrelated() {
    run("stats_stattools_autocorr");
}

#[test]
fn small_sample() {
    run("stats_stattools_small");
}

#[test]
fn omni_needs_eight_observations() {
    let x = DVector::from_vec(vec![1.0, 2.0, 4.0, 3.0, 5.0, 9.0, 2.0]);
    let (s, p) = omni_normtest(&x).unwrap();
    assert!(s.is_nan() && p.is_nan());
}
