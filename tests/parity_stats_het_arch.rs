//! Parity tests for `statsmodels.stats.diagnostic.het_arch`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_het_arch`.

use ferrometrics::stats::diagnostic::het_arch;
use nalgebra::DVector;
use serde_json::Value;

/// Relative tolerance (project default). The statistics are closed-form functions of
/// one auxiliary OLS fit on lags of the squared series.
const TOL: f64 = 1e-7;

fn close(label: &str, got: f64, want: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = TOL, epsilon = 1e-12),
        "{label}: got {got}, want {want}"
    );
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let resid = DVector::from_vec(
        f["resid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect(),
    );
    for c in f["calls"].as_array().unwrap() {
        let nlags = c["nlags"].as_u64().map(|v| v as usize);
        let ddof = c["ddof"].as_u64().unwrap() as usize;
        let got = het_arch(&resid, nlags, ddof).unwrap();
        let label = format!("{name} nlags={nlags:?} ddof={ddof}");
        for (field, g) in [
            ("lm", got.lm),
            ("lm_pvalue", got.lm_pvalue),
            ("fvalue", got.fvalue),
            ("f_pvalue", got.f_pvalue),
        ] {
            close(&format!("{label} {field}"), g, c[field].as_f64().unwrap());
        }
    }
}

#[test]
fn white_noise() {
    run("stats_het_arch_white_noise");
}

#[test]
fn arch2() {
    run("stats_het_arch_arch2");
}

#[test]
fn heavy_tails() {
    run("stats_het_arch_t3");
}

#[test]
fn short_series() {
    run("stats_het_arch_short");
    run("stats_het_arch_n10");
}

#[test]
fn ols_residuals_with_ddof() {
    run("stats_het_arch_ols_resid");
}

#[test]
fn scale_does_not_matter() {
    run("stats_het_arch_scaled");
    run("stats_het_arch_tiny");
}
