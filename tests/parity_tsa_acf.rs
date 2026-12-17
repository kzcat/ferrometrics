//! Parity tests for `acf` and `pacf` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_acf`.

use ferrometrics::tsa::{AcfOptions, PacfMethod, acf, pacf};
use serde::Deserialize;

/// Relative tolerance. These are closed-form or least-squares computations,
/// so only floating-point summation order (FFT vs direct sums, SVD vs QR)
/// separates us from statsmodels.
const TOL: f64 = 1e-7;
/// Absolute floor for values that are numerically zero.
const ABS: f64 = 1e-12;

const SERIES: &[&str] = &[
    "sunspots",
    "macro_logrgdp",
    "macro_infl",
    "ar2_seed42",
    "rw_short",
];

fn close(name: &str, got: f64, want: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = TOL, epsilon = ABS),
        "{name}: got {got}, want {want}"
    );
}

fn check_vec(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w);
    }
}

fn check_ci(name: &str, got: &[(f64, f64)], want: &[[f64; 2]]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}].lo"), g.0, w[0]);
        close(&format!("{name}[{i}].hi"), g.1, w[1]);
    }
}

fn load<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[derive(Deserialize)]
struct AcfCase {
    adjusted: bool,
    nlags: Option<usize>,
    alpha: Option<f64>,
    bartlett_confint: bool,
    acf: Vec<f64>,
    confint: Option<Vec<[f64; 2]>>,
}

#[derive(Deserialize)]
struct AcfFixture {
    x: Vec<f64>,
    cases: Vec<AcfCase>,
}

#[test]
fn acf_matches_statsmodels() {
    for s in SERIES {
        let f: AcfFixture = load(&format!("tsa_acf_{s}"));
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!("{s} case {i}");
            let opts = AcfOptions {
                adjusted: c.adjusted,
                nlags: c.nlags,
                alpha: c.alpha,
                bartlett_confint: c.bartlett_confint,
            };
            let r = acf(&f.x, &opts).unwrap();
            check_vec(&format!("{tag} acf"), &r.acf, &c.acf);
            match (&r.confint, &c.confint) {
                (Some(g), Some(w)) => check_ci(&format!("{tag} confint"), g, w),
                (None, None) => {}
                _ => panic!("{tag}: confint presence differs"),
            }
        }
    }
}

#[derive(Deserialize)]
struct PacfCase {
    method: String,
    nlags: Option<usize>,
    alpha: Option<f64>,
    pacf: Vec<f64>,
    confint: Option<Vec<[f64; 2]>>,
}

#[derive(Deserialize)]
struct PacfFixture {
    x: Vec<f64>,
    cases: Vec<PacfCase>,
}

fn method(name: &str) -> PacfMethod {
    match name {
        "default" => PacfMethod::default(),
        "ywadjusted" => PacfMethod::YwAdjusted,
        "ywm" => PacfMethod::YwMle,
        "ols" => PacfMethod::Ols,
        "ols-inefficient" => PacfMethod::OlsInefficient,
        "ols-adjusted" => PacfMethod::OlsAdjusted,
        other => panic!("unknown method {other}"),
    }
}

#[test]
fn pacf_matches_statsmodels() {
    for s in SERIES {
        let f: PacfFixture = load(&format!("tsa_pacf_{s}"));
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!("{s} case {i} ({}, nlags={:?})", c.method, c.nlags);
            let r = pacf(&f.x, c.nlags, method(&c.method), c.alpha).unwrap();
            check_vec(&format!("{tag} pacf"), &r.pacf, &c.pacf);
            match (&r.confint, &c.confint) {
                (Some(g), Some(w)) => check_ci(&format!("{tag} confint"), g, w),
                (None, None) => {}
                _ => panic!("{tag}: confint presence differs"),
            }
        }
    }
}

#[test]
fn pacf_rejects_too_many_lags() {
    let x: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
    assert!(pacf(&x, Some(11), PacfMethod::default(), None).is_err());
    assert!(pacf(&x, Some(10), PacfMethod::default(), None).is_ok());
}
