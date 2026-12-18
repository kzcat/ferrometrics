//! Regression test for a bug found by the differential harness (`tools/differential`):
//! `adfuller` with `autolag = t-stat` failed when a candidate lag fitted the data exactly.
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_adf`. Tolerance: the project default 1e-7
//! (closed-form regressions on 8 observations).

use ferrometrics::tsa::{AdfRegression, AutoLag, adfuller};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    regression: String,
    maxlag: Option<usize>,
    adfstat: f64,
    pvalue: f64,
    usedlag: usize,
    nobs: usize,
    crit: [f64; 3],
    icbest: f64,
}

#[derive(Deserialize)]
struct Fixture {
    x: Vec<f64>,
    cases: Vec<Case>,
}

fn close(name: &str, got: f64, want: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = 1e-7, epsilon = 1e-12),
        "{name}: got {got}, want {want}"
    );
}

#[test]
fn tstat_autolag_skips_candidates_that_fit_exactly() {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_adfuller_tstat_saturated.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for c in &f.cases {
        let reg = match c.regression.as_str() {
            "n" => AdfRegression::N,
            "c" => AdfRegression::C,
            other => panic!("regression {other}"),
        };
        let tag = format!("regression {}", c.regression);
        let r = adfuller(&f.x, c.maxlag, reg, Some(AutoLag::TStat)).unwrap();
        assert_eq!(r.usedlag, c.usedlag, "{tag}: usedlag");
        assert_eq!(r.nobs, c.nobs, "{tag}: nobs");
        close(&format!("{tag} adfstat"), r.adfstat, c.adfstat);
        close(&format!("{tag} pvalue"), r.pvalue, c.pvalue);
        close(&format!("{tag} icbest"), r.icbest.unwrap(), c.icbest);
        for (i, (g, w)) in r.critical_values.iter().zip(&c.crit).enumerate() {
            close(&format!("{tag} crit[{i}]"), *g, *w);
        }
    }
}
