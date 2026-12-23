//! Parity tests for `Sarimax` filtering at fixed parameters when the series
//! has an interior missing observation (issue #84), against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_sarimax_interior_gap`.
//!
//! statsmodels does not check for steady-state convergence at a period whose own
//! or previous observation is missing. The covariance after a missing step is not
//! on the observed recursion, so a small change over the next step must not be
//! mistaken for convergence, even when the innovation variance is tiny.

use ferrometrics::tsa::{Sarimax, Trend};
use serde::Deserialize;

/// Same likelihood at the same parameters, so only rounding differs.
const TOL: f64 = 1e-7;
/// Absolute floor for the log-likelihood, which is of order 1 to 100 here.
const ABS: f64 = 1e-10;
/// Absolute floor for forecast means and variances. Innovation variances go down to
/// 1e-12, so a floor like `ABS` would hide a wrong variance (1.64e-10 for 1e-10).
const ABS_SCALED: f64 = 1e-40;

#[derive(Deserialize)]
struct Case {
    name: String,
    endog: Vec<Option<f64>>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: String,
    params: Vec<f64>,
    llf: f64,
    loglikeobs: Vec<f64>,
    forecast_mean: Vec<f64>,
    forecast_var: Vec<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn close(name: &str, got: f64, want: f64, abs: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = TOL, epsilon = abs),
        "{name}: got {got}, want {want}"
    );
}

fn check_vec(name: &str, got: &[f64], want: &[f64], abs: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w, abs);
    }
}

#[test]
fn interior_missing_observations_match_statsmodels() {
    let path = format!(
        "{}/tests/fixtures/tsa_sarimax_interior_gap.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(!f.cases.is_empty());
    for c in &f.cases {
        let y: Vec<f64> = c.endog.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let trend = match c.trend.as_str() {
            "n" => Trend::N,
            "c" => Trend::C,
            other => panic!("unknown trend {other}"),
        };
        let m = Sarimax::new(&y, c.order, c.seasonal_order, trend).unwrap();
        let t = &c.name;
        check_vec(
            &format!("{t} loglikeobs"),
            &m.loglikeobs(&c.params).unwrap(),
            &c.loglikeobs,
            ABS,
        );
        let r = m.results_at(&c.params).unwrap();
        close(&format!("{t} llf"), r.llf, c.llf, ABS);
        let fc = r.get_forecast(c.forecast_var.len()).unwrap();
        check_vec(
            &format!("{t} forecast mean"),
            &fc.predicted_mean,
            &c.forecast_mean,
            ABS_SCALED,
        );
        check_vec(
            &format!("{t} forecast var"),
            &fc.var_pred_mean,
            &c.forecast_var,
            ABS_SCALED,
        );
    }
}
