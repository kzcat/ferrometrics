//! Regression test for issue #104, found by the differential harness (`tools/differential`,
//! seed 20261225, arima index 213): ARIMA (2,0,2) with a linear trend on a nearly constant
//! series, whose likelihood rises towards a double AR unit root. `fit()` returned an error, or,
//! with the double-double filter of #94, a result at llf -103146 where statsmodels' default fit
//! stops at 482.74: one trial point of the line search, 2e-11 from the double root, had a
//! complex-step objective of +1195043 (the complex logarithm of a negative forecast error
//! variance is finite) and the optimizer moved there.
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_arima_double_unit_root`.
//!
//! Parameters are not compared: the likelihood has no interior maximum on this series.
//! statsmodels' default fit stops early (`converged` false) and its tight fit stops at another
//! point; ferrometrics' fit climbs past both towards the boundary, where the AR and MA factors
//! approach `(1 - L)^2` (a 100-digit Kalman filter confirms the log-likelihood along its path,
//! tools/differential/findings/README.md (d)).

use ferrometrics::tsa::{Arima, Trend};
use serde::Deserialize;

/// Strict layer, as in tests/parity_tsa_arima.rs: same likelihood, same parameters.
const TOL: f64 = 1e-7;
/// Our log-likelihood may be below the better of statsmodels' two fits by this much (relative),
/// as `E2E_LLF` in tests/parity_tsa_diff_sarimax_boundary.rs.
const E2E_LLF: f64 = 1e-6;

#[derive(Deserialize)]
struct Fixture {
    draw: String,
    x: Vec<f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: String,
    params: Vec<f64>,
    llf: f64,
    loglike_at_params: f64,
    llf_tight: f64,
}

fn fixture() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_arima_double_unit_root.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(path).unwrap();
    let mut f: Fixture = serde_json::from_str(&text).unwrap();
    f.x = exact_x(&text);
    f
}

/// The series, parsed with `str::parse`. serde_json (without its `float_roundtrip` feature)
/// can round a decimal to a neighbouring double, and the path of this fit depends on the last
/// bit of the data: from serde_json's doubles the fit without the fix ended at 497.5 instead of
/// running away.
fn exact_x(text: &str) -> Vec<f64> {
    let start = text.find("\"x\": [").expect("x in the fixture") + "\"x\": [".len();
    let end = start + text[start..].find(']').unwrap();
    text[start..end]
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect()
}

fn model(f: &Fixture) -> Arima {
    assert_eq!(f.trend, "t");
    Arima::new(&f.x, f.order, f.seasonal_order, Some(Trend::T)).unwrap()
}

#[test]
fn loglike_at_statsmodels_parameters_matches() {
    let f = fixture();
    let llf = model(&f).model().loglike(&f.params).unwrap();
    let err = ((llf - f.loglike_at_params) / f.loglike_at_params).abs();
    assert!(
        err < TOL,
        "{}: llf {llf} against {} ({err:e})",
        f.draw,
        f.loglike_at_params
    );
}

#[test]
fn fit_does_not_run_away_to_a_double_unit_root() {
    let f = fixture();
    let r = model(&f)
        .fit()
        .unwrap_or_else(|e| panic!("{}: fit failed: {e}", f.draw));
    let best = f.llf.max(f.llf_tight);
    assert!(
        r.llf.is_finite() && r.llf >= best - E2E_LLF * best.abs(),
        "{}: llf {} below statsmodels {best}",
        f.draw,
        r.llf
    );
    // The fit ends at the boundary, not at a point where the trend absorbed the level
    // (-3.62 before the fix; statsmodels 0.0034).
    assert!(r.params[0].abs() < 0.1, "trend coefficient {}", r.params[0]);
}
