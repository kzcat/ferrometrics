//! Regression test for issues #45 and #18, found by the differential harness
//! (`tools/differential`): on series whose likelihood has a maximum near the stationarity or
//! invertibility boundary, `fit()` ended at a worse point than statsmodels' fit (ARIMA (0,2,2),
//! llf -102.36 against -99.01) or ran to the boundary where the AR and MA factors cancel and
//! returned an error there (SARIMAX (2,0,2)x(1,1,0,12)). The optimizer now uses the line search
//! of scipy's L-BFGS-B (src/tsa/optimize.rs).
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_sarimax_boundary`.
//!
//! Parameters are not compared: both maxima sit on a flat ridge at the boundary (an MA root on or
//! within 0.3% of the unit circle), where statsmodels' own two fits (default and tight) end at
//! different points, 21 and 3.4 log-likelihood units apart.

use ferrometrics::tsa::{Arima, Sarimax, Trend};
use serde::Deserialize;

/// Our log-likelihood may be below the better of statsmodels' two fits by this much (relative to
/// its absolute value), the same bound as `E2E_LLF` in tests/parity_tsa_arima.rs: the stopping
/// error of statsmodels' default fit.
const E2E_LLF: f64 = 1e-6;

#[derive(Deserialize)]
struct Case {
    draw: String,
    class: String,
    /// `null` is a missing value.
    x: Vec<Option<f64>>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Option<String>,
    concentrate_scale: bool,
    /// The harness's draw. It applies to SARIMAX only: statsmodels' `ARIMA` was built with its
    /// defaults (stationarity and invertibility enforced), as is ferrometrics' `Arima`.
    enforce: bool,
    llf: f64,
    llf_tight: f64,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn trend(s: Option<&str>) -> Option<Trend> {
    s.map(|s| match s {
        "n" => Trend::N,
        "c" => Trend::C,
        "t" => Trend::T,
        "ct" => Trend::Ct,
        other => panic!("trend {other}"),
    })
}

fn model(c: &Case) -> Sarimax {
    let t = trend(c.trend.as_deref());
    let x: Vec<f64> = c.x.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    match c.class.as_str() {
        "ARIMA" => Arima::new(&x, c.order, c.seasonal_order, t)
            .unwrap()
            .concentrate_scale(c.concentrate_scale)
            .model()
            .clone(),
        "SARIMAX" => Sarimax::new(&x, c.order, c.seasonal_order, t.unwrap_or(Trend::N))
            .unwrap()
            .concentrate_scale(c.concentrate_scale)
            .enforce_stationarity(c.enforce)
            .enforce_invertibility(c.enforce),
        other => panic!("class {other}"),
    }
}

#[test]
fn fit_reaches_statsmodels_likelihood_near_the_boundary() {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_sarimax_boundary.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(f.cases.len(), 2);
    for c in &f.cases {
        let t = format!(
            "{} {} {:?}x{:?}",
            c.draw, c.class, c.order, c.seasonal_order
        );
        let r = model(c)
            .fit()
            .unwrap_or_else(|e| panic!("{t}: fit failed: {e}"));
        let best = c.llf.max(c.llf_tight);
        assert!(
            r.llf >= best - E2E_LLF * best.abs(),
            "{t}: llf {} below statsmodels {best}",
            r.llf
        );
        assert!(
            r.llf.is_finite()
                && r.bse.iter().all(|v| v.is_finite())
                && r.params.iter().all(|v| v.is_finite()),
            "{t}: non-finite results"
        );
    }
}
