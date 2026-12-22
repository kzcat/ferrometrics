//! Regression test for issue #79, found by the differential harness (`tools/differential`):
//! `Sarimax::fit` returned "the log-likelihood is not finite" on a series that statsmodels
//! fits, because the doubling algorithm of the stationary initialization overflowed at a nearly
//! defective transition matrix (eigenvalues within 2e-7 of the unit circle, system condition
//! number 4e21). The Lyapunov equation is now solved in double-double arithmetic when doubling
//! does not converge.
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_sarimax_near_defective`.
//!
//! statsmodels' own numbers at this point are not a reference (see the fixture's docstring):
//! its bilinear solver is 12% off the exact solution, its log-likelihood is about 90 above the
//! value of an exactly initialized filter, and its forecast variances are negative. So the test
//! does not compare the log-likelihood, the residuals or the forecasts with statsmodels. It
//! asserts what is well defined: `fit()` returns a result, the numbers are finite, the forecast
//! variances are positive, the forecast means sit at the level of the series, and the fit
//! stays at the parameters where statsmodels' fit stopped (neither optimizer moves).
//!
//! Only `fit()` is tested, not `results_at` at statsmodels' parameters: `serde_json` reads
//! `-0.26171876209222233` one ulp away from the exact double, and at this point the
//! covariance of the first state (7.6e17) changes with the last bit of a parameter. At a
//! neighbouring bit pattern the real-arithmetic Kalman filter itself can lose all digits of
//! the forecast error variance at t = 4 (it subtracts numbers of size 1e18) and return the
//! error "the log-likelihood is not finite"; that is a limit of the filter, not of the
//! initialization, and is tracked in its own issue.

use ferrometrics::tsa::{Sarimax, Trend};
use serde::Deserialize;

/// `fit()` ends at statsmodels' parameters to the default relative tolerance (measured: 2e-12).
const PARAM_TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct Case {
    x: Vec<f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: String,
    sm_params: Vec<f64>,
    sm_converged: bool,
    sm_forecast_var: Vec<f64>,
    steps: usize,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn load() -> Case {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_sarimax_near_defective.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(f.cases.len(), 1);
    f.cases.into_iter().next().unwrap()
}

fn model(c: &Case) -> Sarimax {
    Sarimax::new(&c.x, c.order, c.seasonal_order, Trend::N).unwrap()
}

#[test]
fn fixture_is_the_documented_point() {
    let c = load();
    // statsmodels did not move from its start, and its forecast variances are unusable.
    assert_eq!(c.trend, "n", "the model below is built without a trend");
    assert!(!c.sm_converged);
    assert!(c.sm_forecast_var.iter().all(|v| *v < 0.0));
}

#[test]
fn fit_returns_finite_numbers_with_positive_forecast_variances() {
    let c = load();
    let r = model(&c)
        .fit()
        .expect("fit returned an error where statsmodels returns a result");
    assert!(r.llf.is_finite() && r.aic.is_finite() && r.bic.is_finite() && r.hqic.is_finite());
    assert!(r.llf_obs.iter().all(|v| v.is_finite()));
    assert!(r.resid.iter().all(|v| v.is_finite()));
    let fc = r.get_forecast(c.steps).unwrap();
    let mean = c.x.iter().sum::<f64>() / c.x.len() as f64;
    let sd = (c.x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c.x.len() as f64).sqrt();
    for i in 0..c.steps {
        assert!(
            fc.var_pred_mean[i].is_finite() && fc.var_pred_mean[i] > 0.0,
            "forecast var[{i}] = {}",
            fc.var_pred_mean[i]
        );
        assert!(
            (fc.predicted_mean[i] - mean).abs() < 5.0 * sd,
            "forecast mean[{i}] = {} for a series at {mean} (sd {sd})",
            fc.predicted_mean[i]
        );
    }
    // The complex-step scores of the covariance do not exist here (the fallback of the
    // initialization serves real evaluations only), so the covariance is NaN, as at a unit root.
    assert!(r.cov_params.iter().all(|v| v.is_nan()));
    assert!(r.bse.iter().all(|v| v.is_nan()));
    // The point is where statsmodels' fit stopped: neither optimizer leaves it.
    for (i, (a, b)) in r.params.iter().zip(&c.sm_params).enumerate() {
        let rel = (a - b).abs() / b.abs().max(1.0);
        assert!(
            rel < PARAM_TOL,
            "param {i}: {a} against {b} (relative {rel:e})"
        );
    }
}
