//! Regression test for issue #69 (follow-up of #45), found by the differential harness
//! (`tools/differential`): `Sarimax::results_at` and `Sarimax::fit` returned an error where a lag
//! polynomial has a root on the unit circle, although the log-likelihood is finite there. The
//! complex-step scores of the OPG covariance move the roots past the circle, where the
//! stationary initialization is not defined. The results are now returned, with `NaN` for the
//! covariance, the standard errors, the z-values and the p-values.
//! Fixture: `uv run tools/gen_fixtures.py tsa_diff_sarimax_unit_root`.
//!
//! What is compared, against `model.smooth(params)` of statsmodels 0.14.6: the log-likelihood and
//! the information criteria, the log-likelihood terms, the residuals, the fitted values and the
//! forecasts. The standard errors are not: statsmodels returns finite numbers there, but they are
//! noise (each case records them at 0.1, 1 and 10 times the step of the complex-step scores, and
//! they move by 100% to 10000%), so the test asserts the documented `NaN` instead.
//!
//! Tolerance. At these points the first state covariance is 1e5 to 1e14, and the numbers depend
//! on how the Lyapunov equation of the stationary initialization is solved. statsmodels' own
//! solver (a bilinear transformation) and the doubling algorithm of ferrometrics differ here by
//! the amount the fixture records as `init_gap`: the same statsmodels filter started from a
//! doubling-algorithm initialization (the measurement `stationary_init_error` of the differential
//! harness) against its default. A field is compared within `TOL + GAP_FACTOR * init_gap`.

use ferrometrics::tsa::{Arima, Sarimax, SarimaxResults, Trend};
use serde::Deserialize;

/// The default relative tolerance of the parity tests.
const TOL: f64 = 1e-7;
/// The distance to statsmodels may be this multiple of the distance between statsmodels' default
/// initialization and the doubling one (measured: at most 2.6 times, for the forecast mean of
/// index 290 where the roots are 2e-7 from the circle; 1.5 times for its log-likelihood).
const GAP_FACTOR: f64 = 3.0;
/// The forecast variance of index 290 is read after the steady-state shortcut of the filter
/// (the covariance is frozen once it changes by less than 1e-19 per step). Near the unit root the
/// covariance converges slowly, so which step triggers the shortcut moves the variance by up to
/// 4.6e-7 (relative), where statsmodels' default and its doubling-initialized run, which trigger
/// at the same step, differ by 9e-10.
/// (`check` allows `TOL + GAP_FACTOR * gap`, so the floor enters as `FORECAST_VAR_FLOOR /
/// GAP_FACTOR`.)
const FORECAST_VAR_FLOOR: f64 = 1e-6;

#[derive(Deserialize)]
struct Gap {
    llf: f64,
    loglikeobs: f64,
    resid: f64,
    forecast_mean: f64,
    forecast_var: f64,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    class: String,
    /// `null` is a missing value.
    x: Vec<Option<f64>>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: String,
    params: Vec<f64>,
    llf: f64,
    aic: f64,
    bic: f64,
    hqic: f64,
    nobs_effective: usize,
    loglikeobs: Vec<f64>,
    resid: Vec<Option<f64>>,
    fittedvalues: Vec<f64>,
    forecast_mean: Vec<f64>,
    forecast_var: Vec<f64>,
    /// The largest relative change of statsmodels' standard errors when the step of the
    /// complex-step scores is multiplied by 0.1 or 10.
    bse_step_spread: f64,
    init_gap: Gap,
    /// Only for the case where `fit()` ended at the point: statsmodels' fit.
    fit_llf: Option<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn trend(s: &str) -> Trend {
    match s {
        "n" => Trend::N,
        "c" => Trend::C,
        "t" => Trend::T,
        "ct" => Trend::Ct,
        other => panic!("trend {other}"),
    }
}

fn load() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_diff_sarimax_unit_root.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn endog(c: &Case) -> Vec<f64> {
    c.x.iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

fn arima(c: &Case) -> Arima {
    Arima::new(&endog(c), c.order, c.seasonal_order, Some(trend(&c.trend))).unwrap()
}

fn sarimax(c: &Case) -> Sarimax {
    Sarimax::new(&endog(c), c.order, c.seasonal_order, trend(&c.trend)).unwrap()
}

fn results(c: &Case) -> Result<SarimaxResults, ferrometrics::Error> {
    if c.class == "ARIMA" {
        arima(c).results_at(&c.params)
    } else {
        sarimax(c).results_at(&c.params)
    }
}

/// `|a - b| / max(|b|, 1)`, the measure of `stationary_init_error`.
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

fn check(t: &str, field: &str, got: f64, want: f64, gap: f64) {
    let tol = TOL + GAP_FACTOR * gap;
    assert!(
        rel(got, want) <= tol,
        "{t}: {field}: {got} against statsmodels {want} (relative {:e} > {tol:e})",
        rel(got, want)
    );
}

#[test]
fn results_at_a_point_with_a_unit_root_match_statsmodels() {
    let f = load();
    assert_eq!(f.cases.len(), 3);
    for c in &f.cases {
        let t = &c.name;
        let r = results(c).unwrap_or_else(|e| panic!("{t}: results_at failed: {e}"));
        let g = &c.init_gap;
        // The information criteria are linear in the log-likelihood.
        check(t, "llf", r.llf, c.llf, g.llf);
        check(t, "aic", r.aic, c.aic, g.llf);
        check(t, "bic", r.bic, c.bic, g.llf);
        check(t, "hqic", r.hqic, c.hqic, g.llf);
        assert_eq!(r.nobs_effective, c.nobs_effective, "{t}");
        for (i, (a, b)) in r.llf_obs.iter().zip(&c.loglikeobs).enumerate() {
            check(t, &format!("loglikeobs[{i}]"), *a, *b, g.loglikeobs);
        }
        for (i, (a, b)) in r.resid.iter().zip(&c.resid).enumerate() {
            match b {
                // residuals are compared in absolute terms, as in the differential harness
                Some(b) => assert!(
                    (a - b).abs() <= TOL + GAP_FACTOR * g.resid,
                    "{t}: resid[{i}]: {a} against {b}"
                ),
                None => assert!(a.is_nan(), "{t}: resid[{i}] should be NaN"),
            }
        }
        for (i, (a, b)) in r.fittedvalues.iter().zip(&c.fittedvalues).enumerate() {
            assert!(
                (a - b).abs() <= TOL + GAP_FACTOR * g.resid,
                "{t}: fittedvalues[{i}]: {a} against {b}"
            );
        }
        let fc = r.get_forecast(c.forecast_mean.len()).unwrap();
        for i in 0..c.forecast_mean.len() {
            check(
                t,
                "forecast mean",
                fc.predicted_mean[i],
                c.forecast_mean[i],
                g.forecast_mean,
            );
            let gap_var = g.forecast_var.max(FORECAST_VAR_FLOOR / GAP_FACTOR);
            check(
                t,
                "forecast var",
                fc.var_pred_mean[i],
                c.forecast_var[i],
                gap_var,
            );
        }
    }
}

#[test]
fn covariance_is_nan_where_the_complex_step_scores_do_not_exist() {
    let f = load();
    for c in &f.cases {
        let t = &c.name;
        let r = results(c).unwrap_or_else(|e| panic!("{t}: results_at failed: {e}"));
        let k = c.params.len();
        // statsmodels' standard errors at these points are noise: the evidence.
        assert!(
            c.bse_step_spread > 0.5,
            "{t}: statsmodels' bse move by only {:e} when the step changes",
            c.bse_step_spread
        );
        // Ours: all four are NaN, and nothing else is.
        assert!(r.bse.iter().all(|v| v.is_nan()), "{t}: bse {:?}", r.bse);
        assert!(r.cov_params.iter().all(|v| v.is_nan()), "{t}");
        assert_eq!(r.cov_params.nrows(), k, "{t}");
        assert!(r.zvalues.iter().all(|v| v.is_nan()), "{t}");
        assert!(r.pvalues.iter().all(|v| v.is_nan()), "{t}");
        let (lo, hi) = r.conf_int(0.05).unwrap();
        assert!(lo.iter().chain(hi.iter()).all(|v| v.is_nan()), "{t}");
        assert!(r.llf.is_finite() && r.aic.is_finite(), "{t}");
        assert!(r.params.iter().all(|v| v.is_finite()), "{t}");
        assert!(
            r.sigma2.is_finite() && r.resid.iter().any(|v| v.is_finite()),
            "{t}"
        );
    }
}

#[test]
fn fit_ending_at_a_unit_root_returns_results() {
    // ARIMA (2,0,2) with a time trend, n = 48 with missing values, seed 20261221 index 290:
    // statsmodels' fit ends with (1 - L)^2 in the AR polynomial to 2e-7. Ours stops within 2e-7
    // of it too (without converging) and returned an error there. That the likelihood it
    // reaches (45.81) is below statsmodels' (47.06) is a matter of the optimizer, not of this test.
    let f = load();
    let c = f
        .cases
        .iter()
        .find(|c| c.fit_llf.is_some())
        .expect("a case with a statsmodels fit");
    let t = &c.name;
    let r = arima(c)
        .fit()
        .unwrap_or_else(|e| panic!("{t}: fit failed: {e}"));
    assert!(r.llf.is_finite() && r.aic.is_finite(), "{t}");
    assert!(r.params.iter().all(|v| v.is_finite()), "{t}");
    assert_eq!(r.bse.len(), c.params.len(), "{t}");
}
