//! Parity tests for `Arima` / `Sarimax` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_arima`.
//!
//! Two layers:
//! * strict: everything evaluated at statsmodels' own parameters (likelihood,
//!   OPG standard errors, residuals, forecasts) and the deterministic start
//!   parameters, at the default 1e-7;
//! * end to end: our own L-BFGS fit against statsmodels' fit, at looser
//!   tolerances because the two optimizers stop at different points near
//!   the same optimum.

use std::collections::HashMap;

use ferrometrics::tsa::{Arima, Sarimax, SarimaxResults, Trend};
use serde::Deserialize;

/// Strict layer: same likelihood, same parameters, so only rounding differs.
const TOL: f64 = 1e-7;
/// Absolute floor for values that are numerically zero.
const ABS: f64 = 1e-10;
/// Per-observation values (`loglikeobs`, `resid`) in models with more than
/// one diffuse state (seasonal differencing). The approximate diffuse prior
/// (variance 1e6 on 13 states for `D = 1, s = 12`) makes the early filter
/// steps ill-conditioned, so any two float64 implementations differ there by
/// rounding alone. Checked against a 40-digit mpmath run of the same filter
/// on statsmodels' own matrices (airline ARIMA(0,1,1)x(0,1,1,12), t = 20):
/// exact -0.256340381, ours -0.256340332, statsmodels -0.256340536, i.e.
/// statsmodels itself is 1.5e-7 off. Absolute tolerance, about 5x that error.
/// These errors wash out of the aggregates (llf, bse, forecasts), which keep
/// `TOL`.
const DIFFUSE_OBS_ABS: f64 = 1e-6;
/// P-values in the strict layer. statsmodels' OPG scores come from complex-step
/// differentiation through its Lyapunov solver and are only accurate to about
/// 1e-8 relative in some models: for macro_infl SARIMAX(1,0,1)x(1,0,1,4),
/// d llf_0 / d intercept is -27.6524851844 in 50-digit mpmath, ours
/// -27.65248518443, statsmodels -27.65248474. The standard errors still agree
/// within `TOL`, but a p-value amplifies a relative error in `bse` by about
/// `z^2` (z = 3.2 there), so p-values get this looser bound.
const PVALUE_TOL: f64 = 1e-6;
/// End to end, log-likelihood, against the better of statsmodels' two fits
/// (see `end_to_end_fit`).
const E2E_LLF: f64 = 1e-6;
/// End to end, parameters (relative, floor 1e-6 for tiny values).
const E2E_PARAMS: f64 = 1e-4;
/// Cases whose parameters do not match statsmodels within `E2E_PARAMS`, with
/// the observed gap. In every one our log-likelihood is at least as high as
/// that of both statsmodels fits, so the gap is optimizer stopping on a flat
/// likelihood, not a model difference:
/// * sunspots ARIMA(2,0,0) trend=ct: params off 5e-3; our llf is 1.6e-4
///   above statsmodels' default fit and 4.5e-3 above its accurate-gradient fit.
/// * macro_lgdp ARIMA(2,1,2) trend=t: 4e-4; ours 7.6e-8 above the default
///   fit (the accurate-gradient fit diverged).
/// * macro_infl ARIMA(2,1,2): 1.7e-4; ours 6e-8 above the default fit (the
///   accurate-gradient fit stopped at a worse point, 0.58 lower).
/// * airline SARIMAX(1,1,1)x(0,1,1,12): 5e-4; AR and MA nearly cancel, so
///   llf changes by < 1e-7 along that ridge; ours is within 8e-8 of the
///   accurate-gradient fit.
const PARAM_EXCEPTIONS: &[&str] = &[
    "sunspots ARIMA(2, 0, 0)x(0, 0, 0, 0) trend=Some(\"ct\")",
    "macro_lgdp ARIMA(2, 1, 2)x(0, 0, 0, 0) trend=Some(\"t\")",
    "macro_infl ARIMA(2, 1, 2)x(0, 0, 0, 0) trend=None",
    "airline SARIMAX(1, 1, 1)x(0, 1, 1, 12) trend=Some(\"n\")",
];

fn close(name: &str, got: f64, want: f64, tol: f64, abs: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = tol, epsilon = abs),
        "{name}: got {got}, want {want}"
    );
}

fn check_vec(name: &str, got: &[f64], want: &[f64], tol: f64, abs: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w, tol, abs);
    }
}

#[derive(Deserialize)]
struct Case {
    series: String,
    class: String,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Option<String>,
    /// `enforce_stationarity` and `enforce_invertibility`.
    enforce: bool,
    param_names: Vec<String>,
    loglikelihood_burn: usize,
    start_params: Vec<f64>,
    params: Vec<f64>,
    untransformed_params: Vec<f64>,
    params_tight: Vec<f64>,
    llf_tight: f64,
    llf: f64,
    loglikeobs: Vec<f64>,
    bse: Vec<f64>,
    pvalues: Vec<f64>,
    aic: f64,
    bic: f64,
    hqic: f64,
    nobs_effective: usize,
    resid: Vec<f64>,
    forecast_mean: Vec<f64>,
    forecast_var: Vec<f64>,
    forecast_ci_lower: Vec<f64>,
    forecast_ci_upper: Vec<f64>,
    loglike_points: Vec<Vec<f64>>,
    loglike_values: Vec<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    series: HashMap<String, Vec<f64>>,
    cases: Vec<Case>,
}

fn load() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_arima.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn trend(s: &str) -> Trend {
    match s {
        "n" => Trend::N,
        "c" => Trend::C,
        "t" => Trend::T,
        "ct" => Trend::Ct,
        other => panic!("unknown trend {other}"),
    }
}

fn tag(c: &Case) -> String {
    let enforce = if c.enforce { "" } else { " unconstrained" };
    format!(
        "{} {}{:?}x{:?} trend={:?}{enforce}",
        c.series, c.class, c.order, c.seasonal_order, c.trend
    )
}

fn model(f: &Fixture, c: &Case) -> Sarimax {
    let x = &f.series[&c.series];
    match c.class.as_str() {
        "ARIMA" => Arima::new(x, c.order, c.seasonal_order, c.trend.as_deref().map(trend))
            .unwrap()
            .model()
            .clone(),
        "SARIMAX" => Sarimax::new(
            x,
            c.order,
            c.seasonal_order,
            trend(c.trend.as_deref().unwrap()),
        )
        .unwrap()
        .enforce_stationarity(c.enforce)
        .enforce_invertibility(c.enforce),
        other => panic!("unknown class {other}"),
    }
}

fn check_results(t: &str, r: &SarimaxResults, c: &Case, tol: f64) {
    close(&format!("{t} llf"), r.llf, c.llf, tol, ABS);
    close(&format!("{t} aic"), r.aic, c.aic, tol, ABS);
    close(&format!("{t} bic"), r.bic, c.bic, tol, ABS);
    close(&format!("{t} hqic"), r.hqic, c.hqic, tol, ABS);
    assert_eq!(r.nobs_effective, c.nobs_effective, "{t}: nobs_effective");
}

#[test]
fn strict_layer_at_statsmodels_params() {
    let f = load();
    for c in &f.cases {
        let t = tag(c);
        let m = model(&f, c);
        assert_eq!(m.param_names(), c.param_names, "{t}: param_names");
        assert_eq!(m.loglikelihood_burn(), c.loglikelihood_burn, "{t}: burn");

        check_vec(
            &format!("{t} start_params"),
            &m.start_params().unwrap(),
            &c.start_params,
            TOL,
            ABS,
        );
        check_vec(
            &format!("{t} untransform"),
            &m.untransform_params(&c.params).unwrap(),
            &c.untransformed_params,
            TOL,
            ABS,
        );
        check_vec(
            &format!("{t} transform"),
            &m.transform_params(&c.untransformed_params).unwrap(),
            &c.params,
            TOL,
            ABS,
        );
        for (i, (p, v)) in c.loglike_points.iter().zip(&c.loglike_values).enumerate() {
            let ll = m
                .loglike(p)
                .unwrap_or_else(|e| panic!("{t} point {i}: {e}"));
            close(&format!("{t} loglike[{i}]"), ll, *v, TOL, ABS);
        }
        let tol = TOL;
        let obs_abs = if c.loglikelihood_burn > 1 {
            DIFFUSE_OBS_ABS
        } else {
            ABS
        };
        check_vec(
            &format!("{t} loglikeobs"),
            &m.loglikeobs(&c.params).unwrap(),
            &c.loglikeobs,
            tol,
            obs_abs,
        );

        let r = m.results_at(&c.params).unwrap();
        check_results(&t, &r, c, tol);
        check_vec(&format!("{t} bse"), r.bse.as_slice(), &c.bse, tol, ABS);
        check_vec(
            &format!("{t} pvalues"),
            r.pvalues.as_slice(),
            &c.pvalues,
            tol.max(PVALUE_TOL),
            ABS,
        );
        check_vec(&format!("{t} resid"), &r.resid, &c.resid, tol, obs_abs);
        let fc = r.get_forecast(c.forecast_mean.len()).unwrap();
        check_vec(
            &format!("{t} forecast mean"),
            &fc.predicted_mean,
            &c.forecast_mean,
            tol,
            ABS,
        );
        check_vec(
            &format!("{t} forecast var"),
            &fc.var_pred_mean,
            &c.forecast_var,
            tol,
            ABS,
        );
        let (lo, hi) = fc.conf_int(0.05).unwrap();
        check_vec(
            &format!("{t} forecast lower"),
            &lo,
            &c.forecast_ci_lower,
            tol,
            ABS,
        );
        check_vec(
            &format!("{t} forecast upper"),
            &hi,
            &c.forecast_ci_upper,
            tol,
            ABS,
        );
    }
}

/// Our fit against statsmodels. The fixture has two statsmodels fits: the
/// default `fit()` (L-BFGS-B with forward-difference gradients, step 1e-5,
/// `factr=1e7`, `maxiter=50`) and the same optimizer with complex-step
/// gradients run to tight convergence. Ours uses exact complex-step
/// gradients, so the reference is whichever statsmodels fit reached the
/// higher likelihood.
#[test]
fn end_to_end_fit() {
    let f = load();
    for c in &f.cases {
        let t = tag(c);
        let r = model(&f, c).fit().unwrap();
        assert!(r.converged, "{t}: did not converge");
        let (best_llf, best_params) = if c.llf_tight > c.llf {
            (c.llf_tight, &c.params_tight)
        } else {
            (c.llf, &c.params)
        };
        // Never worse than statsmodels, and equal up to its stopping error.
        assert!(
            r.llf >= best_llf - E2E_LLF * best_llf.abs(),
            "{t}: llf {} below statsmodels {best_llf}",
            r.llf
        );
        close(&format!("{t} llf"), r.llf, best_llf, E2E_LLF, ABS);
        if !PARAM_EXCEPTIONS.contains(&t.as_str()) {
            check_vec(
                &format!("{t} params"),
                r.params.as_slice(),
                best_params,
                E2E_PARAMS,
                1e-6,
            );
        }
    }
}

#[test]
fn arima_rejects_low_order_trend_with_integration() {
    let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin() + i as f64).collect();
    assert!(Arima::new(&x, (0, 1, 1), (0, 0, 0, 0), Some(Trend::C)).is_err());
    assert!(Arima::new(&x, (0, 1, 1), (0, 0, 0, 0), Some(Trend::Ct)).is_err());
    assert!(Arima::new(&x, (0, 1, 1), (0, 0, 0, 0), Some(Trend::T)).is_ok());
    assert!(Sarimax::new(&x, (1, 0, 0), (1, 0, 0, 1), Trend::N).is_err());
}
