//! Parity tests for `Sarimax` / `Arima` with exogenous regressors, missing
//! values, measurement error and a concentrated scale, against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_sarimax_exog`.
//!
//! Same two layers as `parity_tsa_arima.rs`:
//! * strict: everything evaluated at statsmodels' own parameters (start
//!   parameters, likelihood, OPG standard errors, residuals, forecasts with
//!   future exog) at the default 1e-7;
//! * end to end: our own L-BFGS fit against statsmodels' fit, at looser
//!   tolerances because the two optimizers stop at different points near
//!   the same optimum.

use std::collections::HashMap;

use ferrometrics::tsa::{Arima, Sarimax, SarimaxResults, Trend};
use nalgebra::DMatrix;
use serde::Deserialize;

/// Strict layer: same likelihood, same parameters, so only rounding differs.
const TOL: f64 = 1e-7;
/// Absolute floor for values that are numerically zero.
const ABS: f64 = 1e-10;
/// P-values in the strict layer: the OPG scores come from complex-step
/// differentiation through statsmodels' Lyapunov solver, which is accurate to
/// only about 1e-8 relative in some models (see `parity_tsa_arima.rs`), and a
/// p-value amplifies a relative error in `bse` by about `z^2`.
const PVALUE_TOL: f64 = 1e-6;
/// End to end, log-likelihood, against the better of statsmodels' two fits.
/// Ours is within 4e-12 relative of that fit in every case (and never below
/// it), so this leaves a margin of more than three orders of magnitude.
const E2E_LLF: f64 = 1e-8;
/// End to end, parameters (relative, floor 1e-6 for tiny values). Against the
/// better statsmodels fit the gap is below 3e-6 in every case except the NaN
/// ARIMA(2,0,0) on `macro_infl` (2.9e-5). There the likelihood is flat along
/// the AR ridge: our llf is 1e-8 above statsmodels' default fit and 2e-2
/// above its tight fit (which stopped early), so the optimizers stop at
/// slightly different points of the same optimum. No case is excluded.
const E2E_PARAMS: f64 = 1e-4;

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

/// Like `check_vec`, with `NaN` where the fixture has `null`.
fn check_vec_nan(name: &str, got: &[f64], want: &[Option<f64>], tol: f64, abs: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        match w {
            None => assert!(g.is_nan(), "{name}[{i}]: got {g}, want NaN"),
            Some(w) => close(&format!("{name}[{i}]"), *g, *w, tol, abs),
        }
    }
}

#[derive(Deserialize)]
struct Series {
    endog: Vec<f64>,
    nan_index: Vec<usize>,
    exog: Option<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
struct Case {
    series: String,
    class: String,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Option<String>,
    has_exog: bool,
    has_nan: bool,
    measurement_error: bool,
    concentrate_scale: bool,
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
    df_model: usize,
    scale: f64,
    nobs: usize,
    nobs_effective: usize,
    resid: Vec<Option<f64>>,
    fittedvalues: Vec<f64>,
    exog_future: Option<Vec<Vec<f64>>>,
    forecast_mean: Vec<f64>,
    forecast_var: Vec<f64>,
    forecast_ci_lower: Vec<f64>,
    forecast_ci_upper: Vec<f64>,
    loglike_points: Vec<Vec<f64>>,
    loglike_values: Vec<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    series: HashMap<String, Series>,
    cases: Vec<Case>,
}

fn load() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_sarimax_exog.json",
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

fn matrix(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn tag(c: &Case) -> String {
    let mut extras = String::new();
    for (on, name) in [
        (c.has_exog, " exog"),
        (c.has_nan, " nan"),
        (c.measurement_error, " meas"),
        (c.concentrate_scale, " conc"),
    ] {
        if on {
            extras.push_str(name);
        }
    }
    format!(
        "{} {}{:?}x{:?} trend={:?}{extras}",
        c.series, c.class, c.order, c.seasonal_order, c.trend
    )
}

fn model(f: &Fixture, c: &Case) -> Sarimax {
    let s = &f.series[&c.series];
    let mut y = s.endog.clone();
    if c.has_nan {
        for &i in &s.nan_index {
            y[i] = f64::NAN;
        }
    }
    let x = c.has_exog.then(|| matrix(s.exog.as_ref().unwrap()));
    match c.class.as_str() {
        "ARIMA" => {
            let mut m = Arima::new(&y, c.order, c.seasonal_order, c.trend.as_deref().map(trend))
                .unwrap()
                .concentrate_scale(c.concentrate_scale);
            if let Some(x) = &x {
                m = m.with_exog(x).unwrap();
            }
            m.model().clone()
        }
        "SARIMAX" => {
            let mut m = Sarimax::new(
                &y,
                c.order,
                c.seasonal_order,
                trend(c.trend.as_deref().unwrap()),
            )
            .unwrap()
            .measurement_error(c.measurement_error)
            .concentrate_scale(c.concentrate_scale);
            if let Some(x) = &x {
                m = m.with_exog(x).unwrap();
            }
            m
        }
        other => panic!("unknown class {other}"),
    }
}

fn check_results(t: &str, r: &SarimaxResults, c: &Case) {
    close(&format!("{t} llf"), r.llf, c.llf, TOL, ABS);
    close(&format!("{t} aic"), r.aic, c.aic, TOL, ABS);
    close(&format!("{t} bic"), r.bic, c.bic, TOL, ABS);
    close(&format!("{t} hqic"), r.hqic, c.hqic, TOL, ABS);
    close(&format!("{t} scale"), r.scale, c.scale, TOL, ABS);
    assert_eq!(r.df_model, c.df_model, "{t}: df_model");
    assert_eq!(r.nobs, c.nobs, "{t}: nobs");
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
        // Models with seasonal differencing would need the looser diffuse
        // tolerance of `parity_tsa_arima.rs`; none are used here.
        check_vec(
            &format!("{t} loglikeobs"),
            &m.loglikeobs(&c.params).unwrap(),
            &c.loglikeobs,
            TOL,
            ABS,
        );

        let r = m.results_at(&c.params).unwrap();
        check_results(&t, &r, c);
        check_vec(&format!("{t} bse"), r.bse.as_slice(), &c.bse, TOL, ABS);
        check_vec(
            &format!("{t} pvalues"),
            r.pvalues.as_slice(),
            &c.pvalues,
            PVALUE_TOL,
            ABS,
        );
        check_vec_nan(&format!("{t} resid"), &r.resid, &c.resid, TOL, ABS);
        check_vec(
            &format!("{t} fittedvalues"),
            &r.fittedvalues,
            &c.fittedvalues,
            TOL,
            ABS,
        );
        let steps = c.forecast_mean.len();
        let fc = match &c.exog_future {
            Some(xf) => r.get_forecast_exog(steps, &matrix(xf)).unwrap(),
            None => r.get_forecast(steps).unwrap(),
        };
        check_vec(
            &format!("{t} forecast mean"),
            &fc.predicted_mean,
            &c.forecast_mean,
            TOL,
            ABS,
        );
        check_vec(
            &format!("{t} forecast var"),
            &fc.var_pred_mean,
            &c.forecast_var,
            TOL,
            ABS,
        );
        let (lo, hi) = fc.conf_int(0.05).unwrap();
        check_vec(
            &format!("{t} forecast lower"),
            &lo,
            &c.forecast_ci_lower,
            TOL,
            ABS,
        );
        check_vec(
            &format!("{t} forecast upper"),
            &hi,
            &c.forecast_ci_upper,
            TOL,
            ABS,
        );
    }
}

/// Our fit against statsmodels: the better (higher likelihood) of its default
/// `fit()` and its tightly converged complex-step fit is the reference.
fn end_to_end(select: impl Fn(usize) -> bool) {
    let f = load();
    for (idx, c) in f.cases.iter().enumerate() {
        if !select(idx) {
            continue;
        }
        let t = tag(c);
        let r = model(&f, c).fit().unwrap();
        assert!(r.converged, "{t}: did not converge");
        let (best_llf, best_params) = if c.llf_tight > c.llf {
            (c.llf_tight, &c.params_tight)
        } else {
            (c.llf, &c.params)
        };
        assert!(
            r.llf >= best_llf - E2E_LLF * best_llf.abs(),
            "{t}: llf {} below statsmodels {best_llf}",
            r.llf
        );
        close(&format!("{t} llf"), r.llf, best_llf, E2E_LLF, ABS);
        check_vec(
            &format!("{t} params"),
            r.params.as_slice(),
            best_params,
            E2E_PARAMS,
            1e-6,
        );
    }
}

// The fits are split over several tests so they run in parallel.
#[test]
fn end_to_end_fit_0() {
    end_to_end(|i| i % 4 == 0);
}

#[test]
fn end_to_end_fit_1() {
    end_to_end(|i| i % 4 == 1);
}

#[test]
fn end_to_end_fit_2() {
    end_to_end(|i| i % 4 == 2);
}

#[test]
fn end_to_end_fit_3() {
    end_to_end(|i| i % 4 == 3);
}

#[test]
fn forecast_requires_future_exog() {
    let f = load();
    let c = f.cases.iter().find(|c| c.has_exog).unwrap();
    let r = model(&f, c).results_at(&c.params).unwrap();
    assert!(r.get_forecast(3).is_err());
    // Wrong number of rows or columns.
    assert!(r.get_forecast_exog(3, &DMatrix::zeros(2, 2)).is_err());
    assert!(r.get_forecast_exog(3, &DMatrix::zeros(3, 5)).is_err());
}

#[test]
fn exog_shape_is_validated() {
    let y: Vec<f64> = (0..30).map(|i| (i as f64 * 0.4).sin()).collect();
    let m = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::N).unwrap();
    assert!(m.clone().with_exog(&DMatrix::zeros(29, 1)).is_err());
    let mut x = DMatrix::zeros(30, 1);
    x[(3, 0)] = f64::NAN;
    assert!(m.with_exog(&x).is_err());
}

/// The synthetic series has known coefficients (const 2, x1 1.5, x2 -0.8):
/// the estimates must be within four standard errors.
#[test]
fn recovers_known_regression_coefficients() {
    let f = load();
    let c = f
        .cases
        .iter()
        .find(|c| {
            c.series == "synth_reg" && c.class == "ARIMA" && !c.has_nan && !c.concentrate_scale
        })
        .unwrap();
    let r = model(&f, c).fit().unwrap();
    assert_eq!(&r.param_names[..3], ["const", "x1", "x2"]);
    for (i, truth) in [2.0, 1.5, -0.8].into_iter().enumerate() {
        assert!(
            (r.params[i] - truth).abs() < 4.0 * r.bse[i],
            "{}: {} vs {truth} (se {})",
            r.param_names[i],
            r.params[i],
            r.bse[i]
        );
    }
}
