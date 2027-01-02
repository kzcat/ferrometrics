//! Edge cases for `ferrometrics::tsa`: invalid input must return `Err`, never
//! panic and never an `Ok` carrying NaN or infinity.
//!
//! Panics are not caught here: a panic fails the test directly.

use ferrometrics::tsa::{
    AcfOptions, AdfRegression, Arima, AutoLag, AutoReg, DecomposeModel, ExtrapolateTrend,
    GrangerLags, KpssLags, KpssRegression, LjungBoxLags, PacfMethod, Sarimax, SarimaxResults,
    SeasonalDecomposeOptions, Trend, acf, acorr_ljungbox, adfuller, grangercausalitytests,
    hpfilter, kpss, mackinnoncrit, mackinnonp, pacf, seasonal_decompose,
};
use nalgebra::DMatrix;

const BAD_ALPHAS: [f64; 6] = [0.0, 1.0, -0.1, 2.0, f64::NAN, f64::INFINITY];

/// A deterministic, non-constant, roughly stationary series.
fn series(n: usize) -> Vec<f64> {
    (0..n)
        .map(|t| ((t * 7919) % 101) as f64 / 10.0 + (t as f64 * 0.3).sin())
        .collect()
}

fn with_nan(mut v: Vec<f64>) -> Vec<f64> {
    v[3] = f64::NAN;
    v
}

fn with_inf(mut v: Vec<f64>) -> Vec<f64> {
    v[3] = f64::INFINITY;
    v
}

fn ar1() -> Sarimax {
    Sarimax::new(&series(60), (1, 0, 0), (0, 0, 0, 0), Trend::N).unwrap()
}

fn fitted() -> SarimaxResults {
    ar1().fit().unwrap()
}

// ---------------------------------------------------------------------------
// conf_int and alpha
// ---------------------------------------------------------------------------

#[test]
fn conf_int_rejects_bad_alpha() {
    let ar = AutoReg::new(&series(50), 2, Trend::C)
        .unwrap()
        .fit()
        .unwrap();
    let sar = fitted();
    let fc = sar.get_forecast(3).unwrap();
    for a in BAD_ALPHAS {
        assert!(ar.conf_int(a).is_err(), "AutoReg alpha={a}");
        assert!(sar.conf_int(a).is_err(), "Sarimax alpha={a}");
        assert!(fc.conf_int(a).is_err(), "Forecast alpha={a}");
        let opts = AcfOptions::new().alpha(a);
        assert!(acf(&series(30), &opts).is_err(), "acf alpha={a}");
        assert!(
            pacf(&series(30), None, PacfMethod::default(), Some(a)).is_err(),
            "pacf alpha={a}"
        );
    }
    // A valid alpha still works and every bound is finite.
    let (lo, hi) = fc.conf_int(0.05).unwrap();
    assert!(lo.iter().chain(&hi).all(|v| v.is_finite()));
    let (lo, hi) = ar.conf_int(0.05).unwrap();
    assert!(lo.iter().chain(hi.iter()).all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// Sarimax / Arima parameter APIs
// ---------------------------------------------------------------------------

#[test]
fn sarimax_rejects_invalid_parameters() {
    let m = ar1(); // params: [ar.L1, sigma2]
    let bad: [&[f64]; 9] = [
        &[0.5, -1.0],          // negative variance (reproduced Ok(NaN))
        &[f64::NAN, 1.0],      // NaN parameter (reproduced Ok(NaN))
        &[0.5, 0.0],           // zero variance
        &[0.5, f64::NAN],      // NaN variance
        &[0.5, f64::INFINITY], // infinite variance
        &[1.5, 1.0],           // non-stationary AR
        &[1.0, 1.0],           // unit root
        &[0.5],                // too short
        &[0.5, 1.0, 1.0],      // too long
    ];
    for p in bad {
        assert!(m.loglike(p).is_err(), "loglike {p:?}");
        assert!(m.loglikeobs(p).is_err(), "loglikeobs {p:?}");
        assert!(m.score_obs(p).is_err(), "score_obs {p:?}");
        assert!(m.results_at(p).is_err(), "results_at {p:?}");
        assert!(m.untransform_params(p).is_err(), "untransform_params {p:?}");
        assert!(m.fit_from(p).is_err(), "fit_from {p:?}");
    }
    for p in [&[f64::NAN, 1.0][..], &[0.5, f64::INFINITY][..], &[0.5][..]] {
        assert!(m.transform_params(p).is_err(), "transform_params {p:?}");
    }
    // Valid parameters give finite results.
    assert!(m.loglike(&[0.5, 1.0]).unwrap().is_finite());
    let u = m.untransform_params(&[0.5, 1.0]).unwrap();
    let back = m.transform_params(&u).unwrap();
    assert!((back[0] - 0.5).abs() < 1e-12 && (back[1] - 1.0).abs() < 1e-12);
}

#[test]
fn sarimax_non_enforced_constraints_are_not_checked() {
    // With enforce_stationarity off a unit-root-plus AR is a legal parameter.
    let m = ar1().enforce_stationarity(false);
    assert!(m.loglike(&[1.5, 1.0]).unwrap().is_finite());
    // The variance must still be positive.
    assert!(m.loglike(&[1.5, -1.0]).is_err());
}

#[test]
fn sarimax_rejects_noninvertible_ma_and_seasonal_parts() {
    let ma = Sarimax::new(&series(60), (0, 0, 1), (0, 0, 0, 0), Trend::N).unwrap();
    assert!(ma.loglike(&[1.2, 1.0]).is_err());
    assert!(ma.untransform_params(&[-1.0, 1.0]).is_err());
    assert!(ma.loglike(&[0.4, 1.0]).unwrap().is_finite());
    let relaxed = Sarimax::new(&series(60), (0, 0, 1), (0, 0, 0, 0), Trend::N)
        .unwrap()
        .enforce_invertibility(false);
    assert!(relaxed.loglike(&[1.2, 1.0]).unwrap().is_finite());

    let seasonal = Sarimax::new(&series(60), (0, 0, 0), (1, 0, 1, 4), Trend::N).unwrap();
    assert!(seasonal.loglike(&[1.3, 0.2, 1.0]).is_err(), "seasonal AR");
    assert!(seasonal.loglike(&[0.3, -1.3, 1.0]).is_err(), "seasonal MA");
    assert!(seasonal.loglike(&[0.3, 0.2, 1.0]).unwrap().is_finite());
}

#[test]
fn sarimax_measurement_error_must_be_non_negative() {
    let m = ar1().measurement_error(true); // [ar.L1, var.measurement_error, sigma2]
    assert!(m.loglike(&[0.5, -0.1, 1.0]).is_err());
    assert!(m.loglike(&[0.5, f64::NAN, 1.0]).is_err());
    assert!(m.untransform_params(&[0.5, -0.1, 1.0]).is_err());
    assert!(m.loglike(&[0.5, 0.0, 1.0]).unwrap().is_finite());
    assert!(m.loglike(&[0.5, 0.3, 1.0]).unwrap().is_finite());
}

#[test]
fn sarimax_concentrated_scale_has_no_variance_parameter() {
    let m = ar1().concentrate_scale(true); // params: [ar.L1]
    assert!(m.loglike(&[0.5]).unwrap().is_finite());
    assert!(m.loglike(&[0.5, 1.0]).is_err(), "sigma2 is not a parameter");
    assert!(m.loglike(&[f64::NAN]).is_err());
    assert!(m.loglike(&[1.5]).is_err(), "non-stationary");
    assert!(m.results_at(&[1.5]).is_err());
    assert!(m.untransform_params(&[f64::INFINITY]).is_err());
    // With a measurement error the parameter is a signal-to-noise ratio.
    let snr = ar1().concentrate_scale(true).measurement_error(true);
    assert!(snr.loglike(&[0.5, -1.0]).is_err());
    assert!(snr.loglike(&[0.5, 0.5]).unwrap().is_finite());
}

#[test]
fn arima_rejects_invalid_parameters() {
    let m = Arima::new(&series(60), (1, 0, 0), (0, 0, 0, 0), None).unwrap();
    // params: [const, ar.L1, sigma2]
    assert!(m.results_at(&[0.0, 0.5, -1.0]).is_err());
    assert!(m.results_at(&[f64::NAN, 0.5, 1.0]).is_err());
    assert!(m.results_at(&[0.0, 2.0, 1.0]).is_err());
    assert!(m.model().loglike(&[0.0, 0.5, f64::NAN]).is_err());
    assert!(m.results_at(&[0.0, 0.5, 1.0]).unwrap().llf.is_finite());
}

#[test]
fn sarimax_results_are_finite_for_valid_models() {
    let r = fitted();
    assert!(r.llf.is_finite() && r.aic.is_finite() && r.bic.is_finite() && r.hqic.is_finite());
    assert!(r.params.iter().all(|v| v.is_finite()));
    assert!(r.fittedvalues.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// Code-review reports that needed a reproducer
// ---------------------------------------------------------------------------

/// (a) REPRODUCED. With `enforce_stationarity(false)` every state is burned,
/// so `loglikelihood_burn()` can exceed `nobs` and `llf[..burn]` used to panic
/// (index out of range) in `loglike`, `loglikeobs`, `score_obs`, `results_at`.
#[test]
fn burn_longer_than_sample_is_an_error() {
    for concentrate in [false, true] {
        let m = Sarimax::new(&series(2), (0, 0, 5), (0, 0, 0, 0), Trend::N)
            .unwrap()
            .enforce_stationarity(false)
            .concentrate_scale(concentrate);
        assert!(m.loglikelihood_burn() > m.nobs());
        let mut p = vec![0.1; 5];
        if !concentrate {
            p.push(1.0);
        }
        assert!(m.loglike(&p).is_err());
        assert!(m.loglikeobs(&p).is_err());
        assert!(m.score_obs(&p).is_err());
        assert!(m.results_at(&p).is_err());
        assert!(m.fit_from(&p).is_err());
        assert!(m.fit().is_err());
    }
    // burn == nobs leaves nothing to evaluate either.
    let m = Sarimax::new(&series(6), (0, 0, 5), (0, 0, 0, 0), Trend::N)
        .unwrap()
        .enforce_stationarity(false);
    assert_eq!(m.loglikelihood_burn(), m.nobs());
    assert!(m.loglike(&[0.1, 0.1, 0.1, 0.1, 0.1, 1.0]).is_err());
    assert!(m.fit().is_err());
}

/// (b) REPRODUCED. With a concentrated scale and every observation after the
/// burn missing, the scale was 0 / 0 = NaN; `results_at` returned `Ok` with
/// `scale = NaN`.
#[test]
fn all_observations_after_burn_missing_is_an_error() {
    let mut y = series(20);
    for v in &mut y[1..] {
        *v = f64::NAN;
    }
    // d = 1: the burn is one period, so only y[0] is left and it is burned.
    for concentrate in [false, true] {
        let m = Sarimax::new(&y, (1, 1, 0), (0, 0, 0, 0), Trend::N)
            .unwrap()
            .concentrate_scale(concentrate);
        let p: Vec<f64> = if concentrate {
            vec![0.5]
        } else {
            vec![0.5, 1.0]
        };
        assert!(m.loglike(&p).is_err(), "concentrate={concentrate}");
        assert!(m.loglikeobs(&p).is_err());
        assert!(m.score_obs(&p).is_err());
        assert!(m.results_at(&p).is_err());
        assert!(m.fit_from(&p).is_err());
        assert!(m.fit().is_err());
    }
    // Missing values elsewhere are fine.
    let mut y = series(40);
    y[10] = f64::NAN;
    y[11] = f64::NAN;
    let m = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::N)
        .unwrap()
        .concentrate_scale(true);
    let r = m.results_at(&[0.5]).unwrap();
    assert!(r.scale.is_finite() && r.scale > 0.0);
}

/// (c) NOT reproduced: wrong `exog_future` shapes already return `Err`. Kept
/// as a regression test.
#[test]
fn exog_forecast_shape_mismatches_are_errors() {
    let n = 40;
    let y = series(n);
    let x = DMatrix::from_fn(n, 2, |i, j| (i as f64 * (0.3 + j as f64)).cos());
    let r = Sarimax::new(&y, (1, 0, 0), (0, 0, 0, 0), Trend::N)
        .unwrap()
        .with_exog(&x)
        .unwrap()
        .fit()
        .unwrap();
    // Wrong row count, wrong column count, zero rows, zero columns.
    for (steps, rows, cols) in [
        (3, 2, 2),
        (3, 4, 2),
        (3, 3, 1),
        (3, 3, 3),
        (3, 3, 0),
        (3, 0, 2),
    ] {
        assert!(
            r.get_forecast_exog(steps, &DMatrix::zeros(rows, cols))
                .is_err(),
            "steps={steps} exog {rows}x{cols}"
        );
    }
    // NaN or infinite future regressors.
    let mut bad = DMatrix::zeros(3, 2);
    bad[(1, 1)] = f64::NAN;
    assert!(r.get_forecast_exog(3, &bad).is_err());
    bad[(1, 1)] = f64::INFINITY;
    assert!(r.forecast_exog(3, &bad).is_err());
    // A model with exog cannot forecast without it.
    assert!(r.get_forecast(3).is_err());
    assert!(r.forecast(3).is_err());
    // Zero steps, even with a matching 0 x k matrix.
    assert!(r.get_forecast_exog(0, &DMatrix::zeros(0, 2)).is_err());
    // Absurd horizons are rejected before anything is allocated.
    assert!(
        r.get_forecast_exog(usize::MAX, &DMatrix::zeros(3, 2))
            .is_err()
    );
    // A model without exog rejects a future matrix with columns.
    let plain = fitted();
    assert!(plain.get_forecast_exog(3, &DMatrix::zeros(3, 1)).is_err());
    // The right shape works.
    let ok = r.get_forecast_exog(3, &DMatrix::zeros(3, 2)).unwrap();
    assert!(ok.predicted_mean.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// Forecast horizons
// ---------------------------------------------------------------------------

#[test]
fn forecast_steps_are_validated() {
    let r = fitted();
    assert!(r.get_forecast(0).is_err());
    assert!(r.forecast(0).is_err());
    assert!(r.get_forecast(usize::MAX).is_err());
    assert!(r.forecast(2_000_000).is_err());
    assert_eq!(r.forecast(1).unwrap().len(), 1);

    let ar = AutoReg::new(&series(50), 2, Trend::C)
        .unwrap()
        .fit()
        .unwrap();
    assert!(ar.forecast(0).is_err());
    assert!(ar.forecast(usize::MAX).is_err());
    assert!(ar.predict(5, 4).is_err());
    assert!(ar.predict(0, usize::MAX).is_err());
    assert!(ar.predict(usize::MAX - 1, usize::MAX).is_err());
    assert_eq!(ar.forecast(3).unwrap().len(), 3);
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

#[test]
fn sarimax_constructor_rejects_invalid_input() {
    let ok = series(30);
    let o = (1, 0, 0);
    let no = (0, 0, 0, 0);
    assert!(Sarimax::new(&[], o, no, Trend::N).is_err());
    assert!(Sarimax::new(&[f64::NAN; 10], o, no, Trend::N).is_err());
    assert!(Sarimax::new(&with_inf(ok.clone()), o, no, Trend::N).is_err());
    assert!(Sarimax::new(&ok, o, (1, 0, 0, 1), Trend::N).is_err());
    assert!(Sarimax::new(&ok, o, (1, 0, 0, 0), Trend::N).is_err());
    assert!(Sarimax::new(&ok, o, (0, 1, 0, usize::MAX), Trend::N).is_err());
    assert!(Sarimax::new(&ok, o, (1, 0, 0, usize::MAX), Trend::N).is_err());
    assert!(Sarimax::new(&ok, o, (usize::MAX, 0, 0, 2), Trend::N).is_err());
    assert!(Sarimax::new(&ok, (usize::MAX, usize::MAX, usize::MAX), no, Trend::N).is_err());
    assert!(
        Sarimax::new(&ok, (0, 40, 0), no, Trend::N).is_err(),
        "d >= nobs"
    );
    assert!(Sarimax::new(&ok, o, (0, 0, 0, 12), Trend::N).is_ok());
    // exog
    let m = Sarimax::new(&ok, o, no, Trend::N).unwrap();
    assert!(m.clone().with_exog(&DMatrix::zeros(29, 1)).is_err());
    let mut x = DMatrix::zeros(30, 1);
    x[(2, 0)] = f64::NAN;
    assert!(m.with_exog(&x).is_err());
}

#[test]
fn sarimax_fit_rejects_short_and_degenerate_samples() {
    // Too few observations for the regression of the starting values.
    let m = Sarimax::new(&series(4), (3, 0, 3), (0, 0, 0, 0), Trend::C).unwrap();
    assert!(m.fit().is_err());
    // Too few observations after the burn-in.
    let m = Sarimax::new(&series(2), (0, 1, 0), (0, 0, 0, 0), Trend::N).unwrap();
    assert!(m.results_at(&[1.0]).is_err(), "nobs_effective = 1");
}

#[test]
fn arima_constructor_rejects_invalid_input() {
    let y = series(30);
    assert!(Arima::new(&[], (1, 0, 0), (0, 0, 0, 0), None).is_err());
    assert!(Arima::new(&with_nan(y.clone()), (1, 0, 0), (0, 0, 0, 0), None).is_ok());
    assert!(Arima::new(&with_inf(y.clone()), (1, 0, 0), (0, 0, 0, 0), None).is_err());
    assert!(Arima::new(&y, (0, usize::MAX, 0), (0, usize::MAX, 0, 2), None).is_err());
    assert!(Arima::new(&y, (0, 1, 0), (0, 0, 0, 0), Some(Trend::C)).is_err());
    assert!(Arima::new(&y, (1, 0, 0), (0, 0, 0, 1), None).is_err());
}

/// statsmodels' `SARIMAXSpecification` rejects a lag that is in both the seasonal and the
/// non-seasonal polynomial, for AR and MA separately, in `SARIMAX` and `ARIMA` alike.
#[test]
fn sarimax_and_arima_reject_overlapping_seasonal_lags() {
    let y = series(60);
    let new = |order, seas| Sarimax::new(&y, order, seas, Trend::N);
    // AR lag 4 is in both: (4,0,0) x (1,0,0,4).
    assert!(new((4, 0, 0), (1, 0, 0, 4)).is_err());
    // Any non-seasonal order at or above the seasonal lag overlaps.
    assert!(new((5, 0, 0), (1, 0, 0, 4)).is_err());
    // Lag 2 (and 4) of (4,0,0) x (2,0,0,2).
    assert!(new((4, 0, 0), (2, 0, 0, 2)).is_err());
    assert!(new((2, 0, 0), (1, 0, 0, 2)).is_err());
    // MA lag 4 is in both.
    assert!(new((0, 0, 4), (0, 0, 1, 4)).is_err());
    assert!(new((0, 0, 6), (0, 0, 1, 3)).is_err());
    // The same through ARIMA.
    assert!(Arima::new(&y, (4, 0, 0), (1, 0, 0, 4), None).is_err());
    assert!(Arima::new(&y, (0, 0, 4), (0, 0, 1, 4), None).is_err());
    // Allowed: the non-seasonal order stays below the seasonal lag.
    assert!(new((3, 0, 0), (1, 0, 0, 4)).is_ok());
    assert!(new((0, 0, 3), (0, 0, 1, 4)).is_ok());
    assert!(Arima::new(&y, (3, 0, 0), (1, 0, 0, 4), None).is_ok());
    assert!(Arima::new(&y, (0, 0, 3), (0, 0, 1, 4), None).is_ok());
    // AR and MA are checked separately: an AR lag may equal a seasonal MA lag.
    assert!(new((4, 0, 0), (0, 0, 1, 4)).is_ok());
    assert!(new((0, 0, 4), (1, 0, 0, 4)).is_ok());
    // No seasonal AR (or MA) terms means nothing to overlap.
    assert!(new((6, 0, 6), (0, 1, 0, 4)).is_ok());
    // Huge orders stay an error, without overflow.
    assert!(new((usize::MAX, 0, 0), (usize::MAX, 0, 0, 2)).is_err());
}

/// statsmodels' `SARIMAXSpecification` rejects an `exog` column of nonzero constants when the
/// trend already includes a constant. `ARIMA` always passes its trend (default `'c'` without
/// integration), while `SARIMAX` has none by default.
#[test]
fn arima_and_sarimax_reject_constant_exog_beside_a_constant_trend() {
    let y = series(40);
    let ones = DMatrix::from_element(y.len(), 1, 1.0);
    let fives = DMatrix::from_element(y.len(), 1, 5.0);
    let tiny = DMatrix::from_element(y.len(), 1, 1e-12);
    let zeros = DMatrix::zeros(y.len(), 1);
    let ramp = DMatrix::from_fn(y.len(), 1, |i, _| i as f64);
    let ones_and_ramp = DMatrix::from_fn(y.len(), 2, |i, j| if j == 0 { i as f64 } else { 1.0 });
    let arima = |order, trend| Arima::new(&y, order, (0, 0, 0, 0), trend).unwrap();

    // The default trend is a constant without integration.
    assert!(arima((0, 0, 0), None).with_exog(&ones).is_err());
    assert!(arima((1, 0, 1), None).with_exog(&fives).is_err());
    assert!(arima((0, 0, 0), None).with_exog(&tiny).is_err());
    assert!(arima((0, 0, 0), None).with_exog(&ones_and_ramp).is_err());
    assert!(arima((0, 0, 0), Some(Trend::C)).with_exog(&ones).is_err());
    assert!(arima((0, 0, 0), Some(Trend::Ct)).with_exog(&ones).is_err());
    // Control: no constant in the trend.
    assert!(arima((0, 0, 0), Some(Trend::N)).with_exog(&ones).is_ok());
    assert!(arima((0, 0, 0), Some(Trend::T)).with_exog(&ones).is_ok());
    // With integration the default trend is none.
    assert!(arima((0, 1, 0), None).with_exog(&ones).is_ok());
    // Not a nonzero constant column.
    assert!(arima((0, 0, 0), None).with_exog(&ramp).is_ok());
    assert!(arima((0, 0, 0), None).with_exog(&zeros).is_ok());

    // Sarimax has no trend by default, so it accepts the column; with a constant trend it does not.
    let sarimax = |trend| Sarimax::new(&y, (0, 0, 0), (0, 0, 0, 0), trend).unwrap();
    assert!(sarimax(Trend::N).with_exog(&ones).is_ok());
    assert!(sarimax(Trend::T).with_exog(&ones).is_ok());
    assert!(sarimax(Trend::C).with_exog(&ones).is_err());
    assert!(sarimax(Trend::Ct).with_exog(&ones).is_err());
    assert!(sarimax(Trend::C).with_exog(&ramp).is_ok());
    assert!(sarimax(Trend::C).with_exog(&zeros).is_ok());
}

// ---------------------------------------------------------------------------
// AutoReg
// ---------------------------------------------------------------------------

#[test]
fn autoreg_rejects_invalid_input() {
    let y = series(30);
    assert!(AutoReg::new(&[], 1, Trend::C).is_err());
    assert!(AutoReg::new(&[], 0, Trend::C).is_err());
    assert!(AutoReg::new(&y, 30, Trend::C).is_err());
    assert!(AutoReg::new(&y, usize::MAX, Trend::C).is_err());
    assert!(
        AutoReg::new(&y, 20, Trend::C).is_err(),
        "more parameters than rows"
    );
    assert!(AutoReg::new(&with_nan(y.clone()), 1, Trend::C).is_err());
    assert!(AutoReg::new(&with_inf(y.clone()), 1, Trend::C).is_err());
    assert!(AutoReg::new(&y, 0, Trend::N).is_err(), "no parameters");
    assert!(AutoReg::with_lags(&y, &[0], Trend::C).is_err());
    assert!(AutoReg::with_lags(&y, &[1, 1], Trend::C).is_err());
    assert!(AutoReg::with_lags(&y, &[usize::MAX], Trend::C).is_err());
    let m = AutoReg::new(&y, 2, Trend::C).unwrap();
    assert!(m.clone().hold_back(1).is_err());
    assert!(m.clone().hold_back(usize::MAX).is_err());
    assert!(m.hold_back(30).is_err());
}

#[test]
fn autoreg_fit_rejects_exactly_fitted_series() {
    // A constant series: ssr = 0, statsmodels reports llf = +inf.
    assert!(
        AutoReg::new(&[2.0; 20], 1, Trend::C)
            .unwrap()
            .fit()
            .is_err()
    );
    // A single usable observation fits exactly, too.
    assert!(
        AutoReg::new(&[1.0, 2.0], 1, Trend::N)
            .unwrap()
            .fit()
            .is_err()
    );
    let r = AutoReg::new(&series(30), 1, Trend::C)
        .unwrap()
        .fit()
        .unwrap();
    assert!(r.llf.is_finite() && r.bse.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// acf / pacf
// ---------------------------------------------------------------------------

#[test]
fn acf_rejects_invalid_input() {
    let d = AcfOptions::default();
    assert!(acf(&[], &d).is_err());
    assert!(acf(&[1.0], &d).is_err());
    assert!(acf(&with_nan(series(20)), &d).is_err());
    assert!(acf(&with_inf(series(20)), &d).is_err());
    assert!(acf(&[3.0; 20], &d).is_err(), "constant series");
    assert!(acf(&series(20), &AcfOptions::new().nlags(20)).is_err());
    assert!(acf(&series(20), &AcfOptions::new().nlags(usize::MAX)).is_err());
    assert!(
        acf(&[1e300, -1e300, 1e300, -1e300], &d).is_err(),
        "overflow"
    );
    let r = acf(&series(20), &AcfOptions::new().nlags(19).alpha(0.05)).unwrap();
    assert!(r.acf.iter().all(|v| v.is_finite()));
    assert!(
        r.confint
            .unwrap()
            .iter()
            .all(|(a, b)| a.is_finite() && b.is_finite())
    );
}

#[test]
fn pacf_rejects_invalid_input() {
    for m in [
        PacfMethod::YwAdjusted,
        PacfMethod::YwMle,
        PacfMethod::Ols,
        PacfMethod::OlsInefficient,
        PacfMethod::OlsAdjusted,
    ] {
        assert!(pacf(&[], None, m, None).is_err(), "{m:?}");
        assert!(pacf(&[1.0, 2.0, 3.0], None, m, None).is_err(), "{m:?}");
        assert!(pacf(&with_nan(series(20)), None, m, None).is_err(), "{m:?}");
        assert!(pacf(&with_inf(series(20)), None, m, None).is_err(), "{m:?}");
        assert!(pacf(&[3.0; 20], None, m, None).is_err(), "{m:?} constant");
        assert!(pacf(&series(20), Some(11), m, None).is_err(), "{m:?} nlags");
        assert!(
            pacf(&series(20), Some(usize::MAX), m, None).is_err(),
            "{m:?} nlags"
        );
        let r = pacf(&series(20), Some(5), m, Some(0.05)).unwrap();
        assert!(r.pacf.iter().all(|v| v.is_finite()), "{m:?}");
    }
}

// ---------------------------------------------------------------------------
// Unit-root tests
// ---------------------------------------------------------------------------

#[test]
fn adfuller_rejects_invalid_input() {
    let regs = [
        AdfRegression::N,
        AdfRegression::C,
        AdfRegression::Ct,
        AdfRegression::Ctt,
    ];
    for reg in regs {
        let auto = Some(AutoLag::Aic);
        assert!(adfuller(&[], None, reg, auto).is_err(), "{reg:?} empty");
        assert!(
            adfuller(&[1.0, 2.0], None, reg, auto).is_err(),
            "{reg:?} short"
        );
        assert!(adfuller(&with_nan(series(50)), None, reg, auto).is_err());
        assert!(adfuller(&with_inf(series(50)), None, reg, auto).is_err());
        assert!(
            adfuller(&[2.0; 50], None, reg, auto).is_err(),
            "{reg:?} constant"
        );
        assert!(adfuller(&series(50), Some(usize::MAX), reg, auto).is_err());
        assert!(adfuller(&series(50), Some(25), reg, None).is_err());
        let r = adfuller(&series(50), None, reg, auto).unwrap();
        assert!(r.adfstat.is_finite() && r.pvalue.is_finite());
        assert!(r.critical_values.iter().all(|v| v.is_finite()));
    }
    for lag in [AutoLag::Aic, AutoLag::Bic, AutoLag::TStat] {
        assert!(adfuller(&[2.0; 50], None, AdfRegression::C, Some(lag)).is_err());
    }
    // A perfectly linear series is fitted exactly (statsmodels: NaN statistic).
    let line: Vec<f64> = (0..30).map(|t| t as f64).collect();
    assert!(adfuller(&line, Some(0), AdfRegression::C, None).is_err());
    // Zero residual degrees of freedom (statsmodels: NaN statistic).
    assert!(adfuller(&series(4), Some(1), AdfRegression::N, None).is_err());
}

#[test]
fn kpss_rejects_invalid_input() {
    for reg in [KpssRegression::C, KpssRegression::Ct] {
        for lags in [KpssLags::Auto, KpssLags::Legacy, KpssLags::Fixed(2)] {
            assert!(kpss(&[], reg, lags).is_err());
            assert!(kpss(&[1.0], reg, lags).is_err());
            assert!(kpss(&with_nan(series(30)), reg, lags).is_err());
            assert!(kpss(&with_inf(series(30)), reg, lags).is_err());
            assert!(
                kpss(&[5.0; 30], reg, lags).is_err(),
                "{reg:?} {lags:?} constant"
            );
            let r = kpss(&series(30), reg, lags).unwrap();
            assert!(r.stat.is_finite() && r.pvalue.is_finite());
        }
        assert!(kpss(&series(30), reg, KpssLags::Fixed(30)).is_err());
        assert!(kpss(&series(30), reg, KpssLags::Fixed(usize::MAX)).is_err());
    }
    // Two points are fitted exactly by constant and trend.
    assert!(kpss(&[1.0, 2.0], KpssRegression::Ct, KpssLags::Fixed(0)).is_err());
}

#[test]
fn mackinnon_functions_reject_invalid_input() {
    for reg in [
        AdfRegression::N,
        AdfRegression::C,
        AdfRegression::Ct,
        AdfRegression::Ctt,
    ] {
        assert!(mackinnonp(f64::NAN, reg).is_err());
        assert_eq!(mackinnonp(f64::INFINITY, reg).unwrap(), 1.0);
        assert_eq!(mackinnonp(f64::NEG_INFINITY, reg).unwrap(), 0.0);
        for n in [0.0, -5.0, f64::NAN, f64::NEG_INFINITY, 1e-300] {
            assert!(mackinnoncrit(reg, n).is_err(), "{reg:?} nobs={n}");
        }
        assert!(
            mackinnoncrit(reg, f64::INFINITY)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            mackinnoncrit(reg, 50.0)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

// ---------------------------------------------------------------------------
// Ljung-Box
// ---------------------------------------------------------------------------

#[test]
fn ljungbox_rejects_invalid_input() {
    let y = series(40);
    let all = [
        LjungBoxLags::Default,
        LjungBoxLags::UpTo(5),
        LjungBoxLags::List(vec![1, 3]),
        LjungBoxLags::Period(4),
        LjungBoxLags::Auto,
    ];
    for lags in &all {
        assert!(
            acorr_ljungbox(&[], lags, false, 0).is_err(),
            "{lags:?} empty"
        );
        assert!(
            acorr_ljungbox(&[1.0], lags, false, 0).is_err(),
            "{lags:?} one"
        );
        assert!(acorr_ljungbox(&with_nan(y.clone()), lags, true, 0).is_err());
        assert!(acorr_ljungbox(&with_inf(y.clone()), lags, true, 0).is_err());
        assert!(
            acorr_ljungbox(&[1.5; 40], lags, true, 0).is_err(),
            "{lags:?} constant"
        );
        let r = acorr_ljungbox(&y, lags, true, 0).unwrap();
        assert!(r.lb_stat.iter().all(|v| v.is_finite()));
        assert!(r.lb_pvalue.iter().all(|v| v.is_finite()));
    }
    let bad = [
        LjungBoxLags::UpTo(0),
        LjungBoxLags::UpTo(40),
        LjungBoxLags::UpTo(usize::MAX),
        LjungBoxLags::List(vec![]),
        LjungBoxLags::List(vec![0, 2]),
        LjungBoxLags::List(vec![40]),
        LjungBoxLags::List(vec![usize::MAX]),
        LjungBoxLags::Period(0),
        LjungBoxLags::Period(1),
    ];
    for lags in &bad {
        assert!(acorr_ljungbox(&y, lags, false, 0).is_err(), "{lags:?}");
    }
    // Default lags of a series with fewer than five observations are empty.
    assert!(acorr_ljungbox(&[1.0, 2.0, 0.5, 3.0], &LjungBoxLags::Default, false, 0).is_err());
    // A huge period saturates instead of overflowing.
    assert!(acorr_ljungbox(&y, &LjungBoxLags::Period(usize::MAX), false, 0).is_ok());
    // model_df >= lag gives NaN p-values, as in statsmodels, and is documented.
    let r = acorr_ljungbox(&y, &LjungBoxLags::UpTo(3), false, 5).unwrap();
    assert!(r.lb_pvalue.iter().all(|v| v.is_nan()));
}

// ---------------------------------------------------------------------------
// Sweep over degenerate inputs
// ---------------------------------------------------------------------------

fn degenerate_series(n: usize) -> Vec<Vec<f64>> {
    let rnd = series(n);
    let mut with_missing = rnd.clone();
    if n > 2 {
        with_missing[n / 2] = f64::NAN;
    }
    vec![
        rnd.clone(),
        vec![3.0; n],
        vec![0.0; n],
        (0..n).map(|t| t as f64).collect(),
        rnd.iter().map(|v| v * 1e150).collect(),
        rnd.iter().map(|v| v * 1e-150).collect(),
        with_missing,
        vec![f64::NAN; n],
        (0..n)
            .map(|t| if t % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    ]
}

fn assert_finite(what: &str, v: &[f64]) {
    assert!(v.iter().all(|x| x.is_finite()), "{what}: {v:?}");
}

/// Every function either returns `Err` or returns finite numbers, and none
/// panics, on empty, tiny, constant, linear, overflowing and NaN series.
#[test]
fn degenerate_series_never_panic_or_return_non_finite() {
    let regs = [
        AdfRegression::N,
        AdfRegression::C,
        AdfRegression::Ct,
        AdfRegression::Ctt,
    ];
    for n in 0..14 {
        for y in degenerate_series(n) {
            let tag = format!("n={n} y={y:?}");
            for nlags in [None, Some(0), Some(1), Some(3), Some(100)] {
                for alpha in [None, Some(0.05)] {
                    let mut o = AcfOptions::new();
                    o.nlags = nlags;
                    o.alpha = alpha;
                    if let Ok(r) = acf(&y, &o) {
                        assert_finite(&tag, &r.acf);
                    }
                    for m in [PacfMethod::YwAdjusted, PacfMethod::Ols, PacfMethod::YwMle] {
                        if let Ok(r) = pacf(&y, nlags, m, alpha) {
                            assert_finite(&tag, &r.pacf);
                        }
                    }
                }
            }
            for reg in regs {
                for maxlag in [None, Some(0), Some(2), Some(50)] {
                    for al in [
                        None,
                        Some(AutoLag::Aic),
                        Some(AutoLag::Bic),
                        Some(AutoLag::TStat),
                    ] {
                        if let Ok(r) = adfuller(&y, maxlag, reg, al) {
                            assert_finite(&tag, &[r.adfstat, r.pvalue]);
                            assert_finite(&tag, &r.critical_values);
                        }
                    }
                }
            }
            for reg in [KpssRegression::C, KpssRegression::Ct] {
                for l in [
                    KpssLags::Auto,
                    KpssLags::Legacy,
                    KpssLags::Fixed(0),
                    KpssLags::Fixed(3),
                ] {
                    if let Ok(r) = kpss(&y, reg, l) {
                        assert_finite(&tag, &[r.stat, r.pvalue]);
                    }
                }
            }
            for lags in [
                LjungBoxLags::Default,
                LjungBoxLags::UpTo(4),
                LjungBoxLags::List(vec![2, 5]),
                LjungBoxLags::Period(3),
                LjungBoxLags::Auto,
            ] {
                if let Ok(r) = acorr_ljungbox(&y, &lags, true, 0) {
                    assert_finite(&tag, &r.lb_stat);
                    assert_finite(&tag, &r.lb_pvalue);
                }
            }
            for lags in 0..4 {
                for tr in [Trend::N, Trend::C, Trend::T, Trend::Ct] {
                    let Ok(m) = AutoReg::new(&y, lags, tr) else {
                        continue;
                    };
                    if let Ok(r) = m.fit() {
                        assert_finite(&tag, r.params.as_slice());
                        assert_finite(&tag, r.bse.as_slice());
                        assert_finite(&tag, &[r.llf, r.aic, r.bic, r.hqic, r.sigma2]);
                        assert_finite(&tag, &r.forecast(3).unwrap());
                    }
                }
            }
            if n <= 6 {
                sarimax_sweep(&y, &tag);
            }
        }
    }
}

fn sarimax_sweep(y: &[f64], tag: &str) {
    for order in [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 1, 1), (0, 2, 1)] {
        for seas in [(0, 0, 0, 0), (1, 1, 0, 3)] {
            for (concentrate, measurement, stationary) in [
                (false, false, true),
                (true, false, true),
                (false, true, false),
                (true, true, false),
            ] {
                let Ok(m) = Sarimax::new(y, order, seas, Trend::C) else {
                    continue;
                };
                let m = m
                    .concentrate_scale(concentrate)
                    .measurement_error(measurement)
                    .enforce_stationarity(stationary);
                let k = m.k_params();
                let mut p = vec![0.1; k];
                if !concentrate {
                    p[k - 1] = 1.0;
                }
                for params in [
                    p,
                    vec![f64::NAN; k],
                    vec![1e300; k],
                    vec![-1.0; k],
                    vec![0.0; k],
                ] {
                    if let Ok(v) = m.loglike(&params) {
                        assert!(v.is_finite(), "{tag} {order:?} {seas:?}");
                    }
                    let _ = m.score_obs(&params);
                    let _ = m.untransform_params(&params);
                    let _ = m.transform_params(&params);
                    if let Ok(r) = m.results_at(&params) {
                        assert_finite(tag, &[r.llf, r.aic, r.bic, r.hqic, r.sigma2, r.scale]);
                        assert_finite(tag, &r.fittedvalues);
                        if let Ok(f) = r.get_forecast(3) {
                            assert_finite(tag, &f.predicted_mean);
                            assert_finite(tag, &f.var_pred_mean);
                        }
                    }
                }
                if let Ok(r) = m.fit() {
                    assert_finite(tag, &[r.llf, r.aic, r.bic, r.hqic, r.sigma2, r.scale]);
                    assert_finite(tag, r.params.as_slice());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// hpfilter
// ---------------------------------------------------------------------------

#[test]
fn hpfilter_rejects_too_few_observations() {
    // statsmodels raises for 0 and 1 observations; for 2 it returns the trend x, which is no
    // filter at all, and the issue asks for an error from 2 down.
    for n in 0..3 {
        assert!(hpfilter(&series(n), 1600.0).is_err(), "n = {n}");
    }
    assert!(hpfilter(&series(3), 1600.0).is_ok());
}

#[test]
fn hpfilter_rejects_non_finite_values() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = series(10);
        x[4] = bad;
        assert!(hpfilter(&x, 1600.0).is_err(), "{bad}");
    }
    assert!(hpfilter(&with_nan(series(10)), 1600.0).is_err());
    assert!(hpfilter(&with_inf(series(10)), 1600.0).is_err());
}

#[test]
fn hpfilter_rejects_invalid_lamb() {
    for bad in [-1.0, -1e-300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(hpfilter(&series(10), bad).is_err(), "{bad}");
    }
    // Negative zero is zero.
    let (_, trend) = hpfilter(&series(10), -0.0).unwrap();
    assert_eq!(trend, series(10));
    // Zero is a valid lamb: the trend is the series.
    let (cycle, trend) = hpfilter(&series(10), 0.0).unwrap();
    assert_eq!(trend, series(10));
    assert!(cycle.iter().all(|c| *c == 0.0));
}

#[test]
fn hpfilter_never_returns_non_finite_values() {
    // A lamb near the top of the range overflows the system matrix; that is an error, not NaN.
    for lamb in [1e300, 1e307, f64::MAX] {
        if let Ok((cycle, trend)) = hpfilter(&series(12), lamb) {
            assert_finite("hpfilter", &cycle);
            assert_finite("hpfilter", &trend);
        }
    }
    // The trend of values near f64::MAX is finite here but overshoots the range of x, so
    // `x - trend` overflows: an error, not an infinite cycle.
    let edge: Vec<f64> = [0.9080919050092662, -0.9689351935382822, 0.6955965470096515]
        .iter()
        .map(|v| v * f64::MAX)
        .collect();
    assert!(hpfilter(&edge, 1.0).is_err());
    // Large values of x with a large lamb stay finite or error out.
    let big: Vec<f64> = series(12).iter().map(|v| v * 1e300).collect();
    if let Ok((cycle, trend)) = hpfilter(&big, 1e10) {
        assert_finite("hpfilter big", &cycle);
        assert_finite("hpfilter big", &trend);
    }
}

/// Issue #89: the terms of the log-likelihood are finite but their sum overflows. statsmodels
/// returns `-inf` (and `inf` information criteria); an `Ok` here must be finite.
#[test]
fn sarimax_rejects_an_overflowing_total_log_likelihood() {
    // Each of the six terms is about -5e307, the sum is -3e308 < -f64::MAX.
    let y = [1e154, -1e154, 1e154, -1e154, 1e154, -1e154];
    let m = Sarimax::new(&y, (0, 0, 0), (0, 0, 0, 0), Trend::N).unwrap();
    let obs = m.loglikeobs(&[1.0]).unwrap();
    assert!(obs.iter().all(|v| v.is_finite() && *v < -1e307));
    assert!(m.loglike(&[1.0]).is_err());
    assert!(m.results_at(&[1.0]).is_err());
    assert!(m.fit().is_err());
    // The same through ARIMA, which wraps the model.
    let a = Arima::new(&y, (0, 0, 0), (0, 0, 0, 0), Some(Trend::N)).unwrap();
    assert!(a.model().loglike(&[1.0]).is_err());
    assert!(a.results_at(&[1.0]).is_err());
    assert!(a.fit().is_err());
}

/// Issue #89: `llf` is finite but `-2 llf + 2 k` overflows, so `aic`, `bic` and `hqic` would be
/// infinite (`|llf|` above `f64::MAX / 2`).
#[test]
fn sarimax_rejects_overflowing_information_criteria() {
    // Two terms of about -5e307: llf = -1e308 is finite, aic = 2e308 is not.
    let y = [1e154, -1e154];
    let m = Sarimax::new(&y, (0, 0, 0), (0, 0, 0, 0), Trend::N).unwrap();
    let llf = m.loglike(&[1.0]).unwrap();
    assert!(llf.is_finite() && llf.abs() > f64::MAX / 2.0);
    assert!(m.results_at(&[1.0]).is_err());
    let a = Arima::new(&y, (0, 0, 0), (0, 0, 0, 0), Some(Trend::N)).unwrap();
    assert!(a.results_at(&[1.0]).is_err());
}

/// `fit_from` at a start where the search cannot move (the gradient overflows) ends at the start;
/// its result must be checked like `results_at`.
#[test]
fn sarimax_fit_from_never_returns_infinite_criteria() {
    for y in [
        vec![1e154, -1e154],
        vec![0.9e154, 0.9e154, -0.9e154, 0.9e154],
    ] {
        let m = Sarimax::new(&y, (0, 0, 0), (0, 0, 0, 0), Trend::N).unwrap();
        // Finite llf of about -1e308 / -1.6e308 here.
        assert!(m.loglike(&[1.0]).is_ok());
        assert!(m.fit_from(&[1.0]).is_err());
    }
}

/// A fit on data of a huge scale, whose likelihood is finite at the optimum, still succeeds
/// with finite criteria (trial points of the search may overflow; they are stepped back from).
#[test]
fn sarimax_fit_on_huge_scale_data_stays_finite() {
    let y: Vec<f64> = series(40).iter().map(|v| v * 1e150).collect();
    for order in [(0, 0, 0), (1, 0, 0), (0, 0, 1)] {
        let r = Sarimax::new(&y, order, (0, 0, 0, 0), Trend::C)
            .unwrap()
            .fit()
            .unwrap_or_else(|e| panic!("{order:?}: {e}"));
        assert!(r.llf.is_finite() && r.aic.is_finite() && r.bic.is_finite() && r.hqic.is_finite());
    }
}

// ---------------------------------------------------------------------------
// seasonal_decompose
// ---------------------------------------------------------------------------

/// A positive series with a seasonal pattern of period 4.
fn seasonal_series(n: usize) -> Vec<f64> {
    (0..n)
        .map(|t| {
            10.0 + 0.1 * t as f64 + [1.0, -2.0, 0.5, 0.5][t % 4] + (t as f64 * 1.3).sin() * 0.1
        })
        .collect()
}

fn decompose(
    x: &[f64],
    period: usize,
    opts: &SeasonalDecomposeOptions,
) -> ferrometrics::Result<()> {
    seasonal_decompose(x, period, opts).map(|_| ())
}

#[test]
fn seasonal_decompose_rejects_small_periods() {
    let x = seasonal_series(24);
    let opts = SeasonalDecomposeOptions::new();
    for period in [0, 1] {
        assert!(decompose(&x, period, &opts).is_err(), "period = {period}");
    }
    assert!(decompose(&x, 2, &opts).is_ok());
}

#[test]
fn seasonal_decompose_needs_two_complete_cycles() {
    let opts = SeasonalDecomposeOptions::new();
    assert!(decompose(&seasonal_series(7), 4, &opts).is_err());
    assert!(decompose(&seasonal_series(8), 4, &opts).is_ok());
    assert!(decompose(&[], 4, &opts).is_err());
    // A period that would overflow `2 * period`.
    assert!(decompose(&seasonal_series(8), usize::MAX, &opts).is_err());
    assert!(decompose(&seasonal_series(8), usize::MAX / 2 + 1, &opts).is_err());
}

#[test]
fn seasonal_decompose_rejects_non_finite_values() {
    let opts = SeasonalDecomposeOptions::new();
    for model in [DecomposeModel::Additive, DecomposeModel::Multiplicative] {
        let opts = opts.clone().model(model);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = seasonal_series(24);
            x[5] = bad;
            assert!(decompose(&x, 4, &opts).is_err(), "{model:?} {bad}");
        }
    }
}

#[test]
fn seasonal_decompose_multiplicative_needs_positive_values() {
    let opts = SeasonalDecomposeOptions::new().model(DecomposeModel::Multiplicative);
    for bad in [0.0, -1.0, -0.0, -f64::MIN_POSITIVE] {
        let mut x = seasonal_series(24);
        x[10] = bad;
        assert!(decompose(&x, 4, &opts).is_err(), "{bad}");
    }
    // The additive model accepts them.
    let mut x = seasonal_series(24);
    x[10] = -1.0;
    assert!(decompose(&x, 4, &SeasonalDecomposeOptions::new()).is_ok());
}

#[test]
fn seasonal_decompose_rejects_bad_filters() {
    let x = seasonal_series(24);
    let base = SeasonalDecomposeOptions::new();
    // Longer than the series (statsmodels fails with a broadcasting error), empty, non-finite.
    assert!(decompose(&x, 4, &base.clone().filt(vec![1.0 / 25.0; 25])).is_err());
    assert!(
        decompose(
            &x,
            4,
            &base.clone().filt(vec![1.0 / 30.0; 30]).two_sided(false)
        )
        .is_err()
    );
    assert!(decompose(&x, 4, &base.clone().filt(vec![])).is_err());
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(decompose(&x, 4, &base.clone().filt(vec![0.25, bad, 0.25])).is_err());
    }
}

#[test]
fn seasonal_decompose_rejects_a_filter_that_leaves_a_phase_empty() {
    // 24 observations and a filter of 17 leave 8 trend values; with period 12, four phases of
    // the cycle have no value, and statsmodels returns NaN for the whole seasonal component.
    let x = seasonal_series(24);
    let opts = SeasonalDecomposeOptions::new().filt(vec![1.0 / 17.0; 17]);
    assert!(decompose(&x, 12, &opts).is_err());
    // With extrapolation no NaN is left, and the same call works.
    assert!(
        decompose(
            &x,
            12,
            &opts.clone().extrapolate_trend(ExtrapolateTrend::Points(3))
        )
        .is_ok()
    );
    // A filter as long as the series leaves one trend value.
    let opts = SeasonalDecomposeOptions::new().filt(vec![1.0 / 24.0; 24]);
    assert!(decompose(&x, 12, &opts).is_err());
}

#[test]
fn seasonal_decompose_extrapolation_needs_two_trend_values() {
    // Filters of 24 and 23 on 24 observations leave 1 and 2 values; statsmodels fits no point
    // (and returns zeros) for the first.
    let x = seasonal_series(24);
    let one = SeasonalDecomposeOptions::new()
        .filt(vec![1.0 / 24.0; 24])
        .extrapolate_trend(ExtrapolateTrend::Points(2));
    assert!(decompose(&x, 12, &one).is_err());
    assert!(decompose(&x, 12, &one.clone().two_sided(false)).is_err());
    let two = SeasonalDecomposeOptions::new()
        .filt(vec![1.0 / 23.0; 23])
        .extrapolate_trend(ExtrapolateTrend::Points(2));
    assert!(decompose(&x, 12, &two).is_ok());
}

#[test]
fn seasonal_decompose_rejects_results_that_are_not_finite() {
    // A trend of exactly 0 in the multiplicative model: the filter [1, -1] on a constant series.
    let opts = SeasonalDecomposeOptions::new()
        .model(DecomposeModel::Multiplicative)
        .filt(vec![1.0, -1.0]);
    assert!(decompose(&[2.0; 24], 4, &opts).is_err());
    // Overflow in the convolution and in the seasonal means.
    let opts = SeasonalDecomposeOptions::new().filt(vec![1e300]);
    assert!(decompose(&[1e10; 24], 4, &opts).is_err());
    // `x - trend` overflows (the trend of the filter [-1] is -x), and so does the sum of the
    // period averages (each is 1.5e308) while every value is finite.
    let opts = SeasonalDecomposeOptions::new().filt(vec![-1.0]);
    assert!(decompose(&[f64::MAX; 24], 4, &opts).is_err());
    let opts = SeasonalDecomposeOptions::new().filt(vec![-0.5]);
    assert!(decompose(&[1e308; 24], 4, &opts).is_err());
}

#[test]
fn seasonal_decompose_ok_results_are_finite_except_at_the_ends() {
    let x = seasonal_series(30);
    for model in [DecomposeModel::Additive, DecomposeModel::Multiplicative] {
        for period in [2, 3, 4, 7, 15] {
            for two_sided in [true, false] {
                for extra in [
                    ExtrapolateTrend::Points(0),
                    ExtrapolateTrend::Points(1),
                    ExtrapolateTrend::Points(usize::MAX),
                    ExtrapolateTrend::Freq,
                ] {
                    let opts = SeasonalDecomposeOptions::new()
                        .model(model)
                        .two_sided(two_sided)
                        .extrapolate_trend(extra);
                    let r = seasonal_decompose(&x, period, &opts).unwrap();
                    assert_eq!(r.nobs, 30);
                    assert!(r.seasonal.iter().all(|v| v.is_finite()));
                    let nan = r.trend.iter().filter(|v| v.is_nan()).count();
                    assert_eq!(nan, r.resid.iter().filter(|v| v.is_nan()).count());
                    if extra != ExtrapolateTrend::Points(0) {
                        assert_eq!(nan, 0, "{model:?} {period} {two_sided} {extra:?}");
                    }
                    assert!(
                        r.trend
                            .iter()
                            .chain(&r.resid)
                            .all(|v| v.is_nan() || v.is_finite())
                    );
                    assert!(
                        r.resid
                            .iter()
                            .chain(&r.trend)
                            .filter(|v| v.is_infinite())
                            .count()
                            == 0
                    );
                }
            }
        }
    }
}

/// Two deterministic, non-constant columns.
fn granger_x(n: usize) -> DMatrix<f64> {
    let a = series(n);
    DMatrix::from_fn(n, 2, |i, j| {
        if j == 0 {
            a[i]
        } else {
            ((i * 31) % 17) as f64 + (i as f64 * 0.7).cos()
        }
    })
}

#[test]
fn grangercausalitytests_rejects_invalid_input() {
    let x = granger_x(40);
    let ok = |x: &DMatrix<f64>, lags: GrangerLags| grangercausalitytests(x, &lags, true);
    assert!(ok(&x, GrangerLags::UpTo(2)).is_ok());

    // A column count other than 2.
    assert!(ok(&x.columns(0, 1).into_owned(), GrangerLags::UpTo(1)).is_err());
    assert!(
        ok(
            &DMatrix::from_fn(40, 3, |i, j| x[(i, j % 2)] + j as f64 * i as f64),
            GrangerLags::UpTo(1)
        )
        .is_err()
    );
    assert!(ok(&DMatrix::zeros(0, 0), GrangerLags::UpTo(1)).is_err());

    // maxlag below 1, an empty list, a list with a 0.
    assert!(ok(&x, GrangerLags::UpTo(0)).is_err());
    assert!(ok(&x, GrangerLags::List(vec![])).is_err());
    assert!(ok(&x, GrangerLags::List(vec![1, 0])).is_err());

    // The sample must have more than 3 * maxlag + 1 rows: 40 rows allow 12, not 13.
    assert!(ok(&x, GrangerLags::UpTo(12)).is_ok());
    assert!(ok(&x, GrangerLags::UpTo(13)).is_err());
    assert!(ok(&x, GrangerLags::List(vec![1, 13])).is_err());
    assert!(ok(&x, GrangerLags::UpTo(usize::MAX)).is_err());
    assert!(ok(&granger_x(4), GrangerLags::UpTo(1)).is_err());
    assert!(ok(&granger_x(5), GrangerLags::UpTo(1)).is_ok());

    // NaN and infinity.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for column in 0..2 {
            let mut y = x.clone();
            y[(7, column)] = bad;
            assert!(
                ok(&y, GrangerLags::UpTo(2)).is_err(),
                "{bad} in column {column}"
            );
        }
    }

    // addconst = false: NotImplementedError in statsmodels 0.14.6.
    assert!(grangercausalitytests(&x, &GrangerLags::UpTo(2), false).is_err());
}

#[test]
fn grangercausalitytests_rejects_constant_columns_and_perfect_fits() {
    let x = granger_x(40);
    let ok = |x: &DMatrix<f64>| grangercausalitytests(x, &GrangerLags::UpTo(2), true);
    for (column, value) in [(0, 3.0), (1, 3.0), (0, 0.0), (1, 0.0)] {
        let mut y = x.clone();
        y.set_column(column, &nalgebra::DVector::from_element(40, value));
        assert!(ok(&y).is_err(), "constant {value} in column {column}");
    }
    // Constant over the sample of a lag only: the lag-k columns of column 1 start at row
    // `lag - k`, so lags 1 and 2 still see the 9.0 of the first two rows, lag 3 does not.
    let mut y = x.clone();
    for i in 0..40 {
        y[(i, 1)] = if i < 2 { 9.0 } else { 5.0 };
    }
    assert!(ok(&y).is_ok());
    assert!(grangercausalitytests(&y, &GrangerLags::UpTo(3), true).is_err());
    assert!(grangercausalitytests(&y, &GrangerLags::List(vec![1, 3]), true).is_err());
    // A perfect fit: the first series is a function of its own lag.
    let perfect = DMatrix::from_fn(40, 2, |i, j| if j == 0 { (i * i) as f64 } else { i as f64 });
    assert!(ok(&perfect).is_err());
}
