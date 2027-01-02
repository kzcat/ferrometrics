//! Time series: acf, pacf, adfuller, kpss, Ljung-Box, AutoReg.

use ferrometrics::Error;
use ferrometrics::tsa::{
    AcfOptions, AdfRegression, AutoLag, AutoReg, DecomposeModel, ExtrapolateTrend, GrangerLags,
    KpssLags, KpssRegression, LjungBoxLags, PacfMethod, SeasonalDecomposeOptions, Trend, acf,
    acorr_ljungbox, adfuller, grangercausalitytests, hpfilter, kpss, pacf, seasonal_decompose,
};
use serde_json::Value;

use super::common::{Case, Handler, Out, TOL, clamp_tol, cond_tol, max_abs};

pub const HANDLERS: &[(&str, Handler)] = &[
    ("acf", acf_h),
    ("pacf", pacf_h),
    ("adfuller", adf_h),
    ("kpss", kpss_h),
    ("ljungbox", lb_h),
    ("autoreg", ar_h),
    ("hpfilter", hp_h),
    ("seasonal_decompose", sd_h),
    ("granger", granger_h),
    ("arima", ss_h),
    ("sarimax", ss_h),
];

/// Autocovariances and everything computed from them take the mean out first: the error of a
/// series with a large mean relative to its spread grows like `eps * (mean / sd)^2`.
fn series_tol(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    if sd > 0.0 {
        (TOL * (1.0 + (mean / sd).powi(2))).min(0.5)
    } else {
        TOL
    }
}

fn opt_usize(c: &Case, k: &str) -> Option<usize> {
    c.opt_usize(k)
}

fn acf_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let tol = clamp_tol(series_tol(&x));
    let mut opts = AcfOptions::new()
        .adjusted(c.bool("adjusted"))
        .bartlett_confint(c.bool("bartlett_confint"));
    opts.nlags = opt_usize(c, "nlags");
    opts.alpha = c.opt_f64("alpha");
    let r = acf(&x, &opts)?;
    let mut o = Out::new();
    o.push("acf", r.acf.iter().copied(), tol);
    if let Some(ci) = &r.confint {
        o.push("ci_lower", ci.iter().map(|p| p.0), tol);
        o.push("ci_upper", ci.iter().map(|p| p.1), tol);
    }
    Ok(o)
}

fn pacf_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let method = match c.str("method") {
        "ywadjusted" => PacfMethod::YwAdjusted,
        "ywm" => PacfMethod::YwMle,
        "ols" => PacfMethod::Ols,
        "ols-inefficient" => PacfMethod::OlsInefficient,
        "ols-adjusted" => PacfMethod::OlsAdjusted,
        m => panic!("method {m}"),
    };
    let r = pacf(&x, opt_usize(c, "nlags"), method, c.opt_f64("alpha"))?;
    // OLS-based methods solve a regression per lag: condition numbers of lagged designs
    // amplify the difference; Yule-Walker ones are closed-form recursions.
    let tol = clamp_tol(
        series_tol(&x)
            * if c.str("method").starts_with("ols") {
                10.0
            } else {
                1.0
            },
    );
    let mut o = Out::new();
    o.push("pacf", r.pacf.iter().copied(), tol);
    if let Some(ci) = &r.confint {
        o.push("ci_lower", ci.iter().map(|p| p.0), tol);
        o.push("ci_upper", ci.iter().map(|p| p.1), tol);
    }
    Ok(o)
}

fn adf_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let reg = match c.str("regression") {
        "n" => AdfRegression::N,
        "c" => AdfRegression::C,
        "ct" => AdfRegression::Ct,
        _ => AdfRegression::Ctt,
    };
    let autolag = match c.get("autolag").as_str() {
        None => None,
        Some("AIC") => Some(AutoLag::Aic),
        Some("BIC") => Some(AutoLag::Bic),
        Some(_) => Some(AutoLag::TStat),
    };
    let r = adfuller(&x, opt_usize(c, "maxlag"), reg, autolag)?;
    let tol = clamp_tol(series_tol(&x) * 10.0);
    let mut o = Out::new();
    // The p-value is a smooth function of the statistic with slope up to ~1.
    o.scalar("adfstat", r.adfstat, tol)
        .push_abs("pvalue", [r.pvalue], tol, 1e-12)
        .scalar("usedlag", r.usedlag as f64, 0.0)
        .scalar("nobs", r.nobs as f64, 0.0)
        .push("crit", r.critical_values.iter().copied(), TOL);
    if let Some(ic) = r.icbest {
        o.scalar("icbest", ic, tol);
    }
    Ok(o)
}

fn kpss_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let reg = if c.str("regression") == "c" {
        KpssRegression::C
    } else {
        KpssRegression::Ct
    };
    let nl = match c.get("nlags") {
        Value::String(s) if s == "auto" => KpssLags::Auto,
        Value::String(s) if s == "legacy" => KpssLags::Legacy,
        v => KpssLags::Fixed(v.as_u64().unwrap() as usize),
    };
    let r = kpss(&x, reg, nl)?;
    let tol = clamp_tol(series_tol(&x) * 10.0);
    let mut o = Out::new();
    o.scalar("stat", r.stat, tol)
        .push_abs("pvalue", [r.pvalue], tol, 1e-12)
        .scalar("lags", r.lags as f64, 0.0)
        .push("crit", r.crit.iter().copied(), TOL);
    Ok(o)
}

fn lb_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let lags = match c.str("mode") {
        "default" => LjungBoxLags::Default,
        "int" => LjungBoxLags::UpTo(c.usize("lags")),
        "list" => LjungBoxLags::List(
            c.get("lags")
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect(),
        ),
        "period" => LjungBoxLags::Period(c.usize("period")),
        _ => LjungBoxLags::Auto,
    };
    let r = acorr_ljungbox(&x, &lags, c.bool("boxpierce"), c.usize("model_df"))?;
    let tol = clamp_tol(series_tol(&x) * 10.0);
    let mut o = Out::new();
    o.push("lags", r.lags.iter().map(|l| *l as f64), 0.0).push(
        "lb_stat",
        r.lb_stat.iter().copied(),
        tol,
    );
    let pmax = max_abs(&r.lb_stat);
    o.push_abs(
        "lb_pvalue",
        r.lb_pvalue.iter().copied(),
        clamp_tol(tol * (1.0 + pmax)),
        1e-300,
    );
    if let (Some(s), Some(p)) = (&r.bp_stat, &r.bp_pvalue) {
        o.push("bp_stat", s.iter().copied(), tol);
        o.push_abs(
            "bp_pvalue",
            p.iter().copied(),
            clamp_tol(tol * (1.0 + pmax)),
            1e-300,
        );
    }
    Ok(o)
}

fn ar_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let trend = match c.str("trend") {
        "n" => Trend::N,
        "c" => Trend::C,
        "t" => Trend::T,
        _ => Trend::Ct,
    };
    let mut model = match c.get("lags") {
        Value::Array(a) => {
            let lags: Vec<usize> = a.iter().map(|v| v.as_u64().unwrap() as usize).collect();
            AutoReg::with_lags(&x, &lags, trend)?
        }
        v => AutoReg::new(&x, v.as_u64().unwrap() as usize, trend)?,
    };
    if let Some(h) = opt_usize(c, "hold_back") {
        model = model.hold_back(h)?;
    }
    let r = model.fit()?;
    let steps = c.usize("steps");
    let tol = clamp_tol(series_tol(&x) * 10.0);
    let (lo, hi) = r.conf_int(0.05)?;
    let pmax = max_abs(r.params.as_slice());
    let ymax = max_abs(&x);
    let mut o = Out::new();
    o.push_abs("params", r.params.iter().copied(), tol, tol * pmax)
        .push("bse", r.bse.iter().copied(), tol)
        .push_abs(
            "pvalues",
            r.pvalues.iter().copied(),
            clamp_tol(tol * 100.0),
            1e-12,
        )
        .push("conf_int_lower", lo.iter().copied(), tol)
        .with_abs_each(
            r.params
                .iter()
                .zip(r.bse.iter())
                .map(|(b, s)| tol * (b.abs() + 2.0 * s))
                .collect(),
        )
        .push("conf_int_upper", hi.iter().copied(), tol)
        .with_abs_each(
            r.params
                .iter()
                .zip(r.bse.iter())
                .map(|(b, s)| tol * (b.abs() + 2.0 * s))
                .collect(),
        )
        .scalar("llf", r.llf, tol)
        .scalar("aic", r.aic, tol)
        .scalar("bic", r.bic, tol)
        .scalar("hqic", r.hqic, tol)
        .scalar("sigma2", r.sigma2, tol)
        .scalar("nobs", r.nobs as f64, 0.0)
        .scalar("df_model", r.df_model as f64, 0.0)
        .scalar("df_resid", r.df_resid as f64, 0.0)
        // fitted and predicted values are accurate relative to the size of the series
        .push_abs(
            "fittedvalues",
            r.fittedvalues.iter().copied(),
            tol,
            tol * ymax,
        )
        .push_abs(
            "forecast",
            r.forecast(steps)?.iter().copied(),
            tol,
            tol * ymax,
        )
        .push_abs(
            "predict",
            r.predict(0, x.len() + steps - 1)?.iter().copied(),
            tol,
            tol * ymax,
        );
    Ok(o)
}

// ------------------------------------------------------------------ ARIMA / SARIMAX

use ferrometrics::tsa::{Arima, Sarimax, SarimaxResults};

fn sm_trend(s: &str) -> Trend {
    match s {
        "n" => Trend::N,
        "c" => Trend::C,
        "t" => Trend::T,
        _ => Trend::Ct,
    }
}

/// Per-observation values in models with more than one diffuse state (seasonal differencing or
/// d >= 2): the approximate diffuse prior (variance 1e6) makes the early filter steps
/// ill-conditioned, and any two float64 implementations differ there by rounding alone
/// (see `DIFFUSE_OBS_ABS` in tests/parity_tsa_arima.rs, checked against mpmath).
const DIFFUSE_OBS_ABS: f64 = 1e-6;
/// Strict layer: same likelihood, same parameters, so only rounding differs.
const STRICT: f64 = 1e-7;
/// Log-likelihood of Rust's own fit may be below the better statsmodels fit by this much
/// (relative): the optimizers stop at slightly different points of a flat likelihood.
///
/// Not 1e-6 as in `parity_tsa_arima.rs`, which has hand-picked well-behaved series: on random
/// short series (n < 100, MA(2) with d = 2, ARMA(2,2)) L-BFGS-B ends on a different point of a
/// ridge or in a different local maximum. Observed gaps to statsmodels' fit: 1.1e-3 (SARIMAX
/// (0,2,2), n = 61, -476.39 vs -475.84) and 1.1e-2 (ARIMA(1,1,2), n = 44, -69.50 vs -68.76) in
/// 2 of 400 cases. That is an open optimizer weakness (see tools/differential/findings), not a
/// likelihood discrepancy: layer 1 evaluates the same likelihood at statsmodels' parameters.
/// This bound only catches fits that are far off.
const E2E_LLF: f64 = 2e-2;
/// Relative error of statsmodels' OPG scores, about 1.6e-8 in the 50-digit check described at
/// `PVALUE_TOL` in tests/parity_tsa_arima.rs.
const SCORE_REL_ERR: f64 = 2e-8;
/// Against the tight fit: see `llf_gap_tight` in `ss_h`.
const E2E_TIGHT: f64 = E2E_LLF;
/// Near the stationarity or invertibility boundary (`e2e_boundary`) our fit may be below
/// statsmodels' default fit by this much (relative) before the case fails: a bound on
/// catastrophic gaps only, since local optimizers end at different points there.
///
/// Measured on the CI inputs of seeds 20261221, 20261224 and 20261225 (arima and sarimax,
/// 2,400 cases): of the 467 boundary fits that are not gray, the largest gap is 7.7e-10 (seed
/// 20261221, sarimax index 38). Gray boundary cases, where statsmodels' numbers are not a
/// reference, reach 117 (statsmodels' llf is 0.0 at a point it cannot initialize). The largest
/// boundary gap on record is 3.4e-2 (seed 20261219, arima index 311, before the line search of
/// scipy was ported; findings (d)), so the bound is three times that. The fit this catches is
/// seed 20261225, arima index 213 (issue #104): llf -103146 against statsmodels' 482.74, a gap
/// of 214.
const E2E_BOUNDARY_LLF: f64 = 0.1;

fn sarimax_model(c: &Case) -> Result<Sarimax, Error> {
    let x = c.vec("x");
    let o = c.vec("order");
    let so = c.vec("seasonal_order");
    let order = (o[0] as usize, o[1] as usize, o[2] as usize);
    let sorder = (
        so[0] as usize,
        so[1] as usize,
        so[2] as usize,
        so[3] as usize,
    );
    let exog = c.has("exog").then(|| c.matrix("exog"));
    let trend = c.get("trend").as_str().map(sm_trend);
    let conc = c.bool("concentrate_scale");
    if c.str("cls") == "ARIMA" {
        let mut m = Arima::new(&x, order, sorder, trend)?.concentrate_scale(conc);
        if let Some(e) = &exog {
            m = m.with_exog(e)?;
        }
        Ok(m.model().clone())
    } else {
        let mut m = Sarimax::new(&x, order, sorder, trend.unwrap_or(Trend::N))?
            .concentrate_scale(conc)
            .enforce_stationarity(c.bool("enforce"))
            .enforce_invertibility(c.bool("enforce"));
        if let Some(e) = &exog {
            m = m.with_exog(e)?;
        }
        Ok(m)
    }
}

/// Tolerance of the strict layer: [`STRICT`], or ten times the error of statsmodels' own
/// initialization when that is larger. The generator measures two such errors, and the larger
/// one counts ([`init_error`]):
/// - `stationary_init_error`: statsmodels' stationary initialization against the same filter
///   started from a doubling-algorithm solution of the Lyapunov equation. Rounding level in
///   ordinary cases, and it grows near the unit circle, most near a transition eigenvalue of -1
///   (seed 20261221: 1e-6 at |lambda + 1| = 2.8e-4, where that filter agreed with ferrometrics to
///   8e-11).
/// - `diffuse_init_error`: statsmodels' approximate diffuse filter (prior variance 1e6) against
///   its own exact diffuse filter (`use_exact_diffuse`), with the first-order part of the
///   difference between the two models removed: the generator takes `D(1e6) - D(1e5) / 10` of the
///   differences `D` between the approximate filter (prior variance 1e6 and 1e5) and the exact
///   one, term by term (`diffuse_init_differences` in tools/differential/models/tsa.py). Measured
///   only where the rounding of the approximate filter dominates: approximate diffuse states, a
///   scale that is not concentrated, and an innovation variance `sigma2` of at most 3e-3
///   (`DIFFUSE_SIGMA2_MAX`). The prior is `1e6 / sigma2` times the innovation variance and one
///   rounding unit of it is `eps * 1e6 / sigma2` of it: at `sigma2 = 8.4e-7` the log-likelihood
///   terms after the burn-in were off by up to 2.7e-5, while statsmodels' exact diffuse filter was
///   within 7e-13 of a 60-digit reference (seed 20261224, sarimax index 259, issue #96). Also
///   measured when a missing value keeps a state diffuse past the burn-in: the periods whose
///   observation is still diffuse are left out of the measurement, the others paired (seed
///   20261229, sarimax index 89, issue #132).
///
/// tools/differential/findings/README.md (f), (n) and (u). Residuals and forecasts inherit the error
/// and can lose a little more relative accuracy (a residual of 0.204 was 5.5e-6 off, relative, at
/// an error of 1e-6), hence the factor ten; values near zero also need the absolute floor of
/// [`layer1_obs_abs`].
fn layer1_tol(c: &Case) -> f64 {
    clamp_tol(STRICT.max(10.0 * init_error(c, "error")))
}

/// One of the generator's measurements of the precision of statsmodels' own initialization,
/// by key (`stationary_init_error`, `diffuse_init_error`, and the `_resid_error` and
/// `_forecast_error` variants).
/// 0 when it is missing, not applicable or the measurement failed (`stationary_init_error_failed`,
/// 1 case in 1,515 in two local seed runs: the doubling algorithm did not converge;
/// `diffuse_init_error_failed`), so the comparison stays as strict as without it: a tolerance is
/// only widened by a measurement, and a mismatch then shows the failure reason in the report's
/// metadata.
fn init_meta(c: &Case, key: &str) -> f64 {
    c.meta_f64(key).filter(|e| e.is_finite()).unwrap_or(0.0)
}

/// The precision of statsmodels' own initialization for one quantity: the larger of the
/// stationary-initialization and the diffuse-initialization measurement. `what` is `error` (the
/// log-likelihood terms, relative), `resid_error` or `forecast_error` (absolute), after the keys
/// `stationary_init_<what>` and `diffuse_init_<what>`. The larger one, not their sum: the diffuse
/// measurement is taken where `sigma2` is small and the model has diffuse states, the stationary
/// one on the stationary block, and the factor ten applied to the result is the margin.
fn init_error(c: &Case, what: &str) -> f64 {
    init_meta(c, &format!("stationary_init_{what}"))
        .max(init_meta(c, &format!("diffuse_init_{what}")))
}

/// Absolute floor of the strict layer's per-observation values and forecasts, on top of
/// `obs_abs`: ten times what statsmodels' own initialization costs them, measured as for
/// [`layer1_tol`] ([`init_error`]). The relative tolerance cannot cover it where a value is near
/// zero: the error is spread over the series, not proportional to each value (seed 20261221
/// regenerated on another machine, arima index 352: residuals of 0.077 and 0.046 off by 1.2e-6
/// and 1.3e-6, relative 1.5e-5 and 2.7e-5, where the generator measured 9.9e-7 for the
/// log-likelihood terms and 1.8e-6 for the residuals; the doubling-initialized filter agrees with
/// ferrometrics to 2e-10 there). Each measurement is in the units of the values it floors, with
/// `what` as in [`init_error`]:
/// - residuals: `resid_error`, the largest absolute difference;
/// - forecast means and interval bounds: `forecast_error`, the same;
/// - log-likelihood terms: `error`, absolute for terms below 1 in magnitude.
///
/// The factor ten is a margin for the reference's error itself varying between machines: the
/// CI line of index 352 measures 3.7e-7 for the residuals here, while its residuals differ
/// from those computed here by 5.2e-7.
fn layer1_obs_abs(c: &Case, what: &str, obs_abs: f64) -> f64 {
    obs_abs.max(10.0 * init_error(c, what))
}

fn results_fields(c: &Case, r: &SarimaxResults, o: &mut Out) -> Result<(), Error> {
    let burn = c.meta["burn"].as_u64().unwrap_or(0);
    let integrated = c.meta["integration"].as_u64().unwrap_or(0) > 0;
    let obs_abs = if burn > 1 || integrated {
        DIFFUSE_OBS_ABS
    } else {
        1e-10
    };
    let tol = layer1_tol(c);
    // OPG standard errors: the cross-product of numerical scores is inverted, so a nearly
    // unidentified model (ARMA roots that almost cancel: standard errors far above 1) amplifies the
    // scores' error by about bse^2. statsmodels' own scores are only accurate to ~1e-5 relative
    // (see PVALUE_TOL in tests/parity_tsa_arima.rs). At parameters that are not a maximum of the
    // likelihood (statsmodels' default fit stopped early) the OPG is not a Hessian estimate at all
    // and agrees only loosely.
    let bse_max = r.bse.iter().fold(0.0_f64, |m, b| m.max(b.abs()));
    let stopped_early =
        c.f64("sm_best_llf") - c.f64("sm_default_llf") > 1e-6 * c.f64("sm_best_llf").abs();
    // A standard error below 5e-3 for an ARMA coefficient means a likelihood so sharply peaked that
    // the AR polynomial sits on the edge of the stationary region, where the filter is
    // ill-conditioned (observed: bse 1e-3, statsmodels and ferrometrics 5e-3 apart).
    let bse_min = r.bse.iter().fold(f64::INFINITY, |m, b| m.min(b.abs()));
    // The inverse of a nearly singular OPG matrix amplifies the relative error of the scores by
    // the condition number of its correlation matrix (`opg_corr_cond`, recorded by the
    // generator), so the bound grows with it: seed 20261220, arima index 102 (condition 5e7,
    // bse 27% apart) and sarimax index 88 (statsmodels' covariance has a negative variance).
    let corr_cond = c.meta_f64("opg_corr_cond").unwrap_or(1.0);
    // The reference itself can be rounding noise: near the unit circle (most near a transition
    // eigenvalue of -1) statsmodels' stationary initialization makes its complex-step scores
    // noise, and its bse move by up to 250% when the step is scaled by 0.1 or 10 (seed
    // 20261221, arima index 352 and sarimax index 383; 1e-11 in ordinary cases). The generator
    // records that move as `opg_step_spread`; the comparison is no tighter than twice it, and
    // skipped above 5% (also when the generator could not measure it: infinite spread).
    // tools/differential/findings/README.md (f).
    let step_spread = c.meta_f64("opg_step_spread").unwrap_or(0.0);
    let base = if stopped_early || bse_min < 5e-3 {
        1e-2
    } else {
        3e-5 * (1.0 + bse_max * bse_max)
    };
    let bse_tol = clamp_tol(base.max(SCORE_REL_ERR * corr_cond).max(2.0 * step_spread));
    o.scalar("llf", r.llf, tol)
        .scalar("aic", r.aic, tol)
        .scalar("bic", r.bic, tol)
        .scalar("hqic", r.hqic, tol)
        .scalar("nobs_effective", r.nobs_effective as f64, 0.0)
        .push_abs("bse", r.bse.iter().copied(), bse_tol, 1e-10)
        .push_abs(
            "resid",
            r.resid.iter().copied(),
            tol,
            layer1_obs_abs(c, "resid_error", obs_abs),
        );
    let steps = c.usize("steps");
    let fc = if c.has("exog_future") {
        r.get_forecast_exog(steps, &c.matrix("exog_future"))?
    } else {
        r.get_forecast(steps)?
    };
    let (lo, hi) = fc.conf_int(0.05)?;
    // Forecast variances are not near zero, so the relative tolerance covers them.
    let fc_abs = layer1_obs_abs(c, "forecast_error", 1e-10);
    o.push_abs(
        "forecast_mean",
        fc.predicted_mean.iter().copied(),
        tol,
        fc_abs,
    )
    .push_abs("forecast_var", fc.var_pred_mean.iter().copied(), tol, 1e-10)
    .push_abs("forecast_lower", lo.iter().copied(), tol, fc_abs)
    .push_abs("forecast_upper", hi.iter().copied(), tol, fc_abs);
    Ok(())
}

fn ss_h(c: &Case) -> Result<Out, Error> {
    let m = sarimax_model(c)?;
    let mut o = Out::new();
    if !c.has("sm_params") {
        // statsmodels could not fit: all we can ask is that the model builds and fits or errs
        m.fit()?;
        return Ok(o);
    }
    let params = c.vec("sm_params");
    // Layer 1, strict: everything evaluated at statsmodels' own parameters.
    let r = m.results_at(&params)?;
    results_fields(c, &r, &mut o)?;
    o.push_abs(
        "loglikeobs",
        m.loglikeobs(&params)?.iter().copied(),
        layer1_tol(c),
        layer1_obs_abs(
            c,
            "error",
            if c.meta["burn"].as_u64().unwrap_or(0) > 1
                || c.meta["integration"].as_u64().unwrap_or(0) > 0
            {
                DIFFUSE_OBS_ABS
            } else {
                1e-10
            },
        ),
    );
    // Layer 2, loose: our own fit must reach a log-likelihood at least as high as statsmodels'
    // default fit (the thing it is compared with), up to E2E_LLF, and not be catastrophically
    // below the tight complex-step fit (E2E_TIGHT: statsmodels' own default fit is up to that far
    // from it on flat likelihoods). Parameters are not compared: a flat likelihood ridge makes
    // them differ while the likelihood agrees.
    // Near the stationarity or invertibility boundary (`e2e_boundary`, see E2E_BOUNDARY in
    // tools/differential/models/tsa.py) local optimizers end at different points, so the gap is
    // only compared against the loose E2E_BOUNDARY_LLF, which catches a fit that ran away.
    // Only the inputs in tests/differential/regressions set this: they check the strict layer,
    // and our own fit of a long seasonal model takes half a minute in a debug build.
    if c.meta_bool("skip_end_to_end") {
        return Ok(o);
    }
    let fit = m.fit()?;
    let gap = |reference: f64| ((reference - fit.llf) / reference.abs().max(1.0)).max(0.0);
    if !c.meta_bool("e2e_boundary") {
        o.push_abs("llf_gap", [gap(c.f64("sm_default_llf"))], 0.0, E2E_LLF);
        if !c.meta_bool("sm_tight_inconsistent") {
            o.push_abs("llf_gap_tight", [gap(c.f64("sm_best_llf"))], 0.0, E2E_TIGHT);
        }
    } else {
        o.push_abs(
            "llf_gap",
            [gap(c.f64("sm_default_llf"))],
            0.0,
            E2E_BOUNDARY_LLF,
        );
    }
    o.notes.push(format!(
        "rust fit llf {} converged {}; statsmodels default llf {} tight llf {}",
        fit.llf,
        fit.converged,
        c.f64("sm_default_llf"),
        c.f64("sm_best_llf")
    ));
    Ok(o)
}

/// The Hodrick-Prescott system `I + lamb K'K` has a condition number of about `1 + 16 lamb`.
/// Against a 60-digit solution both statsmodels' sparse solve and ours err by up to
/// `1.6e-16 * lamb` relative to each trend value, and by `~ eps * cond * max|x|` absolute
/// (`tools/differential/hpfilter_precision.py`; the same numbers, and the largest difference of
/// the parity fixtures, are in `tests/parity_tsa_filters.rs`). The trend therefore gets a
/// relative `max(TOL, 1e-15 * lamb)`. Both outputs get an absolute floor of
/// `2e-15 * max|x| * (1 + 16 lamb)` (about 5 times the largest observed difference of
/// `4.1e-16`): the trend of a series that crosses zero has entries near 0, and the cycle is a
/// difference of two numbers of the size of `x`.
fn hp_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let lamb = c.f64("lamb");
    let (cycle, trend) = hpfilter(&x, lamb)?;
    let xmax = max_abs(&x);
    let abs = 2e-15 * xmax * (1.0 + 16.0 * lamb);
    let mut o = Out::new();
    o.push_abs("trend", trend, TOL.max(1e-15 * lamb), abs)
        .push_abs("cycle", cycle, TOL, abs);
    Ok(o)
}

/// `seasonal_decompose`. The NaN of the ends is compared as a 0/1 field (`<name>_nan`) and
/// sent as 0 in the values, so the positions are exact. Trend, seasonal and residual are sums
/// and differences of numbers of the size of `x`, so they get a relative `TOL` and an absolute
/// `5e-14 * max|x|` (`5e-14 * 1` for the multiplicative seasonal and residual, which are of the
/// size 1): rounding, and the different order of the additions in numpy's BLAS dot product, leave
/// up to about 15 `eps * max|x|` (3.2e-15 in the parity fixtures,
/// `tests/parity_tsa_seasonal_decompose.rs`).
fn sd_h(c: &Case) -> Result<Out, Error> {
    let x = c.vec("x");
    let multiplicative = c.str("model") == "multiplicative";
    let mut opts = SeasonalDecomposeOptions::new()
        .model(if multiplicative {
            DecomposeModel::Multiplicative
        } else {
            DecomposeModel::Additive
        })
        .two_sided(c.bool("two_sided"))
        .extrapolate_trend(match c.get("extrapolate_trend") {
            Value::String(s) if s == "freq" => ExtrapolateTrend::Freq,
            v => ExtrapolateTrend::Points(v.as_u64().expect("extrapolate_trend") as usize),
        });
    if c.has("filt") {
        opts = opts.filt(c.vec("filt"));
    }
    let r = seasonal_decompose(&x, c.usize("period"), &opts)?;
    let scale = max_abs(&x);
    let mut o = Out::new();
    for (name, vals) in [
        ("trend", &r.trend),
        ("seasonal", &r.seasonal),
        ("resid", &r.resid),
    ] {
        let abs = 5e-14
            * if multiplicative && name != "trend" {
                1.0
            } else {
                scale
            };
        o.push_abs(
            name,
            vals.iter().map(|v| if v.is_nan() { 0.0 } else { *v }),
            TOL,
            abs,
        );
        o.push(
            &format!("{name}_nan"),
            vals.iter().map(|v| if v.is_nan() { 1.0 } else { 0.0 }),
            TOL,
        );
    }
    Ok(o)
}

/// `grangercausalitytests`: the tests are closed-form functions of two least squares fits.
///
/// The F, chi-squared and likelihood ratio statistics are functions of the sum of squared
/// residuals of both fits, and of their difference. The relative error of the difference is the
/// relative error of an `ssr` times `ssr_restricted / (ssr_restricted - ssr_unrestricted)`
/// (`amp`), so a lag whose second series adds little is compared loosely, and one that adds
/// nothing (a duplicated series) is skipped (`clamp_tol`). The p-values of the statistics are
/// `exp(-stat / 2)`-like: their relative error is that of the statistic times `1 + stat`.
/// Measured on seeds 1 to 4 (400 cases each) in findings/README.md (x): no mismatch with these
/// tolerances, 31 to 36 cases per seed with a flat 1e-7.
fn granger_h(c: &Case) -> Result<Out, Error> {
    let x = c.matrix("x");
    let maxlag = match c.get("maxlag") {
        Value::Array(a) => {
            GrangerLags::List(a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
        }
        v => GrangerLags::UpTo(v.as_u64().unwrap() as usize),
    };
    let r = grangercausalitytests(&x, &maxlag, c.bool("addconst"))?;
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    let base = cond_tol(cond);
    let mut o = Out::new();
    o.push("lags", r.iter().map(|g| g.lag as f64), 0.0);
    for g in &r {
        let l = g.lag;
        let gap = g.restricted.ssr - g.unrestricted.ssr;
        let amp = if gap > 0.0 {
            g.restricted.ssr / gap
        } else {
            f64::INFINITY
        };
        let stat_tol = clamp_tol(base * amp);
        let p_tol = |stat: f64| clamp_tol(base * amp * (1.0 + stat.abs()));
        for (name, stat, p, df) in [
            (
                "ssr_ftest",
                g.ssr_ftest.statistic,
                g.ssr_ftest.pvalue,
                vec![g.ssr_ftest.df_denom, g.ssr_ftest.df_num],
            ),
            (
                "params_ftest",
                g.params_ftest.statistic,
                g.params_ftest.pvalue,
                vec![g.params_ftest.df_denom, g.params_ftest.df_num],
            ),
            (
                "ssr_chi2test",
                g.ssr_chi2test.statistic,
                g.ssr_chi2test.pvalue,
                vec![g.ssr_chi2test.df],
            ),
            (
                "lrtest",
                g.lrtest.statistic,
                g.lrtest.pvalue,
                vec![g.lrtest.df],
            ),
        ] {
            o.scalar(&format!("l{l}_{name}_stat"), stat, stat_tol);
            o.push_abs(&format!("l{l}_{name}_pvalue"), [p], p_tol(stat), 1e-300);
            o.push(&format!("l{l}_{name}_df"), df, 0.0);
        }
        for (tag, fit) in [
            ("restricted", &g.restricted),
            ("unrestricted", &g.unrestricted),
        ] {
            let pmax = max_abs(fit.params.as_slice());
            let tol = clamp_tol(base);
            o.push_abs(
                &format!("l{l}_{tag}_params"),
                fit.params.iter().copied(),
                tol,
                tol * pmax,
            );
            o.scalar(&format!("l{l}_{tag}_ssr"), fit.ssr, tol);
            o.push_abs(
                &format!("l{l}_{tag}_llf"),
                [fit.llf],
                tol,
                tol * fit.nobs * (1.0 + fit.llf.abs()),
            );
            o.scalar(&format!("l{l}_{tag}_df_resid"), fit.df_resid, 0.0);
        }
    }
    Ok(o)
}
