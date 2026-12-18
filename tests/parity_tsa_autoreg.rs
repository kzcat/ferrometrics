//! Parity tests for `AutoReg` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_autoreg`.

use ferrometrics::tsa::{AutoReg, Trend};
use serde::Deserialize;

/// Relative tolerance. The model is plain OLS (no iteration), so the default
/// 1e-7 applies.
const TOL: f64 = 1e-7;
/// Absolute floor for values that are numerically zero.
const ABS: f64 = 1e-12;

const SERIES: &[&str] = &[
    "sunspots",
    "macro_logrgdp",
    "macro_infl",
    "ar2_seed42",
    "rw_short",
];

fn close(name: &str, got: f64, want: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = TOL, epsilon = ABS),
        "{name}: got {got}, want {want}"
    );
}

fn check_vec<'a>(name: &str, got: impl IntoIterator<Item = &'a f64>, want: &[f64]) {
    let got: Vec<f64> = got.into_iter().copied().collect();
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w);
    }
}

#[derive(Deserialize)]
struct Case {
    lags: serde_json::Value,
    trend: String,
    hold_back: Option<usize>,
    params: Vec<f64>,
    bse: Vec<f64>,
    pvalues: Vec<f64>,
    conf_int_lower: Vec<f64>,
    conf_int_upper: Vec<f64>,
    llf: f64,
    aic: f64,
    bic: f64,
    hqic: f64,
    sigma2: f64,
    nobs: usize,
    df_model: usize,
    df_resid: usize,
    fittedvalues: Vec<f64>,
    forecast_10: Vec<f64>,
    predict_start: usize,
    predict_end: usize,
    /// `null` marks the NaN padding before the estimation sample.
    predict: Vec<Option<f64>>,
}

#[derive(Deserialize)]
struct Fixture {
    x: Vec<f64>,
    cases: Vec<Case>,
}

#[test]
fn autoreg_matches_statsmodels() {
    for s in SERIES {
        let path = format!(
            "{}/tests/fixtures/tsa_autoreg_{s}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!("{s} case {i} (lags={}, trend={})", c.lags, c.trend);
            let trend = match c.trend.as_str() {
                "n" => Trend::N,
                "c" => Trend::C,
                "t" => Trend::T,
                "ct" => Trend::Ct,
                other => panic!("unknown trend {other}"),
            };
            let mut model = match &c.lags {
                serde_json::Value::Number(n) => {
                    AutoReg::new(&f.x, n.as_u64().unwrap() as usize, trend).unwrap()
                }
                serde_json::Value::Array(a) => {
                    let lags: Vec<usize> = a.iter().map(|v| v.as_u64().unwrap() as usize).collect();
                    AutoReg::with_lags(&f.x, &lags, trend).unwrap()
                }
                other => panic!("unknown lags {other}"),
            };
            if let Some(h) = c.hold_back {
                model = model.hold_back(h).unwrap();
            }
            let r = model.fit().unwrap();

            check_vec(&format!("{tag} params"), r.params.iter(), &c.params);
            check_vec(&format!("{tag} bse"), r.bse.iter(), &c.bse);
            check_vec(&format!("{tag} pvalues"), r.pvalues.iter(), &c.pvalues);
            let (lo, hi) = r.conf_int(0.05).unwrap();
            check_vec(
                &format!("{tag} conf_int_lower"),
                lo.iter(),
                &c.conf_int_lower,
            );
            check_vec(
                &format!("{tag} conf_int_upper"),
                hi.iter(),
                &c.conf_int_upper,
            );
            check_vec(
                &format!("{tag} fittedvalues"),
                r.fittedvalues.iter(),
                &c.fittedvalues,
            );
            for (n, g, w) in [
                ("llf", r.llf, c.llf),
                ("aic", r.aic, c.aic),
                ("bic", r.bic, c.bic),
                ("hqic", r.hqic, c.hqic),
                ("sigma2", r.sigma2, c.sigma2),
            ] {
                close(&format!("{tag} {n}"), g, w);
            }
            assert_eq!(r.nobs, c.nobs, "{tag}: nobs");
            assert_eq!(r.df_model, c.df_model, "{tag}: df_model");
            assert_eq!(r.df_resid, c.df_resid, "{tag}: df_resid");

            check_vec(
                &format!("{tag} forecast"),
                r.forecast(10).unwrap().iter(),
                &c.forecast_10,
            );

            let pred = r.predict(c.predict_start, c.predict_end).unwrap();
            assert_eq!(pred.len(), c.predict.len(), "{tag}: predict length");
            for (j, (g, w)) in pred.iter().zip(&c.predict).enumerate() {
                match w {
                    Some(w) => close(&format!("{tag} predict[{j}]"), *g, *w),
                    None => assert!(g.is_nan(), "{tag} predict[{j}]: want NaN, got {g}"),
                }
            }
        }
    }
}

#[test]
fn autoreg_rejects_invalid_specs() {
    let x: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
    assert!(AutoReg::new(&x, 0, Trend::N).is_err());
    assert!(AutoReg::with_lags(&x, &[0, 1], Trend::C).is_err());
    assert!(AutoReg::with_lags(&x, &[2, 2], Trend::C).is_err());
    assert!(AutoReg::new(&x, 25, Trend::C).is_err());
    assert!(AutoReg::new(&x, 3, Trend::C).unwrap().hold_back(2).is_err());
}
