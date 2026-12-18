//! Parity tests for `adfuller`, `kpss`, `mackinnonp` and `mackinnoncrit`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_unitroot`.

use ferrometrics::tsa::{
    AdfRegression, AutoLag, KpssLags, KpssRegression, adfuller, kpss, mackinnoncrit, mackinnonp,
};
use serde::Deserialize;

/// Relative tolerance. ADF/KPSS involve only OLS and closed-form sums, and
/// the MacKinnon surfaces are polynomials, so the default 1e-7 holds.
const TOL: f64 = 1e-7;
/// Absolute floor for p-values that underflow towards zero.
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

fn load<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn adf_regression(s: &str) -> AdfRegression {
    match s {
        "n" => AdfRegression::N,
        "c" => AdfRegression::C,
        "ct" => AdfRegression::Ct,
        "ctt" => AdfRegression::Ctt,
        other => panic!("unknown regression {other}"),
    }
}

#[derive(Deserialize)]
struct AdfCase {
    regression: String,
    autolag: Option<String>,
    maxlag: Option<usize>,
    adfstat: f64,
    pvalue: f64,
    usedlag: usize,
    nobs: usize,
    crit: [f64; 3],
    icbest: Option<f64>,
}

#[derive(Deserialize)]
struct AdfFixture {
    x: Vec<f64>,
    cases: Vec<AdfCase>,
}

#[test]
fn adfuller_matches_statsmodels() {
    for s in SERIES {
        let f: AdfFixture = load(&format!("tsa_adfuller_{s}"));
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!(
                "{s} case {i} ({}, {:?}, {:?})",
                c.regression, c.autolag, c.maxlag
            );
            let autolag = c.autolag.as_deref().map(|a| match a {
                "AIC" => AutoLag::Aic,
                "BIC" => AutoLag::Bic,
                "t-stat" => AutoLag::TStat,
                other => panic!("unknown autolag {other}"),
            });
            let r = adfuller(&f.x, c.maxlag, adf_regression(&c.regression), autolag).unwrap();
            assert_eq!(r.usedlag, c.usedlag, "{tag}: usedlag");
            assert_eq!(r.nobs, c.nobs, "{tag}: nobs");
            close(&format!("{tag} adfstat"), r.adfstat, c.adfstat);
            close(&format!("{tag} pvalue"), r.pvalue, c.pvalue);
            for (j, (g, w)) in r.critical_values.iter().zip(&c.crit).enumerate() {
                close(&format!("{tag} crit[{j}]"), *g, *w);
            }
            match (r.icbest, c.icbest) {
                (Some(g), Some(w)) => close(&format!("{tag} icbest"), g, w),
                (None, None) => {}
                (g, w) => panic!("{tag}: icbest got {g:?}, want {w:?}"),
            }
        }
    }
}

#[derive(Deserialize)]
struct KpssCase {
    regression: String,
    nlags: serde_json::Value,
    stat: f64,
    pvalue: f64,
    lags: usize,
    crit: [f64; 4],
}

#[derive(Deserialize)]
struct KpssFixture {
    x: Vec<f64>,
    cases: Vec<KpssCase>,
}

#[test]
fn kpss_matches_statsmodels() {
    let mut names: Vec<String> = SERIES.iter().map(|s| s.to_string()).collect();
    names.extend(["white_noise".to_string(), "random_walk".to_string()]);
    let mut seen_lower_clip = false;
    let mut seen_upper_clip = false;
    for s in &names {
        let f: KpssFixture = load(&format!("tsa_kpss_{s}"));
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!("{s} case {i} ({}, {})", c.regression, c.nlags);
            let reg = match c.regression.as_str() {
                "c" => KpssRegression::C,
                "ct" => KpssRegression::Ct,
                other => panic!("unknown regression {other}"),
            };
            let lags = match &c.nlags {
                serde_json::Value::String(s) if s == "auto" => KpssLags::Auto,
                serde_json::Value::String(s) if s == "legacy" => KpssLags::Legacy,
                serde_json::Value::Number(n) => KpssLags::Fixed(n.as_u64().unwrap() as usize),
                other => panic!("unknown nlags {other}"),
            };
            let r = kpss(&f.x, reg, lags).unwrap();
            assert_eq!(r.lags, c.lags, "{tag}: lags");
            close(&format!("{tag} stat"), r.stat, c.stat);
            close(&format!("{tag} pvalue"), r.pvalue, c.pvalue);
            for (j, (g, w)) in r.crit.iter().zip(&c.crit).enumerate() {
                close(&format!("{tag} crit[{j}]"), *g, *w);
            }
            seen_lower_clip |= c.pvalue == 0.01;
            seen_upper_clip |= c.pvalue == 0.10;
        }
    }
    // The fixtures must exercise both clipped ends of the p-value table.
    assert!(seen_lower_clip && seen_upper_clip);
}

#[derive(Deserialize)]
struct CritCase {
    nobs: Option<f64>,
    crit: [f64; 3],
}

#[derive(Deserialize)]
struct MackinnonCase {
    regression: String,
    stats: Vec<f64>,
    pvalues: Vec<f64>,
    crits: Vec<CritCase>,
}

#[derive(Deserialize)]
struct MackinnonFixture {
    cases: Vec<MackinnonCase>,
}

#[test]
fn mackinnon_surfaces_match_statsmodels() {
    let f: MackinnonFixture = load("tsa_mackinnon");
    for c in &f.cases {
        let reg = adf_regression(&c.regression);
        for (s, want) in c.stats.iter().zip(&c.pvalues) {
            close(
                &format!("{} p({s})", c.regression),
                mackinnonp(*s, reg).unwrap(),
                *want,
            );
        }
        for cc in &c.crits {
            let got = mackinnoncrit(reg, cc.nobs.unwrap_or(f64::INFINITY)).unwrap();
            for (j, (g, w)) in got.iter().zip(&cc.crit).enumerate() {
                close(
                    &format!("{} crit nobs={:?} [{j}]", c.regression, cc.nobs),
                    *g,
                    *w,
                );
            }
        }
    }
}

#[test]
fn adfuller_rejects_bad_input() {
    assert!(adfuller(&[1.0; 50], None, AdfRegression::C, Some(AutoLag::Aic)).is_err());
    let x: Vec<f64> = (0..30).map(|i| (i as f64 * 0.7).sin()).collect();
    assert!(adfuller(&x, Some(30), AdfRegression::C, None).is_err());
}
