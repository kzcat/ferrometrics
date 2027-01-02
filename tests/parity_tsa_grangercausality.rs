//! Parity tests for `grangercausalitytests` against statsmodels 0.14.6.
//! Regenerate the fixture with `uv run tools/gen_fixtures.py tsa_grangercausality`.

use approx::relative_eq;
use ferrometrics::regression::OlsResults;
use ferrometrics::tsa::{GrangerLags, GrangerResult, grangercausalitytests};
use nalgebra::DMatrix;
use serde::Deserialize;

/// Relative tolerance of the default parity tests: the fits are closed-form least squares.
const TOL: f64 = 1e-7;
/// Absolute floor for values that are zero up to rounding: the statistics of the
/// `duplicate` series (the second series equals the first) are 0 in statsmodels and
/// rounding noise of the order of `eps * ssr` here.
const ABS: f64 = 1e-9;

#[derive(Deserialize)]
struct Fit {
    params: Vec<f64>,
    bse: Vec<f64>,
    ssr: f64,
    llf: f64,
    nobs: f64,
    df_resid: f64,
    df_model: f64,
    rsquared: f64,
}

#[derive(Deserialize)]
struct Lag {
    lag: usize,
    ssr_ftest: [f64; 4],
    ssr_chi2test: [f64; 3],
    lrtest: [f64; 3],
    params_ftest: [f64; 4],
    restricted: Fit,
    unrestricted: Fit,
    rconstr: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    maxlag: serde_json::Value,
    addconst: bool,
    results: Option<Vec<Lag>>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn close(name: &str, got: f64, want: f64) {
    assert!(
        relative_eq!(got, want, max_relative = TOL, epsilon = ABS),
        "{name}: got {got}, want {want}"
    );
}

fn close_all(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w);
    }
}

fn check_fit(name: &str, got: &OlsResults, want: &Fit) {
    close_all(
        &format!("{name} params"),
        got.params.as_slice(),
        &want.params,
    );
    close_all(&format!("{name} bse"), got.bse.as_slice(), &want.bse);
    close(&format!("{name} ssr"), got.ssr, want.ssr);
    close(&format!("{name} llf"), got.llf, want.llf);
    close(&format!("{name} nobs"), got.nobs, want.nobs);
    close(&format!("{name} df_resid"), got.df_resid, want.df_resid);
    close(&format!("{name} df_model"), got.df_model, want.df_model);
    close(&format!("{name} rsquared"), got.rsquared, want.rsquared);
}

fn check(tag: &str, got: &GrangerResult, want: &Lag) {
    let t = |s: &str| format!("{tag} lag {} {s}", want.lag);
    assert_eq!(got.lag, want.lag, "{tag}");
    let f = &got.ssr_ftest;
    close_all(
        &t("ssr_ftest"),
        &[f.statistic, f.pvalue, f.df_denom, f.df_num],
        &want.ssr_ftest,
    );
    let c = &got.ssr_chi2test;
    close_all(
        &t("ssr_chi2test"),
        &[c.statistic, c.pvalue, c.df],
        &want.ssr_chi2test,
    );
    let l = &got.lrtest;
    close_all(&t("lrtest"), &[l.statistic, l.pvalue, l.df], &want.lrtest);
    let p = &got.params_ftest;
    close_all(
        &t("params_ftest"),
        &[p.statistic, p.pvalue, p.df_denom, p.df_num],
        &want.params_ftest,
    );
    check_fit(&t("restricted"), &got.restricted, &want.restricted);
    check_fit(&t("unrestricted"), &got.unrestricted, &want.unrestricted);
    assert_eq!(got.restriction.nrows(), want.rconstr.len(), "{tag} rconstr");
    for (i, row) in want.rconstr.iter().enumerate() {
        let got_row: Vec<f64> = got.restriction.row(i).iter().copied().collect();
        assert_eq!(&got_row, row, "{tag} lag {} rconstr row {i}", want.lag);
    }
}

#[test]
fn grangercausalitytests_matches_statsmodels() {
    let path = format!(
        "{}/tests/fixtures/tsa_grangercausality.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let fixture: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (mut ok, mut failed) = (0, 0);
    for case in &fixture.cases {
        let x = DMatrix::from_fn(case.x.len(), 2, |i, j| case.x[i][j]);
        let maxlag = match &case.maxlag {
            serde_json::Value::Number(k) => GrangerLags::UpTo(k.as_u64().unwrap() as usize),
            serde_json::Value::Array(v) => {
                GrangerLags::List(v.iter().map(|k| k.as_u64().unwrap() as usize).collect())
            }
            other => panic!("unknown maxlag {other}"),
        };
        let got = grangercausalitytests(&x, &maxlag, case.addconst);
        match (&case.results, &case.error) {
            (Some(want), None) => {
                let got = got.unwrap_or_else(|e| panic!("{}: {e}", case.name));
                assert_eq!(got.len(), want.len(), "{}: number of lags", case.name);
                for (g, w) in got.iter().zip(want) {
                    check(&case.name, g, w);
                }
                ok += 1;
            }
            (None, Some(message)) => {
                assert!(got.is_err(), "{}: statsmodels raised {message}", case.name);
                failed += 1;
            }
            _ => panic!("{}: malformed fixture", case.name),
        }
    }
    assert!(ok >= 30 && failed >= 8, "ok {ok}, failed {failed}");
}
