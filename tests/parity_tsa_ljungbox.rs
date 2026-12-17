//! Parity tests for `acorr_ljungbox` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_ljungbox`.

use ferrometrics::tsa::{LjungBoxLags, acorr_ljungbox};
use serde::Deserialize;

/// Relative tolerance: closed-form sums of squared autocorrelations.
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

fn close(name: &str, got: f64, want: Option<f64>) {
    match want {
        Some(w) => assert!(
            approx::relative_eq!(got, w, max_relative = TOL, epsilon = ABS),
            "{name}: got {got}, want {w}"
        ),
        None => assert!(got.is_nan(), "{name}: want NaN, got {got}"),
    }
}

fn check_vec(name: &str, got: &[f64], want: &[Option<f64>]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w);
    }
}

#[derive(Deserialize)]
struct Case {
    lags_arg: serde_json::Value,
    boxpierce: bool,
    model_df: usize,
    period: Option<usize>,
    auto_lag: bool,
    lags: Vec<usize>,
    lb_stat: Vec<Option<f64>>,
    lb_pvalue: Vec<Option<f64>>,
    bp_stat: Option<Vec<Option<f64>>>,
    bp_pvalue: Option<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct Fixture {
    x: Vec<f64>,
    cases: Vec<Case>,
}

#[test]
fn ljungbox_matches_statsmodels() {
    for s in SERIES {
        let path = format!(
            "{}/tests/fixtures/tsa_ljungbox_{s}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        for (i, c) in f.cases.iter().enumerate() {
            let tag = format!("{s} case {i}");
            let lags = if c.auto_lag {
                LjungBoxLags::Auto
            } else if let Some(p) = c.period {
                LjungBoxLags::Period(p)
            } else {
                match &c.lags_arg {
                    serde_json::Value::Null => LjungBoxLags::Default,
                    serde_json::Value::Number(n) => {
                        LjungBoxLags::UpTo(n.as_u64().unwrap() as usize)
                    }
                    serde_json::Value::Array(a) => {
                        LjungBoxLags::List(a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
                    }
                    other => panic!("unknown lags {other}"),
                }
            };
            let r = acorr_ljungbox(&f.x, &lags, c.boxpierce, c.model_df).unwrap();
            assert_eq!(r.lags, c.lags, "{tag}: lags");
            check_vec(&format!("{tag} lb_stat"), &r.lb_stat, &c.lb_stat);
            check_vec(&format!("{tag} lb_pvalue"), &r.lb_pvalue, &c.lb_pvalue);
            if c.boxpierce {
                check_vec(
                    &format!("{tag} bp_stat"),
                    r.bp_stat.as_ref().unwrap(),
                    c.bp_stat.as_ref().unwrap(),
                );
                check_vec(
                    &format!("{tag} bp_pvalue"),
                    r.bp_pvalue.as_ref().unwrap(),
                    c.bp_pvalue.as_ref().unwrap(),
                );
            } else {
                assert!(r.bp_stat.is_none() && r.bp_pvalue.is_none(), "{tag}: bp");
            }
        }
    }
}

#[test]
fn ljungbox_rejects_invalid_input() {
    let x: Vec<f64> = (0..30).map(|i| (i as f64 * 0.7).sin()).collect();
    assert!(acorr_ljungbox(&x, &LjungBoxLags::Period(1), false, 0).is_err());
    assert!(acorr_ljungbox(&x, &LjungBoxLags::List(vec![0, 2]), false, 0).is_err());
    assert!(acorr_ljungbox(&x, &LjungBoxLags::UpTo(30), false, 0).is_err());
    assert!(acorr_ljungbox(&[1.0], &LjungBoxLags::Default, false, 0).is_err());
}
