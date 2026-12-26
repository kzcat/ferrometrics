//! Parity tests for `statsmodels.nonparametric.smoothers_lowess.lowess`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py nonparametric_lowess`.

use ferrometrics::nonparametric::{LowessOptions, Missing, lowess};
use serde_json::Value;

/// Relative tolerance: the project default. The kernel is a step by step port with numpy's
/// summation order, and the measured largest relative difference over all fixtures is 2.2e-16
/// (printed by `cargo test --test parity_nonparametric_lowess -- --nocapture`), so no looser
/// constant is needed for the robustifying iterations either.
const TOL: f64 = 1e-7;

/// A number of a fixture: `null` is NaN (an output), a string is the `repr` of a double (an
/// input), parsed exactly: serde_json without `float_roundtrip` can be one unit in the last
/// place off, which matters for x of 1e9 spaced by 1e-3.
fn num(v: &Value) -> f64 {
    match v {
        Value::Null => f64::NAN,
        Value::String(s) => s.parse().expect("a double"),
        other => other.as_f64().expect("a number"),
    }
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().expect("an array").iter().map(num).collect()
}

fn close(got: f64, want: f64) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    approx::relative_eq!(got, want, max_relative = TOL, epsilon = 1e-12)
}

fn options(o: &Value) -> LowessOptions {
    let mut opts = LowessOptions::new();
    let Some(map) = o.as_object() else {
        return opts;
    };
    for (key, v) in map {
        opts = match key.as_str() {
            "frac" => opts.frac(num(v)),
            "it" => opts.it(v.as_i64().unwrap()),
            "delta" => opts.delta(num(v)),
            "xvals" => opts.xvals(nums(v)),
            "is_sorted" => opts.is_sorted(v.as_bool().unwrap()),
            "return_sorted" => opts.return_sorted(v.as_bool().unwrap()),
            "missing" => opts.missing(v.as_str().unwrap().parse::<Missing>().unwrap()),
            other => panic!("unknown option {other}"),
        };
    }
    opts
}

/// The largest relative difference seen, over all fixtures.
fn run(name: &str) -> f64 {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let calls = fx["calls"].as_array().unwrap();
    assert!(!calls.is_empty());
    let mut worst = 0.0_f64;
    for (c, call) in calls.iter().enumerate() {
        let what = format!("{name}[{c}] opts={}", call["opts"]);
        let got = lowess(
            &nums(&call["endog"]),
            &nums(&call["exog"]),
            &options(&call["opts"]),
        )
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = nums(&call["fitted"]);
        assert_eq!(got.fitted.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.fitted.iter().zip(&want).enumerate() {
            assert!(close(*g, *w), "{what}: fitted[{i}] got {g}, want {w}");
            if w.is_finite() && *w != 0.0 {
                worst = worst.max(((g - w) / w).abs());
            }
        }
        match call.get("exog_out") {
            Some(e) => {
                let want = nums(e);
                let got = got.exog.as_ref().unwrap_or_else(|| panic!("{what}: exog"));
                assert_eq!(got.len(), want.len(), "{what}: exog length");
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g, w, "{what}: exog");
                }
            }
            None => assert!(got.exog.is_none(), "{what}: exog must be None"),
        }
    }
    println!(
        "{name}: {} calls, worst relative difference {worst:e}",
        calls.len()
    );
    worst
}

#[test]
fn smooth() {
    run("nonparametric_lowess_smooth");
}

#[test]
fn xvals() {
    run("nonparametric_lowess_xvals");
}

#[test]
fn outliers() {
    run("nonparametric_lowess_outliers");
}

#[test]
fn large_with_delta() {
    run("nonparametric_lowess_large");
}

/// Ties in `exog`, including samples whose result depends on the order of the ties: the
/// expected values are statsmodels' on the stable order (see the fixture module).
#[test]
fn ties() {
    run("nonparametric_lowess_ties");
}

#[test]
fn small_and_degenerate() {
    run("nonparametric_lowess_small");
}
