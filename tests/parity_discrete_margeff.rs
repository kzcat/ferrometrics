//! `BinaryResults::get_margeff` (marginal effects of Logit and Probit) against statsmodels
//! 0.14.6. Regenerate fixtures with `uv run tools/gen_fixtures.py discrete_margeff`.
//!
//! The effects and their delta-method standard errors are closed-form functions of `params`
//! and `cov_params`. statsmodels takes the derivative of the effects with complex steps
//! (`approx_fprime_cs`), exact to rounding, and ferrometrics uses the analytic derivative:
//! on statsmodels' own parameters the two standard errors agreed to 2.4e-13 relative or better
//! for the Spector data, every `at` and `method`, in the pinned environment. The remaining
//! difference comes from the Newton fits (about 1e-8, `parity_discrete_binary.rs`): the largest
//! relative difference on these fixtures was 2.4e-9 (a confidence bound), so the project
//! default of relative 1e-7 applies.

mod parity_regression_common;

use ferrometrics::discrete::{
    AtExog, BinaryResults, Logit, MargeffAt, MargeffMethod, MargeffOptions, Probit,
};
use nalgebra::DVector;
use parity_regression_common::{floats, load, matrix, vector};
use serde_json::Value;

const TOL: f64 = 1e-7;

fn close(what: &str, got: f64, want: &Value) {
    match want.as_f64() {
        // statsmodels NaN (a zero standard error) is null in the fixture.
        None => assert!(got.is_nan(), "{what}: got {got}, want NaN"),
        Some(w) => assert!(
            (got - w).abs() <= TOL * w.abs()
                || (got == 0.0 && w == 0.0)
                || (got - w).abs() < 1e-300,
            "{what}: got {got}, want {w}"
        ),
    }
}

fn close_vec(what: &str, got: &DVector<f64>, want: &Value) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, w) in want.iter().enumerate() {
        close(&format!("{what}[{i}]"), got[i], w);
    }
}

fn idx(v: &Value) -> Option<Vec<usize>> {
    v.as_array()
        .map(|a| a.iter().map(|i| i.as_u64().unwrap() as usize).collect())
}

fn options(c: &Value) -> MargeffOptions {
    let mut o = MargeffOptions::new()
        .at(c["at"].as_str().unwrap().parse::<MargeffAt>().unwrap())
        .method(
            c["method"]
                .as_str()
                .unwrap()
                .parse::<MargeffMethod>()
                .unwrap(),
        )
        .dummy(c["dummy"].as_bool().unwrap())
        .count(c["count"].as_bool().unwrap());
    let a = &c["atexog"];
    if let Some(d) = a.get("dict") {
        let cols = d
            .as_array()
            .unwrap()
            .iter()
            .map(|kv| {
                (
                    kv[0].as_u64().unwrap() as usize,
                    DVector::from_vec(floats(&kv[1])),
                )
            })
            .collect();
        o = o.atexog(AtExog::Columns(cols));
    } else if a.get("array").is_some() {
        o = o.atexog(AtExog::Array(matrix(a, "array")));
    }
    o
}

fn fit(f: &Value) -> BinaryResults {
    let (y, x) = (vector(f, "y"), matrix(f, "x"));
    match f["model"].as_str().unwrap() {
        "logit" => Logit::new(y, x).unwrap().fit().unwrap(),
        _ => Probit::new(y, x).unwrap().fit().unwrap(),
    }
}

fn run(fixture: &str) -> usize {
    let f = load(fixture);
    let res = fit(&f);
    let names: Vec<String> = f["exog_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();
    assert_eq!(res.exog_names, names, "{fixture}: exog_names");
    let calls = f["calls"].as_array().unwrap();
    for (n, c) in calls.iter().enumerate() {
        let what = format!(
            "{fixture} call {n} (at={} method={} dummy={} count={} atexog={})",
            c["at"], c["method"], c["dummy"], c["count"], c["atexog"]
        );
        let opts = options(c);
        if c.get("error").is_some() {
            assert!(
                res.get_margeff(&opts).is_err(),
                "{what}: statsmodels raised"
            );
            assert!(
                res.get_margeff_all(&opts).is_err(),
                "{what}: statsmodels raised"
            );
            continue;
        }
        if opts.at == MargeffAt::All {
            let got = res.get_margeff_all(&opts).unwrap();
            assert!(
                res.get_margeff(&opts).is_err(),
                "{what}: no inference at 'all'"
            );
            let want = c["margeff"].as_array().unwrap();
            assert_eq!(got.nrows(), want.len(), "{what}: rows");
            for (i, row) in want.iter().enumerate() {
                let row = row.as_array().unwrap();
                assert_eq!(got.ncols(), row.len(), "{what}: columns");
                for (j, w) in row.iter().enumerate() {
                    close(&format!("{what}: margeff[{i},{j}]"), got[(i, j)], w);
                }
            }
            continue;
        }
        assert!(
            res.get_margeff_all(&opts).is_err(),
            "{what}: at is not 'all'"
        );
        let m = res.get_margeff(&opts).unwrap();
        assert_eq!(m.dummy_idx, idx(&c["dummy_idx"]), "{what}: dummy_idx");
        assert_eq!(m.count_idx, idx(&c["count_idx"]), "{what}: count_idx");
        close_vec(&format!("{what}: margeff"), &m.margeff, &c["margeff"]);
        close_vec(
            &format!("{what}: margeff_se"),
            &m.margeff_se,
            &c["margeff_se"],
        );
        close_vec(&format!("{what}: tvalues"), &m.tvalues, &c["tvalues"]);
        close_vec(&format!("{what}: pvalues"), &m.pvalues, &c["pvalues"]);
        let cov = c["margeff_cov"].as_array().unwrap();
        assert_eq!(m.margeff_cov.nrows(), cov.len(), "{what}: margeff_cov rows");
        for (i, row) in cov.iter().enumerate() {
            let got = m.margeff_cov.row(i).transpose();
            close_vec(&format!("{what}: margeff_cov[{i}]"), &got, row);
        }
        for (alpha, suffix) in [(0.05, ""), (0.1, "_10")] {
            let (lo, hi) = m.conf_int(alpha).unwrap();
            close_vec(
                &format!("{what}: lower{suffix}"),
                &lo,
                &c[format!("conf_int_lower{suffix}")],
            );
            close_vec(
                &format!("{what}: upper{suffix}"),
                &hi,
                &c[format!("conf_int_upper{suffix}")],
            );
        }
        let frame = m.summary_frame(0.05).unwrap();
        assert_eq!(frame.len(), m.margeff.len(), "{what}: frame rows");
        if let Some(fnames) = c.get("frame_names") {
            let fnames: Vec<&str> = fnames
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap())
                .collect();
            let got: Vec<&str> = frame.iter().map(|r| r.name.as_str()).collect();
            assert_eq!(got, fnames, "{what}: frame index");
            assert_eq!(m.names, fnames, "{what}: names");
            assert_eq!(
                c["frame_columns"][0].as_str().unwrap(),
                m.method.label(),
                "{what}: label"
            );
            for (i, r) in frame.iter().enumerate() {
                close(
                    &format!("{what}: frame effect[{i}]"),
                    r.effect,
                    &c["margeff"][i],
                );
                close(
                    &format!("{what}: frame se[{i}]"),
                    r.std_err,
                    &c["margeff_se"][i],
                );
                close(&format!("{what}: frame z[{i}]"), r.z, &c["tvalues"][i]);
                close(&format!("{what}: frame p[{i}]"), r.pvalue, &c["pvalues"][i]);
                close(
                    &format!("{what}: frame low[{i}]"),
                    r.conf_int_low,
                    &c["conf_int_lower"][i],
                );
                close(
                    &format!("{what}: frame hi[{i}]"),
                    r.conf_int_hi,
                    &c["conf_int_upper"][i],
                );
            }
        } else {
            assert!(m.names.is_empty(), "{what}: no effects");
        }
    }
    calls.len()
}

#[test]
fn logit_spector() {
    assert_eq!(run("margeff_logit_spector"), 65);
}

#[test]
fn probit_spector() {
    assert_eq!(run("margeff_probit_spector"), 65);
}

/// The constant in the middle of the design, a binary, a count and two continuous columns.
#[test]
fn logit_synthetic() {
    assert_eq!(run("margeff_logit_synthetic"), 65);
}

#[test]
fn probit_synthetic() {
    assert_eq!(run("margeff_probit_synthetic"), 65);
}

/// No constant column: every column has an effect, and `zero` sets all of them to 0.
#[test]
fn logit_noconst() {
    assert_eq!(run("margeff_logit_noconst"), 65);
}

/// Constant-only models: no effects, as in statsmodels (whose `summary_frame` fails there).
#[test]
fn const_only() {
    assert_eq!(run("margeff_logit_const_only"), 5);
    assert_eq!(run("margeff_probit_const_only"), 5);
}

/// The `Display` / `FromStr` round trip of the option strings and the labels of
/// `summary_frame`.
#[test]
fn option_strings() {
    for at in ["overall", "mean", "median", "zero", "all"] {
        assert_eq!(at.parse::<MargeffAt>().unwrap().to_string(), at);
    }
    for (m, label) in [
        ("dydx", "dy/dx"),
        ("eyex", "d(lny)/d(lnx)"),
        ("dyex", "dy/d(lnx)"),
        ("eydx", "d(lny)/dx"),
    ] {
        let method = m.parse::<MargeffMethod>().unwrap();
        assert_eq!(method.to_string(), m);
        assert_eq!(method.label(), label);
    }
    // statsmodels lowercases both strings.
    assert_eq!("MEAN".parse::<MargeffAt>().unwrap(), MargeffAt::Mean);
    assert_eq!(
        "EyDx".parse::<MargeffMethod>().unwrap(),
        MargeffMethod::Eydx
    );
}
