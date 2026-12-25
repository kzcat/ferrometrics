//! `proportion_confint` with `beta` and `jeffreys` for a huge `nobs` (1e9 to 1e12), where the
//! limits are of order 1e-12 to 1e-8 and the upper tail needs the digits of `1 - limit` that a
//! double drops (issue #70; before the fix the relative error was `1e-16 / limit`, up to 4e-6).
//!
//! Two references: statsmodels 0.14.6 (`uv run tools/gen_fixtures.py stats_proportion_large`),
//! which is the parity target, and mpmath 1.4.1 at 100 digits
//! (`uv run tools/mp_proportion_large.py`), for the cases where scipy's beta quantile is not
//! exact itself. It is the `beta` upper limit at `nobs` = 1e9 with a count of 1 to 5 where scipy
//! is off (by 1e-9 to 9e-9, measured against mpmath); ferrometrics is within 1e-14 of mpmath
//! there, so it differs from statsmodels by scipy's own error and still passes the parity
//! tolerance of 1e-7.

use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint};
use serde::Deserialize;

/// Parity tolerance against statsmodels (the project default).
const TOL: f64 = 1e-7;
/// Tolerance against mpmath. Measured: 1.1e-14 at the worst (`jeffreys` lower limit, count 5 of
/// 1e10), 2e-15 for the `beta` limits.
const TOL_MP: f64 = 5e-14;

#[derive(Deserialize)]
struct Case {
    count: f64,
    nobs: f64,
    alpha: f64,
    method: String,
    low: f64,
    upp: f64,
}

#[derive(Deserialize)]
struct Fixture {
    confint: Vec<Case>,
}

fn load(name: &str) -> Fixture {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn method(s: &str) -> ConfintMethod {
    match s {
        "beta" => ConfintMethod::Beta,
        "jeffreys" => ConfintMethod::Jeffreys,
        _ => panic!("unknown method {s}"),
    }
}

/// Relative error; a limit that is exactly 0 in the reference (`beta`, count 0) must be 0.
fn rel(got: f64, want: f64) -> f64 {
    if got == want {
        0.0
    } else {
        (got - want).abs() / want.abs()
    }
}

/// The worst relative error of each limit of each method against `fixture`.
fn worst(fixture: &str) -> Vec<(String, f64, String)> {
    let f = load(fixture);
    assert_eq!(f.confint.len(), 96);
    let mut out: Vec<(String, f64, String)> = Vec::new();
    for c in &f.confint {
        let (low, upp) = proportion_confint(c.count, c.nobs, c.alpha, method(&c.method)).unwrap();
        for (what, got, want) in [("low", low, c.low), ("upp", upp, c.upp)] {
            let key = format!("{} {what}", c.method);
            let e = rel(got, want);
            let at = format!(
                "count={} nobs={:e} alpha={}: got {got:e}, want {want:e}",
                c.count, c.nobs, c.alpha
            );
            match out.iter_mut().find(|r| r.0 == key) {
                Some(r) if e > r.1 => (r.1, r.2) = (e, at),
                Some(_) => {}
                None => out.push((key, e, at)),
            }
        }
    }
    out
}

#[test]
fn large_nobs_matches_statsmodels() {
    for (key, e, at) in worst("stats_proportion_large_nobs") {
        eprintln!("{key}: worst relative error against statsmodels {e:e} ({at})");
        assert!(e <= TOL, "{key}: {e:e} > {TOL:e}: {at}");
    }
}

/// Fails before the fix: the `upp` of both methods was off by `1e-16 / limit`, 1e-7 to 4e-6 for
/// `nobs` of 1e10 to 1e12 (4e-7 at a limit of 2.5e-10). Measured after the fix: 1.1e-14 at worst.
#[test]
fn large_nobs_matches_mpmath() {
    for (key, e, at) in worst("stats_proportion_large_nobs_mp") {
        eprintln!("{key}: worst relative error against mpmath {e:e} ({at})");
        assert!(e <= TOL_MP, "{key}: {e:e} > {TOL_MP:e}: {at}");
    }
}
