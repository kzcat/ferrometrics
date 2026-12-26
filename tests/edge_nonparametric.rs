//! Edge cases for `ferrometrics::nonparametric`: invalid input must return `Err`, never panic
//! and never an `Ok` carrying NaN or infinity (NaN only where statsmodels gives it: `xvals`
//! where no local regression is possible).
//!
//! Panics are not caught here: a panic fails the test directly.

use ferrometrics::nonparametric::{LowessOptions, Missing, lowess};

fn xy(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| ((i * 7) % 5) as f64 + 0.1 * i as f64)
        .collect();
    (y, x)
}

fn err(y: &[f64], x: &[f64], o: LowessOptions) -> String {
    match lowess(y, x, &o) {
        Err(e) => e.to_string(),
        Ok(r) => panic!("expected an error, got {r:?}"),
    }
}

#[test]
fn mismatched_lengths() {
    let (y, x) = xy(10);
    assert!(err(&y[..9], &x, LowessOptions::new()).contains("same length"));
    assert!(err(&y, &x[..3], LowessOptions::new()).contains("same length"));
}

#[test]
fn frac_outside_unit_interval() {
    let (y, x) = xy(10);
    for frac in [
        -0.1,
        1.0 + 1e-12,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        err(&y, &x, LowessOptions::new().frac(frac));
        err(&y, &x, LowessOptions::new().frac(frac).xvals(vec![1.0]));
    }
    // statsmodels accepts the closed interval [0, 1]: frac = 0 gives windows of 2 points.
    for frac in [0.0, 1.0] {
        assert!(lowess(&y, &x, &LowessOptions::new().frac(frac)).is_ok());
    }
}

#[test]
fn no_observations() {
    assert!(err(&[], &[], LowessOptions::new()).contains("no valid observation"));
    // every observation dropped by missing = Drop
    let x = [f64::NAN, f64::INFINITY];
    let y = [1.0, 2.0];
    assert!(err(&y, &x, LowessOptions::new()).contains("no valid observation"));
    assert!(
        err(
            &[1.0],
            &[2.0],
            LowessOptions::new().xvals(vec![]).missing(Missing::Raise)
        )
        .contains("missing='raise'")
    );
}

#[test]
fn non_finite_input() {
    let (mut y, mut x) = xy(10);
    // Raise and None reject non-finite data (statsmodels: an error, and undefined numbers).
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        y[2] = bad;
        for m in [Missing::Raise, Missing::None] {
            err(&y, &x, LowessOptions::new().missing(m));
        }
        y[2] = 1.0;
        x[4] = bad;
        for m in [Missing::Raise, Missing::None] {
            err(&y, &x, LowessOptions::new().missing(m));
        }
        x[4] = 4.0;
    }
    // frac, delta
    let (y, x) = xy(10);
    err(&y, &x, LowessOptions::new().delta(f64::NAN));
    err(
        &y,
        &x,
        LowessOptions::new()
            .xvals(vec![1.0, f64::NAN])
            .missing(Missing::None),
    );
    err(
        &y,
        &x,
        LowessOptions::new()
            .xvals(vec![1.0, f64::INFINITY])
            .missing(Missing::None),
    );
}

#[test]
fn negative_delta_and_it() {
    let (y, x) = xy(10);
    for delta in [-1.0, -1e-300, f64::NEG_INFINITY] {
        err(&y, &x, LowessOptions::new().delta(delta));
    }
    for it in [-1, -2, i64::MIN] {
        err(&y, &x, LowessOptions::new().it(it));
        err(&y, &x, LowessOptions::new().it(it).xvals(vec![1.0]));
    }
}

#[test]
fn xvals_with_delta() {
    let (y, x) = xy(10);
    err(&y, &x, LowessOptions::new().xvals(vec![1.0]).delta(0.5));
    err(
        &y,
        &x,
        LowessOptions::new().xvals(vec![1.0]).delta(f64::INFINITY),
    );
    assert!(lowess(&y, &x, &LowessOptions::new().xvals(vec![1.0]).delta(0.0)).is_ok());
}

#[test]
fn is_sorted_requires_sorted_input() {
    let (y, mut x) = xy(10);
    x.swap(2, 3);
    err(&y, &x, LowessOptions::new().is_sorted(true));
    let (y, x) = xy(10);
    err(
        &y,
        &x,
        LowessOptions::new().is_sorted(true).xvals(vec![3.0, 2.0]),
    );
    // equal values are sorted
    let x = [1.0, 1.0, 2.0, 2.0];
    assert!(
        lowess(
            &[1.0, 2.0, 3.0, 4.0],
            &x,
            &LowessOptions::new().is_sorted(true)
        )
        .is_ok()
    );
}

#[test]
fn missing_names() {
    assert_eq!("drop".parse::<Missing>().unwrap(), Missing::Drop);
    assert_eq!("raise".parse::<Missing>().unwrap(), Missing::Raise);
    assert_eq!("none".parse::<Missing>().unwrap(), Missing::None);
    for bad in ["", "Drop", "ignore", "nan"] {
        assert!(bad.parse::<Missing>().is_err(), "{bad}");
    }
}

#[test]
fn overflow_is_an_error_not_nan() {
    // Differences and sums of values near the largest double overflow in the local fit; the
    // result must carry neither infinity nor NaN.
    let x = [-1.5e308, -1e308, -5e307, 0.0, 5e307, 1e308, 1.5e308];
    let y = [1e308, -1e308, 1.7e308, 0.0, -1.7e308, 1e308, 1.7e308];
    for o in [
        LowessOptions::new(),
        LowessOptions::new().frac(0.4).it(0),
        LowessOptions::new().frac(1.0).it(1),
        LowessOptions::new().xvals(vec![-1e308, 0.0, 1.5e308]),
    ] {
        let has_xvals = o.xvals.is_some();
        if let Ok(r) = lowess(&y, &x, &o) {
            assert!(
                r.fitted
                    .iter()
                    .all(|v| v.is_finite() || (has_xvals && v.is_nan())),
                "{r:?}"
            );
        }
    }
}

/// A deterministic sweep over small samples with ties, tiny and huge scales, every option:
/// nothing panics, a finite input gives a finite fit without `xvals`, and the lengths are right.
#[test]
fn sweep_never_panics_and_stays_finite() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..3000 {
        let n = (next() % 14) as usize + 1;
        let scale = [1e-12, 1.0, 1e12, 1e150][(next() % 4) as usize];
        let levels = (next() % 6) as usize + 1;
        let x: Vec<f64> = (0..n)
            .map(|_| (next() % levels as u64) as f64 * scale)
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|_| (next() % 1000) as f64 / 7.0 - 50.0)
            .collect();
        let mut o = LowessOptions::new()
            .frac((next() % 101) as f64 / 100.0)
            .it((next() % 4) as i64)
            .return_sorted(next() % 2 == 0);
        if next() % 3 == 0 {
            o = o.delta((next() % 5) as f64 * scale / 2.0);
        }
        if next() % 3 == 0 {
            let m = (next() % 5) as usize;
            let xv: Vec<f64> = (0..m).map(|_| (next() % 9) as f64 * scale / 2.0).collect();
            o = o.xvals(xv).delta(0.0);
        }
        let has_xvals = o.xvals.is_some();
        let want_len = o.xvals.as_ref().map_or(n, Vec::len);
        let Ok(r) = lowess(&y, &x, &o) else { continue };
        assert_eq!(r.fitted.len(), want_len, "{x:?} {y:?} {o:?}");
        assert!(
            r.fitted
                .iter()
                .all(|v| v.is_finite() || (has_xvals && v.is_nan())),
            "{x:?} {y:?} {o:?}: {r:?}"
        );
    }
}
