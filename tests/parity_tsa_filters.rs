//! Parity tests for `hpfilter` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_filters`.

use ferrometrics::tsa::hpfilter;
use serde::Deserialize;

/// Relative tolerance of the trend for every `lamb` up to 1e8.
const TOL: f64 = 1e-7;

/// Relative tolerance of the trend for a given `lamb`: [`TOL`], or `1e-15 * lamb` when that is
/// larger. The system `(I + lamb K'K) T = x` has a condition number of about `1 + 16 lamb`,
/// and statsmodels' sparse solve (and a banded solve like ours) loses digits with it.
/// Measured against a 60-digit solution (`uv run tools/differential/hpfilter_precision.py`, the
/// trend of `realgdp`, 203 values, and of a 100-step random walk; largest error of any element,
/// statsmodels / this crate):
///
/// | lamb | 1e6 | 1e8 | 1e10 | 1e12 | 1e14 |
/// |---|---|---|---|---|---|
/// | realgdp | 2e-11 / 8e-11 | 1e-8 / 1e-8 | 1e-7 / 8e-7 | 2e-5 / 4e-5 | 9e-3 / 2e-2 |
///
/// so each side errs by up to about `1.6e-16 * lamb` (at 1e16 statsmodels' trend is wrong in the
/// first digit: a 2-norm error of 10 times the trend). The largest difference between the two
/// in the fixtures, 1.2e-6 at `lamb = 1e10` (1.2e-16 * lamb), is 8 times below `1e-15 * lamb`.
/// The fixtures stop at 1e10; the same measurement at 1e14 (largest element, this crate against
/// statsmodels) gives 2.5e-16 * lamb, so the factor of 1e-15 is not tightened.
/// Up to `lamb = 1e8` the 1e-7 of the other tests holds as it is.
fn trend_tol(lamb: f64) -> f64 {
    TOL.max(1e-15 * lamb)
}

/// Absolute tolerance of the cycle, `x - trend`: the same condition number acts on `x`, so
/// the rounding error of the trend is `~ eps * cond * max|x|` and the cycle, a difference of two
/// numbers of the size of `x`, carries that error as an absolute error. The largest difference
/// between this crate and statsmodels in the fixtures is `4.1e-16 * max|x| * (1 + 16 lamb)`;
/// allow 5 times that. On top of it the cycle must agree to a relative [`TOL`].
fn cycle_abs_tol(x: &[f64], lamb: f64) -> f64 {
    let xmax = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    2e-15 * xmax * (1.0 + 16.0 * lamb)
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<f64>,
    lamb: f64,
    cycle: Vec<f64>,
    trend: Vec<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn fixture() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_filters_hpfilter.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn hpfilter_matches_statsmodels() {
    let f = fixture();
    assert!(f.cases.len() >= 30);
    for c in &f.cases {
        let tag = format!("{} (n = {}, lamb = {})", c.name, c.x.len(), c.lamb);
        let (cycle, trend) = hpfilter(&c.x, c.lamb).unwrap();
        assert_eq!(cycle.len(), c.x.len(), "{tag}: cycle length");
        assert_eq!(trend.len(), c.x.len(), "{tag}: trend length");
        let abs = cycle_abs_tol(&c.x, c.lamb);
        for i in 0..c.x.len() {
            assert!(
                approx::relative_eq!(
                    trend[i],
                    c.trend[i],
                    max_relative = trend_tol(c.lamb),
                    epsilon = 1e-300
                ),
                "{tag}: trend[{i}] = {}, want {}",
                trend[i],
                c.trend[i]
            );
            assert!(
                approx::relative_eq!(
                    cycle[i],
                    c.cycle[i],
                    max_relative = TOL,
                    epsilon = abs.max(1e-300)
                ),
                "{tag}: cycle[{i}] = {}, want {} (abs tolerance {abs:e})",
                cycle[i],
                c.cycle[i]
            );
        }
    }
}

/// The documented cases: the three conventional values on the statsmodels example series.
#[test]
fn hpfilter_default_lambs_hold_the_strict_tolerance() {
    let f = fixture();
    let mut seen = 0;
    for c in f.cases.iter().filter(|c| c.name == "realgdp") {
        if ![6.25, 1600.0, 129600.0].contains(&c.lamb) {
            continue;
        }
        seen += 1;
        let (_, trend) = hpfilter(&c.x, c.lamb).unwrap();
        for (i, (g, w)) in trend.iter().zip(&c.trend).enumerate() {
            assert!(
                approx::relative_eq!(*g, *w, max_relative = TOL, epsilon = 1e-300),
                "lamb {}: trend[{i}] = {g}, want {w}",
                c.lamb
            );
        }
    }
    assert_eq!(seen, 3);
}
