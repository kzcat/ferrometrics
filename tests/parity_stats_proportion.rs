//! Parity tests for `statsmodels.stats.proportion` (`proportion_confint`, `proportions_ztest`).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_proportion`.

use ferrometrics::stats::Alternative;
use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint, proportions_ztest};
use serde::Deserialize;

/// Relative tolerance of the project. `beta`, `jeffreys` and `binom_test` invert distribution
/// functions (a quantile, a root of the exact test); they agree with statsmodels to 5e-10 or
/// better (see `worst_error_by_method`), so no looser tolerance is needed.
const TOL: f64 = 1e-7;
/// `wilson` gives 0 or 1 at the boundaries up to rounding noise (a limit of 1e-17 where
/// statsmodels has -1.4e-17, say), which has no relative meaning.
const FLOOR: f64 = 1e-15;

#[derive(Deserialize)]
struct CiCase {
    count: f64,
    nobs: f64,
    alpha: f64,
    method: String,
    low: Option<f64>,
    upp: Option<f64>,
    /// `binom_test` only, see `err_ci`.
    low_alt: Option<Vec<f64>>,
    upp_alt: Option<Vec<f64>>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct ZCase {
    count: Vec<f64>,
    nobs: Vec<f64>,
    value: Option<f64>,
    alternative: String,
    prop_var: Option<f64>,
    statistic: f64,
    pvalue: f64,
}

#[derive(Deserialize)]
struct Fixture {
    confint: Vec<CiCase>,
    ztest: Vec<ZCase>,
}

fn load() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/stats_proportion.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn method(s: &str) -> ConfintMethod {
    match s {
        "normal" => ConfintMethod::Normal,
        "agresti_coull" => ConfintMethod::AgrestiCoull,
        "beta" => ConfintMethod::Beta,
        "wilson" => ConfintMethod::Wilson,
        "jeffreys" => ConfintMethod::Jeffreys,
        "binom_test" => ConfintMethod::BinomTest,
        _ => panic!("unknown method {s}"),
    }
}

fn alt(s: &str) -> Alternative {
    match s {
        "two-sided" => Alternative::TwoSided,
        "larger" => Alternative::Larger,
        "smaller" => Alternative::Smaller,
        _ => panic!("unknown alternative {s}"),
    }
}

/// Relative error. A value within `FLOOR` of 0 is compared absolutely (a limit that is 0 up to
/// rounding noise has no relative meaning); every other value is compared relatively.
fn err(g: f64, w: f64) -> f64 {
    let d = (g - w).abs();
    if w.abs() <= FLOOR && d <= FLOOR {
        0.0
    } else {
        d / w.abs()
    }
}

/// Error of one limit of an interval against statsmodels.
///
/// For `binom_test`, statsmodels finds a limit with `brentq` and, when the p-value at the root is
/// above alpha, moves it down by up to `(q - bound) / 2**27` (a "conservative" step).
/// `brentq` stops about 1e-17 from the root, where the sign of `p-value - alpha` is rounding
/// noise of the p-value, so which of the two results comes out depends on the last bit of the
/// distribution functions. Where the fixture saw `|p-value - alpha| < 1e-15` at the root it
/// lists the other result (tools/binom_roots.py) and either is accepted. ferrometrics runs the
/// same algorithm and gets one of them. Elsewhere the limit must match to `TOL`.
fn err_ci(got: f64, want: f64, alt: &Option<Vec<f64>>) -> f64 {
    let e = err(got, want);
    alt.iter().flatten().fold(e, |e, &r| e.min(err(got, r)))
}

#[test]
fn confint_matches_statsmodels() {
    let f = load();
    assert!(f.confint.len() > 900);
    let mut worst = std::collections::BTreeMap::<String, (f64, String)>::new();
    for c in &f.confint {
        assert!(c.error.is_none(), "the fixture has no statsmodels errors");
        let tag = format!(
            "{} count={} nobs={} alpha={}",
            c.method, c.count, c.nobs, c.alpha
        );
        let (low, upp) = proportion_confint(c.count, c.nobs, c.alpha, method(&c.method))
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        let w = worst.entry(c.method.clone()).or_default();
        for (what, g, want, root) in [
            ("low", low, c.low.unwrap(), &c.low_alt),
            ("upp", upp, c.upp.unwrap(), &c.upp_alt),
        ] {
            let e = err_ci(g, want, root);
            if e > w.0 {
                *w = (e, format!("{tag} {what}: got {g}, want {want}"));
            }
        }
    }
    for (m, (e, at)) in &worst {
        eprintln!("{m}: worst relative error {e:e} ({at})");
        assert!(*e <= TOL, "{m}: {e:e} > {TOL:e}: {at}");
    }
    assert_eq!(worst.len(), 6);
}

/// The measured precision next to the tolerance: `normal`, `agresti_coull` and `wilson` are closed
/// forms, `beta` and `jeffreys` come from the beta quantile and `binom_test` from the root
/// finder, which stops at scipy's `xtol` of 2e-12.
#[test]
fn worst_error_by_method() {
    let f = load();
    let mut worst = std::collections::BTreeMap::<String, f64>::new();
    for c in &f.confint {
        let (low, upp) = proportion_confint(c.count, c.nobs, c.alpha, method(&c.method)).unwrap();
        let w = worst.entry(c.method.clone()).or_default();
        *w = w.max(err_ci(low, c.low.unwrap(), &c.low_alt)).max(err_ci(
            upp,
            c.upp.unwrap(),
            &c.upp_alt,
        ));
    }
    for (m, e) in &worst {
        let bound = match m.as_str() {
            // measured 6e-15 (agresti_coull), 4.5e-15 (normal) and 6.8e-14 (wilson, count 1 of
            // 2.5e7 at alpha 1e-6): the same formulas, a few ulp and the error of `norm.isf`
            "normal" | "agresti_coull" | "wilson" => 1e-12,
            // measured 4.2e-10 (count 1 of 2.5e7 at alpha 0.5, where scipy's quantile is the one
            // that is off: mpmath at 100 digits is 5e-15 from ours, tests/parity_stats_proportion_large.rs
            // does the same at nobs 1e9 to 1e12)
            "beta" => 1e-9,
            // measured 1.3e-13: the beta quantile of scipy and ours, a few ulp
            "jeffreys" => 1e-12,
            // measured 1.0e-10; brentq stops at xtol = 2e-12
            _ => 1e-9,
        };
        eprintln!("{m}: {e:e}");
        assert!(*e <= bound, "{m}: {e:e} > {bound:e}");
    }
}

#[test]
fn ztest_matches_statsmodels() {
    let f = load();
    assert!(f.ztest.len() > 250);
    for c in &f.ztest {
        let tag = format!(
            "count={:?} nobs={:?} value={:?} {} prop_var={:?}",
            c.count, c.nobs, c.value, c.alternative, c.prop_var
        );
        let r = proportions_ztest(&c.count, &c.nobs, c.value, alt(&c.alternative), c.prop_var)
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert!(
            err(r.statistic, c.statistic) <= TOL,
            "{tag}: z {} vs {}",
            r.statistic,
            c.statistic
        );
        assert!(
            err(r.pvalue, c.pvalue) <= TOL,
            "{tag}: p {} vs {}",
            r.pvalue,
            c.pvalue
        );
    }
}
