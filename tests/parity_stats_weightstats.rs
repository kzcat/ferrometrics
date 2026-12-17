//! Parity tests for `statsmodels.stats.weightstats` (ttest_ind, ztest).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_weightstats`.

use ferrometrics::stats::Alternative;
use ferrometrics::stats::weightstats::{UseVar, ttest_ind, ztest};
use nalgebra::DVector;
use serde::Deserialize;

/// Relative tolerance: closed-form statistics, project default.
const TOL: f64 = 1e-7;

#[derive(Deserialize)]
struct TCase {
    usevar: String,
    alternative: String,
    value: f64,
    statistic: f64,
    pvalue: f64,
    df: f64,
}

#[derive(Deserialize)]
struct ZCase {
    x2: bool,
    usevar: String,
    alternative: String,
    value: f64,
    ddof: f64,
    statistic: f64,
    pvalue: f64,
}

#[derive(Deserialize)]
struct Fixture {
    x1: Vec<f64>,
    x2: Vec<f64>,
    ttest: Vec<TCase>,
    ztest: Vec<ZCase>,
}

fn alt(s: &str) -> Alternative {
    match s {
        "two-sided" => Alternative::TwoSided,
        "larger" => Alternative::Larger,
        "smaller" => Alternative::Smaller,
        _ => panic!("unknown alternative {s}"),
    }
}

fn usevar(s: &str) -> UseVar {
    match s {
        "pooled" => UseVar::Pooled,
        "unequal" => UseVar::Unequal,
        _ => panic!("unknown usevar {s}"),
    }
}

fn close(label: &str, g: f64, w: f64) {
    assert!(
        approx::relative_eq!(g, w, max_relative = TOL, epsilon = 1e-12),
        "{label}: got {g}, want {w}"
    );
}

#[test]
fn ttest_and_ztest() {
    let path = format!(
        "{}/tests/fixtures/stats_weightstats.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let x1 = DVector::from_vec(f.x1);
    let x2 = DVector::from_vec(f.x2);
    assert!(!f.ttest.is_empty() && !f.ztest.is_empty());
    for c in &f.ttest {
        let tag = format!("ttest {} {} {}", c.usevar, c.alternative, c.value);
        let r = ttest_ind(&x1, &x2, alt(&c.alternative), usevar(&c.usevar), c.value).unwrap();
        close(&format!("{tag} statistic"), r.statistic, c.statistic);
        close(&format!("{tag} pvalue"), r.pvalue, c.pvalue);
        close(&format!("{tag} df"), r.df, c.df);
    }
    for c in &f.ztest {
        let tag = format!(
            "ztest x2={} {} {} {} ddof={}",
            c.x2, c.usevar, c.alternative, c.value, c.ddof
        );
        let second = if c.x2 { Some(&x2) } else { None };
        let r = ztest(
            &x1,
            second,
            c.value,
            alt(&c.alternative),
            usevar(&c.usevar),
            c.ddof,
        )
        .unwrap();
        close(&format!("{tag} statistic"), r.statistic, c.statistic);
        close(&format!("{tag} pvalue"), r.pvalue, c.pvalue);
    }
}
