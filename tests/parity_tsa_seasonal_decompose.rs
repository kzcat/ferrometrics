//! Parity tests for `seasonal_decompose` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py tsa_seasonal_decompose`.

use ferrometrics::tsa::{
    DecomposeModel, ExtrapolateTrend, SeasonalDecomposeOptions, seasonal_decompose,
};
use serde::Deserialize;
use serde_json::Value;

/// Relative tolerance of every component.
const TOL: f64 = 1e-7;

/// Absolute tolerance, as a multiple of `max|x|` (of 1 for the multiplicative seasonal and
/// residual, which are of the size 1), added to the relative one. The trend, the seasonal
/// component and the residual are sums and differences of numbers of the size of `x`, so
/// rounding, and a different order of the additions in numpy's BLAS dot product, leave an
/// absolute error of up to about 15 `eps * max|x|` (`eps` = 2.2e-16; the largest in the fixtures
/// is 3.2e-15 of `max|x|`), and a value that is much smaller than `x` (the residual) has no
/// relative accuracy. The largest absolute difference to statsmodels in the fixtures is printed by `FERROMETRICS_PRINT_MAX=1 cargo test --test
/// parity_tsa_seasonal_decompose -- --nocapture`; it is 15 times below the tolerance.
const ABS_TOL: f64 = 5e-14;

#[derive(Deserialize)]
struct Case {
    name: String,
    period: usize,
    model: String,
    filt: Option<Vec<f64>>,
    two_sided: bool,
    extrapolate_trend: Value,
    x: Vec<f64>,
    trend: Vec<Option<f64>>,
    seasonal: Vec<Option<f64>>,
    resid: Vec<Option<f64>>,
    nobs: usize,
    weights_all_ones: bool,
    observed_is_x: bool,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn fixture() -> Fixture {
    let path = format!(
        "{}/tests/fixtures/tsa_seasonal_decompose.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// NaN positions are equal, and the values agree to `TOL * |want| + ABS_TOL * scale`.
/// Returns the largest `|got - want| / scale`.
fn compare(tag: &str, what: &str, got: &[f64], want: &[Option<f64>], scale: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{tag}: {what} length");
    let mut worst = 0.0_f64;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        match w {
            None => assert!(g.is_nan(), "{tag}: {what}[{i}] should be NaN, got {g}"),
            Some(w) => {
                assert!(g.is_finite(), "{tag}: {what}[{i}] should be {w}, got {g}");
                let err = (g - w).abs();
                worst = worst.max(err / scale);
                assert!(
                    err <= TOL * w.abs() + ABS_TOL * scale,
                    "{tag}: {what}[{i}]: got {g}, want {w}"
                );
            }
        }
    }
    worst
}

#[test]
fn seasonal_decompose_matches_statsmodels() {
    let f = fixture();
    assert!(f.cases.len() >= 250, "{} cases", f.cases.len());
    let mut worst = [0.0_f64; 3];
    for c in &f.cases {
        let tag = format!(
            "{} ({}, period {}, n {}, two_sided {}, extrapolate {}, filt {:?})",
            c.name,
            c.model,
            c.period,
            c.x.len(),
            c.two_sided,
            c.extrapolate_trend,
            c.filt.as_ref().map(Vec::len)
        );
        let mut opts = SeasonalDecomposeOptions::new()
            .model(match c.model.as_str() {
                "additive" => DecomposeModel::Additive,
                "multiplicative" => DecomposeModel::Multiplicative,
                m => panic!("unknown model {m}"),
            })
            .two_sided(c.two_sided)
            .extrapolate_trend(match &c.extrapolate_trend {
                Value::String(s) if s == "freq" => ExtrapolateTrend::Freq,
                Value::Number(n) => ExtrapolateTrend::Points(n.as_u64().unwrap() as usize),
                v => panic!("unknown extrapolate_trend {v}"),
            });
        if let Some(filt) = &c.filt {
            opts = opts.filt(filt.clone());
        }
        let res = seasonal_decompose(&c.x, c.period, &opts).unwrap();
        assert!(c.observed_is_x && c.weights_all_ones);
        assert_eq!(res.observed, c.x, "{tag}: observed");
        assert_eq!(res.weights, vec![1.0; c.x.len()], "{tag}: weights");
        assert_eq!(res.nobs, c.nobs, "{tag}: nobs");
        let scale = c.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let pairs = [
            ("trend", &res.trend, &c.trend),
            ("seasonal", &res.seasonal, &c.seasonal),
            ("resid", &res.resid, &c.resid),
        ];
        for (k, (what, got, want)) in pairs.into_iter().enumerate() {
            // The multiplicative components are of the size 1, not of the size of x.
            let s = if what == "trend" || c.model == "additive" {
                scale
            } else {
                1.0
            };
            let w = compare(&tag, what, got, want, s);
            worst[k] = worst[k].max(w);
        }
    }
    if std::env::var_os("FERROMETRICS_PRINT_MAX").is_some() {
        eprintln!(
            "largest |difference| / max|x| (1 for multiplicative seasonal and resid): trend {:e}, seasonal {:e}, resid {:e}",
            worst[0], worst[1], worst[2]
        );
    }
}
