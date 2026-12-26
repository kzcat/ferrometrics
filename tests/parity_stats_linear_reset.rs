//! Parity tests for `statsmodels.stats.diagnostic.linear_reset` (Ramsey's RESET).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py stats_linear_reset`.

use ferrometrics::regression::CovType;
use ferrometrics::stats::contrast::WaldDistribution;
use ferrometrics::stats::diagnostic::{ResetPower, ResetTestType, linear_reset};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

/// Relative tolerance (project default): two OLS fits and a Wald test, all closed form.
const TOL: f64 = 1e-7;

fn close(label: &str, got: f64, want: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = TOL, epsilon = 1e-12),
        "{label}: got {got}, want {want}"
    );
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let y = DVector::from_vec(floats(&f["y"]));
    let rows: Vec<Vec<f64>> = f["exog"].as_array().unwrap().iter().map(floats).collect();
    let exog = DMatrix::from_row_iterator(rows.len(), rows[0].len(), rows.into_iter().flatten());
    for c in f["calls"].as_array().unwrap() {
        let power = match &c["power"] {
            Value::Array(a) => {
                ResetPower::List(a.iter().map(|p| p.as_u64().unwrap() as usize).collect())
            }
            p => ResetPower::Max(p.as_u64().unwrap() as usize),
        };
        let test_type = match c["test_type"].as_str().unwrap() {
            "fitted" => ResetTestType::Fitted,
            "exog" => ResetTestType::Exog,
            other => panic!("unknown test_type {other}"),
        };
        let use_f = c["use_f"].as_bool().unwrap();
        let cov_type = match c["cov_type"].as_str().unwrap() {
            "nonrobust" => CovType::NonRobust,
            "HC0" => CovType::Hc0,
            "HC1" => CovType::Hc1,
            "HC2" => CovType::Hc2,
            "HC3" => CovType::Hc3,
            other => panic!("unknown cov_type {other}"),
        };
        let label = format!("{name} {}", c);
        let got = linear_reset(&y, &exog, power, test_type, use_f, cov_type).unwrap();
        close(
            &format!("{label} statistic"),
            got.statistic,
            c["statistic"].as_f64().unwrap(),
        );
        close(
            &format!("{label} pvalue"),
            got.pvalue,
            c["pvalue"].as_f64().unwrap(),
        );
        close(
            &format!("{label} df_num"),
            got.df_num,
            c["df_num"].as_f64().unwrap(),
        );
        match c["df_denom"].as_f64() {
            Some(d) => {
                assert_eq!(got.distribution, WaldDistribution::F, "{label}");
                close(&format!("{label} df_denom"), got.df_denom.unwrap(), d);
            }
            None => {
                assert_eq!(got.distribution, WaldDistribution::ChiSquared, "{label}");
                assert_eq!(got.df_denom, None, "{label}");
            }
        }
    }
}

#[test]
fn linear_model() {
    run("stats_linear_reset_linear");
}

#[test]
fn missing_square() {
    run("stats_linear_reset_missing_square");
}

#[test]
fn heteroskedastic_errors() {
    run("stats_linear_reset_heteroskedastic");
}

#[test]
fn no_constant() {
    run("stats_linear_reset_no_constant");
}

#[test]
fn small_sample() {
    run("stats_linear_reset_small");
}

#[test]
fn implicit_constant_and_two_valued_column() {
    run("stats_linear_reset_implicit_const");
}

#[test]
fn rank_deficient_design() {
    run("stats_linear_reset_rank_deficient");
}

#[test]
fn trend() {
    run("stats_linear_reset_trend");
}
