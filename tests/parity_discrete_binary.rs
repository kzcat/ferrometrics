//! Parity tests for `ferrometrics::discrete::{Logit, Probit}` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py discrete_binary`.

use ferrometrics::discrete::{Logit, Probit};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    model: String,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    params: Vec<f64>,
    bse: Vec<f64>,
    tvalues: Vec<f64>,
    pvalues: Vec<f64>,
    conf_int_lower: Vec<f64>,
    conf_int_upper: Vec<f64>,
    cov_params: Vec<Vec<f64>>,
    llf: f64,
    llnull: f64,
    #[serde(deserialize_with = "number_or_inf")]
    prsquared: f64,
    llr: f64,
    llr_pvalue: f64,
    aic: f64,
    bic: f64,
    df_model: f64,
    df_resid: f64,
    nobs: f64,
    converged: bool,
    iterations: usize,
    /// Only the fractional-response fixtures: `llnull` of the same Nelder-Mead fit with
    /// xtol=1e-12 and ftol=1e-14, i.e. the maximum of the null objective.
    #[serde(default)]
    llnull_tight: Option<f64>,
}

/// JSON has no infinity: the fixtures write an infinite `prsquared` as `\"inf\"`.
fn number_or_inf<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    use serde::de::Error;
    match serde_json::Value::deserialize(d)? {
        serde_json::Value::Number(n) => n.as_f64().ok_or_else(|| D::Error::custom("not an f64")),
        serde_json::Value::String(s) if s == "inf" => Ok(f64::INFINITY),
        serde_json::Value::String(s) if s == "-inf" => Ok(f64::NEG_INFINITY),
        other => Err(D::Error::custom(format!("unexpected {other}"))),
    }
}

/// Relative tolerance for Newton-Raphson MLE results.
///
/// statsmodels stops once every parameter moves by less than 1e-8, and Newton
/// converges quadratically, so both implementations sit essentially on the exact
/// MLE. The remaining differences (about 1e-10 measured) come from the linear
/// algebra backends and the 1e-10 Hessian ridge. 1e-8 is tighter than the 1e-7
/// default.
const TOL: f64 = 1e-8;

/// Absolute floor for values that are exactly zero or vanishingly small.
const ABS: f64 = 1e-12;

fn close(g: f64, w: f64) -> bool {
    approx::relative_eq!(g, w, max_relative = TOL, epsilon = ABS)
}

fn check_vec(name: &str, got: &DVector<f64>, want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(close(*g, *w), "{name}[{i}]: got {g}, want {w}");
    }
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = f.x.len();
    let cols = f.x[0].len();
    let x = DMatrix::from_row_iterator(rows, cols, f.x.iter().flatten().copied());
    let y = DVector::from_vec(f.y.clone());
    let res = match f.model.as_str() {
        "logit" => Logit::new(y, x).unwrap().fit().unwrap(),
        "probit" => Probit::new(y, x).unwrap().fit().unwrap(),
        other => panic!("unknown model {other}"),
    };

    assert_eq!(res.converged, f.converged, "converged");
    assert_eq!(res.iterations, f.iterations, "iterations");

    check_vec("params", &res.params, &f.params);
    check_vec("bse", &res.bse, &f.bse);
    check_vec("tvalues", &res.tvalues, &f.tvalues);
    check_vec("pvalues", &res.pvalues, &f.pvalues);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    check_vec("conf_int_lower", &lo, &f.conf_int_lower);
    check_vec("conf_int_upper", &hi, &f.conf_int_upper);
    for (i, row) in f.cov_params.iter().enumerate() {
        for (j, w) in row.iter().enumerate() {
            let g = res.cov_params[(i, j)];
            let scale = (res.cov_params[(i, i)] * res.cov_params[(j, j)]).sqrt();
            assert!(
                (g - w).abs() <= TOL * scale.max(w.abs()) + ABS,
                "cov_params[{i}][{j}]: got {g}, want {w}"
            );
        }
    }
    if let Some(tight) = f.llnull_tight {
        // The default statsmodels llnull stops within 2e-9 of the maximum (Nelder-Mead
        // with xtol=ftol=1e-4); ferrometrics computes the maximum itself.
        assert!(
            approx::relative_eq!(res.llnull, tight, max_relative = 1e-11, epsilon = 1e-12),
            "llnull: got {}, maximum {tight}",
            res.llnull
        );
    }
    for (n, g, w) in [
        ("llf", res.llf, f.llf),
        ("llnull", res.llnull, f.llnull),
        ("prsquared", res.prsquared, f.prsquared),
        ("llr", res.llr, f.llr),
        ("llr_pvalue", res.llr_pvalue, f.llr_pvalue),
        ("aic", res.aic, f.aic),
        ("bic", res.bic, f.bic),
        ("df_model", res.df_model, f.df_model),
        ("df_resid", res.df_resid, f.df_resid),
        ("nobs", res.nobs, f.nobs),
    ] {
        assert!(close(g, w), "{n}: got {g}, want {w}");
    }
}

#[test]
fn logit_spector() {
    run("logit_spector");
}

#[test]
fn probit_spector() {
    run("probit_spector");
}

#[test]
fn logit_synthetic() {
    run("logit_synthetic");
}

#[test]
fn probit_synthetic() {
    run("probit_synthetic");
}

#[test]
fn logit_without_constant() {
    run("logit_noconst_synthetic");
}

#[test]
fn probit_without_constant() {
    run("probit_noconst_synthetic");
}

#[test]
fn logit_fractional_issue_54() {
    // llnull is above llf, so llr is negative and llr_pvalue is 1.
    run("logit_fractional_issue");
}

#[test]
fn logit_fractional_interior() {
    run("logit_fractional_interior");
}

#[test]
fn logit_fractional_mixed_with_zeros_and_ones() {
    run("logit_fractional_mixed");
}

#[test]
fn logit_fractional_without_constant() {
    run("logit_fractional_noconst");
}

#[test]
fn logit_fractional_without_null_maximum() {
    // Every response is at least 0.5: llnull is the supremum, (number of 0.5) * ln(0.5).
    run("logit_fractional_no_null_maximum");
}

#[test]
fn logit_fractional_rates_below_half() {
    // llnull = 0 (the supremum), llr < 0, llr_pvalue = 1, prsquared = inf.
    run("logit_fractional_rates_below_half");
}

#[test]
fn logit_fractional_rates_above_half() {
    run("logit_fractional_rates_above_half");
}

#[test]
fn logit_fractional_rates_with_zeros() {
    run("logit_fractional_rates_with_zeros");
}

#[test]
fn logit_fractional_constant_quarter() {
    run("logit_fractional_constant_quarter");
}

#[test]
fn logit_fractional_constant_half() {
    run("logit_fractional_constant_half");
}

// Ill-conditioned Hessians (issue #121): the covariance is the inverse of the Hessian, and
// nalgebra's `try_inverse` uses cofactor formulas for 2 to 4 rows. The 4-parameter Logit
// below (Hessian condition 3.6e8) misses `bse` by 2e-8 with them and by 1e-9 with LU.

#[test]
fn logit_ill_conditioned_two_parameters() {
    run("illcond_logit_p2_300");
}

#[test]
fn logit_ill_conditioned_three_parameters() {
    run("illcond_logit_p3_0.001");
}

#[test]
fn probit_ill_conditioned_three_parameters() {
    run("illcond_probit_p3_0.001");
}

#[test]
fn probit_ill_conditioned_four_parameters() {
    run("illcond_probit_p4_0.001");
}

#[test]
fn logit_ill_conditioned_four_parameters() {
    run("illcond_logit_p4_0.0001");
}

#[test]
fn rejects_response_outside_unit_interval() {
    let x = DMatrix::from_element(3, 1, 1.0);
    assert!(Logit::new(DVector::from_vec(vec![0.0, 1.0, 2.0]), x).is_err());
}

#[test]
fn probit_rejects_fractional_response_like_statsmodels() {
    #[derive(Deserialize)]
    struct Rejected {
        y: Vec<f64>,
        x: Vec<Vec<f64>>,
        error: Message,
    }
    #[derive(Deserialize)]
    struct Message {
        #[serde(rename = "type")]
        kind: String,
        message: String,
    }
    for name in [
        "probit_fractional_rejected_issue",
        "probit_fractional_rejected_half",
        "probit_fractional_rejected_near_one",
    ] {
        let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
        let f: Rejected = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(f.error.kind, "ValueError", "{name}");
        let x = DMatrix::from_row_iterator(f.x.len(), f.x[0].len(), f.x.iter().flatten().copied());
        let err = Probit::new(DVector::from_vec(f.y.clone()), x.clone()).unwrap_err();
        assert!(
            err.to_string().contains(&f.error.message),
            "{name}: got {err}, statsmodels says {}",
            f.error.message
        );
        // The same response is fine for Logit.
        assert!(Logit::new(DVector::from_vec(f.y), x).is_ok(), "{name}");
    }
}
