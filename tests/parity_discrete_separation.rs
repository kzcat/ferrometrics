//! Perfect separation flag of Logit/Probit against the `PerfectSeparationWarning` of
//! statsmodels. Regenerate fixtures with `uv run tools/gen_fixtures.py discrete_separation`.

use ferrometrics::discrete::{BinaryResults, Logit, Probit};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    model: String,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    perfect_separation: bool,
    converged: bool,
    iterations: usize,
    params: Vec<f64>,
}

fn fit(name: &str) -> (Fixture, BinaryResults) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let x = DMatrix::from_row_iterator(f.x.len(), f.x[0].len(), f.x.iter().flatten().copied());
    let y = DVector::from_vec(f.y.clone());
    let res = match f.model.as_str() {
        "logit" => Logit::new(y, x).unwrap().fit().unwrap(),
        "probit" => Probit::new(y, x).unwrap().fit().unwrap(),
        other => panic!("unknown model {other}"),
    };
    (f, res)
}

fn check(name: &str) {
    let (f, res) = fit(name);
    assert_eq!(res.perfect_separation, f.perfect_separation, "{name}: flag");
    assert_eq!(res.converged, f.converged, "{name}: converged");
    assert_eq!(res.iterations, f.iterations, "{name}: iterations");
    assert!(res.params.iter().all(|p| p.is_finite()), "{name}: finite");
    if f.perfect_separation {
        // The estimates of a separated fit are not identified: the Hessian underflows
        // and the 1e-10 ridge decides the last Newton steps, so params depend on
        // floating-point round-off (-211 vs -396 for the intercept of the logit case).
        // Only the diagnostics above are comparable.
        return;
    }
    for (i, (g, w)) in res.params.iter().zip(&f.params).enumerate() {
        assert!(
            approx::relative_eq!(*g, *w, max_relative = 1e-8, epsilon = 1e-12),
            "{name}: params[{i}] got {g}, want {w}"
        );
    }
}

#[test]
fn logit_separated() {
    check("logit_separated");
}

#[test]
fn probit_separated() {
    check("probit_separated");
}

#[test]
fn logit_overlap() {
    check("logit_overlap");
}

#[test]
fn probit_overlap() {
    check("probit_overlap");
}
