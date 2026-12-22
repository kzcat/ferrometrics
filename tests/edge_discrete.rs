//! Invalid input to Logit and Probit returns `Err`.

use ferrometrics::Error;
use ferrometrics::discrete::{BinaryResults, Logit, Probit};
use ferrometrics::tools::add_constant;
use nalgebra::{DMatrix, DVector};

fn data() -> (DVector<f64>, DMatrix<f64>) {
    let z: Vec<f64> = (0..12).map(|i| (i as f64 - 5.5) / 3.0).collect();
    let y = vec![0., 0., 1., 0., 0., 1., 0., 1., 1., 0., 1., 1.];
    (
        DVector::from_vec(y),
        add_constant(&DMatrix::from_column_slice(12, 1, &z)),
    )
}

fn fit_both(y: DVector<f64>, x: DMatrix<f64>) -> Vec<ferrometrics::Result<BinaryResults>> {
    vec![
        Logit::new(y.clone(), x.clone()).and_then(|m| m.fit()),
        Probit::new(y, x).and_then(|m| m.fit()),
    ]
}

#[test]
fn valid_data_fits_without_separation() {
    let (y, x) = data();
    for r in fit_both(y, x) {
        let r = r.unwrap();
        assert!(r.converged);
        assert!(!r.perfect_separation);
    }
}

#[test]
fn empty_mismatched_and_non_finite() {
    let (y, x) = data();
    for r in fit_both(DVector::zeros(0), DMatrix::zeros(0, 2)) {
        assert!(r.is_err());
    }
    for r in fit_both(y.clone(), DMatrix::zeros(12, 0)) {
        assert!(r.is_err());
    }
    for r in fit_both(y.clone(), x.rows(0, 11).into_owned()) {
        assert!(matches!(r, Err(Error::DimensionMismatch { .. })));
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut y2 = y.clone();
        y2[0] = bad;
        for r in fit_both(y2, x.clone()) {
            assert!(r.is_err());
        }
        let mut x2 = x.clone();
        x2[(3, 1)] = bad;
        for r in fit_both(y.clone(), x2) {
            assert!(r.is_err());
        }
    }
}

#[test]
fn response_outside_unit_interval() {
    let (mut y, x) = data();
    y[0] = 2.0;
    for r in fit_both(y.clone(), x.clone()) {
        assert!(r.is_err());
    }
    y[0] = -1.0;
    for r in fit_both(y, x) {
        assert!(r.is_err());
    }
}

#[test]
fn probit_rejects_fractional_response() {
    // statsmodels: ValueError "endog must be binary, either 0 or 1" (issue #53).
    let (mut y, x) = data();
    for v in [0.25, 0.5, 0.999] {
        y[0] = v;
        let r = Probit::new(y.clone(), x.clone());
        assert!(matches!(r, Err(Error::InvalidInput(_))), "{v}: {r:?}");
        // Logit accepts it, as statsmodels does.
        assert!(
            Logit::new(y.clone(), x.clone()).unwrap().fit().is_ok(),
            "{v}"
        );
    }
    // The issue's example.
    let x6 = DMatrix::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y6 = DVector::from_vec(vec![0.0, 0.25, 0.5, 1.0, 0.25, 0.0]);
    assert!(Probit::new(y6, x6).is_err());
}

#[test]
fn fractional_response_without_null_model_is_rejected() {
    // Every response is above 0.5 and none equals 0.5: the supremum of the null
    // log-likelihood is 0 (a perfect null fit), so prsquared would be infinite, as for
    // a constant response.
    let (_, x) = data();
    let y = DVector::from_vec(vec![
        0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
    ]);
    assert!(matches!(
        Logit::new(y.clone(), x.clone()),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        Logit::new(y.map(|v| 1.0 - v), x),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn fractional_responses_at_the_edges_of_the_unit_interval() {
    // Responses next to 0 and 1 and values with q = 2y - 1 near zero must give finite
    // statistics or an `Err`, never NaN or a hang.
    let (_, x) = data();
    let y = DVector::from_vec(vec![
        1e-300,
        0.5,
        0.5 + 1e-15,
        1.0 - 1e-16,
        0.0,
        1.0,
        0.5 - 1e-15,
        0.3,
        0.7,
        1e-12,
        1.0,
        0.0,
    ]);
    if let Ok(r) = Logit::new(y, x).and_then(|m| m.fit()) {
        assert!(r.llnull.is_finite() && r.llr.is_finite() && r.prsquared.is_finite());
    }
}

#[test]
fn constant_response_is_rejected() {
    // statsmodels fits this without converging and reports prsquared = inf.
    let (_, x) = data();
    for c in [0.0, 1.0] {
        for r in fit_both(DVector::from_element(12, c), x.clone()) {
            assert!(matches!(r, Err(Error::InvalidInput(_))), "{r:?}");
        }
    }
}

#[test]
fn collinear_design_is_an_error() {
    let (y, x) = data();
    let dup = DMatrix::from_fn(12, 3, |i, j| if j < 2 { x[(i, j)] } else { x[(i, 1)] });
    for r in fit_both(y, dup) {
        assert!(r.is_err());
    }
}

#[test]
fn too_few_observations() {
    let y = DVector::from_vec(vec![0.0, 1.0]);
    let x = add_constant(&DMatrix::from_column_slice(2, 1, &[1.0, 2.0]));
    for r in fit_both(y, x) {
        assert!(r.is_err());
    }
}

#[test]
fn conf_int_alpha() {
    let (y, x) = data();
    for r in fit_both(y, x) {
        let r = r.unwrap();
        for a in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert!(r.conf_int(a).is_err(), "alpha = {a}");
        }
        assert!(r.conf_int(0.05).is_ok());
    }
}

#[test]
fn perfect_separation_is_flagged() {
    let z: Vec<f64> = (1..=10).map(f64::from).collect();
    let y = DVector::from_iterator(10, z.iter().map(|v| f64::from(u8::from(*v > 5.0))));
    let x = add_constant(&DMatrix::from_column_slice(10, 1, &z));
    for r in fit_both(y, x) {
        // Like statsmodels, fitting succeeds (with a warning there, a flag here).
        let r = r.unwrap();
        assert!(r.perfect_separation);
        assert!(!r.converged);
        assert!(r.params.iter().all(|p| p.is_finite()));
    }
}
