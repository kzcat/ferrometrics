//! Invalid input to the regression models returns `Err` (never a panic or a silent NaN).

use ferrometrics::Error;
use ferrometrics::regression::{CovType, Gls, Ols, RegressionResults, Wls};
use ferrometrics::tools::{add_constant, matrix_rank};
use nalgebra::{DMatrix, DVector};

fn data() -> (DVector<f64>, DMatrix<f64>) {
    let x = DMatrix::from_column_slice(6, 1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let y = DVector::from_vec(vec![1.1, 2.3, 2.9, 4.2, 4.8, 6.1]);
    (y, add_constant(&x))
}

fn fitted() -> RegressionResults {
    let (y, x) = data();
    Ols::new(y, x).unwrap().fit().unwrap()
}

const BAD_ALPHAS: [f64; 6] = [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY];

#[test]
fn empty_and_mismatched_designs() {
    let (y, x) = data();
    let empty_y = DVector::<f64>::zeros(0);
    assert!(Ols::new(empty_y.clone(), DMatrix::zeros(0, 2)).is_err());
    assert!(Ols::new(y.clone(), DMatrix::zeros(6, 0)).is_err());
    assert!(Ols::new(y.clone(), x.rows(0, 5).into_owned()).is_err());
    assert!(Wls::new(empty_y.clone(), DMatrix::zeros(0, 1), DVector::zeros(0)).is_err());
    assert!(Gls::new(empty_y, DMatrix::zeros(0, 1), DMatrix::zeros(0, 0)).is_err());
}

#[test]
fn non_finite_data() {
    let (y, x) = data();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut y2 = y.clone();
        y2[2] = bad;
        assert_eq!(Ols::new(y2, x.clone()).unwrap_err(), Error::NonFinite);
        let mut x2 = x.clone();
        x2[(3, 1)] = bad;
        assert_eq!(Ols::new(y.clone(), x2).unwrap_err(), Error::NonFinite);
    }
}

#[test]
fn too_few_observations() {
    let y = DVector::from_vec(vec![1.0, 2.0]);
    let x = add_constant(&DMatrix::from_column_slice(2, 1, &[1.0, 2.0]));
    assert!(Ols::new(y, x).unwrap().fit().is_err());
}

#[test]
fn overflowing_data_is_an_error() {
    let (y, x) = data();
    let res = Ols::new(y * 1e200, x).unwrap().fit();
    assert!(res.is_err(), "{res:?}");
}

#[test]
fn conf_int_alpha() {
    let res = fitted();
    for a in BAD_ALPHAS {
        assert!(res.conf_int(a).is_err(), "alpha = {a}");
    }
    assert!(res.conf_int(0.05).is_ok());
}

#[test]
fn wls_weights() {
    let (y, x) = data();
    let w = |v: Vec<f64>| DVector::from_vec(v);
    // Wrong length.
    assert!(Wls::new(y.clone(), x.clone(), w(vec![1.0; 5])).is_err());
    // Zero, negative, non-finite.
    let mut zero = vec![1.0; 6];
    zero[3] = 0.0;
    let err = Wls::new(y.clone(), x.clone(), w(zero)).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("drop")),
        "{err}"
    );
    assert!(Wls::new(y.clone(), x.clone(), w(vec![0.0; 6])).is_err());
    assert!(Wls::new(y.clone(), x.clone(), w(vec![1.0, 1.0, -1.0, 1.0, 1.0, 1.0])).is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut v = vec![1.0; 6];
        v[0] = bad;
        assert!(Wls::new(y.clone(), x.clone(), w(v)).is_err());
    }
    // Strictly positive weights are fine and give a finite log-likelihood.
    let res = Wls::new(y, x, w(vec![0.5, 1.0, 2.0, 1.0, 0.5, 3.0]))
        .unwrap()
        .fit()
        .unwrap();
    assert!(res.llf.is_finite());
}

#[test]
fn gls_sigma() {
    let (y, x) = data();
    let n = 6;
    let id = DMatrix::<f64>::identity(n, n);
    assert!(Gls::new(y.clone(), x.clone(), id.clone()).is_ok());

    // Not square / wrong size.
    assert!(Gls::new(y.clone(), x.clone(), DMatrix::identity(5, 5)).is_err());
    assert!(Gls::new(y.clone(), x.clone(), DMatrix::zeros(6, 5)).is_err());
    // Non-finite.
    for bad in [f64::NAN, f64::INFINITY] {
        let mut s = id.clone();
        s[(1, 1)] = bad;
        assert!(Gls::new(y.clone(), x.clone(), s).is_err());
    }
    // Asymmetric.
    let mut asym = id.clone();
    asym[(0, 1)] = 0.3;
    let err = Gls::new(y.clone(), x.clone(), asym).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("symmetric")),
        "{err}"
    );
    // Symmetric but not positive definite.
    let mut not_pd = id.clone();
    not_pd[(0, 1)] = 2.0;
    not_pd[(1, 0)] = 2.0;
    let err = Gls::new(y.clone(), x.clone(), not_pd).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("positive definite")),
        "{err}"
    );
    // Zero and negative-definite matrices.
    assert!(Gls::new(y.clone(), x.clone(), DMatrix::zeros(n, n)).is_err());
    assert!(Gls::new(y, x, -id).is_err());
}

#[test]
fn hac_correction_needs_more_observations_than_columns() {
    // 3 observations, 4 columns (two duplicated): rank 2, so OLS fits, but
    // nobs / (nobs - k) is undefined.
    let y = DVector::from_vec(vec![1.0, 2.0, 4.0]);
    let x = DMatrix::from_row_slice(
        3,
        4,
        &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 3.0],
    );
    let res = Ols::new(y, x).unwrap().fit().unwrap();
    let corrected = CovType::Hac {
        maxlags: 1,
        use_correction: true,
    };
    assert!(res.get_robustcov_results(corrected, None).is_err());
    let plain = CovType::Hac {
        maxlags: 1,
        use_correction: false,
    };
    assert!(res.get_robustcov_results(plain, None).is_ok());
}

#[test]
fn summary_does_not_panic() {
    let s = fitted().summary();
    assert!(s.contains("OLS Regression Results"));
}

#[test]
fn tools_matrix_rank() {
    assert_eq!(matrix_rank(&DMatrix::zeros(0, 3)), Ok(0));
    assert_eq!(matrix_rank(&DMatrix::identity(3, 3)), Ok(3));
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            matrix_rank(&DMatrix::from_element(2, 2, bad)),
            Err(Error::NonFinite)
        );
    }
    // add_constant accepts empty matrices.
    assert_eq!(add_constant(&DMatrix::zeros(0, 0)).shape(), (0, 1));
    assert_eq!(add_constant(&DMatrix::zeros(3, 0)).shape(), (3, 1));
}

#[test]
fn degenerate_responses_do_not_panic() {
    // All-zero and constant responses: statsmodels returns NaN or infinite
    // statistics (0/0), documented on `RegressionResults`. They must not panic,
    // including in the p-values, the robust covariances and `summary()`.
    let (_, x) = data();
    let hac = CovType::Hac {
        maxlags: 2,
        use_correction: false,
    };
    for y in [DVector::zeros(6), DVector::from_element(6, 1.0)] {
        let res = Ols::new(y.clone(), x.clone()).unwrap().fit().unwrap();
        let _ = res.summary();
        for c in [CovType::Hc0, CovType::Hc1, CovType::Hc2, CovType::Hc3, hac] {
            res.get_robustcov_results(c, None).unwrap();
        }
        let w = DVector::from_element(6, 2.0);
        let _ = Wls::new(y, x.clone(), w).unwrap().fit().unwrap().summary();
    }
    let res = Ols::new(DVector::zeros(6), x).unwrap().fit().unwrap();
    assert!(res.fvalue.is_nan() && res.f_pvalue.is_nan() && res.rsquared.is_nan());
}
