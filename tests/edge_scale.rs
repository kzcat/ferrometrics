//! Data at the edge of double precision: very large or very small finite values
//! must give `Err`, never a panic and never `Ok` with zero, infinite or negative
//! statistics. Before 0.1.1 the cases below panicked in `SVD::rank` (NaN
//! singular values from overflowing sums of squares) or returned `Ok` with all
//! estimates zero (release builds) or a negative LM statistic.

use ferrometrics::discrete::{Logit, Probit};
use ferrometrics::genmod::{Family, Glm};
use ferrometrics::nalgebra::{DMatrix, DVector};
use ferrometrics::regression::{Gls, Ols, Wls};
use ferrometrics::stats::diagnostic::{het_breuschpagan, het_white};
use ferrometrics::tools::matrix_rank;

const N: usize = 30;

/// Constant column plus two columns of order `scale`.
fn design(scale: f64) -> DMatrix<f64> {
    DMatrix::from_fn(N, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64 * 0.37).sin() * scale,
        _ => (i as f64 * 0.11).cos() * scale,
    })
}

fn y() -> DVector<f64> {
    DVector::from_fn(N, |i, _| 1.0 + (i as f64 * 0.7).sin())
}

fn binary_y() -> DVector<f64> {
    DVector::from_fn(N, |i, _| f64::from(u8::from((i * 7) % 3 == 0)))
}

#[test]
fn ols_rejects_huge_designs() {
    for scale in [1e151, 1.3e154, 1e160, 1e200, 1e300] {
        assert!(
            Ols::new(y(), design(scale)).unwrap().fit().is_err(),
            "{scale:e}"
        );
    }
    let x = design(1.0) * 1e160;
    assert!(Ols::new(y() * 1e160, x).unwrap().fit().is_err());
}

#[test]
fn ols_still_fits_moderately_large_designs() {
    // Singular values up to about 1e149 are within the supported range.
    let r = Ols::new(y() * 1e140, design(1.0) * 1e140)
        .unwrap()
        .fit()
        .unwrap();
    let base = Ols::new(y(), design(1.0)).unwrap().fit().unwrap();
    for (a, b) in r.params.iter().zip(base.params.iter()) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} vs {b}");
    }
    assert!((r.rsquared - base.rsquared).abs() < 1e-12);
}

#[test]
fn wls_and_gls_reject_weights_that_blow_up_the_whitened_design() {
    assert!(
        Wls::new(y(), design(1e10), DVector::from_element(N, 1e300))
            .unwrap()
            .fit()
            .is_err()
    );
    for tiny in [5e-324, 1e-300] {
        let sigma = DMatrix::identity(N, N) * tiny;
        assert!(
            Gls::new(y(), design(1.0), sigma).unwrap().fit().is_err(),
            "{tiny:e}"
        );
    }
}

#[test]
fn glm_rejects_huge_designs() {
    let counts = DVector::from_fn(N, |i, _| (i % 4) as f64);
    for (family, response) in [(Family::Gaussian, y()), (Family::Poisson, counts)] {
        let fit = Glm::new(response, design(1e160), family).unwrap().fit();
        assert!(fit.is_err(), "{family:?}: {fit:?}");
    }
}

#[test]
fn logit_and_probit_reject_huge_designs() {
    assert!(
        Logit::new(binary_y(), design(1e200))
            .unwrap()
            .fit()
            .is_err()
    );
    assert!(
        Probit::new(binary_y(), design(1e200))
            .unwrap()
            .fit()
            .is_err()
    );
}

#[test]
fn het_tests_never_return_negative_statistics() {
    let resid = DVector::from_fn(N, |i, _| (i as f64 * 1.3).sin());
    // Columns 1e70 times larger than the constant: the constant falls below the
    // pseudo-inverse cut-off and the auxiliary R-squared would be negative.
    for scale in [1e70, 1e78, 1e160] {
        let x = design(scale);
        assert!(het_breuschpagan(&resid, &x, true).is_err(), "BP {scale:e}");
        assert!(
            het_breuschpagan(&resid, &x, false).is_err(),
            "BP nonrobust {scale:e}"
        );
        assert!(het_white(&resid, &x).is_err(), "White {scale:e}");
    }
    // The same tests on well-scaled data still work and give non-negative LM.
    let ok = design(1.0);
    assert!(het_breuschpagan(&resid, &ok, true).unwrap().lm >= 0.0);
    assert!(het_white(&resid, &ok).unwrap().lm >= 0.0);
}

#[test]
fn matrix_rank_of_extreme_matrices() {
    assert_eq!(matrix_rank(&(design(1.0) * 1e300)).unwrap(), 3);
    assert_eq!(matrix_rank(&(design(1.0) * 1e-300)).unwrap(), 3);
    assert!(matrix_rank(&DMatrix::from_element(100, 2, f64::MAX / 2.0)).is_err());
}
