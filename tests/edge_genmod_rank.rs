//! A robust GLM covariance needs a full-rank design (found by the differential harness): with a
//! rank-deficient design the Hessian is singular, and statsmodels inverts it with
//! `numpy.linalg.inv` and returns arbitrary numbers. ferrometrics returns an `Err` every time.
//! It used to return an `Err` or an `Ok` with NaN statistics, depending on rounding noise.

use ferrometrics::genmod::{CovType, Family, FitOptions, Glm, Link};
use nalgebra::{DMatrix, DVector};

/// Deterministic pseudo-random data, `n` rows, with column 3 an exact linear combination.
fn design(n: usize, salt: usize) -> (DVector<f64>, DMatrix<f64>) {
    let u =
        |i: usize, j: usize| ((i * 31 + j * 17 + salt * 7 + 5) as f64 * 0.618_033_988_7).fract();
    let x = DMatrix::from_fn(n, 4, |i, j| match j {
        0 => 1.0,
        1 => u(i, 1) * 2.0 - 1.0,
        2 => u(i, 2) * 3.0,
        _ => 0.3 * (u(i, 1) * 2.0 - 1.0) - 1.7 * (u(i, 2) * 3.0),
    });
    let y = DVector::from_fn(n, |i, _| 0.5 + 3.0 * u(i, 3));
    (y, x)
}

#[test]
fn robust_covariance_of_a_rank_deficient_design_is_an_error() {
    for salt in 0..40 {
        let n = 12 + 3 * salt;
        let (y, x) = design(n, salt);
        let m = Glm::new(y, x, Family::InverseGaussian)
            .unwrap()
            .link(Link::InverseSquared)
            .unwrap();
        for cov in [CovType::Hc0, CovType::Hc1, CovType::Hc3, CovType::hac(2)] {
            let r = m.fit_with(&FitOptions::new().cov_type(cov));
            assert!(r.is_err(), "salt {salt} {cov:?}: {r:?}");
        }
        // The classical covariance of the same design is defined (pseudo-inverse).
        // (the IRLS itself may fail for this link on some of the draws)
        if let Ok(res) = m.fit() {
            assert!(res.bse.iter().all(|v| v.is_finite()), "salt {salt}");
        }
    }
}
