//! Edge cases of the GLM: invalid input returns `Err`, and an `Ok` result never
//! holds a non-finite number that invalid input caused.

use std::time::{Duration, Instant};

use ferrometrics::Error;
use ferrometrics::genmod::{CovType, Family, FitOptions, Glm, GlmResults, HacKernel, Link, Scale};
use nalgebra::{DMatrix, DVector};

const N: usize = 30;

/// Deterministic pseudo-random numbers in `[0, 1)`.
fn uniform(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        })
        .collect()
}

fn design(n: usize) -> DMatrix<f64> {
    let x1 = uniform(1, n);
    let x2 = uniform(2, n);
    DMatrix::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i] * 2.0 - 1.0,
        _ => x2[i] * 2.0 - 1.0,
    })
}

fn counts(n: usize) -> DVector<f64> {
    let u = uniform(3, n);
    DVector::from_fn(n, |i, _| (u[i] * 6.0).floor())
}

fn positive(n: usize) -> DVector<f64> {
    let u = uniform(4, n);
    DVector::from_fn(n, |i, _| 0.5 + u[i] * 3.0)
}

fn poisson() -> Glm {
    Glm::new(counts(N), design(N), Family::Poisson).unwrap()
}

fn is_invalid_input<T: std::fmt::Debug>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::InvalidInput(_)))
}

/// Every number of a successful fit that must be finite is.
fn assert_finite(r: &GlmResults, ctx: &str) {
    for (name, ok) in [
        ("params", r.params.iter().all(|v| v.is_finite())),
        ("bse", r.bse.iter().all(|v| v.is_finite())),
        ("cov_params", r.cov_params.iter().all(|v| v.is_finite())),
        (
            "normalized_cov_params",
            r.normalized_cov_params.iter().all(|v| v.is_finite()),
        ),
        ("fittedvalues", r.fittedvalues.iter().all(|v| v.is_finite())),
        ("scale", r.scale.is_finite()),
        ("deviance", r.deviance.is_finite()),
        ("null_deviance", r.null_deviance.is_finite()),
        ("pearson_chi2", r.pearson_chi2.is_finite()),
    ] {
        assert!(ok, "{ctx}: {name} is not finite");
    }
    if !matches!(r.family, Family::Tweedie { .. }) {
        assert!(r.llf.is_finite(), "{ctx}: llf is not finite");
        assert!(r.llnull.is_finite(), "{ctx}: llnull is not finite");
    }
}

// ---------------------------------------------------------------------------
// Links and families
// ---------------------------------------------------------------------------

#[test]
fn power_link_needs_a_finite_nonzero_exponent() {
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0] {
        // Poisson only accepts the named power links; Tweedie and negative binomial
        // accept any power link.
        for family in [Family::tweedie(1.5), Family::negative_binomial(1.0)] {
            let e = Glm::new(counts(N), design(N), family)
                .unwrap()
                .link(Link::Power(p))
                .unwrap_err();
            match e {
                Error::InvalidInput(m) => assert!(m.contains("exponent"), "{m}"),
                other => panic!("power {p}: unexpected {other:?}"),
            }
        }
    }
    // A fine exponent is accepted.
    let m = Glm::new(
        counts(N) + DVector::from_element(N, 1.0),
        design(N),
        Family::tweedie(1.5),
    )
    .unwrap()
    .link(Link::Power(0.5));
    assert!(m.is_ok());
}

#[test]
fn negative_binomial_link_needs_a_positive_alpha() {
    for alpha in [f64::NAN, f64::INFINITY, 0.0, -1.0, f64::NEG_INFINITY] {
        let m = Glm::new(counts(N), design(N), Family::negative_binomial(1.0)).unwrap();
        assert!(
            is_invalid_input(m.link(Link::NegativeBinomial(alpha))),
            "alpha {alpha}"
        );
    }
    let m = Glm::new(counts(N), design(N), Family::negative_binomial(1.0)).unwrap();
    assert!(m.link(Link::NegativeBinomial(0.5)).is_ok());
}

#[test]
fn family_parameters_are_validated() {
    for alpha in [f64::NAN, f64::INFINITY, 0.0, -0.5] {
        assert!(
            is_invalid_input(Glm::new(
                counts(N),
                design(N),
                Family::negative_binomial(alpha)
            )),
            "alpha {alpha}"
        );
        assert!(
            is_invalid_input(Glm::new(
                counts(N),
                design(N),
                Family::NegativeBinomial { alpha }
            )),
            "alpha {alpha}"
        );
    }
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            is_invalid_input(Glm::new(counts(N), design(N), Family::tweedie(p))),
            "{p}"
        );
        assert!(
            is_invalid_input(Glm::new(counts(N), design(N), Family::tweedie_eql(p))),
            "{p}"
        );
    }
    // eql needs 1 <= var_power <= 2, as in statsmodels.
    for p in [0.5, 2.5] {
        assert!(is_invalid_input(Glm::new(
            counts(N),
            design(N),
            Family::tweedie_eql(p)
        )));
    }
}

/// `Tweedie + Power(NaN)` used to fail later with "non-finite weights in IRLS".
#[test]
fn bad_link_is_reported_as_a_link_error() {
    let e = Glm::new(positive(N), design(N), Family::tweedie(1.5))
        .unwrap()
        .link(Link::Power(f64::NAN))
        .unwrap_err();
    assert!(e.to_string().contains("power link"), "{e}");
    assert!(!e.to_string().contains("IRLS"), "{e}");
}

/// The link and variance functions are public: no input makes them panic.
#[test]
fn link_functions_never_panic() {
    let links = [
        Link::Identity,
        Link::Log,
        Link::Logit,
        Link::Probit,
        Link::InversePower,
        Link::Sqrt,
        Link::InverseSquared,
        Link::Power(f64::NAN),
        Link::Power(0.0),
        Link::Power(2.5),
        Link::LogC,
        Link::Cauchy,
        Link::CLogLog,
        Link::LogLog,
        Link::NegativeBinomial(f64::NAN),
        Link::NegativeBinomial(-1.0),
        Link::NegativeBinomial(0.5),
    ];
    let values = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1e300,
        -1.0,
        -0.0,
        0.0,
        1e-300,
        0.5,
        1.0,
        2.0,
        1e300,
    ];
    let families = [
        Family::Gaussian,
        Family::Binomial,
        Family::Poisson,
        Family::Gamma,
        Family::InverseGaussian,
        Family::negative_binomial(f64::NAN),
        Family::negative_binomial(1.0),
        Family::tweedie(f64::NAN),
        Family::tweedie(1.5),
        Family::tweedie_eql(3.0),
    ];
    for link in links {
        for v in values {
            let _ = (link.link(v), link.inverse(v), link.deriv(v), link.deriv2(v));
        }
    }
    for family in families {
        let _ = (family.default_link(), format!("{family:?}"));
        for v in values {
            let _ = family.variance(v);
        }
    }
}

#[test]
fn link_must_suit_the_family() {
    assert!(is_invalid_input(poisson().link(Link::Logit)));
    assert!(is_invalid_input(
        Glm::new(counts(N), design(N), Family::Gaussian)
            .unwrap()
            .link(Link::Cauchy)
    ));
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

#[test]
fn invalid_designs_are_errors() {
    let x = design(N);
    let y = counts(N);
    assert!(Glm::new(DVector::zeros(0), DMatrix::zeros(0, 2), Family::Poisson).is_err());
    assert!(Glm::new(y.clone(), DMatrix::zeros(N, 0), Family::Poisson).is_err());
    assert!(Glm::new(y.clone(), x.rows(0, N - 1).into_owned(), Family::Poisson).is_err());
    let mut bad = x.clone();
    bad[(3, 1)] = f64::NAN;
    assert!(Glm::new(y.clone(), bad, Family::Poisson).is_err());
    let mut bad = x.clone();
    bad[(3, 1)] = f64::INFINITY;
    assert!(Glm::new(y.clone(), bad, Family::Poisson).is_err());
    let mut bad = y.clone();
    bad[4] = f64::NAN;
    assert!(Glm::new(bad, x.clone(), Family::Poisson).is_err());
    let mut bad = y.clone();
    bad[4] = f64::INFINITY;
    assert!(Glm::new(bad, x.clone(), Family::Poisson).is_err());
    // Outside the support of the family.
    let mut bad = y.clone();
    bad[4] = -1.0;
    assert!(Glm::new(bad.clone(), x.clone(), Family::Poisson).is_err());
    assert!(Glm::new(bad, x.clone(), Family::negative_binomial(1.0)).is_err());
    assert!(Glm::new(y.clone(), x.clone(), Family::Binomial).is_err());
    let mut zero = positive(N);
    zero[0] = 0.0;
    assert!(Glm::new(zero.clone(), x.clone(), Family::Gamma).is_err());
    assert!(Glm::new(zero, x, Family::InverseGaussian).is_err());
}

#[test]
fn binomial_counts_validation() {
    let s = counts(N);
    let f = DVector::from_element(N, 3.0);
    assert!(Glm::binomial_counts(&s, &f, design(N)).is_ok());
    assert!(Glm::binomial_counts(&s, &f.rows(0, N - 1).into_owned(), design(N)).is_err());
    assert!(Glm::binomial_counts(&s, &f, design(N - 1)).is_err());
    assert!(Glm::binomial_counts(&DVector::zeros(N), &DVector::zeros(N), design(N)).is_err());
    let mut bad = s.clone();
    bad[2] = f64::NAN;
    assert!(Glm::binomial_counts(&bad, &f, design(N)).is_err());
    bad[2] = f64::INFINITY;
    assert!(Glm::binomial_counts(&bad, &f, design(N)).is_err());
    bad[2] = -10.0;
    assert!(Glm::binomial_counts(&bad, &f, design(N)).is_err());
    let neg_failures = DVector::from_element(N, -1.0);
    assert!(Glm::binomial_counts(&s, &neg_failures, design(N)).is_err());
}

#[test]
fn names_must_match_the_design() {
    let m = poisson();
    assert!(m.clone().with_names("y", vec!["a".into()]).is_err());
    assert!(
        m.with_names("y", vec!["a".into(), "b".into(), "c".into()])
            .is_ok()
    );
}

// ---------------------------------------------------------------------------
// Offset, exposure and weights
// ---------------------------------------------------------------------------

#[test]
fn offset_must_be_finite_with_one_value_per_row() {
    assert!(poisson().offset(DVector::zeros(N)).is_ok());
    assert!(poisson().offset(DVector::zeros(N - 1)).is_err());
    assert!(poisson().offset(DVector::zeros(0)).is_err());
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut o = DVector::zeros(N);
        o[7] = v;
        assert!(poisson().offset(o).is_err(), "{v}");
    }
}

#[test]
fn exposure_must_be_finite_positive_with_one_value_per_row() {
    let ok = DVector::from_element(N, 2.0);
    assert!(poisson().exposure(&ok).is_ok());
    assert!(
        poisson()
            .exposure(&DVector::from_element(N + 1, 2.0))
            .is_err()
    );
    for v in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0] {
        let mut e = ok.clone();
        e[3] = v;
        assert!(poisson().exposure(&e).is_err(), "{v}");
    }
    // Exposure needs the log link, at fit time.
    let m = Glm::new(positive(N), design(N), Family::Gamma)
        .unwrap()
        .exposure(&ok)
        .unwrap();
    assert!(is_invalid_input(m.fit()));
    // ... and also with a log link set afterwards that is fine.
    let m = Glm::new(positive(N), design(N), Family::Gamma)
        .unwrap()
        .link(Link::Log)
        .unwrap()
        .exposure(&ok)
        .unwrap();
    assert!(m.fit().is_ok());
}

#[test]
fn weights_must_be_finite_and_non_negative() {
    let ones = DVector::from_element(N, 1.0);
    assert!(poisson().freq_weights(ones.clone()).is_ok());
    assert!(poisson().var_weights(ones.clone()).is_ok());
    for v in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut w = ones.clone();
        w[5] = v;
        assert!(poisson().freq_weights(w.clone()).is_err(), "freq {v}");
        assert!(poisson().var_weights(w).is_err(), "var {v}");
    }
    assert!(
        poisson()
            .freq_weights(DVector::from_element(N - 1, 1.0))
            .is_err()
    );
    assert!(
        poisson()
            .var_weights(DVector::from_element(N + 3, 1.0))
            .is_err()
    );
    assert!(poisson().var_weights(DVector::zeros(0)).is_err());
}

#[test]
fn weights_without_a_positive_sum_are_errors() {
    for m in [
        poisson().freq_weights(DVector::zeros(N)).unwrap(),
        poisson().var_weights(DVector::zeros(N)).unwrap(),
        poisson()
            .freq_weights(DVector::from_fn(N, |i, _| f64::from(u8::from(i % 2 == 0))))
            .unwrap()
            .var_weights(DVector::from_fn(N, |i, _| f64::from(u8::from(i % 2 == 1))))
            .unwrap(),
    ] {
        assert!(is_invalid_input(m.fit()));
    }
    // Weights that overflow when multiplied.
    let m = poisson()
        .freq_weights(DVector::from_element(N, 1e200))
        .unwrap()
        .var_weights(DVector::from_element(N, 1e200))
        .unwrap();
    assert!(m.fit().is_err());
}

#[test]
fn zero_weight_observations_fit_with_finite_robust_errors() {
    for cov in [
        CovType::Hc0,
        CovType::Hc1,
        CovType::Hc2,
        CovType::Hc3,
        CovType::hac(3),
        CovType::Hac {
            maxlags: 2,
            use_correction: true,
            kernel: HacKernel::Bartlett,
        },
    ] {
        for (zero_freq, zero_var) in [(true, false), (false, true), (true, true)] {
            let mut fw = DVector::from_element(N, 1.0);
            let mut vw = DVector::from_element(N, 1.0);
            if zero_freq {
                fw[0] = 0.0;
                fw[11] = 0.0;
            }
            if zero_var {
                vw[3] = 0.0;
                vw[N - 1] = 0.0;
            }
            for family in [Family::Poisson, Family::Gaussian, Family::Gamma] {
                let y = if matches!(family, Family::Poisson) {
                    counts(N)
                } else {
                    positive(N)
                };
                let m = Glm::new(y, design(N), family)
                    .unwrap()
                    .freq_weights(fw.clone())
                    .unwrap()
                    .var_weights(vw.clone())
                    .unwrap();
                let r = m.fit_with(&FitOptions::new().cov_type(cov)).unwrap();
                assert_finite(&r, &format!("{cov:?} {family:?} {zero_freq} {zero_var}"));
                assert!(r.bse.iter().all(|b| *b > 0.0));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fit options
// ---------------------------------------------------------------------------

#[test]
fn fixed_scale_must_be_finite_and_positive() {
    for s in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, -0.0] {
        assert!(
            is_invalid_input(poisson().fit_with(&FitOptions::new().scale(Scale::Fixed(s)))),
            "{s}"
        );
    }
    assert!(
        poisson()
            .fit_with(&FitOptions::new().scale(Scale::Fixed(2.5)))
            .is_ok()
    );
}

/// A perfect fit has a scale of zero: X2 and deviance scales are errors, not `Ok`
/// with zero standard errors.
#[test]
fn perfect_fit_scale_estimates_are_errors() {
    let x = design(N);
    let beta = DVector::from_vec(vec![1.0, 0.5, -0.25]);
    let y = &x * beta;
    let m = Glm::new(y, x, Family::Gaussian).unwrap();
    for scale in [Scale::Default, Scale::X2, Scale::Dev] {
        let r = m.fit_with(&FitOptions::new().scale(scale));
        assert!(
            r.is_err() || r.as_ref().unwrap().scale > 0.0,
            "{scale:?}: {r:?}"
        );
        if let Ok(r) = &r {
            assert_finite(r, &format!("{scale:?}"));
        }
    }
    // A scale that is given explicitly works.
    let r = m
        .fit_with(&FitOptions::new().scale(Scale::Fixed(1.0)))
        .unwrap();
    assert_finite(&r, "fixed");
}

/// A scale estimate that overflows is an error, not `Ok` with infinite standard errors.
#[test]
fn overflowing_scale_estimate_is_an_error() {
    let m = Glm::new(counts(N) * 1e200, design(N), Family::Gaussian).unwrap();
    for scale in [Scale::Default, Scale::X2, Scale::Dev] {
        assert!(
            is_invalid_input(m.fit_with(&FitOptions::new().scale(scale))),
            "{scale:?}"
        );
    }
}

/// With one row per parameter there are no residual degrees of freedom.
#[test]
fn no_residual_degrees_of_freedom_with_estimated_scale_is_an_error() {
    let x = design(N);
    let y = positive(N);
    // 3 parameters with total frequency weight of 3.
    let mut fw = DVector::zeros(N);
    fw[0] = 1.0;
    fw[1] = 1.0;
    fw[2] = 1.0;
    let m = Glm::new(y, x, Family::Gamma)
        .unwrap()
        .link(Link::Log)
        .unwrap()
        .freq_weights(fw)
        .unwrap();
    for scale in [Scale::Default, Scale::X2, Scale::Dev] {
        assert!(
            is_invalid_input(m.fit_with(&FitOptions::new().scale(scale))),
            "{scale:?}"
        );
    }
    // A fixed scale needs no degrees of freedom.
    let r = m.fit_with(&FitOptions::new().scale(Scale::Fixed(1.0)));
    if let Ok(r) = r {
        assert_finite(&r, "fixed");
    }
}

#[test]
fn as_many_rows_as_parameters_is_an_error() {
    let x = design(3);
    let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(Glm::new(y, x, Family::Poisson).unwrap().fit().is_err());
}

// ---------------------------------------------------------------------------
// Robust covariance
// ---------------------------------------------------------------------------

/// `maxlags` far above the number of observations must neither allocate a
/// vector of that length nor take long.
#[test]
fn huge_hac_maxlags_is_cheap() {
    let m = poisson();
    let started = Instant::now();
    for maxlags in [N, 5 * N, 200_000_000, usize::MAX / 2, usize::MAX] {
        for kernel in [HacKernel::Bartlett, HacKernel::Uniform] {
            let cov = CovType::Hac {
                maxlags,
                use_correction: false,
                kernel,
            };
            // The result is a covariance or a clear error (negative variance), never a
            // panic or an allocation of `maxlags` numbers.
            if let Ok(r) = m.fit_with(&FitOptions::new().cov_type(cov)) {
                assert_finite(&r, &format!("{maxlags} {kernel:?}"));
            }
        }
    }
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn hac_with_correction_needs_more_rows_than_parameters() {
    let x = design(4);
    let y = DVector::from_vec(vec![1.0, 0.0, 2.0, 3.0]);
    let m = Glm::new(y, x, Family::Poisson).unwrap();
    let cov = CovType::Hac {
        maxlags: 1,
        use_correction: true,
        kernel: HacKernel::Bartlett,
    };
    // 4 rows and 3 parameters is fine (n > k) ...
    let _ = m.fit_with(&FitOptions::new().cov_type(cov));
    // ... but a design with more columns than rows cannot get that far: it is rejected
    // when fitting.
    let wide = DMatrix::from_fn(3, 5, |i, j| ((i + 1) * (j + 2)) as f64 % 7.0);
    let m = Glm::new(
        DVector::from_vec(vec![1.0, 2.0, 3.0]),
        wide,
        Family::Poisson,
    )
    .unwrap();
    assert!(m.fit_with(&FitOptions::new().cov_type(cov)).is_err());
}

#[test]
fn hac_maxlags_zero_is_hc0() {
    let m = poisson();
    let a = m
        .fit_with(&FitOptions::new().cov_type(CovType::hac(0)))
        .unwrap();
    let b = m
        .fit_with(&FitOptions::new().cov_type(CovType::Hc0))
        .unwrap();
    for (x, y) in a.bse.iter().zip(&b.bse) {
        assert!((x - y).abs() <= 1e-12 * y.abs());
    }
}

// ---------------------------------------------------------------------------
// Degenerate data
// ---------------------------------------------------------------------------

#[test]
fn degenerate_data_gives_err_or_finite_results() {
    let x = design(N);
    let constant_col = DMatrix::from_fn(N, 3, |i, j| if j == 2 { 0.0 } else { x[(i, j)] });
    let duplicate_col = DMatrix::from_fn(N, 3, |i, j| if j == 2 { x[(i, 1)] } else { x[(i, j)] });
    let huge = &x * 1e150;
    let tiny = &x * 1e-150;
    let designs = [
        ("zero column", constant_col),
        ("duplicate column", duplicate_col),
        ("huge", huge),
        ("tiny", tiny),
        ("all zeros", DMatrix::zeros(N, 3)),
    ];
    let responses = [
        ("zeros", DVector::zeros(N)),
        ("constant", DVector::from_element(N, 2.0)),
        ("counts", counts(N)),
        ("huge counts", counts(N) * 1e300),
    ];
    for (dname, x) in &designs {
        for (yname, y) in &responses {
            for family in [Family::Poisson, Family::Gaussian] {
                let Ok(m) = Glm::new(y.clone(), x.clone(), family) else {
                    continue;
                };
                for cov in [CovType::NonRobust, CovType::Hc0, CovType::hac(2)] {
                    for scale in [Scale::Default, Scale::X2, Scale::Dev, Scale::Fixed(1.0)] {
                        let r = m.fit_with(&FitOptions::new().cov_type(cov).scale(scale));
                        if let Ok(r) = r {
                            assert_finite(
                                &r,
                                &format!("{dname} {yname} {family:?} {cov:?} {scale:?}"),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Every family and link on awkward data: an error or finite numbers, never a panic.
#[test]
fn every_family_and_link_on_awkward_data() {
    let families = [
        Family::Gaussian,
        Family::Binomial,
        Family::Poisson,
        Family::Gamma,
        Family::InverseGaussian,
        Family::negative_binomial(0.5),
        Family::tweedie(1.5),
        Family::tweedie(0.5),
        Family::tweedie(3.0),
        Family::tweedie_eql(1.5),
    ];
    let links = [
        None,
        Some(Link::Identity),
        Some(Link::Log),
        Some(Link::Logit),
        Some(Link::Probit),
        Some(Link::InversePower),
        Some(Link::Sqrt),
        Some(Link::InverseSquared),
        Some(Link::Power(0.3)),
        Some(Link::Power(-2.5)),
        Some(Link::LogC),
        Some(Link::Cauchy),
        Some(Link::CLogLog),
        Some(Link::LogLog),
        Some(Link::NegativeBinomial(0.5)),
    ];
    let x = design(N);
    let mut ys: Vec<(&str, DVector<f64>)> = vec![
        ("counts", counts(N)),
        ("positive", positive(N)),
        (
            "binary",
            DVector::from_fn(N, |i, _| f64::from(u8::from(uniform(5, N)[i] > 0.5))),
        ),
        ("proportion", DVector::from_fn(N, |i, _| uniform(6, N)[i])),
        ("all zero", DVector::zeros(N)),
        ("all one", DVector::from_element(N, 1.0)),
        ("tiny", DVector::from_element(N, 1e-300)),
        ("huge", DVector::from_element(N, 1e300)),
    ];
    let mut spiky = counts(N);
    spiky[0] = 1e9;
    ys.push(("spiky", spiky));
    let mut fits = 0;
    for family in families {
        for link in links {
            for (yname, y) in &ys {
                let Ok(mut m) = Glm::new(y.clone(), x.clone(), family) else {
                    continue;
                };
                if let Some(link) = link {
                    m = match m.link(link) {
                        Ok(m) => m,
                        Err(_) => continue,
                    };
                }
                for opts in [
                    FitOptions::new(),
                    FitOptions::new().cov_type(CovType::Hc0),
                    FitOptions::new().cov_type(CovType::hac(3)).scale(Scale::X2),
                    FitOptions::new().scale(Scale::Dev),
                ] {
                    if let Ok(r) = m.fit_with(&opts) {
                        fits += 1;
                        assert_finite(&r, &format!("{family:?} {link:?} {yname} {opts:?}"));
                        let _ = r.summary();
                        let _ = r.conf_int(0.05).unwrap();
                        let _ = r.pseudo_rsquared(ferrometrics::genmod::PseudoRSquared::CoxSnell);
                        let _ = r.pseudo_rsquared(ferrometrics::genmod::PseudoRSquared::McFadden);
                    }
                }
            }
        }
    }
    assert!(fits > 50, "only {fits} fits succeeded");
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

#[test]
fn conf_int_validates_alpha() {
    let r = poisson().fit().unwrap();
    for alpha in [
        0.0,
        1.0,
        -0.1,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(r.conf_int(alpha).is_err(), "{alpha}");
    }
    assert!(r.conf_int(0.05).is_ok());
}

/// The result fields are public: inconsistent edits give an error or text, no panic.
#[test]
fn edited_results_do_not_panic() {
    let r = poisson().fit().unwrap();
    let mut a = r.clone();
    a.bse = DVector::zeros(1);
    assert!(a.conf_int(0.05).is_err());
    let _ = a.summary();
    let mut b = r.clone();
    b.exog_names.clear();
    b.tvalues = DVector::zeros(0);
    b.pvalues = DVector::zeros(0);
    let _ = b.summary();
    let mut c = r.clone();
    c.params[0] = f64::INFINITY;
    c.bse[1] = f64::NEG_INFINITY;
    c.scale = f64::NAN;
    c.llf = f64::INFINITY;
    let _ = c.summary();
    let _ = c.conf_int(0.5);
}

#[test]
fn hypothesis_tests_reject_invalid_restrictions() {
    let x = design(N);
    let y = DVector::from_iterator(N, uniform(7, N).into_iter().map(|u| (u * 5.0).floor()));
    let res = Glm::new(y, x, Family::Poisson).unwrap().fit().unwrap();
    let k = res.params.len();
    let ok = DMatrix::from_row_slice(1, k, &[0.0, 1.0, 0.0]);
    assert!(res.t_test(&ok, None, None).is_ok());
    assert!(res.f_test(&ok, None).is_ok());
    assert!(res.wald_test(&ok, None, None).is_ok());
    let wide = DMatrix::from_row_slice(1, k + 1, &[0.0, 1.0, 0.0, 0.0]);
    let none = DMatrix::<f64>::zeros(0, k);
    let nan_r = DMatrix::from_row_slice(1, k, &[0.0, f64::NAN, 0.0]);
    for r in [&wide, &none, &nan_r] {
        assert!(res.t_test(r, None, None).is_err());
        assert!(res.f_test(r, None).is_err());
        assert!(res.wald_test(r, None, None).is_err());
    }
    let q = DVector::zeros(2);
    assert!(res.t_test(&ok, Some(&q), None).is_err());
    assert!(res.wald_test(&ok, Some(&q), None).is_err());
    // Dependent restrictions are accepted with the rank as the number of restrictions (#76;
    // tests/parity_stats_contrast_dependent.rs has the numbers).
    let dup = DMatrix::from_row_slice(2, k, &[0.0, 1.0, 0.0, 0.0, 2.0, 0.0]);
    assert_eq!(res.f_test(&dup, None).unwrap().df_num, 1.0);
    assert_eq!(res.wald_test(&dup, None, None).unwrap().df_num, 1.0);
    let t = res.t_test(&dup, None, None).unwrap();
    for alpha in [0.0, 1.0, f64::NAN, -0.5] {
        assert!(t.conf_int(alpha).is_err());
    }
    // The result struct has public fields; a covariance of the wrong size is an error.
    let mut bad = res.clone();
    bad.cov_params = DMatrix::identity(k + 1, k + 1);
    assert!(bad.t_test(&ok, None, None).is_err());
    assert!(bad.wald_test(&ok, None, None).is_err());
}

/// statsmodels counts `wnobs = freq_weights.sum()` observations, not rows: with no more rows than
/// the rank of the design, a total weight that does not exceed the rank is still
/// `InsufficientObservations`, and a total above it is accepted (issue #52).
#[test]
fn total_frequency_weight_not_above_the_rank_is_an_error() {
    let x = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 1.0]);
    let y = DVector::from_vec(vec![2.0, 4.0]);
    for (label, weights) in [
        ("unit weights, 2 rows for 2 coefficients", [1.0, 1.0]),
        ("weights 1 and 0.5", [1.0, 0.5]),
        ("weights 0.5 and 0.5", [0.5, 0.5]),
        ("weights 2 and 0 (total equals the rank)", [2.0, 0.0]),
    ] {
        for family in [Family::Poisson, Family::Gaussian] {
            let model = Glm::new(y.clone(), x.clone(), family)
                .unwrap()
                .freq_weights(DVector::from_row_slice(&weights))
                .unwrap();
            let err = model.fit().unwrap_err();
            assert!(
                matches!(err, Error::InsufficientObservations { rank: 2, .. }),
                "{label}, {family:?}: {err:?}"
            );
        }
    }
    // Without frequency weights, as many rows as coefficients.
    let model = Glm::new(y.clone(), x.clone(), Family::Poisson).unwrap();
    assert!(matches!(
        model.fit().unwrap_err(),
        Error::InsufficientObservations { nobs: 2, rank: 2 }
    ));
}

/// A total weight just above the rank fits (statsmodels: `df_resid = 0.5`).
#[test]
fn total_frequency_weight_just_above_the_rank_fits() {
    let x = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 1.0]);
    let y = DVector::from_vec(vec![2.0, 4.0]);
    let model = Glm::new(y, x, Family::Poisson)
        .unwrap()
        .freq_weights(DVector::from_row_slice(&[1.0, 1.5]))
        .unwrap();
    assert_eq!(model.fit().unwrap().df_resid, 0.5);
}

/// A Tweedie fit with `var_power >= 1` whose maximum is on the boundary `mu = 0` (four rows with
/// `y = 0` and a dummy of their own) ends with a fitted mean a rounding error below 0, so its
/// log-likelihood is NaN. That is an error, as for the Poisson family with the same input
/// (statsmodels returns NaN for `llf` here, and raises "NaN, inf or invalid value detected in
/// weights" when an iterate lands on 0 exactly; differential glm seed 409 index 595).
#[test]
fn tweedie_fit_with_a_mean_outside_the_domain_is_an_error() {
    let n = 8;
    let x = DMatrix::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => f64::from(u8::from(i >= 4)),
        _ => i as f64 / (n - 1) as f64,
    });
    let y = DVector::from_vec(vec![1.0, 3.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    for family in [
        Family::tweedie_eql(1.0),
        Family::tweedie(1.0),
        Family::Poisson,
    ] {
        let res = Glm::new(y.clone(), x.clone(), family)
            .unwrap()
            .link(Link::Identity)
            .unwrap()
            .fit();
        match res {
            Err(Error::LinAlg(msg)) => {
                assert!(msg.contains("llf is not finite"), "{family:?}: {msg}")
            }
            other => panic!("{family:?}: expected an error, got {other:?}"),
        }
    }
}
