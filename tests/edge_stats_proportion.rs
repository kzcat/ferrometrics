//! Invalid input to `proportion_confint` and `proportions_ztest` returns `Err`. Where statsmodels
//! returns NaN (count outside `[0, nobs]`, `nobs` of 0, a variance of 0) or raises, so does
//! ferrometrics with an `Err`; it never panics and never returns a non-finite `Ok`.

use ferrometrics::Error;
use ferrometrics::stats::Alternative;
use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint, proportions_ztest};

const ALL: [ConfintMethod; 6] = [
    ConfintMethod::Normal,
    ConfintMethod::AgrestiCoull,
    ConfintMethod::Beta,
    ConfintMethod::Wilson,
    ConfintMethod::Jeffreys,
    ConfintMethod::BinomTest,
];

fn is_invalid(r: ferrometrics::Result<impl std::fmt::Debug>) -> bool {
    matches!(r, Err(Error::InvalidInput(_)))
}

#[test]
fn confint_rejects_count_outside_range() {
    for m in ALL {
        for (count, nobs) in [
            (-1.0, 10.0),
            (11.0, 10.0),
            (10.000_000_1, 10.0),
            (-1e-12, 10.0),
            (f64::NAN, 10.0),
            (f64::INFINITY, 10.0),
            (f64::NEG_INFINITY, 10.0),
        ] {
            assert!(
                is_invalid(proportion_confint(count, nobs, 0.05, m)),
                "{m:?} {count} {nobs}"
            );
        }
    }
}

#[test]
fn confint_rejects_bad_nobs() {
    for m in ALL {
        for nobs in [0.0, -1.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                is_invalid(proportion_confint(0.0, nobs, 0.05, m)),
                "{m:?} {nobs}"
            );
            assert!(
                is_invalid(proportion_confint(1.0, nobs, 0.05, m)),
                "{m:?} {nobs}"
            );
        }
    }
}

#[test]
fn confint_rejects_bad_alpha() {
    for m in ALL {
        for alpha in [
            0.0,
            1.0,
            -0.05,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                is_invalid(proportion_confint(3.0, 10.0, alpha, m)),
                "{m:?} {alpha}"
            );
        }
    }
}

#[test]
fn binom_test_needs_whole_numbers() {
    let m = ConfintMethod::BinomTest;
    assert!(is_invalid(proportion_confint(2.5, 10.0, 0.05, m)));
    assert!(is_invalid(proportion_confint(2.0, 10.5, 0.05, m)));
    assert!(is_invalid(proportion_confint(2.0, 1e300, 0.05, m)));
    // The other methods take fractional counts, as statsmodels does.
    for m in &ALL[..5] {
        let (lo, up) = proportion_confint(2.5, 10.0, 0.05, *m).unwrap();
        assert!(lo.is_finite() && up.is_finite() && lo < up, "{m:?}");
    }
}

#[test]
fn confint_is_finite_at_the_boundaries() {
    for m in ALL {
        for (count, nobs) in [
            (0.0, 1.0),
            (1.0, 1.0),
            (0.0, 50.0),
            (50.0, 50.0),
            (0.0, 1e7),
            (1e7, 1e7),
        ] {
            for alpha in [0.5, 0.05, 1e-6] {
                let (lo, up) = proportion_confint(count, nobs, alpha, m)
                    .unwrap_or_else(|e| panic!("{m:?} {count}/{nobs} alpha={alpha}: {e}"));
                assert!(
                    lo.is_finite() && up.is_finite(),
                    "{m:?} {count}/{nobs}: {lo} {up}"
                );
                assert!(lo <= up, "{m:?} {count}/{nobs}: {lo} {up}");
            }
        }
    }
}

#[test]
fn confint_boundaries_follow_statsmodels() {
    // `normal` and `agresti_coull` are clipped to [0, 1]; the Wald interval at count 0 is [0, 0].
    assert_eq!(
        proportion_confint(0.0, 10.0, 0.05, ConfintMethod::Normal).unwrap(),
        (0.0, 0.0)
    );
    assert_eq!(
        proportion_confint(10.0, 10.0, 0.05, ConfintMethod::Normal).unwrap(),
        (1.0, 1.0)
    );
    let (lo, _) = proportion_confint(0.0, 10.0, 0.05, ConfintMethod::AgrestiCoull).unwrap();
    assert_eq!(lo, 0.0);
    // `beta` is exactly 0 at count 0 and exactly 1 at count == nobs.
    assert_eq!(
        proportion_confint(0.0, 10.0, 0.05, ConfintMethod::Beta)
            .unwrap()
            .0,
        0.0
    );
    assert_eq!(
        proportion_confint(10.0, 10.0, 0.05, ConfintMethod::Beta)
            .unwrap()
            .1,
        1.0
    );
    // `binom_test` too, and `jeffreys` is not.
    assert_eq!(
        proportion_confint(0.0, 10.0, 0.05, ConfintMethod::BinomTest)
            .unwrap()
            .0,
        0.0
    );
    assert_eq!(
        proportion_confint(10.0, 10.0, 0.05, ConfintMethod::BinomTest)
            .unwrap()
            .1,
        1.0
    );
    assert!(
        proportion_confint(0.0, 10.0, 0.05, ConfintMethod::Jeffreys)
            .unwrap()
            .0
            > 0.0
    );
    assert!(
        proportion_confint(10.0, 10.0, 0.05, ConfintMethod::Jeffreys)
            .unwrap()
            .1
            < 1.0
    );
}

#[test]
fn confint_huge_and_tiny_samples_terminate() {
    for m in &ALL[..5] {
        for (count, nobs) in [
            (5e11, 1e12),
            (3.0, 9e15),
            (9e15, 9e15),
            (1e-300, 1.0),
            (1.0, 1e-300),
            (1e-300, 1e-300),
            (0.5, 1e-10),
        ] {
            let r = proportion_confint(count, nobs, 0.05, *m);
            if let Ok((lo, up)) = r {
                assert!(
                    lo.is_finite() && up.is_finite(),
                    "{m:?} {count}/{nobs}: {lo} {up}"
                );
            }
        }
    }
    // The beta functions are not computed beyond 2^53; the closed forms have no such limit.
    for m in [ConfintMethod::Beta, ConfintMethod::Jeffreys] {
        assert!(is_invalid(proportion_confint(5e299, 1e300, 0.05, m)));
    }
    for m in [
        ConfintMethod::Normal,
        ConfintMethod::AgrestiCoull,
        ConfintMethod::Wilson,
    ] {
        let (lo, up) = proportion_confint(5e299, 1e300, 0.05, m).unwrap();
        assert_eq!((lo, up), (0.5, 0.5));
    }
}

#[test]
fn ztest_rejects_bad_counts() {
    let a = Alternative::TwoSided;
    let ok = |c: &[f64], n: &[f64]| proportions_ztest(c, n, Some(0.5), a, None);
    assert!(is_invalid(ok(&[], &[])));
    assert!(is_invalid(ok(&[1.0, 2.0, 3.0], &[10.0, 10.0, 10.0]))); // more than two samples
    assert!(is_invalid(ok(&[1.0, 2.0], &[10.0, 10.0, 10.0])));
    assert!(is_invalid(ok(&[1.0], &[10.0, 10.0])));
    assert!(is_invalid(ok(&[1.0], &[])));
    for (c, n) in [
        (-1.0, 10.0),
        (11.0, 10.0),
        (f64::NAN, 10.0),
        (f64::INFINITY, 10.0),
        (5.0, 0.0),
        (0.0, 0.0),
        (5.0, -10.0),
        (5.0, f64::NAN),
        (5.0, f64::INFINITY),
    ] {
        assert!(is_invalid(ok(&[c], &[n])), "{c} {n}");
        assert!(is_invalid(ok(&[c, 3.0], &[n, 10.0])), "{c} {n}");
        assert!(is_invalid(ok(&[3.0, c], &[10.0, n])), "{c} {n}");
    }
    // A single nobs applies to both samples; the count is checked against it.
    assert!(is_invalid(proportions_ztest(
        &[5.0, 12.0],
        &[10.0],
        None,
        a,
        None
    )));
}

#[test]
fn ztest_rejects_bad_value_and_prop_var() {
    let a = Alternative::TwoSided;
    // statsmodels: "value must be provided for a 1-sample test"
    assert!(is_invalid(proportions_ztest(
        &[5.0],
        &[20.0],
        None,
        a,
        None
    )));
    for v in [f64::NAN, f64::INFINITY] {
        assert!(is_invalid(proportions_ztest(
            &[5.0],
            &[20.0],
            Some(v),
            a,
            None
        )));
        assert!(is_invalid(proportions_ztest(
            &[5.0, 6.0],
            &[20.0, 20.0],
            Some(v),
            a,
            None
        )));
    }
    for p in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            is_invalid(proportions_ztest(&[5.0], &[20.0], Some(0.2), a, Some(p))),
            "{p}"
        );
    }
}

#[test]
fn ztest_rejects_zero_variance() {
    // The pooled proportion is 0 or 1: statsmodels gets 0/0 = NaN or an infinite statistic.
    for alt in [
        Alternative::TwoSided,
        Alternative::Larger,
        Alternative::Smaller,
    ] {
        assert!(is_invalid(proportions_ztest(
            &[0.0],
            &[20.0],
            Some(0.1),
            alt,
            None
        )));
        assert!(is_invalid(proportions_ztest(
            &[20.0],
            &[20.0],
            Some(0.1),
            alt,
            None
        )));
        assert!(is_invalid(proportions_ztest(
            &[0.0, 0.0],
            &[20.0, 30.0],
            None,
            alt,
            None
        )));
        assert!(is_invalid(proportions_ztest(
            &[20.0, 30.0],
            &[20.0, 30.0],
            None,
            alt,
            None
        )));
        // A given prop_var restores the variance.
        let r = proportions_ztest(&[0.0], &[20.0], Some(0.1), alt, Some(0.1)).unwrap();
        assert!(r.statistic.is_finite() && r.pvalue.is_finite());
    }
}

#[test]
fn ztest_results_are_finite_for_extreme_input() {
    let a = Alternative::TwoSided;
    let r = proportions_ztest(&[1.0, 1e15], &[1e15, 2e15], None, a, None).unwrap();
    assert!(r.statistic.is_finite() && (0.0..=1.0).contains(&r.pvalue));
    let r = proportions_ztest(&[3.0], &[1e300], Some(1e-300), a, Some(0.5)).unwrap();
    assert!(r.statistic.is_finite() && (0.0..=1.0).contains(&r.pvalue));
}
