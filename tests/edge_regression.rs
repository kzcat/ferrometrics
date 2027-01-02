//! Invalid input to the regression models returns `Err` (never a panic or a silent NaN).

use ferrometrics::Error;
use ferrometrics::regression::{ClusterOptions, CovType, Gls, Ols, RegressionResults, Wls};
use ferrometrics::stats::contrast::WaldDistribution;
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

fn rows(r: &[&[f64]]) -> DMatrix<f64> {
    DMatrix::from_row_iterator(
        r.len(),
        r[0].len(),
        r.iter().flat_map(|row| row.iter().copied()),
    )
}

#[test]
fn hypothesis_tests_reject_invalid_restrictions() {
    let res = fitted();
    let ok = rows(&[&[0.0, 1.0]]);
    let wide = rows(&[&[0.0, 1.0, 0.0]]);
    let narrow = DMatrix::from_row_slice(1, 1, &[1.0]);
    let none = DMatrix::<f64>::zeros(0, 2);
    let nan_r = rows(&[&[0.0, f64::NAN]]);
    let inf_r = rows(&[&[f64::INFINITY, 1.0]]);
    for r in [&wide, &narrow, &none, &nan_r, &inf_r] {
        assert!(res.t_test(r, None, None).is_err());
        assert!(res.f_test(r, None).is_err());
        assert!(res.wald_test(r, None, None).is_err());
        assert!(res.wald_test(r, None, Some(false)).is_err());
    }
    // q must have one entry per restriction and be finite.
    for q in [
        DVector::from_vec(vec![0.0, 0.0]),
        DVector::zeros(0),
        DVector::from_vec(vec![f64::NAN]),
        DVector::from_vec(vec![f64::INFINITY]),
    ] {
        assert!(res.t_test(&ok, Some(&q), None).is_err());
        assert!(res.f_test(&ok, Some(&q)).is_err());
        assert!(res.wald_test(&ok, Some(&q), None).is_err());
    }
    let two = rows(&[&[0.0, 1.0], &[1.0, 0.0]]);
    assert!(res.f_test(&two, Some(&DVector::zeros(1))).is_err());
}

#[test]
fn hypothesis_tests_lower_df_for_dependent_restrictions() {
    let res = fitted();
    // The second restriction repeats the first: statsmodels warns and uses the rank of
    // R V R' (1) as the number of restrictions (#76; the numbers are in
    // tests/parity_stats_contrast_dependent.rs).
    let r = rows(&[&[0.0, 1.0], &[0.0, 2.0]]);
    let f = res.f_test(&r, None).unwrap();
    assert_eq!(f.df_num, 1.0);
    assert_eq!(f.distribution, WaldDistribution::F);
    assert_eq!(res.wald_test(&r, None, None).unwrap().df_num, 1.0);
    let chi2 = res.wald_test(&r, None, Some(false)).unwrap();
    assert_eq!((chi2.df_num, chi2.df_denom), (1.0, None));
    // A zero row too.
    let r = rows(&[&[0.0, 1.0], &[0.0, 0.0]]);
    assert_eq!(res.f_test(&r, None).unwrap().df_num, 1.0);
    // t_test looks at one restriction at a time, as in statsmodels.
    let t = res.t_test(&r, None, None).unwrap();
    assert_eq!(t.tvalue[1], 0.0);
    assert_eq!(t.pvalue[1], 1.0);
    // df_constraints still overrides the rank.
    let opts = ferrometrics::stats::contrast::WaldOptions::new().df_constraints(2);
    let w = res.wald_test_with(&r, None, Some(false), &opts).unwrap();
    assert_eq!(w.df_num, 2.0);
}

#[test]
fn hypothesis_tests_reject_bad_alpha() {
    let res = fitted();
    let t = res.t_test(&rows(&[&[0.0, 1.0]]), None, None).unwrap();
    for alpha in BAD_ALPHAS {
        assert!(t.conf_int(alpha).is_err(), "alpha = {alpha}");
    }
    assert!(t.conf_int(0.05).is_ok());
}

#[test]
fn hypothesis_tests_reject_inconsistent_results() {
    // The result struct has public fields; a covariance of the wrong size is an error.
    let mut res = fitted();
    res.cov_params = DMatrix::identity(3, 3);
    let r = rows(&[&[0.0, 1.0]]);
    assert!(res.t_test(&r, None, None).is_err());
    assert!(res.f_test(&r, None).is_err());
    assert!(res.wald_test(&r, None, None).is_err());
    // ... and so is a result with no parameters.
    let mut res = fitted();
    res.params = DVector::zeros(0);
    res.cov_params = DMatrix::zeros(0, 0);
    let empty = DMatrix::<f64>::zeros(1, 0);
    assert!(res.t_test(&empty, None, None).is_err());
    assert!(res.f_test(&empty, None).is_err());
    assert!(res.wald_test(&empty, None, None).is_err());
    let mut res = fitted();
    res.df_resid = 0.0;
    assert!(res.t_test(&r, None, None).is_err());
    assert!(res.f_test(&r, None).is_err());
    // A chi-squared test does not use df_resid.
    assert!(res.wald_test(&r, None, Some(false)).is_ok());
}

#[test]
fn hypothesis_tests_on_degenerate_covariances() {
    let r = rows(&[&[0.0, 1.0]]);
    // A covariance that is exactly zero (what an exact fit would give without rounding
    // noise): the t statistic is 0 (statsmodels `recipr` turns 1 / 0 into 0). With no degrees of
    // freedom left the F statistic is NaN (0 / 0); the chi-squared statistic is 0 and its
    // p-value NaN (tests/parity_regression_hypothesis_zero_variance.rs).
    let mut res = fitted();
    res.cov_params = DMatrix::zeros(2, 2);
    let t = res.t_test(&r, None, None).unwrap();
    assert_eq!((t.sd[0], t.tvalue[0], t.pvalue[0]), (0.0, 0.0, 1.0));
    let w = res.f_test(&r, None).unwrap();
    assert!(w.statistic.is_nan() && w.pvalue.is_nan());
    assert_eq!(w.df_num, 0.0);
    let w = res.wald_test(&r, None, Some(false)).unwrap();
    assert_eq!(w.statistic, 0.0);
    assert!(w.pvalue.is_nan());
    assert_eq!(w.df_num, 0.0);
    // A NaN covariance (HC2 with a leverage-one observation): t_test gives NaN as
    // statsmodels does; the Wald tests return an error, where statsmodels raises.
    let mut res = fitted();
    res.cov_params[(1, 1)] = f64::NAN;
    let t = res.t_test(&r, None, None).unwrap();
    assert!(t.sd[0].is_nan() && t.tvalue[0].is_nan() && t.pvalue[0].is_nan());
    assert!(t.conf_int(0.05).unwrap().0[0].is_nan());
    assert!(res.f_test(&r, None).is_err());
    assert!(res.wald_test(&r, None, Some(false)).is_err());
    // An infinite covariance is an error in the Wald tests too.
    let mut res = fitted();
    res.cov_params[(1, 1)] = f64::INFINITY;
    assert!(res.wald_test(&r, None, None).is_err());
    // Constant and all-zero responses fit without error and the tests run on them.
    let (_, x) = data();
    for y in [DVector::zeros(6), DVector::from_element(6, 1.0)] {
        let res = Ols::new(y, x.clone()).unwrap().fit().unwrap();
        let _ = res.t_test(&r, None, None).unwrap();
        let _ = res.f_test(&r, None).unwrap();
        let w = res.wald_test(&r, None, Some(false)).unwrap();
        assert_eq!(w.distribution, WaldDistribution::ChiSquared);
    }
}

#[test]
fn hc2_hc3_treat_a_leverage_of_1_within_rounding_as_1() {
    // The augmented design of a linear_reset-like fit on a two-level regressor: the
    // powers of the fitted values lie in the column space of `[1, x]`, so the first
    // observation (the only one at x = 0) has leverage 1 in exact arithmetic and a
    // rounding-noise residual, and `1 - h` is rounding noise of either sign. The covariance
    // used to be arbitrary (finite, with weights of both signs); like statsmodels for a
    // leverage that rounds to exactly 1, it is infinite, and the Wald tests return an error.
    let xs = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let y = DVector::from_vec(vec![0.3, 1.1, 0.7, 1.9, 0.2, 1.4, 0.9]);
    let x = DMatrix::from_fn(7, 2, |i, j| if j == 0 { 1.0 } else { xs[i] });
    let f = Ols::new(y.clone(), x).unwrap().fit().unwrap().fittedvalues;
    let aug = DMatrix::from_fn(7, 4, |i, j| match j {
        0 => 1.0,
        1 => xs[i],
        2 => f[i].powi(2),
        _ => f[i].powi(3),
    });
    for cov in [CovType::Hc2, CovType::Hc3] {
        let res = Ols::new(y.clone(), aug.clone())
            .unwrap()
            .fit_cov(cov)
            .unwrap();
        assert!(
            res.bse.iter().all(|b| !b.is_finite()),
            "{cov:?}: {:?}",
            res.bse
        );
        assert!(res.fvalue.is_nan());
        let r = DMatrix::from_row_slice(1, 4, &[0.0, 1.0, 0.0, 0.0]);
        assert!(res.wald_test(&r, None, Some(false)).is_err());
    }
    // HC0 and HC1 do not divide by the leverage.
    for cov in [CovType::Hc0, CovType::Hc1] {
        let res = Ols::new(y.clone(), aug.clone())
            .unwrap()
            .fit_cov(cov)
            .unwrap();
        assert!(res.bse.iter().all(|b| b.is_finite()));
    }
}

#[test]
fn hypothesis_tests_reject_invalid_options() {
    use ferrometrics::stats::contrast::WaldOptions;
    let res = fitted();
    let r = rows(&[&[0.0, 1.0]]);
    let bad = DMatrix::identity(3, 3);
    let nan = DMatrix::from_element(2, 2, f64::NAN);
    for c in [&bad, &nan] {
        assert!(res.t_test_with(&r, None, None, Some(c)).is_err());
        assert!(res.f_test_with(&r, None, Some(c), None).is_err());
        let o = WaldOptions::new().cov_p(c.clone());
        assert!(res.wald_test_with(&r, None, None, &o).is_err());
    }
    let o = WaldOptions::new().invcov(DMatrix::identity(2, 2));
    assert!(res.wald_test_with(&r, None, None, &o).is_err());
    let o = WaldOptions::new().df_constraints(0);
    assert!(res.wald_test_with(&r, None, None, &o).is_err());
    assert!(
        res.t_test_with(&r, None, None, Some(&res.cov_params))
            .is_ok()
    );
}

/// Cases of `cluster_errors` in tests/fixtures: statsmodels raises (ZeroDivisionError,
/// ValueError, KeyError) or returns a covariance that is zero up to rounding.
#[test]
fn cluster_covariance_rejects_invalid_groups() {
    let (y, x) = data();
    let model = Ols::new(y, x).unwrap();
    let res = model.fit().unwrap();
    let o = ClusterOptions::new();
    let ok = [0, 0, 1, 1, 2, 2];
    assert!(res.get_robustcov_results_cluster(&ok, &o).is_ok());

    // One label per observation.
    assert!(res.get_robustcov_results_cluster(&ok[..5], &o).is_err());
    assert!(
        res.get_robustcov_results_cluster(&[0, 0, 1, 1, 2, 2, 2], &o)
            .is_err()
    );
    assert!(res.get_robustcov_results_cluster::<i32>(&[], &o).is_err());
    assert!(model.fit_cluster(&ok[..5], &o).is_err());

    // Fewer than two clusters, with and without the correction and the df correction.
    let one = [7; 6];
    for o in [
        ClusterOptions::new(),
        ClusterOptions::new().use_correction(false),
        ClusterOptions::new()
            .use_correction(false)
            .df_correction(false),
    ] {
        assert!(res.get_robustcov_results_cluster(&one, &o).is_err());
        assert!(model.fit_cluster(&one, &o).is_err());
    }
    // Two clusters is the smallest number.
    assert!(
        res.get_robustcov_results_cluster(&[0, 0, 0, 1, 1, 1], &o)
            .is_ok()
    );

    // Two-way: the length and the number of clusters of each clustering.
    assert!(
        res.get_robustcov_results_cluster_2groups(&ok, &ok[..5], &o)
            .is_err()
    );
    assert!(
        res.get_robustcov_results_cluster_2groups(&ok[..5], &ok, &o)
            .is_err()
    );
    assert!(
        res.get_robustcov_results_cluster_2groups(&one, &ok, &o)
            .is_err()
    );
    assert!(
        res.get_robustcov_results_cluster_2groups(&ok, &one, &o)
            .is_err()
    );
    assert!(model.fit_cluster_2groups(&ok, &one, &o).is_err());
    let year = [0, 1, 0, 1, 0, 1];
    assert!(
        res.get_robustcov_results_cluster_2groups(&ok, &year, &o)
            .is_ok()
    );
}

#[test]
fn cluster_covariance_is_not_a_plain_cov_type() {
    let (y, x) = data();
    let model = Ols::new(y, x).unwrap();
    assert!(model.fit_cov(CovType::Cluster).is_err());
    assert!(
        model
            .fit()
            .unwrap()
            .get_robustcov_results(CovType::Cluster, Some(true))
            .is_err()
    );
    assert_eq!(CovType::Cluster.name(), "cluster");
}

#[test]
fn cluster_correction_needs_more_observations_than_columns() {
    // statsmodels: ZeroDivisionError with use_correction, numbers without.
    let y = DVector::from_vec(vec![1.0, 2.0, 4.0]);
    let x = DMatrix::from_row_slice(
        3,
        4,
        &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 3.0],
    );
    let res = Ols::new(y, x).unwrap().fit().unwrap();
    let groups = [0, 1, 2];
    let o = ClusterOptions::new();
    assert!(res.get_robustcov_results_cluster(&groups, &o).is_err());
    assert!(
        res.get_robustcov_results_cluster_2groups(&groups, &groups, &o)
            .is_err()
    );
    let o = o.use_correction(false);
    let cl = res.get_robustcov_results_cluster(&groups, &o).unwrap();
    assert!(cl.bse.iter().all(|b| b.is_finite()));
}

#[test]
fn cluster_results_feed_the_other_methods() {
    let (y, x) = data();
    let res = Ols::new(y, x).unwrap().fit().unwrap();
    let cl = res
        .get_robustcov_results_cluster(&[0, 0, 1, 1, 2, 2], &ClusterOptions::new())
        .unwrap();
    assert_eq!(cl.df_resid_inference, Some(2.0));
    // Valid alphas still work, invalid ones are still errors.
    assert!(cl.conf_int(0.05).is_ok());
    assert!(cl.conf_int(1.5).is_err());
    assert!(cl.summary().contains("cluster"));
    // A plain covariance derived from it has its own degrees of freedom again.
    let back = cl
        .get_robustcov_results(CovType::NonRobust, Some(true))
        .unwrap();
    assert_eq!(back.df_resid_inference, None);
    assert_eq!(back.bse, res.bse);
}
