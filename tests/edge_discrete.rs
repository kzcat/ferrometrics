//! Invalid input to Logit and Probit returns `Err`.

use ferrometrics::Error;
use ferrometrics::discrete::{BinaryResults, Logit, Probit};
use ferrometrics::stats::contrast::WaldOptions;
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

fn rows(r: &[&[f64]]) -> DMatrix<f64> {
    DMatrix::from_row_iterator(
        r.len(),
        r[0].len(),
        r.iter().flat_map(|row| row.iter().copied()),
    )
}

fn fitted_both() -> Vec<BinaryResults> {
    let (y, x) = data();
    fit_both(y, x).into_iter().map(|r| r.unwrap()).collect()
}

#[test]
fn hypothesis_tests_reject_invalid_restrictions() {
    for res in fitted_both() {
        let ok = rows(&[&[0.0, 1.0]]);
        let wide = rows(&[&[0.0, 1.0, 0.0]]);
        let narrow = DMatrix::from_row_slice(1, 1, &[1.0]);
        let none = DMatrix::<f64>::zeros(0, 2);
        let nan_r = rows(&[&[0.0, f64::NAN]]);
        let inf_r = rows(&[&[f64::INFINITY, 1.0]]);
        assert!(res.t_test(&ok, None, None).is_ok());
        assert!(res.f_test(&ok, None).is_ok());
        assert!(res.wald_test(&ok, None, None).is_ok());
        for r in [&wide, &narrow, &none, &nan_r, &inf_r] {
            assert!(res.t_test(r, None, None).is_err());
            assert!(res.f_test(r, None).is_err());
            assert!(res.wald_test(r, None, None).is_err());
            assert!(res.wald_test(r, None, Some(true)).is_err());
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
        // Linearly dependent restrictions are accepted, with the rank as the number of
        // restrictions (#76; tests/parity_stats_contrast_dependent.rs).
        let dup = rows(&[&[0.0, 1.0], &[0.0, 2.0]]);
        assert_eq!(res.f_test(&dup, None).unwrap().df_num, 1.0);
        assert_eq!(res.wald_test(&dup, None, None).unwrap().df_num, 1.0);
        assert!(res.t_test(&dup, None, None).is_ok());
    }
}

#[test]
fn hypothesis_tests_reject_invalid_options() {
    for res in fitted_both() {
        let r2 = rows(&[&[1.0, 0.0], &[0.0, 1.0]]);
        let r1 = rows(&[&[0.0, 1.0]]);
        let good = res.cov_params.clone();
        // cov_p: the wrong size, NaN and infinity.
        let small = DMatrix::identity(1, 1);
        let big = DMatrix::identity(3, 3);
        let nan = DMatrix::from_element(2, 2, f64::NAN);
        let inf = DMatrix::from_element(2, 2, f64::INFINITY);
        for c in [&small, &big, &nan, &inf, &DMatrix::<f64>::zeros(0, 0)] {
            assert!(res.t_test_with(&r1, None, None, Some(c)).is_err());
            assert!(res.f_test_with(&r2, None, Some(c), None).is_err());
            let o = WaldOptions::new().cov_p(c.clone());
            assert!(res.wald_test_with(&r2, None, None, &o).is_err());
        }
        assert!(res.t_test_with(&r1, None, None, Some(&good)).is_ok());
        // invcov: one row and column per restriction, finite.
        for c in [
            DMatrix::identity(1, 1),
            DMatrix::identity(3, 3),
            DMatrix::from_element(2, 2, f64::NAN),
            DMatrix::from_element(2, 2, f64::INFINITY),
            DMatrix::<f64>::zeros(2, 3),
        ] {
            assert!(res.f_test_with(&r2, None, None, Some(&c)).is_err());
            let o = WaldOptions::new().invcov(c);
            assert!(res.wald_test_with(&r2, None, None, &o).is_err());
        }
        let o = WaldOptions::new().invcov(DMatrix::identity(2, 2));
        assert!(res.wald_test_with(&r2, None, None, &o).is_ok());
        // cov_p and invcov together, and a zero df_constraints.
        let both = WaldOptions::new()
            .cov_p(good.clone())
            .invcov(DMatrix::identity(2, 2));
        assert!(res.wald_test_with(&r2, None, None, &both).is_err());
        assert!(
            res.f_test_with(&r2, None, Some(&good), Some(&DMatrix::identity(2, 2)))
                .is_err()
        );
        assert!(
            res.wald_test_with(&r2, None, None, &WaldOptions::new().df_constraints(0))
                .is_err()
        );
        assert!(
            res.wald_test_with(&r2, None, None, &WaldOptions::new().df_constraints(1))
                .is_ok()
        );
    }
}

/// A covariance that is not positive definite is the caller's choice (statsmodels accepts it):
/// the statistic is negative and the p-value 1, with no panic.
#[test]
fn hypothesis_tests_accept_indefinite_covariance() {
    for res in fitted_both() {
        let r = rows(&[&[1.0, 0.0], &[0.0, 1.0]]);
        let neg = -DMatrix::<f64>::identity(2, 2);
        let o = WaldOptions::new().cov_p(neg.clone());
        for use_f in [Some(false), Some(true)] {
            let w = res.wald_test_with(&r, None, use_f, &o).unwrap();
            assert!(w.statistic < 0.0);
            assert_eq!(w.pvalue, 1.0);
        }
        let t = res.t_test_with(&r, None, None, Some(&neg)).unwrap();
        assert!(t.sd.iter().all(|v| v.is_nan()));
    }
}

/// `get_margeff`: option strings, `atexog`, the discrete options and `at='all'`.
#[test]
fn margeff_rejects_invalid_options() {
    use ferrometrics::discrete::{AtExog, MargeffAt, MargeffMethod, MargeffOptions};
    // statsmodels' `_check_margeff_args`.
    assert!("foo".parse::<MargeffAt>().is_err());
    assert!("average".parse::<MargeffAt>().is_err());
    assert!("dxdy".parse::<MargeffMethod>().is_err());
    assert!("".parse::<MargeffMethod>().is_err());
    let one = |v: f64| DVector::from_element(1, v);
    for res in fitted_both() {
        let ok = res.get_margeff(&MargeffOptions::new()).unwrap();
        assert!(ok.conf_int(0.0).is_err() && ok.conf_int(1.0).is_err());
        assert!(ok.summary_frame(f64::NAN).is_err());
        // `at='all'` has no inference; get_margeff_all needs it.
        let all = MargeffOptions::new().at(MargeffAt::All);
        assert!(res.get_margeff(&all).is_err());
        assert!(res.get_margeff_all(&MargeffOptions::new()).is_err());
        assert_eq!(res.get_margeff_all(&all).unwrap().shape(), (12, 1));
        // `_check_discrete_args`: dyex / eyex and median / zero with dummy or count.
        for (flag_dummy, flag_count) in [(true, false), (false, true), (true, true)] {
            let base = MargeffOptions::new().dummy(flag_dummy).count(flag_count);
            for bad in [
                base.clone().method(MargeffMethod::Eyex),
                base.clone().method(MargeffMethod::Dyex),
                base.clone().at(MargeffAt::Median),
                base.clone().at(MargeffAt::Zero),
                base.clone().at(MargeffAt::All).method(MargeffMethod::Dyex),
            ] {
                assert!(res.get_margeff(&bad).is_err(), "{bad:?}");
                // `at='all'` is allowed with the discrete options, `dyex` / `eyex` are not.
                let as_all = bad.clone().at(MargeffAt::All);
                let ex = matches!(bad.method, MargeffMethod::Eyex | MargeffMethod::Dyex);
                assert_eq!(res.get_margeff_all(&as_all).is_err(), ex, "{as_all:?}");
            }
            // A design without a binary or count column: statsmodels ignores the flag.
            let m = res.get_margeff(&base).unwrap();
            assert_eq!((m.dummy_idx.clone(), m.count_idx.clone()), (None, None));
            assert_eq!(m.margeff, ok.margeff);
        }
        // atexog of the wrong shape, a missing column, non-finite values.
        let bad_atexog = [
            AtExog::Array(DMatrix::zeros(1, 3)),
            AtExog::Array(DMatrix::zeros(1, 1)),
            AtExog::Array(DMatrix::zeros(0, 2)),
            AtExog::Array(DMatrix::from_row_slice(1, 2, &[1.0, f64::NAN])),
            AtExog::Columns(vec![(2, one(1.0))]),
            AtExog::Columns(vec![(1, DVector::from_element(5, 1.0))]),
            AtExog::Columns(vec![(1, DVector::zeros(0))]),
            AtExog::Columns(vec![(1, one(f64::INFINITY))]),
        ];
        for a in bad_atexog {
            let o = MargeffOptions::new().atexog(a);
            assert!(res.get_margeff(&o).is_err(), "{o:?}");
            assert!(res.get_margeff_all(&o.clone().at(MargeffAt::All)).is_err());
        }
        // The result fields are public: parameters that no longer fit the design.
        let mut tampered = res.clone();
        tampered.params = DVector::zeros(3);
        assert!(tampered.get_margeff(&MargeffOptions::new()).is_err());
        let mut tampered = res.clone();
        tampered.cov_params[(0, 0)] = f64::NAN;
        assert!(tampered.get_margeff(&MargeffOptions::new()).is_err());
        let mut tampered = res.clone();
        tampered.exog_names.pop();
        assert!(tampered.get_margeff(&MargeffOptions::new()).is_err());
    }
}

/// An `ey` method where the predicted probability underflows to 0 has no finite effect
/// (statsmodels returns NaN or inf): `Err`, not NaN.
#[test]
fn margeff_non_finite_is_an_error() {
    use ferrometrics::discrete::{AtExog, MargeffMethod, MargeffOptions};
    for res in fitted_both() {
        let sign = -res.params[1].signum();
        let far = AtExog::Array(DMatrix::from_row_slice(1, 2, &[1.0, sign * 1e6]));
        let o = MargeffOptions::new()
            .method(MargeffMethod::Eydx)
            .atexog(far);
        assert!(res.get_margeff(&o).is_err());
    }
}

/// The public fields of `DiscreteMargins` edited to lengths that do not match: `Err`, no panic.
#[test]
fn margeff_edited_fields_are_errors() {
    use ferrometrics::discrete::MargeffOptions;
    let d = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x = DMatrix::from_fn(12, 2, |i, j| if j == 0 { (i + 1) as f64 } else { d[i] });
    let y = DVector::from_vec(vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ]);
    for res in fit_both(y, add_constant(&x)) {
        let m = res.unwrap().get_margeff(&MargeffOptions::new()).unwrap();
        assert_eq!(m.margeff.len(), 2);
        let mut e = m.clone();
        e.margeff_se = DVector::from_element(1, 0.1);
        assert!(e.conf_int(0.05).is_err());
        assert!(e.summary_frame(0.05).is_err());
        let mut e = m.clone();
        e.names = vec!["only".into()];
        assert!(e.summary_frame(0.05).is_err());
        let mut e = m.clone();
        e.pvalues = DVector::zeros(0);
        assert!(e.summary_frame(0.05).is_err());
        let mut e = m.clone();
        e.tvalues = DVector::zeros(3);
        assert!(e.summary_frame(0.05).is_err());
        let mut e = m.clone();
        e.margeff = DVector::zeros(3);
        assert!(e.conf_int(0.05).is_err());
    }
}

/// A degenerate `cov_params` (edited to zeros or non-finite) would give infinite z: `Err`.
#[test]
fn margeff_degenerate_cov_params_is_an_error() {
    use ferrometrics::discrete::{MargeffAt, MargeffMethod, MargeffOptions};
    for res in fitted_both() {
        let k = res.params.len();
        let mut zero = res.clone();
        zero.cov_params = DMatrix::zeros(k, k);
        assert!(zero.get_margeff(&MargeffOptions::new()).is_err());
        // A negative variance: the standard error would be NaN.
        let mut negative = res.clone();
        negative.cov_params = -res.cov_params.clone();
        assert!(negative.get_margeff(&MargeffOptions::new()).is_err());
        // The documented 0/0: eyex at zero has zero effects and zero standard errors.
        let m = res
            .get_margeff(
                &MargeffOptions::new()
                    .at(MargeffAt::Zero)
                    .method(MargeffMethod::Eyex),
            )
            .unwrap();
        assert!(m.margeff.iter().all(|v| *v == 0.0));
        assert!(m.tvalues.iter().all(|v| v.is_nan()));
    }
}
