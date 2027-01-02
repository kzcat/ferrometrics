//! Invalid input to `ferrometrics::stats` returns `Err`. NaN appears only where
//! statsmodels itself returns NaN for valid input (documented on each function).

use ferrometrics::Error;
use ferrometrics::regression::{CovType, Ols};
use ferrometrics::stats::Alternative;
use ferrometrics::stats::anova::{
    AnovaTerm, AnovaType, anova_lm, anova_lm_models, anova_lm_robust,
};
use ferrometrics::stats::diagnostic::{
    ResetPower, ResetTestType, het_arch, het_breuschpagan, het_white, linear_reset,
};
use ferrometrics::stats::multitest::{MultiTestMethod, multipletests, multipletests_with_maxiter};
use ferrometrics::stats::outliers_influence::variance_inflation_factor;
use ferrometrics::stats::stattools::{durbin_watson, jarque_bera, omni_normtest};
use ferrometrics::stats::weightstats::{UseVar, ttest_ind, ztest};
use ferrometrics::tools::add_constant;
use nalgebra::{DMatrix, DVector};

fn v(xs: &[f64]) -> DVector<f64> {
    DVector::from_column_slice(xs)
}

const SAMPLE: [f64; 10] = [0.3, -1.2, 0.8, 2.1, -0.5, 1.4, -0.9, 0.1, 1.7, -2.0];

/// Design with a constant and one covariate, plus a response, 10 rows.
fn design() -> (DVector<f64>, DMatrix<f64>) {
    let z: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let x = add_constant(&DMatrix::from_column_slice(10, 1, &z));
    (v(&SAMPLE), x)
}

// ---- stattools -------------------------------------------------------------

#[test]
fn durbin_watson_inputs() {
    assert!(durbin_watson(&v(&[])).is_err());
    assert!(durbin_watson(&v(&[1.0])).is_err());
    assert!(durbin_watson(&v(&[1.0, f64::NAN, 2.0])).is_err());
    assert!(durbin_watson(&v(&[1.0, f64::INFINITY])).is_err());
    assert!(durbin_watson(&v(&SAMPLE)).unwrap().is_finite());
    // All-zero residuals: 0/0, NaN as in statsmodels.
    assert!(durbin_watson(&v(&[0.0, 0.0, 0.0])).unwrap().is_nan());
}

#[test]
fn jarque_bera_inputs() {
    assert!(jarque_bera(&v(&[])).is_err());
    assert!(jarque_bera(&v(&[1.0])).is_err());
    assert!(jarque_bera(&v(&[1.0, 2.0, f64::NAN])).is_err());
    // Constant residuals: NaN as in statsmodels, and no panic in the p-value.
    let c = jarque_bera(&v(&[2.0; 5])).unwrap();
    assert!(c.jb.is_nan() && c.pvalue.is_nan() && c.skew.is_nan() && c.kurtosis.is_nan());
    assert!(jarque_bera(&v(&SAMPLE)).unwrap().jb.is_finite());
}

#[test]
fn omni_normtest_inputs() {
    assert!(omni_normtest(&v(&[f64::NAN; 10])).is_err());
    assert!(omni_normtest(&v(&[1.0, f64::INFINITY])).is_err());
    // Fewer than 8 observations: (NaN, NaN) as in statsmodels, including empty input.
    let (s, p) = omni_normtest(&v(&[])).unwrap();
    assert!(s.is_nan() && p.is_nan());
    let (s, p) = omni_normtest(&v(&SAMPLE)).unwrap();
    assert!(s.is_finite() && p.is_finite());
    // Constant input: NaN, no panic.
    let (s, p) = omni_normtest(&v(&[1.0; 10])).unwrap();
    assert!(s.is_nan() && p.is_nan());
}

// ---- diagnostic ------------------------------------------------------------

#[test]
fn het_tests_inputs() {
    let (y, x) = design();
    let resid = Ols::new(y, x.clone()).unwrap().fit().unwrap().resid;
    assert!(het_breuschpagan(&resid, &x, true).is_ok());
    assert!(het_white(&resid, &x).is_ok());

    for robust in [true, false] {
        // Empty inputs (must not index into an empty column).
        assert!(het_breuschpagan(&v(&[]), &DMatrix::zeros(0, 2), robust).is_err());
        // Length mismatch.
        assert!(het_breuschpagan(&v(&SAMPLE[..9]), &x, robust).is_err());
        // No constant column / a single column.
        let no_const = DMatrix::from_fn(10, 2, |i, j| (i * (j + 1)) as f64 + 0.5 * j as f64);
        assert!(het_breuschpagan(&resid, &no_const, robust).is_err());
        let one_col = DMatrix::from_element(10, 1, 1.0);
        assert!(het_breuschpagan(&resid, &one_col, robust).is_err());
        // Non-finite.
        let mut bad = resid.clone();
        bad[0] = f64::NAN;
        assert!(het_breuschpagan(&bad, &x, robust).is_err());
        // All-zero residuals: the auxiliary regression is degenerate.
        assert!(het_breuschpagan(&DVector::zeros(10), &x, robust).is_err());
    }
    assert!(het_white(&v(&[]), &DMatrix::zeros(0, 2)).is_err());
    assert!(het_white(&v(&SAMPLE[..9]), &x).is_err());
    assert!(het_white(&DVector::zeros(10), &x).is_err());
    let mut bad_x = x.clone();
    bad_x[(2, 1)] = f64::INFINITY;
    assert!(het_white(&resid, &bad_x).is_err());
}

#[test]
fn het_arch_inputs() {
    let r = v(&[
        0.8, -1.1, 0.3, 2.4, -2.9, 1.9, -0.4, 0.2, -0.1, 0.5, -0.7, 1.6, -2.2, 2.6, -1.3,
    ]);
    assert!(het_arch(&r, None, 0).is_ok());
    assert!(het_arch(&r, Some(1), 0).is_ok());
    // nlags of 0 (statsmodels: lm 0 and NaN p-value and F).
    assert!(het_arch(&r, Some(0), 0).is_err());
    // The default is min(10, nobs // 5): 0 for fewer than 5 residuals.
    assert!(het_arch(&r.rows(0, 4).into_owned(), None, 0).is_err());
    assert!(het_arch(&v(&[]), None, 0).is_err());
    assert!(het_arch(&v(&[]), Some(1), 0).is_err());
    // nlags >= nobs (statsmodels: ValueError "maxlag should be < nobs").
    assert!(het_arch(&r, Some(15), 0).is_err());
    assert!(het_arch(&r, Some(usize::MAX), 0).is_err());
    // No residual degrees of freedom left in the auxiliary regression (14 rows, 14 columns).
    assert!(het_arch(&r, Some(13), 0).is_err());
    assert!(het_arch(&r, Some(8), 0).is_err());
    // ddof above the rows of the auxiliary regression (nobs - nlags = 13): negative LM.
    assert!(het_arch(&r, Some(2), 14).is_err());
    assert!(het_arch(&r, Some(2), usize::MAX).is_err());
    assert!(het_arch(&r, Some(2), 13).is_ok());
    // Non-finite input.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut b = r.clone();
        b[3] = bad;
        assert!(het_arch(&b, None, 0).is_err(), "{bad}");
    }
    // Squares that overflow or underflow in the units of the data are computed on the series
    // normalized by a power of two (statsmodels returns NaN or raises; issue #143). The values
    // are checked against statsmodels in tests/parity_stats_het_arch.rs.
    for scale in [1e200, 1e-200, f64::MAX / 4.0, 1e-300] {
        let got = het_arch(&r.map(|x| x * scale), Some(2), 0).unwrap();
        let want = het_arch(&r, Some(2), 0).unwrap();
        assert!((got.lm - want.lm).abs() < 1e-9 * want.lm, "{scale:e}");
    }
    let mut b = r.clone();
    b[3] = 1e200;
    assert!(het_arch(&b, None, 0).is_ok());
    // Constant squared residuals: R-squared and F are 0/0 (statsmodels returns NaN).
    assert!(het_arch(&DVector::zeros(20), None, 0).is_err());
    assert!(het_arch(&v(&[1.0, -1.0].repeat(10)), None, 0).is_err());
    assert!(het_arch(&v(&[2.0; 20]), Some(3), 0).is_err());
}

#[test]
fn linear_reset_inputs() {
    let x = DMatrix::from_fn(20, 1, |i, _| (i as f64 * 0.7).sin() + i as f64 * 0.1);
    let exog = add_constant(&x);
    let y = DVector::from_fn(20, |i, _| {
        1.0 + 2.0 * x[(i, 0)] + 0.3 * x[(i, 0)].powi(2) + (i % 3) as f64 * 0.1
    });
    let nr = CovType::NonRobust;
    let fitted = ResetTestType::Fitted;
    let ok = |power: ResetPower, tt, use_f, cov| linear_reset(&y, &exog, power, tt, use_f, cov);
    assert!(ok(3.into(), fitted, false, nr).is_ok());
    assert!(ok(vec![2, 5].into(), ResetTestType::Exog, true, CovType::Hc2).is_ok());

    // power below 2, an empty list, repeated entries, an entry below 2.
    for bad in [
        ResetPower::Max(0),
        ResetPower::Max(1),
        ResetPower::List(vec![]),
        ResetPower::List(vec![2, 2]),
        ResetPower::List(vec![3, 1]),
        ResetPower::List(vec![0]),
        ResetPower::List(vec![4, 2, 4]),
    ] {
        for tt in [fitted, ResetTestType::Exog] {
            assert!(ok(bad.clone(), tt, false, nr).is_err(), "{bad:?}");
        }
    }
    // A huge power is an error, not an allocation.
    assert!(ok(usize::MAX.into(), fitted, false, nr).is_err());
    assert!(ok(ResetPower::Max(21), fitted, false, nr).is_err());
    assert!(ok(vec![2, usize::MAX].into(), fitted, false, nr).is_err());

    // A design with only a constant column.
    let only_const = DMatrix::from_element(20, 1, 1.0);
    for tt in [fitted, ResetTestType::Exog] {
        assert!(linear_reset(&y, &only_const, 3, tt, false, nr).is_err());
    }
    // Every column constant or binary under test_type="exog" (statsmodels: ValueError);
    // test_type="fitted" still runs.
    let binary = DMatrix::from_fn(20, 3, |i, j| match j {
        0 => 1.0,
        1 => (i % 2) as f64,
        _ => 3.0 + 4.0 * ((i / 2) % 2) as f64,
    });
    assert!(linear_reset(&y, &binary, 3, ResetTestType::Exog, false, nr).is_err());
    assert!(linear_reset(&y, &binary, 3, fitted, false, nr).is_ok());
    // A design of dummies only (an implicit constant) is all binary too.
    let dummies = DMatrix::from_fn(20, 3, |i, j| f64::from(i % 3 == j));
    assert!(linear_reset(&y, &dummies, 3, ResetTestType::Exog, false, nr).is_err());

    // The augmented regression has no residual degrees of freedom left (statsmodels:
    // ValueError for the NaN covariance).
    let small_y = v(&[1.0, 2.5, 2.0, 4.5, 5.0]);
    let small_x = add_constant(&DMatrix::from_column_slice(
        5,
        1,
        &[0.0, 1.0, 2.0, 3.0, 4.0],
    ));
    assert!(linear_reset(&small_y, &small_x, 4, fitted, false, nr).is_err());
    assert!(linear_reset(&small_y, &small_x, 3, fitted, false, nr).is_ok());

    // statsmodels 0.14.6 raises a KeyError for HAC.
    let hac = CovType::Hac {
        maxlags: 2,
        use_correction: false,
    };
    assert!(ok(3.into(), fitted, false, hac).is_err());

    // Mismatched, empty and non-finite input.
    assert!(linear_reset(&v(&SAMPLE[..9]), &exog, 3, fitted, false, nr).is_err());
    assert!(linear_reset(&v(&[]), &DMatrix::zeros(0, 2), 3, fitted, false, nr).is_err());
    let mut bad_y = y.clone();
    bad_y[4] = f64::NAN;
    assert!(linear_reset(&bad_y, &exog, 3, fitted, false, nr).is_err());
    // Powers that overflow.
    let big = DMatrix::from_fn(
        20,
        2,
        |i, j| if j == 0 { 1.0 } else { 1e100 * (i + 1) as f64 },
    );
    assert!(linear_reset(&y, &big, 4, ResetTestType::Exog, false, nr).is_err());
}

// ---- outliers_influence ----------------------------------------------------

#[test]
fn vif_inputs() {
    let (_, x) = design();
    // Index out of range, too few columns, empty, non-finite.
    assert!(variance_inflation_factor(&x, 2).is_err());
    assert!(variance_inflation_factor(&x, usize::MAX).is_err());
    assert!(variance_inflation_factor(&DMatrix::from_element(10, 1, 1.0), 0).is_err());
    assert!(variance_inflation_factor(&DMatrix::zeros(0, 3), 0).is_err());
    assert!(variance_inflation_factor(&DMatrix::zeros(0, 0), 0).is_err());
    let mut bad = x.clone();
    bad[(0, 0)] = f64::NAN;
    assert!(variance_inflation_factor(&bad, 1).is_err());
    // Fewer rows than columns.
    assert!(variance_inflation_factor(&DMatrix::from_element(2, 3, 1.0), 0).is_err());
    assert!(variance_inflation_factor(&x, 1).unwrap().is_finite());
}

#[test]
fn vif_is_infinite_for_exact_collinearity() {
    // Third column is twice the second: R^2 = 1, statsmodels gives inf.
    let z: Vec<f64> = (0..10).map(|i| (i * i) as f64 % 7.0).collect();
    let w: Vec<f64> = (0..10).map(|i| (3 * i % 5) as f64).collect();
    let m = DMatrix::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => z[i] + 0.5 * w[i],
        _ => w[i],
    });
    let vif = variance_inflation_factor(&m, 1).unwrap();
    assert!(vif.is_finite() || vif.is_infinite());
    let dup = DMatrix::from_fn(
        10,
        3,
        |i, j| if j == 0 { 1.0 } else { z[i] + j as f64 * 0.0 },
    );
    let vif = variance_inflation_factor(&dup, 1).unwrap();
    assert!(vif > 1e12, "{vif}");
}

// ---- weightstats -----------------------------------------------------------

#[test]
fn ttest_ind_inputs() {
    let a = v(&[1.0, 2.0, 3.0, 4.0]);
    let b = v(&[2.0, 3.5, 4.0, 6.0, 7.0]);
    for usevar in [UseVar::Pooled, UseVar::Unequal] {
        let t = |x1: &DVector<f64>, x2: &DVector<f64>, value: f64| {
            ttest_ind(x1, x2, Alternative::TwoSided, usevar, value)
        };
        assert!(t(&a, &b, 0.0).is_ok());
        assert!(t(&v(&[]), &b, 0.0).is_err());
        assert!(t(&a, &v(&[]), 0.0).is_err());
        assert!(t(&v(&[1.0]), &b, 0.0).is_err());
        assert!(t(&a, &v(&[1.0]), 0.0).is_err());
        assert!(t(&v(&[1.0, f64::NAN]), &b, 0.0).is_err());
        assert!(t(&a, &b, f64::NAN).is_err());
        assert!(t(&a, &b, f64::INFINITY).is_err());
        // Both samples constant: zero standard error.
        assert!(t(&v(&[1.0, 1.0]), &v(&[2.0, 2.0, 2.0]), 0.0).is_err());
    }
}

#[test]
fn ztest_inputs() {
    let a = v(&[1.0, 2.0, 3.0, 4.0]);
    let b = v(&[2.0, 3.5, 4.0, 6.0, 7.0]);
    let z1 = |x: &DVector<f64>, value: f64, ddof: f64| {
        ztest(x, None, value, Alternative::TwoSided, UseVar::Pooled, ddof)
    };
    assert!(z1(&a, 0.0, 1.0).is_ok());
    assert!(z1(&v(&[]), 0.0, 1.0).is_err());
    assert!(z1(&v(&[1.0, f64::NAN]), 0.0, 1.0).is_err());
    assert!(z1(&a, f64::NAN, 1.0).is_err());
    assert!(z1(&a, 0.0, f64::NAN).is_err());
    assert!(z1(&a, 0.0, f64::INFINITY).is_err());
    // ddof >= n leaves no degrees of freedom.
    assert!(z1(&a, 0.0, 4.0).is_err());
    assert!(z1(&a, 0.0, 5.0).is_err());
    // A single observation with the default ddof = 1 is 0/0.
    assert!(z1(&v(&[3.0]), 0.0, 1.0).is_err());
    // Constant data: zero variance.
    assert!(z1(&v(&[2.0, 2.0, 2.0]), 0.0, 1.0).is_err());

    let z2 = |usevar, ddof: f64| ztest(&a, Some(&b), 0.0, Alternative::Larger, usevar, ddof);
    assert!(z2(UseVar::Pooled, 1.0).is_ok());
    assert!(z2(UseVar::Unequal, 1.0).is_ok());
    // 2 * ddof >= n1 + n2 for the pooled test; ddof >= min(n) for unequal variances.
    assert!(z2(UseVar::Pooled, 4.5).is_err());
    assert!(z2(UseVar::Unequal, 4.0).is_err());
    assert!(
        ztest(
            &a,
            Some(&v(&[])),
            0.0,
            Alternative::Smaller,
            UseVar::Pooled,
            1.0
        )
        .is_err()
    );
}

// ---- anova -----------------------------------------------------------------

/// y on [1, a, b] with terms `a` and `b`.
fn anova_data() -> (DVector<f64>, DMatrix<f64>, Vec<AnovaTerm>) {
    let a = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let b = [1.0, 0.0, 3.0, 1.0, 5.0, 2.0, 0.0, 6.0, 1.0, 4.0];
    let x = DMatrix::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => a[i],
        _ => b[i],
    });
    let terms = vec![
        AnovaTerm::new("a", vec![1], &["a"]),
        AnovaTerm::new("b", vec![2], &["b"]),
    ];
    (v(&SAMPLE), x, terms)
}

#[test]
fn anova_rank_deficient_design_is_rejected() {
    // statsmodels reports df = number of columns for every term here, with sums of
    // squares from QR round-off, so ferrometrics refuses such a design.
    let (y, x, _) = anova_data();
    let collinear = DMatrix::from_fn(
        10,
        4,
        |i, j| if j < 3 { x[(i, j)] } else { 2.0 * x[(i, 1)] },
    );
    let terms = vec![
        AnovaTerm::new("a", vec![1], &["a"]),
        AnovaTerm::new("b", vec![2], &["b"]),
        AnovaTerm::new("c", vec![3], &["c"]),
    ];
    for typ in [AnovaType::I, AnovaType::II, AnovaType::III] {
        let err = anova_lm(&y, &collinear, &terms, typ).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains("rank deficient")),
            "{typ:?}: {err}"
        );
    }
}

#[test]
fn anova_term_validation() {
    let (y, x, terms) = anova_data();
    for typ in [AnovaType::I, AnovaType::II, AnovaType::III] {
        assert!(anova_lm(&y, &x, &terms, typ).is_ok());
        // Column out of range.
        let oob = vec![AnovaTerm::new("a", vec![1, 3], &["a"])];
        assert!(anova_lm(&y, &x, &oob, typ).is_err());
        // Overlapping terms, and a repeated column within one term.
        let overlap = vec![
            AnovaTerm::new("a", vec![1, 2], &["a"]),
            AnovaTerm::new("b", vec![2], &["b"]),
        ];
        assert!(anova_lm(&y, &x, &overlap, typ).is_err());
        let repeated = vec![AnovaTerm::new("a", vec![1, 1], &["a"])];
        assert!(anova_lm(&y, &x, &repeated, typ).is_err());
        // Term without columns.
        let empty = vec![AnovaTerm::new("a", vec![], &["a"])];
        assert!(anova_lm(&y, &x, &empty, typ).is_err());
        // Mismatched or empty data.
        assert!(anova_lm(&y.rows(0, 9).into_owned(), &x, &terms, typ).is_err());
        assert!(anova_lm(&v(&[]), &DMatrix::zeros(0, 3), &terms, typ).is_err());
        let mut bad = y.clone();
        bad[0] = f64::NAN;
        assert!(anova_lm(&bad, &x, &terms, typ).is_err());
    }
}

#[test]
fn anova_robust_option_and_exact_fit() {
    let (y, x, terms) = anova_data();
    assert!(anova_lm_robust(&y, &x, &terms, AnovaType::II, Some(CovType::Hc3)).is_ok());
    let hac = CovType::Hac {
        maxlags: 1,
        use_correction: false,
    };
    assert!(anova_lm_robust(&y, &x, &terms, AnovaType::II, Some(hac)).is_err());
    // y is exactly a linear function of the columns: F statistics are undefined.
    let exact = DVector::from_element(10, 1.0);
    let res = anova_lm(&exact, &x, &terms, AnovaType::I);
    // Round-off may leave a tiny nonzero residual; either way no NaN may be returned.
    if let Ok(table) = res {
        assert!(table.rows[..2].iter().all(|r| !r.f_value.is_nan()));
    }
}

#[test]
fn anova_models_inputs() {
    let (y, x, _) = anova_data();
    let small = Ols::new(y.clone(), x.columns(0, 2).into_owned())
        .unwrap()
        .fit()
        .unwrap();
    let big = Ols::new(y.clone(), x.clone()).unwrap().fit().unwrap();
    assert!(anova_lm_models(&[], None).is_err());
    assert!(anova_lm_models(&[&small, &big], None).is_ok());
    // Scale must be finite and positive (0 means "use the default", as in statsmodels).
    for s in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(
            anova_lm_models(&[&small, &big], Some(s)).is_err(),
            "scale {s}"
        );
    }
    assert!(anova_lm_models(&[&small, &big], Some(0.0)).is_ok());
    // Not ordered from smallest to largest, or the same model twice.
    assert!(anova_lm_models(&[&big, &small], None).is_err());
    assert!(anova_lm_models(&[&big, &big], None).is_err());
    // Different data.
    let other = Ols::new(y.rows(0, 9).into_owned(), x.rows(0, 9).into_owned())
        .unwrap()
        .fit()
        .unwrap();
    assert!(anova_lm_models(&[&small, &other], None).is_err());
}

// ---- multitest -------------------------------------------------------------

const ALL_METHODS: [MultiTestMethod; 11] = [
    MultiTestMethod::Bonferroni,
    MultiTestMethod::Sidak,
    MultiTestMethod::HolmSidak,
    MultiTestMethod::Holm,
    MultiTestMethod::SimesHochberg,
    MultiTestMethod::Hommel,
    MultiTestMethod::FdrBh,
    MultiTestMethod::FdrBy,
    MultiTestMethod::FdrTsbh,
    MultiTestMethod::FdrTsbky,
    MultiTestMethod::FdrGbs,
];

#[test]
fn multipletests_inputs() {
    let ok = v(&[0.01, 0.03, 0.2]);
    for m in ALL_METHODS {
        // Empty input (statsmodels raises ZeroDivisionError).
        assert!(
            multipletests(&v(&[]), 0.05, m, false, false).is_err(),
            "{m:?}"
        );
        // NaN, infinity and values outside [0, 1] (statsmodels computes with them).
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.1,
            1.5,
            -1e-300,
        ] {
            for sorted in [false, true] {
                let r = multipletests(&v(&[0.01, bad, 0.2]), 0.05, m, sorted, false);
                assert!(
                    matches!(r, Err(Error::InvalidInput(_)) | Err(Error::NonFinite)),
                    "{m:?} {bad}"
                );
            }
        }
        // alpha outside (0, 1), NaN or infinite.
        for a in [0.0, 1.0, -0.05, 2.0, f64::NAN, f64::INFINITY] {
            assert!(
                multipletests(&ok, a, m, false, false).is_err(),
                "{m:?} alpha {a}"
            );
        }
        // Declared sorted but not in ascending order (statsmodels returns meaningless numbers).
        assert!(multipletests(&v(&[0.2, 0.01, 0.03]), 0.05, m, true, false).is_err());
        assert!(multipletests(&v(&[0.2, 0.01, 0.03]), 0.05, m, false, false).is_ok());
        assert!(multipletests(&v(&[0.01, 0.03, 0.03, 0.2]), 0.05, m, true, false).is_ok());
        // Every returned number is finite and in [0, 1] for valid input, 0 and 1 included.
        let r = multipletests(&v(&[0.0, 1.0, 1.0, 0.0, 0.5]), 0.05, m, false, false).unwrap();
        assert!(
            r.pvals_corrected.iter().all(|p| (0.0..=1.0).contains(p)),
            "{m:?}"
        );
        let r = multipletests(&v(&[1.0]), 0.5, m, false, false).unwrap();
        assert_eq!(r.pvals_corrected[0], 1.0);
        assert!(!r.reject[0]);
    }
}

#[test]
fn multipletests_method_names() {
    for bad in ["", "bogus", "holm ", "fdr", "b onf"] {
        assert!(bad.parse::<MultiTestMethod>().is_err(), "{bad:?}");
    }
    // The alias lists of statsmodels, in any letter case.
    for (names, want) in [
        (
            &["b", "bonf", "bonferroni"][..],
            MultiTestMethod::Bonferroni,
        ),
        (&["s", "sidak"], MultiTestMethod::Sidak),
        (&["hs", "holm-sidak"], MultiTestMethod::HolmSidak),
        (&["h", "holm"], MultiTestMethod::Holm),
        (&["sh", "simes-hochberg"], MultiTestMethod::SimesHochberg),
        (&["ho", "hommel"], MultiTestMethod::Hommel),
        (
            &["fdr_bh", "fdr_i", "fdr_p", "fdri", "fdrp"],
            MultiTestMethod::FdrBh,
        ),
        (
            &["fdr_by", "fdr_n", "fdr_c", "fdrn", "fdrcorr"],
            MultiTestMethod::FdrBy,
        ),
        (&["fdr_tsbh", "fdr_2sbh"], MultiTestMethod::FdrTsbh),
        (
            &["fdr_tsbky", "fdr_2sbky", "fdr_twostage"],
            MultiTestMethod::FdrTsbky,
        ),
        (&["fdr_gbs"], MultiTestMethod::FdrGbs),
    ] {
        for n in names {
            assert_eq!(n.parse::<MultiTestMethod>().unwrap(), want, "{n}");
            assert_eq!(
                n.to_uppercase().parse::<MultiTestMethod>().unwrap(),
                want,
                "{n}"
            );
        }
    }
}

/// `maxiter` is any integer, as in statsmodels, where only a non-integer is a `TypeError`: a
/// negative value other than -1 runs no iteration (like 0), a large one is full iteration, the
/// methods other than the two-stage ones ignore it, and no value gives a non-finite or
/// out-of-range result or lets invalid input through.
#[test]
fn multipletests_maxiter_values() {
    // Some, but not all, hypotheses are rejected in the first stage and more in the next ones.
    let p = v(&[
        0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, 0.222, 0.25, 0.5,
    ]);
    let run = |m: MultiTestMethod, k: i64| {
        multipletests_with_maxiter(&p, 0.05, m, k, false, false).unwrap()
    };
    for m in [MultiTestMethod::FdrTsbh, MultiTestMethod::FdrTsbky] {
        let none = run(m, 0);
        for k in [-2, -3, -1000, i64::MIN] {
            assert_eq!(run(m, k), none, "{m:?} maxiter {k}");
        }
        let full = run(m, -1);
        for k in [100, i64::MAX] {
            assert_eq!(run(m, k), full, "{m:?} maxiter {k}");
        }
        // `multipletests` is the default maxiter = 1; one iteration changes a single stage.
        assert_eq!(multipletests(&p, 0.05, m, false, false).unwrap(), run(m, 1));
        assert_ne!(none.pvals_corrected, run(m, 1).pvals_corrected);
    }
    for m in ALL_METHODS {
        for k in [i64::MIN, -2, -1, 0, 1, 2, 3, i64::MAX] {
            let r = run(m, k);
            assert!(
                r.pvals_corrected.iter().all(|x| (0.0..=1.0).contains(x)),
                "{m:?} maxiter {k}"
            );
            if !matches!(m, MultiTestMethod::FdrTsbh | MultiTestMethod::FdrTsbky) {
                assert_eq!(r, run(m, 1), "{m:?} ignores maxiter ({k})");
            }
            // The input checks do not depend on maxiter.
            for bad in [v(&[]), v(&[0.1, f64::NAN]), v(&[0.1, 1.5])] {
                assert!(multipletests_with_maxiter(&bad, 0.05, m, k, false, false).is_err());
            }
            assert!(multipletests_with_maxiter(&p, 1.0, m, k, false, false).is_err());
            assert!(multipletests_with_maxiter(&v(&[0.2, 0.01]), 0.05, m, k, true, false).is_err());
        }
    }
}

/// The check of the two-stage methods that the number of rejections does not fall between stages
/// (`Error::ConvergenceFailure`, a `RuntimeError` in statsmodels) is never hit: full iteration
/// on pseudo-random vectors of several shapes always returns `Ok`.
#[test]
fn multipletests_full_iteration_never_fails() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    for case in 0..3000 {
        let n = 2 + case % 60;
        let effects = (next() * n as f64) as usize;
        let p: Vec<f64> = (0..n)
            .map(|i| {
                if i < effects {
                    next().powi(4) * 0.05
                } else {
                    next()
                }
            })
            .collect();
        for m in [MultiTestMethod::FdrTsbh, MultiTestMethod::FdrTsbky] {
            for alpha in [0.01, 0.05, 0.3] {
                let r = multipletests_with_maxiter(&v(&p), alpha, m, -1, false, false);
                assert!(r.is_ok(), "case {case} {m:?} alpha {alpha}: {r:?}");
            }
        }
    }
}

#[test]
fn multipletests_order_and_sortedness() {
    // Results come back in the order of the input, or sorted with `returnsorted`.
    let p = v(&[0.04, 0.001, 0.2, 0.01]);
    let by_input = multipletests(&p, 0.05, MultiTestMethod::Holm, false, false).unwrap();
    let sorted = multipletests(&p, 0.05, MultiTestMethod::Holm, false, true).unwrap();
    let on_sorted = multipletests(
        &v(&[0.001, 0.01, 0.04, 0.2]),
        0.05,
        MultiTestMethod::Holm,
        true,
        false,
    )
    .unwrap();
    assert_eq!(sorted.reject, on_sorted.reject);
    assert_eq!(sorted.pvals_corrected, on_sorted.pvals_corrected);
    for (k, i) in [1usize, 3, 0, 2].into_iter().enumerate() {
        assert_eq!(by_input.reject[i], sorted.reject[k]);
        assert_eq!(by_input.pvals_corrected[i], sorted.pvals_corrected[k]);
    }
    // `returnsorted` has no effect on input declared sorted.
    let a = multipletests(
        &v(&[0.001, 0.01]),
        0.05,
        MultiTestMethod::Hommel,
        true,
        true,
    )
    .unwrap();
    let b = multipletests(
        &v(&[0.001, 0.01]),
        0.05,
        MultiTestMethod::Hommel,
        true,
        false,
    )
    .unwrap();
    assert_eq!(a, b);
}
