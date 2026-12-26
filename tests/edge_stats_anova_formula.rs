//! Invalid input to `anova_terms` and `anova_lm_results` returns `Err`.

use ferrometrics::Error;
use ferrometrics::formula::{Column, DataFrame, ols, wls};
use ferrometrics::regression::{CovType, Ols};
use ferrometrics::stats::anova::{AnovaType, anova_lm_results, anova_terms};
use ferrometrics::tools::add_constant;
use nalgebra::{DMatrix, DVector};

const TYPES: [AnovaType; 3] = [AnovaType::I, AnovaType::II, AnovaType::III];

fn frame() -> DataFrame {
    DataFrame::from_columns([
        (
            "y",
            Column::float([4.1, 5.0, 4.6, 5.3, 6.2, 6.8, 7.1, 6.5, 5.2, 5.9, 5.5, 6.1]),
        ),
        (
            "x",
            Column::float([0.5, 1.5, 2.5, 1.0, 2.0, 0.8, 1.2, 2.2, 1.8, 0.6, 2.4, 1.1]),
        ),
        (
            "g",
            Column::categorical(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]),
        ),
    ])
    .unwrap()
}

#[test]
fn result_without_a_formula_has_no_terms() {
    let z: Vec<f64> = (0..10).map(f64::from).collect();
    let x = add_constant(&DMatrix::from_column_slice(10, 1, &z));
    let y = DVector::from_vec(vec![0.3, -1.2, 0.8, 2.1, -0.5, 1.4, -0.9, 0.1, 1.7, -2.0]);
    let res = Ols::new(y, x).unwrap().fit().unwrap();
    assert!(res.design_info.is_none());
    for typ in TYPES {
        assert!(matches!(
            anova_terms(&res, typ),
            Err(Error::InvalidInput(m)) if m.contains("no formula design")
        ));
        assert!(matches!(
            anova_lm_results(&res, typ, None),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn robust_must_be_hc0_to_hc3() {
    let res = ols("y ~ C(g) + x", &frame()).unwrap().fit().unwrap();
    let hac = CovType::Hac {
        maxlags: 1,
        use_correction: false,
    };
    for typ in TYPES {
        assert!(anova_lm_results(&res, typ, Some(hac)).is_err());
        assert!(anova_lm_results(&res, typ, Some(CovType::Hc1)).is_ok());
    }
}

#[test]
fn type_i_of_a_weighted_fit_is_rejected() {
    let w = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let res = wls("y ~ C(g) + x", &frame(), &w).unwrap().fit().unwrap();
    assert!(matches!(
        anova_lm_results(&res, AnovaType::I, None),
        Err(Error::InvalidInput(m)) if m.contains("type I")
    ));
    // Types II and III follow statsmodels.
    assert!(anova_lm_results(&res, AnovaType::II, None).is_ok());
    assert!(anova_lm_results(&res, AnovaType::III, None).is_ok());
}

#[test]
fn rank_deficient_formula_design_is_rejected() {
    // `C(g)` and `C(g, Sum)` span the same columns, so the design has a redundant term.
    let res = ols("y ~ C(g) + C(g, Sum) + x", &frame())
        .unwrap()
        .fit()
        .unwrap();
    for typ in TYPES {
        assert!(matches!(
            anova_lm_results(&res, typ, None),
            Err(Error::InvalidInput(m)) if m.contains("rank deficient")
        ));
    }
}
