//! Invalid constraints for `t_test`, `f_test` and `wald_test` return `Err` (#75). The error
//! messages and the cases patsy rejects are compared with patsy in
//! `parity_stats_contrast_constraints.rs`; this file covers what a results type adds:
//! constraints that patsy accepts and the tests do not, and results that are inconsistent.

use ferrometrics::Error;
use ferrometrics::discrete::Logit;
use ferrometrics::genmod::{Family, Glm};
use ferrometrics::regression::Ols;
use ferrometrics::stats::contrast::{Constraint, ConstraintKey, linear_constraint};
use ferrometrics::tools::add_constant;
use nalgebra::{DMatrix, DVector};

fn names() -> Vec<String> {
    ["const", "x1"].iter().map(|s| s.to_string()).collect()
}

fn data() -> (DVector<f64>, DMatrix<f64>) {
    let x = DMatrix::from_column_slice(8, 1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let y = DVector::from_vec(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    (y, add_constant(&x))
}

fn invalid<T: std::fmt::Debug>(r: Result<T, Error>) -> String {
    match r {
        Err(Error::InvalidInput(m)) => m,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

/// Run `$check` on an OLS, a GLM and a Logit result.
macro_rules! on_each_results_type {
    ($res:ident => $check:block) => {{
        let (y, x) = data();
        {
            let $res = Ols::new(y.clone(), x.clone()).unwrap().fit().unwrap();
            $check
        }
        {
            let $res = Glm::new(y.clone(), x.clone(), Family::Binomial)
                .unwrap()
                .fit()
                .unwrap();
            $check
        }
        {
            let $res = Logit::new(y, x).unwrap().fit().unwrap();
            $check
        }
    }};
}

#[test]
fn constraint_strings_that_patsy_rejects() {
    let n = names();
    for (code, part) in [
        ("", "list index out of range"),
        ("   ", "list index out of range"),
        ("x9 = 1", "unrecognized token in constraint"),
        ("x1 = ", "expected a noun, but instead the expression ended"),
        ("x1 * x1 = 1", "Can't multiply one variable by another"),
        ("1 / x1 = 1", "Can't divide by a variable"),
        ("1 = 1", "no variables appear in constraint"),
        ("x1 = 1, 2", "term is constant, with no variables"),
        ("(x1 = 1) + 2", "unexpected constraint object"),
        ("(x1", "Unmatched '('"),
        ("x1)", "missing '(' or extra ')'"),
        ("x1 x1", "expected an operator"),
        ("x1 = = 1", "expected a noun, not '='"),
        ("x1 = 1; const = 2", "unrecognized token in constraint"),
    ] {
        let m = invalid(linear_constraint(&n, code));
        assert!(m.contains(part), "{code:?}: {m}");
    }
    // A syntax error shows the string and the offending span, as patsy does.
    let m = invalid(linear_constraint(&n, "x1 = 1 @"));
    assert_eq!(
        m,
        "unrecognized token in constraint\n    x1 = 1 @\n           ^"
    );
}

#[test]
fn dictionaries_and_tuples_that_patsy_rejects() {
    let n = names();
    for c in [
        Constraint::from(vec![("nope", 1.0)]),
        Constraint::from(Vec::<(&str, f64)>::new()),
        Constraint::Dict(vec![(ConstraintKey::Index(2), 1.0)]),
        Constraint::Dict(vec![(ConstraintKey::Index(-3), 1.0)]),
        Constraint::from(vec![("x1", 1.0), ("x1", 2.0)]),
        Constraint::Strs(Vec::new()),
        // R with a wrong number of columns, no rows, rows and q that disagree
        Constraint::from(DMatrix::zeros(1, 3)),
        Constraint::from(DMatrix::zeros(0, 2)),
        Constraint::from((DMatrix::identity(2, 2), 1.0)),
        Constraint::from((DMatrix::identity(2, 2), DVector::zeros(3))),
        Constraint::from((DMatrix::zeros(1, 3), 1.0)),
    ] {
        assert!(linear_constraint(&n, c.clone()).is_err(), "{c:?}");
    }
    // Duplicates are found by key, not by column: `0` and `-2` are two keys for one parameter
    // and patsy builds two rows for it.
    let two_keys = Constraint::Dict(vec![
        (ConstraintKey::Name("const".into()), 0.0),
        (ConstraintKey::Index(-2), 1.0),
    ]);
    assert_eq!(linear_constraint(&n, two_keys).unwrap().coefs.nrows(), 2);
    // A negative index counts from the end, as a Python int does.
    let lc =
        linear_constraint(&n, Constraint::Dict(vec![(ConstraintKey::Index(-1), 3.0)])).unwrap();
    assert_eq!(lc.coefs, DMatrix::from_row_slice(1, 2, &[0.0, 1.0]));
    assert_eq!(lc.constants[0], 3.0);
}

#[test]
fn repeated_parameter_names_are_an_error() {
    // patsy's DesignInfo fails an assertion on them.
    let n: Vec<String> = ["x", "x", "y"].iter().map(|s| s.to_string()).collect();
    let m = invalid(linear_constraint(&n, "x = 1"));
    assert!(m.contains("unique"), "{m}");
    assert!(linear_constraint(&n, vec![("y", 1.0)]).is_err());
}

#[test]
fn tests_reject_constraints_that_are_not_finite() {
    // patsy builds these (R or q is inf or NaN); the tests refuse them.
    on_each_results_type!(res => {
        for code in ["x1 / 0 = 1", "x1 = 1e999", "x1 / (1 - 1) = 1", "x1 = 1e999 - 1e999"] {
            assert!(res.linear_constraint(code).is_ok(), "{code}");
            assert!(res.t_test_constraint(code, None).is_err(), "{code}");
            assert!(res.f_test_constraint(code).is_err(), "{code}");
            assert!(res.wald_test_constraint(code, None).is_err(), "{code}");
        }
    });
}

#[test]
fn tests_reject_bad_constraints_and_inconsistent_results() {
    on_each_results_type!(res => {
        for code in ["x9 = 1", "", "x1 * x1 = 1", "x1 =", "const = 1, 3"] {
            assert!(res.t_test_constraint(code, None).is_err(), "{code}");
            assert!(res.f_test_constraint(code).is_err(), "{code}");
            assert!(res.wald_test_constraint(code, Some(false)).is_err(), "{code}");
            assert!(res.linear_constraint(code).is_err(), "{code}");
        }
        // Several rows and a scalar q.
        let two = (DMatrix::identity(2, 2), 1.0);
        assert!(res.t_test_constraint(two.clone(), None).is_err());
        assert!(res.f_test_constraint(two).is_err());
        // The names are a public field: fewer names than parameters, or repeated names.
        let mut few = res.clone();
        few.exog_names.pop();
        assert!(few.t_test_constraint("const = 1", None).is_err());
        let mut twice = res.clone();
        twice.exog_names = vec!["x".into(), "x".into()];
        assert!(twice.wald_test_constraint("x = 1", None).is_err());
        assert!(twice.t_test_constraint(DMatrix::identity(2, 2), None).is_err());
    });
}

#[test]
fn constraints_with_non_finite_parts_never_panic() {
    let n = names();
    // A name is matched before a number; the longest name wins; odd characters are errors.
    for code in [
        "x1 = 1e",
        "x1 = .",
        "x1 = 1.2.3",
        "\u{0}",
        "x1 = \u{1F600}",
        "((((x1))))",
        &"(".repeat(2000),
        &format!("{}x1{}", "(".repeat(500), ")".repeat(500)),
        &"x1 + ".repeat(1000),
        &format!("{}1", "-".repeat(1000)),
    ] {
        let _ = linear_constraint(&n, code);
    }
}
