//! Parity tests for formula design matrices against `patsy.dmatrix(es)`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py formula_design`.

mod parity_formula_common;

use ferrometrics::formula::{DataSource, dmatrices, dmatrix};
use parity_formula_common::*;

/// Design matrix entries are copies of data, 0/1 dummies, products and
/// `np.log/exp/sqrt` values, so they agree with numpy to a few ulps. The
/// default of 1e-7 is tightened to 1e-12.
const DESIGN_TOL: f64 = 1e-12;

fn check_cases<D: DataSource>(fixture: &str, data: &D, cases: &[serde_json::Value]) {
    for case in cases {
        let formula = case["formula"].as_str().unwrap();
        let ctx = format!("{fixture}: {formula:?}");
        let two_sided = formula.contains('~') && !formula.trim_start().starts_with('~');

        if case.get("error").is_some() {
            let r = if two_sided {
                dmatrices(formula, data).map(|_| ())
            } else {
                dmatrix(formula, data).map(|_| ())
            };
            assert!(r.is_err(), "{ctx}: patsy fails, Rust returned Ok");
            continue;
        }

        let want_names = strings(&case["names"]);
        let want_x = case["x"].as_array().unwrap();
        let want_rows: Vec<usize> = case["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let (names, x, rows, y) = if two_sided {
            let d = dmatrices(formula, data).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(d.y_name, case["y_name"].as_str().unwrap(), "{ctx}: y name");
            (d.x_names, d.x, d.rows, Some(d.y))
        } else {
            let d = dmatrix(formula, data).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            (d.names, d.x, d.rows, None)
        };
        assert_eq!(names, want_names, "{ctx}: column names");
        assert_eq!(rows, want_rows, "{ctx}: kept rows");
        assert_eq!(x.nrows(), want_x.len(), "{ctx}: rows");
        assert_eq!(x.ncols(), want_names.len(), "{ctx}: columns");
        for (i, row) in want_x.iter().enumerate() {
            let row = floats(row);
            for (j, w) in row.iter().enumerate() {
                assert_close(&format!("{ctx}: x[{i},{j}]"), x[(i, j)], *w, DESIGN_TOL);
            }
        }
        if let Some(y) = y {
            check_slice(
                &format!("{ctx}: y"),
                y.as_slice(),
                &floats(&case["y"]),
                DESIGN_TOL,
            );
        }
    }
}

fn run(fixture: &str) {
    let f = load(fixture);
    let df = frame(&f["data"]);
    check_cases(fixture, &df, f["cases"].as_array().unwrap());
}

#[test]
fn design_matrices_match_patsy() {
    run("formula_design_main");
}

#[test]
fn missing_rows_are_dropped_like_patsy() {
    run("formula_design_missing");
}

#[test]
fn invalid_formulas_are_rejected() {
    run("formula_design_errors");
}

// Integer columns above 2^53: `C()` keeps every distinct int64 as a level
// (tools/fixtures/formula_int_levels.py), where a float64 conversion merged them.

/// The reproduction of issue #51: two adjacent identifiers above 2^53.
#[test]
fn adjacent_int64_ids_stay_distinct_groups() {
    use ferrometrics::formula::{Column, DataFrame};
    let a = 1_i64 << 53;
    let data = DataFrame::from_columns([("group", Column::int([a, a + 1, a, a + 1]))]).unwrap();
    let design = dmatrix("C(group)", &data).unwrap();
    assert_eq!(design.x.shape(), (4, 2));
    assert_eq!(design.names, ["Intercept", "C(group)[T.9007199254740993]"]);
    let dummy: Vec<f64> = design.x.column(1).iter().copied().collect();
    assert_eq!(dummy, [0.0, 1.0, 0.0, 1.0]);
}

#[test]
fn int_levels_above_2_pow_53_match_patsy() {
    run("formula_int_levels_main");
}

#[test]
fn int_levels_mixed_signs_and_sizes_match_patsy() {
    run("formula_int_levels_mixed");
}

#[test]
fn int_levels_at_the_int64_limits_match_patsy() {
    run("formula_int_levels_extremes");
}

#[test]
fn int_level_references_that_are_not_levels_are_rejected() {
    run("formula_int_levels_errors");
}

// Integer arithmetic in formulas: Python ints in literal-only subexpressions, unary
// minus and `**` (tools/fixtures/formula_int_arith.py, issues #85, #87 and #88).

/// The reproduction of issue #87: the product of two literals is a Python int.
#[test]
fn literal_int_products_do_not_wrap() {
    use ferrometrics::formula::{Column, DataFrame};
    let data = DataFrame::from_columns([("x", Column::float([1., 2., 3., 4.]))]).unwrap();
    let design = dmatrix("I(x / (4000000000 * 4000000000))", &data).unwrap();
    assert_eq!(design.x[(0, 1)], 6.25e-20);
}

/// The reproduction of issue #88: `-i64::MIN` wraps to `i64::MIN` in the integer and in
/// the number the regressor sees.
#[test]
fn negated_int64_min_has_the_sign_of_numpy() {
    use ferrometrics::formula::{Column, DataFrame};
    let data = DataFrame::from_columns([("i", Column::int([i64::MIN, 1, 2, 3]))]).unwrap();
    let design = dmatrix("I(-i)", &data).unwrap();
    assert_eq!(design.x[(0, 1)], i64::MIN as f64);
    assert_eq!(design.x[(1, 1)], -1.0);
}

/// The reproductions of issue #85: `**` on an int64 column stays int64.
#[test]
fn int64_powers_keep_their_levels_and_labels() {
    use ferrometrics::formula::{Column, DataFrame};
    let g = 1_i64 << 53;
    let data = DataFrame::from_columns([
        ("g", Column::int([g, g + 1, g, g + 1])),
        ("x", Column::int([1, 2, 3, 4])),
    ])
    .unwrap();
    let design = dmatrix("C(I(g ** 1))", &data).unwrap();
    assert_eq!(design.x.shape(), (4, 2));
    let design = dmatrix("C(I(x ** 2))", &data).unwrap();
    assert_eq!(design.names[3], "C(I(x ** 2))[T.16]");
    assert!(dmatrix("I(x ** -1)", &data).is_err());
}

#[test]
fn int_arithmetic_of_literals_matches_patsy() {
    run("formula_int_arith_main");
}

#[test]
fn int_arithmetic_that_patsy_rejects_is_rejected() {
    run("formula_int_arith_errors");
}
