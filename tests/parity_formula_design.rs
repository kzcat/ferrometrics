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
