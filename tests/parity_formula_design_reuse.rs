//! Parity tests for reusing a fitted design on new observations against
//! `patsy.build_design_matrices([design.design_info], new)`.
//! Regenerate the fixture with `uv run tools/gen_fixtures.py formula_design_reuse`.

mod parity_formula_common;

use ferrometrics::formula::{DataFrame, DesignMatrix, build_design_matrices, dmatrix};
use parity_formula_common::*;

/// The entries are copies of data, 0/1 dummies, products and `np.log` values, centred or
/// scaled with the statistics of the fitted data. patsy sums `center` in extended
/// precision, so the means may differ from ours in the last bit; 1e-12 is far inside the
/// 1e-7 default and was measured to hold for every case.
const TOL: f64 = 1e-12;

fn check(ctx: &str, got: &DesignMatrix, case: &serde_json::Value) {
    let want_names = strings(&case["names"]);
    let want_x = case["x"].as_array().unwrap();
    let want_rows: Vec<usize> = case["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(got.names, want_names, "{ctx}: column names");
    assert_eq!(
        got.design_info.column_names(),
        want_names,
        "{ctx}: info names"
    );
    assert_eq!(got.rows, want_rows, "{ctx}: kept rows");
    assert_eq!(got.x.nrows(), want_x.len(), "{ctx}: rows");
    assert_eq!(got.x.ncols(), want_names.len(), "{ctx}: columns");
    for (i, row) in want_x.iter().enumerate() {
        for (j, w) in floats(row).iter().enumerate() {
            assert_close(&format!("{ctx}: x[{i},{j}]"), got.x[(i, j)], *w, TOL);
        }
    }
}

#[test]
fn new_rows_from_a_fitted_design_match_patsy() {
    let f = load("formula_design_reuse");
    let (mut checked, mut errors) = (0, 0);
    for suite in f["suites"].as_array().unwrap() {
        let sname = suite["name"].as_str().unwrap();
        let train = frame(&suite["train"]);
        let batches: Vec<(String, DataFrame)> = suite["batches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| (b["name"].as_str().unwrap().to_string(), frame(&b["data"])))
            .collect();
        for case in suite["cases"].as_array().unwrap() {
            let formula = case["formula"].as_str().unwrap();
            let design = dmatrix(formula, &train).unwrap_or_else(|e| panic!("{formula}: {e}"));
            check(
                &format!("{sname}: {formula:?}: fitted"),
                &design,
                &case["fitted"],
            );
            for (result, (name, data)) in case["results"].as_array().unwrap().iter().zip(&batches) {
                assert_eq!(result["name"].as_str().unwrap(), name);
                let ctx = format!("{sname}: {formula:?}: {name}");
                let got = build_design_matrices(&design.design_info, data);
                if result.get("error").is_some() {
                    assert!(got.is_err(), "{ctx}: patsy fails, Rust returned Ok");
                    assert!(design.design_info.build(data).is_err(), "{ctx}");
                    errors += 1;
                    continue;
                }
                let got = got.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                check(&ctx, &got, result);
                // The method is the same call, and the new matrix keeps the design.
                assert_eq!(design.design_info.build(data).unwrap(), got, "{ctx}");
                assert_eq!(got.design_info, design.design_info, "{ctx}");
                checked += 1;
            }
        }
    }
    // Guard against a fixture that silently shrinks.
    assert!(
        checked >= 500 && errors >= 30,
        "{checked} batches, {errors} errors"
    );
}
