//! Parity tests for `C()` contrasts and levels, `center` / `standardize` /
//! `scale` and `Q()` against `patsy.dmatrix(es)` and `statsmodels.formula.api`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py formula_contrasts`.

mod parity_formula_common;

use ferrometrics::formula::{DataSource, dmatrices, dmatrix, glm, logit, ols, wls};
use ferrometrics::genmod::Family;
use parity_formula_common::*;
use serde_json::Value;

/// Design matrix entries are 0/1 dummies, small rationals (Sum, Helmert, Diff),
/// products of those with data, and orthogonal-polynomial values. The default of
/// 1e-7 is tightened to 1e-12 as in `parity_formula_design`.
///
/// `Poly` runs a QR decomposition of a Vandermonde matrix (nalgebra's Householder
/// QR against LAPACK's), which can differ by a few ulps times the matrix
/// condition number; for up to six levels that stays well below 1e-12.
const DESIGN_TOL: f64 = 1e-12;

/// OLS / WLS are closed form: the project default.
const LINEAR_TOL: f64 = 1e-7;

/// GLM IRLS and Logit Newton stop at 1e-8 on deviance / parameters, as in
/// `parity_formula_models` (which uses the same bound).
const ITERATIVE_TOL: f64 = 1e-8;

fn check_cases<D: DataSource>(fixture: &str, data: &D, cases: &[Value]) {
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
            for (j, w) in floats(row).iter().enumerate() {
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
fn contrasts_match_patsy() {
    run("formula_contrast_design");
}

#[test]
fn contrasts_with_missing_rows_match_patsy() {
    run("formula_contrast_design_missing");
}

#[test]
fn invalid_contrasts_are_rejected() {
    run("formula_contrast_design_errors");
}

#[test]
fn stateful_transforms_and_q_match_patsy() {
    run("formula_contrast_transforms");
}

/// State is computed over all rows, including rows dropped for another column,
/// and a NaN in the transformed column makes every row NaN (so none is kept).
#[test]
fn transforms_with_missing_rows_match_patsy() {
    run("formula_contrast_transforms_missing");
}

#[test]
fn invalid_transform_calls_are_rejected() {
    run("formula_contrast_transforms_errors");
}

fn check_fit<D: DataSource>(name: &str, data: &D) {
    let f = load(name);
    let formula = f["formula"].as_str().unwrap();
    let kind = f["kind"].as_str().unwrap();
    let (names, params, bse, tol) = match kind {
        "ols" => {
            let r = ols(formula, data).unwrap().fit().unwrap();
            (r.exog_names, r.params, r.bse, LINEAR_TOL)
        }
        "wls" => {
            let w = floats(&f["weights"]);
            let r = wls(formula, data, &w).unwrap().fit().unwrap();
            (r.exog_names, r.params, r.bse, LINEAR_TOL)
        }
        "logit" => {
            let r = logit(formula, data).unwrap().fit().unwrap();
            (r.exog_names, r.params, r.bse, ITERATIVE_TOL)
        }
        "glm" => {
            let family = match f["family"].as_str().unwrap() {
                "poisson" => Family::Poisson,
                other => panic!("unexpected family {other}"),
            };
            let r = glm(formula, data, family).unwrap().fit().unwrap();
            (r.exog_names, r.params, r.bse, ITERATIVE_TOL)
        }
        other => panic!("unknown model kind {other}"),
    };
    assert_eq!(names, strings(&f["exog_names"]), "{name}: exog_names");
    check_slice(
        &format!("{name}: params"),
        params.as_slice(),
        &floats(&f["params"]),
        tol,
    );
    check_slice(
        &format!("{name}: bse"),
        bse.as_slice(),
        &floats(&f["bse"]),
        tol,
    );
}

#[test]
fn contrast_and_transform_fits_match_statsmodels() {
    let dir = format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.unwrap().file_name().into_string().unwrap();
            n.strip_suffix(".json")
                .filter(|s| s.starts_with("formula_contrast_fit_"))
                .map(str::to_string)
        })
        .collect();
    names.sort();
    assert!(names.len() >= 10, "fixtures are missing: {names:?}");
    for name in names {
        let f = load(&name);
        let df = frame(&f["data"]);
        check_fit(&name, &df);
    }
}
