//! The same formula parity checks as `parity_formula_design` and
//! `parity_formula_models`, with a `polars::prelude::DataFrame` as the data
//! source. Only built with `--features polars`.
#![cfg(feature = "polars")]

mod parity_formula_common;

use ferrometrics::formula::{DataSource, build_design_matrices, dmatrices, dmatrix, ols};
use parity_formula_common::*;
use polars::prelude::{
    Column, DataFrame, DataType, FrozenCategories, IntoColumn, NamedFrom, Series,
};

/// Build the Polars equivalent of a fixture data set. Ordered-categorical
/// columns become `Enum`, so their level order is kept.
fn polars_frame(data: &serde_json::Value) -> DataFrame {
    let cols: Vec<Column> = columns(data)
        .into_iter()
        .map(|(name, col)| {
            let name = name.as_str();
            let s = match col {
                Col::Float(v) => Series::new(
                    name.into(),
                    v.into_iter()
                        .map(|x| (!x.is_nan()).then_some(x))
                        .collect::<Vec<_>>(),
                ),
                Col::Int(v) => Series::new(name.into(), v),
                Col::Bool(v) => Series::new(name.into(), v),
                Col::Str(v) => Series::new(name.into(), v),
                Col::Cat(v, levels) => {
                    let cats = FrozenCategories::new(levels.iter().map(String::as_str)).unwrap();
                    let dtype = DataType::Enum(cats.clone(), cats.mapping().clone());
                    Series::new(name.into(), v).cast(&dtype).unwrap()
                }
            };
            s.into_column()
        })
        .collect();
    DataFrame::new_infer_height(cols).unwrap()
}

/// Design matrices must be identical to patsy's, as with the in-crate frame.
#[test]
fn polars_design_matrices_match_patsy() {
    for fixture in ["formula_design_main", "formula_design_missing"] {
        let f = load(fixture);
        let df = polars_frame(&f["data"]);
        assert_eq!(
            DataSource::height(&df),
            f["data"][0]["values"].as_array().unwrap().len()
        );
        for case in f["cases"].as_array().unwrap() {
            if case.get("error").is_some() {
                continue;
            }
            let formula = case["formula"].as_str().unwrap();
            let want_names = strings(&case["names"]);
            let (names, x) = if formula.contains('~') && !formula.trim_start().starts_with('~') {
                let d = dmatrices(formula, &df).unwrap_or_else(|e| panic!("{formula}: {e}"));
                (d.x_names, d.x)
            } else {
                let d = dmatrix(formula, &df).unwrap_or_else(|e| panic!("{formula}: {e}"));
                (d.names, d.x)
            };
            assert_eq!(names, want_names, "{formula}");
            for (i, row) in case["x"].as_array().unwrap().iter().enumerate() {
                for (j, w) in floats(row).iter().enumerate() {
                    assert_close(&format!("{formula}: x[{i},{j}]"), x[(i, j)], *w, 1e-12);
                }
            }
        }
    }
}

/// OLS fits from a Polars frame match statsmodels, including string columns,
/// integer columns, booleans, enums and missing values.
#[test]
fn polars_ols_matches_statsmodels() {
    for name in [
        "formula_fit_ols_synthetic",
        "formula_fit_ols_synthetic_cats",
        "formula_fit_ols_missing",
        "formula_fit_ols_fair",
    ] {
        let f = load(name);
        let df = polars_frame(&f["data"]);
        let r = ols(f["formula"].as_str().unwrap(), &df)
            .unwrap()
            .fit()
            .unwrap();
        assert_eq!(r.exog_names, strings(&f["exog_names"]), "{name}");
        check_slice(name, r.params.as_slice(), &floats(&f["params"]), TOL);
        check_slice(name, r.bse.as_slice(), &floats(&f["bse"]), TOL);
    }
}

#[test]
fn polars_unknown_column_is_an_error() {
    let f = load("formula_fit_ols_synthetic");
    let df = polars_frame(&f["data"]);
    assert!(ols("y ~ nonexistent", &df).is_err());
}

/// A design fitted on a Polars frame builds the rows of new Polars frames as patsy does:
/// the same fixture as `parity_formula_design_reuse`, with `Enum` columns for the
/// ordered-categorical ones (so their categories are checked) and nulls for missing values.
#[test]
fn polars_fitted_design_builds_new_rows_like_patsy() {
    let f = load("formula_design_reuse");
    let mut checked = 0;
    for suite in f["suites"].as_array().unwrap() {
        let train = polars_frame(&suite["train"]);
        let batches: Vec<DataFrame> = suite["batches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| polars_frame(&b["data"]))
            .collect();
        for case in suite["cases"].as_array().unwrap() {
            let formula = case["formula"].as_str().unwrap();
            let design = dmatrix(formula, &train).unwrap_or_else(|e| panic!("{formula}: {e}"));
            for (result, data) in case["results"].as_array().unwrap().iter().zip(&batches) {
                let ctx = format!("{formula:?}: {}", result["name"].as_str().unwrap());
                let got = build_design_matrices(&design.design_info, data);
                if result.get("error").is_some() {
                    assert!(got.is_err(), "{ctx}: patsy fails, Rust returned Ok");
                    continue;
                }
                let got = got.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                assert_eq!(got.names, strings(&result["names"]), "{ctx}");
                let want_rows: Vec<usize> = result["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                assert_eq!(got.rows, want_rows, "{ctx}: kept rows");
                for (i, row) in result["x"].as_array().unwrap().iter().enumerate() {
                    for (j, w) in floats(row).iter().enumerate() {
                        assert_close(&format!("{ctx}: x[{i},{j}]"), got.x[(i, j)], *w, 1e-12);
                    }
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 500, "{checked} batches");
}
