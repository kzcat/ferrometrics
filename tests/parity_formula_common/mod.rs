//! Helpers shared by the `parity_formula_*` integration tests.
#![allow(dead_code)]

use ferrometrics::formula::{Column, DataFrame};
use serde_json::Value;

/// Relative tolerance for closed-form results (design matrices, OLS, WLS).
pub const TOL: f64 = 1e-7;

/// Absolute floor for values that are exactly zero or vanishingly small
/// (for example p-values that underflow to 0 in statsmodels).
pub const ABS: f64 = 1e-12;

pub fn load(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Floats with JSON `null` read as NaN.
pub fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect()
}

pub fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

pub fn close(got: f64, want: f64, tol: f64) -> bool {
    (got.is_nan() && want.is_nan())
        || approx::relative_eq!(got, want, max_relative = tol, epsilon = ABS)
}

pub fn assert_close(name: &str, got: f64, want: f64, tol: f64) {
    assert!(close(got, want, tol), "{name}: got {got}, want {want}");
}

pub fn check_slice(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_close(&format!("{name}[{i}]"), *g, *w, tol);
    }
}

/// One column of a fixture data set, in a neutral form that both the in-crate
/// `DataFrame` and a Polars `DataFrame` can be built from.
pub enum Col {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Bool(Vec<bool>),
    Str(Vec<Option<String>>),
    /// Values and the level order.
    Cat(Vec<Option<String>>, Vec<String>),
}

pub fn columns(data: &Value) -> Vec<(String, Col)> {
    data.as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let name = c["name"].as_str().unwrap().to_string();
            let vals = c["values"].as_array().unwrap();
            let opt_str = || -> Vec<Option<String>> {
                vals.iter()
                    .map(|v| v.as_str().map(str::to_string))
                    .collect()
            };
            let col = match c["kind"].as_str().unwrap() {
                "float" => Col::Float(floats(&c["values"])),
                "int" => Col::Int(vals.iter().map(|v| v.as_i64().unwrap()).collect()),
                "bool" => Col::Bool(vals.iter().map(|v| v.as_bool().unwrap()).collect()),
                "str" => Col::Str(opt_str()),
                "cat" => Col::Cat(opt_str(), strings(&c["levels"])),
                k => panic!("unknown column kind {k}"),
            };
            (name, col)
        })
        .collect()
}

pub fn frame(data: &Value) -> DataFrame {
    DataFrame::from_columns(columns(data).into_iter().map(|(name, col)| {
        let col = match col {
            Col::Float(v) => Column::Float(v),
            Col::Int(v) => Column::Int(v),
            Col::Bool(v) => Column::from_bools(v),
            Col::Str(v) => Column::categorical_opt(v),
            Col::Cat(v, levels) => Column::Categorical {
                values: v,
                levels: Some(levels),
            },
        };
        (name, col)
    }))
    .unwrap()
}
