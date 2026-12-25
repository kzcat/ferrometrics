//! Formulas: patsy design matrices (names, values, kept rows) and OLS fits through the formula API.

use ferrometrics::Error;
use ferrometrics::formula::{Column, DataFrame, build_design_matrices, dmatrices, dmatrix, ols};

use super::common::{Case, Handler, Out, TOL, clamp_tol, cond_tol, max_abs, parse_f64};

pub const HANDLERS: &[(&str, Handler)] = &[("formula", formula), ("formula_reuse", formula_reuse)];

fn frame(c: &Case) -> Result<DataFrame, Error> {
    frame_of(c, "columns")
}

fn frame_of(c: &Case, key: &str) -> Result<DataFrame, Error> {
    let mut df = DataFrame::new();
    for col in c.get(key).as_array().unwrap() {
        let name = col["name"].as_str().unwrap();
        let vals = col["values"].as_array().unwrap();
        let column = match col["kind"].as_str().unwrap() {
            "float" => Column::float(vals.iter().map(parse_f64)),
            "int" => Column::int(vals.iter().map(|v| v.as_i64().unwrap())),
            "bool" => Column::from_bools(vals.iter().map(|v| v.as_bool().unwrap())),
            _ => Column::categorical_opt(vals.iter().map(|v| v.as_str())),
        };
        df.push(name, column)?;
    }
    Ok(df)
}

fn formula(c: &Case) -> Result<Out, Error> {
    let df = frame(c)?;
    let f = c.str("formula");
    let d = dmatrices(f, &df)?;
    let mut o = Out::new();
    // Column names must match exactly, in order.
    let want: Vec<String> = c
        .get("names")
        .as_array()
        .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
        .unwrap_or_default();
    let names_ok = want == d.x_names && c.get("y_name").as_str().is_none_or(|n| n == d.y_name);
    if !names_ok {
        o.notes.push(format!(
            "column names: rust {:?} ({}), patsy {:?}",
            d.x_names, d.y_name, want
        ));
    }
    o.scalar("names_match", f64::from(u8::from(names_ok)), 0.0);
    o.scalar("ncols", d.x_names.len() as f64, 0.0);
    o.push("rows", d.rows.iter().map(|r| *r as f64), 0.0);
    // Values: standardize/center divide by a standard deviation; allow a few ulp more.
    let tol = TOL;
    o.push_abs("y", d.y.iter().copied(), tol, tol * max_abs(d.y.as_slice()))
        .matrix("x", &d.x, tol);
    if c.expected
        .as_ref()
        .is_some_and(|e| !e["fit_params"].is_null())
    {
        let res = ols(f, &df)?.fit()?;
        let cond = {
            let sv = d.x.clone().svd(false, false).singular_values;
            sv.max() / sv.min().max(f64::MIN_POSITIVE)
        };
        let t = clamp_tol(cond_tol(cond));
        let pmax = max_abs(res.params.as_slice());
        o.push_abs("fit_params", res.params.iter().copied(), t, t * pmax)
            .push_abs(
                "fit_bse",
                res.bse.iter().copied(),
                t,
                t * max_abs(res.bse.as_slice()),
            )
            .push_abs("fit_rsquared", [res.rsquared], t, 1e-12);
    }
    Ok(o)
}

/// A design fitted on `columns`, applied to `new_columns` (`patsy.build_design_matrices`).
fn formula_reuse(c: &Case) -> Result<Out, Error> {
    let train = frame(c)?;
    let new = frame_of(c, "new_columns")?;
    let design = dmatrix(c.str("formula"), &train)?;
    let d = build_design_matrices(&design.design_info, &new)?;
    let mut o = Out::new();
    let want: Vec<String> = c
        .get("names")
        .as_array()
        .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
        .unwrap_or_default();
    let names_ok = want == d.names;
    if !names_ok {
        o.notes.push(format!(
            "column names: rust {:?}, patsy {:?}",
            d.names, want
        ));
    }
    o.scalar("names_match", f64::from(u8::from(names_ok)), 0.0);
    o.scalar("ncols", d.names.len() as f64, 0.0);
    o.push("rows", d.rows.iter().map(|r| *r as f64), 0.0);
    o.matrix("x", &d.x, TOL);
    Ok(o)
}
