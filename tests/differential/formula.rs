//! Formulas: patsy design matrices (names, values, kept rows) and OLS fits through the formula API.

use ferrometrics::Error;
use ferrometrics::formula::{Column, DataFrame, build_design_matrices, dmatrices, dmatrix, ols};
use ferrometrics::stats::contrast::{TTestPairwiseOptions, WaldTestTermsOptions};

use super::common::{Case, Handler, Out, TOL, clamp_tol, cond_tol, max_abs, parse_f64};

pub const HANDLERS: &[(&str, Handler)] = &[
    ("formula", formula),
    ("formula_reuse", formula_reuse),
    ("formula_terms", formula_terms),
];

fn frame(c: &Case) -> Result<DataFrame, Error> {
    frame_of(c, "columns")
}

pub(super) fn frame_of(c: &Case, key: &str) -> Result<DataFrame, Error> {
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

fn strings(c: &Case, key: &str) -> Option<Vec<String>> {
    c.get(key)
        .as_array()
        .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
}

/// `wald_test_terms` and `t_test_pairwise` of an OLS fit through a random formula. The term
/// names and slices are compared exactly; the tests only where statsmodels computed them
/// (full rank, not an exact fit).
fn formula_terms(c: &Case) -> Result<Out, Error> {
    let df = frame(c)?;
    let f = c.str("formula");
    let model = ols(f, &df)?;
    let mut o = Out::new();
    let res = model.fit();
    let design = match &res {
        Ok(r) => r.design_info.clone(),
        // An unfittable design (fewer rows than columns): the terms come from the formula.
        Err(_) => Some(dmatrices(f, &df)?.x_design_info),
    };
    let Some(design) = design else {
        return Err(Error::InvalidInput(
            "a formula model without design_info".into(),
        ));
    };
    let names: Vec<String> = design.term_names().iter().map(|s| s.to_string()).collect();
    let names_ok = strings(c, "term_names").is_some_and(|w| w == names);
    if !names_ok {
        o.notes.push(format!(
            "term names: rust {names:?}, patsy {:?}",
            strings(c, "term_names")
        ));
    }
    o.scalar("names_match", f64::from(u8::from(names_ok)), 0.0);
    o.push(
        "term_slices",
        design
            .term_name_slices()
            .into_iter()
            .flat_map(|(_, r)| [r.start as f64, r.end as f64]),
        0.0,
    );
    let wants_tests = c
        .expected
        .as_ref()
        .is_some_and(|e| !e["wald_statistic"].is_null());
    if !wants_tests {
        return Ok(o);
    }
    let res = res?;
    let t = clamp_tol(cond_tol(c.f64("cond")));
    let mut opts = WaldTestTermsOptions::new().skip_single(c.bool("skip_single"));
    for name in strings(c, "combine_terms").unwrap_or_default() {
        opts = opts.combine_term(name);
    }
    let wt = res.wald_test_terms_with(&opts)?;
    let wald_names: Vec<String> = wt.table.iter().map(|r| r.name.clone()).collect();
    if strings(c, "wald_names").is_none_or(|w| w != wald_names) {
        o.notes
            .push(format!("wald_test_terms rows: rust {wald_names:?}"));
        o.scalar("names_match", 0.0, 0.0);
    }
    let stat: Vec<f64> = wt.table.iter().map(|r| r.statistic).collect();
    o.push_abs(
        "wald_statistic",
        stat.iter().copied(),
        t,
        t * max_abs(&stat),
    )
    .push_abs("wald_pvalue", wt.table.iter().map(|r| r.pvalue), t, t)
    .push(
        "wald_df_constraint",
        wt.table.iter().map(|r| r.df_constraint as f64),
        0.0,
    );
    if let Some(term) = c.get("pair_term").as_str() {
        let method = c.str("method").parse()?;
        let popts = TTestPairwiseOptions::new().method(vec![method]);
        let pw = res.t_test_pairwise_with(term, &popts)?;
        let coef: Vec<f64> = pw.result_frame.iter().map(|r| r.coef).collect();
        let se: Vec<f64> = pw.result_frame.iter().map(|r| r.std_err).collect();
        o.push_abs("pair_coef", coef.iter().copied(), t, t * max_abs(&coef))
            .push_abs("pair_std_err", se.iter().copied(), t, t * max_abs(&se))
            .push_abs(
                "pair_pvalue",
                pw.result_frame.iter().map(|r| r.pvalue),
                t,
                t,
            )
            .push_abs(
                "pair_pvalue_corrected",
                pw.result_frame.iter().map(|r| r.pvalue_corrected[0]),
                t,
                t,
            );
    }
    Ok(o)
}
