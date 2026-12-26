//! Parity tests for `anova_lm_results` and `anova_terms`: the ANOVA table of a
//! formula-fitted model, with the terms read from its design, against
//! `sm.stats.anova_lm(res, typ=...)`. Regenerate fixtures with
//! `uv run tools/gen_fixtures.py stats_anova_formula`.

mod parity_formula_common;

use ferrometrics::formula::{ols, wls};
use ferrometrics::regression::{CovType, RegressionResults};
use ferrometrics::stats::anova::{AnovaTable, AnovaType, anova_lm_results, anova_terms};
use parity_formula_common::*;
use serde_json::Value;

/// Relative tolerance. The tables are closed-form linear algebra on the same design as
/// statsmodels (they agree to about 1e-10); 1e-7 is the project default. Type II with
/// `robust` uses an orthogonal complement from QR (scipy there, nalgebra here); F is
/// invariant to the choice of basis.
const TOL: f64 = 1e-7;

fn check(tag: &str, got: &AnovaTable, want: &Value) {
    let want = want.as_array().unwrap();
    assert_eq!(got.rows.len(), want.len(), "{tag}: row count");
    for (g, w) in got.rows.iter().zip(want) {
        let name = w["name"].as_str().unwrap();
        assert_eq!(g.name, name, "{tag}: row name");
        let tag = format!("{tag} {name}");
        assert_close(&format!("{tag} df"), g.df, w["df"].as_f64().unwrap(), TOL);
        assert_close(
            &format!("{tag} sum_sq"),
            g.sum_sq,
            w["sum_sq"].as_f64().unwrap(),
            TOL,
        );
        // The residual row has null F and p-value, which `assert_close` reads as NaN.
        let f = w["f"].as_f64().unwrap_or(f64::NAN);
        let p = w["pvalue"].as_f64().unwrap_or(f64::NAN);
        assert_close(&format!("{tag} F"), g.f_value, f, TOL);
        assert_close(&format!("{tag} p"), g.pvalue, p, TOL);
    }
}

fn fit(f: &Value) -> RegressionResults {
    let df = frame(&f["data"]);
    let formula = f["formula"].as_str().unwrap();
    let res = if f["weights"].is_null() {
        ols(formula, &df).unwrap().fit().unwrap()
    } else {
        let w = floats(&f["weights"]);
        wls(formula, &df, &w).unwrap().fit().unwrap()
    };
    match f["cov_type"].as_str() {
        None => res,
        Some("HC1") => res.get_robustcov_results(CovType::Hc1, None).unwrap(),
        Some(other) => panic!("unexpected cov_type {other}"),
    }
}

fn run(name: &str) {
    let f = load(name);
    let res = fit(&f);
    let info = res.design_info.as_ref().unwrap();

    // The term names and factors patsy reports.
    assert_eq!(
        info.term_names(),
        strings(&f["term_names"]),
        "{name}: term names"
    );
    let want_factors: Vec<Vec<String>> = f["term_factors"]
        .as_array()
        .unwrap()
        .iter()
        .map(strings)
        .collect();
    let got_factors: Vec<Vec<String>> = info
        .term_factors()
        .into_iter()
        .map(|(_, fs)| fs.into_iter().map(str::to_string).collect())
        .collect();
    assert_eq!(got_factors, want_factors, "{name}: term factors");

    // statsmodels' type I of a WLS fit sums the squares of the unweighted effects (a
    // quirk, see `anova_lm_results`), which ferrometrics does not reproduce.
    let weighted = !f["weights"].is_null();
    if weighted {
        assert!(anova_lm_results(&res, AnovaType::I, None).is_err());
        assert!(anova_lm_results(&res, AnovaType::I, Some(CovType::Hc3)).is_err());
    } else {
        check(
            &format!("{name} typ1"),
            &anova_lm_results(&res, AnovaType::I, None).unwrap(),
            &f["typ1"],
        );
    }
    check(
        &format!("{name} typ2"),
        &anova_lm_results(&res, AnovaType::II, None).unwrap(),
        &f["typ2"],
    );
    check(
        &format!("{name} typ3"),
        &anova_lm_results(&res, AnovaType::III, None).unwrap(),
        &f["typ3"],
    );
    for (tag, hc) in [
        ("hc0", CovType::Hc0),
        ("hc1", CovType::Hc1),
        ("hc2", CovType::Hc2),
        ("hc3", CovType::Hc3),
    ] {
        check(
            &format!("{name} typ2 {tag}"),
            &anova_lm_results(&res, AnovaType::II, Some(hc)).unwrap(),
            &f[format!("typ2_{tag}")],
        );
        check(
            &format!("{name} typ3 {tag}"),
            &anova_lm_results(&res, AnovaType::III, Some(hc)).unwrap(),
            &f[format!("typ3_{tag}")],
        );
        // Type I ignores `robust`.
        if !weighted {
            check(
                &format!("{name} typ1 {tag}"),
                &anova_lm_results(&res, AnovaType::I, Some(hc)).unwrap(),
                &f["typ1"],
            );
        }
    }

    // The terms listed are the rows of the table, without the Residual row.
    for (typ, want) in [
        (AnovaType::I, "typ1"),
        (AnovaType::II, "typ2"),
        (AnovaType::III, "typ3"),
    ] {
        let rows: Vec<String> = f[want]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["name"].as_str().unwrap().to_string())
            .collect();
        let names: Vec<String> = anova_terms(&res, typ)
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(names[..], rows[..rows.len() - 1], "{name} {want}: terms");
    }
}

#[test]
fn additive() {
    run("stats_anova_formula_additive");
}

#[test]
fn interaction() {
    run("stats_anova_formula_interaction");
}

#[test]
fn sum_coded_unbalanced() {
    run("stats_anova_formula_sum_unbalanced");
}

#[test]
fn numeric_by_categorical_interaction() {
    run("stats_anova_formula_numeric_interaction");
}

#[test]
fn three_way_interaction() {
    run("stats_anova_formula_three_way");
}

#[test]
fn terms_in_another_order() {
    run("stats_anova_formula_order");
}

#[test]
fn no_intercept() {
    run("stats_anova_formula_no_intercept");
}

#[test]
fn weighted_least_squares() {
    run("stats_anova_formula_wls");
}

#[test]
fn result_fitted_with_hc1() {
    run("stats_anova_formula_fit_hc1");
}
