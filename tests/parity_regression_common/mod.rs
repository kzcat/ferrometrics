//! Helpers shared by the `parity_regression_*` integration tests.
#![allow(dead_code)]

use ferrometrics::regression::RegressionResults;
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

/// Relative tolerance for closed-form estimators (WLS, GLS, HC, HAC): these are
/// direct linear algebra, so they agree with statsmodels to about 1e-12 and the
/// project default of 1e-7 leaves room for different SVD/Cholesky round-off.
pub const TOL: f64 = 1e-7;

pub fn load(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

pub fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

pub fn vector(f: &Value, key: &str) -> DVector<f64> {
    DVector::from_vec(floats(&f[key]))
}

pub fn matrix(f: &Value, key: &str) -> DMatrix<f64> {
    let rows: Vec<Vec<f64>> = f[key].as_array().unwrap().iter().map(floats).collect();
    DMatrix::from_row_iterator(rows.len(), rows[0].len(), rows.into_iter().flatten())
}

pub fn assert_close(name: &str, got: f64, want: f64, tol: f64) {
    assert!(
        approx::relative_eq!(got, want, max_relative = tol, epsilon = 1e-12),
        "{name}: got {got}, want {want}"
    );
}

pub fn check_vec(name: &str, got: &DVector<f64>, want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_close(&format!("{name}[{i}]"), *g, *w, tol);
    }
}

/// Compare every field recorded by `result_fields` in tools/fixtures/regression_ols.py.
pub fn check_fields(res: &RegressionResults, f: &Value, tol: f64) {
    check_vec("params", &res.params, &floats(&f["params"]), tol);
    check_vec("bse", &res.bse, &floats(&f["bse"]), tol);
    check_vec("tvalues", &res.tvalues, &floats(&f["tvalues"]), tol);
    check_vec("pvalues", &res.pvalues, &floats(&f["pvalues"]), tol);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    check_vec("conf_int_lower", &lo, &floats(&f["conf_int_lower"]), tol);
    check_vec("conf_int_upper", &hi, &floats(&f["conf_int_upper"]), tol);
    for (n, g) in [
        ("rsquared", res.rsquared),
        ("rsquared_adj", res.rsquared_adj),
        ("fvalue", res.fvalue),
        ("f_pvalue", res.f_pvalue),
        ("llf", res.llf),
        ("aic", res.aic),
        ("bic", res.bic),
        ("ssr", res.ssr),
        ("scale", res.scale),
        ("df_model", res.df_model),
        ("df_resid", res.df_resid),
        ("nobs", res.nobs),
    ] {
        assert_close(n, g, f[n].as_f64().unwrap(), tol);
    }
}

/// Text following `label` on the line that contains it, as the first whitespace token.
fn value_after(summary: &str, label: &str) -> f64 {
    let line = summary
        .lines()
        .find(|l| l.contains(label))
        .unwrap_or_else(|| panic!("summary has no line with {label:?}:\n{summary}"));
    let rest = &line[line.find(label).unwrap() + label.len()..];
    let tok = rest.split_whitespace().next().unwrap();
    tok.parse()
        .unwrap_or_else(|_| panic!("cannot parse {tok:?} after {label:?}"))
}

/// Summary numbers are printed with 5 significant digits, so compare at 1e-4.
const SUMMARY_TOL: f64 = 1e-4;

/// Check that the key numbers of `res.summary()` match the fixture.
/// Right-column labels are preceded by two spaces so that `R-squared:` does not
/// match `Adj. R-squared:`.
pub fn check_summary(res: &RegressionResults, f: &Value, model: &str) {
    let s = res.summary();
    assert!(s.contains(&format!("{model} Regression Results")), "{s}");
    for (label, key) in [
        ("  R-squared:", "rsquared"),
        ("Adj. R-squared:", "rsquared_adj"),
        ("F-statistic:", "fvalue"),
        ("Prob (F-statistic):", "f_pvalue"),
        ("Log-Likelihood:", "llf"),
        ("AIC:", "aic"),
        ("BIC:", "bic"),
        ("No. Observations:", "nobs"),
        ("Df Residuals:", "df_resid"),
        ("Df Model:", "df_model"),
    ] {
        assert_close(
            label,
            value_after(&s, label),
            f[key].as_f64().unwrap(),
            SUMMARY_TOL,
        );
    }
    for (label, key) in [
        ("Durbin-Watson:", "durbin_watson"),
        ("Skew:", "skew"),
        ("Kurtosis:", "kurtosis"),
        ("Jarque-Bera (JB):", "jarque_bera"),
        ("Prob(JB):", "jarque_bera_pvalue"),
        ("Cond. No.", "condition_number"),
    ] {
        if let Some(want) = f[key].as_f64() {
            assert_close(label, value_after(&s, label), want, SUMMARY_TOL);
        }
    }

    // Coefficient table: name, coef, std err, t/z, p, [0.025, 0.975].
    let rows: Vec<Vec<f64>> = s
        .lines()
        .skip_while(|l| !l.contains("coef"))
        .skip(2)
        .take_while(|l| !l.starts_with('='))
        .map(|l| {
            l.split_whitespace()
                .skip(1)
                .map(|t| t.parse().unwrap())
                .collect()
        })
        .collect();
    let (params, bse, tv, pv) = (
        floats(&f["params"]),
        floats(&f["bse"]),
        floats(&f["tvalues"]),
        floats(&f["pvalues"]),
    );
    let (lo, hi) = (floats(&f["conf_int_lower"]), floats(&f["conf_int_upper"]));
    assert_eq!(rows.len(), params.len(), "{s}");
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r.len(), 6, "row {i}: {r:?}");
        assert_close(&format!("coef[{i}]"), r[0], params[i], SUMMARY_TOL);
        assert_close(&format!("std err[{i}]"), r[1], bse[i], SUMMARY_TOL);
        // t and p are printed with 3 decimals.
        assert!((r[2] - tv[i]).abs() < 6e-4, "t[{i}]");
        assert!((r[3] - pv[i]).abs() < 6e-4, "p[{i}]");
        assert_close(&format!("lo[{i}]"), r[4], lo[i], SUMMARY_TOL);
        assert_close(&format!("hi[{i}]"), r[5], hi[i], SUMMARY_TOL);
    }
}
