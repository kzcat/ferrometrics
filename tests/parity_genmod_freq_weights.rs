//! Parity tests for GLM fits whose frequency weights add up to more than the number of rows
//! (`wnobs` in statsmodels), against statsmodels 0.14.6. Regenerate the fixtures with
//! `uv run tools/gen_fixtures.py genmod_freq_weights`.
//!
//! statsmodels does not compare the number of rows with the rank of the design: it counts
//! `wnobs = freq_weights.sum()` observations. Each case is checked with `freq_weights` and on the
//! rows repeated `freq_weights` times; statsmodels gives the same estimates for both.

mod parity_genmod_common;
use parity_genmod_common::{check_vec, fit_fixture, load, run};

/// Poisson and binomial fits with as many rows as parameters are saturated, and every field
/// (including the likelihood) is compared at the default tolerance.
#[test]
fn poisson_issue_case() {
    let w = run("glm_fw_nobs_poisson");
    let e = run("glm_fw_nobs_poisson_expanded");
    assert_eq!(w.df_resid, 8.0);
    assert_eq!(w.wnobs, 10.0);
    check_vec(
        "params",
        &w.params,
        &load("glm_fw_nobs_poisson_expanded")["params"],
        1e-7,
    );
    check_vec(
        "bse",
        &w.bse,
        &load("glm_fw_nobs_poisson_expanded")["bse"],
        1e-7,
    );
    assert_eq!(w.df_resid, e.df_resid);
}

#[test]
fn poisson_three_rows_three_coefficients() {
    run("glm_fw_nobs_poisson_3x3");
    run("glm_fw_nobs_poisson_3x3_expanded");
}

#[test]
fn poisson_one_row_one_coefficient() {
    run("glm_fw_nobs_poisson_one_row");
    run("glm_fw_nobs_poisson_one_row_expanded");
}

#[test]
fn binomial_fraction() {
    run("glm_fw_nobs_binomial_fraction");
    run("glm_fw_nobs_binomial_fraction_expanded");
}

/// Weights that are not counts, with a total of 3 for 2 coefficients.
#[test]
fn poisson_fractional_weights() {
    let res = run("glm_fw_nobs_poisson_fractional");
    assert_eq!(res.df_resid, 1.0);
}

/// Estimated scale. The fit is saturated, so the deviance, the scale and the standard errors are
/// rounding noise of the order 1e-15 in both implementations: they are compared on an absolute
/// scale, and the likelihood (of the order -log(scale)) is not compared.
#[test]
fn gaussian_estimated_scale() {
    for name in ["glm_fw_nobs_gaussian", "glm_fw_nobs_gaussian_expanded"] {
        let f = load(name);
        let res = fit_fixture(&f);
        check_vec(name, &res.params, &f["params"], 1e-12);
        check_vec(name, &res.fittedvalues, &f["fittedvalues"], 1e-12);
        assert_eq!(res.df_resid, f["df_resid"].as_f64().unwrap(), "{name}");
        assert_eq!(res.df_resid, 8.0, "{name}");
        assert_eq!(res.df_model, 1.0, "{name}");
        assert!(res.scale.abs() < 1e-12, "{name}: scale {}", res.scale);
        assert!(
            res.deviance.abs() < 1e-12,
            "{name}: deviance {}",
            res.deviance
        );
        assert!(
            res.bse.iter().all(|v| v.abs() < 1e-10),
            "{name}: bse {}",
            res.bse
        );
    }
}
