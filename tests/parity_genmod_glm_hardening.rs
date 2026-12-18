//! Parity tests for the GLM robust covariance with `maxlags >= nobs` and with zero
//! weights. Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm_hardening`.
//!
//! `maxlags >= nobs` is compared with statsmodels directly at the default tolerance.
//!
//! statsmodels returns NaN standard errors for a zero `freq_weights` or
//! `var_weights` entry with `HC0` to `HC3` and `HAC` (it divides 0 by 0), so the
//! zero-weight fixtures hold statsmodels results for a weight of `1e-24` in place of
//! the zero, which is the limit ferrometrics returns, and for `HC0` also the fit on
//! the data without the zero-weight rows.

mod parity_genmod_common;

use parity_genmod_common::{TOL, check_vec, fit_fixture, load, run, try_fit_fixture};

/// The fixtures stand in a weight of 1e-24 for the zero, and IRLS stops at a
/// deviance change of 1e-8, so parameters agree to about 1e-9 relative at best;
/// 1e-7 is the repository's tolerance for iterative estimators.
const ZERO_WEIGHT_TOL: f64 = 1e-7;

macro_rules! parity {
    ($($name:ident => $fixture:literal),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                run($fixture);
            }
        )*
    };
}

parity! {
    hac_maxlags_nobs_minus_2 => "glm_poisson_hac_maxlags28",
    hac_maxlags_nobs_minus_1 => "glm_poisson_hac_maxlags29",
    hac_maxlags_nobs => "glm_poisson_hac_maxlags30",
    hac_maxlags_nobs_plus_1 => "glm_poisson_hac_maxlags31",
    hac_maxlags_3_nobs => "glm_poisson_hac_maxlags90",
    hac_maxlags_5000 => "glm_poisson_hac_maxlags5000",
    hac_correction_maxlags_2_nobs => "glm_gamma_log_hac_corr_maxlags60",
}

fn check_zero_weights(name: &str, with_dropped: bool) {
    let f = load(name);
    let res = fit_fixture(&f);
    assert!(
        res.bse.iter().all(|b| b.is_finite() && *b > 0.0),
        "{name}: bse {:?}",
        res.bse
    );
    assert!(res.cov_params.iter().all(|v| v.is_finite()), "{name}");
    check_vec(
        &format!("{name}: params"),
        &res.params,
        &f["params"],
        ZERO_WEIGHT_TOL,
    );
    check_vec(
        &format!("{name}: bse"),
        &res.bse,
        &f["bse"],
        ZERO_WEIGHT_TOL,
    );
    if with_dropped {
        check_vec(
            &format!("{name}: params vs dropped rows"),
            &res.params,
            &f["params_dropped"],
            ZERO_WEIGHT_TOL,
        );
        check_vec(
            &format!("{name}: bse vs dropped rows"),
            &res.bse,
            &f["bse_dropped"],
            ZERO_WEIGHT_TOL,
        );
    }
    let k = res.params.len();
    for i in 0..k {
        for j in 0..k {
            let want = f["cov_params"][i][j].as_f64().unwrap();
            let got = res.cov_params[(i, j)];
            let scale = (res.cov_params[(i, i)] * res.cov_params[(j, j)]).sqrt();
            assert!(
                (got - want).abs() <= ZERO_WEIGHT_TOL * scale.max(want.abs()) + 1e-12,
                "{name}: cov_params[{i}][{j}]: got {got}, want {want}"
            );
        }
    }
    // Everything else stays finite as well (the log-likelihood too: zero-weight
    // rows add nothing to it).
    for (n, v) in [
        ("llf", res.llf),
        ("deviance", res.deviance),
        ("scale", res.scale),
        ("pearson_chi2", res.pearson_chi2),
    ] {
        assert!(v.is_finite(), "{name}: {n} = {v}");
    }
}

#[test]
fn hc0_zero_freq_weights() {
    check_zero_weights("glm_poisson_hc0_zero_freqw", true);
}

#[test]
fn hc0_zero_var_weights() {
    check_zero_weights("glm_poisson_hc0_zero_varw", true);
}

#[test]
fn hc0_zero_freq_and_var_weights() {
    check_zero_weights("glm_poisson_hc0_zero_both", true);
}

#[test]
fn hc0_gamma_zero_freq_weights_with_x2_scale() {
    check_zero_weights("glm_gamma_log_hc0_zero_freqw_x2", true);
}

#[test]
fn hc0_binomial_zero_var_weights() {
    check_zero_weights("glm_binomial_hc0_zero_varw", true);
}

#[test]
fn hc0_gaussian_zero_freq_weights() {
    check_zero_weights("glm_gaussian_hc0_zero_freqw", true);
}

#[test]
fn hac_zero_freq_weights() {
    check_zero_weights("glm_poisson_hac_zero_freqw", false);
}

#[test]
fn hac_zero_var_weights() {
    check_zero_weights("glm_gamma_log_hac_zero_varw", false);
}

#[test]
fn hac_uniform_zero_freq_weights() {
    check_zero_weights("glm_gaussian_hac_uniform_zero_freqw", false);
}

/// A window as long as the data with the uniform kernel gives negative variances:
/// statsmodels returns NaN standard errors, ferrometrics an error.
#[test]
fn hac_uniform_kernel_with_negative_variance_is_an_error() {
    let name = "glm_poisson_hac_uniform_maxlags30";
    let f = load(name);
    assert!(f["bse"].as_array().unwrap().iter().all(|b| b.is_null()));
    let e = try_fit_fixture(&f).unwrap_err();
    assert!(e.to_string().contains("negative variance"), "{e}");
}

/// The default tolerance is the one used for the `maxlags` fixtures above.
#[test]
fn default_tolerance_is_unchanged() {
    assert_eq!(TOL, 1e-8);
}
