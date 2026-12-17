//! Parity tests for the extra GLM families (InverseGaussian, NegativeBinomial, Tweedie)
//! and links (sqrt, cloglog, loglog, cauchy, logc, generic Power, ...) against
//! statsmodels `GLM(...).fit()`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm_ext`.

mod parity_genmod_common;

/// Relative tolerance for `llf` of the Tweedie `var_power = 1.2` fixture, 1e-6
/// instead of 1e-8. The exact Tweedie log-likelihood needs `scipy.special.wright_bessel`,
/// whose asymptotic branch for large arguments is only accurate to about 5e-6
/// relative (it is called here with arguments up to 2e5 and `a = 4`; checked
/// against mpmath at 50 digits: scipy is off by up to 4.7e-6 in the Wright function,
/// 1e-7 relative in the summed llf). Coefficients, deviance, scale and
/// covariances are unaffected and keep the default tolerance. The other Tweedie
/// fixtures (1.5, 1.8) stay inside the accurate series branch and pass at 1e-8.
const WRIGHT_BESSEL_LLF_TOL: f64 = 1e-6;
use parity_genmod_common::{TOL, run, run_with_llf_tol};

#[test]
fn binomial_cauchy() {
    run("glm_binomial_cauchy");
}

#[test]
fn binomial_cloglog() {
    run("glm_binomial_cloglog");
}

#[test]
fn binomial_cloglog_star98() {
    run("glm_binomial_cloglog_star98");
}

#[test]
fn binomial_logc() {
    run("glm_binomial_logc");
}

#[test]
fn binomial_loglog() {
    run("glm_binomial_loglog");
}

#[test]
fn binomial_probit() {
    run("glm_binomial_probit");
}

#[test]
fn gamma_identity() {
    run("glm_gamma_identity");
}

#[test]
fn ig_identity() {
    run("glm_ig_identity");
}

#[test]
fn ig_inverse_power() {
    run("glm_ig_inverse_power");
}

#[test]
fn ig_inverse_squared() {
    run("glm_ig_inverse_squared");
}

#[test]
fn ig_log() {
    run("glm_ig_log");
}

#[test]
fn nb_alpha05_log() {
    run("glm_nb_alpha05_log");
}

#[test]
fn nb_alpha17_log() {
    run("glm_nb_alpha17_log");
}

#[test]
fn nb_canonical_link() {
    run("glm_nb_canonical_link");
}

#[test]
fn nb_cloglog() {
    run("glm_nb_cloglog");
}

#[test]
fn nb_default_alpha() {
    run("glm_nb_default_alpha");
}

#[test]
fn nb_identity() {
    run("glm_nb_identity");
}

#[test]
fn nb_power03() {
    run("glm_nb_power03");
}

#[test]
fn nb_sqrt() {
    run("glm_nb_sqrt");
}

#[test]
fn poisson_identity() {
    run("glm_poisson_identity");
}

#[test]
fn poisson_sqrt() {
    run("glm_poisson_sqrt");
}

#[test]
fn tweedie_p1() {
    run("glm_tweedie_p1");
}

#[test]
fn tweedie_p12() {
    let res = run_with_llf_tol("glm_tweedie_p12", TOL, WRIGHT_BESSEL_LLF_TOL);
    // The exact llf at these fitted values, from a 50-digit mpmath evaluation of
    // the Wright-Bessel series. This crate agrees with it to 1e-13, so the
    // difference to the fixture is statsmodels' (scipy's) error.
    let exact = -352.28881014441913;
    assert!(
        (res.llf - exact).abs() <= 1e-9 * exact.abs(),
        "llf {} vs exact {exact}",
        res.llf
    );
}

#[test]
fn tweedie_p12_eql() {
    run("glm_tweedie_p12_eql");
}

#[test]
fn tweedie_p15() {
    run("glm_tweedie_p15");
}

#[test]
fn tweedie_p15_eql() {
    run("glm_tweedie_p15_eql");
}

#[test]
fn tweedie_p15_identity() {
    run("glm_tweedie_p15_identity");
}

#[test]
fn tweedie_p15_power07() {
    run("glm_tweedie_p15_power07");
}

#[test]
fn tweedie_p15_sqrt() {
    run("glm_tweedie_p15_sqrt");
}

#[test]
fn tweedie_p18() {
    run("glm_tweedie_p18");
}

#[test]
fn tweedie_p18_eql() {
    run("glm_tweedie_p18_eql");
}

#[test]
fn tweedie_p2() {
    run("glm_tweedie_p2");
}

#[test]
fn tweedie_p2_eql() {
    run("glm_tweedie_p2_eql");
}

#[test]
fn tweedie_p3_nan_llf() {
    run("glm_tweedie_p3_nan_llf");
}
