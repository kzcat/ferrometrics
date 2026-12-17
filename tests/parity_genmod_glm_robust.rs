//! Parity tests for GLM robust covariance (`cov_type` HC0-HC3, HAC) and the `scale`
//! options (`'X2'`, `'dev'`, a float) against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm_ext`.

mod parity_genmod_common;
use parity_genmod_common::run;

#[test]
fn binomial_cloglog_hc0() {
    run("glm_binomial_cloglog_hc0");
}

#[test]
fn binomial_hac_lags2() {
    run("glm_binomial_hac_lags2");
}

#[test]
fn binomial_hc0() {
    run("glm_binomial_hc0");
}

#[test]
fn binomial_probit_hc0() {
    run("glm_binomial_probit_hc0");
}

#[test]
fn binomial_scale_x2() {
    run("glm_binomial_scale_x2");
}

#[test]
fn binomial_star98_hc0() {
    run("glm_binomial_star98_hc0");
}

#[test]
fn binomial_star98_scale_dev() {
    run("glm_binomial_star98_scale_dev");
}

#[test]
fn binomial_star98_scale_x2() {
    run("glm_binomial_star98_scale_x2");
}

#[test]
fn gamma_inverse_hc0() {
    run("glm_gamma_inverse_hc0");
}

#[test]
fn gamma_log_hac_lags4() {
    run("glm_gamma_log_hac_lags4");
}

#[test]
fn gamma_log_hc0() {
    run("glm_gamma_log_hc0");
}

#[test]
fn gamma_log_scale_dev() {
    run("glm_gamma_log_scale_dev");
}

#[test]
fn gamma_log_scale_float_hc0() {
    run("glm_gamma_log_scale_float_hc0");
}

#[test]
fn gamma_log_varw_hc0() {
    run("glm_gamma_log_varw_hc0");
}

#[test]
fn gaussian_hc0() {
    run("glm_gaussian_hc0");
}

#[test]
fn gaussian_scale_dev() {
    run("glm_gaussian_scale_dev");
}

#[test]
fn gaussian_scale_float() {
    run("glm_gaussian_scale_float");
}

#[test]
fn ig_log_hc0() {
    run("glm_ig_log_hc0");
}

#[test]
fn nb_hc0() {
    run("glm_nb_hc0");
}

#[test]
fn nb_scale_x2() {
    run("glm_nb_scale_x2");
}

#[test]
fn poisson_freqw_hc0() {
    run("glm_poisson_freqw_hc0");
}

#[test]
fn poisson_hac_freqw() {
    run("glm_poisson_hac_freqw");
}

#[test]
fn poisson_hac_lags0() {
    run("glm_poisson_hac_lags0");
}

#[test]
fn poisson_hac_lags2() {
    run("glm_poisson_hac_lags2");
}

#[test]
fn poisson_hac_lags3_corr() {
    run("glm_poisson_hac_lags3_corr");
}

#[test]
fn poisson_hac_lags5() {
    run("glm_poisson_hac_lags5");
}

#[test]
fn poisson_hac_uniform_lags3() {
    run("glm_poisson_hac_uniform_lags3");
}

#[test]
fn poisson_hc0() {
    run("glm_poisson_hc0");
}

#[test]
fn poisson_hc1() {
    run("glm_poisson_hc1");
}

#[test]
fn poisson_hc2() {
    run("glm_poisson_hc2");
}

#[test]
fn poisson_hc3() {
    run("glm_poisson_hc3");
}

#[test]
fn poisson_offset_hc0() {
    run("glm_poisson_offset_hc0");
}

#[test]
fn poisson_scale_dev() {
    run("glm_poisson_scale_dev");
}

#[test]
fn poisson_scale_dev_freqw() {
    run("glm_poisson_scale_dev_freqw");
}

#[test]
fn poisson_scale_float() {
    run("glm_poisson_scale_float");
}

#[test]
fn poisson_scale_x2() {
    run("glm_poisson_scale_x2");
}

#[test]
fn poisson_scale_x2_hc0() {
    run("glm_poisson_scale_x2_hc0");
}

#[test]
fn poisson_scale_x2_offset() {
    run("glm_poisson_scale_x2_offset");
}

#[test]
fn poisson_sqrt_hc0() {
    run("glm_poisson_sqrt_hc0");
}

#[test]
fn poisson_varw_hc0() {
    run("glm_poisson_varw_hc0");
}

#[test]
fn tweedie_hc0() {
    run("glm_tweedie_hc0");
}

#[test]
fn binomial_cauchy_hc0() {
    run("glm_binomial_cauchy_hc0");
}

#[test]
fn binomial_loglog_hc0() {
    run("glm_binomial_loglog_hc0");
}

#[test]
fn binomial_logc_hc0() {
    run("glm_binomial_logc_hc0");
}

#[test]
fn nb_canonical_link_hc0() {
    run("glm_nb_canonical_link_hc0");
}

#[test]
fn tweedie_p15_power07_hc0() {
    run("glm_tweedie_p15_power07_hc0");
}

#[test]
fn ig_inverse_squared_hc0() {
    run("glm_ig_inverse_squared_hc0");
}
