//! Parity tests for GLM `exposure`, `var_weights` and `freq_weights` against statsmodels.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm_ext`.

mod parity_genmod_common;
use parity_genmod_common::run;

#[test]
fn binomial_freqw() {
    run("glm_binomial_freqw");
}

#[test]
fn binomial_star98_freqw() {
    run("glm_binomial_star98_freqw");
}

#[test]
fn binomial_varw() {
    run("glm_binomial_varw");
}

#[test]
fn gamma_log_exposure() {
    run("glm_gamma_log_exposure");
}

#[test]
fn gamma_log_freqw() {
    run("glm_gamma_log_freqw");
}

#[test]
fn gamma_log_freqw_varw() {
    run("glm_gamma_log_freqw_varw");
}

#[test]
fn gamma_log_varw() {
    run("glm_gamma_log_varw");
}

#[test]
fn gaussian_freqw() {
    run("glm_gaussian_freqw");
}

#[test]
fn gaussian_varw() {
    run("glm_gaussian_varw");
}

#[test]
fn ig_log_varw() {
    run("glm_ig_log_varw");
}

#[test]
fn nb_exposure() {
    run("glm_nb_exposure");
}

#[test]
fn nb_freqw() {
    run("glm_nb_freqw");
}

#[test]
fn nb_varw() {
    run("glm_nb_varw");
}

#[test]
fn poisson_exposure() {
    run("glm_poisson_exposure");
}

#[test]
fn poisson_exposure_offset() {
    run("glm_poisson_exposure_offset");
}

#[test]
fn poisson_freqw() {
    run("glm_poisson_freqw");
}

#[test]
fn poisson_freqw_offset() {
    run("glm_poisson_freqw_offset");
}

#[test]
fn poisson_freqw_varw_exposure() {
    run("glm_poisson_freqw_varw_exposure");
}

#[test]
fn poisson_varw() {
    run("glm_poisson_varw");
}

#[test]
fn tweedie_exposure() {
    run("glm_tweedie_exposure");
}

#[test]
fn tweedie_varw() {
    run("glm_tweedie_varw");
}
