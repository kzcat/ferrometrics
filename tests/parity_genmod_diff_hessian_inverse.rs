//! Regression test for a bug found by the differential harness (`tools/differential`): the GLM
//! robust covariance inverted a 4 x 4 Hessian of condition 2.9e6 with nalgebra's cofactor
//! formulas, and every `bse` was 3.4e-6 too large. Fixture:
//! `uv run tools/gen_fixtures.py genmod_diff_hessian_inverse`.

mod parity_genmod_common;

use parity_genmod_common::run;

#[test]
fn robust_covariance_inverts_the_hessian_by_lu() {
    run("glm_diff_inversegaussian_identity_hc2");
}
