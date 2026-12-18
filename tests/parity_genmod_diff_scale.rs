//! Regression test for a bug found by the differential harness (`tools/differential`): an
//! intermediate IRLS iterate with a nonsensical scale estimate was rejected although statsmodels
//! goes on to converge. Fixture: `uv run tools/gen_fixtures.py genmod_diff_scale`.

mod parity_genmod_common;

use parity_genmod_common::run;

#[test]
fn only_the_final_scale_is_checked() {
    run("glm_diff_poisson_identity_dev_scale");
}
