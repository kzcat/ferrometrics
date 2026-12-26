//! Nonparametric smoothers: LOWESS.

use ferrometrics::Error;
use ferrometrics::nonparametric::{LowessOptions, Missing, lowess};

use super::common::{Case, Handler, Out, TOL};

pub const HANDLERS: &[(&str, Handler)] = &[("lowess", lowess_h)];

/// `lowess(endog, exog, frac, it, delta, xvals, is_sorted, missing, return_sorted)`
/// (tools/differential/models/nonparametric.py, `build_lowess`).
///
/// The kernel is a step by step port with numpy's summation order, so the two agree to a few
/// ulps on well-posed input (the parity fixtures show a largest relative difference of 2.2e-16),
/// and `TOL` is far above what is observed. The data are parsed exactly (strings). A result
/// that depends on numpy's unspecified order of equal `exog` is marked `meta.gray` by the
/// generator: the port sorts stably.
fn lowess_h(c: &Case) -> Result<Out, Error> {
    let it = c.get("it").as_i64().expect("input.it is not an integer");
    let mut opts = LowessOptions::new()
        .frac(c.f64("frac"))
        .it(it)
        .delta(c.f64("delta"))
        .is_sorted(c.bool("is_sorted"))
        .missing(c.str("missing").parse::<Missing>()?)
        .return_sorted(c.bool("return_sorted"));
    if c.has("xvals") {
        opts = opts.xvals(c.vec("xvals"));
    }
    let r = lowess(&c.vec("endog"), &c.vec("exog"), &opts)?;
    let mut o = Out::new();
    o.push("fitted", r.fitted.iter().copied(), TOL);
    if let Some(x) = &r.exog {
        o.push("exog", x.iter().copied(), TOL);
    }
    Ok(o)
}
