//! Generalized linear models (`statsmodels.genmod`).
//!
//! [`Glm`] is fitted by iteratively reweighted least squares and mirrors
//! `statsmodels.api.GLM(...).fit()`. The exponential families and link
//! functions live in [`families`].
//!
//! Supported, with the statsmodels names:
//!
//! * families: Gaussian, Binomial, Poisson, Gamma, InverseGaussian,
//!   NegativeBinomial (fixed `alpha`) and Tweedie (`var_power`, `eql`);
//! * links: identity, log, logit, probit, inverse power, sqrt, inverse squared,
//!   generic `Power(p)`, logc, cauchy, cloglog, loglog and the negative binomial
//!   link, restricted to the combinations statsmodels accepts for each family;
//! * `offset`, `exposure`, `freq_weights` and `var_weights`;
//! * `fit(scale=...)` ([`Scale`]) and `fit(cov_type=...)` ([`CovType`]: HC0-HC3, HAC);
//! * [`GlmResults::summary`].

mod cov;
pub mod families;
pub mod glm;
mod summary;

pub use cov::{CovType, HacKernel};
pub use families::{Family, Link};
pub use glm::{FitOptions, Glm, GlmResults, Scale};
