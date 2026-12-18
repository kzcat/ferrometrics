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
//!
//! Input validation: nothing here panics on invalid input, and a successful fit
//! never holds a non-finite coefficient, covariance or scale that bad input
//! caused. [`Glm::new`], [`Glm::link`], [`Glm::offset`], [`Glm::exposure`] and the
//! weight setters return an error for non-finite or out-of-domain values (a
//! non-finite `Power` exponent or negative binomial `alpha`, a non-positive
//! exposure, a negative weight, ...), and [`Glm::fit_with`] for a fixed scale that
//! is not positive, an estimated scale that is zero or not finite, weights that sum
//! to zero and a non-finite log-likelihood (the Tweedie cases that statsmodels
//! documents excepted). Where statsmodels returns NaN or infinity instead, the
//! difference is documented on [`Glm::fit_with`], [`CovType`] and [`GlmResults`].

mod cov;
pub mod families;
pub mod glm;
mod summary;

pub use cov::{CovType, HacKernel};
pub use families::{Family, Link};
pub use glm::{FitOptions, Glm, GlmResults, Scale};
