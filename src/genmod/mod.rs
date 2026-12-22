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
//! * [`GlmResults::summary`], [`GlmResults::t_test`], [`GlmResults::f_test`] and
//!   [`GlmResults::wald_test`] (with `cov_p`, `invcov` and `df_constraints` in the
//!   `_with` variants).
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
//!
//! ```
//! use ferrometrics::genmod::{Family, Glm};
//! use ferrometrics::tools::add_constant;
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit()
//! let x = DMatrix::from_fn(10, 1, |i, _| 0.2 * (i + 1) as f64);
//! let y = DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
//! let res = Glm::new(y, add_constant(&x), Family::Binomial)?.fit()?;
//! assert!((res.params[1] - 2.639_300_957_5).abs() < 1e-7);
//! assert!((res.deviance - 9.802_731_353_6).abs() < 1e-7);
//! println!("{}", res.summary());
//! # Ok(())
//! # }
//! ```

mod cov;
pub mod families;
pub mod glm;
mod summary;

pub use cov::{CovType, HacKernel};
pub use families::{Family, Link};
pub use glm::{FitOptions, Glm, GlmResults, PseudoRSquared, Scale};
