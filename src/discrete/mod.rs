//! Discrete choice models (`statsmodels.discrete`).
//!
//! [`Logit`] and [`Probit`] are fitted by Newton-Raphson maximum likelihood and
//! mirror `sm.Logit(y, X).fit()` / `sm.Probit(y, X).fit()` with default options.
//!
//! The response must lie in `[0, 1]` (normally 0/1; only [`Logit`] accepts fractional
//! values, as in statsmodels) and `x` needs an explicit
//! intercept column ([`crate::tools::add_constant`]). Fitting can succeed without a
//! usable estimate when the classes are perfectly separated; check
//! [`BinaryResults::perfect_separation`] and [`BinaryResults::converged`].
//!
//! The results have [`BinaryResults::t_test`], [`BinaryResults::f_test`] and
//! [`BinaryResults::wald_test`] for linear restrictions on the parameters, in the matrix
//! form of statsmodels. Like statsmodels they use the normal and chi-squared
//! distributions by default.
//!
//! [`BinaryResults::get_margeff`] gives the marginal effects with their delta-method
//! standard errors ([`margins`]), like statsmodels' `get_margeff`.
//!
//! ```
//! use ferrometrics::discrete::{Logit, Probit};
//! use ferrometrics::tools::add_constant;
//! use nalgebra::{DMatrix, DVector};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python:
//! //   sm.Logit(y, sm.add_constant(x)).fit()
//! //   sm.Probit(y, sm.add_constant(x)).fit()
//! let x = DMatrix::from_fn(12, 1, |i, _| (i + 1) as f64);
//! let y = DVector::from_vec(vec![
//!     0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
//! ]);
//! let logit = Logit::new(y.clone(), add_constant(&x))?.fit()?;
//! let probit = Probit::new(y, add_constant(&x))?.fit()?;
//! assert!((logit.params[0] - -3.851_636_886_9).abs() < 1e-7);
//! assert!((probit.params[0] - -2.305_969_460_2).abs() < 1e-7);
//! # Ok(())
//! # }
//! ```

pub mod binary;
pub mod margins;

pub use binary::{BinaryResults, Logit, Probit};
pub use margins::{AtExog, DiscreteMargins, MargeffAt, MargeffMethod, MargeffOptions, MargeffRow};
