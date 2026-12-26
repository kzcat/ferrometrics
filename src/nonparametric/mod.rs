//! Nonparametric methods (`statsmodels.nonparametric`).
//!
//! * [`lowess`]: locally weighted scatterplot smoothing
//!   (`statsmodels.nonparametric.smoothers_lowess.lowess`), with the robustifying iterations,
//!   `delta` skipping and evaluation at given points (`xvals`).
//!
//! Series are passed as `&[f64]`. The keywords of statsmodels (`frac`, `it`, `delta`, `xvals`,
//! `is_sorted`, `missing`, `return_sorted`) are the fields of [`LowessOptions`].
//!
//! ```
//! use ferrometrics::nonparametric::{LowessOptions, lowess};
//!
//! # fn main() -> ferrometrics::Result<()> {
//! // Python: lowess(y, x, frac=0.5)
//! let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
//! let y = [1.2, 1.9, 3.2, 3.9, 5.3, 5.8, 7.1, 8.2];
//! let fit = lowess(&y, &x, &LowessOptions::new().frac(0.5))?;
//! assert_eq!(fit.fitted.len(), 8);
//! # Ok(())
//! # }
//! ```

mod smoothers_lowess;

pub use smoothers_lowess::{LowessOptions, LowessResult, Missing, lowess};
