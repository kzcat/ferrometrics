//! Generalized linear models (`statsmodels.genmod`).
//!
//! [`Glm`] is fitted by iteratively reweighted least squares and mirrors
//! `statsmodels.api.GLM(...).fit()` with default options. The exponential
//! families and link functions live in [`families`].

pub mod families;
pub mod glm;

pub use families::{Family, Link};
pub use glm::{Glm, GlmResults};
