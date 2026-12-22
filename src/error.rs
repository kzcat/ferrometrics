//! The crate-wide error type.
//!
//! Invalid input never panics; it returns one of the variants of [`Error`](enum@Error):
//!
//! ```
//! use ferrometrics::Error;
//! use ferrometrics::stats::stattools::durbin_watson;
//! use nalgebra::DVector;
//!
//! // Python: durbin_watson(np.array([1.0])) returns nan or fails; here it is an `Err`.
//! match durbin_watson(&DVector::from_vec(vec![1.0])) {
//!     Err(Error::InvalidInput(msg)) => assert!(msg.contains("at least 2")),
//!     other => panic!("unexpected result: {other:?}"),
//! }
//!
//! // `Error` implements `std::error::Error`, so it works with `Box<dyn Error>`
//! // and with libraries such as `anyhow`.
//! fn run() -> Result<f64, Box<dyn std::error::Error>> {
//!     Ok(durbin_watson(&DVector::from_vec(vec![1.0, 2.0, 1.5]))?)
//! }
//! assert!(run().is_ok());
//! ```

use thiserror::Error;

/// Errors returned by model construction, fitting and statistical tests.
///
/// New variants may be added in minor releases.
#[derive(Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// `y` and the design matrix have different numbers of rows.
    #[error("dimension mismatch: y has {y} rows but X has {x} rows")]
    DimensionMismatch {
        /// Rows of the response.
        y: usize,
        /// Rows of the design matrix.
        x: usize,
    },
    /// Too few observations for the number of estimated parameters.
    #[error("not enough observations: nobs={nobs}, rank={rank}")]
    InsufficientObservations {
        /// Number of usable observations.
        nobs: usize,
        /// Rank of the design (or number of parameters).
        rank: usize,
    },
    /// The data contain NaN or infinite values.
    #[error("input contains NaN or infinite values")]
    NonFinite,
    /// A matrix decomposition or distribution could not be computed.
    #[error("linear algebra failure: {0}")]
    LinAlg(String),
    /// An argument is outside its valid domain.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A formula could not be parsed or evaluated against the data.
    #[error("formula error: {0}")]
    Formula(String),
    /// An iterative estimator stopped before converging.
    ///
    /// [`Glm`](crate::genmod::Glm), [`Logit`](crate::discrete::Logit),
    /// [`Probit`](crate::discrete::Probit) and the time series models do not return it: they
    /// return `Ok` and report the outcome in the `converged` field of the results, as statsmodels
    /// does with a warning. The only source is a defensive check in the two-stage methods
    /// (`FdrTsbh`, `FdrTsbky`) of [`multipletests`](crate::stats::multitest::multipletests) that
    /// the number of rejections does not fall between stages (a `RuntimeError` in statsmodels).
    /// It cannot fail: the level of a stage does not fall and the rejections grow with it.
    #[error("did not converge after {iterations} iterations")]
    ConvergenceFailure {
        /// Iterations performed.
        iterations: usize,
    },
}

/// `Result` with the crate's [`Error`](enum@Error).
pub type Result<T> = std::result::Result<T, Error>;
