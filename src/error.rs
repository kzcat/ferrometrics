//! The crate-wide error type.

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
    #[error("did not converge after {iterations} iterations")]
    ConvergenceFailure {
        /// Iterations performed.
        iterations: usize,
    },
}

/// `Result` with the crate's [`Error`](enum@Error).
pub type Result<T> = std::result::Result<T, Error>;
