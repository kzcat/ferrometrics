use thiserror::Error;

/// Errors returned by model fitting.
#[derive(Debug, Error, PartialEq)]
pub enum Error {
    #[error("dimension mismatch: y has {y} rows but X has {x} rows")]
    DimensionMismatch { y: usize, x: usize },
    #[error("not enough observations: nobs={nobs}, rank={rank}")]
    InsufficientObservations { nobs: usize, rank: usize },
    #[error("input contains NaN or infinite values")]
    NonFinite,
    #[error("linear algebra failure: {0}")]
    LinAlg(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A formula could not be parsed or evaluated against the data.
    #[error("formula error: {0}")]
    Formula(String),
    #[error("did not converge after {iterations} iterations")]
    ConvergenceFailure { iterations: usize },
}

pub type Result<T> = std::result::Result<T, Error>;
