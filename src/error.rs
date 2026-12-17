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
}

pub type Result<T> = std::result::Result<T, Error>;
