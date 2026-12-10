use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A caller asked for something the data model forbids (illegal change, bad schema, ...).
    #[error("{0}")]
    Invalid(String),
    #[error("LLM request failed: {0}")]
    Llm(String),
    #[error("LLM naming failed: {0}")]
    Naming(String),
    #[error("Narrative generation failed: {0}")]
    Narrative(String),
    #[error("Evaluation generation failed: {0}")]
    EvalGen(String),
    #[error("already exists: {}", .0.display())]
    Exists(PathBuf),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error(transparent)]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error(transparent)]
    ThreadPool(#[from] rayon::ThreadPoolBuildError),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Shorthand for an [`Error::Invalid`] result.
pub fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(message.into()))
}
