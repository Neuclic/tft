//! Error types for `tft-macro-env`.

use std::fmt;
use tft_compiler::CompileError;
use tft_schema::{LoadError, ValidationError};
use tft_sim_core::SimError;
use thiserror::Error;

/// Top-level error type returned by `tft-macro-env` setup, compilation, and execution APIs.
#[derive(Debug, Error)]
pub enum MacroEnvError {
    #[error("failed to load season data pack: {0}")]
    Load(#[from] LoadError),

    #[error("data pack validation failed: {}", format_validation_errors(.0))]
    DataPackValidation(Vec<ValidationError>),

    #[error("macro_rules.json is required in the season data pack")]
    MissingMacroRules,

    #[error("combat compilation failed: {0}")]
    Compile(#[from] CompileError),

    #[error("combat simulation failed: {0}")]
    Sim(#[from] SimError),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid action for seat {seat}: {reason}")]
    InvalidAction { seat: usize, reason: String },

    #[error("JSON serialization/deserialization failed: {0}")]
    Json(#[from] serde_json::Error),
}

fn format_validation_errors(errs: &[ValidationError]) -> String {
    struct Joined<'a>(&'a [ValidationError]);
    impl fmt::Display for Joined<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            for (idx, err) in self.0.iter().enumerate() {
                if idx > 0 {
                    f.write_str("; ")?;
                }
                write!(f, "{err}")?;
            }
            Ok(())
        }
    }
    Joined(errs).to_string()
}
