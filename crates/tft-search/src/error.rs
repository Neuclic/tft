//! Error types for the `tft-search` real-time CRN positioning & item-assignment solver.

use tft_compiler::CompileError;
use tft_sim_core::SimError;
use thiserror::Error;

/// Failure returned when validating inputs, planning board swaps, compiling candidates,
/// or running parallel combat evaluations.
#[derive(Debug, Error)]
pub enum SearchError {
    #[error("invalid search request: {0}")]
    InvalidRequest(String),

    #[error("unknown champion `{0}` in search request")]
    UnknownChampion(String),

    #[error("unknown item `{0}` in search request")]
    UnknownItem(String),

    #[error("board tile out of Blue half bounds (expected local 0..4 x 0..7 or global 4..8 x 0..7): ({row}, {col})")]
    InvalidBlueTile { row: u8, col: u8 },

    #[error("duplicate tile placement on board at global tile {tile_id}")]
    DuplicateTile { tile_id: u8 },

    #[error("action plan mismatch: {0}")]
    PlanVerificationFailed(String),

    #[error("matchup compilation error: {0}")]
    Compile(#[from] CompileError),

    #[error("combat simulation error: {0}")]
    Simulation(#[from] SimError),
}
