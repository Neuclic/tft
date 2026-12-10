//! Configuration, G2 Contract v1 constants, and error types for `tft-nn`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Locked G2 Contract v1 version number.
pub const CONTRACT_VERSION: u32 = 1;
/// Number of structured entity tokens per observation (`[75, 32]`).
pub const NUM_TOKENS: usize = 75;
/// Feature width per entity token.
pub const TOKEN_DIM: usize = 32;
/// Flattened observation length (`75 * 32 = 2400`).
pub const OBS_FLAT_LEN: usize = NUM_TOKENS * TOKEN_DIM;
/// Number of top-level parameterized action types (`0..10`).
pub const NUM_ACTION_TYPES: usize = 10;
/// Flattened legal action mask length (`2040`).
pub const ACTION_MASK_LEN: usize = 2040;

/// Unified unit slots (`0..28` Blue board hexes, `28..37` bench slots).
pub const BLUE_BOARD_SLOTS: usize = 28;
pub const BENCH_SLOTS: usize = 9;
pub const UNIT_SLOTS: usize = BLUE_BOARD_SLOTS + BENCH_SLOTS;
pub const SHOP_SLOTS: usize = 5;
pub const MODAL_SLOTS: usize = 4;
pub const ITEM_SLOTS: usize = 15;
pub const ORB_SLOTS: usize = 8;

/// Token slice boundaries matching G2 Contract v1 (`tft-macro-env/src/public_view.rs`).
pub const TOK_GLOBAL: usize = 0;
pub const TOK_BOARD_START: usize = 1;
pub const TOK_BOARD_END: usize = 13; // 1..13 (12 slots)
pub const TOK_BENCH_START: usize = 13;
pub const TOK_BENCH_END: usize = 22; // 13..22 (9 slots)
pub const TOK_SHOP_START: usize = 22;
pub const TOK_SHOP_END: usize = 27; // 22..27 (5 slots)
pub const TOK_MODAL_START: usize = 27;
pub const TOK_MODAL_END: usize = 31; // 27..31 (4 slots)
pub const TOK_ITEM_START: usize = 31;
pub const TOK_ITEM_END: usize = 46; // 31..46 (15 slots)
pub const TOK_ORB_START: usize = 54;
pub const TOK_ORB_END: usize = 62; // 54..62 (8 slots)

/// Flat 2040-byte legal action mask offsets matching `tft-macro-env/src/vocab.rs`.
pub const MASK_ACTION_TYPE_OFFSET: usize = 0; // [0..10]
pub const MASK_BUY_SHOP_OFFSET: usize = 10; // [10..15]
pub const MASK_PICK_MODAL_OFFSET: usize = 15; // [15..19]
pub const MASK_SELL_SLOT_OFFSET: usize = 19; // [19..56]
pub const MASK_MOVE_SRC_OFFSET: usize = 56; // [56..93]
pub const MASK_MOVE_DST_OFFSET: usize = 93; // [93..1462] (37 * 37)
pub const MASK_ITEM_SRC_OFFSET: usize = 1462; // [1462..1477]
pub const MASK_ITEM_DST_OFFSET: usize = 1477; // [1477..2032] (15 * 37)
pub const MASK_COLLECT_ORB_OFFSET: usize = 2032; // [2032..2040]

/// Continuous stat feature column range in `[75, 32]` used for CardsFormer patch stat scaling.
pub const STAT_FEATURE_COL_START: usize = 11;
pub const STAT_FEATURE_COL_END: usize = 27;

/// Negative sentinel logit for masked-out illegal actions.
pub const ILLEGAL_LOGIT: f32 = -1.0e9;

/// Errors returned by `tft-nn` operations.
#[derive(Debug, Error)]
pub enum NnError {
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    #[error("invalid input shape: {0}")]
    InvalidShape(String),
    #[error("invalid action tuple: {0}")]
    InvalidAction(String),
    #[error("checkpoint I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("checkpoint JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("checkpoint validation error: {0}")]
    InvalidCheckpoint(String),
}

/// Architecture, optimizer, and G2 contract configuration for `EntityTransformer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityTransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ffn_dim: usize,
    pub seed: u64,
    pub lr: f32,
    pub weight_decay: f32,
    #[serde(default)]
    pub vocab_hash: String,
    #[serde(default = "default_patch")]
    pub patch: String,
    #[serde(default = "default_contract_version")]
    pub contract_version: u32,
}

fn default_patch() -> String {
    "19.1b".to_string()
}

fn default_contract_version() -> u32 {
    CONTRACT_VERSION
}

impl Default for EntityTransformerConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            ffn_dim: 128,
            seed: 2026,
            lr: 3e-4,
            weight_decay: 1e-4,
            vocab_hash: String::new(),
            patch: default_patch(),
            contract_version: CONTRACT_VERSION,
        }
    }
}

impl EntityTransformerConfig {
    pub fn validate(&self) -> Result<(), NnError> {
        if self.d_model == 0 {
            return Err(NnError::InvalidConfig("d_model must be > 0".into()));
        }
        if self.n_heads == 0 {
            return Err(NnError::InvalidConfig("n_heads must be > 0".into()));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(NnError::InvalidConfig(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if self.n_layers == 0 {
            return Err(NnError::InvalidConfig("n_layers must be >= 1".into()));
        }
        if self.ffn_dim == 0 {
            return Err(NnError::InvalidConfig("ffn_dim must be > 0".into()));
        }
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(NnError::InvalidConfig(format!(
                "lr must be finite and >= 0, got {}",
                self.lr
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(NnError::InvalidConfig(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if self.contract_version != CONTRACT_VERSION {
            return Err(NnError::InvalidConfig(format!(
                "unsupported contract_version {}, expected {}",
                self.contract_version, CONTRACT_VERSION
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}
