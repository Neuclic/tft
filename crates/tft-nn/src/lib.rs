#![forbid(unsafe_code)]

//! Deterministic IEEE-754 `f32` Stat-Conditioned Entity Transformer (`tft-nn`, PLAN_v3.0 §7).
//!
//! Matches G2 Contract v1 (`[75, 32]` observation input, `[2040]` legal action mask):
//! - Input projection `32 -> d_model` + learned slot embeddings `[75, d_model]`
//! - `L` Pre-LayerNorm Multi-Head Self-Attention + GELU FFN blocks
//! - Two-step Autoregressive Parameterized Pointer Action Head (§7.2) with strict legal masking
//! - Critic Value head `V(s)` and auxiliary winrate sigmoid head
//! - Exact analytic backpropagation, decoupled AdamW optimizer, global gradient-norm clipping,
//!   and Rayon-parallel deterministic batch execution
//! - Versioned JSON checkpoints & CardsFormer cross-patch `hot_migrate_patch`

pub mod checkpoint;
pub mod config;
pub mod model;
pub mod optim;

pub use checkpoint::{CheckpointPayload, WeightsExportPayload, CHECKPOINT_FORMAT_VERSION};
pub use config::{
    EntityTransformerConfig, NnError, ACTION_MASK_LEN, BENCH_SLOTS, BLUE_BOARD_SLOTS,
    CONTRACT_VERSION, ILLEGAL_LOGIT, ITEM_SLOTS, MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET, MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET, MODAL_SLOTS,
    NUM_ACTION_TYPES, NUM_TOKENS, OBS_FLAT_LEN, ORB_SLOTS, SHOP_SLOTS, TOKEN_DIM, UNIT_SLOTS,
};
pub use model::{
    BcStepMetrics, EntityTransformer, EvaluateActionsOutput, ParamLayout, PatchMigrationReport,
    PpoStepMetrics, SelectActionBatchOutput, SelectActionOutput,
};
pub use optim::{AdamWState, SplitMix64};
