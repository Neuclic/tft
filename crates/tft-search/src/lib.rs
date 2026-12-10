#![forbid(unsafe_code)]

//! Real-time Common Random Numbers (CRN) online positioning & flexible item-assignment solver
//! for the final 5 seconds of prep (`tft-search`, PLAN_v3.0 §2, §7.4, §8.1, §11 M4).
//!
//! # Architecture
//! - [`candidates`]: Classifies units from `SeasonDataPack` and generates 40..=80 strictly legal,
//!   canonically deduplicated Blue-half tactical layouts (mirror, carry cornering, diagonal,
//!   solo-tank/spread/staggered/clump frontline, anti-assassin pocket/bait/reverse clump,
//!   column-shift evasion, and flexible unequipped item assignment combos).
//! - [`evaluator`]: Runs Rayon-parallel CRN evaluations on persistent thread-local zero-alloc
//!   `Box<CombatSnapshot>` scratch buffers with bit-exact Blue tile relocation and exact stage
//!   player damage from `macro_rules.stage_player_damage`.
//! - [`planner`]: Decomposes any Blue-half board transition (including identical-unit equivalence
//!   classes and post-swap item equips) into the provably minimum number of `BoardMoveInstruction`s
//!   via cycle decomposition and self-verifies the resulting board.
//! - [`solver`]: Exposes [`PositioningSolver`] supporting `ExpectedValue`, `MinimaxRegret`, and
//!   `RiskMode::Auto` (low-HP survival protection) with graceful `time_budget_ms` enforcement.

pub mod candidates;
pub mod error;
pub mod evaluator;
pub mod planner;
pub mod solver;
pub mod types;

pub use candidates::{generate_candidates, CandidatePlan, CandidateSet};
pub use error::SearchError;
pub use evaluator::{combat_hp_delta_and_loss, crn_seed, stage_base_damage};
pub use planner::{
    apply_action_plan, blue_tile_to_local, count_minimum_swaps, local_to_blue_tile,
    plan_board_actions, plan_minimum_swaps, resolve_blue_tile, team_tile_signature_map,
    verify_action_plan, UnitSignature, BLUE_TILE_COUNT, BLUE_TILE_END, BLUE_TILE_START,
};
pub use solver::{resolve_risk_mode, PositioningSolver};
pub use types::{
    BoardMoveInstruction, CandidateRanking, EquipItemInstruction, EquippedCandidateItem,
    OpponentCandidate, OpponentEvaluation, RiskMode, SearchConfig, SearchRequest, SearchResult,
};
