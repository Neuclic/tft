//! Strongly-typed Serde data contracts for `tft-search` (`tft-py` & `TFTBench` compatible).

use serde::{Deserialize, Serialize};
use tft_schema::{SimConfigOverrides, TeamSetup};

fn default_opponent_weight() -> f32 {
    1.0
}

fn default_seeds_per_opponent() -> usize {
    32
}

fn default_max_candidates() -> usize {
    64
}

fn default_time_budget_ms() -> u64 {
    200
}

fn default_low_hp_threshold() -> u8 {
    30
}

fn default_base_seed() -> u64 {
    19_001
}

/// An unequipped flexible item on the player's item bench available for last-5-second assignment.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EquippedCandidateItem {
    /// Inventory slot index (`0..15`) on the player's item bench (echoed in `EquipItemInstruction`).
    pub item_slot: usize,
    /// Canonical item ID from `items.json` (e.g. `"TFT_Item_RabadonsDeathcap"`).
    pub item_id: String,
}

/// A potential next-round opponent from the matchmaking exclusion pool (`candidate_opponents_mask`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpponentCandidate {
    /// Lobby seat index (`0..8`) of the scouted opponent.
    pub seat_idx: u8,
    /// Prior probability / importance weight (normalized internally across all opponents).
    #[serde(default = "default_opponent_weight")]
    pub weight: f32,
    /// Scouted board & augments of this opponent.
    pub team: TeamSetup,
}

/// Objective selection mode balancing expected value against low-HP tail-risk survival.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiskMode {
    /// Automatically uses `MinimaxRegret` when `player_hp <= low_hp_threshold`,
    /// otherwise `ExpectedValue`.
    #[default]
    Auto,
    /// Maximizes weighted expected score `sum_o w_o * (win_rate * 20.0 + expected_hp_delta)`.
    ExpectedValue,
    /// Minimizes worst-case regret `max_o (oracle_best_o - score_c_o)` and heavily penalizes
    /// lethal / worst-case HP losses (`worst_case_loss_hp >= player_hp`).
    MinimaxRegret,
}

/// Runtime parameters controlling candidate budget, CRN sample count, latency cap, and risk mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Number of Common Random Number (CRN) combat seeds evaluated per opponent (default `32`).
    #[serde(default = "default_seeds_per_opponent")]
    pub seeds_per_opponent: usize,
    /// Maximum number of deduplicated candidates to generate & evaluate (default `64`, e.g. `40..=80`).
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    /// Soft wall-clock deadline in milliseconds (default `200`).
    /// The solver always finishes at least the baseline + core template chunk before checking the deadline.
    #[serde(default = "default_time_budget_ms")]
    pub time_budget_ms: u64,
    /// Risk scoring mode (`Auto`, `ExpectedValue`, or `MinimaxRegret`).
    #[serde(default)]
    pub risk_mode: RiskMode,
    /// HP threshold at or below which `RiskMode::Auto` activates `MinimaxRegret` (default `30`).
    #[serde(default = "default_low_hp_threshold")]
    pub low_hp_threshold: u8,
    /// Base deterministic seed for the CRN schedule `base_seed.wrapping_add(o * 10_000 + k)`.
    #[serde(default = "default_base_seed")]
    pub base_seed: u64,
    /// Optional `SimConfig` calibration overrides forwarded to `SeasonCompiler`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim_config_overrides: Option<SimConfigOverrides>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            seeds_per_opponent: default_seeds_per_opponent(),
            max_candidates: default_max_candidates(),
            time_budget_ms: default_time_budget_ms(),
            risk_mode: RiskMode::Auto,
            low_hp_threshold: default_low_hp_threshold(),
            base_seed: default_base_seed(),
            sim_config_overrides: None,
        }
    }
}

/// Full input payload for a last-5-second real-time positioning & flexible item solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchRequest {
    /// Current game stage (e.g. `2..=7`), used for Fighter AS scaling and `stage_player_damage`.
    pub stage: u8,
    /// Player's current tactician HP (`1..=100`).
    pub player_hp: u8,
    /// Player's current board setup (Blue side; candidate 0 = unchanged baseline).
    pub blue_team: TeamSetup,
    /// Optional unequipped completed/radiant/artifact/emblem items on the item bench.
    #[serde(default)]
    pub unequipped_items: Vec<EquippedCandidateItem>,
    /// Next-round opponent candidates (`~1..=7`, typically 3 from the matchmaking exclusion pool).
    pub opponents: Vec<OpponentCandidate>,
    /// Solver hyperparameters & risk settings.
    #[serde(default)]
    pub config: SearchConfig,
}

/// A single atomic `MoveOrSwapUnit` drag operation on Blue's board half (`28..=55`).
///
/// `src_tile_id` is always occupied when executed; if `dst_tile_id` is occupied the two units swap,
/// otherwise the unit moves into the vacant `dst_tile_id`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BoardMoveInstruction {
    pub src_tile_id: u8,
    pub dst_tile_id: u8,
}

/// A single `ApplyItem` drag operation from item bench slot `item_slot` onto the unit standing
/// at Blue global tile `dst_tile_id` (`28..=55`) **after** all `move_instructions` have completed.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EquipItemInstruction {
    pub item_slot: usize,
    pub item_id: String,
    pub dst_tile_id: u8,
}

/// Per-opponent evaluation breakdown for the chosen winning candidate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpponentEvaluation {
    pub seat_idx: u8,
    pub weight: f32,
    pub win_rate: f32,
    pub draw_rate: f32,
    pub loss_rate: f32,
    pub expected_hp_delta: f32,
    pub expected_loss_hp: f32,
    pub worst_case_loss_hp: f32,
    pub lethal_rate: f32,
    pub score: f32,
    pub oracle_best_score: f32,
    pub regret: f32,
    pub combats_run: usize,
}

/// Summary score entry for one evaluated candidate (sorted best-first in `candidate_rankings`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateRanking {
    pub candidate_idx: usize,
    pub label: String,
    pub total_score: f32,
    pub expected_value_score: f32,
    pub win_rate: f32,
    pub expected_hp_delta: f32,
    pub worst_case_loss_hp: f32,
    pub minimax_regret: f32,
    pub swap_count: usize,
    pub equip_count: usize,
}

/// Complete solver output containing the optimal board, diagnostics, rankings,
/// and provably minimum-swap GUI execution instructions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub best_candidate_idx: usize,
    pub baseline_candidate_idx: usize,
    pub best_team: TeamSetup,
    pub best_score: f32,
    pub baseline_score: f32,
    pub score_gain: f32,
    pub best_win_rate: f32,
    pub baseline_win_rate: f32,
    pub best_expected_hp_delta: f32,
    pub worst_case_loss_hp: f32,
    pub minimax_regret: f32,
    pub active_risk_mode: RiskMode,
    pub candidates_generated: usize,
    pub candidates_evaluated: usize,
    pub total_combats_run: usize,
    pub elapsed_ms: f64,
    pub per_opponent_stats: Vec<OpponentEvaluation>,
    pub candidate_rankings: Vec<CandidateRanking>,
    pub move_instructions: Vec<BoardMoveInstruction>,
    pub equip_instructions: Vec<EquipItemInstruction>,
}
