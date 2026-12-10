//! 1v1 combat matchup snapshot schema (`matchup.json`) and `SimConfig` override switches.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_schema_version() -> u32 {
    1
}

fn default_stage() -> u8 {
    4
}

fn default_true() -> bool {
    true
}

/// Schema mirror of `tft-sim-core::StatAmpScope`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StatAmpScopeDef {
    BonusOnly,
    TotalIncludingBase,
}

/// Schema mirror of `tft-sim-core::RangeMetric`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RangeMetricDef {
    EuclideanCircle,
    HexSteps,
}

/// Schema mirror of `tft-sim-core::VulnerabilityMode`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VulnerabilityModeDef {
    IndependentMultiplier,
    AdditiveWithDmgAmp,
}

/// Schema mirror of `tft-sim-core::ManaOnAttackTiming`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ManaOnAttackTimingDef {
    OnAttackFire,
    OnAttackHit,
}

/// Optional per-flag overrides for `tft-sim-core::DamageFlags`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DamageFlagsOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spell_true_dmg_takes_amp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_proc_takes_amp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shred_applies_on_triggering_hit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mana_lock_ticks_while_stunned: Option<bool>,
}

/// Optional overrides for `tft-sim-core::SimConfig` (including PLAN_v3.0 §10 G5 calibration switches).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimConfigOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overtime_start_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_timeout_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_move_sec_per_hex: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_crit_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_as_cap: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grievous_wounds_ratio: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tank_pre_mit_mana: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tank_post_mit_mana: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_tank_pre_mit_mana: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_tank_post_mit_mana: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_mana_gain_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_damage_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_spell_damage_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_shield_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_heal_mult: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_spell_cast_lock_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_target_in_range_for_spell: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_team_power_sigma: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_unit_power_sigma: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_mana_banking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stat_amp_scope: Option<StatAmpScopeDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_metric: Option<RangeMetricDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vuln_mode: Option<VulnerabilityModeDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_takes_vulnerable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hitbox_tile_switch_progress: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_aa_on_as_change: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cast_interrupts_windup: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mana_on_attack_timing: Option<ManaOnAttackTimingDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damage_flags: Option<DamageFlagsOverrides>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_causal_depth: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_events_per_tick: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_mode: Option<bool>,
}

/// Single unit placement on a team's board.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitPlacement {
    pub champion_id: String,
    pub star: u8,
    pub row: u8,
    pub col: u8,
    #[serde(default)]
    pub items: Vec<String>,
    #[serde(default)]
    pub permanent_stacks: u16,
    /// When `true`, `(row, col)` is in player-local `4x7` coordinates (`row in 0..4`, `0` = frontline);
    /// `SeasonCompiler` mirrors Red into global rows `0..4` and places Blue on rows `4..8`.
    /// When `false`, `(row, col)` is directly in global `8x7` board coordinates.
    #[serde(default = "default_true")]
    pub is_player_local_coords: bool,
    /// Optional per-unit extra traits for this matchup (e.g., Set 19 match-level `DA_Collab19`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_traits: Vec<String>,
}

/// Team augments and unit placements for one side of a 1v1 matchup.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamSetup {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_name: Option<String>,
    #[serde(default)]
    pub augments: Vec<String>,
    #[serde(default)]
    pub units: Vec<UnitPlacement>,
    /// Optional team-level flat trait count bonuses (e.g., from trait dummies, crowns, or portals).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_trait_counts: BTreeMap<String, u8>,
}

/// Root schema for a 1v1 combat matchup file (`matchup.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchupFile {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub patch: String,
    pub seed: u64,
    #[serde(default = "default_stage")]
    pub stage: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim_config_overrides: Option<SimConfigOverrides>,
    /// Optional match-level trait assignments (`trait_id -> [champion_id, ...]`, e.g., `DA_Collab19`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub match_trait_grants: BTreeMap<String, Vec<String>>,
    pub blue: TeamSetup,
    pub red: TeamSetup,
}
