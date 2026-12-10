//! Season manifest schema (`manifest.json`) matching PLAN_v3.0 §5.1.

use crate::item::StatModifierDef;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_base_move_sec_per_hex() -> f32 {
    0.45
}

fn default_overtime_start_sec() -> f32 {
    30.0
}

fn default_hard_draw_sec() -> f32 {
    45.0
}

fn default_overtime_per_sec() -> f32 {
    0.10
}

fn default_cut_cap() -> f32 {
    0.70
}

fn default_overtime_move_speed_bonus() -> f32 {
    0.50
}

fn default_target_priority() -> u8 {
    2
}

/// Champion role key matching `tft-sim-core::Role` and `manifest.json` role table keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RoleKey {
    Tank,
    Fighter,
    Assassin,
    Marksman,
    Caster,
    Specialist,
}

impl RoleKey {
    /// All 6 canonical TFT combat roles.
    pub const ALL: [RoleKey; 6] = [
        RoleKey::Tank,
        RoleKey::Fighter,
        RoleKey::Assassin,
        RoleKey::Marksman,
        RoleKey::Caster,
        RoleKey::Specialist,
    ];
}

/// Board geometry and base movement timing in `manifest.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardConfig {
    pub rows: u8,
    pub cols: u8,
    #[serde(default = "default_base_move_sec_per_hex")]
    pub base_move_sec_per_hex: f32,
}

/// Progressive overtime rules (Patch 13.22+) and hard-draw safety timeout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OvertimeConfig {
    #[serde(default = "default_overtime_start_sec")]
    pub start_sec: f32,
    #[serde(default = "default_hard_draw_sec")]
    pub hard_draw_sec: f32,
    #[serde(default = "default_overtime_per_sec")]
    pub per_sec_dmg_amp: f32,
    #[serde(default = "default_overtime_per_sec")]
    pub per_sec_as_pct: f32,
    #[serde(default = "default_overtime_per_sec")]
    pub per_sec_heal_shield_cut: f32,
    #[serde(default = "default_overtime_per_sec")]
    pub per_sec_cc_cut: f32,
    #[serde(default = "default_cut_cap")]
    pub cut_cap: f32,
    #[serde(default = "default_overtime_move_speed_bonus")]
    pub move_speed_bonus: f32,
}

impl Default for OvertimeConfig {
    fn default() -> Self {
        Self {
            start_sec: default_overtime_start_sec(),
            hard_draw_sec: default_hard_draw_sec(),
            per_sec_dmg_amp: default_overtime_per_sec(),
            per_sec_as_pct: default_overtime_per_sec(),
            per_sec_heal_shield_cut: default_overtime_per_sec(),
            per_sec_cc_cut: default_overtime_per_sec(),
            cut_cap: default_cut_cap(),
            move_speed_bonus: default_overtime_move_speed_bonus(),
        }
    }
}

/// Data-driven per-role mana generation, targeting weight, and seasonal passives.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoleConfig {
    #[serde(default)]
    pub mana_on_attack: f32,
    #[serde(default)]
    pub mana_per_sec: f32,
    #[serde(default)]
    pub pre_mit_mana: f32,
    #[serde(default)]
    pub post_mit_mana: f32,
    #[serde(default = "default_target_priority")]
    pub target_priority: u8,
    /// Optional stage-indexed bonus attack speed (e.g., Patch 15.4 Fighter scaling).
    #[serde(default)]
    pub stage_scaling_as: BTreeMap<u8, f32>,
    /// Optional damage reduction against non-current-target enemies (e.g., Patch 16.1 Assassin 0.15).
    #[serde(default)]
    pub non_target_damage_reduction: Option<f32>,
    /// Additional combat-start stat buffs granted to units of this role.
    #[serde(default)]
    pub combat_start_buffs: Vec<StatModifierDef>,
}

/// Root manifest file (`manifest.json`) for a season/patch data pack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub set_id: String,
    pub patch: String,
    pub board: BoardConfig,
    #[serde(default)]
    pub overtime: OvertimeConfig,
    pub roles: BTreeMap<RoleKey, RoleConfig>,
}
