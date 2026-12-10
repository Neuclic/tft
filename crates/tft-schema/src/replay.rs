//! Canonical frame-by-frame replay JSON contract shared by `tft-schema`, `tft-compiler`, and `tools/web-replay`.

use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    1
}

/// Hex board dimensions embedded in replay files.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardDims {
    pub rows: u8,
    pub cols: u8,
}

impl Default for BoardDims {
    fn default() -> Self {
        Self { rows: 8, cols: 7 }
    }
}

/// Static per-unit metadata emitted once at the top of a `ReplayRecording`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayUnitMeta {
    pub unit_id: u16,
    pub uid: u64,
    pub team: String,
    pub champion_id: String,
    pub name: String,
    pub star: u8,
    pub role: String,
    #[serde(default)]
    pub traits: Vec<String>,
    #[serde(default)]
    pub items: Vec<String>,
    pub max_mana: f32,
    pub range_hex: u8,
}

/// Active individual shield slice sorted by shortest remaining duration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayShieldSlice {
    pub amount: f32,
    pub remaining_sec: f32,
}

/// Snapshot of a unit's 6-layer computed combat stats for a replay frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayUnitStats {
    pub ad: f32,
    pub ap: f32,
    pub armor: f32,
    pub mr: f32,
    #[serde(rename = "as")]
    pub as_: f32,
    pub crit_rate: f32,
    pub crit_mult: f32,
    pub dmg_amp: f32,
    pub omnivamp: f32,
    pub heal_shield_power: f32,
}

/// Per-unit dynamic state captured at a single simulation tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayUnitFrame {
    pub id: u16,
    pub alive: bool,
    pub pending_death: bool,
    pub reserved_tile: u8,
    pub hitbox_tile: u8,
    pub pos_x: f32,
    pub pos_y: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub shield_total: f32,
    #[serde(default)]
    pub shields: Vec<ReplayShieldSlice>,
    pub mana: f32,
    pub max_mana: f32,
    pub banked_mana: f32,
    pub mana_lock_timer: f32,
    pub cc_timer: f32,
    pub untargetable: String,
    pub target: Option<u16>,
    pub aa_phase: String,
    pub casting: bool,
    pub burning: bool,
    pub grievous_wounds: bool,
    pub stats: ReplayUnitStats,
    pub damage_dealt: f32,
    #[serde(default)]
    pub phy_dmg_dealt: f32,
    #[serde(default)]
    pub mag_dmg_dealt: f32,
    #[serde(default)]
    pub true_dmg_dealt: f32,
    #[serde(default)]
    pub damage_blocked: f32,
    pub damage_taken: f32,
    pub healing_done: f32,
    pub shielding_done: f32,
    #[serde(default)]
    pub shield_absorbed_done: f32,
    #[serde(default)]
    pub shield_absorbed_taken: f32,
    #[serde(default)]
    pub spell_cast_count: u16,
    pub kills: u16,
}

/// In-flight projectile visualization snapshot for a replay frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayProjectileFrame {
    pub id: u32,
    pub attacker_team: String,
    pub pos_x: f32,
    pub pos_y: f32,
    pub target_x: f32,
    pub target_y: f32,
    pub damage_type: String,
    pub homing: bool,
}

/// Ground zone visualization snapshot for a replay frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayZoneFrame {
    pub id: u32,
    pub team: String,
    pub center_x: f32,
    pub center_y: f32,
    pub radius_hex: f32,
    pub remaining_sec: f32,
    pub damage_type: String,
    pub is_friendly: bool,
}

/// Complete board snapshot at a single replay tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub tick: u32,
    pub time_sec: f32,
    pub overtime_stacks: u16,
    #[serde(default)]
    pub units: Vec<ReplayUnitFrame>,
    #[serde(default)]
    pub projectiles: Vec<ReplayProjectileFrame>,
    #[serde(default)]
    pub zones: Vec<ReplayZoneFrame>,
}

/// Causal trace event record matching `tft-sim-core::TraceEntry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayTraceEvent {
    pub tick: u32,
    pub time_sec: f32,
    pub depth: u8,
    pub kind: String,
    pub source: Option<u16>,
    pub target: Option<u16>,
    pub amount: f32,
}

/// Final combat summary embedded in a `ReplayRecording`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayOutcome {
    pub winner: String,
    pub duration_sec: f32,
    pub surviving_non_summon_count: [u8; 2],
    pub outcome_hash: String,
}

/// Complete dual-track compatible replay artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayRecording {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub track_label: String,
    pub patch: String,
    pub seed: u64,
    pub stage: u8,
    pub dt: f32,
    #[serde(default)]
    pub board: BoardDims,
    #[serde(default)]
    pub units_meta: Vec<ReplayUnitMeta>,
    #[serde(default)]
    pub frames: Vec<ReplayFrame>,
    #[serde(default)]
    pub events: Vec<ReplayTraceEvent>,
    pub outcome: ReplayOutcome,
}
