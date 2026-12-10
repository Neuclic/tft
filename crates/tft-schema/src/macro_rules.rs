//! Macro economy, shared pool, shop odds, round timeline, and unlockable champion rules (`macro_rules.json`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_personal_pool_weight() -> f32 {
    1.0
}

/// Win/loss streak bonus gold bracket.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreakTier {
    pub min_streak: u8,
    #[serde(default)]
    pub max_streak: Option<u8>,
    pub bonus_gold: u8,
}

/// Classification of a round in the macro stage timeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoundKind {
    Carousel,
    Pve,
    Pvp,
    AugmentPvp,
    AugmentPve,
    Encounter,
}

/// Single entry in the season's stage-round schedule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoundTimelineEntry {
    pub stage_round: String,
    pub stage: u8,
    pub round: u8,
    pub kind: RoundKind,
    #[serde(default)]
    pub has_augment: bool,
    #[serde(default)]
    pub has_carousel: bool,
    #[serde(default)]
    pub notes: Option<String>,
}

/// Unlock condition and personal shop pool configuration for S19+ unlockable champions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnlockableChampionRule {
    pub champion_id: String,
    pub quest_id: String,
    #[serde(default)]
    pub quest_code: u16,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub min_stage: u8,
    pub target_count: u32,
    #[serde(default)]
    pub condition_type: String,
    #[serde(default = "default_personal_pool_weight")]
    pub personal_pool_weight: f32,
}

/// Root file schema for `macro_rules.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MacroRules {
    pub set_id: String,
    pub patch: String,
    /// Shared pool copy counts for cost tiers `[1-cost, 2-cost, 3-cost, 4-cost, 5-cost]`.
    pub pool_sizes: [u16; 5],
    /// Shop roll probabilities per player level (`1..=10`) across `[1-cost..=5-cost]`.
    pub shop_odds: BTreeMap<u8, [f32; 5]>,
    /// XP required to advance from level `L` to `L + 1`.
    pub xp_to_next_level: BTreeMap<u8, u16>,
    #[serde(default)]
    pub streak_gold: Vec<StreakTier>,
    /// Base stage tactician damage table (keys like `"2"`, `"3"`, `"4"`, `"5"`, `"6"`, `"7+"`).
    #[serde(default)]
    pub stage_player_damage: BTreeMap<String, u8>,
    #[serde(default)]
    pub round_timeline: Vec<RoundTimelineEntry>,
    #[serde(default)]
    pub unlockable_champions: Vec<UnlockableChampionRule>,
}
