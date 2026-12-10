//! `TFTBench` tactical evaluation suite schema (PLAN_v3.0 §2 & §9).

use crate::matchup::{MatchupFile, TeamSetup};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_schema_version() -> u32 {
    1
}

fn default_winrate_tolerance() -> f32 {
    0.05
}

fn default_bench_seeds() -> u32 {
    64
}

/// Five core tactical evaluation dimensions in `TFTBench`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TftBenchCategory {
    WinratePrediction,
    Positioning,
    EconomyRollLevel,
    AugmentChoice,
    ItemCraft,
}

/// Candidate item slam/craft option for `ItemCraft` benchmark cases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemCraftCandidate {
    pub item_id: String,
    pub target_champion_id: String,
    pub components_used: [String; 2],
}

/// Category-specific structured payload for a `TFTBench` evaluation item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum TftBenchPayload {
    WinratePrediction {
        matchup: MatchupFile,
        #[serde(default = "default_bench_seeds")]
        num_seeds: u32,
        expected_blue_winrate: f32,
        #[serde(default = "default_winrate_tolerance")]
        tolerance: f32,
    },
    Positioning {
        base_matchup: MatchupFile,
        candidate_blue_boards: Vec<TeamSetup>,
        expected_best_indices: Vec<usize>,
        #[serde(default = "default_bench_seeds")]
        num_seeds: u32,
    },
    EconomyRollLevel {
        stage_round: String,
        gold: u16,
        level: u8,
        xp_to_next: u16,
        hp: u8,
        streak: i8,
        #[serde(default)]
        shop: Vec<String>,
        #[serde(default)]
        board_summary: Vec<String>,
        #[serde(default)]
        bench_summary: Vec<String>,
        options: Vec<String>,
        expected_action: String,
    },
    AugmentChoice {
        stage_round: String,
        #[serde(default)]
        existing_augments: Vec<String>,
        #[serde(default)]
        board_champions: Vec<String>,
        #[serde(default)]
        items: Vec<String>,
        offered_augments: Vec<String>,
        expected_choice: String,
    },
    ItemCraft {
        stage_round: String,
        components: Vec<String>,
        #[serde(default)]
        board_champions: Vec<String>,
        #[serde(default)]
        existing_items: BTreeMap<String, Vec<String>>,
        candidate_crafts: Vec<ItemCraftCandidate>,
        expected_craft_index: usize,
    },
}

/// Single tactical benchmark problem in `TFTBench`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TftBenchCase {
    pub id: String,
    pub category: TftBenchCategory,
    pub patch: String,
    #[serde(default)]
    pub difficulty: u8,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub prompt: String,
    pub payload: TftBenchPayload,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
}

/// Collection of `TFTBench` cases for G4 gate evaluation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TftBenchSuite {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub suite_id: String,
    pub patch: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub cases: Vec<TftBenchCase>,
}

impl TftBenchSuite {
    /// Returns case counts grouped by `TftBenchCategory`.
    pub fn counts_by_category(&self) -> BTreeMap<TftBenchCategory, usize> {
        let mut counts = BTreeMap::new();
        for case in &self.cases {
            *counts.entry(case.category).or_insert(0) += 1;
        }
        counts
    }
}
