//! S19 Unlockable Champion Quest Chain (all 32 Set 19 official unlockables + legacy 18 S19 `TFT19_*` parity).
//!
//! Driven strictly by `macro_rules.unlockable_champions`:
//! - Keeps locked champions out of a player's shop pool until unlocked.
//! - Tracks per-player progress across prep actions, board/item/row snapshots, interest/gold/streak
//!   events, Heartsteel payouts, and `CombatOutcomeSummary` deltas (`unit_deltas` & `quest_counters`).

use crate::vocab::SeasonVocab;
use std::collections::{BTreeMap, BTreeSet};
use tft_schema::{RoleKey, UnlockableChampionRule};
use tft_sim_core::{CombatOutcomeSummary, Team};

/// S19 Band / Origin traits used by `MultiBandCapstone` (`TFT19_Sona` / `DA_*19` compatibility).
pub const S19_BAND_TRAITS: &[&str] = &[
    "KDA",
    "Pentakill",
    "TrueDamage",
    "Heartsteel",
    "IonicSpark",
    "Illbeats",
    "Hyperpop",
    "BeachPop",
    "Classical",
    "GuFeng",
    "Jazz",
    "Country",
    "Rock",
    "EDM",
    "EightBit",
    "Disco",
    "DA_KDA19",
    "DA_Pentakill19",
    "DA_TrueDamage19",
    "DA_Heartsteel19",
    "DA_IonicSpark19",
    "DA_Illbeats19",
    "DA_GlitterBomb19",
    "DA_OceanSong19",
    "DA_Virtuosos19",
    "DA_Heavenscale19",
    "DA_Jazz19",
    "DA_DemonVision19",
    "DA_EDM19",
    "DA_RnB19",
];

/// Lightweight read-only unit summary passed into quest evaluation.
#[derive(Clone, Debug)]
pub struct QuestUnitSnapshot<'a> {
    pub champion_id: &'a str,
    pub star: u8,
    pub items: &'a [String],
    pub on_board: bool,
}

/// Per-player unlockable quest progress and unlocked champion set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayerUnlockState {
    /// Set of unlocked champion IDs (`DA_Kobuko19` / `TFT19_Kobuko`, ..., `DA_BaronNashor19`).
    pub unlocked_champions: BTreeSet<String>,
    /// Cumulative progress counter per `quest_id`.
    pub progress: BTreeMap<String, u32>,
    /// Consecutive PvP combat wins achieved while at Level 8+ (`quest_rakan`).
    pub lvl8_win_streak: u8,
    /// Consecutive PvP combat losses experienced while at Level 8+ (`quest_rakan`).
    pub lvl8_loss_streak: u8,
}

impl PlayerUnlockState {
    pub fn new(vocab: &SeasonVocab) -> Self {
        let mut progress = BTreeMap::new();
        for rule in &vocab.unlockable_rules {
            progress.insert(rule.quest_id.clone(), 0);
        }
        Self {
            unlocked_champions: BTreeSet::new(),
            progress,
            lvl8_win_streak: 0,
            lvl8_loss_streak: 0,
        }
    }

    #[inline]
    pub fn is_unlocked(&self, champ_id: &str) -> bool {
        self.unlocked_champions.contains(champ_id)
    }

    #[inline]
    pub fn quest_progress(&self, quest_id: &str) -> u32 {
        self.progress.get(quest_id).copied().unwrap_or(0)
    }

    #[inline]
    fn is_blocked_by_akali_mutex(&self, quest_id: &str) -> bool {
        match quest_id {
            "quest_akali_kda" => {
                self.is_unlocked("DA_Akali_TrueDamage19") || self.is_unlocked("TFT19_AkaliTD")
            }
            "quest_akali_td" => {
                self.is_unlocked("DA_AkaliKDA19") || self.is_unlocked("TFT19_AkaliKDA")
            }
            _ => false,
        }
    }

    /// Evaluates all static / board / item / trait / economy state conditions for `stage`, `level`,
    /// `units`, and `active_traits`. Returns list of newly unlocked champion IDs.
    pub fn evaluate_board_state(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        level: u8,
        units: &[QuestUnitSnapshot<'_>],
        active_traits: &BTreeMap<String, u32>,
    ) -> Vec<String> {
        self.evaluate_board_state_with_frontline(vocab, stage, level, units, active_traits, None)
    }

    /// Evaluates all board/item/trait quests including spatial frontline-row conditions
    /// (`front_two_rows_count` = number of board units placed in player-local rows `0..=1`).
    pub fn evaluate_board_state_with_frontline(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        level: u8,
        units: &[QuestUnitSnapshot<'_>],
        active_traits: &BTreeMap<String, u32>,
        front_two_rows_count: Option<usize>,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();
        for rule in &vocab.unlockable_rules {
            if self.unlocked_champions.contains(&rule.champion_id)
                || self.is_blocked_by_akali_mutex(&rule.quest_id)
            {
                continue;
            }
            let current = match rule.condition_type.as_str() {
                "StarAndItem" => eval_star_and_item(rule, units),
                "FieldUnitAtStar" => eval_field_unit_at_star(rule, units),
                "TraitItemCount" => eval_trait_item_count(vocab, rule, units),
                "UniqueTraitUnits" => eval_unique_trait_units(vocab, rule, units),
                "SingleUnitItemCount" => eval_single_unit_item_count(vocab, rule, units),
                "RoleItemCondition" => eval_role_item_condition(vocab, rule, units),
                "TraitStarTotal" => eval_trait_star_total(vocab, rule, units),
                "MultiBandCapstone" => eval_multi_band_capstone(vocab, level, active_traits),
                "ActiveTraitCount" => eval_active_trait_count(vocab, active_traits),
                "DistinctCostsOnBoard" => eval_distinct_costs_on_board(vocab, units, active_traits),
                "SoloFrontlineAtLevel8" => {
                    eval_solo_frontline_at_level8(level, units, front_two_rows_count)
                }
                "MalzaharDamageOrEnsemble" => {
                    let ens = eval_baron_ensemble(vocab, rule, units, active_traits);
                    ens.max(self.quest_progress(&rule.quest_id))
                }
                // Cumulative counters updated by dedicated event handlers:
                "CombatCastCounter"
                | "CombatKillCounter"
                | "ShopRollCounter"
                | "CombatCcCounter"
                | "CombatDamageCounter"
                | "HeartsteelPayout"
                | "TraitBlingCounter"
                | "TraitCheerCounter"
                | "TraitHypeCounter"
                | "InterestWithUnit"
                | "PlayerDamageWithUnit"
                | "GoldThresholdEndCombat"
                | "CollabInspirationCounter"
                | "CombatStreakAtLevel8" => self.quest_progress(&rule.quest_id),
                _ => self.quest_progress(&rule.quest_id),
            };

            let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
            if current > *entry {
                *entry = current;
            }

            if stage >= rule.min_stage && *entry >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }
        newly_unlocked
    }

    /// Advances `ShopRollCounter` quests (e.g., `DA_SeraphineIndie19` / `TFT19_Seraphine`: reroll 4 times before Stage 2 Carousel).
    pub fn record_shop_roll(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        round_num: u8,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();
        for rule in &vocab.unlockable_rules {
            if rule.condition_type != "ShopRollCounter"
                || self.unlocked_champions.contains(&rule.champion_id)
            {
                continue;
            }
            let within_window = if rule.quest_id == "quest_seraphine" {
                stage < 2 || (stage == 2 && round_num <= 4)
            } else {
                true
            };
            if !within_window {
                continue;
            }
            let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
            if stage >= rule.min_stage && *entry >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }
        newly_unlocked
    }

    /// Advances `InterestWithUnit` quests (e.g., `DA_Janna19`: earn 25 interest while fielding Xayah).
    pub fn record_interest_earned(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        interest_gold: u32,
        has_xayah_on_board: bool,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();
        if interest_gold == 0 || !has_xayah_on_board {
            return newly_unlocked;
        }
        for rule in &vocab.unlockable_rules {
            if rule.condition_type != "InterestWithUnit"
                || self.unlocked_champions.contains(&rule.champion_id)
            {
                continue;
            }
            let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
            *entry = entry.saturating_add(interest_gold);
            if stage >= rule.min_stage && *entry >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }
        newly_unlocked
    }

    /// Advances end-of-PvP-combat quests (`PlayerDamageWithUnit`, `GoldThresholdEndCombat`, `CombatStreakAtLevel8`).
    pub fn record_pvp_round_end(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        level: u8,
        end_gold: i32,
        won_pvp: bool,
        player_damage_dealt: u32,
        has_xayah_on_board: bool,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();
        if level >= 8 {
            if won_pvp {
                self.lvl8_win_streak = self.lvl8_win_streak.saturating_add(1);
                self.lvl8_loss_streak = 0;
            } else {
                self.lvl8_loss_streak = self.lvl8_loss_streak.saturating_add(1);
                self.lvl8_win_streak = 0;
            }
        }

        for rule in &vocab.unlockable_rules {
            if self.unlocked_champions.contains(&rule.champion_id) {
                continue;
            }
            match rule.condition_type.as_str() {
                "PlayerDamageWithUnit" => {
                    if won_pvp && has_xayah_on_board && player_damage_dealt > 0 {
                        let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
                        *entry = entry.saturating_add(player_damage_dealt);
                    }
                }
                "GoldThresholdEndCombat" => {
                    if end_gold > 0 {
                        let g = end_gold as u32;
                        let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
                        if g > *entry {
                            *entry = g;
                        }
                    }
                }
                "CombatStreakAtLevel8" => {
                    // Official Rakan condition: Win 4 combats in a row at Level 8+ OR Lose 3 combats in a row at Level 8+
                    let streak_prog = if self.lvl8_loss_streak >= 3 {
                        rule.target_count.max(self.lvl8_loss_streak as u32)
                    } else {
                        self.lvl8_win_streak as u32
                    };
                    let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
                    if streak_prog > *entry {
                        *entry = streak_prog;
                    }
                }
                _ => continue,
            }

            if stage >= rule.min_stage && self.quest_progress(&rule.quest_id) >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }
        newly_unlocked
    }

    /// Advances `HeartsteelPayout` quests (legacy `TFT19_Rakan`: cash out 300+ Hearts payout).
    pub fn record_heartsteel_payout(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        hearts_cashed_out: u32,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();
        for rule in &vocab.unlockable_rules {
            if rule.condition_type != "HeartsteelPayout"
                || self.unlocked_champions.contains(&rule.champion_id)
            {
                continue;
            }
            let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
            if hearts_cashed_out > *entry {
                *entry = hearts_cashed_out;
            }
            if stage >= rule.min_stage && *entry >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }
        newly_unlocked
    }

    /// Applies post-combat `CombatOutcomeSummary` counters (`unit_deltas` & `quest_counters`)
    /// to advance all Set 19 combat-driven unlockable quests.
    pub fn apply_combat_outcome(
        &mut self,
        vocab: &SeasonVocab,
        stage: u8,
        team: Team,
        board_units: &[QuestUnitSnapshot<'_>],
        active_traits: &BTreeMap<String, u32>,
        outcome: &CombatOutcomeSummary,
    ) -> Vec<String> {
        let mut newly_unlocked = Vec::new();

        // 1. Direct engine-emitted UnlockQuestDelta (e.g. from HOOK_UNLOCK_QUEST_PROGRESS).
        for qd in outcome.quest_counters.as_slice() {
            if qd.team != team || qd.delta == 0 {
                continue;
            }
            if let Some(&idx) = vocab.unlockable_by_code.get(&qd.quest_id) {
                let rule = &vocab.unlockable_rules[idx];
                if !self.unlocked_champions.contains(&rule.champion_id)
                    && !self.is_blocked_by_akali_mutex(&rule.quest_id)
                {
                    let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
                    *entry = entry.saturating_add(qd.delta);
                }
            }
        }

        // 2. Derived combat stats from `unit_deltas` aligned with `board_units` order.
        let team_deltas: Vec<_> = outcome
            .unit_deltas
            .as_slice()
            .iter()
            .filter(|d| d.team == team && !d.is_summon)
            .collect();

        let total_team_kills: u32 = team_deltas.iter().map(|d| d.kills as u32).sum();
        let total_team_damage: u32 = team_deltas
            .iter()
            .map(|d| d.damage_dealt.max(0.0))
            .sum::<f32>() as u32;
        let total_team_casts: u32 = team_deltas
            .iter()
            .map(|d| {
                if d.spell_cast_count > 0 {
                    d.spell_cast_count as u32
                } else if let Some(t_first) = d.first_cast_time_sec {
                    1 + (((outcome.duration_sec - t_first).max(0.0) / 5.0) as u32)
                } else {
                    0
                }
            })
            .sum();

        let is_any_active = |names: &[&str]| -> Option<u32> {
            for &nm in names {
                if let Some(&c) = active_traits.get(nm) {
                    if vocab.is_trait_active(nm, c) {
                        return Some(c);
                    }
                }
            }
            None
        };

        let hyperpop_active = is_any_active(&["Hyperpop", "DA_GlitterBomb19"]).is_some();
        let classical_active_cnt = is_any_active(&["Classical", "DA_Virtuosos19"]).unwrap_or(0);
        let truedamage_active_cnt = is_any_active(&["TrueDamage", "DA_TrueDamage19"]).unwrap_or(0);
        let ionicspark_active_cnt = is_any_active(&["IonicSpark", "DA_IonicSpark19"]).unwrap_or(0);
        let collab_active_cnt = is_any_active(&["Collab", "DA_Collab19"]).unwrap_or(0);

        let has_xayah = board_units
            .iter()
            .any(|u| u.on_board && matches!(u.champion_id, "TFT19_Xayah" | "DA_Xayah19"));

        let mut hyperpop_casts = 0u32;
        let mut collab_casts = 0u32;
        let mut collab_units = 0u32;
        let mut td_itemized_units = 0u32;
        let mut max_malzahar_damage = 0u32;

        for (idx, u) in board_units.iter().filter(|u| u.on_board).enumerate() {
            let unit_casts = team_deltas.get(idx).map_or(0u32, |d| {
                if d.spell_cast_count > 0 {
                    d.spell_cast_count as u32
                } else if let Some(t_first) = d.first_cast_time_sec {
                    1 + (((outcome.duration_sec - t_first).max(0.0) / 5.0) as u32)
                } else {
                    0
                }
            });
            if unit_has_any_trait(vocab, u, &["Hyperpop", "DA_GlitterBomb19"]) {
                hyperpop_casts += unit_casts;
            }
            if unit_has_any_trait(vocab, u, &["Collab", "DA_Collab19"]) {
                collab_units += 1;
                collab_casts += unit_casts;
            }
            if !u.items.is_empty() && unit_has_any_trait(vocab, u, &["TrueDamage", "DA_TrueDamage19"]) {
                td_itemized_units += 1;
            }
            if matches!(u.champion_id, "DA_Malzahar19" | "TFT19_Malzahar") {
                if let Some(d) = team_deltas.get(idx) {
                    let dmg = d.damage_dealt.max(0.0).round() as u32;
                    if dmg > max_malzahar_damage {
                        max_malzahar_damage = dmg;
                    }
                }
            }
        }

        for rule in &vocab.unlockable_rules {
            if self.unlocked_champions.contains(&rule.champion_id)
                || self.is_blocked_by_akali_mutex(&rule.quest_id)
            {
                continue;
            }
            let delta = match rule.condition_type.as_str() {
                "CombatCastCounter" => {
                    if hyperpop_active {
                        hyperpop_casts
                    } else {
                        0
                    }
                }
                "CombatKillCounter" => {
                    if hyperpop_active {
                        total_team_kills
                    } else {
                        0
                    }
                }
                "CombatCcCounter" => {
                    if classical_active_cnt > 0 {
                        ((classical_active_cnt as f32) * outcome.duration_sec * 1.5).round() as u32
                    } else {
                        0
                    }
                }
                "CombatDamageCounter" => {
                    if has_xayah {
                        total_team_damage
                    } else {
                        0
                    }
                }
                "TraitBlingCounter" => {
                    if truedamage_active_cnt > 0 {
                        truedamage_active_cnt * 12
                            + td_itemized_units * 18
                            + (total_team_damage / 400)
                    } else {
                        0
                    }
                }
                "TraitCheerCounter" => {
                    if ionicspark_active_cnt > 0 {
                        ionicspark_active_cnt * 10
                            + total_team_casts * 6
                            + total_team_kills * 5
                    } else {
                        0
                    }
                }
                "TraitHypeCounter" => {
                    if hyperpop_active {
                        hyperpop_casts * 35 + (total_team_damage / 150)
                    } else {
                        0
                    }
                }
                "CollabInspirationCounter" => {
                    if collab_active_cnt > 0 {
                        collab_casts.max(collab_units).saturating_mul(2)
                    } else {
                        0
                    }
                }
                "MalzaharDamageOrEnsemble" => max_malzahar_damage,
                _ => 0,
            };

            if delta > 0 {
                let entry = self.progress.entry(rule.quest_id.clone()).or_insert(0);
                *entry = entry.saturating_add(delta);
            }

            let cur = self.quest_progress(&rule.quest_id);
            if stage >= rule.min_stage && cur >= rule.target_count {
                self.unlocked_champions.insert(rule.champion_id.clone());
                newly_unlocked.push(rule.champion_id.clone());
            }
        }

        newly_unlocked
    }
}

fn unit_has_any_trait(vocab: &SeasonVocab, u: &QuestUnitSnapshot<'_>, traits: &[&str]) -> bool {
    if let Some(cm) = vocab.champ_meta.get(u.champion_id) {
        if cm
            .traits
            .iter()
            .any(|t| traits.iter().any(|wanted| t == wanted))
        {
            return true;
        }
    }
    u.items.iter().any(|iid| {
        vocab
            .item_grants_trait(iid)
            .is_some_and(|t| traits.iter().any(|wanted| t == *wanted))
    })
}

fn eval_star_and_item(rule: &UnlockableChampionRule, units: &[QuestUnitSnapshot<'_>]) -> u32 {
    let required_champs: &[&str] = match rule.quest_id.as_str() {
        "quest_kobuko" => &["TFT19_Ziggs", "DA_Ziggs19"],
        "quest_tibbers" => &["TFT19_Annie", "DA_Annie19"],
        _ => &[],
    };
    let matched = units.iter().any(|u| {
        u.on_board
            && u.star >= 2
            && !u.items.is_empty()
            && (required_champs.is_empty() || required_champs.contains(&u.champion_id))
    });
    u32::from(matched)
}

fn eval_field_unit_at_star(rule: &UnlockableChampionRule, units: &[QuestUnitSnapshot<'_>]) -> u32 {
    let required_champs: &[&str] = match rule.quest_id.as_str() {
        "quest_aphelios" => &["DA_Alune19", "TFT19_Alune", "DA_Yone19", "TFT19_Yone"],
        _ => &[],
    };
    let matched = units.iter().any(|u| {
        u.on_board
            && u.star >= 2
            && (required_champs.is_empty() || required_champs.contains(&u.champion_id))
    });
    u32::from(matched)
}

fn eval_trait_item_count(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
) -> u32 {
    let traits: &[&str] = match rule.quest_id.as_str() {
        "quest_ashe" => &["BeachPop", "DA_OceanSong19"],
        "quest_samira" => &[
            "Classical",
            "DA_Virtuosos19",
            "Renegade",
            "DA_Renegade19",
            "Trickshot",
            "DA_Trickshot19",
        ],
        _ => &[],
    };
    if traits.is_empty() {
        return 0;
    }
    units
        .iter()
        .filter(|u| unit_has_any_trait(vocab, u, traits))
        .map(|u| u.items.len() as u32)
        .sum()
}

fn eval_unique_trait_units(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
) -> u32 {
    let traits: &[&str] = match rule.quest_id.as_str() {
        "quest_evelynn" => &["KDA", "DA_KDA19", "Renegade", "DA_Renegade19"],
        "quest_kayle" => &[
            "Pentakill",
            "DA_Pentakill19",
            "Swiftstriker",
            "DA_Swiftstriker19",
        ],
        "quest_alune" => &[
            "Heartsteel",
            "DA_Heartsteel19",
            "Prodigy",
            "DA_Prodigy19",
        ],
        "quest_zac" => &[
            "BeachPop",
            "DA_OceanSong19",
            "Juggernaut",
            "DA_Juggernaut19",
        ],
        _ => &[],
    };
    if traits.is_empty() {
        return 0;
    }
    let mut unique_ids = BTreeSet::new();
    for u in units {
        if u.on_board && unit_has_any_trait(vocab, u, traits) {
            unique_ids.insert(u.champion_id);
        }
    }
    unique_ids.len() as u32
}

fn eval_single_unit_item_count(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
) -> u32 {
    let traits: &[&str] = match rule.quest_id.as_str() {
        "quest_jinx" => &[
            "IonicSpark",
            "DA_IonicSpark19",
            "Hitmaker",
            "DA_Hitmaker19",
        ],
        _ => &[],
    };
    units
        .iter()
        .filter(|u| traits.is_empty() || unit_has_any_trait(vocab, u, traits))
        .map(|u| u.items.len() as u32)
        .max()
        .unwrap_or(0)
}

fn eval_role_item_condition(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
) -> u32 {
    let matched = units.iter().any(|u| {
        let Some(cm) = vocab.champ_meta.get(u.champion_id) else {
            return false;
        };
        if rule.quest_id == "quest_alistar" {
            let role_ok = matches!(cm.role, RoleKey::Caster | RoleKey::Marksman);
            let item_ok = u
                .items
                .iter()
                .any(|iid| iid == "TFT_Item_ChainVest" || iid == "DA_Component_ChainVest");
            role_ok && item_ok
        } else {
            !u.items.is_empty()
        }
    });
    u32::from(matched)
}

fn eval_trait_star_total(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
) -> u32 {
    let traits: &[&str] = match rule.quest_id.as_str() {
        "quest_vayne" => &["Rock", "DA_DemonVision19", "Trickshot", "DA_Trickshot19"],
        "quest_yasuo" => &["TrueDamage", "DA_TrueDamage19", "Slayer", "DA_Mosher19"],
        "quest_akali_kda" => &["KDA", "DA_KDA19"],
        "quest_mordekaiser" => &["Pentakill", "DA_Pentakill19"],
        _ => &[],
    };
    if traits.is_empty() {
        return 0;
    }
    // Highest star per unique champion ID on board.
    let mut max_star_by_champ: BTreeMap<&str, u32> = BTreeMap::new();
    for u in units {
        if u.on_board && unit_has_any_trait(vocab, u, traits) {
            let entry = max_star_by_champ.entry(u.champion_id).or_insert(0);
            if (u.star as u32) > *entry {
                *entry = u.star as u32;
            }
        }
    }
    max_star_by_champ.values().sum()
}

fn eval_distinct_costs_on_board(
    vocab: &SeasonVocab,
    units: &[QuestUnitSnapshot<'_>],
    active_traits: &BTreeMap<String, u32>,
) -> u32 {
    let beachpop_active = active_traits
        .get("DA_OceanSong19")
        .copied()
        .is_some_and(|c| vocab.is_trait_active("DA_OceanSong19", c))
        || active_traits
            .get("BeachPop")
            .copied()
            .is_some_and(|c| vocab.is_trait_active("BeachPop", c));
    if !beachpop_active {
        return 0;
    }
    let mut seen_costs = [false; 5];
    for u in units {
        if !u.on_board {
            continue;
        }
        if let Some(cm) = vocab.champ_meta.get(u.champion_id) {
            if (1..=5).contains(&cm.cost) {
                seen_costs[(cm.cost - 1) as usize] = true;
            }
        }
    }
    seen_costs.into_iter().filter(|&x| x).count() as u32
}

fn eval_solo_frontline_at_level8(
    level: u8,
    units: &[QuestUnitSnapshot<'_>],
    front_two_rows_count: Option<usize>,
) -> u32 {
    if level < 8 {
        return 0;
    }
    let board_count = units.iter().filter(|u| u.on_board).count();
    if board_count < 2 {
        return 0;
    }
    u32::from(front_two_rows_count == Some(1))
}

fn eval_baron_ensemble(
    vocab: &SeasonVocab,
    rule: &UnlockableChampionRule,
    units: &[QuestUnitSnapshot<'_>],
    active_traits: &BTreeMap<String, u32>,
) -> u32 {
    if active_traits
        .get("DA_MysticInstrument19")
        .copied()
        .unwrap_or(0)
        >= 5
    {
        return rule.target_count;
    }
    let mut ensemble_champs = BTreeSet::new();
    for u in units {
        if u.on_board && unit_has_any_trait(vocab, u, &["DA_MysticInstrument19"]) {
            ensemble_champs.insert(u.champion_id);
        }
    }
    if ensemble_champs.len() >= 5 {
        rule.target_count
    } else {
        0
    }
}

fn eval_multi_band_capstone(
    vocab: &SeasonVocab,
    level: u8,
    active_traits: &BTreeMap<String, u32>,
) -> u32 {
    if level < 8 {
        return 0;
    }
    S19_BAND_TRAITS
        .iter()
        .filter(|&&tid| {
            active_traits
                .get(tid)
                .copied()
                .is_some_and(|c| vocab.is_trait_active(tid, c))
        })
        .count() as u32
}

fn eval_active_trait_count(vocab: &SeasonVocab, active_traits: &BTreeMap<String, u32>) -> u32 {
    active_traits
        .iter()
        .filter(|(tid, &cnt)| {
            !tid.ends_with("_UniqueTrait")
                && !tid.ends_with("_IndieTrait")
                && !tid.ends_with("_RisingStarTrait")
                && !tid.ends_with("_SuperstarTrait")
                && vocab.is_trait_active(tid, cnt)
        })
        .count() as u32
}
