//! Fast deterministic Rust heuristic opponent policy for seats `1..7` (and baseline evaluation).
//!
//! Operates strictly through legal `MacroAction`s validated against the 2040-byte legal action mask
//! so AI seats follow 100% identical economy, shop, item, and board rules as the RL agent.

use crate::action::MacroAction;
use crate::public_view::{BoardUnitView, PublicPlayerView};
use crate::rng::MacroRng;
use crate::vocab::{
    is_full_duplicator_item, is_lesser_duplicator_item, is_reforger_item, is_remover_item,
    is_tacticians_team_size_item, is_tiny_duplicator_item, SeasonVocab, ACTION_MASK_LEN,
    BLUE_BOARD_SLOTS, MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET, MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET, MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET, MODAL_SLOTS, ORB_SLOTS, SHOP_SLOTS, UNIT_SLOTS,
};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tft_schema::RoleKey;

/// Archetype profile for diverse opponent lobbies (prevents homogeneous self-play collapse).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeuristicStyle {
    /// Balanced tempo & 50g econ leveling.
    #[default]
    StandardEcon,
    /// Aggressive early leveling & slamming items to preserve HP and win streak.
    TempoAggressive,
    /// Slow-roll at 50g for 2*/3* lower-cost upgrades.
    Reroll,
    /// High-tempo exploiter pressure: slams items early, levels/rolls aggressively to punish greed.
    ExploiterRush,
    /// Reality-calibrated ladder meta archetype driven by tunable `OpponentProfile` parameters.
    CalibratedMeta,
}

impl HeuristicStyle {
    #[inline]
    pub const fn for_seat(seat_idx: usize) -> Self {
        match seat_idx % 3 {
            0 => Self::StandardEcon,
            1 => Self::TempoAggressive,
            _ => Self::Reroll,
        }
    }

    /// Parses case-insensitive PascalCase or snake_case style identifiers.
    pub fn parse_str(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "standard" | "standard_econ" | "standardecon" | "balanced" | "econ" => {
                Some(Self::StandardEcon)
            }
            "aggressive" | "tempo" | "tempo_aggressive" | "tempoaggressive" => {
                Some(Self::TempoAggressive)
            }
            "reroll" | "slow_roll" | "slowroll" => Some(Self::Reroll),
            "exploiter" | "exploiter_rush" | "exploiterrush" | "rush" => {
                Some(Self::ExploiterRush)
            }
            "calibrated" | "calibrated_meta" | "calibratedmeta" | "meta" => {
                Some(Self::CalibratedMeta)
            }
            _ => None,
        }
    }
}

fn deserialize_heuristic_style<'de, D>(deserializer: D) -> Result<HeuristicStyle, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    HeuristicStyle::parse_str(&raw).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "unknown opponent style {raw:?}; expected StandardEcon, TempoAggressive, Reroll, ExploiterRush, or CalibratedMeta"
        ))
    })
}

#[derive(Deserialize)]
struct OpponentProfileRaw {
    #[serde(default, deserialize_with = "deserialize_heuristic_style")]
    style: HeuristicStyle,
    #[serde(default)]
    econ_target_gold: Option<i32>,
    #[serde(default)]
    aggression: Option<f32>,
    #[serde(default)]
    reroll_bias: Option<f32>,
    #[serde(default)]
    slam_item_bias: Option<f32>,
    #[serde(default)]
    board_focus: Option<String>,
}

/// Reality-Calibrated League opponent profile for seats `1..7` (PLAN_v3.0 §7.3, §9.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "OpponentProfileRaw")]
pub struct OpponentProfile {
    pub style: HeuristicStyle,
    pub econ_target_gold: i32,
    pub aggression: f32,
    pub reroll_bias: f32,
    pub slam_item_bias: f32,
    pub board_focus: String,
}

impl OpponentProfile {
    pub fn from_style(style: HeuristicStyle) -> Self {
        match style {
            HeuristicStyle::StandardEcon => Self {
                style,
                econ_target_gold: 50,
                aggression: 0.45,
                reroll_bias: 0.25,
                slam_item_bias: 0.50,
                board_focus: String::new(),
            },
            HeuristicStyle::TempoAggressive => Self {
                style,
                econ_target_gold: 30,
                aggression: 0.85,
                reroll_bias: 0.20,
                slam_item_bias: 0.85,
                board_focus: String::new(),
            },
            HeuristicStyle::Reroll => Self {
                style,
                econ_target_gold: 50,
                aggression: 0.40,
                reroll_bias: 0.85,
                slam_item_bias: 0.60,
                board_focus: String::new(),
            },
            HeuristicStyle::ExploiterRush => Self {
                style,
                econ_target_gold: 10,
                aggression: 0.95,
                reroll_bias: 0.70,
                slam_item_bias: 0.92,
                board_focus: String::new(),
            },
            HeuristicStyle::CalibratedMeta => Self {
                style,
                econ_target_gold: 40,
                aggression: 0.60,
                reroll_bias: 0.40,
                slam_item_bias: 0.65,
                board_focus: String::new(),
            },
        }
    }
}

impl Default for OpponentProfile {
    fn default() -> Self {
        Self::from_style(HeuristicStyle::StandardEcon)
    }
}

impl From<OpponentProfileRaw> for OpponentProfile {
    fn from(raw: OpponentProfileRaw) -> Self {
        let defaults = Self::from_style(raw.style);
        Self {
            style: raw.style,
            econ_target_gold: raw
                .econ_target_gold
                .unwrap_or(defaults.econ_target_gold)
                .clamp(0, 100),
            aggression: raw
                .aggression
                .filter(|v| v.is_finite())
                .unwrap_or(defaults.aggression)
                .clamp(0.0, 1.0),
            reroll_bias: raw
                .reroll_bias
                .filter(|v| v.is_finite())
                .unwrap_or(defaults.reroll_bias)
                .clamp(0.0, 1.0),
            slam_item_bias: raw
                .slam_item_bias
                .filter(|v| v.is_finite())
                .unwrap_or(defaults.slam_item_bias)
                .clamp(0.0, 1.0),
            board_focus: raw.board_focus.unwrap_or(defaults.board_focus),
        }
    }
}

/// Computes a deterministic heuristic board combat power metric from deployed units and active traits.
pub fn compute_board_power<'a>(
    vocab: &SeasonVocab,
    units: impl Iterator<Item = (&'a str, u8, usize)>,
    active_traits: &BTreeMap<String, u32>,
) -> f32 {
    let mut power = 0.0f32;
    for (champ_id, star, item_count) in units {
        let cost = vocab.champ_meta.get(champ_id).map_or(1, |c| c.cost) as f32;
        let star_mult = match star {
            1 => 1.0,
            2 => 2.6,
            _ => 6.0,
        };
        power += (cost + 1.0) * star_mult + (item_count as f32) * 2.5;
    }
    for (tid, &cnt) in active_traits {
        if cnt > 0 {
            let (tier, _) = vocab.trait_active_tier_and_deficit(tid, cnt);
            power += (tier as f32) * 2.5 + (cnt as f32) * 0.4;
        }
    }
    power
}

#[derive(Copy, Clone, Debug, Default)]
struct ChampOwnership {
    star1: u8,
    star2: u8,
    star3: u8,
    on_board: u8,
    on_bench: u8,
    has_items: bool,
    total_copies: u16,
}

impl ChampOwnership {
    #[inline]
    fn makes_two_star(&self) -> bool {
        self.star1 >= 2 && self.star2 == 0 && self.star3 == 0
    }

    #[inline]
    fn makes_three_star(&self) -> bool {
        self.star2 >= 2 && self.star1 >= 2 && self.star3 == 0
    }
}

/// Picks the next legal `MacroAction` for a seat given its strictly public `PublicPlayerView`
/// and precomputed 2040-byte legal action `mask`. Always returns a legal action when one exists.
pub fn choose_heuristic_action(
    vocab: &SeasonVocab,
    view: &PublicPlayerView,
    mask: &[u8; ACTION_MASK_LEN],
    style: HeuristicStyle,
    rng: &mut MacroRng,
) -> Option<MacroAction> {
    let prof = OpponentProfile::from_style(style);
    choose_profile_action(vocab, view, mask, &prof, rng)
}

#[inline]
fn is_reroll_profile(profile: &OpponentProfile) -> bool {
    matches!(profile.style, HeuristicStyle::Reroll)
        || (profile.reroll_bias >= 0.75
            && !matches!(
                profile.style,
                HeuristicStyle::TempoAggressive | HeuristicStyle::ExploiterRush
            ))
}

#[inline]
fn compute_team_size_cap(view: &PublicPlayerView) -> usize {
    let mut fon = 0usize;
    for u in view.board.iter().chain(view.bench.iter()) {
        for iid in &u.items {
            if is_tacticians_team_size_item(iid) {
                fon += 1;
            }
        }
    }
    for it in &view.items {
        if is_tacticians_team_size_item(&it.item_id) {
            fon += 1;
        }
    }
    ((view.level as usize) + fon).min(12)
}

#[inline]
fn unit_effective_item_load(vocab: &SeasonVocab, u: &BoardUnitView) -> f32 {
    let mut load = 0.0f32;
    for iid in &u.items {
        if vocab.is_component(iid) {
            load += 0.45;
        } else {
            load += 1.0;
        }
    }
    load
}

/// Stage-aware inherent combat value of a unit (independent of duplicate penalties & trait delta).
fn unit_inherent_value(
    vocab: &SeasonVocab,
    u: &BoardUnitView,
    stage: u8,
    is_reroll: bool,
) -> f32 {
    let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
    let item_load = unit_effective_item_load(vocab, u);

    if stage <= 2 {
        let cost_val = match cost {
            1 => 1.8,
            2 => 2.8,
            3 => 4.2,
            4 => 6.2,
            _ => 8.5,
        };
        let star_mult = match u.star {
            1 => 1.0,
            2 => 2.35,
            _ => 5.5,
        };
        cost_val * star_mult + item_load * 2.1
    } else if stage == 3 {
        let cost_val = match cost {
            1 => if is_reroll { 2.0 } else { 1.35 },
            2 => if is_reroll { 3.1 } else { 2.85 },
            3 => 4.9,
            4 => 7.6,
            _ => 10.5,
        };
        let star_mult = match u.star {
            1 => 1.0,
            2 => if cost == 1 && !is_reroll { 2.05 } else { 2.2 },
            _ => 5.3,
        };
        let item_w = if cost == 1 && !is_reroll && u.star < 3 {
            1.4
        } else {
            2.1
        };
        cost_val * star_mult + item_load * item_w
    } else {
        // Stage 4+: strongly favor 3/4/5-cost carries/tanks; heavily discount non-rerolled 1-cost
        // units and their held items so 4/5-cost carries cleanly swap onto the board and inherit items.
        let stage5 = stage >= 5;
        let cost_val = match cost {
            1 => {
                if is_reroll {
                    2.2
                } else if stage5 {
                    1.1
                } else {
                    1.45
                }
            }
            2 => {
                if is_reroll {
                    3.4
                } else if stage5 {
                    2.15
                } else {
                    2.35
                }
            }
            3 => if stage5 { 4.9 } else { 4.85 },
            4 => if stage5 { 9.8 } else { 8.6 },
            _ => if stage5 { 13.8 } else { 12.0 },
        };
        let star_mult = match u.star {
            1 => 1.0,
            2 => {
                if cost == 1 && !is_reroll {
                    2.0
                } else if cost == 2 && !is_reroll {
                    2.05
                } else {
                    2.25
                }
            }
            _ => {
                if cost == 1 && !is_reroll {
                    4.6
                } else {
                    5.6
                }
            }
        };
        let item_w = if !is_reroll && u.star < 3 {
            match cost {
                1 => 0.50,
                2 => 1.05,
                _ => 2.4,
            }
        } else {
            2.4
        };
        cost_val * star_mult + item_load * item_w
    }
}

/// Computes trait counts and distinct champion IDs for all board units EXCEPT `exclude_slot`.
fn board_context_excluding<'a>(
    vocab: &'a SeasonVocab,
    slot_units: &[Option<&'a BoardUnitView>; UNIT_SLOTS],
    exclude_slot: Option<usize>,
) -> (BTreeMap<&'a str, u32>, BTreeSet<&'a str>) {
    let mut traits: BTreeMap<&'a str, u32> = BTreeMap::new();
    let mut champs: BTreeSet<&'a str> = BTreeSet::new();

    for s in 0..BLUE_BOARD_SLOTS {
        if exclude_slot == Some(s) {
            continue;
        }
        let Some(u) = slot_units[s] else { continue };
        if u.is_summon {
            continue;
        }
        let is_new_champ = champs.insert(u.champion_id.as_str());
        if is_new_champ {
            if let Some(cm) = vocab.champ_meta.get(&u.champion_id) {
                for t in &cm.traits {
                    *traits.entry(t.as_str()).or_insert(0) += 1;
                }
            }
        }
        for iid in &u.items {
            if let Some(tr) = vocab.item_grants_trait(iid) {
                *traits.entry(tr).or_insert(0) += 1;
            }
        }
    }

    (traits, champs)
}

/// Evaluates the marginal board value of placing unit `u` alongside `other_traits` / `other_champs`.
/// Strictly symmetric for swap comparisons (`eval(b | B\{w})` vs `eval(w | B\{w})`), guaranteeing
/// monotonic potential and zero A<->B swap oscillation.
fn eval_unit_for_board(
    vocab: &SeasonVocab,
    u: &BoardUnitView,
    other_traits: &BTreeMap<&str, u32>,
    other_champs: &BTreeSet<&str>,
    stage: u8,
    is_reroll: bool,
    f_bonus: f32,
) -> f32 {
    let inherent = unit_inherent_value(vocab, u, stage, is_reroll);
    let is_dup = other_champs.contains(u.champion_id.as_str());

    let mut trait_delta = 0.0f32;
    if !is_dup {
        if let Some(cm) = vocab.champ_meta.get(&u.champion_id) {
            for t in &cm.traits {
                let prev = other_traits.get(t.as_str()).copied().unwrap_or(0);
                let (tier_before, _) = vocab.trait_active_tier_and_deficit(t, prev);
                let (tier_after, _) = vocab.trait_active_tier_and_deficit(t, prev + 1);
                if tier_after > tier_before {
                    trait_delta += if stage >= 4 { 3.4 } else { 2.6 };
                } else if prev > 0 {
                    trait_delta += 0.55;
                }
            }
        }
    }
    for iid in &u.items {
        if let Some(tr) = vocab.item_grants_trait(iid) {
            let prev = other_traits.get(tr).copied().unwrap_or(0);
            let (tier_before, _) = vocab.trait_active_tier_and_deficit(tr, prev);
            let (tier_after, _) = vocab.trait_active_tier_and_deficit(tr, prev + 1);
            if tier_after > tier_before {
                trait_delta += 3.2;
            } else if prev > 0 {
                trait_delta += 0.5;
            }
        }
    }

    let dup_penalty = if is_dup { -24.0 } else { 0.0 };
    inherent + trait_delta + f_bonus + dup_penalty
}

/// Computes stage- and profile-aware target level for the current `(stage, round_num)`.
fn target_level_for_round(view: &PublicPlayerView, profile: &OpponentProfile, is_reroll: bool) -> u8 {
    let agg = profile.aggression;
    let is_exploiter = matches!(profile.style, HeuristicStyle::ExploiterRush);
    let is_tempo = matches!(profile.style, HeuristicStyle::TempoAggressive);

    match view.stage {
        0 | 1 => 3,
        2 => {
            if is_reroll {
                if view.round_num >= 7 { 5 } else { 4 }
            } else if view.round_num <= 2 {
                if is_tempo || is_exploiter || agg >= 0.65 { 4 } else { 3 }
            } else if view.round_num <= 3 {
                if is_tempo || is_exploiter || agg >= 0.80 { 5 } else { 4 }
            } else {
                5
            }
        }
        3 => {
            if is_reroll {
                if view.round_num >= 2 { 6 } else { 5 }
            } else if view.round_num <= 1 {
                if is_exploiter { 6 } else { 5 }
            } else if view.round_num <= 3 {
                6
            } else if view.round_num <= 5 {
                if is_tempo || is_exploiter || agg >= 0.78 { 7 } else { 6 }
            } else if view.round_num == 6 {
                7
            } else {
                // 3-7 Wolves: push Level 7 guaranteed, and pump excess >50g XP toward Level 8!
                8
            }
        }
        4 => {
            if is_reroll {
                if view.round_num >= 5 { 8 } else { 7 }
            } else if view.round_num == 1 {
                // 4-1: Guaranteed Level 7; Fast-8 on 4-1 when economy permits (checked with roll buffer).
                8
            } else if view.round_num == 2 {
                8
            } else {
                8
            }
        }
        5 => {
            if is_reroll {
                if view.round_num >= 5 && agg >= 0.55 { 9 } else { 8 }
            } else if view.round_num >= 2 || agg >= 0.65 {
                9
            } else {
                8
            }
        }
        _ => 9,
    }
}

/// Computes the gold needed to reach the next level (`4g` per `4 XP` click, standard TFT).
#[inline]
fn gold_to_next_level(xp_to_next: u16) -> i32 {
    if xp_to_next == 0 {
        return 0;
    }
    (((xp_to_next as i32) + 3) / 4) * 4
}

fn pick_preferred_empty_board_slot(
    vocab: &SeasonVocab,
    champ_id: &str,
    slot_units: &[Option<&BoardUnitView>; UNIT_SLOTS],
    mask: &[u8; ACTION_MASK_LEN],
    row_base: usize,
) -> Option<u8> {
    let is_frontline = vocab.champ_meta.get(champ_id).is_some_and(|cm| {
        cm.range_hex <= 1 || matches!(cm.role, RoleKey::Tank | RoleKey::Fighter)
    });
    // Blue local rows: 0 = frontline (global row 4), 3 = backline (global row 7).
    const FRONTLINE_ORDER: [usize; 28] = [
        3, 2, 4, 1, 5, 0, 6, 10, 9, 11, 8, 12, 7, 13, 17, 16, 18, 15, 19, 14, 20, 24, 23, 25, 22,
        26, 21, 27,
    ];
    const BACKLINE_ORDER: [usize; 28] = [
        21, 27, 22, 26, 23, 25, 24, 14, 20, 15, 19, 16, 18, 17, 7, 13, 8, 12, 9, 11, 10, 0, 6, 1,
        5, 2, 4, 3,
    ];
    let order = if is_frontline {
        &FRONTLINE_ORDER
    } else {
        &BACKLINE_ORDER
    };
    for &dst in order {
        if slot_units[dst].is_none() && mask[row_base + dst] == 1 {
            return Some(dst as u8);
        }
    }
    None
}

/// Picks the next legal `MacroAction` driven by a tunable `OpponentProfile` (Reality-Calibrated
/// Opponent Pool & Main Exploiter pressure bots). Always returns a legal masked action when one exists.
pub fn choose_profile_action(
    vocab: &SeasonVocab,
    view: &PublicPlayerView,
    mask: &[u8; ACTION_MASK_LEN],
    profile: &OpponentProfile,
    rng: &mut MacroRng,
) -> Option<MacroAction> {
    if view.phase == "gameover" {
        return None;
    }

    let focus_lower = profile.board_focus.trim().to_ascii_lowercase();
    let has_focus = !focus_lower.is_empty();
    let is_reroll = is_reroll_profile(profile);

    // 1. Resolve mandatory modal choices (Augment / Anvil / Encounter).
    if mask[MASK_ACTION_TYPE_OFFSET + 3] == 1 {
        let mut best: Option<(f32, u8)> = None;
        for mc in &view.modal_choices {
            let idx = mc.index as usize;
            if mc.available && idx < MODAL_SLOTS && mask[MASK_PICK_MODAL_OFFSET + idx] == 1 {
                let mut score =
                    score_modal_choice_profile(vocab, &mc.kind, &mc.choice_id, view, profile);
                if has_focus && mc.choice_id.to_ascii_lowercase().contains(&focus_lower) {
                    score += 3.0;
                }
                score += rng.next_f32_01() * 0.15;
                if best.is_none_or(|(bs, _)| score > bs) {
                    best = Some((score, mc.index));
                }
            }
        }
        if let Some((_, idx)) = best {
            return Some(MacroAction::PickModalChoice(idx));
        }
    }

    // 2. Collect all arena loot orbs immediately.
    if mask[MASK_ACTION_TYPE_OFFSET + 8] == 1 {
        for o in 0..ORB_SLOTS {
            if mask[MASK_COLLECT_ORB_OFFSET + o] == 1 {
                return Some(MacroAction::CollectLootOrb(o as u8));
            }
        }
    }

    // Index current units by unified slot 0..37 and compute exact per-champion ownership.
    let mut slot_units: [Option<&BoardUnitView>; UNIT_SLOTS] = [None; UNIT_SLOTS];
    let mut board_count = 0usize;
    let mut bench_count = 0usize;
    let mut ownership: BTreeMap<&str, ChampOwnership> = BTreeMap::new();
    let mut board_1_cost_count = 0usize;
    let mut board_45_cost_count = 0usize;
    let mut board_45_star2_count = 0usize;
    let mut board_star_sum = 0u32;
    let mut distinct_45_owned: BTreeSet<&str> = BTreeSet::new();
    let mut has_high_cost_item_slot_on_board = false;

    for u in &view.board {
        if let Some(s) = u.unified_slot() {
            if s < BLUE_BOARD_SLOTS {
                slot_units[s] = Some(u);
                board_count += 1;
            }
        }
        if !u.is_summon {
            let entry = ownership.entry(u.champion_id.as_str()).or_default();
            match u.star {
                1 => entry.star1 = entry.star1.saturating_add(1),
                2 => entry.star2 = entry.star2.saturating_add(1),
                _ => entry.star3 = entry.star3.saturating_add(1),
            }
            entry.on_board = entry.on_board.saturating_add(1);
            entry.has_items |= !u.items.is_empty();
            entry.total_copies = entry
                .total_copies
                .saturating_add(SeasonVocab::star_copy_count(u.star));

            let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
            board_star_sum += u.star as u32;
            if cost == 1 {
                board_1_cost_count += 1;
            } else if cost >= 4 {
                board_45_cost_count += 1;
                if u.star >= 2 {
                    board_45_star2_count += 1;
                }
                distinct_45_owned.insert(u.champion_id.as_str());
            }
            if (cost >= 4 || (cost == 3 && u.star >= 2)) && u.items.len() < 3 {
                has_high_cost_item_slot_on_board = true;
            }
        }
    }
    for u in &view.bench {
        if let Some(s) = u.unified_slot() {
            if (BLUE_BOARD_SLOTS..UNIT_SLOTS).contains(&s) {
                slot_units[s] = Some(u);
                bench_count += 1;
            }
        }
        if !u.is_summon {
            let entry = ownership.entry(u.champion_id.as_str()).or_default();
            match u.star {
                1 => entry.star1 = entry.star1.saturating_add(1),
                2 => entry.star2 = entry.star2.saturating_add(1),
                _ => entry.star3 = entry.star3.saturating_add(1),
            }
            entry.on_bench = entry.on_bench.saturating_add(1);
            entry.has_items |= !u.items.is_empty();
            entry.total_copies = entry
                .total_copies
                .saturating_add(SeasonVocab::star_copy_count(u.star));

            let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
            if cost >= 4 {
                distinct_45_owned.insert(u.champion_id.as_str());
            }
            if (cost >= 4 || (cost == 3 && u.star >= 2)) && u.items.len() < 3 {
                has_high_cost_item_slot_on_board = true;
            }
        }
    }

    let team_cap = compute_team_size_cap(view);
    let board_avg_star = if board_count > 0 {
        (board_star_sum as f32) / (board_count as f32)
    } else {
        1.0
    };
    let (full_board_traits, full_board_champs) =
        board_context_excluding(vocab, &slot_units, None);

    // Stage- and cost-aware focus bonus so non-reroll bots don't cling to 1-costs in Stage 4+.
    let focus_alias: Option<&str> = match focus_lower.as_str() {
        "slayer" => Some("mosher"),
        "rock" => Some("pentakill"),
        "8bit" => Some("ionicspark"),
        "sentinel" => Some("bodyguard"),
        "beachpop" => Some("oceansong"),
        "classical" => Some("virtuoso"),
        _ => None,
    };
    let matches_focus = |s: &str| -> bool {
        let low = s.to_ascii_lowercase();
        low.contains(&focus_lower) || focus_alias.is_some_and(|al| low.contains(al))
    };
    let focus_bonus = |champ_id: &str| -> f32 {
        if !has_focus {
            return 0.0;
        }
        let mut raw = 0.0f32;
        if matches_focus(champ_id) {
            raw = 4.5;
        } else if let Some(cm) = vocab.champ_meta.get(champ_id) {
            if cm.traits.iter().any(|t| matches_focus(t)) {
                raw = 3.5;
            } else {
                let role_tag = format!("{:?}", cm.role);
                if matches_focus(&role_tag) {
                    raw = 1.8;
                }
            }
        }
        if raw <= 0.0 {
            return 0.0;
        }
        let cost = vocab.champ_meta.get(champ_id).map_or(1, |c| c.cost);
        if view.stage >= 4 && !is_reroll {
            match cost {
                1 => raw * 0.20,
                2 => raw * 0.65,
                3 => raw * 1.05,
                _ => raw * 1.25,
            }
        } else if view.stage == 3 && !is_reroll && cost == 1 {
            raw * 0.45
        } else {
            raw
        }
    };

    // 3. Deploy bench units onto empty board slots & execute strictly-improving board<->bench swaps.
    if mask[MASK_ACTION_TYPE_OFFSET + 6] == 1 {
        // 3a. Deploy bench -> empty board slot (distinct high-value units strictly before duplicates).
        if board_count < team_cap {
            let mut best_deploy: Option<(f32, u8, u8)> = None;
            for src in BLUE_BOARD_SLOTS..UNIT_SLOTS {
                if mask[MASK_MOVE_SRC_OFFSET + src] != 1 {
                    continue;
                }
                let Some(u) = slot_units[src] else { continue };
                let val = eval_unit_for_board(
                    vocab,
                    u,
                    &full_board_traits,
                    &full_board_champs,
                    view.stage,
                    is_reroll,
                    focus_bonus(&u.champion_id),
                );
                let row_base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS;
                if let Some(dst) = pick_preferred_empty_board_slot(
                    vocab,
                    &u.champion_id,
                    &slot_units,
                    mask,
                    row_base,
                ) {
                    if best_deploy.is_none_or(|(bv, _, _)| val > bv) {
                        best_deploy = Some((val, src as u8, dst));
                    }
                }
            }
            if let Some((_, src, dst)) = best_deploy {
                return Some(MacroAction::MoveOrSwapUnit { src, dst });
            }
        }
    }

    // 3b-pre: Before bench<->board swapping, immediately liquidate any benched Stage 4+ low-cost
    // item holder when a higher-cost carry on board has open item slots (prevents swapping the
    // old 1-cost item holder back onto the board instead of transferring its items!).
    if mask[MASK_ACTION_TYPE_OFFSET + 5] == 1
        && board_count >= team_cap
        && bench_count > 0
        && !is_reroll
        && has_high_cost_item_slot_on_board
    {
        let mut holder_sell: Option<(f32, u8)> = None;
        for s in BLUE_BOARD_SLOTS..UNIT_SLOTS {
            if mask[MASK_SELL_SLOT_OFFSET + s] != 1 {
                continue;
            }
            let Some(u) = slot_units[s] else { continue };
            let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
            let is_benched_item_holder = ((view.stage >= 4 && cost <= 2)
                || (view.stage == 3 && view.round_num >= 6 && cost == 1))
                && u.star < 3
                && !u.items.is_empty()
                && view.items.len() + u.items.len() <= 14;
            if is_benched_item_holder {
                let prio = (u.items.len() as f32) * 10.0 + (3 - cost) as f32;
                if holder_sell.is_none_or(|(bp, _)| prio > bp) {
                    holder_sell = Some((prio, s as u8));
                }
            }
        }
        if let Some((_, slot)) = holder_sell {
            return Some(MacroAction::SellSlot(slot));
        }
    }

    // 3b. Strictly monotonic swap: evaluate every legal (bench b, board w) pair against B \ {w}.
    //     Eliminates duplicate board champions and cleanly swaps 3/4/5-cost carries over 1/2-costs.
    if mask[MASK_ACTION_TYPE_OFFSET + 6] == 1 {
        let mut best_swap: Option<(f32, u8, u8)> = None;
        for w_slot in 0..BLUE_BOARD_SLOTS {
            let Some(w_unit) = slot_units[w_slot] else {
                continue;
            };
            if w_unit.is_summon {
                continue;
            }
            let (other_traits, other_champs) =
                board_context_excluding(vocab, &slot_units, Some(w_slot));
            let w_val = eval_unit_for_board(
                vocab,
                w_unit,
                &other_traits,
                &other_champs,
                view.stage,
                is_reroll,
                focus_bonus(&w_unit.champion_id),
            );

            for b_slot in BLUE_BOARD_SLOTS..UNIT_SLOTS {
                if mask[MASK_MOVE_DST_OFFSET + b_slot * UNIT_SLOTS + w_slot] != 1 {
                    continue;
                }
                let Some(b_unit) = slot_units[b_slot] else {
                    continue;
                };
                if b_unit.is_summon {
                    continue;
                }
                let b_val = eval_unit_for_board(
                    vocab,
                    b_unit,
                    &other_traits,
                    &other_champs,
                    view.stage,
                    is_reroll,
                    focus_bonus(&b_unit.champion_id),
                );
                let gain = b_val - w_val;
                if gain > 0.75 && best_swap.is_none_or(|(bg, _, _)| gain > bg) {
                    best_swap = Some((gain, b_slot as u8, w_slot as u8));
                }
            }
        }
        if let Some((_, src, dst)) = best_swap {
            return Some(MacroAction::MoveOrSwapUnit { src, dst });
        }
    }

    // 3c. Post-swap strictly monotonic intra-board formation homing (v2):
    //     Repairs frontline/backline inversions caused by bench<->board swaps and ensures a non-empty
    //     row 0 frontline. Every move strictly increases `(correctly_zoned_count, row0_frontliners)`,
    //     making oscillation mathematically impossible.
    if mask[MASK_ACTION_TYPE_OFFSET + 6] == 1 && board_count >= 1 {
        let mut misplaced_ranged: Vec<usize> = Vec::new();
        let mut misplaced_front: Vec<usize> = Vec::new();
        let mut row0_count = 0usize;
        let mut row1_front: Vec<(f32, usize)> = Vec::new();

        for s in 0..BLUE_BOARD_SLOTS {
            let Some(u) = slot_units[s] else { continue };
            if u.is_summon {
                continue;
            }
            let local_row = s / 7;
            if local_row == 0 {
                row0_count += 1;
            }
            let Some(cm) = vocab.champ_meta.get(&u.champion_id) else {
                continue;
            };
            if cm.scaling.is_ranged_carry {
                if local_row <= 1 {
                    misplaced_ranged.push(s);
                }
            } else if cm.scaling.is_frontline {
                if local_row >= 2 {
                    misplaced_front.push(s);
                } else if local_row == 1 {
                    let v = (cm.cost as f32) * (u.star as f32);
                    row1_front.push((v, s));
                }
            }
        }

        // (i) Direct 1-action swap of a frontline-stranded ranged carry with a backline-stranded tank/fighter.
        for &r_slot in &misplaced_ranged {
            if mask[MASK_MOVE_SRC_OFFSET + r_slot] != 1 {
                continue;
            }
            let row_base = MASK_MOVE_DST_OFFSET + r_slot * UNIT_SLOTS;
            for &f_slot in &misplaced_front {
                if mask[row_base + f_slot] == 1 {
                    return Some(MacroAction::MoveOrSwapUnit {
                        src: r_slot as u8,
                        dst: f_slot as u8,
                    });
                }
            }
        }

        // (ii) Move any frontline-stranded ranged carry into the best empty backline tile (row 3 -> row 2).
        const BACKLINE_HOMING: [usize; 14] = [21, 27, 22, 26, 23, 25, 24, 14, 20, 15, 19, 16, 18, 17];
        for &r_slot in &misplaced_ranged {
            if mask[MASK_MOVE_SRC_OFFSET + r_slot] != 1 {
                continue;
            }
            let row_base = MASK_MOVE_DST_OFFSET + r_slot * UNIT_SLOTS;
            for &dst in &BACKLINE_HOMING {
                if slot_units[dst].is_none() && mask[row_base + dst] == 1 {
                    return Some(MacroAction::MoveOrSwapUnit {
                        src: r_slot as u8,
                        dst: dst as u8,
                    });
                }
            }
        }

        // (iii) Move any backline-stranded frontliner into the best empty frontline tile (row 0 -> row 1).
        const FRONTLINE_HOMING: [usize; 14] = [3, 2, 4, 1, 5, 0, 6, 10, 9, 11, 8, 12, 7, 13];
        for &f_slot in &misplaced_front {
            if mask[MASK_MOVE_SRC_OFFSET + f_slot] != 1 {
                continue;
            }
            let row_base = MASK_MOVE_DST_OFFSET + f_slot * UNIT_SLOTS;
            for &dst in &FRONTLINE_HOMING {
                if slot_units[dst].is_none() && mask[row_base + dst] == 1 {
                    return Some(MacroAction::MoveOrSwapUnit {
                        src: f_slot as u8,
                        dst: dst as u8,
                    });
                }
            }
        }

        // (iv) Empty row-0 guard: step the strongest row-1 frontliner up into row-0 center.
        if row0_count == 0 && !row1_front.is_empty() {
            row1_front.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            const ROW0_CENTER: [usize; 7] = [3, 2, 4, 1, 5, 0, 6];
            for &(_, f_slot) in &row1_front {
                if mask[MASK_MOVE_SRC_OFFSET + f_slot] != 1 {
                    continue;
                }
                let row_base = MASK_MOVE_DST_OFFSET + f_slot * UNIT_SLOTS;
                for &dst in &ROW0_CENTER {
                    if slot_units[dst].is_none() && mask[row_base + dst] == 1 {
                        return Some(MacroAction::MoveOrSwapUnit {
                            src: f_slot as u8,
                            dst: dst as u8,
                        });
                    }
                }
            }
        }
    }

    // 4. Item-holder transition, bad-item Reforger & stale bench cleanup (strictly cycle-free).
    // 4a. Use Magnetic Remover on Stage 3-5+ low-cost item holder (or severely mismatched carry item)
    //     when a higher-cost carry/tank on board or bench has open item capacity.
    let pivot_window = view.stage >= 4 || (view.stage == 3 && view.round_num >= 5);
    if mask[MASK_ACTION_TYPE_OFFSET + 7] == 1 {
        if pivot_window && !is_reroll && has_high_cost_item_slot_on_board {
            for it in &view.items {
                let islot = it.slot as usize;
                if islot >= 15
                    || !is_remover_item(&it.item_id)
                    || mask[MASK_ITEM_SRC_OFFSET + islot] != 1
                {
                    continue;
                }
                let row_base = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS;
                let mut best_holder: Option<(f32, u8)> = None;
                for uslot in 0..UNIT_SLOTS {
                    if mask[row_base + uslot] != 1 {
                        continue;
                    }
                    let Some(u) = slot_units[uslot] else { continue };
                    let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
                    let is_low_holder = (cost <= 2 && u.star < 3)
                        || (view.stage >= 4 && cost == 3 && u.star == 1 && board_45_star2_count > 0);
                    let has_hard_mismatch = cost >= 3
                        && u.items.iter().any(|iid| {
                            !vocab.is_component(iid)
                                && vocab.score_item_fit(iid, &u.champion_id, &[]) < -2.2
                        });
                    if !u.items.is_empty() && (is_low_holder || has_hard_mismatch) {
                        let load = unit_effective_item_load(vocab, u)
                            + (4u8.saturating_sub(cost)) as f32
                            + if has_hard_mismatch { 5.0 } else { 0.0 };
                        if best_holder.is_none_or(|(bl, _)| load > bl) {
                            best_holder = Some((load, uslot as u8));
                        }
                    }
                }
                if let Some((_, uslot)) = best_holder {
                    return Some(MacroAction::ApplyItemOrConsumable {
                        item_slot: it.slot,
                        unit_slot: uslot,
                    });
                }
            }
        }

        // 4a-reforge: Use Reforger on dead emblems or team-wide unusable completed items
        // (including 2-step bench-fodder staging when a dead item sits in the item inventory).
        let is_dead_or_unusable_item = |iid: &str| -> bool {
            let Some(im) = vocab.item_meta.get(iid) else {
                return false;
            };
            if im.is_consumable || im.is_component || is_tacticians_team_size_item(iid) {
                return false;
            }
            if let Some(tr) = im.grants_trait.as_deref() {
                let cnt = full_board_traits.get(tr).copied().unwrap_or(0);
                let (tier, deficit) = vocab.trait_active_tier_and_deficit(tr, cnt);
                let (tier_plus, _) = vocab.trait_active_tier_and_deficit(tr, cnt + 1);
                if view.stage >= 3 && cnt == 0 && tier_plus == 0 {
                    return true;
                }
                if view.stage >= 4 && tier == 0 && tier_plus == 0 && deficit >= 2 {
                    return true;
                }
                return false;
            }
            if board_count == 0 {
                return false;
            }
            let mut best_team_fit = f32::NEG_INFINITY;
            for bs in 0..BLUE_BOARD_SLOTS {
                let Some(bu) = slot_units[bs] else { continue };
                if bu.is_summon {
                    continue;
                }
                let f = vocab.score_item_fit(iid, &bu.champion_id, &[]);
                if f > best_team_fit {
                    best_team_fit = f;
                }
            }
            view.stage >= 3 && best_team_fit < -1.5
        };

        let reforger_slot = view.items.iter().find_map(|it| {
            let s = it.slot as usize;
            if s < 15 && is_reforger_item(&it.item_id) && mask[MASK_ITEM_SRC_OFFSET + s] == 1 {
                Some(it.slot)
            } else {
                None
            }
        });

        if let Some(ref_islot) = reforger_slot {
            let row_base = MASK_ITEM_DST_OFFSET + (ref_islot as usize) * UNIT_SLOTS;
            let mut best_reforge_target: Option<(f32, u8)> = None;
            for uslot in 0..UNIT_SLOTS {
                if mask[row_base + uslot] != 1 {
                    continue;
                }
                let Some(u) = slot_units[uslot] else { continue };
                if u.items.is_empty() {
                    continue;
                }
                let all_bad_on_unit = u.items.iter().all(|iid| {
                    !vocab.is_component(iid)
                        && (is_dead_or_unusable_item(iid)
                            || vocab.score_item_fit(iid, &u.champion_id, &[]) < -2.2)
                });
                if all_bad_on_unit {
                    let bench_pref = if uslot >= BLUE_BOARD_SLOTS { 10.0 } else { 0.0 };
                    let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
                    let sc = bench_pref + (6u8.saturating_sub(cost)) as f32 - (u.items.len() as f32);
                    if best_reforge_target.is_none_or(|(bs, _)| sc > bs) {
                        best_reforge_target = Some((sc, uslot as u8));
                    }
                }
            }
            if let Some((_, uslot)) = best_reforge_target {
                return Some(MacroAction::ApplyItemOrConsumable {
                    item_slot: ref_islot,
                    unit_slot: uslot,
                });
            }

            // Stage dead inventory item onto an empty-item bench fodder unit so next step reforges it.
            if view.items.len() <= 13 {
                for it in &view.items {
                    let islot = it.slot as usize;
                    if islot >= 15
                        || it.slot == ref_islot
                        || mask[MASK_ITEM_SRC_OFFSET + islot] != 1
                        || !is_dead_or_unusable_item(&it.item_id)
                    {
                        continue;
                    }
                    let item_row = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS;
                    for uslot in (BLUE_BOARD_SLOTS..UNIT_SLOTS).chain(0..BLUE_BOARD_SLOTS) {
                        if mask[item_row + uslot] != 1 {
                            continue;
                        }
                        let Some(u) = slot_units[uslot] else { continue };
                        let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
                        if u.items.is_empty() && (uslot >= BLUE_BOARD_SLOTS || cost <= 2) {
                            return Some(MacroAction::ApplyItemOrConsumable {
                                item_slot: it.slot,
                                unit_slot: uslot as u8,
                            });
                        }
                    }
                }
            }
        }
    }

    // 4b. Sell benched Stage 4+ low-cost item holders, stale Stage 4+ 1-costs, or stray excess copies
    //     when board is already full (frees items for 4/5-cost carries + gold + bench slots).
    if mask[MASK_ACTION_TYPE_OFFSET + 5] == 1 && board_count >= team_cap && bench_count > 0 {
        let mut sell_candidate: Option<(f32, u8)> = None;
        for s in BLUE_BOARD_SLOTS..UNIT_SLOTS {
            if mask[MASK_SELL_SLOT_OFFSET + s] != 1 {
                continue;
            }
            let Some(u) = slot_units[s] else { continue };
            let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
            let own = ownership
                .get(u.champion_id.as_str())
                .copied()
                .unwrap_or_default();

            // (i) Benched low-cost item holder in Stage 4+ (or 3-6+) when a carry on board can take items.
            let is_benched_item_holder = !is_reroll
                && ((view.stage >= 4 && cost <= 2) || (view.stage == 3 && view.round_num >= 6 && cost == 1))
                && u.star < 3
                && !u.items.is_empty()
                && has_high_cost_item_slot_on_board
                && view.items.len() + u.items.len() <= 14;

            // (ii) Any benched 1-cost in Stage 4+ outside Reroll (never re-bought in Stage 4+).
            let is_stale_stage4_one_cost =
                !is_reroll && view.stage >= 4 && cost == 1 && u.star < 3;

            // (iii) Stray 1* copy of a champion we already 2-starred (outside Reroll, cost <= 3, star2 == 1).
            let is_stray_extra_copy = !is_reroll
                && u.star == 1
                && own.star2 == 1
                && own.star3 == 0
                && cost <= 3;

            // (iv) Stray 2* duplicate on bench of a 1/2-cost we already have 2* on board (outside Reroll).
            let is_stray_dup_two_star = !is_reroll
                && view.stage >= 3
                && u.star == 2
                && own.star2 >= 2
                && cost <= 2;

            if is_benched_item_holder
                || is_stale_stage4_one_cost
                || is_stray_extra_copy
                || is_stray_dup_two_star
            {
                let priority = if is_benched_item_holder {
                    100.0 + (u.items.len() as f32) * 10.0
                } else if is_stale_stage4_one_cost {
                    50.0 + (u.items.len() as f32) * 5.0
                } else {
                    30.0
                };
                if sell_candidate.is_none_or(|(bp, _)| priority > bp) {
                    sell_candidate = Some((priority, s as u8));
                }
            }
        }
        if let Some((_, slot)) = sell_candidate {
            return Some(MacroAction::SellSlot(slot));
        }
    }

    // 5. Equip items (v2): recipe-lookahead crafting + role/damage-type fit + carry/tank 3-item stacking.
    if mask[MASK_ACTION_TYPE_OFFSET + 7] == 1 && board_count > 0 {
        // Identify primary carry & primary tank on board to concentrate core 3-item loadouts cleanly.
        let mut primary_carry_slot: Option<usize> = None;
        let mut best_carry_rank = -1e9f32;
        let mut primary_tank_slot: Option<usize> = None;
        let mut best_tank_rank = -1e9f32;
        for uslot in 0..BLUE_BOARD_SLOTS {
            let Some(u) = slot_units[uslot] else { continue };
            if u.is_summon {
                continue;
            }
            let Some(cm) = vocab.champ_meta.get(&u.champion_id) else {
                continue;
            };
            let base_rank = (cm.cost as f32) * 3.0
                + (u.star as f32) * 4.0
                + (u.items.len() as f32) * 1.5
                + focus_bonus(&u.champion_id) * 0.5;
            if cm.role == RoleKey::Tank {
                if base_rank > best_tank_rank {
                    best_tank_rank = base_rank;
                    primary_tank_slot = Some(uslot);
                }
            } else {
                let carry_r = base_rank
                    + if cm.scaling.is_ranged_carry || cm.scaling.is_assassin {
                        2.5
                    } else {
                        0.0
                    };
                if carry_r > best_carry_rank {
                    best_carry_rank = carry_r;
                    primary_carry_slot = Some(uslot);
                }
                if cm.role == RoleKey::Fighter && primary_tank_slot.is_none() && base_rank > best_tank_rank {
                    best_tank_rank = base_rank;
                    primary_tank_slot = Some(uslot);
                }
            }
        }

        // Collect all inventory components for 2-step bench recipe lookahead.
        let inv_components: Vec<(usize, &str)> = view
            .items
            .iter()
            .filter_map(|it| {
                let s = it.slot as usize;
                if s < 15 && vocab.is_component(&it.item_id) {
                    Some((s, it.item_id.as_str()))
                } else {
                    None
                }
            })
            .collect();

        let mut best_equip: Option<(f32, u8, u8)> = None;
        for it in &view.items {
            let islot = it.slot as usize;
            if islot >= 15 || mask[MASK_ITEM_SRC_OFFSET + islot] != 1 {
                continue;
            }
            if is_remover_item(&it.item_id) || is_reforger_item(&it.item_id) {
                continue;
            }
            let is_dup = is_full_duplicator_item(&it.item_id)
                || is_lesser_duplicator_item(&it.item_id)
                || is_tiny_duplicator_item(&it.item_id);
            let row_base = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS;

            for uslot in 0..BLUE_BOARD_SLOTS {
                if mask[row_base + uslot] != 1 {
                    continue;
                }
                let Some(u) = slot_units[uslot] else { continue };
                let Some(cm) = vocab.champ_meta.get(&u.champion_id) else {
                    continue;
                };
                let own = ownership
                    .get(u.champion_id.as_str())
                    .copied()
                    .unwrap_or_default();

                if is_dup {
                    let completes_2 = own.makes_two_star();
                    let completes_3 = own.makes_three_star();
                    if !completes_2 && !completes_3 {
                        continue;
                    }
                    if is_full_duplicator_item(&it.item_id)
                        && !is_reroll
                        && cm.cost <= 2
                        && view.hp > 30
                    {
                        continue;
                    }
                    let dup_score = if completes_3 { 45.0 } else { 28.0 }
                        + (cm.cost as f32) * 4.5
                        + (u.star as f32) * 3.0;
                    if best_equip.is_none_or(|(bs, _, _)| dup_score > bs) {
                        best_equip = Some((dup_score, it.slot, uslot as u8));
                    }
                    continue;
                }

                let im = vocab.item_meta.get(&it.item_id);
                let is_comp = im.is_some_and(|m| m.is_component);
                let existing_comp = if is_comp {
                    u.items.iter().find(|ex| vocab.is_component(ex)).map(String::as_str)
                } else {
                    None
                };
                let will_craft = existing_comp.is_some();

                // Recipe Lookahead: evaluate actual crafted result (or best 2-step bench pair craft!).
                let (effective_fit, pair_lookahead_bonus) = if let Some(ex_c) = existing_comp {
                    if let Some(crafted_id) = vocab.craft_result(ex_c, &it.item_id) {
                        let fit = vocab.score_item_fit(crafted_id, &u.champion_id, &u.items);
                        (fit, 0.0f32)
                    } else {
                        (-25.0, 0.0f32)
                    }
                } else if is_comp {
                    let single_fit = vocab.score_item_fit(&it.item_id, &u.champion_id, &u.items);
                    let mut best_pair_fit = f32::NEG_INFINITY;
                    for &(other_slot, other_id) in &inv_components {
                        if other_slot == islot {
                            continue;
                        }
                        if let Some(crafted_id) = vocab.craft_result(&it.item_id, other_id) {
                            let f = vocab.score_item_fit(crafted_id, &u.champion_id, &u.items);
                            if f > best_pair_fit {
                                best_pair_fit = f;
                            }
                        }
                    }
                    if best_pair_fit > 2.5 {
                        (best_pair_fit * 0.85, 6.5)
                    } else {
                        (single_fit, 0.0)
                    }
                } else {
                    (vocab.score_item_fit(&it.item_id, &u.champion_id, &u.items), 0.0)
                };

                // Strict role-mismatch guard: hold components rather than crafting/slamming mismatches!
                if is_comp {
                    if will_craft && effective_fit < -3.0 && view.hp > 25 {
                        continue;
                    }
                    if !will_craft && pair_lookahead_bonus <= 0.0 {
                        // Do not slam loose mismatched or unneeded components before Stage 4 / panic
                        let low_fit = effective_fit < 0.8;
                        let early_hold = (view.stage <= 2 && view.items.len() < 4)
                            || (view.stage == 3 && view.items.len() < 5 && view.hp > 45 && profile.slam_item_bias < 0.92);
                        if low_fit || early_hold {
                            continue;
                        }
                    }
                }

                // Emblem breakpoint bonus
                let emblem_bonus = if let Some(tr) = vocab.item_grants_trait(&it.item_id) {
                    let prev = full_board_traits.get(tr).copied().unwrap_or(0);
                    let (tb, _) = vocab.trait_active_tier_and_deficit(tr, prev);
                    let (ta, _) = vocab.trait_active_tier_and_deficit(tr, prev + 1);
                    if ta > tb { 8.0 } else if prev > 0 { 3.0 } else { 0.5 }
                } else {
                    0.0
                };

                let cost_weight = if view.stage >= 4 && !is_reroll {
                    match cm.cost {
                        1 => -9.0,
                        2 => 0.5,
                        3 => 8.5,
                        4 => 16.0,
                        _ => 19.5,
                    }
                } else if view.stage == 3 && !is_reroll {
                    match cm.cost {
                        1 => -2.0,
                        2 => 3.0,
                        3 => 8.0,
                        4 => 13.5,
                        _ => 16.5,
                    }
                } else {
                    (cm.cost as f32) * 2.5
                };
                let dup_unit_pen = if own.on_board >= 2 { -15.0 } else { 0.0 };
                let star_bonus = if view.stage >= 4 && !is_reroll && cm.cost == 1 {
                    (u.star as f32) * 1.5
                } else {
                    (u.star as f32) * 4.2
                };

                // Concentrate 3-item loadouts on Primary Carry (for offensive items) & Primary Tank (for tank items)
                let primary_bonus = if effective_fit > 1.0 {
                    if primary_carry_slot == Some(uslot) || primary_tank_slot == Some(uslot) {
                        4.5 + (u.items.len() as f32) * 2.2
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let score = star_bonus
                    + cost_weight
                    + focus_bonus(&u.champion_id) * 0.7
                    + dup_unit_pen
                    + effective_fit * 2.6
                    + pair_lookahead_bonus
                    + primary_bonus
                    + emblem_bonus
                    + if will_craft && effective_fit >= 0.0 { 9.5 } else { 0.0 }
                    + if !is_comp {
                        6.5
                    } else {
                        0.5 + 1.5 * profile.slam_item_bias
                    };

                // For completed items, still equip even if fallback is suboptimal when no better unit exists,
                // except refuse blatantly negative single-component slams.
                if is_comp && !will_craft && score < 4.0 && view.hp > 25 {
                    continue;
                }
                if best_equip.is_none_or(|(bs, _, _)| score > bs) {
                    best_equip = Some((score, it.slot, uslot as u8));
                }
            }
        }
        if let Some((_, item_slot, unit_slot)) = best_equip {
            return Some(MacroAction::ApplyItemOrConsumable {
                item_slot,
                unit_slot,
            });
        }
    }

    // 6. Compute stage-round economy floor, target level, and roll-down windows.
    let panic_hp = (28.0 + profile.aggression * 18.0) as i16;
    let is_panic = view.hp <= panic_hp;
    let target_level = target_level_for_round(view, profile, is_reroll);
    let xp_gold_needed = gold_to_next_level(view.xp_to_next);

    let is_stage32_stabilize = !is_reroll
        && view.stage == 3
        && view.round_num == 2
        && view.level >= 6
        && (view.hp <= 75 || board_avg_star < 1.55);
    let is_stage41_transition = !is_reroll && view.stage == 4 && view.round_num == 1;
    let is_stage42_rolldown = view.stage == 4 && view.round_num == 2;
    let is_stage45_stabilize = !is_reroll
        && view.stage == 4
        && view.round_num == 5
        && view.level >= 8
        && board_45_star2_count == 0;
    let is_stage51_rolldown = view.stage == 5 && view.round_num == 1;

    // Effective economy floor for normal (non-rolldown) purchases & leveling.
    let base_econ_floor: i32 = if view.stage <= 1 || is_panic {
        0
    } else if view.stage == 2 {
        if view.round_num <= 3 {
            if profile.aggression >= 0.78 || matches!(profile.style, HeuristicStyle::ExploiterRush)
            {
                10
            } else {
                20
            }
        } else if is_reroll || matches!(profile.style, HeuristicStyle::StandardEcon) {
            34
        } else if matches!(profile.style, HeuristicStyle::ExploiterRush) {
            20
        } else {
            28
        }
    } else if view.stage == 3 {
        if is_reroll {
            profile.econ_target_gold.clamp(34, 50)
        } else if view.round_num == 2 {
            profile.econ_target_gold.clamp(22, 36)
        } else if matches!(profile.style, HeuristicStyle::ExploiterRush) {
            profile.econ_target_gold.max(28)
        } else {
            // Save real 40-46g econ through Stage 3-3..3-7 so bots enter Stage 4-1/4-2 rich!
            profile.econ_target_gold.max(42)
        }
    } else if view.stage == 4 {
        if is_stage42_rolldown && (!is_reroll || view.level >= 7 || view.hp <= 65) {
            8
        } else if is_stage41_transition {
            // Preserve ~32g floor on 4-1 so bots enter 4-2 with ~40-48g for Level 8 / 4-2 roll-down!
            32
        } else if is_stage45_stabilize {
            14
        } else if is_reroll {
            profile.econ_target_gold.clamp(24, 42)
        } else {
            profile.econ_target_gold.clamp(22, 34)
        }
    } else if is_stage51_rolldown || view.stage >= 6 {
        8
    } else {
        profile.econ_target_gold.clamp(16, 30)
    };

    // Helper: evaluate a shop card and return `Some((score, is_urgent_before_xp))` if worth buying.
    let evaluate_shop_slot = |sv_slot: usize| -> Option<(f32, bool)> {
        let sv = view.shop.iter().find(|x| x.slot as usize == sv_slot)?;
        if mask[MASK_BUY_SHOP_OFFSET + sv_slot] != 1 {
            return None;
        }
        let cid = sv.champion_id.as_deref()?;
        let cm = vocab.champ_meta.get(cid)?;
        let own = ownership.get(cid).copied().unwrap_or_default();
        let cost = sv.cost.max(cm.cost) as i32;
        let f_bonus = focus_bonus(cid);

        // Never buy beyond 3-star!
        if own.star3 > 0 {
            return None;
        }

        // ROOT CAUSE 1 FIX: Stop buying 4th-6th copies of already-2* 1/2-costs outside Reroll!
        if own.star2 >= 1 {
            if !is_reroll {
                if cm.cost <= 2 {
                    return None;
                }
                if cm.cost == 3 {
                    // Only finish 3* 3-cost if already holding 2x 2* (6+ copies) with safe econ.
                    if own.star2 < 2 || (view.gold - cost) < base_econ_floor + 10 {
                        return None;
                    }
                } else {
                    // 4/5-cost: only chase 3* if already holding 2x 2* OR Stage 5+ rich.
                    if own.star2 < 2
                        && !(view.stage >= 5 && (view.gold - cost) >= base_econ_floor + 16)
                    {
                        return None;
                    }
                }
            } else {
                // Reroll style: only chase 3* for genuine carry targets (cost 2/3, or focus/itemized
                // 1-cost in Stage <= 4 with active board presence). Never blindly hoard random 1-costs.
                let valid_3star_target = match cm.cost {
                    1 => {
                        view.stage <= 4
                            && own.on_board > 0
                            && (own.has_items || f_bonus > 0.0 || own.star2 >= 2)
                    }
                    2 | 3 => own.on_board > 0 || own.star2 >= 2 || f_bonus > 0.0,
                    _ => own.star2 >= 2 || view.stage >= 5,
                };
                if !valid_3star_target {
                    return None;
                }
            }
        }

        let need_unit = board_count + bench_count < team_cap;

        // Hard Stage 4+ filter on 1-costs outside Reroll (unless emergency empty board slot).
        if !is_reroll && view.stage >= 4 && cm.cost == 1 && !need_unit {
            return None;
        }

        // Stage 3 filter on 1-costs outside Reroll: stop buying new 1-costs, only finish an
        // immediate on-board 2* early in Stage 3.
        if !is_reroll && view.stage == 3 && cm.cost == 1 && !need_unit {
            let early_board_2star =
                view.round_num <= 2 && own.makes_two_star() && own.on_board > 0;
            if !early_board_2star {
                return None;
            }
        }

        // Compute true trait synergy & whether adding this distinct champion activates a breakpoint!
        let already_on_board = full_board_champs.contains(cid);
        let mut synergy_hits = 0u32;
        let mut activates_tier = false;
        if !already_on_board {
            for t in &cm.traits {
                let prev = full_board_traits.get(t.as_str()).copied().unwrap_or(0);
                if prev > 0 {
                    synergy_hits += 1;
                    let (tb, _) = vocab.trait_active_tier_and_deficit(t, prev);
                    let (ta, _) = vocab.trait_active_tier_and_deficit(t, prev + 1);
                    if ta > tb {
                        activates_tier = true;
                    }
                }
            }
        } else {
            // Already on board: still acknowledge synergy when upgrading it!
            for t in &cm.traits {
                if full_board_traits.get(t.as_str()).copied().unwrap_or(0) > 0 {
                    synergy_hits += 1;
                }
            }
        }

        let makes_2star = own.makes_two_star();
        let makes_3star = own.makes_three_star();
        let is_pair_start = own.star1 == 1 && own.star2 == 0;
        let is_reroll_chase = is_reroll && own.star2 >= 1;

        // Bench pressure guard (prevents SellSlot <-> BuyShop oscillation at bench >= 7).
        if bench_count >= 7 && !makes_2star && !makes_3star && !need_unit {
            if view.stage >= 4 && cm.cost < 4 {
                return None;
            }
            if view.stage == 3 && cm.cost < 3 {
                return None;
            }
            if view.stage <= 2 && !is_pair_start {
                return None;
            }
        }

        // Stage 4+ filter on 2-costs outside Reroll: only buy to finish an on-board 2*, or a
        // focused/breakpoint trait-bot when we still have bench space & gold.
        if !is_reroll && view.stage >= 4 && cm.cost == 2 && !need_unit {
            let useful_2cost = (makes_2star && own.on_board > 0)
                || (own.total_copies == 0
                    && (activates_tier || f_bonus > 0.0)
                    && board_1_cost_count > 0
                    && bench_count < 6);
            if !useful_2cost {
                return None;
            }
        }

        // Stage 4+ filter on 3-costs outside Reroll: buy upgrades, pairs, focus/synergy carries,
        // or replacements while we still have 1-costs on board.
        if !is_reroll && view.stage >= 4 && cm.cost == 3 && !need_unit {
            let useful_3cost = makes_2star
                || (is_pair_start && (own.on_board > 0 || synergy_hits > 0 || f_bonus > 0.0))
                || (own.total_copies == 0
                    && (activates_tier || f_bonus > 0.0 || board_1_cost_count > 0)
                    && bench_count < 6);
            if !useful_3cost {
                return None;
            }
        }

        // Stage 4+ focus discipline on 4-costs: once we already own 3 distinct 4/5-costs, focus
        // gold on upgrading owned carries to 2* (or hitting Level 8) rather than buying 6+ 1*s.
        if view.stage >= 4
            && cm.cost == 4
            && own.total_copies == 0
            && distinct_45_owned.len() >= 3
            && !activates_tier
            && f_bonus <= 0.0
            && board_1_cost_count == 0
        {
            return None;
        }

        let afford_above_floor = (view.gold - cost) >= base_econ_floor;
        let relax_floor = (base_econ_floor - 10).max(0);
        let afford_relaxed = (view.gold - cost) >= relax_floor;
        let in_active_rolldown =
            is_stage42_rolldown || is_stage51_rolldown || is_stage45_stabilize || is_panic;

        let want_buy = if need_unit || view.stage <= 1 {
            true
        } else if makes_2star || makes_3star {
            // Immediate 2*/3* star-up is almost always worth buying!
            if !is_reroll && view.stage >= 4 && cm.cost <= 2 {
                afford_above_floor
            } else {
                true
            }
        } else if cm.cost >= 5 && view.stage >= 4 {
            // 5-costs in Stage 4+: grab aggressively during roll-downs, upgrades, or above relaxed econ.
            in_active_rolldown
                || is_pair_start
                || distinct_45_owned.len() < 3
                || afford_relaxed
        } else if cm.cost == 4 && view.stage >= 4 {
            // 4-costs in Stage 4+: prioritize pairs & core carries during roll-downs; on 4-3..4-7
            // recovery rounds while still Level 7, preserve econ to hit Level 8 first!
            if !in_active_rolldown
                && !is_stage41_transition
                && !is_reroll
                && view.level < 8
                && board_45_cost_count >= 2
                && !is_pair_start
            {
                afford_above_floor && (f_bonus > 0.0 || activates_tier)
            } else {
                is_pair_start
                    || (in_active_rolldown && (f_bonus > 0.0 || activates_tier || distinct_45_owned.len() < 3))
                    || (is_stage41_transition && (f_bonus > 0.0 || distinct_45_owned.len() < 2))
                    || afford_above_floor
            }
        } else if cm.cost >= 4 && view.stage == 3 {
            // Early Stage 3 4-cost hit: buy if focus/synergy or afford above floor (preserve Stage 3 econ!).
            (f_bonus > 0.0 && afford_relaxed) || afford_above_floor
        } else if is_reroll_chase {
            afford_above_floor || is_stage42_rolldown || is_panic
        } else if is_pair_start {
            if view.stage == 2 {
                afford_relaxed || view.round_num <= 3
            } else if cm.cost >= 3 {
                afford_relaxed || is_stage42_rolldown || is_panic
            } else {
                is_reroll && afford_relaxed
            }
        } else if f_bonus > 0.0 && (view.stage <= 3 || cm.cost >= 3) {
            if view.stage == 3 && view.round_num >= 3 && !is_reroll {
                afford_above_floor
            } else {
                afford_relaxed
            }
        } else if view.stage == 2 {
            // Stage 2: build board + synergy without wrecking 20-30g interest.
            (board_count < team_cap)
                || (afford_above_floor && (synergy_hits > 0 || cm.cost >= 2))
        } else {
            afford_above_floor && (activates_tier || synergy_hits > 0 || cm.cost >= 3)
        };

        if !want_buy {
            return None;
        }

        // Score the buy cleanly (higher-cost carries & real star-ups beat everything else!).
        let cost_score = if view.stage >= 4 && !is_reroll {
            match cm.cost {
                1 => 1.0,
                2 => 4.5,
                3 => 10.5,
                4 => 19.0,
                _ => 24.5,
            }
        } else if view.stage == 3 && !is_reroll {
            match cm.cost {
                1 => 2.0,
                2 => 5.5,
                3 => 10.0,
                4 => 16.5,
                _ => 21.0,
            }
        } else {
            (cm.cost as f32) * (2.2 + 0.6 * profile.aggression)
        };

        let upgrade_score = if makes_3star {
            42.0
        } else if makes_2star {
            16.0 + (cm.cost as f32) * 5.0
        } else if is_pair_start {
            6.5 + (cm.cost as f32) * 2.4
        } else if is_reroll_chase {
            8.0 + (own.star2 as f32) * 6.0 + (own.star1 as f32) * 3.0
        } else {
            0.0
        };

        let trait_score =
            (synergy_hits as f32) * 2.4 + if activates_tier { 5.5 } else { 0.0 };

        let score = cost_score
            + upgrade_score
            + trait_score
            + f_bonus * 1.15
            + if need_unit { 12.0 } else { 0.0 };

        // Urgent buys execute BEFORE BuyXp so a rare 4/5-cost upgrade or core carry isn't lost if
        // BuyXp spends down to 0-2g; speculative buys wait until AFTER BuyXp!
        let urgent_before_xp = need_unit
            || makes_3star
            || (makes_2star && (cm.cost >= 3 || view.stage <= 2 || is_reroll))
            || (cm.cost >= 4 && view.stage >= 4 && (is_pair_start || cm.cost >= 5))
            || (cm.cost >= 4 && view.stage >= 4 && (is_stage42_rolldown || is_stage51_rolldown));

        Some((score, urgent_before_xp))
    };

    // 6a. Urgent high-value buys BEFORE BuyXp (star-ups, emergency units, Stage 4+ 4/5-cost hits).
    if mask[MASK_ACTION_TYPE_OFFSET] == 1 {
        let mut best_urgent: Option<(f32, u8)> = None;
        for sv in &view.shop {
            let s = sv.slot as usize;
            if s >= SHOP_SLOTS {
                continue;
            }
            if let Some((sc, true)) = evaluate_shop_slot(s) {
                if best_urgent.is_none_or(|(bs, _)| sc > bs) {
                    best_urgent = Some((sc, sv.slot));
                }
            }
        }
        if let Some((_, slot)) = best_urgent {
            return Some(MacroAction::BuyShop(slot));
        }
    }

    // 6b. If bench is completely full (9/9) AND an urgent higher-tier shop card exists that we
    //     can afford (except for full bench), sell the strictly lower-cost bench unit to make room!
    if mask[MASK_ACTION_TYPE_OFFSET + 5] == 1
        && bench_count >= 9
        && board_count >= team_cap
    {
        let mut best_shop_cost = 0u8;
        for sv in &view.shop {
            if !sv.purchased {
                if let Some(cid) = sv.champion_id.as_deref() {
                    if let Some(cm) = vocab.champ_meta.get(cid) {
                        let c = sv.cost.max(cm.cost);
                        if view.gold >= c as i32 && c > best_shop_cost {
                            best_shop_cost = c;
                        }
                    }
                }
            }
        }
        if best_shop_cost >= 3 {
            let mut cheapest_bench: Option<(u8, f32, u8)> = None;
            for s in BLUE_BOARD_SLOTS..UNIT_SLOTS {
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 {
                    continue;
                }
                let Some(u) = slot_units[s] else { continue };
                let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
                if cost < best_shop_cost && u.star < 3 {
                    let val = unit_inherent_value(vocab, u, view.stage, is_reroll);
                    if cheapest_bench
                        .is_none_or(|(bc, bv, _)| cost < bc || (cost == bc && val < bv))
                    {
                        cheapest_bench = Some((cost, val, s as u8));
                    }
                }
            }
            if let Some((_, _, slot)) = cheapest_bench {
                return Some(MacroAction::SellSlot(slot));
            }
        }
    }

    // 7. Buy XP BEFORE speculative buys & BEFORE RefreshShop!
    //    Enforces realistic TFT leveling intervals (2-1 L4, 2-5 L5, 3-2 L6, 3-6/3-7/4-1 L7, 4-1/4-2/4-5 L8, 5-x L9)
    //    and prevents "going 8 with 0 gold" half-leveling traps during roll-down rounds!
    if mask[MASK_ACTION_TYPE_OFFSET + 2] == 1 && view.level < target_level {
        let want_xp = if view.xp_to_next <= 4 && (view.gold >= 4) && view.stage >= 2 {
            // 1 click from leveling up: always finish the level!
            true
        } else if view.stage == 2 {
            if view.round_num == 1 && target_level >= 4 {
                view.gold >= 4 && xp_gold_needed <= 8
            } else if view.round_num == 5 && target_level >= 5 {
                view.gold - 4 >= 12 || view.gold >= xp_gold_needed + 10
            } else {
                (view.gold - 4) >= base_econ_floor
            }
        } else if view.stage == 3 {
            if view.round_num == 2 && view.level < 6 {
                // Universal Stage 3-2 Level 6 interval!
                view.gold >= xp_gold_needed + 8 || (view.gold - 4) >= 12
            } else if view.round_num >= 6 && !is_reroll && view.level < 7 {
                // Stage 3-6 / 3-7 Wolves: push Level 7 cleanly!
                let floor = if view.round_num >= 7 { 12 } else { 22 };
                (view.gold - 4) >= floor || view.gold >= xp_gold_needed + 14
            } else if view.round_num >= 7 && !is_reroll && view.level == 7 {
                // Stage 3-7 Wolves excess XP pump above 46g to set up clean Stage 4-1/4-2 Level 8!
                (view.gold - 4) >= 46
            } else {
                (view.gold - 4) >= base_econ_floor
            }
        } else if view.stage == 4 {
            if view.level < 7 {
                // Never stay Level 6 in Stage 4 if we can hit Level 7!
                view.gold >= 4 && (is_panic || !is_reroll || (view.gold - 4) >= 10)
            } else if view.level == 7 && !is_reroll {
                if view.round_num == 1 {
                    // 4-1 Fast-8: push Level 8 on 4-1 when economy permits hitting 8 with >= 10-14g
                    // left (starts 4-2 at Level 8 with >= 18-24g for a crisp Level 8 roll-down!),
                    // OR pump excess above 48g so 4-2 Level 8 + roll-down is guaranteed!
                    let fast8_buf = if matches!(
                        profile.style,
                        HeuristicStyle::TempoAggressive | HeuristicStyle::ExploiterRush
                    ) || profile.aggression >= 0.80
                    {
                        10
                    } else {
                        14
                    };
                    view.gold >= xp_gold_needed + fast8_buf || (view.gold - 4) >= 48
                } else if view.round_num == 2 {
                    // 4-2 Augment Roll-Down: push Level 8 if we can reach 8 with >= 8g left
                    // to roll at Level 8; otherwise DO NOT half-level — roll at Level 7 instead!
                    view.gold >= xp_gold_needed + 8
                } else {
                    // 4-3..4-7: prioritize hitting Level 8 cleanly before Stage 5!
                    (view.gold - 4) >= 16
                        || view.gold >= xp_gold_needed + 6
                        || (is_panic && view.gold >= xp_gold_needed + 4)
                }
            } else {
                (view.gold - 4) >= base_econ_floor
            }
        } else if view.stage == 5 {
            if view.level < 8 {
                view.gold >= xp_gold_needed + 4 || (view.gold - 4) >= 8
            } else if view.level == 8 {
                // Level 9 cap-out: only push 9 if rich enough to keep rolling / buying 5-costs.
                view.gold >= xp_gold_needed + 14 || (view.gold - 4) >= 34
            } else {
                (view.gold - 4) >= base_econ_floor
            }
        } else {
            (view.gold - 4) >= base_econ_floor || view.gold >= xp_gold_needed + 12
        };

        if want_xp {
            return Some(MacroAction::BuyXp);
        }
    }

    // 8. Secondary (non-urgent) shop purchases AFTER BuyXp.
    if mask[MASK_ACTION_TYPE_OFFSET] == 1 {
        let mut best_buy: Option<(f32, u8)> = None;
        for sv in &view.shop {
            let s = sv.slot as usize;
            if s >= SHOP_SLOTS {
                continue;
            }
            if let Some((sc, _)) = evaluate_shop_slot(s) {
                if best_buy.is_none_or(|(bs, _)| sc > bs) {
                    best_buy = Some((sc, sv.slot));
                }
            }
        }
        if let Some((_, slot)) = best_buy {
            return Some(MacroAction::BuyShop(slot));
        }
    }

    // 9. Disciplined RefreshShop driven by Stage 3-2 / 4-1 / 4-2 / 5-1 roll-down windows,
    //    Reroll slow-roll, and low-HP desperation.
    if mask[MASK_ACTION_TYPE_OFFSET + 1] == 1 {
        let use_free = view.free_rerolls > 0;
        let should_roll = if use_free {
            true
        } else if view.stage <= 2 {
            // Never bleed gold rolling in Stage 1-2; save for Level 6/7/8!
            false
        } else if is_reroll {
            // Authentic Reroll slow-roll at Level 6/7 + 4-2/5-1 stabilization.
            let roll_floor = if is_panic {
                4
            } else if is_stage42_rolldown {
                if view.hp <= 75 || view.level >= 7 { 8 } else { 20 }
            } else if is_stage51_rolldown || view.stage >= 6 {
                8
            } else {
                profile.econ_target_gold.clamp(30, 50)
            };
            let need_more_upgrades = board_avg_star < 2.3 || board_1_cost_count >= 2;
            view.level >= 5 && need_more_upgrades && (view.gold - 2) >= roll_floor
        } else {
            // Non-reroll styles (`StandardEcon`, `TempoAggressive`, `CalibratedMeta`, `ExploiterRush`).
            if is_panic {
                // Low HP desperation: roll down to 4g to stabilize board immediately!
                view.gold >= 6
            } else if view.stage == 3 {
                if is_stage32_stabilize {
                    let s32_floor = if matches!(profile.style, HeuristicStyle::ExploiterRush) {
                        16
                    } else {
                        26
                    };
                    (view.gold - 2) >= s32_floor
                } else {
                    // Stage 3-3..3-7: save gold for Level 7 & Stage 4! Only burn overflow above 50g cap.
                    view.level >= 7 && (view.gold - 2) >= 52
                }
            } else if is_stage41_transition {
                // Stage 4-1: light stabilization roll above ~32g (or ~24g at Level 8) only while
                // lacking a 4/5-cost anchor or holding >= 3 one-costs — preserving ~40-46g
                // heading into the primary Stage 4-2 Augment Level 8 / roll-down!
                let needs_41_transition =
                    board_45_cost_count < 1 || board_1_cost_count >= 3 || board_avg_star < 1.50;
                let s41_floor = if view.level >= 8 { 24 } else { 32 };
                view.level >= 7 && needs_41_transition && (view.gold - 2) >= s41_floor
            } else if is_stage42_rolldown {
                // PRIMARY STAGE 4-2 ROLL-DOWN (post-Augment 3): actively roll down to 4..6g
                // (leaving room to buy 4-costs & rebuild for Level 8!) to hit 2* 3/4/5-cost carries!
                let board_capped =
                    board_45_star2_count >= 2 && board_45_cost_count >= 4 && board_1_cost_count == 0;
                let s42_floor = if matches!(
                    profile.style,
                    HeuristicStyle::TempoAggressive | HeuristicStyle::ExploiterRush
                ) {
                    4
                } else {
                    6
                };
                view.level >= 7 && !board_capped && (view.gold - 2) >= s42_floor
            } else if view.stage == 4 {
                if is_stage45_stabilize {
                    (view.gold - 2) >= 12
                } else if board_45_cost_count == 0 && view.level >= 7 {
                    (view.gold - 2) >= 16
                } else {
                    // Roll excess gold once at target level (Level 8).
                    view.level >= target_level && (view.gold - 2) >= base_econ_floor + 4
                }
            } else if is_stage51_rolldown {
                // Stage 5-1 Cap-Out Roll-Down!
                let board_capped = board_45_star2_count >= 3 && board_1_cost_count == 0;
                view.level >= 8 && !board_capped && (view.gold - 2) >= 6
            } else {
                // Stage 5-2+: roll down aggressively to cap out 2* 4/5-costs.
                let roll_floor = if view.stage >= 6 || view.level >= 9 {
                    6
                } else {
                    18
                };
                (view.gold - 2) >= roll_floor
            }
        };

        if should_roll {
            return Some(MacroAction::RefreshShop);
        }
    }

    // 10. Trim overflow bench units when bench is nearly full (`>= 8`).
    //     Strictly sells only units that `BuyShop` at `bench >= 7` will NOT re-buy -> zero loops!
    if mask[MASK_ACTION_TYPE_OFFSET + 5] == 1 && bench_count >= 8 && board_count >= team_cap {
        let mut weakest: Option<(f32, u8)> = None;
        for s in BLUE_BOARD_SLOTS..UNIT_SLOTS {
            if mask[MASK_SELL_SLOT_OFFSET + s] != 1 {
                continue;
            }
            let Some(u) = slot_units[s] else { continue };
            let cost = vocab.champ_meta.get(&u.champion_id).map_or(1, |c| c.cost);
            let own = ownership
                .get(u.champion_id.as_str())
                .copied()
                .unwrap_or_default();

            let sellable = if view.stage >= 4 && !is_reroll {
                // In Stage 4+ non-reroll, BuyShop at bench >= 7 ignores cost <= 3 non-upgrades.
                (cost <= 2 && u.star < 3) || (cost == 3 && u.star == 1 && own.total_copies == 1)
            } else if view.stage == 3 && !is_reroll {
                // In Stage 3 non-reroll, BuyShop at bench >= 7 ignores cost <= 2 non-upgrades.
                cost <= 2 && u.star == 1 && own.total_copies <= 2
            } else {
                u.star == 1 && own.total_copies == 1 && cost <= 3
            };

            if sellable {
                let sc = unit_inherent_value(vocab, u, view.stage, is_reroll)
                    + focus_bonus(&u.champion_id);
                if weakest.is_none_or(|(ws, _)| sc < ws) {
                    weakest = Some((sc, s as u8));
                }
            }
        }
        if let Some((_, slot)) = weakest {
            return Some(MacroAction::SellSlot(slot));
        }
    }

    if mask[MASK_ACTION_TYPE_OFFSET + 9] == 1 {
        return Some(MacroAction::EndPrepPhase);
    }

    MacroAction::first_legal_from_mask(mask)
}

fn score_modal_choice_profile(
    vocab: &SeasonVocab,
    kind: &str,
    choice_id: &str,
    view: &PublicPlayerView,
    profile: &OpponentProfile,
) -> f32 {
    match kind {
        "augment" => {
            if let Some(am) = vocab.augment_meta.get(choice_id) {
                let tier_bonus = (am.tier_code as f32) * 2.0;
                let stage_pref = match am.kind {
                    tft_schema::AugmentKind::Economy => {
                        let econ_w = (1.0 - profile.aggression) * 3.5;
                        if view.stage <= 2 {
                            3.5 + econ_w
                        } else if view.stage == 3 {
                            2.0 + econ_w * 0.7
                        } else {
                            1.0 + econ_w * 0.4
                        }
                    }
                    tft_schema::AugmentKind::Combat => {
                        let combat_w = profile.aggression * 3.5;
                        if view.stage >= 3 {
                            2.8 + combat_w
                        } else {
                            1.5 + combat_w
                        }
                    }
                    tft_schema::AugmentKind::RuleBreaker => 3.5 + profile.reroll_bias * 1.2,
                    tft_schema::AugmentKind::Trait => 3.2,
                };
                tier_bonus + stage_pref
            } else {
                1.0
            }
        }
        "anvil" => 5.0,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{MacroEnv, MacroEnvConfig};
    use crate::public_view::{compute_action_mask_from_public_view, ShopSlotView};
    use std::path::PathBuf;
    use tft_schema::SeasonDataPack;

    fn s19_data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
            .join("s19_19.1b")
    }

    fn load_s19_vocab() -> SeasonVocab {
        let pack = SeasonDataPack::load_from_dir(s19_data_dir()).expect("load s19 pack");
        SeasonVocab::from_pack(&pack).expect("build s19 vocab")
    }

    fn make_unit(
        uid: u32,
        champ: &str,
        star: u8,
        row: i8,
        col: i8,
        items: &[&str],
    ) -> BoardUnitView {
        BoardUnitView {
            unit_id: uid,
            champion_id: champ.to_string(),
            star,
            row,
            col,
            items: items.iter().map(|s| (*s).to_string()).collect(),
            hp_ratio: 1.0,
            mana_ratio: 0.0,
            team: "Blue".to_string(),
            casting: false,
            alive: true,
            permanent_stacks: 0,
            is_summon: false,
        }
    }

    fn base_stage42_view() -> PublicPlayerView {
        PublicPlayerView {
            self_seat: 1,
            phase: "prep".to_string(),
            stage_round: "4-2".to_string(),
            stage: 4,
            round_num: 2,
            prep_remaining_sec: 25.0,
            gold: 38,
            level: 7,
            xp_to_next: 44,
            streak: 0,
            hp: 64,
            free_rerolls: 0,
            shop_locked: false,
            shop: vec![],
            board: vec![
                make_unit(1, "TFT19_Olaf", 2, 4, 3, &["TFT_Item_Bloodthirster", "TFT_Item_InfinityEdge"]),
                make_unit(2, "TFT19_Lillia", 2, 4, 2, &[]),
                make_unit(3, "TFT19_Garen", 2, 4, 4, &[]),
                make_unit(4, "TFT19_Neeko", 2, 4, 1, &[]),
                make_unit(5, "TFT19_Mordekaiser", 2, 4, 5, &[]),
                make_unit(6, "TFT19_Sett", 2, 5, 3, &[]),
                make_unit(7, "TFT19_Lux", 2, 7, 0, &[]),
            ],
            bench: vec![],
            items: vec![],
            modal_choices: vec![],
            opponents: vec![],
            loot_orbs: vec![],
            candidate_opponents_mask: 0,
            active_traits: BTreeMap::new(),
            augments: vec![],
            placement_if_done: None,
        }
    }

    #[test]
    fn stage42_non_reroll_rejects_fourth_one_cost_copy_and_buys_four_cost() {
        let vocab = load_s19_vocab();
        let mut view = base_stage42_view();
        // Shop has a 4th copy of 2* 1-cost Olaf (slot 0) and a 4-cost Ahri (slot 1).
        view.shop = vec![
            ShopSlotView {
                slot: 0,
                champion_id: Some("TFT19_Olaf".to_string()),
                cost: 1,
                purchased: false,
            },
            ShopSlotView {
                slot: 1,
                champion_id: Some("TFT19_Ahri".to_string()),
                cost: 4,
                purchased: false,
            },
        ];
        let mask = compute_action_mask_from_public_view(&vocab, &view);
        let mut rng = MacroRng::new(101);

        for style in [
            HeuristicStyle::StandardEcon,
            HeuristicStyle::TempoAggressive,
            HeuristicStyle::CalibratedMeta,
            HeuristicStyle::ExploiterRush,
        ] {
            let prof = OpponentProfile::from_style(style);
            let act = choose_profile_action(&vocab, &view, &mask, &prof, &mut rng).unwrap();
            assert!(act.is_legal_in_mask(&mask));
            assert_eq!(
                act,
                MacroAction::BuyShop(1),
                "style {style:?} must buy 4-cost Ahri instead of 4th copy of 2* 1-cost Olaf"
            );
        }

        // Even with ONLY the 4th 1-cost copy in shop, non-reroll rolls down instead of buying it!
        view.shop[1].purchased = true;
        view.shop[1].champion_id = None;
        let mask2 = compute_action_mask_from_public_view(&vocab, &view);
        let prof = OpponentProfile::from_style(HeuristicStyle::CalibratedMeta);
        let act2 = choose_profile_action(&vocab, &view, &mask2, &prof, &mut rng).unwrap();
        assert!(act2.is_legal_in_mask(&mask2));
        assert_eq!(
            act2,
            MacroAction::RefreshShop,
            "Stage 4-2 non-reroll must RefreshShop instead of buying 4th 1-cost copy"
        );
    }

    #[test]
    fn stage42_four_cost_swaps_over_itemized_one_cost_and_sells_benched_holder() {
        let vocab = load_s19_vocab();
        let mut view = base_stage42_view();
        // Put a naked 1* 4-cost Ahri on bench slot 0 (unified slot 28).
        view.bench = vec![make_unit(10, "TFT19_Ahri", 1, -1, 0, &[])];
        let mask = compute_action_mask_from_public_view(&vocab, &view);
        let prof = OpponentProfile::from_style(HeuristicStyle::CalibratedMeta);
        let mut rng = MacroRng::new(202);

        let act = choose_profile_action(&vocab, &view, &mask, &prof, &mut rng).unwrap();
        assert!(act.is_legal_in_mask(&mask));
        match act {
            MacroAction::MoveOrSwapUnit { src, dst } => {
                assert_eq!(src as usize, BLUE_BOARD_SLOTS, "Ahri must swap in from bench 0");
                let swapped_out = view
                    .board
                    .iter()
                    .find(|u| u.unified_slot() == Some(dst as usize))
                    .expect("dst is a board unit");
                assert_eq!(
                    vocab.champ_meta[&swapped_out.champion_id].cost, 1,
                    "4-cost must replace a 1-cost unit on board (got {})",
                    swapped_out.champion_id
                );
            }
            other => panic!("expected MoveOrSwapUnit for 4-cost Ahri, got {other:?}"),
        }

        // Once the itemized 2* 1-cost Olaf is on bench and Ahri is on board, heuristic sells Olaf
        // to pop its items back into inventory for Ahri!
        view.board[0] = make_unit(10, "TFT19_Ahri", 1, 7, 6, &[]);
        view.bench = vec![make_unit(
            1,
            "TFT19_Olaf",
            2,
            -1,
            0,
            &["TFT_Item_Bloodthirster", "TFT_Item_InfinityEdge"],
        )];
        let mask_sell = compute_action_mask_from_public_view(&vocab, &view);
        let act_sell = choose_profile_action(&vocab, &view, &mask_sell, &prof, &mut rng).unwrap();
        assert!(act_sell.is_legal_in_mask(&mask_sell));
        assert_eq!(
            act_sell,
            MacroAction::SellSlot(BLUE_BOARD_SLOTS as u8),
            "must sell benched Stage 4+ 1-cost item holder to transfer items to 4-cost carry"
        );
    }

    #[test]
    fn deploy_prefers_distinct_champion_over_duplicate_board_copy() {
        let vocab = load_s19_vocab();
        let mut view = base_stage42_view();
        view.level = 8; // 7 units on board -> 1 empty board slot
        // Bench slot 0: duplicate 2* Olaf (already on board); Bench slot 1: distinct 1* 3-cost Ekko.
        view.bench = vec![
            make_unit(20, "TFT19_Olaf", 2, -1, 0, &[]),
            make_unit(21, "TFT19_Ekko", 1, -1, 1, &[]),
        ];
        let mask = compute_action_mask_from_public_view(&vocab, &view);
        let prof = OpponentProfile::from_style(HeuristicStyle::StandardEcon);
        let mut rng = MacroRng::new(303);

        let act = choose_profile_action(&vocab, &view, &mask, &prof, &mut rng).unwrap();
        assert!(act.is_legal_in_mask(&mask));
        match act {
            MacroAction::MoveOrSwapUnit { src, dst } => {
                assert_eq!(
                    src as usize,
                    BLUE_BOARD_SLOTS + 1,
                    "must deploy distinct Ekko (bench 1) rather than duplicate 2* Olaf (bench 0)"
                );
                assert!((dst as usize) < BLUE_BOARD_SLOTS);
            }
            other => panic!("expected MoveOrSwapUnit deploy, got {other:?}"),
        }
    }

    #[test]
    fn stage42_multi_room_opponent_progression_sanity() {
        let vocab = load_s19_vocab();
        let profiles = vec![
            OpponentProfile {
                style: HeuristicStyle::TempoAggressive,
                econ_target_gold: 25,
                aggression: 0.87,
                reroll_bias: 0.18,
                slam_item_bias: 0.95,
                board_focus: "Hitmaker".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::CalibratedMeta,
                econ_target_gold: 28,
                aggression: 0.83,
                reroll_bias: 0.28,
                slam_item_bias: 0.92,
                board_focus: "Choreographer".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::StandardEcon,
                econ_target_gold: 32,
                aggression: 0.77,
                reroll_bias: 0.19,
                slam_item_bias: 0.86,
                board_focus: "TrueDamage".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::CalibratedMeta,
                econ_target_gold: 28,
                aggression: 0.83,
                reroll_bias: 0.28,
                slam_item_bias: 0.92,
                board_focus: "Encore".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::TempoAggressive,
                econ_target_gold: 25,
                aggression: 0.87,
                reroll_bias: 0.18,
                slam_item_bias: 0.95,
                board_focus: "Illbeats".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::Reroll,
                econ_target_gold: 35,
                aggression: 0.54,
                reroll_bias: 0.80,
                slam_item_bias: 0.90,
                board_focus: "Heartsteel".to_string(),
            },
            OpponentProfile {
                style: HeuristicStyle::ExploiterRush,
                econ_target_gold: 15,
                aggression: 0.94,
                reroll_bias: 0.57,
                slam_item_bias: 0.96,
                board_focus: "Swiftstriker".to_string(),
            },
        ];

        let mut boards = 0usize;
        let mut level_sum = 0usize;
        let mut total_units = 0usize;
        let mut cost1_units = 0usize;
        let mut cost45_units = 0usize;
        let mut dup_boards = 0usize;

        for room in 0..8u64 {
            let mut env =
                MacroEnv::from_dir(s19_data_dir(), 42_000 + room, MacroEnvConfig::default())
                    .unwrap();
            env.set_opponent_profiles(&profiles);
            let mut policy_rng = MacroRng::new(7_000 + room);

            for _ in 0..400 {
                if env.is_done() {
                    break;
                }
                let view0 = env.public_player_view(0);
                if view0.stage == 4 && view0.round_num == 2 {
                    for opp in &view0.opponents {
                        if !opp.alive {
                            continue;
                        }
                        boards += 1;
                        level_sum += opp.level as usize;
                        let mut seen = BTreeSet::new();
                        let mut has_dup = false;
                        for u in &opp.units {
                            total_units += 1;
                            if !seen.insert(u.champion_id.as_str()) {
                                has_dup = true;
                            }
                            let c = vocab.champ_meta.get(&u.champion_id).map_or(1, |m| m.cost);
                            if c == 1 {
                                cost1_units += 1;
                            } else if c >= 4 {
                                cost45_units += 1;
                            }
                        }
                        if has_dup {
                            dup_boards += 1;
                        }
                    }
                    break;
                }
                let mut mask = [0u8; ACTION_MASK_LEN];
                env.compute_mask_into(0, &mut mask);
                let act = choose_heuristic_action(
                    env.vocab(),
                    &view0,
                    &mask,
                    HeuristicStyle::StandardEcon,
                    &mut policy_rng,
                )
                .unwrap();
                assert!(act.is_legal_in_mask(&mask));
                env.step(act).unwrap();
            }
        }

        assert!(boards >= 40, "expected >= 40 Stage 4-2 opponent boards, got {boards}");
        let mean_lvl = (level_sum as f64) / (boards as f64);
        let cost1_rate = (cost1_units as f64) / (total_units.max(1) as f64);
        let cost45_rate = (cost45_units as f64) / (total_units.max(1) as f64);
        let dup_rate = (dup_boards as f64) / (boards as f64);
        println!(
            "[heuristic unit test 8-room Stage 4-2] boards={boards} mean_lvl={mean_lvl:.3} 1c={cost1_rate:.4} 4+5c={cost45_rate:.4} dup={dup_rate:.4}"
        );
        assert!(
            mean_lvl >= 7.0,
            "Stage 4-2 mean_level {mean_lvl:.2} < 7.0 (1c={cost1_rate:.3}, 4+5c={cost45_rate:.3}, dup={dup_rate:.3})"
        );
        assert!(
            cost1_rate <= 0.25,
            "Stage 4-2 cost_1_rate {cost1_rate:.3} > 0.25 (lvl={mean_lvl:.2}, 4+5c={cost45_rate:.3}, dup={dup_rate:.3})"
        );
        assert!(
            cost45_rate >= 0.15,
            "Stage 4-2 cost_4_5_rate {cost45_rate:.3} < 0.15 (lvl={mean_lvl:.2}, 1c={cost1_rate:.3}, dup={dup_rate:.3})"
        );
        assert!(
            dup_rate <= 0.20,
            "Stage 4-2 dup_rate {dup_rate:.3} > 0.20 (lvl={mean_lvl:.2}, 1c={cost1_rate:.3}, 4+5c={cost45_rate:.3})"
        );
    }

    #[test]
    fn heuristic_v2_formation_homing_fixes_inverted_ranged_and_tank() {
        let vocab = load_s19_vocab();
        let mut view = base_stage42_view();
        // Put ranged Marksman Jhin on row 0 (global row 4, col 3 -> slot 3) and Tank Garen on row 3 (global row 7, col 0 -> slot 21)
        view.board = vec![
            make_unit(1, "TFT19_Jhin", 2, 4, 3, &[]),
            make_unit(2, "TFT19_Garen", 2, 7, 0, &[]),
            make_unit(3, "TFT19_Ahri", 2, 7, 6, &[]),
        ];
        view.level = 3;
        view.gold = 0;
        let mask = compute_action_mask_from_public_view(&vocab, &view);
        let prof = OpponentProfile::from_style(HeuristicStyle::CalibratedMeta);
        let mut rng = MacroRng::new(909);

        let act = choose_profile_action(&vocab, &view, &mask, &prof, &mut rng).unwrap();
        assert!(act.is_legal_in_mask(&mask));
        assert_eq!(
            act,
            MacroAction::MoveOrSwapUnit { src: 3, dst: 21 },
            "v2 homing must swap frontline-stranded Jhin (slot 3) with backline-stranded Garen (slot 21)"
        );
    }

    #[test]
    fn heuristic_v2_recipe_item_scoring_routes_ad_to_marksman_and_tank_to_tank() {
        let vocab = load_s19_vocab();
        let mut view = base_stage42_view();
        view.board = vec![
            make_unit(1, "TFT19_Taric", 2, 4, 3, &[]),
            make_unit(2, "TFT19_Jhin", 2, 7, 6, &[]),
        ];
        view.level = 2;
        view.gold = 0;
        view.items = vec![
            crate::public_view::ItemSlotView {
                slot: 0,
                item_id: "TFT_Item_WarmogsArmor".to_string(),
                is_consumable: false,
            },
            crate::public_view::ItemSlotView {
                slot: 1,
                item_id: "TFT_Item_Deathblade".to_string(),
                is_consumable: false,
            },
        ];
        let mask = compute_action_mask_from_public_view(&vocab, &view);
        let prof = OpponentProfile::from_style(HeuristicStyle::CalibratedMeta);
        let mut rng = MacroRng::new(910);

        let act1 = choose_profile_action(&vocab, &view, &mask, &prof, &mut rng).unwrap();
        match act1 {
            MacroAction::ApplyItemOrConsumable { item_slot: 0, unit_slot } => {
                assert_eq!(unit_slot, 3, "Warmogs must go to Tank Taric (slot 3)");
            }
            MacroAction::ApplyItemOrConsumable { item_slot: 1, unit_slot } => {
                assert_eq!(unit_slot, 27, "Deathblade must go to Marksman Jhin (slot 27)");
            }
            other => panic!("expected item equip onto matching role, got {other:?}"),
        }

        // Now test component crafting lookahead: Jhin holds BF Sword, inventory has Sparring Gloves -> must craft IE on Jhin!
        view.board = vec![
            make_unit(1, "TFT19_Taric", 2, 4, 3, &["TFT_Item_ChainVest"]),
            make_unit(2, "TFT19_Jhin", 2, 7, 6, &["TFT_Item_BFSword"]),
        ];
        view.items = vec![crate::public_view::ItemSlotView {
            slot: 0,
            item_id: "TFT_Item_SparringGloves".to_string(),
            is_consumable: false,
        }];
        let mask2 = compute_action_mask_from_public_view(&vocab, &view);
        let act2 = choose_profile_action(&vocab, &view, &mask2, &prof, &mut rng).unwrap();
        assert_eq!(
            act2,
            MacroAction::ApplyItemOrConsumable {
                item_slot: 0,
                unit_slot: 27
            },
            "Sparring Gloves must combine with Jhin's BF Sword into Infinity Edge rather than crafting Steadfast on Taric or mismatching"
        );
    }
}
