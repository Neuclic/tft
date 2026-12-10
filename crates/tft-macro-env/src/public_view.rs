//! Locked G2 Contract v1 Player-View Observation (`[75, 32]` f32 = 2400) & Exact Legal Action Mask (`2040` u8).
//!
//! Enforces strict **Player-View Only** visibility (PLAN_v3.0 §1, §7.1, §9.2 G2):
//! `PublicPlayerView` contains ONLY public client-visible screen/scouting information and is
//! JSON-schema compatible with `python/autotft_bridge/contracts.py::PlayerViewObservation`.

use crate::vocab::{
    is_full_duplicator_item, is_lesser_duplicator_item, is_reforger_item, is_remover_item,
    is_tacticians_team_size_item, is_thiefs_gloves_item, is_tiny_duplicator_item, SeasonVocab,
    ACTION_MASK_LEN, BENCH_SLOTS, BLUE_BOARD_SLOTS, BLUE_ROW_OFFSET, BLUE_TILE_OFFSET, BOARD_COLS,
    ITEM_SLOTS, MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET, MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET, MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET, MODAL_SLOTS, NUM_SEATS, NUM_TOKENS,
    OBS_FLAT_LEN, ORB_SLOTS, SHOP_SLOTS, TOKEN_DIM, UNIT_SLOTS,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tft_schema::RoleKey;

fn default_one_f32() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_blue_team() -> String {
    "Blue".to_string()
}

fn default_prep_phase() -> String {
    "prep".to_string()
}

/// Public shop slot view (matches `autotft_bridge/contracts.py::ShopSlotView`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShopSlotView {
    pub slot: u8,
    #[serde(default)]
    pub champion_id: Option<String>,
    #[serde(default)]
    pub cost: u8,
    #[serde(default)]
    pub purchased: bool,
}

/// Public board or bench unit view (matches `autotft_bridge/contracts.py::BoardUnitView`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardUnitView {
    #[serde(default)]
    pub unit_id: u32,
    pub champion_id: String,
    #[serde(default = "default_star")]
    pub star: u8,
    /// Global board row (`4..=7` for Blue, `0..=3` for Red), or `-1` for bench.
    pub row: i8,
    /// Global board col (`0..=6`), or `bench_slot` (`0..=8`) when `row < 0`.
    pub col: i8,
    #[serde(default)]
    pub items: Vec<String>,
    #[serde(default = "default_one_f32")]
    pub hp_ratio: f32,
    #[serde(default)]
    pub mana_ratio: f32,
    #[serde(default = "default_blue_team")]
    pub team: String,
    #[serde(default)]
    pub casting: bool,
    #[serde(default = "default_true")]
    pub alive: bool,
    #[serde(default)]
    pub permanent_stacks: u16,
    #[serde(default)]
    pub is_summon: bool,
}

fn default_star() -> u8 {
    1
}

impl BoardUnitView {
    #[inline]
    pub fn is_bench(&self) -> bool {
        self.row < 0
    }

    #[inline]
    pub fn bench_slot(&self) -> Option<usize> {
        if self.row < 0 && self.col >= 0 && (self.col as usize) < BENCH_SLOTS {
            Some(self.col as usize)
        } else {
            None
        }
    }

    #[inline]
    pub fn tile_id(&self) -> Option<usize> {
        if self.row >= 0 && self.col >= 0 && (self.col as usize) < BOARD_COLS {
            let tid = (self.row as usize) * BOARD_COLS + (self.col as usize);
            if tid < 56 {
                return Some(tid);
            }
        }
        None
    }

    /// Unified Blue unit slot index `0..37` (`0..28` = Blue board `tile_id 28..55`, `28..37` = bench `0..9`).
    /// Accepts either global Blue rows (`4..=7`) or player-local rows (`0..=3`) when `team != "Red"`.
    #[inline]
    pub fn unified_slot(&self) -> Option<usize> {
        if self.is_bench() {
            self.bench_slot().map(|b| BLUE_BOARD_SLOTS + b)
        } else if self.team == "Red" || self.row < 0 || self.col < 0 || (self.col as usize) >= BOARD_COLS
        {
            None
        } else {
            let local_row = if (self.row as usize) >= BLUE_ROW_OFFSET {
                (self.row as usize) - BLUE_ROW_OFFSET
            } else {
                self.row as usize
            };
            if local_row < 4 {
                Some(local_row * BOARD_COLS + (self.col as usize))
            } else {
                None
            }
        }
    }

    /// Normalized Blue global tile ID (`28..56`) for `self.board` sorting & encoding.
    #[inline]
    pub fn normalized_blue_tile_id(&self) -> Option<(usize, usize, usize)> {
        if self.team == "Red" || self.row < 0 || self.col < 0 || (self.col as usize) >= BOARD_COLS {
            return None;
        }
        let local_row = if (self.row as usize) >= BLUE_ROW_OFFSET {
            (self.row as usize) - BLUE_ROW_OFFSET
        } else {
            self.row as usize
        };
        if local_row >= 4 {
            return None;
        }
        let col = self.col as usize;
        let global_tid = (local_row + BLUE_ROW_OFFSET) * BOARD_COLS + col;
        Some((global_tid, local_row, col))
    }
}

/// Public item inventory slot view (matches `autotft_bridge/contracts.py::ItemSlotView`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemSlotView {
    pub slot: u8,
    pub item_id: String,
    #[serde(default)]
    pub is_consumable: bool,
}

/// Public modal choice view (matches `autotft_bridge/contracts.py::ModalChoiceView`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModalChoiceView {
    pub index: u8,
    pub kind: String,
    pub choice_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_true")]
    pub available: bool,
}

/// Public scouted opponent view (matches `autotft_bridge/contracts.py::OpponentScoutView`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OpponentScoutView {
    pub seat_idx: u8,
    pub hp: i16,
    pub alive: bool,
    pub level: u8,
    pub gold_tier: u8,
    #[serde(default)]
    pub augments: Vec<String>,
    #[serde(default)]
    pub active_traits: BTreeMap<String, u32>,
    #[serde(default)]
    pub units: Vec<BoardUnitView>,
    #[serde(default)]
    pub is_candidate_opponent: bool,
}

/// Public arena loot orb view (matches `autotft_bridge/contracts.py::LootOrbView`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LootOrbView {
    pub orb_idx: u8,
    pub tier: String,
    pub x: i32,
    pub y: i32,
}

/// Complete Player-View Only observation snapshot, JSON-compatible with
/// `python/autotft_bridge/contracts.py::PlayerViewObservation` for G2 cross-verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PublicPlayerView {
    #[serde(default)]
    pub self_seat: u8,
    #[serde(default = "default_prep_phase")]
    pub phase: String,
    #[serde(default)]
    pub stage_round: String,
    #[serde(default)]
    pub stage: u8,
    #[serde(default)]
    pub round_num: u8,
    #[serde(default)]
    pub prep_remaining_sec: f32,
    #[serde(default)]
    pub gold: i32,
    #[serde(default)]
    pub level: u8,
    #[serde(default)]
    pub xp_to_next: u16,
    #[serde(default)]
    pub streak: i16,
    #[serde(default)]
    pub hp: i16,
    #[serde(default)]
    pub free_rerolls: u16,
    #[serde(default)]
    pub shop_locked: bool,
    #[serde(default)]
    pub shop: Vec<ShopSlotView>,
    #[serde(default)]
    pub board: Vec<BoardUnitView>,
    #[serde(default)]
    pub bench: Vec<BoardUnitView>,
    #[serde(default)]
    pub items: Vec<ItemSlotView>,
    #[serde(default)]
    pub modal_choices: Vec<ModalChoiceView>,
    #[serde(default)]
    pub opponents: Vec<OpponentScoutView>,
    #[serde(default)]
    pub loot_orbs: Vec<LootOrbView>,
    #[serde(default)]
    pub candidate_opponents_mask: u8,
    #[serde(default)]
    pub active_traits: BTreeMap<String, u32>,
    #[serde(default)]
    pub augments: Vec<String>,
    #[serde(default)]
    pub placement_if_done: Option<u8>,
}

/// Optional per-player economy cost overrides (e.g. if a macro hook overrides roll or XP cost).
/// Defaults match standard TFT (`roll_cost = 2`, `xp_cost = 4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ActionMaskRules {
    pub roll_cost: i32,
    pub xp_cost: i32,
}

impl Default for ActionMaskRules {
    fn default() -> Self {
        Self {
            roll_cost: 2,
            xp_cost: 4,
        }
    }
}

#[inline]
fn phase_to_code(phase: &str) -> f32 {
    match phase {
        "prep" => 0.0,
        "combat" => 1.0,
        "carousel" => 2.0,
        "gameover" => 3.0,
        _ => 0.0,
    }
}

#[inline]
fn modal_kind_to_code(kind: &str) -> f32 {
    match kind {
        "augment" => 1.0,
        "anvil" => 2.0,
        "encounter" => 3.0,
        _ => 4.0,
    }
}

#[inline]
fn orb_tier_to_code(tier: &str) -> f32 {
    match tier {
        "gray" => 1.0,
        "blue" => 2.0,
        "gold" => 3.0,
        "prismatic" => 4.0,
        _ => 1.0,
    }
}

#[inline]
fn token_type_for_slot(tok_idx: usize) -> f32 {
    match tok_idx {
        0 => 0.0,
        1..=12 => 0.1,
        13..=21 => 0.2,
        22..=26 => 0.3,
        27..=30 => 0.4,
        31..=45 => 0.5,
        46..=52 => 0.6,
        53 => 0.7,
        54..=61 => 0.8,
        62..=64 => 0.9,
        65..=74 => 1.0,
        _ => 0.0,
    }
}

/// Allocates and encodes a `PublicPlayerView` into the locked G2 Contract v1 `[75, 32]` f32 tensor.
pub fn encode_public_view(vocab: &SeasonVocab, view: &PublicPlayerView) -> [f32; OBS_FLAT_LEN] {
    let mut out = [0.0f32; OBS_FLAT_LEN];
    encode_public_view_into(vocab, view, &mut out);
    out
}

/// Zero-allocation in-place G2 Contract v1 encoder writing `[75, 32]` row-major floats into `out`.
///
/// Strictly reads ONLY fields of `PublicPlayerView` (Player-View Only; zero hidden bag/RNG state).
pub fn encode_public_view_into(
    vocab: &SeasonVocab,
    view: &PublicPlayerView,
    out: &mut [f32; OBS_FLAT_LEN],
) {
    out.fill(0.0);

    // Initialize f[0] = token_type / 10.0 on all 75 slots unconditionally (f[1..32] = 0.0 when absent).
    for tok_idx in 0..NUM_TOKENS {
        out[tok_idx * TOKEN_DIM] = token_type_for_slot(tok_idx);
    }

    let n_c = vocab.metadata.champion_count.max(1) as f32;
    let n_i = vocab.metadata.item_count.max(1) as f32;
    let n_t = vocab.metadata.trait_count.max(1) as f32;
    let n_a = vocab.metadata.augment_count.max(1) as f32;

    // Precompute opponent lookup by seat_idx and alive/candidate counts.
    let mut opp_by_seat: [Option<&OpponentScoutView>; NUM_SEATS] = [None; NUM_SEATS];
    for opp in &view.opponents {
        let s = opp.seat_idx as usize;
        if s < NUM_SEATS {
            opp_by_seat[s] = Some(opp);
        }
    }

    let self_seat = (view.self_seat as usize) % NUM_SEATS;
    let mut alive_opp_n = 0u32;
    let mut cand_opp_n = 0u32;
    for k in 0..(NUM_SEATS - 1) {
        let seat = (self_seat + 1 + k) % NUM_SEATS;
        if let Some(opp) = opp_by_seat[seat] {
            if opp.alive {
                alive_opp_n += 1;
                let is_cand = opp.is_candidate_opponent
                    || (((view.candidate_opponents_mask >> seat) & 1) != 0);
                if is_cand {
                    cand_opp_n += 1;
                }
            }
        }
    }

    let available_modal_n = view
        .modal_choices
        .iter()
        .filter(|m| m.available && (m.index as usize) < MODAL_SLOTS)
        .count();

    let self_board: Vec<&BoardUnitView> = view
        .board
        .iter()
        .filter(|u| u.team != "Red" && u.row >= 0)
        .collect();

    // -----------------------------------------------------------------------
    // Token 0: Global (0.0, 1.0)
    // -----------------------------------------------------------------------
    {
        let f = &mut out[0..TOKEN_DIM];
        f[0] = 0.0;
        f[1] = 1.0;
        f[2] = phase_to_code(&view.phase) / 3.0;
        f[3] = (view.stage as f32) / 8.0;
        f[4] = (view.round_num as f32) / 7.0;
        f[5] = view.prep_remaining_sec.clamp(0.0, 30.0) / 30.0;
        let gold_nonneg = view.gold.max(0);
        f[6] = (gold_nonneg.min(100) as f32) / 100.0;
        f[7] = ((gold_nonneg / 10).min(10) as f32) / 10.0;
        f[8] = (view.level as f32) / 10.0;
        f[9] = (view.xp_to_next.min(100) as f32) / 100.0;
        f[10] = (view.streak.clamp(-10, 10) as f32) / 10.0;
        f[11] = (view.hp.clamp(0, 100) as f32) / 100.0;
        f[12] = (view.free_rerolls.min(10) as f32) / 10.0;
        f[13] = if view.shop_locked { 1.0 } else { 0.0 };
        f[14] = (self_board.len().min(12) as f32) / 12.0;
        f[15] = (view.bench.len().min(BENCH_SLOTS) as f32) / 9.0;
        f[16] = (view.items.len().min(ITEM_SLOTS) as f32) / 15.0;
        f[17] = (available_modal_n.min(MODAL_SLOTS) as f32) / 4.0;
        f[18] = (view.loot_orbs.len().min(ORB_SLOTS) as f32) / 8.0;
        f[19] = (alive_opp_n as f32) / 7.0;
        f[20] = (cand_opp_n as f32) / 7.0;
        f[21] = (view.augments.len().min(3) as f32) / 3.0;
        f[22] = if self_board.len() < (view.level as usize) {
            1.0
        } else {
            0.0
        };
    }

    // Helper to encode a board or bench unit into a 32-float slice.
    let encode_unit = |f: &mut [f32],
                       u: &BoardUnitView,
                       is_bench: bool,
                       local_row: usize,
                       col: usize,
                       global_tile_id: usize| {
        f[1] = 1.0;
        if let Some(cm) = vocab.champ_meta.get(&u.champion_id) {
            f[2] = (cm.code as f32) / n_c;
            f[3] = (cm.cost as f32) / 5.0;
        }
        f[4] = (u.star as f32) / 3.0;
        if is_bench {
            f[5] = -1.0;
            f[6] = (col as f32) / 8.0;
            f[7] = -1.0;
        } else {
            let rel_tid = (global_tile_id as i32 - BLUE_TILE_OFFSET as i32).clamp(0, 27);
            f[5] = (local_row as f32) / 3.0;
            f[6] = (col as f32) / 6.0;
            f[7] = (rel_tid as f32) / 27.0;
        }
        for (idx, iid) in u.items.iter().take(3).enumerate() {
            if let Some(&ic) = vocab.item_to_code.get(iid) {
                f[8 + idx] = (ic as f32) / n_i;
            }
        }
        f[11] = (u.items.len().min(3) as f32) / 3.0;
        f[12] = (u.permanent_stacks.min(100) as f32) / 100.0;
        if let Some(cm) = vocab.champ_meta.get(&u.champion_id) {
            let star_idx = (u.star.saturating_sub(1) as usize).min(cm.hp.len().saturating_sub(1));
            let ad_idx = (u.star.saturating_sub(1) as usize).min(cm.ad.len().saturating_sub(1));
            f[13] = (cm.role_code as f32) / 6.0;
            for (idx, &tc) in cm.trait_codes.iter().take(3).enumerate() {
                f[14 + idx] = (tc as f32) / n_t;
            }
            f[17] = cm.hp.get(star_idx).copied().unwrap_or(0.0) / 4000.0;
            f[18] = cm.ad.get(ad_idx).copied().unwrap_or(0.0) / 250.0;
            f[19] = cm.base_ap / 100.0;
            f[20] = cm.armor / 100.0;
            f[21] = cm.mr / 100.0;
            f[22] = cm.attack_speed / 2.0;
            f[23] = (cm.range_hex as f32) / 6.0;
            f[24] = cm.start_mana / 150.0;
            f[25] = cm.max_mana / 150.0;
            f[26] = cm.crit_rate;
        }
        f[27] = if u.is_summon { 1.0 } else { 0.0 };
        f[28] = u.hp_ratio.clamp(0.0, 1.0);
        f[29] = u.mana_ratio.clamp(0.0, 1.0);
    };

    // -----------------------------------------------------------------------
    // Tokens 1..13: Self Board (0.1, sorted by (tile_id asc, champion_id asc))
    // -----------------------------------------------------------------------
    let mut board_sorted: Vec<(usize, usize, usize, &BoardUnitView)> = self_board
        .iter()
        .map(|&u| {
            let (gtid, lr, col) = u
                .normalized_blue_tile_id()
                .unwrap_or((BLUE_TILE_OFFSET, 0, 0));
            (gtid, lr, col, u)
        })
        .collect();
    board_sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.3.champion_id.cmp(&b.3.champion_id)));
    for (i, &(gtid, lr, col, u)) in board_sorted.iter().take(12).enumerate() {
        let tok_idx = 1 + i;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        encode_unit(f, u, false, lr, col, gtid);
    }

    // -----------------------------------------------------------------------
    // Tokens 13..22: Self Bench (0.2, direct slot 0..9)
    // -----------------------------------------------------------------------
    for u in &view.bench {
        if let Some(bs) = u.bench_slot() {
            let tok_idx = 13 + bs;
            let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
            encode_unit(f, u, true, 0, bs, 0);
        }
    }

    // Precompute owned 1-star equivalents for shop cards (self board + bench, non-summon).
    let mut owned_copies: BTreeMap<&str, u32> = BTreeMap::new();
    for u in self_board.iter().copied().chain(view.bench.iter()) {
        if !u.is_summon {
            *owned_copies.entry(u.champion_id.as_str()).or_insert(0) +=
                SeasonVocab::star_copy_count(u.star) as u32;
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 22..27: Shop (0.3, direct slot 0..5)
    // -----------------------------------------------------------------------
    for sv in &view.shop {
        let slot = sv.slot as usize;
        if slot >= SHOP_SLOTS || sv.purchased {
            continue;
        }
        let Some(cid) = sv.champion_id.as_deref() else {
            continue;
        };
        if cid.is_empty() {
            continue;
        }
        let tok_idx = 22 + slot;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        let cm_opt = vocab.champ_meta.get(cid);
        let cost = if sv.cost > 0 {
            sv.cost
        } else {
            cm_opt.map_or(1, |c| c.cost)
        };
        f[1] = 1.0;
        f[2] = (slot as f32) / 4.0;
        f[4] = (cost as f32) / 5.0;
        f[5] = if view.gold >= cost as i32 { 1.0 } else { 0.0 };
        let owned = owned_copies.get(cid).copied().unwrap_or(0);
        f[6] = (owned.min(9) as f32) / 9.0;
        if let Some(cm) = cm_opt {
            f[3] = (cm.code as f32) / n_c;
            f[7] = (cm.role_code as f32) / 6.0;
            for (idx, &tc) in cm.trait_codes.iter().take(3).enumerate() {
                f[8 + idx] = (tc as f32) / n_t;
            }
            f[11] = cm.hp.first().copied().unwrap_or(0.0) / 4000.0;
            f[12] = cm.ad.first().copied().unwrap_or(0.0) / 250.0;
            f[13] = cm.armor / 100.0;
            f[14] = cm.mr / 100.0;
            f[15] = cm.attack_speed / 2.0;
            f[16] = (cm.range_hex as f32) / 6.0;
            f[17] = cm.max_mana / 150.0;
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 27..31: Modal Choices (0.4, direct slot 0..4)
    // -----------------------------------------------------------------------
    for mc in &view.modal_choices {
        let slot = mc.index as usize;
        if slot >= MODAL_SLOTS || !mc.available {
            continue;
        }
        let tok_idx = 27 + slot;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        f[2] = (slot as f32) / 3.0;
        f[3] = modal_kind_to_code(&mc.kind) / 4.0;
        match mc.kind.as_str() {
            "augment" => {
                if let Some(am) = vocab.augment_meta.get(&mc.choice_id) {
                    f[4] = (am.code as f32) / n_a;
                    f[5] = (am.tier_code as f32) / 3.0;
                    f[6] = (am.kind_code as f32) / 4.0;
                }
            }
            "anvil" => {
                if let Some(&ic) = vocab.item_to_code.get(&mc.choice_id) {
                    f[4] = (ic as f32) / n_i;
                }
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 31..46: Item Inventory (0.5, direct slot 0..15)
    // -----------------------------------------------------------------------
    for it in &view.items {
        let slot = it.slot as usize;
        if slot >= ITEM_SLOTS || it.item_id.is_empty() {
            continue;
        }
        let tok_idx = 31 + slot;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        f[2] = (slot as f32) / 14.0;
        if let Some(im) = vocab.item_meta.get(&it.item_id) {
            f[3] = (im.code as f32) / n_i;
            f[4] = (im.category_code as f32) / 7.0;
            f[5] = if im.is_consumable || it.is_consumable {
                1.0
            } else {
                0.0
            };
            f[6] = if im.is_component { 1.0 } else { 0.0 };
            f[7] = if im.is_unique { 1.0 } else { 0.0 };
        } else {
            f[5] = if it.is_consumable { 1.0 } else { 0.0 };
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 46..53: Opponent Scout (0.6, k=0..7 for seat (self+1+k)%8)
    // -----------------------------------------------------------------------
    for k in 0..(NUM_SEATS - 1) {
        let seat = (self_seat + 1 + k) % NUM_SEATS;
        let Some(opp) = opp_by_seat[seat] else {
            continue;
        };
        let tok_idx = 46 + k;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        f[2] = (k as f32) / 6.0;
        f[3] = if opp.alive { 1.0 } else { 0.0 };
        f[4] = (opp.hp.clamp(0, 100) as f32) / 100.0;
        f[5] = (opp.level as f32) / 10.0;
        f[6] = (opp.gold_tier.min(10) as f32) / 10.0;
        let is_cand =
            opp.alive && (opp.is_candidate_opponent || (((view.candidate_opponents_mask >> seat) & 1) != 0));
        f[7] = if is_cand { 1.0 } else { 0.0 };
        f[8] = (opp.units.len().min(12) as f32) / 12.0;

        let sum_stars: u32 = opp.units.iter().map(|u| u.star as u32).sum();
        let sum_items: u32 = opp.units.iter().map(|u| u.items.len() as u32).sum();
        f[9] = (sum_stars.min(36) as f32) / 36.0;
        f[10] = (sum_items.min(24) as f32) / 24.0;

        for (idx, aid) in opp.augments.iter().take(3).enumerate() {
            if let Some(&ac) = vocab.augment_to_code.get(aid) {
                f[11 + idx] = (ac as f32) / n_a;
            }
        }

        // Top 3 active traits sorted by (count_desc, trait_code_asc).
        let mut opp_traits: Vec<(u32, u16)> = opp
            .active_traits
            .iter()
            .filter_map(|(tid, &cnt)| {
                if cnt == 0 {
                    return None;
                }
                let tc = *vocab.trait_to_code.get(tid)?;
                Some((cnt, tc))
            })
            .collect();
        opp_traits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (idx, &(cnt, tc)) in opp_traits.iter().take(3).enumerate() {
            f[14 + idx] = (tc as f32) / n_t;
            f[17 + idx] = (cnt.min(10) as f32) / 10.0;
        }

        // Primary carry: argmax (item_count, cost, star, champ_code, -local_row, -col)
        // Primary tank:  argmax (is_tank, star, cost, champ_code, -local_row, -col)
        let mut best_carry: Option<((usize, u8, u8, u16, i32, i32), [f32; 4])> = None;
        let mut best_tank: Option<((u8, u8, u8, u16, i32, i32), [f32; 4])> = None;
        for u in &opp.units {
            if u.row < 0 {
                continue;
            }
            let Some(cm) = vocab.champ_meta.get(&u.champion_id) else {
                continue;
            };
            let local_row = (u.row as i32).rem_euclid(4);
            let col = (u.col as i32).clamp(0, 6);
            let payload = [
                (cm.code as f32) / n_c,
                (u.star as f32) / 3.0,
                (local_row as f32) / 3.0,
                (col as f32) / 6.0,
            ];
            let carry_key = (u.items.len(), cm.cost, u.star, cm.code, -local_row, -col);
            if best_carry.is_none_or(|(bk, _)| carry_key > bk) {
                best_carry = Some((carry_key, payload));
            }
            let is_tank = if cm.role == RoleKey::Tank { 1u8 } else { 0u8 };
            let tank_key = (is_tank, u.star, cm.cost, cm.code, -local_row, -col);
            if best_tank.is_none_or(|(bk, _)| tank_key > bk) {
                best_tank = Some((tank_key, payload));
            }
        }
        if let Some((_, p)) = best_carry {
            f[20..24].copy_from_slice(&p);
        }
        if let Some((_, p)) = best_tank {
            f[24..28].copy_from_slice(&p);
        }
    }

    // -----------------------------------------------------------------------
    // Token 53: Shared Pool Beliefs (0.7, 1.0) — STRICTLY public visible cards!
    // -----------------------------------------------------------------------
    {
        let mut visible_by_cost = [0u32; 5];
        let add_unit_visible = |visible: &mut [u32; 5], u: &BoardUnitView| {
            if u.is_summon {
                return;
            }
            if let Some(cm) = vocab.champ_meta.get(&u.champion_id) {
                let c_idx = cm.cost.clamp(1, 5) as usize - 1;
                visible[c_idx] += SeasonVocab::star_copy_count(u.star) as u32;
            }
        };
        for u in &self_board {
            add_unit_visible(&mut visible_by_cost, u);
        }
        for u in &view.bench {
            add_unit_visible(&mut visible_by_cost, u);
        }
        for sv in &view.shop {
            if !sv.purchased {
                if let Some(cid) = sv.champion_id.as_deref() {
                    if let Some(cm) = vocab.champ_meta.get(cid) {
                        let c_idx = cm.cost.clamp(1, 5) as usize - 1;
                        visible_by_cost[c_idx] += 1;
                    }
                }
            }
        }
        for k in 0..(NUM_SEATS - 1) {
            let seat = (self_seat + 1 + k) % NUM_SEATS;
            if let Some(opp) = opp_by_seat[seat] {
                if opp.alive {
                    for u in &opp.units {
                        add_unit_visible(&mut visible_by_cost, u);
                    }
                }
            }
        }

        let odds = vocab.shop_odds_for_level(view.level.clamp(1, 10));
        let f = &mut out[53 * TOKEN_DIM..54 * TOKEN_DIM];
        f[0] = 0.7;
        f[1] = 1.0;
        for c in 0..5 {
            let total = (vocab.champion_count_by_cost[c] * vocab.pool_sizes[c] as usize) as f32;
            let vis_ratio = if total > 0.0 {
                ((visible_by_cost[c] as f32) / total).clamp(0.0, 1.0)
            } else {
                0.0
            };
            f[2 + c] = (1.0 - vis_ratio).clamp(0.0, 1.0);
            f[7 + c] = vis_ratio;
            f[12 + c] = odds[c];
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 54..62: Loot Orbs (0.8, sorted by orb_idx asc)
    // -----------------------------------------------------------------------
    let mut orbs_sorted: Vec<&LootOrbView> = view.loot_orbs.iter().collect();
    orbs_sorted.sort_by_key(|o| o.orb_idx);
    for (i, orb) in orbs_sorted.iter().take(ORB_SLOTS).enumerate() {
        let tok_idx = 54 + i;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        f[2] = orb_tier_to_code(&orb.tier) / 4.0;
        f[3] = ((orb.x as f32) / 1920.0).clamp(0.0, 1.0);
        f[4] = ((orb.y as f32) / 1080.0).clamp(0.0, 1.0);
    }

    // -----------------------------------------------------------------------
    // Tokens 62..65: Own Augments (0.9, acquisition order)
    // -----------------------------------------------------------------------
    for (i, aid) in view.augments.iter().take(3).enumerate() {
        let tok_idx = 62 + i;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        if let Some(am) = vocab.augment_meta.get(aid) {
            f[2] = (am.code as f32) / n_a;
            f[3] = (am.tier_code as f32) / 3.0;
            f[4] = (am.kind_code as f32) / 4.0;
        }
    }

    // -----------------------------------------------------------------------
    // Tokens 65..75: Active Traits (1.0, count>0 sorted by (active_tier_desc, count_desc, trait_code_asc))
    // -----------------------------------------------------------------------
    let mut active_list: Vec<(u8, u32, u16, u32)> = view
        .active_traits
        .iter()
        .filter_map(|(tid, &cnt)| {
            if cnt == 0 {
                return None;
            }
            let tc = *vocab.trait_to_code.get(tid)?;
            let (active_tier, next_deficit) = vocab.trait_active_tier_and_deficit(tid, cnt);
            Some((active_tier, cnt, tc, next_deficit))
        })
        .collect();
    active_list.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (i, &(active_tier, cnt, tc, next_deficit)) in active_list.iter().take(10).enumerate() {
        let tok_idx = 65 + i;
        let f = &mut out[tok_idx * TOKEN_DIM..(tok_idx + 1) * TOKEN_DIM];
        f[1] = 1.0;
        f[2] = (tc as f32) / n_t;
        f[3] = (cnt.min(12) as f32) / 12.0;
        f[4] = ((active_tier.min(5)) as f32) / 5.0;
        f[5] = (next_deficit.min(10) as f32) / 10.0;
    }
}

/// Computes the exact 2040-byte parameterized legal action mask from a `PublicPlayerView`.
pub fn compute_action_mask_from_public_view(
    vocab: &SeasonVocab,
    view: &PublicPlayerView,
) -> [u8; ACTION_MASK_LEN] {
    let mut mask = [0u8; ACTION_MASK_LEN];
    compute_action_mask_into(vocab, view, ActionMaskRules::default(), &mut mask);
    mask
}

/// Zero-allocation in-place exact legal action mask computation (`2040` bytes of `0`/`1`).
pub fn compute_action_mask_into(
    vocab: &SeasonVocab,
    view: &PublicPlayerView,
    rules: ActionMaskRules,
    mask: &mut [u8; ACTION_MASK_LEN],
) {
    mask.fill(0);

    if view.phase == "gameover" {
        return;
    }

    if view.phase != "prep" {
        // Non-terminal combat/carousel state: allow EndPrepPhase / wait as sole legal pass action.
        mask[MASK_ACTION_TYPE_OFFSET + 9] = 1;
        return;
    }

    // 1. Check mandatory modal choices (strict exclusivity: ONLY PickModalChoice legal while open).
    let mut has_modal = false;
    for mc in &view.modal_choices {
        let idx = mc.index as usize;
        if mc.available && idx < MODAL_SLOTS {
            mask[MASK_PICK_MODAL_OFFSET + idx] = 1;
            has_modal = true;
        }
    }
    if has_modal {
        mask[MASK_ACTION_TYPE_OFFSET + 3] = 1;
        return;
    }

    // Build unified 37-slot unit table (0..28 Blue board tiles 28..55, 28..37 bench 0..9).
    let mut slot_units: [Option<&BoardUnitView>; UNIT_SLOTS] = [None; UNIT_SLOTS];
    let mut board_count = 0usize;
    let mut bench_count = 0usize;
    let mut fon_bonus = 0usize;
    let mut star1_counts: BTreeMap<&str, usize> = BTreeMap::new();

    for u in &view.board {
        if let Some(uslot) = u.unified_slot() {
            if uslot < BLUE_BOARD_SLOTS {
                slot_units[uslot] = Some(u);
                board_count += 1;
                for iid in &u.items {
                    if is_tacticians_team_size_item(iid) {
                        fon_bonus += 1;
                    }
                }
                if !u.is_summon && u.star == 1 {
                    *star1_counts.entry(u.champion_id.as_str()).or_insert(0) += 1;
                }
            }
        }
    }
    for u in &view.bench {
        if let Some(uslot) = u.unified_slot() {
            if (BLUE_BOARD_SLOTS..UNIT_SLOTS).contains(&uslot) {
                slot_units[uslot] = Some(u);
                bench_count += 1;
                for iid in &u.items {
                    if is_tacticians_team_size_item(iid) {
                        fon_bonus += 1;
                    }
                }
                if !u.is_summon && u.star == 1 {
                    *star1_counts.entry(u.champion_id.as_str()).or_insert(0) += 1;
                }
            }
        }
    }
    let mut inventory_item_count = 0usize;
    for it in &view.items {
        if (it.slot as usize) < ITEM_SLOTS && !it.item_id.is_empty() {
            inventory_item_count += 1;
            if is_tacticians_team_size_item(&it.item_id) {
                fon_bonus += 1;
            }
        }
    }

    let team_size_cap = ((view.level as usize) + fon_bonus).min(12);
    let has_free_bench = bench_count < BENCH_SLOTS;

    // 2. Action 0: BuyShop (0..5)
    let mut any_buy = false;
    for sv in &view.shop {
        let s = sv.slot as usize;
        if s >= SHOP_SLOTS || sv.purchased {
            continue;
        }
        let Some(cid) = sv.champion_id.as_deref() else {
            continue;
        };
        if cid.is_empty() {
            continue;
        }
        let cost = if sv.cost > 0 {
            sv.cost as i32
        } else {
            vocab.champ_meta.get(cid).map_or(1, |c| c.cost) as i32
        };
        if view.gold < cost {
            continue;
        }
        let can_combine = star1_counts.get(cid).copied().unwrap_or(0) >= 2;
        if has_free_bench || can_combine {
            mask[MASK_BUY_SHOP_OFFSET + s] = 1;
            any_buy = true;
        }
    }
    if any_buy {
        mask[MASK_ACTION_TYPE_OFFSET] = 1;
    }

    // 3. Action 1: RefreshShop
    if view.free_rerolls > 0 || view.gold >= rules.roll_cost {
        mask[MASK_ACTION_TYPE_OFFSET + 1] = 1;
    }

    // 4. Action 2: BuyXp
    if view.level < 10 && view.gold >= rules.xp_cost {
        mask[MASK_ACTION_TYPE_OFFSET + 2] = 1;
    }

    // 5. Action 4: ToggleShopLock
    mask[MASK_ACTION_TYPE_OFFSET + 4] = 1;

    // 6. Action 5: SellSlot (0..37)
    let mut any_sell = false;
    for (slot_idx, maybe_u) in slot_units.iter().enumerate() {
        if let Some(u) = maybe_u {
            if !u.is_summon {
                mask[MASK_SELL_SLOT_OFFSET + slot_idx] = 1;
                any_sell = true;
            }
        }
    }
    if any_sell {
        mask[MASK_ACTION_TYPE_OFFSET + 5] = 1;
    }

    // 7. Action 6: MoveOrSwapUnit (src 0..37, dst 0..37)
    let mut any_move = false;
    for (src, maybe_src) in slot_units.iter().enumerate() {
        let Some(src_u) = maybe_src else {
            continue;
        };
        if src_u.is_summon {
            continue;
        }
        let src_is_bench = src >= BLUE_BOARD_SLOTS;
        let mut src_has_dst = false;
        let row_base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS;
        for (dst, maybe_dst) in slot_units.iter().enumerate() {
            if dst == src {
                continue;
            }
            if let Some(dst_u) = maybe_dst {
                if dst_u.is_summon {
                    continue;
                }
            }
            let dst_is_board = dst < BLUE_BOARD_SLOTS;
            let dst_is_empty = maybe_dst.is_none();
            if src_is_bench && dst_is_board && dst_is_empty && board_count >= team_size_cap {
                continue;
            }
            mask[row_base + dst] = 1;
            src_has_dst = true;
        }
        if src_has_dst {
            mask[MASK_MOVE_SRC_OFFSET + src] = 1;
            any_move = true;
        }
    }
    if any_move {
        mask[MASK_ACTION_TYPE_OFFSET + 6] = 1;
    }

    // 8. Action 7: ApplyItemOrConsumable (item_slot 0..15, unit_slot 0..37)
    let free_item_slots = ITEM_SLOTS.saturating_sub(inventory_item_count);
    let mut any_item = false;
    for it in &view.items {
        let islot = it.slot as usize;
        if islot >= ITEM_SLOTS || it.item_id.is_empty() {
            continue;
        }
        let mut item_has_dst = false;
        let row_base = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS;
        for (uslot, maybe_u) in slot_units.iter().enumerate() {
            let Some(u) = maybe_u else {
                continue;
            };
            if u.is_summon {
                continue;
            }
            if can_apply_item_to_unit(
                vocab,
                &it.item_id,
                u,
                has_free_bench,
                &star1_counts,
                free_item_slots,
            ) {
                mask[row_base + uslot] = 1;
                item_has_dst = true;
            }
        }
        if item_has_dst {
            mask[MASK_ITEM_SRC_OFFSET + islot] = 1;
            any_item = true;
        }
    }
    if any_item {
        mask[MASK_ACTION_TYPE_OFFSET + 7] = 1;
    }

    // 9. Action 8: CollectLootOrb (0..8)
    let mut any_orb = false;
    for orb in &view.loot_orbs {
        let idx = orb.orb_idx as usize;
        if idx < ORB_SLOTS {
            mask[MASK_COLLECT_ORB_OFFSET + idx] = 1;
            any_orb = true;
        }
    }
    if any_orb {
        mask[MASK_ACTION_TYPE_OFFSET + 8] = 1;
    }

    // 10. Action 9: EndPrepPhase (always legal in prep when no mandatory modals are open)
    mask[MASK_ACTION_TYPE_OFFSET + 9] = 1;
}

/// Validates whether `item_id` (item or built-in consumable) can legally be applied to `unit`.
pub fn can_apply_item_to_unit(
    vocab: &SeasonVocab,
    item_id: &str,
    unit: &BoardUnitView,
    has_free_bench: bool,
    star1_counts: &BTreeMap<&str, usize>,
    free_item_slots: usize,
) -> bool {
    if unit.is_summon {
        return false;
    }
    let Some(im) = vocab.item_meta.get(item_id) else {
        return false;
    };

    // Built-in & live consumables
    if is_full_duplicator_item(item_id) {
        let can_combine = star1_counts.get(unit.champion_id.as_str()).copied().unwrap_or(0) >= 2;
        return has_free_bench || can_combine;
    } else if is_lesser_duplicator_item(item_id) {
        let cost = vocab
            .champ_meta
            .get(&unit.champion_id)
            .map_or(5, |c| c.cost);
        if cost > 3 {
            return false;
        }
        let can_combine = star1_counts.get(unit.champion_id.as_str()).copied().unwrap_or(0) >= 2;
        return has_free_bench || can_combine;
    } else if is_tiny_duplicator_item(item_id) {
        let cost = vocab
            .champ_meta
            .get(&unit.champion_id)
            .map_or(5, |c| c.cost);
        if cost > 1 {
            return false;
        }
        let can_combine = star1_counts.get(unit.champion_id.as_str()).copied().unwrap_or(0) >= 2;
        return has_free_bench || can_combine;
    } else if is_remover_item(item_id) || is_reforger_item(item_id) {
        return !unit.items.is_empty() && (free_item_slots + 1 >= unit.items.len());
    } else if im.is_consumable {
        return false;
    }

    // Thief's Gloves blocks equipping any non-consumable item onto this unit.
    if unit.items.iter().any(|iid| is_thiefs_gloves_item(iid)) {
        return false;
    }

    // Collect effective traits already on unit (innate + equipped emblems) for Emblem validation.
    let unit_has_trait = |trait_id: &str| -> bool {
        if let Some(cm) = vocab.champ_meta.get(&unit.champion_id) {
            if cm.traits.iter().any(|t| t == trait_id) {
                return true;
            }
        }
        unit.items
            .iter()
            .any(|existing| vocab.item_grants_trait(existing) == Some(trait_id))
    };

    // Component item: combines with first existing component on unit if present.
    if im.is_component {
        if let Some(existing_comp) = unit.items.iter().find(|iid| vocab.is_component(iid)) {
            let Some(crafted) = vocab.craft_result(existing_comp, item_id) else {
                return false;
            };
            if is_thiefs_gloves_item(crafted) && unit.items.len() != 1 {
                return false;
            }
            if vocab.is_unique_item(crafted) && unit.items.iter().any(|x| x == crafted) {
                return false;
            }
            if let Some(tr) = vocab.item_grants_trait(crafted) {
                if unit_has_trait(tr) {
                    return false;
                }
            }
            return true;
        }
        // No existing component on unit: simply occupies a free item slot.
        return unit.items.len() < 3;
    }

    // Completed / Radiant / Artifact / Emblem item
    if is_thiefs_gloves_item(item_id) {
        return unit.items.is_empty();
    }
    if unit.items.len() >= 3 {
        return false;
    }
    if im.is_unique && unit.items.iter().any(|x| x == item_id) {
        return false;
    }
    if let Some(tr) = im.grants_trait.as_deref() {
        if unit_has_trait(tr) {
            return false;
        }
    }
    true
}

/// Parses a canonical `PublicPlayerView` JSON string and computes both the locked G2 Contract v1
/// `[75, 32]` f32 observation tensor and the exact `[2040]` u8 legal action mask.
pub fn encode_public_view_json(
    vocab: &SeasonVocab,
    public_view_json: &str,
) -> Result<([f32; OBS_FLAT_LEN], [u8; ACTION_MASK_LEN]), crate::error::MacroEnvError> {
    let view: PublicPlayerView = serde_json::from_str(public_view_json)?;
    let obs = encode_public_view(vocab, &view);
    let mask = compute_action_mask_from_public_view(vocab, &view);
    Ok((obs, mask))
}

/// Computes active trait counts from a slice of board units (matching `SeasonCompiler::apply_team_traits`:
/// unique champions per innate trait + each non-redundant emblem trait grant).
pub fn compute_active_traits_from_units<'a>(
    vocab: &SeasonVocab,
    units: impl Iterator<Item = (&'a str, &'a [String])>,
) -> BTreeMap<String, u32> {
    let mut innate_champs_by_trait: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut emblem_count_by_trait: BTreeMap<&str, u32> = BTreeMap::new();

    for (champ_id, items) in units {
        let Some(cm) = vocab.champ_meta.get(champ_id) else {
            continue;
        };
        for tr in &cm.traits {
            innate_champs_by_trait
                .entry(tr.as_str())
                .or_default()
                .insert(champ_id);
        }
        let mut seen_emblems_on_unit: BTreeSet<&str> = BTreeSet::new();
        for iid in items {
            if let Some(tr) = vocab.item_grants_trait(iid) {
                if !cm.traits.iter().any(|inn| inn == tr) && seen_emblems_on_unit.insert(tr) {
                    *emblem_count_by_trait.entry(tr).or_insert(0) += 1;
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    for tid in &vocab.metadata.traits {
        let innate = innate_champs_by_trait
            .get(tid.as_str())
            .map_or(0, BTreeSet::len) as u32;
        let emblem = emblem_count_by_trait.get(tid.as_str()).copied().unwrap_or(0);
        let total = innate + emblem;
        if total > 0 {
            out.insert(tid.clone(), total);
        }
    }
    out
}
