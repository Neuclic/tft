//! Round-by-Round Diamond+ Human Peer Board Pool (`HumanPeerBoardPool`).
//!
//! Loads compact integer-indexed human match trajectories exported by
//! `python/autotft_rl/human_peer_pool.py` (from downloaded MetaTFT S19 Diamond+
//! replays) once into an `Arc<HumanPeerBoardPool>` shared zero-copy across all
//! parallel `VecMacroEnv` rooms.
//!
//! On every PvP round (`stage >= 2`), opponent seats assigned to this pool receive
//! their assigned Diamond+ player's exact round board (champion IDs, stars, hex
//! slots, items, level, gold), updating `SharedChampionPool` refcounts cleanly so
//! Seat 0 experiences real Diamond+ peer contesting ("同行") and authentic scouting.

use crate::error::MacroEnvError;
use crate::rng::MacroRng;
use crate::vocab::{SeasonVocab, BENCH_SLOTS, BLUE_BOARD_SLOTS};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Single validated unit on a Diamond+ human board or bench.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HumanPeerUnit {
    pub champion_id: String,
    pub star: u8,
    /// Blue-local board slot `0..28` (for board units) or bench slot `0..9` (for bench units).
    pub slot: usize,
    pub items: Vec<String>,
}

/// Validated board + bench snapshot for a single `(match, stage_round)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HumanPeerBoard {
    pub level: u8,
    pub gold: i32,
    pub units: Vec<HumanPeerUnit>,
    pub bench: Vec<HumanPeerUnit>,
}

/// Coherent single-player Diamond+ match trajectory across rounds (`2-1` -> elimination).
#[derive(Clone, Debug)]
pub struct HumanPeerTrajectory {
    pub id: String,
    pub tier: String,
    pub weight: f32,
    pub portal: String,
    pub real_placement: Option<u8>,
    pub riot_lobby_id: String,
    pub rounds: BTreeMap<String, HumanPeerBoard>,
    pub ordered_rounds: Vec<(u8, u8, String)>,
}

/// Immutable, thread-safe Diamond+ human peer board pool shared via `Arc`.
#[derive(Clone, Debug)]
pub struct HumanPeerBoardPool {
    pub trajectories: Vec<HumanPeerTrajectory>,
    pub stratified: bool,
    cum_weights: Vec<f64>,
    total_weight: f64,
    bracket_indices: [Vec<usize>; 4],
    bracket_cum_weights: [Vec<f64>; 4],
    bracket_total_weights: [f64; 4],
    pub round_fallback: BTreeMap<String, Vec<HumanPeerBoard>>,
    ordered_rounds: Vec<(u8, u8, String)>,
}

#[derive(Deserialize)]
struct RawPoolFile {
    #[serde(default)]
    stratified: bool,
    champions: Vec<String>,
    items: Vec<String>,
    trajectories: Vec<RawTrajectory>,
    #[serde(default)]
    round_fallback: BTreeMap<String, Vec<RawBoard>>,
}

#[derive(Deserialize)]
struct RawTrajectory {
    #[serde(default)]
    id: String,
    #[serde(default)]
    tier: String,
    #[serde(default = "default_one_f32")]
    weight: f32,
    #[serde(default)]
    portal: String,
    #[serde(default)]
    real_placement: Option<u8>,
    #[serde(default)]
    riot_lobby_id: String,
    rounds: BTreeMap<String, RawBoard>,
}

#[derive(Deserialize)]
struct RawBoard {
    #[serde(default = "default_lvl")]
    level: u8,
    #[serde(default)]
    gold: i32,
    units: Vec<(usize, u8, usize, Vec<usize>)>,
    #[serde(default)]
    bench: Vec<(usize, u8, usize, Vec<usize>)>,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_lvl() -> u8 {
    4
}

fn parse_stage_round(sr: &str) -> Option<(u8, u8)> {
    let (a, b) = sr.split_once('-')?;
    let st = a.parse::<u8>().ok()?;
    let rn = b.parse::<u8>().ok()?;
    Some((st, rn))
}

fn convert_board(
    raw: &RawBoard,
    champ_table: &[Option<String>],
    item_table: &[Option<String>],
) -> Option<HumanPeerBoard> {
    let mut units = Vec::with_capacity(raw.units.len().min(12));
    let mut used_slots = [false; BLUE_BOARD_SLOTS];

    for (c_idx, star, slot, it_idxs) in &raw.units {
        if units.len() >= 12 {
            break;
        }
        let Some(Some(cid)) = champ_table.get(*c_idx) else {
            continue;
        };
        let mut target_slot = (*slot).min(BLUE_BOARD_SLOTS - 1);
        if used_slots[target_slot] {
            if let Some(free) = (0..BLUE_BOARD_SLOTS).find(|&s| !used_slots[s]) {
                target_slot = free;
            } else {
                continue;
            }
        }
        used_slots[target_slot] = true;

        let mut items = Vec::with_capacity(it_idxs.len().min(3));
        for &i_idx in it_idxs.iter().take(3) {
            if let Some(Some(iid)) = item_table.get(i_idx) {
                items.push(iid.clone());
            }
        }

        units.push(HumanPeerUnit {
            champion_id: cid.clone(),
            star: (*star).clamp(1, 3),
            slot: target_slot,
            items,
        });
    }

    if units.is_empty() {
        return None;
    }

    let mut bench = Vec::with_capacity(raw.bench.len().min(BENCH_SLOTS));
    let mut used_bench = [false; BENCH_SLOTS];
    for (c_idx, star, bslot, it_idxs) in &raw.bench {
        if bench.len() >= BENCH_SLOTS {
            break;
        }
        let Some(Some(cid)) = champ_table.get(*c_idx) else {
            continue;
        };
        let mut target_bslot = (*bslot).min(BENCH_SLOTS - 1);
        if used_bench[target_bslot] {
            if let Some(free) = (0..BENCH_SLOTS).find(|&s| !used_bench[s]) {
                target_bslot = free;
            } else {
                continue;
            }
        }
        used_bench[target_bslot] = true;

        let mut items = Vec::with_capacity(it_idxs.len().min(3));
        for &i_idx in it_idxs.iter().take(3) {
            if let Some(Some(iid)) = item_table.get(i_idx) {
                items.push(iid.clone());
            }
        }

        bench.push(HumanPeerUnit {
            champion_id: cid.clone(),
            star: (*star).clamp(1, 3),
            slot: target_bslot,
            items,
        });
    }

    let lvl = raw.level.max(units.len() as u8).clamp(1, 10);
    Some(HumanPeerBoard {
        level: lvl,
        gold: raw.gold.clamp(0, 200),
        units,
        bench,
    })
}

impl HumanPeerBoardPool {
    /// Loads and validates a Diamond+ peer pool JSON file against `vocab`.
    pub fn from_file(path: impl AsRef<Path>, vocab: &SeasonVocab) -> Result<Self, MacroEnvError> {
        let txt = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            MacroEnvError::InvalidConfig(format!(
                "failed reading human peer pool '{}': {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_json_str(&txt, vocab)
    }

    /// Parses and validates a Diamond+ peer pool JSON string against `vocab`.
    pub fn from_json_str(json_str: &str, vocab: &SeasonVocab) -> Result<Self, MacroEnvError> {
        let raw: RawPoolFile = serde_json::from_str(json_str)?;

        let champ_table: Vec<Option<String>> = raw
            .champions
            .into_iter()
            .map(|cid| {
                if vocab.champ_meta.contains_key(&cid) {
                    Some(cid)
                } else {
                    None
                }
            })
            .collect();

        let item_table: Vec<Option<String>> = raw
            .items
            .into_iter()
            .map(|iid| {
                if vocab.item_meta.contains_key(&iid) {
                    Some(iid)
                } else {
                    None
                }
            })
            .collect();

        let mut trajectories = Vec::with_capacity(raw.trajectories.len());
        let mut cum_weights = Vec::with_capacity(raw.trajectories.len());
        let mut total_weight = 0.0f64;
        let mut bracket_indices: [Vec<usize>; 4] = Default::default();
        let mut bracket_cum_weights: [Vec<f64>; 4] = Default::default();
        let mut bracket_total_weights = [0.0f64; 4];

        for tr in &raw.trajectories {
            let mut rounds = BTreeMap::new();
            for (sr, rb) in &tr.rounds {
                if let Some(board) = convert_board(rb, &champ_table, &item_table) {
                    rounds.insert(sr.clone(), board);
                }
            }
            if rounds.is_empty() {
                continue;
            }
            let mut tr_ordered_rounds: Vec<(u8, u8, String)> = rounds
                .keys()
                .filter_map(|sr| parse_stage_round(sr).map(|(st, rn)| (st, rn, sr.clone())))
                .collect();
            tr_ordered_rounds.sort();

            let w = (tr.weight as f64).max(0.01);
            total_weight += w;
            cum_weights.push(total_weight);
            let t_idx = trajectories.len();
            let clean_place = tr.real_placement.filter(|&p| (1..=8).contains(&p));
            if let Some(pl) = clean_place {
                let b_idx = ((pl - 1) / 2).min(3) as usize;
                bracket_total_weights[b_idx] += w;
                bracket_indices[b_idx].push(t_idx);
                bracket_cum_weights[b_idx].push(bracket_total_weights[b_idx]);
            }
            trajectories.push(HumanPeerTrajectory {
                id: tr.id.clone(),
                tier: tr.tier.clone(),
                weight: tr.weight.max(0.01),
                portal: tr.portal.clone(),
                real_placement: clean_place,
                riot_lobby_id: tr.riot_lobby_id.clone(),
                rounds,
                ordered_rounds: tr_ordered_rounds,
            });
        }

        let mut round_fallback: BTreeMap<String, Vec<HumanPeerBoard>> = BTreeMap::new();
        for (sr, boards) in &raw.round_fallback {
            let valid: Vec<HumanPeerBoard> = boards
                .iter()
                .filter_map(|rb| convert_board(rb, &champ_table, &item_table))
                .collect();
            if !valid.is_empty() {
                round_fallback.insert(sr.clone(), valid);
            }
        }

        // Guarantee every trajectory round exists in fallback ONLY for legacy trajectory-less pools.
        for tr in &trajectories {
            for (sr, bd) in &tr.rounds {
                let entry = round_fallback.entry(sr.clone()).or_default();
                if entry.len() < 16 {
                    entry.push(bd.clone());
                }
            }
        }

        if trajectories.is_empty() && round_fallback.is_empty() {
            return Err(MacroEnvError::InvalidConfig(
                "human peer board pool contains 0 valid boards for active SeasonVocab".to_string(),
            ));
        }

        let mut ordered_rounds: Vec<(u8, u8, String)> = round_fallback
            .keys()
            .filter_map(|sr| parse_stage_round(sr).map(|(st, rn)| (st, rn, sr.clone())))
            .collect();
        ordered_rounds.sort();

        let all_brackets_ready = bracket_indices.iter().all(|b| !b.is_empty());
        Ok(Self {
            trajectories,
            stratified: raw.stratified && all_brackets_ready,
            cum_weights,
            total_weight,
            bracket_indices,
            bracket_cum_weights,
            bracket_total_weights,
            round_fallback,
            ordered_rounds,
        })
    }

    #[inline]
    pub fn num_trajectories(&self) -> usize {
        self.trajectories.len()
    }

    #[inline]
    pub fn num_fallback_rounds(&self) -> usize {
        self.round_fallback.len()
    }

    /// Samples one trajectory index weighted by tier weight.
    pub fn sample_trajectory_index(&self, rng: &mut MacroRng) -> Option<usize> {
        if self.trajectories.is_empty() || self.total_weight <= 0.0 {
            return None;
        }
        let target = (rng.next_f32_01() as f64) * self.total_weight;
        let idx = self
            .cum_weights
            .partition_point(|&cw| cw <= target)
            .min(self.trajectories.len() - 1);
        Some(idx)
    }

    fn sample_from_bracket(&self, bracket: usize, rng: &mut MacroRng) -> Option<usize> {
        let idxs = self.bracket_indices.get(bracket)?;
        let cws = self.bracket_cum_weights.get(bracket)?;
        let tot = *self.bracket_total_weights.get(bracket)?;
        if idxs.is_empty() || tot <= 0.0 {
            return None;
        }
        let target = (rng.next_f32_01() as f64) * tot;
        let pos = cws.partition_point(|&cw| cw <= target).min(idxs.len() - 1);
        Some(idxs[pos])
    }

    /// Samples `count` distinct trajectory indices.
    /// When `self.stratified == true`, draws strictly according to the unbiased 7-opponent
    /// rank distribution `{1-2 x2, 3-4 x2, 5-6 x2, 7-8 x1}` (shuffled across seats) with
    /// distinct `riot_lobby_id` isolation when available.
    pub fn sample_distinct_trajectories(&self, count: usize, rng: &mut MacroRng) -> Vec<usize> {
        if self.trajectories.is_empty() || count == 0 {
            return Vec::new();
        }
        let mut chosen = Vec::with_capacity(count);
        let mut seen_idx = HashSet::with_capacity(count * 2);
        let mut seen_lobbies: HashSet<&str> = HashSet::with_capacity(count * 2);

        if self.stratified {
            let mut slot_brackets = [0usize, 0, 1, 1, 2, 2, 3];
            rng.shuffle(&mut slot_brackets);
            for slot_i in 0..count {
                let b = slot_brackets[slot_i % slot_brackets.len()];
                let bracket_len = self.bracket_indices[b].len();
                let mut picked_opt = None;
                for attempt in 0..16 {
                    if let Some(idx) = self.sample_from_bracket(b, rng) {
                        let lid = self.trajectories[idx].riot_lobby_id.as_str();
                        let lobby_ok = lid.is_empty() || attempt >= 8 || !seen_lobbies.contains(lid);
                        if lobby_ok && (!seen_idx.contains(&idx) || seen_idx.len() >= bracket_len) {
                            picked_opt = Some(idx);
                            break;
                        }
                        if picked_opt.is_none() {
                            picked_opt = Some(idx);
                        }
                    }
                }
                if let Some(idx) = picked_opt.or_else(|| self.sample_trajectory_index(rng)) {
                    seen_idx.insert(idx);
                    let lid = self.trajectories[idx].riot_lobby_id.as_str();
                    if !lid.is_empty() {
                        seen_lobbies.insert(lid);
                    }
                    chosen.push(idx);
                }
            }
            return chosen;
        }

        let max_attempts = count * 8;
        for _ in 0..max_attempts {
            if chosen.len() >= count {
                break;
            }
            if let Some(idx) = self.sample_trajectory_index(rng) {
                if seen_idx.insert(idx) || seen_idx.len() >= self.trajectories.len() {
                    chosen.push(idx);
                }
            }
        }
        while chosen.len() < count {
            if let Some(idx) = self.sample_trajectory_index(rng) {
                chosen.push(idx);
            } else {
                break;
            }
        }
        chosen
    }

    /// Resolves a board for `(traj_idx_opt, stage, round_num)` with **zero zombie fallback**:
    /// 1. Exact `stage-round` from the seat's assigned Diamond+ trajectory.
    /// 2. If the assigned trajectory lacks `stage-round` (e.g. after its real elimination round,
    ///    or an unrecorded intermediate round), holds that SAME trajectory's latest recorded board
    ///    `<= (stage, round_num)` (or its earliest board if before its first recorded round),
    ///    NEVER resurrecting into a different late-game survivor's `round_fallback[sr]` board!
    /// 3. `round_fallback` is used ONLY when `traj_idx_opt` is `None` (legacy trajectory-less pools).
    pub fn resolve_board_for_round(
        &self,
        traj_idx_opt: Option<usize>,
        stage: u8,
        round_num: u8,
        rng: &mut MacroRng,
    ) -> Option<&HumanPeerBoard> {
        let sr = format!("{stage}-{round_num}");
        if let Some(t_idx) = traj_idx_opt {
            if let Some(tr) = self.trajectories.get(t_idx) {
                if let Some(bd) = tr.rounds.get(&sr) {
                    return Some(bd);
                }
                let mut best_own_key: Option<&str> = None;
                for (st, rn, key) in &tr.ordered_rounds {
                    if (*st, *rn) <= (stage, round_num) {
                        best_own_key = Some(key.as_str());
                    } else {
                        break;
                    }
                }
                let own_key = best_own_key
                    .or_else(|| tr.ordered_rounds.first().map(|(_, _, k)| k.as_str()));
                if let Some(k) = own_key {
                    if let Some(bd) = tr.rounds.get(k) {
                        return Some(bd);
                    }
                }
            }
        }

        if let Some(list) = self.round_fallback.get(&sr) {
            if !list.is_empty() {
                let pick = rng.gen_range_usize(list.len());
                return Some(&list[pick]);
            }
        }

        // Nearest fallback <= (stage, round_num), else earliest available round
        let mut best_key: Option<&str> = None;
        for (st, rn, key) in &self.ordered_rounds {
            if (*st, *rn) <= (stage, round_num) {
                best_key = Some(key.as_str());
            } else {
                break;
            }
        }
        let key = best_key.or_else(|| self.ordered_rounds.first().map(|(_, _, k)| k.as_str()))?;
        let list = self.round_fallback.get(key)?;
        if list.is_empty() {
            return None;
        }
        let pick = rng.gen_range_usize(list.len());
        Some(&list[pick])
    }
}
