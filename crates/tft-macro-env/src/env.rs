//! Full Rust 8-Player Macro Simulation Environment (`MacroEnv`, 1-1 to Game Over).
//!
//! Integrates:
//! - `SeasonDataPack` (`data/s19_19.1b`) + `SeasonCompiler` + `tft-sim-core`
//! - Exact `SharedChampionPool` refcounting & Champion Duplicator super-draw boundary
//! - Auto 3-of-a-kind starring-up with item merging & zero-loss overflow ejection
//! - All 18 S19 unlockable champion quests
//! - All 14 S19 augment macro hooks & all 5 S19 trait macro hooks
//! - Official TFT matchmaking exclusion pool tracker (`8->4..2->0`, elimination reset, ghosts)
//! - Exact 2040-byte legal action mask & G2 Contract v1 Player-View `[75, 32]` encoder

use crate::action::MacroAction;
use crate::error::MacroEnvError;
use crate::heuristic::{
    choose_heuristic_action, choose_profile_action, compute_board_power, HeuristicStyle,
    OpponentProfile,
};
use crate::human_peers::HumanPeerBoardPool;
use crate::macro_hooks::{
    aggregate_augment_modifiers, apply_pre_combat_trait_macro_hooks,
    compute_augment_acquire_effects, process_post_combat_trait_hooks, PlayerTraitMacroState,
};
use crate::matchmaking::MatchmakingTracker;
use crate::pool::SharedChampionPool;
use crate::public_view::{
    can_apply_item_to_unit, compute_action_mask_into, compute_active_traits_from_units,
    encode_public_view_into, ActionMaskRules, BoardUnitView, ItemSlotView, LootOrbView,
    ModalChoiceView, OpponentScoutView, PublicPlayerView, ShopSlotView,
};
use crate::quests::{PlayerUnlockState, QuestUnitSnapshot};
use crate::rng::MacroRng;
use crate::vocab::{
    augment_tier_to_code, is_full_duplicator_item, is_golden_remover_item,
    is_lesser_duplicator_item, is_reforger_item, is_remover_item, is_tacticians_team_size_item,
    is_thiefs_gloves_item, is_tiny_duplicator_item, ContractMetadata, SeasonVocab, ACTION_MASK_LEN,
    BENCH_SLOTS, BLUE_BOARD_SLOTS, BLUE_ROW_OFFSET, BOARD_COLS, CHALLENGER_LP_REWARDS, ITEM_SLOTS,
    LOOT_ORB_ANCHORS, MODAL_SLOTS, NUM_SEATS, OBS_FLAT_LEN, ORB_SLOTS, SHOP_SLOTS, UNIT_SLOTS,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use tft_compiler::{CompiledMatchup, SeasonCompiler};
use tft_hooks::LOOT_KIND_GOLD_DROP;
use tft_schema::{
    AugmentTier, ItemCategory, MatchupFile, RoundKind, SeasonDataPack, SimConfigOverrides,
    TeamSetup, UnitPlacement,
};
use tft_sim_core::stats::recompute_dirty_units;
use tft_sim_core::{
    BuffInstance, BuffKind, CombatOutcomeSummary, CombatWinner, EffectId, StackingPolicy, StatKind,
    StatModifier, Team, MAX_BUFFS,
};

/// Base effect ID for pre-combat carried permanent stacks (`+6 AP` per stack).
const PERM_STACK_EFFECT_ID: EffectId = EffectId(0xA100_0001);
/// Base effect ID for Stage 1 PvE minion stat scaling.
const PVE_SCALING_EFFECT_ID: EffectId = EffectId(0xA100_0002);

/// Configuration options for a `MacroEnv` room.
#[derive(Clone, Debug)]
pub struct MacroEnvConfig {
    /// Maximum actions allowed per seat in a single prep phase before auto-ending prep (anti-stall).
    pub max_actions_per_prep: u16,
    /// Adds small dense shaping rewards alongside Challenger LP terminal reward.
    pub enable_step_shaping: bool,
    /// Automatically executes built-in deterministic heuristic opponents for seats `1..7`.
    pub auto_run_ai_seats: bool,
    /// Optional `SimConfigOverrides` forwarded to `SeasonCompiler::compile_matchup`.
    pub sim_config_overrides: Option<SimConfigOverrides>,
}

impl Default for MacroEnvConfig {
    fn default() -> Self {
        Self {
            max_actions_per_prep: 64,
            enable_step_shaping: true,
            auto_run_ai_seats: true,
            sim_config_overrides: None,
        }
    }
}

/// Persistent champion instance owned by a player on their board or bench.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitEntity {
    pub uid: u32,
    pub champion_id: String,
    pub star: u8,
    pub items: Vec<String>,
    pub permanent_stacks: u16,
}

/// Arena loot orb waiting to be collected by a player.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalLootOrb {
    pub orb_idx: u8,
    pub tier: String,
    pub x: i32,
    pub y: i32,
    pub gold: i32,
    pub items: Vec<String>,
    /// Champion cost tiers to draw from `SharedChampionPool` when collected (preserves pool conservation).
    pub champion_costs: Vec<u8>,
}

/// Scheduled round entry derived from `macro_rules.round_timeline` + Stage 7+ continuation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundSpec {
    pub stage_round: String,
    pub stage: u8,
    pub round_num: u8,
    pub kind: RoundKind,
    pub has_augment: bool,
    pub has_carousel: bool,
    pub notes: Option<String>,
}

/// Complete internal state for one player seat (`0..8`).
#[derive(Clone, Debug)]
pub struct PlayerSeat {
    pub seat_idx: u8,
    pub hp: i16,
    pub pre_round_hp: i16,
    pub alive: bool,
    pub placement: Option<u8>,
    pub gold: i32,
    pub level: u8,
    pub xp: u16,
    pub streak: i16,
    pub free_rerolls: u16,
    pub shop_locked: bool,
    pub max_interest_cap: u8,
    pub next_uid: u32,
    pub shop: [ShopSlotView; SHOP_SLOTS],
    /// Blue-local board slots `0..28` (`tile_id = 28 + slot`, `local_row = slot / 7`, `col = slot % 7`).
    pub board: BTreeMap<usize, UnitEntity>,
    /// Bench slots `0..9`.
    pub bench: BTreeMap<usize, UnitEntity>,
    /// Item inventory slots `0..15`.
    pub items: BTreeMap<usize, String>,
    /// Overflow buffer ensuring zero lost items if inventory temporarily hits 15/15 during star-up/sell.
    pub pending_overflow_items: Vec<String>,
    /// Reusable consumables (e.g. Golden Item Remover) returned automatically at the start of next round.
    pub deferred_next_round_items: Vec<String>,
    pub augments: Vec<String>,
    pub modal_choices: Vec<ModalChoiceView>,
    pub loot_orbs: BTreeMap<u8, InternalLootOrb>,
    pub unlock_state: PlayerUnlockState,
    pub trait_macro: PlayerTraitMacroState,
    pub prep_actions_taken: u16,
    pub last_round_hp_delta: i16,
    pub last_round_won_pvp: bool,
}

impl PlayerSeat {
    fn new(seat_idx: u8, vocab: &SeasonVocab) -> Self {
        Self {
            seat_idx,
            hp: 100,
            pre_round_hp: 100,
            alive: true,
            placement: None,
            gold: 0,
            level: 1,
            xp: 0,
            streak: 0,
            free_rerolls: 0,
            shop_locked: false,
            max_interest_cap: 5,
            next_uid: 1,
            shop: std::array::from_fn(|s| ShopSlotView {
                slot: s as u8,
                champion_id: None,
                cost: 0,
                purchased: true,
            }),
            board: BTreeMap::new(),
            bench: BTreeMap::new(),
            items: BTreeMap::new(),
            pending_overflow_items: Vec::new(),
            deferred_next_round_items: Vec::new(),
            augments: Vec::new(),
            modal_choices: Vec::new(),
            loot_orbs: BTreeMap::new(),
            unlock_state: PlayerUnlockState::new(vocab),
            trait_macro: PlayerTraitMacroState::default(),
            prep_actions_taken: 0,
            last_round_hp_delta: 0,
            last_round_won_pvp: false,
        }
    }

    #[inline]
    fn alloc_uid(&mut self) -> u32 {
        let uid = self.next_uid;
        self.next_uid = self.next_uid.wrapping_add(1).max(1);
        uid
    }

    /// Team size cap matching locked G2 Contract v1 (#12):
    /// `min(level + count(Tactician/ForceOfNature items across board + bench + items), 12)`.
    pub fn team_size_cap(&self) -> usize {
        let mut fon = 0usize;
        for u in self.board.values().chain(self.bench.values()) {
            for iid in &u.items {
                if is_tacticians_team_size_item(iid) {
                    fon += 1;
                }
            }
        }
        for iid in self.items.values() {
            if is_tacticians_team_size_item(iid) {
                fon += 1;
            }
        }
        ((self.level as usize) + fon).min(12)
    }

    pub fn first_free_bench_slot(&self) -> Option<usize> {
        (0..BENCH_SLOTS).find(|s| !self.bench.contains_key(s))
    }

    pub fn first_free_item_slot(&self) -> Option<usize> {
        (0..ITEM_SLOTS).find(|s| !self.items.contains_key(s))
    }

    pub fn first_free_orb_slot(&self) -> Option<u8> {
        (0..ORB_SLOTS as u8).find(|idx| !self.loot_orbs.contains_key(idx))
    }

    /// Inserts an item into the first free inventory slot, or buffers in `pending_overflow_items`
    /// if all 15 slots are temporarily occupied (guarantees ZERO lost items).
    pub fn add_item_lossless(&mut self, item_id: String) {
        if let Some(slot) = self.first_free_item_slot() {
            self.items.insert(slot, item_id);
        } else {
            self.pending_overflow_items.push(item_id);
        }
    }

    /// Drains any overflow-buffered items into newly freed inventory slots.
    pub fn drain_overflow_items(&mut self) {
        while !self.pending_overflow_items.is_empty() {
            if let Some(slot) = self.first_free_item_slot() {
                let item_id = self.pending_overflow_items.remove(0);
                self.items.insert(slot, item_id);
            } else {
                break;
            }
        }
    }

    pub fn xp_to_next(&self, vocab: &SeasonVocab) -> u16 {
        if self.level >= 10 {
            return 0;
        }
        let req = vocab.xp_required_for_level(self.level);
        req.saturating_sub(self.xp)
    }

    pub fn grant_xp(&mut self, vocab: &SeasonVocab, amount: u16) {
        if self.level >= 10 || amount == 0 {
            return;
        }
        self.xp = self.xp.saturating_add(amount);
        while self.level < 10 {
            let req = vocab.xp_required_for_level(self.level);
            if req == 0 || self.xp < req {
                break;
            }
            self.xp -= req;
            self.level += 1;
        }
        if self.level >= 10 {
            self.xp = 0;
        }
    }

    pub fn active_traits(&self, vocab: &SeasonVocab) -> BTreeMap<String, u32> {
        compute_active_traits_from_units(
            vocab,
            self.board
                .values()
                .map(|u| (u.champion_id.as_str(), u.items.as_slice())),
        )
    }

    pub fn count_star1_copies(&self, champ_id: &str) -> usize {
        self.count_star_copies(champ_id, 1)
    }

    pub fn count_star_copies(&self, champ_id: &str, star: u8) -> usize {
        self.board
            .values()
            .chain(self.bench.values())
            .filter(|u| u.champion_id == champ_id && u.star == star)
            .count()
    }

    pub fn total_item_count(&self) -> usize {
        let on_units: usize = self
            .board
            .values()
            .chain(self.bench.values())
            .map(|u| u.items.len())
            .sum();
        on_units + self.items.len() + self.pending_overflow_items.len()
    }
}

/// Step result returned by `MacroEnv::step`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StepOutcome {
    pub reward: f32,
    pub done: bool,
    pub placement: Option<u8>,
    pub round_advanced: bool,
    pub stage: u8,
    pub round_num: u8,
}

/// Public per-seat macro/combat telemetry snapshot (used by RL reward shaping, High-Regret
/// turn extraction, and `VecMacroEnv.get_seat_stats` / `get_batch_step_metrics`).
#[derive(Clone, Debug, PartialEq)]
pub struct SeatStats {
    pub hp: i16,
    pub gold: i32,
    pub level: u8,
    pub stage: u8,
    pub round: u8,
    pub streak: i16,
    pub board_power: f32,
    pub alive_count: u8,
    pub last_combat_hp_delta: i16,
    pub placement: u8,
    pub done: bool,
}

/// Complete 8-player Rust TFT macro simulation room driven strictly by `SeasonDataPack` + `SeasonCompiler`.
#[derive(Clone)]
pub struct MacroEnv {
    compiler: Arc<SeasonCompiler>,
    vocab: Arc<SeasonVocab>,
    config: MacroEnvConfig,
    timeline: Vec<RoundSpec>,
    round_index: usize,
    phase: String,
    prep_remaining_sec: f32,
    pool: SharedChampionPool,
    matchmaking: MatchmakingTracker,
    seats: [PlayerSeat; NUM_SEATS],
    opponent_profiles: [Option<OpponentProfile>; NUM_SEATS],
    human_peer_pool: Option<Arc<HumanPeerBoardPool>>,
    human_peer_seat_mask: u8,
    human_peer_trajectories: [Option<usize>; NUM_SEATS],
    rng: MacroRng,
    base_seed: u64,
    combats_simulated: u64,
    total_steps: u64,
}

impl MacroEnv {
    /// Loads `SeasonDataPack` from `data_dir` (e.g. `data/s19_19.1b`), compiles `SeasonCompiler`
    /// and `SeasonVocab`, and initializes an 8-player match at `seed`.
    pub fn from_dir(
        data_dir: impl AsRef<Path>,
        seed: u64,
        config: MacroEnvConfig,
    ) -> Result<Self, MacroEnvError> {
        let compiler = Arc::new(SeasonCompiler::from_dir(data_dir)?);
        let vocab = Arc::new(SeasonVocab::from_pack(compiler.pack())?);
        Ok(Self::from_shared(compiler, vocab, seed, config))
    }

    /// Constructs a new `MacroEnv` sharing pre-validated immutable `SeasonCompiler` and `SeasonVocab`
    /// (zero data-pack reload cost across `N` parallel `VecMacroEnv` rooms!).
    pub fn from_shared(
        compiler: Arc<SeasonCompiler>,
        vocab: Arc<SeasonVocab>,
        seed: u64,
        config: MacroEnvConfig,
    ) -> Self {
        let timeline = build_full_timeline(compiler.pack());
        let seats = std::array::from_fn(|s| PlayerSeat::new(s as u8, &vocab));
        let pool = SharedChampionPool::new(&vocab);
        let mut env = Self {
            compiler,
            vocab,
            config,
            timeline,
            round_index: 0,
            phase: "prep".to_string(),
            prep_remaining_sec: 30.0,
            pool,
            matchmaking: MatchmakingTracker::new(),
            seats,
            opponent_profiles: std::array::from_fn(|_| None),
            human_peer_pool: None,
            human_peer_seat_mask: 0,
            human_peer_trajectories: [None; NUM_SEATS],
            rng: MacroRng::new(seed),
            base_seed: seed,
            combats_simulated: 0,
            total_steps: 0,
        };
        env.reset(seed);
        env
    }

    /// Resets the 8-player match deterministically to `1-1` Opening Carousel -> `1-2` Prep Phase.
    pub fn reset(&mut self, seed: u64) {
        self.base_seed = seed;
        self.rng = MacroRng::new(seed);
        self.pool = SharedChampionPool::new(&self.vocab);
        self.pool.permute_hidden_bag_order(&mut self.rng);
        self.matchmaking.reset();
        self.seats = std::array::from_fn(|s| PlayerSeat::new(s as u8, &self.vocab));
        self.human_peer_trajectories = [None; NUM_SEATS];
        self.assign_human_peer_trajectories();
        self.round_index = 0;
        self.phase = "prep".to_string();
        self.prep_remaining_sec = 30.0;
        self.combats_simulated = 0;
        self.total_steps = 0;

        // Resolve 1-1 Opening Carousel (every seat gets a 1-cost champion + random component)
        self.resolve_carousel_round(1);
        // Enter 1-2 Prep Phase
        self.round_index = 1;
        self.enter_prep_round();
    }

    // -----------------------------------------------------------------------
    // Read-Only Inspection & G2 Contract v1 APIs
    // -----------------------------------------------------------------------

    #[inline]
    pub fn vocab(&self) -> &SeasonVocab {
        &self.vocab
    }

    #[inline]
    pub fn compiler(&self) -> &SeasonCompiler {
        &self.compiler
    }

    #[inline]
    pub fn contract_metadata(&self) -> &ContractMetadata {
        &self.vocab.metadata
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.phase == "gameover" || !self.seats[0].alive
    }

    #[inline]
    pub fn is_match_over(&self) -> bool {
        self.phase == "gameover"
    }

    #[inline]
    pub fn phase(&self) -> &str {
        &self.phase
    }

    #[inline]
    pub fn current_round_spec(&self) -> RoundSpec {
        self.round_spec_at(self.round_index)
    }

    #[inline]
    pub fn seat(&self, seat_idx: usize) -> &PlayerSeat {
        &self.seats[seat_idx]
    }

    #[inline]
    pub fn seat_mut(&mut self, seat_idx: usize) -> &mut PlayerSeat {
        &mut self.seats[seat_idx]
    }

    #[inline]
    pub fn pool(&self) -> &SharedChampionPool {
        &self.pool
    }

    #[inline]
    pub fn pool_mut(&mut self) -> &mut SharedChampionPool {
        &mut self.pool
    }

    #[inline]
    pub fn matchmaking(&self) -> &MatchmakingTracker {
        &self.matchmaking
    }

    #[inline]
    pub fn matchmaking_mut(&mut self) -> &mut MatchmakingTracker {
        &mut self.matchmaking
    }

    #[inline]
    pub fn candidate_opponents_mask(&self, seat_idx: usize) -> u8 {
        self.matchmaking.candidate_opponents_mask(seat_idx)
    }

    #[inline]
    pub fn combats_simulated(&self) -> u64 {
        self.combats_simulated
    }

    #[inline]
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    #[inline]
    pub fn placement(&self, seat_idx: usize) -> Option<u8> {
        self.seats[seat_idx].placement
    }

    /// Configures a custom Reality-Calibrated `OpponentProfile` for a specific opponent seat (`1..8`).
    pub fn set_opponent_profile(&mut self, seat_idx: usize, profile: Option<OpponentProfile>) {
        if seat_idx > 0 && seat_idx < NUM_SEATS {
            self.opponent_profiles[seat_idx] = profile;
        }
    }

    /// Applies up to 7 `OpponentProfile`s to opponent seats `1..8` (cycling if `1..6` provided;
    /// empty slice restores built-in default `HeuristicStyle::for_seat`).
    pub fn set_opponent_profiles(&mut self, profiles: &[OpponentProfile]) {
        if profiles.is_empty() {
            self.clear_opponent_profiles();
            return;
        }
        for k in 0..(NUM_SEATS - 1) {
            self.opponent_profiles[1 + k] = Some(profiles[k % profiles.len()].clone());
        }
    }

    /// Clears all custom opponent profiles, restoring built-in default heuristics on seats `1..8`.
    pub fn clear_opponent_profiles(&mut self) {
        for slot in &mut self.opponent_profiles {
            *slot = None;
        }
    }

    /// Sets optional `SimConfigOverrides` forwarded to `SeasonCompiler::compile_matchup` & CRN search.
    pub fn set_sim_config_overrides(&mut self, overrides: Option<SimConfigOverrides>) {
        self.config.sim_config_overrides = overrides;
    }

    /// Parses and sets optional `SimConfigOverrides` from JSON (`None` or empty string clears overrides).
    pub fn set_sim_config_overrides_json(
        &mut self,
        overrides_json: Option<&str>,
    ) -> Result<(), MacroEnvError> {
        match overrides_json {
            None => {
                self.config.sim_config_overrides = None;
                Ok(())
            }
            Some(raw) if raw.trim().is_empty() => {
                self.config.sim_config_overrides = None;
                Ok(())
            }
            Some(raw) => {
                let parsed: SimConfigOverrides = serde_json::from_str(raw)?;
                self.config.sim_config_overrides = Some(parsed);
                Ok(())
            }
        }
    }

    /// Attaches a round-by-round Diamond+ `HumanPeerBoardPool` to opponent seats selected by
    /// `seat_mask` (bit `s` for seat `s in 1..=7`; bit 0 is always ignored).
    pub fn set_human_peer_pool(
        &mut self,
        pool: Option<Arc<HumanPeerBoardPool>>,
        seat_mask: u8,
    ) {
        self.human_peer_pool = pool;
        self.human_peer_seat_mask = if self.human_peer_pool.is_some() {
            seat_mask & 0xFE
        } else {
            0
        };
        self.human_peer_trajectories = [None; NUM_SEATS];
        self.assign_human_peer_trajectories();
        if self.human_peer_pool.is_some() && self.phase == "prep" {
            let spec = self.current_round_spec();
            if spec.stage >= 2
                && matches!(
                    spec.kind,
                    RoundKind::Pvp | RoundKind::AugmentPvp | RoundKind::Encounter
                )
            {
                self.apply_human_peer_boards_for_current_round(&spec);
            }
        }
    }

    /// Clears any attached `HumanPeerBoardPool`, restoring heuristic/neural opponent prep.
    pub fn clear_human_peer_pool(&mut self) {
        self.human_peer_pool = None;
        self.human_peer_seat_mask = 0;
        self.human_peer_trajectories = [None; NUM_SEATS];
    }

    /// Returns `true` when opponent `seat_idx` (`1..7`) is driven by the attached `HumanPeerBoardPool`.
    #[inline]
    pub fn is_human_peer_seat(&self, seat_idx: usize) -> bool {
        self.human_peer_pool.is_some()
            && seat_idx > 0
            && seat_idx < NUM_SEATS
            && ((self.human_peer_seat_mask >> seat_idx) & 1) != 0
    }

    fn assign_human_peer_trajectories(&mut self) {
        let Some(pool) = self.human_peer_pool.clone() else {
            return;
        };
        let seats_masked: Vec<usize> = (1..NUM_SEATS)
            .filter(|&s| ((self.human_peer_seat_mask >> s) & 1) != 0)
            .collect();
        if seats_masked.is_empty() {
            return;
        }
        let picked = pool.sample_distinct_trajectories(seats_masked.len(), &mut self.rng);
        for (i, &s) in seats_masked.iter().enumerate() {
            self.human_peer_trajectories[s] = picked.get(i).copied();
        }
    }

    fn apply_human_peer_boards_for_current_round(&mut self, spec: &RoundSpec) {
        let Some(pool) = self.human_peer_pool.clone() else {
            return;
        };
        for seat_idx in 1..NUM_SEATS {
            if !self.seats[seat_idx].alive || ((self.human_peer_seat_mask >> seat_idx) & 1) == 0 {
                continue;
            }
            let traj_idx = self.human_peer_trajectories[seat_idx];
            let Some(board_snap) = pool
                .resolve_board_for_round(traj_idx, spec.stage, spec.round_num, &mut self.rng)
                .cloned()
            else {
                continue;
            };

            // Return all previously held champion copies (board, bench, shop) to SharedChampionPool
            // so exact pool conservation holds and Seat 0's shop feels authentic peer contention.
            let old_board: Vec<UnitEntity> = self.seats[seat_idx].board.values().cloned().collect();
            let old_bench: Vec<UnitEntity> = self.seats[seat_idx].bench.values().cloned().collect();
            self.seats[seat_idx].board.clear();
            self.seats[seat_idx].bench.clear();
            self.seats[seat_idx].modal_choices.clear();
            self.seats[seat_idx].loot_orbs.clear();
            for u in old_board.into_iter().chain(old_bench.into_iter()) {
                let copies = SeasonVocab::star_copy_count(u.star);
                self.pool.return_copies(&u.champion_id, copies);
            }
            self.return_shop_to_pool(seat_idx);

            for u in &board_snap.units {
                let copies = SeasonVocab::star_copy_count(u.star);
                self.pool.take_with_superdraw(&u.champion_id, copies);
                let uid = self.seats[seat_idx].alloc_uid();
                self.seats[seat_idx].board.insert(
                    u.slot,
                    UnitEntity {
                        uid,
                        champion_id: u.champion_id.clone(),
                        star: u.star,
                        items: u.items.clone(),
                        permanent_stacks: 0,
                    },
                );
            }

            // Inject real human opponent bench units into `seat.bench` & deduct copies from
            // `SharedChampionPool` so Seat 0 experiences authentic bench-hold peer contention!
            for u in &board_snap.bench {
                if u.slot >= BENCH_SLOTS || self.seats[seat_idx].bench.contains_key(&u.slot) {
                    continue;
                }
                let copies = SeasonVocab::star_copy_count(u.star);
                self.pool.take_with_superdraw(&u.champion_id, copies);
                let uid = self.seats[seat_idx].alloc_uid();
                self.seats[seat_idx].bench.insert(
                    u.slot,
                    UnitEntity {
                        uid,
                        champion_id: u.champion_id.clone(),
                        star: u.star,
                        items: u.items.clone(),
                        permanent_stacks: 0,
                    },
                );
            }

            let deployed = self.seats[seat_idx].board.len() as u8;
            self.seats[seat_idx].level = board_snap.level.max(deployed).clamp(1, 10);
            self.seats[seat_idx].gold = board_snap.gold.max(0);
            self.seats[seat_idx].shop_locked = false;
            self.refresh_board_quests(seat_idx);
        }
    }

    /// Returns macro & combat statistics for `seat_idx` (`0..8`).
    pub fn seat_stats(&self, seat_idx: usize) -> SeatStats {
        let seat = &self.seats[seat_idx];
        let spec = self.current_round_spec();
        let active_traits = seat.active_traits(&self.vocab);
        let board_power = compute_board_power(
            &self.vocab,
            seat.board
                .values()
                .map(|u| (u.champion_id.as_str(), u.star, u.items.len())),
            &active_traits,
        );
        let alive_count = self.seats.iter().filter(|s| s.alive).count() as u8;
        let done = if seat_idx == 0 {
            self.is_done()
        } else {
            !seat.alive || self.phase == "gameover"
        };
        SeatStats {
            hp: seat.hp.max(0),
            gold: seat.gold,
            level: seat.level,
            stage: spec.stage,
            round: spec.round_num,
            streak: seat.streak,
            board_power,
            alive_count,
            last_combat_hp_delta: seat.last_round_hp_delta,
            placement: seat.placement.unwrap_or(0),
            done,
        }
    }

    /// Mutates internal hidden bag permutation and PRNG state (strictly for Player-View invariance testing!).
    pub fn mutate_hidden_state_for_audit(&mut self, new_seed: u64) {
        let mut audit_rng = MacroRng::new(new_seed);
        self.pool.permute_hidden_bag_order(&mut audit_rng);
        self.rng.set_state(new_seed ^ 0xDEAD_BEEF_CAFE_BABEu64);
    }

    /// Builds a strict Player-View Only `PublicPlayerView` for `seat_idx` (ZERO hidden bag/RNG leaks).
    pub fn public_player_view(&self, seat_idx: usize) -> PublicPlayerView {
        let seat = &self.seats[seat_idx];
        let spec = self.current_round_spec();
        let cand_mask = self.matchmaking.candidate_opponents_mask(seat_idx);

        let board: Vec<BoardUnitView> = seat
            .board
            .iter()
            .map(|(&slot, u)| {
                let local_row = (slot / BOARD_COLS) as i8;
                let col = (slot % BOARD_COLS) as i8;
                BoardUnitView {
                    unit_id: u.uid,
                    champion_id: u.champion_id.clone(),
                    star: u.star,
                    row: (BLUE_ROW_OFFSET as i8) + local_row,
                    col,
                    items: u.items.clone(),
                    hp_ratio: 1.0,
                    mana_ratio: 0.0,
                    team: "Blue".to_string(),
                    casting: false,
                    alive: true,
                    permanent_stacks: u.permanent_stacks,
                    is_summon: false,
                }
            })
            .collect();

        let bench: Vec<BoardUnitView> = seat
            .bench
            .iter()
            .map(|(&bslot, u)| BoardUnitView {
                unit_id: u.uid,
                champion_id: u.champion_id.clone(),
                star: u.star,
                row: -1,
                col: bslot as i8,
                items: u.items.clone(),
                hp_ratio: 1.0,
                mana_ratio: 0.0,
                team: "Blue".to_string(),
                casting: false,
                alive: true,
                permanent_stacks: u.permanent_stacks,
                is_summon: false,
            })
            .collect();

        let items: Vec<ItemSlotView> = seat
            .items
            .iter()
            .map(|(&slot, iid)| ItemSlotView {
                slot: slot as u8,
                item_id: iid.clone(),
                is_consumable: self.vocab.is_consumable(iid),
            })
            .collect();

        let loot_orbs: Vec<LootOrbView> = seat
            .loot_orbs
            .values()
            .map(|o| LootOrbView {
                orb_idx: o.orb_idx,
                tier: o.tier.clone(),
                x: o.x,
                y: o.y,
            })
            .collect();

        let mut opponents = Vec::with_capacity(NUM_SEATS - 1);
        for k in 0..(NUM_SEATS - 1) {
            let opp_s = (seat_idx + 1 + k) % NUM_SEATS;
            let opp = &self.seats[opp_s];
            let opp_units: Vec<BoardUnitView> = if opp.alive {
                opp.board
                    .iter()
                    .map(|(&slot, u)| {
                        let local_row = (slot / BOARD_COLS) as i8;
                        let col = (slot % BOARD_COLS) as i8;
                        BoardUnitView {
                            unit_id: u.uid,
                            champion_id: u.champion_id.clone(),
                            star: u.star,
                            row: (BLUE_ROW_OFFSET as i8) + local_row,
                            col,
                            items: u.items.clone(),
                            hp_ratio: 1.0,
                            mana_ratio: 0.0,
                            team: "Blue".to_string(),
                            casting: false,
                            alive: true,
                            permanent_stacks: u.permanent_stacks,
                            is_summon: false,
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let opp_traits = if opp.alive {
                opp.active_traits(&self.vocab)
            } else {
                BTreeMap::new()
            };
            let is_cand = opp.alive && (((cand_mask >> opp_s) & 1) != 0);
            opponents.push(OpponentScoutView {
                seat_idx: opp_s as u8,
                hp: opp.hp.max(0),
                alive: opp.alive,
                level: opp.level,
                gold_tier: (opp.gold.max(0) / 10).min(10) as u8,
                augments: opp.augments.clone(),
                active_traits: opp_traits,
                units: opp_units,
                is_candidate_opponent: is_cand,
            });
        }

        let eff_phase = if !seat.alive || self.phase == "gameover" {
            "gameover".to_string()
        } else {
            self.phase.clone()
        };

        PublicPlayerView {
            self_seat: seat_idx as u8,
            phase: eff_phase,
            stage_round: spec.stage_round,
            stage: spec.stage,
            round_num: spec.round_num,
            prep_remaining_sec: self.prep_remaining_sec,
            gold: seat.gold,
            level: seat.level,
            xp_to_next: seat.xp_to_next(&self.vocab),
            streak: seat.streak,
            hp: seat.hp.max(0),
            free_rerolls: seat.free_rerolls,
            shop_locked: seat.shop_locked,
            shop: seat.shop.to_vec(),
            board,
            bench,
            items,
            modal_choices: seat.modal_choices.clone(),
            opponents,
            loot_orbs,
            candidate_opponents_mask: cand_mask,
            active_traits: seat.active_traits(&self.vocab),
            augments: seat.augments.clone(),
            placement_if_done: seat.placement,
        }
    }

    /// Computes effective economy action mask rules for `seat_idx` (including any augment cost overrides).
    pub fn action_mask_rules(&self, seat_idx: usize) -> ActionMaskRules {
        let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[seat_idx].augments);
        ActionMaskRules {
            roll_cost: agg.roll_cost_override.map_or(2, i32::from),
            xp_cost: agg.xp_cost_override.map_or(4, i32::from),
        }
    }

    /// Encodes the locked G2 Contract v1 `[75, 32]` observation tensor directly into `out`.
    pub fn encode_obs_into(&self, seat_idx: usize, out: &mut [f32; OBS_FLAT_LEN]) {
        let view = self.public_player_view(seat_idx);
        encode_public_view_into(&self.vocab, &view, out);
    }

    /// Computes the exact 2040-byte legal action mask for `seat_idx` directly into `out`.
    pub fn compute_mask_into(&self, seat_idx: usize, out: &mut [u8; ACTION_MASK_LEN]) {
        let view = self.public_player_view(seat_idx);
        let rules = self.action_mask_rules(seat_idx);
        compute_action_mask_into(&self.vocab, &view, rules, out);
    }

    /// Convenience helper encoding both observation `[75, 32]` and legal mask `[2040]` from a single view build.
    pub fn encode_obs_and_mask_into(
        &self,
        seat_idx: usize,
        obs_out: &mut [f32; OBS_FLAT_LEN],
        mask_out: &mut [u8; ACTION_MASK_LEN],
    ) {
        let view = self.public_player_view(seat_idx);
        let rules = self.action_mask_rules(seat_idx);
        encode_public_view_into(&self.vocab, &view, obs_out);
        compute_action_mask_into(&self.vocab, &view, rules, mask_out);
    }

    /// Verifies exact shared pool conservation across all 8 seats' boards, benches, and unpurchased shops.
    pub fn verify_pool_conservation(&self) -> Result<(), String> {
        let mut held: BTreeMap<String, u16> = BTreeMap::new();
        for seat in &self.seats {
            for u in seat.board.values().chain(seat.bench.values()) {
                *held.entry(u.champion_id.clone()).or_insert(0) +=
                    SeasonVocab::star_copy_count(u.star);
            }
            for sv in &seat.shop {
                if !sv.purchased {
                    if let Some(cid) = sv.champion_id.as_ref() {
                        *held.entry(cid.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        self.pool.verify_conservation(&held)
    }

    // -----------------------------------------------------------------------
    // Stepping API (Single-Agent Seat 0 + Multi-Seat Control)
    // -----------------------------------------------------------------------

    /// Applies one `MacroAction` for Seat 0 (RL agent). When Seat 0 ends prep (or hits
    /// `max_actions_per_prep`), runs seats `1..7` heuristic prep (if `auto_run_ai_seats`),
    /// executes full PvE/PvP combat via `tft-sim-core`, updates eliminations/quests/hooks,
    /// and advances to the next prep phase (or `gameover`).
    pub fn step(&mut self, action: MacroAction) -> Result<StepOutcome, MacroEnvError> {
        self.step_with_opponent_policy(action, |_| false, |_, _, _, _| None)
    }

    /// Applies one `MacroAction` for Seat 0 while allowing seats `1..7` to be driven by custom
    /// neural opponent policies (falling back to each seat's `OpponentProfile` or built-in heuristic
    /// when `has_neural(seat_idx)` is `false` or `choose_neural` returns `None`).
    pub fn step_with_opponent_policy<P, F>(
        &mut self,
        action: MacroAction,
        has_neural: P,
        mut choose_neural: F,
    ) -> Result<StepOutcome, MacroEnvError>
    where
        P: Fn(usize) -> bool,
        F: FnMut(usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>,
    {
        if self.is_done() {
            let spec = self.current_round_spec();
            return Ok(StepOutcome {
                reward: 0.0,
                done: true,
                placement: self.seats[0].placement,
                round_advanced: false,
                stage: spec.stage,
                round_num: spec.round_num,
            });
        }

        let mut mask = [0u8; ACTION_MASK_LEN];
        self.compute_mask_into(0, &mut mask);
        if !action.is_legal_in_mask(&mask) {
            return Err(MacroEnvError::InvalidAction {
                seat: 0,
                reason: format!("action {action:?} is masked illegal in current state"),
            });
        }

        self.total_steps += 1;
        let ended_prep = self.apply_seat_action_unchecked(0, action)?;

        let has_open_modal = self.seats[0].modal_choices.iter().any(|m| m.available);
        let auto_end = !has_open_modal
            && self.seats[0].prep_actions_taken >= self.config.max_actions_per_prep;

        let mut reward = 0.0f32;
        let mut round_advanced = false;

        if ended_prep || auto_end {
            if auto_end {
                self.auto_collect_all_orbs(0);
            }
            let hp_before = self.seats[0].hp;
            if self.config.auto_run_ai_seats {
                self.run_all_ai_prep_turns_with_policy(&has_neural, &mut choose_neural)?;
            }
            self.resolve_current_round_combat_and_advance()?;
            round_advanced = true;

            if self.config.enable_step_shaping {
                let hp_after = self.seats[0].hp.max(0);
                let hp_lost = (hp_before - hp_after).max(0) as f32;
                if self.seats[0].last_round_won_pvp {
                    reward += 0.25;
                }
                reward -= 0.02 * hp_lost;
            }
        }

        let done = self.is_done();
        let placement = self.seats[0].placement;
        if done {
            if let Some(rank) = placement {
                let idx = (rank.clamp(1, NUM_SEATS as u8) - 1) as usize;
                reward += CHALLENGER_LP_REWARDS[idx];
            }
        }

        let spec = self.current_round_spec();
        Ok(StepOutcome {
            reward,
            done,
            placement,
            round_advanced,
            stage: spec.stage,
            round_num: spec.round_num,
        })
    }

    /// Multi-seat API: applies a single validated action to any alive `seat_idx` (`0..8`).
    /// Returns `Ok(true)` if the action was `EndPrepPhase`. Caller invokes `resolve_round()`
    /// once all living seats finish prep.
    pub fn step_seat(&mut self, seat_idx: usize, action: MacroAction) -> Result<bool, MacroEnvError> {
        if seat_idx >= NUM_SEATS || !self.seats[seat_idx].alive || self.phase == "gameover" {
            return Err(MacroEnvError::InvalidAction {
                seat: seat_idx,
                reason: "seat is eliminated or game is over".to_string(),
            });
        }
        let mut mask = [0u8; ACTION_MASK_LEN];
        self.compute_mask_into(seat_idx, &mut mask);
        if !action.is_legal_in_mask(&mask) {
            return Err(MacroEnvError::InvalidAction {
                seat: seat_idx,
                reason: format!("action {action:?} is masked illegal"),
            });
        }
        self.apply_seat_action_unchecked(seat_idx, action)
    }

    /// Multi-seat API: applies a single validated action tuple `(action_type, arg0, arg1)` to any
    /// seat `0..8` without triggering AI turns or combat. Returns `Ok(true)` if the seat has
    /// finished prep (executed `EndPrepPhase`, hit `max_actions_per_prep` with no open modals, or
    /// is eliminated / game over).
    pub fn step_seat_tuple(
        &mut self,
        seat_idx: usize,
        a_type: u8,
        a0: u8,
        a1: u8,
    ) -> Result<bool, MacroEnvError> {
        if seat_idx >= NUM_SEATS {
            return Err(MacroEnvError::InvalidAction {
                seat: seat_idx,
                reason: format!("seat_idx {seat_idx} out of range 0..{NUM_SEATS}"),
            });
        }
        if !self.seats[seat_idx].alive || self.phase == "gameover" {
            return Ok(true);
        }
        let action = MacroAction::from_tuple(a_type, a0, a1).ok_or_else(|| {
            MacroEnvError::InvalidAction {
                seat: seat_idx,
                reason: format!("invalid action tuple ({a_type}, {a0}, {a1})"),
            }
        })?;
        let mut mask = [0u8; ACTION_MASK_LEN];
        self.compute_mask_into(seat_idx, &mut mask);
        if !action.is_legal_in_mask(&mask) {
            return Err(MacroEnvError::InvalidAction {
                seat: seat_idx,
                reason: format!("action {action:?} is masked illegal"),
            });
        }
        if seat_idx == 0 {
            self.total_steps += 1;
        }
        let ended_prep = self.apply_seat_action_unchecked(seat_idx, action)?;
        let has_open_modal = self.seats[seat_idx].modal_choices.iter().any(|m| m.available);
        let auto_end = !has_open_modal
            && self.seats[seat_idx].prep_actions_taken >= self.config.max_actions_per_prep;
        if auto_end {
            self.auto_collect_all_orbs(seat_idx);
            self.auto_fill_board_to_cap(seat_idx);
            self.refresh_board_quests(seat_idx);
        }
        Ok(ended_prep || auto_end)
    }

    /// Multi-seat API: runs built-in Rust heuristic / `OpponentProfile` prep turns ONLY for alive
    /// opponent seats `s in 1..8` whose bit is set in `seat_mask` (e.g. `0xF0` for seats `4..7`).
    pub fn run_heuristic_seats(&mut self, seat_mask: u8) -> Result<(), MacroEnvError> {
        if self.phase == "gameover" {
            return Ok(());
        }
        let mut mask = [0u8; ACTION_MASK_LEN];
        let stage_now = self.current_round_spec().stage;
        for seat_idx in 1..NUM_SEATS {
            if ((seat_mask >> seat_idx) & 1) == 0 || !self.seats[seat_idx].alive {
                continue;
            }
            if stage_now >= 2 && self.is_human_peer_seat(seat_idx) {
                continue;
            }
            let profile_opt = self.opponent_profiles[seat_idx].clone();
            let style = HeuristicStyle::for_seat(seat_idx);
            let max_steps = self.config.max_actions_per_prep;
            for _ in 0..max_steps {
                let view = self.public_player_view(seat_idx);
                let rules = self.action_mask_rules(seat_idx);
                compute_action_mask_into(&self.vocab, &view, rules, &mut mask);
                let act_opt = if let Some(ref prof) = profile_opt {
                    choose_profile_action(&self.vocab, &view, &mask, prof, &mut self.rng)
                } else {
                    choose_heuristic_action(&self.vocab, &view, &mask, style, &mut self.rng)
                };
                let Some(act) = act_opt else {
                    break;
                };
                let ended = self.apply_seat_action_unchecked(seat_idx, act)?;
                if ended {
                    break;
                }
            }
            self.ensure_seat_prep_finalized(seat_idx);
        }
        Ok(())
    }

    fn ensure_seat_prep_finalized(&mut self, seat_idx: usize) {
        while self.seats[seat_idx].modal_choices.iter().any(|m| m.available) {
            if let Some(first_idx) = self.seats[seat_idx]
                .modal_choices
                .iter()
                .find(|m| m.available)
                .map(|m| m.index)
            {
                self.exec_pick_modal(seat_idx, first_idx);
            } else {
                break;
            }
        }
        self.auto_collect_all_orbs(seat_idx);
        self.auto_fill_board_to_cap(seat_idx);
        self.refresh_board_quests(seat_idx);
    }

    /// Multi-seat API: ensures all alive seats finalized modals & board cap, resolves current
    /// round PvE/PvP combat, eliminations, hooks, advances to next prep round, and computes
    /// Seat 0's `StepOutcome` (matching `step_with_opponent_policy`).
    pub fn finalize_round_for_seat0(&mut self) -> Result<StepOutcome, MacroEnvError> {
        if self.phase == "gameover" {
            let spec = self.current_round_spec();
            return Ok(StepOutcome {
                reward: 0.0,
                done: true,
                placement: self.seats[0].placement,
                round_advanced: false,
                stage: spec.stage,
                round_num: spec.round_num,
            });
        }

        let seat0_was_alive = self.seats[0].alive;
        let hp_before = self.seats[0].hp;
        for s in 0..NUM_SEATS {
            if self.seats[s].alive {
                self.ensure_seat_prep_finalized(s);
            }
        }
        self.resolve_current_round_combat_and_advance()?;

        let mut reward = 0.0f32;
        if seat0_was_alive && self.config.enable_step_shaping {
            let hp_after = self.seats[0].hp.max(0);
            let hp_lost = (hp_before - hp_after).max(0) as f32;
            if self.seats[0].last_round_won_pvp {
                reward += 0.25;
            }
            reward -= 0.02 * hp_lost;
        }

        let done = self.is_done();
        let placement = self.seats[0].placement;
        if seat0_was_alive && done {
            if let Some(rank) = placement {
                let idx = (rank.clamp(1, NUM_SEATS as u8) - 1) as usize;
                reward += CHALLENGER_LP_REWARDS[idx];
            }
        }

        let spec = self.current_round_spec();
        Ok(StepOutcome {
            reward,
            done,
            placement,
            round_advanced: true,
            stage: spec.stage,
            round_num: spec.round_num,
        })
    }

    /// Returns an 8-bit bitmask of currently alive seats (`bit s == 1` iff seat `s` is alive).
    #[inline]
    pub fn alive_seats_mask(&self) -> u8 {
        let mut mask = 0u8;
        for s in 0..NUM_SEATS {
            if self.seats[s].alive {
                mask |= 1u8 << s;
            }
        }
        mask
    }

    /// Returns current terminal placements (`1..=8`, or `0` while alive) for all 8 seats.
    #[inline]
    pub fn all_seat_placements(&self) -> [u8; NUM_SEATS] {
        std::array::from_fn(|s| self.seats[s].placement.unwrap_or(0))
    }

    /// Extracts a canonical `tft_search::SearchRequest`-compatible JSON payload directly from the
    /// live environment for `seat_idx` (current board, unequipped non-consumable items, and
    /// `candidate_opponents_mask` next-round opponents). Returns `None` when the seat is eliminated,
    /// has an empty board, or no alive opponent has deployed units.
    pub fn extract_search_request_json(
        &self,
        seat_idx: usize,
        include_components: bool,
        seeds_per_opponent: usize,
        max_candidates: usize,
        time_budget_ms: u64,
        base_seed: u64,
    ) -> Option<String> {
        if seat_idx >= NUM_SEATS || !self.seats[seat_idx].alive || self.phase == "gameover" {
            return None;
        }
        let (blue_team, _) = self.build_team_setup(seat_idx);
        if blue_team.units.is_empty() {
            return None;
        }
        let spec = self.current_round_spec();
        let cand_mask = self.matchmaking.candidate_opponents_mask(seat_idx);

        #[derive(serde::Serialize)]
        struct EquipJson {
            item_slot: usize,
            item_id: String,
        }
        #[derive(serde::Serialize)]
        struct OppJson {
            seat_idx: u8,
            weight: f32,
            team: TeamSetup,
        }
        #[derive(serde::Serialize)]
        struct CfgJson {
            seeds_per_opponent: usize,
            max_candidates: usize,
            time_budget_ms: u64,
            risk_mode: &'static str,
            low_hp_threshold: u8,
            base_seed: u64,
            #[serde(skip_serializing_if = "Option::is_none")]
            sim_config_overrides: Option<SimConfigOverrides>,
        }
        #[derive(serde::Serialize)]
        struct ReqJson {
            stage: u8,
            player_hp: u8,
            blue_team: TeamSetup,
            unequipped_items: Vec<EquipJson>,
            opponents: Vec<OppJson>,
            config: CfgJson,
        }

        let mut unequipped_items = Vec::new();
        for (&slot, iid) in &self.seats[seat_idx].items {
            if is_tacticians_team_size_item(iid) || self.vocab.is_consumable(iid) {
                continue;
            }
            if !include_components && self.vocab.is_component(iid) {
                continue;
            }
            if self.compiler.pack().item_by_id(iid).is_none() {
                continue;
            }
            unequipped_items.push(EquipJson {
                item_slot: slot,
                item_id: iid.clone(),
            });
        }

        let mut opponents = Vec::new();
        for opp_s in 0..NUM_SEATS {
            if opp_s == seat_idx || !self.seats[opp_s].alive {
                continue;
            }
            if ((cand_mask >> opp_s) & 1) == 0 {
                continue;
            }
            let (team, _) = self.build_team_setup(opp_s);
            if !team.units.is_empty() {
                opponents.push(OppJson {
                    seat_idx: opp_s as u8,
                    weight: 1.0,
                    team,
                });
            }
        }
        if opponents.is_empty() {
            for opp_s in 0..NUM_SEATS {
                if opp_s == seat_idx || !self.seats[opp_s].alive {
                    continue;
                }
                let (team, _) = self.build_team_setup(opp_s);
                if !team.units.is_empty() {
                    opponents.push(OppJson {
                        seat_idx: opp_s as u8,
                        weight: 1.0,
                        team,
                    });
                }
            }
        }
        if opponents.is_empty() {
            return None;
        }

        let req = ReqJson {
            stage: spec.stage.max(1),
            player_hp: self.seats[seat_idx].hp.clamp(1, 100) as u8,
            blue_team,
            unequipped_items,
            opponents,
            config: CfgJson {
                seeds_per_opponent: seeds_per_opponent.max(1),
                max_candidates: max_candidates.max(1),
                time_budget_ms,
                risk_mode: "Auto",
                low_hp_threshold: 30,
                base_seed,
                sim_config_overrides: self.config.sim_config_overrides.clone(),
            },
        };
        serde_json::to_string(&req).ok()
    }

    /// Multi-seat API: resolves current round combat (PvE/PvP), eliminations, hooks, and advances
    /// to the next prep phase (or `gameover`).
    pub fn resolve_round(&mut self) -> Result<(), MacroEnvError> {
        if self.phase == "gameover" {
            return Ok(());
        }
        self.resolve_current_round_combat_and_advance()
    }

    // -----------------------------------------------------------------------
    // Internal Prep Action Execution
    // -----------------------------------------------------------------------

    fn apply_seat_action_unchecked(
        &mut self,
        seat_idx: usize,
        action: MacroAction,
    ) -> Result<bool, MacroEnvError> {
        self.seats[seat_idx].prep_actions_taken =
            self.seats[seat_idx].prep_actions_taken.saturating_add(1);
        if seat_idx == 0 {
            self.prep_remaining_sec = (self.prep_remaining_sec - 0.45).max(0.0);
        }

        match action {
            MacroAction::BuyShop(slot) => {
                self.exec_buy_shop(seat_idx, slot as usize);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::RefreshShop => {
                self.exec_refresh_shop(seat_idx);
                Ok(false)
            }
            MacroAction::BuyXp => {
                self.exec_buy_xp(seat_idx);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::PickModalChoice(index) => {
                self.exec_pick_modal(seat_idx, index);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::ToggleShopLock => {
                self.seats[seat_idx].shop_locked = !self.seats[seat_idx].shop_locked;
                Ok(false)
            }
            MacroAction::SellSlot(slot) => {
                self.exec_sell_slot(seat_idx, slot as usize);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::MoveOrSwapUnit { src, dst } => {
                self.exec_move_or_swap(seat_idx, src as usize, dst as usize);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::ApplyItemOrConsumable {
                item_slot,
                unit_slot,
            } => {
                self.exec_apply_item(seat_idx, item_slot as usize, unit_slot as usize);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::CollectLootOrb(orb_idx) => {
                self.exec_collect_orb(seat_idx, orb_idx);
                self.refresh_board_quests(seat_idx);
                Ok(false)
            }
            MacroAction::EndPrepPhase => {
                self.auto_collect_all_orbs(seat_idx);
                self.auto_fill_board_to_cap(seat_idx);
                self.refresh_board_quests(seat_idx);
                Ok(true)
            }
        }
    }

    fn exec_buy_shop(&mut self, seat_idx: usize, slot: usize) {
        if slot >= SHOP_SLOTS {
            return;
        }
        let sv = &self.seats[seat_idx].shop[slot];
        if sv.purchased {
            return;
        }
        let Some(cid) = sv.champion_id.clone() else {
            return;
        };
        let cost = sv.cost as i32;
        if self.seats[seat_idx].gold < cost {
            return;
        }
        let free_bs = self.seats[seat_idx].first_free_bench_slot();
        let can_combine = self.seats[seat_idx].count_star1_copies(&cid) >= 2;
        if free_bs.is_none() && !can_combine {
            return;
        }

        self.seats[seat_idx].gold -= cost;
        self.seats[seat_idx].shop[slot].purchased = true;
        self.seats[seat_idx].shop[slot].champion_id = None;
        self.seats[seat_idx].shop[slot].cost = 0;

        let uid = self.seats[seat_idx].alloc_uid();
        let new_unit = UnitEntity {
            uid,
            champion_id: cid.clone(),
            star: 1,
            items: Vec::new(),
            permanent_stacks: 0,
        };
        if let Some(bs) = free_bs {
            self.seats[seat_idx].bench.insert(bs, new_unit);
            self.try_auto_combine(seat_idx, &cid, None);
        } else {
            self.try_auto_combine(seat_idx, &cid, Some(new_unit));
        }
    }

    fn exec_refresh_shop(&mut self, seat_idx: usize) {
        let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[seat_idx].augments);
        let roll_cost = agg.roll_cost_override.map_or(2, i32::from);

        if self.seats[seat_idx].free_rerolls > 0 {
            self.seats[seat_idx].free_rerolls -= 1;
        } else if self.seats[seat_idx].gold >= roll_cost {
            self.seats[seat_idx].gold -= roll_cost;
        } else {
            return;
        }

        self.roll_shop_for_seat(seat_idx);

        // OnShopRoll hook (`PrismaticTicket`: 45% free roll chance)
        if agg.free_roll_chance > 0.0 && self.rng.next_f32_01() < agg.free_roll_chance {
            self.seats[seat_idx].free_rerolls =
                self.seats[seat_idx].free_rerolls.saturating_add(1);
        }

        // Advance ShopRollCounter unlock quest (`TFT19_Seraphine`)
        let spec = self.current_round_spec();
        self.seats[seat_idx]
            .unlock_state
            .record_shop_roll(&self.vocab, spec.stage, spec.round_num);
    }

    fn exec_buy_xp(&mut self, seat_idx: usize) {
        let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[seat_idx].augments);
        let xp_cost = agg.xp_cost_override.map_or(4, i32::from);
        if self.seats[seat_idx].level >= 10 || self.seats[seat_idx].gold < xp_cost {
            return;
        }
        self.seats[seat_idx].gold -= xp_cost;
        let xp_gain = 4u16.saturating_add(agg.bonus_xp_on_buy);
        self.seats[seat_idx].grant_xp(&self.vocab, xp_gain);
    }

    fn exec_pick_modal(&mut self, seat_idx: usize, index: u8) {
        let chosen = self.seats[seat_idx]
            .modal_choices
            .iter()
            .find(|m| m.index == index && m.available)
            .cloned();
        let Some(mc) = chosen else {
            return;
        };
        self.seats[seat_idx].modal_choices.clear();

        match mc.kind.as_str() {
            "augment" => {
                if self.vocab.augment_meta.contains_key(&mc.choice_id)
                    && !self.seats[seat_idx].augments.contains(&mc.choice_id)
                {
                    self.seats[seat_idx].augments.push(mc.choice_id.clone());
                    self.apply_augment_on_acquire(seat_idx, &mc.choice_id);
                }
            }
            "anvil" => {
                if self.vocab.item_meta.contains_key(&mc.choice_id) {
                    self.seats[seat_idx].add_item_lossless(mc.choice_id);
                }
            }
            _ => {}
        }
    }

    /// Executes immediate acquisition effects for all S19/v5 economy, item, champion, and rule-breaker augments.
    pub fn apply_augment_on_acquire(&mut self, seat_idx: usize, aug_id: &str) {
        let eff = compute_augment_acquire_effects(&self.vocab, aug_id);
        self.seats[seat_idx].gold += eff.immediate_gold;
        if eff.immediate_xp > 0 {
            self.seats[seat_idx].grant_xp(&self.vocab, eff.immediate_xp);
        }
        if eff.immediate_free_rolls > 0 {
            self.seats[seat_idx].free_rerolls = self.seats[seat_idx]
                .free_rerolls
                .saturating_add(eff.immediate_free_rolls);
        }
        if let Some(cap) = eff.new_max_interest_cap {
            self.seats[seat_idx].max_interest_cap = self.seats[seat_idx].max_interest_cap.max(cap);
        }
        for iid in eff.grant_items {
            if self.vocab.item_meta.contains_key(&iid) {
                self.seats[seat_idx].add_item_lossless(iid);
            }
        }
        for _ in 0..eff.grant_random_emblems {
            if !self.vocab.emblem_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.emblem_items.len());
                let emb = self.vocab.emblem_items[idx].clone();
                self.seats[seat_idx].add_item_lossless(emb);
            } else if !self.vocab.completed_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.completed_items.len());
                let comp = self.vocab.completed_items[idx].clone();
                self.seats[seat_idx].add_item_lossless(comp);
            }
        }
        for _ in 0..eff.grant_random_completed {
            if !self.vocab.completed_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.completed_items.len());
                let comp = self.vocab.completed_items[idx].clone();
                self.seats[seat_idx].add_item_lossless(comp);
            }
        }
        for _ in 0..eff.grant_random_components {
            if !self.vocab.component_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.component_items.len());
                let comp = self.vocab.component_items[idx].clone();
                self.seats[seat_idx].add_item_lossless(comp);
            }
        }
        for (cid, star, cnt) in eff.grant_champions {
            if !self.vocab.champ_meta.contains_key(&cid) {
                continue;
            }
            for _ in 0..cnt {
                let copies = SeasonVocab::star_copy_count(star);
                if self.pool.take_with_superdraw(&cid, copies) {
                    self.grant_drawn_unit_with_star_to_seat(seat_idx, cid.clone(), star, None);
                }
            }
        }
        for (cost, star, cnt) in eff.grant_random_champions {
            let copies = SeasonVocab::star_copy_count(star);
            for _ in 0..cnt {
                let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();
                if let Some(cid) = self.pool.draw_from_cost_tier(
                    &self.vocab,
                    cost,
                    None,
                    &unlocked,
                    copies,
                    true,
                    &mut self.rng,
                ) {
                    self.grant_drawn_unit_with_star_to_seat(seat_idx, cid, star, None);
                } else {
                    self.seats[seat_idx].gold += (cost as i32) * (copies as i32);
                }
            }
        }
        if let Some(tier_upgrade) = eff.recombobulate_tier_upgrade {
            self.exec_recombobulator(seat_idx, tier_upgrade);
        }
        if eff.open_artifact_anvil > 0 {
            self.open_item_anvil_modal(seat_idx, ItemCategory::Artifact, eff.open_artifact_anvil);
        } else if eff.open_radiant_anvil > 0 {
            self.open_item_anvil_modal(seat_idx, ItemCategory::Radiant, eff.open_radiant_anvil);
        }
    }

    fn exec_recombobulator(&mut self, seat_idx: usize, tier_upgrade: u8) {
        let board_slots: Vec<usize> = self.seats[seat_idx].board.keys().copied().collect();
        let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();
        let mut new_champs = Vec::new();

        for slot in board_slots {
            let Some(unit) = self.seats[seat_idx].board.get(&slot) else {
                continue;
            };
            let old_cid = unit.champion_id.clone();
            let star = unit.star;
            let copies = SeasonVocab::star_copy_count(star);
            let old_cost = self.vocab.champ_meta.get(&old_cid).map_or(1, |c| c.cost);
            let target_cost = old_cost.saturating_add(tier_upgrade).clamp(1, 5);

            // Return old copies to pool first, then draw target_cost champion (with superdraw safety).
            self.pool.return_copies(&old_cid, copies);
            let new_cid = self
                .pool
                .draw_from_cost_tier(
                    &self.vocab,
                    target_cost,
                    None,
                    &unlocked,
                    copies,
                    true,
                    &mut self.rng,
                )
                .unwrap_or_else(|| {
                    // Fallback: re-take old champion so pool stays balanced.
                    self.pool.take_with_superdraw(&old_cid, copies);
                    old_cid.clone()
                });

            if let Some(u_mut) = self.seats[seat_idx].board.get_mut(&slot) {
                u_mut.champion_id = new_cid.clone();
            }
            new_champs.push(new_cid);
        }

        for cid in new_champs {
            self.try_auto_combine(seat_idx, &cid, None);
        }
    }

    fn open_item_anvil_modal(&mut self, seat_idx: usize, category: ItemCategory, count: usize) {
        let mut pool = match category {
            ItemCategory::Artifact => self.vocab.artifact_items.clone(),
            ItemCategory::Radiant => self.vocab.radiant_items.clone(),
            ItemCategory::Completed => self.vocab.completed_items.clone(),
            _ => self.vocab.component_items.clone(),
        };
        self.rng.shuffle(&mut pool);
        let n = count.min(MODAL_SLOTS).min(pool.len());
        self.seats[seat_idx].modal_choices = pool
            .into_iter()
            .take(n)
            .enumerate()
            .map(|(i, iid)| ModalChoiceView {
                index: i as u8,
                kind: "anvil".to_string(),
                choice_id: iid.clone(),
                title: iid,
                available: true,
            })
            .collect();
    }

    fn exec_sell_slot(&mut self, seat_idx: usize, slot: usize) {
        let removed = if slot < BLUE_BOARD_SLOTS {
            self.seats[seat_idx].board.remove(&slot)
        } else if slot < UNIT_SLOTS {
            self.seats[seat_idx].bench.remove(&(slot - BLUE_BOARD_SLOTS))
        } else {
            None
        };
        let Some(unit) = removed else {
            return;
        };

        let val = self.vocab.champ_sell_value(&unit.champion_id, unit.star) as i32;
        self.seats[seat_idx].gold += val;
        let copies = SeasonVocab::star_copy_count(unit.star);
        self.pool.return_copies(&unit.champion_id, copies);
        for iid in unit.items {
            self.seats[seat_idx].add_item_lossless(iid);
        }
    }

    fn exec_move_or_swap(&mut self, seat_idx: usize, src: usize, dst: usize) {
        if src == dst || src >= UNIT_SLOTS || dst >= UNIT_SLOTS {
            return;
        }
        let src_is_board = src < BLUE_BOARD_SLOTS;
        let dst_is_board = dst < BLUE_BOARD_SLOTS;

        let src_unit = if src_is_board {
            self.seats[seat_idx].board.remove(&src)
        } else {
            self.seats[seat_idx].bench.remove(&(src - BLUE_BOARD_SLOTS))
        };
        let Some(src_u) = src_unit else {
            return;
        };

        let dst_unit = if dst_is_board {
            self.seats[seat_idx].board.remove(&dst)
        } else {
            self.seats[seat_idx].bench.remove(&(dst - BLUE_BOARD_SLOTS))
        };

        // Guard team size cap on bench -> empty board deploy.
        if !src_is_board
            && dst_is_board
            && dst_unit.is_none()
            && self.seats[seat_idx].board.len() >= self.seats[seat_idx].team_size_cap()
        {
            self.seats[seat_idx]
                .bench
                .insert(src - BLUE_BOARD_SLOTS, src_u);
            return;
        }

        if dst_is_board {
            self.seats[seat_idx].board.insert(dst, src_u);
        } else {
            self.seats[seat_idx]
                .bench
                .insert(dst - BLUE_BOARD_SLOTS, src_u);
        }

        if let Some(dst_u) = dst_unit {
            if src_is_board {
                self.seats[seat_idx].board.insert(src, dst_u);
            } else {
                self.seats[seat_idx]
                    .bench
                    .insert(src - BLUE_BOARD_SLOTS, dst_u);
            }
        }
    }

    fn exec_apply_item(&mut self, seat_idx: usize, item_slot: usize, unit_slot: usize) {
        let Some(item_id) = self.seats[seat_idx].items.get(&item_slot).cloned() else {
            return;
        };

        // Re-verify legality using exact shared validator.
        let (target_view, has_free_bench, star1_counts, free_item_slots) = {
            let seat = &self.seats[seat_idx];
            let unit_ref = if unit_slot < BLUE_BOARD_SLOTS {
                seat.board.get(&unit_slot)
            } else {
                seat.bench.get(&(unit_slot - BLUE_BOARD_SLOTS))
            };
            let Some(u) = unit_ref else { return };
            let view = BoardUnitView {
                unit_id: u.uid,
                champion_id: u.champion_id.clone(),
                star: u.star,
                row: if unit_slot < BLUE_BOARD_SLOTS {
                    (BLUE_ROW_OFFSET + unit_slot / BOARD_COLS) as i8
                } else {
                    -1
                },
                col: if unit_slot < BLUE_BOARD_SLOTS {
                    (unit_slot % BOARD_COLS) as i8
                } else {
                    (unit_slot - BLUE_BOARD_SLOTS) as i8
                },
                items: u.items.clone(),
                hp_ratio: 1.0,
                mana_ratio: 0.0,
                team: "Blue".to_string(),
                casting: false,
                alive: true,
                permanent_stacks: u.permanent_stacks,
                is_summon: false,
            };
            let mut s1 = BTreeMap::new();
            for cu in seat.board.values().chain(seat.bench.values()) {
                if cu.star == 1 {
                    *s1.entry(cu.champion_id.as_str()).or_insert(0) += 1;
                }
            }
            let ok = can_apply_item_to_unit(
                &self.vocab,
                &item_id,
                &view,
                seat.bench.len() < BENCH_SLOTS,
                &s1,
                ITEM_SLOTS.saturating_sub(seat.items.len()),
            );
            if !ok {
                return;
            }
            (
                view,
                seat.bench.len() < BENCH_SLOTS,
                s1.get(u.champion_id.as_str()).copied().unwrap_or(0),
                ITEM_SLOTS.saturating_sub(seat.items.len()),
            )
        };
        let _ = (has_free_bench, star1_counts, free_item_slots);

        // Consume item from inventory.
        self.seats[seat_idx].items.remove(&item_slot);

        // Handle built-in & live consumables.
        if is_full_duplicator_item(&item_id)
            || is_lesser_duplicator_item(&item_id)
            || is_tiny_duplicator_item(&item_id)
        {
            let cid = target_view.champion_id;
            if self.pool.take_duplicator_copy(&cid) {
                let uid = self.seats[seat_idx].alloc_uid();
                let new_unit = UnitEntity {
                    uid,
                    champion_id: cid.clone(),
                    star: 1,
                    items: Vec::new(),
                    permanent_stacks: 0,
                };
                if let Some(bs) = self.seats[seat_idx].first_free_bench_slot() {
                    self.seats[seat_idx].bench.insert(bs, new_unit);
                    self.try_auto_combine(seat_idx, &cid, None);
                } else {
                    self.try_auto_combine(seat_idx, &cid, Some(new_unit));
                }
            }
            self.seats[seat_idx].drain_overflow_items();
            return;
        } else if is_remover_item(&item_id) {
            if is_golden_remover_item(&item_id) {
                self.seats[seat_idx].deferred_next_round_items.push(item_id);
            }
            let removed_items = {
                let u_mut = if unit_slot < BLUE_BOARD_SLOTS {
                    self.seats[seat_idx].board.get_mut(&unit_slot)
                } else {
                    self.seats[seat_idx].bench.get_mut(&(unit_slot - BLUE_BOARD_SLOTS))
                };
                u_mut.map(|u| std::mem::take(&mut u.items)).unwrap_or_default()
            };
            for iid in removed_items {
                self.seats[seat_idx].add_item_lossless(iid);
            }
            self.seats[seat_idx].drain_overflow_items();
            return;
        } else if is_reforger_item(&item_id) {
            let removed_items = {
                let u_mut = if unit_slot < BLUE_BOARD_SLOTS {
                    self.seats[seat_idx].board.get_mut(&unit_slot)
                } else {
                    self.seats[seat_idx].bench.get_mut(&(unit_slot - BLUE_BOARD_SLOTS))
                };
                u_mut.map(|u| std::mem::take(&mut u.items)).unwrap_or_default()
            };
            for old_iid in removed_items {
                let new_iid = self.reroll_item_same_category(&old_iid);
                self.seats[seat_idx].add_item_lossless(new_iid);
            }
            self.seats[seat_idx].drain_overflow_items();
            return;
        }

        // Standard item equip / component recipe crafting.
        let u_mut = if unit_slot < BLUE_BOARD_SLOTS {
            self.seats[seat_idx].board.get_mut(&unit_slot)
        } else {
            self.seats[seat_idx].bench.get_mut(&(unit_slot - BLUE_BOARD_SLOTS))
        };
        if let Some(u) = u_mut {
            if self.vocab.is_component(&item_id) {
                if let Some(comp_idx) = u.items.iter().position(|ex| self.vocab.is_component(ex)) {
                    if let Some(crafted) = self.vocab.craft_result(&u.items[comp_idx], &item_id) {
                        u.items[comp_idx] = crafted.to_string();
                        self.seats[seat_idx].drain_overflow_items();
                        return;
                    }
                }
            }
            u.items.push(item_id);
        }
        self.seats[seat_idx].drain_overflow_items();
    }

    fn exec_collect_orb(&mut self, seat_idx: usize, orb_idx: u8) {
        let Some(orb) = self.seats[seat_idx].loot_orbs.remove(&orb_idx) else {
            return;
        };
        self.seats[seat_idx].gold += orb.gold;
        for iid in orb.items {
            self.seats[seat_idx].add_item_lossless(iid);
        }
        for cost in orb.champion_costs {
            let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();
            if let Some(cid) = self.pool.draw_from_cost_tier(
                &self.vocab,
                cost,
                None,
                &unlocked,
                1,
                false,
                &mut self.rng,
            ) {
                self.grant_drawn_unit_to_seat(seat_idx, cid, None);
            } else {
                // Pool empty for that cost: compensate with gold.
                self.seats[seat_idx].gold += cost as i32;
            }
        }
    }

    fn auto_collect_all_orbs(&mut self, seat_idx: usize) {
        if self.seats[seat_idx].loot_orbs.is_empty() {
            return;
        }
        let orb_keys: Vec<u8> = self.seats[seat_idx].loot_orbs.keys().copied().collect();
        for orb_idx in orb_keys {
            self.exec_collect_orb(seat_idx, orb_idx);
        }
    }

    /// Places an already-drawn 1-star champion onto `seat_idx`'s bench (or combines immediately if
    /// bench full & 2 copies owned; otherwise returns copy cleanly to `pool` and grants sell gold
    /// + preserves any `attached_item`).
    fn grant_drawn_unit_to_seat(
        &mut self,
        seat_idx: usize,
        champ_id: String,
        attached_item: Option<String>,
    ) {
        self.grant_drawn_unit_with_star_to_seat(seat_idx, champ_id, 1, attached_item);
    }

    /// Places an already-drawn `star` (`1..=3`) champion onto `seat_idx`'s bench (or combines immediately
    /// if bench full & 2 matching-star copies owned; otherwise returns copies cleanly to `pool` and
    /// grants exact sell gold + preserves any `attached_item`).
    fn grant_drawn_unit_with_star_to_seat(
        &mut self,
        seat_idx: usize,
        champ_id: String,
        star: u8,
        attached_item: Option<String>,
    ) {
        let star_clamped = star.clamp(1, 3);
        let free_bs = self.seats[seat_idx].first_free_bench_slot();
        let can_combine = star_clamped <= 2
            && self.seats[seat_idx].count_star_copies(&champ_id, star_clamped) >= 2;
        if free_bs.is_none() && !can_combine {
            // Bench full & cannot combine: auto-sell cleanly to preserve pool conservation & item!
            let copies = SeasonVocab::star_copy_count(star_clamped);
            self.pool.return_copies(&champ_id, copies);
            let val = self.vocab.champ_sell_value(&champ_id, star_clamped) as i32;
            self.seats[seat_idx].gold += val;
            if let Some(iid) = attached_item {
                self.seats[seat_idx].add_item_lossless(iid);
            }
            return;
        }

        let uid = self.seats[seat_idx].alloc_uid();
        let mut items = Vec::new();
        if let Some(iid) = attached_item {
            items.push(iid);
        }
        let new_unit = UnitEntity {
            uid,
            champion_id: champ_id.clone(),
            star: star_clamped,
            items,
            permanent_stacks: 0,
        };
        if let Some(bs) = free_bs {
            self.seats[seat_idx].bench.insert(bs, new_unit);
            self.try_auto_combine(seat_idx, &champ_id, None);
        } else {
            self.try_auto_combine(seat_idx, &champ_id, Some(new_unit));
        }
    }

    /// Auto-combines 3 identical 1* -> 2* and 3 identical 2* -> 3*, preserving board placement,
    /// summing permanent stacks, cleanly merging items, and ejecting overflow back to inventory (zero lost items).
    pub fn try_auto_combine(
        &mut self,
        seat_idx: usize,
        champion_id: &str,
        mut extra_copy: Option<UnitEntity>,
    ) {
        for target_star in [1u8, 2u8] {
            loop {
                #[derive(Copy, Clone, PartialEq, Eq)]
                enum Loc {
                    Board(usize),
                    Bench(usize),
                    Extra,
                }
                let mut matches: Vec<Loc> = Vec::new();
                for (&slot, u) in &self.seats[seat_idx].board {
                    if u.champion_id == champion_id && u.star == target_star {
                        matches.push(Loc::Board(slot));
                    }
                }
                for (&bslot, u) in &self.seats[seat_idx].bench {
                    if u.champion_id == champion_id && u.star == target_star {
                        matches.push(Loc::Bench(bslot));
                    }
                }
                if let Some(ref ex) = extra_copy {
                    if ex.champion_id == champion_id && ex.star == target_star {
                        matches.push(Loc::Extra);
                    }
                }
                if matches.len() < 3 {
                    break;
                }

                // Keep matches[0] (board preferred over bench, lowest slot index).
                let keep_loc = matches[0];
                let consume_locs = [matches[1], matches[2]];

                let mut all_items: Vec<String> = match keep_loc {
                    Loc::Board(s) => self.seats[seat_idx].board[&s].items.clone(),
                    Loc::Bench(s) => self.seats[seat_idx].bench[&s].items.clone(),
                    Loc::Extra => extra_copy.as_ref().map_or_else(Vec::new, |u| u.items.clone()),
                };
                let mut total_stacks: u16 = match keep_loc {
                    Loc::Board(s) => self.seats[seat_idx].board[&s].permanent_stacks,
                    Loc::Bench(s) => self.seats[seat_idx].bench[&s].permanent_stacks,
                    Loc::Extra => extra_copy.as_ref().map_or(0, |u| u.permanent_stacks),
                };

                for loc in consume_locs {
                    let removed = match loc {
                        Loc::Board(s) => self.seats[seat_idx].board.remove(&s),
                        Loc::Bench(s) => self.seats[seat_idx].bench.remove(&s),
                        Loc::Extra => extra_copy.take(),
                    };
                    if let Some(cu) = removed {
                        all_items.extend(cu.items);
                        total_stacks = total_stacks.saturating_add(cu.permanent_stacks);
                    }
                }

                let (kept_items, overflow_items) =
                    self.merge_items_cleanly(champion_id, all_items);

                match keep_loc {
                    Loc::Board(s) => {
                        if let Some(ku) = self.seats[seat_idx].board.get_mut(&s) {
                            ku.star = target_star + 1;
                            ku.permanent_stacks = total_stacks;
                            ku.items = kept_items;
                        }
                    }
                    Loc::Bench(s) => {
                        if let Some(ku) = self.seats[seat_idx].bench.get_mut(&s) {
                            ku.star = target_star + 1;
                            ku.permanent_stacks = total_stacks;
                            ku.items = kept_items;
                        }
                    }
                    Loc::Extra => {
                        if let Some(mut ku) = extra_copy.take() {
                            ku.star = target_star + 1;
                            ku.permanent_stacks = total_stacks;
                            ku.items = kept_items;
                            if let Some(bs) = self.seats[seat_idx].first_free_bench_slot() {
                                self.seats[seat_idx].bench.insert(bs, ku);
                            }
                        }
                    }
                }

                for ov in overflow_items {
                    self.seats[seat_idx].add_item_lossless(ov);
                }
            }
        }
    }

    fn merge_items_cleanly(
        &self,
        champion_id: &str,
        items: Vec<String>,
    ) -> (Vec<String>, Vec<String>) {
        let mut completed = Vec::new();
        let mut components = Vec::new();
        for iid in items {
            if self.vocab.is_component(&iid) {
                components.push(iid);
            } else {
                completed.push(iid);
            }
        }

        let innate_traits: &[String] = self
            .vocab
            .champ_meta
            .get(champion_id)
            .map_or(&[], |cm| cm.traits.as_slice());

        let mut kept: Vec<String> = Vec::new();
        let mut overflow: Vec<String> = Vec::new();

        let can_keep = |kept: &[String], iid: &str| -> bool {
            if kept.iter().any(|x| is_thiefs_gloves_item(x)) {
                return false;
            }
            if is_thiefs_gloves_item(iid) {
                return kept.is_empty();
            }
            if kept.len() >= 3 {
                return false;
            }
            if self.vocab.is_unique_item(iid) && kept.iter().any(|x| x == iid) {
                return false;
            }
            if let Some(tr) = self.vocab.item_grants_trait(iid) {
                if innate_traits.iter().any(|t| t == tr)
                    || kept
                        .iter()
                        .any(|x| self.vocab.item_grants_trait(x) == Some(tr))
                {
                    return false;
                }
            }
            true
        };

        // 1. Keep non-component items first (preferring non-TG completed items if multiple exist).
        let mut tg_items = Vec::new();
        for iid in completed {
            if is_thiefs_gloves_item(&iid) {
                tg_items.push(iid);
            } else if can_keep(&kept, &iid) {
                kept.push(iid);
            } else {
                overflow.push(iid);
            }
        }
        for tg in tg_items {
            if can_keep(&kept, &tg) {
                kept.push(tg);
            } else {
                overflow.push(tg);
            }
        }

        // 2. Pair components into valid recipes if space permits.
        let mut rem_comps = components;
        while rem_comps.len() >= 2
            && kept.len() < 3
            && !kept.iter().any(|x| is_thiefs_gloves_item(x))
        {
            let c1 = rem_comps.remove(0);
            let mut paired = false;
            for j in 0..rem_comps.len() {
                if let Some(crafted) = self.vocab.craft_result(&c1, &rem_comps[j]) {
                    if can_keep(&kept, crafted) {
                        rem_comps.remove(j);
                        kept.push(crafted.to_string());
                        paired = true;
                        break;
                    }
                }
            }
            if !paired {
                if kept.len() < 3 {
                    kept.push(c1);
                } else {
                    overflow.push(c1);
                }
            }
        }

        // 3. Remaining single components.
        for c in rem_comps {
            if kept.len() < 3 && !kept.iter().any(|x| is_thiefs_gloves_item(x)) {
                kept.push(c);
            } else {
                overflow.push(c);
            }
        }

        (kept, overflow)
    }

    fn reroll_item_same_category(&mut self, old_item_id: &str) -> String {
        let Some(im) = self.vocab.item_meta.get(old_item_id) else {
            return old_item_id.to_string();
        };
        if im.is_consumable || is_tacticians_team_size_item(old_item_id) {
            return old_item_id.to_string();
        }
        let pool: &[String] = match im.category {
            ItemCategory::Component => &self.vocab.component_items,
            ItemCategory::Completed => &self.vocab.completed_items,
            ItemCategory::Radiant => &self.vocab.radiant_items,
            ItemCategory::Artifact => &self.vocab.artifact_items,
            ItemCategory::Emblem => &self.vocab.emblem_items,
            ItemCategory::Consumable => return old_item_id.to_string(),
        };
        let alts: Vec<&String> = pool
            .iter()
            .filter(|id| id.as_str() != old_item_id && !is_tacticians_team_size_item(id.as_str()))
            .collect();
        if alts.is_empty() {
            return old_item_id.to_string();
        }
        let idx = self.rng.gen_range_usize(alts.len());
        alts[idx].clone()
    }

    fn auto_fill_board_to_cap(&mut self, seat_idx: usize) {
        let cap = self.seats[seat_idx].team_size_cap();
        while self.seats[seat_idx].board.len() < cap && !self.seats[seat_idx].bench.is_empty() {
            // Pick highest-star, highest-cost unit from bench.
            let best_bslot = self.seats[seat_idx]
                .bench
                .iter()
                .max_by_key(|(&bs, u)| {
                    let cost = self
                        .vocab
                        .champ_meta
                        .get(&u.champion_id)
                        .map_or(1, |c| c.cost);
                    (u.star, cost, u.items.len(), usize::MAX - bs)
                })
                .map(|(&bs, _)| bs);
            let Some(bs) = best_bslot else { break };
            let Some(free_tile) = (0..BLUE_BOARD_SLOTS)
                .find(|t| !self.seats[seat_idx].board.contains_key(t))
            else {
                break;
            };
            if let Some(u) = self.seats[seat_idx].bench.remove(&bs) {
                self.seats[seat_idx].board.insert(free_tile, u);
            }
        }
    }

    fn refresh_board_quests(&mut self, seat_idx: usize) {
        let spec = self.current_round_spec();
        let level = self.seats[seat_idx].level;
        let active_traits = self.seats[seat_idx].active_traits(&self.vocab);
        let front_two_rows_count = self.seats[seat_idx]
            .board
            .keys()
            .filter(|&&slot| (slot / BOARD_COLS) <= 1)
            .count();
        let units: Vec<(String, u8, Vec<String>, bool)> = self.seats[seat_idx]
            .board
            .values()
            .map(|u| (u.champion_id.clone(), u.star, u.items.clone(), true))
            .chain(
                self.seats[seat_idx]
                    .bench
                    .values()
                    .map(|u| (u.champion_id.clone(), u.star, u.items.clone(), false)),
            )
            .collect();
        let snaps: Vec<QuestUnitSnapshot<'_>> = units
            .iter()
            .map(|(cid, star, items, on_board)| QuestUnitSnapshot {
                champion_id: cid.as_str(),
                star: *star,
                items: items.as_slice(),
                on_board: *on_board,
            })
            .collect();
        self.seats[seat_idx]
            .unlock_state
            .evaluate_board_state_with_frontline(
                &self.vocab,
                spec.stage,
                level,
                &snaps,
                &active_traits,
                Some(front_two_rows_count),
            );
    }

    // -----------------------------------------------------------------------
    // Round Progression, Shop Rolling, Carousel, PvE, PvP Combat
    // -----------------------------------------------------------------------

    fn round_spec_at(&self, idx: usize) -> RoundSpec {
        if let Some(spec) = self.timeline.get(idx) {
            return spec.clone();
        }
        // Dynamic Stage 7+ continuation so games ALWAYS run cleanly to 1 survivor.
        let extra = idx - self.timeline.len();
        let last_stage = self.timeline.last().map_or(6, |s| s.stage);
        let stage = last_stage.saturating_add(1 + (extra / 7) as u8);
        let round_num = (extra % 7) as u8 + 1;
        let (kind, has_carousel) = if round_num == 4 {
            (RoundKind::Carousel, true)
        } else if round_num == 7 {
            (RoundKind::Pve, false)
        } else {
            (RoundKind::Pvp, false)
        };
        RoundSpec {
            stage_round: format!("{stage}-{round_num}"),
            stage,
            round_num,
            kind,
            has_augment: false,
            has_carousel,
            notes: None,
        }
    }

    fn return_shop_to_pool(&mut self, seat_idx: usize) {
        for slot in 0..SHOP_SLOTS {
            let sv = &mut self.seats[seat_idx].shop[slot];
            if !sv.purchased {
                if let Some(cid) = sv.champion_id.take() {
                    self.pool.return_copies(&cid, 1);
                }
            }
            sv.purchased = true;
            sv.cost = 0;
        }
    }

    fn roll_shop_for_seat(&mut self, seat_idx: usize) {
        self.return_shop_to_pool(seat_idx);
        let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[seat_idx].augments);
        let effective_level = ((self.seats[seat_idx].level as i16) + (agg.shop_level_offset as i16))
            .clamp(1, 10) as u8;
        let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();

        for slot in 0..SHOP_SLOTS {
            if let Some(cid) = self.pool.draw_shop_champion(
                &self.vocab,
                effective_level,
                agg.tier_weight_multipliers,
                &unlocked,
                &mut self.rng,
            ) {
                let cost = self.vocab.champ_meta.get(&cid).map_or(1, |c| c.cost);
                self.seats[seat_idx].shop[slot] = ShopSlotView {
                    slot: slot as u8,
                    champion_id: Some(cid),
                    cost,
                    purchased: false,
                };
            } else {
                self.seats[seat_idx].shop[slot] = ShopSlotView {
                    slot: slot as u8,
                    champion_id: None,
                    cost: 0,
                    purchased: true,
                };
            }
        }
    }

    fn resolve_carousel_round(&mut self, stage: u8) {
        // Pick order: Stage 1 random/seat order; Stage 2+ lowest HP picks first.
        let mut order: Vec<usize> = (0..NUM_SEATS).filter(|&s| self.seats[s].alive).collect();
        if stage <= 1 {
            self.rng.shuffle(&mut order);
        } else {
            order.sort_by_key(|&s| (self.seats[s].hp, s));
        }

        let target_cost = match stage {
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            _ => 5,
        };

        for seat_idx in order {
            if stage >= 2 && self.is_human_peer_seat(seat_idx) {
                continue;
            }
            let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();
            let champ = self
                .pool
                .draw_from_cost_tier(
                    &self.vocab,
                    target_cost,
                    None,
                    &unlocked,
                    1,
                    false,
                    &mut self.rng,
                )
                .or_else(|| {
                    self.pool.draw_shop_champion(
                        &self.vocab,
                        self.seats[seat_idx].level.max(1),
                        [1.0; 5],
                        &unlocked,
                        &mut self.rng,
                    )
                });
            let item = if stage >= 4 && !self.vocab.completed_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.completed_items.len());
                Some(self.vocab.completed_items[idx].clone())
            } else if !self.vocab.component_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.component_items.len());
                Some(self.vocab.component_items[idx].clone())
            } else {
                None
            };

            if let Some(cid) = champ {
                self.grant_drawn_unit_to_seat(seat_idx, cid, item);
            } else if let Some(iid) = item {
                self.seats[seat_idx].add_item_lossless(iid);
            }

            // Set 19 Stage 4 Gods' Boon / Treasure Armory (+1 component equivalent at 4-4).
            if stage == 4 && !self.vocab.component_items.is_empty() {
                let c_idx = self.rng.gen_range_usize(self.vocab.component_items.len());
                let bonus_comp = self.vocab.component_items[c_idx].clone();
                self.seats[seat_idx].add_item_lossless(bonus_comp);
            }
        }
    }

    fn enter_prep_round(&mut self) {
        let spec = self.current_round_spec();
        self.phase = "prep".to_string();
        self.prep_remaining_sec = 30.0;

        // Sample lobby augment tier for 2-1 / 3-2 / 4-2 so all players get same-tier augment offers.
        let lobby_aug_tier = if spec.has_augment {
            let r = self.rng.next_f32_01();
            if r < 0.25 {
                Some(AugmentTier::Silver)
            } else if r < 0.78 {
                Some(AugmentTier::Gold)
            } else {
                Some(AugmentTier::Prismatic)
            }
        } else {
            None
        };

        // Inject round-by-round Diamond+ human peer boards BEFORE Seat 0 rolls its shop so
        // Seat 0 immediately observes real peer boards (tokens 46..52) and pool contention (token 53).
        if self.human_peer_pool.is_some()
            && spec.stage >= 2
            && matches!(
                spec.kind,
                RoundKind::Pvp | RoundKind::AugmentPvp | RoundKind::Encounter
            )
        {
            self.apply_human_peer_boards_for_current_round(&spec);
        }

        for seat_idx in 0..NUM_SEATS {
            if !self.seats[seat_idx].alive {
                continue;
            }
            self.seats[seat_idx].prep_actions_taken = 0;
            self.seats[seat_idx].pre_round_hp = self.seats[seat_idx].hp;
            let returned_reusables =
                std::mem::take(&mut self.seats[seat_idx].deferred_next_round_items);
            for reusable_id in returned_reusables {
                self.seats[seat_idx].add_item_lossless(reusable_id);
            }
            self.seats[seat_idx].drain_overflow_items();

            if spec.stage >= 2 && self.is_human_peer_seat(seat_idx) {
                // Do NOT grant extra free random augments to human peer replay seats:
                // their recorded boards already incorporate real-game augment gold, levels, and items.
                continue;
            }

            // 1. Base gold + interest + streak gold.
            let base_income: i32 = match (spec.stage, spec.round_num) {
                (1, 1) | (1, 2) => 2,
                (1, 3) => 2,
                (1, 4) => 3,
                (2, 1) => 4,
                _ => 5,
            };
            let interest: i32 = if spec.stage == 1 && spec.round_num <= 2 {
                0
            } else {
                let cap = self.seats[seat_idx].max_interest_cap as i32;
                (self.seats[seat_idx].gold.max(0) / 10).min(cap)
            };
            let streak_bonus: i32 = if spec.stage >= 2 {
                self.vocab.streak_bonus(self.seats[seat_idx].streak) as i32
            } else {
                0
            };

            self.seats[seat_idx].gold += base_income + interest + streak_bonus;
            if interest > 0 {
                let has_xayah = self.seats[seat_idx]
                    .board
                    .values()
                    .any(|u| matches!(u.champion_id.as_str(), "DA_Xayah19" | "TFT19_Xayah"));
                self.seats[seat_idx].unlock_state.record_interest_earned(
                    &self.vocab,
                    spec.stage,
                    interest as u32,
                    has_xayah,
                );
            }

            // 2. Passive +2 XP/round.
            self.seats[seat_idx].grant_xp(&self.vocab, 2);

            // 3. Apply OnRoundStart macro hooks (Trade Sector, All That Shimmers, Pandora's Items).
            let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[seat_idx].augments);
            if agg.round_start_gold_delta != 0 {
                self.seats[seat_idx].gold =
                    (self.seats[seat_idx].gold + agg.round_start_gold_delta as i32).max(0);
            }
            if agg.round_start_xp_delta > 0 {
                self.seats[seat_idx].grant_xp(&self.vocab, agg.round_start_xp_delta);
            }
            if agg.round_start_free_rolls > 0 {
                self.seats[seat_idx].free_rerolls = self.seats[seat_idx]
                    .free_rerolls
                    .saturating_add(agg.round_start_free_rolls as u16);
            }
            if agg.pandoras_items_active {
                self.exec_pandoras_items_reroll(seat_idx);
            }

            // 4. Refresh shop unless locked (auto-unlock after preserving once).
            if self.seats[seat_idx].shop_locked {
                self.seats[seat_idx].shop_locked = false;
            } else {
                self.roll_shop_for_seat(seat_idx);
            }

            // 5. Offer 3 distinct augment choices on Augment rounds (2-1, 3-2, 4-2).
            if let Some(tier) = lobby_aug_tier {
                self.offer_augment_modal(seat_idx, tier);
            }

            self.refresh_board_quests(seat_idx);
        }
    }

    fn exec_pandoras_items_reroll(&mut self, seat_idx: usize) {
        let slots: Vec<(usize, String)> = self.seats[seat_idx]
            .items
            .iter()
            .map(|(&s, id)| (s, id.clone()))
            .collect();
        for (slot, old_id) in slots {
            if !self.vocab.is_consumable(&old_id) {
                let new_id = self.reroll_item_same_category(&old_id);
                self.seats[seat_idx].items.insert(slot, new_id);
            }
        }
    }

    fn exec_pandoras_bench_end_turn(&mut self, seat_idx: usize, slots_count: usize) {
        let start_slot = BENCH_SLOTS.saturating_sub(slots_count.min(BENCH_SLOTS));
        let unlocked = self.seats[seat_idx].unlock_state.unlocked_champions.clone();
        let mut new_champs = Vec::new();

        for bs in start_slot..BENCH_SLOTS {
            let Some(u) = self.seats[seat_idx].bench.get(&bs) else {
                continue;
            };
            let old_cid = u.champion_id.clone();
            let star = u.star;
            let copies = SeasonVocab::star_copy_count(star);
            let cost = self.vocab.champ_meta.get(&old_cid).map_or(1, |c| c.cost);

            self.pool.return_copies(&old_cid, copies);
            let new_cid = self
                .pool
                .draw_from_cost_tier(
                    &self.vocab,
                    cost,
                    Some(&old_cid),
                    &unlocked,
                    copies,
                    true,
                    &mut self.rng,
                )
                .unwrap_or_else(|| {
                    self.pool.take_with_superdraw(&old_cid, copies);
                    old_cid.clone()
                });

            if let Some(u_mut) = self.seats[seat_idx].bench.get_mut(&bs) {
                u_mut.champion_id = new_cid.clone();
            }
            new_champs.push(new_cid);
        }

        for cid in new_champs {
            self.try_auto_combine(seat_idx, &cid, None);
        }
    }

    fn offer_augment_modal(&mut self, seat_idx: usize, tier: AugmentTier) {
        let owned = &self.seats[seat_idx].augments;
        let tier_idx = (augment_tier_to_code(tier) as usize).saturating_sub(1).min(2);
        let mut candidates: Vec<String> = self
            .vocab
            .augments_by_tier[tier_idx]
            .iter()
            .filter(|aid| !owned.contains(aid))
            .cloned()
            .collect();
        if candidates.len() < 3 {
            candidates = self
                .vocab
                .metadata
                .augments
                .iter()
                .filter(|aid| !owned.contains(aid))
                .cloned()
                .collect();
        }
        self.rng.shuffle(&mut candidates);
        self.seats[seat_idx].modal_choices = candidates
            .into_iter()
            .take(3)
            .enumerate()
            .map(|(i, aid)| ModalChoiceView {
                index: i as u8,
                kind: "augment".to_string(),
                choice_id: aid.clone(),
                title: aid,
                available: true,
            })
            .collect();
    }

    fn run_all_ai_prep_turns_with_policy<P, F>(
        &mut self,
        has_neural: &P,
        choose_neural: &mut F,
    ) -> Result<(), MacroEnvError>
    where
        P: Fn(usize) -> bool,
        F: FnMut(usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>,
    {
        let mut mask = [0u8; ACTION_MASK_LEN];
        let mut obs = [0.0f32; OBS_FLAT_LEN];

        let stage_now = self.current_round_spec().stage;
        for seat_idx in 1..NUM_SEATS {
            if !self.seats[seat_idx].alive {
                continue;
            }
            if stage_now >= 2 && self.is_human_peer_seat(seat_idx) {
                continue;
            }
            let use_neural = has_neural(seat_idx);
            let profile_opt = self.opponent_profiles[seat_idx].clone();
            let style = HeuristicStyle::for_seat(seat_idx);
            let max_steps = if use_neural {
                self.config.max_actions_per_prep.min(20)
            } else {
                self.config.max_actions_per_prep
            };

            for _ in 0..max_steps {
                let view = self.public_player_view(seat_idx);
                let rules = self.action_mask_rules(seat_idx);
                compute_action_mask_into(&self.vocab, &view, rules, &mut mask);

                let act_opt = if use_neural {
                    encode_public_view_into(&self.vocab, &view, &mut obs);
                    let opp_seed = self.rng.next_u64();
                    match choose_neural(seat_idx, &obs, &mask, opp_seed) {
                        Some(act) if act.is_legal_in_mask(&mask) => Some(act),
                        _ => match &profile_opt {
                            Some(prof) => {
                                choose_profile_action(&self.vocab, &view, &mask, prof, &mut self.rng)
                            }
                            None => choose_heuristic_action(
                                &self.vocab,
                                &view,
                                &mask,
                                style,
                                &mut self.rng,
                            ),
                        },
                    }
                } else if let Some(ref prof) = profile_opt {
                    choose_profile_action(&self.vocab, &view, &mask, prof, &mut self.rng)
                } else {
                    choose_heuristic_action(&self.vocab, &view, &mask, style, &mut self.rng)
                };

                let Some(act) = act_opt else {
                    break;
                };
                let ended = self.apply_seat_action_unchecked(seat_idx, act)?;
                if ended {
                    break;
                }
            }
            // Ensure any remaining open modals and arena orbs are resolved cleanly before combat.
            self.ensure_seat_prep_finalized(seat_idx);
        }
        Ok(())
    }

    fn resolve_current_round_combat_and_advance(&mut self) -> Result<(), MacroEnvError> {
        let spec = self.current_round_spec();

        // Ensure all alive non-human-peer seats have auto-deployed up to team cap before combat.
        // Human peer seats MUST NOT auto-fill from their injected bench onto their board!
        for s in 0..NUM_SEATS {
            if self.seats[s].alive {
                if !(spec.stage >= 2 && self.is_human_peer_seat(s)) {
                    self.auto_fill_board_to_cap(s);
                }
                self.seats[s].last_round_hp_delta = 0;
                self.seats[s].last_round_won_pvp = false;
            }
        }

        match spec.kind {
            RoundKind::Pve | RoundKind::AugmentPve => {
                self.resolve_pve_round(&spec)?;
            }
            RoundKind::Pvp | RoundKind::AugmentPvp | RoundKind::Encounter => {
                self.resolve_pvp_round(&spec)?;
            }
            RoundKind::Carousel => {
                self.resolve_carousel_round(spec.stage);
            }
        }

        // Process eliminations, return eliminated units/shops to shared pool, and update matchmaking.
        self.process_eliminations();

        // Check game over (<= 1 alive seat).
        if self.matchmaking.alive_count() <= 1 {
            for s in 0..NUM_SEATS {
                if self.seats[s].alive && self.seats[s].placement.is_none() {
                    self.seats[s].placement = Some(1);
                }
            }
            self.phase = "gameover".to_string();
            return Ok(());
        }

        // Apply OnBenchEndTurn hooks (`PandorasBench`) right before entering the next round.
        for s in 0..NUM_SEATS {
            if !self.seats[s].alive || (spec.stage >= 2 && self.is_human_peer_seat(s)) {
                continue;
            }
            let agg = aggregate_augment_modifiers(&self.vocab, &self.seats[s].augments);
            if agg.pandoras_bench_slots > 0 {
                self.exec_pandoras_bench_end_turn(s, agg.pandoras_bench_slots);
            }
        }

        // Advance timeline; auto-resolve any Carousel rounds along the way until next Prep round.
        self.round_index += 1;
        while self.round_spec_at(self.round_index).kind == RoundKind::Carousel {
            let c_spec = self.round_spec_at(self.round_index);
            self.resolve_carousel_round(c_spec.stage);
            self.round_index += 1;
        }
        self.enter_prep_round();
        Ok(())
    }

    fn build_team_setup(&self, seat_idx: usize) -> (TeamSetup, Vec<usize>) {
        let seat = &self.seats[seat_idx];
        let mut slot_order = Vec::with_capacity(seat.board.len());
        let mut units = Vec::with_capacity(seat.board.len());
        for (&slot, u) in &seat.board {
            slot_order.push(slot);
            units.push(UnitPlacement {
                champion_id: u.champion_id.clone(),
                star: u.star,
                row: (slot / BOARD_COLS) as u8,
                col: (slot % BOARD_COLS) as u8,
                items: u.items.clone(),
                permanent_stacks: u.permanent_stacks,
                is_player_local_coords: true,
                extra_traits: Vec::new(),
            });
        }
        (
            TeamSetup {
                player_name: Some(format!("seat_{seat_idx}")),
                augments: seat.augments.clone(),
                units,
                extra_trait_counts: std::collections::BTreeMap::new(),
            },
            slot_order,
        )
    }

    fn apply_carried_permanent_stacks(
        compiled: &mut CompiledMatchup,
        team: Team,
        setup: &TeamSetup,
    ) {
        let mut any = false;
        let mut team_idx = 0usize;
        for u_idx in 0..compiled.snapshot.units.len() {
            if compiled.snapshot.units[u_idx].team == team {
                if let Some(pl) = setup.units.get(team_idx) {
                    if pl.permanent_stacks > 0 && compiled.snapshot.buffs.len() < MAX_BUFFS {
                        let uid = compiled.snapshot.units[u_idx].id;
                        let seq = compiled.snapshot.alloc_seq();
                        let _ = compiled.snapshot.buffs.try_push(BuffInstance {
                            id: seq,
                            effect_id: PERM_STACK_EFFECT_ID,
                            source: uid,
                            target: uid,
                            policy: StackingPolicy::RefreshDuration,
                            kind: BuffKind::Stat(StatModifier {
                                kind: StatKind::ApFlat,
                                value: (pl.permanent_stacks as f32) * 6.0,
                            }),
                            stacks: 1,
                            remaining_sec: 0.0,
                            is_permanent: true,
                            active: true,
                        });
                        compiled.snapshot.units[u_idx].stats_dirty = true;
                        any = true;
                    }
                }
                team_idx += 1;
            }
        }
        if any {
            recompute_dirty_units(&mut compiled.snapshot, &compiled.config);
            for u in compiled.snapshot.units.as_mut_slice() {
                if u.alive {
                    u.current_hp = u.computed.max_hp;
                }
            }
        }
    }

    fn resolve_pvp_round(&mut self, spec: &RoundSpec) -> Result<(), MacroEnvError> {
        let pairings = self.matchmaking.pair_round(&mut self.rng);
        let stage_dmg = self.vocab.stage_base_damage(spec.stage) as i16
            + if spec.stage >= 9 {
                ((spec.stage - 8) as i16) * 5
            } else {
                0
            };

        for pair in pairings {
            let a = pair.seat_a as usize;
            let b = pair.seat_b as usize;
            let is_ghost_b = pair.is_ghost_b;

            let (blue_setup, blue_slots) = self.build_team_setup(a);
            let (red_setup, red_slots) = self.build_team_setup(b);

            let (winner, surv_blue, surv_red, outcome_opt, compiled_opt) =
                if blue_setup.units.is_empty() && red_setup.units.is_empty() {
                    (CombatWinner::Draw, 0u8, 0u8, None, None)
                } else if blue_setup.units.is_empty() {
                    (
                        CombatWinner::Red,
                        0u8,
                        red_setup.units.len().min(255) as u8,
                        None,
                        None,
                    )
                } else if red_setup.units.is_empty() {
                    (
                        CombatWinner::Blue,
                        blue_setup.units.len().min(255) as u8,
                        0u8,
                        None,
                        None,
                    )
                } else {
                    let combat_seed = self.rng.next_u64();
                    let matchup = MatchupFile {
                        schema_version: 1,
                        name: None,
                        description: None,
                        patch: self.vocab.metadata.patch.clone(),
                        seed: combat_seed,
                        stage: spec.stage,
                        sim_config_overrides: self.config.sim_config_overrides.clone(),
                        match_trait_grants: std::collections::BTreeMap::new(),
                        blue: blue_setup.clone(),
                        red: red_setup.clone(),
                    };
                    let mut compiled = Box::new(self.compiler.compile_matchup(&matchup)?);

                    // Apply carried permanent stacks and pre-combat trait macro hooks (Jazz, 8-Bit, Country, EDM).
                    Self::apply_carried_permanent_stacks(&mut compiled, Team::Blue, &blue_setup);
                    Self::apply_carried_permanent_stacks(&mut compiled, Team::Red, &red_setup);

                    let blue_traits = self.seats[a].active_traits(&self.vocab);
                    let red_traits = self.seats[b].active_traits(&self.vocab);
                    apply_pre_combat_trait_macro_hooks(
                        &mut compiled,
                        Team::Blue,
                        &self.vocab,
                        &blue_traits,
                        &mut self.seats[a].trait_macro,
                    );
                    if !is_ghost_b {
                        apply_pre_combat_trait_macro_hooks(
                            &mut compiled,
                            Team::Red,
                            &self.vocab,
                            &red_traits,
                            &mut self.seats[b].trait_macro,
                        );
                    } else {
                        let mut ghost_trait_state = self.seats[b].trait_macro.clone();
                        apply_pre_combat_trait_macro_hooks(
                            &mut compiled,
                            Team::Red,
                            &self.vocab,
                            &red_traits,
                            &mut ghost_trait_state,
                        );
                    }

                    let mut snap = Box::new(compiled.snapshot.clone());
                    let outcome =
                        tft_sim_core::run_combat(&mut snap, &compiled.registry, &compiled.config, None)?;
                    self.combats_simulated += 1;
                    (
                        outcome.winner,
                        outcome.surviving_non_summon_count[0],
                        outcome.surviving_non_summon_count[1],
                        Some(outcome),
                        Some(compiled),
                    )
                };

            // Apply CombatOutcomeSummary deltas, quests, economy events, and trait macro hooks.
            if let (Some(outcome), Some(compiled)) = (&outcome_opt, &compiled_opt) {
                let a_won = winner == CombatWinner::Blue;
                self.apply_post_combat_summary(
                    a,
                    Team::Blue,
                    &blue_slots,
                    spec.stage,
                    a_won,
                    true,
                    compiled,
                    outcome,
                );
                if !is_ghost_b {
                    let b_won = winner == CombatWinner::Red;
                    self.apply_post_combat_summary(
                        b,
                        Team::Red,
                        &red_slots,
                        spec.stage,
                        b_won,
                        true,
                        compiled,
                        outcome,
                    );
                }
            }

            // Resolve PvP win/loss/draw damage, streaks, and +1g win bonus.
            // Ghost rule: if `is_ghost_b`, seat `b` (ghost owner) NEVER takes damage or mutates state!
            match winner {
                CombatWinner::Blue => {
                    let dmg = stage_dmg + (surv_blue as i16);
                    self.update_pvp_result(a, true, 0);
                    let dealt_to_real = if !is_ghost_b {
                        self.update_pvp_result(b, false, dmg);
                        self.record_pvp_quests_for_seat(b, spec.stage, false, 0);
                        dmg.max(0) as u32
                    } else {
                        dmg.max(0) as u32
                    };
                    self.record_pvp_quests_for_seat(a, spec.stage, true, dealt_to_real);
                }
                CombatWinner::Red => {
                    let dmg = stage_dmg + (surv_red as i16);
                    self.update_pvp_result(a, false, dmg);
                    self.record_pvp_quests_for_seat(a, spec.stage, false, 0);
                    if !is_ghost_b {
                        self.update_pvp_result(b, true, 0);
                        self.record_pvp_quests_for_seat(b, spec.stage, true, dmg.max(0) as u32);
                    }
                }
                CombatWinner::Draw => {
                    let dmg_a = stage_dmg + (surv_red as i16);
                    self.update_pvp_result(a, false, dmg_a);
                    self.record_pvp_quests_for_seat(a, spec.stage, false, 0);
                    if !is_ghost_b {
                        let dmg_b = stage_dmg + (surv_blue as i16);
                        self.update_pvp_result(b, false, dmg_b);
                        self.record_pvp_quests_for_seat(b, spec.stage, false, 0);
                    }
                }
            }
        }

        Ok(())
    }

    fn record_pvp_quests_for_seat(
        &mut self,
        seat_idx: usize,
        stage: u8,
        won_pvp: bool,
        player_damage_dealt: u32,
    ) {
        let level = self.seats[seat_idx].level;
        let end_gold = self.seats[seat_idx].gold;
        let has_xayah = self.seats[seat_idx]
            .board
            .values()
            .any(|u| matches!(u.champion_id.as_str(), "DA_Xayah19" | "TFT19_Xayah"));
        self.seats[seat_idx].unlock_state.record_pvp_round_end(
            &self.vocab,
            stage,
            level,
            end_gold,
            won_pvp,
            player_damage_dealt,
            has_xayah,
        );
    }

    fn update_pvp_result(&mut self, seat_idx: usize, won: bool, damage_taken: i16) {
        let seat = &mut self.seats[seat_idx];
        if won {
            seat.gold += 1; // +1g PvP win bonus
            seat.streak = if seat.streak >= 0 {
                seat.streak + 1
            } else {
                1
            };
            seat.last_round_won_pvp = true;
            seat.last_round_hp_delta = 0;
        } else {
            seat.hp -= damage_taken;
            seat.streak = if seat.streak <= 0 {
                seat.streak - 1
            } else {
                -1
            };
            seat.last_round_won_pvp = false;
            seat.last_round_hp_delta = -damage_taken;
        }
    }

    fn resolve_pve_round(&mut self, spec: &RoundSpec) -> Result<(), MacroEnvError> {
        let pve_setup = self.build_pve_wave_setup(spec.stage, spec.round_num);

        for seat_idx in 0..NUM_SEATS {
            if !self.seats[seat_idx].alive {
                continue;
            }
            let (blue_setup, blue_slots) = self.build_team_setup(seat_idx);

            let won_pve = if blue_setup.units.is_empty() {
                false
            } else {
                let combat_seed = self.rng.next_u64();
                let matchup = MatchupFile {
                    schema_version: 1,
                    name: None,
                    description: None,
                    patch: self.vocab.metadata.patch.clone(),
                    seed: combat_seed,
                    stage: spec.stage,
                    sim_config_overrides: self.config.sim_config_overrides.clone(),
                    match_trait_grants: std::collections::BTreeMap::new(),
                    blue: blue_setup.clone(),
                    red: pve_setup.clone(),
                };
                let mut compiled = Box::new(self.compiler.compile_matchup(&matchup)?);

                // Tune PvE wave difficulty cleanly (Stage 1 minions weaker than player 1-cost units).
                self.apply_pve_minion_tuning(&mut compiled, spec.stage, spec.round_num);
                Self::apply_carried_permanent_stacks(&mut compiled, Team::Blue, &blue_setup);
                let blue_traits = self.seats[seat_idx].active_traits(&self.vocab);
                apply_pre_combat_trait_macro_hooks(
                    &mut compiled,
                    Team::Blue,
                    &self.vocab,
                    &blue_traits,
                    &mut self.seats[seat_idx].trait_macro,
                );

                let mut snap = Box::new(compiled.snapshot.clone());
                let outcome =
                    tft_sim_core::run_combat(&mut snap, &compiled.registry, &compiled.config, None)?;
                self.combats_simulated += 1;

                let won = outcome.winner == CombatWinner::Blue;
                self.apply_post_combat_summary(
                    seat_idx,
                    Team::Blue,
                    &blue_slots,
                    spec.stage,
                    won,
                    false,
                    &compiled,
                    &outcome,
                );
                if !won {
                    let dmg = (2 + outcome.surviving_non_summon_count[1] as i16).min(10);
                    self.seats[seat_idx].hp -= dmg;
                    self.seats[seat_idx].last_round_hp_delta = -dmg;
                }
                won
            };

            // Spawn PvE Loot Orbs on arena floor (even partial drops on loss, full drops on win).
            self.spawn_pve_loot_orbs(seat_idx, spec, won_pve);
        }
        Ok(())
    }

    fn build_pve_wave_setup(&self, stage: u8, round_num: u8) -> TeamSetup {
        let pick_champ = |cost: u8, idx: usize| -> String {
            let tier = &self.vocab.champions_by_cost[cost.clamp(1, 5) as usize - 1];
            tier[idx % tier.len()].clone()
        };

        let mut units = Vec::new();
        match stage {
            1 => {
                let count = match round_num {
                    2 => 1,
                    3 => 2,
                    _ => 3,
                };
                for i in 0..count {
                    units.push(UnitPlacement {
                        champion_id: pick_champ(1, i),
                        star: 1,
                        row: 0,
                        col: (2 + i) as u8,
                        items: Vec::new(),
                        permanent_stacks: 0,
                        is_player_local_coords: true,
                        extra_traits: Vec::new(),
                    });
                }
            }
            2 => {
                // Krugs (2-7)
                for i in 0..3 {
                    units.push(UnitPlacement {
                        champion_id: pick_champ(1, i + 1),
                        star: 1,
                        row: 0,
                        col: (1 + i * 2) as u8,
                        items: Vec::new(),
                        permanent_stacks: 0,
                        is_player_local_coords: true,
                        extra_traits: Vec::new(),
                    });
                }
            }
            3 => {
                // Murk Wolves (3-7)
                for i in 0..4 {
                    units.push(UnitPlacement {
                        champion_id: pick_champ(2, i),
                        star: 1,
                        row: if i < 2 { 0 } else { 1 },
                        col: (1 + (i % 2) * 4) as u8,
                        items: Vec::new(),
                        permanent_stacks: 0,
                        is_player_local_coords: true,
                        extra_traits: Vec::new(),
                    });
                }
            }
            4 => {
                // Raptors (4-7)
                for i in 0..4 {
                    units.push(UnitPlacement {
                        champion_id: pick_champ(2, i + 2),
                        star: 2,
                        row: if i < 2 { 0 } else { 1 },
                        col: (1 + i) as u8,
                        items: Vec::new(),
                        permanent_stacks: 0,
                        is_player_local_coords: true,
                        extra_traits: Vec::new(),
                    });
                }
            }
            _ => {
                // Elder Dragon / Rift Herald (5-7+)
                units.push(UnitPlacement {
                    champion_id: pick_champ(4, 0),
                    star: 2,
                    row: 0,
                    col: 3,
                    items: Vec::new(),
                    permanent_stacks: 0,
                    is_player_local_coords: true,
                    extra_traits: Vec::new(),
                });
                for i in 0..2 {
                    units.push(UnitPlacement {
                        champion_id: pick_champ(3, i),
                        star: 2,
                        row: 1,
                        col: (2 + i * 2) as u8,
                        items: Vec::new(),
                        permanent_stacks: 0,
                        is_player_local_coords: true,
                        extra_traits: Vec::new(),
                    });
                }
            }
        }

        TeamSetup {
            player_name: Some(format!("pve_{stage}_{round_num}")),
            augments: Vec::new(),
            units,
            extra_trait_counts: std::collections::BTreeMap::new(),
        }
    }

    fn apply_pve_minion_tuning(&self, compiled: &mut CompiledMatchup, stage: u8, round_num: u8) {
        let (hp_pct_mod, ad_pct_mod) = match (stage, round_num) {
            (1, 2) => (-0.65f32, -0.55f32),
            (1, 3) => (-0.55, -0.50),
            (1, _) => (-0.45, -0.45),
            (2, _) => (-0.30, -0.30),
            (3, _) => (-0.25, -0.25),
            _ => (-0.15, -0.15),
        };
        for u_idx in 0..compiled.snapshot.units.len() {
            if compiled.snapshot.units[u_idx].team == Team::Red {
                let uid = compiled.snapshot.units[u_idx].id;
                if compiled.snapshot.buffs.len() + 2 <= MAX_BUFFS {
                    let s1 = compiled.snapshot.alloc_seq();
                    let _ = compiled.snapshot.buffs.try_push(BuffInstance {
                        id: s1,
                        effect_id: PVE_SCALING_EFFECT_ID,
                        source: uid,
                        target: uid,
                        policy: StackingPolicy::RefreshDuration,
                        kind: BuffKind::Stat(StatModifier {
                            kind: StatKind::MaxHpPct,
                            value: hp_pct_mod,
                        }),
                        stacks: 1,
                        remaining_sec: 0.0,
                        is_permanent: true,
                        active: true,
                    });
                    let s2 = compiled.snapshot.alloc_seq();
                    let _ = compiled.snapshot.buffs.try_push(BuffInstance {
                        id: s2,
                        effect_id: EffectId(PVE_SCALING_EFFECT_ID.0 + 1),
                        source: uid,
                        target: uid,
                        policy: StackingPolicy::RefreshDuration,
                        kind: BuffKind::Stat(StatModifier {
                            kind: StatKind::AdPct,
                            value: ad_pct_mod,
                        }),
                        stacks: 1,
                        remaining_sec: 0.0,
                        is_permanent: true,
                        active: true,
                    });
                    compiled.snapshot.units[u_idx].stats_dirty = true;
                }
            }
        }
        recompute_dirty_units(&mut compiled.snapshot, &compiled.config);
        for u in compiled.snapshot.units.as_mut_slice() {
            if u.alive {
                u.current_hp = u.computed.max_hp;
            }
        }
    }

    fn spawn_pve_loot_orbs(&mut self, seat_idx: usize, spec: &RoundSpec, won: bool) {
        let draw_component = |rng: &mut MacroRng, comps: &[String]| -> Option<String> {
            if comps.is_empty() {
                None
            } else {
                Some(comps[rng.gen_range_usize(comps.len())].clone())
            }
        };
        let draw_completed = |rng: &mut MacroRng, completed: &[String]| -> Option<String> {
            if completed.is_empty() {
                None
            } else {
                Some(completed[rng.gen_range_usize(completed.len())].clone())
            }
        };
        let draw_consumable = |rng: &mut MacroRng, vocab: &SeasonVocab| -> String {
            let c_roll = rng.next_f32_01();
            let cons = if c_roll < 0.35 {
                vocab.preferred_remover_id()
            } else if c_roll < 0.65 {
                vocab.preferred_reforger_id()
            } else if c_roll < 0.88 {
                vocab.preferred_lesser_duplicator_id()
            } else {
                vocab.preferred_full_duplicator_id()
            };
            cons.to_string()
        };

        // Calibrated Set 19 PvE loot schedule aligning total completed-item equivalents
        // across 3-2 / 4-2 / 5-1 to ~3.4 / ~5.8 / ~8.5 (+/- 0.4) vs Diamond+ human peers:
        // - Stage 1 (1-2, 1-3, 1-4) + 1-1 Carousel: ~3.0 components (~1.50 completed eq) + ~5g
        // - 2-7 Krugs: ~2.10 components (+1.05 eq)
        // - 3-7 Murk Wolves: ~2.60 components (+1.30 eq)
        // - 4-7 Raptors: ~4.55 components (+2.28 eq)
        // - 5-7+ Elder Dragon / Herald: ~1.50 completed items
        if !won {
            if let Some(orb_idx) = self.seats[seat_idx].first_free_orb_slot() {
                let (x, y) = LOOT_ORB_ANCHORS[orb_idx as usize];
                let mut items = Vec::new();
                let mut gold = 0i32;
                let tier = if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                    items.push(c);
                    "blue"
                } else {
                    gold = 3;
                    "gray"
                };
                self.seats[seat_idx].loot_orbs.insert(
                    orb_idx,
                    InternalLootOrb {
                        orb_idx,
                        tier: tier.to_string(),
                        x,
                        y,
                        gold,
                        items,
                        champion_costs: Vec::new(),
                    },
                );
            }
            return;
        }

        let num_orbs: usize = match (spec.stage, spec.round_num) {
            (1, 2) | (1, 3) => 1,
            (1, _) => 2,
            (2, _) => 3,
            (3, _) => 4,
            (4, _) => 3,
            _ => 3,
        };

        for orb_i in 0..num_orbs {
            let Some(orb_idx) = self.seats[seat_idx].first_free_orb_slot() else {
                break;
            };
            let (x, y) = LOOT_ORB_ANCHORS[orb_idx as usize];
            let mut items = Vec::new();
            let mut champion_costs = Vec::new();
            let mut gold = 0i32;
            let roll = self.rng.next_f32_01();

            let tier = match (spec.stage, spec.round_num, orb_i) {
                // Stage 1 Minions (1-2, 1-3, 1-4): ~2.00 components total (+1.00 from 1-1 Carousel = 3.00)
                (1, 2, 0) => {
                    if roll < 0.60 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 3;
                            "gray"
                        }
                    } else {
                        gold = 3;
                        "gray"
                    }
                }
                (1, 3, 0) => {
                    if roll < 0.65 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 3;
                            "gray"
                        }
                    } else {
                        gold = 2;
                        champion_costs.push(1);
                        "blue"
                    }
                }
                (1, _, 0) => {
                    if roll < 0.75 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 4;
                            "gray"
                        }
                    } else {
                        gold = 4;
                        "gray"
                    }
                }
                (1, _, _) => {
                    if roll < 0.55 {
                        gold = 3;
                        "gray"
                    } else if roll < 0.88 {
                        champion_costs.push(if roll < 0.72 { 1 } else { 2 });
                        "blue"
                    } else {
                        items.push(draw_consumable(&mut self.rng, &self.vocab));
                        "gold"
                    }
                }

                // Stage 2 Krugs (2-7): ~2.10 components
                (2, _, 0) => {
                    if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                        items.push(c);
                        "blue"
                    } else {
                        gold = 5;
                        "gray"
                    }
                }
                (2, _, 1) => {
                    if roll < 0.80 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 5;
                            "gray"
                        }
                    } else {
                        gold = 5;
                        "gray"
                    }
                }
                (2, _, _) => {
                    if roll < 0.30 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 4;
                            "gray"
                        }
                    } else if roll < 0.72 {
                        gold = 4;
                        "gray"
                    } else if roll < 0.90 {
                        champion_costs.push(if roll < 0.81 { 2 } else { 3 });
                        "blue"
                    } else {
                        items.push(draw_consumable(&mut self.rng, &self.vocab));
                        "gold"
                    }
                }

                // Stage 3 Murk Wolves (3-7): ~3.05 components (+1.52 eq)
                (3, _, 0) | (3, _, 1) => {
                    if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                        items.push(c);
                        "blue"
                    } else {
                        gold = 6;
                        "gray"
                    }
                }
                (3, _, 2) => {
                    if roll < 0.65 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 5;
                            "gray"
                        }
                    } else {
                        gold = 5;
                        "gray"
                    }
                }
                (3, _, _) => {
                    if roll < 0.40 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 5;
                            "gray"
                        }
                    } else if roll < 0.82 {
                        gold = 5;
                        "gray"
                    } else {
                        items.push(draw_consumable(&mut self.rng, &self.vocab));
                        "gold"
                    }
                }

                // Stage 4 Raptors (4-7): ~2.05 components (+1.02 eq after 4-4 Carousel+Boon)
                (4, _, 0) => {
                    if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                        items.push(c);
                        "blue"
                    } else {
                        gold = 6;
                        "gray"
                    }
                }
                (4, _, 1) => {
                    if roll < 0.75 {
                        if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c);
                            "blue"
                        } else {
                            gold = 6;
                            "gray"
                        }
                    } else {
                        gold = 6;
                        "gray"
                    }
                }
                (4, _, _) => {
                    if roll < 0.30 {
                        if let Some(c1) = draw_component(&mut self.rng, &self.vocab.component_items) {
                            items.push(c1);
                        }
                        gold = 5;
                        "blue"
                    } else if roll < 0.82 {
                        gold = 6;
                        "gray"
                    } else {
                        gold = 5;
                        items.push(draw_consumable(&mut self.rng, &self.vocab));
                        "gold"
                    }
                }

                // Stage 5+ Elder Dragon / Rift Herald (5-7+): completed item + high-tier bonus
                (_, _, 0) => {
                    if let Some(comp) = draw_completed(&mut self.rng, &self.vocab.completed_items) {
                        items.push(comp);
                        "gold"
                    } else if let Some(c) = draw_component(&mut self.rng, &self.vocab.component_items) {
                        items.push(c);
                        "blue"
                    } else {
                        gold = 8;
                        "gray"
                    }
                }
                (_, _, 1) => {
                    if roll < 0.50 {
                        if let Some(comp) = draw_completed(&mut self.rng, &self.vocab.completed_items) {
                            items.push(comp);
                            "gold"
                        } else {
                            gold = 8;
                            "gray"
                        }
                    } else {
                        gold = 6;
                        items.push(draw_consumable(&mut self.rng, &self.vocab));
                        "gold"
                    }
                }
                (_, _, _) => {
                    if roll < 0.60 {
                        gold = 7;
                        "gray"
                    } else {
                        champion_costs.push(5);
                        "gold"
                    }
                }
            };

            self.seats[seat_idx].loot_orbs.insert(
                orb_idx,
                InternalLootOrb {
                    orb_idx,
                    tier: tier.to_string(),
                    x,
                    y,
                    gold,
                    items,
                    champion_costs,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_post_combat_summary(
        &mut self,
        seat_idx: usize,
        team: Team,
        board_slots: &[usize],
        stage: u8,
        won_pvp: bool,
        is_pvp: bool,
        compiled: &CompiledMatchup,
        outcome: &CombatOutcomeSummary,
    ) {
        // 1. Write back permanent_stacks_gained and aggregate team kills/damage.
        let mut team_kills = 0u32;
        let mut team_damage = 0.0f32;
        let mut team_unit_idx = 0usize;

        for delta in outcome.unit_deltas.as_slice() {
            if delta.team != team || delta.is_summon {
                continue;
            }
            team_kills = team_kills.saturating_add(delta.kills as u32);
            team_damage += delta.damage_dealt.max(0.0);
            if delta.permanent_stacks_gained > 0 {
                if let Some(&slot) = board_slots.get(team_unit_idx) {
                    if let Some(u) = self.seats[seat_idx].board.get_mut(&slot) {
                        u.permanent_stacks = u
                            .permanent_stacks
                            .saturating_add(delta.permanent_stacks_gained);
                    }
                }
            }
            team_unit_idx += 1;
        }

        // 2. Apply CombatLootEvent economy events (e.g., HOOK_LOOT_DROP_ON_CAST gold drops).
        for ev in outcome.economy_events.as_slice() {
            if ev.team != team || ev.amount == 0 {
                continue;
            }
            if ev.kind_code == LOOT_KIND_GOLD_DROP {
                self.seats[seat_idx].gold += ev.amount as i32;
            } else {
                self.seats[seat_idx].gold += ev.amount as i32;
            }
        }

        // 3. Advance S19 unlockable champion combat quests (`unit_deltas` & `quest_counters`).
        let active_traits = self.seats[seat_idx].active_traits(&self.vocab);
        let board_owned: Vec<(String, u8, Vec<String>)> = board_slots
            .iter()
            .filter_map(|slot| self.seats[seat_idx].board.get(slot))
            .map(|u| (u.champion_id.clone(), u.star, u.items.clone()))
            .collect();
        let board_snaps: Vec<QuestUnitSnapshot<'_>> = board_owned
            .iter()
            .map(|(cid, star, items)| QuestUnitSnapshot {
                champion_id: cid.as_str(),
                star: *star,
                items: items.as_slice(),
                on_board: true,
            })
            .collect();
        self.seats[seat_idx].unlock_state.apply_combat_outcome(
            &self.vocab,
            stage,
            team,
            &board_snaps,
            &active_traits,
            outcome,
        );

        // 4. Advance post-combat trait macro hooks (Heartsteel Hearts payout, 8-Bit High Score tracker).
        let trait_rewards = process_post_combat_trait_hooks(
            compiled,
            team,
            won_pvp,
            is_pvp,
            team_kills,
            team_damage,
            &mut self.seats[seat_idx].trait_macro,
        );

        if let Some(hearts) = trait_rewards.heartsteel_cashout_hearts {
            self.spawn_heartsteel_payout_orb(seat_idx, hearts);
            self.seats[seat_idx]
                .unlock_state
                .record_heartsteel_payout(&self.vocab, stage, hearts);
        }
        if trait_rewards.eightbit_jackpot_triggered {
            self.spawn_eightbit_jackpot_orb(seat_idx);
        }
    }

    fn spawn_heartsteel_payout_orb(&mut self, seat_idx: usize, hearts: u32) {
        let gold = ((hearts / 18).max(4).min(60)) as i32;
        let mut items = Vec::new();
        let mut champion_costs = Vec::new();
        let tier = if hearts >= 300 {
            if !self.vocab.radiant_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.radiant_items.len());
                items.push(self.vocab.radiant_items[idx].clone());
            }
            items.push(self.vocab.preferred_full_duplicator_id().to_string());
            champion_costs.push(5);
            "prismatic"
        } else if hearts >= 160 {
            if !self.vocab.completed_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.completed_items.len());
                items.push(self.vocab.completed_items[idx].clone());
            }
            "gold"
        } else {
            if !self.vocab.component_items.is_empty() {
                let idx = self.rng.gen_range_usize(self.vocab.component_items.len());
                items.push(self.vocab.component_items[idx].clone());
            }
            "blue"
        };

        if let Some(orb_idx) = self.seats[seat_idx].first_free_orb_slot() {
            let (x, y) = LOOT_ORB_ANCHORS[orb_idx as usize];
            self.seats[seat_idx].loot_orbs.insert(
                orb_idx,
                InternalLootOrb {
                    orb_idx,
                    tier: tier.to_string(),
                    x,
                    y,
                    gold,
                    items,
                    champion_costs,
                },
            );
        } else {
            self.seats[seat_idx].gold += gold;
            for iid in items {
                self.seats[seat_idx].add_item_lossless(iid);
            }
        }
    }

    fn spawn_eightbit_jackpot_orb(&mut self, seat_idx: usize) {
        let mut items = Vec::new();
        if !self.vocab.radiant_items.is_empty() {
            let idx = self.rng.gen_range_usize(self.vocab.radiant_items.len());
            items.push(self.vocab.radiant_items[idx].clone());
        }
        items.push(self.vocab.preferred_full_duplicator_id().to_string());
        if let Some(orb_idx) = self.seats[seat_idx].first_free_orb_slot() {
            let (x, y) = LOOT_ORB_ANCHORS[orb_idx as usize];
            self.seats[seat_idx].loot_orbs.insert(
                orb_idx,
                InternalLootOrb {
                    orb_idx,
                    tier: "prismatic".to_string(),
                    x,
                    y,
                    gold: 25,
                    items,
                    champion_costs: vec![5],
                },
            );
        } else {
            self.seats[seat_idx].gold += 25;
            for iid in items {
                self.seats[seat_idx].add_item_lossless(iid);
            }
        }
    }

    fn process_eliminations(&mut self) {
        let mut newly_dead: Vec<usize> = (0..NUM_SEATS)
            .filter(|&s| self.seats[s].alive && self.seats[s].hp <= 0)
            .collect();
        if newly_dead.is_empty() {
            return;
        }

        let alive_before = (0..NUM_SEATS).filter(|&s| self.seats[s].alive).count();

        // Sort worst-off first so lowest HP receives lowest placement (e.g. 8th before 7th).
        newly_dead.sort_by_key(|&s| (self.seats[s].hp, self.seats[s].pre_round_hp, usize::MAX - s));

        let mut next_rank = alive_before as u8;
        for &s in &newly_dead {
            self.seats[s].alive = false;
            self.seats[s].placement = Some(next_rank);
            next_rank = next_rank.saturating_sub(1);
            self.return_eliminated_seat_to_pool(s);
        }

        let mut new_alive_mask = 0u8;
        for s in 0..NUM_SEATS {
            if self.seats[s].alive {
                new_alive_mask |= 1u8 << s;
            }
        }
        self.matchmaking.update_alive_mask(new_alive_mask);
    }

    fn return_eliminated_seat_to_pool(&mut self, seat_idx: usize) {
        let board_units: Vec<UnitEntity> = self.seats[seat_idx]
            .board
            .values()
            .cloned()
            .collect();
        let bench_units: Vec<UnitEntity> = self.seats[seat_idx]
            .bench
            .values()
            .cloned()
            .collect();
        self.seats[seat_idx].board.clear();
        self.seats[seat_idx].bench.clear();
        self.seats[seat_idx].modal_choices.clear();
        self.seats[seat_idx].loot_orbs.clear();

        for u in board_units.into_iter().chain(bench_units.into_iter()) {
            let copies = SeasonVocab::star_copy_count(u.star);
            self.pool.return_copies(&u.champion_id, copies);
        }
        self.return_shop_to_pool(seat_idx);
    }
}

fn build_full_timeline(pack: &SeasonDataPack) -> Vec<RoundSpec> {
    let mut by_sr: BTreeMap<String, RoundSpec> = BTreeMap::new();
    if let Some(rules) = &pack.macro_rules {
        for entry in &rules.round_timeline {
            by_sr.insert(
                entry.stage_round.clone(),
                RoundSpec {
                    stage_round: entry.stage_round.clone(),
                    stage: entry.stage,
                    round_num: entry.round,
                    kind: entry.kind,
                    has_augment: entry.has_augment,
                    has_carousel: entry.has_carousel,
                    notes: entry.notes.clone(),
                },
            );
        }
    }

    let mut out = Vec::new();
    // Stage 1: 1-1..1-4
    for r in 1..=4u8 {
        let sr = format!("1-{r}");
        if let Some(spec) = by_sr.remove(&sr) {
            out.push(spec);
        } else {
            out.push(RoundSpec {
                stage_round: sr,
                stage: 1,
                round_num: r,
                kind: if r == 1 {
                    RoundKind::Carousel
                } else {
                    RoundKind::Pve
                },
                has_augment: false,
                has_carousel: r == 1,
                notes: None,
            });
        }
    }

    // Stages 2..=6: 7 rounds each
    for st in 2..=6u8 {
        for r in 1..=7u8 {
            let sr = format!("{st}-{r}");
            if let Some(spec) = by_sr.remove(&sr) {
                out.push(spec);
            } else {
                let kind = if r == 4 {
                    RoundKind::Carousel
                } else if r == 7 {
                    RoundKind::Pve
                } else {
                    RoundKind::Pvp
                };
                out.push(RoundSpec {
                    stage_round: sr,
                    stage: st,
                    round_num: r,
                    kind,
                    has_augment: false,
                    has_carousel: r == 4,
                    notes: None,
                });
            }
        }
    }

    out
}
