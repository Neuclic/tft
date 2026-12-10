//! High-throughput lock-free Rayon batch simulation runner over zero-alloc `CombatSnapshot`s.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::time::Instant;
use tft_schema::ReplayUnitMeta;
use tft_sim_core::{
    outcome_hash, run_combat, stats::recompute_dirty_units, AbilityRegistry, CombatSnapshot,
    CombatWinner, FixedVec, SimConfig, SimError, Team, UnitState, MAX_UNITS,
};

thread_local! {
    /// Persistent per-worker-thread scratch snapshot so batch runs incur zero heap allocations
    /// per combat and zero per-batch reallocations once Rayon workers are warmed up.
    static SCRATCH_SNAPSHOT: RefCell<Option<Box<CombatSnapshot>>> = const { RefCell::new(None) };
}

/// Allocates a thread-local scratch snapshot in a dedicated cold non-inlined frame so
/// `CombatSnapshot::new(0)` (~115 KB) is never hoisted onto Rayon's recursive `join` stack.
#[cold]
#[inline(never)]
fn alloc_scratch_snapshot() -> Box<CombatSnapshot> {
    Box::new(CombatSnapshot::new(0))
}

/// Executes `f` with exclusive access to the calling thread's persistent scratch `CombatSnapshot`.
#[inline]
fn with_scratch_snapshot<R>(f: impl FnOnce(&mut CombatSnapshot) -> R) -> R {
    SCRATCH_SNAPSHOT.with(|cell| {
        let mut guard = cell.borrow_mut();
        let snap = guard.get_or_insert_with(alloc_scratch_snapshot);
        f(snap)
    })
}

/// Winner string label matching `CombatWinner` variants.
#[inline]
pub const fn winner_label(winner: CombatWinner) -> &'static str {
    match winner {
        CombatWinner::Blue => "Blue",
        CombatWinner::Red => "Red",
        CombatWinner::Draw => "Draw",
    }
}

/// Mixes `(run_index, seed, out_hash)` via SplitMix64 finalization so that combining across
/// runs via XOR is both commutative/associative (thread-schedule invariant) and never cancels
/// when different seeds happen to produce identical outcomes.
#[inline]
pub const fn mix_run_hash(run_index: u64, seed: u64, out_hash: u64) -> u64 {
    let mut z = out_hash
        ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ run_index.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn copy_fixed_vec<T: Clone, const CAP: usize>(dst: &mut FixedVec<T, CAP>, src: &FixedVec<T, CAP>) {
    dst.clear();
    for item in src.as_slice() {
        let _ = dst.try_push(item.clone());
    }
}

/// Copies fields of `src` into `dst` in-place.
///
/// When `same_template` is `true`, skips re-copying immutable combat-setup fields
/// (`id`, `uid`, `team`, `role`, `is_summon`, `base`, `static_mods`, `spell_program`,
/// `triggers`, `permanent_stacks_initial`) that `run_combat` never mutates.
#[inline]
fn reset_unit_in_place(dst: &mut UnitState, src: &UnitState, same_template: bool) {
    let UnitState {
        id,
        uid,
        team,
        role,
        is_summon,
        reserved_tile,
        hitbox_tile,
        pos_xy,
        move_state,
        alive,
        pending_death,
        current_hp,
        current_mana,
        banked_mana,
        mana_lock_timer,
        cc_timer,
        taunt_target,
        taunt_timer,
        disarm_timer,
        blind_timer,
        mana_reave_pct,
        untargetable,
        target,
        aa_phase,
        aa_latched_as,
        stats_dirty,
        base,
        static_mods,
        computed,
        spell_program,
        spell_cast_count,
        first_cast_time_sec,
        bleed_pool,
        bleed_dps,
        bleed_timer,
        bleed_accum,
        bleed_source,
        periodic_mana_accum,
        burn_tick_accum,
        triggers,
        trigger_fire_counts,
        trigger_periodic_accum,
        hp_below_armed,
        has_periodic_triggers,
        interceptors,
        min_hp_clamp,
        crit_counter,
        target_counter,
        effect_counter,
        damage_dealt,
        phy_dmg_dealt,
        mag_dmg_dealt,
        true_dmg_dealt,
        damage_blocked,
        damage_taken,
        healing_done,
        shielding_done,
        shield_absorbed_done,
        shield_absorbed_taken,
        kills,
        permanent_stacks_initial,
        permanent_stacks_gained,
        latent_power_mult,
        thief_gloves_mode,
        thief_rolls_needed,
        owner_level,
        star,
        summon_template_id,
        summoner_id,
        emp_timer,
        emp_attacks_left,
        emp_extra_targets,
        emp_aa_mult,
        emp_damage_type,
        emp_bonus_formula,
        damage_output_mult,
        ricochet_count,
        ricochet_dmg_ratio,
    } = src;

    if !same_template {
        dst.id = *id;
        dst.uid = *uid;
        dst.team = *team;
        dst.role = *role;
        dst.is_summon = *is_summon;
        dst.base = *base;
        dst.static_mods = *static_mods;
        dst.spell_program = *spell_program;
        copy_fixed_vec(&mut dst.triggers, triggers);
        dst.permanent_stacks_initial = *permanent_stacks_initial;
        dst.thief_gloves_mode = *thief_gloves_mode;
        dst.thief_rolls_needed = *thief_rolls_needed;
        dst.owner_level = *owner_level;
        dst.star = *star;
        dst.summon_template_id = *summon_template_id;
        dst.summoner_id = *summoner_id;
        dst.damage_output_mult = *damage_output_mult;
        dst.ricochet_count = *ricochet_count;
        dst.ricochet_dmg_ratio = *ricochet_dmg_ratio;
    } else if *thief_rolls_needed > 0 {
        dst.static_mods = *static_mods;
        copy_fixed_vec(&mut dst.triggers, triggers);
    }

    dst.reserved_tile = *reserved_tile;
    dst.hitbox_tile = *hitbox_tile;
    dst.pos_xy = *pos_xy;
    dst.move_state = *move_state;
    dst.alive = *alive;
    dst.pending_death = *pending_death;
    dst.current_hp = *current_hp;
    dst.current_mana = *current_mana;
    dst.banked_mana = *banked_mana;
    dst.mana_lock_timer = *mana_lock_timer;
    dst.cc_timer = *cc_timer;
    dst.taunt_target = *taunt_target;
    dst.taunt_timer = *taunt_timer;
    dst.disarm_timer = *disarm_timer;
    dst.blind_timer = *blind_timer;
    dst.mana_reave_pct = *mana_reave_pct;
    dst.untargetable = *untargetable;
    dst.target = *target;
    dst.aa_phase = *aa_phase;
    dst.aa_latched_as = *aa_latched_as;
    dst.stats_dirty = *stats_dirty;
    dst.computed = *computed;
    dst.spell_cast_count = *spell_cast_count;
    dst.first_cast_time_sec = *first_cast_time_sec;
    dst.bleed_pool = *bleed_pool;
    dst.bleed_dps = *bleed_dps;
    dst.bleed_timer = *bleed_timer;
    dst.bleed_accum = *bleed_accum;
    dst.bleed_source = *bleed_source;
    dst.periodic_mana_accum = *periodic_mana_accum;
    dst.burn_tick_accum = *burn_tick_accum;
    dst.trigger_fire_counts = *trigger_fire_counts;
    dst.trigger_periodic_accum = *trigger_periodic_accum;
    dst.hp_below_armed = *hp_below_armed;
    dst.has_periodic_triggers = *has_periodic_triggers;
    copy_fixed_vec(&mut dst.interceptors, interceptors);
    dst.min_hp_clamp = *min_hp_clamp;
    dst.crit_counter = *crit_counter;
    dst.target_counter = *target_counter;
    dst.effect_counter = *effect_counter;
    dst.damage_dealt = *damage_dealt;
    dst.phy_dmg_dealt = *phy_dmg_dealt;
    dst.mag_dmg_dealt = *mag_dmg_dealt;
    dst.true_dmg_dealt = *true_dmg_dealt;
    dst.damage_blocked = *damage_blocked;
    dst.damage_taken = *damage_taken;
    dst.healing_done = *healing_done;
    dst.shielding_done = *shielding_done;
    dst.shield_absorbed_done = *shield_absorbed_done;
    dst.shield_absorbed_taken = *shield_absorbed_taken;
    dst.kills = *kills;
    dst.permanent_stacks_gained = *permanent_stacks_gained;
    dst.latent_power_mult = *latent_power_mult;
    dst.emp_timer = *emp_timer;
    dst.emp_attacks_left = *emp_attacks_left;
    dst.emp_extra_targets = *emp_extra_targets;
    dst.emp_aa_mult = *emp_aa_mult;
    dst.emp_damage_type = *emp_damage_type;
    dst.emp_bonus_formula = *emp_bonus_formula;
}

/// Resets `dst` in-place from `template` with `match_seed = seed`, touching only active
/// initialized slots inside each `FixedVec` (zero heap allocation, L1/L2 cache friendly).
///
/// Exhaustive struct destructuring guarantees at compile time that no `CombatSnapshot` field
/// can be silently skipped if the kernel struct evolves.
#[inline]
pub fn reset_snapshot_in_place(dst: &mut CombatSnapshot, template: &CombatSnapshot, seed: u64) {
    reset_snapshot_in_place_inner(dst, template, seed, false);
}

/// Fast-path reset when `dst` was previously initialized from the exact same `template`
/// inside the current batch chunk, skipping immutable per-unit config copies (`triggers`,
/// `base`, `static_mods`, `spell_program`).
#[inline]
pub fn reset_snapshot_same_template_in_place(
    dst: &mut CombatSnapshot,
    template: &CombatSnapshot,
    seed: u64,
) {
    reset_snapshot_in_place_inner(dst, template, seed, true);
}

#[inline]
fn reset_snapshot_in_place_inner(
    dst: &mut CombatSnapshot,
    template: &CombatSnapshot,
    seed: u64,
    same_template: bool,
) {
    let CombatSnapshot {
        time_sec,
        tick,
        match_seed: _,
        next_seq,
        overtime_stacks,
        overtime_accum,
        combat_started_fired,
        reserved_mask,
        hitbox_grid,
        units,
        projectiles,
        zones,
        buffs,
        executions,
        icd_table,
        economy_events,
        quest_counters,
        team_execute_budget,
        team_execute_threshold,
    } = template;

    dst.time_sec = *time_sec;
    dst.tick = *tick;
    dst.match_seed = seed;
    dst.next_seq = *next_seq;
    dst.overtime_stacks = *overtime_stacks;
    dst.overtime_accum = *overtime_accum;
    dst.combat_started_fired = *combat_started_fired;
    dst.reserved_mask = *reserved_mask;
    dst.hitbox_grid = *hitbox_grid;

    // Fast in-place unit reset: reuse existing initialized slots to skip uninitialized
    // `MaybeUninit<TriggerDef>` stack traffic whenever `dst.units.len() >= units.len()`.
    let target_len = units.len();
    while dst.units.len() > target_len {
        let _ = dst.units.pop();
    }
    let common = dst.units.len();
    let can_skip_immutable = same_template && common == target_len;
    let src_units = units.as_slice();
    for (dst_u, src_u) in dst.units.as_mut_slice().iter_mut().zip(&src_units[..common]) {
        reset_unit_in_place(dst_u, src_u, can_skip_immutable);
    }
    for src_u in &src_units[common..] {
        let _ = dst.units.try_push(src_u.clone());
    }

    copy_fixed_vec(&mut dst.projectiles, projectiles);
    copy_fixed_vec(&mut dst.zones, zones);
    copy_fixed_vec(&mut dst.buffs, buffs);
    copy_fixed_vec(&mut dst.executions, executions);
    copy_fixed_vec(&mut dst.icd_table, icd_table);
    copy_fixed_vec(&mut dst.economy_events, economy_events);
    copy_fixed_vec(&mut dst.quest_counters, quest_counters);
    dst.team_execute_budget = *team_execute_budget;
    dst.team_execute_threshold = *team_execute_threshold;
}

/// Thread-local lock-free reduction accumulator for batch simulations.
#[derive(Copy, Clone, Debug, Default)]
struct BatchAccum {
    blue_wins: u64,
    red_wins: u64,
    draws: u64,
    total_duration_sec: f64,
    aggregate_hash: u64,
}

impl BatchAccum {
    #[inline]
    fn record(
        &mut self,
        run_index: u64,
        seed: u64,
        winner: CombatWinner,
        duration_sec: f32,
        out_hash: u64,
    ) {
        match winner {
            CombatWinner::Blue => self.blue_wins += 1,
            CombatWinner::Red => self.red_wins += 1,
            CombatWinner::Draw => self.draws += 1,
        }
        self.total_duration_sec += duration_sec as f64;
        self.aggregate_hash ^= mix_run_hash(run_index, seed, out_hash);
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        Self {
            blue_wins: self.blue_wins + other.blue_wins,
            red_wins: self.red_wins + other.red_wins,
            draws: self.draws + other.draws,
            total_duration_sec: self.total_duration_sec + other.total_duration_sec,
            aggregate_hash: self.aggregate_hash ^ other.aggregate_hash,
        }
    }
}

/// Summary statistics and optional per-run details produced by [`BatchRunner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchSummary {
    pub blue_wins: u64,
    pub red_wins: u64,
    pub draws: u64,
    pub total_runs: u64,
    pub elapsed_sec: f64,
    pub combats_per_sec: f64,
    pub avg_duration_sec: f64,
    pub aggregate_hash: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winners: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome_hashes: Option<Vec<u64>>,
}

impl BatchSummary {
    fn from_accum(
        accum: BatchAccum,
        total_runs: u64,
        elapsed_sec: f64,
        winners: Option<Vec<String>>,
        outcome_hashes: Option<Vec<u64>>,
    ) -> Self {
        let combats_per_sec = if elapsed_sec > 0.0 {
            total_runs as f64 / elapsed_sec
        } else {
            0.0
        };
        let avg_duration_sec = if total_runs > 0 {
            accum.total_duration_sec / total_runs as f64
        } else {
            0.0
        };
        Self {
            blue_wins: accum.blue_wins,
            red_wins: accum.red_wins,
            draws: accum.draws,
            total_runs,
            elapsed_sec,
            combats_per_sec,
            avg_duration_sec,
            aggregate_hash: accum.aggregate_hash,
            winners,
            outcome_hashes,
        }
    }
}

/// Computes balanced work chunk size (~32 chunks per worker thread, capped at 256)
/// to keep Rayon scheduling overhead negligible while eliminating tail-straggler stalls
/// when individual threads experience OS preemption or variable combat durations.
#[inline]
fn optimal_chunk_size(num_runs: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target_chunks = (threads * 32).max(1);
    num_runs.div_ceil(target_chunks).clamp(1, 256)
}

#[inline(never)]
fn exec_range_chunk(
    mut acc: BatchAccum,
    start: usize,
    end: usize,
    base_seed: u64,
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
) -> Result<BatchAccum, SimError> {
    with_scratch_snapshot(|snap| {
        for i in start..end {
            let seed = base_seed.wrapping_add(i as u64);
            if i == start {
                reset_snapshot_in_place(snap, template, seed);
            } else {
                reset_snapshot_same_template_in_place(snap, template, seed);
            }
            let outcome = run_combat(snap, registry, fast_cfg, None)?;
            let h = outcome_hash(&outcome);
            acc.record(i as u64, seed, outcome.winner, outcome.duration_sec, h);
        }
        Ok(acc)
    })
}

#[inline(never)]
fn exec_range_details_chunk(
    base_i: usize,
    out_slice: &mut [(CombatWinner, f32, u64)],
    base_seed: u64,
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
) -> Result<(), SimError> {
    with_scratch_snapshot(|snap| {
        for (offset, slot) in out_slice.iter_mut().enumerate() {
            let i = base_i + offset;
            let seed = base_seed.wrapping_add(i as u64);
            if offset == 0 {
                reset_snapshot_in_place(snap, template, seed);
            } else {
                reset_snapshot_same_template_in_place(snap, template, seed);
            }
            let outcome = run_combat(snap, registry, fast_cfg, None)?;
            *slot = (outcome.winner, outcome.duration_sec, outcome_hash(&outcome));
        }
        Ok(())
    })
}

#[inline(never)]
fn exec_seeds_chunk(
    mut acc: BatchAccum,
    base_i: usize,
    seed_chunk: &[u64],
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
) -> Result<BatchAccum, SimError> {
    with_scratch_snapshot(|snap| {
        for (offset, &seed) in seed_chunk.iter().enumerate() {
            let i = base_i + offset;
            if offset == 0 {
                reset_snapshot_in_place(snap, template, seed);
            } else {
                reset_snapshot_same_template_in_place(snap, template, seed);
            }
            let outcome = run_combat(snap, registry, fast_cfg, None)?;
            let h = outcome_hash(&outcome);
            acc.record(i as u64, seed, outcome.winner, outcome.duration_sec, h);
        }
        Ok(acc)
    })
}

#[inline(never)]
fn exec_seeds_details_chunk(
    out_slice: &mut [(CombatWinner, f32, u64)],
    seed_chunk: &[u64],
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
) -> Result<(), SimError> {
    with_scratch_snapshot(|snap| {
        for (offset, (slot, &seed)) in out_slice.iter_mut().zip(seed_chunk.iter()).enumerate() {
            if offset == 0 {
                reset_snapshot_in_place(snap, template, seed);
            } else {
                reset_snapshot_same_template_in_place(snap, template, seed);
            }
            let outcome = run_combat(snap, registry, fast_cfg, None)?;
            *slot = (outcome.winner, outcome.duration_sec, outcome_hash(&outcome));
        }
        Ok(())
    })
}

/// Deterministic fixed block size used for online telemetry variance reduction so results
/// are 100% bit-exact regardless of Rayon thread count or parallel vs sequential batch mode.
const TELEMETRY_BLOCK_SIZE: usize = 32;

/// Numerically stable online mean/variance accumulator supporting exact Chan parallel merge.
#[derive(Copy, Clone, Debug, Default)]
struct OnlineStat {
    count: u64,
    mean: f64,
    m2: f64,
}

impl OnlineStat {
    #[inline]
    fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        let other_n = other.count as f64;
        let self_n = self.count as f64;
        let total_n = total as f64;
        self.mean += delta * (other_n / total_n);
        self.m2 += other.m2 + delta * delta * (self_n * other_n / total_n);
        self.count = total;
    }

    #[inline]
    fn finish(&self) -> (f64, f64) {
        if self.count == 0 {
            (0.0, 0.0)
        } else {
            (self.mean, (self.m2 / (self.count as f64)).max(0.0).sqrt())
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct UnitTelemetryAccum {
    survived_count: u64,
    remaining_hp: OnlineStat,
    phy_dmg: OnlineStat,
    mag_dmg: OnlineStat,
    true_dmg: OnlineStat,
    total_dmg: OnlineStat,
    damage_blocked: OnlineStat,
    damage_taken: OnlineStat,
    shielding_done: OnlineStat,
    shield_absorbed_done: OnlineStat,
    shield_absorbed_taken: OnlineStat,
    healing_done: OnlineStat,
    kills: OnlineStat,
    casts: OnlineStat,
    first_cast_sec: OnlineStat,
}

impl UnitTelemetryAccum {
    #[inline]
    fn merge(&mut self, other: &Self) {
        self.survived_count += other.survived_count;
        self.remaining_hp.merge(other.remaining_hp);
        self.phy_dmg.merge(other.phy_dmg);
        self.mag_dmg.merge(other.mag_dmg);
        self.true_dmg.merge(other.true_dmg);
        self.total_dmg.merge(other.total_dmg);
        self.damage_blocked.merge(other.damage_blocked);
        self.damage_taken.merge(other.damage_taken);
        self.shielding_done.merge(other.shielding_done);
        self.shield_absorbed_done.merge(other.shield_absorbed_done);
        self.shield_absorbed_taken.merge(other.shield_absorbed_taken);
        self.healing_done.merge(other.healing_done);
        self.kills.merge(other.kills);
        self.casts.merge(other.casts);
        self.first_cast_sec.merge(other.first_cast_sec);
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct TeamTelemetryAccum {
    phy_dmg: OnlineStat,
    mag_dmg: OnlineStat,
    true_dmg: OnlineStat,
    total_dmg: OnlineStat,
    damage_blocked: OnlineStat,
    damage_taken: OnlineStat,
    shielding_done: OnlineStat,
    shield_absorbed_done: OnlineStat,
    shield_absorbed_taken: OnlineStat,
    healing_done: OnlineStat,
    kills: OnlineStat,
    casts: OnlineStat,
}

impl TeamTelemetryAccum {
    #[inline]
    fn merge(&mut self, other: &Self) {
        self.phy_dmg.merge(other.phy_dmg);
        self.mag_dmg.merge(other.mag_dmg);
        self.true_dmg.merge(other.true_dmg);
        self.total_dmg.merge(other.total_dmg);
        self.damage_blocked.merge(other.damage_blocked);
        self.damage_taken.merge(other.damage_taken);
        self.shielding_done.merge(other.shielding_done);
        self.shield_absorbed_done.merge(other.shield_absorbed_done);
        self.shield_absorbed_taken.merge(other.shield_absorbed_taken);
        self.healing_done.merge(other.healing_done);
        self.kills.merge(other.kills);
        self.casts.merge(other.casts);
    }
}

#[derive(Clone)]
struct BlockTelemetryAccum {
    units: [UnitTelemetryAccum; MAX_UNITS],
    teams: [TeamTelemetryAccum; 2],
}

impl BlockTelemetryAccum {
    fn new() -> Self {
        Self {
            units: [UnitTelemetryAccum::default(); MAX_UNITS],
            teams: [TeamTelemetryAccum::default(); 2],
        }
    }

    #[inline]
    fn record_outcome(&mut self, outcome: &tft_sim_core::CombatOutcomeSummary) {
        let mut t_phy = [0.0_f64; 2];
        let mut t_mag = [0.0_f64; 2];
        let mut t_true = [0.0_f64; 2];
        let mut t_tot = [0.0_f64; 2];
        let mut t_blk = [0.0_f64; 2];
        let mut t_tkn = [0.0_f64; 2];
        let mut t_shd = [0.0_f64; 2];
        let mut t_shd_abs_done = [0.0_f64; 2];
        let mut t_shd_abs_tkn = [0.0_f64; 2];
        let mut t_heal = [0.0_f64; 2];
        let mut t_kills = [0.0_f64; 2];
        let mut t_casts = [0.0_f64; 2];

        for d in outcome.unit_deltas.as_slice() {
            let tid = d.team.index();
            let phy = d.phy_dmg_dealt as f64;
            let mag = d.mag_dmg_dealt as f64;
            let tru = d.true_dmg_dealt as f64;
            let tot = d.damage_dealt as f64;
            let blk = d.damage_blocked as f64;
            let tkn = d.damage_taken as f64;
            let shd = d.shielding_done as f64;
            let shd_abs_done = d.shield_absorbed_done as f64;
            let shd_abs_tkn = d.shield_absorbed_taken as f64;
            let heal = d.healing_done as f64;
            let kills = d.kills as f64;
            let casts = d.spell_cast_count as f64;

            t_phy[tid] += phy;
            t_mag[tid] += mag;
            t_true[tid] += tru;
            t_tot[tid] += tot;
            t_blk[tid] += blk;
            t_tkn[tid] += tkn;
            t_shd[tid] += shd;
            t_shd_abs_done[tid] += shd_abs_done;
            t_shd_abs_tkn[tid] += shd_abs_tkn;
            t_heal[tid] += heal;
            t_kills[tid] += kills;
            t_casts[tid] += casts;

            let idx = d.unit_id.index();
            if idx < MAX_UNITS {
                let acc = &mut self.units[idx];
                if d.survived {
                    acc.survived_count += 1;
                }
                acc.remaining_hp.push(d.remaining_hp as f64);
                acc.phy_dmg.push(phy);
                acc.mag_dmg.push(mag);
                acc.true_dmg.push(tru);
                acc.total_dmg.push(tot);
                acc.damage_blocked.push(blk);
                acc.damage_taken.push(tkn);
                acc.shielding_done.push(shd);
                acc.shield_absorbed_done.push(shd_abs_done);
                acc.shield_absorbed_taken.push(shd_abs_tkn);
                acc.healing_done.push(heal);
                acc.kills.push(kills);
                acc.casts.push(casts);
                if let Some(t_cast) = d.first_cast_time_sec {
                    acc.first_cast_sec.push(t_cast as f64);
                }
            }
        }

        for tid in 0..2 {
            let t = &mut self.teams[tid];
            t.phy_dmg.push(t_phy[tid]);
            t.mag_dmg.push(t_mag[tid]);
            t.true_dmg.push(t_true[tid]);
            t.total_dmg.push(t_tot[tid]);
            t.damage_blocked.push(t_blk[tid]);
            t.damage_taken.push(t_tkn[tid]);
            t.shielding_done.push(t_shd[tid]);
            t.shield_absorbed_done.push(t_shd_abs_done[tid]);
            t.shield_absorbed_taken.push(t_shd_abs_tkn[tid]);
            t.healing_done.push(t_heal[tid]);
            t.kills.push(t_kills[tid]);
            t.casts.push(t_casts[tid]);
        }
    }

    fn merge(&mut self, other: &Self, active_units: usize) {
        let n = active_units.min(MAX_UNITS);
        for i in 0..n {
            self.units[i].merge(&other.units[i]);
        }
        self.teams[0].merge(&other.teams[0]);
        self.teams[1].merge(&other.teams[1]);
    }
}

#[inline(never)]
fn exec_g5_telemetry_block(
    base_i: usize,
    out_slice: &mut [G5RunRecord],
    base_seed: u64,
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
    collect_telemetry: bool,
) -> Result<Option<Box<BlockTelemetryAccum>>, SimError> {
    let mut telem = if collect_telemetry {
        Some(Box::new(BlockTelemetryAccum::new()))
    } else {
        None
    };
    with_scratch_snapshot(|snap| {
        for (offset, slot) in out_slice.iter_mut().enumerate() {
            let i = base_i + offset;
            let seed = base_seed.wrapping_add(i as u64);
            if offset == 0 {
                reset_snapshot_in_place(snap, template, seed);
            } else {
                reset_snapshot_same_template_in_place(snap, template, seed);
            }
            let outcome = run_combat(snap, registry, fast_cfg, None)?;
            if let Some(ref mut acc) = telem {
                acc.record_outcome(&outcome);
            }
            let mut blue_hp = 0.0_f32;
            let mut red_hp = 0.0_f32;
            let mut first_casts = [None; MAX_UNITS];
            for d in outcome.unit_deltas.as_slice() {
                match d.team {
                    Team::Blue => blue_hp += d.remaining_hp,
                    Team::Red => red_hp += d.remaining_hp,
                }
                let idx = d.unit_id.index();
                if idx < MAX_UNITS {
                    first_casts[idx] = d.first_cast_time_sec;
                }
            }
            *slot = G5RunRecord {
                winner: outcome.winner,
                duration_sec: outcome.duration_sec,
                blue_survivors: outcome.surviving_non_summon_count[0],
                red_survivors: outcome.surviving_non_summon_count[1],
                blue_remaining_hp: blue_hp,
                red_remaining_hp: red_hp,
                outcome_hash: outcome_hash(&outcome),
                first_casts,
            };
        }
        Ok(telem)
    })
}

/// Builds a tick-0 snapshot with `overrides` applied without cloning `AbilityRegistry` or `units_meta`.
pub fn prepare_overridden_snapshot(
    template: &CombatSnapshot,
    base_config: &SimConfig,
    overrides: &tft_schema::SimConfigOverrides,
) -> Result<(Box<CombatSnapshot>, SimConfig), SimError> {
    let mut cfg = base_config.clone();
    tft_compiler::apply_sim_config_overrides(&mut cfg, overrides);
    let mut snap = Box::new(template.clone());
    snap.validate(&cfg)?;
    for u in snap.units.as_mut_slice() {
        if u.alive {
            u.stats_dirty = true;
        }
    }
    recompute_dirty_units(&mut snap, &cfg);
    if snap.tick == 0 {
        for u in snap.units.as_mut_slice() {
            if u.alive {
                u.current_hp = u.computed.max_hp;
            }
        }
    }
    Ok((snap, cfg))
}

#[inline(never)]
fn exec_g5_chunk(
    base_i: usize,
    out_slice: &mut [G5RunRecord],
    base_seed: u64,
    template: &CombatSnapshot,
    registry: &AbilityRegistry,
    fast_cfg: &SimConfig,
) -> Result<(), SimError> {
    let _ = exec_g5_telemetry_block(
        base_i,
        out_slice,
        base_seed,
        template,
        registry,
        fast_cfg,
        false,
    )?;
    Ok(())
}

/// Multi-core Rayon batch simulation engine for `tft-sim-core`.
pub struct BatchRunner;

impl BatchRunner {
    /// Runs `num_runs` combats in parallel across seeds `base_seed.wrapping_add(0..num_runs)`.
    pub fn run_range(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        num_runs: usize,
        base_seed: u64,
        return_details: bool,
    ) -> Result<BatchSummary, SimError> {
        let mut fast_cfg = config.clone();
        fast_cfg.trace_mode = false;
        template.validate(&fast_cfg)?;

        let started = Instant::now();
        if num_runs == 0 {
            let elapsed = started.elapsed().as_secs_f64();
            let (winners, hashes) = if return_details {
                (Some(Vec::new()), Some(Vec::new()))
            } else {
                (None, None)
            };
            return Ok(BatchSummary::from_accum(
                BatchAccum::default(),
                0,
                elapsed,
                winners,
                hashes,
            ));
        }

        if !return_details {
            let chunk_size = optimal_chunk_size(num_runs);
            let num_chunks = num_runs.div_ceil(chunk_size);
            let accum = (0..num_chunks)
                .into_par_iter()
                .try_fold(BatchAccum::default, |acc, chunk_idx| -> Result<BatchAccum, SimError> {
                    let start = chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(num_runs);
                    exec_range_chunk(acc, start, end, base_seed, template, registry, &fast_cfg)
                })
                .try_reduce(BatchAccum::default, |a, b| Ok(a.merge(b)))?;

            let elapsed = started.elapsed().as_secs_f64();
            Ok(BatchSummary::from_accum(
                accum,
                num_runs as u64,
                elapsed,
                None,
                None,
            ))
        } else {
            let mut per_run: Vec<(CombatWinner, f32, u64)> =
                vec![(CombatWinner::Draw, 0.0, 0); num_runs];
            let chunk_size = optimal_chunk_size(num_runs);
            per_run
                .par_chunks_mut(chunk_size)
                .enumerate()
                .try_for_each(|(chunk_idx, out_slice)| -> Result<(), SimError> {
                    let base_i = chunk_idx * chunk_size;
                    exec_range_details_chunk(
                        base_i,
                        out_slice,
                        base_seed,
                        template,
                        registry,
                        &fast_cfg,
                    )
                })?;

            let mut accum = BatchAccum::default();
            let mut winners = Vec::with_capacity(num_runs);
            let mut hashes = Vec::with_capacity(num_runs);
            for (i, (winner, duration_sec, h)) in per_run.into_iter().enumerate() {
                let seed = base_seed.wrapping_add(i as u64);
                accum.record(i as u64, seed, winner, duration_sec, h);
                winners.push(winner_label(winner).to_string());
                hashes.push(h);
            }
            let elapsed = started.elapsed().as_secs_f64();
            Ok(BatchSummary::from_accum(
                accum,
                num_runs as u64,
                elapsed,
                Some(winners),
                Some(hashes),
            ))
        }
    }

    /// Runs combats in parallel over an explicit slice of deterministic `seeds`.
    pub fn run_seeds(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        seeds: &[u64],
        return_details: bool,
    ) -> Result<BatchSummary, SimError> {
        let mut fast_cfg = config.clone();
        fast_cfg.trace_mode = false;
        template.validate(&fast_cfg)?;

        let started = Instant::now();
        let num_runs = seeds.len();
        if num_runs == 0 {
            let elapsed = started.elapsed().as_secs_f64();
            let (winners, hashes) = if return_details {
                (Some(Vec::new()), Some(Vec::new()))
            } else {
                (None, None)
            };
            return Ok(BatchSummary::from_accum(
                BatchAccum::default(),
                0,
                elapsed,
                winners,
                hashes,
            ));
        }

        let chunk_size = optimal_chunk_size(num_runs);
        if !return_details {
            let accum = seeds
                .par_chunks(chunk_size)
                .enumerate()
                .try_fold(
                    BatchAccum::default,
                    |acc, (chunk_idx, seed_chunk)| -> Result<BatchAccum, SimError> {
                        let base_i = chunk_idx * chunk_size;
                        exec_seeds_chunk(acc, base_i, seed_chunk, template, registry, &fast_cfg)
                    },
                )
                .try_reduce(BatchAccum::default, |a, b| Ok(a.merge(b)))?;

            let elapsed = started.elapsed().as_secs_f64();
            Ok(BatchSummary::from_accum(
                accum,
                num_runs as u64,
                elapsed,
                None,
                None,
            ))
        } else {
            let mut per_run: Vec<(CombatWinner, f32, u64)> =
                vec![(CombatWinner::Draw, 0.0, 0); num_runs];
            per_run
                .par_chunks_mut(chunk_size)
                .zip(seeds.par_chunks(chunk_size))
                .try_for_each(|(out_slice, seed_chunk)| -> Result<(), SimError> {
                    exec_seeds_details_chunk(out_slice, seed_chunk, template, registry, &fast_cfg)
                })?;

            let mut accum = BatchAccum::default();
            let mut winners = Vec::with_capacity(num_runs);
            let mut hashes = Vec::with_capacity(num_runs);
            for (i, ((winner, duration_sec, h), &seed)) in
                per_run.into_iter().zip(seeds.iter()).enumerate()
            {
                accum.record(i as u64, seed, winner, duration_sec, h);
                winners.push(winner_label(winner).to_string());
                hashes.push(h);
            }
            let elapsed = started.elapsed().as_secs_f64();
            Ok(BatchSummary::from_accum(
                accum,
                num_runs as u64,
                elapsed,
                Some(winners),
                Some(hashes),
            ))
        }
    }

    /// Runs `num_runs` combats in parallel across seeds `base_seed.wrapping_add(0..num_runs)`
    /// using zero-alloc per-worker scratch snapshots and returns full G5 distribution statistics
    /// (win rates, duration, survivors, remaining HP, and per-unit first-cast timestamps).
    pub fn run_g5_distribution(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        units_meta: &[ReplayUnitMeta],
        num_runs: usize,
        base_seed: u64,
    ) -> Result<G5DistributionSummary, SimError> {
        let mut fast_cfg = config.clone();
        fast_cfg.trace_mode = false;
        template.validate(&fast_cfg)?;

        let started = Instant::now();
        if num_runs == 0 {
            let elapsed = started.elapsed().as_secs_f64();
            let unit_first_casts = units_meta
                .iter()
                .map(|m| UnitFirstCastStats {
                    unit_id: m.unit_id,
                    team: m.team.clone(),
                    champion_id: m.champion_id.clone(),
                    cast_rate: 0.0,
                    mean_sec: None,
                    std_sec: None,
                    p05_sec: None,
                    p50_sec: None,
                    p95_sec: None,
                })
                .collect();
            return Ok(G5DistributionSummary {
                blue_wins: 0,
                red_wins: 0,
                draws: 0,
                total_runs: 0,
                blue_win_rate: 0.0,
                red_win_rate: 0.0,
                draw_rate: 0.0,
                elapsed_sec: elapsed,
                combats_per_sec: 0.0,
                aggregate_hash: 0,
                duration: DistributionStats::zero(),
                blue_survivors: DistributionStats::zero(),
                red_survivors: DistributionStats::zero(),
                blue_remaining_hp: DistributionStats::zero(),
                red_remaining_hp: DistributionStats::zero(),
                unit_first_casts,
            });
        }

        let mut per_run: Vec<G5RunRecord> = vec![G5RunRecord::empty(); num_runs];
        let chunk_size = optimal_chunk_size(num_runs);
        per_run
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_idx, out_slice)| -> Result<(), SimError> {
                let base_i = chunk_idx * chunk_size;
                exec_g5_chunk(base_i, out_slice, base_seed, template, registry, &fast_cfg)
            })?;

        // Deterministic sequential reduction over `0..num_runs` so all floating-point sums,
        // stds, quantiles, and aggregate_hash are 100% invariant to thread scheduling.
        let mut blue_wins = 0u64;
        let mut red_wins = 0u64;
        let mut draws = 0u64;
        let mut aggregate_hash = 0u64;

        let mut durations = Vec::with_capacity(num_runs);
        let mut blue_survs = Vec::with_capacity(num_runs);
        let mut red_survs = Vec::with_capacity(num_runs);
        let mut blue_hps = Vec::with_capacity(num_runs);
        let mut red_hps = Vec::with_capacity(num_runs);
        let mut unit_cast_samples: Vec<Vec<f64>> = units_meta
            .iter()
            .map(|_| Vec::with_capacity(num_runs))
            .collect();

        for (i, rec) in per_run.iter().enumerate() {
            let seed = base_seed.wrapping_add(i as u64);
            match rec.winner {
                CombatWinner::Blue => blue_wins += 1,
                CombatWinner::Red => red_wins += 1,
                CombatWinner::Draw => draws += 1,
            }
            aggregate_hash ^= mix_run_hash(i as u64, seed, rec.outcome_hash);
            durations.push(rec.duration_sec as f64);
            blue_survs.push(rec.blue_survivors as f64);
            red_survs.push(rec.red_survivors as f64);
            blue_hps.push(rec.blue_remaining_hp as f64);
            red_hps.push(rec.red_remaining_hp as f64);

            for (meta, samples) in units_meta.iter().zip(unit_cast_samples.iter_mut()) {
                if let Some(Some(t)) = rec.first_casts.get(meta.unit_id as usize) {
                    samples.push(*t as f64);
                }
            }
        }

        let total_runs = num_runs as u64;
        let inv_n = 1.0 / (total_runs as f64);
        let duration = DistributionStats::from_samples(&mut durations);
        let blue_survivors = DistributionStats::from_samples(&mut blue_survs);
        let red_survivors = DistributionStats::from_samples(&mut red_survs);
        let blue_remaining_hp = DistributionStats::from_samples(&mut blue_hps);
        let red_remaining_hp = DistributionStats::from_samples(&mut red_hps);

        let unit_first_casts = units_meta
            .iter()
            .zip(unit_cast_samples.iter_mut())
            .map(|(meta, samples)| {
                let cast_rate = (samples.len() as f64) * inv_n;
                if samples.is_empty() {
                    UnitFirstCastStats {
                        unit_id: meta.unit_id,
                        team: meta.team.clone(),
                        champion_id: meta.champion_id.clone(),
                        cast_rate,
                        mean_sec: None,
                        std_sec: None,
                        p05_sec: None,
                        p50_sec: None,
                        p95_sec: None,
                    }
                } else {
                    let stats = DistributionStats::from_samples(samples);
                    UnitFirstCastStats {
                        unit_id: meta.unit_id,
                        team: meta.team.clone(),
                        champion_id: meta.champion_id.clone(),
                        cast_rate,
                        mean_sec: Some(stats.mean),
                        std_sec: Some(stats.std),
                        p05_sec: Some(stats.p05),
                        p50_sec: Some(stats.p50),
                        p95_sec: Some(stats.p95),
                    }
                }
            })
            .collect();

        let elapsed_sec = started.elapsed().as_secs_f64();
        let combats_per_sec = if elapsed_sec > 0.0 {
            total_runs as f64 / elapsed_sec
        } else {
            0.0
        };

        Ok(G5DistributionSummary {
            blue_wins,
            red_wins,
            draws,
            total_runs,
            blue_win_rate: (blue_wins as f64) * inv_n,
            red_win_rate: (red_wins as f64) * inv_n,
            draw_rate: (draws as f64) * inv_n,
            elapsed_sec,
            combats_per_sec,
            aggregate_hash,
            duration,
            blue_survivors,
            red_survivors,
            blue_remaining_hp,
            red_remaining_hp,
            unit_first_casts,
        })
    }

    /// Runs `num_runs` combats in parallel across seeds `base_seed.wrapping_add(0..num_runs)`
    /// and returns full G5 distribution statistics plus Rayon-aggregated per-unit and team
    /// telemetry (phy/mag/true/total dmg, blocked, taken, shielding applied & absorbed,
    /// healing, kills, survival rate, casts).
    pub fn run_telemetry_distribution(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        units_meta: &[ReplayUnitMeta],
        num_runs: usize,
        base_seed: u64,
        include_telemetry: bool,
    ) -> Result<TelemetryDistributionSummary, SimError> {
        Self::run_telemetry_impl(
            template,
            registry,
            config,
            units_meta,
            num_runs,
            base_seed,
            include_telemetry,
            true,
        )
    }

    /// Runs `num_runs` combats sequentially on the calling thread's persistent scratch snapshot
    /// (designed to be invoked inside an outer matchup-level Rayon `.par_iter()` loop) while
    /// using the exact same `TELEMETRY_BLOCK_SIZE` reduction so results are bit-exact with
    /// [`Self::run_telemetry_distribution`].
    pub fn run_telemetry_sequential(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        units_meta: &[ReplayUnitMeta],
        num_runs: usize,
        base_seed: u64,
        include_telemetry: bool,
    ) -> Result<TelemetryDistributionSummary, SimError> {
        Self::run_telemetry_impl(
            template,
            registry,
            config,
            units_meta,
            num_runs,
            base_seed,
            include_telemetry,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_telemetry_impl(
        template: &CombatSnapshot,
        registry: &AbilityRegistry,
        config: &SimConfig,
        units_meta: &[ReplayUnitMeta],
        num_runs: usize,
        base_seed: u64,
        include_telemetry: bool,
        parallel_seeds: bool,
    ) -> Result<TelemetryDistributionSummary, SimError> {
        let mut fast_cfg = config.clone();
        fast_cfg.trace_mode = false;
        template.validate(&fast_cfg)?;

        let started = Instant::now();
        if num_runs == 0 {
            let g5 = Self::run_g5_distribution(
                template,
                registry,
                &fast_cfg,
                units_meta,
                0,
                base_seed,
            )?;
            let unit_telemetry = if include_telemetry {
                Some(
                    units_meta
                        .iter()
                        .map(|m| UnitTelemetryStats::zero(m))
                        .collect(),
                )
            } else {
                None
            };
            let team_telemetry = if include_telemetry {
                Some([TeamTelemetryStats::zero(), TeamTelemetryStats::zero()])
            } else {
                None
            };
            return Ok(TelemetryDistributionSummary {
                g5,
                unit_telemetry,
                team_telemetry,
            });
        }

        let mut per_run: Vec<G5RunRecord> = vec![G5RunRecord::empty(); num_runs];
        let block_size = TELEMETRY_BLOCK_SIZE;
        let block_accumulators: Vec<Option<Box<BlockTelemetryAccum>>> = if parallel_seeds {
            per_run
                .par_chunks_mut(block_size)
                .enumerate()
                .map(|(block_idx, out_slice)| {
                    let base_i = block_idx * block_size;
                    exec_g5_telemetry_block(
                        base_i,
                        out_slice,
                        base_seed,
                        template,
                        registry,
                        &fast_cfg,
                        include_telemetry,
                    )
                })
                .collect::<Result<Vec<_>, SimError>>()?
        } else {
            per_run
                .chunks_mut(block_size)
                .enumerate()
                .map(|(block_idx, out_slice)| {
                    let base_i = block_idx * block_size;
                    exec_g5_telemetry_block(
                        base_i,
                        out_slice,
                        base_seed,
                        template,
                        registry,
                        &fast_cfg,
                        include_telemetry,
                    )
                })
                .collect::<Result<Vec<_>, SimError>>()?
        };

        let mut blue_wins = 0u64;
        let mut red_wins = 0u64;
        let mut draws = 0u64;
        let mut aggregate_hash = 0u64;

        let mut durations = Vec::with_capacity(num_runs);
        let mut blue_survs = Vec::with_capacity(num_runs);
        let mut red_survs = Vec::with_capacity(num_runs);
        let mut blue_hps = Vec::with_capacity(num_runs);
        let mut red_hps = Vec::with_capacity(num_runs);
        let mut unit_cast_samples: Vec<Vec<f64>> = units_meta
            .iter()
            .map(|_| Vec::with_capacity(num_runs))
            .collect();

        for (i, rec) in per_run.iter().enumerate() {
            let seed = base_seed.wrapping_add(i as u64);
            match rec.winner {
                CombatWinner::Blue => blue_wins += 1,
                CombatWinner::Red => red_wins += 1,
                CombatWinner::Draw => draws += 1,
            }
            aggregate_hash ^= mix_run_hash(i as u64, seed, rec.outcome_hash);
            durations.push(rec.duration_sec as f64);
            blue_survs.push(rec.blue_survivors as f64);
            red_survs.push(rec.red_survivors as f64);
            blue_hps.push(rec.blue_remaining_hp as f64);
            red_hps.push(rec.red_remaining_hp as f64);

            for (meta, samples) in units_meta.iter().zip(unit_cast_samples.iter_mut()) {
                if let Some(Some(t)) = rec.first_casts.get(meta.unit_id as usize) {
                    samples.push(*t as f64);
                }
            }
        }

        let total_runs = num_runs as u64;
        let inv_n = 1.0 / (total_runs as f64);
        let duration = DistributionStats::from_samples(&mut durations);
        let blue_survivors = DistributionStats::from_samples(&mut blue_survs);
        let red_survivors = DistributionStats::from_samples(&mut red_survs);
        let blue_remaining_hp = DistributionStats::from_samples(&mut blue_hps);
        let red_remaining_hp = DistributionStats::from_samples(&mut red_hps);

        let unit_first_casts = units_meta
            .iter()
            .zip(unit_cast_samples.iter_mut())
            .map(|(meta, samples)| {
                let cast_rate = (samples.len() as f64) * inv_n;
                if samples.is_empty() {
                    UnitFirstCastStats {
                        unit_id: meta.unit_id,
                        team: meta.team.clone(),
                        champion_id: meta.champion_id.clone(),
                        cast_rate,
                        mean_sec: None,
                        std_sec: None,
                        p05_sec: None,
                        p50_sec: None,
                        p95_sec: None,
                    }
                } else {
                    let stats = DistributionStats::from_samples(samples);
                    UnitFirstCastStats {
                        unit_id: meta.unit_id,
                        team: meta.team.clone(),
                        champion_id: meta.champion_id.clone(),
                        cast_rate,
                        mean_sec: Some(stats.mean),
                        std_sec: Some(stats.std),
                        p05_sec: Some(stats.p05),
                        p50_sec: Some(stats.p50),
                        p95_sec: Some(stats.p95),
                    }
                }
            })
            .collect();

        let (unit_telemetry, team_telemetry) = if include_telemetry {
            let active_units = template.units.len().min(MAX_UNITS);
            let mut merged = Box::new(BlockTelemetryAccum::new());
            for blk_opt in &block_accumulators {
                if let Some(blk) = blk_opt {
                    merged.merge(blk, active_units);
                }
            }
            let unit_stats: Vec<UnitTelemetryStats> = units_meta
                .iter()
                .map(|m| {
                    let idx = m.unit_id as usize;
                    if idx < MAX_UNITS {
                        UnitTelemetryStats::from_accum(m, &merged.units[idx], inv_n)
                    } else {
                        UnitTelemetryStats::zero(m)
                    }
                })
                .collect();
            let team_stats = [
                TeamTelemetryStats::from_accum(&merged.teams[0]),
                TeamTelemetryStats::from_accum(&merged.teams[1]),
            ];
            (Some(unit_stats), Some(team_stats))
        } else {
            (None, None)
        };

        let elapsed_sec = started.elapsed().as_secs_f64();
        let combats_per_sec = if elapsed_sec > 0.0 {
            total_runs as f64 / elapsed_sec
        } else {
            0.0
        };

        Ok(TelemetryDistributionSummary {
            g5: G5DistributionSummary {
                blue_wins,
                red_wins,
                draws,
                total_runs,
                blue_win_rate: (blue_wins as f64) * inv_n,
                red_win_rate: (red_wins as f64) * inv_n,
                draw_rate: (draws as f64) * inv_n,
                elapsed_sec,
                combats_per_sec,
                aggregate_hash,
                duration,
                blue_survivors,
                red_survivors,
                blue_remaining_hp,
                red_remaining_hp,
                unit_first_casts,
            },
            unit_telemetry,
            team_telemetry,
        })
    }
}

/// Per-run flat stack-inline record collected during `run_g5_distribution`.
#[derive(Copy, Clone)]
struct G5RunRecord {
    winner: CombatWinner,
    duration_sec: f32,
    blue_survivors: u8,
    red_survivors: u8,
    blue_remaining_hp: f32,
    red_remaining_hp: f32,
    outcome_hash: u64,
    first_casts: [Option<f32>; MAX_UNITS],
}

impl G5RunRecord {
    const fn empty() -> Self {
        Self {
            winner: CombatWinner::Draw,
            duration_sec: 0.0,
            blue_survivors: 0,
            red_survivors: 0,
            blue_remaining_hp: 0.0,
            red_remaining_hp: 0.0,
            outcome_hash: 0,
            first_casts: [None; MAX_UNITS],
        }
    }
}

/// Summary statistics (`mean`, `std`, `p05`, `p50`, `p95`) for a scalar distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistributionStats {
    pub mean: f64,
    pub std: f64,
    pub p05: f64,
    pub p50: f64,
    pub p95: f64,
}

impl DistributionStats {
    pub const fn zero() -> Self {
        Self {
            mean: 0.0,
            std: 0.0,
            p05: 0.0,
            p50: 0.0,
            p95: 0.0,
        }
    }

    /// Computes exact mean, population std, and linear-interpolated 5th/50th/95th percentiles.
    pub fn from_samples(samples: &mut [f64]) -> Self {
        if samples.is_empty() {
            return Self::zero();
        }
        let n = samples.len() as f64;
        let mean = samples.iter().copied().sum::<f64>() / n;
        let var = samples
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let std = var.max(0.0).sqrt();
        samples.sort_unstable_by(f64::total_cmp);
        Self {
            mean,
            std,
            p05: sorted_quantile(samples, 0.05),
            p50: sorted_quantile(samples, 0.50),
            p95: sorted_quantile(samples, 0.95),
        }
    }
}

#[inline]
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Per-unit first-cast timestamp distribution across a G5 multi-seed batch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitFirstCastStats {
    pub unit_id: u16,
    pub team: String,
    pub champion_id: String,
    pub cast_rate: f64,
    pub mean_sec: Option<f64>,
    pub std_sec: Option<f64>,
    pub p05_sec: Option<f64>,
    pub p50_sec: Option<f64>,
    pub p95_sec: Option<f64>,
}

/// Full G5 multi-seed distribution summary produced by [`BatchRunner::run_g5_distribution`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct G5DistributionSummary {
    pub blue_wins: u64,
    pub red_wins: u64,
    pub draws: u64,
    pub total_runs: u64,
    pub blue_win_rate: f64,
    pub red_win_rate: f64,
    pub draw_rate: f64,
    pub elapsed_sec: f64,
    pub combats_per_sec: f64,
    pub aggregate_hash: u64,
    pub duration: DistributionStats,
    pub blue_survivors: DistributionStats,
    pub red_survivors: DistributionStats,
    pub blue_remaining_hp: DistributionStats,
    pub red_remaining_hp: DistributionStats,
    pub unit_first_casts: Vec<UnitFirstCastStats>,
}

/// Aggregated per-unit combat telemetry (mean & population std across N runs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitTelemetryStats {
    pub unit_id: u16,
    pub team: String,
    pub champion_id: String,
    pub star: u8,
    pub survival_rate: f64,
    pub remaining_hp_mean: f64,
    pub remaining_hp_std: f64,
    pub phy_dmg_mean: f64,
    pub phy_dmg_std: f64,
    pub mag_dmg_mean: f64,
    pub mag_dmg_std: f64,
    pub true_dmg_mean: f64,
    pub true_dmg_std: f64,
    pub total_dmg_mean: f64,
    pub total_dmg_std: f64,
    pub damage_blocked_mean: f64,
    pub damage_blocked_std: f64,
    pub damage_taken_mean: f64,
    pub damage_taken_std: f64,
    pub shielding_done_mean: f64,
    pub shielding_done_std: f64,
    pub shield_absorbed_done_mean: f64,
    pub shield_absorbed_done_std: f64,
    pub shield_absorbed_taken_mean: f64,
    pub shield_absorbed_taken_std: f64,
    pub healing_done_mean: f64,
    pub healing_done_std: f64,
    pub kills_mean: f64,
    pub kills_std: f64,
    pub casts_mean: f64,
    pub casts_std: f64,
    pub cast_rate: f64,
    pub first_cast_mean_sec: Option<f64>,
}

impl UnitTelemetryStats {
    fn zero(m: &ReplayUnitMeta) -> Self {
        Self {
            unit_id: m.unit_id,
            team: m.team.clone(),
            champion_id: m.champion_id.clone(),
            star: m.star,
            survival_rate: 0.0,
            remaining_hp_mean: 0.0,
            remaining_hp_std: 0.0,
            phy_dmg_mean: 0.0,
            phy_dmg_std: 0.0,
            mag_dmg_mean: 0.0,
            mag_dmg_std: 0.0,
            true_dmg_mean: 0.0,
            true_dmg_std: 0.0,
            total_dmg_mean: 0.0,
            total_dmg_std: 0.0,
            damage_blocked_mean: 0.0,
            damage_blocked_std: 0.0,
            damage_taken_mean: 0.0,
            damage_taken_std: 0.0,
            shielding_done_mean: 0.0,
            shielding_done_std: 0.0,
            shield_absorbed_done_mean: 0.0,
            shield_absorbed_done_std: 0.0,
            shield_absorbed_taken_mean: 0.0,
            shield_absorbed_taken_std: 0.0,
            healing_done_mean: 0.0,
            healing_done_std: 0.0,
            kills_mean: 0.0,
            kills_std: 0.0,
            casts_mean: 0.0,
            casts_std: 0.0,
            cast_rate: 0.0,
            first_cast_mean_sec: None,
        }
    }

    fn from_accum(m: &ReplayUnitMeta, a: &UnitTelemetryAccum, inv_n: f64) -> Self {
        let (remaining_hp_mean, remaining_hp_std) = a.remaining_hp.finish();
        let (phy_dmg_mean, phy_dmg_std) = a.phy_dmg.finish();
        let (mag_dmg_mean, mag_dmg_std) = a.mag_dmg.finish();
        let (true_dmg_mean, true_dmg_std) = a.true_dmg.finish();
        let (total_dmg_mean, total_dmg_std) = a.total_dmg.finish();
        let (damage_blocked_mean, damage_blocked_std) = a.damage_blocked.finish();
        let (damage_taken_mean, damage_taken_std) = a.damage_taken.finish();
        let (shielding_done_mean, shielding_done_std) = a.shielding_done.finish();
        let (shield_absorbed_done_mean, shield_absorbed_done_std) = a.shield_absorbed_done.finish();
        let (shield_absorbed_taken_mean, shield_absorbed_taken_std) =
            a.shield_absorbed_taken.finish();
        let (healing_done_mean, healing_done_std) = a.healing_done.finish();
        let (kills_mean, kills_std) = a.kills.finish();
        let (casts_mean, casts_std) = a.casts.finish();
        let cast_rate = (a.first_cast_sec.count as f64) * inv_n;
        let first_cast_mean_sec = if a.first_cast_sec.count > 0 {
            Some(a.first_cast_sec.mean)
        } else {
            None
        };
        Self {
            unit_id: m.unit_id,
            team: m.team.clone(),
            champion_id: m.champion_id.clone(),
            star: m.star,
            survival_rate: (a.survived_count as f64) * inv_n,
            remaining_hp_mean,
            remaining_hp_std,
            phy_dmg_mean,
            phy_dmg_std,
            mag_dmg_mean,
            mag_dmg_std,
            true_dmg_mean,
            true_dmg_std,
            total_dmg_mean,
            total_dmg_std,
            damage_blocked_mean,
            damage_blocked_std,
            damage_taken_mean,
            damage_taken_std,
            shielding_done_mean,
            shielding_done_std,
            shield_absorbed_done_mean,
            shield_absorbed_done_std,
            shield_absorbed_taken_mean,
            shield_absorbed_taken_std,
            healing_done_mean,
            healing_done_std,
            kills_mean,
            kills_std,
            casts_mean,
            casts_std,
            cast_rate,
            first_cast_mean_sec,
        }
    }
}

/// Aggregated team-total combat telemetry (mean & population std across N runs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamTelemetryStats {
    pub phy_dmg_mean: f64,
    pub phy_dmg_std: f64,
    pub mag_dmg_mean: f64,
    pub mag_dmg_std: f64,
    pub true_dmg_mean: f64,
    pub true_dmg_std: f64,
    pub total_dmg_mean: f64,
    pub total_dmg_std: f64,
    pub damage_blocked_mean: f64,
    pub damage_blocked_std: f64,
    pub damage_taken_mean: f64,
    pub damage_taken_std: f64,
    pub shielding_done_mean: f64,
    pub shielding_done_std: f64,
    pub shield_absorbed_done_mean: f64,
    pub shield_absorbed_done_std: f64,
    pub shield_absorbed_taken_mean: f64,
    pub shield_absorbed_taken_std: f64,
    pub healing_done_mean: f64,
    pub healing_done_std: f64,
    pub kills_mean: f64,
    pub kills_std: f64,
    pub casts_mean: f64,
    pub casts_std: f64,
}

impl TeamTelemetryStats {
    const fn zero() -> Self {
        Self {
            phy_dmg_mean: 0.0,
            phy_dmg_std: 0.0,
            mag_dmg_mean: 0.0,
            mag_dmg_std: 0.0,
            true_dmg_mean: 0.0,
            true_dmg_std: 0.0,
            total_dmg_mean: 0.0,
            total_dmg_std: 0.0,
            damage_blocked_mean: 0.0,
            damage_blocked_std: 0.0,
            damage_taken_mean: 0.0,
            damage_taken_std: 0.0,
            shielding_done_mean: 0.0,
            shielding_done_std: 0.0,
            shield_absorbed_done_mean: 0.0,
            shield_absorbed_done_std: 0.0,
            shield_absorbed_taken_mean: 0.0,
            shield_absorbed_taken_std: 0.0,
            healing_done_mean: 0.0,
            healing_done_std: 0.0,
            kills_mean: 0.0,
            kills_std: 0.0,
            casts_mean: 0.0,
            casts_std: 0.0,
        }
    }

    fn from_accum(a: &TeamTelemetryAccum) -> Self {
        let (phy_dmg_mean, phy_dmg_std) = a.phy_dmg.finish();
        let (mag_dmg_mean, mag_dmg_std) = a.mag_dmg.finish();
        let (true_dmg_mean, true_dmg_std) = a.true_dmg.finish();
        let (total_dmg_mean, total_dmg_std) = a.total_dmg.finish();
        let (damage_blocked_mean, damage_blocked_std) = a.damage_blocked.finish();
        let (damage_taken_mean, damage_taken_std) = a.damage_taken.finish();
        let (shielding_done_mean, shielding_done_std) = a.shielding_done.finish();
        let (shield_absorbed_done_mean, shield_absorbed_done_std) = a.shield_absorbed_done.finish();
        let (shield_absorbed_taken_mean, shield_absorbed_taken_std) =
            a.shield_absorbed_taken.finish();
        let (healing_done_mean, healing_done_std) = a.healing_done.finish();
        let (kills_mean, kills_std) = a.kills.finish();
        let (casts_mean, casts_std) = a.casts.finish();
        Self {
            phy_dmg_mean,
            phy_dmg_std,
            mag_dmg_mean,
            mag_dmg_std,
            true_dmg_mean,
            true_dmg_std,
            total_dmg_mean,
            total_dmg_std,
            damage_blocked_mean,
            damage_blocked_std,
            damage_taken_mean,
            damage_taken_std,
            shielding_done_mean,
            shielding_done_std,
            shield_absorbed_done_mean,
            shield_absorbed_done_std,
            shield_absorbed_taken_mean,
            shield_absorbed_taken_std,
            healing_done_mean,
            healing_done_std,
            kills_mean,
            kills_std,
            casts_mean,
            casts_std,
        }
    }
}

/// Full G5 distribution summary plus optional Rayon-aggregated per-unit and team telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TelemetryDistributionSummary {
    pub g5: G5DistributionSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit_telemetry: Option<Vec<UnitTelemetryStats>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_telemetry: Option<[TeamTelemetryStats; 2]>,
}
