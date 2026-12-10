//! Zero-allocation Rayon parallel Common Random Numbers (CRN) combat evaluator.
//!
//! Uses persistent thread-local `Box<CombatSnapshot>` scratch buffers, in-place snapshot reset,
//! bit-exact Blue unit tile relocation (sharing compiled matchups across positioning variants),
//! exact stage player damage from `macro_rules.stage_player_damage`, and deterministic integer
//! reduction invariant to thread scheduling.

use crate::candidates::CandidatePlan;
use crate::error::SearchError;
use crate::types::OpponentCandidate;
use rayon::prelude::*;
use std::cell::RefCell;
use tft_board::TileId;
use tft_compiler::{CompiledMatchup, SeasonCompiler};
use tft_schema::{MatchupFile, SeasonDataPack, SimConfigOverrides, TeamSetup};
use tft_sim_core::stats::recompute_dirty_units;
use tft_sim_core::{
    run_combat, CombatSnapshot, CombatWinner, FixedVec, PreShieldInterceptorKind, SimConfig,
    SimError, StackingPolicy, TriggerAction, UnitId, UnitState,
};

thread_local! {
    /// Persistent per-worker-thread scratch snapshot so the CRN evaluation hot loop performs
    /// ZERO heap allocations per combat.
    static SCRATCH_SNAPSHOT: RefCell<Option<Box<CombatSnapshot>>> = const { RefCell::new(None) };
}

/// Executes `f` with exclusive access to the calling worker thread's scratch `CombatSnapshot`.
#[inline]
fn with_scratch_snapshot<R>(f: impl FnOnce(&mut CombatSnapshot) -> R) -> R {
    SCRATCH_SNAPSHOT.with(|cell| {
        let mut guard = cell.borrow_mut();
        let snap = guard.get_or_insert_with(|| Box::new(CombatSnapshot::new(0)));
        f(snap)
    })
}

/// Computes the exact Common Random Numbers (CRN) seed for `(opponent_idx, seed_idx)`.
///
/// Every candidate evaluated against opponent `o` executes on the exact same seed sequence
/// `base_seed.wrapping_add(o * 10_000 + k)` for `k in 0..seeds_per_opponent`.
#[inline]
pub const fn crn_seed(base_seed: u64, opponent_idx: usize, seed_idx: usize) -> u64 {
    base_seed.wrapping_add(
        (opponent_idx as u64)
            .wrapping_mul(10_000)
            .wrapping_add(seed_idx as u64),
    )
}

/// Resolves the base stage tactician damage for `stage` from `macro_rules.stage_player_damage`.
pub fn stage_base_damage(pack: &SeasonDataPack, stage: u8) -> u32 {
    if stage <= 1 {
        return 0;
    }
    if let Some(macro_rules) = &pack.macro_rules {
        if !macro_rules.stage_player_damage.is_empty() {
            if let Some(&v) = macro_rules.stage_player_damage.get(&stage.to_string()) {
                return v as u32;
            }
            let mut best_plus: Option<(u8, u8)> = None;
            for (k, &v) in &macro_rules.stage_player_damage {
                if let Some(prefix) = k.strip_suffix('+') {
                    if let Ok(thresh) = prefix.parse::<u8>() {
                        if stage >= thresh && best_plus.is_none_or(|(bt, _)| thresh > bt) {
                            best_plus = Some((thresh, v));
                        }
                    }
                }
            }
            if let Some((_, v)) = best_plus {
                return v as u32;
            }
        }
    }
    match stage {
        0 | 1 => 0,
        2 => 2,
        3 => 5,
        4 => 8,
        5 => 10,
        6 => 12,
        _ => 15,
    }
}

/// Computes `(hp_delta, self_loss_hp)` for Blue from a combat outcome and stage base damage.
///
/// - Blue win: `+(stage_base_dmg + 2 * max(1, blue_survivors))`, `self_loss = 0`.
/// - Red win: `-(stage_base_dmg + 2 * max(1, red_survivors))`, `self_loss = self_dmg`.
/// - Draw: `-max(2, stage_base_dmg)`, `self_loss = max(2, stage_base_dmg)`.
#[inline]
pub const fn combat_hp_delta_and_loss(
    winner: CombatWinner,
    surviving_non_summon_count: [u8; 2],
    stage_base_dmg: u32,
) -> (i32, u32) {
    match winner {
        CombatWinner::Blue => {
            let surv = if surviving_non_summon_count[0] > 0 {
                surviving_non_summon_count[0] as u32
            } else {
                1
            };
            let dealt = stage_base_dmg + 2 * surv;
            (dealt as i32, 0)
        }
        CombatWinner::Red => {
            let surv = if surviving_non_summon_count[1] > 0 {
                surviving_non_summon_count[1] as u32
            } else {
                1
            };
            let loss = stage_base_dmg + 2 * surv;
            (-(loss as i32), loss)
        }
        CombatWinner::Draw => {
            let loss = if stage_base_dmg > 2 {
                stage_base_dmg
            } else {
                2
            };
            (-(loss as i32), loss)
        }
    }
}

#[inline]
fn copy_fixed_vec<T: Clone, const CAP: usize>(dst: &mut FixedVec<T, CAP>, src: &FixedVec<T, CAP>) {
    dst.clear();
    for item in src.as_slice() {
        let _ = dst.try_push(item.clone());
    }
}

/// Copies all fields of `src` into `dst` in-place, touching only initialized elements inside
/// `triggers` and `interceptors` so uninitialized `MaybeUninit` tail bytes are never touched.
#[inline]
fn reset_unit_in_place(dst: &mut UnitState, src: &UnitState) {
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

    dst.id = *id;
    dst.uid = *uid;
    dst.team = *team;
    dst.role = *role;
    dst.is_summon = *is_summon;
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
    dst.base = *base;
    dst.static_mods = *static_mods;
    dst.computed = *computed;
    dst.spell_program = *spell_program;
    dst.spell_cast_count = *spell_cast_count;
    dst.first_cast_time_sec = *first_cast_time_sec;
    dst.bleed_pool = *bleed_pool;
    dst.bleed_dps = *bleed_dps;
    dst.bleed_timer = *bleed_timer;
    dst.bleed_accum = *bleed_accum;
    dst.bleed_source = *bleed_source;
    dst.periodic_mana_accum = *periodic_mana_accum;
    dst.burn_tick_accum = *burn_tick_accum;
    copy_fixed_vec(&mut dst.triggers, triggers);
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
    dst.permanent_stacks_initial = *permanent_stacks_initial;
    dst.permanent_stacks_gained = *permanent_stacks_gained;
    dst.latent_power_mult = *latent_power_mult;
    dst.thief_gloves_mode = *thief_gloves_mode;
    dst.thief_rolls_needed = *thief_rolls_needed;
    dst.owner_level = *owner_level;
    dst.star = *star;
    dst.summon_template_id = *summon_template_id;
    dst.summoner_id = *summoner_id;
    dst.emp_timer = *emp_timer;
    dst.emp_attacks_left = *emp_attacks_left;
    dst.emp_extra_targets = *emp_extra_targets;
    dst.emp_aa_mult = *emp_aa_mult;
    dst.emp_damage_type = *emp_damage_type;
    dst.emp_bonus_formula = *emp_bonus_formula;
    dst.damage_output_mult = *damage_output_mult;
    dst.ricochet_count = *ricochet_count;
    dst.ricochet_dmg_ratio = *ricochet_dmg_ratio;
}

/// Resets `dst` in-place from `template` with `match_seed = seed` (zero heap allocation).
#[inline]
pub(crate) fn reset_snapshot_in_place(
    dst: &mut CombatSnapshot,
    template: &CombatSnapshot,
    seed: u64,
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

    let target_len = units.len();
    while dst.units.len() > target_len {
        let _ = dst.units.pop();
    }
    let common = dst.units.len();
    let src_units = units.as_slice();
    for (dst_u, src_u) in dst
        .units
        .as_mut_slice()
        .iter_mut()
        .zip(&src_units[..common])
    {
        reset_unit_in_place(dst_u, src_u);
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

/// Relocates Blue units `0..blue_tiles.len()` in-place on `snap` to `blue_tiles`, producing a
/// tick-0 `CombatSnapshot` bit-for-bit identical to compiling from scratch via `SeasonCompiler`.
#[inline]
pub(crate) fn relocate_blue_units_in_place(
    snap: &mut CombatSnapshot,
    blue_tiles: &[u8],
    has_dynamic_aura: bool,
    config: &SimConfig,
) {
    let blue_n = blue_tiles.len();
    // 1. Clear previous Blue occupancy bits & hitbox entries.
    for i in 0..blue_n {
        let old = snap.units[i].reserved_tile;
        snap.reserved_mask &= !old.bit();
        snap.hitbox_grid[old.index()] = None;
    }
    // 2. Write new Blue coordinates & occupancy bits.
    for (i, &raw_tile) in blue_tiles.iter().enumerate() {
        let tile = TileId(raw_tile);
        let u = &mut snap.units[i];
        u.reserved_tile = tile;
        u.hitbox_tile = tile;
        u.pos_xy = tile.center_xy();
        snap.reserved_mask |= tile.bit();
        snap.hitbox_grid[tile.index()] = Some(UnitId(i as u16));
    }
    // 3. Recompute tick-0 stats if any DynamicAura exists in `snapshot.buffs`.
    if has_dynamic_aura {
        for u in snap.units.as_mut_slice() {
            if u.alive {
                u.stats_dirty = true;
            }
        }
        recompute_dirty_units(snap, config);
        for u in snap.units.as_mut_slice() {
            if u.alive {
                u.current_hp = u.computed.max_hp;
            }
        }
    }
}

/// Checks whether a `CompiledMatchup` contains any Blue `DamageRedirect` interceptor whose
/// partner depends on compile-time `HEX_DIST` proximity (requiring full recompile per layout).
fn has_position_dependent_redirect(snapshot: &CombatSnapshot, blue_unit_count: usize) -> bool {
    for u in snapshot.units.as_slice().iter().take(blue_unit_count) {
        if u.interceptors
            .as_slice()
            .iter()
            .any(|ic| matches!(ic.kind, PreShieldInterceptorKind::DamageRedirect { .. }))
        {
            return true;
        }
        if u.triggers.as_slice().iter().any(|t| {
            matches!(
                t.action,
                TriggerAction::GrantPreShieldInterceptor { interceptor }
                    if matches!(interceptor.kind, PreShieldInterceptorKind::DamageRedirect { .. })
            )
        }) {
            return true;
        }
    }
    false
}

/// Pre-compiled `(item_config_idx, opponent_idx)` base matchup shared by all positioning variants
/// that have identical Blue items.
pub(crate) struct CompiledBase {
    pub matchup: CompiledMatchup,
    pub fast_config: SimConfig,
    pub has_dynamic_aura: bool,
    pub requires_full_compile: bool,
}

/// Exact integer accumulator for one `(candidate, opponent)` evaluation across CRN seeds.
///
/// Using pure integer summation eliminates floating-point addition order nondeterminism across
/// Rayon worker threads.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PairAccum {
    pub blue_wins: u32,
    pub draws: u32,
    pub red_wins: u32,
    pub lethal_count: u32,
    pub sum_hp_delta: i32,
    pub sum_loss_hp: u32,
    pub max_loss_hp: u32,
    pub combats_run: u32,
}

impl PairAccum {
    #[inline]
    pub fn record(&mut self, winner: CombatWinner, surv: [u8; 2], stage_base_dmg: u32, player_hp: u32) {
        match winner {
            CombatWinner::Blue => self.blue_wins += 1,
            CombatWinner::Draw => self.draws += 1,
            CombatWinner::Red => self.red_wins += 1,
        }
        let (hp_delta, loss_hp) = combat_hp_delta_and_loss(winner, surv, stage_base_dmg);
        self.sum_hp_delta += hp_delta;
        self.sum_loss_hp += loss_hp;
        if loss_hp > self.max_loss_hp {
            self.max_loss_hp = loss_hp;
        }
        if loss_hp >= player_hp {
            self.lethal_count += 1;
        }
        self.combats_run += 1;
    }

    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        self.blue_wins += other.blue_wins;
        self.draws += other.draws;
        self.red_wins += other.red_wins;
        self.lethal_count += other.lethal_count;
        self.sum_hp_delta += other.sum_hp_delta;
        self.sum_loss_hp += other.sum_loss_hp;
        if other.max_loss_hp > self.max_loss_hp {
            self.max_loss_hp = other.max_loss_hp;
        }
        self.combats_run += other.combats_run;
    }
}

/// Compiles every `(item_config_idx, opponent_idx)` base pair in parallel via Rayon.
pub(crate) fn compile_bases_parallel(
    compiler: &SeasonCompiler,
    item_configs: &[TeamSetup],
    opponents: &[OpponentCandidate],
    stage: u8,
    base_seed: u64,
    sim_config_overrides: Option<&SimConfigOverrides>,
) -> Result<Vec<CompiledBase>, SearchError> {
    let num_opps = opponents.len();
    let total = item_configs.len() * num_opps;
    let patch = compiler.pack().manifest.patch.clone();

    let results: Vec<Result<CompiledBase, SearchError>> = (0..total)
        .into_par_iter()
        .map(|flat_idx| {
            let item_idx = flat_idx / num_opps;
            let opp_idx = flat_idx % num_opps;
            let matchup_file = MatchupFile {
                schema_version: 1,
                name: None,
                description: None,
                patch: patch.clone(),
                seed: crn_seed(base_seed, opp_idx, 0),
                stage,
                sim_config_overrides: sim_config_overrides.cloned(),
                match_trait_grants: std::collections::BTreeMap::new(),
                blue: item_configs[item_idx].clone(),
                red: opponents[opp_idx].team.clone(),
            };
            let compiled = compiler.compile_matchup(&matchup_file)?;
            let mut fast_config = compiled.config.clone();
            fast_config.trace_mode = false;
            compiled.snapshot.validate(&fast_config)?;

            let blue_n = item_configs[item_idx].units.len();
            let has_dynamic_aura = compiled
                .snapshot
                .buffs
                .as_slice()
                .iter()
                .any(|b| matches!(b.policy, StackingPolicy::DynamicAura { .. }));
            let requires_full_compile =
                has_position_dependent_redirect(&compiled.snapshot, blue_n);

            Ok(CompiledBase {
                matchup: compiled,
                fast_config,
                has_dynamic_aura,
                requires_full_compile,
            })
        })
        .collect();

    results.into_iter().collect()
}

/// Evaluates a slice of candidates across all opponents and all CRN seeds in parallel via Rayon.
///
/// Returns a flat `Vec<PairAccum>` of length `candidates_chunk.len() * opponents.len()` in
/// row-major `(local_cand_idx * num_opps + opp_idx)` order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_candidate_chunk(
    compiler: &SeasonCompiler,
    bases: &[CompiledBase],
    candidates_chunk: &[CandidatePlan],
    opponents: &[OpponentCandidate],
    stage: u8,
    stage_base_dmg: u32,
    player_hp: u32,
    seeds_per_opponent: usize,
    base_seed: u64,
    sim_config_overrides: Option<&SimConfigOverrides>,
) -> Result<Vec<PairAccum>, SearchError> {
    let chunk_len = candidates_chunk.len();
    let num_opps = opponents.len();
    if chunk_len == 0 || num_opps == 0 || seeds_per_opponent == 0 {
        return Ok(vec![PairAccum::default(); chunk_len * num_opps]);
    }

    // Choose fine seed block size (~4-8 seeds/task) so all hardware threads stay saturated with
    // minimal tail-straggler wait at the end of a parallel batch.
    let total_pairs = chunk_len * num_opps;
    let threads = rayon::current_num_threads().max(1);
    let desired_tasks = threads * 16;
    let blocks_per_pair = if total_pairs >= desired_tasks {
        4.min(seeds_per_opponent)
    } else {
        desired_tasks.div_ceil(total_pairs).min(seeds_per_opponent)
    };
    let seeds_per_block = seeds_per_opponent.div_ceil(blocks_per_pair).max(1);
    let actual_blocks = seeds_per_opponent.div_ceil(seeds_per_block);

    let total_tasks = total_pairs * actual_blocks;
    let patch = compiler.pack().manifest.patch.as_str();

    let block_results: Vec<Result<PairAccum, SearchError>> = (0..total_tasks)
        .into_par_iter()
        .map(|task_idx| {
            let pair_idx = task_idx / actual_blocks;
            let block_idx = task_idx % actual_blocks;
            let local_c = pair_idx / num_opps;
            let opp_idx = pair_idx % num_opps;

            let k_start = block_idx * seeds_per_block;
            let k_end = (k_start + seeds_per_block).min(seeds_per_opponent);
            let cand = &candidates_chunk[local_c];
            let base = &bases[cand.item_config_idx * num_opps + opp_idx];

            let mut acc = PairAccum::default();

            if !base.requires_full_compile {
                let template = &base.matchup.snapshot;
                let registry = &base.matchup.registry;
                let fast_cfg = &base.fast_config;
                let has_aura = base.has_dynamic_aura;
                let blue_tiles = cand.blue_tiles.as_slice();

                with_scratch_snapshot(|snap| -> Result<(), SimError> {
                    for k in k_start..k_end {
                        let seed = crn_seed(base_seed, opp_idx, k);
                        reset_snapshot_in_place(snap, template, seed);
                        relocate_blue_units_in_place(snap, blue_tiles, has_aura, fast_cfg);
                        let outcome = run_combat(snap, registry, fast_cfg, None)?;
                        acc.record(
                            outcome.winner,
                            outcome.surviving_non_summon_count,
                            stage_base_dmg,
                            player_hp,
                        );
                    }
                    Ok(())
                })?;
            } else {
                // Rare fallback for position-dependent `DamageRedirect` interceptors: bit-exact compile.
                let matchup_file = MatchupFile {
                    schema_version: 1,
                    name: None,
                    description: None,
                    patch: patch.to_string(),
                    seed: crn_seed(base_seed, opp_idx, k_start),
                    stage,
                    sim_config_overrides: sim_config_overrides.cloned(),
                    match_trait_grants: std::collections::BTreeMap::new(),
                    blue: cand.team.clone(),
                    red: opponents[opp_idx].team.clone(),
                };
                let compiled = compiler.compile_matchup(&matchup_file)?;
                let mut fast_cfg = compiled.config.clone();
                fast_cfg.trace_mode = false;
                with_scratch_snapshot(|snap| -> Result<(), SimError> {
                    for k in k_start..k_end {
                        let seed = crn_seed(base_seed, opp_idx, k);
                        reset_snapshot_in_place(snap, &compiled.snapshot, seed);
                        let outcome = run_combat(snap, &compiled.registry, &fast_cfg, None)?;
                        acc.record(
                            outcome.winner,
                            outcome.surviving_non_summon_count,
                            stage_base_dmg,
                            player_hp,
                        );
                    }
                    Ok(())
                })?;
            }

            Ok(acc)
        })
        .collect();

    // Deterministic index-order reduction into `(local_c * num_opps + opp_idx)`.
    let mut pair_totals = vec![PairAccum::default(); total_pairs];
    for (task_idx, res) in block_results.into_iter().enumerate() {
        let acc = res?;
        let pair_idx = task_idx / actual_blocks;
        pair_totals[pair_idx].merge_from(&acc);
    }

    Ok(pair_totals)
}
