//! 6-phase deterministic combat simulation tick loop, full combat runner, and bit-level hashing.

use crate::causal::{
    drain_causal_queue_with_registry, CausalEvent, CausalEventKind, CombatTrace, MAX_CAUSAL_QUEUE,
};
use crate::combat_math::{apply_heal_with_config, flush_banked_mana, grant_active_mana, roll_crit};
use crate::config::{BudgetKind, ManaOnAttackTiming, RangeMetric, SimConfig, SimError};
use crate::fixed_vec::FixedVec;
use crate::rng::{rand_f32_01, rand_u64, RngChannel};
use crate::state::{
    AaPhase, AbilityExecution, AbilityRegistry, CombatSnapshot, DashState, HitSnapshot, MoveState,
    Projectile, UnitState, Zone,
};
use crate::stats::{recompute_dirty_units, recompute_unit_stats};
use crate::types::{
    AbilityProgram, AbilityStep, BuffKind, CcInterruptPolicy, CombatOutcomeSummary, CombatWinner,
    DamageFormula, DamageSourceTag, DamageType, EffectId, MultiTargetMode, Role, StackingPolicy,
    TargetSelector, Team, TriggerEventKind, TriggerId, UnitId, UnitPostCombatDelta,
    UntargetableState, MAX_UNITS,
};
use tft_board::{
    bfs_next_step, dist_xy, lerp_xy, point_to_segment_dist_sq, range_mask_euclidean,
    range_mask_hex, tile_behind_target, TileId, BOARD_TILES, HEX_DIST, NEIGHBORS,
};

/// Clears `uid` from `snapshot.hitbox_grid[tile]`, restoring another living unit if one shares `tile`.
pub(crate) fn clear_hitbox_slot(snapshot: &mut CombatSnapshot, tile: TileId, uid: UnitId) {
    let idx = tile.index();
    if idx >= snapshot.hitbox_grid.len() || snapshot.hitbox_grid[idx] != Some(uid) {
        return;
    }
    let replacement = snapshot
        .units
        .as_slice()
        .iter()
        .find(|u| u.id != uid && u.alive && !u.pending_death && u.hitbox_tile == tile)
        .map(|u| u.id);
    snapshot.hitbox_grid[idx] = replacement;
}

/// Synchronizes `hitbox_tile`, `hitbox_grid`, and `pos_xy` onto `to_tile` when a dash completes or is aborted.
pub(crate) fn finalize_dash_landing(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    to_tile: TileId,
    to_xy: (f32, f32),
) {
    let Some(old_hitbox) = snapshot.unit(caster_id).map(|u| u.hitbox_tile) else {
        return;
    };
    if old_hitbox != to_tile {
        clear_hitbox_slot(snapshot, old_hitbox, caster_id);
        snapshot.units[caster_id.index()].hitbox_tile = to_tile;
        snapshot.hitbox_grid[to_tile.index()] = Some(caster_id);
        if snapshot
            .buffs
            .iter()
            .any(|b| matches!(b.policy, StackingPolicy::DynamicAura { .. }))
        {
            for u in snapshot.units.as_mut_slice() {
                if u.alive {
                    u.stats_dirty = true;
                }
            }
        }
    }
    snapshot.units[caster_id.index()].pos_xy = to_xy;
}

#[inline]
fn is_valid_attack_target(attacker: &UnitState, candidate: &UnitState) -> bool {
    candidate.alive
        && !candidate.pending_death
        && candidate.team != attacker.team
        && candidate.untargetable == UntargetableState::Targetable
}

#[inline]
fn is_in_range(attacker: &UnitState, target: &UnitState, config: &SimConfig) -> bool {
    let mask = match config.range_metric {
        RangeMetric::EuclideanCircle => {
            range_mask_euclidean(attacker.hitbox_tile, attacker.base.range_hex)
        }
        RangeMetric::HexSteps => range_mask_hex(attacker.hitbox_tile, attacker.base.range_hex),
    };
    (mask & target.hitbox_tile.bit()) != 0
}

fn select_best_target(
    snapshot: &mut CombatSnapshot,
    attacker_id: UnitId,
    in_range_only: bool,
    config: &SimConfig,
) -> Option<UnitId> {
    let (atk_team, atk_tile, atk_range, atk_uid) = {
        let a = snapshot.unit(attacker_id)?;
        (a.team, a.hitbox_tile, a.base.range_hex, a.uid)
    };
    let range_mask = if in_range_only {
        match config.range_metric {
            RangeMetric::EuclideanCircle => range_mask_euclidean(atk_tile, atk_range),
            RangeMetric::HexSteps => range_mask_hex(atk_tile, atk_range),
        }
    } else {
        u64::MAX
    };
    let mut best_dist = u8::MAX;
    let mut best_prio = 0u8;
    let mut tied: FixedVec<UnitId, MAX_UNITS> = FixedVec::new();

    for cand in snapshot.units.as_slice() {
        if !cand.alive
            || cand.pending_death
            || cand.team == atk_team
            || cand.untargetable != UntargetableState::Targetable
        {
            continue;
        }
        if in_range_only && (range_mask & cand.hitbox_tile.bit()) == 0 {
            continue;
        }
        let dist = HEX_DIST[atk_tile.index()][cand.hitbox_tile.index()];
        let prio = cand.role.target_priority();

        if dist < best_dist || (dist == best_dist && prio > best_prio) {
            best_dist = dist;
            best_prio = prio;
            tied.clear();
            let _ = tied.try_push(cand.id);
        } else if dist == best_dist && prio == best_prio {
            let _ = tied.try_push(cand.id);
        }
    }

    if tied.is_empty() {
        return None;
    }
    if tied.len() == 1 {
        return Some(tied[0]);
    }
    let counter = snapshot.units[attacker_id.index()].target_counter;
    snapshot.units[attacker_id.index()].target_counter = counter.wrapping_add(1);
    let r = rand_u64(snapshot.match_seed, RngChannel::Target, atk_uid, counter);
    Some(tied[(r as usize) % tied.len()])
}

fn resolve_ability_target(
    snapshot: &CombatSnapshot,
    exec: &AbilityExecution,
    selector: TargetSelector,
) -> Option<UnitId> {
    let caster = snapshot.unit(exec.caster)?;
    match selector {
        TargetSelector::SelfUnit => Some(exec.caster),
        TargetSelector::CurrentTarget => caster.target.filter(|&tid| {
            snapshot.unit(tid).is_some_and(|t| {
                t.alive
                    && !t.pending_death
                    && (tid == exec.caster || t.untargetable != UntargetableState::UntargetableAll)
            })
        }),
        TargetSelector::UnitReg(r) => exec
            .unit_regs
            .get(r as usize)
            .copied()
            .flatten()
            .filter(|&tid| {
                snapshot.unit(tid).is_some_and(|t| {
                    t.alive
                        && !t.pending_death
                        && (tid == exec.caster
                            || t.untargetable != UntargetableState::UntargetableAll)
                })
            }),
        TargetSelector::NearestEnemy => {
            let mut best: Option<(u8, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != caster.team
                    && u.untargetable != UntargetableState::UntargetableAll
                {
                    let d = HEX_DIST[caster.hitbox_tile.index()][u.hitbox_tile.index()];
                    if best.is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid)) {
                        best = Some((d, u.id));
                    }
                }
            }
            best.map(|(_, id)| id)
        }
        TargetSelector::FarthestEnemy => {
            let mut best: Option<(u8, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != caster.team
                    && u.untargetable != UntargetableState::UntargetableAll
                {
                    let d = HEX_DIST[caster.hitbox_tile.index()][u.hitbox_tile.index()];
                    if best.is_none_or(|(bd, bid)| d > bd || (d == bd && u.id < bid)) {
                        best = Some((d, u.id));
                    }
                }
            }
            best.map(|(_, id)| id)
        }
        TargetSelector::LowestHpEnemy => {
            let mut best: Option<(f32, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != caster.team
                    && u.untargetable != UntargetableState::UntargetableAll
                    && best.is_none_or(|(bhp, bid)| {
                        u.current_hp < bhp || (u.current_hp == bhp && u.id < bid)
                    })
                {
                    best = Some((u.current_hp, u.id));
                }
            }
            best.map(|(_, id)| id)
        }
        TargetSelector::LowestHpAlly => {
            let mut best: Option<(f32, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive && !u.pending_death && u.team == caster.team {
                    let ratio = u.current_hp / u.computed.max_hp.max(1e-6);
                    if best.is_none_or(|(br, bid)| ratio < br || (ratio == br && u.id < bid)) {
                        best = Some((ratio, u.id));
                    }
                }
            }
            best.map(|(_, id)| id)
        }
    }
}

#[inline]
fn eval_formula(caster: &UnitState, target: Option<&UnitState>, formula: DamageFormula) -> f32 {
    let target_hp = target.map_or(0.0, |t| t.computed.max_hp);
    let mut val = formula.flat
        + caster.computed.ad * formula.ad_ratio
        + (caster.computed.ap / 100.0) * formula.ap_ratio
        + target_hp * formula.target_max_hp_ratio
        + caster.computed.max_hp * formula.caster_max_hp_ratio;
    if formula.target_missing_hp_ratio != 0.0 {
        let missing = target.map_or(0.0, |t| (t.computed.max_hp - t.current_hp).max(0.0));
        val += missing * formula.target_missing_hp_ratio;
    }
    if formula.armor_ratio != 0.0 {
        val += caster.computed.armor * formula.armor_ratio;
    }
    if formula.mr_ratio != 0.0 {
        val += caster.computed.mr * formula.mr_ratio;
    }
    if formula.ad_as_ratio != 0.0 {
        val += caster.computed.ad * caster.computed.attack_speed * formula.ad_as_ratio;
    }
    val
}

#[inline]
fn sample_standard_normal(seed: u64, key: u64) -> f32 {
    let u1 = rand_f32_01(seed, RngChannel::Effect, key, 0).clamp(1e-6, 1.0 - 1e-6);
    let u2 = rand_f32_01(seed, RngChannel::Effect, key, 1);
    (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
}

#[inline]
fn spell_requires_target_in_range(program: &AbilityProgram) -> bool {
    for step in program.steps.as_slice() {
        let uses_current_target = match *step {
            AbilityStep::DealDamage { target, .. }
            | AbilityStep::SpawnProjectile { target, .. }
            | AbilityStep::SpawnZone { target, .. }
            | AbilityStep::DashBehindTarget { target, .. }
            | AbilityStep::KnockbackTarget { target, .. }
            | AbilityStep::SelectTarget {
                selector: target, ..
            } => target == TargetSelector::CurrentTarget,
            AbilityStep::DealDamageMulti { mode, anchor, .. } => {
                mode == MultiTargetMode::NearestEnemiesToTarget
                    && anchor == TargetSelector::CurrentTarget
            }
            _ => false,
        };
        if uses_current_target {
            return true;
        }
    }
    false
}

/// Official TFT Level 1..=10+ Thief's Gloves item-tier roll weights `[Tier 1, Tier 2, Tier 3, Tier 4]`.
const TG_LEVEL_WEIGHTS: [[u32; 4]; 10] = [
    [55, 35, 10, 0],
    [55, 35, 10, 0],
    [55, 35, 10, 0],
    [35, 45, 20, 0],
    [20, 45, 30, 5],
    [10, 40, 40, 10],
    [5, 30, 45, 20],
    [0, 20, 50, 30],
    [0, 10, 45, 45],
    [0, 10, 45, 45],
];

#[inline]
fn role_bit(role: Role) -> u8 {
    match role {
        Role::Tank => 1 << 0,
        Role::Fighter => 1 << 1,
        Role::Assassin => 1 << 2,
        Role::Marksman => 1 << 3,
        Role::Caster => 1 << 4,
        Role::Specialist => 1 << 5,
    }
}

/// Deterministically rolls temporary combat-start items for units wearing Thief's Gloves (`thief_gloves_mode != 0`).
///
/// Uses unit-addressed `RngChannel::Effect` (`u.uid ^ 0x5447_4C56_524F_4C4C`) so CRN positioning searches
/// preserve identical rolled items across candidate placements for any given `match_seed`.
fn roll_dynamic_thiefs_gloves(snapshot: &mut CombatSnapshot, registry: &AbilityRegistry) {
    if registry.thief_pool.is_empty() {
        return;
    }
    let pool = registry.thief_pool.as_slice();
    let match_seed = snapshot.match_seed;

    for u_idx in 0..snapshot.units.len() {
        let (alive, mode, rolls_needed, lvl, role, uid) = {
            let u = &snapshot.units[u_idx];
            (
                u.alive,
                u.thief_gloves_mode,
                u.thief_rolls_needed,
                u.owner_level,
                u.role,
                u.uid,
            )
        };
        if !alive || mode == 0 || rolls_needed == 0 {
            continue;
        }

        let want_radiant = mode == 2;
        let required_role_mask = match mode {
            3 => role_bit(role),
            4 => role_bit(Role::Tank),
            _ => 0,
        };
        let lvl_weights = TG_LEVEL_WEIGHTS[lvl.clamp(1, 10) as usize - 1];

        let mut picked_first_unique: Option<usize> = None;
        for slot in 0..(rolls_needed.min(2) as u64) {
            let mut total_w: u64 = 0;
            for (p_idx, entry) in pool.iter().enumerate() {
                if entry.is_radiant != want_radiant {
                    continue;
                }
                if required_role_mask != 0 && (entry.role_mask & required_role_mask) == 0 {
                    continue;
                }
                if picked_first_unique == Some(p_idx) && entry.is_unique {
                    continue;
                }
                let w = if want_radiant {
                    10u32
                } else {
                    lvl_weights[(entry.tier.clamp(1, 4) - 1) as usize]
                };
                total_w += w as u64;
            }

            // Fallback without role filter if Lucky Gloves role filter happened to empty out.
            let use_role_filter = total_w > 0;
            if !use_role_filter {
                for (p_idx, entry) in pool.iter().enumerate() {
                    if entry.is_radiant != want_radiant {
                        continue;
                    }
                    if picked_first_unique == Some(p_idx) && entry.is_unique {
                        continue;
                    }
                    let w = if want_radiant {
                        10u32
                    } else {
                        lvl_weights[(entry.tier.clamp(1, 4) - 1) as usize].max(1)
                    };
                    total_w += w as u64;
                }
            }
            if total_w == 0 {
                break;
            }

            let r = rand_u64(
                match_seed,
                RngChannel::Effect,
                uid ^ 0x5447_4C56_524F_4C4C,
                slot,
            ) % total_w;
            let mut acc: u64 = 0;
            let mut chosen_idx: Option<usize> = None;
            for (p_idx, entry) in pool.iter().enumerate() {
                if entry.is_radiant != want_radiant {
                    continue;
                }
                if use_role_filter
                    && required_role_mask != 0
                    && (entry.role_mask & required_role_mask) == 0
                {
                    continue;
                }
                if picked_first_unique == Some(p_idx) && entry.is_unique {
                    continue;
                }
                let w = if want_radiant {
                    10u32
                } else if use_role_filter {
                    lvl_weights[(entry.tier.clamp(1, 4) - 1) as usize]
                } else {
                    lvl_weights[(entry.tier.clamp(1, 4) - 1) as usize].max(1)
                } as u64;
                if w == 0 {
                    continue;
                }
                if r < acc + w {
                    chosen_idx = Some(p_idx);
                    break;
                }
                acc += w;
            }

            if let Some(p_idx) = chosen_idx {
                let entry = &pool[p_idx];
                if entry.is_unique {
                    picked_first_unique = Some(p_idx);
                }
                let u = &mut snapshot.units[u_idx];
                for &m in entry.modifiers.as_slice() {
                    u.static_mods.add_modifier(m);
                }
                for &trig in entry.triggers.as_slice() {
                    let mut inst = trig;
                    inst.id = TriggerId(1000u16.saturating_add(u.triggers.len() as u16));
                    let _ = u.push_trigger(inst);
                }
                for &inter in entry.interceptors.as_slice() {
                    let _ = u.interceptors.try_push(inter);
                }
                u.stats_dirty = true;
            }
        }
    }
}

/// Spawns (or refreshes/heals when capped by `max_alive`) dynamic mid-combat summon units from `registry.summon_templates`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_summon_units(
    snapshot: &mut CombatSnapshot,
    registry: &AbilityRegistry,
    config: &SimConfig,
    summoner_id: UnitId,
    template_id: u16,
    count: u8,
    max_alive: u8,
    near_target: bool,
    hp_ap_scale: f32,
    ad_ap_scale: f32,
) -> Result<(), SimError> {
    if count == 0 {
        return Ok(());
    }
    let Some(tmpl) = registry.summon_templates.get(template_id as usize) else {
        return Ok(());
    };
    let Some((s_team, s_star, s_ap, s_tile, s_target, s_uid, s_latent)) =
        snapshot.unit(summoner_id).and_then(|s| {
            if !s.alive {
                None
            } else {
                Some((
                    s.team,
                    s.star.clamp(1, 4),
                    s.computed.ap,
                    s.hitbox_tile,
                    s.target,
                    s.uid,
                    s.latent_power_mult,
                ))
            }
        })
    else {
        return Ok(());
    };

    let mut existing_ids: FixedVec<UnitId, MAX_UNITS> = FixedVec::new();
    for u in snapshot.units.as_slice() {
        if u.alive
            && !u.pending_death
            && u.is_summon
            && u.team == s_team
            && u.summon_template_id == template_id
            && u.summoner_id == Some(summoner_id)
        {
            let _ = existing_ids.try_push(u.id);
        }
    }

    if max_alive > 0 && existing_ids.len() >= max_alive as usize {
        for &eid in existing_ids.as_slice() {
            let heal_amt = snapshot
                .unit(eid)
                .map_or(0.0, |u| u.computed.max_hp * 0.25);
            if heal_amt > 0.0 {
                let _ = apply_heal_with_config(snapshot, summoner_id, eid, heal_amt, config);
            }
        }
        return Ok(());
    }

    let to_spawn = if max_alive > 0 {
        (max_alive as usize - existing_ids.len()).min(count as usize)
    } else {
        count as usize
    };

    let anchor_tile = if near_target {
        s_target
            .and_then(|tid| snapshot.unit(tid))
            .filter(|t| t.alive && !t.pending_death)
            .map(|t| t.hitbox_tile)
            .or_else(|| {
                let mut best: Option<(u8, TileId)> = None;
                for u in snapshot.units.as_slice() {
                    if u.alive
                        && !u.pending_death
                        && u.team != s_team
                        && u.untargetable != UntargetableState::UntargetableAll
                    {
                        let d = HEX_DIST[s_tile.index()][u.hitbox_tile.index()];
                        if best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, u.hitbox_tile));
                        }
                    }
                }
                best.map(|(_, t)| t)
            })
            .unwrap_or(s_tile)
    } else {
        s_tile
    };

    let star_idx = (s_star - 1) as usize;
    for _ in 0..to_spawn {
        if snapshot.units.is_full() {
            break;
        }
        let mut best_tile: Option<(u8, TileId)> = None;
        for raw in 0..(BOARD_TILES as u8) {
            let t = TileId(raw);
            if (snapshot.reserved_mask & t.bit()) == 0
                && snapshot.hitbox_grid[t.index()].is_none()
            {
                let d = HEX_DIST[anchor_tile.index()][t.index()];
                if best_tile.is_none_or(|(bd, bt)| d < bd || (d == bd && t < bt)) {
                    best_tile = Some((d, t));
                }
            }
        }
        let Some((_, dest_tile)) = best_tile else {
            break;
        };

        let mut base = tmpl.base_by_star[star_idx];
        if hp_ap_scale > 0.0 {
            base.max_hp = (base.max_hp + (s_ap / 100.0) * hp_ap_scale).max(1.0);
        }
        if ad_ap_scale > 0.0 {
            base.ad = (base.ad + (s_ap / 100.0) * ad_ap_scale).max(0.0);
        }

        let seq = snapshot.alloc_seq();
        let uid = s_uid
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tmpl.champion_uid_tag
            ^ ((seq as u64) << 8);
        let Ok(new_id) = snapshot.add_unit(uid, s_team, tmpl.role, dest_tile, base) else {
            break;
        };

        {
            let u = &mut snapshot.units[new_id.index()];
            u.is_summon = true;
            u.star = s_star;
            u.summon_template_id = template_id;
            u.summoner_id = Some(summoner_id);
            u.static_mods = tmpl.team_static_mods[s_team.index()];
            u.spell_program = tmpl.spell_by_star[star_idx];
            u.latent_power_mult = s_latent;
            for &trig in tmpl.passives.as_slice() {
                let _ = u.push_trigger(trig);
            }
            u.stats_dirty = true;
        }
        recompute_unit_stats(snapshot, new_id, config);
        snapshot.units[new_id.index()].current_hp = snapshot.units[new_id.index()].computed.max_hp;
        if snapshot
            .buffs
            .as_slice()
            .iter()
            .any(|b| matches!(b.policy, StackingPolicy::DynamicAura { .. }))
        {
            for u in snapshot.units.as_mut_slice() {
                if u.alive {
                    u.stats_dirty = true;
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn is_spell_range_satisfied(
    snapshot: &CombatSnapshot,
    unit_idx: usize,
    registry: &AbilityRegistry,
    config: &SimConfig,
) -> bool {
    if !config.require_target_in_range_for_spell {
        return true;
    }
    let u = &snapshot.units[unit_idx];
    let Some(prog_id) = u.spell_program else {
        return false;
    };
    let Some(prog) = registry.get_program(prog_id) else {
        return false;
    };
    if !spell_requires_target_in_range(prog) {
        return true;
    }
    u.target.is_some_and(|tid| {
        snapshot
            .unit(tid)
            .is_some_and(|t| is_valid_attack_target(u, t) && is_in_range(u, t, config))
    })
}

#[inline]
fn goal_mask_for_target(target_tile: TileId, range_hex: u8, config: &SimConfig) -> u64 {
    match config.range_metric {
        RangeMetric::EuclideanCircle => range_mask_euclidean(target_tile, range_hex),
        RangeMetric::HexSteps => range_mask_hex(target_tile, range_hex),
    }
}

fn find_move_step_for_unit(
    snapshot: &mut CombatSnapshot,
    unit_id: UnitId,
    config: &SimConfig,
) -> Option<TileId> {
    let (u_team, u_target, u_range, u_hitbox, u_reserved) = {
        let u = snapshot.unit(unit_id)?;
        (u.team, u.target, u.base.range_hex, u.hitbox_tile, u.reserved_tile)
    };

    if let Some(tid) = u_target {
        if let Some(target) = snapshot.unit(tid) {
            if target.alive
                && !target.pending_death
                && target.team != u_team
                && target.untargetable == UntargetableState::Targetable
            {
                let goal = goal_mask_for_target(target.hitbox_tile, u_range, config);
                if let Some((step_tile, _)) =
                    bfs_next_step(u_reserved, goal, snapshot.reserved_mask, Some(target.pos_xy))
                {
                    return Some(step_tile);
                }
            }
        }
    }

    // Surrounded / unreachable fallback: evaluate remaining valid enemies in increasing distance order.
    let mut cands: FixedVec<(u8, u8, UnitId), MAX_UNITS> = FixedVec::new();
    for cand in snapshot.units.as_slice() {
        if cand.alive
            && !cand.pending_death
            && cand.team != u_team
            && cand.untargetable == UntargetableState::Targetable
        {
            let d = HEX_DIST[u_hitbox.index()][cand.hitbox_tile.index()];
            let prio = cand.role.target_priority();
            let _ = cands.try_push((d, prio, cand.id));
        }
    }
    cands.as_mut_slice().sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    for &(_, _, alt_id) in cands.as_slice() {
        let alt = &snapshot.units[alt_id.index()];
        let goal = goal_mask_for_target(alt.hitbox_tile, u_range, config);
        if let Some((step_tile, _)) =
            bfs_next_step(u_reserved, goal, snapshot.reserved_mask, Some(alt.pos_xy))
        {
            snapshot.units[unit_id.index()].target = Some(alt_id);
            return Some(step_tile);
        }
    }
    None
}

fn execute_spell_step_stream(
    snapshot: &mut CombatSnapshot,
    registry: &AbilityRegistry,
    exec_idx: usize,
    root_queue: &mut FixedVec<CausalEvent, MAX_CAUSAL_QUEUE>,
    config: &SimConfig,
) -> Result<bool, SimError> {
    const MAX_SPELL_STEPS_PER_TICK: usize = 64;
    let mut steps_executed = 0usize;

    loop {
        let exec = snapshot.executions[exec_idx].clone();
        if exec.dash_state.is_some() || exec.wait_timer > 0.0 {
            return Ok(false);
        }
        let Some(program) = registry.get_program(exec.program_id) else {
            return Ok(true);
        };
        if (exec.pc as usize) >= program.steps.len() {
            return Ok(true);
        }
        steps_executed += 1;
        if steps_executed > MAX_SPELL_STEPS_PER_TICK {
            return Err(SimError::BudgetExceeded {
                tick: snapshot.tick,
                time_sec: snapshot.time_sec,
                kind: BudgetKind::EventsPerTick,
                depth: 0,
                events_processed: steps_executed as u32,
            });
        }
        if snapshot
            .unit(exec.caster)
            .is_some_and(|u| u.stats_dirty)
        {
            crate::stats::recompute_unit_stats(snapshot, exec.caster, config);
        }
        let step = program.steps[exec.pc as usize];
        snapshot.executions[exec_idx].pc += 1;

        match step {
            AbilityStep::Wait { duration_sec } => {
                snapshot.executions[exec_idx].wait_timer = duration_sec;
                if duration_sec > 0.0 {
                    return Ok(false);
                }
            }
            AbilityStep::SetNumReg { reg, value } => {
                if let Some(slot) = snapshot.executions[exec_idx].num_regs.get_mut(reg as usize) {
                    *slot = value;
                }
            }
            AbilityStep::JumpBack {
                target_pc,
                counter_idx,
                max_iters,
            } => {
                let c_idx = counter_idx as usize;
                if c_idx < 2 {
                    let count = snapshot.executions[exec_idx].loop_counters[c_idx];
                    if count + 1 < max_iters {
                        snapshot.executions[exec_idx].loop_counters[c_idx] = count + 1;
                        snapshot.executions[exec_idx].pc = target_pc;
                    } else {
                        snapshot.executions[exec_idx].loop_counters[c_idx] = 0;
                    }
                }
            }
            AbilityStep::SelectTarget {
                selector,
                save_unit_reg,
            } => {
                let chosen = resolve_ability_target(snapshot, &snapshot.executions[exec_idx], selector);
                if let Some(slot) = snapshot.executions[exec_idx]
                    .unit_regs
                    .get_mut(save_unit_reg as usize)
                {
                    *slot = chosen;
                }
            }
            AbilityStep::DealDamage {
                target,
                effect_id,
                damage_type,
                source_tag,
                formula,
                can_crit,
                execute_threshold,
                on_kill_inc_reg,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let prog_id = exec_ref.program_id;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster = &snapshot.units[exec_ref.caster.index()];
                    let victim = &snapshot.units[tid.index()];
                    let raw = eval_formula(caster, Some(victim), formula);
                    let caster_id = exec_ref.caster;
                    let team = caster.team;
                    let dmg_amp = caster.computed.dmg_amp;
                    let weakness = caster.computed.weakness;
                    let armor_ig = caster.computed.armor_ignore;
                    let mr_ig = caster.computed.mr_ignore;
                    let omnivamp = caster.computed.omnivamp;
                    let primary_target = caster.target;
                    let spell_crit_ok =
                        can_crit && (program.can_spell_crit || caster.computed.spell_crit_sources > 0);

                    let (is_crit, crit_mult) = if spell_crit_ok {
                        roll_crit(snapshot, caster_id)
                    } else {
                        (false, 1.0)
                    };
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                            victim: tid,
                            hit: HitSnapshot {
                                attacker_id: caster_id,
                                attacker_team: team,
                                effect_id,
                                damage_type,
                                source_tag,
                                raw_base_damage: raw,
                                can_crit: spell_crit_ok,
                                is_crit,
                                crit_mult,
                                dmg_amp,
                                attacker_weakness: weakness,
                                armor_ignore: armor_ig,
                                mr_ignore: mr_ig,
                                omnivamp,
                                execute_threshold,
                                bypass_shields: false,
                                skip_vuln: false,
                                primary_target,
                                on_kill_reg: on_kill_inc_reg.map(|r| (prog_id, r)),
                            },
                            is_periodic: false,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::SpawnProjectile {
                target,
                effect_id,
                damage_type,
                source_tag,
                formula,
                speed_hex_per_sec,
                homing,
                can_crit,
                execute_threshold,
                aoe_radius_hex,
                on_kill_inc_reg,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let prog_id = exec_ref.program_id;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster_id = exec_ref.caster;
                    let caster = &snapshot.units[caster_id.index()];
                    let victim = &snapshot.units[tid.index()];
                    let raw = eval_formula(caster, Some(victim), formula);
                    let start_xy = caster.pos_xy;
                    let target_xy = victim.pos_xy;
                    let team = caster.team;
                    let dmg_amp = caster.computed.dmg_amp;
                    let weakness = caster.computed.weakness;
                    let armor_ig = caster.computed.armor_ignore;
                    let mr_ig = caster.computed.mr_ignore;
                    let omnivamp = caster.computed.omnivamp;
                    let primary_target = caster.target;
                    let spell_crit_ok =
                        can_crit && (program.can_spell_crit || caster.computed.spell_crit_sources > 0);

                    let (is_crit, crit_mult) = if spell_crit_ok {
                        roll_crit(snapshot, caster_id)
                    } else {
                        (false, 1.0)
                    };
                    let seq = snapshot.alloc_seq();
                    snapshot
                        .projectiles
                        .try_push(Projectile {
                            id: seq,
                            target: Some(tid),
                            target_pos_xy: target_xy,
                            pos_xy: start_xy,
                            speed_hex_per_sec: speed_hex_per_sec.max(0.1),
                            homing,
                            aoe_radius_hex,
                            hit: HitSnapshot {
                                attacker_id: caster_id,
                                attacker_team: team,
                                effect_id,
                                damage_type,
                                source_tag,
                                raw_base_damage: raw,
                                can_crit: spell_crit_ok,
                                is_crit,
                                crit_mult,
                                dmg_amp,
                                attacker_weakness: weakness,
                                armor_ignore: armor_ig,
                                mr_ignore: mr_ig,
                                omnivamp,
                                execute_threshold,
                                bypass_shields: false,
                                skip_vuln: false,
                                primary_target,
                                on_kill_reg: on_kill_inc_reg.map(|r| (prog_id, r)),
                            },
                        })
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("projectiles"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::ApplyShield {
                target,
                effect_id,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
                duration_sec,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster = &snapshot.units[exec_ref.caster.index()];
                    let mut raw = base
                        + caster.computed.max_hp * max_hp_ratio
                        + (caster.computed.ap / 100.0) * ap_ratio;
                    if ad_ratio != 0.0 {
                        raw += caster.computed.ad * ad_ratio;
                    }
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::ApplyShield {
                            source: exec_ref.caster,
                            target: tid,
                            effect_id,
                            raw_amount: raw,
                            duration_sec,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::ApplyHeal {
                target,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster = &snapshot.units[exec_ref.caster.index()];
                    let mut raw = base
                        + caster.computed.max_hp * max_hp_ratio
                        + (caster.computed.ap / 100.0) * ap_ratio;
                    if ad_ratio != 0.0 {
                        raw += caster.computed.ad * ad_ratio;
                    }
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::ApplyHeal {
                            healer: exec_ref.caster,
                            recipient: tid,
                            raw_amount: raw,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::ApplyBuff {
                target,
                effect_id,
                policy,
                kind,
                duration_sec,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
                            source: exec_ref.caster,
                            target: tid,
                            effect_id,
                            policy,
                            kind,
                            duration_sec,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::SpawnZone {
                target,
                effect_id,
                radius_hex,
                duration_sec,
                tick_interval_sec,
                damage_type,
                formula,
                can_crit,
                is_friendly,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let caster_id = exec_ref.caster;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster = &snapshot.units[caster_id.index()];
                    let center_xy = snapshot.units[tid.index()].pos_xy;
                    let z_team = caster.team;
                    let z_can_crit = can_crit
                        && (program.can_spell_crit || caster.computed.spell_crit_sources > 0);
                    let z_ad = caster.computed.ad;
                    let z_ap = caster.computed.ap;
                    let z_max_hp = caster.computed.max_hp;
                    let z_dmg_amp = caster.computed.dmg_amp;
                    let z_weakness = caster.computed.weakness;
                    let z_armor_ig = caster.computed.armor_ignore;
                    let z_mr_ig = caster.computed.mr_ignore;
                    let z_crit_rate = caster.computed.crit_rate;
                    let z_crit_mult =
                        caster.computed.crit_mult + caster.computed.extra_spell_crit_mult;
                    let z_omnivamp = caster.computed.omnivamp;
                    let z_follow = matches!(target, TargetSelector::SelfUnit);
                    // Refresh existing named zone from same caster instead of stacking duplicate auras.
                    let mut refreshed_existing = false;
                    if effect_id.0 != 0 {
                        for existing in snapshot.zones.as_mut_slice() {
                            if existing.source == caster_id && existing.effect_id == effect_id {
                                existing.center_xy = center_xy;
                                existing.radius_hex = radius_hex;
                                existing.remaining_sec = duration_sec;
                                existing.tick_interval_sec = tick_interval_sec.max(config.dt);
                                existing.damage_type = damage_type;
                                existing.formula = formula;
                                existing.can_crit = z_can_crit;
                                existing.is_friendly = is_friendly;
                                existing.follow_source = z_follow;
                                existing.snapshot_ad = z_ad;
                                existing.snapshot_ap = z_ap;
                                existing.snapshot_max_hp = z_max_hp;
                                existing.snapshot_dmg_amp = z_dmg_amp;
                                existing.snapshot_weakness = z_weakness;
                                existing.snapshot_armor_ignore = z_armor_ig;
                                existing.snapshot_mr_ignore = z_mr_ig;
                                existing.snapshot_crit_rate = z_crit_rate;
                                existing.snapshot_crit_mult = z_crit_mult;
                                existing.snapshot_omnivamp = z_omnivamp;
                                refreshed_existing = true;
                                break;
                            }
                        }
                    }
                    if !refreshed_existing {
                        let seq = snapshot.alloc_seq();
                        snapshot
                            .zones
                            .try_push(Zone {
                                id: seq,
                                source: caster_id,
                                team: z_team,
                                center_xy,
                                radius_hex,
                                remaining_sec: duration_sec,
                                tick_interval_sec: tick_interval_sec.max(config.dt),
                                tick_accum: 0.0,
                                effect_id,
                                damage_type,
                                formula,
                                can_crit: z_can_crit,
                                is_friendly,
                                follow_source: z_follow,
                                snapshot_ad: z_ad,
                                snapshot_ap: z_ap,
                                snapshot_max_hp: z_max_hp,
                                snapshot_dmg_amp: z_dmg_amp,
                                snapshot_weakness: z_weakness,
                                snapshot_armor_ignore: z_armor_ig,
                                snapshot_mr_ignore: z_mr_ig,
                                snapshot_crit_rate: z_crit_rate,
                                snapshot_crit_mult: z_crit_mult,
                                snapshot_omnivamp: z_omnivamp,
                            })
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("zones"),
                                depth: 0,
                                events_processed: 0,
                            })?;
                    }
                }
            }
            AbilityStep::DashBehindTarget {
                target,
                speed_hex_per_sec,
                pass_effect_id,
                pass_damage_type,
                pass_formula,
                on_kill_inc_reg,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let caster_id = exec_ref.caster;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster_tile = snapshot.units[caster_id.index()].reserved_tile;
                    let target_tile = snapshot.units[tid.index()].hitbox_tile;
                    let dest = tile_behind_target(caster_tile, target_tile, snapshot.reserved_mask)
                        .or_else(|| {
                            NEIGHBORS[target_tile.index()]
                                .iter()
                                .flatten()
                                .copied()
                                .find(|t| (snapshot.reserved_mask & t.bit()) == 0)
                        });
                    if let Some(to_tile) = dest {
                        let from_tile = snapshot.units[caster_id.index()].reserved_tile;
                        let from_xy = snapshot.units[caster_id.index()].pos_xy;
                        snapshot.reserved_mask =
                            (snapshot.reserved_mask & !from_tile.bit()) | to_tile.bit();
                        snapshot.units[caster_id.index()].reserved_tile = to_tile;
                        snapshot.units[caster_id.index()].move_state = MoveState::Idle;
                        snapshot.executions[exec_idx].dash_state = Some(DashState {
                            from_xy,
                            to_tile,
                            to_xy: to_tile.center_xy(),
                            progress: 0.0,
                            switched_hitbox: false,
                            speed_hex_per_sec: speed_hex_per_sec.max(1.0),
                            hit_mask: 0,
                            pass_effect_id,
                            pass_damage_type,
                            pass_formula,
                            on_kill_inc_reg,
                        });
                        return Ok(false);
                    }
                }
            }
            AbilityStep::GrantManaFromReg {
                target,
                reg,
                mana_per_count,
                apply_mana_amp,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let caster_id = exec_ref.caster;
                let prog_id = exec_ref.program_id;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::GrantManaFromReg {
                            caster: caster_id,
                            program_id: prog_id,
                            target: tid,
                            reg,
                            mana_per_count,
                            apply_amp: apply_mana_amp,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;
                }
            }
            AbilityStep::InvokeCombatHook { hook_id, vars } => {
                if let Some(func) = registry.get_hook(hook_id) {
                    let caster = snapshot.executions[exec_idx].caster;
                    func(snapshot, caster, hook_id, vars, config)?;
                }
            }
            AbilityStep::DealDamageMulti {
                mode,
                anchor,
                max_targets,
                radius_hex,
                falloff_per_target,
                effect_id,
                damage_type,
                source_tag,
                formula,
                can_crit,
                execute_threshold,
                on_kill_inc_reg,
                apply_cc,
                heal_pct_of_raw,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let caster_id = exec_ref.caster;
                let prog_id = exec_ref.program_id;
                let caster_team = snapshot.units[caster_id.index()].team;
                let caster_xy = snapshot.units[caster_id.index()].pos_xy;
                let anchor_id = resolve_ability_target(snapshot, exec_ref, anchor)
                    .or_else(|| resolve_ability_target(snapshot, exec_ref, TargetSelector::NearestEnemy));
                let anchor_xy = anchor_id
                    .and_then(|aid| snapshot.unit(aid).map(|u| u.pos_xy))
                    .unwrap_or(caster_xy);

                let mut cands: FixedVec<(f32, UnitId), MAX_UNITS> = FixedVec::new();
                let use_radius = radius_hex > 0.0 && radius_hex < 15.0;
                let r_sq = radius_hex * radius_hex;

                for u in snapshot.units.as_slice() {
                    if !u.alive
                        || u.pending_death
                        || u.team == caster_team
                        || u.untargetable == UntargetableState::UntargetableAll
                    {
                        continue;
                    }
                    match mode {
                        MultiTargetMode::LowestHpEnemies => {
                            if use_radius && dist_xy(anchor_xy, u.pos_xy) > radius_hex {
                                continue;
                            }
                            let _ = cands.try_push((u.current_hp, u.id));
                        }
                        MultiTargetMode::HighestHpEnemies => {
                            if use_radius && dist_xy(anchor_xy, u.pos_xy) > radius_hex {
                                continue;
                            }
                            let _ = cands.try_push((-u.current_hp, u.id));
                        }
                        MultiTargetMode::NearestEnemiesToCaster => {
                            let d = dist_xy(caster_xy, u.pos_xy);
                            if use_radius && d > radius_hex {
                                continue;
                            }
                            let _ = cands.try_push((d, u.id));
                        }
                        MultiTargetMode::NearestEnemiesToTarget => {
                            let d = if Some(u.id) == anchor_id {
                                -1.0
                            } else {
                                dist_xy(anchor_xy, u.pos_xy)
                            };
                            if use_radius && d > radius_hex {
                                continue;
                            }
                            let _ = cands.try_push((d, u.id));
                        }
                        MultiTargetMode::FarthestLineThrough => {
                            let dx = anchor_xy.0 - caster_xy.0;
                            let dy = anchor_xy.1 - caster_xy.1;
                            let len = (dx * dx + dy * dy).sqrt();
                            let end_xy = if len > 1e-3 {
                                (caster_xy.0 + (dx / len) * 12.0, caster_xy.1 + (dy / len) * 12.0)
                            } else {
                                anchor_xy
                            };
                            let width_sq = if radius_hex > 0.0 { r_sq } else { 1.0 };
                            if point_to_segment_dist_sq(u.pos_xy, caster_xy, end_xy) <= width_sq {
                                let _ = cands.try_push((dist_xy(caster_xy, u.pos_xy), u.id));
                            }
                        }
                    }
                }

                cands.as_mut_slice().sort_unstable_by(|a, b| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                });

                let take_n = (max_targets as usize).min(cands.len());
                let (dmg_amp, weakness, armor_ig, mr_ig, omnivamp, primary_target, spell_crit_ok) = {
                    let caster = &snapshot.units[caster_id.index()];
                    (
                        caster.computed.dmg_amp,
                        caster.computed.weakness,
                        caster.computed.armor_ignore,
                        caster.computed.mr_ignore,
                        caster.computed.omnivamp,
                        caster.target,
                        can_crit
                            && (program.can_spell_crit || caster.computed.spell_crit_sources > 0),
                    )
                };

                let mut falloff = 1.0_f32;
                let mut total_raw_for_heal = 0.0_f32;
                for idx in 0..take_n {
                    let tid = cands[idx].1;
                    let raw = {
                        let caster = &snapshot.units[caster_id.index()];
                        let victim = &snapshot.units[tid.index()];
                        eval_formula(caster, Some(victim), formula) * falloff
                    };
                    falloff *= falloff_per_target;
                    total_raw_for_heal += raw.max(0.0);

                    let (is_crit, crit_mult) = if spell_crit_ok {
                        roll_crit(snapshot, caster_id)
                    } else {
                        (false, 1.0)
                    };
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                            victim: tid,
                            hit: HitSnapshot {
                                attacker_id: caster_id,
                                attacker_team: caster_team,
                                effect_id,
                                damage_type,
                                source_tag,
                                raw_base_damage: raw,
                                can_crit: spell_crit_ok,
                                is_crit,
                                crit_mult,
                                dmg_amp,
                                attacker_weakness: weakness,
                                armor_ignore: armor_ig,
                                mr_ignore: mr_ig,
                                omnivamp,
                                execute_threshold,
                                bypass_shields: false,
                                skip_vuln: false,
                                primary_target,
                                on_kill_reg: on_kill_inc_reg.map(|r| (prog_id, r)),
                            },
                            is_periodic: false,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed: 0,
                        })?;

                    if let Some((cc_kind, cc_dur)) = apply_cc {
                        if cc_dur > 0.0 || matches!(cc_kind, BuffKind::ManaReave { .. }) {
                            let cc_policy = match cc_kind {
                                BuffKind::Burn { .. } => {
                                    StackingPolicy::ExclusiveStrongestActive { group: 3 }
                                }
                                BuffKind::GrievousWounds { .. } => StackingPolicy::RefreshDuration,
                                _ => StackingPolicy::CrowdControlEnvelope,
                            };
                            let _ = root_queue.try_push(CausalEvent::root(
                                CausalEventKind::ApplyBuff {
                                    source: caster_id,
                                    target: tid,
                                    effect_id,
                                    policy: cc_policy,
                                    kind: cc_kind,
                                    duration_sec: cc_dur,
                                },
                            ));
                        }
                    }
                }

                if heal_pct_of_raw > 0.0 && total_raw_for_heal > 0.0 {
                    let _ = root_queue.try_push(CausalEvent::root(CausalEventKind::ApplyHeal {
                        healer: caster_id,
                        recipient: caster_id,
                        raw_amount: total_raw_for_heal * heal_pct_of_raw,
                    }));
                }
            }
            AbilityStep::EmpowerAttacks {
                duration_sec,
                max_attacks,
                extra_targets,
                aa_mult,
                bonus_damage_type,
                bonus_formula,
            } => {
                let caster_id = snapshot.executions[exec_idx].caster;
                if let Some(u) = snapshot.unit_mut(caster_id) {
                    u.emp_timer = duration_sec.max(0.0);
                    u.emp_attacks_left = max_attacks;
                    u.emp_extra_targets = extra_targets;
                    u.emp_aa_mult = aa_mult;
                    u.emp_damage_type = bonus_damage_type;
                    u.emp_bonus_formula = bonus_formula;
                }
            }
            AbilityStep::SpawnSummon {
                template_id,
                count,
                max_alive,
                near_target,
                hp_ap_scale,
                ad_ap_scale,
            } => {
                let caster_id = snapshot.executions[exec_idx].caster;
                spawn_summon_units(
                    snapshot,
                    registry,
                    config,
                    caster_id,
                    template_id,
                    count,
                    max_alive,
                    near_target,
                    hp_ap_scale,
                    ad_ap_scale,
                )?;
            }
            AbilityStep::KnockbackTarget {
                target,
                distance_hex,
                stun_sec,
            } => {
                let exec_ref = &snapshot.executions[exec_idx];
                let caster_id = exec_ref.caster;
                if let Some(tid) = resolve_ability_target(snapshot, exec_ref, target) {
                    let caster_xy = snapshot.units[caster_id.index()].pos_xy;
                    let can_displace = tid != caster_id
                        && snapshot
                            .unit(tid)
                            .is_some_and(|v| v.alive && !v.pending_death && !v.computed.unstoppable);
                    if can_displace && distance_hex > 0 {
                        let mut cur_tile = snapshot.units[tid.index()].hitbox_tile;
                        let orig_reserved = snapshot.units[tid.index()].reserved_tile;
                        let orig_hitbox = cur_tile;
                        let free_mask = snapshot.reserved_mask & !orig_reserved.bit();

                        for _ in 0..distance_hex {
                            let cur_dist = dist_xy(caster_xy, cur_tile.center_xy());
                            let mut best_next: Option<(f32, TileId)> = None;
                            for cand in NEIGHBORS[cur_tile.index()].iter().flatten().copied() {
                                if (free_mask & cand.bit()) == 0
                                    && (snapshot.hitbox_grid[cand.index()].is_none()
                                        || snapshot.hitbox_grid[cand.index()] == Some(tid))
                                {
                                    let d = dist_xy(caster_xy, cand.center_xy());
                                    if d > cur_dist + 0.05
                                        && best_next.is_none_or(|(bd, _)| d > bd)
                                    {
                                        best_next = Some((d, cand));
                                    }
                                }
                            }
                            if let Some((_, next_tile)) = best_next {
                                cur_tile = next_tile;
                            } else {
                                break;
                            }
                        }

                        if cur_tile != orig_hitbox || cur_tile != orig_reserved {
                            snapshot.reserved_mask =
                                (snapshot.reserved_mask & !orig_reserved.bit()) | cur_tile.bit();
                            clear_hitbox_slot(snapshot, orig_hitbox, tid);
                            snapshot.hitbox_grid[cur_tile.index()] = Some(tid);
                            let v = &mut snapshot.units[tid.index()];
                            v.reserved_tile = cur_tile;
                            v.hitbox_tile = cur_tile;
                            v.pos_xy = cur_tile.center_xy();
                            v.move_state = MoveState::Idle;
                            v.aa_phase = AaPhase::Idle;
                            v.aa_latched_as = 0.0;
                            if snapshot
                                .buffs
                                .as_slice()
                                .iter()
                                .any(|b| matches!(b.policy, StackingPolicy::DynamicAura { .. }))
                            {
                                for u in snapshot.units.as_mut_slice() {
                                    if u.alive {
                                        u.stats_dirty = true;
                                    }
                                }
                            }
                        }
                    }
                    if stun_sec > 0.0 {
                        let _ = root_queue.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
                            source: caster_id,
                            target: tid,
                            effect_id: EffectId(0),
                            policy: StackingPolicy::CrowdControlEnvelope,
                            kind: BuffKind::CrowdControl,
                            duration_sec: stun_sec,
                        }));
                    }
                }
            }
        }
    }
}

/// Advances the simulation by exactly one deterministic tick of `config.dt` seconds.
///
/// Returns `Ok(Some(outcome))` when combat concludes (wipe or `hard_timeout_sec` draw),
/// or `Ok(None)` if combat is ongoing.
pub fn step_tick(
    snapshot: &mut CombatSnapshot,
    registry: &AbilityRegistry,
    config: &SimConfig,
    mut trace: Option<&mut CombatTrace>,
) -> Result<Option<CombatOutcomeSummary>, SimError> {
    let mut root_queue: FixedVec<CausalEvent, MAX_CAUSAL_QUEUE> = FixedVec::new();
    let mut events_processed: u32 = 0;

    // Initial combat-start setup on the very first step.
    if !snapshot.combat_started_fired {
        snapshot.combat_started_fired = true;
        let had_dynamic_tg = snapshot
            .units
            .as_slice()
            .iter()
            .any(|u| u.alive && u.thief_gloves_mode != 0 && u.thief_rolls_needed > 0);
        if had_dynamic_tg {
            roll_dynamic_thiefs_gloves(snapshot, registry);
        }
        if config.latent_team_power_sigma > 0.0 || config.latent_unit_power_sigma > 0.0 {
            let team_z = if config.latent_team_power_sigma > 0.0 {
                [
                    sample_standard_normal(snapshot.match_seed, 0x5445_414D_0000_0000)
                        * config.latent_team_power_sigma,
                    sample_standard_normal(snapshot.match_seed, 0x5445_414D_0000_0001)
                        * config.latent_team_power_sigma,
                ]
            } else {
                [0.0, 0.0]
            };
            for u in snapshot.units.as_mut_slice() {
                if !u.alive {
                    continue;
                }
                let unit_z = if config.latent_unit_power_sigma > 0.0 {
                    sample_standard_normal(snapshot.match_seed, 0x554E_4954_0000_0000 ^ u.uid)
                        * config.latent_unit_power_sigma
                } else {
                    0.0
                };
                let z = team_z[u.team.index()] + unit_z;
                u.latent_power_mult = z.exp().clamp(0.5, 2.0);
                u.stats_dirty = true;
            }
            recompute_dirty_units(snapshot, config);
            for u in snapshot.units.as_mut_slice() {
                if u.alive {
                    u.current_hp = u.computed.max_hp;
                }
            }
        } else {
            recompute_dirty_units(snapshot, config);
        }
        for i in 0..snapshot.units.len() {
            // Sync `has_periodic_triggers` in case callers pushed directly to `unit.triggers`.
            if !snapshot.units[i].has_periodic_triggers
                && snapshot.units[i]
                    .triggers
                    .as_slice()
                    .iter()
                    .any(|t| matches!(t.event, TriggerEventKind::OnPeriodic { .. }))
            {
                snapshot.units[i].has_periodic_triggers = true;
            }
            if snapshot.units[i].alive && !snapshot.units[i].pending_death {
                root_queue
                    .try_push(CausalEvent::root(CausalEventKind::FireTriggerEvent {
                        unit: UnitId(i as u16),
                        event: TriggerEventKind::OnCombatStart,
                        other: None,
                        source_tag: None,
                        damage_type: None,
                        trigger_idx: None,
                        is_periodic: false,
                    }))
                    .map_err(|_| SimError::BudgetExceeded {
                        tick: snapshot.tick,
                        time_sec: snapshot.time_sec,
                        kind: BudgetKind::FixedCapacity("causal_queue"),
                        depth: 0,
                        events_processed,
                    })?;
            }
        }
        drain_causal_queue_with_registry(
            snapshot,
            Some(registry),
            &mut root_queue,
            config,
            trace.as_deref_mut(),
            &mut events_processed,
        )?;
        recompute_dirty_units(snapshot, config);
    }

    // -------------------------------------------------------------------------
    // Phase 1: Clocks, Overtime, Expiry, Movement Interpolation & Periodic Ticks
    // -------------------------------------------------------------------------
    let dt = config.dt;
    snapshot.tick += 1;
    snapshot.time_sec = snapshot.tick as f32 * dt;

    if snapshot.time_sec >= config.overtime_start_sec {
        let desired_stacks = 1u16.saturating_add(
            ((snapshot.time_sec - config.overtime_start_sec + 1e-5)
                .max(0.0)
                .floor()) as u16,
        );
        if desired_stacks > snapshot.overtime_stacks {
            snapshot.overtime_stacks = desired_stacks;
            for u in snapshot.units.as_mut_slice() {
                if u.alive {
                    u.stats_dirty = true;
                }
            }
        }
    }

    // Tick ICD table
    for entry in snapshot.icd_table.as_mut_slice() {
        entry.remaining_sec -= dt;
    }
    snapshot.icd_table.retain(|e| e.remaining_sec > 0.0);

    // Tick buffs & mark targets dirty on expiry while collecting active burn and dynamic-aura bitmasks
    // in a SINGLE pass (eliminates per-unit O(U * B) Burn scans and duplicate Phase 2 buff passes).
    let mut any_spatial_change = false;
    let mut burn_target_mask: u32 = 0;
    let mut has_dynamic_aura = false;
    let mut dynamic_aura_target_mask: u32 = 0;
    for b in snapshot.buffs.as_mut_slice() {
        let alive_after = if !b.is_permanent {
            b.remaining_sec -= dt;
            if b.remaining_sec <= 0.0 {
                if let Some(u) = snapshot.units.get_mut(b.target.index()) {
                    u.stats_dirty = true;
                }
                false
            } else {
                true
            }
        } else {
            true
        };
        let tidx = b.target.index();
        if tidx < 32 {
            if alive_after && matches!(b.kind, BuffKind::Burn { .. }) {
                burn_target_mask |= 1u32 << tidx;
            }
            if alive_after && matches!(b.policy, StackingPolicy::DynamicAura { .. }) {
                has_dynamic_aura = true;
                dynamic_aura_target_mask |= 1u32 << tidx;
            }
        }
    }

    // Precompute execution bitmasks once before Phase 1 unit loop.
    let mut move_locked_mask: u32 = 0;
    let mut has_exec_mask: u32 = 0;
    for e in snapshot.executions.as_slice() {
        let cidx = e.caster.index();
        if cidx < 32 {
            has_exec_mask |= 1u32 << cidx;
            if e.lock_move && e.pc != u16::MAX {
                move_locked_mask |= 1u32 << cidx;
            }
        }
    }

    // Tick unit timers, movement interpolation, periodic mana, periodic triggers, burn, bleed
    let unit_count = snapshot.units.len();
    for i in 0..unit_count {
        if !snapshot.units[i].alive || snapshot.units[i].pending_death {
            continue;
        }
        let uid = UnitId(i as u16);

        let was_stunned = snapshot.units[i].cc_timer > 0.0;
        snapshot.units[i].cc_timer = (snapshot.units[i].cc_timer - dt).max(0.0);
        if snapshot.units[i].taunt_timer > 0.0 {
            snapshot.units[i].taunt_timer = (snapshot.units[i].taunt_timer - dt).max(0.0);
            if snapshot.units[i].taunt_timer <= 0.0 {
                snapshot.units[i].taunt_target = None;
            }
        }
        if snapshot.units[i].disarm_timer > 0.0 {
            snapshot.units[i].disarm_timer = (snapshot.units[i].disarm_timer - dt).max(0.0);
        }
        if snapshot.units[i].blind_timer > 0.0 {
            snapshot.units[i].blind_timer = (snapshot.units[i].blind_timer - dt).max(0.0);
        }
        if snapshot.units[i].emp_timer > 0.0 {
            snapshot.units[i].emp_timer = (snapshot.units[i].emp_timer - dt).max(0.0);
            if snapshot.units[i].emp_timer <= 0.0 && snapshot.units[i].emp_attacks_left == 0 {
                snapshot.units[i].emp_extra_targets = 0;
                snapshot.units[i].emp_aa_mult = 1.0;
                snapshot.units[i].emp_bonus_formula = DamageFormula::default();
            }
        }

        let tick_mana_lock = !was_stunned || config.damage_flags.mana_lock_ticks_while_stunned;
        if tick_mana_lock && snapshot.units[i].mana_lock_timer > 0.0 {
            snapshot.units[i].mana_lock_timer =
                (snapshot.units[i].mana_lock_timer - dt).max(0.0);
            if snapshot.units[i].mana_lock_timer <= 0.0 {
                flush_banked_mana(&mut snapshot.units[i]);
            }
        }

        // Advance movement interpolation if not stunned and not move-locked
        let move_locked = (move_locked_mask & (1u32 << i)) != 0;
        if snapshot.units[i].cc_timer <= 0.0 && !move_locked {
            if let MoveState::Moving {
                from_tile,
                to_tile,
                mut progress,
                mut switched_hitbox,
            } = snapshot.units[i].move_state
            {
                let move_speed = snapshot.units[i].computed.move_speed_mult.max(0.1);
                let move_dur = (config.base_move_sec_per_hex / move_speed).max(dt);
                progress += dt / move_dur;
                let clamped = progress.min(1.0);
                snapshot.units[i].pos_xy =
                    lerp_xy(from_tile.center_xy(), to_tile.center_xy(), clamped);

                if !switched_hitbox && clamped >= config.hitbox_tile_switch_progress {
                    clear_hitbox_slot(snapshot, from_tile, uid);
                    snapshot.units[i].hitbox_tile = to_tile;
                    snapshot.hitbox_grid[to_tile.index()] = Some(uid);
                    switched_hitbox = true;
                    any_spatial_change = true;
                }

                if progress >= 1.0 {
                    if !switched_hitbox {
                        clear_hitbox_slot(snapshot, from_tile, uid);
                        snapshot.units[i].hitbox_tile = to_tile;
                        snapshot.hitbox_grid[to_tile.index()] = Some(uid);
                        any_spatial_change = true;
                    }
                    snapshot.units[i].pos_xy = to_tile.center_xy();
                    snapshot.units[i].move_state = MoveState::Idle;
                } else {
                    snapshot.units[i].move_state = MoveState::Moving {
                        from_tile,
                        to_tile,
                        progress,
                        switched_hitbox,
                    };
                }
            }
        }

        // Periodic mana regen (Caster)
        let mana_per_sec = snapshot.units[i].base.mana_per_sec;
        if mana_per_sec > 0.0 {
            grant_active_mana(&mut snapshot.units[i], mana_per_sec * dt, true, config);
        }

        // Periodic item/trait/augment triggers (Sunfire, Redemption, Archangel's, etc.)
        if snapshot.units[i].has_periodic_triggers {
            let trig_len = snapshot.units[i].triggers.len();
            for tidx in 0..trig_len {
                if let TriggerEventKind::OnPeriodic { interval_sec } =
                    snapshot.units[i].triggers[tidx].event
                {
                    if interval_sec <= 0.0 {
                        continue;
                    }
                    let max_fires = snapshot.units[i].triggers[tidx].max_fires;
                    if max_fires > 0 && snapshot.units[i].trigger_fire_counts[tidx] >= max_fires {
                        continue;
                    }
                    snapshot.units[i].trigger_periodic_accum[tidx] += dt;
                    if snapshot.units[i].trigger_periodic_accum[tidx] + 1e-6 >= interval_sec {
                        snapshot.units[i].trigger_periodic_accum[tidx] =
                            (snapshot.units[i].trigger_periodic_accum[tidx] - interval_sec).max(0.0);
                        root_queue
                            .try_push(CausalEvent::root(CausalEventKind::FireTriggerEvent {
                                unit: uid,
                                event: TriggerEventKind::OnPeriodic { interval_sec },
                                other: None,
                                source_tag: None,
                                damage_type: None,
                                trigger_idx: Some(tidx as u8),
                                is_periodic: true,
                            }))
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("causal_queue"),
                                depth: 0,
                                events_processed,
                            })?;
                    }
                }
            }
        }

        // Strongest active Burn tick (O(1) bitmask skip; tie-break equal strength by longest remaining duration)
        let mut best_burn: Option<(f32, f32, UnitId, crate::types::EffectId)> = None;
        if (burn_target_mask & (1u32 << i)) != 0 {
            for b in snapshot.buffs.as_slice() {
                if b.target != uid || (!b.is_permanent && b.remaining_sec <= 1e-6) {
                    continue;
                }
                if let StackingPolicy::DynamicAura { predicate } = b.policy {
                    if !crate::stats::evaluate_dynamic_predicate(snapshot, b.source, uid, predicate)
                    {
                        continue;
                    }
                }
                if let BuffKind::Burn { dps_pct_max_hp } = b.kind {
                    let rem = if b.is_permanent { f32::INFINITY } else { b.remaining_sec };
                    let better = match best_burn {
                        None => true,
                        Some((best_pct, best_rem, _, _)) => {
                            dps_pct_max_hp > best_pct + 1e-6
                                || ((dps_pct_max_hp - best_pct).abs() <= 1e-6 && rem > best_rem)
                        }
                    };
                    if better {
                        best_burn = Some((dps_pct_max_hp, rem, b.source, b.effect_id));
                    }
                }
            }
        }
        if let Some((pct, _, burn_src, burn_eid)) = best_burn {
            let was_first_tick = snapshot.units[i].burn_tick_accum >= 1.0 - 1e-4;
            snapshot.units[i].burn_tick_accum += dt;
            if snapshot.units[i].burn_tick_accum + 1e-4 >= 1.0 {
                snapshot.units[i].burn_tick_accum = if was_first_tick {
                    0.0
                } else {
                    (snapshot.units[i].burn_tick_accum - 1.0).max(0.0)
                };
                if snapshot.units[i].stats_dirty {
                    crate::stats::recompute_unit_stats(snapshot, uid, config);
                }
                let max_hp = snapshot.units[i].computed.max_hp;
                let src_team = snapshot.unit(burn_src).map_or(Team::Blue, |s| s.team);
                root_queue
                    .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                        victim: uid,
                        hit: HitSnapshot {
                            attacker_id: burn_src,
                            attacker_team: src_team,
                            effect_id: burn_eid,
                            damage_type: DamageType::True,
                            source_tag: DamageSourceTag::Burn,
                            raw_base_damage: max_hp * pct,
                            can_crit: false,
                            is_crit: false,
                            crit_mult: 1.0,
                            dmg_amp: 0.0,
                            attacker_weakness: 0.0,
                            armor_ignore: 0.0,
                            mr_ignore: 0.0,
                            omnivamp: 0.0,
                            execute_threshold: None,
                            bypass_shields: false,
                            skip_vuln: false,
                            primary_target: None,
                            on_kill_reg: None,
                        },
                        is_periodic: true,
                    }))
                    .map_err(|_| SimError::BudgetExceeded {
                        tick: snapshot.tick,
                        time_sec: snapshot.time_sec,
                        kind: BudgetKind::FixedCapacity("causal_queue"),
                        depth: 0,
                        events_processed,
                    })?;
            }
        } else {
            snapshot.units[i].burn_tick_accum = 1.0;
        }

        // Death's Defiance Bleed pool tick (unshielded True damage over 4s; already post-mitigation/post-vuln)
        if snapshot.units[i].bleed_pool > 0.0 {
            snapshot.units[i].bleed_timer = (snapshot.units[i].bleed_timer - dt).max(0.0);
            snapshot.units[i].bleed_accum += dt;
            if snapshot.units[i].bleed_timer <= 0.0 || snapshot.units[i].bleed_accum >= 0.5 {
                let dmg = if snapshot.units[i].bleed_timer <= 0.0 {
                    snapshot.units[i].bleed_pool
                } else {
                    (snapshot.units[i].bleed_dps * snapshot.units[i].bleed_accum)
                        .min(snapshot.units[i].bleed_pool)
                };
                snapshot.units[i].bleed_pool = (snapshot.units[i].bleed_pool - dmg).max(0.0);
                snapshot.units[i].bleed_accum = 0.0;
                let (bleed_atk, bleed_team) = snapshot.units[i]
                    .bleed_source
                    .unwrap_or((uid, snapshot.units[i].team));
                if snapshot.units[i].bleed_pool <= 0.0 {
                    snapshot.units[i].bleed_source = None;
                }
                if dmg > 0.0 {
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                            victim: uid,
                            hit: HitSnapshot {
                                attacker_id: bleed_atk,
                                attacker_team: bleed_team,
                                effect_id: crate::types::EffectId(0),
                                damage_type: DamageType::True,
                                source_tag: DamageSourceTag::Bleed,
                                raw_base_damage: dmg,
                                can_crit: false,
                                is_crit: false,
                                crit_mult: 1.0,
                                dmg_amp: 0.0,
                                attacker_weakness: 0.0,
                                armor_ignore: 0.0,
                                mr_ignore: 0.0,
                                omnivamp: 0.0,
                                execute_threshold: None,
                                bypass_shields: true,
                                skip_vuln: true,
                                primary_target: None,
                                on_kill_reg: None,
                            },
                            is_periodic: true,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed,
                        })?;
                }
            }
        }
    }

    // Retain non-expired buffs after final Burn ticks have fired.
    snapshot.buffs.retain(|b| b.is_permanent || b.remaining_sec > 0.0);

    // Tick persistent zones
    let mut zone_idx = 0usize;
    while zone_idx < snapshot.zones.len() {
        snapshot.zones[zone_idx].remaining_sec -= dt;
        snapshot.zones[zone_idx].tick_accum += dt;
        if snapshot.zones[zone_idx].follow_source {
            let src_id = snapshot.zones[zone_idx].source;
            if let Some(src) = snapshot.unit(src_id) {
                snapshot.zones[zone_idx].center_xy = src.pos_xy;
            }
        }
        while snapshot.zones[zone_idx].tick_accum >= snapshot.zones[zone_idx].tick_interval_sec {
            snapshot.zones[zone_idx].tick_accum -= snapshot.zones[zone_idx].tick_interval_sec;
            let z = snapshot.zones[zone_idx];
            let r_sq = z.radius_hex * z.radius_hex;
            for u_idx in 0..snapshot.units.len() {
                let (uid, u_alive, u_pd, u_untarg, u_team, u_pos, u_max_hp) = {
                    let u = &snapshot.units[u_idx];
                    (
                        u.id,
                        u.alive,
                        u.pending_death,
                        u.untargetable,
                        u.team,
                        u.pos_xy,
                        u.computed.max_hp,
                    )
                };
                if !u_alive
                    || u_pd
                    || u_untarg == UntargetableState::UntargetableAll
                {
                    continue;
                }
                let team_ok = if z.is_friendly {
                    u_team == z.team
                } else {
                    u_team != z.team
                };
                if !team_ok {
                    continue;
                }
                let dx = u_pos.0 - z.center_xy.0;
                let dy = u_pos.1 - z.center_xy.1;
                if dx * dx + dy * dy <= r_sq {
                    let raw = z.formula.flat
                        + z.snapshot_ad * z.formula.ad_ratio
                        + (z.snapshot_ap / 100.0) * z.formula.ap_ratio
                        + u_max_hp * z.formula.target_max_hp_ratio
                        + z.snapshot_max_hp * z.formula.caster_max_hp_ratio;
                    if z.is_friendly {
                        root_queue
                            .try_push(CausalEvent::root(CausalEventKind::ApplyHeal {
                                healer: z.source,
                                recipient: uid,
                                raw_amount: raw,
                            }))
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("causal_queue"),
                                depth: 0,
                                events_processed,
                            })?;
                        continue;
                    }
                    let (is_crit, crit_mult) = if z.can_crit {
                        if let Some(src) = snapshot.units.get_mut(z.source.index()) {
                            let c = src.crit_counter;
                            src.crit_counter = c.wrapping_add(1);
                            let roll = crate::rng::rand_f32_01(
                                snapshot.match_seed,
                                RngChannel::Crit,
                                src.uid,
                                c,
                            );
                            if roll < z.snapshot_crit_rate {
                                (true, z.snapshot_crit_mult)
                            } else {
                                (false, 1.0)
                            }
                        } else {
                            (false, 1.0)
                        }
                    } else {
                        (false, 1.0)
                    };
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                            victim: uid,
                            hit: HitSnapshot {
                                attacker_id: z.source,
                                attacker_team: z.team,
                                effect_id: z.effect_id,
                                damage_type: z.damage_type,
                                source_tag: DamageSourceTag::Spell,
                                raw_base_damage: raw,
                                can_crit: z.can_crit,
                                is_crit,
                                crit_mult,
                                dmg_amp: z.snapshot_dmg_amp,
                                attacker_weakness: z.snapshot_weakness,
                                armor_ignore: z.snapshot_armor_ignore,
                                mr_ignore: z.snapshot_mr_ignore,
                                omnivamp: z.snapshot_omnivamp,
                                execute_threshold: None,
                                bypass_shields: false,
                                skip_vuln: false,
                                primary_target: None,
                                on_kill_reg: None,
                            },
                            is_periodic: true,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed,
                        })?;
                }
            }
        }
        zone_idx += 1;
    }
    snapshot.zones.retain(|z| z.remaining_sec > 0.0);

    // -------------------------------------------------------------------------
    // Phase 2: Dirty Stat Recomputation & DynamicAura Refresh
    // -------------------------------------------------------------------------
    if has_dynamic_aura && any_spatial_change {
        for u in snapshot.units.as_mut_slice() {
            if u.alive {
                u.stats_dirty = true;
            }
        }
    } else if dynamic_aura_target_mask != 0 {
        let mut m = dynamic_aura_target_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(u) = snapshot.units.get_mut(idx) {
                u.stats_dirty = true;
            }
        }
    }
    recompute_dirty_units(snapshot, config);

    // -------------------------------------------------------------------------
    // Phase 3: Two-Beat Targeting (15.4 / 17.1 / 18.1) & Hex Bitboard Movement
    // -------------------------------------------------------------------------
    // Phase 3a: Lock targets for units with in-range enemies (or acquire nearest target)
    let mut need_move_units: FixedVec<UnitId, MAX_UNITS> = FixedVec::new();

    for i in 0..unit_count {
        let u = &snapshot.units[i];
        if !u.alive || u.pending_death || u.cc_timer > 0.0 {
            continue;
        }
        if !matches!(u.move_state, MoveState::Idle) {
            continue;
        }
        let uid = UnitId(i as u16);

        // Active Taunt override: lock onto the taunter while taunter remains alive and Targetable.
        let mut active_taunt = false;
        if snapshot.units[i].taunt_timer > 0.0 && !snapshot.units[i].computed.unstoppable {
            if let Some(taunter_id) = snapshot.units[i].taunt_target {
                let valid_taunter = snapshot
                    .unit(taunter_id)
                    .is_some_and(|t| is_valid_attack_target(&snapshot.units[i], t));
                if valid_taunter {
                    active_taunt = true;
                    if snapshot.units[i].target != Some(taunter_id) {
                        snapshot.units[i].target = Some(taunter_id);
                        if matches!(snapshot.units[i].aa_phase, AaPhase::Windup { .. }) {
                            snapshot.units[i].aa_phase = AaPhase::Idle;
                            snapshot.units[i].aa_latched_as = 0.0;
                        }
                    }
                } else {
                    snapshot.units[i].taunt_target = None;
                    snapshot.units[i].taunt_timer = 0.0;
                }
            }
        }

        let u = &snapshot.units[i];
        let mut kept_in_range = false;
        if let Some(tid) = u.target {
            if let Some(t) = snapshot.unit(tid) {
                if is_valid_attack_target(u, t) {
                    if is_in_range(u, t, config) {
                        kept_in_range = true;
                    } else {
                        // 17.1: target stepped out of range -> check in-range enemies FIRST (unless taunted)!
                        if matches!(u.aa_phase, AaPhase::Windup { .. }) {
                            snapshot.units[i].aa_phase = AaPhase::Idle;
                            snapshot.units[i].aa_latched_as = 0.0;
                        }
                        if !active_taunt {
                            if let Some(new_in_range) =
                                select_best_target(snapshot, uid, true, config)
                            {
                                snapshot.units[i].target = Some(new_in_range);
                                kept_in_range = true;
                            }
                        }
                    }
                } else {
                    snapshot.units[i].target = None;
                    if matches!(snapshot.units[i].aa_phase, AaPhase::Windup { .. }) {
                        snapshot.units[i].aa_phase = AaPhase::Idle;
                        snapshot.units[i].aa_latched_as = 0.0;
                    }
                }
            } else {
                snapshot.units[i].target = None;
            }
        }

        if kept_in_range {
            continue;
        }

        if snapshot.units[i].target.is_none() {
            if let Some(in_range) = select_best_target(snapshot, uid, true, config) {
                snapshot.units[i].target = Some(in_range);
                continue;
            }
            if let Some(nearest) = select_best_target(snapshot, uid, false, config) {
                snapshot.units[i].target = Some(nearest);
            }
        }

        // Still out of range (or no target in range) -> queue for Phase 3b movement,
        // unless move-locked or ready to cast a spell from Idle this tick.
        let move_locked = (move_locked_mask & (1u32 << i)) != 0;
        let aa_ready_for_cast = config.cast_interrupts_windup
            || matches!(
                snapshot.units[i].aa_phase,
                AaPhase::Idle | AaPhase::Backswing { .. }
            );
        let eff_max_mana = snapshot.units[i].effective_max_mana();
        let ready_to_cast = (has_exec_mask & (1u32 << i)) == 0
            && snapshot.units[i].spell_program.is_some()
            && snapshot.units[i].mana_lock_timer <= 0.0
            && eff_max_mana > 0.0
            && snapshot.units[i].current_mana >= eff_max_mana
            && aa_ready_for_cast
            && is_spell_range_satisfied(snapshot, i, registry, config);
        if !move_locked && !ready_to_cast {
            let _ = need_move_units.try_push(uid);
        }
    }

    // Phase 3b: Collect movement intents and resolve tile contention via RngChannel::Spatial
    let mut intents: FixedVec<(UnitId, TileId, TileId), MAX_UNITS> = FixedVec::new();
    for &uid in need_move_units.as_slice() {
        if let Some(dest_tile) = find_move_step_for_unit(snapshot, uid, config) {
            let from_tile = snapshot.units[uid.index()].reserved_tile;
            let _ = intents.try_push((uid, from_tile, dest_tile));
        }
    }

    // Resolve contention per destination tile
    let mut resolved_mask: u64 = 0;
    for idx in 0..intents.len() {
        let (_, _, dest) = intents[idx];
        if (resolved_mask & dest.bit()) != 0 {
            continue;
        }
        resolved_mask |= dest.bit();

        let mut contenders: FixedVec<(UnitId, TileId), MAX_UNITS> = FixedVec::new();
        for &(uid, from_tile, d) in intents.as_slice() {
            if d == dest {
                let _ = contenders.try_push((uid, from_tile));
            }
        }
        let winner_idx = if contenders.len() == 1 {
            0
        } else {
            let key = ((snapshot.tick as u64) << 8) | (dest.0 as u64);
            (rand_u64(snapshot.match_seed, RngChannel::Spatial, key, 0) as usize)
                % contenders.len()
        };
        let (win_uid, from_tile) = contenders[winner_idx];
        if (snapshot.reserved_mask & dest.bit()) == 0 {
            snapshot.reserved_mask = (snapshot.reserved_mask & !from_tile.bit()) | dest.bit();
            let u = &mut snapshot.units[win_uid.index()];
            u.reserved_tile = dest;
            u.aa_phase = AaPhase::Idle;
            u.aa_latched_as = 0.0;
            u.move_state = MoveState::Moving {
                from_tile,
                to_tile: dest,
                progress: 0.0,
                switched_hitbox: false,
            };
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Ability Coroutines, Spell Cast Start & Basic Attack Progression
    // -------------------------------------------------------------------------
    let mut phase4_alive_mask: u32 = 0;
    for i in 0..unit_count {
        if snapshot.units[i].alive && !snapshot.units[i].pending_death {
            phase4_alive_mask |= 1u32 << i;
        }
    }

    // Advance active executions
    let mut exec_idx = 0usize;
    while exec_idx < snapshot.executions.len() {
        if snapshot.executions[exec_idx].pc == u16::MAX {
            exec_idx += 1;
            continue;
        }
        let caster_id = snapshot.executions[exec_idx].caster;
        let caster_alive = (phase4_alive_mask & (1u32 << caster_id.index())) != 0;
        if !caster_alive {
            if let Some(dash) = snapshot.executions[exec_idx].dash_state.take() {
                finalize_dash_landing(snapshot, caster_id, dash.to_tile, dash.to_xy);
            }
            snapshot.executions.remove(exec_idx);
            continue;
        }

        let stunned = snapshot.units[caster_id.index()].cc_timer > 0.0;
        let unstoppable = snapshot.units[caster_id.index()].computed.unstoppable;
        let cc_policy = snapshot.executions[exec_idx].cc_policy;

        if stunned {
            match cc_policy {
                CcInterruptPolicy::Continue => {}
                CcInterruptPolicy::PauseWindup => {
                    exec_idx += 1;
                    continue;
                }
                CcInterruptPolicy::AbortChannel => {
                    if !unstoppable {
                        if let Some(dash) = snapshot.executions[exec_idx].dash_state.take() {
                            finalize_dash_landing(snapshot, caster_id, dash.to_tile, dash.to_xy);
                        }
                        snapshot.executions.remove(exec_idx);
                        continue;
                    }
                }
            }
        }

        // Advance active dash if any
        if let Some(mut dash) = snapshot.executions[exec_idx].dash_state {
            let total_dist = dist_xy(dash.from_xy, dash.to_xy).max(1e-3);
            let old_xy = lerp_xy(dash.from_xy, dash.to_xy, dash.progress.min(1.0));
            dash.progress += (dash.speed_hex_per_sec * dt) / total_dist;
            let clamped = dash.progress.min(1.0);
            let new_xy = lerp_xy(dash.from_xy, dash.to_xy, clamped);
            snapshot.units[caster_id.index()].pos_xy = new_xy;

            if !dash.switched_hitbox && clamped >= config.hitbox_tile_switch_progress {
                let old_hitbox = snapshot.units[caster_id.index()].hitbox_tile;
                if old_hitbox != dash.to_tile {
                    clear_hitbox_slot(snapshot, old_hitbox, caster_id);
                    snapshot.units[caster_id.index()].hitbox_tile = dash.to_tile;
                    snapshot.hitbox_grid[dash.to_tile.index()] = Some(caster_id);
                    if snapshot
                        .buffs
                        .iter()
                        .any(|b| matches!(b.policy, StackingPolicy::DynamicAura { .. }))
                    {
                        for u in snapshot.units.as_mut_slice() {
                            if u.alive {
                                u.stats_dirty = true;
                            }
                        }
                    }
                }
                dash.switched_hitbox = true;
            }

            // Check enemy pass-through collisions (evaluating per-target formula & spell crit)
            let prog_id = snapshot.executions[exec_idx].program_id;
            let prog_can_crit = registry
                .get_program(prog_id)
                .is_some_and(|p| p.can_spell_crit);
            let caster_team = snapshot.units[caster_id.index()].team;
            let dmg_amp = snapshot.units[caster_id.index()].computed.dmg_amp;
            let weakness = snapshot.units[caster_id.index()].computed.weakness;
            let armor_ig = snapshot.units[caster_id.index()].computed.armor_ignore;
            let mr_ig = snapshot.units[caster_id.index()].computed.mr_ignore;
            let omnivamp = snapshot.units[caster_id.index()].computed.omnivamp;
            let primary_target = snapshot.units[caster_id.index()].target;
            let spell_crit_ok =
                prog_can_crit || snapshot.units[caster_id.index()].computed.spell_crit_sources > 0;

            let mut collided: FixedVec<(UnitId, f32), MAX_UNITS> = FixedVec::new();
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != caster_team
                    && u.untargetable != UntargetableState::UntargetableAll
                    && (dash.hit_mask & (1u64 << u.id.0)) == 0
                    && point_to_segment_dist_sq(u.pos_xy, old_xy, new_xy) <= 0.75 * 0.75
                {
                    let pass_raw = eval_formula(
                        &snapshot.units[caster_id.index()],
                        Some(u),
                        dash.pass_formula,
                    );
                    let _ = collided.try_push((u.id, pass_raw));
                }
            }

            for &(vid, pass_raw) in collided.as_slice() {
                dash.hit_mask |= 1u64 << vid.0;
                let (is_crit, crit_mult) = if spell_crit_ok {
                    roll_crit(snapshot, caster_id)
                } else {
                    (false, 1.0)
                };
                root_queue
                    .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                        victim: vid,
                        hit: HitSnapshot {
                            attacker_id: caster_id,
                            attacker_team: caster_team,
                            effect_id: dash.pass_effect_id,
                            damage_type: dash.pass_damage_type,
                            source_tag: DamageSourceTag::Spell,
                            raw_base_damage: pass_raw,
                            can_crit: spell_crit_ok,
                            is_crit,
                            crit_mult,
                            dmg_amp,
                            attacker_weakness: weakness,
                            armor_ignore: armor_ig,
                            mr_ignore: mr_ig,
                            omnivamp,
                            execute_threshold: None,
                            bypass_shields: false,
                            skip_vuln: false,
                            primary_target,
                            on_kill_reg: dash.on_kill_inc_reg.map(|r| (prog_id, r)),
                        },
                        is_periodic: false,
                    }))
                    .map_err(|_| SimError::BudgetExceeded {
                        tick: snapshot.tick,
                        time_sec: snapshot.time_sec,
                        kind: BudgetKind::FixedCapacity("causal_queue"),
                        depth: 0,
                        events_processed,
                    })?;
            }

            if dash.progress >= 1.0 {
                finalize_dash_landing(snapshot, caster_id, dash.to_tile, dash.to_xy);
                snapshot.executions[exec_idx].dash_state = None;
            } else {
                snapshot.executions[exec_idx].dash_state = Some(dash);
                exec_idx += 1;
                continue;
            }
        }

        if snapshot.executions[exec_idx].wait_timer > 0.0 {
            snapshot.executions[exec_idx].wait_timer =
                (snapshot.executions[exec_idx].wait_timer - dt).max(0.0);
        }

        let finished = execute_spell_step_stream(
            snapshot,
            registry,
            exec_idx,
            &mut root_queue,
            config,
        )?;
        if finished {
            // Defer removal until after Phase 5 causal queue drains so `on_kill_reg`
            // and `GrantManaFromReg` can read/update this execution's registers.
            snapshot.executions[exec_idx].pc = u16::MAX;
        }
        exec_idx += 1;
    }

    // Precompute execution bitmasks once before Phase 4 unit loop.
    let mut p4_has_exec_mask: u32 = 0;
    let mut p4_attack_locked_mask: u32 = 0;
    for e in snapshot.executions.as_slice() {
        let cidx = e.caster.index();
        if cidx < 32 {
            p4_has_exec_mask |= 1u32 << cidx;
            if e.lock_attack && e.pc != u16::MAX {
                p4_attack_locked_mask |= 1u32 << cidx;
            }
        }
    }

    // Check spell cast starts & basic attacks for phase4-alive units
    for i in 0..unit_count {
        if (phase4_alive_mask & (1u32 << i)) == 0 {
            continue;
        }
        let uid = UnitId(i as u16);
        if snapshot.units[i].cc_timer > 0.0 {
            continue;
        }

        let has_active_exec = (p4_has_exec_mask & (1u32 << i)) != 0;
        let attack_locked = (p4_attack_locked_mask & (1u32 << i)) != 0;

        // Spell cast start check: Idle movement and Idle/Backswing attack
        // (or Windup too when `config.cast_interrupts_windup == true`).
        let aa_ready_for_cast = config.cast_interrupts_windup
            || matches!(
                snapshot.units[i].aa_phase,
                AaPhase::Idle | AaPhase::Backswing { .. }
            );
        let can_interrupt_for_cast =
            matches!(snapshot.units[i].move_state, MoveState::Idle) && aa_ready_for_cast;
        let eff_max_mana = snapshot.units[i].effective_max_mana();
        if can_interrupt_for_cast
            && !has_active_exec
            && snapshot.units[i].mana_lock_timer <= 0.0
            && eff_max_mana > 0.0
            && snapshot.units[i].current_mana >= eff_max_mana
            && is_spell_range_satisfied(snapshot, i, registry, config)
        {
            if let Some(prog_id) = snapshot.units[i].spell_program {
                if let Some(prog) = registry.get_program(prog_id) {
                    let mana_lock_sec = prog.mana_lock_sec;
                    let lock_move = prog.lock_move;
                    let lock_attack = prog.lock_attack;
                    let cc_policy = prog.cc_policy;
                    snapshot.units[i].aa_phase = AaPhase::Idle;
                    snapshot.units[i].aa_latched_as = 0.0;
                    snapshot.units[i].current_mana = 0.0;
                    snapshot.units[i].mana_reave_pct = 0.0;
                    snapshot.units[i].mana_lock_timer = mana_lock_sec;
                    if snapshot.units[i].mana_lock_timer <= 0.0 {
                        flush_banked_mana(&mut snapshot.units[i]);
                    }
                    snapshot.units[i].spell_cast_count =
                        snapshot.units[i].spell_cast_count.saturating_add(1);
                    if snapshot.units[i].first_cast_time_sec.is_none() {
                        snapshot.units[i].first_cast_time_sec = Some(snapshot.time_sec);
                    }

                    let new_exec = AbilityExecution {
                        program_id: prog_id,
                        caster: uid,
                        pc: 0,
                        wait_timer: 0.0,
                        lock_move,
                        lock_attack,
                        cc_policy,
                        loop_counters: [0; 2],
                        unit_regs: [None; 4],
                        num_regs: [0.0; 4],
                        dash_state: None,
                    };
                    snapshot
                        .executions
                        .try_push(new_exec)
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("executions"),
                            depth: 0,
                            events_processed,
                        })?;
                    let new_idx = snapshot.executions.len() - 1;
                    let finished = execute_spell_step_stream(
                        snapshot,
                        registry,
                        new_idx,
                        &mut root_queue,
                        config,
                    )?;
                    if finished {
                        if config.min_spell_cast_lock_sec > 0.0 && (lock_move || lock_attack) {
                            snapshot.executions[new_idx].wait_timer =
                                config.min_spell_cast_lock_sec;
                        } else {
                            snapshot.executions[new_idx].pc = u16::MAX;
                        }
                    }

                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::FireTriggerEvent {
                            unit: uid,
                            event: TriggerEventKind::OnSpellCast,
                            other: snapshot.units[i].target,
                            source_tag: None,
                            damage_type: None,
                            trigger_idx: None,
                            is_periodic: false,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed,
                        })?;
                    continue;
                }
            }
        }

        // Basic attack progression (only when Idle movement, not attack-locked, and not Disarmed)
        let disarmed =
            snapshot.units[i].disarm_timer > 0.0 && !snapshot.units[i].computed.unstoppable;
        if attack_locked || disarmed || !matches!(snapshot.units[i].move_state, MoveState::Idle) {
            continue;
        }

        let live_as = snapshot.units[i].computed.attack_speed.max(1e-4);
        let attack_speed = if !config.scale_aa_on_as_change
            && !matches!(snapshot.units[i].aa_phase, AaPhase::Idle)
            && snapshot.units[i].aa_latched_as > 0.0
        {
            snapshot.units[i].aa_latched_as
        } else {
            live_as
        };
        let period = 1.0 / attack_speed;
        let windup_ratio = snapshot.units[i].base.attack_windup_ratio.clamp(0.05, 0.95);
        let windup_dur = (period * windup_ratio).max(1e-4);
        let backswing_dur = (period * (1.0 - windup_ratio)).max(1e-4);

        match snapshot.units[i].aa_phase {
            AaPhase::Idle => {
                if let Some(tid) = snapshot.units[i].target {
                    let valid = snapshot
                        .unit(tid)
                        .is_some_and(|t| {
                            is_valid_attack_target(&snapshot.units[i], t)
                                && is_in_range(&snapshot.units[i], t, config)
                        });
                    if valid {
                        snapshot.units[i].aa_latched_as = live_as;
                        root_queue
                            .try_push(CausalEvent::root(CausalEventKind::FireTriggerEvent {
                                unit: uid,
                                event: TriggerEventKind::OnBasicAttackStart,
                                other: Some(tid),
                                source_tag: None,
                                damage_type: None,
                                trigger_idx: None,
                                is_periodic: false,
                            }))
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("causal_queue"),
                                depth: 0,
                                events_processed,
                            })?;
                        let p = dt / windup_dur;
                        if p >= 1.0 {
                            fire_basic_attack(snapshot, i, tid, config, &mut root_queue, events_processed)?;
                            let excess_time = (p - 1.0) * windup_dur;
                            let bs_p = (excess_time / backswing_dur).min(0.999);
                            snapshot.units[i].aa_phase = AaPhase::Backswing { progress: bs_p };
                        } else {
                            snapshot.units[i].aa_phase = AaPhase::Windup {
                                progress: p,
                                target: tid,
                            };
                        }
                    }
                }
            }
            AaPhase::Windup { progress, target: tid } => {
                let valid = snapshot.unit(tid).is_some_and(|t| {
                    is_valid_attack_target(&snapshot.units[i], t)
                        && is_in_range(&snapshot.units[i], t, config)
                });
                if !valid || snapshot.units[i].target != Some(tid) {
                    snapshot.units[i].aa_phase = AaPhase::Idle;
                    snapshot.units[i].aa_latched_as = 0.0;
                } else {
                    let next_p = progress + dt / windup_dur;
                    if next_p >= 1.0 {
                        fire_basic_attack(snapshot, i, tid, config, &mut root_queue, events_processed)?;
                        let excess_time = (next_p - 1.0) * windup_dur;
                        let bs_p = (excess_time / backswing_dur).min(0.999);
                        snapshot.units[i].aa_phase = AaPhase::Backswing { progress: bs_p };
                    } else {
                        snapshot.units[i].aa_phase = AaPhase::Windup {
                            progress: next_p,
                            target: tid,
                        };
                    }
                }
            }
            AaPhase::Backswing { progress } => {
                let next_p = progress + dt / backswing_dur;
                if next_p >= 1.0 {
                    let excess_time = (next_p - 1.0) * backswing_dur;
                    snapshot.units[i].aa_phase = AaPhase::Idle;
                    snapshot.units[i].aa_latched_as = 0.0;
                    if let Some(tid) = snapshot.units[i].target {
                        let valid = snapshot.unit(tid).is_some_and(|t| {
                            is_valid_attack_target(&snapshot.units[i], t)
                                && is_in_range(&snapshot.units[i], t, config)
                        });
                        if valid && excess_time > 0.0 {
                            snapshot.units[i].aa_latched_as = live_as;
                            let (next_windup_dur, next_backswing_dur) =
                                if config.scale_aa_on_as_change {
                                    (windup_dur, backswing_dur)
                                } else {
                                    let next_period = 1.0 / live_as;
                                    (
                                        (next_period * windup_ratio).max(1e-4),
                                        (next_period * (1.0 - windup_ratio)).max(1e-4),
                                    )
                                };
                            root_queue
                                .try_push(CausalEvent::root(CausalEventKind::FireTriggerEvent {
                                    unit: uid,
                                    event: TriggerEventKind::OnBasicAttackStart,
                                    other: Some(tid),
                                    source_tag: None,
                                    damage_type: None,
                                    trigger_idx: None,
                                    is_periodic: false,
                                }))
                                .map_err(|_| SimError::BudgetExceeded {
                                    tick: snapshot.tick,
                                    time_sec: snapshot.time_sec,
                                    kind: BudgetKind::FixedCapacity("causal_queue"),
                                    depth: 0,
                                    events_processed,
                                })?;
                            let p = excess_time / next_windup_dur;
                            if p >= 1.0 {
                                fire_basic_attack(
                                    snapshot,
                                    i,
                                    tid,
                                    config,
                                    &mut root_queue,
                                    events_processed,
                                )?;
                                let rem = (p - 1.0) * next_windup_dur;
                                let bs_p = (rem / next_backswing_dur).min(0.999);
                                snapshot.units[i].aa_phase = AaPhase::Backswing { progress: bs_p };
                            } else {
                                snapshot.units[i].aa_phase = AaPhase::Windup {
                                    progress: p,
                                    target: tid,
                                };
                            }
                        }
                    }
                } else {
                    snapshot.units[i].aa_phase = AaPhase::Backswing { progress: next_p };
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 5: Projectile Stepping & DFS Causal Event Resolution
    // -------------------------------------------------------------------------
    let mut p_idx = 0usize;
    while p_idx < snapshot.projectiles.len() {
        let mut proj = snapshot.projectiles[p_idx];
        if proj.homing {
            let valid = proj.target.is_some_and(|tid| {
                snapshot.unit(tid).is_some_and(|t| {
                    t.alive
                        && !t.pending_death
                        && t.untargetable != UntargetableState::UntargetableAll
                })
            });
            if !valid {
                // Homing projectile fizzles when target dies or becomes UntargetableAll.
                snapshot.projectiles.remove(p_idx);
                continue;
            }
            if let Some(tid) = proj.target {
                proj.target_pos_xy = snapshot.units[tid.index()].pos_xy;
            }
        }

        let dx = proj.target_pos_xy.0 - proj.pos_xy.0;
        let dy = proj.target_pos_xy.1 - proj.pos_xy.1;
        let dist = (dx * dx + dy * dy).sqrt();
        let step_dist = proj.speed_hex_per_sec * dt;

        if dist <= step_dist || dist <= 1e-4 {
            // Arrived!
            if let Some(aoe_r) = proj.aoe_radius_hex {
                let r_sq = aoe_r * aoe_r;
                for u in snapshot.units.as_slice() {
                    if u.alive
                        && !u.pending_death
                        && u.team != proj.hit.attacker_team
                        && u.untargetable != UntargetableState::UntargetableAll
                    {
                        let ux = u.pos_xy.0 - proj.target_pos_xy.0;
                        let uy = u.pos_xy.1 - proj.target_pos_xy.1;
                        if ux * ux + uy * uy <= r_sq {
                            root_queue
                                .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                                    victim: u.id,
                                    hit: proj.hit,
                                    is_periodic: false,
                                }))
                                .map_err(|_| SimError::BudgetExceeded {
                                    tick: snapshot.tick,
                                    time_sec: snapshot.time_sec,
                                    kind: BudgetKind::FixedCapacity("causal_queue"),
                                    depth: 0,
                                    events_processed,
                                })?;
                        }
                    }
                }
            } else if let Some(tid) = proj.target {
                let valid_hit = snapshot.unit(tid).is_some_and(|t| {
                    t.alive
                        && !t.pending_death
                        && t.untargetable != UntargetableState::UntargetableAll
                });
                if valid_hit {
                    root_queue
                        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                            victim: tid,
                            hit: proj.hit,
                            is_periodic: false,
                        }))
                        .map_err(|_| SimError::BudgetExceeded {
                            tick: snapshot.tick,
                            time_sec: snapshot.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_queue"),
                            depth: 0,
                            events_processed,
                        })?;
                }
            }
            snapshot.projectiles.remove(p_idx);
        } else {
            let t = step_dist / dist;
            proj.pos_xy = lerp_xy(proj.pos_xy, proj.target_pos_xy, t);
            snapshot.projectiles[p_idx] = proj;
            p_idx += 1;
        }
    }

    drain_causal_queue_with_registry(
        snapshot,
        Some(registry),
        &mut root_queue,
        config,
        trace,
        &mut events_processed,
    )?;

    // Prune spell executions that completed during Phase 4 after causal kill/refund hooks ran.
    snapshot.executions.retain(|e| e.pc != u16::MAX);

    // -------------------------------------------------------------------------
    // Phase 6: PendingDeath Cleanup & Win / Hard-Timeout Draw Check
    // -------------------------------------------------------------------------
    for i in 0..unit_count {
        if snapshot.units[i].pending_death {
            let uid = UnitId(i as u16);
            let res_tile = snapshot.units[i].reserved_tile;
            let hit_tile = snapshot.units[i].hitbox_tile;
            snapshot.units[i].alive = false;
            snapshot.units[i].pending_death = false;
            snapshot.units[i].banked_mana = 0.0;
            snapshot.reserved_mask &= !res_tile.bit();
            clear_hitbox_slot(snapshot, hit_tile, uid);
            for b in snapshot.buffs.as_slice() {
                if b.source == uid && matches!(b.policy, StackingPolicy::DynamicAura { .. }) {
                    if let Some(target_u) = snapshot.units.get_mut(b.target.index()) {
                        target_u.stats_dirty = true;
                    }
                }
            }
            snapshot.buffs.retain(|b| {
                b.target != uid
                    && !(b.source == uid && matches!(b.policy, StackingPolicy::DynamicAura { .. }))
            });
            snapshot.executions.retain(|e| e.caster != uid);
            snapshot.zones.retain(|z| z.source != uid);
        }
    }

    recompute_dirty_units(snapshot, config);

    let mut blue_alive = 0u8;
    let mut red_alive = 0u8;
    let mut blue_non_summon = 0u8;
    let mut red_non_summon = 0u8;

    for u in snapshot.units.as_slice() {
        if u.alive {
            match u.team {
                Team::Blue => {
                    blue_alive += 1;
                    if !u.is_summon {
                        blue_non_summon += 1;
                    }
                }
                Team::Red => {
                    red_alive += 1;
                    if !u.is_summon {
                        red_non_summon += 1;
                    }
                }
            }
        }
    }

    let winner = if blue_alive == 0 && red_alive == 0 {
        Some(CombatWinner::Draw)
    } else if red_alive == 0 {
        Some(CombatWinner::Blue)
    } else if blue_alive == 0 {
        Some(CombatWinner::Red)
    } else if snapshot.time_sec >= config.hard_timeout_sec {
        Some(CombatWinner::Draw)
    } else {
        None
    };

    if let Some(winner) = winner {
        // 18.7: Clear banked_mana at combat end so it never leaks across rounds.
        for u in snapshot.units.as_mut_slice() {
            u.banked_mana = 0.0;
        }
        let mut unit_deltas = FixedVec::new();
        for u in snapshot.units.as_slice() {
            let _ = unit_deltas.try_push(UnitPostCombatDelta {
                unit_id: u.id,
                team: u.team,
                champion_uid: u.uid,
                survived: u.alive,
                is_summon: u.is_summon,
                remaining_hp: if u.alive { u.current_hp.max(0.0) } else { 0.0 },
                first_cast_time_sec: u.first_cast_time_sec,
                spell_cast_count: u.spell_cast_count,
                damage_dealt: u.damage_dealt,
                phy_dmg_dealt: u.phy_dmg_dealt,
                mag_dmg_dealt: u.mag_dmg_dealt,
                true_dmg_dealt: u.true_dmg_dealt,
                damage_blocked: u.damage_blocked,
                damage_taken: u.damage_taken,
                healing_done: u.healing_done,
                shielding_done: u.shielding_done,
                shield_absorbed_done: u.shield_absorbed_done,
                shield_absorbed_taken: u.shield_absorbed_taken,
                kills: u.kills,
                permanent_stacks_gained: u.permanent_stacks_gained,
            });
        }
        return Ok(Some(CombatOutcomeSummary {
            winner,
            duration_sec: snapshot.time_sec,
            surviving_non_summon_count: [blue_non_summon, red_non_summon],
            unit_deltas,
            economy_events: snapshot.economy_events.clone(),
            quest_counters: snapshot.quest_counters.clone(),
        }));
    }

    Ok(None)
}

fn fire_basic_attack(
    snapshot: &mut CombatSnapshot,
    attacker_idx: usize,
    target_id: UnitId,
    config: &SimConfig,
    root_queue: &mut FixedVec<CausalEvent, MAX_CAUSAL_QUEUE>,
    events_processed: u32,
) -> Result<(), SimError> {
    let attacker_id = UnitId(attacker_idx as u16);
    if config.mana_on_attack_timing == ManaOnAttackTiming::OnAttackFire {
        let mana_gain = snapshot.units[attacker_idx].base.mana_on_attack;
        grant_active_mana(&mut snapshot.units[attacker_idx], mana_gain, true, config);
    }

    // Blinded basic attacks still swing and grant swing mana, but miss for 0 damage.
    if snapshot.units[attacker_idx].blind_timer > 0.0
        && !snapshot.units[attacker_idx].computed.unstoppable
    {
        return Ok(());
    }

    let emp_active = snapshot.units[attacker_idx].emp_timer > 0.0
        || snapshot.units[attacker_idx].emp_attacks_left > 0;
    let (emp_extra, emp_aa_mult, emp_dt, emp_formula) = if emp_active {
        let extra = snapshot.units[attacker_idx].emp_extra_targets;
        let aa_mult = snapshot.units[attacker_idx].emp_aa_mult;
        let dt = snapshot.units[attacker_idx].emp_damage_type;
        let fm = snapshot.units[attacker_idx].emp_bonus_formula;
        if snapshot.units[attacker_idx].emp_attacks_left > 0 {
            snapshot.units[attacker_idx].emp_attacks_left -= 1;
            if snapshot.units[attacker_idx].emp_attacks_left == 0 {
                snapshot.units[attacker_idx].emp_timer = 0.0;
                snapshot.units[attacker_idx].emp_extra_targets = 0;
                snapshot.units[attacker_idx].emp_aa_mult = 1.0;
                snapshot.units[attacker_idx].emp_bonus_formula = DamageFormula::default();
            }
        }
        (extra, aa_mult, dt, fm)
    } else {
        (0, 1.0, DamageType::Magic, DamageFormula::default())
    };

    let mut targets: FixedVec<UnitId, 8> = FixedVec::new();
    let _ = targets.try_push(target_id);
    if emp_extra > 0 {
        let atk_team = snapshot.units[attacker_idx].team;
        let primary_xy = snapshot
            .unit(target_id)
            .map_or(snapshot.units[attacker_idx].pos_xy, |t| t.pos_xy);
        let mut extras: FixedVec<(f32, UnitId), MAX_UNITS> = FixedVec::new();
        for u in snapshot.units.as_slice() {
            if u.id != target_id
                && u.alive
                && !u.pending_death
                && u.team != atk_team
                && u.untargetable == UntargetableState::Targetable
            {
                let d = dist_xy(primary_xy, u.pos_xy);
                if d <= 3.5 || is_in_range(&snapshot.units[attacker_idx], u, config) {
                    let _ = extras.try_push((d, u.id));
                }
            }
        }
        extras
            .as_mut_slice()
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, eid) in extras.as_slice().iter().take((emp_extra as usize).min(7)) {
            let _ = targets.try_push(eid);
        }
    }

    for &victim_id in targets.as_slice() {
        let (is_crit, crit_mult) = roll_crit(snapshot, attacker_id);
        let attacker = &snapshot.units[attacker_idx];
        let bonus_raw = if emp_active {
            eval_formula(attacker, snapshot.unit(victim_id), emp_formula).max(0.0)
        } else {
            0.0
        };
        let replace_with_emp = emp_active && emp_aa_mult <= 0.0 && bonus_raw > 0.0;
        let same_channel_bonus = if !replace_with_emp && bonus_raw > 0.0 && emp_dt == attacker.base.aa_damage_type {
            bonus_raw
        } else {
            0.0
        };
        let (hit_dt, hit_raw) = if replace_with_emp {
            (emp_dt, bonus_raw)
        } else {
            (
                attacker.base.aa_damage_type,
                attacker.computed.ad * emp_aa_mult + same_channel_bonus,
            )
        };
        let hit = HitSnapshot {
            attacker_id,
            attacker_team: attacker.team,
            effect_id: if victim_id == target_id {
                EffectId(0)
            } else {
                EffectId(1)
            },
            damage_type: hit_dt,
            source_tag: DamageSourceTag::BasicAttack,
            raw_base_damage: hit_raw,
            can_crit: true,
            is_crit,
            crit_mult,
            dmg_amp: attacker.computed.dmg_amp,
            attacker_weakness: attacker.computed.weakness,
            armor_ignore: attacker.computed.armor_ignore,
            mr_ignore: attacker.computed.mr_ignore,
            omnivamp: attacker.computed.omnivamp,
            execute_threshold: None,
            bypass_shields: false,
            skip_vuln: false,
            primary_target: Some(target_id),
            on_kill_reg: None,
        };

        let proj_speed = attacker.base.aa_projectile_speed_hex;
        let start_xy = attacker.pos_xy;
        if let Some(speed) = proj_speed {
            let target_xy = snapshot.unit(victim_id).map_or(start_xy, |t| t.pos_xy);
            let seq = snapshot.alloc_seq();
            snapshot
                .projectiles
                .try_push(Projectile {
                    id: seq,
                    target: Some(victim_id),
                    target_pos_xy: target_xy,
                    pos_xy: start_xy,
                    speed_hex_per_sec: speed.max(0.1),
                    homing: true,
                    aoe_radius_hex: None,
                    hit,
                })
                .map_err(|_| SimError::BudgetExceeded {
                    tick: snapshot.tick,
                    time_sec: snapshot.time_sec,
                    kind: BudgetKind::FixedCapacity("projectiles"),
                    depth: 0,
                    events_processed,
                })?;
        } else {
            root_queue
                .try_push(CausalEvent::root(CausalEventKind::DamageHit {
                    victim: victim_id,
                    hit,
                    is_periodic: false,
                }))
                .map_err(|_| SimError::BudgetExceeded {
                    tick: snapshot.tick,
                    time_sec: snapshot.time_sec,
                    kind: BudgetKind::FixedCapacity("causal_queue"),
                    depth: 0,
                    events_processed,
                })?;
        }

        // Separate-channel empowered bonus rider (e.g. True bolt on Physical AA).
        if !replace_with_emp && bonus_raw > 0.0 && same_channel_bonus == 0.0 {
            let attacker = &snapshot.units[attacker_idx];
            let rider_can_crit = attacker.computed.spell_crit_sources > 0;
            let rider_hit = HitSnapshot {
                attacker_id,
                attacker_team: attacker.team,
                effect_id: EffectId(2),
                damage_type: emp_dt,
                source_tag: DamageSourceTag::Spell,
                raw_base_damage: bonus_raw,
                can_crit: rider_can_crit,
                is_crit: rider_can_crit && is_crit,
                crit_mult: if rider_can_crit { crit_mult } else { 1.0 },
                dmg_amp: attacker.computed.dmg_amp,
                attacker_weakness: attacker.computed.weakness,
                armor_ignore: attacker.computed.armor_ignore,
                mr_ignore: attacker.computed.mr_ignore,
                omnivamp: attacker.computed.omnivamp,
                execute_threshold: None,
                bypass_shields: false,
                skip_vuln: false,
                primary_target: Some(target_id),
                on_kill_reg: None,
            };
            let _ = root_queue.try_push(CausalEvent::root(CausalEventKind::DamageHit {
                victim: victim_id,
                hit: rider_hit,
                is_periodic: false,
            }));
        }
    }
    Ok(())
}

/// Runs a full combat from initial `CombatSnapshot` to completion or `SimError`.
pub fn run_combat(
    snapshot: &mut CombatSnapshot,
    registry: &AbilityRegistry,
    config: &SimConfig,
    mut trace: Option<&mut CombatTrace>,
) -> Result<CombatOutcomeSummary, SimError> {
    snapshot.validate(config)?;
    loop {
        if let Some(outcome) = step_tick(snapshot, registry, config, trace.as_deref_mut())? {
            return Ok(outcome);
        }
    }
}

// =============================================================================
// Deterministic Bit-Exact Hashing (FNV-1a 64-bit)
// =============================================================================

#[inline]
fn fnv_u64(hash: &mut u64, val: u64) {
    for b in val.to_le_bytes() {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

#[inline]
fn fnv_f32(hash: &mut u64, val: f32) {
    let bits = if val == 0.0 { 0.0_f32.to_bits() } else { val.to_bits() };
    fnv_u64(hash, bits as u64);
}

/// Computes a deterministic 64-bit hash over the full `CombatSnapshot` state.
pub fn state_hash(snapshot: &CombatSnapshot) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    fnv_u64(&mut h, snapshot.tick as u64);
    fnv_f32(&mut h, snapshot.time_sec);
    fnv_u64(&mut h, snapshot.match_seed);
    fnv_u64(&mut h, snapshot.next_seq as u64);
    fnv_u64(&mut h, snapshot.overtime_stacks as u64);
    fnv_u64(&mut h, snapshot.combat_started_fired as u64);
    fnv_u64(&mut h, snapshot.team_execute_budget[0] as u64);
    fnv_u64(&mut h, snapshot.team_execute_budget[1] as u64);
    fnv_f32(&mut h, snapshot.team_execute_threshold[0]);
    fnv_f32(&mut h, snapshot.team_execute_threshold[1]);
    fnv_u64(&mut h, snapshot.reserved_mask);
    for slot in snapshot.hitbox_grid {
        fnv_u64(&mut h, slot.map_or(u64::MAX, |u| u.0 as u64));
    }
    fnv_u64(&mut h, snapshot.units.len() as u64);
    for u in snapshot.units.as_slice() {
        fnv_u64(&mut h, u.id.0 as u64);
        fnv_u64(&mut h, u.uid);
        fnv_u64(&mut h, u.alive as u64);
        fnv_u64(&mut h, u.pending_death as u64);
        fnv_u64(&mut h, u.reserved_tile.0 as u64);
        fnv_u64(&mut h, u.hitbox_tile.0 as u64);
        fnv_f32(&mut h, u.pos_xy.0);
        fnv_f32(&mut h, u.pos_xy.1);
        match u.move_state {
            MoveState::Idle => fnv_u64(&mut h, 0),
            MoveState::Moving {
                from_tile,
                to_tile,
                progress,
                switched_hitbox,
            } => {
                fnv_u64(&mut h, 1);
                fnv_u64(&mut h, from_tile.0 as u64);
                fnv_u64(&mut h, to_tile.0 as u64);
                fnv_f32(&mut h, progress);
                fnv_u64(&mut h, switched_hitbox as u64);
            }
        }
        match u.aa_phase {
            AaPhase::Idle => fnv_u64(&mut h, 0),
            AaPhase::Windup { progress, target } => {
                fnv_u64(&mut h, 1);
                fnv_f32(&mut h, progress);
                fnv_u64(&mut h, target.0 as u64);
            }
            AaPhase::Backswing { progress } => {
                fnv_u64(&mut h, 2);
                fnv_f32(&mut h, progress);
            }
        }
        fnv_u64(
            &mut h,
            match u.untargetable {
                UntargetableState::Targetable => 0,
                UntargetableState::UntargetableByAttack => 1,
                UntargetableState::UntargetableAll => 2,
            },
        );
        fnv_f32(&mut h, u.current_hp);
        fnv_f32(&mut h, u.current_mana);
        fnv_f32(&mut h, u.banked_mana);
        fnv_f32(&mut h, u.mana_lock_timer);
        fnv_f32(&mut h, u.cc_timer);
        fnv_f32(&mut h, u.taunt_timer);
        fnv_f32(&mut h, u.disarm_timer);
        fnv_f32(&mut h, u.blind_timer);
        fnv_f32(&mut h, u.mana_reave_pct);
        fnv_f32(&mut h, u.emp_timer);
        fnv_u64(&mut h, u.emp_attacks_left as u64);
        fnv_f32(&mut h, u.emp_aa_mult);
        fnv_f32(&mut h, u.damage_output_mult);
        fnv_u64(&mut h, u.ricochet_count as u64);
        fnv_f32(&mut h, u.ricochet_dmg_ratio);
        fnv_f32(&mut h, u.bleed_pool);
        fnv_f32(&mut h, u.bleed_timer);
        fnv_f32(&mut h, u.aa_latched_as);
        fnv_u64(&mut h, u.spell_cast_count as u64);
        match u.first_cast_time_sec {
            Some(t) => {
                fnv_u64(&mut h, 1);
                fnv_f32(&mut h, t);
            }
            None => fnv_u64(&mut h, 0),
        }
        fnv_u64(&mut h, u.target.map_or(u64::MAX, |t| t.0 as u64));
        fnv_f32(&mut h, u.damage_dealt);
        fnv_f32(&mut h, u.phy_dmg_dealt);
        fnv_f32(&mut h, u.mag_dmg_dealt);
        fnv_f32(&mut h, u.true_dmg_dealt);
        fnv_f32(&mut h, u.damage_blocked);
        fnv_f32(&mut h, u.damage_taken);
        fnv_f32(&mut h, u.healing_done);
        fnv_f32(&mut h, u.shielding_done);
        fnv_f32(&mut h, u.shield_absorbed_done);
        fnv_f32(&mut h, u.shield_absorbed_taken);
        fnv_u64(&mut h, u.kills as u64);
        fnv_u64(&mut h, u.permanent_stacks_gained as u64);
        fnv_u64(&mut h, u.crit_counter);
        fnv_u64(&mut h, u.target_counter);
        fnv_u64(&mut h, u.effect_counter);
    }
    fnv_u64(&mut h, snapshot.buffs.len() as u64);
    for b in snapshot.buffs.as_slice() {
        fnv_u64(&mut h, b.id as u64);
        fnv_u64(&mut h, b.effect_id.0 as u64);
        fnv_u64(&mut h, b.source.0 as u64);
        fnv_u64(&mut h, b.target.0 as u64);
        fnv_u64(&mut h, b.stacks as u64);
        fnv_f32(&mut h, b.remaining_sec);
        fnv_u64(&mut h, b.is_permanent as u64);
        match b.kind {
            BuffKind::Stat(m) => {
                fnv_u64(&mut h, 1);
                fnv_u64(&mut h, m.kind as u64);
                fnv_f32(&mut h, m.value);
            }
            BuffKind::Shield { amount } => {
                fnv_u64(&mut h, 2);
                fnv_f32(&mut h, amount);
            }
            BuffKind::CrowdControl => fnv_u64(&mut h, 3),
            BuffKind::Taunt => fnv_u64(&mut h, 7),
            BuffKind::Disarm => fnv_u64(&mut h, 8),
            BuffKind::Blind => fnv_u64(&mut h, 9),
            BuffKind::ManaReave { pct } => {
                fnv_u64(&mut h, 10);
                fnv_f32(&mut h, pct);
            }
            BuffKind::Burn { dps_pct_max_hp } => {
                fnv_u64(&mut h, 4);
                fnv_f32(&mut h, dps_pct_max_hp);
            }
            BuffKind::GrievousWounds { ratio } => {
                fnv_u64(&mut h, 5);
                fnv_f32(&mut h, ratio);
            }
            BuffKind::Untargetable(st) => {
                fnv_u64(&mut h, 6);
                fnv_u64(&mut h, st as u64);
            }
        }
    }
    fnv_u64(&mut h, snapshot.projectiles.len() as u64);
    for p in snapshot.projectiles.as_slice() {
        fnv_u64(&mut h, p.id as u64);
        fnv_u64(&mut h, p.target.map_or(u64::MAX, |t| t.0 as u64));
        fnv_f32(&mut h, p.pos_xy.0);
        fnv_f32(&mut h, p.pos_xy.1);
        fnv_f32(&mut h, p.target_pos_xy.0);
        fnv_f32(&mut h, p.target_pos_xy.1);
        fnv_f32(&mut h, p.hit.raw_base_damage);
    }
    fnv_u64(&mut h, snapshot.zones.len() as u64);
    for z in snapshot.zones.as_slice() {
        fnv_u64(&mut h, z.id as u64);
        fnv_u64(&mut h, z.source.0 as u64);
        fnv_f32(&mut h, z.remaining_sec);
        fnv_f32(&mut h, z.tick_accum);
        fnv_f32(&mut h, z.center_xy.0);
        fnv_f32(&mut h, z.center_xy.1);
    }
    fnv_u64(&mut h, snapshot.executions.len() as u64);
    for e in snapshot.executions.as_slice() {
        fnv_u64(&mut h, e.program_id.0 as u64);
        fnv_u64(&mut h, e.caster.0 as u64);
        fnv_u64(&mut h, e.pc as u64);
        fnv_f32(&mut h, e.wait_timer);
        for &r in &e.num_regs {
            fnv_f32(&mut h, r);
        }
        if let Some(d) = e.dash_state {
            fnv_u64(&mut h, 1);
            fnv_u64(&mut h, d.to_tile.0 as u64);
            fnv_f32(&mut h, d.progress);
            fnv_u64(&mut h, d.hit_mask);
        } else {
            fnv_u64(&mut h, 0);
        }
    }
    fnv_u64(&mut h, snapshot.icd_table.len() as u64);
    for icd in snapshot.icd_table.as_slice() {
        fnv_u64(&mut h, icd.effect_id.0 as u64);
        fnv_u64(&mut h, icd.caster.0 as u64);
        fnv_u64(&mut h, icd.target.0 as u64);
        fnv_f32(&mut h, icd.remaining_sec);
        fnv_u64(&mut h, icd.periodic_only as u64);
    }
    fnv_u64(&mut h, snapshot.economy_events.len() as u64);
    for ev in snapshot.economy_events.as_slice() {
        fnv_u64(&mut h, ev.team as u64);
        fnv_u64(&mut h, ev.source_unit.0 as u64);
        fnv_u64(&mut h, ev.kind_code as u64);
        fnv_u64(&mut h, ev.amount as u64);
    }
    fnv_u64(&mut h, snapshot.quest_counters.len() as u64);
    for q in snapshot.quest_counters.as_slice() {
        fnv_u64(&mut h, q.team as u64);
        fnv_u64(&mut h, q.quest_id as u64);
        fnv_u64(&mut h, q.delta as u64);
    }
    h
}

/// Computes a deterministic 64-bit hash over a `CombatOutcomeSummary`.
pub fn outcome_hash(outcome: &CombatOutcomeSummary) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    fnv_u64(&mut h, outcome.winner as u64);
    fnv_f32(&mut h, outcome.duration_sec);
    fnv_u64(&mut h, outcome.surviving_non_summon_count[0] as u64);
    fnv_u64(&mut h, outcome.surviving_non_summon_count[1] as u64);
    fnv_u64(&mut h, outcome.unit_deltas.len() as u64);
    for d in outcome.unit_deltas.as_slice() {
        fnv_u64(&mut h, d.unit_id.0 as u64);
        fnv_u64(&mut h, d.survived as u64);
        fnv_u64(&mut h, d.is_summon as u64);
        fnv_u64(&mut h, d.spell_cast_count as u64);
        fnv_f32(&mut h, d.damage_dealt);
        fnv_f32(&mut h, d.phy_dmg_dealt);
        fnv_f32(&mut h, d.mag_dmg_dealt);
        fnv_f32(&mut h, d.true_dmg_dealt);
        fnv_f32(&mut h, d.damage_blocked);
        fnv_f32(&mut h, d.damage_taken);
        fnv_f32(&mut h, d.healing_done);
        fnv_f32(&mut h, d.shielding_done);
        fnv_f32(&mut h, d.shield_absorbed_done);
        fnv_f32(&mut h, d.shield_absorbed_taken);
        fnv_u64(&mut h, d.kills as u64);
        fnv_u64(&mut h, d.permanent_stacks_gained as u64);
    }
    fnv_u64(&mut h, outcome.economy_events.len() as u64);
    for ev in outcome.economy_events.as_slice() {
        fnv_u64(&mut h, ev.team as u64);
        fnv_u64(&mut h, ev.source_unit.0 as u64);
        fnv_u64(&mut h, ev.kind_code as u64);
        fnv_u64(&mut h, ev.amount as u64);
    }
    fnv_u64(&mut h, outcome.quest_counters.len() as u64);
    for q in outcome.quest_counters.as_slice() {
        fnv_u64(&mut h, q.team as u64);
        fnv_u64(&mut h, q.quest_id as u64);
        fnv_u64(&mut h, q.delta as u64);
    }
    h
}
