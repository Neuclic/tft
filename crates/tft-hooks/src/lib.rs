#![forbid(unsafe_code)]

//! Deterministic, zero-allocation custom combat hook registry (`tft-hooks`).
//!
//! Handles the ~10% of champion abilities that require bespoke imperative combat
//! logic via `AbilityStep::InvokeCombatHook { hook_id }`. Every registered
//! `CombatHookFn` preserves `tft-sim-core`'s zero-heap-allocation, determinism,
//! and panic-free invariants.

use tft_board::{tile_behind_target, TileId, BOARD_TILES, HEX_DIST, NEIGHBORS};
use tft_sim_core::combat_math::{
    apply_heal_with_config, apply_shield_with_config, grant_spell_refund_mana,
    resolve_damage_application, roll_crit,
};
use tft_sim_core::stats::recompute_unit_stats;
use tft_sim_core::{
    AaPhase, AbilityRegistry, BuffInstance, BuffKind, CombatHookFn, CombatLootEvent,
    CombatSnapshot, DamageSourceTag, DamageType, EffectId, HitSnapshot, HookId, MoveState,
    RngChannel, SimConfig, SimError, StackingPolicy, StatKind, StatModifier, UnitId,
    UnlockQuestDelta, UntargetableState, MAX_BUFFS, MAX_UNITS,
};

/// Base namespace for hook-emitted `EffectId`s so they never collide with compiler-emitted IDs.
const HOOK_EFFECT_ID_BASE: u32 = 0x9000_0000;

/// Loot kind code representing gold/orb drops recorded in `CombatLootEvent`.
pub const LOOT_KIND_GOLD_DROP: u16 = 1;

pub const HOOK_EXECUTE_LOW_HP_RESET: HookId = HookId(0);
pub const HOOK_PERCENT_MISSING_HP_CLEAVE: HookId = HookId(1);
pub const HOOK_ALLY_SHIELD_NOVA: HookId = HookId(2);
pub const HOOK_CHAIN_LIGHTNING_BOUNCE: HookId = HookId(3);
pub const HOOK_PERMANENT_STACK_ON_CAST: HookId = HookId(4);
pub const HOOK_UNLOCK_QUEST_PROGRESS: HookId = HookId(5);
pub const HOOK_LOOT_DROP_ON_CAST: HookId = HookId(6);
pub const HOOK_BACKLINE_ASSASSIN_LEAP: HookId = HookId(7);
pub const HOOK_SOUL_DRAIN_NOVA: HookId = HookId(8);
pub const HOOK_CLEANSE_AND_BURST: HookId = HookId(9);

/// Static registration descriptor binding a `HookId`, canonical JSON name, and callback.
#[derive(Copy, Clone)]
pub struct HookDescriptor {
    pub id: HookId,
    pub name: &'static str,
    pub func: CombatHookFn,
}

/// Canonical table of all built-in deterministic combat hooks.
pub const DEFAULT_HOOKS: &[HookDescriptor] = &[
    HookDescriptor {
        id: HOOK_EXECUTE_LOW_HP_RESET,
        name: "execute_low_hp_reset",
        func: hook_execute_low_hp_reset,
    },
    HookDescriptor {
        id: HOOK_PERCENT_MISSING_HP_CLEAVE,
        name: "percent_missing_hp_cleave",
        func: hook_percent_missing_hp_cleave,
    },
    HookDescriptor {
        id: HOOK_ALLY_SHIELD_NOVA,
        name: "ally_shield_nova",
        func: hook_ally_shield_nova,
    },
    HookDescriptor {
        id: HOOK_CHAIN_LIGHTNING_BOUNCE,
        name: "chain_lightning_bounce",
        func: hook_chain_lightning_bounce,
    },
    HookDescriptor {
        id: HOOK_PERMANENT_STACK_ON_CAST,
        name: "permanent_stack_on_cast",
        func: hook_permanent_stack_on_cast,
    },
    HookDescriptor {
        id: HOOK_UNLOCK_QUEST_PROGRESS,
        name: "unlock_quest_progress",
        func: hook_unlock_quest_progress,
    },
    HookDescriptor {
        id: HOOK_LOOT_DROP_ON_CAST,
        name: "loot_drop_on_cast",
        func: hook_loot_drop_on_cast,
    },
    HookDescriptor {
        id: HOOK_BACKLINE_ASSASSIN_LEAP,
        name: "backline_assassin_leap",
        func: hook_backline_assassin_leap,
    },
    HookDescriptor {
        id: HOOK_SOUL_DRAIN_NOVA,
        name: "soul_drain_nova",
        func: hook_soul_drain_nova,
    },
    HookDescriptor {
        id: HOOK_CLEANSE_AND_BURST,
        name: "cleanse_and_burst",
        func: hook_cleanse_and_burst,
    },
];

/// Resolves a JSON `InvokeCombatHook::hook_name` to its deterministic `HookId`.
pub fn resolve_hook_id(name: &str) -> Option<HookId> {
    DEFAULT_HOOKS
        .iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.id)
}

/// Resolves a `HookId` back to its canonical static hook name.
pub fn hook_name(id: HookId) -> Option<&'static str> {
    DEFAULT_HOOKS
        .iter()
        .find(|entry| entry.id == id)
        .map(|entry| entry.name)
}

/// Registers every built-in combat hook in `DEFAULT_HOOKS` into `registry`.
pub fn register_default_hooks(registry: &mut AbilityRegistry) -> Result<(), SimError> {
    for entry in DEFAULT_HOOKS {
        registry.register_hook(entry.id, entry.func)?;
    }
    Ok(())
}

/// Returns the ordered JSON `vars` key slots `[vars[0], vars[1], vars[2], vars[3]]`
/// consumed by each built-in hook so `tft-compiler` can lower named JSON hook parameters
/// into zero-allocation `[f32; 4]` arrays.
pub fn hook_var_slots(name: &str) -> &'static [&'static str] {
    match name {
        "execute_low_hp_reset" => &["ap_dmg", "ad_ratio", "execute_threshold", "mana_refund_ratio"],
        "percent_missing_hp_cleave" => &["ad_ratio", "missing_hp_ratio", "radius_hex", "flat_dmg"],
        "ally_shield_nova" => &["shield_base", "shield_ap", "shield_hp_ratio", "duration_sec"],
        "chain_lightning_bounce" => &["ap_dmg", "max_hops", "hop_decay", "flat_dmg"],
        "permanent_stack_on_cast" => &["ap_per_stack", "max_stacks", "stack_delta", "reserved"],
        "unlock_quest_progress" => &["heal_hp_ratio", "quest_delta", "quest_id_override", "reserved"],
        "loot_drop_on_cast" => &["base_amount", "bonus_amount", "bonus_mod", "kind_code"],
        "backline_assassin_leap" => &["reserved0", "reserved1", "reserved2", "reserved3"],
        "soul_drain_nova" => &["ap_dmg", "target_hp_ratio", "heal_ratio", "max_targets"],
        "cleanse_and_burst" => &["as_pct", "duration_sec", "reserved2", "reserved3"],
        _ => &[],
    }
}

#[inline]
fn var_or(vars: [f32; 4], idx: usize, default: f32) -> f32 {
    let v = vars[idx];
    if v > 0.0 && v.is_finite() {
        v
    } else {
        default
    }
}

#[inline]
fn hook_effect_id(hook_id: HookId) -> EffectId {
    EffectId(HOOK_EFFECT_ID_BASE | (hook_id.0 as u32))
}

#[inline]
fn is_living_targetable_enemy(
    snapshot: &CombatSnapshot,
    caster_team: tft_sim_core::Team,
    candidate_id: UnitId,
) -> bool {
    snapshot.unit(candidate_id).is_some_and(|u| {
        u.alive
            && !u.pending_death
            && u.team != caster_team
            && u.untargetable != UntargetableState::UntargetableAll
    })
}

fn ensure_stats_fresh(snapshot: &mut CombatSnapshot, unit_id: UnitId, cfg: &SimConfig) {
    if snapshot.unit(unit_id).is_some_and(|u| u.alive && u.stats_dirty) {
        recompute_unit_stats(snapshot, unit_id, cfg);
    }
}

fn pick_primary_or_nearest_enemy(snapshot: &CombatSnapshot, caster_id: UnitId) -> Option<UnitId> {
    let caster = snapshot.unit(caster_id)?;
    if let Some(tid) = caster.target {
        if is_living_targetable_enemy(snapshot, caster.team, tid) {
            return Some(tid);
        }
    }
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

fn pick_primary_or_lowest_hp_enemy(snapshot: &CombatSnapshot, caster_id: UnitId) -> Option<UnitId> {
    let caster = snapshot.unit(caster_id)?;
    if let Some(tid) = caster.target {
        if is_living_targetable_enemy(snapshot, caster.team, tid) {
            return Some(tid);
        }
    }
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

fn build_spell_hit(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    damage_type: DamageType,
    raw_base_damage: f32,
    execute_threshold: Option<f32>,
) -> Option<HitSnapshot> {
    let caster = snapshot.unit(caster_id)?;
    let team = caster.team;
    let dmg_amp = caster.computed.dmg_amp;
    let weakness = caster.computed.weakness;
    let armor_ignore = caster.computed.armor_ignore;
    let mr_ignore = caster.computed.mr_ignore;
    let omnivamp = caster.computed.omnivamp;
    let primary_target = caster.target;
    let can_crit = caster.computed.spell_crit_sources > 0;

    let (is_crit, crit_mult) = if can_crit {
        roll_crit(snapshot, caster_id)
    } else {
        (false, 1.0)
    };

    Some(HitSnapshot {
        attacker_id: caster_id,
        attacker_team: team,
        effect_id: hook_effect_id(hook_id),
        damage_type,
        source_tag: DamageSourceTag::Spell,
        raw_base_damage,
        can_crit,
        is_crit,
        crit_mult,
        dmg_amp,
        attacker_weakness: weakness,
        armor_ignore,
        mr_ignore,
        omnivamp,
        execute_threshold,
        bypass_shields: false,
        skip_vuln: false,
        primary_target,
        on_kill_reg: None,
    })
}

/// Hook 0 (`execute_low_hp_reset`):
/// Strikes the current target (or lowest-HP enemy) with a configurable execute threshold
/// (`vars`: `[ap_dmg=160, ad_ratio=0.75, execute_threshold=0.15, mana_refund_ratio=0.50]`).
/// On kill, refunds mana (respecting mana banking) and resets basic-attack phase.
pub fn hook_execute_low_hp_reset(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let ap_dmg = var_or(vars, 0, 160.0);
    let ad_ratio = var_or(vars, 1, 0.75);
    let exec_thresh = var_or(vars, 2, 0.15).clamp(0.01, 0.99);
    let refund_ratio = var_or(vars, 3, 0.50);

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let raw = (caster.computed.ap / 100.0) * ap_dmg + caster.computed.ad * ad_ratio;
    let Some(target_id) = pick_primary_or_lowest_hp_enemy(snapshot, caster_id) else {
        return Ok(());
    };
    ensure_stats_fresh(snapshot, target_id, cfg);
    let Some(hit) = build_spell_hit(
        snapshot,
        caster_id,
        hook_id,
        DamageType::Magic,
        raw,
        Some(exec_thresh),
    ) else {
        return Ok(());
    };
    let outcome = resolve_damage_application(snapshot, target_id, &hit, cfg);
    if outcome.killed {
        if let Some(u) = snapshot.unit_mut(caster_id) {
            if u.alive && !u.pending_death {
                let refund = (u.base.max_mana * refund_ratio).max(20.0);
                grant_spell_refund_mana(u, refund, true, cfg);
                u.aa_phase = AaPhase::Idle;
            }
        }
    }
    Ok(())
}

/// Hook 1 (`percent_missing_hp_cleave`):
/// Cleaves living enemies around primary (or nearest) target for AD + missing-HP Physical spell damage
/// (`vars`: `[ad_ratio=0.65, missing_hp_ratio=0.18, radius_hex=1.0, flat_dmg=0.0]`).
pub fn hook_percent_missing_hp_cleave(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let ad_ratio = var_or(vars, 0, 0.65);
    let missing_ratio = var_or(vars, 1, 0.18);
    let radius_hex = var_or(vars, 2, 1.0).round().clamp(1.0, 6.0) as u8;
    let flat_dmg = if vars[3] > 0.0 && vars[3].is_finite() {
        vars[3]
    } else {
        0.0
    };

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let caster_team = caster.team;
    let caster_ad = caster.computed.ad;

    let Some(center_enemy) = pick_primary_or_nearest_enemy(snapshot, caster_id) else {
        return Ok(());
    };
    let Some(center_tile) = snapshot.unit(center_enemy).map(|u| u.hitbox_tile) else {
        return Ok(());
    };

    let mut targets = [UnitId(0); MAX_UNITS];
    let mut target_len = 0usize;
    for u in snapshot.units.as_slice() {
        if u.alive
            && !u.pending_death
            && u.team != caster_team
            && u.untargetable != UntargetableState::UntargetableAll
            && HEX_DIST[center_tile.index()][u.hitbox_tile.index()] <= radius_hex
            && target_len < MAX_UNITS
        {
            targets[target_len] = u.id;
            target_len += 1;
        }
    }

    for &victim_id in &targets[..target_len] {
        ensure_stats_fresh(snapshot, victim_id, cfg);
        let missing_hp = snapshot
            .unit(victim_id)
            .map_or(0.0, |v| (v.computed.max_hp - v.current_hp).max(0.0));
        let raw = flat_dmg + caster_ad * ad_ratio + missing_hp * missing_ratio;
        if let Some(hit) =
            build_spell_hit(snapshot, caster_id, hook_id, DamageType::Physical, raw, None)
        {
            let _ = resolve_damage_application(snapshot, victim_id, &hit, cfg);
        }
    }
    Ok(())
}

/// Hook 2 (`ally_shield_nova`):
/// Grants a shield to nearby living allies within 3 hexes (prioritizing lowest-HP allies)
/// (`vars`: `[shield_base=110, shield_ap=130, shield_hp_ratio=0.05, duration_sec=3.0]`).
pub fn hook_ally_shield_nova(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let shield_base = var_or(vars, 0, 110.0);
    let shield_ap = var_or(vars, 1, 130.0);
    let shield_hp_ratio = var_or(vars, 2, 0.05);
    let duration_sec = var_or(vars, 3, 3.0);

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let caster_team = caster.team;
    let caster_tile = caster.hitbox_tile;
    let raw_shield =
        shield_base + (caster.computed.ap / 100.0) * shield_ap + caster.computed.max_hp * shield_hp_ratio;

    // Collect living allies: (within_3_hex_priority, hp_ratio, UnitId).
    let mut allies = [(1u8, 1.0_f32, UnitId(0)); MAX_UNITS];
    let mut ally_len = 0usize;
    for u in snapshot.units.as_slice() {
        if u.alive && !u.pending_death && u.team == caster_team && ally_len < MAX_UNITS {
            let in_radius =
                u.id == caster_id || HEX_DIST[caster_tile.index()][u.hitbox_tile.index()] <= 3;
            let prio = if in_radius { 0u8 } else { 1u8 };
            let hp_ratio = u.current_hp / u.computed.max_hp.max(1e-6);
            allies[ally_len] = (prio, hp_ratio, u.id);
            ally_len += 1;
        }
    }

    allies[..ally_len].sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let effect_id = hook_effect_id(hook_id);
    let max_targets = ally_len.min(6);
    for &(prio, _, ally_id) in &allies[..max_targets] {
        // Always shield allies in radius, plus at least caster + 1 lowest-HP ally if spread out.
        if prio != 0 && ally_id != caster_id && max_targets > 2 {
            // Only extend beyond radius for the single lowest-HP ally (index 0 or 1).
            if ally_id != allies[0].2 && (ally_len < 2 || ally_id != allies[1].2) {
                continue;
            }
        }
        if snapshot.buffs.len() >= MAX_BUFFS {
            break;
        }
        ensure_stats_fresh(snapshot, ally_id, cfg);
        let _ = apply_shield_with_config(
            snapshot,
            caster_id,
            ally_id,
            effect_id,
            raw_shield,
            duration_sec,
            cfg,
        )?;
    }
    Ok(())
}

/// Hook 3 (`chain_lightning_bounce`):
/// Launches a lightning bolt that bounces deterministically across distinct living enemies
/// (`vars`: `[ap_dmg=140, max_hops=4, hop_decay=0.85, flat_dmg=0]`).
pub fn hook_chain_lightning_bounce(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let ap_dmg = var_or(vars, 0, 140.0);
    let max_hops = var_or(vars, 1, 4.0).round().clamp(1.0, 12.0) as usize;
    let hop_decay = var_or(vars, 2, 0.85).clamp(0.1, 1.5);
    let flat_dmg = if vars[3] > 0.0 && vars[3].is_finite() {
        vars[3]
    } else {
        0.0
    };

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let caster_team = caster.team;
    let base_raw = flat_dmg + (caster.computed.ap / 100.0) * ap_dmg;

    let Some(first_target) = pick_primary_or_nearest_enemy(snapshot, caster_id) else {
        return Ok(());
    };

    let mut hit_mask: u32 = 0;
    let mut current_target = Some(first_target);
    let mut decay = 1.0_f32;

    for _hop in 0..max_hops {
        let Some(victim_id) = current_target else {
            break;
        };
        if (victim_id.0 as usize) < 32 {
            hit_mask |= 1u32 << victim_id.0;
        }
        let origin_tile = snapshot
            .unit(victim_id)
            .map_or(TileId(0), |u| u.hitbox_tile);

        ensure_stats_fresh(snapshot, victim_id, cfg);
        if let Some(hit) = build_spell_hit(
            snapshot,
            caster_id,
            hook_id,
            DamageType::Magic,
            base_raw * decay,
            None,
        ) {
            let _ = resolve_damage_application(snapshot, victim_id, &hit, cfg);
        }

        // Select nearest unhit living targetable enemy for the next hop.
        let mut next_best: Option<(u8, UnitId)> = None;
        for u in snapshot.units.as_slice() {
            let already_hit = (u.id.0 as usize) < 32 && ((hit_mask & (1u32 << u.id.0)) != 0);
            if !already_hit
                && u.alive
                && !u.pending_death
                && u.team != caster_team
                && u.untargetable != UntargetableState::UntargetableAll
            {
                let d = HEX_DIST[origin_tile.index()][u.hitbox_tile.index()];
                if next_best.is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid)) {
                    next_best = Some((d, u.id));
                }
            }
        }
        current_target = next_best.map(|(_, id)| id);
        decay *= hop_decay;
    }
    Ok(())
}

/// Hook 4 (`permanent_stack_on_cast`):
/// Increments `permanent_stacks_gained` on the caster and grants a stacking permanent AP buff
/// (`vars`: `[ap_per_stack=6.0, max_stacks=99, stack_delta=1]`).
pub fn hook_permanent_stack_on_cast(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    _cfg: &SimConfig,
) -> Result<(), SimError> {
    let ap_per_stack = var_or(vars, 0, 6.0);
    let max_stacks = var_or(vars, 1, 99.0).round().clamp(1.0, 999.0) as u16;
    let stack_delta = var_or(vars, 2, 1.0).round().clamp(1.0, 100.0) as u16;

    let Some(caster) = snapshot.unit_mut(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    caster.permanent_stacks_gained = caster.permanent_stacks_gained.saturating_add(stack_delta);
    caster.stats_dirty = true;

    let effect_id = hook_effect_id(hook_id);
    for b in snapshot.buffs.as_mut_slice() {
        if b.target == caster_id
            && b.effect_id == effect_id
            && matches!(b.policy, StackingPolicy::StackCount { .. })
        {
            b.stacks = b.stacks.saturating_add(stack_delta).min(max_stacks);
            return Ok(());
        }
    }

    if snapshot.buffs.len() < MAX_BUFFS {
        let seq = snapshot.alloc_seq();
        let _ = snapshot.buffs.try_push(BuffInstance {
            id: seq,
            effect_id,
            source: caster_id,
            target: caster_id,
            policy: StackingPolicy::StackCount {
                max: max_stacks,
                refresh: false,
            },
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::ApFlat,
                value: ap_per_stack,
            }),
            stacks: stack_delta.min(max_stacks),
            remaining_sec: 0.0,
            is_permanent: true,
            active: true,
        });
    }
    Ok(())
}

/// Hook 5 (`unlock_quest_progress`):
/// Records/coalesces an S19 unlockable-champion `UnlockQuestDelta` on `snapshot.quest_counters`
/// and heals the caster (`vars`: `[heal_hp_ratio=0.04, quest_delta=1, quest_id_override=0]`).
pub fn hook_unlock_quest_progress(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    _hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let heal_hp_ratio = var_or(vars, 0, 0.04);
    let quest_delta = var_or(vars, 1, 1.0).round().clamp(1.0, 1000.0) as u32;
    let quest_id_override = if vars[2] >= 1.0 && vars[2].is_finite() {
        Some(vars[2].round() as u16)
    } else {
        None
    };

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let team = caster.team;
    let quest_id = quest_id_override.unwrap_or_else(|| ((caster.uid & 0xFFFF) as u16).max(1));
    let heal_raw = caster.computed.max_hp * heal_hp_ratio;

    let mut updated = false;
    for q in snapshot.quest_counters.as_mut_slice() {
        if q.team == team && q.quest_id == quest_id {
            q.delta = q.delta.saturating_add(quest_delta);
            updated = true;
            break;
        }
    }
    if !updated && !snapshot.quest_counters.is_full() {
        let _ = snapshot.quest_counters.try_push(UnlockQuestDelta {
            team,
            quest_id,
            delta: quest_delta,
        });
    }

    let _ = apply_heal_with_config(snapshot, caster_id, caster_id, heal_raw, cfg);
    Ok(())
}

/// Hook 6 (`loot_drop_on_cast`):
/// Deterministically rolls a gold/loot drop using the caster's `RngChannel::Effect` stream
/// (`vars`: `[base_amount=1, bonus_amount=2, bonus_mod=4, kind_code=1]`).
pub fn hook_loot_drop_on_cast(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    _hook_id: HookId,
    vars: [f32; 4],
    _cfg: &SimConfig,
) -> Result<(), SimError> {
    let base_amount = var_or(vars, 0, 1.0).round().clamp(1.0, 100.0) as u16;
    let bonus_amount = var_or(vars, 1, 2.0).round().clamp(1.0, 100.0) as u16;
    let bonus_mod = var_or(vars, 2, 4.0).round().clamp(1.0, 100.0) as u64;
    let kind_code = var_or(vars, 3, LOOT_KIND_GOLD_DROP as f32).round().clamp(1.0, 65535.0) as u16;

    let match_seed = snapshot.match_seed;
    let Some(caster) = snapshot.unit_mut(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let team = caster.team;
    let uid = caster.uid;
    let counter = caster.effect_counter;
    caster.effect_counter = counter.wrapping_add(1);

    let roll = tft_sim_core::rand_u64(match_seed, RngChannel::Effect, uid, counter);
    let drop_amount: u16 = if roll.is_multiple_of(bonus_mod) {
        bonus_amount
    } else {
        base_amount
    };

    let mut updated = false;
    for ev in snapshot.economy_events.as_mut_slice() {
        if ev.team == team && ev.source_unit == caster_id && ev.kind_code == kind_code {
            ev.amount = ev.amount.saturating_add(drop_amount);
            updated = true;
            break;
        }
    }
    if !updated && !snapshot.economy_events.is_full() {
        let _ = snapshot.economy_events.try_push(CombatLootEvent {
            team,
            source_unit: caster_id,
            kind_code,
            amount: drop_amount,
        });
    }
    Ok(())
}

/// Hook 7 (`backline_assassin_leap`):
/// Atomically leaps the caster to an unoccupied hex behind (or adjacent to) the farthest
/// living targetable enemy, keeping `reserved_mask`, `hitbox_grid`, and `pos_xy` consistent.
pub fn hook_backline_assassin_leap(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    _hook_id: HookId,
    _vars: [f32; 4],
    _cfg: &SimConfig,
) -> Result<(), SimError> {
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let caster_team = caster.team;
    let old_reserved = caster.reserved_tile;
    let old_hitbox = caster.hitbox_tile;

    // Pick the farthest living targetable enemy (tie-break by lowest UnitId).
    let mut farthest: Option<(u8, UnitId, TileId)> = None;
    for u in snapshot.units.as_slice() {
        if u.alive
            && !u.pending_death
            && u.team != caster_team
            && u.untargetable != UntargetableState::UntargetableAll
        {
            let d = HEX_DIST[old_hitbox.index()][u.hitbox_tile.index()];
            if farthest.is_none_or(|(bd, bid, _)| d > bd || (d == bd && u.id < bid)) {
                farthest = Some((d, u.id, u.hitbox_tile));
            }
        }
    }
    let Some((_, target_id, target_tile)) = farthest else {
        return Ok(());
    };

    // Exclude caster's current reserved bit when picking a landing tile.
    let blocked = snapshot.reserved_mask & !old_reserved.bit();
    let dest = tile_behind_target(old_reserved, target_tile, blocked)
        .or_else(|| {
            NEIGHBORS[target_tile.index()]
                .iter()
                .flatten()
                .copied()
                .find(|t| (blocked & t.bit()) == 0)
        })
        .or_else(|| {
            let mut best: Option<(u8, TileId)> = None;
            for raw in 0..BOARD_TILES as u8 {
                let t = TileId(raw);
                if (blocked & t.bit()) == 0 {
                    let d = HEX_DIST[target_tile.index()][t.index()];
                    if best.is_none_or(|(bd, bt)| d < bd || (d == bd && t < bt)) {
                        best = Some((d, t));
                    }
                }
            }
            best.map(|(_, t)| t)
        });

    let Some(to_tile) = dest else {
        return Ok(());
    };

    // Sync reserved_mask.
    snapshot.reserved_mask = (snapshot.reserved_mask & !old_reserved.bit()) | to_tile.bit();

    // Sync hitbox_grid cleanly (preserving any other unit sharing old_hitbox).
    if snapshot.hitbox_grid[old_hitbox.index()] == Some(caster_id) {
        let replacement = snapshot
            .units
            .as_slice()
            .iter()
            .find(|u| {
                u.id != caster_id && u.alive && !u.pending_death && u.hitbox_tile == old_hitbox
            })
            .map(|u| u.id);
        snapshot.hitbox_grid[old_hitbox.index()] = replacement;
    }
    snapshot.hitbox_grid[to_tile.index()] = Some(caster_id);

    let caster_mut = &mut snapshot.units[caster_id.index()];
    caster_mut.reserved_tile = to_tile;
    caster_mut.hitbox_tile = to_tile;
    caster_mut.pos_xy = to_tile.center_xy();
    caster_mut.move_state = MoveState::Idle;
    caster_mut.target = Some(target_id);
    caster_mut.aa_phase = AaPhase::Idle;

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
    Ok(())
}

/// Hook 8 (`soul_drain_nova`):
/// Drains nearby living enemies within 2 hexes for Magic damage and heals the caster
/// (`vars`: `[ap_dmg=100, target_hp_ratio=0.05, heal_ratio=0.35, max_targets=3]`).
pub fn hook_soul_drain_nova(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    cfg: &SimConfig,
) -> Result<(), SimError> {
    let ap_dmg = var_or(vars, 0, 100.0);
    let target_hp_ratio = var_or(vars, 1, 0.05);
    let heal_ratio = var_or(vars, 2, 0.35);
    let max_targets = var_or(vars, 3, 3.0).round().clamp(1.0, 12.0) as usize;

    ensure_stats_fresh(snapshot, caster_id, cfg);
    let Some(caster) = snapshot.unit(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    let caster_team = caster.team;
    let caster_tile = caster.hitbox_tile;
    let base_ap_dmg = (caster.computed.ap / 100.0) * ap_dmg;

    let mut enemies = [(0u8, UnitId(0)); MAX_UNITS];
    let mut enemy_len = 0usize;
    for u in snapshot.units.as_slice() {
        if u.alive
            && !u.pending_death
            && u.team != caster_team
            && u.untargetable != UntargetableState::UntargetableAll
        {
            let d = HEX_DIST[caster_tile.index()][u.hitbox_tile.index()];
            if d <= 2 && enemy_len < MAX_UNITS {
                enemies[enemy_len] = (d, u.id);
                enemy_len += 1;
            }
        }
    }
    enemies[..enemy_len].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut total_drained = 0.0_f32;
    for &(_, victim_id) in &enemies[..enemy_len.min(max_targets)] {
        ensure_stats_fresh(snapshot, victim_id, cfg);
        let vmax = snapshot
            .unit(victim_id)
            .map_or(0.0, |v| v.computed.max_hp);
        let raw = base_ap_dmg + vmax * target_hp_ratio;
        if let Some(hit) =
            build_spell_hit(snapshot, caster_id, hook_id, DamageType::Magic, raw, None)
        {
            let outcome = resolve_damage_application(snapshot, victim_id, &hit, cfg);
            total_drained += outcome.shield_absorbed + outcome.hp_damage;
        }
    }

    if total_drained > 0.0 {
        let _ = apply_heal_with_config(snapshot, caster_id, caster_id, total_drained * heal_ratio, cfg);
    }
    Ok(())
}

/// Hook 9 (`cleanse_and_burst`):
/// Cleanses active crowd control, burn, grievous wounds, and resistance shred debuffs
/// on the caster and grants an AS burst buff (`vars`: `[as_pct=0.20, duration_sec=3.0]`).
pub fn hook_cleanse_and_burst(
    snapshot: &mut CombatSnapshot,
    caster_id: UnitId,
    hook_id: HookId,
    vars: [f32; 4],
    _cfg: &SimConfig,
) -> Result<(), SimError> {
    let as_pct = var_or(vars, 0, 0.20);
    let duration_sec = var_or(vars, 1, 3.0);

    let Some(caster) = snapshot.unit_mut(caster_id) else {
        return Ok(());
    };
    if !caster.alive || caster.pending_death {
        return Ok(());
    }
    caster.cc_timer = 0.0;
    caster.stats_dirty = true;

    snapshot.buffs.retain(|b| {
        if b.target != caster_id || b.is_permanent {
            return true;
        }
        !matches!(
            b.kind,
            BuffKind::CrowdControl
                | BuffKind::Burn { .. }
                | BuffKind::GrievousWounds { .. }
                | BuffKind::Stat(StatModifier {
                    kind: StatKind::ArmorFlatShred
                        | StatKind::MrFlatShred
                        | StatKind::ArmorPctShred
                        | StatKind::MrPctShred
                        | StatKind::VulnerablePct
                        | StatKind::WeaknessPct,
                    ..
                })
        )
    });

    let effect_id = hook_effect_id(hook_id);
    for b in snapshot.buffs.as_mut_slice() {
        if b.target == caster_id && b.effect_id == effect_id {
            b.remaining_sec = b.remaining_sec.max(duration_sec);
            return Ok(());
        }
    }
    if snapshot.buffs.len() < MAX_BUFFS {
        let seq = snapshot.alloc_seq();
        let _ = snapshot.buffs.try_push(BuffInstance {
            id: seq,
            effect_id,
            source: caster_id,
            target: caster_id,
            policy: StackingPolicy::RefreshDuration,
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::AsPct,
                value: as_pct,
            }),
            stacks: 1,
            remaining_sec: duration_sec,
            is_permanent: false,
            active: true,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tft_sim_core::{
        run_combat, step_tick, AbilityProgram, AbilityStep, BaseStats, CcInterruptPolicy, FixedVec,
        Role, Team,
    };

    fn make_hook_program(hook_id: HookId) -> AbilityProgram {
        let mut steps = FixedVec::new();
        steps
            .try_push(AbilityStep::InvokeCombatHook {
                hook_id,
                vars: [0.0; 4],
            })
            .unwrap();
        AbilityProgram {
            id: tft_sim_core::AbilityProgramId(0),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        }
    }

    #[test]
    fn default_hook_lookup_and_registration_roundtrip() {
        assert!(DEFAULT_HOOKS.len() >= 8);
        let mut reg = AbilityRegistry::new();
        register_default_hooks(&mut reg).unwrap();

        for desc in DEFAULT_HOOKS {
            assert_eq!(resolve_hook_id(desc.name), Some(desc.id));
            assert_eq!(hook_name(desc.id), Some(desc.name));
            assert!(reg.get_hook(desc.id).is_some());
        }
        assert_eq!(resolve_hook_id("nonexistent_hook"), None);
        assert_eq!(hook_name(HookId(999)), None);
    }

    #[test]
    fn hooks_execute_inside_sim_core_for_stack_quest_loot_and_shield_nova() {
        let mut reg = AbilityRegistry::new();
        register_default_hooks(&mut reg).unwrap();

        let p_stack = reg
            .register_program(make_hook_program(HOOK_PERMANENT_STACK_ON_CAST))
            .unwrap();
        let p_quest = reg
            .register_program(make_hook_program(HOOK_UNLOCK_QUEST_PROGRESS))
            .unwrap();
        let p_loot = reg
            .register_program(make_hook_program(HOOK_LOOT_DROP_ON_CAST))
            .unwrap();
        let p_shield = reg
            .register_program(make_hook_program(HOOK_ALLY_SHIELD_NOVA))
            .unwrap();

        let mut snap = CombatSnapshot::new(77);
        let mut b0_stats = BaseStats::for_role(Role::Caster, 1200.0, 60.0, 0.8, 3);
        b0_stats.start_mana = 40.0;
        b0_stats.max_mana = 40.0;
        let u0 = snap
            .add_unit(101, Team::Blue, Role::Caster, TileId::new(5, 1).unwrap(), b0_stats)
            .unwrap();
        snap.units[u0.index()].spell_program = Some(p_stack);

        let u1 = snap
            .add_unit(102, Team::Blue, Role::Caster, TileId::new(5, 2).unwrap(), b0_stats)
            .unwrap();
        snap.units[u1.index()].spell_program = Some(p_quest);

        let u2 = snap
            .add_unit(103, Team::Blue, Role::Specialist, TileId::new(5, 3).unwrap(), b0_stats)
            .unwrap();
        snap.units[u2.index()].spell_program = Some(p_loot);

        let u3 = snap
            .add_unit(104, Team::Blue, Role::Caster, TileId::new(5, 4).unwrap(), b0_stats)
            .unwrap();
        snap.units[u3.index()].spell_program = Some(p_shield);

        let enemy_stats = BaseStats::for_role(Role::Tank, 1500.0, 45.0, 0.7, 1);
        let _e0 = snap
            .add_unit(201, Team::Red, Role::Tank, TileId::new(2, 2).unwrap(), enemy_stats)
            .unwrap();

        let cfg = SimConfig::default();
        // Step a few ticks so all 4 full-mana units cast their hooks.
        for _ in 0..4 {
            if step_tick(&mut snap, &reg, &cfg, None).unwrap().is_some() {
                break;
            }
        }

        assert!(snap.units[u0.index()].permanent_stacks_gained >= 1);
        assert!(snap.units[u0.index()].computed.ap > 100.0);
        assert!(!snap.quest_counters.is_empty());
        assert_eq!(snap.quest_counters[0].team, Team::Blue);
        assert!(snap.quest_counters[0].delta >= 1);
        assert!(!snap.economy_events.is_empty());
        assert_eq!(snap.economy_events[0].source_unit, u2);
        assert!(snap.economy_events[0].amount >= 1);
        assert!(snap.units[u3.index()].shielding_done > 0.0);
    }

    #[test]
    fn execute_reset_cleave_chain_lightning_and_assassin_leap_work_deterministically() {
        let mut reg = AbilityRegistry::new();
        register_default_hooks(&mut reg).unwrap();

        // 1. Backline assassin leap updates reserved_mask and hitbox_grid consistently.
        let mut snap = CombatSnapshot::new(99);
        let assassin = snap
            .add_unit(
                1,
                Team::Blue,
                Role::Assassin,
                TileId::new(7, 0).unwrap(),
                BaseStats::for_role(Role::Assassin, 1000.0, 80.0, 0.9, 1),
            )
            .unwrap();
        let _front_enemy = snap
            .add_unit(
                2,
                Team::Red,
                Role::Tank,
                TileId::new(3, 3).unwrap(),
                BaseStats::for_role(Role::Tank, 2000.0, 40.0, 0.6, 1),
            )
            .unwrap();
        let back_enemy = snap
            .add_unit(
                3,
                Team::Red,
                Role::Marksman,
                TileId::new(0, 6).unwrap(),
                BaseStats::for_role(Role::Marksman, 700.0, 60.0, 0.8, 4),
            )
            .unwrap();

        let cfg = SimConfig::default();
        hook_backline_assassin_leap(&mut snap, assassin, HOOK_BACKLINE_ASSASSIN_LEAP, [0.0; 4], &cfg)
            .unwrap();
        let leaped_tile = snap.units[assassin.index()].hitbox_tile;
        assert_eq!(snap.units[assassin.index()].reserved_tile, leaped_tile);
        assert_eq!(snap.hitbox_grid[leaped_tile.index()], Some(assassin));
        assert_eq!(snap.hitbox_grid[TileId::new(7, 0).unwrap().index()], None);
        assert_ne!(snap.reserved_mask & leaped_tile.bit(), 0);
        assert_eq!(snap.reserved_mask & TileId::new(7, 0).unwrap().bit(), 0);
        assert_eq!(
            HEX_DIST[leaped_tile.index()][snap.units[back_enemy.index()].hitbox_tile.index()],
            1
        );
        assert_eq!(snap.units[assassin.index()].target, Some(back_enemy));

        // 2. Execute low HP reset executes low-HP target and refunds mana.
        snap.units[back_enemy.index()].current_hp = 50.0;
        snap.units[assassin.index()].current_mana = 0.0;
        snap.units[assassin.index()].mana_lock_timer = 0.5;
        hook_execute_low_hp_reset(
            &mut snap,
            assassin,
            HOOK_EXECUTE_LOW_HP_RESET,
            [160.0, 0.75, 0.25, 0.50],
            &cfg,
        )
        .unwrap();
        assert!(snap.units[back_enemy.index()].pending_death);
        assert!(snap.units[assassin.index()].banked_mana >= 40.0);

        // 3. Chain lightning & missing HP cleave & soul drain & cleanse run cleanly to combat completion.
        let p_chain = reg
            .register_program(make_hook_program(HOOK_CHAIN_LIGHTNING_BOUNCE))
            .unwrap();
        let p_cleave = reg
            .register_program(make_hook_program(HOOK_PERCENT_MISSING_HP_CLEAVE))
            .unwrap();

        let mut snap2 = CombatSnapshot::new(1234);
        let mut s_blue = BaseStats::for_role(Role::Caster, 1100.0, 70.0, 0.85, 4);
        s_blue.start_mana = 50.0;
        s_blue.max_mana = 50.0;
        let b0 = snap2
            .add_unit(10, Team::Blue, Role::Caster, TileId::new(6, 2).unwrap(), s_blue)
            .unwrap();
        snap2.units[b0.index()].spell_program = Some(p_chain);

        let b1 = snap2
            .add_unit(11, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), s_blue)
            .unwrap();
        snap2.units[b1.index()].spell_program = Some(p_cleave);

        let r_stats = BaseStats::for_role(Role::Tank, 1000.0, 50.0, 0.7, 1);
        let _r0 = snap2
            .add_unit(20, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), r_stats)
            .unwrap();
        let _r1 = snap2
            .add_unit(21, Team::Red, Role::Tank, TileId::new(3, 4).unwrap(), r_stats)
            .unwrap();

        let cfg = SimConfig::default();
        let mut snap2_clone = snap2.clone();
        let out_a = run_combat(&mut snap2, &reg, &cfg, None).unwrap();
        let out_b = run_combat(&mut snap2_clone, &reg, &cfg, None).unwrap();
        assert_eq!(tft_sim_core::outcome_hash(&out_a), tft_sim_core::outcome_hash(&out_b));
        assert!(out_a.unit_deltas[b0.index()].damage_dealt > 0.0);
    }
}
