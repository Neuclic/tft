//! DFS causal event stack, 4-layer anti-loop budget protection, and zero-overhead optional trace.

use crate::combat_math::{
    apply_heal_with_config, apply_shield_with_config, grant_active_mana, grant_spell_refund_mana,
    resolve_damage_application, roll_crit,
};
use crate::config::{BudgetKind, ManaOnAttackTiming, SimConfig, SimError};
use crate::fixed_vec::FixedVec;
use crate::state::{BuffInstance, CombatSnapshot, HitSnapshot, IcdEntry};
use crate::types::{
    AbilityProgramId, BuffKind, DamageSourceTag, DamageType, EffectId, StackingPolicy, StatKind,
    TriggerAction, TriggerEventKind, TriggerId, TriggerTarget, UnitId, UntargetableState,
    MAX_BUFFS, MAX_ICD_ENTRIES, MAX_UNIT_INTERCEPTORS, MAX_UNIT_TRIGGERS,
};
use core::fmt::Write as _;
use tft_board::HEX_DIST;

pub const MAX_CAUSAL_QUEUE: usize = 256;

/// High bit set on `HitSnapshot::effect_id` for Trickshot ricochet child hits so they
/// never recursively ricochet and do not double-trigger `OnBasicAttackHit` / `OnAttackHit` mana.
const RICOCHET_EFFECT_BIT: u32 = 0x8000_0000;

/// Payload of a causal event processed in Phase 5.
#[derive(Clone, Debug)]
pub enum CausalEventKind {
    DamageHit {
        victim: UnitId,
        hit: HitSnapshot,
        is_periodic: bool,
    },
    ApplyBuff {
        source: UnitId,
        target: UnitId,
        effect_id: EffectId,
        policy: StackingPolicy,
        kind: BuffKind,
        duration_sec: f32,
    },
    ApplyShield {
        source: UnitId,
        target: UnitId,
        effect_id: EffectId,
        raw_amount: f32,
        duration_sec: f32,
    },
    ApplyHeal {
        healer: UnitId,
        recipient: UnitId,
        raw_amount: f32,
    },
    GrantMana {
        target: UnitId,
        amount: f32,
        apply_amp: bool,
    },
    GrantManaFromReg {
        caster: UnitId,
        program_id: AbilityProgramId,
        target: UnitId,
        reg: u8,
        mana_per_count: f32,
        apply_amp: bool,
    },
    ClearAggroOn {
        target: UnitId,
    },
    SpawnSummon {
        summoner: UnitId,
        template_id: u16,
        count: u8,
        max_alive: u8,
        near_target: bool,
    },
    FireTriggerEvent {
        unit: UnitId,
        event: TriggerEventKind,
        other: Option<UnitId>,
        source_tag: Option<DamageSourceTag>,
        damage_type: Option<DamageType>,
        trigger_idx: Option<u8>,
        is_periodic: bool,
    },
}

/// Causal event node with recursion depth tracking.
#[derive(Clone, Debug)]
pub struct CausalEvent {
    pub depth: u8,
    pub kind: CausalEventKind,
}

impl CausalEvent {
    #[inline]
    pub const fn root(kind: CausalEventKind) -> Self {
        Self { depth: 0, kind }
    }
}

/// Single recorded trace entry when `config.trace_mode == true`.
#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub tick: u32,
    pub time_sec: f32,
    pub depth: u8,
    pub kind: &'static str,
    pub source: Option<u16>,
    pub target: Option<u16>,
    pub amount: f32,
}

/// Opt-in trace buffer. Never allocated unless `Option<&mut CombatTrace>` is `Some`.
#[derive(Clone, Debug, Default)]
pub struct CombatTrace {
    pub entries: Vec<TraceEntry>,
}

impl CombatTrace {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(&mut self, entry: TraceEntry) {
        self.entries.push(entry);
    }

    /// Serializes recorded events into a JSON string without external crate dependencies.
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(self.entries.len() * 96 + 4);
        out.push('[');
        for (idx, e) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"tick\":{},\"time_sec\":{:.4},\"depth\":{},\"kind\":\"{}\",\"source\":{},\"target\":{},\"amount\":{:.3}}}",
                e.tick,
                e.time_sec,
                e.depth,
                e.kind,
                match e.source {
                    Some(s) => s.to_string(),
                    None => "null".to_string(),
                },
                match e.target {
                    Some(t) => t.to_string(),
                    None => "null".to_string(),
                },
                e.amount
            );
        }
        out.push(']');
        out
    }
}

/// Resolves a `TriggerTarget` relative to `self_id` and `other_id`.
pub fn resolve_trigger_target(
    snapshot: &CombatSnapshot,
    self_id: UnitId,
    other_id: Option<UnitId>,
    selector: TriggerTarget,
) -> Option<UnitId> {
    let self_unit = snapshot.unit(self_id)?;
    match selector {
        TriggerTarget::SelfUnit => Some(self_id),
        TriggerTarget::EventOther => other_id,
        TriggerTarget::CurrentTarget => self_unit.target,
        TriggerTarget::NearestEnemy => {
            let mut best: Option<(u8, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != self_unit.team
                    && u.untargetable != UntargetableState::UntargetableAll
                {
                    let d = HEX_DIST[self_unit.hitbox_tile.index()][u.hitbox_tile.index()];
                    if best.is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid)) {
                        best = Some((d, u.id));
                    }
                }
            }
            best.map(|(_, id)| id)
        }
        TriggerTarget::LowestHpAlly => {
            let mut best: Option<(f32, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive && !u.pending_death && u.team == self_unit.team {
                    let ratio = u.current_hp / u.computed.max_hp.max(1e-6);
                    if best.is_none_or(|(br, bid)| ratio < br || (ratio == br && u.id < bid)) {
                        best = Some((ratio, u.id));
                    }
                }
            }
            best.map(|(_, id)| id)
        }
        TriggerTarget::NearestUnburnedEnemyWithin { radius_hex } => {
            let mut burning_mask: u32 = 0;
            for b in snapshot.buffs.as_slice() {
                if (b.is_permanent || b.remaining_sec > 0.0)
                    && matches!(b.kind, BuffKind::Burn { .. })
                {
                    let tidx = b.target.index();
                    if tidx < 32 {
                        burning_mask |= 1u32 << tidx;
                    }
                }
            }
            let mut best_unburned: Option<(u8, UnitId)> = None;
            let mut best_any: Option<(u8, UnitId)> = None;
            for u in snapshot.units.as_slice() {
                if u.alive
                    && !u.pending_death
                    && u.team != self_unit.team
                    && u.untargetable != UntargetableState::UntargetableAll
                {
                    let d = HEX_DIST[self_unit.hitbox_tile.index()][u.hitbox_tile.index()];
                    if d <= radius_hex {
                        let is_burning =
                            u.id.index() < 32 && (burning_mask & (1u32 << u.id.index())) != 0;
                        if !is_burning
                            && best_unburned
                                .is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid))
                        {
                            best_unburned = Some((d, u.id));
                        }
                        if best_any.is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid)) {
                            best_any = Some((d, u.id));
                        }
                    }
                }
            }
            best_unburned.or(best_any).map(|(_, id)| id)
        }
    }
}

/// Specification for applying a buff through the causal stack.
#[derive(Copy, Clone, Debug)]
pub struct BuffApplySpec {
    pub source: UnitId,
    pub target: UnitId,
    pub effect_id: EffectId,
    pub policy: StackingPolicy,
    pub kind: BuffKind,
    pub duration_sec: f32,
}

#[inline]
fn same_buff_slot(a: &BuffKind, b: &BuffKind) -> bool {
    match (*a, *b) {
        (BuffKind::Stat(ma), BuffKind::Stat(mb)) => ma.kind == mb.kind,
        (BuffKind::Shield { .. }, BuffKind::Shield { .. })
        | (BuffKind::CrowdControl, BuffKind::CrowdControl)
        | (BuffKind::Taunt, BuffKind::Taunt)
        | (BuffKind::Disarm, BuffKind::Disarm)
        | (BuffKind::Blind, BuffKind::Blind)
        | (BuffKind::ManaReave { .. }, BuffKind::ManaReave { .. })
        | (BuffKind::Burn { .. }, BuffKind::Burn { .. })
        | (BuffKind::GrievousWounds { .. }, BuffKind::GrievousWounds { .. })
        | (BuffKind::Untargetable(_), BuffKind::Untargetable(_)) => true,
        _ => false,
    }
}

#[inline]
fn patch_budget_context(err: SimError, depth: u8, events_processed: u32) -> SimError {
    match err {
        SimError::BudgetExceeded {
            tick,
            time_sec,
            kind,
            ..
        } => SimError::BudgetExceeded {
            tick,
            time_sec,
            kind,
            depth,
            events_processed,
        },
        other => other,
    }
}

#[inline]
fn refresh_buff_duration(b: &mut BuffInstance, duration_sec: f32, is_permanent: bool) {
    if is_permanent {
        b.is_permanent = true;
        b.remaining_sec = 0.0;
    } else if !b.is_permanent {
        b.remaining_sec = b.remaining_sec.max(duration_sec);
    }
}

/// Applies a buff to `snapshot.buffs` honoring all 6 `StackingPolicy` variants.
pub fn apply_buff_instance(
    snapshot: &mut CombatSnapshot,
    spec: BuffApplySpec,
    config: &SimConfig,
    events_processed: u32,
    depth: u8,
) -> Result<(), SimError> {
    let BuffApplySpec {
        source,
        target,
        effect_id,
        policy,
        kind,
        duration_sec,
    } = spec;
    if !snapshot
        .unit(target)
        .is_some_and(|u| u.alive && !u.pending_death)
    {
        return Ok(());
    }

    let tick = snapshot.tick;
    let time_sec = snapshot.time_sec;

    // Fast inline resolution for all 5 CC & Mana-Reave kinds (zero BuffInstance allocation).
    if let BuffKind::ManaReave { pct } = kind {
        if pct > 0.0 {
            if let Some(u) = snapshot.unit_mut(target) {
                if u.base.max_mana > 0.0 {
                    u.mana_reave_pct = u.mana_reave_pct.max(pct.clamp(0.0, 2.0));
                }
            }
        }
        return Ok(());
    }

    if matches!(
        kind,
        BuffKind::CrowdControl | BuffKind::Taunt | BuffKind::Disarm | BuffKind::Blind
    ) {
        if snapshot.unit(target).is_some_and(|u| u.stats_dirty) {
            crate::stats::recompute_unit_stats(snapshot, target, config);
        }
        let source_valid_taunter = if matches!(kind, BuffKind::Taunt) && source != target {
            let target_team = snapshot.unit(target).map(|u| u.team);
            snapshot.unit(source).is_some_and(|s| {
                s.alive
                    && !s.pending_death
                    && Some(s.team) != target_team
                    && s.untargetable == UntargetableState::Targetable
            })
        } else {
            false
        };
        let Some(u) = snapshot.unit_mut(target) else {
            return Ok(());
        };
        if u.computed.unstoppable {
            return Ok(());
        }
        let cc_cut = u.computed.overtime_cc_cut;
        let eff_dur = (duration_sec * (1.0 - cc_cut).clamp(0.0, 1.0)).max(0.0);
        if eff_dur <= 0.0 {
            return Ok(());
        }
        match kind {
            BuffKind::CrowdControl => {
                u.cc_timer = u.cc_timer.max(eff_dur);
                u.aa_phase = crate::state::AaPhase::Idle;
                u.aa_latched_as = 0.0;
                let mut aborted = false;
                let mut aborted_dashes: FixedVec<(UnitId, tft_board::TileId, (f32, f32)), 4> =
                    FixedVec::new();
                for exec in snapshot.executions.as_mut_slice() {
                    if exec.caster == target
                        && exec.cc_policy == crate::types::CcInterruptPolicy::AbortChannel
                    {
                        if let Some(dash) = exec.dash_state.take() {
                            let _ = aborted_dashes.try_push((exec.caster, dash.to_tile, dash.to_xy));
                        }
                        exec.pc = u16::MAX;
                        aborted = true;
                    }
                }
                if aborted {
                    snapshot.executions.retain(|e| e.pc != u16::MAX);
                    for &(caster_id, to_tile, to_xy) in aborted_dashes.as_slice() {
                        crate::engine::finalize_dash_landing(snapshot, caster_id, to_tile, to_xy);
                    }
                }
            }
            BuffKind::Taunt => {
                if source_valid_taunter {
                    u.taunt_target = Some(source);
                    u.taunt_timer = u.taunt_timer.max(eff_dur);
                    if u.target != Some(source) {
                        u.target = Some(source);
                        if matches!(u.aa_phase, crate::state::AaPhase::Windup { .. }) {
                            u.aa_phase = crate::state::AaPhase::Idle;
                            u.aa_latched_as = 0.0;
                        }
                    }
                }
            }
            BuffKind::Disarm => {
                u.disarm_timer = u.disarm_timer.max(eff_dur);
                u.aa_phase = crate::state::AaPhase::Idle;
                u.aa_latched_as = 0.0;
            }
            BuffKind::Blind => {
                u.blind_timer = u.blind_timer.max(eff_dur);
            }
            _ => {}
        }
        return Ok(());
    }

    let is_permanent = duration_sec.is_infinite()
        || (matches!(policy, StackingPolicy::DynamicAura { .. }) && duration_sec <= 0.0);

    match policy {
        StackingPolicy::IndependentShieldQueue => {
            if let BuffKind::Shield { amount } = kind {
                apply_shield_with_config(
                    snapshot,
                    source,
                    target,
                    effect_id,
                    amount,
                    duration_sec,
                    config,
                )
                .map_err(|e| patch_budget_context(e, depth, events_processed))?;
                return Ok(());
            }
        }
        StackingPolicy::CrowdControlEnvelope => {
            return Ok(());
        }
        StackingPolicy::StackCount { max, refresh } => {
            for b in snapshot.buffs.as_mut_slice() {
                if b.target == target
                    && b.effect_id == effect_id
                    && same_buff_slot(&b.kind, &kind)
                    && matches!(b.policy, StackingPolicy::StackCount { .. })
                {
                    b.stacks = b.stacks.saturating_add(1).min(max.max(1));
                    if refresh {
                        refresh_buff_duration(b, duration_sec, is_permanent);
                    }
                    if let Some(u) = snapshot.unit_mut(target) {
                        u.stats_dirty = true;
                    }
                    return Ok(());
                }
            }
        }
        StackingPolicy::RefreshDuration => {
            for b in snapshot.buffs.as_mut_slice() {
                if b.target == target
                    && b.effect_id == effect_id
                    && same_buff_slot(&b.kind, &kind)
                    && b.policy == StackingPolicy::RefreshDuration
                {
                    refresh_buff_duration(b, duration_sec, is_permanent);
                    if let Some(u) = snapshot.unit_mut(target) {
                        u.stats_dirty = true;
                    }
                    return Ok(());
                }
            }
        }
        StackingPolicy::ExclusiveStrongestActive { group } => {
            for b in snapshot.buffs.as_mut_slice() {
                if b.target == target
                    && b.source == source
                    && b.effect_id == effect_id
                    && b.policy == (StackingPolicy::ExclusiveStrongestActive { group })
                    && b.kind == kind
                {
                    refresh_buff_duration(b, duration_sec, is_permanent);
                    if let Some(u) = snapshot.unit_mut(target) {
                        u.stats_dirty = true;
                    }
                    return Ok(());
                }
            }
        }
        StackingPolicy::DynamicAura { .. } => {
            for b in snapshot.buffs.as_mut_slice() {
                if b.target == target
                    && b.source == source
                    && b.effect_id == effect_id
                    && b.kind == kind
                {
                    refresh_buff_duration(b, duration_sec, is_permanent);
                    if let Some(u) = snapshot.unit_mut(target) {
                        u.stats_dirty = true;
                    }
                    return Ok(());
                }
            }
        }
    }

    if snapshot.buffs.len() >= MAX_BUFFS {
        return Err(SimError::BudgetExceeded {
            tick,
            time_sec,
            kind: BudgetKind::FixedCapacity("buffs"),
            depth,
            events_processed,
        });
    }

    let seq = snapshot.alloc_seq();
    snapshot
        .buffs
        .try_push(BuffInstance {
            id: seq,
            effect_id,
            source,
            target,
            policy,
            kind,
            stacks: 1,
            remaining_sec: if is_permanent { 0.0 } else { duration_sec },
            is_permanent,
            active: true,
        })
        .map_err(|_| SimError::BudgetExceeded {
            tick,
            time_sec,
            kind: BudgetKind::FixedCapacity("buffs"),
            depth,
            events_processed,
        })?;
    if let Some(u) = snapshot.unit_mut(target) {
        u.stats_dirty = true;
        // Recompute immediately if Untargetable changed so subsequent same-tick events see it.
        if matches!(kind, BuffKind::Untargetable(_)) {
            crate::stats::recompute_unit_stats(snapshot, target, config);
        }
    }
    Ok(())
}

#[derive(Copy, Clone, Debug)]
struct IcdQuery {
    effect_id: EffectId,
    caster: UnitId,
    target: UnitId,
    icd_sec: f32,
    periodic_only: bool,
}

#[inline]
fn check_and_set_icd(
    snapshot: &mut CombatSnapshot,
    query: IcdQuery,
    depth: u8,
    events_processed: u32,
) -> Result<bool, SimError> {
    if query.icd_sec <= 0.0 {
        return Ok(true);
    }
    for entry in snapshot.icd_table.as_slice() {
        if entry.effect_id == query.effect_id
            && entry.caster == query.caster
            && entry.target == query.target
            && entry.remaining_sec > 0.0
            && (entry.periodic_only == query.periodic_only || !entry.periodic_only)
        {
            return Ok(false);
        }
    }
    if snapshot.icd_table.len() >= MAX_ICD_ENTRIES {
        return Err(SimError::BudgetExceeded {
            tick: snapshot.tick,
            time_sec: snapshot.time_sec,
            kind: BudgetKind::FixedCapacity("icd_table"),
            depth,
            events_processed,
        });
    }
    snapshot
        .icd_table
        .try_push(IcdEntry {
            effect_id: query.effect_id,
            caster: query.caster,
            target: query.target,
            remaining_sec: query.icd_sec,
            periodic_only: query.periodic_only,
        })
        .map_err(|_| SimError::BudgetExceeded {
            tick: snapshot.tick,
            time_sec: snapshot.time_sec,
            kind: BudgetKind::FixedCapacity("icd_table"),
            depth,
            events_processed,
        })?;
    Ok(true)
}

#[inline]
fn push_child(
    stack: &mut FixedVec<CausalEvent, MAX_CAUSAL_QUEUE>,
    snapshot: &CombatSnapshot,
    config: &SimConfig,
    depth: u8,
    events_processed: u32,
    kind: CausalEventKind,
) -> Result<(), SimError> {
    if depth > config.max_causal_depth {
        return Err(SimError::BudgetExceeded {
            tick: snapshot.tick,
            time_sec: snapshot.time_sec,
            kind: BudgetKind::CausalDepth,
            depth,
            events_processed,
        });
    }
    stack
        .try_push(CausalEvent { depth, kind })
        .map_err(|_| SimError::BudgetExceeded {
            tick: snapshot.tick,
            time_sec: snapshot.time_sec,
            kind: BudgetKind::FixedCapacity("causal_stack"),
            depth,
            events_processed,
        })
}

/// Drains a queue of root events using DFS causal propagation and 4-layer anti-loop protection.
pub fn drain_causal_queue(
    snapshot: &mut CombatSnapshot,
    root_queue: &mut FixedVec<CausalEvent, MAX_CAUSAL_QUEUE>,
    config: &SimConfig,
    trace: Option<&mut CombatTrace>,
    events_processed: &mut u32,
) -> Result<(), SimError> {
    drain_causal_queue_with_registry(snapshot, None, root_queue, config, trace, events_processed)
}

/// Drains a queue of root events with optional access to `AbilityRegistry` (for `SpawnSummon` triggers).
pub fn drain_causal_queue_with_registry(
    snapshot: &mut CombatSnapshot,
    registry: Option<&crate::state::AbilityRegistry>,
    root_queue: &mut FixedVec<CausalEvent, MAX_CAUSAL_QUEUE>,
    config: &SimConfig,
    mut trace: Option<&mut CombatTrace>,
    events_processed: &mut u32,
) -> Result<(), SimError> {
    let mut dfs_stack: FixedVec<CausalEvent, MAX_CAUSAL_QUEUE> = FixedVec::new();
    let mut chain_dedup: FixedVec<(UnitId, TriggerId, UnitId), 256> = FixedVec::new();

    for root_ev in root_queue.as_slice() {
        chain_dedup.clear();
        dfs_stack.clear();
        dfs_stack
            .try_push(root_ev.clone())
            .map_err(|_| SimError::BudgetExceeded {
                tick: snapshot.tick,
                time_sec: snapshot.time_sec,
                kind: BudgetKind::FixedCapacity("causal_stack"),
                depth: root_ev.depth,
                events_processed: *events_processed,
            })?;

        while let Some(ev) = dfs_stack.pop() {
            *events_processed += 1;
            if *events_processed > config.max_events_per_tick {
                return Err(SimError::BudgetExceeded {
                    tick: snapshot.tick,
                    time_sec: snapshot.time_sec,
                    kind: BudgetKind::EventsPerTick,
                    depth: ev.depth,
                    events_processed: *events_processed,
                });
            }

            let next_depth = ev.depth.saturating_add(1);
            match ev.kind {
                CausalEventKind::DamageHit {
                    victim,
                    hit,
                    is_periodic,
                } => {
                    // Optional G5 flag: apply triggering-hit shred (e.g. Last Whisper) before mitigation.
                    if config.damage_flags.shred_applies_on_triggering_hit
                        && hit.raw_base_damage > 0.0
                        && hit.source_tag != DamageSourceTag::Bleed
                        && hit.attacker_id != victim
                        && snapshot
                            .unit(hit.attacker_id)
                            .is_some_and(|a| a.alive && !a.pending_death)
                        && snapshot
                            .unit(victim)
                            .is_some_and(|v| v.alive && !v.pending_death)
                    {
                        let atk_idx = hit.attacker_id.index();
                        let trig_count = snapshot.units[atk_idx].triggers.len();
                        for idx in 0..trig_count {
                            let trig = snapshot.units[atk_idx].triggers[idx];
                            let event_ok = matches!(trig.event, TriggerEventKind::OnDamageDealt)
                                || (hit.source_tag == DamageSourceTag::BasicAttack
                                    && matches!(trig.event, TriggerEventKind::OnBasicAttackHit));
                            if !event_ok {
                                continue;
                            }
                            if trig.max_fires > 0
                                && snapshot.units[atk_idx].trigger_fire_counts[idx] >= trig.max_fires
                            {
                                continue;
                            }
                            if let Some(filter) = trig.source_filter {
                                if hit.source_tag != filter {
                                    continue;
                                }
                            }
                            if let Some(dt_filter) = trig.damage_type_filter {
                                if hit.damage_type != dt_filter {
                                    continue;
                                }
                            }
                            let TriggerAction::ApplyBuff {
                                target: TriggerTarget::EventOther,
                                effect_id: shred_eid,
                                policy,
                                kind:
                                    BuffKind::Stat(crate::types::StatModifier {
                                        kind:
                                            sk @ (StatKind::ArmorFlatShred
                                            | StatKind::MrFlatShred
                                            | StatKind::ArmorPctShred
                                            | StatKind::MrPctShred),
                                        value,
                                    }),
                                duration_sec,
                            } = trig.action
                            else {
                                continue;
                            };
                            if chain_dedup
                                .as_slice()
                                .iter()
                                .any(|&(uid, tid, tgt)| {
                                    uid == hit.attacker_id && tid == trig.id && tgt == victim
                                })
                            {
                                continue;
                            }
                            let check_icd =
                                trig.icd_sec > 0.0 && (!trig.icd_periodic_only || is_periodic);
                            if check_icd
                                && !check_and_set_icd(
                                    snapshot,
                                    IcdQuery {
                                        effect_id: trig.effect_id,
                                        caster: hit.attacker_id,
                                        target: victim,
                                        icd_sec: trig.icd_sec,
                                        periodic_only: trig.icd_periodic_only,
                                    },
                                    ev.depth,
                                    *events_processed,
                                )?
                            {
                                continue;
                            }
                            chain_dedup
                                .try_push((hit.attacker_id, trig.id, victim))
                                .map_err(|_| SimError::BudgetExceeded {
                                    tick: snapshot.tick,
                                    time_sec: snapshot.time_sec,
                                    kind: BudgetKind::FixedCapacity("chain_dedup"),
                                    depth: ev.depth,
                                    events_processed: *events_processed,
                                })?;
                            snapshot.units[atk_idx].trigger_fire_counts[idx] =
                                snapshot.units[atk_idx].trigger_fire_counts[idx].saturating_add(1);
                            apply_buff_instance(
                                snapshot,
                                BuffApplySpec {
                                    source: hit.attacker_id,
                                    target: victim,
                                    effect_id: shred_eid,
                                    policy,
                                    kind: BuffKind::Stat(crate::types::StatModifier {
                                        kind: sk,
                                        value,
                                    }),
                                    duration_sec,
                                },
                                config,
                                *events_processed,
                                ev.depth,
                            )?;
                        }
                    }

                    // Ensure stats are up to date before mitigating damage.
                    if snapshot.unit(victim).is_some_and(|u| u.stats_dirty) {
                        crate::stats::recompute_unit_stats(snapshot, victim, config);
                    }
                    let victim_alive_before_hit = snapshot
                        .unit(victim)
                        .is_some_and(|v| v.alive && !v.pending_death);
                    let outcome = resolve_damage_application(snapshot, victim, &hit, config);
                    // Optional G5 switch #5: grant AA mana on hit impact instead of attack fire.
                    if victim_alive_before_hit
                        && config.mana_on_attack_timing == ManaOnAttackTiming::OnAttackHit
                        && hit.source_tag == DamageSourceTag::BasicAttack
                        && hit.effect_id == EffectId(0)
                        && hit.attacker_id != victim
                    {
                        if snapshot.unit(hit.attacker_id).is_some_and(|a| a.stats_dirty) {
                            crate::stats::recompute_unit_stats(snapshot, hit.attacker_id, config);
                        }
                        if let Some(attacker) = snapshot.unit_mut(hit.attacker_id) {
                            let mana_gain = attacker.base.mana_on_attack;
                            grant_active_mana(attacker, mana_gain, true, config);
                        }
                    }
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: if outcome.killed {
                                    "damage_kill"
                                } else {
                                    "damage_hit"
                                },
                                source: Some(hit.attacker_id.0),
                                target: Some(victim.0),
                                amount: outcome.shield_absorbed + outcome.hp_damage,
                            });
                        }
                    }

                    // Push child causal events in reverse order of desired execution so LIFO pops them in order!
                    let mut children: FixedVec<CausalEventKind, { 12 + MAX_UNIT_INTERCEPTORS }> =
                        FixedVec::new();
                    let child_cap_err = |snap: &CombatSnapshot, ev_cnt: u32| {
                        SimError::BudgetExceeded {
                            tick: snap.tick,
                            time_sec: snap.time_sec,
                            kind: BudgetKind::FixedCapacity("causal_children"),
                            depth: next_depth,
                            events_processed: ev_cnt,
                        }
                    };

                    let is_ricochet = (hit.effect_id.0 & RICOCHET_EFFECT_BIT) != 0;

                    if outcome.killed && hit.attacker_id != victim {
                        children
                            .try_push(CausalEventKind::FireTriggerEvent {
                                unit: hit.attacker_id,
                                event: TriggerEventKind::OnKill,
                                other: Some(victim),
                                source_tag: Some(hit.source_tag),
                                damage_type: Some(hit.damage_type),
                                trigger_idx: None,
                                is_periodic,
                            })
                            .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                        if let Some((prog_id, reg)) = hit.on_kill_reg {
                            for exec in snapshot.executions.as_mut_slice() {
                                if exec.caster == hit.attacker_id && exec.program_id == prog_id {
                                    if let Some(slot) = exec.num_regs.get_mut(reg as usize) {
                                        *slot += 1.0;
                                    }
                                }
                            }
                        }
                    }

                    if !outcome.killed && (outcome.shield_absorbed + outcome.hp_damage) > 0.0 {
                        // Check OnHpBelowRatio triggers on victim
                        let ratio = snapshot.unit(victim).map_or(1.0, |u| {
                            u.current_hp / u.computed.max_hp.max(1e-6)
                        });
                        children
                            .try_push(CausalEventKind::FireTriggerEvent {
                                unit: victim,
                                event: TriggerEventKind::OnHpBelowRatio(ratio),
                                other: Some(hit.attacker_id),
                                source_tag: Some(hit.source_tag),
                                damage_type: Some(hit.damage_type),
                                trigger_idx: None,
                                is_periodic,
                            })
                            .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                    }

                    if outcome.d_post > 0.0 || outcome.shield_absorbed > 0.0 || outcome.hp_damage > 0.0 {
                        children
                            .try_push(CausalEventKind::FireTriggerEvent {
                                unit: victim,
                                event: TriggerEventKind::OnDamageTaken,
                                other: Some(hit.attacker_id),
                                source_tag: Some(hit.source_tag),
                                damage_type: Some(hit.damage_type),
                                trigger_idx: None,
                                is_periodic,
                            })
                            .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                        if hit.source_tag != DamageSourceTag::Bleed && hit.attacker_id != victim {
                            children
                                .try_push(CausalEventKind::FireTriggerEvent {
                                    unit: hit.attacker_id,
                                    event: TriggerEventKind::OnDamageDealt,
                                    other: Some(victim),
                                    source_tag: Some(hit.source_tag),
                                    damage_type: Some(hit.damage_type),
                                    trigger_idx: None,
                                    is_periodic,
                                })
                                .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                            if hit.source_tag == DamageSourceTag::BasicAttack && !is_ricochet {
                                children
                                    .try_push(CausalEventKind::FireTriggerEvent {
                                        unit: hit.attacker_id,
                                        event: TriggerEventKind::OnBasicAttackHit,
                                        other: Some(victim),
                                        source_tag: Some(hit.source_tag),
                                        damage_type: Some(hit.damage_type),
                                        trigger_idx: None,
                                        is_periodic,
                                    })
                                    .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                            }
                            if hit.is_crit {
                                children
                                    .try_push(CausalEventKind::FireTriggerEvent {
                                        unit: hit.attacker_id,
                                        event: TriggerEventKind::OnCrit,
                                        other: Some(victim),
                                        source_tag: Some(hit.source_tag),
                                        damage_type: Some(hit.damage_type),
                                        trigger_idx: None,
                                        is_periodic,
                                    })
                                    .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                            }
                            // Trickshot ricochet: bounce attacks and spells to nearest distinct enemies.
                            if !is_ricochet
                                && matches!(
                                    hit.source_tag,
                                    DamageSourceTag::BasicAttack | DamageSourceTag::Spell
                                )
                            {
                                let (rc_count, rc_ratio) = snapshot
                                    .unit(hit.attacker_id)
                                    .map_or((0, 0.0), |a| (a.ricochet_count, a.ricochet_dmg_ratio));
                                if rc_count > 0 && rc_ratio > 0.0 && hit.raw_base_damage > 0.0 {
                                    let mut cur_xy = snapshot
                                        .unit(victim)
                                        .map_or((0.0, 0.0), |v| v.pos_xy);
                                    let mut visited_mask: u32 = if victim.index() < 32 {
                                        1u32 << victim.index()
                                    } else {
                                        0
                                    };
                                    let mut bounce_raw = hit.raw_base_damage;
                                    for _ in 0..rc_count.min(2) {
                                        let mut best_next: Option<(f32, UnitId, (f32, f32))> = None;
                                        for cand in snapshot.units.as_slice() {
                                            if !cand.alive
                                                || cand.pending_death
                                                || cand.team == hit.attacker_team
                                                || cand.untargetable
                                                    == UntargetableState::UntargetableAll
                                            {
                                                continue;
                                            }
                                            if cand.id.index() < 32
                                                && (visited_mask & (1u32 << cand.id.index())) != 0
                                            {
                                                continue;
                                            }
                                            let dx = cand.pos_xy.0 - cur_xy.0;
                                            let dy = cand.pos_xy.1 - cur_xy.1;
                                            let d2 = dx * dx + dy * dy;
                                            if best_next.is_none_or(|(bd, bid, _)| {
                                                d2 < bd || (d2 == bd && cand.id < bid)
                                            }) {
                                                best_next = Some((d2, cand.id, cand.pos_xy));
                                            }
                                        }
                                        let Some((_, next_id, next_xy)) = best_next else {
                                            break;
                                        };
                                        if next_id.index() < 32 {
                                            visited_mask |= 1u32 << next_id.index();
                                        }
                                        cur_xy = next_xy;
                                        bounce_raw *= rc_ratio;
                                        let bounce_hit = HitSnapshot {
                                            effect_id: EffectId(
                                                hit.effect_id.0 | RICOCHET_EFFECT_BIT,
                                            ),
                                            raw_base_damage: bounce_raw,
                                            primary_target: Some(next_id),
                                            on_kill_reg: None,
                                            ..hit
                                        };
                                        children
                                            .try_push(CausalEventKind::DamageHit {
                                                victim: next_id,
                                                hit: bounce_hit,
                                                is_periodic: false,
                                            })
                                            .map_err(|_| {
                                                child_cap_err(snapshot, *events_processed)
                                            })?;
                                    }
                                }
                            }
                        }
                    }

                    for &(partner, redir_dmg) in
                        &outcome.redirects[..(outcome.redirect_count as usize)]
                    {
                        if redir_dmg > 0.0 {
                            children
                                .try_push(CausalEventKind::DamageHit {
                                    victim: partner,
                                    hit: HitSnapshot {
                                        attacker_id: hit.attacker_id,
                                        attacker_team: hit.attacker_team,
                                        effect_id: hit.effect_id,
                                        damage_type: DamageType::True,
                                        source_tag: DamageSourceTag::Reflect,
                                        raw_base_damage: redir_dmg,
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
                                        skip_vuln: true,
                                        primary_target: None,
                                        on_kill_reg: None,
                                    },
                                    is_periodic: false,
                                })
                                .map_err(|_| child_cap_err(snapshot, *events_processed))?;
                        }
                    }

                    for child in children.as_slice().iter().rev() {
                        push_child(
                            &mut dfs_stack,
                            snapshot,
                            config,
                            next_depth,
                            *events_processed,
                            child.clone(),
                        )?;
                    }
                }
                CausalEventKind::ApplyBuff {
                    source,
                    target,
                    effect_id,
                    policy,
                    kind,
                    duration_sec,
                } => {
                    apply_buff_instance(
                        snapshot,
                        BuffApplySpec {
                            source,
                            target,
                            effect_id,
                            policy,
                            kind,
                            duration_sec,
                        },
                        config,
                        *events_processed,
                        ev.depth,
                    )?;
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: "apply_buff",
                                source: Some(source.0),
                                target: Some(target.0),
                                amount: duration_sec,
                            });
                        }
                    }
                }
                CausalEventKind::ApplyShield {
                    source,
                    target,
                    effect_id,
                    raw_amount,
                    duration_sec,
                } => {
                    if snapshot.unit(target).is_some_and(|u| u.stats_dirty) {
                        crate::stats::recompute_unit_stats(snapshot, target, config);
                    }
                    let applied = apply_shield_with_config(
                        snapshot,
                        source,
                        target,
                        effect_id,
                        raw_amount,
                        duration_sec,
                        config,
                    )
                    .map_err(|e| patch_budget_context(e, ev.depth, *events_processed))?;
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: "apply_shield",
                                source: Some(source.0),
                                target: Some(target.0),
                                amount: applied,
                            });
                        }
                    }
                }
                CausalEventKind::ApplyHeal {
                    healer,
                    recipient,
                    raw_amount,
                } => {
                    if snapshot.unit(recipient).is_some_and(|u| u.stats_dirty) {
                        crate::stats::recompute_unit_stats(snapshot, recipient, config);
                    }
                    let healed = apply_heal_with_config(snapshot, healer, recipient, raw_amount, config);
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: "apply_heal",
                                source: Some(healer.0),
                                target: Some(recipient.0),
                                amount: healed,
                            });
                        }
                    }
                }
                CausalEventKind::GrantMana {
                    target,
                    amount,
                    apply_amp,
                } => {
                    if let Some(u) = snapshot.unit_mut(target) {
                        grant_active_mana(u, amount, apply_amp, config);
                    }
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: "grant_mana",
                                source: None,
                                target: Some(target.0),
                                amount,
                            });
                        }
                    }
                }
                CausalEventKind::GrantManaFromReg {
                    caster,
                    program_id,
                    target,
                    reg,
                    mana_per_count,
                    apply_amp,
                } => {
                    let count = snapshot
                        .executions
                        .as_slice()
                        .iter()
                        .find(|e| e.caster == caster && e.program_id == program_id)
                        .and_then(|e| e.num_regs.get(reg as usize).copied())
                        .unwrap_or(0.0);
                    let amount = count * mana_per_count;
                    if amount > 0.0 {
                        if let Some(u) = snapshot.unit_mut(target) {
                            grant_spell_refund_mana(u, amount, apply_amp, config);
                        }
                        if config.trace_mode {
                            if let Some(t) = trace.as_deref_mut() {
                                t.push(TraceEntry {
                                    tick: snapshot.tick,
                                    time_sec: snapshot.time_sec,
                                    depth: ev.depth,
                                    kind: "grant_mana_refund",
                                    source: Some(caster.0),
                                    target: Some(target.0),
                                    amount,
                                });
                            }
                        }
                    }
                }
                CausalEventKind::ClearAggroOn { target } => {
                    for u in snapshot.units.as_mut_slice() {
                        if u.target == Some(target) {
                            u.target = None;
                            if matches!(u.aa_phase, crate::state::AaPhase::Windup { .. }) {
                                u.aa_phase = crate::state::AaPhase::Idle;
                                u.aa_latched_as = 0.0;
                            }
                        }
                    }
                    if config.trace_mode {
                        if let Some(t) = trace.as_deref_mut() {
                            t.push(TraceEntry {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                depth: ev.depth,
                                kind: "clear_aggro",
                                source: None,
                                target: Some(target.0),
                                amount: 0.0,
                            });
                        }
                    }
                }
                CausalEventKind::SpawnSummon {
                    summoner,
                    template_id,
                    count,
                    max_alive,
                    near_target,
                } => {
                    if let Some(reg) = registry {
                        crate::engine::spawn_summon_units(
                            snapshot,
                            reg,
                            config,
                            summoner,
                            template_id,
                            count,
                            max_alive,
                            near_target,
                            0.0,
                            0.0,
                        )?;
                    }
                }
                CausalEventKind::FireTriggerEvent {
                    unit: unit_id,
                    event,
                    other,
                    source_tag,
                    damage_type,
                    trigger_idx,
                    is_periodic,
                } => {
                    let Some(u_ref) = snapshot.unit(unit_id) else {
                        continue;
                    };
                    // Allow OnKill for a unit that is still alive (even if pending_death from a same-tick
                    // mutual kill), while all other triggers skip dead or pending_death units.
                    if !u_ref.alive
                        || (u_ref.pending_death && !matches!(event, TriggerEventKind::OnKill))
                    {
                        continue;
                    }

                    let trig_count = u_ref.triggers.len();
                    if trig_count == 0 {
                        continue;
                    }
                    let mut matched_actions: FixedVec<(usize, TriggerAction), MAX_UNIT_TRIGGERS> =
                        FixedVec::new();

                    let (start_idx, end_idx) = match trigger_idx {
                        Some(ti) if (ti as usize) < trig_count => (ti as usize, (ti as usize) + 1),
                        Some(_) => continue,
                        None => (0, trig_count),
                    };

                    for idx in start_idx..end_idx {
                        let trig = snapshot.units[unit_id.index()].triggers[idx];
                        if trig.max_fires > 0
                            && snapshot.units[unit_id.index()].trigger_fire_counts[idx]
                                >= trig.max_fires
                        {
                            continue;
                        }
                        if let Some(filter) = trig.source_filter {
                            if source_tag != Some(filter) {
                                continue;
                            }
                        }
                        if let Some(dt_filter) = trig.damage_type_filter {
                            if damage_type != Some(dt_filter) {
                                continue;
                            }
                        }

                        let mut disarm_hp_below = false;
                        let event_matches = match (trig.event, event) {
                            (TriggerEventKind::OnCombatStart, TriggerEventKind::OnCombatStart)
                            | (
                                TriggerEventKind::OnBasicAttackStart,
                                TriggerEventKind::OnBasicAttackStart,
                            )
                            | (
                                TriggerEventKind::OnBasicAttackHit,
                                TriggerEventKind::OnBasicAttackHit,
                            )
                            | (TriggerEventKind::OnSpellCast, TriggerEventKind::OnSpellCast)
                            | (TriggerEventKind::OnDamageDealt, TriggerEventKind::OnDamageDealt)
                            | (TriggerEventKind::OnDamageTaken, TriggerEventKind::OnDamageTaken)
                            | (TriggerEventKind::OnKill, TriggerEventKind::OnKill)
                            | (TriggerEventKind::OnCrit, TriggerEventKind::OnCrit)
                            | (
                                TriggerEventKind::OnPeriodic { .. },
                                TriggerEventKind::OnPeriodic { .. },
                            ) => true,
                            (
                                TriggerEventKind::OnHpBelowRatio(thresh),
                                TriggerEventKind::OnHpBelowRatio(current_ratio),
                            ) => {
                                let armed = snapshot.units[unit_id.index()].hp_below_armed[idx];
                                if current_ratio < thresh && armed {
                                    disarm_hp_below = true;
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !event_matches {
                            continue;
                        }

                        // Layer 2: per-root-chain (UnitId, TriggerId, Target) dedup.
                        // Keying EventOther debuffs (e.g. Morello/RedBuff/LW/Void/TF Burn) by
                        // victim allows Trickshot ricochets to apply debuffs to each distinct
                        // bounce target while preserving strict anti-loop protection.
                        let dedup_target = if matches!(
                            trig.action,
                            TriggerAction::ApplyBuff {
                                target: TriggerTarget::EventOther,
                                ..
                            }
                        ) {
                            other.unwrap_or(unit_id)
                        } else {
                            unit_id
                        };
                        if chain_dedup
                            .as_slice()
                            .iter()
                            .any(|&(uid, tid, tgt)| {
                                uid == unit_id && tid == trig.id && tgt == dedup_target
                            })
                        {
                            continue;
                        }

                        // Layer 1: triplet ICD check
                        let icd_target = other.unwrap_or(unit_id);
                        let check_icd =
                            trig.icd_sec > 0.0 && (!trig.icd_periodic_only || is_periodic);
                        if check_icd
                            && !check_and_set_icd(
                                snapshot,
                                IcdQuery {
                                    effect_id: trig.effect_id,
                                    caster: unit_id,
                                    target: icd_target,
                                    icd_sec: trig.icd_sec,
                                    periodic_only: trig.icd_periodic_only,
                                },
                                ev.depth,
                                *events_processed,
                            )?
                        {
                            continue;
                        }

                        chain_dedup
                            .try_push((unit_id, trig.id, dedup_target))
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("chain_dedup"),
                                depth: ev.depth,
                                events_processed: *events_processed,
                            })?;
                        if disarm_hp_below {
                            snapshot.units[unit_id.index()].hp_below_armed[idx] = false;
                        }
                        snapshot.units[unit_id.index()].trigger_fire_counts[idx] =
                            snapshot.units[unit_id.index()].trigger_fire_counts[idx]
                                .saturating_add(1);
                        matched_actions
                            .try_push((idx, trig.action))
                            .map_err(|_| SimError::BudgetExceeded {
                                tick: snapshot.tick,
                                time_sec: snapshot.time_sec,
                                kind: BudgetKind::FixedCapacity("matched_actions"),
                                depth: ev.depth,
                                events_processed: *events_processed,
                            })?;
                    }

                    // Convert matched actions into causal events (pushed in reverse for forward execution).
                    let mut spawned: FixedVec<CausalEventKind, MAX_UNIT_TRIGGERS> = FixedVec::new();
                    let spawn_cap_err = |snap: &CombatSnapshot, ev_cnt: u32| {
                        SimError::BudgetExceeded {
                            tick: snap.tick,
                            time_sec: snap.time_sec,
                            kind: BudgetKind::FixedCapacity("spawned_actions"),
                            depth: next_depth,
                            events_processed: ev_cnt,
                        }
                    };
                    for (_, action) in matched_actions.as_slice() {
                        match *action {
                            TriggerAction::ApplyBuff {
                                target,
                                effect_id,
                                policy,
                                kind,
                                duration_sec,
                            } => {
                                if let Some(tid) =
                                    resolve_trigger_target(snapshot, unit_id, other, target)
                                {
                                    spawned
                                        .try_push(CausalEventKind::ApplyBuff {
                                            source: unit_id,
                                            target: tid,
                                            effect_id,
                                            policy,
                                            kind,
                                            duration_sec,
                                        })
                                        .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                                }
                            }
                            TriggerAction::DealDamage {
                                target,
                                effect_id,
                                damage_type,
                                source_tag,
                                base,
                                ad_ratio,
                                ap_ratio,
                                max_hp_ratio,
                                can_crit,
                                execute_threshold,
                                bypass_shields,
                            } => {
                                if let Some(tid) =
                                    resolve_trigger_target(snapshot, unit_id, other, target)
                                {
                                    let (
                                        raw_dmg,
                                        team,
                                        dmg_amp,
                                        weakness,
                                        armor_ig,
                                        mr_ig,
                                        omnivamp,
                                        primary_target,
                                    ) = match snapshot.unit(unit_id) {
                                        Some(u) => (
                                            base + u.computed.ad * ad_ratio
                                                + (u.computed.ap / 100.0) * ap_ratio
                                                + u.computed.max_hp * max_hp_ratio,
                                            u.team,
                                            u.computed.dmg_amp,
                                            u.computed.weakness,
                                            u.computed.armor_ignore,
                                            u.computed.mr_ignore,
                                            u.computed.omnivamp,
                                            u.target,
                                        ),
                                        None => continue,
                                    };
                                    let effective_can_crit = can_crit
                                        || (source_tag == DamageSourceTag::Spell
                                            && snapshot
                                                .unit(unit_id)
                                                .is_some_and(|u| u.computed.spell_crit_sources > 0));
                                    let (is_crit, crit_mult) = if effective_can_crit {
                                        roll_crit(snapshot, unit_id)
                                    } else {
                                        (false, 1.0)
                                    };
                                    spawned
                                        .try_push(CausalEventKind::DamageHit {
                                            victim: tid,
                                            hit: HitSnapshot {
                                                attacker_id: unit_id,
                                                attacker_team: team,
                                                effect_id,
                                                damage_type,
                                                source_tag,
                                                raw_base_damage: raw_dmg,
                                                can_crit: effective_can_crit,
                                                is_crit,
                                                crit_mult,
                                                dmg_amp,
                                                attacker_weakness: weakness,
                                                armor_ignore: armor_ig,
                                                mr_ignore: mr_ig,
                                                omnivamp,
                                                execute_threshold,
                                                bypass_shields,
                                                skip_vuln: false,
                                                primary_target,
                                                on_kill_reg: None,
                                            },
                                            is_periodic: false,
                                        })
                                        .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                                }
                            }
                            TriggerAction::ApplyShield {
                                target,
                                effect_id,
                                base,
                                max_hp_ratio,
                                ap_ratio,
                                duration_sec,
                            } => {
                                if let Some(tid) =
                                    resolve_trigger_target(snapshot, unit_id, other, target)
                                {
                                    let raw = snapshot.unit(unit_id).map_or(base, |u| {
                                        base + u.computed.max_hp * max_hp_ratio
                                            + (u.computed.ap / 100.0) * ap_ratio
                                    });
                                    spawned
                                        .try_push(CausalEventKind::ApplyShield {
                                            source: unit_id,
                                            target: tid,
                                            effect_id,
                                            raw_amount: raw,
                                            duration_sec,
                                        })
                                        .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                                }
                            }
                            TriggerAction::ApplyHeal {
                                target,
                                base,
                                max_hp_ratio,
                                ap_ratio,
                            } => {
                                if let Some(tid) =
                                    resolve_trigger_target(snapshot, unit_id, other, target)
                                {
                                    let raw = snapshot.unit(unit_id).map_or(base, |u| {
                                        base + u.computed.max_hp * max_hp_ratio
                                            + (u.computed.ap / 100.0) * ap_ratio
                                    });
                                    spawned
                                        .try_push(CausalEventKind::ApplyHeal {
                                            healer: unit_id,
                                            recipient: tid,
                                            raw_amount: raw,
                                        })
                                        .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                                }
                            }
                            TriggerAction::GrantMana {
                                target,
                                amount,
                                apply_mana_amp,
                            } => {
                                if let Some(tid) =
                                    resolve_trigger_target(snapshot, unit_id, other, target)
                                {
                                    spawned
                                        .try_push(CausalEventKind::GrantMana {
                                            target: tid,
                                            amount,
                                            apply_amp: apply_mana_amp,
                                        })
                                        .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                                }
                            }
                            TriggerAction::ClearAggroOnSelf => {
                                spawned
                                    .try_push(CausalEventKind::ClearAggroOn { target: unit_id })
                                    .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                            }
                            TriggerAction::GrantPreShieldInterceptor { interceptor } => {
                                let tick = snapshot.tick;
                                let time_sec = snapshot.time_sec;
                                if let Some(u) = snapshot.unit_mut(unit_id) {
                                    if let Some(existing) = u
                                        .interceptors
                                        .as_mut_slice()
                                        .iter_mut()
                                        .find(|i| i.id == interceptor.id)
                                    {
                                        *existing = interceptor;
                                    } else {
                                        u.interceptors.try_push(interceptor).map_err(|_| {
                                            SimError::BudgetExceeded {
                                                tick,
                                                time_sec,
                                                kind: BudgetKind::FixedCapacity(
                                                    "unit_interceptors",
                                                ),
                                                depth: ev.depth,
                                                events_processed: *events_processed,
                                            }
                                        })?;
                                    }
                                }
                            }
                            TriggerAction::SetMinHpClamp { value, is_ratio } => {
                                if let Some(u) = snapshot.unit_mut(unit_id) {
                                    let floor = if is_ratio {
                                        u.computed.max_hp * value
                                    } else {
                                        value
                                    };
                                    u.min_hp_clamp = Some(floor.max(1.0));
                                }
                            }
                            TriggerAction::SpawnSummon {
                                template_id,
                                count,
                                max_alive,
                                near_target,
                            } => {
                                spawned
                                    .try_push(CausalEventKind::SpawnSummon {
                                        summoner: unit_id,
                                        template_id,
                                        count,
                                        max_alive,
                                        near_target,
                                    })
                                    .map_err(|_| spawn_cap_err(snapshot, *events_processed))?;
                            }
                        }
                    }

                    for child in spawned.as_slice().iter().rev() {
                        push_child(
                            &mut dfs_stack,
                            snapshot,
                            config,
                            next_depth,
                            *events_processed,
                            child.clone(),
                        )?;
                    }
                }
            }
        }
    }
    root_queue.clear();
    Ok(())
}
