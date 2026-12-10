//! Frame-by-frame replay recording exporter conforming to `tft_schema::ReplayRecording`.

use crate::compiler::CompiledMatchup;
use tft_board::{BOARD_COLS, BOARD_ROWS};
use tft_schema::{
    BoardDims, ReplayFrame, ReplayOutcome, ReplayProjectileFrame, ReplayRecording,
    ReplayShieldSlice, ReplayTraceEvent, ReplayUnitFrame, ReplayUnitStats, ReplayZoneFrame,
};
use tft_sim_core::{
    outcome_hash, step_tick, AaPhase, BuffKind, CombatOutcomeSummary, CombatSnapshot, CombatTrace,
    CombatWinner, DamageType, SimError, Team, TraceEntry, UntargetableState,
};

/// Simulates `compiled` tick-by-tick with full causal tracing enabled and exports a canonical
/// `ReplayRecording` ready for `tools/web-replay`.
pub fn simulate_with_replay(
    compiled: &CompiledMatchup,
) -> Result<(CombatOutcomeSummary, ReplayRecording), SimError> {
    let mut snapshot = compiled.snapshot.clone();
    let mut config = compiled.config.clone();
    config.trace_mode = true;
    snapshot.validate(&config)?;

    let mut trace = CombatTrace::new();
    let mut frames: Vec<ReplayFrame> = Vec::with_capacity(512);

    // Capture initial tick-0 setup frame before stepping combat.
    frames.push(capture_replay_frame(&snapshot));

    let outcome = loop {
        let maybe_done = step_tick(&mut snapshot, &compiled.registry, &config, Some(&mut trace))?;
        frames.push(capture_replay_frame(&snapshot));
        if let Some(summary) = maybe_done {
            break summary;
        }
    };

    let events: Vec<ReplayTraceEvent> = trace.entries.iter().map(convert_trace_entry).collect();
    let hash = outcome_hash(&outcome);

    let replay = ReplayRecording {
        schema_version: 1,
        track_label: compiled.track_label.clone(),
        patch: compiled.patch.clone(),
        seed: compiled.seed,
        stage: compiled.stage,
        dt: config.dt,
        board: BoardDims {
            rows: BOARD_ROWS as u8,
            cols: BOARD_COLS as u8,
        },
        units_meta: compiled.units_meta.clone(),
        frames,
        events,
        outcome: ReplayOutcome {
            winner: winner_to_str(outcome.winner).to_string(),
            duration_sec: outcome.duration_sec,
            surviving_non_summon_count: outcome.surviving_non_summon_count,
            outcome_hash: format!("0x{hash:016x}"),
        },
    };

    Ok((outcome, replay))
}

/// Captures a single `ReplayFrame` from the current `CombatSnapshot` state.
pub fn capture_replay_frame(snapshot: &CombatSnapshot) -> ReplayFrame {
    let mut units: Vec<ReplayUnitFrame> = Vec::with_capacity(snapshot.units.len());

    for u in snapshot.units.as_slice() {
        // Gather active shield slices sorted by shortest remaining duration (tie-break buff seq asc),
        // matching `IndependentShieldQueue` consumption order.
        let mut active_shields: Vec<(f32, u32, f32)> = Vec::new();
        let mut burning = false;
        for b in snapshot.buffs.as_slice() {
            if b.target != u.id || (!b.is_permanent && b.remaining_sec <= 0.0) {
                continue;
            }
            match b.kind {
                BuffKind::Shield { amount } if amount > 0.0 => {
                    let sort_rem = if b.is_permanent {
                        f32::MAX
                    } else {
                        b.remaining_sec
                    };
                    active_shields.push((sort_rem, b.id, amount));
                }
                BuffKind::Burn { .. } => {
                    burning = true;
                }
                _ => {}
            }
        }
        active_shields.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut shield_total = 0.0_f32;
        let shields: Vec<ReplayShieldSlice> = active_shields
            .into_iter()
            .map(|(rem, _, amount)| {
                shield_total += amount;
                ReplayShieldSlice {
                    amount,
                    remaining_sec: if rem == f32::MAX { 999.0 } else { rem },
                }
            })
            .collect();

        let casting = snapshot
            .executions
            .as_slice()
            .iter()
            .any(|e| e.caster == u.id && e.pc != u16::MAX);

        units.push(ReplayUnitFrame {
            id: u.id.0,
            alive: u.alive,
            pending_death: u.pending_death,
            reserved_tile: u.reserved_tile.0,
            hitbox_tile: u.hitbox_tile.0,
            pos_x: u.pos_xy.0,
            pos_y: u.pos_xy.1,
            hp: u.current_hp,
            max_hp: u.computed.max_hp,
            shield_total,
            shields,
            mana: u.current_mana,
            max_mana: u.effective_max_mana(),
            banked_mana: u.banked_mana,
            mana_lock_timer: u.mana_lock_timer,
            cc_timer: u.cc_timer,
            untargetable: untargetable_to_str(u.untargetable).to_string(),
            target: u.target.map(|t| t.0),
            aa_phase: aa_phase_to_str(u.aa_phase).to_string(),
            casting,
            burning,
            grievous_wounds: u.computed.grievous_wounds > 0.0,
            stats: ReplayUnitStats {
                ad: u.computed.ad,
                ap: u.computed.ap,
                armor: u.computed.armor,
                mr: u.computed.mr,
                as_: u.computed.attack_speed,
                crit_rate: u.computed.crit_rate,
                crit_mult: u.computed.crit_mult + u.computed.extra_spell_crit_mult,
                dmg_amp: u.computed.dmg_amp,
                omnivamp: u.computed.omnivamp,
                heal_shield_power: u.computed.heal_shield_power,
            },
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
            spell_cast_count: u.spell_cast_count,
            kills: u.kills,
        });
    }

    let projectiles: Vec<ReplayProjectileFrame> = snapshot
        .projectiles
        .as_slice()
        .iter()
        .map(|p| ReplayProjectileFrame {
            id: p.id,
            attacker_team: team_to_str(p.hit.attacker_team).to_string(),
            pos_x: p.pos_xy.0,
            pos_y: p.pos_xy.1,
            target_x: p.target_pos_xy.0,
            target_y: p.target_pos_xy.1,
            damage_type: damage_type_to_str(p.hit.damage_type).to_string(),
            homing: p.homing,
        })
        .collect();

    let zones: Vec<ReplayZoneFrame> = snapshot
        .zones
        .as_slice()
        .iter()
        .map(|z| ReplayZoneFrame {
            id: z.id,
            team: team_to_str(z.team).to_string(),
            center_x: z.center_xy.0,
            center_y: z.center_xy.1,
            radius_hex: z.radius_hex,
            remaining_sec: z.remaining_sec,
            damage_type: damage_type_to_str(z.damage_type).to_string(),
            is_friendly: z.is_friendly,
        })
        .collect();

    ReplayFrame {
        tick: snapshot.tick,
        time_sec: snapshot.time_sec,
        overtime_stacks: snapshot.overtime_stacks,
        units,
        projectiles,
        zones,
    }
}

fn convert_trace_entry(e: &TraceEntry) -> ReplayTraceEvent {
    ReplayTraceEvent {
        tick: e.tick,
        time_sec: e.time_sec,
        depth: e.depth,
        kind: normalize_trace_kind(e.kind).to_string(),
        source: e.source,
        target: e.target,
        amount: e.amount,
    }
}

fn normalize_trace_kind(raw: &'static str) -> &'static str {
    match raw {
        "damage_hit" => "DamageHit",
        "damage_kill" => "DamageKill",
        "apply_buff" => "ApplyBuff",
        "apply_shield" => "ApplyShield",
        "apply_heal" => "ApplyHeal",
        "grant_mana" => "GrantMana",
        "grant_mana_refund" => "GrantManaRefund",
        "clear_aggro" => "ClearAggro",
        other => other,
    }
}

#[inline]
const fn team_to_str(team: Team) -> &'static str {
    match team {
        Team::Blue => "Blue",
        Team::Red => "Red",
    }
}

#[inline]
const fn winner_to_str(winner: CombatWinner) -> &'static str {
    match winner {
        CombatWinner::Blue => "Blue",
        CombatWinner::Red => "Red",
        CombatWinner::Draw => "Draw",
    }
}

#[inline]
const fn damage_type_to_str(dt: DamageType) -> &'static str {
    match dt {
        DamageType::Physical => "Physical",
        DamageType::Magic => "Magic",
        DamageType::True => "True",
    }
}

#[inline]
const fn untargetable_to_str(st: UntargetableState) -> &'static str {
    match st {
        UntargetableState::Targetable => "Targetable",
        UntargetableState::UntargetableByAttack => "UntargetableByAttack",
        UntargetableState::UntargetableAll => "UntargetableAll",
    }
}

#[inline]
const fn aa_phase_to_str(phase: AaPhase) -> &'static str {
    match phase {
        AaPhase::Idle => "Idle",
        AaPhase::Windup { .. } => "Windup",
        AaPhase::Backswing { .. } => "Backswing",
    }
}
