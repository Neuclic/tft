//! Section 4.2 damage pipeline, pre-shield interceptors, shield queue, execute, vamp, healing, and mana math.

use crate::config::{BudgetKind, SimConfig, SimError, VulnerabilityMode};
use crate::rng::{rand_f32_01, RngChannel};
use crate::state::{BuffInstance, CombatSnapshot, HitSnapshot, UnitState};
use crate::types::{
    BuffKind, DamageSourceTag, DamageType, DynamicAuraPredicate, EffectId,
    PreShieldInterceptorKind, Role, StackingPolicy, TriggerEventKind, UnitId,
    MAX_UNIT_INTERCEPTORS,
};

/// Result of resolving a single damage hit against a victim.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DamageOutcome {
    pub d_pre: f32,
    pub d_post: f32,
    pub shield_absorbed: f32,
    pub hp_damage: f32,
    pub killed: bool,
    pub executed: bool,
    pub redirected_to: Option<(UnitId, f32)>,
    pub redirects: [(UnitId, f32); MAX_UNIT_INTERCEPTORS],
    pub redirect_count: u8,
}

#[inline]
fn has_hp_dynamic_aura(snapshot: &CombatSnapshot, target_id: UnitId) -> bool {
    snapshot.buffs.as_slice().iter().any(|b| {
        b.target == target_id
            && matches!(
                b.policy,
                StackingPolicy::DynamicAura {
                    predicate: DynamicAuraPredicate::HpBelowRatio(_)
                        | DynamicAuraPredicate::HpAboveRatio(_)
                }
            )
    })
}

/// Rolls crit for an attacker using `RngChannel::Crit` and increments `attacker.crit_counter`.
#[inline]
pub fn roll_crit(snapshot: &mut CombatSnapshot, attacker_id: UnitId) -> (bool, f32) {
    let match_seed = snapshot.match_seed;
    let Some(attacker) = snapshot.unit_mut(attacker_id) else {
        return (false, 1.0);
    };
    let crit_rate = attacker.computed.crit_rate;
    let crit_mult = attacker.computed.crit_mult + attacker.computed.extra_spell_crit_mult;
    let uid = attacker.uid;
    let counter = attacker.crit_counter;
    attacker.crit_counter = attacker.crit_counter.wrapping_add(1);
    let roll = rand_f32_01(match_seed, RngChannel::Crit, uid, counter);
    if roll < crit_rate {
        (true, crit_mult)
    } else {
        (false, 1.0)
    }
}

/// Computes `D_pre` from a `HitSnapshot` against a victim.
#[inline]
pub fn compute_d_pre(
    hit: &HitSnapshot,
    victim_vulnerable: f32,
    attacker_weakness: f32,
    config: &SimConfig,
) -> f32 {
    let takes_amp = match hit.source_tag {
        DamageSourceTag::Burn | DamageSourceTag::Bleed | DamageSourceTag::Reflect => false,
        DamageSourceTag::ItemProc => config.damage_flags.item_proc_takes_amp,
        DamageSourceTag::BasicAttack | DamageSourceTag::Spell => {
            if hit.damage_type == DamageType::True && hit.source_tag == DamageSourceTag::Spell {
                config.damage_flags.spell_true_dmg_takes_amp
            } else {
                true
            }
        }
    };

    let crit_mult = if hit.is_crit { hit.crit_mult } else { 1.0 };
    let mut amp_sum = if takes_amp {
        hit.dmg_amp - attacker_weakness
    } else {
        0.0
    };

    if !hit.skip_vuln
        && hit.source_tag != DamageSourceTag::Bleed
        && config.vuln_mode == VulnerabilityMode::AdditiveWithDmgAmp
        && (hit.damage_type != DamageType::True || config.true_takes_vulnerable)
    {
        amp_sum += victim_vulnerable;
    }

    let amp_mult = (1.0 + amp_sum).max(0.0);
    let mut d_pre = (hit.raw_base_damage * crit_mult * amp_mult).max(0.0);
    if config.global_damage_mult != 1.0 {
        d_pre *= config.global_damage_mult;
    }
    if hit.source_tag == DamageSourceTag::Spell && config.global_spell_damage_mult != 1.0 {
        d_pre *= config.global_spell_damage_mult;
    }
    d_pre.max(0.0)
}

/// Computes `D_post` from `D_pre` applying resistance, shred/ignore, vulnerability, and DR.
#[inline]
pub fn compute_d_post(
    d_pre: f32,
    hit: &HitSnapshot,
    victim: &UnitState,
    is_primary_target: bool,
    config: &SimConfig,
) -> f32 {
    if hit.damage_type == DamageType::True {
        let vuln_mult = if !hit.skip_vuln
            && hit.source_tag != DamageSourceTag::Bleed
            && config.true_takes_vulnerable
            && config.vuln_mode == VulnerabilityMode::IndependentMultiplier
        {
            (1.0 + victim.computed.vulnerable).max(0.0)
        } else {
            1.0
        };
        return (d_pre * vuln_mult).max(0.0);
    }

    let (panel_r, flat_red, pct_shred, ignore_ratio) = match hit.damage_type {
        DamageType::Physical => (
            victim.computed.armor,
            victim.computed.armor_flat_shred,
            victim.computed.armor_pct_shred,
            hit.armor_ignore,
        ),
        DamageType::Magic => (
            victim.computed.mr,
            victim.computed.mr_flat_shred,
            victim.computed.mr_pct_shred,
            hit.mr_ignore,
        ),
        DamageType::True => unreachable!(),
    };

    let r_eff = (panel_r - flat_red).max(0.0)
        * (1.0 - pct_shred.clamp(0.0, 1.0))
        * (1.0 - ignore_ratio.clamp(0.0, 1.0));
    let mitigation = 100.0 / (100.0 + r_eff);

    let vuln_mult =
        if !hit.skip_vuln && config.vuln_mode == VulnerabilityMode::IndependentMultiplier {
            (1.0 + victim.computed.vulnerable).max(0.0)
        } else {
            1.0
        };

    let non_target_mult = if !is_primary_target {
        (1.0 - victim.base.non_target_dr).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dr_mult = victim.computed.mult_dr_factor * non_target_mult;

    (d_pre * mitigation * vuln_mult * dr_mult - victim.computed.flat_dr).max(0.0)
}

/// Applies pre-shield interceptors, shield queue deduction, HP loss, min-HP clamp,
/// immediate execute, omnivamp, and tank damage mana.
pub fn resolve_damage_application(
    snapshot: &mut CombatSnapshot,
    victim_id: UnitId,
    hit: &HitSnapshot,
    config: &SimConfig,
) -> DamageOutcome {
    let empty_outcome = DamageOutcome {
        d_pre: 0.0,
        d_post: 0.0,
        shield_absorbed: 0.0,
        hp_damage: 0.0,
        killed: false,
        executed: false,
        redirected_to: None,
        redirects: [(UnitId(0), 0.0); MAX_UNIT_INTERCEPTORS],
        redirect_count: 0,
    };
    let Some(victim_ref) = snapshot.unit(victim_id) else {
        return empty_outcome;
    };
    if !victim_ref.alive || victim_ref.pending_death {
        return empty_outcome;
    }

    let attacker_output_mult = if hit.attacker_id != victim_id {
        snapshot
            .unit(hit.attacker_id)
            .map_or(1.0, |a| a.damage_output_mult)
    } else {
        1.0
    };
    let scaled_hit = if (attacker_output_mult - 1.0).abs() > 1e-6 {
        let mut h = *hit;
        h.raw_base_damage *= attacker_output_mult.max(0.0);
        h
    } else {
        *hit
    };
    let hit = &scaled_hit;

    let victim_ref = &snapshot.units[victim_id.index()];
    let attacker_weakness = hit.attacker_weakness;
    let is_primary_target = hit
        .primary_target
        .or_else(|| snapshot.unit(hit.attacker_id).and_then(|a| a.target))
        == Some(victim_id);

    let d_pre = compute_d_pre(hit, victim_ref.computed.vulnerable, attacker_weakness, config);
    let d_post = compute_d_post(d_pre, hit, victim_ref, is_primary_target, config);

    // Step 1: PreShieldInterceptors
    let mut remaining = d_post;
    let mut bleed_added = 0.0_f32;
    let mut bleed_dur = 0.0_f32;
    let mut redirected_to: Option<(UnitId, f32)> = None;
    let mut redirects = [(UnitId(0), 0.0_f32); MAX_UNIT_INTERCEPTORS];
    let mut redirect_count: u8 = 0;
    let mut total_redirected = 0.0_f32;

    let interceptor_count = victim_ref.interceptors.len();
    for i in 0..interceptor_count {
        let interceptor = snapshot.units[victim_id.index()].interceptors[i];
        match interceptor.kind {
            PreShieldInterceptorKind::DeathsDefiance {
                ratio,
                bleed_duration_sec,
            } => {
                if matches!(hit.damage_type, DamageType::Physical | DamageType::Magic)
                    && hit.source_tag != DamageSourceTag::Bleed
                {
                    let cut = remaining * ratio.clamp(0.0, 1.0);
                    remaining -= cut;
                    bleed_added += cut;
                    bleed_dur = bleed_duration_sec.max(config.dt);
                }
            }
            PreShieldInterceptorKind::DamageRedirect { partner, ratio } => {
                if partner != victim_id
                    && snapshot
                        .unit(partner)
                        .is_some_and(|p| p.alive && !p.pending_death)
                {
                    let redir = remaining * ratio.clamp(0.0, 1.0);
                    remaining -= redir;
                    total_redirected += redir;
                    if redirected_to.is_none() {
                        redirected_to = Some((partner, redir));
                    }
                    if (redirect_count as usize) < MAX_UNIT_INTERCEPTORS {
                        redirects[redirect_count as usize] = (partner, redir);
                        redirect_count += 1;
                    }
                }
            }
        }
    }

    if bleed_added > 0.0 {
        let v = &mut snapshot.units[victim_id.index()];
        v.bleed_pool += bleed_added;
        v.bleed_timer = bleed_dur;
        v.bleed_dps = v.bleed_pool / bleed_dur;
        if hit.attacker_id != victim_id {
            v.bleed_source = Some((hit.attacker_id, hit.attacker_team));
        }
    }

    // Step 2: IndependentShieldQueue (shortest remaining_sec first, tie-break created_seq asc)
    let main_post_kept = remaining;
    let mut shield_absorbed = 0.0_f32;
    if !hit.bypass_shields && remaining > 0.0 && !snapshot.buffs.is_empty() {
        // Collect indices of active shields on victim (compact stack buffer, zero heap).
        const MAX_UNIT_SHIELDS: usize = 32;
        let mut shield_indices = [(0usize, 0.0_f32, 0u32); MAX_UNIT_SHIELDS];
        let mut shield_count = 0usize;
        for (idx, buff) in snapshot.buffs.iter().enumerate() {
            if buff.target == victim_id
                && buff.policy == StackingPolicy::IndependentShieldQueue
                && (buff.is_permanent || buff.remaining_sec > 0.0)
            {
                if let BuffKind::Shield { amount } = buff.kind {
                    if amount > 0.0 && shield_count < MAX_UNIT_SHIELDS {
                        let rem_key = if buff.is_permanent {
                            f32::MAX
                        } else {
                            buff.remaining_sec
                        };
                        shield_indices[shield_count] = (idx, rem_key, buff.id);
                        shield_count += 1;
                    }
                }
            }
        }

        if shield_count > 1 {
            shield_indices[..shield_count].sort_unstable_by(|a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2))
            });
        }

        for &(buff_idx, _, _) in &shield_indices[..shield_count] {
            if remaining <= 0.0 {
                break;
            }
            let shield_source = snapshot.buffs[buff_idx].source;
            let absorbed_here =
                if let BuffKind::Shield { ref mut amount } = snapshot.buffs[buff_idx].kind {
                    let absorb = remaining.min(*amount);
                    *amount -= absorb;
                    remaining -= absorb;
                    shield_absorbed += absorb;
                    absorb
                } else {
                    0.0
                };
            if absorbed_here > 0.0 {
                if let Some(src_u) = snapshot.unit_mut(shield_source) {
                    src_u.shield_absorbed_done += absorbed_here;
                }
            }
        }

        // Clean up depleted shields immediately so state stays crisp.
        if shield_absorbed > 0.0 {
            snapshot.buffs.retain(|b| {
                !matches!(b.kind, BuffKind::Shield { amount } if amount <= 0.0)
            });
        }
    }

    // Step 3: HP deduction + MinHpClamp + BonusTrueDmgPct Rider + Immediate Execute
    let (attacker_bonus_true_pct, attacker_exec_thresh) = if hit.attacker_id != victim_id {
        snapshot.unit(hit.attacker_id).map_or((0.0, 0.0), |a| {
            (a.computed.bonus_true_dmg_pct, a.computed.execute_threshold)
        })
    } else {
        (0.0, 0.0)
    };

    let bonus_true_raw = if attacker_bonus_true_pct > 0.0
        && matches!(
            hit.source_tag,
            DamageSourceTag::BasicAttack | DamageSourceTag::Spell
        )
        && hit.damage_type != DamageType::True
        && main_post_kept > 0.0
    {
        main_post_kept * attacker_bonus_true_pct
    } else {
        0.0
    };

    let mut bonus_true_shield_absorbed = 0.0_f32;
    let mut bonus_true_rem = bonus_true_raw;
    if !hit.bypass_shields && bonus_true_rem > 0.0 && !snapshot.buffs.is_empty() {
        for buff in snapshot.buffs.as_mut_slice() {
            if bonus_true_rem <= 0.0 {
                break;
            }
            if buff.target == victim_id
                && buff.policy == StackingPolicy::IndependentShieldQueue
                && (buff.is_permanent || buff.remaining_sec > 0.0)
            {
                let shield_source = buff.source;
                let absorbed_here = if let BuffKind::Shield { ref mut amount } = buff.kind {
                    if *amount > 0.0 {
                        let absorb = bonus_true_rem.min(*amount);
                        *amount -= absorb;
                        bonus_true_rem -= absorb;
                        bonus_true_shield_absorbed += absorb;
                        absorb
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if absorbed_here > 0.0 {
                    if let Some(src_u) = snapshot.units.get_mut(shield_source.index()) {
                        src_u.shield_absorbed_done += absorbed_here;
                    }
                }
            }
        }
        if bonus_true_shield_absorbed > 0.0 {
            snapshot
                .buffs
                .retain(|b| !matches!(b.kind, BuffKind::Shield { amount } if amount <= 0.0));
        }
    }

    let atk_team_idx = hit.attacker_team.index();
    let team_exec_avail = hit.attacker_id != victim_id
        && snapshot.team_execute_budget[atk_team_idx] > 0
        && snapshot.team_execute_threshold[atk_team_idx] > 0.0;
    let team_exec_thresh = if team_exec_avail {
        snapshot.team_execute_threshold[atk_team_idx]
    } else {
        0.0
    };

    let mut used_team_exec = false;
    let v = &mut snapshot.units[victim_id.index()];
    let pre_hit_hp = v.current_hp;
    let mut main_hp_damage = remaining.min(v.current_hp).max(0.0);
    v.current_hp -= main_hp_damage;

    let mut main_clamp_saved = 0.0_f32;
    if let Some(floor) = v.min_hp_clamp {
        let effective_floor = floor.min(pre_hit_hp);
        if v.current_hp < effective_floor {
            let saved = effective_floor - v.current_hp;
            main_clamp_saved = saved;
            main_hp_damage = (main_hp_damage - saved).max(0.0);
            v.current_hp = effective_floor;
        }
    }

    let mut bonus_true_hp_damage = 0.0_f32;
    let mut bonus_true_clamp_saved = 0.0_f32;
    if bonus_true_rem > 0.0 && v.current_hp > 0.0 {
        let pre_true_hp = v.current_hp;
        bonus_true_hp_damage = bonus_true_rem.min(v.current_hp).max(0.0);
        v.current_hp -= bonus_true_hp_damage;
        if let Some(floor) = v.min_hp_clamp {
            let effective_floor = floor.min(pre_true_hp);
            if v.current_hp < effective_floor {
                let saved = effective_floor - v.current_hp;
                bonus_true_clamp_saved = saved;
                bonus_true_hp_damage = (bonus_true_hp_damage - saved).max(0.0);
                v.current_hp = effective_floor;
            }
        }
    }

    let mut executed = false;
    let mut execute_true_dmg = 0.0_f32;
    let unit_exec_thresh = hit.execute_threshold.unwrap_or(0.0).max(attacker_exec_thresh);
    if !matches!(
        hit.source_tag,
        DamageSourceTag::Burn | DamageSourceTag::Bleed
    ) && v.current_hp > 0.0
        && v.min_hp_clamp.is_none()
    {
        let ratio = v.current_hp / v.computed.max_hp.max(1e-6);
        if unit_exec_thresh > 0.0 && ratio < unit_exec_thresh {
            execute_true_dmg = v.current_hp;
            v.current_hp = 0.0;
            executed = true;
        } else if team_exec_thresh > 0.0 && ratio < team_exec_thresh {
            execute_true_dmg = v.current_hp;
            v.current_hp = 0.0;
            executed = true;
            used_team_exec = true;
        }
    }

    let shield_absorbed_total = shield_absorbed + bonus_true_shield_absorbed;
    let hp_damage = main_hp_damage + bonus_true_hp_damage + execute_true_dmg;

    let killed = if v.current_hp <= 0.0 {
        v.current_hp = 0.0;
        v.pending_death = true;
        true
    } else {
        false
    };

    // Update combat counters:
    // - `effective_total` stays strictly clamped to actual shield+HP lost (for Omnivamp physics).
    // - `metered_total` matches official TFT `battle_stats` (post-mitigation damage dealt including
    //   lethal overkill, respecting `min_hp_clamp`, and crediting bonus true rider + execute lethal to true dmg).
    let blocked = (d_pre - d_post).max(0.0);
    let main_effective = shield_absorbed + main_hp_damage;
    let extra_true_effective = bonus_true_shield_absorbed + bonus_true_hp_damage + execute_true_dmg;
    let effective_total = main_effective + extra_true_effective;

    let main_metered = (main_post_kept - main_clamp_saved).max(0.0);
    let extra_true_metered =
        (bonus_true_raw - bonus_true_clamp_saved).max(0.0) + execute_true_dmg;
    let metered_total = main_metered + extra_true_metered;

    v.damage_blocked += blocked;
    v.shield_absorbed_taken += shield_absorbed_total;
    v.damage_taken += metered_total;
    if used_team_exec {
        snapshot.team_execute_budget[atk_team_idx] =
            snapshot.team_execute_budget[atk_team_idx].saturating_sub(1);
    }
    if hit.attacker_id != victim_id {
        if let Some(attacker) = snapshot.unit_mut(hit.attacker_id) {
            attacker.damage_dealt += metered_total;
            match hit.damage_type {
                DamageType::Physical => attacker.phy_dmg_dealt += main_metered,
                DamageType::Magic => attacker.mag_dmg_dealt += main_metered,
                DamageType::True => attacker.true_dmg_dealt += main_metered,
            }
            attacker.true_dmg_dealt += extra_true_metered;
            if killed {
                attacker.kills = attacker.kills.saturating_add(1);
            }
        }
    }

    if hp_damage > 0.0 && has_hp_dynamic_aura(snapshot, victim_id) {
        snapshot.units[victim_id.index()].stats_dirty = true;
    }

    // Step 4: Tank damage mana (includes external/item shields via d_post; never banked).
    // Skip Bleed ticks (victim already received full pre/post-mit mana on the initial pre-DD hit),
    // and scale down by redirected fraction so linked partners do not double-generate mana.
    if hit.source_tag != DamageSourceTag::Bleed {
        let kept_share = if total_redirected > 0.0 && d_post > 0.0 {
            ((d_post - total_redirected) / d_post).clamp(0.0, 1.0)
        } else {
            1.0
        };
        grant_damage_mana(
            &mut snapshot.units[victim_id.index()],
            d_pre * kept_share,
            d_post * kept_share,
            config,
        );
    }

    // Step 5: Omnivamp (shield_absorbed + hp_damage, only if attacker alive & not pending_death)
    if hit.omnivamp > 0.0
        && effective_total > 0.0
        && !matches!(
            hit.source_tag,
            DamageSourceTag::Burn | DamageSourceTag::Bleed | DamageSourceTag::Reflect
        )
        && snapshot
            .unit(hit.attacker_id)
            .is_some_and(|a| a.alive && !a.pending_death)
    {
        if snapshot.units[hit.attacker_id.index()].stats_dirty {
            crate::stats::recompute_unit_stats(snapshot, hit.attacker_id, config);
        }
        let vamp_raw = effective_total * hit.omnivamp;
        apply_heal_with_config(snapshot, hit.attacker_id, hit.attacker_id, vamp_raw, config);
    }

    DamageOutcome {
        d_pre,
        d_post: d_post + bonus_true_raw,
        shield_absorbed: shield_absorbed_total,
        hp_damage,
        killed,
        executed,
        redirected_to,
        redirects,
        redirect_count,
    }
}

/// Applies recipient-amplified healing with Grievous Wounds and Overtime healing cut.
pub fn apply_heal(
    snapshot: &mut CombatSnapshot,
    healer_id: UnitId,
    recipient_id: UnitId,
    raw_amount: f32,
) -> f32 {
    apply_heal_scaled(snapshot, healer_id, recipient_id, raw_amount, 1.0)
}

/// Applies recipient-amplified healing scaled by `config.global_heal_mult`.
pub fn apply_heal_with_config(
    snapshot: &mut CombatSnapshot,
    healer_id: UnitId,
    recipient_id: UnitId,
    raw_amount: f32,
    config: &SimConfig,
) -> f32 {
    apply_heal_scaled(
        snapshot,
        healer_id,
        recipient_id,
        raw_amount,
        config.global_heal_mult,
    )
}

fn apply_heal_scaled(
    snapshot: &mut CombatSnapshot,
    healer_id: UnitId,
    recipient_id: UnitId,
    raw_amount: f32,
    global_mult: f32,
) -> f32 {
    let Some(recipient) = snapshot.unit_mut(recipient_id) else {
        return 0.0;
    };
    if !recipient.alive || recipient.pending_death || raw_amount <= 0.0 {
        return 0.0;
    }

    let power = (1.0 + recipient.computed.heal_shield_power).max(0.0);
    let gw = (1.0 - recipient.computed.grievous_wounds).clamp(0.0, 1.0);
    let ot = (1.0 - recipient.computed.overtime_heal_shield_cut).clamp(0.0, 1.0);
    let mut effective = raw_amount * power * gw * ot;
    if global_mult != 1.0 {
        effective *= global_mult.max(0.0);
    }
    let missing = (recipient.computed.max_hp - recipient.current_hp).max(0.0);
    let actual = effective.min(missing);
    recipient.current_hp += actual;

    if actual > 0.0 {
        let ratio = recipient.current_hp / recipient.computed.max_hp.max(1e-6);
        let trig_len = recipient.triggers.len();
        for idx in 0..trig_len {
            let trig = recipient.triggers[idx];
            if let TriggerEventKind::OnHpBelowRatio(thresh) = trig.event {
                if ratio >= thresh
                    && (trig.max_fires == 0 || recipient.trigger_fire_counts[idx] < trig.max_fires)
                {
                    recipient.hp_below_armed[idx] = true;
                }
            }
        }
    }

    if let Some(healer) = snapshot.unit_mut(healer_id) {
        healer.healing_done += actual;
    }
    if actual > 0.0 && has_hp_dynamic_aura(snapshot, recipient_id) {
        snapshot.units[recipient_id.index()].stats_dirty = true;
    }
    actual
}

/// Applies a shield with recipient-side `HealShieldPower` and Overtime cut (no Grievous Wounds).
pub fn apply_shield(
    snapshot: &mut CombatSnapshot,
    source_id: UnitId,
    recipient_id: UnitId,
    effect_id: EffectId,
    raw_amount: f32,
    duration_sec: f32,
) -> Result<f32, SimError> {
    apply_shield_scaled(
        snapshot,
        source_id,
        recipient_id,
        effect_id,
        raw_amount,
        duration_sec,
        1.0,
    )
}

/// Applies a shield with recipient-side `HealShieldPower`, Overtime cut, and `config.global_shield_mult`.
pub fn apply_shield_with_config(
    snapshot: &mut CombatSnapshot,
    source_id: UnitId,
    recipient_id: UnitId,
    effect_id: EffectId,
    raw_amount: f32,
    duration_sec: f32,
    config: &SimConfig,
) -> Result<f32, SimError> {
    apply_shield_scaled(
        snapshot,
        source_id,
        recipient_id,
        effect_id,
        raw_amount,
        duration_sec,
        config.global_shield_mult,
    )
}

fn apply_shield_scaled(
    snapshot: &mut CombatSnapshot,
    source_id: UnitId,
    recipient_id: UnitId,
    effect_id: EffectId,
    raw_amount: f32,
    duration_sec: f32,
    global_mult: f32,
) -> Result<f32, SimError> {
    let Some(recipient) = snapshot.unit(recipient_id) else {
        return Ok(0.0);
    };
    if !recipient.alive || recipient.pending_death || raw_amount <= 0.0 || duration_sec <= 0.0 {
        return Ok(0.0);
    }

    let power = (1.0 + recipient.computed.heal_shield_power).max(0.0);
    let ot = (1.0 - recipient.computed.overtime_heal_shield_cut).clamp(0.0, 1.0);
    let mut effective = raw_amount * power * ot;
    if global_mult != 1.0 {
        effective *= global_mult.max(0.0);
    }
    if effective <= 0.0 {
        return Ok(0.0);
    }

    let seq = snapshot.alloc_seq();
    let tick = snapshot.tick;
    let time_sec = snapshot.time_sec;
    let is_permanent = duration_sec.is_infinite();
    snapshot
        .buffs
        .try_push(BuffInstance {
            id: seq,
            effect_id,
            source: source_id,
            target: recipient_id,
            policy: StackingPolicy::IndependentShieldQueue,
            kind: BuffKind::Shield { amount: effective },
            stacks: 1,
            remaining_sec: if is_permanent { 0.0 } else { duration_sec },
            is_permanent,
            active: true,
        })
        .map_err(|_| SimError::BudgetExceeded {
            tick,
            time_sec,
            kind: BudgetKind::FixedCapacity("buffs"),
            depth: 0,
            events_processed: 0,
        })?;

    if let Some(source) = snapshot.unit_mut(source_id) {
        source.shielding_done += effective;
    }
    Ok(effective)
}

/// Grants active mana (e.g., on-attack, periodic Caster regen, Spear of Shojin, or kill mana).
///
/// Paused/discarded while `mana_lock_timer > 0.0`. Single overflow is stored in `banked_mana`
/// if `config.enable_mana_banking` is enabled.
#[inline]
pub fn grant_active_mana(
    unit: &mut UnitState,
    raw_gain: f32,
    apply_mana_amp: bool,
    config: &SimConfig,
) {
    if !unit.alive
        || unit.pending_death
        || unit.mana_lock_timer > 0.0
        || unit.base.max_mana <= 0.0
        || raw_gain <= 0.0
    {
        return;
    }

    let amp = if apply_mana_amp {
        (1.0 + unit.computed.mana_amp).max(0.0)
    } else {
        1.0
    };
    let mut gain = raw_gain * amp;
    if config.global_mana_gain_mult != 1.0 {
        gain *= config.global_mana_gain_mult.max(0.0);
    }
    let eff_max = unit.effective_max_mana();
    let next = unit.current_mana + gain;
    if next > eff_max {
        if config.enable_mana_banking {
            unit.banked_mana = (unit.banked_mana + (next - eff_max)).min(unit.base.max_mana);
        }
        unit.current_mana = eff_max;
    } else {
        unit.current_mana = next;
    }
}

/// Grants spell-refund mana (e.g., `GrantManaFromReg` kill refunds).
///
/// If the caster is currently mana-locked by its own spell, queues the refund into `banked_mana`
/// (when banking is enabled) so it is flushed on mana-lock expiry rather than silently discarded.
#[inline]
pub fn grant_spell_refund_mana(
    unit: &mut UnitState,
    raw_gain: f32,
    apply_mana_amp: bool,
    config: &SimConfig,
) {
    if !unit.alive || unit.pending_death || unit.base.max_mana <= 0.0 || raw_gain <= 0.0 {
        return;
    }
    if unit.mana_lock_timer > 0.0 {
        let amp = if apply_mana_amp {
            (1.0 + unit.computed.mana_amp).max(0.0)
        } else {
            1.0
        };
        let mut gain = raw_gain * amp;
        if config.global_mana_gain_mult != 1.0 {
            gain *= config.global_mana_gain_mult.max(0.0);
        }
        if config.enable_mana_banking {
            unit.banked_mana = (unit.banked_mana + gain).min(unit.base.max_mana);
        } else {
            let eff_max = unit.effective_max_mana();
            unit.current_mana = (unit.current_mana + gain).min(eff_max);
        }
    } else {
        grant_active_mana(unit, raw_gain, apply_mana_amp, config);
    }
}

/// Grants damage-taken mana (`1% * D_pre + 3% * D_post` for Tanks), capped at `max_mana` and never banked.
#[inline]
pub fn grant_damage_mana(unit: &mut UnitState, d_pre: f32, d_post: f32, config: &SimConfig) {
    if !unit.alive
        || unit.pending_death
        || unit.mana_lock_timer > 0.0
        || unit.base.max_mana <= 0.0
    {
        return;
    }
    let (pre_ratio, post_ratio) = if unit.role == Role::Tank {
        (
            if (unit.base.pre_mit_mana - 0.01).abs() < 1e-6 {
                config.tank_pre_mit_mana
            } else {
                unit.base.pre_mit_mana
            },
            if (unit.base.post_mit_mana - 0.03).abs() < 1e-6 {
                config.tank_post_mit_mana
            } else {
                unit.base.post_mit_mana
            },
        )
    } else {
        (
            if unit.base.pre_mit_mana == 0.0 && config.non_tank_pre_mit_mana > 0.0 {
                config.non_tank_pre_mit_mana
            } else {
                unit.base.pre_mit_mana
            },
            if unit.base.post_mit_mana == 0.0 && config.non_tank_post_mit_mana > 0.0 {
                config.non_tank_post_mit_mana
            } else {
                unit.base.post_mit_mana
            },
        )
    };
    let mut raw = d_pre * pre_ratio + d_post * post_ratio;
    if config.global_mana_gain_mult != 1.0 {
        raw *= config.global_mana_gain_mult.max(0.0);
    }
    if raw <= 0.0 {
        return;
    }
    let amp = (1.0 + unit.computed.mana_amp).max(0.0);
    let eff_max = unit.effective_max_mana();
    unit.current_mana = (unit.current_mana + raw * amp).min(eff_max);
}

/// Flushes `banked_mana` into `current_mana` when `mana_lock_timer` reaches zero.
#[inline]
pub fn flush_banked_mana(unit: &mut UnitState) {
    if unit.mana_lock_timer <= 0.0 && unit.banked_mana > 0.0 && unit.base.max_mana > 0.0 {
        let eff_max = unit.effective_max_mana();
        unit.current_mana = (unit.current_mana + unit.banked_mana).min(eff_max);
        unit.banked_mana = 0.0;
    }
}
