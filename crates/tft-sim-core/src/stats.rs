//! 6-layer unidirectional acyclic stat pipeline and dynamic aura evaluation.

use crate::config::{SimConfig, StatAmpScope};
use crate::state::{CombatSnapshot, ComputedStats};
use crate::types::{
    BuffKind, DynamicAuraPredicate, StackingPolicy, StatKind, UnitId, UntargetableState,
};
use tft_board::HEX_DIST;

#[derive(Copy, Clone, Debug, Default)]
struct ExclusiveGroupEntry {
    group: u16,
    kind: Option<StatKind>,
    best_value: f32,
    best_seq: u32,
}

/// Evaluates whether a `DynamicAuraPredicate` is currently active for `target_id` from `source_id`.
pub fn evaluate_dynamic_predicate(
    snapshot: &CombatSnapshot,
    source_id: UnitId,
    target_id: UnitId,
    predicate: DynamicAuraPredicate,
) -> bool {
    let Some(target) = snapshot.unit(target_id) else {
        return false;
    };
    if !target.alive || target.pending_death {
        return false;
    }

    match predicate {
        DynamicAuraPredicate::Always => true,
        DynamicAuraPredicate::SourceAlive => snapshot
            .unit(source_id)
            .is_some_and(|s| s.alive && !s.pending_death),
        DynamicAuraPredicate::HpBelowRatio(threshold) => {
            let denom = target.computed.max_hp.max(1e-6);
            (target.current_hp / denom) < threshold
        }
        DynamicAuraPredicate::HpAboveRatio(threshold) => {
            let denom = target.computed.max_hp.max(1e-6);
            (target.current_hp / denom) >= threshold
        }
        DynamicAuraPredicate::WithinHexesOfSource {
            radius_hex,
            same_team,
        } => {
            let Some(source) = snapshot.unit(source_id) else {
                return false;
            };
            if !source.alive || source.pending_death {
                return false;
            }
            if same_team && source.team != target.team {
                return false;
            }
            HEX_DIST[source.hitbox_tile.index()][target.hitbox_tile.index()] <= radius_hex
        }
    }
}

/// Recomputes `unit.computed` and `unit.untargetable` via the 6-layer unidirectional acyclic pipeline.
pub fn recompute_unit_stats(snapshot: &mut CombatSnapshot, unit_id: UnitId, config: &SimConfig) {
    recompute_unit_stats_with_hint(snapshot, unit_id, config, !snapshot.buffs.is_empty());
}

fn recompute_unit_stats_with_hint(
    snapshot: &mut CombatSnapshot,
    unit_id: UnitId,
    config: &SimConfig,
    has_dynamic_buffs: bool,
) {
    let idx = unit_id.index();
    let Some(unit_ref) = snapshot.units.get(idx) else {
        return;
    };
    if !unit_ref.alive {
        return;
    }

    let base = unit_ref.base;
    let sm = unit_ref.static_mods;
    let latent_power_mult = unit_ref.latent_power_mult;
    let old_max_hp = unit_ref.computed.max_hp;
    let overtime_stacks = snapshot.overtime_stacks as f32;

    // Layer 2 accumulators (seeded from pre-folded `UnitState::static_mods` -> zero static buff scans)
    let mut flat_hp = sm.max_hp_flat;
    let mut flat_ad = sm.ad_flat;
    let mut flat_ap = sm.ap_flat;
    let mut flat_armor = sm.armor_flat;
    let mut flat_mr = sm.mr_flat;
    let mut flat_crit_rate = sm.crit_rate_flat;
    let mut flat_crit_mult = sm.crit_mult_flat;
    let mut flat_mana_amp = sm.mana_amp_flat;
    let mut flat_heal_shield_power = sm.heal_shield_power_flat;
    let mut flat_omnivamp = sm.omnivamp_flat;
    let mut flat_dr = sm.flat_dr;
    let mut flat_move_speed_pct = sm.move_speed_pct;

    let mut armor_flat_shred = sm.armor_flat_shred;
    let mut mr_flat_shred = sm.mr_flat_shred;
    let mut armor_pct_shred = sm.armor_pct_shred;
    let mut mr_pct_shred = sm.mr_pct_shred;
    let mut armor_ignore = sm.armor_ignore;
    let mut mr_ignore = sm.mr_ignore;
    let mut vulnerable = sm.vulnerable_pct;
    let mut weakness = sm.weakness_pct;
    let mut mult_dr_factor = sm.mult_dr_factor;
    let mut spell_crit_sources: u16 = sm.spell_crit_sources;
    let mut unstoppable = sm.unstoppable;
    let mut bonus_true_dmg_pct = sm.bonus_true_dmg_pct;
    let mut execute_threshold = sm.execute_threshold;
    let mut grievous_wounds = 0.0_f32;
    let mut untargetable = UntargetableState::Targetable;

    // Layer 3 accumulators
    let mut pct_hp = sm.max_hp_pct;
    let mut pct_ad = sm.ad_pct;
    let mut pct_as = sm.as_pct;
    let mut pct_dmg_amp = sm.dmg_amp_pct;

    // Layer 4 accumulators
    let mut all_source_ad_amp = sm.all_source_ad_amp;
    let mut all_source_ap_amp = sm.all_source_ap_amp;

    // Layer 5 accumulators
    let mut bonus_as_to_ad = sm.bonus_as_to_ad;
    let mut armor_to_ap = sm.armor_to_ap;
    let mut mr_to_ap = sm.mr_to_ap;
    let mut max_hp_to_ad = sm.max_hp_to_ad;

    // Layer 6 accumulators
    let mut fixed_as_override: Option<f32> = sm.fixed_as_override;
    let mut as_cap_override: Option<f32> = sm.as_cap_override;

    if has_dynamic_buffs {
        // Stack-allocated exclusive group tracker (only touched when unit has dynamic buffs).
        let mut exclusives = [ExclusiveGroupEntry::default(); 64];
        let mut exclusive_len: usize = 0;

        let mut apply_stat = |kind: StatKind, value: f32| match kind {
            StatKind::MaxHpFlat => flat_hp += value,
            StatKind::AdFlat => flat_ad += value,
            StatKind::ApFlat => flat_ap += value,
            StatKind::ArmorFlat => flat_armor += value,
            StatKind::MrFlat => flat_mr += value,
            StatKind::CritRateFlat => flat_crit_rate += value,
            StatKind::CritMultFlat => flat_crit_mult += value,
            StatKind::ManaAmpFlat => flat_mana_amp += value,
            StatKind::HealShieldPowerFlat => flat_heal_shield_power += value,
            StatKind::OmnivampFlat => flat_omnivamp += value,
            StatKind::FlatDr => flat_dr += value,
            StatKind::MoveSpeedPct => flat_move_speed_pct += value,
            StatKind::ArmorFlatShred => armor_flat_shred += value,
            StatKind::MrFlatShred => mr_flat_shred += value,
            StatKind::ArmorPctShred => armor_pct_shred = armor_pct_shred.max(value),
            StatKind::MrPctShred => mr_pct_shred = mr_pct_shred.max(value),
            StatKind::ArmorIgnoreRatio => armor_ignore = armor_ignore.max(value),
            StatKind::MrIgnoreRatio => mr_ignore = mr_ignore.max(value),
            StatKind::VulnerablePct => vulnerable += value,
            StatKind::WeaknessPct => weakness += value,
            StatKind::DmgReductionPct => {
                mult_dr_factor *= (1.0 - value).clamp(0.0, 1.0);
            }
            StatKind::SpellCritSource => {
                if value > 0.0 {
                    let count = value.round().max(1.0) as u16;
                    spell_crit_sources = spell_crit_sources.saturating_add(count);
                }
            }
            StatKind::Unstoppable => {
                if value > 0.0 {
                    unstoppable = true;
                }
            }
            StatKind::BonusTrueDmgPct => bonus_true_dmg_pct += value,
            StatKind::ExecuteThreshold => execute_threshold = execute_threshold.max(value),
            StatKind::MaxHpPct => pct_hp += value,
            StatKind::AdPct => pct_ad += value,
            StatKind::AsPct => pct_as += value,
            StatKind::DmgAmpPct => pct_dmg_amp += value,
            StatKind::AllSourceAdAmp => all_source_ad_amp += value,
            StatKind::AllSourceApAmp => all_source_ap_amp += value,
            StatKind::BonusAsToAdRatio => bonus_as_to_ad += value,
            StatKind::ArmorToApRatio => armor_to_ap += value,
            StatKind::MrToApRatio => mr_to_ap += value,
            StatKind::MaxHpToAdRatio => max_hp_to_ad += value,
            StatKind::FixedAsOverride => {
                fixed_as_override = Some(match fixed_as_override {
                    Some(prev) => prev.min(value),
                    None => value,
                });
            }
            StatKind::AsCapOverride => {
                as_cap_override = Some(match as_cap_override {
                    Some(prev) => prev.max(value),
                    None => value,
                });
            }
        };

        for buff in snapshot.buffs.as_slice() {
            if buff.target != unit_id {
                continue;
            }
            if !buff.is_permanent && buff.remaining_sec <= 0.0 {
                continue;
            }
            if let StackingPolicy::DynamicAura { predicate } = buff.policy {
                if !evaluate_dynamic_predicate(snapshot, buff.source, unit_id, predicate) {
                    continue;
                }
            }

            match buff.kind {
                BuffKind::Stat(modifier) => {
                    let effective_val = modifier.value * (buff.stacks.max(1) as f32);
                    if let StackingPolicy::ExclusiveStrongestActive { group } = buff.policy {
                        let mut found = false;
                        for entry in &mut exclusives[..exclusive_len] {
                            if entry.group == group && entry.kind == Some(modifier.kind) {
                                found = true;
                                let cand_mag = effective_val.abs();
                                let best_mag = entry.best_value.abs();
                                let is_stronger = cand_mag > best_mag
                                    || (cand_mag == best_mag
                                        && (effective_val > entry.best_value
                                            || (effective_val == entry.best_value
                                                && buff.id > entry.best_seq)));
                                if is_stronger {
                                    entry.best_value = effective_val;
                                    entry.best_seq = buff.id;
                                }
                                break;
                            }
                        }
                        if !found && exclusive_len < exclusives.len() {
                            exclusives[exclusive_len] = ExclusiveGroupEntry {
                                group,
                                kind: Some(modifier.kind),
                                best_value: effective_val,
                                best_seq: buff.id,
                            };
                            exclusive_len += 1;
                        }
                    } else {
                        apply_stat(modifier.kind, effective_val);
                    }
                }
                BuffKind::GrievousWounds { ratio } => {
                    let eff_gw = if ratio <= 0.0 {
                        config.grievous_wounds_ratio
                    } else {
                        ratio
                    };
                    grievous_wounds = grievous_wounds.max(eff_gw);
                }
                BuffKind::Untargetable(state) => {
                    untargetable = match (untargetable, state) {
                        (UntargetableState::UntargetableAll, _)
                        | (_, UntargetableState::UntargetableAll) => {
                            UntargetableState::UntargetableAll
                        }
                        (UntargetableState::UntargetableByAttack, _)
                        | (_, UntargetableState::UntargetableByAttack) => {
                            UntargetableState::UntargetableByAttack
                        }
                        _ => UntargetableState::Targetable,
                    };
                }
                BuffKind::Shield { .. }
                | BuffKind::CrowdControl
                | BuffKind::Taunt
                | BuffKind::Disarm
                | BuffKind::Blind
                | BuffKind::ManaReave { .. }
                | BuffKind::Burn { .. } => {}
            }
        }

        // Apply winning ExclusiveStrongestActive buffs.
        for entry in &exclusives[..exclusive_len] {
            if let Some(kind) = entry.kind {
                apply_stat(kind, entry.best_value);
            }
        }
    }

    // Layer 2 & 3 calculations
    let mut max_hp = ((base.max_hp + flat_hp) * (1.0 + pct_hp)).max(1.0);
    let armor_eff = (base.armor + flat_armor).max(0.0);
    let mr_eff = (base.mr + flat_mr).max(0.0);

    let ad_after_pct = ((base.ad + flat_ad) * (1.0 + pct_ad)).max(0.0);
    let ap_after_flat = (base.ap + flat_ap).max(0.0);

    let overtime_as_pct = overtime_stacks * config.overtime_as_pct_per_sec;
    let as_after_pct = (base.attack_speed * (1.0 + pct_as + overtime_as_pct)).max(1e-4);

    let mut dmg_amp =
        base.dmg_amp + pct_dmg_amp + overtime_stacks * config.overtime_dmg_amp_per_sec;
    if latent_power_mult != 1.0 {
        let s = latent_power_mult.max(0.01).sqrt();
        max_hp = (max_hp * s).max(1.0);
        dmg_amp += s - 1.0;
    }

    // Layer 4: All-source scalar amp (Deathcap / Deathblade)
    let (ad_after_amp, ap_after_amp) = match config.stat_amp_scope {
        StatAmpScope::TotalIncludingBase => (
            ad_after_pct * (1.0 + all_source_ad_amp).max(0.0),
            ap_after_flat * (1.0 + all_source_ap_amp).max(0.0),
        ),
        StatAmpScope::BonusOnly => {
            let bonus_ad = (ad_after_pct - base.ad).max(0.0);
            let bonus_ap = (ap_after_flat - base.ap).max(0.0);
            (
                (base.ad + bonus_ad * (1.0 + all_source_ad_amp)).max(0.0),
                (base.ap + bonus_ap * (1.0 + all_source_ap_amp)).max(0.0),
            )
        }
    };

    // Layer 5: Unidirectional conversions (no cascading)
    let bonus_as = (as_after_pct - base.attack_speed).max(0.0);
    let converted_ad = bonus_as * bonus_as_to_ad + max_hp * max_hp_to_ad;
    let converted_ap = armor_eff * armor_to_ap + mr_eff * mr_to_ap;

    let final_ad = (ad_after_amp + converted_ad).max(0.0);
    let final_ap = (ap_after_amp + converted_ap).max(0.0);

    // Layer 6: Overrides & clamping
    let effective_as_cap = match as_cap_override {
        Some(ovr) => ovr.max(config.default_as_cap),
        None => config.default_as_cap,
    };
    let final_as = match fixed_as_override {
        Some(fixed) => fixed.clamp(1e-4, effective_as_cap),
        None => as_after_pct.clamp(1e-4, effective_as_cap),
    };

    let raw_crit_rate = (base.crit_rate + flat_crit_rate).max(0.0);
    let overflow_crit = (raw_crit_rate - 1.0).max(0.0);
    let final_crit_rate = raw_crit_rate.min(1.0);
    let final_crit_mult = config.base_crit_mult
        + base.crit_mult
        + flat_crit_mult
        + overflow_crit * config.excess_crit_to_dmg_ratio;

    let extra_spell_crit_mult = if spell_crit_sources > 1 {
        (spell_crit_sources - 1) as f32 * config.extra_spell_crit_bonus
    } else {
        0.0
    };

    let overtime_heal_shield_cut =
        (overtime_stacks * config.overtime_heal_shield_cut_per_sec).min(config.overtime_cut_cap);
    let overtime_cc_cut =
        (overtime_stacks * config.overtime_cc_cut_per_sec).min(config.overtime_cut_cap);

    let overtime_move = if snapshot.overtime_stacks > 0 {
        config.overtime_move_speed_bonus
    } else {
        0.0
    };
    let move_speed_mult = (1.0 + base.move_speed_pct + flat_move_speed_pct + overtime_move).max(0.1);

    let unit = &mut snapshot.units[idx];
    unit.computed = ComputedStats {
        max_hp,
        ad: final_ad,
        ap: final_ap,
        armor: armor_eff,
        mr: mr_eff,
        attack_speed: final_as,
        crit_rate: final_crit_rate,
        crit_mult: final_crit_mult,
        dmg_amp,
        weakness,
        vulnerable,
        armor_flat_shred,
        mr_flat_shred,
        armor_pct_shred: armor_pct_shred.clamp(0.0, 1.0),
        mr_pct_shred: mr_pct_shred.clamp(0.0, 1.0),
        armor_ignore: armor_ignore.clamp(0.0, 1.0),
        mr_ignore: mr_ignore.clamp(0.0, 1.0),
        mult_dr_factor,
        flat_dr,
        omnivamp: (base.omnivamp + flat_omnivamp).max(0.0),
        heal_shield_power: base.heal_shield_power + flat_heal_shield_power,
        mana_amp: flat_mana_amp,
        move_speed_mult,
        grievous_wounds: grievous_wounds.clamp(0.0, 1.0),
        unstoppable,
        spell_crit_sources,
        extra_spell_crit_mult,
        bonus_true_dmg_pct: bonus_true_dmg_pct.max(0.0),
        execute_threshold: execute_threshold.clamp(0.0, 0.99),
        overtime_heal_shield_cut,
        overtime_cc_cut,
    };
    unit.untargetable = untargetable;
    if max_hp > old_max_hp && unit.alive && !unit.pending_death {
        unit.current_hp = (unit.current_hp + (max_hp - old_max_hp)).min(max_hp);
    } else if unit.current_hp > max_hp {
        unit.current_hp = max_hp;
    }
    unit.stats_dirty = false;
}

/// Recomputes stats for all dirty units using a single-pass dynamic-buff target bitmask.
pub fn recompute_dirty_units(snapshot: &mut CombatSnapshot, config: &SimConfig) {
    let count = snapshot.units.len();
    let mut dirty_mask: u32 = 0;
    for i in 0..count {
        if snapshot.units[i].alive && snapshot.units[i].stats_dirty {
            dirty_mask |= 1u32 << i;
        }
    }
    if dirty_mask == 0 {
        return;
    }

    let mut buff_target_mask: u32 = 0;
    for b in snapshot.buffs.as_slice() {
        let tidx = b.target.index();
        if tidx < 32
            && !matches!(
                b.kind,
                BuffKind::Shield { .. }
                    | BuffKind::CrowdControl
                    | BuffKind::Taunt
                    | BuffKind::Disarm
                    | BuffKind::Blind
                    | BuffKind::ManaReave { .. }
                    | BuffKind::Burn { .. }
            )
        {
            buff_target_mask |= 1u32 << tidx;
        }
    }

    let mut mask = dirty_mask;
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let has_stat_buffs = (buff_target_mask & (1u32 << i)) != 0;
        recompute_unit_stats_with_hint(snapshot, UnitId(i as u16), config, has_stat_buffs);
    }
}
