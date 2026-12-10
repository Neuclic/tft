//! Realistic multi-role synthetic TFT board builder calibrated to Set 19 Stage 2/3 champion
//! stat curves (`data/s19_19.1b/champions.json`) for multi-core throughput benchmarking and
//! determinism verification.

use tft_board::TileId;
use tft_sim_core::{
    AbilityProgram, AbilityProgramId, AbilityRegistry, AbilityStep, BaseStats, BuffKind,
    CcInterruptPolicy, CombatSnapshot, DamageFormula, DamageSourceTag, DamageType, EffectId,
    FixedVec, PreShieldInterceptor, PreShieldInterceptorKind, Role, SimConfig, SimError,
    StackingPolicy, StatKind, StatModifier, TargetSelector, Team, TriggerAction, TriggerDef,
    TriggerEventKind, TriggerId, TriggerTarget,
};

/// Maximum synthetic units per side (each team half has 28 tiles and `MAX_UNITS = 32`).
pub const MAX_SYNTHETIC_UNITS_PER_SIDE: usize = 14;

/// Builds a shared `AbilityRegistry` with 4 realistic multi-step S19-style spells covering
/// shields, magic slams, homing AoE projectiles, physical burst executes, heals, CC, and shred.
pub fn build_synthetic_registry() -> Result<Box<AbilityRegistry>, SimError> {
    let mut reg = Box::new(AbilityRegistry::new());

    // Prog 0: Tank self-shield + magic slam + CC stun (prevents zero-damage tank stalemates)
    let mut tank_steps = FixedVec::new();
    tank_steps
        .try_push(AbilityStep::Wait { duration_sec: 0.20 })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    tank_steps
        .try_push(AbilityStep::ApplyShield {
            target: TargetSelector::SelfUnit,
            effect_id: EffectId(100),
            base: 160.0,
            max_hp_ratio: 0.08,
            ap_ratio: 30.0,
            ad_ratio: 0.0,
            duration_sec: 3.0,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    tank_steps
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(102),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 165.0,
                ad_ratio: 0.0,
                ap_ratio: 60.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            can_crit: false,
            execute_threshold: None,
            on_kill_inc_reg: None,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    tank_steps
        .try_push(AbilityStep::ApplyBuff {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(101),
            policy: StackingPolicy::CrowdControlEnvelope,
            kind: BuffKind::CrowdControl,
            duration_sec: 0.85,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(0),
        mana_lock_sec: 0.9,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: false,
        steps: tank_steps,
    })?;

    // Prog 1: Fighter/Assassin physical burst strike + self heal
    let mut fighter_steps = FixedVec::new();
    fighter_steps
        .try_push(AbilityStep::Wait { duration_sec: 0.15 })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    fighter_steps
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(200),
            damage_type: DamageType::Physical,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 120.0,
                ad_ratio: 2.15,
                ap_ratio: 0.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            can_crit: true,
            execute_threshold: Some(0.10),
            on_kill_inc_reg: None,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    fighter_steps
        .try_push(AbilityStep::ApplyHeal {
            target: TargetSelector::SelfUnit,
            base: 80.0,
            max_hp_ratio: 0.06,
            ap_ratio: 15.0,
            ad_ratio: 0.0,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(1),
        mana_lock_sec: 0.80,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: true,
        steps: fighter_steps,
    })?;

    // Prog 2: Marksman homing physical volley projectile
    let mut marksman_steps = FixedVec::new();
    marksman_steps
        .try_push(AbilityStep::Wait { duration_sec: 0.15 })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    marksman_steps
        .try_push(AbilityStep::SpawnProjectile {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(300),
            damage_type: DamageType::Physical,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 110.0,
                ad_ratio: 2.35,
                ap_ratio: 0.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            speed_hex_per_sec: 14.0,
            homing: true,
            can_crit: true,
            execute_threshold: None,
            aoe_radius_hex: None,
            on_kill_inc_reg: None,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(2),
        mana_lock_sec: 0.70,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: true,
        steps: marksman_steps,
    })?;

    // Prog 3: Caster MR shred + homing AoE magic blast
    let mut caster_steps = FixedVec::new();
    caster_steps
        .try_push(AbilityStep::Wait { duration_sec: 0.20 })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    caster_steps
        .try_push(AbilityStep::ApplyBuff {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(400),
            policy: StackingPolicy::ExclusiveStrongestActive { group: 1 },
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::MrPctShred,
                value: 0.25,
            }),
            duration_sec: 3.0,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    caster_steps
        .try_push(AbilityStep::SpawnProjectile {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(401),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 195.0,
                ad_ratio: 0.0,
                ap_ratio: 135.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            speed_hex_per_sec: 12.0,
            homing: true,
            can_crit: true,
            execute_threshold: None,
            aoe_radius_hex: Some(1.2),
            on_kill_inc_reg: None,
        })
        .map_err(|_| SimError::InvalidSetup("ability steps overflow"))?;
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(3),
        mana_lock_sec: 0.85,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: true,
        steps: caster_steps,
    })?;

    Ok(reg)
}

struct UnitTemplate {
    role: Role,
    local_row: u8,
    local_col: u8,
    hp: f32,
    ad: f32,
    armor: f32,
    mr: f32,
    attack_speed: f32,
    range_hex: u8,
    start_mana: f32,
    max_mana: f32,
    crit_rate: f32,
    program_id: u16,
    item_profile: u8,
}

/// Canonical 14-unit roster calibrated to authentic S19 Stage 2/3 champion stats so any prefix
/// `1..=14` forms a balanced, decisive frontline + backline comp (~10–13s average duration).
const SYNTHETIC_ROSTER: [UnitTemplate; MAX_SYNTHETIC_UNITS_PER_SIDE] = [
    // 1. Primary Tank (front center — modeled on S19 2* 1-cost tank e.g. Lillia/Kennen)
    UnitTemplate {
        role: Role::Tank,
        local_row: 0,
        local_col: 3,
        hp: 1120.0,
        ad: 64.0,
        armor: 40.0,
        mr: 40.0,
        attack_speed: 0.68,
        range_hex: 1,
        start_mana: 25.0,
        max_mana: 80.0,
        crit_rate: 0.25,
        program_id: 0,
        item_profile: 0,
    },
    // 2. Primary Marksman (back right corner)
    UnitTemplate {
        role: Role::Marksman,
        local_row: 3,
        local_col: 6,
        hp: 760.0,
        ad: 92.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.95,
        range_hex: 4,
        start_mana: 15.0,
        max_mana: 55.0,
        crit_rate: 0.45,
        program_id: 2,
        item_profile: 2,
    },
    // 3. Bruiser Fighter (front left — modeled on S19 2* Olaf)
    UnitTemplate {
        role: Role::Fighter,
        local_row: 0,
        local_col: 2,
        hp: 1020.0,
        ad: 86.0,
        armor: 35.0,
        mr: 35.0,
        attack_speed: 0.85,
        range_hex: 1,
        start_mana: 20.0,
        max_mana: 60.0,
        crit_rate: 0.35,
        program_id: 1,
        item_profile: 1,
    },
    // 4. Primary Caster (back left corner)
    UnitTemplate {
        role: Role::Caster,
        local_row: 3,
        local_col: 0,
        hp: 720.0,
        ad: 56.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.80,
        range_hex: 4,
        start_mana: 30.0,
        max_mana: 65.0,
        crit_rate: 0.35,
        program_id: 3,
        item_profile: 3,
    },
    // 5. Secondary Tank (front right)
    UnitTemplate {
        role: Role::Tank,
        local_row: 0,
        local_col: 4,
        hp: 1060.0,
        ad: 60.0,
        armor: 38.0,
        mr: 38.0,
        attack_speed: 0.68,
        range_hex: 1,
        start_mana: 20.0,
        max_mana: 80.0,
        crit_rate: 0.25,
        program_id: 0,
        item_profile: 0,
    },
    // 6. Assassin Flanker (front far right — modeled on S19 2* Elise)
    UnitTemplate {
        role: Role::Assassin,
        local_row: 0,
        local_col: 6,
        hp: 880.0,
        ad: 94.0,
        armor: 30.0,
        mr: 30.0,
        attack_speed: 0.92,
        range_hex: 1,
        start_mana: 20.0,
        max_mana: 55.0,
        crit_rate: 0.50,
        program_id: 1,
        item_profile: 1,
    },
    // 7. Secondary Marksman (back right-mid)
    UnitTemplate {
        role: Role::Marksman,
        local_row: 3,
        local_col: 5,
        hp: 740.0,
        ad: 86.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.90,
        range_hex: 4,
        start_mana: 15.0,
        max_mana: 60.0,
        crit_rate: 0.35,
        program_id: 2,
        item_profile: 2,
    },
    // 8. Secondary Caster (back left-mid)
    UnitTemplate {
        role: Role::Caster,
        local_row: 3,
        local_col: 1,
        hp: 720.0,
        ad: 54.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.78,
        range_hex: 4,
        start_mana: 25.0,
        max_mana: 70.0,
        crit_rate: 0.30,
        program_id: 3,
        item_profile: 3,
    },
    // 9. Off-tank Fighter (front far left)
    UnitTemplate {
        role: Role::Fighter,
        local_row: 0,
        local_col: 1,
        hp: 980.0,
        ad: 82.0,
        armor: 35.0,
        mr: 35.0,
        attack_speed: 0.84,
        range_hex: 1,
        start_mana: 15.0,
        max_mana: 65.0,
        crit_rate: 0.30,
        program_id: 1,
        item_profile: 1,
    },
    // 10. Mid-row Specialist
    UnitTemplate {
        role: Role::Specialist,
        local_row: 1,
        local_col: 3,
        hp: 900.0,
        ad: 76.0,
        armor: 32.0,
        mr: 32.0,
        attack_speed: 0.86,
        range_hex: 2,
        start_mana: 20.0,
        max_mana: 60.0,
        crit_rate: 0.30,
        program_id: 3,
        item_profile: 3,
    },
    // 11. Front wing Tank
    UnitTemplate {
        role: Role::Tank,
        local_row: 0,
        local_col: 5,
        hp: 1040.0,
        ad: 58.0,
        armor: 38.0,
        mr: 38.0,
        attack_speed: 0.66,
        range_hex: 1,
        start_mana: 15.0,
        max_mana: 80.0,
        crit_rate: 0.25,
        program_id: 0,
        item_profile: 0,
    },
    // 12. Back center Marksman
    UnitTemplate {
        role: Role::Marksman,
        local_row: 3,
        local_col: 3,
        hp: 720.0,
        ad: 84.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.88,
        range_hex: 4,
        start_mana: 15.0,
        max_mana: 60.0,
        crit_rate: 0.35,
        program_id: 2,
        item_profile: 2,
    },
    // 13. Front edge Fighter
    UnitTemplate {
        role: Role::Fighter,
        local_row: 0,
        local_col: 0,
        hp: 960.0,
        ad: 80.0,
        armor: 34.0,
        mr: 34.0,
        attack_speed: 0.82,
        range_hex: 1,
        start_mana: 15.0,
        max_mana: 60.0,
        crit_rate: 0.30,
        program_id: 1,
        item_profile: 1,
    },
    // 14. Back center-left Caster
    UnitTemplate {
        role: Role::Caster,
        local_row: 3,
        local_col: 2,
        hp: 700.0,
        ad: 54.0,
        armor: 25.0,
        mr: 25.0,
        attack_speed: 0.78,
        range_hex: 4,
        start_mana: 20.0,
        max_mana: 65.0,
        crit_rate: 0.30,
        program_id: 3,
        item_profile: 3,
    },
];

/// Builds a mirrored `units_per_side` vs `units_per_side` synthetic matchup with realistic spells
/// and item triggers/interceptors.
pub fn build_synthetic_matchup(
    units_per_side: usize,
) -> Result<(Box<CombatSnapshot>, Box<AbilityRegistry>, SimConfig), SimError> {
    if units_per_side == 0 || units_per_side > MAX_SYNTHETIC_UNITS_PER_SIDE {
        return Err(SimError::InvalidSetup(
            "units_per_side must be in 1..=14",
        ));
    }

    let registry = build_synthetic_registry()?;
    let config = SimConfig::default();
    let mut snap = Box::new(CombatSnapshot::new(0));
    let mut uid_counter = 1u64;

    for team in [Team::Blue, Team::Red] {
        for tmpl in &SYNTHETIC_ROSTER[..units_per_side] {
            let blue_tile = TileId::new(4 + tmpl.local_row, tmpl.local_col)
                .ok_or(SimError::InvalidSetup("synthetic tile out of bounds"))?;
            let tile = match team {
                Team::Blue => blue_tile,
                Team::Red => blue_tile.mirror(),
            };

            let mut base = BaseStats::for_role(
                tmpl.role,
                tmpl.hp,
                tmpl.ad,
                tmpl.attack_speed,
                tmpl.range_hex,
            );
            base.armor = tmpl.armor;
            base.mr = tmpl.mr;
            base.start_mana = tmpl.start_mana;
            base.max_mana = tmpl.max_mana;
            base.crit_rate = tmpl.crit_rate;

            let unit_id = snap.add_unit(uid_counter, team, tmpl.role, tile, base)?;
            uid_counter += 1;

            let unit = &mut snap.units[unit_id.index()];
            unit.spell_program = Some(AbilityProgramId(tmpl.program_id));

            match tmpl.item_profile {
                // Tank: Sunfire-style opening burn
                0 => {
                    let _ = unit.triggers.try_push(TriggerDef {
                        id: TriggerId(1),
                        effect_id: EffectId(901),
                        event: TriggerEventKind::OnCombatStart,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyBuff {
                            target: TriggerTarget::NearestEnemy,
                            effect_id: EffectId(901),
                            policy: StackingPolicy::RefreshDuration,
                            kind: BuffKind::Burn {
                                dps_pct_max_hp: 0.01,
                            },
                            duration_sec: 6.0,
                        },
                    });
                }
                // Fighter/Assassin: Bloodthirster-style 50% HP shield + Death's Defiance bleed split
                1 => {
                    let _ = unit.triggers.try_push(TriggerDef {
                        id: TriggerId(2),
                        effect_id: EffectId(902),
                        event: TriggerEventKind::OnHpBelowRatio(0.50),
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyShield {
                            target: TriggerTarget::SelfUnit,
                            effect_id: EffectId(902),
                            base: 0.0,
                            max_hp_ratio: 0.25,
                            ap_ratio: 0.0,
                            duration_sec: 5.0,
                        },
                    });
                    let _ = unit.interceptors.try_push(PreShieldInterceptor {
                        id: EffectId(903),
                        kind: PreShieldInterceptorKind::DeathsDefiance {
                            ratio: 0.30,
                            bleed_duration_sec: 3.0,
                        },
                    });
                }
                // Marksman: Guinsoo-style stacking AS on basic attack hit
                2 => {
                    let _ = unit.triggers.try_push(TriggerDef {
                        id: TriggerId(3),
                        effect_id: EffectId(904),
                        event: TriggerEventKind::OnBasicAttackHit,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 0,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyBuff {
                            target: TriggerTarget::SelfUnit,
                            effect_id: EffectId(904),
                            policy: StackingPolicy::StackCount {
                                max: 25,
                                refresh: true,
                            },
                            kind: BuffKind::Stat(StatModifier {
                                kind: StatKind::AsPct,
                                value: 0.05,
                            }),
                            duration_sec: 30.0,
                        },
                    });
                }
                // Caster: Spear of Shojin extra mana on basic attack hit
                _ => {
                    let _ = unit.triggers.try_push(TriggerDef {
                        id: TriggerId(4),
                        effect_id: EffectId(905),
                        event: TriggerEventKind::OnBasicAttackHit,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 0,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::GrantMana {
                            target: TriggerTarget::SelfUnit,
                            amount: 5.0,
                            apply_mana_amp: true,
                        },
                    });
                }
            }
        }
    }

    Ok((snap, registry, config))
}
