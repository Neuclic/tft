//! Regression tests covering every P0 bug fixed during the M1 kernel review.

use tft_board::TileId;
use tft_sim_core::causal::{drain_causal_queue, CausalEvent, CausalEventKind, CombatTrace};
use tft_sim_core::state::{AbilityRegistry, BaseStats, CombatSnapshot, HitSnapshot};
use tft_sim_core::*;

fn clean_base(role: Role, hp: f32, ad: f32, aspd: f32, range: u8) -> BaseStats {
    let mut b = BaseStats::for_role(role, hp, ad, aspd, range);
    b.crit_rate = 0.0;
    b.armor = 0.0;
    b.mr = 0.0;
    b
}

#[test]
fn p0_01_victim_armor_mr_ignore_does_not_pierce_own_resistances() {
    let mut snap = CombatSnapshot::new(1001);
    let cfg = SimConfig::default();

    // Victim has 100 Armor, 100 MR, AND 50% ArmorIgnore + 50% MrIgnore (offensive stats!).
    let mut victim_b = clean_base(Role::Marksman, 1000.0, 100.0, 1.0, 4);
    victim_b.armor = 100.0;
    victim_b.mr = 100.0;
    let victim = snap
        .add_unit(1, Team::Blue, Role::Marksman, TileId::new(6, 3).unwrap(), victim_b)
        .unwrap();
    for (seq, kind) in [(1, StatKind::ArmorIgnoreRatio), (2, StatKind::MrIgnoreRatio)] {
        snap.buffs
            .try_push(BuffInstance {
                id: seq,
                effect_id: EffectId(seq),
                source: victim,
                target: victim,
                policy: StackingPolicy::RefreshDuration,
                kind: BuffKind::Stat(StatModifier { kind, value: 0.50 }),
                stacks: 1,
                remaining_sec: 10.0,
                is_permanent: false,
                active: true,
            })
            .unwrap();
    }

    // Attacker has 0% armor/MR ignore.
    let attacker = snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 100.0, 1.0, 1),
        )
        .unwrap();
    stats::recompute_dirty_units(&mut snap, &cfg);

    let phys_hit = HitSnapshot {
        attacker_id: attacker,
        attacker_team: Team::Red,
        effect_id: EffectId(10),
        damage_type: DamageType::Physical,
        source_tag: DamageSourceTag::BasicAttack,
        raw_base_damage: 100.0,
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
        primary_target: Some(victim),
        on_kill_reg: None,
    };
    let out_phys = combat_math::resolve_damage_application(&mut snap, victim, &phys_hit, &cfg);
    // 100 Armor => 100 / (100 + 100) = 50.0 damage (NOT 66.67 from victim's own ArmorIgnore!).
    assert!(
        (out_phys.d_post - 50.0).abs() < 1e-4,
        "victim's own ArmorIgnore must not pierce victim's armor; got {}",
        out_phys.d_post
    );

    let magic_hit = HitSnapshot {
        damage_type: DamageType::Magic,
        ..phys_hit
    };
    let out_magic = combat_math::resolve_damage_application(&mut snap, victim, &magic_hit, &cfg);
    assert!(
        (out_magic.d_post - 50.0).abs() < 1e-4,
        "victim's own MrIgnore must not pierce victim's MR; got {}",
        out_magic.d_post
    );
}

#[test]
fn p0_02_deaths_defiance_bleed_no_double_vuln_no_double_mana_no_self_trigger() {
    let mut snap = CombatSnapshot::new(1002);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Tank with Death's Defiance (50% over 4s) + 50% Vulnerability debuff + OnDamageDealt self-check trigger.
    let mut tank_b = clean_base(Role::Tank, 1000.0, 0.0, 0.01, 1);
    tank_b.start_mana = 0.0;
    tank_b.max_mana = 100.0;
    let tank = snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), tank_b)
        .unwrap();
    snap.units[tank.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(1),
            kind: PreShieldInterceptorKind::DeathsDefiance {
                ratio: 0.50,
                bleed_duration_sec: 4.0,
            },
        })
        .unwrap();
    // Apply +50% vulnerability to tank
    snap.buffs
        .try_push(BuffInstance {
            id: 1,
            effect_id: EffectId(2),
            source: tank,
            target: tank,
            policy: StackingPolicy::RefreshDuration,
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::VulnerablePct,
                value: 0.50,
            }),
            stacks: 1,
            remaining_sec: 10.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();
    // Attach an OnDamageDealt trigger to tank: if DD self-bleed wrongly fires OnDamageDealt on tank,
    // trigger_fire_counts[0] would increment!
    snap.units[tank.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(7),
            effect_id: EffectId(70),
            event: TriggerEventKind::OnDamageDealt,
            icd_sec: 0.0,
            icd_periodic_only: false,
            max_fires: 0,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::GrantMana {
                target: TriggerTarget::SelfUnit,
                amount: 50.0,
                apply_mana_amp: false,
            },
        })
        .unwrap();

    let enemy = snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(0, 0).unwrap(),
            clean_base(Role::Fighter, 5000.0, 0.0, 0.01, 1),
        )
        .unwrap();
    snap.units[enemy.index()].cc_timer = 10.0;
    snap.units[tank.index()].cc_timer = 10.0;
    stats::recompute_dirty_units(&mut snap, &cfg);

    // Deal 100 Physical damage: with +50% vuln => d_post = 150.0.
    // DD splits into 75 immediate HP damage + 75 bleed over 4s.
    // Tank damage mana on initial hit: 0.01 * 100 + 0.03 * 150 = 1.0 + 4.5 = 5.5 mana.
    let mut root_q = FixedVec::new();
    root_q
        .try_push(CausalEvent::root(CausalEventKind::DamageHit {
            victim: tank,
            hit: HitSnapshot {
                attacker_id: enemy,
                attacker_team: Team::Red,
                effect_id: EffectId(99),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::Spell,
                raw_base_damage: 100.0,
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
                primary_target: Some(tank),
                on_kill_reg: None,
            },
            is_periodic: false,
        }))
        .unwrap();
    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut root_q, &cfg, None, &mut ev).unwrap();

    assert!((snap.unit(tank).unwrap().current_hp - 925.0).abs() < 1e-3);
    assert!((snap.unit(tank).unwrap().current_mana - 5.5).abs() < 1e-3);

    // Advance 4.2s (126 ticks): bleed must deal exactly 75.0 (total 150.0, NOT 187.5 from double-vuln!),
    // mana must stay 5.5 (no double-dip on bleed!), and tank's OnDamageDealt trigger must NOT fire!
    for _ in 0..126 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        (snap.unit(tank).unwrap().current_hp - 850.0).abs() < 0.5,
        "total damage with 50% vuln must be 150 (HP=850), got HP={}",
        snap.unit(tank).unwrap().current_hp
    );
    assert!(
        (snap.unit(tank).unwrap().current_mana - 5.5).abs() < 1e-3,
        "bleed must not grant duplicate tank mana; got {}",
        snap.unit(tank).unwrap().current_mana
    );
    assert_eq!(
        snap.unit(tank).unwrap().trigger_fire_counts[0],
        0,
        "DD bleed must not fire OnDamageDealt on the bleeding unit"
    );
}

#[test]
fn p0_02b_multiple_damage_redirects_do_not_overwrite_and_skip_double_vuln() {
    let mut snap = CombatSnapshot::new(1003);
    let cfg = SimConfig::default();

    let victim = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let partner_a = snap
        .add_unit(
            2,
            Team::Blue,
            Role::Tank,
            TileId::new(5, 2).unwrap(),
            clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let partner_b = snap
        .add_unit(
            3,
            Team::Blue,
            Role::Tank,
            TileId::new(5, 4).unwrap(),
            clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let attacker = snap
        .add_unit(
            4,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 100.0, 0.5, 1),
        )
        .unwrap();

    // Two DamageRedirect interceptors on victim: 20% to partner_a, then 50% of remaining (40%) to partner_b.
    snap.units[victim.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(1),
            kind: PreShieldInterceptorKind::DamageRedirect {
                partner: partner_a,
                ratio: 0.20,
            },
        })
        .unwrap();
    snap.units[victim.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(2),
            kind: PreShieldInterceptorKind::DamageRedirect {
                partner: partner_b,
                ratio: 0.50,
            },
        })
        .unwrap();
    // Give partner_a +100% vulnerability; redirected damage must NOT double-apply vulnerability.
    snap.buffs
        .try_push(BuffInstance {
            id: 1,
            effect_id: EffectId(10),
            source: attacker,
            target: partner_a,
            policy: StackingPolicy::RefreshDuration,
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::VulnerablePct,
                value: 1.0,
            }),
            stacks: 1,
            remaining_sec: 10.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();
    stats::recompute_dirty_units(&mut snap, &cfg);

    let mut q = FixedVec::new();
    q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
        victim,
        hit: HitSnapshot {
            attacker_id: attacker,
            attacker_team: Team::Red,
            effect_id: EffectId(50),
            damage_type: DamageType::Physical,
            source_tag: DamageSourceTag::BasicAttack,
            raw_base_damage: 100.0,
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
            primary_target: Some(victim),
            on_kill_reg: None,
        },
        is_periodic: false,
    }))
    .unwrap();
    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();

    // 100 -> 20 to partner_a, 40 to partner_b, 40 stays on victim.
    assert!((snap.unit(partner_a).unwrap().damage_taken - 20.0).abs() < 1e-4);
    assert!((snap.unit(partner_b).unwrap().damage_taken - 40.0).abs() < 1e-4);
    assert!((snap.unit(victim).unwrap().damage_taken - 40.0).abs() < 1e-4);
}

#[test]
fn p0_03_stack_count_and_refresh_duration_separate_multi_modifier_effects() {
    let mut snap = CombatSnapshot::new(1004);
    let cfg = SimConfig::default();

    let u = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Fighter,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 50.0, 1.0, 1),
        )
        .unwrap();

    let mut q = FixedVec::new();
    // Titan's Resolve style: SAME EffectId(100) grants both AdFlat(+2) and ApFlat(+2) via StackCount.
    for kind in [StatKind::AdFlat, StatKind::ApFlat] {
        q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
            source: u,
            target: u,
            effect_id: EffectId(100),
            policy: StackingPolicy::StackCount {
                max: 25,
                refresh: false,
            },
            kind: BuffKind::Stat(StatModifier { kind, value: 2.0 }),
            duration_sec: f32::INFINITY,
        }))
        .unwrap();
    }
    // Sunfire style: SAME EffectId(200) grants both Burn and GrievousWounds via RefreshDuration.
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: u,
        target: u,
        effect_id: EffectId(200),
        policy: StackingPolicy::RefreshDuration,
        kind: BuffKind::Burn {
            dps_pct_max_hp: 0.01,
        },
        duration_sec: 5.0,
    }))
    .unwrap();
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: u,
        target: u,
        effect_id: EffectId(200),
        policy: StackingPolicy::RefreshDuration,
        kind: BuffKind::GrievousWounds { ratio: 0.33 },
        duration_sec: 5.0,
    }))
    .unwrap();

    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();
    stats::recompute_dirty_units(&mut snap, &cfg);

    let c = &snap.unit(u).unwrap().computed;
    assert!(
        (c.ad - 52.0).abs() < 1e-4 && (c.ap - 102.0).abs() < 1e-4,
        "both AdFlat and ApFlat under same EffectId must apply independently; ad={}, ap={}",
        c.ad,
        c.ap
    );
    assert!(
        (c.grievous_wounds - 0.33).abs() < 1e-4,
        "GrievousWounds must not be clobbered by Burn sharing EffectId"
    );
}

#[test]
fn p0_04_dynamic_aura_cleanup_negative_exclusive_max_hp_and_extra_spell_crit() {
    let mut snap = CombatSnapshot::new(1005);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Warmog's MaxHpFlat(+500) must also raise current_hp (1000 -> 1500), not leave unit at 66% HP!
    let tank = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let support = snap
        .add_unit(
            2,
            Team::Blue,
            Role::Caster,
            TileId::new(5, 3).unwrap(),
            clean_base(Role::Caster, 100.0, 10.0, 0.5, 4),
        )
        .unwrap();
    let enemy = snap
        .add_unit(
            3,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 5000.0, 10.0, 0.5, 1),
        )
        .unwrap();

    // Warmog's +500 MaxHP
    snap.buffs
        .try_push(BuffInstance {
            id: 1,
            effect_id: EffectId(1),
            source: tank,
            target: tank,
            policy: StackingPolicy::RefreshDuration,
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::MaxHpFlat,
                value: 500.0,
            }),
            stacks: 1,
            remaining_sec: 0.0,
            is_permanent: true,
            active: true,
        })
        .unwrap();

    // DynamicAura from `support` with duration_sec = 0.0 (no countdown) giving +50 Armor to `tank`
    let mut q = FixedVec::new();
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: support,
        target: tank,
        effect_id: EffectId(2),
        policy: StackingPolicy::DynamicAura {
            predicate: DynamicAuraPredicate::SourceAlive,
        },
        kind: BuffKind::Stat(StatModifier {
            kind: StatKind::ArmorFlat,
            value: 50.0,
        }),
        duration_sec: 0.0,
    }))
    .unwrap();
    // Two negative ExclusiveStrongestActive AS chills on `tank`: -30% and -20% => -30% MUST win!
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: enemy,
        target: tank,
        effect_id: EffectId(3),
        policy: StackingPolicy::ExclusiveStrongestActive { group: 9 },
        kind: BuffKind::Stat(StatModifier {
            kind: StatKind::AsPct,
            value: -0.30,
        }),
        duration_sec: 5.0,
    }))
    .unwrap();
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: enemy,
        target: tank,
        effect_id: EffectId(4),
        policy: StackingPolicy::ExclusiveStrongestActive { group: 9 },
        kind: BuffKind::Stat(StatModifier {
            kind: StatKind::AsPct,
            value: -0.20,
        }),
        duration_sec: 5.0,
    }))
    .unwrap();
    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();
    stats::recompute_dirty_units(&mut snap, &cfg);

    assert!((snap.unit(tank).unwrap().computed.max_hp - 1500.0).abs() < 1e-3);
    assert!(
        (snap.unit(tank).unwrap().current_hp - 1500.0).abs() < 1e-3,
        "MaxHP buff must raise current_hp delta (expected 1500, got {})",
        snap.unit(tank).unwrap().current_hp
    );
    assert!(
        (snap.unit(tank).unwrap().computed.armor - 50.0).abs() < 1e-4,
        "duration_sec=0 DynamicAura must be active"
    );
    // 0.5 base AS * (1 - 0.30) = 0.35 (NOT 0.40 from weaker -0.20 chill!)
    assert!(
        (snap.unit(tank).unwrap().computed.attack_speed - 0.35).abs() < 1e-4,
        "stronger negative chill -0.30 must beat -0.20; got AS={}",
        snap.unit(tank).unwrap().computed.attack_speed
    );

    // Kill `support`: Phase 6 removes support's DynamicAura AND must dirty & recompute `tank` -> Armor drops to 0!
    snap.units[support.index()].pending_death = true;
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert!(
        snap.unit(tank).unwrap().computed.armor.abs() < 1e-4,
        "tank must lose support's DynamicAura armor immediately after support dies; got {}",
        snap.unit(tank).unwrap().computed.armor
    );

    // Extra SpellCritSource (+10% crit dmg) must apply to basic attack roll_crit as well!
    let mut crit_snap = CombatSnapshot::new(1006);
    let mut carry_b = clean_base(Role::Marksman, 1000.0, 100.0, 1.0, 4);
    carry_b.crit_rate = 1.0;
    let carry = crit_snap
        .add_unit(1, Team::Blue, Role::Marksman, TileId::new(6, 3).unwrap(), carry_b)
        .unwrap();
    for seq in 1..=2 {
        crit_snap
            .buffs
            .try_push(BuffInstance {
                id: seq,
                effect_id: EffectId(seq),
                source: carry,
                target: carry,
                policy: StackingPolicy::RefreshDuration,
                kind: BuffKind::Stat(StatModifier {
                    kind: StatKind::SpellCritSource,
                    value: 1.0,
                }),
                stacks: 1,
                remaining_sec: 10.0,
                is_permanent: false,
                active: true,
            })
            .unwrap();
    }
    stats::recompute_dirty_units(&mut crit_snap, &cfg);
    let (is_crit, mult) = combat_math::roll_crit(&mut crit_snap, carry);
    assert!(is_crit);
    assert!(
        (mult - 1.50).abs() < 1e-5,
        "redundant SpellCritSource must grant +0.10 crit mult in roll_crit (1.40 + 0.10 = 1.50), got {mult}"
    );
}

#[test]
fn p0_05_pending_death_no_trigger_and_hp_below_no_premature_disarm() {
    let mut snap = CombatSnapshot::new(1007);
    let cfg = SimConfig::default();

    let victim = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Tank, 100.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let attacker = snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 500.0, 0.5, 1),
        )
        .unwrap();

    // Victim has an OnDamageTaken reflect trigger — if killed in one shot, dead victim must NOT fire it!
    snap.units[victim.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(1),
            effect_id: EffectId(1),
            event: TriggerEventKind::OnDamageTaken,
            icd_sec: 0.0,
            icd_periodic_only: false,
            max_fires: 0,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::DealDamage {
                target: TriggerTarget::EventOther,
                effect_id: EffectId(2),
                damage_type: DamageType::True,
                source_tag: DamageSourceTag::Reflect,
                base: 50.0,
                ad_ratio: 0.0,
                ap_ratio: 0.0,
                max_hp_ratio: 0.0,
                can_crit: false,
                execute_threshold: None,
                bypass_shields: false,
            },
        })
        .unwrap();
    stats::recompute_dirty_units(&mut snap, &cfg);

    let mut q = FixedVec::new();
    q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
        victim,
        hit: HitSnapshot {
            attacker_id: attacker,
            attacker_team: Team::Red,
            effect_id: EffectId(10),
            damage_type: DamageType::Physical,
            source_tag: DamageSourceTag::BasicAttack,
            raw_base_damage: 500.0,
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
            primary_target: Some(victim),
            on_kill_reg: None,
        },
        is_periodic: false,
    }))
    .unwrap();
    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();

    assert!(snap.unit(victim).unwrap().pending_death);
    assert_eq!(
        snap.unit(attacker).unwrap().damage_taken,
        0.0,
        "killed (pending_death) unit must not fire OnDamageTaken reflect"
    );

    // Test OnHpBelowRatio does NOT disarm when blocked by active ICD!
    let mut s2 = CombatSnapshot::new(1008);
    let holder = s2
        .add_unit(
            1,
            Team::Blue,
            Role::Fighter,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let foe = s2
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    s2.units[holder.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(1),
            effect_id: EffectId(50),
            event: TriggerEventKind::OnHpBelowRatio(0.50),
            icd_sec: 1.0,
            icd_periodic_only: false,
            max_fires: 1,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::ApplyShield {
                target: TriggerTarget::SelfUnit,
                effect_id: EffectId(50),
                base: 200.0,
                max_hp_ratio: 0.0,
                ap_ratio: 0.0,
                duration_sec: 5.0,
            },
        })
        .unwrap();
    // Pre-seed active ICD for (EffectId(50), holder, foe)
    s2.icd_table
        .try_push(tft_sim_core::state::IcdEntry {
            effect_id: EffectId(50),
            caster: holder,
            target: foe,
            remaining_sec: 0.5,
            periodic_only: false,
        })
        .unwrap();
    stats::recompute_dirty_units(&mut s2, &cfg);

    let hit_600 = HitSnapshot {
        attacker_id: foe,
        attacker_team: Team::Red,
        effect_id: EffectId(1),
        damage_type: DamageType::True,
        source_tag: DamageSourceTag::Spell,
        raw_base_damage: 600.0,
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
        primary_target: Some(holder),
        on_kill_reg: None,
    };
    let mut q2 = FixedVec::new();
    q2.try_push(CausalEvent::root(CausalEventKind::DamageHit {
        victim: holder,
        hit: hit_600,
        is_periodic: false,
    }))
    .unwrap();
    let mut ev2 = 0;
    drain_causal_queue(&mut s2, &mut q2, &cfg, None, &mut ev2).unwrap();
    assert_eq!(s2.unit(holder).unwrap().trigger_fire_counts[0], 0);
    assert!(
        s2.unit(holder).unwrap().hp_below_armed[0],
        "OnHpBelowRatio must stay armed when blocked by ICD"
    );

    // Clear ICD and deal 10 damage -> trigger must now fire!
    s2.icd_table.clear();
    q2.try_push(CausalEvent::root(CausalEventKind::DamageHit {
        victim: holder,
        hit: HitSnapshot {
            raw_base_damage: 10.0,
            ..hit_600
        },
        is_periodic: false,
    }))
    .unwrap();
    drain_causal_queue(&mut s2, &mut q2, &cfg, None, &mut ev2).unwrap();
    assert_eq!(s2.unit(holder).unwrap().trigger_fire_counts[0], 1);
}

#[test]
fn p0_06_abort_channel_mid_dash_keeps_reserved_and_hitbox_synced() {
    let cfg = SimConfig::default();
    let mut reg = AbilityRegistry::new();

    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::DashBehindTarget {
            target: TargetSelector::CurrentTarget,
            speed_hex_per_sec: 4.0,
            pass_effect_id: EffectId(1),
            pass_damage_type: DamageType::Physical,
            pass_formula: DamageFormula {
                flat: 10.0,
                ..Default::default()
            },
            on_kill_inc_reg: None,
        })
        .unwrap();
    let prog = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 1.0,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::AbortChannel,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let mut snap = CombatSnapshot::new(1009);
    let mut dasher_b = clean_base(Role::Fighter, 1000.0, 10.0, 0.5, 1);
    dasher_b.start_mana = 50.0;
    dasher_b.max_mana = 50.0;
    let dasher = snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), dasher_b)
        .unwrap();
    snap.units[dasher.index()].spell_program = Some(prog);

    let enemy = snap
        .add_unit(
            2,
            Team::Red,
            Role::Tank,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Tank, 5000.0, 1.0, 0.2, 1),
        )
        .unwrap();
    snap.units[enemy.index()].cc_timer = 5.0;

    // Tick 1: starts DashBehindTarget (mid-dash)
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert_eq!(snap.executions.len(), 1);
    assert!(snap.executions[0].dash_state.is_some());

    // Abort dasher with hard CC while mid-dash
    let mut q = FixedVec::new();
    q.try_push(CausalEvent::root(CausalEventKind::ApplyBuff {
        source: enemy,
        target: dasher,
        effect_id: EffectId(88),
        policy: StackingPolicy::CrowdControlEnvelope,
        kind: BuffKind::CrowdControl,
        duration_sec: 1.0,
    }))
    .unwrap();
    let mut ev = 0;
    drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();

    assert!(snap.executions.is_empty());
    let d = snap.unit(dasher).unwrap();
    assert_eq!(
        d.reserved_tile, d.hitbox_tile,
        "AbortChannel mid-dash must keep reserved_tile and hitbox_tile synchronized"
    );
    assert_eq!(snap.hitbox_grid[d.hitbox_tile.index()], Some(dasher));
    assert_eq!(snap.hitbox_grid[TileId::new(4, 3).unwrap().index()], None);
}

#[test]
fn p0_07_zero_wait_kill_refund_and_zero_mana_lock_flush() {
    let cfg = SimConfig::default();
    let mut reg = AbilityRegistry::new();

    // Spell: SetNumReg(0, 0) -> DealDamage(lethal, on_kill_inc_reg: 0) -> GrantManaFromReg(reg 0, 25/kill)
    // With ZERO Wait between DealDamage and GrantManaFromReg, and mana_lock_sec = 0.5!
    let mut steps = FixedVec::new();
    steps.try_push(AbilityStep::SetNumReg { reg: 0, value: 0.0 }).unwrap();
    steps
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(1),
            damage_type: DamageType::True,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 500.0,
                ..Default::default()
            },
            can_crit: false,
            execute_threshold: None,
            on_kill_inc_reg: Some(0),
        })
        .unwrap();
    steps
        .try_push(AbilityStep::GrantManaFromReg {
            target: TargetSelector::SelfUnit,
            reg: 0,
            mana_per_count: 25.0,
            apply_mana_amp: false,
        })
        .unwrap();
    let prog = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.5,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let mut snap = CombatSnapshot::new(1010);
    let mut c_b = clean_base(Role::Fighter, 1000.0, 1.0, 0.1, 4);
    c_b.start_mana = 60.0;
    c_b.max_mana = 60.0;
    let caster = snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(5, 3).unwrap(), c_b)
        .unwrap();
    snap.units[caster.index()].spell_program = Some(prog);

    // Weak enemy to kill + strong enemy so combat continues
    let weak = snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Fighter, 100.0, 1.0, 0.1, 1),
        )
        .unwrap();
    let _tank = snap
        .add_unit(
            3,
            Team::Red,
            Role::Tank,
            TileId::new(0, 3).unwrap(),
            clean_base(Role::Tank, 5000.0, 1.0, 0.1, 1),
        )
        .unwrap();
    snap.units[caster.index()].target = Some(weak);

    // Tick 1: spell kills `weak`, increments num_regs[0] to 1, queues 25 refund mana into banked_mana!
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert!(!snap.unit(weak).unwrap().alive);
    assert!(
        (snap.unit(caster).unwrap().banked_mana - 25.0).abs() < 1e-3,
        "kill-refund mana must be preserved during mana lock; got banked={}",
        snap.unit(caster).unwrap().banked_mana
    );

    // Advance 0.6s (18 ticks): mana lock expires and 25 banked mana flushes to current_mana!
    for _ in 0..18 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        snap.unit(caster).unwrap().current_mana >= 25.0 - 1e-3,
        "refunded banked_mana must flush after mana_lock expires; got {}",
        snap.unit(caster).unwrap().current_mana
    );

    // Also verify mana_lock_sec == 0.0 flushes banked_mana immediately on cast start!
    let mut z_steps = FixedVec::new();
    z_steps
        .try_push(AbilityStep::ApplyHeal {
            target: TargetSelector::SelfUnit,
            base: 10.0,
            max_hp_ratio: 0.0,
            ap_ratio: 0.0,
            ad_ratio: 0.0,
        })
        .unwrap();
    let z_prog = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.0,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps: z_steps,
        })
        .unwrap();
    let mut s2 = CombatSnapshot::new(1011);
    let mut b2 = clean_base(Role::Fighter, 1000.0, 1.0, 0.1, 4);
    b2.start_mana = 60.0;
    b2.max_mana = 60.0;
    let u2 = s2
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(5, 3).unwrap(), b2)
        .unwrap();
    s2.units[u2.index()].spell_program = Some(z_prog);
    s2.units[u2.index()].banked_mana = 18.0;
    s2.add_unit(
        2,
        Team::Red,
        Role::Tank,
        TileId::new(0, 3).unwrap(),
        clean_base(Role::Tank, 5000.0, 1.0, 0.1, 1),
    )
    .unwrap();
    step_tick(&mut s2, &reg, &cfg, None).unwrap();
    assert!((s2.unit(u2).unwrap().banked_mana - 0.0).abs() < 1e-4);
    assert!((s2.unit(u2).unwrap().current_mana - 18.0).abs() < 1e-4);
}

#[test]
fn p0_08_friendly_zone_heals_allies_and_backswing_carryover_preserves_exact_as() {
    let cfg = SimConfig::default();
    let mut reg = AbilityRegistry::new();

    // 1. Friendly zone heals allies instead of damaging them!
    let mut z_steps = FixedVec::new();
    z_steps
        .try_push(AbilityStep::SpawnZone {
            target: TargetSelector::SelfUnit,
            effect_id: EffectId(1),
            radius_hex: 2.0,
            duration_sec: 1.2,
            tick_interval_sec: 0.5,
            damage_type: DamageType::Magic,
            formula: DamageFormula {
                flat: 100.0,
                ..Default::default()
            },
            can_crit: false,
            is_friendly: true,
        })
        .unwrap();
    let z_prog = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 2.0,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps: z_steps,
        })
        .unwrap();

    let mut snap = CombatSnapshot::new(1012);
    let mut healer_b = clean_base(Role::Caster, 1000.0, 0.0, 0.01, 4);
    healer_b.start_mana = 50.0;
    healer_b.max_mana = 50.0;
    let healer = snap
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(5, 3).unwrap(), healer_b)
        .unwrap();
    snap.units[healer.index()].spell_program = Some(z_prog);
    snap.units[healer.index()].current_hp = 500.0;
    let foe = snap
        .add_unit(
            2,
            Team::Red,
            Role::Tank,
            TileId::new(0, 3).unwrap(),
            clean_base(Role::Tank, 5000.0, 0.0, 0.01, 1),
        )
        .unwrap();
    snap.units[foe.index()].cc_timer = 10.0;

    for _ in 0..36 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        snap.unit(healer).unwrap().current_hp >= 699.0,
        "friendly zone must heal allies (500 -> ~700), got {}",
        snap.unit(healer).unwrap().current_hp
    );
    assert_eq!(snap.unit(healer).unwrap().damage_taken, 0.0);

    // 2. Backswing carryover: unit with AS=4.0 (period=0.25s = 7.5 ticks) over 10.0s (300 ticks)
    // must land ~40 attacks (not ~37 from losing fractional ticks!).
    let mut as_snap = CombatSnapshot::new(1013);
    let mut attacker_b = clean_base(Role::Fighter, 10_000.0, 10.0, 4.0, 1);
    attacker_b.aa_projectile_speed_hex = None;
    let atk = as_snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), attacker_b)
        .unwrap();
    let dummy = as_snap
        .add_unit(
            2,
            Team::Red,
            Role::Tank,
            TileId::new(3, 3).unwrap(),
            clean_base(Role::Tank, 100_000.0, 0.0, 0.01, 1),
        )
        .unwrap();
    as_snap.units[dummy.index()].cc_timer = 20.0;

    for _ in 0..300 {
        step_tick(&mut as_snap, &reg, &cfg, None).unwrap();
    }
    let hits = (as_snap.unit(atk).unwrap().damage_dealt / 10.0).round() as u32;
    assert!(
        (39..=40).contains(&hits),
        "AS=4.0 over 10s must deal 39-40 attacks with backswing carryover, got {hits}"
    );
}

#[test]
fn p0_09_trace_mode_false_is_silent_and_shred_on_triggering_hit_switch_works() {
    // 1. trace_mode == false must emit 0 entries even when Some(&mut trace) is passed
    let cfg_silent = SimConfig {
        trace_mode: false,
        ..Default::default()
    };
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(1014);
    snap.add_unit(
        1,
        Team::Blue,
        Role::Fighter,
        TileId::new(4, 3).unwrap(),
        clean_base(Role::Fighter, 100.0, 200.0, 1.0, 1),
    )
    .unwrap();
    snap.add_unit(
        2,
        Team::Red,
        Role::Fighter,
        TileId::new(3, 3).unwrap(),
        clean_base(Role::Fighter, 100.0, 200.0, 1.0, 1),
    )
    .unwrap();
    let mut trace = CombatTrace::new();
    run_combat(&mut snap, &reg, &cfg_silent, Some(&mut trace)).unwrap();
    assert!(
        trace.entries.is_empty(),
        "trace_mode=false must not record entries"
    );

    // 2. shred_applies_on_triggering_hit toggle (Last Whisper)
    let run_lw_hit = |shred_on_first: bool| -> f32 {
        let mut cfg = SimConfig::default();
        cfg.damage_flags.shred_applies_on_triggering_hit = shred_on_first;
        let mut s = CombatSnapshot::new(1015);
        let attacker = s
            .add_unit(
                1,
                Team::Blue,
                Role::Marksman,
                TileId::new(6, 3).unwrap(),
                clean_base(Role::Marksman, 1000.0, 100.0, 1.0, 4),
            )
            .unwrap();
        s.units[attacker.index()]
            .triggers
            .try_push(TriggerDef {
                id: TriggerId(1),
                effect_id: EffectId(1),
                event: TriggerEventKind::OnBasicAttackHit,
                icd_sec: 0.0,
                icd_periodic_only: false,
                max_fires: 0,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::EventOther,
                    effect_id: EffectId(1),
                    policy: StackingPolicy::ExclusiveStrongestActive { group: 1 },
                    kind: BuffKind::Stat(StatModifier {
                        kind: StatKind::ArmorPctShred,
                        value: 0.30,
                    }),
                    duration_sec: 3.0,
                },
            })
            .unwrap();
        let mut tank_b = clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1);
        tank_b.armor = 100.0;
        let tank = s
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), tank_b)
            .unwrap();
        stats::recompute_dirty_units(&mut s, &cfg);

        let mut q = FixedVec::new();
        q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
            victim: tank,
            hit: HitSnapshot {
                attacker_id: attacker,
                attacker_team: Team::Blue,
                effect_id: EffectId(0),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::BasicAttack,
                raw_base_damage: 100.0,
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
                primary_target: Some(tank),
                on_kill_reg: None,
            },
            is_periodic: false,
        }))
        .unwrap();
        let mut ev = 0;
        drain_causal_queue(&mut s, &mut q, &cfg, None, &mut ev).unwrap();
        s.unit(tank).unwrap().damage_taken
    };

    let dmg_after = run_lw_hit(false); // 100 / 200 = 50.0
    let dmg_before = run_lw_hit(true); // 100 / 170 = 58.8235
    assert!((dmg_after - 50.0).abs() < 1e-3);
    assert!((dmg_before - (10000.0 / 170.0)).abs() < 1e-3);
}

#[test]
fn p0_10_state_hash_distinguishes_buff_values_and_validate_rejects_nan() {
    let mut cfg = SimConfig::default();
    let mut s1 = CombatSnapshot::new(1016);
    let u = s1
        .add_unit(
            1,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    let mut s2 = s1.clone();
    combat_math::apply_shield(&mut s1, u, u, EffectId(1), 100.0, 4.0).unwrap();
    combat_math::apply_shield(&mut s2, u, u, EffectId(1), 500.0, 4.0).unwrap();
    assert_ne!(
        state_hash(&s1),
        state_hash(&s2),
        "state_hash must detect differing buff payloads even with equal buff counts"
    );

    // NaN / Infinity setup rejection
    let mut bad_base = clean_base(Role::Tank, f32::NAN, 10.0, 1.0, 1);
    assert!(matches!(
        s1.add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), bad_base),
        Err(SimError::InvalidSetup(_))
    ));
    bad_base.max_hp = 1000.0;
    bad_base.attack_speed = f32::INFINITY;
    assert!(matches!(
        s1.add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), bad_base),
        Err(SimError::InvalidSetup(_))
    ));
    cfg.dt = f32::NAN;
    assert!(matches!(s1.validate(&cfg), Err(SimError::InvalidSetup(_))));
    cfg.dt = 1.0 / 30.0;
    cfg.hard_timeout_sec = f32::INFINITY;
    assert!(matches!(s1.validate(&cfg), Err(SimError::InvalidSetup(_))));
}

#[test]
fn p0_11_damage_metering_dpost_true_burn_ticks_sunfire_oncrit_ricochet_execute_empower() {
    let cfg = SimConfig::default();

    // 1. Overkill metering: 500 raw phys hit into 0-armor victim with 100 HP.
    //    battle_stats credits 500.0 damage_dealt / phy_dmg_dealt / damage_taken,
    //    while 20% Omnivamp heals strictly from 100.0 actual HP lost (= 20.0 HP).
    {
        let mut s = CombatSnapshot::new(1101);
        let mut atk_b = clean_base(Role::Fighter, 1000.0, 500.0, 1.0, 1);
        atk_b.omnivamp = 0.20;
        let atk = s
            .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), atk_b)
            .unwrap();
        s.units[atk.index()].current_hp = 500.0;
        let mut vic_b = clean_base(Role::Fighter, 100.0, 10.0, 0.5, 1);
        vic_b.armor = 0.0;
        let vic = s
            .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), vic_b)
            .unwrap();
        stats::recompute_dirty_units(&mut s, &cfg);
        let mut q = FixedVec::new();
        q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
            victim: vic,
            hit: HitSnapshot {
                attacker_id: atk,
                attacker_team: Team::Blue,
                effect_id: EffectId(1),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::Spell,
                raw_base_damage: 500.0,
                can_crit: false,
                is_crit: false,
                crit_mult: 1.0,
                dmg_amp: 0.0,
                attacker_weakness: 0.0,
                armor_ignore: 0.0,
                mr_ignore: 0.0,
                omnivamp: 0.20,
                execute_threshold: None,
                bypass_shields: false,
                skip_vuln: false,
                primary_target: Some(vic),
                on_kill_reg: None,
            },
            is_periodic: false,
        }))
        .unwrap();
        let mut ev = 0;
        drain_causal_queue(&mut s, &mut q, &cfg, None, &mut ev).unwrap();
        assert!((s.unit(atk).unwrap().damage_dealt - 500.0).abs() < 1e-3);
        assert!((s.unit(atk).unwrap().phy_dmg_dealt - 500.0).abs() < 1e-3);
        assert!((s.unit(vic).unwrap().damage_taken - 500.0).abs() < 1e-3);
        assert!(
            (s.unit(atk).unwrap().current_hp - 520.0).abs() < 1e-3,
            "omnivamp must heal from clamped 100 HP lost (520), got {}",
            s.unit(atk).unwrap().current_hp
        );
    }

    // 2. BonusTrueDmgPct scales off post-mitigation damage (100 raw vs 100 armor = 50 d_post -> 20% = 10 true).
    {
        let mut s = CombatSnapshot::new(1102);
        let atk = s
            .add_unit(
                1,
                Team::Blue,
                Role::Marksman,
                TileId::new(6, 3).unwrap(),
                clean_base(Role::Marksman, 1000.0, 100.0, 1.0, 4),
            )
            .unwrap();
        s.units[atk.index()].static_mods.bonus_true_dmg_pct = 0.20;
        let mut vic_b = clean_base(Role::Tank, 1000.0, 10.0, 0.5, 1);
        vic_b.armor = 100.0;
        let vic = s
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), vic_b)
            .unwrap();
        stats::recompute_dirty_units(&mut s, &cfg);
        let mut q = FixedVec::new();
        q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
            victim: vic,
            hit: HitSnapshot {
                attacker_id: atk,
                attacker_team: Team::Blue,
                effect_id: EffectId(2),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::BasicAttack,
                raw_base_damage: 100.0,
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
                primary_target: Some(vic),
                on_kill_reg: None,
            },
            is_periodic: false,
        }))
        .unwrap();
        let mut ev = 0;
        drain_causal_queue(&mut s, &mut q, &cfg, None, &mut ev).unwrap();
        assert!((s.unit(atk).unwrap().phy_dmg_dealt - 50.0).abs() < 1e-3);
        assert!(
            (s.unit(atk).unwrap().true_dmg_dealt - 10.0).abs() < 1e-3,
            "bonus true must be 20% of d_post (10.0), got {}",
            s.unit(atk).unwrap().true_dmg_dealt
        );
    }

    // 3. Burn 5.0s fires all 5 ticks (not 4), and NearestUnburnedEnemyWithin spreads to distinct enemies.
    {
        let reg = AbilityRegistry::new();
        let mut s = CombatSnapshot::new(1103);
        let mut tank_b = clean_base(Role::Tank, 5000.0, 0.0, 0.01, 1);
        tank_b.max_mana = 0.0;
        let tank = s
            .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), tank_b)
            .unwrap();
        s.units[tank.index()].cc_timer = 20.0;
        let mut e1_b = clean_base(Role::Tank, 1000.0, 0.0, 0.01, 1);
        e1_b.max_mana = 0.0;
        let e1 = s
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), e1_b)
            .unwrap();
        let e2 = s
            .add_unit(3, Team::Red, Role::Tank, TileId::new(3, 4).unwrap(), e1_b)
            .unwrap();
        s.units[e1.index()].cc_timer = 20.0;
        s.units[e2.index()].cc_timer = 20.0;
        s.units[tank.index()]
            .push_trigger(TriggerDef {
                id: TriggerId(1),
                effect_id: EffectId(30),
                event: TriggerEventKind::OnCombatStart,
                icd_sec: 0.0,
                icd_periodic_only: false,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::NearestUnburnedEnemyWithin { radius_hex: 2 },
                    effect_id: EffectId(31),
                    policy: StackingPolicy::ExclusiveStrongestActive { group: 3 },
                    kind: BuffKind::Burn { dps_pct_max_hp: 0.01 },
                    duration_sec: 5.0,
                },
            })
            .unwrap();
        s.units[tank.index()]
            .push_trigger(TriggerDef {
                id: TriggerId(2),
                effect_id: EffectId(32),
                event: TriggerEventKind::OnPeriodic { interval_sec: 2.0 },
                icd_sec: 0.0,
                icd_periodic_only: false,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::NearestUnburnedEnemyWithin { radius_hex: 2 },
                    effect_id: EffectId(31),
                    policy: StackingPolicy::ExclusiveStrongestActive { group: 3 },
                    kind: BuffKind::Burn { dps_pct_max_hp: 0.01 },
                    duration_sec: 5.0,
                },
            })
            .unwrap();
        // Run 8.0s (240 ticks): e1 burns at t=0..5 (5 ticks = 50), e2 burns at t=2..7 (5 ticks = 50)
        for _ in 0..240 {
            step_tick(&mut s, &reg, &cfg, None).unwrap();
        }
        assert!(
            (s.unit(e1).unwrap().damage_taken - 50.0).abs() < 1e-2,
            "e1 must take full 5 ticks of 1% Burn (50.0), got {}",
            s.unit(e1).unwrap().damage_taken
        );
        assert!(
            (s.unit(e2).unwrap().damage_taken - 50.0).abs() < 1e-2,
            "Sunfire must spread to unburned e2 for full 5 ticks (50.0), got {}",
            s.unit(e2).unwrap().damage_taken
        );
    }

    // 4. OnCrit, Trickshot ricochet (no infinite recursion), and team_execute_budget cap.
    {
        let mut s = CombatSnapshot::new(1104);
        let atk = s
            .add_unit(
                1,
                Team::Blue,
                Role::Marksman,
                TileId::new(6, 3).unwrap(),
                clean_base(Role::Marksman, 1000.0, 100.0, 1.0, 4),
            )
            .unwrap();
        s.units[atk.index()].ricochet_count = 1;
        s.units[atk.index()].ricochet_dmg_ratio = 0.30;
        s.units[atk.index()]
            .push_trigger(TriggerDef {
                id: TriggerId(1),
                effect_id: EffectId(40),
                event: TriggerEventKind::OnCrit,
                icd_sec: 0.0,
                icd_periodic_only: false,
                max_fires: 0,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::SelfUnit,
                    effect_id: EffectId(41),
                    policy: StackingPolicy::StackCount { max: 4, refresh: true },
                    kind: BuffKind::Stat(StatModifier {
                        kind: StatKind::DmgAmpPct,
                        value: 0.05,
                    }),
                    duration_sec: 5.0,
                },
            })
            .unwrap();
        s.units[atk.index()]
            .push_trigger(TriggerDef {
                id: TriggerId(2),
                effect_id: EffectId(43),
                event: TriggerEventKind::OnDamageDealt,
                icd_sec: 0.5,
                icd_periodic_only: false,
                max_fires: 0,
                source_filter: Some(DamageSourceTag::BasicAttack),
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::EventOther,
                    effect_id: EffectId(44),
                    policy: StackingPolicy::ExclusiveStrongestActive { group: 3 },
                    kind: BuffKind::Burn { dps_pct_max_hp: 0.01 },
                    duration_sec: 5.0,
                },
            })
            .unwrap();
        let mut e_b = clean_base(Role::Fighter, 1000.0, 10.0, 0.5, 1);
        e_b.armor = 0.0;
        let e1 = s.add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), e_b).unwrap();
        let e2 = s.add_unit(3, Team::Red, Role::Fighter, TileId::new(3, 4).unwrap(), e_b).unwrap();
        s.units[e1.index()].current_hp = 150.0;
        s.units[e2.index()].current_hp = 110.0;
        // Budget = 1 execute at 10% (100 HP): e1 drops to 50 <= 100 -> executed (budget 1->0),
        // then ricochet drops e2 to 80 <= 100 -> NOT executed because budget exhausted!
        s.team_execute_budget[Team::Blue.index()] = 1;
        s.team_execute_threshold[Team::Blue.index()] = 0.10;
        stats::recompute_dirty_units(&mut s, &cfg);

        let mut q = FixedVec::new();
        q.try_push(CausalEvent::root(CausalEventKind::DamageHit {
            victim: e1,
            hit: HitSnapshot {
                attacker_id: atk,
                attacker_team: Team::Blue,
                effect_id: EffectId(42),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::BasicAttack,
                raw_base_damage: 100.0,
                can_crit: true,
                is_crit: true,
                crit_mult: 1.0,
                dmg_amp: 0.0,
                attacker_weakness: 0.0,
                armor_ignore: 0.0,
                mr_ignore: 0.0,
                omnivamp: 0.0,
                execute_threshold: None,
                bypass_shields: false,
                skip_vuln: false,
                primary_target: Some(e1),
                on_kill_reg: None,
            },
            is_periodic: false,
        }))
        .unwrap();
        let mut ev = 0;
        drain_causal_queue(&mut s, &mut q, &cfg, None, &mut ev).unwrap();
        stats::recompute_dirty_units(&mut s, &cfg);
        assert!(s.unit(e1).unwrap().pending_death, "e1 must be executed by team execute budget");
        assert!(
            !s.unit(e2).unwrap().pending_death && (s.unit(e2).unwrap().current_hp - 80.0).abs() < 1e-2,
            "e2 must take 30 ricochet dmg and survive (budget exhausted), hp={}",
            s.unit(e2).unwrap().current_hp
        );
        assert!(
            (s.unit(atk).unwrap().computed.dmg_amp - 0.05).abs() < 1e-4,
            "OnCrit must grant exactly 1 stack of Striker's Flail DmgAmp per chain, got {}",
            s.unit(atk).unwrap().computed.dmg_amp
        );
        assert!(
            s.buffs
                .as_slice()
                .iter()
                .any(|b| b.target == e2 && matches!(b.kind, BuffKind::Burn { .. })),
            "Trickshot ricochet must propagate EventOther Burn debuffs to bounce target e2"
        );
        assert_eq!(s.team_execute_budget[Team::Blue.index()], 0);
    }
}
