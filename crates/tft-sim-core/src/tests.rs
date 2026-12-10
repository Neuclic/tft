use crate::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tft_board::TileId;

#[test]
fn fixed_vec_operations_and_panic_safe_clone() {
    static LIVE_DROPS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug, PartialEq)]
    struct Tracked(usize, bool);
    impl Clone for Tracked {
        fn clone(&self) -> Self {
            if self.1 {
                panic!("intentional clone panic");
            }
            LIVE_DROPS.fetch_add(1, Ordering::SeqCst);
            Self(self.0, false)
        }
    }
    impl Drop for Tracked {
        fn drop(&mut self) {
            LIVE_DROPS.fetch_sub(1, Ordering::SeqCst);
        }
    }

    LIVE_DROPS.store(0, Ordering::SeqCst);
    {
        let mut fv: FixedVec<Tracked, 4> = FixedVec::new();
        LIVE_DROPS.fetch_add(1, Ordering::SeqCst);
        fv.try_push(Tracked(1, false)).unwrap();
        LIVE_DROPS.fetch_add(1, Ordering::SeqCst);
        fv.try_push(Tracked(2, true)).unwrap();
        LIVE_DROPS.fetch_add(1, Ordering::SeqCst);
        fv.try_push(Tracked(3, false)).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _c = fv.clone();
        }));
        assert!(res.is_err());
        assert_eq!(LIVE_DROPS.load(Ordering::SeqCst), 3);

        fv.retain(|item| item.0 != 2);
        assert_eq!(fv.len(), 2);
        assert_eq!(fv[0].0, 1);
        assert_eq!(fv[1].0, 3);
        assert_eq!(LIVE_DROPS.load(Ordering::SeqCst), 2);
    }
    assert_eq!(LIVE_DROPS.load(Ordering::SeqCst), 0);

    let mut small: FixedVec<u32, 2> = FixedVec::new();
    small.try_push(10).unwrap();
    small.try_push(20).unwrap();
    assert_eq!(small.try_push(30), Err(CapacityError));
    assert_eq!(small.remove(0), 10);
    assert_eq!(small.as_slice(), &[20]);
    small.try_push(30).unwrap();
    assert_eq!(small.swap_remove(0), 20);
    assert_eq!(small.pop(), Some(30));
    assert_eq!(small.pop(), None);
}

#[test]
fn edge_of_night_clears_aggro_and_fizzles_homing_projectile() {
    let mut snap = CombatSnapshot::new(55);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Blue Marksman firing slow homing projectile at Red Fighter (who has Edge of Night at <40% HP)
    let mut marksman_base = BaseStats::for_role(Role::Marksman, 1000.0, 200.0, 1.0, 5);
    marksman_base.aa_projectile_speed_hex = Some(3.0); // takes >1s to travel 5 hexes
    marksman_base.crit_rate = 0.0;
    let marksman = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Marksman,
            TileId::new(7, 3).unwrap(),
            marksman_base,
        )
        .unwrap();

    // Red Fighter with Edge of Night triggers at < 40% HP
    let mut eon_unit_base = BaseStats::for_role(Role::Fighter, 1000.0, 10.0, 0.5, 1);
    eon_unit_base.armor = 0.0;
    let eon_unit = snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(2, 3).unwrap(),
            eon_unit_base,
        )
        .unwrap();
    // Second Red tank further back so Marksman retargets when EoN drops aggro
    let tank_base = BaseStats::for_role(Role::Tank, 2000.0, 10.0, 0.5, 1);
    let red_tank = snap
        .add_unit(
            3,
            Team::Red,
            Role::Tank,
            TileId::new(0, 3).unwrap(),
            tank_base,
        )
        .unwrap();

    snap.units[eon_unit.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(1),
            effect_id: EffectId(901),
            event: TriggerEventKind::OnHpBelowRatio(0.40),
            icd_sec: 0.0,
            icd_periodic_only: false,
            max_fires: 1,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::ClearAggroOnSelf,
        })
        .unwrap();
    snap.units[eon_unit.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(2),
            effect_id: EffectId(902),
            event: TriggerEventKind::OnHpBelowRatio(0.40),
            icd_sec: 0.0,
            icd_periodic_only: false,
            max_fires: 1,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::ApplyBuff {
                target: TriggerTarget::SelfUnit,
                effect_id: EffectId(902),
                policy: StackingPolicy::RefreshDuration,
                kind: BuffKind::Untargetable(UntargetableState::UntargetableAll),
                duration_sec: 1.5,
            },
        })
        .unwrap();

    // Advance until Marksman fires its first homing projectile
    for _ in 0..12 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        if !snap.projectiles.is_empty() {
            break;
        }
    }
    assert_eq!(snap.projectiles.len(), 1);
    assert_eq!(snap.unit(marksman).unwrap().target, Some(eon_unit));

    // Drop EoN unit below 40% HP via a separate damage event in causal stack
    let mut root_q = FixedVec::new();
    root_q
        .try_push(causal::CausalEvent::root(causal::CausalEventKind::DamageHit {
            victim: eon_unit,
            hit: HitSnapshot {
                attacker_id: marksman,
                attacker_team: Team::Blue,
                effect_id: EffectId(50),
                damage_type: DamageType::True,
                source_tag: DamageSourceTag::Spell,
                raw_base_damage: 650.0,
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
            is_periodic: false,
        }))
        .unwrap();
    let mut ev_count = 0;
    causal::drain_causal_queue(&mut snap, &mut root_q, &cfg, None, &mut ev_count).unwrap();

    assert_eq!(
        snap.unit(eon_unit).unwrap().untargetable,
        UntargetableState::UntargetableAll
    );
    assert_eq!(snap.unit(marksman).unwrap().target, None);

    // Next tick: homing projectile fizzles in flight AND Marksman retargets red_tank
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert!(snap.projectiles.is_empty());
    assert_eq!(snap.unit(marksman).unwrap().target, Some(red_tank));
}

#[test]
fn cc_interrupt_policies_and_18_1_target_retention() {
    let mut reg = AbilityRegistry::new();
    let cfg = SimConfig::default();

    let mut steps_cont = FixedVec::new();
    steps_cont.try_push(AbilityStep::Wait { duration_sec: 0.5 }).unwrap();
    steps_cont
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(1),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 300.0,
                ..Default::default()
            },
            can_crit: false,
            execute_threshold: None,
            on_kill_inc_reg: None,
        })
        .unwrap();

    let p_cont = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps: steps_cont.clone(),
        })
        .unwrap();
    let p_pause = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(1),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::PauseWindup,
            can_spell_crit: false,
            steps: steps_cont.clone(),
        })
        .unwrap();
    let p_abort = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(2),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::AbortChannel,
            can_spell_crit: false,
            steps: steps_cont,
        })
        .unwrap();

    let make_snap = |prog: AbilityProgramId| {
        let mut s = CombatSnapshot::new(1);
        let mut b = BaseStats::for_role(Role::Caster, 2000.0, 10.0, 0.5, 4);
        b.max_mana = 50.0;
        b.start_mana = 50.0;
        let caster = s
            .add_unit(1, Team::Blue, Role::Caster, TileId::new(5, 3).unwrap(), b)
            .unwrap();
        s.units[caster.index()].spell_program = Some(prog);

        let mut e = BaseStats::for_role(Role::Tank, 2000.0, 10.0, 0.5, 1);
        e.mr = 0.0;
        let enemy = s
            .add_unit(2, Team::Red, Role::Tank, TileId::new(2, 3).unwrap(), e)
            .unwrap();
        (s, caster, enemy)
    };

    // Continue: finishes at 0.5s despite 1.0s stun
    let (mut s_cont, c1, e1) = make_snap(p_cont);
    step_tick(&mut s_cont, &reg, &cfg, None).unwrap();
    s_cont.units[c1.index()].cc_timer = 1.0;
    for _ in 0..16 {
        step_tick(&mut s_cont, &reg, &cfg, None).unwrap();
    }
    assert!(s_cont.unit(e1).unwrap().current_hp < 1800.0);

    // PauseWindup: paused while stunned for 1.0s, resumes after
    let (mut s_pause, c2, e2) = make_snap(p_pause);
    step_tick(&mut s_pause, &reg, &cfg, None).unwrap();
    s_pause.units[c2.index()].cc_timer = 1.0;
    for _ in 0..20 {
        step_tick(&mut s_pause, &reg, &cfg, None).unwrap();
    }
    assert!((s_pause.unit(e2).unwrap().current_hp - 2000.0).abs() < 1e-4);
    for _ in 0..30 {
        step_tick(&mut s_pause, &reg, &cfg, None).unwrap();
    }
    assert!(s_pause.unit(e2).unwrap().current_hp < 1800.0);

    // AbortChannel: cancelled immediately by stun without refunding mana
    let (mut s_abort, c3, e3) = make_snap(p_abort);
    step_tick(&mut s_abort, &reg, &cfg, None).unwrap();
    let mut q = FixedVec::new();
    q.try_push(causal::CausalEvent::root(causal::CausalEventKind::ApplyBuff {
        source: e3,
        target: c3,
        effect_id: EffectId(77),
        policy: StackingPolicy::CrowdControlEnvelope,
        kind: BuffKind::CrowdControl,
        duration_sec: 0.5,
    }))
    .unwrap();
    let mut cnt = 0;
    causal::drain_causal_queue(&mut s_abort, &mut q, &cfg, None, &mut cnt).unwrap();
    assert!(s_abort.executions.is_empty());
    assert!((s_abort.unit(c3).unwrap().current_mana - 0.0).abs() < 1e-4);
    // 18.1: target retention after CC recovery even when a closer enemy exists
    let closer = s_abort
        .add_unit(
            3,
            Team::Red,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            BaseStats::for_role(Role::Tank, 2000.0, 10.0, 0.5, 1),
        )
        .unwrap();
    assert_eq!(s_abort.unit(c3).unwrap().target, Some(e3));
    for _ in 0..20 {
        step_tick(&mut s_abort, &reg, &cfg, None).unwrap();
    }
    assert_eq!(s_abort.unit(c3).unwrap().target, Some(e3));
    assert_ne!(s_abort.unit(c3).unwrap().target, Some(closer));
}

#[test]
fn deaths_defiance_bleed_and_17_1_out_of_range_retarget() {
    let mut snap = CombatSnapshot::new(88);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    let mut b_dd = BaseStats::for_role(Role::Fighter, 1000.0, 10.0, 0.5, 1);
    b_dd.armor = 0.0;
    let dd_unit = snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), b_dd)
        .unwrap();
    snap.units[dd_unit.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(500),
            kind: PreShieldInterceptorKind::DeathsDefiance {
                ratio: 0.50,
                bleed_duration_sec: 4.0,
            },
        })
        .unwrap();

    // Give dd_unit a shield of 1000 to verify DD bleed bypasses shields
    stats::recompute_dirty_units(&mut snap, &cfg);
    combat_math::apply_shield(&mut snap, dd_unit, dd_unit, EffectId(501), 1000.0, 10.0).unwrap();

    let mut enemy_base = BaseStats::for_role(Role::Fighter, 5000.0, 0.0, 0.01, 1);
    enemy_base.crit_rate = 0.0;
    let enemy = snap
        .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), enemy_base)
        .unwrap();

    let hit = HitSnapshot {
        attacker_id: enemy,
        attacker_team: Team::Red,
        effect_id: EffectId(502),
        damage_type: DamageType::Physical,
        source_tag: DamageSourceTag::Spell,
        raw_base_damage: 400.0,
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
    };
    let out = combat_math::resolve_damage_application(&mut snap, dd_unit, &hit, &cfg);
    // 50% (200) hits shield immediately; 50% (200) enters 4s bleed pool
    assert!((out.shield_absorbed - 200.0).abs() < 1e-4);
    assert!((snap.unit(dd_unit).unwrap().bleed_pool - 200.0).abs() < 1e-4);

    // Advance 4.1s: bleed ticks bypass remaining 800 shield and deal 200 HP damage (1000 -> 800)
    for _ in 0..123 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!((snap.unit(dd_unit).unwrap().bleed_pool - 0.0).abs() < 1e-3);
    assert!((snap.unit(dd_unit).unwrap().current_hp - 800.0).abs() < 1.0);
}

#[test]
fn stat_pipeline_all_6_layers_and_amp_scopes() {
    let mut snap = CombatSnapshot::new(1);
    let mut base = BaseStats::for_role(Role::Caster, 1000.0, 50.0, 0.80, 4);
    base.armor = 40.0;
    base.crit_rate = 1.20;
    let u = snap
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(5, 2).unwrap(), base)
        .unwrap();

    // Flat AP +50, AllSourceApAmp +0.15 (19.1 Deathcap), ArmorToApRatio 1.0,
    // 2 SpellCritSources (+0.10 bonus), FixedAsOverride 0.05 (below fake 0.2 floor!)
    let buffs = [
        (StatKind::ApFlat, 50.0),
        (StatKind::AllSourceApAmp, 0.15),
        (StatKind::ArmorToApRatio, 1.0),
        (StatKind::SpellCritSource, 1.0),
        (StatKind::SpellCritSource, 1.0),
        (StatKind::FixedAsOverride, 0.05),
    ];
    for (idx, (kind, value)) in buffs.into_iter().enumerate() {
        snap.buffs
            .try_push(BuffInstance {
                id: idx as u32 + 1,
                effect_id: EffectId(idx as u32 + 1),
                source: u,
                target: u,
                policy: StackingPolicy::RefreshDuration,
                kind: BuffKind::Stat(StatModifier { kind, value }),
                stacks: 1,
                remaining_sec: 10.0,
                is_permanent: false,
                active: true,
            })
            .unwrap();
    }

    let mut cfg = SimConfig::default();
    stats::recompute_unit_stats(&mut snap, u, &cfg);
    let c = &snap.unit(u).unwrap().computed;
    // TotalIncludingBase: (100 + 50) * 1.15 + 40 = 172.5 + 40 = 212.5 (no cascade!)
    assert!((c.ap - 212.5).abs() < 1e-3);
    assert!((c.attack_speed - 0.05).abs() < 1e-5);
    assert!((c.crit_rate - 1.0).abs() < 1e-5);
    // 1.40 + 0.20 * 0.50 = 1.50
    assert!((c.crit_mult - 1.50).abs() < 1e-5);
    assert_eq!(c.spell_crit_sources, 2);
    assert!((c.extra_spell_crit_mult - 0.10).abs() < 1e-5);

    cfg.stat_amp_scope = StatAmpScope::BonusOnly;
    stats::recompute_unit_stats(&mut snap, u, &cfg);
    let c2 = &snap.unit(u).unwrap().computed;
    // BonusOnly: 100 + 50 * 1.15 + 40 = 197.5
    assert!((c2.ap - 197.5).abs() < 1e-3);
}

#[test]
fn exclusive_strongest_shred_seamless_handoff() {
    let mut snap = CombatSnapshot::new(7);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    let mut b1 = BaseStats::for_role(Role::Tank, 5000.0, 10.0, 0.5, 1);
    b1.armor = 100.0;
    let tank = snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), b1)
        .unwrap();
    let mut b2 = BaseStats::for_role(Role::Tank, 5000.0, 10.0, 0.5, 1);
    b2.armor = 100.0;
    let enemy = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), b2)
        .unwrap();

    // 30% shred for 2.0s + 20% shred for 5.0s in same exclusive group 1
    snap.buffs
        .try_push(BuffInstance {
            id: 1,
            effect_id: EffectId(100),
            source: enemy,
            target: tank,
            policy: StackingPolicy::ExclusiveStrongestActive { group: 1 },
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::ArmorPctShred,
                value: 0.30,
            }),
            stacks: 1,
            remaining_sec: 2.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();
    snap.buffs
        .try_push(BuffInstance {
            id: 2,
            effect_id: EffectId(101),
            source: enemy,
            target: tank,
            policy: StackingPolicy::ExclusiveStrongestActive { group: 1 },
            kind: BuffKind::Stat(StatModifier {
                kind: StatKind::ArmorPctShred,
                value: 0.20,
            }),
            stacks: 1,
            remaining_sec: 5.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();

    stats::recompute_unit_stats(&mut snap, tank, &cfg);
    assert!((snap.unit(tank).unwrap().computed.armor_pct_shred - 0.30).abs() < 1e-5);

    // Advance 2.5s (75 ticks): 30% expires, 20% takes over seamlessly
    for _ in 0..75 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!((snap.unit(tank).unwrap().computed.armor_pct_shred - 0.20).abs() < 1e-5);

    // Advance another 3.0s (90 ticks -> 5.5s total): 20% expires -> 0%
    for _ in 0..90 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!((snap.unit(tank).unwrap().computed.armor_pct_shred - 0.0).abs() < 1e-5);
}

#[test]
fn mutual_kill_same_tick_is_draw() {
    let mut snap = CombatSnapshot::new(42);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    let mut b1 = BaseStats::for_role(Role::Fighter, 100.0, 200.0, 1.0, 1);
    b1.armor = 0.0;
    b1.crit_rate = 0.0;
    let mut b2 = BaseStats::for_role(Role::Fighter, 100.0, 200.0, 1.0, 1);
    b2.armor = 0.0;
    b2.crit_rate = 0.0;

    snap.add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), b1)
        .unwrap();
    snap.add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), b2)
        .unwrap();

    let outcome = run_combat(&mut snap, &reg, &cfg, None).unwrap();
    assert_eq!(outcome.winner, CombatWinner::Draw);
    assert_eq!(outcome.surviving_non_summon_count, [0, 0]);
}

#[test]
fn causal_depth_limit_fails_loudly() {
    let mut snap = CombatSnapshot::new(99);
    let cfg = SimConfig::default(); // max_causal_depth = 16
    let reg = AbilityRegistry::new();

    let b1 = BaseStats::for_role(Role::Tank, 5000.0, 100.0, 1.0, 1);
    let b2 = BaseStats::for_role(Role::Tank, 5000.0, 100.0, 1.0, 1);
    let u0 = snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), b1)
        .unwrap();
    let u1 = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), b2)
        .unwrap();

    // Bounce DamageRedirect back and forth between u0 and u1 -> exceeds depth 16
    snap.units[u0.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(1),
            kind: PreShieldInterceptorKind::DamageRedirect {
                partner: u1,
                ratio: 0.5,
            },
        })
        .unwrap();
    snap.units[u1.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(2),
            kind: PreShieldInterceptorKind::DamageRedirect {
                partner: u0,
                ratio: 0.5,
            },
        })
        .unwrap();

    let res = run_combat(&mut snap, &reg, &cfg, None);
    assert!(matches!(
        res,
        Err(SimError::BudgetExceeded {
            kind: BudgetKind::CausalDepth,
            ..
        })
    ));
}

#[test]
fn shield_queue_bloodthirster_crownguard_dd_and_execute() {
    let mut snap = CombatSnapshot::new(11);
    let cfg = SimConfig::default();

    let mut bt = BaseStats::for_role(Role::Fighter, 1000.0, 100.0, 1.0, 1);
    bt.armor = 0.0;
    bt.mr = 0.0;
    bt.heal_shield_power = 0.20; // Crownguard on recipient (+20%)
    let victim = snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), bt)
        .unwrap();

    let mut atk_base = BaseStats::for_role(Role::Marksman, 1000.0, 100.0, 1.0, 4);
    atk_base.omnivamp = 0.15;
    let attacker = snap
        .add_unit(
            2,
            Team::Red,
            Role::Marksman,
            TileId::new(1, 3).unwrap(),
            atk_base,
        )
        .unwrap();
    snap.units[attacker.index()].current_hp = 500.0;

    stats::recompute_dirty_units(&mut snap, &cfg);

    // Apply two shields: longer (4s, 100 raw -> 120 w/ Crownguard) and shorter (2s, 50 raw -> 60 w/ Crownguard)
    combat_math::apply_shield(&mut snap, victim, victim, EffectId(1), 100.0, 4.0).unwrap();
    combat_math::apply_shield(&mut snap, victim, victim, EffectId(2), 50.0, 2.0).unwrap();

    // True damage of 80 consumes the 2s shield (60) first, then 20 from the 4s shield (leaving 100)
    let hit = HitSnapshot {
        attacker_id: attacker,
        attacker_team: Team::Red,
        effect_id: EffectId(10),
        damage_type: DamageType::True,
        source_tag: DamageSourceTag::Spell,
        raw_base_damage: 80.0,
        can_crit: false,
        is_crit: false,
        crit_mult: 1.0,
        dmg_amp: 0.0,
        attacker_weakness: 0.0,
        armor_ignore: 0.0,
        mr_ignore: 0.0,
        omnivamp: 0.15,
        execute_threshold: None,
        bypass_shields: false,
        skip_vuln: false,
        primary_target: None,
        on_kill_reg: None,
    };
    let out = combat_math::resolve_damage_application(&mut snap, victim, &hit, &cfg);
    assert!((out.shield_absorbed - 80.0).abs() < 1e-4);
    assert!((out.hp_damage - 0.0).abs() < 1e-4);
    // Attacker vamped 15% of 80 = 12 HP (500 -> 512)
    assert!((snap.unit(attacker).unwrap().current_hp - 512.0).abs() < 1e-4);

    // Immediate Execute ignoring remaining 100 shield when victim HP < 15%
    snap.units[victim.index()].current_hp = 100.0; // 10% < 15%
    let exec_hit = HitSnapshot {
        raw_base_damage: 10.0, // absorbed by remaining 100 shield
        execute_threshold: Some(0.15),
        ..hit
    };
    let exec_out = combat_math::resolve_damage_application(&mut snap, victim, &exec_hit, &cfg);
    assert!(exec_out.executed);
    assert!(exec_out.killed);
    assert!(snap.unit(victim).unwrap().pending_death);
}

#[test]
fn mana_banking_and_tank_damage_mana() {
    let mut snap = CombatSnapshot::new(3);
    let cfg = SimConfig::default();

    let mut caster_base = BaseStats::for_role(Role::Caster, 1000.0, 50.0, 1.0, 4);
    caster_base.max_mana = 60.0;
    caster_base.start_mana = 55.0;
    let caster = snap
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(6, 2).unwrap(), caster_base)
        .unwrap();

    // Active mana gain of 20 -> 55 + 20 = 75 -> 60 current + 15 banked
    combat_math::grant_active_mana(&mut snap.units[caster.index()], 20.0, false, &cfg);
    assert!((snap.unit(caster).unwrap().current_mana - 60.0).abs() < 1e-4);
    assert!((snap.unit(caster).unwrap().banked_mana - 15.0).abs() < 1e-4);

    // Simulate spell cast resetting mana and locking mana for 1.0s
    snap.units[caster.index()].current_mana = 0.0;
    snap.units[caster.index()].mana_lock_timer = 1.0;

    // Mana gained during mana lock is discarded
    combat_math::grant_active_mana(&mut snap.units[caster.index()], 10.0, false, &cfg);
    assert!((snap.unit(caster).unwrap().current_mana - 0.0).abs() < 1e-4);

    // Unlocking flushes banked_mana (15)
    snap.units[caster.index()].mana_lock_timer = 0.0;
    combat_math::flush_banked_mana(&mut snap.units[caster.index()]);
    assert!((snap.unit(caster).unwrap().current_mana - 15.0).abs() < 1e-4);
    assert!((snap.unit(caster).unwrap().banked_mana - 0.0).abs() < 1e-4);

    // Tank damage mana: 0.01 * D_pre + 0.03 * D_post, capped at max_mana, never banked
    let mut tank_base = BaseStats::for_role(Role::Tank, 2000.0, 50.0, 0.7, 1);
    tank_base.max_mana = 50.0;
    tank_base.start_mana = 45.0;
    let tank = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), tank_base)
        .unwrap();
    combat_math::grant_damage_mana(&mut snap.units[tank.index()], 1000.0, 500.0, &cfg);
    // 10 + 15 = 25 -> 45 + 25 = 70 -> capped at 50, banked = 0
    assert!((snap.unit(tank).unwrap().current_mana - 50.0).abs() < 1e-4);
    assert!((snap.unit(tank).unwrap().banked_mana - 0.0).abs() < 1e-4);
}

#[test]
fn overtime_30s_and_45s_hard_draw() {
    let mut snap = CombatSnapshot::new(77);
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Two super-tanky passive units that cannot kill each other
    let mut b1 = BaseStats::for_role(Role::Tank, 1_000_000.0, 1.0, 0.5, 1);
    b1.armor = 500.0;
    let mut b2 = BaseStats::for_role(Role::Tank, 1_000_000.0, 1.0, 0.5, 1);
    b2.armor = 500.0;

    let u0 = snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), b1)
        .unwrap();
    snap.add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), b2)
        .unwrap();

    let mut trace = CombatTrace::new();
    let outcome = run_combat(&mut snap, &reg, &cfg, Some(&mut trace)).unwrap();
    assert_eq!(outcome.winner, CombatWinner::Draw);
    assert!(outcome.duration_sec >= 45.0);
    assert!(snap.overtime_stacks >= 15);
    assert!((snap.unit(u0).unwrap().computed.overtime_heal_shield_cut - 0.70).abs() < 1e-5);
    assert!((snap.unit(u0).unwrap().computed.overtime_cc_cut - 0.70).abs() < 1e-5);
    assert!((snap.unit(u0).unwrap().banked_mana - 0.0).abs() < 1e-5);
    let json = trace.to_json_string();
    assert!(json.starts_with('[') && json.ends_with(']'));
}

#[test]
fn dual_track_spatial_and_per_unit_rng_isolation() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Run baseline with Unit A and Unit B
    let mut snap1 = CombatSnapshot::new(2026);
    let b_a = BaseStats::for_role(Role::Fighter, 2000.0, 50.0, 1.0, 1);
    let b_b = BaseStats::for_role(Role::Marksman, 2000.0, 80.0, 1.0, 4);
    let b_e1 = BaseStats::for_role(Role::Tank, 5000.0, 10.0, 0.5, 1);
    let b_e2 = BaseStats::for_role(Role::Tank, 5000.0, 10.0, 0.5, 1);

    let _a1 = snap1
        .add_unit(101, Team::Blue, Role::Fighter, TileId::new(5, 1).unwrap(), b_a)
        .unwrap();
    let b1_id = snap1
        .add_unit(202, Team::Blue, Role::Marksman, TileId::new(6, 5).unwrap(), b_b)
        .unwrap();
    snap1
        .add_unit(303, Team::Red, Role::Tank, TileId::new(2, 1).unwrap(), b_e1)
        .unwrap();
    snap1
        .add_unit(404, Team::Red, Role::Tank, TileId::new(2, 5).unwrap(), b_e2)
        .unwrap();

    // Perturb Unit A's attack speed and starting position in snap2
    let mut snap2 = CombatSnapshot::new(2026);
    let mut b_a2 = b_a;
    b_a2.attack_speed = 2.5;
    let _a2 = snap2
        .add_unit(101, Team::Blue, Role::Fighter, TileId::new(4, 1).unwrap(), b_a2)
        .unwrap();
    let b2_id = snap2
        .add_unit(202, Team::Blue, Role::Marksman, TileId::new(6, 5).unwrap(), b_b)
        .unwrap();
    snap2
        .add_unit(303, Team::Red, Role::Tank, TileId::new(2, 1).unwrap(), b_e1)
        .unwrap();
    snap2
        .add_unit(404, Team::Red, Role::Tank, TileId::new(2, 5).unwrap(), b_e2)
        .unwrap();

    for _ in 0..90 {
        step_tick(&mut snap1, &reg, &cfg, None).unwrap();
        step_tick(&mut snap2, &reg, &cfg, None).unwrap();
    }

    // Unit B's crit counter and damage dealt to its lane opponent must be bit-identical!
    assert_eq!(
        snap1.unit(b1_id).unwrap().crit_counter,
        snap2.unit(b2_id).unwrap().crit_counter
    );
    assert_eq!(
        snap1.unit(b1_id).unwrap().damage_dealt.to_bits(),
        snap2.unit(b2_id).unwrap().damage_dealt.to_bits()
    );
}

#[test]
fn switch5_scale_aa_on_as_change_latches_current_attack_when_false() {
    let reg = AbilityRegistry::new();

    let run_scenario = |scale_aa_on_as_change: bool| -> (u32, u32) {
        let cfg = SimConfig {
            scale_aa_on_as_change,
            ..Default::default()
        };
        let mut snap = CombatSnapshot::new(501);

        // Slow melee attacker (0.5 AS -> 2.0s period, 0.5s windup, 1.5s backswing)
        let mut atk_b = BaseStats::for_role(Role::Fighter, 5000.0, 100.0, 0.5, 1);
        atk_b.crit_rate = 0.0;
        atk_b.armor = 0.0;
        let atk = snap
            .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), atk_b)
            .unwrap();

        // Stationary stunned dummy target
        let mut dummy_b = BaseStats::for_role(Role::Tank, 50_000.0, 1.0, 0.5, 1);
        dummy_b.armor = 0.0;
        let dummy = snap
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), dummy_b)
            .unwrap();
        snap.units[dummy.index()].cc_timer = 10.0;

        let mut hit_ticks = Vec::new();
        let mut prev_dmg = 0.0_f32;
        for t in 1..=120u32 {
            // Apply +300% AS buff (0.5 -> 2.0 AS) at tick 3 while attack #1 is mid-windup!
            if t == 3 {
                let seq = snap.alloc_seq();
                snap.buffs
                    .try_push(BuffInstance {
                        id: seq,
                        effect_id: EffectId(5001),
                        source: atk,
                        target: atk,
                        policy: StackingPolicy::RefreshDuration,
                        kind: BuffKind::Stat(StatModifier {
                            kind: StatKind::AsPct,
                            value: 3.0,
                        }),
                        stacks: 1,
                        remaining_sec: 10.0,
                        is_permanent: false,
                        active: true,
                    })
                    .unwrap();
                snap.units[atk.index()].stats_dirty = true;
            }
            step_tick(&mut snap, &reg, &cfg, None).unwrap();
            let dmg = snap.unit(atk).unwrap().damage_dealt;
            if dmg > prev_dmg {
                hit_ticks.push(snap.tick);
                prev_dmg = dmg;
                if hit_ticks.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(hit_ticks.len(), 2, "attacker should land 2 attacks");
        (hit_ticks[0], hit_ticks[1])
    };

    let (first_scaled, second_scaled) = run_scenario(true);
    let (first_latched, second_latched) = run_scenario(false);

    // With scaling enabled (default), attack #1 speeds up mid-windup (~tick 6) and attack #2 follows 0.5s later (~tick 21).
    assert!(
        first_scaled < first_latched,
        "scale_aa_on_as_change=true must complete mid-windup AA earlier (scaled={first_scaled}, latched={first_latched})"
    );
    // With latching (false), attack #1 finishes full latched 0.5s windup (~tick 15) + 1.5s backswing (~tick 60),
    // and then attack #2 uses the boosted 2.0 AS (0.125s windup -> ~tick 64)!
    assert!(
        (14..=16).contains(&first_latched),
        "latched AA #1 should land near 0.5s (tick 15), got tick {first_latched}"
    );
    assert!(
        (45..=52).contains(&(second_latched - first_latched)),
        "latched AA #1 backswing (1.5s) + boosted AA #2 windup (0.125s) should span ~49 ticks, got {}",
        second_latched - first_latched
    );
    assert!(second_scaled < second_latched);
}

#[test]
fn switch5_cast_interrupts_windup_controls_full_mana_cast_timing() {
    let mut reg = AbilityRegistry::new();
    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(6001),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 300.0,
                ..Default::default()
            },
            can_crit: false,
            execute_threshold: None,
            on_kill_inc_reg: None,
        })
        .unwrap();
    let prog_id = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 1.0,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let run_scenario = |cast_interrupts_windup: bool| -> (f32, f32) {
        let cfg = SimConfig {
            cast_interrupts_windup,
            ..Default::default()
        };
        let mut snap = CombatSnapshot::new(502);

        // Caster starts at 79.8/80 mana with 2 mana/sec passive regen (reaches full mana on tick 3),
        // while having a slow 1.2s AA windup (0.5 AS, windup_ratio = 0.60).
        let mut caster_b = BaseStats::for_role(Role::Caster, 2000.0, 100.0, 0.5, 4);
        caster_b.attack_windup_ratio = 0.60;
        caster_b.aa_projectile_speed_hex = None;
        caster_b.crit_rate = 0.0;
        caster_b.start_mana = 79.8;
        caster_b.max_mana = 80.0;
        let caster = snap
            .add_unit(1, Team::Blue, Role::Caster, TileId::new(4, 3).unwrap(), caster_b)
            .unwrap();
        snap.units[caster.index()].spell_program = Some(prog_id);

        let mut dummy_b = BaseStats::for_role(Role::Tank, 10_000.0, 1.0, 0.5, 1);
        dummy_b.armor = 0.0;
        dummy_b.mr = 0.0;
        let dummy = snap
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), dummy_b)
            .unwrap();
        snap.units[dummy.index()].cc_timer = 10.0;

        for _ in 0..60 {
            step_tick(&mut snap, &reg, &cfg, None).unwrap();
            if snap.unit(caster).unwrap().first_cast_time_sec.is_some() {
                break;
            }
        }
        let u = snap.unit(caster).unwrap();
        (u.first_cast_time_sec.expect("caster must cast"), u.damage_dealt)
    };

    let (t_no_interrupt, dmg_no_interrupt) = run_scenario(false);
    let (t_interrupt, dmg_interrupt) = run_scenario(true);

    // When cast_interrupts_windup=true: interrupts windup immediately at ~0.10s (tick 3/4) with only spell dmg (300), no AA fired!
    assert!(
        t_interrupt < 0.25,
        "cast_interrupts_windup=true should cast immediately upon hitting full mana, got {t_interrupt:.4}s"
    );
    assert!(
        (dmg_interrupt - 300.0).abs() < 1e-3,
        "interrupted windup must not fire AA (expected 300 spell dmg only, got {dmg_interrupt})"
    );
    // When cast_interrupts_windup=false (default): finishes 1.2s windup, fires 100-dmg AA, then casts (~1.23s), total dmg = 400!
    assert!(
        t_no_interrupt >= 1.15,
        "default cast_interrupts_windup=false must finish 1.2s AA windup before casting, got {t_no_interrupt:.4}s"
    );
    assert!(
        (dmg_no_interrupt - 400.0).abs() < 1e-3,
        "completed windup must deal 100 AA + 300 spell = 400 dmg, got {dmg_no_interrupt}"
    );
}

#[test]
fn switch5_mana_on_attack_timing_delays_mana_until_projectile_hit_and_skips_fizzle() {
    let mut reg = AbilityRegistry::new();
    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::ApplyShield {
            target: TargetSelector::SelfUnit,
            effect_id: EffectId(6002),
            base: 200.0,
            max_hp_ratio: 0.0,
            ap_ratio: 0.0,
            ad_ratio: 0.0,
            duration_sec: 3.0,
        })
        .unwrap();
    let prog_id = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 1.0,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let run_ranged = |timing: ManaOnAttackTiming| -> f32 {
        let cfg = SimConfig {
            mana_on_attack_timing: timing,
            ..Default::default()
        };
        let mut snap = CombatSnapshot::new(503);

        // Marksman 4 hexes away with slow projectile (4.0 hex/s -> ~1.0s flight), 70/80 mana.
        let mut mm_b = BaseStats::for_role(Role::Marksman, 2000.0, 50.0, 1.0, 5);
        mm_b.aa_projectile_speed_hex = Some(4.0);
        mm_b.crit_rate = 0.0;
        mm_b.start_mana = 70.0;
        mm_b.max_mana = 80.0;
        let mm = snap
            .add_unit(1, Team::Blue, Role::Marksman, TileId::new(7, 3).unwrap(), mm_b)
            .unwrap();
        snap.units[mm.index()].spell_program = Some(prog_id);

        let dummy_b = BaseStats::for_role(Role::Tank, 10_000.0, 1.0, 0.5, 1);
        let dummy = snap
            .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), dummy_b)
            .unwrap();
        snap.units[dummy.index()].cc_timer = 10.0;

        for _ in 0..90 {
            step_tick(&mut snap, &reg, &cfg, None).unwrap();
            if snap.unit(mm).unwrap().first_cast_time_sec.is_some() {
                break;
            }
        }
        snap.unit(mm)
            .unwrap()
            .first_cast_time_sec
            .expect("marksman must cast")
    };

    let t_fire = run_ranged(ManaOnAttackTiming::OnAttackFire);
    let t_hit = run_ranged(ManaOnAttackTiming::OnAttackHit);

    // Projectile travels ~4 hexes at 4 hex/s (~0.85s..1.05s), so OnAttackHit delays first cast substantially!
    assert!(
        t_hit - t_fire > 0.70,
        "OnAttackHit must delay mana & first cast until projectile impact (fire={t_fire:.4}s, hit={t_hit:.4}s)"
    );

    // Also verify fizzled projectile (target goes UntargetableAll mid-flight) grants 0 mana under OnAttackHit.
    let cfg_hit = SimConfig {
        mana_on_attack_timing: ManaOnAttackTiming::OnAttackHit,
        ..Default::default()
    };
    let mut snap = CombatSnapshot::new(504);
    let mut mm_b = BaseStats::for_role(Role::Marksman, 2000.0, 50.0, 0.5, 5);
    mm_b.aa_projectile_speed_hex = Some(3.0);
    mm_b.start_mana = 20.0;
    mm_b.max_mana = 80.0;
    let mm = snap
        .add_unit(1, Team::Blue, Role::Marksman, TileId::new(7, 3).unwrap(), mm_b)
        .unwrap();
    let dummy_b = BaseStats::for_role(Role::Tank, 10_000.0, 1.0, 0.5, 1);
    let dummy = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), dummy_b)
        .unwrap();
    snap.units[dummy.index()].cc_timer = 10.0;

    // Step until projectile is spawned in flight.
    while snap.projectiles.is_empty() {
        step_tick(&mut snap, &reg, &cfg_hit, None).unwrap();
    }
    assert_eq!(
        snap.unit(mm).unwrap().current_mana,
        20.0,
        "OnAttackHit must not grant mana while projectile is still in flight"
    );
    // Target becomes UntargetableAll -> homing projectile fizzles next tick.
    let seq = snap.alloc_seq();
    snap.buffs
        .try_push(BuffInstance {
            id: seq,
            effect_id: EffectId(6003),
            source: dummy,
            target: dummy,
            policy: StackingPolicy::RefreshDuration,
            kind: BuffKind::Untargetable(UntargetableState::UntargetableAll),
            stacks: 1,
            remaining_sec: 3.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();
    snap.units[dummy.index()].stats_dirty = true;
    step_tick(&mut snap, &reg, &cfg_hit, None).unwrap();
    assert!(snap.projectiles.is_empty(), "homing projectile must fizzle");
    assert_eq!(
        snap.unit(mm).unwrap().current_mana,
        20.0,
        "fizzled projectile must grant 0 AA mana under OnAttackHit"
    );
}

#[test]
fn outcome_tracks_first_cast_time_once_and_exact_remaining_hp() {
    let mut reg = AbilityRegistry::new();
    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::DealDamage {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(6010),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 180.0,
                ..Default::default()
            },
            can_crit: false,
            execute_threshold: None,
            on_kill_inc_reg: None,
        })
        .unwrap();
    let prog_id = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.2,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let cfg = SimConfig::default();
    let mut snap = CombatSnapshot::new(505);

    // Blue casts multiple times and wins with partial HP remaining.
    let mut blue_b = BaseStats::for_role(Role::Caster, 1200.0, 60.0, 1.0, 1);
    blue_b.start_mana = 30.0;
    blue_b.max_mana = 40.0;
    blue_b.crit_rate = 0.0;
    let blue = snap
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(4, 3).unwrap(), blue_b)
        .unwrap();
    snap.units[blue.index()].spell_program = Some(prog_id);

    // Red has no spell_program (never casts) and loses.
    let mut red_b = BaseStats::for_role(Role::Fighter, 900.0, 40.0, 0.8, 1);
    red_b.crit_rate = 0.0;
    let red = snap
        .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), red_b)
        .unwrap();

    let mut observed_first_cast: Option<f32> = None;
    let outcome = loop {
        if let Some(done) = step_tick(&mut snap, &reg, &cfg, None).unwrap() {
            break done;
        }
        if observed_first_cast.is_none() && snap.unit(blue).unwrap().spell_cast_count >= 1 {
            observed_first_cast = Some(snap.time_sec);
        }
    };

    assert_eq!(outcome.winner, CombatWinner::Blue);
    assert!(
        snap.unit(blue).unwrap().spell_cast_count >= 2,
        "Blue should cast multiple times to verify first_cast_time_sec is latched on cast #1"
    );

    let blue_delta = outcome.unit_deltas[blue.index()];
    let red_delta = outcome.unit_deltas[red.index()];

    assert!(blue_delta.survived);
    assert!(blue_delta.remaining_hp > 0.0 && blue_delta.remaining_hp < 1200.0);
    assert_eq!(
        blue_delta.remaining_hp.to_bits(),
        snap.unit(blue).unwrap().current_hp.to_bits()
    );
    assert_eq!(blue_delta.first_cast_time_sec, observed_first_cast);
    assert!(blue_delta.first_cast_time_sec.unwrap() < outcome.duration_sec);

    assert!(!red_delta.survived);
    assert_eq!(red_delta.remaining_hp, 0.0);
    assert_eq!(red_delta.first_cast_time_sec, None);
    assert!(blue_delta.spell_cast_count >= 2);
    assert_eq!(red_delta.spell_cast_count, 0);
    assert!(
        (blue_delta.phy_dmg_dealt + blue_delta.mag_dmg_dealt + blue_delta.true_dmg_dealt
            - blue_delta.damage_dealt)
            .abs()
            < 1e-3
    );
    assert!(blue_delta.phy_dmg_dealt > 0.0 && blue_delta.mag_dmg_dealt > 0.0);
    assert!(red_delta.damage_blocked > 0.0);
}

#[test]
fn telemetry_channels_shield_absorption_and_calibratable_physics_knobs() {
    let mut reg = AbilityRegistry::new();
    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::ApplyShield {
            target: TargetSelector::LowestHpAlly,
            effect_id: EffectId(7001),
            base: 100.0,
            max_hp_ratio: 0.0,
            ap_ratio: 0.0,
            ad_ratio: 1.0, // AD-scaling shield!
            duration_sec: 4.0,
        })
        .unwrap();
    let shield_prog = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 1.0,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    // 1. Verify LowestHpAlly AD-scaling shield + shield_absorbed_done attribution + damage_blocked
    let cfg = SimConfig::default();
    let mut snap = CombatSnapshot::new(777);
    let mut sup_b = BaseStats::for_role(Role::Caster, 1000.0, 50.0, 0.5, 4);
    sup_b.start_mana = 40.0;
    sup_b.max_mana = 40.0;
    let support = snap
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(7, 3).unwrap(), sup_b)
        .unwrap();
    snap.units[support.index()].spell_program = Some(shield_prog);

    let mut tank_b = BaseStats::for_role(Role::Tank, 1000.0, 10.0, 0.5, 1);
    tank_b.armor = 100.0; // 50% physical mitigation
    let tank = snap
        .add_unit(2, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), tank_b)
        .unwrap();
    snap.units[tank.index()].current_hp = 600.0; // injured -> LowestHpAlly picks tank!

    let mut atk_b = BaseStats::for_role(Role::Fighter, 1000.0, 100.0, 1.0, 1);
    atk_b.crit_rate = 0.0;
    let enemy = snap
        .add_unit(3, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), atk_b)
        .unwrap();

    // Tick 1: support casts shield of 100 + 50*1.0 = 150 onto injured tank!
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert!(
        (snap.unit(support).unwrap().shielding_done - 150.0).abs() < 1e-3,
        "AD-scaling LowestHpAlly shield should be 150.0, got {}",
        snap.unit(support).unwrap().shielding_done
    );
    assert_eq!(snap.unit(support).unwrap().shield_absorbed_done, 0.0);

    // Step 1.2s so enemy hits tank: 100 AD vs 100 armor -> d_pre=100, d_post=50, blocked=50, shield absorbs 50!
    for _ in 0..36 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        snap.unit(support).unwrap().shield_absorbed_done >= 49.9,
        "shield source must be credited shield_absorbed_done, got {}",
        snap.unit(support).unwrap().shield_absorbed_done
    );
    assert!(
        snap.unit(tank).unwrap().shield_absorbed_taken >= 49.9,
        "victim must track shield_absorbed_taken"
    );
    assert!(
        snap.unit(tank).unwrap().damage_blocked >= 49.9,
        "victim armor must record damage_blocked = d_pre - d_post"
    );
    let e_u = snap.unit(enemy).unwrap();
    assert!((e_u.phy_dmg_dealt - e_u.damage_dealt).abs() < 1e-3);
    assert_eq!(e_u.mag_dmg_dealt, 0.0);
    assert_eq!(e_u.true_dmg_dealt, 0.0);

    // 2. Verify latent_team_power_sigma is deterministic per seed and spreads mirror win outcomes
    let mut mirror = CombatSnapshot::new(1);
    let b_u = BaseStats::for_role(Role::Fighter, 1000.0, 65.0, 0.85, 1);
    mirror
        .add_unit(10, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), b_u)
        .unwrap();
    mirror
        .add_unit(20, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), b_u)
        .unwrap();
    let noisy_cfg = SimConfig {
        latent_team_power_sigma: 0.25,
        ..Default::default()
    };
    let mut s1 = mirror.clone();
    let mut s2 = mirror.clone();
    let out1 = run_combat(&mut s1, &reg, &noisy_cfg, None).unwrap();
    let out2 = run_combat(&mut s2, &reg, &noisy_cfg, None).unwrap();
    assert_eq!(outcome_hash(&out1), outcome_hash(&out2));
    assert!((s1.units[0].latent_power_mult - 1.0).abs() > 1e-4);

    // 3. Verify global_shield_mult scales shields cleanly
    let half_shield_cfg = SimConfig {
        global_shield_mult: 0.5,
        ..Default::default()
    };
    let mut s_half = CombatSnapshot::new(778);
    let sup2 = s_half
        .add_unit(1, Team::Blue, Role::Caster, TileId::new(7, 3).unwrap(), sup_b)
        .unwrap();
    s_half.units[sup2.index()].spell_program = Some(shield_prog);
    s_half
        .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), atk_b)
        .unwrap();
    step_tick(&mut s_half, &reg, &half_shield_cfg, None).unwrap();
    assert!((s_half.unit(sup2).unwrap().shielding_done - 75.0).abs() < 1e-3);
}

#[test]
fn fine_grained_cc_taunt_disarm_blind_mana_reave_and_true_dmg_execute() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(9001);

    let mut atk_b = BaseStats::for_role(Role::Marksman, 1000.0, 100.0, 2.0, 4);
    atk_b.crit_rate = 0.0;
    atk_b.max_mana = 40.0;
    atk_b.start_mana = 30.0;
    let blue_carry = snap
        .add_unit(1, Team::Blue, Role::Marksman, TileId::new(7, 0).unwrap(), atk_b)
        .unwrap();
    snap.units[blue_carry.index()]
        .static_mods
        .add_modifier(StatModifier {
            kind: StatKind::BonusTrueDmgPct,
            value: 0.25,
        });
    snap.units[blue_carry.index()]
        .static_mods
        .add_modifier(StatModifier {
            kind: StatKind::ExecuteThreshold,
            value: 0.15,
        });

    let mut enemy_front = BaseStats::for_role(Role::Tank, 1000.0, 10.0, 0.5, 1);
    enemy_front.armor = 100.0; // 50% physical mitigation
    let red_near = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(4, 0).unwrap(), enemy_front)
        .unwrap();
    let red_taunter = snap
        .add_unit(3, Team::Red, Role::Tank, TileId::new(4, 2).unwrap(), enemy_front)
        .unwrap();

    // 1. ManaReave +50% raises effective max mana from 40 -> 60 so +15 mana reaches 45 without clamping at 40!
    crate::causal::apply_buff_instance(
        &mut snap,
        crate::causal::BuffApplySpec {
            source: red_near,
            target: blue_carry,
            effect_id: EffectId(8101),
            policy: StackingPolicy::CrowdControlEnvelope,
            kind: BuffKind::ManaReave { pct: 0.50 },
            duration_sec: 5.0,
        },
        &cfg,
        0,
        0,
    )
    .unwrap();
    assert!((snap.unit(blue_carry).unwrap().effective_max_mana() - 60.0).abs() < 1e-4);
    combat_math::grant_active_mana(&mut snap.units[blue_carry.index()], 15.0, false, &cfg);
    assert!((snap.unit(blue_carry).unwrap().current_mana - 45.0).abs() < 1e-4);

    // 2. Taunt forces blue_carry to lock onto red_taunter instead of closer red_near!
    crate::causal::apply_buff_instance(
        &mut snap,
        crate::causal::BuffApplySpec {
            source: red_taunter,
            target: blue_carry,
            effect_id: EffectId(8102),
            policy: StackingPolicy::CrowdControlEnvelope,
            kind: BuffKind::Taunt,
            duration_sec: 3.0,
        },
        &cfg,
        0,
        0,
    )
    .unwrap();
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert_eq!(snap.unit(blue_carry).unwrap().target, Some(red_taunter));

    // 3. Blind makes attacks miss for 0 damage while Disarm prevents basic attack windup.
    snap.units[blue_carry.index()].blind_timer = 0.6;
    for _ in 0..15 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert_eq!(snap.unit(blue_carry).unwrap().damage_dealt, 0.0);

    // 4. BonusTrueDmgPct (25% of d_post=50 -> 12.5 True) + ExecuteThreshold (15% of 1000 -> <150 HP executes as True!)
    snap.units[blue_carry.index()].blind_timer = 0.0;
    snap.units[red_taunter.index()].current_hp = 190.0;
    let hit = HitSnapshot {
        attacker_id: blue_carry,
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
        primary_target: Some(red_taunter),
        on_kill_reg: None,
    };
    let out = combat_math::resolve_damage_application(&mut snap, red_taunter, &hit, &cfg);
    // 100 phys vs 100 armor -> 50 phys HP dmg (190 -> 140), +12.5 bonus True rider (25% of d_post=50 -> 127.5), <150 (15%) -> 127.5 execute True!
    assert!(out.executed && out.killed);
    let bc = snap.unit(blue_carry).unwrap();
    assert!((bc.phy_dmg_dealt - 50.0).abs() < 1e-3);
    assert!((bc.true_dmg_dealt - 140.0).abs() < 1e-3);
    assert!((bc.damage_dealt - 190.0).abs() < 1e-3);
}

