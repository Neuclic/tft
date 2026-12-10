use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use tft_board::TileId;
use tft_sim_core::state::{AbilityRegistry, BaseStats, CombatSnapshot};
use tft_sim_core::*;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_range(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_exclusive - lo)
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        lo + (hi - lo) * u
    }
}

fn build_stress_registry() -> AbilityRegistry {
    let mut reg = AbilityRegistry::new();

    // Prog 0: Homing AoE magic projectile + self shield
    let mut s0 = FixedVec::new();
    s0.try_push(AbilityStep::Wait { duration_sec: 0.25 }).unwrap();
    s0.try_push(AbilityStep::ApplyShield {
        target: TargetSelector::SelfUnit,
        effect_id: EffectId(10),
        base: 180.0,
        max_hp_ratio: 0.12,
        ap_ratio: 40.0,
        ad_ratio: 0.0,
        duration_sec: 3.0,
    })
    .unwrap();
    s0.try_push(AbilityStep::SpawnProjectile {
        target: TargetSelector::CurrentTarget,
        effect_id: EffectId(11),
        damage_type: DamageType::Magic,
        source_tag: DamageSourceTag::Spell,
        formula: DamageFormula {
            flat: 160.0,
            ad_ratio: 0.0,
            ap_ratio: 90.0,
            target_max_hp_ratio: 0.0,
            caster_max_hp_ratio: 0.0,
            ..Default::default()
        },
        speed_hex_per_sec: 10.0,
        homing: true,
        can_crit: true,
        execute_threshold: Some(0.10),
        aoe_radius_hex: Some(1.2),
        on_kill_inc_reg: None,
    })
    .unwrap();
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(0),
        mana_lock_sec: 0.9,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: true,
        steps: s0,
    })
    .unwrap();

    // Prog 1: Dash behind target + 2-hit physical strike loop
    let mut s1 = FixedVec::new();
    s1.try_push(AbilityStep::SetNumReg { reg: 0, value: 0.0 }).unwrap();
    s1.try_push(AbilityStep::DashBehindTarget {
        target: TargetSelector::CurrentTarget,
        speed_hex_per_sec: 16.0,
        pass_effect_id: EffectId(20),
        pass_damage_type: DamageType::Physical,
        pass_formula: DamageFormula {
            flat: 60.0,
            ad_ratio: 0.8,
            ..Default::default()
        },
        on_kill_inc_reg: Some(0),
    })
    .unwrap();
    s1.try_push(AbilityStep::SelectTarget {
        selector: TargetSelector::NearestEnemy,
        save_unit_reg: 0,
    })
    .unwrap();
    s1.try_push(AbilityStep::DealDamage {
        target: TargetSelector::UnitReg(0),
        effect_id: EffectId(21),
        damage_type: DamageType::Physical,
        source_tag: DamageSourceTag::Spell,
        formula: DamageFormula {
            flat: 40.0,
            ad_ratio: 1.4,
            ..Default::default()
        },
        can_crit: true,
        execute_threshold: None,
        on_kill_inc_reg: Some(0),
    })
    .unwrap();
    s1.try_push(AbilityStep::Wait { duration_sec: 0.15 }).unwrap();
    s1.try_push(AbilityStep::JumpBack {
        target_pc: 2,
        counter_idx: 0,
        max_iters: 2,
    })
    .unwrap();
    s1.try_push(AbilityStep::GrantManaFromReg {
        target: TargetSelector::SelfUnit,
        reg: 0,
        mana_per_count: 15.0,
        apply_mana_amp: true,
    })
    .unwrap();
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(1),
        mana_lock_sec: 1.0,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::Continue,
        can_spell_crit: false,
        steps: s1,
    })
    .unwrap();

    // Prog 2: Ground persistent damage zone + shred
    let mut s2 = FixedVec::new();
    s2.try_push(AbilityStep::ApplyBuff {
        target: TargetSelector::CurrentTarget,
        effect_id: EffectId(30),
        policy: StackingPolicy::ExclusiveStrongestActive { group: 1 },
        kind: BuffKind::Stat(StatModifier {
            kind: StatKind::MrPctShred,
            value: 0.30,
        }),
        duration_sec: 3.0,
    })
    .unwrap();
    s2.try_push(AbilityStep::SpawnZone {
        target: TargetSelector::CurrentTarget,
        effect_id: EffectId(31),
        radius_hex: 1.4,
        duration_sec: 1.6,
        tick_interval_sec: 0.5,
        damage_type: DamageType::Magic,
        formula: DamageFormula {
            flat: 75.0,
            ap_ratio: 35.0,
            ..Default::default()
        },
        can_crit: false,
        is_friendly: false,
    })
    .unwrap();
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(2),
        mana_lock_sec: 1.1,
        lock_move: false,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::PauseWindup,
        can_spell_crit: false,
        steps: s2,
    })
    .unwrap();

    // Prog 3: Tank self-heal + CC stun on current target
    let mut s3 = FixedVec::new();
    s3.try_push(AbilityStep::Wait { duration_sec: 0.2 }).unwrap();
    s3.try_push(AbilityStep::ApplyHeal {
        target: TargetSelector::SelfUnit,
        base: 140.0,
        max_hp_ratio: 0.10,
        ap_ratio: 20.0,
        ad_ratio: 0.0,
    })
    .unwrap();
    s3.try_push(AbilityStep::ApplyBuff {
        target: TargetSelector::CurrentTarget,
        effect_id: EffectId(40),
        policy: StackingPolicy::CrowdControlEnvelope,
        kind: BuffKind::CrowdControl,
        duration_sec: 0.9,
    })
    .unwrap();
    reg.register_program(AbilityProgram {
        id: AbilityProgramId(3),
        mana_lock_sec: 1.2,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicy::AbortChannel,
        can_spell_crit: false,
        steps: s3,
    })
    .unwrap();

    reg
}

fn build_randomized_combat(seed: u64, force_overtime_bias: bool) -> CombatSnapshot {
    let mut rng = SplitMix64(seed ^ 0x517C_C1B7_2722_0A95);
    let mut snap = CombatSnapshot::new(seed);

    let roles = [
        Role::Tank,
        Role::Fighter,
        Role::Assassin,
        Role::Marksman,
        Role::Caster,
        Role::Specialist,
    ];

    let mut used_tiles = 0u64;
    let mut uid_counter = 1u64;

    for team in [Team::Blue, Team::Red] {
        let count = rng.next_range(2, 6);
        for _ in 0..count {
            let role = roles[rng.next_range(0, roles.len())];
            let range = match role {
                Role::Tank | Role::Fighter | Role::Assassin => 1,
                Role::Specialist => rng.next_range(1, 4) as u8,
                Role::Marksman | Role::Caster => rng.next_range(3, 6) as u8,
            };

            let (r_lo, r_hi) = match (team, range) {
                (Team::Blue, 1) => (4, 6),
                (Team::Blue, _) => (5, 8),
                (Team::Red, 1) => (2, 4),
                (Team::Red, _) => (0, 3),
            };

            let mut tile = None;
            for _ in 0..32 {
                let r = rng.next_range(r_lo, r_hi) as u8;
                let c = rng.next_range(0, 7) as u8;
                let cand = TileId::new(r, c).unwrap();
                if (used_tiles & cand.bit()) == 0 {
                    used_tiles |= cand.bit();
                    tile = Some(cand);
                    break;
                }
            }
            let Some(t) = tile else { continue };

            let hp = if force_overtime_bias {
                rng.next_f32(8000.0, 14000.0)
            } else {
                rng.next_f32(750.0, 2200.0)
            };
            let ad = if force_overtime_bias {
                rng.next_f32(20.0, 45.0)
            } else {
                rng.next_f32(55.0, 130.0)
            };
            let aspd = rng.next_f32(0.65, 1.35);
            let mut base = BaseStats::for_role(role, hp, ad, aspd, range);
            base.armor = rng.next_f32(20.0, 75.0);
            base.mr = rng.next_f32(20.0, 75.0);
            base.start_mana = rng.next_f32(0.0, 40.0);
            base.max_mana = rng.next_f32(50.0, 100.0);
            base.crit_rate = rng.next_f32(0.15, 0.65);
            base.heal_shield_power = if rng.next_u64().is_multiple_of(5) { 0.20 } else { 0.0 };

            let uid = snap.add_unit(uid_counter, team, role, t, base).unwrap();
            uid_counter += 1;

            let prog_idx = match role {
                Role::Caster => 2,
                Role::Assassin => 1,
                Role::Tank => 3,
                _ => (rng.next_u64() % 4) as u16,
            };
            snap.units[uid.index()].spell_program = Some(AbilityProgramId(prog_idx));

            // Optional item-like triggers & interceptors
            match rng.next_u64() % 5 {
                0 => {
                    // Bloodthirster-like 50% threshold shield + omnivamp
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(1),
                        effect_id: EffectId(501),
                        event: TriggerEventKind::OnHpBelowRatio(0.50),
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyShield {
                            target: TriggerTarget::SelfUnit,
                            effect_id: EffectId(501),
                            base: 0.0,
                            max_hp_ratio: 0.25,
                            ap_ratio: 0.0,
                            duration_sec: 5.0,
                        },
                    });
                }
                1 => {
                    // Edge of Night at <40% HP
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(2),
                        effect_id: EffectId(502),
                        event: TriggerEventKind::OnHpBelowRatio(0.40),
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ClearAggroOnSelf,
                    });
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(3),
                        effect_id: EffectId(503),
                        event: TriggerEventKind::OnHpBelowRatio(0.40),
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyBuff {
                            target: TriggerTarget::SelfUnit,
                            effect_id: EffectId(503),
                            policy: StackingPolicy::RefreshDuration,
                            kind: BuffKind::Untargetable(UntargetableState::UntargetableAll),
                            duration_sec: 1.0,
                        },
                    });
                }
                2 => {
                    // Guinsoo-like stacking AS on basic attack hit (with 0.1s ICD)
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(4),
                        effect_id: EffectId(504),
                        event: TriggerEventKind::OnBasicAttackHit,
                        icd_sec: 0.1,
                        icd_periodic_only: false,
                        max_fires: 0,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyBuff {
                            target: TriggerTarget::SelfUnit,
                            effect_id: EffectId(504),
                            policy: StackingPolicy::StackCount {
                                max: 20,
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
                3 => {
                    // Death's Defiance interceptor + Shojin mana on attack
                    let _ = snap.units[uid.index()].interceptors.try_push(PreShieldInterceptor {
                        id: EffectId(505),
                        kind: PreShieldInterceptorKind::DeathsDefiance {
                            ratio: 0.50,
                            bleed_duration_sec: 4.0,
                        },
                    });
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(5),
                        effect_id: EffectId(506),
                        event: TriggerEventKind::OnBasicAttackHit,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 0,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::GrantMana {
                            target: TriggerTarget::SelfUnit,
                            amount: 10.0,
                            apply_mana_amp: true,
                        },
                    });
                }
                _ => {
                    // Sunfire-like burn on combat start against nearest enemy
                    let _ = snap.units[uid.index()].triggers.try_push(TriggerDef {
                        id: TriggerId(6),
                        effect_id: EffectId(507),
                        event: TriggerEventKind::OnCombatStart,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 1,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::ApplyBuff {
                            target: TriggerTarget::NearestEnemy,
                            effect_id: EffectId(507),
                            policy: StackingPolicy::RefreshDuration,
                            kind: BuffKind::Burn { dps_pct_max_hp: 0.01 },
                            duration_sec: 6.0,
                        },
                    });
                }
            }
        }
    }

    snap
}

#[test]
fn cross_thread_determinism_bit_exact() {
    let reg = build_stress_registry();
    let cfg = SimConfig::default();

    let seeds: Vec<u64> = (1..=32).map(|i| i * 0x9E37_79B9).collect();
    let threads = thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 8);

    let baseline: Vec<(u64, u64)> = seeds
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let mut snap = build_randomized_combat(s, i % 8 == 0);
            let out = run_combat(&mut snap, &reg, &cfg, None).unwrap();
            (state_hash(&snap), outcome_hash(&out))
        })
        .collect();

    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                for (i, &s) in seeds.iter().enumerate() {
                    let mut snap = build_randomized_combat(s, i % 8 == 0);
                    let out = run_combat(&mut snap, &reg, &cfg, None).unwrap();
                    assert_eq!(state_hash(&snap), baseline[i].0);
                    assert_eq!(outcome_hash(&out), baseline[i].1);
                }
            });
        }
    });
}

#[test]
fn stress_100k_randomized_combats_zero_budget_exceeded_zero_panics() {
    const TOTAL_COMBATS: usize = 100_000;
    let reg = build_stress_registry();
    let cfg = SimConfig::default();
    let threads = thread::available_parallelism().map_or(4, |n| n.get()).max(1);

    let completed = AtomicUsize::new(0);
    let blue_wins = AtomicUsize::new(0);
    let red_wins = AtomicUsize::new(0);
    let draws = AtomicUsize::new(0);
    let overtime_hits = AtomicUsize::new(0);

    thread::scope(|scope| {
        for t_idx in 0..threads {
            let reg_ref = &reg;
            let cfg_ref = &cfg;
            let completed_ref = &completed;
            let blue_ref = &blue_wins;
            let red_ref = &red_wins;
            let draw_ref = &draws;
            let ot_ref = &overtime_hits;

            scope.spawn(move || {
                let mut local_done = 0usize;
                let mut local_blue = 0usize;
                let mut local_red = 0usize;
                let mut local_draw = 0usize;
                let mut local_ot = 0usize;

                let mut i = t_idx;
                while i < TOTAL_COMBATS {
                    let seed = (i as u64).wrapping_add(1).wrapping_mul(0xD1B5_4A32_D192_ED03);
                    let ot_bias = i.is_multiple_of(50);
                    let mut snap = build_randomized_combat(seed, ot_bias);
                    let out = run_combat(&mut snap, reg_ref, cfg_ref, None)
                        .unwrap_or_else(|e| panic!("combat {i} (seed={seed}) failed: {e}"));

                    match out.winner {
                        CombatWinner::Blue => local_blue += 1,
                        CombatWinner::Red => local_red += 1,
                        CombatWinner::Draw => local_draw += 1,
                    }
                    if out.duration_sec >= cfg_ref.overtime_start_sec {
                        local_ot += 1;
                    }
                    local_done += 1;
                    i += threads;
                }

                completed_ref.fetch_add(local_done, Ordering::Relaxed);
                blue_ref.fetch_add(local_blue, Ordering::Relaxed);
                red_ref.fetch_add(local_red, Ordering::Relaxed);
                draw_ref.fetch_add(local_draw, Ordering::Relaxed);
                ot_ref.fetch_add(local_ot, Ordering::Relaxed);
            });
        }
    });

    assert_eq!(completed.load(Ordering::Relaxed), TOTAL_COMBATS);
    let b = blue_wins.load(Ordering::Relaxed);
    let r = red_wins.load(Ordering::Relaxed);
    let d = draws.load(Ordering::Relaxed);
    let ot = overtime_hits.load(Ordering::Relaxed);
    assert_eq!(b + r + d, TOTAL_COMBATS);
    assert!(b > 0 && r > 0, "expected both sides to win across 100k matches");
    assert!(ot > 0, "expected overtime matches across 100k stress suite");
}
