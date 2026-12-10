use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use tft_board::TileId;
use tft_sim_core::state::{AbilityExecution, DashState, HitSnapshot, IcdEntry, Projectile, Zone};
use tft_sim_core::*;

struct CountingSystemAllocator;

thread_local! {
    static TRACK_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc(size: usize) {
    let _ = TRACK_ENABLED.try_with(|enabled| {
        if enabled.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + size));
        }
    });
}

unsafe impl GlobalAlloc for CountingSystemAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static GLOBAL: CountingSystemAllocator = CountingSystemAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    // Warm up TLS slots before enabling tracking.
    TRACK_ENABLED.with(|e| e.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ENABLED.with(|e| e.set(true));
    let result = f();
    TRACK_ENABLED.with(|e| e.set(false));

    let count = ALLOC_COUNT.with(|c| c.get());
    let bytes = ALLOC_BYTES.with(|b| b.get());
    (result, count, bytes)
}

fn build_populated_snapshot_and_registry() -> (CombatSnapshot, AbilityRegistry) {
    let mut reg = AbilityRegistry::new();
    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::SpawnProjectile {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(101),
            damage_type: DamageType::Magic,
            source_tag: DamageSourceTag::Spell,
            formula: DamageFormula {
                flat: 120.0,
                ad_ratio: 0.0,
                ap_ratio: 80.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            speed_hex_per_sec: 10.0,
            homing: true,
            can_crit: false,
            execute_threshold: None,
            aoe_radius_hex: None,
            on_kill_inc_reg: None,
        })
        .unwrap();
    steps
        .try_push(AbilityStep::SpawnZone {
            target: TargetSelector::CurrentTarget,
            effect_id: EffectId(102),
            radius_hex: 1.5,
            duration_sec: 1.5,
            tick_interval_sec: 0.5,
            damage_type: DamageType::Magic,
            formula: DamageFormula {
                flat: 40.0,
                ad_ratio: 0.0,
                ap_ratio: 20.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            can_crit: false,
            is_friendly: false,
        })
        .unwrap();
    let prog_id = reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.8,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps,
        })
        .unwrap();

    let mut snap = CombatSnapshot::new(0xA110_C000);

    let mut caster_base = BaseStats::for_role(Role::Caster, 950.0, 55.0, 0.9, 4);
    caster_base.start_mana = 40.0;
    caster_base.max_mana = 60.0;
    let blue_caster = snap
        .add_unit(
            10,
            Team::Blue,
            Role::Caster,
            TileId::new(6, 2).unwrap(),
            caster_base,
        )
        .unwrap();
    snap.units[blue_caster.index()].spell_program = Some(prog_id);
    snap.units[blue_caster.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(1),
            effect_id: EffectId(201),
            event: TriggerEventKind::OnBasicAttackHit,
            icd_sec: 0.25,
            icd_periodic_only: false,
            max_fires: 0,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::GrantMana {
                target: TriggerTarget::SelfUnit,
                amount: 10.0,
                apply_mana_amp: true,
            },
        })
        .unwrap();

    let mut tank_base = BaseStats::for_role(Role::Tank, 1400.0, 50.0, 0.7, 1);
    tank_base.armor = 45.0;
    let blue_tank = snap
        .add_unit(
            11,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 3).unwrap(),
            tank_base,
        )
        .unwrap();
    snap.units[blue_tank.index()]
        .interceptors
        .try_push(PreShieldInterceptor {
            id: EffectId(301),
            kind: PreShieldInterceptorKind::DeathsDefiance {
                ratio: 0.50,
                bleed_duration_sec: 4.0,
            },
        })
        .unwrap();

    let red_fighter_base = BaseStats::for_role(Role::Fighter, 1100.0, 80.0, 0.85, 1);
    let red_fighter = snap
        .add_unit(
            20,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            red_fighter_base,
        )
        .unwrap();

    let red_marksman_base = BaseStats::for_role(Role::Marksman, 850.0, 75.0, 0.95, 4);
    let red_marksman = snap
        .add_unit(
            21,
            Team::Red,
            Role::Marksman,
            TileId::new(0, 4).unwrap(),
            red_marksman_base,
        )
        .unwrap();

    // Populate projectiles, zones, buffs, executions, icd_table, economy_events, quest_counters
    let seq1 = snap.alloc_seq();
    snap.projectiles
        .try_push(Projectile {
            id: seq1,
            target: Some(red_fighter),
            target_pos_xy: TileId::new(3, 3).unwrap().center_xy(),
            pos_xy: TileId::new(5, 2).unwrap().center_xy(),
            speed_hex_per_sec: 12.0,
            homing: true,
            aoe_radius_hex: None,
            hit: HitSnapshot {
                attacker_id: blue_caster,
                attacker_team: Team::Blue,
                effect_id: EffectId(1),
                damage_type: DamageType::Physical,
                source_tag: DamageSourceTag::BasicAttack,
                raw_base_damage: 55.0,
                can_crit: true,
                is_crit: false,
                crit_mult: 1.4,
                dmg_amp: 0.0,
                attacker_weakness: 0.0,
                armor_ignore: 0.0,
                mr_ignore: 0.0,
                omnivamp: 0.0,
                execute_threshold: None,
                bypass_shields: false,
                skip_vuln: false,
                primary_target: Some(red_fighter),
                on_kill_reg: None,
            },
        })
        .unwrap();

    let seq2 = snap.alloc_seq();
    snap.zones
        .try_push(Zone {
            id: seq2,
            source: blue_caster,
            team: Team::Blue,
            center_xy: TileId::new(3, 3).unwrap().center_xy(),
            radius_hex: 1.5,
            remaining_sec: 2.0,
            tick_interval_sec: 0.5,
            tick_accum: 0.0,
            effect_id: EffectId(2),
            damage_type: DamageType::Magic,
            formula: DamageFormula {
                flat: 30.0,
                ad_ratio: 0.0,
                ap_ratio: 10.0,
                target_max_hp_ratio: 0.0,
                caster_max_hp_ratio: 0.0,
                ..Default::default()
            },
            can_crit: false,
            is_friendly: false,
            follow_source: false,
            snapshot_ad: 55.0,
            snapshot_ap: 100.0,
            snapshot_max_hp: 950.0,
            snapshot_dmg_amp: 0.0,
            snapshot_weakness: 0.0,
            snapshot_armor_ignore: 0.0,
            snapshot_mr_ignore: 0.0,
            snapshot_crit_rate: 0.25,
            snapshot_crit_mult: 1.4,
            snapshot_omnivamp: 0.0,
        })
        .unwrap();

    let seq3 = snap.alloc_seq();
    snap.buffs
        .try_push(BuffInstance {
            id: seq3,
            effect_id: EffectId(3),
            source: blue_tank,
            target: blue_tank,
            policy: StackingPolicy::IndependentShieldQueue,
            kind: BuffKind::Shield { amount: 250.0 },
            stacks: 1,
            remaining_sec: 3.0,
            is_permanent: false,
            active: true,
        })
        .unwrap();
    let seq4 = snap.alloc_seq();
    snap.buffs
        .try_push(BuffInstance {
            id: seq4,
            effect_id: EffectId(4),
            source: blue_caster,
            target: red_marksman,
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

    snap.executions
        .try_push(AbilityExecution {
            program_id: prog_id,
            caster: blue_caster,
            pc: 0,
            wait_timer: 0.2,
            lock_move: false,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            loop_counters: [0, 0],
            unit_regs: [Some(red_fighter), None, None, None],
            num_regs: [0.0; 4],
            dash_state: Some(DashState {
                from_xy: TileId::new(6, 2).unwrap().center_xy(),
                to_tile: TileId::new(5, 2).unwrap(),
                to_xy: TileId::new(5, 2).unwrap().center_xy(),
                progress: 0.25,
                switched_hitbox: false,
                speed_hex_per_sec: 8.0,
                hit_mask: 0,
                pass_effect_id: EffectId(5),
                pass_damage_type: DamageType::Magic,
                pass_formula: DamageFormula::default(),
                on_kill_inc_reg: None,
            }),
        })
        .unwrap();

    snap.icd_table
        .try_push(IcdEntry {
            effect_id: EffectId(201),
            caster: blue_caster,
            target: red_fighter,
            remaining_sec: 0.5,
            periodic_only: false,
        })
        .unwrap();

    snap.economy_events
        .try_push(CombatLootEvent {
            team: Team::Blue,
            source_unit: blue_caster,
            kind_code: 1,
            amount: 2,
        })
        .unwrap();
    snap.quest_counters
        .try_push(UnlockQuestDelta {
            team: Team::Blue,
            quest_id: 7,
            delta: 1,
        })
        .unwrap();

    (snap, reg)
}

#[test]
fn counting_allocator_detects_heap_allocations() {
    let (boxed, count, bytes) = measure_allocs(|| black_box(Box::new([1u64; 16])));
    assert!(count >= 1, "expected counting allocator to observe Box::new");
    assert!(bytes >= 128);
    drop(boxed);
}

#[test]
fn snapshot_clone_and_full_combat_are_zero_heap_alloc() {
    let (mut snap, reg) = build_populated_snapshot_and_registry();
    let cfg = SimConfig {
        trace_mode: false,
        ..Default::default()
    };

    assert!(!snap.units.is_empty());
    assert!(!snap.projectiles.is_empty());
    assert!(!snap.zones.is_empty());
    assert!(!snap.buffs.is_empty());
    assert!(!snap.executions.is_empty());
    assert!(!snap.icd_table.is_empty());

    // 1. Populated CombatSnapshot::clone() performs 0 heap allocations
    let (cloned, clone_count, clone_bytes) = measure_allocs(|| black_box(snap.clone()));
    assert_eq!(clone_count, 0, "CombatSnapshot::clone() performed {clone_count} heap allocs");
    assert_eq!(clone_bytes, 0, "CombatSnapshot::clone() allocated {clone_bytes} bytes");
    assert_eq!(state_hash(&snap), state_hash(&cloned));

    // 2. Full multi-tick run_combat with trace_mode = false performs 0 heap allocations
    let (res, combat_count, combat_bytes) =
        measure_allocs(|| run_combat(&mut snap, &reg, &cfg, None));
    let outcome = res.expect("populated combat should finish cleanly");
    assert!(snap.tick > 1, "combat must span multiple ticks");
    assert_eq!(
        combat_count, 0,
        "run_combat with trace_mode=false performed {combat_count} heap allocs"
    );
    assert_eq!(
        combat_bytes, 0,
        "run_combat with trace_mode=false allocated {combat_bytes} bytes"
    );
    assert!(outcome.duration_sec > 0.0);
}
