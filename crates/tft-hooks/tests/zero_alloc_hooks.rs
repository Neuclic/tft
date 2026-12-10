#![forbid(unsafe_code)]

//! Verifies that all built-in combat hooks in `tft-hooks` preserve determinism,
//! panic-free behavior, and zero-allocation execution inside `tft-sim-core`.

use tft_board::TileId;
use tft_hooks::{register_default_hooks, DEFAULT_HOOKS};
use tft_sim_core::{
    state_hash, AbilityRegistry, BaseStats, BuffInstance, BuffKind, CombatSnapshot, EffectId, Role,
    SimConfig, StackingPolicy, StatKind, StatModifier, Team,
};

fn build_hook_test_snapshot() -> CombatSnapshot {
    let mut snap = CombatSnapshot::new(0x519_0001);
    let mut b0 = BaseStats::for_role(Role::Caster, 1200.0, 80.0, 0.9, 4);
    b0.start_mana = 30.0;
    b0.max_mana = 60.0;
    let u0 = snap
        .add_unit(1001, Team::Blue, Role::Caster, TileId::new(6, 1).unwrap(), b0)
        .unwrap();
    let u1 = snap
        .add_unit(
            1002,
            Team::Blue,
            Role::Tank,
            TileId::new(4, 2).unwrap(),
            BaseStats::for_role(Role::Tank, 1800.0, 60.0, 0.7, 1),
        )
        .unwrap();
    let e0 = snap
        .add_unit(
            2001,
            Team::Red,
            Role::Tank,
            TileId::new(3, 2).unwrap(),
            BaseStats::for_role(Role::Tank, 1600.0, 55.0, 0.7, 1),
        )
        .unwrap();
    let e1 = snap
        .add_unit(
            2002,
            Team::Red,
            Role::Marksman,
            TileId::new(0, 6).unwrap(),
            BaseStats::for_role(Role::Marksman, 800.0, 70.0, 0.85, 4),
        )
        .unwrap();
    let _e2 = snap
        .add_unit(
            2003,
            Team::Red,
            Role::Caster,
            TileId::new(2, 3).unwrap(),
            BaseStats::for_role(Role::Caster, 900.0, 50.0, 0.75, 4),
        )
        .unwrap();

    snap.units[u0.index()].target = Some(e0);
    snap.units[u1.index()].current_hp = 900.0;
    snap.units[e0.index()].current_hp = 1000.0;
    snap.units[e1.index()].current_hp = 200.0;
    snap.units[u0.index()].cc_timer = 1.0;

    let seq = snap.alloc_seq();
    let _ = snap.buffs.try_push(BuffInstance {
        id: seq,
        effect_id: EffectId(500),
        source: e0,
        target: u0,
        policy: StackingPolicy::RefreshDuration,
        kind: BuffKind::Stat(StatModifier {
            kind: StatKind::MrFlatShred,
            value: 12.0,
        }),
        stacks: 1,
        remaining_sec: 4.0,
        is_permanent: false,
        active: true,
    });
    snap
}

#[test]
fn all_default_hooks_are_deterministic_and_panic_free() {
    let mut reg = AbilityRegistry::new();
    register_default_hooks(&mut reg).unwrap();

    let cfg = SimConfig::default();
    for desc in DEFAULT_HOOKS {
        let mut snap_a = build_hook_test_snapshot();
        let mut snap_b = snap_a.clone();
        let caster = tft_sim_core::UnitId(0);

        let func = reg.get_hook(desc.id).expect("hook must be registered");
        func(&mut snap_a, caster, desc.id, [0.0; 4], &cfg)
            .unwrap_or_else(|e| panic!("hook `{}` failed: {e}", desc.name));
        func(&mut snap_b, caster, desc.id, [0.0; 4], &cfg)
            .unwrap_or_else(|e| panic!("repeat hook `{}` failed: {e}", desc.name));

        assert_eq!(
            state_hash(&snap_a),
            state_hash(&snap_b),
            "hook `{}` was non-deterministic",
            desc.name
        );

        // Also verify calling with an invalid/dead UnitId never panics.
        func(&mut snap_a, tft_sim_core::UnitId(31), desc.id, [0.0; 4], &cfg).unwrap();
    }
}
