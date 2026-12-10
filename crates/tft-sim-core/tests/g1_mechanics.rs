use tft_board::{TileId, HEX_DIST, NEIGHBOR_MASK};
use tft_sim_core::state::{AbilityRegistry, BaseStats, CombatSnapshot};
use tft_sim_core::*;

fn base_unit(role: Role, hp: f32, ad: f32, aspd: f32, range: u8) -> BaseStats {
    let mut b = BaseStats::for_role(role, hp, ad, aspd, range);
    b.crit_rate = 0.0;
    b.armor = 0.0;
    b.mr = 0.0;
    b
}

/// Minimal strict JSON parser to validate `CombatTrace::to_json_string()` without external crates.
fn validate_json(input: &str) -> Result<(), String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;

    fn skip_ws(b: &[u8], p: &mut usize) {
        while *p < b.len() && b[*p].is_ascii_whitespace() {
            *p += 1;
        }
    }

    fn parse_str(b: &[u8], p: &mut usize) -> Result<(), String> {
        if *p >= b.len() || b[*p] != b'"' {
            return Err(format!("expected string at {p}"));
        }
        *p += 1;
        while *p < b.len() {
            match b[*p] {
                b'"' => {
                    *p += 1;
                    return Ok(());
                }
                b'\\' => {
                    *p += 2;
                }
                0..=0x1F => return Err(format!("control char in string at {p}")),
                _ => *p += 1,
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_num(b: &[u8], p: &mut usize) -> Result<(), String> {
        let start = *p;
        if *p < b.len() && b[*p] == b'-' {
            *p += 1;
        }
        let mut digits = 0;
        while *p < b.len() && b[*p].is_ascii_digit() {
            *p += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err(format!("invalid number at {start}"));
        }
        if *p < b.len() && b[*p] == b'.' {
            *p += 1;
            let mut frac = 0;
            while *p < b.len() && b[*p].is_ascii_digit() {
                *p += 1;
                frac += 1;
            }
            if frac == 0 {
                return Err(format!("invalid fraction at {start}"));
            }
        }
        Ok(())
    }

    fn parse_val(b: &[u8], p: &mut usize) -> Result<(), String> {
        skip_ws(b, p);
        if *p >= b.len() {
            return Err("unexpected EOF".to_string());
        }
        match b[*p] {
            b'"' => parse_str(b, p),
            b'{' => {
                *p += 1;
                skip_ws(b, p);
                if *p < b.len() && b[*p] == b'}' {
                    *p += 1;
                    return Ok(());
                }
                loop {
                    skip_ws(b, p);
                    parse_str(b, p)?;
                    skip_ws(b, p);
                    if *p >= b.len() || b[*p] != b':' {
                        return Err(format!("expected ':' at {p}"));
                    }
                    *p += 1;
                    parse_val(b, p)?;
                    skip_ws(b, p);
                    if *p < b.len() && b[*p] == b',' {
                        *p += 1;
                    } else if *p < b.len() && b[*p] == b'}' {
                        *p += 1;
                        return Ok(());
                    } else {
                        return Err(format!("expected ',' or '}}' at {p}"));
                    }
                }
            }
            b'[' => {
                *p += 1;
                skip_ws(b, p);
                if *p < b.len() && b[*p] == b']' {
                    *p += 1;
                    return Ok(());
                }
                loop {
                    parse_val(b, p)?;
                    skip_ws(b, p);
                    if *p < b.len() && b[*p] == b',' {
                        *p += 1;
                    } else if *p < b.len() && b[*p] == b']' {
                        *p += 1;
                        return Ok(());
                    } else {
                        return Err(format!("expected ',' or ']' at {p}"));
                    }
                }
            }
            b't' if b[*p..].starts_with(b"true") => {
                *p += 4;
                Ok(())
            }
            b'f' if b[*p..].starts_with(b"false") => {
                *p += 5;
                Ok(())
            }
            b'n' if b[*p..].starts_with(b"null") => {
                *p += 4;
                Ok(())
            }
            b'-' | b'0'..=b'9' => parse_num(b, p),
            c => Err(format!("unexpected byte {c} at {p}")),
        }
    }

    parse_val(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing bytes at {pos}"));
    }
    Ok(())
}

#[test]
fn same_tick_mutual_kill_produces_draw() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Melee mirror mutual kill
    let mut melee_snap = CombatSnapshot::new(101);
    let b = base_unit(Role::Fighter, 100.0, 150.0, 1.0, 1);
    melee_snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), b)
        .unwrap();
    melee_snap
        .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), b)
        .unwrap();

    let melee_out = run_combat(&mut melee_snap, &reg, &cfg, None).unwrap();
    assert_eq!(melee_out.winner, CombatWinner::Draw);
    assert_eq!(melee_out.surviving_non_summon_count, [0, 0]);

    // Ranged mirror mutual kill
    let mut ranged_snap = CombatSnapshot::new(102);
    let mut r_base = base_unit(Role::Marksman, 100.0, 150.0, 1.0, 4);
    r_base.aa_projectile_speed_hex = Some(10.0);
    ranged_snap
        .add_unit(
            1,
            Team::Blue,
            Role::Marksman,
            TileId::new(5, 3).unwrap(),
            r_base,
        )
        .unwrap();
    ranged_snap
        .add_unit(
            2,
            Team::Red,
            Role::Marksman,
            TileId::new(2, 3).unwrap(),
            r_base,
        )
        .unwrap();

    let ranged_out = run_combat(&mut ranged_snap, &reg, &cfg, None).unwrap();
    assert_eq!(ranged_out.winner, CombatWinner::Draw);
    assert_eq!(ranged_out.surviving_non_summon_count, [0, 0]);
}

#[test]
fn causal_chain_depth_within_budget_succeeds_and_over_budget_errors() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // Helper: build a chain across `chain_units` units where unit[0] attacks unit[1] (depth 0),
    // unit[1] OnDamageTaken -> DealDamage unit[2] (depth 2), ..., up to depth = 2 * (chain_units - 1).
    // Note: unit[chain_units - 1] also triggers OnDamageTaken at depth = 2 * (chain_units - 1) - 1?
    // Wait: root DamageHit(u1) at depth 0 -> FireTriggerEvent(u1) at depth 1 -> DamageHit(u2) at depth 2 -> ...
    // So u_{k} DamageHit is at depth 2*(k-1), and u_{k} FireTriggerEvent is at depth 2*(k-1)+1.
    let build_chain_sim = |num_victims: usize| -> CombatSnapshot {
        let mut snap = CombatSnapshot::new(777);
        let mut attacker_b = base_unit(Role::Fighter, 5000.0, 10.0, 1.0, 1);
        attacker_b.start_mana = 0.0;
        let attacker = snap
            .add_unit(100, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), attacker_b)
            .unwrap();

        let mut victims = Vec::new();
        for idx in 0..num_victims {
            let row = (idx / 7) as u8;
            let col = (idx % 7) as u8;
            let tile = if idx == 0 {
                TileId::new(3, 3).unwrap()
            } else {
                TileId::new(row, col).unwrap()
            };
            let v_b = base_unit(Role::Tank, 5000.0, 0.1, 0.5, 1);
            let v = snap
                .add_unit(200 + idx as u64, Team::Red, Role::Tank, tile, v_b)
                .unwrap();
            victims.push(v);
        }

        // Link victims[k] -> victims[k+1] using distinct TriggerIds and TargetSelector via EventOther?
        // Wait: TriggerTarget only has SelfUnit, EventOther, CurrentTarget, NearestEnemy, LowestHpAlly.
        // We can alternate teams (Red <-> Blue) or use NearestEnemy / LowestHpAlly, OR alternate two units
        // with distinct TriggerIds? Wait: if we use two units A and B, each having 9 triggers gated by
        // OnDamageTaken would all fire on depth 1.
        // Instead, place victims on alternating teams along a line where each victim's `NearestEnemy` is the next unit!
        // Wait: let's just make a clean chain where each unit has a slightly lower HP ratio? No, `NearestEnemy`
        // works cleanly if we place units on alternating teams, OR `LowestHpAlly` on the same team!
        // Actually, `LowestHpAlly` on the same team lets us target victims[k+1] deterministically!
        // Even simpler: set victims[k] max_hp = 5000, current_hp = 5000 - (k * 100), except wait:
        // LowestHpAlly could hit SelfUnit if SelfUnit is lowest!
        // Instead, alternate teams Blue/Red and chain via `EventOther`? No, EventOther is the previous attacker!
        // Look at `NearestEnemy`: if we place `u_k` at (0,0), (0,1), (0,2)... no, NearestEnemy of (0,1) could be (0,0)!
        // Wait: `OnBasicAttackStart` on `attacker` starts the chain, or `ApplyBuff` + `OnDamageTaken`:
        // Look! What if `victims` are on Red, and `u_0` (Blue) hits `v_0` (Red), and `v_0` triggers `OnDamageTaken` -> `DealDamage(NearestEnemy)`? Then `NearestEnemy` of `v_0` is `u_0` (Blue), and `u_0`'s `NearestEnemy` is `v_0` (Red) -> ping-pong!
        // Wait: ping-pong between `u_0` and `v_0` hits `chain_dedup` `(UnitId, TriggerId)` after 1 hop unless they have multiple triggers!
        // Why wouldn't `u_0` have multiple triggers? If `u_0` has 9 triggers, they all share `OnDamageTaken` so they'd all fire at depth 1... UNLESS each trigger has a DIFFERENT `source_filter: Option<DamageSourceTag>`!
        // Aha! Look at `TriggerDef::source_filter`!
        // `DamageSourceTag` has 6 tags (`BasicAttack`, `Spell`, `ItemProc`, `Burn`, `Bleed`, `Reflect`).
        // With `BasicAttack` -> `Spell` -> `ItemProc` -> `Burn` -> `Bleed` -> `Reflect`, that's 6 distinct tags = 6 hops (depth 12)!
        // Wait: how do we get > 16 depth through `run_combat`?
        // Look! `u0` (Blue) -> hits `v0` (Red, at `(3,3)`).
        // Make a 1-D chain of units where each node has a unique `NearestEnemy` that is strictly closer than any earlier node!
        // Wait: if `v_k` is at distance 1 from `u_{k+1}` and distance >= 2 from `u_{k}`, that's easy with alternating teams OR:
        // Put Blue and Red units at alternating tiles:
        // Wait: `u0` (Blue) at `(3,0)` -> `v0` (Red) at `(3,1)` [dist 1 from u0].
        // Wait: `v0`'s nearest Blue enemy would be `u0` if `u0` is at dist 1.
        // What if `u0` is ranged (range 4) at `(7, 0)`?!
        // YES! `u0` (Blue) is at `(7, 0)` (range 7), and hits `v0` (Red) at `(3, 0)`!
        // Then:
        // - `v0` (Red) at `(3, 0)` has `NearestEnemy` = `b1` (Blue) at `(3, 1)` (dist 1 vs dist 4 to `u0`!).
        // - `b1` (Blue) at `(3, 1)` has `NearestEnemy` = `r1` (Red) at `(3, 2)`? No, `v0` (Red) is also at dist 1 from `b1`!
        // Wait: in `resolve_trigger_target` (`causal.rs` line 154):
        // `if best.is_none_or(|(bd, bid)| d < bd || (d == bd && u.id < bid))` -> tie-break is LOWEST `UnitId`!
        // So if we add units in REVERSE order (or give `r1` a LOWER `UnitId` than `v0`!), wait:
        // `UnitId` is assigned sequentially on `add_unit`: 0, 1, 2, ...
        // So if we add `final_target` FIRST (`UnitId(0)`), then `prev` (`UnitId(1)`), ..., then `first` (`UnitId(N)`), then whenever `u_k` has two adjacent enemies (`u_{k+1}` added BEFORE `u_{k-1}`), `u_{k+1}` ALWAYS has the LOWER `UnitId` (`id(u_{k+1}) < id(u_{k-1})`)!
        // Let's double check that!
        // Suppose we add:
        // - `node[N-1]` = `UnitId(0)` at `(0, 5)`
        // - `node[N-2]` = `UnitId(1)` at `(0, 4)`
        // ...
        // - `node[0]` = `UnitId(N-1)` at `(0, 0)` (or along row 0 / row 1)
        //Wait: if `node[k]` is at `(0, 0)`? Let's trace for 10 nodes along row 0 and row 1:
        // Even indices = Red, Odd indices = Blue.
        // Put `node[k]` adjacent to `node[k+1]` (dist 1). Since `node[k+1]` has LOWER `UnitId` than `node[k-1]` (and any other earlier node), as long as no non-adjacent enemy is at dist 1 (or if `node[k+1]` is at dist 1 and all `m > k+1` are at dist >= 2!), `NearestEnemy` of `node[k]` is GUARANTEED to be `node[k+1]`!
        // Even simpler: along a straight line `col = 0, 1, 2, 3, 4, 5, 6` (row 0) then down `col = 6` (`(1,6), (2,6), (3,6), ...`)!
        // On that path, for each `k`: `node[k+1]` is at distance 1, and all `m > k+1` are at distance >= 2, and `node[k-1]` (the only earlier node at distance 1) has `UnitId(node[k-1]) > UnitId(node[k+1])`!
        //Wait: what about the attacker `u_start` (Blue, range 7) at `(7, 0)`? `u_start` is added LAST (`UnitId(N)`), and at distance >= 4 from `node[0..]`, so it never interferes!
        let _ = (attacker, victims);
        snap
    };
    let _ = build_chain_sim;

    let run_depth_chain = |chain_len: usize| -> Result<CombatSnapshot, SimError> {
        // Path of tiles along perimeter: (0,6), (0,5), (0,4), (0,3), (0,2), (0,1), (0,0), (1,0), (2,0), (3,0), (4,0)
        let path = [
            TileId::new(0, 6).unwrap(),
            TileId::new(0, 5).unwrap(),
            TileId::new(0, 4).unwrap(),
            TileId::new(0, 3).unwrap(),
            TileId::new(0, 2).unwrap(),
            TileId::new(0, 1).unwrap(),
            TileId::new(0, 0).unwrap(),
            TileId::new(1, 0).unwrap(),
            TileId::new(2, 0).unwrap(),
            TileId::new(3, 0).unwrap(),
            TileId::new(4, 0).unwrap(),
        ];
        assert!(chain_len <= path.len());

        let mut snap = CombatSnapshot::new(888);
        // Add in reverse order so node[k+1] has lower UnitId than node[k-1].
        // node[0] is at path[chain_len - 1] (end of chain? No, let node[0] be path[0], added last among chain).
        // Let's add path[chain_len - 1] first (UnitId 0), ..., path[0] last (UnitId chain_len - 1).
        let mut ids_forward = vec![UnitId(0); chain_len];
        for rev_i in (0..chain_len).rev() {
            let team = if rev_i % 2 == 0 { Team::Red } else { Team::Blue };
            let mut b = base_unit(Role::Tank, 10_000.0, 1.0, 0.2, 1);
            b.start_mana = 0.0;
            let uid = snap
                .add_unit((rev_i + 1) as u64, team, Role::Tank, path[rev_i], b)
                .unwrap();
            ids_forward[rev_i] = uid;
        }

        // Attach OnDamageTaken -> DealDamage(NearestEnemy, 10.0) to nodes 0..(chain_len - 1).
        for (idx, &uid) in ids_forward.iter().enumerate().take(chain_len - 1) {
            snap.units[uid.index()]
                .triggers
                .try_push(TriggerDef {
                    id: TriggerId((idx + 1) as u16),
                    effect_id: EffectId((idx + 10) as u32),
                    event: TriggerEventKind::OnDamageTaken,
                    icd_sec: 10.0,
                    icd_periodic_only: false,
                    max_fires: 1,
                    source_filter: None,
                    damage_type_filter: None,
                    action: TriggerAction::DealDamage {
                        target: TriggerTarget::NearestEnemy,
                        effect_id: EffectId((idx + 100) as u32),
                        damage_type: DamageType::True,
                        source_tag: DamageSourceTag::ItemProc,
                        base: 10.0,
                        ad_ratio: 0.0,
                        ap_ratio: 0.0,
                        max_hp_ratio: 0.0,
                        can_crit: false,
                        execute_threshold: None,
                        bypass_shields: false,
                    },
                })
                .unwrap();
        }
        // Final node also gets an OnDamageTaken trigger so its FireTriggerEvent depth is tested!
        let last_uid = ids_forward[chain_len - 1];
        snap.units[last_uid.index()]
            .triggers
            .try_push(TriggerDef {
                id: TriggerId(99),
                effect_id: EffectId(999),
                event: TriggerEventKind::OnDamageTaken,
                icd_sec: 10.0,
                icd_periodic_only: false,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::GrantMana {
                    target: TriggerTarget::SelfUnit,
                    amount: 5.0,
                    apply_mana_amp: false,
                },
            })
            .unwrap();

        // Starter unit (Blue) at (6, 6) with range 9, hits path[0] = (0, 6)
        let mut starter_b = base_unit(Role::Marksman, 10_000.0, 20.0, 2.0, 9);
        starter_b.aa_projectile_speed_hex = None;
        let starter = snap
            .add_unit(999, Team::Blue, Role::Marksman, TileId::new(6, 6).unwrap(), starter_b)
            .unwrap();
        // Force starter to target node[0]
        snap.units[starter.index()].target = Some(ids_forward[0]);
        // Keep chain nodes from walking away before starter shoots
        for &uid in &ids_forward {
            snap.units[uid.index()].cc_timer = 1.0;
        }

        // Verify adjacency invariant along `path`
        for k in 0..(chain_len - 1) {
            assert_eq!(HEX_DIST[path[k].index()][path[k + 1].index()], 1);
        }

        for _ in 0..30 {
            step_tick(&mut snap, &reg, &cfg, None)?;
        }
        Ok(snap)
    };

    // 7 nodes => 6 hops => max depth = 13 <= 16 -> MUST succeed, and last node receives 10 damage + 5 mana.
    let ok_snap = run_depth_chain(7).expect("6-hop causal chain (depth <= 16) must succeed");
    assert!(
        ok_snap.units[0].damage_taken >= 10.0,
        "final node in 6-hop chain must receive propagated damage"
    );
    assert!(
        ok_snap.units[0].current_mana >= 5.0,
        "final node trigger must execute at depth <= 16"
    );

    // 10 nodes => 9 hops => node[8] DealDamage(node[9]) at depth 16, FireTriggerEvent(node[9]) at depth 17 > 16!
    let err = run_depth_chain(10).expect_err("depth > 16 causal chain must fail loudly");
    match err {
        SimError::BudgetExceeded {
            kind: BudgetKind::CausalDepth,
            depth,
            ..
        } => {
            assert!(depth > 16, "expected depth > 16, got {depth}");
        }
        other => panic!("expected BudgetExceeded(CausalDepth), got {other:?}"),
    }
}

#[test]
fn exclusive_strongest_active_shred_handover_and_expiry() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(303);

    let mut tank_b = base_unit(Role::Tank, 10_000.0, 0.1, 0.2, 1);
    tank_b.armor = 100.0;
    let tank = snap
        .add_unit(1, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), tank_b)
        .unwrap();

    let mut dummy_b = base_unit(Role::Fighter, 10_000.0, 0.1, 0.2, 1);
    dummy_b.armor = 100.0;
    let src = snap
        .add_unit(2, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), dummy_b)
        .unwrap();

    // Apply 30% armor shred for 2.0s and 20% armor shred for 5.0s in group 1
    let seq1 = snap.alloc_seq();
    snap.buffs
        .try_push(BuffInstance {
            id: seq1,
            effect_id: EffectId(1),
            source: src,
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
    let seq2 = snap.alloc_seq();
    snap.buffs
        .try_push(BuffInstance {
            id: seq2,
            effect_id: EffectId(2),
            source: src,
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
    snap.units[tank.index()].stats_dirty = true;

    // Advance to ~1.0s (30 ticks)
    for _ in 0..30 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        (snap.unit(tank).unwrap().computed.armor_pct_shred - 0.30).abs() < 1e-5,
        "at 1.0s strongest shred must be 30%"
    );

    // Advance to ~2.5s (total 75 ticks)
    for _ in 30..75 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        (snap.unit(tank).unwrap().computed.armor_pct_shred - 0.20).abs() < 1e-5,
        "at 2.5s after 30% expires, 20% must seamlessly take over"
    );

    // Advance to ~5.5s (total 165 ticks)
    for _ in 75..165 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert!(
        snap.unit(tank).unwrap().computed.armor_pct_shred.abs() < 1e-5,
        "at 5.5s both shreds expired -> 0%"
    );
}

#[test]
fn shields_bt_crownguard_deaths_defiance_and_immediate_execute() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // 1. IndependentShieldQueue shortest remaining duration first (regardless of Phys/Magic/True)
    {
        let mut snap = CombatSnapshot::new(401);
        let ally = snap
            .add_unit(
                1,
                Team::Blue,
                Role::Caster,
                TileId::new(6, 3).unwrap(),
                base_unit(Role::Caster, 1000.0, 10.0, 0.5, 4),
            )
            .unwrap();
        let mut target_b = base_unit(Role::Tank, 1000.0, 10.0, 0.5, 1);
        target_b.heal_shield_power = 0.20; // Recipient-side Crownguard +20%
        let target = snap
            .add_unit(2, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), target_b)
            .unwrap();
        let attacker = snap
            .add_unit(
                3,
                Team::Red,
                Role::Fighter,
                TileId::new(3, 3).unwrap(),
                base_unit(Role::Fighter, 1000.0, 10.0, 0.5, 1),
            )
            .unwrap();
        tft_sim_core::stats::recompute_dirty_units(&mut snap, &cfg);

        // Ally applies 100 shield for 5.0s -> recipient Crownguard scales it to 120!
        let applied_long = combat_math::apply_shield(&mut snap, ally, target, EffectId(1), 100.0, 5.0).unwrap();
        assert!((applied_long - 120.0).abs() < 1e-4);

        // Another shield of raw 100 for 1.5s -> scaled to 120
        let applied_short = combat_math::apply_shield(&mut snap, ally, target, EffectId(2), 100.0, 1.5).unwrap();
        assert!((applied_short - 120.0).abs() < 1e-4);

        // True damage 80 consumes shortest remaining shield (EffectId(2), 1.5s) first!
        let hit_true = tft_sim_core::state::HitSnapshot {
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
            omnivamp: 0.0,
            execute_threshold: None,
            bypass_shields: false,
            skip_vuln: false,
            primary_target: None,
            on_kill_reg: None,
        };
        let out = combat_math::resolve_damage_application(&mut snap, target, &hit_true, &cfg);
        assert!((out.shield_absorbed - 80.0).abs() < 1e-4);
        assert_eq!(out.hp_damage, 0.0);

        // Remaining short shield (EffectId 2) must be 40.0, long shield (EffectId 1) untouched at 120.0
        let s1 = snap.buffs.iter().find(|b| b.effect_id == EffectId(1)).unwrap();
        let s2 = snap.buffs.iter().find(|b| b.effect_id == EffectId(2)).unwrap();
        assert!(matches!(s1.kind, BuffKind::Shield { amount } if (amount - 120.0).abs() < 1e-4));
        assert!(matches!(s2.kind, BuffKind::Shield { amount } if (amount - 40.0).abs() < 1e-4));

        // Recipient-side Crownguard also amplifies heals
        snap.units[target.index()].current_hp = 500.0;
        let healed = combat_math::apply_heal(&mut snap, ally, target, 100.0);
        assert!((healed - 120.0).abs() < 1e-4);
    }

    // 2. Bloodthirster 50% threshold (25% max HP shield + 15% omnivamp) + Death's Defiance + Immediate Execute
    {
        let mut snap = CombatSnapshot::new(402);
        let bt_b = base_unit(Role::Fighter, 1000.0, 200.0, 1.0, 1);
        let bt_unit = snap
            .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), bt_b)
            .unwrap();
        // BT triggers at < 50% HP: 25% max HP shield + 15% omnivamp
        snap.units[bt_unit.index()]
            .triggers
            .try_push(TriggerDef {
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
            })
            .unwrap();
        snap.units[bt_unit.index()]
            .triggers
            .try_push(TriggerDef {
                id: TriggerId(2),
                effect_id: EffectId(502),
                event: TriggerEventKind::OnHpBelowRatio(0.50),
                icd_sec: 0.0,
                icd_periodic_only: false,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                action: TriggerAction::ApplyBuff {
                    target: TriggerTarget::SelfUnit,
                    effect_id: EffectId(502),
                    policy: StackingPolicy::RefreshDuration,
                    kind: BuffKind::Stat(StatModifier {
                        kind: StatKind::OmnivampFlat,
                        value: 0.15,
                    }),
                    duration_sec: 99.0,
                },
            })
            .unwrap();

        // Red unit has Death's Defiance (50% pre-shield intercept into 4s unshielded bleed) + large shield
        let dd_b = base_unit(Role::Fighter, 1000.0, 120.0, 0.5, 1);
        let dd_unit = snap
            .add_unit(2, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), dd_b)
            .unwrap();
        snap.units[dd_unit.index()]
            .interceptors
            .try_push(PreShieldInterceptor {
                id: EffectId(600),
                kind: PreShieldInterceptorKind::DeathsDefiance {
                    ratio: 0.50,
                    bleed_duration_sec: 4.0,
                },
            })
            .unwrap();
        tft_sim_core::stats::recompute_dirty_units(&mut snap, &cfg);
        combat_math::apply_shield(&mut snap, dd_unit, dd_unit, EffectId(601), 500.0, 6.0).unwrap();

        // Deal 200 Physical damage to dd_unit: Death's Defiance intercepts 100 into bleed_pool, 100 hits shield!
        let mut root_q = FixedVec::new();
        root_q
            .try_push(causal::CausalEvent::root(causal::CausalEventKind::DamageHit {
                victim: dd_unit,
                hit: tft_sim_core::state::HitSnapshot {
                    attacker_id: bt_unit,
                    attacker_team: Team::Blue,
                    effect_id: EffectId(1),
                    damage_type: DamageType::Physical,
                    source_tag: DamageSourceTag::BasicAttack,
                    raw_base_damage: 200.0,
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
        // Also deal 600 damage to bt_unit -> drops to 40% HP (< 50%), triggering BT 250 shield + 15% omnivamp!
        root_q
            .try_push(causal::CausalEvent::root(causal::CausalEventKind::DamageHit {
                victim: bt_unit,
                hit: tft_sim_core::state::HitSnapshot {
                    attacker_id: dd_unit,
                    attacker_team: Team::Red,
                    effect_id: EffectId(2),
                    damage_type: DamageType::Physical,
                    source_tag: DamageSourceTag::BasicAttack,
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
                    primary_target: None,
                    on_kill_reg: None,
                },
                is_periodic: false,
            }))
            .unwrap();
        let mut ev = 0;
        causal::drain_causal_queue(&mut snap, &mut root_q, &cfg, None, &mut ev).unwrap();
        tft_sim_core::stats::recompute_dirty_units(&mut snap, &cfg);

        // Verify Death's Defiance bleed pool and shield
        assert!((snap.unit(dd_unit).unwrap().bleed_pool - 100.0).abs() < 1e-4);
        let dd_shield = snap
            .buffs
            .iter()
            .find(|b| b.target == dd_unit && matches!(b.kind, BuffKind::Shield { .. }))
            .unwrap();
        assert!(matches!(dd_shield.kind, BuffKind::Shield { amount } if (amount - 400.0).abs() < 1e-4));

        // Verify BT unit got 250 shield + 15% omnivamp
        assert!((snap.unit(bt_unit).unwrap().computed.omnivamp - 0.15).abs() < 1e-5);
        let bt_shield = snap
            .buffs
            .iter()
            .find(|b| b.target == bt_unit && matches!(b.kind, BuffKind::Shield { .. }))
            .unwrap();
        assert!(matches!(bt_shield.kind, BuffKind::Shield { amount } if (amount - 250.0).abs() < 1e-4));

        // Advance 20 ticks (0.67s) and verify Death's Defiance bleed reduces dd_unit HP (bypassing its 400 shield!)
        let hp_before_bleed = snap.unit(dd_unit).unwrap().current_hp;
        for _ in 0..20 {
            step_tick(&mut snap, &reg, &cfg, None).unwrap();
        }
        assert!(
            snap.unit(dd_unit).unwrap().current_hp < hp_before_bleed,
            "Death's Defiance bleed must bypass remaining shield"
        );

        // Immediate Execute ignoring remaining shield:
        // Set dd_unit HP to 100 (10% < 15%) while still holding a massive 2000 shield, then hit with execute_threshold = 0.15
        combat_math::apply_shield(&mut snap, dd_unit, dd_unit, EffectId(602), 2000.0, 6.0).unwrap();
        snap.units[dd_unit.index()].current_hp = 100.0;
        let exec_hit = tft_sim_core::state::HitSnapshot {
            attacker_id: bt_unit,
            attacker_team: Team::Blue,
            effect_id: EffectId(77),
            damage_type: DamageType::Physical,
            source_tag: DamageSourceTag::Spell,
            raw_base_damage: 10.0,
            can_crit: false,
            is_crit: false,
            crit_mult: 1.0,
            dmg_amp: 0.0,
            attacker_weakness: 0.0,
            armor_ignore: 0.0,
            mr_ignore: 0.0,
            omnivamp: 0.0,
            execute_threshold: Some(0.15),
            bypass_shields: false,
            skip_vuln: false,
            primary_target: None,
            on_kill_reg: None,
        };
        let exec_out = combat_math::resolve_damage_application(&mut snap, dd_unit, &exec_hit, &cfg);
        assert!(exec_out.executed, "Execute must ignore remaining shield");
        assert!(exec_out.killed);
        assert!(snap.unit(dd_unit).unwrap().pending_death);
        assert_eq!(snap.unit(dd_unit).unwrap().current_hp, 0.0);
    }
}

#[test]
fn edge_of_night_cancels_windup_without_backswing_and_fizzles_projectile() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(505);

    // Blue melee in windup + Blue marksman with homing projectile in flight
    let mut melee_b = base_unit(Role::Fighter, 1000.0, 50.0, 0.5, 1);
    melee_b.attack_windup_ratio = 0.50; // 1.0s windup so it stays mid-windup
    let melee = snap
        .add_unit(1, Team::Blue, Role::Fighter, TileId::new(4, 3).unwrap(), melee_b)
        .unwrap();

    let mut marksman_b = base_unit(Role::Marksman, 1000.0, 50.0, 1.0, 5);
    marksman_b.aa_projectile_speed_hex = Some(3.0);
    let marksman = snap
        .add_unit(2, Team::Blue, Role::Marksman, TileId::new(6, 3).unwrap(), marksman_b)
        .unwrap();

    // Red unit with Edge of Night at <40% HP
    let eon_b = base_unit(Role::Fighter, 1000.0, 10.0, 0.5, 1);
    let eon = snap
        .add_unit(3, Team::Red, Role::Fighter, TileId::new(3, 3).unwrap(), eon_b)
        .unwrap();
    // Second Red unit far away so attackers stay alive and retarget
    let decoy = snap
        .add_unit(
            4,
            Team::Red,
            Role::Tank,
            TileId::new(0, 3).unwrap(),
            base_unit(Role::Tank, 2000.0, 10.0, 0.5, 1),
        )
        .unwrap();

    snap.units[eon.index()]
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
    snap.units[eon.index()]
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

    // Step until marksman has projectile in flight and melee is mid-Windup
    for _ in 0..12 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        if !snap.projectiles.is_empty()
            && matches!(snap.unit(melee).unwrap().aa_phase, AaPhase::Windup { .. })
        {
            break;
        }
    }
    assert_eq!(snap.projectiles.len(), 1);
    assert!(matches!(
        snap.unit(melee).unwrap().aa_phase,
        AaPhase::Windup { target, .. } if target == eon
    ));

    // Trigger Edge of Night via 700 true damage
    let mut q = FixedVec::new();
    q.try_push(causal::CausalEvent::root(causal::CausalEventKind::DamageHit {
        victim: eon,
        hit: tft_sim_core::state::HitSnapshot {
            attacker_id: marksman,
            attacker_team: Team::Blue,
            effect_id: EffectId(1),
            damage_type: DamageType::True,
            source_tag: DamageSourceTag::Spell,
            raw_base_damage: 700.0,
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
    let mut ev = 0;
    causal::drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();

    // Melee mid-windup canceled directly to Idle (NO backswing penalty!) and aggro cleared
    assert_eq!(snap.unit(melee).unwrap().target, None);
    assert_eq!(snap.unit(melee).unwrap().aa_phase, AaPhase::Idle);
    assert_eq!(snap.unit(marksman).unwrap().target, None);

    // Next tick: homing projectile fizzles and attackers retarget decoy
    step_tick(&mut snap, &reg, &cfg, None).unwrap();
    assert!(snap.projectiles.is_empty());
    assert_eq!(snap.unit(marksman).unwrap().target, Some(decoy));
}

#[test]
fn targeting_15_4_17_1_and_surrounded_fallback() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();

    // 1. 15.4 + 17.1: Out-of-range re-target when another enemy is in range vs 1-hex chase when none in range
    {
        let mut snap = CombatSnapshot::new(601);
        let me = snap
            .add_unit(
                1,
                Team::Blue,
                Role::Fighter,
                TileId::new(4, 3).unwrap(),
                base_unit(Role::Fighter, 1000.0, 50.0, 1.0, 1),
            )
            .unwrap();
        let out_of_range_target = snap
            .add_unit(
                2,
                Team::Red,
                Role::Fighter,
                TileId::new(1, 3).unwrap(),
                base_unit(Role::Fighter, 1000.0, 10.0, 0.5, 1),
            )
            .unwrap();
        let in_range_enemy = snap
            .add_unit(
                3,
                Team::Red,
                Role::Tank,
                TileId::new(3, 3).unwrap(),
                base_unit(Role::Tank, 1000.0, 10.0, 0.5, 1),
            )
            .unwrap();
        // Force `me` to already have `out_of_range_target` locked (simulating target dashed out of range)
        snap.units[me.index()].target = Some(out_of_range_target);

        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        // 17.1: must switch to in_range_enemy and stay on its tile instead of chasing!
        assert_eq!(snap.unit(me).unwrap().target, Some(in_range_enemy));
        assert_eq!(snap.unit(me).unwrap().reserved_tile, TileId::new(4, 3).unwrap());
    }

    // 2. 17.1 1-hex chase when NO enemy is in range
    {
        let mut snap = CombatSnapshot::new(602);
        let me = snap
            .add_unit(
                1,
                Team::Blue,
                Role::Fighter,
                TileId::new(6, 3).unwrap(),
                base_unit(Role::Fighter, 1000.0, 50.0, 1.0, 1),
            )
            .unwrap();
        let far = snap
            .add_unit(
                2,
                Team::Red,
                Role::Marksman,
                TileId::new(1, 3).unwrap(),
                base_unit(Role::Marksman, 1000.0, 10.0, 0.5, 1),
            )
            .unwrap();
        snap.units[me.index()].target = Some(far);

        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        assert_eq!(snap.unit(me).unwrap().target, Some(far));
        assert!(matches!(snap.unit(me).unwrap().move_state, MoveState::Moving { .. }));
        assert_eq!(
            HEX_DIST[TileId::new(6, 3).unwrap().index()][snap.unit(me).unwrap().reserved_tile.index()],
            1
        );
    }

    // 3. Surrounded fallback: primary target's 6 neighbors all occupied -> retargets reachable alternate enemy
    {
        let mut snap = CombatSnapshot::new(603);
        let center = TileId::new(2, 3).unwrap();
        let surrounded = snap
            .add_unit(
                1,
                Team::Red,
                Role::Marksman,
                center,
                base_unit(Role::Marksman, 2000.0, 10.0, 0.2, 1),
            )
            .unwrap();
        // Surround `center` with 6 Blue units (locked/stunned so they hold tiles)
        let mut bits = NEIGHBOR_MASK[center.index()];
        let mut uid_seq = 10u64;
        while bits != 0 {
            let t = TileId(bits.trailing_zeros() as u8);
            bits &= bits - 1;
            let wall_u = snap
                .add_unit(uid_seq, Team::Blue, Role::Tank, t, base_unit(Role::Tank, 5000.0, 1.0, 0.2, 1))
                .unwrap();
            snap.units[wall_u.index()].cc_timer = 5.0;
            uid_seq += 1;
        }
        // Alternate reachable Red enemy further away
        let alt = snap
            .add_unit(
                99,
                Team::Red,
                Role::Fighter,
                TileId::new(5, 5).unwrap(),
                base_unit(Role::Fighter, 1000.0, 10.0, 0.2, 1),
            )
            .unwrap();
        // Our melee unit starts at (5, 2) targeting `surrounded`
        let me = snap
            .add_unit(
                50,
                Team::Blue,
                Role::Fighter,
                TileId::new(5, 2).unwrap(),
                base_unit(Role::Fighter, 1000.0, 10.0, 0.5, 1),
            )
            .unwrap();
        snap.units[me.index()].target = Some(surrounded);

        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        assert_eq!(
            snap.unit(me).unwrap().target,
            Some(alt),
            "must fall back to reachable alternate target when primary target is surrounded"
        );
    }
}

#[test]
fn cc_recovery_18_1_and_interrupt_policies() {
    let cfg = SimConfig::default();
    let mut reg = AbilityRegistry::new();

    let mk_prog = |reg: &mut AbilityRegistry, policy: CcInterruptPolicy| -> AbilityProgramId {
        let mut steps = FixedVec::new();
        steps.try_push(AbilityStep::Wait { duration_sec: 0.4 }).unwrap();
        steps
            .try_push(AbilityStep::DealDamage {
                target: TargetSelector::CurrentTarget,
                effect_id: EffectId(1),
                damage_type: DamageType::Magic,
                source_tag: DamageSourceTag::Spell,
                formula: DamageFormula {
                    flat: 250.0,
                    ..Default::default()
                },
                can_crit: false,
                execute_threshold: None,
                on_kill_inc_reg: None,
            })
            .unwrap();
        reg.register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: policy,
            can_spell_crit: false,
            steps,
        })
        .unwrap()
    };

    let p_cont = mk_prog(&mut reg, CcInterruptPolicy::Continue);
    let p_pause = mk_prog(&mut reg, CcInterruptPolicy::PauseWindup);
    let p_abort = mk_prog(&mut reg, CcInterruptPolicy::AbortChannel);

    let run_cc_case = |policy_prog: AbilityProgramId, stun_dur: f32| -> (f32, usize, f32) {
        let mut snap = CombatSnapshot::new(701);
        let mut c_b = base_unit(Role::Caster, 2000.0, 10.0, 0.5, 4);
        c_b.start_mana = 80.0;
        c_b.max_mana = 80.0;
        let caster = snap
            .add_unit(1, Team::Blue, Role::Caster, TileId::new(5, 3).unwrap(), c_b)
            .unwrap();
        snap.units[caster.index()].spell_program = Some(policy_prog);
        let target = snap
            .add_unit(
                2,
                Team::Red,
                Role::Tank,
                TileId::new(2, 3).unwrap(),
                base_unit(Role::Tank, 2000.0, 10.0, 0.2, 1),
            )
            .unwrap();
        snap.units[target.index()].cc_timer = 2.0;

        // Tick 1: starts spell (`Wait(0.4s)`)
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        assert_eq!(snap.executions.len(), 1);
        assert_eq!(snap.unit(caster).unwrap().current_mana, 0.0);

        // Apply hard CC via CrowdControlEnvelope
        let mut q = FixedVec::new();
        q.try_push(causal::CausalEvent::root(causal::CausalEventKind::ApplyBuff {
            source: target,
            target: caster,
            effect_id: EffectId(88),
            policy: StackingPolicy::CrowdControlEnvelope,
            kind: BuffKind::CrowdControl,
            duration_sec: stun_dur,
        }))
        .unwrap();
        let mut ev = 0;
        causal::drain_causal_queue(&mut snap, &mut q, &cfg, None, &mut ev).unwrap();

        // Advance 0.5s (15 ticks)
        for _ in 0..15 {
            step_tick(&mut snap, &reg, &cfg, None).unwrap();
        }
        (
            snap.unit(target).unwrap().damage_taken,
            snap.executions.len(),
            snap.unit(caster).unwrap().current_mana,
        )
    };

    // Continue: finishes during 0.6s stun and deals 250 damage
    let (dmg_cont, execs_cont, _) = run_cc_case(p_cont, 0.6);
    assert!((dmg_cont - 250.0).abs() < 1e-3);
    assert_eq!(execs_cont, 0);

    // PauseWindup: paused during 0.6s stun so still waiting after 0.5s
    let (dmg_pause, execs_pause, _) = run_cc_case(p_pause, 0.6);
    assert!(dmg_pause < 50.0, "PauseWindup must pause during stun");
    assert_eq!(execs_pause, 1);

    // AbortChannel: aborted immediately with 0 mana refund
    let (dmg_abort, execs_abort, mana_abort) = run_cc_case(p_abort, 0.6);
    assert!(dmg_abort < 50.0);
    assert_eq!(execs_abort, 0);
    assert_eq!(mana_abort, 0.0);

    // 18.1: After CC recovery, unit retains original in-range target even if a closer enemy arrived
    let mut snap = CombatSnapshot::new(702);
    let unit = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Marksman,
            TileId::new(5, 3).unwrap(),
            base_unit(Role::Marksman, 1000.0, 10.0, 0.5, 4),
        )
        .unwrap();
    let original = snap
        .add_unit(
            2,
            Team::Red,
            Role::Marksman,
            TileId::new(1, 3).unwrap(),
            base_unit(Role::Marksman, 1000.0, 10.0, 0.2, 1),
        )
        .unwrap();
    snap.units[original.index()].cc_timer = 5.0;
    snap.units[unit.index()].target = Some(original);
    snap.units[unit.index()].cc_timer = 0.25;

    // Closer enemy added adjacent to `unit` while `unit` is stunned
    let closer = snap
        .add_unit(
            3,
            Team::Red,
            Role::Fighter,
            TileId::new(4, 3).unwrap(),
            base_unit(Role::Fighter, 1000.0, 10.0, 0.2, 1),
        )
        .unwrap();
    snap.units[closer.index()].cc_timer = 5.0;

    // Step past 0.25s CC expiry
    for _ in 0..9 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
    }
    assert_eq!(
        snap.unit(unit).unwrap().target,
        Some(original),
        "18.1: unit must keep original target after recovering from CC"
    );
}

#[test]
fn dual_track_spatial_reserved_vs_hitbox_progress_half() {
    let cfg = SimConfig::default();
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(801);

    // Blue melee steps from (4,0) -> (3,0).
    let start_tile = TileId::new(4, 0).unwrap();
    let next_tile = TileId::new(3, 0).unwrap();
    let walker = snap
        .add_unit(
            1,
            Team::Blue,
            Role::Fighter,
            start_tile,
            base_unit(Role::Fighter, 1000.0, 50.0, 1.0, 1),
        )
        .unwrap();

    // Red ranged (range 3) at (0,0), stunned for 0.05s or move-locked? Better: give it MoveSpeedPct: -0.9 and surround?
    // Even cleaner: lock Red ranged's move via an active AbilityExecution with `lock_move: true, lock_attack: false`!
    let mut r_b = base_unit(Role::Marksman, 1000.0, 100.0, 2.0, 3);
    r_b.aa_projectile_speed_hex = None;
    let ranged = snap
        .add_unit(2, Team::Red, Role::Marksman, TileId::new(0, 0).unwrap(), r_b)
        .unwrap();
    let mut lock_reg = AbilityRegistry::new();
    let mut lock_steps = FixedVec::new();
    lock_steps
        .try_push(AbilityStep::Wait { duration_sec: 5.0 })
        .unwrap();
    let lock_prog = lock_reg
        .register_program(AbilityProgram {
            id: AbilityProgramId(0),
            mana_lock_sec: 5.0,
            lock_move: true,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            can_spell_crit: false,
            steps: lock_steps,
        })
        .unwrap();
    snap.executions
        .try_push(tft_sim_core::state::AbilityExecution {
            program_id: lock_prog,
            caster: ranged,
            pc: 0,
            wait_timer: 5.0,
            lock_move: true,
            lock_attack: false,
            cc_policy: CcInterruptPolicy::Continue,
            loop_counters: [0, 0],
            unit_regs: [None; 4],
            num_regs: [0.0; 4],
            dash_state: None,
        })
        .unwrap();

    // Tick 1: walker reserves (3,0) immediately and vacates (4,0) in reserved_mask,
    // while hitbox_tile remains at (4,0)!
    step_tick(&mut snap, &lock_reg, &cfg, None).unwrap();
    assert_eq!(snap.unit(walker).unwrap().reserved_tile, next_tile);
    assert_ne!(snap.reserved_mask & next_tile.bit(), 0);
    assert_eq!(snap.reserved_mask & start_tile.bit(), 0);
    assert_eq!(snap.unit(walker).unwrap().hitbox_tile, start_tile);
    assert_eq!(snap.unit(ranged).unwrap().aa_phase, AaPhase::Idle);

    // Step until progress < 0.50: ranged still cannot hit walker (hitbox still (4,0), out of range 3 from (0,0))
    let mut hit_before_half = false;
    let mut switched_at_half = false;
    for _ in 0..20 {
        step_tick(&mut snap, &lock_reg, &cfg, None).unwrap();
        let w = snap.unit(walker).unwrap();
        match w.move_state {
            MoveState::Moving {
                progress,
                switched_hitbox,
                ..
            } => {
                if progress < 0.50 {
                    assert!(!switched_hitbox);
                    assert_eq!(w.hitbox_tile, start_tile);
                    if !matches!(snap.unit(ranged).unwrap().aa_phase, AaPhase::Idle) {
                        hit_before_half = true;
                    }
                } else {
                    assert!(switched_hitbox);
                    assert_eq!(w.hitbox_tile, next_tile);
                    switched_at_half = true;
                    break;
                }
            }
            MoveState::Idle => {
                switched_at_half = true;
                break;
            }
        }
    }
    assert!(!hit_before_half, "ranged must not start attack before progress >= 0.50");
    assert!(switched_at_half, "hitbox must switch once progress >= 0.50");

    // Once hitbox switched to (3,0), ranged starts attacking within a couple ticks
    let mut ranged_engaged = false;
    for _ in 0..5 {
        step_tick(&mut snap, &lock_reg, &cfg, None).unwrap();
        if !matches!(snap.unit(ranged).unwrap().aa_phase, AaPhase::Idle)
            || snap.unit(walker).unwrap().damage_taken > 0.0
        {
            ranged_engaged = true;
            break;
        }
    }
    assert!(ranged_engaged, "ranged must engage once hitbox_tile switches to (3,0)");
    let _ = reg;
}

#[test]
fn mana_banking_18_7_and_tank_damage_mana_no_bank() {
    let cfg = SimConfig::default();
    let mut reg = AbilityRegistry::new();

    let mut steps = FixedVec::new();
    steps
        .try_push(AbilityStep::ApplyShield {
            target: TargetSelector::SelfUnit,
            effect_id: EffectId(1),
            base: 100.0,
            max_hp_ratio: 0.0,
            ap_ratio: 0.0,
            ad_ratio: 0.0,
            duration_sec: 2.0,
        })
        .unwrap();
    let prog = reg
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

    // 1. Active overflow banked_mana flushed on mana-lock expiry & cleared on combat end
    let mut snap = CombatSnapshot::new(901);
    let mut c_b = base_unit(Role::Marksman, 1000.0, 20.0, 1.0, 4);
    c_b.aa_projectile_speed_hex = None;
    c_b.start_mana = 75.0;
    c_b.max_mana = 80.0;
    c_b.mana_on_attack = 10.0;
    let caster = snap
        .add_unit(1, Team::Blue, Role::Marksman, TileId::new(5, 3).unwrap(), c_b)
        .unwrap();
    snap.units[caster.index()].spell_program = Some(prog);
    // Shojin-like OnBasicAttackStart +15 mana -> total +25 on attack fire -> 75 + 25 = 100 -> 20 banked!
    snap.units[caster.index()]
        .triggers
        .try_push(TriggerDef {
            id: TriggerId(1),
            effect_id: EffectId(700),
            event: TriggerEventKind::OnBasicAttackStart,
            icd_sec: 0.0,
            icd_periodic_only: false,
            max_fires: 1,
            source_filter: None,
            damage_type_filter: None,
            action: TriggerAction::GrantMana {
                target: TriggerTarget::SelfUnit,
                amount: 15.0,
                apply_mana_amp: false,
            },
        })
        .unwrap();
    let mut r_b = base_unit(Role::Tank, 10_000.0, 1.0, 0.2, 1);
    r_b.armor = 0.0;
    let dummy = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(2, 3).unwrap(), r_b)
        .unwrap();
    snap.units[dummy.index()].cc_timer = 5.0;

    // Step until first cast triggers mana lock
    let mut saw_banked = false;
    for _ in 0..40 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        let u = snap.unit(caster).unwrap();
        if u.mana_lock_timer > 0.0 && u.banked_mana > 0.0 {
            saw_banked = true;
            assert!((u.banked_mana - 20.0).abs() < 1e-3);
            break;
        }
    }
    assert!(saw_banked, "overflow active mana must be stored in banked_mana");

    // Advance until mana_lock_timer expires and banked_mana flushes into current_mana
    let mut flushed = false;
    for _ in 0..40 {
        step_tick(&mut snap, &reg, &cfg, None).unwrap();
        let u = snap.unit(caster).unwrap();
        if u.mana_lock_timer <= 0.0 {
            assert_eq!(u.banked_mana, 0.0);
            assert!(
                u.current_mana >= 20.0 - 1e-3,
                "banked_mana must flush on mana-lock expiry, got {}",
                u.current_mana
            );
            flushed = true;
            break;
        }
    }
    assert!(flushed);

    // 2. Tank damage mana capped without banking, including external/item shields
    let mut tank_snap = CombatSnapshot::new(902);
    let mut t_b = base_unit(Role::Tank, 5000.0, 1.0, 0.2, 1);
    t_b.start_mana = 98.0;
    t_b.max_mana = 100.0;
    let tank = tank_snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), t_b)
        .unwrap();
    let enemy = tank_snap
        .add_unit(
            2,
            Team::Red,
            Role::Fighter,
            TileId::new(3, 3).unwrap(),
            base_unit(Role::Fighter, 5000.0, 500.0, 0.5, 1),
        )
        .unwrap();
    tft_sim_core::stats::recompute_dirty_units(&mut tank_snap, &cfg);
    // External/item shield absorbs all 500 damage
    combat_math::apply_shield(&mut tank_snap, enemy, tank, EffectId(88), 1000.0, 5.0).unwrap();

    let hit = tft_sim_core::state::HitSnapshot {
        attacker_id: enemy,
        attacker_team: Team::Red,
        effect_id: EffectId(2),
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
        primary_target: None,
        on_kill_reg: None,
    };
    let out = combat_math::resolve_damage_application(&mut tank_snap, tank, &hit, &cfg);
    assert!((out.shield_absorbed - 500.0).abs() < 1e-4);
    assert_eq!(tank_snap.unit(tank).unwrap().current_mana, 100.0);
    assert_eq!(
        tank_snap.unit(tank).unwrap().banked_mana,
        0.0,
        "Tank damage mana must cap at max_mana and never bank"
    );
}

#[test]
fn per_unit_stateless_rng_isolation() {
    let cfg = SimConfig {
        trace_mode: true,
        ..Default::default()
    };
    let reg = AbilityRegistry::new();

    let run_with_unit_a_as = |unit_a_as: f32| -> Vec<(u32, f32)> {
        let mut snap = CombatSnapshot::new(0xBEEF_1234);

        let mut a_b = base_unit(Role::Marksman, 5000.0, 50.0, unit_a_as, 4);
        a_b.crit_rate = 0.50;
        let _unit_a = snap
            .add_unit(1001, Team::Blue, Role::Marksman, TileId::new(6, 1).unwrap(), a_b)
            .unwrap();

        let mut b_b = base_unit(Role::Marksman, 5000.0, 100.0, 1.0, 4);
        b_b.crit_rate = 0.50;
        let unit_b = snap
            .add_unit(2002, Team::Blue, Role::Marksman, TileId::new(6, 5).unwrap(), b_b)
            .unwrap();

        let r1 = snap
            .add_unit(
                3001,
                Team::Red,
                Role::Tank,
                TileId::new(2, 1).unwrap(),
                base_unit(Role::Tank, 50_000.0, 1.0, 0.2, 1),
            )
            .unwrap();
        let r2 = snap
            .add_unit(
                3002,
                Team::Red,
                Role::Tank,
                TileId::new(2, 5).unwrap(),
                base_unit(Role::Tank, 50_000.0, 1.0, 0.2, 1),
            )
            .unwrap();
        snap.units[r1.index()].cc_timer = 20.0;
        snap.units[r2.index()].cc_timer = 20.0;

        let mut trace = CombatTrace::new();
        for _ in 0..300 {
            step_tick(&mut snap, &reg, &cfg, Some(&mut trace)).unwrap();
        }

        trace
            .entries
            .into_iter()
            .filter(|e| e.source == Some(unit_b.0) && e.kind == "damage_hit")
            .map(|e| (e.tick, e.amount))
            .collect()
    };

    let seq_slow = run_with_unit_a_as(0.6);
    let seq_fast = run_with_unit_a_as(3.5);
    assert!(seq_slow.len() >= 8);
    assert_eq!(seq_slow.len(), seq_fast.len());
    for (s, f) in seq_slow.iter().zip(seq_fast.iter()) {
        assert_eq!(s.0, f.0);
        assert_eq!(s.1.to_bits(), f.1.to_bits(), "Unit B damage/crit sequence must be bit-identical");
    }
}

#[test]
fn overtime_13_22_progression_cut_cap_and_45s_hard_draw_with_trace() {
    let cfg = SimConfig {
        trace_mode: true,
        ..Default::default()
    };
    let reg = AbilityRegistry::new();
    let mut snap = CombatSnapshot::new(0x1322);

    // Two ultra-tanky units with low AD so combat runs all the way past 30s to 45s
    let mut tank_b = base_unit(Role::Tank, 1_000_000.0, 10.0, 1.0, 1);
    tank_b.armor = 200.0;
    let blue = snap
        .add_unit(1, Team::Blue, Role::Tank, TileId::new(4, 3).unwrap(), tank_b)
        .unwrap();
    let _red = snap
        .add_unit(2, Team::Red, Role::Tank, TileId::new(3, 3).unwrap(), tank_b)
        .unwrap();

    let mut trace = CombatTrace::new();
    let mut checked_30 = false;
    let mut checked_38 = false;
    let mut final_outcome = None;

    for _ in 0..2000 {
        if let Some(out) = step_tick(&mut snap, &reg, &cfg, Some(&mut trace)).unwrap() {
            final_outcome = Some(out);
            break;
        }
        if !checked_30 && snap.time_sec >= 30.0 {
            checked_30 = true;
            assert!(snap.overtime_stacks >= 1);
            assert!(snap.unit(blue).unwrap().computed.dmg_amp >= 0.10 - 1e-5);
        }
        if !checked_38 && snap.time_sec >= 38.0 {
            checked_38 = true;
            let u = snap.unit(blue).unwrap();
            assert!((u.computed.overtime_heal_shield_cut - 0.70).abs() < 1e-5);
            assert!((u.computed.overtime_cc_cut - 0.70).abs() < 1e-5);
        }
    }

    assert!(checked_30 && checked_38);
    let outcome = final_outcome.expect("combat must hit 45.0s hard draw");
    assert_eq!(outcome.winner, CombatWinner::Draw);
    assert!(outcome.duration_sec >= 45.0);
    assert_eq!(snap.unit(blue).unwrap().banked_mana, 0.0);

    // Verify trace_mode = true emitted valid JSON with causal events
    assert!(!trace.entries.is_empty());
    let json = trace.to_json_string();
    validate_json(&json).expect("CombatTrace JSON must be valid");
    assert!(json.contains("\"damage_hit\""));
}
