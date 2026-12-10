//! Comprehensive integration and mechanics tests for `tft-compiler` and `tft-hooks`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use tft_board::TileId;
use tft_compiler::{simulate_with_replay, CompileError, SeasonCompiler};
use tft_schema::*;
use tft_sim_core::{
    outcome_hash, run_combat, step_tick, AbilityStep, CombatWinner, DamageSourceTag, DamageType,
    HitSnapshot, PreShieldInterceptorKind, TargetSelector, UnitId, MAX_ABILITY_STEPS,
};

fn workspace_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("s19_19.1b")
}

fn minimal_manifest() -> Manifest {
    let mut roles = BTreeMap::new();
    roles.insert(
        RoleKey::Tank,
        RoleConfig {
            mana_on_attack: 5.0,
            mana_per_sec: 0.0,
            pre_mit_mana: 0.01,
            post_mit_mana: 0.03,
            target_priority: 3,
            stage_scaling_as: BTreeMap::new(),
            non_target_damage_reduction: None,
            combat_start_buffs: vec![StatModifierDef {
                stat: StatKindDef::ArmorFlat,
                value: 5.0,
            }],
        },
    );
    let mut fighter_as = BTreeMap::new();
    fighter_as.insert(2, 0.05);
    fighter_as.insert(3, 0.10);
    fighter_as.insert(4, 0.20);
    fighter_as.insert(5, 0.30);
    fighter_as.insert(6, 0.30);
    roles.insert(
        RoleKey::Fighter,
        RoleConfig {
            mana_on_attack: 10.0,
            mana_per_sec: 0.0,
            pre_mit_mana: 0.0,
            post_mit_mana: 0.0,
            target_priority: 2,
            stage_scaling_as: fighter_as,
            non_target_damage_reduction: None,
            combat_start_buffs: vec![],
        },
    );
    roles.insert(
        RoleKey::Assassin,
        RoleConfig {
            mana_on_attack: 10.0,
            mana_per_sec: 0.0,
            pre_mit_mana: 0.0,
            post_mit_mana: 0.0,
            target_priority: 1,
            stage_scaling_as: BTreeMap::new(),
            non_target_damage_reduction: Some(0.15),
            combat_start_buffs: vec![],
        },
    );
    roles.insert(
        RoleKey::Marksman,
        RoleConfig {
            mana_on_attack: 10.0,
            mana_per_sec: 0.0,
            pre_mit_mana: 0.0,
            post_mit_mana: 0.0,
            target_priority: 2,
            stage_scaling_as: BTreeMap::new(),
            non_target_damage_reduction: None,
            combat_start_buffs: vec![],
        },
    );
    roles.insert(
        RoleKey::Caster,
        RoleConfig {
            mana_on_attack: 7.0,
            mana_per_sec: 2.0,
            pre_mit_mana: 0.0,
            post_mit_mana: 0.0,
            target_priority: 2,
            stage_scaling_as: BTreeMap::new(),
            non_target_damage_reduction: None,
            combat_start_buffs: vec![],
        },
    );
    roles.insert(
        RoleKey::Specialist,
        RoleConfig {
            mana_on_attack: 0.0,
            mana_per_sec: 0.0,
            pre_mit_mana: 0.0,
            post_mit_mana: 0.0,
            target_priority: 2,
            stage_scaling_as: BTreeMap::new(),
            non_target_damage_reduction: None,
            combat_start_buffs: vec![],
        },
    );

    Manifest {
        set_id: "TEST".into(),
        patch: "19.1b".into(),
        board: BoardConfig {
            rows: 8,
            cols: 7,
            base_move_sec_per_hex: 0.45,
        },
        overtime: OvertimeConfig::default(),
        roles,
    }
}

fn make_champ(id: &str, role: RoleKey, traits: &[&str], spell: SpellDef) -> ChampionDef {
    ChampionDef {
        id: id.into(),
        name: id.into(),
        cost: 3,
        fidelity: Fidelity::Exact,
        role,
        traits: traits.iter().map(|s| (*s).to_string()).collect(),
        unlock_condition: None,
        stats: ChampionStats {
            hp: vec![1000.0, 1800.0, 3200.0],
            ad: vec![60.0, 90.0, 135.0],
            base_ap: 100.0,
            armor: 40.0,
            mr: 40.0,
            attack_speed: 0.80,
            attack_windup_ratio: 0.25,
            range_hex: if matches!(role, RoleKey::Caster | RoleKey::Marksman) {
                4
            } else {
                1
            },
            aa_damage_type: DamageTypeDef::Physical,
            aa_projectile_speed_hex: if matches!(role, RoleKey::Caster | RoleKey::Marksman) {
                Some(12.0)
            } else {
                None
            },
            crit_rate: 0.25,
            start_mana: 0.0,
            max_mana: 60.0,
        },
        spell,
        innate_modifiers: vec![],
        passives: vec![],
    }
}

fn simple_spell() -> SpellDef {
    let mut vars = BTreeMap::new();
    vars.insert("dmg".into(), vec![150.0, 225.0, 350.0]);
    SpellDef {
        name: "Bolt".into(),
        mana_lock_sec: 0.8,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicyDef::Continue,
        can_spell_crit: false,
        vars,
        steps: vec![AbilityStepDef::DealDamage {
            target: TargetSelectorDef::CurrentTarget,
            damage_type: DamageTypeDef::Magic,
            source_tag: DamageSourceTagDef::Spell,
            formula: vec![FormulaTerm {
                var: Some("dmg".into()),
                literal: None,
                scale: FormulaScale::ApPct,
            }],
            can_crit: None,
            execute_threshold: None,
            on_kill_inc_reg: None,
            effect_tag: None,
        }],
    }
}

fn build_synthetic_datapack() -> SeasonDataPack {
    let mut sk_vars = BTreeMap::new();
    sk_vars.insert("dash_pass_dmg".into(), vec![120.0, 180.0, 500.0]);
    sk_vars.insert("strike_ad_ratio".into(), vec![1.65, 1.75, 4.50]);
    sk_vars.insert("mana_per_kill".into(), vec![20.0, 20.0, 60.0]);
    sk_vars.insert("ap_ratio_shield".into(), vec![1.5, 2.0, 3.0]);

    let skirmisher_spell = SpellDef {
        name: "TripleDashSlash".into(),
        mana_lock_sec: 1.0,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicyDef::Continue,
        can_spell_crit: false,
        vars: sk_vars,
        steps: vec![
            AbilityStepDef::SetNumReg {
                reg: 0,
                value: ValueRef::Literal(0.0),
            },
            AbilityStepDef::DashBehindTarget {
                target: TargetSelectorDef::CurrentTarget,
                speed_hex_per_sec: 18.0,
                on_pass_enemy: vec![AbilityStepDef::DealDamage {
                    target: TargetSelectorDef::CurrentTarget,
                    damage_type: DamageTypeDef::Physical,
                    source_tag: DamageSourceTagDef::Spell,
                    formula: vec![FormulaTerm {
                        var: Some("dash_pass_dmg".into()),
                        literal: None,
                        scale: FormulaScale::ApPct,
                    }],
                    can_crit: None,
                    execute_threshold: None,
                    on_kill_inc_reg: Some(0),
                    effect_tag: Some("dash_pass".into()),
                }],
            },
            AbilityStepDef::RepeatSteps {
                times: 3,
                interval_sec: 0.20,
                body: vec![
                    AbilityStepDef::SelectTarget {
                        selector: TargetSelectorDef::NearestEnemy,
                        save_unit_reg: 0,
                    },
                    AbilityStepDef::DealDamage {
                        target: TargetSelectorDef::UnitReg(0),
                        damage_type: DamageTypeDef::Physical,
                        source_tag: DamageSourceTagDef::Spell,
                        formula: vec![FormulaTerm {
                            var: Some("strike_ad_ratio".into()),
                            literal: None,
                            scale: FormulaScale::AdRatio,
                        }],
                        can_crit: None,
                        execute_threshold: None,
                        on_kill_inc_reg: Some(0),
                        effect_tag: None,
                    },
                ],
            },
            AbilityStepDef::ApplyShield {
                target: TargetSelectorDef::SelfUnit,
                base: ValueRef::Literal(50.0),
                max_hp_ratio: ValueRef::Literal(0.0),
                ap_ratio: ValueRef::Literal(0.0),
                ad_ratio: ValueRef::Literal(0.0),
                formula: vec![FormulaTerm {
                    var: Some("ap_ratio_shield".into()),
                    literal: None,
                    scale: FormulaScale::ApRatio,
                }],
                duration_sec: ValueRef::Literal(4.0),
                effect_tag: Some("skirmisher_shield".into()),
            },
            AbilityStepDef::GrantManaFromReg {
                target: TargetSelectorDef::SelfUnit,
                reg: 0,
                multiply_var: "mana_per_kill".into(),
                apply_mana_amp: true,
            },
            AbilityStepDef::InvokeCombatHook {
                hook_name: "permanent_stack_on_cast".into(),
                vars: BTreeMap::new(),
            },
        ],
    };

    let mut zone_vars = BTreeMap::new();
    zone_vars.insert("tick_dmg".into(), vec![40.0, 60.0, 100.0]);
    let zone_caster_spell = SpellDef {
        name: "ArcaneZone".into(),
        mana_lock_sec: 0.5,
        lock_move: true,
        lock_attack: true,
        cc_policy: CcInterruptPolicyDef::Continue,
        can_spell_crit: false,
        vars: zone_vars,
        steps: vec![AbilityStepDef::SpawnZone {
            target: TargetSelectorDef::CurrentTarget,
            radius_hex: 2.0,
            duration_sec: ValueRef::Literal(3.0),
            tick_interval_sec: 0.1,
            damage_type: DamageTypeDef::Magic,
            source_tag: DamageSourceTagDef::Spell,
            formula: vec![FormulaTerm {
                var: Some("tick_dmg".into()),
                literal: None,
                scale: FormulaScale::ApPct,
            }],
            can_crit: None,
            is_friendly: false,
            effect_tag: Some("arcane_zone".into()),
        }],
    };

    let champions = vec![
        make_champ("FighterA", RoleKey::Fighter, &["KDA"], skirmisher_spell),
        make_champ("TankA", RoleKey::Tank, &["Vanguard"], simple_spell()),
        make_champ("AssassinA", RoleKey::Assassin, &["KDA"], simple_spell()),
        make_champ("CasterA", RoleKey::Caster, &["Arcanist"], zone_caster_spell),
        make_champ("MarksmanA", RoleKey::Marksman, &["Arcanist"], simple_spell()),
    ];

    let items = vec![
        ItemDef {
            id: "Item_KdaEmblem".into(),
            name: "KDA Emblem".into(),
            category: ItemCategory::Emblem,
            fidelity: Fidelity::Exact,
            unique: true,
            recipe: None,
            grants_trait: Some("KDA".into()),
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::MaxHpFlat,
                value: 150.0,
            }],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_JG".into(),
            name: "Jeweled Gauntlet".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![
                StatModifierDef {
                    stat: StatKindDef::ApFlat,
                    value: 35.0,
                },
                StatModifierDef {
                    stat: StatKindDef::CritRateFlat,
                    value: 0.35,
                },
                StatModifierDef {
                    stat: StatKindDef::SpellCritSource,
                    value: 1.0,
                },
            ],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_IE".into(),
            name: "Infinity Edge".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![
                StatModifierDef {
                    stat: StatKindDef::AdPct,
                    value: 0.35,
                },
                StatModifierDef {
                    stat: StatKindDef::CritRateFlat,
                    value: 0.35,
                },
                StatModifierDef {
                    stat: StatKindDef::SpellCritSource,
                    value: 1.0,
                },
            ],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_Deathcap".into(),
            name: "Rabadon's Deathcap".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![
                StatModifierDef {
                    stat: StatKindDef::ApFlat,
                    value: 50.0,
                },
                StatModifierDef {
                    stat: StatKindDef::AllSourceApAmp,
                    value: 0.15,
                },
            ],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_Crownguard".into(),
            name: "Crownguard".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::HealShieldPowerFlat,
                value: 0.20,
            }],
            triggers: vec![TriggerDefSchema {
                id: Some("cg_start_shield".into()),
                event: TriggerEventDef::OnCombatStart,
                icd: None,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                actions: vec![TriggerActionDef::ApplyShield {
                    target: TriggerTargetDef::SelfUnit,
                    effect_tag: Some("cg_shield".into()),
                    base: 0.0,
                    max_hp_ratio: 0.25,
                    ap_ratio: 0.0,
                    duration_sec: 8.0,
                }],
            }],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_BT".into(),
            name: "Bloodthirster".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::OmnivampFlat,
                value: 0.20,
            }],
            triggers: vec![TriggerDefSchema {
                id: Some("bt_lifeline".into()),
                event: TriggerEventDef::OnHpBelowRatio { ratio: 0.50 },
                icd: None,
                max_fires: 1,
                source_filter: None,
                damage_type_filter: None,
                actions: vec![
                    TriggerActionDef::ApplyShield {
                        target: TriggerTargetDef::SelfUnit,
                        effect_tag: Some("bt_shield".into()),
                        base: 0.0,
                        max_hp_ratio: 0.25,
                        ap_ratio: 0.0,
                        duration_sec: 5.0,
                    },
                    TriggerActionDef::ApplyBuff {
                        target: TriggerTargetDef::SelfUnit,
                        effect_tag: Some("bt_bonus_vamp".into()),
                        policy: StackingPolicyDef::RefreshDuration,
                        kind: BuffKindDef::Stat {
                            stat: StatKindDef::OmnivampFlat,
                            value: ValueRef::Literal(0.15),
                        },
                        duration_sec: 99.0,
                    },
                ],
            }],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_BlightedJewel".into(),
            name: "Blighted Jewel".into(),
            category: ItemCategory::Artifact,
            fidelity: Fidelity::Exact,
            unique: true,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::ApFlat,
                value: 40.0,
            }],
            triggers: vec![TriggerDefSchema {
                id: Some("blighted_shred".into()),
                event: TriggerEventDef::OnDamageDealt,
                icd: Some(IcdDef {
                    for_periodic_only: true,
                    duration_sec: 0.5,
                }),
                max_fires: 0,
                source_filter: Some(DamageSourceTagDef::Spell),
                damage_type_filter: Some(DamageTypeDef::Magic),
                actions: vec![
                    TriggerActionDef::ApplyBuff {
                        target: TriggerTargetDef::EventOther,
                        effect_tag: Some("blighted_mr_shred".into()),
                        policy: StackingPolicyDef::StackCount {
                            max: 25,
                            refresh: false,
                        },
                        kind: BuffKindDef::Stat {
                            stat: StatKindDef::MrFlatShred,
                            value: ValueRef::Literal(4.0),
                        },
                        duration_sec: 99.0,
                    },
                    TriggerActionDef::GrantMana {
                        target: TriggerTargetDef::SelfUnit,
                        amount: 5.0,
                        apply_mana_amp: true,
                    },
                ],
            }],
            interceptors: vec![],
        },
        ItemDef {
            id: "Item_DeathsDefiance".into(),
            name: "Death's Defiance".into(),
            category: ItemCategory::Artifact,
            fidelity: Fidelity::Exact,
            unique: true,
            recipe: None,
            grants_trait: None,
            modifiers: vec![],
            triggers: vec![],
            interceptors: vec![InterceptorDefSchema::DeathsDefiance {
                ratio: 0.50,
                bleed_duration_sec: 4.0,
            }],
        },
        ItemDef {
            id: "Item_SoulLink".into(),
            name: "Soul Link".into(),
            category: ItemCategory::Artifact,
            fidelity: Fidelity::Exact,
            unique: true,
            recipe: None,
            grants_trait: None,
            modifiers: vec![],
            triggers: vec![],
            interceptors: vec![InterceptorDefSchema::DamageRedirect {
                ratio: 0.25,
                partner_selector: Some("NearestAlly".into()),
            }],
        },
    ];

    let traits_and_augments = TraitsAndAugmentsFile {
        traits: vec![
            TraitDef {
                id: "KDA".into(),
                name: "K/DA".into(),
                fidelity: Fidelity::Exact,
                breakpoints: vec![TraitBreakpointDef {
                    min_units: 3,
                    target_scope: TargetScope::AllAllies,
                    holder_multiplier: 2.0,
                    modifiers: vec![
                        StatModifierDef {
                            stat: StatKindDef::MaxHpPct,
                            value: 0.10,
                        },
                        StatModifierDef {
                            stat: StatKindDef::ApFlat,
                            value: 10.0,
                        },
                    ],
                    triggers: vec![],
                    macro_hooks: vec![],
                }],
            },
            TraitDef {
                id: "Vanguard".into(),
                name: "Vanguard".into(),
                fidelity: Fidelity::Exact,
                breakpoints: vec![TraitBreakpointDef {
                    min_units: 2,
                    target_scope: TargetScope::TraitHolders,
                    holder_multiplier: 1.0,
                    modifiers: vec![StatModifierDef {
                        stat: StatKindDef::ArmorFlat,
                        value: 30.0,
                    }],
                    triggers: vec![],
                    macro_hooks: vec![],
                }],
            },
            TraitDef {
                id: "Arcanist".into(),
                name: "Arcanist".into(),
                fidelity: Fidelity::Exact,
                breakpoints: vec![TraitBreakpointDef {
                    min_units: 2,
                    target_scope: TargetScope::AllAllies,
                    holder_multiplier: 1.5,
                    modifiers: vec![StatModifierDef {
                        stat: StatKindDef::ApFlat,
                        value: 20.0,
                    }],
                    triggers: vec![],
                    macro_hooks: vec![],
                }],
            },
        ],
        augments: vec![
            AugmentDef {
                id: "Aug_JeweledLotus".into(),
                name: "Jeweled Lotus".into(),
                tier: AugmentTier::Prismatic,
                kind: AugmentKind::Combat,
                fidelity: Fidelity::Exact,
                target_scope: TargetScope::AllAllies,
                modifiers: vec![StatModifierDef {
                    stat: StatKindDef::SpellCritSource,
                    value: 1.0,
                }],
                triggers: vec![],
                macro_hooks: vec![],
            },
            AugmentDef {
                id: "Aug_PandorasBench".into(),
                name: "Pandora's Bench".into(),
                tier: AugmentTier::Silver,
                kind: AugmentKind::Economy,
                fidelity: Fidelity::Exact,
                target_scope: TargetScope::AllAllies,
                modifiers: vec![],
                triggers: vec![],
                macro_hooks: vec![MacroTriggerDef::OnBenchEndTurn {
                    reroll_bench_same_cost: true,
                    hook_name: None,
                    vars: BTreeMap::new(),
                }],
            },
        ],
    };

    SeasonDataPack {
        manifest: minimal_manifest(),
        champions,
        items,
        traits_and_augments,
        macro_rules: None,
    }
}

fn placement(id: &str, star: u8, row: u8, col: u8, items: &[&str]) -> UnitPlacement {
    UnitPlacement {
        champion_id: id.into(),
        star,
        row,
        col,
        items: items.iter().map(|s| (*s).to_string()).collect(),
        permanent_stacks: 0,
        is_player_local_coords: true,
        extra_traits: vec![],
    }
}

#[test]
fn role_passives_fighter_stage_as_assassin_non_target_dr_and_combat_start_buffs() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    // Stage 4: Fighter gets +0.20 AsPct permanent buff; Tank gets +5 ArmorFlat combat_start_buff;
    // Assassin gets 0.15 non_target_dr.
    let matchup_s4 = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 1,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("FighterA", 1, 0, 2, &[]),
                placement("TankA", 1, 0, 3, &[]),
                placement("AssassinA", 1, 0, 4, &[]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };

    let compiled_s4 = compiler.compile_matchup(&matchup_s4).unwrap();
    let fighter = &compiled_s4.snapshot.units[0];
    let tank = &compiled_s4.snapshot.units[1];
    let assassin = &compiled_s4.snapshot.units[2];

    // Fighter base AS is 0.80 -> stage 4 (+20% AS) = 0.96, folded inline into `static_mods` (0 static buffs)!
    assert!(compiled_s4.snapshot.buffs.is_empty());
    assert!((fighter.computed.attack_speed - 0.80 * 1.20).abs() < 1e-5);
    assert!((fighter.static_mods.as_pct - 0.20).abs() < 1e-6);

    // Tank role combat_start_buffs (+5 ArmorFlat) folded inline into `static_mods` -> 40 + 5 = 45 armor.
    assert!((tank.computed.armor - 45.0).abs() < 1e-5);
    assert!((tank.static_mods.armor_flat - 5.0).abs() < 1e-6);

    // Assassin non_target_dr = 0.15
    assert!((assassin.base.non_target_dr - 0.15).abs() < 1e-6);

    // Stage 7 picks highest stage key <= 7 (stage 6 -> +0.30 AS).
    let mut matchup_s7 = matchup_s4;
    matchup_s7.stage = 7;
    let compiled_s7 = compiler.compile_matchup(&matchup_s7).unwrap();
    assert!((compiled_s7.snapshot.units[0].computed.attack_speed - 0.80 * 1.30).abs() < 1e-5);
}

#[test]
fn trait_holder_multiplier_premultiplication_and_emblem_grant() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    // Blue has 2 innate KDA units (FighterA, AssassinA) + TankA wearing KDA Emblem (3rd KDA!)
    // + MarksmanA (non-KDA ally). KDA 3 is AllAllies (+10% HP, +10 AP) with holder_multiplier = 2.0!
    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 2,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("FighterA", 1, 0, 1, &[]),
                placement("AssassinA", 1, 0, 2, &[]),
                placement("TankA", 1, 0, 3, &["Item_KdaEmblem"]),
                placement("MarksmanA", 1, 3, 0, &[]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    let fighter = &compiled.snapshot.units[0];
    let assassin = &compiled.snapshot.units[1];
    let tank_emblem = &compiled.snapshot.units[2];
    let marksman = &compiled.snapshot.units[3];

    // KDA holders (including Emblem wearer!) get 2.0x = +20 AP (120 AP) & +20% max HP.
    assert!((fighter.computed.ap - 120.0).abs() < 1e-4);
    assert!((fighter.computed.max_hp - 1200.0).abs() < 1e-3);
    assert!((assassin.computed.ap - 120.0).abs() < 1e-4);
    // TankA base 1000 + Emblem 150 flat = 1150, * 1.20 = 1380 max HP!
    assert!((tank_emblem.computed.ap - 120.0).abs() < 1e-4);
    assert!((tank_emblem.computed.max_hp - 1380.0).abs() < 1e-3);
    assert!(compiled.units_meta[2].traits.contains(&"KDA".to_string()));

    // Non-KDA ally (MarksmanA) gets 1.0x = +10 AP (110 AP) & +10% max HP (1100).
    assert!((marksman.computed.ap - 110.0).abs() < 1e-4);
    assert!((marksman.computed.max_hp - 1100.0).abs() < 1e-3);
}

#[test]
fn multi_source_spell_crit_grants_ten_pct_crit_mult_per_extra_source() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    // Blue has JeweledLotus augment (+1 SpellCritSource to all allies):
    // - unit 0: no spell-crit items -> 1 source -> extra_spell_crit_mult = 0.0
    // - unit 1: JG (+1) -> 2 sources -> extra_spell_crit_mult = 0.10
    // - unit 2: JG (+1) + IE (+1) -> 3 sources -> extra_spell_crit_mult = 0.20
    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 3,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec!["Aug_JeweledLotus".into(), "Aug_PandorasBench".into()],
            units: vec![
                placement("CasterA", 1, 3, 0, &[]),
                placement("MarksmanA", 1, 3, 2, &["Item_JG"]),
                placement("FighterA", 1, 0, 2, &["Item_JG", "Item_IE"]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    assert_eq!(compiled.snapshot.units[0].computed.spell_crit_sources, 1);
    assert!((compiled.snapshot.units[0].computed.extra_spell_crit_mult - 0.0).abs() < 1e-6);

    assert_eq!(compiled.snapshot.units[1].computed.spell_crit_sources, 2);
    assert!((compiled.snapshot.units[1].computed.extra_spell_crit_mult - 0.10).abs() < 1e-6);

    assert_eq!(compiled.snapshot.units[2].computed.spell_crit_sources, 3);
    assert!((compiled.snapshot.units[2].computed.extra_spell_crit_mult - 0.20).abs() < 1e-6);

    // Non-combat economy augment Pandora's Bench carried into macro_hooks!
    assert_eq!(compiled.macro_hooks.blue.len(), 1);
    assert_eq!(compiled.macro_hooks.blue[0].source_id, "Aug_PandorasBench");
}

#[test]
fn item_deathcap_all_source_ap_amp_both_scopes() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let mut matchup_dc = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 10,
        stage: 4,
        sim_config_overrides: Some(SimConfigOverrides {
            stat_amp_scope: Some(StatAmpScopeDef::TotalIncludingBase),
            ..Default::default()
        }),
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("CasterA", 1, 3, 0, &["Item_Deathcap"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };
    {
        let c_total = compiler.compile_matchup(&matchup_dc).unwrap();
        assert!((c_total.snapshot.units[0].computed.ap - 172.5).abs() < 1e-4);
    }

    matchup_dc.sim_config_overrides = Some(SimConfigOverrides {
        stat_amp_scope: Some(StatAmpScopeDef::BonusOnly),
        ..Default::default()
    });
    let c_bonus = compiler.compile_matchup(&matchup_dc).unwrap();
    assert!((c_bonus.snapshot.units[0].computed.ap - 157.5).abs() < 1e-4);
}

#[test]
fn item_crownguard_heal_shield_power_amplifies_shield() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let matchup_cg = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 11,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &["Item_Crownguard"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("MarksmanA", 1, 3, 3, &[])],
            ..Default::default()
        },
    };
    let mut c_cg = compiler.compile_matchup(&matchup_cg).unwrap();
    assert!((c_cg.snapshot.units[0].computed.heal_shield_power - 0.20).abs() < 1e-6);
    step_tick(&mut c_cg.snapshot, &c_cg.registry, &c_cg.config, None).unwrap();
    // Base HP = 1000, 25% = 250, * 1.20 HealShieldPower = 300.0 shield!
    assert!((c_cg.snapshot.units[0].shielding_done - 300.0).abs() < 1e-3);
}

#[test]
fn item_bloodthirster_50pct_lifeline_shield_and_bonus_omnivamp() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let matchup_bt = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 12,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &["Item_BT"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("FighterA", 3, 0, 3, &[])],
            ..Default::default()
        },
    };
    let mut c_bt = compiler.compile_matchup(&matchup_bt).unwrap();
    assert!((c_bt.snapshot.units[0].computed.omnivamp - 0.20).abs() < 1e-6);
    let mut triggered_bt = false;
    for _ in 0..300 {
        if step_tick(&mut c_bt.snapshot, &c_bt.registry, &c_bt.config, None)
            .unwrap()
            .is_some()
        {
            break;
        }
        if c_bt.snapshot.units[0].shielding_done >= 249.0 {
            assert!(
                (c_bt.snapshot.units[0].computed.omnivamp - 0.35).abs() < 1e-4,
                "expected BT lifeline +15% omnivamp (total 0.35), got {}",
                c_bt.snapshot.units[0].computed.omnivamp
            );
            triggered_bt = true;
            break;
        }
    }
    assert!(triggered_bt, "Bloodthirster 50% lifeline should trigger");
}

#[test]
fn item_deaths_defiance_bleed_and_damage_redirect_interceptors() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let matchup_dd = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 13,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("TankA", 1, 0, 3, &["Item_DeathsDefiance"]),
                placement("FighterA", 1, 0, 4, &["Item_SoulLink"]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };
    let mut c_dd = compiler.compile_matchup(&matchup_dd).unwrap();
    assert!(matches!(
        c_dd.snapshot.units[0].interceptors[0].kind,
        PreShieldInterceptorKind::DeathsDefiance {
            ratio,
            bleed_duration_sec
        } if (ratio - 0.50).abs() < 1e-6 && (bleed_duration_sec - 4.0).abs() < 1e-6
    ));
    assert!(matches!(
        c_dd.snapshot.units[1].interceptors[0].kind,
        PreShieldInterceptorKind::DamageRedirect { partner, ratio }
        if partner == UnitId(0) && (ratio - 0.25).abs() < 1e-6
    ));

    let hit = HitSnapshot {
        attacker_id: UnitId(2),
        attacker_team: tft_sim_core::Team::Red,
        effect_id: tft_sim_core::EffectId(1),
        damage_type: DamageType::Physical,
        source_tag: DamageSourceTag::Spell,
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
        primary_target: Some(UnitId(0)),
        on_kill_reg: None,
    };
    let out = tft_sim_core::combat_math::resolve_damage_application(
        &mut c_dd.snapshot,
        UnitId(0),
        &hit,
        &c_dd.config,
    );
    assert!((c_dd.snapshot.units[0].bleed_pool - out.d_post * 0.5).abs() < 1e-3);
    assert!((out.hp_damage - out.d_post * 0.5).abs() < 1e-3);
}

#[test]
fn item_blighted_jewel_periodic_icd_throttles_zone_ticks_and_fires_all_sibling_actions() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let matchup_bj = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 14,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("CasterA", 1, 0, 3, &["Item_BlightedJewel"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 3, 0, 3, &[])],
            ..Default::default()
        },
    };
    let mut c_bj = compiler.compile_matchup(&matchup_bj).unwrap();
    c_bj.snapshot.units[0].current_mana = c_bj.snapshot.units[0].base.max_mana;
    for _ in 0..30 {
        if step_tick(&mut c_bj.snapshot, &c_bj.registry, &c_bj.config, None)
            .unwrap()
            .is_some()
        {
            break;
        }
    }
    let mr_shred = c_bj.snapshot.units[1].computed.mr_flat_shred;
    assert!(
        (4.0..=12.0).contains(&mr_shred),
        "expected Blighted Jewel 0.5s periodic ICD to produce 1..=3 stacks (4..=12 MR shred) in 1s, got {mr_shred}"
    );
    assert!(
        c_bj.snapshot.units[0].trigger_fire_counts[0] >= 1
            && c_bj.snapshot.units[0].trigger_fire_counts[1] >= 1,
        "both sibling actions of Blighted Jewel must fire independently under periodic ICD: counts={:?}",
        &c_bj.snapshot.units[0].trigger_fire_counts[..2]
    );
}

#[test]
fn repeat_steps_dash_behind_formula_scaling_hook_and_step_limit_error() {
    let pack = build_synthetic_datapack();
    let compiler = SeasonCompiler::new(pack.clone()).unwrap();

    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 20,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("FighterA", 2, 0, 2, &[])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 2, &[])],
            ..Default::default()
        },
    };
    let compiled = compiler.compile_matchup(&matchup).unwrap();
    let prog_id = compiled.snapshot.units[0].spell_program.unwrap();
    let prog = compiled.registry.get_program(prog_id).unwrap();

    // Expected flattened steps for FighterA (2*):
    // 0: SetNumReg(0, 0.0)
    // 1: DashBehindTarget (pass_formula.ap_ratio == 180.0 from ApPct!)
    // 2: SelectTarget(NearestEnemy, save_unit_reg=0)
    // 3: DealDamage(UnitReg(0), ad_ratio=1.75)
    // 4: Wait(0.20)
    // 5: JumpBack { target_pc: 2, counter_idx: 0, max_iters: 3 }
    // 6: ApplyShield { base: 50.0, ap_ratio: 200.0 (2.0 * 100.0 from ApRatio!) }
    // 7: GrantManaFromReg { reg: 0, mana_per_count: 20.0 }
    // 8: InvokeCombatHook { hook_id: HOOK_PERMANENT_STACK_ON_CAST }
    assert_eq!(prog.steps.len(), 9);
    assert!(matches!(
        prog.steps[1],
        AbilityStep::DashBehindTarget {
            pass_formula,
            on_kill_inc_reg: Some(0),
            ..
        } if (pass_formula.ap_ratio - 180.0).abs() < 1e-5
    ));
    assert!(matches!(
        prog.steps[2],
        AbilityStep::SelectTarget {
            selector: TargetSelector::NearestEnemy,
            save_unit_reg: 0
        }
    ));
    assert!(matches!(
        prog.steps[3],
        AbilityStep::DealDamage {
            target: TargetSelector::UnitReg(0),
            formula,
            ..
        } if (formula.ad_ratio - 1.75).abs() < 1e-5
    ));
    assert!(matches!(
        prog.steps[4],
        AbilityStep::Wait { duration_sec } if (duration_sec - 0.20).abs() < 1e-5
    ));
    assert!(matches!(
        prog.steps[5],
        AbilityStep::JumpBack {
            target_pc: 2,
            counter_idx: 0,
            max_iters: 3
        }
    ));
    assert!(matches!(
        prog.steps[6],
        AbilityStep::ApplyShield {
            base,
            ap_ratio,
            ..
        } if (base - 50.0).abs() < 1e-5 && (ap_ratio - 200.0).abs() < 1e-4
    ));
    assert!(matches!(
        prog.steps[8],
        AbilityStep::InvokeCombatHook { hook_id, .. }
        if hook_id == tft_hooks::HOOK_PERMANENT_STACK_ON_CAST
    ));

    // Verify MAX_ABILITY_STEPS overflow returns explicit CompileError::SpellStepLimitExceeded.
    let mut big_pack = pack.clone();
    big_pack.champions[1].spell.steps = (0..(MAX_ABILITY_STEPS + 1))
        .map(|_| AbilityStepDef::Wait {
            duration_sec: ValueRef::Literal(0.05),
        })
        .collect();
    let big_compiler = SeasonCompiler::new(big_pack).unwrap();
    let err = big_compiler.compile_matchup(&matchup).err().unwrap();
    assert!(matches!(err, CompileError::SpellStepLimitExceeded { .. }));

    // Verify unknown combat hook returns CompileError::UnknownCombatHook.
    let mut bad_hook_pack = pack;
    bad_hook_pack.champions[1].spell.steps = vec![AbilityStepDef::InvokeCombatHook {
        hook_name: "definitely_missing_hook".into(),
        vars: BTreeMap::new(),
    }];
    let bad_hook_compiler = SeasonCompiler::new(bad_hook_pack).unwrap();
    let err = bad_hook_compiler.compile_matchup(&matchup).err().unwrap();
    assert!(matches!(err, CompileError::UnknownCombatHook { .. }));
}

#[test]
fn red_180_degree_mirroring_and_replay_determinism() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    let matchup = MatchupFile {
        schema_version: 1,
        name: Some("Mirror Test".into()),
        description: None,
        patch: "19.1b".into(),
        seed: 4242,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: Some("Blue".into()),
            augments: vec![],
            units: vec![
                placement("TankA", 2, 0, 1, &["Item_Crownguard"]),
                placement("FighterA", 2, 1, 5, &["Item_BT"]),
                placement("CasterA", 2, 3, 0, &["Item_Deathcap"]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: Some("Red".into()),
            augments: vec![],
            units: vec![
                placement("TankA", 2, 0, 1, &["Item_Crownguard"]),
                placement("FighterA", 2, 1, 5, &["Item_BT"]),
                placement("CasterA", 2, 3, 0, &["Item_Deathcap"]),
            ],
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    for i in 0..3 {
        let blue_tile = compiled.snapshot.units[i].reserved_tile;
        let red_tile = compiled.snapshot.units[3 + i].reserved_tile;
        assert_eq!(red_tile, blue_tile.mirror());
        assert!(blue_tile.is_blue_side());
        assert!(red_tile.is_red_side());
    }

    // Check exact 180-degree concrete coordinates for (0, 1) and (3, 0):
    assert_eq!(
        compiled.snapshot.units[0].reserved_tile,
        TileId::new(4, 1).unwrap()
    );
    assert_eq!(
        compiled.snapshot.units[3].reserved_tile,
        TileId::new(3, 5).unwrap()
    );
    assert_eq!(
        compiled.snapshot.units[2].reserved_tile,
        TileId::new(7, 0).unwrap()
    );
    assert_eq!(
        compiled.snapshot.units[5].reserved_tile,
        TileId::new(0, 6).unwrap()
    );

    // Run simulate_with_replay twice and verify bit-identical ReplayRecording + outcome_hash.
    let (out1, rep1) = simulate_with_replay(&compiled).unwrap();
    let (out2, rep2) = simulate_with_replay(&compiled).unwrap();
    assert_eq!(outcome_hash(&out1), outcome_hash(&out2));
    assert_eq!(rep1, rep2);
    assert!(rep1.frames.len() > 5);
    assert_eq!(rep1.frames[0].tick, 0);
    assert!(!rep1.events.is_empty());
    assert_eq!(
        rep1.outcome.outcome_hash,
        format!("0x{:016x}", outcome_hash(&out1))
    );

    // Round-trip ReplayRecording JSON cleanly through tft-schema.
    let json = serde_json::to_string(&rep1).unwrap();
    let parsed: ReplayRecording = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.frames.len(), rep1.frames.len());
    assert_eq!(parsed.outcome.outcome_hash, rep1.outcome.outcome_hash);

    // Verify fast run_combat without trace produces the exact same outcome_hash as simulate_with_replay!
    let mut fast_snap = compiled.snapshot.clone();
    let fast_out = run_combat(&mut fast_snap, &compiled.registry, &compiled.config, None).unwrap();
    assert_eq!(outcome_hash(&fast_out), outcome_hash(&out1));
}

#[test]
fn s19_datapack_all_champions_and_all_four_matchups_compile_simulate_and_replay() {
    let data_dir = workspace_data_dir();
    if !data_dir.join("manifest.json").exists() {
        return;
    }

    let compiler = SeasonCompiler::from_dir(&data_dir).unwrap();
    assert!(compiler.pack().champions.len() >= 60);

    // 1. Verify EVERY S19 champion spell compiles cleanly at 1*, 2*, and 3*.
    let mut effects = tft_compiler::EffectIdTable::new();
    for champ in &compiler.pack().champions {
        for star in 1..=3 {
            let prog = tft_compiler::compile_spell_program(champ, star, &mut effects)
                .unwrap_or_else(|e| panic!("failed compiling `{}` {star}*: {e}", champ.id));
            assert!(prog.steps.len() <= MAX_ABILITY_STEPS);
        }
    }

    // 2. Compile & simulate all 4 S19 matchups with determinism verification.
    let matchup_files = [
        "s19_stage4_fullboard.json",
        "s19_stage5_lategame_5cost.json",
        "s19_mirror_determinism.json",
        "s19_overtime_tank_clash.json",
    ];

    for file_name in matchup_files {
        let mpath = data_dir.join("matchups").join(file_name);
        let matchup = MatchupFile::load_from_file(&mpath)
            .unwrap_or_else(|e| panic!("failed loading {file_name}: {e}"));
        let compiled = compiler
            .compile_matchup(&matchup)
            .unwrap_or_else(|e| panic!("failed compiling {file_name}: {e}"));

        let out_a = compiled
            .run()
            .unwrap_or_else(|e| panic!("simulation error on {file_name}: {e}"));
        let out_b = compiled
            .run()
            .unwrap_or_else(|e| panic!("repeat simulation error on {file_name}: {e}"));
        assert_eq!(
            outcome_hash(&out_a),
            outcome_hash(&out_b),
            "determinism mismatch on {file_name}"
        );
        assert!(out_a.duration_sec > 0.0);
        assert!(matches!(
            out_a.winner,
            CombatWinner::Blue | CombatWinner::Red | CombatWinner::Draw
        ));
    }

    // 3. Export and validate full ReplayRecording JSON for `s19_stage4_fullboard.json`.
    let stage4_matchup =
        MatchupFile::load_from_file(data_dir.join("matchups").join("s19_stage4_fullboard.json"))
            .unwrap();
    let stage4_compiled = compiler.compile_matchup(&stage4_matchup).unwrap();
    let (outcome, replay) = simulate_with_replay(&stage4_compiled).unwrap();

    assert_eq!(replay.units_meta.len(), 16);
    assert!(replay.frames.len() > 30);
    assert!(!replay.events.is_empty());
    assert_eq!(
        replay.outcome.outcome_hash,
        format!("0x{:016x}", outcome_hash(&outcome))
    );

    let json = serde_json::to_string_pretty(&replay).unwrap();
    let reparsed: ReplayRecording = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed.units_meta.len(), 16);
    assert_eq!(reparsed.frames.len(), replay.frames.len());
    assert_eq!(reparsed.events.len(), replay.events.len());
    assert_eq!(reparsed.outcome, replay.outcome);

    // Ensure `SimConfig` overtime tank clash reaches a valid outcome too.
    let ot_matchup =
        MatchupFile::load_from_file(data_dir.join("matchups").join("s19_overtime_tank_clash.json"))
            .unwrap();
    let ot_compiled = compiler.compile_matchup(&ot_matchup).unwrap();
    let (_ot_out, ot_rep) = simulate_with_replay(&ot_compiled).unwrap();
    assert!(ot_rep.frames.len() > 30);
}

#[test]
fn p0_zero_static_buffs_at_tick_zero_and_buff_heavy_10v10_completes_without_overflow() {
    let data_dir = workspace_data_dir();
    if !data_dir.join("manifest.json").exists() {
        return;
    }
    let compiler = SeasonCompiler::from_dir(&data_dir).unwrap();

    // 1. S19 Stage 4 (8v8) and Stage 5 (9v9) start with ZERO static buffs in `snapshot.buffs`.
    for file_name in ["s19_stage4_fullboard.json", "s19_stage5_lategame_5cost.json"] {
        let matchup = MatchupFile::load_from_file(data_dir.join("matchups").join(file_name)).unwrap();
        let compiled = compiler.compile_matchup(&matchup).unwrap();
        assert_eq!(
            compiled.snapshot.buffs.len(),
            0,
            "{file_name} must start with 0 static buffs at tick 0 (folded into static_mods)"
        );
    }

    // 2. Buff-heavy 10v10 late-game board (Guinsoo + Titan's Resolve + Sunfire/Morello/BlightedJewel)
    //    must start with 0 buffs and finish cleanly without hitting `BudgetExceeded(FixedCapacity("buffs"))`.
    let blue_champs = [
        ("TFT19_Garen", 0, 1, &["TFT_Item_SunfireCape", "TFT_Item_TitansResolve", "TFT_Item_Crownguard"][..]),
        ("TFT19_Ekko", 0, 2, &["TFT_Item_TitansResolve", "TFT_Item_Redemption", "TFT_Item_Crownguard"]),
        ("TFT19_Alistar", 0, 3, &["TFT_Item_SunfireCape", "TFT_Item_ProtectorsVow", "TFT_Item_TitansResolve"]),
        ("TFT19_Mordekaiser", 0, 4, &["TFT_Item_Radiant_SunfireCape", "TFT_Item_TitansResolve", "TFT_Item_Bloodthirster"]),
        ("TFT19_Yorick", 0, 5, &["TFT_Item_TitansResolve", "TFT_Item_Crownguard", "TFT_Item_Redemption"]),
        ("TFT19_Kayle", 3, 0, &["TFT_Item_GuinsoosRageblade", "TFT_Item_StatikkShiv", "TFT_Item_Morellonomicon"]),
        ("TFT19_Jinx", 3, 1, &["TFT_Item_GuinsoosRageblade", "TFT_Item_LastWhisper", "TFT_Item_RedBuff"]),
        ("TFT19_Alune", 3, 2, &["TFT_Item_Artifact_BlightedJewel", "TFT_Item_ArchangelsStaff", "TFT_Item_Morellonomicon"]),
        ("TFT19_Ahri", 3, 4, &["TFT_Item_ArchangelsStaff", "TFT_Item_NashorsTooth", "TFT_Item_BlueBuff"]),
        ("TFT19_Xayah", 3, 6, &["TFT_Item_GuinsoosRageblade", "TFT_Item_TitansResolve", "TFT_Item_RunaansHurricane"]),
    ];
    let red_champs = [
        ("TFT19_Thresh", 0, 1, &["TFT_Item_SunfireCape", "TFT_Item_TitansResolve", "TFT_Item_Crownguard"][..]),
        ("TFT19_Rakan", 0, 2, &["TFT_Item_TitansResolve", "TFT_Item_Redemption", "TFT_Item_Crownguard"]),
        ("TFT19_Amumu", 0, 3, &["TFT_Item_SunfireCape", "TFT_Item_ProtectorsVow", "TFT_Item_TitansResolve"]),
        ("TFT19_Swain", 0, 4, &["TFT_Item_Radiant_SunfireCape", "TFT_Item_TitansResolve", "TFT_Item_Bloodthirster"]),
        ("TFT19_Tibbers", 0, 5, &["TFT_Item_TitansResolve", "TFT_Item_Crownguard", "TFT_Item_Redemption"]),
        ("TFT19_KaiSa", 3, 0, &["TFT_Item_GuinsoosRageblade", "TFT_Item_StatikkShiv", "TFT_Item_Morellonomicon"]),
        ("TFT19_Jhin", 3, 1, &["TFT_Item_GuinsoosRageblade", "TFT_Item_LastWhisper", "TFT_Item_RedBuff"]),
        ("TFT19_Malzahar", 3, 2, &["TFT_Item_Artifact_BlightedJewel", "TFT_Item_ArchangelsStaff", "TFT_Item_Morellonomicon"]),
        ("TFT19_Sona", 3, 4, &["TFT_Item_ArchangelsStaff", "TFT_Item_NashorsTooth", "TFT_Item_BlueBuff"]),
        ("TFT19_Draven", 3, 6, &["TFT_Item_GuinsoosRageblade", "TFT_Item_TitansResolve", "TFT_Item_RunaansHurricane"]),
    ];

    let matchup = MatchupFile {
        schema_version: 1,
        name: Some("P0 Buff-Heavy 10v10".into()),
        description: None,
        patch: "19.1b".into(),
        seed: 2026_1010,
        stage: 5,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec!["TFT19_Augment_Ascension".into(), "TFT19_Augment_TheDrop".into()],
            units: blue_champs
                .iter()
                .map(|(cid, r, c, items)| placement(cid, 2, *r, *c, items))
                .collect(),
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec!["TFT19_Augment_Ascension".into(), "TFT19_Augment_TheDrop".into()],
            units: red_champs
                .iter()
                .map(|(cid, r, c, items)| placement(cid, 2, *r, *c, items))
                .collect(),
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    assert_eq!(compiled.snapshot.buffs.len(), 0);
    for seed_offset in 0..8u64 {
        let mut snap = compiled.snapshot.clone();
        snap.match_seed = 9000 + seed_offset;
        let out = run_combat(&mut snap, &compiled.registry, &compiled.config, None)
            .unwrap_or_else(|e| panic!("10v10 buff-heavy seed {seed_offset} failed: {e}"));
        assert!(out.duration_sec > 0.0);
    }
}

#[test]
fn p1_periodic_triggers_fire_for_sunfire_archangels_and_redemption_without_taking_damage() {
    let data_dir = workspace_data_dir();
    if !data_dir.join("manifest.json").exists() {
        return;
    }
    let compiler = SeasonCompiler::from_dir(&data_dir).unwrap();

    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 101,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement(
                    "TFT19_Garen",
                    2,
                    0,
                    3,
                    &[
                        "TFT_Item_SunfireCape",
                        "TFT_Item_ArchangelsStaff",
                        "TFT_Item_Redemption",
                    ],
                ),
                placement("TFT19_Ekko", 2, 3, 0, &[]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TFT19_Amumu", 2, 0, 3, &[])],
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    let mut snap = compiled.snapshot.clone();
    // Freeze basic attacks and spell casts via huge stun on enemy + zero mana gain / stunned holder?
    // Wait: Sunfire/Archangel's/Redemption OnPeriodic timers tick in Phase 1 even if neither unit attacks!
    // Put enemy under 10s CC so holder takes ZERO damage, and disable holder attacks/casts with 10s CC too.
    snap.units[0].cc_timer = 10.0;
    snap.units[1].cc_timer = 10.0;
    snap.units[2].cc_timer = 10.0;
    // Injure ally Ekko (unit 1) so Redemption's 5.0s heal is observable.
    snap.units[1].current_hp = 500.0;
    // Give enemy Amumu (unit 2) plenty of HP so Sunfire burn ticks cleanly.
    let enemy_hp_start = snap.units[2].current_hp;
    let holder_ap_start = snap.units[0].computed.ap;

    // Step 5.5s (165 ticks at 30 Hz):
    // - SunfireCape (2.0s period) fires at t=2.0s and t=4.0s -> burns enemy!
    // - ArchangelsStaff (5.0s period) fires at t=5.0s -> +30 AP!
    // - Redemption (5.0s period) fires at t=5.0s -> heals lowest-HP ally (Ekko)!
    for _ in 0..165 {
        let _ = step_tick(&mut snap, &compiled.registry, &compiled.config, None).unwrap();
    }

    assert_eq!(snap.units[0].damage_taken, 0.0, "holder took zero damage");
    assert_eq!(snap.units[0].spell_cast_count, 0, "holder never cast");
    assert!(
        snap.units[2].current_hp < enemy_hp_start - 10.0,
        "SunfireCape OnPeriodic(2.0s) must burn enemy without holder taking damage (start={enemy_hp_start}, now={})",
        snap.units[2].current_hp
    );
    assert!(
        snap.units[0].computed.ap >= holder_ap_start + 29.9,
        "ArchangelsStaff OnPeriodic(5.0s) must grant +30 AP without casting (start={holder_ap_start}, now={})",
        snap.units[0].computed.ap
    );
    assert!(
        snap.units[1].current_hp > 500.0 + 100.0,
        "Redemption OnPeriodic(5.0s) must heal injured ally without holder taking damage (now={})",
        snap.units[1].current_hp
    );
}

#[test]
fn p1_damage_type_filter_blighted_jewel_magic_only_and_last_whisper_physical_only() {
    let data_dir = workspace_data_dir();
    if !data_dir.join("manifest.json").exists() {
        return;
    }
    let compiler = SeasonCompiler::from_dir(&data_dir).unwrap();

    // Case A: Physical spell caster (Garen) with Blighted Jewel -> Physical spell must NOT trigger Blighted Jewel!
    let m_phys_bj = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 201,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TFT19_Garen", 2, 0, 3, &["TFT_Item_Artifact_BlightedJewel"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TFT19_Amumu", 2, 0, 3, &[])],
            ..Default::default()
        },
    };
    let c_a = compiler.compile_matchup(&m_phys_bj).unwrap();
    let mut s_a = c_a.snapshot.clone();
    s_a.units[0].current_mana = s_a.units[0].base.max_mana;
    s_a.units[1].cc_timer = 5.0;
    for _ in 0..30 {
        let _ = step_tick(&mut s_a, &c_a.registry, &c_a.config, None).unwrap();
    }
    assert!(s_a.units[0].spell_cast_count >= 1);
    assert!(
        s_a.units[1].computed.mr_flat_shred.abs() < 1e-3,
        "Blighted Jewel must NOT shred MR on Physical spell/AA damage (mr_flat_shred={})",
        s_a.units[1].computed.mr_flat_shred
    );

    // Case B: Magic spell caster (Ahri) with Blighted Jewel + Last Whisper:
    // Cast immediately at full mana (before any AA fires):
    // - Ahri's Magic spell MUST trigger Blighted Jewel MR flat shred (+4.0 mr_flat_shred)
    // - Ahri's Magic spell must NOT trigger Last Whisper Armor % shred (0.0 armor_pct_shred)!
    let m_mag = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 202,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement(
                "TFT19_Ahri",
                2,
                0,
                3,
                &["TFT_Item_Artifact_BlightedJewel", "TFT_Item_LastWhisper"],
            )],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TFT19_Amumu", 2, 0, 3, &[])],
            ..Default::default()
        },
    };
    let c_b = compiler.compile_matchup(&m_mag).unwrap();
    let mut s_b = c_b.snapshot.clone();
    s_b.units[0].current_mana = s_b.units[0].base.max_mana;
    s_b.units[1].cc_timer = 5.0;
    // Step 15 ticks (0.5s): Ahri casts immediately (0.2s wait + 1-hex projectile hit) before AA lock ends (0.7s).
    for _ in 0..15 {
        let _ = step_tick(&mut s_b, &c_b.registry, &c_b.config, None).unwrap();
    }
    assert_eq!(s_b.units[0].spell_cast_count, 1);
    assert!(
        s_b.units[1].computed.mr_flat_shred >= 3.9,
        "Blighted Jewel MUST shred MR on Magic spell hit (mr_flat_shred={})",
        s_b.units[1].computed.mr_flat_shred
    );
    assert!(
        s_b.units[1].computed.armor_pct_shred.abs() < 1e-3,
        "Last Whisper must NOT shred Armor on Magic spell damage (armor_pct_shred={})",
        s_b.units[1].computed.armor_pct_shred
    );

    // Step another 45 ticks (1.5s) so Ahri lands a Physical auto-attack -> now Last Whisper MUST shred Armor!
    for _ in 0..45 {
        let _ = step_tick(&mut s_b, &c_b.registry, &c_b.config, None).unwrap();
    }
    assert!(
        s_b.units[1].computed.armor_pct_shred >= 0.29,
        "Last Whisper MUST shred Armor after Physical basic attack hits (armor_pct_shred={})",
        s_b.units[1].computed.armor_pct_shred
    );
}

#[test]
fn p1_jinx_projectile_on_kill_inc_reg_refunds_mana_after_wait() {
    let data_dir = workspace_data_dir();
    if !data_dir.join("manifest.json").exists() {
        return;
    }
    let compiler = SeasonCompiler::from_dir(&data_dir).unwrap();

    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 303,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TFT19_Jinx", 2, 3, 3, &[])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("TFT19_Amumu", 1, 0, 3, &[]),
                placement("TFT19_Garen", 2, 3, 6, &[]),
            ],
            ..Default::default()
        },
    };
    let compiled = compiler.compile_matchup(&matchup).unwrap();
    let mut snap = compiled.snapshot.clone();
    // Jinx starts at full mana; put Amumu at 10 HP so rocket kills him in flight, while Garen keeps combat alive!
    snap.units[0].current_mana = snap.units[0].base.max_mana;
    snap.units[1].current_hp = 10.0;
    snap.units[1].cc_timer = 5.0;
    snap.units[2].cc_timer = 5.0;

    // Step 36 ticks (1.2s): rocket flies 4 hexes at 15 hex/s (~0.27s), kills Amumu, increments reg[0],
    // Wait(0.45s) completes, GrantManaFromReg grants 25 mana (banked while mana_lock=1.0s, then flushed at 1.0s)!
    for _ in 0..36 {
        if step_tick(&mut snap, &compiled.registry, &compiled.config, None)
            .unwrap()
            .is_some()
        {
            break;
        }
    }

    assert!(!snap.units[1].alive, "Amumu must be killed by Jinx rocket");
    assert_eq!(snap.units[0].kills, 1);
    assert!(
        snap.units[0].current_mana + snap.units[0].banked_mana >= 25.0,
        "Jinx rocket kill must refund >= 25 mana via on_kill_inc_reg + Wait + GrantManaFromReg (mana={}, banked={})",
        snap.units[0].current_mana,
        snap.units[0].banked_mana
    );
}

#[test]
fn p1_permanent_stacks_initial_populates_and_boosts_tick_zero_ap() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();
    let mut u_zero = placement("CasterA", 1, 3, 0, &[]);
    u_zero.permanent_stacks = 0;
    let mut u_stacked = placement("CasterA", 1, 3, 2, &[]);
    u_stacked.permanent_stacks = 12;

    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 404,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![u_zero, u_stacked],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    assert_eq!(compiled.snapshot.buffs.len(), 0);
    assert_eq!(compiled.snapshot.units[0].permanent_stacks_initial, 0);
    assert_eq!(compiled.snapshot.units[1].permanent_stacks_initial, 12);
    assert!(
        (compiled.snapshot.units[1].computed.ap - compiled.snapshot.units[0].computed.ap - 72.0)
            .abs()
            < 1e-4,
        "12 permanent_stacks must grant +72 AP inline at tick 0 (base={}, stacked={})",
        compiled.snapshot.units[0].computed.ap,
        compiled.snapshot.units[1].computed.ap
    );
}

#[test]
fn p1_invoke_combat_hook_json_vars_control_hook_parameters() {
    let mut pack = build_synthetic_datapack();
    let mut vars = BTreeMap::new();
    vars.insert("ap_step".into(), vec![15.0, 20.0, 30.0]);
    let mut hook_vars = BTreeMap::new();
    hook_vars.insert("ap_per_stack".into(), ValueRef::Var { var: "ap_step".into() });
    hook_vars.insert("max_stacks".into(), ValueRef::Literal(50.0));
    hook_vars.insert("stack_delta".into(), ValueRef::Literal(3.0));

    pack.champions.push(ChampionDef {
        id: "HookVarUnit".into(),
        name: "HookVarUnit".into(),
        cost: 3,
        fidelity: Fidelity::Exact,
        role: RoleKey::Caster,
        traits: vec!["KDA".into()],
        unlock_condition: None,
        stats: ChampionStats {
            hp: vec![1000.0, 1800.0, 3200.0],
            ad: vec![50.0, 75.0, 110.0],
            base_ap: 100.0,
            armor: 30.0,
            mr: 30.0,
            attack_speed: 0.75,
            attack_windup_ratio: 0.25,
            range_hex: 4,
            aa_damage_type: DamageTypeDef::Physical,
            aa_projectile_speed_hex: Some(14.0),
            crit_rate: 0.25,
            start_mana: 40.0,
            max_mana: 40.0,
        },
        innate_modifiers: vec![],
        passives: vec![],
        spell: SpellDef {
            name: "HookVarCast".into(),
            mana_lock_sec: 0.5,
            lock_move: true,
            lock_attack: true,
            cc_policy: CcInterruptPolicyDef::Continue,
            can_spell_crit: false,
            vars,
            steps: vec![AbilityStepDef::InvokeCombatHook {
                hook_name: "permanent_stack_on_cast".into(),
                vars: hook_vars,
            }],
        },
    });

    let compiler = SeasonCompiler::new(pack).unwrap();
    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 505,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("HookVarUnit", 2, 3, 0, &[])], // 2* -> ap_step = 20.0
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            ..Default::default()
        },
    };
    let compiled = compiler.compile_matchup(&matchup).unwrap();
    let mut snap = compiled.snapshot.clone();
    let ap_before = snap.units[0].computed.ap;

    for _ in 0..3 {
        let _ = step_tick(&mut snap, &compiled.registry, &compiled.config, None).unwrap();
    }

    assert_eq!(
        snap.units[0].permanent_stacks_gained, 3,
        "stack_delta=3.0 from JSON vars must grant 3 stacks"
    );
    // 2-star ap_step=20.0 * 3 stacks = +60 AP!
    assert!(
        (snap.units[0].computed.ap - ap_before - 60.0).abs() < 1e-3,
        "2-star ap_per_stack=20.0 * 3 stacks must grant +60 AP (before={ap_before}, after={})",
        snap.units[0].computed.ap
    );
}

#[test]
fn dynamic_extra_traits_and_match_trait_grants_activate_collab_without_double_count() {
    let compiler = SeasonCompiler::new(build_synthetic_datapack()).unwrap();

    // TankA (innate: Vanguard), MarksmanA (innate: Sniper), CasterA (innate: Arcanist)
    // Grant KDA dynamically: TankA via per-unit `extra_traits`, MarksmanA & CasterA via `match_trait_grants`,
    // plus a duplicate TankA to verify unique-champion deduplication!
    let mut tank1 = placement("TankA", 1, 0, 1, &[]);
    tank1.extra_traits = vec!["KDA".into()];
    let mut tank2 = placement("TankA", 1, 0, 2, &[]);
    tank2.extra_traits = vec!["KDA".into()];

    let mut match_grants = BTreeMap::new();
    match_grants.insert(
        "KDA".to_string(),
        vec!["MarksmanA".to_string(), "CasterA".to_string()],
    );

    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 707,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: match_grants,
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                tank1,
                tank2,
                placement("MarksmanA", 1, 3, 0, &[]),
                placement("CasterA", 1, 3, 6, &[]),
            ],
            extra_trait_counts: BTreeMap::new(),
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement("TankA", 1, 0, 3, &[])],
            extra_trait_counts: BTreeMap::from([("Vanguard".to_string(), 1)]),
        },
    };

    let compiled = compiler.compile_matchup(&matchup).unwrap();
    // Blue has 3 unique KDA champs (TankA, MarksmanA, CasterA) + 2 Arcanist (MarksmanA, CasterA):
    // - TankA (KDA holder, non-Arcanist): 100 + 20 (KDA 3) + 20 (Arcanist 2) = 140 AP
    // - MarksmanA (KDA holder + Arcanist holder): 100 + 20 (KDA 3) + 30 (Arcanist 2) = 150 AP
    assert!(compiled.units_meta[0].traits.contains(&"KDA".to_string()));
    assert!(compiled.units_meta[2].traits.contains(&"KDA".to_string()));
    assert!(compiled.units_meta[3].traits.contains(&"KDA".to_string()));
    assert!(
        (compiled.snapshot.units[0].computed.ap - 140.0).abs() < 1e-3,
        "TankA with extra_traits=['KDA'] must receive KDA(3) holder bonus (+20 AP) + Arcanist(2) (+20 AP), got {}",
        compiled.snapshot.units[0].computed.ap
    );
    assert!(
        (compiled.snapshot.units[2].computed.ap - 150.0).abs() < 1e-3,
        "MarksmanA with match_trait_grants['KDA'] must receive KDA(3) (+20) + Arcanist(2) (+30), got {}",
        compiled.snapshot.units[2].computed.ap
    );
    // Red has 1 Vanguard TankA + extra_trait_counts={'Vanguard': 1} = 2 Vanguard -> Vanguard(2) activates (+30 Armor)!
    let red_tank = &compiled.snapshot.units[4];
    assert!(
        (red_tank.computed.armor - 75.0).abs() < 1e-3,
        "Red TankA (40 base + 5 role + 30 Vanguard(2) = 75 armor), got {}",
        red_tank.computed.armor
    );

    // Removing CasterA from match_trait_grants leaves 2 duplicate TankAs + MarksmanA = only 2 unique KDA -> no KDA(3)!
    let mut matchup_no_kda3 = matchup;
    matchup_no_kda3
        .match_trait_grants
        .insert("KDA".to_string(), vec!["MarksmanA".to_string()]);
    let compiled2 = compiler.compile_matchup(&matchup_no_kda3).unwrap();
    assert!(
        (compiled2.snapshot.units[0].computed.ap - 120.0).abs() < 1e-3,
        "duplicate TankA must NOT double-count KDA (expected 100 + 20 Arcanist = 120 AP), got {}",
        compiled2.snapshot.units[0].computed.ap
    );
}

#[test]
fn s19_live_dynamic_thiefs_gloves_rolls_per_seed_and_yorick_gwen_mechanics() {
    let live_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
        .join("s19_live");
    if !live_dir.exists() {
        return;
    }
    let compiler = SeasonCompiler::from_dir(&live_dir).unwrap();

    // 1. Unit with ONLY `DA_ThiefsGloves` (RL / prep mode) rolls 2 temporary items per seed at tick 1!
    let tg_matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1-live".into(),
        seed: 101,
        stage: 5,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec!["DA_LuckyGloves".into()],
            units: vec![placement("DA_Zeri19", 2, 3, 6, &["DA_ThiefsGloves"])],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![placement(
                "DA_Leona19",
                2,
                0,
                3,
                // Replay mode: 2 rolled items ALREADY recorded alongside TG -> must NOT double-roll!
                &["DA_WarmogsArmor", "DA_BrambleVest", "DA_ThiefsGloves"],
            )],
            ..Default::default()
        },
    };
    let compiled = compiler.compile_matchup(&tg_matchup).unwrap();
    assert_eq!(compiled.snapshot.units[0].thief_gloves_mode, 3);
    assert_eq!(compiled.snapshot.units[0].thief_rolls_needed, 2);
    assert_eq!(compiled.snapshot.units[1].thief_rolls_needed, 0);
    assert!(!compiled.registry.thief_pool.is_empty());

    let pre_mods = compiled.snapshot.units[0].static_mods;
    let mut s_seed1 = compiled.snapshot.clone();
    s_seed1.match_seed = 11111;
    step_tick(&mut s_seed1, &compiled.registry, &compiled.config, None).unwrap();
    assert_ne!(
        s_seed1.units[0].static_mods, pre_mods,
        "Thief's Gloves must grant rolled item modifiers on tick 1"
    );

    // 2. Gwen snip heal + Yorick mid-combat Ghoul summon on s19_live!
    let summon_matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1-live".into(),
        seed: 202,
        stage: 5,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("DA_Gwen19", 2, 1, 2, &["DA_BlueBuff", "DA_JeweledGauntlet"]),
                placement("DA_Yorick19", 2, 0, 3, &["DA_ProtectorsVow", "DA_WarmogsArmor"]),
            ],
            ..Default::default()
        },
        red: TeamSetup {
            player_name: None,
            augments: vec![],
            units: vec![
                placement("DA_Galio19", 2, 0, 2, &["DA_WarmogsArmor"]),
                placement("DA_Sett19", 2, 0, 4, &["DA_SpiritVisage"]),
            ],
            ..Default::default()
        },
    };
    let comp2 = compiler.compile_matchup(&summon_matchup).unwrap();
    assert!(!comp2.registry.summon_templates.is_empty());
    let out = comp2.run().unwrap();
    // Yorick casts -> spawns DA_Pentakill19_Ghoul (`is_summon == true`), so unit_deltas > 4!
    assert!(
        out.unit_deltas.len() > 4 && out.unit_deltas.as_slice().iter().any(|d| d.is_summon),
        "Yorick must dynamically spawn a mid-combat Ghoul summon"
    );
    assert!(
        out.unit_deltas[0].healing_done > 0.0,
        "DA_Gwen19 must record positive snip healing_done"
    );
}

