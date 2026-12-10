//! Comprehensive tests for `tft-schema` covering PLAN_v3.0 §5.1/§5.2 parsing,
//! round-trip serde of all schemas, data pack directory loading, fidelity auditing,
//! and negative validation cases.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use tft_schema::*;

const PLAN_5_1_MANIFEST_JSON: &str = r#"{
  "set_id": "S19",
  "patch": "19.1b",
  "board": { "rows": 8, "cols": 7, "base_move_sec_per_hex": 0.45 },
  "overtime": {
    "start_sec": 30.0,
    "hard_draw_sec": 45.0,
    "per_sec_dmg_amp": 0.10,
    "per_sec_as_pct": 0.10,
    "per_sec_heal_shield_cut": 0.10,
    "per_sec_cc_cut": 0.10,
    "cut_cap": 0.70
  },
  "roles": {
    "Tank": {
      "mana_on_attack": 5.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.01, "post_mit_mana": 0.03,
      "target_priority": 3, "combat_start_buffs": []
    },
    "Fighter": {
      "mana_on_attack": 10.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.0, "post_mit_mana": 0.0,
      "target_priority": 2,
      "stage_scaling_as": { "2": 0.05, "3": 0.10, "4": 0.20, "5": 0.30, "6": 0.30 }
    },
    "Assassin": {
      "mana_on_attack": 10.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.0, "post_mit_mana": 0.0,
      "target_priority": 1,
      "non_target_damage_reduction": 0.15
    },
    "Marksman":   { "mana_on_attack": 10.0, "mana_per_sec": 0.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 },
    "Caster":     { "mana_on_attack": 7.0,  "mana_per_sec": 2.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 },
    "Specialist": { "mana_on_attack": 0.0,  "mana_per_sec": 0.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 }
  }
}"#;

const PLAN_5_2_CHAMPIONS_JSON: &str = r#"[
  {
    "id": "TFT19_ExampleSkirmisher",
    "name": "示例冲刺连斩战士",
    "cost": 4,
    "fidelity": "exact",
    "role": "Fighter",
    "traits": ["Pentakill", "Edgelord"],
    "unlock_condition": null,
    "stats": {
      "hp": [1000.0, 1800.0, 3240.0],
      "ad": [65.0, 98.0, 147.0],
      "base_ap": 100.0,
      "armor": 50.0,
      "mr": 50.0,
      "attack_speed": 0.85,
      "attack_windup_ratio": 0.25,
      "range_hex": 1,
      "aa_damage_type": "Physical",
      "aa_projectile_speed_hex": null,
      "crit_rate": 0.25,
      "start_mana": 30.0,
      "max_mana": 80.0
    },
    "spell": {
      "name": "破阵三连斩",
      "mana_lock_sec": 1.2,
      "lock_move": true,
      "lock_attack": true,
      "cc_policy": "Continue",
      "can_spell_crit": false,
      "vars": {
        "dash_pass_dmg": [120.0, 180.0, 500.0],
        "strike_ad_ratio": [1.65, 1.75, 4.50],
        "mana_per_kill": [20.0, 20.0, 60.0]
      },
      "steps": [
        { "op": "SetNumReg", "reg": 0, "value": 0.0 },
        {
          "op": "DashBehindTarget",
          "speed_hex_per_sec": 18.0,
          "on_pass_enemy": [
            {
              "op": "DealDamage",
              "damage_type": "Physical",
              "source_tag": "Spell",
              "formula": [{ "var": "dash_pass_dmg", "scale": "ApPct" }],
              "on_kill_inc_reg": 0
            }
          ]
        },
        {
          "op": "RepeatSteps",
          "times": 3,
          "interval_sec": 0.20,
          "body": [
            { "op": "SelectTarget", "selector": "NearestEnemy", "save_unit_reg": 0 },
            {
              "op": "DealDamage",
              "target": { "UnitReg": 0 },
              "damage_type": "Physical",
              "source_tag": "Spell",
              "formula": [{ "var": "strike_ad_ratio", "scale": "AdRatio" }],
              "on_kill_inc_reg": 0
            }
          ]
        },
        {
          "op": "GrantManaFromReg",
          "target": "Self",
          "reg": 0,
          "multiply_var": "mana_per_kill",
          "apply_mana_amp": true
        }
      ]
    }
  }
]"#;

fn build_valid_datapack() -> SeasonDataPack {
    let manifest: Manifest = serde_json::from_str(PLAN_5_1_MANIFEST_JSON).unwrap();
    let champions: Vec<ChampionDef> = serde_json::from_str(PLAN_5_2_CHAMPIONS_JSON).unwrap();

    let items = vec![
        ItemDef {
            id: "TFT_Item_BFSword".into(),
            name: "B.F. Sword".into(),
            category: ItemCategory::Component,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::AdPct,
                value: 0.10,
            }],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "TFT_Item_NegatronCloak".into(),
            name: "Negatron Cloak".into(),
            category: ItemCategory::Component,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::MrFlat,
                value: 20.0,
            }],
            triggers: vec![],
            interceptors: vec![],
        },
        ItemDef {
            id: "TFT_Item_Bloodthirster".into(),
            name: "Bloodthirster".into(),
            category: ItemCategory::Completed,
            fidelity: Fidelity::Exact,
            unique: false,
            recipe: Some([
                "TFT_Item_BFSword".into(),
                "TFT_Item_NegatronCloak".into(),
            ]),
            grants_trait: None,
            modifiers: vec![
                StatModifierDef {
                    stat: StatKindDef::AdPct,
                    value: 0.15,
                },
                StatModifierDef {
                    stat: StatKindDef::OmnivampFlat,
                    value: 0.20,
                },
            ],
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
                        duration_sec: 999.0,
                    },
                ],
            }],
            interceptors: vec![],
        },
        ItemDef {
            id: "TFT_Item_DeathsDefiance".into(),
            name: "Death's Defiance".into(),
            category: ItemCategory::Artifact,
            fidelity: Fidelity::Exact,
            unique: true,
            recipe: None,
            grants_trait: None,
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::OmnivampFlat,
                value: 0.25,
            }],
            triggers: vec![],
            interceptors: vec![InterceptorDefSchema::DeathsDefiance {
                ratio: 0.50,
                bleed_duration_sec: 4.0,
            }],
        },
        ItemDef {
            id: "TFT19_Item_PentakillEmblem".into(),
            name: "Pentakill Emblem".into(),
            category: ItemCategory::Emblem,
            fidelity: Fidelity::Approx,
            unique: true,
            recipe: None,
            grants_trait: Some("Pentakill".into()),
            modifiers: vec![StatModifierDef {
                stat: StatKindDef::AsPct,
                value: 0.15,
            }],
            triggers: vec![],
            interceptors: vec![],
        },
    ];

    let traits_and_augments = TraitsAndAugmentsFile {
        traits: vec![
            TraitDef {
                id: "Pentakill".into(),
                name: "Pentakill".into(),
                fidelity: Fidelity::Exact,
                breakpoints: vec![
                    TraitBreakpointDef {
                        min_units: 3,
                        target_scope: TargetScope::TraitHolders,
                        holder_multiplier: 1.0,
                        modifiers: vec![StatModifierDef {
                            stat: StatKindDef::DmgAmpPct,
                            value: 0.15,
                        }],
                        triggers: vec![],
                        macro_hooks: vec![],
                    },
                    TraitBreakpointDef {
                        min_units: 5,
                        target_scope: TargetScope::TraitHolders,
                        holder_multiplier: 1.5,
                        modifiers: vec![StatModifierDef {
                            stat: StatKindDef::DmgAmpPct,
                            value: 0.30,
                        }],
                        triggers: vec![],
                        macro_hooks: vec![],
                    },
                ],
            },
            TraitDef {
                id: "Edgelord".into(),
                name: "Edgelord".into(),
                fidelity: Fidelity::Todo,
                breakpoints: vec![TraitBreakpointDef {
                    min_units: 3,
                    target_scope: TargetScope::TraitHolders,
                    holder_multiplier: 1.0,
                    modifiers: vec![StatModifierDef {
                        stat: StatKindDef::AsPct,
                        value: 0.30,
                    }],
                    triggers: vec![],
                    macro_hooks: vec![],
                }],
            },
        ],
        augments: vec![
            AugmentDef {
                id: "TFT19_Augment_JeweledLotus".into(),
                name: "Jeweled Lotus".into(),
                tier: AugmentTier::Prismatic,
                kind: AugmentKind::Combat,
                fidelity: Fidelity::Exact,
                target_scope: TargetScope::AllAllies,
                modifiers: vec![
                    StatModifierDef {
                        stat: StatKindDef::SpellCritSource,
                        value: 1.0,
                    },
                    StatModifierDef {
                        stat: StatKindDef::CritRateFlat,
                        value: 0.40,
                    },
                ],
                triggers: vec![],
                macro_hooks: vec![],
            },
            AugmentDef {
                id: "TFT19_Augment_PandorasBench".into(),
                name: "Pandora's Bench".into(),
                tier: AugmentTier::Silver,
                kind: AugmentKind::Economy,
                fidelity: Fidelity::Approx,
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

    let mut shop_odds = BTreeMap::new();
    shop_odds.insert(4, [0.55, 0.30, 0.15, 0.0, 0.0]);
    shop_odds.insert(8, [0.18, 0.25, 0.32, 0.22, 0.03]);

    let mut xp_to_next_level = BTreeMap::new();
    xp_to_next_level.insert(4, 10);
    xp_to_next_level.insert(8, 84);

    let mut stage_player_damage = BTreeMap::new();
    stage_player_damage.insert("2".into(), 0);
    stage_player_damage.insert("4".into(), 5);

    let macro_rules = MacroRules {
        set_id: "S19".into(),
        patch: "19.1b".into(),
        pool_sizes: [30, 25, 18, 10, 9],
        shop_odds,
        xp_to_next_level,
        streak_gold: vec![
            StreakTier {
                min_streak: 2,
                max_streak: Some(3),
                bonus_gold: 1,
            },
            StreakTier {
                min_streak: 6,
                max_streak: None,
                bonus_gold: 3,
            },
        ],
        stage_player_damage,
        round_timeline: vec![RoundTimelineEntry {
            stage_round: "2-1".into(),
            stage: 2,
            round: 1,
            kind: RoundKind::AugmentPvp,
            has_augment: true,
            has_carousel: false,
            notes: Some("First augment".into()),
        }],
        unlockable_champions: vec![UnlockableChampionRule {
            champion_id: "TFT19_ExampleSkirmisher".into(),
            quest_id: "quest_skirmisher".into(),
            quest_code: 1,
            description: "Deal 10,000 melee damage".into(),
            min_stage: 3,
            target_count: 10000,
            condition_type: "CombatDamage".into(),
            personal_pool_weight: 1.0,
        }],
    };

    SeasonDataPack {
        manifest,
        champions,
        items,
        traits_and_augments,
        macro_rules: Some(macro_rules),
    }
}

fn build_valid_matchup() -> MatchupFile {
    MatchupFile {
        schema_version: 1,
        name: Some("Stage 4 Test".into()),
        description: None,
        patch: "19.1b".into(),
        seed: 42,
        stage: 4,
        sim_config_overrides: Some(SimConfigOverrides {
            dt: Some(1.0 / 30.0),
            hitbox_tile_switch_progress: Some(0.5),
            stat_amp_scope: Some(StatAmpScopeDef::TotalIncludingBase),
            range_metric: Some(RangeMetricDef::EuclideanCircle),
            vuln_mode: Some(VulnerabilityModeDef::IndependentMultiplier),
            true_takes_vulnerable: Some(true),
            enable_mana_banking: Some(true),
            ..Default::default()
        }),
        match_trait_grants: BTreeMap::new(),
        blue: TeamSetup {
            player_name: Some("Blue".into()),
            augments: vec!["TFT19_Augment_JeweledLotus".into()],
            units: vec![UnitPlacement {
                champion_id: "TFT19_ExampleSkirmisher".into(),
                star: 2,
                row: 0,
                col: 3,
                items: vec![
                    "TFT_Item_Bloodthirster".into(),
                    "TFT_Item_DeathsDefiance".into(),
                ],
                permanent_stacks: 4,
                is_player_local_coords: true,
                extra_traits: vec![],
            }],
            extra_trait_counts: BTreeMap::new(),
        },
        red: TeamSetup {
            player_name: Some("Red".into()),
            augments: vec![],
            units: vec![UnitPlacement {
                champion_id: "TFT19_ExampleSkirmisher".into(),
                star: 2,
                row: 0,
                col: 3,
                items: vec!["TFT_Item_Bloodthirster".into()],
                permanent_stacks: 0,
                is_player_local_coords: true,
                extra_traits: vec![],
            }],
            extra_trait_counts: BTreeMap::new(),
        },
    }
}

#[test]
fn parses_exact_plan_5_1_manifest_and_roundtrips() {
    let manifest: Manifest = serde_json::from_str(PLAN_5_1_MANIFEST_JSON).unwrap();
    assert_eq!(manifest.set_id, "S19");
    assert_eq!(manifest.patch, "19.1b");
    assert_eq!(manifest.board.rows, 8);
    assert_eq!(manifest.board.cols, 7);
    assert!((manifest.board.base_move_sec_per_hex - 0.45).abs() < 1e-6);
    assert!((manifest.overtime.move_speed_bonus - 0.50).abs() < 1e-6);
    assert_eq!(manifest.roles.len(), 6);

    let fighter = &manifest.roles[&RoleKey::Fighter];
    assert_eq!(fighter.stage_scaling_as.get(&2), Some(&0.05));
    assert_eq!(fighter.stage_scaling_as.get(&5), Some(&0.30));
    assert!(fighter.combat_start_buffs.is_empty());

    let assassin = &manifest.roles[&RoleKey::Assassin];
    assert_eq!(assassin.non_target_damage_reduction, Some(0.15));
    assert_eq!(assassin.target_priority, 1);

    let caster = &manifest.roles[&RoleKey::Caster];
    assert!((caster.mana_per_sec - 2.0).abs() < 1e-6);

    let encoded = serde_json::to_string_pretty(&manifest).unwrap();
    let decoded: Manifest = serde_json::from_str(&encoded).unwrap();
    assert_eq!(manifest, decoded);
}

#[test]
fn parses_exact_plan_5_2_champion_and_roundtrips() {
    let champions: Vec<ChampionDef> = serde_json::from_str(PLAN_5_2_CHAMPIONS_JSON).unwrap();
    assert_eq!(champions.len(), 1);
    let champ = &champions[0];
    assert_eq!(champ.id, "TFT19_ExampleSkirmisher");
    assert_eq!(champ.fidelity, Fidelity::Exact);
    assert_eq!(champ.role, RoleKey::Fighter);
    assert_eq!(champ.stats.hp, vec![1000.0, 1800.0, 3240.0]);
    assert_eq!(champ.stats.ad, vec![65.0, 98.0, 147.0]);
    assert_eq!(champ.spell.steps.len(), 4);

    match &champ.spell.steps[3] {
        AbilityStepDef::GrantManaFromReg {
            target,
            reg,
            multiply_var,
            apply_mana_amp,
        } => {
            assert_eq!(*target, TargetSelectorDef::SelfUnit);
            assert_eq!(*reg, 0);
            assert_eq!(multiply_var, "mana_per_kill");
            assert!(*apply_mana_amp);
        }
        other => panic!("unexpected step[3]: {other:?}"),
    }

    let encoded = serde_json::to_string(&champions).unwrap();
    let decoded: Vec<ChampionDef> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(champions, decoded);
}

#[test]
fn all_13_ability_steps_and_unlock_conditions_roundtrip() {
    let steps = vec![
        AbilityStepDef::Wait {
            duration_sec: ValueRef::Literal(0.25),
        },
        AbilityStepDef::SetNumReg {
            reg: 1,
            value: ValueRef::Var {
                var: "init_val".into(),
            },
        },
        AbilityStepDef::SelectTarget {
            selector: TargetSelectorDef::LowestHpEnemy,
            save_unit_reg: 2,
        },
        AbilityStepDef::DealDamage {
            target: TargetSelectorDef::UnitReg(2),
            damage_type: DamageTypeDef::True,
            source_tag: DamageSourceTagDef::Spell,
            formula: vec![
                FormulaTerm {
                    var: Some("dmg".into()),
                    literal: None,
                    scale: FormulaScale::ApPct,
                },
                FormulaTerm {
                    var: None,
                    literal: Some(0.10),
                    scale: FormulaScale::TargetMaxHpRatio,
                },
            ],
            can_crit: Some(true),
            execute_threshold: Some(ValueRef::Literal(0.12)),
            on_kill_inc_reg: Some(1),
            effect_tag: Some("exec_strike".into()),
        },
        AbilityStepDef::SpawnProjectile {
            target: TargetSelectorDef::FarthestEnemy,
            damage_type: DamageTypeDef::Magic,
            source_tag: DamageSourceTagDef::Spell,
            formula: vec![FormulaTerm {
                var: Some("dmg".into()),
                literal: None,
                scale: FormulaScale::ApRatio,
            }],
            speed_hex_per_sec: 14.0,
            homing: false,
            can_crit: None,
            execute_threshold: None,
            aoe_radius_hex: Some(1.5),
            on_kill_inc_reg: None,
            effect_tag: None,
        },
        AbilityStepDef::ApplyShield {
            target: TargetSelectorDef::SelfUnit,
            base: ValueRef::Var {
                var: "shield".into(),
            },
            max_hp_ratio: ValueRef::Literal(0.15),
            ap_ratio: ValueRef::Literal(0.0),
            ad_ratio: ValueRef::Literal(0.0),
            formula: vec![],
            duration_sec: ValueRef::Literal(4.0),
            effect_tag: Some("tank_shield".into()),
        },
        AbilityStepDef::ApplyHeal {
            target: TargetSelectorDef::SelfUnit,
            base: ValueRef::Literal(150.0),
            max_hp_ratio: ValueRef::Literal(0.10),
            ap_ratio: ValueRef::Literal(0.50),
            ad_ratio: ValueRef::Literal(0.0),
            formula: vec![],
        },
        AbilityStepDef::ApplyBuff {
            target: TargetSelectorDef::CurrentTarget,
            effect_tag: Some("stun".into()),
            policy: StackingPolicyDef::CrowdControlEnvelope,
            kind: BuffKindDef::CrowdControl,
            duration_sec: ValueRef::Var {
                var: "stun_sec".into(),
            },
        },
        AbilityStepDef::SpawnZone {
            target: TargetSelectorDef::CurrentTarget,
            radius_hex: 2.0,
            duration_sec: ValueRef::Literal(3.0),
            tick_interval_sec: 0.5,
            damage_type: DamageTypeDef::Magic,
            source_tag: DamageSourceTagDef::Spell,
            formula: vec![FormulaTerm {
                var: Some("dmg".into()),
                literal: None,
                scale: FormulaScale::CasterMaxHpRatio,
            }],
            can_crit: Some(false),
            is_friendly: false,
            effect_tag: Some("void_zone".into()),
        },
        AbilityStepDef::DashBehindTarget {
            target: TargetSelectorDef::CurrentTarget,
            speed_hex_per_sec: 20.0,
            on_pass_enemy: vec![],
        },
        AbilityStepDef::RepeatSteps {
            times: 2,
            interval_sec: 0.15,
            body: vec![AbilityStepDef::Wait {
                duration_sec: ValueRef::Literal(0.05),
            }],
        },
        AbilityStepDef::GrantManaFromReg {
            target: TargetSelectorDef::SelfUnit,
            reg: 1,
            multiply_var: "init_val".into(),
            apply_mana_amp: true,
        },
        AbilityStepDef::InvokeCombatHook {
            hook_name: "s19_special_hook".into(),
            vars: BTreeMap::from([("bonus".into(), ValueRef::Literal(0.25))]),
        },
    ];

    let json = serde_json::to_string(&steps).unwrap();
    let decoded: Vec<AbilityStepDef> = serde_json::from_str(&json).unwrap();
    assert_eq!(steps, decoded);

    // SelfUnit alias & Self canonical serialization
    let from_alias: TargetSelectorDef = serde_json::from_str("\"SelfUnit\"").unwrap();
    assert_eq!(from_alias, TargetSelectorDef::SelfUnit);
    assert_eq!(serde_json::to_string(&from_alias).unwrap(), "\"Self\"");

    // UnlockConditionRef supports both string and structured object
    let u_str: UnlockConditionRef = serde_json::from_str("\"quest_viego\"").unwrap();
    assert_eq!(u_str, UnlockConditionRef::Id("quest_viego".into()));
    let u_obj: UnlockConditionRef = serde_json::from_str(
        r#"{ "quest_id": "quest_kaisa", "description": "Cast 20 spells", "target_count": 20, "min_stage": 4 }"#,
    )
    .unwrap();
    match u_obj {
        UnlockConditionRef::Detailed(d) => {
            assert_eq!(d.quest_id, "quest_kaisa");
            assert_eq!(d.target_count, Some(20));
            assert_eq!(d.min_stage, Some(4));
        }
        other => panic!("expected Detailed unlock condition, got {other:?}"),
    }
}

#[test]
fn all_6_stacking_policies_icd_triggers_and_aliases_roundtrip() {
    let policies = vec![
        StackingPolicyDef::StackCount {
            max: 25,
            refresh: true,
        },
        StackingPolicyDef::ExclusiveStrongestActive { group: 1 },
        StackingPolicyDef::RefreshDuration,
        StackingPolicyDef::IndependentShieldQueue,
        StackingPolicyDef::CrowdControlEnvelope,
        StackingPolicyDef::DynamicAura {
            predicate: DynamicAuraPredicateDef::WithinHexesOfSource {
                radius_hex: 1,
                same_team: true,
            },
        },
    ];
    let p_json = serde_json::to_string(&policies).unwrap();
    assert_eq!(
        serde_json::from_str::<Vec<StackingPolicyDef>>(&p_json).unwrap(),
        policies
    );

    // Singular "action" + "HpBelowRatio" alias + "icd" format from PLAN §5.3
    let raw_trigger = r#"{
      "event": { "event": "HpBelowRatio", "ratio": 0.40 },
      "icd": { "for_periodic_only": true, "duration_sec": 0.5 },
      "max_fires": 1,
      "action": { "action": "ClearAggroOnSelf" }
    }"#;
    let trigger: TriggerDefSchema = serde_json::from_str(raw_trigger).unwrap();
    assert_eq!(
        trigger.event,
        TriggerEventDef::OnHpBelowRatio { ratio: 0.40 }
    );
    assert_eq!(
        trigger.icd,
        Some(IcdDef {
            for_periodic_only: true,
            duration_sec: 0.5
        })
    );
    assert_eq!(trigger.actions, vec![TriggerActionDef::ClearAggroOnSelf]);

    // StatModifierDef accepts both "stat" (canonical) and "kind" (alias)
    let m1: StatModifierDef =
        serde_json::from_str(r#"{"stat":"AllSourceApAmp","value":0.15}"#).unwrap();
    let m2: StatModifierDef =
        serde_json::from_str(r#"{"kind":"AllSourceApAmp","value":0.15}"#).unwrap();
    assert_eq!(m1, m2);
    assert!(serde_json::to_string(&m1).unwrap().contains("\"stat\""));
}

#[test]
fn parses_canonical_replay_recording_contract_and_roundtrips() {
    let replay_json = r#"{
      "schema_version": 1,
      "track_label": "Simulator (S19 19.1b)",
      "patch": "19.1b",
      "seed": 42,
      "stage": 4,
      "dt": 0.0333333,
      "board": { "rows": 8, "cols": 7 },
      "units_meta": [
        {
          "unit_id": 0, "uid": 1001, "team": "Blue", "champion_id": "TFT19_Garen",
          "name": "Garen", "star": 2, "role": "Tank", "traits": ["Demacia"],
          "items": ["TFT_Item_WarmogsArmor"], "max_mana": 80.0, "range_hex": 1
        }
      ],
      "frames": [
        {
          "tick": 0, "time_sec": 0.0, "overtime_stacks": 0,
          "units": [
            {
              "id": 0, "alive": true, "pending_death": false,
              "reserved_tile": 31, "hitbox_tile": 31, "pos_x": 3.0, "pos_y": 3.4641,
              "hp": 1800.0, "max_hp": 1800.0, "shield_total": 450.0,
              "shields": [ { "amount": 450.0, "remaining_sec": 4.0 } ],
              "mana": 30.0, "max_mana": 80.0, "banked_mana": 0.0, "mana_lock_timer": 0.0,
              "cc_timer": 0.0, "untargetable": "Targetable", "target": 5,
              "aa_phase": "Idle", "casting": false, "burning": false, "grievous_wounds": false,
              "stats": { "ad": 85.0, "ap": 100.0, "armor": 70.0, "mr": 60.0, "as": 0.75, "crit_rate": 0.25, "crit_mult": 1.4, "dmg_amp": 0.0, "omnivamp": 0.0, "heal_shield_power": 0.2 },
              "damage_dealt": 0.0, "damage_taken": 0.0, "healing_done": 0.0, "shielding_done": 0.0, "kills": 0
            }
          ],
          "projectiles": [
            { "id": 1, "attacker_team": "Blue", "pos_x": 3.2, "pos_y": 3.1, "target_x": 3.5, "target_y": 2.6, "damage_type": "Physical", "homing": true }
          ],
          "zones": [
            { "id": 1, "team": "Red", "center_x": 3.0, "center_y": 2.6, "radius_hex": 1.5, "remaining_sec": 2.4, "damage_type": "Magic", "is_friendly": false }
          ]
        }
      ],
      "events": [
        { "tick": 12, "time_sec": 0.4, "depth": 0, "kind": "DamageHit", "source": 0, "target": 5, "amount": 92.5 }
      ],
      "outcome": { "winner": "Blue", "duration_sec": 18.4, "surviving_non_summon_count": [3, 0], "outcome_hash": "0xdeadbeef" }
    }"#;

    let rec: ReplayRecording = serde_json::from_str(replay_json).unwrap();
    assert_eq!(rec.schema_version, 1);
    assert_eq!(rec.board, BoardDims { rows: 8, cols: 7 });
    assert!((rec.frames[0].units[0].stats.as_ - 0.75).abs() < 1e-6);
    assert_eq!(rec.outcome.surviving_non_summon_count, [3, 0]);

    let encoded = serde_json::to_string(&rec).unwrap();
    assert!(encoded.contains("\"as\":0.75"));
    let decoded: ReplayRecording = serde_json::from_str(&encoded).unwrap();
    assert_eq!(rec, decoded);
}

#[test]
fn tft_bench_suite_all_5_categories_roundtrip() {
    let matchup = build_valid_matchup();
    let suite = TftBenchSuite {
        schema_version: 1,
        suite_id: "tftbench_s19_smoke".into(),
        patch: "19.1b".into(),
        description: "Smoke test covering all 5 TFTBench categories".into(),
        cases: vec![
            TftBenchCase {
                id: "case_winrate_1".into(),
                category: TftBenchCategory::WinratePrediction,
                patch: "19.1b".into(),
                difficulty: 2,
                tags: vec!["stage4".into()],
                prompt: "Predict Blue winrate".into(),
                payload: TftBenchPayload::WinratePrediction {
                    matchup: matchup.clone(),
                    num_seeds: 128,
                    expected_blue_winrate: 0.62,
                    tolerance: 0.05,
                },
                rationale: Some("Blue has Jeweled Lotus + extra item".into()),
            },
            TftBenchCase {
                id: "case_pos_1".into(),
                category: TftBenchCategory::Positioning,
                patch: "19.1b".into(),
                difficulty: 3,
                tags: vec!["frontline".into()],
                prompt: "Pick best board placement".into(),
                payload: TftBenchPayload::Positioning {
                    base_matchup: matchup.clone(),
                    candidate_blue_boards: vec![matchup.blue.clone()],
                    expected_best_indices: vec![0],
                    num_seeds: 64,
                },
                rationale: None,
            },
            TftBenchCase {
                id: "case_econ_1".into(),
                category: TftBenchCategory::EconomyRollLevel,
                patch: "19.1b".into(),
                difficulty: 3,
                tags: vec!["4-2".into()],
                prompt: "Roll or level on 4-2?".into(),
                payload: TftBenchPayload::EconomyRollLevel {
                    stage_round: "4-2".into(),
                    gold: 54,
                    level: 7,
                    xp_to_next: 32,
                    hp: 46,
                    streak: -2,
                    shop: vec!["TFT19_ExampleSkirmisher".into()],
                    board_summary: vec!["TFT19_ExampleSkirmisher*1".into()],
                    bench_summary: vec![],
                    options: vec!["Level8AndRoll".into(), "SlowRoll7".into()],
                    expected_action: "Level8AndRoll".into(),
                },
                rationale: None,
            },
            TftBenchCase {
                id: "case_aug_1".into(),
                category: TftBenchCategory::AugmentChoice,
                patch: "19.1b".into(),
                difficulty: 2,
                tags: vec!["prismatic".into()],
                prompt: "Select best combat augment".into(),
                payload: TftBenchPayload::AugmentChoice {
                    stage_round: "3-2".into(),
                    existing_augments: vec![],
                    board_champions: vec!["TFT19_ExampleSkirmisher".into()],
                    items: vec!["TFT_Item_Bloodthirster".into()],
                    offered_augments: vec![
                        "TFT19_Augment_JeweledLotus".into(),
                        "TFT19_Augment_PandorasBench".into(),
                    ],
                    expected_choice: "TFT19_Augment_JeweledLotus".into(),
                },
                rationale: None,
            },
            TftBenchCase {
                id: "case_item_1".into(),
                category: TftBenchCategory::ItemCraft,
                patch: "19.1b".into(),
                difficulty: 1,
                tags: vec!["slam".into()],
                prompt: "Best slam for fighter carry".into(),
                payload: TftBenchPayload::ItemCraft {
                    stage_round: "2-5".into(),
                    components: vec![
                        "TFT_Item_BFSword".into(),
                        "TFT_Item_NegatronCloak".into(),
                    ],
                    board_champions: vec!["TFT19_ExampleSkirmisher".into()],
                    existing_items: BTreeMap::new(),
                    candidate_crafts: vec![ItemCraftCandidate {
                        item_id: "TFT_Item_Bloodthirster".into(),
                        target_champion_id: "TFT19_ExampleSkirmisher".into(),
                        components_used: [
                            "TFT_Item_BFSword".into(),
                            "TFT_Item_NegatronCloak".into(),
                        ],
                    }],
                    expected_craft_index: 0,
                },
                rationale: None,
            },
        ],
    };

    let counts = suite.counts_by_category();
    assert_eq!(counts.len(), 5);
    assert!(counts.values().all(|&c| c == 1));

    let json = serde_json::to_string(&suite).unwrap();
    let decoded: TftBenchSuite = serde_json::from_str(&json).unwrap();
    assert_eq!(suite, decoded);
}

#[test]
fn valid_datapack_audit_report_and_directory_load() {
    let pack = build_valid_datapack();
    let report = validate_datapack(&pack).expect("datapack should be valid");

    assert_eq!(report.set_id, "S19");
    assert_eq!(report.patch, "19.1b");
    assert_eq!(report.champion_count, 1);
    assert_eq!(report.item_count, 5);
    assert_eq!(report.trait_count, 2);
    assert_eq!(report.augment_count, 2);
    assert!(report.has_macro_rules);

    assert_eq!(report.fidelity.champions, FidelitySummary { exact: 1, approx: 0, todo: 0 });
    assert_eq!(report.fidelity.items, FidelitySummary { exact: 4, approx: 1, todo: 0 });
    assert_eq!(report.fidelity.traits, FidelitySummary { exact: 1, approx: 0, todo: 1 });
    assert_eq!(report.fidelity.augments, FidelitySummary { exact: 1, approx: 1, todo: 0 });
    assert_eq!(report.fidelity.overall, FidelitySummary { exact: 7, approx: 2, todo: 1 });
    assert_eq!(report.fidelity.overall.total(), 10);
    assert!((report.fidelity.overall.exact_ratio() - 0.7).abs() < 1e-6);

    // Round-trip through real files via SeasonDataPack::load_from_dir
    let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
        "tft_schema_test_pack_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(
        tmp_dir.join("manifest.json"),
        serde_json::to_string_pretty(&pack.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        tmp_dir.join("champions.json"),
        serde_json::to_string_pretty(&pack.champions).unwrap(),
    )
    .unwrap();
    fs::write(
        tmp_dir.join("items.json"),
        serde_json::to_string_pretty(&pack.items).unwrap(),
    )
    .unwrap();
    fs::write(
        tmp_dir.join("traits_and_augments.json"),
        serde_json::to_string_pretty(&pack.traits_and_augments).unwrap(),
    )
    .unwrap();
    fs::write(
        tmp_dir.join("macro_rules.json"),
        serde_json::to_string_pretty(pack.macro_rules.as_ref().unwrap()).unwrap(),
    )
    .unwrap();

    let loaded = SeasonDataPack::load_from_dir(&tmp_dir).unwrap();
    assert_eq!(loaded, pack);
    let loaded_report = validate_datapack(&loaded).unwrap();
    assert_eq!(loaded_report, report);

    let matchup = build_valid_matchup();
    validate_matchup(&loaded, &matchup).expect("matchup should validate cleanly");

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn negative_datapack_validation_catches_all_contract_violations() {
    // 1. Wrong board dims
    let mut pack = build_valid_datapack();
    pack.manifest.board.rows = 6;
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::InvalidBoardDimensions { rows: 6, cols: 7 }
    )));

    // 2. Duplicate IDs across champions / items / traits / augments
    let mut pack = build_valid_datapack();
    pack.champions.push(pack.champions[0].clone());
    pack.items.push(pack.items[0].clone());
    pack.traits_and_augments
        .traits
        .push(pack.traits_and_augments.traits[0].clone());
    pack.traits_and_augments
        .augments
        .push(pack.traits_and_augments.augments[0].clone());
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateId { entity_kind: "champion", .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateId { entity_kind: "item", .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateId { entity_kind: "trait", .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateId { entity_kind: "augment", .. })));

    // 3. Invalid star arrays (len < 3 and non-positive values)
    let mut pack = build_valid_datapack();
    pack.champions[0].stats.hp = vec![1000.0, 1800.0];
    pack.champions[0].stats.ad = vec![65.0, -5.0, 147.0];
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidStarArray { field, .. } if field == "stats.hp")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidStarArray { field, .. } if field == "stats.ad")));

    // 4. Unknown champion trait, unknown emblem trait, invalid recipe component & non-component ingredient
    let mut pack = build_valid_datapack();
    pack.champions[0].traits.push("NonExistentTrait".into());
    pack.items[4].grants_trait = Some("GhostTrait".into());
    pack.items[2].recipe = Some([
        "MissingComponent".into(),
        "TFT_Item_DeathsDefiance".into(), // Artifact, not Component!
    ]);
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownTraitReference { source_kind: "champion", trait_id, .. } if trait_id == "NonExistentTrait")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownTraitReference { source_kind: "item", trait_id, .. } if trait_id == "GhostTrait")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownItemComponent { component_id, .. } if component_id == "MissingComponent")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::RecipeIngredientNotComponent { actual_category: ItemCategory::Artifact, .. })));

    // 5. Missing spell vars in FormulaTerm, ValueRef, GrantManaFromReg, plus short var array
    let mut pack = build_valid_datapack();
    pack.champions[0]
        .spell
        .vars
        .insert("short_var".into(), vec![1.0, 2.0]);
    pack.champions[0].spell.vars.remove("dash_pass_dmg");
    pack.champions[0].spell.vars.remove("mana_per_kill");
    pack.champions[0].spell.steps.push(AbilityStepDef::Wait {
        duration_sec: ValueRef::Var {
            var: "missing_wait_var".into(),
        },
    });
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidSpellVarArray { var_name, len: 2, .. } if var_name == "short_var")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::MissingSpellVar { var_name, .. } if var_name == "dash_pass_dmg")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::MissingSpellVar { var_name, .. } if var_name == "mana_per_kill")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::MissingSpellVar { var_name, .. } if var_name == "missing_wait_var")));

    // 6. Macro rules bad shop odds and unknown unlockable champion
    let mut pack = build_valid_datapack();
    let mr = pack.macro_rules.as_mut().unwrap();
    mr.shop_odds.insert(9, [0.5, 0.5, 0.5, 0.0, 0.0]);
    mr.unlockable_champions[0].champion_id = "TFT19_UnknownChamp".into();
    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidMacroRules { field, .. } if field == "shop_odds[9]")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownUnlockableChampion { champion_id } if champion_id == "TFT19_UnknownChamp")));
}

#[test]
fn negative_matchup_validation_catches_all_contract_violations() {
    let pack = build_valid_datapack();

    // Unknown champion, unknown item, unknown augment, invalid star, >3 items, duplicate unique item, out-of-bounds tile, duplicate tile
    let mut matchup = build_valid_matchup();
    matchup.blue.augments.push("TFT19_FakeAugment".into());
    matchup.blue.units[0].items = vec![
        "TFT_Item_DeathsDefiance".into(),
        "TFT_Item_DeathsDefiance".into(), // unique item duplicated!
        "TFT_Item_Bloodthirster".into(),
        "TFT_Item_MissingItem".into(),    // 4th item + unknown!
    ];
    matchup.blue.units.push(UnitPlacement {
        champion_id: "TFT19_ExampleSkirmisher".into(),
        star: 4, // champion only has 3-star array!
        row: 0,
        col: 3, // duplicate placement on Blue!
        items: vec![],
        permanent_stacks: 0,
        is_player_local_coords: true,
        extra_traits: vec![],
    });
    matchup.red.units.push(UnitPlacement {
        champion_id: "TFT19_GhostChampion".into(),
        star: 1,
        row: 4, // out of bounds for player-local coords (must be 0..4)!
        col: 0,
        items: vec![],
        permanent_stacks: 0,
        is_player_local_coords: true,
        extra_traits: vec![],
    });

    let errs = validate_matchup(&pack, &matchup).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownMatchupAugment { team: "blue", .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateUniqueItem { item_id, .. } if item_id == "TFT_Item_DeathsDefiance")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::TooManyItemsOnUnit { count: 4, .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownMatchupItem { item_id, .. } if item_id == "TFT_Item_MissingItem")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidUnitStar { star: 4, max_supported_star: 3, .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateTilePlacement { team: "blue", row: 0, col: 3 })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::UnknownMatchupChampion { team: "red", .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::TileOutOfBounds { team: "red", row: 4, col: 0, is_player_local_coords: true, .. })));

    // Cross-team collision when using global coordinates
    let mut global_matchup = build_valid_matchup();
    global_matchup.blue.units[0].is_player_local_coords = false;
    global_matchup.blue.units[0].row = 4;
    global_matchup.blue.units[0].col = 2;
    global_matchup.red.units[0].is_player_local_coords = false;
    global_matchup.red.units[0].row = 4;
    global_matchup.red.units[0].col = 2;
    let errs = validate_matchup(&pack, &global_matchup).unwrap_err();
    assert!(errs.iter().any(|e| matches!(
        e,
        ValidationError::CrossTeamTileCollision {
            global_row: 4,
            global_col: 2
        }
    )));
}

#[test]
fn non_unique_item_stacking_is_allowed_and_4_star_champions_work() {
    let mut pack = build_valid_datapack();
    pack.champions[0].stats.hp.push(5832.0);
    pack.champions[0].stats.ad.push(220.0);
    validate_datapack(&pack).expect("4-star champion arrays should be valid");

    let mut matchup = build_valid_matchup();
    matchup.blue.units[0].star = 4;
    matchup.blue.units[0].items = vec![
        "TFT_Item_Bloodthirster".into(),
        "TFT_Item_Bloodthirster".into(),
        "TFT_Item_Bloodthirster".into(),
    ];
    validate_matchup(&pack, &matchup).expect("3 non-unique items on 4-star unit should be valid");
}

#[test]
fn all_6_macro_triggers_and_resolve_global_tile_work() {
    let hooks = vec![
        MacroTriggerDef::OnRoundStart {
            gold_delta: 2,
            xp_delta: 4,
            free_rolls: 1,
            hook_name: None,
            vars: BTreeMap::new(),
        },
        MacroTriggerDef::OnShopRoll {
            free_roll_chance: 0.45,
            roll_cost_override: Some(1),
            hook_name: None,
            vars: BTreeMap::new(),
        },
        MacroTriggerDef::OnBuyXp {
            bonus_xp: 2,
            cost_override: None,
            hook_name: None,
            vars: BTreeMap::new(),
        },
        MacroTriggerDef::ModifyShopOdds {
            effective_level_offset: 1,
            tier_weight_multipliers: Some([1.0, 1.0, 1.0, 1.2, 1.5]),
            vars: BTreeMap::new(),
        },
        MacroTriggerDef::OnBenchEndTurn {
            reroll_bench_same_cost: true,
            hook_name: None,
            vars: BTreeMap::new(),
        },
        MacroTriggerDef::InvokeMacroHook {
            hook_name: "recombobulator".into(),
            vars: BTreeMap::from([("cost_bump".into(), 1.0)]),
        },
    ];
    let encoded = serde_json::to_string(&hooks).unwrap();
    let decoded: Vec<MacroTriggerDef> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(hooks, decoded);

    // Player-local coordinate mapping mirrors Blue (4+r, c) <-> Red (3-r, 6-c)
    let p_front = UnitPlacement {
        champion_id: "c".into(),
        star: 1,
        row: 0,
        col: 0,
        items: vec![],
        permanent_stacks: 0,
        is_player_local_coords: true,
        extra_traits: vec![],
    };
    assert_eq!(p_front.resolve_global_tile(true), Some((4, 0)));
    assert_eq!(p_front.resolve_global_tile(false), Some((3, 6)));

    let p_back = UnitPlacement {
        row: 3,
        col: 6,
        ..p_front.clone()
    };
    assert_eq!(p_back.resolve_global_tile(true), Some((7, 6)));
    assert_eq!(p_back.resolve_global_tile(false), Some((0, 0)));

    let p_oob = UnitPlacement {
        row: 4,
        col: 0,
        ..p_front
    };
    assert_eq!(p_oob.resolve_global_tile(true), None);
}

#[test]
fn extra_negative_validation_for_formula_registers_triggers_breakpoints_and_load_errors() {
    let mut pack = build_valid_datapack();
    // Invalid FormulaTerm (both var & literal, and neither), bad register index >= 4
    pack.champions[0].spell.steps.push(AbilityStepDef::DealDamage {
        target: TargetSelectorDef::UnitReg(4),
        damage_type: DamageTypeDef::Magic,
        source_tag: DamageSourceTagDef::Spell,
        formula: vec![
            FormulaTerm {
                var: Some("dash_pass_dmg".into()),
                literal: Some(50.0),
                scale: FormulaScale::Flat,
            },
            FormulaTerm {
                var: None,
                literal: None,
                scale: FormulaScale::Flat,
            },
        ],
        can_crit: None,
        execute_threshold: Some(ValueRef::Literal(1.2)),
        on_kill_inc_reg: Some(5),
        effect_tag: None,
    });
    // Empty trigger actions & invalid interceptor ratio
    pack.items[0].triggers.push(TriggerDefSchema {
        id: None,
        event: TriggerEventDef::OnCombatStart,
        icd: Some(IcdDef {
            for_periodic_only: false,
            duration_sec: 0.0,
        }),
        max_fires: 0,
        source_filter: None,
        damage_type_filter: None,
        actions: vec![],
    });
    pack.items[3].interceptors.push(InterceptorDefSchema::DeathsDefiance {
        ratio: 1.5,
        bleed_duration_sec: -1.0,
    });
    // Non-increasing trait breakpoints
    pack.traits_and_augments.traits[0].breakpoints.push(TraitBreakpointDef {
        min_units: 5,
        target_scope: TargetScope::TraitHolders,
        holder_multiplier: 0.0,
        modifiers: vec![],
        triggers: vec![],
        macro_hooks: vec![],
    });

    let errs = validate_datapack(&pack).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidRegisterIndex { reg_kind: "unit", reg: 4, .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidRegisterIndex { reg_kind: "num", reg: 5, .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidFormulaTerm { reason, .. } if reason.contains("both"))));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidFormulaTerm { reason, .. } if reason.contains("either"))));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidSpellStep { reason, .. } if reason.contains("execute_threshold"))));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidTrigger { reason, .. } if reason.contains("at least one action"))));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidTrigger { reason, .. } if reason.contains("icd.duration_sec"))));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidInterceptor { .. })));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidTraitBreakpoints { reason, .. } if reason.contains("strictly increasing"))));

    // Missing directory produces LoadError::Io
    let missing = std::env::temp_dir().join("definitely_missing_tft_pack_dir_99999");
    assert!(matches!(
        SeasonDataPack::load_from_dir(&missing),
        Err(LoadError::Io { .. })
    ));
}

#[test]
fn trigger_schema_accepts_max_triggers_per_combat_alias() {
    let raw = r#"{
        "event": { "event": "OnHpBelowRatio", "ratio": 0.18 },
        "max_triggers_per_combat": 1,
        "actions": [
            { "action": "ApplyHeal", "target": "SelfUnit", "max_hp_ratio": 0.80 }
        ]
    }"#;
    let parsed: TriggerDefSchema = serde_json::from_str(raw).unwrap();
    assert_eq!(parsed.max_fires, 1);
    assert_eq!(parsed.actions.len(), 1);
}
