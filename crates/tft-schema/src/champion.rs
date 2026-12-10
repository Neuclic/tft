//! Champion definitions, star-indexed stats, and declarative `AbilityStepDef` spell bytecode (`champions.json`).

use crate::fidelity::Fidelity;
use crate::item::{
    BuffKindDef, CcInterruptPolicyDef, DamageSourceTagDef, DamageTypeDef, StackingPolicyDef,
    StatModifierDef, TriggerDefSchema, ValueRef,
};
use crate::manifest::RoleKey;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use crate::item::ValueRef as SpellValueRef;

fn default_base_ap() -> f32 {
    100.0
}

fn default_attack_windup_ratio() -> f32 {
    0.25
}

fn default_aa_damage_type() -> DamageTypeDef {
    DamageTypeDef::Physical
}

fn default_crit_rate() -> f32 {
    0.25
}

fn default_true() -> bool {
    true
}

fn default_self_selector() -> TargetSelectorDef {
    TargetSelectorDef::SelfUnit
}

fn default_one_u8() -> u8 {
    1
}

fn default_multi_max_targets() -> u8 {
    3
}

fn default_multi_radius() -> f32 {
    2.5
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_one_value_ref() -> ValueRef {
    ValueRef::Literal(1.0)
}

/// Optional structured metadata for S19+ unlockable champions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UnlockConditionDetail {
    #[serde(default, alias = "id")]
    pub quest_id: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub target_count: Option<u32>,
    #[serde(default)]
    pub min_stage: Option<u8>,
    #[serde(default)]
    pub condition_type: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, serde_json::Value>,
}

/// Reference to a champion unlock condition (either a string quest ID or a structured object).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UnlockConditionRef {
    Id(String),
    Detailed(UnlockConditionDetail),
}

/// Explicit star-array and base combat statistics for a champion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChampionStats {
    /// Explicit per-star base max HP array of length 3..=4 (`[1*, 2*, 3*, (optional 4*)]`).
    pub hp: Vec<f32>,
    /// Explicit per-star base AD array of length 3..=4 (`[1*, 2*, 3*, (optional 4*)]`).
    pub ad: Vec<f32>,
    #[serde(default = "default_base_ap")]
    pub base_ap: f32,
    pub armor: f32,
    pub mr: f32,
    pub attack_speed: f32,
    #[serde(default = "default_attack_windup_ratio")]
    pub attack_windup_ratio: f32,
    pub range_hex: u8,
    #[serde(default = "default_aa_damage_type")]
    pub aa_damage_type: DamageTypeDef,
    #[serde(default)]
    pub aa_projectile_speed_hex: Option<f32>,
    #[serde(default = "default_crit_rate")]
    pub crit_rate: f32,
    #[serde(default)]
    pub start_mana: f32,
    pub max_mana: f32,
}

/// Multi-target selection mode for `AbilityStepDef::DealDamageMulti`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MultiTargetModeDef {
    LowestHpEnemies,
    HighestHpEnemies,
    NearestEnemiesToCaster,
    NearestEnemiesToTarget,
    FarthestLineThrough,
}

/// Target selection rule inside `AbilityStepDef`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TargetSelectorDef {
    #[default]
    CurrentTarget,
    NearestEnemy,
    FarthestEnemy,
    LowestHpEnemy,
    LowestHpAlly,
    #[serde(rename = "Self", alias = "SelfUnit")]
    SelfUnit,
    UnitReg(u8),
}

/// Scaling mode for a single term inside a spell damage/effect formula.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FormulaScale {
    #[default]
    Flat,
    /// Value at 100 AP, scaled by `(caster.ap / 100.0)`.
    ApPct,
    /// Multiplied by `caster.ad`.
    AdRatio,
    /// Multiplied by `caster.ap / 100.0` (or direct AP ratio depending on compiler lowering).
    ApRatio,
    /// Multiplied by `target.max_hp`.
    TargetMaxHpRatio,
    /// Multiplied by `caster.max_hp`.
    CasterMaxHpRatio,
    /// Multiplied by `target.max_hp - target.current_hp`.
    TargetMissingHpRatio,
    /// Multiplied by `caster.armor`.
    ArmorRatio,
    /// Multiplied by `caster.mr`.
    MrRatio,
    /// Multiplied by `caster.ad * caster.attack_speed` (e.g. AS-scaled AD missile barrages).
    AdTimesAsRatio,
}

/// A single additive term in a spell formula, referencing either a star-indexed `var` or a `literal`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormulaTerm {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub var: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub literal: Option<f32>,
    #[serde(default)]
    pub scale: FormulaScale,
}

/// Declarative spell instruction lowered to `tft-sim-core::AbilityStep` by `tft-compiler`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum AbilityStepDef {
    Wait {
        duration_sec: ValueRef,
    },
    SetNumReg {
        reg: u8,
        value: ValueRef,
    },
    SelectTarget {
        selector: TargetSelectorDef,
        save_unit_reg: u8,
    },
    DealDamage {
        #[serde(default)]
        target: TargetSelectorDef,
        damage_type: DamageTypeDef,
        #[serde(default)]
        source_tag: DamageSourceTagDef,
        formula: Vec<FormulaTerm>,
        #[serde(default)]
        can_crit: Option<bool>,
        #[serde(default)]
        execute_threshold: Option<ValueRef>,
        #[serde(default)]
        on_kill_inc_reg: Option<u8>,
        #[serde(default)]
        effect_tag: Option<String>,
    },
    SpawnProjectile {
        #[serde(default)]
        target: TargetSelectorDef,
        damage_type: DamageTypeDef,
        #[serde(default)]
        source_tag: DamageSourceTagDef,
        formula: Vec<FormulaTerm>,
        speed_hex_per_sec: f32,
        #[serde(default = "default_true")]
        homing: bool,
        #[serde(default)]
        can_crit: Option<bool>,
        #[serde(default)]
        execute_threshold: Option<ValueRef>,
        #[serde(default)]
        aoe_radius_hex: Option<f32>,
        #[serde(default)]
        on_kill_inc_reg: Option<u8>,
        #[serde(default)]
        effect_tag: Option<String>,
    },
    ApplyShield {
        #[serde(default = "default_self_selector")]
        target: TargetSelectorDef,
        #[serde(default)]
        base: ValueRef,
        #[serde(default)]
        max_hp_ratio: ValueRef,
        #[serde(default)]
        ap_ratio: ValueRef,
        #[serde(default)]
        ad_ratio: ValueRef,
        #[serde(default)]
        formula: Vec<FormulaTerm>,
        duration_sec: ValueRef,
        #[serde(default)]
        effect_tag: Option<String>,
    },
    ApplyHeal {
        #[serde(default = "default_self_selector")]
        target: TargetSelectorDef,
        #[serde(default)]
        base: ValueRef,
        #[serde(default)]
        max_hp_ratio: ValueRef,
        #[serde(default)]
        ap_ratio: ValueRef,
        #[serde(default)]
        ad_ratio: ValueRef,
        #[serde(default)]
        formula: Vec<FormulaTerm>,
    },
    ApplyBuff {
        #[serde(default)]
        target: TargetSelectorDef,
        #[serde(default)]
        effect_tag: Option<String>,
        policy: StackingPolicyDef,
        kind: BuffKindDef,
        duration_sec: ValueRef,
    },
    SpawnZone {
        #[serde(default)]
        target: TargetSelectorDef,
        radius_hex: f32,
        duration_sec: ValueRef,
        tick_interval_sec: f32,
        damage_type: DamageTypeDef,
        #[serde(default)]
        source_tag: DamageSourceTagDef,
        formula: Vec<FormulaTerm>,
        #[serde(default)]
        can_crit: Option<bool>,
        #[serde(default)]
        is_friendly: bool,
        #[serde(default)]
        effect_tag: Option<String>,
    },
    DashBehindTarget {
        #[serde(default)]
        target: TargetSelectorDef,
        speed_hex_per_sec: f32,
        #[serde(default)]
        on_pass_enemy: Vec<AbilityStepDef>,
    },
    RepeatSteps {
        times: u8,
        #[serde(default)]
        interval_sec: f32,
        body: Vec<AbilityStepDef>,
    },
    GrantManaFromReg {
        #[serde(default = "default_self_selector")]
        target: TargetSelectorDef,
        reg: u8,
        multiply_var: String,
        #[serde(default = "default_true")]
        apply_mana_amp: bool,
    },
    InvokeCombatHook {
        hook_name: String,
        #[serde(default)]
        vars: BTreeMap<String, ValueRef>,
    },
    DealDamageMulti {
        mode: MultiTargetModeDef,
        #[serde(default)]
        anchor: TargetSelectorDef,
        #[serde(default = "default_multi_max_targets")]
        max_targets: u8,
        #[serde(default = "default_multi_radius")]
        radius_hex: f32,
        #[serde(default = "default_one_f32")]
        falloff_per_target: f32,
        damage_type: DamageTypeDef,
        #[serde(default)]
        source_tag: DamageSourceTagDef,
        formula: Vec<FormulaTerm>,
        #[serde(default)]
        can_crit: Option<bool>,
        #[serde(default)]
        execute_threshold: Option<ValueRef>,
        #[serde(default)]
        on_kill_inc_reg: Option<u8>,
        #[serde(default)]
        apply_cc: Option<BuffKindDef>,
        #[serde(default)]
        cc_duration_sec: Option<ValueRef>,
        #[serde(default)]
        heal_pct_of_raw: f32,
        #[serde(default)]
        effect_tag: Option<String>,
    },
    EmpowerAttacks {
        duration_sec: ValueRef,
        #[serde(default)]
        max_attacks: u8,
        #[serde(default)]
        extra_targets: u8,
        #[serde(default = "default_one_value_ref")]
        aa_mult: ValueRef,
        #[serde(default = "default_aa_damage_type")]
        bonus_damage_type: DamageTypeDef,
        #[serde(default)]
        bonus_formula: Vec<FormulaTerm>,
    },
    SpawnSummon {
        champion_id: String,
        #[serde(default = "default_one_u8")]
        count: u8,
        #[serde(default = "default_one_u8")]
        max_alive: u8,
        #[serde(default)]
        near_target: bool,
        #[serde(default)]
        hp_ap_scale: f32,
        #[serde(default)]
        ad_ap_scale: f32,
    },
    KnockbackTarget {
        #[serde(default)]
        target: TargetSelectorDef,
        #[serde(default = "default_one_u8")]
        distance_hex: u8,
        #[serde(default)]
        stun_sec: ValueRef,
    },
}

/// Complete declarative spell definition for a champion.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpellDef {
    pub name: String,
    #[serde(default)]
    pub mana_lock_sec: f32,
    #[serde(default = "default_true")]
    pub lock_move: bool,
    #[serde(default = "default_true")]
    pub lock_attack: bool,
    #[serde(default)]
    pub cc_policy: CcInterruptPolicyDef,
    #[serde(default)]
    pub can_spell_crit: bool,
    #[serde(default)]
    pub vars: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    pub steps: Vec<AbilityStepDef>,
}

/// Complete JSON schema for an entry in `champions.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChampionDef {
    pub id: String,
    pub name: String,
    pub cost: u8,
    #[serde(default)]
    pub fidelity: Fidelity,
    pub role: RoleKey,
    #[serde(default)]
    pub traits: Vec<String>,
    #[serde(default)]
    pub unlock_condition: Option<UnlockConditionRef>,
    pub stats: ChampionStats,
    pub spell: SpellDef,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub innate_modifiers: Vec<StatModifierDef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passives: Vec<TriggerDefSchema>,
}
