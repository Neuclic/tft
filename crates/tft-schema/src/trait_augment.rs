//! Trait, augment, and declarative macro-trigger schemas (`traits_and_augments.json`).

use crate::fidelity::Fidelity;
use crate::item::{StatModifierDef, TriggerDefSchema};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_holder_multiplier() -> f32 {
    1.0
}

fn default_augment_target_scope() -> TargetScope {
    TargetScope::AllAllies
}

/// Unit subset affected by a trait breakpoint or augment.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TargetScope {
    #[default]
    TraitHolders,
    AllAllies,
    AllEnemies,
}

/// Augment rarity tier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AugmentTier {
    Silver,
    Gold,
    Prismatic,
}

/// Functional category of an augment.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AugmentKind {
    Combat,
    Economy,
    Trait,
    RuleBreaker,
}

/// Declarative macro-environment trigger hook bound to `tft-macro-env`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum MacroTriggerDef {
    OnRoundStart {
        #[serde(default)]
        gold_delta: i16,
        #[serde(default)]
        xp_delta: u16,
        #[serde(default)]
        free_rolls: u8,
        #[serde(default)]
        hook_name: Option<String>,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
    OnShopRoll {
        #[serde(default)]
        free_roll_chance: f32,
        #[serde(default)]
        roll_cost_override: Option<u8>,
        #[serde(default)]
        hook_name: Option<String>,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
    OnBuyXp {
        #[serde(default)]
        bonus_xp: u16,
        #[serde(default)]
        cost_override: Option<u8>,
        #[serde(default)]
        hook_name: Option<String>,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
    ModifyShopOdds {
        #[serde(default)]
        effective_level_offset: i8,
        #[serde(default)]
        tier_weight_multipliers: Option<[f32; 5]>,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
    OnBenchEndTurn {
        #[serde(default)]
        reroll_bench_same_cost: bool,
        #[serde(default)]
        hook_name: Option<String>,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
    InvokeMacroHook {
        hook_name: String,
        #[serde(default)]
        vars: BTreeMap<String, f32>,
    },
}

/// A single activation threshold of a trait.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraitBreakpointDef {
    pub min_units: u8,
    #[serde(default)]
    pub target_scope: TargetScope,
    /// Pre-multiplied by `SeasonCompiler` for trait-holder self-amplification clauses (default `1.0`).
    #[serde(default = "default_holder_multiplier")]
    pub holder_multiplier: f32,
    #[serde(default)]
    pub modifiers: Vec<StatModifierDef>,
    #[serde(default)]
    pub triggers: Vec<TriggerDefSchema>,
    #[serde(default)]
    pub macro_hooks: Vec<MacroTriggerDef>,
}

/// Complete JSON schema for a trait definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraitDef {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub fidelity: Fidelity,
    #[serde(default)]
    pub breakpoints: Vec<TraitBreakpointDef>,
}

/// Complete JSON schema for an augment definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AugmentDef {
    pub id: String,
    pub name: String,
    pub tier: AugmentTier,
    pub kind: AugmentKind,
    #[serde(default)]
    pub fidelity: Fidelity,
    #[serde(default = "default_augment_target_scope")]
    pub target_scope: TargetScope,
    #[serde(default)]
    pub modifiers: Vec<StatModifierDef>,
    #[serde(default)]
    pub triggers: Vec<TriggerDefSchema>,
    #[serde(default)]
    pub macro_hooks: Vec<MacroTriggerDef>,
}

/// Root file schema for `traits_and_augments.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TraitsAndAugmentsFile {
    #[serde(default)]
    pub traits: Vec<TraitDef>,
    #[serde(default)]
    pub augments: Vec<AugmentDef>,
}
