//! Item definitions and shared combat modifier, buff, trigger, and interceptor schemas.

use crate::fidelity::Fidelity;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_grievous_wounds_ratio() -> f32 {
    0.33
}

fn default_mana_reave_pct() -> f32 {
    0.30
}

fn default_one_u8_item() -> u8 {
    1
}

fn default_item_proc_tag() -> DamageSourceTagDef {
    DamageSourceTagDef::ItemProc
}

fn default_trigger_enemy_target() -> TriggerTargetDef {
    TriggerTargetDef::EventOther
}

/// A scalar value that may either reference a star-indexed spell variable `{ "var": "..." }`
/// or be an inline numeric literal `f32`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ValueRef {
    Var { var: String },
    Literal(f32),
}

impl Default for ValueRef {
    fn default() -> Self {
        Self::Literal(0.0)
    }
}

impl From<f32> for ValueRef {
    fn from(value: f32) -> Self {
        Self::Literal(value)
    }
}

impl ValueRef {
    /// Returns the literal `f32` value if this is `ValueRef::Literal`.
    #[inline]
    pub fn as_literal(&self) -> Option<f32> {
        match self {
            Self::Literal(v) => Some(*v),
            Self::Var { .. } => None,
        }
    }

    /// Returns the referenced variable name if this is `ValueRef::Var`.
    #[inline]
    pub fn as_var(&self) -> Option<&str> {
        match self {
            Self::Var { var } => Some(var.as_str()),
            Self::Literal(_) => None,
        }
    }
}

/// Damage channel matching `tft-sim-core::DamageType`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DamageTypeDef {
    Physical,
    Magic,
    True,
}

/// Originating source tag of a damage event matching `tft-sim-core::DamageSourceTag`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DamageSourceTagDef {
    BasicAttack,
    #[default]
    Spell,
    ItemProc,
    Burn,
    Bleed,
    Reflect,
}

/// Hard-CC interruption policy for active ability executions matching `tft-sim-core::CcInterruptPolicy`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CcInterruptPolicyDef {
    #[default]
    Continue,
    PauseWindup,
    AbortChannel,
}

/// Two-tier untargetability state matching `tft-sim-core::UntargetableState`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum UntargetableStateDef {
    #[default]
    Targetable,
    UntargetableByAttack,
    UntargetableAll,
}

/// Stat categories across the 6-layer unidirectional stat pipeline, matching `tft-sim-core::StatKind`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StatKindDef {
    // Layer 2: flat pools
    MaxHpFlat,
    AdFlat,
    ApFlat,
    ArmorFlat,
    MrFlat,
    CritRateFlat,
    CritMultFlat,
    ManaAmpFlat,
    HealShieldPowerFlat,
    OmnivampFlat,
    FlatDr,
    MoveSpeedPct,
    ArmorFlatShred,
    MrFlatShred,
    ArmorPctShred,
    MrPctShred,
    ArmorIgnoreRatio,
    MrIgnoreRatio,
    VulnerablePct,
    DmgReductionPct,
    WeaknessPct,
    SpellCritSource,
    Unstoppable,
    BonusTrueDmgPct,
    ExecuteThreshold,
    // Layer 3: percentage additive pools
    MaxHpPct,
    AdPct,
    AsPct,
    DmgAmpPct,
    // Layer 4: all-source scalar amplification (19.1 Deathcap / Deathblade)
    AllSourceAdAmp,
    AllSourceApAmp,
    // Layer 5: unidirectional stat conversion
    BonusAsToAdRatio,
    ArmorToApRatio,
    MrToApRatio,
    MaxHpToAdRatio,
    // Layer 6: fixed overrides & caps
    FixedAsOverride,
    AsCapOverride,
}

/// A single static or buff stat modifier entry (`{ "stat": "<StatKindDef>", "value": <f32> }`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatModifierDef {
    #[serde(alias = "kind")]
    pub stat: StatKindDef,
    pub value: f32,
}

/// Predicate evaluated during dirty stat/aura checks for `StackingPolicyDef::DynamicAura`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum DynamicAuraPredicateDef {
    Always,
    SourceAlive,
    HpBelowRatio { ratio: f32 },
    HpAboveRatio { ratio: f32 },
    WithinHexesOfSource { radius_hex: u8, same_team: bool },
}

/// All 6 buff/shield/CC stacking semantics matching `tft-sim-core::StackingPolicy`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "policy")]
pub enum StackingPolicyDef {
    StackCount {
        max: u16,
        #[serde(default)]
        refresh: bool,
    },
    ExclusiveStrongestActive {
        group: u16,
    },
    RefreshDuration,
    IndependentShieldQueue,
    CrowdControlEnvelope,
    DynamicAura {
        predicate: DynamicAuraPredicateDef,
    },
}

/// Payload carried by a buff instance matching `tft-sim-core::BuffKind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum BuffKindDef {
    Stat {
        #[serde(alias = "stat_kind")]
        stat: StatKindDef,
        value: ValueRef,
    },
    Shield {
        amount: ValueRef,
    },
    CrowdControl,
    Taunt,
    Disarm,
    Blind,
    ManaReave {
        #[serde(default = "default_mana_reave_pct")]
        pct: f32,
    },
    Burn {
        dps_pct_max_hp: ValueRef,
    },
    GrievousWounds {
        #[serde(default = "default_grievous_wounds_ratio")]
        ratio: f32,
    },
    Untargetable {
        state: UntargetableStateDef,
    },
}

/// Internal cooldown configuration for per-(EffectId, CasterId, TargetId) throttling.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IcdDef {
    #[serde(default)]
    pub for_periodic_only: bool,
    pub duration_sec: f32,
}

/// Pre-shield damage interceptor schema matching `tft-sim-core::PreShieldInterceptorKind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum InterceptorDefSchema {
    /// Converts `ratio` of post-mitigation Physical/Magic damage into unshielded True bleed over `bleed_duration_sec`.
    DeathsDefiance {
        ratio: f32,
        bleed_duration_sec: f32,
    },
    /// Redirects `ratio` of post-mitigation damage to a linked ally selected by `partner_selector`.
    DamageRedirect {
        ratio: f32,
        #[serde(default)]
        partner_selector: Option<String>,
    },
}

/// Event kinds that can fire item/trait/augment combat triggers.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum TriggerEventDef {
    OnCombatStart,
    OnBasicAttackStart,
    OnBasicAttackHit,
    OnSpellCast,
    OnDamageDealt,
    OnDamageTaken,
    OnKill,
    OnCrit,
    #[serde(alias = "HpBelowRatio")]
    OnHpBelowRatio {
        ratio: f32,
    },
    /// Fires periodically every `interval_sec` seconds while alive (e.g. Sunfire, Redemption, Archangel's).
    OnPeriodic {
        interval_sec: f32,
    },
}

/// Relative target selector for trigger actions matching `tft-sim-core::TriggerTarget`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TriggerTargetDef {
    #[default]
    #[serde(alias = "Self")]
    SelfUnit,
    EventOther,
    CurrentTarget,
    NearestEnemy,
    LowestHpAlly,
    NearestUnburnedEnemyWithin { radius_hex: u8 },
}

/// Declarative action executed when a combat trigger fires.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action")]
pub enum TriggerActionDef {
    ApplyBuff {
        #[serde(default)]
        target: TriggerTargetDef,
        #[serde(default)]
        effect_tag: Option<String>,
        policy: StackingPolicyDef,
        kind: BuffKindDef,
        duration_sec: f32,
    },
    DealDamage {
        #[serde(default = "default_trigger_enemy_target")]
        target: TriggerTargetDef,
        #[serde(default)]
        effect_tag: Option<String>,
        damage_type: DamageTypeDef,
        #[serde(default = "default_item_proc_tag")]
        source_tag: DamageSourceTagDef,
        #[serde(default)]
        base: ValueRef,
        #[serde(default)]
        ad_ratio: ValueRef,
        #[serde(default)]
        ap_ratio: ValueRef,
        #[serde(default)]
        max_hp_ratio: ValueRef,
        #[serde(default)]
        can_crit: bool,
        #[serde(default)]
        execute_threshold: Option<f32>,
        #[serde(default)]
        bypass_shields: bool,
    },
    ApplyShield {
        #[serde(default)]
        target: TriggerTargetDef,
        #[serde(default)]
        effect_tag: Option<String>,
        #[serde(default)]
        base: f32,
        #[serde(default)]
        max_hp_ratio: f32,
        #[serde(default)]
        ap_ratio: f32,
        duration_sec: f32,
    },
    ApplyHeal {
        #[serde(default)]
        target: TriggerTargetDef,
        #[serde(default)]
        base: f32,
        #[serde(default)]
        max_hp_ratio: f32,
        #[serde(default)]
        ap_ratio: f32,
    },
    GrantMana {
        #[serde(default)]
        target: TriggerTargetDef,
        amount: f32,
        #[serde(default = "default_true")]
        apply_mana_amp: bool,
    },
    ClearAggroOnSelf,
    GrantPreShieldInterceptor {
        interceptor: InterceptorDefSchema,
    },
    SetMinHpClamp {
        value: f32,
        #[serde(default)]
        is_ratio: bool,
    },
    SpawnSummon {
        champion_id: String,
        #[serde(default = "default_one_u8_item")]
        count: u8,
        #[serde(default = "default_one_u8_item")]
        max_alive: u8,
        #[serde(default)]
        near_target: bool,
    },
}

/// Wire helper allowing deserialization of either `"actions": [...]` or singular `"action": {...}`.
#[derive(Deserialize)]
struct TriggerDefWire {
    #[serde(default)]
    id: Option<String>,
    event: TriggerEventDef,
    #[serde(default)]
    icd: Option<IcdDef>,
    #[serde(default, alias = "max_triggers_per_combat")]
    max_fires: u16,
    #[serde(default)]
    source_filter: Option<DamageSourceTagDef>,
    #[serde(default)]
    damage_type_filter: Option<DamageTypeDef>,
    #[serde(default)]
    actions: Vec<TriggerActionDef>,
    #[serde(default)]
    action: Option<TriggerActionDef>,
}

/// Trigger definition attached to an item, trait breakpoint, augment, or champion passive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "TriggerDefWire")]
pub struct TriggerDefSchema {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub event: TriggerEventDef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icd: Option<IcdDef>,
    /// `0` means unlimited fires (subject to ICD/causal dedup); `> 0` caps total fires per combat.
    #[serde(default)]
    pub max_fires: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_filter: Option<DamageSourceTagDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damage_type_filter: Option<DamageTypeDef>,
    pub actions: Vec<TriggerActionDef>,
}

impl From<TriggerDefWire> for TriggerDefSchema {
    fn from(mut wire: TriggerDefWire) -> Self {
        if let Some(single) = wire.action.take() {
            wire.actions.push(single);
        }
        Self {
            id: wire.id,
            event: wire.event,
            icd: wire.icd,
            max_fires: wire.max_fires,
            source_filter: wire.source_filter,
            damage_type_filter: wire.damage_type_filter,
            actions: wire.actions,
        }
    }
}

/// Item tier / category classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ItemCategory {
    Component,
    Completed,
    Radiant,
    Artifact,
    Emblem,
    Consumable,
}

/// Complete JSON schema for an entry in `items.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemDef {
    pub id: String,
    pub name: String,
    pub category: ItemCategory,
    #[serde(default)]
    pub fidelity: Fidelity,
    #[serde(default)]
    pub unique: bool,
    #[serde(default)]
    pub recipe: Option<[String; 2]>,
    #[serde(default)]
    pub grants_trait: Option<String>,
    #[serde(default)]
    pub modifiers: Vec<StatModifierDef>,
    #[serde(default)]
    pub triggers: Vec<TriggerDefSchema>,
    #[serde(default)]
    pub interceptors: Vec<InterceptorDefSchema>,
}
