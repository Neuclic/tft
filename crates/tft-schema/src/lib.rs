#![forbid(unsafe_code)]

//! Strongly-typed JSON data contracts, replay/bench schemas, and strict contract validation
//! for the TFT v3.0 cross-season combat and macro simulation stack (`tft-schema`).

pub mod bench;
pub mod champion;
pub mod fidelity;
pub mod item;
pub mod macro_rules;
pub mod manifest;
pub mod matchup;
pub mod replay;
pub mod trait_augment;
pub mod validation;

pub use bench::{
    ItemCraftCandidate, TftBenchCase, TftBenchCategory, TftBenchPayload, TftBenchSuite,
};
pub use champion::{
    AbilityStepDef, ChampionDef, ChampionStats, FormulaScale, FormulaTerm, MultiTargetModeDef,
    SpellDef, TargetSelectorDef, UnlockConditionDetail, UnlockConditionRef,
};
pub use fidelity::{Fidelity, FidelitySummary};
pub use item::{
    BuffKindDef, CcInterruptPolicyDef, DamageSourceTagDef, DamageTypeDef,
    DynamicAuraPredicateDef, IcdDef, InterceptorDefSchema, ItemCategory, ItemDef,
    StackingPolicyDef, StatKindDef, StatModifierDef, TriggerActionDef, TriggerDefSchema,
    TriggerEventDef, TriggerTargetDef, UntargetableStateDef, ValueRef,
};
pub use macro_rules::{
    MacroRules, RoundKind, RoundTimelineEntry, StreakTier, UnlockableChampionRule,
};
pub use manifest::{BoardConfig, Manifest, OvertimeConfig, RoleConfig, RoleKey};
pub use matchup::{
    DamageFlagsOverrides, ManaOnAttackTimingDef, MatchupFile, RangeMetricDef, SimConfigOverrides,
    StatAmpScopeDef, TeamSetup, UnitPlacement, VulnerabilityModeDef,
};
pub use replay::{
    BoardDims, ReplayFrame, ReplayOutcome, ReplayProjectileFrame, ReplayRecording,
    ReplayShieldSlice, ReplayTraceEvent, ReplayUnitFrame, ReplayUnitMeta, ReplayUnitStats,
    ReplayZoneFrame,
};
pub use trait_augment::{
    AugmentDef, AugmentKind, AugmentTier, MacroTriggerDef, TargetScope, TraitBreakpointDef,
    TraitDef, TraitsAndAugmentsFile,
};
pub use validation::{
    validate_datapack, validate_matchup, DataPackAuditReport, FidelityReport, LoadError,
    SeasonDataPack, ValidationError, EXPECTED_BOARD_COLS, EXPECTED_BOARD_ROWS,
    MAX_ABILITY_REGISTERS, MAX_ITEMS_PER_UNIT, PLAYER_LOCAL_ROWS,
};
