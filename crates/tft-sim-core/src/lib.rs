//! Deterministic zero-heap-allocation TFT combat simulation kernel (`tft-sim-core`).

pub mod causal;
pub mod combat_math;
pub mod config;
pub mod engine;
pub mod fixed_vec;
pub mod rng;
pub mod state;
pub mod stats;
pub mod types;

#[cfg(test)]
mod tests;

pub use causal::{CombatTrace, TraceEntry};
pub use config::{
    BudgetKind, DamageFlags, ManaOnAttackTiming, RangeMetric, SimConfig, SimError, StatAmpScope,
    VulnerabilityMode,
};
pub use engine::{outcome_hash, run_combat, state_hash, step_tick};
pub use fixed_vec::{CapacityError, FixedVec};
pub use rng::{rand_f32_01, rand_u64, RngChannel};
pub use state::{
    AaPhase, AbilityExecution, AbilityRegistry, BaseStats, BuffInstance, CombatHookFn,
    CombatSnapshot, ComputedStats, DashState, HitSnapshot, IcdEntry, MoveState, Projectile,
    StaticUnitMods, SummonTemplate, ThiefPoolEntry, UnitState, Zone,
};
pub use types::{
    AbilityProgram, AbilityProgramId, AbilityStep, BuffKind, CcInterruptPolicy, CombatLootEvent,
    CombatOutcomeSummary, CombatWinner, DamageFormula, DamageSourceTag, DamageType,
    DynamicAuraPredicate, EffectId, HookId, MultiTargetMode, PreShieldInterceptor,
    PreShieldInterceptorKind, Role, StackingPolicy, StatKind, StatModifier, TargetSelector, Team,
    TriggerAction, TriggerDef, TriggerEventKind, TriggerId, TriggerTarget, UnitId,
    UnitPostCombatDelta, UnlockQuestDelta, UntargetableState, MAX_ABILITY_STEPS, MAX_BUFFS,
    MAX_EXECUTIONS, MAX_ICD_ENTRIES, MAX_PROGRAMS, MAX_PROJECTILES, MAX_UNITS,
    MAX_UNIT_INTERCEPTORS, MAX_UNIT_TRIGGERS, MAX_ZONES,
};
