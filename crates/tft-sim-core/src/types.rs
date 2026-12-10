//! Core identifiers, constants, stat modifiers, ability bytecode, triggers, and outcome contracts.

use crate::fixed_vec::FixedVec;
use tft_board::TileId;

pub const MAX_UNITS: usize = 32;
pub const MAX_PROJECTILES: usize = 96;
pub const MAX_ZONES: usize = 32;
pub const MAX_BUFFS: usize = 512;
pub const MAX_EXECUTIONS: usize = 32;
pub const MAX_ICD_ENTRIES: usize = 256;
pub const MAX_UNIT_TRIGGERS: usize = 32;
pub const MAX_UNIT_INTERCEPTORS: usize = 8;
pub const MAX_ABILITY_STEPS: usize = 24;
pub const MAX_PROGRAMS: usize = 128;

/// Stable unit index within `CombatSnapshot::units`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnitId(pub u16);

impl UnitId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opposing team side.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Team {
    Blue = 0,
    Red = 1,
}

impl Team {
    #[inline]
    pub const fn opponent(self) -> Self {
        match self {
            Self::Blue => Self::Red,
            Self::Red => Self::Blue,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Champion combat role (drives default mana & target priority).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Tank,
    Fighter,
    Assassin,
    Marksman,
    Caster,
    Specialist,
}

impl Role {
    /// 15.1 official tie-breaking priority: Tank (3) > Fighter/Marksman/Caster/Specialist (2) > Assassin (1).
    #[inline]
    pub const fn target_priority(self) -> u8 {
        match self {
            Self::Tank => 3,
            Self::Fighter | Self::Marksman | Self::Caster | Self::Specialist => 2,
            Self::Assassin => 1,
        }
    }

    /// Default per-attack mana generation for the role.
    #[inline]
    pub const fn default_mana_on_attack(self) -> f32 {
        match self {
            Self::Tank => 5.0,
            Self::Fighter | Self::Assassin | Self::Marksman => 10.0,
            Self::Caster => 7.0,
            Self::Specialist => 0.0,
        }
    }

    /// Default passive mana per second for the role.
    #[inline]
    pub const fn default_mana_per_sec(self) -> f32 {
        match self {
            Self::Caster => 2.0,
            _ => 0.0,
        }
    }
}

/// Index into `AbilityRegistry::programs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AbilityProgramId(pub u16);

/// Identifier for effects, buffs, and ICD triplets.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EffectId(pub u32);

/// Identifier for triggers used in causal chain deduplication.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TriggerId(pub u16);

/// Identifier for custom `InvokeCombatHook` callbacks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HookId(pub u16);

/// Damage channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DamageType {
    Physical,
    Magic,
    True,
}

/// Originating source tag of a damage event.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DamageSourceTag {
    BasicAttack,
    Spell,
    ItemProc,
    Burn,
    Bleed,
    Reflect,
}

/// Fine-grained hard-CC interruption policy for active `AbilityExecution`s.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum CcInterruptPolicy {
    /// Default for regular spells: execution continues advancing under hard CC.
    #[default]
    Continue,
    /// Explicit windup pause: pauses timers during hard CC and resumes after.
    PauseWindup,
    /// Explicit channel abort: aborts execution immediately if not Unstoppable; no mana refund.
    AbortChannel,
}

/// Two-tier untargetability states.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum UntargetableState {
    #[default]
    Targetable,
    /// Cannot be targeted or hit by basic attacks; still affected by ground/AoE spells.
    UntargetableByAttack,
    /// Homing projectiles fizzle and immune to AoE selection.
    UntargetableAll,
}

/// Predicate evaluated during dirty stat / aura checks for `DynamicAura`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum DynamicAuraPredicate {
    Always,
    SourceAlive,
    HpBelowRatio(f32),
    HpAboveRatio(f32),
    WithinHexesOfSource { radius_hex: u8, same_team: bool },
}

/// Exact 6 stacking policies for buffs, shields, and crowd control.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum StackingPolicy {
    StackCount { max: u16, refresh: bool },
    ExclusiveStrongestActive { group: u16 },
    RefreshDuration,
    IndependentShieldQueue,
    CrowdControlEnvelope,
    DynamicAura { predicate: DynamicAuraPredicate },
}

/// Stat categories across the 6-layer acyclic stat pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StatKind {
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
    // Layer 3: pct additive pools
    MaxHpPct,
    AdPct,
    AsPct,
    DmgAmpPct,
    // Layer 4: all-source scalar amp
    AllSourceAdAmp,
    AllSourceApAmp,
    // Layer 5: unidirectional conversion
    BonusAsToAdRatio,
    ArmorToApRatio,
    MrToApRatio,
    MaxHpToAdRatio,
    // Layer 6: overrides & caps
    FixedAsOverride,
    AsCapOverride,
}

/// A single stat modifier contribution.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StatModifier {
    pub kind: StatKind,
    pub value: f32,
}

/// Payload carried by a `BuffInstance`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BuffKind {
    Stat(StatModifier),
    Shield { amount: f32 },
    CrowdControl,
    Taunt,
    Disarm,
    Blind,
    ManaReave { pct: f32 },
    Burn { dps_pct_max_hp: f32 },
    GrievousWounds { ratio: f32 },
    Untargetable(UntargetableState),
}

/// Kind of pre-shield damage interceptor.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PreShieldInterceptorKind {
    /// Converts `ratio` of post-mitigation Physical/Magic damage into unshielded True bleed over `bleed_duration_sec`.
    DeathsDefiance { ratio: f32, bleed_duration_sec: f32 },
    /// Redirects `ratio` of post-mitigation damage to `partner`.
    DamageRedirect { partner: UnitId, ratio: f32 },
}

/// Pre-shield damage interceptor attached to a unit.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PreShieldInterceptor {
    pub id: EffectId,
    pub kind: PreShieldInterceptorKind,
}

/// Event kinds that can fire unit triggers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TriggerEventKind {
    OnCombatStart,
    OnBasicAttackStart,
    OnBasicAttackHit,
    OnSpellCast,
    OnDamageDealt,
    OnDamageTaken,
    OnKill,
    OnCrit,
    OnHpBelowRatio(f32),
    /// Fires periodically every `interval_sec` seconds while the unit is alive (e.g. Sunfire, Redemption, Archangel's).
    OnPeriodic { interval_sec: f32 },
}

/// Relative target selector for trigger actions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TriggerTarget {
    SelfUnit,
    EventOther,
    CurrentTarget,
    NearestEnemy,
    LowestHpAlly,
    NearestUnburnedEnemyWithin { radius_hex: u8 },
}

/// Declarative action executed when a trigger fires.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TriggerAction {
    ApplyBuff {
        target: TriggerTarget,
        effect_id: EffectId,
        policy: StackingPolicy,
        kind: BuffKind,
        duration_sec: f32,
    },
    DealDamage {
        target: TriggerTarget,
        effect_id: EffectId,
        damage_type: DamageType,
        source_tag: DamageSourceTag,
        base: f32,
        ad_ratio: f32,
        ap_ratio: f32,
        max_hp_ratio: f32,
        can_crit: bool,
        execute_threshold: Option<f32>,
        bypass_shields: bool,
    },
    ApplyShield {
        target: TriggerTarget,
        effect_id: EffectId,
        base: f32,
        max_hp_ratio: f32,
        ap_ratio: f32,
        duration_sec: f32,
    },
    ApplyHeal {
        target: TriggerTarget,
        base: f32,
        max_hp_ratio: f32,
        ap_ratio: f32,
    },
    GrantMana {
        target: TriggerTarget,
        amount: f32,
        apply_mana_amp: bool,
    },
    ClearAggroOnSelf,
    GrantPreShieldInterceptor {
        interceptor: PreShieldInterceptor,
    },
    SetMinHpClamp {
        value: f32,
        is_ratio: bool,
    },
    SpawnSummon {
        template_id: u16,
        count: u8,
        max_alive: u8,
        near_target: bool,
    },
}

/// Trigger definition stored on a `UnitState`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TriggerDef {
    pub id: TriggerId,
    pub effect_id: EffectId,
    pub event: TriggerEventKind,
    pub icd_sec: f32,
    pub icd_periodic_only: bool,
    /// `0` means unlimited fires (subject to ICD/dedup); `> 0` caps total fires per combat.
    pub max_fires: u16,
    pub source_filter: Option<DamageSourceTag>,
    /// Optional damage-channel filter (e.g. `Physical` for Last Whisper, `Magic` for Blighted Jewel).
    pub damage_type_filter: Option<DamageType>,
    pub action: TriggerAction,
}

/// Multi-target selection mode inside `AbilityStep::DealDamageMulti`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MultiTargetMode {
    LowestHpEnemies,
    HighestHpEnemies,
    NearestEnemiesToCaster,
    NearestEnemiesToTarget,
    FarthestLineThrough,
}

/// Target selection rule inside `AbilityStep`s.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TargetSelector {
    CurrentTarget,
    NearestEnemy,
    FarthestEnemy,
    LowestHpEnemy,
    LowestHpAlly,
    SelfUnit,
    UnitReg(u8),
}

/// Damage scaling formula for spell steps.
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub struct DamageFormula {
    pub flat: f32,
    pub ad_ratio: f32,
    pub ap_ratio: f32,
    pub target_max_hp_ratio: f32,
    pub caster_max_hp_ratio: f32,
    pub target_missing_hp_ratio: f32,
    pub armor_ratio: f32,
    pub mr_ratio: f32,
    pub ad_as_ratio: f32,
}

/// Flat bytecode instructions for champion abilities.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AbilityStep {
    Wait {
        duration_sec: f32,
    },
    SetNumReg {
        reg: u8,
        value: f32,
    },
    JumpBack {
        target_pc: u16,
        counter_idx: u8,
        max_iters: u8,
    },
    SelectTarget {
        selector: TargetSelector,
        save_unit_reg: u8,
    },
    DealDamage {
        target: TargetSelector,
        effect_id: EffectId,
        damage_type: DamageType,
        source_tag: DamageSourceTag,
        formula: DamageFormula,
        can_crit: bool,
        execute_threshold: Option<f32>,
        on_kill_inc_reg: Option<u8>,
    },
    SpawnProjectile {
        target: TargetSelector,
        effect_id: EffectId,
        damage_type: DamageType,
        source_tag: DamageSourceTag,
        formula: DamageFormula,
        speed_hex_per_sec: f32,
        homing: bool,
        can_crit: bool,
        execute_threshold: Option<f32>,
        aoe_radius_hex: Option<f32>,
        on_kill_inc_reg: Option<u8>,
    },
    ApplyShield {
        target: TargetSelector,
        effect_id: EffectId,
        base: f32,
        max_hp_ratio: f32,
        ap_ratio: f32,
        ad_ratio: f32,
        duration_sec: f32,
    },
    ApplyHeal {
        target: TargetSelector,
        base: f32,
        max_hp_ratio: f32,
        ap_ratio: f32,
        ad_ratio: f32,
    },
    ApplyBuff {
        target: TargetSelector,
        effect_id: EffectId,
        policy: StackingPolicy,
        kind: BuffKind,
        duration_sec: f32,
    },
    SpawnZone {
        target: TargetSelector,
        effect_id: EffectId,
        radius_hex: f32,
        duration_sec: f32,
        tick_interval_sec: f32,
        damage_type: DamageType,
        formula: DamageFormula,
        can_crit: bool,
        is_friendly: bool,
    },
    DashBehindTarget {
        target: TargetSelector,
        speed_hex_per_sec: f32,
        pass_effect_id: EffectId,
        pass_damage_type: DamageType,
        pass_formula: DamageFormula,
        on_kill_inc_reg: Option<u8>,
    },
    GrantManaFromReg {
        target: TargetSelector,
        reg: u8,
        mana_per_count: f32,
        apply_mana_amp: bool,
    },
    InvokeCombatHook {
        hook_id: HookId,
        /// Star-resolved numeric balance parameters passed from JSON `vars` (zero-alloc `Copy`).
        vars: [f32; 4],
    },
    DealDamageMulti {
        mode: MultiTargetMode,
        anchor: TargetSelector,
        max_targets: u8,
        radius_hex: f32,
        falloff_per_target: f32,
        effect_id: EffectId,
        damage_type: DamageType,
        source_tag: DamageSourceTag,
        formula: DamageFormula,
        can_crit: bool,
        execute_threshold: Option<f32>,
        on_kill_inc_reg: Option<u8>,
        apply_cc: Option<(BuffKind, f32)>,
        heal_pct_of_raw: f32,
    },
    EmpowerAttacks {
        duration_sec: f32,
        max_attacks: u8,
        extra_targets: u8,
        aa_mult: f32,
        bonus_damage_type: DamageType,
        bonus_formula: DamageFormula,
    },
    SpawnSummon {
        template_id: u16,
        count: u8,
        max_alive: u8,
        near_target: bool,
        hp_ap_scale: f32,
        ad_ap_scale: f32,
    },
    KnockbackTarget {
        target: TargetSelector,
        distance_hex: u8,
        stun_sec: f32,
    },
}

/// Immutable ability bytecode program.
#[derive(Clone, Debug, PartialEq)]
pub struct AbilityProgram {
    pub id: AbilityProgramId,
    pub mana_lock_sec: f32,
    pub lock_move: bool,
    pub lock_attack: bool,
    pub cc_policy: CcInterruptPolicy,
    pub can_spell_crit: bool,
    pub steps: FixedVec<AbilityStep, MAX_ABILITY_STEPS>,
}

/// Winner of a simulated combat.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CombatWinner {
    Blue,
    Red,
    Draw,
}

/// Per-unit post-combat statistics and permanent stack deltas.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UnitPostCombatDelta {
    pub unit_id: UnitId,
    pub team: Team,
    pub champion_uid: u64,
    pub survived: bool,
    pub is_summon: bool,
    pub remaining_hp: f32,
    pub first_cast_time_sec: Option<f32>,
    pub spell_cast_count: u16,
    pub damage_dealt: f32,
    pub phy_dmg_dealt: f32,
    pub mag_dmg_dealt: f32,
    pub true_dmg_dealt: f32,
    pub damage_blocked: f32,
    pub damage_taken: f32,
    pub healing_done: f32,
    pub shielding_done: f32,
    pub shield_absorbed_done: f32,
    pub shield_absorbed_taken: f32,
    pub kills: u16,
    pub permanent_stacks_gained: u16,
}

/// Economy / loot drop event produced during combat.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CombatLootEvent {
    pub team: Team,
    pub source_unit: UnitId,
    pub kind_code: u16,
    pub amount: u16,
}

/// S19 unlockable champion quest counter delta produced during combat.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnlockQuestDelta {
    pub team: Team,
    pub quest_id: u16,
    pub delta: u32,
}

/// Fixed-capacity combat outcome contract returned to `tft-macro-env`.
#[derive(Clone, Debug, PartialEq)]
pub struct CombatOutcomeSummary {
    pub winner: CombatWinner,
    pub duration_sec: f32,
    pub surviving_non_summon_count: [u8; 2],
    pub unit_deltas: FixedVec<UnitPostCombatDelta, MAX_UNITS>,
    pub economy_events: FixedVec<CombatLootEvent, 16>,
    pub quest_counters: FixedVec<UnlockQuestDelta, 16>,
}

/// Target tile lookup helper re-exported for convenience.
#[inline]
pub fn tile_center(tile: TileId) -> (f32, f32) {
    tile.center_xy()
}
