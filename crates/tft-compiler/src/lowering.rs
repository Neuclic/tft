//! Schema-to-kernel lowering helpers, deterministic `EffectId` allocation, and `SimConfig` building.

use crate::error::CompileError;
use std::collections::BTreeMap;
use tft_schema::{
    BuffKindDef, CcInterruptPolicyDef, DamageFlagsOverrides, DamageSourceTagDef, DamageTypeDef,
    DynamicAuraPredicateDef, ManaOnAttackTimingDef, Manifest, MultiTargetModeDef, RangeMetricDef,
    RoleKey, SimConfigOverrides, SpellDef, StackingPolicyDef, StatAmpScopeDef, StatKindDef,
    TargetSelectorDef, TriggerEventDef, TriggerTargetDef, UntargetableStateDef, ValueRef,
    VulnerabilityModeDef,
};
use tft_sim_core::{
    BuffKind, CcInterruptPolicy, DamageSourceTag, DamageType, DynamicAuraPredicate, EffectId,
    ManaOnAttackTiming, MultiTargetMode, RangeMetric, Role, SimConfig, StackingPolicy,
    StatAmpScope, StatKind, StatModifier, TargetSelector, TriggerEventKind, TriggerTarget,
    UntargetableState, VulnerabilityMode,
};

const NAMED_EFFECT_ID_BASE: u32 = 1_000;
const UNTAGGED_EFFECT_ID_BASE: u32 = 0x2000_0000;
const INTERCEPTOR_EFFECT_ID_BASE: u32 = 0x3000_0000;
const TRIGGER_ICD_EFFECT_ID_BASE: u32 = 0x4000_0000;

/// Deterministic `EffectId` allocator that interns named `effect_tag`s so stacking/refresh
/// policies match across triggers while isolating untagged effects and per-action ICDs.
#[derive(Clone, Debug, Default)]
pub struct EffectIdTable {
    named: BTreeMap<String, EffectId>,
    next_named: u32,
    next_untagged: u32,
    next_interceptor: u32,
    next_trigger_icd: u32,
}

impl EffectIdTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a stable `EffectId` for `effect_tag` (interned when `Some`, unique when `None`).
    pub fn resolve_tag(&mut self, tag: Option<&str>) -> EffectId {
        match tag.filter(|t| !t.trim().is_empty()) {
            Some(name) => {
                if let Some(&id) = self.named.get(name) {
                    return id;
                }
                let id = EffectId(NAMED_EFFECT_ID_BASE + self.next_named);
                self.next_named = self.next_named.wrapping_add(1);
                self.named.insert(name.to_string(), id);
                id
            }
            None => {
                let id = EffectId(UNTAGGED_EFFECT_ID_BASE + self.next_untagged);
                self.next_untagged = self.next_untagged.wrapping_add(1);
                id
            }
        }
    }

    /// Returns a unique `EffectId` dedicated to a single expanded trigger action's ICD tracking.
    pub fn alloc_trigger_icd(&mut self) -> EffectId {
        let id = EffectId(TRIGGER_ICD_EFFECT_ID_BASE + self.next_trigger_icd);
        self.next_trigger_icd = self.next_trigger_icd.wrapping_add(1);
        id
    }

    /// Returns a unique `EffectId` for a pre-shield damage interceptor instance.
    pub fn alloc_interceptor(&mut self) -> EffectId {
        let id = EffectId(INTERCEPTOR_EFFECT_ID_BASE + self.next_interceptor);
        self.next_interceptor = self.next_interceptor.wrapping_add(1);
        id
    }
}

/// Returns a `SimConfigOverrides` populated with all 9 PLAN §10 v3.0 default calibration switches
/// plus the extended Macro-G5 physics calibration knobs.
pub fn default_sim_config_overrides() -> SimConfigOverrides {
    let d = SimConfig::default();
    SimConfigOverrides {
        dt: Some(d.dt),
        overtime_start_sec: None,
        hard_timeout_sec: None,
        base_move_sec_per_hex: None,
        base_crit_mult: None,
        default_as_cap: None,
        grievous_wounds_ratio: None,
        tank_pre_mit_mana: None,
        tank_post_mit_mana: None,
        non_tank_pre_mit_mana: Some(d.non_tank_pre_mit_mana),
        non_tank_post_mit_mana: Some(d.non_tank_post_mit_mana),
        global_mana_gain_mult: Some(d.global_mana_gain_mult),
        global_damage_mult: Some(d.global_damage_mult),
        global_spell_damage_mult: Some(d.global_spell_damage_mult),
        global_shield_mult: Some(d.global_shield_mult),
        global_heal_mult: Some(d.global_heal_mult),
        min_spell_cast_lock_sec: Some(d.min_spell_cast_lock_sec),
        require_target_in_range_for_spell: Some(d.require_target_in_range_for_spell),
        latent_team_power_sigma: Some(d.latent_team_power_sigma),
        latent_unit_power_sigma: Some(d.latent_unit_power_sigma),
        enable_mana_banking: Some(d.enable_mana_banking),
        stat_amp_scope: Some(match d.stat_amp_scope {
            StatAmpScope::BonusOnly => StatAmpScopeDef::BonusOnly,
            StatAmpScope::TotalIncludingBase => StatAmpScopeDef::TotalIncludingBase,
        }),
        range_metric: Some(match d.range_metric {
            RangeMetric::EuclideanCircle => RangeMetricDef::EuclideanCircle,
            RangeMetric::HexSteps => RangeMetricDef::HexSteps,
        }),
        vuln_mode: Some(match d.vuln_mode {
            VulnerabilityMode::IndependentMultiplier => {
                VulnerabilityModeDef::IndependentMultiplier
            }
            VulnerabilityMode::AdditiveWithDmgAmp => VulnerabilityModeDef::AdditiveWithDmgAmp,
        }),
        true_takes_vulnerable: Some(d.true_takes_vulnerable),
        hitbox_tile_switch_progress: Some(d.hitbox_tile_switch_progress),
        scale_aa_on_as_change: Some(d.scale_aa_on_as_change),
        cast_interrupts_windup: Some(d.cast_interrupts_windup),
        mana_on_attack_timing: Some(match d.mana_on_attack_timing {
            ManaOnAttackTiming::OnAttackFire => ManaOnAttackTimingDef::OnAttackFire,
            ManaOnAttackTiming::OnAttackHit => ManaOnAttackTimingDef::OnAttackHit,
        }),
        damage_flags: Some(DamageFlagsOverrides {
            spell_true_dmg_takes_amp: Some(d.damage_flags.spell_true_dmg_takes_amp),
            item_proc_takes_amp: Some(d.damage_flags.item_proc_takes_amp),
            shred_applies_on_triggering_hit: Some(d.damage_flags.shred_applies_on_triggering_hit),
            mana_lock_ticks_while_stunned: Some(d.damage_flags.mana_lock_ticks_while_stunned),
        }),
        max_causal_depth: None,
        max_events_per_tick: None,
        trace_mode: None,
    }
}

/// Applies optional `SimConfigOverrides` (including all 9 PLAN §10 G5 switches) onto `cfg`.
pub fn apply_sim_config_overrides(cfg: &mut SimConfig, ovr: &SimConfigOverrides) {
    if let Some(dt) = ovr.dt {
        cfg.dt = dt;
    }
    if let Some(start) = ovr.overtime_start_sec {
        cfg.overtime_start_sec = start;
    }
    if let Some(timeout) = ovr.hard_timeout_sec {
        cfg.hard_timeout_sec = timeout;
    }
    if let Some(mv) = ovr.base_move_sec_per_hex {
        cfg.base_move_sec_per_hex = mv;
    }
    if let Some(cm) = ovr.base_crit_mult {
        cfg.base_crit_mult = cm;
    }
    if let Some(cap) = ovr.default_as_cap {
        cfg.default_as_cap = cap;
    }
    if let Some(gw) = ovr.grievous_wounds_ratio {
        cfg.grievous_wounds_ratio = gw;
    }
    if let Some(v) = ovr.tank_pre_mit_mana {
        cfg.tank_pre_mit_mana = v;
    }
    if let Some(v) = ovr.tank_post_mit_mana {
        cfg.tank_post_mit_mana = v;
    }
    if let Some(v) = ovr.non_tank_pre_mit_mana {
        cfg.non_tank_pre_mit_mana = v;
    }
    if let Some(v) = ovr.non_tank_post_mit_mana {
        cfg.non_tank_post_mit_mana = v;
    }
    if let Some(v) = ovr.global_mana_gain_mult {
        cfg.global_mana_gain_mult = v;
    }
    if let Some(v) = ovr.global_damage_mult {
        cfg.global_damage_mult = v;
    }
    if let Some(v) = ovr.global_spell_damage_mult {
        cfg.global_spell_damage_mult = v;
    }
    if let Some(v) = ovr.global_shield_mult {
        cfg.global_shield_mult = v;
    }
    if let Some(v) = ovr.global_heal_mult {
        cfg.global_heal_mult = v;
    }
    if let Some(v) = ovr.min_spell_cast_lock_sec {
        cfg.min_spell_cast_lock_sec = v;
    }
    if let Some(v) = ovr.require_target_in_range_for_spell {
        cfg.require_target_in_range_for_spell = v;
    }
    if let Some(v) = ovr.latent_team_power_sigma {
        cfg.latent_team_power_sigma = v;
    }
    if let Some(v) = ovr.latent_unit_power_sigma {
        cfg.latent_unit_power_sigma = v;
    }
    if let Some(banking) = ovr.enable_mana_banking {
        cfg.enable_mana_banking = banking;
    }
    if let Some(scope) = ovr.stat_amp_scope {
        cfg.stat_amp_scope = match scope {
            StatAmpScopeDef::BonusOnly => StatAmpScope::BonusOnly,
            StatAmpScopeDef::TotalIncludingBase => StatAmpScope::TotalIncludingBase,
        };
    }
    if let Some(metric) = ovr.range_metric {
        cfg.range_metric = match metric {
            RangeMetricDef::EuclideanCircle => RangeMetric::EuclideanCircle,
            RangeMetricDef::HexSteps => RangeMetric::HexSteps,
        };
    }
    if let Some(mode) = ovr.vuln_mode {
        cfg.vuln_mode = match mode {
            VulnerabilityModeDef::IndependentMultiplier => {
                VulnerabilityMode::IndependentMultiplier
            }
            VulnerabilityModeDef::AdditiveWithDmgAmp => VulnerabilityMode::AdditiveWithDmgAmp,
        };
    }
    if let Some(tv) = ovr.true_takes_vulnerable {
        cfg.true_takes_vulnerable = tv;
    }
    if let Some(p) = ovr.hitbox_tile_switch_progress {
        cfg.hitbox_tile_switch_progress = p;
    }
    if let Some(scale) = ovr.scale_aa_on_as_change {
        cfg.scale_aa_on_as_change = scale;
    }
    if let Some(interrupt) = ovr.cast_interrupts_windup {
        cfg.cast_interrupts_windup = interrupt;
    }
    if let Some(timing) = ovr.mana_on_attack_timing {
        cfg.mana_on_attack_timing = match timing {
            ManaOnAttackTimingDef::OnAttackFire => ManaOnAttackTiming::OnAttackFire,
            ManaOnAttackTimingDef::OnAttackHit => ManaOnAttackTiming::OnAttackHit,
        };
    }
    if let Some(flags) = &ovr.damage_flags {
        if let Some(v) = flags.spell_true_dmg_takes_amp {
            cfg.damage_flags.spell_true_dmg_takes_amp = v;
        }
        if let Some(v) = flags.item_proc_takes_amp {
            cfg.damage_flags.item_proc_takes_amp = v;
        }
        if let Some(v) = flags.shred_applies_on_triggering_hit {
            cfg.damage_flags.shred_applies_on_triggering_hit = v;
        }
        if let Some(v) = flags.mana_lock_ticks_while_stunned {
            cfg.damage_flags.mana_lock_ticks_while_stunned = v;
        }
    }
    if let Some(depth) = ovr.max_causal_depth {
        cfg.max_causal_depth = depth;
    }
    if let Some(max_ev) = ovr.max_events_per_tick {
        cfg.max_events_per_tick = max_ev;
    }
    if let Some(trace_mode) = ovr.trace_mode {
        cfg.trace_mode = trace_mode;
    }
}

/// Builds a `SimConfig` from `Manifest` parameters plus optional `MatchupFile` overrides.
pub fn build_sim_config(
    manifest: &Manifest,
    overrides: Option<&SimConfigOverrides>,
) -> SimConfig {
    let mut cfg = SimConfig {
        overtime_start_sec: manifest.overtime.start_sec,
        hard_timeout_sec: manifest.overtime.hard_draw_sec,
        overtime_dmg_amp_per_sec: manifest.overtime.per_sec_dmg_amp,
        overtime_as_pct_per_sec: manifest.overtime.per_sec_as_pct,
        overtime_heal_shield_cut_per_sec: manifest.overtime.per_sec_heal_shield_cut,
        overtime_cc_cut_per_sec: manifest.overtime.per_sec_cc_cut,
        overtime_cut_cap: manifest.overtime.cut_cap,
        overtime_move_speed_bonus: manifest.overtime.move_speed_bonus,
        base_move_sec_per_hex: manifest.board.base_move_sec_per_hex,
        ..SimConfig::default()
    };

    if let Some(tank_cfg) = manifest.roles.get(&RoleKey::Tank) {
        cfg.tank_pre_mit_mana = tank_cfg.pre_mit_mana;
        cfg.tank_post_mit_mana = tank_cfg.post_mit_mana;
    }

    if let Some(ovr) = overrides {
        apply_sim_config_overrides(&mut cfg, ovr);
    }

    cfg
}

#[inline]
pub const fn lower_role(role: RoleKey) -> Role {
    match role {
        RoleKey::Tank => Role::Tank,
        RoleKey::Fighter => Role::Fighter,
        RoleKey::Assassin => Role::Assassin,
        RoleKey::Marksman => Role::Marksman,
        RoleKey::Caster => Role::Caster,
        RoleKey::Specialist => Role::Specialist,
    }
}

#[inline]
pub const fn role_to_str(role: Role) -> &'static str {
    match role {
        Role::Tank => "Tank",
        Role::Fighter => "Fighter",
        Role::Assassin => "Assassin",
        Role::Marksman => "Marksman",
        Role::Caster => "Caster",
        Role::Specialist => "Specialist",
    }
}

#[inline]
pub const fn lower_damage_type(dt: DamageTypeDef) -> DamageType {
    match dt {
        DamageTypeDef::Physical => DamageType::Physical,
        DamageTypeDef::Magic => DamageType::Magic,
        DamageTypeDef::True => DamageType::True,
    }
}

#[inline]
pub const fn lower_source_tag(tag: DamageSourceTagDef) -> DamageSourceTag {
    match tag {
        DamageSourceTagDef::BasicAttack => DamageSourceTag::BasicAttack,
        DamageSourceTagDef::Spell => DamageSourceTag::Spell,
        DamageSourceTagDef::ItemProc => DamageSourceTag::ItemProc,
        DamageSourceTagDef::Burn => DamageSourceTag::Burn,
        DamageSourceTagDef::Bleed => DamageSourceTag::Bleed,
        DamageSourceTagDef::Reflect => DamageSourceTag::Reflect,
    }
}

#[inline]
pub const fn lower_cc_policy(policy: CcInterruptPolicyDef) -> CcInterruptPolicy {
    match policy {
        CcInterruptPolicyDef::Continue => CcInterruptPolicy::Continue,
        CcInterruptPolicyDef::PauseWindup => CcInterruptPolicy::PauseWindup,
        CcInterruptPolicyDef::AbortChannel => CcInterruptPolicy::AbortChannel,
    }
}

#[inline]
pub const fn lower_untargetable(state: UntargetableStateDef) -> UntargetableState {
    match state {
        UntargetableStateDef::Targetable => UntargetableState::Targetable,
        UntargetableStateDef::UntargetableByAttack => UntargetableState::UntargetableByAttack,
        UntargetableStateDef::UntargetableAll => UntargetableState::UntargetableAll,
    }
}

#[inline]
pub const fn lower_stat_kind(kind: StatKindDef) -> StatKind {
    match kind {
        StatKindDef::MaxHpFlat => StatKind::MaxHpFlat,
        StatKindDef::AdFlat => StatKind::AdFlat,
        StatKindDef::ApFlat => StatKind::ApFlat,
        StatKindDef::ArmorFlat => StatKind::ArmorFlat,
        StatKindDef::MrFlat => StatKind::MrFlat,
        StatKindDef::CritRateFlat => StatKind::CritRateFlat,
        StatKindDef::CritMultFlat => StatKind::CritMultFlat,
        StatKindDef::ManaAmpFlat => StatKind::ManaAmpFlat,
        StatKindDef::HealShieldPowerFlat => StatKind::HealShieldPowerFlat,
        StatKindDef::OmnivampFlat => StatKind::OmnivampFlat,
        StatKindDef::FlatDr => StatKind::FlatDr,
        StatKindDef::MoveSpeedPct => StatKind::MoveSpeedPct,
        StatKindDef::ArmorFlatShred => StatKind::ArmorFlatShred,
        StatKindDef::MrFlatShred => StatKind::MrFlatShred,
        StatKindDef::ArmorPctShred => StatKind::ArmorPctShred,
        StatKindDef::MrPctShred => StatKind::MrPctShred,
        StatKindDef::ArmorIgnoreRatio => StatKind::ArmorIgnoreRatio,
        StatKindDef::MrIgnoreRatio => StatKind::MrIgnoreRatio,
        StatKindDef::VulnerablePct => StatKind::VulnerablePct,
        StatKindDef::DmgReductionPct => StatKind::DmgReductionPct,
        StatKindDef::WeaknessPct => StatKind::WeaknessPct,
        StatKindDef::SpellCritSource => StatKind::SpellCritSource,
        StatKindDef::Unstoppable => StatKind::Unstoppable,
        StatKindDef::BonusTrueDmgPct => StatKind::BonusTrueDmgPct,
        StatKindDef::ExecuteThreshold => StatKind::ExecuteThreshold,
        StatKindDef::MaxHpPct => StatKind::MaxHpPct,
        StatKindDef::AdPct => StatKind::AdPct,
        StatKindDef::AsPct => StatKind::AsPct,
        StatKindDef::DmgAmpPct => StatKind::DmgAmpPct,
        StatKindDef::AllSourceAdAmp => StatKind::AllSourceAdAmp,
        StatKindDef::AllSourceApAmp => StatKind::AllSourceApAmp,
        StatKindDef::BonusAsToAdRatio => StatKind::BonusAsToAdRatio,
        StatKindDef::ArmorToApRatio => StatKind::ArmorToApRatio,
        StatKindDef::MrToApRatio => StatKind::MrToApRatio,
        StatKindDef::MaxHpToAdRatio => StatKind::MaxHpToAdRatio,
        StatKindDef::FixedAsOverride => StatKind::FixedAsOverride,
        StatKindDef::AsCapOverride => StatKind::AsCapOverride,
    }
}

#[inline]
pub const fn lower_dynamic_predicate(pred: DynamicAuraPredicateDef) -> DynamicAuraPredicate {
    match pred {
        DynamicAuraPredicateDef::Always => DynamicAuraPredicate::Always,
        DynamicAuraPredicateDef::SourceAlive => DynamicAuraPredicate::SourceAlive,
        DynamicAuraPredicateDef::HpBelowRatio { ratio } => {
            DynamicAuraPredicate::HpBelowRatio(ratio)
        }
        DynamicAuraPredicateDef::HpAboveRatio { ratio } => {
            DynamicAuraPredicate::HpAboveRatio(ratio)
        }
        DynamicAuraPredicateDef::WithinHexesOfSource {
            radius_hex,
            same_team,
        } => DynamicAuraPredicate::WithinHexesOfSource {
            radius_hex,
            same_team,
        },
    }
}

#[inline]
pub const fn lower_stacking_policy(policy: StackingPolicyDef) -> StackingPolicy {
    match policy {
        StackingPolicyDef::StackCount { max, refresh } => {
            StackingPolicy::StackCount { max, refresh }
        }
        StackingPolicyDef::ExclusiveStrongestActive { group } => {
            StackingPolicy::ExclusiveStrongestActive { group }
        }
        StackingPolicyDef::RefreshDuration => StackingPolicy::RefreshDuration,
        StackingPolicyDef::IndependentShieldQueue => StackingPolicy::IndependentShieldQueue,
        StackingPolicyDef::CrowdControlEnvelope => StackingPolicy::CrowdControlEnvelope,
        StackingPolicyDef::DynamicAura { predicate } => StackingPolicy::DynamicAura {
            predicate: lower_dynamic_predicate(predicate),
        },
    }
}

#[inline]
pub const fn lower_multi_target_mode(mode: MultiTargetModeDef) -> MultiTargetMode {
    match mode {
        MultiTargetModeDef::LowestHpEnemies => MultiTargetMode::LowestHpEnemies,
        MultiTargetModeDef::HighestHpEnemies => MultiTargetMode::HighestHpEnemies,
        MultiTargetModeDef::NearestEnemiesToCaster => MultiTargetMode::NearestEnemiesToCaster,
        MultiTargetModeDef::NearestEnemiesToTarget => MultiTargetMode::NearestEnemiesToTarget,
        MultiTargetModeDef::FarthestLineThrough => MultiTargetMode::FarthestLineThrough,
    }
}

#[inline]
pub const fn lower_target_selector(selector: TargetSelectorDef) -> TargetSelector {
    match selector {
        TargetSelectorDef::CurrentTarget => TargetSelector::CurrentTarget,
        TargetSelectorDef::NearestEnemy => TargetSelector::NearestEnemy,
        TargetSelectorDef::FarthestEnemy => TargetSelector::FarthestEnemy,
        TargetSelectorDef::LowestHpEnemy => TargetSelector::LowestHpEnemy,
        TargetSelectorDef::LowestHpAlly => TargetSelector::LowestHpAlly,
        TargetSelectorDef::SelfUnit => TargetSelector::SelfUnit,
        TargetSelectorDef::UnitReg(r) => TargetSelector::UnitReg(r),
    }
}

#[inline]
pub const fn lower_trigger_target(target: TriggerTargetDef) -> TriggerTarget {
    match target {
        TriggerTargetDef::SelfUnit => TriggerTarget::SelfUnit,
        TriggerTargetDef::EventOther => TriggerTarget::EventOther,
        TriggerTargetDef::CurrentTarget => TriggerTarget::CurrentTarget,
        TriggerTargetDef::NearestEnemy => TriggerTarget::NearestEnemy,
        TriggerTargetDef::LowestHpAlly => TriggerTarget::LowestHpAlly,
        TriggerTargetDef::NearestUnburnedEnemyWithin { radius_hex } => {
            TriggerTarget::NearestUnburnedEnemyWithin { radius_hex }
        }
    }
}

#[inline]
pub const fn lower_trigger_event(event: TriggerEventDef) -> TriggerEventKind {
    match event {
        TriggerEventDef::OnCombatStart => TriggerEventKind::OnCombatStart,
        TriggerEventDef::OnBasicAttackStart => TriggerEventKind::OnBasicAttackStart,
        TriggerEventDef::OnBasicAttackHit => TriggerEventKind::OnBasicAttackHit,
        TriggerEventDef::OnSpellCast => TriggerEventKind::OnSpellCast,
        TriggerEventDef::OnDamageDealt => TriggerEventKind::OnDamageDealt,
        TriggerEventDef::OnDamageTaken => TriggerEventKind::OnDamageTaken,
        TriggerEventDef::OnKill => TriggerEventKind::OnKill,
        TriggerEventDef::OnCrit => TriggerEventKind::OnCrit,
        TriggerEventDef::OnHpBelowRatio { ratio } => TriggerEventKind::OnHpBelowRatio(ratio),
        TriggerEventDef::OnPeriodic { interval_sec } => {
            TriggerEventKind::OnPeriodic { interval_sec }
        }
    }
}

/// Optional spell-variable resolution context for champion spell steps and champion passives.
pub struct SpellVarContext<'a> {
    pub champion_id: &'a str,
    pub spell: &'a SpellDef,
    pub star_idx: usize,
}

impl<'a> SpellVarContext<'a> {
    pub fn resolve_var(&self, var_name: &str) -> Result<f32, CompileError> {
        let Some(values) = self.spell.vars.get(var_name) else {
            return Err(CompileError::MissingSpellVar {
                champion_id: self.champion_id.to_string(),
                var_name: var_name.to_string(),
            });
        };
        if values.is_empty() {
            return Err(CompileError::MissingSpellVar {
                champion_id: self.champion_id.to_string(),
                var_name: var_name.to_string(),
            });
        }
        let idx = self.star_idx.min(values.len() - 1);
        Ok(values[idx])
    }
}

/// Resolves a `ValueRef` into a concrete `f32`, optionally consulting `SpellVarContext`.
pub fn resolve_value_ref(
    value_ref: &ValueRef,
    spell_ctx: Option<&SpellVarContext<'_>>,
    context_label: &str,
) -> Result<f32, CompileError> {
    match value_ref {
        ValueRef::Literal(v) => Ok(*v),
        ValueRef::Var { var } => match spell_ctx {
            Some(ctx) => ctx.resolve_var(var),
            None => Err(CompileError::UnexpectedSpellVar {
                var_name: var.clone(),
                context: context_label.to_string(),
            }),
        },
    }
}

/// Lowers a `BuffKindDef` into `tft-sim-core::BuffKind`.
pub fn lower_buff_kind(
    kind: &BuffKindDef,
    spell_ctx: Option<&SpellVarContext<'_>>,
    context_label: &str,
) -> Result<BuffKind, CompileError> {
    match kind {
        BuffKindDef::Stat { stat, value } => Ok(BuffKind::Stat(StatModifier {
            kind: lower_stat_kind(*stat),
            value: resolve_value_ref(value, spell_ctx, context_label)?,
        })),
        BuffKindDef::Shield { amount } => Ok(BuffKind::Shield {
            amount: resolve_value_ref(amount, spell_ctx, context_label)?,
        }),
        BuffKindDef::CrowdControl => Ok(BuffKind::CrowdControl),
        BuffKindDef::Taunt => Ok(BuffKind::Taunt),
        BuffKindDef::Disarm => Ok(BuffKind::Disarm),
        BuffKindDef::Blind => Ok(BuffKind::Blind),
        BuffKindDef::ManaReave { pct } => Ok(BuffKind::ManaReave { pct: *pct }),
        BuffKindDef::Burn { dps_pct_max_hp } => Ok(BuffKind::Burn {
            dps_pct_max_hp: resolve_value_ref(dps_pct_max_hp, spell_ctx, context_label)?,
        }),
        BuffKindDef::GrievousWounds { ratio } => Ok(BuffKind::GrievousWounds { ratio: *ratio }),
        BuffKindDef::Untargetable { state } => {
            Ok(BuffKind::Untargetable(lower_untargetable(*state)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tft_schema::{DamageFlagsOverrides, ManaOnAttackTimingDef};

    #[test]
    fn default_sim_config_overrides_covers_all_9_switches_and_roundtrips() {
        let ovr = default_sim_config_overrides();
        assert!(ovr.dt.is_some());
        assert!(ovr.hitbox_tile_switch_progress.is_some());
        assert!(ovr.stat_amp_scope.is_some());
        assert!(ovr.range_metric.is_some());
        assert_eq!(ovr.scale_aa_on_as_change, Some(true));
        assert_eq!(ovr.cast_interrupts_windup, Some(false));
        assert_eq!(
            ovr.mana_on_attack_timing,
            Some(ManaOnAttackTimingDef::OnAttackFire)
        );
        assert_eq!(ovr.enable_mana_banking, Some(true));
        assert!(ovr.vuln_mode.is_some());
        assert_eq!(ovr.true_takes_vulnerable, Some(true));
        assert!(ovr.damage_flags.is_some());

        let json = serde_json::to_string(&ovr).expect("serialize default overrides");
        let parsed: SimConfigOverrides =
            serde_json::from_str(&json).expect("deserialize default overrides");
        assert_eq!(ovr, parsed);

        let mut cfg = SimConfig::default();
        apply_sim_config_overrides(&mut cfg, &parsed);
        assert_eq!(cfg, SimConfig::default());
    }

    #[test]
    fn apply_sim_config_overrides_applies_switch5_and_all_flags() {
        let mut cfg = SimConfig::default();
        let ovr = SimConfigOverrides {
            dt: Some(1.0 / 60.0),
            hitbox_tile_switch_progress: Some(1.0),
            stat_amp_scope: Some(StatAmpScopeDef::BonusOnly),
            range_metric: Some(RangeMetricDef::HexSteps),
            scale_aa_on_as_change: Some(false),
            cast_interrupts_windup: Some(true),
            mana_on_attack_timing: Some(ManaOnAttackTimingDef::OnAttackHit),
            enable_mana_banking: Some(false),
            vuln_mode: Some(VulnerabilityModeDef::AdditiveWithDmgAmp),
            true_takes_vulnerable: Some(false),
            damage_flags: Some(DamageFlagsOverrides {
                spell_true_dmg_takes_amp: Some(false),
                item_proc_takes_amp: Some(true),
                shred_applies_on_triggering_hit: Some(true),
                mana_lock_ticks_while_stunned: Some(false),
            }),
            ..Default::default()
        };
        apply_sim_config_overrides(&mut cfg, &ovr);

        assert!((cfg.dt - 1.0 / 60.0).abs() < 1e-6);
        assert_eq!(cfg.hitbox_tile_switch_progress, 1.0);
        assert_eq!(cfg.stat_amp_scope, StatAmpScope::BonusOnly);
        assert_eq!(cfg.range_metric, RangeMetric::HexSteps);
        assert!(!cfg.scale_aa_on_as_change);
        assert!(cfg.cast_interrupts_windup);
        assert_eq!(cfg.mana_on_attack_timing, ManaOnAttackTiming::OnAttackHit);
        assert!(!cfg.enable_mana_banking);
        assert_eq!(cfg.vuln_mode, VulnerabilityMode::AdditiveWithDmgAmp);
        assert!(!cfg.true_takes_vulnerable);
        assert!(!cfg.damage_flags.spell_true_dmg_takes_amp);
        assert!(cfg.damage_flags.item_proc_takes_amp);
        assert!(cfg.damage_flags.shred_applies_on_triggering_hit);
        assert!(!cfg.damage_flags.mana_lock_ticks_while_stunned);
    }
}
