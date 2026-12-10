//! Simulation configuration switches and fail-loud error types.

use core::fmt;

/// Controls whether all-source scalar amp (Deathcap/Deathblade) scales bonus stats only
/// or total stats including base values.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum StatAmpScope {
    BonusOnly,
    #[default]
    TotalIncludingBase,
}

/// Controls the metric used for attack range checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum RangeMetric {
    #[default]
    EuclideanCircle,
    HexSteps,
}

/// Controls how vulnerability (`1 + sum(Vuln)`) combines with damage amplification and DR.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum VulnerabilityMode {
    #[default]
    IndependentMultiplier,
    AdditiveWithDmgAmp,
}

/// Controls when basic attacks grant their `mana_on_attack` active mana.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ManaOnAttackTiming {
    #[default]
    OnAttackFire,
    OnAttackHit,
}

/// Edge-case boolean interaction matrix calibrated via G5 reality alignment.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DamageFlags {
    pub spell_true_dmg_takes_amp: bool,
    pub item_proc_takes_amp: bool,
    pub shred_applies_on_triggering_hit: bool,
    pub mana_lock_ticks_while_stunned: bool,
}

impl Default for DamageFlags {
    fn default() -> Self {
        Self {
            spell_true_dmg_takes_amp: true,
            item_proc_takes_amp: false,
            shred_applies_on_triggering_hit: false,
            mana_lock_ticks_while_stunned: true,
        }
    }
}

/// Simulation physics and anti-loop parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SimConfig {
    pub dt: f32,
    pub overtime_start_sec: f32,
    pub hard_timeout_sec: f32,
    pub overtime_dmg_amp_per_sec: f32,
    pub overtime_as_pct_per_sec: f32,
    pub overtime_heal_shield_cut_per_sec: f32,
    pub overtime_cc_cut_per_sec: f32,
    pub overtime_cut_cap: f32,
    pub overtime_move_speed_bonus: f32,
    pub base_move_sec_per_hex: f32,
    pub base_crit_mult: f32,
    pub excess_crit_to_dmg_ratio: f32,
    pub extra_spell_crit_bonus: f32,
    pub default_as_cap: f32,
    pub grievous_wounds_ratio: f32,
    pub tank_pre_mit_mana: f32,
    pub tank_post_mit_mana: f32,
    pub non_tank_pre_mit_mana: f32,
    pub non_tank_post_mit_mana: f32,
    pub global_mana_gain_mult: f32,
    pub global_damage_mult: f32,
    pub global_spell_damage_mult: f32,
    pub global_shield_mult: f32,
    pub global_heal_mult: f32,
    pub min_spell_cast_lock_sec: f32,
    pub require_target_in_range_for_spell: bool,
    pub latent_team_power_sigma: f32,
    pub latent_unit_power_sigma: f32,
    pub enable_mana_banking: bool,
    pub stat_amp_scope: StatAmpScope,
    pub range_metric: RangeMetric,
    pub vuln_mode: VulnerabilityMode,
    pub true_takes_vulnerable: bool,
    pub hitbox_tile_switch_progress: f32,
    pub scale_aa_on_as_change: bool,
    pub cast_interrupts_windup: bool,
    pub mana_on_attack_timing: ManaOnAttackTiming,
    pub damage_flags: DamageFlags,
    pub max_causal_depth: u8,
    pub max_events_per_tick: u32,
    pub trace_mode: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 30.0,
            overtime_start_sec: 30.0,
            hard_timeout_sec: 45.0,
            overtime_dmg_amp_per_sec: 0.10,
            overtime_as_pct_per_sec: 0.10,
            overtime_heal_shield_cut_per_sec: 0.10,
            overtime_cc_cut_per_sec: 0.10,
            overtime_cut_cap: 0.70,
            overtime_move_speed_bonus: 0.50,
            base_move_sec_per_hex: 0.45,
            base_crit_mult: 1.40,
            excess_crit_to_dmg_ratio: 0.50,
            extra_spell_crit_bonus: 0.10,
            default_as_cap: 5.0,
            grievous_wounds_ratio: 0.33,
            tank_pre_mit_mana: 0.01,
            tank_post_mit_mana: 0.03,
            non_tank_pre_mit_mana: 0.0,
            non_tank_post_mit_mana: 0.0,
            global_mana_gain_mult: 1.0,
            global_damage_mult: 1.0,
            global_spell_damage_mult: 1.0,
            global_shield_mult: 1.0,
            global_heal_mult: 1.0,
            min_spell_cast_lock_sec: 0.0,
            require_target_in_range_for_spell: false,
            latent_team_power_sigma: 0.0,
            latent_unit_power_sigma: 0.0,
            enable_mana_banking: true,
            stat_amp_scope: StatAmpScope::TotalIncludingBase,
            range_metric: RangeMetric::EuclideanCircle,
            vuln_mode: VulnerabilityMode::IndependentMultiplier,
            true_takes_vulnerable: true,
            hitbox_tile_switch_progress: 0.50,
            scale_aa_on_as_change: true,
            cast_interrupts_windup: false,
            mana_on_attack_timing: ManaOnAttackTiming::OnAttackFire,
            damage_flags: DamageFlags::default(),
            max_causal_depth: 16,
            max_events_per_tick: 1024,
            trace_mode: false,
        }
    }
}

/// Identifies which safety budget or fixed container capacity was exceeded.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BudgetKind {
    CausalDepth,
    EventsPerTick,
    FixedCapacity(&'static str),
}

/// Explicit simulation errors (Fail-Loud, never silent event dropping).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SimError {
    BudgetExceeded {
        tick: u32,
        time_sec: f32,
        kind: BudgetKind,
        depth: u8,
        events_processed: u32,
    },
    InvalidSetup(&'static str),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::BudgetExceeded {
                tick,
                time_sec,
                kind,
                depth,
                events_processed,
            } => write!(
                f,
                "simulation budget exceeded at tick {tick} ({time_sec:.3}s): {kind:?} (depth={depth}, events={events_processed})"
            ),
            SimError::InvalidSetup(msg) => write!(f, "invalid simulation setup: {msg}"),
        }
    }
}

impl std::error::Error for SimError {}
