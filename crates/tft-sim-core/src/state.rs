//! Stack-inline combat snapshot, unit state, buffs, projectiles, zones, and ability registry.

use crate::config::{SimConfig, SimError};
use crate::fixed_vec::FixedVec;
use crate::types::{
    AbilityProgram, AbilityProgramId, BuffKind, CcInterruptPolicy, CombatLootEvent, DamageFormula,
    DamageSourceTag, DamageType, EffectId, HookId, PreShieldInterceptor, Role, StackingPolicy,
    StatKind, StatModifier, Team, TriggerDef, TriggerEventKind, UnitId, UnlockQuestDelta,
    UntargetableState, MAX_BUFFS, MAX_EXECUTIONS, MAX_ICD_ENTRIES, MAX_PROGRAMS, MAX_PROJECTILES,
    MAX_UNITS, MAX_UNIT_INTERCEPTORS, MAX_UNIT_TRIGGERS, MAX_ZONES,
};
use tft_board::{BOARD_TILES, TileId};

/// Base champion/unit stats before runtime buffs and pipeline layers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaseStats {
    pub max_hp: f32,
    pub ad: f32,
    pub ap: f32,
    pub armor: f32,
    pub mr: f32,
    pub attack_speed: f32,
    pub attack_windup_ratio: f32,
    pub range_hex: u8,
    pub aa_damage_type: DamageType,
    pub aa_projectile_speed_hex: Option<f32>,
    pub crit_rate: f32,
    pub crit_mult: f32,
    pub start_mana: f32,
    pub max_mana: f32,
    pub mana_on_attack: f32,
    pub mana_per_sec: f32,
    pub pre_mit_mana: f32,
    pub post_mit_mana: f32,
    pub move_speed_pct: f32,
    pub omnivamp: f32,
    pub heal_shield_power: f32,
    pub dmg_amp: f32,
    pub non_target_dr: f32,
}

impl BaseStats {
    /// Constructs baseline stats with role defaults for mana generation.
    pub fn for_role(role: Role, max_hp: f32, ad: f32, attack_speed: f32, range_hex: u8) -> Self {
        let (pre_mit_mana, post_mit_mana) = if role == Role::Tank {
            (0.01, 0.03)
        } else {
            (0.0, 0.0)
        };
        let non_target_dr = if role == Role::Assassin { 0.15 } else { 0.0 };
        Self {
            max_hp,
            ad,
            ap: 100.0,
            armor: 30.0,
            mr: 30.0,
            attack_speed,
            attack_windup_ratio: 0.25,
            range_hex,
            aa_damage_type: DamageType::Physical,
            aa_projectile_speed_hex: if range_hex > 1 { Some(12.0) } else { None },
            crit_rate: 0.25,
            crit_mult: 0.0,
            start_mana: 0.0,
            max_mana: 80.0,
            mana_on_attack: role.default_mana_on_attack(),
            mana_per_sec: role.default_mana_per_sec(),
            pre_mit_mana,
            post_mit_mana,
            move_speed_pct: 0.0,
            omnivamp: 0.0,
            heal_shield_power: 0.0,
            dmg_amp: 0.0,
            non_target_dr,
        }
    }
}

/// Cached output of the 6-layer unidirectional stat pipeline.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ComputedStats {
    pub max_hp: f32,
    pub ad: f32,
    pub ap: f32,
    pub armor: f32,
    pub mr: f32,
    pub attack_speed: f32,
    pub crit_rate: f32,
    pub crit_mult: f32,
    pub dmg_amp: f32,
    pub weakness: f32,
    pub vulnerable: f32,
    pub armor_flat_shred: f32,
    pub mr_flat_shred: f32,
    pub armor_pct_shred: f32,
    pub mr_pct_shred: f32,
    pub armor_ignore: f32,
    pub mr_ignore: f32,
    pub mult_dr_factor: f32,
    pub flat_dr: f32,
    pub omnivamp: f32,
    pub heal_shield_power: f32,
    pub mana_amp: f32,
    pub move_speed_mult: f32,
    pub grievous_wounds: f32,
    pub unstoppable: bool,
    pub spell_crit_sources: u16,
    pub extra_spell_crit_mult: f32,
    pub bonus_true_dmg_pct: f32,
    pub execute_threshold: f32,
    pub overtime_heal_shield_cut: f32,
    pub overtime_cc_cut: f32,
}

impl Default for ComputedStats {
    fn default() -> Self {
        Self {
            max_hp: 1000.0,
            ad: 50.0,
            ap: 100.0,
            armor: 30.0,
            mr: 30.0,
            attack_speed: 0.7,
            crit_rate: 0.25,
            crit_mult: 1.40,
            dmg_amp: 0.0,
            weakness: 0.0,
            vulnerable: 0.0,
            armor_flat_shred: 0.0,
            mr_flat_shred: 0.0,
            armor_pct_shred: 0.0,
            mr_pct_shred: 0.0,
            armor_ignore: 0.0,
            mr_ignore: 0.0,
            mult_dr_factor: 1.0,
            flat_dr: 0.0,
            omnivamp: 0.0,
            heal_shield_power: 0.0,
            mana_amp: 0.0,
            move_speed_mult: 1.0,
            grievous_wounds: 0.0,
            unstoppable: false,
            spell_crit_sources: 0,
            extra_spell_crit_mult: 0.0,
            bonus_true_dmg_pct: 0.0,
            execute_threshold: 0.0,
            overtime_heal_shield_cut: 0.0,
            overtime_cc_cut: 0.0,
        }
    }
}

/// Movement interpolation state between two hex tiles.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum MoveState {
    Idle,
    Moving {
        from_tile: TileId,
        to_tile: TileId,
        progress: f32,
        switched_hitbox: bool,
    },
}

/// Normalized `[0.0, 1.0)` basic-attack phase machine.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AaPhase {
    Idle,
    Windup { progress: f32, target: UnitId },
    Backswing { progress: f32 },
}

/// Packed offensive snapshot taken at attack fire or spell projectile spawn.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HitSnapshot {
    pub attacker_id: UnitId,
    pub attacker_team: Team,
    pub effect_id: EffectId,
    pub damage_type: DamageType,
    pub source_tag: DamageSourceTag,
    pub raw_base_damage: f32,
    pub can_crit: bool,
    pub is_crit: bool,
    pub crit_mult: f32,
    pub dmg_amp: f32,
    pub attacker_weakness: f32,
    pub armor_ignore: f32,
    pub mr_ignore: f32,
    pub omnivamp: f32,
    pub execute_threshold: Option<f32>,
    pub bypass_shields: bool,
    pub skip_vuln: bool,
    pub primary_target: Option<UnitId>,
    pub on_kill_reg: Option<(AbilityProgramId, u8)>,
}

/// Runtime buff or shield instance.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BuffInstance {
    pub id: u32,
    pub effect_id: EffectId,
    pub source: UnitId,
    pub target: UnitId,
    pub policy: StackingPolicy,
    pub kind: BuffKind,
    pub stacks: u16,
    pub remaining_sec: f32,
    pub is_permanent: bool,
    pub active: bool,
}

/// In-flight projectile.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Projectile {
    pub id: u32,
    pub target: Option<UnitId>,
    pub target_pos_xy: (f32, f32),
    pub pos_xy: (f32, f32),
    pub speed_hex_per_sec: f32,
    pub homing: bool,
    pub aoe_radius_hex: Option<f32>,
    pub hit: HitSnapshot,
}

/// Persistent ground zone.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Zone {
    pub id: u32,
    pub source: UnitId,
    pub team: Team,
    pub center_xy: (f32, f32),
    pub radius_hex: f32,
    pub remaining_sec: f32,
    pub tick_interval_sec: f32,
    pub tick_accum: f32,
    pub effect_id: EffectId,
    pub damage_type: DamageType,
    pub formula: DamageFormula,
    pub can_crit: bool,
    pub is_friendly: bool,
    pub follow_source: bool,
    pub snapshot_ad: f32,
    pub snapshot_ap: f32,
    pub snapshot_max_hp: f32,
    pub snapshot_dmg_amp: f32,
    pub snapshot_weakness: f32,
    pub snapshot_armor_ignore: f32,
    pub snapshot_mr_ignore: f32,
    pub snapshot_crit_rate: f32,
    pub snapshot_crit_mult: f32,
    pub snapshot_omnivamp: f32,
}

/// Active dash state inside an `AbilityExecution`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DashState {
    pub from_xy: (f32, f32),
    pub to_tile: TileId,
    pub to_xy: (f32, f32),
    pub progress: f32,
    pub switched_hitbox: bool,
    pub speed_hex_per_sec: f32,
    pub hit_mask: u64,
    pub pass_effect_id: EffectId,
    pub pass_damage_type: DamageType,
    pub pass_formula: DamageFormula,
    pub on_kill_inc_reg: Option<u8>,
}

/// Active multi-frame spell coroutine state.
#[derive(Clone, Debug, PartialEq)]
pub struct AbilityExecution {
    pub program_id: AbilityProgramId,
    pub caster: UnitId,
    pub pc: u16,
    pub wait_timer: f32,
    pub lock_move: bool,
    pub lock_attack: bool,
    pub cc_policy: CcInterruptPolicy,
    pub loop_counters: [u8; 2],
    pub unit_regs: [Option<UnitId>; 4],
    pub num_regs: [f32; 4],
    pub dash_state: Option<DashState>,
}

/// Per-triplet internal cooldown entry.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IcdEntry {
    pub effect_id: EffectId,
    pub caster: UnitId,
    pub target: UnitId,
    pub remaining_sec: f32,
    pub periodic_only: bool,
}

/// Pre-folded combat-start static stat modifiers stored directly on `UnitState`.
///
/// Folding permanent static modifiers (from items, traits, augments, and role passives)
/// here instead of pushing permanent `BuffInstance`s eliminates 70-100+ static buff entries
/// on late-game 8v8/9v9/10v10 boards, preventing `MAX_BUFFS` overflow and removing linear
/// buff-scan overhead while preserving bit-exact 6-layer stat pipeline semantics
/// (including `StatAmpScope::BonusOnly` vs `TotalIncludingBase`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StaticUnitMods {
    pub max_hp_flat: f32,
    pub ad_flat: f32,
    pub ap_flat: f32,
    pub armor_flat: f32,
    pub mr_flat: f32,
    pub crit_rate_flat: f32,
    pub crit_mult_flat: f32,
    pub mana_amp_flat: f32,
    pub heal_shield_power_flat: f32,
    pub omnivamp_flat: f32,
    pub flat_dr: f32,
    pub move_speed_pct: f32,
    pub armor_flat_shred: f32,
    pub mr_flat_shred: f32,
    pub armor_pct_shred: f32,
    pub mr_pct_shred: f32,
    pub armor_ignore: f32,
    pub mr_ignore: f32,
    pub vulnerable_pct: f32,
    pub weakness_pct: f32,
    pub mult_dr_factor: f32,
    pub spell_crit_sources: u16,
    pub unstoppable: bool,
    pub bonus_true_dmg_pct: f32,
    pub execute_threshold: f32,
    pub max_hp_pct: f32,
    pub ad_pct: f32,
    pub as_pct: f32,
    pub dmg_amp_pct: f32,
    pub all_source_ad_amp: f32,
    pub all_source_ap_amp: f32,
    pub bonus_as_to_ad: f32,
    pub armor_to_ap: f32,
    pub mr_to_ap: f32,
    pub max_hp_to_ad: f32,
    pub fixed_as_override: Option<f32>,
    pub as_cap_override: Option<f32>,
}

impl Default for StaticUnitMods {
    fn default() -> Self {
        Self {
            max_hp_flat: 0.0,
            ad_flat: 0.0,
            ap_flat: 0.0,
            armor_flat: 0.0,
            mr_flat: 0.0,
            crit_rate_flat: 0.0,
            crit_mult_flat: 0.0,
            mana_amp_flat: 0.0,
            heal_shield_power_flat: 0.0,
            omnivamp_flat: 0.0,
            flat_dr: 0.0,
            move_speed_pct: 0.0,
            armor_flat_shred: 0.0,
            mr_flat_shred: 0.0,
            armor_pct_shred: 0.0,
            mr_pct_shred: 0.0,
            armor_ignore: 0.0,
            mr_ignore: 0.0,
            vulnerable_pct: 0.0,
            weakness_pct: 0.0,
            mult_dr_factor: 1.0,
            spell_crit_sources: 0,
            unstoppable: false,
            bonus_true_dmg_pct: 0.0,
            execute_threshold: 0.0,
            max_hp_pct: 0.0,
            ad_pct: 0.0,
            as_pct: 0.0,
            dmg_amp_pct: 0.0,
            all_source_ad_amp: 0.0,
            all_source_ap_amp: 0.0,
            bonus_as_to_ad: 0.0,
            armor_to_ap: 0.0,
            mr_to_ap: 0.0,
            max_hp_to_ad: 0.0,
            fixed_as_override: None,
            as_cap_override: None,
        }
    }
}

impl StaticUnitMods {
    /// Folds a single static combat-start `StatModifier` into this unit's inline accumulator.
    #[inline]
    pub fn add_modifier(&mut self, modifier: StatModifier) {
        let value = modifier.value;
        match modifier.kind {
            StatKind::MaxHpFlat => self.max_hp_flat += value,
            StatKind::AdFlat => self.ad_flat += value,
            StatKind::ApFlat => self.ap_flat += value,
            StatKind::ArmorFlat => self.armor_flat += value,
            StatKind::MrFlat => self.mr_flat += value,
            StatKind::CritRateFlat => self.crit_rate_flat += value,
            StatKind::CritMultFlat => self.crit_mult_flat += value,
            StatKind::ManaAmpFlat => self.mana_amp_flat += value,
            StatKind::HealShieldPowerFlat => self.heal_shield_power_flat += value,
            StatKind::OmnivampFlat => self.omnivamp_flat += value,
            StatKind::FlatDr => self.flat_dr += value,
            StatKind::MoveSpeedPct => self.move_speed_pct += value,
            StatKind::ArmorFlatShred => self.armor_flat_shred += value,
            StatKind::MrFlatShred => self.mr_flat_shred += value,
            StatKind::ArmorPctShred => self.armor_pct_shred = self.armor_pct_shred.max(value),
            StatKind::MrPctShred => self.mr_pct_shred = self.mr_pct_shred.max(value),
            StatKind::ArmorIgnoreRatio => self.armor_ignore = self.armor_ignore.max(value),
            StatKind::MrIgnoreRatio => self.mr_ignore = self.mr_ignore.max(value),
            StatKind::VulnerablePct => self.vulnerable_pct += value,
            StatKind::WeaknessPct => self.weakness_pct += value,
            StatKind::DmgReductionPct => {
                self.mult_dr_factor *= (1.0 - value).clamp(0.0, 1.0);
            }
            StatKind::SpellCritSource => {
                if value > 0.0 {
                    let count = value.round().max(1.0) as u16;
                    self.spell_crit_sources = self.spell_crit_sources.saturating_add(count);
                }
            }
            StatKind::Unstoppable => {
                if value > 0.0 {
                    self.unstoppable = true;
                }
            }
            StatKind::BonusTrueDmgPct => self.bonus_true_dmg_pct += value,
            StatKind::ExecuteThreshold => {
                self.execute_threshold = self.execute_threshold.max(value);
            }
            StatKind::MaxHpPct => self.max_hp_pct += value,
            StatKind::AdPct => self.ad_pct += value,
            StatKind::AsPct => self.as_pct += value,
            StatKind::DmgAmpPct => self.dmg_amp_pct += value,
            StatKind::AllSourceAdAmp => self.all_source_ad_amp += value,
            StatKind::AllSourceApAmp => self.all_source_ap_amp += value,
            StatKind::BonusAsToAdRatio => self.bonus_as_to_ad += value,
            StatKind::ArmorToApRatio => self.armor_to_ap += value,
            StatKind::MrToApRatio => self.mr_to_ap += value,
            StatKind::MaxHpToAdRatio => self.max_hp_to_ad += value,
            StatKind::FixedAsOverride => {
                self.fixed_as_override = Some(match self.fixed_as_override {
                    Some(prev) => prev.min(value),
                    None => value,
                });
            }
            StatKind::AsCapOverride => {
                self.as_cap_override = Some(match self.as_cap_override {
                    Some(prev) => prev.max(value),
                    None => value,
                });
            }
        }
    }
}

/// Complete state of a single unit on the combat board.
#[derive(Clone, Debug, PartialEq)]
pub struct UnitState {
    pub id: UnitId,
    pub uid: u64,
    pub team: Team,
    pub role: Role,
    pub is_summon: bool,
    pub reserved_tile: TileId,
    pub hitbox_tile: TileId,
    pub pos_xy: (f32, f32),
    pub move_state: MoveState,
    pub alive: bool,
    pub pending_death: bool,
    pub current_hp: f32,
    pub current_mana: f32,
    pub banked_mana: f32,
    pub mana_lock_timer: f32,
    pub cc_timer: f32,
    pub taunt_target: Option<UnitId>,
    pub taunt_timer: f32,
    pub disarm_timer: f32,
    pub blind_timer: f32,
    pub mana_reave_pct: f32,
    pub untargetable: UntargetableState,
    pub target: Option<UnitId>,
    pub aa_phase: AaPhase,
    pub aa_latched_as: f32,
    pub stats_dirty: bool,
    pub base: BaseStats,
    pub static_mods: StaticUnitMods,
    pub computed: ComputedStats,
    pub spell_program: Option<AbilityProgramId>,
    pub spell_cast_count: u16,
    pub first_cast_time_sec: Option<f32>,
    pub bleed_pool: f32,
    pub bleed_dps: f32,
    pub bleed_timer: f32,
    pub bleed_accum: f32,
    pub bleed_source: Option<(UnitId, Team)>,
    pub periodic_mana_accum: f32,
    pub burn_tick_accum: f32,
    pub triggers: FixedVec<TriggerDef, MAX_UNIT_TRIGGERS>,
    pub trigger_fire_counts: [u16; MAX_UNIT_TRIGGERS],
    pub trigger_periodic_accum: [f32; MAX_UNIT_TRIGGERS],
    pub hp_below_armed: [bool; MAX_UNIT_TRIGGERS],
    pub has_periodic_triggers: bool,
    pub interceptors: FixedVec<PreShieldInterceptor, MAX_UNIT_INTERCEPTORS>,
    pub min_hp_clamp: Option<f32>,
    pub crit_counter: u64,
    pub target_counter: u64,
    pub effect_counter: u64,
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
    pub permanent_stacks_initial: u16,
    pub permanent_stacks_gained: u16,
    /// Per-combat multiplicative power factor sampled at tick 0 when latent noise is enabled (`1.0` by default).
    pub latent_power_mult: f32,
    /// Dynamic Thief's Gloves rolling mode (`0=None, 1=Standard, 2=Radiant, 3=LuckyGloves, 4=TankOnly`).
    pub thief_gloves_mode: u8,
    /// Number of temporary items to roll at combat start (`0..=2`).
    pub thief_rolls_needed: u8,
    /// Player tactician level (`1..=10`) used for Thief's Gloves tier weight lookup.
    pub owner_level: u8,
    /// Unit star level (`1..=4`) inherited by mid-combat summons.
    pub star: u8,
    /// Precompiled summon template index (`u16::MAX` for regular non-summon units).
    pub summon_template_id: u16,
    /// Originating summoner `UnitId` for mid-combat summons.
    pub summoner_id: Option<UnitId>,
    /// Remaining duration (seconds) of an active `EmpowerAttacks` window.
    pub emp_timer: f32,
    /// Remaining empowered basic-attack count (`0` means governed by `emp_timer` only).
    pub emp_attacks_left: u8,
    /// Extra secondary targets struck per empowered basic attack.
    pub emp_extra_targets: u8,
    /// Base AA damage multiplier during an `EmpowerAttacks` window (`1.0` default; `0.0` replaces AA with bonus hit).
    pub emp_aa_mult: f32,
    /// Damage type of the empowered basic-attack bonus formula hit.
    pub emp_damage_type: DamageType,
    /// Bonus formula evaluated per empowered basic attack.
    pub emp_bonus_formula: DamageFormula,
    /// Multiplicative outgoing damage factor (`1.0` default; `0.30` for Rakan Boy Band clones).
    pub damage_output_mult: f32,
    /// Number of Trickshot ricochet bounces per basic attack or spell hit (`0` default).
    pub ricochet_count: u8,
    /// Per-bounce damage multiplier for Trickshot ricochets (`0.22` / `0.30`).
    pub ricochet_dmg_ratio: f32,
}

impl UnitState {
    /// Creates a new unit with sensible defaults from `base` stats.
    pub fn new(
        id: UnitId,
        uid: u64,
        team: Team,
        role: Role,
        tile: TileId,
        base: BaseStats,
    ) -> Self {
        let computed = ComputedStats {
            max_hp: base.max_hp,
            ad: base.ad,
            ap: base.ap,
            armor: base.armor,
            mr: base.mr,
            attack_speed: base.attack_speed,
            crit_rate: base.crit_rate.clamp(0.0, 1.0),
            dmg_amp: base.dmg_amp,
            omnivamp: base.omnivamp,
            heal_shield_power: base.heal_shield_power,
            ..Default::default()
        };

        let start_mana = base.start_mana.min(base.max_mana).max(0.0);

        Self {
            id,
            uid,
            team,
            role,
            is_summon: false,
            reserved_tile: tile,
            hitbox_tile: tile,
            pos_xy: tile.center_xy(),
            move_state: MoveState::Idle,
            alive: true,
            pending_death: false,
            current_hp: base.max_hp,
            current_mana: start_mana,
            banked_mana: 0.0,
            mana_lock_timer: 0.0,
            cc_timer: 0.0,
            taunt_target: None,
            taunt_timer: 0.0,
            disarm_timer: 0.0,
            blind_timer: 0.0,
            mana_reave_pct: 0.0,
            untargetable: UntargetableState::Targetable,
            target: None,
            aa_phase: AaPhase::Idle,
            aa_latched_as: 0.0,
            stats_dirty: true,
            base,
            static_mods: StaticUnitMods::default(),
            computed,
            spell_program: None,
            spell_cast_count: 0,
            first_cast_time_sec: None,
            bleed_pool: 0.0,
            bleed_dps: 0.0,
            bleed_timer: 0.0,
            bleed_accum: 0.0,
            bleed_source: None,
            periodic_mana_accum: 0.0,
            burn_tick_accum: 1.0,
            triggers: FixedVec::new(),
            trigger_fire_counts: [0; MAX_UNIT_TRIGGERS],
            trigger_periodic_accum: [0.0; MAX_UNIT_TRIGGERS],
            hp_below_armed: [true; MAX_UNIT_TRIGGERS],
            has_periodic_triggers: false,
            interceptors: FixedVec::new(),
            min_hp_clamp: None,
            crit_counter: 0,
            target_counter: 0,
            effect_counter: 0,
            damage_dealt: 0.0,
            phy_dmg_dealt: 0.0,
            mag_dmg_dealt: 0.0,
            true_dmg_dealt: 0.0,
            damage_blocked: 0.0,
            damage_taken: 0.0,
            healing_done: 0.0,
            shielding_done: 0.0,
            shield_absorbed_done: 0.0,
            shield_absorbed_taken: 0.0,
            kills: 0,
            permanent_stacks_initial: 0,
            permanent_stacks_gained: 0,
            latent_power_mult: 1.0,
            thief_gloves_mode: 0,
            thief_rolls_needed: 0,
            owner_level: 6,
            star: 1,
            summon_template_id: u16::MAX,
            summoner_id: None,
            emp_timer: 0.0,
            emp_attacks_left: 0,
            emp_extra_targets: 0,
            emp_aa_mult: 1.0,
            emp_damage_type: DamageType::Magic,
            emp_bonus_formula: DamageFormula::default(),
            damage_output_mult: 1.0,
            ricochet_count: 0,
            ricochet_dmg_ratio: 0.0,
        }
    }

    /// Returns the unit's effective maximum mana threshold, accounting for active `ManaReave` debuffs.
    #[inline]
    pub fn effective_max_mana(&self) -> f32 {
        if self.base.max_mana <= 0.0 {
            0.0
        } else if self.mana_reave_pct > 0.0 {
            self.base.max_mana * (1.0 + self.mana_reave_pct)
        } else {
            self.base.max_mana
        }
    }

    /// Attaches a trigger and updates the fast-path `has_periodic_triggers` flag.
    #[inline]
    pub fn push_trigger(
        &mut self,
        trigger: TriggerDef,
    ) -> Result<(), crate::fixed_vec::CapacityError> {
        if matches!(trigger.event, TriggerEventKind::OnPeriodic { .. }) {
            self.has_periodic_triggers = true;
        }
        self.triggers.try_push(trigger)
    }
}

/// Zero-heap-allocation flat combat snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct CombatSnapshot {
    pub time_sec: f32,
    pub tick: u32,
    pub match_seed: u64,
    pub next_seq: u32,
    pub overtime_stacks: u16,
    pub overtime_accum: f32,
    pub combat_started_fired: bool,
    pub reserved_mask: u64,
    pub hitbox_grid: [Option<UnitId>; BOARD_TILES],
    pub units: FixedVec<UnitState, MAX_UNITS>,
    pub projectiles: FixedVec<Projectile, MAX_PROJECTILES>,
    pub zones: FixedVec<Zone, MAX_ZONES>,
    pub buffs: FixedVec<BuffInstance, MAX_BUFFS>,
    pub executions: FixedVec<AbilityExecution, MAX_EXECUTIONS>,
    pub icd_table: FixedVec<IcdEntry, MAX_ICD_ENTRIES>,
    pub economy_events: FixedVec<CombatLootEvent, 16>,
    pub quest_counters: FixedVec<UnlockQuestDelta, 16>,
    /// Team-wide remaining capped execute budget (e.g. Pentakill 3/5/7 -> 2/3/4 enemies per combat).
    pub team_execute_budget: [u8; 2],
    /// Team-wide capped execute HP ratio threshold (e.g. Pentakill 0.10).
    pub team_execute_threshold: [f32; 2],
}

impl CombatSnapshot {
    /// Creates an empty combat snapshot with the given deterministic match seed.
    pub fn new(match_seed: u64) -> Self {
        Self {
            time_sec: 0.0,
            tick: 0,
            match_seed,
            next_seq: 1,
            overtime_stacks: 0,
            overtime_accum: 0.0,
            combat_started_fired: false,
            reserved_mask: 0,
            hitbox_grid: [None; BOARD_TILES],
            units: FixedVec::new(),
            projectiles: FixedVec::new(),
            zones: FixedVec::new(),
            buffs: FixedVec::new(),
            executions: FixedVec::new(),
            icd_table: FixedVec::new(),
            economy_events: FixedVec::new(),
            quest_counters: FixedVec::new(),
            team_execute_budget: [0, 0],
            team_execute_threshold: [0.0, 0.0],
        }
    }

    /// Allocates a monotonically increasing sequence number for buff/projectile ordering.
    #[inline]
    pub fn alloc_seq(&mut self) -> u32 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    /// Validates tile occupancy/bounds and inserts a new unit, syncing `reserved_mask` and `hitbox_grid`.
    pub fn add_unit(
        &mut self,
        uid: u64,
        team: Team,
        role: Role,
        tile: TileId,
        base: BaseStats,
    ) -> Result<UnitId, SimError> {
        if tile.index() >= BOARD_TILES {
            return Err(SimError::InvalidSetup("tile out of bounds"));
        }
        if (self.reserved_mask & tile.bit()) != 0 || self.hitbox_grid[tile.index()].is_some() {
            return Err(SimError::InvalidSetup("tile already occupied"));
        }
        if self.units.is_full() {
            return Err(SimError::InvalidSetup("MAX_UNITS exceeded"));
        }
        if !base.max_hp.is_finite()
            || base.max_hp <= 0.0
            || !base.attack_speed.is_finite()
            || base.attack_speed <= 0.0
        {
            return Err(SimError::InvalidSetup(
                "unit max_hp and attack_speed must be finite and positive",
            ));
        }

        let id = UnitId(self.units.len() as u16);
        let unit = UnitState::new(id, uid, team, role, tile, base);
        self.units
            .try_push(unit)
            .map_err(|_| SimError::InvalidSetup("MAX_UNITS exceeded"))?;
        self.reserved_mask |= tile.bit();
        self.hitbox_grid[tile.index()] = Some(id);
        Ok(id)
    }

    /// Returns a reference to a unit by `UnitId`.
    #[inline]
    pub fn unit(&self, id: UnitId) -> Option<&UnitState> {
        self.units.get(id.index())
    }

    /// Returns a mutable reference to a unit by `UnitId`.
    #[inline]
    pub fn unit_mut(&mut self, id: UnitId) -> Option<&mut UnitState> {
        self.units.get_mut(id.index())
    }

    /// Validates snapshot invariants before simulation starts.
    pub fn validate(&self, config: &SimConfig) -> Result<(), SimError> {
        if !config.dt.is_finite() || config.dt <= 0.0 {
            return Err(SimError::InvalidSetup("config.dt must be finite and > 0"));
        }
        if !config.hard_timeout_sec.is_finite() || config.hard_timeout_sec <= 0.0 {
            return Err(SimError::InvalidSetup(
                "config.hard_timeout_sec must be finite and > 0",
            ));
        }
        if !config.overtime_start_sec.is_finite() || config.overtime_start_sec < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.overtime_start_sec must be finite and >= 0",
            ));
        }
        if !config.hitbox_tile_switch_progress.is_finite()
            || !(0.0..=1.0).contains(&config.hitbox_tile_switch_progress)
        {
            return Err(SimError::InvalidSetup(
                "config.hitbox_tile_switch_progress must be in [0.0, 1.0]",
            ));
        }
        if !config.base_move_sec_per_hex.is_finite() || config.base_move_sec_per_hex <= 0.0 {
            return Err(SimError::InvalidSetup(
                "config.base_move_sec_per_hex must be finite and > 0",
            ));
        }
        if !config.global_mana_gain_mult.is_finite() || config.global_mana_gain_mult < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.global_mana_gain_mult must be finite and >= 0",
            ));
        }
        if !config.global_damage_mult.is_finite() || config.global_damage_mult < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.global_damage_mult must be finite and >= 0",
            ));
        }
        if !config.global_spell_damage_mult.is_finite() || config.global_spell_damage_mult < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.global_spell_damage_mult must be finite and >= 0",
            ));
        }
        if !config.global_shield_mult.is_finite() || config.global_shield_mult < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.global_shield_mult must be finite and >= 0",
            ));
        }
        if !config.global_heal_mult.is_finite() || config.global_heal_mult < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.global_heal_mult must be finite and >= 0",
            ));
        }
        if !config.non_tank_pre_mit_mana.is_finite()
            || config.non_tank_pre_mit_mana < 0.0
            || !config.non_tank_post_mit_mana.is_finite()
            || config.non_tank_post_mit_mana < 0.0
            || !config.tank_pre_mit_mana.is_finite()
            || config.tank_pre_mit_mana < 0.0
            || !config.tank_post_mit_mana.is_finite()
            || config.tank_post_mit_mana < 0.0
        {
            return Err(SimError::InvalidSetup(
                "config damage mana ratios must be finite and >= 0",
            ));
        }
        if !config.min_spell_cast_lock_sec.is_finite() || config.min_spell_cast_lock_sec < 0.0 {
            return Err(SimError::InvalidSetup(
                "config.min_spell_cast_lock_sec must be finite and >= 0",
            ));
        }
        if !config.latent_team_power_sigma.is_finite()
            || config.latent_team_power_sigma < 0.0
            || !config.latent_unit_power_sigma.is_finite()
            || config.latent_unit_power_sigma < 0.0
        {
            return Err(SimError::InvalidSetup(
                "config latent power sigmas must be finite and >= 0",
            ));
        }
        if config.max_causal_depth == 0 {
            return Err(SimError::InvalidSetup("max_causal_depth must be > 0"));
        }
        if config.max_events_per_tick == 0 {
            return Err(SimError::InvalidSetup("max_events_per_tick must be > 0"));
        }
        if self.units.is_empty() {
            return Err(SimError::InvalidSetup("snapshot has no units"));
        }
        Ok(())
    }
}

/// Callback signature for custom `InvokeCombatHook` ability steps.
///
/// Receives star-resolved numeric balance parameters `vars: [f32; 4]` from JSON
/// plus the active calibrated `&SimConfig`.
pub type CombatHookFn =
    fn(&mut CombatSnapshot, UnitId, HookId, [f32; 4], &SimConfig) -> Result<(), SimError>;

/// Maximum number of registered custom combat hook callbacks.
pub const MAX_COMBAT_HOOKS: usize = 32;

/// Pre-lowered candidate item entry for dynamic Thief's Gloves combat-start rolling.
#[derive(Clone, Debug, PartialEq)]
pub struct ThiefPoolEntry {
    /// Quality tier `1..=4` used by the official TFT Level 1..=9+ Thief's Gloves tier table.
    pub tier: u8,
    /// `true` if this entry belongs to the Radiant Thief's Gloves pool.
    pub is_radiant: bool,
    /// `true` if this item is unique (cannot roll two copies onto the same unit).
    pub is_unique: bool,
    /// Bitmask of compatible `Role` indices (`1 << (role as u8)`) for `Lucky Gloves` / `Armor Stand`.
    pub role_mask: u8,
    /// Static stat modifiers granted by this temporary item.
    pub modifiers: FixedVec<StatModifier, 8>,
    /// Combat triggers granted by this temporary item.
    pub triggers: FixedVec<TriggerDef, 4>,
    /// Pre-shield interceptors granted by this temporary item.
    pub interceptors: FixedVec<PreShieldInterceptor, 2>,
}

/// Pre-lowered summon unit template for dynamic mid-combat `SpawnSummon` steps and triggers.
#[derive(Clone, Debug, PartialEq)]
pub struct SummonTemplate {
    pub template_id: u16,
    pub champion_uid_tag: u64,
    pub role: Role,
    pub base_by_star: [BaseStats; 4],
    pub team_static_mods: [StaticUnitMods; 2],
    pub spell_by_star: [Option<AbilityProgramId>; 4],
    pub passives: FixedVec<TriggerDef, 8>,
}

/// Immutable registry of ability programs, custom combat hooks, Thief's Gloves pool, and summon templates.
#[derive(Clone)]
pub struct AbilityRegistry {
    pub programs: Vec<AbilityProgram>,
    pub hooks: [Option<CombatHookFn>; MAX_COMBAT_HOOKS],
    pub thief_pool: Vec<ThiefPoolEntry>,
    pub summon_templates: Vec<SummonTemplate>,
}

impl Default for AbilityRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AbilityRegistry {
    /// Creates an empty registry.
    pub const fn new() -> Self {
        Self {
            programs: Vec::new(),
            hooks: [None; MAX_COMBAT_HOOKS],
            thief_pool: Vec::new(),
            summon_templates: Vec::new(),
        }
    }

    /// Registers an ability program and returns its `AbilityProgramId`.
    pub fn register_program(
        &mut self,
        mut program: AbilityProgram,
    ) -> Result<AbilityProgramId, SimError> {
        if self.programs.len() >= MAX_PROGRAMS {
            return Err(SimError::InvalidSetup("MAX_PROGRAMS exceeded"));
        }
        let id = AbilityProgramId(self.programs.len() as u16);
        program.id = id;
        self.programs.push(program);
        Ok(id)
    }

    /// Registers a custom hook callback at `hook_id`.
    pub fn register_hook(&mut self, hook_id: HookId, func: CombatHookFn) -> Result<(), SimError> {
        let idx = hook_id.0 as usize;
        if idx >= MAX_COMBAT_HOOKS {
            return Err(SimError::InvalidSetup("HookId out of bounds"));
        }
        self.hooks[idx] = Some(func);
        Ok(())
    }

    /// Fetches a program by `AbilityProgramId`.
    #[inline]
    pub fn get_program(&self, id: AbilityProgramId) -> Option<&AbilityProgram> {
        self.programs.get(id.0 as usize)
    }

    /// Fetches a hook callback by `HookId`.
    #[inline]
    pub fn get_hook(&self, id: HookId) -> Option<CombatHookFn> {
        self.hooks.get(id.0 as usize).copied().flatten()
    }
}
