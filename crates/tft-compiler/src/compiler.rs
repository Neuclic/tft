//! Core data-driven `SeasonCompiler` and `CompiledMatchup` artifact.

use crate::error::CompileError;
use crate::lowering::{
    apply_sim_config_overrides, build_sim_config, lower_buff_kind, lower_damage_type, lower_role,
    lower_source_tag, lower_stacking_policy, lower_stat_kind, lower_trigger_event,
    lower_trigger_target, resolve_value_ref, role_to_str, EffectIdTable, SpellVarContext,
};
use crate::spell::compile_spell_program_with_summons;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tft_board::{TileId, HEX_DIST};
use tft_schema::{
    validate_datapack, validate_matchup, AugmentDef, BuffKindDef, ChampionDef, DataPackAuditReport,
    InterceptorDefSchema, ItemCategory, ItemDef, MacroTriggerDef, MatchupFile, ReplayUnitMeta,
    SeasonDataPack, SimConfigOverrides, StatKindDef, StatModifierDef, TargetScope, TeamSetup,
    TraitBreakpointDef, TraitDef, TriggerActionDef, TriggerDefSchema,
};
use tft_sim_core::stats::recompute_dirty_units;
use tft_sim_core::{
    AbilityProgramId, AbilityRegistry, BaseStats, BuffKind, CombatOutcomeSummary, CombatSnapshot,
    DamageSourceTag, DamageType, FixedVec, PreShieldInterceptor, PreShieldInterceptorKind, Role,
    SimConfig, SimError, StackingPolicy, StatKind, StatModifier, StaticUnitMods, SummonTemplate,
    Team, ThiefPoolEntry, TriggerAction, TriggerDef, TriggerEventKind, TriggerId, TriggerTarget,
    UnitId, MAX_UNITS,
};

/// A single compiled macro-level hook (from an active trait breakpoint or team augment)
/// preserved on `CompiledMatchup` for `tft-macro-env` (M4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamMacroHook {
    pub team: String,
    pub source_kind: String,
    pub source_id: String,
    pub trigger: MacroTriggerDef,
}

/// Non-combat / economy macro hooks collected during matchup compilation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompiledMacroHooks {
    pub blue: Vec<TeamMacroHook>,
    pub red: Vec<TeamMacroHook>,
}

impl CompiledMacroHooks {
    pub fn is_empty(&self) -> bool {
        self.blue.is_empty() && self.red.is_empty()
    }

    pub fn total_count(&self) -> usize {
        self.blue.len() + self.red.len()
    }
}

/// Fully lowered, zero-alloc-ready combat artifact produced by `SeasonCompiler::compile_matchup`.
#[derive(Clone)]
pub struct CompiledMatchup {
    pub snapshot: CombatSnapshot,
    pub registry: Box<AbilityRegistry>,
    pub config: SimConfig,
    pub units_meta: Vec<ReplayUnitMeta>,
    pub macro_hooks: CompiledMacroHooks,
    pub set_id: String,
    pub patch: String,
    pub stage: u8,
    pub seed: u64,
    pub track_label: String,
}

impl CompiledMatchup {
    /// Runs a full combat simulation on a zero-allocation stack clone of `self.snapshot`.
    pub fn run(&self) -> Result<CombatOutcomeSummary, SimError> {
        let mut snap = self.snapshot.clone();
        tft_sim_core::run_combat(&mut snap, &self.registry, &self.config, None)
    }

    /// Runs a full combat simulation using a custom deterministic `seed`.
    pub fn run_with_seed(&self, seed: u64) -> Result<CombatOutcomeSummary, SimError> {
        let mut snap = self.snapshot.clone();
        snap.match_seed = seed;
        tft_sim_core::run_combat(&mut snap, &self.registry, &self.config, None)
    }

    /// Returns a cloned `CompiledMatchup` with `overrides` applied to `config` and tick-0
    /// cached stats recomputed (ensuring `stat_amp_scope` and all other switches take effect
    /// identically to compiling directly with `matchup.sim_config_overrides`).
    pub fn with_config_overrides(
        &self,
        overrides: &SimConfigOverrides,
    ) -> Result<CompiledMatchup, SimError> {
        let mut cloned = self.clone();
        apply_sim_config_overrides(&mut cloned.config, overrides);
        cloned.snapshot.validate(&cloned.config)?;
        for u in cloned.snapshot.units.as_mut_slice() {
            if u.alive {
                u.stats_dirty = true;
            }
        }
        recompute_dirty_units(&mut cloned.snapshot, &cloned.config);
        if cloned.snapshot.tick == 0 {
            for u in cloned.snapshot.units.as_mut_slice() {
                if u.alive {
                    u.current_hp = u.computed.max_hp;
                }
            }
        }
        Ok(cloned)
    }
}

/// Cross-season data-driven compiler converting validated JSON data packs and matchups into
/// `tft-sim-core` snapshots, registries, and configs with zero hardcoded season/champion names.
#[derive(Clone, Debug)]
pub struct SeasonCompiler {
    pack: SeasonDataPack,
    audit: DataPackAuditReport,
    champion_index: BTreeMap<String, usize>,
    item_index: BTreeMap<String, usize>,
    trait_index: BTreeMap<String, usize>,
    augment_index: BTreeMap<String, usize>,
    thief_pool: Vec<ThiefPoolEntry>,
}

impl SeasonCompiler {
    /// Loads a `SeasonDataPack` from `dir`, validates it via `tft_schema::validate_datapack`,
    /// and constructs a ready `SeasonCompiler`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, CompileError> {
        let pack = SeasonDataPack::load_from_dir(dir)?;
        Self::new(pack)
    }

    /// Validates an in-memory `SeasonDataPack` and builds deterministic entity lookup tables.
    pub fn new(pack: SeasonDataPack) -> Result<Self, CompileError> {
        let audit = validate_datapack(&pack).map_err(CompileError::DataPackValidation)?;

        let champion_index = pack
            .champions
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id.clone(), i))
            .collect();
        let item_index = pack
            .items
            .iter()
            .enumerate()
            .map(|(i, it)| (it.id.clone(), i))
            .collect();
        let trait_index = pack
            .traits_and_augments
            .traits
            .iter()
            .enumerate()
            .map(|(i, tr)| (tr.id.clone(), i))
            .collect();
        let augment_index = pack
            .traits_and_augments
            .augments
            .iter()
            .enumerate()
            .map(|(i, aug)| (aug.id.clone(), i))
            .collect();

        let thief_pool = build_thief_pool(&pack);

        Ok(Self {
            pack,
            audit,
            champion_index,
            item_index,
            trait_index,
            augment_index,
            thief_pool,
        })
    }

    /// Returns the validated underlying `SeasonDataPack`.
    pub fn pack(&self) -> &SeasonDataPack {
        &self.pack
    }

    /// Returns the fidelity and entity-count audit report produced on load.
    pub fn audit_report(&self) -> &DataPackAuditReport {
        &self.audit
    }

    fn champion(&self, id: &str) -> Result<&ChampionDef, CompileError> {
        self.champion_index
            .get(id)
            .map(|&idx| &self.pack.champions[idx])
            .ok_or_else(|| CompileError::UnknownChampion(id.to_string()))
    }

    fn item(&self, id: &str) -> Result<&ItemDef, CompileError> {
        self.item_index
            .get(id)
            .map(|&idx| &self.pack.items[idx])
            .ok_or_else(|| CompileError::UnknownItem(id.to_string()))
    }

    fn augment(&self, id: &str) -> Result<&AugmentDef, CompileError> {
        self.augment_index
            .get(id)
            .map(|&idx| &self.pack.traits_and_augments.augments[idx])
            .ok_or_else(|| CompileError::UnknownAugment(id.to_string()))
    }

    #[allow(dead_code)]
    fn trait_def(&self, id: &str) -> Result<&TraitDef, CompileError> {
        self.trait_index
            .get(id)
            .map(|&idx| &self.pack.traits_and_augments.traits[idx])
            .ok_or_else(|| CompileError::UnknownTrait(id.to_string()))
    }

    /// Compiles a 1v1 `MatchupFile` into a fully initialized, deterministic `CompiledMatchup`.
    pub fn compile_matchup(&self, matchup: &MatchupFile) -> Result<CompiledMatchup, CompileError> {
        validate_matchup(&self.pack, matchup).map_err(CompileError::MatchupValidation)?;

        let total_units = matchup.blue.units.len() + matchup.red.units.len();
        if total_units > MAX_UNITS {
            return Err(CompileError::CapacityExceeded {
                resource: "units",
                context: format!("matchup has {total_units} units (max {MAX_UNITS})"),
            });
        }

        let config = build_sim_config(&self.pack.manifest, matchup.sim_config_overrides.as_ref());
        let mut registry = Box::new(AbilityRegistry::new());
        tft_hooks::register_default_hooks(&mut registry)?;

        let mut snapshot = CombatSnapshot::new(matchup.seed);
        let mut effects = EffectIdTable::new();
        let mut spell_cache: BTreeMap<(String, u8), AbilityProgramId> = BTreeMap::new();
        let mut summon_map: BTreeMap<String, u16> = BTreeMap::new();
        let mut summon_order: Vec<String> = Vec::new();
        let mut units_meta: Vec<ReplayUnitMeta> = Vec::with_capacity(total_units);
        let mut spawned: Vec<SpawnedUnitRecord> = Vec::with_capacity(total_units);

        // 1. Spawn all Blue and Red units with base stats, mirrored coordinates, and compiled spells.
        self.spawn_team_units(
            Team::Blue,
            matchup.stage,
            &matchup.blue,
            &matchup.match_trait_grants,
            &mut snapshot,
            &mut registry,
            &mut effects,
            &mut spell_cache,
            &mut summon_map,
            &mut summon_order,
            &mut units_meta,
            &mut spawned,
        )?;
        self.spawn_team_units(
            Team::Red,
            matchup.stage,
            &matchup.red,
            &matchup.match_trait_grants,
            &mut snapshot,
            &mut registry,
            &mut effects,
            &mut spell_cache,
            &mut summon_map,
            &mut summon_order,
            &mut units_meta,
            &mut spawned,
        )?;

        // Per-unit inline static-modifier accumulators (folded directly onto `UnitState::static_mods`
        // so tick-0 starts with ZERO permanent `BuffInstance`s, maximizing `MAX_BUFFS` headroom and
        // eliminating static buff scans while preserving exact 6-layer `StatAmpScope` semantics).
        let mut unit_mods: Vec<StaticUnitMods> = vec![StaticUnitMods::default(); spawned.len()];
        let mut unit_trigger_seq: Vec<u16> = vec![1u16; spawned.len()];
        let mut macro_hooks = CompiledMacroHooks::default();

        // 2. Role non-mana passives (data-driven from manifest.roles), permanent stacks,
        //    and champion innate modifiers/passives.
        for (u_idx, rec) in spawned.iter().enumerate() {
            let champ = self.champion(&rec.champion_id)?;
            let role_cfg = self
                .pack
                .manifest
                .roles
                .get(&champ.role)
                .ok_or(CompileError::MissingRoleConfig(champ.role))?;

            // 15.4 Fighter (or any role) stage-scaling AS -> inline static `StatKind::AsPct`.
            if let Some((_, &stage_as)) = role_cfg.stage_scaling_as.range(..=matchup.stage).next_back()
            {
                if stage_as != 0.0 {
                    unit_mods[u_idx].add_modifier(StatModifier {
                        kind: StatKind::AsPct,
                        value: stage_as,
                    });
                }
            }

            // Any manifest combat-start role buffs -> inline static modifiers.
            for m in &role_cfg.combat_start_buffs {
                if m.value != 0.0 {
                    unit_mods[u_idx].add_modifier(StatModifier {
                        kind: lower_stat_kind(m.stat),
                        value: m.value,
                    });
                }
            }

            // Cross-round permanent stacks carried into combat from `UnitPlacement::permanent_stacks`.
            if rec.permanent_stacks > 0 {
                let ap_per_stack = rec.permanent_stack_ap_bonus.unwrap_or(6.0);
                unit_mods[u_idx].add_modifier(StatModifier {
                    kind: StatKind::ApFlat,
                    value: (rec.permanent_stacks as f32) * ap_per_stack,
                });
            }

            // Champion innate stat modifiers.
            for m in &champ.innate_modifiers {
                unit_mods[u_idx].add_modifier(StatModifier {
                    kind: lower_stat_kind(m.stat),
                    value: m.value,
                });
            }

            // Champion innate combat triggers (may reference champion spell vars).
            let star_idx = rec.star.saturating_sub(1) as usize;
            let spell_ctx = SpellVarContext {
                champion_id: &champ.id,
                spell: &champ.spell,
                star_idx,
            };
            for trig_schema in &champ.passives {
                let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                    self.intern_summon_template(cid, &mut summon_map, &mut summon_order)
                };
                attach_trigger_schema(
                    &mut snapshot,
                    rec.unit_id,
                    trig_schema,
                    Some(&spell_ctx),
                    &mut effects,
                    &mut unit_trigger_seq[u_idx],
                    &mut resolve_summon,
                    &format!("champion `{}` passive", champ.id),
                )?;
            }
        }

        // 3. Active Team Traits (unique champions + Emblem trait grants + dynamic extra_traits/counts)
        //    with holder_multiplier pre-multiplication and exact Set 19 board-aware rules.
        for (team, setup) in [(Team::Blue, &matchup.blue), (Team::Red, &matchup.red)] {
            let inferred_level = (setup.units.len() as u8)
                .max(matchup.stage.saturating_add(2))
                .clamp(1, 10);
            self.apply_team_traits(
                team,
                matchup.stage,
                inferred_level,
                &setup.extra_trait_counts,
                &spawned,
                &mut snapshot,
                &mut unit_mods,
                &mut unit_trigger_seq,
                &mut effects,
                &mut summon_map,
                &mut summon_order,
                &mut macro_hooks,
            )?;
        }

        // 4. Team Augments (combat modifiers/triggers + macro_hooks).
        self.apply_team_augments(
            Team::Blue,
            &matchup.blue.augments,
            &spawned,
            &mut snapshot,
            &mut unit_mods,
            &mut unit_trigger_seq,
            &mut effects,
            &mut summon_map,
            &mut summon_order,
            &mut macro_hooks,
        )?;
        self.apply_team_augments(
            Team::Red,
            &matchup.red.augments,
            &spawned,
            &mut snapshot,
            &mut unit_mods,
            &mut unit_trigger_seq,
            &mut effects,
            &mut summon_map,
            &mut summon_order,
            &mut macro_hooks,
        )?;

        // 5. Equipped Item modifiers, triggers, and pre-shield interceptors.
        for (u_idx, rec) in spawned.iter().enumerate() {
            for item_id in &rec.items {
                let item = self.item(item_id)?;
                for m in &item.modifiers {
                    unit_mods[u_idx].add_modifier(StatModifier {
                        kind: lower_stat_kind(m.stat),
                        value: m.value,
                    });
                }
                // Role-conditional Adaptive Helm bonus: Tanks/Fighters gain Armor/MR, other roles gain AD/AP.
                if item.id == "DA_AdaptiveHelm" || item.id == "DA_AdaptiveHelm_Radiant" {
                    let is_rad = item.id == "DA_AdaptiveHelm_Radiant";
                    if matches!(rec.role, Role::Tank | Role::Fighter) {
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::ArmorFlat,
                            value: 80.0,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::MrFlat,
                            value: 80.0,
                        });
                    } else {
                        let bonus = if is_rad { 0.35 } else { 0.10 };
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AdPct,
                            value: bonus,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::ApFlat,
                            value: bonus * 100.0,
                        });
                    }
                }
                // Stage-scaled Swiftstriker Emblem bonus true damage on attack.
                if item.id == "DA_Swiftstriker19_Emblem" {
                    let stage_true = match matchup.stage {
                        0..=2 => 20.0,
                        3 => 28.0,
                        4 => 38.0,
                        _ => 52.0,
                    };
                    let tid = TriggerId(unit_trigger_seq[u_idx]);
                    unit_trigger_seq[u_idx] = unit_trigger_seq[u_idx].wrapping_add(1);
                    let trig = TriggerDef {
                        id: tid,
                        effect_id: effects.alloc_trigger_icd(),
                        event: TriggerEventKind::OnBasicAttackHit,
                        icd_sec: 0.0,
                        icd_periodic_only: false,
                        max_fires: 0,
                        source_filter: None,
                        damage_type_filter: None,
                        action: TriggerAction::DealDamage {
                            target: TriggerTarget::EventOther,
                            effect_id: effects.resolve_tag(Some("swift_emb")),
                            damage_type: DamageType::True,
                            source_tag: DamageSourceTag::ItemProc,
                            base: stage_true,
                            ad_ratio: 0.0,
                            ap_ratio: 0.0,
                            max_hp_ratio: 0.0,
                            can_crit: false,
                            execute_threshold: None,
                            bypass_shields: false,
                        },
                    };
                    snapshot.units[rec.unit_id.index()]
                        .push_trigger(trig)
                        .map_err(|_| CompileError::CapacityExceeded {
                            resource: "unit_triggers",
                            context: format!("item `{}` on unit {}", item.id, rec.champion_id),
                        })?;
                    continue;
                }
                for trig_schema in &item.triggers {
                    let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                        self.intern_summon_template(cid, &mut summon_map, &mut summon_order)
                    };
                    attach_trigger_schema(
                        &mut snapshot,
                        rec.unit_id,
                        trig_schema,
                        None,
                        &mut effects,
                        &mut unit_trigger_seq[u_idx],
                        &mut resolve_summon,
                        &format!("item `{}` on unit {}", item.id, rec.champion_id),
                    )?;
                }
                for inter_schema in &item.interceptors {
                    if let Some(inter) = lower_interceptor(
                        &snapshot,
                        rec.unit_id,
                        inter_schema,
                        &mut effects,
                    ) {
                        snapshot.units[rec.unit_id.index()]
                            .interceptors
                            .try_push(inter)
                            .map_err(|_| CompileError::CapacityExceeded {
                                resource: "unit_interceptors",
                                context: format!("item `{}` on unit {}", item.id, rec.champion_id),
                            })?;
                    }
                }
            }
        }

        // 6. Materialize pre-folded static modifiers directly onto `UnitState::static_mods`
        //    (0 permanent `BuffInstance`s allocated at tick 0).
        for (u_idx, rec) in spawned.iter().enumerate() {
            if let Some(u) = snapshot.unit_mut(rec.unit_id) {
                u.static_mods = unit_mods[u_idx];
                u.stats_dirty = true;
            }
        }

        // 7. Populate dynamic Thief's Gloves pool and referenced mid-combat SummonTemplates on `registry`.
        if snapshot
            .units
            .as_slice()
            .iter()
            .any(|u| u.thief_gloves_mode != 0 && u.thief_rolls_needed > 0)
        {
            registry.thief_pool = self.thief_pool.clone();
        }
        if !summon_order.is_empty() {
            self.compile_summon_templates(
                matchup,
                &mut registry,
                &mut effects,
                &mut spell_cache,
                &mut summon_map,
                &mut summon_order,
            )?;
        }

        // 8. Run initial 6-layer stat recomputation so tick-0 stats and full max HP are ready immediately.
        recompute_dirty_units(&mut snapshot, &config);
        for u in snapshot.units.as_mut_slice() {
            if u.alive {
                u.current_hp = u.computed.max_hp;
            }
        }

        let track_label = format!("Simulator ({} {})", self.pack.manifest.set_id, matchup.patch);

        Ok(CompiledMatchup {
            snapshot,
            registry,
            config,
            units_meta,
            macro_hooks,
            set_id: self.pack.manifest.set_id.clone(),
            patch: matchup.patch.clone(),
            stage: matchup.stage,
            seed: matchup.seed,
            track_label,
        })
    }

    fn intern_summon_template(
        &self,
        champion_id: &str,
        summon_map: &mut BTreeMap<String, u16>,
        summon_order: &mut Vec<String>,
    ) -> Result<u16, CompileError> {
        if let Some(&id) = summon_map.get(champion_id) {
            return Ok(id);
        }
        let _ = self.champion(champion_id)?;
        let id = summon_order.len() as u16;
        summon_map.insert(champion_id.to_string(), id);
        summon_order.push(champion_id.to_string());
        Ok(id)
    }

    fn compile_summon_templates(
        &self,
        matchup: &MatchupFile,
        registry: &mut AbilityRegistry,
        effects: &mut EffectIdTable,
        spell_cache: &mut BTreeMap<(String, u8), AbilityProgramId>,
        summon_map: &mut BTreeMap<String, u16>,
        summon_order: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let mut idx = 0usize;
        while idx < summon_order.len() {
            let cid = summon_order[idx].clone();
            let template_id = idx as u16;
            let champ = self.champion(&cid)?;
            let role_cfg = self
                .pack
                .manifest
                .roles
                .get(&champ.role)
                .ok_or(CompileError::MissingRoleConfig(champ.role))?;
            let role = lower_role(champ.role);

            let mut base_by_star = [BaseStats::for_role(role, 500.0, 40.0, 0.7, 1); 4];
            let mut spell_by_star = [None; 4];
            let has_active_spell =
                !champ.spell.steps.is_empty() && champ.stats.max_mana > 0.0;

            for star in 1..=4u8 {
                let s_idx = (star - 1) as usize;
                let hp_idx = s_idx.min(champ.stats.hp.len().saturating_sub(1));
                let ad_idx = s_idx.min(champ.stats.ad.len().saturating_sub(1));
                base_by_star[s_idx] = BaseStats {
                    max_hp: champ.stats.hp[hp_idx],
                    ad: champ.stats.ad[ad_idx],
                    ap: champ.stats.base_ap,
                    armor: champ.stats.armor,
                    mr: champ.stats.mr,
                    attack_speed: champ.stats.attack_speed,
                    attack_windup_ratio: champ.stats.attack_windup_ratio,
                    range_hex: champ.stats.range_hex,
                    aa_damage_type: lower_damage_type(champ.stats.aa_damage_type),
                    aa_projectile_speed_hex: champ.stats.aa_projectile_speed_hex,
                    crit_rate: champ.stats.crit_rate,
                    crit_mult: 0.0,
                    start_mana: champ.stats.start_mana,
                    max_mana: champ.stats.max_mana,
                    mana_on_attack: role_cfg.mana_on_attack,
                    mana_per_sec: role_cfg.mana_per_sec,
                    pre_mit_mana: role_cfg.pre_mit_mana,
                    post_mit_mana: role_cfg.post_mit_mana,
                    move_speed_pct: 0.0,
                    omnivamp: 0.0,
                    heal_shield_power: 0.0,
                    dmg_amp: 0.0,
                    non_target_dr: role_cfg.non_target_damage_reduction.unwrap_or(0.0),
                };

                if has_active_spell {
                    let key = (champ.id.clone(), star);
                    let prog_id = if let Some(&existing) = spell_cache.get(&key) {
                        existing
                    } else {
                        let mut resolve_nested = |nested_cid: &str| -> Result<u16, CompileError> {
                            self.intern_summon_template(nested_cid, summon_map, summon_order)
                        };
                        let prog = compile_spell_program_with_summons(
                            champ,
                            star,
                            effects,
                            &mut resolve_nested,
                        )?;
                        let reg_id = registry.register_program(prog)?;
                        spell_cache.insert(key, reg_id);
                        reg_id
                    };
                    spell_by_star[s_idx] = Some(prog_id);
                }
            }

            let mut base_mods = StaticUnitMods::default();
            if let Some((_, &stage_as)) = role_cfg.stage_scaling_as.range(..=matchup.stage).next_back()
            {
                if stage_as != 0.0 {
                    base_mods.add_modifier(StatModifier {
                        kind: StatKind::AsPct,
                        value: stage_as,
                    });
                }
            }
            for m in &role_cfg.combat_start_buffs {
                if m.value != 0.0 {
                    base_mods.add_modifier(StatModifier {
                        kind: lower_stat_kind(m.stat),
                        value: m.value,
                    });
                }
            }
            for m in &champ.innate_modifiers {
                base_mods.add_modifier(StatModifier {
                    kind: lower_stat_kind(m.stat),
                    value: m.value,
                });
            }

            let mut team_static_mods = [base_mods, base_mods];
            for (t_idx, setup) in [(0usize, &matchup.blue), (1usize, &matchup.red)] {
                for aug_id in &setup.augments {
                    if let Ok(aug) = self.augment(aug_id) {
                        if matches!(aug.target_scope, TargetScope::AllAllies) {
                            for m in &aug.modifiers {
                                team_static_mods[t_idx].add_modifier(StatModifier {
                                    kind: lower_stat_kind(m.stat),
                                    value: m.value,
                                });
                            }
                        }
                    }
                }
            }

            let mut passives: FixedVec<TriggerDef, 8> = FixedVec::new();
            let dummy_snap = CombatSnapshot::new(0);
            let spell_ctx = SpellVarContext {
                champion_id: &champ.id,
                spell: &champ.spell,
                star_idx: 1,
            };
            let mut t_seq = 1u16;
            for trig_schema in &champ.passives {
                let event = lower_trigger_event(trig_schema.event);
                let (icd_sec, icd_periodic_only) = match trig_schema.icd {
                    Some(icd) => (icd.duration_sec, icd.for_periodic_only),
                    None => (0.0, false),
                };
                let source_filter = trig_schema.source_filter.map(lower_source_tag);
                let damage_type_filter = trig_schema.damage_type_filter.map(lower_damage_type);
                for act_schema in &trig_schema.actions {
                    let mut resolve_nested = |nested_cid: &str| -> Result<u16, CompileError> {
                        self.intern_summon_template(nested_cid, summon_map, summon_order)
                    };
                    if let Some(action) = lower_trigger_action(
                        &dummy_snap,
                        UnitId(0),
                        act_schema,
                        Some(&spell_ctx),
                        effects,
                        &mut resolve_nested,
                        "summon passive",
                    )? {
                        let _ = passives.try_push(TriggerDef {
                            id: TriggerId(t_seq),
                            effect_id: effects.alloc_trigger_icd(),
                            event,
                            icd_sec,
                            icd_periodic_only,
                            max_fires: trig_schema.max_fires,
                            source_filter,
                            damage_type_filter,
                            action,
                        });
                        t_seq = t_seq.wrapping_add(1);
                    }
                }
            }

            let mut uid_tag: u64 = 0xCBF2_9CE4_8422_2325;
            for b in cid.as_bytes() {
                uid_tag ^= *b as u64;
                uid_tag = uid_tag.wrapping_mul(0x0000_0100_0000_01B3);
            }

            registry.summon_templates.push(SummonTemplate {
                template_id,
                champion_uid_tag: uid_tag,
                role,
                base_by_star,
                team_static_mods,
                spell_by_star,
                passives,
            });
            idx += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_team_units(
        &self,
        team: Team,
        stage: u8,
        setup: &TeamSetup,
        match_trait_grants: &BTreeMap<String, Vec<String>>,
        snapshot: &mut CombatSnapshot,
        registry: &mut AbilityRegistry,
        effects: &mut EffectIdTable,
        spell_cache: &mut BTreeMap<(String, u8), AbilityProgramId>,
        summon_map: &mut BTreeMap<String, u16>,
        summon_order: &mut Vec<String>,
        units_meta: &mut Vec<ReplayUnitMeta>,
        spawned: &mut Vec<SpawnedUnitRecord>,
    ) -> Result<(), CompileError> {
        let is_blue = team == Team::Blue;
        let team_name = if is_blue { "Blue" } else { "Red" };
        let team_uid_base: u64 = if is_blue { 1_000 } else { 2_000 };
        let inferred_level = (setup.units.len() as u8)
            .max(stage.saturating_add(2))
            .clamp(1, 10);
        let has_lucky_gloves = setup
            .augments
            .iter()
            .any(|a| a.contains("LuckyGloves"));
        let has_armor_stand = setup
            .augments
            .iter()
            .any(|a| a.contains("ArmorStand"));

        for (slot_idx, placement) in setup.units.iter().enumerate() {
            let (global_row, global_col) = placement.resolve_global_tile(is_blue).ok_or(
                CompileError::InvalidTile {
                    team: team_name,
                    row: placement.row,
                    col: placement.col,
                },
            )?;
            let tile = TileId::new(global_row, global_col).ok_or(CompileError::InvalidTile {
                team: team_name,
                row: global_row,
                col: global_col,
            })?;

            let champ = self.champion(&placement.champion_id)?;
            let role_cfg = self
                .pack
                .manifest
                .roles
                .get(&champ.role)
                .ok_or(CompileError::MissingRoleConfig(champ.role))?;
            let role = lower_role(champ.role);
            let star_idx = placement.star.saturating_sub(1) as usize;
            let hp_idx = star_idx.min(champ.stats.hp.len().saturating_sub(1));
            let ad_idx = star_idx.min(champ.stats.ad.len().saturating_sub(1));

            let base_stats = BaseStats {
                max_hp: champ.stats.hp[hp_idx],
                ad: champ.stats.ad[ad_idx],
                ap: champ.stats.base_ap,
                armor: champ.stats.armor,
                mr: champ.stats.mr,
                attack_speed: champ.stats.attack_speed,
                attack_windup_ratio: champ.stats.attack_windup_ratio,
                range_hex: champ.stats.range_hex,
                aa_damage_type: lower_damage_type(champ.stats.aa_damage_type),
                aa_projectile_speed_hex: champ.stats.aa_projectile_speed_hex,
                crit_rate: champ.stats.crit_rate,
                crit_mult: 0.0,
                start_mana: champ.stats.start_mana,
                max_mana: champ.stats.max_mana,
                mana_on_attack: role_cfg.mana_on_attack,
                mana_per_sec: role_cfg.mana_per_sec,
                pre_mit_mana: role_cfg.pre_mit_mana,
                post_mit_mana: role_cfg.post_mit_mana,
                move_speed_pct: 0.0,
                omnivamp: 0.0,
                heal_shield_power: 0.0,
                dmg_amp: 0.0,
                non_target_dr: role_cfg.non_target_damage_reduction.unwrap_or(0.0),
            };

            let uid = team_uid_base + (slot_idx as u64) + 1;
            let unit_id = snapshot.add_unit(uid, team, role, tile, base_stats)?;

            // Compile (or reuse cached) spell bytecode program for `(champion_id, star)`.
            let prog_key = (champ.id.clone(), placement.star);
            let prog_id = if let Some(&existing) = spell_cache.get(&prog_key) {
                existing
            } else {
                let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                    self.intern_summon_template(cid, summon_map, summon_order)
                };
                let program = compile_spell_program_with_summons(
                    champ,
                    placement.star,
                    effects,
                    &mut resolve_summon,
                )?;
                let registered = registry.register_program(program)?;
                spell_cache.insert(prog_key, registered);
                registered
            };
            snapshot.units[unit_id.index()].spell_program = Some(prog_id);
            snapshot.units[unit_id.index()].permanent_stacks_initial = placement.permanent_stacks;
            snapshot.units[unit_id.index()].star = placement.star;
            snapshot.units[unit_id.index()].owner_level = inferred_level;

            let mut has_std_tg = false;
            let mut has_rad_tg = false;
            let mut other_non_emblem_count = 0u8;
            for item_id in &placement.items {
                if is_radiant_thiefs_gloves_id(item_id) {
                    has_rad_tg = true;
                } else if is_thiefs_gloves_id(item_id) {
                    has_std_tg = true;
                } else if let Ok(item_def) = self.item(item_id) {
                    if item_def.category != ItemCategory::Emblem {
                        other_non_emblem_count = other_non_emblem_count.saturating_add(1);
                    }
                }
            }
            if has_rad_tg || has_std_tg {
                let rolls_needed = 2u8.saturating_sub(other_non_emblem_count);
                if rolls_needed > 0 {
                    let mode = if has_rad_tg {
                        2
                    } else if has_armor_stand && champ.id.contains("Dummy") {
                        4
                    } else if has_lucky_gloves {
                        3
                    } else {
                        1
                    };
                    snapshot.units[unit_id.index()].thief_gloves_mode = mode;
                    snapshot.units[unit_id.index()].thief_rolls_needed = rolls_needed;
                }
            }

            // Detect per-stack AP bonus if this champion's compiled spell invokes `permanent_stack_on_cast`.
            let permanent_stack_ap_bonus = registry.get_program(prog_id).and_then(|prog| {
                prog.steps.as_slice().iter().find_map(|step| match *step {
                    tft_sim_core::AbilityStep::InvokeCombatHook { hook_id, vars }
                        if hook_id == tft_hooks::HOOK_PERMANENT_STACK_ON_CAST =>
                    {
                        Some(if vars[0] > 0.0 && vars[0].is_finite() {
                            vars[0]
                        } else {
                            6.0
                        })
                    }
                    _ => None,
                })
            });

            // Compute unit's effective traits (innate traits + per-unit extra_traits +
            // match-level dynamic traits such as S19 DA_Collab19 + Emblem `grants_trait`).
            let mut innate_traits: BTreeSet<String> = champ.traits.iter().cloned().collect();
            for extra_tr in &placement.extra_traits {
                if !extra_tr.trim().is_empty() {
                    innate_traits.insert(extra_tr.clone());
                }
            }
            for (trait_id, champ_ids) in match_trait_grants {
                if !trait_id.trim().is_empty() && champ_ids.iter().any(|cid| cid == &champ.id) {
                    innate_traits.insert(trait_id.clone());
                }
            }
            let mut effective_traits: BTreeSet<String> = innate_traits.clone();
            let mut emblem_traits: BTreeSet<String> = BTreeSet::new();
            for item_id in &placement.items {
                let item = self.item(item_id)?;
                if let Some(tr) = &item.grants_trait {
                    if !innate_traits.contains(tr) {
                        emblem_traits.insert(tr.clone());
                    }
                    effective_traits.insert(tr.clone());
                }
            }

            let meta_traits: Vec<String> = effective_traits.iter().cloned().collect();
            units_meta.push(ReplayUnitMeta {
                unit_id: unit_id.0,
                uid,
                team: team_name.to_string(),
                champion_id: champ.id.clone(),
                name: champ.name.clone(),
                star: placement.star,
                role: role_to_str(role).to_string(),
                traits: meta_traits,
                items: placement.items.clone(),
                max_mana: champ.stats.max_mana,
                range_hex: champ.stats.range_hex,
            });

            let local_row = if placement.is_player_local_coords {
                placement.row
            } else if is_blue {
                global_row.saturating_sub(4)
            } else {
                3u8.saturating_sub(global_row)
            };

            spawned.push(SpawnedUnitRecord {
                unit_id,
                team,
                champion_id: champ.id.clone(),
                cost: champ.cost,
                role,
                local_row,
                star: placement.star,
                permanent_stacks: placement.permanent_stacks,
                permanent_stack_ap_bonus,
                items: placement.items.clone(),
                innate_traits,
                emblem_traits,
                effective_traits,
            });
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_team_traits(
        &self,
        team: Team,
        _stage: u8,
        inferred_level: u8,
        extra_trait_counts: &BTreeMap<String, u8>,
        spawned: &[SpawnedUnitRecord],
        snapshot: &mut CombatSnapshot,
        unit_mods: &mut [StaticUnitMods],
        unit_trigger_seq: &mut [u16],
        effects: &mut EffectIdTable,
        summon_map: &mut BTreeMap<String, u16>,
        summon_order: &mut Vec<String>,
        macro_hooks: &mut CompiledMacroHooks,
    ) -> Result<(), CompileError> {
        let team_name = if team == Team::Blue { "Blue" } else { "Red" };

        // Boy Band (DA_Rakan19): replays include placeable clones alongside the main Rakan.
        // Official clone stats: 50% max HP and 30% damage dealt. Keep primary at 100%, nerf clones.
        {
            let mut rakan_indices: Vec<usize> = spawned
                .iter()
                .enumerate()
                .filter(|(_, r)| r.team == team && r.champion_id == "DA_Rakan19")
                .map(|(i, _)| i)
                .collect();
            if rakan_indices.len() >= 2 {
                rakan_indices.sort_by(|&a, &b| {
                    spawned[b]
                        .star
                        .cmp(&spawned[a].star)
                        .then_with(|| spawned[b].items.len().cmp(&spawned[a].items.len()))
                        .then_with(|| a.cmp(&b))
                });
                for &clone_idx in &rakan_indices[1..] {
                    let uid = spawned[clone_idx].unit_id;
                    if let Some(u) = snapshot.unit_mut(uid) {
                        u.base.max_hp *= 0.50;
                        u.damage_output_mult = 0.30;
                    }
                }
            }
        }

        // Count unique champions per innate trait + each unit receiving a non-redundant Emblem trait.
        // For DA_KDA19, official breakpoints sum total star levels across unique innate K/DA units + emblems.
        let mut innate_champions_by_trait: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        let mut emblem_count_by_trait: BTreeMap<&str, usize> = BTreeMap::new();
        let mut kda_innate_max_star: BTreeMap<&str, u8> = BTreeMap::new();
        let mut kda_emblem_stars: usize = 0;

        for rec in spawned.iter().filter(|r| r.team == team) {
            for tr in &rec.innate_traits {
                innate_champions_by_trait
                    .entry(tr.as_str())
                    .or_default()
                    .insert(rec.champion_id.as_str());
                if tr == "DA_KDA19" {
                    let entry = kda_innate_max_star
                        .entry(rec.champion_id.as_str())
                        .or_insert(0);
                    *entry = (*entry).max(rec.star);
                }
            }
            for tr in &rec.emblem_traits {
                *emblem_count_by_trait.entry(tr.as_str()).or_insert(0) += 1;
                if tr == "DA_KDA19" {
                    kda_emblem_stars += rec.star as usize;
                }
            }
        }

        let trait_total_count = |trait_id: &str| -> usize {
            let extra_n = extra_trait_counts.get(trait_id).copied().unwrap_or(0) as usize;
            if trait_id == "DA_KDA19" {
                let innate_stars: usize =
                    kda_innate_max_star.values().map(|&s| s as usize).sum();
                innate_stars + kda_emblem_stars + extra_n
            } else {
                let innate_n = innate_champions_by_trait
                    .get(trait_id)
                    .map_or(0, BTreeSet::len);
                let emblem_n = emblem_count_by_trait.get(trait_id).copied().unwrap_or(0);
                innate_n + emblem_n + extra_n
            }
        };

        // Precompute exact active non-unique trait count for DA_Jazz19.
        let mut active_non_unique_traits: usize = 0;
        for td in &self.pack.traits_and_augments.traits {
            let is_non_unique = td
                .breakpoints
                .first()
                .is_some_and(|bp| bp.min_units >= 2);
            if is_non_unique {
                let cnt = trait_total_count(&td.id);
                if td.breakpoints.iter().any(|bp| (bp.min_units as usize) <= cnt) {
                    active_non_unique_traits += 1;
                }
            }
        }

        // Helper to push an inline runtime trigger onto unit `u_idx`.
        let push_trig = |snap: &mut CombatSnapshot,
                         seq_arr: &mut [u16],
                         eff: &mut EffectIdTable,
                         u_idx: usize,
                         uid: UnitId,
                         event: TriggerEventKind,
                         icd_sec: f32,
                         max_fires: u16,
                         source_filter: Option<DamageSourceTag>,
                         action: TriggerAction,
                         ctx_label: &str|
         -> Result<(), CompileError> {
            let tid = TriggerId(seq_arr[u_idx]);
            seq_arr[u_idx] = seq_arr[u_idx].wrapping_add(1);
            let trig = TriggerDef {
                id: tid,
                effect_id: eff.alloc_trigger_icd(),
                event,
                icd_sec,
                icd_periodic_only: false,
                max_fires,
                source_filter,
                damage_type_filter: None,
                action,
            };
            snap.units[uid.index()]
                .push_trigger(trig)
                .map_err(|_| CompileError::CapacityExceeded {
                    resource: "unit_triggers",
                    context: ctx_label.to_string(),
                })
        };

        for trait_def in &self.pack.traits_and_augments.traits {
            let total_count = trait_total_count(&trait_def.id);
            if total_count == 0 {
                continue;
            }

            let active_bp: Option<&TraitBreakpointDef> = trait_def
                .breakpoints
                .iter()
                .filter(|bp| (bp.min_units as usize) <= total_count)
                .max_by_key(|bp| bp.min_units);

            let Some(bp) = active_bp else {
                continue;
            };

            // Collect any macro hooks declared on this active trait breakpoint.
            for mh in &bp.macro_hooks {
                let entry = TeamMacroHook {
                    team: team_name.to_string(),
                    source_kind: "trait".to_string(),
                    source_id: trait_def.id.clone(),
                    trigger: mh.clone(),
                };
                match team {
                    Team::Blue => macro_hooks.blue.push(entry),
                    Team::Red => macro_hooks.red.push(entry),
                }
            }

            // Exact board-/row-/role-/team-aware Set 19 trait compilation.
            match trait_def.id.as_str() {
                "DA_Choreographer19" => {
                    // Front 2 rows gain Shield (150/225/375/550); back 2 rows gain DmgAmp (6/9/13/18%).
                    // Choreographers gain double (2x).
                    let (shield_base, amp_base) = match bp.min_units {
                        2 => (150.0, 0.06),
                        3 => (225.0, 0.09),
                        4 => (375.0, 0.13),
                        _ => (550.0, 0.18),
                    };
                    let sh_eid = effects.resolve_tag(Some("choreo_shield"));
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        let mult = if rec.effective_traits.contains("DA_Choreographer19") {
                            2.0
                        } else {
                            1.0
                        };
                        if rec.local_row <= 1 {
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnCombatStart,
                                0.0,
                                1,
                                None,
                                TriggerAction::ApplyShield {
                                    target: TriggerTarget::SelfUnit,
                                    effect_id: sh_eid,
                                    base: shield_base * mult,
                                    max_hp_ratio: 0.0,
                                    ap_ratio: 0.0,
                                    duration_sec: 15.0,
                                },
                                "trait `DA_Choreographer19`",
                            )?;
                        } else {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::DmgAmpPct,
                                value: amp_base * mult,
                            });
                        }
                    }
                    continue;
                }
                "DA_Prodigy19" => {
                    // Allies gain +1 Mana/sec; Prodigies gain +2/+3/+5/+6 Mana/sec directly on base.mana_per_sec.
                    // At (5), Prodigies also heal lowest-HP ally on spell cast (10% of spell damage proxy).
                    let prod_mps = match bp.min_units {
                        2 => 2.0,
                        3 => 3.0,
                        4 => 5.0,
                        _ => 6.0,
                    };
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        let is_holder = rec.effective_traits.contains("DA_Prodigy19");
                        let add_mps = if is_holder { prod_mps } else { 1.0 };
                        if let Some(u) = snapshot.unit_mut(rec.unit_id) {
                            u.base.mana_per_sec += add_mps;
                        }
                        if is_holder && bp.min_units >= 5 {
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnSpellCast,
                                1.2,
                                0,
                                None,
                                TriggerAction::ApplyHeal {
                                    target: TriggerTarget::LowestHpAlly,
                                    base: 0.0,
                                    max_hp_ratio: 0.0,
                                    ap_ratio: 60.0,
                                },
                                "trait `DA_Prodigy19` (5)",
                            )?;
                        }
                    }
                    continue;
                }
                "DA_Hitmaker19" => {
                    // All Hitmakers gain +12% AD; top 1 (at 2) / 2 (at 4) most-itemized become Big Shots (+20% / +40% AD).
                    let (num_big_shots, bonus_ad) = if bp.min_units >= 4 {
                        (2usize, 0.40)
                    } else {
                        (1usize, 0.20)
                    };
                    let mut holders: Vec<usize> = spawned
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| {
                            r.team == team && r.effective_traits.contains("DA_Hitmaker19")
                        })
                        .map(|(i, _)| i)
                        .collect();
                    for &u_idx in &holders {
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AdPct,
                            value: 0.12,
                        });
                    }
                    holders.sort_by(|&a, &b| {
                        spawned[b]
                            .items
                            .len()
                            .cmp(&spawned[a].items.len())
                            .then_with(|| spawned[b].star.cmp(&spawned[a].star))
                            .then_with(|| spawned[b].cost.cmp(&spawned[a].cost))
                            .then_with(|| a.cmp(&b))
                    });
                    for &u_idx in holders.iter().take(num_big_shots) {
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AdPct,
                            value: bonus_ad,
                        });
                    }
                    continue;
                }
                "DA_Trickshot19" => {
                    // Real ricochets on attacks & abilities: (2) 1x 22%, (3) 1x 30%, (4) 2x 30%.
                    let (rc_count, rc_ratio) = match bp.min_units {
                        2 => (1u8, 0.22),
                        3 => (1u8, 0.30),
                        _ => (2u8, 0.30),
                    };
                    for rec in spawned.iter() {
                        if rec.team == team && rec.effective_traits.contains("DA_Trickshot19") {
                            if let Some(u) = snapshot.unit_mut(rec.unit_id) {
                                u.ricochet_count = u.ricochet_count.max(rc_count);
                                u.ricochet_dmg_ratio = u.ricochet_dmg_ratio.max(rc_ratio);
                            }
                        }
                    }
                    continue;
                }
                "DA_Pentakill19" => {
                    // Official: AD & AP +15%/30%/35%; first 2/3/4 enemies below 10% HP are executed (team-capped).
                    let (adap, budget) = match bp.min_units {
                        3 => (0.15, 2u8),
                        5 => (0.30, 3u8),
                        _ => (0.35, 4u8),
                    };
                    snapshot.team_execute_budget[team.index()] =
                        snapshot.team_execute_budget[team.index()].max(budget);
                    snapshot.team_execute_threshold[team.index()] =
                        snapshot.team_execute_threshold[team.index()].max(0.10);
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team || !rec.effective_traits.contains("DA_Pentakill19") {
                            continue;
                        }
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AdPct,
                            value: adap,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::ApFlat,
                            value: adap * 100.0,
                        });
                        // Keep JSON OnKill summon triggers (Ghoul / Iron Maiden).
                        for trig_schema in &bp.triggers {
                            let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                                self.intern_summon_template(cid, summon_map, summon_order)
                            };
                            attach_trigger_schema(
                                snapshot,
                                rec.unit_id,
                                trig_schema,
                                None,
                                effects,
                                &mut unit_trigger_seq[u_idx],
                                &mut resolve_summon,
                                &format!("trait `{}` ({})", trait_def.id, bp.min_units),
                            )?;
                        }
                    }
                    continue;
                }
                "DA_Swiftstriker19" => {
                    // AllAllies gain +10% AS; ONLY Swiftstrikers stack +5/8/15/22% AS every 2s (max 5).
                    let stack_as = match bp.min_units {
                        2 => 0.05,
                        3 => 0.08,
                        4 => 0.15,
                        _ => 0.22,
                    };
                    let sw_eid = effects.resolve_tag(Some("swift_as"));
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AsPct,
                            value: 0.10,
                        });
                        if rec.effective_traits.contains("DA_Swiftstriker19") {
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnPeriodic { interval_sec: 2.0 },
                                0.0,
                                0,
                                None,
                                TriggerAction::ApplyBuff {
                                    target: TriggerTarget::SelfUnit,
                                    effect_id: sw_eid,
                                    policy: StackingPolicy::StackCount {
                                        max: 5,
                                        refresh: false,
                                    },
                                    kind: BuffKind::Stat(StatModifier {
                                        kind: StatKind::AsPct,
                                        value: stack_as,
                                    }),
                                    duration_sec: 99.0,
                                },
                                "trait `DA_Swiftstriker19`",
                            )?;
                        }
                    }
                    continue;
                }
                "DA_Frontman19" => {
                    // AllAllies gain +100 flat HP; Frontmen gain +15/22/35% HP, increasing to +25/40/60% after 1st cast.
                    let (pre_hp, delta_hp) = match bp.min_units {
                        2 => (0.15, 0.10),
                        4 => (0.22, 0.18),
                        _ => (0.35, 0.25),
                    };
                    let fm_eid = effects.resolve_tag(Some("frontman_postcast_hp"));
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::MaxHpFlat,
                            value: 100.0,
                        });
                        if rec.effective_traits.contains("DA_Frontman19") {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::MaxHpPct,
                                value: pre_hp,
                            });
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnSpellCast,
                                0.0,
                                1,
                                None,
                                TriggerAction::ApplyBuff {
                                    target: TriggerTarget::SelfUnit,
                                    effect_id: fm_eid,
                                    policy: StackingPolicy::RefreshDuration,
                                    kind: BuffKind::Stat(StatModifier {
                                        kind: StatKind::MaxHpPct,
                                        value: delta_hp,
                                    }),
                                    duration_sec: 99.0,
                                },
                                "trait `DA_Frontman19`",
                            )?;
                        }
                    }
                    continue;
                }
                "DA_Heavenscale19" => {
                    // Gu Feng: 2% AD/AP & 2 Armor/MR per player level; (3/4) +2% HP per level; (4) Scroll bonus.
                    let lvl = inferred_level as f32;
                    let stat_pct = 0.02 * lvl;
                    let res_flat = 2.0 * lvl;
                    let hp_pct = if bp.min_units >= 3 { 0.02 * lvl } else { 0.0 };
                    let scroll_amp = if bp.min_units >= 4 { 0.08 } else { 0.0 };
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team || !rec.effective_traits.contains("DA_Heavenscale19") {
                            continue;
                        }
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AdPct,
                            value: stat_pct + scroll_amp,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::ApFlat,
                            value: (stat_pct + scroll_amp) * 100.0,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::ArmorFlat,
                            value: res_flat,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::MrFlat,
                            value: res_flat,
                        });
                        if hp_pct > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::MaxHpPct,
                                value: hp_pct + scroll_amp,
                            });
                        }
                    }
                    continue;
                }
                "DA_Jazz19" => {
                    let n = active_non_unique_traits as f32;
                    let (hp_per, amp_per) = match bp.min_units {
                        2 => (0.01, 0.01),
                        3 => (0.015, 0.015),
                        _ => (0.02, 0.0175),
                    };
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::MaxHpPct,
                            value: hp_per * n,
                        });
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::DmgAmpPct,
                            value: amp_per * n,
                        });
                    }
                    continue;
                }
                "DA_Heartsteel19" => {
                    // Sum exact member bonuses from Heartsteel units present on this team.
                    let mut hs_hp = 0.0_f32;
                    let mut hs_ad = 0.0_f32;
                    let mut hs_crit = 0.0_f32;
                    let mut hs_res = 0.0_f32;
                    let mut hs_ap = 0.0_f32;
                    let mut hs_vamp = 0.0_f32;
                    let mut hs_as = 0.0_f32;
                    let mut hs_hsp = 0.0_f32;
                    let mut hs_dr = 0.0_f32;
                    let mut seen_hs: BTreeSet<&str> = BTreeSet::new();
                    let mut hs_holders: Vec<usize> = Vec::new();

                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        if rec.effective_traits.contains("DA_Heartsteel19") {
                            hs_holders.push(u_idx);
                        }
                        if rec.emblem_traits.contains("DA_Heartsteel19") {
                            hs_dr += 0.03;
                        }
                        if seen_hs.insert(rec.champion_id.as_str()) {
                            match rec.champion_id.as_str() {
                                "DA_Sett19" => hs_hp += 75.0,
                                "DA_Kayn19" => hs_ad += 0.07,
                                "DA_Ezreal19" => hs_crit += 0.10,
                                "DA_KSante19" => hs_res += 8.0,
                                "DA_Alune19" => hs_ap += 7.0,
                                "DA_Yone19" => hs_vamp += 0.05,
                                "DA_Aphelios19" => hs_as += 0.06,
                                "DA_Sona19" | "DA_Sona19_Heartsteel" => hs_hsp += 0.05,
                                _ => {}
                            }
                        }
                    }

                    let holder_mult = if bp.min_units >= 7 { 2.2 } else { 1.0 };
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        let m = if rec.effective_traits.contains("DA_Heartsteel19") {
                            holder_mult
                        } else {
                            1.0
                        };
                        if hs_hp > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::MaxHpFlat,
                                value: hs_hp * m,
                            });
                        }
                        if hs_ad > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::AdPct,
                                value: hs_ad * m,
                            });
                        }
                        if hs_crit > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::CritRateFlat,
                                value: hs_crit * m,
                            });
                        }
                        if hs_res > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::ArmorFlat,
                                value: hs_res * m,
                            });
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::MrFlat,
                                value: hs_res * m,
                            });
                        }
                        if hs_ap > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::ApFlat,
                                value: hs_ap * m,
                            });
                        }
                        if hs_vamp > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::OmnivampFlat,
                                value: hs_vamp * m,
                            });
                        }
                        if hs_as > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::AsPct,
                                value: hs_as * m,
                            });
                        }
                        if hs_hsp > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::HealShieldPowerFlat,
                                value: hs_hsp * m,
                            });
                        }
                        if hs_dr > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::DmgReductionPct,
                                value: (hs_dr * m).clamp(0.0, 0.5),
                            });
                        }
                    }
                    // (3) 1 Bias upgrade, (5/7) 2 Bias upgrades on top-itemized Heartsteel carries.
                    let num_biases = if bp.min_units >= 5 {
                        2usize
                    } else if bp.min_units >= 3 {
                        1usize
                    } else {
                        0usize
                    };
                    if num_biases > 0 {
                        hs_holders.sort_by(|&a, &b| {
                            spawned[b]
                                .items
                                .len()
                                .cmp(&spawned[a].items.len())
                                .then_with(|| spawned[b].star.cmp(&spawned[a].star))
                                .then_with(|| spawned[b].cost.cmp(&spawned[a].cost))
                                .then_with(|| a.cmp(&b))
                        });
                        for &u_idx in hs_holders.iter().take(num_biases) {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::DmgAmpPct,
                                value: 0.12,
                            });
                        }
                    }
                    continue;
                }
                "DA_OceanSong19" => {
                    // Beach Pop official 3/5/7 breakpoints (instruments empower adjacent allies with HP regen,
                    // and Beach Pop champions with AS, Mana regen, and late-tier instrument power).
                    let (ally_heal, holder_heal, ally_as, holder_as, holder_mps, ally_amp, holder_amp) =
                        match bp.min_units {
                            3 => (0.012, 0.020, 0.0, 0.15, 1.8, 0.0, 0.0),
                            5 => (0.022, 0.035, 0.0, 0.25, 3.0, 0.0, 0.08),
                            _ => (0.038, 0.060, 0.12, 0.42, 4.5, 0.08, 0.22),
                        };
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team {
                            continue;
                        }
                        let is_holder = rec.effective_traits.contains("DA_OceanSong19");
                        let heal_pct = if is_holder { holder_heal } else { ally_heal };
                        let add_as = if is_holder { holder_as } else { ally_as };
                        let add_amp = if is_holder { holder_amp } else { ally_amp };
                        if add_as > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::AsPct,
                                value: add_as,
                            });
                        }
                        if add_amp > 0.0 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::DmgAmpPct,
                                value: add_amp,
                            });
                        }
                        if is_holder && holder_mps > 0.0 {
                            if let Some(u) = snapshot.unit_mut(rec.unit_id) {
                                u.base.mana_per_sec += holder_mps;
                            }
                        }
                        push_trig(
                            snapshot,
                            unit_trigger_seq,
                            effects,
                            u_idx,
                            rec.unit_id,
                            TriggerEventKind::OnPeriodic { interval_sec: 3.0 },
                            0.0,
                            0,
                            None,
                            TriggerAction::ApplyHeal {
                                target: TriggerTarget::SelfUnit,
                                base: 0.0,
                                max_hp_ratio: heal_pct,
                                ap_ratio: 0.0,
                            },
                            "trait `DA_OceanSong19`",
                        )?;
                    }
                    continue;
                }
                "DA_DemonVision19" => {
                    // Rock: Infernal Idol is already on the board in replays.
                    // (4) Idol heals from Rock damage; (5) Idol blast empowered; (7) Idol fires 2 magic bolts every 3s.
                    // NEVER attach magic bolt triggers to Rock champions (Vayne/Varus/Camille/Pyke)!
                    let bolt_eid = effects.resolve_tag(Some("rock_idol_bolt"));
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team != team || rec.champion_id != "DA_Demonvision19_InfernalIdol" {
                            continue;
                        }
                        if bp.min_units >= 4 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::OmnivampFlat,
                                value: 0.25,
                            });
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnPeriodic { interval_sec: 2.0 },
                                0.0,
                                0,
                                None,
                                TriggerAction::ApplyHeal {
                                    target: TriggerTarget::SelfUnit,
                                    base: 100.0,
                                    max_hp_ratio: 0.04,
                                    ap_ratio: 0.0,
                                },
                                "trait `DA_DemonVision19` (4)",
                            )?;
                        }
                        if bp.min_units >= 5 {
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::DmgAmpPct,
                                value: 0.45,
                            });
                            unit_mods[u_idx].add_modifier(StatModifier {
                                kind: StatKind::ApFlat,
                                value: 50.0,
                            });
                        }
                        if bp.min_units >= 7 {
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnPeriodic { interval_sec: 3.0 },
                                0.0,
                                0,
                                None,
                                TriggerAction::DealDamage {
                                    target: TriggerTarget::NearestEnemy,
                                    effect_id: bolt_eid,
                                    damage_type: DamageType::Magic,
                                    source_tag: DamageSourceTag::Spell,
                                    base: 260.0,
                                    ad_ratio: 0.0,
                                    ap_ratio: 100.0,
                                    max_hp_ratio: 0.0,
                                    can_crit: false,
                                    execute_threshold: None,
                                    bypass_shields: false,
                                },
                                "trait `DA_DemonVision19` (7a)",
                            )?;
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                rec.unit_id,
                                TriggerEventKind::OnPeriodic { interval_sec: 3.0 },
                                0.0,
                                0,
                                None,
                                TriggerAction::DealDamage {
                                    target: TriggerTarget::CurrentTarget,
                                    effect_id: bolt_eid,
                                    damage_type: DamageType::Magic,
                                    source_tag: DamageSourceTag::Spell,
                                    base: 260.0,
                                    ad_ratio: 0.0,
                                    ap_ratio: 100.0,
                                    max_hp_ratio: 0.0,
                                    can_crit: false,
                                    execute_threshold: None,
                                    bypass_shields: false,
                                },
                                "trait `DA_DemonVision19` (7b)",
                            )?;
                        }
                    }
                    continue;
                }
                "DA_TwistedFate19_UniqueTrait" => {
                    // Tango: TF + his nearest ally gain +15% AS and 1% Burn / 33% Wound for 3s on attack/spell damage.
                    let burn_eid = effects.resolve_tag(Some("burn_standard"));
                    let wound_eid = effects.resolve_tag(Some("grievous_wounds"));
                    let mut tango_targets: BTreeSet<usize> = BTreeSet::new();
                    for (u_idx, rec) in spawned.iter().enumerate() {
                        if rec.team == team
                            && rec
                                .effective_traits
                                .contains("DA_TwistedFate19_UniqueTrait")
                        {
                            tango_targets.insert(u_idx);
                            let tf_tile = snapshot.units[rec.unit_id.index()].hitbox_tile;
                            let mut best_ally: Option<(u8, usize)> = None;
                            for (a_idx, ally) in spawned.iter().enumerate() {
                                if ally.team == team && a_idx != u_idx {
                                    let d = HEX_DIST[tf_tile.index()]
                                        [snapshot.units[ally.unit_id.index()].hitbox_tile.index()];
                                    if best_ally
                                        .is_none_or(|(bd, bi)| d < bd || (d == bd && a_idx < bi))
                                    {
                                        best_ally = Some((d, a_idx));
                                    }
                                }
                            }
                            if let Some((_, partner_idx)) = best_ally {
                                tango_targets.insert(partner_idx);
                            }
                        }
                    }
                    for u_idx in tango_targets {
                        let uid = spawned[u_idx].unit_id;
                        unit_mods[u_idx].add_modifier(StatModifier {
                            kind: StatKind::AsPct,
                            value: 0.15,
                        });
                        for src_tag in [DamageSourceTag::BasicAttack, DamageSourceTag::Spell] {
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                uid,
                                TriggerEventKind::OnDamageDealt,
                                0.5,
                                0,
                                Some(src_tag),
                                TriggerAction::ApplyBuff {
                                    target: TriggerTarget::EventOther,
                                    effect_id: burn_eid,
                                    policy: StackingPolicy::ExclusiveStrongestActive { group: 3 },
                                    kind: BuffKind::Burn {
                                        dps_pct_max_hp: 0.01,
                                    },
                                    duration_sec: 3.0,
                                },
                                "trait `DA_TwistedFate19_UniqueTrait` burn",
                            )?;
                            push_trig(
                                snapshot,
                                unit_trigger_seq,
                                effects,
                                u_idx,
                                uid,
                                TriggerEventKind::OnDamageDealt,
                                0.5,
                                0,
                                Some(src_tag),
                                TriggerAction::ApplyBuff {
                                    target: TriggerTarget::EventOther,
                                    effect_id: wound_eid,
                                    policy: StackingPolicy::RefreshDuration,
                                    kind: BuffKind::GrievousWounds { ratio: 0.33 },
                                    duration_sec: 3.0,
                                },
                                "trait `DA_TwistedFate19_UniqueTrait` wound",
                            )?;
                        }
                    }
                    continue;
                }
                _ => {}
            }

            for (u_idx, rec) in spawned.iter().enumerate() {
                let is_same_team = rec.team == team;
                let is_holder = is_same_team && rec.effective_traits.contains(&trait_def.id);
                let applies = match bp.target_scope {
                    TargetScope::TraitHolders => is_holder,
                    TargetScope::AllAllies => is_same_team,
                    TargetScope::AllEnemies => !is_same_team,
                };
                if !applies {
                    continue;
                }

                // PLAN §2 & §4.1: pre-multiply holder_multiplier for trait holders BEFORE
                // emitting flat/pct additive modifiers.
                let mult = if is_holder { bp.holder_multiplier } else { 1.0 };
                for m in &bp.modifiers {
                    let scaled = scale_trait_modifier(*m, mult);
                    unit_mods[u_idx].add_modifier(StatModifier {
                        kind: lower_stat_kind(scaled.stat),
                        value: scaled.value,
                    });
                }

                for trig_schema in &bp.triggers {
                    let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                        self.intern_summon_template(cid, summon_map, summon_order)
                    };
                    attach_trigger_schema(
                        snapshot,
                        rec.unit_id,
                        trig_schema,
                        None,
                        effects,
                        &mut unit_trigger_seq[u_idx],
                        &mut resolve_summon,
                        &format!("trait `{}` ({})", trait_def.id, bp.min_units),
                    )?;
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_team_augments(
        &self,
        team: Team,
        augment_ids: &[String],
        spawned: &[SpawnedUnitRecord],
        snapshot: &mut CombatSnapshot,
        unit_mods: &mut [StaticUnitMods],
        unit_trigger_seq: &mut [u16],
        effects: &mut EffectIdTable,
        summon_map: &mut BTreeMap<String, u16>,
        summon_order: &mut Vec<String>,
        macro_hooks: &mut CompiledMacroHooks,
    ) -> Result<(), CompileError> {
        let team_name = if team == Team::Blue { "Blue" } else { "Red" };

        for aug_id in augment_ids {
            let aug = self.augment(aug_id)?;

            for mh in &aug.macro_hooks {
                let entry = TeamMacroHook {
                    team: team_name.to_string(),
                    source_kind: "augment".to_string(),
                    source_id: aug.id.clone(),
                    trigger: mh.clone(),
                };
                match team {
                    Team::Blue => macro_hooks.blue.push(entry),
                    Team::Red => macro_hooks.red.push(entry),
                }
            }

            for (u_idx, rec) in spawned.iter().enumerate() {
                let is_same_team = rec.team == team;
                let applies = match aug.target_scope {
                    TargetScope::AllAllies | TargetScope::TraitHolders => is_same_team,
                    TargetScope::AllEnemies => !is_same_team,
                };
                if !applies {
                    continue;
                }

                for m in &aug.modifiers {
                    unit_mods[u_idx].add_modifier(StatModifier {
                        kind: lower_stat_kind(m.stat),
                        value: m.value,
                    });
                }

                for trig_schema in &aug.triggers {
                    let mut resolve_summon = |cid: &str| -> Result<u16, CompileError> {
                        self.intern_summon_template(cid, summon_map, summon_order)
                    };
                    attach_trigger_schema(
                        snapshot,
                        rec.unit_id,
                        trig_schema,
                        None,
                        effects,
                        &mut unit_trigger_seq[u_idx],
                        &mut resolve_summon,
                        &format!("augment `{}`", aug.id),
                    )?;
                }
            }
        }

        Ok(())
    }
}

struct SpawnedUnitRecord {
    unit_id: UnitId,
    team: Team,
    champion_id: String,
    cost: u8,
    role: Role,
    local_row: u8,
    star: u8,
    permanent_stacks: u16,
    permanent_stack_ap_bonus: Option<f32>,
    items: Vec<String>,
    innate_traits: BTreeSet<String>,
    emblem_traits: BTreeSet<String>,
    effective_traits: BTreeSet<String>,
}

/// Applies `holder_multiplier` to numeric trait modifiers while leaving boolean/count/override
/// flags (`SpellCritSource`, `Unstoppable`, `FixedAsOverride`, `AsCapOverride`) untouched.
fn scale_trait_modifier(m: StatModifierDef, mult: f32) -> StatModifierDef {
    let value = match m.stat {
        StatKindDef::SpellCritSource
        | StatKindDef::Unstoppable
        | StatKindDef::FixedAsOverride
        | StatKindDef::AsCapOverride => m.value,
        StatKindDef::DmgReductionPct => (m.value * mult).clamp(0.0, 1.0),
        _ => m.value * mult,
    };
    StatModifierDef {
        stat: m.stat,
        value,
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_trigger_schema<F>(
    snapshot: &mut CombatSnapshot,
    unit_id: UnitId,
    schema: &TriggerDefSchema,
    spell_ctx: Option<&SpellVarContext<'_>>,
    effects: &mut EffectIdTable,
    trigger_seq: &mut u16,
    resolve_summon: &mut F,
    context: &str,
) -> Result<(), CompileError>
where
    F: FnMut(&str) -> Result<u16, CompileError>,
{
    let event = lower_trigger_event(schema.event);
    let (icd_sec, icd_periodic_only) = match schema.icd {
        Some(icd) => (icd.duration_sec, icd.for_periodic_only),
        None => (0.0, false),
    };
    let source_filter = schema.source_filter.map(lower_source_tag);
    let damage_type_filter = schema.damage_type_filter.map(lower_damage_type);

    for action_schema in &schema.actions {
        let Some(action) = lower_trigger_action(
            snapshot,
            unit_id,
            action_schema,
            spell_ctx,
            effects,
            resolve_summon,
            context,
        )?
        else {
            continue;
        };

        let tid = TriggerId(*trigger_seq);
        *trigger_seq = trigger_seq.wrapping_add(1);
        // Each expanded trigger action gets a dedicated ICD EffectId so sibling actions
        // under the same TriggerDefSchema (e.g. Blighted Jewel shred + mana) do not block
        // one another when periodic ICD is active.
        let trigger_icd_effect_id = effects.alloc_trigger_icd();

        let trig = TriggerDef {
            id: tid,
            effect_id: trigger_icd_effect_id,
            event,
            icd_sec,
            icd_periodic_only,
            max_fires: schema.max_fires,
            source_filter,
            damage_type_filter,
            action,
        };

        snapshot.units[unit_id.index()]
            .push_trigger(trig)
            .map_err(|_| CompileError::CapacityExceeded {
                resource: "unit_triggers",
                context: context.to_string(),
            })?;
    }

    Ok(())
}

fn lower_trigger_action<F>(
    snapshot: &CombatSnapshot,
    owner_id: UnitId,
    action: &TriggerActionDef,
    spell_ctx: Option<&SpellVarContext<'_>>,
    effects: &mut EffectIdTable,
    resolve_summon: &mut F,
    context: &str,
) -> Result<Option<TriggerAction>, CompileError>
where
    F: FnMut(&str) -> Result<u16, CompileError>,
{
    let lowered = match action {
        TriggerActionDef::ApplyBuff {
            target,
            effect_tag,
            policy,
            kind,
            duration_sec,
        } => TriggerAction::ApplyBuff {
            target: lower_trigger_target(*target),
            effect_id: effects.resolve_tag(effect_tag.as_deref()),
            policy: lower_stacking_policy(*policy),
            kind: lower_buff_kind(kind, spell_ctx, context)?,
            duration_sec: *duration_sec,
        },
        TriggerActionDef::DealDamage {
            target,
            effect_tag,
            damage_type,
            source_tag,
            base,
            ad_ratio,
            ap_ratio,
            max_hp_ratio,
            can_crit,
            execute_threshold,
            bypass_shields,
        } => TriggerAction::DealDamage {
            target: lower_trigger_target(*target),
            effect_id: effects.resolve_tag(effect_tag.as_deref()),
            damage_type: lower_damage_type(*damage_type),
            source_tag: lower_source_tag(*source_tag),
            base: resolve_value_ref(base, spell_ctx, context)?,
            ad_ratio: resolve_value_ref(ad_ratio, spell_ctx, context)?,
            ap_ratio: resolve_value_ref(ap_ratio, spell_ctx, context)?,
            max_hp_ratio: resolve_value_ref(max_hp_ratio, spell_ctx, context)?,
            can_crit: *can_crit,
            execute_threshold: *execute_threshold,
            bypass_shields: *bypass_shields,
        },
        TriggerActionDef::ApplyShield {
            target,
            effect_tag,
            base,
            max_hp_ratio,
            ap_ratio,
            duration_sec,
        } => TriggerAction::ApplyShield {
            target: lower_trigger_target(*target),
            effect_id: effects.resolve_tag(effect_tag.as_deref()),
            base: *base,
            max_hp_ratio: *max_hp_ratio,
            ap_ratio: *ap_ratio,
            duration_sec: *duration_sec,
        },
        TriggerActionDef::ApplyHeal {
            target,
            base,
            max_hp_ratio,
            ap_ratio,
        } => TriggerAction::ApplyHeal {
            target: lower_trigger_target(*target),
            base: *base,
            max_hp_ratio: *max_hp_ratio,
            ap_ratio: *ap_ratio,
        },
        TriggerActionDef::GrantMana {
            target,
            amount,
            apply_mana_amp,
        } => TriggerAction::GrantMana {
            target: lower_trigger_target(*target),
            amount: *amount,
            apply_mana_amp: *apply_mana_amp,
        },
        TriggerActionDef::ClearAggroOnSelf => TriggerAction::ClearAggroOnSelf,
        TriggerActionDef::GrantPreShieldInterceptor { interceptor } => {
            let Some(inter) = lower_interceptor(snapshot, owner_id, interceptor, effects) else {
                return Ok(None);
            };
            TriggerAction::GrantPreShieldInterceptor { interceptor: inter }
        }
        TriggerActionDef::SetMinHpClamp { value, is_ratio } => TriggerAction::SetMinHpClamp {
            value: *value,
            is_ratio: *is_ratio,
        },
        TriggerActionDef::SpawnSummon {
            champion_id,
            count,
            max_alive,
            near_target,
        } => TriggerAction::SpawnSummon {
            template_id: resolve_summon(champion_id)?,
            count: *count,
            max_alive: *max_alive,
            near_target: *near_target,
        },
    };
    Ok(Some(lowered))
}

fn lower_interceptor(
    snapshot: &CombatSnapshot,
    owner_id: UnitId,
    schema: &InterceptorDefSchema,
    effects: &mut EffectIdTable,
) -> Option<PreShieldInterceptor> {
    let id = effects.alloc_interceptor();
    match schema {
        InterceptorDefSchema::DeathsDefiance {
            ratio,
            bleed_duration_sec,
        } => Some(PreShieldInterceptor {
            id,
            kind: PreShieldInterceptorKind::DeathsDefiance {
                ratio: *ratio,
                bleed_duration_sec: *bleed_duration_sec,
            },
        }),
        InterceptorDefSchema::DamageRedirect {
            ratio,
            partner_selector,
        } => {
            let partner = resolve_redirect_partner(
                snapshot,
                owner_id,
                partner_selector.as_deref(),
            )?;
            Some(PreShieldInterceptor {
                id,
                kind: PreShieldInterceptorKind::DamageRedirect {
                    partner,
                    ratio: *ratio,
                },
            })
        }
    }
}

fn resolve_redirect_partner(
    snapshot: &CombatSnapshot,
    owner_id: UnitId,
    selector: Option<&str>,
) -> Option<UnitId> {
    let owner = snapshot.unit(owner_id)?;
    let allies = snapshot
        .units
        .as_slice()
        .iter()
        .filter(|u| u.id != owner_id && u.alive && u.team == owner.team);

    match selector {
        Some("HighestHpAlly") => allies
            .max_by(|a, b| {
                a.base
                    .max_hp
                    .total_cmp(&b.base.max_hp)
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|u| u.id),
        Some("LowestHpAlly") => allies
            .min_by(|a, b| {
                a.base
                    .max_hp
                    .total_cmp(&b.base.max_hp)
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|u| u.id),
        _ => allies
            .min_by(|a, b| {
                let da = HEX_DIST[owner.hitbox_tile.index()][a.hitbox_tile.index()];
                let db = HEX_DIST[owner.hitbox_tile.index()][b.hitbox_tile.index()];
                da.cmp(&db).then_with(|| a.id.cmp(&b.id))
            })
            .map(|u| u.id),
    }
}

#[inline]
fn is_radiant_thiefs_gloves_id(id: &str) -> bool {
    id == "DA_ThiefsGlovesRadiant"
        || id == "TFT_Item_ThiefsGlovesRadiant"
        || (id.contains("ThiefsGloves") && id.contains("Radiant"))
}

#[inline]
fn is_thiefs_gloves_id(id: &str) -> bool {
    id == "DA_ThiefsGloves"
        || id == "TFT_Item_ThiefsGloves"
        || is_radiant_thiefs_gloves_id(id)
        || id.contains("ThiefsGloves")
}

#[inline]
fn is_tacticians_id(id: &str) -> bool {
    id.contains("Tactician") || id.contains("ForceOfNature")
}

#[inline]
fn role_mask_bit(role: Role) -> u8 {
    match role {
        Role::Tank => 1 << 0,
        Role::Fighter => 1 << 1,
        Role::Assassin => 1 << 2,
        Role::Marksman => 1 << 3,
        Role::Caster => 1 << 4,
        Role::Specialist => 1 << 5,
    }
}

/// Pre-lowers craftable Completed and droppable Radiant items into `ThiefPoolEntry` records
/// with data-driven quality tiers (`1..=4`) and compatible role masks for Lucky Gloves.
fn build_thief_pool(pack: &SeasonDataPack) -> Vec<ThiefPoolEntry> {
    const TG_EFFECT_MASK: u32 = 0x0800_0000;
    let mut out = Vec::new();
    let mut effects = EffectIdTable::new();
    let dummy_snap = CombatSnapshot::new(0);

    for item in &pack.items {
        if is_thiefs_gloves_id(&item.id)
            || is_tacticians_id(&item.id)
            || item.grants_trait.is_some()
        {
            continue;
        }
        let is_radiant = match item.category {
            ItemCategory::Completed => {
                if item.recipe.is_none() {
                    continue;
                }
                false
            }
            ItemCategory::Radiant => true,
            _ => continue,
        };

        let mut modifiers: FixedVec<StatModifier, 8> = FixedVec::new();
        let mut tank_s = 0.0_f32;
        let mut ad_s = 0.0_f32;
        let mut ap_s = 0.0_f32;
        let mut bruiser_s = 0.0_f32;
        let mut power_s = 0.0_f32;

        for m in &item.modifiers {
            let _ = modifiers.try_push(StatModifier {
                kind: lower_stat_kind(m.stat),
                value: m.value,
            });
            match m.stat {
                StatKindDef::MaxHpFlat => {
                    tank_s += m.value / 180.0;
                    bruiser_s += m.value / 300.0;
                    power_s += m.value / 350.0;
                }
                StatKindDef::MaxHpPct => {
                    tank_s += m.value * 12.0;
                    power_s += m.value * 10.0;
                }
                StatKindDef::ArmorFlat | StatKindDef::MrFlat => {
                    tank_s += m.value / 18.0;
                    bruiser_s += m.value / 35.0;
                    power_s += m.value / 40.0;
                }
                StatKindDef::DmgReductionPct => {
                    tank_s += m.value * 10.0;
                    bruiser_s += m.value * 8.0;
                    power_s += m.value * 10.0;
                }
                StatKindDef::AdFlat | StatKindDef::AdPct => {
                    ad_s += m.value * 4.0;
                    bruiser_s += m.value * 3.0;
                    power_s += m.value * 3.5;
                }
                StatKindDef::AllSourceAdAmp => {
                    ad_s += m.value * 10.0;
                    power_s += 2.2;
                }
                StatKindDef::AsPct => {
                    ad_s += m.value * 6.0;
                    bruiser_s += m.value * 3.5;
                    ap_s += m.value * 2.0;
                    power_s += m.value * 3.0;
                }
                StatKindDef::ApFlat => {
                    ap_s += m.value / 15.0;
                    power_s += m.value / 30.0;
                }
                StatKindDef::AllSourceApAmp => {
                    ap_s += m.value * 10.0;
                    power_s += 2.2;
                }
                StatKindDef::ManaAmpFlat => {
                    ap_s += m.value * 8.0;
                    power_s += 1.6;
                }
                StatKindDef::CritRateFlat | StatKindDef::CritMultFlat => {
                    ad_s += m.value * 4.0;
                    ap_s += m.value * 3.0;
                    bruiser_s += m.value * 3.0;
                    power_s += m.value * 3.0;
                }
                StatKindDef::SpellCritSource => {
                    ap_s += 2.5;
                    ad_s += 2.0;
                    power_s += 1.8;
                }
                StatKindDef::DmgAmpPct
                | StatKindDef::BonusTrueDmgPct
                | StatKindDef::ExecuteThreshold => {
                    ad_s += m.value * 6.0;
                    ap_s += m.value * 6.0;
                    bruiser_s += m.value * 4.0;
                    power_s += m.value * 8.0;
                }
                StatKindDef::OmnivampFlat => {
                    bruiser_s += m.value * 10.0;
                    ad_s += m.value * 3.0;
                    ap_s += m.value * 3.0;
                    power_s += m.value * 7.0;
                }
                _ => {
                    power_s += 0.4;
                }
            }
        }

        let mut triggers: FixedVec<TriggerDef, 4> = FixedVec::new();
        let mut t_seq = 1u16;
        for trig_schema in &item.triggers {
            let event = lower_trigger_event(trig_schema.event);
            let (icd_sec, icd_periodic_only) = match trig_schema.icd {
                Some(icd) => (icd.duration_sec, icd.for_periodic_only),
                None => (0.0, false),
            };
            let source_filter = trig_schema.source_filter.map(lower_source_tag);
            let damage_type_filter = trig_schema.damage_type_filter.map(lower_damage_type);
            for act_schema in &trig_schema.actions {
                match act_schema {
                    TriggerActionDef::ApplyShield { .. } | TriggerActionDef::ApplyHeal { .. } => {
                        tank_s += 1.4;
                        bruiser_s += 1.5;
                        power_s += 1.0;
                    }
                    TriggerActionDef::GrantMana { .. } => {
                        ap_s += 2.0;
                        ad_s += 0.8;
                        power_s += 1.2;
                    }
                    TriggerActionDef::ClearAggroOnSelf => {
                        bruiser_s += 2.5;
                        power_s += 1.4;
                    }
                    TriggerActionDef::ApplyBuff { kind, .. } => match kind {
                        BuffKindDef::Burn { .. } | BuffKindDef::GrievousWounds { .. } => {
                            tank_s += 1.0;
                            ap_s += 0.8;
                            power_s += 0.7;
                        }
                        _ => {
                            power_s += 0.9;
                        }
                    },
                    _ => {
                        power_s += 0.9;
                    }
                }

                let mut no_summons = |_: &str| -> Result<u16, CompileError> { Ok(u16::MAX) };
                if let Ok(Some(mut action)) = lower_trigger_action(
                    &dummy_snap,
                    UnitId(0),
                    act_schema,
                    None,
                    &mut effects,
                    &mut no_summons,
                    "thief_pool",
                ) {
                    match &mut action {
                        TriggerAction::ApplyBuff { effect_id, .. }
                        | TriggerAction::DealDamage { effect_id, .. }
                        | TriggerAction::ApplyShield { effect_id, .. } => {
                            effect_id.0 |= TG_EFFECT_MASK;
                        }
                        _ => {}
                    }
                    let mut icd_eid = effects.alloc_trigger_icd();
                    icd_eid.0 |= TG_EFFECT_MASK;
                    let _ = triggers.try_push(TriggerDef {
                        id: TriggerId(t_seq),
                        effect_id: icd_eid,
                        event,
                        icd_sec,
                        icd_periodic_only,
                        max_fires: trig_schema.max_fires,
                        source_filter,
                        damage_type_filter,
                        action,
                    });
                    t_seq = t_seq.wrapping_add(1);
                }
            }
        }

        let mut interceptors: FixedVec<PreShieldInterceptor, 2> = FixedVec::new();
        for inter_schema in &item.interceptors {
            if let InterceptorDefSchema::DeathsDefiance {
                ratio,
                bleed_duration_sec,
            } = inter_schema
            {
                let mut id = effects.alloc_interceptor();
                id.0 |= TG_EFFECT_MASK;
                let _ = interceptors.try_push(PreShieldInterceptor {
                    id,
                    kind: PreShieldInterceptorKind::DeathsDefiance {
                        ratio: *ratio,
                        bleed_duration_sec: *bleed_duration_sec,
                    },
                });
                bruiser_s += 3.0;
                power_s += 2.0;
            }
        }

        let mut role_mask = 0u8;
        if tank_s >= 1.5 && tank_s >= ad_s && tank_s >= ap_s {
            role_mask |= role_mask_bit(Role::Tank);
        }
        if bruiser_s >= 1.5 || (ad_s >= 1.2 && tank_s >= 0.8) {
            role_mask |= role_mask_bit(Role::Fighter) | role_mask_bit(Role::Assassin);
        }
        if ad_s >= 1.3 {
            role_mask |= role_mask_bit(Role::Marksman)
                | role_mask_bit(Role::Fighter)
                | role_mask_bit(Role::Assassin);
        }
        if ap_s >= 1.3 {
            role_mask |= role_mask_bit(Role::Caster) | role_mask_bit(Role::Specialist);
        }
        if role_mask == 0 {
            role_mask = 0x3F;
        }

        let tier = if power_s >= 3.4 {
            4
        } else if power_s >= 2.3 {
            3
        } else if power_s >= 1.5 {
            2
        } else {
            1
        };

        out.push(ThiefPoolEntry {
            tier,
            is_radiant,
            is_unique: item.unique,
            role_mask,
            modifiers,
            triggers,
            interceptors,
        });
    }
    out
}
