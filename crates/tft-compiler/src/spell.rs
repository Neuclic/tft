//! Spell bytecode compiler: lowers declarative `SpellDef` into flat `tft-sim-core::AbilityProgram`.

use crate::error::CompileError;
use crate::lowering::{
    lower_buff_kind, lower_cc_policy, lower_damage_type, lower_multi_target_mode, lower_source_tag,
    lower_stacking_policy, lower_target_selector, resolve_value_ref, EffectIdTable,
    SpellVarContext,
};
use tft_schema::{AbilityStepDef, ChampionDef, FormulaScale, FormulaTerm};
use tft_sim_core::{
    AbilityProgram, AbilityProgramId, AbilityStep, DamageFormula, DamageType, FixedVec,
    MAX_ABILITY_STEPS,
};

/// Maximum nesting depth supported by `AbilityExecution::loop_counters: [u8; 2]`.
const MAX_REPEAT_NESTING: usize = 2;

/// Compiles a champion's `SpellDef` at `star` (1-indexed) into a flat `AbilityProgram`.
pub fn compile_spell_program(
    champion: &ChampionDef,
    star: u8,
    effects: &mut EffectIdTable,
) -> Result<AbilityProgram, CompileError> {
    compile_spell_program_with_summons(champion, star, effects, &mut |_| Ok(u16::MAX))
}

/// Compiles a champion's `SpellDef` at `star` (1-indexed), resolving any `SpawnSummon`
/// `champion_id` references via `resolve_summon`.
pub fn compile_spell_program_with_summons<F>(
    champion: &ChampionDef,
    star: u8,
    effects: &mut EffectIdTable,
    resolve_summon: &mut F,
) -> Result<AbilityProgram, CompileError>
where
    F: FnMut(&str) -> Result<u16, CompileError>,
{
    let star_idx = star.saturating_sub(1) as usize;
    let ctx = SpellVarContext {
        champion_id: &champion.id,
        spell: &champion.spell,
        star_idx,
    };

    let mut steps_vec: Vec<AbilityStep> = Vec::with_capacity(champion.spell.steps.len() + 4);
    flatten_steps(
        &champion.spell.steps,
        &ctx,
        effects,
        resolve_summon,
        0,
        &mut steps_vec,
    )?;

    if steps_vec.len() > MAX_ABILITY_STEPS {
        return Err(CompileError::SpellStepLimitExceeded {
            champion_id: champion.id.clone(),
            step_count: steps_vec.len(),
            max_steps: MAX_ABILITY_STEPS,
        });
    }

    let mut fixed_steps: FixedVec<AbilityStep, MAX_ABILITY_STEPS> = FixedVec::new();
    for step in steps_vec {
        fixed_steps.try_push(step).map_err(|_| {
            CompileError::SpellStepLimitExceeded {
                champion_id: champion.id.clone(),
                step_count: MAX_ABILITY_STEPS + 1,
                max_steps: MAX_ABILITY_STEPS,
            }
        })?;
    }

    Ok(AbilityProgram {
        id: AbilityProgramId(0),
        mana_lock_sec: champion.spell.mana_lock_sec,
        lock_move: champion.spell.lock_move,
        lock_attack: champion.spell.lock_attack,
        cc_policy: lower_cc_policy(champion.spell.cc_policy),
        can_spell_crit: champion.spell.can_spell_crit,
        steps: fixed_steps,
    })
}

/// Evaluates `FormulaTerm`s into a `DamageFormula` following `tft-sim-core`'s AP scaling convention:
/// `eval_formula` computes `(caster.computed.ap / 100.0) * formula.ap_ratio`, so:
/// - `FormulaScale::ApPct` adds `val` directly to `ap_ratio` (so at 100 AP it deals `val`),
/// - `FormulaScale::ApRatio` adds `val * 100.0` to `ap_ratio`.
pub fn compile_damage_formula(
    terms: &[FormulaTerm],
    ctx: &SpellVarContext<'_>,
) -> Result<DamageFormula, CompileError> {
    let mut formula = DamageFormula::default();
    for term in terms {
        let val = resolve_formula_term_value(term, ctx)?;
        match term.scale {
            FormulaScale::Flat => formula.flat += val,
            FormulaScale::ApPct => formula.ap_ratio += val,
            FormulaScale::ApRatio => formula.ap_ratio += val * 100.0,
            FormulaScale::AdRatio => formula.ad_ratio += val,
            FormulaScale::TargetMaxHpRatio => formula.target_max_hp_ratio += val,
            FormulaScale::CasterMaxHpRatio => formula.caster_max_hp_ratio += val,
            FormulaScale::TargetMissingHpRatio => formula.target_missing_hp_ratio += val,
            FormulaScale::ArmorRatio => formula.armor_ratio += val,
            FormulaScale::MrRatio => formula.mr_ratio += val,
            FormulaScale::AdTimesAsRatio => formula.ad_as_ratio += val,
        }
    }
    Ok(formula)
}

fn resolve_formula_term_value(
    term: &FormulaTerm,
    ctx: &SpellVarContext<'_>,
) -> Result<f32, CompileError> {
    match (&term.var, term.literal) {
        (Some(var_name), None) => ctx.resolve_var(var_name),
        (None, Some(lit)) => Ok(lit),
        (Some(_), Some(_)) => Err(CompileError::InvalidFormula {
            champion_id: ctx.champion_id.to_string(),
            reason: "formula term cannot specify both `var` and `literal`".into(),
        }),
        (None, None) => Err(CompileError::InvalidFormula {
            champion_id: ctx.champion_id.to_string(),
            reason: "formula term must specify either `var` or `literal`".into(),
        }),
    }
}

fn apply_shield_or_heal_formula(
    base: &mut f32,
    max_hp_ratio: &mut f32,
    ap_ratio: &mut f32,
    ad_ratio: &mut f32,
    terms: &[FormulaTerm],
    ctx: &SpellVarContext<'_>,
) -> Result<(), CompileError> {
    for term in terms {
        let val = resolve_formula_term_value(term, ctx)?;
        match term.scale {
            FormulaScale::Flat => *base += val,
            FormulaScale::ApPct => *ap_ratio += val,
            FormulaScale::ApRatio => *ap_ratio += val * 100.0,
            FormulaScale::CasterMaxHpRatio
            | FormulaScale::TargetMaxHpRatio
            | FormulaScale::TargetMissingHpRatio => {
                *max_hp_ratio += val
            }
            FormulaScale::AdRatio => *ad_ratio += val,
            FormulaScale::ArmorRatio | FormulaScale::MrRatio | FormulaScale::AdTimesAsRatio => {
                // Armor/MR/AS scaling for shields/heals can be folded via flat/AP/AD or hooks.
            }
        }
    }
    Ok(())
}

fn push_step(
    out: &mut Vec<AbilityStep>,
    step: AbilityStep,
    champion_id: &str,
) -> Result<(), CompileError> {
    if out.len() >= MAX_ABILITY_STEPS {
        return Err(CompileError::SpellStepLimitExceeded {
            champion_id: champion_id.to_string(),
            step_count: out.len() + 1,
            max_steps: MAX_ABILITY_STEPS,
        });
    }
    out.push(step);
    Ok(())
}

fn flatten_steps<F>(
    steps: &[AbilityStepDef],
    ctx: &SpellVarContext<'_>,
    effects: &mut EffectIdTable,
    resolve_summon: &mut F,
    repeat_depth: usize,
    out: &mut Vec<AbilityStep>,
) -> Result<(), CompileError>
where
    F: FnMut(&str) -> Result<u16, CompileError>,
{
    for step in steps {
        match step {
            AbilityStepDef::Wait { duration_sec } => {
                let dur = resolve_value_ref(duration_sec, Some(ctx), "Wait.duration_sec")?;
                push_step(out, AbilityStep::Wait { duration_sec: dur }, ctx.champion_id)?;
            }
            AbilityStepDef::SetNumReg { reg, value } => {
                let val = resolve_value_ref(value, Some(ctx), "SetNumReg.value")?;
                push_step(
                    out,
                    AbilityStep::SetNumReg {
                        reg: *reg,
                        value: val,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::SelectTarget {
                selector,
                save_unit_reg,
            } => {
                push_step(
                    out,
                    AbilityStep::SelectTarget {
                        selector: lower_target_selector(*selector),
                        save_unit_reg: *save_unit_reg,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::DealDamage {
                target,
                damage_type,
                source_tag,
                formula,
                can_crit,
                execute_threshold,
                on_kill_inc_reg,
                effect_tag,
            } => {
                let compiled_formula = compile_damage_formula(formula, ctx)?;
                let exec_thresh = match execute_threshold {
                    Some(v) => Some(resolve_value_ref(
                        v,
                        Some(ctx),
                        "DealDamage.execute_threshold",
                    )?),
                    None => None,
                };
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::DealDamage {
                        target: lower_target_selector(*target),
                        effect_id,
                        damage_type: lower_damage_type(*damage_type),
                        source_tag: lower_source_tag(*source_tag),
                        formula: compiled_formula,
                        // Default `true` allows spell crit sources (Jeweled Gauntlet / Jeweled Lotus /
                        // `program.can_spell_crit`) to enable crit on this hit; explicit `false` disables it.
                        can_crit: can_crit.unwrap_or(true),
                        execute_threshold: exec_thresh,
                        on_kill_inc_reg: *on_kill_inc_reg,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::SpawnProjectile {
                target,
                damage_type,
                source_tag,
                formula,
                speed_hex_per_sec,
                homing,
                can_crit,
                execute_threshold,
                aoe_radius_hex,
                on_kill_inc_reg,
                effect_tag,
            } => {
                let compiled_formula = compile_damage_formula(formula, ctx)?;
                let exec_thresh = match execute_threshold {
                    Some(v) => Some(resolve_value_ref(
                        v,
                        Some(ctx),
                        "SpawnProjectile.execute_threshold",
                    )?),
                    None => None,
                };
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::SpawnProjectile {
                        target: lower_target_selector(*target),
                        effect_id,
                        damage_type: lower_damage_type(*damage_type),
                        source_tag: lower_source_tag(*source_tag),
                        formula: compiled_formula,
                        speed_hex_per_sec: *speed_hex_per_sec,
                        homing: *homing,
                        can_crit: can_crit.unwrap_or(true),
                        execute_threshold: exec_thresh,
                        aoe_radius_hex: *aoe_radius_hex,
                        on_kill_inc_reg: *on_kill_inc_reg,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::ApplyShield {
                target,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
                formula,
                duration_sec,
                effect_tag,
            } => {
                let mut base_val = resolve_value_ref(base, Some(ctx), "ApplyShield.base")?;
                let mut hp_val =
                    resolve_value_ref(max_hp_ratio, Some(ctx), "ApplyShield.max_hp_ratio")?;
                let mut ap_val = resolve_value_ref(ap_ratio, Some(ctx), "ApplyShield.ap_ratio")?;
                let mut ad_val = resolve_value_ref(ad_ratio, Some(ctx), "ApplyShield.ad_ratio")?;
                apply_shield_or_heal_formula(
                    &mut base_val,
                    &mut hp_val,
                    &mut ap_val,
                    &mut ad_val,
                    formula,
                    ctx,
                )?;
                let dur = resolve_value_ref(duration_sec, Some(ctx), "ApplyShield.duration_sec")?;
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::ApplyShield {
                        target: lower_target_selector(*target),
                        effect_id,
                        base: base_val,
                        max_hp_ratio: hp_val,
                        ap_ratio: ap_val,
                        ad_ratio: ad_val,
                        duration_sec: dur,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::ApplyHeal {
                target,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
                formula,
            } => {
                let mut base_val = resolve_value_ref(base, Some(ctx), "ApplyHeal.base")?;
                let mut hp_val =
                    resolve_value_ref(max_hp_ratio, Some(ctx), "ApplyHeal.max_hp_ratio")?;
                let mut ap_val = resolve_value_ref(ap_ratio, Some(ctx), "ApplyHeal.ap_ratio")?;
                let mut ad_val = resolve_value_ref(ad_ratio, Some(ctx), "ApplyHeal.ad_ratio")?;
                apply_shield_or_heal_formula(
                    &mut base_val,
                    &mut hp_val,
                    &mut ap_val,
                    &mut ad_val,
                    formula,
                    ctx,
                )?;
                push_step(
                    out,
                    AbilityStep::ApplyHeal {
                        target: lower_target_selector(*target),
                        base: base_val,
                        max_hp_ratio: hp_val,
                        ap_ratio: ap_val,
                        ad_ratio: ad_val,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::ApplyBuff {
                target,
                effect_tag,
                policy,
                kind,
                duration_sec,
            } => {
                let dur = resolve_value_ref(duration_sec, Some(ctx), "ApplyBuff.duration_sec")?;
                let lowered_kind = lower_buff_kind(kind, Some(ctx), "ApplyBuff.kind")?;
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::ApplyBuff {
                        target: lower_target_selector(*target),
                        effect_id,
                        policy: lower_stacking_policy(*policy),
                        kind: lowered_kind,
                        duration_sec: dur,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::SpawnZone {
                target,
                radius_hex,
                duration_sec,
                tick_interval_sec,
                damage_type,
                source_tag: _,
                formula,
                can_crit,
                is_friendly,
                effect_tag,
            } => {
                let dur = resolve_value_ref(duration_sec, Some(ctx), "SpawnZone.duration_sec")?;
                let compiled_formula = compile_damage_formula(formula, ctx)?;
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::SpawnZone {
                        target: lower_target_selector(*target),
                        effect_id,
                        radius_hex: *radius_hex,
                        duration_sec: dur,
                        tick_interval_sec: *tick_interval_sec,
                        damage_type: lower_damage_type(*damage_type),
                        formula: compiled_formula,
                        can_crit: can_crit.unwrap_or(true),
                        is_friendly: *is_friendly,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::DashBehindTarget {
                target,
                speed_hex_per_sec,
                on_pass_enemy,
            } => {
                let first_pass_dmg = on_pass_enemy.iter().find_map(|s| match s {
                    AbilityStepDef::DealDamage {
                        damage_type,
                        formula,
                        on_kill_inc_reg,
                        effect_tag,
                        ..
                    } => Some((damage_type, formula, on_kill_inc_reg, effect_tag)),
                    _ => None,
                });

                let (pass_effect_id, pass_damage_type, pass_formula, on_kill_inc_reg) =
                    match first_pass_dmg {
                        Some((dt, formula, reg, tag)) => (
                            effects.resolve_tag(tag.as_deref()),
                            lower_damage_type(*dt),
                            compile_damage_formula(formula, ctx)?,
                            *reg,
                        ),
                        None => (
                            effects.resolve_tag(None),
                            DamageType::Physical,
                            DamageFormula::default(),
                            None,
                        ),
                    };

                push_step(
                    out,
                    AbilityStep::DashBehindTarget {
                        target: lower_target_selector(*target),
                        speed_hex_per_sec: *speed_hex_per_sec,
                        pass_effect_id,
                        pass_damage_type,
                        pass_formula,
                        on_kill_inc_reg,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::RepeatSteps {
                times,
                interval_sec,
                body,
            } => {
                if *times == 0 || body.is_empty() {
                    continue;
                }
                if *times == 1 {
                    flatten_steps(body, ctx, effects, resolve_summon, repeat_depth, out)?;
                    continue;
                }
                if repeat_depth >= MAX_REPEAT_NESTING {
                    return Err(CompileError::RepeatNestingLimitExceeded {
                        champion_id: ctx.champion_id.to_string(),
                        max_depth: MAX_REPEAT_NESTING,
                    });
                }
                let target_pc = out.len() as u16;
                flatten_steps(body, ctx, effects, resolve_summon, repeat_depth + 1, out)?;
                if *interval_sec > 0.0 {
                    push_step(
                        out,
                        AbilityStep::Wait {
                            duration_sec: *interval_sec,
                        },
                        ctx.champion_id,
                    )?;
                }
                push_step(
                    out,
                    AbilityStep::JumpBack {
                        target_pc,
                        counter_idx: repeat_depth as u8,
                        max_iters: *times,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::GrantManaFromReg {
                target,
                reg,
                multiply_var,
                apply_mana_amp,
            } => {
                let mana_per_count = ctx.resolve_var(multiply_var)?;
                push_step(
                    out,
                    AbilityStep::GrantManaFromReg {
                        target: lower_target_selector(*target),
                        reg: *reg,
                        mana_per_count,
                        apply_mana_amp: *apply_mana_amp,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::InvokeCombatHook { hook_name, vars } => {
                let Some(hook_id) = tft_hooks::resolve_hook_id(hook_name) else {
                    return Err(CompileError::UnknownCombatHook {
                        champion_id: ctx.champion_id.to_string(),
                        hook_name: hook_name.clone(),
                    });
                };
                let mut resolved_vars = [0.0_f32; 4];
                if !vars.is_empty() {
                    let slot_names = tft_hooks::hook_var_slots(hook_name);
                    if !slot_names.is_empty() {
                        for (slot_idx, &slot_key) in slot_names.iter().take(4).enumerate() {
                            if let Some(vref) = vars.get(slot_key) {
                                resolved_vars[slot_idx] = resolve_value_ref(
                                    vref,
                                    Some(ctx),
                                    "InvokeCombatHook.vars",
                                )?;
                            }
                        }
                    } else {
                        for (slot_idx, vref) in vars.values().take(4).enumerate() {
                            resolved_vars[slot_idx] = resolve_value_ref(
                                vref,
                                Some(ctx),
                                "InvokeCombatHook.vars",
                            )?;
                        }
                    }
                }
                push_step(
                    out,
                    AbilityStep::InvokeCombatHook {
                        hook_id,
                        vars: resolved_vars,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::DealDamageMulti {
                mode,
                anchor,
                max_targets,
                radius_hex,
                falloff_per_target,
                damage_type,
                source_tag,
                formula,
                can_crit,
                execute_threshold,
                on_kill_inc_reg,
                apply_cc,
                cc_duration_sec,
                heal_pct_of_raw,
                effect_tag,
            } => {
                let compiled_formula = compile_damage_formula(formula, ctx)?;
                let exec_thresh = match execute_threshold {
                    Some(v) => Some(resolve_value_ref(
                        v,
                        Some(ctx),
                        "DealDamageMulti.execute_threshold",
                    )?),
                    None => None,
                };
                let lowered_cc = match apply_cc {
                    Some(cc_def) => {
                        let k = lower_buff_kind(cc_def, Some(ctx), "DealDamageMulti.apply_cc")?;
                        let d = match cc_duration_sec {
                            Some(v) => resolve_value_ref(
                                v,
                                Some(ctx),
                                "DealDamageMulti.cc_duration_sec",
                            )?,
                            None => 0.0,
                        };
                        Some((k, d))
                    }
                    None => None,
                };
                let effect_id = effects.resolve_tag(effect_tag.as_deref());
                push_step(
                    out,
                    AbilityStep::DealDamageMulti {
                        mode: lower_multi_target_mode(*mode),
                        anchor: lower_target_selector(*anchor),
                        max_targets: *max_targets,
                        radius_hex: *radius_hex,
                        falloff_per_target: *falloff_per_target,
                        effect_id,
                        damage_type: lower_damage_type(*damage_type),
                        source_tag: lower_source_tag(*source_tag),
                        formula: compiled_formula,
                        can_crit: can_crit.unwrap_or(true),
                        execute_threshold: exec_thresh,
                        on_kill_inc_reg: *on_kill_inc_reg,
                        apply_cc: lowered_cc,
                        heal_pct_of_raw: *heal_pct_of_raw,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::EmpowerAttacks {
                duration_sec,
                max_attacks,
                extra_targets,
                aa_mult,
                bonus_damage_type,
                bonus_formula,
            } => {
                let dur =
                    resolve_value_ref(duration_sec, Some(ctx), "EmpowerAttacks.duration_sec")?;
                let mult = resolve_value_ref(aa_mult, Some(ctx), "EmpowerAttacks.aa_mult")?;
                let compiled_bonus = compile_damage_formula(bonus_formula, ctx)?;
                push_step(
                    out,
                    AbilityStep::EmpowerAttacks {
                        duration_sec: dur,
                        max_attacks: *max_attacks,
                        extra_targets: *extra_targets,
                        aa_mult: mult,
                        bonus_damage_type: lower_damage_type(*bonus_damage_type),
                        bonus_formula: compiled_bonus,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::SpawnSummon {
                champion_id,
                count,
                max_alive,
                near_target,
                hp_ap_scale,
                ad_ap_scale,
            } => {
                let template_id = resolve_summon(champion_id)?;
                push_step(
                    out,
                    AbilityStep::SpawnSummon {
                        template_id,
                        count: *count,
                        max_alive: *max_alive,
                        near_target: *near_target,
                        hp_ap_scale: *hp_ap_scale,
                        ad_ap_scale: *ad_ap_scale,
                    },
                    ctx.champion_id,
                )?;
            }
            AbilityStepDef::KnockbackTarget {
                target,
                distance_hex,
                stun_sec,
            } => {
                let stun = resolve_value_ref(stun_sec, Some(ctx), "KnockbackTarget.stun_sec")?;
                push_step(
                    out,
                    AbilityStep::KnockbackTarget {
                        target: lower_target_selector(*target),
                        distance_hex: *distance_hex,
                        stun_sec: stun,
                    },
                    ctx.champion_id,
                )?;
            }
        }
    }
    Ok(())
}
