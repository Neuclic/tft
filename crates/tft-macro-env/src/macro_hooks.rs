//! Declarative `MacroTriggerDef` Executor + All 14 S19 Augment Hooks & All 5 S19 Trait Macro Hooks.
//!
//! Reads every `MacroTriggerDef` directly from `data/s19_19.1b/traits_and_augments.json`
//! (`OnRoundStart`, `OnShopRoll`, `OnBuyXp`, `ModifyShopOdds`, `OnBenchEndTurn`, `InvokeMacroHook`)
//! and binds all 14 S19 economy/rule-breaker augment hooks and all 5 S19 trait macro hooks.

use crate::vocab::SeasonVocab;
use std::collections::BTreeMap;
use tft_compiler::CompiledMatchup;
use tft_schema::MacroTriggerDef;
use tft_sim_core::stats::recompute_dirty_units;
use tft_sim_core::{
    BuffInstance, BuffKind, EffectId, StackingPolicy, StatKind, StatModifier, Team, MAX_BUFFS,
};

/// Base `EffectId` namespace for macro-injected combat buffs (Jazz, 8-Bit, Country, EDM).
const MACRO_HOOK_EFFECT_BASE: u32 = 0xA000_0000;

/// Escalating cumulative damage milestones for 8-Bit High Score tiers `1..=10`.
pub const EIGHTBIT_SCORE_THRESHOLDS: [f64; 10] = [
    1_500.0, 3_500.0, 7_000.0, 12_000.0, 20_000.0, 32_000.0, 50_000.0, 75_000.0, 110_000.0,
    160_000.0,
];

/// Persistent per-player state maintained by the 5 S19 trait macro hooks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerTraitMacroState {
    /// Heartsteel: accumulated Hearts toward next cashout.
    pub heartsteel_hearts: u32,
    /// Heartsteel: consecutive/accumulated active PvP rounds since last cashout (cashes out at 4).
    pub heartsteel_rounds: u8,
    /// Heartsteel: largest single cashout achieved (tracks `TFT19_Rakan` unlock quest).
    pub heartsteel_max_payout: u32,
    /// Heartsteel: total number of payouts completed.
    pub heartsteel_payout_count: u32,

    /// 8-Bit: cumulative team combat damage dealt while 8-Bit is active.
    pub eightbit_total_damage: f64,
    /// 8-Bit: current unlocked high-score tier (`0..=10`).
    pub eightbit_high_score_tier: u8,
    /// 8-Bit: whether the max-score jackpot orb has been granted.
    pub eightbit_jackpot_claimed: bool,

    /// Jazz: last observed active trait count & computed HP/DmgAmp scaling.
    pub jazz_last_active_traits: u32,

    /// Country: last active Dreadsteed tier (`0`, `1`, or `2`).
    pub country_dreadsteed_tier: u8,

    /// EDM: last sampled EDM champion ID and cadence parameters.
    pub edm_sampled_champion: Option<String>,
    pub edm_cadence_sec: f32,
    pub edm_effectiveness: f32,
}

/// Aggregated passive modifiers computed from a player's currently owned augments' `MacroTriggerDef`s.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveAugmentMacroModifiers {
    pub shop_level_offset: i8,
    pub tier_weight_multipliers: [f32; 5],
    pub roll_cost_override: Option<u8>,
    pub free_roll_chance: f32,
    pub bonus_xp_on_buy: u16,
    pub xp_cost_override: Option<u8>,
    pub round_start_gold_delta: i16,
    pub round_start_xp_delta: u16,
    pub round_start_free_rolls: u8,
    pub pandoras_items_active: bool,
    pub pandoras_bench_slots: usize,
}

impl Default for ActiveAugmentMacroModifiers {
    fn default() -> Self {
        Self {
            shop_level_offset: 0,
            tier_weight_multipliers: [1.0; 5],
            roll_cost_override: None,
            free_roll_chance: 0.0,
            bonus_xp_on_buy: 0,
            xp_cost_override: None,
            round_start_gold_delta: 0,
            round_start_xp_delta: 0,
            round_start_free_rolls: 0,
            pandoras_items_active: false,
            pandoras_bench_slots: 0,
        }
    }
}

/// Evaluates all `MacroTriggerDef` entries attached to `augments` into a combined passive rule struct.
pub fn aggregate_augment_modifiers(
    vocab: &SeasonVocab,
    augments: &[String],
) -> ActiveAugmentMacroModifiers {
    let mut agg = ActiveAugmentMacroModifiers::default();

    for aid in augments {
        let Some(def) = vocab.augment_defs.get(aid) else {
            continue;
        };
        for trigger in &def.macro_hooks {
            match trigger {
                MacroTriggerDef::OnRoundStart {
                    gold_delta,
                    xp_delta,
                    free_rolls,
                    hook_name,
                    ..
                } => {
                    agg.round_start_gold_delta = agg.round_start_gold_delta.saturating_add(*gold_delta);
                    agg.round_start_xp_delta = agg.round_start_xp_delta.saturating_add(*xp_delta);
                    agg.round_start_free_rolls = agg.round_start_free_rolls.saturating_add(*free_rolls);
                    if hook_name.as_deref() == Some("pandoras_items_reroll") {
                        agg.pandoras_items_active = true;
                    }
                }
                MacroTriggerDef::OnShopRoll {
                    free_roll_chance,
                    roll_cost_override,
                    ..
                } => {
                    agg.free_roll_chance = (agg.free_roll_chance + *free_roll_chance).clamp(0.0, 1.0);
                    if let Some(cost) = *roll_cost_override {
                        agg.roll_cost_override = Some(
                            agg.roll_cost_override
                                .map_or(cost, |prev| prev.min(cost)),
                        );
                    }
                }
                MacroTriggerDef::OnBuyXp {
                    bonus_xp,
                    cost_override,
                    ..
                } => {
                    agg.bonus_xp_on_buy = agg.bonus_xp_on_buy.saturating_add(*bonus_xp);
                    if let Some(cost) = *cost_override {
                        agg.xp_cost_override = Some(
                            agg.xp_cost_override
                                .map_or(cost, |prev| prev.min(cost)),
                        );
                    }
                }
                MacroTriggerDef::ModifyShopOdds {
                    effective_level_offset,
                    tier_weight_multipliers,
                    ..
                } => {
                    agg.shop_level_offset = agg
                        .shop_level_offset
                        .saturating_add(*effective_level_offset);
                    if let Some(mults) = *tier_weight_multipliers {
                        for i in 0..5 {
                            agg.tier_weight_multipliers[i] *= mults[i];
                        }
                    }
                }
                MacroTriggerDef::OnBenchEndTurn {
                    reroll_bench_same_cost,
                    hook_name,
                    vars,
                } => {
                    if *reroll_bench_same_cost || hook_name.as_deref() == Some("pandoras_bench") {
                        let slots = vars.get("slots").copied().unwrap_or(3.0).round().max(1.0) as usize;
                        agg.pandoras_bench_slots = agg.pandoras_bench_slots.max(slots);
                    }
                }
                MacroTriggerDef::InvokeMacroHook { .. } => {}
            }
        }
    }

    agg
}

/// Immediate one-shot effect specification triggered upon acquiring an augment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AugmentAcquireEffects {
    pub immediate_gold: i32,
    pub immediate_xp: u16,
    pub immediate_free_rolls: u16,
    pub new_max_interest_cap: Option<u8>,
    pub grant_items: Vec<String>,
    pub grant_random_components: usize,
    pub grant_random_emblems: usize,
    pub grant_random_completed: usize,
    /// Specific `(champion_id, star, count)` grants (`grant_champion:<CHAMP_ID>`).
    pub grant_champions: Vec<(String, u8, usize)>,
    /// Random `(cost, star, count)` grants (`grant_random_champion`).
    pub grant_random_champions: Vec<(u8, u8, usize)>,
    pub open_artifact_anvil: usize,
    pub open_radiant_anvil: usize,
    pub recombobulate_tier_upgrade: Option<u8>,
}

/// Inspects an augment's `macro_hooks` and builds all immediate acquisition effects for all S19/v5 hooks.
pub fn compute_augment_acquire_effects(
    vocab: &SeasonVocab,
    aug_id: &str,
) -> AugmentAcquireEffects {
    let mut eff = AugmentAcquireEffects::default();
    let Some(def) = vocab.augment_defs.get(aug_id) else {
        return eff;
    };

    for trigger in &def.macro_hooks {
        match trigger {
            MacroTriggerDef::OnBuyXp { vars, .. } => {
                if let Some(&init_xp) = vars.get("initial_xp") {
                    eff.immediate_xp = eff.immediate_xp.saturating_add(init_xp.max(0.0).round() as u16);
                }
            }
            MacroTriggerDef::ModifyShopOdds { vars, .. } => {
                if let Some(&bonus_gold) = vars.get("bonus_gold") {
                    eff.immediate_gold += bonus_gold.round() as i32;
                }
            }
            MacroTriggerDef::OnRoundStart {
                hook_name,
                free_rolls,
                vars,
                ..
            } => {
                if let Some(&init_gold) = vars.get("initial_gold") {
                    eff.immediate_gold += init_gold.round() as i32;
                }
                if let Some(&init_rolls) = vars.get("initial_free_rolls") {
                    let r = init_rolls.max(0.0).round() as u16;
                    eff.immediate_free_rolls = eff.immediate_free_rolls.saturating_add(r);
                } else if hook_name.as_deref() == Some("trade_sector") && *free_rolls > 0 {
                    eff.immediate_free_rolls =
                        eff.immediate_free_rolls.saturating_add(*free_rolls as u16);
                }
                if hook_name.as_deref() == Some("pandoras_items_reroll") {
                    let n = vars
                        .get("bonus_components")
                        .copied()
                        .unwrap_or(1.0)
                        .round()
                        .max(0.0) as usize;
                    eff.grant_random_components += n;
                }
            }
            MacroTriggerDef::OnShopRoll { .. } => {}
            MacroTriggerDef::OnBenchEndTurn { .. } => {}
            MacroTriggerDef::InvokeMacroHook { hook_name, vars } => match hook_name.as_str() {
                "hedge_fund" => {
                    eff.immediate_gold += vars.get("initial_gold").copied().unwrap_or(22.0).round() as i32;
                    let cap = vars.get("max_interest_cap").copied().unwrap_or(10.0).round() as u8;
                    eff.new_max_interest_cap = Some(eff.new_max_interest_cap.map_or(cap, |p| p.max(cap)));
                }
                "rich_get_richer" => {
                    eff.immediate_gold += vars.get("initial_gold").copied().unwrap_or(12.0).round() as i32;
                    let cap = vars.get("max_interest_cap").copied().unwrap_or(7.0).round() as u8;
                    eff.new_max_interest_cap = Some(eff.new_max_interest_cap.map_or(cap, |p| p.max(cap)));
                }
                "recombobulator" => {
                    let upg = vars.get("tier_upgrade").copied().unwrap_or(1.0).round().max(1.0) as u8;
                    eff.recombobulate_tier_upgrade = Some(upg);
                    let rem = vars
                        .get("magnetic_removers")
                        .copied()
                        .unwrap_or(2.0)
                        .round()
                        .max(0.0) as usize;
                    for _ in 0..rem {
                        eff.grant_items.push(crate::vocab::ITEM_MAGNETIC_REMOVER.to_string());
                    }
                }
                "portable_forge" => {
                    let n = vars.get("artifact_choices").copied().unwrap_or(4.0).round().max(1.0) as usize;
                    eff.open_artifact_anvil = eff.open_artifact_anvil.max(n.min(crate::vocab::MODAL_SLOTS));
                }
                "radiant_relics" => {
                    let n = vars.get("radiant_choices").copied().unwrap_or(5.0).round().max(1.0) as usize;
                    eff.open_radiant_anvil = eff.open_radiant_anvil.max(n.min(crate::vocab::MODAL_SLOTS));
                }
                "grant_kda_emblem" => {
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(1.0) as usize;
                    for _ in 0..cnt {
                        eff.grant_items.push("TFT19_Item_KDAEmblemItem".to_string());
                    }
                }
                "grant_pentakill_crown" => {
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(1.0) as usize;
                    for _ in 0..cnt {
                        eff.grant_items.push("TFT19_Item_PentakillEmblemItem".to_string());
                    }
                }
                "grant_random_emblem" => {
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                    eff.grant_random_emblems += cnt;
                }
                "grant_random_completed" => {
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                    eff.grant_random_completed += cnt;
                }
                "grant_components" => {
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                    eff.grant_random_components += cnt;
                }
                "grant_random_champion" => {
                    let cost = (vars.get("cost").copied().unwrap_or(1.0).round() as u8).clamp(1, 5);
                    let star = (vars.get("star").copied().unwrap_or(1.0).round() as u8).clamp(1, 3);
                    let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                    if cnt > 0 {
                        eff.grant_random_champions.push((cost, star, cnt));
                    }
                }
                other => {
                    if let Some(item_id) = other.strip_prefix("grant_item:") {
                        let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                        if !item_id.is_empty() {
                            for _ in 0..cnt {
                                eff.grant_items.push(item_id.to_string());
                            }
                        }
                    } else if let Some(champ_id) = other.strip_prefix("grant_champion:") {
                        let star = (vars.get("star").copied().unwrap_or(1.0).round() as u8).clamp(1, 3);
                        let cnt = vars.get("count").copied().unwrap_or(1.0).round().max(0.0) as usize;
                        if !champ_id.is_empty() && cnt > 0 {
                            eff.grant_champions.push((champ_id.to_string(), star, cnt));
                        }
                    }
                }
            },
        }
    }

    eff
}

/// Applies pre-combat trait macro hook scaling onto a `CompiledMatchup` snapshot for `team`
/// before `tft_sim_core::run_combat` executes:
/// - `jazz_trait_scaling`: `+hp_per_trait * active_traits` MaxHpPct & `+amp_per_trait * active_traits` DmgAmpPct to all allies.
/// - `eightbit_highscore_tracker`: `+ad_per_score * high_score_tier` AdPct to 8-Bit trait holders.
/// - `country_dreadsteed_tier`: Dreadsteed empowerment (`MaxHpPct` + `AdPct`) scaled by Country star sum & tier.
/// - `edm_sample_cadence`: EDM cadence bonus (`ManaAmpFlat` + `ApFlat`) scaled by `effectiveness / cadence_sec`.
pub fn apply_pre_combat_trait_macro_hooks(
    compiled: &mut CompiledMatchup,
    team: Team,
    vocab: &SeasonVocab,
    active_traits: &BTreeMap<String, u32>,
    trait_state: &mut PlayerTraitMacroState,
) {
    let hooks = match team {
        Team::Blue => compiled.macro_hooks.blue.clone(),
        Team::Red => compiled.macro_hooks.red.clone(),
    };
    if hooks.is_empty() {
        return;
    }

    let active_trait_count: u32 = active_traits
        .iter()
        .filter(|(tid, &cnt)| vocab.is_trait_active(tid, cnt))
        .count() as u32;

    let mut applied_any = false;
    let mut eff_seq = 1u32;

    for hook in &hooks {
        let MacroTriggerDef::InvokeMacroHook { hook_name, vars } = &hook.trigger else {
            continue;
        };
        match hook_name.as_str() {
            "jazz_trait_scaling" => {
                trait_state.jazz_last_active_traits = active_trait_count;
                let hp_per = vars.get("hp_per_trait").copied().unwrap_or(0.02);
                let amp_per = vars.get("amp_per_trait").copied().unwrap_or(0.015);
                let bonus_hp_pct = hp_per * (active_trait_count as f32);
                let bonus_amp_pct = amp_per * (active_trait_count as f32);
                if bonus_hp_pct > 0.0 || bonus_amp_pct > 0.0 {
                    for u_idx in 0..compiled.snapshot.units.len() {
                        if compiled.snapshot.units[u_idx].team == team {
                            let uid = compiled.snapshot.units[u_idx].id;
                            if bonus_hp_pct > 0.0 {
                                push_perm_stat_buff(
                                    &mut compiled.snapshot,
                                    uid,
                                    EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq),
                                    StatKind::MaxHpPct,
                                    bonus_hp_pct,
                                );
                            }
                            if bonus_amp_pct > 0.0 {
                                push_perm_stat_buff(
                                    &mut compiled.snapshot,
                                    uid,
                                    EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq + 1),
                                    StatKind::DmgAmpPct,
                                    bonus_amp_pct,
                                );
                            }
                            applied_any = true;
                        }
                    }
                    eff_seq += 2;
                }
            }
            "eightbit_highscore_tracker" => {
                let ad_per = vars.get("ad_per_score").copied().unwrap_or(0.035);
                let max_scores = vars.get("max_scores").copied().unwrap_or(10.0).round() as u8;
                let tier = trait_state.eightbit_high_score_tier.min(max_scores);
                let bonus_ad_pct = ad_per * (tier as f32);
                if bonus_ad_pct > 0.0 {
                    for (u_idx, meta) in compiled.units_meta.iter().enumerate() {
                        if u_idx < compiled.snapshot.units.len()
                            && compiled.snapshot.units[u_idx].team == team
                            && meta.traits.iter().any(|t| t == "EightBit")
                        {
                            let uid = compiled.snapshot.units[u_idx].id;
                            push_perm_stat_buff(
                                &mut compiled.snapshot,
                                uid,
                                EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq),
                                StatKind::AdPct,
                                bonus_ad_pct,
                            );
                            applied_any = true;
                        }
                    }
                    eff_seq += 1;
                }
            }
            "country_dreadsteed_tier" => {
                let tier = vars.get("tier").copied().unwrap_or(1.0).round() as u8;
                let bonus_hp_ratio = vars.get("bonus_hp_ratio").copied().unwrap_or(0.25);
                trait_state.country_dreadsteed_tier = tier;
                let country_stars: u32 = compiled
                    .units_meta
                    .iter()
                    .enumerate()
                    .filter(|(idx, meta)| {
                        *idx < compiled.snapshot.units.len()
                            && compiled.snapshot.units[*idx].team == team
                            && meta.traits.iter().any(|t| t == "Country")
                    })
                    .map(|(_, meta)| meta.star as u32)
                    .sum();
                let hp_bonus = bonus_hp_ratio * 0.4 + 0.02 * (country_stars as f32);
                let ad_bonus = 0.08 * (tier as f32);
                for (u_idx, meta) in compiled.units_meta.iter().enumerate() {
                    if u_idx < compiled.snapshot.units.len()
                        && compiled.snapshot.units[u_idx].team == team
                        && meta.traits.iter().any(|t| t == "Country")
                    {
                        let uid = compiled.snapshot.units[u_idx].id;
                        push_perm_stat_buff(
                            &mut compiled.snapshot,
                            uid,
                            EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq),
                            StatKind::MaxHpPct,
                            hp_bonus,
                        );
                        push_perm_stat_buff(
                            &mut compiled.snapshot,
                            uid,
                            EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq + 1),
                            StatKind::AdPct,
                            ad_bonus,
                        );
                        applied_any = true;
                    }
                }
                eff_seq += 2;
            }
            "edm_sample_cadence" => {
                let cadence_sec = vars.get("cadence_sec").copied().unwrap_or(4.0).max(1.0);
                let effectiveness = vars.get("effectiveness").copied().unwrap_or(0.9);
                trait_state.edm_cadence_sec = cadence_sec;
                trait_state.edm_effectiveness = effectiveness;
                // Sample highest-star / highest-cost EDM unit on this team.
                let sampled = compiled
                    .units_meta
                    .iter()
                    .enumerate()
                    .filter(|(idx, meta)| {
                        *idx < compiled.snapshot.units.len()
                            && compiled.snapshot.units[*idx].team == team
                            && meta.traits.iter().any(|t| t == "EDM")
                    })
                    .max_by_key(|(_, meta)| {
                        let cost = vocab
                            .champ_meta
                            .get(&meta.champion_id)
                            .map_or(1, |c| c.cost);
                        (meta.star, cost, meta.champion_id.clone())
                    })
                    .map(|(_, meta)| meta.champion_id.clone());
                trait_state.edm_sampled_champion = sampled;

                let ap_bonus = 18.0 * (effectiveness / (cadence_sec / 3.0));
                let mana_amp_bonus = 0.10 * effectiveness;
                for (u_idx, meta) in compiled.units_meta.iter().enumerate() {
                    if u_idx < compiled.snapshot.units.len()
                        && compiled.snapshot.units[u_idx].team == team
                        && meta.traits.iter().any(|t| t == "EDM")
                    {
                        let uid = compiled.snapshot.units[u_idx].id;
                        push_perm_stat_buff(
                            &mut compiled.snapshot,
                            uid,
                            EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq),
                            StatKind::ApFlat,
                            ap_bonus,
                        );
                        push_perm_stat_buff(
                            &mut compiled.snapshot,
                            uid,
                            EffectId(MACRO_HOOK_EFFECT_BASE + eff_seq + 1),
                            StatKind::ManaAmpFlat,
                            mana_amp_bonus,
                        );
                        applied_any = true;
                    }
                }
                eff_seq += 2;
            }
            _ => {}
        }
    }

    if applied_any {
        for u in compiled.snapshot.units.as_mut_slice() {
            if u.alive {
                u.stats_dirty = true;
            }
        }
        recompute_dirty_units(&mut compiled.snapshot, &compiled.config);
        if compiled.snapshot.tick == 0 {
            for u in compiled.snapshot.units.as_mut_slice() {
                if u.alive {
                    u.current_hp = u.computed.max_hp;
                }
            }
        }
    }
}

fn push_perm_stat_buff(
    snapshot: &mut tft_sim_core::CombatSnapshot,
    target: tft_sim_core::UnitId,
    effect_id: EffectId,
    kind: StatKind,
    value: f32,
) {
    if snapshot.buffs.len() >= MAX_BUFFS {
        return;
    }
    let id = snapshot.alloc_seq();
    let _ = snapshot.buffs.try_push(BuffInstance {
        id,
        effect_id,
        source: target,
        target,
        policy: StackingPolicy::RefreshDuration,
        kind: BuffKind::Stat(StatModifier { kind, value }),
        stacks: 1,
        remaining_sec: 0.0,
        is_permanent: true,
        active: true,
    });
}

/// Post-combat outcome returned by `process_post_combat_trait_hooks`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PostCombatTraitRewards {
    /// If Heartsteel cashed out this round, `Some(total_hearts)`.
    pub heartsteel_cashout_hearts: Option<u32>,
    /// True if 8-Bit just crossed the max high-score tier jackpot.
    pub eightbit_jackpot_triggered: bool,
}

/// Updates persistent Heartsteel & 8-Bit trait macro states after a combat resolves.
pub fn process_post_combat_trait_hooks(
    compiled: &CompiledMatchup,
    team: Team,
    won_pvp: bool,
    is_pvp: bool,
    team_kills: u32,
    team_damage_dealt: f32,
    trait_state: &mut PlayerTraitMacroState,
) -> PostCombatTraitRewards {
    let mut rewards = PostCombatTraitRewards::default();
    let hooks = match team {
        Team::Blue => &compiled.macro_hooks.blue,
        Team::Red => &compiled.macro_hooks.red,
    };

    for hook in hooks {
        let MacroTriggerDef::InvokeMacroHook { hook_name, vars } = &hook.trigger else {
            continue;
        };
        match hook_name.as_str() {
            "heartsteel_hearts_payout" if is_pvp => {
                let mult = vars.get("multiplier").copied().unwrap_or(1.0);
                let base_hearts = if won_pvp {
                    20.0 + (team_kills as f32) * 10.0
                } else {
                    60.0 + (team_kills as f32) * 15.0
                };
                let gained = (base_hearts * mult).round().max(1.0) as u32;
                trait_state.heartsteel_hearts = trait_state.heartsteel_hearts.saturating_add(gained);
                trait_state.heartsteel_rounds = trait_state.heartsteel_rounds.saturating_add(1);
                if trait_state.heartsteel_rounds >= 4 {
                    let cashout = trait_state.heartsteel_hearts;
                    trait_state.heartsteel_hearts = 0;
                    trait_state.heartsteel_rounds = 0;
                    trait_state.heartsteel_payout_count += 1;
                    if cashout > trait_state.heartsteel_max_payout {
                        trait_state.heartsteel_max_payout = cashout;
                    }
                    rewards.heartsteel_cashout_hearts = Some(cashout);
                }
            }
            "eightbit_highscore_tracker" => {
                let max_scores = vars.get("max_scores").copied().unwrap_or(10.0).round() as u8;
                trait_state.eightbit_total_damage += team_damage_dealt.max(0.0) as f64;
                let mut tier = 0u8;
                for &thresh in EIGHTBIT_SCORE_THRESHOLDS.iter().take(max_scores as usize) {
                    if trait_state.eightbit_total_damage >= thresh {
                        tier += 1;
                    }
                }
                if tier > trait_state.eightbit_high_score_tier {
                    trait_state.eightbit_high_score_tier = tier;
                }
                if tier >= max_scores && !trait_state.eightbit_jackpot_claimed {
                    trait_state.eightbit_jackpot_claimed = true;
                    rewards.eightbit_jackpot_triggered = true;
                }
            }
            _ => {}
        }
    }

    rewards
}
