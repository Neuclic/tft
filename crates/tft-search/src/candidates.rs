//! Tactical positioning & flexible item-assignment candidate generator.
//!
//! Generates 40..=80+ strictly legal, canonically deduplicated Blue-half tactical plans
//! directly from `SeasonDataPack` (`champions.json` & `items.json`) with zero hardcoded
//! season/champion/item names.

use crate::error::SearchError;
use crate::planner::{
    blue_tile_to_local, local_to_blue_tile, resolve_blue_tile, UnitSignature, BLUE_TILE_COUNT,
    BLUE_TILE_START,
};
use crate::types::{EquippedCandidateItem, OpponentCandidate, SearchRequest};
use std::collections::BTreeSet;
use tft_board::{TileId, HEX_DIST};
use tft_schema::{
    AbilityStepDef, BuffKindDef, ChampionDef, FormulaScale, InterceptorDefSchema, ItemCategory,
    ItemDef, RoleKey, SeasonDataPack, StatKindDef, TeamSetup, TriggerActionDef, UnitPlacement,
    EXPECTED_BOARD_COLS, MAX_ITEMS_PER_UNIT, PLAYER_LOCAL_ROWS,
};

/// A single generated candidate plan ready for CRN evaluation and minimum-swap planning.
#[derive(Clone, Debug)]
pub struct CandidatePlan {
    /// Human-readable tactical template label (e.g. `"baseline"`, `"anti_assassin_corner_bait_left"`).
    pub label: String,
    /// Resulting Blue `TeamSetup` with units kept in the exact `orig_idx` order `0..N` of `blue_team`.
    pub team: TeamSetup,
    /// Blue global tile IDs (`28..=55`) in `orig_idx` order `0..N` (used for bit-exact fast relocation).
    pub blue_tiles: Vec<u8>,
    /// Index of this candidate's item configuration in `CandidateSet::item_configs`
    /// (candidates sharing `item_config_idx` share a single compiled snapshot per opponent!).
    pub item_config_idx: usize,
    /// Exact flexible item equips `(item_slot, item_id, target_unit_idx)` applied on top of `blue_team`.
    pub item_assignments: Vec<(usize, String, usize)>,
}

/// Complete deduplicated set of candidates plus grouped item configurations.
#[derive(Clone, Debug)]
pub struct CandidateSet {
    pub candidates: Vec<CandidatePlan>,
    /// Representative `TeamSetup` for each unique item assignment group (`item_config_idx`).
    pub item_configs: Vec<TeamSetup>,
}

/// High-level tactical role bucket derived purely from `ChampionDef`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UnitBucket {
    Tank,
    Fighter,
    Assassin,
    RangedCarry,
}

#[derive(Clone, Debug)]
struct ClassifiedUnit {
    orig_idx: usize,
    bucket: UnitBucket,
    cost: u8,
    star: u8,
    item_count: usize,
    base_hp: f32,
    base_ad: f32,
    base_ap: f32,
    range_hex: u8,
    init_local_row: u8,
    init_col: u8,
    is_local_coords: bool,
}

#[derive(Clone, Debug, Default)]
struct OpponentIntel {
    has_enemy_assassin: bool,
    enemy_carry_cols: Vec<u8>,
    enemy_tank_cols: Vec<u8>,
    enemy_assassin_cols: Vec<u8>,
}

/// Checks recursively whether a champion's declarative spell steps invoke a named combat hook.
fn spell_has_hook(steps: &[AbilityStepDef], target_hook: &str) -> bool {
    for step in steps {
        match step {
            AbilityStepDef::InvokeCombatHook { hook_name, .. } if hook_name == target_hook => {
                return true;
            }
            AbilityStepDef::RepeatSteps { body, .. } => {
                if spell_has_hook(body, target_hook) {
                    return true;
                }
            }
            AbilityStepDef::DashBehindTarget { on_pass_enemy, .. } => {
                if spell_has_hook(on_pass_enemy, target_hook) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Checks whether a champion is an Assassin or backline leaper.
fn is_assassin_champion(champ: &ChampionDef) -> bool {
    champ.role == RoleKey::Assassin
        || spell_has_hook(&champ.spell.steps, "backline_assassin_leap")
}

/// Checks whether a champion scales significantly with AP based on role and spell formulas.
fn champion_ap_affinity(champ: &ChampionDef) -> f32 {
    let mut score = match champ.role {
        RoleKey::Caster => 1.0,
        RoleKey::Specialist => 0.7,
        RoleKey::Tank => 0.25,
        _ => 0.15,
    };
    if spell_uses_scale(&champ.spell.steps, FormulaScale::ApPct)
        || spell_uses_scale(&champ.spell.steps, FormulaScale::ApRatio)
    {
        score += 0.5;
    }
    score
}

/// Checks whether a champion scales significantly with AD/AS based on role and spell formulas.
fn champion_ad_affinity(champ: &ChampionDef) -> f32 {
    let mut score = match champ.role {
        RoleKey::Marksman => 1.0,
        RoleKey::Assassin => 0.85,
        RoleKey::Fighter => 0.8,
        _ => 0.15,
    };
    if spell_uses_scale(&champ.spell.steps, FormulaScale::AdRatio) {
        score += 0.45;
    }
    score
}

fn spell_uses_scale(steps: &[AbilityStepDef], scale: FormulaScale) -> bool {
    for step in steps {
        match step {
            AbilityStepDef::DealDamage { formula, .. }
            | AbilityStepDef::DealDamageMulti { formula, .. }
            | AbilityStepDef::EmpowerAttacks {
                bonus_formula: formula,
                ..
            }
            | AbilityStepDef::SpawnProjectile { formula, .. }
            | AbilityStepDef::SpawnZone { formula, .. }
            | AbilityStepDef::ApplyShield { formula, .. }
            | AbilityStepDef::ApplyHeal { formula, .. } => {
                if formula.iter().any(|t| t.scale == scale) {
                    return true;
                }
            }
            AbilityStepDef::RepeatSteps { body, .. } => {
                if spell_uses_scale(body, scale) {
                    return true;
                }
            }
            AbilityStepDef::DashBehindTarget { on_pass_enemy, .. } => {
                if spell_uses_scale(on_pass_enemy, scale) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Computes a purely data-driven affinity score for equipping `item` onto `champ` (`unit`).
fn item_unit_affinity(
    item: &ItemDef,
    champ: &ChampionDef,
    unit: &UnitPlacement,
    bucket: UnitBucket,
) -> f32 {
    let mut tank_pts = 0.0_f32;
    let mut ad_pts = 0.0_f32;
    let mut ap_pts = 0.0_f32;
    let mut bruiser_pts = 0.0_f32;

    for m in &item.modifiers {
        match m.stat {
            StatKindDef::MaxHpFlat => {
                tank_pts += m.value / 150.0;
                bruiser_pts += m.value / 250.0;
            }
            StatKindDef::MaxHpPct => {
                tank_pts += m.value * 10.0;
                bruiser_pts += m.value * 5.0;
            }
            StatKindDef::ArmorFlat | StatKindDef::MrFlat => {
                tank_pts += m.value / 15.0;
                bruiser_pts += m.value / 30.0;
            }
            StatKindDef::DmgReductionPct => {
                tank_pts += m.value * 12.0;
                bruiser_pts += m.value * 8.0;
            }
            StatKindDef::HealShieldPowerFlat | StatKindDef::FlatDr => {
                tank_pts += m.value * 6.0;
                bruiser_pts += m.value * 3.0;
            }
            StatKindDef::AdFlat => {
                ad_pts += m.value / 15.0;
                bruiser_pts += m.value / 20.0;
            }
            StatKindDef::AdPct | StatKindDef::AllSourceAdAmp => {
                ad_pts += m.value * 8.0;
                bruiser_pts += m.value * 6.0;
            }
            StatKindDef::AsPct => {
                ad_pts += m.value * 7.0;
                bruiser_pts += m.value * 4.5;
                ap_pts += m.value * 2.5;
            }
            StatKindDef::ApFlat => {
                ap_pts += m.value / 12.0;
            }
            StatKindDef::AllSourceApAmp => {
                ap_pts += m.value * 12.0;
            }
            StatKindDef::ManaAmpFlat => {
                ap_pts += m.value * 8.0;
                ad_pts += m.value * 2.0;
            }
            StatKindDef::CritRateFlat | StatKindDef::CritMultFlat => {
                ad_pts += m.value * 6.0;
                ap_pts += m.value * 4.0;
                bruiser_pts += m.value * 4.5;
            }
            StatKindDef::SpellCritSource => {
                ap_pts += 3.0;
                ad_pts += 2.0;
            }
            StatKindDef::DmgAmpPct
            | StatKindDef::BonusTrueDmgPct
            | StatKindDef::ExecuteThreshold => {
                ad_pts += m.value * 7.0;
                ap_pts += m.value * 7.0;
                bruiser_pts += m.value * 4.0;
            }
            StatKindDef::OmnivampFlat => {
                bruiser_pts += m.value * 12.0;
                ad_pts += m.value * 5.0;
                ap_pts += m.value * 4.0;
            }
            StatKindDef::ArmorPctShred | StatKindDef::ArmorIgnoreRatio => {
                ad_pts += m.value * 5.0;
                tank_pts += m.value * 2.5;
            }
            StatKindDef::MrPctShred | StatKindDef::MrIgnoreRatio => {
                ap_pts += m.value * 5.0;
                tank_pts += m.value * 2.5;
            }
            _ => {}
        }
    }

    for trig in &item.triggers {
        for act in &trig.actions {
            match act {
                TriggerActionDef::ApplyShield { .. } | TriggerActionDef::ApplyHeal { .. } => {
                    tank_pts += 1.6;
                    bruiser_pts += 1.8;
                }
                TriggerActionDef::GrantMana { .. } => {
                    ap_pts += 2.2;
                    ad_pts += 0.8;
                }
                TriggerActionDef::ClearAggroOnSelf => {
                    bruiser_pts += 2.5;
                    ad_pts += 1.0;
                }
                TriggerActionDef::ApplyBuff { kind, .. } => match kind {
                    BuffKindDef::Burn { .. } | BuffKindDef::GrievousWounds { .. } => {
                        tank_pts += 1.5;
                        ap_pts += 1.0;
                    }
                    BuffKindDef::Untargetable { .. } => {
                        bruiser_pts += 2.0;
                    }
                    BuffKindDef::Stat { stat, .. } => match stat {
                        StatKindDef::ArmorFlat | StatKindDef::MrFlat | StatKindDef::MaxHpFlat => {
                            tank_pts += 1.5;
                        }
                        StatKindDef::ApFlat => ap_pts += 1.8,
                        StatKindDef::AsPct | StatKindDef::AdPct => ad_pts += 1.8,
                        StatKindDef::OmnivampFlat => bruiser_pts += 1.8,
                        _ => {}
                    },
                    _ => {}
                },
                TriggerActionDef::DealDamage { .. } => {
                    ad_pts += 1.2;
                    ap_pts += 1.2;
                }
                _ => {}
            }
        }
    }

    for inter in &item.interceptors {
        match inter {
            InterceptorDefSchema::DeathsDefiance { .. } => {
                bruiser_pts += 4.0;
                tank_pts += 2.0;
            }
            InterceptorDefSchema::DamageRedirect { .. } => {
                tank_pts += 3.0;
            }
        }
    }

    let role_score = match bucket {
        UnitBucket::Tank => tank_pts * 1.6 + bruiser_pts * 0.6 + ap_pts * 0.25 + ad_pts * 0.15,
        UnitBucket::Fighter => {
            bruiser_pts * 1.5 + ad_pts * 1.0 + tank_pts * 0.8 + ap_pts * 0.35
        }
        UnitBucket::Assassin => {
            bruiser_pts * 1.4 + ad_pts * 1.3 + ap_pts * 0.7 + tank_pts * 0.25
        }
        UnitBucket::RangedCarry => {
            let ap_w = champion_ap_affinity(champ);
            let ad_w = champion_ad_affinity(champ);
            ap_pts * (0.9 + ap_w) + ad_pts * (0.9 + ad_w) + bruiser_pts * 0.4 + tank_pts * 0.15
        }
    };

    // Emblem bonus: strongly prefer units that do NOT already carry the granted trait.
    let emblem_bonus = if let Some(tr) = &item.grants_trait {
        if champ.traits.iter().any(|t| t == tr) {
            -10.0
        } else {
            3.5
        }
    } else {
        0.0
    };

    let strength_mult = 1.0
        + 0.35 * (unit.star as f32)
        + 0.18 * (champ.cost as f32)
        + 0.12 * (unit.items.len() as f32);
    (role_score + emblem_bonus + 0.5).max(0.05) * strength_mult
}

/// Analyzes scouted opponents in true global board coordinates (`global_row 0..4, global_col 0..7`).
fn analyze_opponents(pack: &SeasonDataPack, opponents: &[OpponentCandidate]) -> OpponentIntel {
    let mut intel = OpponentIntel::default();
    let mut sorted_opps: Vec<&OpponentCandidate> = opponents.iter().collect();
    sorted_opps.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.seat_idx.cmp(&b.seat_idx))
    });

    for opp in sorted_opps {
        let mut best_carry: Option<((u8, usize, u8, u8), u8)> = None;
        let mut best_tank: Option<((u8, usize, u8, u8), u8)> = None;

        for unit in &opp.team.units {
            let Some((_, global_col)) = unit.resolve_global_tile(false) else {
                continue;
            };
            let Some(champ) = pack.champion_by_id(&unit.champion_id) else {
                continue;
            };

            if is_assassin_champion(champ) {
                intel.has_enemy_assassin = true;
                if !intel.enemy_assassin_cols.contains(&global_col) {
                    intel.enemy_assassin_cols.push(global_col);
                }
            }

            let is_ranged = u8::from(champ.stats.range_hex >= 2 && champ.role != RoleKey::Tank);
            let carry_key = (is_ranged, unit.items.len(), champ.cost, unit.star);
            if best_carry.is_none_or(|(k, _)| carry_key > k) {
                best_carry = Some((carry_key, global_col));
            }

            let is_tank = u8::from(champ.role == RoleKey::Tank);
            let tank_key = (is_tank, unit.items.len(), champ.cost, unit.star);
            if best_tank.is_none_or(|(k, _)| tank_key > k) {
                best_tank = Some((tank_key, global_col));
            }
        }

        if let Some((_, col)) = best_carry {
            if !intel.enemy_carry_cols.contains(&col) {
                intel.enemy_carry_cols.push(col);
            }
        }
        if let Some((_, col)) = best_tank {
            if !intel.enemy_tank_cols.contains(&col) {
                intel.enemy_tank_cols.push(col);
            }
        }
    }

    intel
}

/// Collision-free Blue-half (`4x7`) placement builder that always preserves `orig_idx` ordering.
struct LayoutBuilder {
    n: usize,
    tiles: Vec<Option<u8>>,
    used_mask: u32,
}

impl LayoutBuilder {
    fn new(n: usize) -> Self {
        Self {
            n,
            tiles: vec![None; n],
            used_mask: 0,
        }
    }

    #[inline]
    fn is_free(&self, local_row: u8, col: u8) -> bool {
        if local_row >= PLAYER_LOCAL_ROWS || col >= EXPECTED_BOARD_COLS {
            return false;
        }
        let idx = (local_row * EXPECTED_BOARD_COLS + col) as usize;
        (self.used_mask & (1u32 << idx)) == 0
    }

    fn place_exact(&mut self, unit_idx: usize, local_row: u8, col: u8) -> bool {
        if unit_idx >= self.n || self.tiles[unit_idx].is_some() || !self.is_free(local_row, col) {
            return false;
        }
        let idx = (local_row * EXPECTED_BOARD_COLS + col) as usize;
        self.used_mask |= 1u32 << idx;
        self.tiles[unit_idx] = Some(BLUE_TILE_START + idx as u8);
        true
    }

    /// Places `unit_idx` on the first unoccupied coordinate in `prefs`, falling back to the
    /// hex-closest free Blue tile to `prefs[0]` (or `(0, 3)` if empty).
    fn place_pref(&mut self, unit_idx: usize, prefs: &[(u8, u8)]) {
        if unit_idx >= self.n || self.tiles[unit_idx].is_some() {
            return;
        }
        for &(r, c) in prefs {
            if self.place_exact(unit_idx, r, c) {
                return;
            }
        }
        let anchor = prefs.first().copied().unwrap_or((0, 3));
        let anchor_tile = TileId(local_to_blue_tile(
            anchor.0.min(PLAYER_LOCAL_ROWS - 1),
            anchor.1.min(EXPECTED_BOARD_COLS - 1),
        ));
        let mut best: Option<(u8, u8)> = None;
        for local_idx in 0..BLUE_TILE_COUNT as u8 {
            if (self.used_mask & (1u32 << local_idx)) == 0 {
                let candidate_tile = BLUE_TILE_START + local_idx;
                let d = HEX_DIST[anchor_tile.index()][candidate_tile as usize];
                if best.is_none_or(|(bd, bt)| d < bd || (d == bd && candidate_tile < bt)) {
                    best = Some((d, candidate_tile));
                }
            }
        }
        if let Some((_, tile)) = best {
            let local_idx = (tile - BLUE_TILE_START) as usize;
            self.used_mask |= 1u32 << local_idx;
            self.tiles[unit_idx] = Some(tile);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.tiles
            .into_iter()
            .map(|t| t.expect("every Blue unit must be placed on a valid tile"))
            .collect()
    }
}

/// Canonical board signature for exact deduplication (sorted `(blue_tile_id, UnitSignature)`).
fn canonical_board_key(team: &TeamSetup, blue_tiles: &[u8]) -> Vec<(u8, UnitSignature)> {
    let mut entries: Vec<(u8, UnitSignature)> = team
        .units
        .iter()
        .zip(blue_tiles.iter())
        .map(|(u, &tile)| (tile, UnitSignature::from_unit(u)))
        .collect();
    entries.sort();
    entries
}

/// Applies `blue_tiles` onto a base `TeamSetup` preserving unit order and coordinate conventions.
fn apply_tiles_to_team(base: &TeamSetup, blue_tiles: &[u8]) -> TeamSetup {
    let mut out = base.clone();
    for (unit, &tile) in out.units.iter_mut().zip(blue_tiles.iter()) {
        let (local_row, col) = blue_tile_to_local(tile);
        if unit.is_player_local_coords {
            unit.row = local_row;
            unit.col = col;
        } else {
            unit.row = PLAYER_LOCAL_ROWS + local_row;
            unit.col = col;
        }
    }
    out
}

const THIEFS_GLOVES_ID: &str = "TFT_Item_ThiefsGloves";
const FORCE_OF_NATURE_ID: &str = "TFT_Item_ForceOfNature";

/// Checks all TFT item-slotting legality rules (3-item cap, unique item, Thief's Gloves
/// exclusivity, and non-redundant Emblem trait check).
fn can_equip_item_on_unit(
    pack: &SeasonDataPack,
    item_def: &ItemDef,
    champ: &ChampionDef,
    current_items: &[String],
) -> bool {
    if current_items.len() >= MAX_ITEMS_PER_UNIT {
        return false;
    }
    if item_def.id == FORCE_OF_NATURE_ID {
        return false;
    }
    // Thief's Gloves requires an empty unit and blocks any further non-consumable items.
    if item_def.id == THIEFS_GLOVES_ID && !current_items.is_empty() {
        return false;
    }
    if current_items.iter().any(|id| id == THIEFS_GLOVES_ID) {
        return false;
    }
    if item_def.unique && current_items.iter().any(|id| id == &item_def.id) {
        return false;
    }
    // Emblems cannot be equipped onto a unit that already has that trait (innate or emblem).
    if let Some(granted_trait) = &item_def.grants_trait {
        if champ.traits.iter().any(|t| t == granted_trait) {
            return false;
        }
        for existing_id in current_items {
            if let Some(existing_def) = pack.item_by_id(existing_id) {
                if existing_def.grants_trait.as_deref() == Some(granted_trait.as_str()) {
                    return false;
                }
            }
        }
    }
    true
}

/// Generates distinct legal item assignment plans for flexible unequipped items.
///
/// Plan `0` is ALWAYS the empty assignment (unmodified baseline items).
fn generate_item_assignment_plans(
    pack: &SeasonDataPack,
    blue_team: &TeamSetup,
    classified: &[ClassifiedUnit],
    unequipped_items: &[EquippedCandidateItem],
) -> Result<Vec<(String, Vec<(usize, String, usize)>)>, SearchError> {
    let mut plans: Vec<(String, Vec<(usize, String, usize)>)> =
        vec![("base_items".to_string(), Vec::new())];

    // Filter eligible flexible items (Completed / Radiant / Artifact / Emblem, excluding passive
    // ForceOfNature / Component / Consumable) while validating all IDs.
    let mut eligible: Vec<(&EquippedCandidateItem, &ItemDef)> = Vec::new();
    for cand in unequipped_items {
        let item_def = pack
            .item_by_id(&cand.item_id)
            .ok_or_else(|| SearchError::UnknownItem(cand.item_id.clone()))?;
        if item_def.id == FORCE_OF_NATURE_ID {
            continue;
        }
        match item_def.category {
            ItemCategory::Completed
            | ItemCategory::Radiant
            | ItemCategory::Artifact
            | ItemCategory::Emblem => eligible.push((cand, item_def)),
            ItemCategory::Component | ItemCategory::Consumable => {}
        }
    }

    if eligible.is_empty() || blue_team.units.is_empty() {
        return Ok(plans);
    }

    // Sort eligible items deterministically (strongest categories first, then slot).
    eligible.sort_by(|a, b| {
        let tier = |cat: ItemCategory| match cat {
            ItemCategory::Radiant => 4u8,
            ItemCategory::Artifact => 3,
            ItemCategory::Emblem => 2,
            ItemCategory::Completed => 1,
            _ => 0,
        };
        tier(b.1.category)
            .cmp(&tier(a.1.category))
            .then_with(|| a.0.item_slot.cmp(&b.0.item_slot))
            .then_with(|| a.0.item_id.cmp(&b.0.item_id))
    });

    // Resolve champion definitions once per unit.
    let mut unit_champs: Vec<&ChampionDef> = Vec::with_capacity(blue_team.units.len());
    for unit in &blue_team.units {
        let champ = pack
            .champion_by_id(&unit.champion_id)
            .ok_or_else(|| SearchError::UnknownChampion(unit.champion_id.clone()))?;
        unit_champs.push(champ);
    }

    // Precompute affinity ranking of legal target units for each eligible item.
    let mut ranked_targets: Vec<Vec<(usize, f32)>> = Vec::with_capacity(eligible.len());
    for &(_, item_def) in &eligible {
        let mut cands: Vec<(usize, f32)> = Vec::new();
        for cu in classified {
            let unit = &blue_team.units[cu.orig_idx];
            let champ = unit_champs[cu.orig_idx];
            if !can_equip_item_on_unit(pack, item_def, champ, &unit.items) {
                continue;
            }
            let score = item_unit_affinity(item_def, champ, unit, cu.bucket);
            cands.push((cu.orig_idx, score));
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked_targets.push(cands);
    }

    let mut seen_assigns: BTreeSet<Vec<(usize, String, usize)>> = BTreeSet::new();
    seen_assigns.insert(Vec::new());

    // Helper: greedily complete an item plan given optional forced choices `(eligible_idx, unit_idx)`.
    let build_plan = |forced: &[(usize, usize)]| -> Vec<(usize, String, usize)> {
        let mut unit_items: Vec<Vec<String>> =
            blue_team.units.iter().map(|u| u.items.clone()).collect();
        let mut assigns: Vec<(usize, String, usize)> = Vec::new();

        // Apply forced assignments first.
        let mut assigned_item = vec![false; eligible.len()];
        for &(e_idx, u_idx) in forced {
            if e_idx >= eligible.len() || assigned_item[e_idx] || u_idx >= unit_items.len() {
                continue;
            }
            let (cand, item_def) = eligible[e_idx];
            if can_equip_item_on_unit(pack, item_def, unit_champs[u_idx], &unit_items[u_idx]) {
                unit_items[u_idx].push(cand.item_id.clone());
                assigns.push((cand.item_slot, cand.item_id.clone(), u_idx));
                assigned_item[e_idx] = true;
            }
        }

        // Fill remaining items greedily by affinity.
        for (e_idx, &(cand, item_def)) in eligible.iter().enumerate() {
            if assigned_item[e_idx] {
                continue;
            }
            for &(u_idx, _) in &ranked_targets[e_idx] {
                if can_equip_item_on_unit(pack, item_def, unit_champs[u_idx], &unit_items[u_idx]) {
                    unit_items[u_idx].push(cand.item_id.clone());
                    assigns.push((cand.item_slot, cand.item_id.clone(), u_idx));
                    break;
                }
            }
        }

        assigns.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        assigns
    };

    // 1. Greedy #1 best-affinity plan.
    let greedy = build_plan(&[]);
    if !greedy.is_empty() && seen_assigns.insert(greedy.clone()) {
        plans.push(("items_best_affinity".to_string(), greedy));
    }

    // 2. Alternative plans exploring #2 and #3 recipients for each item (up to 8 total item plans).
    for (e_idx, targets) in ranked_targets.iter().enumerate() {
        for (rank_k, &(u_idx, _)) in targets.iter().enumerate().skip(1).take(3) {
            if plans.len() >= 8 {
                break;
            }
            let alt = build_plan(&[(e_idx, u_idx)]);
            if !alt.is_empty() && seen_assigns.insert(alt.clone()) {
                plans.push((format!("items_alt{e_idx}_r{rank_k}"), alt));
            }
        }
    }

    // 3. Pairwise alternative if >= 2 items exist and room remains.
    if eligible.len() >= 2 && plans.len() < 8 {
        if let (Some(&(u0, _)), Some(&(u1, _))) =
            (ranked_targets[0].get(1), ranked_targets[1].get(1))
        {
            let pair_alt = build_plan(&[(0, u0), (1, u1)]);
            if !pair_alt.is_empty() && seen_assigns.insert(pair_alt.clone()) {
                plans.push(("items_pair_alt".to_string(), pair_alt));
            }
        }
    }

    Ok(plans)
}

/// Applies an item assignment plan onto a base `TeamSetup`.
fn build_team_with_items(
    base: &TeamSetup,
    assignments: &[(usize, String, usize)],
) -> TeamSetup {
    let mut team = base.clone();
    for (_, item_id, u_idx) in assignments {
        team.units[*u_idx].items.push(item_id.clone());
    }
    team
}

/// Role-grouped indices of Blue units for template construction.
struct RoleRoster {
    carries: Vec<usize>,
    tanks: Vec<usize>,
    fighters: Vec<usize>,
    assassins: Vec<usize>,
    all_by_priority: Vec<usize>,
}

impl RoleRoster {
    fn primary_carry(&self) -> usize {
        self.carries
            .first()
            .or_else(|| self.fighters.first())
            .or_else(|| self.assassins.first())
            .or_else(|| self.tanks.first())
            .copied()
            .unwrap_or(0)
    }

    fn secondary_carry(&self) -> Option<usize> {
        let p = self.primary_carry();
        self.carries
            .iter()
            .copied()
            .find(|&i| i != p)
            .or_else(|| self.fighters.iter().copied().find(|&i| i != p))
            .or_else(|| self.assassins.iter().copied().find(|&i| i != p))
    }

    fn main_tank(&self) -> Option<usize> {
        let p = self.primary_carry();
        self.tanks
            .first()
            .copied()
            .or_else(|| self.fighters.iter().copied().find(|&i| i != p))
            .or_else(|| self.all_by_priority.iter().copied().find(|&i| i != p))
    }

    /// Low-priority non-primary units good for baiting corners or wrapping carries.
    fn bait_order(&self) -> Vec<usize> {
        let p = self.primary_carry();
        let mut out = Vec::new();
        // Prefer off-tanks, then low-priority ranged utility, then fighters, then main tank last.
        for &u in self.tanks.iter().skip(1) {
            if u != p {
                out.push(u);
            }
        }
        for &u in self.carries.iter().rev() {
            if u != p && !out.contains(&u) {
                out.push(u);
            }
        }
        for &u in self.fighters.iter().rev() {
            if u != p && !out.contains(&u) {
                out.push(u);
            }
        }
        if let Some(mt) = self.tanks.first().copied() {
            if mt != p && !out.contains(&mt) {
                out.push(mt);
            }
        }
        for &u in &self.assassins {
            if u != p && !out.contains(&u) {
                out.push(u);
            }
        }
        out
    }
}

/// Builds a named tactical layout (Blue global tiles `28..=55` in `orig_idx` order).
#[derive(Copy, Clone, Debug)]
enum FrontlineStyle {
    Spread,
    SoloCenter,
    SoloLeft,
    SoloRight,
    StrongLeft,
    StrongRight,
    Staggered,
    CompactCenter,
    SplitWings,
    FighterWrapLeft,
    FighterWrapRight,
}

fn build_structured_layout(
    n: usize,
    roster: &RoleRoster,
    carry_col: u8,
    carry_row: u8,
    frontline: FrontlineStyle,
    assassin_col: Option<u8>,
) -> Vec<u8> {
    let mut b = LayoutBuilder::new(n);

    // 1. Place primary & secondary carries.
    let primary = roster.primary_carry();
    let opp_corner_col = if carry_col <= 3 { 6 } else { 0 };
    b.place_pref(
        primary,
        &[
            (carry_row, carry_col),
            (3, carry_col),
            (2, carry_col),
            (3, if carry_col == 0 { 1 } else { carry_col - 1 }),
        ],
    );

    if let Some(sec) = roster.secondary_carry() {
        b.place_pref(
            sec,
            &[
                (3, opp_corner_col),
                (3, if opp_corner_col == 0 { 1 } else { 5 }),
                (2, opp_corner_col),
            ],
        );
    }

    // Remaining ranged carries fill back row away from danger.
    let back_fill: &[(u8, u8)] = if carry_col <= 3 {
        &[
            (3, 1),
            (3, 2),
            (3, 4),
            (3, 5),
            (2, 0),
            (2, 6),
            (3, 3),
            (2, 2),
            (2, 4),
        ]
    } else {
        &[
            (3, 5),
            (3, 4),
            (3, 2),
            (3, 1),
            (2, 6),
            (2, 0),
            (3, 3),
            (2, 4),
            (2, 2),
        ]
    };
    for &c_idx in &roster.carries {
        b.place_pref(c_idx, back_fill);
    }

    // 2. Place assassins if present.
    if !roster.assassins.is_empty() {
        let a_prefs: Vec<(u8, u8)> = match assassin_col {
            Some(c) => vec![
                (0, c),
                (1, c),
                (0, 6 - c),
                (1, 6 - c),
                (0, 0),
                (0, 6),
                (1, 0),
                (1, 6),
            ],
            None => {
                if carry_col <= 3 {
                    vec![(0, 6), (1, 6), (0, 5), (0, 0), (1, 0), (0, 1)]
                } else {
                    vec![(0, 0), (1, 0), (0, 1), (0, 6), (1, 6), (0, 5)]
                }
            }
        };
        for &a_idx in &roster.assassins {
            b.place_pref(a_idx, &a_prefs);
        }
    }

    // 3. Place tanks & melee fighters according to `FrontlineStyle`.
    let (tank_prefs, fighter_prefs): (&[(u8, u8)], &[(u8, u8)]) = match frontline {
        FrontlineStyle::Spread => (
            &[
                (0, 3),
                (0, 1),
                (0, 5),
                (0, 2),
                (0, 4),
                (0, 0),
                (0, 6),
                (1, 3),
            ],
            &[
                (1, 2),
                (1, 4),
                (1, 1),
                (1, 5),
                (0, 0),
                (0, 6),
                (1, 0),
                (1, 6),
            ],
        ),
        FrontlineStyle::SoloCenter => (
            &[
                (0, 3),
                (1, 2),
                (1, 4),
                (1, 1),
                (1, 5),
                (1, 3),
                (2, 3),
                (1, 0),
            ],
            &[
                (1, 1),
                (1, 5),
                (1, 0),
                (1, 6),
                (2, 2),
                (2, 4),
                (1, 2),
                (1, 4),
            ],
        ),
        FrontlineStyle::SoloLeft => (
            &[
                (0, 1),
                (1, 2),
                (1, 3),
                (1, 0),
                (1, 4),
                (2, 1),
                (1, 5),
                (0, 2),
            ],
            &[
                (1, 0),
                (1, 3),
                (1, 4),
                (1, 5),
                (2, 2),
                (2, 4),
                (1, 6),
                (0, 0),
            ],
        ),
        FrontlineStyle::SoloRight => (
            &[
                (0, 5),
                (1, 4),
                (1, 3),
                (1, 6),
                (1, 2),
                (2, 5),
                (1, 1),
                (0, 4),
            ],
            &[
                (1, 6),
                (1, 3),
                (1, 2),
                (1, 1),
                (2, 4),
                (2, 2),
                (1, 0),
                (0, 6),
            ],
        ),
        FrontlineStyle::StrongLeft => (
            &[
                (0, 1),
                (0, 2),
                (0, 0),
                (0, 3),
                (1, 1),
                (1, 2),
                (0, 4),
                (1, 0),
            ],
            &[
                (1, 0),
                (1, 2),
                (1, 3),
                (0, 4),
                (1, 1),
                (1, 4),
                (2, 1),
                (0, 5),
            ],
        ),
        FrontlineStyle::StrongRight => (
            &[
                (0, 5),
                (0, 4),
                (0, 6),
                (0, 3),
                (1, 5),
                (1, 4),
                (0, 2),
                (1, 6),
            ],
            &[
                (1, 6),
                (1, 4),
                (1, 3),
                (0, 2),
                (1, 5),
                (1, 2),
                (2, 5),
                (0, 1),
            ],
        ),
        FrontlineStyle::Staggered => (
            &[
                (0, 1),
                (0, 3),
                (0, 5),
                (1, 2),
                (1, 4),
                (0, 0),
                (0, 6),
                (1, 0),
            ],
            &[
                (1, 2),
                (1, 4),
                (1, 0),
                (1, 6),
                (2, 1),
                (2, 5),
                (1, 3),
                (0, 2),
            ],
        ),
        FrontlineStyle::CompactCenter => (
            &[
                (0, 3),
                (0, 2),
                (0, 4),
                (0, 1),
                (0, 5),
                (1, 3),
                (1, 2),
                (1, 4),
            ],
            &[
                (1, 2),
                (1, 4),
                (1, 3),
                (1, 1),
                (1, 5),
                (2, 3),
                (0, 0),
                (0, 6),
            ],
        ),
        FrontlineStyle::SplitWings => (
            &[
                (0, 0),
                (0, 6),
                (0, 1),
                (0, 5),
                (1, 1),
                (1, 5),
                (0, 2),
                (0, 4),
            ],
            &[
                (1, 0),
                (1, 6),
                (1, 2),
                (1, 4),
                (0, 2),
                (0, 4),
                (2, 1),
                (2, 5),
            ],
        ),
        FrontlineStyle::FighterWrapLeft => (
            &[
                (0, 3),
                (0, 4),
                (0, 2),
                (0, 5),
                (1, 3),
                (0, 6),
                (1, 4),
                (1, 2),
            ],
            &[
                (1, 0),
                (1, 1),
                (0, 0),
                (0, 1),
                (2, 0),
                (1, 2),
                (2, 1),
                (1, 5),
            ],
        ),
        FrontlineStyle::FighterWrapRight => (
            &[
                (0, 3),
                (0, 2),
                (0, 4),
                (0, 1),
                (1, 3),
                (0, 0),
                (1, 2),
                (1, 4),
            ],
            &[
                (1, 6),
                (1, 5),
                (0, 6),
                (0, 5),
                (2, 6),
                (1, 4),
                (2, 5),
                (1, 1),
            ],
        ),
    };

    for &t_idx in &roster.tanks {
        b.place_pref(t_idx, tank_prefs);
    }
    for &f_idx in &roster.fighters {
        b.place_pref(f_idx, fighter_prefs);
    }
    for &u_idx in &roster.all_by_priority {
        b.place_pref(u_idx, &[(1, 3), (2, 3), (0, 3)]);
    }

    b.finish()
}

/// Anti-assassin corner pocket: tucks primary carry into `(3, 0)` or `(3, 6)` and surrounds
/// EVERY adjacent hex with tanks/fighters/bait so backline leapers are body-blocked & focus-fired.
fn build_anti_assassin_pocket(n: usize, roster: &RoleRoster, left_side: bool) -> Vec<u8> {
    let mut b = LayoutBuilder::new(n);
    let primary = roster.primary_carry();
    let (carry_pos, wrap_ring, front_guard, rest_back): (
        (u8, u8),
        &[(u8, u8)],
        &[(u8, u8)],
        &[(u8, u8)],
    ) = if left_side {
        (
            (3, 0),
            &[(2, 0), (3, 1), (2, 1), (3, 2), (2, 2)],
            &[(1, 1), (1, 0), (1, 2), (0, 2), (0, 1), (0, 3)],
            &[(3, 2), (2, 2), (3, 3), (2, 3), (3, 4), (3, 6)],
        )
    } else {
        (
            (3, 6),
            &[(2, 6), (3, 5), (2, 5), (3, 4), (2, 4)],
            &[(1, 5), (1, 6), (1, 4), (0, 4), (0, 5), (0, 3)],
            &[(3, 4), (2, 4), (3, 3), (2, 3), (3, 2), (3, 0)],
        )
    };

    b.place_pref(primary, &[carry_pos]);
    // Immediately surround carry with melee/tanks so no empty adjacent hex remains for assassins.
    let mut guardians: Vec<usize> = Vec::new();
    for &u in &roster.tanks {
        if u != primary {
            guardians.push(u);
        }
    }
    for &u in &roster.fighters {
        if u != primary && !guardians.contains(&u) {
            guardians.push(u);
        }
    }
    for (k, &g) in guardians.iter().enumerate() {
        if k < 3 {
            b.place_pref(g, wrap_ring);
        } else {
            b.place_pref(g, front_guard);
        }
    }
    for &c in &roster.carries {
        b.place_pref(c, rest_back);
    }
    for &a in &roster.assassins {
        b.place_pref(a, front_guard);
    }
    for &u in &roster.all_by_priority {
        b.place_pref(u, wrap_ring);
    }
    b.finish()
}

/// Anti-assassin corner bait: places tanks/bait in the FARTHEST back corners `(3, 0)` / `(3, 6)`
/// so `backline_assassin_leap` (which targets the farthest living enemy!) leaps onto tanks
/// instead of our primary carry, who sits safely protected on row 2 / inner row 3!
fn build_anti_assassin_bait(n: usize, roster: &RoleRoster, carry_left_inner: bool) -> Vec<u8> {
    let mut b = LayoutBuilder::new(n);
    let primary = roster.primary_carry();
    let (bait_corners, carry_spots, inner_guard, outer_front): (
        &[(u8, u8)],
        &[(u8, u8)],
        &[(u8, u8)],
        &[(u8, u8)],
    ) = if carry_left_inner {
        (
            &[(3, 6), (3, 0), (3, 5), (3, 1)],
            &[(2, 1), (2, 2), (2, 0), (3, 2), (2, 3)],
            &[(1, 1), (1, 2), (2, 0), (2, 3), (1, 3), (3, 1)],
            &[(0, 2), (0, 3), (0, 1), (0, 4), (1, 4), (1, 0)],
        )
    } else {
        (
            &[(3, 0), (3, 6), (3, 1), (3, 5)],
            &[(2, 5), (2, 4), (2, 6), (3, 4), (2, 3)],
            &[(1, 5), (1, 4), (2, 6), (2, 3), (1, 3), (3, 5)],
            &[(0, 4), (0, 3), (0, 5), (0, 2), (1, 2), (1, 6)],
        )
    };

    // Put tanks/off-tanks in the far corners first to soak farthest-enemy leaps!
    let mut corner_baits: Vec<usize> = roster
        .tanks
        .iter()
        .copied()
        .filter(|&u| u != primary)
        .collect();
    for u in roster.bait_order() {
        if !corner_baits.contains(&u) {
            corner_baits.push(u);
        }
    }
    for &u in corner_baits.iter().take(2) {
        b.place_pref(u, bait_corners);
    }

    b.place_pref(primary, carry_spots);
    for &c in &roster.carries {
        b.place_pref(c, carry_spots);
    }
    for &t in &roster.tanks {
        b.place_pref(t, outer_front);
    }
    for &f in &roster.fighters {
        b.place_pref(f, inner_guard);
    }
    for &u in &roster.all_by_priority {
        b.place_pref(u, inner_guard);
    }
    b.finish()
}

/// Anti-assassin reverse clump: pulls the entire frontline back onto rows 2–3 alongside carries
/// so assassins leap into a dense wall of tanks & melee bruisers.
fn build_reverse_clump(n: usize, roster: &RoleRoster, left_bias: bool) -> Vec<u8> {
    let mut b = LayoutBuilder::new(n);
    let primary = roster.primary_carry();
    let (carry_spots, tank_spots, fighter_spots): (&[(u8, u8)], &[(u8, u8)], &[(u8, u8)]) =
        if left_bias {
            (
                &[(2, 1), (2, 2), (3, 1), (2, 0), (3, 2)],
                &[(3, 0), (3, 2), (2, 0), (1, 1), (1, 2), (3, 3), (2, 3)],
                &[(2, 3), (3, 3), (1, 0), (1, 3), (2, 4), (3, 4)],
            )
        } else {
            (
                &[(2, 5), (2, 4), (3, 5), (2, 6), (3, 4)],
                &[(3, 6), (3, 4), (2, 6), (1, 5), (1, 4), (3, 3), (2, 3)],
                &[(2, 3), (3, 3), (1, 6), (1, 3), (2, 2), (3, 2)],
            )
        };
    b.place_pref(primary, carry_spots);
    for &t in &roster.tanks {
        b.place_pref(t, tank_spots);
    }
    for &c in &roster.carries {
        b.place_pref(c, carry_spots);
    }
    for &f in &roster.fighters {
        b.place_pref(f, fighter_spots);
    }
    for &u in &roster.all_by_priority {
        b.place_pref(u, tank_spots);
    }
    b.finish()
}

/// Generates a minimal-disruption horizontal mirror of the current baseline tiles.
fn build_mirror_tiles(base_tiles: &[u8]) -> Vec<u8> {
    base_tiles
        .iter()
        .map(|&tile| {
            let (r, c) = blue_tile_to_local(tile);
            local_to_blue_tile(r, (EXPECTED_BOARD_COLS - 1) - c)
        })
        .collect()
}

/// Horizontally mirrors only rows matching `predicate(local_row)`.
fn build_partial_mirror_tiles(base_tiles: &[u8], mirror_row: impl Fn(u8) -> bool) -> Vec<u8> {
    let n = base_tiles.len();
    let mut b = LayoutBuilder::new(n);
    // Keep un-mirrored units fixed first.
    for (i, &tile) in base_tiles.iter().enumerate() {
        let (r, c) = blue_tile_to_local(tile);
        if !mirror_row(r) {
            b.place_pref(i, &[(r, c)]);
        }
    }
    // Mirror the remaining units.
    for (i, &tile) in base_tiles.iter().enumerate() {
        let (r, c) = blue_tile_to_local(tile);
        if mirror_row(r) {
            b.place_pref(i, &[(r, (EXPECTED_BOARD_COLS - 1) - c), (r, c)]);
        }
    }
    b.finish()
}

/// Shifts all units by `delta_col` (clamped inside `0..7` without collisions).
fn build_shifted_board_tiles(base_tiles: &[u8], delta_col: i8) -> Vec<u8> {
    let n = base_tiles.len();
    let mut b = LayoutBuilder::new(n);
    // Order units from the edge moving outward to preserve relative order cleanly.
    let mut order: Vec<usize> = (0..n).collect();
    if delta_col > 0 {
        order.sort_by_key(|&i| std::cmp::Reverse(blue_tile_to_local(base_tiles[i]).1));
    } else {
        order.sort_by_key(|&i| blue_tile_to_local(base_tiles[i]).1);
    }
    for i in order {
        let (r, c) = blue_tile_to_local(base_tiles[i]);
        let nc = (c as i8 + delta_col).clamp(0, (EXPECTED_BOARD_COLS - 1) as i8) as u8;
        b.place_pref(i, &[(r, nc), (r, c)]);
    }
    b.finish()
}

/// Moves a single unit `target_idx` to `(dst_row, dst_col)`, swapping if occupied.
fn build_move_or_swap_single(
    base_tiles: &[u8],
    target_idx: usize,
    dst_row: u8,
    dst_col: u8,
) -> Vec<u8> {
    let mut tiles = base_tiles.to_vec();
    if target_idx >= tiles.len() || dst_row >= PLAYER_LOCAL_ROWS || dst_col >= EXPECTED_BOARD_COLS {
        return tiles;
    }
    let dst_tile = local_to_blue_tile(dst_row, dst_col);
    let src_tile = tiles[target_idx];
    if dst_tile == src_tile {
        return tiles;
    }
    if let Some(other_idx) = tiles.iter().position(|&t| t == dst_tile) {
        tiles.swap(target_idx, other_idx);
    } else {
        tiles[target_idx] = dst_tile;
    }
    tiles
}

/// Swaps the tiles of two specific units on `base_tiles`.
fn build_swap_pair(base_tiles: &[u8], a: usize, b: usize) -> Vec<u8> {
    let mut tiles = base_tiles.to_vec();
    if a < tiles.len() && b < tiles.len() && a != b {
        tiles.swap(a, b);
    }
    tiles
}

/// Generates a rich, strictly legal, canonically deduplicated `CandidateSet` for `request`.
///
/// Candidate `0` is ALWAYS the unmodified `request.blue_team` baseline.
pub fn generate_candidates(
    pack: &SeasonDataPack,
    request: &SearchRequest,
) -> Result<CandidateSet, SearchError> {
    let blue = &request.blue_team;
    if blue.units.is_empty() {
        return Err(SearchError::InvalidRequest(
            "blue_team must contain at least one unit".to_string(),
        ));
    }
    let max_candidates = request.config.max_candidates.max(1);

    // 1. Validate & classify every Blue unit.
    let mut base_tiles = Vec::with_capacity(blue.units.len());
    let mut seen_tiles = [false; BLUE_TILE_COUNT];
    let mut classified = Vec::with_capacity(blue.units.len());

    for (orig_idx, unit) in blue.units.iter().enumerate() {
        let tile = resolve_blue_tile(unit)?;
        let local_idx = (tile - BLUE_TILE_START) as usize;
        if seen_tiles[local_idx] {
            return Err(SearchError::DuplicateTile { tile_id: tile });
        }
        seen_tiles[local_idx] = true;
        base_tiles.push(tile);

        let champ = pack
            .champion_by_id(&unit.champion_id)
            .ok_or_else(|| SearchError::UnknownChampion(unit.champion_id.clone()))?;
        let star_idx = unit.star.saturating_sub(1) as usize;
        let hp = champ
            .stats
            .hp
            .get(star_idx)
            .or_else(|| champ.stats.hp.last())
            .copied()
            .unwrap_or(800.0);
        let ad = champ
            .stats
            .ad
            .get(star_idx)
            .or_else(|| champ.stats.ad.last())
            .copied()
            .unwrap_or(50.0);

        let bucket = if is_assassin_champion(champ) {
            UnitBucket::Assassin
        } else if champ.role == RoleKey::Tank {
            UnitBucket::Tank
        } else if champ.stats.range_hex <= 1 {
            UnitBucket::Fighter
        } else {
            UnitBucket::RangedCarry
        };

        let (init_local_row, init_col) = blue_tile_to_local(tile);
        classified.push(ClassifiedUnit {
            orig_idx,
            bucket,
            cost: champ.cost,
            star: unit.star,
            item_count: unit.items.len(),
            base_hp: hp,
            base_ad: ad,
            base_ap: champ.stats.base_ap,
            range_hex: champ.stats.range_hex,
            init_local_row,
            init_col,
            is_local_coords: unit.is_player_local_coords,
        });
    }

    let _ = classified.iter().map(|c| (c.range_hex, c.is_local_coords));

    // Rank units per bucket cleanly by (item_count, cost, star, stats).
    let mut carries: Vec<usize> = classified
        .iter()
        .filter(|u| u.bucket == UnitBucket::RangedCarry)
        .map(|u| u.orig_idx)
        .collect();
    carries.sort_by(|&a, &b| {
        let ua = &classified[a];
        let ub = &classified[b];
        (ub.item_count, ub.cost, ub.star)
            .cmp(&(ua.item_count, ua.cost, ua.star))
            .then_with(|| (ub.base_ad + ub.base_ap).total_cmp(&(ua.base_ad + ua.base_ap)))
            .then_with(|| a.cmp(&b))
    });

    let mut tanks: Vec<usize> = classified
        .iter()
        .filter(|u| u.bucket == UnitBucket::Tank)
        .map(|u| u.orig_idx)
        .collect();
    tanks.sort_by(|&a, &b| {
        let ua = &classified[a];
        let ub = &classified[b];
        (ub.item_count, ub.cost, ub.star)
            .cmp(&(ua.item_count, ua.cost, ua.star))
            .then_with(|| ub.base_hp.total_cmp(&ua.base_hp))
            .then_with(|| a.cmp(&b))
    });

    let mut fighters: Vec<usize> = classified
        .iter()
        .filter(|u| u.bucket == UnitBucket::Fighter)
        .map(|u| u.orig_idx)
        .collect();
    fighters.sort_by(|&a, &b| {
        let ua = &classified[a];
        let ub = &classified[b];
        (ub.item_count, ub.cost, ub.star)
            .cmp(&(ua.item_count, ua.cost, ua.star))
            .then_with(|| ub.base_hp.total_cmp(&ua.base_hp))
            .then_with(|| a.cmp(&b))
    });

    let mut assassins: Vec<usize> = classified
        .iter()
        .filter(|u| u.bucket == UnitBucket::Assassin)
        .map(|u| u.orig_idx)
        .collect();
    assassins.sort_by(|&a, &b| {
        let ua = &classified[a];
        let ub = &classified[b];
        (ub.item_count, ub.cost, ub.star)
            .cmp(&(ua.item_count, ua.cost, ua.star))
            .then_with(|| ub.base_ad.total_cmp(&ua.base_ad))
            .then_with(|| a.cmp(&b))
    });

    let mut all_by_priority: Vec<usize> = (0..classified.len()).collect();
    all_by_priority.sort_by(|&a, &b| {
        let ua = &classified[a];
        let ub = &classified[b];
        (ub.item_count, ub.cost, ub.star)
            .cmp(&(ua.item_count, ua.cost, ua.star))
            .then_with(|| a.cmp(&b))
    });

    let roster = RoleRoster {
        carries,
        tanks,
        fighters,
        assassins,
        all_by_priority,
    };

    // 2. Analyze opponent threats & carry columns.
    let intel = analyze_opponents(pack, &request.opponents);

    // 3. Build flexible unequipped item assignment plans (plan 0 = base items).
    let item_plans =
        generate_item_assignment_plans(pack, blue, &classified, &request.unequipped_items)?;
    let item_configs: Vec<TeamSetup> = item_plans
        .iter()
        .map(|(_, assigns)| build_team_with_items(blue, assigns))
        .collect();

    // 4. Generate ordered pool of pure tactical layout templates (label, blue_tiles).
    let n = blue.units.len();
    let primary_carry = roster.primary_carry();
    let main_tank = roster.main_tank();
    let mut layouts: Vec<(String, Vec<u8>)> = Vec::with_capacity(96);

    // Layout 0: baseline positions.
    layouts.push(("baseline".to_string(), base_tiles.clone()));

    // Core high-impact layouts (evaluated first!).
    layouts.push(("mirror_horizontal".to_string(), build_mirror_tiles(&base_tiles)));

    if intel.has_enemy_assassin {
        layouts.push((
            "anti_assassin_corner_bait_left".to_string(),
            build_anti_assassin_bait(n, &roster, true),
        ));
        layouts.push((
            "anti_assassin_corner_bait_right".to_string(),
            build_anti_assassin_bait(n, &roster, false),
        ));
        layouts.push((
            "anti_assassin_pocket_left".to_string(),
            build_anti_assassin_pocket(n, &roster, true),
        ));
        layouts.push((
            "anti_assassin_pocket_right".to_string(),
            build_anti_assassin_pocket(n, &roster, false),
        ));
        layouts.push((
            "anti_assassin_reverse_clump_left".to_string(),
            build_reverse_clump(n, &roster, true),
        ));
        layouts.push((
            "anti_assassin_reverse_clump_right".to_string(),
            build_reverse_clump(n, &roster, false),
        ));
    }

    // Carry cornering & diagonal opposite / same-side enemy primary carry.
    for (idx, &enemy_col) in intel.enemy_carry_cols.iter().take(2).enumerate() {
        let diag_col = if enemy_col <= 3 { 6 } else { 0 };
        let same_col = if enemy_col <= 3 { 0 } else { 6 };
        layouts.push((
            format!("carry_diag_opp{idx}_spread"),
            build_structured_layout(n, &roster, diag_col, 3, FrontlineStyle::Spread, None),
        ));
        layouts.push((
            format!("carry_same_opp{idx}_spread"),
            build_structured_layout(n, &roster, same_col, 3, FrontlineStyle::Spread, None),
        ));
    }

    layouts.push((
        "carry_left_spread".to_string(),
        build_structured_layout(n, &roster, 0, 3, FrontlineStyle::Spread, None),
    ));
    layouts.push((
        "carry_right_spread".to_string(),
        build_structured_layout(n, &roster, 6, 3, FrontlineStyle::Spread, None),
    ));
    layouts.push((
        "solo_tank_center_carry_left".to_string(),
        build_structured_layout(n, &roster, 0, 3, FrontlineStyle::SoloCenter, None),
    ));
    layouts.push((
        "solo_tank_center_carry_right".to_string(),
        build_structured_layout(n, &roster, 6, 3, FrontlineStyle::SoloCenter, None),
    ));
    layouts.push((
        "staggered_frontline_carry_left".to_string(),
        build_structured_layout(n, &roster, 0, 3, FrontlineStyle::Staggered, None),
    ));
    layouts.push((
        "staggered_frontline_carry_right".to_string(),
        build_structured_layout(n, &roster, 6, 3, FrontlineStyle::Staggered, None),
    ));
    layouts.push((
        "strong_left_clump_carry_left".to_string(),
        build_structured_layout(n, &roster, 0, 3, FrontlineStyle::StrongLeft, None),
    ));
    layouts.push((
        "strong_right_clump_carry_right".to_string(),
        build_structured_layout(n, &roster, 6, 3, FrontlineStyle::StrongRight, None),
    ));
    layouts.push((
        "strong_left_clump_carry_right".to_string(),
        build_structured_layout(n, &roster, 6, 3, FrontlineStyle::StrongLeft, None),
    ));
    layouts.push((
        "strong_right_clump_carry_left".to_string(),
        build_structured_layout(n, &roster, 0, 3, FrontlineStyle::StrongRight, None),
    ));

    // Include anti-assassin pockets/baits even when no assassin scouted (good vs melee dives too!).
    if !intel.has_enemy_assassin {
        layouts.push((
            "corner_pocket_left".to_string(),
            build_anti_assassin_pocket(n, &roster, true),
        ));
        layouts.push((
            "corner_pocket_right".to_string(),
            build_anti_assassin_pocket(n, &roster, false),
        ));
        layouts.push((
            "corner_bait_left".to_string(),
            build_anti_assassin_bait(n, &roster, true),
        ));
        layouts.push((
            "corner_bait_right".to_string(),
            build_anti_assassin_bait(n, &roster, false),
        ));
        layouts.push((
            "reverse_clump_left".to_string(),
            build_reverse_clump(n, &roster, true),
        ));
        layouts.push((
            "reverse_clump_right".to_string(),
            build_reverse_clump(n, &roster, false),
        ));
    }

    // Minimal-swap local perturbations & column-shift evasion around baseline.
    layouts.push((
        "mirror_backline_only".to_string(),
        build_partial_mirror_tiles(&base_tiles, |r| r >= 2),
    ));
    layouts.push((
        "mirror_frontline_only".to_string(),
        build_partial_mirror_tiles(&base_tiles, |r| r <= 1),
    ));
    layouts.push((
        "shift_board_left_1".to_string(),
        build_shifted_board_tiles(&base_tiles, -1),
    ));
    layouts.push((
        "shift_board_right_1".to_string(),
        build_shifted_board_tiles(&base_tiles, 1),
    ));

    let pc_row = classified[primary_carry].init_local_row;
    let pc_col = classified[primary_carry].init_col;
    for delta in [-1i8, 1, -2, 2] {
        let nc = (pc_col as i8 + delta).clamp(0, 6) as u8;
        if nc != pc_col {
            layouts.push((
                format!("evade_carry_col_{nc}"),
                build_move_or_swap_single(&base_tiles, primary_carry, pc_row, nc),
            ));
        }
    }
    if pc_row == 3 {
        layouts.push((
            "carry_step_row2".to_string(),
            build_move_or_swap_single(&base_tiles, primary_carry, 2, pc_col),
        ));
        layouts.push((
            "carry_opp_corner_direct".to_string(),
            build_move_or_swap_single(&base_tiles, primary_carry, 3, 6 - pc_col),
        ));
    } else {
        layouts.push((
            "carry_drop_row3".to_string(),
            build_move_or_swap_single(&base_tiles, primary_carry, 3, pc_col),
        ));
    }

    if let Some(mt) = main_tank {
        let mt_row = classified[mt].init_local_row;
        let mt_col = classified[mt].init_col;
        for delta in [-1i8, 1, -2, 2] {
            let nc = (mt_col as i8 + delta).clamp(0, 6) as u8;
            if nc != mt_col {
                layouts.push((
                    format!("evade_tank_col_{nc}"),
                    build_move_or_swap_single(&base_tiles, mt, mt_row, nc),
                ));
            }
        }
        if mt_row > 0 {
            layouts.push((
                "tank_step_row0".to_string(),
                build_move_or_swap_single(&base_tiles, mt, 0, mt_col),
            ));
        }
        if roster.tanks.len() >= 2 {
            layouts.push((
                "swap_top_two_tanks".to_string(),
                build_swap_pair(&base_tiles, roster.tanks[0], roster.tanks[1]),
            ));
        }
    }

    if let Some(sec) = roster.secondary_carry() {
        layouts.push((
            "swap_primary_secondary_carry".to_string(),
            build_swap_pair(&base_tiles, primary_carry, sec),
        ));
    }

    // Additional structured frontline & carry variations.
    let extra_styles = [
        ("compact_wall", FrontlineStyle::CompactCenter),
        ("split_wings", FrontlineStyle::SplitWings),
        ("solo_left", FrontlineStyle::SoloLeft),
        ("solo_right", FrontlineStyle::SoloRight),
        ("fighter_wrap_left", FrontlineStyle::FighterWrapLeft),
        ("fighter_wrap_right", FrontlineStyle::FighterWrapRight),
    ];
    for (style_name, style) in extra_styles {
        for &(c_col, side_lbl) in &[(0u8, "L"), (6u8, "R"), (3u8, "C")] {
            layouts.push((
                format!("{style_name}_carry_{side_lbl}"),
                build_structured_layout(n, &roster, c_col, 3, style, None),
            ));
        }
    }

    // Carry row-2 aggressive and shifted-column structured layouts (ensures smooth scaling to 64..80+).
    for &(c_row, r_lbl) in &[(3u8, "r3"), (2u8, "r2")] {
        for c_col in [1u8, 5, 2, 4, 3, 0, 6] {
            for &(style_lbl, style) in &[
                ("spread", FrontlineStyle::Spread),
                ("soloC", FrontlineStyle::SoloCenter),
                ("stagger", FrontlineStyle::Staggered),
                ("wall", FrontlineStyle::CompactCenter),
                ("wings", FrontlineStyle::SplitWings),
            ] {
                layouts.push((
                    format!("grid_{r_lbl}_c{c_col}_{style_lbl}"),
                    build_structured_layout(n, &roster, c_col, c_row, style, None),
                ));
            }
        }
    }

    // Assassin snipe column variants when Blue fields assassins.
    if !roster.assassins.is_empty() {
        for a_col in [0u8, 6, 3, 1, 5, 2, 4] {
            layouts.push((
                format!("blue_assassin_col_{a_col}"),
                build_structured_layout(n, &roster, 0, 3, FrontlineStyle::Spread, Some(a_col)),
            ));
        }
    }

    // Single-unit tile sweep fallback (for tiny 1-2 unit boards so they still get diverse candidates).
    if n <= 3 {
        for r in (0..PLAYER_LOCAL_ROWS).rev() {
            for c in 0..EXPECTED_BOARD_COLS {
                layouts.push((
                    format!("micro_pc_r{r}_c{c}"),
                    build_move_or_swap_single(&base_tiles, primary_carry, r, c),
                ));
            }
        }
    }

    // 5. Combine layouts with item assignment plans, canonically deduplicating up to `max_candidates`.
    let mut candidates: Vec<CandidatePlan> = Vec::with_capacity(max_candidates);
    let mut seen_keys: BTreeSet<Vec<(u8, UnitSignature)>> = BTreeSet::new();

    let mut push_has_room = |label: String, tiles: Vec<u8>, item_config_idx: usize| -> bool {
        if candidates.len() >= max_candidates {
            return false;
        }
        let team = apply_tiles_to_team(&item_configs[item_config_idx], &tiles);
        let key = canonical_board_key(&team, &tiles);
        if seen_keys.insert(key) {
            candidates.push(CandidatePlan {
                label,
                team,
                blue_tiles: tiles,
                item_config_idx,
                item_assignments: item_plans[item_config_idx].1.clone(),
            });
        }
        candidates.len() < max_candidates
    };

    // Candidate 0 MUST ALWAYS be the unmodified baseline (item_config_idx = 0, base_tiles).
    push_has_room("baseline".to_string(), base_tiles.clone(), 0);

    // If flexible unequipped items exist, prioritize pure item slotting on baseline + paired
    // combinations with top tactical layouts so itemization and positioning are co-optimized!
    if item_plans.len() > 1 {
        // First: baseline board positions + every distinct item assignment plan.
        for (plan_idx, (plan_lbl, _)) in item_plans.iter().enumerate().skip(1) {
            if !push_has_room(format!("baseline+{plan_lbl}"), base_tiles.clone(), plan_idx) {
                break;
            }
        }

        // Second: top tactical layouts paired with best-affinity item plan (plan 1).
        for (layout_lbl, tiles) in layouts.iter().skip(1).take(24) {
            if !push_has_room(format!("{layout_lbl}+{}", item_plans[1].0), tiles.clone(), 1) {
                break;
            }
        }

        // Third: interleave alternative item plans (plan 2..) with top 10 layouts.
        'item_pairs: for (plan_idx, (plan_lbl, _)) in item_plans.iter().enumerate().skip(2) {
            for (layout_lbl, tiles) in layouts.iter().skip(1).take(10) {
                if !push_has_room(format!("{layout_lbl}+{plan_lbl}"), tiles.clone(), plan_idx) {
                    break 'item_pairs;
                }
            }
        }
    }

    // Fill remaining slots with pure positioning templates (item_config_idx = 0) and then
    // remaining layouts paired with best item plan if items exist.
    for (layout_lbl, tiles) in &layouts {
        if !push_has_room(layout_lbl.clone(), tiles.clone(), 0) {
            break;
        }
    }

    if item_plans.len() > 1 {
        for (layout_lbl, tiles) in layouts.iter().skip(1) {
            if !push_has_room(format!("{layout_lbl}+{}", item_plans[1].0), tiles.clone(), 1) {
                break;
            }
        }
    }

    Ok(CandidateSet {
        candidates,
        item_configs,
    })
}
