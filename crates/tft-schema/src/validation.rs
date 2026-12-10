//! Season data pack loading, strict contract validation, and fidelity auditing.

use crate::champion::{
    AbilityStepDef, ChampionDef, FormulaTerm, SpellDef, TargetSelectorDef,
};
use crate::fidelity::FidelitySummary;
use crate::item::{
    BuffKindDef, InterceptorDefSchema, ItemCategory, ItemDef, StackingPolicyDef, StatModifierDef,
    TriggerActionDef, TriggerDefSchema, TriggerEventDef, ValueRef,
};
use crate::macro_rules::MacroRules;
use crate::manifest::{Manifest, RoleKey};
use crate::matchup::{MatchupFile, TeamSetup, UnitPlacement};
use crate::trait_augment::{AugmentDef, TraitDef, TraitsAndAugmentsFile};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Maximum number of equipped items allowed on a single unit.
pub const MAX_ITEMS_PER_UNIT: usize = 3;
/// Required hex board row count.
pub const EXPECTED_BOARD_ROWS: u8 = 8;
/// Required hex board column count.
pub const EXPECTED_BOARD_COLS: u8 = 7;
/// Number of player-local rows per team half.
pub const PLAYER_LOCAL_ROWS: u8 = 4;
/// Maximum register index (exclusive) for `AbilityExecution::{unit_regs, num_regs}`.
pub const MAX_ABILITY_REGISTERS: u8 = 4;

/// I/O or JSON deserialization failure when loading data pack or matchup files.
#[derive(Debug, Error)]
pub enum LoadError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

/// Contract violation discovered during data pack or matchup validation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("invalid board dimensions: expected 8x7, got {rows}x{cols}")]
    InvalidBoardDimensions { rows: u8, cols: u8 },

    #[error("invalid manifest field `{field}`: {reason}")]
    InvalidManifestField { field: String, reason: String },

    #[error("manifest missing required role config for `{role:?}`")]
    MissingRoleConfig { role: RoleKey },

    #[error("empty ID found in {entity_kind} table")]
    EmptyId { entity_kind: &'static str },

    #[error("duplicate {entity_kind} ID `{id}`")]
    DuplicateId { entity_kind: &'static str, id: String },

    #[error("invalid star array for `{entity_id}` field `{field}` (len={len}): {reason}")]
    InvalidStarArray {
        entity_id: String,
        field: String,
        len: usize,
        reason: String,
    },

    #[error("invalid numeric value for `{entity_id}` field `{field}`: {reason}")]
    InvalidNumericField {
        entity_id: String,
        field: String,
        reason: String,
    },

    #[error("{source_kind} `{source_id}` references unknown trait `{trait_id}`")]
    UnknownTraitReference {
        source_kind: &'static str,
        source_id: String,
        trait_id: String,
    },

    #[error("item `{item_id}` recipe references unknown component `{component_id}`")]
    UnknownItemComponent {
        item_id: String,
        component_id: String,
    },

    #[error("item `{item_id}` recipe ingredient `{component_id}` has category `{actual_category:?}`, expected `Component`")]
    RecipeIngredientNotComponent {
        item_id: String,
        component_id: String,
        actual_category: ItemCategory,
    },

    #[error("champion `{champion_id}` spell references missing var `{var_name}` in {context}")]
    MissingSpellVar {
        champion_id: String,
        var_name: String,
        context: String,
    },

    #[error("champion `{champion_id}` spell var `{var_name}` has invalid star array (len={len}): {reason}")]
    InvalidSpellVarArray {
        champion_id: String,
        var_name: String,
        len: usize,
        reason: String,
    },

    #[error("champion `{champion_id}` has invalid formula term in {context}: {reason}")]
    InvalidFormulaTerm {
        champion_id: String,
        context: String,
        reason: String,
    },

    #[error("champion `{champion_id}` references out-of-range {reg_kind} register {reg} (must be < {max_exclusive})")]
    InvalidRegisterIndex {
        champion_id: String,
        reg_kind: &'static str,
        reg: u8,
        max_exclusive: u8,
    },

    #[error("invalid spell step on champion `{champion_id}` in {context}: {reason}")]
    InvalidSpellStep {
        champion_id: String,
        context: String,
        reason: String,
    },

    #[error("invalid trigger on `{owner_id}`: {reason}")]
    InvalidTrigger { owner_id: String, reason: String },

    #[error("invalid interceptor on `{owner_id}`: {reason}")]
    InvalidInterceptor { owner_id: String, reason: String },

    #[error("invalid breakpoints on trait `{trait_id}`: {reason}")]
    InvalidTraitBreakpoints { trait_id: String, reason: String },

    #[error("invalid macro_rules field `{field}`: {reason}")]
    InvalidMacroRules { field: String, reason: String },

    #[error("macro_rules unlockable champion references unknown champion `{champion_id}`")]
    UnknownUnlockableChampion { champion_id: String },

    #[error("matchup {team} unit[{unit_index}] references unknown champion `{champion_id}`")]
    UnknownMatchupChampion {
        team: &'static str,
        unit_index: usize,
        champion_id: String,
    },

    #[error("matchup {team} unit[{unit_index}] references unknown item `{item_id}`")]
    UnknownMatchupItem {
        team: &'static str,
        unit_index: usize,
        item_id: String,
    },

    #[error("matchup {team} references unknown augment `{augment_id}`")]
    UnknownMatchupAugment {
        team: &'static str,
        augment_id: String,
    },

    #[error("matchup {team} unit[{unit_index}] `{champion_id}` has invalid star {star} (supported 1..={max_supported_star})")]
    InvalidUnitStar {
        team: &'static str,
        unit_index: usize,
        champion_id: String,
        star: u8,
        max_supported_star: u8,
    },

    #[error("matchup {team} unit[{unit_index}] `{champion_id}` equips {count} items (max {MAX_ITEMS_PER_UNIT})")]
    TooManyItemsOnUnit {
        team: &'static str,
        unit_index: usize,
        champion_id: String,
        count: usize,
    },

    #[error("matchup {team} unit[{unit_index}] `{champion_id}` equips duplicate unique item `{item_id}`")]
    DuplicateUniqueItem {
        team: &'static str,
        unit_index: usize,
        champion_id: String,
        item_id: String,
    },

    #[error("matchup {team} unit[{unit_index}] placement ({row}, {col}) is out of bounds (local={is_player_local_coords})")]
    TileOutOfBounds {
        team: &'static str,
        unit_index: usize,
        row: u8,
        col: u8,
        is_player_local_coords: bool,
    },

    #[error("matchup {team} has duplicate unit placement at ({row}, {col})")]
    DuplicateTilePlacement {
        team: &'static str,
        row: u8,
        col: u8,
    },

    #[error("matchup has cross-team tile collision at global board coordinate ({global_row}, {global_col})")]
    CrossTeamTileCollision { global_row: u8, global_col: u8 },

    #[error("matchup sim_config_overrides has invalid field `{field}`: {reason}")]
    InvalidSimConfigOverride { field: String, reason: String },
}

/// Per-category and overall fidelity counts across a season data pack.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelityReport {
    pub champions: FidelitySummary,
    pub items: FidelitySummary,
    pub traits: FidelitySummary,
    pub augments: FidelitySummary,
    pub overall: FidelitySummary,
}

/// Summary audit report returned when `validate_datapack` succeeds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataPackAuditReport {
    pub set_id: String,
    pub patch: String,
    pub champion_count: usize,
    pub item_count: usize,
    pub trait_count: usize,
    pub augment_count: usize,
    pub has_macro_rules: bool,
    pub fidelity: FidelityReport,
}

/// Complete in-memory season/patch data pack loaded from a directory (e.g. `data/s19_19.1b/`).
#[derive(Clone, Debug, PartialEq)]
pub struct SeasonDataPack {
    pub manifest: Manifest,
    pub champions: Vec<ChampionDef>,
    pub items: Vec<ItemDef>,
    pub traits_and_augments: TraitsAndAugmentsFile,
    pub macro_rules: Option<MacroRules>,
}

fn read_json_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, LoadError> {
    let raw = fs::read_to_string(path).map_err(|source| LoadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| LoadError::Json {
        path: path.to_path_buf(),
        source,
    })
}

impl SeasonDataPack {
    /// Loads `manifest.json`, `champions.json`, `items.json`, `traits_and_augments.json`,
    /// and optional `macro_rules.json` (loaded when present) from `dir`.
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, LoadError> {
        let dir = dir.as_ref();
        let manifest: Manifest = read_json_file(&dir.join("manifest.json"))?;
        let champions: Vec<ChampionDef> = read_json_file(&dir.join("champions.json"))?;
        let items: Vec<ItemDef> = read_json_file(&dir.join("items.json"))?;
        let traits_and_augments: TraitsAndAugmentsFile =
            read_json_file(&dir.join("traits_and_augments.json"))?;

        let macro_path = dir.join("macro_rules.json");
        let macro_rules = if macro_path.exists() {
            Some(read_json_file(&macro_path)?)
        } else {
            None
        };

        Ok(Self {
            manifest,
            champions,
            items,
            traits_and_augments,
            macro_rules,
        })
    }

    /// Finds a champion definition by exact ID.
    pub fn champion_by_id(&self, id: &str) -> Option<&ChampionDef> {
        self.champions.iter().find(|c| c.id == id)
    }

    /// Finds an item definition by exact ID.
    pub fn item_by_id(&self, id: &str) -> Option<&ItemDef> {
        self.items.iter().find(|i| i.id == id)
    }

    /// Finds a trait definition by exact ID.
    pub fn trait_by_id(&self, id: &str) -> Option<&TraitDef> {
        self.traits_and_augments.traits.iter().find(|t| t.id == id)
    }

    /// Finds an augment definition by exact ID.
    pub fn augment_by_id(&self, id: &str) -> Option<&AugmentDef> {
        self.traits_and_augments
            .augments
            .iter()
            .find(|a| a.id == id)
    }
}

impl MatchupFile {
    /// Loads a `MatchupFile` from a JSON file path.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        read_json_file(path.as_ref())
    }
}

impl UnitPlacement {
    /// Resolves `(row, col)` to global `8x7` board coordinates `(global_row, global_col)`.
    ///
    /// Returns `None` if `(row, col)` is out of bounds for the placement's coordinate mode.
    /// In player-local mode (`is_player_local_coords == true`), `row in 0..4` (`0` = frontline)
    /// maps Blue to `(4 + row, col)` and mirrors Red to `(3 - row, 6 - col)`.
    pub fn resolve_global_tile(&self, is_blue: bool) -> Option<(u8, u8)> {
        if self.is_player_local_coords {
            if self.row >= PLAYER_LOCAL_ROWS || self.col >= EXPECTED_BOARD_COLS {
                return None;
            }
            if is_blue {
                Some((4 + self.row, self.col))
            } else {
                Some((3 - self.row, (EXPECTED_BOARD_COLS - 1) - self.col))
            }
        } else {
            if self.row >= EXPECTED_BOARD_ROWS || self.col >= EXPECTED_BOARD_COLS {
                return None;
            }
            Some((self.row, self.col))
        }
    }
}

/// Validates all structural, referential, and numerical contracts of a `SeasonDataPack`
/// and computes a `FidelityReport` when valid.
pub fn validate_datapack(
    pack: &SeasonDataPack,
) -> Result<DataPackAuditReport, Vec<ValidationError>> {
    let mut errors = Vec::new();

    validate_manifest(&pack.manifest, &mut errors);

    // Build entity tables and check empty / duplicate IDs.
    let mut trait_ids: HashSet<&str> = HashSet::new();
    for tr in &pack.traits_and_augments.traits {
        if tr.id.trim().is_empty() {
            errors.push(ValidationError::EmptyId {
                entity_kind: "trait",
            });
        } else if !trait_ids.insert(tr.id.as_str()) {
            errors.push(ValidationError::DuplicateId {
                entity_kind: "trait",
                id: tr.id.clone(),
            });
        }
    }

    let mut augment_ids: HashSet<&str> = HashSet::new();
    for aug in &pack.traits_and_augments.augments {
        if aug.id.trim().is_empty() {
            errors.push(ValidationError::EmptyId {
                entity_kind: "augment",
            });
        } else if !augment_ids.insert(aug.id.as_str()) {
            errors.push(ValidationError::DuplicateId {
                entity_kind: "augment",
                id: aug.id.clone(),
            });
        }
    }

    let mut item_map: HashMap<&str, &ItemDef> = HashMap::new();
    for item in &pack.items {
        if item.id.trim().is_empty() {
            errors.push(ValidationError::EmptyId {
                entity_kind: "item",
            });
        } else if item_map.insert(item.id.as_str(), item).is_some() {
            errors.push(ValidationError::DuplicateId {
                entity_kind: "item",
                id: item.id.clone(),
            });
        }
    }

    let mut champion_ids: HashSet<&str> = HashSet::new();
    for champ in &pack.champions {
        if champ.id.trim().is_empty() {
            errors.push(ValidationError::EmptyId {
                entity_kind: "champion",
            });
        } else if !champion_ids.insert(champ.id.as_str()) {
            errors.push(ValidationError::DuplicateId {
                entity_kind: "champion",
                id: champ.id.clone(),
            });
        }
    }

    // Validate traits & augments.
    let mut fidelity = FidelityReport::default();

    for tr in &pack.traits_and_augments.traits {
        fidelity.traits.record(tr.fidelity);
        validate_trait(tr, &mut errors);
    }

    for aug in &pack.traits_and_augments.augments {
        fidelity.augments.record(aug.fidelity);
        validate_augment(aug, &mut errors);
    }

    // Validate items.
    for item in &pack.items {
        fidelity.items.record(item.fidelity);
        validate_item(item, &item_map, &trait_ids, &mut errors);
    }

    // Validate champions.
    for champ in &pack.champions {
        fidelity.champions.record(champ.fidelity);
        validate_champion(champ, &trait_ids, &mut errors);
    }

    // Validate macro rules if present.
    if let Some(macro_rules) = &pack.macro_rules {
        validate_macro_rules(macro_rules, &champion_ids, &mut errors);
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    fidelity.overall.merge(&fidelity.champions);
    fidelity.overall.merge(&fidelity.items);
    fidelity.overall.merge(&fidelity.traits);
    fidelity.overall.merge(&fidelity.augments);

    Ok(DataPackAuditReport {
        set_id: pack.manifest.set_id.clone(),
        patch: pack.manifest.patch.clone(),
        champion_count: pack.champions.len(),
        item_count: pack.items.len(),
        trait_count: pack.traits_and_augments.traits.len(),
        augment_count: pack.traits_and_augments.augments.len(),
        has_macro_rules: pack.macro_rules.is_some(),
        fidelity,
    })
}

/// Validates a `MatchupFile` against a `SeasonDataPack` (entity references, star levels,
/// tile bounds, duplicate placements, item count limits, unique item constraint, and config overrides).
pub fn validate_matchup(
    pack: &SeasonDataPack,
    matchup: &MatchupFile,
) -> Result<(), Vec<ValidationError>> {
    let mut errors = Vec::new();

    if let Some(overrides) = &matchup.sim_config_overrides {
        if let Some(dt) = overrides.dt {
            if !dt.is_finite() || dt <= 0.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "dt".into(),
                    reason: "must be finite and > 0".into(),
                });
            }
        }
        if let Some(start) = overrides.overtime_start_sec {
            if !start.is_finite() || start <= 0.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "overtime_start_sec".into(),
                    reason: "must be finite and > 0".into(),
                });
            }
        }
        if let Some(timeout) = overrides.hard_timeout_sec {
            if !timeout.is_finite() || timeout <= 0.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "hard_timeout_sec".into(),
                    reason: "must be finite and > 0".into(),
                });
            }
        }
        if let Some(p) = overrides.hitbox_tile_switch_progress {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "hitbox_tile_switch_progress".into(),
                    reason: "must be within [0.0, 1.0]".into(),
                });
            }
        }
        if let Some(depth) = overrides.max_causal_depth {
            if depth == 0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "max_causal_depth".into(),
                    reason: "must be > 0".into(),
                });
            }
        }
        if let Some(events) = overrides.max_events_per_tick {
            if events == 0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "max_events_per_tick".into(),
                    reason: "must be > 0".into(),
                });
            }
        }
        if let Some(mv) = overrides.base_move_sec_per_hex {
            if !mv.is_finite() || mv <= 0.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "base_move_sec_per_hex".into(),
                    reason: "must be finite and > 0".into(),
                });
            }
        }
        if let Some(cm) = overrides.base_crit_mult {
            if !cm.is_finite() || cm < 1.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "base_crit_mult".into(),
                    reason: "must be finite and >= 1.0".into(),
                });
            }
        }
        if let Some(cap) = overrides.default_as_cap {
            if !cap.is_finite() || cap <= 0.0 {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "default_as_cap".into(),
                    reason: "must be finite and > 0".into(),
                });
            }
        }
        if let Some(gw) = overrides.grievous_wounds_ratio {
            if !gw.is_finite() || !(0.0..=1.0).contains(&gw) {
                errors.push(ValidationError::InvalidSimConfigOverride {
                    field: "grievous_wounds_ratio".into(),
                    reason: "must be within [0.0, 1.0]".into(),
                });
            }
        }
        for (name, val) in [
            ("tank_pre_mit_mana", overrides.tank_pre_mit_mana),
            ("tank_post_mit_mana", overrides.tank_post_mit_mana),
            ("non_tank_pre_mit_mana", overrides.non_tank_pre_mit_mana),
            ("non_tank_post_mit_mana", overrides.non_tank_post_mit_mana),
            ("global_mana_gain_mult", overrides.global_mana_gain_mult),
            ("global_damage_mult", overrides.global_damage_mult),
            ("global_spell_damage_mult", overrides.global_spell_damage_mult),
            ("global_shield_mult", overrides.global_shield_mult),
            ("global_heal_mult", overrides.global_heal_mult),
            ("min_spell_cast_lock_sec", overrides.min_spell_cast_lock_sec),
            ("latent_team_power_sigma", overrides.latent_team_power_sigma),
            ("latent_unit_power_sigma", overrides.latent_unit_power_sigma),
        ] {
            if let Some(v) = val {
                if !v.is_finite() || v < 0.0 {
                    errors.push(ValidationError::InvalidSimConfigOverride {
                        field: name.into(),
                        reason: "must be finite and >= 0".into(),
                    });
                }
            }
        }
    }

    let champ_map: HashMap<&str, &ChampionDef> = pack
        .champions
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();
    let item_map: HashMap<&str, &ItemDef> = pack.items.iter().map(|i| (i.id.as_str(), i)).collect();
    let augment_ids: HashSet<&str> = pack
        .traits_and_augments
        .augments
        .iter()
        .map(|a| a.id.as_str())
        .collect();

    let mut blue_tiles: HashSet<(u8, u8)> = HashSet::new();
    let mut red_tiles: HashSet<(u8, u8)> = HashSet::new();

    validate_team(
        "blue",
        true,
        &matchup.blue,
        &champ_map,
        &item_map,
        &augment_ids,
        &mut blue_tiles,
        &mut errors,
    );
    validate_team(
        "red",
        false,
        &matchup.red,
        &champ_map,
        &item_map,
        &augment_ids,
        &mut red_tiles,
        &mut errors,
    );

    for &(gr, gc) in &blue_tiles {
        if red_tiles.contains(&(gr, gc)) {
            errors.push(ValidationError::CrossTeamTileCollision {
                global_row: gr,
                global_col: gc,
            });
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_team(
    team_name: &'static str,
    is_blue: bool,
    team: &TeamSetup,
    champ_map: &HashMap<&str, &ChampionDef>,
    item_map: &HashMap<&str, &ItemDef>,
    augment_ids: &HashSet<&str>,
    occupied_global_tiles: &mut HashSet<(u8, u8)>,
    errors: &mut Vec<ValidationError>,
) {
    for aug_id in &team.augments {
        if !augment_ids.contains(aug_id.as_str()) {
            errors.push(ValidationError::UnknownMatchupAugment {
                team: team_name,
                augment_id: aug_id.clone(),
            });
        }
    }

    for (unit_index, unit) in team.units.iter().enumerate() {
        match champ_map.get(unit.champion_id.as_str()) {
            None => {
                errors.push(ValidationError::UnknownMatchupChampion {
                    team: team_name,
                    unit_index,
                    champion_id: unit.champion_id.clone(),
                });
            }
            Some(champ) => {
                let max_star = champ.stats.hp.len().min(champ.stats.ad.len()) as u8;
                if unit.star < 1 || unit.star > max_star {
                    errors.push(ValidationError::InvalidUnitStar {
                        team: team_name,
                        unit_index,
                        champion_id: unit.champion_id.clone(),
                        star: unit.star,
                        max_supported_star: max_star,
                    });
                }
            }
        }

        if unit.items.len() > MAX_ITEMS_PER_UNIT {
            errors.push(ValidationError::TooManyItemsOnUnit {
                team: team_name,
                unit_index,
                champion_id: unit.champion_id.clone(),
                count: unit.items.len(),
            });
        }

        let mut seen_unique_items: HashSet<&str> = HashSet::new();
        for item_id in &unit.items {
            match item_map.get(item_id.as_str()) {
                None => {
                    errors.push(ValidationError::UnknownMatchupItem {
                        team: team_name,
                        unit_index,
                        item_id: item_id.clone(),
                    });
                }
                Some(item_def) => {
                    if item_def.unique && !seen_unique_items.insert(item_def.id.as_str()) {
                        errors.push(ValidationError::DuplicateUniqueItem {
                            team: team_name,
                            unit_index,
                            champion_id: unit.champion_id.clone(),
                            item_id: item_id.clone(),
                        });
                    }
                }
            }
        }

        match unit.resolve_global_tile(is_blue) {
            None => {
                errors.push(ValidationError::TileOutOfBounds {
                    team: team_name,
                    unit_index,
                    row: unit.row,
                    col: unit.col,
                    is_player_local_coords: unit.is_player_local_coords,
                });
            }
            Some(global_tile) => {
                if !occupied_global_tiles.insert(global_tile) {
                    errors.push(ValidationError::DuplicateTilePlacement {
                        team: team_name,
                        row: unit.row,
                        col: unit.col,
                    });
                }
            }
        }
    }
}

fn validate_manifest(manifest: &Manifest, errors: &mut Vec<ValidationError>) {
    if manifest.board.rows != EXPECTED_BOARD_ROWS || manifest.board.cols != EXPECTED_BOARD_COLS {
        errors.push(ValidationError::InvalidBoardDimensions {
            rows: manifest.board.rows,
            cols: manifest.board.cols,
        });
    }
    if !manifest.board.base_move_sec_per_hex.is_finite()
        || manifest.board.base_move_sec_per_hex <= 0.0
    {
        errors.push(ValidationError::InvalidManifestField {
            field: "board.base_move_sec_per_hex".into(),
            reason: "must be finite and > 0".into(),
        });
    }

    let ot = &manifest.overtime;
    if !ot.start_sec.is_finite() || ot.start_sec <= 0.0 {
        errors.push(ValidationError::InvalidManifestField {
            field: "overtime.start_sec".into(),
            reason: "must be finite and > 0".into(),
        });
    }
    if !ot.hard_draw_sec.is_finite() || ot.hard_draw_sec < ot.start_sec {
        errors.push(ValidationError::InvalidManifestField {
            field: "overtime.hard_draw_sec".into(),
            reason: "must be finite and >= overtime.start_sec".into(),
        });
    }
    if !ot.cut_cap.is_finite() || !(0.0..=1.0).contains(&ot.cut_cap) {
        errors.push(ValidationError::InvalidManifestField {
            field: "overtime.cut_cap".into(),
            reason: "must be within [0.0, 1.0]".into(),
        });
    }
    for (name, val) in [
        ("overtime.per_sec_dmg_amp", ot.per_sec_dmg_amp),
        ("overtime.per_sec_as_pct", ot.per_sec_as_pct),
        (
            "overtime.per_sec_heal_shield_cut",
            ot.per_sec_heal_shield_cut,
        ),
        ("overtime.per_sec_cc_cut", ot.per_sec_cc_cut),
        ("overtime.move_speed_bonus", ot.move_speed_bonus),
    ] {
        if !val.is_finite() || val < 0.0 {
            errors.push(ValidationError::InvalidManifestField {
                field: name.into(),
                reason: "must be finite and >= 0".into(),
            });
        }
    }

    for role in RoleKey::ALL {
        match manifest.roles.get(&role) {
            None => errors.push(ValidationError::MissingRoleConfig { role }),
            Some(cfg) => {
                if let Some(dr) = cfg.non_target_damage_reduction {
                    if !dr.is_finite() || !(0.0..=1.0).contains(&dr) {
                        errors.push(ValidationError::InvalidManifestField {
                            field: format!("roles.{role:?}.non_target_damage_reduction"),
                            reason: "must be within [0.0, 1.0]".into(),
                        });
                    }
                }
                for m in &cfg.combat_start_buffs {
                    if !m.value.is_finite() {
                        errors.push(ValidationError::InvalidManifestField {
                            field: format!("roles.{role:?}.combat_start_buffs"),
                            reason: "stat modifier value must be finite".into(),
                        });
                    }
                }
            }
        }
    }
}

fn validate_modifiers(owner_id: &str, modifiers: &[StatModifierDef], errors: &mut Vec<ValidationError>) {
    for (idx, m) in modifiers.iter().enumerate() {
        if !m.value.is_finite() {
            errors.push(ValidationError::InvalidNumericField {
                entity_id: owner_id.to_string(),
                field: format!("modifiers[{idx}].value"),
                reason: "must be finite".into(),
            });
        }
    }
}

fn validate_stacking_policy(owner_id: &str, policy: StackingPolicyDef, errors: &mut Vec<ValidationError>) {
    match policy {
        StackingPolicyDef::StackCount { max: 0, .. } => {
            errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "StackCount.max must be >= 1".into(),
            });
        }
        StackingPolicyDef::DynamicAura {
            predicate:
                crate::item::DynamicAuraPredicateDef::HpBelowRatio { ratio }
                | crate::item::DynamicAuraPredicateDef::HpAboveRatio { ratio },
        } if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) => {
            errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "DynamicAura HP ratio predicate must be in [0.0, 1.0]".into(),
            });
        }
        _ => {}
    }
}

fn validate_interceptor(
    owner_id: &str,
    interceptor: &InterceptorDefSchema,
    errors: &mut Vec<ValidationError>,
) {
    match interceptor {
        InterceptorDefSchema::DeathsDefiance {
            ratio,
            bleed_duration_sec,
        } => {
            if !ratio.is_finite() || *ratio <= 0.0 || *ratio > 1.0 {
                errors.push(ValidationError::InvalidInterceptor {
                    owner_id: owner_id.to_string(),
                    reason: "DeathsDefiance.ratio must be in (0.0, 1.0]".into(),
                });
            }
            if !bleed_duration_sec.is_finite() || *bleed_duration_sec <= 0.0 {
                errors.push(ValidationError::InvalidInterceptor {
                    owner_id: owner_id.to_string(),
                    reason: "DeathsDefiance.bleed_duration_sec must be > 0".into(),
                });
            }
        }
        InterceptorDefSchema::DamageRedirect { ratio, .. } => {
            if !ratio.is_finite() || *ratio <= 0.0 || *ratio > 1.0 {
                errors.push(ValidationError::InvalidInterceptor {
                    owner_id: owner_id.to_string(),
                    reason: "DamageRedirect.ratio must be in (0.0, 1.0]".into(),
                });
            }
        }
    }
}

fn validate_trigger(
    owner_id: &str,
    trigger: &TriggerDefSchema,
    spell: Option<&SpellDef>,
    errors: &mut Vec<ValidationError>,
) {
    if trigger.actions.is_empty() {
        errors.push(ValidationError::InvalidTrigger {
            owner_id: owner_id.to_string(),
            reason: "trigger must specify at least one action".into(),
        });
    }
    if let Some(icd) = trigger.icd {
        if !icd.duration_sec.is_finite() || icd.duration_sec <= 0.0 {
            errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "trigger icd.duration_sec must be finite and > 0".into(),
            });
        }
    }
    if let TriggerEventDef::OnHpBelowRatio { ratio } = trigger.event {
        if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
            errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "OnHpBelowRatio.ratio must be in (0.0, 1.0]".into(),
            });
        }
    }
    if let TriggerEventDef::OnPeriodic { interval_sec } = trigger.event {
        if !interval_sec.is_finite() || interval_sec <= 0.0 {
            errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "OnPeriodic.interval_sec must be finite and > 0".into(),
            });
        }
    }

    for action in &trigger.actions {
        match action {
            TriggerActionDef::ApplyBuff {
                policy,
                kind,
                duration_sec,
                ..
            } => {
                if !duration_sec.is_finite() || *duration_sec < 0.0 {
                    errors.push(ValidationError::InvalidTrigger {
                        owner_id: owner_id.to_string(),
                        reason: "ApplyBuff.duration_sec must be finite and >= 0".into(),
                    });
                }
                validate_stacking_policy(owner_id, *policy, errors);
                validate_trigger_buff_kind(owner_id, kind, spell, errors);
            }
            TriggerActionDef::ApplyShield { duration_sec, .. } => {
                if !duration_sec.is_finite() || *duration_sec <= 0.0 {
                    errors.push(ValidationError::InvalidTrigger {
                        owner_id: owner_id.to_string(),
                        reason: "ApplyShield.duration_sec must be finite and > 0".into(),
                    });
                }
            }
            TriggerActionDef::DealDamage {
                base,
                ad_ratio,
                ap_ratio,
                max_hp_ratio,
                execute_threshold,
                ..
            } => {
                for (fname, vref) in [
                    ("base", base),
                    ("ad_ratio", ad_ratio),
                    ("ap_ratio", ap_ratio),
                    ("max_hp_ratio", max_hp_ratio),
                ] {
                    validate_trigger_value_ref(owner_id, fname, vref, spell, errors);
                }
                if let Some(thresh) = execute_threshold {
                    if !thresh.is_finite() || *thresh <= 0.0 || *thresh >= 1.0 {
                        errors.push(ValidationError::InvalidTrigger {
                            owner_id: owner_id.to_string(),
                            reason: "DealDamage.execute_threshold must be in (0.0, 1.0)".into(),
                        });
                    }
                }
            }
            TriggerActionDef::GrantPreShieldInterceptor { interceptor } => {
                validate_interceptor(owner_id, interceptor, errors);
            }
            TriggerActionDef::SpawnSummon {
                champion_id, count, ..
            } => {
                if champion_id.trim().is_empty() || *count == 0 {
                    errors.push(ValidationError::InvalidTrigger {
                        owner_id: owner_id.to_string(),
                        reason: "SpawnSummon requires non-empty champion_id and count >= 1".into(),
                    });
                }
            }
            _ => {}
        }
    }
}

fn validate_trigger_value_ref(
    owner_id: &str,
    field: &str,
    val: &ValueRef,
    spell: Option<&SpellDef>,
    errors: &mut Vec<ValidationError>,
) {
    match val {
        ValueRef::Literal(v) if v.is_finite() => {}
        ValueRef::Literal(_) => errors.push(ValidationError::InvalidTrigger {
            owner_id: owner_id.to_string(),
            reason: format!("trigger `{field}` must be finite"),
        }),
        ValueRef::Var { var } => match spell {
            Some(sp) => {
                if !sp.vars.contains_key(var) {
                    errors.push(ValidationError::MissingSpellVar {
                        champion_id: owner_id.to_string(),
                        var_name: var.clone(),
                        context: format!("passive.{field}"),
                    });
                }
            }
            None => errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: format!("trigger `{field}` cannot reference spell var `{var}`"),
            }),
        },
    }
}

fn validate_trigger_buff_kind(
    owner_id: &str,
    kind: &BuffKindDef,
    spell: Option<&SpellDef>,
    errors: &mut Vec<ValidationError>,
) {
    match kind {
        BuffKindDef::Stat { value, .. } => {
            validate_trigger_value_ref(owner_id, "BuffKind::Stat.value", value, spell, errors);
        }
        BuffKindDef::Shield { amount } => match amount {
            ValueRef::Literal(v) if v.is_finite() && *v > 0.0 => {}
            ValueRef::Literal(_) => errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "BuffKind::Shield amount must be finite and > 0".into(),
            }),
            ValueRef::Var { .. } => {
                validate_trigger_value_ref(owner_id, "BuffKind::Shield.amount", amount, spell, errors);
            }
        },
        BuffKindDef::Burn { dps_pct_max_hp } => match dps_pct_max_hp {
            ValueRef::Literal(v) if v.is_finite() && *v > 0.0 => {}
            ValueRef::Literal(_) => errors.push(ValidationError::InvalidTrigger {
                owner_id: owner_id.to_string(),
                reason: "BuffKind::Burn dps_pct_max_hp must be finite and > 0".into(),
            }),
            ValueRef::Var { .. } => {
                validate_trigger_value_ref(
                    owner_id,
                    "BuffKind::Burn.dps_pct_max_hp",
                    dps_pct_max_hp,
                    spell,
                    errors,
                );
            }
        },
        BuffKindDef::GrievousWounds { ratio } => {
            if !ratio.is_finite() || !(0.0..=1.0).contains(ratio) {
                errors.push(ValidationError::InvalidTrigger {
                    owner_id: owner_id.to_string(),
                    reason: "BuffKind::GrievousWounds ratio must be in [0.0, 1.0]".into(),
                });
            }
        }
        BuffKindDef::ManaReave { pct } => {
            if !pct.is_finite() || *pct < 0.0 || *pct > 5.0 {
                errors.push(ValidationError::InvalidTrigger {
                    owner_id: owner_id.to_string(),
                    reason: "BuffKind::ManaReave pct must be in [0.0, 5.0]".into(),
                });
            }
        }
        BuffKindDef::CrowdControl
        | BuffKindDef::Taunt
        | BuffKindDef::Disarm
        | BuffKindDef::Blind
        | BuffKindDef::Untargetable { .. } => {}
    }
}

fn validate_trait(tr: &TraitDef, errors: &mut Vec<ValidationError>) {
    let mut prev_min: Option<u8> = None;
    for bp in &tr.breakpoints {
        if bp.min_units == 0 {
            errors.push(ValidationError::InvalidTraitBreakpoints {
                trait_id: tr.id.clone(),
                reason: "breakpoint min_units must be >= 1".into(),
            });
        }
        if let Some(prev) = prev_min {
            if bp.min_units <= prev {
                errors.push(ValidationError::InvalidTraitBreakpoints {
                    trait_id: tr.id.clone(),
                    reason: format!(
                        "breakpoints must have strictly increasing min_units ({} follows {})",
                        bp.min_units, prev
                    ),
                });
            }
        }
        prev_min = Some(bp.min_units);
        if !bp.holder_multiplier.is_finite() || bp.holder_multiplier <= 0.0 {
            errors.push(ValidationError::InvalidTraitBreakpoints {
                trait_id: tr.id.clone(),
                reason: "holder_multiplier must be finite and > 0".into(),
            });
        }
        validate_modifiers(&tr.id, &bp.modifiers, errors);
        for trigger in &bp.triggers {
            validate_trigger(&tr.id, trigger, None, errors);
        }
    }
}

fn validate_augment(aug: &AugmentDef, errors: &mut Vec<ValidationError>) {
    validate_modifiers(&aug.id, &aug.modifiers, errors);
    for trigger in &aug.triggers {
        validate_trigger(&aug.id, trigger, None, errors);
    }
}

fn validate_item(
    item: &ItemDef,
    item_map: &HashMap<&str, &ItemDef>,
    trait_ids: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    if let Some([comp_a, comp_b]) = &item.recipe {
        for comp_id in [comp_a, comp_b] {
            match item_map.get(comp_id.as_str()) {
                None => {
                    errors.push(ValidationError::UnknownItemComponent {
                        item_id: item.id.clone(),
                        component_id: comp_id.clone(),
                    });
                }
                Some(comp_def) => {
                    if comp_def.category != ItemCategory::Component {
                        errors.push(ValidationError::RecipeIngredientNotComponent {
                            item_id: item.id.clone(),
                            component_id: comp_id.clone(),
                            actual_category: comp_def.category,
                        });
                    }
                }
            }
        }
    }

    if let Some(tid) = &item.grants_trait {
        if !trait_ids.contains(tid.as_str()) {
            errors.push(ValidationError::UnknownTraitReference {
                source_kind: "item",
                source_id: item.id.clone(),
                trait_id: tid.clone(),
            });
        }
    }

    validate_modifiers(&item.id, &item.modifiers, errors);
    for trigger in &item.triggers {
        validate_trigger(&item.id, trigger, None, errors);
    }
    for interceptor in &item.interceptors {
        validate_interceptor(&item.id, interceptor, errors);
    }
}

fn validate_positive_star_array(
    entity_id: &str,
    field: &str,
    values: &[f32],
    errors: &mut Vec<ValidationError>,
) {
    if !(3..=4).contains(&values.len()) {
        errors.push(ValidationError::InvalidStarArray {
            entity_id: entity_id.to_string(),
            field: field.to_string(),
            len: values.len(),
            reason: "expected star array length 3..=4".into(),
        });
    }
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        errors.push(ValidationError::InvalidStarArray {
            entity_id: entity_id.to_string(),
            field: field.to_string(),
            len: values.len(),
            reason: "all star values must be finite and > 0".into(),
        });
    }
}

fn validate_non_negative_star_array(
    entity_id: &str,
    field: &str,
    values: &[f32],
    errors: &mut Vec<ValidationError>,
) {
    if !(3..=4).contains(&values.len()) {
        errors.push(ValidationError::InvalidStarArray {
            entity_id: entity_id.to_string(),
            field: field.to_string(),
            len: values.len(),
            reason: "expected star array length 3..=4".into(),
        });
    }
    if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
        errors.push(ValidationError::InvalidStarArray {
            entity_id: entity_id.to_string(),
            field: field.to_string(),
            len: values.len(),
            reason: "all star values must be finite and >= 0".into(),
        });
    }
}

fn validate_champion(
    champ: &ChampionDef,
    trait_ids: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    validate_positive_star_array(&champ.id, "stats.hp", &champ.stats.hp, errors);
    validate_non_negative_star_array(&champ.id, "stats.ad", &champ.stats.ad, errors);

    if !champ.stats.attack_speed.is_finite() || champ.stats.attack_speed <= 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.attack_speed".into(),
            reason: "must be finite and > 0".into(),
        });
    }
    if !champ.stats.attack_windup_ratio.is_finite()
        || champ.stats.attack_windup_ratio <= 0.0
        || champ.stats.attack_windup_ratio >= 1.0
    {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.attack_windup_ratio".into(),
            reason: "must be strictly within (0.0, 1.0)".into(),
        });
    }
    if !champ.stats.base_ap.is_finite() || champ.stats.base_ap < 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.base_ap".into(),
            reason: "must be finite and >= 0".into(),
        });
    }
    if !champ.stats.armor.is_finite() || !champ.stats.mr.is_finite() {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.armor/mr".into(),
            reason: "must be finite".into(),
        });
    }
    if !champ.stats.crit_rate.is_finite() || champ.stats.crit_rate < 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.crit_rate".into(),
            reason: "must be finite and >= 0".into(),
        });
    }
    if !champ.stats.start_mana.is_finite() || champ.stats.start_mana < 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.start_mana".into(),
            reason: "must be finite and >= 0".into(),
        });
    }
    if !champ.stats.max_mana.is_finite() || champ.stats.max_mana < 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.max_mana".into(),
            reason: "must be finite and >= 0".into(),
        });
    } else if champ.stats.max_mana > 0.0 && champ.stats.start_mana > champ.stats.max_mana {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champ.id.clone(),
            field: "stats.start_mana".into(),
            reason: "start_mana cannot exceed max_mana".into(),
        });
    }
    if let Some(spd) = champ.stats.aa_projectile_speed_hex {
        if !spd.is_finite() || spd <= 0.0 {
            errors.push(ValidationError::InvalidNumericField {
                entity_id: champ.id.clone(),
                field: "stats.aa_projectile_speed_hex".into(),
                reason: "must be finite and > 0".into(),
            });
        }
    }

    for tid in &champ.traits {
        if !trait_ids.contains(tid.as_str()) {
            errors.push(ValidationError::UnknownTraitReference {
                source_kind: "champion",
                source_id: champ.id.clone(),
                trait_id: tid.clone(),
            });
        }
    }

    validate_spell(&champ.id, &champ.spell, errors);
    validate_modifiers(&champ.id, &champ.innate_modifiers, errors);
    for trigger in &champ.passives {
        validate_trigger(&champ.id, trigger, Some(&champ.spell), errors);
    }
}

fn validate_spell(champion_id: &str, spell: &SpellDef, errors: &mut Vec<ValidationError>) {
    if !spell.mana_lock_sec.is_finite() || spell.mana_lock_sec < 0.0 {
        errors.push(ValidationError::InvalidNumericField {
            entity_id: champion_id.to_string(),
            field: "spell.mana_lock_sec".into(),
            reason: "must be finite and >= 0".into(),
        });
    }

    for (var_name, values) in &spell.vars {
        if !(3..=4).contains(&values.len()) {
            errors.push(ValidationError::InvalidSpellVarArray {
                champion_id: champion_id.to_string(),
                var_name: var_name.clone(),
                len: values.len(),
                reason: "expected length 3..=4".into(),
            });
        } else if values.iter().any(|v| !v.is_finite()) {
            errors.push(ValidationError::InvalidSpellVarArray {
                champion_id: champion_id.to_string(),
                var_name: var_name.clone(),
                len: values.len(),
                reason: "all entries must be finite".into(),
            });
        }
    }

    validate_spell_steps(champion_id, spell, &spell.steps, "spell.steps", errors);
}

fn check_spell_var_ref(
    champion_id: &str,
    spell: &SpellDef,
    var_name: &str,
    context: &str,
    errors: &mut Vec<ValidationError>,
) {
    if !spell.vars.contains_key(var_name) {
        errors.push(ValidationError::MissingSpellVar {
            champion_id: champion_id.to_string(),
            var_name: var_name.to_string(),
            context: context.to_string(),
        });
    }
}

fn check_value_ref(
    champion_id: &str,
    spell: &SpellDef,
    val: &ValueRef,
    context: &str,
    errors: &mut Vec<ValidationError>,
) {
    match val {
        ValueRef::Var { var } => check_spell_var_ref(champion_id, spell, var, context, errors),
        ValueRef::Literal(v) => {
            if !v.is_finite() {
                errors.push(ValidationError::InvalidSpellStep {
                    champion_id: champion_id.to_string(),
                    context: context.to_string(),
                    reason: "literal value must be finite".into(),
                });
            }
        }
    }
}

fn check_formula(
    champion_id: &str,
    spell: &SpellDef,
    terms: &[FormulaTerm],
    context: &str,
    errors: &mut Vec<ValidationError>,
) {
    for (idx, term) in terms.iter().enumerate() {
        let term_ctx = format!("{context}.formula[{idx}]");
        match (&term.var, term.literal) {
            (Some(var_name), None) => {
                check_spell_var_ref(champion_id, spell, var_name, &term_ctx, errors);
            }
            (None, Some(lit)) => {
                if !lit.is_finite() {
                    errors.push(ValidationError::InvalidFormulaTerm {
                        champion_id: champion_id.to_string(),
                        context: term_ctx,
                        reason: "literal must be finite".into(),
                    });
                }
            }
            (Some(_), Some(_)) => {
                errors.push(ValidationError::InvalidFormulaTerm {
                    champion_id: champion_id.to_string(),
                    context: term_ctx,
                    reason: "cannot set both `var` and `literal`".into(),
                });
            }
            (None, None) => {
                errors.push(ValidationError::InvalidFormulaTerm {
                    champion_id: champion_id.to_string(),
                    context: term_ctx,
                    reason: "must set either `var` or `literal`".into(),
                });
            }
        }
    }
}

fn check_target_selector(
    champion_id: &str,
    selector: TargetSelectorDef,
    errors: &mut Vec<ValidationError>,
) {
    if let TargetSelectorDef::UnitReg(reg) = selector {
        if reg >= MAX_ABILITY_REGISTERS {
            errors.push(ValidationError::InvalidRegisterIndex {
                champion_id: champion_id.to_string(),
                reg_kind: "unit",
                reg,
                max_exclusive: MAX_ABILITY_REGISTERS,
            });
        }
    }
}

fn validate_spell_steps(
    champion_id: &str,
    spell: &SpellDef,
    steps: &[AbilityStepDef],
    prefix: &str,
    errors: &mut Vec<ValidationError>,
) {
    for (idx, step) in steps.iter().enumerate() {
        let ctx = format!("{prefix}[{idx}]");
        match step {
            AbilityStepDef::Wait { duration_sec } => {
                check_value_ref(
                    champion_id,
                    spell,
                    duration_sec,
                    &format!("{ctx}.duration_sec"),
                    errors,
                );
                if let Some(d) = duration_sec.as_literal() {
                    if d < 0.0 {
                        errors.push(ValidationError::InvalidSpellStep {
                            champion_id: champion_id.to_string(),
                            context: ctx,
                            reason: "Wait.duration_sec must be >= 0".into(),
                        });
                    }
                }
            }
            AbilityStepDef::SetNumReg { reg, value } => {
                if *reg >= MAX_ABILITY_REGISTERS {
                    errors.push(ValidationError::InvalidRegisterIndex {
                        champion_id: champion_id.to_string(),
                        reg_kind: "num",
                        reg: *reg,
                        max_exclusive: MAX_ABILITY_REGISTERS,
                    });
                }
                check_value_ref(champion_id, spell, value, &format!("{ctx}.value"), errors);
            }
            AbilityStepDef::SelectTarget {
                selector,
                save_unit_reg,
            } => {
                check_target_selector(champion_id, *selector, errors);
                if *save_unit_reg >= MAX_ABILITY_REGISTERS {
                    errors.push(ValidationError::InvalidRegisterIndex {
                        champion_id: champion_id.to_string(),
                        reg_kind: "unit",
                        reg: *save_unit_reg,
                        max_exclusive: MAX_ABILITY_REGISTERS,
                    });
                }
            }
            AbilityStepDef::DealDamage {
                target,
                formula,
                execute_threshold,
                on_kill_inc_reg,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                check_formula(champion_id, spell, formula, &ctx, errors);
                if let Some(exec) = execute_threshold {
                    check_value_ref(
                        champion_id,
                        spell,
                        exec,
                        &format!("{ctx}.execute_threshold"),
                        errors,
                    );
                    if let Some(t) = exec.as_literal() {
                        if t <= 0.0 || t >= 1.0 {
                            errors.push(ValidationError::InvalidSpellStep {
                                champion_id: champion_id.to_string(),
                                context: ctx.clone(),
                                reason: "execute_threshold must be strictly within (0.0, 1.0)"
                                    .into(),
                            });
                        }
                    }
                }
                if let Some(reg) = on_kill_inc_reg {
                    if *reg >= MAX_ABILITY_REGISTERS {
                        errors.push(ValidationError::InvalidRegisterIndex {
                            champion_id: champion_id.to_string(),
                            reg_kind: "num",
                            reg: *reg,
                            max_exclusive: MAX_ABILITY_REGISTERS,
                        });
                    }
                }
            }
            AbilityStepDef::SpawnProjectile {
                target,
                formula,
                speed_hex_per_sec,
                execute_threshold,
                aoe_radius_hex,
                on_kill_inc_reg,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                check_formula(champion_id, spell, formula, &ctx, errors);
                if !speed_hex_per_sec.is_finite() || *speed_hex_per_sec <= 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "SpawnProjectile.speed_hex_per_sec must be finite and > 0".into(),
                    });
                }
                if let Some(r) = aoe_radius_hex {
                    if !r.is_finite() || *r <= 0.0 {
                        errors.push(ValidationError::InvalidSpellStep {
                            champion_id: champion_id.to_string(),
                            context: ctx.clone(),
                            reason: "SpawnProjectile.aoe_radius_hex must be finite and > 0".into(),
                        });
                    }
                }
                if let Some(exec) = execute_threshold {
                    check_value_ref(
                        champion_id,
                        spell,
                        exec,
                        &format!("{ctx}.execute_threshold"),
                        errors,
                    );
                    if let Some(t) = exec.as_literal() {
                        if t <= 0.0 || t >= 1.0 {
                            errors.push(ValidationError::InvalidSpellStep {
                                champion_id: champion_id.to_string(),
                                context: ctx.clone(),
                                reason: "execute_threshold must be strictly within (0.0, 1.0)"
                                    .into(),
                            });
                        }
                    }
                }
                if let Some(reg) = on_kill_inc_reg {
                    if *reg >= MAX_ABILITY_REGISTERS {
                        errors.push(ValidationError::InvalidRegisterIndex {
                            champion_id: champion_id.to_string(),
                            reg_kind: "num",
                            reg: *reg,
                            max_exclusive: MAX_ABILITY_REGISTERS,
                        });
                    }
                }
            }
            AbilityStepDef::ApplyShield {
                target,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
                formula,
                duration_sec,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                check_value_ref(champion_id, spell, base, &format!("{ctx}.base"), errors);
                check_value_ref(
                    champion_id,
                    spell,
                    max_hp_ratio,
                    &format!("{ctx}.max_hp_ratio"),
                    errors,
                );
                check_value_ref(
                    champion_id,
                    spell,
                    ap_ratio,
                    &format!("{ctx}.ap_ratio"),
                    errors,
                );
                check_value_ref(
                    champion_id,
                    spell,
                    ad_ratio,
                    &format!("{ctx}.ad_ratio"),
                    errors,
                );
                check_formula(champion_id, spell, formula, &ctx, errors);
                check_value_ref(
                    champion_id,
                    spell,
                    duration_sec,
                    &format!("{ctx}.duration_sec"),
                    errors,
                );
                if let Some(d) = duration_sec.as_literal() {
                    if d <= 0.0 {
                        errors.push(ValidationError::InvalidSpellStep {
                            champion_id: champion_id.to_string(),
                            context: ctx,
                            reason: "ApplyShield.duration_sec must be > 0".into(),
                        });
                    }
                }
            }
            AbilityStepDef::ApplyHeal {
                target,
                base,
                max_hp_ratio,
                ap_ratio,
                ad_ratio,
                formula,
            } => {
                check_target_selector(champion_id, *target, errors);
                check_value_ref(champion_id, spell, base, &format!("{ctx}.base"), errors);
                check_value_ref(
                    champion_id,
                    spell,
                    max_hp_ratio,
                    &format!("{ctx}.max_hp_ratio"),
                    errors,
                );
                check_value_ref(
                    champion_id,
                    spell,
                    ap_ratio,
                    &format!("{ctx}.ap_ratio"),
                    errors,
                );
                check_value_ref(
                    champion_id,
                    spell,
                    ad_ratio,
                    &format!("{ctx}.ad_ratio"),
                    errors,
                );
                check_formula(champion_id, spell, formula, &ctx, errors);
            }
            AbilityStepDef::ApplyBuff {
                target,
                policy,
                kind,
                duration_sec,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                validate_stacking_policy(champion_id, *policy, errors);
                check_value_ref(
                    champion_id,
                    spell,
                    duration_sec,
                    &format!("{ctx}.duration_sec"),
                    errors,
                );
                if let Some(d) = duration_sec.as_literal() {
                    if d < 0.0 {
                        errors.push(ValidationError::InvalidSpellStep {
                            champion_id: champion_id.to_string(),
                            context: ctx.clone(),
                            reason: "ApplyBuff.duration_sec must be >= 0".into(),
                        });
                    }
                }
                match kind {
                    BuffKindDef::Stat { value, .. } => check_value_ref(
                        champion_id,
                        spell,
                        value,
                        &format!("{ctx}.kind.value"),
                        errors,
                    ),
                    BuffKindDef::Shield { amount } => check_value_ref(
                        champion_id,
                        spell,
                        amount,
                        &format!("{ctx}.kind.amount"),
                        errors,
                    ),
                    BuffKindDef::Burn { dps_pct_max_hp } => check_value_ref(
                        champion_id,
                        spell,
                        dps_pct_max_hp,
                        &format!("{ctx}.kind.dps_pct_max_hp"),
                        errors,
                    ),
                    BuffKindDef::GrievousWounds { ratio } => {
                        if !ratio.is_finite() || !(0.0..=1.0).contains(ratio) {
                            errors.push(ValidationError::InvalidSpellStep {
                                champion_id: champion_id.to_string(),
                                context: ctx,
                                reason: "GrievousWounds.ratio must be in [0.0, 1.0]".into(),
                            });
                        }
                    }
                    BuffKindDef::ManaReave { pct } => {
                        if !pct.is_finite() || *pct < 0.0 || *pct > 5.0 {
                            errors.push(ValidationError::InvalidSpellStep {
                                champion_id: champion_id.to_string(),
                                context: ctx,
                                reason: "ManaReave.pct must be in [0.0, 5.0]".into(),
                            });
                        }
                    }
                    BuffKindDef::CrowdControl
                    | BuffKindDef::Taunt
                    | BuffKindDef::Disarm
                    | BuffKindDef::Blind
                    | BuffKindDef::Untargetable { .. } => {}
                }
            }
            AbilityStepDef::SpawnZone {
                target,
                radius_hex,
                duration_sec,
                tick_interval_sec,
                formula,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                if !radius_hex.is_finite() || *radius_hex <= 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "SpawnZone.radius_hex must be finite and > 0".into(),
                    });
                }
                if !tick_interval_sec.is_finite() || *tick_interval_sec <= 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "SpawnZone.tick_interval_sec must be finite and > 0".into(),
                    });
                }
                check_value_ref(
                    champion_id,
                    spell,
                    duration_sec,
                    &format!("{ctx}.duration_sec"),
                    errors,
                );
                if let Some(d) = duration_sec.as_literal() {
                    if d <= 0.0 {
                        errors.push(ValidationError::InvalidSpellStep {
                            champion_id: champion_id.to_string(),
                            context: ctx.clone(),
                            reason: "SpawnZone.duration_sec must be > 0".into(),
                        });
                    }
                }
                check_formula(champion_id, spell, formula, &ctx, errors);
            }
            AbilityStepDef::DashBehindTarget {
                target,
                speed_hex_per_sec,
                on_pass_enemy,
            } => {
                check_target_selector(champion_id, *target, errors);
                if !speed_hex_per_sec.is_finite() || *speed_hex_per_sec <= 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "DashBehindTarget.speed_hex_per_sec must be finite and > 0".into(),
                    });
                }
                validate_spell_steps(
                    champion_id,
                    spell,
                    on_pass_enemy,
                    &format!("{ctx}.on_pass_enemy"),
                    errors,
                );
            }
            AbilityStepDef::RepeatSteps {
                times,
                interval_sec,
                body,
            } => {
                if *times == 0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "RepeatSteps.times must be >= 1".into(),
                    });
                }
                if !interval_sec.is_finite() || *interval_sec < 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "RepeatSteps.interval_sec must be finite and >= 0".into(),
                    });
                }
                validate_spell_steps(champion_id, spell, body, &format!("{ctx}.body"), errors);
            }
            AbilityStepDef::GrantManaFromReg {
                target,
                reg,
                multiply_var,
                ..
            } => {
                check_target_selector(champion_id, *target, errors);
                if *reg >= MAX_ABILITY_REGISTERS {
                    errors.push(ValidationError::InvalidRegisterIndex {
                        champion_id: champion_id.to_string(),
                        reg_kind: "num",
                        reg: *reg,
                        max_exclusive: MAX_ABILITY_REGISTERS,
                    });
                }
                check_spell_var_ref(
                    champion_id,
                    spell,
                    multiply_var,
                    &format!("{ctx}.multiply_var"),
                    errors,
                );
            }
            AbilityStepDef::InvokeCombatHook { hook_name, vars } => {
                if hook_name.trim().is_empty() {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "InvokeCombatHook.hook_name cannot be empty".into(),
                    });
                }
                for (k, v) in vars {
                    check_value_ref(
                        champion_id,
                        spell,
                        v,
                        &format!("{ctx}.vars.{k}"),
                        errors,
                    );
                }
            }
            AbilityStepDef::DealDamageMulti {
                anchor,
                max_targets,
                radius_hex,
                falloff_per_target,
                formula,
                execute_threshold,
                on_kill_inc_reg,
                cc_duration_sec,
                heal_pct_of_raw,
                ..
            } => {
                check_target_selector(champion_id, *anchor, errors);
                check_formula(champion_id, spell, formula, &ctx, errors);
                if *max_targets == 0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "DealDamageMulti.max_targets must be >= 1".into(),
                    });
                }
                if !radius_hex.is_finite() || *radius_hex < 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "DealDamageMulti.radius_hex must be finite and >= 0".into(),
                    });
                }
                if !falloff_per_target.is_finite() || *falloff_per_target <= 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "DealDamageMulti.falloff_per_target must be finite and > 0".into(),
                    });
                }
                if !heal_pct_of_raw.is_finite() || *heal_pct_of_raw < 0.0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "DealDamageMulti.heal_pct_of_raw must be finite and >= 0".into(),
                    });
                }
                if let Some(exec) = execute_threshold {
                    check_value_ref(
                        champion_id,
                        spell,
                        exec,
                        &format!("{ctx}.execute_threshold"),
                        errors,
                    );
                }
                if let Some(dur) = cc_duration_sec {
                    check_value_ref(
                        champion_id,
                        spell,
                        dur,
                        &format!("{ctx}.cc_duration_sec"),
                        errors,
                    );
                }
                if let Some(reg) = on_kill_inc_reg {
                    if *reg >= MAX_ABILITY_REGISTERS {
                        errors.push(ValidationError::InvalidRegisterIndex {
                            champion_id: champion_id.to_string(),
                            reg_kind: "num",
                            reg: *reg,
                            max_exclusive: MAX_ABILITY_REGISTERS,
                        });
                    }
                }
            }
            AbilityStepDef::EmpowerAttacks {
                duration_sec,
                bonus_formula,
                ..
            } => {
                check_value_ref(
                    champion_id,
                    spell,
                    duration_sec,
                    &format!("{ctx}.duration_sec"),
                    errors,
                );
                check_formula(champion_id, spell, bonus_formula, &ctx, errors);
            }
            AbilityStepDef::SpawnSummon {
                champion_id: sum_cid,
                count,
                hp_ap_scale,
                ad_ap_scale,
                ..
            } => {
                if sum_cid.trim().is_empty() || *count == 0 {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx.clone(),
                        reason: "SpawnSummon requires non-empty champion_id and count >= 1".into(),
                    });
                }
                if !hp_ap_scale.is_finite() || !ad_ap_scale.is_finite() {
                    errors.push(ValidationError::InvalidSpellStep {
                        champion_id: champion_id.to_string(),
                        context: ctx,
                        reason: "SpawnSummon hp_ap_scale/ad_ap_scale must be finite".into(),
                    });
                }
            }
            AbilityStepDef::KnockbackTarget {
                target, stun_sec, ..
            } => {
                check_target_selector(champion_id, *target, errors);
                check_value_ref(
                    champion_id,
                    spell,
                    stun_sec,
                    &format!("{ctx}.stun_sec"),
                    errors,
                );
            }
        }
    }
}

fn validate_macro_rules(
    rules: &MacroRules,
    champion_ids: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    if rules.pool_sizes.contains(&0) {
        errors.push(ValidationError::InvalidMacroRules {
            field: "pool_sizes".into(),
            reason: "all 5 cost tiers must have pool size > 0".into(),
        });
    }

    for (&level, odds) in &rules.shop_odds {
        let mut sum = 0.0f32;
        let mut bad = false;
        for &p in odds {
            if !p.is_finite() || p < 0.0 {
                bad = true;
            }
            sum += p;
        }
        if bad || !(0.98..=1.02).contains(&sum) {
            errors.push(ValidationError::InvalidMacroRules {
                field: format!("shop_odds[{level}]"),
                reason: format!("probabilities must be non-negative and sum to ~1.0 (got {sum:.4})"),
            });
        }
    }

    for unlock in &rules.unlockable_champions {
        if !champion_ids.contains(unlock.champion_id.as_str()) {
            errors.push(ValidationError::UnknownUnlockableChampion {
                champion_id: unlock.champion_id.clone(),
            });
        }
        if unlock.target_count == 0 {
            errors.push(ValidationError::InvalidMacroRules {
                field: format!("unlockable_champions[{}].target_count", unlock.champion_id),
                reason: "target_count must be > 0".into(),
            });
        }
    }
}
