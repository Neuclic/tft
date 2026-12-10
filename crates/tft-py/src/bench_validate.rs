//! Strict Rust validation for `TFTBench` JSON suites (`tft_schema::TftBenchSuite`) against
//! `data/s19_19.1b` (or an explicit season data pack directory).

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use tft_schema::{
    validate_datapack, validate_matchup, ItemCategory, SeasonDataPack, TftBenchCategory,
    TftBenchPayload, TftBenchSuite,
};

fn category_name(cat: TftBenchCategory) -> &'static str {
    match cat {
        TftBenchCategory::WinratePrediction => "WinratePrediction",
        TftBenchCategory::Positioning => "Positioning",
        TftBenchCategory::EconomyRollLevel => "EconomyRollLevel",
        TftBenchCategory::AugmentChoice => "AugmentChoice",
        TftBenchCategory::ItemCraft => "ItemCraft",
    }
}

fn payload_category(payload: &TftBenchPayload) -> TftBenchCategory {
    match payload {
        TftBenchPayload::WinratePrediction { .. } => TftBenchCategory::WinratePrediction,
        TftBenchPayload::Positioning { .. } => TftBenchCategory::Positioning,
        TftBenchPayload::EconomyRollLevel { .. } => TftBenchCategory::EconomyRollLevel,
        TftBenchPayload::AugmentChoice { .. } => TftBenchCategory::AugmentChoice,
        TftBenchPayload::ItemCraft { .. } => TftBenchCategory::ItemCraft,
    }
}

fn resolve_data_dir(bench_path: &Path, explicit_data_dir: Option<&str>) -> PathBuf {
    if let Some(dir) = explicit_data_dir {
        return PathBuf::from(dir);
    }

    // 1. Walk up ancestors of `bench_path` looking for `s19_19.1b/manifest.json` or `data/s19_19.1b/manifest.json`.
    for ancestor in bench_path.ancestors() {
        let direct = ancestor.join("s19_19.1b");
        if direct.join("manifest.json").is_file() {
            return direct;
        }
        let under_data = ancestor.join("data").join("s19_19.1b");
        if under_data.join("manifest.json").is_file() {
            return under_data;
        }
    }

    // 2. Relative to current working directory.
    let cwd_rel = PathBuf::from("data").join("s19_19.1b");
    if cwd_rel.join("manifest.json").is_file() {
        return cwd_rel;
    }

    // 3. Relative to crate manifest directory (`E:\TFT\data\s19_19.1b`).
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("s19_19.1b")
}

struct BenchValidationReport {
    schema_version: u32,
    suite_id: String,
    patch: String,
    total_cases: usize,
    category_counts: BTreeMap<TftBenchCategory, usize>,
    matchups_validated: usize,
    data_dir: String,
}

fn validate_tftbench_impl(
    bench_path: &Path,
    explicit_data_dir: Option<&str>,
) -> PyResult<BenchValidationReport> {
    let raw = fs::read_to_string(bench_path).map_err(|e| {
        PyIOError::new_err(format!(
            "failed to read TFTBench file {}: {e}",
            bench_path.display()
        ))
    })?;
    let suite: TftBenchSuite = serde_json::from_str(&raw).map_err(|e| {
        PyValueError::new_err(format!(
            "failed to deserialize TftBenchSuite JSON in {}: {e}",
            bench_path.display()
        ))
    })?;

    let data_dir = resolve_data_dir(bench_path, explicit_data_dir);
    let pack = SeasonDataPack::load_from_dir(&data_dir).map_err(crate::map_load_err)?;
    validate_datapack(&pack).map_err(|errs| {
        let joined = errs
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        PyValueError::new_err(format!(
            "season data pack {} failed validation:\n{joined}",
            data_dir.display()
        ))
    })?;

    let champ_ids: HashSet<&str> = pack.champions.iter().map(|c| c.id.as_str()).collect();
    let item_map: HashMap<&str, &tft_schema::ItemDef> =
        pack.items.iter().map(|i| (i.id.as_str(), i)).collect();
    let aug_ids: HashSet<&str> = pack
        .traits_and_augments
        .augments
        .iter()
        .map(|a| a.id.as_str())
        .collect();

    let mut errors: Vec<String> = Vec::new();
    let mut seen_ids: HashSet<&str> = HashSet::with_capacity(suite.cases.len());
    let mut matchups_validated = 0usize;

    if suite.suite_id.trim().is_empty() {
        errors.push("suite_id must not be empty".to_string());
    }
    if suite.patch != pack.manifest.patch {
        errors.push(format!(
            "suite patch {:?} does not match data pack patch {:?}",
            suite.patch, pack.manifest.patch
        ));
    }
    if suite.cases.is_empty() {
        errors.push("TFTBench suite contains zero cases".to_string());
    }

    for (idx, case) in suite.cases.iter().enumerate() {
        if case.id.trim().is_empty() {
            errors.push(format!("case[{idx}] has empty id"));
        } else if !seen_ids.insert(case.id.as_str()) {
            errors.push(format!("duplicate case id `{}`", case.id));
        }

        if case.patch != suite.patch {
            errors.push(format!(
                "case `{}` patch {:?} != suite patch {:?}",
                case.id, case.patch, suite.patch
            ));
        }

        let actual_cat = payload_category(&case.payload);
        if actual_cat != case.category {
            errors.push(format!(
                "case `{}` category {:?} mismatches payload kind {:?}",
                case.id, case.category, actual_cat
            ));
        }

        match &case.payload {
            TftBenchPayload::WinratePrediction {
                matchup,
                num_seeds,
                expected_blue_winrate,
                tolerance,
            } => {
                if *num_seeds == 0 {
                    errors.push(format!("case `{}` num_seeds must be > 0", case.id));
                }
                if !expected_blue_winrate.is_finite()
                    || *expected_blue_winrate < 0.0
                    || *expected_blue_winrate > 1.0
                {
                    errors.push(format!(
                        "case `{}` expected_blue_winrate ({}) out of [0, 1]",
                        case.id, expected_blue_winrate
                    ));
                }
                if !tolerance.is_finite() || *tolerance <= 0.0 || *tolerance > 1.0 {
                    errors.push(format!(
                        "case `{}` tolerance ({}) out of (0, 1]",
                        case.id, tolerance
                    ));
                }
                match validate_matchup(&pack, matchup) {
                    Ok(()) => matchups_validated += 1,
                    Err(errs) => {
                        for e in errs {
                            errors.push(format!("case `{}` matchup invalid: {e}", case.id));
                        }
                    }
                }
            }
            TftBenchPayload::Positioning {
                base_matchup,
                candidate_blue_boards,
                expected_best_indices,
                num_seeds,
            } => {
                if *num_seeds == 0 {
                    errors.push(format!("case `{}` num_seeds must be > 0", case.id));
                }
                match validate_matchup(&pack, base_matchup) {
                    Ok(()) => matchups_validated += 1,
                    Err(errs) => {
                        for e in errs {
                            errors.push(format!("case `{}` base_matchup invalid: {e}", case.id));
                        }
                    }
                }
                if candidate_blue_boards.is_empty() {
                    errors.push(format!(
                        "case `{}` candidate_blue_boards must not be empty",
                        case.id
                    ));
                }
                for (ci, cand_blue) in candidate_blue_boards.iter().enumerate() {
                    let mut cand_matchup = base_matchup.clone();
                    cand_matchup.blue = cand_blue.clone();
                    match validate_matchup(&pack, &cand_matchup) {
                        Ok(()) => matchups_validated += 1,
                        Err(errs) => {
                            for e in errs {
                                errors.push(format!(
                                    "case `{}` candidate_blue_boards[{ci}] invalid: {e}",
                                    case.id
                                ));
                            }
                        }
                    }
                }
                if expected_best_indices.is_empty() {
                    errors.push(format!(
                        "case `{}` expected_best_indices must not be empty",
                        case.id
                    ));
                } else {
                    for &bi in expected_best_indices {
                        if bi >= candidate_blue_boards.len() {
                            errors.push(format!(
                                "case `{}` expected_best_index {bi} >= candidate_blue_boards.len() ({})",
                                case.id,
                                candidate_blue_boards.len()
                            ));
                        }
                    }
                }
            }
            TftBenchPayload::EconomyRollLevel {
                level,
                hp,
                options,
                expected_action,
                ..
            } => {
                if *level == 0 || *level > 10 {
                    errors.push(format!("case `{}` invalid level {level}", case.id));
                }
                if *hp > 100 {
                    errors.push(format!("case `{}` invalid hp {hp}", case.id));
                }
                if options.is_empty() {
                    errors.push(format!("case `{}` options must not be empty", case.id));
                } else if !options.contains(expected_action) {
                    errors.push(format!(
                        "case `{}` expected_action {:?} not in options {:?}",
                        case.id, expected_action, options
                    ));
                }
            }
            TftBenchPayload::AugmentChoice {
                existing_augments,
                board_champions,
                items,
                offered_augments,
                expected_choice,
                ..
            } => {
                if offered_augments.is_empty() {
                    errors.push(format!(
                        "case `{}` offered_augments must not be empty",
                        case.id
                    ));
                } else if !offered_augments.contains(expected_choice) {
                    errors.push(format!(
                        "case `{}` expected_choice {:?} not in offered_augments",
                        case.id, expected_choice
                    ));
                }
                for a in existing_augments.iter().chain(offered_augments.iter()) {
                    if !aug_ids.contains(a.as_str()) {
                        errors.push(format!("case `{}` references unknown augment `{a}`", case.id));
                    }
                }
                for c in board_champions {
                    if !champ_ids.contains(c.as_str()) {
                        errors.push(format!(
                            "case `{}` references unknown champion `{c}`",
                            case.id
                        ));
                    }
                }
                for it in items {
                    if !item_map.contains_key(it.as_str()) {
                        errors.push(format!("case `{}` references unknown item `{it}`", case.id));
                    }
                }
            }
            TftBenchPayload::ItemCraft {
                components,
                board_champions,
                existing_items,
                candidate_crafts,
                expected_craft_index,
                ..
            } => {
                let mut comp_counts: HashMap<&str, usize> = HashMap::new();
                for comp in components {
                    match item_map.get(comp.as_str()) {
                        Some(def) if def.category == ItemCategory::Component => {
                            *comp_counts.entry(comp.as_str()).or_insert(0) += 1;
                        }
                        Some(def) => {
                            errors.push(format!(
                                "case `{}` component `{comp}` has category {:?}, expected Component",
                                case.id, def.category
                            ));
                        }
                        None => {
                            errors.push(format!(
                                "case `{}` references unknown component `{comp}`",
                                case.id
                            ));
                        }
                    }
                }
                let board_set: HashSet<&str> =
                    board_champions.iter().map(|s| s.as_str()).collect();
                for c in board_champions {
                    if !champ_ids.contains(c.as_str()) {
                        errors.push(format!(
                            "case `{}` references unknown board champion `{c}`",
                            case.id
                        ));
                    }
                }
                for (c, equipped) in existing_items {
                    if !champ_ids.contains(c.as_str()) {
                        errors.push(format!(
                            "case `{}` existing_items references unknown champion `{c}`",
                            case.id
                        ));
                    }
                    for it in equipped {
                        if !item_map.contains_key(it.as_str()) {
                            errors.push(format!(
                                "case `{}` existing_items references unknown item `{it}`",
                                case.id
                            ));
                        }
                    }
                }
                if candidate_crafts.is_empty() {
                    errors.push(format!(
                        "case `{}` candidate_crafts must not be empty",
                        case.id
                    ));
                } else if *expected_craft_index >= candidate_crafts.len() {
                    errors.push(format!(
                        "case `{}` expected_craft_index ({expected_craft_index}) >= candidate_crafts.len() ({})",
                        case.id,
                        candidate_crafts.len()
                    ));
                }
                for (ci, craft) in candidate_crafts.iter().enumerate() {
                    if !champ_ids.contains(craft.target_champion_id.as_str()) {
                        errors.push(format!(
                            "case `{}` candidate_crafts[{ci}] unknown target_champion_id `{}`",
                            case.id, craft.target_champion_id
                        ));
                    } else if !board_set.is_empty()
                        && !board_set.contains(craft.target_champion_id.as_str())
                    {
                        errors.push(format!(
                            "case `{}` candidate_crafts[{ci}] target_champion_id `{}` not on board",
                            case.id, craft.target_champion_id
                        ));
                    }

                    let [u0, u1] = &craft.components_used;
                    if u0 == u1 {
                        if comp_counts.get(u0.as_str()).copied().unwrap_or(0) < 2 {
                            errors.push(format!(
                                "case `{}` candidate_crafts[{ci}] requires 2x `{u0}` not available in components",
                                case.id
                            ));
                        }
                    } else {
                        if comp_counts.get(u0.as_str()).copied().unwrap_or(0) < 1 {
                            errors.push(format!(
                                "case `{}` candidate_crafts[{ci}] component `{u0}` not available in components",
                                case.id
                            ));
                        }
                        if comp_counts.get(u1.as_str()).copied().unwrap_or(0) < 1 {
                            errors.push(format!(
                                "case `{}` candidate_crafts[{ci}] component `{u1}` not available in components",
                                case.id
                            ));
                        }
                    }

                    match item_map.get(craft.item_id.as_str()) {
                        Some(def) => match &def.recipe {
                            Some([r0, r1]) => {
                                let matches_recipe =
                                    (u0 == r0 && u1 == r1) || (u0 == r1 && u1 == r0);
                                if !matches_recipe {
                                    errors.push(format!(
                                        "case `{}` candidate_crafts[{ci}] `{}` components [{u0}, {u1}] do not match recipe [{r0}, {r1}]",
                                        case.id, craft.item_id
                                    ));
                                }
                            }
                            None => {
                                errors.push(format!(
                                    "case `{}` candidate_crafts[{ci}] `{}` has no crafting recipe in items.json",
                                    case.id, craft.item_id
                                ));
                            }
                        },
                        None => {
                            errors.push(format!(
                                "case `{}` candidate_crafts[{ci}] references unknown item `{}`",
                                case.id, craft.item_id
                            ));
                        }
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        let max_show = 25usize;
        let preview = errors
            .iter()
            .take(max_show)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        let suffix = if errors.len() > max_show {
            format!("\n... and {} more error(s)", errors.len() - max_show)
        } else {
            String::new()
        };
        return Err(PyValueError::new_err(format!(
            "TFTBench validation failed with {} error(s):\n{preview}{suffix}",
            errors.len()
        )));
    }

    let category_counts = suite.counts_by_category();
    Ok(BenchValidationReport {
        schema_version: suite.schema_version,
        suite_id: suite.suite_id,
        patch: suite.patch,
        total_cases: suite.cases.len(),
        category_counts,
        matchups_validated,
        data_dir: data_dir.display().to_string(),
    })
}

/// Loads and strictly validates a `TFTBench` JSON suite against `tft_schema::TftBenchSuite`
/// and `data/s19_19.1b` (or an explicit `data_dir`), returning category counts + validity report.
#[pyfunction]
#[pyo3(signature = (path, data_dir=None))]
pub fn validate_tftbench<'py>(
    py: Python<'py>,
    path: &str,
    data_dir: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let bench_path = PathBuf::from(path);
    let dir_owned = data_dir.map(|s| s.to_owned());
    let report = py.allow_threads(move || {
        validate_tftbench_impl(&bench_path, dir_owned.as_deref())
    })?;

    let counts = PyDict::new(py);
    for cat in [
        TftBenchCategory::WinratePrediction,
        TftBenchCategory::Positioning,
        TftBenchCategory::EconomyRollLevel,
        TftBenchCategory::AugmentChoice,
        TftBenchCategory::ItemCraft,
    ] {
        counts.set_item(
            category_name(cat),
            report.category_counts.get(&cat).copied().unwrap_or(0),
        )?;
    }

    let out = PyDict::new(py);
    out.set_item("valid", true)?;
    out.set_item("schema_version", report.schema_version)?;
    out.set_item("suite_id", report.suite_id)?;
    out.set_item("patch", report.patch)?;
    out.set_item("total_cases", report.total_cases)?;
    out.set_item("category_counts", counts)?;
    out.set_item("matchups_validated", report.matchups_validated)?;
    out.set_item("data_dir", report.data_dir)?;
    Ok(out)
}
