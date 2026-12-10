//! PyO3 + Rayon Python bindings (`tft_py`) for the TFT v3.0 zero-alloc combat simulator
//! and cross-season compiler (`tft-compiler`).

pub mod batch;
pub mod bench_validate;
pub mod macro_env;
pub mod nn;
pub mod search;
pub mod synthetic;

use crate::batch::{
    prepare_overridden_snapshot, BatchRunner, BatchSummary, DistributionStats,
    G5DistributionSummary, TeamTelemetryStats, TelemetryDistributionSummary, UnitTelemetryStats,
};
use crate::bench_validate::validate_tftbench;
use crate::macro_env::{
    compute_legal_action_mask_json, encode_public_view_json, macro_env_contract_metadata,
    PyBufferView, PyVecMacroEnv,
};
use crate::nn::PyEntityTransformer;
use crate::search::{solve_positioning, solve_positioning_json, PyOnlinePositioningSolver};
use crate::synthetic::build_synthetic_matchup;
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::sync::Arc;
use tft_compiler::{
    default_sim_config_overrides, simulate_with_replay, CompileError, SeasonCompiler,
};
use tft_schema::{
    DataPackAuditReport, FidelitySummary, LoadError, MatchupFile, SeasonDataPack,
    SimConfigOverrides,
};

/// Converts a [`BatchSummary`] into a Python `dict` with canonical keys.
pub(crate) fn summary_to_pydict<'py>(
    py: Python<'py>,
    summary: BatchSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("blue_wins", summary.blue_wins)?;
    dict.set_item("red_wins", summary.red_wins)?;
    dict.set_item("draws", summary.draws)?;
    dict.set_item("total_runs", summary.total_runs)?;
    dict.set_item("elapsed_sec", summary.elapsed_sec)?;
    dict.set_item("combats_per_sec", summary.combats_per_sec)?;
    dict.set_item("avg_duration_sec", summary.avg_duration_sec)?;
    dict.set_item("aggregate_hash", summary.aggregate_hash)?;
    if let Some(winners) = summary.winners {
        dict.set_item("winners", winners)?;
    }
    if let Some(hashes) = summary.outcome_hashes {
        dict.set_item("outcome_hashes", hashes)?;
    }
    Ok(dict)
}

fn dist_stats_to_pydict<'py>(
    py: Python<'py>,
    stats: &DistributionStats,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", stats.mean)?;
    d.set_item("std", stats.std)?;
    d.set_item("p05", stats.p05)?;
    d.set_item("p50", stats.p50)?;
    d.set_item("p95", stats.p95)?;
    Ok(d)
}

pub(crate) fn g5_distribution_to_pydict<'py>(
    py: Python<'py>,
    dist: G5DistributionSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("blue_wins", dist.blue_wins)?;
    dict.set_item("red_wins", dist.red_wins)?;
    dict.set_item("draws", dist.draws)?;
    dict.set_item("total_runs", dist.total_runs)?;
    dict.set_item("blue_win_rate", dist.blue_win_rate)?;
    dict.set_item("red_win_rate", dist.red_win_rate)?;
    dict.set_item("draw_rate", dist.draw_rate)?;
    dict.set_item("elapsed_sec", dist.elapsed_sec)?;
    dict.set_item("combats_per_sec", dist.combats_per_sec)?;
    dict.set_item("aggregate_hash", dist.aggregate_hash)?;
    dict.set_item("duration", dist_stats_to_pydict(py, &dist.duration)?)?;
    dict.set_item(
        "blue_survivors",
        dist_stats_to_pydict(py, &dist.blue_survivors)?,
    )?;
    dict.set_item(
        "red_survivors",
        dist_stats_to_pydict(py, &dist.red_survivors)?,
    )?;
    dict.set_item(
        "blue_remaining_hp",
        dist_stats_to_pydict(py, &dist.blue_remaining_hp)?,
    )?;
    dict.set_item(
        "red_remaining_hp",
        dist_stats_to_pydict(py, &dist.red_remaining_hp)?,
    )?;

    let casts_list = PyList::empty(py);
    for u in dist.unit_first_casts {
        let item = PyDict::new(py);
        item.set_item("unit_id", u.unit_id)?;
        item.set_item("team", u.team)?;
        item.set_item("champion_id", u.champion_id)?;
        item.set_item("cast_rate", u.cast_rate)?;
        item.set_item("mean_sec", u.mean_sec)?;
        item.set_item("std_sec", u.std_sec)?;
        item.set_item("p05_sec", u.p05_sec)?;
        item.set_item("p50_sec", u.p50_sec)?;
        item.set_item("p95_sec", u.p95_sec)?;
        casts_list.append(item)?;
    }
    dict.set_item("unit_first_casts", casts_list)?;
    Ok(dict)
}

fn unit_telemetry_to_pydict<'py>(
    py: Python<'py>,
    u: &UnitTelemetryStats,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("unit_id", u.unit_id)?;
    item.set_item("team", &u.team)?;
    item.set_item("champion_id", &u.champion_id)?;
    item.set_item("star", u.star)?;
    item.set_item("survival_rate", u.survival_rate)?;
    item.set_item("remaining_hp_mean", u.remaining_hp_mean)?;
    item.set_item("remaining_hp_std", u.remaining_hp_std)?;
    item.set_item("phy_dmg_mean", u.phy_dmg_mean)?;
    item.set_item("phy_dmg_std", u.phy_dmg_std)?;
    item.set_item("mag_dmg_mean", u.mag_dmg_mean)?;
    item.set_item("mag_dmg_std", u.mag_dmg_std)?;
    item.set_item("true_dmg_mean", u.true_dmg_mean)?;
    item.set_item("true_dmg_std", u.true_dmg_std)?;
    item.set_item("total_dmg_mean", u.total_dmg_mean)?;
    item.set_item("total_dmg_std", u.total_dmg_std)?;
    item.set_item("damage_blocked_mean", u.damage_blocked_mean)?;
    item.set_item("damage_blocked_std", u.damage_blocked_std)?;
    item.set_item("damage_taken_mean", u.damage_taken_mean)?;
    item.set_item("damage_taken_std", u.damage_taken_std)?;
    item.set_item("shielding_done_mean", u.shielding_done_mean)?;
    item.set_item("shielding_done_std", u.shielding_done_std)?;
    item.set_item("shield_absorbed_done_mean", u.shield_absorbed_done_mean)?;
    item.set_item("shield_absorbed_done_std", u.shield_absorbed_done_std)?;
    item.set_item("shield_absorbed_taken_mean", u.shield_absorbed_taken_mean)?;
    item.set_item("shield_absorbed_taken_std", u.shield_absorbed_taken_std)?;
    item.set_item("healing_done_mean", u.healing_done_mean)?;
    item.set_item("healing_done_std", u.healing_done_std)?;
    item.set_item("kills_mean", u.kills_mean)?;
    item.set_item("kills_std", u.kills_std)?;
    item.set_item("casts_mean", u.casts_mean)?;
    item.set_item("casts_std", u.casts_std)?;
    item.set_item("cast_rate", u.cast_rate)?;
    item.set_item("first_cast_mean_sec", u.first_cast_mean_sec)?;
    Ok(item)
}

fn team_telemetry_to_pydict<'py>(
    py: Python<'py>,
    t: &TeamTelemetryStats,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("phy_dmg_mean", t.phy_dmg_mean)?;
    item.set_item("phy_dmg_std", t.phy_dmg_std)?;
    item.set_item("mag_dmg_mean", t.mag_dmg_mean)?;
    item.set_item("mag_dmg_std", t.mag_dmg_std)?;
    item.set_item("true_dmg_mean", t.true_dmg_mean)?;
    item.set_item("true_dmg_std", t.true_dmg_std)?;
    item.set_item("total_dmg_mean", t.total_dmg_mean)?;
    item.set_item("total_dmg_std", t.total_dmg_std)?;
    item.set_item("damage_blocked_mean", t.damage_blocked_mean)?;
    item.set_item("damage_blocked_std", t.damage_blocked_std)?;
    item.set_item("damage_taken_mean", t.damage_taken_mean)?;
    item.set_item("damage_taken_std", t.damage_taken_std)?;
    item.set_item("shielding_done_mean", t.shielding_done_mean)?;
    item.set_item("shielding_done_std", t.shielding_done_std)?;
    item.set_item("shield_absorbed_done_mean", t.shield_absorbed_done_mean)?;
    item.set_item("shield_absorbed_done_std", t.shield_absorbed_done_std)?;
    item.set_item("shield_absorbed_taken_mean", t.shield_absorbed_taken_mean)?;
    item.set_item("shield_absorbed_taken_std", t.shield_absorbed_taken_std)?;
    item.set_item("healing_done_mean", t.healing_done_mean)?;
    item.set_item("healing_done_std", t.healing_done_std)?;
    item.set_item("kills_mean", t.kills_mean)?;
    item.set_item("kills_std", t.kills_std)?;
    item.set_item("casts_mean", t.casts_mean)?;
    item.set_item("casts_std", t.casts_std)?;
    Ok(item)
}

pub(crate) fn telemetry_distribution_to_pydict<'py>(
    py: Python<'py>,
    summary: TelemetryDistributionSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = g5_distribution_to_pydict(py, summary.g5)?;
    if let Some(units) = summary.unit_telemetry {
        let u_list = PyList::empty(py);
        for u in &units {
            u_list.append(unit_telemetry_to_pydict(py, u)?)?;
        }
        dict.set_item("unit_telemetry", u_list)?;
    }
    if let Some([blue, red]) = summary.team_telemetry {
        let teams = PyDict::new(py);
        teams.set_item("blue", team_telemetry_to_pydict(py, &blue)?)?;
        teams.set_item("red", team_telemetry_to_pydict(py, &red)?)?;
        dict.set_item("team_telemetry", teams)?;
    }
    Ok(dict)
}

fn audit_report_to_pydict<'py>(
    py: Python<'py>,
    report: &DataPackAuditReport,
) -> PyResult<Bound<'py, PyDict>> {
    let fidelity = PyDict::new(py);
    fidelity.set_item(
        "champions",
        fidelity_summary_to_pydict(py, &report.fidelity.champions)?,
    )?;
    fidelity.set_item(
        "items",
        fidelity_summary_to_pydict(py, &report.fidelity.items)?,
    )?;
    fidelity.set_item(
        "traits",
        fidelity_summary_to_pydict(py, &report.fidelity.traits)?,
    )?;
    fidelity.set_item(
        "augments",
        fidelity_summary_to_pydict(py, &report.fidelity.augments)?,
    )?;
    fidelity.set_item(
        "overall",
        fidelity_summary_to_pydict(py, &report.fidelity.overall)?,
    )?;

    let out = PyDict::new(py);
    out.set_item("valid", true)?;
    out.set_item("set_id", &report.set_id)?;
    out.set_item("patch", &report.patch)?;
    out.set_item("champion_count", report.champion_count)?;
    out.set_item("item_count", report.item_count)?;
    out.set_item("trait_count", report.trait_count)?;
    out.set_item("augment_count", report.augment_count)?;
    out.set_item("has_macro_rules", report.has_macro_rules)?;
    out.set_item("fidelity", fidelity)?;
    Ok(out)
}

fn parse_config_overrides(raw: Option<&str>) -> PyResult<Option<SimConfigOverrides>> {
    match raw {
        Some(json_str) => serde_json::from_str::<SimConfigOverrides>(json_str)
            .map(Some)
            .map_err(|e| PyValueError::new_err(format!("invalid config_overrides_json: {e}"))),
        None => Ok(None),
    }
}

fn fidelity_summary_to_pydict<'py>(
    py: Python<'py>,
    fs: &FidelitySummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("exact", fs.exact)?;
    d.set_item("approx", fs.approx)?;
    d.set_item("todo", fs.todo)?;
    d.set_item("total", fs.total())?;
    d.set_item("exact_ratio", fs.exact_ratio())?;
    Ok(d)
}

pub(crate) fn map_sim_err(err: tft_sim_core::SimError) -> PyErr {
    match err {
        tft_sim_core::SimError::InvalidSetup(_) => PyValueError::new_err(err.to_string()),
        tft_sim_core::SimError::BudgetExceeded { .. } => PyRuntimeError::new_err(err.to_string()),
    }
}

pub(crate) fn map_load_err(err: LoadError) -> PyErr {
    match err {
        LoadError::Io { .. } => PyIOError::new_err(err.to_string()),
        LoadError::Json { .. } => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn map_compile_err(err: CompileError) -> PyErr {
    match err {
        CompileError::Load(load_err) => map_load_err(load_err),
        CompileError::Sim(sim_err) => map_sim_err(sim_err),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Immutable, thread-safe compiled combat matchup ready for zero-alloc Rayon batch execution
/// or frame-by-frame replay export.
#[pyclass(name = "CompiledMatchup", frozen)]
#[derive(Clone)]
pub struct PyCompiledMatchup {
    inner: Arc<tft_compiler::CompiledMatchup>,
}

#[pymethods]
impl PyCompiledMatchup {
    #[getter]
    fn set_id(&self) -> &str {
        &self.inner.set_id
    }

    #[getter]
    fn patch(&self) -> &str {
        &self.inner.patch
    }

    #[getter]
    fn stage(&self) -> u8 {
        self.inner.stage
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn track_label(&self) -> &str {
        &self.inner.track_label
    }

    #[getter]
    fn unit_count(&self) -> usize {
        self.inner.snapshot.units.len()
    }

    #[getter]
    fn program_count(&self) -> usize {
        self.inner.registry.programs.len()
    }

    #[getter]
    fn buff_count(&self) -> usize {
        self.inner.snapshot.buffs.len()
    }

    #[getter]
    fn macro_hook_count(&self) -> usize {
        self.inner.macro_hooks.total_count()
    }

    /// Exports a canonical `ReplayRecording` JSON string for this compiled matchup
    /// (optionally overriding `seed` and/or `config_overrides_json`).
    #[pyo3(signature = (seed=None, config_overrides_json=None))]
    fn replay_json(
        &self,
        py: Python<'_>,
        seed: Option<u64>,
        config_overrides_json: Option<&str>,
    ) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        let overrides = parse_config_overrides(config_overrides_json)?;
        py.allow_threads(move || {
            let replay = if seed.is_some() || overrides.is_some() {
                let mut cloned = match overrides {
                    Some(ref ovr) => inner.with_config_overrides(ovr).map_err(map_sim_err)?,
                    None => (*inner).clone(),
                };
                if let Some(override_seed) = seed {
                    cloned.seed = override_seed;
                    cloned.snapshot.match_seed = override_seed;
                }
                let (_, rec) = simulate_with_replay(&cloned).map_err(map_sim_err)?;
                rec
            } else {
                let (_, rec) = simulate_with_replay(&inner).map_err(map_sim_err)?;
                rec
            };
            serde_json::to_string(&replay)
                .map_err(|e| PyRuntimeError::new_err(format!("failed to serialize replay JSON: {e}")))
        })
    }

    /// Runs `num_runs` parallel combats via Rayon (zero-alloc per-worker scratch snapshot,
    /// GIL released) and returns full G5 distribution statistics (win rates, duration,
    /// survivors, remaining HP, and per-unit first-cast timestamps; plus per-unit/team
    /// telemetry when `include_telemetry=True`).
    #[pyo3(signature = (num_runs=1000, base_seed=0, config_overrides_json=None, include_telemetry=false))]
    fn simulate_g5_distribution<'py>(
        &self,
        py: Python<'py>,
        num_runs: usize,
        base_seed: u64,
        config_overrides_json: Option<&str>,
        include_telemetry: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = Arc::clone(&self.inner);
        let overrides = parse_config_overrides(config_overrides_json)?;
        let summary = py.allow_threads(move || match overrides {
            Some(ref ovr) => {
                let (snap, cfg) =
                    prepare_overridden_snapshot(&inner.snapshot, &inner.config, ovr)
                        .map_err(map_sim_err)?;
                BatchRunner::run_telemetry_distribution(
                    &snap,
                    &inner.registry,
                    &cfg,
                    &inner.units_meta,
                    num_runs,
                    base_seed,
                    include_telemetry,
                )
                .map_err(map_sim_err)
            }
            None => BatchRunner::run_telemetry_distribution(
                &inner.snapshot,
                &inner.registry,
                &inner.config,
                &inner.units_meta,
                num_runs,
                base_seed,
                include_telemetry,
            )
            .map_err(map_sim_err),
        })?;
        telemetry_distribution_to_pydict(py, summary)
    }

    /// Runs `num_runs` parallel combats via Rayon and returns full G5 distribution statistics
    /// plus per-unit and team combat telemetry (`phy/mag/true/total` dmg, blocked, taken,
    /// shielding applied & absorbed, healing, kills, survival rate, casts).
    #[pyo3(signature = (num_runs=1000, base_seed=0, config_overrides_json=None))]
    fn simulate_telemetry<'py>(
        &self,
        py: Python<'py>,
        num_runs: usize,
        base_seed: u64,
        config_overrides_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.simulate_g5_distribution(py, num_runs, base_seed, config_overrides_json, true)
    }

    /// Returns static metadata for every compiled unit (including effective traits and items).
    fn units_meta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for m in &self.inner.units_meta {
            let d = PyDict::new(py);
            d.set_item("unit_id", m.unit_id)?;
            d.set_item("uid", m.uid)?;
            d.set_item("team", &m.team)?;
            d.set_item("champion_id", &m.champion_id)?;
            d.set_item("name", &m.name)?;
            d.set_item("star", m.star)?;
            d.set_item("role", &m.role)?;
            d.set_item("traits", &m.traits)?;
            d.set_item("items", &m.items)?;
            d.set_item("max_mana", m.max_mana)?;
            d.set_item("range_hex", m.range_hex)?;
            list.append(d)?;
        }
        Ok(list)
    }

    fn __repr__(&self) -> String {
        format!(
            "CompiledMatchup(set_id={:?}, patch={:?}, stage={}, seed={}, units={}, programs={}, buffs={})",
            self.inner.set_id,
            self.inner.patch,
            self.inner.stage,
            self.inner.seed,
            self.inner.snapshot.units.len(),
            self.inner.registry.programs.len(),
            self.inner.snapshot.buffs.len(),
        )
    }
}

/// Cached, thread-safe `SeasonCompiler` loaded once from disk for high-throughput
/// matchup compilation and multi-matchup Rayon batch evaluation.
#[pyclass(name = "SeasonCompiler", frozen)]
#[derive(Clone)]
pub struct PySeasonCompiler {
    inner: Arc<SeasonCompiler>,
}

#[pymethods]
impl PySeasonCompiler {
    /// Loads and validates a season data pack directory once into an immutable cached compiler.
    #[new]
    fn new(py: Python<'_>, data_dir: &str) -> PyResult<Self> {
        let dir = data_dir.to_owned();
        let compiler =
            py.allow_threads(move || SeasonCompiler::from_dir(&dir).map_err(map_compile_err))?;
        Ok(Self {
            inner: Arc::new(compiler),
        })
    }

    #[getter]
    fn set_id(&self) -> &str {
        &self.inner.audit_report().set_id
    }

    #[getter]
    fn patch(&self) -> &str {
        &self.inner.audit_report().patch
    }

    #[getter]
    fn champion_count(&self) -> usize {
        self.inner.audit_report().champion_count
    }

    #[getter]
    fn item_count(&self) -> usize {
        self.inner.audit_report().item_count
    }

    #[getter]
    fn trait_count(&self) -> usize {
        self.inner.audit_report().trait_count
    }

    #[getter]
    fn augment_count(&self) -> usize {
        self.inner.audit_report().augment_count
    }

    fn champion_ids(&self) -> Vec<String> {
        self.inner
            .pack()
            .champions
            .iter()
            .map(|c| c.id.clone())
            .collect()
    }

    fn item_ids(&self) -> Vec<String> {
        self.inner
            .pack()
            .items
            .iter()
            .map(|i| i.id.clone())
            .collect()
    }

    fn trait_ids(&self) -> Vec<String> {
        self.inner
            .pack()
            .traits_and_augments
            .traits
            .iter()
            .map(|t| t.id.clone())
            .collect()
    }

    fn augment_ids(&self) -> Vec<String> {
        self.inner
            .pack()
            .traits_and_augments
            .augments
            .iter()
            .map(|a| a.id.clone())
            .collect()
    }

    fn audit_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        audit_report_to_pydict(py, self.inner.audit_report())
    }

    /// Compiles a matchup JSON file from disk using this cached `SeasonCompiler`.
    fn compile_matchup(&self, py: Python<'_>, matchup_path: &str) -> PyResult<PyCompiledMatchup> {
        let compiler = Arc::clone(&self.inner);
        let path = matchup_path.to_owned();
        let compiled = py.allow_threads(move || {
            let matchup = MatchupFile::load_from_file(&path).map_err(map_load_err)?;
            compiler.compile_matchup(&matchup).map_err(map_compile_err)
        })?;
        Ok(PyCompiledMatchup {
            inner: Arc::new(compiled),
        })
    }

    /// Compiles an in-memory `matchup_json` string using this cached `SeasonCompiler` (zero disk IO).
    fn compile_matchup_json(
        &self,
        py: Python<'_>,
        matchup_json: &str,
    ) -> PyResult<PyCompiledMatchup> {
        let compiler = Arc::clone(&self.inner);
        let raw = matchup_json.to_owned();
        let compiled = py.allow_threads(move || {
            let matchup: MatchupFile = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
            compiler.compile_matchup(&matchup).map_err(map_compile_err)
        })?;
        Ok(PyCompiledMatchup {
            inner: Arc::new(compiled),
        })
    }

    /// Compiles a list of `matchup_json` strings in parallel across Rayon threads.
    /// When `skip_errors=True`, failed entries are returned as `None` instead of raising.
    #[pyo3(signature = (matchup_jsons, skip_errors=false))]
    fn compile_matchups_batch<'py>(
        &self,
        py: Python<'py>,
        matchup_jsons: Vec<String>,
        skip_errors: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let compiler = Arc::clone(&self.inner);
        let results: Vec<Result<Arc<tft_compiler::CompiledMatchup>, String>> =
            py.allow_threads(move || {
                matchup_jsons
                    .par_iter()
                    .map(|raw| {
                        let matchup: MatchupFile = serde_json::from_str(raw)
                            .map_err(|e| format!("invalid matchup JSON: {e}"))?;
                        compiler
                            .compile_matchup(&matchup)
                            .map(Arc::new)
                            .map_err(|e| e.to_string())
                    })
                    .collect()
            });

        let out = PyList::empty(py);
        for (idx, res) in results.into_iter().enumerate() {
            match res {
                Ok(compiled) => {
                    let obj = Py::new(py, PyCompiledMatchup { inner: compiled })?;
                    out.append(obj)?;
                }
                Err(msg) => {
                    if skip_errors {
                        out.append(py.None())?;
                    } else {
                        return Err(PyValueError::new_err(format!(
                            "matchup[{idx}] failed to compile: {msg}"
                        )));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Compiles `matchup_json` with this cached compiler and runs a fast batch simulation.
    #[pyo3(signature = (matchup_json, num_runs=None, base_seed=0, return_details=false, seeds=None, config_overrides_json=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate_matchup_json<'py>(
        &self,
        py: Python<'py>,
        matchup_json: &str,
        num_runs: Option<usize>,
        base_seed: u64,
        return_details: bool,
        seeds: Option<Vec<u64>>,
        config_overrides_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let compiler = Arc::clone(&self.inner);
        let raw = matchup_json.to_owned();
        let overrides = parse_config_overrides(config_overrides_json)?;
        let summary = py.allow_threads(move || {
            let matchup: MatchupFile = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
            let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
            let (snap_box, cfg_ovr);
            let (snap_ref, cfg_ref) = match overrides {
                Some(ref ovr) => {
                    let (s, c) =
                        prepare_overridden_snapshot(&compiled.snapshot, &compiled.config, ovr)
                            .map_err(map_sim_err)?;
                    snap_box = s;
                    cfg_ovr = c;
                    (&*snap_box, &cfg_ovr)
                }
                None => (&compiled.snapshot, &compiled.config),
            };
            match seeds {
                Some(seed_vec) => {
                    if let Some(expected) = num_runs {
                        if expected != 0 && expected != seed_vec.len() {
                            return Err(PyValueError::new_err(format!(
                                "num_runs ({expected}) does not match len(seeds) ({})",
                                seed_vec.len()
                            )));
                        }
                    }
                    BatchRunner::run_seeds(
                        snap_ref,
                        &compiled.registry,
                        cfg_ref,
                        &seed_vec,
                        return_details,
                    )
                    .map_err(map_sim_err)
                }
                None => {
                    let runs = num_runs.ok_or_else(|| {
                        PyValueError::new_err("either num_runs or seeds must be provided")
                    })?;
                    BatchRunner::run_range(
                        snap_ref,
                        &compiled.registry,
                        cfg_ref,
                        runs,
                        base_seed,
                        return_details,
                    )
                    .map_err(map_sim_err)
                }
            }
        })?;
        summary_to_pydict(py, summary)
    }

    /// Compiles `matchup_json` with this cached compiler and runs `num_runs` parallel combats
    /// returning G5 distribution statistics (and optional per-unit/team telemetry).
    #[pyo3(signature = (matchup_json, num_runs=1000, base_seed=0, config_overrides_json=None, include_telemetry=false))]
    fn simulate_g5_distribution<'py>(
        &self,
        py: Python<'py>,
        matchup_json: &str,
        num_runs: usize,
        base_seed: u64,
        config_overrides_json: Option<&str>,
        include_telemetry: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let compiler = Arc::clone(&self.inner);
        let raw = matchup_json.to_owned();
        let overrides = parse_config_overrides(config_overrides_json)?;
        let summary = py.allow_threads(move || {
            let matchup: MatchupFile = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
            let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
            match overrides {
                Some(ref ovr) => {
                    let (snap, cfg) =
                        prepare_overridden_snapshot(&compiled.snapshot, &compiled.config, ovr)
                            .map_err(map_sim_err)?;
                    BatchRunner::run_telemetry_distribution(
                        &snap,
                        &compiled.registry,
                        &cfg,
                        &compiled.units_meta,
                        num_runs,
                        base_seed,
                        include_telemetry,
                    )
                    .map_err(map_sim_err)
                }
                None => BatchRunner::run_telemetry_distribution(
                    &compiled.snapshot,
                    &compiled.registry,
                    &compiled.config,
                    &compiled.units_meta,
                    num_runs,
                    base_seed,
                    include_telemetry,
                )
                .map_err(map_sim_err),
            }
        })?;
        telemetry_distribution_to_pydict(py, summary)
    }

    /// Compiles `matchup_json` with this cached compiler and runs `num_runs` parallel combats
    /// returning full G5 distribution statistics plus per-unit and team combat telemetry.
    #[pyo3(signature = (matchup_json, num_runs=1000, base_seed=0, config_overrides_json=None))]
    fn simulate_telemetry<'py>(
        &self,
        py: Python<'py>,
        matchup_json: &str,
        num_runs: usize,
        base_seed: u64,
        config_overrides_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.simulate_g5_distribution(
            py,
            matchup_json,
            num_runs,
            base_seed,
            config_overrides_json,
            true,
        )
    }

    /// Compiles and simulates a batch of `matchup_jsons` in parallel across Rayon threads
    /// (GIL released once for the entire batch; zero disk IO; zero per-combat heap allocs).
    ///
    /// When `base_seed=None` (default), each matchup runs seeds `compiled.seed + 0..num_runs`;
    /// when `base_seed=Some(s)`, every matchup runs seeds `s + 0..num_runs`.
    /// When `skip_errors=True`, failed entries return `{"ok": False, "error": "..."}`;
    /// when `skip_errors=False` (default), the first error raises `ValueError`.
    #[pyo3(signature = (matchup_jsons, num_runs=64, base_seed=None, config_overrides_json=None, include_telemetry=true, skip_errors=false))]
    #[allow(clippy::too_many_arguments)]
    fn simulate_matchups_batch<'py>(
        &self,
        py: Python<'py>,
        matchup_jsons: Vec<String>,
        num_runs: usize,
        base_seed: Option<u64>,
        config_overrides_json: Option<&str>,
        include_telemetry: bool,
        skip_errors: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let compiler = Arc::clone(&self.inner);
        let overrides = parse_config_overrides(config_overrides_json)?;
        let results: Vec<Result<TelemetryDistributionSummary, String>> =
            py.allow_threads(move || {
                matchup_jsons
                    .par_iter()
                    .map(|raw| {
                        let matchup: MatchupFile = serde_json::from_str(raw)
                            .map_err(|e| format!("invalid matchup JSON: {e}"))?;
                        let compiled = compiler
                            .compile_matchup(&matchup)
                            .map_err(|e| e.to_string())?;
                        let effective_seed = base_seed.unwrap_or(compiled.seed);
                        match overrides {
                            Some(ref ovr) => {
                                let (snap, cfg) = prepare_overridden_snapshot(
                                    &compiled.snapshot,
                                    &compiled.config,
                                    ovr,
                                )
                                .map_err(|e| e.to_string())?;
                                BatchRunner::run_telemetry_sequential(
                                    &snap,
                                    &compiled.registry,
                                    &cfg,
                                    &compiled.units_meta,
                                    num_runs,
                                    effective_seed,
                                    include_telemetry,
                                )
                                .map_err(|e| e.to_string())
                            }
                            None => BatchRunner::run_telemetry_sequential(
                                &compiled.snapshot,
                                &compiled.registry,
                                &compiled.config,
                                &compiled.units_meta,
                                num_runs,
                                effective_seed,
                                include_telemetry,
                            )
                            .map_err(|e| e.to_string()),
                        }
                    })
                    .collect()
            });

        let out = PyList::empty(py);
        for (idx, res) in results.into_iter().enumerate() {
            match res {
                Ok(summary) => {
                    let d = telemetry_distribution_to_pydict(py, summary)?;
                    if skip_errors {
                        d.set_item("ok", true)?;
                    }
                    out.append(d)?;
                }
                Err(msg) => {
                    if skip_errors {
                        let err_dict = PyDict::new(py);
                        err_dict.set_item("ok", false)?;
                        err_dict.set_item("error", msg)?;
                        out.append(err_dict)?;
                    } else {
                        return Err(PyValueError::new_err(format!(
                            "matchup[{idx}] failed: {msg}"
                        )));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Exports a canonical `ReplayRecording` JSON string for an in-memory `matchup_json`.
    #[pyo3(signature = (matchup_json, seed=None, config_overrides_json=None))]
    fn replay_json(
        &self,
        py: Python<'_>,
        matchup_json: &str,
        seed: Option<u64>,
        config_overrides_json: Option<&str>,
    ) -> PyResult<String> {
        let compiler = Arc::clone(&self.inner);
        let raw = matchup_json.to_owned();
        let overrides = parse_config_overrides(config_overrides_json)?;
        py.allow_threads(move || {
            let matchup: MatchupFile = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
            let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
            let mut effective = match overrides {
                Some(ref ovr) => compiled.with_config_overrides(ovr).map_err(map_sim_err)?,
                None => compiled,
            };
            if let Some(override_seed) = seed {
                effective.seed = override_seed;
                effective.snapshot.match_seed = override_seed;
            }
            let (_, replay) = simulate_with_replay(&effective).map_err(map_sim_err)?;
            serde_json::to_string(&replay)
                .map_err(|e| PyRuntimeError::new_err(format!("failed to serialize replay JSON: {e}")))
        })
    }

    fn __repr__(&self) -> String {
        let r = self.inner.audit_report();
        format!(
            "SeasonCompiler(set_id={:?}, patch={:?}, champions={}, items={}, traits={}, augments={})",
            r.set_id, r.patch, r.champion_count, r.item_count, r.trait_count, r.augment_count
        )
    }
}

/// Returns the crate version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the active Rayon worker thread count used for parallel batch simulations.
#[pyfunction]
fn thread_count() -> usize {
    rayon::current_num_threads()
}

/// Returns the canonical JSON representation of default `SimConfigOverrides` with all 9
/// PLAN §10 G5 switches populated to their v3.0 defaults.
#[pyfunction]
fn default_sim_config_json() -> PyResult<String> {
    let defaults = default_sim_config_overrides();
    serde_json::to_string(&defaults)
        .map_err(|e| PyRuntimeError::new_err(format!("failed to serialize default SimConfig JSON: {e}")))
}

/// Loads and strictly validates a season data pack directory (e.g. `data/s19_19.1b`)
/// using `tft_schema`, returning an audit report `dict` or raising `IOError` / `ValueError`.
#[pyfunction]
fn validate_datapack<'py>(py: Python<'py>, data_dir: &str) -> PyResult<Bound<'py, PyDict>> {
    let dir = data_dir.to_owned();
    let report = py.allow_threads(move || {
        let pack = SeasonDataPack::load_from_dir(&dir).map_err(map_load_err)?;
        tft_schema::validate_datapack(&pack).map_err(|errs| {
            let joined = errs
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            PyValueError::new_err(format!(
                "data pack validation failed with {} error(s):\n{}",
                errs.len(),
                joined
            ))
        })
    })?;

    audit_report_to_pydict(py, &report)
}

/// Runs `num_runs` parallel combats on a realistic mirrored synthetic `units_per_side` vs
/// `units_per_side` TFT board (with spells and item triggers/interceptors) to verify
/// multi-core Rayon throughput and bit-exact determinism.
#[pyfunction]
#[pyo3(signature = (num_runs, base_seed=0, units_per_side=4, return_details=false))]
fn benchmark_synthetic<'py>(
    py: Python<'py>,
    num_runs: usize,
    base_seed: u64,
    units_per_side: usize,
    return_details: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let summary = py.allow_threads(move || {
        let (snapshot, registry, config) =
            build_synthetic_matchup(units_per_side).map_err(map_sim_err)?;
        BatchRunner::run_range(
            &snapshot,
            &registry,
            &config,
            num_runs,
            base_seed,
            return_details,
        )
        .map_err(map_sim_err)
    })?;
    summary_to_pydict(py, summary)
}

/// Loads a season data pack from `data_dir`, parses `matchup_path`, validates both against
/// `tft-schema`, and compiles a zero-alloc [`PyCompiledMatchup`] via `tft-compiler`.
#[pyfunction]
fn compile_matchup(
    py: Python<'_>,
    data_dir: &str,
    matchup_path: &str,
) -> PyResult<PyCompiledMatchup> {
    let dir = data_dir.to_owned();
    let path = matchup_path.to_owned();
    let compiled = py.allow_threads(move || {
        let compiler = SeasonCompiler::from_dir(&dir).map_err(map_compile_err)?;
        let matchup = MatchupFile::load_from_file(&path).map_err(map_load_err)?;
        compiler.compile_matchup(&matchup).map_err(map_compile_err)
    })?;
    Ok(PyCompiledMatchup {
        inner: Arc::new(compiled),
    })
}

/// Loads a season data pack from `data_dir` and compiles an in-memory `matchup_json` string
/// into a reusable [`PyCompiledMatchup`].
#[pyfunction]
fn compile_matchup_json(
    py: Python<'_>,
    data_dir: &str,
    matchup_json: &str,
) -> PyResult<PyCompiledMatchup> {
    let dir = data_dir.to_owned();
    let raw = matchup_json.to_owned();
    let compiled = py.allow_threads(move || {
        let compiler = SeasonCompiler::from_dir(&dir).map_err(map_compile_err)?;
        let matchup: MatchupFile = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
        compiler.compile_matchup(&matchup).map_err(map_compile_err)
    })?;
    Ok(PyCompiledMatchup {
        inner: Arc::new(compiled),
    })
}

/// Executes a multi-core Rayon batch simulation over a pre-compiled [`PyCompiledMatchup`].
///
/// Either `num_runs` (running seeds `base_seed.wrapping_add(0..num_runs)`) or an explicit
/// `seeds` list may be provided. Releases the Python GIL for the entire parallel batch.
#[pyfunction]
#[pyo3(signature = (compiled, num_runs=None, base_seed=0, seeds=None, return_details=false))]
fn simulate_batch<'py>(
    py: Python<'py>,
    compiled: &PyCompiledMatchup,
    num_runs: Option<usize>,
    base_seed: u64,
    seeds: Option<Vec<u64>>,
    return_details: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let inner = Arc::clone(&compiled.inner);
    let summary = py.allow_threads(move || match seeds {
        Some(seed_vec) => {
            if let Some(expected) = num_runs {
                if expected != 0 && expected != seed_vec.len() {
                    return Err(PyValueError::new_err(format!(
                        "num_runs ({expected}) does not match len(seeds) ({})",
                        seed_vec.len()
                    )));
                }
            }
            BatchRunner::run_seeds(
                &inner.snapshot,
                &inner.registry,
                &inner.config,
                &seed_vec,
                return_details,
            )
            .map_err(map_sim_err)
        }
        None => {
            let runs = num_runs.ok_or_else(|| {
                PyValueError::new_err("either num_runs or seeds must be provided")
            })?;
            BatchRunner::run_range(
                &inner.snapshot,
                &inner.registry,
                &inner.config,
                runs,
                base_seed,
                return_details,
            )
            .map_err(map_sim_err)
        }
    })?;
    summary_to_pydict(py, summary)
}

/// Convenience one-shot helper: compiles `matchup_json` against `data_dir` and immediately
/// runs a multi-core Rayon batch simulation.
#[pyfunction]
#[pyo3(signature = (data_dir, matchup_json, num_runs=None, base_seed=0, return_details=false, seeds=None))]
fn simulate_matchup_json<'py>(
    py: Python<'py>,
    data_dir: &str,
    matchup_json: &str,
    num_runs: Option<usize>,
    base_seed: u64,
    return_details: bool,
    seeds: Option<Vec<u64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dir = data_dir.to_owned();
    let raw = matchup_json.to_owned();
    let summary = py.allow_threads(move || {
        let compiler = SeasonCompiler::from_dir(&dir).map_err(map_compile_err)?;
        let matchup: MatchupFile = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
        let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
        match seeds {
            Some(seed_vec) => {
                if let Some(expected) = num_runs {
                    if expected != 0 && expected != seed_vec.len() {
                        return Err(PyValueError::new_err(format!(
                            "num_runs ({expected}) does not match len(seeds) ({})",
                            seed_vec.len()
                        )));
                    }
                }
                BatchRunner::run_seeds(
                    &compiled.snapshot,
                    &compiled.registry,
                    &compiled.config,
                    &seed_vec,
                    return_details,
                )
                .map_err(map_sim_err)
            }
            None => {
                let runs = num_runs.ok_or_else(|| {
                    PyValueError::new_err("either num_runs or seeds must be provided")
                })?;
                BatchRunner::run_range(
                    &compiled.snapshot,
                    &compiled.registry,
                    &compiled.config,
                    runs,
                    base_seed,
                    return_details,
                )
                .map_err(map_sim_err)
            }
        }
    })?;
    summary_to_pydict(py, summary)
}

/// Compiles `matchup_json` against `data_dir` and executes `num_runs` parallel combats via
/// Rayon (zero-alloc per-worker scratch snapshot, GIL released), returning full G5 distribution
/// statistics (plus per-unit/team telemetry when `include_telemetry=True`).
#[pyfunction]
#[pyo3(signature = (data_dir, matchup_json, num_runs=1000, base_seed=0, config_overrides_json=None, include_telemetry=false))]
fn simulate_g5_distribution<'py>(
    py: Python<'py>,
    data_dir: &str,
    matchup_json: &str,
    num_runs: usize,
    base_seed: u64,
    config_overrides_json: Option<&str>,
    include_telemetry: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dir = data_dir.to_owned();
    let raw = matchup_json.to_owned();
    let overrides = parse_config_overrides(config_overrides_json)?;
    let summary = py.allow_threads(move || {
        let compiler = SeasonCompiler::from_dir(&dir).map_err(map_compile_err)?;
        let matchup: MatchupFile = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid matchup JSON: {e}")))?;
        let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
        match overrides {
            Some(ref ovr) => {
                let (snap, cfg) =
                    prepare_overridden_snapshot(&compiled.snapshot, &compiled.config, ovr)
                        .map_err(map_sim_err)?;
                BatchRunner::run_telemetry_distribution(
                    &snap,
                    &compiled.registry,
                    &cfg,
                    &compiled.units_meta,
                    num_runs,
                    base_seed,
                    include_telemetry,
                )
                .map_err(map_sim_err)
            }
            None => BatchRunner::run_telemetry_distribution(
                &compiled.snapshot,
                &compiled.registry,
                &compiled.config,
                &compiled.units_meta,
                num_runs,
                base_seed,
                include_telemetry,
            )
            .map_err(map_sim_err),
        }
    })?;
    telemetry_distribution_to_pydict(py, summary)
}

/// Compiles `matchup_json` against `data_dir` and returns full G5 distribution + per-unit/team telemetry.
#[pyfunction]
#[pyo3(signature = (data_dir, matchup_json, num_runs=1000, base_seed=0, config_overrides_json=None))]
fn simulate_telemetry<'py>(
    py: Python<'py>,
    data_dir: &str,
    matchup_json: &str,
    num_runs: usize,
    base_seed: u64,
    config_overrides_json: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    simulate_g5_distribution(
        py,
        data_dir,
        matchup_json,
        num_runs,
        base_seed,
        config_overrides_json,
        true,
    )
}

/// Simulates a list of pre-compiled [`PyCompiledMatchup`]s in parallel across Rayon threads
/// (GIL released once for the entire batch; zero JSON parsing and zero `AbilityRegistry` clones
/// even when sweeping `config_overrides_json`!).
///
/// When `base_seed=None` (default), each matchup runs seeds `compiled.seed.wrapping_add(0..num_runs)`;
/// when `base_seed=Some(s)`, every matchup runs seeds `s.wrapping_add(0..num_runs)`.
#[pyfunction]
#[pyo3(signature = (compiled_matchups, num_runs=64, base_seed=None, config_overrides_json=None, include_telemetry=true))]
fn simulate_compiled_batch<'py>(
    py: Python<'py>,
    compiled_matchups: Vec<PyRef<'py, PyCompiledMatchup>>,
    num_runs: usize,
    base_seed: Option<u64>,
    config_overrides_json: Option<&str>,
    include_telemetry: bool,
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Arc<tft_compiler::CompiledMatchup>> = compiled_matchups
        .iter()
        .map(|c| Arc::clone(&c.inner))
        .collect();
    let overrides = parse_config_overrides(config_overrides_json)?;
    let results: Vec<Result<TelemetryDistributionSummary, tft_sim_core::SimError>> =
        py.allow_threads(move || {
            items
                .par_iter()
                .map(|compiled| {
                    let effective_seed = base_seed.unwrap_or(compiled.seed);
                    match overrides {
                        Some(ref ovr) => {
                            let (snap, cfg) = prepare_overridden_snapshot(
                                &compiled.snapshot,
                                &compiled.config,
                                ovr,
                            )?;
                            BatchRunner::run_telemetry_sequential(
                                &snap,
                                &compiled.registry,
                                &cfg,
                                &compiled.units_meta,
                                num_runs,
                                effective_seed,
                                include_telemetry,
                            )
                        }
                        None => BatchRunner::run_telemetry_sequential(
                            &compiled.snapshot,
                            &compiled.registry,
                            &compiled.config,
                            &compiled.units_meta,
                            num_runs,
                            effective_seed,
                            include_telemetry,
                        ),
                    }
                })
                .collect()
        });

    let out = PyList::empty(py);
    for res in results {
        let summary = res.map_err(map_sim_err)?;
        out.append(telemetry_distribution_to_pydict(py, summary)?)?;
    }
    Ok(out)
}

/// Compiles `matchup_path` against `data_dir`, simulates tick-by-tick with full causal tracing,
/// and returns the canonical `ReplayRecording` JSON string compatible with `tools/web-replay`.
#[pyfunction]
#[pyo3(signature = (data_dir, matchup_path, seed=None, config_overrides_json=None))]
fn simulate_replay_json(
    py: Python<'_>,
    data_dir: &str,
    matchup_path: &str,
    seed: Option<u64>,
    config_overrides_json: Option<&str>,
) -> PyResult<String> {
    let dir = data_dir.to_owned();
    let path = matchup_path.to_owned();
    let overrides = parse_config_overrides(config_overrides_json)?;
    py.allow_threads(move || {
        let compiler = SeasonCompiler::from_dir(&dir).map_err(map_compile_err)?;
        let matchup = MatchupFile::load_from_file(&path).map_err(map_load_err)?;
        let compiled = compiler.compile_matchup(&matchup).map_err(map_compile_err)?;
        let mut effective = match overrides {
            Some(ref ovr) => compiled.with_config_overrides(ovr).map_err(map_sim_err)?,
            None => compiled,
        };
        if let Some(override_seed) = seed {
            effective.seed = override_seed;
            effective.snapshot.match_seed = override_seed;
        }
        let (_, replay) = simulate_with_replay(&effective).map_err(map_sim_err)?;
        serde_json::to_string(&replay)
            .map_err(|e| PyRuntimeError::new_err(format!("failed to serialize replay JSON: {e}")))
    })
}

/// PyO3 native module `tft_py`.
#[pymodule]
fn tft_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(8 * 1024 * 1024)
        .build_global();
    m.add_class::<PySeasonCompiler>()?;
    m.add("PySeasonCompiler", m.getattr("SeasonCompiler")?)?;
    m.add_class::<PyCompiledMatchup>()?;
    m.add_class::<PyBufferView>()?;
    m.add_class::<PyVecMacroEnv>()?;
    m.add_class::<PyOnlinePositioningSolver>()?;
    m.add_class::<PyEntityTransformer>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(thread_count, m)?)?;
    m.add_function(wrap_pyfunction!(default_sim_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_datapack, m)?)?;
    m.add_function(wrap_pyfunction!(validate_tftbench, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_synthetic, m)?)?;
    m.add_function(wrap_pyfunction!(compile_matchup, m)?)?;
    m.add_function(wrap_pyfunction!(compile_matchup_json, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_matchup_json, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_g5_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_telemetry, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_compiled_batch, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_replay_json, m)?)?;
    m.add_function(wrap_pyfunction!(macro_env_contract_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(encode_public_view_json, m)?)?;
    m.add_function(wrap_pyfunction!(compute_legal_action_mask_json, m)?)?;
    m.add_function(wrap_pyfunction!(solve_positioning, m)?)?;
    m.add_function(wrap_pyfunction!(solve_positioning_json, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{
        mix_run_hash, reset_snapshot_in_place, reset_snapshot_same_template_in_place,
    };
    use std::path::PathBuf;
    use tft_sim_core::{outcome_hash, run_combat, CombatSnapshot};

    fn repo_s19_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
            .join("s19_19.1b")
    }

    #[test]
    fn reset_snapshot_in_place_matches_clone_bit_for_bit() {
        let (template, registry, config) = build_synthetic_matchup(4).unwrap();
        let mut reusable = Box::new(CombatSnapshot::new(0));

        // First mutate reusable by running a full combat to dirty all FixedVecs and fields.
        reset_snapshot_in_place(&mut reusable, &template, 123);
        let _ = run_combat(&mut reusable, &registry, &config, None).unwrap();

        // Now reset back from template with a new seed and verify exact structural equality.
        reset_snapshot_in_place(&mut reusable, &template, 999);
        let mut cloned = template.clone();
        cloned.match_seed = 999;
        assert_eq!(*reusable, *cloned);

        let out_a = run_combat(&mut reusable, &registry, &config, None).unwrap();
        let out_b = run_combat(&mut cloned, &registry, &config, None).unwrap();
        assert_eq!(outcome_hash(&out_a), outcome_hash(&out_b));

        // Same-template fast-path reset must ALSO match full Clone bit-for-bit!
        reset_snapshot_same_template_in_place(&mut reusable, &template, 12345);
        let mut cloned2 = template.clone();
        cloned2.match_seed = 12345;
        assert_eq!(*reusable, *cloned2);
        let out_c = run_combat(&mut reusable, &registry, &config, None).unwrap();
        let out_d = run_combat(&mut cloned2, &registry, &config, None).unwrap();
        assert_eq!(outcome_hash(&out_c), outcome_hash(&out_d));
    }

    #[test]
    fn batch_runner_is_deterministic_across_modes_and_seeds() {
        let (template, registry, config) = build_synthetic_matchup(4).unwrap();

        let fast = BatchRunner::run_range(&template, &registry, &config, 256, 42, false).unwrap();
        let detailed =
            BatchRunner::run_range(&template, &registry, &config, 256, 42, true).unwrap();
        let seeds: Vec<u64> = (0..256u64).map(|i| 42u64.wrapping_add(i)).collect();
        let via_seeds =
            BatchRunner::run_seeds(&template, &registry, &config, &seeds, true).unwrap();

        assert_eq!(fast.total_runs, 256);
        assert_eq!(fast.blue_wins + fast.red_wins + fast.draws, 256);
        assert_eq!(fast.blue_wins, detailed.blue_wins);
        assert_eq!(fast.red_wins, detailed.red_wins);
        assert_eq!(fast.draws, detailed.draws);
        assert_eq!(fast.aggregate_hash, detailed.aggregate_hash);
        assert_eq!(fast.aggregate_hash, via_seeds.aggregate_hash);
        assert_eq!(detailed.winners, via_seeds.winners);
        assert_eq!(detailed.outcome_hashes, via_seeds.outcome_hashes);
        assert!(fast.winners.is_none());
        assert!(fast.outcome_hashes.is_none());
        assert_eq!(detailed.winners.as_ref().unwrap().len(), 256);
        assert_eq!(detailed.outcome_hashes.as_ref().unwrap().len(), 256);

        // Verify aggregate_hash matches sequential single-threaded calculation.
        let mut expected_hash = 0u64;
        for (i, &h) in detailed.outcome_hashes.as_ref().unwrap().iter().enumerate() {
            expected_hash ^= mix_run_hash(i as u64, 42u64.wrapping_add(i as u64), h);
        }
        assert_eq!(fast.aggregate_hash, expected_hash);
    }

    #[test]
    fn synthetic_rejects_invalid_unit_counts() {
        assert!(build_synthetic_matchup(0).is_err());
        assert!(build_synthetic_matchup(15).is_err());
        assert!(build_synthetic_matchup(1).is_ok());
        assert!(build_synthetic_matchup(14).is_ok());
    }

    #[test]
    fn batch_runner_handles_zero_runs() {
        let (template, registry, config) = build_synthetic_matchup(2).unwrap();
        let s0 = BatchRunner::run_range(&template, &registry, &config, 0, 0, false).unwrap();
        assert_eq!(s0.total_runs, 0);
        assert_eq!(s0.aggregate_hash, 0);
        assert!(s0.winners.is_none());

        let s1 = BatchRunner::run_seeds(&template, &registry, &config, &[], true).unwrap();
        assert_eq!(s1.total_runs, 0);
        assert_eq!(s1.winners.unwrap().len(), 0);
        assert_eq!(s1.outcome_hashes.unwrap().len(), 0);
    }

    #[test]
    fn compiled_s19_matchups_run_deterministically_through_batch_runner() {
        let s19_dir = repo_s19_dir();
        let compiler = SeasonCompiler::from_dir(&s19_dir).unwrap();
        let matchups_dir = s19_dir.join("matchups");

        for file in [
            "s19_stage4_fullboard.json",
            "s19_stage5_lategame_5cost.json",
            "s19_mirror_determinism.json",
            "s19_overtime_tank_clash.json",
        ] {
            let matchup = MatchupFile::load_from_file(matchups_dir.join(file)).unwrap();
            let compiled = compiler.compile_matchup(&matchup).unwrap();

            let r1 = BatchRunner::run_range(
                &compiled.snapshot,
                &compiled.registry,
                &compiled.config,
                64,
                compiled.seed,
                false,
            )
            .unwrap();
            let r2 = BatchRunner::run_range(
                &compiled.snapshot,
                &compiled.registry,
                &compiled.config,
                64,
                compiled.seed,
                true,
            )
            .unwrap();

            assert_eq!(r1.total_runs, 64, "{file}");
            assert_eq!(r1.blue_wins + r1.red_wins + r1.draws, 64, "{file}");
            assert_eq!(r1.aggregate_hash, r2.aggregate_hash, "{file}");
            assert_eq!(r1.blue_wins, r2.blue_wins, "{file}");
            assert_eq!(r1.red_wins, r2.red_wins, "{file}");
            assert_eq!(r1.draws, r2.draws, "{file}");
        }
    }

    #[test]
    fn g5_distribution_is_deterministic_and_matches_batch_runner() {
        let s19_dir = repo_s19_dir();
        let compiler = SeasonCompiler::from_dir(&s19_dir).unwrap();
        let matchup = MatchupFile::load_from_file(
            s19_dir.join("matchups").join("s19_stage4_fullboard.json"),
        )
        .unwrap();
        let compiled = compiler.compile_matchup(&matchup).unwrap();

        let batch = BatchRunner::run_range(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            128,
            compiled.seed,
            false,
        )
        .unwrap();
        let g5_a = BatchRunner::run_g5_distribution(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            &compiled.units_meta,
            128,
            compiled.seed,
        )
        .unwrap();
        let g5_b = BatchRunner::run_g5_distribution(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            &compiled.units_meta,
            128,
            compiled.seed,
        )
        .unwrap();

        assert_eq!(g5_a.total_runs, 128);
        assert_eq!(g5_a.blue_wins, batch.blue_wins);
        assert_eq!(g5_a.red_wins, batch.red_wins);
        assert_eq!(g5_a.draws, batch.draws);
        assert_eq!(g5_a.aggregate_hash, batch.aggregate_hash);
        assert_eq!(g5_a.aggregate_hash, g5_b.aggregate_hash);
        assert_eq!(g5_a.duration, g5_b.duration);
        assert_eq!(g5_a.blue_survivors, g5_b.blue_survivors);
        assert_eq!(g5_a.red_survivors, g5_b.red_survivors);
        assert_eq!(g5_a.blue_remaining_hp, g5_b.blue_remaining_hp);
        assert_eq!(g5_a.red_remaining_hp, g5_b.red_remaining_hp);
        assert_eq!(g5_a.unit_first_casts, g5_b.unit_first_casts);

        assert!((g5_a.blue_win_rate + g5_a.red_win_rate + g5_a.draw_rate - 1.0).abs() < 1e-12);
        assert!(g5_a.duration.p05 <= g5_a.duration.p50 && g5_a.duration.p50 <= g5_a.duration.p95);
        assert!(g5_a.duration.mean > 0.0);
        assert_eq!(g5_a.unit_first_casts.len(), compiled.units_meta.len());
        assert!(
            g5_a.unit_first_casts.iter().any(|u| u.cast_rate > 0.5 && u.mean_sec.is_some()),
            "expected units in S19 fullboard to cast spells"
        );
        for u in &g5_a.unit_first_casts {
            assert!((0.0..=1.0).contains(&u.cast_rate));
            if u.cast_rate > 0.0 {
                let p05 = u.p05_sec.unwrap();
                let p50 = u.p50_sec.unwrap();
                let p95 = u.p95_sec.unwrap();
                assert!(p05 <= p50 && p50 <= p95);
                assert!(u.mean_sec.unwrap() > 0.0);
                assert!(u.std_sec.unwrap() >= 0.0);
            } else {
                assert!(u.mean_sec.is_none());
                assert!(u.p50_sec.is_none());
            }
        }

        // Zero-run edge case
        let g5_zero = BatchRunner::run_g5_distribution(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            &compiled.units_meta,
            0,
            0,
        )
        .unwrap();
        assert_eq!(g5_zero.total_runs, 0);
        assert_eq!(g5_zero.aggregate_hash, 0);
        assert_eq!(g5_zero.unit_first_casts.len(), compiled.units_meta.len());
        assert!(g5_zero.unit_first_casts.iter().all(|u| u.mean_sec.is_none()));
    }

    #[test]
    fn with_config_overrides_matches_fresh_compile_for_stat_amp_scope() {
        let s19_dir = repo_s19_dir();
        let compiler = SeasonCompiler::from_dir(&s19_dir).unwrap();
        let mut matchup = MatchupFile::load_from_file(
            s19_dir.join("matchups").join("s19_stage4_fullboard.json"),
        )
        .unwrap();

        let base_compiled = Box::new(compiler.compile_matchup(&matchup).unwrap());
        let ovr = SimConfigOverrides {
            stat_amp_scope: Some(tft_schema::StatAmpScopeDef::BonusOnly),
            ..Default::default()
        };
        let overridden = Box::new(base_compiled.with_config_overrides(&ovr).unwrap());

        matchup.sim_config_overrides = Some(ovr);
        let fresh = Box::new(compiler.compile_matchup(&matchup).unwrap());

        assert_eq!(overridden.snapshot, fresh.snapshot);
        assert_eq!(overridden.config, fresh.config);

        let g5_ovr = BatchRunner::run_g5_distribution(
            &overridden.snapshot,
            &overridden.registry,
            &overridden.config,
            &overridden.units_meta,
            32,
            19101,
        )
        .unwrap();
        let g5_fresh = BatchRunner::run_g5_distribution(
            &fresh.snapshot,
            &fresh.registry,
            &fresh.config,
            &fresh.units_meta,
            32,
            19101,
        )
        .unwrap();
        assert_eq!(g5_ovr.aggregate_hash, g5_fresh.aggregate_hash);
        assert_eq!(g5_ovr.duration, g5_fresh.duration);
        assert_eq!(g5_ovr.unit_first_casts, g5_fresh.unit_first_casts);
    }

    #[test]
    fn telemetry_distribution_matches_sequential_bit_exact_and_conserves_damage_channels() {
        let s19_dir = repo_s19_dir();
        let compiler = SeasonCompiler::from_dir(&s19_dir).unwrap();
        let matchup = MatchupFile::load_from_file(
            s19_dir.join("matchups").join("s19_stage4_fullboard.json"),
        )
        .unwrap();
        let compiled = compiler.compile_matchup(&matchup).unwrap();

        let par = BatchRunner::run_telemetry_distribution(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            &compiled.units_meta,
            96,
            compiled.seed,
            true,
        )
        .unwrap();
        let seq = BatchRunner::run_telemetry_sequential(
            &compiled.snapshot,
            &compiled.registry,
            &compiled.config,
            &compiled.units_meta,
            96,
            compiled.seed,
            true,
        )
        .unwrap();

        assert_eq!(par.g5.aggregate_hash, seq.g5.aggregate_hash);
        assert_eq!(par.g5.duration, seq.g5.duration);
        assert_eq!(par.g5.unit_first_casts, seq.g5.unit_first_casts);
        assert_eq!(par.unit_telemetry, seq.unit_telemetry);
        assert_eq!(par.team_telemetry, seq.team_telemetry);

        let units = par.unit_telemetry.as_ref().unwrap();
        assert_eq!(units.len(), compiled.units_meta.len());
        let mut sum_blue_total = 0.0_f64;
        let mut sum_red_total = 0.0_f64;
        for u in units {
            let chan_sum = u.phy_dmg_mean + u.mag_dmg_mean + u.true_dmg_mean;
            let tol = 1e-4 * (1.0 + u.total_dmg_mean);
            assert!(
                (chan_sum - u.total_dmg_mean).abs() <= tol,
                "unit {} phy+mag+true ({chan_sum}) != total ({})",
                u.champion_id,
                u.total_dmg_mean
            );
            assert!(u.damage_blocked_mean >= 0.0);
            assert!(u.shield_absorbed_done_mean <= u.shielding_done_mean + 1e-2);
            assert!((0.0..=1.0).contains(&u.survival_rate));
            if u.team == "Blue" {
                sum_blue_total += u.total_dmg_mean;
            } else {
                sum_red_total += u.total_dmg_mean;
            }
        }
        let teams = par.team_telemetry.as_ref().unwrap();
        assert!((teams[0].total_dmg_mean - sum_blue_total).abs() <= 1e-3 * (1.0 + sum_blue_total));
        assert!((teams[1].total_dmg_mean - sum_red_total).abs() <= 1e-3 * (1.0 + sum_red_total));
        assert!(
            (teams[0].phy_dmg_mean + teams[0].mag_dmg_mean + teams[0].true_dmg_mean
                - teams[0].total_dmg_mean)
                .abs()
                <= 1e-3 * (1.0 + teams[0].total_dmg_mean)
        );
        assert!(teams[0].damage_blocked_mean > 0.0 && teams[1].damage_blocked_mean > 0.0);
    }
}
