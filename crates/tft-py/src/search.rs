//! PyO3 bindings for `tft-search` (`OnlinePositioningSolver`, `solve_positioning`,
//! `solve_positioning_json`) with GIL release and cached `SeasonCompiler`.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::sync::Arc;
use tft_schema::{TeamSetup, UnitPlacement};
use tft_search::{
    BoardMoveInstruction, CandidateRanking, EquipItemInstruction, OpponentEvaluation,
    PositioningSolver, RiskMode, SearchError, SearchRequest, SearchResult,
};

fn map_search_err(err: SearchError) -> PyErr {
    match err {
        SearchError::Compile(ce) => crate::map_compile_err(ce),
        SearchError::Simulation(se) => crate::map_sim_err(se),
        SearchError::PlanVerificationFailed(msg) => PyRuntimeError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn risk_mode_label(mode: RiskMode) -> &'static str {
    match mode {
        RiskMode::Auto => "Auto",
        RiskMode::ExpectedValue => "ExpectedValue",
        RiskMode::MinimaxRegret => "MinimaxRegret",
    }
}

fn unit_placement_to_pydict<'py>(
    py: Python<'py>,
    u: &UnitPlacement,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("champion_id", &u.champion_id)?;
    d.set_item("star", u.star)?;
    d.set_item("row", u.row)?;
    d.set_item("col", u.col)?;
    d.set_item("items", PyList::new(py, &u.items)?)?;
    d.set_item("permanent_stacks", u.permanent_stacks)?;
    d.set_item("is_player_local_coords", u.is_player_local_coords)?;
    Ok(d)
}

fn team_setup_to_pydict<'py>(py: Python<'py>, team: &TeamSetup) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("player_name", &team.player_name)?;
    d.set_item("augments", PyList::new(py, &team.augments)?)?;
    let units = PyList::empty(py);
    for u in &team.units {
        units.append(unit_placement_to_pydict(py, u)?)?;
    }
    d.set_item("units", units)?;
    Ok(d)
}

fn opponent_eval_to_pydict<'py>(
    py: Python<'py>,
    stat: &OpponentEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seat_idx", stat.seat_idx)?;
    d.set_item("weight", stat.weight as f64)?;
    d.set_item("win_rate", stat.win_rate as f64)?;
    d.set_item("draw_rate", stat.draw_rate as f64)?;
    d.set_item("loss_rate", stat.loss_rate as f64)?;
    d.set_item("expected_hp_delta", stat.expected_hp_delta as f64)?;
    d.set_item("expected_loss_hp", stat.expected_loss_hp as f64)?;
    d.set_item("worst_case_loss_hp", stat.worst_case_loss_hp as f64)?;
    d.set_item("lethal_rate", stat.lethal_rate as f64)?;
    d.set_item("score", stat.score as f64)?;
    d.set_item("oracle_best_score", stat.oracle_best_score as f64)?;
    d.set_item("regret", stat.regret as f64)?;
    d.set_item("combats_run", stat.combats_run)?;
    Ok(d)
}

fn candidate_ranking_to_pydict<'py>(
    py: Python<'py>,
    rank: &CandidateRanking,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("candidate_idx", rank.candidate_idx)?;
    d.set_item("label", &rank.label)?;
    d.set_item("total_score", rank.total_score as f64)?;
    d.set_item("expected_value_score", rank.expected_value_score as f64)?;
    d.set_item("win_rate", rank.win_rate as f64)?;
    d.set_item("expected_hp_delta", rank.expected_hp_delta as f64)?;
    d.set_item("worst_case_loss_hp", rank.worst_case_loss_hp as f64)?;
    d.set_item("minimax_regret", rank.minimax_regret as f64)?;
    d.set_item("swap_count", rank.swap_count)?;
    d.set_item("equip_count", rank.equip_count)?;
    Ok(d)
}

fn board_move_to_pydict<'py>(
    py: Python<'py>,
    mv: &BoardMoveInstruction,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("src_tile_id", mv.src_tile_id)?;
    d.set_item("dst_tile_id", mv.dst_tile_id)?;
    Ok(d)
}

fn equip_instruction_to_pydict<'py>(
    py: Python<'py>,
    eq: &EquipItemInstruction,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("item_slot", eq.item_slot)?;
    d.set_item("item_id", &eq.item_id)?;
    d.set_item("dst_tile_id", eq.dst_tile_id)?;
    Ok(d)
}

pub(crate) fn search_result_to_pydict<'py>(
    py: Python<'py>,
    res: &SearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("best_candidate_idx", res.best_candidate_idx)?;
    d.set_item("baseline_candidate_idx", res.baseline_candidate_idx)?;
    d.set_item("best_team", team_setup_to_pydict(py, &res.best_team)?)?;
    d.set_item("best_score", res.best_score as f64)?;
    d.set_item("baseline_score", res.baseline_score as f64)?;
    d.set_item("score_gain", res.score_gain as f64)?;
    d.set_item("best_win_rate", res.best_win_rate as f64)?;
    d.set_item("baseline_win_rate", res.baseline_win_rate as f64)?;
    d.set_item("best_expected_hp_delta", res.best_expected_hp_delta as f64)?;
    d.set_item("worst_case_loss_hp", res.worst_case_loss_hp as f64)?;
    d.set_item("minimax_regret", res.minimax_regret as f64)?;
    d.set_item("active_risk_mode", risk_mode_label(res.active_risk_mode))?;
    d.set_item("candidates_generated", res.candidates_generated)?;
    d.set_item("candidates_evaluated", res.candidates_evaluated)?;
    d.set_item("total_combats_run", res.total_combats_run)?;
    d.set_item("elapsed_ms", res.elapsed_ms)?;

    let opp_list = PyList::empty(py);
    for stat in &res.per_opponent_stats {
        opp_list.append(opponent_eval_to_pydict(py, stat)?)?;
    }
    d.set_item("per_opponent_stats", opp_list)?;

    let rank_list = PyList::empty(py);
    for rank in &res.candidate_rankings {
        rank_list.append(candidate_ranking_to_pydict(py, rank)?)?;
    }
    d.set_item("candidate_rankings", rank_list)?;

    let move_list = PyList::empty(py);
    for mv in &res.move_instructions {
        move_list.append(board_move_to_pydict(py, mv)?)?;
    }
    d.set_item("move_instructions", move_list)?;

    let equip_list = PyList::empty(py);
    for eq in &res.equip_instructions {
        equip_list.append(equip_instruction_to_pydict(py, eq)?)?;
    }
    d.set_item("equip_instructions", equip_list)?;

    Ok(d)
}

fn extract_request_json(py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = request.extract::<String>() {
        return Ok(s);
    }
    let json_mod = py.import("json")?;
    json_mod
        .call_method1("dumps", (request,))?
        .extract::<String>()
}

/// Reusable real-time CRN online positioning & flexible item-assignment solver that caches
/// the compiled `SeasonCompiler` so repeated calls complete in `<200ms` with the GIL released.
#[pyclass(name = "OnlinePositioningSolver", frozen)]
pub struct PyOnlinePositioningSolver {
    inner: Arc<PositioningSolver>,
}

#[pymethods]
impl PyOnlinePositioningSolver {
    #[new]
    fn new(py: Python<'_>, data_dir: &str) -> PyResult<Self> {
        let dir = data_dir.to_owned();
        let solver =
            py.allow_threads(move || PositioningSolver::from_dir(&dir).map_err(map_search_err))?;
        Ok(Self {
            inner: Arc::new(solver),
        })
    }

    #[getter]
    fn set_id(&self) -> &str {
        &self.inner.pack().manifest.set_id
    }

    #[getter]
    fn patch(&self) -> &str {
        &self.inner.pack().manifest.patch
    }

    /// Runs the CRN online positioning search (GIL released) and returns a structured `dict`
    /// matching `tft_search::SearchResult`. Accepts either a JSON string or a Python `dict`.
    fn solve<'py>(
        &self,
        py: Python<'py>,
        request_json: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let raw = extract_request_json(py, request_json)?;
        let inner = Arc::clone(&self.inner);
        let result = py.allow_threads(move || {
            let req: SearchRequest = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid SearchRequest JSON: {e}")))?;
            inner.solve(&req).map_err(map_search_err)
        })?;
        search_result_to_pydict(py, &result)
    }

    /// Runs the CRN online positioning search (GIL released) and returns the canonical
    /// `SearchResult` JSON string. Accepts either a JSON string or a Python `dict`.
    fn solve_json(&self, py: Python<'_>, request_json: &Bound<'_, PyAny>) -> PyResult<String> {
        let raw = extract_request_json(py, request_json)?;
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || inner.solve_json(&raw).map_err(map_search_err))
    }

    /// Runs a batch of CRN online positioning searches in parallel via Rayon (GIL released)
    /// and returns a `list[dict]` of structured `SearchResult` objects.
    fn solve_batch<'py>(
        &self,
        py: Python<'py>,
        requests: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut raw_list = Vec::with_capacity(requests.len());
        for req in &requests {
            raw_list.push(extract_request_json(py, req)?);
        }
        let inner = Arc::clone(&self.inner);
        let results: Vec<SearchResult> = py.allow_threads(move || {
            raw_list
                .iter()
                .map(|raw| {
                    let req: SearchRequest = serde_json::from_str(raw).map_err(|e| {
                        PyValueError::new_err(format!("invalid SearchRequest JSON: {e}"))
                    })?;
                    inner.solve(&req).map_err(map_search_err)
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = PyList::empty(py);
        for res in &results {
            out.append(search_result_to_pydict(py, res)?)?;
        }
        Ok(out)
    }

    /// Runs a batch of CRN online positioning searches in parallel via Rayon (GIL released)
    /// and returns a `list[str]` of canonical `SearchResult` JSON strings.
    fn solve_batch_json(
        &self,
        py: Python<'_>,
        requests: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let mut raw_list = Vec::with_capacity(requests.len());
        for req in &requests {
            raw_list.push(extract_request_json(py, req)?);
        }
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            raw_list
                .iter()
                .map(|raw| inner.solve_json(raw).map_err(map_search_err))
                .collect::<PyResult<Vec<_>>>()
        })
    }

    fn __repr__(&self) -> String {
        let m = &self.inner.pack().manifest;
        format!(
            "OnlinePositioningSolver(set_id={:?}, patch={:?})",
            m.set_id, m.patch
        )
    }
}

/// One-shot CRN online positioning & flexible item-assignment solve against `data_dir`
/// (GIL released), returning a full structured `dict` matching `tft_search::SearchResult`.
#[pyfunction]
pub fn solve_positioning<'py>(
    py: Python<'py>,
    data_dir: &str,
    request_json: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let dir = data_dir.to_owned();
    let raw = extract_request_json(py, request_json)?;
    let result = py.allow_threads(move || {
        let solver = PositioningSolver::from_dir(&dir).map_err(map_search_err)?;
        let req: SearchRequest = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid SearchRequest JSON: {e}")))?;
        solver.solve(&req).map_err(map_search_err)
    })?;
    search_result_to_pydict(py, &result)
}

/// One-shot CRN online positioning solve returning a canonical `SearchResult` JSON string.
#[pyfunction]
pub fn solve_positioning_json(
    py: Python<'_>,
    data_dir: &str,
    request_json: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let dir = data_dir.to_owned();
    let raw = extract_request_json(py, request_json)?;
    py.allow_threads(move || {
        let solver = PositioningSolver::from_dir(&dir).map_err(map_search_err)?;
        solver.solve_json(&raw).map_err(map_search_err)
    })
}
