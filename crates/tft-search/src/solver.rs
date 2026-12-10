//! Real-time CRN positioning & flexible item-assignment solver (`PositioningSolver`).

use crate::candidates::generate_candidates;
use crate::error::SearchError;
use crate::evaluator::{
    compile_bases_parallel, evaluate_candidate_chunk, stage_base_damage, PairAccum,
};
use crate::planner::{count_minimum_swaps, plan_board_actions};
use crate::types::{
    CandidateRanking, OpponentEvaluation, RiskMode, SearchRequest, SearchResult,
};
use std::path::Path;
use std::time::{Duration, Instant};
use tft_compiler::SeasonCompiler;
use tft_schema::SeasonDataPack;

/// Number of candidates evaluated per parallel chunk (chunk 0 = baseline + core tactical templates).
const CANDIDATE_CHUNK_SIZE: usize = 16;

/// Score tie tolerance below which fewer board swaps / lower candidate index breaks ties.
const SCORE_TIE_EPS: f32 = 1e-5;

/// Reusable real-time CRN positioning & flexible item-assignment solver backed by a validated
/// `SeasonCompiler`.
#[derive(Clone, Debug)]
pub struct PositioningSolver {
    compiler: SeasonCompiler,
}

impl PositioningSolver {
    /// Loads and validates a `SeasonDataPack` from `dir` (e.g. `data/s19_19.1b`) and creates a solver.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, SearchError> {
        let compiler = SeasonCompiler::from_dir(dir)?;
        Ok(Self { compiler })
    }

    /// Creates a solver from an in-memory `SeasonDataPack`.
    pub fn from_pack(pack: SeasonDataPack) -> Result<Self, SearchError> {
        let compiler = SeasonCompiler::new(pack)?;
        Ok(Self { compiler })
    }

    /// Creates a solver wrapping an existing validated `SeasonCompiler`.
    pub fn new(compiler: SeasonCompiler) -> Self {
        Self { compiler }
    }

    /// Returns a reference to the underlying `SeasonCompiler`.
    pub fn compiler(&self) -> &SeasonCompiler {
        &self.compiler
    }

    /// Returns a reference to the validated `SeasonDataPack`.
    pub fn pack(&self) -> &SeasonDataPack {
        self.compiler.pack()
    }

    /// Solves a JSON-serialized `SearchRequest` and returns a JSON-serialized `SearchResult`
    /// (convenient entry point for `tft-py` and CLI tooling).
    pub fn solve_json(&self, request_json: &str) -> Result<String, SearchError> {
        let request: SearchRequest = serde_json::from_str(request_json)
            .map_err(|e| SearchError::InvalidRequest(format!("invalid SearchRequest JSON: {e}")))?;
        let result = self.solve(&request)?;
        serde_json::to_string(&result)
            .map_err(|e| SearchError::InvalidRequest(format!("failed to serialize result: {e}")))
    }

    /// Runs the real-time CRN positioning & flexible item-assignment search for `request`.
    ///
    /// Guarantees:
    /// - Candidate 0 is ALWAYS the unmodified current board (`baseline_candidate_idx == 0`).
    /// - Every evaluated candidate runs against opponent `o` on the exact CRN seed sequence
    ///   `base_seed.wrapping_add(o * 10_000 + k)` (`k in 0..seeds_per_opponent`).
    /// - Respects `config.time_budget_ms` gracefully between candidate chunks (always completing
    ///   at least Chunk 0 containing baseline + core tactical templates).
    /// - Outputs a verified provably minimum-swap `move_instructions` + `equip_instructions` plan
    ///   that reproduces `best_team` identically on `request.blue_team`.
    pub fn solve(&self, request: &SearchRequest) -> Result<SearchResult, SearchError> {
        let started = Instant::now();
        let weights = validate_request_and_normalize_weights(request)?;

        let active_risk_mode = resolve_risk_mode(
            request.config.risk_mode,
            request.player_hp,
            request.config.low_hp_threshold,
        );
        let stage_base_dmg = stage_base_damage(self.pack(), request.stage);
        let player_hp_u32 = u32::from(request.player_hp);
        let seeds_per_opponent = request.config.seeds_per_opponent;
        let num_opps = request.opponents.len();

        // 1. Generate 1..=max_candidates legal, deduplicated tactical & item plans.
        let cand_set = generate_candidates(self.pack(), request)?;
        let candidates_generated = cand_set.candidates.len();

        // 2. Pre-compile base matchups for every `(item_config, opponent)` in parallel.
        let bases = compile_bases_parallel(
            &self.compiler,
            &cand_set.item_configs,
            &request.opponents,
            request.stage,
            request.config.base_seed,
            request.config.sim_config_overrides.as_ref(),
        )?;

        // 3. Evaluate candidates in parallel while honoring `time_budget_ms` gracefully.
        //    Always evaluate Chunk 0 (baseline + core templates); if plenty of budget remains,
        //    dispatch remaining candidates in one barrier-free Rayon batch to eliminate tail stalls!
        let budget = Duration::from_millis(request.config.time_budget_ms);
        let mut all_pair_accums: Vec<PairAccum> =
            Vec::with_capacity(candidates_generated * num_opps);
        let mut candidates_evaluated: usize = 0;

        let mut chunk_start = 0usize;
        while chunk_start < candidates_generated {
            let elapsed = started.elapsed();
            if chunk_start > 0 && request.config.time_budget_ms > 0 && elapsed >= budget {
                break;
            }
            let chunk_size = if chunk_start == 0 {
                CANDIDATE_CHUNK_SIZE
            } else if request.config.time_budget_ms == 0 {
                candidates_generated - chunk_start
            } else {
                // Estimate per-candidate wall time and fit remaining work cleanly inside budget.
                let rem_cands = candidates_generated - chunk_start;
                let per_cand_ns = (elapsed.as_nanos() / (chunk_start as u128).max(1)).max(1);
                let rem_budget_ns = budget.saturating_sub(elapsed).as_nanos();
                let est_rem_ns = per_cand_ns.saturating_mul(rem_cands as u128);
                if est_rem_ns.saturating_mul(5) <= rem_budget_ns.saturating_mul(4) {
                    // Plenty of headroom: dispatch all remaining candidates in one barrier-free batch.
                    rem_cands
                } else {
                    let est_fit = (rem_budget_ns / per_cand_ns) as usize;
                    if est_fit == 0 {
                        break;
                    }
                    est_fit.min(CANDIDATE_CHUNK_SIZE).min(rem_cands)
                }
            };
            let chunk_end = (chunk_start + chunk_size).min(candidates_generated);
            let chunk_accums = evaluate_candidate_chunk(
                &self.compiler,
                &bases,
                &cand_set.candidates[chunk_start..chunk_end],
                &request.opponents,
                request.stage,
                stage_base_dmg,
                player_hp_u32,
                seeds_per_opponent,
                request.config.base_seed,
                request.config.sim_config_overrides.as_ref(),
            )?;
            all_pair_accums.extend(chunk_accums);
            candidates_evaluated = chunk_end;
            chunk_start = chunk_end;
        }

        // 4. Compute per-(candidate, opponent) metrics and oracle-best scores per opponent.
        let mut per_cand_opp: Vec<Vec<RawOppMetrics>> = Vec::with_capacity(candidates_evaluated);
        let mut oracle_best = vec![f32::NEG_INFINITY; num_opps];
        let mut total_combats_run: usize = 0;

        for c in 0..candidates_evaluated {
            let mut row = Vec::with_capacity(num_opps);
            for (o, &w) in weights.iter().enumerate() {
                let acc = all_pair_accums[c * num_opps + o];
                total_combats_run += acc.combats_run as usize;
                let inv_n = if acc.combats_run > 0 {
                    1.0 / (acc.combats_run as f32)
                } else {
                    0.0
                };
                let win_rate = (acc.blue_wins as f32) * inv_n;
                let draw_rate = (acc.draws as f32) * inv_n;
                let loss_rate = (acc.red_wins as f32) * inv_n;
                let expected_hp_delta = (acc.sum_hp_delta as f32) * inv_n;
                let expected_loss_hp = (acc.sum_loss_hp as f32) * inv_n;
                let worst_case_loss_hp = acc.max_loss_hp as f32;
                let lethal_rate = (acc.lethal_count as f32) * inv_n;
                let score = win_rate * 20.0 + expected_hp_delta;

                if score > oracle_best[o] {
                    oracle_best[o] = score;
                }
                row.push(RawOppMetrics {
                    seat_idx: request.opponents[o].seat_idx,
                    weight: w,
                    win_rate,
                    draw_rate,
                    loss_rate,
                    expected_hp_delta,
                    expected_loss_hp,
                    worst_case_loss_hp,
                    lethal_rate,
                    score,
                    combats_run: acc.combats_run as usize,
                });
            }
            per_cand_opp.push(row);
        }

        // 5. Score every evaluated candidate under the active risk mode and compute swap counts.
        let mut rankings: Vec<CandidateRanking> = Vec::with_capacity(candidates_evaluated);
        let player_hp_f = f32::from(request.player_hp);

        for c in 0..candidates_evaluated {
            let opp_metrics = &per_cand_opp[c];
            let mut ev_score = 0.0_f32;
            let mut weighted_win_rate = 0.0_f32;
            let mut weighted_hp_delta = 0.0_f32;
            let mut worst_case_loss_hp = 0.0_f32;
            let mut minimax_regret = 0.0_f32;
            let mut weighted_lethal_prob = 0.0_f32;
            let mut max_lethal_prob = 0.0_f32;

            for (o, m) in opp_metrics.iter().enumerate() {
                ev_score += m.weight * m.score;
                weighted_win_rate += m.weight * m.win_rate;
                weighted_hp_delta += m.weight * m.expected_hp_delta;
                if m.worst_case_loss_hp > worst_case_loss_hp {
                    worst_case_loss_hp = m.worst_case_loss_hp;
                }
                let regret = (oracle_best[o] - m.score).max(0.0);
                if regret > minimax_regret {
                    minimax_regret = regret;
                }
                weighted_lethal_prob += m.weight * m.lethal_rate;
                if m.lethal_rate > max_lethal_prob {
                    max_lethal_prob = m.lethal_rate;
                }
            }

            let total_score = match active_risk_mode {
                RiskMode::ExpectedValue | RiskMode::Auto => ev_score,
                RiskMode::MinimaxRegret => {
                    let worst_lethal_flag = if worst_case_loss_hp >= player_hp_f {
                        1.0_f32
                    } else {
                        0.0_f32
                    };
                    let lethal_excess = (worst_case_loss_hp - player_hp_f).max(0.0);
                    let lethal_penalty = worst_lethal_flag * 25.0
                        + weighted_lethal_prob * 60.0
                        + max_lethal_prob * 35.0
                        + lethal_excess * 2.5
                        + worst_case_loss_hp * 0.5;
                    -minimax_regret * 1.5 - lethal_penalty + 0.35 * ev_score
                }
            };

            let swap_count = count_minimum_swaps(
                &request.blue_team,
                &cand_set.candidates[c].team,
                &cand_set.candidates[c].item_assignments,
            )?;
            let equip_count = cand_set.candidates[c].item_assignments.len();

            rankings.push(CandidateRanking {
                candidate_idx: c,
                label: cand_set.candidates[c].label.clone(),
                total_score,
                expected_value_score: ev_score,
                win_rate: weighted_win_rate,
                expected_hp_delta: weighted_hp_delta,
                worst_case_loss_hp,
                minimax_regret,
                swap_count,
                equip_count,
            });
        }

        let baseline_ranking = rankings[0].clone();

        // Sort best-first: highest `total_score`, tie-breaking by fewest total actions then lowest idx.
        rankings.sort_by(|a, b| {
            let diff = b.total_score - a.total_score;
            if diff.abs() > SCORE_TIE_EPS {
                b.total_score.total_cmp(&a.total_score)
            } else {
                (a.swap_count + a.equip_count)
                    .cmp(&(b.swap_count + b.equip_count))
                    .then_with(|| b.expected_value_score.total_cmp(&a.expected_value_score))
                    .then_with(|| a.candidate_idx.cmp(&b.candidate_idx))
            }
        });

        let best = &rankings[0];
        let best_idx = best.candidate_idx;
        let best_cand = &cand_set.candidates[best_idx];

        // 6. Generate & self-verify exact minimum-swap + equip action plan for `best_cand`.
        let (move_instructions, equip_instructions) = plan_board_actions(
            &request.blue_team,
            &best_cand.team,
            &best_cand.item_assignments,
        )?;

        let per_opponent_stats: Vec<OpponentEvaluation> = per_cand_opp[best_idx]
            .iter()
            .enumerate()
            .map(|(o, m)| OpponentEvaluation {
                seat_idx: m.seat_idx,
                weight: m.weight,
                win_rate: m.win_rate,
                draw_rate: m.draw_rate,
                loss_rate: m.loss_rate,
                expected_hp_delta: m.expected_hp_delta,
                expected_loss_hp: m.expected_loss_hp,
                worst_case_loss_hp: m.worst_case_loss_hp,
                lethal_rate: m.lethal_rate,
                score: m.score,
                oracle_best_score: oracle_best[o],
                regret: (oracle_best[o] - m.score).max(0.0),
                combats_run: m.combats_run,
            })
            .collect();

        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

        Ok(SearchResult {
            best_candidate_idx: best_idx,
            baseline_candidate_idx: 0,
            best_team: best_cand.team.clone(),
            best_score: best.total_score,
            baseline_score: baseline_ranking.total_score,
            score_gain: best.total_score - baseline_ranking.total_score,
            best_win_rate: best.win_rate,
            baseline_win_rate: baseline_ranking.win_rate,
            best_expected_hp_delta: best.expected_hp_delta,
            worst_case_loss_hp: best.worst_case_loss_hp,
            minimax_regret: best.minimax_regret,
            active_risk_mode,
            candidates_generated,
            candidates_evaluated,
            total_combats_run,
            elapsed_ms,
            per_opponent_stats,
            candidate_rankings: rankings,
            move_instructions,
            equip_instructions,
        })
    }
}

#[derive(Copy, Clone, Debug)]
struct RawOppMetrics {
    seat_idx: u8,
    weight: f32,
    win_rate: f32,
    draw_rate: f32,
    loss_rate: f32,
    expected_hp_delta: f32,
    expected_loss_hp: f32,
    worst_case_loss_hp: f32,
    lethal_rate: f32,
    score: f32,
    combats_run: usize,
}

/// Resolves `RiskMode::Auto` into either `MinimaxRegret` (when `player_hp <= low_hp_threshold`)
/// or `ExpectedValue`.
#[inline]
pub const fn resolve_risk_mode(mode: RiskMode, player_hp: u8, low_hp_threshold: u8) -> RiskMode {
    match mode {
        RiskMode::Auto => {
            if player_hp <= low_hp_threshold {
                RiskMode::MinimaxRegret
            } else {
                RiskMode::ExpectedValue
            }
        }
        other => other,
    }
}

fn validate_request_and_normalize_weights(request: &SearchRequest) -> Result<Vec<f32>, SearchError> {
    if request.blue_team.units.is_empty() {
        return Err(SearchError::InvalidRequest(
            "blue_team must contain at least one unit".to_string(),
        ));
    }
    if request.opponents.is_empty() {
        return Err(SearchError::InvalidRequest(
            "opponents must contain at least one OpponentCandidate".to_string(),
        ));
    }
    if request.config.seeds_per_opponent == 0 {
        return Err(SearchError::InvalidRequest(
            "config.seeds_per_opponent must be >= 1".to_string(),
        ));
    }
    if request.config.max_candidates == 0 {
        return Err(SearchError::InvalidRequest(
            "config.max_candidates must be >= 1".to_string(),
        ));
    }

    let mut weight_sum = 0.0_f64;
    for (idx, opp) in request.opponents.iter().enumerate() {
        if opp.team.units.is_empty() {
            return Err(SearchError::InvalidRequest(format!(
                "opponent[{idx}] (seat {}) has no units",
                opp.seat_idx
            )));
        }
        if !opp.weight.is_finite() || opp.weight < 0.0 {
            return Err(SearchError::InvalidRequest(format!(
                "opponent[{idx}] weight must be finite and >= 0 (got {})",
                opp.weight
            )));
        }
        weight_sum += opp.weight as f64;
    }

    if weight_sum <= 0.0 {
        return Err(SearchError::InvalidRequest(
            "sum of opponent weights must be > 0".to_string(),
        ));
    }

    Ok(request
        .opponents
        .iter()
        .map(|o| (o.weight as f64 / weight_sum) as f32)
        .collect())
}
