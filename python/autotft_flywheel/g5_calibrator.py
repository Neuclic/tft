"""G5 1,000-Seed Reality Alignment Engine, 9-Switch `SimConfig` Auto-Calibrator,
OOD Divergence Detector, and Dual-Track `web-replay` Exporter (PLAN_v3.0 §9, §10).

All statistics (mean, std, quantiles, Wilson binomial CI, Brier score, clipped
log-likelihood, MAE/RMSE, z-scores) are implemented in pure Python 3.11 stdlib
(`math` / `statistics`) with zero external dependencies.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from .g5_models import (
    CombatGroundTruth,
    G5CalibrationReport,
    G5DivergenceTicket,
    G5MatchupEvaluation,
    ObservedCombatOutcome,
    QuantileSummary,
    SimDistribution,
    SwitchCalibrationResult,
    SwitchCandidateScore,
    UnitFirstCastAlignment,
    UnitFirstCastSim,
    UnitFirstCastTruth,
)
from .g5_probes import (
    OodBugSpec,
    SwitchProbeSpec,
    apply_switch_value,
    build_all_9_switch_probes,
    create_ood_perturbed_datapack,
    create_range_boundary_overlay_pack,
    create_vulnerability_overlay_pack,
    default_sim_config_overrides,
    find_vulnerability_champions,
)
from .research_memory import utc_now_iso

# ---------------------------------------------------------------------------
# `tft_py` dynamic loader (with optional dependency injection for unit tests)
# ---------------------------------------------------------------------------


def import_tft_py() -> Any:
    """Imports the compiled Rust PyO3 `tft_py` extension from `crates/tft-py/python`."""
    try:
        import tft_py  # type: ignore

        return tft_py
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        pyd_dir = repo_root / "crates" / "tft-py" / "python"
        if str(pyd_dir) not in sys.path:
            sys.path.insert(0, str(pyd_dir))
        import tft_py  # type: ignore

        return tft_py


# ---------------------------------------------------------------------------
# Pure-Python Statistical Engine (stdlib `math` / `statistics` only)
# ---------------------------------------------------------------------------


def wilson_score_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Exact Wilson score binomial confidence interval `(lower, upper)` in `[0, 1]`."""
    if total <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    lo = 0.0 if k == 0 else max(0.0, center - half_width)
    hi = 1.0 if k == int(total) else min(1.0, center + half_width)
    return (lo, hi)


def brier_score_3way(
    observed_winner: str,
    p_blue: float,
    p_red: float,
    p_draw: float,
) -> float:
    """Multi-class Brier score over `{Blue, Red, Draw}` in `[0, 2]` (lower is better)."""
    y_b = 1.0 if observed_winner == "Blue" else 0.0
    y_r = 1.0 if observed_winner == "Red" else 0.0
    y_d = 1.0 if observed_winner == "Draw" else 0.0
    return (y_b - p_blue) ** 2 + (y_r - p_red) ** 2 + (y_d - p_draw) ** 2


def clipped_log_likelihood(prob: float, eps: float = 1e-6) -> float:
    """Numerically safe natural log-likelihood `ln(clip(prob, eps, 1.0))`."""
    clamped = max(eps, min(1.0, float(prob)))
    return math.log(clamped)


def interval_contains(
    value: float,
    low: float,
    high: float,
    margin: float = 0.0,
) -> bool:
    """Returns True when `value` lies within `[low - margin, high + margin]`."""
    lo = min(low, high) - abs(margin)
    hi = max(low, high) + abs(margin)
    return lo <= value <= hi


def z_score(
    value: float,
    mean: float,
    std: float,
    floor_std: float = 1e-3,
) -> float:
    """Absolute standardized residual `|value - mean| / max(std, floor_std)`."""
    return abs(float(value) - float(mean)) / max(float(std), float(floor_std))


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def compute_quantiles(values: Sequence[float]) -> QuantileSummary:
    """Pure-Python mean, population std, and linear-interpolated `(p05, p50, p95)`."""
    if not values:
        return QuantileSummary(mean=0.0, std=0.0, p05=0.0, p50=0.0, p95=0.0)
    floats = [float(v) for v in values]
    mean_v = statistics.fmean(floats)
    std_v = statistics.pstdev(floats) if len(floats) > 1 else 0.0
    ordered = sorted(floats)
    return QuantileSummary(
        mean=mean_v,
        std=std_v,
        p05=_linear_quantile(ordered, 0.05),
        p50=_linear_quantile(ordered, 0.50),
        p95=_linear_quantile(ordered, 0.95),
    )


def compute_mae(errors: Sequence[float]) -> float:
    if not errors:
        return 0.0
    return statistics.fmean(abs(float(e)) for e in errors)


def compute_rmse(errors: Sequence[float]) -> float:
    if not errors:
        return 0.0
    return math.sqrt(statistics.fmean(float(e) * float(e) for e in errors))


# ---------------------------------------------------------------------------
# Alignment Thresholds & Evaluation Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class G5AlignmentThresholds:
    """Tolerances separating normal 1080p visual + single-seed sampling noise from OOD bugs."""

    min_winner_prob: float = 0.02
    min_winner_wilson_upper: float = 0.025
    first_cast_ci_margin_sec: float = 0.12
    duration_ci_margin_sec: float = 0.35
    survivor_ci_margin: float = 0.5
    hp_ci_margin_abs: float = 120.0
    hp_ci_margin_rel: float = 0.05
    # Strict Tier-1 single-combat OOD triggers (Chebyshev/Bonferroni-safe against
    # non-Gaussian zero-inflated HP & rare pathing branches across 10k+ unit observations)
    ood_winner_prob_hard: float = 0.0005  # 0/1000 impossible outcome
    ood_first_cast_abs_err_sec: float = 1.50
    ood_first_cast_margin_sec: float = 0.50
    ood_first_cast_z: float = 10.0
    ood_multi_unit_cast_abs_err_sec: float = 0.55
    ood_multi_unit_cast_z: float = 4.5
    ood_hp_abs_err: float = 500.0
    ood_hp_z: float = 8.0
    ood_duration_abs_err_sec: float = 4.0
    ood_duration_z: float = 8.0
    # Tier-2 corpus-level systematic champion drift triggers (catches subtle patch bugs!)
    systematic_min_samples: int = 10
    systematic_cast_bias_sec: float = 0.25
    systematic_cast_t_stat: float = 4.0
    systematic_cast_ci_min: float = 0.75


DEFAULT_THRESHOLDS = G5AlignmentThresholds()


def _match_unit_cast_sim(
    truth_cast: UnitFirstCastTruth,
    sim_casts: list[UnitFirstCastSim],
    used_indices: set[int],
) -> Optional[UnitFirstCastSim]:
    """Matches an observed unit cast to its corresponding simulated unit entry.

    Matches first by exact `(unit_id, team, champion_id)`, then by `(unit_id, champion_id)`,
    then by first unused `(team, champion_id)` (robust against bench/board reordering).
    """
    for idx, sim_u in enumerate(sim_casts):
        if idx in used_indices:
            continue
        if (
            sim_u.unit_id == truth_cast.unit_id
            and sim_u.team == truth_cast.team
            and sim_u.champion_id == truth_cast.champion_id
        ):
            used_indices.add(idx)
            return sim_u

    for idx, sim_u in enumerate(sim_casts):
        if idx in used_indices:
            continue
        if sim_u.unit_id == truth_cast.unit_id and sim_u.champion_id == truth_cast.champion_id:
            used_indices.add(idx)
            return sim_u

    for idx, sim_u in enumerate(sim_casts):
        if idx in used_indices:
            continue
        if sim_u.team == truth_cast.team and sim_u.champion_id == truth_cast.champion_id:
            used_indices.add(idx)
            return sim_u

    return None


def _evaluate_first_cast_alignment(
    observed_casts: list[UnitFirstCastTruth],
    sim_casts: list[UnitFirstCastSim],
    thresholds: G5AlignmentThresholds,
) -> tuple[list[UnitFirstCastAlignment], int, int, Optional[float], list[str]]:
    alignments: list[UnitFirstCastAlignment] = []
    abs_errors: list[float] = []
    compared_count = 0
    within_ci_count = 0
    ood_reasons: list[str] = []
    used_indices: set[int] = set()

    for obs in observed_casts:
        sim_u = _match_unit_cast_sim(obs, sim_casts, used_indices)
        if sim_u is None:
            continue

        if obs.first_cast_sec is None:
            # Observed unit never cast. Consistent unless simulator ALWAYS casts (rate >= 0.98).
            if sim_u.cast_rate <= 0.95:
                within = True
                severe = False
                reason = "neither_cast_or_plausible_no_cast"
            elif sim_u.cast_rate >= 0.995:
                within = False
                severe = True
                reason = f"missed_guaranteed_cast(sim_cast_rate={sim_u.cast_rate:.3f})"
                ood_reasons.append(
                    f"Unit {obs.champion_id} ({obs.team}#{obs.unit_id}) never cast, "
                    f"but sim cast_rate={sim_u.cast_rate:.3f} (mean={sim_u.mean_sec})"
                )
            else:
                within = False
                severe = False
                reason = f"unobserved_cast_high_sim_rate({sim_u.cast_rate:.3f})"

            compared_count += 1
            if within:
                within_ci_count += 1
            alignments.append(
                UnitFirstCastAlignment(
                    unit_id=obs.unit_id,
                    team=obs.team,
                    champion_id=obs.champion_id,
                    observed_sec=None,
                    sim_cast_rate=sim_u.cast_rate,
                    sim_mean_sec=sim_u.mean_sec,
                    sim_std_sec=sim_u.std_sec,
                    sim_p05_sec=sim_u.p05_sec,
                    sim_p50_sec=sim_u.p50_sec,
                    sim_p95_sec=sim_u.p95_sec,
                    abs_error_sec=None,
                    z_score=None,
                    within_ci=within,
                    severe_drift=severe,
                    reason=reason,
                )
            )
            continue

        # Observed unit cast at `obs.first_cast_sec`.
        if sim_u.mean_sec is None or sim_u.p05_sec is None or sim_u.p95_sec is None:
            compared_count += 1
            severe = sim_u.cast_rate == 0.0
            reason = f"observed_cast_when_sim_never_casts(obs={obs.first_cast_sec:.3f}s)"
            if severe:
                ood_reasons.append(
                    f"Unit {obs.champion_id} ({obs.team}#{obs.unit_id}) cast at "
                    f"{obs.first_cast_sec:.2f}s, but sim cast_rate=0.000"
                )
            alignments.append(
                UnitFirstCastAlignment(
                    unit_id=obs.unit_id,
                    team=obs.team,
                    champion_id=obs.champion_id,
                    observed_sec=obs.first_cast_sec,
                    sim_cast_rate=sim_u.cast_rate,
                    sim_mean_sec=None,
                    sim_std_sec=None,
                    sim_p05_sec=None,
                    sim_p50_sec=None,
                    sim_p95_sec=None,
                    abs_error_sec=None,
                    z_score=None,
                    within_ci=False,
                    severe_drift=severe,
                    reason=reason,
                )
            )
            continue

        compared_count += 1
        err = abs(obs.first_cast_sec - sim_u.mean_sec)
        abs_errors.append(err)
        sim_std = sim_u.std_sec if sim_u.std_sec is not None else 0.0
        z_val = z_score(obs.first_cast_sec, sim_u.mean_sec, sim_std, floor_std=0.05)

        within = interval_contains(
            obs.first_cast_sec,
            sim_u.p05_sec,
            sim_u.p95_sec,
            margin=thresholds.first_cast_ci_margin_sec,
        )
        outside_wide = not interval_contains(
            obs.first_cast_sec,
            sim_u.p05_sec,
            sim_u.p95_sec,
            margin=thresholds.ood_first_cast_margin_sec,
        )
        severe = (
            outside_wide
            and err >= thresholds.ood_first_cast_abs_err_sec
            and z_val >= thresholds.ood_first_cast_z
        )
        if within:
            within_ci_count += 1
            reason = "within_ci"
        elif severe:
            reason = (
                f"severe_first_cast_drift(obs={obs.first_cast_sec:.3f}s, "
                f"sim=[{sim_u.p05_sec:.3f},{sim_u.p95_sec:.3f}], z={z_val:.2f})"
            )
            ood_reasons.append(
                f"First-cast drift on {obs.champion_id} ({obs.team}#{obs.unit_id}): "
                f"obs={obs.first_cast_sec:.2f}s vs sim mean={sim_u.mean_sec:.2f}s "
                f"[{sim_u.p05_sec:.2f}s, {sim_u.p95_sec:.2f}s] (z={z_val:.1f})"
            )
        else:
            reason = (
                f"outside_p05_p95(obs={obs.first_cast_sec:.3f}s, "
                f"sim=[{sim_u.p05_sec:.3f},{sim_u.p95_sec:.3f}])"
            )

        alignments.append(
            UnitFirstCastAlignment(
                unit_id=obs.unit_id,
                team=obs.team,
                champion_id=obs.champion_id,
                observed_sec=obs.first_cast_sec,
                sim_cast_rate=sim_u.cast_rate,
                sim_mean_sec=sim_u.mean_sec,
                sim_std_sec=sim_u.std_sec,
                sim_p05_sec=sim_u.p05_sec,
                sim_p50_sec=sim_u.p50_sec,
                sim_p95_sec=sim_u.p95_sec,
                abs_error_sec=err,
                z_score=z_val,
                within_ci=within,
                severe_drift=severe,
                reason=reason,
            )
        )

    # Also catch multi-unit correlated first-cast drift within the same combat (e.g. global dt/AS bug)
    if not ood_reasons:
        moderate_drifters = [
            a
            for a in alignments
            if (not a.within_ci)
            and a.abs_error_sec is not None
            and a.z_score is not None
            and a.abs_error_sec >= thresholds.ood_multi_unit_cast_abs_err_sec
            and a.z_score >= thresholds.ood_multi_unit_cast_z
        ]
        if len(moderate_drifters) >= 2:
            for a in moderate_drifters:
                a.severe_drift = True
            names = ", ".join(
                f"{a.champion_id}(err={a.abs_error_sec:.2f}s,z={a.z_score:.1f})"
                for a in moderate_drifters[:3]
            )
            ood_reasons.append(f"Correlated multi-unit first-cast drift: {names}")

    mae = compute_mae(abs_errors) if abs_errors else None
    return alignments, compared_count, within_ci_count, mae, ood_reasons


def evaluate_distribution_against_truth(
    truth: CombatGroundTruth,
    sim_dist: SimDistribution,
    thresholds: G5AlignmentThresholds = DEFAULT_THRESHOLDS,
) -> G5MatchupEvaluation:
    """Evaluates a precomputed `SimDistribution` against a `CombatGroundTruth` record."""
    obs = truth.observed
    win_count = sim_dist.win_count_for(obs.winner)
    obs_prob = sim_dist.win_rate_for(obs.winner)
    wilson_lo, wilson_hi = wilson_score_interval(win_count, sim_dist.total_runs)
    brier = brier_score_3way(
        obs.winner,
        sim_dist.blue_win_rate,
        sim_dist.red_win_rate,
        sim_dist.draw_rate,
    )
    ll = clipped_log_likelihood(obs_prob)

    winner_consistent = (
        obs_prob >= thresholds.min_winner_prob
        or wilson_hi >= thresholds.min_winner_wilson_upper
    )

    # Duration containment
    dur_within = interval_contains(
        obs.duration_sec,
        sim_dist.duration.p05,
        sim_dist.duration.p95,
        margin=thresholds.duration_ci_margin_sec,
    )
    dur_err = abs(obs.duration_sec - sim_dist.duration.mean)
    dur_z = z_score(obs.duration_sec, sim_dist.duration.mean, sim_dist.duration.std, floor_std=0.25)

    # Surviving non-summon unit counts
    obs_b_surv, obs_r_surv = obs.surviving_non_summon_count
    b_surv_ok = interval_contains(
        float(obs_b_surv),
        sim_dist.blue_survivors.p05,
        sim_dist.blue_survivors.p95,
        margin=thresholds.survivor_ci_margin,
    )
    r_surv_ok = interval_contains(
        float(obs_r_surv),
        sim_dist.red_survivors.p05,
        sim_dist.red_survivors.p95,
        margin=thresholds.survivor_ci_margin,
    )
    survivors_consistent = b_surv_ok and r_surv_ok

    # Remaining HP containment
    b_hp_margin = max(
        thresholds.hp_ci_margin_abs,
        thresholds.hp_ci_margin_rel * max(obs.blue_remaining_hp, sim_dist.blue_remaining_hp.p95, 1.0),
    )
    r_hp_margin = max(
        thresholds.hp_ci_margin_abs,
        thresholds.hp_ci_margin_rel * max(obs.red_remaining_hp, sim_dist.red_remaining_hp.p95, 1.0),
    )
    b_hp_ok = interval_contains(
        obs.blue_remaining_hp,
        sim_dist.blue_remaining_hp.p05,
        sim_dist.blue_remaining_hp.p95,
        margin=b_hp_margin,
    )
    r_hp_ok = interval_contains(
        obs.red_remaining_hp,
        sim_dist.red_remaining_hp.p05,
        sim_dist.red_remaining_hp.p95,
        margin=r_hp_margin,
    )
    remaining_hp_consistent = b_hp_ok and r_hp_ok

    b_hp_err = abs(obs.blue_remaining_hp - sim_dist.blue_remaining_hp.mean)
    r_hp_err = abs(obs.red_remaining_hp - sim_dist.red_remaining_hp.mean)
    hp_mae = 0.5 * (b_hp_err + r_hp_err)
    b_hp_z = z_score(
        obs.blue_remaining_hp,
        sim_dist.blue_remaining_hp.mean,
        sim_dist.blue_remaining_hp.std,
        floor_std=100.0,
    )
    r_hp_z = z_score(
        obs.red_remaining_hp,
        sim_dist.red_remaining_hp.mean,
        sim_dist.red_remaining_hp.std,
        floor_std=100.0,
    )
    hp_max_z = max(b_hp_z, r_hp_z)

    # First-cast timestamp alignment
    fc_alignments, fc_compared, fc_within, fc_mae, fc_ood_reasons = _evaluate_first_cast_alignment(
        obs.unit_first_casts,
        sim_dist.unit_first_casts,
        thresholds,
    )
    fc_ci_rate = (fc_within / fc_compared) if fc_compared > 0 else 1.0

    # OOD decision logic (Tier-1 single-combat statistically unambiguous divergence)
    ood_reasons: list[str] = []
    winner_ood = obs_prob <= thresholds.ood_winner_prob_hard and (
        max(b_hp_err, r_hp_err) >= 150.0 or not survivors_consistent or dur_err >= 0.5
    )
    if winner_ood:
        ood_reasons.append(
            f"Winner OOD: observed {obs.winner}, simulated P({obs.winner})="
            f"{obs_prob:.4f} ({win_count}/{sim_dist.total_runs}, Wilson 95% CI "
            f"[{wilson_lo:.4f}, {wilson_hi:.4f}])"
        )

    ood_reasons.extend(fc_ood_reasons)

    # Zero-inflated HP guard: only flag standalone HP OOD when winner was expected (p >= 0.50)
    # or winner itself was OOD, preventing false alarms on valid underdog upsets.
    if (
        (winner_ood or obs_prob >= 0.50)
        and (not remaining_hp_consistent)
        and max(b_hp_err, r_hp_err) >= thresholds.ood_hp_abs_err
        and hp_max_z >= thresholds.ood_hp_z
    ):
        ood_reasons.append(
            f"Remaining HP OOD: obs=({obs.blue_remaining_hp:.0f}, {obs.red_remaining_hp:.0f}) vs "
            f"sim mean=({sim_dist.blue_remaining_hp.mean:.0f}, {sim_dist.red_remaining_hp.mean:.0f}) "
            f"(max_z={hp_max_z:.1f})"
        )

    if (
        (not dur_within)
        and dur_err >= thresholds.ood_duration_abs_err_sec
        and dur_z >= thresholds.ood_duration_z
    ):
        ood_reasons.append(
            f"Duration OOD: obs={obs.duration_sec:.2f}s vs sim mean={sim_dist.duration.mean:.2f}s "
            f"[{sim_dist.duration.p05:.2f}s, {sim_dist.duration.p95:.2f}s] (z={dur_z:.1f})"
        )

    champs, items, augments = truth.involved_entities()

    return G5MatchupEvaluation(
        combat_id=truth.combat_id,
        game_id=truth.game_id,
        stage_round=truth.stage_round,
        num_runs=sim_dist.total_runs,
        observed_winner=obs.winner,
        observed_winner_prob=obs_prob,
        winner_wilson_ci=(wilson_lo, wilson_hi),
        brier_score=brier,
        log_likelihood=ll,
        winner_consistent=winner_consistent,
        duration_within_ci=dur_within,
        duration_error_sec=dur_err,
        duration_z_score=dur_z,
        blue_survivors_within_ci=b_surv_ok,
        red_survivors_within_ci=r_surv_ok,
        survivors_consistent=survivors_consistent,
        blue_hp_within_ci=b_hp_ok,
        red_hp_within_ci=r_hp_ok,
        remaining_hp_consistent=remaining_hp_consistent,
        hp_mae=hp_mae,
        hp_max_z_score=hp_max_z,
        first_cast_alignments=fc_alignments,
        first_cast_compared_count=fc_compared,
        first_cast_within_ci_count=fc_within,
        first_cast_ci_rate=fc_ci_rate,
        first_cast_mae_sec=fc_mae,
        is_ood=len(ood_reasons) > 0,
        ood_reasons=ood_reasons,
        sim_distribution=sim_dist,
        observed_outcome=obs,
        involved_champions=champs,
        involved_items=items,
        involved_augments=augments,
    )


LAST_RARE_RNG_TAIL_EVENTS_BY_PREFIX: dict[str, list[dict[str, Any]]] = {}


def get_last_rare_rng_tail_events(ticket_prefix: str = "G5-LIVE") -> list[dict[str, Any]]:
    """Returns transparently logged `INFO / rare_rng_tail_verified` events for `ticket_prefix`."""
    return list(LAST_RARE_RNG_TAIL_EVENTS_BY_PREFIX.get(ticket_prefix, []))


def collect_rare_rng_tail_events(
    evaluations: Sequence[G5MatchupEvaluation],
) -> list[dict[str, Any]]:
    """Extracts all verified exact-seed rare RNG tail events attached to evaluations."""
    events: list[dict[str, Any]] = []
    for ev in evaluations:
        evt = getattr(ev, "rare_rng_tail_event", None)
        if isinstance(evt, dict):
            events.append(copy.deepcopy(evt))
    return events


def verify_exact_seed_bit_parity(
    data_dir: str | Path,
    truth: CombatGroundTruth,
    evaluation: G5MatchupEvaluation,
    *,
    config_overrides: Optional[dict[str, Any]] = None,
    sim_backend: Any = None,
    duration_tol_sec: float = 0.1,
    hp_tol: float = 5.0,
    first_cast_tol_sec: float = 0.1,
) -> Optional[dict[str, Any]]:
    """Disambiguates genuine simulator OOD bugs from bit-exact rare RNG tails on explicit seeds.

    Hard Safety Invariants:
    - If `truth.seed` is `None` (external client / live matches without RNG seed) -> returns `None`
      (NEVER reclassifies; OOD ticket MUST fire).
    - Replays `truth.seed` (`num_runs=1`) on the current simulator (`config_overrides`).
    - Returns a transparent `INFO / rare_rng_tail_verified` audit record ONLY if ALL checks pass:
      1. Exact winner match (`sim_winner == observed.winner`)
      2. Exact `surviving_non_summon_count` match
      3. `|sim_duration - observed.duration_sec| <= duration_tol_sec` (default `0.1s`)
      4. `|sim_blue_hp - observed.blue_remaining_hp| <= hp_tol` AND
         `|sim_red_hp - observed.red_remaining_hp| <= hp_tol` (default `5.0`)
      5. Every flagged `severe_drift` unit first-cast matches `|sim_cast - obs_cast| <= first_cast_tol_sec`
         (with `sim_cast_rate == 1.0` when observed cast, or `0.0` when observed did not cast).
    """
    if truth.seed is None or isinstance(truth.seed, bool) or not isinstance(truth.seed, int):
        return None

    backend = sim_backend if sim_backend is not None else import_tft_py()
    matchup_json = json.dumps(truth.matchup, ensure_ascii=False)
    ovr_json = (
        json.dumps(config_overrides, ensure_ascii=False)
        if config_overrides is not None
        else None
    )
    try:
        raw_one = backend.simulate_g5_distribution(
            str(data_dir),
            matchup_json,
            1,
            int(truth.seed),
            ovr_json,
        )
        one_dist = SimDistribution.from_tft_py_dict(raw_one)
    except Exception:
        return None

    if one_dist.total_runs != 1:
        return None

    if one_dist.blue_wins == 1:
        sim_winner = "Blue"
    elif one_dist.red_wins == 1:
        sim_winner = "Red"
    else:
        sim_winner = "Draw"

    obs = truth.observed
    if sim_winner != obs.winner:
        return None

    sim_surv = (
        int(round(one_dist.blue_survivors.mean)),
        int(round(one_dist.red_survivors.mean)),
    )
    if sim_surv != (int(obs.surviving_non_summon_count[0]), int(obs.surviving_non_summon_count[1])):
        return None

    dur_diff = abs(float(one_dist.duration.mean) - float(obs.duration_sec))
    if dur_diff > float(duration_tol_sec):
        return None

    b_hp_diff = abs(float(one_dist.blue_remaining_hp.mean) - float(obs.blue_remaining_hp))
    r_hp_diff = abs(float(one_dist.red_remaining_hp.mean) - float(obs.red_remaining_hp))
    if b_hp_diff > float(hp_tol) or r_hp_diff > float(hp_tol):
        return None

    # Verify every unit flagged with severe first-cast drift reproduces on the exact seed
    one_by_id = {u.unit_id: u for u in one_dist.unit_first_casts}
    verified_casts: list[dict[str, Any]] = []
    for align in evaluation.first_cast_alignments:
        if not align.severe_drift:
            continue
        sim_u = one_by_id.get(align.unit_id)
        if align.observed_sec is None:
            if sim_u is not None and sim_u.cast_rate > 0.0:
                return None
            verified_casts.append(
                {
                    "unit_id": align.unit_id,
                    "champion_id": align.champion_id,
                    "observed_sec": None,
                    "exact_seed_sec": None,
                    "diff_sec": 0.0,
                }
            )
        else:
            if (
                sim_u is None
                or sim_u.champion_id != align.champion_id
                or sim_u.cast_rate < 1.0
                or sim_u.mean_sec is None
            ):
                return None
            c_diff = abs(float(sim_u.mean_sec) - float(align.observed_sec))
            if c_diff > float(first_cast_tol_sec):
                return None
            verified_casts.append(
                {
                    "unit_id": align.unit_id,
                    "champion_id": align.champion_id,
                    "observed_sec": round(float(align.observed_sec), 4),
                    "exact_seed_sec": round(float(sim_u.mean_sec), 4),
                    "diff_sec": round(c_diff, 4),
                }
            )

    return {
        "classification": "INFO / rare_rng_tail_verified",
        "combat_id": truth.combat_id,
        "game_id": truth.game_id,
        "stage_round": truth.stage_round,
        "seed": int(truth.seed),
        "original_ood_reasons": list(evaluation.ood_reasons),
        "exact_seed_match": {
            "winner": sim_winner,
            "duration_sec": round(float(one_dist.duration.mean), 4),
            "duration_diff_sec": round(dur_diff, 4),
            "surviving_non_summon_count": [sim_surv[0], sim_surv[1]],
            "blue_remaining_hp": round(float(one_dist.blue_remaining_hp.mean), 2),
            "red_remaining_hp": round(float(one_dist.red_remaining_hp.mean), 2),
            "blue_hp_diff": round(b_hp_diff, 2),
            "red_hp_diff": round(r_hp_diff, 2),
            "flagged_first_casts_verified": verified_casts,
        },
    }


def evaluate_matchup_g5(
    data_dir: str | Path,
    truth: CombatGroundTruth,
    num_runs: int = 1000,
    base_seed: int = 0,
    config_overrides: Optional[dict[str, Any]] = None,
    thresholds: G5AlignmentThresholds = DEFAULT_THRESHOLDS,
    sim_backend: Any = None,
) -> G5MatchupEvaluation:
    """Runs `tft_py.simulate_g5_distribution(..., num_runs=1000)` and aligns against `truth`.

    When a Tier-1 OOD candidate triggers on a record carrying an explicit `truth.seed`,
    performs exact-seed bit-parity confirmation so 100% bit-exact rare Monte Carlo tail
    draws are transparently classified as `INFO / rare_rng_tail_verified` while genuine
    simulator drift, corrupted probes, and seedless external logs always emit OOD tickets.
    """
    backend = sim_backend if sim_backend is not None else import_tft_py()
    matchup_json = json.dumps(truth.matchup, ensure_ascii=False)
    ovr_json = (
        json.dumps(config_overrides, ensure_ascii=False)
        if config_overrides is not None
        else None
    )
    raw_dist = backend.simulate_g5_distribution(
        str(data_dir),
        matchup_json,
        int(num_runs),
        int(base_seed),
        ovr_json,
    )
    sim_dist = SimDistribution.from_tft_py_dict(raw_dist)
    ev = evaluate_distribution_against_truth(truth, sim_dist, thresholds=thresholds)
    if ev.is_ood and truth.seed is not None:
        tail_event = verify_exact_seed_bit_parity(
            data_dir=data_dir,
            truth=truth,
            evaluation=ev,
            config_overrides=config_overrides,
            sim_backend=backend,
        )
        if tail_event is not None:
            ev.is_ood = False
            ev.ood_reasons = []
            setattr(ev, "rare_rng_tail_verified", True)
            setattr(ev, "rare_rng_tail_event", tail_event)
    return ev


# ---------------------------------------------------------------------------
# Reference Truth Extraction Helpers
# ---------------------------------------------------------------------------


def extract_ground_truth_from_replay(
    replay: dict[str, Any],
    matchup: dict[str, Any],
    combat_id: str,
    game_id: int = 0,
    stage_round: str = "4-1",
    source: str = "replay_truth",
) -> CombatGroundTruth:
    """Builds a `CombatGroundTruth` from a canonical `tft-schema::ReplayRecording` dict."""
    outcome = replay["outcome"]
    frames = replay.get("frames", [])
    units_meta = replay.get("units_meta", [])
    meta_by_id = {int(u["unit_id"]): u for u in units_meta}

    # Final surviving remaining HP per team from last frame
    blue_hp = 0.0
    red_hp = 0.0
    if frames:
        for uf in frames[-1].get("units", []):
            if uf.get("alive"):
                hp_val = max(0.0, float(uf.get("hp", 0.0)))
                meta = meta_by_id.get(int(uf["id"]), {})
                if meta.get("team") == "Blue":
                    blue_hp += hp_val
                elif meta.get("team") == "Red":
                    red_hp += hp_val

    # First-cast timestamps: inspect frames for first casting or mana_lock activation
    first_cast_by_uid: dict[int, float] = {}
    for frame in frames:
        t_sec = float(frame.get("time_sec", 0.0))
        tick = int(frame.get("tick", 0))
        if tick == 0:
            continue
        for uf in frame.get("units", []):
            uid = int(uf["id"])
            if uid in first_cast_by_uid:
                continue
            if uf.get("casting") or float(uf.get("mana_lock_timer", 0.0)) > 0.0:
                first_cast_by_uid[uid] = t_sec

    unit_casts = [
        UnitFirstCastTruth(
            unit_id=int(u["unit_id"]),
            team=str(u["team"]),
            champion_id=str(u["champion_id"]),
            first_cast_sec=first_cast_by_uid.get(int(u["unit_id"])),
        )
        for u in units_meta
    ]
    surv = outcome.get("surviving_non_summon_count", [0, 0])
    obs = ObservedCombatOutcome(
        winner=str(outcome["winner"]),
        duration_sec=float(outcome["duration_sec"]),
        surviving_non_summon_count=(int(surv[0]), int(surv[1])),
        blue_remaining_hp=blue_hp,
        red_remaining_hp=red_hp,
        unit_first_casts=unit_casts,
    )
    return CombatGroundTruth(
        combat_id=combat_id,
        game_id=game_id,
        stage_round=stage_round,
        stage=int(matchup.get("stage", replay.get("stage", 4))),
        seed=int(matchup.get("seed", replay.get("seed", 0))),
        matchup=matchup,
        observed=obs,
        visual_replay_track_b=replay,
        source=source,
    )


def generate_reference_truth_via_sim(
    data_dir: str | Path,
    matchup: dict[str, Any],
    combat_id: str,
    config_overrides: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    sim_backend: Any = None,
    source: str = "diagnostic_probe",
) -> CombatGroundTruth:
    """Generates exact single-seed ground truth directly from `simulate_g5_distribution(num_runs=1)`."""
    backend = sim_backend if sim_backend is not None else import_tft_py()
    use_seed = int(matchup.get("seed", 0) if seed is None else seed)
    matchup_json = json.dumps(matchup, ensure_ascii=False)
    ovr_json = (
        json.dumps(config_overrides, ensure_ascii=False)
        if config_overrides is not None
        else None
    )
    raw = backend.simulate_g5_distribution(
        str(data_dir),
        matchup_json,
        1,
        use_seed,
        ovr_json,
    )
    dist = SimDistribution.from_tft_py_dict(raw)
    if dist.blue_wins == 1:
        winner = "Blue"
    elif dist.red_wins == 1:
        winner = "Red"
    else:
        winner = "Draw"

    casts = [
        UnitFirstCastTruth(
            unit_id=u.unit_id,
            team=u.team,
            champion_id=u.champion_id,
            first_cast_sec=u.mean_sec,
        )
        for u in dist.unit_first_casts
    ]
    obs = ObservedCombatOutcome(
        winner=winner,
        duration_sec=dist.duration.mean,
        surviving_non_summon_count=(
            int(round(dist.blue_survivors.mean)),
            int(round(dist.red_survivors.mean)),
        ),
        blue_remaining_hp=dist.blue_remaining_hp.mean,
        red_remaining_hp=dist.red_remaining_hp.mean,
        unit_first_casts=casts,
    )
    return CombatGroundTruth(
        combat_id=combat_id,
        game_id=0,
        stage_round=f"{int(matchup.get('stage', 4))}-1",
        stage=int(matchup.get("stage", 4)),
        seed=use_seed,
        matchup=matchup,
        observed=obs,
        visual_replay_track_b=None,
        source=source,
    )


def generate_reference_truths_multi_seed(
    data_dir: str | Path,
    matchup: dict[str, Any],
    combat_id_prefix: str,
    sample_count: int = 24,
    base_seed: Optional[int] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    sim_backend: Any = None,
    source: str = "diagnostic_probe",
) -> list[CombatGroundTruth]:
    """Generates `sample_count` independent single-seed `CombatGroundTruth` observations.

    Multi-seed observations mirror collecting repeated real client combats of a diagnostic
    probe so crit/target RNG noise averages down by `1 / sqrt(sample_count)`.
    """
    start_seed = int(matchup.get("seed", 0) if base_seed is None else base_seed)
    return [
        generate_reference_truth_via_sim(
            data_dir=data_dir,
            matchup=matchup,
            combat_id=f"{combat_id_prefix}_s{i:02d}",
            config_overrides=config_overrides,
            seed=start_seed + i * 7919,
            sim_backend=sim_backend,
            source=source,
        )
        for i in range(max(1, int(sample_count)))
    ]


# ---------------------------------------------------------------------------
# 9-Switch `SimConfig` Auto-Calibrator (PLAN_v3.0 §10)
# ---------------------------------------------------------------------------


def _score_candidate_config(
    data_dir: str | Path,
    truths: Sequence[CombatGroundTruth],
    candidate_value: Any,
    candidate_config: dict[str, Any],
    num_runs: int,
    base_seed: int,
    sim_backend: Any,
) -> SwitchCandidateScore:
    """Evaluates a candidate `SimConfigOverrides` against a list of `CombatGroundTruth` items.

    Groups identical matchups so `simulate_g5_distribution(..., num_runs)` runs once per unique
    matchup and compares the simulated distribution mean against the empirical group mean
    (collapsing single-seed crit variance when multiple observations share a probe matchup).
    """
    grouped: dict[str, list[CombatGroundTruth]] = {}
    group_order: list[str] = []
    for truth in truths:
        key = json.dumps(truth.matchup, sort_keys=True, ensure_ascii=False)
        if key not in grouped:
            grouped[key] = []
            group_order.append(key)
        grouped[key].append(truth)

    ovr_json = json.dumps(candidate_config, ensure_ascii=False)
    lls: list[float] = []
    fc_weighted_sq_sum = 0.0
    fc_weight_total = 0.0
    hp_weighted_sum = 0.0
    dur_weighted_sum = 0.0
    group_weight_total = 0.0
    win_hits = 0
    total_truths = 0
    fc_total = 0
    fc_hits = 0
    sig_parts: list[dict[str, Any]] = []

    for g_idx, m_key in enumerate(group_order):
        group = grouped[m_key]
        group_weight = float(len(group))
        raw_dist = sim_backend.simulate_g5_distribution(
            str(data_dir),
            json.dumps(group[0].matchup, ensure_ascii=False),
            int(num_runs),
            int(base_seed + g_idx * 1009),
            ovr_json,
        )
        dist = SimDistribution.from_tft_py_dict(raw_dist)

        # Per-truth log-likelihood & CI consistency rates
        obs_durs: list[float] = []
        obs_b_hps: list[float] = []
        obs_r_hps: list[float] = []
        obs_casts_by_uid: dict[int, list[float]] = {}

        for truth in group:
            ev = evaluate_distribution_against_truth(truth, dist)
            total_truths += 1
            lls.append(ev.log_likelihood)
            if ev.winner_consistent:
                win_hits += 1
            fc_total += ev.first_cast_compared_count
            fc_hits += ev.first_cast_within_ci_count
            obs_durs.append(truth.observed.duration_sec)
            obs_b_hps.append(truth.observed.blue_remaining_hp)
            obs_r_hps.append(truth.observed.red_remaining_hp)
            for fc in truth.observed.unit_first_casts:
                if fc.first_cast_sec is not None:
                    obs_casts_by_uid.setdefault(fc.unit_id, []).append(fc.first_cast_sec)

        # Inverse-variance weighted group empirical mean vs simulated 1,000-seed mean
        dur_err = abs(statistics.fmean(obs_durs) - dist.duration.mean)
        hp_err = 0.5 * (
            abs(statistics.fmean(obs_b_hps) - dist.blue_remaining_hp.mean)
            + abs(statistics.fmean(obs_r_hps) - dist.red_remaining_hp.mean)
        )
        dur_weighted_sum += dur_err * group_weight
        hp_weighted_sum += hp_err * group_weight
        group_weight_total += group_weight

        for sim_u in dist.unit_first_casts:
            if sim_u.mean_sec is not None and sim_u.unit_id in obs_casts_by_uid:
                obs_u_list = obs_casts_by_uid[sim_u.unit_id]
                obs_u_mean = statistics.fmean(obs_u_list)
                err_u = obs_u_mean - sim_u.mean_sec
                w_u = float(len(obs_u_list))
                fc_weighted_sq_sum += (err_u * err_u) * w_u
                fc_weight_total += w_u

        cast_means = [
            round(u.mean_sec, 4)
            for u in dist.unit_first_casts
            if u.mean_sec is not None
        ]
        sig_parts.append(
            {
                "combat_id": group[0].combat_id,
                "sample_count": len(group),
                "blue_win_rate": round(dist.blue_win_rate, 4),
                "duration_mean": round(dist.duration.mean, 4),
                "blue_hp_mean": round(dist.blue_remaining_hp.mean, 2),
                "red_hp_mean": round(dist.red_remaining_hp.mean, 2),
                "cast_means": cast_means[:4],
                "aggregate_hash": dist.aggregate_hash,
            }
        )

    mean_ll = statistics.fmean(lls) if lls else 0.0
    fc_rmse = (
        math.sqrt(fc_weighted_sq_sum / fc_weight_total)
        if fc_weight_total > 0.0
        else 0.0
    )
    hp_mae = (hp_weighted_sum / group_weight_total) if group_weight_total > 0.0 else 0.0
    dur_mae = (dur_weighted_sum / group_weight_total) if group_weight_total > 0.0 else 0.0
    win_rate = (win_hits / total_truths) if total_truths else 1.0
    fc_rate = (fc_hits / fc_total) if fc_total > 0 else 1.0

    # Composite objective: maximize log-likelihood while sharply penalizing first-cast RMSE,
    # surviving HP error, and combat duration error.
    composite = (
        1.0 * mean_ll
        - 4.0 * fc_rmse
        - 0.5 * (hp_mae / 1000.0)
        - 0.3 * dur_mae
    )
    return SwitchCandidateScore(
        value=candidate_value,
        composite_score=composite,
        log_likelihood=mean_ll,
        first_cast_rmse_sec=fc_rmse,
        remaining_hp_mae=hp_mae,
        duration_mae_sec=dur_mae,
        winner_ci_rate=win_rate,
        first_cast_ci_rate=fc_rate,
        probe_signature={"probes": sig_parts},
    )


def _compute_discriminative_signal(scores: Sequence[SwitchCandidateScore]) -> float:
    """Measures maximum physical distribution delta observed across candidate probe runs."""
    if len(scores) < 2:
        return 0.0
    max_sig = 0.0
    for i in range(len(scores)):
        p_i = scores[i].probe_signature.get("probes", [])
        for j in range(i + 1, len(scores)):
            p_j = scores[j].probe_signature.get("probes", [])
            for a, b in zip(p_i, p_j):
                delta = (
                    abs(a["blue_win_rate"] - b["blue_win_rate"])
                    + abs(a["duration_mean"] - b["duration_mean"])
                    + abs(a["blue_hp_mean"] - b["blue_hp_mean"]) / 1000.0
                    + abs(a["red_hp_mean"] - b["red_hp_mean"]) / 1000.0
                )
                for ca, cb in zip(a.get("cast_means", []), b.get("cast_means", [])):
                    delta += abs(ca - cb)
                if delta > max_sig:
                    max_sig = delta
    return max_sig


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-6
    return a == b


def _pick_best_candidate(
    scores: list[SwitchCandidateScore],
    default_value: Any,
    tie_eps: float = 1e-5,
) -> tuple[SwitchCandidateScore, float, bool]:
    """Selects candidate maximizing `composite_score` with canonical-default tie-breaking."""
    ranked = sorted(scores, key=lambda s: s.composite_score, reverse=True)
    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else top
    delta = top.composite_score - runner_up.composite_score

    # If the canonical default is tied within `tie_eps` of the top score, lock canonical default.
    for cand in ranked:
        if _values_equal(cand.value, default_value) and (top.composite_score - cand.composite_score) <= tie_eps:
            other_scores = [s.composite_score for s in ranked if not _values_equal(s.value, default_value)]
            alt_best = max(other_scores) if other_scores else cand.composite_score
            return cand, cand.composite_score - alt_best, abs(cand.composite_score - alt_best) <= tie_eps
    return top, delta, False


def _load_default_sim_config(sim_backend: Any) -> dict[str, Any]:
    if hasattr(sim_backend, "default_sim_config_json"):
        try:
            raw = json.loads(sim_backend.default_sim_config_json())
            if isinstance(raw, dict):
                merged = default_sim_config_overrides()
                for k, v in raw.items():
                    if v is not None:
                        if k == "damage_flags" and isinstance(v, dict):
                            merged_flags = dict(merged["damage_flags"])
                            merged_flags.update({fk: fv for fk, fv in v.items() if fv is not None})
                            merged["damage_flags"] = merged_flags
                        else:
                            merged[k] = v
                return merged
        except Exception:
            pass
    return default_sim_config_overrides()


def calibrate_all_9_switches(
    data_dir: str | Path,
    reference_corpus: Sequence[CombatGroundTruth] = (),
    diagnostic_truths: Optional[dict[str, list[CombatGroundTruth]]] = None,
    num_runs: int = 1000,
    base_seed: int = 20260,
    diagnostic_samples: int = 32,
    output_config_path: Optional[str | Path] = None,
    target_config_overrides: Optional[dict[str, Any]] = None,
    sim_backend: Any = None,
) -> G5CalibrationReport:
    """Runs targeted coordinate search across ALL 9 PLAN_v3.0 §10 `SimConfig` switches.

    Parameters
    ----------
    data_dir:
        Path to the S19 data pack directory (e.g. `E:/TFT/data/s19_19.1b`).
    reference_corpus:
        Optional corpus of observed bridge/live combats used alongside targeted probes
        when calibrating global switches (`dt`, `stat_amp_scope`, `enable_mana_banking`).
    diagnostic_truths:
        Optional mapping `{switch_name: [CombatGroundTruth, ...]}`. When omitted, truths
        for each targeted probe are generated under `target_config_overrides` (defaulting
        to the v3.0 reference physics) so every switch can be calibrated and verified.
    num_runs:
        Monte-Carlo seeds per candidate evaluation (default `1000`).
    output_config_path:
        Optional path (e.g. `data/s19_19.1b/g5_calibrated_config.json`) where the locked
        pure `SimConfigOverrides` JSON is saved.
    target_config_overrides:
        Optional ground-truth config used to synthesize diagnostic truths when
        `diagnostic_truths` is not explicitly supplied (also enables unknown-config recovery tests!).
    """
    backend = sim_backend if sim_backend is not None else import_tft_py()
    data_dir_path = Path(data_dir)
    manifest_path = data_dir_path / "manifest.json"
    patch = "19.1b"
    if manifest_path.exists():
        try:
            patch = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("patch", patch))
        except Exception:
            pass

    base_defaults = _load_default_sim_config(backend)
    locked_config = copy.deepcopy(base_defaults)
    truth_gen_config = (
        copy.deepcopy(target_config_overrides)
        if target_config_overrides is not None
        else copy.deepcopy(base_defaults)
    )

    probes = build_all_9_switch_probes(data_dir_path)
    has_native_vuln = len(find_vulnerability_champions(data_dir_path)) > 0
    if len(reference_corpus) > 24:
        step = max(1, len(reference_corpus) // 24)
        corpus_sample = list(reference_corpus[::step][:24])
    else:
        corpus_sample = list(reference_corpus)

    results: list[SwitchCalibrationResult] = []

    with tempfile.TemporaryDirectory(prefix="g5_cal_overlays_") as tmp_root:
        vuln_overlay_dir: Optional[Path] = None
        range_overlay_dir: Optional[Path] = None

        for probe in probes:
            # Determine active data_dir for this probe (native S19 pack whenever possible)
            active_dir: Path = data_dir_path
            overlay_note = ""
            if probe.requires_vuln_provider and not has_native_vuln:
                if vuln_overlay_dir is None:
                    vuln_overlay_dir = create_vulnerability_overlay_pack(
                        data_dir_path,
                        Path(tmp_root) / "vuln_pack",
                    )
                active_dir = vuln_overlay_dir
                overlay_note = " [diagnostic VulnerablePct overlay]"

            # ------------------------------------------------------------------
            # Special Case: Switch 9 (`damage_flags` — 4 coordinate boolean flags)
            # ------------------------------------------------------------------
            if probe.switch_name == "damage_flags":
                locked_flags = dict(locked_config["damage_flags"])
                flag_scores: list[SwitchCandidateScore] = []
                min_delta = float("inf")
                max_signal = 0.0
                flag_rationales: list[str] = []

                for flag_idx, (flag_name, matchup) in enumerate(probe.sub_flag_probes.items()):
                    provided_key = f"damage_flags.{flag_name}"
                    if diagnostic_truths and provided_key in diagnostic_truths:
                        sub_truths = diagnostic_truths[provided_key]
                    else:
                        sub_truths = generate_reference_truths_multi_seed(
                            active_dir,
                            matchup,
                            combat_id_prefix=f"probe_9_{flag_name}",
                            sample_count=diagnostic_samples,
                            config_overrides=truth_gen_config,
                            sim_backend=backend,
                        )

                    sub_candidates: list[SwitchCandidateScore] = []
                    for bool_val in (True, False):
                        cand_flags = dict(locked_flags)
                        cand_flags[flag_name] = bool_val
                        cand_cfg = apply_switch_value(locked_config, "damage_flags", cand_flags)
                        sc = _score_candidate_config(
                            active_dir,
                            sub_truths,
                            {flag_name: bool_val},
                            cand_cfg,
                            num_runs=num_runs,
                            base_seed=base_seed + 9000 + flag_idx * 100,
                            sim_backend=backend,
                        )
                        sub_candidates.append(sc)
                        flag_scores.append(sc)

                    default_flag_val = bool(probe.default_value[flag_name])
                    best_sc, dlt, tied = _pick_best_candidate(
                        sub_candidates,
                        {flag_name: default_flag_val},
                    )
                    chosen_bool = bool(best_sc.value[flag_name])
                    locked_flags[flag_name] = chosen_bool
                    sig = _compute_discriminative_signal(sub_candidates)
                    max_signal = max(max_signal, sig)
                    min_delta = min(min_delta, abs(dlt))
                    flag_rationales.append(
                        f"{flag_name}={chosen_bool} (delta={dlt:+.4f}, sig={sig:.4f}"
                        f"{', tie->default' if tied else ''})"
                    )

                locked_config = apply_switch_value(locked_config, "damage_flags", locked_flags)
                results.append(
                    SwitchCalibrationResult(
                        switch_index=probe.switch_index,
                        switch_name=probe.switch_name,
                        config_path=probe.config_path,
                        default_value=probe.default_value,
                        best_value=locked_flags,
                        candidates_tested=flag_scores,
                        metric_delta=0.0 if min_delta == float("inf") else min_delta,
                        discriminative_signal=max_signal,
                        locked=True,
                        rationale="; ".join(flag_rationales),
                    )
                )
                continue

            # ------------------------------------------------------------------
            # Switches 1..8 (including Switch 4 geometric boundary check & Switch 5 8-tuple)
            # ------------------------------------------------------------------
            eval_dir = active_dir
            if diagnostic_truths and probe.switch_name in diagnostic_truths:
                probe_truths = list(diagnostic_truths[probe.switch_name])
            elif probe.has_range_boundary_probe and probe.range_boundary_matchup is not None:
                # Run geometric boundary verification probe where EuclideanCircle != HexSteps!
                if range_overlay_dir is None:
                    range_overlay_dir = create_range_boundary_overlay_pack(
                        data_dir_path,
                        Path(tmp_root) / "range_pack",
                    )
                eval_dir = range_overlay_dir
                overlay_note = " [verified on hex_dist=8 vs euc=6.928 boundary probe; range<=6 geometrically equivalent on S19]"
                probe_truths = generate_reference_truths_multi_seed(
                    eval_dir,
                    probe.range_boundary_matchup,
                    combat_id_prefix="probe_4_range_boundary",
                    sample_count=diagnostic_samples,
                    config_overrides=truth_gen_config,
                    sim_backend=backend,
                )
            else:
                probe_truths = []
                for m_i, m in enumerate(probe.matchups):
                    probe_truths.extend(
                        generate_reference_truths_multi_seed(
                            eval_dir,
                            m,
                            combat_id_prefix=f"probe_{probe.switch_index}_{probe.switch_name}_{m_i}",
                            sample_count=diagnostic_samples,
                            config_overrides=truth_gen_config,
                            sim_backend=backend,
                        )
                    )

            # For global switches on native datapack, include reference corpus slice too
            eval_truths = list(probe_truths)
            if (
                eval_dir == data_dir_path
                and corpus_sample
                and probe.switch_name in ("dt", "stat_amp_scope", "enable_mana_banking")
                and target_config_overrides is None
            ):
                eval_truths.extend(corpus_sample)

            cand_scores: list[SwitchCandidateScore] = []
            for cand_val in probe.candidates:
                cand_cfg = apply_switch_value(locked_config, probe.switch_name, cand_val)
                sc = _score_candidate_config(
                    eval_dir,
                    eval_truths,
                    cand_val,
                    cand_cfg,
                    num_runs=num_runs,
                    base_seed=base_seed + probe.switch_index * 1000,
                    sim_backend=backend,
                )
                cand_scores.append(sc)

            best_sc, delta, tied = _pick_best_candidate(cand_scores, probe.default_value)
            disc_sig = _compute_discriminative_signal(cand_scores)
            locked_config = apply_switch_value(locked_config, probe.switch_name, best_sc.value)

            rationale = (
                f"Selected {best_sc.value!r} over {len(cand_scores)} candidates "
                f"(composite={best_sc.composite_score:.4f}, delta={delta:+.4f}, "
                f"first_cast_rmse={best_sc.first_cast_rmse_sec:.4f}s, "
                f"signal={disc_sig:.4f}{', tie->default' if tied else ''}).{overlay_note}"
            )
            results.append(
                SwitchCalibrationResult(
                    switch_index=probe.switch_index,
                    switch_name=probe.switch_name,
                    config_path=probe.config_path,
                    default_value=probe.default_value,
                    best_value=best_sc.value,
                    candidates_tested=cand_scores,
                    metric_delta=delta,
                    discriminative_signal=disc_sig,
                    locked=True,
                    rationale=rationale,
                )
            )

    out_path_str: Optional[str] = None
    if output_config_path is not None:
        out_p = Path(output_config_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(locked_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        out_path_str = str(out_p)

    locked_count = sum(1 for r in results if r.locked)
    return G5CalibrationReport(
        patch=patch,
        data_dir=str(data_dir_path),
        num_runs=num_runs,
        base_seed=base_seed,
        timestamp=utc_now_iso(),
        calibrated_config=locked_config,
        switches=results,
        switches_locked_count=locked_count,
        total_switches=len(results),
        all_switches_locked=(locked_count == len(results) == 9),
        output_config_path=out_path_str,
    )


# ---------------------------------------------------------------------------
# OOD Divergence Ticket Generator & Sensitivity Probe
# ---------------------------------------------------------------------------


def _load_champion_traits_map(data_dir: Optional[str | Path]) -> dict[str, list[str]]:
    if not data_dir:
        return {}
    champs_path = Path(data_dir) / "champions.json"
    if not champs_path.exists():
        return {}
    try:
        champs = json.loads(champs_path.read_text(encoding="utf-8"))
        return {str(c["id"]): [str(t) for t in c.get("traits", [])] for c in champs if c.get("id")}
    except Exception:
        return {}


def detect_divergences(
    evaluations: Sequence[G5MatchupEvaluation],
    data_dir: Optional[str | Path] = None,
    ticket_prefix: str = "G5-OOD",
    thresholds: G5AlignmentThresholds = DEFAULT_THRESHOLDS,
) -> list[G5DivergenceTicket]:
    """Generates structured, actionable `G5DivergenceTicket`s (Tier-1 single-combat + Tier-2 corpus-systematic)."""
    LAST_RARE_RNG_TAIL_EVENTS_BY_PREFIX[ticket_prefix] = collect_rare_rng_tail_events(evaluations)
    champ_traits = _load_champion_traits_map(data_dir)
    tickets: list[G5DivergenceTicket] = []
    now = utc_now_iso()

    # Tier 1: Unambiguous single-combat OOD tickets
    for idx, ev in enumerate(evaluations, start=1):
        if not ev.is_ood:
            continue

        # Classify severity and primary divergence category
        has_winner_ood = any(r.startswith("Winner OOD") for r in ev.ood_reasons)
        has_cast_ood = any("First-cast" in r or "cast" in r.lower() for r in ev.ood_reasons)
        has_hp_ood = any(r.startswith("Remaining HP OOD") for r in ev.ood_reasons)
        has_dur_ood = any(r.startswith("Duration OOD") for r in ev.ood_reasons)

        active_cats = sum([has_winner_ood, has_cast_ood, has_hp_ood, has_dur_ood])
        if active_cats >= 2:
            category = "composite_ood"
            severity = "CRITICAL"
        elif has_winner_ood:
            category = "winner_ood"
            severity = "CRITICAL" if ev.observed_winner_prob == 0.0 else "HIGH"
        elif has_cast_ood:
            category = "first_cast_drift"
            severity = "HIGH"
        elif has_hp_ood:
            category = "hp_survivor_drift"
            severity = "HIGH"
        else:
            category = "duration_drift"
            severity = "MEDIUM"

        # Prioritize champions with severe first-cast drift first, then all involved champions
        drifting_champs = [
            a.champion_id for a in ev.first_cast_alignments if a.severe_drift
        ]
        suspected_champs = list(dict.fromkeys(drifting_champs + list(ev.involved_champions)))
        suspected_traits = sorted(
            {t for cid in suspected_champs for t in champ_traits.get(cid, [])}
        )

        ticket_id = f"{ticket_prefix}-{idx:04d}-{ev.combat_id}"
        summary = (
            f"[{severity}] {ev.combat_id} ({ev.stage_round}): "
            + " | ".join(ev.ood_reasons[:2])
        )
        observed_metrics = {
            "winner": ev.observed_winner,
            "duration_sec": round(ev.observed_outcome.duration_sec, 4),
            "surviving_non_summon_count": list(ev.observed_outcome.surviving_non_summon_count),
            "blue_remaining_hp": round(ev.observed_outcome.blue_remaining_hp, 2),
            "red_remaining_hp": round(ev.observed_outcome.red_remaining_hp, 2),
            "first_cast_mae_sec": None
            if ev.first_cast_mae_sec is None
            else round(ev.first_cast_mae_sec, 4),
        }
        simulated_metrics = {
            "num_runs": ev.num_runs,
            "observed_winner_prob": round(ev.observed_winner_prob, 6),
            "winner_wilson_ci": [
                round(ev.winner_wilson_ci[0], 6),
                round(ev.winner_wilson_ci[1], 6),
            ],
            "blue_win_rate": round(ev.sim_distribution.blue_win_rate, 4),
            "red_win_rate": round(ev.sim_distribution.red_win_rate, 4),
            "duration_mean": round(ev.sim_distribution.duration.mean, 4),
            "duration_p05_p95": [
                round(ev.sim_distribution.duration.p05, 4),
                round(ev.sim_distribution.duration.p95, 4),
            ],
            "blue_hp_mean": round(ev.sim_distribution.blue_remaining_hp.mean, 2),
            "red_hp_mean": round(ev.sim_distribution.red_remaining_hp.mean, 2),
            "first_cast_ci_rate": round(ev.first_cast_ci_rate, 4),
        }
        tickets.append(
            G5DivergenceTicket(
                ticket_id=ticket_id,
                created_at=now,
                combat_id=ev.combat_id,
                severity=severity,
                category=category,
                summary=summary,
                suspected_champions=suspected_champs,
                suspected_items=list(ev.involved_items),
                suspected_traits=suspected_traits,
                suspected_augments=list(ev.involved_augments),
                observed_metrics=observed_metrics,
                simulated_metrics=simulated_metrics,
                ood_reasons=list(ev.ood_reasons),
            )
        )

    # Tier 2: Corpus-wide systematic per-champion first-cast drift detector
    if len(evaluations) >= thresholds.systematic_min_samples:
        champ_signed_errs: dict[str, list[float]] = {}
        champ_ci_hits: dict[str, list[int]] = {}
        champ_combats: dict[str, list[str]] = {}
        for ev in evaluations:
            for a in ev.first_cast_alignments:
                if a.observed_sec is not None and a.sim_mean_sec is not None:
                    # Focus systematic bias check on low/moderate-variance units so bimodal
                    # tank aggro tie-breaks don't add noise to the mean estimator.
                    if (a.sim_std_sec or 0.0) <= 0.35:
                        champ_signed_errs.setdefault(a.champion_id, []).append(
                            a.observed_sec - a.sim_mean_sec
                        )
                    champ_ci_hits.setdefault(a.champion_id, []).append(1 if a.within_ci else 0)
                    champ_combats.setdefault(a.champion_id, []).append(ev.combat_id)

        sys_idx = 0
        for cid in sorted(champ_ci_hits):
            errs = champ_signed_errs.get(cid, [])
            ci_list = champ_ci_hits[cid]
            reasons: list[str] = []
            bias_val = 0.0
            t_stat = 0.0
            if len(errs) >= thresholds.systematic_min_samples:
                bias_val = statistics.fmean(errs)
                se = (statistics.stdev(errs) / math.sqrt(len(errs))) if len(errs) > 1 else 0.0
                t_stat = abs(bias_val) / max(se, 1e-4)
                if (
                    abs(bias_val) >= thresholds.systematic_cast_bias_sec
                    and t_stat >= thresholds.systematic_cast_t_stat
                ):
                    reasons.append(
                        f"Systematic first-cast bias on {cid} across {len(errs)} combats: "
                        f"mean_bias={bias_val:+.3f}s (t={t_stat:.1f})"
                    )
            ci_rate = statistics.fmean(ci_list) if ci_list else 1.0
            if len(ci_list) >= thresholds.systematic_min_samples and ci_rate < thresholds.systematic_cast_ci_min:
                reasons.append(
                    f"Systematic first-cast CI failure on {cid}: "
                    f"ci_rate={ci_rate:.3f} across {len(ci_list)} observations"
                )
            if reasons:
                sys_idx += 1
                rep_combat = champ_combats[cid][0]
                tickets.append(
                    G5DivergenceTicket(
                        ticket_id=f"{ticket_prefix}-SYS-{sys_idx:04d}-{cid}",
                        created_at=now,
                        combat_id=rep_combat,
                        severity="HIGH",
                        category="first_cast_drift",
                        summary=f"[HIGH] Systematic drift on {cid}: " + " | ".join(reasons),
                        suspected_champions=[cid],
                        suspected_items=[],
                        suspected_traits=champ_traits.get(cid, []),
                        suspected_augments=[],
                        observed_metrics={
                            "sample_count": len(ci_list),
                            "low_var_sample_count": len(errs),
                            "mean_signed_first_cast_bias_sec": round(bias_val, 4),
                            "t_statistic": round(t_stat, 2),
                        },
                        simulated_metrics={
                            "first_cast_ci_rate": round(ci_rate, 4),
                        },
                        ood_reasons=reasons,
                    )
                )

    return tickets


def export_dual_track_replay(
    data_dir: str | Path,
    truth: CombatGroundTruth,
    out_dir: str | Path,
    prefix: str = "g5_combat",
    config_overrides: Optional[dict[str, Any]] = None,
    track_a_label: str = "Track A: Simulator (S19 19.1b G5 Calibrated)",
    track_b_label: str = "Track B: Visual Ground Truth Capture",
    sim_backend: Any = None,
) -> tuple[str, str]:
    """Exports a Track A (`sim`) + Track B (`visual`) JSON pair for `tools/web-replay/index.html`."""
    backend = sim_backend if sim_backend is not None else import_tft_py()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    matchup_json = json.dumps(truth.matchup, ensure_ascii=False)
    ovr_json = (
        json.dumps(config_overrides, ensure_ascii=False)
        if config_overrides is not None
        else None
    )
    compiled = backend.compile_matchup_json(str(data_dir), matchup_json)
    try:
        track_a_raw = compiled.replay_json(seed=int(truth.seed), config_overrides_json=ovr_json)
    except TypeError:
        track_a_raw = compiled.replay_json(seed=int(truth.seed))
    track_a = json.loads(track_a_raw)
    track_a["track_label"] = track_a_label

    if truth.visual_replay_track_b is not None:
        track_b = copy.deepcopy(truth.visual_replay_track_b)
        track_b.setdefault("schema_version", 1)
        track_b["track_label"] = track_b_label
    else:
        track_b = copy.deepcopy(track_a)
        track_b["track_label"] = track_b_label
        track_b["outcome"] = {
            "winner": truth.observed.winner,
            "duration_sec": truth.observed.duration_sec,
            "surviving_non_summon_count": list(truth.observed.surviving_non_summon_count),
            "outcome_hash": track_a.get("outcome", {}).get("outcome_hash", "0x0000000000000000"),
        }

    path_a = out_path / f"{prefix}_track_a_sim.json"
    path_b = out_path / f"{prefix}_track_b_visual.json"
    path_a.write_text(json.dumps(track_a, ensure_ascii=False), encoding="utf-8")
    path_b.write_text(json.dumps(track_b, ensure_ascii=False), encoding="utf-8")
    return str(path_a), str(path_b)


def run_ood_sensitivity_probe(
    data_dir: str | Path,
    config_overrides: Optional[dict[str, Any]] = None,
    num_runs: int = 1000,
    base_seed: int = 88000,
    dual_track_out_dir: Optional[str | Path] = None,
    sim_backend: Any = None,
) -> tuple[OodBugSpec, list[G5MatchupEvaluation], list[G5DivergenceTicket], dict[str, str]]:
    """Proves G5 catches real hand-entry/patch bugs via deliberate JSON error injection.

    1. Generates clean reference truth on unmodified `data_dir` (and clean Track B replay).
    2. Injects `TFT19_Ahri` max_mana + `TFT19_Garen` HP corruption into a temp datapack copy.
    3. Runs 1,000-seed G5 alignment against the corrupted datapack and raises structured tickets.
    4. Optionally exports a Track A (corrupted sim) vs Track B (clean truth) web-replay pair.
    """
    backend = sim_backend if sim_backend is not None else import_tft_py()
    replay_paths: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="g5_ood_probe_") as tmp_dir:
        perturbed_dir, spec = create_ood_perturbed_datapack(data_dir, Path(tmp_dir) / "perturbed_s19")
        evals: list[G5MatchupEvaluation] = []
        clean_truths: list[CombatGroundTruth] = []

        for idx, matchup in enumerate(spec.matchups):
            # Reference truth from clean datapack
            clean_truth = generate_reference_truth_via_sim(
                data_dir=data_dir,
                matchup=matchup,
                combat_id=f"{spec.probe_id}_{idx}",
                config_overrides=config_overrides,
                sim_backend=backend,
                source="ood_probe_clean_truth",
            )
            # Attach real clean replay as Track B reference if dual-track export requested
            if dual_track_out_dir is not None:
                compiled_clean = backend.compile_matchup_json(
                    str(data_dir), json.dumps(matchup, ensure_ascii=False)
                )
                ovr_json = (
                    json.dumps(config_overrides, ensure_ascii=False)
                    if config_overrides is not None
                    else None
                )
                try:
                    clean_replay_str = compiled_clean.replay_json(
                        seed=int(clean_truth.seed),
                        config_overrides_json=ovr_json,
                    )
                except TypeError:
                    clean_replay_str = compiled_clean.replay_json(seed=int(clean_truth.seed))
                clean_truth.visual_replay_track_b = json.loads(clean_replay_str)

            clean_truths.append(clean_truth)

            # Evaluate clean truth against CORRUPTED datapack (1,000 seeds!)
            ev = evaluate_matchup_g5(
                data_dir=perturbed_dir,
                truth=clean_truth,
                num_runs=num_runs,
                base_seed=base_seed + idx * 1009,
                config_overrides=config_overrides,
                sim_backend=backend,
            )
            evals.append(ev)

        tickets = detect_divergences(evals, data_dir=data_dir, ticket_prefix="G5-OOD-PROBE")

        if dual_track_out_dir is not None and clean_truths:
            path_a, path_b = export_dual_track_replay(
                data_dir=perturbed_dir,
                truth=clean_truths[0],
                out_dir=dual_track_out_dir,
                prefix="ood_probe",
                config_overrides=config_overrides,
                track_a_label="Track A: Perturbed Sim (Injected Ahri/Garen Bug)",
                track_b_label="Track B: Clean S19 Reference Truth",
                sim_backend=backend,
            )
            replay_paths = {"ood_track_a_sim": path_a, "ood_track_b_visual": path_b}
            for ticket in tickets:
                ticket.track_a_replay_path = path_a
                ticket.track_b_replay_path = path_b

    return spec, evals, tickets, replay_paths
