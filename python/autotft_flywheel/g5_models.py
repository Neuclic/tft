"""Typed data contracts for the G5 Reality Alignment Gate, 9-Switch Auto-Calibrator,
OOD Divergence Detector, and Typed Research Memory (PLAN_v3.0 §9, §10, §11 M3).

Pure Python 3.11 stdlib (zero numpy/scipy/third-party dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def _round_opt(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


@dataclass
class QuantileSummary:
    """Distribution summary statistics returned by `tft_py.simulate_g5_distribution`."""

    mean: float
    std: float
    p05: float
    p50: float
    p95: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantileSummary":
        return cls(
            mean=float(data["mean"]),
            std=float(data["std"]),
            p05=float(data["p05"]),
            p50=float(data["p50"]),
            p95=float(data["p95"]),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "p05": round(self.p05, 6),
            "p50": round(self.p50, 6),
            "p95": round(self.p95, 6),
        }


@dataclass
class UnitFirstCastTruth:
    """Observed first-cast timestamp for a single unit from client/visual ground truth."""

    unit_id: int
    team: str
    champion_id: str
    first_cast_sec: Optional[float]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitFirstCastTruth":
        raw_sec = data.get("first_cast_sec", data.get("first_cast_time_sec"))
        return cls(
            unit_id=int(data["unit_id"]),
            team=str(data["team"]),
            champion_id=str(data["champion_id"]),
            first_cast_sec=None if raw_sec is None else float(raw_sec),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "team": self.team,
            "champion_id": self.champion_id,
            "first_cast_sec": _round_opt(self.first_cast_sec, 6),
        }


@dataclass
class UnitFirstCastSim:
    """Simulated 1,000-seed first-cast distribution for a single initial unit."""

    unit_id: int
    team: str
    champion_id: str
    cast_rate: float
    mean_sec: Optional[float]
    std_sec: Optional[float]
    p05_sec: Optional[float]
    p50_sec: Optional[float]
    p95_sec: Optional[float]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitFirstCastSim":
        return cls(
            unit_id=int(data["unit_id"]),
            team=str(data["team"]),
            champion_id=str(data["champion_id"]),
            cast_rate=float(data["cast_rate"]),
            mean_sec=None if data.get("mean_sec") is None else float(data["mean_sec"]),
            std_sec=None if data.get("std_sec") is None else float(data["std_sec"]),
            p05_sec=None if data.get("p05_sec") is None else float(data["p05_sec"]),
            p50_sec=None if data.get("p50_sec") is None else float(data["p50_sec"]),
            p95_sec=None if data.get("p95_sec") is None else float(data["p95_sec"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "team": self.team,
            "champion_id": self.champion_id,
            "cast_rate": round(self.cast_rate, 6),
            "mean_sec": _round_opt(self.mean_sec, 6),
            "std_sec": _round_opt(self.std_sec, 6),
            "p05_sec": _round_opt(self.p05_sec, 6),
            "p50_sec": _round_opt(self.p50_sec, 6),
            "p95_sec": _round_opt(self.p95_sec, 6),
        }


@dataclass
class ObservedCombatOutcome:
    """Observed combat end-state & keyframe cast timestamps captured by `autotft_bridge`."""

    winner: str  # "Blue" | "Red" | "Draw"
    duration_sec: float
    surviving_non_summon_count: tuple[int, int]
    blue_remaining_hp: float
    red_remaining_hp: float
    unit_first_casts: list[UnitFirstCastTruth] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObservedCombatOutcome":
        surv = data.get("surviving_non_summon_count", [0, 0])
        if len(surv) != 2:
            raise ValueError(f"surviving_non_summon_count must have 2 elements, got {surv!r}")
        casts = [UnitFirstCastTruth.from_dict(c) for c in data.get("unit_first_casts", [])]
        return cls(
            winner=str(data["winner"]),
            duration_sec=float(data["duration_sec"]),
            surviving_non_summon_count=(int(surv[0]), int(surv[1])),
            blue_remaining_hp=float(data.get("blue_remaining_hp", 0.0)),
            red_remaining_hp=float(data.get("red_remaining_hp", 0.0)),
            unit_first_casts=casts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner,
            "duration_sec": round(self.duration_sec, 6),
            "surviving_non_summon_count": [
                self.surviving_non_summon_count[0],
                self.surviving_non_summon_count[1],
            ],
            "blue_remaining_hp": round(self.blue_remaining_hp, 4),
            "red_remaining_hp": round(self.red_remaining_hp, 4),
            "unit_first_casts": [c.to_dict() for c in self.unit_first_casts],
        }


@dataclass
class CombatGroundTruth:
    """Single combat ground-truth record conforming to the `@bridge-sim` -> `@g5-flywheel` contract."""

    combat_id: str
    game_id: int
    stage_round: str
    stage: int
    seed: int
    matchup: dict[str, Any]
    observed: ObservedCombatOutcome
    visual_replay_track_b: Optional[dict[str, Any]] = None
    source: str = "live_bridge"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CombatGroundTruth":
        return cls(
            combat_id=str(data["combat_id"]),
            game_id=int(data.get("game_id", 0)),
            stage_round=str(data.get("stage_round", "4-1")),
            stage=int(data.get("stage", data.get("matchup", {}).get("stage", 4))),
            seed=int(data.get("seed", data.get("matchup", {}).get("seed", 0))),
            matchup=dict(data["matchup"]),
            observed=ObservedCombatOutcome.from_dict(data["observed"]),
            visual_replay_track_b=data.get("visual_replay_track_b"),
            source=str(data.get("source", "live_bridge")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "combat_id": self.combat_id,
            "game_id": self.game_id,
            "stage_round": self.stage_round,
            "stage": self.stage,
            "seed": self.seed,
            "matchup": self.matchup,
            "observed": self.observed.to_dict(),
            "source": self.source,
        }
        if self.visual_replay_track_b is not None:
            out["visual_replay_track_b"] = self.visual_replay_track_b
        return out

    def involved_entities(self) -> tuple[list[str], list[str], list[str]]:
        """Extracts sorted unique `(champion_ids, item_ids, augment_ids)` from `matchup`."""
        champs: set[str] = set()
        items: set[str] = set()
        augments: set[str] = set()
        for side_key in ("blue", "red"):
            side = self.matchup.get(side_key, {})
            for aug in side.get("augments", []):
                augments.add(str(aug))
            for unit in side.get("units", []):
                cid = unit.get("champion_id")
                if cid:
                    champs.add(str(cid))
                for item_id in unit.get("items", []):
                    items.add(str(item_id))
        return sorted(champs), sorted(items), sorted(augments)


@dataclass
class SimDistribution:
    """Parsed 1,000-seed distribution returned by `tft_py.simulate_g5_distribution`."""

    blue_wins: int
    red_wins: int
    draws: int
    total_runs: int
    blue_win_rate: float
    red_win_rate: float
    draw_rate: float
    elapsed_sec: float
    combats_per_sec: float
    aggregate_hash: int
    duration: QuantileSummary
    blue_survivors: QuantileSummary
    red_survivors: QuantileSummary
    blue_remaining_hp: QuantileSummary
    red_remaining_hp: QuantileSummary
    unit_first_casts: list[UnitFirstCastSim] = field(default_factory=list)

    @classmethod
    def from_tft_py_dict(cls, data: dict[str, Any]) -> "SimDistribution":
        return cls(
            blue_wins=int(data["blue_wins"]),
            red_wins=int(data["red_wins"]),
            draws=int(data["draws"]),
            total_runs=int(data["total_runs"]),
            blue_win_rate=float(data["blue_win_rate"]),
            red_win_rate=float(data["red_win_rate"]),
            draw_rate=float(data["draw_rate"]),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            combats_per_sec=float(data.get("combats_per_sec", 0.0)),
            aggregate_hash=int(data.get("aggregate_hash", 0)),
            duration=QuantileSummary.from_dict(data["duration"]),
            blue_survivors=QuantileSummary.from_dict(data["blue_survivors"]),
            red_survivors=QuantileSummary.from_dict(data["red_survivors"]),
            blue_remaining_hp=QuantileSummary.from_dict(data["blue_remaining_hp"]),
            red_remaining_hp=QuantileSummary.from_dict(data["red_remaining_hp"]),
            unit_first_casts=[
                UnitFirstCastSim.from_dict(u) for u in data.get("unit_first_casts", [])
            ],
        )

    def win_count_for(self, winner: str) -> int:
        if winner == "Blue":
            return self.blue_wins
        if winner == "Red":
            return self.red_wins
        if winner == "Draw":
            return self.draws
        raise ValueError(f"Unknown winner value: {winner!r}")

    def win_rate_for(self, winner: str) -> float:
        if winner == "Blue":
            return self.blue_win_rate
        if winner == "Red":
            return self.red_win_rate
        if winner == "Draw":
            return self.draw_rate
        raise ValueError(f"Unknown winner value: {winner!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "blue_wins": self.blue_wins,
            "red_wins": self.red_wins,
            "draws": self.draws,
            "total_runs": self.total_runs,
            "blue_win_rate": round(self.blue_win_rate, 6),
            "red_win_rate": round(self.red_win_rate, 6),
            "draw_rate": round(self.draw_rate, 6),
            "elapsed_sec": round(self.elapsed_sec, 6),
            "combats_per_sec": round(self.combats_per_sec, 2),
            "aggregate_hash": self.aggregate_hash,
            "duration": self.duration.to_dict(),
            "blue_survivors": self.blue_survivors.to_dict(),
            "red_survivors": self.red_survivors.to_dict(),
            "blue_remaining_hp": self.blue_remaining_hp.to_dict(),
            "red_remaining_hp": self.red_remaining_hp.to_dict(),
            "unit_first_casts": [u.to_dict() for u in self.unit_first_casts],
        }


@dataclass
class UnitFirstCastAlignment:
    """Alignment statistics comparing one unit's observed vs simulated first-cast timestamp."""

    unit_id: int
    team: str
    champion_id: str
    observed_sec: Optional[float]
    sim_cast_rate: float
    sim_mean_sec: Optional[float]
    sim_std_sec: Optional[float]
    sim_p05_sec: Optional[float]
    sim_p50_sec: Optional[float]
    sim_p95_sec: Optional[float]
    abs_error_sec: Optional[float]
    z_score: Optional[float]
    within_ci: bool
    severe_drift: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "team": self.team,
            "champion_id": self.champion_id,
            "observed_sec": _round_opt(self.observed_sec, 6),
            "sim_cast_rate": round(self.sim_cast_rate, 6),
            "sim_mean_sec": _round_opt(self.sim_mean_sec, 6),
            "sim_std_sec": _round_opt(self.sim_std_sec, 6),
            "sim_p05_sec": _round_opt(self.sim_p05_sec, 6),
            "sim_p50_sec": _round_opt(self.sim_p50_sec, 6),
            "sim_p95_sec": _round_opt(self.sim_p95_sec, 6),
            "abs_error_sec": _round_opt(self.abs_error_sec, 6),
            "z_score": _round_opt(self.z_score, 4),
            "within_ci": self.within_ci,
            "severe_drift": self.severe_drift,
            "reason": self.reason,
        }


@dataclass
class G5MatchupEvaluation:
    """Complete G5 1,000-seed reality-alignment evaluation for a single combat record."""

    combat_id: str
    game_id: int
    stage_round: str
    num_runs: int
    observed_winner: str
    observed_winner_prob: float
    winner_wilson_ci: tuple[float, float]
    brier_score: float
    log_likelihood: float
    winner_consistent: bool
    duration_within_ci: bool
    duration_error_sec: float
    duration_z_score: float
    blue_survivors_within_ci: bool
    red_survivors_within_ci: bool
    survivors_consistent: bool
    blue_hp_within_ci: bool
    red_hp_within_ci: bool
    remaining_hp_consistent: bool
    hp_mae: float
    hp_max_z_score: float
    first_cast_alignments: list[UnitFirstCastAlignment]
    first_cast_compared_count: int
    first_cast_within_ci_count: int
    first_cast_ci_rate: float
    first_cast_mae_sec: Optional[float]
    is_ood: bool
    ood_reasons: list[str]
    sim_distribution: SimDistribution
    observed_outcome: ObservedCombatOutcome
    involved_champions: list[str] = field(default_factory=list)
    involved_items: list[str] = field(default_factory=list)
    involved_augments: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "combat_id": self.combat_id,
            "game_id": self.game_id,
            "stage_round": self.stage_round,
            "num_runs": self.num_runs,
            "observed_winner": self.observed_winner,
            "observed_winner_prob": round(self.observed_winner_prob, 6),
            "winner_wilson_ci": [
                round(self.winner_wilson_ci[0], 6),
                round(self.winner_wilson_ci[1], 6),
            ],
            "brier_score": round(self.brier_score, 6),
            "log_likelihood": round(self.log_likelihood, 6),
            "winner_consistent": self.winner_consistent,
            "duration_within_ci": self.duration_within_ci,
            "duration_error_sec": round(self.duration_error_sec, 6),
            "duration_z_score": round(self.duration_z_score, 4),
            "blue_survivors_within_ci": self.blue_survivors_within_ci,
            "red_survivors_within_ci": self.red_survivors_within_ci,
            "survivors_consistent": self.survivors_consistent,
            "blue_hp_within_ci": self.blue_hp_within_ci,
            "red_hp_within_ci": self.red_hp_within_ci,
            "remaining_hp_consistent": self.remaining_hp_consistent,
            "hp_mae": round(self.hp_mae, 4),
            "hp_max_z_score": round(self.hp_max_z_score, 4),
            "first_cast_alignments": [a.to_dict() for a in self.first_cast_alignments],
            "first_cast_compared_count": self.first_cast_compared_count,
            "first_cast_within_ci_count": self.first_cast_within_ci_count,
            "first_cast_ci_rate": round(self.first_cast_ci_rate, 6),
            "first_cast_mae_sec": _round_opt(self.first_cast_mae_sec, 6),
            "is_ood": self.is_ood,
            "ood_reasons": list(self.ood_reasons),
            "involved_champions": list(self.involved_champions),
            "involved_items": list(self.involved_items),
            "involved_augments": list(self.involved_augments),
            "observed_outcome": self.observed_outcome.to_dict(),
            "sim_distribution": self.sim_distribution.to_dict(),
        }


@dataclass
class G5DivergenceTicket:
    """Actionable OOD bug-fix ticket automatically raised by the G5 Reality Alignment Gate."""

    ticket_id: str
    created_at: str
    combat_id: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    category: str  # "winner_ood" | "first_cast_drift" | "hp_survivor_drift" | "duration_drift" | "composite_ood"
    summary: str
    suspected_champions: list[str]
    suspected_items: list[str]
    suspected_traits: list[str]
    suspected_augments: list[str]
    observed_metrics: dict[str, Any]
    simulated_metrics: dict[str, Any]
    ood_reasons: list[str]
    track_a_replay_path: Optional[str] = None
    track_b_replay_path: Optional[str] = None
    status: str = "OPEN"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "G5DivergenceTicket":
        return cls(
            ticket_id=str(data["ticket_id"]),
            created_at=str(data["created_at"]),
            combat_id=str(data["combat_id"]),
            severity=str(data["severity"]),
            category=str(data["category"]),
            summary=str(data["summary"]),
            suspected_champions=list(data.get("suspected_champions", [])),
            suspected_items=list(data.get("suspected_items", [])),
            suspected_traits=list(data.get("suspected_traits", [])),
            suspected_augments=list(data.get("suspected_augments", [])),
            observed_metrics=dict(data.get("observed_metrics", {})),
            simulated_metrics=dict(data.get("simulated_metrics", {})),
            ood_reasons=list(data.get("ood_reasons", [])),
            track_a_replay_path=data.get("track_a_replay_path"),
            track_b_replay_path=data.get("track_b_replay_path"),
            status=str(data.get("status", "OPEN")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "created_at": self.created_at,
            "combat_id": self.combat_id,
            "severity": self.severity,
            "category": self.category,
            "summary": self.summary,
            "suspected_champions": list(self.suspected_champions),
            "suspected_items": list(self.suspected_items),
            "suspected_traits": list(self.suspected_traits),
            "suspected_augments": list(self.suspected_augments),
            "observed_metrics": self.observed_metrics,
            "simulated_metrics": self.simulated_metrics,
            "ood_reasons": list(self.ood_reasons),
            "track_a_replay_path": self.track_a_replay_path,
            "track_b_replay_path": self.track_b_replay_path,
            "status": self.status,
        }


@dataclass
class SwitchCandidateScore:
    """Evaluation summary of one candidate value for a PLAN §10 `SimConfig` switch."""

    value: Any
    composite_score: float
    log_likelihood: float
    first_cast_rmse_sec: float
    remaining_hp_mae: float
    duration_mae_sec: float
    winner_ci_rate: float
    first_cast_ci_rate: float
    probe_signature: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "composite_score": round(self.composite_score, 6),
            "log_likelihood": round(self.log_likelihood, 6),
            "first_cast_rmse_sec": round(self.first_cast_rmse_sec, 6),
            "remaining_hp_mae": round(self.remaining_hp_mae, 4),
            "duration_mae_sec": round(self.duration_mae_sec, 6),
            "winner_ci_rate": round(self.winner_ci_rate, 6),
            "first_cast_ci_rate": round(self.first_cast_ci_rate, 6),
            "probe_signature": self.probe_signature,
        }


@dataclass
class SwitchCalibrationResult:
    """Evidence and locked selection for one of the 9 PLAN §10 `SimConfig` switches."""

    switch_index: int
    switch_name: str
    config_path: str
    default_value: Any
    best_value: Any
    candidates_tested: list[SwitchCandidateScore]
    metric_delta: float
    discriminative_signal: float
    locked: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "switch_index": self.switch_index,
            "switch_name": self.switch_name,
            "config_path": self.config_path,
            "default_value": self.default_value,
            "best_value": self.best_value,
            "candidates_tested": [c.to_dict() for c in self.candidates_tested],
            "metric_delta": round(self.metric_delta, 6),
            "discriminative_signal": round(self.discriminative_signal, 6),
            "locked": self.locked,
            "rationale": self.rationale,
        }


@dataclass
class G5CalibrationReport:
    """Full 9-switch `SimConfig` auto-calibration report."""

    patch: str
    data_dir: str
    num_runs: int
    base_seed: int
    timestamp: str
    calibrated_config: dict[str, Any]
    switches: list[SwitchCalibrationResult]
    switches_locked_count: int
    total_switches: int
    all_switches_locked: bool
    output_config_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch": self.patch,
            "data_dir": self.data_dir,
            "num_runs": self.num_runs,
            "base_seed": self.base_seed,
            "timestamp": self.timestamp,
            "calibrated_config": self.calibrated_config,
            "switches": [s.to_dict() for s in self.switches],
            "switches_locked_count": self.switches_locked_count,
            "total_switches": self.total_switches,
            "all_switches_locked": self.all_switches_locked,
            "output_config_path": self.output_config_path,
        }


@dataclass
class GateCheckResult:
    """Pass/fail record for one individual M3/G5 gate condition."""

    check_id: str
    name: str
    passed: bool
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "metrics": self.metrics,
        }


@dataclass
class G5GateResult:
    """Official M3/G5 Reality Alignment Gate verdict & complete evidence bundle."""

    passed: bool
    timestamp: str
    patch: str
    data_dir: str
    bridge_dir: Optional[str]
    num_runs: int
    checks: list[GateCheckResult]
    corpus_size: int
    winner_ci_consistency: float
    first_cast_ci_consistency: float
    first_cast_mae_sec: float
    mean_brier_score: float
    mean_log_likelihood: float
    clean_ood_ticket_count: int
    ood_probe_ticket_count: int
    calibrated_config_path: Optional[str]
    dual_track_replay_paths: dict[str, str] = field(default_factory=dict)
    tickets: list[G5DivergenceTicket] = field(default_factory=list)
    ood_probe_tickets: list[G5DivergenceTicket] = field(default_factory=list)
    calibration_summary: dict[str, Any] = field(default_factory=dict)
    memory_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "timestamp": self.timestamp,
            "patch": self.patch,
            "data_dir": self.data_dir,
            "bridge_dir": self.bridge_dir,
            "num_runs": self.num_runs,
            "checks": [c.to_dict() for c in self.checks],
            "corpus_size": self.corpus_size,
            "winner_ci_consistency": round(self.winner_ci_consistency, 6),
            "first_cast_ci_consistency": round(self.first_cast_ci_consistency, 6),
            "first_cast_mae_sec": round(self.first_cast_mae_sec, 6),
            "mean_brier_score": round(self.mean_brier_score, 6),
            "mean_log_likelihood": round(self.mean_log_likelihood, 6),
            "clean_ood_ticket_count": self.clean_ood_ticket_count,
            "ood_probe_ticket_count": self.ood_probe_ticket_count,
            "calibrated_config_path": self.calibrated_config_path,
            "dual_track_replay_paths": dict(self.dual_track_replay_paths),
            "tickets": [t.to_dict() for t in self.tickets],
            "ood_probe_tickets": [t.to_dict() for t in self.ood_probe_tickets],
            "calibration_summary": self.calibration_summary,
            "memory_summary": self.memory_summary,
        }
