"""Autonomous Ranked Match Runner & Challenger Leaderboard Tracker (`PLAN_v3.0.md` §7.4, §8.1, §8.2, §11 M5).

Runnable as CLI:
    python -m autotft_bridge.dual_brain_runner --checkpoint <path> --games 20 --out-dir <dir> --seed 2026

Drives complete autonomous 8-player S19 matches strictly through the 1080p GUI pipeline:
    VirtualTftClient -> CaptureTap -> TimedVisionParser -> DualBrainAgent
    (EntityTransformer macro + AutoScoutMacro + tft-search OnlineSearchPositioningAdapter
     + CarouselReflexController) -> ClosedLoopGuiFsm -> VirtualTftClient

Verifies:
- 0 crashes, 0 deadlocks, 0 state desyncs (`audit_observation_consistency` + FSM readback)
- PLAN_v3.0 §8.1 30s prep-phase 6-window latency budget compliance
- Inference latency `< 30ms` hard SLA (`< 25ms` target)

Exports structured flywheel artifacts:
- `trajectories/game_XXXX.jsonl` (100% M3/M4 compatible schema)
- `combat_truth/combat_XXXX.json` & `combat_truth_corpus.json` (for G5 Reality Alignment Gate)
- `auto_scout_snapshots.jsonl` (full opponent boards/traits/augments for `OpponentAgent`)
- `high_regret_turns.jsonl` (high-regret `[2400]` obs + `[2040]` mask turns for `TrainingAgent`)
- `prep_budget_telemetry.json` (§8.1 6-window per-round latency telemetry)
- `ranked_ladder_report.json` (50-player Challenger Top-10 leaderboard tracker)
- `dual_brain_session_report.json` (full session report)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from .auto_scout import AutoScoutMacro, MatchmakingTracker
from .carousel import CarouselReflexController
from .contracts import (
    ApplyItemOrConsumableAction,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PlayerViewObservation,
)
from .dual_brain import (
    ALL_PREP_WINDOWS,
    DualBrainAgent,
    DualBrainConfig,
    HighRegretRecord,
    PrepWindowBudgetReport,
    VocabLockMismatchError,
)
from .input_fsm import ClosedLoopGuiFsm
from .layout_1080p import DEFAULT_DATA_DIR
from .recorder import CombatTruthCollector, GameTrajectoryWriter
from .runner import (
    CHALLENGER_LP_TABLE,
    CaptureTap,
    TimedVisionParser,
    _latency_summary,
)
from .search_integration import OnlineSearchPositioningAdapter, SearchAdapterConfig
from .tensor_encoder import PlayerViewTensorEncoder
from .virtual_client import VirtualTftClient

# Ensure `python/` and `crates/tft-py/python/` are importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
_TFT_PY_DIR = _REPO_ROOT / "crates" / "tft-py" / "python"
for _p in (str(_PYTHON_DIR), str(_TFT_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import tft_py  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - handled gracefully when unavailable
    tft_py = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Challenger Top-10 Ranked Ladder Tracker (PLAN_v3.0 §7.3, §11 M5)
# ---------------------------------------------------------------------------

DEFAULT_TOP10_THRESHOLD_LP: float = 1500.0
DEFAULT_LEADERBOARD_SIZE: int = 50
DEFAULT_INITIAL_LP: float = 1350.0


def _build_challenger_npc_leaderboard(
    leaderboard_size: int = DEFAULT_LEADERBOARD_SIZE,
    top10_threshold_lp: float = DEFAULT_TOP10_THRESHOLD_LP,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build deterministic `(leaderboard_size - 1)` NPC Challenger rivals anchored around `top10_threshold_lp`.

    Ranks 1..9 sit above `top10_threshold_lp` (`1514..1825 LP`), while NPC #10 sits right at
    `top10_threshold_lp - 4` (`1496 LP`) so reaching `>= 1500 LP` places the agent strictly
    inside Top 10 Challenger (`rank <= 10` AND `lp >= 1500 LP`).
    """
    n_npcs = max(1, int(leaderboard_size) - 1)
    rng = random.Random(int(seed) ^ 0xC4A1_1E6E)
    top9_offsets = [325.0, 270.0, 220.0, 175.0, 135.0, 98.0, 66.0, 38.0, 14.0]
    npcs: list[dict[str, Any]] = []

    for idx in range(n_npcs):
        if idx < len(top9_offsets):
            jitter = rng.uniform(-3.0, 3.0)
            lp = round(top10_threshold_lp + top9_offsets[idx] + jitter, 1)
        elif idx == 9:
            # 10th NPC anchored immediately below Top-10 cutoff so >= 1500 LP guarantees Rank <= 10
            lp = round(top10_threshold_lp - 4.0, 1)
        else:
            # Smoothly descend across Ranks 11..49 from (threshold - 18) down to ~820 LP
            frac = float(idx - 9) / float(max(1, n_npcs - 10))
            base = (top10_threshold_lp - 18.0) - frac * (top10_threshold_lp - 18.0 - 820.0)
            jitter = rng.uniform(-4.0, 4.0)
            lp = round(max(600.0, base + jitter), 1)
        npcs.append(
            {
                "player_id": f"Challenger_NPC_{idx + 1:02d}",
                "lp": lp,
                "is_agent": False,
            }
        )

    # Guarantee strictly descending NPC LP ordering and exact Top-10 anchor invariant
    npcs.sort(key=lambda row: (-row["lp"], row["player_id"]))
    if len(npcs) >= 10:
        if npcs[8]["lp"] < top10_threshold_lp + 5.0:
            npcs[8]["lp"] = round(top10_threshold_lp + 10.0, 1)
        if npcs[9]["lp"] >= top10_threshold_lp:
            npcs[9]["lp"] = round(top10_threshold_lp - 4.0, 1)
    return npcs


class RankedLadderTracker:
    """Tracks Challenger LP progression & server rank against a 50-player Challenger leaderboard."""

    def __init__(
        self,
        initial_lp: float = DEFAULT_INITIAL_LP,
        leaderboard_size: int = DEFAULT_LEADERBOARD_SIZE,
        top10_threshold_lp: float = DEFAULT_TOP10_THRESHOLD_LP,
        seed: int = 2026,
        agent_name: str = "AutoTFT_DualBrain",
        lp_table: tuple[float, ...] = CHALLENGER_LP_TABLE,
    ) -> None:
        if len(lp_table) != 8:
            raise ValueError(f"lp_table must have exactly 8 entries, got {len(lp_table)}")
        self.initial_lp: float = float(initial_lp)
        self.current_lp: float = float(initial_lp)
        self.peak_lp: float = float(initial_lp)
        self.leaderboard_size: int = max(10, int(leaderboard_size))
        self.top10_threshold_lp: float = float(top10_threshold_lp)
        self.seed: int = int(seed)
        self.agent_name: str = str(agent_name)
        self.lp_table: tuple[float, ...] = tuple(float(x) for x in lp_table)

        self._npcs: list[dict[str, Any]] = _build_challenger_npc_leaderboard(
            leaderboard_size=self.leaderboard_size,
            top10_threshold_lp=self.top10_threshold_lp,
            seed=self.seed,
        )
        self.placements: list[int] = []
        self.lp_history: list[dict[str, Any]] = []
        self.best_rank: int = self.compute_rank(self.current_lp)

    def compute_rank(self, lp: float | None = None) -> int:
        """Compute 1-indexed server rank among the `leaderboard_size`-player Challenger ladder."""
        val = self.current_lp if lp is None else float(lp)
        higher = sum(1 for npc in self._npcs if float(npc["lp"]) > val)
        return higher + 1

    @property
    def server_rank(self) -> int:
        return self.compute_rank(self.current_lp)

    @property
    def games_played(self) -> int:
        return len(self.placements)

    @property
    def top4_rate(self) -> float:
        if not self.placements:
            return 0.0
        return sum(1 for p in self.placements if p <= 4) / float(len(self.placements))

    @property
    def win_rate(self) -> float:
        if not self.placements:
            return 0.0
        return sum(1 for p in self.placements if p == 1) / float(len(self.placements))

    @property
    def avg_placement(self) -> float:
        if not self.placements:
            return 0.0
        return sum(self.placements) / float(len(self.placements))

    @property
    def avg_lp_per_game(self) -> float:
        if not self.placements:
            return 0.0
        return (self.current_lp - self.initial_lp) / float(len(self.placements))

    @property
    def is_top10_challenger(self) -> bool:
        return self.current_lp >= self.top10_threshold_lp and self.server_rank <= 10

    @property
    def peak_is_top10_challenger(self) -> bool:
        return self.peak_lp >= self.top10_threshold_lp and self.best_rank <= 10

    def record_game(
        self,
        placement: int,
        game_id: int | None = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """Record one completed 8-player ranked match and update Challenger LP & rank."""
        pl = int(placement)
        if not (1 <= pl <= 8):
            raise ValueError(f"Placement must be in 1..8, got {placement}")
        lp_before = self.current_lp
        lp_delta = self.lp_table[pl - 1]
        self.current_lp = max(0.0, round(self.current_lp + lp_delta, 2))
        if self.current_lp > self.peak_lp:
            self.peak_lp = self.current_lp

        self.placements.append(pl)
        rank_after = self.server_rank
        if rank_after < self.best_rank:
            self.best_rank = rank_after

        entry = {
            "match_index": len(self.placements),
            "game_id": int(game_id) if game_id is not None else (len(self.placements) - 1),
            "model_id": str(model_id),
            "placement": pl,
            "lp_before": round(lp_before, 2),
            "lp_delta": round(lp_delta, 2),
            "lp_after": round(self.current_lp, 2),
            "server_rank": rank_after,
            "is_top10_challenger": self.is_top10_challenger,
        }
        self.lp_history.append(entry)
        return entry

    def leaderboard(self, top_n: int = 15) -> list[dict[str, Any]]:
        """Return the top-N sorted Challenger leaderboard entries including the agent."""
        combined = list(self._npcs) + [
            {
                "player_id": self.agent_name,
                "lp": round(self.current_lp, 2),
                "is_agent": True,
            }
        ]
        # Tie-break: agent ranked after strictly higher NPCs, before equal/lower NPCs
        combined.sort(key=lambda row: (-float(row["lp"]), 0 if row["is_agent"] else 1, row["player_id"]))
        ranked: list[dict[str, Any]] = []
        for idx, row in enumerate(combined[: max(1, int(top_n))], start=1):
            ranked.append(
                {
                    "rank": idx,
                    "player_id": row["player_id"],
                    "lp": round(float(row["lp"]), 2),
                    "is_agent": bool(row["is_agent"]),
                }
            )
        return ranked

    def summary(self) -> dict[str, Any]:
        dist = {str(p): 0 for p in range(1, 9)}
        for p in self.placements:
            dist[str(p)] += 1
        return {
            "agent_name": self.agent_name,
            "leaderboard_size": self.leaderboard_size,
            "top10_threshold_lp": round(self.top10_threshold_lp, 2),
            "lp_table": list(self.lp_table),
            "games_played": self.games_played,
            "initial_lp": round(self.initial_lp, 2),
            "current_lp": round(self.current_lp, 2),
            "lp_gain_total": round(self.current_lp - self.initial_lp, 2),
            "peak_lp": round(self.peak_lp, 2),
            "server_rank": self.server_rank,
            "best_rank": self.best_rank,
            "is_top10_challenger": self.is_top10_challenger,
            "peak_is_top10_challenger": self.peak_is_top10_challenger,
            "top4_rate": round(self.top4_rate, 4),
            "win_rate": round(self.win_rate, 4),
            "avg_placement": round(self.avg_placement, 3),
            "avg_lp_per_game": round(self.avg_lp_per_game, 3),
            "placement_distribution": dist,
            "lp_history": list(self.lp_history),
            "leaderboard_top15": self.leaderboard(top_n=15),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_lp": self.initial_lp,
            "current_lp": self.current_lp,
            "peak_lp": self.peak_lp,
            "best_rank": self.best_rank,
            "leaderboard_size": self.leaderboard_size,
            "top10_threshold_lp": self.top10_threshold_lp,
            "seed": self.seed,
            "agent_name": self.agent_name,
            "lp_table": list(self.lp_table),
            "placements": list(self.placements),
            "lp_history": list(self.lp_history),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RankedLadderTracker":
        tracker = cls(
            initial_lp=float(payload.get("initial_lp", DEFAULT_INITIAL_LP)),
            leaderboard_size=int(payload.get("leaderboard_size", DEFAULT_LEADERBOARD_SIZE)),
            top10_threshold_lp=float(payload.get("top10_threshold_lp", DEFAULT_TOP10_THRESHOLD_LP)),
            seed=int(payload.get("seed", 2026)),
            agent_name=str(payload.get("agent_name", "AutoTFT_DualBrain")),
            lp_table=tuple(float(x) for x in payload.get("lp_table", CHALLENGER_LP_TABLE)),
        )
        tracker.current_lp = float(payload.get("current_lp", tracker.initial_lp))
        tracker.peak_lp = float(payload.get("peak_lp", tracker.current_lp))
        tracker.placements = [int(p) for p in payload.get("placements", [])]
        tracker.lp_history = [dict(x) for x in payload.get("lp_history", [])]
        tracker.best_rank = int(payload.get("best_rank", tracker.compute_rank(tracker.peak_lp)))
        return tracker


# ---------------------------------------------------------------------------
# Policy / Checkpoint Loader Helper
# ---------------------------------------------------------------------------


def load_dual_brain_policy(
    policy_or_checkpoint: Any,
    data_dir: str | Path | None = None,
    expected_vocab_hash: str | None = None,
) -> Any:
    """Resolve a live policy object OR load an `EntityTransformer` checkpoint from disk."""
    if not isinstance(policy_or_checkpoint, (str, Path)):
        return policy_or_checkpoint

    ckpt_path = Path(policy_or_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Dual-Brain checkpoint not found: {ckpt_path}")

    resolved_data = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    # 0. Support PyTorch GPU checkpoints (`.pt` / `.meta.json`, e.g. 28M/29M `TFT-GPU-28M-A4.pt`)
    if ckpt_path.suffix.lower() == ".pt" or ckpt_path.name.endswith(".meta.json"):
        from autotft_rl.gpu_model import GpuEntityTransformerPolicy  # type: ignore[import-not-found]
        from autotft_rl.model import ContractValidationError  # type: ignore[import-not-found]

        try:
            return GpuEntityTransformerPolicy.load_checkpoint(
                ckpt_path,
                expected_vocab_hash=expected_vocab_hash,
                data_dir=resolved_data,
                load_optimizer=False,
            )
        except ContractValidationError as exc:
            raise VocabLockMismatchError(str(exc)) from exc

    # 1. Prefer `autotft_rl.model.EntityTransformerPolicy.load_checkpoint` when available
    try:
        from autotft_rl.model import (  # type: ignore[import-not-found]
            ContractValidationError,
            EntityTransformerPolicy,
        )

        try:
            return EntityTransformerPolicy.load_checkpoint(
                ckpt_path,
                expected_vocab_hash=expected_vocab_hash,
                data_dir=resolved_data,
            )
        except ContractValidationError as exc:
            raise VocabLockMismatchError(str(exc)) from exc
    except ImportError:
        pass

    # 2. Fallback to loading directly via `tft_py.EntityTransformer.load_checkpoint`
    if tft_py is not None and hasattr(tft_py, "EntityTransformer"):
        return tft_py.EntityTransformer.load_checkpoint(str(ckpt_path))

    raise RuntimeError(
        "Unable to load neural checkpoint: neither `autotft_rl.model.EntityTransformerPolicy` "
        "nor `tft_py.EntityTransformer` is available."
    )


# ---------------------------------------------------------------------------
# Single Autonomous Dual-Brain GUI Match
# ---------------------------------------------------------------------------


def _serialize_auto_scout_snapshot(
    game_id: int,
    seed: int,
    stage_round: str,
    stage: int,
    round_num: int,
    candidate_mask: int,
    elapsed_ms: float,
    returned_home: bool,
    opponents: dict[int, OpponentScoutView],
) -> dict[str, Any]:
    """Serialize full opponent board/trait/augment snapshot for `OpponentAgent` clustering."""
    return {
        "record_type": "auto_scout_snapshot",
        "game_id": int(game_id),
        "seed": int(seed),
        "stage_round": str(stage_round),
        "stage": int(stage),
        "round_num": int(round_num),
        "candidate_opponents_mask": int(candidate_mask),
        "elapsed_ms": round(float(elapsed_ms), 4),
        "returned_home": bool(returned_home),
        "opponents": [
            {
                "seat_idx": int(opp.seat_idx),
                "hp": int(opp.hp),
                "alive": bool(opp.alive),
                "level": int(opp.level),
                "gold_tier": int(opp.gold_tier),
                "augments": list(opp.augments),
                "active_traits": {str(k): int(v) for k, v in opp.active_traits.items()},
                "is_candidate_opponent": bool(opp.is_candidate_opponent),
                "units": [
                    {
                        "champion_id": str(u.champion_id),
                        "star": int(u.star),
                        "row": int(u.row),
                        "col": int(u.col),
                        "items": list(u.items),
                    }
                    for u in opp.units
                ],
            }
            for _seat, opp in sorted(opponents.items())
        ],
    }


@dataclass(slots=True)
class DualBrainGameResult:
    game_id: int
    seed: int
    model_id: str
    vocab_hash: str
    patch: str
    completed: bool
    placement: int | None
    rounds_played: int
    combats_recorded: int
    first_casts_observed: int
    audit_mismatches: list[str] = field(default_factory=list)
    fsm_desyncs: int = 0
    actions_attempted: int = 0
    actions_verified: int = 0
    actions_failed: int = 0
    retries_recovered: int = 0
    occlusion_frames_skipped: int = 0
    faults_swallowed_clicks: int = 0
    faults_occlusion_frames: int = 0
    carousel_snipes_triggered: int = 0
    carousels_played: int = 0
    carousel_retargets: int = 0
    carousel_retarget_latencies_ms: list[float] = field(default_factory=list)
    scouts_run: int = 0
    opponents_scouted: int = 0
    scout_latencies_ms: list[float] = field(default_factory=list)
    scout_returned_home_ok: int = 0
    online_searches_run: int = 0
    online_search_swaps_executed: int = 0
    online_search_equips_executed: int = 0
    online_search_latencies_ms: list[float] = field(default_factory=list)
    online_search_score_gains: list[float] = field(default_factory=list)
    online_search_backends: list[str] = field(default_factory=list)
    pvp_combats: int = 0
    pvp_wins: int = 0
    pvp_draws: int = 0
    stage4_plus_combats: int = 0
    stage4_plus_wins: int = 0
    stage4_plus_draws: int = 0
    macro_steps_total: int = 0
    inference_latencies_ms: list[float] = field(default_factory=list)
    action_latencies_ms: list[float] = field(default_factory=list)
    capture_latencies_ms: list[float] = field(default_factory=list)
    vision_latencies_ms: list[float] = field(default_factory=list)
    prep_budget_reports: list[PrepWindowBudgetReport] = field(default_factory=list)
    auto_scout_snapshots: list[dict[str, Any]] = field(default_factory=list)
    high_regret_records: list[HighRegretRecord] = field(default_factory=list)
    elapsed_sec: float = 0.0
    error: str | None = None


def run_dual_brain_game(
    game_id: int,
    seed: int,
    out_dir: str | Path,
    policy: Any,
    truth_collector: CombatTruthCollector | None = None,
    config: DualBrainConfig | None = None,
    data_dir: str | Path | None = None,
    swallowed_click_rate: float = 0.08,
    occlusion_frame_rate: float = 0.04,
    carousel_snipe_enabled: bool = True,
    combat_keyframe_stride: int = 30,
    write_trajectory: bool = True,
    max_phase_iterations: int = 250,
    online_search_adapter: OnlineSearchPositioningAdapter | None = None,
    search_config: SearchAdapterConfig | None = None,
    encoder: PlayerViewTensorEncoder | None = None,
) -> DualBrainGameResult:
    """Run one complete autonomous 8-player GUI match using `DualBrainAgent`."""
    t_game = time.perf_counter()
    resolved_data = Path(data_dir) if data_dir is not None else (
        Path(config.data_dir) if (config is not None and config.data_dir is not None) else DEFAULT_DATA_DIR
    )
    eff_config = config if config is not None else DualBrainConfig(data_dir=resolved_data)
    if eff_config.data_dir is None:
        eff_config.data_dir = resolved_data

    eff_encoder = encoder if encoder is not None else PlayerViewTensorEncoder(resolved_data)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    eff_collector = (
        truth_collector
        if truth_collector is not None
        else CombatTruthCollector(out_path, data_dir=resolved_data)
    )

    # Validate policy contract & construct DualBrainAgent up-front (fail-fast on vocab mismatch!)
    search_adapter: OnlineSearchPositioningAdapter | None = None
    if eff_config.enable_online_search:
        search_adapter = (
            online_search_adapter
            if online_search_adapter is not None
            else OnlineSearchPositioningAdapter(
                data_dir=resolved_data,
                config=search_config
                if search_config is not None
                else SearchAdapterConfig(
                    seeds_per_opponent=24,
                    max_candidates=64,
                    time_budget_ms=int(eff_config.search_solver_limit_ms),
                    risk_mode="Auto",
                    low_hp_threshold=30,
                    min_stage_to_search=2,
                    min_score_gain=0.05,
                    max_actions_to_execute=10,
                    backend="auto",
                    allow_python_fallback=True,
                ),
            )
        )

    client = VirtualTftClient(
        seed=seed,
        data_dir=resolved_data,
        swallowed_click_rate=swallowed_click_rate,
        occlusion_frame_rate=occlusion_frame_rate,
        carousel_snipe_enabled=carousel_snipe_enabled,
        combat_keyframe_stride=combat_keyframe_stride,
        max_consecutive_swallows=1,
    )
    cap_tap = CaptureTap(client)
    parser = TimedVisionParser(registry=client.registry)
    mm_tracker = MatchmakingTracker(self_seat=0)
    auto_scout = AutoScoutMacro(
        capture=cap_tap,
        input_backend=client,
        parser=parser,
        tracker=mm_tracker,
        mode="click",
        budget_sec=eff_config.scout_budget_ms / 1000.0,
        transition_timeout_sec=0.18,
        poll_interval_sec=0.0,
        max_retries_per_seat=2,
        max_polls_per_attempt=4,
    )
    fsm = ClosedLoopGuiFsm(
        capture=cap_tap,
        input_backend=client,
        parser=parser,
        readback_window_sec=0.0,
        poll_interval_sec=0.0,
        retry_backoff_sec=0.0,
        max_retries=2,
        max_polls_per_attempt=4,
        max_occlusion_polls=6,
        drag_duration_sec=0.0,
        use_hotkeys=True,
    )
    carousel_ctrl = CarouselReflexController(
        input_backend=client,
        registry=client.registry,
        little_legend_speed_px_per_sec=440.0,
        default_omega_rad_per_sec=0.52,
    )
    agent = DualBrainAgent(
        policy=policy,
        encoder=eff_encoder,
        search_adapter=search_adapter,
        auto_scout=auto_scout,
        carousel_ctrl=carousel_ctrl,
        config=eff_config,
    )
    agent.reset_game(game_id=game_id, seed=seed)

    res = DualBrainGameResult(
        game_id=game_id,
        seed=seed,
        model_id=agent.model_id,
        vocab_hash=agent.vocab_hash,
        patch=agent.patch,
        completed=False,
        placement=None,
        rounds_played=0,
        combats_recorded=0,
        first_casts_observed=0,
    )

    traj_writer: GameTrajectoryWriter | None = None
    if write_trajectory:
        traj_writer = GameTrajectoryWriter(
            out_path / "trajectories" / f"game_{game_id:04d}.jsonl",
            game_id=game_id,
            seed=seed,
        )

    seen_rounds: set[str] = set()
    last_prep_obs: PlayerViewObservation | None = None
    last_scouted_opponents: dict[int, OpponentScoutView] = {}
    pending_combat_context: dict[str, Any] | None = None

    def _audit(obs: PlayerViewObservation, context: str) -> list[str]:
        if obs.occluded:
            return []
        mismatches = client.audit_observation_consistency(obs)
        if mismatches:
            tagged = [f"[{context}] {m}" for m in mismatches]
            res.audit_mismatches.extend(tagged)
            return tagged
        return []

    try:
        for _phase_iter in range(max_phase_iterations):
            obs = fsm.refresh_observation()
            _audit(obs, f"phase_entry:{obs.stage_round}:{obs.phase}")
            if obs.stage_round:
                seen_rounds.add(obs.stage_round)

            # Complete pending high-regret evaluation once post-combat visual HP is observed
            if pending_combat_context is not None and obs.phase in ("prep", "carousel", "gameover"):
                ctx = pending_combat_context
                pending_combat_context = None
                agent.record_combat_outcome(
                    stage_round=ctx["stage_round"],
                    stage=ctx["stage"],
                    round_num=ctx["round_num"],
                    hp_before=ctx["hp_before"],
                    hp_after=obs.hp,
                    winner=ctx["winner"],
                    opponent_seat=ctx["opponent_seat"],
                    candidate_opponents_mask=ctx["candidate_opponents_mask"],
                )

            if obs.phase == "gameover":
                res.completed = True
                res.placement = obs.placement_if_done
                break

            # ---------------------------------------------------------------
            # Phase 1: Carousel (Neural/Value-Ranked CarouselReflexController)
            # ---------------------------------------------------------------
            if obs.phase == "carousel":
                res.carousels_played += 1
                carousel_ctrl.reset()
                carousel_ctrl.scorer = agent.make_carousel_scorer(last_prep_obs)
                retarget_before = carousel_ctrl.retarget_count
                lat_before = len(carousel_ctrl.retarget_latencies_ms)
                c_steps = 0
                last_dec = None
                c_round = obs.stage_round

                cur_obs = obs
                for _ in range(180):
                    if cur_obs.phase != "carousel":
                        break
                    last_dec = carousel_ctrl.step(cur_obs)
                    c_steps += 1
                    nxt = parser.parse(cap_tap.capture())
                    if not nxt.occluded:
                        _audit(nxt, f"carousel:{c_round}:{c_steps}")
                    cur_obs = nxt

                new_retargets = carousel_ctrl.retarget_count - retarget_before
                new_lats = carousel_ctrl.retarget_latencies_ms[lat_before:]
                res.carousel_retargets += new_retargets
                res.carousel_retarget_latencies_ms.extend(new_lats)
                if traj_writer is not None:
                    traj_writer.log_carousel(
                        stage_round=c_round,
                        steps=c_steps,
                        retarget_count=new_retargets,
                        retarget_latencies_ms=new_lats,
                        target_champion_id=last_dec.target_champion_id if last_dec else None,
                        target_item_id=last_dec.target_item_id if last_dec else None,
                    )
                continue

            # ---------------------------------------------------------------
            # Phase 2: Prep (DualBrainAgent 6-Window §8.1 Execution)
            # ---------------------------------------------------------------
            if obs.phase == "prep":
                prep_res = agent.run_prep_phase(
                    fsm=fsm,
                    initial_obs=obs,
                    auto_scout=auto_scout,
                    search_adapter=search_adapter,
                    audit_fn=_audit,
                    traj_writer=traj_writer,
                    seed_offset=seed + res.online_searches_run * 31,
                    vision_latencies_source=parser.parse_latencies_ms,
                )
                last_prep_obs = prep_res.last_prep_obs
                res.macro_steps_total += prep_res.budget_report.macro_steps
                res.inference_latencies_ms.extend(prep_res.inference_latencies_ms)
                for exec_r in prep_res.action_exec_results:
                    res.action_latencies_ms.append(exec_r.latency_ms)

                if prep_res.scout_result is not None:
                    sr = prep_res.scout_result
                    res.scouts_run += 1
                    res.opponents_scouted += sr.opponents_scouted
                    res.scout_latencies_ms.append(sr.elapsed_ms)
                    if sr.returned_home:
                        res.scout_returned_home_ok += 1
                    last_scouted_opponents = dict(sr.opponents)
                    res.auto_scout_snapshots.append(
                        _serialize_auto_scout_snapshot(
                            game_id=game_id,
                            seed=seed,
                            stage_round=last_prep_obs.stage_round,
                            stage=last_prep_obs.stage,
                            round_num=last_prep_obs.round_num,
                            candidate_mask=sr.candidate_opponents_mask,
                            elapsed_ms=sr.elapsed_ms,
                            returned_home=sr.returned_home,
                            opponents=sr.opponents,
                        )
                    )

                if prep_res.search_plan is not None and prep_res.search_plan.used_backend != "skipped":
                    sp = prep_res.search_plan
                    res.online_searches_run += 1
                    res.online_search_latencies_ms.append(sp.elapsed_ms)
                    res.online_search_score_gains.append(sp.score_gain)
                    res.online_search_backends.append(sp.used_backend)
                for pos_exec in prep_res.positioning_exec_results:
                    if pos_exec.success:
                        if isinstance(pos_exec.action, MoveOrSwapUnitAction):
                            res.online_search_swaps_executed += 1
                        elif isinstance(pos_exec.action, ApplyItemOrConsumableAction):
                            res.online_search_equips_executed += 1

                cur_obs = prep_res.final_obs

                # Capture combat keyframes & G5 truth immediately if EndPrepPhase entered combat
                if cur_obs.phase == "combat":
                    opening_fb = cap_tap.last_frame
                    assert opening_fb is not None
                    combat_frames = [parser.parse_combat_frame(opening_fb)]
                    opening_full_obs = cur_obs

                    for _cf_i in range(2000):
                        last_cf = combat_frames[-1]
                        if last_cf.winner is not None and not last_cf.active:
                            break
                        fb = cap_tap.capture()
                        cfr = parser.parse_combat_frame(fb)
                        combat_frames.append(cfr)

                    gt_meta = client.get_last_combat_ground_truth_meta() or {}
                    combat_seed = int(gt_meta.get("combat_seed", seed + res.combats_recorded))
                    opp_seat = gt_meta.get("opponent_seat")

                    truth_rec = eff_collector.build_combat_truth_record(
                        game_id=game_id,
                        stage_round=opening_full_obs.stage_round,
                        stage=opening_full_obs.stage,
                        seed=combat_seed,
                        pre_combat_obs=last_prep_obs or opening_full_obs,
                        combat_frames=combat_frames,
                        combat_opening_obs=opening_full_obs,
                        scouted_opponents=last_scouted_opponents,
                    )
                    if truth_rec is not None:
                        res.combats_recorded += 1
                        res.first_casts_observed += len(truth_rec["observed"]["unit_first_casts"])
                        if traj_writer is not None:
                            traj_writer.log_combat_summary(truth_rec)

                    c_winner = (
                        str(truth_rec["observed"]["winner"])
                        if truth_rec is not None
                        else str(gt_meta.get("winner", "Draw"))
                    )
                    if c_winner in ("Blue", "Red", "Draw"):
                        res.pvp_combats += 1
                        if c_winner == "Blue":
                            res.pvp_wins += 1
                        elif c_winner == "Draw":
                            res.pvp_draws += 1
                        if opening_full_obs.stage >= 4:
                            res.stage4_plus_combats += 1
                            if c_winner == "Blue":
                                res.stage4_plus_wins += 1
                            elif c_winner == "Draw":
                                res.stage4_plus_draws += 1

                    # Queue post-combat HP delta check for HighRegretRecord once next screen renders
                    pending_combat_context = {
                        "stage_round": opening_full_obs.stage_round,
                        "stage": opening_full_obs.stage,
                        "round_num": opening_full_obs.round_num,
                        "hp_before": last_prep_obs.hp if last_prep_obs is not None else opening_full_obs.hp,
                        "winner": c_winner,
                        "opponent_seat": int(opp_seat) if isinstance(opp_seat, int) else None,
                        "candidate_opponents_mask": (
                            last_prep_obs.candidate_opponents_mask
                            if last_prep_obs is not None
                            else opening_full_obs.candidate_opponents_mask
                        ),
                    }

                    alive_now = [0] + [o.seat_idx for o in opening_full_obs.opponents if o.alive]
                    if isinstance(opp_seat, int):
                        mm_tracker.record_opponent_faced(opp_seat, alive_seats=alive_now)

                    client.click(960, 540, button="left")
                continue

            # Fallback if entered combat directly on outer loop iteration
            if obs.phase == "combat":
                opening_fb = cap_tap.last_frame
                if opening_fb is not None:
                    cfr = parser.parse_combat_frame(opening_fb)
                    for _ in range(2000):
                        if cfr.winner is not None and not cfr.active:
                            break
                        cfr = parser.parse_combat_frame(cap_tap.capture())
                client.click(960, 540, button="left")
                continue

    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
    finally:
        final_pl = res.placement if (res.placement is not None and 1 <= res.placement <= 8) else 8
        res.high_regret_records = agent.finalize_game_high_regret(final_pl)
        res.prep_budget_reports = list(agent.budget_reports)
        res.rounds_played = len(seen_rounds)
        res.fsm_desyncs = fsm.desync_count
        res.actions_attempted = fsm.actions_attempted
        res.actions_verified = fsm.actions_verified
        res.actions_failed = fsm.actions_failed_after_retries
        res.retries_recovered = fsm.retries_recovered
        res.occlusion_frames_skipped = fsm.occlusion_frames_skipped
        res.faults_swallowed_clicks = client.faults_swallowed_clicks
        res.faults_occlusion_frames = client.faults_occlusion_frames
        res.carousel_snipes_triggered = client.carousel_snipes_triggered
        res.capture_latencies_ms = list(cap_tap.latencies_ms)
        res.vision_latencies_ms = list(parser.parse_latencies_ms) + list(parser.combat_parse_latencies_ms)
        res.elapsed_sec = time.perf_counter() - t_game

        if traj_writer is not None:
            traj_writer.log_game_end(
                placement=final_pl,
                rounds_played=res.rounds_played,
                combats_recorded=res.combats_recorded,
                desync_count=len(res.audit_mismatches) + res.fsm_desyncs,
                elapsed_sec=res.elapsed_sec,
            )
            traj_writer.close()
        cap_tap.close()

    return res


# ---------------------------------------------------------------------------
# Multi-Game Autonomous Ranked Session Runner
# ---------------------------------------------------------------------------


def _aggregate_prep_budget_reports(
    reports: list[PrepWindowBudgetReport],
) -> dict[str, Any]:
    if not reports:
        return {
            "rounds_evaluated": 0,
            "compliant_rounds": 0,
            "compliance_rate": 1.0,
            "all_windows_within_budget": True,
            "window_compliance_rates": {w: 1.0 for w in ALL_PREP_WINDOWS},
            "orbs_modals_ms": _latency_summary([]),
            "macro_ms": _latency_summary([]),
            "scout_ms": _latency_summary([]),
            "search_ms": _latency_summary([]),
            "positioning_ms": _latency_summary([]),
            "remaining_buffer_ms": _latency_summary([]),
            "sample_violations": [],
        }

    n = len(reports)
    compliant = sum(1 for r in reports if r.within_all_budgets)
    win_rates = {
        w: round(sum(1 for r in reports if r.window_compliance.get(w, True)) / float(n), 5)
        for w in ALL_PREP_WINDOWS
    }
    violations: list[str] = []
    for r in reports:
        if r.violations and len(violations) < 20:
            for v in r.violations:
                violations.append(f"[{r.stage_round}] {v}")
                if len(violations) >= 20:
                    break

    return {
        "rounds_evaluated": n,
        "compliant_rounds": compliant,
        "compliance_rate": round(compliant / float(n), 5),
        "all_windows_within_budget": compliant == n,
        "window_compliance_rates": win_rates,
        "orbs_modals_ms": _latency_summary([r.orbs_modals_ms for r in reports]),
        "macro_ms": _latency_summary([r.macro_ms for r in reports]),
        "scout_ms": _latency_summary([r.scout_ms for r in reports if r.scout_opponents_count > 0]),
        "search_ms": _latency_summary([r.search_ms for r in reports if r.search_backend != "skipped"]),
        "positioning_ms": _latency_summary(
            [r.positioning_ms for r in reports if (r.positioning_swaps + r.positioning_equips) > 0]
        ),
        "remaining_buffer_ms": _latency_summary([r.remaining_buffer_ms for r in reports]),
        "sample_violations": violations,
    }


def run_dual_brain_ranked_session(
    policy_or_checkpoint: Any,
    num_games: int = 20,
    out_dir: str | Path = Path("data/m5_artifacts/dual_brain_session"),
    base_seed: int = 2026,
    data_dir: str | Path | None = None,
    config: DualBrainConfig | None = None,
    search_config: SearchAdapterConfig | None = None,
    initial_lp: float = DEFAULT_INITIAL_LP,
    ladder_tracker: RankedLadderTracker | None = None,
    swallowed_click_rate: float = 0.08,
    occlusion_frame_rate: float = 0.04,
    carousel_snipe_enabled: bool = True,
    combat_keyframe_stride: int = 30,
    write_trajectories: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run an autonomous multi-game Dual-Brain ranked session & export all flywheel artifacts."""
    t_session = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_data = Path(data_dir) if data_dir is not None else (
        Path(config.data_dir) if (config is not None and config.data_dir is not None) else DEFAULT_DATA_DIR
    )

    eff_config = config if config is not None else DualBrainConfig(data_dir=resolved_data)
    if eff_config.data_dir is None:
        eff_config.data_dir = resolved_data

    encoder = PlayerViewTensorEncoder(resolved_data)
    policy = load_dual_brain_policy(
        policy_or_checkpoint,
        data_dir=resolved_data,
        expected_vocab_hash=encoder.vocab_hash if eff_config.strict_vocab_lock else None,
    )

    # Clear stale combat truth JSONs from previous runs in the same output dir
    combat_dir = out_path / "combat_truth"
    if combat_dir.exists():
        for stale in combat_dir.glob("*.json"):
            try:
                stale.unlink()
            except OSError:
                pass

    truth_collector = CombatTruthCollector(out_path, data_dir=resolved_data)
    shared_search_adapter: OnlineSearchPositioningAdapter | None = None
    if eff_config.enable_online_search:
        shared_search_adapter = OnlineSearchPositioningAdapter(
            data_dir=resolved_data,
            config=search_config
            if search_config is not None
            else SearchAdapterConfig(
                seeds_per_opponent=24,
                max_candidates=64,
                time_budget_ms=int(eff_config.search_solver_limit_ms),
                risk_mode="Auto",
                low_hp_threshold=30,
                min_stage_to_search=2,
                min_score_gain=0.05,
                max_actions_to_execute=10,
                backend="auto",
                allow_python_fallback=True,
            ),
        )

    ladder = (
        ladder_tracker
        if ladder_tracker is not None
        else RankedLadderTracker(
            initial_lp=initial_lp,
            leaderboard_size=DEFAULT_LEADERBOARD_SIZE,
            top10_threshold_lp=DEFAULT_TOP10_THRESHOLD_LP,
            seed=base_seed,
        )
    )

    all_capture_ms: list[float] = []
    all_vision_ms: list[float] = []
    all_infer_ms: list[float] = []
    all_action_ms: list[float] = []
    all_scout_ms: list[float] = []
    all_retarget_ms: list[float] = []
    all_search_ms: list[float] = []
    all_search_gains: list[float] = []
    all_budget_reports: list[PrepWindowBudgetReport] = []
    all_scout_snapshots: list[dict[str, Any]] = []
    all_high_regret: list[HighRegretRecord] = []

    games_completed = 0
    crash_count = 0
    deadlock_count = 0
    audit_mismatch_count = 0
    fsm_desync_count = 0
    sample_mismatches: list[str] = []
    errors: list[str] = []

    total_actions_attempted = 0
    total_actions_verified = 0
    total_actions_failed = 0
    total_retries_recovered = 0
    total_occlusion_skipped = 0
    total_swallowed_clicks = 0
    total_occlusion_injected = 0
    total_carousel_snipes = 0
    total_carousels = 0
    total_carousel_retargets = 0
    total_scouts = 0
    total_opponents_scouted = 0
    total_scout_returned_home = 0
    total_online_searches = 0
    total_online_search_swaps = 0
    total_online_search_equips = 0
    online_search_backend_counts: dict[str, int] = {}
    total_pvp_combats = 0
    total_pvp_wins = 0
    total_pvp_draws = 0
    total_stage4_plus_combats = 0
    total_stage4_plus_wins = 0
    total_stage4_plus_draws = 0
    total_combats_recorded = 0
    total_first_casts = 0
    total_rounds_played = 0
    total_macro_steps = 0
    per_game_summaries: list[dict[str, Any]] = []

    model_id_seen = ""
    vocab_hash_seen = encoder.vocab_hash
    patch_seen = encoder.patch

    for g_idx in range(num_games):
        g_seed = base_seed + g_idx * 97
        stride = 3 if g_idx == 0 else combat_keyframe_stride
        gres = run_dual_brain_game(
            game_id=g_idx,
            seed=g_seed,
            out_dir=out_path,
            policy=policy,
            truth_collector=truth_collector,
            config=eff_config,
            data_dir=resolved_data,
            swallowed_click_rate=swallowed_click_rate,
            occlusion_frame_rate=occlusion_frame_rate,
            carousel_snipe_enabled=carousel_snipe_enabled,
            combat_keyframe_stride=stride,
            write_trajectory=write_trajectories,
            online_search_adapter=shared_search_adapter,
            search_config=search_config,
            encoder=encoder,
        )
        model_id_seen = gres.model_id
        vocab_hash_seen = gres.vocab_hash
        patch_seen = gres.patch

        if gres.error is not None:
            crash_count += 1
            errors.append(f"game_{g_idx:04d}: {gres.error}")
        elif not gres.completed:
            deadlock_count += 1
            errors.append(f"game_{g_idx:04d}: did not finish within phase cap")
        else:
            games_completed += 1

        g_place = gres.placement if (gres.placement is not None and 1 <= gres.placement <= 8) else 8
        ladder_step = ladder.record_game(placement=g_place, game_id=g_idx, model_id=gres.model_id)

        audit_mismatch_count += len(gres.audit_mismatches)
        fsm_desync_count += gres.fsm_desyncs
        if gres.audit_mismatches and len(sample_mismatches) < 20:
            sample_mismatches.extend(gres.audit_mismatches[: 20 - len(sample_mismatches)])

        total_actions_attempted += gres.actions_attempted
        total_actions_verified += gres.actions_verified
        total_actions_failed += gres.actions_failed
        total_retries_recovered += gres.retries_recovered
        total_occlusion_skipped += gres.occlusion_frames_skipped
        total_swallowed_clicks += gres.faults_swallowed_clicks
        total_occlusion_injected += gres.faults_occlusion_frames
        total_carousel_snipes += gres.carousel_snipes_triggered
        total_carousels += gres.carousels_played
        total_carousel_retargets += gres.carousel_retargets
        total_scouts += gres.scouts_run
        total_opponents_scouted += gres.opponents_scouted
        total_scout_returned_home += gres.scout_returned_home_ok
        total_online_searches += gres.online_searches_run
        total_online_search_swaps += gres.online_search_swaps_executed
        total_online_search_equips += gres.online_search_equips_executed
        for bname in gres.online_search_backends:
            online_search_backend_counts[bname] = online_search_backend_counts.get(bname, 0) + 1
        total_pvp_combats += gres.pvp_combats
        total_pvp_wins += gres.pvp_wins
        total_pvp_draws += gres.pvp_draws
        total_stage4_plus_combats += gres.stage4_plus_combats
        total_stage4_plus_wins += gres.stage4_plus_wins
        total_stage4_plus_draws += gres.stage4_plus_draws
        total_combats_recorded += gres.combats_recorded
        total_first_casts += gres.first_casts_observed
        total_rounds_played += gres.rounds_played
        total_macro_steps += gres.macro_steps_total

        all_capture_ms.extend(gres.capture_latencies_ms)
        all_vision_ms.extend(gres.vision_latencies_ms)
        all_infer_ms.extend(gres.inference_latencies_ms)
        all_action_ms.extend(gres.action_latencies_ms)
        all_scout_ms.extend(gres.scout_latencies_ms)
        all_retarget_ms.extend(gres.carousel_retarget_latencies_ms)
        all_search_ms.extend(gres.online_search_latencies_ms)
        all_search_gains.extend(gres.online_search_score_gains)
        all_budget_reports.extend(gres.prep_budget_reports)
        all_scout_snapshots.extend(gres.auto_scout_snapshots)
        all_high_regret.extend(gres.high_regret_records)

        per_game_summaries.append(
            {
                "game_id": gres.game_id,
                "seed": gres.seed,
                "completed": gres.completed,
                "placement": g_place,
                "lp_delta": ladder_step["lp_delta"],
                "lp_after": ladder_step["lp_after"],
                "server_rank": ladder_step["server_rank"],
                "rounds_played": gres.rounds_played,
                "macro_steps": gres.macro_steps_total,
                "combats_recorded": gres.combats_recorded,
                "pvp_combats": gres.pvp_combats,
                "pvp_wins": gres.pvp_wins,
                "stage4_plus_combats": gres.stage4_plus_combats,
                "stage4_plus_wins": gres.stage4_plus_wins,
                "scouts_run": gres.scouts_run,
                "online_searches_run": gres.online_searches_run,
                "swaps_executed": gres.online_search_swaps_executed,
                "equips_executed": gres.online_search_equips_executed,
                "high_regret_count": len(gres.high_regret_records),
                "desyncs": len(gres.audit_mismatches) + gres.fsm_desyncs,
                "elapsed_sec": round(gres.elapsed_sec, 3),
            }
        )

        if verbose and ((g_idx + 1) % 5 == 0 or g_idx + 1 == num_games):
            elapsed = time.perf_counter() - t_session
            print(
                f"[DualBrain {g_idx + 1:>2}/{num_games}] model={gres.model_id} "
                f"place={g_place} LP={ladder.current_lp:.1f} (#{ladder.server_rank}) "
                f"desyncs={len(gres.audit_mismatches) + gres.fsm_desyncs} "
                f"high_regret={len(gres.high_regret_records)} elapsed={elapsed:.1f}s"
            )

    # Export G5 combat truth corpus + Track A/B sample
    corpus_path = truth_collector.write_corpus()
    if tft_py is not None and truth_collector.best_stage4_sample is not None:
        try:
            sample_matchup = truth_collector.best_stage4_sample["matchup"]
            compiled = tft_py.compile_matchup_json(str(resolved_data), json.dumps(sample_matchup))
            sim_replay_str = compiled.replay_json(seed=int(sample_matchup["seed"]))
            dual_track_dir = out_path / "dual_track_sample"
            dual_track_dir.mkdir(parents=True, exist_ok=True)
            (dual_track_dir / "track_a_sim.json").write_text(sim_replay_str, encoding="utf-8")
        except Exception:
            pass

    # Export Auto-Scout opponent snapshots JSONL (for OpponentAgent)
    scout_snapshots_path = out_path / "auto_scout_snapshots.jsonl"
    with scout_snapshots_path.open("w", encoding="utf-8") as fp:
        for snap in all_scout_snapshots:
            fp.write(json.dumps(snap, separators=(",", ":")) + "\n")

    # Export High-Regret counterfactual turns JSONL (for TrainingAgent)
    high_regret_path = out_path / "high_regret_turns.jsonl"
    with high_regret_path.open("w", encoding="utf-8") as fp:
        for rec in all_high_regret:
            fp.write(json.dumps(rec.to_dict(), separators=(",", ":")) + "\n")

    # Export §8.1 Prep Budget Telemetry JSON
    prep_budget_stats = _aggregate_prep_budget_reports(all_budget_reports)
    prep_budget_path = out_path / "prep_budget_telemetry.json"
    prep_budget_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "config": eff_config.to_dict(),
                "summary": prep_budget_stats,
                "per_round": [r.to_dict() for r in all_budget_reports],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export Ranked Challenger Leaderboard JSON
    ladder_summary = ladder.summary()
    ladder_report_path = out_path / "ranked_ladder_report.json"
    ladder_report_path.write_text(json.dumps(ladder_summary, indent=2), encoding="utf-8")

    cap_stats = _latency_summary(all_capture_ms)
    vis_stats = _latency_summary(all_vision_ms)
    inf_stats = _latency_summary(all_infer_ms)
    act_stats = _latency_summary(all_action_ms)
    scout_stats = _latency_summary(all_scout_ms)
    retarget_stats = _latency_summary(all_retarget_ms)
    search_stats = _latency_summary(all_search_ms)

    desync_total = audit_mismatch_count + fsm_desync_count
    verify_rate = (
        round(total_actions_verified / float(total_actions_attempted), 5)
        if total_actions_attempted > 0
        else 1.0
    )
    retry_recovery_rate = (
        round(total_retries_recovered / float(max(1, total_retries_recovered + total_actions_failed)), 5)
        if (total_retries_recovered + total_actions_failed) > 0
        else 1.0
    )
    elapsed_total = round(time.perf_counter() - t_session, 3)

    passed = (
        games_completed == num_games
        and crash_count == 0
        and deadlock_count == 0
        and desync_total == 0
        and bool(prep_budget_stats["all_windows_within_budget"])
        and inf_stats["mean_ms"] < eff_config.inference_target_ms
        and inf_stats["p95_ms"] < eff_config.inference_hard_limit_ms
        and cap_stats["mean_ms"] < 5.0
        and vis_stats["mean_ms"] < eff_config.vision_limit_ms
    )

    report_path = out_path / "dual_brain_session_report.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "passed": passed,
        "model_id": model_id_seen,
        "vocab_hash": vocab_hash_seen,
        "patch": patch_seen,
        "games_requested": num_games,
        "games_completed": games_completed,
        "crash_count": crash_count,
        "deadlock_count": deadlock_count,
        "desync_count": desync_total,
        "audit_mismatch_count": audit_mismatch_count,
        "fsm_desync_count": fsm_desync_count,
        "ranked_ladder": ladder_summary,
        "prep_budget_stats": prep_budget_stats,
        "inference_latency": inf_stats,
        "vision_latency": vis_stats,
        "capture_latency": cap_stats,
        "fsm_stats": {
            "actions_attempted": total_actions_attempted,
            "actions_verified": total_actions_verified,
            "actions_failed_after_retries": total_actions_failed,
            "verify_rate": verify_rate,
            "retries_recovered": total_retries_recovered,
            "occlusion_frames_skipped": total_occlusion_skipped,
            "desync_count": fsm_desync_count,
            "action_latency_mean_ms": act_stats["mean_ms"],
            "action_latency_p95_ms": act_stats["p95_ms"],
            "macro_steps_total": total_macro_steps,
        },
        "fault_injection": {
            "swallowed_click_rate": swallowed_click_rate,
            "occlusion_frame_rate": occlusion_frame_rate,
            "carousel_snipe_enabled": carousel_snipe_enabled,
            "faults_swallowed_clicks": total_swallowed_clicks,
            "faults_occlusion_frames": total_occlusion_injected,
            "carousel_snipes_triggered": total_carousel_snipes,
            "retry_recovery_rate": retry_recovery_rate,
        },
        "carousel_stats": {
            "total_carousels": total_carousels,
            "retarget_count": total_carousel_retargets,
            "retarget_mean_ms": retarget_stats["mean_ms"],
            "retarget_max_ms": retarget_stats["max_ms"],
        },
        "auto_scout_stats": {
            "enabled": bool(eff_config.enable_auto_scout),
            "total_scouts": total_scouts,
            "opponents_scouted_total": total_opponents_scouted,
            "snapshots_exported": len(all_scout_snapshots),
            "scout_mean_ms": scout_stats["mean_ms"],
            "scout_max_ms": scout_stats["max_ms"],
            "returned_home_rate": (
                round(total_scout_returned_home / float(total_scouts), 5) if total_scouts > 0 else 1.0
            ),
        },
        "online_search_stats": {
            "enabled": bool(eff_config.enable_online_search),
            "total_searches": total_online_searches,
            "total_swaps_executed": total_online_search_swaps,
            "total_equips_executed": total_online_search_equips,
            "backends": dict(sorted(online_search_backend_counts.items())),
            "search_mean_ms": search_stats["mean_ms"],
            "search_p50_ms": search_stats["p50_ms"],
            "search_p95_ms": search_stats["p95_ms"],
            "search_max_ms": search_stats["max_ms"],
            "mean_score_gain": (
                round(sum(all_search_gains) / float(len(all_search_gains)), 4)
                if all_search_gains
                else 0.0
            ),
        },
        "combat_winrate_stats": {
            "pvp_combats": total_pvp_combats,
            "pvp_wins": total_pvp_wins,
            "pvp_draws": total_pvp_draws,
            "pvp_win_rate": (
                round(total_pvp_wins / float(total_pvp_combats), 4) if total_pvp_combats > 0 else 0.0
            ),
            "stage4_plus_combats": total_stage4_plus_combats,
            "stage4_plus_wins": total_stage4_plus_wins,
            "stage4_plus_draws": total_stage4_plus_draws,
            "stage4_plus_win_rate": (
                round(total_stage4_plus_wins / float(total_stage4_plus_combats), 4)
                if total_stage4_plus_combats > 0
                else 0.0
            ),
            "total_combats_recorded": total_combats_recorded,
            "total_first_casts_observed": total_first_casts,
        },
        "high_regret_stats": {
            "total_records": len(all_high_regret),
            "mean_hp_delta": (
                round(sum(r.hp_delta for r in all_high_regret) / float(len(all_high_regret)), 3)
                if all_high_regret
                else 0.0
            ),
            "mean_regret_score": (
                round(sum(r.regret_score for r in all_high_regret) / float(len(all_high_regret)), 3)
                if all_high_regret
                else 0.0
            ),
            "path": str(high_regret_path),
        },
        "artifacts": {
            "out_dir": str(out_path),
            "report_path": str(report_path),
            "trajectories_dir": str(out_path / "trajectories"),
            "combat_truth_dir": str(out_path / "combat_truth"),
            "combat_truth_corpus_path": str(corpus_path),
            "auto_scout_snapshots_path": str(scout_snapshots_path),
            "high_regret_turns_path": str(high_regret_path),
            "prep_budget_telemetry_path": str(prep_budget_path),
            "ranked_ladder_report_path": str(ladder_report_path),
        },
        "total_rounds_played": total_rounds_played,
        "per_game": per_game_summaries,
        "seed": base_seed,
        "data_dir": str(resolved_data),
        "elapsed_sec": elapsed_total,
        "sample_mismatches": sample_mismatches,
        "errors": errors,
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m autotft_bridge.dual_brain_runner",
        description="M5 Dual-Brain Real-Time GUI Agent & Autonomous Ranked Match Runner",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a versioned EntityTransformer checkpoint (.json/.ckpt).",
    )
    p.add_argument("--games", type=int, default=20, help="Number of autonomous 8-player ranked games.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(_REPO_ROOT / "data" / "m5_artifacts" / "dual_brain_session"),
        help="Output directory for trajectories, combat truth, high-regret, scout snapshots, & reports.",
    )
    p.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed.")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Path to S19 data pack.")
    p.add_argument(
        "--initial-lp",
        type=float,
        default=DEFAULT_INITIAL_LP,
        help="Starting Challenger/Master LP for RankedLadderTracker (default: 1350.0).",
    )
    p.add_argument("--swallowed-click-rate", type=float, default=0.08, help="Fault injection swallowed click rate.")
    p.add_argument("--occlusion-frame-rate", type=float, default=0.04, help="Fault injection occlusion frame rate.")
    p.add_argument("--no-carousel-snipe", action="store_true", help="Disable AI carousel snipe fault injection.")
    p.add_argument("--combat-stride", type=int, default=30, help="Periodic combat keyframe stride (ticks).")
    p.add_argument("--no-trajectories", action="store_true", help="Skip writing per-game JSONL trajectory files.")
    p.add_argument("--no-online-search", action="store_true", help="Disable Window 4-5 tft-search online positioning.")
    p.add_argument("--no-auto-scout", action="store_true", help="Disable Window 3 Auto-Scout macro.")
    p.add_argument("--stochastic", action="store_true", help="Sample macro actions stochastically instead of greedy.")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature when --stochastic is set.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = DualBrainConfig(
        data_dir=args.data_dir,
        deterministic=not args.stochastic,
        temperature=float(args.temperature),
        enable_auto_scout=not args.no_auto_scout,
        enable_online_search=not args.no_online_search,
    )
    report = run_dual_brain_ranked_session(
        policy_or_checkpoint=args.checkpoint,
        num_games=args.games,
        out_dir=args.out_dir,
        base_seed=args.seed,
        data_dir=args.data_dir,
        config=cfg,
        initial_lp=args.initial_lp,
        swallowed_click_rate=args.swallowed_click_rate,
        occlusion_frame_rate=args.occlusion_frame_rate,
        carousel_snipe_enabled=not args.no_carousel_snipe,
        combat_keyframe_stride=args.combat_stride,
        write_trajectories=not args.no_trajectories,
        verbose=not args.quiet,
    )
    if not args.quiet:
        rl = report["ranked_ladder"]
        pb = report["prep_budget_stats"]
        inf = report["inference_latency"]
        print(
            f"\n[DualBrain Ranked Session Complete] passed={report['passed']} "
            f"model={report['model_id']} games={report['games_completed']}/{report['games_requested']} "
            f"desyncs={report['desync_count']} crashes={report['crash_count']} "
            f"LP={rl['current_lp']:.1f} (peak={rl['peak_lp']:.1f}, rank=#{rl['server_rank']}, "
            f"top10={rl['is_top10_challenger']}) "
            f"avg_place={rl['avg_placement']} top4={rl['top4_rate']:.3f} win={rl['win_rate']:.3f} "
            f"infer_ms(mean/max)={inf['mean_ms']:.2f}/{inf['max_ms']:.2f} "
            f"prep_budget_ok={pb['all_windows_within_budget']} "
            f"high_regret={report['high_regret_stats']['total_records']} "
            f"elapsed={report['elapsed_sec']:.1f}s"
        )
    return 0 if report["passed"] else 1


__all__ = [
    "DEFAULT_INITIAL_LP",
    "DEFAULT_LEADERBOARD_SIZE",
    "DEFAULT_TOP10_THRESHOLD_LP",
    "DualBrainGameResult",
    "RankedLadderTracker",
    "load_dual_brain_policy",
    "main",
    "run_dual_brain_game",
    "run_dual_brain_ranked_session",
]


if __name__ == "__main__":
    raise SystemExit(main())
