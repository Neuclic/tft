"""50-Game Automated Soak & Combat Ground-Truth Collection CLI (`PLAN_v3.0.md` §8, §11 M3).

Runnable as:
    python -m autotft_bridge.runner --games 50 --out-dir E:\\TFT\\data\\m3_artifacts --seed 2026

Drives N consecutive full 8-player S19 matches through the complete GUI-only pipeline:
    capture -> AnchoredVisionParser -> HeuristicS19Bot + AutoScoutMacro +
    CarouselReflexController -> ClosedLoopGuiFsm -> VirtualTftClient

Verifies 0 crashes, 0 deadlocks, and 0 state desyncs (`audit_observation_consistency`
checked throughout every game under fault injection), and emits:
- `trajectories/game_XXXX.jsonl`
- `combat_truth/combat_XXXX.json`
- `combat_truth_corpus.json`
- `dual_track_sample/{track_a_sim.json, track_b_visual.json, sample_matchup.json}`
- `bridge_soak_report.json`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .auto_scout import AutoScoutMacro, MatchmakingTracker
from .carousel import CarouselReflexController
from .contracts import (
    ApplyItemOrConsumableAction,
    EndPrepPhaseAction,
    FrameBuffer,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PlayerViewObservation,
    ScreenCaptureBackend,
)
from .heuristic_bot import HeuristicS19Bot
from .input_fsm import ClosedLoopGuiFsm
from .layout_1080p import DEFAULT_DATA_DIR
from .recorder import CombatTruthCollector, GameTrajectoryWriter
from .search_integration import OnlineSearchPositioningAdapter, SearchAdapterConfig
from .virtual_client import VirtualTftClient
from .vision import AnchoredVisionParser

# Ensure `tft_py` is importable for Track A sample export
_TFT_PY_DIR = Path(__file__).resolve().parents[2] / "crates" / "tft-py" / "python"
if str(_TFT_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_TFT_PY_DIR))

import tft_py  # noqa: E402


class CaptureTap:
    """Pure GUI-level `ScreenCaptureBackend` wrapper that records capture latency & last frame.

    Does NOT inspect client internals—merely taps each captured 1080p `FrameBuffer`
    so the combat ground-truth recorder receives the exact opening combat frame
    captured during `EndPrepPhaseAction` readback.
    """

    def __init__(self, inner: ScreenCaptureBackend) -> None:
        self._inner = inner
        self.last_frame: FrameBuffer | None = None
        self.latencies_ms: list[float] = []

    @property
    def backend_name(self) -> str:
        return self._inner.backend_name

    def capture(self) -> FrameBuffer:
        t0 = time.perf_counter()
        fb = self._inner.capture()
        self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        self.last_frame = fb
        return fb

    def close(self) -> None:
        self._inner.close()


class TimedVisionParser(AnchoredVisionParser):
    """`AnchoredVisionParser` subclass recording pure-pixel parse latency telemetry."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.parse_latencies_ms: list[float] = []
        self.combat_parse_latencies_ms: list[float] = []

    def parse(self, frame: FrameBuffer) -> PlayerViewObservation:
        t0 = time.perf_counter()
        obs = super().parse(frame)
        self.parse_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return obs

    def parse_combat_frame(self, frame: FrameBuffer) -> Any:
        t0 = time.perf_counter()
        cobs = super().parse_combat_frame(frame)
        self.combat_parse_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return cobs


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _latency_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    s = sorted(vals)
    return {
        "count": len(s),
        "mean_ms": round(sum(s) / len(s), 4),
        "p50_ms": round(_percentile(s, 0.50), 4),
        "p95_ms": round(_percentile(s, 0.95), 4),
        "max_ms": round(s[-1], 4),
    }


@dataclass(slots=True)
class SingleGameResult:
    game_id: int
    seed: int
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
    action_latencies_ms: list[float] = field(default_factory=list)
    capture_latencies_ms: list[float] = field(default_factory=list)
    vision_latencies_ms: list[float] = field(default_factory=list)
    elapsed_sec: float = 0.0
    error: str | None = None


def run_single_game(
    game_id: int,
    seed: int,
    out_dir: str | Path,
    truth_collector: CombatTruthCollector,
    data_dir: str | Path | None = None,
    swallowed_click_rate: float = 0.08,
    occlusion_frame_rate: float = 0.04,
    carousel_snipe_enabled: bool = True,
    combat_keyframe_stride: int = 30,
    write_trajectory: bool = True,
    max_phase_iterations: int = 250,
    use_online_search: bool = False,
    online_search_adapter: OnlineSearchPositioningAdapter | None = None,
    search_config: SearchAdapterConfig | None = None,
) -> SingleGameResult:
    """Run one complete 8-player S19 match strictly through the 1080p GUI bridge."""
    t_game = time.perf_counter()
    res = SingleGameResult(
        game_id=game_id,
        seed=seed,
        completed=False,
        placement=None,
        rounds_played=0,
        combats_recorded=0,
        first_casts_observed=0,
    )

    out_path = Path(out_dir)
    traj_writer: GameTrajectoryWriter | None = None
    if write_trajectory:
        traj_writer = GameTrajectoryWriter(
            out_path / "trajectories" / f"game_{game_id:04d}.jsonl",
            game_id=game_id,
            seed=seed,
        )

    client = VirtualTftClient(
        seed=seed,
        data_dir=data_dir,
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
        budget_sec=1.5,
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
    bot = HeuristicS19Bot(data_dir=data_dir)
    search_adapter: OnlineSearchPositioningAdapter | None = None
    if use_online_search:
        search_adapter = (
            online_search_adapter
            if online_search_adapter is not None
            else OnlineSearchPositioningAdapter(data_dir=data_dir, config=search_config)
        )
    carousel_ctrl = CarouselReflexController(
        input_backend=client,
        registry=client.registry,
        little_legend_speed_px_per_sec=440.0,
        default_omega_rad_per_sec=0.52,
    )

    seen_rounds: set[str] = set()
    last_prep_obs: PlayerViewObservation | None = None
    last_scouted_opponents: dict[int, OpponentScoutView] = {}

    def _audit(obs: PlayerViewObservation, context: str) -> None:
        if obs.occluded:
            return
        mismatches = client.audit_observation_consistency(obs)
        if mismatches:
            for m in mismatches:
                res.audit_mismatches.append(f"[{context}] {m}")

    try:
        for _phase_iter in range(max_phase_iterations):
            obs = fsm.refresh_observation()
            _audit(obs, f"phase_entry:{obs.stage_round}:{obs.phase}")
            if obs.stage_round:
                seen_rounds.add(obs.stage_round)

            if obs.phase == "gameover":
                res.completed = True
                res.placement = obs.placement_if_done
                break

            # ---------------------------------------------------------------
            # Phase 1: Carousel (CarouselReflexController)
            # ---------------------------------------------------------------
            if obs.phase == "carousel":
                res.carousels_played += 1
                carousel_ctrl.reset()
                carousel_ctrl.scorer = bot.make_carousel_scorer(last_prep_obs)
                retarget_before = carousel_ctrl.retarget_count
                lat_before = len(carousel_ctrl.retarget_latencies_ms)
                c_steps = 0
                last_dec = None
                c_round = obs.stage_round

                # Process current observation + loop until carousel ends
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
            # Phase 2: Prep (HeuristicS19Bot + ClosedLoopGuiFsm + AutoScout)
            # ---------------------------------------------------------------
            if obs.phase == "prep":
                cur_obs = obs
                scouted_this_round = False

                for _step_i in range(45):
                    if cur_obs.phase != "prep":
                        break
                    action = bot.next_prep_action(cur_obs)

                    if isinstance(action, EndPrepPhaseAction):
                        # Run Auto-Scout near end of prep on PvP stages (>=2, non-PvE round)
                        is_pvp_prep = cur_obs.stage >= 2 and cur_obs.round_num not in (4, 7)
                        if is_pvp_prep and not scouted_this_round and not cur_obs.modal_choices:
                            scout_res = auto_scout.run(initial_obs=cur_obs)
                            scouted_this_round = True
                            res.scouts_run += 1
                            res.opponents_scouted += scout_res.opponents_scouted
                            res.scout_latencies_ms.append(scout_res.elapsed_ms)
                            if scout_res.returned_home:
                                res.scout_returned_home_ok += 1
                            last_scouted_opponents = dict(scout_res.opponents)
                            cur_obs = fsm.refresh_observation()
                            _audit(cur_obs, f"post_scout:{cur_obs.stage_round}")
                            cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)
                            if traj_writer is not None:
                                traj_writer.log_scout_snapshot(
                                    stage_round=cur_obs.stage_round,
                                    opponents=scout_res.opponents,
                                    candidate_mask=scout_res.candidate_opponents_mask,
                                    elapsed_ms=scout_res.elapsed_ms,
                                    returned_home=scout_res.returned_home,
                                    retries=scout_res.retries,
                                )

                            # Opt-in M4 end-of-prep online positioning search (PLAN §8.1 T=21.0s..26.5s)
                            if search_adapter is not None and scout_res.returned_home and cur_obs.phase == "prep":
                                pos_report = search_adapter.execute_plan(
                                    fsm=fsm,
                                    obs=cur_obs,
                                    scouted_opponents=last_scouted_opponents,
                                    candidate_opponents_mask=scout_res.candidate_opponents_mask,
                                    seed_offset=seed + res.online_searches_run * 31,
                                )
                                if pos_report.plan.used_backend != "skipped":
                                    res.online_searches_run += 1
                                    res.online_search_latencies_ms.append(pos_report.plan.elapsed_ms)
                                    res.online_search_score_gains.append(pos_report.plan.score_gain)
                                    res.online_search_backends.append(pos_report.plan.used_backend)
                                for pos_exec in pos_report.executed_results:
                                    res.action_latencies_ms.append(pos_exec.latency_ms)
                                    if pos_exec.success:
                                        if isinstance(pos_exec.action, MoveOrSwapUnitAction):
                                            res.online_search_swaps_executed += 1
                                        elif isinstance(pos_exec.action, ApplyItemOrConsumableAction):
                                            res.online_search_equips_executed += 1
                                if pos_report.final_observation is not None:
                                    cur_obs = pos_report.final_observation
                                    _audit(cur_obs, f"post_online_search:{cur_obs.stage_round}")
                                    cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)
                                    if traj_writer is not None:
                                        for pos_exec in pos_report.executed_results:
                                            traj_writer.log_prep_step(cur_obs, pos_exec, [])

                        last_prep_obs = cur_obs
                        exec_res = fsm.execute(action, before_obs=cur_obs)
                        res.action_latencies_ms.append(exec_res.latency_ms)
                        after_obs = fsm.last_observation or fsm.refresh_observation()
                        step_mismatches = (
                            []
                            if after_obs.occluded
                            else client.audit_observation_consistency(after_obs)
                        )
                        if step_mismatches:
                            for m in step_mismatches:
                                res.audit_mismatches.append(f"[end_prep:{cur_obs.stage_round}] {m}")
                        if traj_writer is not None:
                            traj_writer.log_prep_step(cur_obs, exec_res, step_mismatches)
                        if not exec_res.success:
                            bot.notify_action_failed(action)
                            cur_obs = fsm.refresh_observation()
                            continue
                        cur_obs = after_obs
                        break

                    # Normal macro / board / item / modal / orb action
                    exec_res = fsm.execute(action, before_obs=cur_obs)
                    res.action_latencies_ms.append(exec_res.latency_ms)
                    after_obs = fsm.last_observation or fsm.refresh_observation()
                    step_mismatches = (
                        []
                        if after_obs.occluded
                        else client.audit_observation_consistency(after_obs)
                    )
                    if step_mismatches:
                        for m in step_mismatches:
                            res.audit_mismatches.append(
                                f"[prep_step:{cur_obs.stage_round}:{action.action_type}] {m}"
                            )
                    if traj_writer is not None:
                        traj_writer.log_prep_step(cur_obs, exec_res, step_mismatches)
                    if not exec_res.success:
                        bot.notify_action_failed(action)
                    cur_obs = after_obs

                # If EndPrepPhase transitioned straight into combat, immediately capture combat truth!
                if cur_obs.phase == "combat":
                    opening_fb = cap_tap.last_frame
                    assert opening_fb is not None
                    combat_frames = [parser.parse_combat_frame(opening_fb)]
                    opening_full_obs = cur_obs

                    # Sample all live visual combat keyframes until winner banner appears
                    for _cf_i in range(2000):
                        last_cf = combat_frames[-1]
                        if last_cf.winner is not None and not last_cf.active:
                            break
                        fb = cap_tap.capture()
                        cfr = parser.parse_combat_frame(fb)
                        combat_frames.append(cfr)

                    # Read ground-truth combat seed solely for corpus tagging (never for bot policy!)
                    gt_meta = client.get_last_combat_ground_truth_meta() or {}
                    combat_seed = int(gt_meta.get("combat_seed", seed + res.combats_recorded))
                    opp_seat = gt_meta.get("opponent_seat")

                    truth_rec = truth_collector.build_combat_truth_record(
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

                    # Track PvP & Stage 4+ endgame combat winrate from observed outcome
                    c_winner = (
                        truth_rec["observed"]["winner"]
                        if truth_rec is not None
                        else gt_meta.get("winner")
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

                    # Update MatchmakingTracker from visual opponent seat
                    alive_now = [0] + [o.seat_idx for o in opening_full_obs.opponents if o.alive]
                    if isinstance(opp_seat, int):
                        mm_tracker.record_opponent_faced(opp_seat, alive_seats=alive_now)

                    # Advance post-combat through GUI input on finished combat screen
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
                placement=res.placement or 8,
                rounds_played=res.rounds_played,
                combats_recorded=res.combats_recorded,
                desync_count=len(res.audit_mismatches) + res.fsm_desyncs,
                elapsed_sec=res.elapsed_sec,
            )
            traj_writer.close()
        cap_tap.close()

    return res


def _run_game_worker(
    params: tuple[int, int, str, str, float, float, bool, int, bool, bool, SearchAdapterConfig | None],
) -> tuple[SingleGameResult, list[str]]:
    """Top-level picklable worker entry point for deterministic parallel soak runs."""
    (
        game_id,
        seed,
        out_dir_str,
        data_dir_str,
        swallowed_click_rate,
        occlusion_frame_rate,
        carousel_snipe_enabled,
        combat_keyframe_stride,
        write_trajectory,
        use_online_search,
        search_config,
    ) = params
    collector = CombatTruthCollector(
        out_dir_str,
        data_dir=data_dir_str,
        combat_id_prefix=f"tmp_g{game_id:04d}",
    )
    gres = run_single_game(
        game_id=game_id,
        seed=seed,
        out_dir=out_dir_str,
        truth_collector=collector,
        data_dir=data_dir_str,
        swallowed_click_rate=swallowed_click_rate,
        occlusion_frame_rate=occlusion_frame_rate,
        carousel_snipe_enabled=carousel_snipe_enabled,
        combat_keyframe_stride=combat_keyframe_stride,
        write_trajectory=write_trajectory,
        use_online_search=use_online_search,
        search_config=search_config,
    )
    return gres, [str(p) for p in collector.written_paths]


def run_soak_suite(
    num_games: int = 50,
    out_dir: str | Path = Path("data/m3_artifacts"),
    base_seed: int = 2026,
    data_dir: str | Path | None = None,
    swallowed_click_rate: float = 0.08,
    occlusion_frame_rate: float = 0.04,
    carousel_snipe_enabled: bool = True,
    combat_keyframe_stride: int = 30,
    write_trajectories: bool = True,
    workers: int | None = None,
    verbose: bool = True,
    use_online_search: bool = False,
    online_search_adapter: OnlineSearchPositioningAdapter | None = None,
    search_config: SearchAdapterConfig | None = None,
) -> dict[str, Any]:
    """Run N consecutive full 8-player games and emit `bridge_soak_report.json` + truth corpus."""
    t_suite = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_data = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    # Clear stale combat truth files from previous runs in the same output directory
    combat_dir = out_path / "combat_truth"
    if combat_dir.exists():
        for stale in combat_dir.glob("*.json"):
            try:
                stale.unlink()
            except OSError:
                pass

    if workers is None:
        eff_workers = min(6, max(1, (os.cpu_count() or 2) // 2)) if num_games >= 6 else 1
    else:
        eff_workers = max(1, int(workers))
    eff_workers = min(eff_workers, max(1, num_games))

    truth_collector = CombatTruthCollector(out_path, data_dir=resolved_data)

    all_capture_ms: list[float] = []
    all_vision_ms: list[float] = []
    all_action_ms: list[float] = []
    all_scout_ms: list[float] = []
    all_retarget_ms: list[float] = []
    all_search_ms: list[float] = []
    all_search_gains: list[float] = []

    placements: dict[str, int] = {str(p): 0 for p in range(1, 9)}
    placement_vals: list[int] = []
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
    per_game_summaries: list[dict[str, Any]] = []
    total_combats_recorded = 0
    total_first_casts = 0
    total_rounds_played = 0

    game_results: list[tuple[SingleGameResult, list[str] | None]] = []
    if eff_workers > 1 and online_search_adapter is None:
        tasks = [
            (
                g_idx,
                base_seed + g_idx * 97,
                str(out_path),
                str(resolved_data),
                swallowed_click_rate,
                occlusion_frame_rate,
                carousel_snipe_enabled,
                3 if g_idx == 0 else combat_keyframe_stride,
                write_trajectories,
                use_online_search,
                search_config,
            )
            for g_idx in range(num_games)
        ]
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            for g_idx, (gres, tmp_files) in enumerate(pool.map(_run_game_worker, tasks)):
                game_results.append((gres, tmp_files))
                if verbose and ((g_idx + 1) % 10 == 0 or g_idx + 1 == num_games):
                    elapsed = time.perf_counter() - t_suite
                    print(
                        f"[Soak {g_idx + 1:>2}/{num_games} (w={eff_workers})] "
                        f"last_place={gres.placement} combats={gres.combats_recorded} "
                        f"desyncs={len(gres.audit_mismatches) + gres.fsm_desyncs} "
                        f"elapsed={elapsed:.1f}s"
                    )
    else:
        for g_idx in range(num_games):
            g_seed = base_seed + g_idx * 97
            stride = 3 if g_idx == 0 else combat_keyframe_stride
            gres = run_single_game(
                game_id=g_idx,
                seed=g_seed,
                out_dir=out_path,
                truth_collector=truth_collector,
                data_dir=resolved_data,
                swallowed_click_rate=swallowed_click_rate,
                occlusion_frame_rate=occlusion_frame_rate,
                carousel_snipe_enabled=carousel_snipe_enabled,
                combat_keyframe_stride=stride,
                write_trajectory=write_trajectories,
                use_online_search=use_online_search,
                online_search_adapter=online_search_adapter,
                search_config=search_config,
            )
            game_results.append((gres, None))
            if verbose and ((g_idx + 1) % 10 == 0 or g_idx + 1 == num_games):
                elapsed = time.perf_counter() - t_suite
                print(
                    f"[Soak {g_idx + 1:>2}/{num_games}] last_place={gres.placement} "
                    f"combats={gres.combats_recorded} "
                    f"desyncs={len(gres.audit_mismatches) + gres.fsm_desyncs} "
                    f"elapsed={elapsed:.1f}s"
                )

    # Deterministically aggregate results (and renumber parallel tmp combat truth files)
    combat_seq = 0
    for gres, tmp_files in game_results:
        g_idx = gres.game_id
        if gres.error is not None:
            crash_count += 1
            errors.append(f"game_{g_idx:04d}: {gres.error}")
        elif not gres.completed:
            deadlock_count += 1
            errors.append(f"game_{g_idx:04d}: did not finish within phase cap")
        else:
            games_completed += 1
            if gres.placement is not None and 1 <= gres.placement <= 8:
                placements[str(gres.placement)] += 1
                placement_vals.append(gres.placement)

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
        g_place = gres.placement if (gres.placement is not None and 1 <= gres.placement <= 8) else 8
        per_game_summaries.append(
            {
                "game_id": gres.game_id,
                "seed": gres.seed,
                "completed": gres.completed,
                "placement": g_place,
                "challenger_lp": CHALLENGER_LP_TABLE[g_place - 1],
                "rounds_played": gres.rounds_played,
                "pvp_combats": gres.pvp_combats,
                "pvp_wins": gres.pvp_wins,
                "stage4_plus_combats": gres.stage4_plus_combats,
                "stage4_plus_wins": gres.stage4_plus_wins,
                "online_searches_run": gres.online_searches_run,
                "swaps_executed": gres.online_search_swaps_executed,
                "equips_executed": gres.online_search_equips_executed,
                "desyncs": len(gres.audit_mismatches) + gres.fsm_desyncs,
            }
        )
        total_first_casts += gres.first_casts_observed
        total_rounds_played += gres.rounds_played

        all_capture_ms.extend(gres.capture_latencies_ms)
        all_vision_ms.extend(gres.vision_latencies_ms)
        all_action_ms.extend(gres.action_latencies_ms)
        all_scout_ms.extend(gres.scout_latencies_ms)
        all_retarget_ms.extend(gres.carousel_retarget_latencies_ms)
        all_search_ms.extend(gres.online_search_latencies_ms)
        all_search_gains.extend(gres.online_search_score_gains)

        # Merge temporary per-worker combat truth JSON files in exact deterministic game order
        if tmp_files is not None:
            for tf_str in tmp_files:
                tf = Path(tf_str)
                if not tf.exists():
                    continue
                rec = json.loads(tf.read_text(encoding="utf-8"))
                combat_seq += 1
                cid = f"combat_{combat_seq:04d}"
                rec["combat_id"] = cid
                rec["matchup"]["name"] = f"{cid}_game{g_idx:04d}_{rec['stage_round']}"
                tb = rec.get("visual_replay_track_b")
                if isinstance(tb, dict):
                    tb["track_label"] = f"Live GUI Visual Track B ({rec['stage_round']}, {cid})"
                    if isinstance(tb.get("outcome"), dict):
                        tb["outcome"]["outcome_hash"] = f"visual-track-b-{cid}"
                final_path = truth_collector.combat_dir / f"{cid}.json"
                final_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
                try:
                    tf.unlink()
                except OSError:
                    pass

                entry = dict(rec)
                if combat_seq > 3:
                    entry["visual_replay_track_b"] = None
                    entry["visual_replay_track_b_path"] = str(final_path)
                truth_collector.records_summary.append(entry)

                n_units = len(rec["matchup"]["blue"]["units"]) + len(rec["matchup"]["red"]["units"])
                n_casts = len(rec["observed"]["unit_first_casts"])
                if rec["stage"] >= 4 and n_casts >= 4:
                    if truth_collector.best_stage4_sample is None or n_units > (
                        len(truth_collector.best_stage4_sample["matchup"]["blue"]["units"])
                        + len(truth_collector.best_stage4_sample["matchup"]["red"]["units"])
                    ):
                        truth_collector.best_stage4_sample = rec
                elif truth_collector.best_stage4_sample is None and n_casts >= 1:
                    truth_collector.best_stage4_sample = rec

    corpus_path = truth_collector.write_corpus()

    # Export Track A simulator replay alongside Track B visual replay for web-replay dual-track!
    dual_track_dir = out_path / "dual_track_sample"
    track_a_path: Path | None = None
    track_b_path: Path | None = None
    if truth_collector.best_stage4_sample is not None:
        sample_matchup = truth_collector.best_stage4_sample["matchup"]
        compiled = tft_py.compile_matchup_json(str(resolved_data), json.dumps(sample_matchup))
        sim_replay_str = compiled.replay_json(seed=int(sample_matchup["seed"]))
        dual_track_dir.mkdir(parents=True, exist_ok=True)
        track_a_path = dual_track_dir / "track_a_sim.json"
        track_b_path = dual_track_dir / "track_b_visual.json"
        track_a_path.write_text(sim_replay_str, encoding="utf-8")

    cap_stats = _latency_summary(all_capture_ms)
    vis_stats = _latency_summary(all_vision_ms)
    act_stats = _latency_summary(all_action_ms)
    scout_stats = _latency_summary(all_scout_ms)
    retarget_stats = _latency_summary(all_retarget_ms)
    search_stats = _latency_summary(all_search_ms)

    desync_total = audit_mismatch_count + fsm_desync_count
    avg_placement = round(sum(placement_vals) / len(placement_vals), 3) if placement_vals else 0.0
    top4_rate = (
        round(sum(1 for p in placement_vals if p <= 4) / len(placement_vals), 4)
        if placement_vals
        else 0.0
    )
    top1_rate = (
        round(sum(1 for p in placement_vals if p == 1) / len(placement_vals), 4)
        if placement_vals
        else 0.0
    )
    challenger_lp_mean = (
        round(sum(CHALLENGER_LP_TABLE[p - 1] for p in placement_vals) / len(placement_vals), 3)
        if placement_vals
        else 0.0
    )
    verify_rate = (
        round(total_actions_verified / total_actions_attempted, 5)
        if total_actions_attempted > 0
        else 1.0
    )
    retry_recovery_rate = (
        round(total_retries_recovered / max(1, total_retries_recovered + total_actions_failed), 5)
        if (total_retries_recovered + total_actions_failed) > 0
        else 1.0
    )
    elapsed_total = round(time.perf_counter() - t_suite, 3)

    passed = (
        games_completed == num_games
        and crash_count == 0
        and deadlock_count == 0
        and desync_total == 0
        and cap_stats["mean_ms"] < 5.0
        and vis_stats["mean_ms"] < 15.0
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "passed": passed,
        "games_requested": num_games,
        "games_completed": games_completed,
        "crash_count": crash_count,
        "deadlock_count": deadlock_count,
        "desync_count": desync_total,
        "audit_mismatch_count": audit_mismatch_count,
        "fsm_desync_count": fsm_desync_count,
        "capture_mean_ms": cap_stats["mean_ms"],
        "capture_p50_ms": cap_stats["p50_ms"],
        "capture_p95_ms": cap_stats["p95_ms"],
        "capture_max_ms": cap_stats["max_ms"],
        "vision_mean_ms": vis_stats["mean_ms"],
        "vision_p50_ms": vis_stats["p50_ms"],
        "vision_p95_ms": vis_stats["p95_ms"],
        "vision_max_ms": vis_stats["max_ms"],
        "capture_latency": cap_stats,
        "vision_latency": vis_stats,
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
            "total_scouts": total_scouts,
            "opponents_scouted_total": total_opponents_scouted,
            "scout_mean_ms": scout_stats["mean_ms"],
            "scout_max_ms": scout_stats["max_ms"],
            "returned_home_rate": (
                round(total_scout_returned_home / total_scouts, 5) if total_scouts > 0 else 1.0
            ),
        },
        "online_search_stats": {
            "enabled": bool(use_online_search),
            "total_searches": total_online_searches,
            "total_swaps_executed": total_online_search_swaps,
            "total_equips_executed": total_online_search_equips,
            "backends": dict(sorted(online_search_backend_counts.items())),
            "search_mean_ms": search_stats["mean_ms"],
            "search_p50_ms": search_stats["p50_ms"],
            "search_p95_ms": search_stats["p95_ms"],
            "search_max_ms": search_stats["max_ms"],
            "mean_score_gain": (
                round(sum(all_search_gains) / len(all_search_gains), 4)
                if all_search_gains
                else 0.0
            ),
        },
        "combat_winrate_stats": {
            "pvp_combats": total_pvp_combats,
            "pvp_wins": total_pvp_wins,
            "pvp_draws": total_pvp_draws,
            "pvp_win_rate": (
                round(total_pvp_wins / total_pvp_combats, 4) if total_pvp_combats > 0 else 0.0
            ),
            "stage4_plus_combats": total_stage4_plus_combats,
            "stage4_plus_wins": total_stage4_plus_wins,
            "stage4_plus_draws": total_stage4_plus_draws,
            "stage4_plus_win_rate": (
                round(total_stage4_plus_wins / total_stage4_plus_combats, 4)
                if total_stage4_plus_combats > 0
                else 0.0
            ),
        },
        "placement_distribution": placements,
        "avg_placement": avg_placement,
        "top4_rate": top4_rate,
        "top1_rate": top1_rate,
        "challenger_lp_mean": challenger_lp_mean,
        "per_game": per_game_summaries,
        "total_rounds_played": total_rounds_played,
        "combat_truth_stats": {
            "total_combats_recorded": total_combats_recorded,
            "total_first_casts_observed": total_first_casts,
            "corpus_path": str(corpus_path),
            "combat_truth_dir": str(out_path / "combat_truth"),
            "trajectories_dir": str(out_path / "trajectories"),
            "dual_track_track_a": str(track_a_path) if track_a_path else None,
            "dual_track_track_b": str(track_b_path) if track_b_path else None,
        },
        "seed": base_seed,
        "data_dir": str(resolved_data),
        "elapsed_sec": elapsed_total,
        "sample_mismatches": sample_mismatches,
        "errors": errors,
    }

    report_path = out_path / "bridge_soak_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class BridgeRunner:
    """Configurable GUI bridge runner with opt-in M4 end-of-prep online positioning search."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        use_online_search: bool = False,
        online_search_adapter: OnlineSearchPositioningAdapter | None = None,
        search_config: SearchAdapterConfig | None = None,
        swallowed_click_rate: float = 0.08,
        occlusion_frame_rate: float = 0.04,
        carousel_snipe_enabled: bool = True,
        combat_keyframe_stride: int = 30,
        write_trajectories: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.use_online_search = bool(use_online_search)
        self.search_config = search_config
        self._explicit_adapter = online_search_adapter
        self.online_search_adapter = online_search_adapter
        if self.use_online_search and self.online_search_adapter is None:
            self.online_search_adapter = OnlineSearchPositioningAdapter(
                data_dir=self.data_dir,
                config=self.search_config,
            )
        self.swallowed_click_rate = float(swallowed_click_rate)
        self.occlusion_frame_rate = float(occlusion_frame_rate)
        self.carousel_snipe_enabled = bool(carousel_snipe_enabled)
        self.combat_keyframe_stride = int(combat_keyframe_stride)
        self.write_trajectories = bool(write_trajectories)

    def run_game(
        self,
        game_id: int,
        seed: int,
        out_dir: str | Path,
        truth_collector: CombatTruthCollector | None = None,
        max_phase_iterations: int = 250,
    ) -> SingleGameResult:
        collector = (
            truth_collector
            if truth_collector is not None
            else CombatTruthCollector(out_dir, data_dir=self.data_dir)
        )
        return run_single_game(
            game_id=game_id,
            seed=seed,
            out_dir=out_dir,
            truth_collector=collector,
            data_dir=self.data_dir,
            swallowed_click_rate=self.swallowed_click_rate,
            occlusion_frame_rate=self.occlusion_frame_rate,
            carousel_snipe_enabled=self.carousel_snipe_enabled,
            combat_keyframe_stride=self.combat_keyframe_stride,
            write_trajectory=self.write_trajectories,
            max_phase_iterations=max_phase_iterations,
            use_online_search=self.use_online_search,
            online_search_adapter=self.online_search_adapter,
            search_config=self.search_config,
        )

    def run_suite(
        self,
        num_games: int,
        out_dir: str | Path,
        base_seed: int = 2026,
        workers: int | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        return run_soak_suite(
            num_games=num_games,
            out_dir=out_dir,
            base_seed=base_seed,
            data_dir=self.data_dir,
            swallowed_click_rate=self.swallowed_click_rate,
            occlusion_frame_rate=self.occlusion_frame_rate,
            carousel_snipe_enabled=self.carousel_snipe_enabled,
            combat_keyframe_stride=self.combat_keyframe_stride,
            write_trajectories=self.write_trajectories,
            workers=workers,
            verbose=verbose,
            use_online_search=self.use_online_search,
            online_search_adapter=self._explicit_adapter,
            search_config=self.search_config,
        )


# ---------------------------------------------------------------------------
# M4 Paired A/B Comparison Helper (Baseline Heuristic vs Heuristic + tft-search)
# ---------------------------------------------------------------------------

CHALLENGER_LP_TABLE: tuple[float, ...] = (
    35.0,
    25.0,
    18.0,
    10.0,
    -12.0,
    -25.0,
    -45.0,
    -80.0,
)


def _student_t_one_sided_pvalue(t_stat: float, df: int) -> float:
    """Pure-stdlib exact one-sided upper-tail p-value P(T_df >= t_stat) via Simpson integration."""
    if df <= 0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0 if t_stat > 0.0 else 1.0
    if t_stat == 0.0:
        return 0.5
    # Integrate Student-t PDF from 0 to |t_stat| via adaptive composite Simpson's rule
    abs_t = abs(t_stat)
    log_norm = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    norm = math.exp(log_norm)

    def _pdf(x: float) -> float:
        return norm * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1.0)))

    # Cap at 60.0 (tail beyond 60 sigma is < 1e-16 even at small df)
    upper = min(abs_t, 60.0)
    steps = max(400, int(upper * 80))
    if steps % 2 == 1:
        steps += 1
    h = upper / steps
    acc = _pdf(0.0) + _pdf(upper)
    for i in range(1, steps):
        x = i * h
        acc += (4.0 if (i % 2 == 1) else 2.0) * _pdf(x)
    half_area = max(0.0, min(0.5, acc * h / 3.0))
    upper_tail = max(0.0, 0.5 - half_area)
    return upper_tail if t_stat > 0.0 else min(1.0, 1.0 - upper_tail)


def _paired_metric_stats(
    diffs: list[float],
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20260401,
) -> dict[str, float]:
    n = len(diffs)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "se_diff": 0.0,
            "t_stat": 0.0,
            "one_sided_p_value": 1.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    mean_d = sum(diffs) / n
    if n < 2:
        return {
            "n": n,
            "mean_diff": round(mean_d, 5),
            "std_diff": 0.0,
            "se_diff": 0.0,
            "t_stat": 0.0,
            "one_sided_p_value": 0.5,
            "ci95_low": round(mean_d, 5),
            "ci95_high": round(mean_d, 5),
        }
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    std_d = math.sqrt(max(0.0, var_d))
    se_d = std_d / math.sqrt(n)
    if se_d <= 1e-12:
        t_stat = 0.0 if abs(mean_d) <= 1e-12 else (99.0 if mean_d > 0.0 else -99.0)
    else:
        t_stat = mean_d / se_d
    p_val = _student_t_one_sided_pvalue(t_stat, n - 1)

    rng = random.Random(bootstrap_seed)
    boot_means: list[float] = []
    for _ in range(bootstrap_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_lo = _percentile(boot_means, 0.025)
    ci_hi = _percentile(boot_means, 0.975)

    return {
        "n": n,
        "mean_diff": round(mean_d, 5),
        "std_diff": round(std_d, 5),
        "se_diff": round(se_d, 5),
        "t_stat": round(t_stat, 4),
        "one_sided_p_value": round(p_val, 6),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
    }


def run_ab_search_comparison(
    num_games: int = 50,
    out_dir: str | Path = Path("data/m4_artifacts"),
    report_filename: str = "bridge_search_ab_report.json",
    base_seed: int = 2026,
    data_dir: str | Path | None = None,
    search_config: SearchAdapterConfig | None = None,
    swallowed_click_rate: float = 0.08,
    occlusion_frame_rate: float = 0.04,
    carousel_snipe_enabled: bool = True,
    combat_keyframe_stride: int = 30,
    workers: int | None = 4,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run paired A/B games on matched seeds: Baseline `HeuristicS19Bot` vs `+ Rust tft-search`."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_data = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    eff_search_cfg = (
        search_config
        if search_config is not None
        else SearchAdapterConfig(
            seeds_per_opponent=24,
            max_candidates=64,
            time_budget_ms=200,
            risk_mode="Auto",
            low_hp_threshold=30,
            min_stage_to_search=2,
            min_score_gain=0.05,
            max_actions_to_execute=10,
            backend="rust",
            allow_python_fallback=False,
        )
    )

    baseline_runner = BridgeRunner(
        data_dir=resolved_data,
        use_online_search=False,
        swallowed_click_rate=swallowed_click_rate,
        occlusion_frame_rate=occlusion_frame_rate,
        carousel_snipe_enabled=carousel_snipe_enabled,
        combat_keyframe_stride=combat_keyframe_stride,
        write_trajectories=False,
    )
    search_runner = BridgeRunner(
        data_dir=resolved_data,
        use_online_search=True,
        search_config=eff_search_cfg,
        swallowed_click_rate=swallowed_click_rate,
        occlusion_frame_rate=occlusion_frame_rate,
        carousel_snipe_enabled=carousel_snipe_enabled,
        combat_keyframe_stride=combat_keyframe_stride,
        write_trajectories=False,
    )

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        base_rep = baseline_runner.run_suite(
            num_games=num_games,
            out_dir=tmp_path / "baseline",
            base_seed=base_seed,
            workers=workers,
            verbose=verbose,
        )
        search_rep = search_runner.run_suite(
            num_games=num_games,
            out_dir=tmp_path / "with_search",
            base_seed=base_seed,
            workers=workers,
            verbose=verbose,
        )

    base_games = {g["game_id"]: g for g in base_rep["per_game"]}
    search_games = {g["game_id"]: g for g in search_rep["per_game"]}
    shared_ids = sorted(set(base_games.keys()) & set(search_games.keys()))

    lp_diffs: list[float] = []
    placement_improvements: list[float] = []  # positive = search finished better (lower rank)
    top4_diffs: list[float] = []
    paired_rows: list[dict[str, Any]] = []

    for gid in shared_ids:
        bg = base_games[gid]
        sg = search_games[gid]
        b_lp = float(bg["challenger_lp"])
        s_lp = float(sg["challenger_lp"])
        b_pl = int(bg["placement"])
        s_pl = int(sg["placement"])
        b_t4 = 1.0 if b_pl <= 4 else 0.0
        s_t4 = 1.0 if s_pl <= 4 else 0.0
        lp_diffs.append(s_lp - b_lp)
        placement_improvements.append(float(b_pl - s_pl))
        top4_diffs.append(s_t4 - b_t4)
        paired_rows.append(
            {
                "game_id": gid,
                "seed": bg["seed"],
                "baseline_placement": b_pl,
                "search_placement": s_pl,
                "placement_gain": b_pl - s_pl,
                "baseline_lp": b_lp,
                "search_lp": s_lp,
                "lp_gain": s_lp - b_lp,
                "baseline_stage4_plus_wr": (
                    round(bg["stage4_plus_wins"] / bg["stage4_plus_combats"], 4)
                    if bg["stage4_plus_combats"] > 0
                    else None
                ),
                "search_stage4_plus_wr": (
                    round(sg["stage4_plus_wins"] / sg["stage4_plus_combats"], 4)
                    if sg["stage4_plus_combats"] > 0
                    else None
                ),
                "searches_run": sg["online_searches_run"],
                "swaps_executed": sg["swaps_executed"],
            }
        )

    lp_stats = _paired_metric_stats(lp_diffs)
    placement_stats = _paired_metric_stats(placement_improvements)
    top4_stats = _paired_metric_stats(top4_diffs)

    base_s4_wr = float(base_rep["combat_winrate_stats"]["stage4_plus_win_rate"])
    search_s4_wr = float(search_rep["combat_winrate_stats"]["stage4_plus_win_rate"])
    base_pvp_wr = float(base_rep["combat_winrate_stats"]["pvp_win_rate"])
    search_pvp_wr = float(search_rep["combat_winrate_stats"]["pvp_win_rate"])

    ab_report: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "M4_Bridge_Baseline_vs_Rust_TftSearch_AB",
        "num_paired_games": len(shared_ids),
        "base_seed": base_seed,
        "data_dir": str(resolved_data),
        "fault_injection": {
            "swallowed_click_rate": swallowed_click_rate,
            "occlusion_frame_rate": occlusion_frame_rate,
            "carousel_snipe_enabled": carousel_snipe_enabled,
        },
        "search_config": {
            "seeds_per_opponent": eff_search_cfg.seeds_per_opponent,
            "max_candidates": eff_search_cfg.max_candidates,
            "time_budget_ms": eff_search_cfg.time_budget_ms,
            "risk_mode": eff_search_cfg.risk_mode,
            "low_hp_threshold": eff_search_cfg.low_hp_threshold,
            "min_stage_to_search": eff_search_cfg.min_stage_to_search,
            "min_score_gain": eff_search_cfg.min_score_gain,
            "max_actions_to_execute": eff_search_cfg.max_actions_to_execute,
            "backend": eff_search_cfg.backend,
            "allow_python_fallback": eff_search_cfg.allow_python_fallback,
        },
        "baseline": {
            "games_completed": base_rep["games_completed"],
            "crash_count": base_rep["crash_count"],
            "deadlock_count": base_rep["deadlock_count"],
            "desync_count": base_rep["desync_count"],
            "avg_placement": base_rep["avg_placement"],
            "top4_rate": base_rep["top4_rate"],
            "top1_rate": base_rep["top1_rate"],
            "challenger_lp_mean": base_rep["challenger_lp_mean"],
            "placement_distribution": base_rep["placement_distribution"],
            "combat_winrate_stats": base_rep["combat_winrate_stats"],
            "elapsed_sec": base_rep["elapsed_sec"],
        },
        "with_online_search": {
            "games_completed": search_rep["games_completed"],
            "crash_count": search_rep["crash_count"],
            "deadlock_count": search_rep["deadlock_count"],
            "desync_count": search_rep["desync_count"],
            "avg_placement": search_rep["avg_placement"],
            "top4_rate": search_rep["top4_rate"],
            "top1_rate": search_rep["top1_rate"],
            "challenger_lp_mean": search_rep["challenger_lp_mean"],
            "placement_distribution": search_rep["placement_distribution"],
            "combat_winrate_stats": search_rep["combat_winrate_stats"],
            "online_search_stats": search_rep["online_search_stats"],
            "elapsed_sec": search_rep["elapsed_sec"],
        },
        "paired_comparison": {
            "top4_rate_delta": round(search_rep["top4_rate"] - base_rep["top4_rate"], 4),
            "top1_rate_delta": round(search_rep["top1_rate"] - base_rep["top1_rate"], 4),
            "avg_placement_delta": round(search_rep["avg_placement"] - base_rep["avg_placement"], 4),
            "avg_placement_improvement": round(base_rep["avg_placement"] - search_rep["avg_placement"], 4),
            "challenger_lp_delta": round(
                search_rep["challenger_lp_mean"] - base_rep["challenger_lp_mean"], 4
            ),
            "pvp_win_rate_delta": round(search_pvp_wr - base_pvp_wr, 4),
            "stage4_plus_win_rate_delta": round(search_s4_wr - base_s4_wr, 4),
            "lp_paired_stats": lp_stats,
            "placement_improvement_paired_stats": placement_stats,
            "top4_paired_stats": top4_stats,
            "search_won_games": sum(1 for d in placement_improvements if d > 0),
            "tied_games": sum(1 for d in placement_improvements if d == 0),
            "baseline_won_games": sum(1 for d in placement_improvements if d < 0),
        },
        "zero_desyncs_and_crashes": (
            base_rep["desync_count"] == 0
            and search_rep["desync_count"] == 0
            and base_rep["crash_count"] == 0
            and search_rep["crash_count"] == 0
            and base_rep["deadlock_count"] == 0
            and search_rep["deadlock_count"] == 0
        ),
        "strict_rust_backend_verified": (
            search_rep["online_search_stats"]["total_searches"] > 0
            and set(search_rep["online_search_stats"]["backends"].keys()).issubset(
                {"rust_solver", "rust_function"}
            )
        ),
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "paired_games": paired_rows,
    }

    report_path = out_path / report_filename
    report_path.write_text(json.dumps(ab_report, indent=2), encoding="utf-8")
    return ab_report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m autotft_bridge.runner",
        description="M3 50-Game GUI Bridge Automated Soak & Combat Ground-Truth Collector",
    )
    p.add_argument("--games", type=int, default=50, help="Number of consecutive 8-player games to run.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "m3_artifacts"),
        help="Output directory for trajectories, combat truth corpus, and soak report.",
    )
    p.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed.")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Path to S19 data pack.")
    p.add_argument("--swallowed-click-rate", type=float, default=0.08, help="Fault injection swallowed click rate.")
    p.add_argument("--occlusion-frame-rate", type=float, default=0.04, help="Fault injection occlusion frame rate.")
    p.add_argument("--no-carousel-snipe", action="store_true", help="Disable AI carousel snipe fault injection.")
    p.add_argument("--combat-stride", type=int, default=30, help="Periodic combat keyframe stride (ticks).")
    p.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default: auto up to 6 for >=6 games).")
    p.add_argument("--no-trajectories", action="store_true", help="Skip writing per-game JSONL trajectory files.")
    p.add_argument("--use-online-search", action="store_true", help="Enable M4 end-of-prep online positioning search.")
    p.add_argument("--ab-search", action="store_true", help="Run paired A/B comparison: Baseline vs + Rust tft-search.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.ab_search:
        ab_rep = run_ab_search_comparison(
            num_games=args.games,
            out_dir=args.out_dir,
            base_seed=args.seed,
            data_dir=args.data_dir,
            swallowed_click_rate=args.swallowed_click_rate,
            occlusion_frame_rate=args.occlusion_frame_rate,
            carousel_snipe_enabled=not args.no_carousel_snipe,
            combat_keyframe_stride=args.combat_stride,
            workers=args.workers if args.workers is not None else 4,
            verbose=not args.quiet,
        )
        if not args.quiet:
            pc = ab_rep["paired_comparison"]
            os_s = ab_rep["with_online_search"]["online_search_stats"]
            print(
                f"\n[Bridge A/B Complete] pairs={ab_rep['num_paired_games']} "
                f"zero_desyncs={ab_rep['zero_desyncs_and_crashes']} "
                f"rust_verified={ab_rep['strict_rust_backend_verified']} "
                f"top4: {ab_rep['baseline']['top4_rate']:.3f} -> {ab_rep['with_online_search']['top4_rate']:.3f} ({pc['top4_rate_delta']:+.4f}) "
                f"avg_place: {ab_rep['baseline']['avg_placement']:.3f} -> {ab_rep['with_online_search']['avg_placement']:.3f} "
                f"LP: {ab_rep['baseline']['challenger_lp_mean']:.2f} -> {ab_rep['with_online_search']['challenger_lp_mean']:.2f} "
                f"(delta={pc['challenger_lp_delta']:+.2f}, p={pc['lp_paired_stats']['one_sided_p_value']:.4f}) "
                f"S4+_WR: {ab_rep['baseline']['combat_winrate_stats']['stage4_plus_win_rate']:.3f} -> "
                f"{ab_rep['with_online_search']['combat_winrate_stats']['stage4_plus_win_rate']:.3f} "
                f"search_ms(mean/p95/max)={os_s['search_mean_ms']:.1f}/{os_s['search_p95_ms']:.1f}/{os_s['search_max_ms']:.1f} "
                f"swaps={os_s['total_swaps_executed']} elapsed={ab_rep['total_elapsed_sec']:.1f}s"
            )
        return 0 if (ab_rep["zero_desyncs_and_crashes"] and ab_rep["strict_rust_backend_verified"]) else 1

    report = run_soak_suite(
        num_games=args.games,
        out_dir=args.out_dir,
        base_seed=args.seed,
        data_dir=args.data_dir,
        swallowed_click_rate=args.swallowed_click_rate,
        occlusion_frame_rate=args.occlusion_frame_rate,
        carousel_snipe_enabled=not args.no_carousel_snipe,
        combat_keyframe_stride=args.combat_stride,
        write_trajectories=not args.no_trajectories,
        workers=args.workers,
        verbose=not args.quiet,
        use_online_search=args.use_online_search,
    )
    if not args.quiet:
        print(
            f"\n[Bridge Soak Complete] passed={report['passed']} "
            f"games={report['games_completed']}/{report['games_requested']} "
            f"desyncs={report['desync_count']} crashes={report['crash_count']} "
            f"capture_mean={report['capture_mean_ms']:.2f}ms "
            f"vision_mean={report['vision_mean_ms']:.2f}ms "
            f"combats={report['combat_truth_stats']['total_combats_recorded']} "
            f"avg_place={report['avg_placement']} elapsed={report['elapsed_sec']:.1f}s"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
