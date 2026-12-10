"""Official TFT Matchmaking Exclusion Tracker and Auto-Scout Macro (PLAN_v3.0 §6, §8.1).

- `MatchmakingTracker`: Tracks the official TFT opponent exclusion window across
  8 -> 2 alive players (8->4, 7->3, 6->2, 5->1, 4->1, 3->1, 2->0) with automatic
  pool reset whenever any player is eliminated, producing `candidate_opponents_mask: u8`.
- `AutoScoutMacro`: Cycles alive opponent boards via portrait click or hotkeys,
  verifies screen ROI transition readback (`viewed_seat == target_seat`), parses
  opponent board/traits/augments/HP/level/gold tier, and returns to home board
  within the `<1.5s` end-of-prep scouting budget.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Literal

from .contracts import (
    NUM_SEATS,
    InputBackend,
    OpponentScoutView,
    PlayerViewObservation,
    ScreenCaptureBackend,
)
from .layout_1080p import (
    HOTKEY_HOME_BOARD,
    PLAYER_RAIL_RECTS,
    SEAT_SCOUT_HOTKEYS,
)
from .vision import AnchoredVisionParser

EXCLUSION_WINDOW_BY_ALIVE: dict[int, int] = {
    8: 4,
    7: 3,
    6: 2,
    5: 1,
    4: 1,
    3: 1,
    2: 0,
    1: 0,
    0: 0,
}


class MatchmakingTracker:
    """Official TFT matchmaking exclusion-window tracker for `candidate_opponents_mask`."""

    def __init__(self, self_seat: int = 0, total_seats: int = NUM_SEATS) -> None:
        if not (0 <= self_seat < total_seats):
            raise ValueError(f"self_seat {self_seat} out of range 0..{total_seats - 1}")
        self.self_seat = self_seat
        self.total_seats = total_seats
        self._alive_seats: set[int] = set(range(total_seats))
        self._recent_opponents: list[int] = []
        self.pool_reset_count: int = 0

    @staticmethod
    def exclusion_window(alive_count: int) -> int:
        if alive_count >= 8:
            return 4
        return EXCLUSION_WINDOW_BY_ALIVE.get(max(0, alive_count), 0)

    @property
    def alive_seats(self) -> set[int]:
        return set(self._alive_seats)

    @property
    def recent_opponents(self) -> tuple[int, ...]:
        return tuple(self._recent_opponents)

    def reset(self) -> None:
        self._alive_seats = set(range(self.total_seats))
        self._recent_opponents.clear()
        self.pool_reset_count = 0

    def update_alive_seats(self, alive_seats: Iterable[int]) -> bool:
        """Update the set of alive seats. Resets exclusion history on any elimination.

        Returns `True` if one or more players were eliminated (triggering pool reset).
        """
        new_alive = {s for s in alive_seats if 0 <= s < self.total_seats}
        eliminated = self._alive_seats - new_alive
        self._alive_seats = new_alive
        if eliminated:
            self._recent_opponents.clear()
            self.pool_reset_count += 1
            return True
        return False

    def record_opponent_faced(
        self,
        opponent_seat: int,
        alive_seats: Iterable[int] | None = None,
    ) -> None:
        """Record a PvP combat opponent for the round just fought."""
        if alive_seats is not None:
            self.update_alive_seats(alive_seats)
        if opponent_seat == self.self_seat or not (0 <= opponent_seat < self.total_seats):
            return
        if opponent_seat not in self._alive_seats:
            return
        # Move opponent to most-recently-faced tail
        if opponent_seat in self._recent_opponents:
            self._recent_opponents.remove(opponent_seat)
        self._recent_opponents.append(opponent_seat)
        win = self.exclusion_window(len(self._alive_seats))
        if win == 0:
            self._recent_opponents.clear()
        elif len(self._recent_opponents) > win:
            self._recent_opponents = self._recent_opponents[-win:]

    def candidate_seats(self) -> list[int]:
        """Return sorted list of seats eligible to be faced next round."""
        alive_opps = sorted(s for s in self._alive_seats if s != self.self_seat)
        if not alive_opps:
            return []
        win = self.exclusion_window(len(self._alive_seats))
        excluded = set(self._recent_opponents[-win:]) if win > 0 else set()
        candidates = [s for s in alive_opps if s not in excluded]
        return candidates if candidates else alive_opps

    def candidate_opponents_mask(self) -> int:
        """Return `u8` bitmask of candidate next-round opponent seats."""
        mask = 0
        for seat in self.candidate_seats():
            mask |= 1 << seat
        return mask


@dataclass(slots=True)
class AutoScoutResult:
    opponents: dict[int, OpponentScoutView] = field(default_factory=dict)
    candidate_opponents_mask: int = 0
    opponents_scouted: int = 0
    returned_home: bool = False
    retries: int = 0
    elapsed_ms: float = 0.0
    per_opponent_ms: dict[int, float] = field(default_factory=dict)
    within_budget: bool = True
    errors: list[str] = field(default_factory=list)


class AutoScoutMacro:
    """Cycles alive opponents with ROI transition readback verification (<1.5s budget)."""

    def __init__(
        self,
        capture: ScreenCaptureBackend,
        input_backend: InputBackend,
        parser: AnchoredVisionParser,
        tracker: MatchmakingTracker | None = None,
        mode: Literal["click", "hotkey"] = "click",
        budget_sec: float = 1.5,
        transition_timeout_sec: float = 0.18,
        poll_interval_sec: float = 0.0,
        max_retries_per_seat: int = 2,
        max_polls_per_attempt: int = 4,
    ) -> None:
        self.capture = capture
        self.input_backend = input_backend
        self.parser = parser
        self.tracker = tracker
        self.mode = mode
        self.budget_sec = budget_sec
        self.transition_timeout_sec = transition_timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.max_retries_per_seat = max_retries_per_seat
        self.max_polls_per_attempt = max_polls_per_attempt

    def _switch_to_seat(self, seat: int) -> None:
        if self.mode == "hotkey":
            if seat == 0:
                self.input_backend.press_key(HOTKEY_HOME_BOARD)
            else:
                self.input_backend.press_key(SEAT_SCOUT_HOTKEYS[seat])
        else:
            rect = PLAYER_RAIL_RECTS[seat]
            self.input_backend.click(rect.cx, rect.cy, button="left")

    def _wait_for_viewed_seat(
        self,
        target_seat: int,
    ) -> tuple[PlayerViewObservation | None, int]:
        """Switch to `target_seat` and wait until visual readback confirms `viewed_seat == target_seat`."""
        retries = 0
        for attempt in range(self.max_retries_per_seat + 1):
            if attempt > 0:
                retries += 1
            self._switch_to_seat(target_seat)
            deadline = time.monotonic() + self.transition_timeout_sec
            for poll_i in range(self.max_polls_per_attempt):
                frame = self.capture.capture()
                obs = self.parser.parse(frame)
                if not obs.occluded and obs.viewed_seat == target_seat:
                    return obs, retries
                if self.poll_interval_sec > 0.0:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(self.poll_interval_sec)
                elif poll_i + 1 >= self.max_polls_per_attempt:
                    break
        return None, retries

    def run(
        self,
        initial_obs: PlayerViewObservation | None = None,
        candidates_only: bool = False,
    ) -> AutoScoutResult:
        """Scout alive opponents, confirm every ROI transition, and return to home board."""
        t_start = time.perf_counter()
        result = AutoScoutResult()

        if initial_obs is None:
            initial_obs = self.parser.parse(self.capture.capture())

        # Determine alive seats and update MatchmakingTracker if present
        alive_seats = [0] if initial_obs.hp > 0 else []
        for opp in initial_obs.opponents:
            if opp.alive:
                alive_seats.append(opp.seat_idx)

        if self.tracker is not None:
            self.tracker.update_alive_seats(alive_seats)
            cand_mask = self.tracker.candidate_opponents_mask()
        else:
            cand_mask = initial_obs.candidate_opponents_mask
        result.candidate_opponents_mask = cand_mask

        target_seats = [o.seat_idx for o in initial_obs.opponents if o.alive]
        if candidates_only and cand_mask:
            target_seats = [s for s in target_seats if (cand_mask >> s) & 1]
        else:
            # Visit candidate opponents first so even under tight budget they are prioritized
            target_seats.sort(key=lambda s: (0 if ((cand_mask >> s) & 1) else 1, s))

        # Pre-seed eliminated opponents from initial rail read
        for opp in initial_obs.opponents:
            if not opp.alive:
                result.opponents[opp.seat_idx] = OpponentScoutView(
                    seat_idx=opp.seat_idx,
                    hp=opp.hp,
                    alive=False,
                    level=opp.level,
                    gold_tier=opp.gold_tier,
                    augments=list(opp.augments),
                    active_traits={},
                    units=[],
                    is_candidate_opponent=False,
                )

        for seat in target_seats:
            if (time.perf_counter() - t_start) > self.budget_sec * 0.92:
                result.errors.append(f"Budget guard reached before seat {seat}")
                break
            t_seat = time.perf_counter()
            obs, seat_retries = self._wait_for_viewed_seat(seat)
            seat_ms = (time.perf_counter() - t_seat) * 1000.0
            result.retries += seat_retries
            result.per_opponent_ms[seat] = seat_ms

            if obs is None:
                result.errors.append(f"Failed transition readback for seat {seat}")
                continue

            rail_view = next((o for o in obs.opponents if o.seat_idx == seat), None)
            scout_view = OpponentScoutView(
                seat_idx=seat,
                hp=rail_view.hp if rail_view else 0,
                alive=rail_view.alive if rail_view else True,
                level=rail_view.level if rail_view else 1,
                gold_tier=rail_view.gold_tier if rail_view else 0,
                augments=list(obs.augments) if obs.augments else (list(rail_view.augments) if rail_view else []),
                active_traits=dict(obs.active_traits),
                units=list(obs.board),
                is_candidate_opponent=bool((cand_mask >> seat) & 1),
            )
            result.opponents[seat] = scout_view
            result.opponents_scouted += 1

        # Return to home board (seat 0) and confirm transition readback
        home_obs, home_retries = self._wait_for_viewed_seat(0)
        result.retries += home_retries
        result.returned_home = home_obs is not None and home_obs.viewed_seat == 0
        if not result.returned_home:
            result.errors.append("Failed to confirm return to home board (seat 0)")

        result.elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        result.within_budget = result.elapsed_ms <= (self.budget_sec * 1000.0)
        return result

    @staticmethod
    def merge_into_observation(
        home_obs: PlayerViewObservation,
        scout_result: AutoScoutResult,
    ) -> PlayerViewObservation:
        """Attach scouted opponent boards/traits and candidate mask onto `home_obs`."""
        merged_opps: list[OpponentScoutView] = []
        for opp in home_obs.opponents:
            scouted = scout_result.opponents.get(opp.seat_idx)
            if scouted is not None:
                merged_opps.append(scouted)
            else:
                merged_opps.append(opp)
        home_obs.opponents = merged_opps
        if scout_result.candidate_opponents_mask:
            home_obs.candidate_opponents_mask = scout_result.candidate_opponents_mask
        return home_obs
