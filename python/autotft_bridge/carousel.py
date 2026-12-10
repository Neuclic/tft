"""Carousel Ring Reflex Controller (PLAN_v3.0 §8.2).

Scores rotating `(item_id, champion_id)` pairs, estimates ring angular velocity
`omega (rad/s)` across consecutive visual frames, computes tangent lead-intercept
points `(ix, iy)` based on Little Legend travel speed, emits right-click move
commands, and detects sniped targets to retarget in `<50ms`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

from .contracts import (
    CarouselEntityView,
    InputBackend,
    PlayerViewObservation,
    ScreenCaptureBackend,
)
from .layout_1080p import (
    CAROUSEL_ARENA_RECT,
    CAROUSEL_CENTER_X,
    CAROUSEL_CENTER_Y,
    CAROUSEL_RING_RADIUS,
    S19Registry,
    get_default_registry,
)
from .vision import AnchoredVisionParser

DEFAULT_COMPONENT_WEIGHTS: dict[str, float] = {
    "TFT_Item_Spatula": 10.0,
    "TFT_Item_BFSword": 6.5,
    "TFT_Item_RecurveBow": 6.5,
    "TFT_Item_NeedlesslyLargeRod": 6.0,
    "TFT_Item_TearOfTheGoddess": 6.0,
    "TFT_Item_SparringGloves": 5.8,
    "TFT_Item_ChainVest": 5.0,
    "TFT_Item_NegatronCloak": 4.8,
    "TFT_Item_GiantsBelt": 5.2,
}


def default_carousel_scorer(
    item_id: str,
    champion_id: str,
    registry: S19Registry | None = None,
) -> float:
    """Default value heuristic scoring `(item_id, champion_id)` for carousel picks."""
    reg = registry if registry is not None else get_default_registry()
    item_score = DEFAULT_COMPONENT_WEIGHTS.get(item_id, 5.5)
    cat = reg.item_category.get(item_id, "")
    if cat in ("Completed", "Artifact", "Radiant", "Emblem"):
        item_score += 4.0
    cost_score = float(reg.champ_cost.get(champion_id, 1)) * 1.15
    return item_score + cost_score


def _wrap_angle_diff(a2: float, a1: float) -> float:
    """Signed shortest angular difference `a2 - a1` wrapped into `[-pi, pi]`."""
    return math.atan2(math.sin(a2 - a1), math.cos(a2 - a1))


@dataclass(slots=True)
class CarouselStepDecision:
    target_slot: int | None
    target_champion_id: str | None
    target_item_id: str | None
    target_score: float
    intercept_xy: tuple[int, int] | None
    estimated_omega_rad_s: float
    lead_time_sec: float
    retargeted: bool
    retarget_latency_ms: float | None
    sniped_slot: int | None


class CarouselReflexController:
    """Visual lead-intercept controller for TFT Carousel rounds."""

    def __init__(
        self,
        input_backend: InputBackend,
        scorer: Callable[[str, str], float] | None = None,
        registry: S19Registry | None = None,
        little_legend_speed_px_per_sec: float = 280.0,
        ring_center: tuple[float, float] = (float(CAROUSEL_CENTER_X), float(CAROUSEL_CENTER_Y)),
        ring_radius: float = float(CAROUSEL_RING_RADIUS),
        default_omega_rad_per_sec: float = 0.65,
        max_lead_sec: float = 1.6,
        omega_ema_alpha: float = 0.45,
    ) -> None:
        self.input_backend = input_backend
        self.registry = registry if registry is not None else get_default_registry()
        self.scorer = (
            scorer
            if scorer is not None
            else (lambda item_id, champ_id: default_carousel_scorer(item_id, champ_id, self.registry))
        )
        self.little_legend_speed_px_per_sec = max(10.0, float(little_legend_speed_px_per_sec))
        self.ring_cx = float(ring_center[0])
        self.ring_cy = float(ring_center[1])
        self.ring_radius = float(ring_radius)
        self.default_omega_rad_per_sec = float(default_omega_rad_per_sec)
        self.max_lead_sec = float(max_lead_sec)
        self.omega_ema_alpha = float(omega_ema_alpha)

        self._prev_angles: dict[int, float] = {}
        self._prev_timestamp: float | None = None
        self._estimated_omega: float | None = None
        self.current_target_slot: int | None = None
        self.retarget_count: int = 0
        self.retarget_latencies_ms: list[float] = []
        self.commands_issued: int = 0

    def reset(self) -> None:
        self._prev_angles.clear()
        self._prev_timestamp = None
        self._estimated_omega = None
        self.current_target_slot = None

    @property
    def estimated_omega_rad_per_sec(self) -> float:
        if self._estimated_omega is not None:
            return self._estimated_omega
        return self.default_omega_rad_per_sec

    def _update_omega_estimate(
        self,
        entities: list[CarouselEntityView],
        timestamp_monotonic: float,
    ) -> float:
        cur_angles = {e.slot_idx: e.angle_rad for e in entities if e.available}
        if self._prev_timestamp is not None:
            dt = timestamp_monotonic - self._prev_timestamp
            if dt > 1e-4:
                samples: list[float] = []
                for slot_idx, ang in cur_angles.items():
                    if slot_idx in self._prev_angles:
                        d_ang = _wrap_angle_diff(ang, self._prev_angles[slot_idx])
                        samples.append(d_ang / dt)
                if samples:
                    samples.sort()
                    median_omega = samples[len(samples) // 2]
                    if self._estimated_omega is None:
                        self._estimated_omega = median_omega
                    else:
                        a = self.omega_ema_alpha
                        self._estimated_omega = a * median_omega + (1.0 - a) * self._estimated_omega
        self._prev_angles = cur_angles
        self._prev_timestamp = timestamp_monotonic
        return self.estimated_omega_rad_per_sec

    def rank_entities(
        self,
        entities: list[CarouselEntityView],
    ) -> list[tuple[float, CarouselEntityView]]:
        ranked = [
            (float(self.scorer(e.item_id, e.champion_id)), e)
            for e in entities
            if e.available
        ]
        ranked.sort(key=lambda pair: (-pair[0], pair[1].slot_idx))
        return ranked

    def compute_lead_intercept(
        self,
        entity: CarouselEntityView,
        little_legend_xy: tuple[float, float] | None,
        omega_rad_per_sec: float,
    ) -> tuple[tuple[int, int], float]:
        """Iteratively solve intercept point `(ix, iy)` on the carousel ring."""
        if little_legend_xy is None:
            ix = int(round(entity.x))
            iy = int(round(entity.y))
            return self._clamp_arena(ix, iy), 0.0

        lx, ly = float(little_legend_xy[0]), float(little_legend_xy[1])
        v = self.little_legend_speed_px_per_sec
        r = self.ring_radius
        t = min(self.max_lead_sec, math.hypot(entity.x - lx, entity.y - ly) / v)

        px, py = entity.x, entity.y
        for _ in range(5):
            pred_angle = entity.angle_rad + omega_rad_per_sec * t
            px = self.ring_cx + r * math.cos(pred_angle)
            py = self.ring_cy + r * math.sin(pred_angle)
            dist = math.hypot(px - lx, py - ly)
            t = max(0.0, min(self.max_lead_sec, dist / v))

        ix = int(round(px))
        iy = int(round(py))
        return self._clamp_arena(ix, iy), t

    @staticmethod
    def _clamp_arena(x: int, y: int) -> tuple[int, int]:
        cx = max(CAROUSEL_ARENA_RECT.x + 4, min(CAROUSEL_ARENA_RECT.x2 - 4, x))
        cy = max(CAROUSEL_ARENA_RECT.y + 4, min(CAROUSEL_ARENA_RECT.y2 - 4, y))
        return (cx, cy)

    def step(self, obs: PlayerViewObservation) -> CarouselStepDecision:
        """Process one carousel observation frame, retarget if sniped, and issue move click."""
        t_step = time.perf_counter()
        if obs.phase != "carousel" or obs.occluded:
            return CarouselStepDecision(
                target_slot=self.current_target_slot,
                target_champion_id=None,
                target_item_id=None,
                target_score=0.0,
                intercept_xy=None,
                estimated_omega_rad_s=self.estimated_omega_rad_per_sec,
                lead_time_sec=0.0,
                retargeted=False,
                retarget_latency_ms=None,
                sniped_slot=None,
            )

        omega = self._update_omega_estimate(obs.carousel_entities, obs.timestamp_monotonic)
        ranked = self.rank_entities(obs.carousel_entities)
        if not ranked:
            return CarouselStepDecision(
                target_slot=None,
                target_champion_id=None,
                target_item_id=None,
                target_score=0.0,
                intercept_xy=None,
                estimated_omega_rad_s=omega,
                lead_time_sec=0.0,
                retargeted=False,
                retarget_latency_ms=None,
                sniped_slot=self.current_target_slot,
            )

        avail_by_slot = {e.slot_idx: (sc, e) for sc, e in ranked}
        sniped_slot: int | None = None
        retargeted = False
        retarget_latency_ms: float | None = None

        if self.current_target_slot is not None and self.current_target_slot not in avail_by_slot:
            # First-choice target disappeared (sniped by another player!) -> retarget immediately
            sniped_slot = self.current_target_slot
            retargeted = True
            self.retarget_count += 1
            best_score, chosen = ranked[0]
            self.current_target_slot = chosen.slot_idx
        elif self.current_target_slot is None:
            best_score, chosen = ranked[0]
            self.current_target_slot = chosen.slot_idx
        else:
            # Keep chasing current highest-priority target unless a strictly better one appeared
            best_score, best_ent = ranked[0]
            cur_score, cur_ent = avail_by_slot[self.current_target_slot]
            if best_score > cur_score + 1e-6:
                chosen = best_ent
                self.current_target_slot = chosen.slot_idx
                retargeted = True
            else:
                best_score, chosen = cur_score, cur_ent

        intercept_xy, lead_sec = self.compute_lead_intercept(chosen, obs.little_legend_xy, omega)
        self.input_backend.click(intercept_xy[0], intercept_xy[1], button="right")
        self.commands_issued += 1

        if retargeted:
            retarget_latency_ms = (time.perf_counter() - t_step) * 1000.0
            self.retarget_latencies_ms.append(retarget_latency_ms)

        return CarouselStepDecision(
            target_slot=chosen.slot_idx,
            target_champion_id=chosen.champion_id,
            target_item_id=chosen.item_id,
            target_score=best_score,
            intercept_xy=intercept_xy,
            estimated_omega_rad_s=omega,
            lead_time_sec=lead_sec,
            retargeted=retargeted,
            retarget_latency_ms=retarget_latency_ms,
            sniped_slot=sniped_slot,
        )

    def run_carousel_loop(
        self,
        capture: ScreenCaptureBackend,
        parser: AnchoredVisionParser,
        max_steps: int = 200,
        poll_interval_sec: float = 0.0,
    ) -> list[CarouselStepDecision]:
        """Drive carousel movement continuously until `phase != 'carousel'` or `max_steps`."""
        self.reset()
        decisions: list[CarouselStepDecision] = []
        for _ in range(max_steps):
            obs = parser.parse(capture.capture())
            if obs.phase != "carousel":
                break
            decisions.append(self.step(obs))
            if poll_interval_sec > 0.0:
                time.sleep(poll_interval_sec)
        return decisions
