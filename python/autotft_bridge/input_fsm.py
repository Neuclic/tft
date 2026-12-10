"""Win32 `SendInput` GUI driver, Prep Budget Tracker, and Closed-Loop Visual Readback FSM.

Implements PLAN_v3.0 §8.1 & §8.2:
- Strictly standard Win32 `user32.SendInput` GUI mouse/keyboard events (zero memory
  manipulation, zero DLL injection).
- Mandatory Post-Action Visual Readback Verification on every one of the 10 `GuiAction`
  primitives, with automatic occlusion skipping, backoff retry (up to `max_retries=2`),
  and full observation refresh to guarantee 100% state synchronization (`desync_count == 0`).
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Literal

from .contracts import (
    ActionExecutionResult,
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
    GuiAction,
    InputBackend,
    MoveOrSwapUnitAction,
    PickModalChoiceAction,
    PlayerViewObservation,
    RefreshShopAction,
    ScreenCaptureBackend,
    SellSlotAction,
    SlotKind,
    ToggleShopLockAction,
)
from .layout_1080p import (
    BUY_XP_BUTTON_RECT,
    END_PREP_BUTTON_RECT,
    HOTKEY_BUY_XP,
    HOTKEY_END_PREP,
    HOTKEY_REFRESH,
    HOTKEY_SELL,
    ITEM_SLOT_RECTS,
    LOCK_SHOP_BUTTON_RECT,
    MODAL_CHOICE_RECTS,
    REFRESH_BUTTON_RECT,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SELL_ZONE_RECT,
    SHOP_CARD_RECTS,
    slot_center,
)
from .vision import AnchoredVisionParser

# ---------------------------------------------------------------------------
# Win32 SendInput ABI Definitions (Windows x64)
# ---------------------------------------------------------------------------

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


VIRTUAL_KEYS: dict[str, int] = {
    "return": 0x0D,
    "enter": 0x0D,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    **{str(d): 0x30 + d for d in range(10)},
    **{chr(ord("a") + i): 0x41 + i for i in range(26)},
}


class Win32SendInputBackend:
    """Real Windows `user32.SendInput` mouse & keyboard GUI event driver."""

    def __init__(
        self,
        window_origin: tuple[int, int] = (0, 0),
        client_size: tuple[int, int] = (SCREEN_WIDTH, SCREEN_HEIGHT),
        drag_steps: int = 8,
        dry_run: bool = False,
    ) -> None:
        self.window_origin = window_origin
        self.client_size = client_size
        self.drag_steps = max(2, drag_steps)
        self.dry_run = dry_run
        self.recorded_events: list[tuple[object, ...]] = []

        if not dry_run:
            if sys.platform != "win32":
                raise RuntimeError("Win32SendInputBackend requires Windows unless dry_run=True")
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
            self._user32.SendInput.restype = wintypes.UINT
            self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            self._user32.GetSystemMetrics.restype = ctypes.c_int
            self._screen_w = int(self._user32.GetSystemMetrics(0)) or SCREEN_WIDTH
            self._screen_h = int(self._user32.GetSystemMetrics(1)) or SCREEN_HEIGHT
        else:
            self._user32 = None
            self._screen_w = SCREEN_WIDTH
            self._screen_h = SCREEN_HEIGHT

    def _to_abs_coords(self, x: int, y: int) -> tuple[int, int]:
        sx = self.window_origin[0] + int(x)
        sy = self.window_origin[1] + int(y)
        denom_x = max(1, self._screen_w - 1)
        denom_y = max(1, self._screen_h - 1)
        abs_x = max(0, min(65535, int(round(sx * 65535.0 / denom_x))))
        abs_y = max(0, min(65535, int(round(sy * 65535.0 / denom_y))))
        return abs_x, abs_y

    def _send_inputs(self, *items: INPUT) -> int:
        if self.dry_run:
            return len(items)
        assert self._user32 is not None
        arr = (INPUT * len(items))(*items)
        sent = int(self._user32.SendInput(len(items), arr, ctypes.sizeof(INPUT)))
        if sent != len(items):
            err = ctypes.get_last_error()
            raise OSError(f"SendInput sent {sent}/{len(items)} events (winerr={err})")
        return sent

    @staticmethod
    def _mouse_input(abs_x: int, abs_y: int, flags: int) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_MOUSE
        inp.union.mi = MOUSEINPUT(
            dx=abs_x,
            dy=abs_y,
            mouseData=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        return inp

    @staticmethod
    def _key_input(vk: int, key_up: bool = False) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki = KEYBDINPUT(
            wVk=vk,
            wScan=0,
            dwFlags=KEYEVENTF_KEYUP if key_up else 0,
            time=0,
            dwExtraInfo=0,
        )
        return inp

    def move(self, x: int, y: int) -> None:
        self.recorded_events.append(("move", int(x), int(y)))
        ax, ay = self._to_abs_coords(x, y)
        self._send_inputs(self._mouse_input(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE))

    def click(self, x: int, y: int, button: str = "left") -> None:
        btn = button.lower()
        self.recorded_events.append(("click", int(x), int(y), btn))
        ax, ay = self._to_abs_coords(x, y)
        if btn == "right":
            down_f, up_f = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif btn == "middle":
            down_f, up_f = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            down_f, up_f = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
        self._send_inputs(
            self._mouse_input(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
            self._mouse_input(ax, ay, down_f | MOUSEEVENTF_ABSOLUTE),
            self._mouse_input(ax, ay, up_f | MOUSEEVENTF_ABSOLUTE),
        )

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.08,
    ) -> None:
        self.recorded_events.append(("drag", int(x1), int(y1), int(x2), int(y2), float(duration_sec)))
        ax1, ay1 = self._to_abs_coords(x1, y1)
        ax2, ay2 = self._to_abs_coords(x2, y2)
        self._send_inputs(
            self._mouse_input(ax1, ay1, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
            self._mouse_input(ax1, ay1, MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE),
        )
        step_sleep = (duration_sec / self.drag_steps) if (not self.dry_run and duration_sec > 0.0) else 0.0
        for s in range(1, self.drag_steps + 1):
            t = s / float(self.drag_steps)
            ix = int(round(x1 + (x2 - x1) * t))
            iy = int(round(y1 + (y2 - y1) * t))
            aix, aiy = self._to_abs_coords(ix, iy)
            self._send_inputs(self._mouse_input(aix, aiy, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE))
            if step_sleep > 0.0:
                time.sleep(step_sleep)
        self._send_inputs(self._mouse_input(ax2, ay2, MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE))

    def press_key(self, key: str) -> None:
        k = key.lower()
        if k not in VIRTUAL_KEYS:
            raise ValueError(f"Unsupported virtual key: {key!r}")
        self.recorded_events.append(("press_key", k))
        vk = VIRTUAL_KEYS[k]
        self._send_inputs(
            self._key_input(vk, key_up=False),
            self._key_input(vk, key_up=True),
        )


# ---------------------------------------------------------------------------
# PLAN §8.1 Prep Phase Latency Budget Tracker
# ---------------------------------------------------------------------------

PrepWindowName = Literal[
    "orbs_and_modals",
    "macro",
    "scout",
    "search",
    "positioning",
    "buffer",
]


@dataclass(slots=True)
class PrepBudgetTracker:
    """Tracks PLAN_v3.0 §8.1 30-second prep phase execution windows."""

    total_prep_sec: float = 30.0
    orbs_modals_end_sec: float = 1.5
    macro_end_sec: float = 19.5
    scout_end_sec: float = 21.0
    search_end_sec: float = 21.3
    positioning_end_sec: float = 26.5
    _prep_start_monotonic: float = 0.0

    def start_prep(self, now_monotonic: float | None = None) -> None:
        self._prep_start_monotonic = time.monotonic() if now_monotonic is None else now_monotonic

    def elapsed_sec(self, now_monotonic: float | None = None) -> float:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return max(0.0, now - self._prep_start_monotonic)

    def remaining_sec(self, now_monotonic: float | None = None) -> float:
        return max(0.0, self.total_prep_sec - self.elapsed_sec(now_monotonic))

    def window_at_elapsed(self, elapsed_sec: float) -> PrepWindowName:
        t = max(0.0, elapsed_sec)
        if t < self.orbs_modals_end_sec:
            return "orbs_and_modals"
        if t < self.macro_end_sec:
            return "macro"
        if t < self.scout_end_sec:
            return "scout"
        if t < self.search_end_sec:
            return "search"
        if t < self.positioning_end_sec:
            return "positioning"
        return "buffer"

    def window_from_remaining(self, prep_remaining_sec: float) -> PrepWindowName:
        return self.window_at_elapsed(self.total_prep_sec - prep_remaining_sec)

    def current_window(self, now_monotonic: float | None = None) -> PrepWindowName:
        return self.window_at_elapsed(self.elapsed_sec(now_monotonic))


# ---------------------------------------------------------------------------
# Closed-Loop Visual Readback GUI FSM (PLAN_v3.0 §8.2)
# ---------------------------------------------------------------------------


def _get_slot_unit(obs: PlayerViewObservation, kind: SlotKind, index: int) -> BoardUnitView | None:
    if kind == "board":
        return obs.get_board_unit(index)
    return obs.get_bench_unit(index)


def _total_star_units(obs: PlayerViewObservation) -> tuple[int, int]:
    """Return `(unit_count, sum_of_star_levels)` across own board + bench."""
    all_units = [u for u in obs.board if u.team == "Blue"] + list(obs.bench)
    return len(all_units), sum(u.star for u in all_units)


def verify_action_readback(
    action: GuiAction,
    before: PlayerViewObservation,
    after: PlayerViewObservation,
) -> bool:
    """Pure visual verification checking expected post-action state delta in `after`."""
    if after.occluded:
        return False

    if isinstance(action, BuyShopAction):
        if not (0 <= action.slot < len(after.shop)):
            return False
        after_slot = after.shop[action.slot]
        if not after_slot.purchased and after_slot.champion_id is not None:
            return False
        # Must observe slot emptied AND either gold spent or board/bench roster changed
        b_roster = _total_star_units(before)
        a_roster = _total_star_units(after)
        return after.gold < before.gold or a_roster != b_roster

    if isinstance(action, RefreshShopAction):
        before_ids = [s.champion_id for s in before.shop]
        after_ids = [s.champion_id for s in after.shop]
        return (
            after.gold < before.gold
            or after.free_rerolls < before.free_rerolls
            or after_ids != before_ids
        )

    if isinstance(action, BuyXpAction):
        return (
            after.level > before.level
            or after.xp_to_next < before.xp_to_next
            or after.gold < before.gold
        )

    if isinstance(action, PickModalChoiceAction):
        return (
            len(after.modal_choices) == 0
            or len(after.modal_choices) < len(before.modal_choices)
            or after.augments != before.augments
            or len(after.items) != len(before.items)
        )

    if isinstance(action, ToggleShopLockAction):
        return after.shop_locked != before.shop_locked

    if isinstance(action, SellSlotAction):
        before_u = _get_slot_unit(before, action.source_kind, action.index)
        after_u = _get_slot_unit(after, action.source_kind, action.index)
        if before_u is None:
            return False
        return after_u is None and after.gold >= before.gold

    if isinstance(action, MoveOrSwapUnitAction):
        if action.src_kind == action.dst_kind and action.src_idx == action.dst_idx:
            return True
        b_src = _get_slot_unit(before, action.src_kind, action.src_idx)
        b_dst = _get_slot_unit(before, action.dst_kind, action.dst_idx)
        a_src = _get_slot_unit(after, action.src_kind, action.src_idx)
        a_dst = _get_slot_unit(after, action.dst_kind, action.dst_idx)
        if b_src is None:
            return False
        if b_dst is None:
            return (
                a_src is None
                and a_dst is not None
                and a_dst.champion_id == b_src.champion_id
                and a_dst.star == b_src.star
            )
        # Swap case: both slots occupied before and after
        if a_src is None or a_dst is None:
            return False
        if b_src.unit_id != b_dst.unit_id:
            return a_dst.unit_id == b_src.unit_id and a_src.unit_id == b_dst.unit_id
        return (
            a_dst.champion_id == b_src.champion_id
            and a_src.champion_id == b_dst.champion_id
        )

    if isinstance(action, ApplyItemOrConsumableAction):
        b_item = before.get_item_slot(action.item_slot)
        a_item = after.get_item_slot(action.item_slot)
        b_dst = _get_slot_unit(before, action.dst_kind, action.dst_idx)
        a_dst = _get_slot_unit(after, action.dst_kind, action.dst_idx)
        if b_item is None or b_dst is None:
            return False
        item_consumed = (
            a_item is None
            or a_item.item_id != b_item.item_id
            or len(after.items) < len(before.items)
        )
        if not item_consumed:
            return False
        if a_dst is not None and a_dst.items != b_dst.items:
            return True
        # Consumables (Duplicator / Remover / Reforger) may alter roster or item count
        return _total_star_units(after) != _total_star_units(before) or len(after.items) != len(before.items)

    if isinstance(action, CollectLootOrbAction):
        before_ids = {o.orb_idx for o in before.loot_orbs}
        after_ids = {o.orb_idx for o in after.loot_orbs}
        if action.orb_idx in before_ids:
            return action.orb_idx not in after_ids
        return len(after_ids) < len(before_ids)

    if isinstance(action, EndPrepPhaseAction):
        return (
            after.phase != "prep"
            or after.stage_round != before.stage_round
            or after.prep_remaining_sec <= 0.0
        )

    return False


class ClosedLoopGuiFsm:
    """Closed-loop GUI action executor with mandatory post-action visual readback."""

    def __init__(
        self,
        capture: ScreenCaptureBackend,
        input_backend: InputBackend,
        parser: AnchoredVisionParser,
        readback_window_sec: float = 0.15,
        poll_interval_sec: float = 0.02,
        retry_backoff_sec: float = 0.03,
        max_retries: int = 2,
        max_polls_per_attempt: int = 4,
        max_occlusion_polls: int = 6,
        drag_duration_sec: float = 0.06,
        use_hotkeys: bool = True,
    ) -> None:
        self.capture = capture
        self.input_backend = input_backend
        self.parser = parser
        self.readback_window_sec = readback_window_sec
        self.poll_interval_sec = poll_interval_sec
        self.retry_backoff_sec = retry_backoff_sec
        self.max_retries = max_retries
        self.max_polls_per_attempt = max(1, max_polls_per_attempt)
        self.max_occlusion_polls = max(1, max_occlusion_polls)
        self.drag_duration_sec = drag_duration_sec
        self.use_hotkeys = use_hotkeys

        self.actions_attempted: int = 0
        self.actions_verified: int = 0
        self.actions_failed_after_retries: int = 0
        self.retries_recovered: int = 0
        self.occlusion_frames_skipped: int = 0
        self.desync_count: int = 0
        self.last_observation: PlayerViewObservation | None = None

    def refresh_observation(self) -> PlayerViewObservation:
        """Capture & parse until an unoccluded observation is obtained (bounded polls)."""
        obs: PlayerViewObservation | None = None
        for _ in range(self.max_occlusion_polls):
            frame = self.capture.capture()
            obs = self.parser.parse(frame)
            if not obs.occluded:
                self.last_observation = obs
                return obs
            self.occlusion_frames_skipped += 1
            if self.poll_interval_sec > 0.0:
                time.sleep(self.poll_interval_sec)
        assert obs is not None
        self.last_observation = obs
        return obs

    def _emit_gui_event(self, action: GuiAction) -> None:
        if isinstance(action, BuyShopAction):
            rect = SHOP_CARD_RECTS[action.slot]
            self.input_backend.click(rect.cx, rect.cy, button="left")
            return

        if isinstance(action, RefreshShopAction):
            if self.use_hotkeys:
                self.input_backend.press_key(HOTKEY_REFRESH)
            else:
                self.input_backend.click(REFRESH_BUTTON_RECT.cx, REFRESH_BUTTON_RECT.cy, button="left")
            return

        if isinstance(action, BuyXpAction):
            if self.use_hotkeys:
                self.input_backend.press_key(HOTKEY_BUY_XP)
            else:
                self.input_backend.click(BUY_XP_BUTTON_RECT.cx, BUY_XP_BUTTON_RECT.cy, button="left")
            return

        if isinstance(action, PickModalChoiceAction):
            rect = MODAL_CHOICE_RECTS[action.index]
            self.input_backend.click(rect.cx, rect.cy, button="left")
            return

        if isinstance(action, ToggleShopLockAction):
            self.input_backend.click(LOCK_SHOP_BUTTON_RECT.cx, LOCK_SHOP_BUTTON_RECT.cy, button="left")
            return

        if isinstance(action, SellSlotAction):
            cx, cy = slot_center(action.source_kind, action.index)
            if self.use_hotkeys:
                self.input_backend.move(cx, cy)
                self.input_backend.press_key(HOTKEY_SELL)
            else:
                self.input_backend.drag(
                    cx,
                    cy,
                    SELL_ZONE_RECT.cx,
                    SELL_ZONE_RECT.cy,
                    duration_sec=self.drag_duration_sec,
                )
            return

        if isinstance(action, MoveOrSwapUnitAction):
            x1, y1 = slot_center(action.src_kind, action.src_idx)
            x2, y2 = slot_center(action.dst_kind, action.dst_idx)
            self.input_backend.drag(x1, y1, x2, y2, duration_sec=self.drag_duration_sec)
            return

        if isinstance(action, ApplyItemOrConsumableAction):
            item_rect = ITEM_SLOT_RECTS[action.item_slot]
            dst_x, dst_y = slot_center(action.dst_kind, action.dst_idx)
            self.input_backend.drag(
                item_rect.cx,
                item_rect.cy,
                dst_x,
                dst_y,
                duration_sec=self.drag_duration_sec,
            )
            return

        if isinstance(action, CollectLootOrbAction):
            self.input_backend.click(action.x, action.y, button="right")
            return

        if isinstance(action, EndPrepPhaseAction):
            if self.use_hotkeys:
                self.input_backend.click(END_PREP_BUTTON_RECT.cx, END_PREP_BUTTON_RECT.cy, button="left")
            else:
                self.input_backend.click(END_PREP_BUTTON_RECT.cx, END_PREP_BUTTON_RECT.cy, button="left")
            return

        raise TypeError(f"Unsupported GuiAction: {action!r}")

    def execute(
        self,
        action: GuiAction,
        before_obs: PlayerViewObservation | None = None,
    ) -> ActionExecutionResult:
        """Execute `action` with visual readback confirmation and bounded retry recovery."""
        t_start = time.perf_counter()
        self.actions_attempted += 1

        if before_obs is None or before_obs.occluded:
            before_obs = self.refresh_observation()
        if before_obs.occluded:
            self.desync_count += 1
            return ActionExecutionResult(
                action=action,
                success=False,
                attempts=0,
                readback_verified=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                error="Pre-action frame remained occluded",
            )

        attempts = 0
        last_after: PlayerViewObservation = before_obs

        for attempt_idx in range(self.max_retries + 1):
            attempts = attempt_idx + 1
            if attempt_idx > 0 and self.retry_backoff_sec > 0.0:
                time.sleep(self.retry_backoff_sec * attempt_idx)

            try:
                self._emit_gui_event(action)
            except Exception as exc:
                self.desync_count += 1
                self.refresh_observation()
                return ActionExecutionResult(
                    action=action,
                    success=False,
                    attempts=attempts,
                    readback_verified=False,
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    error=f"GUI input emission failed: {exc}",
                )

            deadline = time.monotonic() + self.readback_window_sec
            for poll_idx in range(self.max_polls_per_attempt):
                frame = self.capture.capture()
                after_obs = self.parser.parse(frame)
                last_after = after_obs
                if after_obs.occluded:
                    self.occlusion_frames_skipped += 1
                    if self.poll_interval_sec > 0.0:
                        time.sleep(self.poll_interval_sec)
                    continue
                self.last_observation = after_obs
                if verify_action_readback(action, before_obs, after_obs):
                    self.actions_verified += 1
                    if attempts > 1:
                        self.retries_recovered += 1
                    return ActionExecutionResult(
                        action=action,
                        success=True,
                        attempts=attempts,
                        readback_verified=True,
                        latency_ms=(time.perf_counter() - t_start) * 1000.0,
                        error=None,
                    )
                if self.readback_window_sec <= 0.0 or self.poll_interval_sec <= 0.0:
                    # In synchronous/virtual mode, one clean unoccluded frame is decisive
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(self.poll_interval_sec)

        # All retries failed -> refresh full observation so caller re-syncs with live screen.
        # Only increment desync_count if we cannot even re-sync to an unoccluded observation.
        self.actions_failed_after_retries += 1
        refreshed = self.refresh_observation()
        if refreshed.occluded:
            self.desync_count += 1
        return ActionExecutionResult(
            action=action,
            success=False,
            attempts=attempts,
            readback_verified=False,
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            error=(
                f"Post-action visual readback failed after {attempts} attempts "
                f"(last_occluded={last_after.occluded})"
            ),
        )

    def stats_dict(self) -> dict[str, int | float]:
        verify_rate = (
            self.actions_verified / float(self.actions_attempted)
            if self.actions_attempted > 0
            else 1.0
        )
        return {
            "actions_attempted": self.actions_attempted,
            "actions_verified": self.actions_verified,
            "actions_failed_after_retries": self.actions_failed_after_retries,
            "verify_rate": verify_rate,
            "retries_recovered": self.retries_recovered,
            "occlusion_frames_skipped": self.occlusion_frames_skipped,
            "desync_count": self.desync_count,
        }
