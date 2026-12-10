"""Comprehensive unit tests & latency benchmarks for `autotft_bridge` core modules.

Covers:
1. Contracts, coordinate helpers, non-overlapping 1080p ROI geometry, S19 registry & checksummed patches.
2. 1080p RGB rendering + `AnchoredVisionParser` round-trip accuracy (prep, combat, carousel, gameover, occlusion)
   AND strict `<15ms` pure-Python full-frame parse latency benchmark.
3. `MatchmakingTracker` official exclusion rules (8 -> 2 players + elimination resets) & `AutoScoutMacro`
   transition readback verification under swallowed clicks & occlusion.
4. `Win32SendInputBackend` x64 ABI & dry-run, `PrepBudgetTracker` §8.1 windows, and `ClosedLoopGuiFsm`
   execution + post-action visual readback across ALL 10 `GuiAction` primitives under fault injection (0 desyncs).
5. `CarouselReflexController` angular-velocity tracking, tangent lead-intercept physics, and `<50ms` snipe retargeting.
6. `Capture` backends (`CallbackFrameSource`, `DxgiScreenCapture`, `GdiBitBltCapture`, `measure_capture_latency`).
"""

from __future__ import annotations

import copy
import ctypes
import math
import sys
import time
import unittest
from pathlib import Path

ROOT_PY = str(Path(__file__).resolve().parents[2])
if ROOT_PY not in sys.path:
    sys.path.insert(0, ROOT_PY)

from autotft_bridge.auto_scout import AutoScoutMacro, MatchmakingTracker
from autotft_bridge.capture import (
    CallbackFrameSource,
    DxgiScreenCapture,
    GdiBitBltCapture,
    measure_capture_latency,
)
from autotft_bridge.carousel import CarouselReflexController, default_carousel_scorer
from autotft_bridge.contracts import (
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CarouselEntityView,
    CollectLootOrbAction,
    CombatFrameObservation,
    EndPrepPhaseAction,
    FrameBuffer,
    ItemSlotView,
    LootOrbView,
    ModalChoiceView,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PickModalChoiceAction,
    PlayerViewObservation,
    Rect,
    RefreshShopAction,
    SellSlotAction,
    ShopSlotView,
    ToggleShopLockAction,
    blue_tile_id,
    rc_to_tile_id,
    tile_id_to_blue_local,
    tile_id_to_rc,
)
from autotft_bridge.input_fsm import (
    INPUT,
    ClosedLoopGuiFsm,
    PrepBudgetTracker,
    Win32SendInputBackend,
)
from autotft_bridge.layout_1080p import (
    BENCH_SLOT_RECTS,
    BOARD_HEX_RECTS,
    BUY_XP_BUTTON_RECT,
    CAROUSEL_CENTER_X,
    CAROUSEL_CENTER_Y,
    CAROUSEL_RING_RADIUS,
    END_PREP_BUTTON_RECT,
    ITEM_SLOT_RECTS,
    LOCK_SHOP_BUTTON_RECT,
    LOOT_ORB_ANCHORS,
    MODAL_CHOICE_RECTS,
    PLAYER_RAIL_RECTS,
    REFRESH_BUTTON_RECT,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SELL_ZONE_RECT,
    SHOP_CARD_RECTS,
    S19Registry,
    decode_id_patch_from_bytes,
    draw_id_patch,
    get_default_registry,
    hit_test_bench_slot,
    hit_test_board_tile,
    hit_test_item_slot,
    hit_test_loot_orb,
    hit_test_modal_slot,
    hit_test_rail_seat,
    hit_test_shop_slot,
    new_blank_frame_buffer,
    pack_code12_with_checksum,
    render_observation_frame,
    unpack_code12_with_checksum,
)
from autotft_bridge.vision import AnchoredVisionParser, benchmark_vision_parser


def _rects_overlap(a: Rect, b: Rect) -> bool:
    return not (a.x2 <= b.x or b.x2 <= a.x or a.y2 <= b.y or b.y2 <= a.y)


# ---------------------------------------------------------------------------
# Lightweight Pixel-Rendering Harness for FSM & Auto-Scout Fault-Injection Tests
# ---------------------------------------------------------------------------


class _PixelMockClient:
    """Pure-GUI mock 1080p client implementing ScreenCaptureBackend & InputBackend."""

    def __init__(
        self,
        registry: S19Registry,
        obs: PlayerViewObservation,
        opponent_boards: dict[int, tuple[list[BoardUnitView], dict[str, int], list[str]]] | None = None,
        swallow_schedule: list[bool] | None = None,
        occlusion_schedule: list[bool] | None = None,
    ) -> None:
        self.registry = registry
        self.obs = copy.deepcopy(obs)
        self.opponent_boards = opponent_boards or {}
        self._swallow_schedule = list(swallow_schedule or [])
        self._occlusion_schedule = list(occlusion_schedule or [])
        self._buf = new_blank_frame_buffer()
        self._cursor = (0, 0)
        self._frame_seq = 0
        self._next_unit_id = 40
        self._shop_pool = [
            ch for ch in sorted(registry.champ_to_code.keys())[:10]
        ]
        self._roll_idx = 0

    @property
    def backend_name(self) -> str:
        return "pixel_mock_client"

    def close(self) -> None:
        pass

    def _consume_swallow(self) -> bool:
        if self._swallow_schedule:
            return self._swallow_schedule.pop(0)
        return False

    def _consume_occlusion(self) -> bool:
        if self._occlusion_schedule:
            return self._occlusion_schedule.pop(0)
        return False

    def capture(self) -> FrameBuffer:
        self._frame_seq += 1
        view = copy.deepcopy(self.obs)
        view.frame_seq = self._frame_seq
        view.timestamp_monotonic = time.monotonic()
        view.occluded = self._consume_occlusion()

        if view.viewed_seat != 0 and view.viewed_seat in self.opponent_boards:
            opp_units, opp_traits, opp_augs = self.opponent_boards[view.viewed_seat]
            view.board = copy.deepcopy(opp_units)
            view.active_traits = dict(opp_traits)
            view.augments = list(opp_augs)
            view.bench = []
            view.loot_orbs = []

        return render_observation_frame(view, self.registry, buf=self._buf)

    def move(self, x: int, y: int) -> None:
        self._cursor = (x, y)

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._cursor = (x, y)
        if self._consume_swallow():
            return

        if button == "right":
            orb_idx = hit_test_loot_orb(x, y, radius=24)
            if orb_idx is not None:
                self.obs.loot_orbs = [o for o in self.obs.loot_orbs if o.orb_idx != orb_idx]
            return

        # Left click routing
        if self.obs.modal_choices:
            m_idx = hit_test_modal_slot(x, y)
            if m_idx is not None:
                picked = next((c for c in self.obs.modal_choices if c.index == m_idx), None)
                if picked is not None:
                    if picked.kind == "augment":
                        self.obs.augments.append(picked.choice_id)
                    elif picked.kind == "anvil":
                        used = {it.slot for it in self.obs.items}
                        free_slot = next((i for i in range(15) if i not in used), None)
                        if free_slot is not None:
                            self.obs.items.append(ItemSlotView(free_slot, picked.choice_id))
                    self.obs.modal_choices = []
                return

        seat = hit_test_rail_seat(x, y)
        if seat is not None:
            self.obs.viewed_seat = seat
            return

        s_idx = hit_test_shop_slot(x, y)
        if s_idx is not None:
            sv = self.obs.shop[s_idx]
            if not sv.purchased and sv.champion_id and self.obs.gold >= sv.cost:
                # Check 3-of-a-kind 2-star auto-combine
                same_1s = [
                    u for u in (self.obs.board + self.obs.bench)
                    if u.champion_id == sv.champion_id and u.star == 1 and u.team == "Blue"
                ]
                if len(same_1s) >= 2:
                    self.obs.gold -= sv.cost
                    sv.purchased = True
                    sv.champion_id = None
                    sv.cost = 0
                    keep = same_1s[0]
                    drop = same_1s[1]
                    keep.star = 2
                    if drop in self.obs.bench:
                        self.obs.bench.remove(drop)
                    elif drop in self.obs.board:
                        self.obs.board.remove(drop)
                    return
                used_b = {u.bench_slot for u in self.obs.bench}
                free_b = next((i for i in range(9) if i not in used_b), None)
                if free_b is not None:
                    self.obs.gold -= sv.cost
                    cid = sv.champion_id
                    sv.purchased = True
                    sv.champion_id = None
                    sv.cost = 0
                    self._next_unit_id += 1
                    self.obs.bench.append(
                        BoardUnitView(self._next_unit_id, cid, 1, -1, free_b, [], 1.0, 0.0, "Blue")
                    )
            return

        if BUY_XP_BUTTON_RECT.contains(x, y):
            self._do_buy_xp()
            return
        if REFRESH_BUTTON_RECT.contains(x, y):
            self._do_refresh()
            return
        if LOCK_SHOP_BUTTON_RECT.contains(x, y):
            self.obs.shop_locked = not self.obs.shop_locked
            return
        if END_PREP_BUTTON_RECT.contains(x, y):
            self.obs.phase = "combat"
            self.obs.prep_remaining_sec = 0.0
            return

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_sec: float = 0.08) -> None:
        self._cursor = (x2, y2)
        if self._consume_swallow():
            return

        # 1. Item drag onto unit
        i_slot = hit_test_item_slot(x1, y1)
        if i_slot is not None:
            it_obj = self.obs.get_item_slot(i_slot)
            if it_obj is None:
                return
            dst_tile = hit_test_board_tile(x2, y2)
            dst_bench = hit_test_bench_slot(x2, y2)
            target = (
                self.obs.get_board_unit(dst_tile)
                if dst_tile is not None
                else (self.obs.get_bench_unit(dst_bench) if dst_bench is not None else None)
            )
            if target is not None and len(target.items) < 3:
                target.items.append(it_obj.item_id)
                self.obs.items = [it for it in self.obs.items if it.slot != i_slot]
            return

        # 2. Unit drag -> Sell Zone or Move/Swap
        src_tile = hit_test_board_tile(x1, y1)
        src_bench = hit_test_bench_slot(x1, y1)
        src_u = (
            self.obs.get_board_unit(src_tile)
            if src_tile is not None
            else (self.obs.get_bench_unit(src_bench) if src_bench is not None else None)
        )
        if src_u is None:
            return

        if SELL_ZONE_RECT.contains(x2, y2):
            self._sell_unit(src_u)
            return

        dst_tile = hit_test_board_tile(x2, y2)
        dst_bench = hit_test_bench_slot(x2, y2)
        if dst_tile is not None:
            dst_u = self.obs.get_board_unit(dst_tile)
            dr, dc = tile_id_to_rc(dst_tile)
            if dst_u is None:
                if src_u.is_bench:
                    self.obs.bench.remove(src_u)
                    self.obs.board.append(src_u)
                src_u.row, src_u.col = dr, dc
            else:
                sr, sc = src_u.row, src_u.col
                if src_u.is_bench:
                    self.obs.bench.remove(src_u)
                    self.obs.board.remove(dst_u)
                    src_u.row, src_u.col = dr, dc
                    dst_u.row, dst_u.col = sr, sc
                    self.obs.board.append(src_u)
                    self.obs.bench.append(dst_u)
                else:
                    src_u.row, src_u.col = dr, dc
                    dst_u.row, dst_u.col = sr, sc
        elif dst_bench is not None:
            dst_u = self.obs.get_bench_unit(dst_bench)
            if dst_u is None:
                if not src_u.is_bench:
                    self.obs.board.remove(src_u)
                    self.obs.bench.append(src_u)
                src_u.row, src_u.col = -1, dst_bench
            else:
                sr, sc = src_u.row, src_u.col
                if not src_u.is_bench:
                    self.obs.board.remove(src_u)
                    self.obs.bench.remove(dst_u)
                    src_u.row, src_u.col = -1, dst_bench
                    dst_u.row, dst_u.col = sr, sc
                    self.obs.bench.append(src_u)
                    self.obs.board.append(dst_u)
                else:
                    src_u.col, dst_u.col = dst_bench, sc

    def press_key(self, key: str) -> None:
        if self._consume_swallow():
            return
        k = key.lower()
        if k == "d":
            self._do_refresh()
        elif k == "f":
            self._do_buy_xp()
        elif k == "e":
            cx, cy = self._cursor
            t = hit_test_board_tile(cx, cy)
            b = hit_test_bench_slot(cx, cy)
            u = self.obs.get_board_unit(t) if t is not None else (self.obs.get_bench_unit(b) if b is not None else None)
            if u is not None:
                self._sell_unit(u)
        elif k == "space":
            self.obs.viewed_seat = 0
        elif k in ("1", "2", "3", "4", "5", "6", "7"):
            self.obs.viewed_seat = int(k)
        elif k == "return":
            self.obs.phase = "combat"
            self.obs.prep_remaining_sec = 0.0

    def _do_buy_xp(self) -> None:
        if self.obs.gold >= 4:
            self.obs.gold -= 4
            if self.obs.xp_to_next <= 4:
                self.obs.level += 1
                self.obs.xp_to_next = 10
            else:
                self.obs.xp_to_next -= 4

    def _do_refresh(self) -> None:
        if self.obs.free_rerolls > 0:
            self.obs.free_rerolls -= 1
        elif self.obs.gold >= 2:
            self.obs.gold -= 2
        else:
            return
        self._roll_idx += 1
        new_shop: list[ShopSlotView] = []
        for s in range(5):
            cid = self._shop_pool[(self._roll_idx + s) % len(self._shop_pool)]
            new_shop.append(ShopSlotView(s, cid, self.registry.champ_cost.get(cid, 1), False))
        self.obs.shop = new_shop

    def _sell_unit(self, unit: BoardUnitView) -> None:
        if unit in self.obs.board:
            self.obs.board.remove(unit)
        elif unit in self.obs.bench:
            self.obs.bench.remove(unit)
        self.obs.gold += self.registry.champ_cost.get(unit.champion_id, 1) * unit.star


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestContractsAndLayout1080p(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = get_default_registry()

    def test_coordinate_helpers(self) -> None:
        self.assertEqual(rc_to_tile_id(0, 0), 0)
        self.assertEqual(rc_to_tile_id(4, 0), 28)
        self.assertEqual(rc_to_tile_id(7, 6), 55)
        self.assertEqual(tile_id_to_rc(28), (4, 0))
        self.assertEqual(blue_tile_id(0, 0), 28)
        self.assertEqual(blue_tile_id(3, 6), 55)
        self.assertEqual(tile_id_to_blue_local(28), (0, 0))
        self.assertEqual(tile_id_to_blue_local(55), (3, 6))

    def test_non_overlapping_1080p_layout_geometry(self) -> None:
        # All 56 board hex rects strictly inside 1920x1080 and mutually disjoint
        for i, r in enumerate(BOARD_HEX_RECTS):
            self.assertGreaterEqual(r.x, 0)
            self.assertGreaterEqual(r.y, 0)
            self.assertLessEqual(r.x2, SCREEN_WIDTH)
            self.assertLessEqual(r.y2, SCREEN_HEIGHT)
            for j in range(i + 1, len(BOARD_HEX_RECTS)):
                self.assertFalse(_rects_overlap(r, BOARD_HEX_RECTS[j]), f"Board overlap {i} vs {j}")

        # Board, bench, item rack, shop, buttons, and rail are pairwise disjoint
        groups = [
            ("board", list(BOARD_HEX_RECTS)),
            ("bench", list(BENCH_SLOT_RECTS)),
            ("items", list(ITEM_SLOT_RECTS)),
            ("shop", list(SHOP_CARD_RECTS)),
            ("rail", list(PLAYER_RAIL_RECTS)),
            ("buttons", [BUY_XP_BUTTON_RECT, REFRESH_BUTTON_RECT, LOCK_SHOP_BUTTON_RECT, SELL_ZONE_RECT, END_PREP_BUTTON_RECT]),
        ]
        for g_i, (n1, rects1) in enumerate(groups):
            for g_j in range(g_i + 1, len(groups)):
                n2, rects2 = groups[g_j]
                for r1 in rects1:
                    for r2 in rects2:
                        self.assertFalse(_rects_overlap(r1, r2), f"Overlap between {n1} {r1} and {n2} {r2}")

        # Modal overlay cards must NOT overlap Blue's playable half (tiles 28..55), bench, items, or rail
        for m_rect in MODAL_CHOICE_RECTS:
            for tile_id in range(28, 56):
                self.assertFalse(_rects_overlap(m_rect, BOARD_HEX_RECTS[tile_id]))
            for it_rect in ITEM_SLOT_RECTS:
                self.assertFalse(_rects_overlap(m_rect, it_rect))
            for r_rect in PLAYER_RAIL_RECTS:
                self.assertFalse(_rects_overlap(m_rect, r_rect))

    def test_s19_registry_and_checksummed_patch_codec(self) -> None:
        self.assertGreaterEqual(len(self.reg.champ_to_code), 50)
        self.assertGreaterEqual(len(self.reg.item_to_code), 50)
        self.assertGreaterEqual(len(self.reg.trait_to_code), 20)
        self.assertGreaterEqual(len(self.reg.augment_to_code), 20)

        buf = new_blank_frame_buffer()
        for code in (0, 1, 7, 42, 62, 511, 2048, 4095):
            w16 = pack_code12_with_checksum(code)
            self.assertEqual(unpack_code12_with_checksum(w16), code)
            if code > 0:
                # Single-bit flip in data or checksum must fail verification
                corrupted = w16 ^ 0x0001
                self.assertIsNone(unpack_code12_with_checksum(corrupted))
            draw_id_patch(buf, SCREEN_WIDTH, 100, 100, code, (240, 200, 80))
            self.assertEqual(decode_id_patch_from_bytes(buf, SCREEN_WIDTH, 100, 100), code)

    def test_framebuffer_pixel_and_crop_helpers(self) -> None:
        buf = bytearray(10 * 8 * 3)
        idx = (3 * 10 + 4) * 3
        buf[idx : idx + 3] = bytes((12, 34, 56))
        fb = FrameBuffer(width=10, height=8, rgb_bytes=buf, timestamp_monotonic=1.0, frame_seq=1)
        self.assertEqual(fb.get_pixel(4, 3), (12, 34, 56))
        crop = fb.crop_rgb(Rect(4, 3, 2, 2))
        self.assertEqual(len(crop), 2 * 2 * 3)
        self.assertEqual(tuple(crop[:3]), (12, 34, 56))


class TestAnchoredVisionParser(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = get_default_registry()
        self.parser = AnchoredVisionParser(self.reg)
        self.champs = sorted(self.reg.champ_to_code.keys())
        self.items = sorted(self.reg.item_to_code.keys())
        self.traits = sorted(self.reg.trait_to_code.keys())
        self.augs = sorted(self.reg.augment_to_code.keys())

    def _build_rich_prep_obs(self) -> PlayerViewObservation:
        return PlayerViewObservation(
            phase="prep",
            stage_round="4-2",
            stage=4,
            round_num=2,
            prep_remaining_sec=21.5,
            gold=54,
            level=8,
            xp_to_next=24,
            streak=-4,
            hp=68,
            free_rerolls=2,
            shop_locked=True,
            shop=[
                ShopSlotView(0, self.champs[0], self.reg.champ_cost[self.champs[0]], False),
                ShopSlotView(1, None, 0, True),
                ShopSlotView(2, self.champs[5], self.reg.champ_cost[self.champs[5]], False),
                ShopSlotView(3, self.champs[12], self.reg.champ_cost[self.champs[12]], False),
                ShopSlotView(4, self.champs[25], self.reg.champ_cost[self.champs[25]], False),
            ],
            board=[
                BoardUnitView(
                    unit_id=i,
                    champion_id=self.champs[i],
                    star=(i % 3) + 1,
                    row=4 + (i // 7),
                    col=i % 7,
                    items=[self.items[i % 10], self.items[(i + 3) % 10]] if i < 4 else [],
                    hp_ratio=round((i + 1) / 8.0, 2),
                    mana_ratio=round(i / 8.0, 2),
                    team="Blue",
                    casting=(i == 1),
                    alive=True,
                    permanent_stacks=i * 7,
                )
                for i in range(8)
            ],
            bench=[
                BoardUnitView(
                    unit_id=20 + b,
                    champion_id=self.champs[10 + b],
                    star=1,
                    row=-1,
                    col=b,
                    items=[self.items[b]] if b == 0 else [],
                    hp_ratio=1.0,
                    mana_ratio=0.0,
                    team="Blue",
                )
                for b in range(5)
            ],
            items=[
                ItemSlotView(0, self.items[0]),
                ItemSlotView(4, self.items[1]),
                ItemSlotView(14, "TFT_Item_MagneticRemover", is_consumable=True),
            ],
            modal_choices=[
                ModalChoiceView(0, "augment", self.augs[0]),
                ModalChoiceView(1, "anvil", self.items[2]),
                ModalChoiceView(2, "encounter", "TFT19_Encounter_GoldOpener"),
            ],
            opponents=[
                OpponentScoutView(
                    seat_idx=s,
                    hp=100 - s * 12,
                    alive=(s != 7),
                    level=min(9, 4 + s),
                    gold_tier=min(5, s),
                    augments=[self.augs[s % len(self.augs)]],
                    active_traits={},
                    units=[],
                    is_candidate_opponent=(s in (1, 3, 5)),
                )
                for s in range(1, 8)
            ],
            loot_orbs=[
                LootOrbView(0, "gray", *LOOT_ORB_ANCHORS[0]),
                LootOrbView(2, "blue", *LOOT_ORB_ANCHORS[2]),
                LootOrbView(5, "gold", *LOOT_ORB_ANCHORS[5]),
                LootOrbView(7, "prismatic", *LOOT_ORB_ANCHORS[7]),
            ],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=(1 << 1) | (1 << 3) | (1 << 5),
            active_traits={self.traits[0]: 4, self.traits[1]: 2, self.traits[2]: 3},
            placement_if_done=None,
            frame_seq=99,
            timestamp_monotonic=123.45,
            viewed_seat=0,
            augments=[self.augs[0], self.augs[1]],
        )

    def test_full_prep_round_trip_and_latency_under_15ms(self) -> None:
        obs = self._build_rich_prep_obs()
        fb = render_observation_frame(obs, self.reg)
        parsed = self.parser.parse(fb)

        self.assertFalse(parsed.occluded)
        self.assertEqual(parsed.phase, "prep")
        self.assertEqual(parsed.stage_round, "4-2")
        self.assertEqual((parsed.stage, parsed.round_num), (4, 2))
        self.assertAlmostEqual(parsed.prep_remaining_sec, 21.5, places=1)
        self.assertEqual(parsed.gold, 54)
        self.assertEqual(parsed.level, 8)
        self.assertEqual(parsed.xp_to_next, 24)
        self.assertEqual(parsed.streak, -4)
        self.assertEqual(parsed.hp, 68)
        self.assertEqual(parsed.free_rerolls, 2)
        self.assertTrue(parsed.shop_locked)
        self.assertEqual(parsed.viewed_seat, 0)
        self.assertEqual(parsed.candidate_opponents_mask, obs.candidate_opponents_mask)
        self.assertEqual(parsed.active_traits, obs.active_traits)
        self.assertEqual(parsed.augments, obs.augments)
        self.assertIsNone(parsed.placement_if_done)

        # Shop slots
        self.assertEqual(len(parsed.shop), 5)
        for exp, got in zip(obs.shop, parsed.shop):
            self.assertEqual((got.slot, got.champion_id, got.cost, got.purchased), (exp.slot, exp.champion_id, exp.cost, exp.purchased))

        # Board & Bench units
        self.assertEqual(len(parsed.board), 8)
        for exp, got in zip(obs.board, parsed.board):
            self.assertEqual((got.unit_id, got.champion_id, got.star, got.row, got.col), (exp.unit_id, exp.champion_id, exp.star, exp.row, exp.col))
            self.assertEqual(got.items, exp.items)
            self.assertEqual(got.casting, exp.casting)
            self.assertEqual(got.permanent_stacks, exp.permanent_stacks)
            self.assertAlmostEqual(got.hp_ratio, exp.hp_ratio, delta=0.02)
            self.assertAlmostEqual(got.mana_ratio, exp.mana_ratio, delta=0.02)

        self.assertEqual(len(parsed.bench), 5)
        self.assertEqual(len(parsed.items), 3)
        self.assertTrue(parsed.get_item_slot(14).is_consumable)  # type: ignore[union-attr]

        # Modals & Loot orbs & Opponents
        self.assertEqual([(m.index, m.kind, m.choice_id) for m in parsed.modal_choices], [(m.index, m.kind, m.choice_id) for m in obs.modal_choices])
        self.assertEqual([(o.orb_idx, o.tier, o.x, o.y) for o in parsed.loot_orbs], [(o.orb_idx, o.tier, o.x, o.y) for o in obs.loot_orbs])
        self.assertEqual(len(parsed.opponents), 7)
        for exp_o, got_o in zip(obs.opponents, parsed.opponents):
            self.assertEqual((got_o.seat_idx, got_o.hp, got_o.alive, got_o.level, got_o.gold_tier, got_o.is_candidate_opponent), (exp_o.seat_idx, exp_o.hp, exp_o.alive, exp_o.level, exp_o.gold_tier, exp_o.is_candidate_opponent))
            self.assertEqual(got_o.augments, exp_o.augments)

        # Strict <15ms pure-Python benchmark
        stats = benchmark_vision_parser(self.parser, [fb] * 25)
        self.assertLess(stats["mean_ms"], 15.0, f"Vision parse too slow: {stats}")
        self.assertLess(stats["p95_ms"], 15.0, f"Vision parse p95 too slow: {stats}")

    def test_combat_frame_and_gameover_and_occlusion_parsing(self) -> None:
        combat_units = [
            BoardUnitView(0, self.champs[0], 2, 4, 2, [self.items[0]], 0.65, 1.0, "Blue", casting=True, alive=True),
            BoardUnitView(1, self.champs[3], 2, 2, 3, [self.items[1]], 0.40, 0.25, "Red", casting=False, alive=True),
        ]
        combat_obs = CombatFrameObservation(
            time_sec=11.4,
            active=True,
            winner=None,
            units=combat_units,
            stage_round="3-5",
            blue_remaining_hp=1170.0,
            red_remaining_hp=640.0,
        )
        base_obs = self._build_rich_prep_obs()
        base_obs.phase = "combat"
        base_obs.stage_round = "3-5"
        base_obs.modal_choices = []
        fb = render_observation_frame(base_obs, self.reg, combat_obs=combat_obs)
        parsed_c = self.parser.parse_combat_frame(fb)

        self.assertFalse(parsed_c.occluded)
        self.assertTrue(parsed_c.active)
        self.assertIsNone(parsed_c.winner)
        self.assertAlmostEqual(parsed_c.time_sec, 11.4, places=1)
        self.assertEqual(parsed_c.blue_remaining_hp, 1170.0)
        self.assertEqual(parsed_c.red_remaining_hp, 640.0)
        self.assertEqual(len(parsed_c.units), 2)
        blue_u = next(u for u in parsed_c.units if u.team == "Blue")
        red_u = next(u for u in parsed_c.units if u.team == "Red")
        self.assertTrue(blue_u.casting)
        self.assertFalse(red_u.casting)
        self.assertEqual((red_u.row, red_u.col), (2, 3))

        # Winner & Gameover check
        combat_obs.active = False
        combat_obs.winner = "Blue"
        base_obs.phase = "gameover"
        base_obs.placement_if_done = 1
        fb_end = render_observation_frame(base_obs, self.reg, combat_obs=combat_obs)
        self.assertEqual(self.parser.parse_combat_frame(fb_end).winner, "Blue")
        parsed_end = self.parser.parse(fb_end)
        self.assertEqual(parsed_end.phase, "gameover")
        self.assertEqual(parsed_end.placement_if_done, 1)

        # Occlusion check
        base_obs.occluded = True
        fb_occ = render_observation_frame(base_obs, self.reg)
        self.assertTrue(self.parser.parse(fb_occ).occluded)

    def test_pluggable_icon_classifier_hook(self) -> None:
        calls: list[tuple[int, int, str]] = []
        override_champ = self.champs[-1]

        class _StubClassifier:
            def classify(self, rgb_bytes: bytes, width: int, height: int, domain: str) -> tuple[str | None, float]:
                calls.append((width, height, domain))
                if domain == "champion":
                    return (override_champ, 0.99)
                return (None, 0.0)

        obs = self._build_rich_prep_obs()
        obs.board = [BoardUnitView(0, self.champs[0], 1, 4, 0)]
        obs.bench = []
        obs.modal_choices = []
        fb = render_observation_frame(obs, self.reg)
        custom_parser = AnchoredVisionParser(self.reg, icon_classifier=_StubClassifier())
        parsed = custom_parser.parse(fb)
        self.assertEqual(len(parsed.board), 1)
        self.assertEqual(parsed.board[0].champion_id, override_champ)
        self.assertIn((16, 16, "champion"), calls)

    def test_carousel_frame_round_trip(self) -> None:
        # Include an entity right at angle 0.0 (359 -> 0 wraparound!)
        ents = [
            CarouselEntityView(
                slot_idx=i,
                champion_id=self.champs[i],
                item_id=self.items[i],
                x=CAROUSEL_CENTER_X + CAROUSEL_RING_RADIUS * math.cos(i * 2.0 * math.pi / 9.0),
                y=CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS * math.sin(i * 2.0 * math.pi / 9.0),
                angle_rad=i * 2.0 * math.pi / 9.0,
            )
            for i in range(9)
        ]
        obs = self._build_rich_prep_obs()
        obs.phase = "carousel"
        obs.modal_choices = []
        obs.carousel_entities = ents
        obs.little_legend_xy = (812.0, 684.0)
        fb = render_observation_frame(obs, self.reg)
        parsed = self.parser.parse(fb)

        self.assertEqual(parsed.phase, "carousel")
        self.assertEqual(len(parsed.carousel_entities), 9)
        self.assertIsNotNone(parsed.little_legend_xy)
        assert parsed.little_legend_xy is not None
        self.assertAlmostEqual(parsed.little_legend_xy[0], 812.0, delta=1.5)
        self.assertAlmostEqual(parsed.little_legend_xy[1], 684.0, delta=1.5)
        for exp, got in zip(ents, parsed.carousel_entities):
            self.assertEqual((got.slot_idx, got.champion_id, got.item_id), (exp.slot_idx, exp.champion_id, exp.item_id))
            self.assertAlmostEqual(got.x, exp.x, delta=2.0)
            self.assertAlmostEqual(got.y, exp.y, delta=2.0)


class TestMatchmakingAndAutoScout(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = get_default_registry()
        self.parser = AnchoredVisionParser(self.reg)
        self.champs = sorted(self.reg.champ_to_code.keys())
        self.traits = sorted(self.reg.trait_to_code.keys())
        self.augs = sorted(self.reg.augment_to_code.keys())

    def test_matchmaking_exclusion_rules_and_elimination_reset(self) -> None:
        tracker = MatchmakingTracker(self_seat=0)
        # 8 alive -> exclude last 4
        self.assertEqual(tracker.exclusion_window(8), 4)
        for opp in (1, 2, 3, 4):
            tracker.record_opponent_faced(opp)
        self.assertEqual(tracker.candidate_seats(), [5, 6, 7])
        self.assertEqual(tracker.candidate_opponents_mask(), (1 << 5) | (1 << 6) | (1 << 7))

        # Face seat 5 -> window shifts to {2,3,4,5}, so seat 1 returns!
        tracker.record_opponent_faced(5)
        self.assertEqual(tracker.candidate_seats(), [1, 6, 7])

        # Eliminate seat 7 -> 7 alive -> pool resets!
        reset = tracker.update_alive_seats([0, 1, 2, 3, 4, 5, 6])
        self.assertTrue(reset)
        self.assertEqual(tracker.pool_reset_count, 1)
        self.assertEqual(tracker.candidate_seats(), [1, 2, 3, 4, 5, 6])

        # 7 alive -> exclude last 3
        for opp in (1, 2, 3):
            tracker.record_opponent_faced(opp)
        self.assertEqual(tracker.candidate_seats(), [4, 5, 6])

        # 6 alive -> pool reset, exclude last 2
        self.assertTrue(tracker.update_alive_seats([0, 1, 2, 3, 4, 5]))
        tracker.record_opponent_faced(1)
        tracker.record_opponent_faced(2)
        self.assertEqual(tracker.candidate_seats(), [3, 4, 5])

        # 5, 4, 3 alive -> exclude last 1
        for alive_n in (5, 4, 3):
            seats = list(range(alive_n))
            tracker.update_alive_seats(seats)
            tracker.record_opponent_faced(1)
            self.assertEqual(tracker.candidate_seats(), [s for s in seats if s not in (0, 1)])

        # 2 alive -> exclude 0
        tracker.update_alive_seats([0, 1])
        tracker.record_opponent_faced(1)
        self.assertEqual(tracker.candidate_seats(), [1])
        self.assertEqual(tracker.candidate_opponents_mask(), 1 << 1)

    def test_auto_scout_macro_transition_readback_and_fault_recovery(self) -> None:
        tracker = MatchmakingTracker(self_seat=0)
        for opp in (1, 2, 3, 4):
            tracker.record_opponent_faced(opp)

        opp_boards: dict[int, tuple[list[BoardUnitView], dict[str, int], list[str]]] = {}
        opponents: list[OpponentScoutView] = []
        for s in range(1, 8):
            alive = s != 7
            if alive:
                opp_boards[s] = (
                    [BoardUnitView(s, self.champs[s], 2, 4, s % 7, [], 1.0, 0.0, "Blue")],
                    {self.traits[s % len(self.traits)]: 3},
                    [self.augs[s % len(self.augs)]],
                )
            opponents.append(
                OpponentScoutView(s, 90 - s * 10 if alive else 0, alive, 5 + (s % 3), s % 5, [self.augs[s % len(self.augs)]])
            )

        base_obs = PlayerViewObservation(
            phase="prep",
            stage_round="3-2",
            stage=3,
            round_num=2,
            prep_remaining_sec=10.5,
            gold=30,
            level=6,
            xp_to_next=12,
            streak=1,
            hp=84,
            free_rerolls=0,
            shop_locked=False,
            shop=[ShopSlotView(i, None, 0, True) for i in range(5)],
            board=[BoardUnitView(0, self.champs[0], 2, 4, 3)],
            bench=[],
            items=[],
            modal_choices=[],
            opponents=opponents,
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits={self.traits[0]: 2},
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=1.0,
            viewed_seat=0,
            augments=[self.augs[0]],
        )

        # Inject 2 swallowed seat clicks + 2 transient occlusion frames during scouting!
        client = _PixelMockClient(
            self.reg,
            base_obs,
            opponent_boards=opp_boards,
            swallow_schedule=[True, False, False, True, False],
            occlusion_schedule=[False, True, False, False, True, False],
        )
        macro = AutoScoutMacro(
            capture=client,
            input_backend=client,
            parser=self.parser,
            tracker=tracker,
            mode="click",
            budget_sec=1.5,
            poll_interval_sec=0.0,
            max_retries_per_seat=2,
        )
        res = macro.run()
        self.assertTrue(res.returned_home)
        self.assertTrue(res.within_budget)
        self.assertEqual(res.opponents_scouted, 6)  # seat 7 is eliminated
        self.assertGreaterEqual(res.retries, 1)
        self.assertEqual(res.errors, [])
        for s in range(1, 7):
            self.assertEqual(len(res.opponents[s].units), 1)
            self.assertEqual(res.opponents[s].units[0].champion_id, self.champs[s])
            self.assertEqual(res.opponents[s].active_traits, {self.traits[s % len(self.traits)]: 3})

        # Verify hotkey mode as well
        client2 = _PixelMockClient(self.reg, base_obs, opponent_boards=opp_boards)
        macro_hk = AutoScoutMacro(client2, client2, self.parser, tracker=tracker, mode="hotkey")
        res2 = macro_hk.run()
        self.assertTrue(res2.returned_home)
        self.assertEqual(res2.opponents_scouted, 6)


class TestInputFsmAndSendInput(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = get_default_registry()
        self.parser = AnchoredVisionParser(self.reg)
        self.champs = sorted(self.reg.champ_to_code.keys())
        self.items = sorted(self.reg.item_to_code.keys())
        self.augs = sorted(self.reg.augment_to_code.keys())

    def test_win32_sendinput_struct_size_and_dry_run(self) -> None:
        if sys.platform == "win32" and sys.maxsize > 2**32:
            self.assertEqual(ctypes.sizeof(INPUT), 40)
        drv = Win32SendInputBackend(dry_run=True)
        drv.move(100, 200)
        drv.click(300, 400, "right")
        drv.drag(100, 100, 500, 500, duration_sec=0.01)
        drv.press_key("d")
        self.assertEqual(len(drv.recorded_events), 4)
        self.assertEqual(drv.recorded_events[1], ("click", 300, 400, "right"))
        self.assertEqual(drv.recorded_events[3], ("press_key", "d"))

    def test_prep_budget_tracker_windows(self) -> None:
        tr = PrepBudgetTracker(total_prep_sec=30.0)
        self.assertEqual(tr.window_at_elapsed(0.5), "orbs_and_modals")
        self.assertEqual(tr.window_at_elapsed(10.0), "macro")
        self.assertEqual(tr.window_at_elapsed(20.0), "scout")
        self.assertEqual(tr.window_at_elapsed(21.1), "search")
        self.assertEqual(tr.window_at_elapsed(24.0), "positioning")
        self.assertEqual(tr.window_at_elapsed(28.0), "buffer")
        self.assertEqual(tr.window_from_remaining(29.0), "orbs_and_modals")
        self.assertEqual(tr.window_from_remaining(2.0), "buffer")

    def test_closed_loop_fsm_all_10_actions_and_fault_recovery(self) -> None:
        c0 = self.champs[0]
        c1 = self.champs[1]
        base_obs = PlayerViewObservation(
            phase="prep",
            stage_round="2-1",
            stage=2,
            round_num=1,
            prep_remaining_sec=28.0,
            gold=30,
            level=3,
            xp_to_next=6,
            streak=0,
            hp=100,
            free_rerolls=1,
            shop_locked=False,
            shop=[
                ShopSlotView(0, c0, self.reg.champ_cost[c0], False),
                ShopSlotView(1, c1, self.reg.champ_cost[c1], False),
                ShopSlotView(2, c0, self.reg.champ_cost[c0], False),
                ShopSlotView(3, c1, self.reg.champ_cost[c1], False),
                ShopSlotView(4, c0, self.reg.champ_cost[c0], False),
            ],
            board=[
                BoardUnitView(1, c0, 1, 4, 0, [], 1.0, 0.0, "Blue"),
                BoardUnitView(2, c1, 1, 4, 1, [], 1.0, 0.0, "Blue"),
            ],
            bench=[
                BoardUnitView(3, c0, 1, -1, 0, [], 1.0, 0.0, "Blue"),
            ],
            items=[
                ItemSlotView(0, self.items[0]),
            ],
            modal_choices=[
                ModalChoiceView(0, "augment", self.augs[0]),
                ModalChoiceView(1, "augment", self.augs[1]),
            ],
            opponents=[OpponentScoutView(s, 100, True, 3, 0) for s in range(1, 8)],
            loot_orbs=[LootOrbView(0, "gold", *LOOT_ORB_ANCHORS[0])],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits={},
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=1.0,
            viewed_seat=0,
            augments=[],
        )

        # Inject swallowed clicks (up to 2 consecutive!) AND transient occlusion frames!
        client = _PixelMockClient(
            self.reg,
            base_obs,
            swallow_schedule=[
                True, False,        # Action 1 (PickModal): 1 swallowed -> recovered on retry 1
                False,              # Action 2 (CollectLootOrb)
                True, True, False,  # Action 3 (BuyShop 0 -> triggers 2* auto-combine!): 2 swallowed -> recovered on retry 2
                False,              # Action 4 (RefreshShop)
                True, False,        # Action 5 (BuyXp): 1 swallowed -> recovered
                False,              # Action 6 (ToggleShopLock)
                True, False,        # Action 7 (MoveOrSwap empty hex)
                False,              # Action 8 (MoveOrSwap swap two units)
                False,              # Action 9 (ApplyItem)
                False,              # Action 10 (SellSlot)
                False,              # Action 11 (EndPrepPhase)
            ],
            occlusion_schedule=[
                False, True, False,  # Occlusion on readback after modal pick
                False, False, True, False,
            ],
        )

        fsm = ClosedLoopGuiFsm(
            capture=client,
            input_backend=client,
            parser=self.parser,
            readback_window_sec=0.0,
            poll_interval_sec=0.0,
            retry_backoff_sec=0.0,
            max_retries=2,
            drag_duration_sec=0.0,
            use_hotkeys=True,
        )

        actions = [
            PickModalChoiceAction(0),
            CollectLootOrbAction(0, *LOOT_ORB_ANCHORS[0]),
            BuyShopAction(0),  # Auto-combines unit 1 + bench unit 3 + shop unit -> 2-star!
            RefreshShopAction(),
            BuyXpAction(),
            ToggleShopLockAction(),
            MoveOrSwapUnitAction("board", blue_tile_id(0, 0), "board", blue_tile_id(1, 2)),
            MoveOrSwapUnitAction("board", blue_tile_id(1, 2), "board", blue_tile_id(0, 1)),
            ApplyItemOrConsumableAction(0, "board", blue_tile_id(0, 1)),
            SellSlotAction("board", blue_tile_id(1, 2)),
            EndPrepPhaseAction(),
        ]

        for act in actions:
            res = fsm.execute(act)
            self.assertTrue(res.success, f"Action failed: {act} -> {res}")
            self.assertTrue(res.readback_verified)

        self.assertEqual(fsm.actions_attempted, len(actions))
        self.assertEqual(fsm.actions_verified, len(actions))
        self.assertGreaterEqual(fsm.retries_recovered, 4)
        self.assertGreaterEqual(fsm.occlusion_frames_skipped, 2)
        self.assertEqual(fsm.desync_count, 0)

    def test_closed_loop_fsm_mouse_only_mode_and_unrecoverable_resync(self) -> None:
        c0 = self.champs[0]
        obs = PlayerViewObservation(
            phase="prep", stage_round="2-2", stage=2, round_num=2, prep_remaining_sec=25.0,
            gold=20, level=4, xp_to_next=10, streak=0, hp=100, free_rerolls=0, shop_locked=False,
            shop=[ShopSlotView(i, c0, 1, False) for i in range(5)],
            board=[BoardUnitView(1, c0, 1, 4, 0)], bench=[], items=[], modal_choices=[],
            opponents=[OpponentScoutView(s, 100, True, 4, 0) for s in range(1, 8)],
            loot_orbs=[], carousel_entities=[], little_legend_xy=None, candidate_opponents_mask=0,
            active_traits={}, placement_if_done=None, frame_seq=1, timestamp_monotonic=1.0,
        )
        client = _PixelMockClient(self.reg, obs)
        fsm = ClosedLoopGuiFsm(
            client, client, self.parser,
            readback_window_sec=0.0, poll_interval_sec=0.0, retry_backoff_sec=0.0,
            max_retries=2, drag_duration_sec=0.0, use_hotkeys=False,
        )
        for act in (RefreshShopAction(), BuyXpAction(), SellSlotAction("board", blue_tile_id(0, 0))):
            res = fsm.execute(act)
            self.assertTrue(res.success, f"Mouse-only action failed: {act} -> {res}")

        # Permanently swallowed action -> fails after 3 attempts, refreshes cleanly (desync_count stays 0)
        client_stuck = _PixelMockClient(self.reg, obs, swallow_schedule=[True, True, True, True])
        fsm_stuck = ClosedLoopGuiFsm(
            client_stuck, client_stuck, self.parser,
            readback_window_sec=0.0, poll_interval_sec=0.0, retry_backoff_sec=0.0, max_retries=2,
        )
        fail_res = fsm_stuck.execute(BuyXpAction())
        self.assertFalse(fail_res.success)
        self.assertFalse(fail_res.readback_verified)
        self.assertEqual(fail_res.attempts, 3)
        self.assertEqual(fsm_stuck.actions_failed_after_retries, 1)
        self.assertEqual(fsm_stuck.desync_count, 0)
        self.assertIsNotNone(fsm_stuck.last_observation)
        assert fsm_stuck.last_observation is not None
        self.assertFalse(fsm_stuck.last_observation.occluded)


class TestCarouselReflexController(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = get_default_registry()
        self.parser = AnchoredVisionParser(self.reg)
        self.champs = sorted(self.reg.champ_to_code.keys())

    def test_angular_velocity_lead_intercept_and_under_50ms_snipe_retarget(self) -> None:
        clicks: list[tuple[int, int, str]] = []

        class _RecorderInput:
            def move(self, x: int, y: int) -> None:
                pass

            def click(self, x: int, y: int, button: str = "left") -> None:
                clicks.append((x, y, button))

            def drag(self, x1: int, y1: int, x2: int, y2: int, duration_sec: float = 0.08) -> None:
                pass

            def press_key(self, key: str) -> None:
                pass

        inp = _RecorderInput()
        ctrl = CarouselReflexController(
            input_backend=inp,
            registry=self.reg,
            little_legend_speed_px_per_sec=300.0,
        )

        # True carousel rotation rate omega = +0.8 rad/s
        true_omega = 0.80
        items_on_ring = [
            ("TFT_Item_Spatula", self.champs[0]),          # slot 0: highest priority!
            ("TFT_Item_BFSword", self.champs[1]),          # slot 1: second highest
            ("TFT_Item_ChainVest", self.champs[2]),        # slot 2: lower
            ("TFT_Item_NegatronCloak", self.champs[3]),    # slot 3: lowest
        ]

        def make_frame(t_sec: float, active_slots: set[int], ll_xy: tuple[float, float]) -> PlayerViewObservation:
            ents = []
            for idx, (iid, cid) in enumerate(items_on_ring):
                if idx not in active_slots:
                    continue
                ang = (idx * math.pi / 2.0) + true_omega * t_sec
                ex = CAROUSEL_CENTER_X + CAROUSEL_RING_RADIUS * math.cos(ang)
                ey = CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS * math.sin(ang)
                ents.append(CarouselEntityView(idx, cid, iid, ex, ey, ang, True))
            obs = PlayerViewObservation(
                phase="carousel", stage_round="2-4", stage=2, round_num=4, prep_remaining_sec=0.0,
                gold=10, level=4, xp_to_next=6, streak=0, hp=90, free_rerolls=0, shop_locked=False,
                shop=[], board=[], bench=[], items=[], modal_choices=[], opponents=[], loot_orbs=[],
                carousel_entities=ents, little_legend_xy=ll_xy, candidate_opponents_mask=0,
                active_traits={}, placement_if_done=None, frame_seq=int(t_sec * 20),
                timestamp_monotonic=t_sec,
            )
            # Round-trip through actual 1080p RGB pixels!
            fb = render_observation_frame(obs, self.reg)
            return self.parser.parse(fb)

        # Step 1 & 2 & 3 -> estimate omega and lead intercept slot 0
        obs1 = make_frame(10.00, {0, 1, 2, 3}, (950.0, 720.0))
        d1 = ctrl.step(obs1)
        self.assertEqual(d1.target_slot, 0)

        obs2 = make_frame(10.20, {0, 1, 2, 3}, (950.0, 660.0))
        d2 = ctrl.step(obs2)
        self.assertEqual(d2.target_slot, 0)
        self.assertAlmostEqual(d2.estimated_omega_rad_s, true_omega, delta=0.08)
        self.assertGreater(d2.lead_time_sec, 0.1)
        assert d2.intercept_xy is not None
        # Verify intercept angle leads current entity 0 angle in +omega direction
        ent0 = next(e for e in obs2.carousel_entities if e.slot_idx == 0)
        lead_ang = math.atan2(d2.intercept_xy[1] - CAROUSEL_CENTER_Y, d2.intercept_xy[0] - CAROUSEL_CENTER_X)
        ang_ahead = math.atan2(math.sin(lead_ang - ent0.angle_rad), math.cos(lead_ang - ent0.angle_rad))
        self.assertGreater(ang_ahead, 0.05)

        # Step 4 -> Slot 0 gets SNIPED! Controller must switch to Slot 1 in <50ms!
        obs3 = make_frame(10.40, {1, 2, 3}, (950.0, 600.0))
        d3 = ctrl.step(obs3)
        self.assertTrue(d3.retargeted)
        self.assertEqual(d3.sniped_slot, 0)
        self.assertEqual(d3.target_slot, 1)
        self.assertIsNotNone(d3.retarget_latency_ms)
        assert d3.retarget_latency_ms is not None
        self.assertLess(d3.retarget_latency_ms, 50.0)
        self.assertEqual(clicks[-1][2], "right")

    def test_carousel_lead_intercept_physics_across_pi_wraparound(self) -> None:
        target_xy: list[tuple[int, int]] = []

        class _MoveInput:
            def move(self, x: int, y: int) -> None:
                pass

            def click(self, x: int, y: int, button: str = "left") -> None:
                if button == "right":
                    target_xy.append((x, y))

            def drag(self, x1: int, y1: int, x2: int, y2: int, duration_sec: float = 0.08) -> None:
                pass

            def press_key(self, key: str) -> None:
                pass

        speed = 280.0
        omega = 0.75
        ctrl = CarouselReflexController(_MoveInput(), registry=self.reg, little_legend_speed_px_per_sec=speed)

        # Start target near +pi so rotation crosses +pi -> -pi wraparound
        theta = math.pi - 0.15
        ll_x, ll_y = 950.0, 720.0
        dt = 0.05
        t = 0.0
        caught = False
        for step_i in range(60):
            ex = CAROUSEL_CENTER_X + CAROUSEL_RING_RADIUS * math.cos(theta)
            ey = CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS * math.sin(theta)
            if math.hypot(ll_x - ex, ll_y - ey) <= 22.0:
                caught = True
                break
            obs = PlayerViewObservation(
                phase="carousel", stage_round="1-1", stage=1, round_num=1, prep_remaining_sec=0.0,
                gold=0, level=1, xp_to_next=2, streak=0, hp=100, free_rerolls=0, shop_locked=False,
                shop=[], board=[], bench=[], items=[], modal_choices=[], opponents=[], loot_orbs=[],
                carousel_entities=[CarouselEntityView(0, self.champs[0], "TFT_Item_Spatula", ex, ey, theta, True)],
                little_legend_xy=(ll_x, ll_y), candidate_opponents_mask=0, active_traits={},
                placement_if_done=None, frame_seq=step_i + 1, timestamp_monotonic=t,
            )
            dec = ctrl.step(obs)
            assert dec.intercept_xy is not None
            dx = dec.intercept_xy[0] - ll_x
            dy = dec.intercept_xy[1] - ll_y
            dist = math.hypot(dx, dy)
            step_move = min(dist, speed * dt)
            if dist > 1e-6:
                ll_x += (dx / dist) * step_move
                ll_y += (dy / dist) * step_move
            theta = math.atan2(math.sin(theta + omega * dt), math.cos(theta + omega * dt))
            t += dt

        self.assertTrue(caught, "Little Legend failed to intercept rotating carousel target")
        self.assertAlmostEqual(ctrl.estimated_omega_rad_per_sec, omega, delta=0.05)


class TestCaptureBackends(unittest.TestCase):
    def test_callback_capture_and_latency_benchmark(self) -> None:
        buf = new_blank_frame_buffer()
        seq = 0

        def make_fb() -> FrameBuffer:
            nonlocal seq
            seq += 1
            return FrameBuffer(SCREEN_WIDTH, SCREEN_HEIGHT, buf, time.monotonic(), seq)

        src = CallbackFrameSource(make_fb, name="virtual_1080p")
        stats = measure_capture_latency(src, frames=30)
        self.assertEqual(stats.backend_name, "virtual_1080p")
        self.assertEqual(stats.frames, 30)
        self.assertEqual((stats.width, stats.height), (SCREEN_WIDTH, SCREEN_HEIGHT))
        self.assertLess(stats.mean_ms, 5.0)
        src.close()
        with self.assertRaises(RuntimeError):
            src.capture()

    def test_windows_dxgi_creation_and_graceful_fallback(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows-only capture test")
        cap = DxgiScreenCapture(allow_gdi_fallback=True)
        try:
            self.assertIn(cap.backend_name, ("dxgi_desktop_duplication", "dxgi_fallback_gdi"))
            try:
                fb = cap.capture()
                self.assertGreater(fb.width, 0)
                self.assertGreater(fb.height, 0)
                self.assertEqual(len(fb.rgb_bytes), fb.width * fb.height * 3)
            except OSError as exc:
                # Locked workstation / non-interactive desktop cleanly raises OSError (winerr=6 / E_ACCESSDENIED)
                self.assertIn("BitBlt", str(exc))
        finally:
            cap.close()
            cap.close()  # idempotent close

        gdi = GdiBitBltCapture()
        try:
            self.assertEqual(gdi.backend_name, "gdi_bitblt")
        finally:
            gdi.close()
            gdi.close()


if __name__ == "__main__":
    unittest.main()
