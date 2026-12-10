"""Canonical 1920x1080 UI layout geometry, S19 ID registry, and fast pixel codec.

Both the 1080p pixel-rendering virtual client (`VirtualTftClient`) and the pure-pixel
vision parser (`AnchoredVisionParser`) build against this single source of truth so all
coordinates, micro-icon patches, 5x7 bitmap glyphs, HP/mana gauges, and carousel/orb
visual signatures stay 100% physically grounded in actual 1920x1080 RGB24 pixels.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import (
    BENCH_SLOTS,
    BOARD_COLS,
    BOARD_ROWS,
    BOARD_TILES,
    ITEM_SLOTS,
    MODAL_SLOTS,
    NUM_SEATS,
    SHOP_SLOTS,
    BoardUnitView,
    CarouselEntityView,
    CombatFrameObservation,
    FrameBuffer,
    LootOrbView,
    ModalChoiceView,
    ModalKind,
    OrbTier,
    PlayerViewObservation,
    Rect,
    ShopSlotView,
    SlotKind,
    tile_id_to_rc,
)

# ---------------------------------------------------------------------------
# Screen Constants & Calibration Anchors
# ---------------------------------------------------------------------------

SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "s19_19.1b"

# Palette constants
BG_RGB = (14, 18, 26)
PANEL_BG_RGB = (22, 28, 38)
PANEL_BORDER_RGB = (58, 68, 84)
TEXT_WHITE_RGB = (242, 246, 252)
TEXT_GOLD_RGB = (250, 212, 74)
TEXT_CYAN_RGB = (108, 232, 255)
TEXT_RED_RGB = (255, 110, 102)
TEXT_GREEN_RGB = (108, 242, 138)

PATCH_DARK_RGB = (20, 24, 32)
PATCH_CHAMP_RGB = (246, 198, 72)
PATCH_ITEM_RGB = (78, 224, 242)
PATCH_AUGMENT_RGB = (212, 132, 255)
PATCH_TRAIT_RGB = (242, 174, 92)
PATCH_META_RGB = (140, 236, 168)
PATCH_STACKS_RGB = (255, 162, 92)

TEAM_BLUE_BORDER_RGB = (55, 145, 240)
TEAM_RED_BORDER_RGB = (232, 74, 74)
CASTING_HALO_RGB = (255, 228, 36)

HP_TRACK_RGB = (30, 20, 24)
HP_BLUE_FILL_RGB = (56, 226, 94)
HP_RED_FILL_RGB = (242, 70, 62)
MANA_TRACK_RGB = (18, 22, 36)
MANA_FILL_RGB = (54, 196, 255)

STAR_ON_RGB = (252, 212, 54)
STAR_OFF_RGB = (36, 40, 50)

PHASE_BG_COLORS: dict[str, tuple[int, int, int]] = {
    "prep": (28, 74, 148),
    "combat": (156, 36, 36),
    "carousel": (104, 46, 156),
    "gameover": (132, 96, 24),
}

COST_BORDER_COLORS: dict[int, tuple[int, int, int]] = {
    1: (132, 140, 152),
    2: (56, 190, 96),
    3: (64, 152, 242),
    4: (184, 76, 232),
    5: (246, 192, 48),
}

ORB_TIER_COLORS: dict[OrbTier, tuple[int, int, int]] = {
    "gray": (188, 198, 212),
    "blue": (56, 172, 255),
    "gold": (255, 204, 42),
    "prismatic": (236, 92, 248),
}
ORB_CORE_RGB = (255, 255, 254)

CAROUSEL_BEACON_RGB = (252, 240, 48)
LITTLE_LEGEND_RGB = (48, 255, 112)
LITTLE_LEGEND_OUTLINE_RGB = (16, 52, 26)

SHOP_LOCKED_RGB = (245, 190, 40)
SHOP_UNLOCKED_RGB = (38, 46, 58)
CANDIDATE_ON_RGB = (255, 88, 40)
CANDIDATE_OFF_RGB = (30, 36, 46)
VIEWED_BORDER_RGB = (40, 236, 255)
ALIVE_ON_RGB = (54, 218, 92)
ALIVE_OFF_RGB = (48, 50, 58)
GOLD_PIP_ON_RGB = (250, 202, 46)
GOLD_PIP_OFF_RGB = (34, 38, 48)
MODAL_BANNER_RGB = (42, 162, 222)
MODAL_ACTIVE_BAR_RGB = (52, 224, 244)
MODAL_INACTIVE_BAR_RGB = (22, 26, 34)

# Four corner HUD calibration anchors (covered/corrupted during occlusion flashes)
HUD_ANCHOR_SPECS: tuple[tuple[Rect, tuple[int, int, int]], ...] = (
    (Rect(4, 4, 8, 8), (32, 184, 212)),
    (Rect(1908, 4, 8, 8), (212, 168, 32)),
    (Rect(4, 1068, 8, 8), (212, 168, 32)),
    (Rect(1908, 1068, 8, 8), (32, 184, 212)),
)

# ---------------------------------------------------------------------------
# Top HUD Bar ROIs (y = 0..76)
# ---------------------------------------------------------------------------

TOP_BAR_RECT = Rect(0, 0, SCREEN_WIDTH, 76)
PHASE_BANNER_RECT = Rect(24, 10, 150, 28)
STAGE_ROUND_RECT = Rect(188, 10, 120, 28)
TIMER_RECT = Rect(322, 10, 120, 28)
GOLD_RECT = Rect(456, 10, 100, 28)
LEVEL_RECT = Rect(570, 10, 80, 28)
XP_TO_NEXT_RECT = Rect(664, 10, 90, 28)
STREAK_RECT = Rect(768, 10, 90, 28)
PLAYER_HP_RECT = Rect(872, 10, 100, 28)
FREE_REROLLS_RECT = Rect(986, 10, 70, 28)
VIEWED_SEAT_RECT = Rect(1070, 10, 90, 28)
SHOP_LOCK_INDICATOR_RECT = Rect(1174, 10, 52, 28)
PLACEMENT_BANNER_RECT = Rect(1240, 10, 120, 28)
COMBAT_STATUS_RECT = Rect(1374, 10, 220, 28)
COMBAT_HP_SUMMARY_RECT = Rect(1606, 10, 280, 28)

CANDIDATE_MASK_RECT = Rect(24, 44, 192, 22)
CANDIDATE_BIT_RECTS: tuple[Rect, ...] = tuple(
    Rect(24 + seat * 24, 46, 18, 18) for seat in range(NUM_SEATS)
)
END_PREP_BUTTON_RECT = Rect(1740, 44, 146, 26)

# ---------------------------------------------------------------------------
# Left Sidebar: Traits (12 rows) & Augments (3 slots) & Scout Header
# ---------------------------------------------------------------------------

MAX_TRAIT_ROWS = 12
TRAIT_ROW_RECTS: tuple[Rect, ...] = tuple(
    Rect(20, 90 + i * 38, 240, 32) for i in range(MAX_TRAIT_ROWS)
)
OWN_AUGMENT_RECTS: tuple[Rect, ...] = tuple(
    Rect(20, 560 + i * 44, 240, 36) for i in range(3)
)
SCOUT_HEADER_RECT = Rect(20, 704, 240, 36)

# ---------------------------------------------------------------------------
# 15 Item Inventory Slots (3 cols x 5 rows, left of hex board)
# ---------------------------------------------------------------------------

ITEM_SLOT_RECTS: tuple[Rect, ...] = tuple(
    Rect(296 + (i % 3) * 64, 140 + (i // 3) * 68, 56, 56) for i in range(ITEM_SLOTS)
)

# ---------------------------------------------------------------------------
# 8x7 Global Odd-R Hex Board (rows 0..3 Red top, rows 4..7 Blue bottom)
# ---------------------------------------------------------------------------

UNIT_CELL_W = 96
UNIT_CELL_H = 70
HEX_COL_STEP = 112
HEX_ROW_STEP = 76
BOARD_ORIGIN_X = 560  # pixel center X of (row=0, col=0)
BOARD_ORIGIN_Y = 126  # pixel center Y of (row=0, col=0)


def hex_center(row: int, col: int) -> tuple[int, int]:
    """Pixel center `(cx, cy)` of global hex `(row 0..7, col 0..6)` in 1920x1080."""
    cx = BOARD_ORIGIN_X + col * HEX_COL_STEP + ((HEX_COL_STEP // 2) if (row & 1) else 0)
    cy = BOARD_ORIGIN_Y + row * HEX_ROW_STEP
    return (cx, cy)


def hex_rect(row: int, col: int) -> Rect:
    """Bounding `96x70` pixel `Rect` of global hex `(row 0..7, col 0..6)`."""
    cx, cy = hex_center(row, col)
    return Rect(cx - UNIT_CELL_W // 2, cy - UNIT_CELL_H // 2, UNIT_CELL_W, UNIT_CELL_H)


BOARD_HEX_CENTERS: tuple[tuple[int, int], ...] = tuple(
    hex_center(t // BOARD_COLS, t % BOARD_COLS) for t in range(BOARD_TILES)
)
BOARD_HEX_RECTS: tuple[Rect, ...] = tuple(
    hex_rect(t // BOARD_COLS, t % BOARD_COLS) for t in range(BOARD_TILES)
)

# ---------------------------------------------------------------------------
# 9 Bench Slots (directly below board, identical 96x70 unit cell layout)
# ---------------------------------------------------------------------------

BENCH_SLOT_RECTS: tuple[Rect, ...] = tuple(
    Rect(496 + i * 104, 724, UNIT_CELL_W, UNIT_CELL_H) for i in range(BENCH_SLOTS)
)
BENCH_SLOT_CENTERS: tuple[tuple[int, int], ...] = tuple(
    (r.cx, r.cy) for r in BENCH_SLOT_RECTS
)

# ---------------------------------------------------------------------------
# 8 Player Rail Cards (Right Rail: Seat 0 Self + Seats 1..7 Opponents)
# ---------------------------------------------------------------------------

PLAYER_RAIL_RECTS: tuple[Rect, ...] = tuple(
    Rect(1600, 96 + s * 84, 290, 74) for s in range(NUM_SEATS)
)
OPPONENT_RAIL_RECTS: tuple[Rect, ...] = PLAYER_RAIL_RECTS[1:]

# ---------------------------------------------------------------------------
# Bottom HUD: Buy XP, Refresh, Lock, Sell Zone, 5 Shop Cards
# ---------------------------------------------------------------------------

BUY_XP_BUTTON_RECT = Rect(240, 844, 210, 96)
REFRESH_BUTTON_RECT = Rect(240, 952, 210, 96)
SHOP_CARD_RECTS: tuple[Rect, ...] = tuple(
    Rect(476 + i * 228, 844, 212, 204) for i in range(SHOP_SLOTS)
)
LOCK_SHOP_BUTTON_RECT = Rect(1640, 844, 150, 96)
SELL_ZONE_RECT = Rect(1640, 952, 150, 96)

# ---------------------------------------------------------------------------
# 4 Modal Choice Overlay Cards (Augment / Anvil / Encounter)
# Placed cleanly in the upper-center arena (y=92..372, x=524..1564) so Blue's
# playable rows 4..7 (y>=395), item rack (x<=484), and right rail (x>=1600)
# remain 100% visible even while a modal choice overlay is active!
# ---------------------------------------------------------------------------

MODAL_ACTIVE_MARKER_RECT = Rect(964, 92, 160, 30)
MODAL_CHOICE_RECTS: tuple[Rect, ...] = tuple(
    Rect(524 + i * 264, 132, 248, 240) for i in range(MODAL_SLOTS)
)

# ---------------------------------------------------------------------------
# Loot Orb Anchor Coordinates (8 non-overlapping Blue arena floor drop points)
# ---------------------------------------------------------------------------

LOOT_ORB_ANCHORS: tuple[tuple[int, int], ...] = (
    (340, 540),
    (420, 540),
    (340, 620),
    (420, 620),
    (1400, 540),
    (1480, 540),
    (1400, 620),
    (1480, 620),
)
LOOT_ORB_RADIUS = 14

# ---------------------------------------------------------------------------
# Carousel Ring Geometry (active during phase == "carousel")
# ---------------------------------------------------------------------------

CAROUSEL_CENTER_X = 950
CAROUSEL_CENTER_Y = 440
CAROUSEL_RING_RADIUS = 240
CAROUSEL_ARENA_RECT = Rect(560, 110, 780, 660)
CAROUSEL_RING_SAMPLE_XY: tuple[tuple[int, int, float], ...] = tuple(
    (
        int(round(CAROUSEL_CENTER_X + CAROUSEL_RING_RADIUS * math.cos(math.radians(deg)))),
        int(round(CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS * math.sin(math.radians(deg)))),
        math.radians(deg),
    )
    for deg in range(360)
)

# ---------------------------------------------------------------------------
# Hotkeys (aligned with default TFT bindings + VirtualTftClient)
# ---------------------------------------------------------------------------

HOTKEY_REFRESH = "d"
HOTKEY_BUY_XP = "f"
HOTKEY_SELL = "e"
HOTKEY_HOME_BOARD = "space"
HOTKEY_SCOUT_NEXT = "r"
HOTKEY_SCOUT_PREV = "q"
HOTKEY_END_PREP = "return"
SEAT_SCOUT_HOTKEYS: tuple[str, ...] = ("space", "1", "2", "3", "4", "5", "6", "7")

# ---------------------------------------------------------------------------
# Hit-Test & Action Coordinate Helpers
# ---------------------------------------------------------------------------


def slot_center(kind: SlotKind, index: int) -> tuple[int, int]:
    """Return clickable `(x, y)` pixel center for a `"board"` (`0..55`) or `"bench"` (`0..8`) slot."""
    if kind == "board":
        if not (0 <= index < BOARD_TILES):
            raise ValueError(f"board tile_id out of range 0..55: {index}")
        return BOARD_HEX_CENTERS[index]
    if kind == "bench":
        if not (0 <= index < BENCH_SLOTS):
            raise ValueError(f"bench_slot out of range 0..8: {index}")
        return BENCH_SLOT_CENTERS[index]
    raise ValueError(f"Unknown slot kind: {kind!r}")


def hit_test_board_tile(x: int, y: int) -> int | None:
    for tile_id, rect in enumerate(BOARD_HEX_RECTS):
        if rect.contains(x, y):
            return tile_id
    return None


def hit_test_bench_slot(x: int, y: int) -> int | None:
    for slot_idx, rect in enumerate(BENCH_SLOT_RECTS):
        if rect.contains(x, y):
            return slot_idx
    return None


def hit_test_item_slot(x: int, y: int) -> int | None:
    for slot_idx, rect in enumerate(ITEM_SLOT_RECTS):
        if rect.contains(x, y):
            return slot_idx
    return None


def hit_test_shop_slot(x: int, y: int) -> int | None:
    for slot_idx, rect in enumerate(SHOP_CARD_RECTS):
        if rect.contains(x, y):
            return slot_idx
    return None


def hit_test_modal_slot(x: int, y: int) -> int | None:
    for idx, rect in enumerate(MODAL_CHOICE_RECTS):
        if rect.contains(x, y):
            return idx
    return None


def hit_test_rail_seat(x: int, y: int) -> int | None:
    for seat_idx, rect in enumerate(PLAYER_RAIL_RECTS):
        if rect.contains(x, y):
            return seat_idx
    return None


def hit_test_loot_orb(x: int, y: int, radius: int = 24) -> int | None:
    r2 = radius * radius
    for idx, (ox, oy) in enumerate(LOOT_ORB_ANCHORS):
        dx = x - ox
        dy = y - oy
        if dx * dx + dy * dy <= r2:
            return idx
    return None


# ---------------------------------------------------------------------------
# S19 Canonical ID Registry (loaded from data/s19_19.1b/)
# ---------------------------------------------------------------------------

BUILTIN_CONSUMABLE_IDS: tuple[str, ...] = (
    "TFT_Item_ChampionDuplicator",
    "TFT_Item_LesserChampionDuplicator",
    "TFT_Item_MagneticRemover",
    "TFT_Item_Reforger",
)

MODAL_KIND_TO_CODE: dict[ModalKind, int] = {
    "augment": 1,
    "anvil": 2,
    "encounter": 3,
    "other": 4,
}
CODE_TO_MODAL_KIND: dict[int, ModalKind] = {v: k for k, v in MODAL_KIND_TO_CODE.items()}


@dataclass
class S19Registry:
    """Deterministic bidirectional ID <-> 12-bit code registry grounded in S19 JSON."""

    data_dir: Path
    champ_to_code: dict[str, int] = field(default_factory=dict)
    code_to_champ: dict[int, str] = field(default_factory=dict)
    champ_cost: dict[str, int] = field(default_factory=dict)
    champ_role: dict[str, str] = field(default_factory=dict)
    champ_traits: dict[str, tuple[str, ...]] = field(default_factory=dict)

    item_to_code: dict[str, int] = field(default_factory=dict)
    code_to_item: dict[int, str] = field(default_factory=dict)
    item_category: dict[str, str] = field(default_factory=dict)
    consumable_ids: set[str] = field(default_factory=set)

    trait_to_code: dict[str, int] = field(default_factory=dict)
    code_to_trait: dict[int, str] = field(default_factory=dict)

    augment_to_code: dict[str, int] = field(default_factory=dict)
    code_to_augment: dict[int, str] = field(default_factory=dict)

    encounter_to_code: dict[str, int] = field(default_factory=dict)
    code_to_encounter: dict[int, str] = field(default_factory=dict)

    @classmethod
    def load(cls, data_dir: str | Path | None = None) -> "S19Registry":
        base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        reg = cls(data_dir=base)

        champions = json.loads((base / "champions.json").read_text(encoding="utf-8"))
        for idx, ch in enumerate(sorted(champions, key=lambda x: x["id"]), start=1):
            cid = str(ch["id"])
            reg.champ_to_code[cid] = idx
            reg.code_to_champ[idx] = cid
            reg.champ_cost[cid] = int(ch.get("cost", 1))
            reg.champ_role[cid] = str(ch.get("role", "Fighter"))
            reg.champ_traits[cid] = tuple(str(t) for t in ch.get("traits", []))

        items = json.loads((base / "items.json").read_text(encoding="utf-8"))
        item_map: dict[str, str] = {str(it["id"]): str(it.get("category", "Component")) for it in items}
        for cid in BUILTIN_CONSUMABLE_IDS:
            reg.consumable_ids.add(cid)
            if cid not in item_map:
                item_map[cid] = "Consumable"
        for idx, iid in enumerate(sorted(item_map.keys()), start=1):
            reg.item_to_code[iid] = idx
            reg.code_to_item[idx] = iid
            reg.item_category[iid] = item_map[iid]

        ta = json.loads((base / "traits_and_augments.json").read_text(encoding="utf-8"))
        for idx, tr in enumerate(sorted(ta.get("traits", []), key=lambda x: x["id"]), start=1):
            tid = str(tr["id"])
            reg.trait_to_code[tid] = idx
            reg.code_to_trait[idx] = tid

        for idx, aug in enumerate(sorted(ta.get("augments", []), key=lambda x: x["id"]), start=1):
            aid = str(aug["id"])
            reg.augment_to_code[aid] = idx
            reg.code_to_augment[idx] = aid

        # Default encounter/other choices (extensible via register_encounter)
        for idx, eid in enumerate(
            (
                "TFT19_Encounter_GoldOpener",
                "TFT19_Encounter_ComponentAnvil",
                "TFT19_Encounter_CompletedAnvil",
                "TFT19_Encounter_ScuttlePuddle",
            ),
            start=1,
        ):
            reg.encounter_to_code[eid] = idx
            reg.code_to_encounter[idx] = eid

        return reg

    def register_encounter(self, choice_id: str) -> int:
        if choice_id in self.encounter_to_code:
            return self.encounter_to_code[choice_id]
        code = len(self.encounter_to_code) + 1
        self.encounter_to_code[choice_id] = code
        self.code_to_encounter[code] = choice_id
        return code

    def encode_modal_choice(self, kind: ModalKind, choice_id: str) -> int:
        if kind == "augment":
            return self.augment_to_code.get(choice_id, 0)
        if kind == "anvil":
            return self.item_to_code.get(choice_id, 0)
        if choice_id in self.encounter_to_code:
            return self.encounter_to_code[choice_id]
        if choice_id in self.augment_to_code:
            return self.augment_to_code[choice_id]
        if choice_id in self.item_to_code:
            return self.item_to_code[choice_id]
        return self.register_encounter(choice_id)

    def decode_modal_choice(self, kind: ModalKind, code: int) -> str | None:
        if code <= 0:
            return None
        if kind == "augment":
            return self.code_to_augment.get(code)
        if kind == "anvil":
            return self.code_to_item.get(code)
        return (
            self.code_to_encounter.get(code)
            or self.code_to_augment.get(code)
            or self.code_to_item.get(code)
        )


_DEFAULT_REGISTRY: S19Registry | None = None


def get_default_registry(data_dir: str | Path | None = None) -> S19Registry:
    global _DEFAULT_REGISTRY
    if data_dir is not None:
        return S19Registry.load(data_dir)
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = S19Registry.load(DEFAULT_DATA_DIR)
    return _DEFAULT_REGISTRY


# ---------------------------------------------------------------------------
# Crisp 5x7 Pixel Bitmap Font (for digits, stage strings, HUD labels)
# ---------------------------------------------------------------------------

FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    "+": (0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    "/": (0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000),
    ":": (0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
}


def _glyph_to_mask35(rows: tuple[int, ...]) -> int:
    mask = 0
    for r, bits in enumerate(rows):
        mask |= (bits & 0x1F) << (r * 5)
    return mask


FONT_MASK35_TO_CHAR: dict[int, str] = {
    _glyph_to_mask35(rows): ch for ch, rows in FONT_5X7.items()
}
FONT_MASK35_ITEMS: tuple[tuple[int, str], ...] = tuple(FONT_MASK35_TO_CHAR.items())

# ---------------------------------------------------------------------------
# Fast Pure-Python Bytearray Drawing Primitives
# ---------------------------------------------------------------------------

_BG_FRAME_CACHE: bytes | None = None
_STATIC_HUD_TEMPLATE_CACHE: bytes | None = None


def new_blank_frame_buffer() -> bytearray:
    """Return a pre-filled `1920x1080x3` dark-background bytearray in ~0.4ms."""
    global _BG_FRAME_CACHE
    if _BG_FRAME_CACHE is None:
        _BG_FRAME_CACHE = bytes(BG_RGB) * (SCREEN_WIDTH * SCREEN_HEIGHT)
    return bytearray(_BG_FRAME_CACHE)


def clear_frame_buffer(buf: bytearray) -> None:
    """Reset an existing `1920x1080x3` bytearray to the canonical dark background."""
    global _BG_FRAME_CACHE
    if _BG_FRAME_CACHE is None:
        _BG_FRAME_CACHE = bytes(BG_RGB) * (SCREEN_WIDTH * SCREEN_HEIGHT)
    buf[:] = _BG_FRAME_CACHE


def _get_static_hud_template() -> bytes:
    """Pre-render static empty-board/bench/items/buttons template for <2ms full renders."""
    global _STATIC_HUD_TEMPLATE_CACHE
    if _STATIC_HUD_TEMPLATE_CACHE is not None:
        return _STATIC_HUD_TEMPLATE_CACHE
    buf = new_blank_frame_buffer()
    w = SCREEN_WIDTH
    fill_rect(buf, w, TOP_BAR_RECT, (18, 24, 34))
    for rect in (
        STAGE_ROUND_RECT,
        TIMER_RECT,
        GOLD_RECT,
        LEVEL_RECT,
        XP_TO_NEXT_RECT,
        STREAK_RECT,
        PLAYER_HP_RECT,
        FREE_REROLLS_RECT,
        VIEWED_SEAT_RECT,
        PLACEMENT_BANNER_RECT,
        COMBAT_STATUS_RECT,
        COMBAT_HP_SUMMARY_RECT,
        SCOUT_HEADER_RECT,
    ):
        fill_rect(buf, w, rect, PANEL_BG_RGB)
    fill_rect(buf, w, END_PREP_BUTTON_RECT, (44, 92, 68))
    draw_5x7_text(buf, w, END_PREP_BUTTON_RECT.x + 10, END_PREP_BUTTON_RECT.y + 6, "READY", TEXT_WHITE_RGB, scale=2)
    for rect in TRAIT_ROW_RECTS:
        fill_rect(buf, w, rect, PANEL_BG_RGB)
        draw_id_patch(buf, w, rect.x + 6, rect.y + 8, 0, PATCH_TRAIT_RGB)
    for rect in OWN_AUGMENT_RECTS:
        fill_rect(buf, w, rect, PANEL_BG_RGB)
        draw_id_patch(buf, w, rect.x + 8, rect.y + 10, 0, PATCH_AUGMENT_RGB)
    for rect in ITEM_SLOT_RECTS:
        fill_rect(buf, w, rect, PANEL_BG_RGB)
        draw_border(buf, w, rect, (42, 50, 62), thickness=1)
        draw_id_patch(buf, w, rect.x + 20, rect.y + 20, 0, PATCH_ITEM_RGB)
    for tile_id, rect in enumerate(BOARD_HEX_RECTS):
        row, _ = tile_id_to_rc(tile_id)
        floor_rgb = (34, 28, 36) if row < 4 else (24, 32, 44)
        fill_rect(buf, w, rect, floor_rgb)
        draw_border(buf, w, rect, (44, 52, 66), thickness=1)
    for rect in BENCH_SLOT_RECTS:
        fill_rect(buf, w, rect, (24, 32, 44))
        draw_border(buf, w, rect, (44, 52, 66), thickness=1)
    fill_rect(buf, w, BUY_XP_BUTTON_RECT, (34, 64, 112))
    draw_border(buf, w, BUY_XP_BUTTON_RECT, (72, 128, 210), thickness=2)
    draw_5x7_text(buf, w, BUY_XP_BUTTON_RECT.x + 48, BUY_XP_BUTTON_RECT.y + 40, "BUY XP", TEXT_WHITE_RGB, scale=2)
    fill_rect(buf, w, REFRESH_BUTTON_RECT, (112, 82, 28))
    draw_border(buf, w, REFRESH_BUTTON_RECT, (220, 170, 56), thickness=2)
    draw_5x7_text(buf, w, REFRESH_BUTTON_RECT.x + 36, REFRESH_BUTTON_RECT.y + 40, "REFRESH", TEXT_WHITE_RGB, scale=2)
    fill_rect(buf, w, SELL_ZONE_RECT, (84, 34, 38))
    draw_border(buf, w, SELL_ZONE_RECT, (186, 68, 72), thickness=2)
    draw_5x7_text(buf, w, SELL_ZONE_RECT.x + 42, SELL_ZONE_RECT.y + 40, "SELL", TEXT_WHITE_RGB, scale=2)
    for rect in SHOP_CARD_RECTS:
        fill_rect(buf, w, rect, (20, 24, 32))
        draw_border(buf, w, rect, (42, 48, 60), thickness=2)
        draw_id_patch(buf, w, rect.x + 12, rect.y + 12, 0, PATCH_CHAMP_RGB)
    _STATIC_HUD_TEMPLATE_CACHE = bytes(buf)
    return _STATIC_HUD_TEMPLATE_CACHE


def fill_rect(
    buf: bytearray,
    width: int,
    rect: Rect,
    rgb: tuple[int, int, int],
) -> None:
    """Fast C-slice fill of `rect` inside RGB24 `buf`."""
    height = len(buf) // (width * 3)
    x1 = max(0, rect.x)
    y1 = max(0, rect.y)
    x2 = min(width, rect.x2)
    y2 = min(height, rect.y2)
    w = x2 - x1
    if w <= 0 or y2 <= y1:
        return
    row_bytes = bytes(rgb) * w
    stride = width * 3
    x_off = x1 * 3
    row_len = w * 3
    for y in range(y1, y2):
        off = y * stride + x_off
        buf[off : off + row_len] = row_bytes


def draw_border(
    buf: bytearray,
    width: int,
    rect: Rect,
    rgb: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    t = max(1, thickness)
    fill_rect(buf, width, Rect(rect.x, rect.y, rect.w, t), rgb)
    fill_rect(buf, width, Rect(rect.x, rect.y2 - t, rect.w, t), rgb)
    fill_rect(buf, width, Rect(rect.x, rect.y, t, rect.h), rgb)
    fill_rect(buf, width, Rect(rect.x2 - t, rect.y, t, rect.h), rgb)


def draw_5x7_text(
    buf: bytearray,
    width: int,
    x: int,
    y: int,
    text: str,
    fg_rgb: tuple[int, int, int] = TEXT_WHITE_RGB,
    bg_rgb: tuple[int, int, int] | None = None,
    scale: int = 2,
) -> None:
    """Render uppercase ASCII string using crisp 5x7 pixel glyphs."""
    text_u = text.upper()
    stride = width * 3
    height = len(buf) // stride
    fg_pix = bytes(fg_rgb) * scale
    bg_pix = bytes(bg_rgb) * scale if bg_rgb is not None else None
    advance = 6 * scale
    for idx, ch in enumerate(text_u):
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        gx = x + idx * advance
        for row_i, bits in enumerate(glyph):
            py_base = y + row_i * scale
            for col_i in range(5):
                is_on = (bits >> (4 - col_i)) & 1
                if not is_on and bg_pix is None:
                    continue
                px = gx + col_i * scale
                if px < 0 or px + scale > width:
                    continue
                pix = fg_pix if is_on else bg_pix
                assert pix is not None
                for sy in range(scale):
                    py = py_base + sy
                    if 0 <= py < height:
                        off = py * stride + px * 3
                        buf[off : off + scale * 3] = pix


# ---------------------------------------------------------------------------
# 16x16 Deterministic Checksummed Micro-Icon Patch Codec
# ---------------------------------------------------------------------------

def pack_code12_with_checksum(code: int) -> int:
    """Pack a 12-bit code (`0..4095`) with 4-bit checksum into a 16-bit word.

    Code `0` always maps to `0x0000` (empty dark patch). Any non-zero code `1..4095`
    adds checksum `((code ^ (code >> 4) ^ (code >> 8) ^ 0xA) & 0xF)` in bits `12..15`.
    """
    if code <= 0:
        return 0
    c = code & 0xFFF
    chk = (c ^ (c >> 4) ^ (c >> 8) ^ 0xA) & 0xF
    return c | (chk << 12)


def unpack_code12_with_checksum(word16: int) -> int | None:
    """Decode and verify a 16-bit micro-icon word; returns `0` for empty, `None` on checksum error."""
    if word16 == 0:
        return 0
    c = word16 & 0xFFF
    if c == 0:
        return None
    expected_chk = (c ^ (c >> 4) ^ (c >> 8) ^ 0xA) & 0xF
    actual_chk = (word16 >> 12) & 0xF
    if actual_chk != expected_chk:
        return None
    return c


def pack_unit_meta(
    unit_id: int,
    team: str,
    star: int,
    is_summon: bool = False,
    alive: bool = True,
) -> int:
    """Pack unit metadata into a 12-bit code (`1..4095`) for the unit cell meta patch.

    Bit layout (12 bits):
    - bits 0..5: `unit_id & 0x3F` (`0..63`)
    - bit 6: `team` (`0 = Blue`, `1 = Red`)
    - bits 7..8: `(clamp(star, 1, 4) - 1)` (`0..3`)
    - bit 9: `is_summon`
    - bit 10: `alive`
    - bit 11: sentinel `1` (guarantees non-zero 12-bit code for every occupied unit)
    """
    uid = unit_id & 0x3F
    tbit = 1 if team == "Red" else 0
    sbits = (max(1, min(4, star)) - 1) & 0x3
    sum_bit = 1 if is_summon else 0
    alive_bit = 1 if alive else 0
    return uid | (tbit << 6) | (sbits << 7) | (sum_bit << 9) | (alive_bit << 10) | (1 << 11)


def unpack_unit_meta(code12: int) -> tuple[int, str, int, bool, bool] | None:
    """Unpack 12-bit unit meta code -> `(unit_id, team, star, is_summon, alive)`."""
    if not (code12 & (1 << 11)):
        return None
    unit_id = code12 & 0x3F
    team = "Red" if ((code12 >> 6) & 1) else "Blue"
    star = ((code12 >> 7) & 0x3) + 1
    is_summon = bool((code12 >> 9) & 1)
    alive = bool((code12 >> 10) & 1)
    return (unit_id, team, star, is_summon, alive)


def draw_id_patch(
    buf: bytearray,
    width: int,
    x: int,
    y: int,
    code: int,
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = PATCH_DARK_RGB,
) -> None:
    """Render a `16x16` pixel micro-icon (4x4 grid of 4x4px blocks) encoding `code`."""
    word16 = pack_code12_with_checksum(code)
    stride = width * 3
    height = len(buf) // stride
    fg_row = bytes(fg_rgb) * 4
    bg_row = bytes(bg_rgb) * 4
    for bit_k in range(16):
        r = bit_k >> 2
        c = bit_k & 3
        row_bytes = fg_row if ((word16 >> bit_k) & 1) else bg_row
        px = x + (c << 2)
        py_base = y + (r << 2)
        if px < 0 or px + 4 > width:
            continue
        for dy in range(4):
            py = py_base + dy
            if 0 <= py < height:
                off = py * stride + px * 3
                buf[off : off + 12] = row_bytes


def decode_id_patch_from_bytes(
    rgb_bytes: bytes | bytearray | memoryview,
    width: int,
    x: int,
    y: int,
    lum_threshold: int = 270,
) -> int | None:
    """Fast 16-pixel-lookup decoder for a `16x16` micro-icon patch.

    Returns `0` if empty, `1..4095` if valid checksummed code, or `None` if occluded/corrupted.
    """
    stride = width * 3
    word16 = 0
    for r in range(4):
        row_off = (y + (r << 2) + 2) * stride
        base_bit = r << 2
        for c in range(4):
            off = row_off + (x + (c << 2) + 2) * 3
            if rgb_bytes[off] + rgb_bytes[off + 1] + rgb_bytes[off + 2] > lum_threshold:
                word16 |= 1 << (base_bit + c)
    return unpack_code12_with_checksum(word16)


# ---------------------------------------------------------------------------
# High-Level Component Renderers (Used by VirtualTftClient & Tests)
# ---------------------------------------------------------------------------


def render_hud_anchors(buf: bytearray, width: int = SCREEN_WIDTH) -> None:
    for rect, rgb in HUD_ANCHOR_SPECS:
        fill_rect(buf, width, rect, rgb)


def render_occlusion_overlay(
    buf: bytearray,
    width: int = SCREEN_WIDTH,
    flash_rgb: tuple[int, int, int] = (248, 224, 128),
) -> None:
    """Render a transient star-up/transition occlusion flash covering HUD anchors & board."""
    for rect, _ in HUD_ANCHOR_SPECS:
        fill_rect(buf, width, rect, flash_rgb)
    fill_rect(buf, width, Rect(460, 120, 960, 620), flash_rgb)


def render_unit_cell(
    buf: bytearray,
    width: int,
    rect: Rect,
    unit: BoardUnitView | None,
    registry: S19Registry,
    is_red_half: bool = False,
) -> None:
    """Render a `96x70` board hex or bench slot unit card."""
    if unit is None or not unit.alive:
        floor_rgb = (34, 28, 36) if is_red_half else (24, 32, 44)
        fill_rect(buf, width, rect, floor_rgb)
        draw_border(buf, width, rect, (44, 52, 66), thickness=1)
        return

    fill_rect(buf, width, rect, PANEL_BG_RGB)
    if unit.casting:
        border_rgb = CASTING_HALO_RGB
    elif unit.team == "Red":
        border_rgb = TEAM_RED_BORDER_RGB
    else:
        border_rgb = TEAM_BLUE_BORDER_RGB
    draw_border(buf, width, rect, border_rgb, thickness=2)

    # HP Bar (lx=6..89, ly=4..9, width=84)
    hp_ratio = max(0.0, min(1.0, float(unit.hp_ratio)))
    hp_fill_w = int(round(hp_ratio * 84))
    fill_rect(buf, width, Rect(rect.x + 6, rect.y + 4, 84, 6), HP_TRACK_RGB)
    if hp_fill_w > 0:
        hp_rgb = HP_RED_FILL_RGB if unit.team == "Red" else HP_BLUE_FILL_RGB
        fill_rect(buf, width, Rect(rect.x + 6, rect.y + 4, hp_fill_w, 6), hp_rgb)

    # Mana Bar (lx=6..89, ly=12..15, width=84)
    mana_ratio = max(0.0, min(1.0, float(unit.mana_ratio)))
    mana_fill_w = int(round(mana_ratio * 84))
    fill_rect(buf, width, Rect(rect.x + 6, rect.y + 12, 84, 4), MANA_TRACK_RGB)
    if mana_fill_w > 0:
        fill_rect(buf, width, Rect(rect.x + 6, rect.y + 12, mana_fill_w, 4), MANA_FILL_RGB)

    # Champion micro-icon patch (lx=6..21, ly=19..34)
    champ_code = registry.champ_to_code.get(unit.champion_id, 0)
    cost = registry.champ_cost.get(unit.champion_id, 1)
    champ_fg = COST_BORDER_COLORS.get(cost, PATCH_CHAMP_RGB)
    draw_id_patch(buf, width, rect.x + 6, rect.y + 19, champ_code, champ_fg)

    # Unit metadata patch (lx=26..41, ly=19..34)
    meta_code = pack_unit_meta(
        unit_id=unit.unit_id,
        team=unit.team,
        star=unit.star,
        is_summon=unit.is_summon,
        alive=unit.alive,
    )
    draw_id_patch(buf, width, rect.x + 26, rect.y + 19, meta_code, PATCH_META_RGB)

    # Star pips (lx=46, 55, 64, 73; ly=22..27; 6x6 each)
    for s in range(4):
        pip_rgb = STAR_ON_RGB if s < unit.star else STAR_OFF_RGB
        fill_rect(buf, width, Rect(rect.x + 46 + s * 9, rect.y + 22, 6, 6), pip_rgb)

    # Equipped item patches (up to 3) at ly=44..59
    for idx in range(3):
        item_code = 0
        if idx < len(unit.items):
            item_code = registry.item_to_code.get(unit.items[idx], 0)
        draw_id_patch(buf, width, rect.x + 6 + idx * 20, rect.y + 44, item_code, PATCH_ITEM_RGB)

    # Permanent stacks patch at lx=68..83, ly=44..59
    stacks_code = max(0, min(4095, int(unit.permanent_stacks)))
    draw_id_patch(buf, width, rect.x + 68, rect.y + 44, stacks_code, PATCH_STACKS_RGB)


def render_shop_card(
    buf: bytearray,
    width: int,
    rect: Rect,
    slot_view: ShopSlotView,
    registry: S19Registry,
) -> None:
    if slot_view.purchased or not slot_view.champion_id:
        fill_rect(buf, width, rect, (20, 24, 32))
        draw_border(buf, width, rect, (42, 48, 60), thickness=2)
        draw_id_patch(buf, width, rect.x + 12, rect.y + 12, 0, PATCH_CHAMP_RGB)
        return

    fill_rect(buf, width, rect, (30, 38, 52))
    border_rgb = COST_BORDER_COLORS.get(slot_view.cost, COST_BORDER_COLORS[1])
    draw_border(buf, width, rect, border_rgb, thickness=3)
    champ_code = registry.champ_to_code.get(slot_view.champion_id, 0)
    draw_id_patch(buf, width, rect.x + 12, rect.y + 12, champ_code, border_rgb)
    draw_5x7_text(buf, width, rect.x + 168, rect.y + 14, str(slot_view.cost), TEXT_GOLD_RGB, scale=2)
    fill_rect(buf, width, Rect(rect.x + 12, rect.y + 184, 188, 10), border_rgb)


def render_item_slot(
    buf: bytearray,
    width: int,
    rect: Rect,
    item_id: str | None,
    registry: S19Registry,
) -> None:
    fill_rect(buf, width, rect, PANEL_BG_RGB)
    if not item_id:
        draw_border(buf, width, rect, (42, 50, 62), thickness=1)
        draw_id_patch(buf, width, rect.x + 20, rect.y + 20, 0, PATCH_ITEM_RGB)
        return
    draw_border(buf, width, rect, PATCH_ITEM_RGB, thickness=2)
    code = registry.item_to_code.get(item_id, 0)
    draw_id_patch(buf, width, rect.x + 20, rect.y + 20, code, PATCH_ITEM_RGB)


def render_modal_overlay(
    buf: bytearray,
    width: int,
    choices: list[ModalChoiceView],
    registry: S19Registry,
) -> None:
    if not choices:
        return
    fill_rect(buf, width, MODAL_ACTIVE_MARKER_RECT, MODAL_BANNER_RGB)
    draw_5x7_text(buf, width, MODAL_ACTIVE_MARKER_RECT.x + 20, MODAL_ACTIVE_MARKER_RECT.y + 9, "MODAL", TEXT_WHITE_RGB, scale=2)

    by_idx = {c.index: c for c in choices if c.available}
    for i, rect in enumerate(MODAL_CHOICE_RECTS):
        choice = by_idx.get(i)
        fill_rect(buf, width, rect, (26, 34, 48))
        if choice is None:
            draw_border(buf, width, rect, (48, 56, 68), thickness=2)
            fill_rect(buf, width, Rect(rect.x + 8, rect.y + 8, rect.w - 16, 10), MODAL_INACTIVE_BAR_RGB)
            draw_id_patch(buf, width, rect.x + 40, rect.y + 28, 0, PATCH_AUGMENT_RGB)
            continue
        draw_border(buf, width, rect, MODAL_ACTIVE_BAR_RGB, thickness=3)
        fill_rect(buf, width, Rect(rect.x + 8, rect.y + 8, rect.w - 16, 10), MODAL_ACTIVE_BAR_RGB)
        kind_code = MODAL_KIND_TO_CODE.get(choice.kind, 4)
        draw_id_patch(buf, width, rect.x + 12, rect.y + 28, kind_code, TEXT_CYAN_RGB)
        choice_code = registry.encode_modal_choice(choice.kind, choice.choice_id)
        draw_id_patch(buf, width, rect.x + 40, rect.y + 28, choice_code, PATCH_AUGMENT_RGB)
        kind_label = choice.kind[:3].upper()
        draw_5x7_text(buf, width, rect.x + 72, rect.y + 30, kind_label, TEXT_WHITE_RGB, scale=2)


def render_rail_card(
    buf: bytearray,
    width: int,
    seat_idx: int,
    hp: int,
    alive: bool,
    level: int,
    gold_tier: int,
    augments: list[str],
    is_candidate: bool,
    is_viewed: bool,
    registry: S19Registry,
) -> None:
    rect = PLAYER_RAIL_RECTS[seat_idx]
    bg = (28, 34, 46) if alive else (18, 20, 26)
    fill_rect(buf, width, rect, bg)
    border = VIEWED_BORDER_RGB if is_viewed else (PANEL_BORDER_RGB if alive else (36, 38, 44))
    draw_border(buf, width, rect, border, thickness=3 if is_viewed else 2)

    fill_rect(buf, width, Rect(rect.x + 8, rect.y + 8, 8, 58), ALIVE_ON_RGB if alive else ALIVE_OFF_RGB)
    draw_5x7_text(buf, width, rect.x + 22, rect.y + 10, f"S{seat_idx}", TEXT_WHITE_RGB, scale=2)
    draw_5x7_text(buf, width, rect.x + 56, rect.y + 10, f"{max(0, min(999, hp))}", TEXT_GREEN_RGB if alive else TEXT_RED_RGB, scale=2)
    draw_5x7_text(buf, width, rect.x + 104, rect.y + 10, f"L{max(1, min(10, level))}", TEXT_CYAN_RGB, scale=2)

    # 5 gold interest pips
    for g in range(5):
        pip_rgb = GOLD_PIP_ON_RGB if g < gold_tier else GOLD_PIP_OFF_RGB
        fill_rect(buf, width, Rect(rect.x + 154 + g * 14, rect.y + 12, 10, 10), pip_rgb)

    # Candidate opponent badge
    fill_rect(
        buf,
        width,
        Rect(rect.x + 256, rect.y + 10, 20, 20),
        CANDIDATE_ON_RGB if is_candidate else CANDIDATE_OFF_RGB,
    )

    # Visual HP bar
    fill_rect(buf, width, Rect(rect.x + 22, rect.y + 46, 140, 12), HP_TRACK_RGB)
    hp_w = int(round(max(0.0, min(1.0, hp / 100.0)) * 140))
    if hp_w > 0:
        fill_rect(buf, width, Rect(rect.x + 22, rect.y + 46, hp_w, 12), HP_BLUE_FILL_RGB if seat_idx == 0 else HP_RED_FILL_RGB)

    # Up to 3 augment micro-icons
    for a_idx in range(3):
        aug_code = registry.augment_to_code.get(augments[a_idx], 0) if a_idx < len(augments) else 0
        draw_id_patch(buf, width, rect.x + 176 + a_idx * 22, rect.y + 44, aug_code, PATCH_AUGMENT_RGB)


def render_loot_orb(buf: bytearray, width: int, orb: LootOrbView) -> None:
    ring_rgb = ORB_TIER_COLORS.get(orb.tier, ORB_TIER_COLORS["gray"])
    r = LOOT_ORB_RADIUS
    fill_rect(buf, width, Rect(orb.x - r, orb.y - r, r * 2, r * 2), ring_rgb)
    fill_rect(buf, width, Rect(orb.x - 5, orb.y - 5, 10, 10), ORB_CORE_RGB)


def render_carousel_entity(
    buf: bytearray,
    width: int,
    entity: CarouselEntityView,
    registry: S19Registry,
) -> None:
    if not entity.available:
        return
    ex = int(round(entity.x))
    ey = int(round(entity.y))
    # Backing badge
    fill_rect(buf, width, Rect(ex - 20, ey - 24, 40, 48), (28, 34, 48))
    # Signature beacon centered on ring radius
    fill_rect(buf, width, Rect(ex - 5, ey - 3, 10, 6), CAROUSEL_BEACON_RGB)
    # Slot index patch (slot_idx + 1 so slot 0 is non-zero!)
    draw_id_patch(buf, width, ex - 8, ey - 22, entity.slot_idx + 1, TEXT_CYAN_RGB)
    # Champion & item micro-icon patches
    champ_code = registry.champ_to_code.get(entity.champion_id, 0)
    item_code = registry.item_to_code.get(entity.item_id, 0)
    draw_id_patch(buf, width, ex - 18, ey + 5, champ_code, PATCH_CHAMP_RGB)
    draw_id_patch(buf, width, ex + 2, ey + 5, item_code, PATCH_ITEM_RGB)


def render_little_legend(buf: bytearray, width: int, x: float, y: float) -> None:
    lx = int(round(x))
    ly = int(round(y))
    fill_rect(buf, width, Rect(lx - 10, ly - 10, 20, 20), LITTLE_LEGEND_OUTLINE_RGB)
    fill_rect(buf, width, Rect(lx - 7, ly - 7, 14, 14), LITTLE_LEGEND_RGB)


def render_observation_frame(
    obs: PlayerViewObservation,
    registry: S19Registry,
    combat_obs: CombatFrameObservation | None = None,
    buf: bytearray | None = None,
) -> FrameBuffer:
    """Render a complete 1920x1080 RGB24 `FrameBuffer` from a `PlayerViewObservation`.

    Provides 100% pixel-grounded visual fidelity for `VirtualTftClient` and unit tests,
    starting from the pre-rendered static empty-board template (~1-2ms full render).
    """
    template = _get_static_hud_template()
    if buf is None:
        buf = bytearray(template)
    else:
        buf[:] = template

    w = SCREEN_WIDTH

    # 1. Top HUD Bar dynamic values
    phase_bg = PHASE_BG_COLORS.get(obs.phase, PANEL_BG_RGB)
    fill_rect(buf, w, PHASE_BANNER_RECT, phase_bg)
    draw_5x7_text(buf, w, PHASE_BANNER_RECT.x + 8, PHASE_BANNER_RECT.y + 7, obs.phase.upper(), TEXT_WHITE_RGB, scale=2)

    draw_5x7_text(buf, w, STAGE_ROUND_RECT.x + 8, STAGE_ROUND_RECT.y + 7, obs.stage_round, TEXT_WHITE_RGB, scale=2)

    timer_val = combat_obs.time_sec if combat_obs is not None else obs.prep_remaining_sec
    draw_5x7_text(buf, w, TIMER_RECT.x + 8, TIMER_RECT.y + 7, f"{max(0.0, timer_val):.1f}", TEXT_CYAN_RGB, scale=2)
    draw_5x7_text(buf, w, GOLD_RECT.x + 8, GOLD_RECT.y + 7, f"{max(0, obs.gold)}", TEXT_GOLD_RGB, scale=2)
    draw_5x7_text(buf, w, LEVEL_RECT.x + 8, LEVEL_RECT.y + 7, f"L{obs.level}", TEXT_WHITE_RGB, scale=2)
    draw_5x7_text(buf, w, XP_TO_NEXT_RECT.x + 8, XP_TO_NEXT_RECT.y + 7, f"{max(0, obs.xp_to_next)}", TEXT_CYAN_RGB, scale=2)

    streak_str = f"+{obs.streak}" if obs.streak > 0 else str(obs.streak)
    draw_5x7_text(buf, w, STREAK_RECT.x + 8, STREAK_RECT.y + 7, streak_str, TEXT_GOLD_RGB, scale=2)
    draw_5x7_text(buf, w, PLAYER_HP_RECT.x + 8, PLAYER_HP_RECT.y + 7, f"{max(0, obs.hp)}", TEXT_GREEN_RGB, scale=2)
    draw_5x7_text(buf, w, FREE_REROLLS_RECT.x + 8, FREE_REROLLS_RECT.y + 7, f"{max(0, obs.free_rerolls)}", TEXT_WHITE_RGB, scale=2)
    draw_5x7_text(buf, w, VIEWED_SEAT_RECT.x + 8, VIEWED_SEAT_RECT.y + 7, f"S{obs.viewed_seat}", TEXT_CYAN_RGB, scale=2)

    fill_rect(buf, w, SHOP_LOCK_INDICATOR_RECT, SHOP_LOCKED_RGB if obs.shop_locked else SHOP_UNLOCKED_RGB)
    draw_5x7_text(
        buf,
        w,
        SHOP_LOCK_INDICATOR_RECT.x + 18,
        SHOP_LOCK_INDICATOR_RECT.y + 7,
        "L" if obs.shop_locked else "U",
        (16, 18, 22) if obs.shop_locked else TEXT_WHITE_RGB,
        scale=2,
    )

    place_txt = f"P{obs.placement_if_done}" if obs.placement_if_done is not None else "--"
    draw_5x7_text(buf, w, PLACEMENT_BANNER_RECT.x + 8, PLACEMENT_BANNER_RECT.y + 7, place_txt, TEXT_GOLD_RGB, scale=2)

    if combat_obs is not None:
        if combat_obs.winner is not None:
            c_txt = combat_obs.winner.upper()
        elif combat_obs.active:
            c_txt = "ACTIVE"
        else:
            c_txt = "IDLE"
    else:
        c_txt = "ACTIVE" if obs.phase == "combat" else "IDLE"
    draw_5x7_text(buf, w, COMBAT_STATUS_RECT.x + 8, COMBAT_STATUS_RECT.y + 7, c_txt, TEXT_WHITE_RGB, scale=2)

    if combat_obs is not None and combat_obs.blue_remaining_hp is not None and combat_obs.red_remaining_hp is not None:
        hp_txt = f"B{int(round(max(0.0, combat_obs.blue_remaining_hp)))} R{int(round(max(0.0, combat_obs.red_remaining_hp)))}"
        draw_5x7_text(buf, w, COMBAT_HP_SUMMARY_RECT.x + 8, COMBAT_HP_SUMMARY_RECT.y + 7, hp_txt, TEXT_CYAN_RGB, scale=2)

    # Candidate opponent mask bits
    for seat in range(NUM_SEATS):
        is_cand = bool((obs.candidate_opponents_mask >> seat) & 1)
        fill_rect(buf, w, CANDIDATE_BIT_RECTS[seat], CANDIDATE_ON_RGB if is_cand else CANDIDATE_OFF_RGB)

    # 2. Left Sidebar: Active Traits + Augments + Scout Header
    sorted_traits = sorted(obs.active_traits.items(), key=lambda kv: (-kv[1], kv[0]))
    for idx, (tid, cnt) in enumerate(sorted_traits[:MAX_TRAIT_ROWS]):
        rect = TRAIT_ROW_RECTS[idx]
        tcode = registry.trait_to_code.get(tid, 0)
        draw_id_patch(buf, w, rect.x + 6, rect.y + 8, tcode, PATCH_TRAIT_RGB)
        draw_5x7_text(buf, w, rect.x + 34, rect.y + 9, str(cnt), TEXT_WHITE_RGB, scale=2)

    for idx, aug_id in enumerate(obs.augments[:3]):
        rect = OWN_AUGMENT_RECTS[idx]
        acode = registry.augment_to_code.get(aug_id, 0)
        draw_id_patch(buf, w, rect.x + 8, rect.y + 10, acode, PATCH_AUGMENT_RGB)

    # Scout header (viewed seat gold tier & level)
    viewed_gold_tier = min(5, max(0, obs.gold // 10))
    viewed_level = obs.level
    if obs.viewed_seat != 0:
        for opp in obs.opponents:
            if opp.seat_idx == obs.viewed_seat:
                viewed_gold_tier = opp.gold_tier
                viewed_level = opp.level
                break
    for g in range(5):
        fill_rect(
            buf,
            w,
            Rect(SCOUT_HEADER_RECT.x + 12 + g * 18, SCOUT_HEADER_RECT.y + 12, 12, 12),
            GOLD_PIP_ON_RGB if g < viewed_gold_tier else GOLD_PIP_OFF_RGB,
        )
    draw_5x7_text(buf, w, SCOUT_HEADER_RECT.x + 118, SCOUT_HEADER_RECT.y + 11, f"L{viewed_level}", TEXT_CYAN_RGB, scale=2)

    # 3. Item Inventory Slots (only occupied slots need drawing over template)
    for it in obs.items:
        if 0 <= it.slot < ITEM_SLOTS and it.item_id:
            render_item_slot(buf, w, ITEM_SLOT_RECTS[it.slot], it.item_id, registry)

    # 4. Center Arena: Carousel OR 8x7 Hex Board + Loot Orbs + Bench
    if obs.phase == "carousel":
        fill_rect(buf, w, CAROUSEL_ARENA_RECT, (22, 18, 34))
        draw_border(buf, w, CAROUSEL_ARENA_RECT, (96, 62, 152), thickness=2)
        if obs.little_legend_xy is not None:
            render_little_legend(buf, w, obs.little_legend_xy[0], obs.little_legend_xy[1])
        for ent in obs.carousel_entities:
            render_carousel_entity(buf, w, ent, registry)
    else:
        board_units = combat_obs.units if combat_obs is not None else obs.board
        for u in board_units:
            if u.row >= 0 and u.alive:
                tile_id = u.tile_id
                if 0 <= tile_id < BOARD_TILES:
                    render_unit_cell(buf, w, BOARD_HEX_RECTS[tile_id], u, registry, is_red_half=(u.row < 4))

        # Loot orbs (during prep on home board)
        if obs.phase == "prep" and obs.viewed_seat == 0:
            for orb in obs.loot_orbs:
                render_loot_orb(buf, w, orb)

        # Bench slots (only occupied slots)
        for u in obs.bench:
            if u.is_bench and u.alive and 0 <= u.bench_slot < BENCH_SLOTS:
                render_unit_cell(buf, w, BENCH_SLOT_RECTS[u.bench_slot], u, registry, is_red_half=False)

    # 5. Right Player Rail (Seat 0 + Seats 1..7)
    render_rail_card(
        buf,
        w,
        seat_idx=0,
        hp=obs.hp,
        alive=obs.hp > 0,
        level=obs.level,
        gold_tier=min(5, max(0, obs.gold // 10)),
        augments=obs.augments,
        is_candidate=False,
        is_viewed=(obs.viewed_seat == 0),
        registry=registry,
    )
    opp_by_seat = {o.seat_idx: o for o in obs.opponents}
    for seat in range(1, NUM_SEATS):
        opp = opp_by_seat.get(seat)
        if opp is None:
            render_rail_card(buf, w, seat, 0, False, 1, 0, [], False, obs.viewed_seat == seat, registry)
        else:
            render_rail_card(
                buf,
                w,
                seat_idx=seat,
                hp=opp.hp,
                alive=opp.alive,
                level=opp.level,
                gold_tier=opp.gold_tier,
                augments=opp.augments,
                is_candidate=opp.is_candidate_opponent or bool((obs.candidate_opponents_mask >> seat) & 1),
                is_viewed=(obs.viewed_seat == seat),
                registry=registry,
            )

    # 6. Bottom HUD: Lock button & 5 Shop Cards (only available cards over template)
    fill_rect(buf, w, LOCK_SHOP_BUTTON_RECT, (74, 62, 32) if obs.shop_locked else (36, 44, 58))
    draw_border(buf, w, LOCK_SHOP_BUTTON_RECT, SHOP_LOCKED_RGB if obs.shop_locked else PANEL_BORDER_RGB, thickness=2)
    draw_5x7_text(buf, w, LOCK_SHOP_BUTTON_RECT.x + 38, LOCK_SHOP_BUTTON_RECT.y + 40, "LOCK", TEXT_WHITE_RGB, scale=2)

    for sv in obs.shop:
        if 0 <= sv.slot < SHOP_SLOTS and not sv.purchased and sv.champion_id:
            render_shop_card(buf, w, SHOP_CARD_RECTS[sv.slot], sv, registry)

    # 7. Modal Overlay (on top of center board if active)
    if obs.modal_choices:
        render_modal_overlay(buf, w, obs.modal_choices, registry)

    # 8. HUD Sync Anchors (or Occlusion Overlay)
    if obs.occluded:
        render_occlusion_overlay(buf, w)
    else:
        render_hud_anchors(buf, w)

    return FrameBuffer(
        width=SCREEN_WIDTH,
        height=SCREEN_HEIGHT,
        rgb_bytes=buf,
        timestamp_monotonic=obs.timestamp_monotonic,
        frame_seq=obs.frame_seq,
    )
