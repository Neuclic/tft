"""Core typed data contracts, Protocols, and GUI action primitives for `autotft_bridge`.

All observation types enforce strict Player-View Only visibility (PLAN_v3.0 §1, §7.1):
only public screen-visible client state is represented—zero hidden bag order, zero
future RNG seeds, zero client memory reading.

Coordinate convention (matching `crates/tft-board`):
- Global 8x7 hex board: `row in 0..7`, `col in 0..6`, `tile_id = row * 7 + col` (`0..55`).
  - Red half (top): `row in 0..3`, `tile_id in 0..27`.
  - Blue half (bottom / player's own board): `row in 4..7`, `tile_id in 28..55`.
- Bench slots: `row = -1`, `col = bench_slot` (`0..8`).
- In `GuiAction` (`SellSlotAction`, `MoveOrSwapUnitAction`, `ApplyItemOrConsumableAction`):
  - When `kind == "board"`, `index` is the global `tile_id` (`28..55` for Blue half,
    or `0..55` in general). Use `blue_tile_id(local_row, col)` to convert player-local
    rows `0..3` (0 = frontline) to global `tile_id` (`28..55`).
  - When `kind == "bench"`, `index` is `0..8`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, Union, runtime_checkable

BOARD_ROWS = 8
BOARD_COLS = 7
BOARD_TILES = 56
BLUE_ROW_OFFSET = 4
BLUE_TILE_OFFSET = BLUE_ROW_OFFSET * BOARD_COLS  # 28
BENCH_SLOTS = 9
SHOP_SLOTS = 5
ITEM_SLOTS = 15
MODAL_SLOTS = 4
NUM_SEATS = 8

PhaseName = Literal["prep", "combat", "carousel", "gameover"]
TeamName = Literal["Blue", "Red"]
WinnerName = Literal["Blue", "Red", "Draw"]
SlotKind = Literal["board", "bench"]
ModalKind = Literal["augment", "anvil", "encounter", "other"]
OrbTier = Literal["gray", "blue", "gold", "prismatic"]


def rc_to_tile_id(row: int, col: int) -> int:
    """Convert global `(row, col)` (`0..7`, `0..6`) to global `tile_id` (`0..55`)."""
    if not (0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS):
        raise ValueError(f"Global board coordinate out of range: ({row}, {col})")
    return row * BOARD_COLS + col


def tile_id_to_rc(tile_id: int) -> tuple[int, int]:
    """Convert global `tile_id` (`0..55`) to global `(row, col)`."""
    if not (0 <= tile_id < BOARD_TILES):
        raise ValueError(f"tile_id out of range 0..55: {tile_id}")
    return divmod(tile_id, BOARD_COLS)


def blue_tile_id(local_row: int, col: int) -> int:
    """Convert Blue player-local `(local_row 0..3, col 0..6)` to global `tile_id` (`28..55`)."""
    if not (0 <= local_row < 4 and 0 <= col < BOARD_COLS):
        raise ValueError(f"Blue player-local coordinate out of range: ({local_row}, {col})")
    return (BLUE_ROW_OFFSET + local_row) * BOARD_COLS + col


def tile_id_to_blue_local(tile_id: int) -> tuple[int, int]:
    """Convert Blue global `tile_id` (`28..55`) to player-local `(local_row 0..3, col 0..6)`."""
    if not (BLUE_TILE_OFFSET <= tile_id < BOARD_TILES):
        raise ValueError(f"Blue tile_id out of range 28..55: {tile_id}")
    row, col = divmod(tile_id, BOARD_COLS)
    return (row - BLUE_ROW_OFFSET, col)


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned integer pixel rectangle `(x, y, w, h)`."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> int:
        return self.x + (self.w // 2)

    @property
    def cy(self) -> int:
        return self.y + (self.h // 2)

    def contains(self, px: int | float, py: int | float) -> bool:
        return self.x <= px < self.x2 and self.y <= py < self.y2


@dataclass(slots=True)
class FrameBuffer:
    """Raw RGB24 frame buffer with zero-copy hot-path pixel/ROI accessors."""

    width: int
    height: int
    rgb_bytes: bytes | bytearray
    timestamp_monotonic: float
    frame_seq: int

    def __post_init__(self) -> None:
        expected = self.width * self.height * 3
        if len(self.rgb_bytes) != expected:
            raise ValueError(
                f"FrameBuffer byte length mismatch: got {len(self.rgb_bytes)}, "
                f"expected {expected} for {self.width}x{self.height} RGB24"
            )

    def get_pixel(self, x: int, y: int) -> tuple[int, int, int]:
        """Return `(R, G, B)` at `(x, y)` without copying the frame."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"Pixel ({x}, {y}) outside {self.width}x{self.height}")
        idx = (y * self.width + x) * 3
        buf = self.rgb_bytes
        return (buf[idx], buf[idx + 1], buf[idx + 2])

    def crop_rgb(self, rect: Rect) -> bytes:
        """Return tightly-packed RGB24 bytes for `rect` without PIL allocation."""
        x1 = max(0, rect.x)
        y1 = max(0, rect.y)
        x2 = min(self.width, rect.x2)
        y2 = min(self.height, rect.y2)
        if x2 <= x1 or y2 <= y1:
            return b""
        stride = self.width * 3
        row_len = (x2 - x1) * 3
        mv = memoryview(self.rgb_bytes)
        out = bytearray(row_len * (y2 - y1))
        out_mv = memoryview(out)
        x_off = x1 * 3
        dst = 0
        for row in range(y1, y2):
            src = row * stride + x_off
            out_mv[dst : dst + row_len] = mv[src : src + row_len]
            dst += row_len
        return bytes(out)

    def row_slice(self, y: int, x1: int, x2: int) -> memoryview:
        """Return a zero-copy `memoryview` slice of RGB bytes on scanline `y`, `[x1, x2)`."""
        stride = self.width * 3
        base = y * stride
        return memoryview(self.rgb_bytes)[base + x1 * 3 : base + x2 * 3]

    def to_pil_image(self) -> Any:
        """Convert to a `PIL.Image.Image` (slow path; for debugging/saving snapshots)."""
        from PIL import Image

        return Image.frombytes("RGB", (self.width, self.height), bytes(self.rgb_bytes))


@runtime_checkable
class ScreenCaptureBackend(Protocol):
    """OS-level or virtual screen frame capture backend."""

    @property
    def backend_name(self) -> str: ...

    def capture(self) -> FrameBuffer: ...

    def close(self) -> None: ...


@runtime_checkable
class InputBackend(Protocol):
    """Standard GUI mouse/keyboard event emitter (Win32 SendInput or virtual client)."""

    def move(self, x: int, y: int) -> None: ...

    def click(self, x: int, y: int, button: str = "left") -> None: ...

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.08,
    ) -> None: ...

    def press_key(self, key: str) -> None: ...


@runtime_checkable
class IconClassifierProtocol(Protocol):
    """Optional pluggable icon classifier (e.g. ONNXRuntime for live client assets)."""

    def classify(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        domain: str,
    ) -> tuple[str | None, float]: ...


@dataclass(slots=True)
class ShopSlotView:
    slot: int
    champion_id: str | None
    cost: int
    purchased: bool


@dataclass(slots=True)
class BoardUnitView:
    unit_id: int
    champion_id: str
    star: int
    row: int
    col: int
    items: list[str] = field(default_factory=list)
    hp_ratio: float = 1.0
    mana_ratio: float = 0.0
    team: TeamName = "Blue"
    casting: bool = False
    alive: bool = True
    permanent_stacks: int = 0
    is_summon: bool = False

    @property
    def is_bench(self) -> bool:
        return self.row < 0

    @property
    def bench_slot(self) -> int:
        return self.col if self.row < 0 else -1

    @property
    def tile_id(self) -> int:
        return (self.row * BOARD_COLS + self.col) if self.row >= 0 else -1


@dataclass(slots=True)
class ItemSlotView:
    slot: int
    item_id: str
    is_consumable: bool = False


@dataclass(slots=True)
class ModalChoiceView:
    index: int
    kind: ModalKind
    choice_id: str
    title: str = ""
    available: bool = True


@dataclass(slots=True)
class OpponentScoutView:
    seat_idx: int
    hp: int
    alive: bool
    level: int
    gold_tier: int
    augments: list[str] = field(default_factory=list)
    active_traits: dict[str, int] = field(default_factory=dict)
    units: list[BoardUnitView] = field(default_factory=list)
    is_candidate_opponent: bool = False


@dataclass(slots=True)
class LootOrbView:
    orb_idx: int
    tier: OrbTier
    x: int
    y: int


@dataclass(slots=True)
class CarouselEntityView:
    slot_idx: int
    champion_id: str
    item_id: str
    x: float
    y: float
    angle_rad: float
    available: bool = True


@dataclass(slots=True)
class PlayerViewObservation:
    """Complete Player-View Only observation parsed strictly from a 1080p frame."""

    phase: PhaseName
    stage_round: str
    stage: int
    round_num: int
    prep_remaining_sec: float
    gold: int
    level: int
    xp_to_next: int
    streak: int
    hp: int
    free_rerolls: int
    shop_locked: bool
    shop: list[ShopSlotView]
    board: list[BoardUnitView]
    bench: list[BoardUnitView]
    items: list[ItemSlotView]
    modal_choices: list[ModalChoiceView]
    opponents: list[OpponentScoutView]
    loot_orbs: list[LootOrbView]
    carousel_entities: list[CarouselEntityView]
    little_legend_xy: tuple[float, float] | None
    candidate_opponents_mask: int
    active_traits: dict[str, int]
    placement_if_done: int | None
    frame_seq: int
    timestamp_monotonic: float
    viewed_seat: int = 0
    augments: list[str] = field(default_factory=list)
    occluded: bool = False

    def get_board_unit(self, tile_id: int) -> BoardUnitView | None:
        for u in self.board:
            if u.tile_id == tile_id:
                return u
        return None

    def get_bench_unit(self, bench_slot: int) -> BoardUnitView | None:
        for u in self.bench:
            if u.bench_slot == bench_slot:
                return u
        return None

    def get_item_slot(self, item_slot: int) -> ItemSlotView | None:
        for it in self.items:
            if it.slot == item_slot:
                return it
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CombatFrameObservation:
    """Visual ground-truth snapshot parsed from a live combat 1080p frame."""

    time_sec: float
    active: bool
    winner: WinnerName | None
    units: list[BoardUnitView]
    stage_round: str = ""
    blue_remaining_hp: float | None = None
    red_remaining_hp: float | None = None
    frame_seq: int = 0
    timestamp_monotonic: float = 0.0
    occluded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 10 PLAN §7.2 GUI Action Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BuyShopAction:
    slot: int
    action_type: str = field(default="BuyShop", init=False)


@dataclass(frozen=True, slots=True)
class RefreshShopAction:
    action_type: str = field(default="RefreshShop", init=False)


@dataclass(frozen=True, slots=True)
class BuyXpAction:
    action_type: str = field(default="BuyXp", init=False)


@dataclass(frozen=True, slots=True)
class PickModalChoiceAction:
    index: int
    action_type: str = field(default="PickModalChoice", init=False)


@dataclass(frozen=True, slots=True)
class ToggleShopLockAction:
    action_type: str = field(default="ToggleShopLock", init=False)


@dataclass(frozen=True, slots=True)
class SellSlotAction:
    source_kind: SlotKind
    index: int
    action_type: str = field(default="SellSlot", init=False)


@dataclass(frozen=True, slots=True)
class MoveOrSwapUnitAction:
    src_kind: SlotKind
    src_idx: int
    dst_kind: SlotKind
    dst_idx: int
    action_type: str = field(default="MoveOrSwapUnit", init=False)


@dataclass(frozen=True, slots=True)
class ApplyItemOrConsumableAction:
    item_slot: int
    dst_kind: SlotKind
    dst_idx: int
    action_type: str = field(default="ApplyItemOrConsumable", init=False)


@dataclass(frozen=True, slots=True)
class CollectLootOrbAction:
    orb_idx: int
    x: int
    y: int
    action_type: str = field(default="CollectLootOrb", init=False)


@dataclass(frozen=True, slots=True)
class EndPrepPhaseAction:
    action_type: str = field(default="EndPrepPhase", init=False)


GuiAction = Union[
    BuyShopAction,
    RefreshShopAction,
    BuyXpAction,
    PickModalChoiceAction,
    ToggleShopLockAction,
    SellSlotAction,
    MoveOrSwapUnitAction,
    ApplyItemOrConsumableAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
]


@dataclass(slots=True)
class ActionExecutionResult:
    action: GuiAction
    success: bool
    attempts: int
    readback_verified: bool
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": asdict(self.action),
            "success": self.success,
            "attempts": self.attempts,
            "readback_verified": self.readback_verified,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }
