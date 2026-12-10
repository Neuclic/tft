"""Full 8-player S19 pixel-rendering Virtual 1080p TFT Test Client.

Implements both `ScreenCaptureBackend` and `InputBackend` for Milestone M3 of
`PLAN_v3.0.md` (§8, §11 M3 Items 2 & 4):

- Loads `data/s19_19.1b/` (`champions.json`, `items.json`, `traits_and_augments.json`,
  `macro_rules.json`, `manifest.json`) directly.
- Simulates a complete 8-player S19 match from `1-1` to final elimination/placement:
  shared champion pool `[30, 25, 18, 10, 9]`, level 1..10 shop odds, XP/leveling,
  gold/interest/streaks, 2*/3* auto-combine with clean item merging, recipe-driven
  item crafting, PvE loot orbs, Augment modals (`2-1`, `3-2`, `4-2`), Carousel rounds
  (`1-1`, `2-4`, `3-4`, `4-4`, `5-4`, `6-4`) with rotating ring physics + AI competition,
  official Matchmaking exclusion pool pairing, stage + survivor player damage, and
  champion return to pool on elimination.
- Resolves ALL Seat 0 PvP combats via the REAL Rust `tft_py` simulation engine
  (`compile_matchup_json` + `replay_json`) so combat keyframes, winners, remaining HP,
  and first-cast timestamps come from authentic S19 physics.
- Renders Seat 0's viewed screen into an actual `1920x1080` RGB24 `FrameBuffer`
  conforming 100% to `layout_1080p.py`, using dirty-ROI incremental blits over a
  pre-allocated `bytearray` for `<2ms` frame rendering.
- Controls Seat 0 EXCLUSIVELY via GUI coordinates & hotkeys (`move`, `click`, `drag`,
  `press_key`) with configurable fault injection (`swallowed_click_rate`,
  `occlusion_frame_rate`, `carousel_snipe_enabled`).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import (
    BENCH_SLOTS,
    BLUE_ROW_OFFSET,
    BLUE_TILE_OFFSET,
    BOARD_COLS,
    BOARD_TILES,
    ITEM_SLOTS,
    NUM_SEATS,
    SHOP_SLOTS,
    BoardUnitView,
    CarouselEntityView,
    CombatFrameObservation,
    FrameBuffer,
    ItemSlotView,
    LootOrbView,
    ModalChoiceView,
    OpponentScoutView,
    OrbTier,
    PhaseName,
    PlayerViewObservation,
    Rect,
    ShopSlotView,
    WinnerName,
    blue_tile_id,
    tile_id_to_blue_local,
    tile_id_to_rc,
)
from .tensor_encoder import BUILTIN_CONSUMABLE_IDS
from .layout_1080p import (
    BG_RGB,
    BOARD_HEX_RECTS,
    BENCH_SLOT_RECTS,
    BUY_XP_BUTTON_RECT,
    CANDIDATE_BIT_RECTS,
    CANDIDATE_OFF_RGB,
    CANDIDATE_ON_RGB,
    CAROUSEL_ARENA_RECT,
    CAROUSEL_CENTER_X,
    CAROUSEL_CENTER_Y,
    CAROUSEL_RING_RADIUS,
    COMBAT_HP_SUMMARY_RECT,
    COMBAT_STATUS_RECT,
    DEFAULT_DATA_DIR,
    END_PREP_BUTTON_RECT,
    FREE_REROLLS_RECT,
    GOLD_PIP_OFF_RGB,
    GOLD_PIP_ON_RGB,
    GOLD_RECT,
    HOTKEY_BUY_XP,
    HOTKEY_END_PREP,
    HOTKEY_HOME_BOARD,
    HOTKEY_REFRESH,
    HOTKEY_SCOUT_NEXT,
    HOTKEY_SCOUT_PREV,
    HOTKEY_SELL,
    CASTING_HALO_RGB,
    HP_BLUE_FILL_RGB,
    HP_RED_FILL_RGB,
    HP_TRACK_RGB,
    ITEM_SLOT_RECTS,
    LEVEL_RECT,
    LOCK_SHOP_BUTTON_RECT,
    LOOT_ORB_ANCHORS,
    LOOT_ORB_RADIUS,
    MANA_FILL_RGB,
    MANA_TRACK_RGB,
    MAX_TRAIT_ROWS,
    OWN_AUGMENT_RECTS,
    PANEL_BG_RGB,
    PANEL_BORDER_RGB,
    PATCH_AUGMENT_RGB,
    PATCH_TRAIT_RGB,
    PHASE_BANNER_RECT,
    PHASE_BG_COLORS,
    PLACEMENT_BANNER_RECT,
    PLAYER_HP_RECT,
    REFRESH_BUTTON_RECT,
    SCOUT_HEADER_RECT,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SEAT_SCOUT_HOTKEYS,
    SELL_ZONE_RECT,
    SHOP_CARD_RECTS,
    SHOP_LOCKED_RGB,
    SHOP_LOCK_INDICATOR_RECT,
    SHOP_UNLOCKED_RGB,
    STAGE_ROUND_RECT,
    STREAK_RECT,
    TEAM_BLUE_BORDER_RGB,
    TEAM_RED_BORDER_RGB,
    TEXT_CYAN_RGB,
    TEXT_GOLD_RGB,
    TEXT_GREEN_RGB,
    TEXT_WHITE_RGB,
    TIMER_RECT,
    TRAIT_ROW_RECTS,
    VIEWED_SEAT_RECT,
    XP_TO_NEXT_RECT,
    S19Registry,
    draw_5x7_text,
    draw_border,
    draw_id_patch,
    fill_rect,
    hit_test_bench_slot,
    hit_test_board_tile,
    hit_test_item_slot,
    hit_test_loot_orb,
    hit_test_modal_slot,
    hit_test_rail_seat,
    hit_test_shop_slot,
    new_blank_frame_buffer,
    render_carousel_entity,
    render_hud_anchors,
    render_item_slot,
    render_little_legend,
    render_loot_orb,
    render_observation_frame,
    render_occlusion_overlay,
    render_rail_card,
    render_shop_card,
    render_unit_cell,
)

# Ensure `tft_py` is importable from crates/tft-py/python
_TFT_PY_DIR = Path(__file__).resolve().parents[2] / "crates" / "tft-py" / "python"
if str(_TFT_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_TFT_PY_DIR))

import tft_py  # noqa: E402


# ---------------------------------------------------------------------------
# S19 Static Game Data Loader (Cached per data_dir)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoundSpec:
    stage_round: str
    stage: int
    round_num: int
    kind: str  # "Carousel" | "Pve" | "Pvp" | "AugmentPvp"
    has_augment: bool
    has_carousel: bool


class S19GameData:
    """Authoritative S19 rules, champions, items, recipes, traits, and augments."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.registry = S19Registry.load(self.data_dir)

        manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.set_id: str = str(manifest.get("set_id", "S19"))
        self.patch: str = str(manifest.get("patch", "19.1b"))

        raw_champs: list[dict[str, Any]] = json.loads(
            (self.data_dir / "champions.json").read_text(encoding="utf-8")
        )
        self.champions: dict[str, dict[str, Any]] = {}
        self.champions_by_cost: dict[int, list[str]] = {c: [] for c in range(1, 6)}
        for ch in sorted(raw_champs, key=lambda x: x["id"]):
            cid = str(ch["id"])
            cost = int(ch["cost"])
            self.champions[cid] = ch
            if 1 <= cost <= 5 and not ch.get("is_summon", False):
                self.champions_by_cost[cost].append(cid)

        raw_items: list[dict[str, Any]] = json.loads(
            (self.data_dir / "items.json").read_text(encoding="utf-8")
        )
        self.items: dict[str, dict[str, Any]] = {}
        self.components: list[str] = []
        self.standard_components: list[str] = []
        self.completed_items: list[str] = []
        self.artifact_items: list[str] = []
        self.radiant_items: list[str] = []
        self.emblem_items: list[str] = []
        self.unique_items: set[str] = set()
        self.recipes: dict[tuple[str, str], str] = {}
        self.item_grants_trait: dict[str, str] = {}
        for it in raw_items:
            iid = str(it["id"])
            self.items[iid] = it
            cat = str(it.get("category", ""))
            if it.get("unique", False):
                self.unique_items.add(iid)
            if it.get("grants_trait"):
                self.item_grants_trait[iid] = str(it["grants_trait"])
            if cat == "Component":
                self.components.append(iid)
                if iid not in ("TFT_Item_Spatula", "DA_Component_Spatula", "DA_Component_FryingPan"):
                    self.standard_components.append(iid)
            elif cat == "Completed":
                self.completed_items.append(iid)
            elif cat == "Artifact":
                self.artifact_items.append(iid)
            elif cat == "Radiant":
                self.radiant_items.append(iid)
            elif cat == "Emblem":
                self.emblem_items.append(iid)
            rec = it.get("recipe")
            if rec and len(rec) == 2:
                pair = tuple(sorted((str(rec[0]), str(rec[1]))))
                self.recipes[pair] = iid

        # Ensure canonical built-in consumable IDs exist in `self.items` even on `s19_live` packs
        for cid in BUILTIN_CONSUMABLE_IDS:
            if cid not in self.items:
                self.items[cid] = {
                    "id": cid,
                    "name": cid,
                    "category": "Consumable",
                    "unique": False,
                    "recipe": None,
                    "grants_trait": None,
                    "modifiers": [],
                    "triggers": [],
                    "interceptors": [],
                }

        raw_ta: dict[str, Any] = json.loads(
            (self.data_dir / "traits_and_augments.json").read_text(encoding="utf-8")
        )
        self.traits: dict[str, dict[str, Any]] = {
            str(t["id"]): t for t in raw_ta.get("traits", [])
        }
        self.trait_breakpoints: dict[str, list[int]] = {
            tid: sorted(int(bp["min_units"]) for bp in t.get("breakpoints", []))
            for tid, t in self.traits.items()
        }
        self.augments: dict[str, dict[str, Any]] = {
            str(a["id"]): a for a in raw_ta.get("augments", [])
        }
        self.augment_ids_by_tier: dict[str, list[str]] = {
            "Silver": [],
            "Gold": [],
            "Prismatic": [],
        }
        for aid, adef in sorted(self.augments.items()):
            tier = str(adef.get("tier", "Gold"))
            self.augment_ids_by_tier.setdefault(tier, []).append(aid)

        macro = json.loads((self.data_dir / "macro_rules.json").read_text(encoding="utf-8"))
        self.pool_sizes: list[int] = [int(x) for x in macro["pool_sizes"]]
        self.shop_odds: dict[int, list[float]] = {
            int(lvl): [float(p) for p in probs]
            for lvl, probs in macro["shop_odds"].items()
        }
        self.xp_to_next: dict[int, int] = {
            int(lvl): int(xp) for lvl, xp in macro["xp_to_next_level"].items()
        }
        self.streak_gold: list[tuple[int, int, int]] = [
            (int(s["min_streak"]), int(s["max_streak"]), int(s["bonus_gold"]))
            for s in macro["streak_gold"]
        ]
        self.stage_damage: dict[int, int] = {}
        self.stage_damage_default: int = 15
        for k, v in macro["stage_player_damage"].items():
            ks = str(k)
            if ks.endswith("+"):
                self.stage_damage_default = int(v)
            else:
                self.stage_damage[int(ks)] = int(v)

        self.timeline: list[RoundSpec] = self._build_full_timeline(macro["round_timeline"])

    def _build_full_timeline(self, raw_timeline: list[dict[str, Any]]) -> list[RoundSpec]:
        by_sr: dict[str, RoundSpec] = {}
        for entry in raw_timeline:
            sr = str(entry["stage_round"])
            by_sr[sr] = RoundSpec(
                stage_round=sr,
                stage=int(entry["stage"]),
                round_num=int(entry["round"]),
                kind=str(entry["kind"]),
                has_augment=bool(entry.get("has_augment", False)),
                has_carousel=bool(entry.get("has_carousel", False)),
            )

        out: list[RoundSpec] = []
        # Stage 1: 1-1..1-4
        for r in range(1, 5):
            sr = f"1-{r}"
            out.append(
                by_sr.get(
                    sr,
                    RoundSpec(
                        stage_round=sr,
                        stage=1,
                        round_num=r,
                        kind="Carousel" if r == 1 else "Pve",
                        has_augment=False,
                        has_carousel=(r == 1),
                    ),
                )
            )
        # Stages 2..9: 7 rounds each (r=4 Carousel, r=7 PvE, augments at 2-1, 3-2, 4-2)
        for st in range(2, 10):
            for r in range(1, 8):
                sr = f"{st}-{r}"
                if sr in by_sr:
                    out.append(by_sr[sr])
                else:
                    if r == 4:
                        kind = "Carousel"
                    elif r == 7:
                        kind = "Pve"
                    else:
                        kind = "Pvp"
                    out.append(
                        RoundSpec(
                            stage_round=sr,
                            stage=st,
                            round_num=r,
                            kind=kind,
                            has_augment=False,
                            has_carousel=(r == 4),
                        )
                    )
        return out

    def craft_result(self, item_a: str, item_b: str) -> str | None:
        pair = (item_a, item_b) if item_a <= item_b else (item_b, item_a)
        return self.recipes.get(pair)

    def is_component(self, item_id: str) -> bool:
        it = self.items.get(item_id)
        return it is not None and it.get("category") == "Component"

    def stage_base_damage(self, stage: int) -> int:
        if stage <= 1:
            return 0
        return self.stage_damage.get(stage, self.stage_damage_default)

    def streak_bonus(self, streak: int) -> int:
        mag = abs(streak)
        for lo, hi, bonus in self.streak_gold:
            if lo <= mag <= hi:
                return bonus
        return 0

    def champ_sell_value(self, champion_id: str, star: int) -> int:
        cost = int(self.champions[champion_id]["cost"])
        if star <= 1:
            return cost
        if star == 2:
            return max(1, cost * 3 - (0 if cost == 1 else 1))
        return max(1, cost * 9 - (0 if cost == 1 else 1))


_GAME_DATA_CACHE: dict[Path, S19GameData] = {}


def load_s19_game_data(data_dir: str | Path | None = None) -> S19GameData:
    path = (Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR).resolve()
    cached = _GAME_DATA_CACHE.get(path)
    if cached is None:
        cached = S19GameData(path)
        _GAME_DATA_CACHE[path] = cached
    return cached


# ---------------------------------------------------------------------------
# Internal 8-Player Match Entities
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class UnitEntity:
    uid: int  # 0..63 per seat for 6-bit pixel meta encoding
    champion_id: str
    star: int = 1
    items: list[str] = field(default_factory=list)
    permanent_stacks: int = 0


@dataclass(slots=True)
class InternalLootOrb:
    orb_idx: int
    tier: OrbTier
    x: int
    y: int
    gold: int = 0
    items: list[str] = field(default_factory=list)
    champions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CarouselEntityInternal:
    slot_idx: int
    champion_id: str
    item_id: str
    angle_rad: float
    available: bool = True

    @property
    def xy(self) -> tuple[float, float]:
        return (
            CAROUSEL_CENTER_X + CAROUSEL_RING_RADIUS * math.cos(self.angle_rad),
            CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS * math.sin(self.angle_rad),
        )


@dataclass(slots=True)
class PlayerSeat:
    seat_idx: int
    hp: int = 100
    alive: bool = True
    placement: int | None = None
    gold: int = 0
    level: int = 1
    xp: int = 0
    streak: int = 0
    free_rerolls: int = 0
    shop_locked: bool = False
    max_interest: int = 5
    bonus_xp_per_buy: int = 0
    prismatic_ticket: bool = False
    trade_sector: bool = False
    next_uid: int = 0
    shop: list[ShopSlotView] = field(default_factory=list)
    # Global Blue board tile_id (28..55) -> UnitEntity
    board: dict[int, UnitEntity] = field(default_factory=dict)
    # Bench slot (0..8) -> UnitEntity
    bench: dict[int, UnitEntity] = field(default_factory=dict)
    # Item slot (0..14) -> item_id
    items: dict[int, str] = field(default_factory=dict)
    deferred_next_round_items: list[str] = field(default_factory=list)
    augments: list[str] = field(default_factory=list)
    modal_choices: list[ModalChoiceView] = field(default_factory=list)
    loot_orbs: list[InternalLootOrb] = field(default_factory=list)
    recent_opponents: list[int] = field(default_factory=list)

    def alloc_uid(self) -> int:
        used = {u.uid for u in self.board.values()} | {u.uid for u in self.bench.values()}
        for _ in range(64):
            cand = self.next_uid & 0x3F
            self.next_uid = (self.next_uid + 1) & 0x3F
            if cand not in used:
                return cand
        return self.next_uid & 0x3F

    def team_size_cap(self) -> int:
        bonus = sum(
            1
            for u in self.board.values()
            for it in u.items
            if it == "TFT_Item_ForceOfNature"
        )
        return self.level + bonus

    def first_free_bench_slot(self) -> int | None:
        for s in range(BENCH_SLOTS):
            if s not in self.bench:
                return s
        return None

    def first_free_item_slot(self) -> int | None:
        for s in range(ITEM_SLOTS):
            if s not in self.items:
                return s
        return None

    def add_item_to_inventory(self, item_id: str) -> bool:
        slot = self.first_free_item_slot()
        if slot is None:
            return False
        self.items[slot] = item_id
        return True


class SharedChampionPool:
    """Exact S19 shared champion bag `[30, 25, 18, 10, 9]`."""

    def __init__(self, data: S19GameData) -> None:
        self._data = data
        self.counts: dict[str, int] = {}
        for cid, ch in data.champions.items():
            cost = int(ch["cost"])
            if not ch.get("is_summon", False) and 1 <= cost <= len(data.pool_sizes):
                self.counts[cid] = data.pool_sizes[cost - 1]
            else:
                self.counts[cid] = 0

    def draw_one(self, level: int, rng: random.Random) -> str | None:
        odds = self._data.shop_odds.get(max(1, min(10, level)), self._data.shop_odds[1])
        r = rng.random()
        acc = 0.0
        chosen_cost = 1
        for idx, p in enumerate(odds):
            acc += p
            if r <= acc:
                chosen_cost = idx + 1
                break

        # Try chosen cost first, then nearby costs if depleted
        cost_order = [chosen_cost] + [c for c in range(1, 6) if c != chosen_cost]
        for cost in cost_order:
            cands = self._data.champions_by_cost[cost]
            total = sum(self.counts[c] for c in cands)
            if total <= 0:
                continue
            pick = rng.randrange(total)
            running = 0
            for cid in cands:
                cnt = self.counts[cid]
                if cnt <= 0:
                    continue
                running += cnt
                if pick < running:
                    self.counts[cid] -= 1
                    return cid
        return None

    def draw_of_cost(self, cost: int, rng: random.Random) -> str | None:
        cands = self._data.champions_by_cost.get(cost, [])
        total = sum(self.counts[c] for c in cands)
        if total <= 0:
            return self.draw_one(min(10, cost + 2), rng)
        pick = rng.randrange(total)
        running = 0
        for cid in cands:
            cnt = self.counts[cid]
            if cnt <= 0:
                continue
            running += cnt
            if pick < running:
                self.counts[cid] -= 1
                return cid
        return None

    def take_duplicator_copy(self, champion_id: str) -> bool:
        """Draw 1 copy for Champion Duplicator (allows super-draw when pool reaches 0)."""
        if champion_id not in self._data.champions:
            return False
        if self.counts.get(champion_id, 0) > 0:
            self.counts[champion_id] -= 1
        return True

    def return_copies(self, champion_id: str, copies: int) -> None:
        if champion_id in self.counts:
            ch = self._data.champions[champion_id]
            cost = int(ch["cost"])
            if not ch.get("is_summon", False) and 1 <= cost <= len(self._data.pool_sizes):
                cap = self._data.pool_sizes[cost - 1]
                self.counts[champion_id] = min(cap, self.counts[champion_id] + copies)


# ---------------------------------------------------------------------------
# Official TFT Matchmaking Exclusion Pool Helper
# ---------------------------------------------------------------------------


def exclusion_window_size(alive_count: int) -> int:
    """Official TFT opponent exclusion window based on number of alive players."""
    if alive_count >= 8:
        return 4
    if alive_count == 7:
        return 3
    if alive_count == 6:
        return 2
    if alive_count >= 3:
        return 1
    return 0


def compute_candidate_opponents(seat: PlayerSeat, alive_seats: list[int]) -> list[int]:
    """Return candidate opponent seat indices for `seat` under official exclusion rules."""
    others = [s for s in alive_seats if s != seat.seat_idx]
    if not others:
        return []
    win = exclusion_window_size(len(alive_seats))
    excluded = set(seat.recent_opponents[-win:]) if win > 0 else set()
    cands = [s for s in others if s not in excluded]
    return cands if cands else others


# ---------------------------------------------------------------------------
# Virtual 1080p TFT Test Client
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CombatPlaybackState:
    combat_seed: int
    stage_round: str
    stage: int
    opponent_seat: int
    is_ghost: bool
    matchup_dict: dict[str, Any]
    replay_dict: dict[str, Any]
    keyframes: list[CombatFrameObservation]
    winner: WinnerName
    surviving_non_summon_count: tuple[int, int]
    blue_remaining_hp: float
    red_remaining_hp: float
    duration_sec: float
    cursor: int = 0
    finished_presented: bool = False


class VirtualTftClient:
    """Full 8-player S19 GUI-only virtual 1080p TFT client with real `tft_py` combat.

    Implements both `ScreenCaptureBackend` and `InputBackend`.
    """

    def __init__(
        self,
        seed: int = 2026,
        data_dir: str | Path | None = None,
        swallowed_click_rate: float = 0.08,
        occlusion_frame_rate: float = 0.04,
        carousel_snipe_enabled: bool = True,
        combat_keyframe_stride: int = 30,
        max_consecutive_swallows: int = 1,
        strict_tft_py: bool = True,
        copy_frame_bytes: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.data = load_s19_game_data(data_dir)
        self.registry = self.data.registry
        self.swallowed_click_rate = max(0.0, min(0.5, float(swallowed_click_rate)))
        self.occlusion_frame_rate = max(0.0, min(0.5, float(occlusion_frame_rate)))
        self.carousel_snipe_enabled = bool(carousel_snipe_enabled)
        self.combat_keyframe_stride = max(1, int(combat_keyframe_stride))
        self.max_consecutive_swallows = max(0, int(max_consecutive_swallows))
        self.strict_tft_py = bool(strict_tft_py)
        self.copy_frame_bytes = bool(copy_frame_bytes)

        self._rng = random.Random(self.seed)
        self._fault_rng = random.Random(self.seed ^ 0x5A17_F00D)
        self._frame_buf = new_blank_frame_buffer()
        self._frame_seq = 0
        self._sim_clock = 100.0
        self._cursor_xy: tuple[int, int] = (960, 540)
        self._closed = False

        # Dirty-ROI incremental render cache
        self._full_redraw_needed = True
        self._last_rendered_obs: PlayerViewObservation | None = None
        self._last_rendered_combat: CombatFrameObservation | None = None
        self._last_capture_occluded = False

        # Fault & telemetry counters
        self.faults_swallowed_clicks = 0
        self.faults_occlusion_frames = 0
        self.carousel_snipes_triggered = 0
        self.seat0_pvp_combats_simulated = 0
        self.capture_calls = 0
        self.render_ms_total = 0.0
        self._consecutive_swallows = 0
        self._consecutive_occlusions = 0

        # Game state initialized via reset()
        self.pool = SharedChampionPool(self.data)
        self.seats: list[PlayerSeat] = []
        self.round_idx: int = 0
        self.phase: PhaseName = "carousel"
        self.prep_remaining_sec: float = 30.0
        self.viewed_seat: int = 0
        self.carousel_entities: list[CarouselEntityInternal] = []
        self.little_legend_xy: tuple[float, float] | None = None
        self._ll_target_xy: tuple[float, float] | None = None
        self._carousel_omega: float = 0.52  # rad/sec (~30 deg/s)
        self._carousel_ll_speed: float = 440.0  # px/sec
        self._carousel_elapsed: float = 0.0
        self._carousel_snipe_done: bool = False
        self._carousel_ai_snipe_timer: float = 0.25
        self._carousel_seat0_picked: bool = False
        self._combat_state: CombatPlaybackState | None = None
        self._last_combat_matchup_seed: int = 0
        self._augment_tier_schedule: list[str] = ["Gold", "Gold", "Prismatic"]

        self.reset(self.seed)

    # -----------------------------------------------------------------------
    # ScreenCaptureBackend Protocol
    # -----------------------------------------------------------------------

    @property
    def backend_name(self) -> str:
        return "virtual_1080p"

    def close(self) -> None:
        self._closed = True

    def capture(self) -> FrameBuffer:
        """Render Seat 0's current 1080p view and return an immutable RGB24 FrameBuffer."""
        t0 = time.perf_counter()
        self.capture_calls += 1
        self._frame_seq += 1

        # Advance time slightly so carousel/combat frames have realistic monotonic deltas
        if self.phase == "carousel":
            self._step_carousel_physics(dt=0.04)
            self._sim_clock += 0.04
        elif self.phase == "combat":
            self._sim_clock += 0.033
        else:
            self._sim_clock += 0.01

        # Decide transient occlusion injection (prep phase only, never back-to-back)
        occluded = False
        if (
            self.phase == "prep"
            and self.occlusion_frame_rate > 0.0
            and self._consecutive_occlusions == 0
            and self._frame_seq > 1
            and self._fault_rng.random() < self.occlusion_frame_rate
        ):
            occluded = True
            self._consecutive_occlusions += 1
            self.faults_occlusion_frames += 1
        else:
            self._consecutive_occlusions = 0

        self._last_capture_occluded = occluded

        combat_obs: CombatFrameObservation | None = None
        if self.phase == "combat" and self._combat_state is not None:
            cs = self._combat_state
            if cs.cursor < len(cs.keyframes):
                combat_obs = cs.keyframes[cs.cursor]
                combat_obs.frame_seq = self._frame_seq
                combat_obs.timestamp_monotonic = self._sim_clock
                cs.cursor += 1
                if cs.cursor >= len(cs.keyframes):
                    cs.finished_presented = True
            else:
                combat_obs = cs.keyframes[-1]
                combat_obs.frame_seq = self._frame_seq
                combat_obs.timestamp_monotonic = self._sim_clock
                cs.finished_presented = True

        obs = self._build_current_observation(occluded=occluded, combat_obs=combat_obs)
        fb = self._render_fast(obs, combat_obs=combat_obs)
        self.render_ms_total += (time.perf_counter() - t0) * 1000.0
        return fb

    # -----------------------------------------------------------------------
    # InputBackend Protocol (GUI-Only Control of Seat 0!)
    # -----------------------------------------------------------------------

    def move(self, x: int, y: int) -> None:
        self._cursor_xy = (int(x), int(y))

    def click(self, x: int, y: int, button: str = "left") -> None:
        ix, iy = int(x), int(y)
        self._cursor_xy = (ix, iy)
        if self.phase == "gameover":
            return

        # Carousel right/left click steers the Little Legend
        if self.phase == "carousel":
            cx = max(CAROUSEL_ARENA_RECT.x + 12, min(CAROUSEL_ARENA_RECT.x2 - 12, ix))
            cy = max(CAROUSEL_ARENA_RECT.y + 12, min(CAROUSEL_ARENA_RECT.y2 - 12, iy))
            self._ll_target_xy = (float(cx), float(cy))
            self._step_carousel_physics(dt=0.06)
            return

        if self.phase == "combat":
            # Clicking on combat screen after final frame lets runner advance post-combat
            if self._combat_state is not None and self._combat_state.finished_presented:
                self.advance_post_combat()
            return

        # Prep phase fault injection: swallowed click
        if self._maybe_swallow_input():
            return

        seat0 = self.seats[0]

        # Modal overlay captures all clicks while open
        if seat0.modal_choices:
            m_idx = hit_test_modal_slot(ix, iy)
            if m_idx is not None:
                self._pick_modal_choice(seat0, m_idx)
            return

        # Right player rail: switch viewed seat (scouting)
        rail_seat = hit_test_rail_seat(ix, iy)
        if rail_seat is not None:
            if rail_seat == 0 or self.seats[rail_seat].alive:
                self.viewed_seat = rail_seat
            return

        # End prep button
        if END_PREP_BUTTON_RECT.contains(ix, iy):
            self._end_prep_phase()
            return

        # Bottom HUD buttons (always accessible as in TFT)
        if BUY_XP_BUTTON_RECT.contains(ix, iy):
            self._buy_xp(seat0)
            return

        if REFRESH_BUTTON_RECT.contains(ix, iy):
            self._refresh_shop(seat0)
            return

        if LOCK_SHOP_BUTTON_RECT.contains(ix, iy):
            seat0.shop_locked = not seat0.shop_locked
            return

        shop_slot = hit_test_shop_slot(ix, iy)
        if shop_slot is not None:
            self._buy_shop_slot(seat0, shop_slot)
            return

        # Home board loot orb pickup (left or right click)
        if self.viewed_seat == 0 and seat0.loot_orbs:
            orb_idx = hit_test_loot_orb(ix, iy)
            if orb_idx is not None:
                self._collect_loot_orb(seat0, orb_idx)
                return

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_sec: float = 0.08,
    ) -> None:
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        self._cursor_xy = (ix2, iy2)
        if self.phase != "prep":
            return
        if self._maybe_swallow_input():
            return

        seat0 = self.seats[0]
        if seat0.modal_choices or self.viewed_seat != 0:
            return

        # 1. Item drag from inventory -> board or bench unit
        src_item_slot = hit_test_item_slot(ix1, iy1)
        if src_item_slot is not None:
            dst_tile = hit_test_board_tile(ix2, iy2)
            if dst_tile is not None and BLUE_TILE_OFFSET <= dst_tile < BOARD_TILES:
                unit = seat0.board.get(dst_tile)
                if unit is not None:
                    self._apply_item_to_unit(seat0, src_item_slot, unit)
                return
            dst_bench = hit_test_bench_slot(ix2, iy2)
            if dst_bench is not None:
                unit = seat0.bench.get(dst_bench)
                if unit is not None:
                    self._apply_item_to_unit(seat0, src_item_slot, unit)
                return
            return

        # 2. Unit drag from board/bench -> sell zone or board/bench
        src_kind: str | None = None
        src_idx: int = -1
        src_tile = hit_test_board_tile(ix1, iy1)
        if src_tile is not None and BLUE_TILE_OFFSET <= src_tile < BOARD_TILES:
            if src_tile in seat0.board:
                src_kind = "board"
                src_idx = src_tile
        else:
            src_bench = hit_test_bench_slot(ix1, iy1)
            if src_bench is not None and src_bench in seat0.bench:
                src_kind = "bench"
                src_idx = src_bench

        if src_kind is None:
            return

        if SELL_ZONE_RECT.contains(ix2, iy2):
            self._sell_unit(seat0, src_kind, src_idx)
            return

        dst_tile = hit_test_board_tile(ix2, iy2)
        if dst_tile is not None and BLUE_TILE_OFFSET <= dst_tile < BOARD_TILES:
            self._move_or_swap_unit(seat0, src_kind, src_idx, "board", dst_tile)
            return

        dst_bench = hit_test_bench_slot(ix2, iy2)
        if dst_bench is not None:
            self._move_or_swap_unit(seat0, src_kind, src_idx, "bench", dst_bench)
            return

    def press_key(self, key: str) -> None:
        k = key.strip().lower()
        if self.phase == "gameover":
            return

        if self.phase == "combat":
            if k in (HOTKEY_END_PREP, "enter", "space") and self._combat_state is not None:
                if self._combat_state.finished_presented:
                    self.advance_post_combat()
            return

        if self.phase != "prep":
            return

        if self._maybe_swallow_input():
            return

        seat0 = self.seats[0]

        # Scouting hotkeys work even during prep
        if k == HOTKEY_HOME_BOARD:
            self.viewed_seat = 0
            return
        if k in SEAT_SCOUT_HOTKEYS[1:]:
            target_seat = int(k)
            if 1 <= target_seat < NUM_SEATS and self.seats[target_seat].alive:
                self.viewed_seat = target_seat
            return
        if k == HOTKEY_SCOUT_NEXT:
            self._cycle_viewed_seat(+1)
            return
        if k == HOTKEY_SCOUT_PREV:
            self._cycle_viewed_seat(-1)
            return

        if seat0.modal_choices:
            return

        if k == HOTKEY_REFRESH:
            self._refresh_shop(seat0)
        elif k == HOTKEY_BUY_XP:
            self._buy_xp(seat0)
        elif k == HOTKEY_SELL and self.viewed_seat == 0:
            cx, cy = self._cursor_xy
            bt = hit_test_board_tile(cx, cy)
            if bt is not None and bt in seat0.board:
                self._sell_unit(seat0, "board", bt)
            else:
                bs = hit_test_bench_slot(cx, cy)
                if bs is not None and bs in seat0.bench:
                    self._sell_unit(seat0, "bench", bs)
        elif k in (HOTKEY_END_PREP, "enter"):
            self._end_prep_phase()

    # -----------------------------------------------------------------------
    # Match Lifecycle Control
    # -----------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Start a fresh 8-player S19 match at Stage 1-1 Carousel."""
        if seed is not None:
            self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._fault_rng = random.Random(self.seed ^ 0x5A17_F00D)
        self._consecutive_swallows = 0
        self._consecutive_occlusions = 0
        self._full_redraw_needed = True
        self._last_rendered_obs = None
        self._last_rendered_combat = None
        self._combat_state = None
        self.viewed_seat = 0
        self.round_idx = 0

        self.pool = SharedChampionPool(self.data)
        self.seats = [PlayerSeat(seat_idx=i) for i in range(NUM_SEATS)]
        for s in self.seats:
            s.shop = [ShopSlotView(i, None, 0, True) for i in range(SHOP_SLOTS)]

        # Deterministic per-game augment tier schedule
        schedules = [
            ["Silver", "Gold", "Gold"],
            ["Gold", "Gold", "Prismatic"],
            ["Gold", "Prismatic", "Gold"],
            ["Silver", "Gold", "Prismatic"],
        ]
        self._augment_tier_schedule = list(self._rng.choice(schedules))

        self._enter_round(0)

    @property
    def current_round_spec(self) -> RoundSpec:
        idx = min(self.round_idx, len(self.data.timeline) - 1)
        return self.data.timeline[idx]

    @property
    def is_game_over(self) -> bool:
        return self.phase == "gameover"

    @property
    def placement(self) -> int | None:
        return self.seats[0].placement

    def get_last_combat_ground_truth_meta(self) -> dict[str, Any] | None:
        """Test/verification metadata for the latest Seat-0 combat (NOT used by bot!)."""
        cs = self._combat_state
        if cs is None:
            return None
        return {
            "combat_seed": cs.combat_seed,
            "stage_round": cs.stage_round,
            "stage": cs.stage,
            "opponent_seat": cs.opponent_seat,
            "is_ghost": cs.is_ghost,
            "winner": cs.winner,
            "duration_sec": cs.duration_sec,
            "surviving_non_summon_count": list(cs.surviving_non_summon_count),
            "blue_remaining_hp": cs.blue_remaining_hp,
            "red_remaining_hp": cs.red_remaining_hp,
        }

    def advance_post_combat(self) -> None:
        """Finish active combat phase, apply HP damage/eliminations, and start next round."""
        if self.phase != "combat" or self._combat_state is None:
            return
        cs = self._combat_state
        self._resolve_post_combat_damage_and_advance(cs)

    # -----------------------------------------------------------------------
    # Round Progression (Carousel, PvE, Prep, PvP)
    # -----------------------------------------------------------------------

    def _enter_round(self, r_idx: int) -> None:
        self.round_idx = r_idx
        spec = self.current_round_spec
        self.viewed_seat = 0
        self._combat_state = None
        self._full_redraw_needed = True

        if spec.has_carousel:
            self._start_carousel(spec)
            return

        self.phase = "prep"
        self.prep_remaining_sec = 28.0 if spec.stage >= 2 else 20.0

        # Per-round income, auto-XP, shop refresh, augments, and AI turns
        for seat in self.seats:
            if not seat.alive:
                continue

            if seat.deferred_next_round_items:
                pending_reusables = list(seat.deferred_next_round_items)
                seat.deferred_next_round_items.clear()
                for rid in pending_reusables:
                    seat.add_item_to_inventory(rid)

            # Auto-XP (+2 every round starting 1-2)
            if spec.stage > 1 or spec.round_num >= 2:
                self._grant_xp(seat, 2)

            # Passive income + interest + streak bonus
            if spec.stage == 1:
                passive = 2 if spec.round_num == 2 else (3 if spec.round_num == 3 else 4)
                seat.gold += passive
            else:
                interest = min(seat.max_interest, seat.gold // 10)
                streak_gold = self.data.streak_bonus(seat.streak)
                seat.gold += 5 + interest + streak_gold

            if seat.trade_sector:
                seat.free_rerolls += 1

            # Roll fresh shop unless locked
            if seat.shop_locked:
                seat.shop_locked = False
            else:
                self._roll_shop(seat)

            # Augment modal offer on 2-1, 3-2, 4-2
            if spec.has_augment and len(seat.augments) < 3:
                aug_idx = len(seat.augments)
                tier = self._augment_tier_schedule[min(aug_idx, len(self._augment_tier_schedule) - 1)]
                offers = self._sample_augment_offers(seat, tier)
                seat.modal_choices = [
                    ModalChoiceView(
                        index=i,
                        kind="augment",
                        choice_id=aid,
                        title=str(self.data.augments[aid].get("name", aid)),
                        available=True,
                    )
                    for i, aid in enumerate(offers)
                ]

        # Spawn PvE opening loot orbs for Stage 1-2..1-4 so early game builds boards quickly
        if spec.kind == "Pve" and spec.stage == 1:
            self._spawn_pve_loot(spec)

        # AI seats (1..7) execute their prep decisions now so AutoScout sees final boards!
        for seat in self.seats[1:]:
            if seat.alive:
                self._run_ai_prep_turn(seat, spec)

    def _start_carousel(self, spec: RoundSpec) -> None:
        self.phase = "carousel"
        self.viewed_seat = 0
        self._carousel_elapsed = 0.0
        self._carousel_snipe_done = False
        self._carousel_seat0_picked = False
        self._carousel_ai_snipe_timer = 0.22
        self.little_legend_xy = (float(CAROUSEL_CENTER_X), float(CAROUSEL_CENTER_Y + CAROUSEL_RING_RADIUS + 46))
        self._ll_target_xy = None

        # Determine carousel champion cost mix by stage
        if spec.stage == 1:
            cost_choices = [1] * 9
        elif spec.stage == 2:
            cost_choices = [1, 1, 2, 2, 2, 3, 3, 3, 2]
        elif spec.stage == 3:
            cost_choices = [2, 2, 3, 3, 3, 4, 4, 3, 2]
        elif spec.stage == 4:
            cost_choices = [3, 3, 4, 4, 4, 4, 5, 3, 4]
        else:
            cost_choices = [4, 4, 4, 5, 5, 5, 4, 5, 4]

        self.carousel_entities = []
        n_ent = 9
        base_angle = self._rng.uniform(0.0, 2.0 * math.pi)
        for i in range(n_ent):
            cid = self.pool.draw_of_cost(cost_choices[i], self._rng)
            if cid is None:
                cid = self.data.champions_by_cost[1][0]
            if spec.stage >= 5:
                iid = self._rng.choice(self.data.completed_items)
            else:
                iid = self._rng.choice(self.data.standard_components)
            angle = (base_angle + i * (2.0 * math.pi / n_ent)) % (2.0 * math.pi)
            self.carousel_entities.append(
                CarouselEntityInternal(
                    slot_idx=i,
                    champion_id=cid,
                    item_id=iid,
                    angle_rad=angle,
                    available=True,
                )
            )
        self._full_redraw_needed = True

    def _step_carousel_physics(self, dt: float) -> None:
        if self.phase != "carousel" or self._carousel_seat0_picked:
            return
        self._carousel_elapsed += dt

        # Rotate all carousel entities around the ring
        for ent in self.carousel_entities:
            if ent.available:
                ent.angle_rad = (ent.angle_rad + self._carousel_omega * dt) % (2.0 * math.pi)

        # Move Seat 0's Little Legend toward last right-click target
        if self.little_legend_xy is not None and self._ll_target_xy is not None:
            lx, ly = self.little_legend_xy
            tx, ty = self._ll_target_xy
            dx = tx - lx
            dy = ty - ly
            dist = math.hypot(dx, dy)
            step = self._carousel_ll_speed * dt
            if dist <= step or dist < 1e-6:
                lx, ly = tx, ty
            else:
                lx += (dx / dist) * step
                ly += (dy / dist) * step
            self.little_legend_xy = (lx, ly)

        # Fault injection: AI opponent snipes the entity closest to Seat 0's target once!
        if (
            self.carousel_snipe_enabled
            and not self._carousel_snipe_done
            and self._ll_target_xy is not None
            and self._carousel_elapsed >= self._carousel_ai_snipe_timer
        ):
            avail = [e for e in self.carousel_entities if e.available]
            if len(avail) >= 2:
                tx, ty = self._ll_target_xy
                snipe_ent = min(avail, key=lambda e: math.hypot(e.xy[0] - tx, e.xy[1] - ty))
                # Only snipe if Seat 0 hasn't already touched it
                lx, ly = self.little_legend_xy or (0.0, 0.0)
                if math.hypot(snipe_ent.xy[0] - lx, snipe_ent.xy[1] - ly) > 36.0:
                    snipe_ent.available = False
                    self._carousel_snipe_done = True
                    self.carousel_snipes_triggered += 1
                    # Give sniped entity to an alive AI opponent
                    alive_ai = [s for s in self.seats[1:] if s.alive]
                    if alive_ai:
                        self._grant_carousel_pick(alive_ai[0], snipe_ent)

        # Check pickup collision for Seat 0
        if self.little_legend_xy is not None:
            lx, ly = self.little_legend_xy
            best_ent: CarouselEntityInternal | None = None
            best_d = 34.0
            for ent in self.carousel_entities:
                if not ent.available:
                    continue
                ex, ey = ent.xy
                d = math.hypot(ex - lx, ey - ly)
                if d <= best_d:
                    best_d = d
                    best_ent = ent
            if best_ent is not None:
                self._complete_carousel_for_seat0(best_ent)
                return

        # Hard timeout safety in carousel (12.0s) so games never deadlock
        if self._carousel_elapsed >= 12.0:
            avail = [e for e in self.carousel_entities if e.available]
            if avail:
                self._complete_carousel_for_seat0(avail[0])

    def _complete_carousel_for_seat0(self, chosen: CarouselEntityInternal) -> None:
        chosen.available = False
        self._carousel_seat0_picked = True
        self._grant_carousel_pick(self.seats[0], chosen, deploy_if_empty=True)

        # Remaining alive AI opponents pick from remaining carousel entities
        avail = [e for e in self.carousel_entities if e.available]
        for seat in self.seats[1:]:
            if not seat.alive:
                continue
            if avail:
                ent = avail.pop(0)
                ent.available = False
                self._grant_carousel_pick(seat, ent, deploy_if_empty=(self.round_idx == 0))
            else:
                # Extra component if more players than remaining entities
                seat.add_item_to_inventory(self._rng.choice(self.data.standard_components))

        # Return any unpicked carousel champions back to shared pool
        for ent in avail:
            self.pool.return_copies(ent.champion_id, 1)

        self.carousel_entities = []
        self.little_legend_xy = None
        self._ll_target_xy = None
        self._enter_round(self.round_idx + 1)

    def _grant_carousel_pick(
        self,
        seat: PlayerSeat,
        ent: CarouselEntityInternal,
        deploy_if_empty: bool = False,
    ) -> None:
        unit = UnitEntity(
            uid=seat.alloc_uid(),
            champion_id=ent.champion_id,
            star=1,
            items=[ent.item_id],
        )
        if deploy_if_empty and not seat.board:
            role = str(self.data.champions[ent.champion_id]["role"])
            loc_r = 0 if role in ("Tank", "Fighter", "Assassin") else 3
            seat.board[blue_tile_id(loc_r, 3)] = unit
        else:
            bs = seat.first_free_bench_slot()
            if bs is not None:
                seat.bench[bs] = unit
            else:
                # Bench full: refund champion gold & place item in inventory
                seat.gold += self.data.champ_sell_value(ent.champion_id, 1)
                self.pool.return_copies(ent.champion_id, 1)
                seat.add_item_to_inventory(ent.item_id)
                return
        self._try_auto_combine(seat, ent.champion_id)

    def _spawn_pve_loot(self, spec: RoundSpec) -> None:
        """Spawn authentic PvE loot orbs for Seat 0 and grant equivalent drops to AI seats."""
        seat0 = self.seats[0]
        used_indices = {o.orb_idx for o in seat0.loot_orbs}
        free_indices = [i for i in range(len(LOOT_ORB_ANCHORS)) if i not in used_indices]

        if spec.stage == 1:
            num_orbs = 2 if spec.round_num in (2, 3) else 3
        else:
            num_orbs = 3

        for k in range(min(num_orbs, len(free_indices))):
            oidx = free_indices[k]
            ox, oy = LOOT_ORB_ANCHORS[oidx]
            if k == 0:
                tier: OrbTier = "blue"
                comp = self._rng.choice(self.data.standard_components)
                orb = InternalLootOrb(oidx, tier, ox, oy, gold=2, items=[comp])
            elif k == 1 and spec.stage >= 2:
                tier = "gold"
                comp = self._rng.choice(self.data.standard_components)
                orb = InternalLootOrb(oidx, tier, ox, oy, gold=3, items=[comp])
            else:
                tier = "gray"
                gold_amt = 3 if spec.stage == 1 else 4
                orb = InternalLootOrb(oidx, tier, ox, oy, gold=gold_amt)
            seat0.loot_orbs.append(orb)

        # Grant equivalent PvE loot to alive AI seats
        for seat in self.seats[1:]:
            if not seat.alive:
                continue
            seat.gold += 5 if spec.stage == 1 else 8
            n_items = 1 if spec.stage == 1 else 2
            for _ in range(n_items):
                seat.add_item_to_inventory(self._rng.choice(self.data.standard_components))

    def _collect_loot_orb(self, seat: PlayerSeat, orb_idx: int) -> None:
        target_pos = -1
        for i, o in enumerate(seat.loot_orbs):
            if o.orb_idx == orb_idx:
                target_pos = i
                break
        if target_pos < 0:
            return
        orb = seat.loot_orbs.pop(target_pos)
        seat.gold += orb.gold
        for iid in orb.items:
            seat.add_item_to_inventory(iid)
        for cid in orb.champions:
            bs = seat.first_free_bench_slot()
            if bs is not None:
                seat.bench[bs] = UnitEntity(uid=seat.alloc_uid(), champion_id=cid, star=1)
                self._try_auto_combine(seat, cid)
            else:
                seat.gold += self.data.champ_sell_value(cid, 1)

    def _end_prep_phase(self) -> None:
        if self.phase != "prep":
            return
        seat0 = self.seats[0]
        if seat0.modal_choices:
            # Cannot start combat while augment modal is unresolved
            return

        # Return view to home board at combat start
        self.viewed_seat = 0

        # Auto-deploy bench units up to level cap if board has fewer units than cap
        # (authentic TFT rule when prep timer hits 0!)
        self._auto_fill_board_to_cap(seat0)

        spec = self.current_round_spec
        if spec.kind == "Pve":
            # Stage 2-7, 3-7, 4-7, 5-7, 6-7 PvE rewards drop for the next prep round
            if spec.stage >= 2:
                self._spawn_pve_loot(spec)
            self._enter_round(self.round_idx + 1)
            return

        # PvP round: pair all alive players using official Matchmaking exclusion pool!
        self._start_pvp_combat(spec)

    def _auto_fill_board_to_cap(self, seat: PlayerSeat) -> None:
        cap = seat.team_size_cap()
        while len(seat.board) < cap and seat.bench:
            # Pick highest-value bench unit
            best_bs = max(
                seat.bench.keys(),
                key=lambda bs: (
                    seat.bench[bs].star * 10 + int(self.data.champions[seat.bench[bs].champion_id]["cost"]),
                    -bs,
                ),
            )
            unit = seat.bench.pop(best_bs)
            tile = self._pick_preferred_free_tile(seat, unit.champion_id)
            if tile is None:
                seat.bench[best_bs] = unit
                break
            seat.board[tile] = unit

    def _pick_preferred_free_tile(self, seat: PlayerSeat, champion_id: str) -> int | None:
        role = str(self.data.champions[champion_id]["role"])
        if role in ("Tank", "Fighter"):
            row_order = (0, 1, 2, 3)
            col_order = (3, 2, 4, 1, 5, 0, 6)
        elif role == "Assassin":
            row_order = (1, 0, 2, 3)
            col_order = (0, 6, 1, 5, 2, 4, 3)
        else:
            row_order = (3, 2, 1, 0)
            col_order = (0, 6, 1, 5, 2, 4, 3)
        for lr in row_order:
            for c in col_order:
                tid = blue_tile_id(lr, c)
                if tid not in seat.board:
                    return tid
        return None

    # -----------------------------------------------------------------------
    # Authentic Rust `tft_py` Combat Execution for Seat 0
    # -----------------------------------------------------------------------

    def _pair_alive_seats(self) -> list[tuple[int, int, bool]]:
        """Pair all alive seats respecting official Matchmaking exclusion windows.

        Returns list of `(seat_a, seat_b, b_is_ghost)`.
        """
        alive = [s.seat_idx for s in self.seats if s.alive]
        if len(alive) <= 1:
            return []

        unpaired = list(alive)
        self._rng.shuffle(unpaired)
        pairs: list[tuple[int, int, bool]] = []

        # Pair Seat 0 first from its valid candidate pool so MatchmakingTracker matches 100%
        if 0 in unpaired:
            unpaired.remove(0)
            cands0 = [s for s in compute_candidate_opponents(self.seats[0], alive) if s in unpaired]
            opp0 = self._rng.choice(cands0) if cands0 else unpaired[0]
            unpaired.remove(opp0)
            pairs.append((0, opp0, False))

        while len(unpaired) >= 2:
            a = unpaired.pop(0)
            cands = [s for s in compute_candidate_opponents(self.seats[a], alive) if s in unpaired]
            b = self._rng.choice(cands) if cands else unpaired[0]
            unpaired.remove(b)
            pairs.append((a, b, False))

        if len(unpaired) == 1:
            lone = unpaired[0]
            cands = compute_candidate_opponents(self.seats[lone], alive)
            ghost_src = self._rng.choice(cands) if cands else alive[0]
            pairs.append((lone, ghost_src, True))

        return pairs

    def _build_team_setup_dict(self, seat: PlayerSeat, team_name: str) -> dict[str, Any]:
        """Convert a seat's board to a canonical `tft-schema::TeamSetup` dict."""
        units: list[dict[str, Any]] = []
        # Deterministic ordering by player-local (row, col)
        sorted_tiles = sorted(
            seat.board.keys(),
            key=lambda tid: tile_id_to_blue_local(tid),
        )
        for tid in sorted_tiles:
            u = seat.board[tid]
            lr, lc = tile_id_to_blue_local(tid)
            # Sanitize items strictly against schema constraints
            clean_items: list[str] = []
            seen_unique: set[str] = set()
            for iid in u.items:
                if iid not in self.data.items:
                    continue
                if iid in self.data.unique_items:
                    if iid in seen_unique:
                        continue
                    seen_unique.add(iid)
                clean_items.append(iid)
                if len(clean_items) >= 3:
                    break
            units.append(
                {
                    "champion_id": u.champion_id,
                    "star": int(max(1, min(3, u.star))),
                    "row": int(lr),
                    "col": int(lc),
                    "items": clean_items,
                    "permanent_stacks": int(u.permanent_stacks),
                    "is_player_local_coords": True,
                }
            )
        return {
            "player_name": f"{team_name}_Seat{seat.seat_idx}",
            "augments": list(seat.augments),
            "units": units,
        }

    def _start_pvp_combat(self, spec: RoundSpec) -> None:
        pairs = self._pair_alive_seats()
        seat0_pair: tuple[int, int, bool] | None = None
        for a, b, is_ghost in pairs:
            if a == 0:
                seat0_pair = (a, b, is_ghost)
            elif b == 0 and not is_ghost:
                seat0_pair = (0, a, False)

        # Record matchmaking history for all real pairings
        for a, b, is_ghost in pairs:
            self.seats[a].recent_opponents.append(b)
            if not is_ghost:
                self.seats[b].recent_opponents.append(a)

        if seat0_pair is None:
            # Seat 0 already only survivor
            self.seats[0].placement = 1
            self.phase = "gameover"
            self._full_redraw_needed = True
            return

        _, opp_idx, is_ghost = seat0_pair
        seat0 = self.seats[0]
        opp_seat = self.seats[opp_idx]

        # Ensure AI opponent has units deployed
        self._auto_fill_board_to_cap(opp_seat)

        combat_seed = (
            (self.seed * 1_000_003) ^ (self.round_idx * 9_173) ^ (opp_idx * 31_337)
        ) & 0x7FFF_FFFF
        self._last_combat_matchup_seed = combat_seed

        matchup_dict = {
            "schema_version": 1,
            "name": f"Game_{self.seed}_Stage_{spec.stage_round}_S0_vs_S{opp_idx}",
            "patch": self.data.patch,
            "seed": combat_seed,
            "stage": spec.stage,
            "sim_config_overrides": None,
            "blue": self._build_team_setup_dict(seat0, "Blue"),
            "red": self._build_team_setup_dict(opp_seat, "Red"),
        }

        # Edge case: empty board on either side
        if not matchup_dict["blue"]["units"] or not matchup_dict["red"]["units"]:
            blue_n = len(matchup_dict["blue"]["units"])
            red_n = len(matchup_dict["red"]["units"])
            winner: WinnerName = "Draw" if blue_n == red_n else ("Blue" if blue_n > red_n else "Red")
            empty_kf = CombatFrameObservation(
                time_sec=0.0,
                active=False,
                winner=winner,
                units=[],
                stage_round=spec.stage_round,
                blue_remaining_hp=float(blue_n * 500.0),
                red_remaining_hp=float(red_n * 500.0),
            )
            self._combat_state = CombatPlaybackState(
                combat_seed=combat_seed,
                stage_round=spec.stage_round,
                stage=spec.stage,
                opponent_seat=opp_idx,
                is_ghost=is_ghost,
                matchup_dict=matchup_dict,
                replay_dict={},
                keyframes=[empty_kf],
                winner=winner,
                surviving_non_summon_count=(blue_n, red_n),
                blue_remaining_hp=float(blue_n * 500.0),
                red_remaining_hp=float(red_n * 500.0),
                duration_sec=0.0,
            )
            self._combat_pairs_cache = pairs
            self.phase = "combat"
            self._full_redraw_needed = True
            return

        # Run authentic Rust `tft_py` simulation!
        matchup_json = json.dumps(matchup_dict)
        compiled = tft_py.compile_matchup_json(str(self.data.data_dir), matchup_json)
        replay_str = compiled.replay_json(seed=combat_seed)
        replay_dict: dict[str, Any] = json.loads(replay_str)
        self.seat0_pvp_combats_simulated += 1

        keyframes, blue_rem_hp, red_rem_hp = self._extract_combat_keyframes(
            replay_dict, spec.stage_round
        )
        outcome = replay_dict["outcome"]
        winner_str = str(outcome["winner"])
        if winner_str not in ("Blue", "Red", "Draw"):
            winner_str = "Draw"
        surv = outcome.get("surviving_non_summon_count", [0, 0])
        dur = float(outcome.get("duration_sec", 0.0))

        self._combat_state = CombatPlaybackState(
            combat_seed=combat_seed,
            stage_round=spec.stage_round,
            stage=spec.stage,
            opponent_seat=opp_idx,
            is_ghost=is_ghost,
            matchup_dict=matchup_dict,
            replay_dict=replay_dict,
            keyframes=keyframes,
            winner=winner_str,  # type: ignore[arg-type]
            surviving_non_summon_count=(int(surv[0]), int(surv[1])),
            blue_remaining_hp=blue_rem_hp,
            red_remaining_hp=red_rem_hp,
            duration_sec=dur,
        )
        self._combat_pairs_cache = pairs
        self.phase = "combat"
        self._full_redraw_needed = True

    def _extract_combat_keyframes(
        self,
        replay_dict: dict[str, Any],
        stage_round: str,
    ) -> tuple[list[CombatFrameObservation], float, float]:
        """Extract crisp visual keyframes from an authentic `tft_py` ReplayRecording.

        Always captures:
        - Frame 0 (opening board state for exact `matchup.json` reconstruction)
        - Every unit's exact spell-cast initiation tick (lighting up `casting=True`
          halo for both multi-frame spells AND 1-tick instant spells whose
          `mana_lock_timer` jumps on cast!)
        - Every unit death frame (`alive: True -> False`)
        - Periodic keyframes every `combat_keyframe_stride` ticks
        - Final combat frame with exact winner and remaining team HPs
        """
        units_meta = {int(m["unit_id"]): m for m in replay_dict.get("units_meta", [])}
        frames = replay_dict.get("frames", [])
        outcome = replay_dict.get("outcome", {})
        winner_val: WinnerName = str(outcome.get("winner", "Draw"))  # type: ignore[assignment]
        if winner_val not in ("Blue", "Red", "Draw"):
            winner_val = "Draw"

        if not frames:
            kf = CombatFrameObservation(
                time_sec=float(outcome.get("duration_sec", 0.0)),
                active=False,
                winner=winner_val,
                units=[],
                stage_round=stage_round,
                blue_remaining_hp=0.0,
                red_remaining_hp=0.0,
            )
            return ([kf], 0.0, 0.0)

        prev_casting: dict[int, bool] = {}
        prev_mana_lock: dict[int, float] = {}
        prev_alive: dict[int, bool] = {}
        seen_first_cast: set[int] = set()

        keyframes: list[CombatFrameObservation] = []
        last_idx = len(frames) - 1
        final_blue_hp = 0.0
        final_red_hp = 0.0

        for f_idx, fr in enumerate(frames):
            t_sec = float(fr.get("time_sec", 0.0))
            fr_units = fr.get("units", [])

            cast_started_uids: set[int] = set()
            is_interesting = (
                f_idx == 0
                or f_idx == last_idx
                or (f_idx % self.combat_keyframe_stride == 0)
            )

            for u in fr_units:
                uid = int(u["id"])
                alive_now = bool(u.get("alive", False))
                casting_now = bool(u.get("casting", False))
                mlock_now = float(u.get("mana_lock_timer", 0.0))

                p_cast = prev_casting.get(uid, False)
                p_lock = prev_mana_lock.get(uid, 0.0)
                p_alive = prev_alive.get(uid, True)

                # Detect exact spell cast start (handles both channeled & 1-tick instant spells!)
                if alive_now and (
                    (casting_now and not p_cast)
                    or (mlock_now > p_lock + 1e-4)
                ):
                    cast_started_uids.add(uid)
                    if uid not in seen_first_cast:
                        seen_first_cast.add(uid)
                        is_interesting = True

                if p_alive and not alive_now:
                    is_interesting = True

                prev_casting[uid] = casting_now
                prev_mana_lock[uid] = mlock_now
                prev_alive[uid] = alive_now

            if not is_interesting:
                continue

            blue_hp_sum = 0.0
            red_hp_sum = 0.0
            views: list[BoardUnitView] = []
            occupied_tiles: set[int] = set()

            for u in fr_units:
                uid = int(u["id"])
                alive_now = bool(u.get("alive", False))
                meta = units_meta.get(uid, {})
                team = str(meta.get("team", "Blue"))
                hp = max(0.0, float(u.get("hp", 0.0)))
                max_hp = max(1.0, float(u.get("max_hp", 1.0)))
                mana = max(0.0, float(u.get("mana", 0.0)))
                max_mana = max(1.0, float(u.get("max_mana", meta.get("max_mana", 100.0))))

                if alive_now:
                    if team == "Blue":
                        blue_hp_sum += hp
                    else:
                        red_hp_sum += hp

                    tile = int(u.get("hitbox_tile", u.get("reserved_tile", 0)))
                    if tile in occupied_tiles:
                        # Fallback to reserved_tile if two units transiently share hitbox_tile
                        alt = int(u.get("reserved_tile", tile))
                        if alt not in occupied_tiles:
                            tile = alt
                    occupied_tiles.add(tile)
                    r, c = tile_id_to_rc(max(0, min(BOARD_TILES - 1, tile)))
                    visual_casting = bool(u.get("casting", False)) or (uid in cast_started_uids)
                    views.append(
                        BoardUnitView(
                            unit_id=uid,
                            champion_id=str(meta.get("champion_id", "TFT19_Garen")),
                            star=int(meta.get("star", 1)),
                            row=r,
                            col=c,
                            items=list(meta.get("items", [])) if f_idx == 0 else list(meta.get("items", [])),
                            hp_ratio=max(0.0, min(1.0, hp / max_hp)),
                            mana_ratio=max(0.0, min(1.0, mana / max_mana)),
                            team="Red" if team == "Red" else "Blue",
                            casting=visual_casting,
                            alive=True,
                            permanent_stacks=0,
                            is_summon=False,
                        )
                    )

            is_final = f_idx == last_idx
            if is_final:
                final_blue_hp = round(blue_hp_sum, 2)
                final_red_hp = round(red_hp_sum, 2)

            keyframes.append(
                CombatFrameObservation(
                    time_sec=float(outcome.get("duration_sec", t_sec)) if is_final else t_sec,
                    active=not is_final,
                    winner=winner_val if is_final else None,
                    units=views,
                    stage_round=stage_round,
                    blue_remaining_hp=round(blue_hp_sum, 2),
                    red_remaining_hp=round(red_hp_sum, 2),
                )
            )

        return (keyframes, final_blue_hp, final_red_hp)

    def _resolve_post_combat_damage_and_advance(self, cs: CombatPlaybackState) -> None:
        stage = cs.stage
        base_dmg = self.data.stage_base_damage(stage)
        hp_before_alive = [s.seat_idx for s in self.seats if s.alive]
        newly_dead: list[tuple[int, int]] = []  # (final_hp, seat_idx)

        pairs: list[tuple[int, int, bool]] = getattr(self, "_combat_pairs_cache", [])
        for a, b, is_ghost in pairs:
            if a == 0 or (b == 0 and not is_ghost):
                # Seat 0 combat result from authentic Rust `tft_py`!
                opp_idx = b if a == 0 else a
                blue_surv, red_surv = cs.surviving_non_summon_count
                if cs.winner == "Blue":
                    self._update_streak(self.seats[0], won=True)
                    if not is_ghost:
                        self._update_streak(self.seats[opp_idx], won=False)
                        dmg = base_dmg + 2 * max(1, blue_surv)
                        self.seats[opp_idx].hp -= dmg
                elif cs.winner == "Red":
                    self._update_streak(self.seats[0], won=False)
                    dmg = base_dmg + 2 * max(1, red_surv)
                    self.seats[0].hp -= dmg
                    if not is_ghost:
                        self._update_streak(self.seats[opp_idx], won=True)
                else:
                    # Draw: both take base stage damage
                    self.seats[0].hp -= max(2, base_dmg)
                    self._update_streak(self.seats[0], won=False)
                    if not is_ghost:
                        self.seats[opp_idx].hp -= max(2, base_dmg)
                        self._update_streak(self.seats[opp_idx], won=False)
            else:
                # AI-vs-AI combat: fast deterministic board strength resolution
                self._resolve_ai_vs_ai_pair(self.seats[a], self.seats[b], is_ghost, stage, base_dmg)

        # Process eliminations (highest remaining negative HP gets better placement)
        for s_idx in hp_before_alive:
            seat = self.seats[s_idx]
            if seat.hp <= 0:
                newly_dead.append((seat.hp, s_idx))

        if newly_dead:
            # Sort ascending by HP (lowest HP finishes worst -> largest placement number)
            newly_dead.sort(key=lambda pair: (pair[0], pair[1]))
            alive_remaining = len(hp_before_alive)
            for _, s_idx in newly_dead:
                seat = self.seats[s_idx]
                seat.alive = False
                seat.hp = 0
                seat.placement = alive_remaining
                alive_remaining -= 1
                self._return_eliminated_seat_to_pool(seat)

            # Official matchmaking rule: reset opponent exclusion memory on any elimination!
            for seat in self.seats:
                if seat.alive:
                    seat.recent_opponents.clear()

        alive_now = [s for s in self.seats if s.alive]
        if not self.seats[0].alive:
            self.phase = "gameover"
            self._combat_state = None
            self._full_redraw_needed = True
            return

        if len(alive_now) <= 1:
            self.seats[0].placement = 1
            self.phase = "gameover"
            self._combat_state = None
            self._full_redraw_needed = True
            return

        # Advance to next round (cap timeline cleanly if ultra-long match)
        next_r = self.round_idx + 1
        if next_r >= len(self.data.timeline):
            # Sudden death ranking by remaining HP
            ranked = sorted(alive_now, key=lambda s: (-s.hp, s.seat_idx))
            for pos, s in enumerate(ranked, start=1):
                s.placement = pos
            self.phase = "gameover"
            self._combat_state = None
            self._full_redraw_needed = True
            return

        self._enter_round(next_r)

    def _resolve_ai_vs_ai_pair(
        self,
        seat_a: PlayerSeat,
        seat_b: PlayerSeat,
        b_is_ghost: bool,
        stage: int,
        base_dmg: int,
    ) -> None:
        pa = self._estimate_board_power(seat_a)
        pb = self._estimate_board_power(seat_b)
        # Seeded combat noise +/- 15%
        ea = pa * self._rng.uniform(0.88, 1.12)
        eb = pb * self._rng.uniform(0.88, 1.12)
        if ea >= eb:
            margin = (ea - eb) / max(1.0, ea)
            win_n = len(seat_a.board)
            if win_n <= 0:
                surv = 1
            else:
                # Calibrated to real `tft_py` Lanchester survivor ratio (~0.68 across Stages 2..6)
                surv_ratio = 0.46 + 0.52 * math.sqrt(max(0.0, min(1.0, margin))) + self._rng.uniform(-0.14, 0.14)
                surv = max(1, min(win_n, int(round(win_n * surv_ratio))))
            self._update_streak(seat_a, won=True)
            if not b_is_ghost:
                self._update_streak(seat_b, won=False)
                seat_b.hp -= base_dmg + 2 * surv
        else:
            margin = (eb - ea) / max(1.0, eb)
            win_n = len(seat_b.board)
            if win_n <= 0:
                surv = 1
            else:
                # Calibrated to real `tft_py` Lanchester survivor ratio (~0.68 across Stages 2..6)
                surv_ratio = 0.46 + 0.52 * math.sqrt(max(0.0, min(1.0, margin))) + self._rng.uniform(-0.14, 0.14)
                surv = max(1, min(win_n, int(round(win_n * surv_ratio))))
            self._update_streak(seat_a, won=False)
            seat_a.hp -= base_dmg + 2 * surv
            if not b_is_ghost:
                self._update_streak(seat_b, won=True)

    def _estimate_board_power(self, seat: PlayerSeat) -> float:
        power = 0.0
        for u in seat.board.values():
            cost = int(self.data.champions[u.champion_id]["cost"])
            star_mult = 1.0 if u.star == 1 else (2.15 if u.star == 2 else 4.4)
            item_bonus = sum(1.0 if self.data.is_component(i) else 2.6 for i in u.items)
            power += (cost * 1.4 + 2.0) * star_mult + item_bonus * 1.6
        traits = self._compute_active_traits(seat)
        for tid, cnt in traits.items():
            bps = self.data.trait_breakpoints.get(tid, [])
            active_tier = sum(1 for bp in bps if cnt >= bp)
            power += active_tier * 2.8
        power += len(seat.augments) * 3.0
        return max(1.0, power)

    def _update_streak(self, seat: PlayerSeat, won: bool) -> None:
        if won:
            seat.streak = seat.streak + 1 if seat.streak >= 0 else 1
        else:
            seat.streak = seat.streak - 1 if seat.streak <= 0 else -1

    def _return_eliminated_seat_to_pool(self, seat: PlayerSeat) -> None:
        for u in list(seat.board.values()) + list(seat.bench.values()):
            copies = 1 if u.star == 1 else (3 if u.star == 2 else 9)
            self.pool.return_copies(u.champion_id, copies)
        for sv in seat.shop:
            if not sv.purchased and sv.champion_id:
                self.pool.return_copies(sv.champion_id, 1)
                sv.purchased = True
                sv.champion_id = None
                sv.cost = 0
        seat.board.clear()
        seat.bench.clear()
        seat.items.clear()
        seat.loot_orbs.clear()
        seat.modal_choices.clear()

    # -----------------------------------------------------------------------
    # Core S19 Macro Mechanics (Shop, XP, Combine, Items, Augments)
    # -----------------------------------------------------------------------

    def _roll_shop(self, seat: PlayerSeat) -> None:
        # Return unpurchased cards to shared pool before rolling new ones
        for sv in seat.shop:
            if not sv.purchased and sv.champion_id:
                self.pool.return_copies(sv.champion_id, 1)

        new_shop: list[ShopSlotView] = []
        for idx in range(SHOP_SLOTS):
            cid = self.pool.draw_one(seat.level, self._rng)
            if cid is None:
                new_shop.append(ShopSlotView(idx, None, 0, True))
            else:
                cost = int(self.data.champions[cid]["cost"])
                new_shop.append(ShopSlotView(idx, cid, cost, False))
        seat.shop = new_shop

    def _refresh_shop(self, seat: PlayerSeat) -> bool:
        if seat.free_rerolls > 0:
            seat.free_rerolls -= 1
        elif seat.gold >= 2:
            seat.gold -= 2
        else:
            return False
        seat.shop_locked = False
        self._roll_shop(seat)
        if seat.prismatic_ticket and self._rng.random() < 0.35:
            seat.free_rerolls += 1
        return True

    def _grant_xp(self, seat: PlayerSeat, amount: int) -> None:
        if seat.level >= 10:
            seat.xp = 0
            return
        seat.xp += amount
        while seat.level < 10:
            needed = self.data.xp_to_next.get(seat.level, 999)
            if seat.xp >= needed:
                seat.xp -= needed
                seat.level += 1
            else:
                break
        if seat.level >= 10:
            seat.xp = 0

    def _buy_xp(self, seat: PlayerSeat) -> bool:
        if seat.level >= 10 or seat.gold < 4:
            return False
        seat.gold -= 4
        self._grant_xp(seat, 4 + seat.bonus_xp_per_buy)
        return True

    def _can_combine_on_buy(self, seat: PlayerSeat, champion_id: str) -> bool:
        c1 = sum(
            1
            for u in list(seat.board.values()) + list(seat.bench.values())
            if u.champion_id == champion_id and u.star == 1
        )
        return c1 >= 2

    def _buy_shop_slot(self, seat: PlayerSeat, slot: int) -> bool:
        if not (0 <= slot < len(seat.shop)):
            return False
        sv = seat.shop[slot]
        if sv.purchased or not sv.champion_id:
            return False
        if seat.gold < sv.cost:
            return False

        free_bs = seat.first_free_bench_slot()
        can_combine = self._can_combine_on_buy(seat, sv.champion_id)
        if free_bs is None and not can_combine:
            return False

        cid = sv.champion_id
        seat.gold -= sv.cost
        sv.purchased = True
        sv.champion_id = None
        sv.cost = 0

        new_unit = UnitEntity(uid=seat.alloc_uid(), champion_id=cid, star=1)
        if free_bs is not None:
            seat.bench[free_bs] = new_unit
            self._try_auto_combine(seat, cid)
        else:
            # Bench full but immediate 3-of-a-kind combine!
            self._try_auto_combine(seat, cid, extra_copy=new_unit)
        return True

    def _try_auto_combine(
        self,
        seat: PlayerSeat,
        champion_id: str,
        extra_copy: UnitEntity | None = None,
    ) -> None:
        """Auto-combine 3 identical 1* -> 2* and 3 identical 2* -> 3* with clean item merging."""
        for target_star in (1, 2):
            while True:
                matches: list[tuple[str, int, UnitEntity]] = []
                for tid in sorted(seat.board.keys()):
                    u = seat.board[tid]
                    if u.champion_id == champion_id and u.star == target_star:
                        matches.append(("board", tid, u))
                for bs in sorted(seat.bench.keys()):
                    u = seat.bench[bs]
                    if u.champion_id == champion_id and u.star == target_star:
                        matches.append(("bench", bs, u))
                if extra_copy is not None and extra_copy.champion_id == champion_id and extra_copy.star == target_star:
                    matches.append(("extra", -1, extra_copy))

                if len(matches) < 3:
                    break

                # Keep the first match (board preferred over bench, lowest slot)
                keep_kind, keep_idx, keep_unit = matches[0]
                consumed = matches[1:3]

                all_items: list[str] = list(keep_unit.items)
                total_stacks = keep_unit.permanent_stacks
                for c_kind, c_idx, c_unit in consumed:
                    all_items.extend(c_unit.items)
                    total_stacks += c_unit.permanent_stacks
                    if c_kind == "board":
                        seat.board.pop(c_idx, None)
                    elif c_kind == "bench":
                        seat.bench.pop(c_idx, None)
                    elif c_kind == "extra":
                        extra_copy = None

                keep_unit.star = target_star + 1
                keep_unit.permanent_stacks = total_stacks
                kept_items, overflow_items = self._merge_items_cleanly(all_items)
                keep_unit.items = kept_items
                for ov in overflow_items:
                    seat.add_item_to_inventory(ov)

                # If keep_kind was somehow extra (impossible since len>=3), ensure placed
                if keep_kind == "extra":
                    bs = seat.first_free_bench_slot()
                    if bs is not None:
                        seat.bench[bs] = keep_unit
                    extra_copy = None

    def _merge_items_cleanly(self, items: list[str]) -> tuple[list[str], list[str]]:
        """Combine components and enforce max 3 items + no duplicate unique items."""
        completed: list[str] = []
        components: list[str] = []
        for iid in items:
            if self.data.is_component(iid):
                components.append(iid)
            else:
                completed.append(iid)

        kept: list[str] = []
        overflow: list[str] = []

        # 1. Keep non-component items first (respecting unique & max 3)
        for iid in completed:
            if len(kept) < 3 and not (iid in self.data.unique_items and iid in kept):
                kept.append(iid)
            else:
                overflow.append(iid)

        # 2. Pair components into recipes if possible
        remaining_comps = list(components)
        while len(remaining_comps) >= 2 and len(kept) < 3:
            c1 = remaining_comps.pop(0)
            paired = False
            for j, c2 in enumerate(remaining_comps):
                res = self.data.craft_result(c1, c2)
                if res is not None and not (res in self.data.unique_items and res in kept):
                    remaining_comps.pop(j)
                    kept.append(res)
                    paired = True
                    break
            if not paired:
                if len(kept) < 3:
                    kept.append(c1)
                else:
                    overflow.append(c1)

        # 3. Remaining single components
        for c in remaining_comps:
            if len(kept) < 3:
                kept.append(c)
            else:
                overflow.append(c)

        return (kept, overflow)

    def _reroll_item_same_category(self, old_item_id: str) -> str:
        it = self.data.items.get(old_item_id)
        if not it:
            return old_item_id
        cat = str(it.get("category", ""))
        tactician_ids = {
            "TFT_Item_ForceOfNature",
            "DA_TacticiansCrown",
            "DA_TacticiansCape",
            "DA_TacticiansShield",
            "TFT_Item_TacticiansCrown",
            "TFT_Item_TacticiansCape",
            "TFT_Item_TacticiansShield",
        }
        if cat == "Consumable" or old_item_id in tactician_ids:
            return old_item_id
        if cat == "Component":
            pool = self.data.standard_components
        elif cat == "Completed":
            pool = self.data.completed_items
        elif cat == "Radiant":
            pool = self.data.radiant_items
        elif cat == "Artifact":
            pool = self.data.artifact_items
        elif cat == "Emblem":
            pool = self.data.emblem_items
        else:
            return old_item_id
        alts = [
            x
            for x in pool
            if x != old_item_id
            and x not in tactician_ids
            and "Selector" not in x
            and "PrismaticQuestItem" not in x
            and "UniqueItem" not in x
            and "Heavenscale19_" not in x
            and "LuckyItemChest" not in x
            and "CHANGEME" not in x
            and not x.startswith("DA_18_")
        ]
        if not alts:
            return old_item_id
        return self._rng.choice(alts)

    def _apply_item_to_unit(self, seat: PlayerSeat, item_slot: int, unit: UnitEntity) -> bool:
        from .tensor_encoder import (
            is_full_duplicator_item,
            is_golden_remover_item,
            is_lesser_duplicator_item,
            is_reforger_item,
            is_remover_item,
            is_thiefs_gloves_item,
            is_tiny_duplicator_item,
        )

        item_id = seat.items.get(item_slot)
        if not item_id or item_id not in self.data.items:
            return False

        it_meta = self.data.items[item_id]
        cat = str(it_meta.get("category", ""))

        # 1. Champion Duplicators (Full / Lesser <=3 cost / Tiny <=1 cost)
        if (
            is_full_duplicator_item(item_id)
            or is_lesser_duplicator_item(item_id)
            or is_tiny_duplicator_item(item_id)
        ):
            ch = self.data.champions.get(unit.champion_id)
            if ch is None:
                return False
            cost = int(ch.get("cost", 5))
            if is_lesser_duplicator_item(item_id) and cost > 3:
                return False
            if is_tiny_duplicator_item(item_id) and cost > 1:
                return False
            free_bs = seat.first_free_bench_slot()
            can_combine = self._can_combine_on_buy(seat, unit.champion_id)
            if free_bs is None and not can_combine:
                return False
            seat.items.pop(item_slot, None)
            if self.pool.take_duplicator_copy(unit.champion_id):
                new_unit = UnitEntity(uid=seat.alloc_uid(), champion_id=unit.champion_id, star=1)
                if free_bs is not None:
                    seat.bench[free_bs] = new_unit
                    self._try_auto_combine(seat, unit.champion_id)
                else:
                    self._try_auto_combine(seat, unit.champion_id, extra_copy=new_unit)
            return True

        # 2. Magnetic Remover & Golden Item Remover
        if is_remover_item(item_id):
            free_slots = ITEM_SLOTS - len(seat.items)
            if not unit.items or (free_slots + 1) < len(unit.items):
                return False
            seat.items.pop(item_slot, None)
            if is_golden_remover_item(item_id):
                seat.deferred_next_round_items.append(item_id)
            popped = list(unit.items)
            unit.items.clear()
            for iid in popped:
                seat.add_item_to_inventory(iid)
            return True

        # 3. Reforger (same-category randomized reroll onto item bench)
        if is_reforger_item(item_id):
            free_slots = ITEM_SLOTS - len(seat.items)
            if not unit.items or (free_slots + 1) < len(unit.items):
                return False
            seat.items.pop(item_slot, None)
            popped = list(unit.items)
            unit.items.clear()
            for old_iid in popped:
                seat.add_item_to_inventory(self._reroll_item_same_category(old_iid))
            return True

        # Guard: never equip any unimplemented Consumable onto a unit's 3 equipment slots
        if cat == "Consumable" or item_id in self.registry.consumable_ids:
            return False

        # Thief's Gloves occupies all 3 item slots
        if any(is_thiefs_gloves_item(iid) for iid in unit.items):
            return False
        if is_thiefs_gloves_item(item_id):
            if unit.items:
                return False
            unit.items.append(item_id)
            seat.items.pop(item_slot, None)
            return True

        # Try combining with an existing component on the unit
        if self.data.is_component(item_id):
            for idx, existing in enumerate(unit.items):
                if self.data.is_component(existing):
                    crafted = self.data.craft_result(existing, item_id)
                    if crafted is not None:
                        if is_thiefs_gloves_item(crafted) and len(unit.items) != 1:
                            return False
                        if crafted in self.data.unique_items and crafted in unit.items:
                            return False
                        granted_tr = self.data.item_grants_trait.get(crafted)
                        if granted_tr and self._unit_has_trait(unit, granted_tr):
                            return False
                        unit.items[idx] = crafted
                        seat.items.pop(item_slot, None)
                        return True

        # Otherwise equip directly if < 3 items and not violating unique/emblem constraint
        if len(unit.items) >= 3:
            return False
        if item_id in self.data.unique_items and item_id in unit.items:
            return False
        granted_tr = self.data.item_grants_trait.get(item_id)
        if granted_tr and self._unit_has_trait(unit, granted_tr):
            return False
        unit.items.append(item_id)
        seat.items.pop(item_slot, None)
        return True

    def _unit_has_trait(self, unit: UnitEntity, trait_id: str) -> bool:
        ch = self.data.champions.get(unit.champion_id)
        if ch and trait_id in ch.get("traits", []):
            return True
        for iid in unit.items:
            if self.data.item_grants_trait.get(iid) == trait_id:
                return True
        return False

    def _sell_unit(self, seat: PlayerSeat, kind: str, idx: int) -> bool:
        if kind == "board":
            unit = seat.board.pop(idx, None)
        elif kind == "bench":
            unit = seat.bench.pop(idx, None)
        else:
            return False
        if unit is None:
            return False

        seat.gold += self.data.champ_sell_value(unit.champion_id, unit.star)
        copies = 1 if unit.star == 1 else (3 if unit.star == 2 else 9)
        self.pool.return_copies(unit.champion_id, copies)
        for iid in unit.items:
            seat.add_item_to_inventory(iid)
        return True

    def _move_or_swap_unit(
        self,
        seat: PlayerSeat,
        src_kind: str,
        src_idx: int,
        dst_kind: str,
        dst_idx: int,
    ) -> bool:
        if src_kind == dst_kind and src_idx == dst_idx:
            return False

        src_map = seat.board if src_kind == "board" else seat.bench
        dst_map = seat.board if dst_kind == "board" else seat.bench

        if src_idx not in src_map:
            return False

        src_u = src_map[src_idx]
        dst_u = dst_map.get(dst_idx)

        # Enforce board team-size cap when deploying from bench to an empty board tile
        if src_kind == "bench" and dst_kind == "board" and dst_u is None:
            if len(seat.board) >= seat.team_size_cap():
                return False

        if dst_u is None:
            del src_map[src_idx]
            dst_map[dst_idx] = src_u
        else:
            src_map[src_idx] = dst_u
            dst_map[dst_idx] = src_u
        return True

    def _sample_augment_offers(self, seat: PlayerSeat, tier: str) -> list[str]:
        pool = [
            aid
            for aid in self.data.augment_ids_by_tier.get(tier, [])
            if aid not in seat.augments
        ]
        if len(pool) < 3:
            pool = [aid for aid in sorted(self.data.augments.keys()) if aid not in seat.augments]
        self._rng.shuffle(pool)
        return pool[:3]

    def _pick_modal_choice(self, seat: PlayerSeat, index: int) -> bool:
        chosen: ModalChoiceView | None = None
        for mc in seat.modal_choices:
            if mc.index == index and mc.available:
                chosen = mc
                break
        if chosen is None:
            return False

        if chosen.kind == "augment":
            aid = chosen.choice_id
            if aid in self.data.augments and aid not in seat.augments:
                seat.augments.append(aid)
                self._apply_augment_immediate_effect(seat, aid)
        seat.modal_choices = []
        return True

    def _apply_augment_immediate_effect(self, seat: PlayerSeat, aug_id: str) -> None:
        if aug_id == "TFT19_Augment_HedgeFund":
            seat.gold += 20
            seat.max_interest = 10
        elif aug_id == "TFT19_Augment_RichGetRicher":
            seat.gold += 12
            seat.max_interest = 7
        elif aug_id == "TFT19_Augment_AllThatShimmers":
            seat.gold += 10
        elif aug_id == "TFT19_Augment_TradeSector":
            seat.trade_sector = True
            seat.free_rerolls += 1
        elif aug_id == "TFT19_Augment_LevelUp":
            seat.bonus_xp_per_buy = 2
            self._grant_xp(seat, 8)
        elif aug_id == "TFT19_Augment_PrismaticTicket":
            seat.prismatic_ticket = True
            seat.free_rerolls += 2
        elif aug_id == "TFT19_Augment_PortableForge" and self.data.artifact_items:
            seat.add_item_to_inventory(self._rng.choice(self.data.artifact_items))
        elif aug_id == "TFT19_Augment_RadiantRelics" and self.data.radiant_items:
            seat.add_item_to_inventory(self._rng.choice(self.data.radiant_items))
        elif aug_id == "TFT19_Augment_KDACrest":
            seat.add_item_to_inventory("TFT19_Item_KDAEmblemItem")
        elif aug_id == "TFT19_Augment_PentakillCrown":
            seat.add_item_to_inventory("TFT19_Item_PentakillEmblemItem")

    def _compute_active_traits(self, seat: PlayerSeat) -> dict[str, int]:
        counts: dict[str, int] = {}
        seen_champs: set[str] = set()
        for u in seat.board.values():
            if u.champion_id not in seen_champs:
                seen_champs.add(u.champion_id)
                for tid in self.data.champions[u.champion_id].get("traits", []):
                    counts[tid] = counts.get(tid, 0) + 1
            for iid in u.items:
                granted = self.data.item_grants_trait.get(iid)
                if granted:
                    counts[granted] = counts.get(granted, 0) + 1
        return counts

    # -----------------------------------------------------------------------
    # 7 AI Opponents Heuristic Prep Decisions
    # -----------------------------------------------------------------------

    def _run_ai_prep_turn(self, seat: PlayerSeat, spec: RoundSpec) -> None:
        # 1. Pick augment if modal active
        if seat.modal_choices:
            # Prefer combat augments slightly for exciting real `tft_py` fights
            best_idx = seat.modal_choices[0].index
            best_score = -1e9
            for mc in seat.modal_choices:
                adef = self.data.augments.get(mc.choice_id, {})
                kind = str(adef.get("kind", "Combat"))
                tier = str(adef.get("tier", "Gold"))
                sc = (3.0 if tier == "Prismatic" else (2.0 if tier == "Gold" else 1.0)) + (
                    1.2 if kind == "Combat" else 0.8
                )
                if sc > best_score:
                    best_score = sc
                    best_idx = mc.index
            self._pick_modal_choice(seat, best_idx)

        # 2. Level on realistic TFT stage-round curve (2-1->4, 2-5->5, 3-2->6, 4-1->7, 4-5/5-1->8, 5-5/6+->9)
        st, rn = spec.stage, spec.round_num
        if st <= 1:
            target_lvl = 3
        elif st == 2:
            target_lvl = 4 if rn <= 3 else 5
        elif st == 3:
            target_lvl = 5 if rn == 1 else 6
        elif st == 4:
            target_lvl = 7 if rn <= 3 else 8
        elif st == 5:
            target_lvl = 8 if rn <= 3 else 9
        else:
            target_lvl = 9
        reserve_gold = 0 if seat.hp <= 30 else (10 if st == 2 else (20 if st == 3 else 30))
        while seat.level < target_lvl and seat.gold - 4 >= reserve_gold:
            if not self._buy_xp(seat):
                break

        # 3. Buy pairs / trait-synergistic units / upgrades, rolling up to a small budget
        max_rolls = 4 if (seat.hp <= 35 or spec.stage >= 4) else (1 if spec.stage == 3 else 0)
        for roll_i in range(max_rolls + 1):
            self._ai_buy_from_shop(seat, reserve_gold if roll_i == 0 else max(0, reserve_gold - 10))
            if roll_i < max_rolls and (seat.free_rerolls > 0 or seat.gold >= reserve_gold + 6):
                if not self._refresh_shop(seat):
                    break
            else:
                break

        # 4. Field strongest board up to level cap & position by role
        self._ai_field_strongest_board(seat)

        # 5. Craft & slam items onto carries/tanks cleanly
        self._ai_equip_items(seat)

    def _ai_buy_from_shop(self, seat: PlayerSeat, reserve_gold: int) -> None:
        owned_counts: dict[str, int] = {}
        owned_traits: dict[str, int] = {}
        for u in list(seat.board.values()) + list(seat.bench.values()):
            owned_counts[u.champion_id] = owned_counts.get(u.champion_id, 0) + (1 if u.star == 1 else 3)
            for t in self.data.champions[u.champion_id].get("traits", []):
                owned_traits[t] = owned_traits.get(t, 0) + 1

        # Score shop slots
        scored: list[tuple[float, int]] = []
        for sv in seat.shop:
            if sv.purchased or not sv.champion_id:
                continue
            cid = sv.champion_id
            ch = self.data.champions[cid]
            sc = float(sv.cost) * 1.2
            cnt = owned_counts.get(cid, 0)
            if cnt >= 2:
                sc += 12.0  # completes 2*!
            elif cnt == 1:
                sc += 4.5  # builds pair
            for t in ch.get("traits", []):
                sc += owned_traits.get(t, 0) * 1.4
            scored.append((sc, sv.slot))

        scored.sort(reverse=True)
        need_units = len(seat.board) + len(seat.bench) < seat.team_size_cap() + 2
        for sc, slot in scored:
            sv = seat.shop[slot]
            if sv.purchased or not sv.champion_id:
                continue
            can_spend = (seat.gold - sv.cost >= reserve_gold) or need_units or (sc >= 12.0)
            if can_spend and seat.gold >= sv.cost:
                if self._buy_shop_slot(seat, slot):
                    need_units = len(seat.board) + len(seat.bench) < seat.team_size_cap() + 2

    def _ai_field_strongest_board(self, seat: PlayerSeat) -> None:
        all_units = list(seat.board.values()) + list(seat.bench.values())
        if not all_units:
            return
        cap = seat.team_size_cap()

        def _unit_val(u: UnitEntity) -> tuple[float, int]:
            cost = int(self.data.champions[u.champion_id]["cost"])
            val = (cost * 1.5 + 2.0) * (1.0 if u.star == 1 else (2.4 if u.star == 2 else 5.0))
            val += len(u.items) * 2.2
            return (val, u.uid)

        all_units.sort(key=_unit_val, reverse=True)
        chosen = all_units[:cap]
        benched = all_units[cap : cap + BENCH_SLOTS]

        seat.board.clear()
        seat.bench.clear()
        for u in chosen:
            tile = self._pick_preferred_free_tile(seat, u.champion_id)
            if tile is not None:
                seat.board[tile] = u
        for idx, u in enumerate(benched):
            seat.bench[idx] = u

    def _ai_equip_items(self, seat: PlayerSeat) -> None:
        if not seat.board or not seat.items:
            return
        # Prioritize carries (Marksman/Caster/Fighter/Assassin) for offensive items, Tanks for defensive
        tank_comps = {"TFT_Item_ChainVest", "TFT_Item_NegatronCloak", "TFT_Item_GiantsBelt"}
        tanks = [u for u in seat.board.values() if self.data.champions[u.champion_id]["role"] == "Tank"]
        carries = [u for u in seat.board.values() if self.data.champions[u.champion_id]["role"] != "Tank"]
        tanks.sort(key=lambda u: (u.star, int(self.data.champions[u.champion_id]["cost"])), reverse=True)
        carries.sort(key=lambda u: (u.star, int(self.data.champions[u.champion_id]["cost"])), reverse=True)

        for slot in list(sorted(seat.items.keys())):
            iid = seat.items.get(slot)
            if not iid:
                continue
            prefer_tank = (iid in tank_comps) or ("Armor" in iid or "Cloak" in iid or "Belt" in iid or "Warmog" in iid or "Bramble" in iid or "Gargoyle" in iid or "Sunfire" in iid)
            candidates = (tanks + carries) if prefer_tank else (carries + tanks)
            for u in candidates:
                if self._apply_item_to_unit(seat, slot, u):
                    break

    # -----------------------------------------------------------------------
    # Helpers: Faults, Seat Cycling, Observation Building, Fast Dirty Render
    # -----------------------------------------------------------------------

    def _maybe_swallow_input(self) -> bool:
        if (
            self.swallowed_click_rate > 0.0
            and self._consecutive_swallows < self.max_consecutive_swallows
            and self._fault_rng.random() < self.swallowed_click_rate
        ):
            self._consecutive_swallows += 1
            self.faults_swallowed_clicks += 1
            return True
        self._consecutive_swallows = 0
        return False

    def _cycle_viewed_seat(self, delta: int) -> None:
        alive = [s.seat_idx for s in self.seats if s.alive]
        if not alive:
            self.viewed_seat = 0
            return
        if self.viewed_seat in alive:
            idx = (alive.index(self.viewed_seat) + delta) % len(alive)
            self.viewed_seat = alive[idx]
        else:
            self.viewed_seat = alive[0]

    def _candidate_mask_for_seat0(self) -> int:
        if self.phase == "combat" and self._combat_state is not None:
            return 1 << self._combat_state.opponent_seat
        alive = [s.seat_idx for s in self.seats if s.alive]
        cands = compute_candidate_opponents(self.seats[0], alive)
        mask = 0
        for c in cands:
            mask |= 1 << c
        return mask

    def _seat_board_views(self, seat: PlayerSeat) -> list[BoardUnitView]:
        out: list[BoardUnitView] = []
        for tid in sorted(seat.board.keys()):
            u = seat.board[tid]
            r, c = tile_id_to_rc(tid)
            out.append(
                BoardUnitView(
                    unit_id=u.uid,
                    champion_id=u.champion_id,
                    star=u.star,
                    row=r,
                    col=c,
                    items=list(u.items),
                    hp_ratio=1.0,
                    mana_ratio=0.0,
                    team="Blue",
                    casting=False,
                    alive=True,
                    permanent_stacks=u.permanent_stacks,
                    is_summon=False,
                )
            )
        return out

    def _seat_bench_views(self, seat: PlayerSeat) -> list[BoardUnitView]:
        out: list[BoardUnitView] = []
        for bs in sorted(seat.bench.keys()):
            u = seat.bench[bs]
            out.append(
                BoardUnitView(
                    unit_id=u.uid,
                    champion_id=u.champion_id,
                    star=u.star,
                    row=-1,
                    col=bs,
                    items=list(u.items),
                    hp_ratio=1.0,
                    mana_ratio=0.0,
                    team="Blue",
                    casting=False,
                    alive=True,
                    permanent_stacks=u.permanent_stacks,
                    is_summon=False,
                )
            )
        return out

    def _build_current_observation(
        self,
        occluded: bool = False,
        combat_obs: CombatFrameObservation | None = None,
    ) -> PlayerViewObservation:
        seat0 = self.seats[0]
        viewed = self.seats[self.viewed_seat] if 0 <= self.viewed_seat < NUM_SEATS else seat0
        spec = self.current_round_spec
        cand_mask = self._candidate_mask_for_seat0()

        xp_need = 0 if seat0.level >= 10 else max(0, self.data.xp_to_next.get(seat0.level, 0) - seat0.xp)

        opponents: list[OpponentScoutView] = []
        for s_idx in range(1, NUM_SEATS):
            opp = self.seats[s_idx]
            opponents.append(
                OpponentScoutView(
                    seat_idx=s_idx,
                    hp=max(0, opp.hp),
                    alive=opp.alive,
                    level=opp.level,
                    gold_tier=min(5, max(0, opp.gold // 10)),
                    augments=list(opp.augments[:3]),
                    active_traits=self._compute_active_traits(opp) if self.viewed_seat == s_idx else {},
                    units=self._seat_board_views(opp) if self.viewed_seat == s_idx else [],
                    is_candidate_opponent=bool((cand_mask >> s_idx) & 1),
                )
            )

        carousel_views = [
            CarouselEntityView(
                slot_idx=e.slot_idx,
                champion_id=e.champion_id,
                item_id=e.item_id,
                x=e.xy[0],
                y=e.xy[1],
                angle_rad=e.angle_rad,
                available=e.available,
            )
            for e in self.carousel_entities
            if e.available
        ]

        loot_views = (
            [LootOrbView(o.orb_idx, o.tier, o.x, o.y) for o in seat0.loot_orbs]
            if (self.phase == "prep" and self.viewed_seat == 0)
            else []
        )

        board_views = (
            list(combat_obs.units)
            if combat_obs is not None
            else self._seat_board_views(viewed)
        )
        bench_views = self._seat_bench_views(viewed) if self.phase != "carousel" else []
        active_traits = self._compute_active_traits(viewed)

        item_views = [
            ItemSlotView(slot=sl, item_id=iid, is_consumable=(iid in self.registry.consumable_ids))
            for sl, iid in sorted(seat0.items.items())
        ]

        shop_views = [
            ShopSlotView(sv.slot, sv.champion_id, sv.cost, sv.purchased)
            for sv in seat0.shop
        ]

        return PlayerViewObservation(
            phase=self.phase,
            stage_round=spec.stage_round,
            stage=spec.stage,
            round_num=spec.round_num,
            prep_remaining_sec=self.prep_remaining_sec,
            gold=seat0.gold,
            level=seat0.level,
            xp_to_next=xp_need,
            streak=seat0.streak,
            hp=max(0, seat0.hp),
            free_rerolls=seat0.free_rerolls,
            shop_locked=seat0.shop_locked,
            shop=shop_views,
            board=board_views,
            bench=bench_views,
            items=item_views,
            modal_choices=list(seat0.modal_choices) if self.phase == "prep" else [],
            opponents=opponents,
            loot_orbs=loot_views,
            carousel_entities=carousel_views,
            little_legend_xy=self.little_legend_xy if self.phase == "carousel" else None,
            candidate_opponents_mask=cand_mask,
            active_traits=active_traits,
            placement_if_done=seat0.placement,
            frame_seq=self._frame_seq,
            timestamp_monotonic=self._sim_clock,
            viewed_seat=self.viewed_seat,
            augments=list(viewed.augments[:3]),
            occluded=occluded,
        )

    def _render_fast(
        self,
        obs: PlayerViewObservation,
        combat_obs: CombatFrameObservation | None = None,
    ) -> FrameBuffer:
        """Render 1920x1080 RGB24 pixels with dirty-ROI incremental updates (<1ms typical).

        Produces pixel-exact equivalent output to `layout_1080p.render_observation_frame`.
        """
        prev = self._last_rendered_obs
        prev_combat = self._last_rendered_combat

        must_full = (
            self._full_redraw_needed
            or prev is None
            or obs.occluded
            or prev.occluded
            or obs.phase != prev.phase
            or bool(obs.modal_choices) != bool(prev.modal_choices)
            or bool(obs.modal_choices)
            or (combat_obs is None) != (prev_combat is None)
        )

        if must_full:
            render_observation_frame(obs, self.registry, combat_obs=combat_obs, buf=self._frame_buf)
            self._full_redraw_needed = obs.occluded
            self._last_rendered_obs = obs
            self._last_rendered_combat = combat_obs
            return FrameBuffer(
                width=SCREEN_WIDTH,
                height=SCREEN_HEIGHT,
                rgb_bytes=bytes(self._frame_buf) if self.copy_frame_bytes else self._frame_buf,
                timestamp_monotonic=obs.timestamp_monotonic,
                frame_seq=obs.frame_seq,
            )

        # Incremental dirty-ROI update!
        assert prev is not None
        buf = self._frame_buf
        w = SCREEN_WIDTH
        reg = self.registry

        # 1. Top bar text fields (only repaint changed rects)
        if obs.stage_round != prev.stage_round:
            fill_rect(buf, w, STAGE_ROUND_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, STAGE_ROUND_RECT.x + 8, STAGE_ROUND_RECT.y + 7, obs.stage_round, TEXT_WHITE_RGB, scale=2)

        cur_timer = combat_obs.time_sec if combat_obs is not None else obs.prep_remaining_sec
        prv_timer = prev_combat.time_sec if prev_combat is not None else prev.prep_remaining_sec
        cur_t_str = f"{max(0.0, cur_timer):.1f}"
        prv_t_str = f"{max(0.0, prv_timer):.1f}"
        if cur_t_str != prv_t_str:
            fill_rect(buf, w, TIMER_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, TIMER_RECT.x + 8, TIMER_RECT.y + 7, cur_t_str, TEXT_CYAN_RGB, scale=2)

        if obs.gold != prev.gold:
            fill_rect(buf, w, GOLD_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, GOLD_RECT.x + 8, GOLD_RECT.y + 7, f"{max(0, obs.gold)}", TEXT_GOLD_RGB, scale=2)

        if obs.level != prev.level:
            fill_rect(buf, w, LEVEL_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, LEVEL_RECT.x + 8, LEVEL_RECT.y + 7, f"L{obs.level}", TEXT_WHITE_RGB, scale=2)

        if obs.xp_to_next != prev.xp_to_next:
            fill_rect(buf, w, XP_TO_NEXT_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, XP_TO_NEXT_RECT.x + 8, XP_TO_NEXT_RECT.y + 7, f"{max(0, obs.xp_to_next)}", TEXT_CYAN_RGB, scale=2)

        if obs.streak != prev.streak:
            fill_rect(buf, w, STREAK_RECT, PANEL_BG_RGB)
            streak_str = f"+{obs.streak}" if obs.streak > 0 else str(obs.streak)
            draw_5x7_text(buf, w, STREAK_RECT.x + 8, STREAK_RECT.y + 7, streak_str, TEXT_GOLD_RGB, scale=2)

        if obs.hp != prev.hp:
            fill_rect(buf, w, PLAYER_HP_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, PLAYER_HP_RECT.x + 8, PLAYER_HP_RECT.y + 7, f"{max(0, obs.hp)}", TEXT_GREEN_RGB, scale=2)

        if obs.free_rerolls != prev.free_rerolls:
            fill_rect(buf, w, FREE_REROLLS_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, FREE_REROLLS_RECT.x + 8, FREE_REROLLS_RECT.y + 7, f"{max(0, obs.free_rerolls)}", TEXT_WHITE_RGB, scale=2)

        if obs.viewed_seat != prev.viewed_seat:
            fill_rect(buf, w, VIEWED_SEAT_RECT, PANEL_BG_RGB)
            draw_5x7_text(buf, w, VIEWED_SEAT_RECT.x + 8, VIEWED_SEAT_RECT.y + 7, f"S{obs.viewed_seat}", TEXT_CYAN_RGB, scale=2)

        if obs.shop_locked != prev.shop_locked:
            fill_rect(buf, w, SHOP_LOCK_INDICATOR_RECT, SHOP_LOCKED_RGB if obs.shop_locked else SHOP_UNLOCKED_RGB)
            draw_5x7_text(
                buf, w, SHOP_LOCK_INDICATOR_RECT.x + 18, SHOP_LOCK_INDICATOR_RECT.y + 7,
                "L" if obs.shop_locked else "U",
                (16, 18, 22) if obs.shop_locked else TEXT_WHITE_RGB,
                scale=2,
            )
            fill_rect(buf, w, LOCK_SHOP_BUTTON_RECT, (74, 62, 32) if obs.shop_locked else (36, 44, 58))
            draw_border(buf, w, LOCK_SHOP_BUTTON_RECT, SHOP_LOCKED_RGB if obs.shop_locked else PANEL_BORDER_RGB, thickness=2)
            draw_5x7_text(buf, w, LOCK_SHOP_BUTTON_RECT.x + 38, LOCK_SHOP_BUTTON_RECT.y + 40, "LOCK", TEXT_WHITE_RGB, scale=2)

        if obs.placement_if_done != prev.placement_if_done:
            fill_rect(buf, w, PLACEMENT_BANNER_RECT, PANEL_BG_RGB)
            place_txt = f"P{obs.placement_if_done}" if obs.placement_if_done is not None else "--"
            draw_5x7_text(buf, w, PLACEMENT_BANNER_RECT.x + 8, PLACEMENT_BANNER_RECT.y + 7, place_txt, TEXT_GOLD_RGB, scale=2)

        if combat_obs is not None and prev_combat is not None:
            c_txt = combat_obs.winner.upper() if combat_obs.winner else ("ACTIVE" if combat_obs.active else "IDLE")
            p_txt = prev_combat.winner.upper() if prev_combat.winner else ("ACTIVE" if prev_combat.active else "IDLE")
            if c_txt != p_txt:
                fill_rect(buf, w, COMBAT_STATUS_RECT, PANEL_BG_RGB)
                draw_5x7_text(buf, w, COMBAT_STATUS_RECT.x + 8, COMBAT_STATUS_RECT.y + 7, c_txt, TEXT_WHITE_RGB, scale=2)
            cur_hp_txt = (
                f"B{int(round(max(0.0, combat_obs.blue_remaining_hp)))} R{int(round(max(0.0, combat_obs.red_remaining_hp)))}"
                if (combat_obs.blue_remaining_hp is not None and combat_obs.red_remaining_hp is not None)
                else ""
            )
            prv_hp_txt = (
                f"B{int(round(max(0.0, prev_combat.blue_remaining_hp)))} R{int(round(max(0.0, prev_combat.red_remaining_hp)))}"
                if (prev_combat.blue_remaining_hp is not None and prev_combat.red_remaining_hp is not None)
                else ""
            )
            if cur_hp_txt != prv_hp_txt:
                fill_rect(buf, w, COMBAT_HP_SUMMARY_RECT, PANEL_BG_RGB)
                if cur_hp_txt:
                    draw_5x7_text(buf, w, COMBAT_HP_SUMMARY_RECT.x + 8, COMBAT_HP_SUMMARY_RECT.y + 7, cur_hp_txt, TEXT_CYAN_RGB, scale=2)

        if obs.candidate_opponents_mask != prev.candidate_opponents_mask:
            for seat in range(NUM_SEATS):
                is_cand = bool((obs.candidate_opponents_mask >> seat) & 1)
                fill_rect(buf, w, CANDIDATE_BIT_RECTS[seat], CANDIDATE_ON_RGB if is_cand else CANDIDATE_OFF_RGB)

        # 2. Traits, augments, scout header
        if obs.active_traits != prev.active_traits:
            sorted_traits = sorted(obs.active_traits.items(), key=lambda kv: (-kv[1], kv[0]))
            for idx, rect in enumerate(TRAIT_ROW_RECTS):
                fill_rect(buf, w, rect, PANEL_BG_RGB)
                if idx < len(sorted_traits):
                    tid, cnt = sorted_traits[idx]
                    draw_id_patch(buf, w, rect.x + 6, rect.y + 8, reg.trait_to_code.get(tid, 0), PATCH_TRAIT_RGB)
                    draw_5x7_text(buf, w, rect.x + 34, rect.y + 9, str(cnt), TEXT_WHITE_RGB, scale=2)
                else:
                    draw_id_patch(buf, w, rect.x + 6, rect.y + 8, 0, PATCH_TRAIT_RGB)

        if obs.augments != prev.augments:
            for idx, rect in enumerate(OWN_AUGMENT_RECTS):
                fill_rect(buf, w, rect, PANEL_BG_RGB)
                acode = reg.augment_to_code.get(obs.augments[idx], 0) if idx < len(obs.augments) else 0
                draw_id_patch(buf, w, rect.x + 8, rect.y + 10, acode, PATCH_AUGMENT_RGB)

        def _scout_hdr(o: PlayerViewObservation) -> tuple[int, int]:
            if o.viewed_seat == 0:
                return (min(5, max(0, o.gold // 10)), o.level)
            for opp in o.opponents:
                if opp.seat_idx == o.viewed_seat:
                    return (opp.gold_tier, opp.level)
            return (0, 1)

        cur_sh = _scout_hdr(obs)
        if cur_sh != _scout_hdr(prev):
            fill_rect(buf, w, SCOUT_HEADER_RECT, PANEL_BG_RGB)
            for g in range(5):
                fill_rect(
                    buf, w,
                    Rect(SCOUT_HEADER_RECT.x + 12 + g * 18, SCOUT_HEADER_RECT.y + 12, 12, 12),
                    GOLD_PIP_ON_RGB if g < cur_sh[0] else GOLD_PIP_OFF_RGB,
                )
            draw_5x7_text(buf, w, SCOUT_HEADER_RECT.x + 118, SCOUT_HEADER_RECT.y + 11, f"L{cur_sh[1]}", TEXT_CYAN_RGB, scale=2)

        # 3. Item inventory diff
        cur_items = {it.slot: it.item_id for it in obs.items}
        prv_items = {it.slot: it.item_id for it in prev.items}
        if cur_items != prv_items:
            for sl in range(ITEM_SLOTS):
                ci = cur_items.get(sl)
                if ci != prv_items.get(sl):
                    render_item_slot(buf, w, ITEM_SLOT_RECTS[sl], ci, reg)

        # 4. Arena diff: Carousel vs Board/Orbs/Bench
        if obs.phase == "carousel":
            fill_rect(buf, w, CAROUSEL_ARENA_RECT, (22, 18, 34))
            draw_border(buf, w, CAROUSEL_ARENA_RECT, (96, 62, 152), thickness=2)
            if obs.little_legend_xy is not None:
                render_little_legend(buf, w, obs.little_legend_xy[0], obs.little_legend_xy[1])
            for ent in obs.carousel_entities:
                render_carousel_entity(buf, w, ent, reg)
        else:
            cur_board_list = combat_obs.units if combat_obs is not None else obs.board
            prv_board_list = prev_combat.units if prev_combat is not None else prev.board
            cur_board = {u.tile_id: u for u in cur_board_list if u.row >= 0 and u.alive}
            prv_board = {u.tile_id: u for u in prv_board_list if u.row >= 0 and u.alive}
            changed_tiles = set(cur_board.keys()) | set(prv_board.keys())
            for tid in changed_tiles:
                cu = cur_board.get(tid)
                pu = prv_board.get(tid)
                if cu != pu and 0 <= tid < BOARD_TILES:
                    rect = BOARD_HEX_RECTS[tid]
                    if (
                        cu is not None
                        and pu is not None
                        and cu.unit_id == pu.unit_id
                        and cu.champion_id == pu.champion_id
                        and cu.star == pu.star
                        and cu.team == pu.team
                        and cu.items == pu.items
                        and cu.permanent_stacks == pu.permanent_stacks
                        and cu.is_summon == pu.is_summon
                    ):
                        # Fast path: only border (casting halo) / HP bar / Mana bar changed!
                        if cu.casting != pu.casting:
                            border_rgb = (
                                CASTING_HALO_RGB
                                if cu.casting
                                else (TEAM_RED_BORDER_RGB if cu.team == "Red" else TEAM_BLUE_BORDER_RGB)
                            )
                            draw_border(buf, w, rect, border_rgb, thickness=2)
                        if cu.hp_ratio != pu.hp_ratio:
                            hp_w = int(round(max(0.0, min(1.0, float(cu.hp_ratio))) * 84))
                            fill_rect(buf, w, Rect(rect.x + 6, rect.y + 4, 84, 6), HP_TRACK_RGB)
                            if hp_w > 0:
                                hp_rgb = HP_RED_FILL_RGB if cu.team == "Red" else HP_BLUE_FILL_RGB
                                fill_rect(buf, w, Rect(rect.x + 6, rect.y + 4, hp_w, 6), hp_rgb)
                        if cu.mana_ratio != pu.mana_ratio:
                            mana_w = int(round(max(0.0, min(1.0, float(cu.mana_ratio))) * 84))
                            fill_rect(buf, w, Rect(rect.x + 6, rect.y + 12, 84, 4), MANA_TRACK_RGB)
                            if mana_w > 0:
                                fill_rect(buf, w, Rect(rect.x + 6, rect.y + 12, mana_w, 4), MANA_FILL_RGB)
                    else:
                        render_unit_cell(buf, w, rect, cu, reg, is_red_half=(tid < BLUE_TILE_OFFSET))

            # Loot orbs diff (non-overlapping floor anchors)
            cur_orbs = {o.orb_idx: o for o in obs.loot_orbs}
            prv_orbs = {o.orb_idx: o for o in prev.loot_orbs}
            if cur_orbs != prv_orbs:
                r = LOOT_ORB_RADIUS
                for oidx in set(cur_orbs.keys()) | set(prv_orbs.keys()):
                    co = cur_orbs.get(oidx)
                    po = prv_orbs.get(oidx)
                    if co != po:
                        if po is not None:
                            fill_rect(buf, w, Rect(po.x - r, po.y - r, r * 2, r * 2), BG_RGB)
                        if co is not None:
                            render_loot_orb(buf, w, co)

            # Bench diff
            cur_bench = {u.bench_slot: u for u in obs.bench if u.is_bench and u.alive}
            prv_bench = {u.bench_slot: u for u in prev.bench if u.is_bench and u.alive}
            for bs in set(cur_bench.keys()) | set(prv_bench.keys()):
                cu = cur_bench.get(bs)
                if cu != prv_bench.get(bs) and 0 <= bs < BENCH_SLOTS:
                    render_unit_cell(buf, w, BENCH_SLOT_RECTS[bs], cu, reg, is_red_half=False)

        # 5. Player rail diff
        cur_s0 = (obs.hp, obs.hp > 0, obs.level, min(5, max(0, obs.gold // 10)), tuple(obs.augments), obs.viewed_seat == 0)
        prv_s0 = (prev.hp, prev.hp > 0, prev.level, min(5, max(0, prev.gold // 10)), tuple(prev.augments), prev.viewed_seat == 0)
        if cur_s0 != prv_s0:
            render_rail_card(buf, w, 0, obs.hp, obs.hp > 0, obs.level, cur_s0[3], obs.augments, False, obs.viewed_seat == 0, reg)

        cur_opps = {o.seat_idx: o for o in obs.opponents}
        prv_opps = {o.seat_idx: o for o in prev.opponents}
        for seat in range(1, NUM_SEATS):
            co = cur_opps.get(seat)
            po = prv_opps.get(seat)
            cur_key = (
                co.hp, co.alive, co.level, co.gold_tier, tuple(co.augments),
                co.is_candidate_opponent or bool((obs.candidate_opponents_mask >> seat) & 1),
                obs.viewed_seat == seat,
            ) if co else None
            prv_key = (
                po.hp, po.alive, po.level, po.gold_tier, tuple(po.augments),
                po.is_candidate_opponent or bool((prev.candidate_opponents_mask >> seat) & 1),
                prev.viewed_seat == seat,
            ) if po else None
            if cur_key != prv_key:
                if co is None:
                    render_rail_card(buf, w, seat, 0, False, 1, 0, [], False, obs.viewed_seat == seat, reg)
                else:
                    render_rail_card(buf, w, seat, co.hp, co.alive, co.level, co.gold_tier, co.augments, cur_key[5], obs.viewed_seat == seat, reg)  # type: ignore[index]

        # 6. Shop cards diff
        for idx in range(SHOP_SLOTS):
            cs_v = obs.shop[idx] if idx < len(obs.shop) else ShopSlotView(idx, None, 0, True)
            ps_v = prev.shop[idx] if idx < len(prev.shop) else ShopSlotView(idx, None, 0, True)
            if cs_v != ps_v:
                render_shop_card(buf, w, SHOP_CARD_RECTS[idx], cs_v, reg)

        self._last_rendered_obs = obs
        self._last_rendered_combat = combat_obs
        return FrameBuffer(
            width=SCREEN_WIDTH,
            height=SCREEN_HEIGHT,
            rgb_bytes=bytes(self._frame_buf) if self.copy_frame_bytes else self._frame_buf,
            timestamp_monotonic=obs.timestamp_monotonic,
            frame_seq=obs.frame_seq,
        )

    # -----------------------------------------------------------------------
    # Test-Only Observation Consistency Auditor (0-Desync Verification!)
    # -----------------------------------------------------------------------

    def audit_observation_consistency(self, obs: PlayerViewObservation) -> list[str]:
        """Compare a vision-parsed `PlayerViewObservation` against internal public Seat 0 state.

        Returns a list of mismatch descriptions (`[]` means 100% consistent / 0 desyncs).
        Used strictly by test harnesses & the 50-game soak auditor—NEVER by the bot!
        """
        mismatches: list[str] = []
        if obs.occluded:
            if not self._last_capture_occluded:
                mismatches.append("obs.occluded=True but client did not inject occlusion")
            return mismatches
        if self._last_capture_occluded:
            mismatches.append("client injected occlusion but vision parser reported occluded=False")
            return mismatches

        truth = self._build_current_observation(
            occluded=False,
            combat_obs=self._last_rendered_combat if self.phase == "combat" else None,
        )

        # Scalar HUD checks
        for field_name in (
            "phase",
            "stage_round",
            "stage",
            "round_num",
            "gold",
            "level",
            "xp_to_next",
            "streak",
            "hp",
            "free_rerolls",
            "shop_locked",
            "viewed_seat",
            "placement_if_done",
            "candidate_opponents_mask",
        ):
            tv = getattr(truth, field_name)
            ov = getattr(obs, field_name)
            if ov != tv:
                mismatches.append(f"{field_name}: parsed={ov!r} != truth={tv!r}")

        if obs.augments != truth.augments:
            mismatches.append(f"augments: parsed={obs.augments!r} != truth={truth.augments!r}")

        # Active traits (top MAX_TRAIT_ROWS rendered in sidebar)
        truth_traits_top = dict(
            sorted(truth.active_traits.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_TRAIT_ROWS]
        )
        if obs.active_traits != truth_traits_top:
            mismatches.append(
                f"active_traits: parsed={obs.active_traits!r} != truth={truth_traits_top!r}"
            )

        # Shop slots
        obs_shop = {(s.slot, s.champion_id, s.cost, s.purchased) for s in obs.shop}
        truth_shop = {(s.slot, s.champion_id, s.cost, s.purchased) for s in truth.shop}
        if obs_shop != truth_shop:
            mismatches.append(f"shop: parsed={sorted(obs_shop)} != truth={sorted(truth_shop)}")

        # Item inventory
        obs_items = {(i.slot, i.item_id) for i in obs.items}
        truth_items = {(i.slot, i.item_id) for i in truth.items}
        if obs_items != truth_items:
            mismatches.append(f"items: parsed={sorted(obs_items)} != truth={sorted(truth_items)}")

        # Modal choices
        obs_modals = [(m.index, m.kind, m.choice_id, m.available) for m in sorted(obs.modal_choices, key=lambda x: x.index)]
        truth_modals = [(m.index, m.kind, m.choice_id, m.available) for m in sorted(truth.modal_choices, key=lambda x: x.index)]
        if obs_modals != truth_modals:
            mismatches.append(f"modal_choices: parsed={obs_modals} != truth={truth_modals}")

        # Board & Bench units (skip during modal overlay since modal covers center board tiles!)
        if not truth.modal_choices and truth.phase != "carousel":
            def _unit_sig(u: BoardUnitView) -> tuple[Any, ...]:
                return (u.row, u.col, u.champion_id, u.star, tuple(u.items), u.team, u.permanent_stacks)

            obs_board = sorted(_unit_sig(u) for u in obs.board if u.alive)
            truth_board = sorted(_unit_sig(u) for u in truth.board if u.alive)
            if obs_board != truth_board:
                mismatches.append(f"board: parsed={obs_board} != truth={truth_board}")

            obs_bench = sorted(_unit_sig(u) for u in obs.bench if u.alive)
            truth_bench = sorted(_unit_sig(u) for u in truth.bench if u.alive)
            if obs_bench != truth_bench:
                mismatches.append(f"bench: parsed={obs_bench} != truth={truth_bench}")

            # Loot orbs
            obs_orbs = sorted((o.orb_idx, o.tier) for o in obs.loot_orbs)
            truth_orbs = sorted((o.orb_idx, o.tier) for o in truth.loot_orbs)
            if obs_orbs != truth_orbs:
                mismatches.append(f"loot_orbs: parsed={obs_orbs} != truth={truth_orbs}")

        # Carousel entities & Little Legend
        if truth.phase == "carousel":
            obs_c = {e.slot_idx: (e.champion_id, e.item_id) for e in obs.carousel_entities if e.available}
            truth_c = {e.slot_idx: (e.champion_id, e.item_id) for e in truth.carousel_entities if e.available}
            if obs_c != truth_c:
                mismatches.append(f"carousel_entities: parsed={obs_c} != truth={truth_c}")
            if truth.little_legend_xy is not None:
                if obs.little_legend_xy is None:
                    mismatches.append("little_legend_xy: parsed=None != truth present")
                else:
                    dist = math.hypot(
                        obs.little_legend_xy[0] - truth.little_legend_xy[0],
                        obs.little_legend_xy[1] - truth.little_legend_xy[1],
                    )
                    if dist > 6.0:
                        mismatches.append(
                            f"little_legend_xy drift: parsed={obs.little_legend_xy} truth={truth.little_legend_xy}"
                        )

        # Opponents right rail summary
        obs_opp = {
            o.seat_idx: (o.hp, o.alive, o.level, o.gold_tier, tuple(o.augments))
            for o in obs.opponents
        }
        truth_opp = {
            o.seat_idx: (o.hp, o.alive, o.level, o.gold_tier, tuple(o.augments))
            for o in truth.opponents
        }
        if obs_opp != truth_opp:
            mismatches.append(f"opponents_rail: parsed={obs_opp} != truth={truth_opp}")

        return mismatches
