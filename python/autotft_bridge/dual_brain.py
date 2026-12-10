"""Dual-Brain Real-Time GUI Agent (`PLAN_v3.0.md` §7.4, §8.1, §8.2, §11 M5).

Combines the two real-time decision brains strictly over Player-View 1080p GUI state:
1. Fast neural macro brain (`EntityTransformerPolicy` / `tft_py.EntityTransformer` /
   compatible duck-typed policy) executing masked G2 Contract v1 macro decisions
   (`T = 0.0s ~ 19.5s`, inference `< 25ms` target / `< 30ms` hard SLA).
2. Online CRN positioning brain (`AutoScoutMacro` `T = 19.5s ~ 21.0s` -> `tft-search`
   `OnlineSearchPositioningAdapter` `T = 21.0s ~ 21.3s` -> minimum-swap verified GUI
   drags `T = 21.3s ~ 26.5s`, preserving the `T = 26.5s ~ 30.0s` `3.5s` safety buffer).
3. Neural/value-ranked `CarouselReflexController` priority scoring during carousel rounds.
4. High-Regret tactical event detection (`HighRegretRecord`) feeding counterfactual turns
   back into the `AutoTFT` flywheel (`TrainingAgent` & `OpponentAgent`).

Pure Python 3.11 stdlib + `autotft_bridge` primitives (no numpy/torch required).
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import inspect
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from .auto_scout import AutoScoutMacro, AutoScoutResult
from .carousel import CarouselReflexController, DEFAULT_COMPONENT_WEIGHTS
from .contracts import (
    BENCH_SLOTS,
    BLUE_TILE_OFFSET,
    BOARD_TILES,
    ITEM_SLOTS,
    MODAL_SLOTS,
    SHOP_SLOTS,
    ActionExecutionResult,
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
    GuiAction,
    ItemSlotView,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PickModalChoiceAction,
    PlayerViewObservation,
    RefreshShopAction,
    SellSlotAction,
    SlotKind,
    ToggleShopLockAction,
)
from .input_fsm import ClosedLoopGuiFsm, PrepBudgetTracker
from .layout_1080p import DEFAULT_DATA_DIR, LOOT_ORB_ANCHORS
from .recorder import GameTrajectoryWriter
from .search_integration import (
    OnlineSearchPositioningAdapter,
    PositioningPlanResult,
)
from .tensor_encoder import (
    ACTION_APPLY_ITEM_OR_CONSUMABLE,
    ACTION_BUY_SHOP,
    ACTION_BUY_XP,
    ACTION_COLLECT_LOOT_ORB,
    ACTION_END_PREP_PHASE,
    ACTION_MASK_LEN,
    ACTION_MOVE_OR_SWAP_UNIT,
    ACTION_PICK_MODAL_CHOICE,
    ACTION_REFRESH_SHOP,
    ACTION_SELL_SLOT,
    ACTION_TOGGLE_SHOP_LOCK,
    BLUE_BOARD_SLOTS,
    MASK_ACTION_TYPE_OFFSET,
    MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET,
    MASK_ITEM_SRC_OFFSET,
    MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET,
    MASK_SELL_SLOT_OFFSET,
    MAX_LOOT_ORBS,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TOKEN_DIM,
    UNIT_SLOTS,
    PlayerViewTensorEncoder,
)
from .virtual_client import S19GameData, load_s19_game_data


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VocabLockMismatchError(ValueError):
    """Raised fail-fast when a neural policy's G2 contract/vocab_hash mismatches the encoder."""


class IllegalMaskedActionError(ValueError):
    """Raised when a decoded `(action_type, arg0, arg1)` violates the locked `[2040]` legal mask."""


# ---------------------------------------------------------------------------
# PLAN_v3.0 §8.1 30-Second Prep Window Budget Configuration & Report
# ---------------------------------------------------------------------------

PREP_WINDOW_ORBS_MODALS = "orbs_and_modals"
PREP_WINDOW_MACRO = "macro"
PREP_WINDOW_SCOUT = "scout"
PREP_WINDOW_SEARCH = "search"
PREP_WINDOW_POSITIONING = "positioning"
PREP_WINDOW_BUFFER = "buffer"

ALL_PREP_WINDOWS: tuple[str, ...] = (
    PREP_WINDOW_ORBS_MODALS,
    PREP_WINDOW_MACRO,
    PREP_WINDOW_SCOUT,
    PREP_WINDOW_SEARCH,
    PREP_WINDOW_POSITIONING,
    PREP_WINDOW_BUFFER,
)

# High-value S19 items for carousel craft synergy scoring
_HIGH_VALUE_CARRY_ITEMS: frozenset[str] = frozenset(
    {
        "TFT_Item_InfinityEdge",
        "TFT_Item_LastWhisper",
        "TFT_Item_GuinsoosRageblade",
        "TFT_Item_Deathblade",
        "TFT_Item_GiantSlayer",
        "TFT_Item_RedBuff",
        "TFT_Item_RabadonsDeathcap",
        "TFT_Item_SpearOfShojin",
        "TFT_Item_JeweledGauntlet",
        "TFT_Item_BlueBuff",
        "TFT_Item_ArchangelsStaff",
        "TFT_Item_NashorsTooth",
        "TFT_Item_Bloodthirster",
        "TFT_Item_TitansResolve",
        "TFT_Item_SteraksGage",
        "TFT_Item_EdgeOfNight",
        "TFT_Item_WarmogsArmor",
        "TFT_Item_GargoyleStoneplate",
        "TFT_Item_BrambleVest",
        "TFT_Item_DragonsClaw",
        "TFT_Item_SunfireCape",
        "TFT_Item_Crownguard",
        "TFT_Item_Redemption",
        "TFT_Item_ProtectorsVow",
        "TFT_Item_Evenshroud",
        "TFT_Item_IonicSpark",
    }
)


@dataclass(slots=True)
class DualBrainConfig:
    """Exact `PLAN_v3.0.md` §7.4 & §8.1 real-time prep-window budget & execution settings."""

    data_dir: Path | str | None = None

    # §8.1 cumulative prep window boundaries (seconds out of 30.0s)
    total_prep_sec: float = 30.0
    orbs_modals_end_sec: float = 1.5  # T = 0.0s ~ 1.5s (1.5s budget)
    macro_end_sec: float = 19.5  # T = 1.5s ~ 19.5s (18.0s budget)
    scout_end_sec: float = 21.0  # T = 19.5s ~ 21.0s (1.5s budget)
    search_end_sec: float = 21.3  # T = 21.0s ~ 21.3s (0.3s budget)
    positioning_end_sec: float = 26.5  # T = 21.3s ~ 26.5s (5.2s budget)
    safety_buffer_sec: float = 3.5  # T = 26.5s ~ 30.0s (3.5s safety buffer)

    # §7.4 hard handoff to Auto-Scout + tft-search when remaining prep time <= 6.0s
    hard_search_trigger_remaining_sec: float = 6.0

    # §8.1 per-window latency SLA caps (milliseconds)
    orbs_modals_frame_limit_ms: float = 150.0
    vision_limit_ms: float = 15.0
    inference_target_ms: float = 25.0
    inference_hard_limit_ms: float = 30.0
    readback_limit_ms: float = 180.0
    scout_per_opp_target_ms: float = 90.0
    search_solver_limit_ms: float = 200.0
    positioning_per_drag_target_ms: float = 400.0

    # Safety step & anti-oscillation guards
    max_orbs_modal_steps_per_round: int = 12
    max_macro_steps_per_round: int = 30
    max_consecutive_same_action: int = 3
    max_shop_lock_toggles_per_round: int = 1
    max_move_steps_in_macro: int = 10

    # Inference & G2 lock settings
    deterministic: bool = True
    temperature: float = 1.0
    strict_vocab_lock: bool = True

    # Subsystem toggles
    enable_auto_scout: bool = True
    enable_online_search: bool = True
    suppress_board_to_board_in_macro: bool = True
    prioritize_orbs_in_window1: bool = True
    use_neural_carousel_scoring: bool = True

    # High-regret turn detection thresholds (feeds AutoTFT flywheel TrainingAgent)
    high_regret_hp_loss_threshold: int = 10
    high_regret_winrate_surprise_threshold: float = 0.62

    @property
    def orbs_modals_budget_ms(self) -> float:
        return self.orbs_modals_end_sec * 1000.0

    @property
    def macro_budget_ms(self) -> float:
        return max(0.0, (self.macro_end_sec - self.orbs_modals_end_sec) * 1000.0)

    @property
    def scout_budget_ms(self) -> float:
        return max(0.0, (self.scout_end_sec - self.macro_end_sec) * 1000.0)

    @property
    def search_budget_ms(self) -> float:
        return max(0.0, (self.search_end_sec - self.scout_end_sec) * 1000.0)

    @property
    def positioning_budget_ms(self) -> float:
        return max(0.0, (self.positioning_end_sec - self.search_end_sec) * 1000.0)

    @property
    def safety_buffer_ms(self) -> float:
        return self.safety_buffer_sec * 1000.0

    def make_budget_tracker(self) -> PrepBudgetTracker:
        return PrepBudgetTracker(
            total_prep_sec=self.total_prep_sec,
            orbs_modals_end_sec=self.orbs_modals_end_sec,
            macro_end_sec=self.macro_end_sec,
            scout_end_sec=self.scout_end_sec,
            search_end_sec=self.search_end_sec,
            positioning_end_sec=self.positioning_end_sec,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        if raw.get("data_dir") is not None:
            raw["data_dir"] = str(raw["data_dir"])
        return raw


@dataclass(slots=True)
class PrepWindowBudgetReport:
    """Measured per-round §8.1 30-second prep-phase latency budget telemetry."""

    stage_round: str
    total_prep_budget_sec: float = 30.0

    # Window 1: T = 0.0s ~ 1.5s
    orbs_modals_ms: float = 0.0
    orbs_modals_steps: int = 0
    orbs_modals_mean_frame_ms: float = 0.0
    orbs_modals_max_frame_ms: float = 0.0

    # Window 2: T = 1.5s ~ 19.5s
    macro_ms: float = 0.0
    macro_steps: int = 0
    macro_vision_mean_ms: float = 0.0
    macro_vision_max_ms: float = 0.0
    macro_inference_mean_ms: float = 0.0
    macro_inference_p95_ms: float = 0.0
    macro_inference_max_ms: float = 0.0
    macro_readback_mean_ms: float = 0.0
    macro_readback_max_ms: float = 0.0

    # Window 3: T = 19.5s ~ 21.0s
    scout_ms: float = 0.0
    scout_opponents_count: int = 0
    scout_per_opp_ms: float = 0.0
    scout_returned_home: bool = True

    # Window 4: T = 21.0s ~ 21.3s
    search_ms: float = 0.0
    search_backend: str = "skipped"
    search_combats_run: int = 0
    search_score_gain: float = 0.0

    # Window 5: T = 21.3s ~ 26.5s
    positioning_ms: float = 0.0
    positioning_swaps: int = 0
    positioning_equips: int = 0
    positioning_per_drag_ms: float = 0.0

    # Window 6: T = 26.5s ~ 30.0s
    total_active_ms: float = 0.0
    remaining_buffer_ms: float = 30000.0
    end_prep_trigger: str = "policy_end_prep"

    window_compliance: dict[str, bool] = field(default_factory=dict)
    within_all_budgets: bool = True
    violations: list[str] = field(default_factory=list)

    def evaluate_compliance(self, config: DualBrainConfig) -> bool:
        """Validate all 6 §8.1 prep-phase window budgets & per-step SLA targets."""
        self.total_active_ms = (
            self.orbs_modals_ms
            + self.macro_ms
            + self.scout_ms
            + self.search_ms
            + self.positioning_ms
        )
        self.remaining_buffer_ms = max(0.0, self.total_prep_budget_sec * 1000.0 - self.total_active_ms)
        if self.scout_opponents_count > 0:
            self.scout_per_opp_ms = self.scout_ms / float(self.scout_opponents_count)
        else:
            self.scout_per_opp_ms = 0.0
        total_drags = self.positioning_swaps + self.positioning_equips
        if total_drags > 0:
            self.positioning_per_drag_ms = self.positioning_ms / float(total_drags)
        else:
            self.positioning_per_drag_ms = 0.0

        violations: list[str] = []

        w1_frame_check = (
            self.orbs_modals_mean_frame_ms
            if self.orbs_modals_mean_frame_ms > 0.0
            else self.orbs_modals_max_frame_ms
        )
        w1_ok = (
            self.orbs_modals_ms <= config.orbs_modals_budget_ms
            and w1_frame_check <= config.orbs_modals_frame_limit_ms
        )
        if not w1_ok:
            violations.append(
                f"window1_orbs_modals exceeded: total={self.orbs_modals_ms:.2f}ms "
                f"(limit={config.orbs_modals_budget_ms:.1f}ms), "
                f"mean_frame={w1_frame_check:.2f}ms "
                f"(limit={config.orbs_modals_frame_limit_ms:.1f}ms)"
            )

        infer_p95_eff = (
            self.macro_inference_p95_ms
            if self.macro_inference_p95_ms > 0.0
            else self.macro_inference_max_ms
        )
        w2_ok = (
            self.macro_ms <= config.macro_budget_ms
            and self.macro_vision_mean_ms < config.vision_limit_ms
            and self.macro_inference_mean_ms < config.inference_target_ms
            and infer_p95_eff < config.inference_hard_limit_ms
            and self.macro_readback_mean_ms <= config.readback_limit_ms
        )
        if not w2_ok:
            violations.append(
                f"window2_macro exceeded: total={self.macro_ms:.2f}ms "
                f"(limit={config.macro_budget_ms:.1f}ms), "
                f"vision_mean={self.macro_vision_mean_ms:.2f}ms, "
                f"infer_mean={self.macro_inference_mean_ms:.2f}ms, "
                f"infer_p95={infer_p95_eff:.2f}ms, "
                f"readback_mean={self.macro_readback_mean_ms:.2f}ms"
            )

        w3_ok = self.scout_ms <= config.scout_budget_ms and self.scout_returned_home
        if not w3_ok:
            violations.append(
                f"window3_scout exceeded: total={self.scout_ms:.2f}ms "
                f"(limit={config.scout_budget_ms:.1f}ms), returned_home={self.scout_returned_home}"
            )

        w4_ok = self.search_ms <= config.search_budget_ms
        if not w4_ok:
            violations.append(
                f"window4_search exceeded: total={self.search_ms:.2f}ms "
                f"(limit={config.search_budget_ms:.1f}ms)"
            )

        w5_ok = self.positioning_ms <= config.positioning_budget_ms
        if not w5_ok:
            violations.append(
                f"window5_positioning exceeded: total={self.positioning_ms:.2f}ms "
                f"(limit={config.positioning_budget_ms:.1f}ms)"
            )

        w6_ok = self.remaining_buffer_ms >= config.safety_buffer_ms
        if not w6_ok:
            violations.append(
                f"window6_buffer breached: remaining={self.remaining_buffer_ms:.2f}ms "
                f"< required={config.safety_buffer_ms:.1f}ms"
            )

        self.window_compliance = {
            PREP_WINDOW_ORBS_MODALS: w1_ok,
            PREP_WINDOW_MACRO: w2_ok,
            PREP_WINDOW_SCOUT: w3_ok,
            PREP_WINDOW_SEARCH: w4_ok,
            PREP_WINDOW_POSITIONING: w5_ok,
            PREP_WINDOW_BUFFER: w6_ok,
        }
        self.violations = violations
        self.within_all_budgets = all(self.window_compliance.values())
        return self.within_all_budgets

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_round": self.stage_round,
            "total_prep_budget_sec": round(self.total_prep_budget_sec, 3),
            "orbs_modals_ms": round(self.orbs_modals_ms, 4),
            "orbs_modals_steps": self.orbs_modals_steps,
            "orbs_modals_mean_frame_ms": round(self.orbs_modals_mean_frame_ms, 4),
            "orbs_modals_max_frame_ms": round(self.orbs_modals_max_frame_ms, 4),
            "macro_ms": round(self.macro_ms, 4),
            "macro_steps": self.macro_steps,
            "macro_vision_mean_ms": round(self.macro_vision_mean_ms, 4),
            "macro_vision_max_ms": round(self.macro_vision_max_ms, 4),
            "macro_inference_mean_ms": round(self.macro_inference_mean_ms, 4),
            "macro_inference_p95_ms": round(self.macro_inference_p95_ms, 4),
            "macro_inference_max_ms": round(self.macro_inference_max_ms, 4),
            "macro_readback_mean_ms": round(self.macro_readback_mean_ms, 4),
            "macro_readback_max_ms": round(self.macro_readback_max_ms, 4),
            "scout_ms": round(self.scout_ms, 4),
            "scout_opponents_count": self.scout_opponents_count,
            "scout_per_opp_ms": round(self.scout_per_opp_ms, 4),
            "scout_returned_home": self.scout_returned_home,
            "search_ms": round(self.search_ms, 4),
            "search_backend": self.search_backend,
            "search_combats_run": self.search_combats_run,
            "search_score_gain": round(self.search_score_gain, 5),
            "positioning_ms": round(self.positioning_ms, 4),
            "positioning_swaps": self.positioning_swaps,
            "positioning_equips": self.positioning_equips,
            "positioning_per_drag_ms": round(self.positioning_per_drag_ms, 4),
            "total_active_ms": round(self.total_active_ms, 4),
            "remaining_buffer_ms": round(self.remaining_buffer_ms, 4),
            "end_prep_trigger": self.end_prep_trigger,
            "window_compliance": dict(self.window_compliance),
            "within_all_budgets": self.within_all_budgets,
            "violations": list(self.violations),
        }


# ---------------------------------------------------------------------------
# Locked G2 Contract v1 Action Tuple <-> GuiAction Decoder
# ---------------------------------------------------------------------------


class DualBrainActionDecoder:
    """Bijective G2 Contract v1 converter between `(action_type, arg0, arg1)` and `GuiAction`.

    Enforces 100% `[2040]` legal action mask compliance with zero hidden information.
    """

    @staticmethod
    def unit_slot_to_slot_ref(unit_slot: int) -> tuple[SlotKind, int]:
        """Convert G2 unit slot `0..36` -> `("board", 28..55)` or `("bench", 0..8)`."""
        s = int(unit_slot)
        if 0 <= s < BLUE_BOARD_SLOTS:
            return ("board", BLUE_TILE_OFFSET + s)
        if BLUE_BOARD_SLOTS <= s < UNIT_SLOTS:
            return ("bench", s - BLUE_BOARD_SLOTS)
        raise ValueError(f"G2 unit_slot out of range 0..{UNIT_SLOTS - 1}: {unit_slot}")

    @staticmethod
    def slot_ref_to_unit_slot(kind: SlotKind, index: int) -> int:
        """Convert `("board", 28..55)` or `("bench", 0..8)` -> G2 unit slot `0..36`."""
        idx = int(index)
        if kind == "board":
            if not (BLUE_TILE_OFFSET <= idx < BOARD_TILES):
                raise ValueError(
                    f"Board tile index out of Blue range {BLUE_TILE_OFFSET}..{BOARD_TILES - 1}: {index}"
                )
            return idx - BLUE_TILE_OFFSET
        if kind == "bench":
            if not (0 <= idx < BENCH_SLOTS):
                raise ValueError(f"Bench slot out of range 0..{BENCH_SLOTS - 1}: {index}")
            return BLUE_BOARD_SLOTS + idx
        raise ValueError(f"Unsupported slot kind: {kind!r}")

    @staticmethod
    def tuple_to_mask_indices(action_tuple: tuple[int, int, int]) -> tuple[int, ...] | None:
        """Return all `[2040]` mask positions that MUST equal `1` for `action_tuple`."""
        if len(action_tuple) != 3:
            return None
        a_type, arg0, arg1 = int(action_tuple[0]), int(action_tuple[1]), int(action_tuple[2])

        if a_type == ACTION_BUY_SHOP:
            if not (0 <= arg0 < SHOP_SLOTS):
                return None
            return (MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP, MASK_BUY_SHOP_OFFSET + arg0)

        if a_type == ACTION_REFRESH_SHOP:
            return (MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP,)

        if a_type == ACTION_BUY_XP:
            return (MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP,)

        if a_type == ACTION_PICK_MODAL_CHOICE:
            if not (0 <= arg0 < MODAL_SLOTS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE,
                MASK_PICK_MODAL_OFFSET + arg0,
            )

        if a_type == ACTION_TOGGLE_SHOP_LOCK:
            return (MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK,)

        if a_type == ACTION_SELL_SLOT:
            if not (0 <= arg0 < UNIT_SLOTS):
                return None
            return (MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT, MASK_SELL_SLOT_OFFSET + arg0)

        if a_type == ACTION_MOVE_OR_SWAP_UNIT:
            if not (0 <= arg0 < UNIT_SLOTS and 0 <= arg1 < UNIT_SLOTS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT,
                MASK_MOVE_SRC_OFFSET + arg0,
                MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS + arg1,
            )

        if a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
            if not (0 <= arg0 < ITEM_SLOTS and 0 <= arg1 < UNIT_SLOTS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE,
                MASK_ITEM_SRC_OFFSET + arg0,
                MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS + arg1,
            )

        if a_type == ACTION_COLLECT_LOOT_ORB:
            if not (0 <= arg0 < MAX_LOOT_ORBS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB,
                MASK_COLLECT_ORB_OFFSET + arg0,
            )

        if a_type == ACTION_END_PREP_PHASE:
            return (MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE,)

        return None

    @classmethod
    def is_tuple_legal(
        cls,
        action_tuple: tuple[int, int, int],
        mask: Sequence[int] | bytearray | memoryview,
    ) -> bool:
        """Return `True` iff `action_tuple` is 100% legal under the `[2040]` mask."""
        if len(mask) < ACTION_MASK_LEN:
            return False
        indices = cls.tuple_to_mask_indices(action_tuple)
        if indices is None:
            return False
        return all(int(mask[idx]) == 1 for idx in indices)

    @classmethod
    def encode(cls, action: GuiAction) -> tuple[int, int, int]:
        """Convert a typed `GuiAction` into its canonical locked G2 `(action_type, arg0, arg1)` tuple."""
        if isinstance(action, BuyShopAction):
            if not (0 <= action.slot < SHOP_SLOTS):
                raise ValueError(f"BuyShopAction.slot out of range: {action.slot}")
            return (ACTION_BUY_SHOP, int(action.slot), 0)

        if isinstance(action, RefreshShopAction):
            return (ACTION_REFRESH_SHOP, 0, 0)

        if isinstance(action, BuyXpAction):
            return (ACTION_BUY_XP, 0, 0)

        if isinstance(action, PickModalChoiceAction):
            if not (0 <= action.index < MODAL_SLOTS):
                raise ValueError(f"PickModalChoiceAction.index out of range: {action.index}")
            return (ACTION_PICK_MODAL_CHOICE, int(action.index), 0)

        if isinstance(action, ToggleShopLockAction):
            return (ACTION_TOGGLE_SHOP_LOCK, 0, 0)

        if isinstance(action, SellSlotAction):
            u_slot = cls.slot_ref_to_unit_slot(action.source_kind, action.index)
            return (ACTION_SELL_SLOT, u_slot, 0)

        if isinstance(action, MoveOrSwapUnitAction):
            src_slot = cls.slot_ref_to_unit_slot(action.src_kind, action.src_idx)
            dst_slot = cls.slot_ref_to_unit_slot(action.dst_kind, action.dst_idx)
            return (ACTION_MOVE_OR_SWAP_UNIT, src_slot, dst_slot)

        if isinstance(action, ApplyItemOrConsumableAction):
            if not (0 <= action.item_slot < ITEM_SLOTS):
                raise ValueError(f"ApplyItemOrConsumableAction.item_slot out of range: {action.item_slot}")
            dst_slot = cls.slot_ref_to_unit_slot(action.dst_kind, action.dst_idx)
            return (ACTION_APPLY_ITEM_OR_CONSUMABLE, int(action.item_slot), dst_slot)

        if isinstance(action, CollectLootOrbAction):
            if not (0 <= action.orb_idx < MAX_LOOT_ORBS):
                raise ValueError(f"CollectLootOrbAction.orb_idx out of range: {action.orb_idx}")
            return (ACTION_COLLECT_LOOT_ORB, int(action.orb_idx), 0)

        if isinstance(action, EndPrepPhaseAction):
            return (ACTION_END_PREP_PHASE, 0, 0)

        raise TypeError(f"Unsupported GuiAction: {action!r}")

    @classmethod
    def decode(
        cls,
        action_tuple: tuple[int, int, int],
        obs: PlayerViewObservation,
        mask: Sequence[int] | bytearray | memoryview | None = None,
        strict_mask: bool = True,
    ) -> GuiAction:
        """Convert locked G2 `(action_type, arg0, arg1)` into a typed `GuiAction`.

        When `strict_mask=True` and `mask` is provided, raises `IllegalMaskedActionError`
        if any required bit in the `[2040]` legal mask is `0`.
        """
        if len(action_tuple) != 3:
            raise ValueError(f"Expected 3-tuple (action_type, arg0, arg1), got {action_tuple!r}")
        a_type, arg0, arg1 = int(action_tuple[0]), int(action_tuple[1]), int(action_tuple[2])

        if strict_mask and mask is not None:
            if not cls.is_tuple_legal((a_type, arg0, arg1), mask):
                raise IllegalMaskedActionError(
                    f"Action tuple {(a_type, arg0, arg1)} violates locked G2 [2040] legal mask "
                    f"(phase={obs.phase}, stage_round={obs.stage_round})"
                )

        if a_type == ACTION_BUY_SHOP:
            if not (0 <= arg0 < SHOP_SLOTS):
                raise ValueError(f"BuyShop slot out of range: {arg0}")
            return BuyShopAction(slot=arg0)

        if a_type == ACTION_REFRESH_SHOP:
            return RefreshShopAction()

        if a_type == ACTION_BUY_XP:
            return BuyXpAction()

        if a_type == ACTION_PICK_MODAL_CHOICE:
            if not (0 <= arg0 < MODAL_SLOTS):
                raise ValueError(f"PickModalChoice index out of range: {arg0}")
            return PickModalChoiceAction(index=arg0)

        if a_type == ACTION_TOGGLE_SHOP_LOCK:
            return ToggleShopLockAction()

        if a_type == ACTION_SELL_SLOT:
            kind, idx = cls.unit_slot_to_slot_ref(arg0)
            return SellSlotAction(source_kind=kind, index=idx)

        if a_type == ACTION_MOVE_OR_SWAP_UNIT:
            src_kind, src_idx = cls.unit_slot_to_slot_ref(arg0)
            dst_kind, dst_idx = cls.unit_slot_to_slot_ref(arg1)
            return MoveOrSwapUnitAction(
                src_kind=src_kind,
                src_idx=src_idx,
                dst_kind=dst_kind,
                dst_idx=dst_idx,
            )

        if a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
            if not (0 <= arg0 < ITEM_SLOTS):
                raise ValueError(f"ApplyItemOrConsumable item_slot out of range: {arg0}")
            dst_kind, dst_idx = cls.unit_slot_to_slot_ref(arg1)
            return ApplyItemOrConsumableAction(
                item_slot=arg0,
                dst_kind=dst_kind,
                dst_idx=dst_idx,
            )

        if a_type == ACTION_COLLECT_LOOT_ORB:
            if not (0 <= arg0 < MAX_LOOT_ORBS):
                raise ValueError(f"CollectLootOrb orb_idx out of range: {arg0}")
            orb_xy: tuple[int, int] | None = None
            for orb in obs.loot_orbs:
                if orb.orb_idx == arg0:
                    orb_xy = (int(orb.x), int(orb.y))
                    break
            if orb_xy is None:
                if strict_mask:
                    raise IllegalMaskedActionError(
                        f"CollectLootOrb orb_idx={arg0} not present in observation.loot_orbs"
                    )
                orb_xy = LOOT_ORB_ANCHORS[arg0]
            return CollectLootOrbAction(orb_idx=arg0, x=orb_xy[0], y=orb_xy[1])

        if a_type == ACTION_END_PREP_PHASE:
            return EndPrepPhaseAction()

        raise ValueError(f"Unknown G2 action_type: {a_type}")

    @classmethod
    def legal_tuples(cls, mask: Sequence[int] | bytearray | memoryview) -> list[tuple[int, int, int]]:
        """Enumerate every legal `(action_type, arg0, arg1)` tuple permitted by `mask`."""
        if len(mask) < ACTION_MASK_LEN:
            raise ValueError(f"Mask length {len(mask)} < ACTION_MASK_LEN ({ACTION_MASK_LEN})")
        out: list[tuple[int, int, int]] = []

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP]:
            for slot in range(SHOP_SLOTS):
                if mask[MASK_BUY_SHOP_OFFSET + slot]:
                    out.append((ACTION_BUY_SHOP, slot, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP]:
            out.append((ACTION_REFRESH_SHOP, 0, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP]:
            out.append((ACTION_BUY_XP, 0, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE]:
            for idx in range(MODAL_SLOTS):
                if mask[MASK_PICK_MODAL_OFFSET + idx]:
                    out.append((ACTION_PICK_MODAL_CHOICE, idx, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK]:
            out.append((ACTION_TOGGLE_SHOP_LOCK, 0, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT]:
            for u_slot in range(UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + u_slot]:
                    out.append((ACTION_SELL_SLOT, u_slot, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT]:
            for src in range(UNIT_SLOTS):
                if not mask[MASK_MOVE_SRC_OFFSET + src]:
                    continue
                row_off = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
                for dst in range(UNIT_SLOTS):
                    if mask[row_off + dst]:
                        out.append((ACTION_MOVE_OR_SWAP_UNIT, src, dst))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE]:
            for islot in range(ITEM_SLOTS):
                if not mask[MASK_ITEM_SRC_OFFSET + islot]:
                    continue
                row_off = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS
                for dst in range(UNIT_SLOTS):
                    if mask[row_off + dst]:
                        out.append((ACTION_APPLY_ITEM_OR_CONSUMABLE, islot, dst))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB]:
            for oidx in range(MAX_LOOT_ORBS):
                if mask[MASK_COLLECT_ORB_OFFSET + oidx]:
                    out.append((ACTION_COLLECT_LOOT_ORB, oidx, 0))

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE]:
            out.append((ACTION_END_PREP_PHASE, 0, 0))

        return out

    @classmethod
    def fallback_legal_action(
        cls,
        obs: PlayerViewObservation,
        mask: Sequence[int] | bytearray | memoryview,
    ) -> tuple[tuple[int, int, int], GuiAction]:
        """Return a safe guaranteed-legal fallback action (`PickModalChoice` > `EndPrepPhase` > first legal)."""
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE]:
            for idx in range(MODAL_SLOTS):
                if mask[MASK_PICK_MODAL_OFFSET + idx]:
                    tup = (ACTION_PICK_MODAL_CHOICE, idx, 0)
                    return tup, cls.decode(tup, obs, mask=mask, strict_mask=True)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE]:
            tup = (ACTION_END_PREP_PHASE, 0, 0)
            return tup, EndPrepPhaseAction()
        tuples = cls.legal_tuples(mask)
        if not tuples:
            raise IllegalMaskedActionError(
                f"No legal actions available in mask (phase={obs.phase}, stage_round={obs.stage_round})"
            )
        tup = tuples[0]
        return tup, cls.decode(tup, obs, mask=mask, strict_mask=True)


# ---------------------------------------------------------------------------
# High-Regret Record (Feeds AutoTFT Flywheel TrainingAgent & OpponentAgent)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class HighRegretRecord:
    """Severe combat HP loss or tactical surprise turn exported for counterfactual RL training."""

    game_id: int
    seed: int
    stage_round: str
    stage: int
    round_num: int
    hp_before: int
    hp_after: int
    hp_delta: int
    combat_winner: str
    predicted_value: float
    predicted_winrate: float
    regret_score: float
    reason: str
    policy_model_id: str
    vocab_hash: str
    patch: str
    pre_combat_public_view: dict[str, Any]
    obs_vec: list[float]
    mask_vec: list[int]
    last_action_tuple: tuple[int, int, int]
    last_action_dict: dict[str, Any]
    candidate_opponents_mask: int
    opponent_seat: int | None = None
    final_placement: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": int(self.game_id),
            "seed": int(self.seed),
            "stage_round": str(self.stage_round),
            "stage": int(self.stage),
            "round_num": int(self.round_num),
            "hp_before": int(self.hp_before),
            "hp_after": int(self.hp_after),
            "hp_delta": int(self.hp_delta),
            "combat_winner": str(self.combat_winner),
            "predicted_value": round(float(self.predicted_value), 6),
            "predicted_winrate": round(float(self.predicted_winrate), 6),
            "regret_score": round(float(self.regret_score), 6),
            "reason": str(self.reason),
            "policy_model_id": str(self.policy_model_id),
            "vocab_hash": str(self.vocab_hash),
            "patch": str(self.patch),
            "pre_combat_public_view": self.pre_combat_public_view,
            "obs_vec": [round(float(x), 6) for x in self.obs_vec],
            "mask_vec": [int(b) for b in self.mask_vec],
            "last_action_tuple": [int(x) for x in self.last_action_tuple],
            "last_action_dict": dict(self.last_action_dict),
            "candidate_opponents_mask": int(self.candidate_opponents_mask),
            "opponent_seat": int(self.opponent_seat) if self.opponent_seat is not None else None,
            "final_placement": (
                int(self.final_placement) if self.final_placement is not None else None
            ),
        }


# ---------------------------------------------------------------------------
# Step & Prep-Round Execution Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DualBrainStepDecision:
    action: GuiAction
    action_tuple: tuple[int, int, int]
    log_prob: float
    value: float
    entropy: float
    winrate_pred: float
    inference_ms: float
    window: str
    used_fallback: bool = False


@dataclass(slots=True)
class PrepRoundExecutionResult:
    stage_round: str
    final_obs: PlayerViewObservation
    last_prep_obs: PlayerViewObservation
    budget_report: PrepWindowBudgetReport
    scout_result: AutoScoutResult | None = None
    search_plan: PositioningPlanResult | None = None
    positioning_exec_results: list[ActionExecutionResult] = field(default_factory=list)
    macro_decisions: list[DualBrainStepDecision] = field(default_factory=list)
    action_exec_results: list[ActionExecutionResult] = field(default_factory=list)
    inference_latencies_ms: list[float] = field(default_factory=list)
    audit_mismatches: list[str] = field(default_factory=list)
    pre_combat_value: float = 0.0
    pre_combat_winrate_pred: float = 0.5
    pre_combat_obs_vec: list[float] = field(default_factory=list)
    pre_combat_mask_vec: list[int] = field(default_factory=list)
    pre_combat_last_action_tuple: tuple[int, int, int] = (ACTION_END_PREP_PHASE, 0, 0)
    pre_combat_last_action_dict: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Duck-Typed Policy Adapter (EntityTransformerPolicy / tft_py / Callable)
# ---------------------------------------------------------------------------


def _suppress_action_in_mask(mask: bytearray, action_tuple: tuple[int, int, int]) -> None:
    """Remove a single `(action_type, arg0, arg1)` from `mask` (strictly 1 -> 0 subset)."""
    a_type, arg0, arg1 = int(action_tuple[0]), int(action_tuple[1]), int(action_tuple[2])
    if a_type == ACTION_BUY_SHOP and 0 <= arg0 < SHOP_SLOTS:
        mask[MASK_BUY_SHOP_OFFSET + arg0] = 0
        if not any(mask[MASK_BUY_SHOP_OFFSET + i] for i in range(SHOP_SLOTS)):
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP] = 0
    elif a_type == ACTION_REFRESH_SHOP:
        mask[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP] = 0
    elif a_type == ACTION_BUY_XP:
        mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP] = 0
    elif a_type == ACTION_PICK_MODAL_CHOICE and 0 <= arg0 < MODAL_SLOTS:
        # Only suppress a modal choice if at least one other modal choice remains legal
        remaining = [
            i for i in range(MODAL_SLOTS) if i != arg0 and mask[MASK_PICK_MODAL_OFFSET + i] == 1
        ]
        if remaining:
            mask[MASK_PICK_MODAL_OFFSET + arg0] = 0
    elif a_type == ACTION_TOGGLE_SHOP_LOCK:
        mask[MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK] = 0
    elif a_type == ACTION_SELL_SLOT and 0 <= arg0 < UNIT_SLOTS:
        mask[MASK_SELL_SLOT_OFFSET + arg0] = 0
        if not any(mask[MASK_SELL_SLOT_OFFSET + i] for i in range(UNIT_SLOTS)):
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] = 0
    elif a_type == ACTION_MOVE_OR_SWAP_UNIT and 0 <= arg0 < UNIT_SLOTS and 0 <= arg1 < UNIT_SLOTS:
        row_off = MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS
        mask[row_off + arg1] = 0
        if not any(mask[row_off + j] for j in range(UNIT_SLOTS)):
            mask[MASK_MOVE_SRC_OFFSET + arg0] = 0
        if not any(mask[MASK_MOVE_SRC_OFFSET + i] for i in range(UNIT_SLOTS)):
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] = 0
    elif a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE and 0 <= arg0 < ITEM_SLOTS and 0 <= arg1 < UNIT_SLOTS:
        row_off = MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS
        mask[row_off + arg1] = 0
        if not any(mask[row_off + j] for j in range(UNIT_SLOTS)):
            mask[MASK_ITEM_SRC_OFFSET + arg0] = 0
        if not any(mask[MASK_ITEM_SRC_OFFSET + i] for i in range(ITEM_SLOTS)):
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] = 0
    elif a_type == ACTION_COLLECT_LOOT_ORB and 0 <= arg0 < MAX_LOOT_ORBS:
        mask[MASK_COLLECT_ORB_OFFSET + arg0] = 0
        if not any(mask[MASK_COLLECT_ORB_OFFSET + i] for i in range(MAX_LOOT_ORBS)):
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] = 0


def _restrict_mask_to_orbs_only(mask: bytearray) -> bytearray:
    """Build a strict legal-mask subset permitting ONLY `CollectLootOrb` actions."""
    orb_mask = bytearray(ACTION_MASK_LEN)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB]:
        orb_mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] = 1
        for i in range(MAX_LOOT_ORBS):
            orb_mask[MASK_COLLECT_ORB_OFFSET + i] = mask[MASK_COLLECT_ORB_OFFSET + i]
    return orb_mask


class DualBrainPolicyAdapter:
    """Uniform adapter over `EntityTransformerPolicy`, `tft_py.EntityTransformer`, or callables."""

    def __init__(self, policy: Any, encoder: PlayerViewTensorEncoder) -> None:
        self.policy = policy
        self.encoder = encoder
        self._has_select_action = hasattr(policy, "select_action") and callable(policy.select_action)
        self._has_select_from_obs = hasattr(policy, "select_action_from_observation") and callable(
            policy.select_action_from_observation
        )
        self._is_callable = callable(policy)
        if not (self._has_select_action or self._has_select_from_obs or self._is_callable):
            raise TypeError(
                "Policy must expose `select_action`, `select_action_from_observation`, or be callable."
            )

        self._select_action_kwargs = self._inspect_kwargs(
            policy.select_action if self._has_select_action else None
        )
        self._select_obs_kwargs = self._inspect_kwargs(
            policy.select_action_from_observation if self._has_select_from_obs else None
        )

    @staticmethod
    def _inspect_kwargs(fn: Any) -> set[str] | None:
        """Return accepted keyword param names, or None if `*args/**kwargs` or builtin (PyO3)."""
        if fn is None:
            return set()
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            # PyO3 Rust methods (e.g. `tft_py.EntityTransformer.select_action`) may not expose Python sig
            return None
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return None
        return set(params.keys())

    @property
    def model_id(self) -> str:
        mid = getattr(self.policy, "model_id", None)
        if mid:
            return str(mid)
        if hasattr(self.policy, "metadata_json") and callable(self.policy.metadata_json):
            try:
                import json

                meta = json.loads(self.policy.metadata_json())
                if isinstance(meta, dict) and meta.get("model_id"):
                    return str(meta["model_id"])
            except Exception:
                pass
        return type(self.policy).__name__

    def extract_contract_info(self) -> dict[str, Any]:
        """Inspect G2 contract lock attributes exposed by `policy` (if any)."""
        info: dict[str, Any] = {"has_contract_attrs": False}
        meta_fn = getattr(self.policy, "contract_metadata", None)
        if callable(meta_fn):
            raw = meta_fn()
            if isinstance(raw, dict):
                info["has_contract_attrs"] = True
                for k in ("vocab_hash", "patch", "contract_version", "obs_shape", "action_mask_len"):
                    if k in raw:
                        info[k] = raw[k]

        for attr in ("vocab_hash", "patch", "contract_version", "obs_shape", "action_mask_len"):
            if hasattr(self.policy, attr):
                info["has_contract_attrs"] = True
                val = getattr(self.policy, attr)
                if attr not in info or info[attr] in (None, ""):
                    info[attr] = val
        return info

    def _call_select_action(
        self,
        obs_vec: array,
        mask_vec: bytearray,
        deterministic: bool,
        temperature: float,
        seed: int,
    ) -> Any:
        fn = self.policy.select_action
        kw_allowed = self._select_action_kwargs
        kwargs: dict[str, Any] = {}
        if kw_allowed is None:
            # PyO3 `tft_py.EntityTransformer.select_action` accepts (obs, mask, deterministic, temperature, seed)
            kwargs = {
                "deterministic": deterministic,
                "temperature": temperature,
                "seed": seed,
            }
        else:
            if "deterministic" in kw_allowed:
                kwargs["deterministic"] = deterministic
            if "temperature" in kw_allowed:
                kwargs["temperature"] = temperature
            if "seed" in kw_allowed:
                kwargs["seed"] = seed

        try:
            return fn(obs_vec, mask_vec, **kwargs)
        except TypeError:
            # Some custom adapters expect Python lists instead of `array('f')` / `bytearray`
            try:
                return fn(list(obs_vec), list(mask_vec), **kwargs)
            except TypeError:
                return fn(obs_vec, mask_vec)

    def _call_select_from_obs(
        self,
        obs: PlayerViewObservation,
        deterministic: bool,
        temperature: float,
        seed: int,
    ) -> Any:
        fn = self.policy.select_action_from_observation
        kw_allowed = self._select_obs_kwargs
        kwargs: dict[str, Any] = {}
        if kw_allowed is None:
            kwargs = {
                "deterministic": deterministic,
                "temperature": temperature,
                "seed": seed,
            }
        else:
            if "deterministic" in kw_allowed:
                kwargs["deterministic"] = deterministic
            if "temperature" in kw_allowed:
                kwargs["temperature"] = temperature
            if "seed" in kw_allowed:
                kwargs["seed"] = seed
        try:
            return fn(obs, self.encoder, **kwargs)
        except TypeError:
            return fn(obs, self.encoder)

    def _normalize_output(
        self,
        raw: Any,
        obs: PlayerViewObservation,
        mask_vec: bytearray,
    ) -> tuple[tuple[int, int, int], GuiAction, dict[str, float]]:
        meta: dict[str, float] = {
            "log_prob": 0.0,
            "value": 0.0,
            "entropy": 0.0,
            "winrate_pred": 0.5,
            "reported_latency_ms": 0.0,
        }
        action_obj: Any = raw

        # Shape 1: `(GuiAction | tuple, info_dict)` from `select_action_from_observation`
        if (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[1], dict)
        ):
            action_obj = raw[0]
            info = raw[1]
            meta["log_prob"] = float(info.get("log_prob", 0.0))
            meta["value"] = float(info.get("value", 0.0))
            meta["entropy"] = float(info.get("entropy", 0.0))
            meta["winrate_pred"] = float(info.get("winrate_pred", 0.5))
            meta["reported_latency_ms"] = float(info.get("latency_ms", 0.0))

        # Shape 2: `dict` from `tft_py.EntityTransformer.select_action` or `EntityTransformerPolicy.select_action`
        elif isinstance(raw, dict):
            action_obj = raw.get("action")
            if action_obj is None and "gui_action" in raw:
                action_obj = raw["gui_action"]
            meta["log_prob"] = float(raw.get("log_prob", 0.0))
            meta["value"] = float(raw.get("value", 0.0))
            meta["entropy"] = float(raw.get("entropy", 0.0))
            meta["winrate_pred"] = float(raw.get("winrate_pred", 0.5))
            meta["reported_latency_ms"] = float(raw.get("latency_ms", 0.0))

        # Convert normalized `action_obj` -> `(action_tuple, GuiAction)` under strict mask
        if isinstance(action_obj, (tuple, list)) and len(action_obj) == 3:
            tup = (int(action_obj[0]), int(action_obj[1]), int(action_obj[2]))
            gui_action = DualBrainActionDecoder.decode(tup, obs, mask=mask_vec, strict_mask=True)
            return tup, gui_action, meta

        if isinstance(
            action_obj,
            (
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
            ),
        ):
            tup = DualBrainActionDecoder.encode(action_obj)
            if not DualBrainActionDecoder.is_tuple_legal(tup, mask_vec):
                raise IllegalMaskedActionError(
                    f"Policy emitted illegal GuiAction {action_obj!r} (tuple={tup}) under G2 mask"
                )
            return tup, action_obj, meta

        raise TypeError(f"Unsupported policy output payload: {raw!r}")

    def infer(
        self,
        obs: PlayerViewObservation,
        obs_vec: array,
        mask_vec: bytearray,
        mask_modified: bool,
        deterministic: bool,
        temperature: float,
        seed: int,
    ) -> tuple[tuple[int, int, int], GuiAction, dict[str, float], float]:
        """Run one policy inference step and return `(tuple, GuiAction, meta, elapsed_ms)`."""
        t0 = time.perf_counter()
        if self._has_select_action:
            raw = self._call_select_action(obs_vec, mask_vec, deterministic, temperature, seed)
        elif self._has_select_from_obs:
            raw = self._call_select_from_obs(obs, deterministic, temperature, seed)
        else:
            raw = self.policy(obs_vec, mask_vec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tup, gui_act, meta = self._normalize_output(raw, obs, mask_vec)
        return tup, gui_act, meta, elapsed_ms

    def evaluate_state_value(
        self,
        obs_vec: array,
        mask_vec: bytearray,
    ) -> tuple[float, float] | None:
        """Query neural critic `(value, winrate_pred)` for carousel ranking if supported."""
        if not self._has_select_action:
            return None
        try:
            raw = self._call_select_action(
                obs_vec,
                mask_vec,
                deterministic=True,
                temperature=1.0,
                seed=0,
            )
        except Exception:
            return None
        if isinstance(raw, dict):
            return (float(raw.get("value", 0.0)), float(raw.get("winrate_pred", 0.5)))
        return None


# ---------------------------------------------------------------------------
# Dual-Brain Real-Time GUI Agent
# ---------------------------------------------------------------------------


class DualBrainAgent:
    """Dual-Brain Real-Time GUI Agent coordinating neural macro + Auto-Scout + tft-search + Carousel."""

    def __init__(
        self,
        policy: Any,
        encoder: PlayerViewTensorEncoder | None = None,
        search_adapter: OnlineSearchPositioningAdapter | None = None,
        auto_scout: AutoScoutMacro | None = None,
        carousel_ctrl: CarouselReflexController | None = None,
        config: DualBrainConfig | None = None,
    ) -> None:
        self.config = config if config is not None else DualBrainConfig()
        data_dir = self.config.data_dir if self.config.data_dir is not None else DEFAULT_DATA_DIR
        self.data_dir = Path(data_dir)
        self.encoder = encoder if encoder is not None else PlayerViewTensorEncoder(self.data_dir)
        self.data: S19GameData = load_s19_game_data(self.data_dir)
        self.policy = policy
        self.policy_adapter = DualBrainPolicyAdapter(policy, self.encoder)
        self.search_adapter = search_adapter
        self.auto_scout = auto_scout
        self.carousel_ctrl = carousel_ctrl

        # Enforce G2 Contract v1 `vocab_hash` lock at startup (fail-fast on mismatch!)
        self.contract_verification: dict[str, Any] = self.verify_contract_lock()

        # Per-game mutable runtime state
        self._game_id: int = 0
        self._seed: int = 0
        self._step_counter: int = 0
        self._round_id: str = ""
        self._failed_tuples_this_round: set[tuple[int, int, int]] = set()
        self._shop_lock_toggles_this_round: int = 0
        self._move_steps_this_round: int = 0
        self._recent_action_tuples: list[tuple[int, int, int]] = []
        self._last_pre_combat_snapshot: dict[str, Any] | None = None
        self.high_regret_records: list[HighRegretRecord] = []
        self.budget_reports: list[PrepWindowBudgetReport] = []

    @property
    def model_id(self) -> str:
        return self.policy_adapter.model_id

    @property
    def vocab_hash(self) -> str:
        return self.encoder.vocab_hash

    @property
    def patch(self) -> str:
        return self.encoder.patch

    def verify_contract_lock(self) -> dict[str, Any]:
        """Enforce G2 Contract v1 `vocab_hash`, `contract_version`, `obs_shape`, & `action_mask_len`."""
        info = self.policy_adapter.extract_contract_info()
        expected_hash = self.encoder.vocab_hash
        expected_patch = self.encoder.patch

        if info["has_contract_attrs"] and self.config.strict_vocab_lock:
            p_hash = str(info.get("vocab_hash", "") or "")
            if not p_hash or p_hash != expected_hash:
                raise VocabLockMismatchError(
                    f"G2 vocab_hash lock mismatch for policy '{self.model_id}': "
                    f"policy.vocab_hash={p_hash!r} != encoder.vocab_hash={expected_hash!r} "
                    f"(encoder patch={expected_patch!r})"
                )

            if "contract_version" in info and info["contract_version"] is not None:
                p_ver = int(info["contract_version"])
                if p_ver != OBS_CONTRACT_VERSION:
                    raise VocabLockMismatchError(
                        f"G2 contract_version mismatch: policy={p_ver} != expected={OBS_CONTRACT_VERSION}"
                    )

            if "obs_shape" in info and info["obs_shape"] is not None:
                p_shape = list(info["obs_shape"])
                if p_shape != [NUM_TOKENS, TOKEN_DIM]:
                    raise VocabLockMismatchError(
                        f"G2 obs_shape mismatch: policy={p_shape} != expected={[NUM_TOKENS, TOKEN_DIM]}"
                    )

            if "action_mask_len" in info and info["action_mask_len"] is not None:
                p_mlen = int(info["action_mask_len"])
                if p_mlen != ACTION_MASK_LEN:
                    raise VocabLockMismatchError(
                        f"G2 action_mask_len mismatch: policy={p_mlen} != expected={ACTION_MASK_LEN}"
                    )

        return {
            "locked": True,
            "strict_vocab_lock": bool(self.config.strict_vocab_lock),
            "model_id": self.model_id,
            "encoder_vocab_hash": expected_hash,
            "policy_vocab_hash": str(info.get("vocab_hash", expected_hash) or expected_hash),
            "patch": expected_patch,
            "contract_version": OBS_CONTRACT_VERSION,
            "obs_shape": [NUM_TOKENS, TOKEN_DIM],
            "action_mask_len": ACTION_MASK_LEN,
        }

    def reset_game(self, game_id: int = 0, seed: int = 0) -> None:
        """Reset all per-game tracking buffers before starting a new 8-player match."""
        self._game_id = int(game_id)
        self._seed = int(seed)
        self._step_counter = 0
        self._round_id = ""
        self._failed_tuples_this_round.clear()
        self._shop_lock_toggles_this_round = 0
        self._move_steps_this_round = 0
        self._recent_action_tuples.clear()
        self._last_pre_combat_snapshot = None
        self.high_regret_records.clear()
        self.budget_reports.clear()

    def _reset_round_guards(self, stage_round: str) -> None:
        self._round_id = stage_round
        self._failed_tuples_this_round.clear()
        self._shop_lock_toggles_this_round = 0
        self._move_steps_this_round = 0
        self._recent_action_tuples.clear()

    def notify_action_failed(self, action: GuiAction) -> None:
        """Block repeating an action that failed visual readback verification this round."""
        try:
            self._failed_tuples_this_round.add(DualBrainActionDecoder.encode(action))
        except Exception:
            pass

    def _apply_round_safety_mask(self, raw_mask: bytearray) -> tuple[bytearray, bool]:
        """Return `(effective_mask, was_modified)` suppressing failed/oscillating actions only.

        NEVER enables any action that is `0` in `raw_mask` (strictly a subset of G2 legal mask).
        """
        eff = bytearray(raw_mask)
        modified = False

        # Suppress actions that already failed visual readback this round
        for failed_tup in self._failed_tuples_this_round:
            if DualBrainActionDecoder.is_tuple_legal(failed_tup, eff):
                _suppress_action_in_mask(eff, failed_tup)
                modified = True

        # Prevent ToggleShopLock oscillation loops
        if (
            self._shop_lock_toggles_this_round >= self.config.max_shop_lock_toggles_per_round
            and eff[MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK]
        ):
            _suppress_action_in_mask(eff, (ACTION_TOGGLE_SHOP_LOCK, 0, 0))
            modified = True

        # Cap macro MoveOrSwapUnit steps so policy leaves positioning fine-tuning to tft-search
        if (
            self._move_steps_this_round >= self.config.max_move_steps_in_macro
            and eff[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT]
        ):
            eff[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] = 0
            modified = True

        # When Window 4/5 `tft-search` online positioning is enabled, suppress redundant
        # board->board tile shuffles in Window 2 macro while keeping bench->board deploys,
        # bench<->board swaps, and board->bench moves 100% legal!
        if (
            self.config.enable_online_search
            and self.config.suppress_board_to_board_in_macro
            and eff[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT]
        ):
            any_src_remaining = False
            for src in range(UNIT_SLOTS):
                if not eff[MASK_MOVE_SRC_OFFSET + src]:
                    continue
                if src < BLUE_BOARD_SLOTS:
                    row_off = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
                    for dst in range(BLUE_BOARD_SLOTS):
                        if eff[row_off + dst]:
                            eff[row_off + dst] = 0
                            modified = True
                    # Keep board->bench moves legal if any remain for this src
                    if any(eff[row_off + dst] for dst in range(BLUE_BOARD_SLOTS, UNIT_SLOTS)):
                        any_src_remaining = True
                    else:
                        eff[MASK_MOVE_SRC_OFFSET + src] = 0
                        modified = True
                else:
                    any_src_remaining = True
            if not any_src_remaining:
                eff[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] = 0
                modified = True

        # Prevent move oscillation & self-inverse occupied-slot swap ping-pong:
        # swapping two occupied slots `(6, src, dst)` is its own inverse, so suppress
        # BOTH `(6, src, dst)` and `(6, dst, src)` for the remainder of the prep round!
        for prev_t in self._recent_action_tuples:
            if prev_t[0] == ACTION_MOVE_OR_SWAP_UNIT:
                for blocked_move in (
                    (ACTION_MOVE_OR_SWAP_UNIT, prev_t[1], prev_t[2]),
                    (ACTION_MOVE_OR_SWAP_UNIT, prev_t[2], prev_t[1]),
                ):
                    if DualBrainActionDecoder.is_tuple_legal(blocked_move, eff):
                        _suppress_action_in_mask(eff, blocked_move)
                        modified = True

        if self._recent_action_tuples:
            last_t = self._recent_action_tuples[-1]

            # Prevent repeating the exact same move/sell/item/lock tuple consecutively
            consec = 0
            for t in reversed(self._recent_action_tuples):
                if t == last_t:
                    consec += 1
                else:
                    break
            if (
                consec >= self.config.max_consecutive_same_action
                and last_t[0] not in (ACTION_BUY_XP, ACTION_REFRESH_SHOP, ACTION_END_PREP_PHASE)
                and DualBrainActionDecoder.is_tuple_legal(last_t, eff)
            ):
                _suppress_action_in_mask(eff, last_t)
                modified = True

        return eff, modified

    def select_macro_step(
        self,
        obs: PlayerViewObservation,
        window: str = PREP_WINDOW_MACRO,
        mask_override: bytearray | None = None,
        step_seed: int | None = None,
    ) -> DualBrainStepDecision:
        """Select one strictly G2-masked `GuiAction` using the neural policy."""
        if obs.stage_round != self._round_id:
            self._reset_round_guards(obs.stage_round)

        obs_vec = self.encoder.encode_observation(obs, self_seat=0)
        raw_mask = (
            bytearray(mask_override)
            if mask_override is not None
            else self.encoder.compute_legal_action_mask(obs)
        )
        eff_mask, modified = self._apply_round_safety_mask(raw_mask)
        if mask_override is not None:
            modified = True

        self._step_counter += 1
        eff_seed = (
            int(step_seed)
            if step_seed is not None
            else (self._seed * 131 + self._step_counter) & 0x7FFF_FFFF
        )

        used_fallback = False
        try:
            action_tuple, gui_action, meta, infer_ms = self.policy_adapter.infer(
                obs=obs,
                obs_vec=obs_vec,
                mask_vec=eff_mask,
                mask_modified=modified,
                deterministic=self.config.deterministic,
                temperature=self.config.temperature,
                seed=eff_seed,
            )
            # Final double-check against the original unmodified G2 legal action mask!
            if not self.encoder.is_gui_action_legal(obs, gui_action, mask=raw_mask):
                raise IllegalMaskedActionError(
                    f"Action {gui_action!r} failed final G2 encoder legality check"
                )
        except IllegalMaskedActionError:
            t_fb = time.perf_counter()
            action_tuple, gui_action = DualBrainActionDecoder.fallback_legal_action(obs, eff_mask)
            infer_ms = (time.perf_counter() - t_fb) * 1000.0
            meta = {"log_prob": 0.0, "value": 0.0, "entropy": 0.0, "winrate_pred": 0.5}
            used_fallback = True

        # Update round anti-oscillation telemetry
        if action_tuple[0] == ACTION_TOGGLE_SHOP_LOCK:
            self._shop_lock_toggles_this_round += 1
        elif action_tuple[0] == ACTION_MOVE_OR_SWAP_UNIT:
            self._move_steps_this_round += 1
        self._recent_action_tuples.append(action_tuple)

        return DualBrainStepDecision(
            action=gui_action,
            action_tuple=action_tuple,
            log_prob=float(meta["log_prob"]),
            value=float(meta["value"]),
            entropy=float(meta["entropy"]),
            winrate_pred=float(meta["winrate_pred"]),
            inference_ms=float(infer_ms),
            window=window,
            used_fallback=used_fallback,
        )

    # -----------------------------------------------------------------------
    # Carousel Neural/Value-Ranked Priority Scorer (PLAN §8.2 Item 3)
    # -----------------------------------------------------------------------

    def _domain_carousel_score(
        self,
        item_id: str,
        champion_id: str,
        last_prep_obs: PlayerViewObservation | None,
    ) -> float:
        score = 0.0
        if item_id in self.data.items:
            if not self.data.is_component(item_id):
                score += 12.0
            else:
                score += DEFAULT_COMPONENT_WEIGHTS.get(item_id, 5.2)
                if last_prep_obs is not None:
                    loose = [
                        it.item_id
                        for it in last_prep_obs.items
                        if self.data.is_component(it.item_id)
                    ]
                    for u in last_prep_obs.board:
                        for ui in u.items:
                            if self.data.is_component(ui):
                                loose.append(ui)
                    best_craft = 0.0
                    for lc in loose:
                        crafted = self.data.craft_result(item_id, lc)
                        if crafted is not None:
                            best_craft = max(
                                best_craft,
                                4.5 if crafted in _HIGH_VALUE_CARRY_ITEMS else 2.2,
                            )
                    score += best_craft

        ch = self.data.champions.get(champion_id)
        if ch is not None:
            score += float(ch.get("cost", 1)) * 1.25
            if last_prep_obs is not None:
                owned_c1 = sum(
                    1
                    for u in list(last_prep_obs.board) + list(last_prep_obs.bench)
                    if u.champion_id == champion_id and u.star == 1
                )
                if owned_c1 >= 2:
                    score += 7.5  # completes 2-star!
                elif owned_c1 == 1:
                    score += 2.5  # builds pair
                for t in ch.get("traits", []):
                    score += min(3, last_prep_obs.active_traits.get(t, 0)) * 0.65
        return score

    def _neural_carousel_value_bonus(
        self,
        item_id: str,
        champion_id: str,
        last_prep_obs: PlayerViewObservation | None,
    ) -> float:
        if not self.config.use_neural_carousel_scoring or last_prep_obs is None:
            return 0.0
        # Build a hypothetical Player-View observation with the candidate unit + item added
        used_bench = {u.col for u in last_prep_obs.bench}
        free_bench = next((s for s in range(BENCH_SLOTS) if s not in used_bench), None)
        used_items = {it.slot for it in last_prep_obs.items}
        free_item = next((s for s in range(ITEM_SLOTS) if s not in used_items), None)

        hyp_bench = list(last_prep_obs.bench)
        if free_bench is not None and champion_id in self.data.champions:
            hyp_bench.append(
                BoardUnitView(
                    unit_id=999,
                    champion_id=champion_id,
                    star=1,
                    row=-1,
                    col=free_bench,
                    items=[],
                )
            )
        hyp_items = list(last_prep_obs.items)
        if free_item is not None and item_id in self.data.items:
            hyp_items.append(ItemSlotView(slot=free_item, item_id=item_id, is_consumable=False))

        hyp_obs = PlayerViewObservation(
            phase="prep",
            stage_round=last_prep_obs.stage_round,
            stage=last_prep_obs.stage,
            round_num=last_prep_obs.round_num,
            prep_remaining_sec=last_prep_obs.prep_remaining_sec,
            gold=last_prep_obs.gold,
            level=last_prep_obs.level,
            xp_to_next=last_prep_obs.xp_to_next,
            streak=last_prep_obs.streak,
            hp=last_prep_obs.hp,
            free_rerolls=last_prep_obs.free_rerolls,
            shop_locked=last_prep_obs.shop_locked,
            shop=list(last_prep_obs.shop),
            board=list(last_prep_obs.board),
            bench=hyp_bench,
            items=hyp_items,
            modal_choices=[],
            opponents=list(last_prep_obs.opponents),
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=last_prep_obs.candidate_opponents_mask,
            active_traits=dict(last_prep_obs.active_traits),
            placement_if_done=None,
            frame_seq=last_prep_obs.frame_seq,
            timestamp_monotonic=last_prep_obs.timestamp_monotonic,
            viewed_seat=0,
            augments=list(last_prep_obs.augments),
            occluded=False,
        )
        obs_vec = self.encoder.encode_observation(hyp_obs, self_seat=0)
        mask_vec = self.encoder.compute_legal_action_mask(hyp_obs)
        val_pair = self.policy_adapter.evaluate_state_value(obs_vec, mask_vec)
        if val_pair is None:
            return 0.0
        val, wr = val_pair
        # Keep bonus bounded so numerical spikes from untrained weights cannot break ranking
        bounded_val = max(-5.0, min(5.0, val))
        bounded_wr = max(0.0, min(1.0, wr))
        return 1.5 * bounded_val + 2.0 * (bounded_wr - 0.5)

    def make_carousel_scorer(
        self,
        last_prep_obs: PlayerViewObservation | None = None,
    ) -> Callable[[str, str], float]:
        """Return a cached neural+value `(item_id, champion_id) -> float` carousel scorer."""
        cache: dict[tuple[str, str], float] = {}

        def _score(item_id: str, champion_id: str) -> float:
            key = (item_id, champion_id)
            cached = cache.get(key)
            if cached is not None:
                return cached
            val = self._domain_carousel_score(
                item_id, champion_id, last_prep_obs
            ) + self._neural_carousel_value_bonus(item_id, champion_id, last_prep_obs)
            cache[key] = val
            return val

        return _score

    # -----------------------------------------------------------------------
    # Complete 6-Window §8.1 Prep-Phase Orchestration
    # -----------------------------------------------------------------------

    def run_prep_phase(
        self,
        fsm: ClosedLoopGuiFsm,
        initial_obs: PlayerViewObservation,
        auto_scout: AutoScoutMacro | None = None,
        search_adapter: OnlineSearchPositioningAdapter | None = None,
        audit_fn: Callable[[PlayerViewObservation, str], list[str]] | None = None,
        traj_writer: GameTrajectoryWriter | None = None,
        seed_offset: int = 0,
        vision_latency_probe: Callable[[], int] | None = None,
        vision_latencies_source: list[float] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> PrepRoundExecutionResult:
        """Execute one complete prep round enforcing all 6 `PLAN_v3.0.md` §8.1 budget windows."""
        now_fn = clock_fn if clock_fn is not None else time.perf_counter
        eff_scout = auto_scout if auto_scout is not None else self.auto_scout
        eff_search = search_adapter if search_adapter is not None else self.search_adapter

        cur_obs = initial_obs
        stage_round = cur_obs.stage_round
        self._reset_round_guards(stage_round)

        tracker = self.config.make_budget_tracker()
        t_prep_start = now_fn()
        tracker.start_prep(t_prep_start)

        budget = PrepWindowBudgetReport(
            stage_round=stage_round,
            total_prep_budget_sec=self.config.total_prep_sec,
        )
        result = PrepRoundExecutionResult(
            stage_round=stage_round,
            final_obs=cur_obs,
            last_prep_obs=cur_obs,
            budget_report=budget,
        )

        def _run_audit(obs_to_check: PlayerViewObservation, ctx: str) -> list[str]:
            if audit_fn is None or obs_to_check.occluded:
                return []
            mismatches = audit_fn(obs_to_check, ctx)
            if mismatches:
                result.audit_mismatches.extend(mismatches)
            return mismatches

        def _execute_and_log(
            decision: DualBrainStepDecision,
            before_obs: PlayerViewObservation,
            ctx_tag: str,
        ) -> tuple[ActionExecutionResult, PlayerViewObservation]:
            exec_res = fsm.execute(decision.action, before_obs=before_obs)
            result.action_exec_results.append(exec_res)
            after_obs = fsm.last_observation or fsm.refresh_observation()
            mismatches = _run_audit(after_obs, f"{ctx_tag}:{stage_round}:{decision.action.action_type}")
            if traj_writer is not None:
                traj_writer.log_prep_step(before_obs, exec_res, mismatches)
            if not exec_res.success:
                self.notify_action_failed(decision.action)
            return exec_res, after_obs

        # ===================================================================
        # Window 1: T = 0.0s ~ 1.5s — Orbs & Modals (Augments / Anvils)
        # ===================================================================
        t_w1_start = now_fn()
        w1_frame_ms: list[float] = []
        for _w1_step in range(self.config.max_orbs_modal_steps_per_round):
            if cur_obs.phase != "prep":
                break
            if (now_fn() - t_w1_start) * 1000.0 >= self.config.orbs_modals_budget_ms:
                break

            avail_modals = [m for m in cur_obs.modal_choices if m.available]
            has_orbs = bool(cur_obs.loot_orbs) and self.config.prioritize_orbs_in_window1
            if not avail_modals and not has_orbs:
                break

            t_step = now_fn()
            if avail_modals:
                # G2 legal mask strictly permits ONLY PickModalChoice -> neural policy chooses!
                dec = self.select_macro_step(cur_obs, window=PREP_WINDOW_ORBS_MODALS)
            else:
                raw_mask = self.encoder.compute_legal_action_mask(cur_obs)
                orb_mask = _restrict_mask_to_orbs_only(raw_mask)
                if not orb_mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB]:
                    break
                dec = self.select_macro_step(
                    cur_obs,
                    window=PREP_WINDOW_ORBS_MODALS,
                    mask_override=orb_mask,
                )

            result.macro_decisions.append(dec)
            result.inference_latencies_ms.append(dec.inference_ms)
            exec_res, cur_obs = _execute_and_log(dec, cur_obs, "w1_orbs_modals")
            step_ms = (now_fn() - t_step) * 1000.0
            w1_frame_ms.append(step_ms)
            budget.orbs_modals_steps += 1
            if not exec_res.success and not avail_modals:
                # Avoid stalling Window 1 on a stubborn orb if all orbs are already blocked
                remaining_orbs = [
                    o
                    for o in cur_obs.loot_orbs
                    if (ACTION_COLLECT_LOOT_ORB, o.orb_idx, 0) not in self._failed_tuples_this_round
                ]
                if not remaining_orbs:
                    break

        budget.orbs_modals_ms = max(0.0, (now_fn() - t_w1_start) * 1000.0)
        budget.orbs_modals_mean_frame_ms = (
            (sum(w1_frame_ms) / float(len(w1_frame_ms))) if w1_frame_ms else 0.0
        )
        budget.orbs_modals_max_frame_ms = max(w1_frame_ms) if w1_frame_ms else 0.0

        # ===================================================================
        # Window 2: T = 1.5s ~ 19.5s — EntityTransformer Neural Macro Loop
        # ===================================================================
        t_w2_start = now_fn()
        w2_infer_ms: list[float] = []
        w2_readback_ms: list[float] = []
        w2_vis_start_idx = len(vision_latencies_source) if vision_latencies_source is not None else 0
        end_prep_trigger = "macro_step_cap"
        last_decision: DualBrainStepDecision | None = None

        for _step_i in range(self.config.max_macro_steps_per_round):
            if cur_obs.phase != "prep":
                end_prep_trigger = f"phase_changed:{cur_obs.phase}"
                break

            w2_elapsed_ms = (now_fn() - t_w2_start) * 1000.0
            total_elapsed_sec = now_fn() - t_prep_start
            if w2_elapsed_ms >= self.config.macro_budget_ms or total_elapsed_sec >= self.config.macro_end_sec:
                end_prep_trigger = "macro_window_timeout"
                break

            if cur_obs.prep_remaining_sec <= self.config.hard_search_trigger_remaining_sec:
                end_prep_trigger = "hard_search_trigger"
                break

            dec = self.select_macro_step(cur_obs, window=PREP_WINDOW_MACRO)
            last_decision = dec
            result.macro_decisions.append(dec)
            result.inference_latencies_ms.append(dec.inference_ms)
            w2_infer_ms.append(dec.inference_ms)

            if isinstance(dec.action, EndPrepPhaseAction):
                end_prep_trigger = "policy_end_prep"
                break

            exec_res, cur_obs = _execute_and_log(dec, cur_obs, "w2_macro")
            w2_readback_ms.append(exec_res.latency_ms)
            budget.macro_steps += 1

        budget.macro_ms = max(0.0, (now_fn() - t_w2_start) * 1000.0)
        budget.end_prep_trigger = end_prep_trigger
        if w2_infer_ms:
            s_inf = sorted(w2_infer_ms)
            p95_idx = min(len(s_inf) - 1, max(0, int(round(0.95 * (len(s_inf) - 1)))))
            budget.macro_inference_mean_ms = sum(s_inf) / float(len(s_inf))
            budget.macro_inference_p95_ms = s_inf[p95_idx]
            budget.macro_inference_max_ms = s_inf[-1]
        if w2_readback_ms:
            budget.macro_readback_mean_ms = sum(w2_readback_ms) / len(w2_readback_ms)
            budget.macro_readback_max_ms = max(w2_readback_ms)
        if vision_latencies_source is not None and len(vision_latencies_source) > w2_vis_start_idx:
            w2_vis = vision_latencies_source[w2_vis_start_idx:]
            budget.macro_vision_mean_ms = sum(w2_vis) / len(w2_vis)
            budget.macro_vision_max_ms = max(w2_vis)

        # Ensure any late-appearing modal (e.g. triggered by orb/level) is resolved before scouting
        if cur_obs.phase == "prep" and any(m.available for m in cur_obs.modal_choices):
            for _ in range(4):
                if not any(m.available for m in cur_obs.modal_choices) or cur_obs.phase != "prep":
                    break
                dec = self.select_macro_step(cur_obs, window=PREP_WINDOW_ORBS_MODALS)
                result.macro_decisions.append(dec)
                result.inference_latencies_ms.append(dec.inference_ms)
                _, cur_obs = _execute_and_log(dec, cur_obs, "late_modal")

        # ===================================================================
        # Window 3: T = 19.5s ~ 21.0s — AutoScoutMacro 7-Opponent Scouting
        # ===================================================================
        is_pvp_prep = cur_obs.stage >= 2 and cur_obs.round_num not in (4, 7)
        scout_res: AutoScoutResult | None = None
        if (
            self.config.enable_auto_scout
            and eff_scout is not None
            and cur_obs.phase == "prep"
            and is_pvp_prep
            and not any(m.available for m in cur_obs.modal_choices)
        ):
            t_w3_start = now_fn()
            scout_res = eff_scout.run(initial_obs=cur_obs)
            w3_ms = max(0.0, (now_fn() - t_w3_start) * 1000.0)
            budget.scout_ms = w3_ms
            budget.scout_opponents_count = scout_res.opponents_scouted
            budget.scout_returned_home = scout_res.returned_home
            result.scout_result = scout_res

            cur_obs = fsm.refresh_observation()
            _run_audit(cur_obs, f"w3_post_scout:{stage_round}")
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

        # ===================================================================
        # Window 4: T = 21.0s ~ 21.3s — tft-search CRN Online Positioning
        # ===================================================================
        search_plan: PositioningPlanResult | None = None
        if (
            self.config.enable_online_search
            and eff_search is not None
            and cur_obs.phase == "prep"
            and is_pvp_prep
            and (scout_res is None or scout_res.returned_home)
            and not any(m.available for m in cur_obs.modal_choices)
        ):
            t_w4_start = now_fn()
            scouted_map = dict(scout_res.opponents) if scout_res is not None else None
            cand_mask = (
                scout_res.candidate_opponents_mask
                if scout_res is not None
                else cur_obs.candidate_opponents_mask
            )
            search_plan = eff_search.plan(
                cur_obs,
                scouted_opponents=scouted_map,
                candidate_opponents_mask=cand_mask,
                seed_offset=seed_offset,
            )
            w4_ms = max(0.0, (now_fn() - t_w4_start) * 1000.0)
            budget.search_ms = w4_ms
            budget.search_backend = search_plan.used_backend
            budget.search_combats_run = search_plan.total_combats_run
            budget.search_score_gain = search_plan.score_gain
            result.search_plan = search_plan

        # ===================================================================
        # Window 5: T = 21.3s ~ 26.5s — Minimum-Swap Drag + Readback Verify
        # ===================================================================
        if search_plan is not None and search_plan.actions and cur_obs.phase == "prep":
            t_w5_start = now_fn()
            moves_aborted = False
            for mv in search_plan.move_actions:
                if cur_obs.phase != "prep":
                    break
                if (now_fn() - t_w5_start) * 1000.0 >= self.config.positioning_budget_ms:
                    break
                if tracker.current_window(now_fn()) == PREP_WINDOW_BUFFER:
                    break
                if cur_obs.get_board_unit(mv.src_idx) is None:
                    moves_aborted = True
                    break
                exec_res = fsm.execute(mv, before_obs=cur_obs)
                result.positioning_exec_results.append(exec_res)
                result.action_exec_results.append(exec_res)
                after_obs = fsm.last_observation or fsm.refresh_observation()
                mismatches = _run_audit(after_obs, f"w5_move:{stage_round}")
                if traj_writer is not None:
                    traj_writer.log_prep_step(cur_obs, exec_res, mismatches)
                cur_obs = after_obs
                if exec_res.success:
                    budget.positioning_swaps += 1
                else:
                    moves_aborted = True
                    break

            if not moves_aborted and cur_obs.phase == "prep":
                for eq in search_plan.equip_actions:
                    if cur_obs.phase != "prep":
                        break
                    if (now_fn() - t_w5_start) * 1000.0 >= self.config.positioning_budget_ms:
                        break
                    if tracker.current_window(now_fn()) == PREP_WINDOW_BUFFER:
                        break
                    if cur_obs.get_item_slot(eq.item_slot) is None:
                        continue
                    if cur_obs.get_board_unit(eq.dst_idx) is None:
                        continue
                    exec_res = fsm.execute(eq, before_obs=cur_obs)
                    result.positioning_exec_results.append(exec_res)
                    result.action_exec_results.append(exec_res)
                    after_obs = fsm.last_observation or fsm.refresh_observation()
                    mismatches = _run_audit(after_obs, f"w5_equip:{stage_round}")
                    if traj_writer is not None:
                        traj_writer.log_prep_step(cur_obs, exec_res, mismatches)
                    cur_obs = after_obs
                    if exec_res.success:
                        budget.positioning_equips += 1

            budget.positioning_ms = max(0.0, (now_fn() - t_w5_start) * 1000.0)
            if scout_res is not None:
                cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)

        # Snapshot pre-combat Player-View tensor & critic estimate for High-Regret logging!
        pre_obs_vec = self.encoder.encode_observation(cur_obs, self_seat=0)
        pre_mask_vec = self.encoder.compute_legal_action_mask(cur_obs)
        pre_val = last_decision.value if last_decision is not None else 0.0
        pre_wr = last_decision.winrate_pred if last_decision is not None else 0.5
        if last_decision is None:
            eval_pair = self.policy_adapter.evaluate_state_value(pre_obs_vec, pre_mask_vec)
            if eval_pair is not None:
                pre_val, pre_wr = eval_pair
        last_tup = (
            last_decision.action_tuple
            if last_decision is not None
            else (ACTION_END_PREP_PHASE, 0, 0)
        )
        last_act_dict = (
            asdict(last_decision.action)
            if last_decision is not None
            else asdict(EndPrepPhaseAction())
        )

        result.last_prep_obs = cur_obs
        result.pre_combat_value = pre_val
        result.pre_combat_winrate_pred = pre_wr
        result.pre_combat_obs_vec = list(pre_obs_vec)
        result.pre_combat_mask_vec = list(pre_mask_vec)
        result.pre_combat_last_action_tuple = last_tup
        result.pre_combat_last_action_dict = last_act_dict

        self._last_pre_combat_snapshot = {
            "stage_round": cur_obs.stage_round,
            "stage": cur_obs.stage,
            "round_num": cur_obs.round_num,
            "hp_before": cur_obs.hp,
            "predicted_value": pre_val,
            "predicted_winrate": pre_wr,
            "public_view": self.encoder.observation_to_public_view_dict(cur_obs, self_seat=0),
            "obs_vec": result.pre_combat_obs_vec,
            "mask_vec": result.pre_combat_mask_vec,
            "last_action_tuple": last_tup,
            "last_action_dict": last_act_dict,
            "candidate_opponents_mask": cur_obs.candidate_opponents_mask,
        }

        # ===================================================================
        # Window 6: T = 26.5s ~ 30.0s — Safety Buffer & Emit EndPrepPhase
        # ===================================================================
        budget.evaluate_compliance(self.config)
        self.budget_reports.append(budget)

        if cur_obs.phase == "prep":
            end_action = EndPrepPhaseAction()
            exec_res = fsm.execute(end_action, before_obs=cur_obs)
            result.action_exec_results.append(exec_res)
            after_obs = fsm.last_observation or fsm.refresh_observation()
            mismatches = _run_audit(after_obs, f"w6_end_prep:{stage_round}")
            if traj_writer is not None:
                traj_writer.log_prep_step(cur_obs, exec_res, mismatches)
            cur_obs = after_obs

        result.final_obs = cur_obs
        return result

    # -----------------------------------------------------------------------
    # High-Regret Combat Feedback Logging (PLAN §9.1 TrainingAgent / OpponentAgent)
    # -----------------------------------------------------------------------

    def record_combat_outcome(
        self,
        stage_round: str,
        stage: int,
        round_num: int,
        hp_before: int,
        hp_after: int,
        winner: str,
        opponent_seat: int | None = None,
        candidate_opponents_mask: int | None = None,
    ) -> HighRegretRecord | None:
        """Detect & record a `HighRegretRecord` on severe HP loss, lethal, or value surprise."""
        snap = self._last_pre_combat_snapshot
        if snap is None:
            return None

        hp_delta = int(hp_after) - int(hp_before)
        pred_val = float(snap["predicted_value"])
        pred_wr = float(snap["predicted_winrate"])

        reasons: list[str] = []
        if hp_after <= 0 and winner != "Blue":
            reasons.append("lethal_elimination")
        if hp_delta <= -self.config.high_regret_hp_loss_threshold:
            reasons.append("severe_hp_loss")
        if winner == "Red" and pred_wr >= self.config.high_regret_winrate_surprise_threshold:
            reasons.append("value_surprise")

        if not reasons:
            return None

        # Regret score combines magnitude of HP loss, lethal penalty, and winrate overconfidence
        hp_loss_mag = float(max(0, -hp_delta))
        wr_surprise = max(0.0, pred_wr - (1.0 if winner == "Blue" else 0.0))
        lethal_bonus = 15.0 if hp_after <= 0 else 0.0
        regret_score = hp_loss_mag + 10.0 * wr_surprise + lethal_bonus

        eff_cand_mask = (
            int(candidate_opponents_mask)
            if candidate_opponents_mask is not None
            else int(snap["candidate_opponents_mask"])
        )
        rec = HighRegretRecord(
            game_id=self._game_id,
            seed=self._seed,
            stage_round=str(stage_round),
            stage=int(stage),
            round_num=int(round_num),
            hp_before=int(hp_before),
            hp_after=int(hp_after),
            hp_delta=hp_delta,
            combat_winner=str(winner),
            predicted_value=pred_val,
            predicted_winrate=pred_wr,
            regret_score=regret_score,
            reason="+".join(reasons),
            policy_model_id=self.model_id,
            vocab_hash=self.vocab_hash,
            patch=self.patch,
            pre_combat_public_view=dict(snap["public_view"]),
            obs_vec=list(snap["obs_vec"]),
            mask_vec=list(snap["mask_vec"]),
            last_action_tuple=tuple(snap["last_action_tuple"]),
            last_action_dict=dict(snap["last_action_dict"]),
            candidate_opponents_mask=eff_cand_mask,
            opponent_seat=int(opponent_seat) if opponent_seat is not None else None,
            final_placement=None,
        )
        self.high_regret_records.append(rec)
        return rec

    def finalize_game_high_regret(self, final_placement: int) -> list[HighRegretRecord]:
        """Backfill final match placement onto all `HighRegretRecord`s from the current game."""
        pl = int(final_placement)
        for rec in self.high_regret_records:
            rec.final_placement = pl
        return list(self.high_regret_records)


__all__ = [
    "ALL_PREP_WINDOWS",
    "DualBrainActionDecoder",
    "DualBrainAgent",
    "DualBrainConfig",
    "DualBrainPolicyAdapter",
    "DualBrainStepDecision",
    "HighRegretRecord",
    "IllegalMaskedActionError",
    "PREP_WINDOW_BUFFER",
    "PREP_WINDOW_MACRO",
    "PREP_WINDOW_ORBS_MODALS",
    "PREP_WINDOW_POSITIONING",
    "PREP_WINDOW_SCOUT",
    "PREP_WINDOW_SEARCH",
    "PrepRoundExecutionResult",
    "PrepWindowBudgetReport",
    "VocabLockMismatchError",
]
