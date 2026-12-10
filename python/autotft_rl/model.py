"""Player-View Stat-Conditioned Entity Transformer Wrapper & G2 Contract Lock
(`PLAN_v3.0.md` §7.1, §7.2, §9.2 G2, §11 M5).

Wraps Rust `tft_py.EntityTransformer` (deterministic IEEE-754 f32, Multi-Head
Self-Attention + Pre-LN + GELU FFN + Two-Step Autoregressive Parameterized
Pointer Head) with:
- Strict G2 Contract v1 validation (`contract_version == 1`, FNV-1a `vocab_hash`,
  `obs_shape == [75, 32]`, `action_mask_len == 2040`, `patch`).
- 100% legal action mask compliance checking & `GuiAction` <-> `(a_type, arg0, arg1)`
  codec for direct `autotft_bridge` Dual-Brain integration.
- Rolling `< 30ms` inference latency tracking (`mean/p50/p95/p99/max`).
- Versioned checkpoint save/load with full provenance metadata (`model_id`,
  `parent_id`, `patch`, `vocab_hash`, `training_steps`, `eval_metrics`).
- CardsFormer cross-patch `hot_migrate_patch(...)` support.
- Optional PyTorch `TorchEntityTransformer` (`nn.Module`) mirror with 1:1
  `export_weights_json`/`load_weights_json` interop, cleanly guarded when
  `torch` is not installed.

Pure Python 3.11 stdlib + `tft_py` (zero mandatory third-party packages).
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Locked G2 Contract v1 Constants (identical to Rust `tft-macro-env` & bridge)
# ---------------------------------------------------------------------------

OBS_CONTRACT_VERSION: int = 1
NUM_TOKENS: int = 75
TOKEN_DIM: int = 32
OBS_FLAT_LEN: int = NUM_TOKENS * TOKEN_DIM  # 2400
NUM_ACTION_TYPES: int = 10
ACTION_MASK_LEN: int = 2040

BLUE_BOARD_SLOTS: int = 28
BENCH_SLOTS: int = 9
UNIT_SLOTS: int = BLUE_BOARD_SLOTS + BENCH_SLOTS  # 37
BLUE_TILE_OFFSET: int = 28
BOARD_TILES: int = 56
SHOP_SLOTS: int = 5
MODAL_SLOTS: int = 4
ITEM_SLOTS: int = 15
MAX_LOOT_ORBS: int = 8

ACTION_BUY_SHOP: int = 0
ACTION_REFRESH_SHOP: int = 1
ACTION_BUY_XP: int = 2
ACTION_PICK_MODAL_CHOICE: int = 3
ACTION_TOGGLE_SHOP_LOCK: int = 4
ACTION_SELL_SLOT: int = 5
ACTION_MOVE_OR_SWAP_UNIT: int = 6
ACTION_APPLY_ITEM_OR_CONSUMABLE: int = 7
ACTION_COLLECT_LOOT_ORB: int = 8
ACTION_END_PREP_PHASE: int = 9

MASK_ACTION_TYPE_OFFSET: int = 0
MASK_BUY_SHOP_OFFSET: int = 10
MASK_PICK_MODAL_OFFSET: int = 15
MASK_SELL_SLOT_OFFSET: int = 19
MASK_MOVE_SRC_OFFSET: int = 56
MASK_MOVE_DST_OFFSET: int = 93
MASK_ITEM_SRC_OFFSET: int = 1462
MASK_ITEM_DST_OFFSET: int = 1477
MASK_COLLECT_ORB_OFFSET: int = 2032

DEFAULT_LATENCY_BUDGET_MS: float = 30.0

_FNV1A_64_OFFSET_BASIS: int = 0xCBF29CE484222325
_FNV1A_64_PRIME: int = 0x100000001B3
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF
_BUILTIN_CONSUMABLE_IDS: tuple[str, ...] = (
    "TFT_Item_ChampionDuplicator",
    "TFT_Item_LesserChampionDuplicator",
    "TFT_Item_MagneticRemover",
    "TFT_Item_Reforger",
)

# Optional PyTorch interop (never required on pure Python 3.11)
try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    TORCH_AVAILABLE: bool = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False


class ContractValidationError(ValueError):
    """Raised when a model's G2 contract metadata mismatches the active datapack/encoder."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def import_tft_py() -> Any:
    """Imports the compiled Rust PyO3 `tft_py` extension from `crates/tft-py/python`."""
    try:
        import tft_py  # type: ignore

        return tft_py
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        pyd_dir = repo_root / "crates" / "tft-py" / "python"
        if str(pyd_dir) not in sys.path:
            sys.path.insert(0, str(pyd_dir))
        import tft_py  # type: ignore

        return tft_py


def _fnv1a_64_hex(text: str) -> str:
    h = _FNV1A_64_OFFSET_BASIS
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * _FNV1A_64_PRIME) & _U64_MASK
    return f"{h:016x}"


def resolve_contract_metadata(
    data_dir: str | Path,
    *,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Resolves the locked G2 Contract v1 metadata (`vocab_hash`, `patch`, `obs_shape`, etc.)
    for `data_dir`, preferring `autotft_bridge.tensor_encoder.PlayerViewTensorEncoder` or
    `tft_py.macro_env_contract_metadata` and falling back to canonical JSON hashing.
    """
    root = Path(data_dir)
    try:
        from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # type: ignore

        enc = PlayerViewTensorEncoder(root)
        return enc.contract_metadata()
    except Exception:
        pass

    try:
        mod = tft_py_mod if tft_py_mod is not None else import_tft_py()
        if hasattr(mod, "macro_env_contract_metadata"):
            raw = mod.macro_env_contract_metadata(str(root))
            return json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception:
        pass

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    raw_champs = json.loads((root / "champions.json").read_text(encoding="utf-8"))
    raw_items = json.loads((root / "items.json").read_text(encoding="utf-8"))
    raw_ta = json.loads((root / "traits_and_augments.json").read_text(encoding="utf-8"))

    set_id = str(manifest.get("set_id", "S19"))
    patch = str(manifest.get("patch", "19.1b"))
    champions = sorted(str(c["id"]) for c in raw_champs)
    items = sorted({str(i["id"]) for i in raw_items}.union(_BUILTIN_CONSUMABLE_IDS))
    traits = sorted(str(t["id"]) for t in raw_ta.get("traits", []))
    augments = sorted(str(a["id"]) for a in raw_ta.get("augments", []))

    payload = (
        f"v{OBS_CONTRACT_VERSION}|{set_id}|{patch}"
        f"|C:{','.join(champions)}"
        f"|I:{','.join(items)}"
        f"|T:{','.join(traits)}"
        f"|A:{','.join(augments)}"
        f"|OBS:{NUM_TOKENS}x{TOKEN_DIM}"
        f"|MASK:{ACTION_MASK_LEN}"
    )
    return {
        "contract_version": OBS_CONTRACT_VERSION,
        "set_id": set_id,
        "patch": patch,
        "vocab_hash": _fnv1a_64_hex(payload),
        "obs_shape": [NUM_TOKENS, TOKEN_DIM],
        "action_mask_len": ACTION_MASK_LEN,
        "num_action_types": NUM_ACTION_TYPES,
        "champion_count": len(champions),
        "item_count": len(items),
        "trait_count": len(traits),
        "augment_count": len(augments),
        "champions": champions,
        "items": items,
        "traits": traits,
        "augments": augments,
    }


# ---------------------------------------------------------------------------
# Action Legality & Codec (`(a_type, arg0, arg1)` <-> `GuiAction`)
# ---------------------------------------------------------------------------


def is_action_tuple_legal(
    mask: Sequence[int] | bytes | bytearray | memoryview,
    action: tuple[int, int, int],
) -> bool:
    """Returns `True` iff `(a_type, arg0, arg1)` is 100% legal under the `[2040]` G2 mask."""
    if len(mask) < ACTION_MASK_LEN:
        return False
    a_type, arg0, arg1 = int(action[0]), int(action[1]), int(action[2])
    if not (0 <= a_type < NUM_ACTION_TYPES):
        return False
    if mask[MASK_ACTION_TYPE_OFFSET + a_type] != 1:
        return False

    if a_type == ACTION_BUY_SHOP:
        return 0 <= arg0 < SHOP_SLOTS and mask[MASK_BUY_SHOP_OFFSET + arg0] == 1
    if a_type in (ACTION_REFRESH_SHOP, ACTION_BUY_XP, ACTION_TOGGLE_SHOP_LOCK, ACTION_END_PREP_PHASE):
        return True
    if a_type == ACTION_PICK_MODAL_CHOICE:
        return 0 <= arg0 < MODAL_SLOTS and mask[MASK_PICK_MODAL_OFFSET + arg0] == 1
    if a_type == ACTION_SELL_SLOT:
        return 0 <= arg0 < UNIT_SLOTS and mask[MASK_SELL_SLOT_OFFSET + arg0] == 1
    if a_type == ACTION_MOVE_OR_SWAP_UNIT:
        if not (0 <= arg0 < UNIT_SLOTS and 0 <= arg1 < UNIT_SLOTS):
            return False
        return (
            mask[MASK_MOVE_SRC_OFFSET + arg0] == 1
            and mask[MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS + arg1] == 1
        )
    if a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
        if not (0 <= arg0 < ITEM_SLOTS and 0 <= arg1 < UNIT_SLOTS):
            return False
        return (
            mask[MASK_ITEM_SRC_OFFSET + arg0] == 1
            and mask[MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS + arg1] == 1
        )
    if a_type == ACTION_COLLECT_LOOT_ORB:
        return 0 <= arg0 < MAX_LOOT_ORBS and mask[MASK_COLLECT_ORB_OFFSET + arg0] == 1
    return False


def unit_slot_to_kind_index(unit_slot: int) -> tuple[str, int]:
    """Converts unified G2 unit slot (`0..27` Blue board, `28..36` bench) to `(kind, index)`."""
    u = int(unit_slot)
    if 0 <= u < BLUE_BOARD_SLOTS:
        return ("board", BLUE_TILE_OFFSET + u)
    if BLUE_BOARD_SLOTS <= u < UNIT_SLOTS:
        return ("bench", u - BLUE_BOARD_SLOTS)
    raise ValueError(f"Unified unit slot out of range 0..36: {unit_slot}")


def kind_index_to_unit_slot(kind: str, index: int) -> int:
    """Converts `("board", tile_id 28..55)` or `("bench", slot 0..8)` to unified `0..36`."""
    idx = int(index)
    if kind == "board":
        if BLUE_TILE_OFFSET <= idx < BOARD_TILES:
            return idx - BLUE_TILE_OFFSET
        if 0 <= idx < BLUE_BOARD_SLOTS:
            return idx
        raise ValueError(f"Board tile_id out of Blue half range: {index}")
    if kind == "bench":
        if 0 <= idx < BENCH_SLOTS:
            return BLUE_BOARD_SLOTS + idx
        raise ValueError(f"Bench slot out of range 0..8: {index}")
    raise ValueError(f"Unknown slot kind: {kind!r}")


def action_tuple_to_gui_action(
    action: tuple[int, int, int],
    obs: Optional[Any] = None,
) -> Any:
    """Converts a locked G2 `(a_type, arg0, arg1)` tuple into an `autotft_bridge.contracts.GuiAction`."""
    from autotft_bridge.contracts import (  # type: ignore
        ApplyItemOrConsumableAction,
        BuyShopAction,
        BuyXpAction,
        CollectLootOrbAction,
        EndPrepPhaseAction,
        MoveOrSwapUnitAction,
        PickModalChoiceAction,
        RefreshShopAction,
        SellSlotAction,
        ToggleShopLockAction,
    )

    a_type, arg0, arg1 = int(action[0]), int(action[1]), int(action[2])
    if a_type == ACTION_BUY_SHOP:
        return BuyShopAction(slot=arg0)
    if a_type == ACTION_REFRESH_SHOP:
        return RefreshShopAction()
    if a_type == ACTION_BUY_XP:
        return BuyXpAction()
    if a_type == ACTION_PICK_MODAL_CHOICE:
        return PickModalChoiceAction(index=arg0)
    if a_type == ACTION_TOGGLE_SHOP_LOCK:
        return ToggleShopLockAction()
    if a_type == ACTION_SELL_SLOT:
        kind, idx = unit_slot_to_kind_index(arg0)
        return SellSlotAction(source_kind=kind, index=idx)  # type: ignore[arg-type]
    if a_type == ACTION_MOVE_OR_SWAP_UNIT:
        s_kind, s_idx = unit_slot_to_kind_index(arg0)
        d_kind, d_idx = unit_slot_to_kind_index(arg1)
        return MoveOrSwapUnitAction(
            src_kind=s_kind,  # type: ignore[arg-type]
            src_idx=s_idx,
            dst_kind=d_kind,  # type: ignore[arg-type]
            dst_idx=d_idx,
        )
    if a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
        d_kind, d_idx = unit_slot_to_kind_index(arg1)
        return ApplyItemOrConsumableAction(
            item_slot=arg0,
            dst_kind=d_kind,  # type: ignore[arg-type]
            dst_idx=d_idx,
        )
    if a_type == ACTION_COLLECT_LOOT_ORB:
        ox, oy = 340 + (arg0 % 4) * 80, 540 + (arg0 // 4) * 80
        if obs is not None and hasattr(obs, "loot_orbs"):
            for orb in obs.loot_orbs:
                if int(orb.orb_idx) == arg0:
                    ox, oy = int(orb.x), int(orb.y)
                    break
        return CollectLootOrbAction(orb_idx=arg0, x=ox, y=oy)
    if a_type == ACTION_END_PREP_PHASE:
        return EndPrepPhaseAction()
    raise ValueError(f"Unsupported G2 action_type: {a_type}")


def gui_action_to_action_tuple(action: Any) -> tuple[int, int, int]:
    """Converts a `GuiAction` dataclass or recorded JSON dict into `(a_type, arg0, arg1)`."""
    if isinstance(action, Mapping):
        a_type = str(action.get("action_type", ""))
        if a_type == "BuyShop":
            return (ACTION_BUY_SHOP, int(action["slot"]), 0)
        if a_type == "RefreshShop":
            return (ACTION_REFRESH_SHOP, 0, 0)
        if a_type == "BuyXp":
            return (ACTION_BUY_XP, 0, 0)
        if a_type == "PickModalChoice":
            return (ACTION_PICK_MODAL_CHOICE, int(action["index"]), 0)
        if a_type == "ToggleShopLock":
            return (ACTION_TOGGLE_SHOP_LOCK, 0, 0)
        if a_type == "SellSlot":
            u = kind_index_to_unit_slot(str(action["source_kind"]), int(action["index"]))
            return (ACTION_SELL_SLOT, u, 0)
        if a_type == "MoveOrSwapUnit":
            src = kind_index_to_unit_slot(str(action["src_kind"]), int(action["src_idx"]))
            dst = kind_index_to_unit_slot(str(action["dst_kind"]), int(action["dst_idx"]))
            return (ACTION_MOVE_OR_SWAP_UNIT, src, dst)
        if a_type == "ApplyItemOrConsumable":
            dst = kind_index_to_unit_slot(str(action["dst_kind"]), int(action["dst_idx"]))
            return (ACTION_APPLY_ITEM_OR_CONSUMABLE, int(action["item_slot"]), dst)
        if a_type == "CollectLootOrb":
            return (ACTION_COLLECT_LOOT_ORB, int(action["orb_idx"]), 0)
        if a_type == "EndPrepPhase":
            return (ACTION_END_PREP_PHASE, 0, 0)
        raise ValueError(f"Unknown recorded action dict: {action!r}")

    a_name = getattr(action, "action_type", type(action).__name__)
    if a_name == "BuyShop":
        return (ACTION_BUY_SHOP, int(action.slot), 0)
    if a_name == "RefreshShop":
        return (ACTION_REFRESH_SHOP, 0, 0)
    if a_name == "BuyXp":
        return (ACTION_BUY_XP, 0, 0)
    if a_name == "PickModalChoice":
        return (ACTION_PICK_MODAL_CHOICE, int(action.index), 0)
    if a_name == "ToggleShopLock":
        return (ACTION_TOGGLE_SHOP_LOCK, 0, 0)
    if a_name == "SellSlot":
        return (ACTION_SELL_SLOT, kind_index_to_unit_slot(action.source_kind, action.index), 0)
    if a_name == "MoveOrSwapUnit":
        return (
            ACTION_MOVE_OR_SWAP_UNIT,
            kind_index_to_unit_slot(action.src_kind, action.src_idx),
            kind_index_to_unit_slot(action.dst_kind, action.dst_idx),
        )
    if a_name == "ApplyItemOrConsumable":
        return (
            ACTION_APPLY_ITEM_OR_CONSUMABLE,
            int(action.item_slot),
            kind_index_to_unit_slot(action.dst_kind, action.dst_idx),
        )
    if a_name == "CollectLootOrb":
        return (ACTION_COLLECT_LOOT_ORB, int(action.orb_idx), 0)
    if a_name == "EndPrepPhase":
        return (ACTION_END_PREP_PHASE, 0, 0)
    raise ValueError(f"Unsupported GuiAction object: {action!r}")


# ---------------------------------------------------------------------------
# Latency Tracking
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


class LatencyTracker:
    """Rolling inference latency tracker enforcing the `< 30ms` budget."""

    def __init__(self, window: int = 2048, budget_ms: float = DEFAULT_LATENCY_BUDGET_MS) -> None:
        self.window = max(16, int(window))
        self.budget_ms = float(budget_ms)
        self._samples: deque[float] = deque(maxlen=self.window)
        self.total_calls: int = 0
        self.over_budget_calls: int = 0

    def record(self, latency_ms: float) -> None:
        val = max(0.0, float(latency_ms))
        self._samples.append(val)
        self.total_calls += 1
        if val >= self.budget_ms:
            self.over_budget_calls += 1

    def reset(self) -> None:
        self._samples.clear()
        self.total_calls = 0
        self.over_budget_calls = 0

    def summary(self) -> dict[str, Any]:
        if not self._samples:
            return {
                "count": 0,
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
                "budget_ms": self.budget_ms,
                "over_budget_calls": 0,
                "within_budget": True,
            }
        ordered = sorted(self._samples)
        mean_ms = statistics.fmean(ordered)
        p50 = _percentile(ordered, 0.50)
        p95 = _percentile(ordered, 0.95)
        p99 = _percentile(ordered, 0.99)
        mx = ordered[-1]
        return {
            "count": self.total_calls,
            "window_count": len(ordered),
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "p99_ms": round(p99, 4),
            "max_ms": round(mx, 4),
            "budget_ms": self.budget_ms,
            "over_budget_calls": self.over_budget_calls,
            "within_budget": (mean_ms < self.budget_ms) and (p95 < self.budget_ms),
        }


# ---------------------------------------------------------------------------
# Configuration & Policy Wrapper (`EntityTransformerPolicy`)
# ---------------------------------------------------------------------------


@dataclass
class EntityTransformerConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_dim: int = 128
    seed: int = 2026
    lr: float = 3e-4
    weight_decay: float = 1e-4
    vocab_hash: str = ""
    patch: str = "19.1b"
    model_id: str = "TFT-A0"
    parent_id: Optional[str] = None
    latency_budget_ms: float = DEFAULT_LATENCY_BUDGET_MS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityTransformerConfig":
        return cls(
            d_model=int(data.get("d_model", 64)),
            n_heads=int(data.get("n_heads", 4)),
            n_layers=int(data.get("n_layers", 2)),
            ffn_dim=int(data.get("ffn_dim", 128)),
            seed=int(data.get("seed", 2026)),
            lr=float(data.get("lr", 3e-4)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            vocab_hash=str(data.get("vocab_hash", "")),
            patch=str(data.get("patch", "19.1b")),
            model_id=str(data.get("model_id", "TFT-A0")),
            parent_id=data.get("parent_id"),
            latency_budget_ms=float(data.get("latency_budget_ms", DEFAULT_LATENCY_BUDGET_MS)),
        )


def _normalize_single_obs(obs: Any) -> Any:
    """Normalizes single observation input (`array('f')`, `memoryview`, `bytes`, or `list[float]`)."""
    if isinstance(obs, (array, memoryview, bytes, bytearray)):
        return obs
    return array("f", obs)


def _normalize_single_mask(mask: Any) -> Any:
    """Normalizes single mask input (`bytearray`, `bytes`, `memoryview`, or `list[int]`)."""
    if isinstance(mask, (bytes, bytearray, memoryview)):
        return mask
    return bytearray(int(x) for x in mask)


class EntityTransformerPolicy:
    """High-level G2-locked wrapper around Rust `tft_py.EntityTransformer`.

    Enforces `contract_version == 1`, `vocab_hash`, `[75, 32]` observation shape,
    `[2040]` legal action mask compliance, `< 30ms` latency auditing, versioned
    checkpoint metadata, and CardsFormer cross-patch hot migration.
    """

    def __init__(
        self,
        config: Optional[EntityTransformerConfig] = None,
        *,
        data_dir: Optional[str | Path] = None,
        backend: Optional[Any] = None,
        tft_py_mod: Optional[Any] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        cfg = config if config is not None else EntityTransformerConfig()
        contract_meta: Optional[dict[str, Any]] = None
        if data_dir is not None:
            contract_meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
            if not cfg.vocab_hash:
                cfg = EntityTransformerConfig(
                    **{
                        **cfg.to_dict(),
                        "vocab_hash": str(contract_meta["vocab_hash"]),
                        "patch": str(contract_meta["patch"]),
                    }
                )

        self._config: EntityTransformerConfig = cfg
        self._model_id: str = str(cfg.model_id)
        self._parent_id: Optional[str] = cfg.parent_id
        self._eval_metrics: dict[str, Any] = {}
        self._metadata: dict[str, Any] = dict(metadata or {})
        self._metadata.setdefault("model_id", self._model_id)
        self._metadata.setdefault("parent_id", self._parent_id)
        self._metadata.setdefault("created_at", utc_now_iso())

        if backend is not None:
            self._backend = backend
        else:
            mod = tft_py_mod if tft_py_mod is not None else import_tft_py()
            if not hasattr(mod, "EntityTransformer"):
                raise RuntimeError(
                    "tft_py.EntityTransformer is not available in the loaded tft_py module"
                )
            self._backend = mod.EntityTransformer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                ffn_dim=cfg.ffn_dim,
                seed=cfg.seed,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                vocab_hash=cfg.vocab_hash,
                patch=cfg.patch,
            )

        self._latency = LatencyTracker(budget_ms=cfg.latency_budget_ms)
        self.illegal_action_count: int = 0
        self.migration_history: list[dict[str, Any]] = list(
            self._metadata.get("migration_history", [])
        )

        # Keep metadata synchronized with backend contract
        self._metadata["patch"] = self.patch
        self._metadata["vocab_hash"] = self.vocab_hash
        self._metadata["contract_version"] = self.contract_version

        if contract_meta is not None:
            self.validate_contract(
                expected_vocab_hash=str(contract_meta["vocab_hash"]),
                expected_patch=str(contract_meta["patch"]),
                expected_contract_version=int(contract_meta["contract_version"]),
            )

    @classmethod
    def for_datapack(
        cls,
        data_dir: str | Path,
        config: Optional[EntityTransformerConfig] = None,
        *,
        model_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> "EntityTransformerPolicy":
        """Creates a new `EntityTransformerPolicy` strictly locked to `data_dir`'s G2 vocab_hash."""
        meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
        base = config.to_dict() if config is not None else EntityTransformerConfig().to_dict()
        base["vocab_hash"] = str(meta["vocab_hash"])
        base["patch"] = str(meta["patch"])
        if model_id is not None:
            base["model_id"] = str(model_id)
        if parent_id is not None:
            base["parent_id"] = parent_id
        return cls(
            EntityTransformerConfig.from_dict(base),
            data_dir=data_dir,
            tft_py_mod=tft_py_mod,
        )

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def backend(self) -> Any:
        return self._backend

    @property
    def config(self) -> EntityTransformerConfig:
        return self._config

    @property
    def model_id(self) -> str:
        return self._model_id

    @model_id.setter
    def model_id(self, value: str) -> None:
        self._model_id = str(value)
        self._config.model_id = self._model_id
        self._metadata["model_id"] = self._model_id

    @property
    def parent_id(self) -> Optional[str]:
        return self._parent_id

    @parent_id.setter
    def parent_id(self, value: Optional[str]) -> None:
        self._parent_id = value
        self._config.parent_id = value
        self._metadata["parent_id"] = value

    @property
    def d_model(self) -> int:
        return int(self._backend.d_model)

    @property
    def n_heads(self) -> int:
        return int(self._backend.n_heads)

    @property
    def n_layers(self) -> int:
        return int(self._backend.n_layers)

    @property
    def ffn_dim(self) -> int:
        return int(self._backend.ffn_dim)

    @property
    def param_count(self) -> int:
        return int(self._backend.param_count)

    @property
    def vocab_hash(self) -> str:
        return str(self._backend.vocab_hash)

    @property
    def patch(self) -> str:
        return str(self._backend.patch)

    @property
    def contract_version(self) -> int:
        return int(self._backend.contract_version)

    @property
    def obs_shape(self) -> tuple[int, int]:
        raw = self._backend.obs_shape
        return (int(raw[0]), int(raw[1]))

    @property
    def action_mask_len(self) -> int:
        return int(self._backend.action_mask_len)

    @property
    def step_count(self) -> int:
        return int(self._backend.step_count)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def eval_metrics(self) -> dict[str, Any]:
        return dict(self._eval_metrics)

    def update_eval_metrics(self, metrics: Mapping[str, Any]) -> None:
        self._eval_metrics.update(dict(metrics))
        self._metadata["eval_metrics"] = dict(self._eval_metrics)

    @property
    def latency_stats(self) -> dict[str, Any]:
        return self._latency.summary()

    def reset_latency_stats(self) -> None:
        self._latency.reset()

    # -----------------------------------------------------------------------
    # G2 Contract Lock Validation
    # -----------------------------------------------------------------------

    def validate_contract(
        self,
        *,
        expected_vocab_hash: Optional[str] = None,
        expected_patch: Optional[str] = None,
        expected_contract_version: int = OBS_CONTRACT_VERSION,
        data_dir: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Strictly validates G2 Contract v1 invariants; raises `ContractValidationError` on drift."""
        if data_dir is not None:
            meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
            if expected_vocab_hash is None:
                expected_vocab_hash = str(meta["vocab_hash"])
            if expected_patch is None:
                expected_patch = str(meta["patch"])

        errors: list[str] = []
        if self.contract_version != int(expected_contract_version):
            errors.append(
                f"contract_version mismatch: model={self.contract_version} != expected={expected_contract_version}"
            )
        if list(self.obs_shape) != [NUM_TOKENS, TOKEN_DIM]:
            errors.append(
                f"obs_shape mismatch: model={list(self.obs_shape)} != [{NUM_TOKENS}, {TOKEN_DIM}]"
            )
        if self.action_mask_len != ACTION_MASK_LEN:
            errors.append(
                f"action_mask_len mismatch: model={self.action_mask_len} != {ACTION_MASK_LEN}"
            )
        if expected_vocab_hash is not None:
            if not self.vocab_hash:
                errors.append(
                    f"model vocab_hash is empty (expected {expected_vocab_hash!r})"
                )
            elif self.vocab_hash != str(expected_vocab_hash):
                errors.append(
                    f"vocab_hash mismatch: model={self.vocab_hash!r} != expected={expected_vocab_hash!r}"
                )
        if expected_patch is not None and self.patch != str(expected_patch):
            errors.append(
                f"patch mismatch: model={self.patch!r} != expected={expected_patch!r}"
            )

        if errors:
            raise ContractValidationError(
                f"G2 Contract validation failed for model {self.model_id!r}: " + "; ".join(errors)
            )

        return {
            "valid": True,
            "model_id": self.model_id,
            "contract_version": self.contract_version,
            "vocab_hash": self.vocab_hash,
            "patch": self.patch,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "param_count": self.param_count,
        }

    # -----------------------------------------------------------------------
    # Inference & Training Forwarders
    # -----------------------------------------------------------------------

    def set_lr(self, lr: float) -> None:
        self._config.lr = float(lr)
        self._backend.set_lr(float(lr))

    def select_action(
        self,
        obs: Any,
        mask: Any,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
        verify_legal: bool = True,
    ) -> dict[str, Any]:
        """Runs single-state inference with strict legal action check and latency accounting."""
        obs_in = _normalize_single_obs(obs)
        mask_in = _normalize_single_mask(mask)

        t0 = time.perf_counter()
        out = dict(
            self._backend.select_action(
                obs_in,
                mask_in,
                deterministic=bool(deterministic),
                temperature=float(temperature),
                seed=int(seed),
            )
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        reported_ms = float(out.get("latency_ms", wall_ms))
        eff_ms = max(wall_ms, reported_ms)
        out["wall_latency_ms"] = wall_ms
        out["latency_ms"] = reported_ms
        self._latency.record(eff_ms)

        raw_act = out["action"]
        action_tuple = (int(raw_act[0]), int(raw_act[1]), int(raw_act[2]))
        out["action"] = action_tuple

        if verify_legal and not is_action_tuple_legal(mask_in, action_tuple):
            self.illegal_action_count += 1
            raise RuntimeError(
                f"Model {self.model_id!r} emitted illegal action {action_tuple} under G2 mask"
            )
        return out

    def select_action_from_observation(
        self,
        obs: Any,
        encoder: Any,
        *,
        self_seat: int = 0,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> tuple[Any, dict[str, Any]]:
        """Direct `autotft_bridge` Dual-Brain entrypoint: validates `encoder.vocab_hash`,
        encodes `PlayerViewObservation`, selects legal action, and returns `(GuiAction, info)`.
        """
        enc_hash = getattr(encoder, "vocab_hash", None)
        enc_patch = getattr(encoder, "patch", None)
        if enc_hash and self.vocab_hash and enc_hash != self.vocab_hash:
            raise ContractValidationError(
                f"Policy {self.model_id!r} vocab_hash {self.vocab_hash!r} != "
                f"encoder vocab_hash {enc_hash!r}"
            )
        if enc_patch and self.patch and enc_patch != self.patch:
            raise ContractValidationError(
                f"Policy {self.model_id!r} patch {self.patch!r} != encoder patch {enc_patch!r}"
            )

        obs_vec = encoder.encode_observation(obs, self_seat=self_seat)
        mask_vec = encoder.compute_legal_action_mask(obs)
        info = self.select_action(
            obs_vec,
            mask_vec,
            deterministic=deterministic,
            temperature=temperature,
            seed=seed,
            verify_legal=True,
        )
        gui_action = action_tuple_to_gui_action(info["action"], obs=obs)
        info["model_id"] = self.model_id
        info["vocab_hash"] = self.vocab_hash
        info["patch"] = self.patch
        return gui_action, info

    def select_action_batch(
        self,
        obs_buf: Any,
        mask_buf: Any,
        batch_size: int,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Runs Rayon-parallel batched inference over `batch_size` `[75, 32]` observations."""
        t0 = time.perf_counter()
        out = dict(
            self._backend.select_action_batch(
                obs_buf,
                mask_buf,
                int(batch_size),
                deterministic=bool(deterministic),
                temperature=float(temperature),
                seed=int(seed),
            )
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = wall_ms / max(1, int(batch_size))
        self._latency.record(per_item_ms)
        out["batch_latency_ms"] = wall_ms
        out["per_item_latency_ms"] = per_item_ms
        return out

    def evaluate_actions(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Sequence[tuple[int, int, int]],
    ) -> dict[str, Any]:
        """Evaluates log-probs, critic values, entropies, and winrate preds for given actions."""
        return dict(self._backend.evaluate_actions(obs_buf, mask_buf, list(actions)))

    def bc_train_step(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Sequence[tuple[int, int, int]],
        *,
        weights: Optional[Sequence[float]] = None,
        value_targets: Optional[Sequence[float]] = None,
        lr: Optional[float] = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
        """Performs one masked cross-entropy (+ optional value MSE) Behavior Cloning step."""
        res = self._backend.bc_train_step(
            obs_buf,
            mask_buf,
            list(actions),
            weights=list(weights) if weights is not None else None,
            value_targets=list(value_targets) if value_targets is not None else None,
            lr=float(lr) if lr is not None else None,
            grad_clip=float(grad_clip),
        )
        return {str(k): float(v) for k, v in dict(res).items()}

    def ppo_train_step(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Sequence[tuple[int, int, int]],
        old_log_probs: Sequence[float],
        advantages: Sequence[float],
        returns: Sequence[float],
        old_values: Sequence[float],
        *,
        ref_log_probs: Optional[Sequence[float]] = None,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        kl_coef: float = 0.02,
        lr: Optional[float] = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
        """Performs one PPO-Clip + Value-Clip + Entropy + KL-to-BC gradient step."""
        res = self._backend.ppo_train_step(
            obs_buf,
            mask_buf,
            list(actions),
            list(old_log_probs),
            list(advantages),
            list(returns),
            list(old_values),
            ref_log_probs=list(ref_log_probs) if ref_log_probs is not None else None,
            clip_eps=float(clip_eps),
            vf_coef=float(vf_coef),
            ent_coef=float(ent_coef),
            kl_coef=float(kl_coef),
            lr=float(lr) if lr is not None else None,
            grad_clip=float(grad_clip),
        )
        return {str(k): float(v) for k, v in dict(res).items()}

    # -----------------------------------------------------------------------
    # Cloning, Checkpoints & CardsFormer Cross-Patch Hot Migration
    # -----------------------------------------------------------------------

    def clone(
        self,
        *,
        model_id: Optional[str] = None,
        seed_offset: int = 0,
        parent_id: Optional[str] = None,
    ) -> "EntityTransformerPolicy":
        """Creates an independent weight copy (for frozen BC anchor, past league snapshots, or Exploiter)."""
        new_backend = self._backend.clone_model(seed_offset=int(seed_offset))
        new_cfg = EntityTransformerConfig.from_dict(self._config.to_dict())
        new_cfg.seed = int(self._config.seed) + int(seed_offset)
        new_cfg.model_id = model_id or f"{self.model_id}-clone"
        new_cfg.parent_id = parent_id if parent_id is not None else self.model_id
        new_cfg.vocab_hash = self.vocab_hash
        new_cfg.patch = self.patch
        cloned = EntityTransformerPolicy(
            new_cfg,
            backend=new_backend,
            metadata={
                **self._metadata,
                "model_id": new_cfg.model_id,
                "parent_id": new_cfg.parent_id,
                "cloned_from": self.model_id,
                "cloned_at": utc_now_iso(),
            },
        )
        cloned._eval_metrics = dict(self._eval_metrics)
        cloned.migration_history = list(self.migration_history)
        return cloned

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Persists weights, optimizer state, G2 contract lock, and full provenance metadata."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            **self._metadata,
            "model_id": self.model_id,
            "parent_id": self.parent_id,
            "patch": self.patch,
            "vocab_hash": self.vocab_hash,
            "contract_version": self.contract_version,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "param_count": self.param_count,
            "training_steps": self.step_count,
            "config": self._config.to_dict(),
            "eval_metrics": dict(self._eval_metrics),
            "latency_stats": self.latency_stats,
            "migration_history": list(self.migration_history),
            "saved_at": utc_now_iso(),
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))
        self._metadata = dict(meta)
        self._backend.save_checkpoint(str(ckpt_path), metadata_json=json.dumps(meta))
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        expected_vocab_hash: Optional[str] = None,
        expected_patch: Optional[str] = None,
        data_dir: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> "EntityTransformerPolicy":
        """Loads a saved checkpoint and optionally enforces strict G2 contract validation."""
        mod = tft_py_mod if tft_py_mod is not None else import_tft_py()
        backend = mod.EntityTransformer.load_checkpoint(str(Path(path)))
        raw_meta = backend.metadata_json() if hasattr(backend, "metadata_json") else "{}"
        meta: dict[str, Any] = json.loads(raw_meta) if isinstance(raw_meta, str) and raw_meta.strip() else {}

        cfg_data = meta.get("config", {})
        cfg = EntityTransformerConfig(
            d_model=int(getattr(backend, "d_model", cfg_data.get("d_model", 64))),
            n_heads=int(getattr(backend, "n_heads", cfg_data.get("n_heads", 4))),
            n_layers=int(getattr(backend, "n_layers", cfg_data.get("n_layers", 2))),
            ffn_dim=int(getattr(backend, "ffn_dim", cfg_data.get("ffn_dim", 128))),
            seed=int(cfg_data.get("seed", 2026)),
            lr=float(cfg_data.get("lr", 3e-4)),
            weight_decay=float(cfg_data.get("weight_decay", 1e-4)),
            vocab_hash=str(getattr(backend, "vocab_hash", meta.get("vocab_hash", ""))),
            patch=str(getattr(backend, "patch", meta.get("patch", "19.1b"))),
            model_id=str(meta.get("model_id", cfg_data.get("model_id", Path(path).stem))),
            parent_id=meta.get("parent_id", cfg_data.get("parent_id")),
            latency_budget_ms=float(cfg_data.get("latency_budget_ms", DEFAULT_LATENCY_BUDGET_MS)),
        )
        policy = cls(cfg, backend=backend, metadata=meta)
        policy._eval_metrics = dict(meta.get("eval_metrics", {}))
        policy.migration_history = list(meta.get("migration_history", []))

        if expected_vocab_hash is not None or expected_patch is not None or data_dir is not None:
            policy.validate_contract(
                expected_vocab_hash=expected_vocab_hash,
                expected_patch=expected_patch,
                data_dir=data_dir,
                tft_py_mod=mod,
            )
        return policy

    def hot_migrate_patch(
        self,
        new_vocab_hash: str,
        new_patch: str,
        *,
        stat_shift_scale: float = 1.0,
        new_model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """CardsFormer cross-patch hot migration: transfers stat-conditioned weights to a new
        14-day balance patch without retraining from scratch, updates G2 contract lock, and
        resets optimizer moments.
        """
        old_patch = self.patch
        old_vocab = self.vocab_hash
        old_model_id = self.model_id

        res = dict(
            self._backend.hot_migrate_patch(
                str(new_vocab_hash),
                str(new_patch),
                stat_shift_scale=float(stat_shift_scale),
            )
        )
        self._config.vocab_hash = self.vocab_hash
        self._config.patch = self.patch
        if new_model_id is not None:
            self.parent_id = old_model_id
            self.model_id = str(new_model_id)

        record = {
            "migrated_at": utc_now_iso(),
            "from_model_id": old_model_id,
            "to_model_id": self.model_id,
            "from_patch": old_patch,
            "to_patch": self.patch,
            "from_vocab_hash": old_vocab,
            "to_vocab_hash": self.vocab_hash,
            "stat_shift_scale": float(stat_shift_scale),
            "backend_report": res,
        }
        self.migration_history.append(record)
        self._metadata["patch"] = self.patch
        self._metadata["vocab_hash"] = self.vocab_hash
        self._metadata["migration_history"] = list(self.migration_history)
        return {**res, **record}

    def export_weights_json(self) -> str:
        """Exports all network weights as a canonical JSON string (for PyTorch interop / auditing)."""
        return str(self._backend.export_weights_json())

    def load_weights_json(self, payload: str) -> None:
        """Loads weights from a canonical JSON payload produced by `export_weights_json()`."""
        self._backend.load_weights_json(str(payload))

    def summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "parent_id": self.parent_id,
            "patch": self.patch,
            "vocab_hash": self.vocab_hash,
            "contract_version": self.contract_version,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_dim": self.ffn_dim,
            "param_count": self.param_count,
            "step_count": self.step_count,
            "illegal_action_count": self.illegal_action_count,
            "latency_stats": self.latency_stats,
            "eval_metrics": dict(self._eval_metrics),
        }


# ---------------------------------------------------------------------------
# Optional PyTorch `nn.Module` Mirror (1:1 Weight JSON Interop when `torch` exists)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:  # pragma: no cover - active when PyTorch is installed

    class _PreNormTransformerBlock(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int, n_heads: int, ffn_dim: int) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, ffn_dim)
            self.fc2 = nn.Linear(ffn_dim, d_model)

        def forward(self, x: Any) -> Any:
            h = self.ln1(x)
            attn_out, _ = self.attn(h, h, h, need_weights=False)
            x = x + attn_out
            h2 = self.ln2(x)
            return x + self.fc2(F.gelu(self.fc1(h2)))

    class TorchEntityTransformer(nn.Module):  # type: ignore[misc]
        """PyTorch `nn.Module` mirror of Rust `tft-nn::EntityTransformer` with JSON weight interop."""

        def __init__(self, config: Optional[EntityTransformerConfig] = None) -> None:
            super().__init__()
            self.config = config if config is not None else EntityTransformerConfig()
            d = self.config.d_model
            self.input_proj = nn.Linear(TOKEN_DIM, d)
            self.slot_emb = nn.Parameter(torch.zeros(NUM_TOKENS, d))
            self.blocks = nn.ModuleList(
                [
                    _PreNormTransformerBlock(d, self.config.n_heads, self.config.ffn_dim)
                    for _ in range(self.config.n_layers)
                ]
            )
            self.final_ln = nn.LayerNorm(d)
            self.action_type_head = nn.Linear(d, NUM_ACTION_TYPES)
            self.value_head = nn.Linear(d, 1)
            self.winrate_head = nn.Linear(d, 1)
            self.unit_slot_emb = nn.Parameter(torch.zeros(UNIT_SLOTS, d))
            self.pointer_q = nn.Linear(d, d)
            self.pointer_k = nn.Linear(d, d)
            self._raw_weights_cache: Optional[dict[str, Any]] = None

        def forward(self, obs: Any, mask: Optional[Any] = None) -> dict[str, Any]:
            x = self.input_proj(obs) + self.slot_emb.unsqueeze(0)
            for blk in self.blocks:
                x = blk(x)
            x = self.final_ln(x)
            g = x[:, 0, :]
            type_logits = self.action_type_head(g)
            if mask is not None:
                legal = mask[:, :NUM_ACTION_TYPES] > 0
                type_logits = type_logits.masked_fill(~legal, -1e9)
            value = self.value_head(g).squeeze(-1)
            winrate = torch.sigmoid(self.winrate_head(g).squeeze(-1))
            return {
                "token_emb": x,
                "type_logits": type_logits,
                "value": value,
                "winrate_pred": winrate,
            }

        def load_weights_json(self, payload: str) -> None:
            """Imports canonical JSON weights exported by Rust `EntityTransformer.export_weights_json()`."""
            data = json.loads(payload)
            self._raw_weights_cache = data
            with torch.no_grad():
                for name, param in self.named_parameters():
                    flat_key = name.replace(".", "_")
                    raw = data.get(name) or data.get(flat_key)
                    if isinstance(raw, list) and len(raw) == param.numel():
                        t = torch.tensor(raw, dtype=param.dtype, device=param.device).view_as(param)
                        param.copy_(t)

        def export_weights_json(self) -> str:
            """Exports canonical JSON weights compatible with `EntityTransformer.load_weights_json()`."""
            if self._raw_weights_cache is not None:
                out = dict(self._raw_weights_cache)
            else:
                out = {"config": self.config.to_dict()}
            for name, param in self.named_parameters():
                out[name] = param.detach().cpu().reshape(-1).tolist()
            return json.dumps(out)

else:

    class TorchEntityTransformer:  # type: ignore[no-redef]
        """Guard stub when optional `torch` dependency is not installed in the Python runtime."""

        def __init__(self, config: Optional[EntityTransformerConfig] = None) -> None:
            raise RuntimeError(
                "PyTorch (`torch`) is not installed in this Python 3.11 environment. "
                "Use `EntityTransformerPolicy` (backed by native Rust `tft_py.EntityTransformer`)."
            )


__all__ = [
    "ACTION_APPLY_ITEM_OR_CONSUMABLE",
    "ACTION_BUY_SHOP",
    "ACTION_BUY_XP",
    "ACTION_COLLECT_LOOT_ORB",
    "ACTION_END_PREP_PHASE",
    "ACTION_MASK_LEN",
    "ACTION_MOVE_OR_SWAP_UNIT",
    "ACTION_PICK_MODAL_CHOICE",
    "ACTION_REFRESH_SHOP",
    "ACTION_SELL_SLOT",
    "ACTION_TOGGLE_SHOP_LOCK",
    "BENCH_SLOTS",
    "BLUE_BOARD_SLOTS",
    "BLUE_TILE_OFFSET",
    "BOARD_TILES",
    "ContractValidationError",
    "DEFAULT_LATENCY_BUDGET_MS",
    "EntityTransformerConfig",
    "EntityTransformerPolicy",
    "ITEM_SLOTS",
    "LatencyTracker",
    "MASK_ACTION_TYPE_OFFSET",
    "MASK_BUY_SHOP_OFFSET",
    "MASK_COLLECT_ORB_OFFSET",
    "MASK_ITEM_DST_OFFSET",
    "MASK_ITEM_SRC_OFFSET",
    "MASK_MOVE_DST_OFFSET",
    "MASK_MOVE_SRC_OFFSET",
    "MASK_PICK_MODAL_OFFSET",
    "MASK_SELL_SLOT_OFFSET",
    "MAX_LOOT_ORBS",
    "MODAL_SLOTS",
    "NUM_ACTION_TYPES",
    "NUM_TOKENS",
    "OBS_CONTRACT_VERSION",
    "OBS_FLAT_LEN",
    "SHOP_SLOTS",
    "TOKEN_DIM",
    "TORCH_AVAILABLE",
    "TorchEntityTransformer",
    "UNIT_SLOTS",
    "action_tuple_to_gui_action",
    "gui_action_to_action_tuple",
    "import_tft_py",
    "is_action_tuple_legal",
    "kind_index_to_unit_slot",
    "resolve_contract_metadata",
    "unit_slot_to_kind_index",
    "utc_now_iso",
]
