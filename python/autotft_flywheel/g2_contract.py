"""G2 Contract & Legal Action Mask Gate (`PLAN_v3.0.md` §7.1, §7.2, §9.2 G2).

Verifies 100% version-locked alignment between:
- Canonical S19 DataPack (`data/s19_19.1b/`)
- Python `autotft_bridge.tensor_encoder.PlayerViewTensorEncoder`
- Rust `tft_py.VecMacroEnv` (auto-detected when `tft_py` is built with macro-env
  bindings, or injectable for deterministic unit testing)

Checks enforced:
1. Exact match of `contract_version == 1`, `vocab_hash` (64-bit FNV-1a),
   `obs_shape == [75, 32]`, `action_mask_len == 2040`, `num_action_types == 10`,
   and full ordered ID vocab lists (`champions`, `items`, `traits`, `augments`).
2. Cross-encoding real & edge-case `PublicPlayerView` snapshots through BOTH
   Rust and Python, asserting `max_abs_diff < 1e-5` on `[75, 32]` f32 tensors
   AND `100%` bit-exact equality on `[2040]` legal action masks.
3. Legal/illegal action fuzzing & edge-rule verification confirming zero illegal
   actions pass the mask, strict modal exclusivity, recipe/unique/Thief's Gloves/
   emblem/consumable legality, and zero deadlocks across non-terminal states.

Pure Python 3.11 stdlib (zero numpy/torch dependencies).
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from .g5_calibrator import import_tft_py
from .g5_models import GateCheckResult

# ---------------------------------------------------------------------------
# Locked G2 Contract v1 Constants
# ---------------------------------------------------------------------------

OBS_CONTRACT_VERSION = 1
NUM_TOKENS = 75
TOKEN_DIM = 32
OBS_FLAT_LEN = NUM_TOKENS * TOKEN_DIM  # 2400
NUM_ACTION_TYPES = 10
ACTION_MASK_LEN = 2040

BLUE_BOARD_SLOTS = 28
BENCH_SLOTS = 9
UNIT_SLOTS = BLUE_BOARD_SLOTS + BENCH_SLOTS  # 37
SHOP_SLOTS = 5
MODAL_SLOTS = 4
ITEM_SLOTS = 15
MAX_LOOT_ORBS = 8

MASK_ACTION_TYPE_OFFSET = 0
MASK_BUY_SHOP_OFFSET = 10
MASK_PICK_MODAL_OFFSET = 15
MASK_SELL_SLOT_OFFSET = 19
MASK_MOVE_SRC_OFFSET = 56
MASK_MOVE_DST_OFFSET = 93
MASK_ITEM_SRC_OFFSET = 1462
MASK_ITEM_DST_OFFSET = 1477
MASK_COLLECT_ORB_OFFSET = 2032

BUILTIN_CONSUMABLE_IDS: tuple[str, ...] = (
    "TFT_Item_ChampionDuplicator",
    "TFT_Item_LesserChampionDuplicator",
    "TFT_Item_MagneticRemover",
    "TFT_Item_Reforger",
)

_FNV1A_64_OFFSET_BASIS = 0xCBF29CE484222325
_FNV1A_64_PRIME = 0x100000001B3
_U64_MASK = 0xFFFFFFFFFFFFFFFF

_TOKEN_TYPE_F0: tuple[float, ...] = (
    (0.0,)  # 0: Global
    + (0.1,) * 12  # 1..13: Self Board
    + (0.2,) * 9  # 13..22: Self Bench
    + (0.3,) * 5  # 22..27: Shop
    + (0.4,) * 4  # 27..31: Modal
    + (0.5,) * 15  # 31..46: Item Inv
    + (0.6,) * 7  # 46..53: Opponent Scout
    + (0.7,)  # 53: Shared Pool Beliefs
    + (0.8,) * 8  # 54..62: Loot Orbs
    + (0.9,) * 3  # 62..65: Own Augments
    + (1.0,) * 10  # 65..75: Active Traits
)


def fnv1a_64_hex(text: str) -> str:
    """Canonical 64-bit FNV-1a hash of UTF-8 text formatted as 16 lowercase hex chars."""
    h = _FNV1A_64_OFFSET_BASIS
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * _FNV1A_64_PRIME) & _U64_MASK
    return f"{h:016x}"


def build_canonical_contract_metadata(data_dir: str | Path) -> dict[str, Any]:
    """Computes the canonical G2 Contract v1 metadata & FNV-1a `vocab_hash` from `data_dir`."""
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    raw_champs = json.loads((root / "champions.json").read_text(encoding="utf-8"))
    raw_items = json.loads((root / "items.json").read_text(encoding="utf-8"))
    raw_ta = json.loads((root / "traits_and_augments.json").read_text(encoding="utf-8"))

    set_id = str(manifest.get("set_id", "S19"))
    patch = str(manifest.get("patch", "19.1b"))
    champions = sorted(str(c["id"]) for c in raw_champs)
    items = sorted({str(i["id"]) for i in raw_items}.union(BUILTIN_CONSUMABLE_IDS))
    traits = sorted(str(t["id"]) for t in raw_ta.get("traits", []))
    augments = sorted(str(a["id"]) for a in raw_ta.get("augments", []))

    material = (
        f"v{OBS_CONTRACT_VERSION}|{set_id}|{patch}"
        f"|C:{','.join(champions)}"
        f"|I:{','.join(items)}"
        f"|T:{','.join(traits)}"
        f"|A:{','.join(augments)}"
        f"|OBS:{NUM_TOKENS}x{TOKEN_DIM}"
        f"|MASK:{ACTION_MASK_LEN}"
    )
    vocab_hash = fnv1a_64_hex(material)

    return {
        "contract_version": OBS_CONTRACT_VERSION,
        "set_id": set_id,
        "patch": patch,
        "vocab_hash": vocab_hash,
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
# Rust Backend Protocol & Auto-Discovery Adapter
# ---------------------------------------------------------------------------


@runtime_checkable
class RustMacroContractBackend(Protocol):
    """Minimal Rust contract interface used by G2 parity verification."""

    def contract_metadata(self) -> dict[str, Any]: ...

    def encode_public_view_json(self, public_view_json: str) -> Sequence[float]: ...

    def compute_legal_action_mask_json(self, public_view_json: str) -> Sequence[int]: ...


def _unpack_obs_floats(raw: Any) -> list[float]:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        mv = memoryview(raw)
        buf = array("f")
        buf.frombytes(mv.tobytes())
        return list(buf)
    try:
        mv = memoryview(raw)
    except TypeError:
        return [float(x) for x in raw]
    buf = array("f")
    buf.frombytes(mv.tobytes())
    return list(buf)


def _unpack_mask_ints(raw: Any) -> list[int]:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return [int(b) for b in memoryview(raw).tobytes()]
    try:
        mv = memoryview(raw)
    except TypeError:
        return [int(x) for x in raw]
    return [int(b) for b in mv.tobytes()]


class TftPyRustMacroAdapter:
    """Adapter over `tft_py.VecMacroEnv` / Rust macro-env functions when available."""

    def __init__(self, tft_py_mod: Any, data_dir: str | Path) -> None:
        self._mod = tft_py_mod
        self._data_dir = str(data_dir)
        self._vec_env: Any = None
        if hasattr(tft_py_mod, "VecMacroEnv"):
            try:
                self._vec_env = tft_py_mod.VecMacroEnv(self._data_dir, 1)
            except TypeError:
                self._vec_env = tft_py_mod.VecMacroEnv(data_dir=self._data_dir, num_envs=1)

    def contract_metadata(self) -> dict[str, Any]:
        if self._vec_env is not None and hasattr(self._vec_env, "contract_metadata"):
            raw = self._vec_env.contract_metadata()
            return json.loads(raw) if isinstance(raw, str) else dict(raw)
        if hasattr(self._mod, "macro_env_contract_metadata"):
            raw = self._mod.macro_env_contract_metadata(self._data_dir)
            return json.loads(raw) if isinstance(raw, str) else dict(raw)
        raise RuntimeError("tft_py does not expose contract_metadata()")

    def _call_encode_public_view(self, public_view_json: str) -> Any:
        if self._vec_env is not None and hasattr(self._vec_env, "encode_public_view_json"):
            return self._vec_env.encode_public_view_json(public_view_json)
        if hasattr(self._mod, "encode_public_view_json"):
            return self._mod.encode_public_view_json(self._data_dir, public_view_json)
        raise RuntimeError("tft_py does not expose encode_public_view_json()")

    def encode_public_view_json(self, public_view_json: str) -> Sequence[float]:
        res = self._call_encode_public_view(public_view_json)
        if isinstance(res, tuple) and len(res) == 2:
            return _unpack_obs_floats(res[0])
        if isinstance(res, dict) and "obs" in res:
            return _unpack_obs_floats(res["obs"])
        return _unpack_obs_floats(res)

    def compute_legal_action_mask_json(self, public_view_json: str) -> Sequence[int]:
        if self._vec_env is not None and hasattr(self._vec_env, "compute_legal_action_mask_json"):
            return _unpack_mask_ints(self._vec_env.compute_legal_action_mask_json(public_view_json))
        if hasattr(self._mod, "compute_legal_action_mask_json"):
            return _unpack_mask_ints(
                self._mod.compute_legal_action_mask_json(self._data_dir, public_view_json)
            )
        # Support combined `(obs, mask)` return from `encode_public_view_json`
        res = self._call_encode_public_view(public_view_json)
        if isinstance(res, tuple) and len(res) == 2:
            return _unpack_mask_ints(res[1])
        if isinstance(res, dict) and "mask" in res:
            return _unpack_mask_ints(res["mask"])
        raise RuntimeError("tft_py does not expose mask output for public_view_json")

    def sample_live_env_snapshots(self, num_steps: int = 8, seed: int = 2026) -> list[dict[str, Any]]:
        """Steps live `VecMacroEnv` across early & mid-game states and exports
        `(public_view, obs, mask)` triples, releasing zero-copy views cleanly."""
        if self._vec_env is None:
            return []
        pv_getter = None
        for attr in ("get_player_view_json", "export_public_view_json"):
            if hasattr(self._vec_env, attr):
                pv_getter = getattr(self._vec_env, attr)
                break
        if pv_getter is None:
            return []

        if hasattr(self._vec_env, "reset_batch_seeds"):
            self._vec_env.reset_batch_seeds([seed])
        elif hasattr(self._vec_env, "reset_batch"):
            try:
                self._vec_env.reset_batch(seed)
            except TypeError:
                self._vec_env.reset_batch([seed])

        out: list[dict[str, Any]] = []
        rng = random.Random(seed)
        step_strides = [0, 3, 6, 10, 14, 18, 22, 26][: max(1, num_steps)]
        use_heuristic = hasattr(self._vec_env, "step_batch_heuristic")

        for stride in step_strides:
            if stride > 0:
                for _ in range(stride):
                    if use_heuristic:
                        try:
                            active = int(self._vec_env.step_batch_heuristic("standard_econ"))
                            if active <= 0:
                                break
                        except Exception:
                            break
                    else:
                        break

            pv_raw = pv_getter(0)
            pv_dict = json.loads(pv_raw) if isinstance(pv_raw, str) else dict(pv_raw)
            obs_vec = None
            mask_vec = None
            if hasattr(self._vec_env, "obs_view"):
                mv = memoryview(self._vec_env.obs_view())
                try:
                    obs_vec = _unpack_obs_floats(mv)[:OBS_FLAT_LEN]
                finally:
                    mv.release()
            elif hasattr(self._vec_env, "get_observations"):
                obs_vec = _unpack_obs_floats(self._vec_env.get_observations())[:OBS_FLAT_LEN]
            if hasattr(self._vec_env, "mask_view"):
                mv = memoryview(self._vec_env.mask_view())
                try:
                    mask_vec = _unpack_mask_ints(mv)[:ACTION_MASK_LEN]
                finally:
                    mv.release()
            elif hasattr(self._vec_env, "get_action_masks"):
                mask_vec = _unpack_mask_ints(self._vec_env.get_action_masks())[:ACTION_MASK_LEN]
            out.append({"public_view": pv_dict, "obs": obs_vec, "mask": mask_vec})

            if not use_heuristic:
                if not hasattr(self._vec_env, "step_batch") or mask_vec is None:
                    break
                if mask_vec[3] == 1:
                    slot = next((i for i in range(MODAL_SLOTS) if mask_vec[MASK_PICK_MODAL_OFFSET + i] == 1), 0)
                    action = (3, slot, 0)
                elif mask_vec[9] == 1:
                    action = (9, 0, 0)
                else:
                    legal_types = [t for t in range(NUM_ACTION_TYPES) if mask_vec[t] == 1]
                    if not legal_types:
                        break
                    action = (rng.choice(legal_types), 0, 0)
                try:
                    self._vec_env.step_batch([action])
                except Exception:
                    break
        return out

    def probe_live_illegal_action_rejection(self, seed: int = 2026) -> tuple[bool, str]:
        """Verifies live Rust `VecMacroEnv.step_batch` rejects a masked-out illegal action."""
        if self._vec_env is None or not hasattr(self._vec_env, "step_batch"):
            return True, "live step_batch unavailable"
        if hasattr(self._vec_env, "reset_batch_seeds"):
            self._vec_env.reset_batch_seeds([seed])
        elif hasattr(self._vec_env, "reset_batch"):
            self._vec_env.reset_batch(seed)
        if hasattr(self._vec_env, "step_batch_heuristic"):
            for _ in range(4):
                self._vec_env.step_batch_heuristic("standard_econ")
        mv = memoryview(self._vec_env.mask_view())
        try:
            mask = _unpack_mask_ints(mv)[:ACTION_MASK_LEN]
        finally:
            mv.release()
        # Find an explicitly masked-out action (prefer PickModalChoice(0) when no modal, or SellSlot(0))
        illegal_action: Optional[tuple[int, int, int]] = None
        if mask[3] == 0:
            illegal_action = (3, 0, 0)
        elif mask[2] == 0:
            illegal_action = (2, 0, 0)
        else:
            for s in range(UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] == 0:
                    illegal_action = (5, s, 0)
                    break
        if illegal_action is None:
            return True, "no masked action found to probe"
        try:
            self._vec_env.step_batch([illegal_action])
            return False, f"Rust step_batch unexpectedly accepted illegal action {illegal_action}"
        except ValueError:
            return True, f"Rust step_batch rejected illegal action {illegal_action} with ValueError"
        except Exception as exc:
            return True, f"Rust step_batch rejected illegal action {illegal_action} with {type(exc).__name__}"


def detect_rust_macro_backend(
    data_dir: str | Path,
    tft_py_mod: Optional[Any] = None,
) -> Optional[TftPyRustMacroAdapter]:
    """Gracefully detects whether `tft_py` has been built with `VecMacroEnv` G2 contract bindings."""
    try:
        mod = tft_py_mod if tft_py_mod is not None else import_tft_py()
    except Exception:
        return None
    has_env = hasattr(mod, "VecMacroEnv")
    has_fns = (
        hasattr(mod, "macro_env_contract_metadata")
        and hasattr(mod, "encode_public_view_json")
        and hasattr(mod, "compute_legal_action_mask_json")
    )
    if not (has_env or has_fns):
        return None
    try:
        adapter = TftPyRustMacroAdapter(mod, data_dir)
        # Smoke-probe contract_metadata to confirm complete binding
        meta = adapter.contract_metadata()
        if isinstance(meta, dict) and "vocab_hash" in meta:
            return adapter
    except Exception:
        return None
    return None


def load_python_tensor_encoder(data_dir: str | Path) -> Any:
    """Dynamically imports and instantiates `autotft_bridge.tensor_encoder.PlayerViewTensorEncoder`."""
    from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # type: ignore

    return PlayerViewTensorEncoder(data_dir)


# ---------------------------------------------------------------------------
# Audit Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class G2ContractAuditReport:
    passed: bool
    patch: str
    set_id: str
    canonical_vocab_hash: str
    python_encoder_available: bool
    rust_macro_env_available: bool
    snapshots_checked: int
    fuzz_actions_tested: int
    illegal_actions_leaked: int
    deadlock_count: int
    max_tensor_abs_diff: float
    mask_bit_mismatches: int
    checks: list[GateCheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "patch": self.patch,
            "set_id": self.set_id,
            "canonical_vocab_hash": self.canonical_vocab_hash,
            "python_encoder_available": self.python_encoder_available,
            "rust_macro_env_available": self.rust_macro_env_available,
            "snapshots_checked": self.snapshots_checked,
            "fuzz_actions_tested": self.fuzz_actions_tested,
            "illegal_actions_leaked": self.illegal_actions_leaked,
            "deadlock_count": self.deadlock_count,
            "max_tensor_abs_diff": round(self.max_tensor_abs_diff, 8),
            "mask_bit_mismatches": self.mask_bit_mismatches,
            "checks": [c.to_dict() for c in self.checks],
            "metrics": dict(self.metrics),
        }


# ---------------------------------------------------------------------------
# Diverse Canonical `PlayerViewObservation` Snapshot Generator
# ---------------------------------------------------------------------------


def generate_g2_audit_snapshots(seed: int = 2026) -> list[tuple[str, Any, int]]:
    """Constructs rich, targeted `(label, PlayerViewObservation, self_seat)` audit snapshots."""
    from autotft_bridge.contracts import (  # type: ignore
        BoardUnitView,
        ItemSlotView,
        LootOrbView,
        ModalChoiceView,
        OpponentScoutView,
        PlayerViewObservation,
        ShopSlotView,
    )

    def _base_opponents(self_seat: int, cand_mask: int, alive_count: int = 7) -> list[OpponentScoutView]:
        opps: list[OpponentScoutView] = []
        for k in range(7):
            seat = (self_seat + 1 + k) % 8
            alive = k < alive_count
            opps.append(
                OpponentScoutView(
                    seat_idx=seat,
                    hp=max(0, 88 - k * 9) if alive else 0,
                    alive=alive,
                    level=min(9, 4 + (k % 5)),
                    gold_tier=min(5, k % 6),
                    augments=["TFT19_Augment_JeweledLotus", "TFT19_Augment_RichGetRicher"][: 1 + (k % 2)],
                    active_traits={"KDA": 3, "Frontman": 2} if (k % 2 == 0) else {"Pentakill": 3, "Slayer": 2},
                    units=(
                        [
                            BoardUnitView(
                                unit_id=1000 + seat * 10 + 1,
                                champion_id="TFT19_Mordekaiser",
                                star=2,
                                row=0,
                                col=3,
                                items=["TFT_Item_WarmogsArmor", "TFT_Item_Crownguard"],
                                team="Red",
                            ),
                            BoardUnitView(
                                unit_id=1000 + seat * 10 + 2,
                                champion_id="TFT19_Ahri" if (k % 2 == 0) else "TFT19_Jinx",
                                star=2,
                                row=3,
                                col=0 if (k % 2 == 0) else 6,
                                items=["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"],
                                team="Red",
                            ),
                        ]
                        if alive
                        else []
                    ),
                    is_candidate_opponent=bool(alive and ((cand_mask >> seat) & 1)),
                )
            )
        return opps

    snapshots: list[tuple[str, Any, int]] = []

    # 1. Early Stage 2-2 normal prep with shop, bench, orbs, components
    snapshots.append(
        (
            "stage2_normal_prep",
            PlayerViewObservation(
                phase="prep",
                stage_round="2-2",
                stage=2,
                round_num=2,
                prep_remaining_sec=24.5,
                gold=14,
                level=4,
                xp_to_next=6,
                streak=2,
                hp=96,
                free_rerolls=0,
                shop_locked=False,
                shop=[
                    ShopSlotView(0, "TFT19_Lillia", 1, False),
                    ShopSlotView(1, "TFT19_Neeko", 1, False),
                    ShopSlotView(2, "TFT19_Seraphine", 2, False),
                    ShopSlotView(3, "TFT19_Ahri", 4, True),
                    ShopSlotView(4, "TFT19_Garen", 4, False),
                ],
                board=[
                    BoardUnitView(1, "TFT19_Lillia", 2, 4, 2, ["TFT_Item_ChainVest"]),
                    BoardUnitView(2, "TFT19_Neeko", 1, 4, 4, []),
                    BoardUnitView(3, "TFT19_Ziggs", 1, 7, 0, ["TFT_Item_TearOfTheGoddess"]),
                ],
                bench=[
                    BoardUnitView(4, "TFT19_Seraphine", 1, -1, 0, []),
                    BoardUnitView(5, "TFT19_Lillia", 1, -1, 3, []),
                ],
                items=[
                    ItemSlotView(0, "TFT_Item_BFSword", False),
                    ItemSlotView(1, "TFT_Item_NeedlesslyLargeRod", False),
                    ItemSlotView(2, "TFT_Item_GiantsBelt", False),
                ],
                modal_choices=[],
                opponents=_base_opponents(0, 0b00011100),
                loot_orbs=[
                    LootOrbView(0, "blue", 340, 540),
                    LootOrbView(2, "gold", 340, 620),
                ],
                carousel_entities=[],
                little_legend_xy=(960.0, 600.0),
                candidate_opponents_mask=0b00011100,
                active_traits={"KDA": 2, "Frontman": 2},
                placement_if_done=None,
                frame_seq=10,
                timestamp_monotonic=12.3,
                viewed_seat=0,
                augments=["TFT19_Augment_RichGetRicher"],
            ),
            0,
        )
    )

    # 2. Modal choice open (strict modal exclusivity: ONLY PickModalChoice legal!)
    snapshots.append(
        (
            "stage2_1_augment_modal_open",
            PlayerViewObservation(
                phase="prep",
                stage_round="2-1",
                stage=2,
                round_num=1,
                prep_remaining_sec=28.0,
                gold=10,
                level=3,
                xp_to_next=4,
                streak=0,
                hp=100,
                free_rerolls=1,
                shop_locked=False,
                shop=[
                    ShopSlotView(0, "TFT19_Olaf", 1, False),
                    ShopSlotView(1, "TFT19_Gnar", 1, False),
                    ShopSlotView(2, None, 0, True),
                    ShopSlotView(3, "TFT19_Varus", 1, False),
                    ShopSlotView(4, "TFT19_Kennen", 1, False),
                ],
                board=[BoardUnitView(10, "TFT19_Olaf", 1, 4, 3, [])],
                bench=[],
                items=[ItemSlotView(0, "TFT_Item_BFSword", False)],
                modal_choices=[
                    ModalChoiceView(0, "augment", "TFT19_Augment_RichGetRicher", "Rich Get Richer", True),
                    ModalChoiceView(1, "augment", "TFT19_Augment_JeweledLotus", "Jeweled Lotus", True),
                    ModalChoiceView(2, "augment", "TFT19_Augment_TradeSector", "Trade Sector", True),
                ],
                opponents=_base_opponents(0, 0b11111110),
                loot_orbs=[],
                carousel_entities=[],
                little_legend_xy=None,
                candidate_opponents_mask=0b11111110,
                active_traits={"Pentakill": 1},
                placement_if_done=None,
                frame_seq=20,
                timestamp_monotonic=20.0,
                viewed_seat=0,
                augments=[],
            ),
            0,
        )
    )

    # 3. Item & Consumable edge-case torture test:
    #    - Unique duplicate (`BlueBuff` on Ahri)
    #    - 3-item full unit (`Garen`)
    #    - `ThiefsGloves` on empty unit (`Seraphine`) vs 1-item unit (`Ahri`) vs `SparringGloves` holder (`KaiSa`)
    #    - `KDAEmblemItem` on KDA unit (`Ahri`) vs non-KDA unit (`Garen` / `Viego`)
    #    - `MagneticRemover`, `Reforger`, `ChampionDuplicator`, `LesserChampionDuplicator`
    snapshots.append(
        (
            "stage4_item_consumable_rules",
            PlayerViewObservation(
                phase="prep",
                stage_round="4-2",
                stage=4,
                round_num=2,
                prep_remaining_sec=19.0,
                gold=38,
                level=7,
                xp_to_next=24,
                streak=-3,
                hp=54,
                free_rerolls=0,
                shop_locked=False,
                shop=[
                    ShopSlotView(0, "TFT19_Ahri", 4, False),
                    ShopSlotView(1, "TFT19_Kayn", 5, False),
                    ShopSlotView(2, "TFT19_Ekko", 3, False),
                    ShopSlotView(3, "TFT19_Jinx", 4, False),
                    ShopSlotView(4, "TFT19_Viego", 3, False),
                ],
                board=[
                    # tile 28+2 = 30 -> unit_idx 2: Garen with 3 completed items (FULL!)
                    BoardUnitView(
                        20,
                        "TFT19_Garen",
                        2,
                        4,
                        2,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_GargoyleStoneplate", "TFT_Item_Crownguard"],
                    ),
                    # tile 28+4 = 32 -> unit_idx 4: Viego (non-KDA, 0 items, cost 3)
                    BoardUnitView(21, "TFT19_Viego", 2, 4, 4, []),
                    # tile 28+21 = 49 -> unit_idx 21: Ahri (KDA, cost 4, holds unique BlueBuff)
                    BoardUnitView(22, "TFT19_Ahri", 2, 7, 0, ["TFT_Item_BlueBuff"], permanent_stacks=12),
                    # tile 28+27 = 55 -> unit_idx 27: KaiSa (KDA, cost 3, holds SparringGloves component)
                    BoardUnitView(23, "TFT19_KaiSa", 2, 7, 6, ["TFT_Item_SparringGloves"]),
                    # tile 28+23 = 51 -> unit_idx 23: Seraphine (KDA, cost 2, holds ThiefsGloves!)
                    BoardUnitView(24, "TFT19_Seraphine", 2, 7, 2, ["TFT_Item_ThiefsGloves"]),
                    # tile 28+1 = 29 -> unit_idx 1: Mordekaiser (cost 4, 0 items)
                    BoardUnitView(25, "TFT19_Mordekaiser", 2, 4, 1, []),
                    # tile 28+5 = 33 -> unit_idx 5: Ekko (cost 3, 1 item)
                    BoardUnitView(26, "TFT19_Ekko", 2, 4, 5, ["TFT_Item_SunfireCape"]),
                ],
                bench=[
                    BoardUnitView(27, "TFT19_Kayn", 1, -1, 0, []),
                    BoardUnitView(28, "TFT19_Jinx", 1, -1, 1, []),
                ],
                items=[
                    ItemSlotView(0, "TFT_Item_BlueBuff", False),
                    ItemSlotView(1, "TFT_Item_ThiefsGloves", False),
                    ItemSlotView(2, "TFT_Item_SparringGloves", False),
                    ItemSlotView(3, "TFT19_Item_KDAEmblemItem", False),
                    ItemSlotView(4, "TFT_Item_MagneticRemover", True),
                    ItemSlotView(5, "TFT_Item_Reforger", True),
                    ItemSlotView(6, "TFT_Item_ChampionDuplicator", True),
                    ItemSlotView(7, "TFT_Item_LesserChampionDuplicator", True),
                    ItemSlotView(8, "TFT_Item_RabadonsDeathcap", False),
                ],
                modal_choices=[],
                opponents=_base_opponents(2, 0b00101010),
                loot_orbs=[LootOrbView(5, "prismatic", 1480, 540)],
                carousel_entities=[],
                little_legend_xy=(800.0, 500.0),
                candidate_opponents_mask=0b00101010,
                active_traits={"KDA": 3, "Frontman": 2},
                placement_if_done=None,
                frame_seq=42,
                timestamp_monotonic=42.0,
                viewed_seat=2,
                augments=["TFT19_Augment_RichGetRicher", "TFT19_Augment_JeweledLotus"],
            ),
            2,
        )
    )

    # 4. Full bench (9/9) + team cap expansion via ForceOfNature + star-up buy exception
    full_bench = [
        BoardUnitView(100 + i, "TFT19_Olaf" if i < 2 else "TFT19_Sett", 1, -1, i, [])
        for i in range(9)
    ]
    snapshots.append(
        (
            "full_bench_and_force_of_nature",
            PlayerViewObservation(
                phase="prep",
                stage_round="3-5",
                stage=3,
                round_num=5,
                prep_remaining_sec=11.2,
                gold=25,
                level=5,
                xp_to_next=16,
                streak=4,
                hp=82,
                free_rerolls=0,
                shop_locked=False,
                shop=[
                    ShopSlotView(0, "TFT19_Olaf", 1, False),  # 2 owned 1* copies -> star-up buy LEGAL!
                    ShopSlotView(1, "TFT19_Ahri", 4, False),  # 0 owned copies + full bench -> ILLEGAL!
                    ShopSlotView(2, "TFT19_Sett", 1, False),  # >=2 owned 1* copies -> LEGAL!
                    ShopSlotView(3, "TFT19_Jhin", 5, False),  # 0 owned copies + full bench -> ILLEGAL!
                    ShopSlotView(4, "TFT19_Kennen", 1, False),
                ],
                board=[
                    BoardUnitView(200, "TFT19_Garen", 2, 4, 2, []),
                    BoardUnitView(201, "TFT19_Braum", 2, 4, 4, []),
                    BoardUnitView(202, "TFT19_Varus", 2, 7, 0, []),
                    BoardUnitView(203, "TFT19_Jinx", 1, 7, 6, []),
                    BoardUnitView(204, "TFT19_Annie", 2, 7, 3, []),
                ],
                bench=full_bench,
                items=[
                    # ForceOfNature in inventory grants +1 team size cap (5 -> 6)!
                    ItemSlotView(0, "TFT_Item_ForceOfNature", False),
                    ItemSlotView(1, "TFT_Item_ChampionDuplicator", True),
                ],
                modal_choices=[],
                opponents=_base_opponents(5, 0b00000111, alive_count=5),
                loot_orbs=[],
                carousel_entities=[],
                little_legend_xy=None,
                candidate_opponents_mask=0b00000111,
                active_traits={"Frontman": 2},
                placement_if_done=None,
                frame_seq=88,
                timestamp_monotonic=88.0,
                viewed_seat=5,
                augments=["TFT19_Augment_TradeSector", "TFT19_Augment_TheDrop"],
            ),
            5,
        )
    )

    # 5. Level 10, 0 gold, 2 free rerolls, locked shop, full 15/15 items (Remover overflow check!)
    full_items = [ItemSlotView(i, "TFT_Item_BFSword", False) for i in range(13)] + [
        ItemSlotView(13, "TFT_Item_MagneticRemover", True),
        ItemSlotView(14, "TFT_Item_Reforger", True),
    ]
    snapshots.append(
        (
            "lvl10_zero_gold_free_reroll_full_items",
            PlayerViewObservation(
                phase="prep",
                stage_round="6-1",
                stage=6,
                round_num=1,
                prep_remaining_sec=5.0,
                gold=0,
                level=10,
                xp_to_next=0,
                streak=6,
                hp=32,
                free_rerolls=2,
                shop_locked=True,
                shop=[
                    ShopSlotView(0, "TFT19_Jhin", 5, False),
                    ShopSlotView(1, "TFT19_Yorick", 5, False),
                    ShopSlotView(2, "TFT19_Sona", 5, False),
                    ShopSlotView(3, "TFT19_Xayah", 5, False),
                    ShopSlotView(4, "TFT19_Kayn", 5, False),
                ],
                board=[
                    # 1 item -> Remover frees 1 slot for 1 item (15-15+1 = 1 >= 1 -> LEGAL!)
                    BoardUnitView(300, "TFT19_Yorick", 2, 4, 3, ["TFT_Item_WarmogsArmor"]),
                    # 2 items -> Remover frees 1 slot for 2 items (15-15+1 = 1 < 2 -> ILLEGAL!)
                    BoardUnitView(
                        301,
                        "TFT19_Jhin",
                        2,
                        7,
                        6,
                        ["TFT_Item_InfinityEdge", "TFT_Item_LastWhisper"],
                    ),
                ],
                bench=[],
                items=full_items,
                modal_choices=[],
                opponents=_base_opponents(7, 0b00000010, alive_count=2),
                loot_orbs=[],
                carousel_entities=[],
                little_legend_xy=None,
                candidate_opponents_mask=0b00000010,
                active_traits={"Pentakill": 1, "Classical": 1},
                placement_if_done=None,
                frame_seq=200,
                timestamp_monotonic=200.0,
                viewed_seat=7,
                augments=[
                    "TFT19_Augment_LevelUp",
                    "TFT19_Augment_JeweledLotusPrismatic",
                    "TFT19_Augment_SoulAwakening",
                ],
            ),
            7,
        )
    )

    # 6. Combat phase (ONLY EndPrepPhase legal)
    combat_obs = PlayerViewObservation(
        phase="combat",
        stage_round="3-2",
        stage=3,
        round_num=2,
        prep_remaining_sec=0.0,
        gold=22,
        level=6,
        xp_to_next=20,
        streak=1,
        hp=70,
        free_rerolls=0,
        shop_locked=False,
        shop=[ShopSlotView(i, "TFT19_Lillia", 1, False) for i in range(5)],
        board=[BoardUnitView(400, "TFT19_Lillia", 2, 4, 3, [], hp_ratio=0.72, mana_ratio=0.65)],
        bench=[],
        items=[],
        modal_choices=[],
        opponents=_base_opponents(0, 0b00000010),
        loot_orbs=[],
        carousel_entities=[],
        little_legend_xy=None,
        candidate_opponents_mask=0b00000010,
        active_traits={"KDA": 1},
        placement_if_done=None,
        frame_seq=300,
        timestamp_monotonic=300.0,
        viewed_seat=0,
        augments=["TFT19_Augment_RichGetRicher"],
    )
    snapshots.append(("combat_phase", combat_obs, 0))

    # 7. Carousel phase (ONLY EndPrepPhase legal)
    carousel_obs = PlayerViewObservation(
        phase="carousel",
        stage_round="2-4",
        stage=2,
        round_num=4,
        prep_remaining_sec=0.0,
        gold=18,
        level=4,
        xp_to_next=8,
        streak=-2,
        hp=84,
        free_rerolls=0,
        shop_locked=False,
        shop=[],
        board=[BoardUnitView(500, "TFT19_Kennen", 1, 4, 2, [])],
        bench=[],
        items=[],
        modal_choices=[],
        opponents=_base_opponents(3, 0b00010000),
        loot_orbs=[],
        carousel_entities=[],
        little_legend_xy=(960.0, 540.0),
        candidate_opponents_mask=0b00010000,
        active_traits={},
        placement_if_done=None,
        frame_seq=310,
        timestamp_monotonic=310.0,
        viewed_seat=3,
        augments=[],
    )
    snapshots.append(("carousel_phase", carousel_obs, 3))

    # 8. Gameover phase (ALL 2040 mask bits == 0)
    gameover_obs = PlayerViewObservation(
        phase="gameover",
        stage_round="6-3",
        stage=6,
        round_num=3,
        prep_remaining_sec=0.0,
        gold=0,
        level=9,
        xp_to_next=84,
        streak=-1,
        hp=0,
        free_rerolls=0,
        shop_locked=False,
        shop=[],
        board=[],
        bench=[],
        items=[],
        modal_choices=[],
        opponents=_base_opponents(1, 0, alive_count=1),
        loot_orbs=[],
        carousel_entities=[],
        little_legend_xy=None,
        candidate_opponents_mask=0,
        active_traits={},
        placement_if_done=2,
        frame_seq=400,
        timestamp_monotonic=400.0,
        viewed_seat=1,
        augments=["TFT19_Augment_HedgeFund"],
    )
    snapshots.append(("gameover_phase", gameover_obs, 1))

    # 9..16: Deterministic randomized prep states across seats 0..7 for broad coverage
    rng = random.Random(seed)
    champ_samples = [
        "TFT19_Lillia", "TFT19_Neeko", "TFT19_Olaf", "TFT19_Gnar", "TFT19_Ziggs",
        "TFT19_Annie", "TFT19_Ashe", "TFT19_Seraphine", "TFT19_Jax", "TFT19_Ekko",
        "TFT19_KaiSa", "TFT19_Viego", "TFT19_Ahri", "TFT19_Jinx", "TFT19_Garen",
        "TFT19_Mordekaiser", "TFT19_Jhin", "TFT19_Yorick", "TFT19_Sona", "TFT19_Kayn",
    ]
    item_samples = [
        "TFT_Item_BFSword", "TFT_Item_RecurveBow", "TFT_Item_NeedlesslyLargeRod",
        "TFT_Item_TearOfTheGoddess", "TFT_Item_ChainVest", "TFT_Item_GiantsBelt",
        "TFT_Item_InfinityEdge", "TFT_Item_BlueBuff", "TFT_Item_WarmogsArmor",
        "TFT_Item_Bloodthirster", "TFT_Item_MagneticRemover", "TFT_Item_Reforger",
    ]
    for idx in range(8):
        seat = idx
        lvl = rng.randint(3, 9)
        n_board = min(lvl, rng.randint(1, 6))
        tiles = rng.sample([(r, c) for r in range(4, 8) for c in range(7)], n_board)
        b_units = [
            BoardUnitView(
                unit_id=700 + idx * 20 + j,
                champion_id=rng.choice(champ_samples),
                star=rng.choice([1, 1, 2, 2, 3]),
                row=r,
                col=c,
                items=rng.sample(["TFT_Item_WarmogsArmor", "TFT_Item_InfinityEdge", "TFT_Item_RabadonsDeathcap"], rng.randint(0, 2)),
            )
            for j, (r, c) in enumerate(tiles)
        ]
        n_bench = rng.randint(0, 5)
        bench_slots = rng.sample(range(9), n_bench)
        bench_units = [
            BoardUnitView(
                unit_id=800 + idx * 20 + j,
                champion_id=rng.choice(champ_samples),
                star=1,
                row=-1,
                col=bs,
                items=[],
            )
            for j, bs in enumerate(bench_slots)
        ]
        n_items = rng.randint(0, 6)
        inv_items = [
            ItemSlotView(
                slot=s,
                item_id=(iid := rng.choice(item_samples)),
                is_consumable=(iid in BUILTIN_CONSUMABLE_IDS),
            )
            for s in sorted(rng.sample(range(15), n_items))
        ]
        cand_mask = rng.randint(1, 255) & ~(1 << seat)
        snapshots.append(
            (
                f"random_prep_seat{seat}",
                PlayerViewObservation(
                    phase="prep",
                    stage_round=f"{rng.randint(2,5)}-{rng.randint(1,6)}",
                    stage=rng.randint(2, 5),
                    round_num=rng.randint(1, 6),
                    prep_remaining_sec=round(rng.uniform(2.0, 28.0), 2),
                    gold=rng.randint(0, 65),
                    level=lvl,
                    xp_to_next=rng.randint(2, 60),
                    streak=rng.randint(-5, 6),
                    hp=rng.randint(12, 100),
                    free_rerolls=rng.randint(0, 2),
                    shop_locked=bool(rng.random() < 0.2),
                    shop=[
                        ShopSlotView(s, rng.choice(champ_samples), rng.randint(1, 5), bool(rng.random() < 0.25))
                        for s in range(5)
                    ],
                    board=b_units,
                    bench=bench_units,
                    items=inv_items,
                    modal_choices=[],
                    opponents=_base_opponents(seat, cand_mask),
                    loot_orbs=[LootOrbView(0, "gray", 340, 540)] if (idx % 2 == 0) else [],
                    carousel_entities=[],
                    little_legend_xy=None,
                    candidate_opponents_mask=cand_mask,
                    active_traits={"KDA": 2, "Frontman": 2},
                    placement_if_done=None,
                    frame_seq=500 + idx,
                    timestamp_monotonic=500.0 + idx,
                    viewed_seat=seat,
                    augments=["TFT19_Augment_JeweledLotus"],
                ),
                seat,
            )
        )

    return snapshots


# ---------------------------------------------------------------------------
# Mask Structure & Edge-Rule Auditor
# ---------------------------------------------------------------------------


def _audit_mask_structure(mask: Sequence[int], phase: str, has_modal: bool) -> list[str]:
    errs: list[str] = []
    if len(mask) != ACTION_MASK_LEN:
        return [f"mask length {len(mask)} != {ACTION_MASK_LEN}"]
    for idx, v in enumerate(mask):
        if v not in (0, 1):
            errs.append(f"mask[{idx}]={v} not binary 0/1")
            break

    # Verify top-level action_type flags match their sub-parameter masks
    def any_bit(start: int, length: int) -> int:
        return 1 if any(mask[start + i] == 1 for i in range(length)) else 0

    if mask[0] != any_bit(MASK_BUY_SHOP_OFFSET, SHOP_SLOTS):
        errs.append("mask[0] (BuyShop) disagrees with buy_shop sub-mask")
    if mask[3] != any_bit(MASK_PICK_MODAL_OFFSET, MODAL_SLOTS):
        errs.append("mask[3] (PickModalChoice) disagrees with pick_modal sub-mask")
    if mask[5] != any_bit(MASK_SELL_SLOT_OFFSET, UNIT_SLOTS):
        errs.append("mask[5] (SellSlot) disagrees with sell_slot sub-mask")
    if mask[6] != any_bit(MASK_MOVE_SRC_OFFSET, UNIT_SLOTS):
        errs.append("mask[6] (MoveOrSwapUnit) disagrees with move_src sub-mask")
    for s in range(UNIT_SLOTS):
        dst_any = any_bit(MASK_MOVE_DST_OFFSET + s * UNIT_SLOTS, UNIT_SLOTS)
        if mask[MASK_MOVE_SRC_OFFSET + s] != dst_any:
            errs.append(f"move_src[{s}] disagrees with move_dst row {s}")
            break
        if mask[MASK_MOVE_DST_OFFSET + s * UNIT_SLOTS + s] != 0:
            errs.append(f"move_dst[{s},{s}] self-swap must be 0")
            break
    if mask[7] != any_bit(MASK_ITEM_SRC_OFFSET, ITEM_SLOTS):
        errs.append("mask[7] (ApplyItemOrConsumable) disagrees with item_src sub-mask")
    for it in range(ITEM_SLOTS):
        dst_any = any_bit(MASK_ITEM_DST_OFFSET + it * UNIT_SLOTS, UNIT_SLOTS)
        if mask[MASK_ITEM_SRC_OFFSET + it] != dst_any:
            errs.append(f"item_src[{it}] disagrees with item_dst row {it}")
            break
    if mask[8] != any_bit(MASK_COLLECT_ORB_OFFSET, MAX_LOOT_ORBS):
        errs.append("mask[8] (CollectLootOrb) disagrees with collect_orb sub-mask")

    if phase == "gameover":
        if sum(mask) != 0:
            errs.append(f"gameover phase must have all-zero mask, sum={sum(mask)}")
    elif phase in ("combat", "carousel"):
        if mask[9] != 1 or sum(mask[:9]) != 0:
            errs.append(f"{phase} phase must allow ONLY EndPrepPhase(9)")
    elif phase == "prep":
        if sum(mask[:NUM_ACTION_TYPES]) < 1:
            errs.append("deadlock: prep phase has zero legal action types")
        if has_modal:
            if mask[3] != 1 or any(mask[t] != 0 for t in range(NUM_ACTION_TYPES) if t != 3):
                errs.append("modal open must enforce strict PickModalChoice(3) exclusivity")
    return errs


def _compare_metadata(
    label: str,
    actual: dict[str, Any],
    canonical: dict[str, Any],
) -> list[str]:
    errs: list[str] = []
    for key in (
        "contract_version",
        "set_id",
        "patch",
        "vocab_hash",
        "obs_shape",
        "action_mask_len",
        "num_action_types",
        "champion_count",
        "item_count",
        "trait_count",
        "augment_count",
    ):
        if actual.get(key) != canonical.get(key):
            errs.append(f"{label}.{key}={actual.get(key)!r} != canonical {canonical.get(key)!r}")
    for list_key in ("champions", "items", "traits", "augments"):
        a_list = list(actual.get(list_key, []))
        c_list = list(canonical.get(list_key, []))
        if a_list != c_list:
            errs.append(
                f"{label}.{list_key} mismatch (len {len(a_list)} vs {len(c_list)})"
            )
    return errs


# ---------------------------------------------------------------------------
# Main G2 Contract & Mask Audit Function
# ---------------------------------------------------------------------------


def run_g2_contract_audit(
    data_dir: str | Path,
    *,
    python_encoder: Optional[Any] = None,
    rust_backend: Optional[RustMacroContractBackend] = None,
    tft_py_mod: Optional[Any] = None,
    num_fuzz_steps: int = 240,
    tensor_atol: float = 1e-5,
    seed: int = 2026,
    require_rust_macro_env: bool = False,
) -> G2ContractAuditReport:
    """Executes the full G2 Contract & Mask Gate audit."""
    canonical = build_canonical_contract_metadata(data_dir)
    checks: list[GateCheckResult] = []

    # Load Python encoder
    py_enc = python_encoder
    if py_enc is None:
        try:
            py_enc = load_python_tensor_encoder(data_dir)
        except Exception as exc:
            checks.append(
                GateCheckResult(
                    check_id="G2.0_python_encoder_load",
                    name="Load PlayerViewTensorEncoder",
                    passed=False,
                    detail=f"Failed to load PlayerViewTensorEncoder: {exc}",
                    metrics={"error": str(exc)},
                )
            )
            return G2ContractAuditReport(
                passed=False,
                patch=canonical["patch"],
                set_id=canonical["set_id"],
                canonical_vocab_hash=canonical["vocab_hash"],
                python_encoder_available=False,
                rust_macro_env_available=False,
                snapshots_checked=0,
                fuzz_actions_tested=0,
                illegal_actions_leaked=0,
                deadlock_count=0,
                max_tensor_abs_diff=float("inf"),
                mask_bit_mismatches=0,
                checks=checks,
            )

    # Detect Rust backend (or use injected mock/real backend)
    rust = rust_backend if rust_backend is not None else detect_rust_macro_backend(data_dir, tft_py_mod=tft_py_mod)
    rust_available = rust is not None

    # --- Check G2.1: Version-Locked Metadata & Vocab Hash ---
    meta_errors: list[str] = []
    py_meta = py_enc.contract_metadata()
    meta_errors.extend(_compare_metadata("python", py_meta, canonical))
    rust_meta: Optional[dict[str, Any]] = None
    if rust_available:
        try:
            rust_meta = rust.contract_metadata()  # type: ignore[union-attr]
            meta_errors.extend(_compare_metadata("rust", rust_meta, canonical))
        except Exception as exc:
            meta_errors.append(f"rust.contract_metadata() raised: {exc}")

    g2_1_ok = len(meta_errors) == 0 and (rust_available or not require_rust_macro_env)
    g2_1_detail = (
        f"contract_v{canonical['contract_version']}, vocab_hash={canonical['vocab_hash']}, "
        f"obs={canonical['obs_shape']}, mask={canonical['action_mask_len']}, "
        f"vocab=({canonical['champion_count']}C/{canonical['item_count']}I/"
        f"{canonical['trait_count']}T/{canonical['augment_count']}A), "
        f"rust_available={rust_available}"
    )
    if meta_errors:
        g2_1_detail += f"; errors={meta_errors[:3]}"
    elif require_rust_macro_env and not rust_available:
        g2_1_detail += "; FAILED: require_rust_macro_env=True but tft_py.VecMacroEnv not built yet"

    checks.append(
        GateCheckResult(
            check_id="G2.1_metadata_and_vocab_lock",
            name="Contract Version, Vocab Hash & Schema Lock",
            passed=g2_1_ok,
            detail=g2_1_detail,
            metrics={
                "canonical_vocab_hash": canonical["vocab_hash"],
                "python_vocab_hash": py_meta.get("vocab_hash"),
                "rust_vocab_hash": rust_meta.get("vocab_hash") if rust_meta else None,
                "rust_macro_env_available": rust_available,
                "errors": meta_errors,
            },
        )
    )

    # --- Build audit snapshots ---
    snapshots = generate_g2_audit_snapshots(seed=seed)

    # Optionally include live VecMacroEnv snapshots across early/mid/late game states
    live_rust_triples: list[dict[str, Any]] = []
    if isinstance(rust, TftPyRustMacroAdapter):
        live_rust_triples = rust.sample_live_env_snapshots(num_steps=8, seed=seed)

    # --- Check G2.2: Tensor Encoding Invariants & Cross-Language Parity ---
    tensor_errors: list[str] = []
    max_abs_diff = 0.0
    worst_diff_loc: Optional[dict[str, Any]] = None
    in_place_buf = array("f", [0.0] * OBS_FLAT_LEN)

    for label, obs, self_seat in snapshots:
        py_vec = py_enc.encode_observation(obs, self_seat=self_seat)
        if len(py_vec) != OBS_FLAT_LEN:
            tensor_errors.append(f"{label}: Python obs len {len(py_vec)} != {OBS_FLAT_LEN}")
            continue
        if any(not math.isfinite(v) for v in py_vec):
            tensor_errors.append(f"{label}: Python obs contains NaN/Inf")
            continue

        # Verify zero-copy in-place encoding matches bit-for-bit
        py_enc.encode_observation_into(obs, in_place_buf, self_seat=self_seat)
        if list(in_place_buf) != list(py_vec):
            tensor_errors.append(f"{label}: encode_observation_into != encode_observation")

        # Verify empty token slot convention f[0]=token_type/10.0, f[1..32]==0.0
        for tok in range(NUM_TOKENS):
            base = tok * TOKEN_DIM
            if abs(py_vec[base] - _TOKEN_TYPE_F0[tok]) > 1e-6:
                tensor_errors.append(
                    f"{label}: tok[{tok}][0]={py_vec[base]} != {_TOKEN_TYPE_F0[tok]}"
                )
                break
            if tok >= 1 and py_vec[base + 1] == 0.0:
                if any(py_vec[base + j] != 0.0 for j in range(2, TOKEN_DIM)):
                    tensor_errors.append(f"{label}: empty tok[{tok}] has non-zero features")
                    break

        # Verify PublicPlayerView JSON round-trip exactness
        pv_dict = py_enc.observation_to_public_view_dict(obs, self_seat=self_seat)
        rt_vec = py_enc.encode_public_view_dict(pv_dict)
        rt_diff = max((abs(a - b) for a, b in zip(py_vec, rt_vec)), default=0.0)
        if rt_diff > 1e-7:
            tensor_errors.append(f"{label}: PublicPlayerView round-trip diff={rt_diff:.3e}")

        # Verify Player-View invariance (non-public visual metadata changes do not alter tensor)
        orig_seq = obs.frame_seq
        orig_ts = obs.timestamp_monotonic
        obs.frame_seq = orig_seq + 999
        obs.timestamp_monotonic = orig_ts + 123.456
        inv_vec = py_enc.encode_observation(obs, self_seat=self_seat)
        obs.frame_seq = orig_seq
        obs.timestamp_monotonic = orig_ts
        if list(inv_vec) != list(py_vec):
            tensor_errors.append(f"{label}: Player-View invariance violated on visual metadata change")

        # Rust <-> Python cross-encoding parity
        if rust_available:
            pv_json = json.dumps(pv_dict)
            try:
                rust_vec = rust.encode_public_view_json(pv_json)  # type: ignore[union-attr]
                if len(rust_vec) != OBS_FLAT_LEN:
                    tensor_errors.append(f"{label}: Rust obs len {len(rust_vec)} != {OBS_FLAT_LEN}")
                else:
                    for idx, (pv, rv) in enumerate(zip(py_vec, rust_vec)):
                        d = abs(float(pv) - float(rv))
                        if d > max_abs_diff:
                            max_abs_diff = d
                            worst_diff_loc = {
                                "snapshot": label,
                                "token": idx // TOKEN_DIM,
                                "feature": idx % TOKEN_DIM,
                                "py": float(pv),
                                "rust": float(rv),
                                "abs_diff": d,
                            }
            except Exception as exc:
                tensor_errors.append(f"{label}: rust.encode_public_view_json raised: {exc}")

    # Also cross-check live VecMacroEnv exported snapshots if any
    for i, item in enumerate(live_rust_triples):
        pv_dict = item["public_view"]
        py_vec = py_enc.encode_public_view_dict(pv_dict)
        if item["obs"] is not None:
            for idx, (pv, rv) in enumerate(zip(py_vec, item["obs"])):
                d = abs(float(pv) - float(rv))
                if d > max_abs_diff:
                    max_abs_diff = d
                    worst_diff_loc = {
                        "snapshot": f"live_vec_env_{i}",
                        "token": idx // TOKEN_DIM,
                        "feature": idx % TOKEN_DIM,
                        "py": float(pv),
                        "rust": float(rv),
                        "abs_diff": d,
                    }

    if rust_available and max_abs_diff >= tensor_atol:
        tensor_errors.append(
            f"Rust-Python tensor max_abs_diff={max_abs_diff:.3e} >= {tensor_atol:.1e} at {worst_diff_loc}"
        )

    g2_2_ok = len(tensor_errors) == 0 and (rust_available or not require_rust_macro_env)
    checks.append(
        GateCheckResult(
            check_id="G2.2_tensor_encoding_and_parity",
            name="Player-View [75,32] Tensor Invariants & Rust Parity",
            passed=g2_2_ok,
            detail=(
                f"Checked {len(snapshots) + len(live_rust_triples)} snapshots; "
                f"rust_available={rust_available}, max_abs_diff={max_abs_diff:.3e} (< {tensor_atol:.1e}), "
                f"errors={len(tensor_errors)}"
            ),
            metrics={
                "snapshots_checked": len(snapshots) + len(live_rust_triples),
                "max_abs_diff": max_abs_diff,
                "tensor_atol": tensor_atol,
                "worst_diff_loc": worst_diff_loc,
                "errors": tensor_errors[:10],
            },
        )
    )

    # --- Check G2.3: Legal Action Mask Parity, Rule Checks & Fuzzing ---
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

    mask_errors: list[str] = []
    mask_bit_mismatches = 0
    deadlock_count = 0
    illegal_actions_leaked = 0
    fuzz_actions_tested = 0

    by_label = {label: (obs, seat) for label, obs, seat in snapshots}
    for label, obs, self_seat in snapshots:
        py_mask = py_enc.compute_legal_action_mask(obs)
        has_modal = any(mc.available for mc in obs.modal_choices)
        struct_errs = _audit_mask_structure(py_mask, obs.phase, has_modal)
        if struct_errs:
            mask_errors.extend(f"{label}: {e}" for e in struct_errs)
            if any("deadlock" in e for e in struct_errs):
                deadlock_count += 1

        if rust_available:
            pv_dict = py_enc.observation_to_public_view_dict(obs, self_seat=self_seat)
            try:
                rust_mask = rust.compute_legal_action_mask_json(json.dumps(pv_dict))  # type: ignore[union-attr]
                if len(rust_mask) != ACTION_MASK_LEN:
                    mask_errors.append(f"{label}: Rust mask len {len(rust_mask)} != {ACTION_MASK_LEN}")
                else:
                    diffs = sum(1 for a, b in zip(py_mask, rust_mask) if int(a) != int(b))
                    mask_bit_mismatches += diffs
                    if diffs > 0:
                        first_idx = next(i for i, (a, b) in enumerate(zip(py_mask, rust_mask)) if int(a) != int(b))
                        mask_errors.append(
                            f"{label}: {diffs} mask bit mismatch(es) (first at idx={first_idx}: py={py_mask[first_idx]}, rust={rust_mask[first_idx]})"
                        )
            except Exception as exc:
                mask_errors.append(f"{label}: rust.compute_legal_action_mask_json raised: {exc}")

    for i, item in enumerate(live_rust_triples):
        if item["mask"] is not None:
            py_mask = py_enc.compute_legal_action_mask_from_public_view_dict(item["public_view"])
            diffs = sum(1 for a, b in zip(py_mask, item["mask"]) if int(a) != int(b))
            mask_bit_mismatches += diffs
            if diffs > 0:
                mask_errors.append(f"live_vec_env_{i}: {diffs} mask bit mismatch(es)")

    live_illegal_probe_detail = "skipped"
    if isinstance(rust, TftPyRustMacroAdapter):
        probe_ok, live_illegal_probe_detail = rust.probe_live_illegal_action_rejection(seed=seed)
        if not probe_ok:
            illegal_actions_leaked += 1
            mask_errors.append(live_illegal_probe_detail)

    # Targeted illegal vs legal action assertions on crafted edge-case snapshots
    def _assert_action_legality(snap_name: str, action: Any, expected_legal: bool, desc: str) -> None:
        nonlocal illegal_actions_leaked, fuzz_actions_tested
        fuzz_actions_tested += 1
        obs, _ = by_label[snap_name]
        actual = bool(py_enc.is_gui_action_legal(obs, action))
        if actual != expected_legal:
            if not expected_legal and actual:
                illegal_actions_leaked += 1
            mask_errors.append(f"{snap_name} ({desc}): expected legal={expected_legal}, got {actual}")

    # Modal exclusivity
    _assert_action_legality("stage2_1_augment_modal_open", PickModalChoiceAction(0), True, "modal choice 0 legal")
    _assert_action_legality("stage2_1_augment_modal_open", BuyShopAction(0), False, "BuyShop blocked during modal")
    _assert_action_legality("stage2_1_augment_modal_open", EndPrepPhaseAction(), False, "EndPrep blocked during modal")

    # Item & consumable rules
    # Garen at tile 30 (3 items full) -> RabadonsDeathcap (slot 8) ILLEGAL
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(8, "board", 30), False, "4th item on 3-item Garen illegal")
    # Ahri at tile 49 holds unique BlueBuff -> slot 0 BlueBuff ILLEGAL, slot 8 Rabadons LEGAL
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(0, "board", 49), False, "duplicate unique BlueBuff on Ahri illegal")
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(8, "board", 49), True, "legal Rabadons on Ahri")
    # Thief's Gloves (slot 1): legal on empty Viego (tile 32), illegal on 1-item Ahri (tile 49)
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(1, "board", 32), True, "ThiefsGloves on empty Viego legal")
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(1, "board", 49), False, "ThiefsGloves on 1-item Ahri illegal")
    # Seraphine (tile 51) holds Thief's Gloves -> non-consumable Rabadons (slot 8) ILLEGAL, MagneticRemover (slot 4) LEGAL
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(8, "board", 51), False, "item on ThiefsGloves holder illegal")
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(4, "board", 51), True, "MagneticRemover on ThiefsGloves holder legal")
    # KDA Emblem (slot 3): ILLEGAL on KDA Ahri (tile 49), LEGAL on non-KDA Viego (tile 32)
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(3, "board", 49), False, "KDA Emblem on KDA Ahri illegal")
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(3, "board", 32), True, "KDA Emblem on non-KDA Viego legal")
    # LesserChampionDuplicator (slot 7): LEGAL on 3-cost Viego (tile 32), ILLEGAL on 4-cost Ahri (tile 49)
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(7, "board", 32), True, "LesserDuplicator on 3-cost Viego legal")
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(7, "board", 49), False, "LesserDuplicator on 4-cost Ahri illegal")
    # MagneticRemover (slot 4): ILLEGAL on 0-item Viego (tile 32)
    _assert_action_legality("stage4_item_consumable_rules", ApplyItemOrConsumableAction(4, "board", 32), False, "Remover on 0-item Viego illegal")

    # Full bench + ForceOfNature (+1 team cap: 5+1=6)
    _assert_action_legality("full_bench_and_force_of_nature", BuyShopAction(0), True, "star-up buy on full bench legal")
    _assert_action_legality("full_bench_and_force_of_nature", BuyShopAction(1), False, "non-star-up buy on full bench illegal")
    _assert_action_legality("full_bench_and_force_of_nature", MoveOrSwapUnitAction("bench", 0, "board", 28), True, "bench->empty board allowed via ForceOfNature +1 cap")

    # Level 10 / 0 gold / free rerolls / 15-item Remover overflow
    _assert_action_legality("lvl10_zero_gold_free_reroll_full_items", BuyXpAction(), False, "BuyXp at level 10 illegal")
    _assert_action_legality("lvl10_zero_gold_free_reroll_full_items", RefreshShopAction(), True, "RefreshShop with free_rerolls=2 legal")
    _assert_action_legality("lvl10_zero_gold_free_reroll_full_items", ApplyItemOrConsumableAction(13, "board", 31), True, "Remover on 1-item Yorick at 15/15 inv legal")
    _assert_action_legality("lvl10_zero_gold_free_reroll_full_items", ApplyItemOrConsumableAction(13, "board", 55), False, "Remover on 2-item Jhin at 15/15 inv overflows -> illegal")

    # Phase locks
    _assert_action_legality("combat_phase", EndPrepPhaseAction(), True, "combat allows EndPrep")
    _assert_action_legality("combat_phase", BuyShopAction(0), False, "combat blocks BuyShop")
    _assert_action_legality("gameover_phase", EndPrepPhaseAction(), False, "gameover blocks all actions")

    # Randomized fuzzing over action primitives across all snapshots checking zero illegal leaks
    fuzz_rng = random.Random(seed + 99)
    for _ in range(num_fuzz_steps):
        _, obs, _ = fuzz_rng.choice(snapshots)
        mask = py_enc.compute_legal_action_mask(obs)
        fuzz_actions_tested += 1
        kind = fuzz_rng.randint(0, 9)
        if kind == 0:
            slot = fuzz_rng.randint(0, 4)
            act = BuyShopAction(slot)
            # Independently check impossible cases
            sv = next((s for s in obs.shop if s.slot == slot), None)
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or sv is None
                or sv.purchased
                or not sv.champion_id
                or obs.gold < sv.cost
            )
        elif kind == 1:
            act = RefreshShopAction()
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or (obs.free_rerolls <= 0 and obs.gold < 2)
            )
        elif kind == 2:
            act = BuyXpAction()
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or obs.level >= 10
                or obs.gold < 4
            )
        elif kind == 3:
            idx = fuzz_rng.randint(0, 3)
            act = PickModalChoiceAction(idx)
            mc = next((m for m in obs.modal_choices if m.index == idx), None)
            obviously_illegal = obs.phase != "prep" or mc is None or not mc.available
        elif kind == 4:
            act = ToggleShopLockAction()
            obviously_illegal = obs.phase != "prep" or any(mc.available for mc in obs.modal_choices)
        elif kind == 5:
            if fuzz_rng.random() < 0.5:
                tile = fuzz_rng.randint(28, 55)
                act = SellSlotAction("board", tile)
                obviously_illegal = (
                    obs.phase != "prep"
                    or any(mc.available for mc in obs.modal_choices)
                    or obs.get_board_unit(tile) is None
                )
            else:
                bs = fuzz_rng.randint(0, 8)
                act = SellSlotAction("bench", bs)
                obviously_illegal = (
                    obs.phase != "prep"
                    or any(mc.available for mc in obs.modal_choices)
                    or obs.get_bench_unit(bs) is None
                )
        elif kind == 6:
            src_tile = fuzz_rng.randint(28, 55)
            dst_tile = fuzz_rng.randint(28, 55)
            act = MoveOrSwapUnitAction("board", src_tile, "board", dst_tile)
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or src_tile == dst_tile
                or obs.get_board_unit(src_tile) is None
            )
        elif kind == 7:
            islt = fuzz_rng.randint(0, 14)
            tile = fuzz_rng.randint(28, 55)
            act = ApplyItemOrConsumableAction(islt, "board", tile)
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or obs.get_item_slot(islt) is None
                or obs.get_board_unit(tile) is None
            )
        elif kind == 8:
            oi = fuzz_rng.randint(0, 7)
            act = CollectLootOrbAction(oi, 340, 540)
            obviously_illegal = (
                obs.phase != "prep"
                or any(mc.available for mc in obs.modal_choices)
                or not any(o.orb_idx == oi for o in obs.loot_orbs)
            )
        else:
            act = EndPrepPhaseAction()
            obviously_illegal = obs.phase == "gameover" or (
                obs.phase == "prep" and any(mc.available for mc in obs.modal_choices)
            )

        if obviously_illegal and py_enc.is_gui_action_legal(obs, act, mask=mask):
            illegal_actions_leaked += 1
            mask_errors.append(f"Fuzzer leaked obviously illegal action: {act}")

    g2_3_ok = (
        len(mask_errors) == 0
        and mask_bit_mismatches == 0
        and illegal_actions_leaked == 0
        and deadlock_count == 0
        and (rust_available or not require_rust_macro_env)
    )
    checks.append(
        GateCheckResult(
            check_id="G2.3_action_mask_parity_and_fuzz",
            name="Legal Action Mask [2040] Parity & Illegal-Action Fuzz Audit",
            passed=g2_3_ok,
            detail=(
                f"Fuzzed {fuzz_actions_tested} actions across {len(snapshots)} states; "
                f"illegal_leaked={illegal_actions_leaked}, deadlocks={deadlock_count}, "
                f"rust_mask_mismatches={mask_bit_mismatches}"
            ),
            metrics={
                "fuzz_actions_tested": fuzz_actions_tested,
                "illegal_actions_leaked": illegal_actions_leaked,
                "deadlock_count": deadlock_count,
                "mask_bit_mismatches": mask_bit_mismatches,
                "errors": mask_errors[:10],
            },
        )
    )

    overall_passed = all(c.passed for c in checks)
    return G2ContractAuditReport(
        passed=overall_passed,
        patch=canonical["patch"],
        set_id=canonical["set_id"],
        canonical_vocab_hash=canonical["vocab_hash"],
        python_encoder_available=True,
        rust_macro_env_available=rust_available,
        snapshots_checked=len(snapshots) + len(live_rust_triples),
        fuzz_actions_tested=fuzz_actions_tested,
        illegal_actions_leaked=illegal_actions_leaked,
        deadlock_count=deadlock_count,
        max_tensor_abs_diff=max_abs_diff,
        mask_bit_mismatches=mask_bit_mismatches,
        checks=checks,
        metrics={
            "canonical": {k: v for k, v in canonical.items() if k not in ("champions", "items", "traits", "augments")},
            "require_rust_macro_env": require_rust_macro_env,
        },
    )
