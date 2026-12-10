"""Locked G2 Contract v1 Player-View Observation Encoder & Legal Action Mask (`PLAN_v3.0.md` §7.1, §7.2, §9.2 G2).

Provides 100% version-locked, zero-hidden-information parity with Rust `crates/tft-macro-env`:
- Fixed `[75, 32]` float32 (`OBS_FLAT_LEN = 2400`) entity-token tensor stored in pure-Python
  `array('f')` (directly zero-copy compatible with `memoryview` / `numpy.asarray` / PyTorch).
- Fixed `[2040]` uint8 (`ACTION_MASK_LEN = 2040`) hierarchical legal action mask stored in
  `bytearray` (exact `0`/`1` flags across all 10 `GuiAction` primitives and pointer parameters).
- Deterministic 64-bit FNV-1a `vocab_hash` locking `(set_id, patch, champions, items, traits,
  augments, obs_shape, action_mask_len)` against `data/s19_19.1b/`.
- Canonical `PublicPlayerView` JSON interchange helpers (`observation_to_public_view_dict` /
  `public_view_dict_to_observation`) for cross-language Rust <-> Python G2 gate verification.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, MutableSequence

from .contracts import (
    BENCH_SLOTS,
    BLUE_ROW_OFFSET,
    BLUE_TILE_OFFSET,
    BOARD_COLS,
    BOARD_TILES,
    ITEM_SLOTS,
    MODAL_SLOTS,
    NUM_SEATS,
    SHOP_SLOTS,
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
    GuiAction,
    ItemSlotView,
    LootOrbView,
    ModalChoiceView,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PickModalChoiceAction,
    PlayerViewObservation,
    RefreshShopAction,
    SellSlotAction,
    ShopSlotView,
    ToggleShopLockAction,
)
from .layout_1080p import BUILTIN_CONSUMABLE_IDS, DEFAULT_DATA_DIR, SCREEN_HEIGHT, SCREEN_WIDTH

# ---------------------------------------------------------------------------
# Locked G2 Contract v1 Constants
# ---------------------------------------------------------------------------

OBS_CONTRACT_VERSION: int = 1
NUM_TOKENS: int = 75
TOKEN_DIM: int = 32
OBS_FLAT_LEN: int = NUM_TOKENS * TOKEN_DIM  # 2400
NUM_ACTION_TYPES: int = 10
ACTION_MASK_LEN: int = 2040

# Token section offsets in the [75, 32] tensor
TOKEN_GLOBAL: int = 0
TOKEN_BOARD_START: int = 1
TOKEN_BOARD_COUNT: int = 12  # 1..13
TOKEN_BENCH_START: int = 13
TOKEN_BENCH_COUNT: int = 9  # 13..22
TOKEN_SHOP_START: int = 22
TOKEN_SHOP_COUNT: int = 5  # 22..27
TOKEN_MODAL_START: int = 27
TOKEN_MODAL_COUNT: int = 4  # 27..31
TOKEN_ITEM_START: int = 31
TOKEN_ITEM_COUNT: int = 15  # 31..46
TOKEN_OPP_START: int = 46
TOKEN_OPP_COUNT: int = 7  # 46..53
TOKEN_POOL_BELIEF: int = 53
TOKEN_ORB_START: int = 54
TOKEN_ORB_COUNT: int = 8  # 54..62
TOKEN_AUGMENT_START: int = 62
TOKEN_AUGMENT_COUNT: int = 3  # 62..65
TOKEN_TRAIT_START: int = 65
TOKEN_TRAIT_COUNT: int = 10  # 65..75

# Action type indices in [0..10]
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

# Unit slot addressing in action mask: 0..28 = Blue board tiles (28..55), 28..37 = bench (0..9)
BLUE_BOARD_SLOTS: int = 28
UNIT_SLOTS: int = BLUE_BOARD_SLOTS + BENCH_SLOTS  # 37
MAX_LOOT_ORBS: int = 8

# Action mask section offsets (sum = 10 + 5 + 4 + 37 + 37 + 1369 + 15 + 555 + 8 = 2040)
MASK_ACTION_TYPE_OFFSET: int = 0
MASK_BUY_SHOP_OFFSET: int = 10
MASK_PICK_MODAL_OFFSET: int = 15
MASK_SELL_SLOT_OFFSET: int = 19
MASK_MOVE_SRC_OFFSET: int = 56
MASK_MOVE_DST_OFFSET: int = 93
MASK_ITEM_SRC_OFFSET: int = 1462
MASK_ITEM_DST_OFFSET: int = 1477
MASK_COLLECT_ORB_OFFSET: int = 2032

# Canonical categorical encodings (locked with Rust `crates/tft-macro-env`)
PHASE_TO_CODE: dict[str, int] = {
    "prep": 0,
    "combat": 1,
    "carousel": 2,
    "gameover": 3,
}

ROLE_TO_CODE: dict[str, int] = {
    "Tank": 1,
    "Fighter": 2,
    "Assassin": 3,
    "Marksman": 4,
    "Caster": 5,
    "Specialist": 6,
}

MODAL_KIND_TO_CODE: dict[str, int] = {
    "augment": 1,
    "anvil": 2,
    "encounter": 3,
    "other": 4,
}

AUGMENT_TIER_TO_CODE: dict[str, int] = {
    "Silver": 1,
    "Gold": 2,
    "Prismatic": 3,
}

AUGMENT_KIND_TO_CODE: dict[str, int] = {
    "Combat": 1,
    "Economy": 2,
    "Trait": 3,
    "RuleBreaker": 4,
}

ITEM_CATEGORY_TO_CODE: dict[str, int] = {
    "Component": 1,
    "Completed": 2,
    "Emblem": 3,
    "Radiant": 4,
    "Artifact": 5,
    "Support": 6,
    "Consumable": 7,
}

ORB_TIER_TO_CODE: dict[str, int] = {
    "gray": 1,
    "blue": 2,
    "gold": 3,
    "prismatic": 4,
}

CONSUMABLE_CHAMPION_DUPLICATOR = "TFT_Item_ChampionDuplicator"
CONSUMABLE_LESSER_CHAMPION_DUPLICATOR = "TFT_Item_LesserChampionDuplicator"
CONSUMABLE_MAGNETIC_REMOVER = "TFT_Item_MagneticRemover"
CONSUMABLE_REFORGER = "TFT_Item_Reforger"
THIEFS_GLOVES_ID = "TFT_Item_ThiefsGloves"
FORCE_OF_NATURE_ID = "TFT_Item_ForceOfNature"


def is_full_duplicator_item(item_id: str) -> bool:
    return item_id in (
        CONSUMABLE_CHAMPION_DUPLICATOR,
        "DA_Consumable_ChampionDuplicator",
        "TFT_Consumable_ChampionDuplicator",
    )


def is_lesser_duplicator_item(item_id: str) -> bool:
    return item_id in (
        CONSUMABLE_LESSER_CHAMPION_DUPLICATOR,
        "DA_Consumable_LesserChampionDuplicator",
        "TFT_Consumable_LesserChampionDuplicator",
    )


def is_tiny_duplicator_item(item_id: str) -> bool:
    return item_id == "TFT_Consumable_ChampionDuplicator_I"


def is_golden_remover_item(item_id: str) -> bool:
    return item_id == "DA_Consumable_GoldenItemRemover"


def is_remover_item(item_id: str) -> bool:
    return item_id in (
        CONSUMABLE_MAGNETIC_REMOVER,
        "DA_Consumable_ItemRemover",
        "DA_Consumable_GoldenItemRemover",
        "TFT_Consumable_ItemRemover",
    )


def is_reforger_item(item_id: str) -> bool:
    return item_id in (
        CONSUMABLE_REFORGER,
        "DA_Reforger",
        "TFT_Consumable_ItemReforger",
    )


def is_thiefs_gloves_item(item_id: str) -> bool:
    return item_id in (
        THIEFS_GLOVES_ID,
        "DA_ThiefsGloves",
        "DA_ThiefsGlovesRadiant",
        "TFT_Item_ThiefsGlovesRadiant",
    )

_FNV1A_64_OFFSET_BASIS: int = 0xCBF29CE484222325
_FNV1A_64_PRIME: int = 0x100000001B3
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF

# Precomputed static token_type / 10.0 header for each of the 75 tokens
_TOKEN_TYPE_F0: tuple[float, ...] = (
    (0.0,)  # 0: Global
    + (0.1,) * TOKEN_BOARD_COUNT  # 1..13: Self Board
    + (0.2,) * TOKEN_BENCH_COUNT  # 13..22: Self Bench
    + (0.3,) * TOKEN_SHOP_COUNT  # 22..27: Shop
    + (0.4,) * TOKEN_MODAL_COUNT  # 27..31: Modal
    + (0.5,) * TOKEN_ITEM_COUNT  # 31..46: Item Inv
    + (0.6,) * TOKEN_OPP_COUNT  # 46..53: Opponent Scout
    + (0.7,)  # 53: Shared Pool Beliefs
    + (0.8,) * TOKEN_ORB_COUNT  # 54..62: Loot Orbs
    + (0.9,) * TOKEN_AUGMENT_COUNT  # 62..65: Own Augments
    + (1.0,) * TOKEN_TRAIT_COUNT  # 65..75: Active Traits
)
assert len(_TOKEN_TYPE_F0) == NUM_TOKENS


def fnv1a_64_hex(text: str) -> str:
    """Compute canonical 64-bit FNV-1a hash of UTF-8 `text` formatted as 16 lowercase hex chars."""
    h = _FNV1A_64_OFFSET_BASIS
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * _FNV1A_64_PRIME) & _U64_MASK
    return f"{h:016x}"


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _star_copies(star: int) -> int:
    if star <= 1:
        return 1
    if star == 2:
        return 3
    return 9


@dataclass(frozen=True, slots=True)
class _ChampionMeta:
    code: int
    cost: int
    role_code: int
    is_tank: bool
    trait_codes: tuple[int, ...]
    traits_set: frozenset[str]
    hp: tuple[float, float, float]
    ad: tuple[float, float, float]
    base_ap: float
    armor: float
    mr: float
    attack_speed: float
    range_hex: float
    start_mana: float
    max_mana: float
    crit_rate: float


@dataclass(frozen=True, slots=True)
class _ItemMeta:
    code: int
    category: str
    cat_code: int
    is_consumable: bool
    is_component: bool
    is_unique: bool
    grants_trait: str | None


@dataclass(frozen=True, slots=True)
class _TraitMeta:
    code: int
    breakpoints: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _AugmentMeta:
    code: int
    tier_code: int
    kind_code: int


class PlayerViewTensorEncoder:
    """Locked G2 Contract v1 encoder mapping `PlayerViewObservation` -> `[75, 32]` f32 & `[2040]` u8 mask."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

        manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.set_id: str = str(manifest.get("set_id", "S19"))
        self.patch: str = str(manifest.get("patch", "19.1b"))

        raw_champs: list[dict[str, Any]] = json.loads(
            (self.data_dir / "champions.json").read_text(encoding="utf-8")
        )
        raw_items: list[dict[str, Any]] = json.loads(
            (self.data_dir / "items.json").read_text(encoding="utf-8")
        )
        raw_ta: dict[str, Any] = json.loads(
            (self.data_dir / "traits_and_augments.json").read_text(encoding="utf-8")
        )
        raw_macro: dict[str, Any] = json.loads(
            (self.data_dir / "macro_rules.json").read_text(encoding="utf-8")
        )

        # 1. Canonical sorted vocabularies (1-indexed codes matching S19Registry & Rust macro-env)
        sorted_champs = sorted(raw_champs, key=lambda x: str(x["id"]))
        self.champions: tuple[str, ...] = tuple(str(ch["id"]) for ch in sorted_champs)

        raw_item_by_id: dict[str, dict[str, Any]] = {str(it["id"]): it for it in raw_items}
        all_item_ids = set(raw_item_by_id.keys())
        all_item_ids.update(BUILTIN_CONSUMABLE_IDS)
        self.items: tuple[str, ...] = tuple(sorted(all_item_ids))

        sorted_traits = sorted(raw_ta.get("traits", []), key=lambda x: str(x["id"]))
        self.traits: tuple[str, ...] = tuple(str(tr["id"]) for tr in sorted_traits)

        sorted_augments = sorted(raw_ta.get("augments", []), key=lambda x: str(x["id"]))
        self.augments: tuple[str, ...] = tuple(str(ag["id"]) for ag in sorted_augments)

        self.champ_to_code: dict[str, int] = {
            cid: idx for idx, cid in enumerate(self.champions, start=1)
        }
        self.item_to_code: dict[str, int] = {
            iid: idx for idx, iid in enumerate(self.items, start=1)
        }
        self.trait_to_code: dict[str, int] = {
            tid: idx for idx, tid in enumerate(self.traits, start=1)
        }
        self.augment_to_code: dict[str, int] = {
            aid: idx for idx, aid in enumerate(self.augments, start=1)
        }

        self._n_c: float = float(max(1, len(self.champions)))
        self._n_i: float = float(max(1, len(self.items)))
        self._n_t: float = float(max(1, len(self.traits)))
        self._n_a: float = float(max(1, len(self.augments)))

        # 2. Canonical FNV-1a vocab hash (locked G2 v1 string)
        self.vocab_hash_payload: str = (
            f"v1|{self.set_id}|{self.patch}"
            f"|C:{','.join(self.champions)}"
            f"|I:{','.join(self.items)}"
            f"|T:{','.join(self.traits)}"
            f"|A:{','.join(self.augments)}"
            f"|OBS:{NUM_TOKENS}x{TOKEN_DIM}"
            f"|MASK:{ACTION_MASK_LEN}"
        )
        self.vocab_hash: str = fnv1a_64_hex(self.vocab_hash_payload)

        # 3. Pre-index champion, item, trait, augment, recipe, and pool metadata for hot-path speed
        self._trait_meta: dict[str, _TraitMeta] = {}
        for idx, tr in enumerate(sorted_traits, start=1):
            tid = str(tr["id"])
            bps = tuple(sorted(int(bp["min_units"]) for bp in tr.get("breakpoints", [])))
            self._trait_meta[tid] = _TraitMeta(code=idx, breakpoints=bps)

        self._augment_meta: dict[str, _AugmentMeta] = {}
        for idx, ag in enumerate(sorted_augments, start=1):
            aid = str(ag["id"])
            self._augment_meta[aid] = _AugmentMeta(
                code=idx,
                tier_code=AUGMENT_TIER_TO_CODE.get(str(ag.get("tier", "")), 0),
                kind_code=AUGMENT_KIND_TO_CODE.get(str(ag.get("kind", "")), 0),
            )

        self._champ_meta: dict[str, _ChampionMeta] = {}
        champs_per_cost = [0, 0, 0, 0, 0]
        for idx, ch in enumerate(sorted_champs, start=1):
            cid = str(ch["id"])
            cost = int(ch.get("cost", 1))
            if 1 <= cost <= 5:
                champs_per_cost[cost - 1] += 1
            role_str = str(ch.get("role", "Fighter"))
            role_code = ROLE_TO_CODE.get(role_str, 0)
            raw_champ_traits = [str(t) for t in ch.get("traits", [])]
            t_codes = tuple(self.trait_to_code.get(t, 0) for t in raw_champ_traits[:3])
            stats = ch.get("stats", {})
            hp_arr = stats.get("hp", [0.0, 0.0, 0.0])
            ad_arr = stats.get("ad", [0.0, 0.0, 0.0])
            hp_t = (
                float(hp_arr[0]) if len(hp_arr) > 0 else 0.0,
                float(hp_arr[1]) if len(hp_arr) > 1 else float(hp_arr[0] if hp_arr else 0.0),
                float(hp_arr[2]) if len(hp_arr) > 2 else float(hp_arr[-1] if hp_arr else 0.0),
            )
            ad_t = (
                float(ad_arr[0]) if len(ad_arr) > 0 else 0.0,
                float(ad_arr[1]) if len(ad_arr) > 1 else float(ad_arr[0] if ad_arr else 0.0),
                float(ad_arr[2]) if len(ad_arr) > 2 else float(ad_arr[-1] if ad_arr else 0.0),
            )
            self._champ_meta[cid] = _ChampionMeta(
                code=idx,
                cost=cost,
                role_code=role_code,
                is_tank=(role_str == "Tank"),
                trait_codes=t_codes,
                traits_set=frozenset(raw_champ_traits),
                hp=hp_t,
                ad=ad_t,
                base_ap=float(stats.get("base_ap", 100.0)),
                armor=float(stats.get("armor", 0.0)),
                mr=float(stats.get("mr", 0.0)),
                attack_speed=float(stats.get("attack_speed", 0.0)),
                range_hex=float(stats.get("range_hex", 1.0)),
                start_mana=float(stats.get("start_mana", 0.0)),
                max_mana=float(stats.get("max_mana", 0.0)),
                crit_rate=float(stats.get("crit_rate", 0.25)),
            )

        self._item_meta: dict[str, _ItemMeta] = {}
        self._recipes: dict[tuple[str, str], str] = {}
        builtin_consumable_set = set(BUILTIN_CONSUMABLE_IDS)
        for idx, iid in enumerate(self.items, start=1):
            raw = raw_item_by_id.get(iid)
            if raw is not None:
                cat = str(raw.get("category", "Component"))
                is_cons = (cat == "Consumable") or (iid in builtin_consumable_set)
                if is_cons:
                    cat = "Consumable"
                is_comp = cat == "Component"
                is_uniq = bool(raw.get("unique", False))
                grants_trait = str(raw["grants_trait"]) if raw.get("grants_trait") else None
                rec = raw.get("recipe")
                if rec and len(rec) == 2:
                    a, b = str(rec[0]), str(rec[1])
                    pair = (a, b) if a <= b else (b, a)
                    self._recipes[pair] = iid
            else:
                cat = "Consumable"
                is_cons = True
                is_comp = False
                is_uniq = False
                grants_trait = None
            self._item_meta[iid] = _ItemMeta(
                code=idx,
                category=cat,
                cat_code=ITEM_CATEGORY_TO_CODE.get(cat, 0),
                is_consumable=is_cons,
                is_component=is_comp,
                is_unique=is_uniq,
                grants_trait=grants_trait,
            )

        pool_sizes_raw = raw_macro.get("pool_sizes", [30, 25, 18, 10, 9])
        self._pool_sizes: tuple[int, ...] = tuple(int(x) for x in pool_sizes_raw[:5])
        self._total_pool_by_cost: tuple[float, ...] = tuple(
            float(max(1, champs_per_cost[i] * self._pool_sizes[i])) for i in range(5)
        )
        raw_odds: dict[str, list[float]] = raw_macro.get("shop_odds", {})
        self._shop_odds: dict[int, tuple[float, ...]] = {
            int(lvl): tuple(float(p) for p in probs[:5])
            for lvl, probs in raw_odds.items()
        }

        # Precompute empty zeroed tensor template with static f[0] = token_type / 10.0 headers
        tpl = array("f", [0.0]) * OBS_FLAT_LEN
        for t_idx, f0 in enumerate(_TOKEN_TYPE_F0):
            tpl[t_idx * TOKEN_DIM] = f0
        self._blank_obs_template: array = tpl
        self._zero_mask_template: bytes = bytes(ACTION_MASK_LEN)

    # -----------------------------------------------------------------------
    # Contract Metadata
    # -----------------------------------------------------------------------

    def contract_metadata(self) -> dict[str, Any]:
        """Return the locked G2 Contract v1 metadata dictionary."""
        return {
            "contract_version": OBS_CONTRACT_VERSION,
            "set_id": self.set_id,
            "patch": self.patch,
            "vocab_hash": self.vocab_hash,
            "obs_shape": [NUM_TOKENS, TOKEN_DIM],
            "action_mask_len": ACTION_MASK_LEN,
            "num_action_types": NUM_ACTION_TYPES,
            "champion_count": len(self.champions),
            "item_count": len(self.items),
            "trait_count": len(self.traits),
            "augment_count": len(self.augments),
            "champions": list(self.champions),
            "items": list(self.items),
            "traits": list(self.traits),
            "augments": list(self.augments),
        }

    # -----------------------------------------------------------------------
    # [75, 32] Player-View Observation Tensor Encoding
    # -----------------------------------------------------------------------

    def encode_observation(
        self,
        obs: PlayerViewObservation,
        self_seat: int = 0,
    ) -> array:
        """Encode `obs` into a new `array('f')` of length `2400` (`[75, 32]` row-major)."""
        out = array("f", self._blank_obs_template)
        self._encode_observation_populated_template(obs, out, self_seat=self_seat)
        return out

    def encode_observation_into(
        self,
        obs: PlayerViewObservation,
        out_f32: MutableSequence[float] | memoryview,
        self_seat: int = 0,
    ) -> None:
        """Encode `obs` in-place into pre-allocated `out_f32` (length >= 2400)."""
        if len(out_f32) < OBS_FLAT_LEN:
            raise ValueError(
                f"out_f32 length {len(out_f32)} < required OBS_FLAT_LEN ({OBS_FLAT_LEN})"
            )
        if isinstance(out_f32, array) and out_f32.typecode == "f":
            out_f32[:OBS_FLAT_LEN] = self._blank_obs_template
        else:
            for i in range(OBS_FLAT_LEN):
                out_f32[i] = 0.0
            for t_idx, f0 in enumerate(_TOKEN_TYPE_F0):
                out_f32[t_idx * TOKEN_DIM] = f0
        self._encode_observation_populated_template(obs, out_f32, self_seat=self_seat)

    def _encode_observation_populated_template(
        self,
        obs: PlayerViewObservation,
        out: MutableSequence[float] | memoryview,
        self_seat: int = 0,
    ) -> None:
        n_c = self._n_c
        n_i = self._n_i
        n_t = self._n_t
        n_a = self._n_a
        champ_meta_map = self._champ_meta
        item_meta_map = self._item_meta
        trait_meta_map = self._trait_meta
        aug_meta_map = self._augment_meta

        # Partition self board units (exclude enemy units if called on a combat frame)
        self_board = [u for u in obs.board if u.team != "Red" and u.row >= 0]
        self_bench = list(obs.bench)
        avail_modals = [
            m for m in obs.modal_choices if m.available and 0 <= m.index < MODAL_SLOTS
        ]

        opp_by_seat: dict[int, OpponentScoutView] = {
            o.seat_idx: o for o in obs.opponents if o.seat_idx != self_seat
        }
        cand_mask = int(obs.candidate_opponents_mask)

        alive_opp_count = 0
        cand_opp_count = 0
        for k in range(TOKEN_OPP_COUNT):
            seat = (self_seat + 1 + k) % NUM_SEATS
            opp = opp_by_seat.get(seat)
            if opp is not None and opp.alive:
                alive_opp_count += 1
                if opp.is_candidate_opponent or ((cand_mask >> seat) & 1) != 0:
                    cand_opp_count += 1

        # -------------------------------------------------------------------
        # Token 0: Global (f[0] = 0.0, f[1] = 1.0)
        # -------------------------------------------------------------------
        out[0] = 0.0
        out[1] = 1.0
        out[2] = float(PHASE_TO_CODE.get(obs.phase, 0)) / 3.0
        out[3] = float(obs.stage) / 8.0
        out[4] = float(obs.round_num) / 7.0
        out[5] = _clamp(float(obs.prep_remaining_sec), 0.0, 30.0) / 30.0
        gold_nonneg = max(0, int(obs.gold))
        out[6] = float(min(gold_nonneg, 100)) / 100.0
        out[7] = float(min(gold_nonneg // 10, 10)) / 10.0
        out[8] = float(obs.level) / 10.0
        out[9] = float(min(max(0, int(obs.xp_to_next)), 100)) / 100.0
        out[10] = _clamp(float(obs.streak), -10.0, 10.0) / 10.0
        out[11] = _clamp(float(obs.hp), 0.0, 100.0) / 100.0
        out[12] = float(min(max(0, int(obs.free_rerolls)), 10)) / 10.0
        out[13] = 1.0 if obs.shop_locked else 0.0
        out[14] = float(min(len(self_board), TOKEN_BOARD_COUNT)) / 12.0
        out[15] = float(min(len(self_bench), BENCH_SLOTS)) / 9.0
        out[16] = float(min(len(obs.items), ITEM_SLOTS)) / 15.0
        out[17] = float(min(len(avail_modals), MODAL_SLOTS)) / 4.0
        out[18] = float(min(len(obs.loot_orbs), MAX_LOOT_ORBS)) / 8.0
        out[19] = float(alive_opp_count) / 7.0
        out[20] = float(cand_opp_count) / 7.0
        out[21] = float(min(len(obs.augments), TOKEN_AUGMENT_COUNT)) / 3.0
        out[22] = 1.0 if len(self_board) < obs.level else 0.0

        # Track owned 1-star equivalents and strictly public visible pool counts
        owned_1star_equiv: dict[str, int] = {}
        visible_copies_by_cost = [0, 0, 0, 0, 0]

        def _write_unit_token(
            base: int,
            u: BoardUnitView,
            is_bench: bool,
            local_row: int,
            col: int,
            global_tile_id: int,
        ) -> None:
            cm = champ_meta_map.get(u.champion_id)
            out[base + 1] = 1.0
            if cm is not None:
                out[base + 2] = float(cm.code) / n_c
                out[base + 3] = float(cm.cost) / 5.0
            out[base + 4] = float(u.star) / 3.0
            if is_bench:
                out[base + 5] = -1.0
                out[base + 6] = float(col) / 8.0
                out[base + 7] = -1.0
            else:
                out[base + 5] = float(local_row) / 3.0
                out[base + 6] = float(col) / 6.0
                out[base + 7] = float(global_tile_id - BLUE_TILE_OFFSET) / 27.0

            u_items = u.items
            n_u_items = len(u_items)
            if n_u_items > 0:
                im0 = item_meta_map.get(u_items[0])
                if im0 is not None:
                    out[base + 8] = float(im0.code) / n_i
            if n_u_items > 1:
                im1 = item_meta_map.get(u_items[1])
                if im1 is not None:
                    out[base + 9] = float(im1.code) / n_i
            if n_u_items > 2:
                im2 = item_meta_map.get(u_items[2])
                if im2 is not None:
                    out[base + 10] = float(im2.code) / n_i
            out[base + 11] = float(min(n_u_items, 3)) / 3.0
            out[base + 12] = float(min(max(0, int(u.permanent_stacks)), 100)) / 100.0

            if cm is not None:
                out[base + 13] = float(cm.role_code) / 6.0
                tc = cm.trait_codes
                if len(tc) > 0:
                    out[base + 14] = float(tc[0]) / n_t
                if len(tc) > 1:
                    out[base + 15] = float(tc[1]) / n_t
                if len(tc) > 2:
                    out[base + 16] = float(tc[2]) / n_t
                s_idx = 0 if u.star <= 1 else (1 if u.star == 2 else 2)
                out[base + 17] = cm.hp[s_idx] / 4000.0
                out[base + 18] = cm.ad[s_idx] / 250.0
                out[base + 19] = cm.base_ap / 100.0
                out[base + 20] = cm.armor / 100.0
                out[base + 21] = cm.mr / 100.0
                out[base + 22] = cm.attack_speed / 2.0
                out[base + 23] = cm.range_hex / 6.0
                out[base + 24] = cm.start_mana / 150.0
                out[base + 25] = cm.max_mana / 150.0
                out[base + 26] = cm.crit_rate

            out[base + 27] = 1.0 if u.is_summon else 0.0
            out[base + 28] = _clamp(float(u.hp_ratio), 0.0, 1.0)
            out[base + 29] = _clamp(float(u.mana_ratio), 0.0, 1.0)

        # -------------------------------------------------------------------
        # Tokens 1..13: Self Board (f[0] = 0.1, sorted by (tile_id asc, champion_id asc))
        # -------------------------------------------------------------------
        board_entries: list[tuple[int, str, int, int, BoardUnitView]] = []
        for u in self_board:
            local_row = (u.row - BLUE_ROW_OFFSET) if u.row >= BLUE_ROW_OFFSET else u.row
            global_tile_id = (local_row + BLUE_ROW_OFFSET) * BOARD_COLS + u.col
            board_entries.append((global_tile_id, u.champion_id, local_row, u.col, u))
            if not u.is_summon:
                copies = _star_copies(u.star)
                owned_1star_equiv[u.champion_id] = owned_1star_equiv.get(u.champion_id, 0) + copies
                cm = champ_meta_map.get(u.champion_id)
                if cm is not None and 1 <= cm.cost <= 5:
                    visible_copies_by_cost[cm.cost - 1] += copies

        board_entries.sort(key=lambda item: (item[0], item[1]))
        for idx, (global_tile_id, _cid, local_row, col, u) in enumerate(
            board_entries[:TOKEN_BOARD_COUNT]
        ):
            _write_unit_token(
                (TOKEN_BOARD_START + idx) * TOKEN_DIM,
                u,
                is_bench=False,
                local_row=local_row,
                col=col,
                global_tile_id=global_tile_id,
            )

        # -------------------------------------------------------------------
        # Tokens 13..22: Self Bench (f[0] = 0.2, direct slot 0..9)
        # -------------------------------------------------------------------
        for u in self_bench:
            bslot = u.col
            if not u.is_summon:
                copies = _star_copies(u.star)
                owned_1star_equiv[u.champion_id] = owned_1star_equiv.get(u.champion_id, 0) + copies
                cm = champ_meta_map.get(u.champion_id)
                if cm is not None and 1 <= cm.cost <= 5:
                    visible_copies_by_cost[cm.cost - 1] += copies
            if 0 <= bslot < TOKEN_BENCH_COUNT:
                _write_unit_token(
                    (TOKEN_BENCH_START + bslot) * TOKEN_DIM,
                    u,
                    is_bench=True,
                    local_row=-1,
                    col=bslot,
                    global_tile_id=-1,
                )

        # -------------------------------------------------------------------
        # Tokens 22..27: Shop (f[0] = 0.3, direct slot 0..5)
        # -------------------------------------------------------------------
        for sv in obs.shop:
            if not (0 <= sv.slot < TOKEN_SHOP_COUNT):
                continue
            if sv.purchased or not sv.champion_id:
                continue
            base = (TOKEN_SHOP_START + sv.slot) * TOKEN_DIM
            cm = champ_meta_map.get(sv.champion_id)
            cost = sv.cost if sv.cost > 0 else (cm.cost if cm is not None else 1)
            out[base + 1] = 1.0
            out[base + 2] = float(sv.slot) / 4.0
            if cm is not None:
                out[base + 3] = float(cm.code) / n_c
                if 1 <= cm.cost <= 5:
                    visible_copies_by_cost[cm.cost - 1] += 1
            out[base + 4] = float(cost) / 5.0
            out[base + 5] = 1.0 if obs.gold >= cost else 0.0
            out[base + 6] = float(min(owned_1star_equiv.get(sv.champion_id, 0), 9)) / 9.0
            if cm is not None:
                out[base + 7] = float(cm.role_code) / 6.0
                tc = cm.trait_codes
                if len(tc) > 0:
                    out[base + 8] = float(tc[0]) / n_t
                if len(tc) > 1:
                    out[base + 9] = float(tc[1]) / n_t
                if len(tc) > 2:
                    out[base + 10] = float(tc[2]) / n_t
                out[base + 11] = cm.hp[0] / 4000.0
                out[base + 12] = cm.ad[0] / 250.0
                out[base + 13] = cm.armor / 100.0
                out[base + 14] = cm.mr / 100.0
                out[base + 15] = cm.attack_speed / 2.0
                out[base + 16] = cm.range_hex / 6.0
                out[base + 17] = cm.max_mana / 150.0

        # -------------------------------------------------------------------
        # Tokens 27..31: Modal (f[0] = 0.4, direct slot 0..4)
        # -------------------------------------------------------------------
        for mc in avail_modals:
            if not (0 <= mc.index < TOKEN_MODAL_COUNT):
                continue
            base = (TOKEN_MODAL_START + mc.index) * TOKEN_DIM
            out[base + 1] = 1.0
            out[base + 2] = float(mc.index) / 3.0
            out[base + 3] = float(MODAL_KIND_TO_CODE.get(mc.kind, 4)) / 4.0
            if mc.kind == "augment":
                am = aug_meta_map.get(mc.choice_id)
                if am is not None:
                    out[base + 4] = float(am.code) / n_a
                    out[base + 5] = float(am.tier_code) / 3.0
                    out[base + 6] = float(am.kind_code) / 4.0
            elif mc.kind == "anvil":
                im = item_meta_map.get(mc.choice_id)
                if im is not None:
                    out[base + 4] = float(im.code) / n_i

        # -------------------------------------------------------------------
        # Tokens 31..46: Item Inventory (f[0] = 0.5, direct slot 0..15)
        # -------------------------------------------------------------------
        for it in obs.items:
            if not (0 <= it.slot < TOKEN_ITEM_COUNT) or not it.item_id:
                continue
            base = (TOKEN_ITEM_START + it.slot) * TOKEN_DIM
            im = item_meta_map.get(it.item_id)
            out[base + 1] = 1.0
            out[base + 2] = float(it.slot) / 14.0
            if im is not None:
                out[base + 3] = float(im.code) / n_i
                out[base + 4] = float(im.cat_code) / 7.0
                out[base + 5] = 1.0 if (it.is_consumable or im.is_consumable) else 0.0
                out[base + 6] = 1.0 if im.is_component else 0.0
                out[base + 7] = 1.0 if im.is_unique else 0.0
            else:
                out[base + 5] = 1.0 if it.is_consumable else 0.0

        # -------------------------------------------------------------------
        # Tokens 46..53: Opponent Scout (f[0] = 0.6, k=0..7 -> seat (self+1+k)%8)
        # -------------------------------------------------------------------
        for k in range(TOKEN_OPP_COUNT):
            seat = (self_seat + 1 + k) % NUM_SEATS
            opp = opp_by_seat.get(seat)
            if opp is None:
                continue
            base = (TOKEN_OPP_START + k) * TOKEN_DIM
            is_cand = bool(
                opp.alive and (opp.is_candidate_opponent or ((cand_mask >> seat) & 1) != 0)
            )
            out[base + 1] = 1.0
            out[base + 2] = float(k) / 6.0
            out[base + 3] = 1.0 if opp.alive else 0.0
            out[base + 4] = _clamp(float(opp.hp), 0.0, 100.0) / 100.0
            out[base + 5] = float(opp.level) / 10.0
            out[base + 6] = _clamp(float(opp.gold_tier), 0.0, 10.0) / 10.0
            out[base + 7] = 1.0 if is_cand else 0.0

            opp_units = opp.units
            out[base + 8] = float(min(len(opp_units), 12)) / 12.0
            sum_stars = 0
            sum_items = 0
            best_carry_key: tuple[int, int, int, int, int, int] | None = None
            best_carry_vals: tuple[float, float, float, float] | None = None
            best_tank_key: tuple[int, int, int, int, int, int] | None = None
            best_tank_vals: tuple[float, float, float, float] | None = None

            for u in opp_units:
                sum_stars += u.star
                n_it = len(u.items)
                sum_items += n_it
                cm = champ_meta_map.get(u.champion_id)
                c_code = cm.code if cm is not None else 0
                c_cost = cm.cost if cm is not None else 1
                is_tank = 1 if (cm is not None and cm.is_tank) else 0
                if opp.alive and not u.is_summon and cm is not None and 1 <= cm.cost <= 5:
                    visible_copies_by_cost[cm.cost - 1] += _star_copies(u.star)

                if u.row < 0 or cm is None:
                    continue
                local_row = u.row % 4
                u_col = max(0, min(6, u.col))
                carry_key = (n_it, c_cost, u.star, c_code, -local_row, -u_col)
                if best_carry_key is None or carry_key > best_carry_key:
                    best_carry_key = carry_key
                    best_carry_vals = (
                        float(c_code) / n_c,
                        float(u.star) / 3.0,
                        float(local_row) / 3.0,
                        float(u_col) / 6.0,
                    )
                tank_key = (is_tank, u.star, c_cost, c_code, -local_row, -u_col)
                if best_tank_key is None or tank_key > best_tank_key:
                    best_tank_key = tank_key
                    best_tank_vals = (
                        float(c_code) / n_c,
                        float(u.star) / 3.0,
                        float(local_row) / 3.0,
                        float(u_col) / 6.0,
                    )

            out[base + 9] = float(min(sum_stars, 36)) / 36.0
            out[base + 10] = float(min(sum_items, 24)) / 24.0

            for a_idx, aid in enumerate(opp.augments[:3]):
                am = aug_meta_map.get(aid)
                if am is not None:
                    out[base + 11 + a_idx] = float(am.code) / n_a

            opp_traits_scored: list[tuple[int, int]] = []
            for tid, cnt in opp.active_traits.items():
                if cnt > 0:
                    tm = trait_meta_map.get(tid)
                    if tm is not None:
                        opp_traits_scored.append((int(cnt), tm.code))
            opp_traits_scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for t_idx, (cnt, t_code) in enumerate(opp_traits_scored[:3]):
                out[base + 14 + t_idx] = float(t_code) / n_t
                out[base + 17 + t_idx] = float(min(cnt, 10)) / 10.0

            if best_carry_vals is not None:
                out[base + 20] = best_carry_vals[0]
                out[base + 21] = best_carry_vals[1]
                out[base + 22] = best_carry_vals[2]
                out[base + 23] = best_carry_vals[3]
            if best_tank_vals is not None:
                out[base + 24] = best_tank_vals[0]
                out[base + 25] = best_tank_vals[1]
                out[base + 26] = best_tank_vals[2]
                out[base + 27] = best_tank_vals[3]

        # -------------------------------------------------------------------
        # Token 53: Shared Pool Beliefs (f[0] = 0.7, f[1] = 1.0, strictly public cards)
        # -------------------------------------------------------------------
        pool_base = TOKEN_POOL_BELIEF * TOKEN_DIM
        out[pool_base + 1] = 1.0
        for c_idx in range(5):
            vis_ratio = _clamp(
                float(visible_copies_by_cost[c_idx]) / self._total_pool_by_cost[c_idx],
                0.0,
                1.0,
            )
            out[pool_base + 2 + c_idx] = _clamp(1.0 - vis_ratio, 0.0, 1.0)
            out[pool_base + 7 + c_idx] = vis_ratio
        lvl_key = max(1, min(10, int(obs.level)))
        odds = self._shop_odds.get(lvl_key, (1.0, 0.0, 0.0, 0.0, 0.0))
        for c_idx in range(5):
            out[pool_base + 12 + c_idx] = float(odds[c_idx])

        # -------------------------------------------------------------------
        # Tokens 54..62: Loot Orbs (f[0] = 0.8, sorted by orb_idx asc)
        # -------------------------------------------------------------------
        sorted_orbs = sorted(obs.loot_orbs, key=lambda o: o.orb_idx)
        for idx, orb in enumerate(sorted_orbs[:TOKEN_ORB_COUNT]):
            base = (TOKEN_ORB_START + idx) * TOKEN_DIM
            out[base + 1] = 1.0
            out[base + 2] = float(ORB_TIER_TO_CODE.get(orb.tier, 1)) / 4.0
            out[base + 3] = _clamp(float(orb.x) / float(SCREEN_WIDTH), 0.0, 1.0)
            out[base + 4] = _clamp(float(orb.y) / float(SCREEN_HEIGHT), 0.0, 1.0)

        # -------------------------------------------------------------------
        # Tokens 62..65: Own Augments (f[0] = 0.9, acquisition order)
        # -------------------------------------------------------------------
        for idx, aid in enumerate(obs.augments[:TOKEN_AUGMENT_COUNT]):
            base = (TOKEN_AUGMENT_START + idx) * TOKEN_DIM
            am = aug_meta_map.get(aid)
            out[base + 1] = 1.0
            if am is not None:
                out[base + 2] = float(am.code) / n_a
                out[base + 3] = float(am.tier_code) / 3.0
                out[base + 4] = float(am.kind_code) / 4.0

        # -------------------------------------------------------------------
        # Tokens 65..75: Active Traits (f[0] = 1.0, sorted (active_tier desc, count desc, code asc))
        # -------------------------------------------------------------------
        trait_rows: list[tuple[int, int, int, int]] = []
        for tid, raw_cnt in obs.active_traits.items():
            cnt = int(raw_cnt)
            if cnt <= 0:
                continue
            tm = trait_meta_map.get(tid)
            if tm is None:
                continue
            active_tier = 0
            next_deficit = 0
            for bp in tm.breakpoints:
                if cnt >= bp:
                    active_tier += 1
                else:
                    next_deficit = bp - cnt
                    break
            trait_rows.append((active_tier, cnt, tm.code, next_deficit))

        trait_rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
        for idx, (active_tier, cnt, t_code, next_deficit) in enumerate(
            trait_rows[:TOKEN_TRAIT_COUNT]
        ):
            base = (TOKEN_TRAIT_START + idx) * TOKEN_DIM
            out[base + 1] = 1.0
            out[base + 2] = float(t_code) / n_t
            out[base + 3] = float(min(cnt, 12)) / 12.0
            out[base + 4] = float(min(active_tier, 5)) / 5.0
            out[base + 5] = float(min(next_deficit, 10)) / 10.0

    # -----------------------------------------------------------------------
    # [2040] Hierarchical Legal Action Mask
    # -----------------------------------------------------------------------

    def _unit_has_trait(self, unit: BoardUnitView, trait_id: str) -> bool:
        cm = self._champ_meta.get(unit.champion_id)
        if cm is not None and trait_id in cm.traits_set:
            return True
        for existing in unit.items:
            ex_meta = self._item_meta.get(existing)
            if ex_meta is not None and ex_meta.grants_trait == trait_id:
                return True
        return False

    def _can_apply_item_to_unit(
        self,
        item_id: str,
        unit: BoardUnitView,
        has_free_bench: bool,
        owned_star1_counts: dict[str, int],
        inventory_item_count: int,
    ) -> bool:
        """Exact legality check matching Rust `tft-macro-env` for `ApplyItemOrConsumable`."""
        if unit.is_summon:
            return False
        im = self._item_meta.get(item_id)
        if im is None:
            return False

        # 1. Built-in & live consumables (exact lock-step parity with Rust `public_view.rs`)
        if is_full_duplicator_item(item_id):
            return has_free_bench or owned_star1_counts.get(unit.champion_id, 0) >= 2
        if is_lesser_duplicator_item(item_id):
            cm = self._champ_meta.get(unit.champion_id)
            if cm is None or cm.cost > 3:
                return False
            return has_free_bench or owned_star1_counts.get(unit.champion_id, 0) >= 2
        if is_tiny_duplicator_item(item_id):
            cm = self._champ_meta.get(unit.champion_id)
            if cm is None or cm.cost > 1:
                return False
            return has_free_bench or owned_star1_counts.get(unit.champion_id, 0) >= 2
        if is_remover_item(item_id) or is_reforger_item(item_id):
            return (
                len(unit.items) > 0
                and (ITEM_SLOTS - inventory_item_count + 1) >= len(unit.items)
            )
        if im.is_consumable:
            return False

        # 2. Thief's Gloves blocks all other non-consumable items on the holder
        if any(is_thiefs_gloves_item(iid) for iid in unit.items):
            return False

        # 3. Direct Thief's Gloves requires 0 equipped items
        if is_thiefs_gloves_item(item_id):
            return len(unit.items) == 0

        # 4. Component: combines with first existing component on unit if present
        if im.is_component:
            for existing in unit.items:
                ex_meta = self._item_meta.get(existing)
                if ex_meta is not None and ex_meta.is_component:
                    pair = (existing, item_id) if existing <= item_id else (item_id, existing)
                    crafted = self._recipes.get(pair)
                    if crafted is None:
                        return False
                    if is_thiefs_gloves_item(crafted) and len(unit.items) != 1:
                        return False
                    crafted_meta = self._item_meta.get(crafted)
                    if crafted_meta is not None:
                        if crafted_meta.is_unique and crafted in unit.items:
                            return False
                        if (
                            crafted_meta.grants_trait is not None
                            and self._unit_has_trait(unit, crafted_meta.grants_trait)
                        ):
                            return False
                    return True
            # No existing component on unit -> equip loose component if < 3 items
            if len(unit.items) >= 3:
                return False
            if im.is_unique and item_id in unit.items:
                return False
            return True

        # 5. Completed / Emblem / Radiant / Artifact / Support
        if len(unit.items) >= 3:
            return False
        if im.is_unique and item_id in unit.items:
            return False
        if im.grants_trait is not None and self._unit_has_trait(unit, im.grants_trait):
            return False
        return True

    def compute_legal_action_mask(self, obs: PlayerViewObservation) -> bytearray:
        """Compute the exact `[2040]` `0`/`1` legal action mask for `obs`."""
        mask = bytearray(ACTION_MASK_LEN)
        self.compute_legal_action_mask_into(obs, mask)
        return mask

    def compute_legal_action_mask_into(
        self,
        obs: PlayerViewObservation,
        out_u8: bytearray | memoryview,
    ) -> None:
        """Compute the exact `[2040]` `0`/`1` legal action mask in-place into `out_u8`."""
        if len(out_u8) < ACTION_MASK_LEN:
            raise ValueError(
                f"out_u8 length {len(out_u8)} < required ACTION_MASK_LEN ({ACTION_MASK_LEN})"
            )
        out_u8[:ACTION_MASK_LEN] = self._zero_mask_template

        if obs.phase == "gameover":
            return
        if obs.phase != "prep":
            # combat / carousel: ONLY EndPrepPhase(9) = 1
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] = 1
            return

        # 1. Modal exclusivity: when any available modal choice exists, ONLY PickModalChoice is legal
        avail_modals = [
            mc for mc in obs.modal_choices if mc.available and 0 <= mc.index < MODAL_SLOTS
        ]
        if avail_modals:
            for mc in avail_modals:
                out_u8[MASK_PICK_MODAL_OFFSET + mc.index] = 1
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE] = 1
            return

        # 2. Index occupied unit slots (0..28 Blue board local tiles, 28..37 bench slots)
        slot_units: list[BoardUnitView | None] = [None] * UNIT_SLOTS
        board_count = 0
        bench_count = 0
        owned_star1_counts: dict[str, int] = {}
        fon_count = 0

        for u in obs.board:
            if u.team == "Red" or u.row < 0:
                continue
            local_row = (u.row - BLUE_ROW_OFFSET) if u.row >= BLUE_ROW_OFFSET else u.row
            local_idx = local_row * BOARD_COLS + u.col
            if 0 <= local_idx < BLUE_BOARD_SLOTS:
                slot_units[local_idx] = u
                board_count += 1
                if not u.is_summon and u.star == 1:
                    owned_star1_counts[u.champion_id] = owned_star1_counts.get(u.champion_id, 0) + 1
                for iid in u.items:
                    if iid == FORCE_OF_NATURE_ID:
                        fon_count += 1

        for u in obs.bench:
            bslot = u.col
            if 0 <= bslot < BENCH_SLOTS:
                slot_units[BLUE_BOARD_SLOTS + bslot] = u
                bench_count += 1
                if not u.is_summon and u.star == 1:
                    owned_star1_counts[u.champion_id] = owned_star1_counts.get(u.champion_id, 0) + 1
                for iid in u.items:
                    if iid == FORCE_OF_NATURE_ID:
                        fon_count += 1

        inventory_item_count = 0
        for it in obs.items:
            if 0 <= it.slot < ITEM_SLOTS and it.item_id:
                inventory_item_count += 1
                if it.item_id == FORCE_OF_NATURE_ID:
                    fon_count += 1

        has_free_bench = bench_count < BENCH_SLOTS
        team_size_cap = min(obs.level + fon_count, 12)

        # 3. Action 0: BuyShop (0..5)
        any_buy = False
        for sv in obs.shop:
            if not (0 <= sv.slot < SHOP_SLOTS):
                continue
            if sv.purchased or not sv.champion_id:
                continue
            cm = self._champ_meta.get(sv.champion_id)
            cost = sv.cost if sv.cost > 0 else (cm.cost if cm is not None else 1)
            if obs.gold < cost:
                continue
            can_combine = owned_star1_counts.get(sv.champion_id, 0) >= 2
            if has_free_bench or can_combine:
                out_u8[MASK_BUY_SHOP_OFFSET + sv.slot] = 1
                any_buy = True
        if any_buy:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP] = 1

        # 4. Action 1: RefreshShop
        if obs.free_rerolls > 0 or obs.gold >= 2:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP] = 1

        # 5. Action 2: BuyXp
        if obs.level < 10 and obs.gold >= 4:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP] = 1

        # 6. Action 4: ToggleShopLock (always legal during open prep)
        out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK] = 1

        # 7. Action 5: SellSlot (0..37)
        any_sell = False
        for s_idx in range(UNIT_SLOTS):
            u = slot_units[s_idx]
            if u is not None and not u.is_summon:
                out_u8[MASK_SELL_SLOT_OFFSET + s_idx] = 1
                any_sell = True
        if any_sell:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] = 1

        # 8. Action 6: MoveOrSwapUnit (37 src x 37 dst)
        any_move = False
        can_deploy_to_empty_board = board_count < team_size_cap
        for src in range(UNIT_SLOTS):
            src_u = slot_units[src]
            if src_u is None or src_u.is_summon:
                continue
            src_is_bench = src >= BLUE_BOARD_SLOTS
            row_off = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
            src_has_dst = False
            for dst in range(UNIT_SLOTS):
                if dst == src:
                    continue
                dst_u = slot_units[dst]
                if dst_u is not None and dst_u.is_summon:
                    continue
                if src_is_bench and dst < BLUE_BOARD_SLOTS and dst_u is None:
                    if not can_deploy_to_empty_board:
                        continue
                out_u8[row_off + dst] = 1
                src_has_dst = True
            if src_has_dst:
                out_u8[MASK_MOVE_SRC_OFFSET + src] = 1
                any_move = True
        if any_move:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] = 1

        # 9. Action 7: ApplyItemOrConsumable (15 item_slot x 37 unit_slot)
        any_item = False
        for it in obs.items:
            if not (0 <= it.slot < ITEM_SLOTS) or not it.item_id:
                continue
            row_off = MASK_ITEM_DST_OFFSET + it.slot * UNIT_SLOTS
            slot_has_dst = False
            for dst in range(UNIT_SLOTS):
                dst_u = slot_units[dst]
                if dst_u is None:
                    continue
                if self._can_apply_item_to_unit(
                    it.item_id,
                    dst_u,
                    has_free_bench,
                    owned_star1_counts,
                    inventory_item_count,
                ):
                    out_u8[row_off + dst] = 1
                    slot_has_dst = True
            if slot_has_dst:
                out_u8[MASK_ITEM_SRC_OFFSET + it.slot] = 1
                any_item = True
        if any_item:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] = 1

        # 10. Action 8: CollectLootOrb (0..8)
        any_orb = False
        for orb in obs.loot_orbs:
            if 0 <= orb.orb_idx < MAX_LOOT_ORBS:
                out_u8[MASK_COLLECT_ORB_OFFSET + orb.orb_idx] = 1
                any_orb = True
        if any_orb:
            out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] = 1

        # 11. Action 9: EndPrepPhase (always legal during open prep with no modal)
        out_u8[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] = 1

    # -----------------------------------------------------------------------
    # GuiAction <-> Mask Verification Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def slot_to_unit_index(kind: str, index: int) -> int | None:
        """Map `("board", tile_id 28..55)` -> `0..27` or `("bench", slot 0..8)` -> `28..36`."""
        if kind == "board":
            if BLUE_TILE_OFFSET <= index < BOARD_TILES:
                return index - BLUE_TILE_OFFSET
            return None
        if kind == "bench":
            if 0 <= index < BENCH_SLOTS:
                return BLUE_BOARD_SLOTS + index
            return None
        return None

    @classmethod
    def gui_action_to_mask_indices(cls, action: GuiAction) -> tuple[int, ...] | None:
        """Return all mask indices that must equal `1` for `action` to be legal."""
        if isinstance(action, BuyShopAction):
            if not (0 <= action.slot < SHOP_SLOTS):
                return None
            return (MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP, MASK_BUY_SHOP_OFFSET + action.slot)
        if isinstance(action, RefreshShopAction):
            return (MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP,)
        if isinstance(action, BuyXpAction):
            return (MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP,)
        if isinstance(action, PickModalChoiceAction):
            if not (0 <= action.index < MODAL_SLOTS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE,
                MASK_PICK_MODAL_OFFSET + action.index,
            )
        if isinstance(action, ToggleShopLockAction):
            return (MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK,)
        if isinstance(action, SellSlotAction):
            u_idx = cls.slot_to_unit_index(action.source_kind, action.index)
            if u_idx is None:
                return None
            return (MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT, MASK_SELL_SLOT_OFFSET + u_idx)
        if isinstance(action, MoveOrSwapUnitAction):
            src_idx = cls.slot_to_unit_index(action.src_kind, action.src_idx)
            dst_idx = cls.slot_to_unit_index(action.dst_kind, action.dst_idx)
            if src_idx is None or dst_idx is None:
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT,
                MASK_MOVE_SRC_OFFSET + src_idx,
                MASK_MOVE_DST_OFFSET + src_idx * UNIT_SLOTS + dst_idx,
            )
        if isinstance(action, ApplyItemOrConsumableAction):
            dst_idx = cls.slot_to_unit_index(action.dst_kind, action.dst_idx)
            if not (0 <= action.item_slot < ITEM_SLOTS) or dst_idx is None:
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE,
                MASK_ITEM_SRC_OFFSET + action.item_slot,
                MASK_ITEM_DST_OFFSET + action.item_slot * UNIT_SLOTS + dst_idx,
            )
        if isinstance(action, CollectLootOrbAction):
            if not (0 <= action.orb_idx < MAX_LOOT_ORBS):
                return None
            return (
                MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB,
                MASK_COLLECT_ORB_OFFSET + action.orb_idx,
            )
        if isinstance(action, EndPrepPhaseAction):
            return (MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE,)
        return None

    def is_gui_action_legal(
        self,
        obs: PlayerViewObservation,
        action: GuiAction,
        mask: bytearray | memoryview | None = None,
    ) -> bool:
        """Return `True` iff `action` is 100% legal under the `[2040]` action mask."""
        indices = self.gui_action_to_mask_indices(action)
        if indices is None:
            return False
        m = mask if mask is not None else self.compute_legal_action_mask(obs)
        return all(m[idx] == 1 for idx in indices)

    # -----------------------------------------------------------------------
    # Canonical `PublicPlayerView` JSON Interchange (G2 Rust <-> Python Parity)
    # -----------------------------------------------------------------------

    def observation_to_public_view_dict(
        self,
        obs: PlayerViewObservation,
        self_seat: int = 0,
    ) -> dict[str, Any]:
        """Serialize `PlayerViewObservation` into the canonical `PublicPlayerView` JSON dict."""

        def _unit_dict(u: BoardUnitView) -> dict[str, Any]:
            return {
                "unit_id": int(u.unit_id),
                "champion_id": str(u.champion_id),
                "star": int(u.star),
                "row": int(u.row),
                "col": int(u.col),
                "items": [str(iid) for iid in u.items],
                "hp_ratio": float(u.hp_ratio),
                "mana_ratio": float(u.mana_ratio),
                "team": str(u.team),
                "permanent_stacks": int(u.permanent_stacks),
                "is_summon": bool(u.is_summon),
            }

        self_board = [u for u in obs.board if u.team != "Red" and u.row >= 0]
        return {
            "self_seat": int(self_seat),
            "phase": str(obs.phase),
            "stage_round": str(obs.stage_round),
            "stage": int(obs.stage),
            "round_num": int(obs.round_num),
            "prep_remaining_sec": float(obs.prep_remaining_sec),
            "gold": int(obs.gold),
            "level": int(obs.level),
            "xp_to_next": int(obs.xp_to_next),
            "streak": int(obs.streak),
            "hp": int(obs.hp),
            "free_rerolls": int(obs.free_rerolls),
            "shop_locked": bool(obs.shop_locked),
            "shop": [
                {
                    "slot": int(sv.slot),
                    "champion_id": str(sv.champion_id) if sv.champion_id else None,
                    "cost": int(sv.cost),
                    "purchased": bool(sv.purchased),
                }
                for sv in obs.shop
            ],
            "board": [_unit_dict(u) for u in self_board],
            "bench": [_unit_dict(u) for u in obs.bench],
            "items": [
                {
                    "slot": int(it.slot),
                    "item_id": str(it.item_id),
                    "is_consumable": bool(
                        it.is_consumable
                        or (
                            self._item_meta.get(it.item_id) is not None
                            and self._item_meta[it.item_id].is_consumable
                        )
                    ),
                }
                for it in obs.items
            ],
            "modal_choices": [
                {
                    "index": int(mc.index),
                    "kind": str(mc.kind),
                    "choice_id": str(mc.choice_id),
                    "title": str(mc.title),
                    "available": bool(mc.available),
                }
                for mc in obs.modal_choices
            ],
            "opponents": [
                {
                    "seat_idx": int(opp.seat_idx),
                    "hp": int(opp.hp),
                    "alive": bool(opp.alive),
                    "level": int(opp.level),
                    "gold_tier": int(opp.gold_tier),
                    "augments": [str(a) for a in opp.augments],
                    "active_traits": {str(k): int(v) for k, v in opp.active_traits.items()},
                    "units": [_unit_dict(u) for u in opp.units],
                    "is_candidate_opponent": bool(
                        opp.alive
                        and (
                            opp.is_candidate_opponent
                            or ((int(obs.candidate_opponents_mask) >> int(opp.seat_idx)) & 1) != 0
                        )
                    ),
                }
                for opp in obs.opponents
            ],
            "loot_orbs": [
                {
                    "orb_idx": int(orb.orb_idx),
                    "tier": str(orb.tier),
                    "x": int(orb.x),
                    "y": int(orb.y),
                }
                for orb in obs.loot_orbs
            ],
            "candidate_opponents_mask": int(obs.candidate_opponents_mask),
            "active_traits": {str(k): int(v) for k, v in obs.active_traits.items()},
            "augments": [str(a) for a in obs.augments],
            "placement_if_done": (
                int(obs.placement_if_done) if obs.placement_if_done is not None else None
            ),
        }

    @staticmethod
    def public_view_dict_to_observation(data: dict[str, Any]) -> tuple[PlayerViewObservation, int]:
        """Reconstruct `(PlayerViewObservation, self_seat)` from a `PublicPlayerView` JSON dict."""

        def _parse_unit(raw: dict[str, Any], default_row: int = 4) -> BoardUnitView:
            return BoardUnitView(
                unit_id=int(raw.get("unit_id", 0)),
                champion_id=str(raw["champion_id"]),
                star=int(raw.get("star", 1)),
                row=int(raw.get("row", default_row)),
                col=int(raw.get("col", 0)),
                items=[str(x) for x in raw.get("items", [])],
                hp_ratio=float(raw.get("hp_ratio", 1.0)),
                mana_ratio=float(raw.get("mana_ratio", 0.0)),
                team=str(raw.get("team", "Blue")),  # type: ignore[arg-type]
                permanent_stacks=int(raw.get("permanent_stacks", 0)),
                is_summon=bool(raw.get("is_summon", False)),
            )

        self_seat = int(data.get("self_seat", 0))
        obs = PlayerViewObservation(
            phase=str(data.get("phase", "prep")),  # type: ignore[arg-type]
            stage_round=str(data.get("stage_round", "")),
            stage=int(data.get("stage", 1)),
            round_num=int(data.get("round_num", 1)),
            prep_remaining_sec=float(data.get("prep_remaining_sec", 0.0)),
            gold=int(data.get("gold", 0)),
            level=int(data.get("level", 1)),
            xp_to_next=int(data.get("xp_to_next", 0)),
            streak=int(data.get("streak", 0)),
            hp=int(data.get("hp", 100)),
            free_rerolls=int(data.get("free_rerolls", 0)),
            shop_locked=bool(data.get("shop_locked", False)),
            shop=[
                ShopSlotView(
                    slot=int(sv["slot"]),
                    champion_id=str(sv["champion_id"]) if sv.get("champion_id") else None,
                    cost=int(sv.get("cost", 0)),
                    purchased=bool(sv.get("purchased", False)),
                )
                for sv in data.get("shop", [])
            ],
            board=[_parse_unit(u, default_row=4) for u in data.get("board", [])],
            bench=[_parse_unit(u, default_row=-1) for u in data.get("bench", [])],
            items=[
                ItemSlotView(
                    slot=int(it["slot"]),
                    item_id=str(it["item_id"]),
                    is_consumable=bool(it.get("is_consumable", False)),
                )
                for it in data.get("items", [])
            ],
            modal_choices=[
                ModalChoiceView(
                    index=int(mc["index"]),
                    kind=str(mc.get("kind", "other")),  # type: ignore[arg-type]
                    choice_id=str(mc.get("choice_id", "")),
                    title=str(mc.get("title", "")),
                    available=bool(mc.get("available", True)),
                )
                for mc in data.get("modal_choices", [])
            ],
            opponents=[
                OpponentScoutView(
                    seat_idx=int(o["seat_idx"]),
                    hp=int(o.get("hp", 0)),
                    alive=bool(o.get("alive", False)),
                    level=int(o.get("level", 1)),
                    gold_tier=int(o.get("gold_tier", 0)),
                    augments=[str(a) for a in o.get("augments", [])],
                    active_traits={str(k): int(v) for k, v in o.get("active_traits", {}).items()},
                    units=[_parse_unit(u, default_row=4) for u in o.get("units", [])],
                    is_candidate_opponent=bool(o.get("is_candidate_opponent", False)),
                )
                for o in data.get("opponents", [])
            ],
            loot_orbs=[
                LootOrbView(
                    orb_idx=int(orb["orb_idx"]),
                    tier=str(orb.get("tier", "gray")),  # type: ignore[arg-type]
                    x=int(orb.get("x", 0)),
                    y=int(orb.get("y", 0)),
                )
                for orb in data.get("loot_orbs", [])
            ],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=int(data.get("candidate_opponents_mask", 0)),
            active_traits={str(k): int(v) for k, v in data.get("active_traits", {}).items()},
            placement_if_done=None,
            frame_seq=0,
            timestamp_monotonic=0.0,
            viewed_seat=self_seat,
            augments=[str(a) for a in data.get("augments", [])],
            occluded=False,
        )
        return obs, self_seat

    def encode_public_view_dict(self, data: dict[str, Any]) -> array:
        """Encode a canonical `PublicPlayerView` JSON dict directly into `[75, 32]` f32."""
        obs, self_seat = self.public_view_dict_to_observation(data)
        return self.encode_observation(obs, self_seat=self_seat)

    def compute_legal_action_mask_from_public_view_dict(
        self,
        data: dict[str, Any],
    ) -> bytearray:
        """Compute the `[2040]` legal action mask directly from a `PublicPlayerView` JSON dict."""
        obs, _ = self.public_view_dict_to_observation(data)
        return self.compute_legal_action_mask(obs)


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
    "AUGMENT_KIND_TO_CODE",
    "AUGMENT_TIER_TO_CODE",
    "BLUE_BOARD_SLOTS",
    "CONSUMABLE_CHAMPION_DUPLICATOR",
    "CONSUMABLE_LESSER_CHAMPION_DUPLICATOR",
    "CONSUMABLE_MAGNETIC_REMOVER",
    "CONSUMABLE_REFORGER",
    "FORCE_OF_NATURE_ID",
    "ITEM_CATEGORY_TO_CODE",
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
    "MODAL_KIND_TO_CODE",
    "NUM_ACTION_TYPES",
    "NUM_TOKENS",
    "OBS_CONTRACT_VERSION",
    "OBS_FLAT_LEN",
    "ORB_TIER_TO_CODE",
    "PHASE_TO_CODE",
    "PlayerViewTensorEncoder",
    "ROLE_TO_CODE",
    "THIEFS_GLOVES_ID",
    "TOKEN_AUGMENT_COUNT",
    "TOKEN_AUGMENT_START",
    "TOKEN_BENCH_COUNT",
    "TOKEN_BENCH_START",
    "TOKEN_BOARD_COUNT",
    "TOKEN_BOARD_START",
    "TOKEN_DIM",
    "TOKEN_GLOBAL",
    "TOKEN_ITEM_COUNT",
    "TOKEN_ITEM_START",
    "TOKEN_MODAL_COUNT",
    "TOKEN_MODAL_START",
    "TOKEN_OPP_COUNT",
    "TOKEN_OPP_START",
    "TOKEN_ORB_COUNT",
    "TOKEN_ORB_START",
    "TOKEN_POOL_BELIEF",
    "TOKEN_SHOP_COUNT",
    "TOKEN_SHOP_START",
    "TOKEN_TRAIT_COUNT",
    "TOKEN_TRAIT_START",
    "UNIT_SLOTS",
    "fnv1a_64_hex",
]
