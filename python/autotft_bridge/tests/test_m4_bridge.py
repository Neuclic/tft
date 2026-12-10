"""Comprehensive M4 tests for G2 Contract v1 `PlayerViewTensorEncoder`, `OnlineSearchPositioningAdapter`, and `BridgeRunner`."""

from __future__ import annotations

from array import array
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = REPO_ROOT / "python"
TFT_PY_DIR = REPO_ROOT / "crates" / "tft-py" / "python"
S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"

for _p in (str(PYTHON_DIR), str(TFT_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autotft_bridge.contracts import (  # noqa: E402
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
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
    blue_tile_id,
)
from autotft_bridge.heuristic_bot import HeuristicS19Bot  # noqa: E402
from autotft_bridge.input_fsm import ClosedLoopGuiFsm  # noqa: E402
from autotft_bridge.layout_1080p import S19Registry  # noqa: E402
from autotft_bridge.runner import BridgeRunner  # noqa: E402
from autotft_bridge.search_integration import (  # noqa: E402
    OnlineSearchPositioningAdapter,
    SearchAdapterConfig,
    plan_minimum_swaps_python,
    simulate_board_moves,
)
from autotft_bridge.tensor_encoder import (  # noqa: E402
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
    CONSUMABLE_CHAMPION_DUPLICATOR,
    CONSUMABLE_LESSER_CHAMPION_DUPLICATOR,
    CONSUMABLE_MAGNETIC_REMOVER,
    CONSUMABLE_REFORGER,
    FORCE_OF_NATURE_ID,
    MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET,
    MASK_ITEM_SRC_OFFSET,
    MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET,
    MASK_SELL_SLOT_OFFSET,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    THIEFS_GLOVES_ID,
    TOKEN_AUGMENT_START,
    TOKEN_BENCH_START,
    TOKEN_BOARD_START,
    TOKEN_DIM,
    TOKEN_GLOBAL,
    TOKEN_ITEM_START,
    TOKEN_MODAL_START,
    TOKEN_OPP_START,
    TOKEN_ORB_START,
    TOKEN_POOL_BELIEF,
    TOKEN_SHOP_START,
    TOKEN_TRAIT_START,
    UNIT_SLOTS,
    PlayerViewTensorEncoder,
    fnv1a_64_hex,
)
from autotft_bridge.virtual_client import VirtualTftClient  # noqa: E402
from autotft_bridge.vision import AnchoredVisionParser  # noqa: E402


def _make_base_obs(**overrides: object) -> PlayerViewObservation:
    defaults: dict[str, object] = {
        "phase": "prep",
        "stage_round": "4-2",
        "stage": 4,
        "round_num": 2,
        "prep_remaining_sec": 18.0,
        "gold": 57,
        "level": 8,
        "xp_to_next": 48,
        "streak": -4,
        "hp": 62,
        "free_rerolls": 2,
        "shop_locked": True,
        "shop": [
            ShopSlotView(0, "TFT19_Ahri", 4, False),
            ShopSlotView(1, "TFT19_Garen", 1, True),
            ShopSlotView(2, "TFT19_Jhin", 5, False),
            ShopSlotView(3, None, 0, True),
            ShopSlotView(4, "TFT19_Kennen", 1, False),
        ],
        "board": [
            # Intentionally unsorted order to verify deterministic (tile_id asc, champion_id asc) sorting
            BoardUnitView(
                unit_id=2,
                champion_id="TFT19_Ahri",
                star=2,
                row=7,
                col=6,
                items=["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"],
                hp_ratio=0.85,
                mana_ratio=0.5,
                permanent_stacks=15,
            ),
            BoardUnitView(
                unit_id=1,
                champion_id="TFT19_Garen",
                star=2,
                row=4,
                col=3,
                items=["TFT_Item_WarmogsArmor"],
                hp_ratio=1.0,
                mana_ratio=0.25,
                permanent_stacks=0,
            ),
        ],
        "bench": [
            BoardUnitView(unit_id=3, champion_id="TFT19_Ahri", star=1, row=-1, col=0, items=[]),
            BoardUnitView(unit_id=4, champion_id="TFT19_Kennen", star=1, row=-1, col=4, items=[]),
        ],
        "items": [
            ItemSlotView(0, "TFT_Item_BFSword", False),
            ItemSlotView(3, "TFT_Item_SunfireCape", False),
            ItemSlotView(7, CONSUMABLE_MAGNETIC_REMOVER, True),
        ],
        "modal_choices": [],
        "opponents": [
            OpponentScoutView(
                seat_idx=1,
                hp=80,
                alive=True,
                level=8,
                gold_tier=5,
                augments=["TFT19_Augment_HedgeFund", "TFT19_Augment_JeweledLotus"],
                active_traits={"KDA": 5, "Frontman": 2, "Pentakill": 3, "Bodyguard": 2},
                units=[
                    BoardUnitView(
                        unit_id=10,
                        champion_id="TFT19_Ahri",
                        star=2,
                        row=7,
                        col=0,
                        items=["TFT_Item_BlueBuff", "TFT_Item_JeweledGauntlet"],
                    ),
                    BoardUnitView(
                        unit_id=11,
                        champion_id="TFT19_Garen",
                        star=2,
                        row=4,
                        col=3,
                        items=["TFT_Item_WarmogsArmor"],
                    ),
                ],
                is_candidate_opponent=True,
            ),
            OpponentScoutView(
                seat_idx=2,
                hp=0,
                alive=False,
                level=7,
                gold_tier=0,
                augments=[],
                active_traits={},
                units=[
                    # Dead opponent unit must NOT count in Token 53 Shared Pool Beliefs!
                    BoardUnitView(unit_id=20, champion_id="TFT19_Jhin", star=3, row=7, col=6, items=[]),
                ],
                is_candidate_opponent=False,
            ),
            OpponentScoutView(
                seat_idx=3,
                hp=45,
                alive=True,
                level=7,
                gold_tier=3,
                augments=["TFT19_Augment_TradeSector"],
                active_traits={"Pentakill": 5},
                units=[
                    BoardUnitView(unit_id=30, champion_id="TFT19_Kennen", star=2, row=4, col=2, items=[]),
                ],
                is_candidate_opponent=False,
            ),
        ],
        "loot_orbs": [
            LootOrbView(orb_idx=5, tier="gold", x=1480, y=540),
            LootOrbView(orb_idx=1, tier="blue", x=420, y=540),
        ],
        "carousel_entities": [],
        "little_legend_xy": None,
        "candidate_opponents_mask": (1 << 1) | (1 << 3),
        "active_traits": {"KDA": 5, "Bodyguard": 1, "Pentakill": 7},
        "placement_if_done": None,
        "frame_seq": 100,
        "timestamp_monotonic": 42.0,
        "viewed_seat": 0,
        "augments": ["TFT19_Augment_HedgeFund", "TFT19_Augment_JeweledLotusPrismatic"],
        "occluded": False,
    }
    defaults.update(overrides)
    return PlayerViewObservation(**defaults)  # type: ignore[arg-type]


class TestG2ContractTensorEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = PlayerViewTensorEncoder(S19_DATA_DIR)
        cls.registry = S19Registry.load(S19_DATA_DIR)

    def test_contract_metadata_and_locked_vocab_hash(self) -> None:
        meta = self.encoder.contract_metadata()
        self.assertEqual(meta["contract_version"], OBS_CONTRACT_VERSION)
        self.assertEqual(OBS_CONTRACT_VERSION, 1)
        self.assertEqual(meta["set_id"], "S19")
        self.assertEqual(meta["patch"], "19.1b")
        self.assertEqual(meta["obs_shape"], [NUM_TOKENS, TOKEN_DIM])
        self.assertEqual(meta["obs_shape"], [75, 32])
        self.assertEqual(OBS_FLAT_LEN, 2400)
        self.assertEqual(meta["action_mask_len"], ACTION_MASK_LEN)
        self.assertEqual(ACTION_MASK_LEN, 2040)
        self.assertEqual(meta["num_action_types"], NUM_ACTION_TYPES)
        self.assertEqual(NUM_ACTION_TYPES, 10)

        # Counts and exact alignment with S19Registry
        self.assertEqual(meta["champion_count"], 62)
        self.assertEqual(meta["item_count"], 64)
        self.assertEqual(meta["trait_count"], 28)
        self.assertEqual(meta["augment_count"], 28)
        self.assertEqual(self.encoder.champ_to_code, self.registry.champ_to_code)
        self.assertEqual(self.encoder.item_to_code, self.registry.item_to_code)
        self.assertEqual(self.encoder.trait_to_code, self.registry.trait_to_code)
        self.assertEqual(self.encoder.augment_to_code, self.registry.augment_to_code)

        # Locked FNV-1a 64-bit hash on data/s19_19.1b
        self.assertEqual(meta["vocab_hash"], "2dd7d2bc34c1accd")
        self.assertEqual(len(meta["vocab_hash"]), 16)
        self.assertEqual(
            fnv1a_64_hex(self.encoder.vocab_hash_payload),
            meta["vocab_hash"],
        )

    def test_all_75_tokens_exact_layout_and_memoryview(self) -> None:
        obs = _make_base_obs(
            modal_choices=[
                ModalChoiceView(0, "augment", "TFT19_Augment_HedgeFund", "Hedge Fund", True),
                ModalChoiceView(2, "anvil", "TFT_Item_InfinityEdge", "IE", True),
                ModalChoiceView(3, "other", "TFT19_Encounter_GoldOpener", "Gold", False),
            ]
        )
        t = self.encoder.encode_observation(obs, self_seat=0)
        self.assertIsInstance(t, array)
        self.assertEqual(t.typecode, "f")
        self.assertEqual(len(t), OBS_FLAT_LEN)

        mv = memoryview(t)
        self.assertEqual(mv.itemsize, 4)
        self.assertEqual(mv.nbytes, OBS_FLAT_LEN * 4)

        # encode_observation_into into dirty buffer must match bit-for-bit
        dirty = array("f", [999.0] * OBS_FLAT_LEN)
        self.encoder.encode_observation_into(obs, dirty, self_seat=0)
        self.assertEqual(list(t), list(dirty))

        def tok(idx: int) -> list[float]:
            s = idx * TOKEN_DIM
            return [t[s + j] for j in range(TOKEN_DIM)]

        # Token 0: Global
        g = tok(TOKEN_GLOBAL)
        self.assertAlmostEqual(g[0], 0.0, places=6)
        self.assertAlmostEqual(g[1], 1.0, places=6)
        self.assertAlmostEqual(g[2], 0.0, places=6)  # prep
        self.assertAlmostEqual(g[3], 4.0 / 8.0, places=6)
        self.assertAlmostEqual(g[4], 2.0 / 7.0, places=6)
        self.assertAlmostEqual(g[5], 18.0 / 30.0, places=6)
        self.assertAlmostEqual(g[6], 57.0 / 100.0, places=6)
        self.assertAlmostEqual(g[7], 5.0 / 10.0, places=6)
        self.assertAlmostEqual(g[8], 8.0 / 10.0, places=6)
        self.assertAlmostEqual(g[9], 48.0 / 100.0, places=6)
        self.assertAlmostEqual(g[10], -4.0 / 10.0, places=6)
        self.assertAlmostEqual(g[11], 62.0 / 100.0, places=6)
        self.assertAlmostEqual(g[12], 2.0 / 10.0, places=6)
        self.assertAlmostEqual(g[13], 1.0, places=6)  # shop_locked
        self.assertAlmostEqual(g[14], 2.0 / 12.0, places=6)
        self.assertAlmostEqual(g[15], 2.0 / 9.0, places=6)
        self.assertAlmostEqual(g[16], 3.0 / 15.0, places=6)
        self.assertAlmostEqual(g[17], 2.0 / 4.0, places=6)  # 2 available modals (slot 3 unavailable)
        self.assertAlmostEqual(g[18], 2.0 / 8.0, places=6)
        self.assertAlmostEqual(g[19], 2.0 / 7.0, places=6)  # seats 1 and 3 alive
        self.assertAlmostEqual(g[20], 2.0 / 7.0, places=6)  # seats 1 and 3 in candidate mask
        self.assertAlmostEqual(g[21], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(g[22], 1.0, places=6)  # 2 < 8

        # Tokens 1..13: Self Board sorted by (tile_id asc, champion_id asc)
        # Garen is at (4,3) -> tile 31; Ahri is at (7,6) -> tile 55
        b0 = tok(TOKEN_BOARD_START + 0)
        b1 = tok(TOKEN_BOARD_START + 1)
        b2 = tok(TOKEN_BOARD_START + 2)  # absent
        self.assertAlmostEqual(b0[0], 0.1, places=6)
        self.assertAlmostEqual(b0[1], 1.0, places=6)
        self.assertAlmostEqual(b0[2], self.encoder.champ_to_code["TFT19_Garen"] / 62.0, places=6)
        self.assertAlmostEqual(b0[5], 0.0 / 3.0, places=6)
        self.assertAlmostEqual(b0[6], 3.0 / 6.0, places=6)
        self.assertAlmostEqual(b0[7], (31 - 28) / 27.0, places=6)
        self.assertAlmostEqual(b1[2], self.encoder.champ_to_code["TFT19_Ahri"] / 62.0, places=6)
        self.assertAlmostEqual(b1[5], 3.0 / 3.0, places=6)
        self.assertAlmostEqual(b1[6], 6.0 / 6.0, places=6)
        self.assertAlmostEqual(b1[7], (55 - 28) / 27.0, places=6)
        self.assertAlmostEqual(b1[11], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(b1[12], 15.0 / 100.0, places=6)
        self.assertAlmostEqual(b1[28], 0.85, places=5)
        self.assertAlmostEqual(b1[29], 0.50, places=5)
        # Empty board slot must preserve f[0]=0.1 and zero f[1..32]
        self.assertAlmostEqual(b2[0], 0.1, places=6)
        self.assertEqual(b2[1:], [0.0] * 31)

        # Tokens 13..22: Self Bench direct slot 0..9
        bn0 = tok(TOKEN_BENCH_START + 0)
        bn1 = tok(TOKEN_BENCH_START + 1)
        bn4 = tok(TOKEN_BENCH_START + 4)
        self.assertAlmostEqual(bn0[0], 0.2, places=6)
        self.assertAlmostEqual(bn0[1], 1.0, places=6)
        self.assertAlmostEqual(bn0[5], -1.0, places=6)
        self.assertAlmostEqual(bn0[6], 0.0 / 8.0, places=6)
        self.assertAlmostEqual(bn0[7], -1.0, places=6)
        self.assertAlmostEqual(bn1[0], 0.2, places=6)
        self.assertEqual(bn1[1:], [0.0] * 31)
        self.assertAlmostEqual(bn4[1], 1.0, places=6)
        self.assertAlmostEqual(bn4[6], 4.0 / 8.0, places=6)

        # Tokens 22..27: Shop (slot 0 Ahri: owned = 2* on board (3) + 1* on bench (1) = 4)
        sh0 = tok(TOKEN_SHOP_START + 0)
        sh1 = tok(TOKEN_SHOP_START + 1)  # purchased
        self.assertAlmostEqual(sh0[0], 0.3, places=6)
        self.assertAlmostEqual(sh0[1], 1.0, places=6)
        self.assertAlmostEqual(sh0[5], 1.0, places=6)  # gold 57 >= 4
        self.assertAlmostEqual(sh0[6], 4.0 / 9.0, places=6)
        self.assertAlmostEqual(sh1[0], 0.3, places=6)
        self.assertEqual(sh1[1:], [0.0] * 31)

        # Tokens 27..31: Modal choices (slot 0 augment, slot 2 anvil, slot 3 unavailable)
        md0 = tok(TOKEN_MODAL_START + 0)
        md2 = tok(TOKEN_MODAL_START + 2)
        md3 = tok(TOKEN_MODAL_START + 3)
        self.assertAlmostEqual(md0[0], 0.4, places=6)
        self.assertAlmostEqual(md0[1], 1.0, places=6)
        self.assertAlmostEqual(md0[3], 1.0 / 4.0, places=6)  # augment
        self.assertAlmostEqual(md0[4], self.encoder.augment_to_code["TFT19_Augment_HedgeFund"] / 28.0, places=6)
        self.assertAlmostEqual(md0[5], 3.0 / 3.0, places=6)  # Prismatic
        self.assertAlmostEqual(md0[6], 2.0 / 4.0, places=6)  # Economy
        self.assertAlmostEqual(md2[3], 2.0 / 4.0, places=6)  # anvil
        self.assertAlmostEqual(md2[4], self.encoder.item_to_code["TFT_Item_InfinityEdge"] / 64.0, places=6)
        self.assertAlmostEqual(md3[0], 0.4, places=6)
        self.assertEqual(md3[1:], [0.0] * 31)

        # Tokens 31..46: Item inventory
        it0 = tok(TOKEN_ITEM_START + 0)
        it3 = tok(TOKEN_ITEM_START + 3)
        it7 = tok(TOKEN_ITEM_START + 7)
        self.assertAlmostEqual(it0[0], 0.5, places=6)
        self.assertAlmostEqual(it0[4], 1.0 / 7.0, places=6)  # Component
        self.assertAlmostEqual(it0[6], 1.0, places=6)  # is_component
        self.assertAlmostEqual(it3[7], 1.0, places=6)  # SunfireCape is_unique
        self.assertAlmostEqual(it7[4], 7.0 / 7.0, places=6)  # Consumable
        self.assertAlmostEqual(it7[5], 1.0, places=6)  # is_consumable

        # Tokens 46..53: Opponent Scout (k=0 -> seat 1, k=1 -> seat 2 dead, k=2 -> seat 3)
        opp0 = tok(TOKEN_OPP_START + 0)
        opp1 = tok(TOKEN_OPP_START + 1)
        opp2 = tok(TOKEN_OPP_START + 2)
        self.assertAlmostEqual(opp0[0], 0.6, places=6)
        self.assertAlmostEqual(opp0[1], 1.0, places=6)
        self.assertAlmostEqual(opp0[3], 1.0, places=6)  # alive
        self.assertAlmostEqual(opp0[7], 1.0, places=6)  # candidate
        # Top 3 traits on seat 1: KDA(5), Pentakill(3), Bodyguard(2) vs Frontman(2) -> Bodyguard code < Frontman code
        self.assertAlmostEqual(opp0[14], self.encoder.trait_to_code["KDA"] / 28.0, places=6)
        self.assertAlmostEqual(opp0[15], self.encoder.trait_to_code["Pentakill"] / 28.0, places=6)
        self.assertAlmostEqual(opp0[16], self.encoder.trait_to_code["Bodyguard"] / 28.0, places=6)
        self.assertAlmostEqual(opp0[17], 5.0 / 10.0, places=6)
        # Primary carry = Ahri (2 items, cost 4, row 7 -> local_row 3, col 0)
        self.assertAlmostEqual(opp0[20], self.encoder.champ_to_code["TFT19_Ahri"] / 62.0, places=6)
        self.assertAlmostEqual(opp0[22], 3.0 / 3.0, places=6)
        self.assertAlmostEqual(opp0[23], 0.0 / 6.0, places=6)
        # Primary tank = Garen (Tank, 2*, row 4 -> local_row 0, col 3)
        self.assertAlmostEqual(opp0[24], self.encoder.champ_to_code["TFT19_Garen"] / 62.0, places=6)
        self.assertAlmostEqual(opp0[26], 0.0 / 3.0, places=6)
        self.assertAlmostEqual(opp0[27], 3.0 / 6.0, places=6)
        # Seat 2 dead
        self.assertAlmostEqual(opp1[3], 0.0, places=6)
        # Seat 3 alive, candidate via candidate_opponents_mask bit 3
        self.assertAlmostEqual(opp2[3], 1.0, places=6)
        self.assertAlmostEqual(opp2[7], 1.0, places=6)

        # Token 53: Shared Pool Beliefs (strictly public visible cards; dead seat 2's 3* Jhin MUST NOT count!)
        pl = tok(TOKEN_POOL_BELIEF)
        self.assertAlmostEqual(pl[0], 0.7, places=6)
        self.assertAlmostEqual(pl[1], 1.0, places=6)
        # Cost 5 visible: only 1 unpurchased Jhin in shop (dead seat 2 ignored!)
        total_c5 = self.encoder._total_pool_by_cost[4]
        self.assertAlmostEqual(pl[7 + 4], 1.0 / total_c5, places=6)
        self.assertAlmostEqual(pl[2 + 4], 1.0 - 1.0 / total_c5, places=6)
        # Shop odds at level 8: [0.17, 0.24, 0.32, 0.24, 0.03]
        for c_idx, expected_odd in enumerate((0.17, 0.24, 0.32, 0.24, 0.03)):
            self.assertAlmostEqual(pl[12 + c_idx], expected_odd, places=5)

        # Tokens 54..62: Loot Orbs sorted by orb_idx asc (idx 1 blue first, idx 5 gold second)
        orb0 = tok(TOKEN_ORB_START + 0)
        orb1 = tok(TOKEN_ORB_START + 1)
        self.assertAlmostEqual(orb0[0], 0.8, places=6)
        self.assertAlmostEqual(orb0[2], 2.0 / 4.0, places=6)  # blue
        self.assertAlmostEqual(orb0[3], 420.0 / 1920.0, places=5)
        self.assertAlmostEqual(orb1[2], 3.0 / 4.0, places=6)  # gold
        self.assertAlmostEqual(orb1[3], 1480.0 / 1920.0, places=5)

        # Tokens 62..65: Own Augments acquisition order
        aug0 = tok(TOKEN_AUGMENT_START + 0)
        aug1 = tok(TOKEN_AUGMENT_START + 1)
        self.assertAlmostEqual(aug0[0], 0.9, places=6)
        self.assertAlmostEqual(aug0[2], self.encoder.augment_to_code["TFT19_Augment_HedgeFund"] / 28.0, places=6)
        self.assertAlmostEqual(aug1[2], self.encoder.augment_to_code["TFT19_Augment_JeweledLotusPrismatic"] / 28.0, places=6)

        # Tokens 65..75: Active Traits sorted (active_tier desc, count desc, trait_code asc)
        # Pentakill: count=7 -> tier 3 (bps 3/5/7), deficit 0
        # KDA: count=5 -> tier 2 (bps 3/5/7), deficit 2
        # Bodyguard: count=1 -> tier 0 (bps 2/4/6), deficit 1
        tr0 = tok(TOKEN_TRAIT_START + 0)
        tr1 = tok(TOKEN_TRAIT_START + 1)
        tr2 = tok(TOKEN_TRAIT_START + 2)
        self.assertAlmostEqual(tr0[0], 1.0, places=6)
        self.assertAlmostEqual(tr0[2], self.encoder.trait_to_code["Pentakill"] / 28.0, places=6)
        self.assertAlmostEqual(tr0[3], 7.0 / 12.0, places=6)
        self.assertAlmostEqual(tr0[4], 3.0 / 5.0, places=6)
        self.assertAlmostEqual(tr0[5], 0.0 / 10.0, places=6)
        self.assertAlmostEqual(tr1[2], self.encoder.trait_to_code["KDA"] / 28.0, places=6)
        self.assertAlmostEqual(tr1[4], 2.0 / 5.0, places=6)
        self.assertAlmostEqual(tr1[5], 2.0 / 10.0, places=6)
        self.assertAlmostEqual(tr2[2], self.encoder.trait_to_code["Bodyguard"] / 28.0, places=6)
        self.assertAlmostEqual(tr2[4], 0.0 / 5.0, places=6)
        self.assertAlmostEqual(tr2[5], 1.0 / 10.0, places=6)

        # Canonical PublicPlayerView JSON round-trip yields identical tensor & mask
        pub_dict = self.encoder.observation_to_public_view_dict(obs, self_seat=0)
        pub_json = json.loads(json.dumps(pub_dict))
        t_rt = self.encoder.encode_public_view_dict(pub_json)
        self.assertEqual(list(t), list(t_rt))
        m_orig = self.encoder.compute_legal_action_mask(obs)
        m_rt = self.encoder.compute_legal_action_mask_from_public_view_dict(pub_json)
        self.assertEqual(m_orig, m_rt)

    def test_legal_action_mask_all_rules_and_edge_cases(self) -> None:
        # 1. Phase rules: gameover -> all 0s; combat/carousel -> ONLY EndPrepPhase(9)=1
        m_over = self.encoder.compute_legal_action_mask(_make_base_obs(phase="gameover"))
        self.assertEqual(len(m_over), ACTION_MASK_LEN)
        self.assertEqual(sum(m_over), 0)

        for non_prep in ("combat", "carousel"):
            m_np = self.encoder.compute_legal_action_mask(_make_base_obs(phase=non_prep))
            self.assertEqual(sum(m_np), 1)
            self.assertEqual(m_np[ACTION_END_PREP_PHASE], 1)

        # 2. Modal strict exclusivity
        m_modal = self.encoder.compute_legal_action_mask(
            _make_base_obs(
                modal_choices=[
                    ModalChoiceView(0, "augment", "TFT19_Augment_HedgeFund", "HF", True),
                    ModalChoiceView(1, "augment", "TFT19_Augment_TradeSector", "TS", False),
                    ModalChoiceView(2, "augment", "TFT19_Augment_LevelUp", "LU", True),
                ]
            )
        )
        self.assertEqual(m_modal[ACTION_PICK_MODAL_CHOICE], 1)
        self.assertEqual(m_modal[ACTION_END_PREP_PHASE], 0)
        self.assertEqual(m_modal[MASK_PICK_MODAL_OFFSET + 0], 1)
        self.assertEqual(m_modal[MASK_PICK_MODAL_OFFSET + 1], 0)
        self.assertEqual(m_modal[MASK_PICK_MODAL_OFFSET + 2], 1)
        self.assertEqual(sum(m_modal[:NUM_ACTION_TYPES]), 1)

        # 3. Bench full + buy combine vs non-combine, BuyXp, RefreshShop, Team size cap & Force of Nature
        full_bench = [
            BoardUnitView(100 + i, "TFT19_Garen" if i < 2 else "TFT19_Kennen", 1, -1, i, [])
            for i in range(9)
        ]
        obs_cap = _make_base_obs(
            gold=3,
            level=2,
            free_rerolls=0,
            shop=[
                ShopSlotView(0, "TFT19_Garen", 1, False),  # combines 2x 1* on bench -> LEGAL!
                ShopSlotView(1, "TFT19_Ahri", 4, False),   # gold 3 < 4 -> ILLEGAL!
                ShopSlotView(2, "TFT19_Lillia", 1, False), # bench full & 0 owned -> ILLEGAL!
            ],
            board=[
                BoardUnitView(1, "TFT19_Ahri", 2, 7, 6, []),
                BoardUnitView(2, "TFT19_Kennen", 1, 4, 3, []),
            ],
            bench=full_bench,
            items=[],
        )
        m_cap = self.encoder.compute_legal_action_mask(obs_cap)
        self.assertEqual(m_cap[ACTION_BUY_SHOP], 1)
        self.assertEqual(m_cap[MASK_BUY_SHOP_OFFSET + 0], 1)
        self.assertEqual(m_cap[MASK_BUY_SHOP_OFFSET + 1], 0)
        self.assertEqual(m_cap[MASK_BUY_SHOP_OFFSET + 2], 0)
        self.assertEqual(m_cap[ACTION_REFRESH_SHOP], 1)  # gold 3 >= 2
        self.assertEqual(m_cap[ACTION_BUY_XP], 0)        # gold 3 < 4

        # Bench -> empty board tile blocked at cap (board=2 == level=2), bench -> occupied board swap ALLOWED!
        bench_slot0 = BLUE_BOARD_SLOTS + 0
        empty_board_slot = 0  # tile 28
        occupied_board_slot = blue_tile_id(0, 3) - 28  # tile 31 -> slot 3
        self.assertEqual(m_cap[MASK_MOVE_DST_OFFSET + bench_slot0 * UNIT_SLOTS + empty_board_slot], 0)
        self.assertEqual(m_cap[MASK_MOVE_DST_OFFSET + bench_slot0 * UNIT_SLOTS + occupied_board_slot], 1)

        # Force of Nature in inventory raises team_size_cap to 3 -> bench -> empty board NOW LEGAL!
        obs_fon = _make_base_obs(
            gold=3,
            level=2,
            board=obs_cap.board,
            bench=full_bench,
            items=[ItemSlotView(0, FORCE_OF_NATURE_ID, False)],
        )
        m_fon = self.encoder.compute_legal_action_mask(obs_fon)
        self.assertEqual(m_fon[MASK_MOVE_DST_OFFSET + bench_slot0 * UNIT_SLOTS + empty_board_slot], 1)

        # Level 10 blocks BuyXp even with 50 gold
        m_lvl10 = self.encoder.compute_legal_action_mask(_make_base_obs(level=10, gold=50))
        self.assertEqual(m_lvl10[ACTION_BUY_XP], 0)

        # 4. Item recipes, unique conflicts, Emblems, Thief's Gloves, and all 4 built-in consumables
        u_ahri_kda = BoardUnitView(1, "TFT19_Ahri", 2, 7, 0, ["TFT_Item_SunfireCape", "TFT_Item_ChainVest"])
        u_garen_empty = BoardUnitView(2, "TFT19_Garen", 2, 4, 3, [])
        u_kennen_tg = BoardUnitView(3, "TFT19_Kennen", 2, 4, 2, [THIEFS_GLOVES_ID])
        u_jhin_full_comp = BoardUnitView(
            4,
            "TFT19_Jhin",
            2,
            7,
            6,
            ["TFT_Item_InfinityEdge", "TFT_Item_Bloodthirster", "TFT_Item_BFSword"],
        )
        u_garen_spat = BoardUnitView(5, "TFT19_Garen", 1, 4, 4, ["TFT_Item_Spatula"])
        u_gloves_plus = BoardUnitView(6, "TFT19_Lillia", 1, 4, 5, ["TFT_Item_SparringGloves", "TFT_Item_WarmogsArmor"])

        obs_items = _make_base_obs(
            board=[u_ahri_kda, u_garen_empty, u_kennen_tg, u_jhin_full_comp, u_garen_spat, u_gloves_plus],
            bench=[],
            items=[
                ItemSlotView(0, "TFT_Item_GiantsBelt", False),           # ChainVest+Belt=Sunfire (dup unique on Ahri!)
                ItemSlotView(1, "TFT19_Item_KDAEmblemItem", False),      # Ahri already KDA -> blocked; Garen -> legal!
                ItemSlotView(2, THIEFS_GLOVES_ID, False),                # Legal ONLY on Garen (0 items)
                ItemSlotView(3, "TFT_Item_RecurveBow", False),           # Jhin 3-item in-place craft -> legal; Spatula+Bow missing recipe -> blocked; TG holder -> blocked!
                ItemSlotView(4, "TFT_Item_SparringGloves", False),       # Sparring+Sparring->TG blocked on u_gloves_plus (len==2 != 1)!
                ItemSlotView(5, CONSUMABLE_MAGNETIC_REMOVER, True),      # Blocked on empty Garen; legal on itemized units (incl. TG!)
                ItemSlotView(6, CONSUMABLE_REFORGER, True),              # Blocked on empty Garen; legal on itemized units
                ItemSlotView(7, CONSUMABLE_LESSER_CHAMPION_DUPLICATOR, True),  # Blocked on 4-cost Ahri & 5-cost Jhin; legal on 1-cost Garen!
                ItemSlotView(8, CONSUMABLE_CHAMPION_DUPLICATOR, True),   # Legal on Ahri & Jhin (free bench)
            ],
        )
        m_it = self.encoder.compute_legal_action_mask(obs_items)

        def item_ok(islot: int, unit: BoardUnitView) -> bool:
            uslot = unit.tile_id - 28
            return m_it[MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS + uslot] == 1

        # Unique craft conflict
        self.assertFalse(item_ok(0, u_ahri_kda))
        self.assertTrue(item_ok(0, u_garen_empty))
        # Emblem innate-trait block
        self.assertFalse(item_ok(1, u_ahri_kda))
        self.assertTrue(item_ok(1, u_garen_empty))
        # Thief's Gloves direct equip & holder block
        self.assertTrue(item_ok(2, u_garen_empty))
        self.assertFalse(item_ok(2, u_ahri_kda))
        self.assertFalse(item_ok(3, u_kennen_tg))
        # 3-item in-place component craft vs missing Spatula+Bow recipe
        self.assertTrue(item_ok(3, u_jhin_full_comp))
        self.assertFalse(item_ok(3, u_garen_spat))
        # Crafting Thief's Gloves requires len(items) == 1
        self.assertFalse(item_ok(4, u_gloves_plus))
        # Remover & Reforger
        self.assertFalse(item_ok(5, u_garen_empty))
        self.assertTrue(item_ok(5, u_kennen_tg))
        self.assertFalse(item_ok(6, u_garen_empty))
        self.assertTrue(item_ok(6, u_ahri_kda))
        # Lesser vs Normal Champion Duplicator (Garen & Ahri are 4-cost, Jhin 5-cost; Kennen & Lillia are 1-cost!)
        self.assertFalse(item_ok(7, u_ahri_kda))
        self.assertFalse(item_ok(7, u_jhin_full_comp))
        self.assertFalse(item_ok(7, u_garen_empty))
        self.assertTrue(item_ok(7, u_kennen_tg))
        self.assertTrue(item_ok(7, u_gloves_plus))
        self.assertTrue(item_ok(8, u_ahri_kda))
        self.assertTrue(item_ok(8, u_jhin_full_comp))
        self.assertTrue(item_ok(8, u_garen_empty))

        # Crafting Emblem (Spatula + Rod -> KDAEmblem) blocked on innate KDA holder (Lillia), legal on non-KDA (Garen)
        u_lillia_spat = BoardUnitView(7, "TFT19_Lillia", 1, 4, 1, ["TFT_Item_Spatula"])
        obs_emblem_craft = _make_base_obs(
            board=[u_garen_spat, u_lillia_spat],
            bench=[],
            items=[ItemSlotView(0, "TFT_Item_NeedlesslyLargeRod", False)],
        )
        m_ec = self.encoder.compute_legal_action_mask(obs_emblem_craft)
        self.assertEqual(m_ec[MASK_ITEM_DST_OFFSET + 0 * UNIT_SLOTS + (u_garen_spat.tile_id - 28)], 1)
        self.assertEqual(m_ec[MASK_ITEM_DST_OFFSET + 0 * UNIT_SLOTS + (u_lillia_spat.tile_id - 28)], 0)

        # Remover & Reforger inventory capacity boundary: 14 items in inv -> free=1 -> +1=2 slots -> 3-item unit blocked!
        crowded_items = [ItemSlotView(i, "TFT_Item_BFSword", False) for i in range(12)] + [
            ItemSlotView(12, CONSUMABLE_MAGNETIC_REMOVER, True),
            ItemSlotView(13, CONSUMABLE_REFORGER, True),
        ]
        obs_crowd = _make_base_obs(board=[u_jhin_full_comp, u_ahri_kda], bench=[], items=crowded_items)
        m_crowd = self.encoder.compute_legal_action_mask(obs_crowd)
        jhin_slot = u_jhin_full_comp.tile_id - 28
        ahri_slot = u_ahri_kda.tile_id - 28
        # 15 - 14 + 1 = 2 -> Jhin (3 items) blocked, Ahri (2 items) legal!
        self.assertEqual(m_crowd[MASK_ITEM_DST_OFFSET + 12 * UNIT_SLOTS + jhin_slot], 0)
        self.assertEqual(m_crowd[MASK_ITEM_DST_OFFSET + 12 * UNIT_SLOTS + ahri_slot], 1)
        self.assertEqual(m_crowd[MASK_ITEM_DST_OFFSET + 13 * UNIT_SLOTS + jhin_slot], 0)
        self.assertEqual(m_crowd[MASK_ITEM_DST_OFFSET + 13 * UNIT_SLOTS + ahri_slot], 1)

        # Loot orb mask bits
        m_orbs = self.encoder.compute_legal_action_mask(_make_base_obs())
        self.assertEqual(m_orbs[ACTION_COLLECT_LOOT_ORB], 1)
        self.assertEqual(m_orbs[MASK_COLLECT_ORB_OFFSET + 1], 1)
        self.assertEqual(m_orbs[MASK_COLLECT_ORB_OFFSET + 5], 1)
        self.assertEqual(m_orbs[MASK_COLLECT_ORB_OFFSET + 0], 0)

    def test_opponent_relative_seat_rotation_for_nonzero_self_seat(self) -> None:
        """Verify opponent tokens 46..53 map k=0..7 to seat (self_seat + 1 + k) % 8."""
        opps = [
            OpponentScoutView(seat_idx=s, hp=10 * (s + 1), alive=True, level=5, gold_tier=2)
            for s in range(8)
            if s != 3
        ]
        obs = _make_base_obs(opponents=opps, candidate_opponents_mask=(1 << 0) | (1 << 4))
        t = self.encoder.encode_observation(obs, self_seat=3)
        # k=0 -> seat 4 (hp=50, cand=1); k=4 -> seat 0 (hp=10, cand=1); k=6 -> seat 2 (hp=30, cand=0)
        for k, expected_seat, expected_cand in ((0, 4, 1.0), (4, 0, 1.0), (6, 2, 0.0)):
            base = (TOKEN_OPP_START + k) * TOKEN_DIM
            self.assertAlmostEqual(t[base + 1], 1.0, places=6)
            self.assertAlmostEqual(t[base + 4], float(10 * (expected_seat + 1)) / 100.0, places=6)
            self.assertAlmostEqual(t[base + 7], expected_cand, places=6)

    def test_live_virtual_client_heuristic_actions_100pct_mask_legal_and_fast(self) -> None:
        client = VirtualTftClient(
            seed=9091,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.0,
            occlusion_frame_rate=0.0,
            carousel_snipe_enabled=False,
        )
        parser = AnchoredVisionParser(registry=client.registry)
        fsm = ClosedLoopGuiFsm(
            capture=client,
            input_backend=client,
            parser=parser,
            readback_window_sec=0.0,
            poll_interval_sec=0.0,
            retry_backoff_sec=0.0,
            drag_duration_sec=0.0,
        )
        bot = HeuristicS19Bot(data_dir=S19_DATA_DIR)

        # Advance past 1-1 carousel
        obs = fsm.refresh_observation()
        for _ in range(50):
            if obs.phase != "carousel":
                break
            ent = obs.carousel_entities[0]
            client.click(int(round(ent.x)), int(round(ent.y)), button="right")
            obs = fsm.refresh_observation()

        checked_actions = 0
        t0 = time.perf_counter()
        for _round in range(6):
            obs = fsm.refresh_observation()
            if obs.phase == "gameover":
                break
            if obs.phase == "carousel":
                for _ in range(50):
                    if obs.phase != "carousel":
                        break
                    ent = obs.carousel_entities[0]
                    client.click(int(round(ent.x)), int(round(ent.y)), button="right")
                    obs = fsm.refresh_observation()
                continue
            if obs.phase == "prep":
                for _ in range(30):
                    if obs.phase != "prep":
                        break
                    tensor = self.encoder.encode_observation(obs)
                    mask = self.encoder.compute_legal_action_mask(obs)
                    self.assertEqual(len(tensor), OBS_FLAT_LEN)
                    self.assertGreater(sum(mask[:NUM_ACTION_TYPES]), 0)
                    act = bot.next_prep_action(obs)
                    self.assertTrue(
                        self.encoder.is_gui_action_legal(obs, act, mask=mask),
                        f"Heuristic action {act} rejected by legal action mask at {obs.stage_round}!",
                    )
                    checked_actions += 1
                    res = fsm.execute(act, before_obs=obs)
                    obs = fsm.last_observation or fsm.refresh_observation()
                    if isinstance(act, EndPrepPhaseAction):
                        break
                if obs.phase == "combat":
                    for _ in range(1000):
                        cfr = parser.parse_combat_frame(client.capture())
                        if cfr.winner is not None and not cfr.active:
                            break
                    client.click(960, 540, button="left")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(checked_actions, 10)
        # Sanity: encoding + mask computation is blazingly fast
        self.assertLess(elapsed_ms / max(1, checked_actions), 100.0)


class TestOnlineSearchIntegrationAndBridgeRunner(unittest.TestCase):
    def test_minimum_swap_cycle_and_path_decomposition(self) -> None:
        # 1. Stationary -> 0 swaps
        u_a = ("TFT19_Garen", 2, (), 0)
        u_b = ("TFT19_Ahri", 2, ("TFT_Item_BlueBuff",), 0)
        u_c = ("TFT19_Kennen", 1, (), 0)
        u_d = ("TFT19_Lillia", 1, (), 0)
        init_same = {28: u_a, 55: u_b}
        self.assertEqual(plan_minimum_swaps_python(init_same, dict(init_same)), [])

        # 2. 2-cycle -> 1 swap
        m2 = plan_minimum_swaps_python({28: u_a, 55: u_b}, {28: u_b, 55: u_a})
        self.assertEqual(len(m2), 1)
        self.assertEqual(simulate_board_moves({28: u_a, 55: u_b}, m2), {28: u_b, 55: u_a})

        # 3. 3-cycle -> 2 swaps
        init3 = {28: u_a, 29: u_b, 30: u_c}
        tgt3 = {28: u_b, 29: u_c, 30: u_a}
        m3 = plan_minimum_swaps_python(init3, tgt3)
        self.assertEqual(len(m3), 2)
        self.assertEqual(simulate_board_moves(init3, m3), tgt3)

        # 4. Open path into empty tile + identical-unit equivalence (never swap identical units!)
        init_eq = {28: u_a, 29: u_a, 30: u_b, 31: u_d}
        tgt_eq = {28: u_a, 30: u_a, 31: u_b, 55: u_d}
        m_eq = plan_minimum_swaps_python(init_eq, tgt_eq)
        # 28 stays fixed, 31->55, 30->31, 29->30 => exact 3 moves!
        self.assertEqual(len(m_eq), 3)
        self.assertEqual(simulate_board_moves(init_eq, m_eq), tgt_eq)

    def test_search_request_schema_and_rust_unavailable_error(self) -> None:
        obs = _make_base_obs()
        adapter = OnlineSearchPositioningAdapter(
            data_dir=S19_DATA_DIR,
            config=SearchAdapterConfig(
                seeds_per_opponent=16,
                max_candidates=32,
                time_budget_ms=150,
                risk_mode="Auto",
                low_hp_threshold=30,
                backend="rust",
                allow_python_fallback=False,
            ),
        )
        req = adapter.build_search_request(obs)
        self.assertIsNotNone(req)
        assert req is not None
        self.assertEqual(req["stage"], 4)
        self.assertEqual(req["player_hp"], 62)
        self.assertEqual(len(req["blue_team"]["units"]), 2)
        self.assertTrue(all(u["is_player_local_coords"] for u in req["blue_team"]["units"]))
        # Only non-component, non-consumable items passed in unequipped_items (SunfireCape at slot 3)
        self.assertEqual(
            req["unequipped_items"],
            [{"item_slot": 3, "item_id": "TFT_Item_SunfireCape"}],
        )
        # Seats 1 and 3 are alive candidates (dead seat 2 excluded)
        self.assertEqual([o["seat_idx"] for o in req["opponents"]], [1, 3])
        self.assertAlmostEqual(sum(o["weight"] for o in req["opponents"]), 1.0, places=5)

        if not adapter.has_rust_solver():
            with self.assertRaises(RuntimeError) as ctx:
                adapter.plan(obs)
            self.assertIn("OnlinePositioningSolver", str(ctx.exception))

    def test_injected_solver_wire_contract_and_fsm_execution_with_faults(self) -> None:
        client = VirtualTftClient(
            seed=777,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.15,
            occlusion_frame_rate=0.05,
            carousel_snipe_enabled=False,
            max_consecutive_swallows=1,
        )
        parser = AnchoredVisionParser(registry=client.registry)
        fsm = ClosedLoopGuiFsm(
            capture=client,
            input_backend=client,
            parser=parser,
            readback_window_sec=0.0,
            poll_interval_sec=0.0,
            retry_backoff_sec=0.0,
            max_retries=2,
            max_polls_per_attempt=4,
            drag_duration_sec=0.0,
        )

        # Advance to 1-2 prep and deploy 2 units + completed item so we can verify swap + equip!
        obs = fsm.refresh_observation()
        for _ in range(50):
            if obs.phase != "carousel":
                break
            ent = obs.carousel_entities[0]
            client.click(int(round(ent.x)), int(round(ent.y)), button="right")
            obs = fsm.refresh_observation()

        # Deploy a second unit if needed and place a completed item in slot 0 via client state setup
        seat0 = client.seats[0]
        seat0.level = 4
        from autotft_bridge.virtual_client import UnitEntity

        seat0.board.clear()
        seat0.board[blue_tile_id(0, 3)] = UnitEntity(uid=1, champion_id="TFT19_Garen", star=2)
        seat0.board[blue_tile_id(3, 0)] = UnitEntity(uid=2, champion_id="TFT19_Ahri", star=2)
        seat0.items[0] = "TFT_Item_RabadonsDeathcap"
        client._full_redraw_needed = True

        obs = fsm.refresh_observation()
        obs.stage = 4
        obs.opponents[0].units = [
            BoardUnitView(10, "TFT19_Kennen", 2, 4, 3, []),
        ]
        obs.opponents[0].alive = True
        obs.opponents[0].is_candidate_opponent = True
        obs.candidate_opponents_mask = 1 << obs.opponents[0].seat_idx

        src_ahri = blue_tile_id(3, 0)  # tile 49
        dst_ahri = blue_tile_id(3, 6)  # tile 55
        src_garen = blue_tile_id(0, 3)  # tile 31
        dst_garen = blue_tile_id(0, 2)  # tile 30

        def fake_rust_solver(req: dict) -> dict:
            self.assertEqual(req["stage"], 4)
            return {
                "best_candidate_idx": 3,
                "baseline_candidate_idx": 0,
                "best_team": req["blue_team"],
                "best_score": 16.5,
                "baseline_score": 10.0,
                "score_gain": 6.5,
                "best_win_rate": 0.75,
                "baseline_win_rate": 0.50,
                "best_expected_hp_delta": 3.5,
                "worst_case_loss_hp": 8.0,
                "minimax_regret": 0.5,
                "active_risk_mode": "ExpectedValue",
                "candidates_generated": 64,
                "candidates_evaluated": 64,
                "total_combats_run": 6144,
                "elapsed_ms": 42.0,
                "per_opponent_stats": [],
                "candidate_rankings": [],
                "move_instructions": [
                    {"src_tile_id": src_ahri, "dst_tile_id": dst_ahri},
                    {"src_tile_id": src_garen, "dst_tile_id": dst_garen},
                ],
                "equip_instructions": [
                    {
                        "item_slot": 0,
                        "item_id": "TFT_Item_RabadonsDeathcap",
                        "dst_tile_id": dst_ahri,
                    }
                ],
            }

        adapter = OnlineSearchPositioningAdapter(
            data_dir=S19_DATA_DIR,
            solver_fn=fake_rust_solver,
        )
        exec_report = adapter.execute_plan(fsm=fsm, obs=obs)
        self.assertEqual(exec_report.plan.used_backend, "injected")
        self.assertEqual(exec_report.actions_attempted, 3)
        self.assertEqual(exec_report.actions_verified, 3)
        self.assertEqual(exec_report.actions_failed, 0)
        self.assertIsNone(exec_report.stopped_early_reason)

        final_obs = exec_report.final_observation
        assert final_obs is not None
        self.assertEqual(client.audit_observation_consistency(final_obs), [])
        ahri_after = final_obs.get_board_unit(dst_ahri)
        garen_after = final_obs.get_board_unit(dst_garen)
        self.assertIsNotNone(ahri_after)
        self.assertIsNotNone(garen_after)
        assert ahri_after is not None and garen_after is not None
        self.assertEqual(ahri_after.champion_id, "TFT19_Ahri")
        self.assertIn("TFT_Item_RabadonsDeathcap", ahri_after.items)
        self.assertEqual(garen_after.champion_id, "TFT19_Garen")

    def test_python_crn_fallback_live_simulation_and_minimax_regret_activation(self) -> None:
        obs_low_hp = _make_base_obs(
            hp=18,
            stage=4,
            items=[ItemSlotView(0, "TFT_Item_JeweledGauntlet", False)],
        )
        adapter = OnlineSearchPositioningAdapter(
            data_dir=S19_DATA_DIR,
            config=SearchAdapterConfig(
                seeds_per_opponent=8,
                max_candidates=6,
                time_budget_ms=500,
                risk_mode="Auto",
                low_hp_threshold=30,
                backend="python_crn",
                python_fallback_max_candidates=6,
                python_fallback_seeds_per_opponent=8,
            ),
        )
        plan = adapter.plan(obs_low_hp)
        self.assertEqual(plan.used_backend, "python_crn")
        self.assertEqual(plan.active_risk_mode, "MinimaxRegret")
        self.assertGreaterEqual(plan.candidates_evaluated, 2)
        self.assertGreater(plan.total_combats_run, 0)
        self.assertGreaterEqual(plan.best_score, plan.baseline_score - 1e-5)

    def test_bridge_runner_opt_in_online_search_ab_zero_desyncs(self) -> None:
        """Compare BridgeRunner baseline (`use_online_search=False`) vs online search (`True`) end-to-end."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            baseline_runner = BridgeRunner(
                data_dir=S19_DATA_DIR,
                use_online_search=False,
                swallowed_click_rate=0.05,
                occlusion_frame_rate=0.02,
                carousel_snipe_enabled=False,
                combat_keyframe_stride=30,
                write_trajectories=False,
            )
            search_runner = BridgeRunner(
                data_dir=S19_DATA_DIR,
                use_online_search=True,
                search_config=SearchAdapterConfig(
                    seeds_per_opponent=8,
                    max_candidates=5,
                    time_budget_ms=200,
                    backend="auto",
                    allow_python_fallback=True,
                    python_fallback_max_candidates=5,
                    python_fallback_seeds_per_opponent=6,
                ),
                swallowed_click_rate=0.05,
                occlusion_frame_rate=0.02,
                carousel_snipe_enabled=False,
                combat_keyframe_stride=30,
                write_trajectories=False,
            )

            base_rep = baseline_runner.run_suite(
                num_games=1,
                out_dir=tmp_dir / "baseline",
                base_seed=202655,
                workers=1,
                verbose=False,
            )
            search_rep = search_runner.run_suite(
                num_games=1,
                out_dir=tmp_dir / "with_search",
                base_seed=202655,
                workers=1,
                verbose=False,
            )

            for label, rep in (("baseline", base_rep), ("with_search", search_rep)):
                self.assertEqual(rep["games_completed"], 1, f"{label} did not finish: {rep['errors']}")
                self.assertEqual(rep["crash_count"], 0, f"{label} crashed: {rep['errors']}")
                self.assertEqual(rep["deadlock_count"], 0)
                self.assertEqual(
                    rep["desync_count"],
                    0,
                    f"{label} desyncs: {rep['sample_mismatches'][:5]}",
                )

            self.assertFalse(base_rep["online_search_stats"]["enabled"])
            self.assertEqual(base_rep["online_search_stats"]["total_searches"], 0)
            self.assertTrue(search_rep["online_search_stats"]["enabled"])
            self.assertGreater(search_rep["online_search_stats"]["total_searches"], 0)

    def test_strict_rust_online_positioning_solver_end_to_end(self) -> None:
        """Wave 3: Strictly verify live Rust `tft_py.OnlinePositioningSolver` (no fallback)."""
        self.assertTrue(
            OnlineSearchPositioningAdapter.has_rust_solver(),
            "Expected rebuilt tft_py.pyd to expose Rust OnlinePositioningSolver!",
        )

        # Exposed frontline Ahri + backline Garen vs strong enemy team (should improve with swaps!)
        exposed_obs = _make_base_obs(
            hp=22,
            stage=4,
            board=[
                BoardUnitView(1, "TFT19_Ahri", 2, 4, 3, ["TFT_Item_BlueBuff", "TFT_Item_JeweledGauntlet"]),
                BoardUnitView(2, "TFT19_Garen", 2, 7, 0, ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"]),
                BoardUnitView(3, "TFT19_Kennen", 2, 7, 6, ["TFT_Item_SunfireCape"]),
                BoardUnitView(4, "TFT19_Jhin", 2, 4, 2, ["TFT_Item_InfinityEdge"]),
            ],
            items=[ItemSlotView(0, "TFT_Item_RabadonsDeathcap", False)],
        )
        rust_adapter = OnlineSearchPositioningAdapter(
            data_dir=S19_DATA_DIR,
            config=SearchAdapterConfig(
                seeds_per_opponent=32,
                max_candidates=64,
                time_budget_ms=200,
                risk_mode="Auto",
                low_hp_threshold=30,
                backend="rust",
                allow_python_fallback=False,
            ),
        )
        plan = rust_adapter.plan(exposed_obs)
        self.assertEqual(plan.used_backend, "rust_solver")
        self.assertIsNone(plan.skipped_reason)
        self.assertEqual(plan.active_risk_mode, "MinimaxRegret")
        self.assertGreaterEqual(plan.candidates_evaluated, 16)
        self.assertGreater(plan.total_combats_run, 256)
        self.assertLess(plan.elapsed_ms, 250.0)
        self.assertGreaterEqual(plan.best_score, plan.baseline_score)
        self.assertGreater(len(plan.actions), 0)

        # High-HP case verifies ExpectedValue mode on strict Rust backend
        high_hp_obs = _make_base_obs(hp=78, stage=4)
        plan_ev = rust_adapter.plan(high_hp_obs)
        self.assertEqual(plan_ev.used_backend, "rust_solver")
        self.assertEqual(plan_ev.active_risk_mode, "ExpectedValue")
        self.assertLess(plan_ev.elapsed_ms, 250.0)

    def test_bridge_runner_strict_rust_search_full_game_zero_desyncs(self) -> None:
        """Wave 3: Full 8-player GUI bridge game strictly using Rust `tft-search` (0 fallback, 0 desyncs)."""
        with tempfile.TemporaryDirectory() as tmp:
            runner = BridgeRunner(
                data_dir=S19_DATA_DIR,
                use_online_search=True,
                search_config=SearchAdapterConfig(
                    seeds_per_opponent=24,
                    max_candidates=64,
                    time_budget_ms=200,
                    risk_mode="Auto",
                    low_hp_threshold=30,
                    backend="rust",
                    allow_python_fallback=False,
                ),
                swallowed_click_rate=0.08,
                occlusion_frame_rate=0.04,
                carousel_snipe_enabled=True,
                combat_keyframe_stride=30,
                write_trajectories=False,
            )
            rep = runner.run_suite(
                num_games=1,
                out_dir=Path(tmp) / "strict_rust_game",
                base_seed=202699,
                workers=1,
                verbose=False,
            )
            self.assertEqual(rep["games_completed"], 1, f"Failed: {rep['errors']}")
            self.assertEqual(rep["crash_count"], 0)
            self.assertEqual(rep["deadlock_count"], 0)
            self.assertEqual(rep["desync_count"], 0, f"Desyncs: {rep['sample_mismatches'][:5]}")
            os_stats = rep["online_search_stats"]
            self.assertTrue(os_stats["enabled"])
            self.assertGreater(os_stats["total_searches"], 3)
            self.assertEqual(set(os_stats["backends"].keys()), {"rust_solver"})
            self.assertLess(os_stats["search_p95_ms"], 220.0)

    def test_s19_live_consumables_virtual_client_and_encoder_parity(self) -> None:
        """Verifies DA_* / TFT_Consumable_* execution in VirtualTftClient + Tiny Duplicator mask parity."""
        from autotft_bridge.virtual_client import UnitEntity

        live_dir = REPO_ROOT / "data" / "s19_live"
        if not live_dir.exists():
            self.skipTest("data/s19_live not present")
        client = VirtualTftClient(data_dir=live_dir, seed=20261210)
        enc = PlayerViewTensorEncoder(live_dir)
        self.assertEqual(enc.vocab_hash, "e300b595cfbc286f")

        client.phase = "prep"
        seat0 = client.seats[0]
        ziggs_tile = blue_tile_id(3, 0)  # row 7, col 0 -> slot 21
        ahri_tile = blue_tile_id(3, 6)   # row 7, col 6 -> slot 27
        u_ziggs = UnitEntity(uid=101, champion_id="DA_Ziggs19", star=1, items=["DA_BlueBuff"])
        u_ahri = UnitEntity(uid=102, champion_id="DA_Ahri19", star=1, items=[])
        seat0.board = {ziggs_tile: u_ziggs, ahri_tile: u_ahri}
        seat0.bench = {}
        seat0.items = {
            0: "DA_Consumable_GoldenItemRemover",
            1: "DA_Reforger",
            2: "TFT_Consumable_ChampionDuplicator_I",
        }
        seat0.modal_choices = []

        # Check Tiny Duplicator (`cost <= 1`) mask allows DA_Ziggs19 (slot 21) and forbids DA_Ahri19 (slot 27)
        obs = client._build_current_observation()
        mask = enc.compute_legal_action_mask(obs)
        slot_ziggs = 3 * 7 + 0  # 21
        slot_ahri = 3 * 7 + 6   # 27
        self.assertEqual(mask[MASK_ITEM_DST_OFFSET + 2 * UNIT_SLOTS + slot_ziggs], 1)
        self.assertEqual(mask[MASK_ITEM_DST_OFFSET + 2 * UNIT_SLOTS + slot_ahri], 0)

        # 1) Tiny Duplicator fails on 4-cost DA_Ahri19, succeeds on 1-cost DA_Ziggs19 -> spawns bench copy
        self.assertFalse(client._apply_item_to_unit(seat0, 2, u_ahri))
        self.assertTrue(client._apply_item_to_unit(seat0, 2, u_ziggs))
        self.assertEqual(len(seat0.bench), 1)
        self.assertEqual(next(iter(seat0.bench.values())).champion_id, "DA_Ziggs19")

        # 2) Golden Item Remover un-equips DA_BlueBuff without equipping itself onto unit.items,
        #    consumes for rest of prep turn, and restores on _enter_round(1)!
        self.assertTrue(client._apply_item_to_unit(seat0, 0, u_ziggs))
        self.assertEqual(u_ziggs.items, [])
        self.assertIn("DA_BlueBuff", seat0.items.values())
        self.assertNotIn("DA_Consumable_GoldenItemRemover", seat0.items.values())

        # 3) Re-equip DA_BlueBuff and reforge via DA_Reforger -> different completed item in inventory!
        bb_slot = next(s for s, iid in seat0.items.items() if iid == "DA_BlueBuff")
        self.assertTrue(client._apply_item_to_unit(seat0, bb_slot, u_ziggs))
        self.assertEqual(u_ziggs.items, ["DA_BlueBuff"])
        ref_slot = next(s for s, iid in seat0.items.items() if iid == "DA_Reforger")
        self.assertTrue(client._apply_item_to_unit(seat0, ref_slot, u_ziggs))
        self.assertEqual(u_ziggs.items, [])
        self.assertNotIn("DA_BlueBuff", seat0.items.values())
        self.assertGreaterEqual(len(seat0.items), 1)

        # 4) Enter next prep round -> Golden Item Remover returns automatically!
        client._enter_round(1)
        self.assertIn("DA_Consumable_GoldenItemRemover", seat0.items.values())


if __name__ == "__main__":
    unittest.main(verbosity=2)
