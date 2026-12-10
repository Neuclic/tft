"""Comprehensive Milestone M5 unit & integration tests for `dual_brain.py` and `dual_brain_runner.py`.

Covers:
1. Exact `DualBrainActionDecoder` bijective round-trip for all 10 `GuiAction` primitives
   under the locked G2 Contract v1 `[2040]` legal action mask + illegal action rejection.
2. Fail-fast G2 `vocab_hash` / `contract_version` / shape mismatch protection at startup,
   plus interop with `EntityTransformerPolicy`-style (`select_action_from_observation`),
   `tft_py.EntityTransformer`-style (`select_action`), and callable policies.
3. Exact `PLAN_v3.0.md` §8.1 30-second 6-window prep latency budget enforcement, synthetic
   violation detection, and `6.0s` hard search trigger handoff.
4. `RankedLadderTracker` official Asymmetric Challenger LP `[+35,+25,+18,+10,-12,-25,-45,-80]`
   and 50-player Challenger Top-10 (`>= 1500 LP`, `rank <= 10`) calculation.
5. Full autonomous multi-game Dual-Brain GUI matches under fault injection verifying:
   - 0 crashes, 0 deadlocks, 0 state desyncs (`audit_observation_consistency` + FSM)
   - Neural macro + CarouselReflexController + AutoScoutMacro + Rust `tft-search` all active
   - §8.1 latency budgets met (`inference < 30ms`, `vision < 15ms`, `capture < 5ms`)
   - Structured export of trajectories, G5 combat truth corpus, Auto-Scout snapshots, and
     High-Regret turns (`obs_vec[2400]` + `mask_vec[2040]`).
6. Live `tft_py.EntityTransformer` & `autotft_rl.model.EntityTransformerPolicy` checkpoint
   + CLI end-to-end integration (runs automatically once Rust `tft-nn` bindings are built).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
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
from autotft_bridge.dual_brain import (  # noqa: E402
    ALL_PREP_WINDOWS,
    DualBrainActionDecoder,
    DualBrainAgent,
    DualBrainConfig,
    HighRegretRecord,
    IllegalMaskedActionError,
    PrepWindowBudgetReport,
    VocabLockMismatchError,
)
from autotft_bridge.dual_brain_runner import (  # noqa: E402
    RankedLadderTracker,
    main as dual_brain_cli_main,
    run_dual_brain_game,
    run_dual_brain_ranked_session,
)
from autotft_bridge.carousel import CarouselReflexController  # noqa: E402
from autotft_bridge.heuristic_bot import HeuristicS19Bot  # noqa: E402
from autotft_bridge.input_fsm import ClosedLoopGuiFsm  # noqa: E402
from autotft_bridge.runner import CHALLENGER_LP_TABLE  # noqa: E402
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
    CONSUMABLE_MAGNETIC_REMOVER,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    PlayerViewTensorEncoder,
)
from autotft_bridge.virtual_client import VirtualTftClient  # noqa: E402
from autotft_bridge.vision import AnchoredVisionParser  # noqa: E402

try:
    import tft_py  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    tft_py = None  # type: ignore[assignment]


def _make_rich_prep_obs(**overrides: object) -> PlayerViewObservation:
    defaults: dict[str, object] = {
        "phase": "prep",
        "stage_round": "4-2",
        "stage": 4,
        "round_num": 2,
        "prep_remaining_sec": 24.0,
        "gold": 42,
        "level": 7,
        "xp_to_next": 28,
        "streak": 3,
        "hp": 68,
        "free_rerolls": 1,
        "shop_locked": False,
        "shop": [
            ShopSlotView(0, "TFT19_Ahri", 4, False),
            ShopSlotView(1, "TFT19_Garen", 1, True),
            ShopSlotView(2, "TFT19_Jhin", 5, False),
            ShopSlotView(3, "TFT19_Kennen", 1, False),
            ShopSlotView(4, None, 0, True),
        ],
        "board": [
            BoardUnitView(
                unit_id=1,
                champion_id="TFT19_Garen",
                star=2,
                row=4,
                col=3,
                items=["TFT_Item_WarmogsArmor"],
            ),
            BoardUnitView(
                unit_id=2,
                champion_id="TFT19_Ahri",
                star=2,
                row=7,
                col=6,
                items=["TFT_Item_BlueBuff", "TFT_Item_BFSword"],
            ),
        ],
        "bench": [
            BoardUnitView(unit_id=3, champion_id="TFT19_Kennen", star=1, row=-1, col=0, items=[]),
            BoardUnitView(unit_id=4, champion_id="TFT19_Sett", star=1, row=-1, col=5, items=[]),
        ],
        "items": [
            ItemSlotView(0, "TFT_Item_BFSword", False),
            ItemSlotView(2, "TFT_Item_SunfireCape", False),
            ItemSlotView(6, CONSUMABLE_MAGNETIC_REMOVER, True),
        ],
        "modal_choices": [],
        "opponents": [
            OpponentScoutView(
                seat_idx=1,
                hp=74,
                alive=True,
                level=7,
                gold_tier=4,
                augments=["TFT19_Augment_HedgeFund"],
                active_traits={"KDA": 3},
                units=[
                    BoardUnitView(10, "TFT19_Ahri", 2, 7, 0, ["TFT_Item_BlueBuff"]),
                    BoardUnitView(11, "TFT19_Garen", 2, 4, 3, ["TFT_Item_WarmogsArmor"]),
                ],
                is_candidate_opponent=True,
            )
        ],
        "loot_orbs": [
            LootOrbView(orb_idx=1, tier="blue", x=420, y=540),
            LootOrbView(orb_idx=5, tier="gold", x=420, y=620),
        ],
        "carousel_entities": [],
        "little_legend_xy": None,
        "candidate_opponents_mask": 1 << 1,
        "active_traits": {"KDA": 3, "Bodyguard": 1},
        "placement_if_done": None,
        "frame_seq": 100,
        "timestamp_monotonic": 10.0,
        "viewed_seat": 0,
        "augments": ["TFT19_Augment_HedgeFund"],
        "occluded": False,
    }
    defaults.update(overrides)
    return PlayerViewObservation(**defaults)  # type: ignore[arg-type]


class _HeuristicBackedDualPolicy:
    """G2-locked duck-typed policy exposing `select_action_from_observation(obs, encoder)`."""

    def __init__(
        self,
        encoder: PlayerViewTensorEncoder,
        model_id: str = "TFT-MockDual-v1",
        vocab_hash: str | None = None,
        patch: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.vocab_hash = encoder.vocab_hash if vocab_hash is None else vocab_hash
        self.patch = encoder.patch if patch is None else patch
        self.contract_version = OBS_CONTRACT_VERSION
        self.obs_shape = (75, 32)
        self.action_mask_len = ACTION_MASK_LEN
        self._bot = HeuristicS19Bot(data_dir=encoder.data_dir)
        self.obs_calls = 0

    def select_action_from_observation(
        self,
        obs: PlayerViewObservation,
        encoder: PlayerViewTensorEncoder,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> tuple[object, dict[str, object]]:
        self.obs_calls += 1
        mask = encoder.compute_legal_action_mask(obs)
        act = self._bot.next_prep_action(obs)
        if not encoder.is_gui_action_legal(obs, act, mask=mask):
            tup, act = DualBrainActionDecoder.fallback_legal_action(obs, mask)
        else:
            tup = DualBrainActionDecoder.encode(act)
        board_strength = sum(u.star * 0.25 for u in obs.board)
        wr = max(0.15, min(0.92, 0.45 + 0.08 * board_strength))
        return act, {
            "action": tup,
            "log_prob": -0.35,
            "value": round(board_strength, 4),
            "entropy": 0.42,
            "winrate_pred": wr,
            "latency_ms": 0.25,
        }


class TestDualBrainActionDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = PlayerViewTensorEncoder(S19_DATA_DIR)

    def test_all_10_gui_action_types_round_trip_under_locked_g2_mask(self) -> None:
        obs = _make_rich_prep_obs()
        mask = self.encoder.compute_legal_action_mask(obs)

        garen_tile = blue_tile_id(0, 3)  # tile 31
        ahri_tile = blue_tile_id(3, 6)  # tile 55
        empty_tile = blue_tile_id(0, 0)  # tile 28

        # 9 open-prep GuiAction primitives (all legal on `obs`)
        open_prep_actions = [
            BuyShopAction(slot=0),
            RefreshShopAction(),
            BuyXpAction(),
            ToggleShopLockAction(),
            SellSlotAction(source_kind="board", index=garen_tile),
            SellSlotAction(source_kind="bench", index=0),
            MoveOrSwapUnitAction("board", garen_tile, "board", empty_tile),
            MoveOrSwapUnitAction("board", garen_tile, "board", ahri_tile),
            MoveOrSwapUnitAction("board", garen_tile, "bench", 1),
            MoveOrSwapUnitAction("bench", 0, "board", empty_tile),
            MoveOrSwapUnitAction("bench", 0, "bench", 5),
            ApplyItemOrConsumableAction(item_slot=0, dst_kind="board", dst_idx=ahri_tile),
            ApplyItemOrConsumableAction(item_slot=2, dst_kind="bench", dst_idx=0),
            ApplyItemOrConsumableAction(item_slot=6, dst_kind="board", dst_idx=garen_tile),
            CollectLootOrbAction(orb_idx=1, x=420, y=540),
            CollectLootOrbAction(orb_idx=5, x=420, y=620),
            EndPrepPhaseAction(),
        ]

        seen_types: set[int] = set()
        for act in open_prep_actions:
            self.assertTrue(
                self.encoder.is_gui_action_legal(obs, act, mask=mask),
                f"Expected legal action: {act!r}",
            )
            tup = DualBrainActionDecoder.encode(act)
            seen_types.add(tup[0])
            self.assertTrue(DualBrainActionDecoder.is_tuple_legal(tup, mask))
            decoded = DualBrainActionDecoder.decode(tup, obs, mask=mask, strict_mask=True)
            self.assertEqual(decoded, act)
            self.assertEqual(DualBrainActionDecoder.encode(decoded), tup)

        # 10th primitive: PickModalChoice under modal exclusivity!
        modal_obs = _make_rich_prep_obs(
            modal_choices=[
                ModalChoiceView(0, "augment", "TFT19_Augment_HedgeFund", "Hedge Fund", True),
                ModalChoiceView(1, "augment", "TFT19_Augment_LevelUp", "Level Up", False),
                ModalChoiceView(2, "augment", "TFT19_Augment_TradeSector", "Trade Sector", True),
            ]
        )
        modal_mask = self.encoder.compute_legal_action_mask(modal_obs)
        for idx in (0, 2):
            m_act = PickModalChoiceAction(index=idx)
            tup = DualBrainActionDecoder.encode(m_act)
            seen_types.add(tup[0])
            self.assertEqual(tup, (ACTION_PICK_MODAL_CHOICE, idx, 0))
            self.assertTrue(DualBrainActionDecoder.is_tuple_legal(tup, modal_mask))
            decoded = DualBrainActionDecoder.decode(tup, modal_obs, mask=modal_mask, strict_mask=True)
            self.assertEqual(decoded, m_act)

        # Verify all 10 G2 action types 0..9 were exercised
        self.assertEqual(seen_types, set(range(10)))

        # Verify EVERY enumerated legal tuple decodes to a legal GuiAction and round-trips!
        all_legal = DualBrainActionDecoder.legal_tuples(mask)
        self.assertGreater(len(all_legal), 50)
        for tup in all_legal:
            act = DualBrainActionDecoder.decode(tup, obs, mask=mask, strict_mask=True)
            self.assertTrue(self.encoder.is_gui_action_legal(obs, act, mask=mask))
            self.assertEqual(DualBrainActionDecoder.encode(act), tup)

    def test_illegal_masked_actions_rejected_strictly(self) -> None:
        obs = _make_rich_prep_obs()
        mask = self.encoder.compute_legal_action_mask(obs)

        illegal_tuples = [
            (ACTION_BUY_SHOP, 1, 0),  # slot 1 already purchased
            (ACTION_BUY_SHOP, 4, 0),  # slot 4 empty
            (ACTION_PICK_MODAL_CHOICE, 0, 0),  # no modal active
            (ACTION_SELL_SLOT, 0, 0),  # empty board tile 28
            (ACTION_MOVE_OR_SWAP_UNIT, 0, 3),  # moving from empty board tile 28
            (ACTION_APPLY_ITEM_OR_CONSUMABLE, 1, 3),  # empty item slot 1
            (ACTION_APPLY_ITEM_OR_CONSUMABLE, 6, 28),  # MagneticRemover on itemless bench unit
            (ACTION_COLLECT_LOOT_ORB, 0, 0),  # orb 0 not present
        ]
        for bad in illegal_tuples:
            self.assertFalse(DualBrainActionDecoder.is_tuple_legal(bad, mask), f"Should be illegal: {bad}")
            with self.assertRaises(IllegalMaskedActionError):
                DualBrainActionDecoder.decode(bad, obs, mask=mask, strict_mask=True)

        # During modal, EndPrepPhase must be illegal and fallback picks legal modal choice!
        modal_obs = _make_rich_prep_obs(
            modal_choices=[
                ModalChoiceView(2, "augment", "TFT19_Augment_HedgeFund", "Hedge Fund", True),
            ]
        )
        modal_mask = self.encoder.compute_legal_action_mask(modal_obs)
        with self.assertRaises(IllegalMaskedActionError):
            DualBrainActionDecoder.decode((ACTION_END_PREP_PHASE, 0, 0), modal_obs, mask=modal_mask)
        fb_tup, fb_act = DualBrainActionDecoder.fallback_legal_action(modal_obs, modal_mask)
        self.assertEqual(fb_tup, (ACTION_PICK_MODAL_CHOICE, 2, 0))
        self.assertEqual(fb_act, PickModalChoiceAction(index=2))


class TestVocabHashLockAndPolicyAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = PlayerViewTensorEncoder(S19_DATA_DIR)

    def test_fail_fast_vocab_hash_and_contract_mismatch(self) -> None:
        # 1. Wrong vocab_hash -> immediate VocabLockMismatchError
        bad_hash_policy = _HeuristicBackedDualPolicy(self.encoder, vocab_hash="deadbeef00000000")
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=bad_hash_policy, encoder=self.encoder)

        # 2. Empty vocab_hash on a policy with vocab_hash attribute -> fail-fast
        empty_hash_policy = _HeuristicBackedDualPolicy(self.encoder, vocab_hash="")
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=empty_hash_policy, encoder=self.encoder)

        # 3. Wrong contract_version -> fail-fast
        bad_ver_policy = _HeuristicBackedDualPolicy(self.encoder)
        bad_ver_policy.contract_version = 2
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=bad_ver_policy, encoder=self.encoder)

        # 4. Wrong obs_shape -> fail-fast
        bad_shape_policy = _HeuristicBackedDualPolicy(self.encoder)
        bad_shape_policy.obs_shape = (64, 32)
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=bad_shape_policy, encoder=self.encoder)

        # 5. Wrong action_mask_len -> fail-fast
        bad_mask_policy = _HeuristicBackedDualPolicy(self.encoder)
        bad_mask_policy.action_mask_len = 1024
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=bad_mask_policy, encoder=self.encoder)

        # 6. Matching locked hash -> succeeds!
        good_policy = _HeuristicBackedDualPolicy(self.encoder)
        agent = DualBrainAgent(policy=good_policy, encoder=self.encoder)
        self.assertTrue(agent.contract_verification["locked"])
        self.assertEqual(agent.vocab_hash, "2dd7d2bc34c1accd")

    def test_duck_typed_policies_and_anti_oscillation_guards(self) -> None:
        obs = _make_rich_prep_obs()

        # Callable-only policy returning an illegal tuple -> cleanly falls back to legal EndPrepPhase!
        def _broken_callable(_obs_vec: object, _mask_vec: object) -> tuple[int, int, int]:
            return (ACTION_BUY_SHOP, 4, 0)  # empty slot 4 -> illegal!

        agent_fb = DualBrainAgent(policy=_broken_callable, encoder=self.encoder)
        dec = agent_fb.select_macro_step(obs)
        self.assertTrue(dec.used_fallback)
        self.assertEqual(dec.action, EndPrepPhaseAction())

        # Anti-oscillation guard: ToggleShopLock allowed at most once per round
        class _LockSpammer:
            vocab_hash = self.encoder.vocab_hash
            patch = self.encoder.patch
            model_id = "lock_spammer"

            def select_action(self, obs_vec: object, mask_vec: object, **_kw: object) -> dict[str, object]:
                if mask_vec[ACTION_TOGGLE_SHOP_LOCK] == 1:  # type: ignore[index]
                    return {"action": (ACTION_TOGGLE_SHOP_LOCK, 0, 0), "value": 0.0, "winrate_pred": 0.5}
                return {"action": (ACTION_END_PREP_PHASE, 0, 0), "value": 0.0, "winrate_pred": 0.5}

        agent_lock = DualBrainAgent(
            policy=_LockSpammer(),
            encoder=self.encoder,
            config=DualBrainConfig(data_dir=S19_DATA_DIR, max_shop_lock_toggles_per_round=1),
        )
        d1 = agent_lock.select_macro_step(obs)
        d2 = agent_lock.select_macro_step(obs)
        self.assertEqual(d1.action, ToggleShopLockAction())
        self.assertEqual(d2.action, EndPrepPhaseAction())

    def test_board_to_board_suppression_when_online_search_enabled(self) -> None:
        obs = _make_rich_prep_obs()
        raw_mask = self.encoder.compute_legal_action_mask(obs)
        garen_slot = blue_tile_id(0, 3) - 28  # 3 (board)
        empty_board_slot = 0  # tile 28 (board)
        bench_slot_0 = 28 + 0  # bench 0 (Kennen)

        # Raw G2 mask permits BOTH board->board and bench->board
        self.assertTrue(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, garen_slot, empty_board_slot), raw_mask
            )
        )
        self.assertTrue(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, empty_board_slot), raw_mask
            )
        )

        # Policy that prefers board->board if legal, else bench->board, else EndPrepPhase
        class _BoardShufflePreferPolicy:
            vocab_hash = self.encoder.vocab_hash
            patch = self.encoder.patch
            model_id = "shuffle_prefer"

            def select_action(self, obs_vec: object, mask_vec: object, **_kw: object) -> dict[str, object]:
                b2b = (ACTION_MOVE_OR_SWAP_UNIT, garen_slot, empty_board_slot)
                bn2b = (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, empty_board_slot)
                if DualBrainActionDecoder.is_tuple_legal(b2b, mask_vec):  # type: ignore[arg-type]
                    return {"action": b2b, "value": 0.0, "winrate_pred": 0.5}
                if DualBrainActionDecoder.is_tuple_legal(bn2b, mask_vec):  # type: ignore[arg-type]
                    return {"action": bn2b, "value": 0.0, "winrate_pred": 0.5}
                return {"action": (ACTION_END_PREP_PHASE, 0, 0), "value": 0.0, "winrate_pred": 0.5}

        # With enable_online_search=True -> board->board suppressed, bench->board deploy STILL 100% legal!
        agent_search = DualBrainAgent(
            policy=_BoardShufflePreferPolicy(),
            encoder=self.encoder,
            config=DualBrainConfig(
                data_dir=S19_DATA_DIR,
                enable_online_search=True,
                suppress_board_to_board_in_macro=True,
            ),
        )
        eff_mask, modified = agent_search._apply_round_safety_mask(raw_mask)
        self.assertTrue(modified)
        self.assertFalse(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, garen_slot, empty_board_slot), eff_mask
            )
        )
        self.assertTrue(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, empty_board_slot), eff_mask
            )
        )
        self.assertTrue(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, garen_slot), eff_mask
            )
        )
        dec_s = agent_search.select_macro_step(obs)
        self.assertEqual(
            dec_s.action,
            MoveOrSwapUnitAction("bench", 0, "board", blue_tile_id(0, 0)),
        )

        # Both the same pair (self-inverse swap) AND its reverse are suppressed for the rest of the round!
        eff_after, _ = agent_search._apply_round_safety_mask(raw_mask)
        self.assertFalse(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, empty_board_slot), eff_after
            )
        )
        self.assertFalse(
            DualBrainActionDecoder.is_tuple_legal(
                (ACTION_MOVE_OR_SWAP_UNIT, empty_board_slot, bench_slot_0), eff_after
            )
        )

        # Explicitly verify occupied-slot self-inverse swap ping-pong cannot repeat (e.g. bench[0] <-> board[31])
        class _OccupiedSwapPingPongPolicy:
            vocab_hash = self.encoder.vocab_hash
            patch = self.encoder.patch
            model_id = "swap_ping_pong"

            def select_action(self, obs_vec: object, mask_vec: object, **_kw: object) -> dict[str, object]:
                s1 = (ACTION_MOVE_OR_SWAP_UNIT, bench_slot_0, garen_slot)
                s2 = (ACTION_MOVE_OR_SWAP_UNIT, garen_slot, bench_slot_0)
                if DualBrainActionDecoder.is_tuple_legal(s1, mask_vec):  # type: ignore[arg-type]
                    return {"action": s1, "value": 0.0, "winrate_pred": 0.5}
                if DualBrainActionDecoder.is_tuple_legal(s2, mask_vec):  # type: ignore[arg-type]
                    return {"action": s2, "value": 0.0, "winrate_pred": 0.5}
                return {"action": (ACTION_END_PREP_PHASE, 0, 0), "value": 0.0, "winrate_pred": 0.5}

        agent_pp = DualBrainAgent(
            policy=_OccupiedSwapPingPongPolicy(),
            encoder=self.encoder,
            config=DualBrainConfig(data_dir=S19_DATA_DIR, enable_online_search=True),
        )
        pp1 = agent_pp.select_macro_step(obs)
        pp2 = agent_pp.select_macro_step(obs)
        self.assertEqual(pp1.action, MoveOrSwapUnitAction("bench", 0, "board", blue_tile_id(0, 3)))
        self.assertEqual(pp2.action, EndPrepPhaseAction())

        # With enable_online_search=False -> board->board stays legal for pure-neural positioning!
        agent_nosearch = DualBrainAgent(
            policy=_BoardShufflePreferPolicy(),
            encoder=self.encoder,
            config=DualBrainConfig(data_dir=S19_DATA_DIR, enable_online_search=False),
        )
        dec_ns = agent_nosearch.select_macro_step(obs)
        self.assertEqual(
            dec_ns.action,
            MoveOrSwapUnitAction("board", blue_tile_id(0, 3), "board", blue_tile_id(0, 0)),
        )

    def test_virtual_client_calibrated_level_curve_and_ai_survivors(self) -> None:
        client = VirtualTftClient(
            seed=2026,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.0,
            occlusion_frame_rate=0.0,
            carousel_snipe_enabled=False,
        )
        # Advance to Stage 2-1 and verify realistic Level 4 curve (not all 7 AIs rushing Level 5!)
        idx_2_1 = next(i for i, sp in enumerate(client.data.timeline) if sp.stage_round == "2-1")
        for s in client.seats[1:]:
            s.level = 3
            s.gold = 24
        client._enter_round(idx_2_1)
        ai_levels_2_1 = [s.level for s in client.seats[1:]]
        self.assertTrue(all(lvl <= 4 for lvl in ai_levels_2_1), f"AI rushed >lvl4 on 2-1: {ai_levels_2_1}")

        # Verify calibrated AI-vs-AI Lanchester survivor damage is realistic across equal-strength boards
        seat_a, seat_b = client.seats[1], client.seats[2]
        # Give both 6-unit boards and check mean HP loss over 40 simulated fights
        hp_losses: list[int] = []
        base_dmg = client.data.stage_base_damage(4)
        for _ in range(40):
            seat_a.hp = 100
            seat_b.hp = 100
            client._resolve_ai_vs_ai_pair(seat_a, seat_b, b_is_ghost=False, stage=4, base_dmg=base_dmg)
            loss = (100 - seat_a.hp) + (100 - seat_b.hp)
            hp_losses.append(loss)
        mean_surv = (sum(hp_losses) / len(hp_losses) - base_dmg) / 2.0
        # Real tft_py mean survivor ratio is ~0.68 of board size; on 4-unit Stage 2-1 boards expect ~2.2-3.5 surv
        self.assertGreaterEqual(mean_surv, 2.0)


class TestPrepWindowBudgetEnforcement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = PlayerViewTensorEncoder(S19_DATA_DIR)

    def test_six_window_budget_compliance_and_violation_detection(self) -> None:
        cfg = DualBrainConfig(data_dir=S19_DATA_DIR)
        self.assertAlmostEqual(cfg.orbs_modals_budget_ms, 1500.0)
        self.assertAlmostEqual(cfg.macro_budget_ms, 18000.0)
        self.assertAlmostEqual(cfg.scout_budget_ms, 1500.0)
        self.assertAlmostEqual(cfg.search_budget_ms, 300.0)
        self.assertAlmostEqual(cfg.positioning_budget_ms, 5200.0)
        self.assertAlmostEqual(cfg.safety_buffer_ms, 3500.0)

        # Clean compliant round across all 6 windows
        ok_rep = PrepWindowBudgetReport(
            stage_round="4-2",
            orbs_modals_ms=120.0,
            orbs_modals_steps=2,
            orbs_modals_max_frame_ms=40.0,
            macro_ms=4200.0,
            macro_steps=18,
            macro_vision_mean_ms=4.5,
            macro_vision_max_ms=9.0,
            macro_inference_mean_ms=2.1,
            macro_inference_max_ms=8.5,
            macro_readback_mean_ms=65.0,
            macro_readback_max_ms=120.0,
            scout_ms=630.0,
            scout_opponents_count=7,
            scout_returned_home=True,
            search_ms=115.0,
            search_backend="rust_solver",
            search_combats_run=7680,
            search_score_gain=1.45,
            positioning_ms=1600.0,
            positioning_swaps=4,
            positioning_equips=0,
        )
        self.assertTrue(ok_rep.evaluate_compliance(cfg))
        self.assertEqual(set(ok_rep.window_compliance.keys()), set(ALL_PREP_WINDOWS))
        self.assertTrue(all(ok_rep.window_compliance.values()))
        self.assertGreater(ok_rep.remaining_buffer_ms, 3500.0)
        self.assertEqual(ok_rep.violations, [])

        # Violation: inference >= 30ms AND buffer breached (< 3.5s)
        bad_rep = PrepWindowBudgetReport(
            stage_round="5-1",
            orbs_modals_ms=1600.0,
            orbs_modals_max_frame_ms=180.0,
            macro_ms=19000.0,
            macro_vision_mean_ms=16.0,
            macro_inference_max_ms=34.0,
            macro_readback_mean_ms=190.0,
            scout_ms=1700.0,
            scout_opponents_count=7,
            scout_returned_home=False,
            search_ms=350.0,
            positioning_ms=5500.0,
        )
        self.assertFalse(bad_rep.evaluate_compliance(cfg))
        self.assertEqual(len(bad_rep.violations), 6)
        self.assertFalse(any(bad_rep.window_compliance.values()))

    def test_hard_search_trigger_at_6s_remaining_stops_macro(self) -> None:
        client = VirtualTftClient(
            seed=2026,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.0,
            occlusion_frame_rate=0.0,
        )
        # Exit 1-1 carousel cleanly via CarouselReflexController into 1-2 prep
        parser = AnchoredVisionParser(registry=client.registry)
        carousel = CarouselReflexController(
            input_backend=client,
            registry=client.registry,
            little_legend_speed_px_per_sec=440.0,
            default_omega_rad_per_sec=0.52,
        )
        for _ in range(180):
            o = parser.parse(client.capture())
            if o.phase == "prep":
                break
            carousel.step(o)
        client.prep_remaining_sec = 5.5  # <= 6.0s hard search trigger!
        client._full_redraw_needed = True

        fsm = ClosedLoopGuiFsm(
            capture=client,
            input_backend=client,
            parser=parser,
            readback_window_sec=0.0,
            poll_interval_sec=0.0,
            retry_backoff_sec=0.0,
            drag_duration_sec=0.0,
        )
        obs = fsm.refresh_observation()
        self.assertEqual(obs.phase, "prep")
        self.assertLessEqual(obs.prep_remaining_sec, 6.0)

        policy = _HeuristicBackedDualPolicy(self.encoder)
        agent = DualBrainAgent(
            policy=policy,
            encoder=self.encoder,
            config=DualBrainConfig(
                data_dir=S19_DATA_DIR,
                enable_auto_scout=False,
                enable_online_search=False,
                prioritize_orbs_in_window1=False,
            ),
        )
        prep_res = agent.run_prep_phase(fsm=fsm, initial_obs=obs)
        self.assertEqual(prep_res.budget_report.end_prep_trigger, "hard_search_trigger")
        self.assertEqual(prep_res.budget_report.macro_steps, 0)
        self.assertTrue(prep_res.budget_report.within_all_budgets)

    def test_macro_window_timeout_cutoff_via_clock_fn(self) -> None:
        client = VirtualTftClient(
            seed=2027,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.0,
            occlusion_frame_rate=0.0,
        )
        parser = AnchoredVisionParser(registry=client.registry)
        carousel = CarouselReflexController(
            input_backend=client,
            registry=client.registry,
            little_legend_speed_px_per_sec=440.0,
            default_omega_rad_per_sec=0.52,
        )
        for _ in range(180):
            o = parser.parse(client.capture())
            if o.phase == "prep":
                break
            carousel.step(o)
        fsm = ClosedLoopGuiFsm(
            capture=client,
            input_backend=client,
            parser=parser,
            readback_window_sec=0.0,
            poll_interval_sec=0.0,
            retry_backoff_sec=0.0,
            drag_duration_sec=0.0,
        )
        obs = fsm.refresh_observation()
        self.assertEqual(obs.phase, "prep")

        # Synthetic clock advances past 19.5s right as macro loop begins
        ticks = iter([0.0, 0.0, 0.01, 0.01, 19.6, 19.6, 19.6, 19.6, 19.6])

        def _fake_clock() -> float:
            return next(ticks, 19.6)

        policy = _HeuristicBackedDualPolicy(self.encoder)
        agent = DualBrainAgent(
            policy=policy,
            encoder=self.encoder,
            config=DualBrainConfig(
                data_dir=S19_DATA_DIR,
                enable_auto_scout=False,
                enable_online_search=False,
                prioritize_orbs_in_window1=False,
            ),
        )
        prep_res = agent.run_prep_phase(fsm=fsm, initial_obs=obs, clock_fn=_fake_clock)
        self.assertEqual(prep_res.budget_report.end_prep_trigger, "macro_window_timeout")
        self.assertEqual(prep_res.budget_report.macro_steps, 0)


class TestRankedLadderTracker(unittest.TestCase):
    def test_challenger_asymmetric_lp_and_top10_leaderboard(self) -> None:
        self.assertEqual(CHALLENGER_LP_TABLE, (35.0, 25.0, 18.0, 10.0, -12.0, -25.0, -45.0, -80.0))
        tracker = RankedLadderTracker(
            initial_lp=1350.0,
            leaderboard_size=50,
            top10_threshold_lp=1500.0,
            seed=2026,
        )
        self.assertFalse(tracker.is_top10_challenger)
        self.assertGreater(tracker.server_rank, 10)
        self.assertEqual(len(tracker.leaderboard(top_n=60)), 50)

        # Climb via 6 consecutive Top-2 finishes: 3x 1st (+105) + 3x 2nd (+75) = +180 -> 1530 LP!
        for idx, pl in enumerate([1, 2, 1, 2, 1, 2]):
            step = tracker.record_game(pl, game_id=idx, model_id="TFT-A2")
            self.assertEqual(step["lp_delta"], CHALLENGER_LP_TABLE[pl - 1])

        summary = tracker.summary()
        self.assertAlmostEqual(summary["current_lp"], 1530.0)
        self.assertAlmostEqual(summary["peak_lp"], 1530.0)
        self.assertAlmostEqual(summary["lp_gain_total"], 180.0)
        self.assertEqual(summary["games_played"], 6)
        self.assertAlmostEqual(summary["top4_rate"], 1.0)
        self.assertAlmostEqual(summary["win_rate"], 0.5)
        self.assertAlmostEqual(summary["avg_placement"], 1.5)
        self.assertLessEqual(summary["server_rank"], 10)
        self.assertTrue(summary["is_top10_challenger"])
        self.assertTrue(summary["peak_is_top10_challenger"])

        # Severe asymmetric 8th place penalty (-80 LP -> 1450 LP) drops out of Top 10 while peak stays preserved!
        tracker.record_game(8, game_id=6, model_id="TFT-A2")
        self.assertAlmostEqual(tracker.current_lp, 1450.0)
        self.assertFalse(tracker.is_top10_challenger)
        self.assertGreater(tracker.server_rank, 10)
        self.assertTrue(tracker.peak_is_top10_challenger)
        self.assertAlmostEqual(tracker.peak_lp, 1530.0)

        # Serialization round-trip
        rt = RankedLadderTracker.from_dict(tracker.to_dict())
        self.assertEqual(rt.summary(), tracker.summary())


class TestAutonomousDualBrainMatchesAndExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = PlayerViewTensorEncoder(S19_DATA_DIR)

    def test_multi_game_autonomous_dual_brain_session_and_exports(self) -> None:
        policy = _HeuristicBackedDualPolicy(self.encoder, model_id="TFT-M5-TestPolicy")
        cfg = DualBrainConfig(
            data_dir=S19_DATA_DIR,
            enable_auto_scout=True,
            enable_online_search=True,
            high_regret_hp_loss_threshold=8,
        )

        with tempfile.TemporaryDirectory() as tmp:
            report = run_dual_brain_ranked_session(
                policy_or_checkpoint=policy,
                num_games=3,
                out_dir=tmp,
                base_seed=2026,
                data_dir=S19_DATA_DIR,
                config=cfg,
                initial_lp=1350.0,
                swallowed_click_rate=0.08,
                occlusion_frame_rate=0.04,
                carousel_snipe_enabled=True,
                write_trajectories=True,
                verbose=False,
            )

            self.assertTrue(report["passed"], f"Session failed: errors={report['errors']}, budget={report['prep_budget_stats']}")
            self.assertEqual(report["games_completed"], 3)
            self.assertEqual(report["crash_count"], 0)
            self.assertEqual(report["deadlock_count"], 0)
            self.assertEqual(report["desync_count"], 0)
            self.assertEqual(report["audit_mismatch_count"], 0)
            self.assertEqual(report["fsm_desync_count"], 0)

            # All Dual-Brain subsystems genuinely executed
            self.assertGreater(report["fsm_stats"]["macro_steps_total"], 20)
            self.assertGreater(report["carousel_stats"]["total_carousels"], 0)
            self.assertGreater(report["auto_scout_stats"]["total_scouts"], 0)
            self.assertAlmostEqual(report["auto_scout_stats"]["returned_home_rate"], 1.0)
            self.assertGreater(report["online_search_stats"]["total_searches"], 0)
            self.assertGreater(report["combat_winrate_stats"]["total_combats_recorded"], 0)

            # §8.1 prep budget & latency SLAs
            self.assertTrue(report["prep_budget_stats"]["all_windows_within_budget"])
            self.assertLess(report["inference_latency"]["mean_ms"], 25.0)
            self.assertLess(report["inference_latency"]["p95_ms"], 30.0)
            self.assertLess(report["vision_latency"]["mean_ms"], 15.0)
            self.assertLess(report["capture_latency"]["mean_ms"], 5.0)

            # Verify exported artifacts on disk
            artifacts = report["artifacts"]
            for key in (
                "report_path",
                "combat_truth_corpus_path",
                "auto_scout_snapshots_path",
                "high_regret_turns_path",
                "prep_budget_telemetry_path",
                "ranked_ladder_report_path",
            ):
                p = Path(artifacts[key])
                self.assertTrue(p.exists(), f"Missing exported artifact {key}: {p}")

            # Verify trajectory JSONL M3 schema parity
            traj0 = Path(artifacts["trajectories_dir"]) / "game_0000.jsonl"
            self.assertTrue(traj0.exists())
            traj_types = {
                json.loads(line)["record_type"]
                for line in traj0.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            self.assertTrue({"carousel", "prep_step", "auto_scout", "combat", "game_end"}.issubset(traj_types))

            # Verify Auto-Scout snapshots JSONL structure (for OpponentAgent)
            scout_lines = [
                json.loads(line)
                for line in Path(artifacts["auto_scout_snapshots_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(scout_lines), 0)
            sample_snap = scout_lines[0]
            self.assertEqual(sample_snap["record_type"], "auto_scout_snapshot")
            self.assertGreater(len(sample_snap["opponents"]), 0)
            self.assertIn("units", sample_snap["opponents"][0])

            # Verify High-Regret turns JSONL structure (for TrainingAgent)
            hr_lines = [
                json.loads(line)
                for line in Path(artifacts["high_regret_turns_path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(hr_lines), 0, "Expected at least 1 HighRegretRecord across 3 full games")
            sample_hr = hr_lines[0]
            self.assertEqual(len(sample_hr["obs_vec"]), OBS_FLAT_LEN)
            self.assertEqual(len(sample_hr["mask_vec"]), ACTION_MASK_LEN)
            self.assertEqual(len(sample_hr["last_action_tuple"]), 3)
            self.assertIn(sample_hr["final_placement"], range(1, 9))
            self.assertEqual(sample_hr["vocab_hash"], self.encoder.vocab_hash)
            self.assertGreater(sample_hr["regret_score"], 0.0)

            # Verify RankedLadderTracker recorded all 3 games
            self.assertEqual(report["ranked_ladder"]["games_played"], 3)

    def test_high_regret_record_explicit_trigger(self) -> None:
        policy = _HeuristicBackedDualPolicy(self.encoder)
        agent = DualBrainAgent(
            policy=policy,
            encoder=self.encoder,
            config=DualBrainConfig(data_dir=S19_DATA_DIR, high_regret_hp_loss_threshold=10),
        )
        agent.reset_game(game_id=7, seed=999)
        obs = _make_rich_prep_obs(hp=40)
        obs_vec = self.encoder.encode_observation(obs, self_seat=0)
        mask_vec = self.encoder.compute_legal_action_mask(obs)
        agent._last_pre_combat_snapshot = {
            "stage_round": "4-2",
            "stage": 4,
            "round_num": 2,
            "hp_before": 40,
            "predicted_value": 1.5,
            "predicted_winrate": 0.78,
            "public_view": self.encoder.observation_to_public_view_dict(obs, self_seat=0),
            "obs_vec": list(obs_vec),
            "mask_vec": list(mask_vec),
            "last_action_tuple": (ACTION_END_PREP_PHASE, 0, 0),
            "last_action_dict": {"action_type": "EndPrepPhase"},
            "candidate_opponents_mask": obs.candidate_opponents_mask,
        }

        # Minor win -> no high regret
        self.assertIsNone(
            agent.record_combat_outcome("4-2", 4, 2, hp_before=40, hp_after=40, winner="Blue", opponent_seat=1)
        )
        # Heavy -18 HP loss with high predicted winrate -> HighRegretRecord emitted!
        rec = agent.record_combat_outcome("4-2", 4, 2, hp_before=40, hp_after=22, winner="Red", opponent_seat=1)
        self.assertIsInstance(rec, HighRegretRecord)
        assert rec is not None
        self.assertEqual(rec.hp_delta, -18)
        self.assertIn("severe_hp_loss", rec.reason)
        self.assertIn("value_surprise", rec.reason)
        agent.finalize_game_high_regret(5)
        self.assertEqual(rec.final_placement, 5)
        payload = rec.to_dict()
        self.assertEqual(len(payload["obs_vec"]), OBS_FLAT_LEN)
        self.assertEqual(len(payload["mask_vec"]), ACTION_MASK_LEN)

    @unittest.skipUnless(
        tft_py is not None and hasattr(tft_py, "EntityTransformer"),
        "Requires compiled M5 tft_py.EntityTransformer extension",
    )
    def test_live_rust_entity_transformer_and_cli_integration(self) -> None:
        # 1. Direct `tft_py.EntityTransformer` G2 lock & live GUI game
        bad_nn = tft_py.EntityTransformer(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_dim=128,
            seed=2026,
            vocab_hash="0000000000000000",
            patch="19.1b",
        )
        with self.assertRaises(VocabLockMismatchError):
            DualBrainAgent(policy=bad_nn, encoder=self.encoder)

        live_nn = tft_py.EntityTransformer(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_dim=128,
            seed=2026,
            vocab_hash=self.encoder.vocab_hash,
            patch=self.encoder.patch,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "live_nn_ckpt.json"
            live_nn.save_checkpoint(str(ckpt_path), json.dumps({"model_id": "TFT-LiveNN-Test"}))

            # Run 1 complete game directly via `run_dual_brain_game` with `tft_py.EntityTransformer`
            gres = run_dual_brain_game(
                game_id=0,
                seed=2026,
                out_dir=Path(tmp) / "direct_game",
                policy=live_nn,
                data_dir=S19_DATA_DIR,
                swallowed_click_rate=0.08,
                occlusion_frame_rate=0.04,
            )
            self.assertTrue(gres.completed, f"Direct live NN game error: {gres.error}")
            self.assertIsNone(gres.error)
            self.assertEqual(len(gres.audit_mismatches), 0)
            self.assertEqual(gres.fsm_desyncs, 0)
            self.assertGreater(len(gres.inference_latencies_ms), 0)
            self.assertLess(sum(gres.inference_latencies_ms) / len(gres.inference_latencies_ms), 25.0)

            # Run CLI `--checkpoint` end-to-end (tests `EntityTransformerPolicy.load_checkpoint` / `tft_py` loader)
            cli_out = Path(tmp) / "cli_out"
            rc = dual_brain_cli_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--games",
                    "2",
                    "--out-dir",
                    str(cli_out),
                    "--seed",
                    "2026",
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            cli_rep = json.loads((cli_out / "dual_brain_session_report.json").read_text(encoding="utf-8"))
            self.assertTrue(cli_rep["passed"])
            self.assertEqual(cli_rep["games_completed"], 2)
            self.assertEqual(cli_rep["desync_count"], 0)
            self.assertLess(cli_rep["inference_latency"]["mean_ms"], 25.0)
            self.assertLess(cli_rep["inference_latency"]["p95_ms"], 30.0)

    @unittest.skipUnless(
        tft_py is not None and hasattr(tft_py, "EntityTransformer"),
        "Requires compiled M5 tft_py.EntityTransformer extension",
    )
    def test_live_autotft_rl_entity_transformer_policy_and_high_regret_interop(self) -> None:
        from autotft_rl.league import HighRegretBuffer  # type: ignore[import-not-found]
        from autotft_rl.model import EntityTransformerPolicy  # type: ignore[import-not-found]

        policy = EntityTransformerPolicy.for_datapack(S19_DATA_DIR, model_id="TFT-A0-BridgeTest")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tft_a0_bridge.json"
            policy.save_checkpoint(ckpt_path)

            session_dir = Path(tmp) / "session"
            rep = run_dual_brain_ranked_session(
                policy_or_checkpoint=ckpt_path,
                num_games=2,
                out_dir=session_dir,
                base_seed=2026,
                data_dir=S19_DATA_DIR,
                config=DualBrainConfig(data_dir=S19_DATA_DIR, high_regret_hp_loss_threshold=8),
                verbose=False,
            )
            self.assertTrue(rep["passed"], f"Live EntityTransformerPolicy session failed: {rep['errors']}")
            self.assertEqual(rep["model_id"], "TFT-A0-BridgeTest")
            self.assertEqual(rep["vocab_hash"], self.encoder.vocab_hash)
            self.assertEqual(rep["games_completed"], 2)
            self.assertEqual(rep["desync_count"], 0)
            self.assertEqual(rep["crash_count"], 0)
            self.assertEqual(rep["deadlock_count"], 0)
            self.assertTrue(rep["prep_budget_stats"]["all_windows_within_budget"])
            self.assertLess(rep["inference_latency"]["mean_ms"], 25.0)
            self.assertLess(rep["inference_latency"]["p95_ms"], 30.0)

            # Verify exported High-Regret JSONL ingests cleanly into autotft_rl HighRegretBuffer!
            hr_path = Path(rep["artifacts"]["high_regret_turns_path"])
            hr_rows = [
                json.loads(line)
                for line in hr_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(hr_rows), 0)
            buf = HighRegretBuffer(max_size=128)
            added = buf.ingest_external_records(hr_rows)
            self.assertEqual(added, len(hr_rows))
            self.assertEqual(len(buf), len(hr_rows))


if __name__ == "__main__":
    unittest.main()
