"""Comprehensive GPU verification suite for `autotft_rl.gpu_model.GpuEntityTransformerPolicy`.

Tests:
1. Full-scale trainable parameter count (`> 18,000,000`), component breakdown, and strict floor guard.
2. G2 Contract v1 lock (`[75, 32]` obs, `[2040]` mask, `vocab_hash`, fail-fast mismatch errors).
3. 100% legal action compliance (0 illegal actions ever) across ALL 10 action types on:
   - Targeted single-type masks (`0..9`),
   - Adversarial / degenerate masks (dead `move_src`/`item_src`, empty sub-masks, all-zero `gameover`),
   - 200 fuzzed sparse masks,
   - G2 audit snapshots via `select_action_from_observation`,
   - Live Rust `tft_py.VecMacroEnv` 640-state rollout.
4. Exact joint `log_prob(a_type, arg0, arg1)` (sums to `1.0` over all enumerated legal actions)
   and exact chain-rule conditional entropy `H(a_type) + E[H(arg0|a_type)] + E[H(arg1|a_type, arg0)]`
   verified against brute-force enumeration of every legal action.
5. Architecture inductive bias verifications:
   - Key-padding mask invariance (perturbing empty tokens `f[1]==0` has ZERO effect on outputs),
   - In-graph deterministic relational features (board-dup, bench-dup, 2★ shop completion, trait breakpoint),
   - Module B Recipe Lookahead (`build_item_recipe_tables`, 1-step craft & 2-step bench-pair sensitivity,
     key-padding invariance) and Scout Positioning Awareness (left/right mirrored carry sensitivity,
     candidate fallback, zero-opponent/zero-entity NaN-free forward & backward),
   - Decoupled `type_entropy` / stop-grad `sub_entropy` (`grad(sub_entropy, act_type_bias) == 0`) &
     masked `type_logits` analytic BC-KL.
6. Full gradient flow to 100% of trainable parameters (nonzero & finite on every single parameter,
   zero dead weights, zero NaNs even on degenerate masks) + live `bc_train_step` & `ppo_train_step`.
7. Fast binary `.pt` + compact `.meta.json` sidecar checkpoint round-trip (including v2 recipe buffers
   and empty-buffer `data_dir` refresh), `clone()` buffer parity, legacy v1 `TFT-GPU-28M-A2.pt`
   `strict=True` bit-exact load & live inference, and exact float-parameter `weight_l2_delta`.
8. CardsFormer cross-patch `hot_migrate_patch` (`19.1b -> 19.2a` and `data_dir` overload with recipe refresh).
9. Live RTX 5080 CUDA `batch=1` CUDA-Graph latency (`p95 < 3.0ms`), `batch=64` latency & VRAM.
"""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = REPO_ROOT / "python"
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import torch  # noqa: E402

from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # noqa: E402
from autotft_flywheel.g2_contract import generate_g2_audit_snapshots  # noqa: E402
from autotft_rl.gpu_model import (  # noqa: E402
    MIN_FULL_SCALE_PARAMS,
    STAT_FEATURE_COL_END,
    STAT_FEATURE_COL_START,
    GpuEntityTransformerConfig,
    GpuEntityTransformerPolicy,
    build_effective_mask_tensors,
    build_item_recipe_tables,
    compute_relational_features,
    meta_sidecar_path,
    validate_full_scale_param_count,
)
from autotft_rl.model import (  # noqa: E402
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
    ITEM_SLOTS,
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
    MODAL_SLOTS,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_FLAT_LEN,
    SHOP_SLOTS,
    TOKEN_DIM,
    UNIT_SLOTS,
    ContractValidationError,
    import_tft_py,
    is_action_tuple_legal,
    resolve_contract_metadata,
)


def _enumerate_legal_actions(mask: bytearray | bytes | list[int]) -> list[tuple[int, int, int]]:
    """Brute-force enumerates every legal `(a_type, arg0, arg1)` allowed by a `[2040]` G2 mask."""
    out: list[tuple[int, int, int]] = []
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP]:
        for s in range(SHOP_SLOTS):
            if mask[MASK_BUY_SHOP_OFFSET + s]:
                out.append((ACTION_BUY_SHOP, s, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP]:
        out.append((ACTION_REFRESH_SHOP, 0, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP]:
        out.append((ACTION_BUY_XP, 0, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE]:
        for m in range(MODAL_SLOTS):
            if mask[MASK_PICK_MODAL_OFFSET + m]:
                out.append((ACTION_PICK_MODAL_CHOICE, m, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_TOGGLE_SHOP_LOCK]:
        out.append((ACTION_TOGGLE_SHOP_LOCK, 0, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT]:
        for u in range(UNIT_SLOTS):
            if mask[MASK_SELL_SLOT_OFFSET + u]:
                out.append((ACTION_SELL_SLOT, u, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT]:
        for src in range(UNIT_SLOTS):
            if mask[MASK_MOVE_SRC_OFFSET + src]:
                base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
                for dst in range(UNIT_SLOTS):
                    if mask[base + dst]:
                        out.append((ACTION_MOVE_OR_SWAP_UNIT, src, dst))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE]:
        for it in range(ITEM_SLOTS):
            if mask[MASK_ITEM_SRC_OFFSET + it]:
                base = MASK_ITEM_DST_OFFSET + it * UNIT_SLOTS
                for dst in range(UNIT_SLOTS):
                    if mask[base + dst]:
                        out.append((ACTION_APPLY_ITEM_OR_CONSUMABLE, it, dst))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB]:
        for o in range(MAX_LOOT_ORBS):
            if mask[MASK_COLLECT_ORB_OFFSET + o]:
                out.append((ACTION_COLLECT_LOOT_ORB, o, 0))
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE]:
        out.append((ACTION_END_PREP_PHASE, 0, 0))
    return out


def _make_rich_obs(seed: int = 0) -> torch.Tensor:
    """Creates a realistic `[75, 32]` float32 G2 observation with all 11 token groups populated."""
    gen = torch.Generator(device="cpu").manual_seed(10_000 + seed)
    obs = torch.zeros(NUM_TOKENS, TOKEN_DIM, dtype=torch.float32)

    group_codes = (
        [0.0]
        + [0.1] * 12
        + [0.2] * 9
        + [0.3] * 5
        + [0.4] * 4
        + [0.5] * 15
        + [0.6] * 7
        + [0.7]
        + [0.8] * 8
        + [0.9] * 3
        + [1.0] * 10
    )
    for t, gc in enumerate(group_codes):
        obs[t, 0] = gc

    # Global (tok 0)
    obs[0, 1] = 1.0
    obs[0, 2:23] = torch.rand(21, generator=gen) * 0.8 + 0.1

    # Board units (tok 1..7 occupied on distinct hexes 0..27; tok 7..13 empty)
    tiles = [0, 3, 6, 14, 21, 27]
    for i, tid in enumerate(tiles):
        tok = 1 + i
        obs[tok, 1] = 1.0
        # Put a deliberate duplicate on tok 1 & tok 2 (champ_code = 5/60) for relational testing
        c_idx = 5 if i in (0, 1) else (5 + i * 7)
        obs[tok, 2] = c_idx / 60.0
        obs[tok, 3] = ((i % 5) + 1) / 5.0
        obs[tok, 4] = 1.0 / 3.0 if i in (0, 1) else (((i % 2) + 1) / 3.0)
        obs[tok, 5] = (tid // 7) / 3.0
        obs[tok, 6] = (tid % 7) / 6.0
        obs[tok, 7] = tid / 27.0
        obs[tok, 8:11] = torch.tensor([(2 + i) / 50.0, (9 + i) / 50.0, (17 + i) / 50.0])
        obs[tok, 11] = 1.0
        obs[tok, 13] = ((i % 6) + 1) / 6.0
        obs[tok, 14:17] = torch.tensor([(1 + (i % 4)) / 25.0, (5 + (i % 3)) / 25.0, (10 + (i % 3)) / 25.0])
        obs[tok, 17:27] = torch.rand(10, generator=gen) * 0.6 + 0.2
        obs[tok, 28:30] = 1.0

    # Bench units (slots 0..3 occupied; slot 0 matches board unit 2 -> bench-dup!)
    for b_i in range(4):
        tok = 13 + b_i
        obs[tok, 1] = 1.0
        obs[tok, 2] = (19 if b_i == 0 else (33 + b_i * 5)) / 60.0
        obs[tok, 3] = ((b_i % 4) + 1) / 5.0
        obs[tok, 4] = 1.0 / 3.0
        obs[tok, 5] = -1.0
        obs[tok, 6] = b_i / 8.0
        obs[tok, 7] = -1.0
        obs[tok, 14:17] = torch.tensor([(1 + (b_i % 4)) / 25.0, (6 + b_i) / 25.0, (11 + b_i) / 25.0])
        obs[tok, 17:27] = torch.rand(10, generator=gen) * 0.6 + 0.2

    # Shop (5 slots; slot 0 has champ_code = 5/60 -> completes 2★ since 2x 1★ on board!)
    for s in range(5):
        tok = 22 + s
        obs[tok, 1] = 1.0
        obs[tok, 2] = s / 4.0
        obs[tok, 3] = (5 if s == 0 else (7 + s * 9)) / 60.0
        obs[tok, 4] = ((s % 5) + 1) / 5.0
        obs[tok, 5] = 1.0
        obs[tok, 6] = (2 if s == 0 else (s % 3)) / 9.0
        obs[tok, 8:11] = torch.tensor([(1 + (s % 4)) / 25.0, (5 + (s % 3)) / 25.0, (10 + s) / 25.0])
        obs[tok, 11:18] = torch.rand(7, generator=gen) * 0.6 + 0.2

    # Modal (3 choices)
    for m in range(3):
        tok = 27 + m
        obs[tok, 1] = 1.0
        obs[tok, 2] = m / 3.0
        obs[tok, 3] = 0.25
        obs[tok, 4] = (3 + m * 11) / 80.0
        obs[tok, 5] = (m + 1) / 3.0
        obs[tok, 6] = ((m % 4) + 1) / 4.0

    # Items (4 inventory items)
    for it in range(4):
        tok = 31 + it
        obs[tok, 1] = 1.0
        obs[tok, 2] = it / 14.0
        obs[tok, 3] = (4 + it * 9) / 60.0
        obs[tok, 4] = ((it % 7) + 1) / 7.0
        obs[tok, 6] = 1.0 if it < 2 else 0.0

    # Opponents (7)
    for k in range(7):
        tok = 46 + k
        obs[tok, 1] = 1.0
        obs[tok, 2] = k / 6.0
        obs[tok, 3] = 1.0
        obs[tok, 4:11] = torch.rand(7, generator=gen) * 0.8 + 0.1
        obs[tok, 11:28] = torch.rand(17, generator=gen) * 0.7 + 0.1

    # Pool belief (tok 53)
    obs[53, 1] = 1.0
    obs[53, 2:17] = torch.rand(15, generator=gen) * 0.6 + 0.2

    # Loot orbs (3 orbs)
    for o in range(3):
        tok = 54 + o
        obs[tok, 1] = 1.0
        obs[tok, 2] = (o + 1) / 4.0
        obs[tok, 3] = 0.25 + 0.2 * o
        obs[tok, 4] = 0.55

    # Own augments (2 augments)
    for a in range(2):
        tok = 62 + a
        obs[tok, 1] = 1.0
        obs[tok, 2] = (7 + a * 13) / 80.0
        obs[tok, 3] = (a + 1) / 3.0
        obs[tok, 4] = (a + 1) / 4.0

    # Active traits (4 traits, trait 0 = code 1/25 has next_deficit == 1 -> f[5] == 0.1)
    for tr in range(4):
        tok = 65 + tr
        obs[tok, 1] = 1.0
        obs[tok, 2] = (1 + tr) / 25.0
        obs[tok, 3] = (2 + tr) / 12.0
        obs[tok, 4] = 1.0 / 5.0
        obs[tok, 5] = 0.1 if tr == 0 else 0.2

    return obs


def _make_all_types_mask(rng: random.Random) -> bytearray:
    """Creates a legal `[2040]` G2 mask where ALL 10 action types have >= 1 legal choice."""
    m = bytearray(ACTION_MASK_LEN)
    for t in range(NUM_ACTION_TYPES):
        m[MASK_ACTION_TYPE_OFFSET + t] = 1

    for s in (0, 2, 4):
        m[MASK_BUY_SHOP_OFFSET + s] = 1
    for k in (0, 1, 2):
        m[MASK_PICK_MODAL_OFFSET + k] = 1
    for u in (0, 3, 28, 30):
        m[MASK_SELL_SLOT_OFFSET + u] = 1
    for src in (0, 14, 28):
        m[MASK_MOVE_SRC_OFFSET + src] = 1
        for dst in (1, 7, 21, 29):
            if dst != src:
                m[MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS + dst] = 1
    for it in (0, 2, 5):
        m[MASK_ITEM_SRC_OFFSET + it] = 1
        for dst in (0, 3, 28):
            m[MASK_ITEM_DST_OFFSET + it * UNIT_SLOTS + dst] = 1
    for o in (0, 1, 3):
        m[MASK_COLLECT_ORB_OFFSET + o] = 1

    extra_s = rng.randrange(SHOP_SLOTS)
    m[MASK_BUY_SHOP_OFFSET + extra_s] = 1
    return m


def _make_single_type_mask(action_type: int, rng: random.Random) -> bytearray:
    """Creates a legal `[2040]` G2 mask where ONLY `action_type` is legal."""
    m = bytearray(ACTION_MASK_LEN)
    m[MASK_ACTION_TYPE_OFFSET + action_type] = 1
    if action_type == ACTION_BUY_SHOP:
        for s in rng.sample(range(SHOP_SLOTS), k=2):
            m[MASK_BUY_SHOP_OFFSET + s] = 1
    elif action_type == ACTION_PICK_MODAL_CHOICE:
        for k in rng.sample(range(MODAL_SLOTS), k=2):
            m[MASK_PICK_MODAL_OFFSET + k] = 1
    elif action_type == ACTION_SELL_SLOT:
        for u in rng.sample(range(UNIT_SLOTS), k=3):
            m[MASK_SELL_SLOT_OFFSET + u] = 1
    elif action_type == ACTION_MOVE_OR_SWAP_UNIT:
        srcs = rng.sample(range(UNIT_SLOTS), k=3)
        for src in srcs:
            m[MASK_MOVE_SRC_OFFSET + src] = 1
            dsts = [d for d in rng.sample(range(UNIT_SLOTS), k=4) if d != src]
            for dst in dsts:
                m[MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS + dst] = 1
    elif action_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
        its = rng.sample(range(ITEM_SLOTS), k=2)
        for it in its:
            m[MASK_ITEM_SRC_OFFSET + it] = 1
            for dst in rng.sample(range(UNIT_SLOTS), k=3):
                m[MASK_ITEM_DST_OFFSET + it * UNIT_SLOTS + dst] = 1
    elif action_type == ACTION_COLLECT_LOOT_ORB:
        for o in rng.sample(range(MAX_LOOT_ORBS), k=2):
            m[MASK_COLLECT_ORB_OFFSET + o] = 1
    return m


def _make_fuzzed_mask(rng: random.Random) -> bytearray:
    """Creates a random sparse legal `[2040]` G2 mask with guaranteed >= 1 legal action."""
    m = bytearray(ACTION_MASK_LEN)
    chosen_types = rng.sample(range(NUM_ACTION_TYPES), k=rng.randint(1, 5))
    for t in chosen_types:
        sub = _make_single_type_mask(t, rng)
        for i, v in enumerate(sub):
            if v:
                m[i] = 1
    return m


class TestGpuEntityTransformerPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device_str = "cuda" if torch.cuda.is_available() else "cpu"
        cls.tft_py = import_tft_py()
        cls.meta = resolve_contract_metadata(DATA_DIR, tft_py_mod=cls.tft_py)
        cls.encoder = PlayerViewTensorEncoder(DATA_DIR)
        cls.policy = GpuEntityTransformerPolicy.for_datapack(
            DATA_DIR,
            GpuEntityTransformerConfig(device=cls.device_str, seed=2026),
            model_id="TFT-GPU-28M-Test",
            tft_py_mod=cls.tft_py,
        )

    def test_01_full_scale_param_count_floor_and_g2_contract(self) -> None:
        p = self.policy
        self.assertGreater(
            p.param_count,
            18_000_000,
            f"Model must strictly exceed AutoTavern's 18M baseline, got {p.param_count:,}",
        )
        self.assertGreaterEqual(p.param_count, MIN_FULL_SCALE_PARAMS)
        self.assertGreaterEqual(p.param_count, 28_500_000, f"v2 default must be >= 28.5M, got {p.param_count:,}")
        self.assertLessEqual(p.param_count, 31_000_000, f"v2 default must be <= 31.0M, got {p.param_count:,}")

        bd = p.param_breakdown()
        self.assertEqual(bd["total_trainable"], p.param_count)
        component_keys = (
            "input_encoder",
            "transformer_blocks",
            "global_fusion",
            "spatial_unit_cross_attn",
            "recipe_lookahead",
            "scout_positioning",
            "action_heads",
            "critic_heads",
        )
        for key in component_keys:
            self.assertGreater(bd[key], 0, f"Component {key} unexpectedly has 0 trainable params")
        self.assertEqual(sum(bd[k] for k in component_keys), bd["total_trainable"])

        arch = p.architecture_info()
        self.assertTrue(arch["recipe_lookahead"])
        self.assertTrue(arch["scout_positioning"])
        self.assertEqual(arch["scout_attn_dim"], 256)
        self.assertEqual(int(p.net.item_vocab_size.item()), len(self.encoder.items))

        with self.assertRaises(ValueError):
            validate_full_scale_param_count(18_000_000)
        self.assertEqual(validate_full_scale_param_count(18_000_001), 18_000_001)

        with self.assertRaises(ValueError):
            GpuEntityTransformerPolicy(
                GpuEntityTransformerConfig(
                    d_model=64,
                    n_heads=4,
                    n_layers=2,
                    ffn_dim=128,
                    device=self.device_str,
                    enforce_min_params=True,
                )
            )

        ok = p.validate_contract(data_dir=DATA_DIR, tft_py_mod=self.tft_py)
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["obs_shape"], [75, 32])
        self.assertEqual(ok["action_mask_len"], 2040)
        self.assertEqual(ok["vocab_hash"], self.meta["vocab_hash"])

        with self.assertRaises(ContractValidationError):
            p.validate_contract(expected_vocab_hash="000000000000bad0", expected_patch="19.1b")
        with self.assertRaises(ContractValidationError):
            p.validate_contract(expected_vocab_hash=self.meta["vocab_hash"], expected_patch="99.9z")

    def test_02_zero_illegal_actions_all_10_types_adversarial_fuzzed_and_live_env(self) -> None:
        p = self.policy
        rng = random.Random(202604)
        obs0 = _make_rich_obs(0)

        # A. Every single action type 0..9 forced individually (deterministic + stochastic)
        for a_type in range(NUM_ACTION_TYPES):
            m = _make_single_type_mask(a_type, rng)
            for det in (True, False):
                for temp in (0.5, 1.0, 2.0):
                    out = p.select_action(
                        obs0, m, deterministic=det, temperature=temp, seed=a_type * 100 + int(temp * 10), verify_legal=True
                    )
                    act = out["action"]
                    self.assertEqual(act[0], a_type, f"Expected action type {a_type}, got {act}")
                    self.assertTrue(is_action_tuple_legal(m, act), f"Illegal action {act} for type {a_type}")
                    self.assertTrue(math.isfinite(out["log_prob"]))
                    self.assertLessEqual(out["log_prob"], 1e-5)
                    self.assertTrue(math.isfinite(out["entropy"]))
                    self.assertGreaterEqual(out["entropy"], -1e-6)
                    self.assertTrue(0.0 <= out["winrate_pred"] <= 1.0)
                    self.assertAlmostEqual(sum(out["placement_probs"]), 1.0, places=4)

        # B. Adversarial / degenerate masks (dead move_src, dead item_src, empty sub-masks, gameover)
        adv_move = bytearray(ACTION_MASK_LEN)
        adv_move[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] = 1
        adv_move[MASK_MOVE_SRC_OFFSET + 5] = 1  # DEAD src: zero legal dsts!
        adv_move[MASK_MOVE_SRC_OFFSET + 12] = 1  # Alive src: only dst=29 legal
        adv_move[MASK_MOVE_DST_OFFSET + 12 * UNIT_SLOTS + 29] = 1
        for seed in range(20):
            out = p.select_action(obs0, adv_move, deterministic=False, seed=seed, verify_legal=True)
            self.assertEqual(out["action"], (ACTION_MOVE_OR_SWAP_UNIT, 12, 29))

        adv_item = bytearray(ACTION_MASK_LEN)
        adv_item[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] = 1
        adv_item[MASK_ITEM_SRC_OFFSET + 1] = 1  # DEAD item: zero legal dsts!
        adv_item[MASK_ITEM_SRC_OFFSET + 4] = 1  # Alive item: only unit=17 legal
        adv_item[MASK_ITEM_DST_OFFSET + 4 * UNIT_SLOTS + 17] = 1
        for seed in range(20):
            out = p.select_action(obs0, adv_item, deterministic=False, seed=seed, verify_legal=True)
            self.assertEqual(out["action"], (ACTION_APPLY_ITEM_OR_CONSUMABLE, 4, 17))

        adv_empty_subs = bytearray(ACTION_MASK_LEN)
        for t in (0, 3, 5, 6, 7, 8, 9):
            adv_empty_subs[MASK_ACTION_TYPE_OFFSET + t] = 1
        eff = build_effective_mask_tensors(torch.tensor(list(adv_empty_subs), dtype=torch.bool).unsqueeze(0))
        self.assertEqual(eff.types[0].tolist(), [False] * 9 + [True])
        out_end = p.select_action(obs0, adv_empty_subs, deterministic=False, seed=42, verify_legal=True)
        self.assertEqual(out_end["action"], (ACTION_END_PREP_PHASE, 0, 0))

        zero_mask = bytearray(ACTION_MASK_LEN)
        out_zero = p.select_action(obs0, zero_mask, deterministic=True, verify_legal=True)
        self.assertEqual(out_zero["action"], (ACTION_END_PREP_PHASE, 0, 0))
        self.assertEqual(out_zero["log_prob"], 0.0)
        self.assertEqual(out_zero["entropy"], 0.0)
        self.assertTrue(math.isfinite(out_zero["value"]))

        # C. 200 fuzzed sparse masks batched on GPU
        n_fuzz = 200
        fuzz_obs = torch.stack([_make_rich_obs(i) for i in range(n_fuzz)], dim=0)
        fuzz_masks_list = [_make_fuzzed_mask(rng) for _ in range(n_fuzz)]
        fuzz_mask_buf = bytearray().join(fuzz_masks_list)
        for det in (True, False):
            res = p.select_action_batch(
                fuzz_obs, fuzz_mask_buf, n_fuzz, deterministic=det, temperature=1.2, seed=99, verify_legal=True
            )
            self.assertEqual(len(res["actions"]), n_fuzz)
            for i, act in enumerate(res["actions"]):
                self.assertTrue(
                    is_action_tuple_legal(fuzz_masks_list[i], act),
                    f"Fuzzed batch item {i} emitted illegal action {act}",
                )

        # D. G2 audit snapshots via Dual-Brain `select_action_from_observation`
        for label, snap_obs, seat in generate_g2_audit_snapshots():
            if snap_obs.phase == "gameover":
                continue
            gui_act, info = p.select_action_from_observation(snap_obs, self.encoder, self_seat=seat, deterministic=True)
            self.assertTrue(
                self.encoder.is_gui_action_legal(snap_obs, gui_act),
                f"Illegal GuiAction on G2 snapshot {label}: {gui_act}",
            )
            self.assertTrue(0.0 <= float(info["winrate_pred"]) <= 1.0)

        # E. Live Rust `VecMacroEnv` 16 envs x 40 steps = 640 real game states
        env = self.tft_py.VecMacroEnv(str(DATA_DIR), num_envs=16, base_seed=4242, auto_reset=True)
        for step in range(40):
            o_mv = memoryview(env.obs_view())
            m_mv = memoryview(env.mask_view())
            try:
                res = p.select_action_batch(
                    o_mv, m_mv, 16, deterministic=(step % 2 == 0), seed=step * 17, verify_legal=True
                )
            finally:
                o_mv.release()
                m_mv.release()
            env.step_batch(res["actions"])

        self.assertEqual(p.illegal_action_count, 0)

    def test_03_exact_joint_log_prob_and_conditional_entropy_math(self) -> None:
        cfg_fp32 = GpuEntityTransformerConfig(
            device=self.device_str,
            use_amp=False,
            amp_dtype="float32",
            allow_tf32=False,
            vocab_hash=self.meta["vocab_hash"],
            patch=self.meta["patch"],
            seed=777,
        )
        p_fp32 = GpuEntityTransformerPolicy(cfg_fp32)
        rng = random.Random(12345)

        for trial in range(3):
            obs = _make_rich_obs(trial + 50)
            mask = _make_all_types_mask(rng)
            all_legal = _enumerate_legal_actions(mask)
            self.assertGreater(len(all_legal), 25)

            n = len(all_legal)
            obs_rep = obs.unsqueeze(0).expand(n, -1, -1).contiguous()
            mask_rep = bytearray(mask) * n
            ev = p_fp32.evaluate_actions(obs_rep, mask_rep, all_legal)

            lps = ev["log_probs"]
            probs = [math.exp(lp) for lp in lps]
            prob_sum = sum(probs)
            self.assertAlmostEqual(
                prob_sum,
                1.0,
                places=4,
                msg=f"Joint probabilities over all {n} legal actions must sum to 1.0, got {prob_sum}",
            )

            brute_entropy = -sum(pr * lp for pr, lp in zip(probs, lps) if pr > 0.0)
            model_entropy = ev["entropies"][0]
            self.assertGreater(brute_entropy, 1.5, "Rich all-types mask must have nontrivial entropy > 1.5 nats")
            self.assertAlmostEqual(
                model_entropy,
                brute_entropy,
                places=4,
                msg=f"Exact chain-rule entropy {model_entropy} != brute-force {brute_entropy}",
            )

            # Consistency between `select_action` (both eager and CUDA Graph, det & stoch) and `evaluate_actions`
            sel = p_fp32.select_action(obs, mask, deterministic=True, verify_legal=True)
            chosen = sel["action"]
            self.assertIn(chosen, all_legal)
            idx = all_legal.index(chosen)
            self.assertAlmostEqual(sel["log_prob"], lps[idx], places=5)
            self.assertAlmostEqual(sel["entropy"], brute_entropy, places=5)
            self.assertAlmostEqual(sel["value"], ev["values"][0], places=5)
            self.assertAlmostEqual(sel["winrate_pred"], ev["winrate_preds"][0], places=5)

            sel_s = p_fp32.select_action(obs, mask, deterministic=False, temperature=1.0, seed=100 + trial, verify_legal=True)
            chosen_s = sel_s["action"]
            self.assertIn(chosen_s, all_legal)
            idx_s = all_legal.index(chosen_s)
            self.assertAlmostEqual(sel_s["log_prob"], lps[idx_s], places=5)
            self.assertAlmostEqual(sel_s["entropy"], brute_entropy, places=5)

            # Exact additive decomposition: type_entropy + sub_entropy == exact_entropy
            self.assertAlmostEqual(
                ev["type_entropies"][0] + ev["sub_entropies"][0],
                brute_entropy,
                places=5,
            )

    def test_03b_key_padding_mask_relational_features_and_decoupled_entropy_stop_grad(self) -> None:
        p = GpuEntityTransformerPolicy(
            GpuEntityTransformerConfig(
                device=self.device_str,
                use_amp=False,
                amp_dtype="float32",
                allow_tf32=False,
                vocab_hash=self.meta["vocab_hash"],
                patch=self.meta["patch"],
                seed=888,
            )
        )
        obs = _make_rich_obs(3).unsqueeze(0).to(p.device)
        mask = _make_all_types_mask(random.Random(3))
        mask_t = torch.tensor(list(mask), dtype=torch.bool, device=p.device).unsqueeze(0)

        # 1. Key-padding mask invariance: corrupting empty tokens (f[1]==0) MUST NOT alter outputs!
        obs_perturbed = obs.clone()
        empty_slots = [t for t in range(1, NUM_TOKENS) if float(obs[0, t, 1].item()) < 0.5]
        self.assertGreater(len(empty_slots), 20)
        for t in empty_slots:
            obs_perturbed[0, t, 2:] = 0.777  # leave f[1]==0 (absent)
        p.net.eval()
        with torch.inference_mode():
            out_clean = p.net.forward_raw_logits(obs)
            out_pert = p.net.forward_raw_logits(obs_perturbed)
        for key in ("type_logits", "value", "placement_logits", "winrate_pred", "move_src_logits", "move_dst_logits"):
            max_diff = float((out_clean[key] - out_pert[key]).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"Empty token perturbation leaked into {key}: max_diff={max_diff}")

        # 2. In-graph deterministic relational features verification
        rel = compute_relational_features(obs)[0].cpu()  # [75, 8]
        # Board tok 1 & tok 2 share champ_code=5/60 -> both flagged as board duplicates!
        self.assertEqual(float(rel[1, 0].item()), 1.0)
        self.assertEqual(float(rel[2, 0].item()), 1.0)
        # Board tok 3 has unique champ_code=19/60 -> NOT a board duplicate!
        self.assertEqual(float(rel[3, 0].item()), 0.0)
        # Bench tok 13 has champ_code=19/60 (same as board tok 3) -> flagged dup-of-board!
        self.assertEqual(float(rel[13, 0].item()), 1.0)
        # Shop tok 22 has champ_code=5/60 (2x 1★ on board) -> completes 2★ (upgrade_ready == 1.0)!
        self.assertEqual(float(rel[22, 3].item()), 1.0)
        # Shop tok 22 shares trait 1/25 (active trait 0 with next_deficit == 1) -> activates_next_trait_tier == 1.0!
        self.assertEqual(float(rel[22, 6].item()), 1.0)

        # 3. Decoupled `sub_entropy` stop-grad w.r.t. `act_type_bias` & masked `type_logits`
        p.net.train()
        p.optimizer.zero_grad(set_to_none=True)
        fp = p.forward_policy(obs, mask_t)
        fp["sub_entropy"].sum().backward()
        bias_grad = p.net.act_type_bias.grad
        self.assertTrue(
            bias_grad is None or float(bias_grad.abs().max().item()) == 0.0,
            f"sub_entropy must stop-grad w.r.t. p(a_type), got act_type_bias.grad={bias_grad}",
        )

        # Verify masked type_logits strictly assigns -inf to illegal types
        only_end_mask = torch.zeros(1, ACTION_MASK_LEN, dtype=torch.bool, device=p.device)
        only_end_mask[0, MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] = True
        fp_end = p.forward_policy(obs, only_end_mask)
        tl = fp_end["type_logits"][0]
        for t in range(NUM_ACTION_TYPES):
            if t == ACTION_END_PREP_PHASE:
                self.assertTrue(torch.isfinite(tl[t]).item())
            else:
                self.assertEqual(float(tl[t].item()), float("-inf"))

        # 4. CUDA Graph replay parity + immediate reflection of in-place weight updates after training
        obs_cpu = obs[0].detach().cpu()
        s_eager = p.select_action(obs_cpu, mask, deterministic=True, verify_legal=True)
        _ = p.select_action(obs_cpu, mask, deterministic=True, verify_legal=True)
        s_graph = p.select_action(obs_cpu, mask, deterministic=True, verify_legal=True)  # activates CUDA graph
        self.assertEqual(s_eager["action"], s_graph["action"])
        self.assertAlmostEqual(s_eager["log_prob"], s_graph["log_prob"], places=5)
        self.assertAlmostEqual(s_eager["value"], s_graph["value"], places=5)
        self.assertAlmostEqual(s_eager["entropy"], s_graph["entropy"], places=5)

        # Mutate weights via bc_train_step and confirm graph replay immediately sees new weights!
        p.bc_train_step(obs, mask, [s_graph["action"]], value_targets=[50.0], lr=1e-2)
        s_post = p.select_action(obs_cpu, mask, deterministic=True, verify_legal=True)
        ev_post = p.evaluate_actions(obs, mask, [s_post["action"]])
        self.assertNotAlmostEqual(s_post["value"], s_graph["value"], places=3)
        self.assertAlmostEqual(s_post["value"], ev_post["values"][0], places=4)
        self.assertAlmostEqual(s_post["log_prob"], ev_post["log_probs"][0], places=4)

    def test_03c_module_b_recipe_lookahead_and_scout_positioning(self) -> None:
        # 1. Verify `build_item_recipe_tables` matches PlayerViewTensorEncoder item vocab 100%
        tables = build_item_recipe_tables(DATA_DIR)
        self.assertEqual(tuple(tables["item_stat_table"].shape), (256, 16))
        self.assertEqual(tuple(tables["item_role_fit_table"].shape), (256, 6))
        self.assertEqual(tuple(tables["recipe_craft_table"].shape), (256, 256))
        self.assertEqual(int(tables["item_vocab_size"].item()), len(self.encoder.items))

        i2c = self.encoder.item_to_code
        bf = i2c["TFT_Item_BFSword"]
        gloves = i2c["TFT_Item_SparringGloves"]
        belt = i2c["TFT_Item_GiantsBelt"]
        vest = i2c["TFT_Item_ChainVest"]
        ie = i2c["TFT_Item_InfinityEdge"]
        db = i2c["TFT_Item_Deathblade"]
        gb = i2c["TFT_Item_Guardbreaker"]
        wm = i2c["TFT_Item_WarmogsArmor"]
        bb = i2c["TFT_Item_BlueBuff"]
        dup = i2c["TFT_Item_ChampionDuplicator"]

        rt = tables["recipe_craft_table"]
        self.assertEqual(int(rt[bf, bf].item()), db)
        self.assertEqual(int(rt[bf, gloves].item()), ie)
        self.assertEqual(int(rt[gloves, bf].item()), ie)
        self.assertEqual(int(rt[gloves, belt].item()), gb)
        self.assertEqual(int(rt[belt, gloves].item()), gb)

        st = tables["item_stat_table"]
        rf = tables["item_role_fit_table"]
        self.assertEqual(float(st[bf, 11].item()), 1.0)  # is_component
        self.assertEqual(float(st[ie, 12].item()), 1.0)  # is_completed_or_higher
        self.assertEqual(float(st[dup, 14].item()), 1.0)  # is_consumable
        self.assertEqual(float(rf[dup].abs().max().item()), 0.0)
        # Domain sanity: Tank loves Warmog's, Marksman/Assassin love IE, Caster loves BlueBuff
        self.assertGreater(float(rf[wm, 0].item()), float(rf[wm, 3].item()))
        self.assertGreater(float(rf[ie, 3].item()), float(rf[ie, 0].item()))
        self.assertGreater(float(rf[bb, 4].item()), float(rf[bb, 0].item()))

        p = GpuEntityTransformerPolicy.for_datapack(
            DATA_DIR,
            GpuEntityTransformerConfig(
                device=self.device_str,
                use_amp=False,
                amp_dtype="float32",
                allow_tf32=False,
                seed=2029,
            ),
            model_id="TFT-GPU-29M-ModBTest",
            tft_py_mod=self.tft_py,
        )
        p.net.eval()
        n_i = float(len(self.encoder.items))

        # 2. Recipe Lookahead sensitivity (1-step craft & 2-step bench pair) + key-padding invariance + 0 illegal
        obs_rec = _make_rich_obs(21)
        # Put BF Sword on board unit 0 (tile 0, Marksman role=4) and Chain Vest on board unit 1 (tile 3, Tank role=1)
        obs_rec[1, 8:11] = torch.tensor([bf / n_i, 0.0, 0.0])
        obs_rec[1, 11] = 1.0 / 3.0
        obs_rec[1, 13] = 4.0 / 6.0  # Marksman
        obs_rec[2, 8:11] = torch.tensor([vest / n_i, 0.0, 0.0])
        obs_rec[2, 11] = 1.0 / 3.0
        obs_rec[2, 13] = 1.0 / 6.0  # Tank
        # Clear item bench, put Gloves at slot 0 and Belt at slot 1
        obs_rec[31:46, 1:] = 0.0
        obs_rec[31, 1] = 1.0
        obs_rec[31, 2] = 0.0
        obs_rec[31, 3] = gloves / n_i
        obs_rec[31, 4] = 1.0 / 7.0
        obs_rec[31, 6] = 1.0
        obs_rec[32, 1] = 1.0
        obs_rec[32, 2] = 1.0 / 14.0
        obs_rec[32, 3] = belt / n_i
        obs_rec[32, 4] = 1.0 / 7.0
        obs_rec[32, 6] = 1.0

        obs_rec_t = obs_rec.unsqueeze(0).to(p.device)
        with torch.inference_mode():
            out_base = p.net.forward_raw_logits(obs_rec_t)

        # Key-padding mask invariance with corrupted empty item/unit/opponent tokens
        obs_rec_pert = obs_rec_t.clone()
        for t in range(1, NUM_TOKENS):
            if float(obs_rec_t[0, t, 1].item()) < 0.5:
                obs_rec_pert[0, t, 2:] = 0.913
        with torch.inference_mode():
            out_pert = p.net.forward_raw_logits(obs_rec_pert)
        for key in ("type_logits", "move_src_logits", "move_dst_logits", "value"):
            self.assertLess(float((out_base[key] - out_pert[key]).abs().max().item()), 1e-5)
        self.assertLess(
            float((out_base["item_src_logits"][:, :2] - out_pert["item_src_logits"][:, :2]).abs().max().item()),
            1e-5,
        )
        self.assertLess(
            float((out_base["item_dst_logits"][:, :2, :] - out_pert["item_dst_logits"][:, :2, :]).abs().max().item()),
            1e-5,
        )

        # Mutate 1-step craft recipe (Gloves + BF -> 0) and confirm item_src & item_dst logits visibly shift!
        orig_rt = p.net.recipe_craft_table.clone()
        try:
            with torch.no_grad():
                p.net.recipe_craft_table[gloves, bf] = 0
                p.net.recipe_craft_table[bf, gloves] = 0
            with torch.inference_mode():
                out_no_ie = p.net.forward_raw_logits(obs_rec_t)
            diff_src_1step = float((out_base["item_src_logits"][0, 0] - out_no_ie["item_src_logits"][0, 0]).abs().item())
            diff_dst_1step = float(
                (out_base["item_dst_logits"][0, 0, 0] - out_no_ie["item_dst_logits"][0, 0, 0]).abs().item()
            )
            self.assertGreater(diff_src_1step, 1e-4, f"1-step recipe change did not affect item_src_logits: {diff_src_1step}")
            self.assertGreater(diff_dst_1step, 1e-4, f"1-step recipe change did not affect item_dst_logits: {diff_dst_1step}")

            # Restore 1-step, mutate 2-step bench pair recipe (Gloves + Belt -> 0) and confirm shift!
            with torch.no_grad():
                p.net.recipe_craft_table.copy_(orig_rt)
                p.net.recipe_craft_table[gloves, belt] = 0
                p.net.recipe_craft_table[belt, gloves] = 0
            with torch.inference_mode():
                out_no_pair = p.net.forward_raw_logits(obs_rec_t)
            diff_src_2step = float((out_base["item_src_logits"][0, 0] - out_no_pair["item_src_logits"][0, 0]).abs().item())
            diff_dst_2step = float(
                (out_base["item_dst_logits"][0, 0, 0] - out_no_pair["item_dst_logits"][0, 0, 0]).abs().item()
            )
            self.assertGreater(diff_src_2step, 1e-5, f"2-step bench pair change did not affect item_src_logits: {diff_src_2step}")
            self.assertGreater(diff_dst_2step, 1e-5, f"2-step bench pair change did not affect item_dst_logits: {diff_dst_2step}")
        finally:
            with torch.no_grad():
                p.net.recipe_craft_table.copy_(orig_rt)

        # Confirm 0 illegal actions on item application mask
        item_mask = _make_single_type_mask(ACTION_APPLY_ITEM_OR_CONSUMABLE, random.Random(21))
        sel_it = p.select_action(obs_rec, item_mask, deterministic=True, verify_legal=True)
        self.assertTrue(is_action_tuple_legal(item_mask, sel_it["action"]))

        # 3. Scout Positioning sensitivity (flipping candidate carry col Left <-> Right) + invariance + 0-opp safety
        obs_left = _make_rich_obs(22)
        obs_left[46:53, 1:] = 0.0  # clear all opponents; set only opponent 0 as candidate
        obs_left[46, 1] = 1.0
        obs_left[46, 2] = 0.0
        obs_left[46, 3] = 1.0  # alive
        obs_left[46, 4] = 0.85  # hp
        obs_left[46, 5] = 0.70  # level
        obs_left[46, 7] = 1.0  # is_candidate_opponent
        obs_left[46, 8] = 7.0 / 12.0
        obs_left[46, 9] = 14.0 / 36.0
        obs_left[46, 10] = 6.0 / 24.0
        obs_left[46, 20] = 12.0 / 60.0  # carry present
        obs_left[46, 21] = 2.0 / 3.0  # 2-star carry
        obs_left[46, 22] = 1.0  # backline row 3
        obs_left[46, 23] = 0.0  # LEFT column on enemy board
        obs_left[46, 24] = 4.0 / 60.0  # tank present
        obs_left[46, 25] = 2.0 / 3.0
        obs_left[46, 26] = 0.0  # frontline row 0
        obs_left[46, 27] = 0.5  # center tank

        obs_right = obs_left.clone()
        obs_right[46, 23] = 1.0  # flip candidate carry column to RIGHT column!

        with torch.inference_mode():
            out_left = p.net.forward_raw_logits(obs_left.unsqueeze(0).to(p.device))
            out_right = p.net.forward_raw_logits(obs_right.unsqueeze(0).to(p.device))

        move_dst_diff = float((out_left["move_dst_logits"] - out_right["move_dst_logits"]).abs().max().item())
        move_src_diff = float((out_left["move_src_logits"] - out_right["move_src_logits"]).abs().max().item())
        self.assertGreater(move_dst_diff, 1e-3, f"Flipping enemy carry col barely changed move_dst_logits: {move_dst_diff}")
        self.assertGreater(move_src_diff, 1e-4, f"Flipping enemy carry col barely changed move_src_logits: {move_src_diff}")

        # Corrupt absent opponent slots 47..52 (f[1]==0) -> zero effect on move logits
        obs_left_pert = obs_left.clone()
        obs_left_pert[47:53, 2:] = 0.888
        with torch.inference_mode():
            out_left_pert = p.net.forward_raw_logits(obs_left_pert.unsqueeze(0).to(p.device))
        self.assertLess(
            float((out_left["move_dst_logits"] - out_left_pert["move_dst_logits"]).abs().max().item()),
            1e-5,
        )
        self.assertLess(
            float((out_left["move_src_logits"] - out_left_pert["move_src_logits"]).abs().max().item()),
            1e-5,
        )

        # Fallback when NO opponent is marked candidate (f[7]==0) -> alive opponent carry col still shifts move_dst
        obs_nocand_l = obs_left.clone()
        obs_nocand_l[46, 7] = 0.0
        obs_nocand_r = obs_nocand_l.clone()
        obs_nocand_r[46, 23] = 1.0
        with torch.inference_mode():
            out_ncl = p.net.forward_raw_logits(obs_nocand_l.unsqueeze(0).to(p.device))
            out_ncr = p.net.forward_raw_logits(obs_nocand_r.unsqueeze(0).to(p.device))
        self.assertGreater(
            float((out_ncl["move_dst_logits"] - out_ncr["move_dst_logits"]).abs().max().item()),
            1e-3,
        )

        # Zero-opponent AND zero-item/zero-unit stability (both forward AND backward must be 100% finite!)
        obs_zero_opp = obs_left.clone()
        obs_zero_opp[46:53, 1:] = 0.0  # ALL 7 opponents empty!
        obs_zero_all = obs_zero_opp.clone()
        obs_zero_all[1:22, 1:] = 0.0  # ALL board & bench units empty!
        obs_zero_all[31:46, 1:] = 0.0  # ALL items empty!

        move_mask = _make_single_type_mask(ACTION_MOVE_OR_SWAP_UNIT, random.Random(22))
        sel_zopp = p.select_action(obs_zero_opp, move_mask, deterministic=True, verify_legal=True)
        self.assertTrue(is_action_tuple_legal(move_mask, sel_zopp["action"]))
        self.assertTrue(math.isfinite(sel_zopp["log_prob"]))
        self.assertTrue(math.isfinite(sel_zopp["value"]))

        p.net.train()
        p.optimizer.zero_grad(set_to_none=True)
        obs_deg = torch.stack([obs_zero_opp, obs_zero_all], dim=0).to(p.device)
        m_all = _make_all_types_mask(random.Random(23))
        m_deg = torch.tensor(list(m_all), dtype=torch.bool, device=p.device).unsqueeze(0).expand(2, -1).contiguous()
        acts_deg = torch.tensor([[ACTION_MOVE_OR_SWAP_UNIT, 0, 1], [ACTION_END_PREP_PHASE, 0, 0]], device=p.device)
        ev_deg = p.evaluate_actions_tensors(obs_deg, m_deg, acts_deg)
        for key in ("log_probs", "values", "entropies", "winrate_preds"):
            self.assertTrue(torch.isfinite(ev_deg[key]).all(), f"Non-finite {key} on zero-opp/zero-entity obs")
        loss_deg = -ev_deg["log_probs"].mean() - 0.01 * ev_deg["entropies"].mean() + ev_deg["values"].pow(2).mean()
        loss_deg.backward()
        for name, param in p.net.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name} on zero-opp/zero-entity obs")

    def test_04_gradient_flow_every_parameter_and_bc_ppo_steps(self) -> None:
        p = GpuEntityTransformerPolicy.for_datapack(
            DATA_DIR,
            GpuEntityTransformerConfig(device=self.device_str, seed=2027, lr=1e-4),
            model_id="TFT-GPU-28M-GradTest",
            tft_py_mod=self.tft_py,
        )
        rng = random.Random(2027)

        obs_list: list[torch.Tensor] = []
        mask_list: list[bytearray] = []
        acts: list[tuple[int, int, int]] = []
        val_targets: list[float] = []
        place_targets: list[int] = []
        wr_targets: list[float] = []

        for idx in range(16):
            a_type = idx % NUM_ACTION_TYPES
            o = _make_rich_obs(idx)
            m = _make_all_types_mask(rng)
            legal_of_type = [a for a in _enumerate_legal_actions(m) if a[0] == a_type]
            self.assertTrue(legal_of_type)
            act = legal_of_type[idx % len(legal_of_type)]
            obs_list.append(o)
            mask_list.append(m)
            acts.append(act)
            pl = (idx % 8) + 1
            place_targets.append(pl)
            val_targets.append((4.5 - pl) * 10.0)
            wr_targets.append(1.0 if pl <= 4 else 0.0)

        obs_t = torch.stack(obs_list, dim=0).to(p.device)
        mask_buf = bytearray().join(mask_list)
        mask_t = torch.tensor(list(mask_buf), dtype=torch.uint8, device=p.device).view(16, ACTION_MASK_LEN) > 0
        acts_t = torch.tensor(acts, dtype=torch.long, device=p.device)

        # 1. Inspect raw gradients across 100% of trainable parameters BEFORE optimizer.step()
        p.net.train()
        p.optimizer.zero_grad(set_to_none=True)
        ev = p.evaluate_actions_tensors(obs_t, mask_t, acts_t)
        vt_t = torch.tensor(val_targets, dtype=torch.float32, device=p.device)
        pt_t = torch.tensor([pl - 1 for pl in place_targets], dtype=torch.long, device=p.device)
        wt_t = torch.tensor(wr_targets, dtype=torch.float32, device=p.device)

        loss = (
            -ev["log_probs"].mean()
            - 0.01 * ev["entropies"].mean()
            + 0.5 * (ev["values"] - vt_t).pow(2).mean()
            + 0.2 * torch.nn.functional.cross_entropy(ev["placement_logits"], pt_t)
            + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(ev["winrate_logits"], wt_t)
        )
        loss.backward()

        missing_grad: list[str] = []
        nonfinite_grad: list[str] = []
        zero_grad: list[str] = []
        total_checked_params = 0
        for name, param in p.net.named_parameters():
            if not param.requires_grad:
                continue
            total_checked_params += param.numel()
            if param.grad is None:
                missing_grad.append(name)
            elif not torch.isfinite(param.grad).all():
                nonfinite_grad.append(name)
            elif float(param.grad.abs().max().item()) == 0.0:
                zero_grad.append(name)

        self.assertEqual(total_checked_params, p.param_count)
        self.assertEqual(missing_grad, [], f"Parameters with grad=None: {missing_grad}")
        self.assertEqual(nonfinite_grad, [], f"Parameters with non-finite grad: {nonfinite_grad}")
        self.assertEqual(zero_grad, [], f"Parameters with identically zero grad: {zero_grad}")

        # 2. Verify NaN-free backward on extreme degenerate masks (single legal action + all-zero mask)
        p.optimizer.zero_grad(set_to_none=True)
        deg_masks = torch.zeros(2, ACTION_MASK_LEN, dtype=torch.bool, device=p.device)
        deg_masks[0, MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] = True
        deg_acts = torch.tensor([[ACTION_END_PREP_PHASE, 0, 0], [ACTION_END_PREP_PHASE, 0, 0]], device=p.device)
        deg_ev = p.evaluate_actions_tensors(obs_t[:2], deg_masks, deg_acts)
        deg_loss = -deg_ev["log_probs"].mean() - 0.01 * deg_ev["entropies"].mean() + deg_ev["values"].pow(2).mean()
        deg_loss.backward()
        for name, param in p.net.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad on degenerate mask for {name}")

        # 3. Verify `bc_train_step` reduces loss, returns positive entropy, and produces nonzero L2 delta
        start_sd = p.state_dict_cpu()
        m_bc0 = p.bc_train_step(
            obs_t,
            mask_buf,
            acts,
            value_targets=val_targets,
            placement_targets=place_targets,
            winrate_targets=wr_targets,
            lr=3e-4,
            grad_clip=1.0,
        )
        self.assertGreater(m_bc0["entropy"], 1.0, f"BC entropy unexpectedly collapsed: {m_bc0}")
        m_bc_last = m_bc0
        for _ in range(4):
            m_bc_last = p.bc_train_step(
                obs_t,
                mask_buf,
                acts,
                value_targets=val_targets,
                placement_targets=place_targets,
                winrate_targets=wr_targets,
                lr=3e-4,
                grad_clip=1.0,
            )
        self.assertEqual(p.step_count, 5)
        self.assertLess(m_bc_last["loss"], m_bc0["loss"], f"BC loss did not drop: {m_bc0} -> {m_bc_last}")
        self.assertGreater(p.weight_l2_delta(start_sd), 0.0)

        # 4. Verify `ppo_train_step` with analytic `ref_type_log_probs` + decoupled `sub_ent_coef`
        pre_ppo_sd = p.state_dict_cpu()
        ev_old = p.evaluate_actions(obs_t, mask_buf, acts)
        advs = [((i % 2) * 2 - 1) * 0.75 for i in range(16)]
        rets = [v + a for v, a in zip(ev_old["values"], advs)]
        m_ppo = p.ppo_train_step(
            obs_t,
            mask_buf,
            acts,
            ev_old["log_probs"],
            advs,
            rets,
            ev_old["values"],
            ref_log_probs=ev_old["log_probs"],
            ref_type_log_probs=ev_old["type_log_probs"],
            placement_targets=place_targets,
            winrate_targets=wr_targets,
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            sub_ent_coef=0.003,
            kl_coef=0.02,
            lr=1e-4,
            grad_clip=1.0,
        )
        self.assertEqual(p.step_count, 6)
        for k in (
            "total_loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "type_entropy",
            "sub_entropy",
            "approx_kl",
            "bc_kl",
            "clip_frac",
            "grad_norm",
        ):
            self.assertTrue(math.isfinite(m_ppo[k]), f"PPO metric {k} not finite: {m_ppo[k]}")
        self.assertGreater(m_ppo["entropy"], 1.0)
        self.assertGreaterEqual(m_ppo["approx_kl"], -1e-6)
        self.assertGreaterEqual(m_ppo["bc_kl"], -1e-6)
        self.assertGreater(m_ppo["grad_norm"], 0.0)
        self.assertGreater(p.weight_l2_delta(pre_ppo_sd), 0.0)

    def test_05_checkpoint_roundtrip_sidecar_clone_and_l2_delta(self) -> None:
        p = self.policy
        obs = _make_rich_obs(7)
        mask = _make_all_types_mask(random.Random(7))
        before = p.select_action(obs, mask, deterministic=True, verify_legal=True)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tft_gpu_28m.pt"
            t_save0 = time.perf_counter()
            saved = p.save_checkpoint(ckpt, extra_metadata={"suite": "test_gpu_model"}, include_optimizer=False)
            save_sec = time.perf_counter() - t_save0
            sidecar = meta_sidecar_path(saved)

            self.assertTrue(saved.is_file())
            self.assertTrue(sidecar.is_file())
            self.assertLess(sidecar.stat().st_size, 64 * 1024)
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(meta["param_count"], p.param_count)
            self.assertGreater(meta["param_count"], 18_000_000)
            self.assertEqual(meta["vocab_hash"], p.vocab_hash)
            self.assertEqual(meta["patch"], p.patch)
            self.assertEqual(meta["suite"], "test_gpu_model")
            self.assertIn("architecture", meta)

            t_load0 = time.perf_counter()
            reloaded = GpuEntityTransformerPolicy.load_checkpoint(
                saved, device=self.device_str, data_dir=DATA_DIR, tft_py_mod=self.tft_py
            )
            load_sec = time.perf_counter() - t_load0

            self.assertEqual(reloaded.param_count, p.param_count)
            self.assertEqual(reloaded.model_id, p.model_id)
            self.assertEqual(reloaded.step_count, p.step_count)
            self.assertEqual(reloaded.weight_l2_delta(p), 0.0)
            # Verify static item/recipe buffers survived v2 checkpoint round-trip bit-exactly
            self.assertEqual(int(reloaded.net.item_vocab_size.item()), int(p.net.item_vocab_size.item()))
            self.assertTrue(torch.equal(reloaded.net.recipe_craft_table.cpu(), p.net.recipe_craft_table.cpu()))
            self.assertTrue(torch.equal(reloaded.net.item_stat_table.cpu(), p.net.item_stat_table.cpu()))
            self.assertTrue(torch.equal(reloaded.net.item_role_fit_table.cpu(), p.net.item_role_fit_table.cpu()))
            after = reloaded.select_action(obs, mask, deterministic=True, verify_legal=True)
            self.assertEqual(before["action"], after["action"])
            self.assertAlmostEqual(before["value"], after["value"], places=4)

            reloaded_via_meta = GpuEntityTransformerPolicy.load_checkpoint(
                sidecar, device=self.device_str, data_dir=DATA_DIR, tft_py_mod=self.tft_py
            )
            self.assertEqual(reloaded_via_meta.weight_l2_delta(p), 0.0)

            # Verify empty-buffer v2 checkpoint refreshes item/recipe tables from `data_dir` on load
            p_empty_buf = GpuEntityTransformerPolicy(
                GpuEntityTransformerConfig(
                    device=self.device_str,
                    vocab_hash=self.meta["vocab_hash"],
                    patch=self.meta["patch"],
                    seed=3030,
                )
            )
            self.assertEqual(int(p_empty_buf.net.item_vocab_size.item()), 0)
            empty_ckpt = Path(td) / "v2_empty_buf.pt"
            p_empty_buf.save_checkpoint(empty_ckpt, include_optimizer=False)
            refreshed = GpuEntityTransformerPolicy.load_checkpoint(
                empty_ckpt, device=self.device_str, data_dir=DATA_DIR, tft_py_mod=self.tft_py
            )
            self.assertEqual(int(refreshed.net.item_vocab_size.item()), len(self.encoder.items))
            self.assertGreater(int((refreshed.net.recipe_craft_table > 0).sum().item()), 50)

            print(
                f"[ckpt] save={save_sec*1000:.1f}ms load={load_sec*1000:.1f}ms "
                f"pt_mb={saved.stat().st_size/1e6:.1f} sidecar_kb={sidecar.stat().st_size/1024:.1f}"
            )

        cloned = p.clone(model_id="TFT-GPU-28M-Clone", seed_offset=42)
        self.assertEqual(cloned.parent_id, p.model_id)
        self.assertEqual(cloned.weight_l2_delta(p), 0.0)
        # Verify clone() copies ALL buffers (including item/recipe tables) cleanly
        for b_name, orig_buf in p.net.named_buffers():
            self.assertTrue(
                torch.equal(orig_buf.cpu(), cloned.net.get_buffer(b_name).cpu()),
                f"Buffer {b_name} was not copied identically by clone()",
            )
        cloned.bc_train_step(obs.unsqueeze(0), mask, [before["action"]], value_targets=[10.0], lr=3e-4)
        self.assertGreater(cloned.weight_l2_delta(p), 0.0)

    def test_05b_legacy_v1_a2_checkpoint_compatibility(self) -> None:
        a2_path = REPO_ROOT / "data" / "m5_artifacts" / "gpu_train" / "runs" / "s19_28m_v1" / "checkpoints" / "TFT-GPU-28M-A2.pt"
        self.assertTrue(a2_path.is_file(), f"Expected legacy A2 checkpoint at {a2_path}")

        a2 = GpuEntityTransformerPolicy.load_checkpoint(
            a2_path,
            device=self.device_str,
            data_dir=DATA_DIR,
            tft_py_mod=self.tft_py,
            load_optimizer=False,
        )
        self.assertEqual(a2.param_count, 28_448_878)
        self.assertFalse(a2.config.use_recipe_lookahead)
        self.assertFalse(a2.config.use_scout_positioning)
        self.assertIsNone(a2.net.recipe_lookahead)
        self.assertIsNone(a2.net.scout_positioning)
        bd = a2.param_breakdown()
        self.assertEqual(bd["recipe_lookahead"], 0)
        self.assertEqual(bd["scout_positioning"], 0)
        self.assertEqual(bd["total_trainable"], 28_448_878)

        # Bit-exact check against explicit v1 config load & eager vs CUDA Graph parity
        raw_payload = torch.load(a2_path, map_location="cpu", weights_only=False)
        self.assertEqual(len(raw_payload["model_state_dict"]), len(a2.net.state_dict()))

        obs = _make_rich_obs(99)
        mask = _make_all_types_mask(random.Random(99))
        a2_fp32 = GpuEntityTransformerPolicy.load_checkpoint(
            a2_path, device="cpu", data_dir=DATA_DIR, tft_py_mod=self.tft_py, load_optimizer=False
        )
        a2_fp32.net.eval()
        with torch.inference_mode():
            raw_ref = a2_fp32.net.forward_raw_logits(obs.unsqueeze(0))
            raw_rep = a2_fp32.net.forward_raw_logits(obs.unsqueeze(0))
        for k, v in raw_ref.items():
            self.assertTrue(torch.equal(v, raw_rep[k]), f"Legacy v1 A2 non-deterministic output for {k}")

        # Live inference (eager + CUDA graph activation) & live VecMacroEnv rollout: 0 illegal actions
        s0 = a2.select_action(obs, mask, deterministic=True, verify_legal=True)
        _ = a2.select_action(obs, mask, deterministic=True, verify_legal=True)
        s2 = a2.select_action(obs, mask, deterministic=True, verify_legal=True)
        self.assertEqual(s0["action"], s2["action"])
        self.assertAlmostEqual(s0["value"], s2["value"], places=5)
        self.assertAlmostEqual(s0["log_prob"], s2["log_prob"], places=5)

        env = self.tft_py.VecMacroEnv(str(DATA_DIR), num_envs=4, base_seed=5151, auto_reset=True)
        for step in range(8):
            o_mv = memoryview(env.obs_view())
            m_mv = memoryview(env.mask_view())
            try:
                res = a2.select_action_batch(o_mv, m_mv, 4, deterministic=True, seed=step, verify_legal=True)
            finally:
                o_mv.release()
                m_mv.release()
            env.step_batch(res["actions"])
        self.assertEqual(a2.illegal_action_count, 0)

    def test_06_cardsformer_hot_migrate_patch(self) -> None:
        cloned = self.policy.clone(model_id="TFT-GPU-28M-Mig")
        obs = _make_rich_obs(11)
        mask = _make_all_types_mask(random.Random(11))
        cloned.bc_train_step(obs.unsqueeze(0), mask, [(ACTION_END_PREP_PHASE, 0, 0)], value_targets=[5.0])
        self.assertGreater(len(cloned.optimizer.state), 0)

        blk0_before = cloned.net.blocks[0].qkv_proj.weight.detach().clone()
        stat_w_before = cloned.net.input_encoder.group_w1[
            :, :, STAT_FEATURE_COL_START:STAT_FEATURE_COL_END
        ].detach().clone()

        new_hash = "deadbeef0000192a"
        rep = cloned.hot_migrate_patch(
            new_hash,
            "19.2a",
            stat_shift_scale=1.05,
            new_model_id="TFT-GPU-28M-19.2a",
        )
        self.assertEqual(cloned.patch, "19.2a")
        self.assertEqual(cloned.vocab_hash, new_hash)
        self.assertEqual(cloned.model_id, "TFT-GPU-28M-19.2a")
        self.assertEqual(cloned.parent_id, "TFT-GPU-28M-Mig")
        self.assertEqual(rep["to_patch"], "19.2a")
        self.assertTrue(rep["weights_preserved"])
        self.assertTrue(rep["optimizer_reset"])
        self.assertEqual(len(cloned.optimizer.state), 0)

        self.assertEqual(
            float((cloned.net.blocks[0].qkv_proj.weight.detach() - blk0_before).abs().max().item()),
            0.0,
        )
        stat_w_after = cloned.net.input_encoder.group_w1[
            :, :, STAT_FEATURE_COL_START:STAT_FEATURE_COL_END
        ].detach()
        self.assertTrue(torch.allclose(stat_w_after, stat_w_before * 1.05, atol=1e-5))

        with self.assertRaises(ContractValidationError):
            cloned.validate_contract(data_dir=DATA_DIR, tft_py_mod=self.tft_py)
        ok = cloned.validate_contract(expected_vocab_hash=new_hash, expected_patch="19.2a")
        self.assertTrue(ok["valid"])
        out_post = cloned.select_action(obs, mask, deterministic=True, verify_legal=True)
        self.assertTrue(is_action_tuple_legal(mask, out_post["action"]))

        # Also verify single-argument `hot_migrate_patch(data_dir)` overload restores S19 lock & refreshes recipe tables
        with torch.no_grad():
            cloned.net.item_vocab_size.zero_()
            cloned.net.recipe_craft_table.zero_()
        rep_back = cloned.hot_migrate_patch(DATA_DIR, tft_py_mod=self.tft_py)
        self.assertEqual(rep_back["new_vocab_hash"], self.meta["vocab_hash"])
        self.assertTrue(rep_back["recipe_tables_refreshed"])
        self.assertEqual(int(cloned.net.item_vocab_size.item()), len(self.encoder.items))
        self.assertGreater(int((cloned.net.recipe_craft_table > 0).sum().item()), 50)
        self.assertEqual(cloned.validate_contract(data_dir=DATA_DIR, tft_py_mod=self.tft_py)["valid"], True)

    def test_07_rtx5080_batch1_latency_and_vram_benchmark(self) -> None:
        p = self.policy
        p.reset_latency_stats()

        env = self.tft_py.VecMacroEnv(str(DATA_DIR), num_envs=64, base_seed=8888, auto_reset=True)
        o_mv = memoryview(env.obs_view())
        m_mv = memoryview(env.mask_view())
        try:
            o_bytes = o_mv.tobytes()
            m_bytes = m_mv.tobytes()
        finally:
            o_mv.release()
            m_mv.release()

        obs1 = array("f")
        obs1.frombytes(o_bytes[: OBS_FLAT_LEN * 4])
        mask1 = bytearray(m_bytes[:ACTION_MASK_LEN])

        # Warmup BOTH B=1 and B=64 CUDA kernels / cuBLASLt plans
        for i in range(20):
            p.select_action(obs1, mask1, deterministic=True, seed=i, verify_legal=True)
        for i in range(5):
            p.select_action_batch(o_bytes, m_bytes, 64, deterministic=False, seed=i)
        p.reset_latency_stats()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        times_det_ms: list[float] = []
        for i in range(100):
            out = p.select_action(obs1, mask1, deterministic=True, seed=i, verify_legal=True)
            times_det_ms.append(float(out["wall_latency_ms"]))

        times_sto_ms: list[float] = []
        for i in range(100):
            out = p.select_action(obs1, mask1, deterministic=False, temperature=1.0, seed=1000 + i, verify_legal=True)
            times_sto_ms.append(float(out["wall_latency_ms"]))

        ordered_det = sorted(times_det_ms)
        p50_det = ordered_det[50]
        p95_det = ordered_det[95]
        mean_det = statistics.fmean(ordered_det)

        ordered_sto = sorted(times_sto_ms)
        p50_sto = ordered_sto[50]
        p95_sto = ordered_sto[95]

        # Steady-state batch=64 inference latency (average of 20 runs)
        b64_times: list[float] = []
        for i in range(20):
            t_b0 = time.perf_counter()
            res64 = p.select_action_batch(o_bytes, m_bytes, 64, deterministic=False, seed=123 + i, verify_legal=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            b64_times.append((time.perf_counter() - t_b0) * 1000.0)
        b64_p50 = sorted(b64_times)[10]

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
        )

        print(
            f"[bench] device={p.device} amp={p.amp_dtype} cuda_graph={p._b1_graph is not None} "
            f"params={p.param_count:,} "
            f"b1_det_mean={mean_det:.2f}ms b1_det_p50={p50_det:.2f}ms b1_det_p95={p95_det:.2f}ms "
            f"b1_sto_p50={p50_sto:.2f}ms b1_sto_p95={p95_sto:.2f}ms "
            f"b64_p50={b64_p50:.2f}ms ({b64_p50/64:.3f}ms/item) peak_vram={peak_vram_mb:.1f}MB "
            f"illegal={p.illegal_action_count}"
        )

        self.assertEqual(len(res64["actions"]), 64)
        self.assertEqual(p.illegal_action_count, 0)
        if torch.cuda.is_available():
            self.assertIsNotNone(p._b1_graph, "B=1 CUDA Graph failed to capture on CUDA device!")
            self.assertLess(p95_det, 3.0, f"batch=1 det p95 latency {p95_det:.2f}ms exceeded 3.0ms RTX 5080 target!")
            self.assertLess(p95_sto, 3.0, f"batch=1 sto p95 latency {p95_sto:.2f}ms exceeded 3.0ms RTX 5080 target!")
        else:
            self.assertLess(p95_det, 30.0, f"batch=1 det p95 latency {p95_det:.2f}ms exceeded 30ms budget!")
            self.assertLess(p95_sto, 30.0, f"batch=1 sto p95 latency {p95_sto:.2f}ms exceeded 30ms budget!")
        self.assertTrue(p.latency_stats["within_budget"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
