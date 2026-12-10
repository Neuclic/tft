"""Comprehensive `unittest` suite for `autotft_rl` (Milestone M5, `PLAN_v3.0.md` §7, §11 M5).

Covers:
1. Pure-Python unit verification:
   - Challenger Asymmetric LP table, CVaR left-tail monotonicity, linear/cosine dense annealing, GAE
   - G2 Contract v1 validation & fail-fast mismatch errors, ActionCodec round-trip for all 10 types
   - Real M3 GUI trajectory (`game_*.jsonl`) BC ingestion with 100% legal action verification
   - AlphaStar `PopulationLeague` PFSP weights, Elo/LP updates, lobby mix, `HighRegretBuffer`
   - Optional PyTorch guard behavior
2. Live Rust `tft_py.EntityTransformer` & `VecMacroEnv` integration verification:
   - G2 contract lock, zero illegal actions across 120+ live & edge-case states, `< 30ms` latency
   - Behavior Cloning (`TFT-A0-BC`) convergence (loss drop & accuracy gain) + checkpoint round-trip
   - AlphaStar League PPO (`TFT-A1`) with `set_opponent_mix` + `set_neural_opponents` +
     KL-to-BC + Main Exploiter + High-Regret counterfactual resampling + paired evaluation
   - CardsFormer `hot_migrate_patch` (`19.1b -> 19.2a`) & `export_weights_json`/`load_weights_json`
   - `DualBrainTftBenchSolver` zero-leakage evaluation (`>= 90%` accuracy & `< 30ms` latency)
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
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = REPO_ROOT / "python"
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
M3_TRAJ_DIR = REPO_ROOT / "data" / "m3_artifacts" / "trajectories"
TFTBENCH_PATH = REPO_ROOT / "data" / "tftbench" / "tftbench_s19_v1.json"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from autotft_bridge.contracts import (  # noqa: E402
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
from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # noqa: E402
from autotft_flywheel.g2_contract import generate_g2_audit_snapshots  # noqa: E402
from autotft_flywheel.tftbench_eval import evaluate_tftbench, strip_ground_truth  # noqa: E402

from autotft_rl.bc_trainer import (  # noqa: E402
    BcDatasetBuilder,
    BehaviorCloningConfig,
    BehaviorCloningTrainer,
    ExpertMacroPolicy,
)
from autotft_rl.league import (  # noqa: E402
    HighRegretBuffer,
    HighRegretTurn,
    LeagueConfig,
    PopulationLeague,
)
from autotft_rl.model import (  # noqa: E402
    ACTION_MASK_LEN,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TORCH_AVAILABLE,
    ContractValidationError,
    EntityTransformerConfig,
    EntityTransformerPolicy,
    TorchEntityTransformer,
    action_tuple_to_gui_action,
    gui_action_to_action_tuple,
    import_tft_py,
    is_action_tuple_legal,
    resolve_contract_metadata,
)
from autotft_rl.ppo_trainer import (  # noqa: E402
    LeaguePpoTrainer,
    PpoConfig,
    evaluate_policy_on_vec_env,
    run_paired_policy_comparison,
)
from autotft_rl.rewards import (  # noqa: E402
    CHALLENGER_LP_TABLE,
    AsymmetricLpCvarRewardShaper,
    RewardShaperConfig,
    compute_empirical_cvar,
    compute_gae,
    placement_to_challenger_lp,
)
from autotft_rl.tftbench_agent import DualBrainTftBenchSolver  # noqa: E402


def _has_live_entity_transformer() -> bool:
    try:
        mod = import_tft_py()
        return hasattr(mod, "EntityTransformer")
    except Exception:
        return False


class _StubBackend:
    """Minimal deterministic stub backend used ONLY for pure-Python contract/league unit tests."""

    def __init__(self, vocab_hash: str, patch: str = "19.1b", contract_version: int = 1) -> None:
        self.d_model = 64
        self.n_heads = 4
        self.n_layers = 2
        self.ffn_dim = 128
        self.param_count = 12345
        self.vocab_hash = vocab_hash
        self.patch = patch
        self.contract_version = contract_version
        self.obs_shape = [75, 32]
        self.action_mask_len = 2040
        self.step_count = 0
        self._expert = ExpertMacroPolicy("standard_econ")

    def set_lr(self, lr: float) -> None:
        pass

    def select_action(
        self, obs: Any, mask: Any, deterministic: bool = True, temperature: float = 1.0, seed: int = 0
    ) -> dict[str, Any]:
        act = self._expert.select_action(obs, mask)
        return {
            "action": act,
            "log_prob": -0.5,
            "value": 0.25,
            "entropy": 0.4,
            "winrate_pred": 0.55,
            "latency_ms": 0.4,
        }

    def clone_model(self, seed_offset: int = 0) -> "_StubBackend":
        return _StubBackend(self.vocab_hash, self.patch, self.contract_version)


# ---------------------------------------------------------------------------
# 1. Pure-Python Unit Tests (Rewards, GAE, Codec, G2 Contract, BC Ingestion, League)
# ---------------------------------------------------------------------------


class TestRewardsAndGae(unittest.TestCase):
    def test_challenger_lp_table_and_cvar_tail_penalty(self) -> None:
        self.assertEqual(CHALLENGER_LP_TABLE, (35, 25, 18, 10, -12, -25, -45, -80))
        for p, expected in enumerate(CHALLENGER_LP_TABLE, start=1):
            self.assertEqual(placement_to_challenger_lp(p), expected)
        with self.assertRaises(ValueError):
            placement_to_challenger_lp(0)
        with self.assertRaises(ValueError):
            placement_to_challenger_lp(9)

        var_t, cvar_v = compute_empirical_cvar([35, 25, 18, 10, -12, -25, -45, -80], alpha=0.25)
        self.assertEqual(var_t, -45.0)
        self.assertAlmostEqual(cvar_v, (-80.0 + -45.0) / 2.0, places=6)

        shaper = AsymmetricLpCvarRewardShaper(
            RewardShaperConfig(cvar_alpha=0.25, cvar_weight=0.35, cvar_min_samples=4)
        )
        # Seed rolling buffer with balanced 1..8 outcomes
        for p in range(1, 9):
            shaper.terminal_reward(p, record=True)

        r1 = shaper.terminal_reward(1, record=False)
        r4 = shaper.terminal_reward(4, record=False)
        r5 = shaper.terminal_reward(5, record=False)
        r7 = shaper.terminal_reward(7, record=False)
        r8 = shaper.terminal_reward(8, record=False)

        self.assertEqual(r1["cvar_penalty"], 0.0)
        self.assertEqual(r4["cvar_penalty"], 0.0)
        self.assertGreater(r8["cvar_penalty"], r7["cvar_penalty"])
        self.assertGreater(r1["total_terminal_reward"], r4["total_terminal_reward"])
        self.assertGreater(r4["total_terminal_reward"], r5["total_terminal_reward"])
        self.assertGreater(r5["total_terminal_reward"], r7["total_terminal_reward"])
        self.assertGreater(r7["total_terminal_reward"], r8["total_terminal_reward"])

    def test_dense_shaping_annealing_schedules(self) -> None:
        cos_shaper = AsymmetricLpCvarRewardShaper(
            RewardShaperConfig(anneal_steps=100, anneal_schedule="cosine", min_dense_scale=0.0)
        )
        lin_shaper = AsymmetricLpCvarRewardShaper(
            RewardShaperConfig(anneal_steps=100, anneal_schedule="linear", min_dense_scale=0.0)
        )
        self.assertAlmostEqual(cos_shaper.dense_anneal_factor(0), 1.0, places=6)
        self.assertAlmostEqual(cos_shaper.dense_anneal_factor(50), 0.5, places=6)
        self.assertAlmostEqual(cos_shaper.dense_anneal_factor(100), 0.0, places=6)
        self.assertAlmostEqual(lin_shaper.dense_anneal_factor(25), 0.75, places=6)
        self.assertAlmostEqual(lin_shaper.dense_anneal_factor(100), 0.0, places=6)

        prev = {"stage": 2, "round": 1, "gold": 10, "hp": 100, "board_power": 5.0}
        win_curr = {
            "stage": 2,
            "round": 2,
            "gold": 30,
            "hp": 100,
            "last_combat_hp_delta": 0.0,
            "board_power": 8.0,
        }
        lose_curr = {
            "stage": 2,
            "round": 2,
            "gold": 5,
            "hp": 84,
            "last_combat_hp_delta": -16.0,
            "board_power": 4.0,
        }
        d_win = cos_shaper.dense_step_reward(prev, win_curr, step=0)
        d_lose = cos_shaper.dense_step_reward(prev, lose_curr, step=0)
        self.assertGreater(d_win["total_dense_reward"], d_lose["total_dense_reward"])
        # At step >= anneal_steps, dense shaping decays cleanly to 0.0
        d_end = cos_shaper.dense_step_reward(prev, win_curr, step=100)
        self.assertEqual(d_end["total_dense_reward"], 0.0)

    def test_compute_gae_1d_and_2d_exactness(self) -> None:
        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 0.8, 1.0]
        dones = [False, True, False]
        last_v = 0.4
        adv, ret = compute_gae(
            rewards, values, dones, last_v, gamma=0.9, gae_lambda=0.5, normalize_advantages=False
        )
        # Step 2: delta2 = 3.0 + 0.9*0.4 - 1.0 = 2.36 -> adv2 = 2.36
        # Step 1 (done=True): delta1 = 2.0 + 0 - 0.8 = 1.2 -> adv1 = 1.2
        # Step 0: delta0 = 1.0 + 0.9*0.8 - 0.5 = 1.22 -> adv0 = 1.22 + 0.9*0.5*1.2 = 1.76
        self.assertAlmostEqual(adv[2], 2.36, places=6)
        self.assertAlmostEqual(adv[1], 1.20, places=6)
        self.assertAlmostEqual(adv[0], 1.76, places=6)
        for a, v, r in zip(adv, values, ret):
            self.assertAlmostEqual(r, a + v, places=6)

        # 2D vectorized rollout with normalization
        adv2, ret2 = compute_gae(
            [[1.0, -1.0], [0.5, -0.5], [2.0, -2.0]],
            [[0.1, -0.1], [0.2, -0.2], [0.3, -0.3]],
            [[False, False], [False, True], [True, False]],
            [0.0, 0.5],
            normalize_advantages=True,
        )
        flat = [x for row in adv2 for x in row]
        self.assertAlmostEqual(statistics.fmean(flat), 0.0, places=5)
        var = sum(x * x for x in flat) / len(flat)
        self.assertAlmostEqual(math.sqrt(var), 1.0, places=4)
        self.assertEqual(len(ret2), 3)


class TestContractCodecAndIngestion(unittest.TestCase):
    def test_action_codec_all_10_types_round_trip(self) -> None:
        samples = [
            BuyShopAction(slot=3),
            RefreshShopAction(),
            BuyXpAction(),
            PickModalChoiceAction(index=2),
            ToggleShopLockAction(),
            SellSlotAction(source_kind="board", index=31),
            SellSlotAction(source_kind="bench", index=4),
            MoveOrSwapUnitAction(src_kind="bench", src_idx=2, dst_kind="board", dst_idx=49),
            ApplyItemOrConsumableAction(item_slot=5, dst_kind="board", dst_idx=28),
            CollectLootOrbAction(orb_idx=1, x=420, y=540),
            EndPrepPhaseAction(),
        ]
        for act in samples:
            tup = gui_action_to_action_tuple(act)
            rt = action_tuple_to_gui_action(tup)
            self.assertEqual(gui_action_to_action_tuple(rt), tup)

    def test_g2_contract_validation_fail_fast(self) -> None:
        meta = resolve_contract_metadata(DATA_DIR)
        self.assertEqual(meta["contract_version"], OBS_CONTRACT_VERSION)
        self.assertEqual(meta["obs_shape"], [75, 32])
        self.assertEqual(meta["action_mask_len"], 2040)

        good_stub = _StubBackend(vocab_hash=meta["vocab_hash"], patch=meta["patch"])
        pol = EntityTransformerPolicy(
            EntityTransformerConfig(vocab_hash=meta["vocab_hash"], patch=meta["patch"]),
            backend=good_stub,
        )
        res = pol.validate_contract(data_dir=DATA_DIR)
        self.assertTrue(res["valid"])

        # Mismatched vocab hash MUST fail fast
        bad_stub = _StubBackend(vocab_hash="000000000000bad0", patch=meta["patch"])
        bad_pol = EntityTransformerPolicy(
            EntityTransformerConfig(vocab_hash="000000000000bad0", patch=meta["patch"]),
            backend=bad_stub,
        )
        with self.assertRaises(ContractValidationError):
            bad_pol.validate_contract(data_dir=DATA_DIR)

        enc = PlayerViewTensorEncoder(DATA_DIR)
        _, snap_obs, seat = generate_g2_audit_snapshots()[0]
        with self.assertRaises(ContractValidationError):
            bad_pol.select_action_from_observation(snap_obs, enc, self_seat=seat)

        gui_act, info = pol.select_action_from_observation(snap_obs, enc, self_seat=seat)
        self.assertTrue(enc.is_gui_action_legal(snap_obs, gui_act))
        self.assertTrue(pol.latency_stats["within_budget"])

    def test_torch_optional_guard(self) -> None:
        if not TORCH_AVAILABLE:
            with self.assertRaises(RuntimeError):
                TorchEntityTransformer()
        else:
            m = TorchEntityTransformer()
            self.assertIsNotNone(m)

    def test_bc_gui_trajectory_ingestion_real_m3_files(self) -> None:
        self.assertTrue(M3_TRAJ_DIR.exists(), f"Missing M3 trajectories dir: {M3_TRAJ_DIR}")
        builder = BcDatasetBuilder(DATA_DIR)
        samples, stats = builder.load_gui_trajectories(M3_TRAJ_DIR, max_files=3, max_samples=1200)
        self.assertGreater(len(samples), 300)
        self.assertEqual(stats["files_loaded"], 3)
        self.assertIn("steps_filtered_board_swap", stats)
        self.assertIn("steps_filtered_blank_modal", stats)
        self.assertIn("steps_filtered_sell", stats)
        for s in samples:
            self.assertEqual(len(s.obs), OBS_FLAT_LEN)
            self.assertEqual(len(s.mask), ACTION_MASK_LEN)
            self.assertTrue(is_action_tuple_legal(s.mask, s.action), f"Illegal BC target {s.action}")
            # Verify board->board tactical shuffles and board sells are cleanly stripped
            self.assertFalse(
                s.action[0] == 6 and s.action[1] < 28 and s.action[2] < 28,
                f"Board-to-board shuffle leaked into BC GUI samples: {s.action}",
            )
            self.assertFalse(
                s.action[0] == 5 and s.action[1] < 28,
                f"Board SellSlot leaked into BC GUI samples: {s.action}",
            )

    def test_league_pfsp_elo_and_high_regret_buffer(self) -> None:
        meta = resolve_contract_metadata(DATA_DIR)
        main_pol = EntityTransformerPolicy(
            EntityTransformerConfig(model_id="TFT-A1", vocab_hash=meta["vocab_hash"], patch=meta["patch"]),
            backend=_StubBackend(meta["vocab_hash"], meta["patch"]),
        )
        league = PopulationLeague(LeagueConfig(pfsp_p=2.0, seed=2026), main_policy=main_pol)
        past = league.register_past_checkpoint(main_pol, entry_id="past_0", step=10)
        exp_pol = main_pol.clone(model_id="TFT-Exp-1")
        exp = league.register_exploiter(exp_pol, entry_id="TFT-Exp-1", step=10)

        # Make one calibrated bot much harder for Main -> PFSP must give it higher sampling weight
        league.calibrated_bots[0].main_score_ema = 0.15  # hard opponent
        league.calibrated_bots[1].main_score_ema = 0.90  # easy opponent
        weights = league.pfsp_weights(league.calibrated_bots)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        self.assertGreater(weights[0], weights[1] * 3.0)

        plan = league.sample_lobby_mix(num_envs=8, rng=random.Random(7))
        self.assertEqual(len(plan.seat_profiles_per_env), 8)
        self.assertEqual(len(plan.seat_assignments), 8)
        self.assertGreater(len(plan.neural_models), 0)
        self.assertGreater(plan.role_counts["calibrated_bot"], 0)
        self.assertGreater(plan.role_counts["past_checkpoint"] + plan.role_counts["main_exploiter"], 0)

        elo_before = league.main_entry.elo
        lp_before = league.main_entry.challenger_lp
        league.record_match_results([1, 2, 1, 3, 2, 1, 2, 1], plan)
        self.assertGreater(league.main_entry.elo, elo_before)
        self.assertGreater(league.main_entry.challenger_lp, lp_before)
        self.assertIsNotNone(past.entry_id)
        self.assertIsNotNone(exp.entry_id)

        # Test HighRegretBuffer extraction + bridge-dual JSONL ingestion + counterfactual sampling
        enc = PlayerViewTensorEncoder(DATA_DIR)
        _, snap_obs, seat = generate_g2_audit_snapshots()[0]
        obs_vec = list(enc.encode_observation(snap_obs, self_seat=seat))
        mask_vec = list(enc.compute_legal_action_mask(snap_obs))

        hr_buf = HighRegretBuffer(max_size=64, hp_loss_threshold=10.0)
        added = hr_buf.extract_from_episode(
            [
                {
                    "obs": obs_vec,
                    "mask": mask_vec,
                    "action": (9, 0, 0),
                    "value": 0.6,
                    "hp_delta": -18.0,
                    "stage": 4,
                    "round": 2,
                    "gold": 40,
                    "level": 7,
                    "hp": 22,
                }
            ],
            final_placement=8,
        )
        self.assertEqual(added, 1)

        # Ingest bridge-dual `HighRegretRecord` JSONL format
        with tempfile.TemporaryDirectory() as td:
            jsonl_path = Path(td) / "high_regret_turns.jsonl"
            bridge_rec = {
                "game_id": 1,
                "stage": 4,
                "round_num": 5,
                "hp_before": 32,
                "hp_after": 12,
                "hp_delta": -20.0,
                "regret_score": 2.4,
                "reason": "severe_hp_loss",
                "obs_vec": obs_vec,
                "mask_vec": mask_vec,
                "last_action_tuple": [9, 0, 0],
                "final_placement": 7,
            }
            jsonl_path.write_text(json.dumps(bridge_rec) + "\n", encoding="utf-8")
            ext_added = hr_buf.ingest_external_records(jsonl_path)
            self.assertEqual(ext_added, 1)

        batch = hr_buf.sample_batch(2, seed=42)
        self.assertEqual(len(batch), 2)
        obs_b, mask_b, acts_b, w_b, v_b = HighRegretBuffer.pack_counterfactual_batch(batch)
        self.assertEqual(len(obs_b), 2 * OBS_FLAT_LEN)
        self.assertEqual(len(mask_b), 2 * ACTION_MASK_LEN)
        self.assertEqual(len(w_b), 2)
        self.assertEqual(len(v_b), 2)
        for i, a in enumerate(acts_b):
            self.assertTrue(
                is_action_tuple_legal(mask_b[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN], a)
            )


# ---------------------------------------------------------------------------
# 2. Live Rust `tft_py.EntityTransformer` & `VecMacroEnv` Integration Tests
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _has_live_entity_transformer(),
    "Waiting for rust-nn to build tft_py.EntityTransformer into tft_py.pyd",
)
class TestLiveAutotftRlIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tft_py = import_tft_py()
        cls.meta = resolve_contract_metadata(DATA_DIR, tft_py_mod=cls.tft_py)
        cls.encoder = PlayerViewTensorEncoder(DATA_DIR)

    def test_live_contract_lock_zero_illegal_actions_and_latency(self) -> None:
        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            EntityTransformerConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128, seed=2026),
            model_id="TFT-A0-Test",
            tft_py_mod=self.tft_py,
        )
        v = policy.validate_contract(data_dir=DATA_DIR, tft_py_mod=self.tft_py)
        self.assertTrue(v["valid"])
        self.assertGreater(policy.param_count, 10_000)

        # 1. Verify all G2 edge-case audit snapshots (including modal exclusivity, full bench, unique items)
        for label, obs, seat in generate_g2_audit_snapshots():
            if obs.phase == "gameover":
                continue
            gui_act, info = policy.select_action_from_observation(
                obs, self.encoder, self_seat=seat, deterministic=True
            )
            self.assertTrue(
                self.encoder.is_gui_action_legal(obs, gui_act),
                f"Illegal GuiAction on snapshot {label}: {gui_act}",
            )
            self.assertTrue(0.0 <= float(info["winrate_pred"]) <= 1.0)

        # 2. Step live VecMacroEnv across 120 states verifying 0 illegal actions & < 30ms latency
        env = self.tft_py.VecMacroEnv(str(DATA_DIR), num_envs=4, base_seed=7777, auto_reset=True)
        for step in range(30):
            o_mv = memoryview(env.obs_view())
            m_mv = memoryview(env.mask_view())
            try:
                o_bytes = o_mv.tobytes()
                m_bytes = m_mv.tobytes()
            finally:
                o_mv.release()
                m_mv.release()

            acts: list[tuple[int, int, int]] = []
            for i in range(4):
                o_arr = array("f")
                o_arr.frombytes(o_bytes[i * OBS_FLAT_LEN * 4 : (i + 1) * OBS_FLAT_LEN * 4])
                m_arr = bytearray(m_bytes[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN])
                out = policy.select_action(o_arr, m_arr, deterministic=(step % 2 == 0), seed=step + i)
                acts.append(out["action"])
            env.step_batch(acts)

        lat = policy.latency_stats
        self.assertEqual(policy.illegal_action_count, 0)
        self.assertLess(lat["mean_ms"], 30.0)
        self.assertLess(lat["p95_ms"], 30.0)

    def test_live_bc_training_convergence_and_checkpoint_roundtrip(self) -> None:
        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            EntityTransformerConfig(d_model=48, n_heads=4, n_layers=2, ffn_dim=96, seed=101),
            model_id="TFT-A0",
            tft_py_mod=self.tft_py,
        )
        bc_cfg = BehaviorCloningConfig(
            epochs=10,
            batch_size=32,
            lr=3e-3,
            lr_end=5e-4,
            rust_styles=("tempo_aggressive", "challenger_hybrid"),
            rust_episodes_per_style=3,
            max_rust_samples_per_style=260,
            max_gui_files=2,
            max_gui_samples=160,
            seed=2026,
        )
        trainer = BehaviorCloningTrainer(policy, DATA_DIR, config=bc_cfg, tft_py_mod=self.tft_py)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tft_a0_bc.json"
            rep_path = Path(td) / "bc_report.json"
            report = trainer.train(
                gui_trajectory_paths=M3_TRAJ_DIR,
                output_model_id="TFT-A0-BC",
                checkpoint_path=ckpt,
                report_path=rep_path,
            )
            self.assertTrue(ckpt.exists())
            self.assertTrue(rep_path.exists())
            self.assertGreater(report.dataset_size, 100)
            self.assertIn("gui_trajectory", report.source_counts)
            self.assertLess(
                report.final_train_loss,
                report.initial_train_loss,
                f"Expected BC loss to drop: {report.initial_train_loss} -> {report.final_train_loss}",
            )
            self.assertGreater(report.final_val_type_acc, 0.45)
            self.assertEqual(report.intra_board_shuffle_fraction, 0.0)
            self.assertIn("best_val_epoch", report.dataset_stats)
            self.assertGreaterEqual(int(report.dataset_stats["best_val_epoch"]), 1)
            # Ensure max_gui_ratio keeps clean Rust expert signal primary even if max_gui_samples is large
            gui_share = report.source_counts.get("gui_trajectory", 0) / max(1, report.dataset_size)
            self.assertLessEqual(gui_share, 0.20)

            reloaded = EntityTransformerPolicy.load_checkpoint(
                ckpt, data_dir=DATA_DIR, tft_py_mod=self.tft_py
            )
            self.assertEqual(reloaded.model_id, "TFT-A0-BC")
            self.assertEqual(reloaded.vocab_hash, policy.vocab_hash)
            self.assertEqual(reloaded.patch, "19.1b")
            self.assertEqual(reloaded.step_count, policy.step_count)

    def test_live_league_ppo_exploiter_high_regret_and_paired_eval(self) -> None:
        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            EntityTransformerConfig(d_model=48, n_heads=4, n_layers=2, ffn_dim=96, seed=303),
            model_id="TFT-A0-BC",
            tft_py_mod=self.tft_py,
        )
        # Quick 3-epoch BC warm start so PPO starts with sane action priors
        bc_trainer = BehaviorCloningTrainer(
            policy,
            DATA_DIR,
            config=BehaviorCloningConfig(
                epochs=3,
                batch_size=32,
                lr=2e-3,
                rust_styles=("tempo_aggressive",),
                rust_episodes_per_style=2,
                max_rust_samples_per_style=120,
                max_gui_files=1,
                max_gui_samples=80,
                seed=303,
            ),
            tft_py_mod=self.tft_py,
        )
        bc_trainer.train(gui_trajectory_paths=M3_TRAJ_DIR, output_model_id="TFT-A0-BC")

        league = PopulationLeague(LeagueConfig(seed=303), main_policy=policy)
        ppo_cfg = PpoConfig(
            num_envs=4,
            rollout_steps=48,
            total_iterations=2,
            ppo_epochs=2,
            minibatch_size=64,
            exploiter_train_interval=1,
            exploiter_rollout_steps=24,
            snapshot_interval=1,
            eval_interval=2,
            eval_games=4,
            base_seed=404,
            reward_config=RewardShaperConfig(anneal_steps=200),
        )
        ppo_trainer = LeaguePpoTrainer(
            DATA_DIR,
            policy,
            league=league,
            config=ppo_cfg,
            tft_py_mod=self.tft_py,
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tft_a1.json"
            rep_path = Path(td) / "ppo_report.json"
            report = ppo_trainer.train(
                output_model_id="TFT-A1",
                checkpoint_path=ckpt,
                report_path=rep_path,
            )
            self.assertTrue(ckpt.exists())
            self.assertTrue(rep_path.exists())
            self.assertEqual(report.model_id, "TFT-A1")
            self.assertEqual(report.iterations_completed, 2)
            self.assertGreater(report.total_env_steps, 0)
            self.assertGreaterEqual(len(league.exploiters), 1)
            self.assertGreaterEqual(len(league.past_checkpoints), 2)
            self.assertGreaterEqual(len(report.eval_history), 1)
            self.assertIn("selected_eval_iteration", report.final_metrics)
            self.assertIn("initial_eval", report.final_metrics)

            # Verify paired policy comparison helper
            paired = run_paired_policy_comparison(
                policy,
                "gen0_mask_baseline",
                DATA_DIR,
                num_games=4,
                base_seed=9900,
                batch_size=4,
                tft_py_mod=self.tft_py,
            )
            self.assertEqual(paired["num_games"], 4)
            self.assertIn("mean_lp_delta", paired["paired_delta"])

    def test_live_cardsformer_patch_hot_migration_and_weights_json(self) -> None:
        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            EntityTransformerConfig(d_model=48, n_heads=4, n_layers=2, ffn_dim=96, seed=555),
            model_id="TFT-A1",
            tft_py_mod=self.tft_py,
        )
        # Export/load weights JSON round-trip
        weights_payload = policy.export_weights_json()
        self.assertGreater(len(weights_payload), 100)
        _, snap_obs, seat = generate_g2_audit_snapshots()[0]
        obs_vec = self.encoder.encode_observation(snap_obs, self_seat=seat)
        mask_vec = self.encoder.compute_legal_action_mask(snap_obs)
        before = policy.select_action(obs_vec, mask_vec, deterministic=True)

        clone = policy.clone(model_id="TFT-A1-copy", seed_offset=99)
        clone.load_weights_json(weights_payload)
        after_reload = clone.select_action(obs_vec, mask_vec, deterministic=True)
        self.assertEqual(before["action"], after_reload["action"])
        self.assertAlmostEqual(before["value"], after_reload["value"], places=5)

        # CardsFormer 14-day hot patch migration (19.1b -> 19.2a)
        new_hash = "deadbeef0000192a"
        mig = policy.hot_migrate_patch(
            new_hash, "19.2a", stat_shift_scale=1.02, new_model_id="TFT-A1-19.2a"
        )
        self.assertEqual(policy.patch, "19.2a")
        self.assertEqual(policy.vocab_hash, new_hash)
        self.assertEqual(policy.model_id, "TFT-A1-19.2a")
        self.assertEqual(mig["to_patch"], "19.2a")

        # Old 19.1b datapack MUST now be rejected by G2 lock
        with self.assertRaises(ContractValidationError):
            policy.validate_contract(data_dir=DATA_DIR, tft_py_mod=self.tft_py)
        # New 19.2a contract MUST pass and remain 100% legal & < 30ms
        ok = policy.validate_contract(expected_vocab_hash=new_hash, expected_patch="19.2a")
        self.assertTrue(ok["valid"])
        out_post = policy.select_action(obs_vec, mask_vec, deterministic=True)
        self.assertTrue(is_action_tuple_legal(mask_vec, out_post["action"]))
        self.assertLess(out_post["latency_ms"], 30.0)

    def test_live_dual_brain_tftbench_solver_zero_leakage_accuracy_and_latency(self) -> None:
        self.assertTrue(TFTBENCH_PATH.exists(), f"Missing TFTBench suite: {TFTBENCH_PATH}")
        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            EntityTransformerConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128, seed=2026),
            model_id="TFT-A1-Bench",
            tft_py_mod=self.tft_py,
        )
        solver = DualBrainTftBenchSolver(
            DATA_DIR,
            policy=policy,
            use_sim=True,
            sim_backend=self.tft_py,
        )
        # Evaluate stratified 20 cases/category (100 total) in unit test for speed while verifying >= 90% & < 30ms
        report = evaluate_tftbench(
            TFTBENCH_PATH,
            solver,
            max_cases_per_category=20,
            stratified_seed=42,
            latency_budget_ms=30.0,
        )
        self.assertEqual(report.error_count, 0)
        self.assertEqual(solver.neural_calls, report.total_cases)
        self.assertGreaterEqual(
            report.overall_accuracy,
            0.90,
            f"DualBrainTftBenchSolver accuracy {report.overall_accuracy:.2%} < 90% "
            f"(per_cat={ {k: v.accuracy for k, v in report.per_category.items()} })",
        )
        self.assertTrue(
            report.latency_within_budget,
            f"Latency exceeded 30ms budget: mean={report.mean_ms:.2f}ms, p95={report.p95_ms:.2f}ms",
        )
        self.assertLess(solver.latency_summary()["neural"]["p95_ms"], 30.0)


if __name__ == "__main__":
    unittest.main()
