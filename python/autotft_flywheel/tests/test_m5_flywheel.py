"""Comprehensive unit & live end-to-end tests for Milestone M5 AutoTFT 6-Agent Flywheel
(`PLAN_v3.0.md` §9, §11 M5).

Run via:
    python -m unittest discover -s E:\\TFT\\python\\autotft_flywheel\\tests -v
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Optional, Sequence

_PY_ROOT = Path(__file__).resolve().parents[2]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from autotft_flywheel.g2_contract import (
    ACTION_MASK_LEN,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TOKEN_DIM,
    build_canonical_contract_metadata,
)
from autotft_flywheel.g5_calibrator import import_tft_py
from autotft_flywheel.g5_models import G5DivergenceTicket
from autotft_flywheel.flywheel_orchestrator import (
    FlywheelConfig,
    run_m5_flywheel,
)
from autotft_flywheel.opponent_calibration import (
    VALID_RUST_OPPONENT_STYLES,
    RealityCalibratedOpponentPool,
    apply_opponent_pool_to_vec_env,
    calibrate_opponent_pool_from_trajectories,
)
from autotft_flywheel.patch_migration import (
    _choose_fast_legal_expert_action,
    materialize_isolated_balance_patch,
    run_patch_hot_migration,
)
from autotft_flywheel.research_memory import (
    VALID_ENTRY_TYPES,
    TypedResearchMemory,
)
from autotft_flywheel.six_agents import (
    AgentReport,
    AuditAgent,
    DeploymentAgent,
    EnvironmentAgent,
    OpponentAgent,
    ResearchLeadAgent,
    WorkOrder,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
M3_DIR = REPO_ROOT / "data" / "m3_artifacts"
BENCH_PATH = REPO_ROOT / "data" / "tftbench" / "tftbench_s19_v1.json"


def _has_live_entity_transformer() -> bool:
    try:
        mod = import_tft_py()
        return hasattr(mod, "EntityTransformer")
    except Exception:
        return False


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Lightweight Legal-Mask Test Double for Pure-Python Unit Tests
# ---------------------------------------------------------------------------


class _StubContractLockedPolicy:
    """Fast deterministic duck-typed policy respecting G2 Contract v1 for unit tests."""

    def __init__(
        self,
        *,
        vocab_hash: str,
        patch: str = "19.1b",
        model_id: str = "TFT-STUB",
        parent_id: Optional[str] = None,
    ) -> None:
        self.vocab_hash = vocab_hash
        self.patch = patch
        self.model_id = model_id
        self.parent_id = parent_id
        self.contract_version = OBS_CONTRACT_VERSION
        self.obs_shape = [NUM_TOKENS, TOKEN_DIM]
        self.action_mask_len = ACTION_MASK_LEN
        self.step_count = 0
        self.param_count = 12345
        self.backend = self

    def validate_contract(
        self,
        *,
        expected_vocab_hash: Optional[str] = None,
        expected_patch: Optional[str] = None,
        expected_contract_version: int = 1,
        data_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if expected_vocab_hash is not None and self.vocab_hash != expected_vocab_hash:
            raise ValueError(f"vocab_hash mismatch: {self.vocab_hash} != {expected_vocab_hash}")
        if expected_patch is not None and self.patch != expected_patch:
            raise ValueError(f"patch mismatch: {self.patch} != {expected_patch}")
        if self.contract_version != expected_contract_version:
            raise ValueError("contract_version mismatch")
        return {"valid": True, "vocab_hash": self.vocab_hash, "patch": self.patch}

    def select_action(
        self,
        obs: Sequence[float],
        mask: Sequence[int],
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        act = _choose_fast_legal_expert_action(mask)
        return {
            "action": act,
            "log_prob": -0.1,
            "value": 0.25,
            "entropy": 0.05,
            "winrate_pred": 0.58,
            "latency_ms": 0.2,
        }

    def bc_train_step(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Any,
        *,
        weights: Any = None,
        value_targets: Any = None,
        lr: Optional[float] = None,
        grad_clip: float = 1.0,
    ) -> dict[str, Any]:
        self.step_count += 1
        loss = max(0.05, 1.2 - 0.25 * self.step_count)
        return {
            "loss": loss,
            "policy_loss": loss * 0.9,
            "value_loss": loss * 0.1,
            "top1_acc": min(0.95, 0.55 + 0.1 * self.step_count),
            "type_acc": 0.92,
            "entropy": 0.3,
            "grad_norm": 0.5,
        }

    def clone(
        self,
        *,
        model_id: Optional[str] = None,
        seed_offset: int = 0,
        parent_id: Optional[str] = None,
    ) -> "_StubContractLockedPolicy":
        return _StubContractLockedPolicy(
            vocab_hash=self.vocab_hash,
            patch=self.patch,
            model_id=model_id or self.model_id,
            parent_id=parent_id or self.model_id,
        )

    def hot_migrate_patch(
        self,
        new_vocab_hash: str,
        new_patch: str,
        *,
        stat_shift_scale: float = 1.0,
        new_model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        old_hash = self.vocab_hash
        old_patch = self.patch
        self.vocab_hash = str(new_vocab_hash)
        self.patch = str(new_patch)
        if new_model_id:
            self.model_id = str(new_model_id)
        self.step_count = 0
        return {
            "old_vocab_hash": old_hash,
            "new_vocab_hash": self.vocab_hash,
            "old_patch": old_patch,
            "new_patch": self.patch,
            "weights_preserved": True,
            "stat_shift_scale": stat_shift_scale,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "model_id": self.model_id,
                    "vocab_hash": self.vocab_hash,
                    "patch": self.patch,
                    "contract_version": self.contract_version,
                    "extra_metadata": extra_metadata or {},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return p


# ---------------------------------------------------------------------------
# 1. TypedResearchMemory Backward Compatibility & M5 Extensions
# ---------------------------------------------------------------------------


class TestTypedResearchMemoryM5(unittest.TestCase):
    def test_valid_entry_types_preserves_m3_m4_and_adds_all_7_m5_types(self) -> None:
        m3_m4 = {
            "patch_audit",
            "calibration_run",
            "locked_sim_config",
            "ood_divergence_ticket",
            "gate_verdict",
        }
        m5 = {
            "league_checkpoint",
            "flywheel_iteration",
            "opponent_pool_snapshot",
            "high_regret_batch",
            "patch_migration",
            "agent_work_order",
            "ranked_ladder_snapshot",
        }
        self.assertTrue(m3_m4.issubset(VALID_ENTRY_TYPES))
        self.assertTrue(m5.issubset(VALID_ENTRY_TYPES))

    def test_all_m5_helpers_hash_chain_index_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = TypedResearchMemory(tmp)
            # Mix M3/M4 entry + all 7 M5 typed helpers in one continuous SHA-256 chain
            e1 = mem.record_patch_audit({"patch": "19.1b", "valid": True})
            e2 = mem.record_opponent_pool(
                {"pool_version": "pool_v1", "games_analyzed": 50, "patch": "19.1b"}
            )
            e3 = mem.record_league_checkpoint(
                {
                    "model_id": "TFT-A1",
                    "role": "main",
                    "vocab_hash": "2dd7d2bc34c1accd",
                    "checkpoint_path": "ckpts/TFT-A1.json",
                    "promoted": True,
                },
                patch="19.1b",
            )
            e4 = mem.record_high_regret_batch(
                {"iteration": 1, "record_count": 12, "mean_regret_score": 0.62},
                patch="19.1b",
            )
            wo = WorkOrder(
                order_id="WO-IT02-01-TRAI",
                created_at="2026-12-09T00:00:00Z",
                iteration=2,
                target_agent="TrainingAgent",
                priority="P0",
                bottleneck_category="challenger_lp_push",
                title="Train TFT-A2",
                rationale="Push LP >= 1500",
            )
            e5 = mem.record_work_order(wo, patch="19.1b")
            e6 = mem.record_ranked_ladder(
                {
                    "model_id": "TFT-A2",
                    "current_lp": 1542.0,
                    "peak_lp": 1560.0,
                    "server_rank": 7,
                    "top10_achieved": True,
                },
                patch="19.1b",
            )
            e7 = mem.record_flywheel_iteration(
                {"iteration": 2, "candidate_model_id": "TFT-A2", "promoted": True},
                patch="19.1b",
            )
            e8 = mem.record_patch_migration(
                {
                    "old_patch": "19.1b",
                    "new_patch": "19.2a",
                    "new_vocab_hash": "abcdef1234567890",
                    "passed": True,
                },
                patch="19.2a",
            )

            entries = [e1, e2, e3, e4, e5, e6, e7, e8]
            self.assertEqual([e.seq for e in entries], list(range(1, 9)))
            for prev, cur in zip(entries, entries[1:]):
                self.assertEqual(cur.prev_hash, prev.entry_hash)

            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Unexpected integrity errors: {errs}")
            self.assertEqual(mem.get_latest_entry("ranked_ladder_snapshot").entry_id, e6.entry_id)

            idx = json.loads(mem.index_path.read_text(encoding="utf-8"))
            self.assertEqual(idx["total_entries"], 8)
            self.assertEqual(idx["latest_ranked_ladders"]["19.1b"]["server_rank"], 7)
            self.assertTrue(idx["latest_ranked_ladders"]["19.1b"]["top10_achieved"])
            self.assertEqual(idx["latest_patch_migrations"]["19.2a"]["passed"], True)

            # Tamper with M5 ranked ladder entry -> verify_integrity MUST fail!
            lines = mem.ledger_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[5])
            tampered["payload"]["server_rank"] = 1
            lines[5] = json.dumps(tampered)
            mem.ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok2, errs2 = mem.verify_integrity()
            self.assertFalse(ok2)
            self.assertTrue(any("payload digest mismatch" in e for e in errs2))


# ---------------------------------------------------------------------------
# 2. OpponentAgent Reality-Calibrated Opponent Pool Engine
# ---------------------------------------------------------------------------


class TestOpponentCalibrationEngine(unittest.TestCase):
    def test_calibrates_real_m3_trajectories_and_exports_7_rust_profiles(self) -> None:
        pool = calibrate_opponent_pool_from_trajectories(
            M3_DIR,
            data_dir=DATA_DIR,
            pool_version="pool_unit_test",
            max_games=10,
            num_clusters=4,
        )
        self.assertEqual(pool.games_analyzed, 10)
        self.assertGreater(pool.scout_snapshots_analyzed, 50)
        self.assertGreater(pool.opponent_observations_analyzed, 200)
        self.assertGreaterEqual(len(pool.meta_clusters), 2)
        self.assertAlmostEqual(
            sum(c.play_rate for c in pool.meta_clusters), 1.0, places=4
        )
        self.assertGreater(pool.stage_power_curves["4"].mean_combat_power, pool.stage_power_curves["2"].mean_combat_power)
        self.assertGreater(pool.rolldown_distribution.total_rolldowns_detected, 0)
        self.assertGreater(pool.item_slam_stats.boards_with_items_analyzed, 0)
        self.assertGreater(pool.positioning_habits.boards_analyzed, 0)

        rust_mix = pool.to_rust_opponent_mix()
        self.assertEqual(len(rust_mix), 7)
        for p in rust_mix:
            self.assertIn(p["style"], VALID_RUST_OPPONENT_STYLES)
            self.assertTrue(0 <= p["econ_target_gold"] <= 70)
            self.assertTrue(0.0 <= p["aggression"] <= 1.0)
            self.assertTrue(0.0 <= p["reroll_bias"] <= 1.0)
            self.assertTrue(0.0 <= p["slam_item_bias"] <= 1.0)
            self.assertIsInstance(p["board_focus"], str)
        self.assertEqual(rust_mix[-1]["style"], "ExploiterRush")

        # Save/load round-trip preserves exact SHA-256 and Rust mix
        with tempfile.TemporaryDirectory() as tmp:
            saved = pool.save(Path(tmp) / "pool.json")
            reloaded = RealityCalibratedOpponentPool.load(saved)
            self.assertEqual(reloaded.pool_sha256, pool.pool_sha256)
            self.assertEqual(reloaded.to_rust_opponent_mix(), rust_mix)

        # Verify apply_opponent_pool_to_vec_env works cleanly on live VecMacroEnv if supported
        tft_py = import_tft_py()
        env = tft_py.VecMacroEnv(str(DATA_DIR), num_envs=2, base_seed=2026)
        applied = apply_opponent_pool_to_vec_env(env, pool)
        if hasattr(env, "set_opponent_mix"):
            self.assertTrue(applied)

    def test_ingests_m5_auto_scout_snapshots_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "auto_scout_snapshots.jsonl"
            records = [
                {
                    "game_id": 0,
                    "stage_round": "4-2",
                    "opponents": {
                        "1": {
                            "hp": 64,
                            "alive": True,
                            "level": 8,
                            "gold_tier": 3,
                            "augments": ["TFT19_Augment_JeweledLotus"],
                            "active_traits": {"KDA": 5, "Frontman": 2},
                            "units": [
                                {"champion_id": "TFT19_Garen", "star": 2, "row": 0, "col": 3, "items": ["TFT_Item_WarmogsArmor"]},
                                {"champion_id": "TFT19_Ahri", "star": 2, "row": 3, "col": 0, "items": ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"]},
                            ],
                        },
                        "2": {
                            "hp": 52,
                            "alive": True,
                            "level": 7,
                            "gold_tier": 1,
                            "augments": ["TFT19_Augment_Harmacist"],
                            "active_traits": {"Pentakill": 5, "Slayer": 3},
                            "units": [
                                {"champion_id": "TFT19_Mordekaiser", "star": 2, "row": 0, "col": 2, "items": ["TFT_Item_BrambleVest"]},
                                {"champion_id": "TFT19_Kayn", "star": 2, "row": 1, "col": 5, "items": ["TFT_Item_Bloodthirster"]},
                            ],
                        },
                    },
                }
            ]
            snap_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            pool = calibrate_opponent_pool_from_trajectories(
                Path(tmp), data_dir=DATA_DIR, pool_version="pool_m5_snaps"
            )
            self.assertEqual(pool.opponent_observations_analyzed, 2)
            self.assertEqual(len(pool.to_rust_opponent_mix()), 7)
            self.assertGreater(pool.positioning_habits.boards_analyzed, 0)
            self.assertGreater(pool.positioning_habits.backline_corner_carry_rate, 0.5)


# ---------------------------------------------------------------------------
# 3. 14-Day Patch Differential Hot-Migration (`19.1b -> 19.2a`)
# ---------------------------------------------------------------------------


class TestPatchHotMigration(unittest.TestCase):
    def test_refuses_to_mutate_base_datapack(self) -> None:
        with self.assertRaises(ValueError):
            materialize_isolated_balance_patch(DATA_DIR, DATA_DIR, new_patch="19.2a")

    def test_patch_hot_migration_isolated_diff_validate_and_verify(self) -> None:
        # Record SHA-256 of canonical 19.1b files BEFORE migration to guarantee 0 mutation!
        before_hashes = {
            f: _file_sha256(DATA_DIR / f)
            for f in ("manifest.json", "champions.json", "items.json", "traits_and_augments.json")
        }
        canonical_19_1b = build_canonical_contract_metadata(DATA_DIR)
        source_policy = _StubContractLockedPolicy(
            vocab_hash=canonical_19_1b["vocab_hash"],
            patch="19.1b",
            model_id="TFT-A2",
        )

        with tempfile.TemporaryDirectory() as tmp:
            mem = TypedResearchMemory(Path(tmp) / "memory")
            report, migrated = run_patch_hot_migration(
                base_data_dir=DATA_DIR,
                source_policy=source_policy,
                out_dir=Path(tmp) / "mig_19_2a",
                new_patch="19.2a",
                finetune_envs=2,
                finetune_rollout_steps=6,
                finetune_train_steps=2,
                verify_steps=16,
                g2_fuzz_steps=20,
                memory=mem,
            )

            self.assertTrue(report.passed, f"Migration errors: {report.errors}")
            self.assertEqual(report.old_patch, "19.1b")
            self.assertEqual(report.new_patch, "19.2a")
            self.assertNotEqual(report.old_vocab_hash, report.new_vocab_hash)
            self.assertTrue(report.datapack_valid)
            self.assertEqual(report.datapack_exact_ratio, 1.0)
            self.assertGreater(report.diff_summary["champions_changed"], 0)
            self.assertGreater(report.diff_summary["items_changed"], 0)
            self.assertGreater(report.diff_summary["reverify_queue_count"], 0)
            self.assertTrue(report.g2_new_patch_passed)
            self.assertEqual(report.live_verification["illegal_actions"], 0)
            self.assertTrue(report.live_verification["latency_within_budget"])
            self.assertTrue(Path(report.diff_json_path).is_file())
            self.assertTrue(Path(report.diff_md_path).is_file())
            # Source policy MUST remain pinned to 19.1b while migrated policy locked to 19.2a
            self.assertEqual(source_policy.patch, "19.1b")
            self.assertEqual(source_policy.vocab_hash, canonical_19_1b["vocab_hash"])
            self.assertEqual(migrated.patch, "19.2a")
            self.assertEqual(migrated.vocab_hash, report.new_vocab_hash)
            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Memory errors: {errs}")
            self.assertIsNotNone(mem.get_latest_entry("patch_migration", patch="19.2a"))

        # Confirm base `data/s19_19.1b` files are 100% bit-identical!
        for f, h in before_hashes.items():
            self.assertEqual(_file_sha256(DATA_DIR / f), h, f"Base file {f} was mutated!")


# ---------------------------------------------------------------------------
# 4. Six Specialized AutoTFT Agents Unit Tests
# ---------------------------------------------------------------------------


class TestSixAutoTftAgents(unittest.TestCase):
    def test_research_lead_diagnoses_bottlenecks_and_issues_work_orders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = TypedResearchMemory(tmp)
            lead = ResearchLeadAgent(memory=mem, patch="19.1b")
            ticket = G5DivergenceTicket(
                ticket_id="G5-TEST-01",
                created_at="2026-12-09T00:00:00Z",
                combat_id="c_01",
                severity="CRITICAL",
                category="winner_ood",
                summary="Ahri spell mismatch",
                suspected_champions=["TFT19_Ahri"],
                suspected_items=["TFT_Item_BlueBuff"],
                suspected_traits=["KDA"],
                suspected_augments=[],
                observed_metrics={},
                simulated_metrics={},
                ood_reasons=["winner_ood"],
            )
            orders, rep = lead.diagnose_and_issue_orders(
                iteration=2,
                ranked_ladder={
                    "current_lp": 1410.0,
                    "server_rank": 16,
                    "top4_rate": 0.55,
                    "avg_placement": 4.1,
                    "placement_distribution": {"1": 2, "4": 3, "7": 2, "8": 2},
                },
                tftbench_report={
                    "overall_accuracy": 0.88,
                    "per_category": {
                        "WinratePrediction": {"accuracy": 0.94},
                        "Positioning": {"accuracy": 0.81},
                    },
                },
                open_ood_tickets=[ticket],
                high_regret_records=[{"regret_score": 0.7}] * 6,
                schedule_patch_migration=True,
            )
            self.assertEqual(rep.status, "OK")
            targets = [w.target_agent for w in orders]
            self.assertIn("EnvironmentAgent", targets)
            self.assertIn("OpponentAgent", targets)
            self.assertIn("TrainingAgent", targets)
            self.assertIn("AuditAgent", targets)
            self.assertIn("DeploymentAgent", targets)

            train_wo = next(w for w in orders if w.target_agent == "TrainingAgent")
            self.assertEqual(train_wo.parameters["cvar_weight"], 0.45)
            self.assertTrue(train_wo.parameters["use_high_regret_resampling"])
            self.assertEqual(train_wo.parameters["focus_tftbench_category"], "Positioning")
            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Memory errors: {errs}")
            self.assertEqual(len(mem.list_entries("agent_work_order")), len(orders))

    def test_environment_opponent_audit_and_deployment_agents(self) -> None:
        canonical = build_canonical_contract_metadata(DATA_DIR)
        valid_policy = _StubContractLockedPolicy(
            vocab_hash=canonical["vocab_hash"],
            patch="19.1b",
            model_id="TFT-A1-STUB",
        )
        bad_policy = _StubContractLockedPolicy(
            vocab_hash="deadbeef00000000",
            patch="19.1b",
            model_id="TFT-BAD",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = TypedResearchMemory(root / "memory")

            # EnvironmentAgent
            env_agent = EnvironmentAgent(DATA_DIR, repo_root=REPO_ROOT, memory=mem)
            env_rep = env_agent.validate_and_audit_tickets(iteration=0, regression_seeds=16)
            self.assertEqual(env_rep.status, "OK", env_rep.summary)
            self.assertEqual(env_rep.metrics["exact_ratio"], 1.0)

            # OpponentAgent
            opp_agent = OpponentAgent(DATA_DIR, memory=mem)
            pool, opp_rep = opp_agent.calibrate(
                M3_DIR, root / "pools", iteration=0, max_games=5
            )
            self.assertEqual(opp_rep.status, "OK")
            self.assertEqual(len(pool.to_rust_opponent_mix()), 7)

            # AuditAgent G2 policy lock (pass on valid, fail on mismatched vocab_hash)
            audit_agent = AuditAgent(REPO_ROOT, DATA_DIR, BENCH_PATH, memory=mem)
            g2_ok = audit_agent.run_g2_with_policy_lock(
                valid_policy, num_fuzz_steps=20, policy_verify_steps=16
            )
            self.assertTrue(g2_ok.passed, [c.detail for c in g2_ok.checks if not c.passed])
            self.assertEqual(g2_ok.metrics["policy_illegal_actions"], 0)

            g2_fail = audit_agent.run_g2_with_policy_lock(
                bad_policy, num_fuzz_steps=10, policy_verify_steps=4
            )
            self.assertFalse(g2_fail.passed)

            # DeploymentAgent running autonomous Dual-Brain GUI matches with stub policy
            deploy_agent = DeploymentAgent(DATA_DIR, memory=mem)
            session, dep_rep = deploy_agent.deploy_and_run_ranked_session(
                valid_policy,
                root / "deploy",
                num_games=2,
                base_seed=2026,
                initial_lp=1350.0,
                iteration=1,
                verbose=False,
            )
            self.assertEqual(dep_rep.status, "OK", dep_rep.summary)
            self.assertEqual(session["games_completed"], 2)
            self.assertEqual(session["crash_count"], 0)
            self.assertEqual(session["desync_count"], 0)
            self.assertTrue(session["prep_budget_stats"]["all_windows_within_budget"])

            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Memory errors: {errs}")


# ---------------------------------------------------------------------------
# 5. Live End-to-End Fast M5 Flywheel Test (requires rebuilt tft_py.EntityTransformer)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _has_live_entity_transformer(),
    "Waiting for rust-nn to build tft_py.EntityTransformer in tft_py.pyd",
)
class TestLiveM5EndToEndFlywheel(unittest.TestCase):
    def test_live_patch_migration_with_real_entity_transformer(self) -> None:
        from autotft_rl import EntityTransformerConfig, EntityTransformerPolicy  # type: ignore

        policy = EntityTransformerPolicy.for_datapack(
            DATA_DIR,
            config=EntityTransformerConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, seed=77),
            model_id="TFT-A2-LIVE",
        )
        with tempfile.TemporaryDirectory() as tmp:
            report, migrated = run_patch_hot_migration(
                base_data_dir=DATA_DIR,
                source_policy=policy,
                out_dir=Path(tmp) / "live_mig",
                new_patch="19.2a",
                finetune_envs=4,
                finetune_rollout_steps=8,
                finetune_train_steps=2,
                verify_steps=16,
                g2_fuzz_steps=20,
            )
            self.assertTrue(report.passed, f"Live migration errors: {report.errors}")
            self.assertEqual(migrated.patch, "19.2a")
            self.assertEqual(report.live_verification["illegal_actions"], 0)
            self.assertLess(report.live_verification["latency_p95_ms"], 30.0)

    def test_fast_end_to_end_m5_flywheel_orchestrator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FlywheelConfig.fast_default(
                repo_root=REPO_ROOT,
                out_dir=Path(tmp) / "m5_fast",
                data_dir=DATA_DIR,
                m3_artifacts_dir=M3_DIR,
                bench_path=BENCH_PATH,
                seed=2026,
            )
            report = run_m5_flywheel(cfg)
            self.assertTrue(Path(report.report_json_path).is_file())
            self.assertTrue(Path(report.report_md_path).is_file())
            self.assertTrue(report.memory_summary["integrity_ok"])
            self.assertGreaterEqual(report.memory_summary["total_entries"], 15)
            # Verify all 6 agents participated
            participated = {r["agent_name"] for r in report.agent_reports}
            self.assertEqual(
                participated,
                {
                    "ResearchLeadAgent",
                    "EnvironmentAgent",
                    "OpponentAgent",
                    "TrainingAgent",
                    "AuditAgent",
                    "DeploymentAgent",
                },
            )
            # Verify core fast-mode acceptance criteria
            self.assertTrue(report.acceptance_checks["g1_build_determinism_100k_stress"])
            self.assertTrue(report.acceptance_checks["g2_contract_mask_zero_illegal"])
            self.assertTrue(report.acceptance_checks["g4_tftbench_accuracy_and_under_30ms"])
            self.assertTrue(report.acceptance_checks["g5_reality_alignment"])
            self.assertTrue(report.acceptance_checks["autonomous_gui_zero_desync_and_budget"])
            self.assertTrue(report.acceptance_checks["patch_14day_hot_migration"])
            self.assertTrue(report.acceptance_checks["typed_research_memory_hash_integrity"])

    def test_full_flywheel_config_episode_horizon_and_bc_balance(self) -> None:
        full_cfg = FlywheelConfig.full_default(repo_root=REPO_ROOT)
        self.assertGreaterEqual(full_cfg.ppo_rollout_steps, 128)
        self.assertGreater(full_cfg.bc_max_rust_samples_per_style, full_cfg.bc_max_gui_samples)
        self.assertGreaterEqual(full_cfg.g3_num_games, 2000)
        self.assertGreaterEqual(full_cfg.g4_min_accuracy, 0.90)
        self.assertTrue(full_cfg.require_top10_challenger)


if __name__ == "__main__":
    unittest.main()
