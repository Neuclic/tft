"""Unit & CLI guardrail tests for M5 Real-Scale Training Budgets & Anti-Demo Enforcement.

Verifies that:
1. Default (non-`--fast`) `FlywheelConfig` and `real_train_config.json` enforce genuine
   real-scale full-game budgets (`rollout_steps >= 256`, `ppo_iters >= 20/gen`,
   `bc_games >= 100`, `bc_samples >= 20,000`, full non-quick G1-G5 on EVERY gen).
2. Demo/smoke configs (including legacy `bc_expert_games=24, ppo_iter1_steps=3,
   ppo_iter2_steps=4, ppo_rollout_steps=48, quick_audit=True` and `--fast`) are
   strictly rejected for real-train eligibility and CANNOT emit a real-train PASS verdict.
3. Both `flywheel_orchestrator.py` CLI and standalone `real_train/run_real_train.py` +
   `launch_real_train.ps1` hard-refuse `--fast`/demo flags and fail closed on missing
   execution metrics, `intra_board_shuffle_fraction > 0.05`, or `datapack_immutable=False`.

Run via:
    python -m unittest E:\\TFT\\python\\autotft_flywheel\\tests\\test_real_train_budget.py -v
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from typing import Any

_PY_ROOT = Path(__file__).resolve().parents[2]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from autotft_flywheel.flywheel_orchestrator import (
    REAL_TRAIN_BUDGET_FLOORS,
    FlywheelConfig,
    M5FlywheelReport,
    RealTrainBudgetError,
    _sync_work_order_to_authoritative_ppo_config,
    main as orchestrator_main,
    render_m5_flywheel_markdown,
    run_m5_flywheel,
    validate_real_train_budget,
    validate_real_train_report,
)
from autotft_flywheel.six_agents import WorkOrder

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_TRAIN_DIR = REPO_ROOT / "data" / "m5_artifacts" / "real_train"
REAL_TRAIN_CONFIG_PATH = REAL_TRAIN_DIR / "real_train_config.json"
RUN_REAL_TRAIN_PATH = REAL_TRAIN_DIR / "run_real_train.py"
LAUNCH_PS1_PATH = REAL_TRAIN_DIR / "launch_real_train.ps1"


def _load_run_real_train_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_real_train_under_test", RUN_REAL_TRAIN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_valid_execution_summary() -> dict[str, Any]:
    return {
        "fast_mode": False,
        "demo_mode": False,
        "quick_audit": False,
        "allow_demo_pass": False,
        "datapack_immutable": True,
        "all_gates_passed": True,
        "bc_metrics": {
            "rust_games_collected": 128,
            "rust_styles_count": 4,
            "dataset_size": 24_000,
            "final_val_top1_acc": 0.68,
            "final_val_type_acc": 0.86,
            "val_illegal_count": 0,
            "intra_board_shuffle_fraction": 0.0,
        },
        "ppo_generations": [
            {
                "model_id": "TFT-A1",
                "iterations_completed": 20,
                "total_env_steps": 204_800,
                "total_episodes_completed": 1_400,
                "iter_episodes": [70] * 20,
                "weight_l2_delta_from_parent": 1.25,
            },
            {
                "model_id": "TFT-A2",
                "iterations_completed": 24,
                "total_env_steps": 245_760,
                "total_episodes_completed": 1_680,
                "iter_episodes": [70] * 24,
                "weight_l2_delta_from_parent": 1.42,
            },
        ],
        "audits": [
            {
                "model_id": "TFT-A1",
                "is_release_generation": False,
                "g1_stress_combats": 100_000,
                "g2_illegal_actions": 0,
                "g2_p95_ms": 2.1,
                "g3_games": 2_000,
                "gen_vs_prev": {"num_games": 512},
                "g4_cases": 1_000,
                "g4_accuracy": 0.955,
                "g4_p95_ms": 10.2,
                "g5_corpus_size": 944,
                "g5_num_runs": 1_000,
                "g5_winner_ci": 0.995,
                "g5_clean_ood_tickets": 0,
                "g5_ood_probe_tickets": 1,
            },
            {
                "model_id": "TFT-A2",
                "is_release_generation": True,
                "g1_stress_combats": 100_000,
                "g2_illegal_actions": 0,
                "g2_p95_ms": 2.0,
                "g3_games": 2_000,
                "gen_vs_prev": {"num_games": 2_000},
                "g4_cases": 1_000,
                "g4_accuracy": 0.962,
                "g4_p95_ms": 10.1,
                "g5_corpus_size": 944,
                "g5_num_runs": 1_000,
                "g5_winner_ci": 1.0,
                "g5_clean_ood_tickets": 0,
                "g5_ood_probe_tickets": 1,
            },
        ],
    }


class TestFlywheelRealScaleBudgetGuardrails(unittest.TestCase):
    def test_full_and_real_scale_defaults_pass_strict_budget_validation(self) -> None:
        for cfg in (
            FlywheelConfig.full_default(repo_root=REPO_ROOT),
            FlywheelConfig.real_scale_default(repo_root=REPO_ROOT),
            FlywheelConfig.from_real_train_json(REAL_TRAIN_CONFIG_PATH),
        ):
            verdict = validate_real_train_budget(cfg, strict=True)
            self.assertTrue(verdict["eligible"], verdict)
            self.assertTrue(verdict["real_train_eligible"])
            self.assertFalse(verdict["is_demo_or_fast"])
            self.assertEqual(verdict["violations"], [])
            # Verify key non-smoke guarantees
            self.assertFalse(cfg.fast_mode)
            self.assertFalse(cfg.demo_mode)
            self.assertFalse(cfg.quick_audit)
            self.assertFalse(cfg.allow_demo_pass)
            self.assertTrue(cfg.leaderboard_is_local_sim)
            self.assertEqual(cfg.ladder_type, "local_simulated_50_npc")
            self.assertGreaterEqual(cfg.ppo_rollout_steps, 256)
            self.assertGreaterEqual(cfg.ppo_iter1_steps, 20)
            self.assertGreaterEqual(cfg.ppo_iter2_steps, 20)
            self.assertGreaterEqual(cfg.iter1_g3_games, 2000)
            self.assertIsNone(cfg.iter1_g4_cases_per_cat)
            self.assertTrue(cfg.iter1_g4_require_exact_1000)
            self.assertEqual(cfg.g5_max_corpus, 0)
            self.assertEqual(cfg.iter1_g5_max_corpus, 0)
            # Verify #51 / #56 PPO & BC stability defaults
            self.assertGreaterEqual(cfg.bc_dagger_rounds, 4)
            self.assertLessEqual(cfg.bc_max_gui_ratio, 0.05)
            self.assertGreaterEqual(cfg.ppo_kl_coef_iter1, 0.05)
            self.assertGreaterEqual(cfg.ppo_kl_coef_iter2, 0.03)
            self.assertGreaterEqual(cfg.ppo_kl_coef_iter1, cfg.ppo_kl_coef_iter2)
            self.assertTrue(cfg.ppo_keep_best_eval)
            self.assertFalse(cfg.ppo_allow_iter0_rollback)
            self.assertLessEqual(cfg.ppo_high_regret_lr_scale, 0.15)
            self.assertTrue(cfg.ppo_honor_config_over_work_order)
            self.assertGreaterEqual(cfg.ppo_anneal_steps, 50_000)

        from_json = FlywheelConfig.from_real_train_json(REAL_TRAIN_CONFIG_PATH)
        self.assertIsNotNone(from_json.g5_bridge_dir)
        self.assertEqual(from_json.model_d_model, 64)
        self.assertEqual(from_json.ppo_anneal_steps, 150_000)
        self.assertAlmostEqual(from_json.ppo_min_dense_scale, 0.15)

    def test_fast_default_rejected_and_stamped_not_real_train(self) -> None:
        fast_cfg = FlywheelConfig.fast_default(repo_root=REPO_ROOT)
        with self.assertRaises(RealTrainBudgetError) as ctx:
            validate_real_train_budget(fast_cfg, strict=True)
        self.assertGreaterEqual(len(ctx.exception.violations), 10)

        verdict = validate_real_train_budget(fast_cfg, strict=False)
        self.assertFalse(verdict["eligible"])
        self.assertFalse(verdict["real_train_eligible"])
        self.assertTrue(verdict["is_demo_or_fast"])
        self.assertEqual(verdict["verdict_label"], "NOT_REAL_TRAIN (DEMO/SMOKE)")

    def test_legacy_m5_demo_defaults_rejected_for_real_train(self) -> None:
        """Exact reproduction of old M5 demo defaults MUST be rejected!"""
        legacy_demo = FlywheelConfig.full_default(repo_root=REPO_ROOT)
        legacy_demo.bc_rust_styles = ("tempo_aggressive", "challenger_hybrid")
        legacy_demo.bc_rust_episodes_per_style = 6
        legacy_demo.bc_max_rust_samples_per_style = 900
        legacy_demo.bc_max_gui_ratio = 0.66
        legacy_demo.bc_dagger_rounds = 0
        legacy_demo.ppo_iter1_steps = 3
        legacy_demo.ppo_iter2_steps = 4
        legacy_demo.ppo_num_envs = 16
        legacy_demo.ppo_rollout_steps = 48
        legacy_demo.iter1_stress_combats = 4_000
        legacy_demo.iter1_g3_games = 128
        legacy_demo.iter1_g4_cases_per_cat = 20
        legacy_demo.iter1_g4_require_exact_1000 = False
        legacy_demo.iter1_g5_runs = 200
        legacy_demo.iter1_g5_max_corpus = 6
        legacy_demo.g5_max_corpus = 100
        legacy_demo.g3_gen_vs_prev_games = 64

        with self.assertRaises(RealTrainBudgetError) as ctx:
            validate_real_train_budget(legacy_demo, strict=True)
        joined = "\n".join(ctx.exception.violations)
        self.assertIn("bc_games", joined)
        self.assertIn("ppo_rollout_steps=48", joined)
        self.assertIn("ppo_gen1_iters=3", joined)
        self.assertIn("ppo_gen2_iters=4", joined)
        self.assertIn("audit(iter1) g3_games=128", joined)
        self.assertIn("audit(iter1) g4_max_cases_per_category=20", joined)
        self.assertIn("audit(release) g5_max_corpus=100", joined)

    def test_single_field_floor_breaches_are_each_caught(self) -> None:
        mutations: list[tuple[str, dict[str, Any]]] = [
            ("fast_mode", {"fast_mode": True}),
            ("demo_mode", {"demo_mode": True}),
            ("quick_audit", {"quick_audit": True}),
            ("allow_demo_pass", {"allow_demo_pass": True}),
            ("bad_profile", {"budget_profile": "smoke"}),
            ("missing_local_sim", {"leaderboard_is_local_sim": False}),
            ("low_bc_games", {"bc_rust_episodes_per_style": 10}),
            ("low_bc_styles", {"bc_rust_styles": ("exploiter_rush", "standard_econ")}),
            ("low_bc_samples", {"bc_max_rust_samples_per_style": 3000}),
            ("low_bc_epochs", {"bc_epochs": 10}),
            ("high_gui_ratio", {"bc_max_gui_ratio": 0.40}),
            ("no_best_val", {"bc_keep_best_val": False}),
            ("low_dagger", {"bc_dagger_rounds": 1}),
            ("low_ppo_envs", {"ppo_num_envs": 8}),
            ("low_rollout_steps", {"ppo_rollout_steps": 160}),
            ("low_iter1", {"ppo_iter1_steps": 10}),
            ("low_iter2", {"ppo_iter2_steps": 12}),
            ("quick_iter1_g1", {"iter1_stress_combats": 4000}),
            ("quick_iter1_g3", {"iter1_g3_games": 128}),
            ("quick_iter1_g4_cap", {"iter1_g4_cases_per_cat": 20}),
            ("quick_iter1_g4_1000", {"iter1_g4_require_exact_1000": False}),
            ("quick_iter1_g5", {"iter1_g5_max_corpus": 6}),
            ("truncated_release_g5", {"g5_max_corpus": 100}),
            ("low_release_g3", {"g3_num_games": 500}),
            ("low_gen_vs_prev", {"g3_gen_vs_prev_games": 64}),
            ("low_gui_games", {"iter1_gui_games": 8}),
            ("iter0_rollback_enabled", {"ppo_allow_iter0_rollback": True}),
        ]
        for label, updates in mutations:
            cfg = FlywheelConfig.real_scale_default(repo_root=REPO_ROOT)
            for k, v in updates.items():
                setattr(cfg, k, v)
            with self.subTest(case=label):
                with self.assertRaises(RealTrainBudgetError):
                    validate_real_train_budget(cfg, strict=True)

    def test_orchestrator_cli_refuses_demo_and_below_floor_overrides(self) -> None:
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc_ok = orchestrator_main(["--real-train", "--validate-budget-only"])
        self.assertEqual(rc_ok, 0, buf_err.getvalue())

        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc_cfg = orchestrator_main(
                ["--config", str(REAL_TRAIN_CONFIG_PATH), "--validate-budget-only"]
            )
        self.assertEqual(rc_cfg, 0, buf_err.getvalue())

        bad_argvs = [
            ["--real-train", "--fast"],
            ["--real-train", "--budget-profile", "fast_demo"],
            ["--real-train", "--skip-cargo-test", "--validate-budget-only"],
            ["--real-train", "--ppo-rollout-steps", "48", "--validate-budget-only"],
            ["--real-train", "--ppo-iter1-steps", "3", "--validate-budget-only"],
            ["--real-train", "--g3-games", "128", "--validate-budget-only"],
            ["--fast", "--validate-budget-only"],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = orchestrator_main(argv)
                self.assertEqual(rc, 2, f"Expected exit 2 for {argv}, got {rc}")

    def test_fast_report_markdown_cannot_claim_real_train_pass(self) -> None:
        fast_v = validate_real_train_budget(FlywheelConfig.fast_default(repo_root=REPO_ROOT), strict=False)
        rep = M5FlywheelReport(
            schema_version=2,
            timestamp="2026-12-08T19:00:00Z",
            patch="19.1b",
            fast_mode=True,
            passed=False,
            promoted_model_id="TFT-A2",
            promoted_checkpoint_path="ckpts/TFT-A2.ckpt.json",
            duration_sec=32.0,
            acceptance_checks={"real_scale_budget_eligible": False},
            stages={},
            agent_reports=[],
            work_orders=[],
            memory_summary={"integrity_ok": True, "total_entries": 18},
            report_json_path="r.json",
            report_md_path="r.md",
            budget_profile="fast_demo",
            is_demo_or_fast=True,
            real_train_eligible=False,
            real_train_passed=False,
            real_train_verdict="NOT_REAL_TRAIN (DEMO/SMOKE)",
            real_train_budget_violations=fast_v["violations"],
            leaderboard_is_local_sim=True,
            ladder_type="local_simulated_50_npc",
            datapack_immutable=True,
        )
        md = render_m5_flywheel_markdown(rep)
        self.assertIn("NOT_REAL_TRAIN (DEMO/SMOKE)", md)
        self.assertIn("NOT ELIGIBLE FOR REAL-SCALE TRAINING PASS", md)
        self.assertIn("local_simulated_50_npc", md)
        self.assertNotIn("PASS (REAL-SCALE)", md)

        post = validate_real_train_report(rep)
        self.assertFalse(post["real_train_eligible"])
        self.assertGreater(len(post["violations"]), 0)

    def test_strict_real_train_aborts_run_m5_flywheel_before_training(self) -> None:
        cfg = FlywheelConfig.fast_default(repo_root=REPO_ROOT)
        cfg.strict_real_train = True
        with self.assertRaises(RealTrainBudgetError):
            run_m5_flywheel(cfg)

    def test_validate_real_train_report_accepts_real_and_rejects_defects(self) -> None:
        def _full_audit_dict() -> dict[str, Any]:
            return {
                "gates": {
                    "G1": {"metrics": {"stress_combats_executed": 100_000}},
                    "G2": {"metrics": {"policy_illegal_actions": 0}},
                    "G3": {"metrics": {"num_games": 2_000}},
                },
                "tftbench_eval": {"total_cases": 1_000, "overall_accuracy": 0.96},
                "g5_result": {"corpus_size": 944, "num_runs": 1_000},
            }

        valid_rep = {
            "fast_mode": False,
            "is_demo_or_fast": False,
            "datapack_immutable": True,
            "stages": {
                "stage2_bc_and_league_iter1": {
                    "bc_cold_start": {
                        "metrics": {
                            "dataset_size": 24_000,
                            "final_val_top1_acc": 0.66,
                            "final_val_type_acc": 0.85,
                            "intra_board_shuffle_fraction": 0.01,
                            "dataset_stats": {
                                "rust_expert": {
                                    "exploiter_rush": {"episodes": 32},
                                    "challenger_hybrid": {"episodes": 32},
                                    "tempo_aggressive": {"episodes": 32},
                                    "standard_econ": {"episodes": 32},
                                }
                            },
                        }
                    },
                    "league_ppo_a1": {
                        "metrics": {
                            "weight_l2_delta_from_parent": 1.25,
                            "ppo_report": {
                                "iterations_completed": 20,
                                "total_env_steps": 204_800,
                                "total_episodes_completed": 1_400,
                                "iteration_history": [{"episodes_in_iter": 70}] * 20,
                            }
                        }
                    },
                },
                "stage3_iter1_audit_and_rollout": {"audit_a1": _full_audit_dict()},
                "stage4_research_lead_and_iter2": {
                    "league_ppo_a2": {
                        "metrics": {
                            "weight_l2_delta_from_parent": 1.42,
                            "ppo_report": {
                                "iterations_completed": 24,
                                "total_env_steps": 245_760,
                                "total_episodes_completed": 1_680,
                                "iteration_history": [{"episodes_in_iter": 70}] * 24,
                            }
                        }
                    }
                },
                "stage5_release_audit_a2": _full_audit_dict(),
            },
        }
        ok = validate_real_train_report(valid_rep)
        self.assertTrue(ok["real_train_eligible"], ok)

        # Mutated datapack -> rejected
        bad_dp = copy.deepcopy(valid_rep)
        bad_dp["datapack_immutable"] = False
        self.assertFalse(validate_real_train_report(bad_dp)["real_train_eligible"])

        # High intra-board shuffle -> rejected
        bad_shuf = copy.deepcopy(valid_rep)
        bad_shuf["stages"]["stage2_bc_and_league_iter1"]["bc_cold_start"]["metrics"]["intra_board_shuffle_fraction"] = 0.12
        self.assertFalse(validate_real_train_report(bad_shuf)["real_train_eligible"])

        # Zero-episode PPO iteration -> rejected
        bad_ep = copy.deepcopy(valid_rep)
        bad_ep["stages"]["stage2_bc_and_league_iter1"]["league_ppo_a1"]["metrics"]["ppo_report"]["iteration_history"][0]["episodes_in_iter"] = 0
        self.assertFalse(validate_real_train_report(bad_ep)["real_train_eligible"])

        # Zero net PPO weight delta (silent keep_best_eval rollback) -> rejected
        bad_l2 = copy.deepcopy(valid_rep)
        bad_l2["stages"]["stage2_bc_and_league_iter1"]["league_ppo_a1"]["metrics"]["weight_l2_delta_from_parent"] = 0.0
        self.assertFalse(validate_real_train_report(bad_l2)["real_train_eligible"])

    def test_live_fast_flywheel_run_stamps_demo_disqualification_and_precal_pool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FlywheelConfig.fast_default(
                repo_root=REPO_ROOT,
                out_dir=Path(tmp) / "fast_guarded",
                seed=2026,
            )
            opp_dir = REAL_TRAIN_DIR / "opponent_pools"
            if (opp_dir / "reality_calibrated_pool.json").is_file():
                cfg.opponent_pool_dir = opp_dir
            report = run_m5_flywheel(cfg)
            self.assertTrue(report.is_demo_or_fast)
            self.assertFalse(report.real_train_eligible)
            self.assertFalse(report.real_train_passed)
            self.assertFalse(report.passed)
            self.assertEqual(report.real_train_verdict, "NOT_REAL_TRAIN (DEMO/SMOKE)")
            self.assertTrue(report.leaderboard_is_local_sim)
            self.assertEqual(report.ladder_type, "local_simulated_50_npc")
            self.assertTrue(report.datapack_immutable)
            self.assertGreater(len(report.real_train_budget_violations), 0)
            self.assertFalse(report.acceptance_checks["real_scale_budget_eligible"])
            self.assertTrue(report.acceptance_checks["datapack_sha256_immutable"])
            md = Path(report.report_md_path).read_text(encoding="utf-8")
            self.assertIn("NOT_REAL_TRAIN (DEMO/SMOKE)", md)
            self.assertNotIn("PASS (REAL-SCALE)", md)
            if cfg.opponent_pool_dir is not None:
                self.assertIn(
                    "metatft",
                    str(report.provenance.get("opponent_pool_source", "")).lower()
                    + str(report.stages["stage1_initial_calibration"].get("opponent_pool_source", "")).lower(),
                )


class TestStandaloneRealTrainConfigAndLauncher(unittest.TestCase):
    def test_real_train_config_json_matches_floors_and_passes(self) -> None:
        rrt = _load_run_real_train_module()
        cfg = json.loads(REAL_TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
        v = rrt.validate_real_train_budget(cfg, strict=True)
        self.assertTrue(v["eligible"])
        self.assertEqual(v["verdict_label"], "REAL_SCALE_CONFIG_VALID")
        # Floors between flywheel_orchestrator and run_real_train must agree 100%
        for k in (
            "min_bc_games",
            "min_bc_styles",
            "min_bc_samples",
            "min_bc_epochs",
            "min_ppo_rollout_steps",
            "min_ppo_iters_per_gen",
            "min_ppo_total_iters",
            "min_ppo_episodes_per_iter",
            "min_ppo_episodes_per_gen",
            "min_ppo_total_episodes",
            "min_ppo_env_steps_per_gen",
            "min_ppo_total_env_steps",
            "min_g3_games",
            "min_g4_cases",
            "min_g5_runs",
            "min_g5_corpus",
        ):
            self.assertEqual(
                REAL_TRAIN_BUDGET_FLOORS[k],
                rrt.REAL_TRAIN_FLOORS[k],
                f"Floor mismatch for {k}",
            )

    def test_run_real_train_cli_hard_refuses_demo_flags(self) -> None:
        rrt = _load_run_real_train_module()
        for flag in ("--fast", "--demo", "--smoke", "--quick-audit", "--allow-demo-pass"):
            with self.subTest(flag=flag):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = rrt.main([flag])
                self.assertEqual(rc, 2)

    def test_validate_real_train_execution_fail_closed_all_rubric_checks(self) -> None:
        rrt = _load_run_real_train_module()
        valid = _make_valid_execution_summary()
        ok = rrt.validate_real_train_execution(valid)
        self.assertTrue(ok["scale_eligible"], ok)
        self.assertTrue(ok["real_train_eligible"], ok)
        self.assertTrue(ok["real_train_passed"], ok)
        self.assertEqual(ok["verdict_label"], "PASS (REAL-SCALE)")

        # Scale/demo floor breaches MUST be stamped REJECTED_NOT_REAL_TRAIN (DEMO/SMOKE)
        scale_demo_negatives = [
            ("fast_mode", lambda d: d.__setitem__("fast_mode", True)),
            ("datapack_mutated", lambda d: d.__setitem__("datapack_immutable", False)),
            ("bc_shuffle_high", lambda d: d["bc_metrics"].__setitem__("intra_board_shuffle_fraction", 0.12)),
            ("bc_styles_2", lambda d: d["bc_metrics"].__setitem__("rust_styles_count", 2)),
            ("ppo_1gen", lambda d: d.__setitem__("ppo_generations", d["ppo_generations"][:1])),
            ("ppo_l2_none", lambda d: d["ppo_generations"][0].__setitem__("weight_l2_delta_from_parent", None)),
            ("ppo_l2_zero", lambda d: d["ppo_generations"][0].__setitem__("weight_l2_delta_from_parent", 0.0)),
            ("ppo_0ep_iter", lambda d: d["ppo_generations"][0]["iter_episodes"].__setitem__(0, 0)),
            ("g1_low", lambda d: d["audits"][0].__setitem__("g1_stress_combats", 4000)),
            ("g3_release_gvp_low", lambda d: d["audits"][1]["gen_vs_prev"].__setitem__("num_games", 512)),
        ]
        for name, mut in scale_demo_negatives:
            with self.subTest(scale_demo_case=name):
                bad = copy.deepcopy(valid)
                mut(bad)
                res = rrt.validate_real_train_execution(bad)
                self.assertFalse(res["scale_eligible"], f"{name} should fail scale_eligible")
                self.assertFalse(res["real_train_eligible"], f"{name} should fail real_train_eligible")
                self.assertFalse(res["real_train_passed"], f"{name} should fail real_train_passed")
                self.assertEqual(res["verdict_label"], "REJECTED_NOT_REAL_TRAIN (DEMO/SMOKE)")

        # Full-scale runs failing a quality/gate threshold MUST be stamped FAIL (REAL-SCALE),
        # never PASS and never mislabeled as DEMO/SMOKE
        quality_gate_negatives = [
            ("bc_top1_none", lambda d: d["bc_metrics"].__setitem__("final_val_top1_acc", None)),
            ("bc_type_none", lambda d: d["bc_metrics"].__setitem__("final_val_type_acc", None)),
            ("bc_val_illegal_none", lambda d: d["bc_metrics"].__setitem__("val_illegal_count", None)),
            ("bc_val_illegal_1", lambda d: d["bc_metrics"].__setitem__("val_illegal_count", 1)),
            ("g2_illegal", lambda d: d["audits"][0].__setitem__("g2_illegal_actions", 1)),
            ("g4_acc_low", lambda d: d["audits"][1].__setitem__("g4_accuracy", 0.88)),
            ("g4_p95_high", lambda d: d["audits"][1].__setitem__("g4_p95_ms", 35.0)),
            ("g5_winner_ci_low", lambda d: d["audits"][1].__setitem__("g5_winner_ci", 0.90)),
            ("g5_clean_ood_none", lambda d: d["audits"][1].__setitem__("g5_clean_ood_tickets", None)),
            ("g5_clean_ood_3", lambda d: d["audits"][1].__setitem__("g5_clean_ood_tickets", 3)),
            ("all_gates_false", lambda d: d.__setitem__("all_gates_passed", False)),
        ]
        for name, mut in quality_gate_negatives:
            with self.subTest(quality_gate_case=name):
                bad = copy.deepcopy(valid)
                mut(bad)
                res = rrt.validate_real_train_execution(bad)
                self.assertTrue(res["scale_eligible"], f"{name} still met all scale floors")
                self.assertFalse(res["real_train_passed"], f"{name} MUST NOT pass")
                self.assertGreater(len(res["quality_gate_violations"]), 0)
                self.assertEqual(res["verdict_label"], "FAIL (REAL-SCALE)")

    def test_work_order_cannot_override_authoritative_ppo_kl_or_cvar_schedule(self) -> None:
        rrt = _load_run_real_train_module()
        from autotft_rl import PpoConfig, RewardShaperConfig  # type: ignore

        for helper in (rrt._apply_authoritative_config_to_work_order, _sync_work_order_to_authoritative_ppo_config):
            wo = WorkOrder(
                order_id="WO-TEST-KL",
                created_at="2026-12-09T00:00:00Z",
                iteration=2,
                target_agent="TrainingAgent",
                priority="P0",
                bottleneck_category="challenger_lp_push",
                title="Train TFT-A2",
                rationale="Advisory kl_coef=0.25 must not clobber authoritative 0.05",
                parameters={"kl_coef": 0.25, "cvar_weight": 0.45, "high_regret_weight": 1.8},
            )
            ppo_cfg = PpoConfig(
                kl_coef=0.05,
                high_regret_lr_scale=0.15,
                reward_config=RewardShaperConfig(cvar_weight=0.40, anneal_steps=150_000, min_dense_scale=0.15),
            )
            advisory = helper(wo, ppo_cfg)
            self.assertEqual(advisory["kl_coef"], 0.25)
            self.assertEqual(wo.parameters["advisory_original"]["kl_coef"], 0.25)
            # Simulate TrainingAgent.run_league_ppo_iteration's exact WorkOrder application
            if "kl_coef" in wo.parameters:
                ppo_cfg.kl_coef = max(float(ppo_cfg.kl_coef), float(wo.parameters["kl_coef"]))
            if "cvar_weight" in wo.parameters:
                ppo_cfg.reward_config.cvar_weight = float(wo.parameters["cvar_weight"])
            if "high_regret_weight" in wo.parameters:
                ppo_cfg.high_regret_lr_scale = min(0.30, 0.15 * float(wo.parameters["high_regret_weight"]))

            self.assertAlmostEqual(ppo_cfg.kl_coef, 0.05)
            self.assertAlmostEqual(ppo_cfg.reward_config.cvar_weight, 0.40)
            self.assertAlmostEqual(ppo_cfg.high_regret_lr_scale, 0.15)
            self.assertEqual(ppo_cfg.reward_config.anneal_steps, 150_000)

    def test_current_engine_g5_corpus_assembler_dedup_soak_and_immutability(self) -> None:
        rrt = _load_run_real_train_module()
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            s1, s2 = troot / "src1", troot / "src2"
            s1.mkdir()
            s2.mkdir()
            c_a = {"combat_id": "combat_0001", "stage": 2, "stage_round": "2-1", "seed": 11, "matchup": {"id": "A"}}
            c_b = {"combat_id": "combat_0002", "stage": 4, "stage_round": "4-2", "seed": 22, "matchup": {"id": "B"}}
            c_c = {"combat_id": "combat_0001", "stage": 5, "stage_round": "5-1", "seed": 33, "matchup": {"id": "C"}}
            (s1 / "combat_truth_corpus.json").write_text(json.dumps({"combats": [c_a, c_b]}), encoding="utf-8")
            (s2 / "combat_truth_corpus.json").write_text(json.dumps({"combats": [c_b, c_c]}), encoding="utf-8")
            (s1 / "dual_brain_session_report.json").write_text(
                json.dumps({
                    "model_id": "A1", "games_completed": 20, "crash_count": 0, "deadlock_count": 0, "desync_count": 0,
                    "capture_latency": {"count": 100, "mean_ms": 0.6, "p95_ms": 1.2, "max_ms": 2.0},
                    "vision_latency": {"count": 100, "mean_ms": 0.5, "p95_ms": 1.0, "max_ms": 1.5},
                }),
                encoding="utf-8",
            )
            (s2 / "dual_brain_session_report.json").write_text(
                json.dumps({
                    "model_id": "A2", "games_completed": 30, "crash_count": 0, "deadlock_count": 0, "desync_count": 0,
                    "capture_latency": {"count": 300, "mean_ms": 1.0, "p95_ms": 2.0, "max_ms": 4.0},
                    "vision_latency": {"count": 300, "mean_ms": 0.9, "p95_ms": 1.8, "max_ms": 3.0},
                }),
                encoding="utf-8",
            )
            out = troot / "assembled"
            mf = rrt.assemble_current_engine_g5_corpus(
                [s1, s2], out, data_dir=REPO_ROOT / "data" / "s19_19.1b", min_combats=3, min_soak_games=50
            )
            self.assertEqual(mf["total_raw_combats"], 4)
            self.assertEqual(mf["duplicates_removed"], 1)
            self.assertEqual(mf["total_unique_combats"], 3)
            self.assertEqual(mf["soak_summary"]["games_completed"], 50)
            self.assertAlmostEqual(mf["soak_summary"]["capture_mean_ms"], 0.9, places=4)
            self.assertAlmostEqual(mf["soak_summary"]["vision_mean_ms"], 0.8, places=4)
            self.assertTrue((out / "combat_truth_corpus.json").is_file())
            self.assertTrue((out / "bridge_soak_report.json").is_file())
            self.assertTrue((out / "corpus_manifest.json").is_file())

            # Below min_combats must fail closed!
            with self.assertRaises(rrt.RealTrainBudgetError):
                rrt.assemble_current_engine_g5_corpus(
                    [s1, s2], troot / "assembled_fail", data_dir=REPO_ROOT / "data" / "s19_19.1b", min_combats=1000
                )

        # Verify live materialized current-engine corpus on disk
        live_mf_p = REAL_TRAIN_DIR / "budget" / "g5_current_engine_corpus" / "corpus_manifest.json"
        if live_mf_p.is_file():
            live_mf = json.loads(live_mf_p.read_text(encoding="utf-8"))
            self.assertGreaterEqual(live_mf["total_unique_combats"], 1000)
            self.assertGreaterEqual(live_mf["soak_summary"]["games_completed"], 50)
            self.assertEqual(live_mf["soak_summary"]["desync_count"], 0)
            self.assertEqual(live_mf["soak_summary"]["crash_count"], 0)

    def test_g5_exact_seed_bit_parity_invariants(self) -> None:
        """Verifies #84 Hard Safety Invariants for G5 exact-seed tail disambiguation:
        1. `truth.seed is None` NEVER reclassifies (external matches always emit OOD).
        2. `ood_probe_ahri_garen` ALWAYS emits CRITICAL OOD (`probe_ood_tickets >= 1`).
        3. Stale M3 `combat_0168/0259/0538` ALL diverge on exact-seed parity (3 OOD tickets).
        4. Current-engine `ce_combat_0218` & `ce_combat_1046` verify bit-exact as `INFO / rare_rng_tail_verified`.
        """
        from autotft_flywheel.g5_calibrator import (
            detect_divergences,
            evaluate_matchup_g5,
            get_last_rare_rng_tail_events,
            import_tft_py,
            run_ood_sensitivity_probe,
        )
        from autotft_flywheel.g5_models import CombatGroundTruth

        data_dir = REPO_ROOT / "data" / "s19_19.1b"
        g5_cfg = json.loads((data_dir / "g5_calibrated_config.json").read_text(encoding="utf-8"))
        backend = import_tft_py()

        # Invariant 2: OOD sensitivity probe MUST still fire >= 1 ticket
        _, _, probe_tickets, _ = run_ood_sensitivity_probe(
            data_dir=data_dir, config_overrides=g5_cfg, num_runs=200, base_seed=88000, sim_backend=backend
        )
        self.assertGreaterEqual(len(probe_tickets), 1)

        # Invariant 3: Legacy pre-00:28 M3 stale combats MUST still all emit OOD tickets (3/3)
        m3_corpus_p = REPO_ROOT / "data" / "m3_artifacts" / "combat_truth_corpus.json"
        if m3_corpus_p.is_file():
            m3_combats = json.loads(m3_corpus_p.read_text(encoding="utf-8"))["combats"]
            m3_evals = []
            for cid in ("combat_0168", "combat_0259", "combat_0538"):
                raw_c = next(c for c in m3_combats if c["combat_id"] == cid)
                truth = CombatGroundTruth.from_dict(raw_c)
                ev = evaluate_matchup_g5(
                    data_dir=data_dir,
                    truth=truth,
                    num_runs=1000,
                    base_seed=50000,
                    config_overrides=g5_cfg,
                    sim_backend=backend,
                )
                self.assertTrue(ev.is_ood, f"Stale M3 {cid} MUST remain OOD!")
                m3_evals.append(ev)
            m3_tickets = detect_divergences(m3_evals, data_dir=data_dir, ticket_prefix="TEST-M3")
            self.assertEqual(len(m3_tickets), 3)

        # Invariant 1 & 4: Current-engine ce_combat_0218 & ce_combat_1046
        ce_corpus_p = REAL_TRAIN_DIR / "budget" / "g5_current_engine_corpus" / "combat_truth_corpus.json"
        if ce_corpus_p.is_file():
            ce_combats = json.loads(ce_corpus_p.read_text(encoding="utf-8"))["combats"]
            ce_evals = []
            for cid in ("ce_combat_0218", "ce_combat_1046"):
                raw_c = next(c for c in ce_combats if c["combat_id"] == cid)
                truth = CombatGroundTruth.from_dict(raw_c)
                # With explicit seed -> verified bit-exact rare RNG tail (NOT OOD)
                ev_seeded = evaluate_matchup_g5(
                    data_dir=data_dir,
                    truth=truth,
                    num_runs=1000,
                    base_seed=50000,
                    config_overrides=g5_cfg,
                    sim_backend=backend,
                )
                self.assertFalse(ev_seeded.is_ood, f"Bit-exact {cid} should reclassify as rare tail")
                self.assertTrue(getattr(ev_seeded, "rare_rng_tail_verified", False))
                ce_evals.append(ev_seeded)

                # With seed=None (external client log) -> MUST NEVER reclassify; MUST emit OOD!
                truth_no_seed = copy.deepcopy(truth)
                truth_no_seed.seed = None  # type: ignore[assignment]
                ev_unseeded = evaluate_matchup_g5(
                    data_dir=data_dir,
                    truth=truth_no_seed,
                    num_runs=1000,
                    base_seed=50000,
                    config_overrides=g5_cfg,
                    sim_backend=backend,
                )
                self.assertTrue(ev_unseeded.is_ood, f"Seedless {cid} MUST NEVER reclassify!")

            ce_tickets = detect_divergences(ce_evals, data_dir=data_dir, ticket_prefix="TEST-CE")
            self.assertEqual(len(ce_tickets), 0)
            tails = get_last_rare_rng_tail_events("TEST-CE")
            self.assertEqual(len(tails), 2)
            self.assertEqual({t["combat_id"] for t in tails}, {"ce_combat_0218", "ce_combat_1046"})

    def test_powershell_launcher_refuses_fast_and_validates_real_config(self) -> None:
        if not LAUNCH_PS1_PATH.is_file():
            self.skipTest("launch_real_train.ps1 not present")
        res_fast = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCH_PS1_PATH), "-Fast"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_fast.returncode, 2, res_fast.stdout + res_fast.stderr)
        self.assertIn("REAL-TRAIN REJECTED", res_fast.stderr + res_fast.stdout)

        res_val = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCH_PS1_PATH), "-ValidateOnly"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_val.returncode, 0, res_val.stdout + res_val.stderr)
        self.assertIn("REAL_SCALE_CONFIG_VALID", res_val.stdout)


if __name__ == "__main__":
    unittest.main()
