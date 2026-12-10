"""Comprehensive unit & integration tests for M4 TFTBench (1,000 cases),
TFTBench Evaluator, G2 Contract & Mask Gate, and G1–G4 Automated Gate Pipeline.

Run via:
    python -m unittest discover -s E:\\TFT\\python\\autotft_flywheel\\tests -v
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest

_PY_ROOT = Path(__file__).resolve().parents[2]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

import autotft_flywheel as fw
from autotft_flywheel.g2_contract import (
    ACTION_MASK_LEN,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TOKEN_DIM,
    build_canonical_contract_metadata,
    load_python_tensor_encoder,
    run_g2_contract_audit,
)
from autotft_flywheel.gates_g1_g4 import (
    CHALLENGER_LP_TABLE,
    bootstrap_paired_ci,
    build_rust_cargo_env,
    evaluate_paired_placements,
    paired_t_test_one_sided,
    placement_to_challenger_lp,
    regularized_incomplete_beta,
    run_g1_gate,
    run_g2_gate,
    run_g3_gate,
    run_g4_gate,
    run_m4_gate_pipeline,
)
from autotft_flywheel.research_memory import TypedResearchMemory
from autotft_flywheel.tftbench_builder import (
    CASES_PER_CATEGORY,
    TFTBENCH_CATEGORIES,
    TOTAL_TFTBENCH_CASES,
    build_tftbench_suite,
    load_tftbench_suite,
    validate_tftbench_suite,
)
from autotft_flywheel.tftbench_eval import (
    TftBenchBaselineSolver,
    evaluate_tftbench,
    strip_ground_truth,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
BENCH_PATH = REPO_ROOT / "data" / "tftbench" / "tftbench_s19_v1.json"


# ---------------------------------------------------------------------------
# Helper Mock Rust Backend for Deterministic G2 Cross-Language Parity Tests
# ---------------------------------------------------------------------------


class _MirrorRustBackend:
    """Test double that mirrors canonical Python encoding with optional injected drift."""

    def __init__(
        self,
        data_dir: Path,
        *,
        corrupt_vocab_hash: bool = False,
        tensor_drift: float = 0.0,
        flip_mask_idx: int | None = None,
    ) -> None:
        self._enc = load_python_tensor_encoder(data_dir)
        self._corrupt_vocab_hash = corrupt_vocab_hash
        self._tensor_drift = tensor_drift
        self._flip_mask_idx = flip_mask_idx

    def contract_metadata(self) -> dict:
        meta = copy.deepcopy(self._enc.contract_metadata())
        if self._corrupt_vocab_hash:
            meta["vocab_hash"] = "deadbeefcafebabe"
        return meta

    def encode_public_view_json(self, public_view_json: str) -> list[float]:
        vec = list(self._enc.encode_public_view_dict(json.loads(public_view_json)))
        if self._tensor_drift != 0.0:
            vec[33] += self._tensor_drift
        return vec

    def compute_legal_action_mask_json(self, public_view_json: str) -> list[int]:
        mask = list(self._enc.compute_legal_action_mask_from_public_view_dict(json.loads(public_view_json)))
        if self._flip_mask_idx is not None:
            mask[self._flip_mask_idx] = 1 - mask[self._flip_mask_idx]
        return mask


# ---------------------------------------------------------------------------
# 1. TFTBench 1,000-Case Dataset & Builder Tests
# ---------------------------------------------------------------------------


class TestTftBenchSuiteIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.suite = load_tftbench_suite(BENCH_PATH)
        cls.tft_py = fw.import_tft_py()

    def test_1000_case_suite_exists_and_passes_strict_validation(self) -> None:
        self.assertTrue(BENCH_PATH.exists(), f"Missing {BENCH_PATH}")
        ok, errors, stats = validate_tftbench_suite(
            self.suite,
            DATA_DIR,
            require_exact_1000=True,
            expected_per_category=CASES_PER_CATEGORY,
        )
        self.assertTrue(ok, f"TFTBench validation errors: {errors[:10]}")
        self.assertEqual(stats["total_cases"], TOTAL_TFTBENCH_CASES)
        self.assertEqual(stats["unique_ids"], TOTAL_TFTBENCH_CASES)
        for cat in TFTBENCH_CATEGORIES:
            self.assertEqual(stats["counts_by_category"][cat], CASES_PER_CATEGORY)

    def test_bench_rs_exact_field_contract_across_all_1000_cases(self) -> None:
        self.assertEqual(self.suite["schema_version"], 1)
        self.assertEqual(self.suite["patch"], "19.1b")
        for c in self.suite["cases"]:
            self.assertEqual(c["payload"]["kind"], c["category"])
            self.assertTrue(c.get("rationale"))
            cat = c["category"]
            p = c["payload"]
            if cat == "WinratePrediction":
                self.assertEqual(p["num_seeds"], 128)
                self.assertAlmostEqual(p["tolerance"], 0.08, places=6)
                self.assertIn("blue", p["matchup"])
                self.assertIn("red", p["matchup"])
            elif cat == "Positioning":
                self.assertEqual(len(p["candidate_blue_boards"]), 4)
                self.assertGreaterEqual(len(p["expected_best_indices"]), 1)
                self.assertLess(len(p["expected_best_indices"]), 4)
            elif cat == "EconomyRollLevel":
                self.assertIn(p["expected_action"], p["options"])
                self.assertEqual(len(p["shop"]), 5)
            elif cat == "AugmentChoice":
                self.assertEqual(len(p["offered_augments"]), 3)
                self.assertIn(p["expected_choice"], p["offered_augments"])
            elif cat == "ItemCraft":
                self.assertEqual(len(p["candidate_crafts"]), 4)
                self.assertTrue(0 <= p["expected_craft_index"] < 4)

    def test_live_engine_grounding_winrate_and_positioning_samples(self) -> None:
        wp_cases = [c for c in self.suite["cases"] if c["category"] == "WinratePrediction"]
        pos_cases = [c for c in self.suite["cases"] if c["category"] == "Positioning"]

        # Re-simulate 5 WinratePrediction cases at exact 256 seeds -> exact bit-for-bit label match!
        for c in wp_cases[::40]:
            m = c["payload"]["matchup"]
            cm = self.tft_py.compile_matchup_json(str(DATA_DIR), json.dumps(m))
            res = self.tft_py.simulate_batch(cm, num_runs=256, base_seed=m["seed"])
            expected_wr = res["blue_wins"] / res["total_runs"]
            self.assertAlmostEqual(
                c["payload"]["expected_blue_winrate"],
                expected_wr,
                places=5,
                msg=f"Winrate label drift on {c['id']}",
            )

        # Re-simulate 5 Positioning cases on CRN seeds -> verify spread >= 0.06 and exact best indices!
        for c in pos_cases[::40]:
            base_m = c["payload"]["base_matchup"]
            crn_seed = base_m["seed"]
            num_seeds = c["payload"]["num_seeds"]
            wrs = []
            for cand_blue in c["payload"]["candidate_blue_boards"]:
                m_cand = dict(base_m, blue=cand_blue)
                cm = self.tft_py.compile_matchup_json(str(DATA_DIR), json.dumps(m_cand))
                res = self.tft_py.simulate_batch(cm, num_runs=num_seeds, base_seed=crn_seed)
                wrs.append(res["blue_wins"] / res["total_runs"])
            max_wr, min_wr = max(wrs), min(wrs)
            self.assertGreaterEqual(max_wr - min_wr, 0.06 - 1e-6, msg=f"Trivial spread on {c['id']}")
            recomputed_best = [i for i, w in enumerate(wrs) if (max_wr - w) <= 0.02 + 1e-9]
            self.assertEqual(c["payload"]["expected_best_indices"], recomputed_best)

    def test_builder_is_fully_deterministic_for_fixed_seed(self) -> None:
        s1 = build_tftbench_suite(
            DATA_DIR,
            seed=9911,
            cases_per_category=2,
            winrate_sim_seeds=32,
            positioning_crn_seeds=32,
            sim_backend=self.tft_py,
        )
        s2 = build_tftbench_suite(
            DATA_DIR,
            seed=9911,
            cases_per_category=2,
            winrate_sim_seeds=32,
            positioning_crn_seeds=32,
            sim_backend=self.tft_py,
        )
        self.assertEqual(s1, s2)
        ok, errs, stats = validate_tftbench_suite(
            s1, DATA_DIR, require_exact_1000=False, expected_per_category=2
        )
        self.assertTrue(ok, f"Mini suite errors: {errs}")
        self.assertEqual(stats["total_cases"], 10)

    def test_validator_rejects_bad_recipe_and_duplicate_id(self) -> None:
        broken = copy.deepcopy(self.suite)
        broken["cases"][1]["id"] = broken["cases"][0]["id"]
        # Corrupt an ItemCraft recipe
        ic = next(c for c in broken["cases"] if c["category"] == "ItemCraft")
        ic["payload"]["candidate_crafts"][0]["components_used"] = [
            "TFT_Item_BFSword",
            "TFT_Item_BFSword",
        ]
        ic["payload"]["candidate_crafts"][0]["item_id"] = "TFT_Item_WarmogsArmor"
        ok, errs, _ = validate_tftbench_suite(broken, DATA_DIR, require_exact_1000=True)
        self.assertFalse(ok)
        self.assertTrue(any("duplicate case id" in e for e in errs))
        self.assertTrue(any("recipe mismatch" in e for e in errs))


# ---------------------------------------------------------------------------
# 2. TFTBench Evaluator & Baseline Solver Tests
# ---------------------------------------------------------------------------


class TestTftBenchEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.suite = load_tftbench_suite(BENCH_PATH)

    def test_strip_ground_truth_prevents_label_leakage(self) -> None:
        for cat in TFTBENCH_CATEGORIES:
            sample = next(c for c in self.suite["cases"] if c["category"] == cat)
            blind = strip_ground_truth(sample)
            self.assertNotIn("rationale", blind)
            self.assertNotIn("tags", blind)
            for key in (
                "expected_blue_winrate",
                "expected_best_indices",
                "expected_action",
                "expected_choice",
                "expected_craft_index",
            ):
                self.assertNotIn(key, blind["payload"])

    def test_baseline_solver_accuracy_and_under_30ms_latency(self) -> None:
        solver = TftBenchBaselineSolver(DATA_DIR, use_sim=True, winrate_seeds=48, positioning_seeds=24)
        rep = evaluate_tftbench(
            self.suite,
            solver,
            max_cases_per_category=20,
            stratified_seed=42,
            latency_budget_ms=30.0,
        )
        self.assertEqual(rep.total_cases, 100)
        self.assertEqual(rep.error_count, 0)
        self.assertGreaterEqual(rep.overall_accuracy, 0.85)
        self.assertTrue(rep.latency_within_budget)
        self.assertLess(rep.mean_ms, 30.0)
        self.assertLess(rep.p95_ms, 30.0)
        self.assertLess(rep.p99_ms, 30.0)
        for cat in TFTBENCH_CATEGORIES:
            self.assertEqual(rep.per_category[cat].total, 20)

    def test_evaluator_enforces_latency_budget_and_handles_slow_solver(self) -> None:
        class _SlowDummySolver:
            name = "SlowDummySolver"

            def solve(self, blind_case: dict) -> object:
                time.sleep(0.035)
                cat = blind_case["category"]
                if cat == "WinratePrediction":
                    return 0.5
                if cat in ("Positioning", "ItemCraft"):
                    return 0
                if cat == "EconomyRollLevel":
                    return blind_case["payload"]["options"][0]
                return blind_case["payload"]["offered_augments"][0]

        rep = evaluate_tftbench(
            self.suite,
            _SlowDummySolver(),
            max_cases_per_category=1,
            latency_budget_ms=30.0,
        )
        self.assertEqual(rep.total_cases, 5)
        self.assertFalse(rep.latency_within_budget)
        self.assertGreaterEqual(rep.p95_ms, 30.0)


# ---------------------------------------------------------------------------
# 3. G2 Contract & Legal Action Mask Audit Tests
# ---------------------------------------------------------------------------


class TestG2ContractAndMaskGate(unittest.TestCase):
    def test_canonical_vocab_hash_and_constants(self) -> None:
        meta = build_canonical_contract_metadata(DATA_DIR)
        self.assertEqual(meta["contract_version"], OBS_CONTRACT_VERSION)
        self.assertEqual(meta["obs_shape"], [NUM_TOKENS, TOKEN_DIM])
        self.assertEqual(meta["action_mask_len"], ACTION_MASK_LEN)
        self.assertEqual(meta["num_action_types"], NUM_ACTION_TYPES)
        self.assertEqual(meta["champion_count"], 62)
        self.assertEqual(meta["item_count"], 64)  # 60 items.json + 4 builtin consumables
        self.assertEqual(meta["trait_count"], 28)
        self.assertEqual(meta["augment_count"], 28)
        self.assertEqual(meta["vocab_hash"], "2dd7d2bc34c1accd")
        self.assertEqual(OBS_FLAT_LEN, 2400)

    def test_live_python_encoder_audit_passes_with_zero_leaks_or_deadlocks(self) -> None:
        rep = run_g2_contract_audit(DATA_DIR, num_fuzz_steps=300, require_rust_macro_env=False)
        self.assertTrue(rep.passed, f"G2 audit failed: {[c.to_dict() for c in rep.checks]}")
        self.assertTrue(rep.python_encoder_available)
        self.assertEqual(rep.canonical_vocab_hash, "2dd7d2bc34c1accd")
        self.assertEqual(rep.illegal_actions_leaked, 0)
        self.assertEqual(rep.deadlock_count, 0)
        self.assertEqual(rep.mask_bit_mismatches, 0)
        self.assertLess(rep.max_tensor_abs_diff, 1e-5)

    def test_cross_language_rust_parity_pass_and_drift_detection(self) -> None:
        # 1. Exact Rust mirror passes under require_rust_macro_env=True
        mirror = _MirrorRustBackend(DATA_DIR)
        ok_rep = run_g2_contract_audit(
            DATA_DIR, rust_backend=mirror, num_fuzz_steps=120, require_rust_macro_env=True
        )
        self.assertTrue(ok_rep.passed, f"Mirror G2 failed: {[c.to_dict() for c in ok_rep.checks]}")
        self.assertTrue(ok_rep.rust_macro_env_available)
        self.assertEqual(ok_rep.max_tensor_abs_diff, 0.0)
        self.assertEqual(ok_rep.mask_bit_mismatches, 0)

        # 2. Vocab hash drift caught by G2.1
        bad_vocab = _MirrorRustBackend(DATA_DIR, corrupt_vocab_hash=True)
        r_vocab = run_g2_contract_audit(
            DATA_DIR, rust_backend=bad_vocab, num_fuzz_steps=20, require_rust_macro_env=True
        )
        self.assertFalse(r_vocab.passed)
        self.assertFalse(r_vocab.checks[0].passed)

        # 3. Tensor float drift (> 1e-5) caught by G2.2
        bad_tensor = _MirrorRustBackend(DATA_DIR, tensor_drift=5e-4)
        r_tensor = run_g2_contract_audit(
            DATA_DIR, rust_backend=bad_tensor, num_fuzz_steps=20, require_rust_macro_env=True
        )
        self.assertFalse(r_tensor.passed)
        self.assertFalse(r_tensor.checks[1].passed)
        self.assertGreaterEqual(r_tensor.max_tensor_abs_diff, 4e-4)

        # 4. Single mask bit mismatch caught by G2.3
        bad_mask = _MirrorRustBackend(DATA_DIR, flip_mask_idx=9)
        r_mask = run_g2_contract_audit(
            DATA_DIR, rust_backend=bad_mask, num_fuzz_steps=20, require_rust_macro_env=True
        )
        self.assertFalse(r_mask.passed)
        self.assertFalse(r_mask.checks[2].passed)
        self.assertGreater(r_mask.mask_bit_mismatches, 0)

    def test_multidim_memoryview_unpacking_for_wave2_vec_macro_env(self) -> None:
        from array import array
        from autotft_flywheel.g2_contract import _unpack_mask_ints, _unpack_obs_floats

        flat_f = array("f", [float(i) * 0.25 for i in range(OBS_FLAT_LEN)])
        mv_3d = memoryview(flat_f).cast("B").cast("f", shape=(1, NUM_TOKENS, TOKEN_DIM))
        unpacked_f = _unpack_obs_floats(mv_3d)
        self.assertEqual(len(unpacked_f), OBS_FLAT_LEN)
        self.assertAlmostEqual(unpacked_f[123], 123 * 0.25, places=6)

        flat_m = bytearray(i % 2 for i in range(ACTION_MASK_LEN))
        mv_2d = memoryview(flat_m).cast("B", shape=(1, ACTION_MASK_LEN))
        unpacked_m = _unpack_mask_ints(mv_2d)
        self.assertEqual(unpacked_m, list(flat_m))


# ---------------------------------------------------------------------------
# 4. G1–G4 Gates & Unified M4 Pipeline Tests
# ---------------------------------------------------------------------------


class TestG1ToG4GatesAndPipeline(unittest.TestCase):
    def test_challenger_asymmetric_lp_and_student_t_math(self) -> None:
        self.assertEqual(CHALLENGER_LP_TABLE, (35, 25, 18, 10, -12, -25, -45, -80))
        self.assertEqual([placement_to_challenger_lp(i) for i in range(1, 9)], list(CHALLENGER_LP_TABLE))
        with self.assertRaises(ValueError):
            placement_to_challenger_lp(0)
        with self.assertRaises(ValueError):
            placement_to_challenger_lp(9)

        # Analytical check: Student-t with df=1 (Cauchy), t=1.0 -> one-sided p = 0.25 exactly
        x = 1.0 / (1.0 + 1.0)
        two_sided = regularized_incomplete_beta(0.5, 0.5, x)
        self.assertAlmostEqual(two_sided, 0.5, places=6)

        # Strong positive paired deltas -> tiny p-value & positive bootstrap 95% CI
        deltas = [12.0, 18.0, 8.0, 22.0, 15.0, 10.0, 25.0, 14.0] * 10
        t_stat, p_val, df = paired_t_test_one_sided(deltas)
        self.assertEqual(df, len(deltas) - 1)
        self.assertGreater(t_stat, 10.0)
        self.assertLess(p_val, 1e-10)
        mean_d, lo, hi = bootstrap_paired_ci(deltas, num_resamples=500, seed=7)
        self.assertGreater(lo, 0.0)
        self.assertLessEqual(lo, mean_d)
        self.assertLessEqual(mean_d, hi)

    def test_g3_paired_ab_pass_and_fail_verdicts(self) -> None:
        rng = random.Random(2026)
        base_p = [rng.randint(3, 8) for _ in range(120)]
        strong_cand_p = [max(1, p - rng.choice([0, 1, 1, 2])) for p in base_p]

        pass_stage = run_g3_gate(
            num_games=120,
            candidate_placements=strong_cand_p,
            baseline_placements=base_p,
            num_bootstrap=500,
        )
        self.assertTrue(pass_stage.passed, pass_stage.to_dict())
        self.assertGreater(pass_stage.metrics["paired_delta"]["mean_lp_delta"], 0.0)
        self.assertLess(pass_stage.metrics["paired_delta"]["one_sided_p_value"], 0.05)

        # Identical placements MUST fail G3 (no significant uplift)
        fail_stage = run_g3_gate(
            num_games=120,
            candidate_placements=list(base_p),
            baseline_placements=list(base_p),
            num_bootstrap=500,
        )
        self.assertFalse(fail_stage.passed)

    def test_g1_cross_thread_determinism_stress_and_linker_env(self) -> None:
        env, used_lld = build_rust_cargo_env()
        self.assertIsInstance(env, dict)
        if used_lld:
            self.assertIn("lld-link", env.get("RUSTFLAGS", ""))

        g1 = run_g1_gate(
            REPO_ROOT,
            DATA_DIR,
            run_cargo_test=False,
            determinism_threads=4,
            determinism_seeds=64,
            stress_combats=4_000,
        )
        self.assertTrue(g1.passed, g1.to_dict())
        self.assertEqual(g1.metrics["stress_combats_executed"], 4_000)
        self.assertGreater(g1.metrics["stress_combats_per_sec"], 1_000.0)

    def test_g2_and_g4_gates_live(self) -> None:
        # Live Rust VecMacroEnv <-> Python PlayerViewTensorEncoder G2 Contract v1 parity
        g2_stage, audit = run_g2_gate(DATA_DIR, num_fuzz_steps=160, require_rust_macro_env=True)
        self.assertTrue(g2_stage.passed, g2_stage.to_dict())
        self.assertTrue(audit.rust_macro_env_available)
        self.assertEqual(audit.canonical_vocab_hash, "2dd7d2bc34c1accd")
        self.assertLess(audit.max_tensor_abs_diff, 1e-5)
        self.assertEqual(audit.mask_bit_mismatches, 0)
        self.assertEqual(audit.illegal_actions_leaked, 0)
        self.assertEqual(audit.deadlock_count, 0)
        self.assertGreaterEqual(audit.snapshots_checked, 20)

        # Live G4 gate including Rust tft_py.validate_tftbench + TFTBench + held-out seeds
        g4_stage, eval_rep = run_g4_gate(
            DATA_DIR,
            BENCH_PATH,
            min_accuracy=0.80,
            latency_budget_ms=30.0,
            max_cases_per_category=10,
            require_exact_1000=True,
            heldout_seeds=32,
        )
        self.assertTrue(g4_stage.passed, g4_stage.to_dict())
        rust_vt = g4_stage.metrics.get("rust_validate_tftbench")
        self.assertIsNotNone(rust_vt)
        self.assertTrue(rust_vt["valid"])
        self.assertEqual(rust_vt["total_cases"], 1000)
        self.assertEqual(rust_vt["matchups_validated"], 1200)
        self.assertGreaterEqual(eval_rep.overall_accuracy, 0.80)
        self.assertTrue(eval_rep.latency_within_budget)

    def test_g3_live_rust_vec_macro_env_paired_games(self) -> None:
        g3_stage = run_g3_gate(
            num_games=16,
            data_dir=DATA_DIR,
            use_vec_macro_env=True,
            vec_batch_size=16,
            num_bootstrap=300,
        )
        self.assertTrue(g3_stage.passed, g3_stage.to_dict())
        self.assertEqual(g3_stage.metrics["source"], "rust_vec_macro_env_8p_paired")
        self.assertGreater(g3_stage.checks[0].metrics["total_combats_simulated"], 0)
        self.assertGreater(g3_stage.metrics["paired_delta"]["mean_lp_delta"], 0.0)
        self.assertLess(g3_stage.metrics["paired_delta"]["one_sided_p_value"], 0.05)

    def test_unified_m4_gate_pipeline_emits_reports_and_memory_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "m4_report"
            jsonl_out = out_dir / "research_memory.jsonl"
            report = run_m4_gate_pipeline(
                repo_root=REPO_ROOT,
                data_dir=DATA_DIR,
                bench_path=BENCH_PATH,
                out_dir=out_dir,
                run_cargo_test=False,
                stress_combats=2_000,
                require_rust_macro_env=True,
                g3_num_games=16,
                g3_vec_batch_size=16,
                g4_min_accuracy=0.80,
                g4_latency_budget_ms=30.0,
                g4_max_cases_per_category=8,
                g4_require_exact_1000=True,
                report_basename="g1_g4_gate_report",
                memory_jsonl_out=jsonl_out,
            )
            self.assertTrue(report.passed, report.to_dict())
            self.assertTrue(Path(report.report_json_path).exists())
            self.assertTrue(Path(report.report_md_path).exists())
            self.assertTrue(jsonl_out.exists())
            self.assertEqual(Path(report.report_json_path).name, "g1_g4_gate_report.json")
            self.assertEqual(Path(report.report_md_path).name, "g1_g4_gate_report.md")

            # Verify JSON & Markdown content
            loaded_json = json.loads(Path(report.report_json_path).read_text(encoding="utf-8"))
            self.assertTrue(loaded_json["passed"])
            self.assertEqual(set(loaded_json["gates"].keys()), {"G1", "G2", "G3", "G4"})
            md_text = Path(report.report_md_path).read_text(encoding="utf-8")
            self.assertIn("AutoTFT Milestone M4 Gate Pipeline Report", md_text)
            self.assertIn("TFTBench Breakdown", md_text)

            # Verify TypedResearchMemory integrity (5 hash-chained entries: G1, G2, G3, G4, M4 summary)
            mem = TypedResearchMemory(out_dir / "research_memory")
            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Memory integrity errors: {errs}")
            self.assertEqual(len(mem.list_entries()), 5)
            self.assertEqual(len(jsonl_out.read_text(encoding="utf-8").strip().splitlines()), 5)

    def test_package_exports_all_m4_symbols(self) -> None:
        for sym in (
            "build_tftbench_suite",
            "validate_tftbench_suite",
            "TftBenchBaselineSolver",
            "evaluate_tftbench",
            "run_g2_contract_audit",
            "build_canonical_contract_metadata",
            "run_g1_gate",
            "run_g2_gate",
            "run_g3_gate",
            "run_g4_gate",
            "run_m4_gate_pipeline",
            "CHALLENGER_LP_TABLE",
        ):
            self.assertTrue(hasattr(fw, sym), f"Missing export autotft_flywheel.{sym}")


if __name__ == "__main__":
    unittest.main()
