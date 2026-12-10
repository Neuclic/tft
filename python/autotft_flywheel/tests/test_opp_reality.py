"""Unit & live empirical tests for M5 Real-Scale Reality-Calibrated Opponent Pool (`opp-reality`).

Covers:
1. Coordinate normalization across Blue global (`4..7`), player-local (`0..3`), and `tile_id` encodings.
2. Honest read-only incremental `metatft_positions` ingestion: missing dir, empty dir (0 fabricated
   records!), and live `derived/boards.jsonl` schema with `champion_id: null` filtering & dedup.
3. Anti-fake-PASS ladder provenance auditing (`Challenger_NPC_*` -> `local_simulated_50_npc`,
   `is_real_server_ladder == False`).
4. Schema-tolerant `@pos-ingest` `position_priors_by_stage.json` integration.
5. Diverse 5-archetype 7-seat Rust `VecMacroEnv.set_opponent_mix` synthesis with cost-tier-aware
   `board_focus` selection (avoiding Stage 4-2 1-cost trait traps).
6. Live multi-source calibration over `M3 + M4 + all M5 deploy_* + metatft_positions + s19_19.1b`
   and empirical `VecMacroEnv` Stage 4-2 board diagnostic comparing old vs calibrated opponent mix.

Run via:
    python -m unittest autotft_flywheel.tests.test_opp_reality -v
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

_PY_ROOT = Path(__file__).resolve().parents[2]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from autotft_flywheel.opponent_calibration import (
    LEGACY_M5_DEMO_RUST_MIX,
    VALID_RUST_OPPONENT_STYLES,
    RealityCalibratedOpponentPool,
    _normalize_unit_row_col,
    apply_opponent_pool_to_vec_env,
    audit_opponent_mix_on_vec_macro_env,
    audit_ranked_ladder_provenance,
    calibrate_opponent_pool_from_trajectories,
    discover_trajectory_files,
    inspect_and_ingest_metatft_positions,
    load_position_priors_for_calibration,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
M3_DIR = REPO_ROOT / "data" / "m3_artifacts"
M4_DIR = REPO_ROOT / "data" / "m4_artifacts"
M5_DIR = REPO_ROOT / "data" / "m5_artifacts"
METATFT_DIR = REPO_ROOT / "data" / "metatft_positions"
OLD_MIX_PATH = M5_DIR / "opponent_pools" / "pool_19.1b_iter2_rust_mix.json"
REAL_TRAIN_POOLS_DIR = M5_DIR / "real_train" / "opponent_pools"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestCoordinateNormalization(unittest.TestCase):
    def test_blue_global_and_player_local_normalization(self) -> None:
        # Blue global coords (auto_scout_snapshots.jsonl): row 4..7 -> local 0..3
        self.assertEqual(_normalize_unit_row_col({"row": 4, "col": 3}), (0, 3))
        self.assertEqual(_normalize_unit_row_col({"row": 5, "col": 1}), (1, 1))
        self.assertEqual(_normalize_unit_row_col({"row": 7, "col": 0}), (3, 0))
        self.assertEqual(_normalize_unit_row_col({"row": 7, "col": 6}), (3, 6))
        # Player-local coords (combat_truth_corpus / metatft_positions): 0..3 unchanged
        self.assertEqual(
            _normalize_unit_row_col({"row": 0, "col": 2, "is_player_local_coords": True}),
            (0, 2),
        )
        self.assertEqual(
            _normalize_unit_row_col({"row": 3, "col": 6, "is_player_local_coords": True}),
            (3, 6),
        )
        # Flat tile_id fallback (both local 0..27 and global 28..55)
        self.assertEqual(_normalize_unit_row_col({"tile_id": 21}), (3, 0))
        self.assertEqual(_normalize_unit_row_col({"tile_id": 28 + 3}), (0, 3))
        self.assertEqual(_normalize_unit_row_col({"tile_id": 49 + 6}), (3, 6))
        # Invalid / missing coordinates return None
        self.assertIsNone(_normalize_unit_row_col({"row": 9, "col": 0}))
        self.assertIsNone(_normalize_unit_row_col({}))

    def test_auto_scout_snapshots_with_blue_global_rows_4_to_7_are_not_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "auto_scout_snapshots.jsonl"
            rec = {
                "game_id": 0,
                "stage_round": "4-2",
                "opponents": [
                    {
                        "seat_idx": 1,
                        "hp": 62,
                        "alive": True,
                        "level": 8,
                        "gold_tier": 2,
                        "augments": ["TFT19_Augment_JeweledLotus"],
                        "active_traits": {"KDA": 5, "Arcanist": 2},
                        "units": [
                            {"champion_id": "TFT19_Neeko", "star": 2, "row": 4, "col": 3, "items": ["TFT_Item_WarmogsArmor"]},
                            {"champion_id": "TFT19_Ahri", "star": 2, "row": 7, "col": 0, "items": ["TFT_Item_BlueBuff"]},
                        ],
                    }
                ],
            }
            snap_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            pool = calibrate_opponent_pool_from_trajectories(
                Path(tmp), data_dir=DATA_DIR, pool_version="test_global_rows"
            )
            self.assertEqual(pool.positioning_habits.boards_analyzed, 1)
            self.assertAlmostEqual(pool.positioning_habits.frontline_row_rate, 0.5, places=4)
            self.assertAlmostEqual(pool.positioning_habits.backline_corner_carry_rate, 1.0, places=4)
            self.assertIn("4", pool.positioning_habits.by_stage)


class TestMetaTftPositionsHonestIngestion(unittest.TestCase):
    def test_missing_metatft_dir_reports_honest_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            res = inspect_and_ingest_metatft_positions(missing)
            self.assertEqual(res["status"], "missing")
            self.assertFalse(res["used"])
            self.assertEqual(res["file_count"], 0)
            self.assertEqual(res["record_count"], 0)
            self.assertEqual(res["records"], [])

    def test_empty_metatft_dir_with_only_state_and_logs_reports_honest_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "metatft_positions"
            for sub in ("derived", "raw", "logs", "state"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            (root / "state" / "cursor.json").write_text('{"cursor": 0}\n', encoding="utf-8")
            (root / "logs" / "collector.log").write_text("started\n", encoding="utf-8")
            (root / "index.jsonl").write_text('{"uuid":"x"}\n', encoding="utf-8")
            res = inspect_and_ingest_metatft_positions(root)
            self.assertEqual(res["status"], "empty_directory")
            self.assertFalse(res["used"])
            self.assertEqual(res["file_count"], 0)
            self.assertEqual(res["record_count"], 0)
            self.assertGreaterEqual(res["ignored_metadata_files"], 2)

    def test_derived_boards_jsonl_filters_null_champion_id_and_dedups_raw(self) -> None:
        champs = {
            c["id"]: c
            for c in json.loads((DATA_DIR / "champions.json").read_text(encoding="utf-8"))
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "metatft_positions"
            (root / "derived").mkdir(parents=True, exist_ok=True)
            (root / "raw").mkdir(parents=True, exist_ok=True)
            (root / "state").mkdir(parents=True, exist_ok=True)
            # Decoy raw + metadata files that MUST NOT be double-counted when derived/boards.jsonl exists
            (root / "raw" / "match_1.json").write_text('{"raw": true}\n', encoding="utf-8")
            (root / "derived" / "export_summary.json").write_text('{"matches": 1}\n', encoding="utf-8")
            (root / "index.jsonl").write_text('{"uuid": "m1"}\n', encoding="utf-8")
            (root / "state" / "wm.json").write_text('{"ok": true}\n', encoding="utf-8")

            rows = [
                # Valid PVP board mixing mapped + null champion_id units
                {
                    "uuid": "match-001",
                    "region": "kr",
                    "recorder_tier": "GRANDMASTER",
                    "stage_round": "4-2",
                    "stage": 4,
                    "round_type": "PVP",
                    "side": "self",
                    "recorder_level": 8,
                    "recorder_hp": 68,
                    "units": [
                        {"champion_id": "TFT19_Ahri", "metatft_name": "DA_Ahri19", "star": 2, "row": 3, "col": 0, "items": ["TFT_Item_BlueBuff"], "is_player_local_coords": True},
                        {"champion_id": "TFT19_Olaf", "metatft_name": "DA_Olaf19", "star": 2, "row": 0, "col": 3, "items": [], "is_player_local_coords": True},
                        {"champion_id": None, "metatft_name": "DA_Galio19", "star": 2, "row": 0, "col": 4, "items": [], "is_player_local_coords": True},
                        {"champion_id": None, "metatft_name": "DA_TrainingDummy", "star": 1, "row": 0, "col": 2, "items": [], "is_player_local_coords": True},
                    ],
                },
                # Non-PVP row MUST be skipped
                {
                    "uuid": "match-001",
                    "region": "kr",
                    "recorder_tier": "GRANDMASTER",
                    "stage_round": "4-7",
                    "stage": 4,
                    "round_type": "PVE",
                    "side": "self",
                    "units": [
                        {"champion_id": "TFT19_Ahri", "star": 2, "row": 3, "col": 0, "items": [], "is_player_local_coords": True},
                    ],
                },
            ]
            (root / "derived" / "boards.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            res = inspect_and_ingest_metatft_positions(root, champs_meta=champs)
            self.assertEqual(res["status"], "ingested")
            self.assertTrue(res["used"])
            self.assertEqual(res["file_count"], 1)
            self.assertEqual(res["raw_match_files"], 1)
            self.assertEqual(res["matches_count"], 1)
            self.assertEqual(res["record_count"], 1)
            self.assertEqual(res["non_pvp_skipped"], 1)
            self.assertEqual(res["total_units_seen"], 4)
            self.assertEqual(res["mapped_champion_units"], 2)
            self.assertEqual(res["unmapped_champion_units"], 2)
            # Null champion IDs must NEVER appear in emitted units
            emitted_cids = [u["champion_id"] for u in res["records"][0]["units"]]
            self.assertEqual(emitted_cids, ["TFT19_Ahri", "TFT19_Olaf"])
            self.assertIn("4-2", res["stage_cost_benchmarks"])
            self.assertAlmostEqual(res["stage_cost_benchmarks"]["4-2"]["mean_self_level"], 8.0)

    def test_deduplicates_derived_position_samples_and_raw_matches_with_rolldowns(self) -> None:
        champs = {
            c["id"]: c
            for c in json.loads((DATA_DIR / "champions.json").read_text(encoding="utf-8"))
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "metatft_positions"
            (root / "derived").mkdir(parents=True, exist_ok=True)
            (root / "raw").mkdir(parents=True, exist_ok=True)
            # Match m1 in derived/boards.jsonl (self @ 4-2)
            derived_row = {
                "uuid": "m1",
                "region": "kr",
                "recorder_tier": "MASTER",
                "stage_round": "4-2",
                "stage": 4,
                "round_type": "PVP",
                "side": "self",
                "recorder_level": 8,
                "recorder_hp": 70,
                "units": [
                    {"champion_id": "TFT19_Ahri", "star": 2, "row": 3, "col": 0, "items": [], "is_player_local_coords": True}
                ],
            }
            (root / "derived" / "boards.jsonl").write_text(json.dumps(derived_row) + "\n", encoding="utf-8")

            # position_samples.jsonl contains duplicate m1|4-2|self PLUS new m2|4-2|self
            ps_path = Path(tmp) / "position_samples.jsonl"
            ps_rows = [
                {
                    "is_external_metatft": True,
                    "game_id": "m1",
                    "side": "self",
                    "stage": 4,
                    "round_num": 2,
                    "stage_round": "4-2",
                    "round_type": "PVP",
                    "board_level": 8,
                    "units": [{"champion_id": "TFT19_Ahri", "star": 2, "row": 3, "col": 0, "items": []}],
                    "unmapped_unit_count": 0,
                    "meta": {"region": "kr", "recorder_tier": "MASTER"},
                },
                {
                    "is_external_metatft": True,
                    "game_id": "m2",
                    "side": "self",
                    "stage": 4,
                    "round_num": 2,
                    "stage_round": "4-2",
                    "round_type": "PVP",
                    "board_level": 7,
                    "units": [{"champion_id": "TFT19_Olaf", "star": 2, "row": 0, "col": 3, "items": []}],
                    "unmapped_unit_count": 1,
                    "meta": {"region": "kr", "recorder_tier": "GRANDMASTER"},
                },
            ]
            ps_path.write_text("\n".join(json.dumps(r) for r in ps_rows) + "\n", encoding="utf-8")

            # Raw match m3 (not in derived or position_samples) with 4-1 -> 4-2 gold drop (52g -> 14g roll-down!)
            raw_m3 = {
                "uuid": "m3",
                "server": "kr",
                "summoner_tier": "CHALLENGER",
                "stage_data": [
                    {
                        "match_info": {"round_type": {"stage": "4-1", "type": "PVP"}},
                        "me": {"gold": "52", "health": "80", "xp": {"level": 7}},
                        "board": {
                            "board_pieces": {
                                "cell_1": {"name": "DA_Ahri19", "level": 2},
                                "cell_25": {"name": "DA_Galio19", "level": 2},
                            },
                            "opponent_board_pieces": {
                                "cell_25": {"name": "DA_Olaf19", "level": 2},
                            },
                        },
                    },
                    {
                        "match_info": {"round_type": {"stage": "4-2", "type": "PVP"}},
                        "me": {"gold": "14", "health": "72", "xp": {"level": 8}},
                        "board": {
                            "board_pieces": {
                                "cell_1": {"name": "DA_Ahri19", "level": 2},
                                "cell_25": {"name": "DA_Neeko19", "level": 2},
                            },
                        },
                    },
                ],
            }
            (root / "raw" / "m3.json").write_text(json.dumps(raw_m3), encoding="utf-8")

            res = inspect_and_ingest_metatft_positions(
                root,
                champs_meta=champs,
                position_samples_path=ps_path,
                include_raw_matches=True,
            )
            self.assertEqual(res["status"], "ingested")
            self.assertEqual(res["matches_count"], 3)
            self.assertEqual(res["boards_from_derived"], 1)
            self.assertEqual(res["boards_from_position_samples"], 1)
            self.assertEqual(res["boards_from_raw_incremental"], 3)  # m3: 4-1 self, 4-1 opp, 4-2 self
            self.assertEqual(res["duplicate_boards_skipped"], 1)  # m1|4-2|self skipped once!
            self.assertEqual(res["record_count"], 5)
            # Verify raw roll-down detected on 4-2 (52g -> 14g = 38g drop across lvl 7->8)
            self.assertEqual(res["rolldown_counts"].get("4-2"), 1)
            self.assertIn("4-2", res["rolldown_benchmark"]["by_round"])
            # Unmapped DA_Galio19 in m3 + 1 unmapped in m2 tracked honestly
            self.assertEqual(res["unmapped_champion_units"], 2)


class TestLadderHonestyAndPositionPriors(unittest.TestCase):
    def test_detects_local_simulated_50_npc_ladder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dd = Path(tmp) / "deploy_test"
            dd.mkdir(parents=True, exist_ok=True)
            ladder = {
                "agent_name": "AutoTFT_DualBrain",
                "leaderboard_top15": [
                    {"rank": 1, "player_id": "Challenger_NPC_01", "lp": 1825.0, "is_agent": False},
                    {"rank": 2, "player_id": "Challenger_NPC_02", "lp": 1770.0, "is_agent": False},
                ],
            }
            (dd / "ranked_ladder_report.json").write_text(json.dumps(ladder), encoding="utf-8")
            audit = audit_ranked_ladder_provenance([Path(tmp)])
            self.assertEqual(audit["ladder_type"], "local_simulated_50_npc")
            self.assertFalse(audit["is_real_server_ladder"])
            self.assertTrue(audit["local_npc_ladder_detected"])
            self.assertGreaterEqual(audit["npc_prefix_matches"], 2)

    def test_integrates_pos_ingest_schema_position_priors_by_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pos_dir = Path(tmp) / "positions"
            pos_dir.mkdir(parents=True, exist_ok=True)
            priors = {
                "schema_version": 1,
                "datapack_patch": "19.1b",
                "g5_calibrated_config_sha256": "70639a63test",
                "total_samples": 1500,
                "metatft_positions_status": "ingested",
                "metatft_records": 568,
                "overall": {
                    "samples": 1500,
                    "frontline_row_rate": 0.58,
                    "backline_corner_carry_rate": 0.87,
                    "solo_frontline_rate": 0.09,
                    "clump_index": 0.52,
                    "left_vs_right_bias": -0.05,
                },
                "by_stage": {
                    "4": {
                        "samples": 450,
                        "frontline_row_rate": 0.56,
                        "backline_corner_carry_rate": 0.91,
                        "solo_frontline_rate": 0.06,
                        "clump_index": 0.50,
                        "left_vs_right_bias": -0.04,
                    }
                },
                "by_role": {"Tank": {"top_tiles": [3, 2, 4]}, "Marksman": {"top_tiles": [21, 27]}},
                "carry_priors": {"TFT19_Ahri": {"preferred_tile": 21}},
                "tank_priors": {"TFT19_Garen": {"preferred_tile": 3}},
                "trait_priors": {"KDA": {"corner_rate": 0.92}},
                "by_provenance": {"local_gui_bridge": {"samples": 932}, "external_metatft": {"samples": 568}},
                "g5_alignment_summary": {"aligned": True},
            }
            priors_path = pos_dir / "position_priors_by_stage.json"
            priors_path.write_text(json.dumps(priors), encoding="utf-8")

            loaded = load_position_priors_for_calibration(priors_path)
            self.assertTrue(loaded["used"])
            self.assertEqual(loaded["samples"], 1500)
            self.assertEqual(loaded["metatft_records_reported"], 568)
            self.assertIn("Tank", loaded["role_tile_priors"]["by_role"])
            self.assertIn("TFT19_Garen", loaded["role_tile_priors"]["tank_summary_keys"])

            pool = calibrate_opponent_pool_from_trajectories(
                M3_DIR,
                data_dir=DATA_DIR,
                pool_version="test_with_priors",
                max_games=4,
                position_priors_path=priors_path,
            )
            self.assertTrue(pool.positioning_habits.position_priors_integrated)
            self.assertTrue(pool.provenance["position_priors"]["used"])
            self.assertEqual(pool.provenance["position_priors"]["samples"], 1500)


class TestLiveRealTrainCalibrationAndVecMacroEnvAudit(unittest.TestCase):
    def test_discovers_all_m3_and_m5_deploy_sources_and_calibrates_5_archetypes(self) -> None:
        trajs, corpora, scouts = discover_trajectory_files([M3_DIR, M5_DIR], recursive_deploy_scan=True)
        # 50 M3 + fresh M5 deploy_* (>=28 games across deploy_a1 + deploy_a2)
        self.assertGreaterEqual(len(trajs), 178)
        self.assertGreaterEqual(len(corpora), 6)
        self.assertGreaterEqual(len(scouts), 5)

        pos_priors = M5_DIR / "real_train" / "positions" / "position_priors_by_stage.json"
        pool = calibrate_opponent_pool_from_trajectories(
            [M3_DIR, M5_DIR],
            data_dir=DATA_DIR,
            pool_version="test_full_real_train",
            num_clusters=5,
            position_priors_path=pos_priors if pos_priors.is_file() else None,
            metatft_positions_dir=METATFT_DIR,
            m4_artifacts_dir=M4_DIR,
            m3_g5_report_dir=M3_DIR / "g5_report",
        )
        self.assertGreaterEqual(pool.games_analyzed, 178)
        self.assertGreaterEqual(pool.provenance["local_sample_counts"]["combat_truth_combats_analyzed"], 3000)
        self.assertEqual(pool.provenance["ladder_type"], "local_simulated_50_npc")
        self.assertFalse(pool.provenance["is_real_server_ladder"])
        self.assertEqual(
            pool.provenance["g5_calibrated_config"]["sha256"],
            _sha256_file(DATA_DIR / "g5_calibrated_config.json"),
        )
        self.assertIn("4-2", pool.stage_cost_transition_schedule)

        # Verify all 5 Rust styles represented + seat 7 ExploiterRush + high-tier non-reroll focus
        rust_mix = pool.to_rust_opponent_mix()
        self.assertEqual(len(rust_mix), 7)
        self.assertEqual(rust_mix[-1]["style"], "ExploiterRush")
        styles_present = {p["style"] for p in rust_mix}
        self.assertEqual(styles_present, set(VALID_RUST_OPPONENT_STYLES))

        # Non-reroll seats must NOT focus low-cost trap traits (Hyperpop / Disco / Frontman)
        for p in rust_mix:
            if p["style"] != "Reroll":
                self.assertNotIn(p["board_focus"], {"Hyperpop", "Disco", "Frontman"})

        # Round-trip save/load SHA-256 integrity
        with tempfile.TemporaryDirectory() as tmp:
            saved = pool.save(Path(tmp) / "pool.json")
            reloaded = RealityCalibratedOpponentPool.load(saved)
            self.assertEqual(reloaded.pool_sha256, pool.pool_sha256)
            self.assertEqual(reloaded.to_rust_opponent_mix(), rust_mix)
            self.assertEqual(reloaded.provenance["ladder_type"], "local_simulated_50_npc")

    def test_calibrated_mix_improves_stage_4_2_over_legacy_demo_and_audits_realism(self) -> None:
        pool_path = REAL_TRAIN_POOLS_DIR / "reality_calibrated_pool.json"
        mix_path = REAL_TRAIN_POOLS_DIR / "reality_calibrated_rust_mix.json"
        diag_path = REAL_TRAIN_POOLS_DIR / "calibration_diagnostics.json"

        self.assertTrue(pool_path.is_file(), f"Missing materialized {pool_path}")
        self.assertTrue(mix_path.is_file(), f"Missing materialized {mix_path}")
        self.assertTrue(diag_path.is_file(), f"Missing materialized {diag_path}")

        reloaded = RealityCalibratedOpponentPool.load(pool_path)
        mix = json.loads(mix_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded.to_rust_opponent_mix(), mix)

        legacy_mix = [dict(row) for row in LEGACY_M5_DEMO_RUST_MIX]
        # Run live VecMacroEnv diagnostic on 8 envs for fast deterministic verification
        audit = audit_opponent_mix_on_vec_macro_env(
            data_dir=DATA_DIR,
            calibrated_mix=mix,
            old_mix=legacy_mix,
            num_envs=8,
            base_seed=42000,
        )
        s42_cal = audit["comparisons"]["calibrated_real_train_mix"]["by_round"]["4-2"]
        d42 = audit["delta_calibrated_vs_old_pool"]["4-2"]
        # Either post-heuristic.rs fix meets absolute Stage 4-2 realism targets OR pre-fix shows >=5pp 1-cost drop
        meets_post_fix_realism = (
            s42_cal["cost_1_rate"] <= 0.25
            and s42_cal["cost_4_5_rate"] >= 0.15
            and s42_cal["mean_level"] >= 7.0
            and s42_cal["duplicate_champ_board_rate"] <= 0.20
        )
        if not meets_post_fix_realism:
            self.assertLess(d42["cost_1_rate_delta"], -0.05, f"Expected >=5pp drop in 4-2 1-cost rate, got {d42}")
            self.assertGreater(d42["mean_unit_cost_delta"], 0.05, f"Expected higher 4-2 avg cost, got {d42}")
            self.assertGreater(d42["mean_level_delta"], 0.15, f"Expected higher 4-2 level, got {d42}")

        # Verify materialized diagnostics JSON has exact required anti-demo & realism sections
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        self.assertEqual(diag["pool_version"], "real_train_pool_v2")
        self.assertGreaterEqual(diag["num_envs"], 50)
        self.assertIn("rust_heuristic_ceiling_audit", diag)
        self.assertFalse(diag["rust_heuristic_ceiling_audit"]["ceiling_detected"])
        self.assertIn("provenance_summary", diag)
        self.assertEqual(diag["provenance_summary"]["ladder_type"], "local_simulated_50_npc")
        self.assertFalse(diag["provenance_summary"]["is_real_server_ladder"])
        self.assertTrue(diag["provenance_summary"]["position_priors_used"])
        self.assertGreaterEqual(diag["provenance_summary"]["metatft_matches_count"], 2300)
        self.assertGreaterEqual(diag["provenance_summary"]["metatft_positions_count"], 90000)
        self.assertGreaterEqual(diag["provenance_summary"]["games_analyzed"], 178)
        self.assertIn("metatft_real_rolldown_benchmark", diag)
        self.assertIn("4-2", diag["metatft_real_rolldown_benchmark"].get("by_round", {}))


if __name__ == "__main__":
    unittest.main()
