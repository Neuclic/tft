"""Unit and live integration tests for `autotft_flywheel.position_ingest`.

Covers:
  (a) Missing `metatft_positions` directory -> honest reporting (`missing`, `metatft_records == 0`).
  (b) Empty `metatft_positions` directory (including ignored `state/`, `logs/`, `index.jsonl`,
      `export_summary.json`) -> honest reporting (`empty_directory`, `metatft_records == 0`).
  (c) Incremental watermark ingestion on a temp fixture:
      - Cold build -> idempotent second run (`noop_up_to_date`, `files_ingested == 0`, same hashes)
      - Incremental third run when MetaTFT derived/raw/ndjson files arrive (transparent filtering of
        `champion_id == null` unmapped units + Overwolf `cell_1..28` coord conversion + dedup)
      - Incremental fourth run with additional raw match + duplicate UUID coverage check
  (d) Live ingestion over real `m3_artifacts` + `m5_artifacts/deploy_*` (+ read-only `metatft_positions`),
      plus `opponent_calibration.load_position_priors_for_calibration` & `query_tile_prior` integration.
  (e) Zero leakage / provenance integrity, coordinate bounds, GUI intra-board shuffle stripping,
      malformed/empty filtering, and strict `data/s19_19.1b` immutability.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from autotft_flywheel.opponent_calibration import load_position_priors_for_calibration
from autotft_flywheel.position_ingest import (
    PROVENANCE_M3_COMBAT_TRUTH,
    PROVENANCE_M3_TRAJECTORY,
    PROVENANCE_M5_AUTO_SCOUT,
    PROVENANCE_M5_COMBAT_TRUTH,
    PROVENANCE_M5_TRAJECTORY,
    PROVENANCE_METATFT,
    cell_to_local_rc,
    load_position_priors,
    main as position_ingest_main,
    normalize_unit_coords,
    query_tile_prior,
    run_position_ingest,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_minimal_local_fixture(base: Path) -> tuple[Path, Path]:
    """Creates a compact deterministic M3 + M5 deploy fixture under `base`."""
    m3_dir = base / "m3_artifacts"
    (m3_dir / "combat_truth").mkdir(parents=True, exist_ok=True)
    (m3_dir / "trajectories").mkdir(parents=True, exist_ok=True)

    combat_rec = {
        "combat_id": "combat_0001",
        "game_id": 0,
        "stage_round": "2-1",
        "stage": 2,
        "seed": 12345,
        "matchup": {
            "stage": 2,
            "blue": {
                "player_name": "Seat0 (Blue)",
                "units": [
                    {
                        "champion_id": "TFT19_Sett",
                        "star": 2,
                        "row": 0,
                        "col": 3,
                        "items": ["TFT_Item_WarmogsArmor"],
                        "is_player_local_coords": True,
                    },
                    {
                        "champion_id": "TFT19_Ashe",
                        "star": 1,
                        "row": 3,
                        "col": 0,
                        "items": ["TFT_Item_GuinsoosRageblade"],
                        "is_player_local_coords": True,
                    },
                ],
            },
            "red": {
                "player_name": "Seat3 (Red)",
                "units": [
                    {
                        "champion_id": "TFT19_Kennen",
                        "star": 2,
                        "row": 0,
                        "col": 2,
                        "items": [],
                        "is_player_local_coords": True,
                    },
                    {
                        "champion_id": "TFT19_Ezreal",
                        "star": 1,
                        "row": 3,
                        "col": 6,
                        "items": ["TFT_Item_InfinityEdge"],
                        "is_player_local_coords": True,
                    },
                ],
            },
        },
        "observed": {
            "winner": "Blue",
            "duration_sec": 12.5,
            "blue_remaining_hp": 1200.0,
            "red_remaining_hp": 0.0,
        },
    }
    (m3_dir / "combat_truth_corpus.json").write_text(
        json.dumps({"schema_version": 1, "patch": "19.1b", "combats": [combat_rec]}),
        encoding="utf-8",
    )
    # Duplicate standalone combat file (already covered by corpus)
    (m3_dir / "combat_truth" / "combat_0001.json").write_text(
        json.dumps(combat_rec), encoding="utf-8"
    )

    # M3 trajectory with:
    # - 1-2 PVE round (unique to trajectory)
    # - 2-1 PVP round with GUI intra-board shuffle noise + final EndPrepPhase matching combat_0001 blue
    # - Malformed line + empty board round
    traj_lines = [
        json.dumps(
            {
                "record_type": "prep_step",
                "game_id": 0,
                "step_idx": 1,
                "stage_round": "1-2",
                "observation": {
                    "stage_round": "1-2",
                    "stage": 1,
                    "round_num": 2,
                    "level": 2,
                    "board": [{"cid": "TFT19_Sett", "star": 1, "row": 4, "col": 3, "items": []}],
                },
                "execution": {"action": {"action_type": "EndPrepPhase"}},
            }
        ),
        # Intra-board shuffle noise in 2-1
        json.dumps(
            {
                "record_type": "prep_step",
                "game_id": 0,
                "step_idx": 2,
                "stage_round": "2-1",
                "observation": {
                    "stage_round": "2-1",
                    "stage": 2,
                    "round_num": 1,
                    "level": 4,
                    "board": [
                        {"cid": "TFT19_Sett", "star": 2, "row": 4, "col": 2, "items": ["TFT_Item_WarmogsArmor"]},
                        {"cid": "TFT19_Ashe", "star": 1, "row": 7, "col": 1, "items": ["TFT_Item_GuinsoosRageblade"]},
                    ],
                },
                "execution": {
                    "action": {
                        "action_type": "MoveOrSwapUnit",
                        "src_kind": "board",
                        "src_idx": 30,
                        "dst_kind": "board",
                        "dst_idx": 31,
                    }
                },
            }
        ),
        # Final EndPrepPhase in 2-1 (matches combat_0001 blue Seat0 -> deduped cleanly!)
        json.dumps(
            {
                "record_type": "prep_step",
                "game_id": 0,
                "step_idx": 3,
                "stage_round": "2-1",
                "observation": {
                    "stage_round": "2-1",
                    "stage": 2,
                    "round_num": 1,
                    "level": 4,
                    "board": [
                        {"cid": "TFT19_Sett", "star": 2, "row": 4, "col": 3, "items": ["TFT_Item_WarmogsArmor"]},
                        {"cid": "TFT19_Ashe", "star": 1, "row": 7, "col": 0, "items": ["TFT_Item_GuinsoosRageblade"]},
                    ],
                },
                "execution": {"action": {"action_type": "EndPrepPhase"}},
            }
        ),
        # Empty board in 1-3 -> dropped cleanly
        json.dumps(
            {
                "record_type": "prep_step",
                "game_id": 0,
                "step_idx": 4,
                "stage_round": "1-3",
                "observation": {"stage_round": "1-3", "stage": 1, "round_num": 3, "level": 2, "board": []},
                "execution": {"action": {"action_type": "EndPrepPhase"}},
            }
        ),
        "{not valid json",
    ]
    (m3_dir / "trajectories" / "game_0000.jsonl").write_text("\n".join(traj_lines) + "\n", encoding="utf-8")

    # M5 deploy_a1 fixture with auto_scout_snapshots (Blue-global rows 4..7) + combat_truth
    m5_dir = base / "m5_artifacts"
    dep_dir = m5_dir / "deploy_a1"
    dep_dir.mkdir(parents=True, exist_ok=True)
    scout_rec = {
        "record_type": "auto_scout_snapshot",
        "game_id": 0,
        "stage_round": "4-2",
        "stage": 4,
        "round_num": 2,
        "opponents": [
            {
                "seat_idx": 1,
                "alive": True,
                "level": 8,
                "units": [
                    {"champion_id": "TFT19_Braum", "star": 2, "row": 4, "col": 3, "items": ["TFT_Item_WarmogsArmor"]},
                    {"champion_id": "TFT19_Ahri", "star": 2, "row": 7, "col": 6, "items": ["TFT_Item_BlueBuff"]},
                    {"champion_id": "TFT19_Taric", "star": 2, "row": 4, "col": 2, "items": []},
                ],
            },
            {
                "seat_idx": 2,
                "alive": False,  # dead opponent -> dropped
                "level": 5,
                "units": [{"champion_id": "TFT19_Kennen", "star": 1, "row": 4, "col": 1, "items": []}],
            },
        ],
    }
    (dep_dir / "auto_scout_snapshots.jsonl").write_text(json.dumps(scout_rec) + "\n", encoding="utf-8")
    return m3_dir, m5_dir


class TestPositionIngest(unittest.TestCase):
    def test_coordinate_normalization_all_formats(self) -> None:
        # Overwolf cell_1..7 -> row 3 (backline), cell_22..28 -> row 0 (frontline)
        self.assertEqual(cell_to_local_rc("cell_1"), (3, 0))
        self.assertEqual(cell_to_local_rc("cell_7"), (3, 6))
        self.assertEqual(cell_to_local_rc("cell_22"), (0, 0))
        self.assertEqual(cell_to_local_rc("cell_25"), (0, 3))
        self.assertEqual(cell_to_local_rc("cell_28"), (0, 6))
        self.assertIsNone(cell_to_local_rc("cell_29"))

        # Blue-global rows 4..7 -> local 0..3
        self.assertEqual(normalize_unit_coords({"row": 4, "col": 3}, is_blue_global_coords=True), (0, 3, 3))
        self.assertEqual(normalize_unit_coords({"row": 7, "col": 6}, is_blue_global_coords=True), (3, 6, 27))
        # Player-local rows 0..3 preserved
        self.assertEqual(
            normalize_unit_coords({"row": 0, "col": 2, "is_player_local_coords": True}), (0, 2, 2)
        )
        # Flat tile_id (local 0..27 and Blue-global 28..55)
        self.assertEqual(normalize_unit_coords({"tile_id": 21}), (3, 0, 21))
        self.assertEqual(normalize_unit_coords({"tile_id": 55}), (3, 6, 27))
        self.assertIsNone(normalize_unit_coords({"row": 9, "col": 0}))

    def test_missing_metatft_directory_honest_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m3_dir, m5_dir = _write_minimal_local_fixture(root)
            out_dir = root / "out_positions"
            missing_mt = root / "does_not_exist_metatft"

            manifest = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=missing_mt,
            )

            self.assertEqual(manifest["metatft_positions_status"], "missing")
            self.assertEqual(manifest["metatft_records"], 0)
            self.assertEqual(manifest["metatft_positions_count"], 0)
            self.assertEqual(manifest["metatft_data_files_discovered"], 0)
            self.assertEqual(manifest["source_counts"][PROVENANCE_METATFT], 0)
            # Local fixture should have: 2 combat_truth (blue+red) + 1 traj (1-2 PVE; 2-1 deduped into blue) + 1 auto_scout
            self.assertEqual(manifest["source_counts"][PROVENANCE_M3_COMBAT_TRUTH], 2)
            self.assertEqual(manifest["source_counts"][PROVENANCE_M3_TRAJECTORY], 1)
            self.assertEqual(manifest["source_counts"][PROVENANCE_M5_AUTO_SCOUT], 1)
            self.assertEqual(manifest["total_samples"], 4)
            # Filtering & dedup transparency
            self.assertEqual(manifest["deduplication_summary"]["combat_files_covered_by_corpus"], 1)
            self.assertEqual(manifest["deduplication_summary"]["cross_source_duplicates_merged"], 1)
            self.assertEqual(manifest["filtering_summary"]["trajectory_intra_board_shuffles_stripped"], 1)
            self.assertEqual(manifest["filtering_summary"]["dead_opponents_dropped"], 1)
            self.assertEqual(manifest["filtering_summary"]["empty_boards_dropped"], 1)
            self.assertEqual(manifest["filtering_summary"]["malformed_records_dropped"], 1)

            # Verify zero fabricated external records in jsonl
            lines = (out_dir / "position_samples.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            for ln in lines:
                s = json.loads(ln)
                self.assertFalse(s["is_external_metatft"])
                self.assertNotEqual(s["source"], PROVENANCE_METATFT)

            priors = load_position_priors(out_dir)
            self.assertEqual(priors["metatft_positions_status"], "missing")
            self.assertEqual(priors["metatft_records"], 0)
            self.assertEqual(priors["by_provenance"]["external_metatft"]["overall"]["samples"], 0)
            self.assertEqual(
                priors["g5_calibrated_config_sha256"],
                _sha256_file(DATA_DIR / "g5_calibrated_config.json"),
            )

    def test_empty_metatft_directory_excludes_metadata_and_reports_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m3_dir, m5_dir = _write_minimal_local_fixture(root)
            out_dir = root / "out_positions"
            mt_dir = root / "metatft_positions"
            for sub in ("raw", "derived", "logs", "state"):
                (mt_dir / sub).mkdir(parents=True, exist_ok=True)
            # Add non-data sidecar metadata files that MUST NOT be counted as board data files
            (mt_dir / "index.jsonl").write_text('{"uuid":"abc"}\n', encoding="utf-8")
            (mt_dir / "derived" / "export_summary.json").write_text('{"matches":0}\n', encoding="utf-8")
            (mt_dir / "state" / "status.json").write_text('{"running":true}\n', encoding="utf-8")
            (mt_dir / "logs" / "collector.log").write_text("started\n", encoding="utf-8")
            (mt_dir / "README.md").write_text("# docs\n", encoding="utf-8")

            manifest = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=mt_dir,
            )

            self.assertEqual(manifest["metatft_positions_status"], "empty_directory")
            self.assertEqual(manifest["metatft_data_files_discovered"], 0)
            self.assertEqual(manifest["metatft_ignored_non_data_files"], 5)
            self.assertEqual(manifest["metatft_records"], 0)
            self.assertEqual(manifest["source_counts"][PROVENANCE_METATFT], 0)

    def test_incremental_watermark_idempotent_and_metatft_pickup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m3_dir, m5_dir = _write_minimal_local_fixture(root)
            out_dir = root / "out_positions"
            mt_dir = root / "metatft_positions"
            (mt_dir / "raw").mkdir(parents=True, exist_ok=True)
            (mt_dir / "derived").mkdir(parents=True, exist_ok=True)

            # --- Run 1: Initial build (empty metatft_positions) ---
            m1 = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=mt_dir,
            )
            self.assertEqual(m1["incremental_run"]["mode"], "full_build")
            self.assertEqual(m1["metatft_positions_status"], "empty_directory")
            self.assertEqual(m1["metatft_records"], 0)
            self.assertEqual(m1["total_samples"], 4)

            samples_sha_1 = _sha256_file(out_dir / "position_samples.jsonl")
            priors_sha_1 = _sha256_file(out_dir / "position_priors_by_stage.json")

            # --- Run 2: Idempotent re-run with NO changes ---
            m2 = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=mt_dir,
            )
            self.assertEqual(m2["incremental_run"]["mode"], "noop_up_to_date")
            self.assertEqual(m2["incremental_run"]["files_ingested"], 0)
            self.assertGreater(m2["incremental_run"]["files_reused"], 0)
            self.assertEqual(_sha256_file(out_dir / "position_samples.jsonl"), samples_sha_1)
            self.assertEqual(_sha256_file(out_dir / "position_priors_by_stage.json"), priors_sha_1)

            # --- Run 3: New files drop into metatft_positions (derived/boards.jsonl + raw/*.json + generic.ndjson) ---
            # 1) derived/boards.jsonl with mapped S19 units + unmapped `champion_id: null` (`DA_Galio19`)
            boards_rows = [
                {
                    "uuid": "match-uuid-1",
                    "region": "kr",
                    "recorder_tier": "CHALLENGER",
                    "stage_round": "4-2",
                    "stage": 4,
                    "round_type": "PVP",
                    "recorder_round_outcome": "victory",
                    "recorder_level": 8,
                    "side": "self",
                    "units": [
                        {
                            "champion_id": "TFT19_Braum",
                            "metatft_name": "DA_Braum19",
                            "star": 2,
                            "row": 0,
                            "col": 3,
                            "items": ["TFT_Item_WarmogsArmor"],
                            "metatft_items": ["DA_WarmogsArmor"],
                            "is_player_local_coords": True,
                        },
                        {
                            "champion_id": None,
                            "metatft_name": "DA_Galio19",
                            "star": 2,
                            "row": 0,
                            "col": 4,
                            "items": [None],
                            "metatft_items": ["DA_SpiritVisage"],
                            "is_player_local_coords": True,
                        },
                        {
                            "champion_id": "TFT19_Ahri",
                            "metatft_name": "DA_Ahri19",
                            "star": 2,
                            "row": 3,
                            "col": 0,
                            "items": ["TFT_Item_BlueBuff"],
                            "metatft_items": ["DA_BlueBuff"],
                            "is_player_local_coords": True,
                        },
                    ],
                },
                # Board with ONLY unmapped units -> dropped & counted in boards_empty_after_unmapped_filter
                {
                    "uuid": "match-uuid-1",
                    "region": "kr",
                    "stage_round": "4-2",
                    "stage": 4,
                    "round_type": "PVP",
                    "side": "opponent",
                    "units": [
                        {
                            "champion_id": None,
                            "metatft_name": "DA_TrainingDummy",
                            "star": 1,
                            "row": 0,
                            "col": 2,
                            "items": [],
                            "is_player_local_coords": True,
                        }
                    ],
                },
            ]
            (mt_dir / "derived" / "boards.jsonl").write_text(
                "\n".join(json.dumps(r) for r in boards_rows) + "\n", encoding="utf-8"
            )

            # 2) Raw match file for match-uuid-1 (already covered by derived/boards.jsonl -> skipped!)
            raw_covered = {
                "uuid": "match-uuid-1",
                "server": "kr",
                "summoner_name": "ProKR",
                "stage_data": json.dumps(
                    [
                        {
                            "match_info": {"round_type": {"stage": "4-2", "type": "PVP"}},
                            "board": {
                                "board_pieces": {
                                    "cell_25": {"name": "DA_Braum19", "level": "2"},
                                    "cell_1": {"name": "DA_Ahri19", "level": "2"},
                                }
                            },
                        }
                    ]
                ),
            }
            (mt_dir / "raw" / "match-uuid-1.json").write_text(json.dumps(raw_covered), encoding="utf-8")

            # 3) Brand-new raw match file NOT yet exported to derived/boards.jsonl -> parsed directly!
            raw_new = {
                "uuid": "match-uuid-2",
                "server": "kr",
                "summoner_name": "ProKR2",
                "summoner_tier": "GRANDMASTER",
                "stage_data": json.dumps(
                    [
                        {
                            "match_info": {
                                "round_type": {"stage": "4-2", "type": "PVP"},
                                "round_outcome": {"ProKR2": {"outcome": "defeat"}},
                            },
                            "me": {"health": "64", "xp": {"level": 8}},
                            "board": {
                                "board_pieces": {
                                    "cell_22": {"name": "DA_Olaf19", "level": "2", "item_1": "DA_Bloodthirster"},
                                    "cell_7": {"name": "DA_Varus19", "level": "2", "item_1": "DA_LastWhisper"},
                                    "cell_24": {"name": "DA_Leona19", "level": "2"},  # unmapped
                                },
                                "opponent_board_pieces": {
                                    "cell_25": {"name": "DA_Swain19", "level": "2"},
                                    "cell_1": {"name": "DA_Zoe19", "level": "2"},
                                },
                            },
                        }
                    ]
                ),
            }
            (mt_dir / "raw" / "match-uuid-2.json").write_text(json.dumps(raw_new), encoding="utf-8")

            # 4) Generic NDJSON drop in root of metatft_positions
            ndjson_row = {
                "match_id": "generic-ext-1",
                "stage_round": "5-1",
                "side": "opponent",
                "units": [
                    {"champion_id": "TFT19_Mordekaiser", "star": 2, "row": 0, "col": 3, "items": []},
                    {"champion_id": "TFT19_Jinx", "star": 2, "row": 3, "col": 6, "items": ["TFT_Item_InfinityEdge"]},
                ],
            }
            (mt_dir / "custom_positions.ndjson").write_text(json.dumps(ndjson_row) + "\n", encoding="utf-8")

            m3 = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=mt_dir,
            )

            self.assertEqual(m3["incremental_run"]["mode"], "incremental_update")
            # Existing 4 local files were reused without re-parsing; 3 new metatft data files parsed (1 raw covered)
            self.assertEqual(m3["incremental_run"]["files_reused"], 4)
            self.assertEqual(m3["incremental_run"]["files_ingested"], 3)
            self.assertEqual(m3["deduplication_summary"]["metatft_raw_covered_by_derived"], 1)
            self.assertEqual(m3["deduplication_summary"]["cross_source_duplicates_merged"], 1)
            self.assertEqual(m3["deduplication_summary"]["total_duplicates_removed"], 1)
            self.assertEqual(m3["metatft_positions_status"], "ingested")
            # 1 from boards.jsonl (other board had only TrainingDummy) + 2 from raw match-uuid-2 + 1 from ndjson = 4
            self.assertEqual(m3["metatft_records"], 4)
            self.assertEqual(m3["source_counts"][PROVENANCE_METATFT], 4)
            self.assertEqual(m3["total_samples"], 8)
            # Transparent unmapped tracking: DA_Galio19 (1) + DA_TrainingDummy (1) + DA_Leona19 (1) = 3
            self.assertEqual(m3["metatft_unmapped_units"], 3)
            self.assertEqual(m3["metatft_mapped_units"], 8)
            self.assertEqual(m3["filtering_summary"]["boards_empty_after_unmapped_filter"], 1)
            self.assertIn("DA_Galio19", m3["metatft_unmapped_champion_counts"])
            self.assertIn("DA_Leona19", m3["metatft_unmapped_champion_counts"])

            # Verify Overwolf cell coordinates mapped accurately in match-uuid-2
            samples = [
                json.loads(ln)
                for ln in (out_dir / "position_samples.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            mt_self_2 = [s for s in samples if s["game_id"] == "match-uuid-2" and s["side"] == "self"][0]
            self.assertTrue(mt_self_2["is_external_metatft"])
            by_cid = {u["champion_id"]: u for u in mt_self_2["units"]}
            self.assertEqual((by_cid["TFT19_Olaf"]["row"], by_cid["TFT19_Olaf"]["col"]), (0, 0))  # cell_22
            self.assertEqual((by_cid["TFT19_Varus"]["row"], by_cid["TFT19_Varus"]["col"]), (3, 6))  # cell_7
            self.assertEqual(mt_self_2["combat_outcome"]["won"], False)
            self.assertEqual(mt_self_2["unmapped_unit_count"], 1)

            # Verify opponent_calibration schema compatibility
            opp_loaded = load_position_priors_for_calibration(out_dir / "position_priors_by_stage.json")
            self.assertTrue(opp_loaded["used"])
            self.assertEqual(opp_loaded["samples"], 8)
            self.assertEqual(opp_loaded["metatft_records_reported"], 4)
            self.assertIn("4", opp_loaded["by_stage"])

            # Verify query_tile_prior helper
            priors = load_position_priors(out_dir)
            vec = query_tile_prior(priors, stage=4, role="Tank")
            self.assertEqual(len(vec), 28)
            self.assertAlmostEqual(sum(vec), 1.0, places=3)

            # --- Run 4: Second idempotent check after incremental drop ---
            m4 = run_position_ingest(
                repo_root=root,
                out_dir=out_dir,
                data_dir=DATA_DIR,
                m3_artifacts_dir=m3_dir,
                m5_artifacts_dir=m5_dir,
                metatft_positions_dir=mt_dir,
            )
            self.assertEqual(m4["incremental_run"]["mode"], "noop_up_to_date")
            self.assertEqual(m4["incremental_run"]["files_ingested"], 0)

    def test_live_ingestion_m3_m5_provenance_integrity_and_s19_immutability(self) -> None:
        """Runs live CLI ingestion over real M3 + M5 deploy_* into a temp dir (isolated empty MetaTFT)."""
        s19_files = [
            DATA_DIR / "champions.json",
            DATA_DIR / "items.json",
            DATA_DIR / "traits_and_augments.json",
            DATA_DIR / "manifest.json",
            DATA_DIR / "g5_calibrated_config.json",
        ]
        hashes_before = {p.name: _sha256_file(p) for p in s19_files}
        valid_cids = {c["id"] for c in json.loads((DATA_DIR / "champions.json").read_text(encoding="utf-8"))}

        expected_m5_combats = 0
        m5_root = REPO_ROOT / "data" / "m5_artifacts"
        m5_deploy_dirs = [p for p in sorted(m5_root.glob("deploy_*")) if p.is_dir()]
        runs_root = m5_root / "real_train" / "runs"
        if runs_root.is_dir():
            for run_dir in sorted(runs_root.iterdir()):
                if run_dir.is_dir():
                    m5_deploy_dirs.extend(p for p in sorted(run_dir.glob("deploy_*")) if p.is_dir())
        for dep in m5_deploy_dirs:
            cc = dep / "combat_truth_corpus.json"
            if cc.is_file():
                expected_m5_combats += len(json.loads(cc.read_text(encoding="utf-8")).get("combats", []))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live_positions"
            empty_mt = Path(tmp) / "empty_metatft"
            empty_mt.mkdir(parents=True, exist_ok=True)
            rc = position_ingest_main(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--out-dir",
                    str(out_dir),
                    "--metatft-dir",
                    str(empty_mt),
                ]
            )
            self.assertEqual(rc, 0)

            manifest = json.loads((out_dir / "ingest_manifest.json").read_text(encoding="utf-8"))
            priors = load_position_priors(out_dir)
            state = json.loads((out_dir / "ingest_state.json").read_text(encoding="utf-8"))

            # Required local sources must be populated from real M3 + M5 artifacts
            self.assertGreaterEqual(manifest["source_counts"][PROVENANCE_M3_COMBAT_TRUTH], 1800)
            self.assertEqual(manifest["source_counts"][PROVENANCE_M5_COMBAT_TRUTH], expected_m5_combats * 2)
            self.assertGreater(manifest["source_counts"][PROVENANCE_M5_AUTO_SCOUT], 0)
            self.assertEqual(manifest["metatft_positions_status"], "empty_directory")
            self.assertEqual(manifest["metatft_records"], 0)
            self.assertGreater(manifest["filtering_summary"]["trajectory_intra_board_shuffles_stripped"], 0)
            self.assertEqual(
                manifest["g5_calibrated_config_sha256"],
                hashes_before["g5_calibrated_config.json"],
            )
            self.assertEqual(sum(manifest["source_counts"].values()), manifest["total_samples"])
            self.assertGreater(len(state["files"]), 100)

            # Provenance & zero-leakage integrity check on EVERY sample in position_samples.jsonl
            lines = (out_dir / "position_samples.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), manifest["total_samples"])
            seen_ids: set[str] = set()
            for ln in lines:
                s = json.loads(ln)
                self.assertNotIn(s["sample_id"], seen_ids)
                seen_ids.add(s["sample_id"])
                self.assertFalse(s["is_external_metatft"])
                self.assertIn(
                    s["source"],
                    (
                        PROVENANCE_M3_COMBAT_TRUTH,
                        PROVENANCE_M3_TRAJECTORY,
                        PROVENANCE_M5_AUTO_SCOUT,
                        PROVENANCE_M5_COMBAT_TRUTH,
                        PROVENANCE_M5_TRAJECTORY,
                    ),
                )
                self.assertGreater(len(s["units"]), 0)
                for u in s["units"]:
                    self.assertIn(u["champion_id"], valid_cids)
                    self.assertTrue(0 <= u["row"] <= 3)
                    self.assertTrue(0 <= u["col"] <= 6)
                    self.assertEqual(u["tile_id"], u["row"] * 7 + u["col"])

            self.assertEqual(priors["metatft_records"], 0)
            self.assertEqual(
                manifest["metatft_mapped_units"],
                priors["by_provenance"]["external_metatft"]["overall"]["units_analyzed"],
            )

            # Verify priors load cleanly in opponent_calibration
            cal = load_position_priors_for_calibration(out_dir)
            self.assertTrue(cal["used"])
            self.assertEqual(cal["samples"], manifest["total_samples"])
            for stage_key in ("2", "3", "4", "5"):
                self.assertIn(stage_key, cal["by_stage"])
                self.assertGreater(cal["by_stage"][stage_key]["samples"], 0)

            # Verify S19 datapack untouched
            hashes_after = {p.name: _sha256_file(p) for p in s19_files}
            self.assertEqual(hashes_before, hashes_after)

    def test_materialized_real_train_positions_integrity(self) -> None:
        """Validates materialized `real_train/positions/` artifacts (including live MetaTFT stream)."""
        pos_dir = REPO_ROOT / "data" / "m5_artifacts" / "real_train" / "positions"
        manifest_path = pos_dir / "ingest_manifest.json"
        if not manifest_path.is_file():
            self.skipTest("real_train/positions not materialized yet")

        valid_cids = {c["id"] for c in json.loads((DATA_DIR / "champions.json").read_text(encoding="utf-8"))}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        priors = load_position_priors(pos_dir)
        cal = load_position_priors_for_calibration(pos_dir)

        self.assertTrue(cal["used"])
        self.assertEqual(cal["samples"], manifest["total_samples"])
        self.assertEqual(sum(manifest["source_counts"].values()), manifest["total_samples"])
        self.assertEqual(
            manifest["g5_calibrated_config_sha256"],
            _sha256_file(DATA_DIR / "g5_calibrated_config.json"),
        )
        self.assertEqual(
            manifest["metatft_mapped_units"],
            priors["by_provenance"]["external_metatft"]["overall"]["units_analyzed"],
        )

        # Exhaustive scan of materialized position_samples.jsonl
        mt_seen = 0
        line_count = 0
        with (pos_dir / "position_samples.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                line_count += 1
                s = json.loads(line)
                if s["source"] == PROVENANCE_METATFT:
                    self.assertTrue(s["is_external_metatft"])
                    mt_seen += 1
                else:
                    self.assertFalse(s["is_external_metatft"])
                self.assertGreater(len(s["units"]), 0)
                for u in s["units"]:
                    self.assertIn(u["champion_id"], valid_cids)
                    self.assertTrue(0 <= u["row"] <= 3)
                    self.assertTrue(0 <= u["col"] <= 6)
                    self.assertEqual(u["tile_id"], u["row"] * 7 + u["col"])

        self.assertEqual(line_count, manifest["total_samples"])
        self.assertEqual(mt_seen, manifest["metatft_records"])
        self.assertEqual(priors["metatft_records"], manifest["metatft_records"])


if __name__ == "__main__":
    unittest.main()
