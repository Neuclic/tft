"""Unit, integration, parity, and M2 throughput acceptance tests for `tft_py`."""

from __future__ import annotations

from array import array
import ctypes
import gc
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

CRATE_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXT_DIR = CRATE_DIR / "python"
REPO_ROOT = CRATE_DIR.parent.parent
S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
S19_MATCHUPS_DIR = S19_DATA_DIR / "matchups"

if str(PYTHON_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_EXT_DIR))

import tft_py  # noqa: E402


def _build_s19_stage2_2v2_matchup_json() -> str:
    """Real S19 Stage 2-1 (2v2) matchup using canonical S19 champions & components."""
    matchup = {
        "schema_version": 1,
        "name": "S19 Stage 2-1 Skirmish (2v2)",
        "patch": "19.1b",
        "seed": 21001,
        "stage": 2,
        "sim_config_overrides": None,
        "blue": {
            "player_name": "Blue",
            "augments": [],
            "units": [
                {
                    "champion_id": "TFT19_Lillia",
                    "star": 1,
                    "row": 0,
                    "col": 3,
                    "items": ["TFT_Item_ChainVest"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Ziggs",
                    "star": 1,
                    "row": 3,
                    "col": 0,
                    "items": ["TFT_Item_TearOfTheGoddess"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
            ],
        },
        "red": {
            "player_name": "Red",
            "augments": [],
            "units": [
                {
                    "champion_id": "TFT19_Olaf",
                    "star": 1,
                    "row": 0,
                    "col": 3,
                    "items": ["TFT_Item_BFSword"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Varus",
                    "star": 1,
                    "row": 3,
                    "col": 6,
                    "items": ["TFT_Item_RecurveBow"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
            ],
        },
    }
    return json.dumps(matchup)


def _build_s19_stage3_4v4_matchup_json() -> str:
    """Real S19 Stage 2-5/3-1 (4v4) matchup with S19 traits & completed items."""
    matchup = {
        "schema_version": 1,
        "name": "S19 Stage 3 Early-Mid Clash (4v4)",
        "patch": "19.1b",
        "seed": 31001,
        "stage": 3,
        "sim_config_overrides": None,
        "blue": {
            "player_name": "KDA Frontman (Blue)",
            "augments": [],
            "units": [
                {
                    "champion_id": "TFT19_Lillia",
                    "star": 1,
                    "row": 0,
                    "col": 2,
                    "items": ["TFT_Item_ChainVest"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Neeko",
                    "star": 1,
                    "row": 0,
                    "col": 4,
                    "items": [],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Ziggs",
                    "star": 2,
                    "row": 3,
                    "col": 0,
                    "items": ["TFT_Item_SpearOfShojin"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Seraphine",
                    "star": 1,
                    "row": 3,
                    "col": 2,
                    "items": [],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
            ],
        },
        "red": {
            "player_name": "Pentakill Slayer (Red)",
            "augments": [],
            "units": [
                {
                    "champion_id": "TFT19_Olaf",
                    "star": 2,
                    "row": 0,
                    "col": 3,
                    "items": ["TFT_Item_Bloodthirster"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Gnar",
                    "star": 1,
                    "row": 0,
                    "col": 1,
                    "items": [],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Elise",
                    "star": 1,
                    "row": 0,
                    "col": 5,
                    "items": [],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Tristana",
                    "star": 1,
                    "row": 3,
                    "col": 6,
                    "items": ["TFT_Item_InfinityEdge"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
            ],
        },
    }
    return json.dumps(matchup)


def _write_minimal_valid_datapack(root: Path) -> None:
    """Writes a tiny schema-valid season datapack for self-contained `validate_datapack` tests."""
    manifest = {
        "set_id": "S_TEST",
        "patch": "19.1b",
        "board": {"rows": 8, "cols": 7, "base_move_sec_per_hex": 0.45},
        "overtime": {
            "start_sec": 30.0,
            "hard_timeout_sec": 45.0,
            "dmg_amp_per_sec": 0.10,
            "as_pct_per_sec": 0.10,
            "heal_shield_cut_per_sec": 0.10,
            "cc_cut_per_sec": 0.10,
            "cut_cap": 0.70,
            "move_speed_bonus": 0.50,
        },
        "roles": {
            "Tank": {
                "mana_on_attack": 5.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.01,
                "post_mit_mana": 0.03,
                "target_priority": 3,
            },
            "Fighter": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
                "stage_scaling_as": {"2": 0.05, "4": 0.20},
            },
            "Assassin": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 1,
                "non_target_damage_reduction": 0.15,
            },
            "Marksman": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
            },
            "Caster": {
                "mana_on_attack": 7.0,
                "mana_per_sec": 2.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
            },
            "Specialist": {
                "mana_on_attack": 0.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
            },
        },
    }
    champions = [
        {
            "id": "TFT_TestTank",
            "name": "Test Tank",
            "cost": 1,
            "role": "Tank",
            "traits": ["Vanguard"],
            "fidelity": "exact",
            "stats": {
                "hp": [700.0, 1260.0, 2268.0],
                "ad": [50.0, 75.0, 113.0],
                "base_ap": 100.0,
                "armor": 40.0,
                "mr": 40.0,
                "attack_speed": 0.65,
                "attack_windup_ratio": 0.25,
                "range_hex": 1,
                "aa_damage_type": "Physical",
                "aa_projectile_speed_hex": None,
                "crit_rate": 0.25,
                "start_mana": 20.0,
                "max_mana": 80.0,
            },
            "spell": {
                "name": "Test Shield",
                "mana_lock_sec": 1.0,
                "lock_move": True,
                "lock_attack": True,
                "cc_policy": "Continue",
                "can_spell_crit": False,
                "vars": {"shield": [200.0, 300.0, 450.0]},
                "steps": [
                    {
                        "op": "ApplyShield",
                        "target": "Self",
                        "base": {"var": "shield"},
                        "max_hp_ratio": 0.0,
                        "ap_ratio": 0.0,
                        "duration_sec": 3.0,
                    }
                ],
            },
        }
    ]
    items = [
        {
            "id": "TFT_Item_BFSword",
            "name": "B.F. Sword",
            "category": "Component",
            "fidelity": "exact",
            "unique": False,
            "modifiers": [{"stat": "AdFlat", "value": 10.0}],
            "triggers": [],
            "interceptors": [],
        }
    ]
    traits_and_augments = {
        "traits": [
            {
                "id": "Vanguard",
                "name": "Vanguard",
                "fidelity": "exact",
                "breakpoints": [
                    {
                        "min_units": 2,
                        "target_scope": "TraitHolders",
                        "holder_multiplier": 1.0,
                        "modifiers": [{"stat": "ArmorFlat", "value": 30.0}],
                        "triggers": [],
                        "macro_hooks": [],
                    }
                ],
            }
        ],
        "augments": [],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "champions.json").write_text(json.dumps(champions), encoding="utf-8")
    (root / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (root / "traits_and_augments.json").write_text(
        json.dumps(traits_and_augments), encoding="utf-8"
    )


class TestTftPy(unittest.TestCase):
    def test_module_metadata(self) -> None:
        self.assertIsInstance(tft_py.version(), str)
        self.assertGreaterEqual(tft_py.thread_count(), 1)

    def test_benchmark_synthetic_determinism_and_schema(self) -> None:
        r1 = tft_py.benchmark_synthetic(1000, base_seed=42, units_per_side=4)
        r2 = tft_py.benchmark_synthetic(1000, base_seed=42, units_per_side=4)

        required_keys = {
            "blue_wins",
            "red_wins",
            "draws",
            "total_runs",
            "elapsed_sec",
            "combats_per_sec",
            "avg_duration_sec",
            "aggregate_hash",
        }
        self.assertTrue(required_keys.issubset(r1.keys()))
        self.assertNotIn("winners", r1)
        self.assertNotIn("outcome_hashes", r1)

        self.assertEqual(r1["total_runs"], 1000)
        self.assertEqual(r1["blue_wins"] + r1["red_wins"] + r1["draws"], 1000)
        self.assertGreater(r1["avg_duration_sec"], 0.0)
        self.assertGreater(r1["combats_per_sec"], 0.0)

        self.assertEqual(r1["blue_wins"], r2["blue_wins"])
        self.assertEqual(r1["red_wins"], r2["red_wins"])
        self.assertEqual(r1["draws"], r2["draws"])
        self.assertEqual(r1["aggregate_hash"], r2["aggregate_hash"])

    def test_benchmark_synthetic_return_details(self) -> None:
        fast = tft_py.benchmark_synthetic(
            256, base_seed=777, units_per_side=4, return_details=False
        )
        detailed = tft_py.benchmark_synthetic(
            256, base_seed=777, units_per_side=4, return_details=True
        )

        self.assertEqual(fast["aggregate_hash"], detailed["aggregate_hash"])
        self.assertEqual(fast["blue_wins"], detailed["blue_wins"])
        self.assertEqual(fast["red_wins"], detailed["red_wins"])
        self.assertEqual(fast["draws"], detailed["draws"])

        winners = detailed["winners"]
        hashes = detailed["outcome_hashes"]
        self.assertEqual(len(winners), 256)
        self.assertEqual(len(hashes), 256)
        self.assertTrue(all(w in ("Blue", "Red", "Draw") for w in winners))
        self.assertEqual(winners.count("Blue"), detailed["blue_wins"])
        self.assertEqual(winners.count("Red"), detailed["red_wins"])
        self.assertEqual(winners.count("Draw"), detailed["draws"])

    def test_benchmark_synthetic_seed_sensitivity_and_bounds(self) -> None:
        a = tft_py.benchmark_synthetic(128, base_seed=1, units_per_side=4)
        b = tft_py.benchmark_synthetic(128, base_seed=999999, units_per_side=4)
        self.assertNotEqual(a["aggregate_hash"], b["aggregate_hash"])

        z = tft_py.benchmark_synthetic(0, base_seed=0, units_per_side=4)
        self.assertEqual(z["total_runs"], 0)
        self.assertEqual(z["aggregate_hash"], 0)

        with self.assertRaises(ValueError):
            tft_py.benchmark_synthetic(10, units_per_side=0)
        with self.assertRaises(ValueError):
            tft_py.benchmark_synthetic(10, units_per_side=15)

    def test_validate_datapack_valid_and_invalid(self) -> None:
        with self.assertRaises(OSError):
            tft_py.validate_datapack(str(CRATE_DIR / "does_not_exist_datapack"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_minimal_valid_datapack(tmp_path)
            report = tft_py.validate_datapack(str(tmp_path))
            self.assertTrue(report["valid"])
            self.assertEqual(report["set_id"], "S_TEST")
            self.assertEqual(report["patch"], "19.1b")
            self.assertEqual(report["champion_count"], 1)
            self.assertEqual(report["item_count"], 1)
            self.assertEqual(report["trait_count"], 1)
            self.assertEqual(report["fidelity"]["overall"]["exact"], 3)

            manifest_path = tmp_path / "manifest.json"
            bad = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad["board"]["rows"] = 6
            manifest_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                tft_py.validate_datapack(str(tmp_path))

    def test_validate_s19_datapack(self) -> None:
        self.assertTrue(S19_DATA_DIR.is_dir(), f"Missing S19 data pack: {S19_DATA_DIR}")
        report = tft_py.validate_datapack(str(S19_DATA_DIR))
        self.assertTrue(report["valid"])
        self.assertEqual(report["set_id"], "S19")
        self.assertEqual(report["patch"], "19.1b")
        self.assertGreaterEqual(report["champion_count"], 50)
        self.assertGreaterEqual(report["item_count"], 45)
        self.assertGreaterEqual(report["trait_count"], 20)
        self.assertGreaterEqual(report["augment_count"], 20)
        self.assertTrue(report["has_macro_rules"])
        self.assertGreater(report["fidelity"]["overall"]["exact_ratio"], 0.80)

    def test_compile_and_simulate_all_s19_matchups(self) -> None:
        expected_units = {
            "s19_stage4_fullboard.json": 16,
            "s19_stage5_lategame_5cost.json": 18,
            "s19_mirror_determinism.json": 12,
            "s19_overtime_tank_clash.json": 8,
        }
        for filename, unit_count in expected_units.items():
            path = S19_MATCHUPS_DIR / filename
            compiled = tft_py.compile_matchup(str(S19_DATA_DIR), str(path))
            self.assertIsInstance(compiled, tft_py.CompiledMatchup)
            self.assertEqual(compiled.set_id, "S19")
            self.assertEqual(compiled.patch, "19.1b")
            self.assertEqual(compiled.unit_count, unit_count)
            self.assertGreater(compiled.program_count, 0)
            self.assertIn("CompiledMatchup(", repr(compiled))

            r_fast = tft_py.simulate_batch(compiled, 128, base_seed=compiled.seed)
            r_detail = tft_py.simulate_batch(
                compiled, 128, base_seed=compiled.seed, return_details=True
            )
            seeds = [compiled.seed + i for i in range(128)]
            r_seeds = tft_py.simulate_batch(
                compiled, seeds=seeds, return_details=True
            )

            self.assertEqual(r_fast["total_runs"], 128)
            self.assertEqual(
                r_fast["blue_wins"] + r_fast["red_wins"] + r_fast["draws"], 128
            )
            self.assertEqual(r_fast["aggregate_hash"], r_detail["aggregate_hash"])
            self.assertEqual(r_fast["aggregate_hash"], r_seeds["aggregate_hash"])
            self.assertEqual(r_detail["winners"], r_seeds["winners"])
            self.assertEqual(r_detail["outcome_hashes"], r_seeds["outcome_hashes"])

        # Argument validation checks
        compiled = tft_py.compile_matchup(
            str(S19_DATA_DIR), str(S19_MATCHUPS_DIR / "s19_overtime_tank_clash.json")
        )
        with self.assertRaises(ValueError):
            tft_py.simulate_batch(compiled)
        with self.assertRaises(ValueError):
            tft_py.simulate_batch(compiled, num_runs=5, seeds=[1, 2, 3])

    def test_simulate_matchup_json_matches_compiled_batch(self) -> None:
        matchup_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        raw_json = matchup_path.read_text(encoding="utf-8")

        c_file = tft_py.compile_matchup(str(S19_DATA_DIR), str(matchup_path))
        c_json = tft_py.compile_matchup_json(str(S19_DATA_DIR), raw_json)

        b_file = tft_py.simulate_batch(
            c_file, 64, base_seed=c_file.seed, return_details=True
        )
        b_json = tft_py.simulate_batch(
            c_json, 64, base_seed=c_json.seed, return_details=True
        )
        b_oneshot = tft_py.simulate_matchup_json(
            str(S19_DATA_DIR), raw_json, 64, c_file.seed, True
        )

        self.assertEqual(b_file["aggregate_hash"], b_json["aggregate_hash"])
        self.assertEqual(b_file["aggregate_hash"], b_oneshot["aggregate_hash"])
        self.assertEqual(b_file["outcome_hashes"], b_oneshot["outcome_hashes"])
        self.assertEqual(b_file["winners"], b_oneshot["winners"])

    def test_simulate_replay_json_and_cli_hash_parity(self) -> None:
        matchup_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        replay_str = tft_py.simulate_replay_json(str(S19_DATA_DIR), str(matchup_path))
        replay = json.loads(replay_str)

        # Canonical ReplayRecording schema contract checks
        self.assertEqual(replay["schema_version"], 1)
        self.assertEqual(replay["patch"], "19.1b")
        self.assertEqual(replay["seed"], 19101)
        self.assertEqual(replay["stage"], 4)
        self.assertEqual(replay["board"], {"rows": 8, "cols": 7})
        self.assertEqual(len(replay["units_meta"]), 16)
        self.assertGreater(len(replay["frames"]), 100)
        self.assertGreater(len(replay["events"]), 100)

        # Bit-exact parity with tft-sim-cli AND simulate_batch on the same seed
        compiled = tft_py.compile_matchup(str(S19_DATA_DIR), str(matchup_path))
        single = tft_py.simulate_batch(
            compiled, 1, base_seed=compiled.seed, return_details=True
        )
        batch_hash_hex = f"0x{single['outcome_hashes'][0]:016x}"
        self.assertEqual(replay["outcome"]["outcome_hash"], batch_hash_hex)
        self.assertEqual(replay["outcome"]["winner"], single["winners"][0])
        self.assertEqual(compiled.replay_json(), replay_str)

        # Cross-check live bit-exact parity against tft-sim-cli (if built) and single-run G5 distribution
        self.assertRegex(replay["outcome"]["outcome_hash"], r"^0x[0-9a-f]{16}$")
        self.assertIn(replay["outcome"]["winner"], ("Blue", "Red", "Draw"))
        cli_bin = REPO_ROOT / "target" / "release" / "tft-sim-cli.exe"
        if cli_bin.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                cli_out = Path(tmp) / "cli_replay.json"
                proc = subprocess.run(
                    [
                        str(cli_bin),
                        "replay",
                        "--data",
                        str(S19_DATA_DIR),
                        "--matchup",
                        str(matchup_path),
                        "--out",
                        str(cli_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(proc.returncode, 0)
                cli_replay = json.loads(cli_out.read_text(encoding="utf-8"))
                self.assertEqual(
                    replay["outcome"]["outcome_hash"],
                    cli_replay["outcome"]["outcome_hash"],
                )
                self.assertEqual(
                    replay["outcome"]["winner"], cli_replay["outcome"]["winner"]
                )

    def test_m2_throughput_gate_100k_combats_per_sec(self) -> None:
        # 1. Compiled real S19 Stage 2-1 (2v2) via simulate_batch
        compiled_2v2 = tft_py.compile_matchup_json(
            str(S19_DATA_DIR), _build_s19_stage2_2v2_matchup_json()
        )
        tft_py.simulate_batch(compiled_2v2, 5000, base_seed=0)
        res_s19_2v2 = tft_py.simulate_batch(compiled_2v2, 100_000, base_seed=2026)

        # 2. Compiled real S19 Stage 3 (4v4) via simulate_batch
        compiled_4v4 = tft_py.compile_matchup_json(
            str(S19_DATA_DIR), _build_s19_stage3_4v4_matchup_json()
        )
        tft_py.simulate_batch(compiled_4v4, 5000, base_seed=0)
        res_s19_4v4 = tft_py.simulate_batch(compiled_4v4, 100_000, base_seed=2026)

        # 3. Synthetic 4v4 baseline
        tft_py.benchmark_synthetic(5000, base_seed=0, units_per_side=4)
        res_synth_4v4 = tft_py.benchmark_synthetic(
            100_000, base_seed=2026, units_per_side=4
        )

        print(
            f"\n[M2 Throughput Gate]\n"
            f"  compiled S19 2v2 (simulate_batch):   {res_s19_2v2['combats_per_sec']:>11,.1f} combats/sec "
            f"(avg {res_s19_2v2['avg_duration_sec']:.2f}s, hash=0x{res_s19_2v2['aggregate_hash']:016x})\n"
            f"  compiled S19 4v4 (simulate_batch):   {res_s19_4v4['combats_per_sec']:>11,.1f} combats/sec "
            f"(avg {res_s19_4v4['avg_duration_sec']:.2f}s, hash=0x{res_s19_4v4['aggregate_hash']:016x})\n"
            f"  synthetic 4v4 (benchmark_synthetic): {res_synth_4v4['combats_per_sec']:>11,.1f} combats/sec "
            f"(avg {res_synth_4v4['avg_duration_sec']:.2f}s, hash=0x{res_synth_4v4['aggregate_hash']:016x})"
        )

        self.assertEqual(res_s19_2v2["total_runs"], 100_000)
        self.assertEqual(res_s19_4v4["total_runs"], 100_000)
        self.assertEqual(res_synth_4v4["total_runs"], 100_000)

        # Hard M2 acceptance gate: simulate_batch >= 100,000 combats/sec on real compiled S19
        self.assertGreaterEqual(
            res_s19_2v2["combats_per_sec"],
            100_000.0,
            f"Compiled S19 2v2 simulate_batch throughput {res_s19_2v2['combats_per_sec']:,.1f} below 100k gate",
        )
        # Sanity floor on heavier 4v4 boards (avoid false flakes under concurrent desktop load)
        self.assertGreaterEqual(
            res_synth_4v4["combats_per_sec"],
            80_000.0,
            f"Synthetic 4v4 throughput {res_synth_4v4['combats_per_sec']:,.1f} unexpectedly low",
        )
        self.assertGreaterEqual(
            res_s19_4v4["combats_per_sec"],
            45_000.0,
            f"Compiled S19 4v4 throughput {res_s19_4v4['combats_per_sec']:,.1f} unexpectedly low",
        )

    def test_default_sim_config_json_contains_all_9_switches(self) -> None:
        raw = tft_py.default_sim_config_json()
        cfg = json.loads(raw)

        self.assertAlmostEqual(cfg["dt"], 1.0 / 30.0, places=5)
        self.assertAlmostEqual(cfg["hitbox_tile_switch_progress"], 0.5, places=6)
        self.assertEqual(cfg["stat_amp_scope"], "TotalIncludingBase")
        self.assertEqual(cfg["range_metric"], "EuclideanCircle")
        self.assertIs(cfg["scale_aa_on_as_change"], True)
        self.assertIs(cfg["cast_interrupts_windup"], False)
        self.assertEqual(cfg["mana_on_attack_timing"], "OnAttackFire")
        self.assertIs(cfg["enable_mana_banking"], True)
        self.assertEqual(cfg["vuln_mode"], "IndependentMultiplier")
        self.assertIs(cfg["true_takes_vulnerable"], True)
        self.assertEqual(
            cfg["damage_flags"],
            {
                "spell_true_dmg_takes_amp": True,
                "item_proc_takes_amp": False,
                "shred_applies_on_triggering_hit": False,
                "mana_lock_ticks_while_stunned": True,
            },
        )

        # Passing default_sim_config_json() as config_overrides_json must be bit-identical to None
        matchup_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        compiled = tft_py.compile_matchup(str(S19_DATA_DIR), str(matchup_path))
        self.assertEqual(
            compiled.replay_json(seed=compiled.seed),
            compiled.replay_json(seed=compiled.seed, config_overrides_json=raw),
        )
        d_none = compiled.simulate_g5_distribution(num_runs=64, base_seed=compiled.seed)
        d_default = compiled.simulate_g5_distribution(
            num_runs=64, base_seed=compiled.seed, config_overrides_json=raw
        )
        self.assertEqual(d_none["aggregate_hash"], d_default["aggregate_hash"])
        self.assertEqual(d_none["duration"], d_default["duration"])
        self.assertEqual(d_none["unit_first_casts"], d_default["unit_first_casts"])

    def test_simulate_g5_distribution_contract_and_determinism(self) -> None:
        matchup_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        raw_json = matchup_path.read_text(encoding="utf-8")
        compiled = tft_py.compile_matchup_json(str(S19_DATA_DIR), raw_json)

        d_method = compiled.simulate_g5_distribution(num_runs=256, base_seed=compiled.seed)
        d_module = tft_py.simulate_g5_distribution(
            str(S19_DATA_DIR), raw_json, num_runs=256, base_seed=compiled.seed
        )
        batch = tft_py.simulate_batch(compiled, num_runs=256, base_seed=compiled.seed)

        expected_top_keys = {
            "blue_wins",
            "red_wins",
            "draws",
            "total_runs",
            "blue_win_rate",
            "red_win_rate",
            "draw_rate",
            "elapsed_sec",
            "combats_per_sec",
            "aggregate_hash",
            "duration",
            "blue_survivors",
            "red_survivors",
            "blue_remaining_hp",
            "red_remaining_hp",
            "unit_first_casts",
        }
        self.assertEqual(set(d_method.keys()), expected_top_keys)
        self.assertEqual(set(d_module.keys()), expected_top_keys)

        self.assertEqual(d_method["total_runs"], 256)
        self.assertEqual(d_method["blue_wins"], batch["blue_wins"])
        self.assertEqual(d_method["red_wins"], batch["red_wins"])
        self.assertEqual(d_method["draws"], batch["draws"])
        self.assertEqual(d_method["aggregate_hash"], batch["aggregate_hash"])
        self.assertEqual(d_method["aggregate_hash"], d_module["aggregate_hash"])
        self.assertAlmostEqual(
            d_method["blue_win_rate"] + d_method["red_win_rate"] + d_method["draw_rate"],
            1.0,
            places=12,
        )
        self.assertGreater(d_method["combats_per_sec"], 0.0)

        stat_keys = {"mean", "std", "p05", "p50", "p95"}
        for metric in (
            "duration",
            "blue_survivors",
            "red_survivors",
            "blue_remaining_hp",
            "red_remaining_hp",
        ):
            self.assertEqual(set(d_method[metric].keys()), stat_keys)
            self.assertEqual(d_method[metric], d_module[metric])
            self.assertGreaterEqual(d_method[metric]["std"], 0.0)
            self.assertLessEqual(d_method[metric]["p05"], d_method[metric]["p50"])
            self.assertLessEqual(d_method[metric]["p50"], d_method[metric]["p95"])

        self.assertGreater(d_method["duration"]["mean"], 0.0)
        self.assertEqual(len(d_method["unit_first_casts"]), compiled.unit_count)
        self.assertEqual(d_method["unit_first_casts"], d_module["unit_first_casts"])

        cast_keys = {
            "unit_id",
            "team",
            "champion_id",
            "cast_rate",
            "mean_sec",
            "std_sec",
            "p05_sec",
            "p50_sec",
            "p95_sec",
        }
        any_caster = False
        for u in d_method["unit_first_casts"]:
            self.assertEqual(set(u.keys()), cast_keys)
            self.assertIn(u["team"], ("Blue", "Red"))
            self.assertGreaterEqual(u["cast_rate"], 0.0)
            self.assertLessEqual(u["cast_rate"], 1.0)
            if u["cast_rate"] > 0.0:
                any_caster = True
                self.assertIsInstance(u["mean_sec"], float)
                self.assertGreater(u["mean_sec"], 0.0)
                self.assertGreaterEqual(u["std_sec"], 0.0)
                self.assertLessEqual(u["p05_sec"], u["p50_sec"])
                self.assertLessEqual(u["p50_sec"], u["p95_sec"])
            else:
                self.assertIsNone(u["mean_sec"])
                self.assertIsNone(u["std_sec"])
                self.assertIsNone(u["p05_sec"])
                self.assertIsNone(u["p50_sec"])
                self.assertIsNone(u["p95_sec"])
        self.assertTrue(any_caster)

        # Zero-run edge case
        d_zero = compiled.simulate_g5_distribution(num_runs=0, base_seed=0)
        self.assertEqual(d_zero["total_runs"], 0)
        self.assertEqual(d_zero["aggregate_hash"], 0)
        self.assertEqual(len(d_zero["unit_first_casts"]), compiled.unit_count)
        self.assertTrue(all(u["mean_sec"] is None for u in d_zero["unit_first_casts"]))

    def test_config_overrides_json_on_g5_distribution_and_replay(self) -> None:
        matchup_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        raw_json = matchup_path.read_text(encoding="utf-8")
        compiled = tft_py.compile_matchup_json(str(S19_DATA_DIR), raw_json)

        ovr_dict = {
            "dt": 1.0 / 60.0,
            "stat_amp_scope": "BonusOnly",
            "scale_aa_on_as_change": False,
            "cast_interrupts_windup": True,
            "mana_on_attack_timing": "OnAttackHit",
        }
        ovr_json = json.dumps(ovr_dict)

        d_base = compiled.simulate_g5_distribution(num_runs=64, base_seed=19101)
        d_ovr = compiled.simulate_g5_distribution(
            num_runs=64, base_seed=19101, config_overrides_json=ovr_json
        )
        d_mod = tft_py.simulate_g5_distribution(
            str(S19_DATA_DIR),
            raw_json,
            num_runs=64,
            base_seed=19101,
            config_overrides_json=ovr_json,
        )

        # Matchup compiled directly with sim_config_overrides must be bit-identical
        embedded = json.loads(raw_json)
        embedded["sim_config_overrides"] = ovr_dict
        d_embedded = tft_py.simulate_g5_distribution(
            str(S19_DATA_DIR), json.dumps(embedded), num_runs=64, base_seed=19101
        )

        self.assertNotEqual(d_base["aggregate_hash"], d_ovr["aggregate_hash"])
        self.assertEqual(d_ovr["aggregate_hash"], d_mod["aggregate_hash"])
        self.assertEqual(d_ovr["aggregate_hash"], d_embedded["aggregate_hash"])
        self.assertEqual(d_ovr["unit_first_casts"], d_embedded["unit_first_casts"])

        # Replay JSON with overrides reflects dt and matches overridden outcome hash
        rep_base = json.loads(compiled.replay_json(seed=19101))
        rep_ovr = json.loads(
            compiled.replay_json(seed=19101, config_overrides_json=ovr_json)
        )
        self.assertAlmostEqual(rep_ovr["dt"], 1.0 / 60.0, places=5)
        self.assertNotEqual(
            rep_base["outcome"]["outcome_hash"], rep_ovr["outcome"]["outcome_hash"]
        )

        # Invalid JSON / out-of-range overrides raise ValueError
        with self.assertRaises(ValueError):
            compiled.simulate_g5_distribution(
                num_runs=4, config_overrides_json="{not valid json"
            )
        with self.assertRaises(ValueError):
            compiled.simulate_g5_distribution(
                num_runs=4, config_overrides_json=json.dumps({"dt": -0.1})
            )
        with self.assertRaises(ValueError):
            compiled.replay_json(
                config_overrides_json=json.dumps({"hitbox_tile_switch_progress": 1.5})
            )

    def test_vec_macro_env_zero_copy_views_and_determinism(self) -> None:
        env = tft_py.VecMacroEnv(str(S19_DATA_DIR), num_envs=4, base_seed=2026)
        self.assertEqual(env.num_envs, 4)
        self.assertEqual(env.set_id, "S19")
        self.assertEqual(env.patch, "19.1b")
        self.assertFalse(env.auto_reset)
        self.assertIn("VecMacroEnv(", repr(env))

        meta = env.contract_metadata()
        standalone_meta = tft_py.macro_env_contract_metadata(str(S19_DATA_DIR))
        self.assertEqual(meta, standalone_meta)
        self.assertEqual(meta["contract_version"], 1)
        self.assertEqual(meta["vocab_hash"], "2dd7d2bc34c1accd")
        self.assertEqual(meta["obs_shape"], [75, 32])
        self.assertEqual(meta["action_mask_len"], 2040)
        self.assertEqual(meta["num_action_types"], 10)
        self.assertEqual(meta["champion_count"], 62)
        self.assertEqual(meta["item_count"], 64)
        self.assertEqual(meta["trait_count"], 28)
        self.assertEqual(meta["augment_count"], 28)

        # Acquire zero-copy PEP 3118 memoryviews ONCE and verify shape/format/in-place mutation
        obs_mv = env.obs_view()
        mask_mv = env.mask_view()
        rew_mv = env.reward_view()
        done_mv = env.done_view()
        place_mv = env.placement_view()

        self.assertIsInstance(obs_mv, memoryview)
        self.assertIsInstance(mask_mv, memoryview)
        self.assertEqual(obs_mv.shape, (4, 75, 32))
        self.assertEqual(obs_mv.format, "f")
        self.assertEqual(obs_mv.ndim, 3)
        self.assertTrue(obs_mv.readonly)
        self.assertEqual(mask_mv.shape, (4, 2040))
        self.assertEqual(mask_mv.format, "B")
        self.assertEqual(rew_mv.shape, (4,))
        self.assertEqual(rew_mv.format, "f")
        self.assertEqual(done_mv.shape, (4,))
        self.assertEqual(done_mv.format, "B")
        self.assertEqual(place_mv.shape, (4,))
        self.assertEqual(place_mv.format, "B")

        env.reset_batch(1234)
        obs_after_reset_1 = obs_mv.tobytes()
        mask_after_reset_1 = mask_mv.tobytes()

        # Step all 4 rooms with legal actions; existing memoryviews must update IN-PLACE!
        def _pick_legal(env_idx: int) -> tuple[int, int, int]:
            if mask_mv[env_idx, 3] == 1:
                for slot in range(4):
                    if mask_mv[env_idx, 15 + slot] == 1:
                        return (3, slot, 0)
            if mask_mv[env_idx, 9] == 1:
                return (9, 0, 0)
            for t in range(10):
                if mask_mv[env_idx, t] == 1:
                    return (t, 0, 0)
            return (9, 0, 0)

        for _ in range(3):
            env.step_batch([_pick_legal(i) for i in range(4)])

        self.assertNotEqual(obs_mv.tobytes(), obs_after_reset_1)

        # Deterministic reset_batch + reset_batch_seeds
        env.reset_batch(1234)
        self.assertEqual(obs_mv.tobytes(), obs_after_reset_1)
        self.assertEqual(mask_mv.tobytes(), mask_after_reset_1)

        seeds = [101, 202, 303, 404]
        env.reset_batch(seeds)
        obs_s1 = obs_mv.tobytes()
        env.reset_batch_seeds(seeds)
        self.assertEqual(obs_mv.tobytes(), obs_s1)

        # Reference-counted lifetime safety: memoryview stays valid after `del env` + GC
        snap_before_del = obs_mv[0, 0, 1]
        del env
        gc.collect()
        self.assertAlmostEqual(obs_mv[0, 0, 1], snap_before_del, places=6)
        self.assertEqual(obs_mv.shape, (4, 75, 32))
        obs_mv.release()
        mask_mv.release()
        rew_mv.release()
        done_mv.release()
        place_mv.release()

    def test_vec_macro_env_step_batch_into_writable_buffers(self) -> None:
        n = 4
        seeds = [5001, 5002, 5003, 5004]
        env_ref = tft_py.VecMacroEnv(str(S19_DATA_DIR), num_envs=n)
        env_into = tft_py.VecMacroEnv(str(S19_DATA_DIR), num_envs=n)
        env_ref.reset_batch_seeds(seeds)
        env_into.reset_batch_seeds(seeds)

        obs_arr = array("f", [0.0] * (n * 75 * 32))
        mask_ba = bytearray(n * 2040)
        rew_arr = array("f", [0.0] * n)
        done_ba = bytearray(n)
        place_ba = bytearray(n)

        ref_obs_mv = env_ref.obs_view()
        ref_mask_mv = env_ref.mask_view()
        ref_rew_mv = env_ref.reward_view()
        ref_done_mv = env_ref.done_view()
        ref_place_mv = env_ref.placement_view()

        for _ in range(5):
            acts = []
            for i in range(n):
                if ref_mask_mv[i, 3] == 1:
                    slot = next(s for s in range(4) if ref_mask_mv[i, 15 + s] == 1)
                    acts.append((3, slot, 0))
                else:
                    acts.append((9, 0, 0))
            env_ref.step_batch(acts)
            env_into.step_batch_into(acts, obs_arr, mask_ba, rew_arr, done_ba, place_ba)
            self.assertEqual(obs_arr.tobytes(), ref_obs_mv.tobytes())
            self.assertEqual(bytes(mask_ba), ref_mask_mv.tobytes())
            self.assertEqual(rew_arr.tobytes(), ref_rew_mv.tobytes())
            self.assertEqual(bytes(done_ba), ref_done_mv.tobytes())
            self.assertEqual(bytes(place_ba), ref_place_mv.tobytes())

        # Unaligned bytearray memoryview slice (offset +1) + omitted placement_buf
        obs_unaligned_backing = bytearray(1 + n * 75 * 32 * 4)
        rew_unaligned_backing = bytearray(1 + n * 4)
        obs_unaligned = memoryview(obs_unaligned_backing)[1:]
        rew_unaligned = memoryview(rew_unaligned_backing)[1:]
        acts = [(9, 0, 0)] * n
        env_ref.step_batch(acts)
        env_into.step_batch_into(acts, obs_unaligned, mask_ba, rew_unaligned, done_ba)
        self.assertEqual(obs_unaligned.tobytes(), ref_obs_mv.tobytes())
        self.assertEqual(rew_unaligned.tobytes(), ref_rew_mv.tobytes())

        # Validation error checks (read-only, wrong size, wrong dtype, overlapping buffers)
        with self.assertRaises((TypeError, BufferError)):
            env_into.step_batch_into(acts, bytes(n * 75 * 32 * 4), mask_ba, rew_arr, done_ba)
        with self.assertRaises(ValueError):
            env_into.step_batch_into(acts, bytearray(16), mask_ba, rew_arr, done_ba)
        with self.assertRaises(ValueError):
            env_into.step_batch_into(
                acts, array("d", [0.0] * (n * 75 * 32 // 2)), mask_ba, rew_arr, done_ba
            )
        shared = bytearray(n * 2040)
        with self.assertRaises(ValueError):
            env_into.step_batch_into(
                acts,
                obs_arr,
                memoryview(shared),
                rew_arr,
                memoryview(shared)[:n],
            )

    def test_vec_macro_env_g2_parity_and_full_rollout(self) -> None:
        env = tft_py.VecMacroEnv(str(S19_DATA_DIR), num_envs=4, base_seed=7777)
        obs_mv = env.obs_view()
        mask_mv = env.mask_view()
        done_mv = env.done_view()
        place_mv = env.placement_view()

        # Advance a few heuristic steps to reach rich non-trivial board/shop/item states
        for _ in range(15):
            env.step_batch_heuristic("standard_econ")

        pv_json = env.get_player_view_json(0)
        obs_enc, mask_enc = env.encode_public_view_json(pv_json)
        mask_only = env.compute_legal_action_mask_json(pv_json)
        obs_standalone, mask_standalone = tft_py.encode_public_view_json(
            str(S19_DATA_DIR), pv_json
        )

        self.assertEqual(len(obs_enc), 75 * 32)
        self.assertEqual(len(mask_enc), 2040)
        self.assertEqual(mask_enc, mask_only)
        self.assertEqual(obs_enc, obs_standalone)
        self.assertEqual(mask_enc, mask_standalone)

        # Exact match against live zero-copy memoryview slice for env 0
        obs_arr = array("f")
        obs_arr.frombytes(obs_mv.tobytes()[: 75 * 32 * 4])
        max_diff_live = max(abs(a - b) for a, b in zip(obs_enc, obs_arr))
        self.assertLess(max_diff_live, 1e-6)
        self.assertEqual(bytes(mask_enc), mask_mv.tobytes()[:2040])

        # Live Rust <-> Python G2 Contract v1 parity against autotft_bridge.tensor_encoder
        py_src = REPO_ROOT / "python"
        if str(py_src) not in sys.path:
            sys.path.insert(0, str(py_src))
        from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # noqa: E402

        py_enc = PlayerViewTensorEncoder(S19_DATA_DIR)
        self.assertEqual(
            env.contract_metadata()["vocab_hash"], py_enc.contract_metadata()["vocab_hash"]
        )
        pv_dict = json.loads(pv_json)
        py_obs = py_enc.encode_public_view_dict(pv_dict)
        py_mask = list(py_enc.compute_legal_action_mask_from_public_view_dict(pv_dict))
        max_diff_py = max(abs(a - b) for a, b in zip(obs_enc, py_obs))
        self.assertLess(max_diff_py, 1e-5)
        self.assertEqual(list(mask_enc), py_mask)

        # Run remaining rooms to completion via heuristic and verify valid placements 1..=8
        active = 4
        steps = 0
        while active > 0 and steps < 5000:
            active = env.step_batch_heuristic("tempo_aggressive")
            steps += 1
        self.assertEqual(active, 0)
        self.assertEqual(list(done_mv), [1, 1, 1, 1])
        self.assertTrue(all(1 <= p <= 8 for p in place_mv))
        self.assertGreater(env.total_combats_simulated, 0)

        # Verify auto_reset resets terminal rooms seamlessly
        env.set_auto_reset(True)
        self.assertTrue(env.auto_reset)
        env.reset_batch(9999)
        self.assertEqual(list(done_mv), [0, 0, 0, 0])

    def test_online_positioning_solver_and_solve_positioning(self) -> None:
        stage4_matchup = json.loads(
            (S19_MATCHUPS_DIR / "s19_stage4_fullboard.json").read_text(encoding="utf-8")
        )
        stage5_matchup = json.loads(
            (S19_MATCHUPS_DIR / "s19_stage5_lategame_5cost.json").read_text(encoding="utf-8")
        )
        # Build a realistic 6v6 S19 board with an exposed frontline carry + unequipped item
        blue_units = [
            {
                "champion_id": "TFT19_Garen",
                "star": 2,
                "row": 3,
                "col": 3,
                "items": ["TFT_Item_WarmogsArmor"],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
            {
                "champion_id": "TFT19_Mordekaiser",
                "star": 2,
                "row": 3,
                "col": 4,
                "items": ["TFT_Item_GargoyleStoneplate"],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
            {
                "champion_id": "TFT19_Lillia",
                "star": 2,
                "row": 2,
                "col": 2,
                "items": [],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
            {
                "champion_id": "TFT19_Ahri",
                "star": 2,
                "row": 0,
                "col": 3,
                "items": ["TFT_Item_BlueBuff"],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
            {
                "champion_id": "TFT19_Seraphine",
                "star": 2,
                "row": 0,
                "col": 1,
                "items": [],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
            {
                "champion_id": "TFT19_Ziggs",
                "star": 2,
                "row": 0,
                "col": 5,
                "items": [],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            },
        ]
        opp_a = {"player_name": "OppA", "augments": [], "units": stage4_matchup["red"]["units"][:6]}
        opp_b = {"player_name": "OppB", "augments": [], "units": stage4_matchup["blue"]["units"][:6]}
        opp_c = {"player_name": "OppC", "augments": [], "units": stage5_matchup["red"]["units"][:6]}

        req = {
            "stage": 4,
            "player_hp": 62,
            "blue_team": {
                "player_name": "BlueSeat0",
                "augments": ["TFT19_Augment_JeweledLotus"],
                "units": blue_units,
            },
            "unequipped_items": [
                {"item_slot": 2, "item_id": "TFT_Item_RabadonsDeathcap"}
            ],
            "opponents": [
                {"seat_idx": 1, "weight": 1.0, "team": opp_a},
                {"seat_idx": 3, "weight": 1.0, "team": opp_b},
                {"seat_idx": 5, "weight": 1.0, "team": opp_c},
            ],
            "config": {
                "seeds_per_opponent": 32,
                "max_candidates": 64,
                "time_budget_ms": 200,
                "risk_mode": "Auto",
                "low_hp_threshold": 30,
                "base_seed": 19001,
            },
        }
        req_json = json.dumps(req)

        solver = tft_py.OnlinePositioningSolver(str(S19_DATA_DIR))
        self.assertEqual(solver.set_id, "S19")
        self.assertEqual(solver.patch, "19.1b")
        self.assertIn("OnlinePositioningSolver(", repr(solver))

        # Warmup + timed solve (64 candidates x 3 opponents x 32 seeds = 6,144 combats)
        _ = solver.solve(req_json)
        t0 = time.perf_counter()
        res = solver.solve(req_json)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        res_from_dict = solver.solve(req)
        res_from_json_str = json.loads(solver.solve_json(req_json))

        required_keys = {
            "best_candidate_idx",
            "baseline_candidate_idx",
            "best_team",
            "best_score",
            "baseline_score",
            "score_gain",
            "best_win_rate",
            "baseline_win_rate",
            "best_expected_hp_delta",
            "worst_case_loss_hp",
            "minimax_regret",
            "active_risk_mode",
            "candidates_generated",
            "candidates_evaluated",
            "total_combats_run",
            "elapsed_ms",
            "per_opponent_stats",
            "candidate_rankings",
            "move_instructions",
            "equip_instructions",
        }
        self.assertTrue(required_keys.issubset(res.keys()))
        self.assertEqual(res["baseline_candidate_idx"], 0)
        self.assertEqual(res["active_risk_mode"], "ExpectedValue")
        self.assertGreater(res["score_gain"], 0.0)
        self.assertGreater(res["best_win_rate"], res["baseline_win_rate"])
        self.assertGreaterEqual(res["total_combats_run"], 1536)
        self.assertEqual(len(res["per_opponent_stats"]), 3)
        self.assertGreater(len(res["move_instructions"]), 0)
        self.assertEqual(len(res["equip_instructions"]), 1)
        self.assertEqual(res["equip_instructions"][0]["item_slot"], 2)
        self.assertEqual(
            res["equip_instructions"][0]["item_id"], "TFT_Item_RabadonsDeathcap"
        )

        # Bit-exact determinism across str/dict/solve_json/one-shot solve_positioning
        self.assertEqual(res["best_candidate_idx"], res_from_dict["best_candidate_idx"])
        self.assertEqual(res["move_instructions"], res_from_dict["move_instructions"])
        self.assertEqual(res["equip_instructions"], res_from_dict["equip_instructions"])
        self.assertAlmostEqual(res["best_score"], res_from_dict["best_score"], places=5)
        self.assertEqual(
            res["move_instructions"], res_from_json_str["move_instructions"]
        )

        # Repeated cached solver call meets real-time <200ms target (250ms CI margin)
        print(
            f"\n[M4 OnlinePositioningSolver] 6v6 ({res['candidates_evaluated']} cands, "
            f"{res['total_combats_run']} combats): elapsed_ms={res['elapsed_ms']:.2f}ms "
            f"(wall={wall_ms:.2f}ms), gain=+{res['score_gain']:.2f}, "
            f"WR {res['baseline_win_rate']:.1%}->{res['best_win_rate']:.1%}"
        )
        self.assertLess(res["elapsed_ms"], 250.0)

        # Low-HP auto MinimaxRegret + one-shot module function `solve_positioning`
        low_hp_req = dict(req)
        low_hp_req["player_hp"] = 18
        low_hp_req["config"] = dict(req["config"], max_candidates=24, seeds_per_opponent=16)
        res_low = tft_py.solve_positioning(str(S19_DATA_DIR), json.dumps(low_hp_req))
        self.assertEqual(res_low["active_risk_mode"], "MinimaxRegret")
        self.assertEqual(
            res_low["move_instructions"],
            solver.solve(low_hp_req)["move_instructions"],
        )

        with self.assertRaises(ValueError):
            solver.solve("{bad json")

    def test_validate_tftbench_s19_v1_and_error_detection(self) -> None:
        bench_path = REPO_ROOT / "data" / "tftbench" / "tftbench_s19_v1.json"
        self.assertTrue(bench_path.is_file(), f"Missing TFTBench suite: {bench_path}")

        report_auto = tft_py.validate_tftbench(str(bench_path))
        report_explicit = tft_py.validate_tftbench(str(bench_path), str(S19_DATA_DIR))
        self.assertTrue(report_auto["valid"])
        self.assertTrue(report_explicit["valid"])
        self.assertEqual(report_auto["patch"], "19.1b")
        self.assertEqual(report_auto["total_cases"], 1000)
        self.assertEqual(report_auto["matchups_validated"], 1200)
        self.assertEqual(
            report_auto["category_counts"],
            {
                "WinratePrediction": 200,
                "Positioning": 200,
                "EconomyRollLevel": 200,
                "AugmentChoice": 200,
                "ItemCraft": 200,
            },
        )
        self.assertEqual(report_auto["category_counts"], report_explicit["category_counts"])

        # Missing file raises OSError
        with self.assertRaises(OSError):
            tft_py.validate_tftbench(str(CRATE_DIR / "no_such_tftbench.json"))

        # Corrupt champion ID / broken recipe raises ValueError
        with tempfile.TemporaryDirectory() as tmp:
            bad_suite = {
                "schema_version": 1,
                "suite_id": "bad_test_suite",
                "patch": "19.1b",
                "cases": [
                    {
                        "id": "bad_1",
                        "category": "AugmentChoice",
                        "patch": "19.1b",
                        "payload": {
                            "kind": "AugmentChoice",
                            "stage_round": "2-1",
                            "board_champions": ["TFT19_NotARealChampion"],
                            "offered_augments": ["TFT19_Augment_RichGetRicher"],
                            "expected_choice": "TFT19_Augment_RichGetRicher",
                        },
                    }
                ],
            }
            bad_path = Path(tmp) / "bad_bench.json"
            bad_path.write_text(json.dumps(bad_suite), encoding="utf-8")
            with self.assertRaises(ValueError):
                tft_py.validate_tftbench(str(bad_path), str(S19_DATA_DIR))

    def test_buffer_view_pep3118_flags_hardening(self) -> None:
        class _PyBuffer(ctypes.Structure):
            _fields_ = [
                ("buf", ctypes.c_void_p),
                ("obj", ctypes.c_void_p),
                ("len", ctypes.c_ssize_t),
                ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int),
                ("ndim", ctypes.c_int),
                ("format", ctypes.c_char_p),
                ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
                ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
                ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
                ("internal", ctypes.c_void_p),
            ]

        py_get_buf = ctypes.pythonapi.PyObject_GetBuffer
        py_get_buf.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
        py_get_buf.restype = ctypes.c_int
        py_rel_buf = ctypes.pythonapi.PyBuffer_Release
        py_rel_buf.argtypes = [ctypes.POINTER(_PyBuffer)]
        py_rel_buf.restype = None

        PYBUF_SIMPLE = 0x0000
        PYBUF_WRITABLE = 0x0001
        PYBUF_FORMAT = 0x0004
        PYBUF_ND = 0x0008
        PYBUF_STRIDES = 0x0010 | PYBUF_ND
        PYBUF_C_CONTIGUOUS = 0x0020 | PYBUF_STRIDES
        PYBUF_F_CONTIGUOUS = 0x0040 | PYBUF_STRIDES

        env = tft_py.VecMacroEnv(str(S19_DATA_DIR), num_envs=2, base_seed=42)
        obs_mv = env.obs_view()
        mask_mv = env.mask_view()
        rew_mv = env.reward_view()
        obs_bv = obs_mv.obj
        mask_bv = mask_mv.obj
        rew_bv = rew_mv.obj

        # 1. PyBUF_SIMPLE: ndim must be 0 and shape/strides/format must be NULL
        buf = _PyBuffer()
        rc = py_get_buf(obs_bv, ctypes.byref(buf), PYBUF_SIMPLE)
        self.assertEqual(rc, 0)
        try:
            self.assertEqual(buf.ndim, 0)
            self.assertFalse(bool(buf.shape))
            self.assertFalse(bool(buf.strides))
            self.assertIsNone(buf.format)
            self.assertEqual(buf.readonly, 1)
            self.assertEqual(buf.len, 2 * 75 * 32 * 4)
        finally:
            py_rel_buf(ctypes.byref(buf))

        # 2. PyBUF_ND without PyBUF_STRIDES: shape populated, strides NULL
        buf = _PyBuffer()
        rc = py_get_buf(obs_bv, ctypes.byref(buf), PYBUF_ND)
        self.assertEqual(rc, 0)
        try:
            self.assertEqual(buf.ndim, 3)
            self.assertTrue(bool(buf.shape))
            self.assertFalse(bool(buf.strides))
            self.assertEqual([buf.shape[0], buf.shape[1], buf.shape[2]], [2, 75, 32])
        finally:
            py_rel_buf(ctypes.byref(buf))

        # 3. PyBUF_C_CONTIGUOUS | PyBUF_FORMAT: succeeds with exact format/shape/strides
        buf = _PyBuffer()
        rc = py_get_buf(obs_bv, ctypes.byref(buf), PYBUF_C_CONTIGUOUS | PYBUF_FORMAT)
        self.assertEqual(rc, 0)
        try:
            self.assertEqual(buf.ndim, 3)
            self.assertEqual(buf.format, b"f")
            self.assertEqual([buf.strides[0], buf.strides[1], buf.strides[2]], [9600, 128, 4])
        finally:
            py_rel_buf(ctypes.byref(buf))

        # 4. PyBUF_F_CONTIGUOUS rejected on multi-D C-contiguous views (3D obs, 2D mask),
        #    accepted on 1D reward view
        with self.assertRaises(BufferError):
            py_get_buf(obs_bv, ctypes.byref(_PyBuffer()), PYBUF_F_CONTIGUOUS)
        with self.assertRaises(BufferError):
            py_get_buf(mask_bv, ctypes.byref(_PyBuffer()), PYBUF_F_CONTIGUOUS)

        buf = _PyBuffer()
        rc = py_get_buf(rew_bv, ctypes.byref(buf), PYBUF_F_CONTIGUOUS | PYBUF_FORMAT)
        self.assertEqual(rc, 0)
        try:
            self.assertEqual(buf.ndim, 1)
            self.assertEqual(buf.format, b"f")
            self.assertEqual(buf.shape[0], 2)
        finally:
            py_rel_buf(ctypes.byref(buf))

        # 5. PyBUF_WRITABLE rejected on read-only BufferView
        with self.assertRaises(BufferError):
            py_get_buf(obs_bv, ctypes.byref(_PyBuffer()), PYBUF_WRITABLE)

        obs_mv.release()
        mask_mv.release()
        rew_mv.release()

    def test_season_compiler_cached_and_telemetry_batch_parity(self) -> None:
        self.assertIs(tft_py.PySeasonCompiler, tft_py.SeasonCompiler)
        compiler = tft_py.SeasonCompiler(str(S19_DATA_DIR))
        self.assertEqual(compiler.set_id, "S19")
        self.assertGreater(compiler.champion_count, 50)
        self.assertGreater(compiler.item_count, 40)
        self.assertGreater(compiler.trait_count, 10)
        self.assertEqual(len(compiler.champion_ids()), compiler.champion_count)
        self.assertEqual(len(compiler.item_ids()), compiler.item_count)
        self.assertEqual(len(compiler.trait_ids()), compiler.trait_count)
        self.assertEqual(len(compiler.augment_ids()), compiler.augment_count)

        audit = compiler.audit_report()
        self.assertTrue(audit["valid"])
        self.assertEqual(audit["champion_count"], compiler.champion_count)

        m4_path = S19_MATCHUPS_DIR / "s19_stage4_fullboard.json"
        m5_path = S19_MATCHUPS_DIR / "s19_stage5_lategame_5cost.json"
        m4_raw = m4_path.read_text(encoding="utf-8")
        m5_raw = m5_path.read_text(encoding="utf-8")

        # Cached compiler produces bit-identical output to uncached module function
        c_cached = compiler.compile_matchup_json(m4_raw)
        c_uncached = tft_py.compile_matchup_json(str(S19_DATA_DIR), m4_raw)
        self.assertEqual(c_cached.unit_count, c_uncached.unit_count)
        self.assertEqual(c_cached.replay_json(), c_uncached.replay_json())

        # simulate_telemetry vs simulate_g5_distribution(..., include_telemetry=True)
        tel_compiled = c_cached.simulate_telemetry(num_runs=64, base_seed=c_cached.seed)
        tel_compiler = compiler.simulate_telemetry(
            m4_raw, num_runs=64, base_seed=c_cached.seed
        )
        tel_g5_opt = c_cached.simulate_g5_distribution(
            num_runs=64, base_seed=c_cached.seed, include_telemetry=True
        )
        self.assertEqual(tel_compiled["aggregate_hash"], tel_compiler["aggregate_hash"])
        self.assertEqual(tel_compiled["aggregate_hash"], tel_g5_opt["aggregate_hash"])
        self.assertEqual(tel_compiled["unit_telemetry"], tel_compiler["unit_telemetry"])
        self.assertEqual(tel_compiled["team_telemetry"], tel_compiler["team_telemetry"])
        self.assertEqual(tel_compiled["unit_telemetry"], tel_g5_opt["unit_telemetry"])

        # Damage channel conservation + shield absorption <= shielding applied
        self.assertEqual(len(tel_compiled["unit_telemetry"]), c_cached.unit_count)
        blue_sum = 0.0
        red_sum = 0.0
        for u in tel_compiled["unit_telemetry"]:
            chan_sum = u["phy_dmg_mean"] + u["mag_dmg_mean"] + u["true_dmg_mean"]
            self.assertAlmostEqual(
                chan_sum,
                u["total_dmg_mean"],
                delta=max(1e-2, 1e-4 * u["total_dmg_mean"]),
            )
            self.assertGreaterEqual(u["damage_blocked_mean"], 0.0)
            self.assertGreaterEqual(u["damage_taken_mean"], 0.0)
            self.assertLessEqual(
                u["shield_absorbed_done_mean"], u["shielding_done_mean"] + 1e-2
            )
            self.assertGreaterEqual(u["survival_rate"], 0.0)
            self.assertLessEqual(u["survival_rate"], 1.0)
            self.assertGreaterEqual(u["casts_mean"], 0.0)
            if u["team"] == "Blue":
                blue_sum += u["total_dmg_mean"]
            else:
                red_sum += u["total_dmg_mean"]
        self.assertAlmostEqual(
            tel_compiled["team_telemetry"]["blue"]["total_dmg_mean"],
            blue_sum,
            delta=1e-1,
        )
        self.assertAlmostEqual(
            tel_compiled["team_telemetry"]["red"]["total_dmg_mean"],
            red_sum,
            delta=1e-1,
        )
        self.assertGreater(
            tel_compiled["team_telemetry"]["blue"]["damage_blocked_mean"], 0.0
        )

        # Parallel multi-matchup batch parity (simulate_matchups_batch vs compile_matchups_batch + simulate_compiled_batch)
        batch_res = compiler.simulate_matchups_batch(
            [m4_raw, m5_raw], num_runs=64, base_seed=None, include_telemetry=True
        )
        compiled_list = compiler.compile_matchups_batch([m4_raw, m5_raw])
        compiled_res = tft_py.simulate_compiled_batch(
            compiled_list, num_runs=64, base_seed=None, include_telemetry=True
        )
        self.assertEqual(len(batch_res), 2)
        self.assertEqual(len(compiled_res), 2)
        for i in range(2):
            self.assertEqual(
                batch_res[i]["aggregate_hash"], compiled_res[i]["aggregate_hash"]
            )
            self.assertEqual(
                batch_res[i]["unit_telemetry"], compiled_res[i]["unit_telemetry"]
            )
            self.assertEqual(
                batch_res[i]["team_telemetry"], compiled_res[i]["team_telemetry"]
            )
        self.assertEqual(batch_res[0]["aggregate_hash"], tel_compiled["aggregate_hash"])
        self.assertEqual(batch_res[0]["unit_telemetry"], tel_compiled["unit_telemetry"])

        # skip_errors=True handles malformed entries without aborting valid entries
        mixed = compiler.simulate_matchups_batch(
            [m4_raw, "{not valid json"], num_runs=16, skip_errors=True
        )
        self.assertEqual(len(mixed), 2)
        self.assertTrue(mixed[0]["ok"])
        self.assertFalse(mixed[1]["ok"])
        self.assertIn("error", mixed[1])

    def test_extra_traits_and_calibratable_physics_knobs(self) -> None:
        compiler = tft_py.SeasonCompiler(str(S19_DATA_DIR))
        m4_raw = (S19_MATCHUPS_DIR / "s19_stage4_fullboard.json").read_text(
            encoding="utf-8"
        )
        m4 = json.loads(m4_raw)
        # Attach dynamic extra_traits & match_trait_grants (trait_id -> [champion_id]) + extra_trait_counts
        first_blue = m4["blue"]["units"][0]
        first_blue["extra_traits"] = ["KDA"]
        m4["match_trait_grants"] = {
            "Arcanist": [first_blue["champion_id"]]
        }
        m4["blue"]["extra_trait_counts"] = {"KDA": 1}

        compiled = compiler.compile_matchup_json(json.dumps(m4))
        meta = compiled.units_meta()
        self.assertEqual(len(meta), compiled.unit_count)
        blue0_meta = meta[0]
        self.assertIn("KDA", blue0_meta["traits"])
        self.assertIn("Arcanist", blue0_meta["traits"])

        # Verify default_sim_config_json exposes new calibratable knobs
        cfg = json.loads(tft_py.default_sim_config_json())
        self.assertAlmostEqual(cfg["global_damage_mult"], 1.0, places=6)
        self.assertAlmostEqual(cfg["global_shield_mult"], 1.0, places=6)
        self.assertAlmostEqual(cfg["global_heal_mult"], 1.0, places=6)
        self.assertAlmostEqual(cfg["global_mana_gain_mult"], 1.0, places=6)
        self.assertAlmostEqual(cfg["latent_team_power_sigma"], 0.0, places=6)
        self.assertIs(cfg["require_target_in_range_for_spell"], False)

        # Verify calibratable overrides cleanly change telemetry & stay deterministic
        base_tel = compiled.simulate_telemetry(num_runs=64, base_seed=777)
        ovr_json = json.dumps(
            {
                "global_damage_mult": 1.25,
                "global_shield_mult": 0.6,
                "global_heal_mult": 1.4,
                "non_tank_post_mit_mana": 0.05,
                "min_spell_cast_lock_sec": 0.4,
                "require_target_in_range_for_spell": True,
                "latent_team_power_sigma": 0.12,
            }
        )
        ovr_tel_a = compiled.simulate_telemetry(
            num_runs=64, base_seed=777, config_overrides_json=ovr_json
        )
        ovr_tel_b = compiled.simulate_telemetry(
            num_runs=64, base_seed=777, config_overrides_json=ovr_json
        )
        self.assertEqual(ovr_tel_a["aggregate_hash"], ovr_tel_b["aggregate_hash"])
        self.assertEqual(ovr_tel_a["unit_telemetry"], ovr_tel_b["unit_telemetry"])
        self.assertNotEqual(base_tel["aggregate_hash"], ovr_tel_a["aggregate_hash"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
