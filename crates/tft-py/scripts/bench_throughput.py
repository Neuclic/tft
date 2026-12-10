"""Multi-core throughput benchmark for `tft_py` across compiled S19 & synthetic matchups
(M2 gate: `simulate_batch` >= 100,000 combats/sec).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CRATE_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXT_DIR = CRATE_DIR / "python"
REPO_ROOT = CRATE_DIR.parent.parent
DEFAULT_S19_DIR = REPO_ROOT / "data" / "s19_19.1b"

if str(PYTHON_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_EXT_DIR))

import tft_py  # noqa: E402

M2_GATE_COMBATS_PER_SEC = 100_000.0


def _s19_stage2_2v2_json() -> str:
    return json.dumps(
        {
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
    )


def _s19_stage3_4v4_json() -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "name": "S19 Stage 3 Clash (4v4)",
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
    )


def _print_result(label: str, res: dict, show_gate: bool = True) -> None:
    total = max(1, res["total_runs"])
    blue_pct = 100.0 * res["blue_wins"] / total
    red_pct = 100.0 * res["red_wins"] / total
    draw_pct = 100.0 * res["draws"] / total
    if show_gate:
        tag = "PASS" if res["combats_per_sec"] >= M2_GATE_COMBATS_PER_SEC else "INFO"
    else:
        tag = "INFO"
    print(
        f"{label:<32} | {res['total_runs']:>9,} runs | {res['elapsed_sec']:>7.3f}s | "
        f"{res['combats_per_sec']:>11,.1f} combats/s | avg {res['avg_duration_sec']:>5.2f}s | "
        f"B/R/D {blue_pct:4.1f}%/{red_pct:4.1f}%/{draw_pct:3.1f}% | "
        f"hash 0x{res['aggregate_hash']:016x} | [{tag}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark tft_py multi-core Rayon combat throughput."
    )
    parser.add_argument("--runs", type=int, default=200_000, help="Combats for fast/early-mid cases")
    parser.add_argument(
        "--fullboard-runs",
        type=int,
        default=25_000,
        help="Combats per official late-game S19 matchup file",
    )
    parser.add_argument("--warmup", type=int, default=10_000, help="Warmup combats")
    parser.add_argument("--units-per-side", type=int, default=4, help="Synthetic units per side")
    parser.add_argument("--seed", type=int, default=20260401, help="Base deterministic seed")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run a synthetic board-size sweep (2v2, 4v4, 6v6, 8v8)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_S19_DIR),
        help="Season data pack dir",
    )
    parser.add_argument(
        "--matchup",
        type=str,
        default=None,
        help="Single matchup JSON path to benchmark via simulate_batch",
    )
    args = parser.parse_args()

    print(
        f"tft_py v{tft_py.version()} | OS CPUs={os.cpu_count()} | "
        f"Rayon threads={tft_py.thread_count()} | M2 Gate >= {M2_GATE_COMBATS_PER_SEC:,.0f} combats/s"
    )
    print("-" * 132)

    if args.matchup:
        compiled = tft_py.compile_matchup(args.data_dir, args.matchup)
        if args.warmup > 0:
            tft_py.simulate_batch(compiled, min(args.warmup, args.runs), base_seed=0)
        res = tft_py.simulate_batch(compiled, args.runs, base_seed=args.seed)
        _print_result(f"compiled:{Path(args.matchup).stem}", res)
        return 0 if res["combats_per_sec"] >= M2_GATE_COMBATS_PER_SEC else 1

    if args.sweep:
        if args.warmup > 0:
            tft_py.benchmark_synthetic(args.warmup, base_seed=0, units_per_side=4)
        peak = 0.0
        for ups in (2, 4, 6, 8):
            res = tft_py.benchmark_synthetic(args.runs, base_seed=args.seed, units_per_side=ups)
            peak = max(peak, res["combats_per_sec"])
            _print_result(f"synthetic {ups}v{ups}", res)
        return 0 if peak >= M2_GATE_COMBATS_PER_SEC else 1

    # Default comprehensive M2 suite: compiled S19 2v2 & 4v4 + synthetic 4v4 + all 4 S19 matchups
    data_dir = Path(args.data_dir)
    peak_simulate_batch = 0.0

    # 1. Compiled S19 early-game 2v2
    c2 = tft_py.compile_matchup_json(str(data_dir), _s19_stage2_2v2_json())
    if args.warmup > 0:
        tft_py.simulate_batch(c2, args.warmup, base_seed=0)
    r_c2 = tft_py.simulate_batch(c2, args.runs, base_seed=args.seed)
    peak_simulate_batch = max(peak_simulate_batch, r_c2["combats_per_sec"])
    _print_result("S19 compiled 2v2 (Stage 2-1)", r_c2)

    # 2. Compiled S19 mid-game 4v4
    c4 = tft_py.compile_matchup_json(str(data_dir), _s19_stage3_4v4_json())
    r_c4 = tft_py.simulate_batch(c4, args.runs, base_seed=args.seed)
    peak_simulate_batch = max(peak_simulate_batch, r_c4["combats_per_sec"])
    _print_result("S19 compiled 4v4 (Stage 3-1)", r_c4)

    # 3. Synthetic 4v4
    r_s4 = tft_py.benchmark_synthetic(args.runs, base_seed=args.seed, units_per_side=args.units_per_side)
    _print_result(f"synthetic {args.units_per_side}v{args.units_per_side} (calibrated)", r_s4)

    # 4. Official S19 late-game & stress matchup files
    matchups_dir = data_dir / "matchups"
    official = [
        ("s19_overtime_tank_clash.json", "S19 4v4 3* overtime clash"),
        ("s19_mirror_determinism.json", "S19 6v6 mirror determinism"),
        ("s19_stage4_fullboard.json", "S19 8v8 stage4 fullboard"),
        ("s19_stage5_lategame_5cost.json", "S19 9v9 stage5 5-cost"),
    ]
    for filename, label in official:
        mpath = matchups_dir / filename
        if mpath.is_file():
            comp = tft_py.compile_matchup(str(data_dir), str(mpath))
            res = tft_py.simulate_batch(comp, args.fullboard_runs, base_seed=args.seed)
            peak_simulate_batch = max(peak_simulate_batch, res["combats_per_sec"])
            _print_result(label, res, show_gate=False)

    print("-" * 132)
    gate_ok = peak_simulate_batch >= M2_GATE_COMBATS_PER_SEC
    print(
        f"Peak simulate_batch throughput: {peak_simulate_batch:,.1f} combats/sec -> "
        f"M2 Gate (>= {M2_GATE_COMBATS_PER_SEC:,.0f} combats/s): {'PASS' if gate_ok else 'FAIL'}"
    )
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
