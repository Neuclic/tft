"""Comprehensive unit & live `tft_py` integration tests for `autotft_flywheel`
(PLAN_v3.0 §9, §10, §11 Milestone M3).

Run with:
    python -m unittest discover -s E:\\TFT\\python\\autotft_flywheel\\tests -v
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

# Ensure `python/` is importable regardless of current working directory
_PYTHON_ROOT = Path(__file__).resolve().parents[2]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from autotft_flywheel import (
    CombatGroundTruth,
    G5CalibrationReport,
    G5DivergenceTicket,
    ObservedCombatOutcome,
    QuantileSummary,
    SimDistribution,
    TypedResearchMemory,
    UnitFirstCastSim,
    UnitFirstCastTruth,
    apply_switch_value,
    brier_score_3way,
    build_all_9_switch_probes,
    calibrate_all_9_switches,
    clipped_log_likelihood,
    compute_mae,
    compute_quantiles,
    compute_rmse,
    create_ood_perturbed_datapack,
    default_sim_config_overrides,
    detect_divergences,
    evaluate_distribution_against_truth,
    export_dual_track_replay,
    extract_ground_truth_from_replay,
    import_tft_py,
    interval_contains,
    run_g5_gate,
    run_ood_sensitivity_probe,
    wilson_score_interval,
    z_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"


def _has_g5_tft_py() -> bool:
    try:
        mod = import_tft_py()
        return hasattr(mod, "simulate_g5_distribution") and hasattr(
            mod, "default_sim_config_json"
        )
    except Exception:
        return False


def _sample_matchup() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "Unit Test Matchup",
        "patch": "19.1b",
        "seed": 42,
        "stage": 4,
        "sim_config_overrides": None,
        "blue": {
            "player_name": "Blue",
            "augments": ["TFT19_Augment_JeweledLotus"],
            "units": [
                {
                    "champion_id": "TFT19_Garen",
                    "star": 2,
                    "row": 0,
                    "col": 3,
                    "items": ["TFT_Item_WarmogsArmor"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
                {
                    "champion_id": "TFT19_Ahri",
                    "star": 2,
                    "row": 3,
                    "col": 3,
                    "items": ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"],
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
                    "champion_id": "TFT19_Braum",
                    "star": 2,
                    "row": 0,
                    "col": 3,
                    "items": ["TFT_Item_BrambleVest"],
                    "permanent_stacks": 0,
                    "is_player_local_coords": True,
                },
            ],
        },
    }


def _sample_sim_dist(
    *,
    blue_wins: int = 850,
    red_wins: int = 150,
    draws: int = 0,
    duration_mean: float = 12.0,
    blue_hp_mean: float = 1600.0,
    red_hp_mean: float = 180.0,
    ahri_cast_mean: float = 2.8,
) -> SimDistribution:
    total = blue_wins + red_wins + draws
    return SimDistribution(
        blue_wins=blue_wins,
        red_wins=red_wins,
        draws=draws,
        total_runs=total,
        blue_win_rate=blue_wins / total,
        red_win_rate=red_wins / total,
        draw_rate=draws / total,
        elapsed_sec=0.01,
        combats_per_sec=100000.0,
        aggregate_hash=123456789,
        duration=QuantileSummary(
            mean=duration_mean,
            std=0.8,
            p05=duration_mean - 1.2,
            p50=duration_mean,
            p95=duration_mean + 1.2,
        ),
        blue_survivors=QuantileSummary(mean=1.7, std=0.45, p05=0.0, p50=2.0, p95=2.0),
        red_survivors=QuantileSummary(mean=0.15, std=0.35, p05=0.0, p50=0.0, p95=1.0),
        blue_remaining_hp=QuantileSummary(
            mean=blue_hp_mean,
            std=220.0,
            p05=max(0.0, blue_hp_mean - 380.0),
            p50=blue_hp_mean,
            p95=blue_hp_mean + 380.0,
        ),
        red_remaining_hp=QuantileSummary(
            mean=red_hp_mean,
            std=180.0,
            p05=0.0,
            p50=0.0,
            p95=red_hp_mean + 420.0,
        ),
        unit_first_casts=[
            UnitFirstCastSim(
                unit_id=0,
                team="Blue",
                champion_id="TFT19_Garen",
                cast_rate=1.0,
                mean_sec=4.2,
                std_sec=0.2,
                p05_sec=3.9,
                p50_sec=4.2,
                p95_sec=4.5,
            ),
            UnitFirstCastSim(
                unit_id=1,
                team="Blue",
                champion_id="TFT19_Ahri",
                cast_rate=1.0,
                mean_sec=ahri_cast_mean,
                std_sec=0.12,
                p05_sec=ahri_cast_mean - 0.2,
                p50_sec=ahri_cast_mean,
                p95_sec=ahri_cast_mean + 0.2,
            ),
            UnitFirstCastSim(
                unit_id=2,
                team="Red",
                champion_id="TFT19_Braum",
                cast_rate=0.95,
                mean_sec=5.1,
                std_sec=0.25,
                p05_sec=4.7,
                p50_sec=5.1,
                p95_sec=5.5,
            ),
        ],
    )


class _MockCompiledMatchup:
    def __init__(self, matchup: dict[str, Any], outcome_winner: str = "Blue") -> None:
        self._matchup = matchup
        self._winner = outcome_winner

    def replay_json(
        self,
        seed: Optional[int] = None,
        config_overrides_json: Optional[str] = None,
    ) -> str:
        units_meta = []
        uid = 0
        for team_key, team_name in (("blue", "Blue"), ("red", "Red")):
            for u in self._matchup[team_key]["units"]:
                units_meta.append(
                    {
                        "unit_id": uid,
                        "uid": 1000 + uid,
                        "team": team_name,
                        "champion_id": u["champion_id"],
                        "name": u["champion_id"],
                        "star": u["star"],
                        "role": "Tank",
                        "traits": [],
                        "items": list(u.get("items", [])),
                        "max_mana": 60.0,
                        "range_hex": 1,
                    }
                )
                uid += 1
        replay = {
            "schema_version": 1,
            "track_label": "Mock Sim",
            "patch": self._matchup.get("patch", "19.1b"),
            "seed": seed if seed is not None else self._matchup.get("seed", 0),
            "stage": self._matchup.get("stage", 4),
            "dt": 1.0 / 30.0,
            "board": {"rows": 8, "cols": 7},
            "units_meta": units_meta,
            "frames": [
                {
                    "tick": 0,
                    "time_sec": 0.0,
                    "overtime_stacks": 0,
                    "units": [
                        {
                            "id": m["unit_id"],
                            "alive": True,
                            "hp": 1000.0,
                            "mana_lock_timer": 0.0,
                            "casting": False,
                        }
                        for m in units_meta
                    ],
                    "projectiles": [],
                    "zones": [],
                },
                {
                    "tick": 90,
                    "time_sec": 3.0,
                    "overtime_stacks": 0,
                    "units": [
                        {
                            "id": m["unit_id"],
                            "alive": m["team"] == self._winner,
                            "hp": 800.0 if m["team"] == self._winner else 0.0,
                            "mana_lock_timer": 0.5,
                            "casting": True,
                        }
                        for m in units_meta
                    ],
                    "projectiles": [],
                    "zones": [],
                },
            ],
            "events": [],
            "outcome": {
                "winner": self._winner,
                "duration_sec": 10.0,
                "surviving_non_summon_count": [1, 0] if self._winner == "Blue" else [0, 1],
                "outcome_hash": "0x000000000000abcd",
            },
        }
        return json.dumps(replay)


class _MockSimBackend:
    """Deterministic pure-Python mock backend implementing the exact `tft_py` contract."""

    def __init__(
        self,
        *,
        exact_fidelity: bool = True,
        target_config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.exact_fidelity = exact_fidelity
        self.target_config = target_config or default_sim_config_overrides()

    def default_sim_config_json(self) -> str:
        return json.dumps(default_sim_config_overrides())

    def validate_datapack(self, data_dir: str) -> dict[str, Any]:
        approx_champs = 0 if self.exact_fidelity else 3
        exact_champs = 62 - approx_champs
        return {
            "valid": True,
            "set_id": "S19",
            "patch": "19.1b",
            "champion_count": 62,
            "item_count": 60,
            "trait_count": 28,
            "augment_count": 28,
            "has_macro_rules": True,
            "fidelity": {
                "champions": {
                    "exact": exact_champs,
                    "approx": approx_champs,
                    "todo": 0,
                    "total": 62,
                    "exact_ratio": exact_champs / 62.0,
                },
                "items": {"exact": 60, "approx": 0, "todo": 0, "total": 60, "exact_ratio": 1.0},
                "traits": {"exact": 28, "approx": 0, "todo": 0, "total": 28, "exact_ratio": 1.0},
                "augments": {"exact": 28, "approx": 0, "todo": 0, "total": 28, "exact_ratio": 1.0},
                "overall": {
                    "exact": 178 - approx_champs,
                    "approx": approx_champs,
                    "todo": 0,
                    "total": 178,
                    "exact_ratio": (178 - approx_champs) / 178.0,
                },
            },
        }

    def compile_matchup_json(self, data_dir: str, matchup_json: str) -> _MockCompiledMatchup:
        matchup = json.loads(matchup_json)
        is_perturbed = self._is_perturbed_pack(data_dir)
        return _MockCompiledMatchup(matchup, outcome_winner="Red" if is_perturbed else "Blue")

    def _is_perturbed_pack(self, data_dir: str) -> bool:
        champs_p = Path(data_dir) / "champions.json"
        if not champs_p.exists():
            return False
        champs = json.loads(champs_p.read_text(encoding="utf-8"))
        for c in champs:
            if c.get("id") == "TFT19_Ahri" and float(c["stats"]["max_mana"]) > 100.0:
                return True
        return False

    def _config_distance(self, cfg: dict[str, Any]) -> float:
        """Computes smooth positive distance between `cfg` and `self.target_config`."""
        dist = 0.0
        tgt = self.target_config
        if abs(float(cfg.get("dt", tgt["dt"])) - float(tgt["dt"])) > 1e-5:
            dist += 0.35
        dist += abs(
            float(cfg.get("hitbox_tile_switch_progress", tgt["hitbox_tile_switch_progress"]))
            - float(tgt["hitbox_tile_switch_progress"])
        ) * 0.6
        if cfg.get("stat_amp_scope", tgt["stat_amp_scope"]) != tgt["stat_amp_scope"]:
            dist += 0.45
        if cfg.get("range_metric", tgt["range_metric"]) != tgt["range_metric"]:
            dist += 0.40
        if cfg.get("scale_aa_on_as_change", tgt["scale_aa_on_as_change"]) != tgt["scale_aa_on_as_change"]:
            dist += 0.25
        if cfg.get("cast_interrupts_windup", tgt["cast_interrupts_windup"]) != tgt["cast_interrupts_windup"]:
            dist += 0.25
        if cfg.get("mana_on_attack_timing", tgt["mana_on_attack_timing"]) != tgt["mana_on_attack_timing"]:
            dist += 0.30
        if cfg.get("enable_mana_banking", tgt["enable_mana_banking"]) != tgt["enable_mana_banking"]:
            dist += 0.50
        if cfg.get("vuln_mode", tgt["vuln_mode"]) != tgt["vuln_mode"]:
            dist += 0.40
        if cfg.get("true_takes_vulnerable", tgt["true_takes_vulnerable"]) != tgt["true_takes_vulnerable"]:
            dist += 0.40
        c_flags = cfg.get("damage_flags") or {}
        t_flags = tgt["damage_flags"]
        for k, tv in t_flags.items():
            if c_flags.get(k, tv) != tv:
                dist += 0.30
        return dist

    def simulate_g5_distribution(
        self,
        data_dir: str,
        matchup_json: str,
        num_runs: int = 1000,
        base_seed: int = 0,
        config_overrides_json: Optional[str] = None,
    ) -> dict[str, Any]:
        matchup = json.loads(matchup_json)
        cfg = (
            json.loads(config_overrides_json)
            if config_overrides_json
            else default_sim_config_overrides()
        )
        perturbed = self._is_perturbed_pack(data_dir)
        dist_err = self._config_distance(cfg)

        if perturbed:
            blue_wins = 0
            red_wins = num_runs
            dur = 18.5
            blue_hp = 0.0
            red_hp = 2400.0
            cast_shift = 4.0
        else:
            blue_prob = max(0.05, min(0.98, 0.95 - 0.55 * dist_err))
            blue_wins = int(round(num_runs * blue_prob))
            if num_runs == 1:
                blue_wins = 1 if blue_prob >= 0.5 else 0
            red_wins = num_runs - blue_wins
            dur = 11.5 + 1.8 * dist_err
            blue_hp = max(0.0, 1800.0 - 900.0 * dist_err)
            red_hp = 120.0 + 700.0 * dist_err
            cast_shift = 0.9 * dist_err

        unit_casts = []
        uid = 0
        for team_key, team_name in (("blue", "Blue"), ("red", "Red")):
            for u in matchup[team_key]["units"]:
                base_cast = 2.6 + 0.35 * uid + cast_shift
                unit_casts.append(
                    {
                        "unit_id": uid,
                        "team": team_name,
                        "champion_id": u["champion_id"],
                        "cast_rate": 1.0,
                        "mean_sec": base_cast,
                        "std_sec": 0.08,
                        "p05_sec": base_cast - 0.13,
                        "p50_sec": base_cast,
                        "p95_sec": base_cast + 0.13,
                    }
                )
                uid += 1

        return {
            "blue_wins": blue_wins,
            "red_wins": red_wins,
            "draws": 0,
            "total_runs": num_runs,
            "blue_win_rate": blue_wins / num_runs,
            "red_win_rate": red_wins / num_runs,
            "draw_rate": 0.0,
            "elapsed_sec": 0.005,
            "combats_per_sec": 200000.0,
            "aggregate_hash": int(abs(hash((round(dist_err, 5), perturbed, num_runs)))) & ((1 << 63) - 1),
            "duration": {
                "mean": dur,
                "std": 0.5,
                "p05": dur - 0.8,
                "p50": dur,
                "p95": dur + 0.8,
            },
            "blue_survivors": {
                "mean": 0.0 if perturbed else 1.8,
                "std": 0.4,
                "p05": 0.0 if perturbed else 1.0,
                "p50": 0.0 if perturbed else 2.0,
                "p95": 0.0 if perturbed else 2.0,
            },
            "red_survivors": {
                "mean": 2.0 if perturbed else 0.1,
                "std": 0.3,
                "p05": 2.0 if perturbed else 0.0,
                "p50": 2.0 if perturbed else 0.0,
                "p95": 2.0 if perturbed else 1.0,
            },
            "blue_remaining_hp": {
                "mean": blue_hp,
                "std": 150.0,
                "p05": max(0.0, blue_hp - 250.0),
                "p50": blue_hp,
                "p95": blue_hp + 250.0,
            },
            "red_remaining_hp": {
                "mean": red_hp,
                "std": 150.0,
                "p05": max(0.0, red_hp - 250.0),
                "p50": red_hp,
                "p95": red_hp + 250.0,
            },
            "unit_first_casts": unit_casts,
        }


# ---------------------------------------------------------------------------
# 1. Pure-Python Statistical Engine Unit Tests
# ---------------------------------------------------------------------------


class TestStatisticalPrimitives(unittest.TestCase):
    def test_wilson_score_interval_bounds(self) -> None:
        lo0, hi0 = wilson_score_interval(0, 1000)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.003)
        self.assertLess(hi0, 0.005)

        lo1, hi1 = wilson_score_interval(1000, 1000)
        self.assertEqual(hi1, 1.0)
        self.assertGreater(lo1, 0.995)

        lo_mid, hi_mid = wilson_score_interval(500, 1000)
        self.assertAlmostEqual(lo_mid + hi_mid, 1.0, places=6)
        self.assertLess(lo_mid, 0.5)
        self.assertGreater(hi_mid, 0.5)

        self.assertEqual(wilson_score_interval(0, 0), (0.0, 1.0))

    def test_brier_and_log_likelihood(self) -> None:
        self.assertAlmostEqual(brier_score_3way("Blue", 1.0, 0.0, 0.0), 0.0, places=8)
        self.assertAlmostEqual(brier_score_3way("Blue", 0.0, 1.0, 0.0), 2.0, places=8)
        self.assertAlmostEqual(
            brier_score_3way("Draw", 1 / 3, 1 / 3, 1 / 3), 2 / 3, places=6
        )
        self.assertAlmostEqual(clipped_log_likelihood(1.0), 0.0, places=8)
        self.assertAlmostEqual(
            clipped_log_likelihood(0.0, eps=1e-6), math.log(1e-6), places=6
        )

    def test_quantiles_mae_rmse_and_zscore(self) -> None:
        q = compute_quantiles([float(i) for i in range(101)])
        self.assertAlmostEqual(q.mean, 50.0, places=6)
        self.assertAlmostEqual(q.p05, 5.0, places=6)
        self.assertAlmostEqual(q.p50, 50.0, places=6)
        self.assertAlmostEqual(q.p95, 95.0, places=6)
        self.assertTrue(interval_contains(5.0, 5.0, 95.0))
        self.assertTrue(interval_contains(4.95, 5.0, 95.0, margin=0.1))
        self.assertFalse(interval_contains(4.5, 5.0, 95.0, margin=0.1))
        self.assertAlmostEqual(z_score(12.0, 10.0, 0.5), 4.0, places=6)
        self.assertAlmostEqual(compute_mae([-1.0, 3.0]), 2.0, places=6)
        self.assertAlmostEqual(compute_rmse([3.0, 4.0]), math.sqrt(12.5), places=6)


# ---------------------------------------------------------------------------
# 2. TypedResearchMemory Unit Tests
# ---------------------------------------------------------------------------


class TestTypedResearchMemory(unittest.TestCase):
    def test_append_only_chain_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = TypedResearchMemory(tmp)
            e1 = mem.record_patch_audit({"patch": "19.1b", "valid": True})
            e2 = mem.record_locked_config(
                patch="19.1b",
                sim_config_overrides=default_sim_config_overrides(),
                switches_locked_count=9,
            )
            ticket = G5DivergenceTicket(
                ticket_id="G5-TEST-0001",
                created_at="2026-12-08T00:00:00Z",
                combat_id="c1",
                severity="CRITICAL",
                category="winner_ood",
                summary="Test OOD",
                suspected_champions=["TFT19_Ahri"],
                suspected_items=["TFT_Item_BlueBuff"],
                suspected_traits=["KDA"],
                suspected_augments=[],
                observed_metrics={"winner": "Blue"},
                simulated_metrics={"blue_win_rate": 0.0},
                ood_reasons=["Winner OOD"],
            )
            e3 = mem.record_divergence_ticket(ticket, patch="19.1b")

            self.assertEqual([e1.seq, e2.seq, e3.seq], [1, 2, 3])
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            self.assertEqual(e3.prev_hash, e2.entry_hash)

            ok, errs = mem.verify_integrity()
            self.assertTrue(ok, f"Expected intact ledger, got errors: {errs}")

            latest_cfg = mem.get_latest_locked_config(patch="19.1b")
            self.assertIsNotNone(latest_cfg)
            self.assertEqual(latest_cfg["stat_amp_scope"], "TotalIncludingBase")
            self.assertEqual(len(mem.get_open_tickets("19.1b")), 1)
            self.assertTrue(mem.index_path.exists())

            # Tamper with payload on disk -> verify_integrity MUST fail!
            raw_lines = mem.ledger_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(raw_lines[1])
            tampered["payload"]["switches_locked_count"] = 3
            raw_lines[1] = json.dumps(tampered)
            mem.ledger_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

            ok2, errs2 = mem.verify_integrity()
            self.assertFalse(ok2)
            self.assertTrue(any("payload digest mismatch" in e for e in errs2))


# ---------------------------------------------------------------------------
# 3. Alignment Evaluator & OOD Ticket Generation Unit Tests
# ---------------------------------------------------------------------------


class TestAlignmentAndOodTickets(unittest.TestCase):
    def test_clean_aligned_combat_passes_with_zero_tickets(self) -> None:
        truth = CombatGroundTruth(
            combat_id="clean_001",
            game_id=1,
            stage_round="4-1",
            stage=4,
            seed=42,
            matchup=_sample_matchup(),
            observed=ObservedCombatOutcome(
                winner="Blue",
                duration_sec=12.1,
                surviving_non_summon_count=(2, 0),
                blue_remaining_hp=1550.0,
                red_remaining_hp=0.0,
                unit_first_casts=[
                    UnitFirstCastTruth(0, "Blue", "TFT19_Garen", 4.15),
                    UnitFirstCastTruth(1, "Blue", "TFT19_Ahri", 2.82),
                    UnitFirstCastTruth(2, "Red", "TFT19_Braum", 5.05),
                ],
            ),
        )
        ev = evaluate_distribution_against_truth(truth, _sample_sim_dist())
        self.assertTrue(ev.winner_consistent)
        self.assertTrue(ev.duration_within_ci)
        self.assertTrue(ev.survivors_consistent)
        self.assertTrue(ev.remaining_hp_consistent)
        self.assertEqual(ev.first_cast_ci_rate, 1.0)
        self.assertLess(ev.first_cast_mae_sec or 99.0, 0.10)
        self.assertFalse(ev.is_ood)
        self.assertEqual(detect_divergences([ev], data_dir=S19_DATA_DIR), [])

    def test_winner_and_cast_drift_raises_critical_ticket(self) -> None:
        truth = CombatGroundTruth(
            combat_id="buggy_001",
            game_id=2,
            stage_round="4-2",
            stage=4,
            seed=99,
            matchup=_sample_matchup(),
            observed=ObservedCombatOutcome(
                winner="Blue",
                duration_sec=11.0,
                surviving_non_summon_count=(2, 0),
                blue_remaining_hp=1700.0,
                red_remaining_hp=0.0,
                unit_first_casts=[
                    UnitFirstCastTruth(0, "Blue", "TFT19_Garen", 4.1),
                    UnitFirstCastTruth(1, "Blue", "TFT19_Ahri", 2.7),
                ],
            ),
        )
        # Simulated distribution completely flipped (Red 1000/1000) & Ahri casts at 7.5s
        sim_bad = _sample_sim_dist(
            blue_wins=0,
            red_wins=1000,
            duration_mean=17.5,
            blue_hp_mean=0.0,
            red_hp_mean=2100.0,
            ahri_cast_mean=7.5,
        )
        ev = evaluate_distribution_against_truth(truth, sim_bad)
        self.assertFalse(ev.winner_consistent)
        self.assertTrue(ev.is_ood)
        tickets = detect_divergences([ev], data_dir=S19_DATA_DIR)
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0].severity, "CRITICAL")
        self.assertEqual(tickets[0].category, "composite_ood")
        self.assertEqual(tickets[0].suspected_champions[0], "TFT19_Ahri")
        self.assertIn("TFT_Item_BlueBuff", tickets[0].suspected_items)

    def test_systematic_corpus_bias_raises_tier2_champion_ticket(self) -> None:
        # Subtle +0.40s systematic first-cast bias on TFT19_Ahri across 12 combats
        # (not huge enough to trigger single-combat z>=10, yet unmistakable across corpus!)
        evals = []
        for i in range(12):
            truth = CombatGroundTruth(
                combat_id=f"sys_{i:02d}",
                game_id=i,
                stage_round="4-1",
                stage=4,
                seed=200 + i,
                matchup=_sample_matchup(),
                observed=ObservedCombatOutcome(
                    winner="Blue",
                    duration_sec=12.0,
                    surviving_non_summon_count=(2, 0),
                    blue_remaining_hp=1600.0,
                    red_remaining_hp=0.0,
                    unit_first_casts=[
                        UnitFirstCastTruth(0, "Blue", "TFT19_Garen", 4.2),
                        UnitFirstCastTruth(1, "Blue", "TFT19_Ahri", 3.22 + (i % 3) * 0.01),
                        UnitFirstCastTruth(2, "Red", "TFT19_Braum", 5.1),
                    ],
                ),
            )
            evals.append(evaluate_distribution_against_truth(truth, _sample_sim_dist()))

        tickets = detect_divergences(evals, data_dir=S19_DATA_DIR)
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0].category, "first_cast_drift")
        self.assertEqual(tickets[0].suspected_champions, ["TFT19_Ahri"])
        self.assertIn("Systematic", tickets[0].summary)

    def test_extract_ground_truth_from_replay(self) -> None:
        matchup = _sample_matchup()
        replay = json.loads(_MockCompiledMatchup(matchup, "Blue").replay_json(seed=42))
        truth = extract_ground_truth_from_replay(replay, matchup, combat_id="rep_01")
        self.assertEqual(truth.observed.winner, "Blue")
        self.assertAlmostEqual(truth.observed.duration_sec, 10.0, places=4)
        self.assertGreater(truth.observed.blue_remaining_hp, 0.0)
        self.assertEqual(truth.observed.red_remaining_hp, 0.0)
        self.assertEqual(len(truth.observed.unit_first_casts), 3)
        self.assertAlmostEqual(truth.observed.unit_first_casts[0].first_cast_sec or 0.0, 3.0)


# ---------------------------------------------------------------------------
# 4. Probe Structure, Mock 9-Switch Recovery & Mock Gate E2E Tests
# ---------------------------------------------------------------------------


class TestProbesAndMockPipeline(unittest.TestCase):
    def test_all_9_probes_well_formed(self) -> None:
        probes = build_all_9_switch_probes(S19_DATA_DIR)
        self.assertEqual(len(probes), 9)
        self.assertEqual([p.switch_index for p in probes], list(range(1, 10)))

        expected_names = [
            "dt",
            "hitbox_tile_switch_progress",
            "stat_amp_scope",
            "range_metric",
            "aa_cast_timing",
            "enable_mana_banking",
            "vuln_mode",
            "true_takes_vulnerable",
            "damage_flags",
        ]
        self.assertEqual([p.switch_name for p in probes], expected_names)

        # Verify unique coordinates per team on every probe matchup
        for p in probes:
            for m in p.matchups:
                for side in ("blue", "red"):
                    coords = [(u["row"], u["col"]) for u in m[side]["units"]]
                    self.assertEqual(
                        len(coords),
                        len(set(coords)),
                        f"Duplicate unit coords in {p.switch_name} {side}: {coords}",
                    )

    def test_mock_9_switch_calibrator_recovers_hidden_non_default_config(self) -> None:
        hidden = default_sim_config_overrides()
        hidden["hitbox_tile_switch_progress"] = 0.0
        hidden["stat_amp_scope"] = "BonusOnly"
        hidden["mana_on_attack_timing"] = "OnAttackHit"
        hidden["enable_mana_banking"] = False
        hidden["vuln_mode"] = "AdditiveWithDmgAmp"
        hidden["true_takes_vulnerable"] = False
        hidden["damage_flags"]["item_proc_takes_amp"] = True
        hidden["damage_flags"]["shred_applies_on_triggering_hit"] = True

        mock = _MockSimBackend(exact_fidelity=True, target_config=hidden)
        with tempfile.TemporaryDirectory() as tmp:
            out_cfg = Path(tmp) / "calibrated.json"
            report = calibrate_all_9_switches(
                data_dir=S19_DATA_DIR,
                num_runs=200,
                output_config_path=out_cfg,
                target_config_overrides=hidden,
                sim_backend=mock,
            )
            self.assertTrue(report.all_switches_locked)
            self.assertEqual(report.switches_locked_count, 9)
            self.assertTrue(out_cfg.exists())
            cal = report.calibrated_config
            self.assertAlmostEqual(cal["hitbox_tile_switch_progress"], 0.0)
            self.assertEqual(cal["stat_amp_scope"], "BonusOnly")
            self.assertEqual(cal["mana_on_attack_timing"], "OnAttackHit")
            self.assertFalse(cal["enable_mana_banking"])
            self.assertEqual(cal["vuln_mode"], "AdditiveWithDmgAmp")
            self.assertFalse(cal["true_takes_vulnerable"])
            self.assertTrue(cal["damage_flags"]["item_proc_takes_amp"])
            self.assertTrue(cal["damage_flags"]["shred_applies_on_triggering_hit"])

    def test_mock_g5_gate_pass_and_fail_conditions(self) -> None:
        mock_ok = _MockSimBackend(exact_fidelity=True)
        with tempfile.TemporaryDirectory() as tmp:
            bridge_dir = Path(tmp) / "bridge"
            out_dir = Path(tmp) / "report"
            bridge_dir.mkdir(parents=True, exist_ok=True)

            # Write passing 50-game soak report
            (bridge_dir / "bridge_soak_report.json").write_text(
                json.dumps(
                    {
                        "games_completed": 50,
                        "desync_count": 0,
                        "crash_count": 0,
                        "capture_mean_ms": 1.8,
                        "vision_mean_ms": 6.4,
                    }
                ),
                encoding="utf-8",
            )
            # Write clean corpus aligned with mock_ok
            matchup = _sample_matchup()
            corpus = [
                {
                    "combat_id": f"mock_c_{i:03d}",
                    "game_id": i,
                    "stage_round": "4-1",
                    "stage": 4,
                    "seed": 100 + i,
                    "matchup": matchup,
                    "observed": {
                        "winner": "Blue",
                        "duration_sec": 11.5,
                        "surviving_non_summon_count": [2, 0],
                        "blue_remaining_hp": 1800.0,
                        "red_remaining_hp": 120.0,
                        "unit_first_casts": [
                            {"unit_id": 0, "team": "Blue", "champion_id": "TFT19_Garen", "first_cast_sec": 2.6},
                            {"unit_id": 1, "team": "Blue", "champion_id": "TFT19_Ahri", "first_cast_sec": 2.95},
                            {"unit_id": 2, "team": "Red", "champion_id": "TFT19_Braum", "first_cast_sec": 3.30},
                        ],
                    },
                }
                for i in range(5)
            ]
            (bridge_dir / "combat_truth_corpus.json").write_text(
                json.dumps(corpus), encoding="utf-8"
            )

            res = run_g5_gate(
                data_dir=S19_DATA_DIR,
                bridge_dir=bridge_dir,
                out_dir=out_dir,
                num_runs=200,
                calibrated_config_out=out_dir / "g5_calibrated_config.json",
                sim_backend=mock_ok,
            )
            self.assertTrue(res.passed, f"Expected mock G5 gate PASS, checks={[c.to_dict() for c in res.checks]}")
            self.assertEqual(res.clean_ood_ticket_count, 0)
            self.assertGreaterEqual(res.ood_probe_ticket_count, 1)
            self.assertTrue((out_dir / "g5_gate_report.json").exists())
            self.assertTrue((out_dir / "g5_gate_report.md").exists())
            self.assertTrue(res.memory_summary["integrity_ok"])

            # Verify gate FAILS when datapack has approx > 0
            mock_approx = _MockSimBackend(exact_fidelity=False)
            res_fail = run_g5_gate(
                data_dir=S19_DATA_DIR,
                bridge_dir=bridge_dir,
                out_dir=Path(tmp) / "report_fail",
                num_runs=200,
                calibrated_config_out=Path(tmp) / "report_fail" / "g5_calibrated_config.json",
                sim_backend=mock_approx,
            )
            self.assertFalse(res_fail.passed)
            self.assertFalse(res_fail.checks[0].passed)


# ---------------------------------------------------------------------------
# 5. Live Rust `tft_py` 1,000-Seed Integration Tests
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _has_g5_tft_py(),
    "Waiting for @rust-g5 rebuilt tft_py.pyd with simulate_g5_distribution & default_sim_config_json",
)
class TestLiveTftPyG5Integration(unittest.TestCase):
    def test_all_9_probes_compile_and_simulate_live_1000_seeds(self) -> None:
        tft_py = import_tft_py()
        probes = build_all_9_switch_probes(S19_DATA_DIR)
        for p in probes:
            for m in p.matchups:
                dist = tft_py.simulate_g5_distribution(
                    str(S19_DATA_DIR),
                    json.dumps(m),
                    1000,
                    2026,
                    None,
                )
                self.assertEqual(dist["total_runs"], 1000)
                self.assertEqual(
                    dist["blue_wins"] + dist["red_wins"] + dist["draws"], 1000
                )
                self.assertGreater(len(dist["unit_first_casts"]), 0)

    def test_live_9_switch_calibration_locks_all_9(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_cfg = Path(tmp) / "g5_calibrated_config.json"
            report = calibrate_all_9_switches(
                data_dir=S19_DATA_DIR,
                num_runs=1000,
                base_seed=20260,
                output_config_path=out_cfg,
            )
            self.assertTrue(report.all_switches_locked)
            self.assertEqual(report.switches_locked_count, 9)
            self.assertTrue(out_cfg.exists())

            # Verify calibrated config is directly accepted by Rust `tft_py`
            tft_py = import_tft_py()
            probe_m = build_all_9_switch_probes(S19_DATA_DIR)[0].matchups[0]
            dist = tft_py.simulate_g5_distribution(
                str(S19_DATA_DIR),
                json.dumps(probe_m),
                1000,
                42,
                out_cfg.read_text(encoding="utf-8"),
            )
            self.assertEqual(dist["total_runs"], 1000)

            # Verify strong empirical discrimination on key physics probes
            by_name = {s.switch_name: s for s in report.switches}
            for key in (
                "hitbox_tile_switch_progress",
                "stat_amp_scope",
                "range_metric",
                "aa_cast_timing",
                "enable_mana_banking",
                "vuln_mode",
                "true_takes_vulnerable",
                "damage_flags",
            ):
                self.assertGreater(
                    by_name[key].discriminative_signal,
                    0.0,
                    f"Switch {key} probe did not produce nonzero physical discrimination!",
                )

    def test_live_calibrator_recovers_non_default_switches(self) -> None:
        hidden = default_sim_config_overrides()
        hidden["hitbox_tile_switch_progress"] = 0.0
        hidden["stat_amp_scope"] = "BonusOnly"
        hidden["mana_on_attack_timing"] = "OnAttackHit"
        hidden["enable_mana_banking"] = False
        hidden["true_takes_vulnerable"] = False

        report = calibrate_all_9_switches(
            data_dir=S19_DATA_DIR,
            num_runs=500,
            base_seed=30300,
            target_config_overrides=hidden,
        )
        cal = report.calibrated_config
        self.assertAlmostEqual(cal["hitbox_tile_switch_progress"], 0.0, places=3)
        self.assertEqual(cal["stat_amp_scope"], "BonusOnly")
        self.assertEqual(cal["mana_on_attack_timing"], "OnAttackHit")
        self.assertFalse(cal["enable_mana_banking"])
        self.assertFalse(cal["true_takes_vulnerable"])

    def test_live_ood_sensitivity_probe_catches_injected_bug_and_exports_dual_track(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec, evals, tickets, replay_paths = run_ood_sensitivity_probe(
                data_dir=S19_DATA_DIR,
                config_overrides=default_sim_config_overrides(),
                num_runs=1000,
                base_seed=77000,
                dual_track_out_dir=tmp,
            )
            self.assertGreaterEqual(len(tickets), 1, "OOD probe must catch Ahri/Garen corruption!")
            self.assertIn("TFT19_Ahri", tickets[0].suspected_champions)
            self.assertIn("ood_track_a_sim", replay_paths)
            self.assertIn("ood_track_b_visual", replay_paths)
            track_a = json.loads(Path(replay_paths["ood_track_a_sim"]).read_text(encoding="utf-8"))
            track_b = json.loads(Path(replay_paths["ood_track_b_visual"]).read_text(encoding="utf-8"))
            self.assertEqual(track_a["schema_version"], 1)
            self.assertEqual(track_b["schema_version"], 1)
            self.assertGreater(len(track_a["frames"]), 1)
            self.assertGreater(len(track_b["frames"]), 1)

    def test_live_g5_gate_cli_end_to_end_on_s19_canonical_matchups(self) -> None:
        from autotft_flywheel.g5_gate import main as g5_gate_main

        tft_py = import_tft_py()
        matchup_files = sorted((S19_DATA_DIR / "matchups").glob("*.json"))
        self.assertGreaterEqual(len(matchup_files), 4)

        with tempfile.TemporaryDirectory() as tmp:
            bridge_dir = Path(tmp) / "bridge"
            out_dir = Path(tmp) / "g5_report"
            bridge_dir.mkdir(parents=True, exist_ok=True)

            # Build real exact combat ground truths from the 4 canonical S19 matchups via replay_json
            corpus: list[dict[str, Any]] = []
            for idx, mpath in enumerate(matchup_files):
                m_dict = json.loads(mpath.read_text(encoding="utf-8"))
                compiled = tft_py.compile_matchup_json(str(S19_DATA_DIR), json.dumps(m_dict))
                replay = json.loads(compiled.replay_json(seed=int(m_dict["seed"])))
                truth = extract_ground_truth_from_replay(
                    replay=replay,
                    matchup=m_dict,
                    combat_id=f"canonical_{idx:02d}_{mpath.stem}",
                    game_id=idx,
                    stage_round=f"{m_dict.get('stage', 4)}-1",
                )
                corpus.append(truth.to_dict())

            (bridge_dir / "combat_truth_corpus.json").write_text(
                json.dumps(corpus), encoding="utf-8"
            )
            (bridge_dir / "bridge_soak_report.json").write_text(
                json.dumps(
                    {
                        "games_completed": 50,
                        "desync_count": 0,
                        "crash_count": 0,
                        "capture_mean_ms": 1.5,
                        "vision_mean_ms": 6.0,
                    }
                ),
                encoding="utf-8",
            )

            cal_out = Path(tmp) / "g5_calibrated_config.json"
            exit_code = g5_gate_main(
                [
                    "--data-dir",
                    str(S19_DATA_DIR),
                    "--bridge-dir",
                    str(bridge_dir),
                    "--num-runs",
                    "1000",
                    "--out-dir",
                    str(out_dir),
                    "--calibrated-config-out",
                    str(cal_out),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(cal_out.exists())
            self.assertTrue((out_dir / "g5_gate_report.json").exists())
            self.assertTrue((out_dir / "g5_gate_report.md").exists())
            report = json.loads((out_dir / "g5_gate_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["clean_ood_ticket_count"], 0)
            self.assertGreaterEqual(report["ood_probe_ticket_count"], 1)
            self.assertGreaterEqual(report["winner_ci_consistency"], 0.90)
            self.assertGreaterEqual(report["first_cast_ci_consistency"], 0.90)
            self.assertLessEqual(report["first_cast_mae_sec"], 0.15)
            self.assertTrue(report["memory_summary"]["integrity_ok"])
            self.assertIn("clean_track_a_sim", report["dual_track_replay_paths"])
            self.assertIn("clean_track_b_visual", report["dual_track_replay_paths"])
            self.assertIn("ood_track_a_sim", report["dual_track_replay_paths"])
            self.assertIn("ood_track_b_visual", report["dual_track_replay_paths"])


if __name__ == "__main__":
    unittest.main()
