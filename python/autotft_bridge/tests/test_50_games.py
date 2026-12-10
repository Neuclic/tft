"""End-to-end GUI bridge lifecycle and 50-game automated soak acceptance tests (`PLAN_v3.0.md` §8, §11 M3)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = REPO_ROOT / "python"
TFT_PY_DIR = REPO_ROOT / "crates" / "tft-py" / "python"
S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"

for _p in (str(PYTHON_DIR), str(TFT_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tft_py  # noqa: E402
from autotft_bridge.contracts import (  # noqa: E402
    ApplyItemOrConsumableAction,
    BoardUnitView,
    ItemSlotView,
    ModalChoiceView,
    PickModalChoiceAction,
    PlayerViewObservation,
    blue_tile_id,
)
from autotft_bridge.heuristic_bot import HeuristicS19Bot  # noqa: E402
from autotft_bridge.layout_1080p import render_observation_frame  # noqa: E402
from autotft_bridge.recorder import CombatTruthCollector  # noqa: E402
from autotft_bridge.runner import run_single_game, run_soak_suite  # noqa: E402
from autotft_bridge.virtual_client import VirtualTftClient  # noqa: E402
from autotft_bridge.vision import AnchoredVisionParser  # noqa: E402


class TestBridgeSimAnd50GameSoak(unittest.TestCase):
    def test_virtual_client_incremental_render_matches_full_renderer(self) -> None:
        """Verify VirtualTftClient dirty-ROI renderer parses identically to full render_observation_frame."""
        client = VirtualTftClient(
            seed=4242,
            data_dir=S19_DATA_DIR,
            swallowed_click_rate=0.0,
            occlusion_frame_rate=0.0,
            carousel_snipe_enabled=False,
        )
        parser = AnchoredVisionParser(registry=client.registry)

        # Carousel opening frame
        fb0 = client.capture()
        obs0 = parser.parse(fb0)
        self.assertEqual(obs0.phase, "carousel")
        self.assertEqual(client.audit_observation_consistency(obs0), [])

        # Complete carousel quickly via GUI right-click directly on entity 0
        ent0 = obs0.carousel_entities[0]
        for _ in range(40):
            client.click(int(round(ent0.x)), int(round(ent0.y)), button="right")
            fb = client.capture()
            obs = parser.parse(fb)
            self.assertEqual(client.audit_observation_consistency(obs), [])
            if obs.phase != "carousel":
                break
            if obs.carousel_entities:
                ent0 = obs.carousel_entities[0]

        self.assertEqual(obs.phase, "prep")
        # Compare incremental frame buffer vs fresh full render_observation_frame
        full_fb = render_observation_frame(obs, client.registry)
        obs_from_full = parser.parse(full_fb)
        self.assertEqual(obs.stage_round, obs_from_full.stage_round)
        self.assertEqual(obs.gold, obs_from_full.gold)
        self.assertEqual(obs.level, obs_from_full.level)
        self.assertEqual(len(obs.board), len(obs_from_full.board))
        self.assertEqual(len(obs.bench), len(obs_from_full.bench))
        self.assertEqual(len(obs.loot_orbs), len(obs_from_full.loot_orbs))

    def test_heuristic_bot_modal_and_unique_item_legality(self) -> None:
        """Verify HeuristicS19Bot picks augments & respects unique item constraints."""
        bot = HeuristicS19Bot(data_dir=S19_DATA_DIR)

        # 1. Modal priority test
        modal_obs = PlayerViewObservation(
            phase="prep",
            stage_round="2-1",
            stage=2,
            round_num=1,
            prep_remaining_sec=28.0,
            gold=10,
            level=3,
            xp_to_next=4,
            streak=0,
            hp=100,
            free_rerolls=0,
            shop_locked=False,
            shop=[],
            board=[BoardUnitView(0, "TFT19_Garen", 1, 4, 3, [])],
            bench=[],
            items=[],
            modal_choices=[
                ModalChoiceView(0, "augment", "TFT19_Augment_Recombobulator", "Recombobulator"),
                ModalChoiceView(1, "augment", "TFT19_Augment_JeweledLotusPrismatic", "Jeweled Lotus III"),
                ModalChoiceView(2, "augment", "TFT19_Augment_PandorasBench", "Pandora's Bench"),
            ],
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits={},
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=1.0,
        )
        act = bot.next_prep_action(modal_obs)
        self.assertIsInstance(act, PickModalChoiceAction)
        self.assertEqual(act.index, 1)

        # 2. Unique item constraint: unit already holds SunfireCape (unique=True) + ChainVest,
        # inventory has GiantsBelt (which would craft a duplicate SunfireCape!) -> must NOT apply!
        unique_obs = PlayerViewObservation(
            phase="prep",
            stage_round="3-1",
            stage=3,
            round_num=1,
            prep_remaining_sec=25.0,
            gold=0,
            level=1,
            xp_to_next=10,
            streak=0,
            hp=90,
            free_rerolls=0,
            shop_locked=False,
            shop=[],
            board=[
                BoardUnitView(
                    0,
                    "TFT19_Garen",
                    2,
                    4,
                    3,
                    ["TFT_Item_SunfireCape", "TFT_Item_ChainVest"],
                )
            ],
            bench=[],
            items=[ItemSlotView(0, "TFT_Item_GiantsBelt")],
            modal_choices=[],
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits={},
            placement_if_done=None,
            frame_seq=2,
            timestamp_monotonic=2.0,
        )
        act2 = bot.next_prep_action(unique_obs)
        self.assertNotIsInstance(act2, ApplyItemOrConsumableAction)

        # 3. Carousel scorer returns higher score for completed/synergistic items
        scorer = bot.make_carousel_scorer(unique_obs)
        s_comp = scorer("TFT_Item_BFSword", "TFT19_Ahri")
        s_done = scorer("TFT_Item_RabadonsDeathcap", "TFT19_Ahri")
        self.assertGreater(s_done, s_comp)

    def test_single_game_full_lifecycle_with_fault_injection(self) -> None:
        """Full 1-game lifecycle: carousels, augments, PvE orbs, Auto-Scout, PvP truth, 0 desyncs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            collector = CombatTruthCollector(tmp_dir, data_dir=S19_DATA_DIR)
            gres = run_single_game(
                game_id=0,
                seed=202601,
                out_dir=tmp_dir,
                truth_collector=collector,
                data_dir=S19_DATA_DIR,
                swallowed_click_rate=0.08,
                occlusion_frame_rate=0.04,
                carousel_snipe_enabled=True,
                combat_keyframe_stride=15,
                write_trajectory=True,
            )

            self.assertIsNone(gres.error, f"Game crashed: {gres.error}")
            self.assertTrue(gres.completed, "Single game did not complete cleanly")
            self.assertIn(gres.placement, range(1, 9))
            self.assertEqual(gres.audit_mismatches, [], f"Desyncs: {gres.audit_mismatches[:5]}")
            self.assertEqual(gres.fsm_desyncs, 0)
            self.assertEqual(gres.actions_failed, 0)
            self.assertGreater(gres.actions_verified, 30)
            self.assertGreater(gres.faults_swallowed_clicks, 0)
            self.assertGreater(gres.retries_recovered, 0)
            self.assertGreater(gres.faults_occlusion_frames, 0)
            self.assertGreaterEqual(gres.carousels_played, 2)
            self.assertGreater(gres.scouts_run, 3)
            self.assertEqual(gres.scout_returned_home_ok, gres.scouts_run)
            self.assertGreater(gres.combats_recorded, 5)
            self.assertGreater(gres.first_casts_observed, 10)
            if gres.carousel_retarget_latencies_ms:
                self.assertLess(max(gres.carousel_retarget_latencies_ms), 50.0)

            # Verify JSONL trajectory integrity
            traj_path = tmp_dir / "trajectories" / "game_0000.jsonl"
            self.assertTrue(traj_path.is_file())
            record_types = set()
            for line in traj_path.read_text(encoding="utf-8").splitlines():
                obj = json.loads(line)
                record_types.add(obj["record_type"])
            self.assertTrue({"prep_step", "auto_scout", "carousel", "combat", "game_end"}.issubset(record_types))

            # Verify every recorded combat compiles cleanly via tft_py and has valid Track B replay
            corpus_path = collector.write_corpus()
            corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
            self.assertEqual(corpus["total_combats"], gres.combats_recorded)
            for rec in corpus["combats"]:
                compiled = tft_py.compile_matchup_json(str(S19_DATA_DIR), json.dumps(rec["matchup"]))
                self.assertGreater(compiled.unit_count, 0)
                obs = rec["observed"]
                self.assertIn(obs["winner"], ("Blue", "Red", "Draw"))
                self.assertGreaterEqual(obs["duration_sec"], 0.0)
                self.assertEqual(len(obs["surviving_non_summon_count"]), 2)

                # Verify individual combat JSON includes Track B ReplayRecording
                indiv_path = tmp_dir / "combat_truth" / f"{rec['combat_id']}.json"
                indiv = json.loads(indiv_path.read_text(encoding="utf-8"))
                tb = indiv["visual_replay_track_b"]
                self.assertEqual(tb["schema_version"], 1)
                self.assertEqual(tb["board"], {"rows": 8, "cols": 7})
                self.assertGreater(len(tb["units_meta"]), 0)
                self.assertGreater(len(tb["frames"]), 0)

    def test_50_game_soak_acceptance_gate(self) -> None:
        """M3 Acceptance Gate: 50 consecutive 8-player games, 0 desyncs, 0 crashes, valid combat truth."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            report = run_soak_suite(
                num_games=50,
                out_dir=tmp_dir,
                base_seed=2026,
                data_dir=S19_DATA_DIR,
                swallowed_click_rate=0.08,
                occlusion_frame_rate=0.04,
                carousel_snipe_enabled=True,
                combat_keyframe_stride=30,
                write_trajectories=True,
                verbose=False,
            )

            self.assertTrue(
                report["passed"],
                f"50-game soak failed: desyncs={report['desync_count']}, "
                f"crashes={report['crash_count']}, errors={report['errors'][:5]}, "
                f"mismatches={report['sample_mismatches'][:5]}",
            )
            self.assertEqual(report["games_completed"], 50)
            self.assertEqual(report["crash_count"], 0)
            self.assertEqual(report["deadlock_count"], 0)
            self.assertEqual(report["desync_count"], 0)
            self.assertEqual(report["audit_mismatch_count"], 0)
            self.assertEqual(report["fsm_desync_count"], 0)

            # Latency budgets (PLAN §8.2: capture <5ms, vision <15ms)
            self.assertLess(report["capture_mean_ms"], 5.0)
            self.assertLess(report["vision_mean_ms"], 15.0)

            # Fault injection genuinely exercised & recovered
            fi = report["fault_injection"]
            self.assertGreater(fi["faults_swallowed_clicks"], 100)
            self.assertGreater(fi["faults_occlusion_frames"], 50)
            self.assertGreater(fi["carousel_snipes_triggered"], 10)
            self.assertGreaterEqual(fi["retry_recovery_rate"], 0.99)
            self.assertGreater(report["fsm_stats"]["retries_recovered"], 100)
            self.assertEqual(report["fsm_stats"]["actions_failed_after_retries"], 0)

            # Carousel reflex & AutoScout budgets
            self.assertGreater(report["carousel_stats"]["retarget_count"], 0)
            self.assertLess(report["carousel_stats"]["retarget_max_ms"], 50.0)
            self.assertEqual(report["auto_scout_stats"]["returned_home_rate"], 1.0)
            self.assertLess(report["auto_scout_stats"]["scout_max_ms"], 1500.0)

            # Combat truth corpus & dual-track sample verification
            corpus_path = Path(report["combat_truth_stats"]["corpus_path"])
            self.assertTrue(corpus_path.is_file())
            corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(corpus["total_combats"], 400)

            # Spot-check 25 diverse combats across the 50-game corpus compile cleanly in Rust tft_py
            step = max(1, len(corpus["combats"]) // 25)
            for rec in corpus["combats"][::step][:25]:
                compiled = tft_py.compile_matchup_json(str(S19_DATA_DIR), json.dumps(rec["matchup"]))
                self.assertGreater(compiled.unit_count, 0)

            track_a = Path(report["combat_truth_stats"]["dual_track_track_a"])
            track_b = Path(report["combat_truth_stats"]["dual_track_track_b"])
            self.assertTrue(track_a.is_file())
            self.assertTrue(track_b.is_file())
            ta_json = json.loads(track_a.read_text(encoding="utf-8"))
            tb_json = json.loads(track_b.read_text(encoding="utf-8"))
            self.assertEqual(ta_json["outcome"]["winner"], tb_json["outcome"]["winner"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
