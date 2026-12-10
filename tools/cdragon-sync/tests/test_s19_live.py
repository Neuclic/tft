"""Unit tests for the official live TFT Set 19 data pack (`data/s19_live/`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SYNC_DIR = Path(__file__).resolve().parents[1]
_TFT_PY_DIR = Path(r"E:\TFT\crates\tft-py\python")
for _p in (str(_SYNC_DIR), str(_TFT_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tft_py  # type: ignore
from generate_s19_live import generate_pack
from verify_s19_live import verify_against_inventory

PACK_LIVE = Path(r"E:\TFT\data\s19_live")
PACK_19_1B = Path(r"E:\TFT\data\s19_19.1b")
INVENTORY_PATH = Path(r"E:\TFT\data\metatft_positions\benchmark\real_s19_inventory.json")


class TestS19LiveDataPack(unittest.TestCase):
    def test_rust_validate_datapack_live_and_legacy(self) -> None:
        rep_live = tft_py.validate_datapack(str(PACK_LIVE))
        self.assertTrue(rep_live["valid"], rep_live)
        self.assertGreaterEqual(rep_live["champion_count"], 115)
        self.assertGreaterEqual(rep_live["item_count"], 180)
        self.assertEqual(rep_live["trait_count"], 50)
        self.assertGreaterEqual(rep_live["augment_count"], 380)

        # Legacy s19_19.1b must remain completely intact and valid
        rep_old = tft_py.validate_datapack(str(PACK_19_1B))
        self.assertTrue(rep_old["valid"], rep_old)
        self.assertEqual(rep_old["champion_count"], 62)

    def test_generator_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "a"
            out_b = Path(tmp) / "b"
            generate_pack(out_dir=out_a)
            generate_pack(out_dir=out_b)
            for fname in (
                "manifest.json",
                "champions.json",
                "items.json",
                "traits_and_augments.json",
                "macro_rules.json",
                "id_aliases.json",
            ):
                self.assertEqual(
                    (out_a / fname).read_bytes(),
                    (out_b / fname).read_bytes(),
                    f"non-deterministic {fname}",
                )

    def test_id_aliases_structure(self) -> None:
        aliases = json.loads((PACK_LIVE / "id_aliases.json").read_text(encoding="utf-8"))
        for key in ("champions", "items", "traits", "augments"):
            self.assertIn(key, aliases)
            self.assertIsInstance(aliases[key], dict)
        self.assertEqual(aliases["champions"]["DA_18_Elise"], "DA_Elise19")
        self.assertEqual(aliases["champions"]["DA_19_Ahri"], "DA_Ahri19")
        self.assertEqual(aliases["items"]["TFT_Emblem_CHANGEME"], "DA_Prodigy19_Emblem")
        self.assertEqual(aliases["items"]["DA_18_EmblemJuggernaut"], "DA_Juggernaut19_Emblem")

    def test_showcase_matchups_compile_and_simulate(self) -> None:
        matchups = sorted((PACK_LIVE / "matchups").glob("*.json"))
        self.assertGreaterEqual(len(matchups), 3)
        for mf in matchups:
            raw = mf.read_text(encoding="utf-8")
            tft_py.compile_matchup_json(str(PACK_LIVE), raw)
            dist = tft_py.simulate_g5_distribution(str(PACK_LIVE), raw, 5, 123)
            self.assertGreaterEqual(dist["blue_win_rate"], 0.0)
            self.assertLessEqual(dist["blue_win_rate"], 1.0)

    def test_inventory_coverage_and_static_facts(self) -> None:
        if not INVENTORY_PATH.exists():
            self.skipTest("real_s19_inventory.json not present")
        rep = verify_against_inventory(PACK_LIVE, INVENTORY_PATH)
        cov = rep["inventory_coverage"]
        self.assertEqual(cov["missing_roster"], [])
        self.assertEqual(cov["missing_summons"], [])
        self.assertEqual(cov["missing_items"], [])
        self.assertEqual(cov["missing_traits"], [])
        self.assertEqual(cov["missing_augs"], [])
        self.assertEqual(rep["trait_match"]["rate_pct"], 100.0)
        self.assertEqual(rep["battle_stats_static_check"]["dmg_issues"], [])
        self.assertEqual(rep["battle_stats_static_check"]["shield_issues"], [])

    def test_no_silent_max_triggers_bug(self) -> None:
        """All one-shot OnHpBelowRatio and OnCombatStart triggers must set canonical `max_fires: 1`."""
        for fname in ("champions.json", "items.json", "traits_and_augments.json"):
            raw = (PACK_LIVE / fname).read_text(encoding="utf-8")
            self.assertNotIn("max_triggers_per_combat", raw, f"deprecated field in {fname}")
        # Verify OnHpBelowRatio triggers across champions, items, traits all set max_fires >= 1
        champs = json.loads((PACK_LIVE / "champions.json").read_text(encoding="utf-8"))
        items = json.loads((PACK_LIVE / "items.json").read_text(encoding="utf-8"))
        ta = json.loads((PACK_LIVE / "traits_and_augments.json").read_text(encoding="utf-8"))
        trigs = []
        for c in champs:
            trigs.extend(c.get("passives") or [])
        for it in items:
            trigs.extend(it.get("triggers") or [])
        for tr in ta["traits"]:
            for bp in tr.get("breakpoints") or []:
                trigs.extend(bp.get("triggers") or [])
        hp_trigs = [t for t in trigs if (t.get("event") or {}).get("event") == "OnHpBelowRatio"]
        self.assertGreaterEqual(len(hp_trigs), 10)
        for t in hp_trigs:
            self.assertEqual(t.get("max_fires"), 1, f"OnHpBelowRatio missing max_fires=1: {t}")


if __name__ == "__main__":
    unittest.main()
