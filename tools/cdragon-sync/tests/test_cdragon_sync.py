"""Automated unittest suite for cdragon-sync extraction, patch diffing, and S19 data pack integrity."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from itertools import combinations_with_replacement
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOL_DIR.parents[1]
S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "cdragon_s19_sample.json"

if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import diff_patch
import generate_s19_pack
import sync_cdragon
from schema_contract import BASE_COMPONENT_IDS, ROLES, validate_datapack


class TestCDragonSync(unittest.TestCase):
    """Tests CommunityDragon offline/overlay/fallback extraction."""

    def test_offline_extraction_from_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "extracted"
            rc = sync_cdragon.main(
                [
                    "--input",
                    str(FIXTURE_PATH),
                    "--set",
                    "19",
                    "--patch",
                    "19.1b",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            audit = validate_datapack(out_dir)
            self.assertEqual(audit.errors, [])
            self.assertEqual(audit.champions.total, 4)
            self.assertEqual(audit.traits.total, 6)
            self.assertEqual(audit.augments.total, 2)
            self.assertEqual(audit.unlockable_count, 1)

            champs = {
                c["id"]: c
                for c in json.loads((out_dir / "champions.json").read_text(encoding="utf-8"))
            }
            # Verify 1-indexed CDragon variable extraction & missile speed / windup extraction
            ahri = champs["TFT19_Ahri"]
            self.assertEqual(ahri["role"], "Caster")
            self.assertEqual(ahri["fidelity"], "approx")
            self.assertEqual(ahri["spell"]["vars"]["damage"], [320.0, 480.0, 1080.0])
            self.assertEqual(ahri["spell"]["vars"]["stun_duration"], [1.0, 1.0, 2.0])
            self.assertAlmostEqual(ahri["stats"]["attack_windup_ratio"], 0.28, places=3)
            self.assertAlmostEqual(ahri["stats"]["aa_projectile_speed_hex"], 12.0, places=2)
            self.assertEqual(ahri["spell"]["steps"][0]["op"], "SpawnProjectile")
            self.assertEqual(ahri["spell"]["steps"][1]["op"], "ApplyBuff")
            self.assertEqual(ahri["spell"]["steps"][1]["policy"], {"policy": "CrowdControlEnvelope"})

            # Verify unparsed champion falls back safely to todo with valid draft step
            draft = champs["TFT19_DraftUnit"]
            self.assertEqual(draft["fidelity"], "todo")
            self.assertIn("draft_damage", draft["spell"]["vars"])

            # Verify item recipe, emblem trait grant, Radiant & Artifact categorization
            items = {
                i["id"]: i
                for i in json.loads((out_dir / "items.json").read_text(encoding="utf-8"))
            }
            self.assertEqual(
                items["TFT_Item_RabadonsDeathcap"]["recipe"],
                ["TFT_Item_NeedlesslyLargeRod", "TFT_Item_NeedlesslyLargeRod"],
            )
            self.assertEqual(items["TFT_Item_Radiant_RabadonsDeathcap"]["category"], "Radiant")
            self.assertEqual(items["TFT_Item_Artifact_BlightedJewel"]["category"], "Artifact")
            self.assertEqual(items["TFT19_Item_KDAEmblemItem"]["grants_trait"], "KDA")

            # Verify augment classification
            ta = json.loads((out_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
            augs = {a["id"]: a for a in ta["augments"]}
            self.assertEqual(augs["TFT19_Augment_JeweledLotus"]["tier"], "Gold")
            self.assertEqual(augs["TFT19_Augment_JeweledLotus"]["kind"], "Combat")
            self.assertEqual(augs["TFT19_Augment_LevelUp"]["tier"], "Prismatic")
            self.assertEqual(augs["TFT19_Augment_LevelUp"]["kind"], "Economy")

    def test_overlay_preserves_exact_and_flags_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Mutate Ahri's HP in fixture to simulate a 19.1c patch buff
            raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
            raw["sets"]["19"]["champions"][0]["stats"]["hp"] = 800.0
            mutated_fixture = tmp_path / "cdragon_19_1c.json"
            mutated_fixture.write_text(json.dumps(raw), encoding="utf-8")

            out_dir = tmp_path / "synced_19_1c"
            rc = sync_cdragon.main(
                [
                    "--input",
                    str(mutated_fixture),
                    "--set",
                    "19",
                    "--patch",
                    "19.1c",
                    "--overlay",
                    str(S19_DATA_DIR),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            champs = {
                c["id"]: c
                for c in json.loads((out_dir / "champions.json").read_text(encoding="utf-8"))
            }
            # Ahri changed HP so her curated exact spell is preserved but fidelity drops to approx
            self.assertEqual(champs["TFT19_Ahri"]["fidelity"], "approx")
            self.assertEqual(champs["TFT19_Ahri"]["stats"]["hp"][0], 800.0)
            self.assertEqual(champs["TFT19_Ahri"]["spell"]["steps"][0]["op"], "Wait")
            # Kobuko stats match overlay, so exact fidelity is preserved
            self.assertEqual(champs["TFT19_Kobuko"]["fidelity"], "exact")

    def test_live_fetch_clean_fallback_on_unreachable_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fallback_out"
            rc = sync_cdragon.main(
                [
                    "--live",
                    "--url",
                    "http://127.0.0.1:1/unreachable.json",
                    "--timeout",
                    "0.5",
                    "--fallback",
                    str(FIXTURE_PATH),
                    "--set",
                    "19",
                    "--patch",
                    "19.1b",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "champions.json").exists())


class TestPatchDiff(unittest.TestCase):
    """Tests patch-to-patch numeric/structural diffing and fidelity flag updates."""

    def test_diff_detects_buffs_nerfs_structural_and_applies_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old_dir = tmp_path / "pack_19_1"
            new_dir = tmp_path / "pack_19_1b"
            shutil.copytree(S19_DATA_DIR, old_dir)
            shutil.copytree(S19_DATA_DIR, new_dir)

            # Set old pack label to 19.1 and introduce controlled differences
            old_manifest = json.loads((old_dir / "manifest.json").read_text(encoding="utf-8"))
            old_manifest["patch"] = "19.1"
            (old_dir / "manifest.json").write_text(json.dumps(old_manifest, indent=2), encoding="utf-8")

            # Mutate new_dir:
            # 1) Buff Ahri: max_mana 40 -> 35 (lower is better = BUFF), spell var kiss_dmg buffed
            new_champs = json.loads((new_dir / "champions.json").read_text(encoding="utf-8"))
            for c in new_champs:
                if c["id"] == "TFT19_Ahri":
                    c["stats"]["max_mana"] = 35.0
                    c["spell"]["vars"]["kiss_dmg"] = [350.0, 520.0, 1200.0]
                elif c["id"] == "TFT19_Viego":
                    # Nerf Viego HP
                    c["stats"]["hp"] = [880.0, 1584.0, 2851.0]
            # Add a new champion
            extra = copy.deepcopy(new_champs[0])
            extra["id"] = "TFT19_NewHotfixUnit"
            extra["name"] = "Hotfix Unit"
            new_champs.append(extra)
            (new_dir / "champions.json").write_text(json.dumps(new_champs, indent=2), encoding="utf-8")

            # 2) Nerf Rabadon's Deathcap ApFlat 50 -> 45
            new_items = json.loads((new_dir / "items.json").read_text(encoding="utf-8"))
            for it in new_items:
                if it["id"] == "TFT_Item_RabadonsDeathcap":
                    for m in it["modifiers"]:
                        if m["stat"] == "ApFlat":
                            m["value"] = 45.0
            (new_dir / "items.json").write_text(json.dumps(new_items, indent=2), encoding="utf-8")

            # 3) Adjust Pentakill trait breakpoint
            new_ta = json.loads((new_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
            for tr in new_ta["traits"]:
                if tr["id"] == "Pentakill":
                    tr["breakpoints"][0]["modifiers"][0]["value"] = 0.18
            (new_dir / "traits_and_augments.json").write_text(json.dumps(new_ta, indent=2), encoding="utf-8")

            json_out = tmp_path / "diff.json"
            md_out = tmp_path / "changelog.md"
            rc = diff_patch.main(
                [
                    "--old",
                    str(old_dir),
                    "--new",
                    str(new_dir),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                    "--apply-flags",
                    str(new_dir),
                ]
            )
            self.assertEqual(rc, 0)

            diff_data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(diff_data["old_patch"], "19.1")
            self.assertEqual(diff_data["new_patch"], "19.1b")
            self.assertIn("TFT19_NewHotfixUnit", diff_data["champions"]["added"])

            champ_changes = {c["id"]: c for c in diff_data["champions"]["changed"]}
            self.assertEqual(champ_changes["TFT19_Ahri"]["summary"], "BUFF")
            self.assertEqual(champ_changes["TFT19_Viego"]["summary"], "NERF")

            item_changes = {i["id"]: i for i in diff_data["items"]["changed"]}
            self.assertEqual(item_changes["TFT_Item_RabadonsDeathcap"]["summary"], "NERF")

            trait_changes = {t["id"]: t for t in diff_data["traits"]["changed"]}
            self.assertEqual(trait_changes["Pentakill"]["summary"], "BUFF")

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Re-Verification Queue", md_text)
            self.assertIn("TFT19_Ahri", md_text)
            self.assertIn("TFT_Item_RabadonsDeathcap", md_text)

            # Verify --apply-flags downgraded Ahri/Viego/Deathcap to approx and new unit to todo
            flagged_champs = {
                c["id"]: c["fidelity"]
                for c in json.loads((new_dir / "champions.json").read_text(encoding="utf-8"))
            }
            self.assertEqual(flagged_champs["TFT19_Ahri"], "approx")
            self.assertEqual(flagged_champs["TFT19_Viego"], "approx")
            self.assertEqual(flagged_champs["TFT19_NewHotfixUnit"], "todo")
            self.assertEqual(flagged_champs["TFT19_Garen"], "exact")


class TestS19DataPackIntegrity(unittest.TestCase):
    """Validates E:\\TFT\\data\\s19_19.1b\\ completeness, schema compliance, and determinism."""

    def test_datapack_validates_with_zero_errors(self) -> None:
        audit = validate_datapack(S19_DATA_DIR)
        self.assertEqual(audit.errors, [], msg=f"Validation errors: {audit.errors}")
        self.assertEqual(audit.set_id, "S19")
        self.assertEqual(audit.patch, "19.1b")
        self.assertGreaterEqual(audit.champions.total, 60)
        self.assertGreaterEqual(audit.unlockable_count, 10)
        self.assertGreaterEqual(audit.augments.total, 24)
        self.assertGreaterEqual(audit.matchup_count, 4)

    def test_s19_truthful_fidelity_counts(self) -> None:
        audit = validate_datapack(S19_DATA_DIR)
        self.assertEqual(audit.errors, [], msg=f"Validation errors: {audit.errors}")
        for label, bucket in (
            ("champions", audit.champions),
            ("traits", audit.traits),
            ("augments", audit.augments),
        ):
            self.assertGreater(bucket.total, 0, f"{label} should be non-empty")
            self.assertEqual(bucket.exact, bucket.total, f"{label} must be 100% exact")
            self.assertEqual(bucket.approx, 0, f"{label} must have 0 approx entries")
            self.assertEqual(bucket.todo, 0, f"{label} must have 0 todo entries")
        self.assertEqual(audit.champions.total, 62)
        self.assertEqual(audit.items.total, 60)
        self.assertEqual(audit.items.exact, 52)
        self.assertEqual(audit.items.approx, 8)
        self.assertEqual(audit.items.todo, 0)
        self.assertEqual(audit.traits.total, 28)
        self.assertEqual(audit.augments.total, 28)
        self.assertEqual(audit.overall.exact, 170)
        self.assertEqual(audit.overall.approx, 8)
        self.assertEqual(audit.overall.todo, 0)

    def test_manifest_exact_s19_rules(self) -> None:
        manifest = json.loads((S19_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["board"], {"rows": 8, "cols": 7, "base_move_sec_per_hex": 0.45})
        self.assertAlmostEqual(manifest["overtime"]["move_speed_bonus"], 0.50)
        self.assertEqual(set(manifest["roles"].keys()), set(ROLES))
        self.assertEqual(
            manifest["roles"]["Fighter"]["stage_scaling_as"],
            {"2": 0.05, "3": 0.10, "4": 0.20, "5": 0.30, "6": 0.30},
        )
        self.assertAlmostEqual(manifest["roles"]["Assassin"]["non_target_damage_reduction"], 0.15)

    def test_champions_cover_all_roles_costs_and_ability_ops(self) -> None:
        champs = json.loads((S19_DATA_DIR / "champions.json").read_text(encoding="utf-8"))
        costs = {c["cost"] for c in champs}
        roles = {c["role"] for c in champs}
        cc_policies = {c["spell"]["cc_policy"] for c in champs}
        self.assertEqual(costs, {1, 2, 3, 4, 5})
        self.assertEqual(roles, set(ROLES))
        self.assertEqual(cc_policies, {"Continue", "PauseWindup", "AbortChannel"})

        ops_seen: set[str] = set()

        def _collect_ops(steps: list[dict]) -> None:
            for st in steps:
                ops_seen.add(st["op"])
                if st["op"] == "RepeatSteps":
                    _collect_ops(st["body"])
                elif st["op"] == "DashBehindTarget":
                    _collect_ops(st.get("on_pass_enemy", []))

        for c in champs:
            _collect_ops(c["spell"]["steps"])

        required_ops = {
            "Wait",
            "SetNumReg",
            "SelectTarget",
            "DealDamage",
            "SpawnProjectile",
            "ApplyShield",
            "ApplyHeal",
            "ApplyBuff",
            "SpawnZone",
            "DashBehindTarget",
            "RepeatSteps",
            "GrantManaFromReg",
            "InvokeCombatHook",
        }
        self.assertEqual(ops_seen, required_ops)

    def test_items_full_36_craftable_matrix_and_19_1b_mechanics(self) -> None:
        items = json.loads((S19_DATA_DIR / "items.json").read_text(encoding="utf-8"))
        by_id = {i["id"]: i for i in items}

        # All 9 base components present
        for comp in BASE_COMPONENT_IDS:
            self.assertIn(comp, by_id)
            self.assertEqual(by_id[comp]["category"], "Component")
            self.assertIsNone(by_id[comp]["recipe"])

        # All 36 unordered pairs of the 8 non-Spatula components have a completed recipe
        non_spat = [c for c in BASE_COMPONENT_IDS if c != "TFT_Item_Spatula"]
        expected_pairs = {tuple(sorted(pair)) for pair in combinations_with_replacement(non_spat, 2)}
        self.assertEqual(len(expected_pairs), 36)
        actual_pairs = {
            tuple(sorted(it["recipe"]))
            for it in items
            if it["category"] == "Completed"
            and it["recipe"] is not None
            and "TFT_Item_Spatula" not in it["recipe"]
        }
        self.assertEqual(actual_pairs, expected_pairs)

        # Verify 19.1b signature mechanics
        def _mod_map(iid: str) -> dict[str, float]:
            return {m["stat"]: m["value"] for m in by_id[iid]["modifiers"]}

        self.assertAlmostEqual(_mod_map("TFT_Item_RabadonsDeathcap")["AllSourceApAmp"], 0.15)
        self.assertAlmostEqual(_mod_map("TFT_Item_Radiant_RabadonsDeathcap")["AllSourceApAmp"], 0.30)
        self.assertAlmostEqual(_mod_map("TFT_Item_Deathblade")["AllSourceAdAmp"], 0.15)
        self.assertAlmostEqual(_mod_map("TFT_Item_Crownguard")["HealShieldPowerFlat"], 0.20)
        self.assertAlmostEqual(_mod_map("TFT_Item_Artifact_SilvermereDawn")["FixedAsOverride"], 0.5)

        bt_ev = by_id["TFT_Item_Bloodthirster"]["triggers"][0]["event"]
        self.assertEqual(bt_ev, {"event": "OnHpBelowRatio", "ratio": 0.50})
        steraks_ev = by_id["TFT_Item_SteraksGage"]["triggers"][0]["event"]
        self.assertEqual(steraks_ev, {"event": "OnHpBelowRatio", "ratio": 0.60})
        eon_ev = by_id["TFT_Item_EdgeOfNight"]["triggers"][0]["event"]
        self.assertEqual(eon_ev, {"event": "OnHpBelowRatio", "ratio": 0.40})
        vow_ev = by_id["TFT_Item_ProtectorsVow"]["triggers"][0]["event"]
        self.assertEqual(vow_ev, {"event": "OnHpBelowRatio", "ratio": 0.40})

        bj_trig = by_id["TFT_Item_Artifact_BlightedJewel"]["triggers"][0]
        self.assertEqual(bj_trig["icd"], {"for_periodic_only": True, "duration_sec": 0.5})
        self.assertEqual(bj_trig.get("damage_type_filter"), "Magic")
        self.assertIsNone(bj_trig.get("source_filter"))

        lw_trig = by_id["TFT_Item_LastWhisper"]["triggers"][0]
        self.assertEqual(lw_trig.get("damage_type_filter"), "Physical")

        self.assertEqual(
            by_id["TFT_Item_SunfireCape"]["triggers"][0]["event"],
            {"event": "OnPeriodic", "interval_sec": 2.0},
        )
        self.assertEqual(
            by_id["TFT_Item_Radiant_SunfireCape"]["triggers"][0]["event"],
            {"event": "OnPeriodic", "interval_sec": 1.5},
        )
        self.assertEqual(
            by_id["TFT_Item_Redemption"]["triggers"][0]["event"],
            {"event": "OnPeriodic", "interval_sec": 5.0},
        )
        self.assertEqual(
            by_id["TFT_Item_ArchangelsStaff"]["triggers"][0]["event"],
            {"event": "OnPeriodic", "interval_sec": 5.0},
        )
        self.assertAlmostEqual(
            by_id["TFT_Item_ArchangelsStaff"]["triggers"][0]["actions"][0]["kind"]["value"],
            30.0,
        )

        expected_approx_items = {
            "TFT_Item_GiantSlayer",
            "TFT_Item_Guardbreaker",
            "TFT_Item_IonicSpark",
            "TFT_Item_GargoyleStoneplate",
            "TFT_Item_AdaptiveHelm",
            "TFT_Item_HandOfJustice",
            "TFT_Item_SteadfastHeart",
            "TFT_Item_ThiefsGloves",
        }
        actual_approx_items = {i["id"] for i in items if i["fidelity"] == "approx"}
        self.assertEqual(actual_approx_items, expected_approx_items)

        dd_int = by_id["TFT_Item_Artifact_DeathsDefiance"]["interceptors"][0]
        self.assertEqual(
            dd_int, {"kind": "DeathsDefiance", "ratio": 0.50, "bleed_duration_sec": 4.0}
        )

    def test_matchups_and_mirror_symmetry(self) -> None:
        m_dir = S19_DATA_DIR / "matchups"
        for name in (
            "s19_stage4_fullboard.json",
            "s19_stage5_lategame_5cost.json",
            "s19_mirror_determinism.json",
            "s19_overtime_tank_clash.json",
        ):
            self.assertTrue((m_dir / name).exists(), f"missing matchup {name}")

        stage4 = json.loads((m_dir / "s19_stage4_fullboard.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stage4["blue"]["units"]), 8)
        self.assertEqual(len(stage4["red"]["units"]), 8)

        stage5 = json.loads((m_dir / "s19_stage5_lategame_5cost.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stage5["blue"]["units"]), 9)
        self.assertEqual(len(stage5["red"]["units"]), 9)

        mirror = json.loads((m_dir / "s19_mirror_determinism.json").read_text(encoding="utf-8"))
        self.assertEqual(mirror["blue"]["units"], mirror["red"]["units"])
        self.assertEqual(mirror["blue"]["augments"], mirror["red"]["augments"])

    def test_generator_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regen_dir = Path(tmp) / "regen_s19"
            rc = generate_s19_pack.generate_pack(regen_dir)
            self.assertEqual(rc, 0)
            regen_files = sorted(regen_dir.rglob("*.json"))
            self.assertGreaterEqual(len(regen_files), 9)
            for regen in regen_files:
                rel = regen.relative_to(regen_dir)
                orig = S19_DATA_DIR / rel
                self.assertTrue(orig.exists(), f"missing generated file {rel} in {S19_DATA_DIR}")
                self.assertEqual(
                    orig.read_bytes(),
                    regen.read_bytes(),
                    f"non-deterministic output in {rel}",
                )


if __name__ == "__main__":
    unittest.main()
