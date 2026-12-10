#!/usr/bin/env python3
"""Automated static-fact, coverage, and real-board compile verifier for `data/s19_live/`.

Compares `E:\\TFT\\data\\s19_live\\` against:
  1. `tft_py.validate_datapack` (Rust schema validation)
  2. `E:\\TFT\\data\\metatft_positions\\benchmark\\real_s19_inventory.json` (51,329-match ground truth):
     - Roster / summon / instrument / item / trait / augment coverage
     - Per-champion intrinsic trait exact-match rate
     - Static spell damage-channel (Physical / Magic / True), Shield, and Heal alignment vs battle_stats
  3. Live raw MetaTFT PVP rounds across Stages 2-6+:
     - Exact combat coverage (100% champions + 100% items covered per PVP round, broken down by Stage)
     - Direct Rust `tft_py.compile_matchup_json` stress test on real Stage 2-6 boards (catching any
       `MAX_UNIT_TRIGGERS`, `MAX_BUFFS`, `DuplicateUniqueItem`, or schema edge cases!)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure tft_py is importable
_TFT_PY_DIR = Path(r"E:\TFT\crates\tft-py\python")
if _TFT_PY_DIR.is_dir() and str(_TFT_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_TFT_PY_DIR))


def _collect_spell_profile(champ: dict[str, Any]) -> dict[str, Any]:
    """Statically inspects a champion's spell steps, passives, and traits for dmg types / shield / heal."""
    dtypes: set[str] = set()
    has_shield = False
    has_heal = False

    def walk_steps(steps: list[dict[str, Any]]) -> None:
        nonlocal has_shield, has_heal
        for st in steps:
            op = st.get("op")
            if op in ("DealDamage", "DealDamageMulti", "SpawnProjectile", "SpawnZone"):
                if st.get("damage_type"):
                    dtypes.add(st["damage_type"])
                if op == "DealDamageMulti" and float(st.get("heal_pct_of_raw") or 0.0) > 0.0:
                    has_heal = True
            elif op == "EmpowerAttacks":
                if st.get("bonus_damage_type"):
                    dtypes.add(st["bonus_damage_type"])
            elif op == "ApplyShield":
                has_shield = True
            elif op == "ApplyHeal":
                has_heal = True
            elif op == "ApplyBuff":
                kind = (st.get("kind") or {}).get("kind")
                if kind == "Burn":
                    dtypes.add("True")
                elif kind == "Shield":
                    has_shield = True
            elif op == "InvokeCombatHook":
                hn = st.get("hook_name", "")
                if "shield" in hn:
                    has_shield = True
                if "heal" in hn or "drain" in hn:
                    has_heal = True
            elif op == "RepeatSteps":
                walk_steps(st.get("body") or [])
            elif op == "DashBehindTarget":
                walk_steps(st.get("on_pass_enemy") or [])

    walk_steps((champ.get("spell") or {}).get("steps") or [])

    for trig in champ.get("passives") or []:
        for act in trig.get("actions") or []:
            ak = act.get("action")
            if ak == "DealDamage" and act.get("damage_type"):
                dtypes.add(act["damage_type"])
            elif ak == "ApplyShield":
                has_shield = True
            elif ak == "ApplyHeal":
                has_heal = True
            elif ak == "ApplyBuff":
                kind = (act.get("kind") or {}).get("kind")
                if kind == "Burn":
                    dtypes.add("True")
                elif kind == "Shield":
                    has_shield = True

    # Omnivamp / BonusTrueDmgPct / ExecuteThreshold innate modifiers
    for m in champ.get("innate_modifiers") or []:
        if m.get("stat") == "OmnivampFlat" and float(m.get("value", 0)) > 0:
            has_heal = True
        elif m.get("stat") in ("BonusTrueDmgPct", "ExecuteThreshold") and float(m.get("value", 0)) > 0:
            dtypes.add("True")

    return {
        "spell_damage_types": sorted(dtypes),
        "aa_damage_type": (champ.get("stats") or {}).get("aa_damage_type", "Physical"),
        "has_shield": has_shield,
        "has_heal": has_heal,
    }


def _collect_trait_effects(traits_list: list[dict[str, Any]]) -> dict[str, dict[str, bool]]:
    """Checks which unique/intrinsic traits grant shield, heal, burn/true, or omnivamp."""
    out: dict[str, dict[str, bool]] = {}
    for tr in traits_list:
        sh = False
        he = False
        tr_dmg = False
        for bp in tr.get("breakpoints") or []:
            if int(bp.get("min_units", 99)) != 1:
                continue
            for m in bp.get("modifiers") or []:
                if m.get("stat") == "OmnivampFlat" and float(m.get("value", 0)) > 0:
                    he = True
                elif m.get("stat") in ("BonusTrueDmgPct", "ExecuteThreshold") and float(m.get("value", 0)) > 0:
                    tr_dmg = True
            for trig in bp.get("triggers") or []:
                for act in trig.get("actions") or []:
                    ak = act.get("action")
                    if ak == "ApplyShield":
                        sh = True
                    elif ak == "ApplyHeal":
                        he = True
                    elif ak == "ApplyBuff" and (act.get("kind") or {}).get("kind") == "Burn":
                        tr_dmg = True
                    elif ak == "DealDamage" and act.get("damage_type") == "True":
                        tr_dmg = True
        out[tr["id"]] = {"shield": sh, "heal": he, "true": tr_dmg}
    return out


def verify_against_inventory(pack_dir: Path, inv_path: Path) -> dict[str, Any]:
    champions = json.loads((pack_dir / "champions.json").read_text(encoding="utf-8"))
    items = json.loads((pack_dir / "items.json").read_text(encoding="utf-8"))
    ta = json.loads((pack_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
    aliases = json.loads((pack_dir / "id_aliases.json").read_text(encoding="utf-8"))
    inv = json.loads(inv_path.read_text(encoding="utf-8"))

    champ_map = {c["id"]: c for c in champions}
    item_ids = {i["id"] for i in items}
    trait_ids = {t["id"] for t in ta["traits"]}
    aug_ids = {a["id"] for a in ta["augments"]}
    trait_1_fx = _collect_trait_effects(ta["traits"])

    def resolve_c(cid: str) -> str:
        return aliases.get("champions", {}).get(cid, cid)

    def resolve_i(iid: str) -> str:
        return aliases.get("items", {}).get(iid, iid)

    # 1. Coverage against 51,329-match inventory
    roster = inv["real_roster_champions"]
    summons = inv["summons_and_dummies"]
    instruments = inv["board_props_instruments"]
    inv_items = inv["items"]
    inv_traits = inv["traits"]
    inv_augs = (inv.get("augments") or {}).get("counts") or {}

    missing_roster = [c for c in sorted(roster) if resolve_c(c) not in champ_map]
    missing_summons = [c for c in sorted(summons) if resolve_c(c) not in champ_map]
    missing_instruments = [c for c in sorted(instruments) if resolve_c(c) not in champ_map]
    missing_items = [i for i in sorted(inv_items) if resolve_i(i) not in item_ids]
    missing_traits = [t for t in sorted(inv_traits) if t not in trait_ids]
    missing_augs = [a for a in sorted(inv_augs) if aliases.get("augments", {}).get(a, a) not in aug_ids]

    # 2. Intrinsic trait exact-match verification
    trait_exact = 0
    trait_checked = 0
    trait_mismatches: list[dict[str, Any]] = []
    for cid, meta in sorted(roster.items()):
        obs_tr = meta.get("canonical_intrinsic_traits")
        if obs_tr is None:
            obs_tr = meta.get("intrinsic_traits") or meta.get("canonical_traits") or meta.get("traits")
        if obs_tr is None:
            continue
        trait_checked += 1
        cdef = champ_map.get(resolve_c(cid))
        if not cdef:
            continue
        pack_tr = sorted(cdef.get("traits") or [])
        if sorted(obs_tr) == pack_tr:
            trait_exact += 1
        else:
            trait_mismatches.append({"champion": cid, "real": sorted(obs_tr), "pack": pack_tr})

    # 3. Static battle_stats alignment (damage channel, shield, heal)
    dmg_checked = 0
    dmg_ok = 0
    dmg_issues: list[dict[str, Any]] = []
    shield_issues: list[dict[str, Any]] = []
    heal_issues: list[dict[str, Any]] = []

    for cid, meta in sorted(roster.items()):
        cdef = champ_map.get(resolve_c(cid))
        bs = meta.get("battle_stats_profile") or {}
        n_eff = bs["n_dmg_nonzero"] if "n_dmg_nonzero" in bs else (bs.get("n_obs") or bs.get("n") or 0)
        if not cdef or not bs or n_eff < 30:
            continue
        prof = _collect_spell_profile(cdef)
        # Include 1-unit unique trait effects
        has_sh = prof["has_shield"] or any(trait_1_fx.get(t, {}).get("shield") for t in cdef["traits"])
        has_he = prof["has_heal"] or any(trait_1_fx.get(t, {}).get("heal") for t in cdef["traits"])
        dtypes = set(prof["spell_damage_types"])
        if any(trait_1_fx.get(t, {}).get("true") for t in cdef["traits"]):
            dtypes.add("True")

        phy = float(bs.get("phy_share") or 0.0)
        mag = float(bs.get("mag_share") or 0.0)
        tru = float(bs.get("true_share") or 0.0)
        sh_rate = float(bs.get("shield_nonzero_rate") or 0.0)
        he_rate = float(bs.get("heal_nonzero_rate") or 0.0)

        dmg_checked += 1
        ok = True
        if phy >= 0.85 and "Magic" in dtypes and "Physical" not in dtypes:
            ok = False
            dmg_issues.append({"champion": cid, "real_phy": round(phy, 3), "real_mag": round(mag, 3), "pack_spell_dtypes": sorted(dtypes), "issue": "real>=85% phy but pack spell is Magic-only"})
        elif mag >= 0.45 and "Magic" not in dtypes and prof["aa_damage_type"] != "Magic":
            ok = False
            dmg_issues.append({"champion": cid, "real_phy": round(phy, 3), "real_mag": round(mag, 3), "pack_spell_dtypes": sorted(dtypes), "issue": "real>=45% mag but pack has no Magic dmg"})
        elif tru >= 0.35 and "True" not in dtypes:
            ok = False
            dmg_issues.append({"champion": cid, "real_true": round(tru, 3), "pack_spell_dtypes": sorted(dtypes), "issue": "real>=35% true but pack has no True dmg"})
        if ok:
            dmg_ok += 1

        # Shield check (only flag high-confidence real >= 0.70 missing shield, or real <= 0.12 spurious shield)
        if sh_rate >= 0.70 and not has_sh:
            shield_issues.append({"champion": cid, "real_shield_rate": round(sh_rate, 3), "pack_has_shield": has_sh, "issue": "missing_shield"})
        elif sh_rate <= 0.12 and has_sh:
            shield_issues.append({"champion": cid, "real_shield_rate": round(sh_rate, 3), "pack_has_shield": has_sh, "issue": "spurious_shield"})

        # Heal check (flag real >= 0.85 missing heal — note Omnivamp/OceanSong/Slayer/Heartsteel can give heal% 40-80%!)
        if he_rate >= 0.90 and not has_he:
            # Exclude units whose heal comes from Slayer/IonicSpark/OceanSong/Heartsteel traits
            heal_issues.append({"champion": cid, "real_heal_rate": round(he_rate, 3), "pack_has_heal": has_he, "traits": cdef["traits"], "issue": "check_heal"})

    return {
        "inventory_coverage": {
            "roster": f"{len(roster) - len(missing_roster)}/{len(roster)}",
            "summons": f"{len(summons) - len(missing_summons)}/{len(summons)}",
            "instruments": f"{len(instruments) - len(missing_instruments)}/{len(instruments)}",
            "items": f"{len(inv_items) - len(missing_items)}/{len(inv_items)}",
            "traits": f"{len(inv_traits) - len(missing_traits)}/{len(inv_traits)}",
            "augments": f"{len(inv_augs) - len(missing_augs)}/{len(inv_augs)}",
            "missing_roster": missing_roster,
            "missing_summons": missing_summons,
            "missing_items": missing_items,
            "missing_traits": missing_traits,
            "missing_augs": missing_augs,
        },
        "trait_match": {
            "exact": trait_exact,
            "checked": trait_checked,
            "rate_pct": round(100.0 * trait_exact / max(1, trait_checked), 2),
            "mismatches": trait_mismatches,
        },
        "battle_stats_static_check": {
            "dmg_channel_match": f"{dmg_ok}/{dmg_checked} ({round(100.0 * dmg_ok / max(1, dmg_checked), 2)}%)",
            "dmg_issues": dmg_issues,
            "shield_issues": shield_issues,
            "heal_check_candidates": heal_issues,
        },
    }


def _cell_to_rc(cell: str) -> tuple[int, int] | None:
    if not isinstance(cell, str) or not cell.startswith("cell_"):
        return None
    try:
        idx = int(cell[5:]) - 1
    except ValueError:
        return None
    if not (0 <= idx < 28):
        return None
    return 3 - (idx // 7), idx % 7


def verify_live_coverage_and_compile(
    pack_dir: Path, raw_dir: Path, max_matches: int = 1000, compile_limit: int = 300
) -> dict[str, Any]:
    import tft_py

    champions = json.loads((pack_dir / "champions.json").read_text(encoding="utf-8"))
    items = json.loads((pack_dir / "items.json").read_text(encoding="utf-8"))
    aliases = json.loads((pack_dir / "id_aliases.json").read_text(encoding="utf-8"))
    champ_ids = {c["id"] for c in champions}
    item_ids = {i["id"] for i in items}
    c_alias = aliases.get("champions", {})
    i_alias = aliases.get("items", {})

    stage_tot = Counter()
    stage_champ_ok = Counter()
    stage_full_ok = Counter()
    missing_c = Counter()
    missing_i = Counter()
    compile_ok = 0
    compile_fail = 0
    compile_errors: list[str] = []

    n_files = 0
    for entry in os.scandir(raw_dir):
        if not entry.name.endswith(".json"):
            continue
        n_files += 1
        if n_files > max_matches:
            break
        try:
            d = json.loads(Path(entry.path).read_text(encoding="utf-8"))
            sd = json.loads(d["stage_data"]) if isinstance(d.get("stage_data"), str) else d.get("stage_data")
            if not isinstance(sd, list):
                continue
            for st in sd:
                if not isinstance(st, dict):
                    continue
                mi = st.get("match_info") or {}
                rt = mi.get("round_type") or {}
                if rt.get("type") != "PVP":
                    continue
                sr = str(rt.get("stage") or "")
                try:
                    stg = int(sr.split("-")[0])
                except ValueError:
                    continue
                if stg < 2:
                    continue
                stg_bucket = min(stg, 6)
                b = st.get("board") or {}
                bp0 = b.get("board_pieces") or {}
                bp1 = b.get("opponent_board_pieces") or {}
                if not bp0 or not bp1:
                    continue

                stage_tot[stg_bucket] += 1
                c_ok = True
                i_ok = True
                teams_units: dict[str, list[dict[str, Any]]] = {"blue": [], "red": []}
                for side_name, bp in (("blue", bp0), ("red", bp1)):
                    seen_rc: set[tuple[int, int]] = set()
                    for cell, u in bp.items():
                        if not isinstance(u, dict) or not u.get("name"):
                            continue
                        raw_c = u["name"]
                        cid = c_alias.get(raw_c, raw_c)
                        if cid not in champ_ids:
                            c_ok = False
                            missing_c[raw_c] += 1
                        mapped_its: list[str] = []
                        for k in ("item_1", "item_2", "item_3"):
                            raw_i = u.get(k)
                            if not raw_i:
                                continue
                            iid = i_alias.get(raw_i, raw_i)
                            if iid not in item_ids:
                                i_ok = False
                                missing_i[raw_i] += 1
                            else:
                                mapped_its.append(iid)
                        rc = _cell_to_rc(cell)
                        if rc and rc not in seen_rc and cid in champ_ids:
                            seen_rc.add(rc)
                            star = max(1, min(4, int(u.get("level") or 1)))
                            teams_units[side_name].append({
                                "champion_id": cid,
                                "star": star,
                                "row": rc[0],
                                "col": rc[1],
                                "items": mapped_its[:3],
                                "is_player_local_coords": True,
                            })
                if c_ok:
                    stage_champ_ok[stg_bucket] += 1
                    if i_ok:
                        stage_full_ok[stg_bucket] += 1

                # Compile stress test across stages (especially late-game stages 4-6!)
                if c_ok and i_ok and (compile_ok + compile_fail) < compile_limit and teams_units["blue"] and teams_units["red"]:
                    if stg >= 4 or (compile_ok + compile_fail) < compile_limit // 2:
                        matchup = {
                            "set_id": "TFTSet19",
                            "patch": "19.1-live",
                            "stage": stg,
                            "seed": 1000 + compile_ok + compile_fail,
                            "blue": {"augments": [], "units": teams_units["blue"]},
                            "red": {"augments": [], "units": teams_units["red"]},
                        }
                        try:
                            tft_py.compile_matchup_json(str(pack_dir), json.dumps(matchup))
                            compile_ok += 1
                        except Exception as exc:
                            compile_fail += 1
                            if len(compile_errors) < 15:
                                compile_errors.append(f"stage={stg} {exc}")
        except Exception:
            pass

    tot_all = sum(stage_tot.values())
    c_all = sum(stage_champ_ok.values())
    f_all = sum(stage_full_ok.values())
    by_stage = {}
    for s in sorted(stage_tot):
        t = stage_tot[s]
        by_stage[f"Stage_{s}{'+' if s == 6 else ''}"] = {
            "pvp_rounds": t,
            "champs_covered_pct": round(100.0 * stage_champ_ok[s] / max(1, t), 2),
            "full_champs_items_pct": round(100.0 * stage_full_ok[s] / max(1, t), 2),
        }

    return {
        "sampled_matches": n_files,
        "total_pvp_rounds": tot_all,
        "overall_champs_covered_pct": round(100.0 * c_all / max(1, tot_all), 2),
        "overall_full_champs_items_pct": round(100.0 * f_all / max(1, tot_all), 2),
        "by_stage": by_stage,
        "top_missing_champions": missing_c.most_common(10),
        "top_missing_items": missing_i.most_common(10),
        "real_board_compile_stress": {
            "compiled_ok": compile_ok,
            "compiled_fail": compile_fail,
            "pass_rate_pct": round(100.0 * compile_ok / max(1, compile_ok + compile_fail), 2),
            "sample_errors": compile_errors,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify data/s19_live against real 51k-match inventory & raw replays.")
    ap.add_argument("--pack", type=Path, default=Path(r"E:\TFT\data\s19_live"))
    ap.add_argument("--inventory", type=Path, default=Path(r"E:\TFT\data\metatft_positions\benchmark\real_s19_inventory.json"))
    ap.add_argument("--raw-dir", type=Path, default=Path(r"E:\TFT\data\metatft_positions\raw"))
    ap.add_argument("--max-matches", type=int, default=1200)
    ap.add_argument("--compile-limit", type=int, default=300)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    import tft_py
    rust_val = tft_py.validate_datapack(str(args.pack))
    inv_report = verify_against_inventory(args.pack, args.inventory)
    live_report = verify_live_coverage_and_compile(args.pack, args.raw_dir, args.max_matches, args.compile_limit)

    full = {
        "rust_validate_datapack": rust_val,
        "inventory_audit": inv_report,
        "live_replay_audit": live_report,
    }
    text = json.dumps(full, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if rust_val.get("valid") and live_report["real_board_compile_stress"]["compiled_fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
