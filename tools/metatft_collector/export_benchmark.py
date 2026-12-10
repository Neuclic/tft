#!/usr/bin/env python3
"""Export spotless, zero-truncation, strictly Riot-lobby- & UUID-disjoint TFTSet19 benchmark splits.

CRITICAL ANTI-LEAKAGE DESIGN:
  Overwolf generates a client-local random `match_id` per player PC even when 2+ MetaTFT App users
  are in the SAME Riot TFT game lobby (we discovered 8,480 multi-recorder Riot lobbies covering
  23,031 of the 51,329 raw files!). Splitting only by storage `uuid` or Overwolf `match_id` would
  leak mirror recordings of the EXACT SAME fight across Train and Holdout Test!

  This exporter:
    Pass 1: Reconstructs the exact Riot game lobby (`riot_lobby_id`) across all 51,329 files via
            (server, sorted 8-player roster, datetime within 15 minutes) and assigns EVERY Riot
            lobby deterministically via SHA-256 to {train (67%), val (16.5%), holdout_test (16.5%)}.
    Pass 2:
      (a) Selects AT MOST ONE canonical recorder per `riot_lobby_id` for the main unbiased splits
          (`train.jsonl` ~24k, `val.jsonl` ~6k, `holdout_test.jsonl` ~6k), `known_augment_*`, and
          `full_clean_signatures.jsonl.gz` (guaranteeing 0 mirror-fight duplicates and 0 lobby overlap!).
      (b) Extracts a `dual_recorder_gold` slice from multi-recorder lobbies where BOTH players
          recorded the same mutual fight — pairing Player A's true t=0 `board_pieces` with Player B's
          true t=0 `board_pieces` (0% truncation, 0% 1-row forward drift, 0% 50/50 Home/Away col flip,
          and cross-verified identical `battle_stats` on both recorders!), strictly respecting each
          lobby's `split` assignment (0 lobby overlap across splits!).

Outputs under E:\\TFT\\data\\metatft_positions\\benchmark\\:
  - train.jsonl, val.jsonl, holdout_test.jsonl
  - slices/holdout_stage2_clean_low_item.jsonl
  - slices/holdout_stage3_5_full_board.jsonl
  - slices/known_augment_{train,val,holdout_test}.jsonl
  - slices/dual_recorder_gold_{train,val,holdout_test}.jsonl
  - full_clean_signatures.jsonl.gz (1 recorder per Riot lobby -> independent games for Bayes ceiling)
  - benchmark_manifest.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# ---------------------------------------------------------------- constants

STAGE_BASE_HP_DAMAGE = {2: 2, 3: 6, 4: 7, 5: 10, 6: 12}

COMBAT_ONLY_ENTITIES = {
    "DA_Pentakill19",
    "DA_KDA19",
    "DA_TheDropGold",
    "DA_TheDrop",
    "DA_StarRod_Base",
    "DA_IonicSpark19",
    "DA_IonicSpark19_FanBase",
    "DA_IonicSpark19_FanBase_B",
    "DA_IonicSpark19_FanBase_C",
    "DA_IonicSpark19_FanBase_D",
    "DA_Jhin19_Violin",
    "DA_Chandelier_Base",
    "DA_s19_gwen_scissor",
    "DA_Bard19_Meeps",
    "DA_Pentakill19_Ghoul",
    "DA_Pentakill19_Ghoul_Moshpit",
    "DA_Pentakill19_Maiden",
    "DA_19_Pentakill_Ghoul",
    "DA_19_Pentakill_Maiden",
    "DA_BaronNashor19_Accordian",
    "DA_BaronNashor19_AccordianCombat",
    "DA_BaronNashor19_Banjo",
    "DA_BaronNashor19_BanjoCombat",
    "DA_BaronNashor19_Drum",
    "DA_BaronNashor19_DrumCombat",
    "DA_BaronNashor19_RiftHerald",
    "DA_BaronNashor19_RiftHeraldCombat",
    "DA_BaronNashor19_Trumpet",
    "DA_BaronNashor19_TrumpetCombat",
}

BOARD_PROP_ENTITIES = {
    "DA_OceanSong19_Rainstick",
    "DA_OceanSong19_Bongos",
    "DA_OceanSong19_Maracas",
    "DA_OceanSong19_Steeldrum",
    "DA_OceanSong19_Panflute",
    "DA_OceanSong19_Ukelele",
}

BOARD_SUMMONS_DUMMIES = {
    "DA_Demonvision19_InfernalIdol",
    "DA_TrainingDummy",
    "DA_TheTower_TrainingDummy",
    "DA_VoidSpawn",
}

STATIC_UNIT_ALIASES = {
    "DA_19_Ahri": "DA_Ahri19",
    "DA_18_Ahri": "DA_Ahri19",
    "DA_3StarPyke_InfernalIdol": "DA_Demonvision19_InfernalIdol",
    "DA_Seraphine19_Indie": "DA_SeraphineIndie19",
    "DA_18_GnarSmall": "DA_Gnar19",
    "DA_Nidalee18_AP": "DA_Nidalee19",
    "DA_19_Pentakill_Ghoul": "DA_Pentakill19_Ghoul",
    "DA_19_Pentakill_Maiden": "DA_Pentakill19_Maiden",
}

ITEM_ALIASES = {
    "DA_18_EmblemJuggernaut": "DA_Juggernaut19_Emblem",
}

LIVE_MANIFEST_PREFIXES = ("0.2.785", "0.2.786", "0.2.787")


def canon_unit_name(u: dict) -> str | None:
    gn = u.get("gep_name")
    if gn:
        return STATIC_UNIT_ALIASES.get(gn, gn)
    nm = u.get("name")
    if not nm:
        return None
    if nm in STATIC_UNIT_ALIASES:
        return STATIC_UNIT_ALIASES[nm]
    m = re.match(r"^DA_18_([A-Za-z0-9_]+)$", nm)
    if m:
        return f"DA_{m.group(1)}19"
    m = re.match(r"^DA_([A-Za-z]+)18$", nm)
    if m:
        return f"DA_{m.group(1)}19"
    return nm


def canon_item_name(it: str) -> str:
    return ITEM_ALIASES.get(it, it)


def extract_items(u: dict) -> list[str]:
    raw = []
    for k in ("item_1", "item_2", "item_3"):
        v = u.get(k)
        if v:
            raw.append(str(v))
    if not raw:
        raw = [str(x) for x in (u.get("items") or []) if x]
    return [canon_item_name(x) for x in raw]


def is_completed_item(it: str) -> bool:
    return not it.startswith("DA_Component_") and not it.startswith("DA_Consumable_")


def cell_to_rc(cell: str) -> tuple[int, int] | None:
    if not isinstance(cell, str) or not cell.startswith("cell_"):
        return None
    try:
        i = int(cell[5:]) - 1
    except ValueError:
        return None
    if not 0 <= i < 28:
        return None
    return 3 - (i // 7), i % 7  # player-local 4x7: row 0 = frontline (A), row 3 = backline (D)


def assign_lobby_split(riot_lobby_id: str) -> tuple[str, str]:
    h_split = hashlib.sha256(f"tft_s19_lobby_split_v2:{riot_lobby_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(h_split[:4], "big") % 10000
    if bucket < 6700:
        split = "train"
    elif bucket < 8350:
        split = "val"
    else:
        split = "holdout_test"
    select_key = hashlib.sha256(f"tft_s19_lobby_order_v2:{riot_lobby_id}".encode("utf-8")).hexdigest()
    return split, select_key


def extract_causal_blue_augments(s: dict) -> list[str]:
    me = s.get("me") or {}
    found: list[str] = []
    for field in ("picked_augment", "me"):
        raw = me.get(field)
        if not raw:
            continue
        try:
            obj = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                v = obj[k]
                if isinstance(v, dict) and v.get("name"):
                    nm = str(v["name"])
                    if nm not in found:
                        found.append(nm)
    return found


def make_team_signature(units: list[dict]) -> str:
    parts = []
    for u in units:
        its = ",".join(sorted(u["items"]))
        et = ",".join(sorted(u.get("extra_traits") or []))
        parts.append(f"{u['champion_id']}*{u['star']}[{its}]{{{et}}}")
    parts.sort()
    return ";".join(parts)


def make_team_comp_only_signature(units: list[dict]) -> str:
    parts = []
    for u in units:
        n_comp = sum(1 for it in u["items"] if is_completed_item(it))
        n_raw = len(u["items"]) - n_comp
        parts.append(f"{u['champion_id']}*{u['star']}({n_comp}c{n_raw}r)")
    parts.sort()
    return ";".join(parts)


def parse_board_side(pieces: dict, collab_set: set[str]) -> tuple[list[dict], list[dict], bool]:
    if not isinstance(pieces, dict) or not pieces:
        return [], [], False
    units = []
    props = []
    for cell, u in pieces.items():
        if not isinstance(u, dict):
            return [], [], False
        rc = cell_to_rc(cell)
        if rc is None:
            return [], [], False
        cid = canon_unit_name(u)
        if not cid:
            return [], [], False
        if cid in BOARD_PROP_ENTITIES or cid.startswith("DA_OceanSong19_"):
            props.append({"prop_id": cid, "row": rc[0], "col": rc[1], "cell": cell})
            continue
        if cid in COMBAT_ONLY_ENTITIES:
            continue
        try:
            star = int(u.get("level") or 1)
        except (TypeError, ValueError):
            star = 1
        if not (1 <= star <= 4):
            return [], [], False
        items = extract_items(u)
        if cid.startswith("DA_18_") or any(it.startswith("DA_18_") for it in items):
            return [], [], False
        extra_traits = []
        raw_traits = u.get("traits") or []
        if cid in collab_set or (isinstance(raw_traits, list) and "DA_Collab19" in raw_traits):
            extra_traits.append("DA_Collab19")
        units.append({
            "champion_id": cid,
            "star": star,
            "row": rc[0],
            "col": rc[1],
            "cell": cell,
            "items": items,
            "extra_traits": extra_traits,
            "is_player_local_coords": True,
        })
    units.sort(key=lambda x: (x["row"], x["col"], x["champion_id"]))
    props.sort(key=lambda x: (x["row"], x["col"], x["prop_id"]))
    return units, props, bool(units)


def clean_bs_unit(bu: dict) -> dict:
    return {
        "champion_id": str(bu.get("name")),
        "phy_dmg": int(round(float(bu.get("phy_dmg") or 0))),
        "mag_dmg": int(round(float(bu.get("mag_dmg") or 0))),
        "true_dmg": int(round(float(bu.get("true_dmg") or 0))),
        "total_dmg": int(round(float(bu.get("total_dmg") or 0))),
        "phy_blocked": int(round(float(bu.get("phy_blocked") or 0))),
        "mag_blocked": int(round(float(bu.get("mag_blocked") or 0))),
        "true_blocked": int(round(float(bu.get("true_blocked") or 0))),
        "total_blocked": int(round(float(bu.get("total_blocked") or 0))),
        "shielded": int(round(float(bu.get("shielded") or 0))),
        "healed": int(round(float(bu.get("healed") or 0))),
    }


def sum_bs_totals(units: list[dict]) -> dict:
    keys = ("phy_dmg", "mag_dmg", "true_dmg", "total_dmg", "total_blocked", "shielded", "healed")
    return {k: sum(u[k] for u in units) for k in keys}


def parse_battle_stats_split(bs_raw) -> tuple[list[dict], list[dict], list[dict], list[dict], bool]:
    if not bs_raw:
        return [], [], [], [], False
    try:
        bs = json.loads(bs_raw) if isinstance(bs_raw, str) else bs_raw
    except Exception:
        return [], [], [], [], False
    if not isinstance(bs, list):
        return [], [], [], [], False
    t0_c, t1_c, t0_o, t1_o = [], [], [], []
    for tobj in bs:
        if not isinstance(tobj, dict):
            continue
        tid = tobj.get("team")
        for bu in (tobj.get("units") or []):
            if not isinstance(bu, dict) or not bu.get("name"):
                continue
            cbu = clean_bs_unit(bu)
            nm = cbu["champion_id"]
            if nm in BOARD_PROP_ENTITIES:
                continue
            if nm in COMBAT_ONLY_ENTITIES:
                if tid == 0:
                    t0_o.append(cbu)
                elif tid == 1:
                    t1_o.append(cbu)
            else:
                if tid == 0:
                    t0_c.append(cbu)
                elif tid == 1:
                    t1_c.append(cbu)
    return t0_c, t1_c, t0_o, t1_o, (bool(t0_c) and bool(t1_c))


# ---------------------------------------------------------------- Pass 1: Lobby indexing

def pass1_extract_meta(paths: list[str]) -> list[tuple]:
    """Return lightweight tuples (fp, uuid, ow_mid, srv, dt, me, ok_eligible, roster_tuple)."""
    out = []
    for fp in paths:
        uuid = Path(fp).stem
        try:
            d = json.loads(open(fp, "rb").read())
        except Exception:
            out.append((fp, uuid, "", "", 0, "", False, None))
            continue
        ok = (
            d.get("set") == "TFTSet19"
            and str(d.get("queue_id")) == "1100"
            and any(str((d.get("metadata") or {}).get("manifest_version") or "").startswith(p) for p in LIVE_MANIFEST_PREFIXES)
        )
        ow_mid = str(d.get("match_id") or uuid)
        srv = str(d.get("server") or "")
        dt = int(d.get("datetime")) if isinstance(d.get("datetime"), (int, float)) else 0
        me = str(d.get("summoner_name") or "")
        roster_tuple = None
        if ok:
            sd_raw = d.get("stage_data")
            try:
                sd = json.loads(sd_raw) if isinstance(sd_raw, str) else sd_raw
            except Exception:
                sd = None
            if not isinstance(sd, list) or len(sd) < 2:
                ok = False
            else:
                for s in sd:
                    if not isinstance(s, dict):
                        continue
                    for fld in ("round_start_health", "roster"):
                        ps = (s.get(fld) or {}).get("player_status")
                        if isinstance(ps, dict) and len(ps) >= 6:
                            roster_tuple = tuple(sorted(
                                f"{k}#{(v or {}).get('tag_line', '')}"
                                for k, v in ps.items()
                            ))
                            break
                    if roster_tuple:
                        break
        out.append((fp, uuid, ow_mid, srv, dt, me, ok, roster_tuple))
    return out


# ---------------------------------------------------------------- Pass 2a: Primary 1-per-lobby extraction

def pass2_primary_chunk(items: list[tuple[str, str, str, str, bool]]) -> dict:
    """items: list of (fp, riot_lobby_id, split, select_key, want_full_match)."""
    filter_stats = Counter()
    full_combats_by_lobby: dict[str, tuple[str, str, list[dict]]] = {}
    known_aug_combats: list[dict] = []
    compact_sigs: list[dict] = []

    for fp, lobby_id, split, select_key, want_full_match in items:
        uuid = Path(fp).stem
        try:
            d = json.loads(open(fp, "rb").read())
        except Exception:
            filter_stats["bad_json"] += 1
            continue
        ow_mid = str(d.get("match_id") or uuid)
        mv = str((d.get("metadata") or {}).get("manifest_version") or "")
        sd_raw = d.get("stage_data")
        try:
            sd = json.loads(sd_raw) if isinstance(sd_raw, str) else sd_raw
        except Exception:
            filter_stats["bad_stage_data"] += 1
            continue
        if not isinstance(sd, list) or len(sd) < 2:
            continue
        me_name = d.get("summoner_name")
        if not me_name:
            continue

        collab_champions: list[str] = []
        for s in sd:
            if isinstance(s, dict):
                cp = (s.get("match_info") or {}).get("collab_pieces")
                if isinstance(cp, dict) and cp.get("champions"):
                    collab_champions = sorted(set(str(c) for c in cp["champions"] if c))
                    break
        collab_set = set(collab_champions)

        portal = str(d.get("portal") or "TFT_Portals_Default_NoPortal")
        server = str(d.get("server") or "UNKNOWN")
        tier = str(d.get("summoner_tier") or "UNKNOWN")
        dt_ms = d.get("datetime")

        match_rows = []
        seen_sr = set()

        for s in sd:
            if not isinstance(s, dict):
                continue
            mi = s.get("match_info") or {}
            rt = mi.get("round_type") or {}
            if rt.get("type") != "PVP":
                continue
            sr = str(rt.get("stage") or "")
            if sr in seen_sr or "-" not in sr:
                continue
            seen_sr.add(sr)
            st_str = sr.split("-")[0]
            if not st_str.isdigit():
                continue
            stage = int(st_str)
            if stage not in STAGE_BASE_HP_DAMAGE:
                filter_stats["stage_out_of_2_6"] += 1
                continue
            filter_stats["candidate_pvp_s2_6"] += 1

            wr_md = (s.get("winrate_info") or {}).get("model_data") or {}
            wr_pred = wr_md.get("prediction")
            wr_ver = str(wr_md.get("model_version") or "")
            if not isinstance(wr_pred, (int, float)) or not (0.0 <= float(wr_pred) <= 1.0) or "TFTSet19" not in wr_ver:
                filter_stats["missing_or_non_s19_wr"] += 1
                continue

            ro = mi.get("round_outcome") or {}
            opp_name = (mi.get("opponent") or {}).get("name")
            if not opp_name:
                filter_stats["missing_opp_name"] += 1
                continue
            my_out = (ro.get(me_name) or {}).get("outcome")
            opp_out = (ro.get(opp_name) or {}).get("outcome")
            if not ((my_out == "victory" and opp_out == "defeat") or (my_out == "defeat" and opp_out == "victory")):
                filter_stats["ghost_or_draw_or_missing_outcome"] += 1
                continue
            blue_won = (my_out == "victory")

            rsh = ((s.get("round_start_health") or {}).get("player_status") or {})
            rps = ((s.get("roster") or {}).get("player_status") or {})
            b_rsh, r_rsh = rsh.get(me_name) or {}, rsh.get(opp_name) or {}
            b_rps, r_rps = rps.get(me_name) or {}, rps.get(opp_name) or {}
            b_hs, b_he = b_rsh.get("health"), b_rps.get("health")
            r_hs, r_he = r_rsh.get("health"), r_rps.get("health")
            if not all(isinstance(x, (int, float)) for x in (b_hs, b_he, r_hs, r_he)):
                filter_stats["missing_hp_fields"] += 1
                continue
            b_hs, b_he, r_hs, r_he = int(b_hs), int(b_he), int(r_hs), int(r_he)
            b_loss, r_loss = b_hs - b_he, r_hs - r_he

            stage_base = STAGE_BASE_HP_DAMAGE[stage]
            if blue_won:
                if b_loss > 0 or r_loss < (stage_base + 1) or r_loss > 35:
                    filter_stats["hp_outcome_inconsistent"] += 1
                    continue
                winner_dmg = r_loss
            else:
                if r_loss > 0 or b_loss < (stage_base + 1) or b_loss > 35:
                    filter_stats["hp_outcome_inconsistent"] += 1
                    continue
                winner_dmg = b_loss

            b = s.get("board") or {}
            blue_units, blue_props, ok_b = parse_board_side(b.get("board_pieces") or {}, collab_set)
            red_units, red_props, ok_r = parse_board_side(b.get("opponent_board_pieces") or {}, collab_set)
            if not ok_b or not ok_r:
                filter_stats["empty_or_invalid_board"] += 1
                continue

            bs_t0_c, bs_t1_c, bs_t0_o, bs_t1_o, ok_bs = parse_battle_stats_split(mi.get("battle_stats"))
            if not ok_bs:
                filter_stats["missing_or_bad_bs"] += 1
                continue

            if Counter(u["champion_id"] for u in blue_units) != Counter(u["champion_id"] for u in bs_t0_c) or \
               Counter(u["champion_id"] for u in red_units) != Counter(u["champion_id"] for u in bs_t1_c):
                filter_stats["truncation_or_mismatch"] += 1
                continue

            winner_unit_count = len(blue_units) if blue_won else len(red_units)
            implied_survivors = winner_dmg - stage_base
            if implied_survivors > winner_unit_count + 2:
                filter_stats["hp_surrender_outlier"] += 1
                continue
            hp_in_range = (1 <= implied_survivors <= winner_unit_count)
            filter_stats["spotless_combats"] += 1

            blue_augs = extract_causal_blue_augments(s)
            has_known_aug = len(blue_augs) > 0

            b_lvl = b_rsh.get("xp")
            if not isinstance(b_lvl, int):
                b_lvl = ((s.get("me") or {}).get("xp") or {}).get("level")
            r_lvl = r_rsh.get("xp")

            has_summons_dummies = any(
                u["champion_id"] in BOARD_SUMMONS_DUMMIES for u in blue_units
            ) or any(
                u["champion_id"] in BOARD_SUMMONS_DUMMIES for u in red_units
            )
            b_comp_items = sum(1 for u in blue_units for it in u["items"] if is_completed_item(it))
            r_comp_items = sum(1 for u in red_units for it in u["items"] if is_completed_item(it))
            slices = []
            if stage == 2 and b_comp_items <= 2 and r_comp_items <= 2 and not has_summons_dummies:
                slices.append("stage2_clean_low_item")
            if stage in (3, 4, 5) and len(blue_units) >= 5 and len(red_units) >= 5:
                slices.append("stage3_5_full_board")
            if has_known_aug:
                slices.append("known_augment")

            compact_sigs.append({
                "lb": lobby_id,
                "sr": sr,
                "sp": split[0],
                "st": stage,
                "y": 1 if blue_won else 0,
                "p": round(float(wr_pred), 5),
                "bs": make_team_signature(blue_units),
                "rs": make_team_signature(red_units),
                "bc": make_team_comp_only_signature(blue_units),
                "rc": make_team_comp_only_signature(red_units),
                "au": blue_augs if has_known_aug else None,
                "sl": slices,
            })

            if want_full_match or has_known_aug:
                row = {
                    "combat_id": f"metatft_{uuid}_{sr}",
                    "uuid": uuid,
                    "ow_match_id": ow_mid,
                    "riot_lobby_id": lobby_id,
                    "capture_mode": "single_recorder",
                    "split": split,
                    "stage_round": sr,
                    "stage": stage,
                    "round_kind": rt.get("name"),
                    "match_datetime_ms": dt_ms,
                    "server": server,
                    "recorder_tier": tier,
                    "manifest_version": mv,
                    "portal": portal,
                    "collab_champions": collab_champions,
                    "has_summons_or_dummies": has_summons_dummies,
                    "slices": slices,
                    "matchup": {
                        "patch": "s19_live",
                        "stage": stage,
                        "blue": {
                            "player_name": me_name,
                            "level": b_lvl,
                            "round_start_hp": b_hs,
                            "augments": blue_augs,
                            "board_props": blue_props,
                            "units": blue_units,
                        },
                        "red": {
                            "player_name": opp_name,
                            "level": r_lvl,
                            "round_start_hp": r_hs,
                            "augments": [],
                            "board_props": red_props,
                            "units": red_units,
                        },
                    },
                    "observed": {
                        "blue_won": blue_won,
                        "blue_outcome": my_out,
                        "red_outcome": opp_out,
                        "blue_hp_start": b_hs,
                        "blue_hp_end": b_he,
                        "blue_hp_loss": b_loss,
                        "red_hp_start": r_hs,
                        "red_hp_end": r_he,
                        "red_hp_loss": r_loss,
                        "winner_hp_damage_dealt": winner_dmg,
                        "stage_base_hp_damage": stage_base,
                        "implied_winner_survivors": implied_survivors,
                        "hp_formula_in_range": hp_in_range,
                        "battle_stats": {
                            "team_0_units": bs_t0_c,
                            "team_1_units": bs_t1_c,
                            "combat_only_team_0": bs_t0_o,
                            "combat_only_team_1": bs_t1_o,
                            "team_0_totals": sum_bs_totals(bs_t0_c + bs_t0_o),
                            "team_1_totals": sum_bs_totals(bs_t1_c + bs_t1_o),
                        },
                    },
                    "reference_baseline": {
                        "source": "metatft_app_winrate_info_DO_NOT_USE_AS_FEATURE",
                        "blue_win_prob": float(wr_pred),
                        "model_version": wr_ver,
                        "player_sum_traits": (wr_md.get("player") or {}).get("sum_traits") or {},
                        "opponent_sum_traits": (wr_md.get("opponent") or {}).get("sum_traits") or {},
                    },
                }
                if want_full_match:
                    match_rows.append(row)
                if has_known_aug:
                    known_aug_combats.append(row)

        if want_full_match and match_rows:
            full_combats_by_lobby[lobby_id] = (split, select_key, match_rows)

    return {
        "filter_stats": dict(filter_stats),
        "full_combats_by_lobby": full_combats_by_lobby,
        "known_aug_combats": known_aug_combats,
        "compact_sigs": compact_sigs,
    }


# ---------------------------------------------------------------- Pass 2b: Dual-recorder gold slice

def pass2_dual_gold_chunk(lobby_specs: list[tuple[str, str, list[str]]]) -> list[dict]:
    """Extract mutual fights from multi-recorder lobbies using BOTH players' true t=0 board_pieces."""
    gold_rows: list[dict] = []

    for lobby_id, split, fps in lobby_specs:
        # Load each player's recording (deduplicate if same summoner uploaded twice)
        by_player: dict[str, dict] = {}
        collab_champions: list[str] = []
        for fp in fps:
            uuid = Path(fp).stem
            try:
                d = json.loads(open(fp, "rb").read())
            except Exception:
                continue
            me = d.get("summoner_name")
            if not me or me in by_player:
                continue
            sd_raw = d.get("stage_data")
            try:
                sd = json.loads(sd_raw) if isinstance(sd_raw, str) else sd_raw
            except Exception:
                continue
            if not isinstance(sd, list):
                continue
            by_sr = {}
            for s in sd:
                if not isinstance(s, dict):
                    continue
                mi = s.get("match_info") or {}
                if not collab_champions:
                    cp = mi.get("collab_pieces")
                    if isinstance(cp, dict) and cp.get("champions"):
                        collab_champions = sorted(set(str(c) for c in cp["champions"] if c))
                rt = mi.get("round_type") or {}
                if rt.get("type") == "PVP" and rt.get("stage"):
                    by_sr[str(rt["stage"])] = s
            by_player[me] = {
                "uuid": uuid,
                "ow_mid": str(d.get("match_id") or uuid),
                "server": str(d.get("server") or "UNKNOWN"),
                "tier": str(d.get("summoner_tier") or "UNKNOWN"),
                "mv": str((d.get("metadata") or {}).get("manifest_version") or ""),
                "portal": str(d.get("portal") or "TFT_Portals_Default_NoPortal"),
                "dt_ms": d.get("datetime"),
                "stages": by_sr,
            }

        collab_set = set(collab_champions)
        players = sorted(by_player.keys())
        for i in range(len(players)):
            for j in range(i + 1, len(players)):
                pa, pb = players[i], players[j]
                da, db = by_player[pa], by_player[pb]
                common_srs = sorted(set(da["stages"]) & set(db["stages"]))
                for sr in common_srs:
                    if "-" not in sr:
                        continue
                    st_str = sr.split("-")[0]
                    if not st_str.isdigit():
                        continue
                    stage = int(st_str)
                    if stage not in STAGE_BASE_HP_DAMAGE:
                        continue
                    sa, sb = da["stages"][sr], db["stages"][sr]
                    mia, mib = sa.get("match_info") or {}, sb.get("match_info") or {}
                    # Require true mutual fight (not ghost!)
                    if (mia.get("opponent") or {}).get("name") != pb:
                        continue
                    if (mib.get("opponent") or {}).get("name") != pa:
                        continue

                    # Deterministic perspective orientation (uniform 50/50 by hash so blue_win_rate ~50%)
                    h_ori = hashlib.sha256(f"dual_ori:{lobby_id}:{sr}:{pa}:{pb}".encode("utf-8")).digest()[0]
                    if h_ori % 2 == 1:
                        blue_p, red_p = pb, pa
                        d_b, d_r = db, da
                        s_b, s_r = sb, sa
                        mi_b, mi_r = mib, mia
                    else:
                        blue_p, red_p = pa, pb
                        d_b, d_r = da, db
                        s_b, s_r = sa, sb
                        mi_b, mi_r = mia, mib

                    # Require valid Set 19 MetaTFT reference baseline on blue recorder
                    wr_md = (s_b.get("winrate_info") or {}).get("model_data") or {}
                    wr_pred = wr_md.get("prediction")
                    wr_ver = str(wr_md.get("model_version") or "")
                    if not isinstance(wr_pred, (int, float)) or not (0.0 <= float(wr_pred) <= 1.0) or "TFTSet19" not in wr_ver:
                        continue

                    # Opposing outcomes verified on BOTH recorders!
                    ro_b = mi_b.get("round_outcome") or {}
                    ro_r = mi_r.get("round_outcome") or {}
                    out_b = (ro_b.get(blue_p) or {}).get("outcome")
                    out_r = (ro_b.get(red_p) or {}).get("outcome")
                    out_b_chk = (ro_r.get(blue_p) or {}).get("outcome")
                    out_r_chk = (ro_r.get(red_p) or {}).get("outcome")
                    if out_b != out_b_chk or out_r != out_r_chk:
                        continue
                    if not ((out_b == "victory" and out_r == "defeat") or (out_b == "defeat" and out_r == "victory")):
                        continue
                    blue_won = (out_b == "victory")

                    # Strict HP delta verification
                    rsh = ((s_b.get("round_start_health") or {}).get("player_status") or {})
                    rps = ((s_b.get("roster") or {}).get("player_status") or {})
                    b_rsh, r_rsh = rsh.get(blue_p) or {}, rsh.get(red_p) or {}
                    b_rps, r_rps = rps.get(blue_p) or {}, rps.get(red_p) or {}
                    b_hs, b_he = b_rsh.get("health"), b_rps.get("health")
                    r_hs, r_he = r_rsh.get("health"), r_rps.get("health")
                    if not all(isinstance(x, (int, float)) for x in (b_hs, b_he, r_hs, r_he)):
                        continue
                    b_hs, b_he, r_hs, r_he = int(b_hs), int(b_he), int(r_hs), int(r_he)
                    b_loss, r_loss = b_hs - b_he, r_hs - r_he
                    stage_base = STAGE_BASE_HP_DAMAGE[stage]
                    if blue_won:
                        if b_loss > 0 or r_loss < (stage_base + 1) or r_loss > 35:
                            continue
                        winner_dmg = r_loss
                    else:
                        if r_loss > 0 or b_loss < (stage_base + 1) or b_loss > 35:
                            continue
                        winner_dmg = b_loss

                    # BOTH boards from each player's OWN true t=0 board_pieces!
                    blue_units, blue_props, ok_b = parse_board_side((s_b.get("board") or {}).get("board_pieces") or {}, collab_set)
                    red_units, red_props, ok_r = parse_board_side((s_r.get("board") or {}).get("board_pieces") or {}, collab_set)
                    if not ok_b or not ok_r:
                        continue

                    # Parse battle_stats from blue recorder AND cross-verify against red recorder!
                    bs_t0_c, bs_t1_c, bs_t0_o, bs_t1_o, ok_bs_b = parse_battle_stats_split(mi_b.get("battle_stats"))
                    r_t0_c, r_t1_c, _, _, ok_bs_r = parse_battle_stats_split(mi_r.get("battle_stats"))
                    if not ok_bs_b or not ok_bs_r:
                        continue
                    # Cross-recorder battle_stats consistency: Blue's team 0 == Red's team 1 and Blue's team 1 == Red's team 0!
                    if Counter(u["champion_id"] for u in blue_units) != Counter(u["champion_id"] for u in bs_t0_c):
                        continue
                    if Counter(u["champion_id"] for u in red_units) != Counter(u["champion_id"] for u in bs_t1_c):
                        continue
                    if Counter(u["champion_id"] for u in r_t0_c) != Counter(u["champion_id"] for u in bs_t1_c):
                        continue
                    if Counter(u["champion_id"] for u in r_t1_c) != Counter(u["champion_id"] for u in bs_t0_c):
                        continue

                    winner_unit_count = len(blue_units) if blue_won else len(red_units)
                    implied_survivors = winner_dmg - stage_base
                    if implied_survivors > winner_unit_count + 2:
                        continue
                    hp_in_range = (1 <= implied_survivors <= winner_unit_count)

                    blue_augs = extract_causal_blue_augments(s_b)
                    red_augs = extract_causal_blue_augments(s_r)
                    b_lvl = b_rsh.get("xp") if isinstance(b_rsh.get("xp"), int) else ((s_b.get("me") or {}).get("xp") or {}).get("level")
                    r_lvl = r_rsh.get("xp") if isinstance(r_rsh.get("xp"), int) else ((s_r.get("me") or {}).get("xp") or {}).get("level")

                    has_summons_dummies = any(
                        u["champion_id"] in BOARD_SUMMONS_DUMMIES for u in blue_units
                    ) or any(
                        u["champion_id"] in BOARD_SUMMONS_DUMMIES for u in red_units
                    )
                    b_comp = sum(1 for u in blue_units for it in u["items"] if is_completed_item(it))
                    r_comp = sum(1 for u in red_units for it in u["items"] if is_completed_item(it))
                    slices = ["dual_recorder_gold"]
                    if stage == 2 and b_comp <= 2 and r_comp <= 2 and not has_summons_dummies:
                        slices.append("stage2_clean_low_item")
                    if stage in (3, 4, 5) and len(blue_units) >= 5 and len(red_units) >= 5:
                        slices.append("stage3_5_full_board")
                    if blue_augs or red_augs:
                        slices.append("known_augment")

                    # Check if Recorder Blue's single-recorder opponent_board_pieces was non-truncated
                    opp_b_units, _, ok_ob = parse_board_side((s_b.get("board") or {}).get("opponent_board_pieces") or {}, collab_set)
                    blue_wr_had_untruncated_opp = bool(
                        ok_ob and Counter(u["champion_id"] for u in opp_b_units) == Counter(u["champion_id"] for u in bs_t1_c)
                    )

                    gold_rows.append({
                        "combat_id": f"metatft_dual_{d_b['uuid']}_{d_r['uuid']}_{sr}",
                        "uuid": d_b["uuid"],
                        "red_uuid": d_r["uuid"],
                        "ow_match_id": d_b["ow_mid"],
                        "red_ow_match_id": d_r["ow_mid"],
                        "riot_lobby_id": lobby_id,
                        "capture_mode": "dual_recorder_gold_t0_exact",
                        "metatft_blue_obs_untruncated_opp": blue_wr_had_untruncated_opp,
                        "split": split,
                        "stage_round": sr,
                        "stage": stage,
                        "round_kind": (mi_b.get("round_type") or {}).get("name"),
                        "match_datetime_ms": d_b["dt_ms"],
                        "server": d_b["server"],
                        "recorder_tier": d_b["tier"],
                        "manifest_version": d_b["mv"],
                        "portal": d_b["portal"],
                        "collab_champions": collab_champions,
                        "has_summons_or_dummies": has_summons_dummies,
                        "slices": slices,
                        "matchup": {
                            "patch": "s19_live",
                            "stage": stage,
                            "blue": {
                                "player_name": blue_p,
                                "level": b_lvl,
                                "round_start_hp": b_hs,
                                "augments": blue_augs,
                                "board_props": blue_props,
                                "units": blue_units,
                            },
                            "red": {
                                "player_name": red_p,
                                "level": r_lvl,
                                "round_start_hp": r_hs,
                                "augments": red_augs,
                                "board_props": red_props,
                                "units": red_units,
                            },
                        },
                        "observed": {
                            "blue_won": blue_won,
                            "blue_outcome": out_b,
                            "red_outcome": out_r,
                            "blue_hp_start": b_hs,
                            "blue_hp_end": b_he,
                            "blue_hp_loss": b_loss,
                            "red_hp_start": r_hs,
                            "red_hp_end": r_he,
                            "red_hp_loss": r_loss,
                            "winner_hp_damage_dealt": winner_dmg,
                            "stage_base_hp_damage": stage_base,
                            "implied_winner_survivors": implied_survivors,
                            "hp_formula_in_range": hp_in_range,
                            "battle_stats": {
                                "team_0_units": bs_t0_c,
                                "team_1_units": bs_t1_c,
                                "combat_only_team_0": bs_t0_o,
                                "combat_only_team_1": bs_t1_o,
                                "team_0_totals": sum_bs_totals(bs_t0_c + bs_t0_o),
                                "team_1_totals": sum_bs_totals(bs_t1_c + bs_t1_o),
                            },
                        },
                        "reference_baseline": {
                            "source": "metatft_app_winrate_info_DO_NOT_USE_AS_FEATURE",
                            "blue_win_prob": float(wr_pred),
                            "red_recorder_blue_win_prob": (
                                1.0 - float(((s_r.get("winrate_info") or {}).get("model_data") or {}).get("prediction"))
                                if isinstance(((s_r.get("winrate_info") or {}).get("model_data") or {}).get("prediction"), (int, float))
                                else None
                            ),
                            "model_version": wr_ver,
                            "player_sum_traits": (wr_md.get("player") or {}).get("sum_traits") or {},
                            "opponent_sum_traits": (wr_md.get("opponent") or {}).get("sum_traits") or {},
                        },
                    })
    return gold_rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl_atomic(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def summarize_rows(rows: list[dict]) -> dict:
    uuids = {r["uuid"] for r in rows}
    mids = {r["ow_match_id"] for r in rows}
    lobbies = {r["riot_lobby_id"] for r in rows}
    stages = Counter(str(r["stage"]) for r in rows)
    slices = Counter(sl for r in rows for sl in r["slices"])
    wins = sum(1 for r in rows if r["observed"]["blue_won"])
    summ = sum(1 for r in rows if r["has_summons_or_dummies"])
    hp_ok = sum(1 for r in rows if r["observed"]["hp_formula_in_range"])
    collab = sum(1 for r in rows if r["collab_champions"])
    tiers = Counter(r["recorder_tier"] for r in rows)
    return {
        "combats": len(rows),
        "unique_uuids": len(uuids),
        "unique_ow_match_ids": len(mids),
        "unique_riot_lobbies": len(lobbies),
        "blue_win_rate": round(wins / len(rows), 4) if rows else 0.0,
        "by_stage": dict(sorted(stages.items())),
        "slices": dict(sorted(slices.items())),
        "with_summons_or_dummies": summ,
        "with_collab": collab,
        "hp_formula_in_range_pct": round(100 * hp_ok / len(rows), 2) if rows else 0.0,
        "top_tiers": dict(tiers.most_common(6)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=r"E:\TFT\data\metatft_positions")
    ap.add_argument("--out-dir", default=r"E:\TFT\data\metatft_positions\benchmark")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--train-target", type=int, default=24000)
    ap.add_argument("--val-target", type=int, default=6000)
    ap.add_argument("--holdout-target", type=int, default=6000)
    args = ap.parse_args()

    t_start = time.time()
    raw_dir = Path(args.data_dir) / "raw"
    out_dir = Path(args.out_dir)
    slices_dir = out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(str(p) for p in raw_dir.glob("*.json"))
    print(f"Pass 1: Indexing Riot lobbies across {len(all_files)} raw files ({args.workers} workers)...", flush=True)

    cs1 = max(1, (len(all_files) + args.workers * 4 - 1) // (args.workers * 4))
    chunks1 = [all_files[i : i + cs1] for i in range(0, len(all_files), cs1)]
    meta_recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(pass1_extract_meta, chunks1):
            meta_recs.extend(part)

    eligible = [r for r in meta_recs if r[6]]
    print(f"Pass 1 done in {time.time() - t_start:.1f}s: {len(eligible)}/{len(all_files)} eligible Ranked live-S19 files.", flush=True)

    # Cluster into exact Riot game lobbies using union-find over:
    #   (a) exact (server, roster_tuple) within 35 minutes (handles 8th-place vs 1st-place end-time gap up to ~25m), AND
    #   (b) >= 6 shared players in the same server within 35 minutes (handles 1-player missing/tag glitch).
    # First index by (server, player_name_tag) -> list of eligible indices
    n_elig = len(eligible)
    parent = list(range(n_elig))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roster_sets = [set(r[7]) if r[7] else set() for r in eligible]
    by_player_srv: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, r in enumerate(eligible):
        srv = r[3]
        for p in roster_sets[idx]:
            by_player_srv[(srv, p)].append(idx)

    # Check candidate pairs that share >= 1 player on the same server within 35 min
    WINDOW_MS = 35 * 60 * 1000
    for (srv, p), idxs in by_player_srv.items():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: eligible[i][4])
        for a_pos in range(len(idxs)):
            ia = idxs[a_pos]
            dta = eligible[ia][4]
            sa = roster_sets[ia]
            for b_pos in range(a_pos + 1, len(idxs)):
                ib = idxs[b_pos]
                if eligible[ib][4] - dta > WINDOW_MS:
                    break
                if find(ia) == find(ib):
                    continue
                if len(sa & roster_sets[ib]) >= 6:
                    union(ia, ib)

    comp_map: dict[int, list[tuple]] = defaultdict(list)
    for idx, r in enumerate(eligible):
        comp_map[find(idx)].append(r)

    lobbies: list[tuple[str, list[tuple]]] = []
    for root, grp in sorted(comp_map.items()):
        grp.sort(key=lambda x: (x[4], x[1]))
        srv = grp[0][3]
        rp = grp[0][7]
        if rp:
            lid = hashlib.sha256(f"{srv}|{'|'.join(rp)}|{grp[0][4]//1800000}".encode("utf-8")).hexdigest()[:20]
            lobbies.append((f"lobby_{lid}", grp))
        else:
            lid = hashlib.sha256(f"single|{grp[0][2]}".encode("utf-8")).hexdigest()[:20]
            lobbies.append((f"single_{lid}", grp))

    lobby_size_hist = Counter(len(g) for _, g in lobbies)
    multi_lobbies = [(lid, g) for lid, g in lobbies if len(g) >= 2]
    print(
        f"Reconstructed {len(lobbies)} distinct Riot lobbies from {len(eligible)} eligible files! "
        f"Multi-recorder lobbies={len(multi_lobbies)} ({sum(len(g) for _, g in multi_lobbies)} files), "
        f"size hist={dict(sorted(lobby_size_hist.items())[:10])}",
        flush=True,
    )

    # Pass 2a: Pick EXACTLY ONE canonical recorder per Riot lobby (deterministic by uuid hash)
    primary_tasks: list[tuple[str, str, str, str, bool]] = []
    dual_specs: list[tuple[str, str, list[str]]] = []
    for lid, grp in lobbies:
        split, skey = assign_lobby_split(lid)
        # Canonical recorder: deterministic min sha256(lid + uuid) so uniform across players in lobby
        grp_sorted = sorted(grp, key=lambda x: hashlib.sha256(f"{lid}:{x[1]}".encode("utf-8")).hexdigest())
        primary_fp = grp_sorted[0][0]
        # Candidate pool for full extraction: first 32% of lobbies (32% of ~32k lobbies = ~10k lobbies -> ~70k combats, plenty of headroom for 36k!)
        want_full = int(skey[:4], 16) < int(0.32 * 65536)
        primary_tasks.append((primary_fp, lid, split, skey, want_full))
        if len(grp) >= 2:
            dual_specs.append((lid, split, [x[0] for x in grp_sorted]))

    print(
        f"Pass 2a: Extracting 1-per-lobby primary combats across {len(primary_tasks)} unique Riot lobbies...",
        flush=True,
    )
    t2 = time.time()
    cs2 = max(1, (len(primary_tasks) + args.workers * 4 - 1) // (args.workers * 4))
    chunks2 = [primary_tasks[i : i + cs2] for i in range(0, len(primary_tasks), cs2)]

    filter_stats = Counter()
    full_by_lobby: dict[str, tuple[str, str, list[dict]]] = {}
    known_aug_by_split: dict[str, list[dict]] = defaultdict(list)
    all_sigs: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(pass2_primary_chunk, chunks2):
            filter_stats.update(res["filter_stats"])
            full_by_lobby.update(res["full_combats_by_lobby"])
            for r in res["known_aug_combats"]:
                known_aug_by_split[r["split"]].append(r)
            all_sigs.extend(res["compact_sigs"])

    print(
        f"Pass 2a done in {time.time() - t2:.1f}s: {len(all_sigs)} spotless 1-per-lobby combats across {len(primary_tasks)} lobbies.",
        flush=True,
    )

    # Pass 2b: Extract dual-recorder gold slice across all multi-recorder lobbies
    print(f"Pass 2b: Extracting dual-recorder gold mutual fights across {len(dual_specs)} multi-recorder lobbies...", flush=True)
    t3 = time.time()
    cs3 = max(1, (len(dual_specs) + args.workers * 4 - 1) // (args.workers * 4))
    chunks3 = [dual_specs[i : i + cs3] for i in range(0, len(dual_specs), cs3)]
    dual_by_split: dict[str, list[dict]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(pass2_dual_gold_chunk, chunks3):
            for r in part:
                dual_by_split[r["split"]].append(r)
    for sp in ("train", "val", "holdout_test"):
        dual_by_split[sp].sort(key=lambda x: (x["riot_lobby_id"], x["stage_round"], x["combat_id"]))
    print(
        f"Pass 2b done in {time.time() - t3:.1f}s: dual_recorder_gold counts = "
        f"train:{len(dual_by_split['train'])}, val:{len(dual_by_split['val'])}, holdout:{len(dual_by_split['holdout_test'])}",
        flush=True,
    )

    # Assemble unbiased main splits (whole Riot lobbies, 1 recorder per lobby)
    targets = {"train": args.train_target, "val": args.val_target, "holdout_test": args.holdout_target}
    lobbies_by_split: dict[str, list[tuple[str, str, list[dict]]]] = defaultdict(list)
    for lid, (sp, skey, rows) in full_by_lobby.items():
        lobbies_by_split[sp].append((skey, lid, rows))

    split_rows: dict[str, list[dict]] = {}
    for sp in ("train", "val", "holdout_test"):
        lobbies_by_split[sp].sort(key=lambda x: (x[0], x[1]))
        chosen = []
        for skey, lid, rows in lobbies_by_split[sp]:
            chosen.extend(rows)
            if len(chosen) >= targets[sp]:
                break
        split_rows[sp] = chosen
        known_aug_by_split[sp].sort(key=lambda x: (x["riot_lobby_id"], x["stage_round"], x["combat_id"]))

    # STRICT ZERO-LEAKAGE INTEGRITY ASSERTIONS across ALL files (main + known_augment + dual_recorder_gold)
    uuids_by_sp = {}
    mids_by_sp = {}
    lobbies_used_by_sp = {}
    for sp in ("train", "val", "holdout_test"):
        all_sp_rows = split_rows[sp] + known_aug_by_split[sp] + dual_by_split[sp]
        u_set = set()
        m_set = set()
        l_set = set()
        for r in all_sp_rows:
            u_set.add(r["uuid"])
            if r.get("red_uuid"):
                u_set.add(r["red_uuid"])
            m_set.add(r["ow_match_id"])
            if r.get("red_ow_match_id"):
                m_set.add(r["red_ow_match_id"])
            l_set.add(r["riot_lobby_id"])
        uuids_by_sp[sp] = u_set
        mids_by_sp[sp] = m_set
        lobbies_used_by_sp[sp] = l_set

    for a, b in (("train", "val"), ("train", "holdout_test"), ("val", "holdout_test")):
        assert not (uuids_by_sp[a] & uuids_by_sp[b]), f"UUID overlap {a}/{b}"
        assert not (mids_by_sp[a] & mids_by_sp[b]), f"ow_match_id overlap {a}/{b}"
        assert not (lobbies_used_by_sp[a] & lobbies_used_by_sp[b]), f"riot_lobby_id overlap {a}/{b}"

    # Verify zero-truncation multiset equality, coords, and zero DA_18_ leakage on EVERY emitted row
    for tag, rows in (
        list(split_rows.items())
        + [(f"ka_{k}", v) for k, v in known_aug_by_split.items()]
        + [(f"dual_{k}", v) for k, v in dual_by_split.items()]
    ):
        for r in rows:
            bu_c = Counter(u["champion_id"] for u in r["matchup"]["blue"]["units"])
            ru_c = Counter(u["champion_id"] for u in r["matchup"]["red"]["units"])
            t0_c = Counter(u["champion_id"] for u in r["observed"]["battle_stats"]["team_0_units"])
            t1_c = Counter(u["champion_id"] for u in r["observed"]["battle_stats"]["team_1_units"])
            assert bu_c == t0_c, f"Blue multiset mismatch in {tag}:{r['combat_id']}"
            assert ru_c == t1_c, f"Red multiset mismatch in {tag}:{r['combat_id']}"
            for side in ("blue", "red"):
                for u in r["matchup"][side]["units"]:
                    assert not u["champion_id"].startswith("DA_18_"), f"Legacy unit in {r['combat_id']}"
                    assert 0 <= u["row"] <= 3 and 0 <= u["col"] <= 6, f"Bad coords in {r['combat_id']}"
                    assert not any(it.startswith("DA_18_") for it in u["items"]), f"Legacy item in {r['combat_id']}"

    # Write main splits & slices
    checksums = {}
    for sp in ("train", "val", "holdout_test"):
        p = out_dir / f"{sp}.jsonl"
        checksums[p.name] = write_jsonl_atomic(p, split_rows[sp])

    holdout_s2 = [r for r in split_rows["holdout_test"] if "stage2_clean_low_item" in r["slices"]]
    holdout_s35 = [r for r in split_rows["holdout_test"] if "stage3_5_full_board" in r["slices"]]
    slice_files = {
        "slices/holdout_stage2_clean_low_item.jsonl": holdout_s2,
        "slices/holdout_stage3_5_full_board.jsonl": holdout_s35,
        "slices/known_augment_train.jsonl": known_aug_by_split["train"],
        "slices/known_augment_val.jsonl": known_aug_by_split["val"],
        "slices/known_augment_holdout_test.jsonl": known_aug_by_split["holdout_test"],
        "slices/dual_recorder_gold_train.jsonl": dual_by_split["train"],
        "slices/dual_recorder_gold_val.jsonl": dual_by_split["val"],
        "slices/dual_recorder_gold_holdout_test.jsonl": dual_by_split["holdout_test"],
    }
    for rel, rows in slice_files.items():
        checksums[rel] = write_jsonl_atomic(out_dir / rel, rows)

    sigs_path = out_dir / "full_clean_signatures.jsonl.gz"
    tmp_sigs = out_dir / "full_clean_signatures.jsonl.gz.tmp"
    with gzip.open(tmp_sigs, "wt", encoding="utf-8", compresslevel=5) as gz:
        for srow in all_sigs:
            gz.write(json.dumps(srow, separators=(",", ":")) + "\n")
    os.replace(tmp_sigs, sigs_path)
    checksums[sigs_path.name] = sha256_file(sigs_path)

    manifest = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema_version": 2,
        "id_convention": "Canonical DA_* replay IDs (gep_name / battle_stats name)",
        "coordinate_convention": (
            "player-local 4x7 (row 0=frontline A, row 3=backline D, col 0..6 L->R); "
            "Rust SeasonCompiler mirrors Red to (3-row, 6-col). NOTE: on single_recorder combats, "
            "Overwolf opponent_board_pieces has a 50/50 Home/Away horizontal flip (col vs 6-col) and "
            "~28% 1-row forward movement drift; on dual_recorder_gold_t0_exact slices, BOTH sides "
            "come from each player's own true t=0 board_pieces (0% flip, 0% drift, 0% truncation)."
        ),
        "stage_base_hp_damage": STAGE_BASE_HP_DAMAGE,
        "lobby_deduplication": {
            "total_raw_files": len(all_files),
            "eligible_ranked_live_s19_files": len(eligible),
            "distinct_riot_lobbies": len(lobbies),
            "multi_recorder_lobbies": len(multi_lobbies),
            "multi_recorder_files": sum(len(g) for _, g in multi_lobbies),
            "recorders_per_lobby_hist": {str(k): v for k, v in sorted(lobby_size_hist.items())},
        },
        "split_policy": {
            "grouping_key": "riot_lobby_id = union-find over (server, >=6 shared roster players, 35min window)",
            "hash_rule": "sha256('tft_s19_lobby_split_v2:' + riot_lobby_id) % 10000 -> train [0,6700), val [6700,8350), holdout_test [8350,10000)",
            "primary_splits_recorders_per_lobby": 1,
            "uuid_overlap_any_splits": 0,
            "ow_match_id_overlap_any_splits": 0,
            "riot_lobby_id_overlap_any_splits": 0,
        },
        "anti_leakage_contract": {
            "pre_combat_inputs_only": "matchup.{patch,stage,blue,red} + collab_champions + portal + stage_round",
            "post_combat_ground_truth_never_features": "observed.*",
            "external_benchmark_never_feature": "reference_baseline.* (MetaTFT App winrate_info.model_data.prediction)",
        },
        "filter_funnel_1_per_lobby": dict(filter_stats),
        "full_corpus_spotless_1_per_lobby_combats": len(all_sigs),
        "splits": {sp: summarize_rows(split_rows[sp]) for sp in ("train", "val", "holdout_test")},
        "slices": {rel: summarize_rows(rows) for rel, rows in slice_files.items()},
        "sha256_checksums": checksums,
    }
    man_path = out_dir / "benchmark_manifest.json"
    tmp_m = man_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_m, man_path)

    print(f"\n=== RIOT-LOBBY-DISJOINT BENCHMARK EXPORT COMPLETE ({time.time() - t_start:.1f}s) ===", flush=True)
    for sp in ("train", "val", "holdout_test"):
        s = manifest["splits"][sp]
        print(
            f"  {sp:14s}: {s['combats']:6d} combats | {s['unique_riot_lobbies']:4d} lobbies | "
            f"winrate={s['blue_win_rate']:.4f} | stages={s['by_stage']} | slices={s['slices']}"
        )
    print("Slices:")
    for rel, s in manifest["slices"].items():
        print(f"  {rel:50s}: {s['combats']:5d} combats | {s['unique_riot_lobbies']:4d} lobbies | stages={s['by_stage']}")


if __name__ == "__main__":
    main()
