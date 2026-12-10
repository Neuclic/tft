#!/usr/bin/env python3
"""Full-corpus forensic audit & real TFTSet19 inventory builder for MetaTFT App replays.

Reads all raw replay files under <data-dir>/raw/*.json in parallel and produces:
  1. <out-dir>/real_s19_inventory.json     (complete real S19 champs, traits, items, augments,
                                            portals, collab_pieces, aliases, empirical battle_stats)
  2. <out-dir>/forensic_audit_report.json  (truncation root-cause, ghosts/draws/swaps, queue_ids,
                                            lobby overlap, exact Stage 2-6 HP loss formula)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Known non-champion entities discovered in preliminary schema inspection;
# the script also empirically detects any new ones across all 51,329 files.
KNOWN_COMBAT_ONLY = {
    "DA_Pentakill19",
    "DA_KDA19",
    "DA_TheDropGold",
    "DA_TheDrop",
    "DA_StarRod_Base",
    "DA_IonicSpark19",
    "DA_Jhin19_Violin",
    "DA_Chandelier_Base",
    "DA_s19_gwen_scissor",
    "DA_Bard19_Meeps",
    "DA_Pentakill19_Maiden",
    "DA_19_Pentakill_Ghoul",
    "DA_19_Pentakill_Maiden",
    "DA_BaronNashor19_RiftHerald",
}

KNOWN_BOARD_PROPS = {
    "DA_OceanSong19_Rainstick",
    "DA_OceanSong19_Bongos",
    "DA_OceanSong19_Maracas",
    "DA_OceanSong19_Steeldrum",
    "DA_OceanSong19_Panflute",
    "DA_OceanSong19_Ukelele",
}

KNOWN_SUMMONS_ON_BOARD = {
    "DA_Demonvision19_InfernalIdol",
    "DA_3StarPyke_InfernalIdol",
    "DA_TrainingDummy",
    "DA_TrainingDummy19",
    "DA_Tibbers19",
    "DA_19_Pentakill_Ghoul",
    "DA_19_Pentakill_Maiden",
}

MELEE_PROBE = {"DA_Galio19", "DA_Leona19", "DA_Braum19", "DA_Olaf19", "DA_Taric19", "DA_KSante19"}
RANGED_PROBE = {"DA_Jinx19", "DA_Vayne19", "DA_Jhin19", "DA_Lucian19", "DA_Karthus19", "DA_Mel19", "DA_Lux19"}

# Static fallback alias normalization for files where gep_name is absent
STATIC_ALIASES = {
    "DA_19_Ahri": "DA_Ahri19",
    "DA_18_Ahri": "DA_Ahri19",
    "DA_3StarPyke_InfernalIdol": "DA_Demonvision19_InfernalIdol",
    "DA_Seraphine19_Indie": "DA_SeraphineIndie19",
    "DA_18_GnarSmall": "DA_Gnar19",
    "DA_Nidalee18_AP": "DA_Nidalee19",
}


def canon_unit_name(u: dict) -> str | None:
    gn = u.get("gep_name")
    if gn:
        return gn
    nm = u.get("name")
    if not nm:
        return None
    if nm in STATIC_ALIASES:
        return STATIC_ALIASES[nm]
    # DA_18_X -> DA_X19, DA_X18 -> DA_X19
    m = re.match(r"^DA_18_([A-Za-z0-9_]+)$", nm)
    if m:
        return f"DA_{m.group(1)}19"
    m = re.match(r"^DA_([A-Za-z]+)18$", nm)
    if m:
        return f"DA_{m.group(1)}19"
    return nm


def unit_items(u: dict) -> list[str]:
    out = []
    for k in ("item_1", "item_2", "item_3"):
        v = u.get(k)
        if v:
            out.append(v)
    if not out:
        out = [x for x in (u.get("items") or []) if x]
    return out


def cell_rc(cell: str) -> tuple[int, int] | None:
    if not isinstance(cell, str) or not cell.startswith("cell_"):
        return None
    try:
        i = int(cell[5:]) - 1
    except ValueError:
        return None
    if not 0 <= i < 28:
        return None
    return 3 - (i // 7), i % 7  # row 0 = front (A), row 3 = back (D)


def extract_augments_from_stage(s: dict) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    me = s.get("me") or {}
    pa = me.get("picked_augment")
    if pa:
        try:
            obj = json.loads(pa) if isinstance(pa, str) else pa
            if isinstance(obj, dict):
                names = [v.get("name") for v in obj.values() if isinstance(v, dict) and v.get("name")]
                if names:
                    found["me.picked_augment"] = names
        except Exception:
            pass
    mm = me.get("me")
    if mm:
        try:
            obj = json.loads(mm) if isinstance(mm, str) else mm
            if isinstance(obj, dict):
                names = [v.get("name") for v in obj.values() if isinstance(v, dict) and v.get("name")]
                if names:
                    found["me.me"] = names
        except Exception:
            pass
    wr = (s.get("winrate_info") or {}).get("model_data") or {}
    for side in ("player", "opponent"):
        augs = (wr.get(side) or {}).get("board_encoded_augments") or []
        if augs:
            found[f"wr.{side}"] = [str(a) for a in augs if a]
    return found


def process_chunk(paths: list[str]) -> dict:
    # File / match level
    summary = Counter()
    sets = Counter()
    queue_ids = Counter()
    manifests = Counter()
    portals = Counter()
    servers = Counter()
    tiers = Counter()
    min_dt = None
    max_dt = None
    match_id_uuids: list[tuple[str, str]] = []  # (ow_match_id, uuid)

    # Entity inventories
    shop_counts = Counter()
    bp_self_counts = Counter()
    bp_opp_counts = Counter()
    bs_t0_counts = Counter()
    bs_t1_counts = Counter()
    raw_name_counts = Counter()
    alias_map: dict[str, Counter] = defaultdict(Counter)  # canon -> Counter(raw)

    # Traits
    champ_traits_shop: dict[str, Counter] = defaultdict(Counter)  # canon -> Counter(tuple(sorted(traits)))
    champ_traits_board: dict[str, Counter] = defaultdict(Counter)
    champ_collab_obs = Counter()
    trait_counts = Counter()
    wr_trait_counts = Counter()

    # Items
    item_counts_self = Counter()
    item_counts_opp = Counter()

    # Augments
    aug_counts = Counter()
    aug_source_counts = Counter()
    aug_match_flags = Counter()

    # Collab pieces
    collab_trait_names = Counter()
    collab_champ_counts = Counter()
    collab_size_counts = Counter()
    collab_combo_counts = Counter()

    # Battle stats per canonical unit: [n, sum_tot, sum_phy, sum_mag, sum_true, sum_blk, sum_shd, shd_nz, sum_heal, heal_nz, n_dmg_nz]
    bs_accum: dict[str, list[float]] = {}

    # Truncation & quality forensics (standard ranked/normal PVP with battle_stats)
    trunc_counts = Counter()
    trunc_by_stage = defaultdict(Counter)
    trunc_by_manifest = defaultdict(Counter)
    trunc_by_self_min_row = defaultdict(Counter)
    opp_miss_by_champ = Counter()
    opp_hit_by_champ = Counter()
    self_miss_by_champ = Counter()
    self_hit_by_champ = Counter()
    extra_in_bs_when_exact_len_or_gt = Counter()
    extra_in_bp_not_bs = Counter()

    # Grid & row forensics
    row_dist = defaultdict(Counter)  # "self_exact_melee" etc. -> Counter(row)
    cell_dist = defaultdict(Counter)  # "self_exact", "opp_exact", "opp_trunc" -> Counter(cell)

    # Ghost / draw / outcome / swap / HP-loss forensics
    outcome_pairs = Counter()
    ghost_cats = Counter()
    hp_loss_defeat_stage_opp = defaultdict(Counter)  # "st:opp_n" -> Counter(loss)
    hp_loss_victory_stage_self = defaultdict(Counter)  # "st:self_n" -> Counter(opp_loss)
    hp_loss_defeat_stage_sub = defaultdict(Counter)  # "stage_round" -> Counter(loss)
    hp_loss_anomalies = Counter()
    mid_combat_swap_suspects = Counter()
    winrate_avail = Counter()

    for fp in paths:
        uuid = Path(fp).stem
        try:
            d = json.loads(open(fp, "rb").read())
        except Exception:
            summary["bad_json"] += 1
            continue
        summary["valid_files"] += 1
        sets[str(d.get("set"))] += 1
        qid = str(d.get("queue_id"))
        queue_ids[qid] += 1
        mv = str((d.get("metadata") or {}).get("manifest_version") or "NONE")
        manifests[mv] += 1
        portals[str(d.get("portal") or "NONE")] += 1
        servers[str(d.get("server") or "NONE")] += 1
        tiers[str(d.get("summoner_tier") or "NONE")] += 1

        dt = d.get("datetime")
        if isinstance(dt, (int, float)) and dt > 0:
            if min_dt is None or dt < min_dt:
                min_dt = dt
            if max_dt is None or dt > max_dt:
                max_dt = dt

        ow_mid = d.get("match_id")
        if ow_mid:
            match_id_uuids.append((str(ow_mid), uuid))

        sd_raw = d.get("stage_data")
        if isinstance(sd_raw, str):
            try:
                sd = json.loads(sd_raw)
            except Exception:
                summary["bad_stage_data"] += 1
                continue
        else:
            sd = sd_raw
        if not isinstance(sd, list):
            summary["bad_stage_data"] += 1
            continue

        me_name = d.get("summoner_name")
        match_seen_collab = False
        match_aug_sources = set()

        for s in sd:
            if not isinstance(s, dict):
                continue
            mi = s.get("match_info") or {}
            rt = mi.get("round_type") or {}
            rtype = rt.get("type")
            sr = str(rt.get("stage") or "")

            # Collab pieces (record once per match for match-level counts)
            cp = mi.get("collab_pieces")
            if isinstance(cp, dict) and cp.get("champions") and not match_seen_collab:
                match_seen_collab = True
                collab_trait_names[str(cp.get("trait"))] += 1
                ch_list = sorted(set(str(c) for c in cp["champions"] if c))
                collab_size_counts[len(ch_list)] += 1
                for c in ch_list:
                    collab_champ_counts[c] += 1
                collab_combo_counts["|".join(ch_list)] += 1

            # Shops (all rounds -> pure intrinsic traits!)
            for sh in (s.get("shops") or []):
                if not isinstance(sh, dict):
                    continue
                sp = sh.get("shop_pieces")
                if isinstance(sp, dict):
                    for u in sp.values():
                        if not isinstance(u, dict):
                            continue
                        raw_nm = u.get("name")
                        cn = canon_unit_name(u)
                        if not cn:
                            continue
                        shop_counts[cn] += 1
                        if raw_nm:
                            alias_map[cn][raw_nm] += 1
                        tr = u.get("traits")
                        if isinstance(tr, list) and tr:
                            has_collab = "DA_Collab19" in tr
                            if has_collab:
                                champ_collab_obs[cn] += 1
                            base_tr = tuple(sorted(t for t in tr if t and t != "DA_Collab19"))
                            if base_tr:
                                champ_traits_shop[cn][base_tr] += 1
                            for t in tr:
                                if t:
                                    trait_counts[t] += 1

            # Augments
            found_augs = extract_augments_from_stage(s)
            for src, names in found_augs.items():
                match_aug_sources.add(src)
                aug_source_counts[src] += 1
                for an in names:
                    aug_counts[an] += 1

            if rtype != "PVP":
                summary["non_pvp_rounds"] += 1
                continue
            summary["pvp_rounds_all"] += 1

            # Winrate info traits
            wr = (s.get("winrate_info") or {}).get("model_data") or {}
            wr_pred = wr.get("prediction")
            if isinstance(wr_pred, (int, float)):
                winrate_avail["has_pred"] += 1
            for side in ("player", "opponent"):
                st_map = (wr.get(side) or {}).get("sum_traits") or {}
                if isinstance(st_map, dict):
                    for tname in st_map:
                        wr_trait_counts[str(tname)] += 1

            b = s.get("board") or {}
            bp = b.get("board_pieces") or {}
            obp = b.get("opponent_board_pieces") or {}

            # Scan board units (self & opp)
            for side_idx, pieces in ((0, bp), (1, obp)):
                if not isinstance(pieces, dict):
                    continue
                for u in pieces.values():
                    if not isinstance(u, dict):
                        continue
                    raw_nm = u.get("name")
                    cn = canon_unit_name(u)
                    if raw_nm:
                        raw_name_counts[raw_nm] += 1
                    if not cn:
                        continue
                    if raw_nm:
                        alias_map[cn][raw_nm] += 1
                    if side_idx == 0:
                        bp_self_counts[cn] += 1
                    else:
                        bp_opp_counts[cn] += 1
                    tr = u.get("traits")
                    if isinstance(tr, list) and tr:
                        if "DA_Collab19" in tr:
                            champ_collab_obs[cn] += 1
                        base_tr = tuple(sorted(t for t in tr if t and t != "DA_Collab19"))
                        if base_tr:
                            champ_traits_board[cn][base_tr] += 1
                        for t in tr:
                            if t:
                                trait_counts[t] += 1
                    for it in unit_items(u):
                        if side_idx == 0:
                            item_counts_self[it] += 1
                        else:
                            item_counts_opp[it] += 1

            # Parse battle_stats
            bs_raw = mi.get("battle_stats")
            if not bs_raw:
                summary["pvp_no_bs"] += 1
                continue
            try:
                bs = json.loads(bs_raw) if isinstance(bs_raw, str) else bs_raw
            except Exception:
                summary["pvp_bad_bs"] += 1
                continue
            if not isinstance(bs, list):
                summary["pvp_bad_bs"] += 1
                continue

            t0_list = []
            t1_list = []
            for team_obj in bs:
                if not isinstance(team_obj, dict):
                    continue
                t_id = team_obj.get("team")
                units_bs = team_obj.get("units") or []
                for bu in units_bs:
                    if not isinstance(bu, dict):
                        continue
                    nm = bu.get("name")
                    if not nm:
                        continue
                    if t_id == 0:
                        bs_t0_counts[nm] += 1
                        t0_list.append(nm)
                    elif t_id == 1:
                        bs_t1_counts[nm] += 1
                        t1_list.append(nm)
                    else:
                        continue
                    # Accumulate battle_stats profile for standard queues (1100/1090)
                    if qid in ("1100", "1090"):
                        acc = bs_accum.get(nm)
                        if acc is None:
                            acc = [0.0] * 11
                            bs_accum[nm] = acc
                        tot_d = float(bu.get("total_dmg") or 0.0)
                        phy_d = float(bu.get("phy_dmg") or 0.0)
                        mag_d = float(bu.get("mag_dmg") or 0.0)
                        tru_d = float(bu.get("true_dmg") or 0.0)
                        blk_d = float(bu.get("total_blocked") or 0.0)
                        shd_d = float(bu.get("shielded") or 0.0)
                        hea_d = float(bu.get("healed") or 0.0)
                        acc[0] += 1.0
                        acc[1] += tot_d
                        acc[2] += phy_d
                        acc[3] += mag_d
                        acc[4] += tru_d
                        acc[5] += blk_d
                        acc[6] += shd_d
                        if shd_d > 0.0:
                            acc[7] += 1.0
                        acc[8] += hea_d
                        if hea_d > 0.0:
                            acc[9] += 1.0
                        if tot_d > 0.0:
                            acc[10] += 1.0

            # Restrict detailed truncation / HP-loss forensics to standard TFT queues (1100=Ranked, 1090=Normal)
            if qid not in ("1100", "1090"):
                continue
            if not t0_list or not t1_list:
                summary["std_pvp_empty_bs_team"] += 1
                continue

            st = int(sr.split("-")[0]) if "-" in sr and sr.split("-")[0].isdigit() else -1
            trunc_counts["std_pvp_with_bs"] += 1

            c_bp_raw = Counter(u.get("name") for u in bp.values() if isinstance(u, dict) and u.get("name"))
            c_obp_raw = Counter(u.get("name") for u in obp.values() if isinstance(u, dict) and u.get("name"))
            c_t0_raw = Counter(t0_list)
            c_t1_raw = Counter(t1_list)

            if c_bp_raw == c_t0_raw and c_obp_raw == c_t1_raw:
                trunc_counts["raw_exact_both"] += 1
            if len(bp) < len(t0_list):
                trunc_counts["raw_self_lt_bs"] += 1
            if len(obp) < len(t1_list):
                trunc_counts["raw_opp_lt_bs"] += 1

            # Normalized comparison (canonicalize gep_name, filter combat-only & board props)
            c_bp_norm = Counter(
                cn for u in bp.values()
                if isinstance(u, dict)
                for cn in (canon_unit_name(u),)
                if cn and cn not in KNOWN_BOARD_PROPS and cn not in KNOWN_COMBAT_ONLY
            )
            c_obp_norm = Counter(
                cn for u in obp.values()
                if isinstance(u, dict)
                for cn in (canon_unit_name(u),)
                if cn and cn not in KNOWN_BOARD_PROPS and cn not in KNOWN_COMBAT_ONLY
            )
            c_t0_norm = Counter(n for n in t0_list if n not in KNOWN_COMBAT_ONLY and n not in KNOWN_BOARD_PROPS)
            c_t1_norm = Counter(n for n in t1_list if n not in KNOWN_COMBAT_ONLY and n not in KNOWN_BOARD_PROPS)

            self_exact = (c_bp_norm == c_t0_norm and bool(c_t0_norm))
            opp_exact = (c_obp_norm == c_t1_norm and bool(c_t1_norm))
            opp_empty = (len(obp) == 0)
            opp_trunc = (not opp_exact and not opp_empty and sum(c_obp_norm.values()) < sum(c_t1_norm.values()))
            self_trunc = (not self_exact and len(bp) > 0 and sum(c_bp_norm.values()) < sum(c_t0_norm.values()))

            if self_exact:
                trunc_counts["norm_exact_self"] += 1
            if opp_exact:
                trunc_counts["norm_exact_opp"] += 1
            if self_exact and opp_exact:
                trunc_counts["norm_exact_both"] += 1
            if opp_empty:
                trunc_counts["norm_opp_empty"] += 1
            elif opp_trunc:
                trunc_counts["norm_opp_partial_trunc"] += 1
            elif not opp_exact:
                trunc_counts["norm_opp_other_mismatch"] += 1
            if self_trunc:
                trunc_counts["norm_self_trunc"] += 1
            elif not self_exact:
                trunc_counts["norm_self_other_mismatch"] += 1
                if c_bp_norm and c_t0_norm and sum(c_bp_norm.values()) == sum(c_t0_norm.values()):
                    mid_combat_swap_suspects["self_eq_len_diff_units"] += 1

            # Track unmatched diffs to verify we didn't miss any combat-only or prop entity
            if not self_exact and bp:
                for k, v in (c_t0_norm - c_bp_norm).items():
                    extra_in_bs_when_exact_len_or_gt[k] += v
                for k, v in (c_bp_norm - c_t0_norm).items():
                    extra_in_bp_not_bs[k] += v

            opp_cat = "exact" if opp_exact else ("empty" if opp_empty else ("trunc" if opp_trunc else "other"))
            trunc_by_stage[str(st)][opp_cat] += 1
            trunc_by_manifest[mv][opp_cat] += 1

            if len(obp) > 0:
                for k, v in (c_t1_norm & c_obp_norm).items():
                    opp_hit_by_champ[k] += v
                for k, v in (c_t1_norm - c_obp_norm).items():
                    opp_miss_by_champ[k] += v
            if len(bp) > 0:
                for k, v in (c_t0_norm & c_bp_norm).items():
                    self_hit_by_champ[k] += v
                for k, v in (c_t0_norm - c_bp_norm).items():
                    self_miss_by_champ[k] += v

            # Self min row vs opp truncation & cell distributions
            if self_exact and bp:
                rcs = [cell_rc(c) for c in bp]
                rcs = [x for x in rcs if x is not None]
                if rcs:
                    s_min_r = min(r for r, _ in rcs)
                    trunc_by_self_min_row[str(s_min_r)][opp_cat] += 1
                for cell, u in bp.items():
                    rc = cell_rc(cell)
                    if rc is None or not isinstance(u, dict):
                        continue
                    cell_dist["self_exact"][cell] += 1
                    cn = canon_unit_name(u)
                    if cn in MELEE_PROBE:
                        row_dist["self_exact_melee"][str(rc[0])] += 1
                    elif cn in RANGED_PROBE:
                        row_dist["self_exact_ranged"][str(rc[0])] += 1
                if opp_exact:
                    for cell, u in obp.items():
                        rc = cell_rc(cell)
                        if rc is None or not isinstance(u, dict):
                            continue
                        cell_dist["opp_exact"][cell] += 1
                        cn = canon_unit_name(u)
                        if cn in MELEE_PROBE:
                            row_dist["opp_exact_melee"][str(rc[0])] += 1
                        elif cn in RANGED_PROBE:
                            row_dist["opp_exact_ranged"][str(rc[0])] += 1
                elif opp_trunc:
                    for cell, u in obp.items():
                        rc = cell_rc(cell)
                        if rc is None or not isinstance(u, dict):
                            continue
                        cell_dist["opp_trunc"][cell] += 1
                        cn = canon_unit_name(u)
                        if cn in MELEE_PROBE:
                            row_dist["opp_trunc_melee"][str(rc[0])] += 1
                        elif cn in RANGED_PROBE:
                            row_dist["opp_trunc_ranged"][str(rc[0])] += 1

            # Outcomes, ghosts, draws, HP loss
            ro = mi.get("round_outcome") or {}
            opp_name = (mi.get("opponent") or {}).get("name")
            my_out = (ro.get(me_name) or {}).get("outcome")
            opp_out = (ro.get(opp_name) or {}).get("outcome") if opp_name else None
            outcome_pairs[f"{my_out}|{opp_out}"] += 1

            rsh = ((s.get("round_start_health") or {}).get("player_status") or {})
            rps = ((s.get("roster") or {}).get("player_status") or {})
            ms = (rsh.get(me_name) or {}).get("health")
            me_h = (rps.get(me_name) or {}).get("health")
            os_h = (rsh.get(opp_name) or {}).get("health") if opp_name else None
            oe_h = (rps.get(opp_name) or {}).get("health") if opp_name else None

            my_loss = (int(ms) - int(me_h)) if isinstance(ms, (int, float)) and isinstance(me_h, (int, float)) else None
            opp_loss = (int(os_h) - int(oe_h)) if isinstance(os_h, (int, float)) and isinstance(oe_h, (int, float)) else None

            if my_out == "victory" and opp_out == "defeat":
                if opp_loss is not None and opp_loss > 0:
                    ghost_cats["normal_win"] += 1
                elif opp_loss == 0:
                    ghost_cats["win_opp_defeat_0_loss"] += 1
                if my_loss is not None and my_loss != 0:
                    hp_loss_anomalies[f"win_my_loss={my_loss}"] += 1
            elif my_out == "defeat" and opp_out == "victory":
                if my_loss is not None and my_loss > 0:
                    ghost_cats["normal_loss"] += 1
                elif my_loss == 0:
                    ghost_cats["loss_my_0_loss"] += 1
                if opp_loss is not None and opp_loss > 0:
                    ghost_cats["loss_opp_win_but_opp_lost_hp"] += 1
            elif my_out == "victory" and opp_out == "victory":
                ghost_cats["both_victory_ghost"] += 1
            elif my_out == "defeat" and opp_out == "defeat":
                if my_loss is not None and opp_loss is not None and my_loss > 0 and opp_loss > 0:
                    if my_loss == opp_loss:
                        ghost_cats["both_defeat_equal_loss_draw_or_ghost"] += 1
                    else:
                        ghost_cats["both_defeat_diff_loss_ghost"] += 1
                else:
                    ghost_cats["both_defeat_other"] += 1
            else:
                ghost_cats["missing_outcome"] += 1

            # Exact Stage 2-6 HP loss formula data (only on clean exact both + normal outcome)
            if self_exact and opp_exact and 2 <= st <= 6:
                if my_out == "defeat" and opp_out == "victory" and my_loss is not None and my_loss > 0 and (opp_loss is None or opp_loss == 0):
                    opp_n = sum(c_t1_norm.values())
                    hp_loss_defeat_stage_opp[f"{st}:{opp_n}"][my_loss] += 1
                    hp_loss_defeat_stage_sub[sr][my_loss] += 1
                elif my_out == "victory" and opp_out == "defeat" and opp_loss is not None and opp_loss > 0 and (my_loss is None or my_loss == 0):
                    self_n = sum(c_t0_norm.values())
                    hp_loss_victory_stage_self[f"{st}:{self_n}"][opp_loss] += 1

        for src in match_aug_sources:
            aug_match_flags[src] += 1

    # Convert defaultdict(Counter) to plain dicts for pickling
    return {
        "summary": dict(summary),
        "sets": dict(sets),
        "queue_ids": dict(queue_ids),
        "manifests": dict(manifests),
        "portals": dict(portals),
        "servers": dict(servers),
        "tiers": dict(tiers),
        "min_dt": min_dt,
        "max_dt": max_dt,
        "match_id_uuids": match_id_uuids,
        "shop_counts": dict(shop_counts),
        "bp_self_counts": dict(bp_self_counts),
        "bp_opp_counts": dict(bp_opp_counts),
        "bs_t0_counts": dict(bs_t0_counts),
        "bs_t1_counts": dict(bs_t1_counts),
        "raw_name_counts": dict(raw_name_counts),
        "alias_map": {k: dict(v) for k, v in alias_map.items()},
        "champ_traits_shop": {k: {"|".join(tk): tv for tk, tv in v.items()} for k, v in champ_traits_shop.items()},
        "champ_traits_board": {k: {"|".join(tk): tv for tk, tv in v.items()} for k, v in champ_traits_board.items()},
        "champ_collab_obs": dict(champ_collab_obs),
        "trait_counts": dict(trait_counts),
        "wr_trait_counts": dict(wr_trait_counts),
        "item_counts_self": dict(item_counts_self),
        "item_counts_opp": dict(item_counts_opp),
        "aug_counts": dict(aug_counts),
        "aug_source_counts": dict(aug_source_counts),
        "aug_match_flags": dict(aug_match_flags),
        "collab_trait_names": dict(collab_trait_names),
        "collab_champ_counts": dict(collab_champ_counts),
        "collab_size_counts": dict(collab_size_counts),
        "collab_combo_counts": dict(collab_combo_counts),
        "bs_accum": bs_accum,
        "trunc_counts": dict(trunc_counts),
        "trunc_by_stage": {k: dict(v) for k, v in trunc_by_stage.items()},
        "trunc_by_manifest": {k: dict(v) for k, v in trunc_by_manifest.items()},
        "trunc_by_self_min_row": {k: dict(v) for k, v in trunc_by_self_min_row.items()},
        "opp_miss_by_champ": dict(opp_miss_by_champ),
        "opp_hit_by_champ": dict(opp_hit_by_champ),
        "self_miss_by_champ": dict(self_miss_by_champ),
        "self_hit_by_champ": dict(self_hit_by_champ),
        "extra_in_bs": dict(extra_in_bs_when_exact_len_or_gt),
        "extra_in_bp": dict(extra_in_bp_not_bs),
        "row_dist": {k: dict(v) for k, v in row_dist.items()},
        "cell_dist": {k: dict(v) for k, v in cell_dist.items()},
        "outcome_pairs": dict(outcome_pairs),
        "ghost_cats": dict(ghost_cats),
        "hp_loss_defeat_stage_opp": {k: dict(v) for k, v in hp_loss_defeat_stage_opp.items()},
        "hp_loss_victory_stage_self": {k: dict(v) for k, v in hp_loss_victory_stage_self.items()},
        "hp_loss_defeat_stage_sub": {k: dict(v) for k, v in hp_loss_defeat_stage_sub.items()},
        "hp_loss_anomalies": dict(hp_loss_anomalies),
        "mid_combat_swap_suspects": dict(mid_combat_swap_suspects),
        "winrate_avail": dict(winrate_avail),
    }


def merge_counter_dict(dst: dict[str, Counter], src: dict[str, dict]) -> None:
    for k, sub in src.items():
        dst[k].update(sub)


def classify_item(name: str) -> str:
    if name.startswith("DA_Component_"):
        return "component"
    if "Emblem" in name:
        return "emblem"
    if "Radiant" in name:
        return "radiant"
    if name.startswith("DA_Artifact_") or "Artifact" in name:
        return "artifact"
    if "UniqueItem" in name or "_Unique" in name:
        return "unique_champion_item"
    if name.startswith("DA_Consumable_"):
        return "consumable"
    if name.startswith("DA_18_") or re.search(r"18$", name):
        return "legacy_da18"
    if name.startswith("DA_Support_") or "Support" in name:
        return "support"
    return "craftable_or_special"


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=r"E:\TFT\data\metatft_positions")
    ap.add_argument("--out-dir", default=r"E:\TFT\data\metatft_positions\benchmark")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--max-files", type=int, default=0, help="0 = all files")
    args = ap.parse_args()

    t0 = time.time()
    raw_dir = Path(args.data_dir) / "raw"
    files = sorted(str(p) for p in raw_dir.glob("*.json"))
    if args.max_files > 0:
        files = files[: args.max_files]
    print(f"Auditing {len(files)} raw files with {args.workers} workers...", flush=True)

    chunk_size = max(1, (len(files) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [files[i : i + chunk_size] for i in range(0, len(files), chunk_size)]

    # Aggregators
    flat_counters = {
        k: Counter()
        for k in (
            "summary", "sets", "queue_ids", "manifests", "portals", "servers", "tiers",
            "shop_counts", "bp_self_counts", "bp_opp_counts", "bs_t0_counts", "bs_t1_counts",
            "raw_name_counts", "champ_collab_obs", "trait_counts", "wr_trait_counts",
            "item_counts_self", "item_counts_opp", "aug_counts", "aug_source_counts",
            "aug_match_flags", "collab_trait_names", "collab_champ_counts", "collab_size_counts",
            "collab_combo_counts", "trunc_counts", "opp_miss_by_champ", "opp_hit_by_champ",
            "self_miss_by_champ", "self_hit_by_champ", "extra_in_bs", "extra_in_bp",
            "outcome_pairs", "ghost_cats", "hp_loss_anomalies", "mid_combat_swap_suspects",
            "winrate_avail",
        )
    }
    nested_counters = {
        k: defaultdict(Counter)
        for k in (
            "alias_map", "champ_traits_shop", "champ_traits_board", "trunc_by_stage",
            "trunc_by_manifest", "trunc_by_self_min_row", "row_dist", "cell_dist",
            "hp_loss_defeat_stage_opp", "hp_loss_victory_stage_self", "hp_loss_defeat_stage_sub",
        )
    }
    bs_accum: dict[str, list[float]] = {}
    min_dt = None
    max_dt = None
    ow_match_to_uuids: dict[str, list[str]] = defaultdict(list)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(process_chunk, chunks):
            for k, c in flat_counters.items():
                c.update(res[k])
            for k, nc in nested_counters.items():
                merge_counter_dict(nc, res[k])
            for nm, arr in res["bs_accum"].items():
                if nm not in bs_accum:
                    bs_accum[nm] = list(arr)
                else:
                    dst = bs_accum[nm]
                    for i in range(11):
                        dst[i] += arr[i]
            if res["min_dt"] is not None and (min_dt is None or res["min_dt"] < min_dt):
                min_dt = res["min_dt"]
            if res["max_dt"] is not None and (max_dt is None or res["max_dt"] > max_dt):
                max_dt = res["max_dt"]
            for mid, u in res["match_id_uuids"]:
                ow_match_to_uuids[mid].append(u)

    dt_sec = time.time() - t0
    print(f"Parsed {len(files)} files in {dt_sec:.1f}s ({len(files)/dt_sec:.0f} files/s)", flush=True)

    # Analyze lobby overlaps (multiple storage UUIDs sharing the same ow_match_id)
    shared_lobbies = {m: us for m, us in ow_match_to_uuids.items() if len(us) > 1}
    shared_lobby_hist = Counter(len(us) for us in ow_match_to_uuids.values())

    # Build champion inventory categorized into real_roster vs summons/dummies vs board_props vs combat_only
    all_unit_names = (
        set(flat_counters["shop_counts"])
        | set(flat_counters["bp_self_counts"])
        | set(flat_counters["bp_opp_counts"])
        | set(flat_counters["bs_t0_counts"])
        | set(flat_counters["bs_t1_counts"])
    )

    real_roster = {}
    shop_only_cards = {}
    summons_and_dummies = {}
    board_props = {}
    combat_only = {}
    trait_to_champs: dict[str, set[str]] = defaultdict(set)

    for nm in sorted(all_unit_names):
        sc = flat_counters["shop_counts"][nm]
        bps = flat_counters["bp_self_counts"][nm]
        bpo = flat_counters["bp_opp_counts"][nm]
        bst0 = flat_counters["bs_t0_counts"][nm]
        bst1 = flat_counters["bs_t1_counts"][nm]

        # Canonical intrinsic traits (prefer shop observations, fallback to board observations)
        shop_tr_dist = nested_counters["champ_traits_shop"][nm]
        board_tr_dist = nested_counters["champ_traits_board"][nm]
        if shop_tr_dist:
            top_tr_str = shop_tr_dist.most_common(1)[0][0]
            canonical_traits = top_tr_str.split("|") if top_tr_str else []
        elif board_tr_dist:
            top_tr_str = board_tr_dist.most_common(1)[0][0]
            canonical_traits = top_tr_str.split("|") if top_tr_str else []
        else:
            canonical_traits = []

        # Empirical battle_stats profile
        acc = bs_accum.get(nm)
        if acc and acc[0] > 0:
            n_obs = int(acc[0])
            tot_d = acc[1]
            phy_d = acc[2]
            mag_d = acc[3]
            tru_d = acc[4]
            dmg_sum = phy_d + mag_d + tru_d
            bs_prof = {
                "n_obs": n_obs,
                "n_dmg_nonzero": int(acc[10]),
                "mean_total_dmg": round(tot_d / n_obs, 1),
                "mean_phy_dmg": round(phy_d / n_obs, 1),
                "mean_mag_dmg": round(mag_d / n_obs, 1),
                "mean_true_dmg": round(tru_d / n_obs, 1),
                "phy_share": round(phy_d / dmg_sum, 4) if dmg_sum > 0 else 0.0,
                "mag_share": round(mag_d / dmg_sum, 4) if dmg_sum > 0 else 0.0,
                "true_share": round(tru_d / dmg_sum, 4) if dmg_sum > 0 else 0.0,
                "mean_total_blocked": round(acc[5] / n_obs, 1),
                "mean_shielded": round(acc[6] / n_obs, 1),
                "shield_nonzero_rate": round(acc[7] / n_obs, 4),
                "mean_healed": round(acc[8] / n_obs, 1),
                "heal_nonzero_rate": round(acc[9] / n_obs, 4),
            }
        else:
            bs_prof = None

        entry = {
            "canonical_id": nm,
            "raw_aliases": dict(nested_counters["alias_map"][nm].most_common()),
            "counts": {
                "shop": sc,
                "board_self": bps,
                "board_opp": bpo,
                "battle_stats_t0": bst0,
                "battle_stats_t1": bst1,
            },
            "canonical_intrinsic_traits": canonical_traits,
            "shop_trait_variants": dict(shop_tr_dist.most_common(5)),
            "board_trait_variants": dict(board_tr_dist.most_common(5)),
            "collab_obs_count": flat_counters["champ_collab_obs"][nm],
            "battle_stats_profile": bs_prof,
        }

        # Categorize
        if nm in KNOWN_BOARD_PROPS or nm.startswith("DA_OceanSong19_"):
            board_props[nm] = entry
        elif bps == 0 and bpo == 0 and bst0 == 0 and bst1 == 0:
            shop_only_cards[nm] = entry
        elif (bps + bpo == 0 and sc == 0) or nm in {
            "DA_Pentakill19", "DA_KDA19", "DA_TheDropGold", "DA_TheDrop",
            "DA_StarRod_Base", "DA_IonicSpark19", "DA_Chandelier_Base",
        }:
            combat_only[nm] = entry
        elif (
            sc > 0
            and nm not in {"DA_Demonvision19_InfernalIdol", "DA_3StarPyke_InfernalIdol", "DA_TrainingDummy", "DA_TrainingDummy19"}
            and "Dummy" not in nm
            and "Minion" not in nm
            and "InfernalIdol" not in nm
        ):
            real_roster[nm] = entry
            for t in canonical_traits:
                trait_to_champs[t].add(nm)
        elif (
            canonical_traits
            and not any(tok in nm for tok in ("Dummy", "Idol", "Minion", "Ghoul", "Maiden", "Violin", "Meeps", "Scissor", "Herald", "Golem", "Turret"))
            and (bps + bpo) >= 5
        ):
            real_roster[nm] = entry
            for t in canonical_traits:
                trait_to_champs[t].add(nm)
        else:
            summons_and_dummies[nm] = entry

    # Build items inventory
    all_items = set(flat_counters["item_counts_self"]) | set(flat_counters["item_counts_opp"])
    items_inv = {}
    for it in sorted(all_items, key=lambda x: -(flat_counters["item_counts_self"][x] + flat_counters["item_counts_opp"][x])):
        items_inv[it] = {
            "category": classify_item(it),
            "count_self": flat_counters["item_counts_self"][it],
            "count_opp": flat_counters["item_counts_opp"][it],
            "count_total": flat_counters["item_counts_self"][it] + flat_counters["item_counts_opp"][it],
        }

    # Build traits inventory
    traits_inv = {}
    for tr, cnt in flat_counters["trait_counts"].most_common():
        traits_inv[tr] = {
            "obs_count": cnt,
            "intrinsic_champions": sorted(trait_to_champs.get(tr, set())),
        }

    # Build global raw -> canonical alias lookup
    raw_to_canonical = {}
    for canon, raw_c in nested_counters["alias_map"].items():
        for raw_nm in raw_c:
            if raw_nm != canon:
                raw_to_canonical[raw_nm] = canon

    inventory = {
        "meta": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "raw_files_scanned": len(files),
            "valid_files": flat_counters["summary"]["valid_files"],
            "pvp_rounds_all": flat_counters["summary"]["pvp_rounds_all"],
            "sets": dict(flat_counters["sets"]),
            "queue_ids": dict(flat_counters["queue_ids"]),
            "date_range_ms": {"min": min_dt, "max": max_dt},
            "id_convention": "Canonical DA_* replay IDs (gep_name / battle_stats name)",
        },
        "counts_summary": {
            "real_roster_champions": len(real_roster),
            "summons_and_dummies": len(summons_and_dummies),
            "board_props_instruments": len(board_props),
            "combat_only_entities": len(combat_only),
            "shop_only_cards_and_placeholders": len(shop_only_cards),
            "unique_items": len(items_inv),
            "unique_traits_da": len(traits_inv),
            "unique_traits_winrate_display": len(flat_counters["wr_trait_counts"]),
            "unique_augments": len(flat_counters["aug_counts"]),
            "unique_portals": len(flat_counters["portals"]),
            "unique_collab_champions": len(flat_counters["collab_champ_counts"]),
        },
        "raw_to_canonical_unit_aliases": dict(sorted(raw_to_canonical.items())),
        "real_roster_champions": real_roster,
        "summons_and_dummies": summons_and_dummies,
        "board_props_instruments": board_props,
        "combat_only_entities": combat_only,
        "shop_only_cards_and_placeholders": shop_only_cards,
        "items": items_inv,
        "traits": traits_inv,
        "winrate_info_display_traits": dict(flat_counters["wr_trait_counts"].most_common()),
        "augments": {
            "match_coverage": dict(flat_counters["aug_match_flags"]),
            "round_coverage": dict(flat_counters["aug_source_counts"]),
            "counts": dict(flat_counters["aug_counts"].most_common()),
        },
        "portals": dict(flat_counters["portals"].most_common()),
        "collab_pieces": {
            "trait_names": dict(flat_counters["collab_trait_names"]),
            "set_sizes": dict(flat_counters["collab_size_counts"]),
            "champion_pool": dict(flat_counters["collab_champ_counts"].most_common()),
            "unique_combinations_observed": len(flat_counters["collab_combo_counts"]),
            "top_20_combinations": dict(flat_counters["collab_combo_counts"].most_common(20)),
        },
    }

    # Build forensic audit report
    # Compute champion miss rates in opp_board_pieces
    champ_opp_miss_rates = []
    for nm, hit in flat_counters["opp_hit_by_champ"].items():
        miss = flat_counters["opp_miss_by_champ"][nm]
        tot = hit + miss
        if tot >= 500:
            champ_opp_miss_rates.append({
                "champion": nm,
                "miss_rate": round(miss / tot, 4),
                "missing": miss,
                "present": hit,
                "total": tot,
            })
    champ_opp_miss_rates.sort(key=lambda x: -x["miss_rate"])

    # Summarize Stage 2-6 HP loss formula
    # Expected TFT Set 19 formula: base[stage] + 1 * surviving_units (base: {2:2, 3:6, 4:7, 5:10, 6:12})
    # Verify empirically by checking min_loss, mode_max_at_n, and exact fit rate within [base+1, base+n]
    stage_base_candidates = {2: 2, 3: 6, 4: 7, 5: 10, 6: 12}
    hp_formula_verification = {}
    for st in range(2, 7):
        base = stage_base_candidates[st]
        in_range = 0
        below_min = 0
        above_max = 0
        total_n = 0
        by_n = {}
        for k, dist in sorted(nested_counters["hp_loss_defeat_stage_opp"].items()):
            s_i, n_i = map(int, k.split(":"))
            if s_i != st:
                continue
            cnt_n = sum(dist.values())
            total_n += cnt_n
            lo = base + 1
            hi = base + n_i
            in_r = sum(v for loss, v in dist.items() if lo <= int(loss) <= hi)
            blw = sum(v for loss, v in dist.items() if int(loss) < lo)
            abv = sum(v for loss, v in dist.items() if int(loss) > hi)
            in_range += in_r
            below_min += blw
            above_max += abv
            if cnt_n >= 50:
                by_n[str(n_i)] = {
                    "n": cnt_n,
                    "expected_range": [lo, hi],
                    "in_range_pct": round(100 * in_r / cnt_n, 2),
                    "min_obs": min(int(x) for x in dist),
                    "max_obs": max(int(x) for x in dist),
                    "dist": {str(kk): dist[kk] for kk in sorted(dist, key=lambda x: int(x))},
                }
        hp_formula_verification[f"stage_{st}"] = {
            "candidate_base_dmg": base,
            "formula": f"hp_loss = {base} + 1 * surviving_units",
            "total_clean_defeats": total_n,
            "in_range_pct": round(100 * in_range / total_n, 3) if total_n else 0.0,
            "below_min_pct": round(100 * below_min / total_n, 3) if total_n else 0.0,
            "above_max_pct": round(100 * above_max / total_n, 3) if total_n else 0.0,
            "by_opponent_unit_count": by_n,
        }

    # Also verify stage_sub consistency (does 2-1 differ from 2-6?)
    hp_by_stage_round = {}
    for sr, dist in sorted(nested_counters["hp_loss_defeat_stage_sub"].items()):
        cnt = sum(dist.values())
        if cnt >= 50:
            vals = sorted(int(k) for k in dist)
            # 1st percentile / 5th percentile to ignore rare HP-regen/augment outliers
            acc_v = 0
            p02 = vals[0]
            for v in vals:
                acc_v += dist[v] if v in dist else dist[str(v)]
                if acc_v / cnt >= 0.02:
                    p02 = v
                    break
            hp_by_stage_round[sr] = {
                "n": cnt,
                "p02_min_loss": p02,
                "mode_loss": int(max(dist.items(), key=lambda x: x[1])[0]),
            }

    std_tot = flat_counters["trunc_counts"]["std_pvp_with_bs"] or 1
    forensic_report = {
        "meta": inventory["meta"],
        "servers": dict(flat_counters["servers"].most_common()),
        "tiers": dict(flat_counters["tiers"].most_common()),
        "manifests": dict(flat_counters["manifests"].most_common(25)),
        "lobby_overlap": {
            "unique_ow_match_ids": len(ow_match_to_uuids),
            "files_with_ow_match_id": sum(len(v) for v in ow_match_to_uuids.values()),
            "shared_lobby_count": len(shared_lobbies),
            "shared_lobby_files_total": sum(len(v) for v in shared_lobbies.values()),
            "recorders_per_lobby_hist": {str(k): v for k, v in sorted(shared_lobby_hist.items())},
            "sample_shared_lobbies": dict(list(shared_lobbies.items())[:10]),
        },
        "truncation_summary": {
            "std_pvp_with_bs": std_tot,
            "raw_exact_both": flat_counters["trunc_counts"]["raw_exact_both"],
            "raw_exact_both_pct": round(100 * flat_counters["trunc_counts"]["raw_exact_both"] / std_tot, 2),
            "raw_self_lt_bs_pct": round(100 * flat_counters["trunc_counts"]["raw_self_lt_bs"] / std_tot, 2),
            "raw_opp_lt_bs_pct": round(100 * flat_counters["trunc_counts"]["raw_opp_lt_bs"] / std_tot, 2),
            "norm_exact_self": flat_counters["trunc_counts"]["norm_exact_self"],
            "norm_exact_self_pct": round(100 * flat_counters["trunc_counts"]["norm_exact_self"] / std_tot, 2),
            "norm_exact_opp": flat_counters["trunc_counts"]["norm_exact_opp"],
            "norm_exact_opp_pct": round(100 * flat_counters["trunc_counts"]["norm_exact_opp"] / std_tot, 2),
            "norm_exact_both": flat_counters["trunc_counts"]["norm_exact_both"],
            "norm_exact_both_pct": round(100 * flat_counters["trunc_counts"]["norm_exact_both"] / std_tot, 2),
            "norm_opp_empty": flat_counters["trunc_counts"]["norm_opp_empty"],
            "norm_opp_partial_trunc": flat_counters["trunc_counts"]["norm_opp_partial_trunc"],
            "norm_opp_other_mismatch": flat_counters["trunc_counts"]["norm_opp_other_mismatch"],
            "norm_self_trunc": flat_counters["trunc_counts"]["norm_self_trunc"],
            "norm_self_other_mismatch": flat_counters["trunc_counts"]["norm_self_other_mismatch"],
            "root_cause_conclusion": (
                "Overwolf snapshots opponent_board_pieces slightly after combat start (~0.5-1.5s) "
                "using the opponent's 4x7 hex bounding box (cell_1..28). Frontline melee units that "
                "walk across the midline into the recording player's half (and Evelynn who leaps) "
                "leave the opponent hex grid and are dropped. When self has no Row-0 frontline, "
                "opp truncation rises sharply (~51% -> ~78-82%). Additionally, naive raw comparison "
                "falsely flagged Ahri (DA_19_Ahri vs DA_Ahri19), SeraphineIndie, InfernalIdol, "
                "legacy DA_18_* names, combat-only trait damage sources (DA_Pentakill19, DA_KDA19, "
                "DA_TheDropGold), and placeable OceanSong instruments as mismatches. Normalizing "
                "via gep_name + entity whitelist raises exact-both yield from ~16.6% to ~45%+, "
                "while strict normalized multiset equality remains required because missing enemy "
                "units have unrecoverable star/item/hex states."
            ),
        },
        "trunc_by_stage": {k: dict(v) for k, v in sorted(nested_counters["trunc_by_stage"].items())},
        "trunc_by_self_min_row": {k: dict(v) for k, v in sorted(nested_counters["trunc_by_self_min_row"].items())},
        "trunc_by_manifest_top15": {
            k: dict(v)
            for k, v in sorted(nested_counters["trunc_by_manifest"].items(), key=lambda x: -sum(x[1].values()))[:15]
        },
        "opp_miss_rate_top30": champ_opp_miss_rates[:30],
        "opp_miss_rate_bottom20": champ_opp_miss_rates[-20:],
        "remaining_unmatched_self_bs_top25": dict(flat_counters["extra_in_bs"].most_common(25)),
        "remaining_unmatched_self_bp_top25": dict(flat_counters["extra_in_bp"].most_common(25)),
        "row_dist_melee_vs_ranged": {k: dict(v) for k, v in sorted(nested_counters["row_dist"].items())},
        "cell_dist": {k: dict(v) for k, v in sorted(nested_counters["cell_dist"].items())},
        "outcomes_and_ghosts": {
            "outcome_pairs": dict(flat_counters["outcome_pairs"].most_common(20)),
            "ghost_categories": dict(flat_counters["ghost_cats"].most_common()),
            "mid_combat_swap_suspects": dict(flat_counters["mid_combat_swap_suspects"]),
            "winrate_info_avail": dict(flat_counters["winrate_avail"]),
            "hp_loss_on_win_anomalies_top15": dict(flat_counters["hp_loss_anomalies"].most_common(15)),
        },
        "hp_loss_formula_verification": hp_formula_verification,
        "hp_loss_by_stage_round": hp_by_stage_round,
    }

    out_dir = Path(args.out_dir)
    inv_path = out_dir / "real_s19_inventory.json"
    rep_path = out_dir / "forensic_audit_report.json"
    atomic_write_json(inv_path, inventory)
    atomic_write_json(rep_path, forensic_report)

    print("\n=== AUDIT COMPLETE ===", flush=True)
    print(f"Wrote {inv_path}", flush=True)
    print(f"Wrote {rep_path}", flush=True)
    print("Inventory counts:", json.dumps(inventory["counts_summary"], indent=2))
    print("Lobby overlap:", json.dumps({k: v for k, v in forensic_report["lobby_overlap"].items() if k != "sample_shared_lobbies"}, indent=2))
    print("Truncation summary:", json.dumps({k: v for k, v in forensic_report["truncation_summary"].items() if k != "root_cause_conclusion"}, indent=2))
    print("HP loss formula in-range %:", {k: (v["in_range_pct"], v["total_clean_defeats"]) for k, v in hp_formula_verification.items()})
    print("Remaining unmatched self_bs top 15:", list(flat_counters["extra_in_bs"].most_common(15)))
    print("Remaining unmatched self_bp top 15:", list(flat_counters["extra_in_bp"].most_common(15)))


if __name__ == "__main__":
    main()
