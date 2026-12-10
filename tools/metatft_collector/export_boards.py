#!/usr/bin/env python3
"""Normalize collected MetaTFT App recordings into per-round board rows.

Reads  <data-dir>/raw/<storage-uuid>.json  (+ index.jsonl for source player)
Writes <data-dir>/derived/boards.jsonl                       one row per (round, side) board
       <data-dir>/derived/combat_truth_corpus_metatft.json   combat_truth_corpus-shaped
                                                             (blue = recording player,
                                                              red  = current opponent)

Stdlib only. Safe to re-run any time; outputs are rewritten atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- coordinates
# Overwolf cell_N (N=1..28) on a 4x7 board, numbered from the BACK row of the
# board's owner, left->right:
#   cell_1..7   = row letter D (back)      cell_15..21 = row letter B
#   cell_8..14  = row letter C            cell_22..28 = row letter A (front)
# Validated against matchup_boards.loc on the probe samples (e.g. cell_1->D1,
# cell_25->A4 for the recording player; opponent cells are mirrored in loc:
# opponent cell_1->D_7 ... opponent cell_7->D_1).
# Flywheel local coords (opponent_calibration / combat_truth): row 0 = frontline,
# row 3 = backline, col 0..6 left->right from that side's own perspective.

def cell_to_rc(cell: str) -> tuple[int, int] | None:
    m = re.match(r"^cell_(\d+)$", str(cell))
    if not m:
        return None
    i = int(m.group(1)) - 1
    if not 0 <= i < 28:
        return None
    depth_from_back = i // 7  # 0 = back (D) .. 3 = front (A)
    return 3 - depth_from_back, i % 7


def cell_to_letter(cell: str) -> str | None:
    m = re.match(r"^cell_(\d+)$", str(cell))
    if not m:
        return None
    i = int(m.group(1)) - 1
    return "DCBA"[i // 7] if 0 <= i < 28 else None


# ---------------------------------------------------------------- id mapping

CHAMP_ALIASES = {
    "seraphineindie": "TFT19_Seraphine",
    "seraphinerisingstar": "TFT19_Seraphine",
    "seraphinesuperstar": "TFT19_Seraphine",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


FALLBACK_CHAMPS = ["TFT19_Ahri", "TFT19_AkaliKDA", "TFT19_AkaliTD", "TFT19_Alistar", "TFT19_Alune", "TFT19_Amumu", "TFT19_Annie", "TFT19_Ashe", "TFT19_Bard", "TFT19_Braum", "TFT19_Draven", "TFT19_Ekko", "TFT19_Elise", "TFT19_Evelynn", "TFT19_Ezreal", "TFT19_Garen", "TFT19_Gnar", "TFT19_Gragas", "TFT19_Illaoi", "TFT19_Jax", "TFT19_Jhin", "TFT19_Jinx", "TFT19_KSante", "TFT19_KaiSa", "TFT19_Karthus", "TFT19_Katarina", "TFT19_Kayle", "TFT19_Kayn", "TFT19_Kennen", "TFT19_Kobuko", "TFT19_Lillia", "TFT19_Lulu", "TFT19_Lux", "TFT19_Malzahar", "TFT19_MissFortune", "TFT19_Mordekaiser", "TFT19_Neeko", "TFT19_Olaf", "TFT19_Pyke", "TFT19_Qiyana", "TFT19_Rakan", "TFT19_Renekton", "TFT19_Samira", "TFT19_Senna", "TFT19_Seraphine", "TFT19_Sett", "TFT19_Smeech", "TFT19_Sona", "TFT19_Swain", "TFT19_Taric", "TFT19_Thresh", "TFT19_Tibbers", "TFT19_Tristana", "TFT19_Varus", "TFT19_Vayne", "TFT19_Viego", "TFT19_Wukong", "TFT19_Xayah", "TFT19_Yorick", "TFT19_Zed", "TFT19_Ziggs", "TFT19_Zoe"]
FALLBACK_ITEMS = ["TFT19_Item_HeartsteelEmblemItem", "TFT19_Item_KDAEmblemItem", "TFT19_Item_PentakillEmblemItem", "TFT19_Item_TrueDamageEmblemItem", "TFT_Item_AdaptiveHelm", "TFT_Item_ArchangelsStaff", "TFT_Item_BFSword", "TFT_Item_Bloodthirster", "TFT_Item_BlueBuff", "TFT_Item_BrambleVest", "TFT_Item_ChainVest", "TFT_Item_Crownguard", "TFT_Item_Deathblade", "TFT_Item_DragonsClaw", "TFT_Item_EdgeOfNight", "TFT_Item_Evenshroud", "TFT_Item_GargoyleStoneplate", "TFT_Item_GiantSlayer", "TFT_Item_GiantsBelt", "TFT_Item_GuinsoosRageblade", "TFT_Item_HandOfJustice", "TFT_Item_HextechGunblade", "TFT_Item_InfinityEdge", "TFT_Item_IonicSpark", "TFT_Item_JeweledGauntlet", "TFT_Item_LastWhisper", "TFT_Item_Morellonomicon", "TFT_Item_NashorsTooth", "TFT_Item_NeedlesslyLargeRod", "TFT_Item_NegatronCloak", "TFT_Item_ProtectorsVow", "TFT_Item_Quicksilver", "TFT_Item_RabadonsDeathcap", "TFT_Item_RecurveBow", "TFT_Item_RedBuff", "TFT_Item_SparringGloves", "TFT_Item_Spatula", "TFT_Item_SpearOfShojin", "TFT_Item_SteadfastHeart", "TFT_Item_SteraksGage", "TFT_Item_SunfireCape", "TFT_Item_TearOfTheGoddess", "TFT_Item_ThiefsGloves", "TFT_Item_TitansResolve", "TFT_Item_WarmogsArmor"]


def load_pack_ids(pack_dir: Path | None):
    champs = {_norm(c.replace("TFT19_", "")): c for c in FALLBACK_CHAMPS}
    items = {_norm(i.replace("TFT_Item_", "").replace("TFT19_Item_", "")): i for i in FALLBACK_ITEMS}
    if not pack_dir or not pack_dir.exists():
        return champs, items
    try:
        for c in json.loads((pack_dir / "champions.json").read_text(encoding="utf-8")):
            cid = c.get("id")
            if cid:
                champs[_norm(cid.replace("TFT19_", ""))] = cid
    except Exception:
        pass
    try:
        raw = json.loads((pack_dir / "items.json").read_text(encoding="utf-8"))
        lst = raw if isinstance(raw, list) else raw.get("items", [])
        for it in lst:
            iid = it.get("id")
            if iid:
                items[_norm(iid.replace("TFT_Item_", "").replace("TFT19_Item_", ""))] = iid
    except Exception:
        pass
    return champs, items


def map_champion(name: str | None, champs: dict) -> str | None:
    if not name:
        return None
    n = name
    if n.startswith("DA_"):
        n = n[3:]
    key = _norm(n).replace("19", "")
    if key in CHAMP_ALIASES:
        return CHAMP_ALIASES[key]
    if key in champs:
        return champs[key]
    # DA_19_Ahri -> 19ahri
    key2 = key[2:] if key.startswith("19") else key
    if key2 in champs:
        return champs[key2]
    # strip a trailing "19"
    key3 = re.sub(r"19$", "", key2)
    if key3 in champs:
        return champs[key3]
    return None


def map_item(name: str | None, items: dict) -> str | None:
    if not name:
        return None
    n = name[3:] if name.startswith("DA_") else name
    n = n.replace("Component_", "")
    key = _norm(n)
    if key in items:
        return items[key]
    # radiant variants: DA_X_Radiant / DA_XRadiant -> TFT_Item_Radiant_X
    m = re.match(r"^(.*?)_?radiant$", n, flags=re.I)
    if m:
        k2 = "radiant" + _norm(m.group(1))
        if k2 in items:
            return items[k2]
    return None


# ---------------------------------------------------------------- parsing

def stage_list(d: dict) -> list:
    sd = d.get("stage_data")
    if isinstance(sd, str):
        try:
            sd = json.loads(sd)
        except Exception:
            return []
    return sd if isinstance(sd, list) else []


def unit_items(u: dict) -> list[str]:
    out = []
    for k in ("item_1", "item_2", "item_3"):
        v = u.get(k)
        if v:
            out.append(v)
    if not out:
        out = [x for x in (u.get("items") or []) if x]
    return out


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def board_units(pieces: dict, champs: dict, items: dict) -> list[dict]:
    units = []
    for cell, u in (pieces or {}).items():
        if not isinstance(u, dict):
            continue
        rc = cell_to_rc(cell)
        if rc is None:
            continue
        mitems = unit_items(u)
        units.append({
            "champion_id": map_champion(u.get("name"), champs),
            "metatft_name": u.get("name"),
            "star": to_int(u.get("level")) or 1,
            "row": rc[0],
            "col": rc[1],
            "cell": cell,
            "row_letter": cell_to_letter(cell),
            "items": [map_item(x, items) for x in mitems],
            "metatft_items": mitems,
            "is_player_local_coords": True,
        })
    units.sort(key=lambda x: (x["row"], x["col"]))
    return units


def battle_stats(mi: dict):
    bs = mi.get("battle_stats")
    if not bs:
        return None
    try:
        parsed = json.loads(bs) if isinstance(bs, str) else bs
    except Exception:
        return None
    return parsed or None


def stage_num(sr: str | None) -> int | None:
    if not sr:
        return None
    try:
        return int(str(sr).split("-")[0])
    except ValueError:
        return None


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = r"E:\TFT\data\metatft_positions" if os.name == "nt" else "/workspace/metatft_positions"
    default_pack = r"E:\TFT\data\s19_19.1b" if os.name == "nt" else ""
    ap.add_argument("--data-dir", default=default_data)
    ap.add_argument("--pack-dir", default=default_pack, help="S19 data pack for champion/item id mapping")
    ap.add_argument("--include-pve", action="store_true", help="also emit PvE rounds")
    args = ap.parse_args()

    data = Path(args.data_dir)
    raw = data / "raw"
    derived = data / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    champs, items = load_pack_ids(Path(args.pack_dir) if args.pack_dir else None)

    index = {}
    idx_path = data / "index.jsonl"
    if idx_path.exists():
        for line in idx_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                index[r["uuid"]] = r
            except Exception:
                pass

    rows_out = []
    combats = []
    stats = Counter()
    unmapped_champs = Counter()
    unmapped_items = Counter()

    for fp in sorted(raw.glob("*.json")):
        uuid = fp.stem
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            stats["bad_files"] += 1
            continue
        stats["matches"] += 1
        meta = index.get(uuid, {})
        me_name = d.get("summoner_name")
        base = {
            "source": "metatft_app",
            "uuid": uuid,
            "ow_match_id": d.get("match_id"),
            "riot_id": meta.get("riot_id") or (f"{me_name}#{d.get('tagline')}" if me_name else None),
            "region": meta.get("region") or (str(d.get("server")).lower() if d.get("server") else None),
            "set": d.get("set"),
            "match_datetime_ms": d.get("datetime"),
            "recorder_tier": d.get("summoner_tier"),
        }
        for s in stage_list(d):
            if not isinstance(s, dict):
                continue
            mi = s.get("match_info") or {}
            rt = mi.get("round_type") or {}
            sr = rt.get("stage")
            rtype = rt.get("type")
            if rtype != "PVP" and not args.include_pve:
                continue
            b = s.get("board") or {}
            self_units = board_units(b.get("board_pieces") or {}, champs, items)
            opp_units = board_units(b.get("opponent_board_pieces") or {}, champs, items)
            if not self_units and not opp_units:
                continue
            bs = battle_stats(mi)
            outcome = ((mi.get("round_outcome") or {}).get(me_name) or {}).get("outcome")
            opp = mi.get("opponent") or {}
            me = s.get("me") or {}
            common = dict(base)
            common.update({
                "stage_round": sr,
                "stage": stage_num(sr),
                "round_kind": rt.get("name"),
                "round_type": rtype,
                "recorder_round_outcome": outcome,
                "opponent": {"name": opp.get("name"), "tag_line": opp.get("tag_line")} if opp else None,
                "recorder_level": (me.get("xp") or {}).get("level"),
                "recorder_hp": to_int(me.get("health")),
            })
            for side, units in (("self", self_units), ("opponent", opp_units)):
                if not units:
                    continue
                row = dict(common)
                row["side"] = side
                row["units"] = units
                row["battle_stats"] = bs
                rows_out.append(row)
                stats[f"boards_{side}"] += 1
                for u in units:
                    stats["units"] += 1
                    if u["champion_id"] is None:
                        unmapped_champs[u["metatft_name"]] += 1
                    for orig, mapped in zip(u["metatft_items"], u["items"]):
                        if mapped is None:
                            unmapped_items[orig] += 1
            if self_units and opp_units:
                combats.append({
                    "combat_id": f"metatft_{uuid}_{sr}",
                    "game_id": uuid,
                    "stage_round": sr,
                    "stage": stage_num(sr),
                    "source": "metatft_app",
                    "matchup": {
                        "blue": {"player_name": me_name, "units": self_units},
                        "red": {"player_name": opp.get("name"), "units": opp_units},
                    },
                    "observed": {
                        "recorder_round_outcome": outcome,
                        "battle_stats": bs,
                    },
                })

    atomic_write(derived / "boards.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out))
    atomic_write(
        derived / "combat_truth_corpus_metatft.json",
        json.dumps({"source": "metatft_app", "combats": combats}, ensure_ascii=False),
    )
    summary = {
        "matches": stats["matches"],
        "board_rows": len(rows_out),
        "boards_self": stats["boards_self"],
        "boards_opponent": stats["boards_opponent"],
        "paired_combats": len(combats),
        "units": stats["units"],
        "unmapped_champion_units": sum(unmapped_champs.values()),
        "unmapped_champions": dict(unmapped_champs.most_common(40)),
        "unmapped_items": dict(unmapped_items.most_common(40)),
        "pack_dir": args.pack_dir,
    }
    atomic_write(derived / "export_summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
