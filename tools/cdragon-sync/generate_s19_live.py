#!/usr/bin/env python3
"""Deterministic official-lookup generator for the live TFT Set 19 data pack (`data/s19_live/`).

Sources official TFTSet19 DataAsset definitions (stats, star curves, attributeCalcs,
items, traits, augments, roles) from `snapshots/metatft_set19_en_us.json` (or live via
`--live` from `https://data.metatft.com/lookups/TFTSet19_latest_en_us.json`) and emits
a strictly validated `tft-schema` data pack into `E:\\TFT\\data\\s19_live\\` (keeping
`data/s19_19.1b/` completely untouched).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from s19_live_champions import build_s19_champions
from s19_live_traits_items import build_s19_augments, build_s19_items, build_s19_traits
from sync_cdragon import default_macro_rules, default_manifest

OFFICIAL_LOOKUP_URL = "https://data.metatft.com/lookups/TFTSet19_latest_en_us.json"
DEFAULT_SNAPSHOT = _THIS_DIR / "snapshots" / "metatft_set19_en_us.json"
DEFAULT_OUT_DIR = Path(r"E:\TFT\data\s19_live")


def load_lookup(snapshot_path: Path, live: bool = False, timeout: float = 25.0) -> dict[str, Any]:
    if live:
        req = urllib.request.Request(
            OFFICIAL_LOOKUP_URL,
            headers={"User-Agent": "TFT-PackSync/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_bytes(raw)
        return json.loads(raw.decode("utf-8"))
    return json.loads(snapshot_path.read_text(encoding="utf-8"))


def build_id_aliases(
    lookup: dict[str, Any],
    champ_ids: set[str],
    item_ids: set[str],
    trait_ids: set[str],
    augment_ids: set[str],
) -> dict[str, dict[str, str]]:
    """Builds canonical alias tables (`champions`, `items`, `traits`, `augments`).

    Covers all 32 raw->canonical replay aliases (incl. Dec-2 PBE `DA_18_*`/`DA_*18` names,
    `DA_19_*` apiNames, HeroAugment overrides, 3-star copies) plus `TFT19_*` and
    `TFT_Item_*` legacy aliases.
    """
    champ_aliases: dict[str, str] = {
        # Exact 32 raw->canonical aliases verified across 51,329 real MetaTFT matches
        "DA_18_Ahri": "DA_Ahri19",
        "DA_18_Alistar": "DA_Alistar19",
        "DA_18_Alune": "DA_Alune19",
        "DA_18_Aphelios": "DA_Aphelios19",
        "DA_18_Ashe": "DA_Ashe19",
        "DA_18_Camille": "DA_Camille19",
        "DA_18_Elise": "DA_Elise19",
        "DA_18_Ezreal": "DA_Ezreal19",
        "DA_18_GnarSmall": "DA_Gnar19",
        "DA_18_Kayle": "DA_Kayle19",
        "DA_18_Kennen": "DA_Kennen19",
        "DA_18_Kobuko": "DA_Kobuko19",
        "DA_18_Leona": "DA_Leona19",
        "DA_18_Lillia": "DA_Lillia19",
        "DA_18_Rakan": "DA_Rakan19",
        "DA_18_Sett": "DA_Sett19",
        "DA_18_Teemo": "DA_Teemo19",
        "DA_18_Tristana": "DA_Tristana19",
        "DA_18_Varus": "DA_Varus19",
        "DA_18_Xayah": "DA_Xayah19",
        "DA_18_Yorick": "DA_Yorick19",
        "DA_18_Yunara": "DA_Yunara19",
        "DA_19_Ahri": "DA_Ahri19",
        "DA_19_Pentakill_Ghoul": "DA_Pentakill19_Ghoul",
        "DA_19_Pentakill_Maiden": "DA_Pentakill19_Maiden",
        "DA_3StarPyke_InfernalIdol": "DA_Demonvision19_InfernalIdol",
        "DA_Amumu18": "DA_Amumu19",
        "DA_Draven18": "DA_Draven19",
        "DA_Nidalee18_AP": "DA_Nidalee19",
        "DA_Seraphine19_Indie": "DA_SeraphineIndie19",
        "DA_Taric18": "DA_Taric19",
        "DA_Vi18": "DA_Vi19",
        # Hero augment overrides & 3-star copies & transform assets
        "DA_Annie19_HeroAugment_Override": "DA_Annie19",
        "DA_Elise19_HeroAugment_Override": "DA_Elise19",
        "DA_Elise19_Spider": "DA_Elise19",
        "DA_Kennen19_HeroAugment_Override": "DA_Kennen19",
        "DA_Lillia19_HeroAugmentOverride": "DA_Lillia19",
        "DA_Olaf19_HeroAugment_Override": "DA_Olaf19",
        "DA_Renekton19_HeroAugment_Override": "DA_Renekton19",
        "DA_Sett19_HeroAugment_Override": "DA_Sett19",
        "DA_Akali_TrueDamage19_3StarCopy": "DA_Akali_TrueDamage19",
        "DA_Rell19_3StarHorse": "DA_Rell19",
        "DA_Pentakill19_Ghoul_Moshpit": "DA_Pentakill19_Ghoul",
        "DA_Pentakill19_Maiden_Moshpit": "DA_Pentakill19_Maiden",
        "TFT_BlueGolem": "DA_Golem",
        "TFT19_Demonvision_InfernalIdol": "DA_Demonvision19_InfernalIdol",
        "TFT19_Seraphine": "DA_SeraphineRisingStar19",
        "TFT19_Bongos": "DA_OceanSong19_Bongos",
        "TFT19_Maracas": "DA_OceanSong19_Maracas",
        "TFT19_Panflute": "DA_OceanSong19_Panflute",
        "TFT19_Rainstick": "DA_OceanSong19_Rainstick",
        "TFT19_Steeldrum": "DA_OceanSong19_Steeldrum",
        "TFT19_Ukelele": "DA_OceanSong19_Ukelele",
        # Legacy TFT19_* compatibility aliases
        "TFT19_AkaliTD": "DA_Akali_TrueDamage19",
        "TFT19_KaiSa": "DA_Kaisa19",
        "TFT19_Seraphine": "DA_SeraphineIndie19",
    }
    # Auto-add `TFT19_<Stem>` -> `DA_<Stem>19` for all DA_*19 champions
    for cid in sorted(champ_ids):
        if cid.startswith("DA_") and cid.endswith("19"):
            stem = cid[3:-2]
            legacy = f"TFT19_{stem}"
            champ_aliases.setdefault(legacy, cid)
    # Keep only valid target IDs
    champ_aliases = {k: v for k, v in sorted(champ_aliases.items()) if v in champ_ids and k != v}

    item_aliases: dict[str, str] = {
        "TFT_Emblem_CHANGEME": "DA_Prodigy19_Emblem",
        "DA_18_EmblemJuggernaut": "DA_Juggernaut19_Emblem",
        "TFT_Item_Guardbreaker": "DA_StrikersFlail",
        "TFT_Item_StatikkShiv": "DA_VoidStaff",
        "TFT_Item_RunaansHurricane": "DA_KrakensFury",
        "TFT_Item_Redemption": "DA_SpiritVisage",
    }
    # Auto-add TFT_Item_<Name> -> DA_<Name> / DA_Component_<Name>
    for iid in sorted(item_ids):
        if iid.startswith("DA_Component_"):
            stem = iid[len("DA_Component_"):]
            item_aliases.setdefault(f"TFT_Item_{stem}", iid)
        elif iid.startswith("DA_") and not iid.startswith("DA_Artifact_") and not iid.endswith("Emblem"):
            stem = iid[3:]
            item_aliases.setdefault(f"TFT_Item_{stem}", iid)
    item_aliases = {k: v for k, v in sorted(item_aliases.items()) if v in item_ids and k != v}

    trait_aliases: dict[str, str] = {}
    for raw_t in lookup.get("traits", []):
        tid = raw_t["apiName"]
        if tid not in trait_ids:
            continue
        disp = str(raw_t.get("name") or "").replace(" ", "").replace("/", "").replace("-", "")
        if disp and disp != tid:
            trait_aliases[disp] = tid
        if tid.startswith("DA_") and tid.endswith("19"):
            trait_aliases[tid[3:-2]] = tid
    trait_aliases = dict(sorted(trait_aliases.items()))

    aug_aliases: dict[str, str] = {
        "T_AugmentIcon_Diversification": "DA_Diversification",
    }
    aug_aliases = {k: v for k, v in sorted(aug_aliases.items()) if v in augment_ids}

    return {
        "champions": champ_aliases,
        "items": item_aliases,
        "traits": trait_aliases,
        "augments": aug_aliases,
    }


def build_showcase_matchups() -> dict[str, dict[str, Any]]:
    """Builds 3 smoke-test matchups spanning early, mid, and late Set 19 boards."""
    return {
        "s19_live_stage2_early.json": {
            "set_id": "TFTSet19",
            "patch": "19.1-live",
            "stage": 2,
            "seed": 19001,
            "track_label": "s19_live_stage2_early",
            "blue": {
                "augments": ["DA_TonsOfStatsII"],
                "units": [
                    {"champion_id": "DA_Annie19", "star": 2, "row": 0, "col": 2, "items": ["DA_SpiritVisage"]},
                    {"champion_id": "DA_Olaf19", "star": 2, "row": 0, "col": 4, "items": ["DA_SteraksGage"]},
                    {"champion_id": "DA_Lux19", "star": 1, "row": 3, "col": 0, "items": ["DA_VoidStaff"]},
                    {"champion_id": "DA_Yunara19", "star": 2, "row": 3, "col": 6, "items": ["DA_KrakensFury"]},
                ],
            },
            "red": {
                "augments": ["DA_PromisedProtection"],
                "units": [
                    {"champion_id": "DA_Taric19", "star": 2, "row": 0, "col": 2, "items": ["DA_GargoyleStoneplate"]},
                    {"champion_id": "DA_Sett19", "star": 2, "row": 0, "col": 4, "items": ["DA_WarmogsArmor"]},
                    {"champion_id": "DA_Ashe19", "star": 2, "row": 3, "col": 0, "items": ["DA_GuinsoosRageblade"]},
                    {"champion_id": "DA_Zoe19", "star": 2, "row": 3, "col": 6, "items": ["DA_JeweledGauntlet"]},
                ],
            },
        },
        "s19_live_stage4_midgame.json": {
            "set_id": "TFTSet19",
            "patch": "19.1-live",
            "stage": 4,
            "seed": 19002,
            "track_label": "s19_live_stage4_midgame",
            "blue": {
                "augments": ["DA_JeweledLotus_I"],
                "units": [
                    {"champion_id": "DA_Leona19", "star": 2, "row": 0, "col": 2, "items": ["DA_GargoyleStoneplate", "DA_SpiritVisage"]},
                    {"champion_id": "DA_Gragas19", "star": 2, "row": 0, "col": 3, "items": ["DA_SunfireCape"]},
                    {"champion_id": "DA_Lillia19", "star": 2, "row": 0, "col": 4, "items": []},
                    {"champion_id": "DA_Evelynn19", "star": 2, "row": 1, "col": 5, "items": ["DA_HandOfJustice", "DA_StrikersFlail"]},
                    {"champion_id": "DA_Ahri19", "star": 2, "row": 3, "col": 0, "items": ["DA_BlueBuff", "DA_RabadonsDeathcap", "DA_VoidStaff"]},
                    {"champion_id": "DA_Kaisa19", "star": 2, "row": 3, "col": 6, "items": ["DA_GuinsoosRageblade", "DA_InfinityEdge"]},
                    {"champion_id": "DA_Neeko19", "star": 2, "row": 3, "col": 3, "items": []},
                ],
            },
            "red": {
                "augments": ["DA_Ascension"],
                "units": [
                    {"champion_id": "DA_Galio19", "star": 2, "row": 0, "col": 2, "items": ["DA_Crownguard", "DA_WarmogsArmor"]},
                    {"champion_id": "DA_Thresh19", "star": 2, "row": 0, "col": 3, "items": ["DA_BrambleVest", "DA_DragonsClaw"]},
                    {"champion_id": "DA_Nasus19", "star": 2, "row": 0, "col": 4, "items": []},
                    {"champion_id": "DA_Yone19", "star": 2, "row": 1, "col": 1, "items": ["DA_Bloodthirster", "DA_TitansResolve"]},
                    {"champion_id": "DA_Mel19", "star": 2, "row": 3, "col": 0, "items": ["DA_SpearOfShojin", "DA_JeweledGauntlet", "DA_Morellonomicon"]},
                    {"champion_id": "DA_Syndra19", "star": 2, "row": 3, "col": 5, "items": ["DA_AdaptiveHelm"]},
                    {"champion_id": "DA_Lucian19", "star": 2, "row": 3, "col": 6, "items": ["DA_LastWhisper"]},
                ],
            },
        },
        "s19_live_stage5_lategame.json": {
            "set_id": "TFTSet19",
            "patch": "19.1-live",
            "stage": 5,
            "seed": 19003,
            "track_label": "s19_live_stage5_lategame",
            "blue": {
                "augments": ["DA_GiantAndMighty"],
                "units": [
                    {"champion_id": "DA_Shyvana19", "star": 2, "row": 0, "col": 2, "items": ["DA_SpiritVisage_Radiant", "DA_GargoyleStoneplate"]},
                    {"champion_id": "DA_Tibbers19", "star": 2, "row": 0, "col": 3, "items": ["DA_Artifact_MogulsMail"]},
                    {"champion_id": "DA_Rell19", "star": 2, "row": 0, "col": 4, "items": ["DA_IonicSpark", "DA_ProtectorsVow"]},
                    {"champion_id": "DA_Gwen19", "star": 2, "row": 1, "col": 5, "items": ["DA_Bloodthirster", "DA_JeweledGauntlet"]},
                    {"champion_id": "DA_Sona19_IonicSpark", "star": 2, "row": 3, "col": 0, "items": ["DA_GuinsoosRageblade", "DA_SpearOfShojin"]},
                    {"champion_id": "DA_Jinx19", "star": 2, "row": 3, "col": 5, "items": ["DA_KrakensFury", "DA_InfinityEdge", "DA_LastWhisper"]},
                    {"champion_id": "DA_Aurora19", "star": 2, "row": 3, "col": 3, "items": ["DA_RabadonsDeathcap"]},
                    {"champion_id": "DA_Annie19", "star": 2, "row": 0, "col": 1, "items": []},
                ],
            },
            "red": {
                "augments": ["DA_SpiritOfRedemption"],
                "units": [
                    {"champion_id": "DA_Yorick19", "star": 2, "row": 0, "col": 2, "items": ["DA_WarmogsArmor", "DA_Evenshroud"]},
                    {"champion_id": "DA_Zac19", "star": 2, "row": 0, "col": 3, "items": ["DA_SunfireCape", "DA_SteadfastHeart"]},
                    {"champion_id": "DA_DrMundo19", "star": 2, "row": 0, "col": 4, "items": ["DA_SpiritVisage"]},
                    {"champion_id": "DA_Smeech19", "star": 2, "row": 1, "col": 1, "items": ["DA_Artifact_DeathsDefiance", "DA_SteraksGage"]},
                    {"champion_id": "DA_Pyke19", "star": 2, "row": 1, "col": 5, "items": ["DA_Artifact_GoldCollector", "DA_EdgeOfNight"]},
                    {"champion_id": "DA_Zeri19", "star": 2, "row": 3, "col": 6, "items": ["DA_GuinsoosRagebladeRadiant", "DA_Deathblade", "DA_StrikersFlail"]},
                    {"champion_id": "DA_TwistedFate19", "star": 2, "row": 3, "col": 0, "items": ["DA_NashorsTooth", "DA_VoidStaff"]},
                    {"champion_id": "DA_Vi19", "star": 2, "row": 0, "col": 5, "items": ["DA_TitansResolve"]},
                ],
            },
        },
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_pack(
    out_dir: Path = DEFAULT_OUT_DIR,
    snapshot_path: Path = DEFAULT_SNAPSHOT,
    live: bool = False,
) -> dict[str, Any]:
    lookup = load_lookup(snapshot_path, live=live)
    meta = lookup.get("_metadata") or {}
    set_id = str(meta.get("set") or "TFTSet19")
    patch = "19.1-live"

    manifest = default_manifest(set_id, patch)
    traits = build_s19_traits(lookup)
    valid_traits = {t["id"] for t in traits}
    augments = build_s19_augments(lookup)
    items = build_s19_items(lookup, valid_traits)
    champions = build_s19_champions(lookup, valid_traits)
    macro_rules = default_macro_rules(set_id, patch, unlockables=[])

    champ_ids = {c["id"] for c in champions}
    item_ids = {i["id"] for i in items}
    aug_ids = {a["id"] for a in augments}
    aliases = build_id_aliases(lookup, champ_ids, item_ids, valid_traits, aug_ids)
    matchups = build_showcase_matchups()

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "manifest.json", manifest)
    _write_json(out_dir / "traits_and_augments.json", {"traits": traits, "augments": augments})
    _write_json(out_dir / "items.json", items)
    _write_json(out_dir / "champions.json", champions)
    _write_json(out_dir / "macro_rules.json", macro_rules)
    _write_json(out_dir / "id_aliases.json", aliases)

    matchups_dir = out_dir / "matchups"
    matchups_dir.mkdir(parents=True, exist_ok=True)
    for fname, mdata in matchups.items():
        _write_json(matchups_dir / fname, mdata)

    return {
        "out_dir": str(out_dir),
        "set_id": set_id,
        "patch": patch,
        "source_release": meta.get("release"),
        "champions": len(champions),
        "items": len(items),
        "traits": len(traits),
        "augments": len(augments),
        "matchups": len(matchups),
        "aliases": {k: len(v) for k, v in aliases.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate live TFT Set 19 data pack (`data/s19_live/`).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--live", action="store_true", help="Re-fetch official lookup over HTTPS first")
    args = parser.parse_args()

    summary = generate_pack(out_dir=args.out, snapshot_path=args.snapshot, live=args.live)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
