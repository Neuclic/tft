"""Human Macro Comp & Economy Reconstructor (`BuyShop`, `SellSlot`, `RefreshShop`, `BuyXp`, `EndPrepPhase`).

Reconstructs step-by-step Diamond+ (and Emerald-by-currently-Diamond+) macro decision sequences
from downloaded MetaTFT S19 replays (strictly read-only, strictly train-split only — zero
leakage into held-out peer validation pools).

For every Top-4 human game (`placement in 1..4`), reconstructs how the player builds their comp
and spends gold across rounds `2-1..6-6`:
  - `BuyXp` from exact round-to-round XP jumps beyond passive `+2 XP`
  - `SellSlot` from exact `(prev_board + prev_bench + bought) - (end_board + end_bench)` diffs
  - `BuyShop(slot)` from every `shop_pieces[slot_k].bought == True`
  - `RefreshShop` between consecutive shops in `s["shops"]`
  - `EndPrepPhase` on the true post-spend state at end of round (interest / rolldown stop point)

Every single reconstructed `PublicPlayerView` is encoded through Rust
`VecMacroEnv.encode_public_view_json` into the exact locked G2 Contract v1 `[75, 32]` tensor
and `[2040]` legal action mask, and filtered to guarantee 100% mask-legal actions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from autotft_rl.human_peer_pool import (
    TIER_WEIGHTS,
    _clean_unit_items,
    _load_pack_tables,
    _resolve_champion_id,
    _resolve_item_id,
    cell_to_bench_slot,
    cell_to_local_slot,
    discover_eligible_replay_files,
    is_val_split_key,
)

ACTION_BUY_SHOP = 0
ACTION_REFRESH_SHOP = 1
ACTION_BUY_XP = 2
ACTION_PICK_MODAL = 3
ACTION_TOGGLE_LOCK = 4
ACTION_SELL_SLOT = 5
ACTION_MOVE_OR_SWAP = 6
ACTION_APPLY_ITEM = 7
ACTION_COLLECT_ORB = 8
ACTION_END_PREP = 9

MASK_ACTION_TYPE_OFFSET = 0
MASK_BUY_SHOP_OFFSET = 10
MASK_PICK_MODAL_OFFSET = 15
MASK_SELL_SLOT_OFFSET = 19
MASK_MOVE_SRC_OFFSET = 56
MASK_MOVE_DST_OFFSET = 93
MASK_ITEM_SRC_OFFSET = 1462
MASK_ITEM_DST_OFFSET = 1477
MASK_COLLECT_ORB_OFFSET = 2032

BLUE_BOARD_SLOTS = 28
BENCH_SLOTS = 9
UNIT_SLOTS = 37
ITEM_SLOTS = 15
MODAL_SLOTS = 4
ORB_SLOTS = 8
NUM_TOKENS = 75
TOKEN_DIM = 32
ACTION_MASK_LEN = 2040

PLACEMENT_WEIGHTS: dict[int, float] = {
    1: 2.0,
    2: 1.5,
    3: 1.2,
    4: 1.0,
    5: 0.5,
    6: 0.35,
    7: 0.25,
    8: 0.2,
}

# Worker-local cached Rust VecMacroEnv encoder (1 env, zero-overhead vocab reuse)
_WORKER_ENV: Any = None
_WORKER_PACK_DIR: str = ""
_WORKER_TABLES: dict[str, Any] = {}
_WORKER_PEER_FB: dict[str, list[dict[str, Any]]] = {}
_WORKER_PEER_CHAMPS: list[str] = []
_WORKER_PEER_ITEMS: list[str] = []


def _import_tft_py() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    pyd_dir = str(repo_root / "crates" / "tft-py" / "python")
    if pyd_dir not in sys.path:
        sys.path.insert(0, pyd_dir)
    import tft_py  # type: ignore

    return tft_py


def _init_worker(pack_dir_str: str, peer_pool_path_str: str = "") -> None:
    global _WORKER_ENV, _WORKER_PACK_DIR, _WORKER_TABLES
    global _WORKER_PEER_FB, _WORKER_PEER_CHAMPS, _WORKER_PEER_ITEMS
    _WORKER_PACK_DIR = pack_dir_str
    tft_py = _import_tft_py()
    _WORKER_ENV = tft_py.VecMacroEnv(pack_dir_str, num_envs=1, base_seed=19_001, auto_reset=False)
    _WORKER_TABLES = _load_macro_tables(Path(pack_dir_str))
    _WORKER_PEER_FB = {}
    _WORKER_PEER_CHAMPS = []
    _WORKER_PEER_ITEMS = []
    if peer_pool_path_str and Path(peer_pool_path_str).is_file():
        try:
            raw = json.loads(Path(peer_pool_path_str).read_text(encoding="utf-8"))
            _WORKER_PEER_FB = dict(raw.get("round_fallback") or {})
            _WORKER_PEER_CHAMPS = raw.get("champions") or []
            _WORKER_PEER_ITEMS = raw.get("items") or []
            if not _WORKER_PEER_FB and raw.get("trajectories"):
                fb_tmp: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for tr in raw["trajectories"]:
                    for sr_k, bd_v in (tr.get("rounds") or {}).items():
                        if len(fb_tmp[sr_k]) < 64:
                            fb_tmp[sr_k].append(bd_v)
                _WORKER_PEER_FB = dict(fb_tmp)
            if "train" in Path(peer_pool_path_str).name.lower() and raw.get("trajectories"):
                _populate_empirical_bis_tables(_WORKER_TABLES, raw)
        except Exception:
            pass


def _load_macro_tables(pack_dir: Path) -> dict[str, Any]:
    tables = _load_pack_tables(pack_dir)
    champs_raw = json.loads((pack_dir / "champions.json").read_text(encoding="utf-8"))
    items_raw = json.loads((pack_dir / "items.json").read_text(encoding="utf-8"))
    items_list = items_raw if isinstance(items_raw, list) else items_raw.get("items", [])
    rules_raw = json.loads((pack_dir / "macro_rules.json").read_text(encoding="utf-8"))
    ta_raw = json.loads((pack_dir / "traits_and_augments.json").read_text(encoding="utf-8"))

    champ_cost: dict[str, int] = {}
    champ_role: dict[str, str] = {}
    champ_range: dict[str, int] = {}
    champ_ad1: dict[str, float] = {}
    for c in champs_raw:
        cid = c.get("id")
        if cid:
            champ_cost[cid] = int(c.get("cost", 1))
            champ_role[cid] = str(c.get("role", "Tank"))
            st_c = c.get("stats") or {}
            champ_range[cid] = int(st_c.get("range_hex", 1))
            ad_raw = st_c.get("ad") or [40.0]
            champ_ad1[cid] = (
                float(ad_raw[0]) if isinstance(ad_raw, list) and ad_raw else float(ad_raw or 40.0)
            )

    item_category: dict[str, str] = {}
    item_recipe: dict[str, tuple[str, str]] = {}
    recipe_pair_to_item: dict[tuple[str, str], str] = {}
    component_items: list[str] = []
    artifact_items: list[str] = []
    radiant_items: list[str] = []
    item_role_score: dict[str, dict[str, float]] = {}

    for it in items_list:
        iid = it.get("id")
        if not iid:
            continue
        cat = str(it.get("category", "Completed"))
        item_category[iid] = cat
        rec = it.get("recipe")
        if isinstance(rec, list) and len(rec) == 2 and rec[0] and rec[1]:
            ca, cb = str(rec[0]), str(rec[1])
            item_recipe[iid] = (ca, cb)
            key_p = (ca, cb) if ca <= cb else (cb, ca)
            recipe_pair_to_item[key_p] = iid
        if cat == "Component" and iid not in ("DA_Component_Spatula", "DA_Component_FryingPan"):
            component_items.append(iid)
        elif cat == "Artifact":
            artifact_items.append(iid)
        elif cat == "Radiant":
            radiant_items.append(iid)

        # Compute sharp AD / AP / Tank role fit (penalizing obvious role mismatches like Deathblade on Caster or Tank item on Carry)
        ad_s, ap_s, tk_s = 0.0, 0.0, 0.0
        for m in it.get("modifiers") or []:
            st = str(m.get("stat", ""))
            val = float(m.get("value", 0.0))
            if st in ("AdPct", "AdFlat", "AsPct"):
                ad_s += abs(val) * (12.0 if "Pct" in st else 0.35)
            elif st == "CritRateFlat":
                ad_s += abs(val) * 5.0
                ap_s += abs(val) * 5.0
            if st in ("ApFlat", "ManaAmpFlat", "StartManaFlat"):
                ap_s += abs(val) * (0.30 if "Flat" in st and "ManaAmp" not in st else 12.0)
            if st in ("MaxHpFlat", "MaxHpPct", "ArmorFlat", "MrFlat", "DmgReductionPct"):
                tk_s += abs(val) * (0.018 if st == "MaxHpFlat" else (0.15 if "Flat" in st else 14.0))
        is_pure_tank = tk_s > 1.8 and ad_s < 0.8 and ap_s < 0.8
        is_pure_ad = ad_s > 1.5 and ap_s < 0.6 and tk_s < 1.2
        is_pure_ap = ap_s > 1.5 and ad_s < 0.6 and tk_s < 1.2
        item_role_score[iid] = {
            "Tank": (tk_s * 2.0 + 1.0) if not (is_pure_ad or is_pure_ap) else -6.0,
            "Fighter": (ad_s * 1.1 + tk_s * 0.9 + ap_s * 0.4 + 0.5),
            "Assassin": (ad_s * 1.2 + ap_s * 1.1 + 0.4) if not is_pure_tank else -4.0,
            "Marksman": (ad_s * 2.0 + 1.0) if not (is_pure_tank or is_pure_ap) else -6.0,
            "Caster": (ap_s * 2.0 + 1.0) if not (is_pure_tank or is_pure_ad) else -6.0,
            "Specialist": (max(ad_s, ap_s) * 1.6 + 0.5) if not is_pure_tank else -3.0,
        }

    trait_breakpoints: dict[str, list[int]] = {}
    for tr in ta_raw.get("traits") or []:
        tid = tr.get("id")
        if tid:
            bps = sorted({int(b["min_units"]) for b in (tr.get("breakpoints") or []) if "min_units" in b})
            trait_breakpoints[str(tid)] = bps

    xp_req_raw = rules_raw.get("xp_to_next_level") or {}
    xp_to_next: dict[int, int] = {int(k): int(v) for k, v in xp_req_raw.items()}
    cum_xp: dict[int, int] = {1: 0}
    acc = 0
    for lvl in range(1, 10):
        acc += xp_to_next.get(lvl, 0)
        cum_xp[lvl + 1] = acc

    aug_ids: list[str] = []
    augs_by_tier: dict[str, list[str]] = {"Silver": [], "Gold": [], "Prismatic": []}
    aug_profiles: dict[str, dict[str, Any]] = {}
    aug_norm_map: dict[str, str] = {}
    trait_ids_list = sorted(trait_breakpoints.keys())

    for a in ta_raw.get("augments") or []:
        if not isinstance(a, dict) or not a.get("id"):
            continue
        aid = str(a["id"])
        if aid != "TFT19_Augment_Recombobulator":
            aug_ids.append(aid)
        tier_s = str(a.get("tier", "Gold"))
        augs_by_tier.setdefault(tier_s, []).append(aid)
        aug_norm_map[aid.lower().replace("_", "")] = aid
        if aid.startswith("DA_"):
            aug_norm_map[aid[3:].lower().replace("_", "")] = aid

        assoc_traits: set[str] = set()
        opens_art, opens_rad, is_recomb = False, False, ("Recombobulator" in aid)
        econ_val, item_val, combat_val = 0.0, 0.0, 0.0
        for m in a.get("modifiers") or []:
            combat_val += 1.2
        if a.get("triggers"):
            combat_val += 2.2
        for hk in a.get("macro_hooks") or []:
            ev = hk.get("event")
            hn = str(hk.get("hook_name") or "")
            vs = hk.get("vars") or {}
            if ev == "OnRoundStart":
                econ_val += float(hk.get("gold_delta", 0)) * 0.9 + float(hk.get("xp_delta", 0)) * 0.8
                econ_val += float(hk.get("free_rolls", 0)) * 0.9 + float(vs.get("initial_gold", 0.0)) * 0.18
                econ_val += float(vs.get("initial_free_rolls", 0.0)) * 0.25
                item_val += float(vs.get("bonus_components", 0.0)) * 1.4
            elif ev == "OnBuyXp":
                econ_val += float(hk.get("bonus_xp", 0)) * 1.2 + float(vs.get("initial_xp", 0.0)) * 0.16
            elif ev == "OnShopRoll":
                econ_val += float(hk.get("free_roll_chance", 0.0)) * 4.5
            elif ev == "InvokeMacroHook":
                if hn == "portable_forge":
                    opens_art = True
                    item_val += 3.2
                elif hn == "radiant_relics":
                    opens_rad = True
                    item_val += 4.2
                elif hn in ("hedge_fund", "rich_get_richer"):
                    econ_val += 4.0
                elif hn == "recombobulator":
                    is_recomb = True
                elif hn == "grant_random_completed":
                    item_val += 2.6 * float(vs.get("count", 1.0))
                elif hn == "grant_random_emblem":
                    item_val += 2.4 * float(vs.get("count", 1.0))
                elif hn == "grant_components":
                    item_val += 1.35 * float(vs.get("count", 1.0))
                elif hn == "grant_random_champion":
                    c_st = float(vs.get("star", 1.0))
                    c_co = float(vs.get("cost", 1.0))
                    combat_val += (0.5 * c_co * c_st) * min(3.0, float(vs.get("count", 1.0)))
                elif hn.startswith("grant_item:"):
                    gi = hn.split(":", 1)[1]
                    cnt = float(vs.get("count", 1.0))
                    gt = tables["item_grants_trait"].get(gi)
                    if gt:
                        assoc_traits.add(gt)
                    gcat = item_category.get(gi, "Completed")
                    item_val += (1.3 if gcat == "Component" else (0.6 if gcat == "Consumable" else 2.5)) * cnt
                elif hn.startswith("grant_champion:"):
                    gc = hn.split(":", 1)[1]
                    for tr_c in tables["champ_innate_traits"].get(gc, ()):
                        if not tr_c.endswith("_UniqueTrait"):
                            assoc_traits.add(tr_c)
                    combat_val += 0.9

        aid_low = aid.lower()
        for tid in trait_ids_list:
            if tid.endswith("Trait"):
                continue
            core = tid.replace("DA_", "").replace("19", "").lower()
            if len(core) >= 3 and core in aid_low:
                assoc_traits.add(tid)

        aug_profiles[aid] = {
            "tier": tier_s,
            "assoc_traits": assoc_traits,
            "opens_artifact": opens_art,
            "opens_radiant": opens_rad,
            "is_recomb": is_recomb,
            "combat_val": combat_val,
            "item_val": item_val,
            "econ_val": econ_val,
        }

    aug_ids.sort()
    for k_t in augs_by_tier:
        augs_by_tier[k_t].sort()

    tables["champ_cost"] = champ_cost
    tables["champ_role"] = champ_role
    tables["champ_range"] = champ_range
    tables["champ_ad1"] = champ_ad1
    tables["item_category"] = item_category
    tables["item_recipe"] = item_recipe
    tables["recipe_pair_to_item"] = recipe_pair_to_item
    tables["component_items"] = sorted(component_items)
    tables["artifact_items"] = sorted(artifact_items)
    tables["radiant_items"] = sorted(radiant_items)
    tables["item_role_score"] = item_role_score
    tables["trait_breakpoints"] = trait_breakpoints
    tables["xp_to_next"] = xp_to_next
    tables["cum_xp"] = cum_xp
    tables["augment_ids"] = aug_ids
    tables["augs_by_tier"] = augs_by_tier
    tables["aug_profiles"] = aug_profiles
    tables["aug_norm_map"] = aug_norm_map
    _populate_empirical_bis_tables(tables, None)
    return tables


def _classify_item_phys_class(iid: str, tables: Mapping[str, Any]) -> str:
    cat = tables["item_category"].get(iid, "Completed")
    if cat == "Component":
        return "component"
    if cat == "Consumable":
        return "consumable"
    if tables["item_grants_trait"].get(iid):
        return "emblem"
    n = iid.lower().replace("_", "")
    if "thiefsgloves" in n:
        return "thiefs_gloves"
    if any(k in n for k in ("tacticians", "forceofnature")):
        return "team_size"
    if any(
        k in n
        for k in (
            "warmog",
            "gargoyle",
            "sunfire",
            "spiritvisage",
            "evenshroud",
            "protectorsvow",
            "steadfastheart",
            "randuin",
            "zzrot",
            "bramble",
            "dragonsclaw",
            "redemption",
            "hullcrusher",
            "lightshield",
            "indomitable",
            "mogulsmail",
        )
    ):
        return "pure_tank"
    if any(k in n for k in ("ionicspark", "crownguard")):
        return "ap_tank_flex"
    if any(
        k in n
        for k in (
            "steraks",
            "titansresolve",
            "bloodthirster",
            "edgeofnight",
            "quicksilver",
            "deathsdefiance",
            "silvermeredawn",
            "titanichydra",
            "infinityforce",
            "hellfirehatchet",
        )
    ):
        return "bruiser"
    if any(
        k in n
        for k in (
            "deathblade",
            "infinityedge",
            "lastwhisper",
            "krakensfury",
            "runaans",
            "fishbones",
            "goldcollector",
            "navoriflickerblade",
        )
    ):
        return "pure_ad"
    if any(
        k in n
        for k in (
            "rabadon",
            "jeweledgauntlet",
            "voidstaff",
            "archangels",
            "morellonomicon",
            "nashorstooth",
            "hextechgunblade",
            "statikkshiv",
            "blightedjewel",
            "blightingjewel",
            "zhonyas",
            "dawncore",
            "manazane",
            "lichbane",
            "eternalpact",
        )
    ):
        return "pure_ap"
    return "hybrid_carry"


def _populate_empirical_bis_tables(
    tables: dict[str, Any],
    train_pool_raw: Optional[Mapping[str, Any]],
) -> None:
    """Builds strict train-only per-champion BiS item scores & physical build archetypes."""
    item_phys: dict[str, str] = {}
    for iid in tables["item_ids"]:
        item_phys[iid] = _classify_item_phys_class(iid, tables)
    tables["item_phys_class"] = item_phys

    emp_cnt: dict[str, Counter] = defaultdict(Counter)
    if train_pool_raw is not None:
        p_champs = train_pool_raw.get("champions") or []
        p_items = train_pool_raw.get("items") or []
        for tr in train_pool_raw.get("trajectories") or ():
            pl = int(tr.get("real_placement") or 5)
            if not (1 <= pl <= 4):
                continue
            w = 2.0 if pl == 1 else (1.5 if pl == 2 else (1.2 if pl == 3 else 1.0))
            rounds = tr.get("rounds") or {}
            if not rounds:
                continue
            for sr in sorted(rounds.keys())[-3:]:
                for u in (rounds[sr].get("units") or ()):
                    if not isinstance(u, list) or len(u) < 4:
                        continue
                    c_i = int(u[0])
                    if not (0 <= c_i < len(p_champs)):
                        continue
                    cid = p_champs[c_i]
                    for it_i in u[3]:
                        if 0 <= int(it_i) < len(p_items):
                            iid = p_items[int(it_i)]
                            ic = item_phys.get(iid, "hybrid_carry")
                            if ic not in ("component", "consumable", "team_size"):
                                emp_cnt[cid][iid] += w

    champ_build_arch: dict[str, str] = {}
    champ_emp_share: dict[str, dict[str, float]] = {}
    for cid in tables["champ_ids"]:
        rng = int(tables["champ_range"].get(cid, 1))
        role = str(tables["champ_role"].get(cid, "Tank"))
        ad1 = float(tables["champ_ad1"].get(cid, 40.0))
        cnts = emp_cnt.get(cid) or Counter()
        tot = float(sum(cnts.values()))
        if tot > 0.0:
            champ_emp_share[cid] = {k: float(v) / tot for k, v in cnts.items()}
        else:
            champ_emp_share[cid] = {}

        if rng <= 1 and role == "Tank" and cid not in ("DA_Sett19", "DA_Renekton19", "DA_Olaf19"):
            arch = "tank"
        elif tot >= 12.0:
            ad_m = sum(v for k, v in cnts.items() if item_phys.get(k) == "pure_ad")
            ap_m = sum(v for k, v in cnts.items() if item_phys.get(k) == "pure_ap")
            tk_m = sum(v for k, v in cnts.items() if item_phys.get(k) in ("pure_tank", "ap_tank_flex"))
            br_m = sum(v for k, v in cnts.items() if item_phys.get(k) == "bruiser")
            if rng <= 2:
                if tk_m > max(ad_m + br_m, ap_m) * 1.15:
                    arch = "tank"
                elif ap_m > (ad_m + 0.65 * br_m):
                    arch = "ap_fighter"
                else:
                    arch = "ad_fighter"
            else:
                arch = "ad_carry" if ad_m >= ap_m and ad_m > 0.0 else ("ap_carry" if ap_m > 0.0 else ("ad_carry" if ad1 >= 44.0 else "ap_carry"))
        else:
            if rng <= 1 and role == "Tank":
                arch = "tank"
            elif rng <= 2:
                arch = "ad_fighter" if ad1 >= 45.0 else "ap_fighter"
            else:
                arch = "ad_carry" if ad1 >= 45.0 else "ap_carry"
        champ_build_arch[cid] = arch

    tables["champ_build_arch"] = champ_build_arch
    tables["champ_emp_item_share"] = champ_emp_share


def _compute_active_traits(
    units: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Any],
) -> dict[str, int]:
    """Computes exact active trait counts matching Rust `compute_active_traits_from_units`."""
    innate_map = tables["champ_innate_traits"]
    grants_map = tables["item_grants_trait"]
    seen_champs: set[str] = set()
    counts: Counter = Counter()
    for u in units:
        cid = u.get("champion_id")
        if not cid:
            continue
        if cid not in seen_champs:
            seen_champs.add(cid)
            for tr in innate_map.get(cid, ()):
                counts[tr] += 1
        for iid in u.get("items") or ():
            gt = grants_map.get(iid)
            if gt:
                counts[gt] += 1
    return dict(counts)


def _stage_augment_count(stage: int, round_num: int) -> int:
    if stage < 2:
        return 0
    if stage == 2 or (stage == 3 and round_num < 2):
        return 1
    if stage == 3 or (stage == 4 and round_num < 2):
        return 2
    return 3


def _champ_sell_value(cost: int, star: int) -> int:
    copies = 1 if star <= 1 else (3 if star == 2 else 9)
    if star == 1 or cost <= 1:
        return max(1, cost * copies)
    return max(1, cost * copies - 1)


def _star_copies(star: int) -> int:
    return 1 if star <= 1 else (3 if star == 2 else 9)


def _extract_final_placement(d: Mapping[str, Any], sd: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """Extracts exact final placement `1..8` from the replay's terminal roster / `me` state."""
    me_name = str(d.get("summoner_name") or "").strip()
    me_tag = str(d.get("tagline") or "").strip().lower()

    # Search from the last stage entry backward for a valid non-zero rank
    for s in reversed(sd):
        if not isinstance(s, dict):
            continue
        ps = (s.get("roster") or {}).get("player_status") or {}
        if isinstance(ps, dict):
            entry = ps.get(me_name)
            if not isinstance(entry, dict) and me_name:
                # Case-insensitive or tagline fallback
                me_low = me_name.lower()
                for k, v in ps.items():
                    if not isinstance(v, dict):
                        continue
                    if k.strip().lower() == me_low or (
                        me_tag and str(v.get("tag_line") or "").strip().lower() == me_tag
                    ):
                        entry = v
                        break
            if isinstance(entry, dict):
                try:
                    rk = int(entry.get("rank") or 0)
                    if 1 <= rk <= 8:
                        return rk
                except (TypeError, ValueError):
                    pass
        me = s.get("me") or {}
        try:
            rk = int(me.get("rank") or 0)
            if 1 <= rk <= 8:
                return rk
        except (TypeError, ValueError):
            pass
    return None


def _is_action_legal(mask: Sequence[int], act: tuple[int, int, int]) -> bool:
    t, a0, a1 = act
    if not (0 <= t < 10) or mask[MASK_ACTION_TYPE_OFFSET + t] != 1:
        return False
    if t == ACTION_BUY_SHOP:
        return 0 <= a0 < 5 and mask[MASK_BUY_SHOP_OFFSET + a0] == 1
    if t == ACTION_PICK_MODAL:
        return 0 <= a0 < MODAL_SLOTS and mask[MASK_PICK_MODAL_OFFSET + a0] == 1
    if t == ACTION_SELL_SLOT:
        return 0 <= a0 < UNIT_SLOTS and mask[MASK_SELL_SLOT_OFFSET + a0] == 1
    if t == ACTION_MOVE_OR_SWAP:
        return (
            0 <= a0 < UNIT_SLOTS
            and 0 <= a1 < UNIT_SLOTS
            and mask[MASK_MOVE_SRC_OFFSET + a0] == 1
            and mask[MASK_MOVE_DST_OFFSET + a0 * UNIT_SLOTS + a1] == 1
        )
    if t == ACTION_APPLY_ITEM:
        return (
            0 <= a0 < ITEM_SLOTS
            and 0 <= a1 < UNIT_SLOTS
            and mask[MASK_ITEM_SRC_OFFSET + a0] == 1
            and mask[MASK_ITEM_DST_OFFSET + a0 * UNIT_SLOTS + a1] == 1
        )
    if t == ACTION_COLLECT_ORB:
        return 0 <= a0 < ORB_SLOTS and mask[MASK_COLLECT_ORB_OFFSET + a0] == 1
    return True


def _resolve_match_champ(
    raw_name: Optional[str],
    local_row: int,
    stage: int,
    match_raw_map: dict[str, str],
    used_champs: set[str],
    tables: Mapping[str, Any],
) -> Optional[str]:
    if not raw_name:
        return None
    s = str(raw_name)
    if s in match_raw_map:
        return match_raw_map[s]
    cid, kind = _resolve_champion_id(s, local_row, stage, used_champs, tables)
    if cid is None or kind == "skip_summon":
        return None
    match_raw_map[s] = cid
    return cid


def _extract_raw_items(u: Mapping[str, Any]) -> list[str]:
    raw_its = [u.get(k) for k in ("item_1", "item_2", "item_3") if u.get(k)]
    if not raw_its:
        raw_its = [x for x in (u.get("items") or []) if x]
    return raw_its


def _parse_board_and_bench(
    s: Mapping[str, Any],
    stage: int,
    match_raw_map: dict[str, str],
    tables: Mapping[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Parses `(board_by_slot, bench_by_slot)` with consistent match-level proxy mapping."""
    bd = (s.get("board") or {}).get("board_pieces") or {}
    bn = (s.get("bench") or {}).get("bench_pieces") or {}
    item_ids = tables["item_ids"]
    used_champs: set[str] = set()

    board: dict[int, dict[str, Any]] = {}
    if isinstance(bd, dict):
        parsed: list[tuple[int, Mapping[str, Any]]] = []
        for cell, u in bd.items():
            if not isinstance(u, dict):
                continue
            slot = cell_to_local_slot(cell)
            if slot is not None:
                parsed.append((slot, u))
        parsed.sort(key=lambda x: x[0])
        for slot, u in parsed:
            if slot in board or len(board) >= 12:
                continue
            cid = _resolve_match_champ(u.get("name"), slot // 7, stage, match_raw_map, used_champs, tables)
            if cid is None:
                continue
            used_champs.add(cid)
            try:
                star = max(1, min(3, int(u.get("level") or 1)))
            except (TypeError, ValueError):
                star = 1
            it_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
            board[slot] = {
                "champion_id": cid,
                "star": star,
                "items": [item_ids[i] for i in it_idxs],
            }

    bench: dict[int, dict[str, Any]] = {}
    if isinstance(bn, dict):
        parsed_b: list[tuple[int, Mapping[str, Any]]] = []
        for cell, u in bn.items():
            if not isinstance(u, dict):
                continue
            bslot = cell_to_bench_slot(cell)
            if bslot is not None:
                parsed_b.append((bslot, u))
        parsed_b.sort(key=lambda x: x[0])
        for bslot, u in parsed_b:
            if bslot in bench:
                continue
            cid = _resolve_match_champ(u.get("name"), 2, stage, match_raw_map, used_champs, tables)
            if cid is None:
                continue
            try:
                star = max(1, min(3, int(u.get("level") or 1)))
            except (TypeError, ValueError):
                star = 1
            it_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
            bench[bslot] = {
                "champion_id": cid,
                "star": star,
                "items": [item_ids[i] for i in it_idxs],
            }

    return board, bench


def _auto_combine(
    board: dict[int, dict[str, Any]],
    bench: dict[int, dict[str, Any]],
    cid: str,
) -> None:
    """Replicates Rust 3x1* -> 2* and 3x2* -> 3* auto-combine cleanly."""
    for star in (1, 2):
        while True:
            b_slots = [sl for sl, u in sorted(board.items()) if u["champion_id"] == cid and u["star"] == star]
            bn_slots = [sl for sl, u in sorted(bench.items()) if u["champion_id"] == cid and u["star"] == star]
            total = len(b_slots) + len(bn_slots)
            if total < 3:
                break
            # Prefer upgrading a board unit if present, else lowest bench slot
            merged_items: list[str] = []
            if b_slots:
                keep_loc = ("board", b_slots[0])
                others = [("board", x) for x in b_slots[1:]] + [("bench", x) for x in bn_slots]
            else:
                keep_loc = ("bench", bn_slots[0])
                others = [("bench", x) for x in bn_slots[1:]]
            consume = others[:2]
            keep_dict = board[keep_loc[1]] if keep_loc[0] == "board" else bench[keep_loc[1]]
            merged_items.extend(keep_dict["items"])
            for loc, sl in consume:
                rem = board.pop(sl) if loc == "board" else bench.pop(sl)
                for it in rem["items"]:
                    if len(merged_items) < 3:
                        merged_items.append(it)
            keep_dict["star"] = star + 1
            keep_dict["items"] = merged_items[:3]


def _decode_fallback_peer_board(
    snap: Mapping[str, Any],
    base_uid: int,
) -> tuple[list[dict[str, Any]], int, int]:
    units_out: list[dict[str, Any]] = []
    champs = _WORKER_PEER_CHAMPS
    items = _WORKER_PEER_ITEMS
    uid = base_uid
    for u in snap.get("units") or ():
        if len(units_out) >= 12:
            break
        c_idx, star, slot, it_idxs = u
        if not (0 <= c_idx < len(champs)):
            continue
        lr, col = divmod(int(slot), 7)
        units_out.append(
            {
                "unit_id": uid,
                "champion_id": champs[c_idx],
                "star": max(1, min(3, int(star))),
                "row": 4 + lr,
                "col": col,
                "items": [items[i] for i in it_idxs if 0 <= i < len(items)][:3],
                "team": "Blue",
                "alive": True,
            }
        )
        uid += 1
    lvl = max(1, min(10, int(snap.get("level") or max(1, len(units_out)))))
    gold = max(0, int(snap.get("gold") or 20))
    return units_out, lvl, gold


def _parse_opponents_view(
    s: Mapping[str, Any],
    me_name: str,
    sr_str: str,
    stage: int,
    round_num: int,
    tables: Mapping[str, Any],
    match_rng: random.Random,
    opp_aug_pool: Sequence[list[str]],
) -> list[dict[str, Any]]:
    ps = (s.get("roster") or {}).get("player_status") or {}
    opp_rows: list[tuple[int, int, bool]] = []
    if isinstance(ps, dict):
        me_low = me_name.strip().lower()
        for nm, st in ps.items():
            if not isinstance(st, dict) or nm.strip().lower() == me_low:
                continue
            try:
                hp = max(0, int(st.get("health") or 0))
            except (TypeError, ValueError):
                hp = 50
            try:
                lvl = max(1, min(10, int(st.get("xp") or stage + 2)))
            except (TypeError, ValueError):
                lvl = min(10, stage + 2)
            opp_rows.append((hp, lvl, hp > 0))
    while len(opp_rows) < 7:
        opp_rows.append((max(10, 100 - stage * 12), min(9, stage + 2), True))
    opp_rows = opp_rows[:7]

    # Attach current round's visible opponent board to seat 1 (if present)
    opp_units_seat1: list[dict[str, Any]] = []
    opp_bd = (s.get("board") or {}).get("opponent_board_pieces") or {}
    if isinstance(opp_bd, dict):
        item_ids = tables["item_ids"]
        opp_used: set[str] = set()
        opp_raw_map: dict[str, str] = {}
        uid = 500
        for cell, u in opp_bd.items():
            if not isinstance(u, dict) or len(opp_units_seat1) >= 12:
                continue
            slot = cell_to_local_slot(cell)
            if slot is None:
                continue
            cid = _resolve_match_champ(u.get("name"), slot // 7, stage, opp_raw_map, opp_used, tables)
            if cid is None:
                continue
            opp_used.add(cid)
            try:
                star = max(1, min(3, int(u.get("level") or 1)))
            except (TypeError, ValueError):
                star = 1
            it_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
            local_row, col = divmod(slot, 7)
            opp_units_seat1.append(
                {
                    "unit_id": uid,
                    "champion_id": cid,
                    "star": star,
                    "row": 4 + local_row,
                    "col": col,
                    "items": [item_ids[i] for i in it_idxs],
                    "team": "Blue",
                    "alive": True,
                }
            )
            uid += 1

    fb_list = _WORKER_PEER_FB.get(sr_str) or _WORKER_PEER_FB.get(f"{stage}-2") or []
    n_augs = _stage_augment_count(stage, round_num)

    out: list[dict[str, Any]] = []
    for k, (hp, lvl, alive) in enumerate(opp_rows):
        seat_idx = 1 + k
        gold_tier = 3 if stage >= 3 else 1
        if alive:
            if k == 0 and opp_units_seat1:
                units_here = opp_units_seat1
            elif fb_list:
                snap = fb_list[match_rng.randrange(len(fb_list))]
                units_here, fb_lvl, fb_gold = _decode_fallback_peer_board(snap, 600 + k * 30)
                lvl = max(lvl, fb_lvl)
                gold_tier = min(10, fb_gold // 10)
            else:
                units_here = opp_units_seat1
            traits_here = _compute_active_traits(units_here, tables)
            augs_here = opp_aug_pool[k][:n_augs] if k < len(opp_aug_pool) else []
        else:
            units_here = []
            traits_here = {}
            augs_here = []
        out.append(
            {
                "seat_idx": seat_idx,
                "hp": hp,
                "alive": alive,
                "level": lvl,
                "gold_tier": gold_tier,
                "augments": augs_here,
                "active_traits": traits_here,
                "units": units_here,
                "is_candidate_opponent": alive,
            }
        )
    return out


def _parse_self_items(
    s: Mapping[str, Any],
    me_name: str,
    tables: Mapping[str, Any],
) -> list[dict[str, Any]]:
    ib = s.get("item_bench")
    if not isinstance(ib, list):
        return []
    me_low = me_name.strip().lower()
    items_out: list[dict[str, Any]] = []
    slot = 0
    for entry in ib:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("summoner") or "").strip().lower() != me_low:
            continue
        for bi in entry.get("bench_items") or []:
            if not isinstance(bi, dict):
                continue
            iid = _resolve_item_id(bi.get("name"), tables)
            if not iid:
                continue
            cnt = max(1, min(3, int(bi.get("count") or 1)))
            for _ in range(cnt):
                if slot >= 15:
                    break
                items_out.append({"slot": slot, "item_id": iid, "is_consumable": False})
                slot += 1
        break
    return items_out


def _build_public_view_json(
    *,
    stage_round: str,
    stage: int,
    round_num: int,
    gold: int,
    level: int,
    xp_cur: int,
    hp: int,
    streak: int,
    shop_slots: list[dict[str, Any]],
    board: Mapping[int, Mapping[str, Any]],
    bench: Mapping[int, Mapping[str, Any]],
    items: list[dict[str, Any]],
    opponents: list[dict[str, Any]],
    augments: list[str],
    tables: Mapping[str, Any],
    prep_remaining_sec: float = 30.0,
    modal_choices: Optional[list[dict[str, Any]]] = None,
    loot_orbs: Optional[list[dict[str, Any]]] = None,
) -> str:
    req = tables["xp_to_next"].get(level, 0) if level < 10 else 0
    xp_to_next = max(0, req - xp_cur) if level < 10 else 0

    board_list = []
    uid = 1
    for slot, u in sorted(board.items()):
        lr, col = divmod(slot, 7)
        board_list.append(
            {
                "unit_id": uid,
                "champion_id": u["champion_id"],
                "star": u["star"],
                "row": 4 + lr,
                "col": col,
                "items": list(u["items"]),
                "team": "Blue",
                "alive": True,
            }
        )
        uid += 1

    bench_list = []
    for bslot, u in sorted(bench.items()):
        bench_list.append(
            {
                "unit_id": uid,
                "champion_id": u["champion_id"],
                "star": u["star"],
                "row": -1,
                "col": bslot,
                "items": list(u["items"]),
                "team": "Blue",
                "alive": True,
            }
        )
        uid += 1

    cand_mask = 0
    for o in opponents:
        if o["alive"]:
            cand_mask |= 1 << int(o["seat_idx"])

    active_traits = _compute_active_traits(board_list, tables)

    view = {
        "self_seat": 0,
        "phase": "prep",
        "stage_round": stage_round,
        "stage": stage,
        "round_num": round_num,
        "prep_remaining_sec": float(prep_remaining_sec),
        "gold": max(0, int(gold)),
        "level": max(1, min(10, int(level))),
        "xp_to_next": int(xp_to_next),
        "streak": max(-10, min(10, int(streak))),
        "hp": max(1, min(100, int(hp))),
        "free_rerolls": 0,
        "shop_locked": False,
        "shop": shop_slots,
        "board": board_list,
        "bench": bench_list,
        "items": items,
        "modal_choices": modal_choices if modal_choices is not None else [],
        "opponents": opponents,
        "loot_orbs": loot_orbs if loot_orbs is not None else [],
        "candidate_opponents_mask": cand_mask,
        "active_traits": active_traits,
        "augments": augments,
        "placement_if_done": None,
    }
    return json.dumps(view, separators=(",", ":"))


def _reconstruct_match_transitions(
    fp: str,
    tier: str,
    *,
    max_placement: int = 4,
    include_end_prep: bool = True,
    max_rerolls_per_round: int = 16,
) -> tuple[list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]], Counter]:
    """Reconstructs step-by-step legal macro transitions from a single MetaTFT replay JSON."""
    stats: Counter = Counter()
    env = _WORKER_ENV
    tables = _WORKER_TABLES
    champ_cost = tables["champ_cost"]
    xp_to_next_tbl = tables["xp_to_next"]
    cum_xp_tbl = tables["cum_xp"]

    try:
        with open(fp, "r", encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        stats["parse_errors"] += 1
        return [], stats

    sd = d.get("stage_data")
    if isinstance(sd, str):
        try:
            sd = json.loads(sd)
        except Exception:
            stats["stage_data_errors"] += 1
            return [], stats
    if not isinstance(sd, list) or len(sd) < 8:
        stats["too_short"] += 1
        return [], stats

    placement = _extract_final_placement(d, sd)
    if placement is None:
        stats["no_placement"] += 1
        return [], stats
    stats[f"placement_{placement}"] += 1
    if placement > max_placement:
        stats["filtered_by_placement"] += 1
        return [], stats

    me_name = str(d.get("summoner_name") or "")
    portal = str(d.get("portal") or "")
    stats[f"portal_{portal or 'NONE'}"] += 1
    sample_weight = float(PLACEMENT_WEIGHTS.get(placement, 1.0)) * float(TIER_WEIGHTS.get(tier, 1.0))

    match_raw_map: dict[str, str] = {}
    out_samples: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    match_rng = random.Random(hash(Path(fp).stem) & 0xFFFFFFFF)
    aug_ids = tables.get("augment_ids") or []
    self_aug_pool = match_rng.sample(aug_ids, min(3, len(aug_ids))) if aug_ids else []
    opp_aug_pool = [
        (match_rng.sample(aug_ids, min(3, len(aug_ids))) if aug_ids else []) for _ in range(7)
    ]

    prev_board: Optional[dict[int, dict[str, Any]]] = None
    prev_bench: Optional[dict[int, dict[str, Any]]] = None
    prev_level: Optional[int] = None
    prev_xp_cur: int = 0
    prev_hp: int = 100
    streak: int = 0

    def _record_step(
        sr_str: str,
        stage: int,
        round_num: int,
        gold: int,
        level: int,
        xp_cur: int,
        hp: int,
        shop_slots: list[dict[str, Any]],
        board: dict[int, dict[str, Any]],
        bench: dict[int, dict[str, Any]],
        items: list[dict[str, Any]],
        opponents: list[dict[str, Any]],
        act: tuple[int, int, int],
        prep_sec: float,
    ) -> bool:
        n_augs = _stage_augment_count(stage, round_num)
        vj = _build_public_view_json(
            stage_round=sr_str,
            stage=stage,
            round_num=round_num,
            gold=gold,
            level=level,
            xp_cur=xp_cur,
            hp=hp,
            streak=streak,
            shop_slots=shop_slots,
            board=board,
            bench=bench,
            items=items,
            opponents=opponents,
            augments=self_aug_pool[:n_augs],
            tables=tables,
            prep_remaining_sec=30.0,
        )
        obs_list, mask_bytes = env.encode_public_view_json(vj)
        mask_u8 = (
            np.frombuffer(mask_bytes, dtype=np.uint8)
            if isinstance(mask_bytes, (bytes, bytearray, memoryview))
            else np.asarray(mask_bytes, dtype=np.uint8)
        )
        if not _is_action_legal(mask_u8, act):
            stats["illegal_rejected"] += 1
            return False
        obs_arr = np.asarray(obs_list, dtype=np.float16).reshape(NUM_TOKENS, TOKEN_DIM)
        mask_arr = np.packbits(mask_u8)
        out_samples.append((obs_arr, mask_arr, act, sample_weight, stage, placement))
        stats[f"act_{act[0]}"] += 1
        stats[f"stage_{stage}"] += 1
        return True

    for s in sd:
        if not isinstance(s, dict):
            continue
        mi = s.get("match_info") or {}
        rt = mi.get("round_type") or {}
        sr = rt.get("stage")
        if not sr or "-" not in str(sr):
            continue
        sr_str = str(sr)
        try:
            stage_s, round_s = sr_str.split("-", 1)
            stage, round_num = int(stage_s), int(round_s)
        except ValueError:
            continue

        me = s.get("me") or {}
        xp_info = me.get("xp") or {}
        try:
            lvl_end = max(1, min(10, int(xp_info.get("level") or (prev_level or 3))))
        except (TypeError, ValueError):
            lvl_end = prev_level or 3
        try:
            xp_cur_end = max(0, int(xp_info.get("current_xp") or 0))
        except (TypeError, ValueError):
            xp_cur_end = 0
        try:
            gold_end = max(0, min(120, int(me.get("gold") if me.get("gold") not in (None, "") else 0)))
        except (TypeError, ValueError):
            gold_end = 0
        try:
            hp_now = max(1, min(100, int(me.get("health") if me.get("health") not in (None, "") else prev_hp)))
        except (TypeError, ValueError):
            hp_now = prev_hp

        board_end, bench_end = _parse_board_and_bench(s, stage, match_raw_map, tables)

        if hp_now < prev_hp:
            streak = streak - 1 if streak <= 0 else -1
        elif prev_board is not None and rt.get("type") == "PVP":
            streak = streak + 1 if streak >= 0 else 1

        # Only emit transitions on Stage >= 2 PVP rounds where we have a valid previous state & shops
        raw_shops = s.get("shops") or []
        if (
            stage >= 2
            and rt.get("type") == "PVP"
            and prev_board is not None
            and prev_bench is not None
            and prev_level is not None
            and isinstance(raw_shops, list)
            and len(raw_shops) >= 1
        ):
            # Parse all shops in this round cleanly into S19
            parsed_shops: list[tuple[list[dict[str, Any]], list[int]]] = []
            used_dummy: set[str] = {u["champion_id"] for u in prev_board.values()}
            for sh in raw_shops[: max_rerolls_per_round + 1]:
                sp = (sh.get("shop_pieces") or {}) if isinstance(sh, dict) else {}
                if not isinstance(sp, dict):
                    continue
                slots_view: list[dict[str, Any]] = []
                bought_idxs: list[int] = []
                valid_cnt = 0
                for idx in range(5):
                    entry = sp.get(f"slot_{idx + 1}")
                    if isinstance(entry, dict) and entry.get("name"):
                        cid = _resolve_match_champ(
                            entry.get("name"), 2, stage, match_raw_map, used_dummy, tables
                        )
                        if cid is not None:
                            cost = champ_cost.get(cid, 1)
                            slots_view.append(
                                {"slot": idx, "champion_id": cid, "cost": cost, "purchased": False}
                            )
                            valid_cnt += 1
                            if entry.get("bought"):
                                bought_idxs.append(idx)
                            continue
                    slots_view.append({"slot": idx, "champion_id": None, "cost": 0, "purchased": True})
                if valid_cnt >= 3:
                    parsed_shops.append((slots_view, bought_idxs))

            if parsed_shops:
                # 1. Exact BuyXp clicks beyond passive +2 XP
                tot_prev = cum_xp_tbl.get(prev_level, 0) + prev_xp_cur
                tot_end = cum_xp_tbl.get(lvl_end, 0) + xp_cur_end
                xp_delta_bought = max(0, tot_end - (tot_prev + 2))
                n_buy_xp = min(15, xp_delta_bought // 4) if prev_level < 10 else 0

                # 2. Exact Sells via round-to-round owned copy multiset diff
                owned_prev: Counter = Counter()
                for u in prev_board.values():
                    owned_prev[u["champion_id"]] += _star_copies(u["star"])
                for u in prev_bench.values():
                    owned_prev[u["champion_id"]] += _star_copies(u["star"])
                bought_multiset: Counter = Counter()
                buy_gold_total = 0
                for slots_view, b_idxs in parsed_shops:
                    for b_i in b_idxs:
                        cid_b = slots_view[b_i]["champion_id"]
                        if cid_b:
                            bought_multiset[cid_b] += 1
                            buy_gold_total += int(slots_view[b_i]["cost"])
                owned_end: Counter = Counter()
                for u in board_end.values():
                    owned_end[u["champion_id"]] += _star_copies(u["star"])
                for u in bench_end.values():
                    owned_end[u["champion_id"]] += _star_copies(u["star"])

                # Build ordered sell plan from prev_bench (prefer) then prev_board
                sell_plan: list[tuple[int, str, int, int]] = []  # (unified_slot, cid, star, sell_val)
                board_kept_cnt = len(prev_board)
                for cid, prev_cnt in owned_prev.items():
                    excess = prev_cnt + bought_multiset.get(cid, 0) - owned_end.get(cid, 0)
                    if excess <= 0:
                        continue
                    # Candidate units of this cid: bench first (low star, few items), then board
                    cands: list[tuple[int, int, int, int, int]] = []
                    for bsl, u in prev_bench.items():
                        if u["champion_id"] == cid:
                            cands.append((0, u["star"], len(u["items"]), BLUE_BOARD_SLOTS + bsl, u["star"]))
                    for sl, u in prev_board.items():
                        if u["champion_id"] == cid:
                            cands.append((1, u["star"], len(u["items"]), sl, u["star"]))
                    cands.sort()
                    for is_bd, _st_k, _it_k, u_slot, star_u in cands:
                        cp = _star_copies(star_u)
                        if cp > excess:
                            continue
                        if is_bd and board_kept_cnt <= 1:
                            continue
                        if is_bd:
                            board_kept_cnt -= 1
                        sval = _champ_sell_value(champ_cost.get(cid, 1), star_u)
                        sell_plan.append((u_slot, cid, star_u, sval))
                        excess -= cp
                        if excess <= 0:
                            break

                n_rerolls = max(0, len(parsed_shops) - 1)
                sell_gold_total = sum(x[3] for x in sell_plan)
                spend_gold_total = 4 * n_buy_xp + 2 * n_rerolls + buy_gold_total
                gold_sim = max(0, min(100, gold_end + spend_gold_total - sell_gold_total))

                # Working copy of state as we replay round actions
                cur_board = {k: {"champion_id": v["champion_id"], "star": v["star"], "items": list(v["items"])} for k, v in prev_board.items()}
                cur_bench = {k: {"champion_id": v["champion_id"], "star": v["star"], "items": list(v["items"])} for k, v in prev_bench.items()}
                cur_level = prev_level
                cur_xp = prev_xp_cur + 2
                while cur_level < 10 and cur_xp >= xp_to_next_tbl.get(cur_level, 999):
                    cur_xp -= xp_to_next_tbl[cur_level]
                    cur_level += 1
                if cur_level >= 10:
                    cur_xp = 0

                items_view = _parse_self_items(s, me_name, tables)
                opps_view = _parse_opponents_view(
                    s, me_name, sr_str, stage, round_num, tables, match_rng, opp_aug_pool
                )
                pending_sells = list(sell_plan)
                # Separate bench sells (often executed early for interest/space) from board sells (transition)
                early_sells = [x for x in pending_sells if x[0] >= BLUE_BOARD_SLOTS]
                late_sells = [x for x in pending_sells if x[0] < BLUE_BOARD_SLOTS]

                def _exec_sell(item_sell: tuple[int, str, int, int], shop_now: list[dict[str, Any]], prep_t: float) -> None:
                    nonlocal gold_sim
                    u_slot, _cid_s, _st_s, sval_s = item_sell
                    is_present = (u_slot in cur_board) if u_slot < BLUE_BOARD_SLOTS else ((u_slot - BLUE_BOARD_SLOTS) in cur_bench)
                    if not is_present:
                        return
                    if _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        shop_now, cur_board, cur_bench, items_view, opps_view,
                        (ACTION_SELL_SLOT, u_slot, 0), prep_t,
                    ):
                        if u_slot < BLUE_BOARD_SLOTS:
                            cur_board.pop(u_slot, None)
                        else:
                            cur_bench.pop(u_slot - BLUE_BOARD_SLOTS, None)
                        gold_sim = min(120, gold_sim + sval_s)

                first_shop = [dict(x) for x in parsed_shops[0][0]]
                # A) Execute early bench sells (for interest / bench space / leveling gold)
                while early_sells and (len(cur_bench) >= 7 or gold_sim < 4 * n_buy_xp or stage >= 3):
                    _exec_sell(early_sells.pop(0), first_shop, 26.0)
                    if len(early_sells) == 0:
                        break

                # B) Execute BuyXp clicks (leveling BEFORE rolling, matching real TFT tempo)
                for xp_step in range(n_buy_xp):
                    if cur_level >= 10 or gold_sim < 4:
                        break
                    if _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        first_shop, cur_board, cur_bench, items_view, opps_view,
                        (ACTION_BUY_XP, 0, 0), max(14.0, 24.0 - xp_step * 0.8),
                    ):
                        gold_sim -= 4
                        cur_xp += 4
                        while cur_level < 10 and cur_xp >= xp_to_next_tbl.get(cur_level, 999):
                            cur_xp -= xp_to_next_tbl[cur_level]
                            cur_level += 1
                        if cur_level >= 10:
                            cur_xp = 0

                # C) Replay each shop: BuyShop for every `bought == True`, then RefreshShop
                last_shop_view = first_shop
                for s_idx, (slots_template, bought_idxs) in enumerate(parsed_shops):
                    shop_now = [dict(x) for x in slots_template]
                    last_shop_view = shop_now
                    prep_t = max(4.0, 22.0 - s_idx * 1.2)
                    for b_slot in bought_idxs:
                        cid_b = shop_now[b_slot]["champion_id"]
                        cost_b = int(shop_now[b_slot]["cost"])
                        if not cid_b:
                            continue
                        # If bench full or low gold, consume pending sells first
                        while (len(cur_bench) >= BENCH_SLOTS or gold_sim < cost_b) and early_sells:
                            _exec_sell(early_sells.pop(0), shop_now, prep_t)
                        while (len(cur_bench) >= BENCH_SLOTS or gold_sim < cost_b) and late_sells:
                            _exec_sell(late_sells.pop(0), shop_now, prep_t)
                        if gold_sim < cost_b:
                            continue
                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            shop_now, cur_board, cur_bench, items_view, opps_view,
                            (ACTION_BUY_SHOP, b_slot, 0), prep_t,
                        ):
                            gold_sim -= cost_b
                            shop_now[b_slot]["purchased"] = True
                            free_bs = next((bs for bs in range(BENCH_SLOTS) if bs not in cur_bench), None)
                            if free_bs is not None:
                                cur_bench[free_bs] = {"champion_id": cid_b, "star": 1, "items": []}
                                _auto_combine(cur_board, cur_bench, cid_b)
                            else:
                                # Auto-combine on full bench when 2x 1* already owned
                                _auto_combine(cur_board, cur_bench, cid_b)

                    # Reroll to next shop
                    if s_idx + 1 < len(parsed_shops):
                        while gold_sim < 2 and (early_sells or late_sells):
                            _exec_sell((early_sells or late_sells).pop(0), shop_now, prep_t)
                        if gold_sim >= 2:
                            if _record_step(
                                sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                shop_now, cur_board, cur_bench, items_view, opps_view,
                                (ACTION_REFRESH_SHOP, 0, 0), max(3.0, prep_t - 0.5),
                            ):
                                gold_sim -= 2

                # D) Execute remaining transition sells (selling replaced holders after rolling)
                for rem_sell in early_sells + late_sells:
                    _exec_sell(rem_sell, last_shop_view, 5.0)

                # E) Emit EndPrepPhase on the authentic end-of-round state (teaches clean turn ending!)
                if include_end_prep and board_end:
                    _record_step(
                        sr_str, stage, round_num, gold_end, lvl_end, xp_cur_end, hp_now,
                        last_shop_view, board_end, bench_end, items_view, opps_view,
                        (ACTION_END_PREP, 0, 0), 3.0,
                    )

        # Advance round state
        if board_end:
            prev_board = board_end
            prev_bench = bench_end
        prev_level = lvl_end
        prev_xp_cur = xp_cur_end
        prev_hp = hp_now

    if out_samples:
        stats["matches_reconstructed"] += 1
    return out_samples, stats


def _reconstruct_chunk(
    args: tuple[list[tuple[str, str]], int, int, bool, int],
) -> tuple[list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]], Counter]:
    entries, max_placement, max_samples_chunk, include_end_prep, seed = args
    rng = random.Random(seed)
    order = list(entries)
    rng.shuffle(order)

    collected: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    agg_stats: Counter = Counter()

    for fp, tier in order:
        if len(collected) >= max_samples_chunk:
            break
        samples, st = _reconstruct_match_transitions(
            fp,
            tier,
            max_placement=max_placement,
            include_end_prep=include_end_prep,
        )
        agg_stats.update(st)
        if samples:
            collected.extend(samples)

    if len(collected) > max_samples_chunk:
        collected = collected[:max_samples_chunk]
    return collected, agg_stats


def build_human_macro_dataset(
    raw_dir: str | Path,
    pack_dir: str | Path,
    out_dir: str | Path,
    *,
    state_dir: Optional[str | Path] = None,
    peer_pool_path: Optional[str | Path] = None,
    include_emerald_from_dplus_players: bool = True,
    val_fraction: float = 0.05,
    max_placement: int = 4,
    target_samples: int = 180_000,
    num_workers: int = 12,
    seed: int = 20269,
    max_files: Optional[int] = None,
) -> dict[str, Any]:
    """Reconstructs and saves a compact `.npz` dataset of Top-4 Diamond+ buy/sell/reroll/xp/endprep steps."""
    t0 = time.perf_counter()
    raw_path = Path(raw_dir)
    pack_path = Path(pack_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    peer_pool_str = str(peer_pool_path) if peer_pool_path is not None else ""

    eligible, dstats = discover_eligible_replay_files(
        raw_path,
        state_dir=state_dir,
        include_emerald_from_dplus_players=include_emerald_from_dplus_players,
        num_workers=num_workers,
        max_files=max_files,
    )

    # STRICT train-split-only filtering (exact same player split key as human_peer_pool.py!)
    train_entries: list[tuple[str, str]] = [
        (fp, tier)
        for fp, tier, split_key in eligible
        if not is_val_split_key(split_key, val_fraction)
    ]

    # Prioritize higher tiers first while keeping full diversity
    rng = random.Random(seed)
    rng.shuffle(train_entries)
    train_entries.sort(key=lambda x: -TIER_WEIGHTS.get(x[1], 1.0))
    # Interleave so every worker sees the same tier mixture
    workers = max(1, min(int(num_workers), os.cpu_count() or 1, max(1, len(train_entries))))
    chunks = [train_entries[i::workers] for i in range(workers)]
    per_worker_cap = max(256, int(target_samples // workers) + 256)

    all_samples: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    agg_stats: Counter = Counter()

    if not train_entries:
        results = []
    elif workers == 1:
        _init_worker(str(pack_path), peer_pool_str)
        results = [_reconstruct_chunk((chunks[0], int(max_placement), per_worker_cap, True, seed))]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(pack_path), peer_pool_str),
        ) as ex:
            results = list(
                ex.map(
                    _reconstruct_chunk,
                    [
                        (chunks[i], int(max_placement), per_worker_cap, True, seed + i * 97)
                        for i in range(workers)
                    ],
                )
            )

    for sub_samples, st_c in results:
        all_samples.extend(sub_samples)
        agg_stats.update(st_c)

    rng.shuffle(all_samples)
    if len(all_samples) > int(target_samples):
        all_samples = all_samples[: int(target_samples)]

    n = len(all_samples)
    obs_fp16 = np.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=np.float16)
    mask_packed = np.empty((n, ACTION_MASK_LEN // 8), dtype=np.uint8)
    actions = np.empty((n, 3), dtype=np.uint8)
    weights = np.empty((n,), dtype=np.float32)
    stages = np.empty((n,), dtype=np.uint8)
    placements = np.empty((n,), dtype=np.uint8)

    act_counts: Counter = Counter()
    stage_counts: Counter = Counter()
    place_counts: Counter = Counter()
    for i, (ob, mp, act, w, stg, pl) in enumerate(all_samples):
        obs_fp16[i] = ob
        mask_packed[i] = mp
        actions[i] = act
        weights[i] = w
        stages[i] = stg
        placements[i] = pl
        act_counts[act[0]] += 1
        stage_counts[stg] += 1
        place_counts[pl] += 1

    npz_path = out_path / "human_macro_top4_train.npz"
    summary_path = out_path / "human_macro_top4_summary.json"
    np.savez(
        npz_path,
        obs_fp16=obs_fp16,
        mask_packed=mask_packed,
        actions=actions,
        weights=weights,
        stages=stages,
        placements=placements,
    )

    act_names = {
        ACTION_BUY_SHOP: "BuyShop",
        ACTION_REFRESH_SHOP: "RefreshShop",
        ACTION_BUY_XP: "BuyXp",
        ACTION_SELL_SLOT: "SellSlot",
        ACTION_END_PREP: "EndPrepPhase",
    }
    summary = {
        "schema_version": 1,
        "npz_path": str(npz_path),
        "npz_bytes": npz_path.stat().st_size,
        "train_eligible_pool_size": len(train_entries),
        "matches_reconstructed": int(agg_stats["matches_reconstructed"]),
        "total_samples": n,
        "max_placement": int(max_placement),
        "illegal_rejected": int(agg_stats["illegal_rejected"]),
        "action_counts": {act_names.get(k, str(k)): int(v) for k, v in sorted(act_counts.items())},
        "action_fractions": {
            act_names.get(k, str(k)): round(v / max(1, n), 4) for k, v in sorted(act_counts.items())
        },
        "stage_counts": {str(k): int(v) for k, v in sorted(stage_counts.items())},
        "placement_counts": {str(k): int(v) for k, v in sorted(place_counts.items())},
        "discovery_stats": dstats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Milestone M1 (v5): 380,000-Step Full 8-Action (+ Post-PvE Orb) Top-4 Corpus
# ---------------------------------------------------------------------------


def _active_vertical_4plus_traits(
    board: Mapping[int, Mapping[str, Any]],
    tables: Mapping[str, Any],
) -> set[str]:
    """Returns non-Unique traits on `board` currently activating a `>= 4` (`4/6/8`) breakpoint."""
    units = list(board.values())
    tcounts = _compute_active_traits(units, tables)
    tbps = tables["trait_breakpoints"]
    out: set[str] = set()
    for tid, cnt in tcounts.items():
        if tid.endswith("Trait"):
            continue
        bps = tbps.get(tid) or ()
        if cnt >= 4 and any(bp >= 4 and cnt >= bp for bp in bps):
            out.add(tid)
    return out


def _extract_recorded_augment(
    s: Mapping[str, Any],
    owned_augs: Sequence[str],
    tables: Mapping[str, Any],
) -> Optional[str]:
    norm_map = tables["aug_norm_map"]
    owned_set = set(owned_augs)
    for key in ("augments", "overwolf_augments"):
        raw = s.get(key)
        cands: list[str] = []
        if isinstance(raw, list):
            for x in raw:
                if isinstance(x, str):
                    cands.append(x)
                elif isinstance(x, dict):
                    for k2 in ("name", "id", "augment", "apiName"):
                        if x.get(k2):
                            cands.append(str(x[k2]))
        elif isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, str):
                    cands.append(v)
                elif isinstance(v, dict) and v.get("name"):
                    cands.append(str(v["name"]))
        for raw_s in cands:
            clean = raw_s.strip().lower().replace("_", "").replace(" ", "").replace("'", "")
            for cand_k in (clean, clean.replace("tft19augment", ""), clean.replace("tftaugment", "")):
                aid = norm_map.get(cand_k)
                if aid and aid not in owned_set:
                    return aid
    return None


def _score_augment_for_match(
    aid: str,
    stage: int,
    hp_now: int,
    cur_traits: Mapping[str, int],
    final_main_traits: set[str],
    is_reroll_3star: bool,
    tables: Mapping[str, Any],
) -> float:
    prof = tables["aug_profiles"].get(aid)
    if not prof:
        return 0.0
    if prof["is_recomb"] and stage >= 3:
        return -10.0
    score = 0.0
    for tr in prof["assoc_traits"]:
        if tr in final_main_traits:
            score += 4.2
        elif cur_traits.get(tr, 0) >= 2:
            score += 1.8
        else:
            score -= 1.2
    if stage == 2:
        score += 1.15 * prof["econ_val"] + 1.10 * prof["item_val"] + 0.95 * prof["combat_val"]
        if is_reroll_3star:
            score += 0.35 * prof["econ_val"]
    elif stage == 3:
        combat_w = 1.45 if hp_now < 70 else 1.15
        econ_w = 0.45 if hp_now < 65 else 0.85
        score += econ_w * prof["econ_val"] + 1.25 * prof["item_val"] + combat_w * prof["combat_val"]
    else:
        combat_w = 1.80 if hp_now < 60 else 1.45
        score += 0.20 * prof["econ_val"] + 1.35 * prof["item_val"] + combat_w * prof["combat_val"]
    return score


def _valid_rows_for_champ(cid: str, tables: Mapping[str, Any]) -> tuple[int, ...]:
    rng_hex = int(tables["champ_range"].get(cid, 1))
    if rng_hex <= 1:
        return (0, 1)
    if rng_hex == 2:
        return (1, 0, 2)
    return (3, 2)


def _preferred_row_for_champ(cid: str, tables: Mapping[str, Any]) -> int:
    return _valid_rows_for_champ(cid, tables)[0]


def _score_item_for_unit(
    cid: str,
    iid: str,
    existing_items: Sequence[str],
    active_traits: Mapping[str, int],
    final_main_traits: set[str],
    tables: Mapping[str, Any],
) -> float:
    if len(existing_items) >= 3:
        return -12.0
    item_phys = tables["item_phys_class"]
    ic = item_phys.get(iid, "hybrid_carry")
    if ic in ("component", "consumable"):
        return -12.0
    if ic == "thiefs_gloves":
        return 5.5 if len(existing_items) == 0 else -12.0
    if any(item_phys.get(x) == "thiefs_gloves" for x in existing_items):
        return -12.0
    if ic == "team_size":
        return 3.0 if len(existing_items) == 0 else -4.0

    # Block duplicate unique items & wasteful duplicate utility/crit/mana stacking
    if iid in tables.get("unique_items", set()) and iid in existing_items:
        return -12.0
    n_low = iid.lower()
    ex_low = [x.lower() for x in existing_items]
    for grp in (
        ("lastwhisper", "evenshroud"),
        ("voidstaff", "statikkshiv", "ionicspark"),
        ("morellonomicon", "redbuff", "sunfirecape"),
        ("bluebuff", "spearofshojin"),
        ("infinityedge",),
        ("jeweledgauntlet",),
        ("protectorsvow",),
        ("edgenight", "edgeofnight"),
        ("quicksilver",),
    ):
        if any(g in n_low for g in grp) and any(any(g in e for g in grp) for e in ex_low):
            return -12.0

    if ic == "emblem":
        gt = tables["item_grants_trait"].get(iid)
        if not gt:
            return -6.0
        if gt in tables["champ_innate_traits"].get(cid, ()) or iid in existing_items:
            return -12.0
        if gt in final_main_traits or active_traits.get(gt, 0) >= 2:
            return 13.5
        if active_traits.get(gt, 0) >= 1:
            return 7.0
        return -6.0

    arch = tables["champ_build_arch"].get(cid, "tank")
    emp_share = float((tables["champ_emp_item_share"].get(cid) or {}).get(iid, 0.0))

    # Strict cross-archetype vetoes
    if arch == "tank":
        if ic in ("pure_ad", "pure_ap"):
            return -12.0
        if ic == "hybrid_carry":
            return 4.8 if "adaptivehelm" in n_low else -10.0
        prior = 7.5 if ic == "pure_tank" else (6.5 if ic == "ap_tank_flex" else 4.2)
    elif arch == "ad_carry":
        if ic in ("pure_tank", "ap_tank_flex", "pure_ap"):
            return -12.0
        if ic == "bruiser" and not any(k in n_low for k in ("quicksilver", "edgeofnight", "bloodthirster", "silvermere", "deathsdefiance")):
            return -8.0
        if ic == "hybrid_carry" and "adaptivehelm" in n_low and emp_share < 0.03:
            return -6.0
        prior = 7.2 if ic == "pure_ad" else (5.8 if ic == "hybrid_carry" else 3.2)
    elif arch == "ap_carry":
        if ic in ("pure_tank", "ap_tank_flex", "pure_ad"):
            return -12.0
        if ic == "bruiser":
            return -10.0
        if ic == "hybrid_carry" and "guinsoo" in n_low and emp_share < 0.04:
            return -3.0
        prior = 7.2 if ic == "pure_ap" else 5.8
    elif arch == "ad_fighter":
        if ic == "pure_tank":
            return -8.0
        if ic == "pure_ap" and emp_share < 0.08:
            return -10.0
        prior = 7.2 if ic == "bruiser" else (6.2 if ic == "pure_ad" else (4.8 if ic == "hybrid_carry" else 2.0))
    else:  # ap_fighter
        if ic in ("pure_ad", "pure_tank"):
            return -9.0
        prior = 6.8 if ic == "pure_ap" else (5.8 if ic in ("hybrid_carry", "ap_tank_flex", "bruiser") else 2.5)

    return prior + 24.0 * emp_share


def _carrier_stack_bonus(
    u: Mapping[str, Any],
    final_comp_champs: set[str],
    champ_cost: Mapping[str, int],
) -> float:
    cid = str(u["champion_id"])
    st = int(u["star"])
    co = int(champ_cost.get(cid, 1))
    in_fin = 2.5 if cid in final_comp_champs else 0.0
    star_b = 4.2 if st >= 3 else (2.4 if st == 2 else 0.0)
    cost_b = 0.85 * float(co) * (1.5 if st >= 2 else 0.85)
    stack_b = 2.2 * float(len(u["items"]))
    return in_fin + star_b + cost_b + stack_b


def _canonicalize_board_positions(
    raw_bd: Mapping[int, Mapping[str, Any]],
    tables: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    """Canonicalizes board unit rows strictly into valid frontline/backline bands while preserving human columns."""
    if not raw_bd:
        return {}
    out: dict[int, dict[str, Any]] = {}
    deferred: list[tuple[int, dict[str, Any]]] = []
    for sl, u in sorted(raw_bd.items()):
        cid = str(u["champion_id"])
        u_copy = {"champion_id": cid, "star": int(u["star"]), "items": list(u["items"])}
        r, c = divmod(int(sl), 7)
        valid_rows = _valid_rows_for_champ(cid, tables)
        rng = int(tables["champ_range"].get(cid, 1))
        # Ranged carries (rng >= 3) prefer true back row 3 when row 3 same-col is free
        if rng >= 3 and r == 2 and (3 * 7 + c) not in raw_bd and (3 * 7 + c) not in out:
            out[3 * 7 + c] = u_copy
        elif r in valid_rows and sl not in out:
            out[int(sl)] = u_copy
        else:
            deferred.append((c, u_copy))

    for orig_c, u_copy in deferred:
        valid_rows = _valid_rows_for_champ(u_copy["champion_id"], tables)
        col_order = sorted(range(7), key=lambda cc: (abs(cc - orig_c), abs(cc - 3)))
        placed = False
        for r_try in valid_rows + tuple(r for r in (0, 1, 3, 2) if r not in valid_rows):
            for c_try in col_order:
                cand = r_try * 7 + c_try
                if cand not in out:
                    out[cand] = u_copy
                    placed = True
                    break
            if placed:
                break
    return out


def _repack_sim_items(item_ids_list: Sequence[str], tables: Mapping[str, Any]) -> list[dict[str, Any]]:
    cat_map = tables["item_category"]
    out: list[dict[str, Any]] = []
    for idx, iid in enumerate(item_ids_list[:ITEM_SLOTS]):
        out.append(
            {
                "slot": idx,
                "item_id": iid,
                "is_consumable": cat_map.get(iid) == "Consumable",
            }
        )
    return out


def _repack_sparse_items_map(items_map: Mapping[int, str], tables: Mapping[str, Any]) -> list[dict[str, Any]]:
    cat_map = tables["item_category"]
    return [
        {
            "slot": int(sl),
            "item_id": iid,
            "is_consumable": cat_map.get(iid) == "Consumable",
        }
        for sl, iid in sorted(items_map.items())
        if 0 <= int(sl) < ITEM_SLOTS
    ]


def _repack_sparse_orbs_map(orbs_map: Mapping[int, str]) -> list[dict[str, Any]]:
    return [
        {"orb_idx": int(oidx), "tier": tier_s, "x": 360 + 60 * int(oidx), "y": 520}
        for oidx, tier_s in sorted(orbs_map.items())
        if 0 <= int(oidx) < ORB_SLOTS
    ]


def _insert_sparse_item(items_map: dict[int, str], iid: str, rng: random.Random, *, max_spread: int = 6) -> Optional[int]:
    if len(items_map) >= ITEM_SLOTS:
        return None
    cap = min(ITEM_SLOTS, max(max_spread, len(items_map) + 2))
    free_hi = [s for s in range(cap) if s not in items_map]
    if not free_hi:
        free_hi = [s for s in range(ITEM_SLOTS) if s not in items_map]
    if not free_hi:
        return None
    sl = rng.choice(free_hi)
    items_map[sl] = iid
    return sl


def _reconstruct_match_8actions_v5(
    fp: str,
    tier: str,
    real_placement: int,
    *,
    upgrade_replace_weight: float = 4.0,
    vertical_trait_weight: float = 2.5,
    craft_item_weight: float = 2.5,
    rolldown_refresh_weight: float = 2.5,
    max_rerolls_per_round: int = 18,
) -> tuple[
    str,
    list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]],
    Counter,
]:
    """Reconstructs full 8-action (+ post-PvE CollectLootOrb) legal transitions from 1 Top-4 replay."""
    stats: Counter = Counter()
    env = _WORKER_ENV
    tables = _WORKER_TABLES
    champ_cost = tables["champ_cost"]
    item_cat = tables["item_category"]
    item_recipe = tables["item_recipe"]
    xp_to_next_tbl = tables["xp_to_next"]
    cum_xp_tbl = tables["cum_xp"]

    try:
        with open(fp, "r", encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        stats["parse_errors"] += 1
        return "invalid", [], stats

    sd = d.get("stage_data")
    if isinstance(sd, str):
        try:
            sd = json.loads(sd)
        except Exception:
            stats["stage_data_errors"] += 1
            return "invalid", [], stats
    if not isinstance(sd, list) or len(sd) < 8:
        stats["too_short"] += 1
        return "invalid", [], stats

    placement = int(real_placement) if 1 <= int(real_placement) <= 4 else (_extract_final_placement(d, sd) or 9)
    if not (1 <= placement <= 4):
        stats["filtered_by_placement"] += 1
        return "invalid", [], stats

    me_name = str(d.get("summoner_name") or "")
    match_raw_map: dict[str, str] = {}

    # Pre-scan all stages with strict row-band canonicalization
    parsed_rounds: list[dict[str, Any]] = []
    last_valid_board: dict[int, dict[str, Any]] = {}
    stage3_boards: list[dict[int, dict[str, Any]]] = []
    for s in sd:
        if not isinstance(s, dict):
            continue
        mi = s.get("match_info") or {}
        rt = mi.get("round_type") or {}
        sr = rt.get("stage")
        if not sr or "-" not in str(sr):
            continue
        sr_str = str(sr)
        try:
            st_s, rn_s = sr_str.split("-", 1)
            stg_i, rnd_i = int(st_s), int(rn_s)
        except ValueError:
            continue
        bd_raw, bn_e = _parse_board_and_bench(s, stg_i, match_raw_map, tables)
        bd_e = _canonicalize_board_positions(bd_raw, tables)
        if bd_e:
            last_valid_board = bd_e
            if stg_i == 3 and str(rt.get("type") or "") == "PVP":
                stage3_boards.append(bd_e)
        parsed_rounds.append(
            {
                "raw": s,
                "sr": sr_str,
                "stage": stg_i,
                "round_num": rnd_i,
                "rtype": str(rt.get("type") or ""),
                "board_end": bd_e,
                "bench_end": bn_e,
            }
        )

    first_valid_board: dict[int, dict[str, Any]] = {}
    for pr_chk in parsed_rounds:
        if pr_chk["board_end"]:
            first_valid_board = pr_chk["board_end"]
            break

    if len(last_valid_board) < 5 or not first_valid_board:
        stats["empty_final_board"] += 1
        return "invalid", [], stats

    has_any_2star = any(int(u["star"]) >= 2 for u in last_valid_board.values())
    if not has_any_2star:
        stats["no_2star_final"] += 1
        return "invalid", [], stats

    # True reroll comp requires an itemized (>= 1 non-component item) 1/2/3-cost 3* unit!
    has_low_cost_3star = any(
        int(u["star"]) >= 3
        and int(champ_cost.get(u["champion_id"], 1)) <= 3
        and any(item_cat.get(it_x) != "Component" for it_x in u["items"])
        for u in last_valid_board.values()
    )

    final_comp_champs: set[str] = {u["champion_id"] for u in last_valid_board.values()}
    final_traits_all = _compute_active_traits(list(last_valid_board.values()), tables)
    final_main_traits: set[str] = {
        tid
        for tid, cnt in final_traits_all.items()
        if (not tid.endswith("Trait"))
        and (
            cnt >= 2
            and any(cnt >= bp for bp in (tables["trait_breakpoints"].get(tid) or ()))
        )
    }

    # Causal coherence guard: filter out acausal 180-degree blind Stage 4 pivots where Stage 3 board
    # shared ZERO non-Unique traits and ZERO champions with the final comp!
    if stage3_boards and final_main_traits:
        s3_last = stage3_boards[-1]
        s3_cids = {u["champion_id"] for u in s3_last.values()}
        s3_tr = {t for t, c in _compute_active_traits(list(s3_last.values()), tables).items() if c >= 2 and not t.endswith("Trait")}
        if not (s3_cids & final_comp_champs) and not (s3_tr & final_main_traits):
            stats["skipped_acausal_pivot"] += 1
            return "invalid", [], stats

    # Sanitize any hard-vetoed wrong-archetype slam items on board_end snapshots
    for pr_fix in parsed_rounds:
        bd_f = pr_fix["board_end"]
        if not bd_f:
            continue
        tr_f = _compute_active_traits(list(bd_f.values()), tables)
        displaced_its: list[str] = []
        for u_f in bd_f.values():
            kept_u: list[str] = []
            for iid_f in u_f["items"]:
                if item_cat.get(iid_f) == "Component":
                    kept_u.append(iid_f)
                elif _score_item_for_unit(u_f["champion_id"], iid_f, kept_u, tr_f, final_main_traits, tables) > -4.0:
                    kept_u.append(iid_f)
                else:
                    displaced_its.append(iid_f)
            u_f["items"] = kept_u
        for d_iid in displaced_its:
            best_host = None
            best_sc = 1.0
            for sl_h, u_h in bd_f.items():
                sc_h = _score_item_for_unit(u_h["champion_id"], d_iid, u_h["items"], tr_f, final_main_traits, tables)
                if sc_h > best_sc:
                    best_sc = sc_h
                    best_host = sl_h
            if best_host is not None:
                bd_f[best_host]["items"].append(d_iid)

    archetype = "reroll_3star" if has_low_cost_3star else "standard_45"
    stats[f"arch_{archetype}"] += 1

    base_weight = float(PLACEMENT_WEIGHTS.get(placement, 1.0)) * float(TIER_WEIGHTS.get(tier, 1.0))
    out_samples: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    match_rng = random.Random(hash(Path(fp).stem) & 0xFFFFFFFF)
    aug_ids = tables.get("augment_ids") or []
    opp_aug_pool = [
        (match_rng.sample(aug_ids, min(3, len(aug_ids))) if aug_ids else []) for _ in range(7)
    ]
    self_owned_augs: list[str] = []

    early_sorted_units = sorted(
        first_valid_board.items(),
        key=lambda kv: (int(champ_cost.get(kv[1]["champion_id"], 1)), kv[0]),
    )
    all_1cost_pool = [c for c, co in champ_cost.items() if co == 1 and not c.startswith("DA_Sona")]
    trait_1cost_pool = [
        c
        for c in all_1cost_pool
        if set(tables["champ_innate_traits"].get(c, ())) & final_main_traits
    ] or all_1cost_pool
    comp_pool = tables["component_items"] or ["DA_Component_BFSword", "DA_Component_RecurveBow"]

    round_step_idx = 0

    def _record_step(
        sr_str: str,
        stage: int,
        round_num: int,
        gold: int,
        level: int,
        xp_cur: int,
        hp: int,
        shop_slots: list[dict[str, Any]],
        board: dict[int, dict[str, Any]],
        bench: dict[int, dict[str, Any]],
        items: list[dict[str, Any]],
        opponents: list[dict[str, Any]],
        act: tuple[int, int, int],
        *,
        step_mult: float = 1.0,
        modal_choices: Optional[list[dict[str, Any]]] = None,
        loot_orbs: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        nonlocal round_step_idx
        if act[0] == ACTION_SELL_SLOT:
            if act[1] < BLUE_BOARD_SLOTS:
                stats["blocked_board_sell"] += 1
                return False
            if len(board) + len(bench) <= level:
                stats["blocked_undercap_sell"] += 1
                return False

        prep_sec = max(0.0, 30.0 - 0.45 * float(round_step_idx))
        vj = _build_public_view_json(
            stage_round=sr_str,
            stage=stage,
            round_num=round_num,
            gold=gold,
            level=level,
            xp_cur=xp_cur,
            hp=hp,
            streak=streak,
            shop_slots=shop_slots,
            board=board,
            bench=bench,
            items=items,
            opponents=opponents,
            augments=list(self_owned_augs[:3]),
            tables=tables,
            prep_remaining_sec=prep_sec,
            modal_choices=modal_choices,
            loot_orbs=loot_orbs,
        )
        obs_list, mask_bytes = env.encode_public_view_json(vj)
        mask_u8 = (
            np.frombuffer(mask_bytes, dtype=np.uint8)
            if isinstance(mask_bytes, (bytes, bytearray, memoryview))
            else np.asarray(mask_bytes, dtype=np.uint8)
        )
        if not _is_action_legal(mask_u8, act):
            stats["illegal_rejected"] += 1
            stats[f"illegal_act_{act[0]}"] += 1
            return False
        round_step_idx += 1
        obs_arr = np.asarray(obs_list, dtype=np.float16).reshape(NUM_TOKENS, TOKEN_DIM)
        mask_arr = np.packbits(mask_u8)
        w = float(base_weight * step_mult)
        out_samples.append((obs_arr, mask_arr, act, w, stage, placement))
        stats[f"act_{act[0]}"] += 1
        stats[f"stage_{stage}"] += 1
        if step_mult > 1.01:
            stats["keyframe_boosted_steps"] += 1
        return True

    streak: int = 0
    s1_opps = [
        {
            "seat_idx": 1 + k,
            "hp": 100,
            "alive": True,
            "level": 2,
            "gold_tier": 0,
            "augments": [],
            "active_traits": {},
            "units": [],
            "is_candidate_opponent": True,
        }
        for k in range(7)
    ]

    # Complete Stage 1 (1-2, 1-3, 1-4) opening sequence with sparse orbs, sparse inventory slots,
    # and realistic 1..4 bench pairs kept safely through EndPrepPhase at 0..2g (curing Stage 1 bench-sell loops!)
    if all_1cost_pool and match_rng.random() < 0.72:
        c_u0 = early_sorted_units[0][1]["champion_id"]
        if champ_cost.get(c_u0, 1) > 2:
            c_u0 = match_rng.choice(trait_1cost_pool)
        c_u1 = (
            early_sorted_units[1][1]["champion_id"]
            if len(early_sorted_units) >= 2 and champ_cost.get(early_sorted_units[1][1]["champion_id"], 1) <= 2
            else match_rng.choice(trait_1cost_pool)
        )
        c_u2 = (
            early_sorted_units[2][1]["champion_id"]
            if len(early_sorted_units) >= 3 and champ_cost.get(early_sorted_units[2][1]["champion_id"], 1) <= 2
            else match_rng.choice(trait_1cost_pool)
        )
        s1_board: dict[int, dict[str, Any]] = {}
        s1_bench: dict[int, dict[str, Any]] = {0: {"champion_id": c_u0, "star": 1, "items": []}}
        s1_items_map: dict[int, str] = {}
        _insert_sparse_item(s1_items_map, match_rng.choice(comp_pool), match_rng, max_spread=4)

        def _make_s1_shop(targets: Sequence[str]) -> tuple[list[dict[str, Any]], list[int]]:
            t_slots = match_rng.sample(range(5), min(len(targets), 5))
            t_map = {t_slots[k]: targets[k] for k in range(len(t_slots))}
            sh_out = []
            for idx_s in range(5):
                cid_s = t_map.get(idx_s) or match_rng.choice(all_1cost_pool)
                sh_out.append(
                    {"slot": idx_s, "champion_id": cid_s, "cost": int(champ_cost.get(cid_s, 1)), "purchased": False}
                )
            return sh_out, t_slots

        def _pick_zone_empty_slot(cid_z: str, bd_z: Mapping[int, Any]) -> int:
            vrows = _valid_rows_for_champ(cid_z, tables)
            for r_z in vrows + tuple(r for r in (0, 1, 3, 2) if r not in vrows):
                for c_z in (3, 2, 4, 1, 5, 0, 6):
                    if (r_z * 7 + c_z) not in bd_z:
                        return r_z * 7 + c_z
            return 0

        # Round 1-2: lvl=2, gold=3 -> deploy bn[0], buy 1-cost + deploy, optionally buy 1 bench pair, EndPrep at 0..1g
        round_step_idx = 0
        g12 = 3
        sh12, t12 = _make_s1_shop([c_u1, c_u0])
        dst0 = _pick_zone_empty_slot(c_u0, s1_board)
        if _record_step(
            "1-2", 1, 2, g12, 2, 0, 100, sh12, s1_board, s1_bench,
            _repack_sparse_items_map(s1_items_map, tables), s1_opps,
            (ACTION_MOVE_OR_SWAP, BLUE_BOARD_SLOTS + 0, dst0), step_mult=2.0,
        ):
            s1_board[dst0] = s1_bench.pop(0)
        for sl_b12 in t12:
            c_cost = int(sh12[sl_b12]["cost"])
            if g12 >= c_cost and len(s1_bench) < BENCH_SLOTS and _record_step(
                "1-2", 1, 2, g12, 2, 0, 100, sh12, s1_board, s1_bench,
                _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                (ACTION_BUY_SHOP, sl_b12, 0),
            ):
                g12 -= c_cost
                cid12 = sh12[sl_b12]["champion_id"]
                sh12[sl_b12]["purchased"] = True
                free_b12 = next(b for b in range(BENCH_SLOTS) if b not in s1_bench)
                s1_bench[free_b12] = {"champion_id": cid12, "star": 1, "items": []}
                _auto_combine(s1_board, s1_bench, cid12)
                if len(s1_board) < 2 and free_b12 in s1_bench:
                    dst1 = _pick_zone_empty_slot(cid12, s1_board)
                    if _record_step(
                        "1-2", 1, 2, g12, 2, 0, 100, sh12, s1_board, s1_bench,
                        _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                        (ACTION_MOVE_OR_SWAP, BLUE_BOARD_SLOTS + free_b12, dst1), step_mult=2.0,
                    ):
                        s1_board[dst1] = s1_bench.pop(free_b12)
        _record_step(
            "1-2", 1, 2, g12, 2, 0, 100, sh12, s1_board, s1_bench,
            _repack_sparse_items_map(s1_items_map, tables), s1_opps,
            (ACTION_END_PREP, 0, 0), step_mult=2.2,
        )

        # Round 1-3: lvl=3, gold=3..4, sparse orbs -> CollectOrb, Buy & Deploy 3rd unit, buy bench pair, EndPrep at 0..2g
        round_step_idx = 0
        g13 = 4
        sh13, t13 = _make_s1_shop([c_u2, c_u1])
        orbs13 = {oidx: "blue" for oidx in match_rng.sample(range(3), k=match_rng.choice((1, 2)))}
        for oidx in list(sorted(orbs13.keys())):
            if _record_step(
                "1-3", 1, 3, g13, 3, 0, 100, sh13, s1_board, s1_bench,
                _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                (ACTION_COLLECT_ORB, oidx, 0),
                loot_orbs=_repack_sparse_orbs_map(orbs13),
            ):
                orbs13.pop(oidx, None)
        _insert_sparse_item(s1_items_map, match_rng.choice(comp_pool), match_rng, max_spread=5)
        for sl_b13 in t13:
            c_cost = int(sh13[sl_b13]["cost"])
            if g13 >= c_cost and len(s1_bench) < BENCH_SLOTS and _record_step(
                "1-3", 1, 3, g13, 3, 0, 100, sh13, s1_board, s1_bench,
                _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                (ACTION_BUY_SHOP, sl_b13, 0),
            ):
                g13 -= c_cost
                cid13 = sh13[sl_b13]["champion_id"]
                sh13[sl_b13]["purchased"] = True
                free_b13 = next(b for b in range(BENCH_SLOTS) if b not in s1_bench)
                s1_bench[free_b13] = {"champion_id": cid13, "star": 1, "items": []}
                _auto_combine(s1_board, s1_bench, cid13)
                if len(s1_board) < 3 and free_b13 in s1_bench:
                    dst2 = _pick_zone_empty_slot(cid13, s1_board)
                    if _record_step(
                        "1-3", 1, 3, g13, 3, 0, 100, sh13, s1_board, s1_bench,
                        _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                        (ACTION_MOVE_OR_SWAP, BLUE_BOARD_SLOTS + free_b13, dst2), step_mult=2.0,
                    ):
                        s1_board[dst2] = s1_bench.pop(free_b13)
        _record_step(
            "1-3", 1, 3, g13, 3, 0, 100, sh13, s1_board, s1_bench,
            _repack_sparse_items_map(s1_items_map, tables), s1_opps,
            (ACTION_END_PREP, 0, 0), step_mult=2.3,
        )

        # Round 1-4: lvl=3, gold=5, sparse orbs + 2..5 bench units + BiS sparse item craft -> EndPrep at 0..2g!
        round_step_idx = 0
        g14 = 5
        c_u3 = match_rng.choice(trait_1cost_pool)
        c_u4 = match_rng.choice(trait_1cost_pool)
        sh14, t14 = _make_s1_shop([c_u2, c_u3, c_u4])
        orbs14 = {oidx: "blue" for oidx in match_rng.sample(range(4), k=match_rng.choice((1, 2)))}
        for oidx in list(sorted(orbs14.keys())):
            if _record_step(
                "1-4", 1, 4, g14, 3, 2, 100, sh14, s1_board, s1_bench,
                _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                (ACTION_COLLECT_ORB, oidx, 0),
                loot_orbs=_repack_sparse_orbs_map(orbs14),
            ):
                orbs14.pop(oidx, None)
        _insert_sparse_item(s1_items_map, match_rng.choice(comp_pool), match_rng, max_spread=5)
        # Simulate orb-dropped bench unit so s1_bench reaches 3..6 units at 0..2g
        for _extra_b in range(match_rng.choice((1, 2))):
            fb_orb = next((b for b in range(BENCH_SLOTS) if b not in s1_bench), None)
            if fb_orb is not None:
                c_orb = match_rng.choice(trait_1cost_pool)
                s1_bench[fb_orb] = {"champion_id": c_orb, "star": 1, "items": []}
                _auto_combine(s1_board, s1_bench, c_orb)
        for sl_b14 in t14:
            c_cost = int(sh14[sl_b14]["cost"])
            if g14 >= c_cost and len(s1_bench) < BENCH_SLOTS and _record_step(
                "1-4", 1, 4, g14, 3, 2, 100, sh14, s1_board, s1_bench,
                _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                (ACTION_BUY_SHOP, sl_b14, 0),
            ):
                g14 -= c_cost
                cid14 = sh14[sl_b14]["champion_id"]
                sh14[sl_b14]["purchased"] = True
                free_b14 = next((b for b in range(BENCH_SLOTS) if b not in s1_bench), None)
                if free_b14 is not None:
                    s1_bench[free_b14] = {"champion_id": cid14, "star": 1, "items": []}
                _auto_combine(s1_board, s1_bench, cid14)
        # Craft best BiS pair across sparse s1_items_map (leaving remaining odd component untouched!)
        if len(s1_items_map) >= 2 and s1_board:
            s1_tr = _compute_active_traits(list(s1_board.values()), tables)
            best_s1_craft: Optional[tuple[float, int, int, int, str]] = None
            s_keys = sorted(s1_items_map.keys())
            for i_a in range(len(s_keys)):
                for i_b in range(i_a + 1, len(s_keys)):
                    ka, kb = s_keys[i_a], s_keys[i_b]
                    ca_i, cb_i = s1_items_map[ka], s1_items_map[kb]
                    pk = (ca_i, cb_i) if ca_i <= cb_i else (cb_i, ca_i)
                    cr_i = tables["recipe_pair_to_item"].get(pk)
                    if not cr_i:
                        continue
                    for sl_u, u_s1 in s1_board.items():
                        fit = _score_item_for_unit(
                            u_s1["champion_id"], cr_i, u_s1["items"], s1_tr, final_main_traits, tables
                        )
                        if fit >= 2.0:
                            tot_fit = fit + _carrier_stack_bonus(u_s1, final_comp_champs, champ_cost)
                            if best_s1_craft is None or tot_fit > best_s1_craft[0]:
                                if match_rng.random() < 0.5:
                                    best_s1_craft = (tot_fit, ka, kb, sl_u, cr_i)
                                else:
                                    best_s1_craft = (tot_fit, kb, ka, sl_u, cr_i)
            if best_s1_craft is not None:
                _, ka_best, kb_best, sl_u_best, cr_best = best_s1_craft
                if _record_step(
                    "1-4", 1, 4, g14, 3, 2, 100, sh14, s1_board, s1_bench,
                    _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                    (ACTION_APPLY_ITEM, ka_best, sl_u_best), step_mult=1.9,
                ):
                    ca_val = s1_items_map.pop(ka_best)
                    s1_board[sl_u_best]["items"].append(ca_val)
                    if _record_step(
                        "1-4", 1, 4, g14, 3, 2, 100, sh14, s1_board, s1_bench,
                        _repack_sparse_items_map(s1_items_map, tables), s1_opps,
                        (ACTION_APPLY_ITEM, kb_best, sl_u_best), step_mult=float(craft_item_weight),
                    ):
                        s1_items_map.pop(kb_best, None)
                        s1_board[sl_u_best]["items"] = [cr_best]
                    else:
                        s1_board[sl_u_best]["items"].remove(ca_val)
        _record_step(
            "1-4", 1, 4, g14, 3, 2, 100, sh14, s1_board, s1_bench,
            _repack_sparse_items_map(s1_items_map, tables), s1_opps,
            (ACTION_END_PREP, 0, 0), step_mult=2.5,
        )

    prev_board: Optional[dict[int, dict[str, Any]]] = None
    prev_bench: Optional[dict[int, dict[str, Any]]] = None
    prev_level: Optional[int] = None
    prev_xp_cur: int = 0
    prev_hp: int = 100

    for pr in parsed_rounds:
        s = pr["raw"]
        sr_str = pr["sr"]
        stage = pr["stage"]
        round_num = pr["round_num"]
        rtype = pr["rtype"]
        board_end = pr["board_end"]
        bench_end = pr["bench_end"]

        me = s.get("me") or {}
        xp_info = me.get("xp") or {}
        try:
            lvl_end = max(1, min(10, int(xp_info.get("level") or (prev_level or 3))))
        except (TypeError, ValueError):
            lvl_end = prev_level or 3
        try:
            xp_cur_end = max(0, int(xp_info.get("current_xp") or 0))
        except (TypeError, ValueError):
            xp_cur_end = 0
        try:
            gold_end = max(0, min(120, int(me.get("gold") if me.get("gold") not in (None, "") else 0)))
        except (TypeError, ValueError):
            gold_end = 0
        try:
            hp_now = max(1, min(100, int(me.get("health") if me.get("health") not in (None, "") else prev_hp)))
        except (TypeError, ValueError):
            hp_now = prev_hp

        if hp_now < prev_hp:
            streak = streak - 1 if streak <= 0 else -1
        elif prev_board is not None and rtype == "PVP":
            streak = streak + 1 if streak >= 0 else 1

        raw_shops = s.get("shops") or []
        if (
            stage >= 2
            and rtype == "PVP"
            and prev_board is not None
            and prev_bench is not None
            and prev_level is not None
            and isinstance(raw_shops, list)
            and len(raw_shops) >= 1
            and board_end
        ):
            round_step_idx = 0
            owned_end_raw: Counter = Counter()
            for u in board_end.values():
                owned_end_raw[u["champion_id"]] += _star_copies(u["star"])
            for u in bench_end.values():
                owned_end_raw[u["champion_id"]] += _star_copies(u["star"])

            owned_prev: Counter = Counter()
            for u in prev_board.values():
                owned_prev[u["champion_id"]] += _star_copies(u["star"])
            for u in prev_bench.values():
                owned_prev[u["champion_id"]] += _star_copies(u["star"])

            needed_buy_budget: Counter = Counter()
            for cid_e, end_cnt in owned_end_raw.items():
                diff_need = end_cnt - owned_prev.get(cid_e, 0)
                if diff_need > 0:
                    needed_buy_budget[cid_e] = diff_need

            parsed_shops: list[tuple[list[dict[str, Any]], list[int]]] = []
            used_dummy: set[str] = {u["champion_id"] for u in prev_board.values()}
            rem_buy_need = Counter(needed_buy_budget)
            for sh in raw_shops[: max_rerolls_per_round + 1]:
                sp = (sh.get("shop_pieces") or {}) if isinstance(sh, dict) else {}
                if not isinstance(sp, dict):
                    continue
                slots_view: list[dict[str, Any]] = []
                bought_idxs: list[int] = []
                valid_cnt = 0
                for idx in range(5):
                    entry = sp.get(f"slot_{idx + 1}")
                    if isinstance(entry, dict) and entry.get("name"):
                        cid = _resolve_match_champ(
                            entry.get("name"), 2, stage, match_raw_map, used_dummy, tables
                        )
                        if cid is not None:
                            cost = int(champ_cost.get(cid, 1))
                            slots_view.append(
                                {"slot": idx, "champion_id": cid, "cost": cost, "purchased": False}
                            )
                            valid_cnt += 1
                            if entry.get("bought"):
                                keep_buy = rem_buy_need[cid] > 0
                                if keep_buy and stage >= 3:
                                    cid_traits = {
                                        t
                                        for t in tables["champ_innate_traits"].get(cid, ())
                                        if not t.endswith("Trait")
                                    }
                                    in_final = cid in final_comp_champs
                                    if stage >= 4:
                                        # Strict Stage 4+ comp focus: ONLY buy final comp champions!
                                        keep_buy = in_final
                                    else:
                                        # Stage 3: final comp units OR 2* main-trait bridge units
                                        is_2s_bridge = owned_end_raw.get(cid, 0) >= 3 and bool(
                                            cid_traits & final_main_traits
                                        )
                                        keep_buy = in_final or is_2s_bridge
                                if keep_buy:
                                    rem_buy_need[cid] -= 1
                                    bought_idxs.append(idx)
                                else:
                                    stats["filtered_offcomp_highcost_buy"] += 1
                            continue
                    slots_view.append({"slot": idx, "champion_id": None, "cost": 0, "purchased": True})
                if valid_cnt >= 3:
                    parsed_shops.append((slots_view, bought_idxs))

            if parsed_shops:
                tot_prev = cum_xp_tbl.get(prev_level, 0) + prev_xp_cur
                tot_end = cum_xp_tbl.get(lvl_end, 0) + xp_cur_end
                xp_delta_bought = max(0, tot_end - (tot_prev + 2))
                n_buy_xp = min(15, xp_delta_bought // 4) if prev_level < 10 else 0

                bought_multiset: Counter = Counter()
                buy_gold_total = 0
                for slots_view, b_idxs in parsed_shops:
                    for b_i in b_idxs:
                        cid_b = slots_view[b_i]["champion_id"]
                        if cid_b:
                            bought_multiset[cid_b] += 1
                            buy_gold_total += int(slots_view[b_i]["cost"])

                # Only obsolete non-final units from `owned_prev` (never bought this round!) may be sold
                bench_sell_cands: list[tuple[int, str, int, int]] = []
                board_replace_cids: set[str] = set()
                for cid, prev_cnt in owned_prev.items():
                    if bought_multiset[cid] > 0 or cid in final_comp_champs:
                        continue
                    excess = prev_cnt - owned_end_raw.get(cid, 0)
                    if excess <= 0:
                        continue
                    for bsl, u in sorted(prev_bench.items()):
                        if u["champion_id"] == cid and _star_copies(u["star"]) <= excess:
                            sval = _champ_sell_value(champ_cost.get(cid, 1), u["star"])
                            bench_sell_cands.append((BLUE_BOARD_SLOTS + bsl, cid, u["star"], sval))
                            excess -= _star_copies(u["star"])
                            if excess <= 0:
                                break
                    if excess > 0:
                        board_replace_cids.add(cid)
                bench_sell_cands = bench_sell_cands[:2]

                n_rerolls = max(0, len(parsed_shops) - 1)
                is_rolldown_turn = (
                    n_rerolls >= 5 and (sr_str in ("3-2", "3-5", "4-1", "4-2", "4-5", "5-1") or hp_now < 45)
                )
                rolldown_mult = float(rolldown_refresh_weight) if is_rolldown_turn else 1.0

                spend_gold_total = 4 * n_buy_xp + 2 * n_rerolls + buy_gold_total
                gold_sim = max(0, min(105, gold_end + spend_gold_total))

                cur_board = {
                    k: {"champion_id": v["champion_id"], "star": v["star"], "items": list(v["items"])}
                    for k, v in prev_board.items()
                }
                cur_bench = {
                    k: {"champion_id": v["champion_id"], "star": v["star"], "items": list(v["items"])}
                    for k, v in prev_bench.items()
                }
                cur_level = prev_level
                cur_xp = prev_xp_cur + 2
                while cur_level < 10 and cur_xp >= xp_to_next_tbl.get(cur_level, 999):
                    cur_xp -= xp_to_next_tbl[cur_level]
                    cur_level += 1
                if cur_level >= 10:
                    cur_xp = 0

                # Strip raw components from cur_board/cur_bench at start of round so intermediate states
                # never normalize uncombined components on board
                prev_equipped_counts: Counter = Counter()
                loose_board_comps: list[str] = []
                for u in cur_board.values():
                    clean_its: list[str] = []
                    for iid in u["items"]:
                        if item_cat.get(iid) == "Component":
                            loose_board_comps.append(iid)
                        else:
                            clean_its.append(iid)
                            prev_equipped_counts[iid] += 1
                    u["items"] = clean_its
                for u in cur_bench.values():
                    clean_bn_its: list[str] = []
                    for iid in u["items"]:
                        if item_cat.get(iid) != "Component":
                            clean_bn_its.append(iid)
                            prev_equipped_counts[iid] += 1
                    u["items"] = clean_bn_its

                end_unit_order = sorted(
                    board_end.items(),
                    key=lambda kv: (
                        len(kv[1]["items"]),
                        kv[1]["star"],
                        champ_cost.get(kv[1]["champion_id"], 1),
                    ),
                    reverse=True,
                )
                craft_actions_plan: list[tuple[int, str, Optional[tuple[str, str]]]] = []
                used_prev = Counter(prev_equipped_counts)
                for dst_slot, u_end in end_unit_order:
                    for iid in u_end["items"]:
                        if used_prev[iid] > 0:
                            used_prev[iid] -= 1
                            continue
                        cat_i = item_cat.get(iid, "Completed")
                        if cat_i in ("Component", "Consumable") or tables["item_phys_class"].get(iid) == "team_size":
                            continue
                        rec = item_recipe.get(iid)
                        craft_actions_plan.append((dst_slot, iid, rec))
                        if len(craft_actions_plan) >= 3:
                            break
                    if len(craft_actions_plan) >= 3:
                        break

                end_raw_items = [
                    it["item_id"]
                    for it in _parse_self_items(s, me_name, tables)
                    if item_cat.get(it["item_id"]) != "Consumable"
                ]
                # Sparse BTreeMap-accurate inventory slots (`0..14`) — eliminates the 95.5% `item_slot == 0` shortcut!
                sim_items_map: dict[int, str] = {}
                init_items_pool: list[str] = []
                for _dst_sl, full_iid, rec in craft_actions_plan:
                    if rec is not None and len(init_items_pool) + 2 <= ITEM_SLOTS - 1:
                        init_items_pool.append(rec[0])
                        init_items_pool.append(rec[1])
                    elif len(init_items_pool) + 1 <= ITEM_SLOTS - 1:
                        init_items_pool.append(full_iid)
                leftover_comps = [x for x in (end_raw_items + loose_board_comps) if item_cat.get(x) == "Component"]
                if leftover_comps:
                    init_items_pool.append(leftover_comps[0])
                elif comp_pool and len(init_items_pool) <= 4 and match_rng.random() < 0.55:
                    init_items_pool.append(match_rng.choice(comp_pool))
                match_rng.shuffle(init_items_pool)
                for iid_init in init_items_pool:
                    _insert_sparse_item(sim_items_map, iid_init, match_rng, max_spread=7)

                opps_view = _parse_opponents_view(
                    s, me_name, sr_str, stage, round_num, tables, match_rng, opp_aug_pool
                )
                first_shop = [dict(x) for x in parsed_shops[0][0]]
                target_champ_slots: dict[str, list[int]] = defaultdict(list)
                for sl_e, u_e in sorted(board_end.items()):
                    target_champ_slots[u_e["champion_id"]].append(sl_e)
                target_champs_set = set(target_champ_slots.keys())

                def _board_monotonic_key(bd_map: Mapping[int, Mapping[str, Any]]) -> tuple[int, int, int, int]:
                    star_sum = 0
                    cost_star_sum = 0
                    for u_m in bd_map.values():
                        st_m = int(u_m["star"])
                        co_m = int(champ_cost.get(u_m["champion_id"], 1))
                        star_sum += st_m
                        cost_star_sum += co_m * (1 if st_m == 1 else (3 if st_m == 2 else 9))
                    t_cnts = _compute_active_traits(list(bd_map.values()), tables)
                    v4_cnt = 0
                    bp_tier_sum = 0
                    for tid_m, cnt_m in t_cnts.items():
                        if tid_m.endswith("Trait"):
                            continue
                        bps_m = tables["trait_breakpoints"].get(tid_m) or ()
                        tier_m = sum(1 for b_m in bps_m if cnt_m >= b_m)
                        bp_tier_sum += tier_m
                        if cnt_m >= 4 and any(b_m >= 4 and cnt_m >= b_m for b_m in bps_m):
                            v4_cnt += 1
                    return (star_sum, v4_cnt, bp_tier_sum, cost_star_sum)

                moves_emitted_round = 0

                def _find_valid_zone_empty_slot(cid_z: str, bd_z: Mapping[int, Any], pref_col: int = 3) -> Optional[int]:
                    vrows = _valid_rows_for_champ(cid_z, tables)
                    cols = sorted(range(7), key=lambda cc: (abs(cc - pref_col), abs(cc - 3)))
                    for r_try in vrows:
                        for c_try in cols:
                            cand = r_try * 7 + c_try
                            if cand not in bd_z:
                                return cand
                    return None

                def _sync_board_deployments(shop_now: list[dict[str, Any]]) -> None:
                    nonlocal moves_emitted_round
                    while moves_emitted_round < 6 and cur_bench:
                        # Case 1: Under-filled board (len(cur_board) < cur_level) -> deploy into strictly valid row band!
                        if len(cur_board) < cur_level:
                            on_board_cids = {u["champion_id"] for u in cur_board.values()}
                            best_bsl = max(
                                cur_bench.keys(),
                                key=lambda b: (
                                    0 if cur_bench[b]["champion_id"] in on_board_cids else 1,
                                    1 if cur_bench[b]["champion_id"] in final_comp_champs else 0,
                                    1 if cur_bench[b]["champion_id"] in target_champs_set else 0,
                                    1
                                    if (
                                        set(tables["champ_innate_traits"].get(cur_bench[b]["champion_id"], ()))
                                        & final_main_traits
                                    )
                                    else 0,
                                    int(cur_bench[b]["star"]),
                                    int(champ_cost.get(cur_bench[b]["champion_id"], 1)),
                                ),
                            )
                            u_in = cur_bench[best_bsl]
                            cid_in = u_in["champion_id"]
                            valid_rows_in = _valid_rows_for_champ(cid_in, tables)
                            dst_sl: Optional[int] = None
                            for pref_sl in target_champ_slots.get(cid_in, ()):
                                if pref_sl not in cur_board and (pref_sl // 7) in valid_rows_in:
                                    dst_sl = pref_sl
                                    break
                            if dst_sl is None:
                                dst_sl = _find_valid_zone_empty_slot(cid_in, cur_board, pref_col=3)
                            if dst_sl is None:
                                dst_sl = next(
                                    (r * 7 + c for r in (0, 1, 3, 2) for c in (3, 2, 4, 1, 5, 0, 6) if (r * 7 + c) not in cur_board),
                                    None,
                                )
                            if dst_sl is None:
                                break
                            prev_v4 = _active_vertical_4plus_traits(cur_board, tables)
                            preview_bd = {**cur_board, dst_sl: u_in}
                            act_v4 = len(_active_vertical_4plus_traits(preview_bd, tables) - prev_v4) > 0
                            mv_w = float(vertical_trait_weight) if act_v4 else 2.2
                            if _record_step(
                                sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                opps_view, (ACTION_MOVE_OR_SWAP, BLUE_BOARD_SLOTS + best_bsl, dst_sl),
                                step_mult=mv_w,
                            ):
                                cur_board[dst_sl] = cur_bench.pop(best_bsl)
                                moves_emitted_round += 1
                                continue
                            break

                        # Case 2: Full board — monotonic upgrade replacement + ATOMIC immediate row-band homing!
                        cur_mkey = _board_monotonic_key(cur_board)
                        on_bd_counts = Counter((u["champion_id"], int(u["star"])) for u in cur_board.values())
                        want_counts = Counter((u["champion_id"], int(u["star"])) for u in board_end.values())
                        rem_keep = Counter(want_counts)
                        out_cands: list[int] = []
                        for sl_b, ub_b in sorted(cur_board.items()):
                            k_b = (ub_b["champion_id"], int(ub_b["star"]))
                            if rem_keep[k_b] > 0:
                                rem_keep[k_b] -= 1
                            else:
                                out_cands.append(sl_b)
                        if not out_cands:
                            break

                        best_swap: Optional[tuple[tuple[int, int, int, int], int, int, int]] = None
                        for bsl, ub in cur_bench.items():
                            k_cs = (ub["champion_id"], int(ub["star"]))
                            if want_counts[k_cs] <= on_bd_counts[k_cs]:
                                continue
                            vrows_ub = _valid_rows_for_champ(ub["champion_id"], tables)
                            cand_out_sl = min(
                                out_cands,
                                key=lambda sl: (
                                    0 if cur_board[sl]["champion_id"] in board_replace_cids else 1,
                                    int(cur_board[sl]["star"]),
                                    0 if (sl // 7) in vrows_ub else 1,
                                    int(champ_cost.get(cur_board[sl]["champion_id"], 1)),
                                ),
                            )
                            u_out_c = cur_board[cand_out_sl]
                            if int(ub["star"]) < int(u_out_c["star"]):
                                continue
                            preview_bd = {k: v for k, v in cur_board.items() if k != cand_out_sl}
                            preview_bd[cand_out_sl] = ub
                            new_mkey = _board_monotonic_key(preview_bd)
                            if new_mkey <= cur_mkey:
                                continue
                            same_zone = 1 if (cand_out_sl // 7) in vrows_ub else 0
                            cand_rank = (new_mkey, same_zone, bsl, cand_out_sl)
                            if best_swap is None or (cand_rank[0], cand_rank[1]) > (best_swap[0], best_swap[1]):
                                best_swap = cand_rank

                        if best_swap is None:
                            break
                        _, _sz, in_bsl_cand, out_sl = best_swap
                        u_in = cur_bench[in_bsl_cand]
                        u_out = cur_board[out_sl]
                        is_2s_replace = int(u_in["star"]) >= 2 and int(u_out["star"]) == 1
                        prev_v4 = _active_vertical_4plus_traits(cur_board, tables)
                        preview_bd = {**cur_board, out_sl: u_in}
                        act_v4 = len(_active_vertical_4plus_traits(preview_bd, tables) - prev_v4) > 0
                        mv_w = 1.8
                        if act_v4:
                            mv_w = max(mv_w, float(vertical_trait_weight))
                        if is_2s_replace:
                            mv_w = max(mv_w, float(upgrade_replace_weight) if stage >= 3 else 2.2)

                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                            opps_view, (ACTION_MOVE_OR_SWAP, BLUE_BOARD_SLOTS + in_bsl_cand, out_sl),
                            step_mult=mv_w,
                        ):
                            u_moved = cur_bench.pop(in_bsl_cand)
                            u_swapped = cur_board.pop(out_sl)
                            cur_bench[in_bsl_cand] = u_swapped
                            cur_board[out_sl] = u_moved
                            moves_emitted_round += 1

                            # Atomic row-band homing: NEVER leave a swapped-in melee tank in back row or carry in front row!
                            vrows_moved = _valid_rows_for_champ(u_moved["champion_id"], tables)
                            if (out_sl // 7) not in vrows_moved:
                                fix_sl = _find_valid_zone_empty_slot(
                                    u_moved["champion_id"], cur_board, pref_col=out_sl % 7
                                )
                                if fix_sl is not None and _record_step(
                                    sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                    shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                    opps_view, (ACTION_MOVE_OR_SWAP, out_sl, fix_sl),
                                    step_mult=2.5,
                                ):
                                    cur_board[fix_sl] = cur_board.pop(out_sl)
                                    moves_emitted_round += 1
                            continue
                        break

                def _craft_ready_items(shop_now: list[dict[str, Any]], *, allow_fallback_host: bool) -> None:
                    """Greedy empirical-BiS item crafter & router over sparse `sim_items_map` (`BTreeMap` slots)."""
                    if not cur_board or not sim_items_map:
                        return
                    for _craft_iter in range(4):
                        if not sim_items_map:
                            break
                        cur_tr = _compute_active_traits(list(cur_board.values()), tables)

                        # A) Complete any half-component currently sitting on a board unit (if any)
                        completed_half = False
                        for sl_u, u_b in sorted(cur_board.items()):
                            comp_on_u = next((x for x in u_b["items"] if item_cat.get(x) == "Component"), None)
                            if comp_on_u is None or len(u_b["items"]) > 3:
                                continue
                            non_comp_its = [x for x in u_b["items"] if item_cat.get(x) != "Component"]
                            best_half: Optional[tuple[float, int, str]] = None
                            for sl_inv, iid_inv in sorted(sim_items_map.items()):
                                if item_cat.get(iid_inv) != "Component":
                                    continue
                                pk = (comp_on_u, iid_inv) if comp_on_u <= iid_inv else (iid_inv, comp_on_u)
                                cr_iid = tables["recipe_pair_to_item"].get(pk)
                                if not cr_iid:
                                    continue
                                fit = _score_item_for_unit(
                                    u_b["champion_id"], cr_iid, non_comp_its, cur_tr, final_main_traits, tables
                                )
                                if fit >= 1.2 and (best_half is None or fit > best_half[0]):
                                    best_half = (fit, sl_inv, cr_iid)
                            if best_half is not None:
                                _, sl_inv_b, cr_iid_b = best_half
                                if _record_step(
                                    sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                    shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                    opps_view, (ACTION_APPLY_ITEM, sl_inv_b, sl_u),
                                    step_mult=float(craft_item_weight),
                                ):
                                    sim_items_map.pop(sl_inv_b, None)
                                    u_b["items"].remove(comp_on_u)
                                    u_b["items"].append(cr_iid_b)
                                    completed_half = True
                                    break
                        if completed_half:
                            continue

                        # B) Equip any full non-component item in sparse `sim_items_map` onto best BiS board carrier
                        full_inv_slots = [
                            sl_i
                            for sl_i, iid_i in sorted(sim_items_map.items())
                            if item_cat.get(iid_i, "Completed") not in ("Component", "Consumable")
                        ]
                        best_full: Optional[tuple[float, int, int, str]] = None
                        for sl_i in full_inv_slots:
                            full_iid = sim_items_map[sl_i]
                            for sl_u, u_b in cur_board.items():
                                if len(u_b["items"]) >= 3 or any(item_cat.get(x) == "Component" for x in u_b["items"]):
                                    continue
                                if (not allow_fallback_host) and (u_b["champion_id"] not in final_comp_champs) and stage >= 3:
                                    continue
                                fit = _score_item_for_unit(
                                    u_b["champion_id"], full_iid, u_b["items"], cur_tr, final_main_traits, tables
                                )
                                if fit >= 2.0:
                                    tot_sc = fit + _carrier_stack_bonus(u_b, final_comp_champs, champ_cost)
                                    if best_full is None or tot_sc > best_full[0]:
                                        best_full = (tot_sc, sl_i, sl_u, full_iid)
                        if best_full is not None:
                            _, sl_i_best, sl_u_best, full_iid_best = best_full
                            prev_v4_f = _active_vertical_4plus_traits(cur_board, tables)
                            preview_bd_f = {
                                **cur_board,
                                sl_u_best: {
                                    **cur_board[sl_u_best],
                                    "items": list(cur_board[sl_u_best]["items"]) + [full_iid_best],
                                },
                            }
                            act_v4_f = len(_active_vertical_4plus_traits(preview_bd_f, tables) - prev_v4_f) > 0
                            f_mult = float(vertical_trait_weight) if act_v4_f else 2.0
                            if _record_step(
                                sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                opps_view, (ACTION_APPLY_ITEM, sl_i_best, sl_u_best),
                                step_mult=f_mult,
                            ):
                                sim_items_map.pop(sl_i_best, None)
                                cur_board[sl_u_best]["items"].append(full_iid_best)
                                continue

                        # C) Pair best 2 components `(slot_a, slot_b)` across sparse `sim_items_map` onto best BiS carrier
                        comp_inv_slots = [
                            sl_i
                            for sl_i, iid_i in sorted(sim_items_map.items())
                            if item_cat.get(iid_i) == "Component"
                        ]
                        if len(comp_inv_slots) < 2:
                            break
                        min_fit_req = 2.0 if allow_fallback_host else 3.2
                        best_pair_craft: Optional[tuple[float, int, int, int, str]] = None
                        for i_a in range(len(comp_inv_slots)):
                            for i_b in range(i_a + 1, len(comp_inv_slots)):
                                sa, sb = comp_inv_slots[i_a], comp_inv_slots[i_b]
                                ca, cb = sim_items_map[sa], sim_items_map[sb]
                                pk = (ca, cb) if ca <= cb else (cb, ca)
                                cr_iid = tables["recipe_pair_to_item"].get(pk)
                                if not cr_iid or tables["item_phys_class"].get(cr_iid) == "team_size":
                                    continue
                                for sl_u, u_b in cur_board.items():
                                    if len(u_b["items"]) >= 3 or any(
                                        item_cat.get(x) == "Component" for x in u_b["items"]
                                    ):
                                        continue
                                    if (
                                        (not allow_fallback_host)
                                        and stage >= 3
                                        and u_b["champion_id"] not in final_comp_champs
                                    ):
                                        continue
                                    fit = _score_item_for_unit(
                                        u_b["champion_id"], cr_iid, u_b["items"], cur_tr, final_main_traits, tables
                                    )
                                    if fit >= min_fit_req:
                                        tot_sc = fit + _carrier_stack_bonus(u_b, final_comp_champs, champ_cost)
                                        if best_pair_craft is None or tot_sc > best_pair_craft[0]:
                                            if match_rng.random() < 0.5:
                                                best_pair_craft = (tot_sc, sa, sb, sl_u, cr_iid)
                                            else:
                                                best_pair_craft = (tot_sc, sb, sa, sl_u, cr_iid)
                        if best_pair_craft is None:
                            break
                        _, sa_best, sb_best, dst_u_slot, cr_iid_best = best_pair_craft
                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                            opps_view, (ACTION_APPLY_ITEM, sa_best, dst_u_slot),
                            step_mult=2.0,
                        ):
                            ca_val = sim_items_map.pop(sa_best)
                            cur_board[dst_u_slot]["items"].append(ca_val)
                            if _record_step(
                                sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                opps_view, (ACTION_APPLY_ITEM, sb_best, dst_u_slot),
                                step_mult=float(craft_item_weight),
                            ):
                                sim_items_map.pop(sb_best, None)
                                cur_board[dst_u_slot]["items"].remove(ca_val)
                                cur_board[dst_u_slot]["items"].append(cr_iid_best)
                                continue
                            cur_board[dst_u_slot]["items"].remove(ca_val)
                        break

                # Step 0: Mandatory Modal Choice on Augment rounds (2-1, 3-2, 4-2) FIRST (matches VecMacroEnv!)
                orbs_round_map: dict[int, str] = {}
                if round_num == 1 and stage in (2, 3, 4, 5):
                    for oidx in match_rng.sample(range(4), k=match_rng.choice((1, 2))):
                        orbs_round_map[oidx] = "gold" if stage >= 4 else "blue"

                if sr_str in ("2-1", "3-2", "4-2") and len(self_owned_augs) < 3:
                    rec_aug = _extract_recorded_augment(s, self_owned_augs, tables)
                    cur_tr_now = _compute_active_traits(list(cur_board.values()), tables)
                    if rec_aug and rec_aug in tables["aug_profiles"]:
                        chosen_aug = rec_aug
                        tier_here = str(tables["aug_profiles"][chosen_aug]["tier"])
                    else:
                        tier_roll = match_rng.random()
                        tier_here = (
                            "Silver"
                            if tier_roll < 0.25
                            else ("Gold" if tier_roll < 0.78 else "Prismatic")
                        )
                        pool_t = [
                            a
                            for a in (tables["augs_by_tier"].get(tier_here) or aug_ids)
                            if a not in self_owned_augs
                        ]
                        sample_k = match_rng.sample(pool_t, min(18, len(pool_t)))
                        chosen_aug = max(
                            sample_k,
                            key=lambda a: _score_augment_for_match(
                                a, stage, hp_now, cur_tr_now, final_main_traits, has_low_cost_3star, tables
                            ),
                        )
                    distract_pool = [
                        a
                        for a in (tables["augs_by_tier"].get(tier_here) or aug_ids)
                        if a != chosen_aug and a not in self_owned_augs
                    ]
                    distractors = match_rng.sample(distract_pool, min(2, len(distract_pool)))
                    choices3 = [chosen_aug] + distractors
                    match_rng.shuffle(choices3)
                    chosen_idx = choices3.index(chosen_aug)
                    modal_view = [
                        {"index": m_i, "kind": "augment", "choice_id": aid_c, "title": aid_c, "available": True}
                        for m_i, aid_c in enumerate(choices3)
                    ]
                    orb_on_2_1 = _repack_sparse_orbs_map(orbs_round_map) if orbs_round_map else None
                    if _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        first_shop, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                        opps_view, (ACTION_PICK_MODAL, chosen_idx, 0),
                        step_mult=1.6, modal_choices=modal_view, loot_orbs=orb_on_2_1,
                    ):
                        self_owned_augs.append(chosen_aug)
                        prof_c = tables["aug_profiles"].get(chosen_aug) or {}
                        anvil_pool = (
                            tables["artifact_items"]
                            if prof_c.get("opens_artifact")
                            else (tables["radiant_items"] if prof_c.get("opens_radiant") else [])
                        )
                        if len(anvil_pool) >= 4:
                            cands4 = match_rng.sample(anvil_pool, 4)
                            best_anv = max(
                                range(4),
                                key=lambda k_i: max(
                                    (
                                        _score_item_for_unit(
                                            u_e["champion_id"],
                                            cands4[k_i],
                                            (),
                                            cur_tr_now,
                                            final_main_traits,
                                            tables,
                                        )
                                        + _carrier_stack_bonus(u_e, final_comp_champs, champ_cost)
                                    )
                                    for u_e in board_end.values()
                                ),
                            )
                            anvil_modal = [
                                {"index": k_i, "kind": "anvil", "choice_id": cands4[k_i], "title": cands4[k_i], "available": True}
                                for k_i in range(4)
                            ]
                            _record_step(
                                sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                                first_shop, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                                opps_view, (ACTION_PICK_MODAL, best_anv, 0),
                                step_mult=1.6, modal_choices=anvil_modal, loot_orbs=orb_on_2_1,
                            )

                # Step 1: Post-PvE sparse CollectLootOrb on 2-1 / 3-1 / 4-1 / 5-1
                for oidx in list(sorted(orbs_round_map.keys())):
                    if _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        first_shop, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                        opps_view, (ACTION_COLLECT_ORB, oidx, 0),
                        loot_orbs=_repack_sparse_orbs_map(orbs_round_map),
                    ):
                        orbs_round_map.pop(oidx, None)

                # Step 2: Immediate start-of-round board fill & ready BiS item crafts
                _sync_board_deployments(first_shop)
                _craft_ready_items(first_shop, allow_fallback_host=False)

                def _exec_bench_sell(
                    item_sell: tuple[int, str, int, int],
                    shop_now: list[dict[str, Any]],
                    *,
                    is_item_holder_pop: bool = False,
                ) -> None:
                    nonlocal gold_sim
                    u_slot, cid_s, _st_s, sval_s = item_sell
                    if u_slot < BLUE_BOARD_SLOTS or cid_s in final_comp_champs:
                        return
                    bsl_s = u_slot - BLUE_BOARD_SLOTS
                    if bsl_s not in cur_bench:
                        return
                    if len(cur_board) + len(cur_bench) <= cur_level:
                        return
                    # STRICT ANTI-CHURN INVARIANT: ONLY sell from bench when bench is 9/9 completely full
                    # right before buying a target comp unit, OR popping completed items off a 1/2-cost holder at Stage >= 4!
                    if (not is_item_holder_pop) and len(cur_bench) < BENCH_SLOTS:
                        return
                    sell_w = 1.0 if is_item_holder_pop else 0.7
                    if _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                        opps_view, (ACTION_SELL_SLOT, u_slot, 0), step_mult=sell_w,
                    ):
                        rem_u = cur_bench.pop(bsl_s, None)
                        if rem_u:
                            for ret_it in rem_u["items"]:
                                if item_cat.get(ret_it) != "Consumable":
                                    _insert_sparse_item(sim_items_map, ret_it, match_rng, max_spread=7)
                        gold_sim = min(120, gold_sim + sval_s)

                # Step 3: Disciplined BuyXp leveling — clean tempo curve without partial non-leveling waste
                xp_needed_for_next = max(0, xp_to_next_tbl.get(cur_level, 999) - cur_xp)
                gold_to_complete_level = ((xp_needed_for_next + 3) // 4) * 4
                can_complete_this_turn = (4 * n_buy_xp) >= gold_to_complete_level and gold_sim >= gold_to_complete_level
                post_level_gold = gold_sim - min(gold_sim, 4 * n_buy_xp)
                hit_3star_already = any(int(u["star"]) >= 3 for u in cur_board.values())
                reroll_hold_level = has_low_cost_3star and (not hit_3star_already)
                allow_xp_this_round = False
                if n_buy_xp > 0 and cur_level < 10:
                    if cur_level <= 4 and can_complete_this_turn:
                        allow_xp_this_round = True
                    elif cur_level == 5 and can_complete_this_turn and (sr_str == "3-2" or post_level_gold >= 20):
                        allow_xp_this_round = True
                    elif cur_level == 6 and not reroll_hold_level:
                        if post_level_gold >= 30 or (can_complete_this_turn and stage >= 3 and post_level_gold >= 20):
                            allow_xp_this_round = True
                    elif cur_level == 7 and not reroll_hold_level:
                        if post_level_gold >= 32 or (
                            can_complete_this_turn and stage >= 4 and (post_level_gold >= 16 or hp_now < 48)
                        ):
                            allow_xp_this_round = True
                    elif cur_level >= 8:
                        if post_level_gold >= 34 or (can_complete_this_turn and stage >= 5 and post_level_gold >= 14):
                            allow_xp_this_round = True

                if allow_xp_this_round:
                    for _xp_step in range(n_buy_xp):
                        if cur_level >= 10 or gold_sim < 4:
                            break
                        if cur_level >= 6 and cur_xp < 4 and (gold_sim - 4) < 30 and stage < 4:
                            break
                        will_level = (cur_xp + 4) >= xp_to_next_tbl.get(cur_level, 999)
                        xp_mult = 2.2 if (will_level and cur_level + 1 >= 7) else 1.2
                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            first_shop, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                            opps_view, (ACTION_BUY_XP, 0, 0), step_mult=xp_mult,
                        ):
                            gold_sim -= 4
                            cur_xp += 4
                            leveled_now = False
                            while cur_level < 10 and cur_xp >= xp_to_next_tbl.get(cur_level, 999):
                                cur_xp -= xp_to_next_tbl[cur_level]
                                cur_level += 1
                                leveled_now = True
                            if cur_level >= 10:
                                cur_xp = 0
                            if leveled_now:
                                _sync_board_deployments(first_shop)

                # Step 4: Causal obs_t-grounded Shopping & Disciplined Rolldowns
                last_shop_view = first_shop
                for s_idx, (slots_template, bought_idxs) in enumerate(parsed_shops):
                    shop_now = [dict(x) for x in slots_template]
                    last_shop_view = shop_now
                    for b_slot in bought_idxs:
                        cid_b = shop_now[b_slot]["champion_id"]
                        cost_b = int(shop_now[b_slot]["cost"])
                        if not cid_b:
                            continue

                        # Live causal identifiability check at obs_t: never train blind off-trait 1* rainbow buys!
                        owned_now_copies = sum(
                            _star_copies(u["star"]) for u in cur_board.values() if u["champion_id"] == cid_b
                        ) + sum(
                            _star_copies(u["star"]) for u in cur_bench.values() if u["champion_id"] == cid_b
                        )
                        if owned_now_copies >= 9:
                            continue
                        if (not has_low_cost_3star) and cost_b >= 4 and owned_end_raw.get(cid_b, 0) <= 3 and owned_now_copies >= 3:
                            continue

                        if stage >= 3:
                            same_in_shop = sum(
                                1
                                for sv_k in shop_now
                                if (not sv_k["purchased"]) and sv_k["champion_id"] == cid_b
                            )
                            cur_known_tr: set[str] = set()
                            for u_k in list(cur_board.values()) + list(cur_bench.values()):
                                for t_k in tables["champ_innate_traits"].get(u_k["champion_id"], ()):
                                    if not t_k.endswith("Trait"):
                                        cur_known_tr.add(t_k)
                                for it_k in u_k["items"]:
                                    gt_k = tables["item_grants_trait"].get(it_k)
                                    if gt_k:
                                        cur_known_tr.add(gt_k)
                            for it_inv_k in sim_items_map.values():
                                gt_k = tables["item_grants_trait"].get(it_inv_k)
                                if gt_k:
                                    cur_known_tr.add(gt_k)
                            for aid_k in self_owned_augs:
                                cur_known_tr.update((tables["aug_profiles"].get(aid_k) or {}).get("assoc_traits", set()))

                            cid_b_tr = {
                                t_c
                                for t_c in tables["champ_innate_traits"].get(cid_b, ())
                                if not t_c.endswith("Trait")
                            }
                            is_causal_buy = (
                                owned_now_copies >= 1
                                or same_in_shop >= 2
                                or bool(cid_b_tr & cur_known_tr)
                                or (
                                    cost_b >= 5
                                    and cur_level >= 8
                                    and cid_b in final_comp_champs
                                    and len(_active_vertical_4plus_traits(cur_board, tables)) >= 1
                                )
                            )
                            if not is_causal_buy:
                                stats["filtered_acausal_pivot_buy"] += 1
                                continue

                        if gold_sim < cost_b:
                            continue
                        while len(cur_bench) >= BENCH_SLOTS and bench_sell_cands:
                            _exec_bench_sell(bench_sell_cands.pop(0), shop_now)

                        star1_owned = sum(
                            1 for u in cur_board.values() if u["champion_id"] == cid_b and u["star"] == 1
                        ) + sum(
                            1 for u in cur_bench.values() if u["champion_id"] == cid_b and u["star"] == 1
                        )
                        star2_owned = sum(
                            1 for u in cur_board.values() if u["champion_id"] == cid_b and u["star"] == 2
                        ) + sum(
                            1 for u in cur_bench.values() if u["champion_id"] == cid_b and u["star"] == 2
                        )
                        will_upgrade = star1_owned >= 2 or (star2_owned >= 2 and star1_owned >= 2)
                        b_mult = (
                            float(upgrade_replace_weight)
                            if (will_upgrade and (sr_str in ("3-5", "4-1", "4-2", "4-5") or cost_b >= 4))
                            else (2.4 if will_upgrade else (1.4 if owned_now_copies >= 1 else 1.0))
                        )

                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                            opps_view, (ACTION_BUY_SHOP, b_slot, 0), step_mult=b_mult,
                        ):
                            gold_sim -= cost_b
                            shop_now[b_slot]["purchased"] = True
                            free_bs = next((bs for bs in range(BENCH_SLOTS) if bs not in cur_bench), None)
                            if free_bs is not None:
                                cur_bench[free_bs] = {"champion_id": cid_b, "star": 1, "items": []}
                                _auto_combine(cur_board, cur_bench, cid_b)
                            else:
                                _auto_combine(cur_board, cur_bench, cid_b)
                            _sync_board_deployments(shop_now)
                            _craft_ready_items(shop_now, allow_fallback_host=False)

                    if s_idx + 1 < len(parsed_shops):
                        star2_now = sum(1 for u in cur_board.values() if int(u["star"]) >= 2)
                        allow_roll = False
                        if stage == 2:
                            allow_roll = has_low_cost_3star and gold_sim >= 34
                        elif stage == 3:
                            if sr_str == "3-5":
                                allow_roll = gold_sim >= 24 or hp_now < 48
                            elif sr_str == "3-2":
                                allow_roll = gold_sim >= 28 or hp_now < 52
                            else:
                                allow_roll = gold_sim >= 34
                        else:
                            # Stage 4+: bank into 4-2 unless low HP on 4-1; roll deeply on 4-2 / 4-5 / 5-1 or when un-upgraded!
                            if sr_str in ("4-2", "5-1", "5-2", "5-5") or stage >= 6 or hp_now < 45:
                                allow_roll = gold_sim >= 2
                            elif sr_str == "4-1":
                                allow_roll = gold_sim >= 30 or hp_now < 50
                            elif sr_str == "4-5":
                                allow_roll = gold_sim >= 2 if (star2_now < 5 or hp_now < 65) else (gold_sim >= 22)
                            else:
                                allow_roll = gold_sim >= 32 or (star2_now < 4 and gold_sim >= 14)
                        if not allow_roll:
                            break
                        if _record_step(
                            sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                            shop_now, cur_board, cur_bench, _repack_sparse_items_map(sim_items_map, tables),
                            opps_view, (ACTION_REFRESH_SHOP, 0, 0), step_mult=rolldown_mult,
                        ):
                            gold_sim -= 2

                # Step 5: Finalize deployments, pop completed items off obsolete 1/2-cost bench holders onto 4/5-cost core
                _sync_board_deployments(last_shop_view)
                if stage >= 4:
                    for cid_rep in list(board_replace_cids)[:2]:
                        bsl_rep = next(
                            (
                                bs
                                for bs, ub in cur_bench.items()
                                if ub["champion_id"] == cid_rep
                                and cid_rep not in final_comp_champs
                                and len(ub["items"]) >= 1
                                and int(champ_cost.get(cid_rep, 1)) <= 2
                            ),
                            None,
                        )
                        if bsl_rep is not None and len(cur_board) + len(cur_bench) > cur_level:
                            sval_r = _champ_sell_value(champ_cost.get(cid_rep, 1), cur_bench[bsl_rep]["star"])
                            _exec_bench_sell(
                                (BLUE_BOARD_SLOTS + bsl_rep, cid_rep, cur_bench[bsl_rep]["star"], sval_r),
                                last_shop_view,
                                is_item_holder_pop=True,
                            )

                _craft_ready_items(last_shop_view, allow_fallback_host=True)

                # Step 6: True-state EndPrepPhase directly on `(gold_sim, cur_board, cur_bench, sim_items_map)`!
                # Never overwrite `0..3g` post-rolldown states with `max(gold_end, gold_sim)`, and never train
                # passive 50g hoarding on an un-upgraded (< 4 2*) or low-HP (< 55 HP) Stage 4+ board!
                star2_end_now = sum(1 for u in cur_board.values() if int(u["star"]) >= 2)
                passive_weak_hoard = (
                    round_step_idx == 0
                    and stage >= 4
                    and gold_sim >= 22
                    and (hp_now < 55 or star2_end_now < 4)
                )
                if (not passive_weak_hoard) and len(cur_board) >= min(
                    cur_level, len(cur_board) + len(cur_bench)
                ):
                    if gold_sim <= 3:
                        end_w = 2.5
                    elif len(cur_bench) >= 6 and gold_sim < 12:
                        end_w = 2.4
                    elif (stage in (2, 3) and gold_sim >= 20 and hp_now >= 60) or (
                        stage >= 4 and sr_str not in ("4-2", "5-1") and gold_sim >= 30 and hp_now >= 58 and star2_end_now >= 4
                    ):
                        end_w = 2.3
                    else:
                        end_w = 1.5
                    _record_step(
                        sr_str, stage, round_num, gold_sim, cur_level, cur_xp, hp_now,
                        last_shop_view, cur_board, cur_bench,
                        _repack_sparse_items_map(sim_items_map, tables), opps_view,
                        (ACTION_END_PREP, 0, 0),
                        step_mult=end_w,
                    )

        if board_end:
            prev_board = board_end
            prev_bench = bench_end
        prev_level = lvl_end
        prev_xp_cur = xp_cur_end
        prev_hp = hp_now

    if out_samples:
        stats["matches_reconstructed"] += 1
    return archetype, out_samples, stats


def _reconstruct_chunk_v5(
    args: tuple[list[tuple[str, str, int]], int, int, float, float, float, float, int],
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]],
    list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]],
    Counter,
]:
    (
        entries,
        std_cap,
        reroll_cap,
        upg_w,
        vert_w,
        craft_w,
        roll_w,
        seed,
    ) = args
    rng = random.Random(seed)
    order = list(entries)
    rng.shuffle(order)

    std_samples: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    reroll_samples: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    agg_stats: Counter = Counter()

    for fp, tier, real_pl in order:
        if len(std_samples) >= std_cap and len(reroll_samples) >= reroll_cap:
            break
        arch, samples, st = _reconstruct_match_8actions_v5(
            fp,
            tier,
            real_pl,
            upgrade_replace_weight=upg_w,
            vertical_trait_weight=vert_w,
            craft_item_weight=craft_w,
            rolldown_refresh_weight=roll_w,
        )
        agg_stats.update(st)
        if not samples:
            continue
        if arch == "reroll_3star":
            if len(reroll_samples) < reroll_cap:
                reroll_samples.extend(samples)
        elif arch == "standard_45":
            if len(std_samples) < std_cap:
                std_samples.extend(samples)

    return std_samples[:std_cap], reroll_samples[:reroll_cap], agg_stats


def build_human_macro_v5_8action_dataset(
    pack_dir: str | Path,
    lobby_index_path: str | Path,
    out_dir: str | Path,
    *,
    peer_pool_path: Optional[str | Path] = None,
    target_samples: int = 380_000,
    standard_fraction: float = 0.75,
    upgrade_replace_weight: float = 2.5,
    vertical_trait_weight: float = 2.5,
    craft_item_weight: float = 2.5,
    rolldown_refresh_weight: float = 1.5,
    num_workers: int = 12,
    seed: int = 20275,
) -> dict[str, Any]:
    """Reconstructs the 380,000-step full 8-action (+ orb) Top-4 corpus strictly from train-split lobbies."""
    t0 = time.perf_counter()
    pack_path = Path(pack_dir)
    idx_path = Path(lobby_index_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    peer_pool_str = str(peer_pool_path) if peer_pool_path is not None else ""

    assert idx_path.is_file(), f"Missing lobby_split_index_v5.json: {idx_path}"
    lobby_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    files_map = lobby_idx.get("files") or {}

    val_lobbies: set[str] = set()
    holdout_lobbies: set[str] = set()
    train_lobbies_used: set[str] = set()
    train_top4_entries: list[tuple[str, str, int]] = []

    for fp_str, meta in files_map.items():
        sp = str(meta.get("split") or "")
        lid = str(meta.get("riot_lobby_id") or "")
        if sp == "val":
            val_lobbies.add(lid)
            continue
        if sp == "holdout_test":
            holdout_lobbies.add(lid)
            continue
        if sp != "train":
            continue
        rpl = meta.get("real_placement")
        if rpl is None:
            continue
        rpl_i = int(rpl)
        if 1 <= rpl_i <= 4 and Path(fp_str).is_file():
            train_lobbies_used.add(lid)
            train_top4_entries.append((fp_str, str(meta.get("tier") or "DIAMOND"), rpl_i))

    overlap_val = len(train_lobbies_used & val_lobbies)
    overlap_holdout = len(train_lobbies_used & holdout_lobbies)
    if overlap_val != 0 or overlap_holdout != 0:
        raise RuntimeError(
            f"Lobby leakage detected! overlap_val={overlap_val}, overlap_holdout={overlap_holdout}"
        )

    rng = random.Random(seed)
    rng.shuffle(train_top4_entries)
    train_top4_entries.sort(key=lambda x: (-TIER_WEIGHTS.get(x[1], 1.0), x[2]))

    target_std = int(round(int(target_samples) * float(standard_fraction)))
    target_reroll = max(0, int(target_samples) - target_std)

    workers = max(1, min(int(num_workers), os.cpu_count() or 1, max(1, len(train_top4_entries))))
    chunks = [train_top4_entries[i::workers] for i in range(workers)]
    std_cap_w = int(target_std // workers) + 4096
    reroll_cap_w = int(target_reroll // workers) + 4096

    if workers == 1:
        _init_worker(str(pack_path), peer_pool_str)
        results = [
            _reconstruct_chunk_v5(
                (
                    chunks[0],
                    std_cap_w,
                    reroll_cap_w,
                    upgrade_replace_weight,
                    vertical_trait_weight,
                    craft_item_weight,
                    rolldown_refresh_weight,
                    seed,
                )
            )
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(pack_path), peer_pool_str),
        ) as ex:
            results = list(
                ex.map(
                    _reconstruct_chunk_v5,
                    [
                        (
                            chunks[i],
                            std_cap_w,
                            reroll_cap_w,
                            upgrade_replace_weight,
                            vertical_trait_weight,
                            craft_item_weight,
                            rolldown_refresh_weight,
                            seed + i * 131,
                        )
                        for i in range(workers)
                    ],
                )
            )

    std_all: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    reroll_all: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, int, int]] = []
    agg_stats: Counter = Counter()
    for s_sub, r_sub, st_c in results:
        std_all.extend(s_sub)
        reroll_all.extend(r_sub)
        agg_stats.update(st_c)

    rng.shuffle(std_all)
    rng.shuffle(reroll_all)

    if len(reroll_all) < target_reroll and reroll_all:
        # Top up cleanly by oversampling reroll_all if raw pool had fewer than 95k reroll steps
        need = target_reroll - len(reroll_all)
        reroll_all.extend([reroll_all[i % len(reroll_all)] for i in range(need)])
    else:
        reroll_all = reroll_all[:target_reroll]

    if len(std_all) < target_std and std_all:
        need_s = target_std - len(std_all)
        std_all.extend([std_all[i % len(std_all)] for i in range(need_s)])
    else:
        std_all = std_all[:target_std]

    actual_std = len(std_all)
    actual_reroll = len(reroll_all)
    all_samples = std_all + reroll_all
    rng.shuffle(all_samples)

    n = len(all_samples)
    obs_fp16 = np.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=np.float16)
    mask_packed = np.empty((n, ACTION_MASK_LEN // 8), dtype=np.uint8)
    actions = np.empty((n, 3), dtype=np.uint8)
    weights = np.empty((n,), dtype=np.float32)
    stages = np.empty((n,), dtype=np.uint8)
    placements = np.empty((n,), dtype=np.uint8)

    act_counts: Counter = Counter()
    stage_counts: Counter = Counter()
    place_counts: Counter = Counter()
    for i, (ob, mp, act, w, stg, pl) in enumerate(all_samples):
        obs_fp16[i] = ob
        mask_packed[i] = mp
        actions[i] = act
        weights[i] = w
        stages[i] = stg
        placements[i] = pl
        act_counts[act[0]] += 1
        stage_counts[stg] += 1
        place_counts[pl] += 1

    npz_path = out_path / "human_macro_top4_v5_8action.npz"
    summary_path = out_path / "human_macro_top4_v5_8action_summary.json"
    np.savez(
        npz_path,
        obs_fp16=obs_fp16,
        mask_packed=mask_packed,
        actions=actions,
        weights=weights,
        stages=stages,
        placements=placements,
    )

    act_names = {
        ACTION_BUY_SHOP: "BuyShop",
        ACTION_REFRESH_SHOP: "RefreshShop",
        ACTION_BUY_XP: "BuyXp",
        ACTION_PICK_MODAL: "PickModalChoice",
        ACTION_TOGGLE_LOCK: "ToggleShopLock",
        ACTION_SELL_SLOT: "SellSlot",
        ACTION_MOVE_OR_SWAP: "MoveOrSwapUnit",
        ACTION_APPLY_ITEM: "ApplyItemOrConsumable",
        ACTION_COLLECT_ORB: "CollectLootOrb",
        ACTION_END_PREP: "EndPrepPhase",
    }
    summary = {
        "schema_version": 2,
        "npz_path": str(npz_path),
        "npz_bytes": npz_path.stat().st_size,
        "pack_dir": str(pack_path),
        "lobby_index_path": str(idx_path),
        "zero_val_holdout_lobby_overlap": True,
        "train_top4_replays_available": len(train_top4_entries),
        "distinct_train_lobbies_available": len(train_lobbies_used),
        "matches_reconstructed": int(agg_stats["matches_reconstructed"]),
        "total_samples": n,
        "standard_45_samples": actual_std,
        "reroll_3star_samples": actual_reroll,
        "standard_45_fraction": round(actual_std / max(1, n), 4),
        "reroll_3star_fraction": round(actual_reroll / max(1, n), 4),
        "keyframe_boosted_steps": int(agg_stats["keyframe_boosted_steps"]),
        "filtered_offcomp_highcost_buy": int(agg_stats["filtered_offcomp_highcost_buy"]),
        "illegal_rejected": int(agg_stats["illegal_rejected"]),
        "weights_summary": {
            "UpgradeReplace": upgrade_replace_weight,
            "VerticalTrait468": vertical_trait_weight,
            "CraftCompletedItem": craft_item_weight,
            "RolldownRefresh5Plus": rolldown_refresh_weight,
            "mean_sample_weight": round(float(weights.mean()), 4) if n > 0 else 0.0,
            "max_sample_weight": round(float(weights.max()), 4) if n > 0 else 0.0,
        },
        "action_counts": {act_names.get(k, str(k)): int(v) for k, v in sorted(act_counts.items())},
        "action_fractions": {
            act_names.get(k, str(k)): round(v / max(1, n), 4) for k, v in sorted(act_counts.items())
        },
        "stage_counts": {str(k): int(v) for k, v in sorted(stage_counts.items())},
        "placement_counts": {str(k): int(v) for k, v in sorted(place_counts.items())},
        "heuristic_teacher_samples": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Reconstruct Top-4 Diamond+ macro/full-action BC dataset.")
    ap.add_argument("--v5-8action", action="store_true", help="Build M1 380k-step full 8-action v5 corpus.")
    ap.add_argument("--raw-dir", default=r"E:\TFT\data\metatft_positions\raw")
    ap.add_argument("--pack-dir", default=r"E:\TFT\data\s19_live_v5")
    ap.add_argument(
        "--lobby-index-path",
        default=r"E:\TFT\data\m5_artifacts\gpu_train\runs\s19_28m_live_v5\peer_pools_v5\lobby_split_index_v5.json",
    )
    ap.add_argument(
        "--out-dir",
        default=r"E:\TFT\data\m5_artifacts\gpu_train\runs\s19_28m_live_v5\human_macro_v5_8action",
    )
    ap.add_argument(
        "--peer-pool-path",
        default=r"E:\TFT\data\m5_artifacts\gpu_train\runs\s19_28m_live_v5\peer_pools_v5\stratified_diamond_plus_train_pool.json",
    )
    ap.add_argument("--max-placement", type=int, default=4)
    ap.add_argument("--target-samples", type=int, default=380_000)
    ap.add_argument("--standard-fraction", type=float, default=0.75)
    ap.add_argument("--upgrade-replace-weight", type=float, default=2.5)
    ap.add_argument("--vertical-trait-weight", type=float, default=2.5)
    ap.add_argument("--craft-item-weight", type=float, default=2.5)
    ap.add_argument("--rolldown-refresh-weight", type=float, default=1.5)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.v5_8action:
        res = build_human_macro_v5_8action_dataset(
            args.pack_dir,
            args.lobby_index_path,
            args.out_dir,
            peer_pool_path=args.peer_pool_path,
            target_samples=args.target_samples,
            standard_fraction=args.standard_fraction,
            upgrade_replace_weight=args.upgrade_replace_weight,
            vertical_trait_weight=args.vertical_trait_weight,
            craft_item_weight=args.craft_item_weight,
            rolldown_refresh_weight=args.rolldown_refresh_weight,
            num_workers=args.workers,
        )
    else:
        res = build_human_macro_dataset(
            args.raw_dir,
            args.pack_dir,
            args.out_dir,
            peer_pool_path=args.peer_pool_path,
            max_placement=args.max_placement,
            target_samples=args.target_samples,
            val_fraction=args.val_fraction,
            num_workers=args.workers,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
