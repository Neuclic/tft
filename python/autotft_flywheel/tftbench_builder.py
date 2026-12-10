"""Deterministic TFTBench 1,000-Case Grounded Tactical Benchmark Builder & Validator.

Generates `data/tftbench/tftbench_s19_v1.json` conforming 100% to
`crates/tft-schema/src/bench.rs` (`TftBenchSuite`, `TftBenchCase`,
`TftBenchCategory`, `TftBenchPayload` tagged with `"kind"`).

Exact category balance (200 x 5 = 1,000 cases), strictly grounded in S19 `19.1b`:
1. `WinratePrediction` (200): Diverse Stages 2-6 matchups labeled via live
   `tft_py.simulate_batch` (>= 256 seeds per case).
2. `Positioning` (200): 4-board positioning puzzles evaluated on identical CRN
   seeds (>= 128 seeds per board) via live `tft_py.simulate_batch`, strictly
   filtered for real tactical spread (`max_wr - min_wr >= 0.06`).
3. `EconomyRollLevel` (200): Macro economy & tempo decisions (Stages 2-1..5-2).
4. `AugmentChoice` (200): Real S19 same-tier 3-choice augment dilemmas (2-1/3-2/4-2).
5. `ItemCraft` (200): Real S19 component slams verified against `items.json`
   recipes, BiS role affinity, emblem breakpoints, and unique-item legality.

Runnable as:
    python -m autotft_flywheel.tftbench_builder \
        --data-dir E:\\TFT\\data\\s19_19.1b \
        --out E:\\TFT\\data\\tftbench\\tftbench_s19_v1.json
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .g5_calibrator import import_tft_py

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TFTBENCH_SCHEMA_VERSION = 1
TFTBENCH_CATEGORIES: tuple[str, ...] = (
    "WinratePrediction",
    "Positioning",
    "EconomyRollLevel",
    "AugmentChoice",
    "ItemCraft",
)
CASES_PER_CATEGORY = 200
TOTAL_TFTBENCH_CASES = CASES_PER_CATEGORY * len(TFTBENCH_CATEGORIES)  # 1000
DEFAULT_BUILDER_SEED = 19102026

# Canonical economy decision actions
ECONOMY_ALL_ACTIONS: tuple[str, ...] = (
    "hold_for_interest",
    "sell_bench_for_interest",
    "level_up",
    "slow_roll_above_50",
    "roll_to_stabilize",
    "all_in_roll",
)

# Role-based S19 item affinity sets (all validated against items.json at load)
AD_CARRY_ITEMS: tuple[str, ...] = (
    "TFT_Item_InfinityEdge",
    "TFT_Item_LastWhisper",
    "TFT_Item_GuinsoosRageblade",
    "TFT_Item_Deathblade",
    "TFT_Item_GiantSlayer",
    "TFT_Item_RedBuff",
    "TFT_Item_RunaansHurricane",
    "TFT_Item_Guardbreaker",
    "TFT_Item_Quicksilver",
    "TFT_Item_HandOfJustice",
)

AP_CARRY_ITEMS: tuple[str, ...] = (
    "TFT_Item_BlueBuff",
    "TFT_Item_SpearOfShojin",
    "TFT_Item_JeweledGauntlet",
    "TFT_Item_RabadonsDeathcap",
    "TFT_Item_ArchangelsStaff",
    "TFT_Item_NashorsTooth",
    "TFT_Item_HextechGunblade",
    "TFT_Item_StatikkShiv",
    "TFT_Item_Morellonomicon",
    "TFT_Item_AdaptiveHelm",
)

TANK_ITEMS: tuple[str, ...] = (
    "TFT_Item_WarmogsArmor",
    "TFT_Item_GargoyleStoneplate",
    "TFT_Item_Crownguard",
    "TFT_Item_BrambleVest",
    "TFT_Item_DragonsClaw",
    "TFT_Item_SunfireCape",
    "TFT_Item_IonicSpark",
    "TFT_Item_Evenshroud",
    "TFT_Item_Redemption",
    "TFT_Item_ProtectorsVow",
    "TFT_Item_SteadfastHeart",
)

FIGHTER_ITEMS: tuple[str, ...] = (
    "TFT_Item_Bloodthirster",
    "TFT_Item_TitansResolve",
    "TFT_Item_SteraksGage",
    "TFT_Item_EdgeOfNight",
    "TFT_Item_HandOfJustice",
    "TFT_Item_Quicksilver",
)

ASSASSIN_ITEMS: tuple[str, ...] = (
    "TFT_Item_InfinityEdge",
    "TFT_Item_EdgeOfNight",
    "TFT_Item_HandOfJustice",
    "TFT_Item_Bloodthirster",
    "TFT_Item_JeweledGauntlet",
    "TFT_Item_Guardbreaker",
    "TFT_Item_TitansResolve",
)

RADIANT_BY_ROLE: dict[str, tuple[str, ...]] = {
    "Marksman": ("TFT_Item_Radiant_Deathblade",),
    "Caster": ("TFT_Item_Radiant_RabadonsDeathcap",),
    "Tank": ("TFT_Item_Radiant_Crownguard", "TFT_Item_Radiant_SunfireCape"),
    "Fighter": ("TFT_Item_Radiant_Bloodthirster",),
    "Assassin": ("TFT_Item_Radiant_Bloodthirster", "TFT_Item_Radiant_Deathblade"),
    "Specialist": ("TFT_Item_Radiant_RabadonsDeathcap", "TFT_Item_Radiant_Crownguard"),
}

ARTIFACT_BY_ROLE: dict[str, tuple[str, ...]] = {
    "Caster": ("TFT_Item_Artifact_BlightedJewel", "TFT_Item_Artifact_ZhonyasParadox"),
    "Fighter": ("TFT_Item_Artifact_DeathsDefiance", "TFT_Item_Artifact_SilvermereDawn"),
    "Assassin": ("TFT_Item_Artifact_DeathsDefiance",),
    "Tank": ("TFT_Item_Artifact_Hullcrusher",),
    "Marksman": ("TFT_Item_Artifact_ZhonyasParadox",),
    "Specialist": ("TFT_Item_Artifact_BlightedJewel",),
}

# Emblem trait mapping
EMBLEM_TRAIT_MAP: dict[str, str] = {
    "TFT19_Item_KDAEmblemItem": "KDA",
    "TFT19_Item_PentakillEmblemItem": "Pentakill",
    "TFT19_Item_TrueDamageEmblemItem": "TrueDamage",
    "TFT19_Item_HeartsteelEmblemItem": "Heartsteel",
}

# Canonical S19 team compositions (all verified against champions.json)
S19_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "name": "KDA_Arcanist",
        "traits": ("KDA", "Arcanist", "Frontman"),
        "frontline": ("TFT19_Lillia", "TFT19_Neeko", "TFT19_Garen", "TFT19_Ekko"),
        "backline": ("TFT19_Seraphine", "TFT19_KaiSa", "TFT19_Ahri", "TFT19_Ziggs"),
        "flex": ("TFT19_Evelynn", "TFT19_AkaliKDA", "TFT19_Annie"),
    },
    {
        "name": "Pentakill_Slayer",
        "traits": ("Pentakill", "Slayer", "Frontman"),
        "frontline": ("TFT19_Olaf", "TFT19_Gnar", "TFT19_Mordekaiser", "TFT19_Yorick"),
        "backline": ("TFT19_Kayle", "TFT19_Karthus"),
        "flex": ("TFT19_Viego", "TFT19_Jax", "TFT19_Alistar"),
    },
    {
        "name": "TrueDamage_Trickshot",
        "traits": ("TrueDamage", "Trickshot", "Bodyguard"),
        "frontline": ("TFT19_Ekko", "TFT19_Kennen", "TFT19_Amumu", "TFT19_Thresh"),
        "backline": ("TFT19_Senna", "TFT19_Varus", "TFT19_Vayne", "TFT19_Xayah"),
        "flex": ("TFT19_Qiyana", "TFT19_AkaliTD", "TFT19_Samira"),
    },
    {
        "name": "Heartsteel_Juggernaut",
        "traits": ("Heartsteel", "Juggernaut", "Hitmaker"),
        "frontline": ("TFT19_Sett", "TFT19_KSante", "TFT19_Gragas", "TFT19_Illaoi"),
        "backline": ("TFT19_Ezreal", "TFT19_Alune", "TFT19_MissFortune", "TFT19_Jinx"),
        "flex": ("TFT19_Kayn", "TFT19_Rakan", "TFT19_Wukong"),
    },
    {
        "name": "Country_Frontman",
        "traits": ("Country", "Frontman", "Arcanist"),
        "frontline": ("TFT19_Braum", "TFT19_Alistar", "TFT19_Garen", "TFT19_Kobuko"),
        "backline": ("TFT19_Swain", "TFT19_Ahri", "TFT19_Annie", "TFT19_Lux"),
        "flex": ("TFT19_Katarina", "TFT19_Neeko", "TFT19_Mordekaiser"),
    },
    {
        "name": "IonicSpark_Bodyguard",
        "traits": ("IonicSpark", "Bodyguard", "Hitmaker"),
        "frontline": ("TFT19_Kennen", "TFT19_Tibbers", "TFT19_Taric", "TFT19_Thresh"),
        "backline": ("TFT19_Annie", "TFT19_Jinx", "TFT19_Tristana", "TFT19_Jhin"),
        "flex": ("TFT19_Amumu", "TFT19_KSante", "TFT19_Ekko"),
    },
    {
        "name": "Classical_Hitmaker",
        "traits": ("Classical", "Hitmaker", "Bodyguard"),
        "frontline": ("TFT19_Amumu", "TFT19_Thresh", "TFT19_Taric", "TFT19_Garen"),
        "backline": ("TFT19_Varus", "TFT19_Samira", "TFT19_Jhin", "TFT19_MissFortune"),
        "flex": ("TFT19_Tristana", "TFT19_KaiSa", "TFT19_Ezreal"),
    },
    {
        "name": "Hyperpop_Prodigy",
        "traits": ("Hyperpop", "Prodigy", "Arcanist"),
        "frontline": ("TFT19_Kobuko", "TFT19_Lillia", "TFT19_Neeko", "TFT19_Braum"),
        "backline": ("TFT19_Ziggs", "TFT19_Lulu", "TFT19_Tristana", "TFT19_Malzahar"),
        "flex": ("TFT19_Zoe", "TFT19_Alune", "TFT19_Sona"),
    },
    {
        "name": "BeachPop_Renegade",
        "traits": ("BeachPop", "Renegade", "Swiftstriker"),
        "frontline": ("TFT19_Renekton", "TFT19_Illaoi", "TFT19_Wukong", "TFT19_Yorick"),
        "backline": ("TFT19_Zoe", "TFT19_Ashe", "TFT19_Draven", "TFT19_Kayle"),
        "flex": ("TFT19_Pyke", "TFT19_Elise", "TFT19_Smeech", "TFT19_Evelynn"),
    },
    {
        "name": "EDM_Choreographer",
        "traits": ("EDM", "Choreographer", "Juggernaut"),
        "frontline": ("TFT19_Jax", "TFT19_Gragas", "TFT19_Sett", "TFT19_Wukong"),
        "backline": ("TFT19_Lux", "TFT19_Seraphine", "TFT19_Bard", "TFT19_Sona"),
        "flex": ("TFT19_Zed", "TFT19_Qiyana", "TFT19_AkaliTD", "TFT19_Rakan"),
    },
    {
        "name": "EightBit_Hitmaker",
        "traits": ("EightBit", "Hitmaker", "Frontman"),
        "frontline": ("TFT19_Garen", "TFT19_Braum", "TFT19_Alistar", "TFT19_Mordekaiser"),
        "backline": ("TFT19_MissFortune", "TFT19_Ezreal", "TFT19_KaiSa", "TFT19_Jinx"),
        "flex": ("TFT19_Tristana", "TFT19_Jhin", "TFT19_Kobuko"),
    },
    {
        "name": "GuFeng_Rock_Jazz",
        "traits": ("GuFeng", "Rock", "Jazz"),
        "frontline": ("TFT19_Wukong", "TFT19_Taric", "TFT19_Braum", "TFT19_Illaoi"),
        "backline": ("TFT19_Draven", "TFT19_Vayne", "TFT19_Xayah", "TFT19_Bard"),
        "flex": ("TFT19_Elise", "TFT19_Smeech", "TFT19_Rakan"),
    },
)


# ---------------------------------------------------------------------------
# S19 DataPack Context
# ---------------------------------------------------------------------------


@dataclass
class S19PackContext:
    """In-memory index of `data/s19_19.1b` used for grounded case construction & validation."""

    data_dir: Path
    set_id: str
    patch: str
    manifest: dict[str, Any]
    champions: list[dict[str, Any]]
    items: list[dict[str, Any]]
    traits: list[dict[str, Any]]
    augments: list[dict[str, Any]]
    macro_rules: dict[str, Any]

    champions_by_id: dict[str, dict[str, Any]] = field(init=False)
    items_by_id: dict[str, dict[str, Any]] = field(init=False)
    traits_by_id: dict[str, dict[str, Any]] = field(init=False)
    augments_by_id: dict[str, dict[str, Any]] = field(init=False)

    champions_by_cost: dict[int, list[str]] = field(init=False)
    champions_by_role: dict[str, list[str]] = field(init=False)
    champions_by_trait: dict[str, list[str]] = field(init=False)

    component_ids: list[str] = field(init=False)
    completed_ids: list[str] = field(init=False)
    emblem_ids: list[str] = field(init=False)
    unique_item_ids: set[str] = field(init=False)
    recipe_to_item: dict[tuple[str, str], str] = field(init=False)
    item_to_recipe: dict[str, tuple[str, str]] = field(init=False)

    augments_by_tier: dict[str, list[str]] = field(init=False)
    augments_by_kind: dict[str, list[str]] = field(init=False)
    combat_augment_ids: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.champions_by_id = {c["id"]: c for c in self.champions}
        self.items_by_id = {i["id"]: i for i in self.items}
        self.traits_by_id = {t["id"]: t for t in self.traits}
        self.augments_by_id = {a["id"]: a for a in self.augments}

        self.champions_by_cost = {}
        self.champions_by_role = {}
        self.champions_by_trait = {}
        for c in self.champions:
            cid = c["id"]
            self.champions_by_cost.setdefault(int(c["cost"]), []).append(cid)
            self.champions_by_role.setdefault(str(c["role"]), []).append(cid)
            for tr in c.get("traits", []):
                self.champions_by_trait.setdefault(str(tr), []).append(cid)

        self.component_ids = [i["id"] for i in self.items if i.get("category") == "Component"]
        self.completed_ids = [i["id"] for i in self.items if i.get("category") == "Completed"]
        self.emblem_ids = [i["id"] for i in self.items if i.get("category") == "Emblem"]
        self.unique_item_ids = {i["id"] for i in self.items if bool(i.get("unique", False))}
        self.recipe_to_item = {}
        self.item_to_recipe = {}
        for it in self.items:
            rec = it.get("recipe")
            if isinstance(rec, list) and len(rec) == 2:
                key = (str(rec[0]), str(rec[1]))
                canon = tuple(sorted(key))
                self.recipe_to_item[canon] = it["id"]
                self.item_to_recipe[it["id"]] = (str(rec[0]), str(rec[1]))

        self.augments_by_tier = {}
        self.augments_by_kind = {}
        for a in self.augments:
            aid = a["id"]
            self.augments_by_tier.setdefault(str(a["tier"]), []).append(aid)
            self.augments_by_kind.setdefault(str(a["kind"]), []).append(aid)
        self.combat_augment_ids = list(self.augments_by_kind.get("Combat", []))

    @classmethod
    def load(cls, data_dir: str | Path) -> "S19PackContext":
        root = Path(data_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        champions = json.loads((root / "champions.json").read_text(encoding="utf-8"))
        items = json.loads((root / "items.json").read_text(encoding="utf-8"))
        ta = json.loads((root / "traits_and_augments.json").read_text(encoding="utf-8"))
        macro_rules = json.loads((root / "macro_rules.json").read_text(encoding="utf-8"))
        return cls(
            data_dir=root,
            set_id=str(manifest["set_id"]),
            patch=str(manifest["patch"]),
            manifest=manifest,
            champions=champions,
            items=items,
            traits=list(ta.get("traits", [])),
            augments=list(ta.get("augments", [])),
            macro_rules=macro_rules,
        )

    def role_of(self, champion_id: str) -> str:
        return str(self.champions_by_id[champion_id]["role"])

    def cost_of(self, champion_id: str) -> int:
        return int(self.champions_by_id[champion_id]["cost"])

    def range_of(self, champion_id: str) -> int:
        return int(self.champions_by_id[champion_id]["stats"]["range_hex"])

    def traits_of(self, champion_id: str) -> list[str]:
        return list(self.champions_by_id[champion_id].get("traits", []))

    def is_unique_item(self, item_id: str) -> bool:
        return item_id in self.unique_item_ids

    def lookup_recipe(self, comp_a: str, comp_b: str) -> Optional[str]:
        return self.recipe_to_item.get(tuple(sorted((comp_a, comp_b))))

    def pick_items_for_unit(
        self,
        champion_id: str,
        count: int,
        rng: random.Random,
        allow_radiant: bool = False,
        allow_artifact: bool = False,
        allow_components: bool = False,
    ) -> list[str]:
        if count <= 0:
            return []
        role = self.role_of(champion_id)
        pool: list[str]
        if allow_components:
            pool = list(self.component_ids)
        elif role == "Marksman":
            pool = list(AD_CARRY_ITEMS)
        elif role in ("Caster", "Specialist"):
            pool = list(AP_CARRY_ITEMS)
        elif role == "Tank":
            pool = list(TANK_ITEMS)
        elif role == "Fighter":
            pool = list(FIGHTER_ITEMS)
        else:
            pool = list(ASSASSIN_ITEMS)

        chosen: list[str] = []
        if allow_radiant and count >= 2 and rng.random() < 0.25:
            rad = rng.choice(RADIANT_BY_ROLE.get(role, ("TFT_Item_Radiant_Crownguard",)))
            if rad in self.items_by_id:
                chosen.append(rad)
        elif allow_artifact and count >= 2 and rng.random() < 0.20:
            art = rng.choice(ARTIFACT_BY_ROLE.get(role, ("TFT_Item_Artifact_BlightedJewel",)))
            if art in self.items_by_id:
                chosen.append(art)

        candidates = [it for it in pool if it in self.items_by_id]
        rng.shuffle(candidates)
        for it in candidates:
            if len(chosen) >= count:
                break
            if self.is_unique_item(it) and it in chosen:
                continue
            chosen.append(it)
        return chosen[:3]


# ---------------------------------------------------------------------------
# Board / Matchup Construction Helpers
# ---------------------------------------------------------------------------


def _place_units_cleanly(
    ctx: S19PackContext,
    unit_specs: list[dict[str, Any]],
    rng: random.Random,
    *,
    carry_side: str = "random",
    frontline_style: str = "spread",
) -> list[dict[str, Any]]:
    """Places units onto legal player-local (row 0..3, col 0..6) hexes with zero collisions."""
    front_units: list[dict[str, Any]] = []
    mid_units: list[dict[str, Any]] = []
    back_units: list[dict[str, Any]] = []

    for spec in unit_specs:
        cid = spec["champion_id"]
        role = ctx.role_of(cid)
        rng_hex = ctx.range_of(cid)
        if role == "Tank" or (role == "Fighter" and rng_hex <= 1):
            front_units.append(spec)
        elif role == "Assassin":
            mid_units.append(spec)
        elif rng_hex >= 3:
            back_units.append(spec)
        else:
            mid_units.append(spec)

    used: set[tuple[int, int]] = set()
    placed: list[dict[str, Any]] = []

    def alloc(preferred: Sequence[tuple[int, int]]) -> tuple[int, int]:
        for rc in preferred:
            if rc not in used and 0 <= rc[0] <= 3 and 0 <= rc[1] <= 6:
                used.add(rc)
                return rc
        for r in range(4):
            for c in range(7):
                if (r, c) not in used:
                    used.add((r, c))
                    return (r, c)
        raise RuntimeError("No free tiles left on 4x7 Blue half")

    if frontline_style == "solo_center":
        front_order = [(0, 3), (1, 2), (1, 4), (0, 2), (0, 4), (0, 1), (0, 5), (0, 0), (0, 6)]
    elif frontline_style == "left":
        front_order = [(0, 1), (0, 2), (0, 0), (0, 3), (1, 1), (1, 2), (0, 4), (0, 5)]
    elif frontline_style == "right":
        front_order = [(0, 5), (0, 4), (0, 6), (0, 3), (1, 5), (1, 4), (0, 2), (0, 1)]
    else:
        front_order = [(0, 2), (0, 4), (0, 1), (0, 5), (0, 3), (0, 0), (0, 6), (1, 2), (1, 4)]

    side = carry_side
    if side == "random":
        side = rng.choice(["left", "right"])
    if side == "left":
        back_order = [(3, 0), (3, 1), (3, 6), (3, 2), (3, 5), (3, 3), (3, 4), (2, 0), (2, 6)]
        mid_order = [(1, 0), (1, 6), (1, 2), (1, 4), (2, 1), (2, 5), (0, 0), (0, 6)]
    else:
        back_order = [(3, 6), (3, 5), (3, 0), (3, 4), (3, 1), (3, 3), (3, 2), (2, 6), (2, 0)]
        mid_order = [(1, 6), (1, 0), (1, 4), (1, 2), (2, 5), (2, 1), (0, 6), (0, 0)]

    # Sort carries by item count & cost so primary carry takes corner
    back_units.sort(
        key=lambda u: (len(u["items"]), ctx.cost_of(u["champion_id"]), u["star"]),
        reverse=True,
    )
    front_units.sort(
        key=lambda u: (len(u["items"]), ctx.cost_of(u["champion_id"]), u["star"]),
        reverse=True,
    )

    for u in front_units:
        r, c = alloc(front_order)
        placed.append(
            {
                "champion_id": u["champion_id"],
                "star": int(u["star"]),
                "row": r,
                "col": c,
                "items": list(u["items"]),
                "permanent_stacks": int(u.get("permanent_stacks", 0)),
                "is_player_local_coords": True,
            }
        )
    for u in back_units:
        r, c = alloc(back_order)
        placed.append(
            {
                "champion_id": u["champion_id"],
                "star": int(u["star"]),
                "row": r,
                "col": c,
                "items": list(u["items"]),
                "permanent_stacks": int(u.get("permanent_stacks", 0)),
                "is_player_local_coords": True,
            }
        )
    for u in mid_units:
        r, c = alloc(mid_order)
        placed.append(
            {
                "champion_id": u["champion_id"],
                "star": int(u["star"]),
                "row": r,
                "col": c,
                "items": list(u["items"]),
                "permanent_stacks": int(u.get("permanent_stacks", 0)),
                "is_player_local_coords": True,
            }
        )
    return placed


def _build_team_from_archetype(
    ctx: S19PackContext,
    archetype: dict[str, Any],
    team_size: int,
    stage: int,
    rng: random.Random,
    *,
    power_bias: int = 0,
    player_name: str = "Team",
    force_assassin: bool = False,
) -> dict[str, Any]:
    """Builds a realistic S19 `TeamSetup` for the given stage and team size."""
    max_cost = {2: 2, 3: 3, 4: 4, 5: 5, 6: 5}.get(stage, 4)

    front_pool = [c for c in archetype["frontline"] if ctx.cost_of(c) <= max_cost]
    back_pool = [c for c in archetype["backline"] if ctx.cost_of(c) <= max_cost]
    flex_pool = [c for c in archetype["flex"] if ctx.cost_of(c) <= max_cost]

    # Ensure enough candidates for small stages
    if len(front_pool) < 2:
        front_pool += [
            c
            for c in ctx.champions_by_role.get("Tank", [])
            if ctx.cost_of(c) <= max_cost and c not in front_pool
        ][:3]
    if len(back_pool) < 2:
        back_pool += [
            c
            for c in (
                ctx.champions_by_role.get("Marksman", [])
                + ctx.champions_by_role.get("Caster", [])
            )
            if ctx.cost_of(c) <= max_cost and c not in back_pool
        ][:3]

    rng.shuffle(front_pool)
    rng.shuffle(back_pool)
    rng.shuffle(flex_pool)

    chosen_ids: list[str] = []
    # Guarantee at least 1 frontline and 1 carry when team_size >= 2
    n_front = max(1, min(len(front_pool), team_size // 2))
    chosen_ids.extend(front_pool[:n_front])

    if force_assassin:
        assassins = [
            c
            for c in ctx.champions_by_role.get("Assassin", [])
            if ctx.cost_of(c) <= max_cost and c not in chosen_ids
        ]
        if assassins:
            chosen_ids.append(rng.choice(assassins))

    for c in back_pool:
        if len(chosen_ids) >= team_size:
            break
        if c not in chosen_ids:
            chosen_ids.append(c)

    for c in flex_pool + front_pool[n_front:]:
        if len(chosen_ids) >= team_size:
            break
        if c not in chosen_ids:
            chosen_ids.append(c)

    # Fallback from any valid S19 champion within cost cap
    if len(chosen_ids) < team_size:
        extras = [
            c["id"]
            for c in ctx.champions
            if int(c["cost"]) <= max_cost and c["id"] not in chosen_ids
        ]
        rng.shuffle(extras)
        chosen_ids.extend(extras[: team_size - len(chosen_ids)])
    chosen_ids = chosen_ids[:team_size]

    # Assign stars based on stage + power_bias (-1 underdog, 0 even, +1 favored)
    unit_specs: list[dict[str, Any]] = []
    item_budget = max(
        0,
        {2: 2, 3: 5, 4: 8, 5: 11, 6: 13}.get(stage, 6) + power_bias * 2 + rng.randint(-1, 1),
    )

    # Sort indices so highest-cost carry and highest-cost tank get items first
    priority_order = sorted(
        range(len(chosen_ids)),
        key=lambda idx: (
            1 if ctx.role_of(chosen_ids[idx]) in ("Marksman", "Caster", "Assassin", "Fighter") else 0,
            ctx.cost_of(chosen_ids[idx]),
        ),
        reverse=True,
    )
    item_counts = [0] * len(chosen_ids)
    rem = item_budget
    for idx in priority_order:
        if rem <= 0:
            break
        give = min(3, rem)
        if stage <= 2:
            give = min(2, rem)
        item_counts[idx] = give
        rem -= give

    for idx, cid in enumerate(chosen_ids):
        cost = ctx.cost_of(cid)
        if stage == 2:
            star = 2 if (rng.random() < (0.35 + 0.15 * power_bias)) else 1
        elif stage == 3:
            star = 2 if (cost <= 2 or rng.random() < (0.55 + 0.15 * power_bias)) else 1
        elif stage == 4:
            if cost <= 2 and power_bias > 0 and rng.random() < 0.25:
                star = 3
            elif cost <= 3 or rng.random() < (0.75 + 0.12 * power_bias):
                star = 2
            else:
                star = 1
        else:
            if cost <= 3 and (power_bias > 0 or rng.random() < 0.20):
                star = 3 if rng.random() < 0.35 else 2
            elif cost == 5 and power_bias < 0 and rng.random() < 0.40:
                star = 1
            else:
                star = 2

        items = ctx.pick_items_for_unit(
            cid,
            item_counts[idx],
            rng,
            allow_radiant=(stage >= 5),
            allow_artifact=(stage >= 4),
            allow_components=(stage == 2 and rng.random() < 0.35),
        )
        unit_specs.append({"champion_id": cid, "star": star, "items": items})

    # Combat augments (0-3 depending on stage)
    n_augs = {2: 1, 3: 2, 4: 3, 5: 3, 6: 3}.get(stage, 2)
    aug_pool = list(ctx.combat_augment_ids)
    rng.shuffle(aug_pool)
    augments = aug_pool[:n_augs]

    placed = _place_units_cleanly(
        ctx,
        unit_specs,
        rng,
        carry_side=rng.choice(["left", "right"]),
        frontline_style=rng.choice(["spread", "solo_center", "left", "right"]),
    )
    return {
        "player_name": player_name,
        "augments": augments,
        "units": placed,
    }


def _simulate_winrate(
    tft_py: Any,
    data_dir: str,
    matchup: dict[str, Any],
    num_runs: int,
    base_seed: int,
) -> tuple[float, int, int, int]:
    """Compiles and simulates a matchup via `tft_py.simulate_batch`, returning `(wr, b, r, d)`."""
    raw = json.dumps(matchup)
    compiled = tft_py.compile_matchup_json(data_dir, raw)
    summary = tft_py.simulate_batch(compiled, num_runs=num_runs, base_seed=base_seed)
    b = int(summary["blue_wins"])
    r = int(summary["red_wins"])
    d = int(summary["draws"])
    tot = max(1, int(summary["total_runs"]))
    return (b / tot, b, r, d)


# ---------------------------------------------------------------------------
# Category 1: WinratePrediction (200 cases, engine-grounded >= 256 seeds)
# ---------------------------------------------------------------------------


def _build_winrate_prediction_cases(
    ctx: S19PackContext,
    tft_py: Any,
    rng: random.Random,
    count: int = CASES_PER_CATEGORY,
    sim_seeds: int = 256,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    stages = [2, 3, 4, 5, 6]
    per_stage = count // len(stages)
    stage_sizes = {
        2: (2, 3, 4),
        3: (4, 5, 6),
        4: (6, 7, 8),
        5: (7, 8),
        6: (8,),
    }
    data_dir_str = str(ctx.data_dir)
    case_idx = 0
    attempt_seed = 410000

    for st_idx, stage in enumerate(stages):
        target_for_stage = per_stage + (1 if st_idx < (count % len(stages)) else 0)
        built_stage = 0
        # Enforce winrate bucket diversity (close fights, favored, underdog)
        close_count = 0
        target_close = int(target_for_stage * 0.45)

        attempts = 0
        while built_stage < target_for_stage and attempts < target_for_stage * 12:
            attempts += 1
            attempt_seed += 137
            team_size = rng.choice(stage_sizes[stage])

            if close_count < target_close:
                # Near-mirror or matched-budget comp for nuanced 0.15..0.85 winrates
                arch_b = rng.choice(S19_ARCHETYPES)
                arch_r = arch_b if rng.random() < 0.45 else rng.choice(S19_ARCHETYPES)
                bias_b, bias_r = 0, 0
            else:
                arch_b = rng.choice(S19_ARCHETYPES)
                arch_r = rng.choice(S19_ARCHETYPES)
                bias_pair = rng.choice([(0, 0), (1, 0), (0, 1), (1, -1), (-1, 1)])
                bias_b, bias_r = bias_pair

            blue_team = _build_team_from_archetype(
                ctx,
                arch_b,
                team_size,
                stage,
                rng,
                power_bias=bias_b,
                player_name=f"Blue {arch_b['name']}",
            )
            red_size = team_size
            if stage >= 4 and rng.random() < 0.15:
                red_size = max(2, min(8, team_size + rng.choice([-1, 1])))
            red_team = _build_team_from_archetype(
                ctx,
                arch_r,
                red_size,
                stage,
                rng,
                power_bias=bias_r,
                player_name=f"Red {arch_r['name']}",
            )

            matchup = {
                "schema_version": 1,
                "name": f"TFTBench WP Stage {stage} {arch_b['name']} vs {arch_r['name']}",
                "description": f"S19 {ctx.patch} Stage {stage} {team_size}v{red_size} tactical strength evaluation.",
                "patch": ctx.patch,
                "seed": attempt_seed,
                "stage": stage,
                "sim_config_overrides": None,
                "blue": blue_team,
                "red": red_team,
            }

            wr, b_wins, r_wins, draws = _simulate_winrate(
                tft_py, data_dir_str, matchup, num_runs=sim_seeds, base_seed=attempt_seed
            )
            # Avoid rare draw-heavy stalemate boards
            if draws / sim_seeds > 0.05:
                continue
            is_close = 0.12 <= wr <= 0.88
            if close_count < target_close and not is_close and attempts < target_for_stage * 8:
                continue
            if is_close:
                close_count += 1

            case_idx += 1
            built_stage += 1
            diff = min(5, max(1, stage - 1 + (1 if 0.30 <= wr <= 0.70 else 0)))
            cases.append(
                {
                    "id": f"wp_{case_idx:03d}",
                    "category": "WinratePrediction",
                    "patch": ctx.patch,
                    "difficulty": diff,
                    "tags": [
                        f"stage_{stage}",
                        f"{team_size}v{red_size}",
                        arch_b["name"].lower(),
                        arch_r["name"].lower(),
                        "close_fight" if is_close else "decisive_fight",
                    ],
                    "prompt": (
                        f"Stage {stage} ({team_size}v{red_size}): Predict Blue's expected combat winrate "
                        f"({arch_b['name']} vs {arch_r['name']}) over 128 seeds within ±0.08 tolerance."
                    ),
                    "payload": {
                        "kind": "WinratePrediction",
                        "matchup": matchup,
                        "num_seeds": 128,
                        "expected_blue_winrate": round(wr, 6),
                        "tolerance": 0.08,
                    },
                    "rationale": (
                        f"Engine-grounded via tft_py.simulate_batch ({sim_seeds} seeds, base_seed={attempt_seed}): "
                        f"Blue {b_wins}/{sim_seeds} ({wr:.3f}), Red {r_wins}/{sim_seeds}, Draws {draws}/{sim_seeds}."
                    ),
                }
            )

    if len(cases) != count:
        raise RuntimeError(f"Expected {count} WinratePrediction cases, built {len(cases)}")
    return cases


# ---------------------------------------------------------------------------
# Category 2: Positioning (200 cases, CRN >= 128 seeds, spread >= 0.06)
# ---------------------------------------------------------------------------


def _reposition_team_layout(
    ctx: S19PackContext,
    base_team: dict[str, Any],
    layout_kind: str,
) -> dict[str, Any]:
    """Creates a legal alternative positioning of the exact same Blue units."""
    team = copy.deepcopy(base_team)
    units = team["units"]

    def is_front(u: dict[str, Any]) -> bool:
        role = ctx.role_of(u["champion_id"])
        return role == "Tank" or (role == "Fighter" and ctx.range_of(u["champion_id"]) <= 1)

    def is_carry(u: dict[str, Any]) -> bool:
        return not is_front(u)

    fronts = [u for u in units if is_front(u)]
    carries = [u for u in units if is_carry(u)]
    fronts.sort(
        key=lambda u: (len(u["items"]), ctx.cost_of(u["champion_id"]), u["star"], u["champion_id"]),
        reverse=True,
    )
    carries.sort(
        key=lambda u: (len(u["items"]), ctx.cost_of(u["champion_id"]), u["star"], u["champion_id"]),
        reverse=True,
    )

    used: set[tuple[int, int]] = set()

    def place_list(lst: list[dict[str, Any]], slots: Sequence[tuple[int, int]]) -> None:
        for u in lst:
            placed = False
            for r, c in slots:
                if (r, c) not in used:
                    u["row"] = r
                    u["col"] = c
                    u["is_player_local_coords"] = True
                    used.add((r, c))
                    placed = True
                    break
            if not placed:
                for r in range(4):
                    for c in range(7):
                        if (r, c) not in used:
                            u["row"] = r
                            u["col"] = c
                            u["is_player_local_coords"] = True
                            used.add((r, c))
                            break
                    else:
                        continue
                    break

    if layout_kind == "carry_left_corner_spread_front":
        place_list(fronts, [(0, 2), (0, 4), (0, 1), (0, 5), (0, 3), (1, 2), (1, 4)])
        place_list(carries, [(3, 0), (3, 1), (3, 6), (3, 2), (2, 0), (3, 5), (3, 3)])
    elif layout_kind == "carry_right_corner_spread_front":
        place_list(fronts, [(0, 4), (0, 2), (0, 5), (0, 1), (0, 3), (1, 4), (1, 2)])
        place_list(carries, [(3, 6), (3, 5), (3, 0), (3, 4), (2, 6), (3, 1), (3, 3)])
    elif layout_kind == "solo_tank_center_carry_left":
        place_list(fronts, [(0, 3), (1, 1), (1, 5), (1, 2), (1, 4), (2, 2), (2, 4)])
        place_list(carries, [(3, 0), (3, 6), (3, 1), (3, 5), (3, 2), (3, 4)])
    elif layout_kind == "solo_tank_center_carry_right":
        place_list(fronts, [(0, 3), (1, 5), (1, 1), (1, 4), (1, 2), (2, 4), (2, 2)])
        place_list(carries, [(3, 6), (3, 0), (3, 5), (3, 1), (3, 4), (3, 2)])
    elif layout_kind == "anti_assassin_pocket_left":
        # Carry at (3,0), wrapped tightly by tank/bait at (2,0), (2,1), (3,1)
        if carries:
            place_list([carries[0]], [(3, 0)])
        place_list(fronts, [(2, 0), (3, 1), (2, 1), (0, 2), (0, 4), (1, 2), (1, 4)])
        place_list(carries[1:], [(3, 2), (3, 6), (2, 2), (3, 5), (3, 3)])
    elif layout_kind == "anti_assassin_pocket_right":
        if carries:
            place_list([carries[0]], [(3, 6)])
        place_list(fronts, [(2, 6), (3, 5), (2, 5), (0, 4), (0, 2), (1, 4), (1, 2)])
        place_list(carries[1:], [(3, 4), (3, 0), (2, 4), (3, 1), (3, 3)])
    elif layout_kind == "exposed_frontline_carry_trap":
        # Deliberately risky/aggressive: carries stepped up to row 0/1, tanks back/off-side
        place_list(carries, [(0, 3), (0, 2), (0, 4), (1, 3), (1, 1), (1, 5)])
        place_list(fronts, [(3, 0), (3, 6), (2, 2), (2, 4), (3, 3), (2, 0), (2, 6)])
    elif layout_kind == "clump_left_wall":
        place_list(fronts, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
        place_list(carries, [(3, 0), (2, 0), (3, 1), (2, 1), (3, 2), (2, 2)])
    elif layout_kind == "clump_right_wall":
        place_list(fronts, [(0, 6), (0, 5), (0, 4), (1, 6), (1, 5), (1, 4)])
        place_list(carries, [(3, 6), (2, 6), (3, 5), (2, 5), (3, 4), (2, 4)])
    elif layout_kind == "split_front_mid_carry":
        place_list(fronts, [(0, 0), (0, 6), (0, 1), (0, 5), (1, 0), (1, 6)])
        place_list(carries, [(3, 3), (3, 2), (3, 4), (2, 3), (3, 1), (3, 5)])
    elif layout_kind == "invert_back_tanks":
        # Inverted board: tanks in row 2-3 to intercept divers, carries in row 1
        place_list(fronts, [(3, 1), (3, 5), (2, 2), (2, 4), (3, 3), (2, 0)])
        place_list(carries, [(1, 0), (1, 6), (0, 1), (0, 5), (1, 3), (0, 3)])
    else:
        # Mirror col -> 6 - col
        for u in units:
            u["col"] = 6 - int(u["col"])
            u["is_player_local_coords"] = True

    return team


def _board_signature(team: dict[str, Any]) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        sorted(
            (str(u["champion_id"]), int(u["star"]), int(u["row"]), int(u["col"]))
            for u in team["units"]
        )
    )


def _build_positioning_cases(
    ctx: S19PackContext,
    tft_py: Any,
    rng: random.Random,
    count: int = CASES_PER_CATEGORY,
    crn_seeds: int = 128,
    min_spread: float = 0.06,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    data_dir_str = str(ctx.data_dir)
    puzzle_themes = (
        (
            "carry_corner_side_switch",
            (
                "carry_left_corner_spread_front",
                "carry_right_corner_spread_front",
                "clump_left_wall",
                "clump_right_wall",
            ),
            False,
        ),
        (
            "anti_assassin_pocket",
            (
                "anti_assassin_pocket_left",
                "anti_assassin_pocket_right",
                "carry_left_corner_spread_front",
                "invert_back_tanks",
            ),
            True,
        ),
        (
            "frontline_shaping_solo_vs_spread",
            (
                "solo_tank_center_carry_left",
                "solo_tank_center_carry_right",
                "carry_left_corner_spread_front",
                "split_front_mid_carry",
            ),
            False,
        ),
        (
            "carry_protection_vs_exposed",
            (
                "carry_left_corner_spread_front",
                "carry_right_corner_spread_front",
                "anti_assassin_pocket_left",
                "exposed_frontline_carry_trap",
            ),
            False,
        ),
    )

    stage_pool = (3, 4, 4, 5, 5, 6)
    seed_cursor = 620000
    attempts = 0
    max_attempts = count * 25

    while len(cases) < count and attempts < max_attempts:
        attempts += 1
        seed_cursor += 193
        theme_name, layouts, enemy_assassin = puzzle_themes[len(cases) % len(puzzle_themes)]
        stage = rng.choice(stage_pool)
        team_size = {3: 4, 4: 5, 5: 6, 6: 6}.get(stage, 5)
        if rng.random() < 0.40:
            team_size = min(7, team_size + 1)

        arch_b = rng.choice(S19_ARCHETYPES)
        arch_r = rng.choice(S19_ARCHETYPES)

        blue_base = _build_team_from_archetype(
            ctx,
            arch_b,
            team_size,
            stage,
            rng,
            power_bias=0,
            player_name=f"Blue {arch_b['name']}",
        )
        red_team = _build_team_from_archetype(
            ctx,
            arch_r,
            team_size,
            stage,
            rng,
            power_bias=0,
            player_name=f"Red {arch_r['name']}",
            force_assassin=enemy_assassin,
        )
        # Bias red team asymmetrically to one side so side-selection truly matters
        red_side_layout = rng.choice(["clump_left_wall", "clump_right_wall", "carry_left_corner_spread_front", "carry_right_corner_spread_front"])
        red_team = _reposition_team_layout(ctx, red_team, red_side_layout)

        # Build 4 distinct candidate Blue boards
        candidates: list[tuple[str, dict[str, Any]]] = []
        seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
        for lk in layouts:
            cand_board = _reposition_team_layout(ctx, blue_base, lk)
            sig = _board_signature(cand_board)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                candidates.append((lk, cand_board))
        if len(candidates) != 4:
            continue

        # Deterministically shuffle candidate order so expected_best_indices are balanced across 0..3
        rng.shuffle(candidates)

        # Evaluate all 4 candidates with IDENTICAL CRN seeds (`base_seed = seed_cursor`)
        wrs: list[float] = []
        bad_draws = False
        for _, cand_board in candidates:
            m_cand = {
                "schema_version": 1,
                "name": f"TFTBench Positioning Probe {len(cases) + 1}",
                "description": f"Positioning candidate evaluation ({theme_name}).",
                "patch": ctx.patch,
                "seed": seed_cursor,
                "stage": stage,
                "sim_config_overrides": None,
                "blue": cand_board,
                "red": red_team,
            }
            wr, _, _, draws = _simulate_winrate(
                tft_py, data_dir_str, m_cand, num_runs=crn_seeds, base_seed=seed_cursor
            )
            if draws / crn_seeds > 0.08:
                bad_draws = True
                break
            wrs.append(wr)

        if bad_draws:
            continue

        max_wr = max(wrs)
        min_wr = min(wrs)
        spread = max_wr - min_wr
        if spread < min_spread:
            continue

        best_indices = [i for i, w in enumerate(wrs) if (max_wr - w) <= 0.02 + 1e-9]
        if not best_indices or len(best_indices) >= 4:
            continue

        case_num = len(cases) + 1
        base_matchup = {
            "schema_version": 1,
            "name": f"TFTBench Positioning #{case_num:03d} ({theme_name})",
            "description": f"S19 {ctx.patch} Stage {stage} {team_size}v{team_size} positioning puzzle ({theme_name}).",
            "patch": ctx.patch,
            "seed": seed_cursor,
            "stage": stage,
            "sim_config_overrides": None,
            "blue": copy.deepcopy(candidates[0][1]),
            "red": red_team,
        }
        diff = 2 if spread >= 0.25 else (3 if spread >= 0.14 else 4)
        if stage >= 5:
            diff = min(5, diff + 1)

        wr_desc = ", ".join(
            f"[{i}:{candidates[i][0]}]={wrs[i]:.3f}" for i in range(4)
        )
        cases.append(
            {
                "id": f"pos_{case_num:03d}",
                "category": "Positioning",
                "patch": ctx.patch,
                "difficulty": diff,
                "tags": [
                    f"stage_{stage}",
                    theme_name,
                    f"{team_size}v{team_size}",
                    "crn_verified",
                ],
                "prompt": (
                    f"Stage {stage} ({theme_name.replace('_', ' ')}): Choose the highest-winrate Blue board "
                    f"layout (indices 0..3) against Red's {arch_r['name']} formation."
                ),
                "payload": {
                    "kind": "Positioning",
                    "base_matchup": base_matchup,
                    "candidate_blue_boards": [c[1] for c in candidates],
                    "expected_best_indices": best_indices,
                    "num_seeds": crn_seeds,
                },
                "rationale": (
                    f"CRN {crn_seeds}-seed winrates (base_seed={seed_cursor}): {wr_desc}; "
                    f"spread={spread:.3f} (>= {min_spread:.2f}); optimal index(es)={best_indices}."
                ),
            }
        )

    if len(cases) != count:
        raise RuntimeError(
            f"Expected {count} Positioning cases with spread>={min_spread}, built {len(cases)} in {attempts} attempts"
        )
    return cases


# ---------------------------------------------------------------------------
# Category 3: EconomyRollLevel (200 cases, 6 S19 macro decision archetypes)
# ---------------------------------------------------------------------------


def _make_eco_options(expected: str, distractors: Sequence[str], rng: random.Random) -> list[str]:
    opts = [expected]
    for d in distractors:
        if d != expected and d not in opts:
            opts.append(d)
        if len(opts) == 4:
            break
    for fallback in ECONOMY_ALL_ACTIONS:
        if len(opts) == 4:
            break
        if fallback not in opts:
            opts.append(fallback)
    rng.shuffle(opts)
    return opts


def _pick_shop(ctx: S19PackContext, level: int, rng: random.Random, force_include: Optional[str] = None) -> list[str]:
    odds = ctx.macro_rules["shop_odds"][str(level)]
    shop: list[str] = []
    if force_include and force_include in ctx.champions_by_id:
        shop.append(force_include)
    while len(shop) < 5:
        roll = rng.random()
        cum = 0.0
        chosen_cost = 1
        for idx, p in enumerate(odds, start=1):
            cum += float(p)
            if roll <= cum:
                chosen_cost = idx
                break
        pool = ctx.champions_by_cost.get(chosen_cost, ctx.champions_by_cost[1])
        shop.append(rng.choice(pool))
    rng.shuffle(shop)
    return shop


def _scale_plan(base_plan: Sequence[tuple[str, int]], count: int) -> list[tuple[str, int]]:
    """Scales a `(kind, base_count)` plan proportionally to sum to `count` exactly."""
    total_base = sum(n for _, n in base_plan)
    if count == total_base:
        return list(base_plan)
    if count <= 0:
        return [(k, 0) for k, _ in base_plan]
    raw = [(k, (n * count) / total_base) for k, n in base_plan]
    floors = [(k, int(v)) for k, v in raw]
    rem = count - sum(n for _, n in floors)
    fracs = sorted(
        range(len(base_plan)),
        key=lambda i: (raw[i][1] - floors[i][1], base_plan[i][1]),
        reverse=True,
    )
    out = list(floors)
    for i in range(rem):
        idx = fracs[i % len(fracs)]
        out[idx] = (out[idx][0], out[idx][1] + 1)
    return out


def _build_economy_cases(
    ctx: S19PackContext,
    rng: random.Random,
    count: int = CASES_PER_CATEGORY,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    xp_table = {int(k): int(v) for k, v in ctx.macro_rules["xp_to_next_level"].items()}

    # 6 balanced archetypes summing to `count` (exact 34/34/34/34/32/32 at count=200)
    archetype_plan = _scale_plan(
        (
            ("interest_breakpoint_hold", 34),
            ("stage_3_2_rolldown_stabilize", 34),
            ("stage_4_2_lvl8_rolldown", 34),
            ("win_streak_tempo_level", 34),
            ("slow_roll_50g_reroll", 32),
            ("emergency_all_in", 32),
        ),
        count,
    )

    case_idx = 0
    for eco_kind, n_cases in archetype_plan:
        for local_i in range(n_cases):
            case_idx += 1
            comp = S19_ARCHETYPES[(case_idx + local_i) % len(S19_ARCHETYPES)]
            comp_pool = [c for c in (comp["frontline"] + comp["backline"] + comp["flex"]) if c in ctx.champions_by_id]

            if eco_kind == "interest_breakpoint_hold":
                # Half hold_for_interest (already at/above breakpoint with healthy HP),
                # half sell_bench_for_interest (1-2g shy of 10/20/30/40/50g with disposable bench)
                stage_round = rng.choice(["2-2", "2-3", "2-5", "2-6", "3-1", "3-3"])
                level = 4 if stage_round.startswith("2-") else 5
                hp = rng.randint(68, 96)
                streak = rng.choice([-2, -1, 0, 1, 2])
                xp_to_next = rng.choice([4, 6, 8, 10]) if level == 4 else rng.choice([12, 16, 18, 20])
                board = [c for c in comp_pool if ctx.cost_of(c) <= 2][:level]
                while len(board) < level:
                    board.append(rng.choice(ctx.champions_by_cost[1]))

                if local_i % 2 == 0:
                    # Exact breakpoint or comfortable 30/40/50g hold
                    gold = rng.choice([20, 21, 30, 31, 40, 42, 50, 51])
                    bench = [rng.choice(board)]  # 1 useful pair piece, no reason to sell
                    shop = _pick_shop(ctx, level, rng)
                    expected = "hold_for_interest"
                    options = _make_eco_options(
                        expected,
                        ["roll_to_stabilize", "all_in_roll", "level_up"],
                        rng,
                    )
                    prompt = (
                        f"Stage {stage_round} (Lvl {level}, {gold}g, {hp} HP, streak {streak:+d}): "
                        f"Healthy board with no urgent bleed. Decide optimal economy play."
                    )
                    rationale = (
                        f"At {stage_round} with {hp} HP and {gold}g already securing +{min(gold // 10, 5)}g "
                        f"interest, rolling or spending XP destroys compounding economy; hold_for_interest is optimal."
                    )
                    tag = "hold_interest"
                    diff = 2
                else:
                    # 1-2g short of breakpoint with non-synergistic bench unit to sell
                    bp = rng.choice([20, 30, 40, 50])
                    gold = bp - rng.choice([1, 2])
                    filler_cost = 1 if (bp - gold) == 1 else 2
                    filler_pool = [c for c in ctx.champions_by_cost[filler_cost] if c not in board]
                    bench = [rng.choice(filler_pool), rng.choice(filler_pool)]
                    shop = _pick_shop(ctx, level, rng)
                    expected = "sell_bench_for_interest"
                    options = _make_eco_options(
                        expected,
                        ["hold_for_interest", "roll_to_stabilize", "level_up"],
                        rng,
                    )
                    prompt = (
                        f"Stage {stage_round} (Lvl {level}, {gold}g, {hp} HP): You are {bp - gold}g short "
                        f"of the {bp}g interest breakpoint while holding disposable off-comp bench units."
                    )
                    rationale = (
                        f"Selling disposable bench units immediately reaches {bp}g (+1g/round compounding "
                        f"interest) at {hp} HP without weakening the active board; sell_bench_for_interest dominates."
                    )
                    tag = "sell_for_interest"
                    diff = 2

            elif eco_kind == "stage_3_2_rolldown_stabilize":
                stage_round = rng.choice(["3-2", "3-2", "3-3", "3-5"])
                level = 6
                hp = rng.randint(36, 56)
                streak = rng.randint(-5, -2)
                gold = rng.randint(30, 46)
                xp_to_next = rng.choice([28, 32, 36])
                low_mid = [c for c in comp_pool if ctx.cost_of(c) <= 3]
                board = (low_mid + ctx.champions_by_cost[2])[:6]
                # 3 pairs on bench screaming for a stabilization roll-down
                p1, p2, p3 = board[0], board[1], board[2]
                bench = [p1, p2, p3, board[3]]
                shop = _pick_shop(ctx, level, rng, force_include=p1)
                expected = "roll_to_stabilize"
                options = _make_eco_options(
                    expected,
                    ["hold_for_interest", "level_up", "slow_roll_above_50"],
                    rng,
                )
                prompt = (
                    f"Stage {stage_round} (Lvl {level}, {gold}g, {hp} HP, streak {streak:+d}): "
                    f"Bleeding HP on a loss streak with 3+ unupgraded core pairs on bench."
                )
                rationale = (
                    f"At {stage_round} Lvl 6 with {hp} HP, {streak} loss streak, and multiple pairs, "
                    f"greeding to 50g risks sub-25 HP by Stage 4; roll_to_stabilize converts pairs into 2* board strength."
                )
                tag = "stage_3_2_stabilize"
                diff = 3

            elif eco_kind == "stage_4_2_lvl8_rolldown":
                stage_round = rng.choice(["4-1", "4-2", "4-2", "4-3"])
                hp = rng.randint(34, 62)
                streak = rng.choice([-3, -2, -1, 0, 1])
                four_costs = [c for c in comp_pool if ctx.cost_of(c) == 4]
                if not four_costs:
                    four_costs = [rng.choice(ctx.champions_by_cost[4])]
                carry4 = four_costs[0]

                if local_i % 2 == 0:
                    # Already Level 8 at 4-2 with 36-54g and unupgraded 4-cost carry pair
                    level = 8
                    gold = rng.randint(34, 52)
                    xp_to_next = rng.choice([68, 72, 76])
                    board = [carry4] + [c for c in comp_pool if c != carry4][:7]
                    while len(board) < 8:
                        board.append(rng.choice(ctx.champions_by_cost[3]))
                    bench = [carry4, board[1], board[2]]
                    shop = _pick_shop(ctx, level, rng, force_include=carry4)
                    expected = "roll_to_stabilize"
                    options = _make_eco_options(
                        expected,
                        ["hold_for_interest", "level_up", "sell_bench_for_interest"],
                        rng,
                    )
                    prompt = (
                        f"Stage {stage_round} (Lvl 8, {gold}g, {hp} HP): Just hit Level 8 on 4-cost carry "
                        f"{carry4} with pairs ready and lobby spiking."
                    )
                    rationale = (
                        f"Stage {stage_round} is the primary 4-cost contested pool spike; rolling at Lvl 8 "
                        f"with {gold}g before opponents deplete {carry4} copies stabilizes Stage 4."
                    )
                    tag = "stage_4_2_lvl8_roll"
                    diff = 3
                else:
                    # Level 7 at 4-2 with 56-72g and only 12-24 XP left to Level 8 -> level_up!
                    level = 7
                    xp_to_next = rng.choice([12, 16, 20, 24])
                    gold = rng.randint(54, 70)
                    board = [c for c in comp_pool if ctx.cost_of(c) <= 4][:7]
                    while len(board) < 7:
                        board.append(rng.choice(ctx.champions_by_cost[3]))
                    bench = [carry4, board[0]]
                    shop = _pick_shop(ctx, level, rng)
                    expected = "level_up"
                    options = _make_eco_options(
                        expected,
                        ["hold_for_interest", "slow_roll_above_50", "all_in_roll"],
                        rng,
                    )
                    prompt = (
                        f"Stage {stage_round} (Lvl 7, {gold}g, {xp_to_next} XP to Lvl 8, {hp} HP): "
                        f"Playing a 4-cost carry line ({carry4}) with plenty of gold for Level 8 transition."
                    )
                    rationale = (
                        f"Level 8 raises 4-cost odds from 10% to 24% while costing only {xp_to_next}g of your "
                        f"{gold}g bank, leaving 30g+ to roll; level_up before rolling is strictly superior."
                    )
                    tag = "stage_4_2_fast8_level"
                    diff = 3

            elif eco_kind == "win_streak_tempo_level":
                # Fast tempo leveling on a win streak (2-1->4, 2-5->5, 3-1->6, 4-5/5-1->9)
                preset = rng.choice(
                    [
                        ("2-1", 3, 4, 14, 22, 100, 1),
                        ("2-5", 4, 4, 24, 34, 92, 4),
                        ("3-1", 5, 12, 40, 56, 86, 5),
                        ("4-5", 8, 28, 66, 82, 78, 5),
                        ("5-1", 8, 20, 58, 76, 74, 6),
                    ]
                )
                stage_round, level, xp_to_next, g_lo, g_hi, hp_base, st_base = preset
                gold = rng.randint(g_lo, g_hi)
                hp = min(100, hp_base + rng.randint(-6, 4))
                streak = st_base + rng.randint(0, 2)
                max_c = min(5, max(2, level - 2))
                board = [c for c in comp_pool if ctx.cost_of(c) <= max_c][:level]
                while len(board) < level:
                    board.append(rng.choice(ctx.champions_by_cost[min(4, max_c)]))
                bench_unit = rng.choice([c for c in comp_pool if c not in board] or ctx.champions_by_cost[min(5, max_c)])
                bench = [bench_unit]
                shop = _pick_shop(ctx, level, rng)
                expected = "level_up"
                options = _make_eco_options(
                    expected,
                    ["hold_for_interest", "roll_to_stabilize", "sell_bench_for_interest"],
                    rng,
                )
                prompt = (
                    f"Stage {stage_round} (Lvl {level}, {gold}g, {xp_to_next} XP to Lvl {level + 1}, "
                    f"{hp} HP, +{streak} win streak): Strong upgraded board with tempo lead."
                )
                rationale = (
                    f"With +{streak} win streak, {hp} HP, and {gold}g (only {xp_to_next}g to hit Lvl {level + 1}), "
                    f"level_up adds a unit + trait spike to protect streak gold and press lobby HP."
                )
                tag = "tempo_fast_level"
                diff = 2 if level <= 5 else 4

            elif eco_kind == "slow_roll_50g_reroll":
                # 1-cost (Lvl 5), 2-cost (Lvl 6), or 3-cost (Lvl 7) slow-roll above 50g
                tier_cfg = rng.choice([(1, 5, "3-1"), (1, 5, "3-2"), (2, 6, "3-5"), (2, 6, "3-6"), (3, 7, "4-1"), (3, 7, "4-2")])
                carry_cost, level, stage_round = tier_cfg
                hp = rng.randint(62, 88)
                gold = rng.randint(54, 68)
                streak = rng.choice([-1, 0, 1, 2, 3])
                xp_to_next = xp_table[level] - rng.choice([0, 4, 8])
                reroll_pool = [c for c in comp_pool if ctx.cost_of(c) == carry_cost]
                if not reroll_pool:
                    reroll_pool = ctx.champions_by_cost[carry_cost]
                carry = rng.choice(reroll_pool)
                board = [carry] + [c for c in comp_pool if c != carry and ctx.cost_of(c) <= carry_cost + 1][: level - 1]
                while len(board) < level:
                    board.append(rng.choice(ctx.champions_by_cost[carry_cost]))
                # 5-6 copies of carry on bench/board (close to 3-star!)
                bench = [carry, carry, carry, carry]
                shop = _pick_shop(ctx, level, rng, force_include=carry)
                expected = "slow_roll_above_50"
                options = _make_eco_options(
                    expected,
                    ["level_up", "all_in_roll", "hold_for_interest"],
                    rng,
                )
                prompt = (
                    f"Stage {stage_round} (Lvl {level}, {gold}g, {hp} HP): Reroll comp with 5+ copies of "
                    f"{carry_cost}-cost carry {carry} at optimal shop odds level."
                )
                rationale = (
                    f"At Lvl {level} with {gold}g (>50g max interest) and {hp} HP, slow_roll_above_50 preserves "
                    f"+5g/round interest while maximizing {carry_cost}-cost shop odds for 3-star {carry}."
                )
                tag = f"slow_roll_{carry_cost}cost"
                diff = 3

            else:
                # emergency_all_in: HP <= 20 in Stage 4-2..5-2
                stage_round = rng.choice(["4-2", "4-5", "4-6", "5-1", "5-2"])
                level = rng.choice([7, 8, 8, 9])
                hp = rng.randint(5, 19)
                streak = rng.randint(-6, -1)
                gold = rng.randint(18, 44)
                xp_to_next = rng.randint(24, xp_table.get(level, 76))
                board = [c for c in comp_pool][:level]
                while len(board) < level:
                    board.append(rng.choice(ctx.champions_by_cost[4]))
                bench = [board[0], board[1], board[2]]
                shop = _pick_shop(ctx, level, rng, force_include=board[0])
                expected = "all_in_roll"
                options = _make_eco_options(
                    expected,
                    ["hold_for_interest", "slow_roll_above_50", "sell_bench_for_interest"],
                    rng,
                )
                prompt = (
                    f"Stage {stage_round} (Lvl {level}, {gold}g, CRITICAL {hp} HP, streak {streak:+d}): "
                    f"One combat loss eliminates you immediately; multiple upgrade pairs sit on bench."
                )
                rationale = (
                    f"At {hp} HP (<=20 HP lethal range) in Stage {stage_round}, unspent gold gives zero "
                    f"value after elimination (Challenger 8th = -80 LP); all_in_roll to 0g is mandatory."
                )
                tag = "emergency_all_in"
                diff = 4

            cases.append(
                {
                    "id": f"eco_{case_idx:03d}",
                    "category": "EconomyRollLevel",
                    "patch": ctx.patch,
                    "difficulty": diff,
                    "tags": [tag, f"stage_{stage_round.split('-')[0]}", comp["name"].lower()],
                    "prompt": prompt,
                    "payload": {
                        "kind": "EconomyRollLevel",
                        "stage_round": stage_round,
                        "gold": int(gold),
                        "level": int(level),
                        "xp_to_next": int(xp_to_next),
                        "hp": int(hp),
                        "streak": int(streak),
                        "shop": shop,
                        "board_summary": board,
                        "bench_summary": bench,
                        "options": options,
                        "expected_action": expected,
                    },
                    "rationale": rationale,
                }
            )

    if len(cases) != count:
        raise RuntimeError(f"Expected {count} EconomyRollLevel cases, built {len(cases)}")
    return cases


# ---------------------------------------------------------------------------
# Category 4: AugmentChoice (200 cases, real S19 same-tier 3-choice dilemmas)
# ---------------------------------------------------------------------------


def _build_augment_choice_cases(
    ctx: S19PackContext,
    rng: random.Random,
    count: int = CASES_PER_CATEGORY,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # Verify all referenced augments exist
    gold_econ = ["TFT19_Augment_RichGetRicher", "TFT19_Augment_TradeSector", "TFT19_Augment_AllThatShimmers"]
    pris_econ = ["TFT19_Augment_LevelUp", "TFT19_Augment_HedgeFund", "TFT19_Augment_PrismaticTicket"]
    gold_combat = [
        "TFT19_Augment_JeweledLotus",
        "TFT19_Augment_CyberneticImplants",
        "TFT19_Augment_CyberneticUplink",
        "TFT19_Augment_Harmacist",
        "TFT19_Augment_TheDrop",
        "TFT19_Augment_UnifiedResistance",
        "TFT19_Augment_KnowYourEnemy",
        "TFT19_Augment_SpiritOfRedemption",
    ]
    pris_combat = [
        "TFT19_Augment_JeweledLotusPrismatic",
        "TFT19_Augment_SoulAwakening",
    ]

    # 5 balanced sub-patterns totaling `count`
    sub_plan = _scale_plan(
        (
            ("trait_emblem_spike", 36),
            ("stage_2_1_econ_compound", 44),
            ("stage_4_2_late_combat", 46),
            ("role_item_synergy_combat", 44),
            ("silver_tactical_utility", 30),
        ),
        count,
    )

    case_idx = 0
    for pattern, n_cases in sub_plan:
        for local_i in range(n_cases):
            case_idx += 1

            if pattern == "trait_emblem_spike":
                stage_round = rng.choice(["3-2", "4-2"])
                if local_i % 2 == 0:
                    # K/DA board -> KDACrest (Gold)
                    kda_champs = list(ctx.champions_by_trait["KDA"])
                    rng.shuffle(kda_champs)
                    board = kda_champs[:4] + ["TFT19_Garen"]
                    if stage_round == "4-2":
                        board.append("TFT19_Ekko")
                    items = ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_WarmogsArmor"]
                    expected = "TFT19_Augment_KDACrest"
                    existing = ["TFT19_Augment_RichGetRicher"] if stage_round == "3-2" else ["TFT19_Augment_RichGetRicher", "TFT19_Augment_TheDrop"]
                    # Distractors: late-stage econ or weak AD-only / conditional augment
                    d_pool = [a for a in ["TFT19_Augment_TradeSector", "TFT19_Augment_AllThatShimmers", "TFT19_Augment_CyberneticImplants", "TFT19_Augment_LastStand"] if a not in existing]
                    distractors = rng.sample(d_pool, 2)
                    rationale = (
                        f"Fielding 4 K/DA units at {stage_round}: TFT19_Augment_KDACrest grants a K/DA Emblem "
                        f"to immediately activate 5 K/DA power spike over off-plan/late econ options."
                    )
                    tag = "kda_crest_spike"
                else:
                    # Pentakill board -> PentakillCrown (Prismatic)
                    pk_champs = list(ctx.champions_by_trait["Pentakill"])
                    rng.shuffle(pk_champs)
                    board = pk_champs[:4] + ["TFT19_Alistar"]
                    if stage_round == "4-2":
                        board.append("TFT19_Jax")
                    items = ["TFT_Item_Bloodthirster", "TFT_Item_TitansResolve", "TFT_Item_GuinsoosRageblade"]
                    expected = "TFT19_Augment_PentakillCrown"
                    existing = ["TFT19_Augment_TradeSector"] if stage_round == "3-2" else ["TFT19_Augment_TradeSector", "TFT19_Augment_Harmacist"]
                    d_pool = [a for a in ["TFT19_Augment_HedgeFund", "TFT19_Augment_PrismaticTicket", "TFT19_Augment_LevelUp"] if a not in existing]
                    distractors = rng.sample(d_pool, 2)
                    rationale = (
                        f"Fielding 4 Pentakill units at {stage_round}: TFT19_Augment_PentakillCrown unlocks "
                        f"5/7 Pentakill breakpoint immediately, outperforming late-stage Prismatic economy."
                    )
                    tag = "pentakill_crown_spike"
                diff = 2

            elif pattern == "stage_2_1_econ_compound":
                stage_round = "2-1"
                existing = []
                # Early board with NO KDA / NO Pentakill units so off-trait emblems are clear traps
                non_kda_pk = [
                    c["id"]
                    for c in ctx.champions
                    if int(c["cost"]) <= 2
                    and "KDA" not in c["traits"]
                    and "Pentakill" not in c["traits"]
                ]
                rng.shuffle(non_kda_pk)
                board = non_kda_pk[:3]
                items = rng.sample(ctx.component_ids[:6], 2)

                if local_i % 2 == 0:
                    # Gold 2-1 Econ vs off-trait KDACrest + LastStand/Ascension (weak at 100 HP 2-1)
                    expected = gold_econ[local_i % len(gold_econ)]
                    distractors = rng.sample(
                        ["TFT19_Augment_KDACrest", "TFT19_Augment_LastStand", "TFT19_Augment_Ascension"],
                        2,
                    )
                    rationale = (
                        f"At Stage 2-1 with 100 HP and an open 3-unit opener, {expected} compounds gold/rolls "
                        f"across 15+ rounds, dominating dead off-trait crests or conditional late-combat augments."
                    )
                    tag = "stage_2_1_gold_econ"
                else:
                    # Prismatic 2-1 Econ vs off-trait PentakillCrown + early single-role combat
                    expected = pris_econ[local_i % len(pris_econ)]
                    distractors = ["TFT19_Augment_PentakillCrown", "TFT19_Augment_HighEndShopping"]
                    rationale = (
                        f"At Stage 2-1 with zero Pentakill units and Level 3-4 shop odds, {expected} snowballs "
                        f"stage economy far harder than an off-trait Pentakill Crown or low-level High End Shopping."
                    )
                    tag = "stage_2_1_prismatic_econ"
                diff = 2

            elif pattern == "stage_4_2_late_combat":
                stage_round = "4-2"
                comp = S19_ARCHETYPES[local_i % len(S19_ARCHETYPES)]
                board = [c for c in (comp["frontline"] + comp["backline"])][:7]
                items = [
                    "TFT_Item_WarmogsArmor",
                    "TFT_Item_GargoyleStoneplate",
                    "TFT_Item_InfinityEdge",
                    "TFT_Item_RabadonsDeathcap",
                    "TFT_Item_SpearOfShojin",
                ]
                if local_i % 2 == 0:
                    # Gold 4-2: already have 2 economy/utility augments -> MUST take Combat over 2 econ augments!
                    existing = ["TFT19_Augment_RichGetRicher", "TFT19_Augment_PandorasItems"]
                    expected = gold_combat[local_i % len(gold_combat)]
                    d_pool = [a for a in ["TFT19_Augment_TradeSector", "TFT19_Augment_AllThatShimmers"] if a not in existing]
                    distractors = d_pool[:2]
                    rationale = (
                        f"At Stage 4-2 already holding economy/item augments, taking another slow economy augment "
                        f"loses late-game fights; combat augment {expected} delivers immediate Stage 4-6 cap."
                    )
                    tag = "stage_4_2_gold_combat"
                else:
                    # Prismatic 4-2: Combat Prismatic dominates slow Prismatic economy
                    existing = ["TFT19_Augment_TradeSector", "TFT19_Augment_AllThatShimmers"]
                    expected = pris_combat[local_i % len(pris_combat)]
                    distractors = rng.sample(["TFT19_Augment_HedgeFund", "TFT19_Augment_LevelUp", "TFT19_Augment_PrismaticTicket"], 2)
                    rationale = (
                        f"At Stage 4-2 with two economy augments already locked in, combat prismatic {expected} "
                        f"provides decisive multiplicative fight power over redundant late economy."
                    )
                    tag = "stage_4_2_prismatic_combat"
                diff = 3

            elif pattern == "role_item_synergy_combat":
                stage_round = rng.choice(["3-2", "4-2"])
                role_focus = local_i % 4
                if role_focus == 0:
                    # Spell-heavy Caster/Arcanist board without JG/IE -> JeweledLotus
                    casters = [c for c in ctx.champions_by_role["Caster"] if "KDA" not in ctx.traits_of(c)]
                    tanks = [c for c in ctx.champions_by_role["Tank"] if "KDA" not in ctx.traits_of(c)]
                    rng.shuffle(casters)
                    rng.shuffle(tanks)
                    board = casters[:3] + tanks[:3]
                    items = ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_ArchangelsStaff", "TFT_Item_WarmogsArmor"]
                    existing = ["TFT19_Augment_RichGetRicher"] if stage_round == "3-2" else ["TFT19_Augment_RichGetRicher", "TFT19_Augment_UnifiedResistance"]
                    expected = "TFT19_Augment_JeweledLotus"
                    distractors = ["TFT19_Augment_KDACrest", "TFT19_Augment_CyberneticImplants"]
                    rationale = (
                        "Triple-Caster spell comp with Blue Buff + Deathcap (zero spell crit source) gets massive "
                        "multiplicative DPS from TFT19_Augment_JeweledLotus over AD-scaling CyberneticImplants or off-trait KDACrest."
                    )
                    tag = "synergy_jeweled_lotus"
                elif role_focus == 1:
                    # Multi-item AD Marksman/Fighter board -> CyberneticImplants
                    ad_units = [c for c in ctx.champions_by_role["Marksman"] + ctx.champions_by_role["Fighter"] if "KDA" not in ctx.traits_of(c)]
                    rng.shuffle(ad_units)
                    board = ad_units[:6]
                    items = ["TFT_Item_InfinityEdge", "TFT_Item_LastWhisper", "TFT_Item_Deathblade", "TFT_Item_Bloodthirster", "TFT_Item_SteraksGage"]
                    existing = ["TFT19_Augment_TradeSector"] if stage_round == "3-2" else ["TFT19_Augment_TradeSector", "TFT19_Augment_LastStand"]
                    expected = "TFT19_Augment_CyberneticImplants"
                    distractors = ["TFT19_Augment_KDACrest", "TFT19_Augment_AllThatShimmers"]
                    rationale = (
                        "Wide AD Marksman/Fighter board carrying 5 completed AD items extracts peak HP + 18% AD "
                        "value from TFT19_Augment_CyberneticImplants over off-trait KDACrest or late econ."
                    )
                    tag = "synergy_cybernetic_implants"
                elif role_focus == 2:
                    # Melee Fighter/Slayer comp lacking omnivamp -> Harmacist
                    fighters = [c for c in ctx.champions_by_role["Fighter"] + ctx.champions_by_role["Assassin"] if "KDA" not in ctx.traits_of(c)]
                    rng.shuffle(fighters)
                    board = fighters[:6]
                    items = ["TFT_Item_TitansResolve", "TFT_Item_SteraksGage", "TFT_Item_EdgeOfNight", "TFT_Item_InfinityEdge"]
                    existing = ["TFT19_Augment_AllThatShimmers"] if stage_round == "3-2" else ["TFT19_Augment_AllThatShimmers", "TFT19_Augment_PortableForge"]
                    expected = "TFT19_Augment_Harmacist"
                    distractors = ["TFT19_Augment_KDACrest", "TFT19_Augment_TradeSector"]
                    rationale = (
                        "Melee Fighter/Assassin skirmisher comp without Bloodthirster gains team-wide 15% Omnivamp "
                        "+ 8% DmgAmp from TFT19_Augment_Harmacist, vastly outperforming off-trait KDACrest or late econ."
                    )
                    tag = "synergy_harmacist"
                else:
                    # Tanky Frontman/Bodyguard + AP Caster board -> CyberneticUplink or UnifiedResistance
                    tanks = [c for c in ctx.champions_by_role["Tank"] if "KDA" not in ctx.traits_of(c)]
                    casters = [c for c in ctx.champions_by_role["Caster"] if "KDA" not in ctx.traits_of(c)]
                    rng.shuffle(tanks)
                    rng.shuffle(casters)
                    board = tanks[:4] + casters[:2]
                    items = ["TFT_Item_WarmogsArmor", "TFT_Item_Crownguard", "TFT_Item_Redemption", "TFT_Item_SpearOfShojin"]
                    existing = ["TFT19_Augment_RichGetRicher"] if stage_round == "3-2" else ["TFT19_Augment_RichGetRicher", "TFT19_Augment_TheDrop"]
                    expected = "TFT19_Augment_UnifiedResistance" if (local_i // 4) % 2 == 0 else "TFT19_Augment_CyberneticUplink"
                    distractors = ["TFT19_Augment_KDACrest", "TFT19_Augment_TradeSector"]
                    rationale = (
                        f"Frontline-heavy Tank + Caster comp at {stage_round} scales strongly with {expected} "
                        f"over an off-trait K/DA Crest or slow economy."
                    )
                    tag = "synergy_tank_caster"
                diff = 3

            else:
                # Silver tier tactical utility (5 Silver augments exist in S19!)
                # Silver augments: SoloPlate, Espresso, PandorasBench, PandorasItems, Recombobulator
                silver_mode = local_i % 3
                if silver_mode == 0:
                    # 2-1 messy unslammable duplicate defensive components on carry line -> PandorasItems
                    stage_round = "2-1"
                    existing = []
                    board = rng.sample(ctx.champions_by_role["Marksman"][:5], 2) + rng.sample(ctx.champions_by_role["Tank"][:5], 1)
                    items = ["TFT_Item_NegatronCloak", "TFT_Item_NegatronCloak", "TFT_Item_TearOfTheGoddess"]
                    expected = "TFT19_Augment_PandorasItems"
                    distractors = ["TFT19_Augment_Recombobulator", "TFT19_Augment_SoloPlate"]
                    rationale = (
                        "Stage 2-1 AD opener holding 3 mismatched defensive/mana components gains guaranteed BiS "
                        "item conversion + 1 bonus component from TFT19_Augment_PandorasItems."
                    )
                    tag = "silver_pandoras_items"
                elif silver_mode == 1:
                    # 3-2 / 4-2 Attack-speed Marksman/Swiftstriker board -> Espresso
                    stage_round = rng.choice(["3-2", "4-2"])
                    existing = ["TFT19_Augment_RichGetRicher"] if stage_round == "3-2" else ["TFT19_Augment_RichGetRicher", "TFT19_Augment_JeweledLotus"]
                    board = rng.sample(ctx.champions_by_role["Marksman"], 3) + rng.sample(ctx.champions_by_role["Tank"], 3)
                    items = ["TFT_Item_GuinsoosRageblade", "TFT_Item_InfinityEdge", "TFT_Item_LastWhisper", "TFT_Item_WarmogsArmor"]
                    expected = "TFT19_Augment_Espresso"
                    distractors = ["TFT19_Augment_Recombobulator", "TFT19_Augment_PandorasBench"]
                    rationale = (
                        f"Established Marksman attack-speed board at {stage_round} wants immediate +12% AS & "
                        f"mobility from TFT19_Augment_Espresso rather than randomizing the board via Recombobulator."
                    )
                    tag = "silver_espresso"
                else:
                    # 3-2 / 4-2 Tank frontline comp -> SoloPlate
                    stage_round = rng.choice(["3-2", "4-2"])
                    existing = ["TFT19_Augment_TradeSector"] if stage_round == "3-2" else ["TFT19_Augment_TradeSector", "TFT19_Augment_Harmacist"]
                    board = rng.sample(ctx.champions_by_role["Tank"], 3) + rng.sample(ctx.champions_by_role["Caster"], 2)
                    items = ["TFT_Item_GargoyleStoneplate", "TFT_Item_WarmogsArmor", "TFT_Item_BlueBuff"]
                    expected = "TFT19_Augment_SoloPlate"
                    distractors = ["TFT19_Augment_Recombobulator", "TFT19_Augment_PandorasItems"]
                    rationale = (
                        f"Already holding 3 completed BiS items at {stage_round}: TFT19_Augment_SoloPlate adds "
                        f"immediate +10% HP and +18 Armor/MR over disrupting the board with Recombobulator or late Pandora's Items."
                    )
                    tag = "silver_solo_plate"
                diff = 3

            offered = [expected, distractors[0], distractors[1]]
            rng.shuffle(offered)
            tier = ctx.augments_by_id[expected]["tier"]
            cases.append(
                {
                    "id": f"aug_{case_idx:03d}",
                    "category": "AugmentChoice",
                    "patch": ctx.patch,
                    "difficulty": diff,
                    "tags": [tag, f"stage_{stage_round.replace('-', '_')}", tier.lower()],
                    "prompt": (
                        f"Stage {stage_round} ({tier} Augment): Choose the strongest S19 augment from "
                        f"{offered} given your current board, items, and existing augments."
                    ),
                    "payload": {
                        "kind": "AugmentChoice",
                        "stage_round": stage_round,
                        "existing_augments": existing,
                        "board_champions": board,
                        "items": items,
                        "offered_augments": offered,
                        "expected_choice": expected,
                    },
                    "rationale": rationale,
                }
            )

    if len(cases) != count:
        raise RuntimeError(f"Expected {count} AugmentChoice cases, built {len(cases)}")
    return cases


# ---------------------------------------------------------------------------
# Category 5: ItemCraft (200 cases, 100% recipe-grounded S19 slams)
# ---------------------------------------------------------------------------


def _craft_candidate(ctx: S19PackContext, item_id: str, target_champ: str) -> dict[str, Any]:
    c1, c2 = ctx.item_to_recipe[item_id]
    return {
        "item_id": item_id,
        "target_champion_id": target_champ,
        "components_used": [c1, c2],
    }


def _collect_components_for_candidates(candidates: Sequence[dict[str, Any]]) -> list[str]:
    """Computes the minimal component multiset needed so EVERY candidate is simultaneously craftable."""
    req: Counter[str] = Counter()
    for cand in candidates:
        c_pair = Counter(cand["components_used"])
        for comp_id, cnt in c_pair.items():
            if cnt > req[comp_id]:
                req[comp_id] = cnt
    comps: list[str] = []
    for comp_id in sorted(req):
        comps.extend([comp_id] * req[comp_id])
    return comps


def _build_item_craft_cases(
    ctx: S19PackContext,
    rng: random.Random,
    count: int = CASES_PER_CATEGORY,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    ad_carries = [c for c in ctx.champions_by_role["Marksman"] if ctx.cost_of(c) >= 2]
    ap_carries = [c for c in ctx.champions_by_role["Caster"] if ctx.cost_of(c) >= 2]
    tanks = [c for c in ctx.champions_by_role["Tank"] if ctx.cost_of(c) >= 2]
    fighters = [c for c in ctx.champions_by_role["Fighter"] + ctx.champions_by_role["Assassin"] if ctx.cost_of(c) >= 2]

    craftable_ad = [i for i in AD_CARRY_ITEMS if i in ctx.item_to_recipe]
    craftable_ap = [i for i in AP_CARRY_ITEMS if i in ctx.item_to_recipe]
    craftable_tank = [i for i in TANK_ITEMS if i in ctx.item_to_recipe]
    craftable_fighter = [i for i in FIGHTER_ITEMS if i in ctx.item_to_recipe]

    # 6 balanced item-craft archetypes summing to `count`
    plan = _scale_plan(
        (
            ("ad_carry_bis", 36),
            ("ap_carry_bis", 36),
            ("tank_frontline_bis", 34),
            ("fighter_assassin_bis", 34),
            ("avoid_duplicate_unique", 36),
            ("emblem_trait_breakpoint", 24),
        ),
        count,
    )

    case_idx = 0
    for mode, n_cases in plan:
        for local_i in range(n_cases):
            case_idx += 1
            stage_round = rng.choice(["2-5", "3-1", "3-2", "3-5", "4-1", "4-2", "4-5"])

            if mode == "ad_carry_bis":
                carry = ad_carries[(case_idx + local_i) % len(ad_carries)]
                tank = tanks[(case_idx + 2 * local_i) % len(tanks)]
                ap_sup = ap_carries[(case_idx + local_i) % len(ap_carries)]
                extra = rng.choice([c for c in ctx.champions_by_cost[1] if c not in (carry, tank, ap_sup)])
                board = [carry, tank, ap_sup, extra]
                existing_items = {
                    carry: [rng.choice(["TFT_Item_GuinsoosRageblade", "TFT_Item_InfinityEdge"])],
                    tank: ["TFT_Item_WarmogsArmor"],
                }
                bis_pool = [
                    it
                    for it in ["TFT_Item_InfinityEdge", "TFT_Item_LastWhisper", "TFT_Item_GiantSlayer", "TFT_Item_Deathblade", "TFT_Item_RedBuff", "TFT_Item_RunaansHurricane"]
                    if it not in existing_items[carry]
                ]
                best_item = bis_pool[local_i % len(bis_pool)]
                # Distractors: AP item on AD carry, Tank item on AD carry, AD item on Tank
                bad1 = rng.choice(["TFT_Item_RabadonsDeathcap", "TFT_Item_ArchangelsStaff", "TFT_Item_BlueBuff"])
                bad2 = rng.choice(["TFT_Item_BrambleVest", "TFT_Item_DragonsClaw", "TFT_Item_WarmogsArmor"])
                best_cand = _craft_candidate(ctx, best_item, carry)
                cands = [
                    best_cand,
                    _craft_candidate(ctx, bad1, carry),
                    _craft_candidate(ctx, bad2, carry),
                    _craft_candidate(ctx, best_item, tank),
                ]
                rationale = (
                    f"{best_item} on Marksman carry {carry} directly multiplies AD/crit/AS output, whereas "
                    f"putting AP/tank items on {carry} or an AD carry item on tank {tank} wastes item slots."
                )
                diff = 2

            elif mode == "ap_carry_bis":
                carry = ap_carries[(case_idx + local_i) % len(ap_carries)]
                tank = tanks[(case_idx + 3 * local_i) % len(tanks)]
                ad_sup = ad_carries[(case_idx + local_i) % len(ad_carries)]
                extra = rng.choice([c for c in ctx.champions_by_cost[1] if c not in (carry, tank, ad_sup)])
                board = [carry, tank, ad_sup, extra]
                existing_items = {
                    carry: [rng.choice(["TFT_Item_SpearOfShojin", "TFT_Item_JeweledGauntlet"])],
                    tank: ["TFT_Item_GargoyleStoneplate"],
                }
                bis_pool = [
                    it
                    for it in ["TFT_Item_RabadonsDeathcap", "TFT_Item_JeweledGauntlet", "TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin", "TFT_Item_ArchangelsStaff", "TFT_Item_NashorsTooth"]
                    if it not in existing_items[carry]
                ]
                best_item = bis_pool[local_i % len(bis_pool)]
                bad1 = rng.choice(["TFT_Item_Deathblade", "TFT_Item_RunaansHurricane", "TFT_Item_LastWhisper"])
                bad2 = rng.choice(["TFT_Item_BrambleVest", "TFT_Item_DragonsClaw", "TFT_Item_SunfireCape"])
                best_cand = _craft_candidate(ctx, best_item, carry)
                cands = [
                    best_cand,
                    _craft_candidate(ctx, bad1, carry),
                    _craft_candidate(ctx, bad2, carry),
                    _craft_candidate(ctx, best_item, tank),
                ]
                rationale = (
                    f"{best_item} on Caster carry {carry} maximizes AP/mana spell scaling, whereas slamming "
                    f"pure AD/tank items on {carry} or an AP carry item on frontline tank {tank} is strictly suboptimal."
                )
                diff = 2

            elif mode == "tank_frontline_bis":
                tank = tanks[(case_idx + local_i) % len(tanks)]
                carry = ad_carries[(case_idx + local_i) % len(ad_carries)]
                ap_c = ap_carries[(case_idx + 2 * local_i) % len(ap_carries)]
                extra = rng.choice([c for c in ctx.champions_by_cost[1] if c not in (tank, carry, ap_c)])
                board = [tank, carry, ap_c, extra]
                # Carry already has 3 items full! Tank needs defensive slam!
                existing_items = {
                    carry: ["TFT_Item_InfinityEdge", "TFT_Item_LastWhisper", "TFT_Item_GuinsoosRageblade"],
                    tank: [],
                }
                best_item = craftable_tank[local_i % len(craftable_tank)]
                bad_ap = rng.choice(["TFT_Item_RabadonsDeathcap", "TFT_Item_JeweledGauntlet"])
                bad_ad = rng.choice(["TFT_Item_Deathblade", "TFT_Item_RunaansHurricane"])
                best_cand = _craft_candidate(ctx, best_item, tank)
                cands = [
                    best_cand,
                    _craft_candidate(ctx, best_item, ap_c),
                    _craft_candidate(ctx, bad_ap, tank),
                    _craft_candidate(ctx, bad_ad, tank),
                ]
                rationale = (
                    f"Carry {carry} already holds 3 items while main tank {tank} is itemless: crafting "
                    f"{best_item} on {tank} buys frontline stall time instead of putting tank stats on backline "
                    f"{ap_c} or pure glass-cannon carry items on {tank}."
                )
                diff = 2

            elif mode == "fighter_assassin_bis":
                fighter = fighters[(case_idx + local_i) % len(fighters)]
                tank = tanks[(case_idx + local_i) % len(tanks)]
                caster = ap_carries[(case_idx + local_i) % len(ap_carries)]
                extra = rng.choice([c for c in ctx.champions_by_cost[1] if c not in (fighter, tank, caster)])
                board = [fighter, tank, caster, extra]
                existing_items = {
                    fighter: [rng.choice(["TFT_Item_TitansResolve", "TFT_Item_Bloodthirster"])],
                    tank: ["TFT_Item_WarmogsArmor"],
                }
                bis_pool = [it for it in craftable_fighter if it not in existing_items[fighter]]
                best_item = bis_pool[local_i % len(bis_pool)]
                bad1 = rng.choice(["TFT_Item_BlueBuff", "TFT_Item_Morellonomicon"])
                bad2 = rng.choice(["TFT_Item_BrambleVest", "TFT_Item_DragonsClaw"])
                best_cand = _craft_candidate(ctx, best_item, fighter)
                cands = [
                    best_cand,
                    _craft_candidate(ctx, bad1, fighter),
                    _craft_candidate(ctx, bad2, fighter),
                    _craft_candidate(ctx, best_item, caster),
                ]
                rationale = (
                    f"{best_item} on melee skirmisher {fighter} gives crucial sustain/survivability to stay "
                    f"alive in melee range, beating caster-only items on {fighter} or fighter sustain on backline {caster}."
                )
                diff = 3

            elif mode == "avoid_duplicate_unique":
                # Explicitly test avoiding illegal duplicate unique item on a carry or tank!
                uniq_scenarios = (
                    ("Marksman", "TFT_Item_LastWhisper", "TFT_Item_InfinityEdge", "TFT_Item_RabadonsDeathcap", "TFT_Item_BrambleVest"),
                    ("Caster", "TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_Deathblade", "TFT_Item_BrambleVest"),
                    ("Caster", "TFT_Item_Morellonomicon", "TFT_Item_JeweledGauntlet", "TFT_Item_RunaansHurricane", "TFT_Item_DragonsClaw"),
                    ("Fighter", "TFT_Item_EdgeOfNight", "TFT_Item_Bloodthirster", "TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"),
                    ("Tank", "TFT_Item_SunfireCape", "TFT_Item_WarmogsArmor", "TFT_Item_Deathblade", "TFT_Item_InfinityEdge"),
                    ("Marksman", "TFT_Item_Quicksilver", "TFT_Item_GiantSlayer", "TFT_Item_ArchangelsStaff", "TFT_Item_WarmogsArmor"),
                )
                role_key, owned_uniq, best_item, off_role1, off_role2 = uniq_scenarios[local_i % len(uniq_scenarios)]
                if role_key == "Marksman":
                    primary = ad_carries[local_i % len(ad_carries)]
                    other = tanks[local_i % len(tanks)]
                elif role_key == "Caster":
                    primary = ap_carries[local_i % len(ap_carries)]
                    other = tanks[local_i % len(tanks)]
                elif role_key == "Fighter":
                    primary = fighters[local_i % len(fighters)]
                    other = ap_carries[local_i % len(ap_carries)]
                else:
                    primary = tanks[local_i % len(tanks)]
                    other = ad_carries[local_i % len(ad_carries)]
                extra1 = rng.choice([c for c in ctx.champions_by_cost[1] if c not in (primary, other)])
                extra2 = rng.choice([c for c in ctx.champions_by_cost[2] if c not in (primary, other, extra1)])
                board = [primary, other, extra1, extra2]
                existing_items = {primary: [owned_uniq]}

                best_cand = _craft_candidate(ctx, best_item, primary)
                dup_cand = _craft_candidate(ctx, owned_uniq, primary)  # ILLEGAL duplicate unique!
                cands = [
                    best_cand,
                    dup_cand,
                    _craft_candidate(ctx, off_role1, primary),
                    _craft_candidate(ctx, off_role2, primary),
                ]
                rationale = (
                    f"{primary} already equips unique item {owned_uniq} (duplicate unique items are illegal!). "
                    f"Slamming legal complementary BiS {best_item} on {primary} strictly dominates."
                )
                diff = 4

            else:
                # Spatula Emblem trait breakpoint slam (strictly matched to real trait breakpoints!)
                emblem_specs = (
                    ("TFT19_Item_KDAEmblemItem", "KDA"),
                    ("TFT19_Item_PentakillEmblemItem", "Pentakill"),
                    ("TFT19_Item_TrueDamageEmblemItem", "TrueDamage"),
                    ("TFT19_Item_HeartsteelEmblemItem", "Heartsteel"),
                )
                emblem_id, trait_name = emblem_specs[local_i % len(emblem_specs)]
                trait_units = list(ctx.champions_by_trait[trait_name])
                non_trait_units = [
                    c["id"]
                    for c in ctx.champions
                    if trait_name not in c["traits"] and int(c["cost"]) in (3, 4)
                ]
                rng.shuffle(trait_units)
                rng.shuffle(non_trait_units)
                # Choose an exact (breakpoint - 1) count from traits_and_augments.json!
                real_bps = sorted(
                    int(b["min_units"])
                    for b in ctx.traits_by_id[trait_name].get("breakpoints", [])
                    if int(b["min_units"]) - 1 <= len(trait_units) and int(b["min_units"]) >= 3
                )
                target_bp = real_bps[local_i % len(real_bps)] if real_bps else 3
                bp_need = target_bp - 1
                trait_core = trait_units[:bp_need]
                holder = non_trait_units[0]
                already_trait = trait_core[0]
                board = trait_core + [holder]
                existing_items = {already_trait: ["TFT_Item_WarmogsArmor"]}

                # Best: Emblem on non-trait unit `holder` -> activates real `target_bp` breakpoint!
                # Distractors: Emblem on `already_trait` (wasted!) + off-role non-emblem slams
                best_cand = _craft_candidate(ctx, emblem_id, holder)
                off_item_1 = (
                    "TFT_Item_RabadonsDeathcap"
                    if ctx.role_of(holder) in ("Tank", "Marksman", "Fighter")
                    else "TFT_Item_BrambleVest"
                )
                off_item_2 = (
                    "TFT_Item_Deathblade"
                    if ctx.role_of(already_trait) in ("Caster", "Tank", "Specialist")
                    else "TFT_Item_ArchangelsStaff"
                )
                cands = [
                    best_cand,
                    _craft_candidate(ctx, emblem_id, already_trait),
                    _craft_candidate(ctx, off_item_1, holder),
                    _craft_candidate(ctx, off_item_2, already_trait),
                ]
                # Ensure all 4 candidates are distinct pairs (item_id, target_champion_id)
                seen_pairs: set[tuple[str, str]] = set()
                uniq_cands: list[dict[str, Any]] = []
                for c in cands:
                    pair = (c["item_id"], c["target_champion_id"])
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        uniq_cands.append(c)
                for fb_item in ("TFT_Item_DragonsClaw", "TFT_Item_ArchangelsStaff", "TFT_Item_RunaansHurricane"):
                    if len(uniq_cands) == 4:
                        break
                    pair = (fb_item, already_trait)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        uniq_cands.append(_craft_candidate(ctx, fb_item, already_trait))
                cands = uniq_cands[:4]
                rationale = (
                    f"Board fields {len(trait_core)} {trait_name} units: slamming {emblem_id} onto non-{trait_name} "
                    f"unit {holder} unlocks the {target_bp} {trait_name} breakpoint (putting it on "
                    f"{already_trait} wastes the trait emblem)."
                )
                diff = 4

            # Collect minimal component pool covering all 4 candidates
            components = _collect_components_for_candidates(cands)
            rng.shuffle(components)

            # Shuffle candidates and track expected index
            indexed = list(enumerate(cands))
            rng.shuffle(indexed)
            shuffled_cands = [c for _, c in indexed]
            expected_idx = next(new_i for new_i, (orig_i, _) in enumerate(indexed) if orig_i == 0)

            cases.append(
                {
                    "id": f"item_{case_idx:03d}",
                    "category": "ItemCraft",
                    "patch": ctx.patch,
                    "difficulty": diff,
                    "tags": [mode, f"stage_{stage_round.replace('-', '_')}"],
                    "prompt": (
                        f"Stage {stage_round} ({mode.replace('_', ' ')}): Select the optimal legal item slam "
                        f"(candidate index 0..3) from components {components} for board {board}."
                    ),
                    "payload": {
                        "kind": "ItemCraft",
                        "stage_round": stage_round,
                        "components": components,
                        "board_champions": board,
                        "existing_items": existing_items,
                        "candidate_crafts": shuffled_cands,
                        "expected_craft_index": expected_idx,
                    },
                    "rationale": rationale,
                }
            )

    if len(cases) != count:
        raise RuntimeError(f"Expected {count} ItemCraft cases, built {len(cases)}")
    return cases


# ---------------------------------------------------------------------------
# Full Suite Builder & Strict Schema/DataPack Validator
# ---------------------------------------------------------------------------


def build_tftbench_suite(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_BUILDER_SEED,
    cases_per_category: int = CASES_PER_CATEGORY,
    winrate_sim_seeds: int = 256,
    positioning_crn_seeds: int = 128,
    positioning_min_spread: float = 0.06,
    sim_backend: Optional[Any] = None,
) -> dict[str, Any]:
    """Deterministically builds the full S19 `TFTBench` suite (`TftBenchSuite` JSON schema)."""
    ctx = S19PackContext.load(data_dir)
    tft_py = sim_backend if sim_backend is not None else import_tft_py()
    rng = random.Random(seed)

    wp_cases = _build_winrate_prediction_cases(
        ctx, tft_py, rng, count=cases_per_category, sim_seeds=winrate_sim_seeds
    )
    pos_cases = _build_positioning_cases(
        ctx,
        tft_py,
        rng,
        count=cases_per_category,
        crn_seeds=positioning_crn_seeds,
        min_spread=positioning_min_spread,
    )
    eco_cases = _build_economy_cases(ctx, rng, count=cases_per_category)
    aug_cases = _build_augment_choice_cases(ctx, rng, count=cases_per_category)
    item_cases = _build_item_craft_cases(ctx, rng, count=cases_per_category)

    all_cases = wp_cases + pos_cases + eco_cases + aug_cases + item_cases
    suite = {
        "schema_version": TFTBENCH_SCHEMA_VERSION,
        "suite_id": f"tftbench_{ctx.set_id.lower()}_{ctx.patch}_v1",
        "patch": ctx.patch,
        "description": (
            f"Official S19 ({ctx.patch}) TFTBench tactical evaluation suite "
            f"({cases_per_category} x 5 = {len(all_cases)} grounded cases across "
            f"WinratePrediction, Positioning, EconomyRollLevel, AugmentChoice, and ItemCraft)."
        ),
        "cases": all_cases,
    }
    return suite


def _validate_team_setup(
    ctx: S19PackContext,
    team: dict[str, Any],
    prefix: str,
    errors: list[str],
) -> None:
    if not isinstance(team, dict):
        errors.append(f"{prefix}: TeamSetup must be an object")
        return
    for aug in team.get("augments", []):
        if aug not in ctx.augments_by_id:
            errors.append(f"{prefix}: unknown augment `{aug}`")
    units = team.get("units", [])
    if not isinstance(units, list) or not units:
        errors.append(f"{prefix}: TeamSetup.units must be a non-empty list")
        return
    seen_tiles: set[tuple[int, int]] = set()
    for ui, u in enumerate(units):
        cid = u.get("champion_id")
        if cid not in ctx.champions_by_id:
            errors.append(f"{prefix}.units[{ui}]: unknown champion `{cid}`")
            continue
        star = u.get("star")
        if not isinstance(star, int) or not (1 <= star <= 3):
            errors.append(f"{prefix}.units[{ui}]: invalid star `{star}`")
        row = u.get("row")
        col = u.get("col")
        local = bool(u.get("is_player_local_coords", True))
        max_row = 3 if local else 7
        if not (isinstance(row, int) and isinstance(col, int) and 0 <= row <= max_row and 0 <= col <= 6):
            errors.append(f"{prefix}.units[{ui}]: out-of-bounds coord ({row}, {col}) local={local}")
        elif (row, col) in seen_tiles:
            errors.append(f"{prefix}.units[{ui}]: duplicate tile placement ({row}, {col})")
        else:
            seen_tiles.add((row, col))
        items = u.get("items", [])
        if len(items) > 3:
            errors.append(f"{prefix}.units[{ui}]: > 3 items ({len(items)})")
        seen_unique: set[str] = set()
        for it in items:
            if it not in ctx.items_by_id:
                errors.append(f"{prefix}.units[{ui}]: unknown item `{it}`")
            elif ctx.is_unique_item(it):
                if it in seen_unique:
                    errors.append(f"{prefix}.units[{ui}]: duplicate unique item `{it}`")
                seen_unique.add(it)


def _validate_matchup_file(
    ctx: S19PackContext,
    matchup: dict[str, Any],
    prefix: str,
    errors: list[str],
) -> None:
    if not isinstance(matchup, dict):
        errors.append(f"{prefix}: MatchupFile must be an object")
        return
    if matchup.get("patch") != ctx.patch:
        errors.append(f"{prefix}: patch mismatch `{matchup.get('patch')}` != `{ctx.patch}`")
    if not isinstance(matchup.get("seed"), int) or matchup["seed"] < 0:
        errors.append(f"{prefix}: seed must be a non-negative integer")
    stage = matchup.get("stage")
    if not isinstance(stage, int) or not (1 <= stage <= 8):
        errors.append(f"{prefix}: invalid stage `{stage}`")
    _validate_team_setup(ctx, matchup.get("blue", {}), f"{prefix}.blue", errors)
    _validate_team_setup(ctx, matchup.get("red", {}), f"{prefix}.red", errors)


def validate_tftbench_suite(
    suite: dict[str, Any],
    data_dir: str | Path,
    *,
    require_exact_1000: bool = True,
    expected_per_category: Optional[int] = CASES_PER_CATEGORY,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strictly validates a `TftBenchSuite` against `bench.rs` schema & `data/s19_19.1b`."""
    ctx = S19PackContext.load(data_dir)
    errors: list[str] = []

    if not isinstance(suite, dict):
        return False, ["Suite root must be a JSON object"], {}
    if int(suite.get("schema_version", 0)) != TFTBENCH_SCHEMA_VERSION:
        errors.append(f"schema_version must be {TFTBENCH_SCHEMA_VERSION}")
    if not suite.get("suite_id"):
        errors.append("suite_id must be non-empty")
    if suite.get("patch") != ctx.patch:
        errors.append(f"suite patch `{suite.get('patch')}` != datapack patch `{ctx.patch}`")

    cases = suite.get("cases")
    if not isinstance(cases, list):
        return False, errors + ["cases must be a list"], {}

    counts: dict[str, int] = {cat: 0 for cat in TFTBENCH_CATEGORIES}
    seen_ids: set[str] = set()

    for idx, case in enumerate(cases):
        cid_label = case.get("id", f"index_{idx}")
        if not isinstance(cid_label, str) or not cid_label.strip():
            errors.append(f"case[{idx}]: missing string id")
        elif cid_label in seen_ids:
            errors.append(f"case[{idx}]: duplicate case id `{cid_label}`")
        else:
            seen_ids.add(cid_label)

        cat = case.get("category")
        if cat not in counts:
            errors.append(f"{cid_label}: invalid category `{cat}`")
            continue
        counts[cat] += 1

        if case.get("patch") != ctx.patch:
            errors.append(f"{cid_label}: patch `{case.get('patch')}` != `{ctx.patch}`")
        diff = case.get("difficulty")
        if not isinstance(diff, int) or not (0 <= diff <= 5):
            errors.append(f"{cid_label}: difficulty must be int in 0..5, got {diff!r}")
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            errors.append(f"{cid_label}: prompt must be non-empty string")
        payload = case.get("payload")
        if not isinstance(payload, dict) or payload.get("kind") != cat:
            errors.append(f"{cid_label}: payload.kind `{payload.get('kind') if isinstance(payload, dict) else None}` != category `{cat}`")
            continue

        if cat == "WinratePrediction":
            _validate_matchup_file(ctx, payload.get("matchup", {}), f"{cid_label}.matchup", errors)
            wr = payload.get("expected_blue_winrate")
            tol = payload.get("tolerance")
            ns = payload.get("num_seeds")
            if not isinstance(wr, (int, float)) or not (0.0 <= float(wr) <= 1.0):
                errors.append(f"{cid_label}: expected_blue_winrate out of [0,1]: {wr}")
            if not isinstance(tol, (int, float)) or not (0.0 < float(tol) <= 0.25):
                errors.append(f"{cid_label}: tolerance out of (0,0.25]: {tol}")
            if not isinstance(ns, int) or ns < 32:
                errors.append(f"{cid_label}: num_seeds must be >= 32, got {ns}")

        elif cat == "Positioning":
            _validate_matchup_file(ctx, payload.get("base_matchup", {}), f"{cid_label}.base_matchup", errors)
            boards = payload.get("candidate_blue_boards")
            best = payload.get("expected_best_indices")
            ns = payload.get("num_seeds")
            if not isinstance(boards, list) or len(boards) != 4:
                errors.append(f"{cid_label}: candidate_blue_boards must have length 4")
            else:
                sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
                for bi, b in enumerate(boards):
                    _validate_team_setup(ctx, b, f"{cid_label}.cand[{bi}]", errors)
                    if isinstance(b, dict) and isinstance(b.get("units"), list):
                        sigs.add(_board_signature(b))
                if len(sigs) < 4:
                    errors.append(f"{cid_label}: candidate_blue_boards contain duplicate layouts")
            if not isinstance(best, list) or not best or len(best) >= 4:
                errors.append(f"{cid_label}: expected_best_indices must have 1..3 entries, got {best}")
            elif any(not isinstance(i, int) or not (0 <= i < 4) for i in best):
                errors.append(f"{cid_label}: expected_best_indices out of range 0..3: {best}")
            if not isinstance(ns, int) or ns < 32:
                errors.append(f"{cid_label}: num_seeds must be >= 32, got {ns}")

        elif cat == "EconomyRollLevel":
            if not isinstance(payload.get("stage_round"), str) or "-" not in payload["stage_round"]:
                errors.append(f"{cid_label}: invalid stage_round `{payload.get('stage_round')}`")
            if not (1 <= int(payload.get("level", 0)) <= 10):
                errors.append(f"{cid_label}: invalid level `{payload.get('level')}`")
            if not (1 <= int(payload.get("hp", 0)) <= 100):
                errors.append(f"{cid_label}: invalid hp `{payload.get('hp')}`")
            for field_name in ("shop", "board_summary", "bench_summary"):
                arr = payload.get(field_name, [])
                if not isinstance(arr, list):
                    errors.append(f"{cid_label}: {field_name} must be a list")
                else:
                    for ch in arr:
                        if ch not in ctx.champions_by_id:
                            errors.append(f"{cid_label}: unknown champion `{ch}` in {field_name}")
            opts = payload.get("options", [])
            exp = payload.get("expected_action")
            if not isinstance(opts, list) or len(opts) < 2 or len(set(opts)) != len(opts):
                errors.append(f"{cid_label}: options must have >= 2 unique actions")
            if exp not in opts:
                errors.append(f"{cid_label}: expected_action `{exp}` not in options {opts}")

        elif cat == "AugmentChoice":
            sr = payload.get("stage_round")
            if sr not in ("2-1", "3-2", "4-2"):
                errors.append(f"{cid_label}: invalid augment stage_round `{sr}`")
            for ch in payload.get("board_champions", []):
                if ch not in ctx.champions_by_id:
                    errors.append(f"{cid_label}: unknown board champion `{ch}`")
            for it in payload.get("items", []):
                if it not in ctx.items_by_id:
                    errors.append(f"{cid_label}: unknown item `{it}`")
            existing = payload.get("existing_augments", [])
            offered = payload.get("offered_augments", [])
            exp = payload.get("expected_choice")
            for aug in existing:
                if aug not in ctx.augments_by_id:
                    errors.append(f"{cid_label}: unknown existing augment `{aug}`")
            if not isinstance(offered, list) or len(offered) != 3 or len(set(offered)) != 3:
                errors.append(f"{cid_label}: offered_augments must have 3 unique augments")
            else:
                tiers = set()
                for aug in offered:
                    if aug not in ctx.augments_by_id:
                        errors.append(f"{cid_label}: unknown offered augment `{aug}`")
                    else:
                        tiers.add(ctx.augments_by_id[aug]["tier"])
                    if aug in existing:
                        errors.append(f"{cid_label}: offered augment `{aug}` already in existing_augments")
                if len(tiers) != 1:
                    errors.append(f"{cid_label}: offered_augments must share one tier, got {tiers}")
            if exp not in offered:
                errors.append(f"{cid_label}: expected_choice `{exp}` not in offered_augments")

        elif cat == "ItemCraft":
            comps = payload.get("components", [])
            comp_bag = Counter(comps)
            for c_id in comps:
                if c_id not in ctx.items_by_id or ctx.items_by_id[c_id].get("category") != "Component":
                    errors.append(f"{cid_label}: `{c_id}` is not a valid S19 Component")
            board_champs = payload.get("board_champions", [])
            for ch in board_champs:
                if ch not in ctx.champions_by_id:
                    errors.append(f"{cid_label}: unknown board champion `{ch}`")
            existing_items = payload.get("existing_items", {})
            for ch, it_list in existing_items.items():
                if ch not in board_champs:
                    errors.append(f"{cid_label}: existing_items champion `{ch}` not in board_champions")
                for it in it_list:
                    if it not in ctx.items_by_id:
                        errors.append(f"{cid_label}: unknown existing item `{it}`")
            cands = payload.get("candidate_crafts", [])
            exp_idx = payload.get("expected_craft_index")
            if not isinstance(cands, list) or len(cands) < 2:
                errors.append(f"{cid_label}: candidate_crafts must have >= 2 candidates")
            if not isinstance(exp_idx, int) or not (0 <= exp_idx < len(cands)):
                errors.append(f"{cid_label}: expected_craft_index `{exp_idx}` out of range")
            for ci, cand in enumerate(cands):
                item_id = cand.get("item_id")
                target = cand.get("target_champion_id")
                used = cand.get("components_used")
                if item_id not in ctx.items_by_id:
                    errors.append(f"{cid_label}.cand[{ci}]: unknown item `{item_id}`")
                elif item_id not in ctx.item_to_recipe:
                    errors.append(f"{cid_label}.cand[{ci}]: item `{item_id}` has no craft recipe")
                if target not in board_champs:
                    errors.append(f"{cid_label}.cand[{ci}]: target `{target}` not in board_champions")
                if not isinstance(used, list) or len(used) != 2:
                    errors.append(f"{cid_label}.cand[{ci}]: components_used must be length 2")
                else:
                    used_bag = Counter(used)
                    for comp_id, need in used_bag.items():
                        if comp_bag[comp_id] < need:
                            errors.append(
                                f"{cid_label}.cand[{ci}]: component `{comp_id}` x{need} unavailable in {comps}"
                            )
                    if item_id in ctx.item_to_recipe:
                        expected_rec = tuple(sorted(ctx.item_to_recipe[item_id]))
                        actual_rec = tuple(sorted((str(used[0]), str(used[1]))))
                        if actual_rec != expected_rec:
                            errors.append(
                                f"{cid_label}.cand[{ci}]: recipe mismatch for `{item_id}`: "
                                f"got {actual_rec}, expected {expected_rec}"
                            )
                # Ensure the expected craft itself is strictly legal (not exceeding 3 items or duplicate unique)
                if ci == exp_idx and target in board_champs and item_id in ctx.items_by_id:
                    owned = list(existing_items.get(target, []))
                    if len(owned) >= 3:
                        errors.append(f"{cid_label}: expected craft targets full 3-item unit `{target}`")
                    if ctx.is_unique_item(item_id) and item_id in owned:
                        errors.append(f"{cid_label}: expected craft creates duplicate unique `{item_id}` on `{target}`")

    if require_exact_1000 and len(cases) != TOTAL_TFTBENCH_CASES:
        errors.append(f"Expected exactly {TOTAL_TFTBENCH_CASES} total cases, found {len(cases)}")
    if expected_per_category is not None:
        for cat, cnt in counts.items():
            if cnt != expected_per_category:
                errors.append(f"Category `{cat}` count is {cnt}, expected {expected_per_category}")

    stats = {
        "total_cases": len(cases),
        "counts_by_category": counts,
        "unique_ids": len(seen_ids),
        "error_count": len(errors),
    }
    return len(errors) == 0, errors, stats


def save_tftbench_suite(suite: dict[str, Any], out_path: str | Path) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(suite, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def load_tftbench_suite(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.tftbench_builder",
        description="Build and strictly validate the 1,000-case S19 TFTBench suite.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parents[2] / "data" / "s19_19.1b"),
        help="Path to S19 19.1b data pack directory.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[2] / "data" / "tftbench" / "tftbench_s19_v1.json"),
        help="Output JSON path for the generated TFTBench suite.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_BUILDER_SEED)
    parser.add_argument("--cases-per-category", type=int, default=CASES_PER_CATEGORY)
    parser.add_argument("--winrate-seeds", type=int, default=256)
    parser.add_argument("--positioning-seeds", type=int, default=128)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    suite = build_tftbench_suite(
        args.data_dir,
        seed=args.seed,
        cases_per_category=args.cases_per_category,
        winrate_sim_seeds=args.winrate_seeds,
        positioning_crn_seeds=args.positioning_seeds,
    )
    ok, errors, stats = validate_tftbench_suite(
        suite,
        args.data_dir,
        require_exact_1000=(args.cases_per_category == CASES_PER_CATEGORY),
        expected_per_category=args.cases_per_category,
    )
    elapsed = time.perf_counter() - t0
    if not ok:
        print(f"[TFTBench Builder] VALIDATION FAILED ({len(errors)} errors):", file=sys.stderr)
        for e in errors[:20]:
            print(f"  - {e}", file=sys.stderr)
        return 1

    saved = save_tftbench_suite(suite, args.out)
    print(f"[TFTBench Builder] Built & validated {stats['total_cases']} cases in {elapsed:.2f}s -> {saved}")
    for cat, cnt in stats["counts_by_category"].items():
        print(f"  - {cat}: {cnt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
