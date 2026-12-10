#!/usr/bin/env python3
"""CommunityDragon TFT semi-automatic extraction & draft table generator.

Supports both:
  1. Live fetch (`--live`) from `https://raw.communitydragon.org/{patch}/cdragon/tft/{lang}.json`
     with clean timeout handling and optional offline `--fallback <path>`.
  2. Offline deterministic mode (`--input <local_cdragon_json>`).

Outputs canonical `tft-schema` JSON tables (`manifest.json`, `champions.json`,
`items.json`, `traits_and_augments.json`, `macro_rules.json`) plus `sync_report.json`
with `fidelity` audit flags (`exact` / `approx` / `todo`).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Allow running either as a script (`python sync_cdragon.py`) or as a module import.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from schema_contract import BASE_COMPONENT_IDS, validate_datapack

DEFAULT_CDRAGON_URL_TEMPLATE = (
    "https://raw.communitydragon.org/{cdragon_patch}/cdragon/tft/{lang}.json"
)

# Mapping from CDragon item/trait effect keys to canonical `tft-sim-core` StatKind names.
# Values tuple: (StatKind, scale_factor) where scale_factor converts CDragon units if needed.
CDRAGON_STAT_MAP: dict[str, tuple[str, float]] = {
    "Health": ("MaxHpFlat", 1.0),
    "BonusHealth": ("MaxHpFlat", 1.0),
    "MaxHealth": ("MaxHpFlat", 1.0),
    "PercentHealth": ("MaxHpPct", 1.0),
    "AD": ("AdPct", 1.0),
    "AttackDamage": ("AdPct", 1.0),
    "FlatAD": ("AdFlat", 1.0),
    "BonusAD": ("AdFlat", 1.0),
    "AP": ("ApFlat", 1.0),
    "AbilityPower": ("ApFlat", 1.0),
    "Armor": ("ArmorFlat", 1.0),
    "MagicResist": ("MrFlat", 1.0),
    "MR": ("MrFlat", 1.0),
    "AS": ("AsPct", 1.0),
    "AttackSpeed": ("AsPct", 1.0),
    "CritChance": ("CritRateFlat", 1.0),
    "CritDamage": ("CritMultFlat", 1.0),
    "CritMultiplier": ("CritMultFlat", 1.0),
    "DamageAmp": ("DmgAmpPct", 1.0),
    "BonusDamage": ("DmgAmpPct", 1.0),
    "Omnivamp": ("OmnivampFlat", 1.0),
    "HealShieldPower": ("HealShieldPowerFlat", 1.0),
    "ManaAmp": ("ManaAmpFlat", 1.0),
    "DamageReduction": ("DmgReductionPct", 1.0),
    "AllSourceAPAmp": ("AllSourceApAmp", 1.0),
    "AllSourceADAmp": ("AllSourceAdAmp", 1.0),
    "MoveSpeed": ("MoveSpeedPct", 1.0),
}

BASE_COMPONENT_ALIAS_MAP: dict[str, str] = {
    "TFT_Item_BFSword": "TFT_Item_BFSword",
    "BFSword": "TFT_Item_BFSword",
    "1": "TFT_Item_BFSword",
    "TFT_Item_RecurveBow": "TFT_Item_RecurveBow",
    "RecurveBow": "TFT_Item_RecurveBow",
    "2": "TFT_Item_RecurveBow",
    "TFT_Item_NeedlesslyLargeRod": "TFT_Item_NeedlesslyLargeRod",
    "NeedlesslyLargeRod": "TFT_Item_NeedlesslyLargeRod",
    "3": "TFT_Item_NeedlesslyLargeRod",
    "TFT_Item_TearOfTheGoddess": "TFT_Item_TearOfTheGoddess",
    "TearOfTheGoddess": "TFT_Item_TearOfTheGoddess",
    "4": "TFT_Item_TearOfTheGoddess",
    "TFT_Item_ChainVest": "TFT_Item_ChainVest",
    "ChainVest": "TFT_Item_ChainVest",
    "5": "TFT_Item_ChainVest",
    "TFT_Item_NegatronCloak": "TFT_Item_NegatronCloak",
    "NegatronCloak": "TFT_Item_NegatronCloak",
    "6": "TFT_Item_NegatronCloak",
    "TFT_Item_GiantsBelt": "TFT_Item_GiantsBelt",
    "GiantsBelt": "TFT_Item_GiantsBelt",
    "7": "TFT_Item_GiantsBelt",
    "TFT_Item_Spatula": "TFT_Item_Spatula",
    "Spatula": "TFT_Item_Spatula",
    "8": "TFT_Item_Spatula",
    "TFT_Item_SparringGloves": "TFT_Item_SparringGloves",
    "SparringGloves": "TFT_Item_SparringGloves",
    "9": "TFT_Item_SparringGloves",
}


def default_manifest(set_id: str, patch: str) -> dict[str, Any]:
    """Builds the canonical S19 / 19.1b manifest.json structure (PLAN_v3.0 §5.1)."""
    return {
        "set_id": set_id,
        "patch": patch,
        "board": {
            "rows": 8,
            "cols": 7,
            "base_move_sec_per_hex": 0.45,
        },
        "overtime": {
            "start_sec": 30.0,
            "hard_draw_sec": 45.0,
            "per_sec_dmg_amp": 0.10,
            "per_sec_as_pct": 0.10,
            "per_sec_heal_shield_cut": 0.10,
            "per_sec_cc_cut": 0.10,
            "cut_cap": 0.70,
            "move_speed_bonus": 0.50,
        },
        "roles": {
            "Tank": {
                "mana_on_attack": 5.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.01,
                "post_mit_mana": 0.03,
                "target_priority": 3,
                "combat_start_buffs": [],
            },
            "Fighter": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
                "stage_scaling_as": {
                    "2": 0.05,
                    "3": 0.10,
                    "4": 0.20,
                    "5": 0.30,
                    "6": 0.30,
                },
                "combat_start_buffs": [],
            },
            "Assassin": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 1,
                "non_target_damage_reduction": 0.15,
                "combat_start_buffs": [],
            },
            "Marksman": {
                "mana_on_attack": 10.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
                "combat_start_buffs": [],
            },
            "Caster": {
                "mana_on_attack": 7.0,
                "mana_per_sec": 2.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
                "combat_start_buffs": [],
            },
            "Specialist": {
                "mana_on_attack": 0.0,
                "mana_per_sec": 0.0,
                "pre_mit_mana": 0.0,
                "post_mit_mana": 0.0,
                "target_priority": 2,
                "combat_start_buffs": [],
            },
        },
    }


def default_macro_rules(
    set_id: str, patch: str, unlockables: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Builds baseline S19 macro_rules.json skeleton."""
    return {
        "set_id": set_id,
        "patch": patch,
        "pool_sizes": [30, 25, 18, 10, 9],
        "shop_odds": {
            "1": [1.00, 0.00, 0.00, 0.00, 0.00],
            "2": [1.00, 0.00, 0.00, 0.00, 0.00],
            "3": [0.75, 0.25, 0.00, 0.00, 0.00],
            "4": [0.55, 0.30, 0.15, 0.00, 0.00],
            "5": [0.45, 0.33, 0.20, 0.02, 0.00],
            "6": [0.30, 0.40, 0.25, 0.05, 0.00],
            "7": [0.19, 0.30, 0.40, 0.10, 0.01],
            "8": [0.17, 0.24, 0.32, 0.24, 0.03],
            "9": [0.15, 0.18, 0.25, 0.30, 0.12],
            "10": [0.05, 0.10, 0.20, 0.40, 0.25],
        },
        "xp_to_next_level": {
            "1": 2,
            "2": 2,
            "3": 6,
            "4": 10,
            "5": 20,
            "6": 36,
            "7": 48,
            "8": 76,
            "9": 84,
        },
        "streak_gold": [
            {"min_streak": 2, "max_streak": 3, "bonus_gold": 1},
            {"min_streak": 4, "max_streak": 4, "bonus_gold": 2},
            {"min_streak": 5, "max_streak": 99, "bonus_gold": 3},
        ],
        "stage_player_damage": {
            "2": 2,
            "3": 5,
            "4": 8,
            "5": 10,
            "6": 12,
            "7": 15,
        },
        "round_timeline": [
            {"stage_round": "1-1", "stage": 1, "round": 1, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Opening Carousel"},
            {"stage_round": "1-2", "stage": 1, "round": 2, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions"},
            {"stage_round": "1-3", "stage": 1, "round": 3, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions"},
            {"stage_round": "1-4", "stage": 1, "round": 4, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions"},
            {"stage_round": "2-1", "stage": 2, "round": 1, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 1"},
            {"stage_round": "2-4", "stage": 2, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 2 Carousel"},
            {"stage_round": "2-7", "stage": 2, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Krugs"},
            {"stage_round": "3-2", "stage": 3, "round": 2, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 2"},
            {"stage_round": "3-4", "stage": 3, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 3 Carousel"},
            {"stage_round": "3-7", "stage": 3, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Wolves"},
            {"stage_round": "4-2", "stage": 4, "round": 2, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 3"},
            {"stage_round": "4-4", "stage": 4, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 4 Carousel"},
            {"stage_round": "4-7", "stage": 4, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Raptors"},
            {"stage_round": "5-4", "stage": 5, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 5 Carousel"},
            {"stage_round": "5-7", "stage": 5, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Elder Dragon"},
        ],
        "unlockable_champions": unlockables or [],
    }


def _snake_case(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower() or "value"


def _normalize_trait_id(raw_name: str) -> str:
    """Converts CDragon trait apiName or display name into a clean canonical trait ID."""
    cleaned = re.sub(r"^TFT\d*_", "", raw_name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", cleaned)
    return cleaned or raw_name.strip()


def fetch_cdragon_live(
    cdragon_patch: str = "latest",
    lang: str = "en_us",
    timeout_sec: float = 15.0,
    url_override: str | None = None,
) -> dict[str, Any]:
    """Fetches CommunityDragon TFT JSON over HTTPS with clean timeout/error propagation."""
    url = url_override or DEFAULT_CDRAGON_URL_TEMPLATE.format(
        cdragon_patch=cdragon_patch, lang=lang
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "TFT-Sim-CDragonSync/3.0 (Python-stdlib)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _locate_set_block(
    cdragon_data: dict[str, Any], set_number: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extracts (raw_champions, raw_traits) for a target TFT set from CDragon JSON."""
    num_digits = re.sub(r"[^0-9]", "", str(set_number))
    target_keys = {
        str(set_number),
        num_digits,
        f"TFTSet{num_digits}",
        f"S{num_digits}",
    }

    # Layout A: `sets` dictionary keyed by set number (e.g. "19")
    sets_obj = cdragon_data.get("sets")
    if isinstance(sets_obj, dict):
        for key, block in sets_obj.items():
            if str(key) in target_keys and isinstance(block, dict):
                return block.get("champions", []), block.get("traits", [])

    # Layout B: `setData` list of set blocks
    set_data = cdragon_data.get("setData")
    if isinstance(set_data, list):
        for block in set_data:
            if not isinstance(block, dict):
                continue
            b_num = str(block.get("number", ""))
            b_mut = str(block.get("mutator", ""))
            if b_num in target_keys or b_mut in target_keys:
                return block.get("champions", []), block.get("traits", [])

    # Layout C: top-level `champions` / `traits` filtered by TFT<num>_ prefix
    prefix = f"TFT{num_digits}_" if num_digits else ""
    raw_champs = [
        c
        for c in cdragon_data.get("champions", [])
        if isinstance(c, dict) and (not prefix or str(c.get("apiName", "")).startswith(prefix))
    ]
    raw_traits = [
        t
        for t in cdragon_data.get("traits", [])
        if isinstance(t, dict) and (not prefix or str(t.get("apiName", "")).startswith(prefix))
    ]
    return raw_champs, raw_traits


def _infer_role(raw_champ: dict[str, Any], traits: list[str], stats: dict[str, Any]) -> str:
    explicit = raw_champ.get("role")
    if isinstance(explicit, str):
        norm = explicit.strip().lower()
        role_lookup = {
            "tank": "Tank",
            "fighter": "Fighter",
            "bruiser": "Fighter",
            "assassin": "Assassin",
            "marksman": "Marksman",
            "adcarry": "Marksman",
            "caster": "Caster",
            "apcarry": "Caster",
            "mage": "Caster",
            "specialist": "Specialist",
            "support": "Specialist",
        }
        for key, mapped in role_lookup.items():
            if key in norm:
                return mapped

    trait_lower = {t.lower() for t in traits}
    rng = int(stats.get("range", 1) or 1)
    armor = float(stats.get("armor", 30.0) or 30.0)
    hp = float(stats.get("hp", 700.0) or 700.0)
    max_mana = float(stats.get("mana", 80.0) or 80.0)

    if trait_lower & {"renegade", "assassin", "crowddiver", "choreographer"} and rng <= 2:
        return "Assassin"
    if trait_lower & {"bodyguard", "juggernaut", "frontman", "guardian", "sentinel", "warden"}:
        return "Tank"
    if rng == 1 and (armor >= 45.0 or hp >= 900.0):
        return "Tank"
    if rng >= 3:
        if trait_lower & {"arcanist", "prodigy", "composer", "encore", "spellweaver", "dazzler"}:
            return "Caster"
        if trait_lower & {"swiftstriker", "trickshot", "hitmaker", "rapidfire", "bigshot"}:
            return "Marksman"
        return "Caster" if max_mana <= 80.0 else "Marksman"
    if max_mana == 0.0:
        return "Specialist"
    return "Fighter"


def _extract_star_array(raw_val: Any, multipliers: tuple[float, float, float]) -> list[float]:
    """Converts CDragon scalar or 1-indexed [0, s1, s2, s3, ...] array into [1*, 2*, 3*]."""
    if isinstance(raw_val, list):
        nums = [float(x) for x in raw_val if isinstance(x, (int, float))]
        if len(nums) >= 4 and abs(nums[0]) < 1e-6 and any(abs(v) > 1e-6 for v in nums[1:4]):
            return [round(nums[1], 4), round(nums[2], 4), round(nums[3], 4)]
        if len(nums) >= 3:
            return [round(nums[0], 4), round(nums[1], 4), round(nums[2], 4)]
        if len(nums) == 1:
            base = nums[0]
            return [round(base * m, 4) for m in multipliers]
        return [100.0, 150.0, 225.0]
    if isinstance(raw_val, (int, float)):
        base = float(raw_val)
        return [round(base * m, 4) for m in multipliers]
    return [100.0, 150.0, 225.0]


def _parse_spell_variables(ability: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for entry in ability.get("variables", []):
        if not isinstance(entry, dict):
            continue
        raw_name = str(entry.get("name", "")).strip()
        if not raw_name:
            continue
        key = _snake_case(raw_name)
        vals = _extract_star_array(entry.get("value"), (1.0, 1.5, 2.25))
        if any(abs(v) > 1e-6 for v in vals):
            out[key] = vals
    return out


def _synthesize_spell_skeleton(
    ability: dict[str, Any],
    role: str,
    range_hex: int,
    base_ad: float,
) -> tuple[dict[str, Any], str]:
    """Creates a compilable draft SpellDef + fidelity tag from CDragon ability variables & desc."""
    spell_name = str(ability.get("name") or "Draft Ability").strip()
    desc = str(ability.get("desc") or "").lower()
    svars = _parse_spell_variables(ability)

    dmg_type = "Magic"
    if "physical damage" in desc or "attack damage" in desc or role == "Marksman":
        dmg_type = "Physical"
    elif "true damage" in desc:
        dmg_type = "True"

    # Find primary damage/shield/heal variable keys if present.
    dmg_var = next(
        (k for k in svars if any(tok in k for tok in ("damage", "dmg", "ad_percent", "magic"))),
        None,
    )
    shield_var = next((k for k in svars if "shield" in k), None)
    heal_var = next((k for k in svars if "heal" in k), None)
    stun_var = next((k for k in svars if "stun" in k), None)

    steps: list[dict[str, Any]] = []
    fidelity = "todo"

    if shield_var:
        steps.append(
            {
                "op": "ApplyShield",
                "target": "Self",
                "base": {"var": shield_var},
                "max_hp_ratio": 0.0,
                "ap_ratio": 0.0,
                "duration_sec": 4.0,
            }
        )
        fidelity = "approx"

    if heal_var:
        steps.append(
            {
                "op": "ApplyHeal",
                "target": "Self",
                "base": {"var": heal_var},
                "max_hp_ratio": 0.0,
                "ap_ratio": 0.0,
            }
        )
        fidelity = "approx"

    if dmg_var:
        vals = svars[dmg_var]
        is_ratio = max(abs(v) for v in vals) <= 10.0 and dmg_type == "Physical"
        scale = "AdRatio" if is_ratio else "ApPct"
        if range_hex >= 3 or "missile" in desc or "bolt" in desc or "arrow" in desc:
            steps.append(
                {
                    "op": "SpawnProjectile",
                    "target": "CurrentTarget",
                    "damage_type": dmg_type,
                    "source_tag": "Spell",
                    "formula": [{"var": dmg_var, "scale": scale}],
                    "speed_hex_per_sec": 14.0,
                    "homing": True,
                    "can_crit": False,
                    "execute_threshold": None,
                    "aoe_radius_hex": None,
                }
            )
        else:
            steps.append(
                {
                    "op": "DealDamage",
                    "target": "CurrentTarget",
                    "damage_type": dmg_type,
                    "source_tag": "Spell",
                    "formula": [{"var": dmg_var, "scale": scale}],
                    "can_crit": False,
                    "execute_threshold": None,
                    "on_kill_inc_reg": None,
                }
            )
        fidelity = "approx"

    if stun_var:
        steps.append(
            {
                "op": "ApplyBuff",
                "target": "CurrentTarget",
                "policy": {"policy": "CrowdControlEnvelope"},
                "kind": {"kind": "CrowdControl"},
                "duration_sec": {"var": stun_var},
            }
        )

    # Guarantee every champion has at least one compilable step and valid var.
    if not steps:
        fallback_base = round(max(120.0, base_ad * 2.5), 1)
        svars["draft_damage"] = [
            fallback_base,
            round(fallback_base * 1.5, 1),
            round(fallback_base * 2.4, 1),
        ]
        steps.append(
            {
                "op": "DealDamage",
                "target": "CurrentTarget",
                "damage_type": dmg_type,
                "source_tag": "Spell",
                "formula": [{"var": "draft_damage", "scale": "ApPct"}],
                "can_crit": False,
                "execute_threshold": None,
                "on_kill_inc_reg": None,
            }
        )
        fidelity = "todo"

    spell = {
        "name": spell_name,
        "mana_lock_sec": 1.0,
        "lock_move": True,
        "lock_attack": True,
        "cc_policy": "Continue",
        "can_spell_crit": False,
        "vars": svars,
        "steps": steps,
    }
    return spell, fidelity


def _convert_champion(raw: dict[str, Any], known_traits: set[str]) -> dict[str, Any]:
    api_name = str(raw.get("apiName") or raw.get("characterName") or raw.get("name", "Unknown"))
    name = str(raw.get("name") or api_name).strip()
    cost = int(raw.get("cost") or 1)
    if cost not in (1, 2, 3, 4, 5, 7):
        cost = min(max(cost, 1), 5)

    raw_traits = raw.get("traits") or []
    traits = [_normalize_trait_id(str(t)) for t in raw_traits if str(t).strip()]
    traits = [t for t in traits if t in known_traits] if known_traits else traits
    if not traits and known_traits:
        traits = [sorted(known_traits)[0]]

    rstats = raw.get("stats") or {}
    hp_arr = _extract_star_array(rstats.get("hp", 700.0), (1.0, 1.8, 3.24))
    ad_raw = rstats.get("damage", rstats.get("attackDamage", 50.0))
    ad_arr = _extract_star_array(ad_raw, (1.0, 1.5, 2.25))
    range_hex = max(1, int(rstats.get("range") or 1))
    role = _infer_role(raw, traits, rstats)

    # Extract attack windup & projectile speed skeleton from CDragon fields if present.
    cast_t = rstats.get("attackCastTime")
    total_t = rstats.get("attackTotalTime")
    if isinstance(cast_t, (int, float)) and isinstance(total_t, (int, float)) and total_t > 0:
        windup = round(min(max(float(cast_t) / float(total_t), 0.12), 0.60), 4)
    else:
        windup = {"Marksman": 0.22, "Caster": 0.28, "Tank": 0.27}.get(role, 0.25)

    missile_spd = rstats.get("missileSpeed")
    if range_hex <= 1:
        proj_speed: float | None = None
    elif isinstance(missile_spd, (int, float)) and missile_spd > 0:
        # CDragon missileSpeed is in LoL units/sec (~180 units ~= 1 TFT hex).
        proj_speed = round(float(missile_spd) / 180.0, 2) if missile_spd > 40 else round(float(missile_spd), 2)
    else:
        proj_speed = 12.0

    ability = raw.get("ability") or {}
    spell, fidelity = _synthesize_spell_skeleton(ability, role, range_hex, ad_arr[0])

    unlock_cond = raw.get("unlockCondition") or raw.get("unlock_condition")

    return {
        "id": api_name,
        "name": name,
        "cost": cost,
        "fidelity": fidelity,
        "role": role,
        "traits": traits,
        "unlock_condition": unlock_cond,
        "stats": {
            "hp": hp_arr,
            "ad": ad_arr,
            "base_ap": 100.0,
            "armor": round(float(rstats.get("armor", 30.0) or 30.0), 2),
            "mr": round(float(rstats.get("magicResist", rstats.get("mr", 30.0)) or 30.0), 2),
            "attack_speed": round(max(0.25, float(rstats.get("attackSpeed", 0.70) or 0.70)), 3),
            "attack_windup_ratio": windup,
            "range_hex": range_hex,
            "aa_damage_type": "Physical",
            "aa_projectile_speed_hex": proj_speed,
            "crit_rate": round(float(rstats.get("critChance", 0.25) or 0.25), 3),
            "start_mana": round(float(rstats.get("initialMana", 0.0) or 0.0), 1),
            "max_mana": round(float(rstats.get("mana", 80.0) or 80.0), 1),
        },
        "spell": spell,
    }


def _convert_effects_to_modifiers(effects: dict[str, Any] | None) -> list[dict[str, Any]]:
    mods: list[dict[str, Any]] = []
    if not isinstance(effects, dict):
        return mods
    for raw_k, raw_v in effects.items():
        if not isinstance(raw_v, (int, float)) or isinstance(raw_v, bool):
            continue
        mapped = CDRAGON_STAT_MAP.get(raw_k)
        if mapped is None:
            continue
        stat_kind, scale = mapped
        val = float(raw_v) * scale
        # CDragon often stores percentage stats like AS=10 or CritChance=20 as integers > 2.0
        if stat_kind in ("AsPct", "CritRateFlat", "DmgAmpPct", "OmnivampFlat", "AdPct", "MaxHpPct") and abs(val) > 2.0:
            val = val / 100.0
        if abs(val) > 1e-6:
            mods.append({"stat": stat_kind, "value": round(val, 4)})
    return mods


def _classify_item(api_name: str, composition: list[Any] | None) -> str:
    low = api_name.lower()
    if api_name in BASE_COMPONENT_IDS:
        return "Component"
    if "radiant" in low:
        return "Radiant"
    if "artifact" in low or "ornn" in low:
        return "Artifact"
    if "emblem" in low:
        return "Emblem"
    if "consumable" in low or "remover" in low or "reforger" in low or "duplicator" in low:
        return "Consumable"
    if composition and len(composition) == 2:
        return "Completed"
    return "Completed"


def _convert_items_and_augments(
    raw_items: list[dict[str, Any]], known_traits: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items_out: list[dict[str, Any]] = []
    augments_out: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    seen_augs: set[str] = set()

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        api_name = str(entry.get("apiName") or "").strip()
        name = str(entry.get("name") or api_name).strip()
        if not api_name:
            continue

        if "augment" in api_name.lower():
            if api_name in seen_augs:
                continue
            seen_augs.add(api_name)
            tier = "Gold"
            low_icon = (str(entry.get("icon") or "") + " " + api_name).lower()
            if "tier1" in low_icon or "silver" in low_icon or api_name.endswith("1"):
                tier = "Silver"
            elif "tier3" in low_icon or "prismatic" in low_icon or api_name.endswith("3"):
                tier = "Prismatic"

            desc = str(entry.get("desc") or "").lower()
            kind = "Combat"
            if any(w in desc for w in ("gold", "xp", "reroll", "shop", "interest", "bench")):
                kind = "Economy"
            elif "emblem" in desc or "crown" in desc or "crest" in desc:
                kind = "Trait"

            mods = _convert_effects_to_modifiers(entry.get("effects"))
            augments_out.append(
                {
                    "id": api_name,
                    "name": name,
                    "tier": tier,
                    "kind": kind,
                    "fidelity": "approx" if mods else "todo",
                    "target_scope": "AllAllies",
                    "modifiers": mods,
                    "triggers": [],
                    "macro_hooks": [],
                }
            )
            continue

        if api_name in seen_items:
            continue
        raw_comp = entry.get("composition") or entry.get("from") or []
        recipe: list[str] | None = None
        if isinstance(raw_comp, list) and len(raw_comp) == 2:
            mapped_comp = [BASE_COMPONENT_ALIAS_MAP.get(str(c)) for c in raw_comp]
            if all(m is not None for m in mapped_comp):
                recipe = [str(mapped_comp[0]), str(mapped_comp[1])]

        cat = _classify_item(api_name, recipe)
        if cat == "Component":
            recipe = None

        grants_trait: str | None = None
        if cat == "Emblem":
            for t in known_traits:
                if t.lower() in api_name.lower() or t.lower() in name.lower().replace(" ", ""):
                    grants_trait = t
                    break

        mods = _convert_effects_to_modifiers(entry.get("effects"))
        seen_items.add(api_name)
        items_out.append(
            {
                "id": api_name,
                "name": name,
                "category": cat,
                "fidelity": "approx" if (mods or cat == "Component") else "todo",
                "unique": bool(entry.get("unique", cat in ("Emblem", "Artifact"))),
                "recipe": recipe,
                "grants_trait": grants_trait,
                "modifiers": mods,
                "triggers": [],
                "interceptors": [],
            }
        )

    # Ensure all 9 base components exist if any recipe references them.
    present_ids = {it["id"] for it in items_out}
    for comp_id in BASE_COMPONENT_IDS:
        if comp_id not in present_ids:
            items_out.insert(
                0,
                {
                    "id": comp_id,
                    "name": comp_id.replace("TFT_Item_", ""),
                    "category": "Component",
                    "fidelity": "todo",
                    "unique": False,
                    "recipe": None,
                    "grants_trait": None,
                    "modifiers": [],
                    "triggers": [],
                    "interceptors": [],
                },
            )

    return items_out, augments_out


def _convert_traits(raw_traits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    traits_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_traits:
        if not isinstance(raw, dict):
            continue
        api_name = str(raw.get("apiName") or raw.get("name") or "").strip()
        if not api_name:
            continue
        tid = _normalize_trait_id(api_name)
        if tid in seen:
            continue
        seen.add(tid)
        name = str(raw.get("name") or tid).strip()
        effects = raw.get("effects") or []
        breakpoints: list[dict[str, Any]] = []
        seen_min: set[int] = set()
        for eff in sorted(
            [e for e in effects if isinstance(e, dict)],
            key=lambda e: int(e.get("minUnits", 1) or 1),
        ):
            mu = max(1, int(eff.get("minUnits", 1) or 1))
            if mu in seen_min:
                continue
            seen_min.add(mu)
            mods = _convert_effects_to_modifiers(eff.get("variables"))
            breakpoints.append(
                {
                    "min_units": mu,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": mods,
                    "triggers": [],
                    "macro_hooks": [],
                }
            )
        if not breakpoints:
            breakpoints.append(
                {
                    "min_units": 1,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [],
                    "triggers": [],
                    "macro_hooks": [],
                }
            )
        has_mods = any(bp["modifiers"] for bp in breakpoints)
        traits_out.append(
            {
                "id": tid,
                "name": name,
                "fidelity": "approx" if has_mods else "todo",
                "breakpoints": breakpoints,
            }
        )
    return traits_out


def _apply_curated_overlay(
    extracted: list[dict[str, Any]],
    curated_list: list[dict[str, Any]],
    compare_keys: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Preserves curated exact implementations while flagging numeric changes as approx."""
    curated_by_id = {e["id"]: e for e in curated_list if isinstance(e, dict) and "id" in e}
    merged: list[dict[str, Any]] = []
    flagged: list[str] = []

    for item in extracted:
        eid = item["id"]
        if eid not in curated_by_id:
            merged.append(item)
            flagged.append(f"NEW:{eid}")
            continue

        curated = copy.deepcopy(curated_by_id[eid])
        changed = False
        for k in compare_keys:
            if item.get(k) != curated.get(k):
                changed = True
                if k == "stats" and isinstance(item.get("stats"), dict):
                    # Update core numeric stats while keeping curated attack_windup/projectile if set
                    for sk in ("hp", "ad", "armor", "mr", "attack_speed", "start_mana", "max_mana"):
                        if sk in item["stats"]:
                            curated["stats"][sk] = item["stats"][sk]
                elif k == "modifiers":
                    curated["modifiers"] = item["modifiers"]
        if changed:
            if curated.get("fidelity") == "exact":
                curated["fidelity"] = "approx"
            flagged.append(f"CHANGED:{eid}")
        merged.append(curated)

    return merged, flagged


def extract_from_cdragon(
    cdragon_data: dict[str, Any],
    set_number: str = "19",
    patch: str = "19.1b",
    overlay_dir: Path | None = None,
) -> dict[str, Any]:
    """Transforms a raw CommunityDragon TFT JSON dict into canonical tft-schema tables."""
    set_id = f"S{re.sub(r'[^0-9]', '', str(set_number)) or set_number}"
    raw_champs, raw_traits = _locate_set_block(cdragon_data, set_number)
    raw_items = cdragon_data.get("items", [])

    traits = _convert_traits(raw_traits)
    known_trait_ids = {t["id"] for t in traits}

    champions = [_convert_champion(rc, known_trait_ids) for rc in raw_champs]
    items, augments = _convert_items_and_augments(raw_items, known_trait_ids)

    overlay_flags: dict[str, list[str]] = {}
    if overlay_dir and overlay_dir.is_dir():
        c_path = overlay_dir / "champions.json"
        if c_path.exists():
            champions, overlay_flags["champions"] = _apply_curated_overlay(
                champions, json.loads(c_path.read_text(encoding="utf-8")), ("stats", "cost", "traits")
            )
        i_path = overlay_dir / "items.json"
        if i_path.exists():
            items, overlay_flags["items"] = _apply_curated_overlay(
                items, json.loads(i_path.read_text(encoding="utf-8")), ("modifiers", "recipe")
            )

    unlockables = [
        {
            "champion_id": ch["id"],
            "quest_id": f"quest_{_snake_case(ch['name'])}",
            "quest_code": idx + 1,
            "description": str(ch["unlock_condition"]),
            "min_stage": 2 if ch["cost"] <= 2 else (3 if ch["cost"] == 3 else 4),
            "target_count": 1,
            "condition_type": "BoardCondition",
            "personal_pool_weight": 1.0,
        }
        for idx, ch in enumerate(champions)
        if ch.get("unlock_condition") is not None
    ]

    return {
        "manifest": default_manifest(set_id, patch),
        "champions": champions,
        "items": items,
        "traits_and_augments": {"traits": traits, "augments": augments},
        "macro_rules": default_macro_rules(set_id, patch, unlockables),
        "overlay_flags": overlay_flags,
    }


def write_extracted_pack(tables: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Writes extracted JSON tables to `out_dir`, validates them, and writes `sync_report.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "manifest.json": tables["manifest"],
        "champions.json": tables["champions"],
        "items.json": tables["items"],
        "traits_and_augments.json": tables["traits_and_augments"],
        "macro_rules.json": tables["macro_rules"],
    }
    for fname, payload in file_map.items():
        (out_dir / fname).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    audit = validate_datapack(out_dir)
    report = {
        "audit": audit.to_dict(),
        "overlay_flags": tables.get("overlay_flags", {}),
    }
    (out_dir / "sync_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract draft tft-schema JSON tables from CommunityDragon TFT data."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--live",
        action="store_true",
        help="Fetch live JSON from raw.communitydragon.org/latest/cdragon/tft/",
    )
    src.add_argument(
        "--input",
        type=Path,
        help="Offline mode: read a local CommunityDragon TFT JSON dump",
    )
    parser.add_argument(
        "--fallback",
        type=Path,
        default=None,
        help="Optional local CDragon JSON to fall back to if --live fetch fails/times out",
    )
    parser.add_argument(
        "--cdragon-patch",
        default="latest",
        help="CommunityDragon URL patch segment (default: latest)",
    )
    parser.add_argument(
        "--lang",
        default="en_us",
        help="CommunityDragon locale filename without .json (default: en_us)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional explicit URL override for --live mode",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP timeout in seconds for --live mode (default: 15.0)",
    )
    parser.add_argument(
        "--set",
        dest="set_number",
        default="19",
        help="Target TFT set number (default: 19)",
    )
    parser.add_argument(
        "--patch",
        default="19.1b",
        help="Output manifest/macro patch label (default: 19.1b)",
    )
    parser.add_argument(
        "--overlay",
        type=Path,
        default=None,
        help="Optional existing curated data pack dir to preserve exact spells/triggers",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for emitted JSON tables",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cdragon_data: dict[str, Any]
    source_used = ""

    if args.live:
        try:
            cdragon_data = fetch_cdragon_live(
                cdragon_patch=args.cdragon_patch,
                lang=args.lang,
                timeout_sec=args.timeout,
                url_override=args.url,
            )
            source_used = args.url or DEFAULT_CDRAGON_URL_TEMPLATE.format(
                cdragon_patch=args.cdragon_patch, lang=args.lang
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if args.fallback and args.fallback.exists():
                print(
                    f"[cdragon-sync] Live fetch failed ({exc}); falling back to {args.fallback}",
                    file=sys.stderr,
                )
                cdragon_data = json.loads(args.fallback.read_text(encoding="utf-8"))
                source_used = f"fallback:{args.fallback}"
            else:
                print(f"[cdragon-sync] ERROR: live fetch failed ({exc}) and no fallback provided.", file=sys.stderr)
                return 2
    else:
        if not args.input.exists():
            print(f"[cdragon-sync] ERROR: input file not found: {args.input}", file=sys.stderr)
            return 2
        cdragon_data = json.loads(args.input.read_text(encoding="utf-8"))
        source_used = str(args.input)

    tables = extract_from_cdragon(
        cdragon_data,
        set_number=args.set_number,
        patch=args.patch,
        overlay_dir=args.overlay,
    )
    report = write_extracted_pack(tables, args.out)
    audit = validate_datapack(args.out)
    print(f"[cdragon-sync] Extracted from {source_used} -> {args.out}")
    print(audit.format_summary())
    if report["audit"]["error_count"] > 0:
        for err in report["audit"]["errors"][:20]:
            print(f"  [!] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
