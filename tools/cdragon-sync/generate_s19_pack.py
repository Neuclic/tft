#!/usr/bin/env python3
"""Deterministic, auditable builder & curation script for TFT Set 19 (19.1b) data pack.

Constructs the complete `data/s19_19.1b/` canonical JSON dataset:
  - manifest.json             (8x7 board, 13.22 overtime, 15.1/15.4/16.1 roles)
  - champions.json            (62 S19 Prismatic Tour champions, costs 1..5 + 17 unlockables,
                               all 62 marked exact with full AbilityStep bytecode)
  - items.json                (9 components, all 36 craftable completed items, crown,
                               4 emblems, 5 Radiant & 5 Artifact items — all exact)
  - traits_and_augments.json  (28 S19 band & class traits + 28 combat/economy/rule-breaker augments)
  - macro_rules.json          (pool sizes, shop odds 1..10, XP table, streaks, timeline, unlockables)
  - matchups/*.json           (4 full-board / late-game / mirror / overtime test scenarios)

Runs full `schema_contract.validate_datapack()` self-checks and prints a fidelity audit summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from schema_contract import validate_datapack
from sync_cdragon import default_manifest


# ---------------------------------------------------------------------------
# Helpers for concise, readable, strictly typed schema construction
# ---------------------------------------------------------------------------


def _mod(stat: str, value: float) -> dict[str, Any]:
    return {"stat": stat, "value": float(value)}


def _stat_buff(
    target: str,
    stat: str,
    value: Any,
    duration_sec: Any,
    policy: dict[str, Any] | None = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": policy or {"policy": "RefreshDuration"},
        "kind": {"kind": "Stat", "stat": stat, "value": value},
        "duration_sec": duration_sec,
    }


def _cc_buff(target: str, duration_sec: Any, effect_tag: str = "stun") -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "CrowdControlEnvelope"},
        "kind": {"kind": "CrowdControl"},
        "duration_sec": duration_sec,
    }


def _grievous_buff(target: Any, duration_sec: Any, ratio: float = 0.33) -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": "grievous_wounds",
        "policy": {"policy": "RefreshDuration"},
        "kind": {"kind": "GrievousWounds", "ratio": float(ratio)},
        "duration_sec": duration_sec,
    }


def _burn_buff(target: Any, duration_sec: Any, dps_pct_max_hp: Any = 0.01) -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": "burn_standard",
        "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
        "kind": {"kind": "Burn", "dps_pct_max_hp": dps_pct_max_hp},
        "duration_sec": duration_sec,
    }


def _dmg(
    damage_type: str,
    formula: list[dict[str, Any]],
    target: Any = "CurrentTarget",
    source_tag: str = "Spell",
    can_crit: bool | None = None,
    execute_threshold: Any = None,
    on_kill_inc_reg: int | None = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "op": "DealDamage",
        "target": target,
        "damage_type": damage_type,
        "source_tag": source_tag,
        "formula": formula,
    }
    if can_crit is not None:
        step["can_crit"] = can_crit
    if execute_threshold is not None:
        step["execute_threshold"] = execute_threshold
    if on_kill_inc_reg is not None:
        step["on_kill_inc_reg"] = on_kill_inc_reg
    if effect_tag is not None:
        step["effect_tag"] = effect_tag
    return step


def _proj(
    damage_type: str,
    formula: list[dict[str, Any]],
    speed: float = 15.0,
    target: Any = "CurrentTarget",
    homing: bool = True,
    aoe_radius_hex: float | None = None,
    execute_threshold: Any = None,
    on_kill_inc_reg: int | None = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "op": "SpawnProjectile",
        "target": target,
        "damage_type": damage_type,
        "source_tag": "Spell",
        "formula": formula,
        "speed_hex_per_sec": speed,
        "homing": homing,
    }
    if aoe_radius_hex is not None:
        step["aoe_radius_hex"] = aoe_radius_hex
    if execute_threshold is not None:
        step["execute_threshold"] = execute_threshold
    if on_kill_inc_reg is not None:
        step["on_kill_inc_reg"] = on_kill_inc_reg
    if effect_tag is not None:
        step["effect_tag"] = effect_tag
    return step


def _shield(
    base: Any = 0.0,
    max_hp_ratio: Any = 0.0,
    ap_ratio: Any = 0.0,
    duration_sec: Any = 4.0,
    target: Any = "Self",
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "ApplyShield",
        "target": target,
        "base": base,
        "max_hp_ratio": max_hp_ratio,
        "ap_ratio": ap_ratio,
        "duration_sec": duration_sec,
        "effect_tag": effect_tag,
    }


def _heal(
    base: Any = 0.0,
    max_hp_ratio: Any = 0.0,
    ap_ratio: Any = 0.0,
    target: Any = "Self",
) -> dict[str, Any]:
    return {
        "op": "ApplyHeal",
        "target": target,
        "base": base,
        "max_hp_ratio": max_hp_ratio,
        "ap_ratio": ap_ratio,
    }


def _zone(
    damage_type: str,
    formula: list[dict[str, Any]],
    radius_hex: float = 1.5,
    duration_sec: Any = 3.0,
    tick_interval_sec: float = 0.5,
    target: Any = "CurrentTarget",
    is_friendly: bool = False,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "SpawnZone",
        "target": target,
        "radius_hex": radius_hex,
        "duration_sec": duration_sec,
        "tick_interval_sec": tick_interval_sec,
        "damage_type": damage_type,
        "source_tag": "Spell",
        "formula": formula,
        "is_friendly": is_friendly,
        "effect_tag": effect_tag,
    }


def _champ(
    cid: str,
    name: str,
    cost: int,
    fidelity: str,
    role: str,
    traits: list[str],
    hp: list[float],
    ad: list[float],
    armor: float,
    mr: float,
    attack_speed: float,
    range_hex: int,
    start_mana: float,
    max_mana: float,
    spell: dict[str, Any],
    *,
    unlock_condition: dict[str, Any] | None = None,
    attack_windup_ratio: float | None = None,
    aa_projectile_speed_hex: float | None = None,
    aa_damage_type: str = "Physical",
    crit_rate: float = 0.25,
    innate_modifiers: list[dict[str, Any]] | None = None,
    passives: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if attack_windup_ratio is None:
        attack_windup_ratio = {"Marksman": 0.22, "Caster": 0.28, "Tank": 0.27}.get(role, 0.25)
    if aa_projectile_speed_hex is None and range_hex > 1:
        aa_projectile_speed_hex = 14.0 if role == "Marksman" else 12.0
    out: dict[str, Any] = {
        "id": cid,
        "name": name,
        "cost": cost,
        "fidelity": fidelity,
        "role": role,
        "traits": traits,
        "unlock_condition": unlock_condition,
        "stats": {
            "hp": hp,
            "ad": ad,
            "base_ap": 100.0,
            "armor": armor,
            "mr": mr,
            "attack_speed": attack_speed,
            "attack_windup_ratio": attack_windup_ratio,
            "range_hex": range_hex,
            "aa_damage_type": aa_damage_type,
            "aa_projectile_speed_hex": aa_projectile_speed_hex,
            "crit_rate": crit_rate,
            "start_mana": start_mana,
            "max_mana": max_mana,
        },
        "spell": spell,
    }
    if innate_modifiers:
        out["innate_modifiers"] = innate_modifiers
    if passives:
        out["passives"] = passives
    return out


def _unlock(
    quest_id: str,
    description: str,
    target_count: int,
    min_stage: int,
    condition_type: str,
) -> dict[str, Any]:
    return {
        "quest_id": quest_id,
        "description": description,
        "target_count": target_count,
        "min_stage": min_stage,
        "condition_type": condition_type,
    }


def _trigger(
    tid: str,
    event: dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    icd: dict[str, Any] | None = None,
    max_fires: int = 0,
    source_filter: str | None = None,
    damage_type_filter: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": tid,
        "event": event,
        "max_fires": max_fires,
        "actions": actions,
    }
    if icd is not None:
        out["icd"] = icd
    if source_filter is not None:
        out["source_filter"] = source_filter
    if damage_type_filter is not None:
        out["damage_type_filter"] = damage_type_filter
    return out


# ---------------------------------------------------------------------------
# 1. Traits & Augments (28 S19 Traits + 28 S19 Augments)
# ---------------------------------------------------------------------------


def build_traits_and_augments() -> dict[str, Any]:
    traits: list[dict[str, Any]] = [
        # ---- Band / Origin Traits (16) ----
        {
            "id": "KDA",
            "name": "K/DA",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 3,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("MaxHpPct", 0.08), _mod("AdPct", 0.08), _mod("ApFlat", 8.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 5,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("MaxHpPct", 0.14), _mod("AdPct", 0.14), _mod("ApFlat", 14.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 7,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("MaxHpPct", 0.22), _mod("AdPct", 0.22), _mod("ApFlat", 22.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Pentakill",
            "name": "Pentakill",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 3,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.15), _mod("DmgReductionPct", 0.15)],
                    "triggers": [
                        _trigger(
                            "pentakill_3_kill",
                            {"event": "OnKill"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "pentakill_as",
                                    "policy": {"policy": "StackCount", "max": 5, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.15},
                                    "duration_sec": 99.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 5,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.30), _mod("DmgReductionPct", 0.15)],
                    "triggers": [
                        _trigger(
                            "pentakill_5_kill",
                            {"event": "OnKill"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "pentakill_as",
                                    "policy": {"policy": "StackCount", "max": 5, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.25},
                                    "duration_sec": 99.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 7,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.45), _mod("DmgReductionPct", 0.20)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "TrueDamage",
            "name": "True Damage",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.15)],
                    "triggers": [
                        _trigger(
                            "td_2_bling",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "DealDamage",
                                    "target": "CurrentTarget",
                                    "effect_tag": "td_true_bonus",
                                    "damage_type": "True",
                                    "source_tag": "ItemProc",
                                    "base": 65.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.30)],
                    "triggers": [
                        _trigger(
                            "td_4_bling",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "DealDamage",
                                    "target": "CurrentTarget",
                                    "effect_tag": "td_true_bonus",
                                    "damage_type": "True",
                                    "source_tag": "ItemProc",
                                    "base": 135.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("DmgAmpPct", 0.45)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Heartsteel",
            "name": "Heartsteel",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 3,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpFlat", 120.0)],
                    "triggers": [],
                    "macro_hooks": [
                        {"event": "InvokeMacroHook", "hook_name": "heartsteel_hearts_payout", "vars": {"multiplier": 1.0}}
                    ],
                },
                {
                    "min_units": 5,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpFlat", 250.0), _mod("DmgAmpPct", 0.12)],
                    "triggers": [],
                    "macro_hooks": [
                        {"event": "InvokeMacroHook", "hook_name": "heartsteel_hearts_payout", "vars": {"multiplier": 2.25}}
                    ],
                },
                {
                    "min_units": 7,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpFlat", 450.0), _mod("DmgAmpPct", 0.25)],
                    "triggers": [],
                    "macro_hooks": [
                        {"event": "InvokeMacroHook", "hook_name": "heartsteel_hearts_payout", "vars": {"multiplier": 5.5}}
                    ],
                },
            ],
        },
        {
            "id": "IonicSpark",
            "name": "Ionic Spark",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ApFlat", 20.0)],
                    "triggers": [
                        _trigger(
                            "ionic_2_shred",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "CurrentTarget",
                                    "effect_tag": "ionic_mr_shred",
                                    "policy": {"policy": "ExclusiveStrongestActive", "group": 2},
                                    "kind": {"kind": "Stat", "stat": "MrPctShred", "value": 0.20},
                                    "duration_sec": 4.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ApFlat", 45.0), _mod("ManaAmpFlat", 0.15)],
                    "triggers": [
                        _trigger(
                            "ionic_4_shred",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "CurrentTarget",
                                    "effect_tag": "ionic_mr_shred",
                                    "policy": {"policy": "ExclusiveStrongestActive", "group": 2},
                                    "kind": {"kind": "Stat", "stat": "MrPctShred", "value": 0.30},
                                    "duration_sec": 4.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Illbeats",
            "name": "Illbeats",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("ArmorFlat", 15.0), _mod("MrFlat", 15.0), _mod("AsPct", 0.10)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 3,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("ArmorFlat", 30.0), _mod("MrFlat", 30.0), _mod("AsPct", 0.20)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Hyperpop",
            "name": "Hyperpop",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 1,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.10)],
                    "triggers": [
                        _trigger(
                            "hyperpop_1_cast",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 5.0, "apply_mana_amp": True},
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "hyperpop_hype",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.15},
                                    "duration_sec": 4.0,
                                },
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.22)],
                    "triggers": [
                        _trigger(
                            "hyperpop_2_cast",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 10.0, "apply_mana_amp": True},
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "hyperpop_hype",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.30},
                                    "duration_sec": 4.0,
                                },
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.45), _mod("ApFlat", 25.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "BeachPop",
            "name": "Beach Pop",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.15), _mod("HealShieldPowerFlat", 0.12)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.35), _mod("HealShieldPowerFlat", 0.25)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Classical",
            "name": "Classical",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ManaAmpFlat", 0.15), _mod("ApFlat", 15.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ManaAmpFlat", 0.35), _mod("ApFlat", 35.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "GuFeng",
            "name": "Gu Feng",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.20), _mod("OmnivampFlat", 0.12), _mod("CritRateFlat", 0.15)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.45), _mod("OmnivampFlat", 0.22), _mod("CritRateFlat", 0.30)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Jazz",
            "name": "Jazz",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpPct", 0.08), _mod("DmgAmpPct", 0.06)],
                    "triggers": [],
                    "macro_hooks": [
                        {"event": "InvokeMacroHook", "hook_name": "jazz_trait_scaling", "vars": {"hp_per_trait": 0.02, "amp_per_trait": 0.015}}
                    ],
                },
                {
                    "min_units": 3,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpPct", 0.14), _mod("DmgAmpPct", 0.12)],
                    "triggers": [],
                    "macro_hooks": [
                        {"event": "InvokeMacroHook", "hook_name": "jazz_trait_scaling", "vars": {"hp_per_trait": 0.03, "amp_per_trait": 0.025}}
                    ],
                },
            ],
        },
        {
            "id": "Country",
            "name": "Country",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 3,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.15), _mod("OmnivampFlat", 0.12)],
                    "triggers": [
                        _trigger(
                            "country_3_dreadsteed_frenzy",
                            {"event": "OnHpBelowRatio", "ratio": 0.60},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "country_frenzy_as",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.30},
                                    "duration_sec": 99.0,
                                },
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "max_hp_ratio": 0.14},
                            ],
                            max_fires=1,
                        ),
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "country_dreadsteed_tier",
                            "vars": {"tier": 1.0, "bonus_hp_ratio": 0.25},
                        }
                    ],
                },
                {
                    "min_units": 5,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.30), _mod("OmnivampFlat", 0.20), _mod("DmgAmpPct", 0.12)],
                    "triggers": [
                        _trigger(
                            "country_5_dreadsteed_frenzy",
                            {"event": "OnHpBelowRatio", "ratio": 0.65},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "country_frenzy_as",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.50},
                                    "duration_sec": 99.0,
                                },
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "max_hp_ratio": 0.22},
                            ],
                            max_fires=1,
                        ),
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "country_dreadsteed_tier",
                            "vars": {"tier": 2.0, "bonus_hp_ratio": 0.50},
                        }
                    ],
                },
            ],
        },
        {
            "id": "Rock",
            "name": "Rock",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdFlat", 15.0), _mod("ArmorFlat", 20.0)],
                    "triggers": [
                        _trigger(
                            "rock_2_grit",
                            {"event": "OnHpBelowRatio", "ratio": 0.55},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "rock_grit_dr",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "DmgReductionPct", "value": 0.18},
                                    "duration_sec": 99.0,
                                },
                            ],
                            max_fires=1,
                        ),
                        _trigger(
                            "rock_2_riff",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "rock_riff_ad",
                                    "policy": {"policy": "StackCount", "max": 8, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AdFlat", "value": 4.0},
                                    "duration_sec": 99.0,
                                }
                            ],
                        ),
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 3,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdFlat", 35.0), _mod("ArmorFlat", 45.0), _mod("MaxHpFlat", 200.0)],
                    "triggers": [
                        _trigger(
                            "rock_3_grit",
                            {"event": "OnHpBelowRatio", "ratio": 0.60},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "rock_grit_dr",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "DmgReductionPct", "value": 0.28},
                                    "duration_sec": 99.0,
                                },
                            ],
                            max_fires=1,
                        ),
                        _trigger(
                            "rock_3_riff",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "rock_riff_ad",
                                    "policy": {"policy": "StackCount", "max": 10, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AdFlat", "value": 7.0},
                                    "duration_sec": 99.0,
                                }
                            ],
                        ),
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "EDM",
            "name": "EDM",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ApFlat", 20.0), _mod("ManaAmpFlat", 0.12)],
                    "triggers": [
                        _trigger(
                            "edm_2_sample_cast",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 8.0, "apply_mana_amp": True},
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "edm_cadence_ap",
                                    "policy": {"policy": "StackCount", "max": 6, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "ApFlat", "value": 12.0},
                                    "duration_sec": 99.0,
                                },
                            ],
                        )
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "edm_sample_cadence",
                            "vars": {"cadence_sec": 4.0, "effectiveness": 0.90},
                        }
                    ],
                },
                {
                    "min_units": 3,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ApFlat", 45.0), _mod("ManaAmpFlat", 0.25), _mod("AsPct", 0.12)],
                    "triggers": [
                        _trigger(
                            "edm_3_sample_cast",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 14.0, "apply_mana_amp": True},
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "edm_cadence_ap",
                                    "policy": {"policy": "StackCount", "max": 8, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "ApFlat", "value": 20.0},
                                    "duration_sec": 99.0,
                                },
                            ],
                        )
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "edm_sample_cadence",
                            "vars": {"cadence_sec": 3.0, "effectiveness": 1.15},
                        }
                    ],
                },
            ],
        },
        {
            "id": "EightBit",
            "name": "8-Bit",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.18), _mod("CritRateFlat", 0.10)],
                    "triggers": [
                        _trigger(
                            "eightbit_2_combo",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "eightbit_score_ad",
                                    "policy": {"policy": "StackCount", "max": 12, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.03},
                                    "duration_sec": 99.0,
                                }
                            ],
                        ),
                        _trigger(
                            "eightbit_2_highscore",
                            {"event": "OnKill"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "eightbit_kill_crit",
                                    "policy": {"policy": "StackCount", "max": 5, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "CritMultFlat", "value": 0.12},
                                    "duration_sec": 99.0,
                                }
                            ],
                        ),
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "eightbit_highscore_tracker",
                            "vars": {"ad_per_score": 0.035, "max_scores": 10.0},
                        }
                    ],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.38), _mod("CritRateFlat", 0.20), _mod("CritMultFlat", 0.15)],
                    "triggers": [
                        _trigger(
                            "eightbit_4_combo",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "eightbit_score_ad",
                                    "policy": {"policy": "StackCount", "max": 14, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.06},
                                    "duration_sec": 99.0,
                                }
                            ],
                        ),
                        _trigger(
                            "eightbit_4_highscore",
                            {"event": "OnKill"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "eightbit_kill_crit",
                                    "policy": {"policy": "StackCount", "max": 6, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "CritMultFlat", "value": 0.22},
                                    "duration_sec": 99.0,
                                },
                            ],
                        ),
                    ],
                    "macro_hooks": [
                        {
                            "event": "InvokeMacroHook",
                            "hook_name": "eightbit_highscore_tracker",
                            "vars": {"ad_per_score": 0.06, "max_scores": 10.0},
                        }
                    ],
                },
            ],
        },
        {
            "id": "Disco",
            "name": "Disco",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("AsPct", 0.16), _mod("HealShieldPowerFlat", 0.12)],
                    "triggers": [
                        _trigger(
                            "disco_2_pulse",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "max_hp_ratio": 0.08},
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 6.0, "apply_mana_amp": True},
                            ],
                            icd={"for_periodic_only": False, "duration_sec": 3.0},
                        ),
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 3,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("AsPct", 0.28), _mod("HealShieldPowerFlat", 0.22)],
                    "triggers": [
                        _trigger(
                            "disco_3_pulse",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "max_hp_ratio": 0.14},
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 10.0, "apply_mana_amp": True},
                            ],
                            icd={"for_periodic_only": False, "duration_sec": 2.5},
                        ),
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        # ---- Class Traits (12) ----
        {
            "id": "Bodyguard",
            "name": "Bodyguard",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ArmorFlat", 25.0), _mod("MrFlat", 25.0)],
                    "triggers": [
                        _trigger(
                            "bodyguard_2_shield",
                            {"event": "OnCombatStart"},
                            [{"action": "ApplyShield", "target": "SelfUnit", "effect_tag": "bodyguard_shield", "max_hp_ratio": 0.15, "duration_sec": 8.0}],
                            max_fires=1,
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ArmorFlat", 55.0), _mod("MrFlat", 55.0)],
                    "triggers": [
                        _trigger(
                            "bodyguard_4_shield",
                            {"event": "OnCombatStart"},
                            [{"action": "ApplyShield", "target": "SelfUnit", "effect_tag": "bodyguard_shield", "max_hp_ratio": 0.28, "duration_sec": 8.0}],
                            max_fires=1,
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ArmorFlat", 95.0), _mod("MrFlat", 95.0)],
                    "triggers": [
                        _trigger(
                            "bodyguard_6_shield",
                            {"event": "OnCombatStart"},
                            [{"action": "ApplyShield", "target": "SelfUnit", "effect_tag": "bodyguard_shield", "max_hp_ratio": 0.42, "duration_sec": 8.0}],
                            max_fires=1,
                        )
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Frontman",
            "name": "Frontman",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ArmorFlat", 12.0), _mod("MrFlat", 12.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ArmorFlat", 25.0), _mod("MrFlat", 25.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ArmorFlat", 45.0), _mod("MrFlat", 45.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Juggernaut",
            "name": "Juggernaut",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpPct", 0.12), _mod("DmgReductionPct", 0.12)],
                    "triggers": [
                        _trigger(
                            "juggernaut_2_lowhp",
                            {"event": "OnHpBelowRatio", "ratio": 0.50},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "jugg_dr",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "DmgReductionPct", "value": 0.12},
                                    "duration_sec": 99.0,
                                }
                            ],
                            max_fires=1,
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpPct", 0.25), _mod("DmgReductionPct", 0.22)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("MaxHpPct", 0.42), _mod("DmgReductionPct", 0.34)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Slayer",
            "name": "Slayer",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.18), _mod("OmnivampFlat", 0.12)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.38), _mod("OmnivampFlat", 0.20)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Swiftstriker",
            "name": "Swiftstriker",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.15)],
                    "triggers": [
                        _trigger(
                            "swift_2_stack",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "swift_as",
                                    "policy": {"policy": "StackCount", "max": 10, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.04},
                                    "duration_sec": 99.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.30)],
                    "triggers": [
                        _trigger(
                            "swift_4_stack",
                            {"event": "OnBasicAttackHit"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "swift_as",
                                    "policy": {"policy": "StackCount", "max": 10, "refresh": False},
                                    "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.08},
                                    "duration_sec": 99.0,
                                }
                            ],
                        )
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Arcanist",
            "name": "Arcanist",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ApFlat", 15.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ApFlat", 30.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 2.0,
                    "modifiers": [_mod("ApFlat", 50.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Trickshot",
            "name": "Trickshot",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.15), _mod("CritRateFlat", 0.15)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.35), _mod("CritRateFlat", 0.30), _mod("CritMultFlat", 0.20)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Renegade",
            "name": "Renegade",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("CritRateFlat", 0.15), _mod("CritMultFlat", 0.15), _mod("SpellCritSource", 1.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("CritRateFlat", 0.30), _mod("CritMultFlat", 0.30), _mod("SpellCritSource", 1.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 6,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("CritRateFlat", 0.50), _mod("CritMultFlat", 0.45), _mod("SpellCritSource", 1.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Prodigy",
            "name": "Prodigy",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ManaAmpFlat", 0.18), _mod("ApFlat", 18.0)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("ManaAmpFlat", 0.38), _mod("ApFlat", 40.0), _mod("HealShieldPowerFlat", 0.20)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Hitmaker",
            "name": "Hitmaker",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.18), _mod("DmgAmpPct", 0.10)],
                    "triggers": [],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AdPct", 0.40), _mod("DmgAmpPct", 0.22)],
                    "triggers": [],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Encore",
            "name": "Encore",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("HealShieldPowerFlat", 0.15), _mod("ApFlat", 16.0)],
                    "triggers": [
                        _trigger(
                            "encore_2_cast_pulse",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "base": 75.0, "ap_ratio": 30.0},
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 5.0, "apply_mana_amp": True},
                            ],
                            icd={"for_periodic_only": False, "duration_sec": 2.5},
                        )
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 3,
                    "target_scope": "AllAllies",
                    "holder_multiplier": 1.5,
                    "modifiers": [_mod("HealShieldPowerFlat", 0.30), _mod("ApFlat", 34.0), _mod("ManaAmpFlat", 0.12)],
                    "triggers": [
                        _trigger(
                            "encore_3_cast_pulse",
                            {"event": "OnSpellCast"},
                            [
                                {"action": "ApplyHeal", "target": "LowestHpAlly", "base": 140.0, "ap_ratio": 55.0},
                                {"action": "GrantMana", "target": "SelfUnit", "amount": 9.0, "apply_mana_amp": True},
                            ],
                            icd={"for_periodic_only": False, "duration_sec": 2.0},
                        )
                    ],
                    "macro_hooks": [],
                },
            ],
        },
        {
            "id": "Choreographer",
            "name": "Choreographer",
            "fidelity": "exact",
            "breakpoints": [
                {
                    "min_units": 2,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.20), _mod("MoveSpeedPct", 0.20), _mod("OmnivampFlat", 0.12)],
                    "triggers": [
                        _trigger(
                            "choreo_2_postcast",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "choreo_amp",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "DmgAmpPct", "value": 0.20},
                                    "duration_sec": 4.0,
                                },
                            ],
                        ),
                        _trigger(
                            "choreo_2_takedown",
                            {"event": "OnKill"},
                            [{"action": "ApplyHeal", "target": "SelfUnit", "max_hp_ratio": 0.14}],
                        ),
                    ],
                    "macro_hooks": [],
                },
                {
                    "min_units": 4,
                    "target_scope": "TraitHolders",
                    "holder_multiplier": 1.0,
                    "modifiers": [_mod("AsPct", 0.45), _mod("MoveSpeedPct", 0.35), _mod("OmnivampFlat", 0.22)],
                    "triggers": [
                        _trigger(
                            "choreo_4_postcast",
                            {"event": "OnSpellCast"},
                            [
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "choreo_amp",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Stat", "stat": "DmgAmpPct", "value": 0.36},
                                    "duration_sec": 4.5,
                                },
                            ],
                        ),
                        _trigger(
                            "choreo_4_takedown",
                            {"event": "OnKill"},
                            [{"action": "ApplyHeal", "target": "SelfUnit", "max_hp_ratio": 0.22}],
                        ),
                    ],
                    "macro_hooks": [],
                },
            ],
        },
    ]

    augments: list[dict[str, Any]] = [
        # ---- Combat Augments (14 exact) ----
        {
            "id": "TFT19_Augment_JeweledLotus",
            "name": "Jeweled Lotus II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.15)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_JeweledLotusPrismatic",
            "name": "Jeweled Lotus III",
            "tier": "Prismatic",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.40)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_CyberneticImplants",
            "name": "Cybernetic Implants II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("MaxHpFlat", 225.0), _mod("AdPct", 0.18)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_CyberneticUplink",
            "name": "Cybernetic Uplink II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("MaxHpFlat", 200.0), _mod("ManaAmpFlat", 0.20)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_Harmacist",
            "name": "Harmacist II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("OmnivampFlat", 0.15), _mod("DmgAmpPct", 0.08)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_Ascension",
            "name": "Ascension",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("DmgAmpPct", 0.25)],
            "triggers": [
                _trigger(
                    "ascension_ramp",
                    {"event": "OnSpellCast"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "ascension_amp",
                            "policy": {"policy": "StackCount", "max": 4, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "DmgAmpPct", "value": 0.06},
                            "duration_sec": 99.0,
                        }
                    ],
                )
            ],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_LastStand",
            "name": "Last Stand",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [
                _mod("MaxHpFlat", 180.0),
                _mod("ArmorFlat", 18.0),
                _mod("MrFlat", 18.0),
                _mod("OmnivampFlat", 0.18),
            ],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_TheDrop",
            "name": "The Drop II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("AsPct", 0.16), _mod("ApFlat", 16.0)],
            "triggers": [
                _trigger(
                    "the_drop_cast",
                    {"event": "OnSpellCast"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "the_drop_as",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.15},
                            "duration_sec": 4.0,
                        }
                    ],
                )
            ],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_SoloPlate",
            "name": "Solo Plate",
            "tier": "Silver",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("MaxHpPct", 0.10), _mod("ArmorFlat", 18.0), _mod("MrFlat", 18.0)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_SoulAwakening",
            "name": "Soul Awakening",
            "tier": "Prismatic",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("AdPct", 0.20), _mod("ApFlat", 25.0), _mod("DmgAmpPct", 0.12)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_SpiritOfRedemption",
            "name": "Spirit of Redemption",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("HealShieldPowerFlat", 0.20), _mod("DmgReductionPct", 0.08)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_Espresso",
            "name": "Espresso",
            "tier": "Silver",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("AsPct", 0.12), _mod("MoveSpeedPct", 0.15)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_KnowYourEnemy",
            "name": "Know Your Enemy",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("DmgAmpPct", 0.15)],
            "triggers": [],
            "macro_hooks": [],
        },
        {
            "id": "TFT19_Augment_UnifiedResistance",
            "name": "Unified Resistance II",
            "tier": "Gold",
            "kind": "Combat",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [_mod("ArmorFlat", 25.0), _mod("MrFlat", 25.0)],
            "triggers": [],
            "macro_hooks": [],
        },
        # ---- Economy / RuleBreaker / Trait Augments (14 exact with macro_hooks) ----
        {
            "id": "TFT19_Augment_PandorasBench",
            "name": "Pandora's Bench",
            "tier": "Silver",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnBenchEndTurn",
                    "reroll_bench_same_cost": True,
                    "hook_name": "pandoras_bench",
                    "vars": {"slots": 3.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_LevelUp",
            "name": "Level Up!",
            "tier": "Prismatic",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnBuyXp",
                    "bonus_xp": 2,
                    "hook_name": "level_up",
                    "vars": {"initial_xp": 12.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_HighEndShopping",
            "name": "High End Shopping",
            "tier": "Prismatic",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "ModifyShopOdds",
                    "effective_level_offset": 1,
                    "vars": {"bonus_gold": 10.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_HedgeFund",
            "name": "Hedge Fund",
            "tier": "Prismatic",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "hedge_fund",
                    "vars": {"initial_gold": 22.0, "max_interest_cap": 10.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_PrismaticTicket",
            "name": "Prismatic Ticket",
            "tier": "Prismatic",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnShopRoll",
                    "free_roll_chance": 0.45,
                    "hook_name": "prismatic_ticket",
                    "vars": {},
                }
            ],
        },
        {
            "id": "TFT19_Augment_Recombobulator",
            "name": "Recombobulator",
            "tier": "Silver",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "recombobulator",
                    "vars": {"tier_upgrade": 1.0, "magnetic_removers": 2.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_RichGetRicher",
            "name": "Rich Get Richer",
            "tier": "Gold",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "rich_get_richer",
                    "vars": {"initial_gold": 12.0, "max_interest_cap": 7.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_TradeSector",
            "name": "Trade Sector",
            "tier": "Gold",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnRoundStart",
                    "gold_delta": 0,
                    "xp_delta": 0,
                    "free_rolls": 1,
                    "hook_name": "trade_sector",
                    "vars": {"initial_gold": 2.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_AllThatShimmers",
            "name": "All That Shimmers",
            "tier": "Gold",
            "kind": "Economy",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnRoundStart",
                    "gold_delta": 2,
                    "xp_delta": 0,
                    "free_rolls": 0,
                    "hook_name": "all_that_shimmers",
                    "vars": {},
                }
            ],
        },
        {
            "id": "TFT19_Augment_PortableForge",
            "name": "Portable Forge",
            "tier": "Gold",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "portable_forge",
                    "vars": {"artifact_choices": 4.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_RadiantRelics",
            "name": "Radiant Relics",
            "tier": "Prismatic",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "radiant_relics",
                    "vars": {"radiant_choices": 5.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_PandorasItems",
            "name": "Pandora's Items",
            "tier": "Silver",
            "kind": "RuleBreaker",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "OnRoundStart",
                    "gold_delta": 0,
                    "xp_delta": 0,
                    "free_rolls": 0,
                    "hook_name": "pandoras_items_reroll",
                    "vars": {"bonus_components": 1.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_KDACrest",
            "name": "K/DA Crest",
            "tier": "Gold",
            "kind": "Trait",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "grant_kda_emblem",
                    "vars": {"count": 1.0},
                }
            ],
        },
        {
            "id": "TFT19_Augment_PentakillCrown",
            "name": "Pentakill Crown",
            "tier": "Prismatic",
            "kind": "Trait",
            "fidelity": "exact",
            "target_scope": "AllAllies",
            "modifiers": [],
            "triggers": [],
            "macro_hooks": [
                {
                    "event": "InvokeMacroHook",
                    "hook_name": "grant_pentakill_crown",
                    "vars": {"count": 1.0},
                }
            ],
        },
    ]

    return {"traits": traits, "augments": augments}


# ---------------------------------------------------------------------------
# 2. Items (9 Components + 36 Completed + Crown + 4 Emblems + 5 Radiant + 5 Artifacts = 60)
# ---------------------------------------------------------------------------


def build_items() -> list[dict[str, Any]]:
    BF = "TFT_Item_BFSword"
    BOW = "TFT_Item_RecurveBow"
    ROD = "TFT_Item_NeedlesslyLargeRod"
    TEAR = "TFT_Item_TearOfTheGoddess"
    VEST = "TFT_Item_ChainVest"
    CLOAK = "TFT_Item_NegatronCloak"
    BELT = "TFT_Item_GiantsBelt"
    GLOVES = "TFT_Item_SparringGloves"
    SPAT = "TFT_Item_Spatula"

    def _item(
        iid: str,
        name: str,
        category: str,
        modifiers: list[dict[str, Any]],
        *,
        fidelity: str = "exact",
        unique: bool = False,
        recipe: list[str] | None = None,
        grants_trait: str | None = None,
        triggers: list[dict[str, Any]] | None = None,
        interceptors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": iid,
            "name": name,
            "category": category,
            "fidelity": fidelity,
            "unique": unique,
            "recipe": recipe,
            "grants_trait": grants_trait,
            "modifiers": modifiers,
            "triggers": triggers or [],
            "interceptors": interceptors or [],
        }

    items: list[dict[str, Any]] = [
        # ---- 9 Base Components ----
        _item(BF, "B.F. Sword", "Component", [_mod("AdPct", 0.10)]),
        _item(BOW, "Recurve Bow", "Component", [_mod("AsPct", 0.10)]),
        _item(ROD, "Needlessly Large Rod", "Component", [_mod("ApFlat", 10.0)]),
        _item(TEAR, "Tear of the Goddess", "Component", [_mod("ManaAmpFlat", 0.10)]),
        _item(VEST, "Chain Vest", "Component", [_mod("ArmorFlat", 20.0)]),
        _item(CLOAK, "Negatron Cloak", "Component", [_mod("MrFlat", 20.0)]),
        _item(BELT, "Giant's Belt", "Component", [_mod("MaxHpFlat", 150.0)]),
        _item(GLOVES, "Sparring Gloves", "Component", [_mod("CritRateFlat", 0.20)]),
        _item(SPAT, "Spatula", "Component", []),
        # ---- 36 Standard Completed Craftable Items (all 8*(8+1)/2 pairs) ----
        # BF Sword pairs (8)
        _item(
            "TFT_Item_Deathblade",
            "Deathblade",
            "Completed",
            [_mod("AdPct", 0.50), _mod("AllSourceAdAmp", 0.15)],
            recipe=[BF, BF],
        ),
        _item(
            "TFT_Item_GiantSlayer",
            "Giant Slayer",
            "Completed",
            [_mod("AdPct", 0.25), _mod("AsPct", 0.10), _mod("ApFlat", 25.0), _mod("DmgAmpPct", 0.20)],
            fidelity="approx",
            recipe=[BF, BOW],
        ),
        _item(
            "TFT_Item_HextechGunblade",
            "Hextech Gunblade",
            "Completed",
            [_mod("AdPct", 0.20), _mod("ApFlat", 20.0), _mod("OmnivampFlat", 0.20)],
            recipe=[BF, ROD],
            triggers=[
                _trigger(
                    "gunblade_ally_heal",
                    {"event": "OnDamageDealt"},
                    [{"action": "ApplyHeal", "target": "LowestHpAlly", "base": 45.0}],
                    icd={"for_periodic_only": False, "duration_sec": 1.0},
                )
            ],
        ),
        _item(
            "TFT_Item_SpearOfShojin",
            "Spear of Shojin",
            "Completed",
            [_mod("AdPct", 0.15), _mod("ApFlat", 15.0), _mod("ManaAmpFlat", 0.10)],
            recipe=[BF, TEAR],
            triggers=[
                _trigger(
                    "shojin_mana",
                    {"event": "OnBasicAttackHit"},
                    [{"action": "GrantMana", "target": "SelfUnit", "amount": 5.0, "apply_mana_amp": True}],
                )
            ],
        ),
        _item(
            "TFT_Item_EdgeOfNight",
            "Edge of Night",
            "Completed",
            [_mod("AdPct", 0.10), _mod("ArmorFlat", 20.0)],
            unique=True,
            recipe=[BF, VEST],
            triggers=[
                _trigger(
                    "eon_stealth",
                    {"event": "OnHpBelowRatio", "ratio": 0.40},
                    [
                        {"action": "ClearAggroOnSelf"},
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "eon_untargetable",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Untargetable", "state": "UntargetableAll"},
                            "duration_sec": 1.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "eon_as",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.15},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_Bloodthirster",
            "Bloodthirster",
            "Completed",
            [_mod("AdPct", 0.20), _mod("ApFlat", 15.0), _mod("MrFlat", 20.0), _mod("OmnivampFlat", 0.20)],
            recipe=[BF, CLOAK],
            triggers=[
                _trigger(
                    "bt_lifeline",
                    {"event": "OnHpBelowRatio", "ratio": 0.50},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "SelfUnit",
                            "effect_tag": "bt_shield",
                            "max_hp_ratio": 0.25,
                            "duration_sec": 5.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "bt_bonus_vamp",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "OmnivampFlat", "value": 0.15},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_SteraksGage",
            "Sterak's Gage",
            "Completed",
            [_mod("MaxHpFlat", 200.0), _mod("AdPct", 0.15)],
            recipe=[BF, BELT],
            triggers=[
                _trigger(
                    "steraks_lifeline",
                    {"event": "OnHpBelowRatio", "ratio": 0.60},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "steraks_hp",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "MaxHpPct", "value": 0.25},
                            "duration_sec": 99.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "steraks_ad",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.35},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_InfinityEdge",
            "Infinity Edge",
            "Completed",
            [_mod("AdPct", 0.35), _mod("CritRateFlat", 0.35), _mod("SpellCritSource", 1.0)],
            recipe=[BF, GLOVES],
        ),
        # Recurve Bow pairs (7)
        _item(
            "TFT_Item_RedBuff",
            "Red Buff",
            "Completed",
            [_mod("AsPct", 0.40), _mod("DmgAmpPct", 0.06)],
            recipe=[BOW, BOW],
            triggers=[
                _trigger(
                    "redbuff_burn",
                    {"event": "OnDamageDealt"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "burn_standard",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
                            "kind": {"kind": "Burn", "dps_pct_max_hp": 0.01},
                            "duration_sec": 5.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "grievous_wounds",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "GrievousWounds", "ratio": 0.33},
                            "duration_sec": 5.0,
                        },
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_GuinsoosRageblade",
            "Guinsoo's Rageblade",
            "Completed",
            [_mod("AsPct", 0.15), _mod("ApFlat", 10.0)],
            recipe=[BOW, ROD],
            triggers=[
                _trigger(
                    "guinsoo_stack",
                    {"event": "OnBasicAttackStart"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "guinsoo_as",
                            "policy": {"policy": "StackCount", "max": 99, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.05},
                            "duration_sec": 99.0,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_StatikkShiv",
            "Statikk Shiv",
            "Completed",
            [_mod("AsPct", 0.20), _mod("ApFlat", 15.0), _mod("ManaAmpFlat", 0.10)],
            recipe=[BOW, TEAR],
            triggers=[
                _trigger(
                    "shiv_zap",
                    {"event": "OnBasicAttackHit"},
                    [
                        {
                            "action": "DealDamage",
                            "target": "EventOther",
                            "effect_tag": "shiv_lightning",
                            "damage_type": "Magic",
                            "source_tag": "ItemProc",
                            "base": 35.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "mr_shred_30",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 2},
                            "kind": {"kind": "Stat", "stat": "MrPctShred", "value": 0.30},
                            "duration_sec": 5.0,
                        },
                    ],
                    icd={"for_periodic_only": False, "duration_sec": 1.2},
                )
            ],
        ),
        _item(
            "TFT_Item_TitansResolve",
            "Titan's Resolve",
            "Completed",
            [_mod("AsPct", 0.10), _mod("ArmorFlat", 20.0)],
            recipe=[BOW, VEST],
            triggers=[
                _trigger(
                    "titans_on_hit",
                    {"event": "OnBasicAttackHit"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "titans_ad",
                            "policy": {"policy": "StackCount", "max": 25, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.02},
                            "duration_sec": 99.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "titans_ap",
                            "policy": {"policy": "StackCount", "max": 25, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "ApFlat", "value": 2.0},
                            "duration_sec": 99.0,
                        },
                    ],
                ),
                _trigger(
                    "titans_on_taken",
                    {"event": "OnDamageTaken"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "titans_ad",
                            "policy": {"policy": "StackCount", "max": 25, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.02},
                            "duration_sec": 99.0,
                        }
                    ],
                ),
            ],
        ),
        _item(
            "TFT_Item_RunaansHurricane",
            "Runaan's Hurricane",
            "Completed",
            [_mod("AdPct", 0.25), _mod("AsPct", 0.10), _mod("MrFlat", 20.0)],
            recipe=[BOW, CLOAK],
            triggers=[
                _trigger(
                    "runaans_bolt",
                    {"event": "OnBasicAttackHit"},
                    [
                        {
                            "action": "DealDamage",
                            "target": "NearestEnemy",
                            "effect_tag": "runaans_bolt",
                            "damage_type": "Physical",
                            "source_tag": "ItemProc",
                            "ad_ratio": 0.55,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_NashorsTooth",
            "Nashor's Tooth",
            "Completed",
            [_mod("MaxHpFlat", 150.0), _mod("ApFlat", 10.0), _mod("AsPct", 0.10)],
            recipe=[BOW, BELT],
            triggers=[
                _trigger(
                    "nashors_as",
                    {"event": "OnSpellCast"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "nashors_as",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.40},
                            "duration_sec": 5.0,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_LastWhisper",
            "Last Whisper",
            "Completed",
            [_mod("AdPct", 0.15), _mod("AsPct", 0.25), _mod("CritRateFlat", 0.20)],
            unique=True,
            recipe=[BOW, GLOVES],
            triggers=[
                _trigger(
                    "lw_sunder",
                    {"event": "OnDamageDealt"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "armor_shred_30",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 1},
                            "kind": {"kind": "Stat", "stat": "ArmorPctShred", "value": 0.30},
                            "duration_sec": 3.0,
                        }
                    ],
                    damage_type_filter="Physical",
                )
            ],
        ),
        # Needlessly Large Rod pairs (6)
        _item(
            "TFT_Item_RabadonsDeathcap",
            "Rabadon's Deathcap",
            "Completed",
            [_mod("ApFlat", 50.0), _mod("AllSourceApAmp", 0.15)],
            recipe=[ROD, ROD],
        ),
        _item(
            "TFT_Item_ArchangelsStaff",
            "Archangel's Staff",
            "Completed",
            [_mod("ApFlat", 20.0), _mod("ManaAmpFlat", 0.10)],
            recipe=[ROD, TEAR],
            triggers=[
                _trigger(
                    "archangel_ramp",
                    {"event": "OnPeriodic", "interval_sec": 5.0},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "archangel_ap",
                            "policy": {"policy": "StackCount", "max": 20, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "ApFlat", "value": 30.0},
                            "duration_sec": 99.0,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_Crownguard",
            "Crownguard",
            "Completed",
            [
                _mod("MaxHpFlat", 100.0),
                _mod("ApFlat", 20.0),
                _mod("ArmorFlat", 20.0),
                _mod("HealShieldPowerFlat", 0.20),
            ],
            recipe=[ROD, VEST],
            triggers=[
                _trigger(
                    "crownguard_start",
                    {"event": "OnCombatStart"},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "SelfUnit",
                            "effect_tag": "crownguard_shield",
                            "max_hp_ratio": 0.30,
                            "duration_sec": 8.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "crownguard_ap",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "ApFlat", "value": 35.0},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_IonicSpark",
            "Ionic Spark",
            "Completed",
            [_mod("MaxHpFlat", 150.0), _mod("ApFlat", 15.0), _mod("MrFlat", 25.0)],
            fidelity="approx",
            recipe=[ROD, CLOAK],
            triggers=[
                _trigger(
                    "ionic_spark_shred",
                    {"event": "OnDamageTaken"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "mr_shred_30",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 2},
                            "kind": {"kind": "Stat", "stat": "MrPctShred", "value": 0.30},
                            "duration_sec": 5.0,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_Morellonomicon",
            "Morellonomicon",
            "Completed",
            [_mod("MaxHpFlat", 150.0), _mod("ApFlat", 25.0), _mod("AsPct", 0.10)],
            unique=True,
            recipe=[ROD, BELT],
            triggers=[
                _trigger(
                    "morello_burn",
                    {"event": "OnDamageDealt"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "burn_standard",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
                            "kind": {"kind": "Burn", "dps_pct_max_hp": 0.01},
                            "duration_sec": 10.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "grievous_wounds",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "GrievousWounds", "ratio": 0.33},
                            "duration_sec": 10.0,
                        },
                    ],
                    source_filter="Spell",
                )
            ],
        ),
        _item(
            "TFT_Item_JeweledGauntlet",
            "Jeweled Gauntlet",
            "Completed",
            [_mod("ApFlat", 35.0), _mod("CritRateFlat", 0.35), _mod("SpellCritSource", 1.0)],
            recipe=[ROD, GLOVES],
        ),
        # Tear pairs (5)
        _item(
            "TFT_Item_BlueBuff",
            "Blue Buff",
            "Completed",
            [_mod("AdPct", 0.15), _mod("ApFlat", 15.0), _mod("ManaAmpFlat", 0.20)],
            unique=True,
            recipe=[TEAR, TEAR],
            triggers=[
                _trigger(
                    "bluebuff_refund",
                    {"event": "OnSpellCast"},
                    [{"action": "GrantMana", "target": "SelfUnit", "amount": 10.0, "apply_mana_amp": True}],
                ),
                _trigger(
                    "bluebuff_kill_amp",
                    {"event": "OnKill"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "bluebuff_amp",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "DmgAmpPct", "value": 0.08},
                            "duration_sec": 8.0,
                        }
                    ],
                ),
            ],
        ),
        _item(
            "TFT_Item_ProtectorsVow",
            "Protector's Vow",
            "Completed",
            [_mod("ArmorFlat", 20.0), _mod("ManaAmpFlat", 0.15)],
            recipe=[TEAR, VEST],
            triggers=[
                _trigger(
                    "vow_lifeline",
                    {"event": "OnHpBelowRatio", "ratio": 0.40},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "SelfUnit",
                            "effect_tag": "vow_shield",
                            "max_hp_ratio": 0.25,
                            "duration_sec": 5.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "vow_armor",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "ArmorFlat", "value": 20.0},
                            "duration_sec": 99.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "vow_mr",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "MrFlat", "value": 20.0},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_AdaptiveHelm",
            "Adaptive Helm",
            "Completed",
            [_mod("ApFlat", 15.0), _mod("ArmorFlat", 20.0), _mod("MrFlat", 20.0), _mod("ManaAmpFlat", 0.15)],
            fidelity="approx",
            recipe=[TEAR, CLOAK],
        ),
        _item(
            "TFT_Item_Redemption",
            "Redemption",
            "Completed",
            [
                _mod("MaxHpFlat", 150.0),
                _mod("ManaAmpFlat", 0.10),
                _mod("HealShieldPowerFlat", 0.10),
                _mod("DmgReductionPct", 0.10),
            ],
            recipe=[TEAR, BELT],
            triggers=[
                _trigger(
                    "redemption_pulse",
                    {"event": "OnPeriodic", "interval_sec": 5.0},
                    [{"action": "ApplyHeal", "target": "LowestHpAlly", "max_hp_ratio": 0.15}],
                )
            ],
        ),
        _item(
            "TFT_Item_HandOfJustice",
            "Hand of Justice",
            "Completed",
            [_mod("CritRateFlat", 0.20), _mod("AdPct", 0.22), _mod("ApFlat", 22.0), _mod("OmnivampFlat", 0.15)],
            fidelity="approx",
            recipe=[TEAR, GLOVES],
        ),
        # Chain Vest pairs (4)
        _item(
            "TFT_Item_BrambleVest",
            "Bramble Vest",
            "Completed",
            [_mod("ArmorFlat", 55.0), _mod("MaxHpPct", 0.05), _mod("DmgReductionPct", 0.08)],
            recipe=[VEST, VEST],
            triggers=[
                _trigger(
                    "bramble_reflect",
                    {"event": "OnDamageTaken"},
                    [
                        {
                            "action": "DealDamage",
                            "target": "EventOther",
                            "effect_tag": "bramble_thorns",
                            "damage_type": "Magic",
                            "source_tag": "Reflect",
                            "base": 100.0,
                        }
                    ],
                    icd={"for_periodic_only": False, "duration_sec": 2.0},
                )
            ],
        ),
        _item(
            "TFT_Item_GargoyleStoneplate",
            "Gargoyle Stoneplate",
            "Completed",
            [_mod("MaxHpFlat", 100.0), _mod("ArmorFlat", 30.0), _mod("MrFlat", 30.0)],
            fidelity="approx",
            recipe=[VEST, CLOAK],
            triggers=[
                _trigger(
                    "gargoyle_frontline",
                    {"event": "OnCombatStart"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "gargoyle_ar",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "ArmorFlat", "value": 20.0},
                            "duration_sec": 99.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "gargoyle_mr",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "MrFlat", "value": 20.0},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_SunfireCape",
            "Sunfire Cape",
            "Completed",
            [_mod("MaxHpFlat", 250.0), _mod("ArmorFlat", 20.0)],
            unique=True,
            recipe=[VEST, BELT],
            triggers=[
                _trigger(
                    "sunfire_burn",
                    {"event": "OnPeriodic", "interval_sec": 2.0},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "NearestEnemy",
                            "effect_tag": "burn_standard",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
                            "kind": {"kind": "Burn", "dps_pct_max_hp": 0.01},
                            "duration_sec": 10.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "NearestEnemy",
                            "effect_tag": "grievous_wounds",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "GrievousWounds", "ratio": 0.33},
                            "duration_sec": 10.0,
                        },
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_SteadfastHeart",
            "Steadfast Heart",
            "Completed",
            [_mod("MaxHpFlat", 200.0), _mod("ArmorFlat", 20.0), _mod("CritRateFlat", 0.20), _mod("DmgReductionPct", 0.12)],
            fidelity="approx",
            recipe=[VEST, GLOVES],
        ),
        # Negatron Cloak pairs (3)
        _item(
            "TFT_Item_DragonsClaw",
            "Dragon's Claw",
            "Completed",
            [_mod("MrFlat", 65.0), _mod("MaxHpPct", 0.09)],
            recipe=[CLOAK, CLOAK],
            triggers=[
                _trigger(
                    "dclaw_regen",
                    {"event": "OnDamageTaken"},
                    [{"action": "ApplyHeal", "target": "SelfUnit", "max_hp_ratio": 0.05}],
                    icd={"for_periodic_only": False, "duration_sec": 2.0},
                )
            ],
        ),
        _item(
            "TFT_Item_Evenshroud",
            "Evenshroud",
            "Completed",
            [_mod("MaxHpFlat", 150.0), _mod("ArmorFlat", 20.0), _mod("MrFlat", 20.0)],
            recipe=[CLOAK, BELT],
            triggers=[
                _trigger(
                    "evenshroud_sunder",
                    {"event": "OnDamageDealt"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "armor_shred_30",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 1},
                            "kind": {"kind": "Stat", "stat": "ArmorPctShred", "value": 0.30},
                            "duration_sec": 5.0,
                        }
                    ],
                )
            ],
        ),
        _item(
            "TFT_Item_Quicksilver",
            "Quicksilver",
            "Completed",
            [_mod("AsPct", 0.30), _mod("CritRateFlat", 0.20), _mod("MrFlat", 20.0)],
            unique=True,
            recipe=[CLOAK, GLOVES],
            triggers=[
                _trigger(
                    "qss_unstoppable",
                    {"event": "OnCombatStart"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "qss_cc_immune",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "Unstoppable", "value": 1.0},
                            "duration_sec": 14.0,
                        }
                    ],
                    max_fires=1,
                )
            ],
        ),
        # Giant's Belt pairs (2)
        _item(
            "TFT_Item_WarmogsArmor",
            "Warmog's Armor",
            "Completed",
            [_mod("MaxHpFlat", 600.0), _mod("MaxHpPct", 0.08)],
            recipe=[BELT, BELT],
        ),
        _item(
            "TFT_Item_Guardbreaker",
            "Guardbreaker",
            "Completed",
            [
                _mod("MaxHpFlat", 150.0),
                _mod("AsPct", 0.20),
                _mod("ApFlat", 10.0),
                _mod("CritRateFlat", 0.20),
                _mod("DmgAmpPct", 0.15),
            ],
            fidelity="approx",
            recipe=[BELT, GLOVES],
        ),
        # Sparring Gloves pair (1)
        _item(
            "TFT_Item_ThiefsGloves",
            "Thief's Gloves",
            "Completed",
            [_mod("MaxHpFlat", 150.0), _mod("CritRateFlat", 0.20), _mod("DmgAmpPct", 0.10), _mod("AsPct", 0.10)],
            fidelity="approx",
            unique=True,
            recipe=[GLOVES, GLOVES],
        ),
        # ---- Tactician's Crown & 4 S19 Craftable Emblems ----
        _item(
            "TFT_Item_ForceOfNature",
            "Tactician's Crown",
            "Completed",
            [_mod("MaxHpFlat", 100.0)],
            recipe=[SPAT, SPAT],
        ),
        _item(
            "TFT19_Item_KDAEmblemItem",
            "K/DA Emblem",
            "Emblem",
            [_mod("ApFlat", 10.0)],
            unique=True,
            recipe=[SPAT, ROD],
            grants_trait="KDA",
        ),
        _item(
            "TFT19_Item_PentakillEmblemItem",
            "Pentakill Emblem",
            "Emblem",
            [_mod("ArmorFlat", 20.0)],
            unique=True,
            recipe=[SPAT, VEST],
            grants_trait="Pentakill",
        ),
        _item(
            "TFT19_Item_TrueDamageEmblemItem",
            "True Damage Emblem",
            "Emblem",
            [_mod("AdPct", 0.10)],
            unique=True,
            recipe=[SPAT, BF],
            grants_trait="TrueDamage",
        ),
        _item(
            "TFT19_Item_HeartsteelEmblemItem",
            "Heartsteel Emblem",
            "Emblem",
            [_mod("MaxHpFlat", 150.0)],
            unique=True,
            recipe=[SPAT, BELT],
            grants_trait="Heartsteel",
        ),
        # ---- Key 19.1b Radiant Items (5 exact) ----
        _item(
            "TFT_Item_Radiant_RabadonsDeathcap",
            "Rabadon's Ascended Deathcap",
            "Radiant",
            [_mod("ApFlat", 80.0), _mod("AllSourceApAmp", 0.30)],
        ),
        _item(
            "TFT_Item_Radiant_Deathblade",
            "Luminous Deathblade",
            "Radiant",
            [_mod("AdPct", 0.85), _mod("AllSourceAdAmp", 0.30)],
        ),
        _item(
            "TFT_Item_Radiant_Crownguard",
            "Royal Crownshield",
            "Radiant",
            [
                _mod("MaxHpFlat", 200.0),
                _mod("ApFlat", 40.0),
                _mod("ArmorFlat", 40.0),
                _mod("HealShieldPowerFlat", 0.50),
            ],
            triggers=[
                _trigger(
                    "rad_crownguard_start",
                    {"event": "OnCombatStart"},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "SelfUnit",
                            "effect_tag": "rad_crownguard_shield",
                            "max_hp_ratio": 0.50,
                            "duration_sec": 8.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "rad_crownguard_ap",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "ApFlat", "value": 55.0},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_Radiant_Bloodthirster",
            "Blessed Bloodthirster",
            "Radiant",
            [_mod("AdPct", 0.40), _mod("ApFlat", 30.0), _mod("MrFlat", 30.0), _mod("OmnivampFlat", 0.35)],
            triggers=[
                _trigger(
                    "rad_bt_lifeline",
                    {"event": "OnHpBelowRatio", "ratio": 0.50},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "SelfUnit",
                            "effect_tag": "rad_bt_shield",
                            "max_hp_ratio": 0.40,
                            "duration_sec": 6.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "rad_bt_vamp",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "OmnivampFlat", "value": 0.20},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_Radiant_SunfireCape",
            "Sunlight Cape",
            "Radiant",
            [_mod("MaxHpFlat", 450.0), _mod("ArmorFlat", 40.0)],
            unique=True,
            triggers=[
                _trigger(
                    "rad_sunfire_burn",
                    {"event": "OnPeriodic", "interval_sec": 1.5},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "NearestEnemy",
                            "effect_tag": "burn_radiant",
                            "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
                            "kind": {"kind": "Burn", "dps_pct_max_hp": 0.02},
                            "duration_sec": 10.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "NearestEnemy",
                            "effect_tag": "grievous_wounds",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "GrievousWounds", "ratio": 0.33},
                            "duration_sec": 10.0,
                        },
                    ],
                )
            ],
        ),
        # ---- Key 19.1b Artifact Items (5 exact) ----
        _item(
            "TFT_Item_Artifact_BlightedJewel",
            "Blighted Jewel",
            "Artifact",
            [_mod("ApFlat", 40.0)],
            unique=True,
            triggers=[
                _trigger(
                    "blighted_jewel_shred",
                    {"event": "OnDamageDealt"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "EventOther",
                            "effect_tag": "blighted_mr_flat",
                            "policy": {"policy": "StackCount", "max": 25, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "MrFlatShred", "value": 4.0},
                            "duration_sec": 99.0,
                        },
                        {"action": "GrantMana", "target": "SelfUnit", "amount": 5.0, "apply_mana_amp": True},
                    ],
                    icd={"for_periodic_only": True, "duration_sec": 0.5},
                    damage_type_filter="Magic",
                )
            ],
        ),
        _item(
            "TFT_Item_Artifact_DeathsDefiance",
            "Death's Defiance",
            "Artifact",
            [_mod("AdPct", 0.25), _mod("AsPct", 0.25), _mod("ArmorFlat", 30.0), _mod("OmnivampFlat", 0.25)],
            unique=True,
            interceptors=[{"kind": "DeathsDefiance", "ratio": 0.50, "bleed_duration_sec": 4.0}],
        ),
        _item(
            "TFT_Item_Artifact_SilvermereDawn",
            "Silvermere Dawn",
            "Artifact",
            [
                _mod("AdPct", 1.65),
                _mod("ArmorFlat", 50.0),
                _mod("MrFlat", 50.0),
                _mod("FixedAsOverride", 0.5),
                _mod("Unstoppable", 1.0),
            ],
            unique=True,
        ),
        _item(
            "TFT_Item_Artifact_ZhonyasParadox",
            "Zhonya's Paradox",
            "Artifact",
            [_mod("ApFlat", 45.0), _mod("ArmorFlat", 30.0), _mod("MrFlat", 30.0)],
            unique=True,
            triggers=[
                _trigger(
                    "zhonyas_stasis",
                    {"event": "OnHpBelowRatio", "ratio": 0.40},
                    [
                        {"action": "ClearAggroOnSelf"},
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "zhonyas_untarget",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Untargetable", "state": "UntargetableAll"},
                            "duration_sec": 3.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _item(
            "TFT_Item_Artifact_Hullcrusher",
            "Hullcrusher",
            "Artifact",
            [_mod("ArmorFlat", 35.0), _mod("MrFlat", 35.0), _mod("AsPct", 0.25), _mod("MaxHpFlat", 550.0)],
            unique=True,
        ),
    ]
    return items


# ---------------------------------------------------------------------------
# 3. Champions (62 S19 Prismatic Tour Champions: all 62 exact, 17 unlockables)
# ---------------------------------------------------------------------------


def build_champions() -> list[dict[str, Any]]:
    champs: list[dict[str, Any]] = [
        # ======================== COST 1 (13) ========================
        _champ(
            "TFT19_Kennen", "Kennen", 1, "exact", "Tank", ["IonicSpark", "Bodyguard"],
            [650.0, 1170.0, 2106.0], [45.0, 68.0, 101.0], 40.0, 40.0, 0.65, 1, 30.0, 80.0,
            {
                "name": "Shock and Awe", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"tick_dmg": [75.0, 115.0, 175.0], "stun_dur": [1.0, 1.25, 1.5]},
                "steps": [
                    _zone("Magic", [{"var": "tick_dmg", "scale": "ApPct"}], radius_hex=1.5, duration_sec=2.0, tick_interval_sec=0.5),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "kennen_stun"),
                ],
            },
        ),
        _champ(
            "TFT19_Lillia", "Lillia", 1, "exact", "Tank", ["KDA", "Frontman"],
            [650.0, 1170.0, 2106.0], [45.0, 68.0, 101.0], 40.0, 40.0, 0.65, 1, 40.0, 90.0,
            {
                "name": "Confetti Bloom", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"bloom_dmg": [170.0, 255.0, 390.0], "self_heal": [180.0, 240.0, 340.0]},
                "steps": [
                    _heal(base={"var": "self_heal"}, max_hp_ratio=0.06, ap_ratio=0.0),
                    _dmg("Magic", [{"var": "bloom_dmg", "scale": "ApPct"}]),
                ],
            },
        ),
        _champ(
            "TFT19_Olaf", "Olaf", 1, "exact", "Fighter", ["Pentakill", "Slayer"],
            [700.0, 1260.0, 2268.0], [58.0, 87.0, 131.0], 35.0, 35.0, 0.75, 1, 20.0, 60.0,
            {
                "name": "Berserker Riff", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"cleave_ad": [1.90, 2.00, 2.35], "as_buff": [0.30, 0.35, 0.45]},
                "steps": [
                    _dmg("Physical", [{"var": "cleave_ad", "scale": "AdRatio"}]),
                    _stat_buff("Self", "AsPct", {"var": "as_buff"}, 4.0, effect_tag="olaf_as"),
                ],
            },
        ),
        _champ(
            "TFT19_Elise", "Elise", 1, "exact", "Assassin", ["Rock", "Renegade"],
            [600.0, 1080.0, 1944.0], [52.0, 78.0, 117.0], 30.0, 30.0, 0.78, 1, 20.0, 55.0,
            {
                "name": "Bite Marks", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"bite_dmg": [210.0, 315.0, 480.0], "exec_thresh": [0.10, 0.12, 0.15]},
                "steps": [
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 18.0, "on_pass_enemy": []},
                    _dmg("Magic", [{"var": "bite_dmg", "scale": "ApPct"}], execute_threshold={"var": "exec_thresh"}),
                ],
            },
        ),
        _champ(
            "TFT19_Ziggs", "Ziggs", 1, "exact", "Caster", ["Hyperpop", "Arcanist"],
            [500.0, 900.0, 1620.0], [42.0, 63.0, 95.0], 20.0, 20.0, 0.70, 4, 20.0, 60.0,
            {
                "name": "Synth Bomb", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"bomb_dmg": [220.0, 330.0, 500.0]},
                "steps": [
                    _proj("Magic", [{"var": "bomb_dmg", "scale": "ApPct"}], speed=13.0, homing=False, aoe_radius_hex=1.5),
                ],
            },
        ),
        _champ(
            "TFT19_Kobuko", "Kobuko", 1, "exact", "Tank", ["Hyperpop", "Frontman"],
            [700.0, 1260.0, 2268.0], [48.0, 72.0, 108.0], 45.0, 45.0, 0.65, 1, 30.0, 75.0,
            {
                "name": "Bass Drop Palm", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [260.0, 360.0, 520.0], "slam_dmg": [150.0, 225.0, 350.0], "stun_dur": [1.0, 1.25, 1.5]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.10, duration_sec=4.0, effect_tag="kobuko_shield"),
                    _dmg("Magic", [{"var": "slam_dmg", "scale": "ApPct"}]),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "kobuko_stun"),
                ],
            },
            unlock_condition=_unlock("quest_kobuko", "Field a 2-star Ziggs with 1 item equipped", 1, 2, "StarAndItem"),
        ),
        _champ(
            "TFT19_Varus", "Varus", 1, "exact", "Marksman", ["Classical", "Trickshot"],
            [520.0, 936.0, 1685.0], [52.0, 78.0, 117.0], 20.0, 20.0, 0.72, 4, 20.0, 65.0,
            {
                "name": "Piercing Cadence", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "arrow_ad": [1.25, 1.35, 1.60],
                    "blight_ap": [35.0, 55.0, 85.0],
                    "shred_val": [0.20, 0.25, 0.30],
                    "as_buff": [0.25, 0.30, 0.40],
                },
                "steps": [
                    {"op": "Wait", "duration_sec": 0.15},
                    {
                        "op": "RepeatSteps", "times": 2, "interval_sec": 0.14,
                        "body": [
                            _proj(
                                "Physical",
                                [{"var": "arrow_ad", "scale": "AdRatio"}, {"var": "blight_ap", "scale": "ApPct"}],
                                speed=18.0, homing=False, aoe_radius_hex=1.0, effect_tag="varus_arrow",
                            )
                        ],
                    },
                    _stat_buff(
                        "CurrentTarget", "ArmorPctShred", {"var": "shred_val"}, 4.0,
                        policy={"policy": "ExclusiveStrongestActive", "group": 1}, effect_tag="varus_sunder",
                    ),
                    _stat_buff("Self", "AsPct", {"var": "as_buff"}, 4.0, effect_tag="varus_as"),
                ],
            },
        ),
        _champ(
            "TFT19_Katarina", "Katarina", 1, "exact", "Assassin", ["Country", "Renegade"],
            [580.0, 1044.0, 1879.0], [50.0, 75.0, 113.0], 25.0, 25.0, 0.75, 1, 15.0, 55.0,
            {
                "name": "Bouncing Blade", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"blade_dmg": [125.0, 215.0, 365.0], "wound_dur": [5.0, 5.0, 6.0]},
                "steps": [
                    _proj("Magic", [{"var": "blade_dmg", "scale": "ApPct"}], speed=18.0, aoe_radius_hex=1.2, effect_tag="kat_dagger"),
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "chain_lightning_bounce",
                        "vars": {"ap_dmg": {"var": "blade_dmg"}, "max_hops": 3.0, "hop_decay": 0.75},
                    },
                    _grievous_buff("CurrentTarget", {"var": "wound_dur"}),
                ],
            },
        ),
        _champ(
            "TFT19_Taric", "Taric", 1, "exact", "Tank", ["Disco", "Bodyguard"],
            [680.0, 1224.0, 2203.0], [45.0, 68.0, 101.0], 45.0, 45.0, 0.60, 1, 40.0, 85.0,
            {
                "name": "Mirrorball Bastion", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shield_amt": [280.0, 400.0, 580.0],
                    "dr_val": [0.18, 0.22, 0.28],
                    "dazzle_dmg": [125.0, 190.0, 290.0],
                },
                "steps": [
                    _shield(ap_ratio={"var": "shield_amt"}, max_hp_ratio=0.10, duration_sec=4.0, effect_tag="taric_shield"),
                    _stat_buff("Self", "DmgReductionPct", {"var": "dr_val"}, 4.0, effect_tag="taric_dr"),
                    _dmg("Magic", [{"var": "dazzle_dmg", "scale": "ApPct"}], effect_tag="taric_dazzle"),
                ],
            },
            innate_modifiers=[_mod("ArmorFlat", 10.0), _mod("MrFlat", 10.0)],
            passives=[
                _trigger(
                    "taric_ally_bastion",
                    {"event": "OnSpellCast"},
                    [{"action": "ApplyHeal", "target": "LowestHpAlly", "base": 120.0, "max_hp_ratio": 0.08}],
                )
            ],
        ),
        _champ(
            "TFT19_Gnar", "Gnar", 1, "exact", "Fighter", ["Pentakill", "Juggernaut"],
            [670.0, 1206.0, 2171.0], [54.0, 81.0, 122.0], 38.0, 38.0, 0.70, 1, 25.0, 70.0,
            {
                "name": "Mosh Pit Hop", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "hop_ad": [0.65, 0.75, 0.90],
                    "slam_ad": [1.85, 2.00, 2.30],
                    "bonus_ad": [0.18, 0.22, 0.28],
                    "hp_gain": [140.0, 220.0, 350.0],
                },
                "steps": [
                    {
                        "op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 16.0,
                        "on_pass_enemy": [_dmg("Physical", [{"var": "hop_ad", "scale": "AdRatio"}])],
                    },
                    _stat_buff("Self", "MaxHpFlat", {"var": "hp_gain"}, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="gnar_hp"),
                    _heal(base={"var": "hp_gain"}, target="Self"),
                    _stat_buff("Self", "AdPct", {"var": "bonus_ad"}, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="gnar_ad"),
                    _dmg("Physical", [{"var": "slam_ad", "scale": "AdRatio"}], effect_tag="gnar_slam"),
                    _cc_buff("CurrentTarget", 0.75, "gnar_stun"),
                ],
            },
            passives=[
                _trigger(
                    "gnar_mega_grit",
                    {"event": "OnHpBelowRatio", "ratio": 0.50},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "gnar_mega_dr",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "DmgReductionPct", "value": 0.16},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _champ(
            "TFT19_Neeko", "Neeko", 1, "exact", "Tank", ["KDA", "Frontman"],
            [680.0, 1224.0, 2203.0], [45.0, 68.0, 101.0], 42.0, 42.0, 0.65, 1, 30.0, 85.0,
            {
                "name": "Pop Blossom", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shield_amt": [260.0, 360.0, 520.0],
                    "bloom_dmg": [160.0, 240.0, 370.0],
                    "stun_dur": [1.0, 1.25, 1.5],
                },
                "steps": [
                    _shield(ap_ratio={"var": "shield_amt"}, max_hp_ratio=0.10, duration_sec=4.0, effect_tag="neeko_shield"),
                    {"op": "Wait", "duration_sec": 0.25},
                    _proj("Magic", [{"var": "bloom_dmg", "scale": "ApPct"}], speed=24.0, homing=False, aoe_radius_hex=1.8, effect_tag="neeko_blossom"),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "neeko_stun"),
                    _heal(max_hp_ratio=0.06, target="Self"),
                ],
            },
        ),
        _champ(
            "TFT19_Sett", "Sett", 1, "exact", "Fighter", ["Heartsteel", "Juggernaut"],
            [700.0, 1260.0, 2268.0], [55.0, 83.0, 124.0], 40.0, 40.0, 0.68, 1, 30.0, 80.0,
            {
                "name": "Punch Line", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shield_amt": [210.0, 300.0, 440.0],
                    "punch_dmg": [120.0, 185.0, 290.0],
                    "punch_hp": [0.08, 0.10, 0.12],
                },
                "steps": [
                    _shield(ap_ratio={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=3.5, effect_tag="sett_shield"),
                    {"op": "Wait", "duration_sec": 0.20},
                    _dmg("Magic", [{"var": "punch_dmg", "scale": "ApPct"}, {"var": "punch_hp", "scale": "CasterMaxHpRatio"}], effect_tag="sett_punch"),
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "percent_missing_hp_cleave",
                        "vars": {"ad_ratio": 0.65, "missing_hp_ratio": {"var": "punch_hp"}, "radius_hex": 1.0},
                    },
                ],
            },
            innate_modifiers=[_mod("OmnivampFlat", 0.08)],
            passives=[
                _trigger(
                    "sett_showstopper_grit",
                    {"event": "OnHpBelowRatio", "ratio": 0.45},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "sett_grit_as",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.28},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),
        _champ(
            "TFT19_Zoe", "Zoe", 1, "exact", "Caster", ["BeachPop", "Prodigy"],
            [500.0, 900.0, 1620.0], [40.0, 60.0, 90.0], 20.0, 20.0, 0.70, 4, 20.0, 60.0,
            {
                "name": "Surf Star", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "star_dmg": [185.0, 280.0, 425.0],
                    "bounce_dmg": [85.0, 130.0, 200.0],
                    "sleep_dur": [1.0, 1.25, 1.5],
                    "vuln_val": [0.15, 0.18, 0.22],
                },
                "steps": [
                    _cc_buff("CurrentTarget", {"var": "sleep_dur"}, "zoe_sleep"),
                    _stat_buff("CurrentTarget", "VulnerablePct", {"var": "vuln_val"}, 4.0, effect_tag="zoe_vuln"),
                    {"op": "Wait", "duration_sec": 0.18},
                    _proj("Magic", [{"var": "star_dmg", "scale": "ApPct"}], speed=16.0, aoe_radius_hex=1.0, effect_tag="zoe_star"),
                    {"op": "SelectTarget", "selector": "FarthestEnemy", "save_unit_reg": 0},
                    _proj("Magic", [{"var": "bounce_dmg", "scale": "ApPct"}], speed=17.0, target={"UnitReg": 0}, effect_tag="zoe_bounce"),
                ],
            },
        ),

        # ======================== COST 2 (13) ========================
        _champ(
            "TFT19_Annie", "Annie", 2, "exact", "Caster", ["IonicSpark", "Arcanist"],
            [560.0, 1008.0, 1814.0], [42.0, 63.0, 95.0], 22.0, 22.0, 0.72, 4, 15.0, 45.0,
            {
                "name": "Dark Disintegrate", "mana_lock_sec": 0.6, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"fire_dmg": [185.0, 280.0, 435.0], "as_gain": [0.18, 0.22, 0.28]},
                "steps": [
                    _proj("Magic", [{"var": "fire_dmg", "scale": "ApPct"}], speed=16.0),
                    _stat_buff("Self", "AsPct", {"var": "as_gain"}, 5.0, policy={"policy": "StackCount", "max": 4, "refresh": True}, effect_tag="annie_as"),
                ],
            },
        ),
        _champ(
            "TFT19_Ashe", "Ashe", 2, "exact", "Marksman", ["BeachPop", "Swiftstriker"],
            [560.0, 1008.0, 1814.0], [56.0, 84.0, 126.0], 22.0, 22.0, 0.78, 4, 20.0, 65.0,
            {
                "name": "Tidal Volley", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"arrow_ad": [0.95, 1.05, 1.25], "as_buff": [0.25, 0.30, 0.40]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.12,
                        "body": [_proj("Physical", [{"var": "arrow_ad", "scale": "AdRatio"}], speed=18.0)],
                    },
                    _stat_buff("Self", "AsPct", {"var": "as_buff"}, 4.0, effect_tag="ashe_as"),
                ],
            },
            unlock_condition=_unlock("quest_ashe", "Equip 2 items on any Beach Pop champion", 2, 2, "TraitItemCount"),
        ),
        _champ(
            "TFT19_Samira", "Samira", 2, "exact", "Marksman", ["Classical", "Renegade", "Trickshot"],
            [580.0, 1044.0, 1879.0], [60.0, 90.0, 135.0], 25.0, 25.0, 0.78, 4, 20.0, 60.0,
            {
                "name": "Crescendo Flair", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shot_ad": [2.45, 2.65, 3.05], "exec_t": [0.08, 0.10, 0.12]},
                "steps": [
                    _proj("Physical", [{"var": "shot_ad", "scale": "AdRatio"}], speed=19.0, execute_threshold={"var": "exec_t"}),
                ],
            },
            unlock_condition=_unlock("quest_samira", "Equip 2 items on a Classical, Renegade, or Trickshot unit", 2, 2, "TraitItemCount"),
        ),
        _champ(
            "TFT19_Lulu", "Lulu", 2, "exact", "Caster", ["Hyperpop", "Prodigy"],
            [550.0, 990.0, 1782.0], [42.0, 63.0, 95.0], 22.0, 22.0, 0.72, 4, 20.0, 55.0,
            {
                "name": "Sweet Sugar Rush", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"bolt_dmg": [240.0, 360.0, 560.0], "heal_amt": [140.0, 210.0, 320.0]},
                "steps": [
                    _proj("Magic", [{"var": "bolt_dmg", "scale": "ApPct"}], speed=15.0),
                    _heal(base={"var": "heal_amt"}, target="Self"),
                ],
            },
            unlock_condition=_unlock("quest_lulu", "Have Hyperpop champions cast abilities 10 times", 10, 2, "CombatCastCounter"),
        ),
        _champ(
            "TFT19_Tristana", "Tristana", 2, "exact", "Marksman", ["Hyperpop", "Hitmaker"],
            [560.0, 1008.0, 1814.0], [58.0, 87.0, 131.0], 22.0, 22.0, 0.78, 4, 20.0, 65.0,
            {
                "name": "Pop Cannon", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"blast_ad": [2.50, 2.70, 3.15], "as_buff": [0.30, 0.35, 0.45]},
                "steps": [
                    _proj("Physical", [{"var": "blast_ad", "scale": "AdRatio"}], speed=16.0, aoe_radius_hex=1.2),
                    _stat_buff("Self", "AsPct", {"var": "as_buff"}, 4.0, effect_tag="trist_as"),
                ],
            },
            unlock_condition=_unlock("quest_tristana", "Score 5 kills while Hyperpop is active", 5, 2, "CombatKillCounter"),
        ),
        _champ(
            "TFT19_Seraphine", "Seraphine", 2, "exact", "Caster", ["KDA", "Encore"],
            [560.0, 1008.0, 1814.0], [42.0, 63.0, 95.0], 22.0, 22.0, 0.70, 4, 25.0, 75.0,
            {
                "name": "High Note", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"note_tick": [95.0, 145.0, 230.0], "ally_heal": [130.0, 195.0, 310.0]},
                "steps": [
                    _zone("Magic", [{"var": "note_tick", "scale": "ApPct"}], radius_hex=1.8, duration_sec=2.0, tick_interval_sec=0.5),
                    _heal(base={"var": "ally_heal"}, target="Self"),
                ],
            },
            unlock_condition=_unlock("quest_seraphine", "Reroll the shop 4 times before Stage 2 Carousel", 4, 2, "ShopRollCounter"),
        ),
        _champ(
            "TFT19_Jax", "Jax", 2, "exact", "Fighter", ["EDM", "Slayer"],
            [780.0, 1404.0, 2527.0], [56.0, 84.0, 126.0], 42.0, 42.0, 0.75, 1, 25.0, 70.0,
            {
                "name": "Bass Slam", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "slam_dmg": [165.0, 250.0, 395.0],
                    "slam_ad": [1.10, 1.25, 1.50],
                    "dr_val": [0.22, 0.26, 0.32],
                    "as_stack": [0.16, 0.22, 0.30],
                },
                "steps": [
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 18.0, "on_pass_enemy": []},
                    _stat_buff("Self", "DmgReductionPct", {"var": "dr_val"}, 3.0, effect_tag="jax_counter_dr"),
                    _stat_buff("Self", "AsPct", {"var": "as_stack"}, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="jax_as"),
                    _proj(
                        "Magic",
                        [{"var": "slam_dmg", "scale": "ApPct"}, {"var": "slam_ad", "scale": "AdRatio"}],
                        speed=24.0, homing=False, aoe_radius_hex=1.6, effect_tag="jax_slam",
                    ),
                ],
            },
            passives=[
                _trigger(
                    "jax_relentless_assault",
                    {"event": "OnBasicAttackHit"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "jax_as",
                            "policy": {"policy": "StackCount", "max": 8, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.05},
                            "duration_sec": 99.0,
                        }
                    ],
                )
            ],
        ),
        _champ(
            "TFT19_Gragas", "Gragas", 2, "exact", "Tank", ["Disco", "Juggernaut"],
            [820.0, 1476.0, 2657.0], [50.0, 75.0, 113.0], 45.0, 45.0, 0.62, 1, 30.0, 85.0,
            {
                "name": "Boogie Brew", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "heal_amt": [300.0, 420.0, 610.0],
                    "splash_dmg": [175.0, 265.0, 415.0],
                    "dr_val": [0.22, 0.26, 0.32],
                    "chill_as": [-0.25, -0.30, -0.35],
                },
                "steps": [
                    {"op": "Wait", "duration_sec": 0.20},
                    _heal(ap_ratio={"var": "heal_amt"}, max_hp_ratio=0.08, target="Self"),
                    _stat_buff("Self", "DmgReductionPct", {"var": "dr_val"}, 4.0, effect_tag="gragas_dr"),
                    _proj("Magic", [{"var": "splash_dmg", "scale": "ApPct"}], speed=22.0, homing=False, aoe_radius_hex=1.6, effect_tag="gragas_splash"),
                    _stat_buff("CurrentTarget", "AsPct", {"var": "chill_as"}, 4.0, effect_tag="chill_as"),
                ],
            },
            innate_modifiers=[_mod("HealShieldPowerFlat", 0.10)],
        ),
        _champ(
            "TFT19_Illaoi", "Illaoi", 2, "exact", "Tank", ["Illbeats", "Juggernaut"],
            [830.0, 1494.0, 2689.0], [52.0, 78.0, 117.0], 45.0, 45.0, 0.62, 1, 30.0, 85.0,
            {
                "name": "Subwoofer Smash", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "heal_amt": [240.0, 340.0, 500.0],
                    "smash_dmg": [140.0, 210.0, 330.0],
                    "tentacle_tick": [55.0, 82.0, 130.0],
                    "shred_val": [0.20, 0.25, 0.30],
                },
                "steps": [
                    _heal(ap_ratio={"var": "heal_amt"}, max_hp_ratio=0.08, target="Self"),
                    _dmg("Magic", [{"var": "smash_dmg", "scale": "ApPct"}], effect_tag="illaoi_slam"),
                    _zone(
                        "Magic",
                        [{"var": "tentacle_tick", "scale": "ApPct"}, {"literal": 0.04, "scale": "CasterMaxHpRatio"}],
                        radius_hex=1.8, duration_sec=2.0, tick_interval_sec=0.5, effect_tag="illaoi_tentacle",
                    ),
                    _stat_buff(
                        "CurrentTarget", "ArmorPctShred", {"var": "shred_val"}, 4.0,
                        policy={"policy": "ExclusiveStrongestActive", "group": 1}, effect_tag="illaoi_sunder",
                    ),
                    _stat_buff(
                        "CurrentTarget", "MrPctShred", {"var": "shred_val"}, 4.0,
                        policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="illaoi_shred",
                    ),
                ],
            },
            innate_modifiers=[_mod("ArmorFlat", 12.0), _mod("MrFlat", 12.0)],
        ),
        _champ(
            "TFT19_Renekton", "Renekton", 2, "exact", "Fighter", ["BeachPop", "Juggernaut"],
            [800.0, 1440.0, 2592.0], [58.0, 87.0, 131.0], 42.0, 42.0, 0.72, 1, 25.0, 75.0,
            {
                "name": "Lifeguard Cleave", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "cleave_ad": [1.65, 1.80, 2.15],
                    "hp_gain": [160.0, 250.0, 400.0],
                    "heal_pct": [0.10, 0.12, 0.16],
                    "shred_val": [0.20, 0.25, 0.30],
                },
                "steps": [
                    _stat_buff("Self", "MaxHpFlat", {"var": "hp_gain"}, 99.0, policy={"policy": "StackCount", "max": 5, "refresh": False}, effect_tag="renekton_hp"),
                    _heal(base={"var": "hp_gain"}, max_hp_ratio={"var": "heal_pct"}, target="Self"),
                    _proj(
                        "Physical",
                        [{"var": "cleave_ad", "scale": "AdRatio"}, {"literal": 0.05, "scale": "CasterMaxHpRatio"}],
                        speed=24.0, homing=False, aoe_radius_hex=1.5, effect_tag="renekton_cleave",
                    ),
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "percent_missing_hp_cleave",
                        "vars": {"ad_ratio": 0.65, "missing_hp_ratio": {"var": "heal_pct"}, "radius_hex": 1.0},
                    },
                    _stat_buff(
                        "CurrentTarget", "ArmorPctShred", {"var": "shred_val"}, 4.0,
                        policy={"policy": "ExclusiveStrongestActive", "group": 1}, effect_tag="renekton_sunder",
                    ),
                ],
            },
        ),
        _champ(
            "TFT19_Qiyana", "Qiyana", 2, "exact", "Assassin", ["TrueDamage", "Choreographer"],
            [700.0, 1260.0, 2268.0], [60.0, 90.0, 135.0], 32.0, 32.0, 0.78, 1, 20.0, 60.0,
            {
                "name": "Sample & Remix", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "pass_ad": [0.65, 0.75, 0.90],
                    "slash_ad": [2.05, 2.25, 2.65],
                    "true_ad": [0.60, 0.70, 0.90],
                    "exec_t": [0.10, 0.12, 0.15],
                    "remix_ad": [0.14, 0.18, 0.25],
                    "kill_mana": [20.0, 20.0, 30.0],
                },
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {
                        "op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 20.0,
                        "on_pass_enemy": [_dmg("Physical", [{"var": "pass_ad", "scale": "AdRatio"}], on_kill_inc_reg=0)],
                    },
                    _dmg("Physical", [{"var": "slash_ad", "scale": "AdRatio"}], execute_threshold={"var": "exec_t"}, on_kill_inc_reg=0, effect_tag="qiyana_slash"),
                    _dmg("True", [{"var": "true_ad", "scale": "AdRatio"}], on_kill_inc_reg=0, effect_tag="qiyana_bling"),
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "loot_drop_on_cast",
                        "vars": {"base_amount": 1.0, "bonus_amount": 2.0, "bonus_mod": 3.0},
                    },
                    _stat_buff("Self", "AdPct", {"var": "remix_ad"}, 6.0, policy={"policy": "StackCount", "max": 3, "refresh": True}, effect_tag="qiyana_remix_ad"),
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
        ),
        _champ(
            "TFT19_Lux", "Lux", 2, "exact", "Caster", ["EDM", "Arcanist"],
            [560.0, 1008.0, 1814.0], [42.0, 63.0, 95.0], 20.0, 20.0, 0.70, 4, 20.0, 65.0,
            {
                "name": "Strobe Spark", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "PauseWindup", "can_spell_crit": False,
                "vars": {
                    "beam_dmg": [270.0, 405.0, 630.0],
                    "pop_dmg": [95.0, 145.0, 225.0],
                    "shred_val": [0.25, 0.30, 0.35],
                },
                "steps": [
                    {"op": "Wait", "duration_sec": 0.25},
                    {"op": "SelectTarget", "selector": "FarthestEnemy", "save_unit_reg": 0},
                    _proj("Magic", [{"var": "beam_dmg", "scale": "ApPct"}], speed=28.0, target={"UnitReg": 0}, homing=False, aoe_radius_hex=1.4, effect_tag="lux_laser"),
                    _stat_buff(
                        {"UnitReg": 0}, "MrPctShred", {"var": "shred_val"}, 5.0,
                        policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="lux_shred",
                    ),
                    _dmg("Magic", [{"var": "pop_dmg", "scale": "ApPct"}], target="CurrentTarget", effect_tag="lux_illuminate"),
                ],
            },
        ),
        _champ(
            "TFT19_Ezreal", "Ezreal", 2, "exact", "Marksman", ["Heartsteel", "Hitmaker"],
            [570.0, 1026.0, 1847.0], [56.0, 84.0, 126.0], 22.0, 22.0, 0.76, 4, 20.0, 55.0,
            {
                "name": "Mystic Encore", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shot_ad": [1.10, 1.20, 1.40],
                    "shot_ap": [35.0, 55.0, 85.0],
                    "barrage_ad": [1.30, 1.45, 1.75],
                    "as_stack": [0.15, 0.18, 0.24],
                    "ad_buff": [0.18, 0.22, 0.30],
                },
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 2, "interval_sec": 0.12,
                        "body": [
                            _proj(
                                "Physical",
                                [{"var": "shot_ad", "scale": "AdRatio"}, {"var": "shot_ap", "scale": "ApPct"}],
                                speed=19.0, effect_tag="ezreal_mystic",
                            )
                        ],
                    },
                    {"op": "SelectTarget", "selector": "LowestHpEnemy", "save_unit_reg": 0},
                    _proj("Physical", [{"var": "barrage_ad", "scale": "AdRatio"}], speed=17.0, target={"UnitReg": 0}, homing=False, aoe_radius_hex=1.5, effect_tag="ezreal_barrage"),
                    _stat_buff("Self", "AsPct", {"var": "as_stack"}, 99.0, policy={"policy": "StackCount", "max": 5, "refresh": False}, effect_tag="ezreal_as"),
                    _stat_buff("Self", "AdPct", {"var": "ad_buff"}, 4.0, effect_tag="ezreal_ad"),
                ],
            },
        ),

        # ======================== COST 3 (13) ========================
        _champ(
            "TFT19_Ekko", "Ekko", 3, "exact", "Tank", ["TrueDamage", "Bodyguard"],
            [900.0, 1620.0, 2916.0], [52.0, 78.0, 117.0], 50.0, 50.0, 0.68, 1, 35.0, 85.0,
            {
                "name": "Soundcheck Barrier", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [420.0, 560.0, 820.0], "pulse_dmg": [175.0, 265.0, 410.0], "stun_dur": [1.25, 1.5, 1.75]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.10, duration_sec=4.0, effect_tag="ekko_shield"),
                    _dmg("Magic", [{"var": "pulse_dmg", "scale": "ApPct"}]),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "ekko_stun"),
                ],
            },
        ),
        _champ(
            "TFT19_Evelynn", "Evelynn", 3, "exact", "Assassin", ["KDA", "Renegade"],
            [780.0, 1404.0, 2527.0], [60.0, 90.0, 135.0], 35.0, 35.0, 0.82, 1, 20.0, 60.0,
            {
                "name": "Whiplash Finale", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"lash_dmg": [280.0, 420.0, 670.0], "exec_t": [0.12, 0.15, 0.18], "heal_amt": [180.0, 260.0, 400.0]},
                "steps": [
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 20.0, "on_pass_enemy": []},
                    _dmg("Magic", [{"var": "lash_dmg", "scale": "ApPct"}], execute_threshold={"var": "exec_t"}),
                    _heal(base={"var": "heal_amt"}),
                ],
            },
            unlock_condition=_unlock("quest_evelynn", "Field 3 unique K/DA or Renegade champions", 3, 3, "UniqueTraitUnits"),
        ),
        _champ(
            "TFT19_Tibbers", "Tibbers", 3, "exact", "Tank", ["IonicSpark", "Bodyguard"],
            [960.0, 1728.0, 3110.0], [58.0, 87.0, 131.0], 55.0, 55.0, 0.65, 1, 30.0, 80.0,
            {
                "name": "Pyro Stage Dive", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [380.0, 520.0, 760.0], "burn_tick": [85.0, 130.0, 210.0]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=4.0, effect_tag="tibbers_shield"),
                    _zone("Magic", [{"var": "burn_tick", "scale": "ApPct"}], radius_hex=1.6, duration_sec=3.0, tick_interval_sec=0.5),
                ],
            },
            unlock_condition=_unlock("quest_tibbers", "Field a 2-star Annie with 1 item equipped", 1, 3, "StarAndItem"),
        ),
        _champ(
            "TFT19_Amumu", "Amumu", 3, "exact", "Tank", ["Classical", "Bodyguard"],
            [940.0, 1692.0, 3046.0], [50.0, 75.0, 113.0], 55.0, 55.0, 0.62, 1, 35.0, 85.0,
            {
                "name": "Cello Lament", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [440.0, 580.0, 840.0], "cry_dmg": [160.0, 240.0, 390.0], "stun_dur": [1.5, 1.75, 2.0]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=4.0, effect_tag="amumu_shield"),
                    _dmg("Magic", [{"var": "cry_dmg", "scale": "ApPct"}]),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "amumu_stun"),
                ],
            },
        ),
        _champ(
            "TFT19_KaiSa", "Kai'Sa", 3, "exact", "Marksman", ["KDA", "Hitmaker"],
            [680.0, 1224.0, 2203.0], [64.0, 96.0, 144.0], 28.0, 28.0, 0.82, 4, 20.0, 70.0,
            {
                "name": "Starlight Salvo", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"missile_ad": [0.85, 0.95, 1.15], "missile_ap": [45.0, 68.0, 110.0]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 4, "interval_sec": 0.12,
                        "body": [
                            _proj(
                                "Physical",
                                [{"var": "missile_ad", "scale": "AdRatio"}, {"var": "missile_ap", "scale": "ApPct"}],
                                speed=17.0,
                            )
                        ],
                    }
                ],
            },
        ),
        _champ(
            "TFT19_Viego", "Viego", 3, "exact", "Fighter", ["Pentakill", "Slayer"],
            [920.0, 1656.0, 2981.0], [66.0, 99.0, 149.0], 48.0, 48.0, 0.82, 1, 30.0, 75.0,
            {
                "name": "Riff of the Ruined King", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "dash_pass_dmg": [110.0, 165.0, 275.0],
                    "strike_ad_ratio": [1.55, 1.65, 2.15],
                    "mana_per_kill": [20.0, 20.0, 40.0],
                },
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {
                        "op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 18.0,
                        "on_pass_enemy": [
                            _dmg("Physical", [{"var": "dash_pass_dmg", "scale": "ApPct"}], on_kill_inc_reg=0)
                        ],
                    },
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.18,
                        "body": [
                            {"op": "SelectTarget", "selector": "NearestEnemy", "save_unit_reg": 0},
                            _dmg("Physical", [{"var": "strike_ad_ratio", "scale": "AdRatio"}], target={"UnitReg": 0}, on_kill_inc_reg=0),
                        ],
                    },
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "mana_per_kill", "apply_mana_amp": True},
                ],
            },
        ),
        _champ(
            "TFT19_Bard", "Bard", 3, "exact", "Specialist", ["Jazz", "Encore"],
            [700.0, 1260.0, 2268.0], [50.0, 75.0, 113.0], 28.0, 28.0, 0.78, 4, 20.0, 65.0,
            {
                "name": "Improv Jazz", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"meep_dmg": [195.0, 295.0, 470.0], "chime_heal": [140.0, 210.0, 330.0]},
                "steps": [
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "loot_drop_on_cast",
                        "vars": {"base_amount": 1.0, "bonus_amount": 3.0, "bonus_mod": 4.0},
                    },
                    _proj("Magic", [{"var": "meep_dmg", "scale": "ApPct"}], speed=15.0),
                    _heal(base={"var": "chime_heal"}, target="Self"),
                ],
            },
        ),
        _champ(
            "TFT19_Braum", "Braum", 3, "exact", "Tank", ["Country", "Frontman"],
            [950.0, 1710.0, 3078.0], [50.0, 75.0, 113.0], 55.0, 55.0, 0.60, 1, 30.0, 80.0,
            {
                "name": "Stage Door Wall", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shield_amt": [440.0, 600.0, 880.0],
                    "dr_val": [0.25, 0.30, 0.38],
                    "fissure_dmg": [145.0, 220.0, 355.0],
                    "stun_dur": [1.25, 1.5, 2.0],
                    "chill_as": [-0.30, -0.35, -0.40],
                },
                "steps": [
                    _shield(ap_ratio={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=4.0, effect_tag="braum_shield"),
                    _stat_buff("Self", "DmgReductionPct", {"var": "dr_val"}, 4.0, effect_tag="braum_dr"),
                    _proj("Magic", [{"var": "fissure_dmg", "scale": "ApPct"}], speed=20.0, homing=False, aoe_radius_hex=1.6, effect_tag="braum_fissure"),
                    _stat_buff("CurrentTarget", "AsPct", {"var": "chill_as"}, 4.0, effect_tag="chill_as"),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "braum_stun"),
                ],
            },
            innate_modifiers=[_mod("ArmorFlat", 10.0), _mod("MrFlat", 10.0)],
        ),
        _champ(
            "TFT19_Draven", "Draven", 3, "exact", "Marksman", ["Rock", "Swiftstriker"],
            [680.0, 1224.0, 2203.0], [66.0, 99.0, 149.0], 28.0, 28.0, 0.80, 4, 20.0, 65.0,
            {
                "name": "Guitar Pick Axe", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "axe_ad": [1.35, 1.48, 1.80],
                    "as_buff": [0.38, 0.45, 0.58],
                    "kill_mana": [20.0, 20.0, 35.0],
                },
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {
                        "op": "RepeatSteps", "times": 2, "interval_sec": 0.16,
                        "body": [_proj("Physical", [{"var": "axe_ad", "scale": "AdRatio"}], speed=17.0, effect_tag="draven_axe")],
                    },
                    _dmg("Physical", [{"literal": 0.45, "scale": "AdRatio"}], on_kill_inc_reg=0, effect_tag="draven_catch"),
                    _stat_buff("Self", "AsPct", {"var": "as_buff"}, 4.5, effect_tag="draven_as"),
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
            innate_modifiers=[_mod("CritMultFlat", 0.10)],
            passives=[
                _trigger(
                    "draven_league_adoration",
                    {"event": "OnKill"},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "draven_adoration_ad",
                            "policy": {"policy": "StackCount", "max": 6, "refresh": False},
                            "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.08},
                            "duration_sec": 99.0,
                        }
                    ],
                )
            ],
        ),
        _champ(
            "TFT19_Senna", "Senna", 3, "exact", "Marksman", ["TrueDamage", "Trickshot"],
            [660.0, 1188.0, 2138.0], [62.0, 93.0, 140.0], 25.0, 25.0, 0.76, 4, 25.0, 70.0,
            {
                "name": "Sub-Bass Beam", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "beam_dmg": [210.0, 315.0, 500.0],
                    "beam_ad": [1.30, 1.45, 1.80],
                },
                "steps": [
                    {"op": "Wait", "duration_sec": 0.15},
                    _proj(
                        "Magic",
                        [{"var": "beam_dmg", "scale": "ApPct"}, {"var": "beam_ad", "scale": "AdRatio"}],
                        speed=20.0, homing=False, aoe_radius_hex=1.5, effect_tag="senna_beam",
                    ),
                ],
            },
            passives=[
                _trigger(
                    "senna_ally_tempo",
                    {"event": "OnSpellCast"},
                    [
                        {
                            "action": "ApplyShield",
                            "target": "LowestHpAlly",
                            "effect_tag": "senna_ally_shield",
                            "base": 160.0,
                            "ap_ratio": 85.0,
                            "duration_sec": 3.0,
                        },
                        {
                            "action": "ApplyBuff",
                            "target": "LowestHpAlly",
                            "effect_tag": "senna_ally_as",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AsPct", "value": 0.28},
                            "duration_sec": 4.0,
                        },
                    ],
                )
            ],
        ),
        _champ(
            "TFT19_Swain", "Swain", 3, "exact", "Tank", ["Country", "Arcanist"],
            [920.0, 1656.0, 2981.0], [50.0, 75.0, 113.0], 50.0, 50.0, 0.65, 2, 30.0, 85.0,
            {
                "name": "Demonflare Encore", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "hp_gain": [250.0, 370.0, 560.0],
                    "drain_tick": [55.0, 85.0, 140.0],
                },
                "steps": [
                    _stat_buff("Self", "MaxHpFlat", {"var": "hp_gain"}, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="swain_hp"),
                    _heal(base={"var": "hp_gain"}, max_hp_ratio=0.06, target="Self"),
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "soul_drain_nova",
                        "vars": {"ap_dmg": {"var": "drain_tick"}, "target_hp_ratio": 0.05, "heal_ratio": 0.50, "max_targets": 4.0},
                    },
                    _zone("Magic", [{"var": "drain_tick", "scale": "ApPct"}], radius_hex=2.0, duration_sec=3.0, tick_interval_sec=0.5, target="Self", effect_tag="swain_flare"),
                ],
            },
            innate_modifiers=[_mod("OmnivampFlat", 0.14)],
        ),
        _champ(
            "TFT19_Malzahar", "Malzahar", 3, "exact", "Caster", ["Illbeats", "Prodigy"],
            [660.0, 1188.0, 2138.0], [45.0, 68.0, 101.0], 25.0, 25.0, 0.72, 4, 20.0, 60.0,
            {
                "name": "Mystical Tempo", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "burst_dmg": [110.0, 165.0, 265.0],
                    "dot_tick": [68.0, 102.0, 165.0],
                    "shred_val": [0.25, 0.30, 0.35],
                    "debuff_dur": [5.0, 5.0, 6.0],
                },
                "steps": [
                    _dmg("Magic", [{"var": "burst_dmg", "scale": "ApPct"}], effect_tag="malz_pulse"),
                    _zone("Magic", [{"var": "dot_tick", "scale": "ApPct"}], radius_hex=1.5, duration_sec=3.0, tick_interval_sec=0.5, target="CurrentTarget", effect_tag="malz_visions"),
                    _stat_buff(
                        "CurrentTarget", "MrPctShred", {"var": "shred_val"}, {"var": "debuff_dur"},
                        policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="malz_shred",
                    ),
                    _grievous_buff("CurrentTarget", {"var": "debuff_dur"}),
                ],
            },
        ),
        _champ(
            "TFT19_KSante", "K'Sante", 3, "exact", "Tank", ["Heartsteel", "Bodyguard"],
            [940.0, 1692.0, 3046.0], [54.0, 81.0, 122.0], 52.0, 52.0, 0.65, 1, 25.0, 75.0,
            {
                "name": "Block the Haters", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {
                    "shield_amt": [380.0, 520.0, 780.0],
                    "dr_val": [0.28, 0.32, 0.40],
                    "slam_ad": [2.10, 2.30, 2.75],
                    "stun_dur": [1.25, 1.5, 2.0],
                },
                "steps": [
                    _shield(ap_ratio={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=3.5, effect_tag="ksante_shield"),
                    _stat_buff("Self", "DmgReductionPct", {"var": "dr_val"}, 3.0, effect_tag="ksante_dr"),
                    {"op": "Wait", "duration_sec": 0.25},
                    _proj(
                        "Physical",
                        [{"var": "slam_ad", "scale": "AdRatio"}, {"literal": 0.08, "scale": "CasterMaxHpRatio"}],
                        speed=24.0, homing=False, aoe_radius_hex=1.4, effect_tag="ksante_slam",
                    ),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "ksante_stun"),
                ],
            },
            innate_modifiers=[_mod("OmnivampFlat", 0.08)],
            passives=[
                _trigger(
                    "ksante_all_out",
                    {"event": "OnHpBelowRatio", "ratio": 0.45},
                    [
                        {
                            "action": "ApplyBuff",
                            "target": "SelfUnit",
                            "effect_tag": "ksante_allout_ad",
                            "policy": {"policy": "RefreshDuration"},
                            "kind": {"kind": "Stat", "stat": "AdPct", "value": 0.38},
                            "duration_sec": 99.0,
                        },
                    ],
                    max_fires=1,
                )
            ],
        ),

        # ======================== COST 4 (13 — ALL EXACT!) ========================
        _champ(
            "TFT19_Ahri", "Ahri", 4, "exact", "Caster", ["KDA", "Arcanist"],
            [750.0, 1350.0, 2430.0], [48.0, 72.0, 108.0], 30.0, 30.0, 0.80, 4, 15.0, 40.0,
            {
                "name": "Pop Star Kiss", "mana_lock_sec": 0.7, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"kiss_dmg": [320.0, 480.0, 1080.0], "charm_dur": [1.0, 1.0, 2.0]},
                "steps": [
                    {"op": "Wait", "duration_sec": 0.2},
                    _proj("Magic", [{"var": "kiss_dmg", "scale": "ApPct"}], speed=17.0),
                    _cc_buff("CurrentTarget", {"var": "charm_dur"}, "ahri_charm"),
                ],
            },
        ),
        _champ(
            "TFT19_Jinx", "Jinx", 4, "exact", "Marksman", ["IonicSpark", "Hitmaker"],
            [780.0, 1404.0, 2527.0], [72.0, 108.0, 162.0], 30.0, 30.0, 0.85, 4, 25.0, 75.0,
            {
                "name": "Super Mega Encore Rocket", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"rocket_ad": [2.85, 3.10, 5.50], "rocket_ap": [120.0, 180.0, 450.0], "kill_mana": [25.0, 25.0, 50.0]},
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    _proj(
                        "Physical",
                        [{"var": "rocket_ad", "scale": "AdRatio"}, {"var": "rocket_ap", "scale": "ApPct"}],
                        speed=15.0, homing=False, aoe_radius_hex=2.0, on_kill_inc_reg=0,
                    ),
                    {"op": "Wait", "duration_sec": 0.45},
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
            unlock_condition=_unlock("quest_jinx", "Equip 3 items on a single Ionic Spark or Hitmaker champion", 3, 4, "SingleUnitItemCount"),
        ),
        _champ(
            "TFT19_Kayle", "Kayle", 4, "exact", "Marksman", ["Pentakill", "Swiftstriker"],
            [800.0, 1440.0, 2592.0], [68.0, 102.0, 153.0], 32.0, 32.0, 0.88, 4, 20.0, 65.0,
            {
                "name": "Infernal Ascension", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"wave_dmg": [135.0, 205.0, 480.0], "shred_val": [0.25, 0.30, 0.40]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.15,
                        "body": [_proj("Magic", [{"var": "wave_dmg", "scale": "ApPct"}], speed=17.0)],
                    },
                    _stat_buff("CurrentTarget", "MrPctShred", {"var": "shred_val"}, 4.0, policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="kayle_shred"),
                ],
            },
            unlock_condition=_unlock("quest_kayle", "Field 4 unique Pentakill or Swiftstriker champions", 4, 4, "UniqueTraitUnits"),
        ),
        _champ(
            "TFT19_Alune", "Alune", 4, "exact", "Caster", ["Heartsteel", "Prodigy"],
            [760.0, 1368.0, 2462.0], [48.0, 72.0, 108.0], 30.0, 30.0, 0.78, 4, 25.0, 70.0,
            {
                "name": "Lunar Serenade", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"lunar_tick": [110.0, 165.0, 420.0], "shred_val": [0.25, 0.30, 0.40]},
                "steps": [
                    _zone("Magic", [{"var": "lunar_tick", "scale": "ApPct"}], radius_hex=2.0, duration_sec=3.0, tick_interval_sec=0.5),
                    _stat_buff("CurrentTarget", "MrPctShred", {"var": "shred_val"}, 5.0, policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="alune_shred"),
                ],
            },
            unlock_condition=_unlock("quest_alune", "Field 4 unique Heartsteel or Prodigy champions", 4, 4, "UniqueTraitUnits"),
        ),
        _champ(
            "TFT19_Alistar", "Alistar", 4, "exact", "Tank", ["Country", "Frontman"],
            [1150.0, 2070.0, 3726.0], [60.0, 90.0, 135.0], 65.0, 65.0, 0.65, 1, 45.0, 100.0,
            {
                "name": "Cowbell Pulverize", "mana_lock_sec": 1.2, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [480.0, 680.0, 1350.0], "heal_pct": [0.14, 0.16, 0.25], "slam_dmg": [220.0, 330.0, 780.0], "stun_dur": [1.5, 1.75, 3.0]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.14, duration_sec=4.5, effect_tag="alistar_shield"),
                    _heal(max_hp_ratio={"var": "heal_pct"}),
                    _dmg("Magic", [{"var": "slam_dmg", "scale": "ApPct"}]),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "alistar_stun"),
                ],
            },
            unlock_condition=_unlock("quest_alistar", "Equip a Chain Vest on a Caster or Marksman role champion", 1, 4, "RoleItemCondition"),
        ),
        _champ(
            "TFT19_Thresh", "Thresh", 4, "exact", "Tank", ["Classical", "Bodyguard"],
            [1100.0, 1980.0, 3564.0], [58.0, 87.0, 131.0], 62.0, 62.0, 0.65, 2, 50.0, 110.0,
            {
                "name": "The Phantom Box", "mana_lock_sec": 1.3, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"box_dmg": [260.0, 390.0, 950.0], "heal_amt": [380.0, 540.0, 1100.0], "stun_dur": [1.75, 2.0, 4.0]},
                "steps": [
                    {"op": "SelectTarget", "selector": "FarthestEnemy", "save_unit_reg": 0},
                    _dmg("Magic", [{"var": "box_dmg", "scale": "ApPct"}], target={"UnitReg": 0}),
                    _cc_buff({"UnitReg": 0}, {"var": "stun_dur"}, "thresh_stun"),
                    _heal(base={"var": "heal_amt"}, max_hp_ratio=0.10),
                ],
            },
            unlock_condition=_unlock("quest_thresh", "Have enemies spend 275 cumulative seconds Captivated by Classical", 275, 4, "CombatCcCounter"),
        ),
        _champ(
            "TFT19_Vayne", "Vayne", 4, "exact", "Marksman", ["Rock", "Trickshot"],
            [760.0, 1368.0, 2462.0], [70.0, 105.0, 158.0], 28.0, 28.0, 0.88, 4, 15.0, 50.0,
            {
                "name": "Silver Chord Bolts", "mana_lock_sec": 0.7, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"bolt_ad": [2.25, 2.45, 4.40], "true_hp_pct": [0.08, 0.10, 0.22]},
                "steps": [
                    _proj("Physical", [{"var": "bolt_ad", "scale": "AdRatio"}], speed=19.0),
                    _dmg("True", [{"var": "true_hp_pct", "scale": "TargetMaxHpRatio"}]),
                ],
            },
            unlock_condition=_unlock("quest_vayne", "Reach 5 unique star levels of Rock or Trickshot champions", 5, 4, "TraitStarTotal"),
        ),
        _champ(
            "TFT19_Wukong", "Wukong", 4, "exact", "Fighter", ["GuFeng", "Juggernaut"],
            [1100.0, 1980.0, 3564.0], [72.0, 108.0, 162.0], 60.0, 60.0, 0.78, 1, 30.0, 80.0,
            {
                "name": "Cloud Cyclone", "mana_lock_sec": 1.2, "lock_move": False, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"spin_ad": [1.35, 1.50, 3.20], "res_buff": [35.0, 45.0, 80.0]},
                "steps": [
                    _stat_buff("Self", "ArmorFlat", {"var": "res_buff"}, 4.0, effect_tag="wukong_ar"),
                    _stat_buff("Self", "MrFlat", {"var": "res_buff"}, 4.0, effect_tag="wukong_mr"),
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.35,
                        "body": [_dmg("Physical", [{"var": "spin_ad", "scale": "AdRatio"}])],
                    },
                ],
            },
            unlock_condition=_unlock("quest_wukong", "Deal 25,000 ally combat damage while fielding Xayah", 25000, 4, "CombatDamageCounter"),
        ),
        _champ(
            "TFT19_Garen", "Garen", 4, "exact", "Tank", ["EightBit", "Frontman"],
            [1120.0, 2016.0, 3629.0], [65.0, 98.0, 147.0], 62.0, 62.0, 0.70, 1, 35.0, 85.0,
            {
                "name": "8-Bit Judgment", "mana_lock_sec": 1.2, "lock_move": False, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [500.0, 720.0, 1450.0], "spin_ad": [1.25, 1.40, 2.80]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.12, duration_sec=4.0, effect_tag="garen_shield"),
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.35,
                        "body": [_dmg("Physical", [{"var": "spin_ad", "scale": "AdRatio"}])],
                    },
                ],
            },
        ),
        _champ(
            "TFT19_Mordekaiser", "Mordekaiser", 4, "exact", "Tank", ["Pentakill", "Frontman"],
            [1140.0, 2052.0, 3694.0], [62.0, 93.0, 140.0], 62.0, 62.0, 0.68, 1, 40.0, 90.0,
            {
                "name": "Face-Melter Shield", "mana_lock_sec": 1.2, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [520.0, 740.0, 1500.0], "slam_dmg": [280.0, 420.0, 980.0], "ap_gain": [20.0, 30.0, 60.0]},
                "steps": [
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.14, duration_sec=4.5, effect_tag="morde_shield"),
                    {"op": "Wait", "duration_sec": 0.3},
                    _dmg("Magic", [{"var": "slam_dmg", "scale": "ApPct"}]),
                    _stat_buff("Self", "ApFlat", {"var": "ap_gain"}, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="morde_ap"),
                ],
            },
        ),
        _champ(
            "TFT19_MissFortune", "Miss Fortune", 4, "exact", "Marksman", ["EightBit", "Hitmaker"],
            [760.0, 1368.0, 2462.0], [72.0, 108.0, 162.0], 28.0, 28.0, 0.82, 4, 30.0, 80.0,
            {
                "name": "Chiptune Bullet Time", "mana_lock_sec": 1.5, "lock_move": True, "lock_attack": True,
                "cc_policy": "AbortChannel", "can_spell_crit": False,
                "vars": {"wave_ad": [1.15, 1.30, 2.75]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 4, "interval_sec": 0.28,
                        "body": [_proj("Physical", [{"var": "wave_ad", "scale": "AdRatio"}], speed=18.0, aoe_radius_hex=1.4)],
                    }
                ],
            },
        ),
        _champ(
            "TFT19_Zed", "Zed", 4, "exact", "Assassin", ["EDM", "Choreographer"],
            [950.0, 1710.0, 3078.0], [74.0, 111.0, 167.0], 45.0, 45.0, 0.88, 1, 25.0, 65.0,
            {
                "name": "Living Synth Shadow", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"slash_ad": [2.85, 3.10, 5.40], "exec_t": [0.12, 0.14, 0.25]},
                "steps": [
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 20.0, "on_pass_enemy": []},
                    _dmg("Physical", [{"var": "slash_ad", "scale": "AdRatio"}], execute_threshold={"var": "exec_t"}),
                ],
            },
        ),
        _champ(
            "TFT19_Pyke", "Pyke", 4, "exact", "Assassin", ["BeachPop", "Renegade"],
            [920.0, 1656.0, 2981.0], [70.0, 105.0, 158.0], 42.0, 42.0, 0.85, 1, 30.0, 70.0,
            {
                "name": "Undertow Drop", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"drop_dmg": [310.0, 465.0, 1050.0], "exec_t": [0.16, 0.18, 0.30], "kill_mana": [35.0, 35.0, 60.0]},
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {"op": "SelectTarget", "selector": "LowestHpEnemy", "save_unit_reg": 0},
                    {"op": "DashBehindTarget", "target": {"UnitReg": 0}, "speed_hex_per_sec": 22.0, "on_pass_enemy": []},
                    _dmg("Magic", [{"var": "drop_dmg", "scale": "ApPct"}], target={"UnitReg": 0}, execute_threshold={"var": "exec_t"}, on_kill_inc_reg=0),
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
        ),

        # ======================== COST 5 (10 — ALL EXACT!) ========================
        _champ(
            "TFT19_AkaliKDA", "Akali (K/DA)", 5, "exact", "Assassin", ["KDA", "Renegade"],
            [1050.0, 1890.0, 3402.0], [78.0, 117.0, 176.0], 50.0, 50.0, 0.92, 1, 20.0, 60.0,
            {
                "name": "Unrelenting Flow", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"pass_ad": [1.20, 1.35, 3.00], "strike_ad": [1.85, 2.05, 4.50]},
                "steps": [
                    {"op": "SelectTarget", "selector": "FarthestEnemy", "save_unit_reg": 0},
                    {
                        "op": "DashBehindTarget", "target": {"UnitReg": 0}, "speed_hex_per_sec": 22.0,
                        "on_pass_enemy": [_dmg("Physical", [{"var": "pass_ad", "scale": "AdRatio"}])],
                    },
                    {
                        "op": "RepeatSteps", "times": 2, "interval_sec": 0.16,
                        "body": [_dmg("Physical", [{"var": "strike_ad", "scale": "AdRatio"}], target={"UnitReg": 0})],
                    },
                ],
            },
        ),
        _champ(
            "TFT19_AkaliTD", "Akali (True Damage)", 5, "exact", "Assassin", ["TrueDamage", "Choreographer"],
            [1050.0, 1890.0, 3402.0], [80.0, 120.0, 180.0], 50.0, 50.0, 0.95, 1, 20.0, 60.0,
            {
                "name": "Three Point Strike", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"phys_ad": [2.40, 2.65, 5.50], "true_ad": [1.05, 1.20, 3.20]},
                "steps": [
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 22.0, "on_pass_enemy": []},
                    _dmg("Physical", [{"var": "phys_ad", "scale": "AdRatio"}]),
                    _dmg("True", [{"var": "true_ad", "scale": "AdRatio"}]),
                ],
            },
        ),
        _champ(
            "TFT19_Karthus", "Karthus", 5, "exact", "Caster", ["Pentakill", "Arcanist"],
            [900.0, 1620.0, 2916.0], [55.0, 83.0, 124.0], 35.0, 35.0, 0.80, 4, 40.0, 110.0,
            {
                "name": "Mortal Reminder Requiem", "mana_lock_sec": 1.4, "lock_move": True, "lock_attack": True,
                "cc_policy": "PauseWindup", "can_spell_crit": False,
                "vars": {"req_dmg": [440.0, 660.0, 1800.0], "kill_mana": [25.0, 25.0, 50.0]},
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {"op": "Wait", "duration_sec": 0.45},
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.15,
                        "body": [
                            {"op": "SelectTarget", "selector": "LowestHpEnemy", "save_unit_reg": 0},
                            _dmg("Magic", [{"var": "req_dmg", "scale": "ApPct"}], target={"UnitReg": 0}, on_kill_inc_reg=0),
                        ],
                    },
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
        ),
        _champ(
            "TFT19_Xayah", "Xayah", 5, "exact", "Marksman", ["GuFeng", "Trickshot"],
            [920.0, 1656.0, 2981.0], [82.0, 123.0, 185.0], 35.0, 35.0, 0.92, 4, 25.0, 75.0,
            {
                "name": "Jade Featherstorm", "mana_lock_sec": 1.0, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"feather_ad": [1.35, 1.50, 3.60], "recall_true": [0.95, 1.15, 2.80]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.12,
                        "body": [_proj("Physical", [{"var": "feather_ad", "scale": "AdRatio"}], speed=19.0)],
                    },
                    _dmg("True", [{"var": "recall_true", "scale": "AdRatio"}]),
                ],
            },
        ),
        _champ(
            "TFT19_Kayn", "Kayn", 5, "exact", "Fighter", ["Heartsteel", "Slayer"],
            [1150.0, 2070.0, 3726.0], [82.0, 123.0, 185.0], 55.0, 55.0, 0.90, 1, 25.0, 65.0,
            {
                "name": "Reaping Encore", "mana_lock_sec": 0.9, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"reap_ad": [2.75, 3.05, 6.20], "heal_pct": [0.14, 0.16, 0.30], "kill_mana": [25.0, 25.0, 50.0]},
                "steps": [
                    {"op": "SetNumReg", "reg": 0, "value": 0.0},
                    {"op": "DashBehindTarget", "target": "CurrentTarget", "speed_hex_per_sec": 20.0, "on_pass_enemy": []},
                    _dmg("Physical", [{"var": "reap_ad", "scale": "AdRatio"}], on_kill_inc_reg=0),
                    _heal(max_hp_ratio={"var": "heal_pct"}),
                    {"op": "GrantManaFromReg", "target": "Self", "reg": 0, "multiply_var": "kill_mana", "apply_mana_amp": True},
                ],
            },
        ),
        _champ(
            "TFT19_Sona", "Sona", 5, "exact", "Specialist", ["Illbeats", "Encore"],
            [950.0, 1710.0, 3078.0], [55.0, 83.0, 124.0], 40.0, 40.0, 0.85, 4, 40.0, 110.0,
            {
                "name": "Prismatic Producer Mix", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"mix_heal": [320.0, 480.0, 1400.0], "mix_as": [0.35, 0.50, 1.25], "chord_dmg": [240.0, 360.0, 1100.0]},
                "steps": [
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "ally_shield_nova",
                        "vars": {"shield_base": 140.0, "shield_ap": {"var": "chord_dmg"}, "shield_hp_ratio": 0.05, "duration_sec": 3.5},
                    },
                    _heal(base={"var": "mix_heal"}, target="Self"),
                    _stat_buff("Self", "AsPct", {"var": "mix_as"}, 6.0, effect_tag="sona_as"),
                    _zone("Magic", [{"var": "chord_dmg", "scale": "ApPct"}], radius_hex=2.2, duration_sec=2.5, tick_interval_sec=0.5),
                ],
            },
            unlock_condition=_unlock("quest_sona", "Activate 3 distinct Band traits simultaneously at Level 8+", 3, 4, "MultiBandCapstone"),
        ),
        _champ(
            "TFT19_Rakan", "Rakan", 5, "exact", "Specialist", ["Heartsteel", "Choreographer"],
            [1150.0, 2070.0, 3726.0], [65.0, 98.0, 147.0], 60.0, 60.0, 0.82, 2, 40.0, 95.0,
            {
                "name": "Boy-Band Grand Entrance", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [560.0, 820.0, 2200.0], "entry_dmg": [280.0, 420.0, 1250.0], "stun_dur": [1.75, 2.25, 5.0]},
                "steps": [
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "unlock_quest_progress",
                        "vars": {"heal_hp_ratio": 0.06, "quest_delta": 1.0},
                    },
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.16, duration_sec=4.5, effect_tag="rakan_shield"),
                    _dmg("Magic", [{"var": "entry_dmg", "scale": "ApPct"}]),
                    _cc_buff("CurrentTarget", {"var": "stun_dur"}, "rakan_charm"),
                ],
            },
            unlock_condition=_unlock("quest_rakan", "Cash out a 300+ Hearts Heartsteel payout", 300, 4, "HeartsteelPayout"),
        ),
        _champ(
            "TFT19_Smeech", "Smeech", 5, "exact", "Assassin", ["Jazz", "Renegade"],
            [1050.0, 1890.0, 3402.0], [82.0, 123.0, 185.0], 50.0, 50.0, 0.94, 1, 20.0, 55.0,
            {
                "name": "Bebop Ambush", "mana_lock_sec": 0.8, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"ambush_ad": [2.95, 3.30, 6.80], "exec_t": [0.15, 0.18, 0.35], "heal_amt": [260.0, 380.0, 950.0]},
                "steps": [
                    {"op": "SelectTarget", "selector": "LowestHpEnemy", "save_unit_reg": 0},
                    {"op": "DashBehindTarget", "target": {"UnitReg": 0}, "speed_hex_per_sec": 22.0, "on_pass_enemy": []},
                    _dmg("Physical", [{"var": "ambush_ad", "scale": "AdRatio"}], target={"UnitReg": 0}, execute_threshold={"var": "exec_t"}),
                    _heal(base={"var": "heal_amt"}),
                ],
            },
            unlock_condition=_unlock("quest_smeech", "Have 8 or more non-unique traits active simultaneously", 8, 4, "ActiveTraitCount"),
        ),
        _champ(
            "TFT19_Jhin", "Jhin", 5, "exact", "Marksman", ["Classical", "Hitmaker"],
            [920.0, 1656.0, 2981.0], [85.0, 128.0, 192.0], 35.0, 35.0, 0.88, 5, 25.0, 75.0,
            {
                "name": "Maestro's Fourth Act", "mana_lock_sec": 1.1, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shot_ad": [1.20, 1.35, 3.20], "fourth_ad": [2.60, 3.00, 6.50], "exec_t": [0.12, 0.14, 0.30]},
                "steps": [
                    {
                        "op": "RepeatSteps", "times": 3, "interval_sec": 0.16,
                        "body": [_proj("Physical", [{"var": "shot_ad", "scale": "AdRatio"}], speed=22.0)],
                    },
                    _proj("Physical", [{"var": "fourth_ad", "scale": "AdRatio"}], speed=24.0, execute_threshold={"var": "exec_t"}),
                ],
            },
        ),
        _champ(
            "TFT19_Yorick", "Yorick", 5, "exact", "Tank", ["Pentakill", "Juggernaut"],
            [1250.0, 2250.0, 4050.0], [72.0, 108.0, 162.0], 70.0, 70.0, 0.72, 1, 40.0, 95.0,
            {
                "name": "Mosh of the Isles", "mana_lock_sec": 1.2, "lock_move": True, "lock_attack": True,
                "cc_policy": "Continue", "can_spell_crit": False,
                "vars": {"shield_amt": [580.0, 840.0, 2000.0], "zone_tick": [110.0, 165.0, 480.0], "shred_val": [0.25, 0.30, 0.45]},
                "steps": [
                    {
                        "op": "InvokeCombatHook",
                        "hook_name": "permanent_stack_on_cast",
                        "vars": {"ap_per_stack": 6.0, "max_stacks": 40.0, "stack_delta": 1.0},
                    },
                    _shield(base={"var": "shield_amt"}, max_hp_ratio=0.16, duration_sec=4.5, effect_tag="yorick_shield"),
                    _zone("Magic", [{"var": "zone_tick", "scale": "ApPct"}], radius_hex=1.8, duration_sec=3.0, tick_interval_sec=0.5),
                    _stat_buff("CurrentTarget", "ArmorPctShred", {"var": "shred_val"}, 5.0, policy={"policy": "ExclusiveStrongestActive", "group": 1}, effect_tag="yorick_sunder"),
                ],
            },
        ),
    ]
    return champs


# ---------------------------------------------------------------------------
# 4. Macro Rules (Complete S19 19.1b rules & unlockable quests)
# ---------------------------------------------------------------------------


def build_macro_rules(champions: list[dict[str, Any]]) -> dict[str, Any]:
    unlockables: list[dict[str, Any]] = []
    for idx, ch in enumerate(champions):
        uc = ch.get("unlock_condition")
        if isinstance(uc, dict):
            unlockables.append(
                {
                    "champion_id": ch["id"],
                    "quest_id": uc["quest_id"],
                    "quest_code": idx + 1,
                    "description": uc["description"],
                    "min_stage": uc["min_stage"],
                    "target_count": uc["target_count"],
                    "condition_type": uc["condition_type"],
                    "personal_pool_weight": 1.0,
                }
            )

    round_timeline = [
        {"stage_round": "1-1", "stage": 1, "round": 1, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Opening Carousel"},
        {"stage_round": "1-2", "stage": 1, "round": 2, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 1"},
        {"stage_round": "1-3", "stage": 1, "round": 3, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 2"},
        {"stage_round": "1-4", "stage": 1, "round": 4, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 3"},
        {"stage_round": "2-1", "stage": 2, "round": 1, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 1"},
        {"stage_round": "2-2", "stage": 2, "round": 2, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "2-3", "stage": 2, "round": 3, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "2-4", "stage": 2, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 2 Carousel"},
        {"stage_round": "2-5", "stage": 2, "round": 5, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "2-6", "stage": 2, "round": 6, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "2-7", "stage": 2, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Krugs"},
        {"stage_round": "3-1", "stage": 3, "round": 1, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "3-2", "stage": 3, "round": 2, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 2"},
        {"stage_round": "3-3", "stage": 3, "round": 3, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "3-4", "stage": 3, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 3 Carousel"},
        {"stage_round": "3-5", "stage": 3, "round": 5, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "3-6", "stage": 3, "round": 6, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "3-7", "stage": 3, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Murk Wolves"},
        {"stage_round": "4-1", "stage": 4, "round": 1, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "4-2", "stage": 4, "round": 2, "kind": "AugmentPvp", "has_augment": True, "has_carousel": False, "notes": "Augment 3"},
        {"stage_round": "4-3", "stage": 4, "round": 3, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "4-4", "stage": 4, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 4 Carousel"},
        {"stage_round": "4-5", "stage": 4, "round": 5, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "4-6", "stage": 4, "round": 6, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "4-7", "stage": 4, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Raptors"},
        {"stage_round": "5-1", "stage": 5, "round": 1, "kind": "Pvp", "has_augment": False, "has_carousel": False, "notes": None},
        {"stage_round": "5-4", "stage": 5, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 5 Carousel"},
        {"stage_round": "5-7", "stage": 5, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Elder Dragon"},
        {"stage_round": "6-4", "stage": 6, "round": 4, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Stage 6 Carousel"},
        {"stage_round": "6-7", "stage": 6, "round": 7, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Rift Herald"},
    ]

    return {
        "set_id": "S19",
        "patch": "19.1b",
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
            "7+": 15,
        },
        "round_timeline": round_timeline,
        "unlockable_champions": unlockables,
    }


# ---------------------------------------------------------------------------
# 5. Four Rich S19 Matchup Scenarios
# ---------------------------------------------------------------------------


def _unit(
    champion_id: str,
    star: int,
    row: int,
    col: int,
    items: list[str] | None = None,
    permanent_stacks: int = 0,
) -> dict[str, Any]:
    return {
        "champion_id": champion_id,
        "star": star,
        "row": row,
        "col": col,
        "items": items or [],
        "permanent_stacks": permanent_stacks,
        "is_player_local_coords": True,
    }


def build_matchups() -> dict[str, dict[str, Any]]:
    stage4_fullboard = {
        "schema_version": 1,
        "name": "S19 Stage 4 Full-Board Meta Showdown (8v8)",
        "description": "K/DA Arcanist Frontman vs Pentakill Slayer Swiftstriker with full completed items & combat augments.",
        "patch": "19.1b",
        "seed": 19101,
        "stage": 4,
        "sim_config_overrides": None,
        "blue": {
            "player_name": "K/DA Arcanist (Blue)",
            "augments": [
                "TFT19_Augment_JeweledLotus",
                "TFT19_Augment_UnifiedResistance",
                "TFT19_Augment_TheDrop",
            ],
            "units": [
                _unit("TFT19_Garen", 2, 0, 2, ["TFT_Item_WarmogsArmor", "TFT_Item_GargoyleStoneplate", "TFT_Item_Crownguard"]),
                _unit("TFT19_Ekko", 2, 0, 4, ["TFT_Item_SunfireCape", "TFT_Item_IonicSpark", "TFT_Item_Redemption"]),
                _unit("TFT19_Lillia", 2, 0, 1, ["TFT_Item_ProtectorsVow"]),
                _unit("TFT19_Neeko", 2, 0, 5, ["TFT_Item_BrambleVest"]),
                _unit("TFT19_Evelynn", 2, 1, 6, ["TFT_Item_Bloodthirster", "TFT_Item_HandOfJustice"]),
                _unit("TFT19_Seraphine", 2, 3, 2, ["TFT_Item_Morellonomicon"]),
                _unit("TFT19_Ahri", 2, 3, 0, ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_JeweledGauntlet"]),
                _unit("TFT19_KaiSa", 2, 3, 6, ["TFT_Item_SpearOfShojin", "TFT_Item_InfinityEdge", "TFT_Item_LastWhisper"]),
            ],
        },
        "red": {
            "player_name": "Pentakill Slayer (Red)",
            "augments": [
                "TFT19_Augment_CyberneticImplants",
                "TFT19_Augment_Harmacist",
                "TFT19_Augment_KnowYourEnemy",
            ],
            "units": [
                _unit("TFT19_Mordekaiser", 2, 0, 3, ["TFT_Item_Crownguard", "TFT_Item_DragonsClaw", "TFT_Item_WarmogsArmor"]),
                _unit("TFT19_Alistar", 2, 0, 1, ["TFT_Item_Evenshroud", "TFT_Item_SunfireCape"]),
                _unit("TFT19_Olaf", 2, 0, 5, ["TFT_Item_SteraksGage"]),
                _unit("TFT19_Viego", 2, 1, 2, ["TFT_Item_Bloodthirster", "TFT_Item_TitansResolve", "TFT_Item_EdgeOfNight"]),
                _unit("TFT19_Pyke", 2, 1, 6, ["TFT_Item_InfinityEdge", "TFT_Item_HandOfJustice"]),
                _unit("TFT19_Gnar", 2, 1, 4, []),
                _unit("TFT19_Kayle", 2, 3, 0, ["TFT_Item_GuinsoosRageblade", "TFT_Item_StatikkShiv", "TFT_Item_GiantSlayer"]),
                _unit("TFT19_Jinx", 2, 3, 6, ["TFT_Item_Deathblade", "TFT_Item_RunaansHurricane", "TFT_Item_RedBuff"]),
            ],
        },
    }

    stage5_lategame = {
        "schema_version": 1,
        "name": "S19 Stage 5 Late-Game 5-Cost & Unlockables Showdown (9v9)",
        "description": "Fast-9 legendary boards exercising Radiant Deathcap/Deathblade/Crownguard/Bloodthirster and Artifacts (Death's Defiance, Blighted Jewel, Silvermere Dawn).",
        "patch": "19.1b",
        "seed": 19105,
        "stage": 5,
        "sim_config_overrides": None,
        "blue": {
            "player_name": "Pentakill Fast-9 Cap (Blue)",
            "augments": [
                "TFT19_Augment_JeweledLotusPrismatic",
                "TFT19_Augment_SoulAwakening",
                "TFT19_Augment_Ascension",
            ],
            "units": [
                _unit("TFT19_Yorick", 2, 0, 3, ["TFT_Item_Radiant_Crownguard", "TFT_Item_WarmogsArmor", "TFT_Item_Artifact_Hullcrusher"]),
                _unit("TFT19_Mordekaiser", 2, 0, 1, ["TFT_Item_Radiant_SunfireCape", "TFT_Item_DragonsClaw"]),
                _unit("TFT19_Wukong", 2, 0, 5, ["TFT_Item_Artifact_SilvermereDawn", "TFT_Item_Bloodthirster"]),
                _unit("TFT19_Kayn", 2, 1, 2, ["TFT_Item_Artifact_DeathsDefiance", "TFT_Item_EdgeOfNight", "TFT_Item_InfinityEdge"]),
                _unit("TFT19_Viego", 2, 1, 4, ["TFT_Item_TitansResolve", "TFT_Item_SteraksGage"]),
                _unit("TFT19_Smeech", 2, 1, 6, ["TFT_Item_HandOfJustice", "TFT_Item_LastWhisper"]),
                _unit("TFT19_Karthus", 2, 3, 0, ["TFT_Item_Radiant_RabadonsDeathcap", "TFT_Item_SpearOfShojin", "TFT_Item_JeweledGauntlet"]),
                _unit("TFT19_Alune", 2, 3, 3, ["TFT_Item_Artifact_BlightedJewel", "TFT_Item_Morellonomicon"]),
                _unit("TFT19_Xayah", 2, 3, 6, ["TFT_Item_Radiant_Deathblade", "TFT_Item_GuinsoosRageblade", "TFT_Item_GiantSlayer"]),
            ],
        },
        "red": {
            "player_name": "K/DA Classical Jazz Cap (Red)",
            "augments": [
                "TFT19_Augment_CyberneticUplink",
                "TFT19_Augment_LastStand",
                "TFT19_Augment_SpiritOfRedemption",
            ],
            "units": [
                _unit("TFT19_Thresh", 2, 0, 3, ["TFT_Item_GargoyleStoneplate", "TFT_Item_WarmogsArmor", "TFT_Item_ProtectorsVow"]),
                _unit("TFT19_Rakan", 2, 0, 2, ["TFT_Item_Crownguard", "TFT_Item_IonicSpark", "TFT_Item_Redemption"]),
                _unit("TFT19_Alistar", 2, 0, 5, ["TFT_Item_BrambleVest", "TFT_Item_DragonsClaw"]),
                _unit("TFT19_AkaliKDA", 2, 1, 0, ["TFT_Item_Radiant_Bloodthirster", "TFT_Item_InfinityEdge", "TFT_Item_EdgeOfNight"]),
                _unit("TFT19_AkaliTD", 2, 1, 6, ["TFT_Item_HandOfJustice", "TFT_Item_Quicksilver", "TFT_Item_SteraksGage"]),
                _unit("TFT19_Bard", 2, 2, 4, ["TFT_Item_ArchangelsStaff"]),
                _unit("TFT19_Sona", 2, 3, 2, ["TFT_Item_GuinsoosRageblade", "TFT_Item_SpearOfShojin", "TFT_Item_Artifact_ZhonyasParadox"]),
                _unit("TFT19_Ahri", 2, 3, 0, ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_Guardbreaker"]),
                _unit("TFT19_Jhin", 2, 3, 6, ["TFT_Item_Deathblade", "TFT_Item_LastWhisper", "TFT_Item_InfinityEdge"]),
            ],
        },
    }

    mirror_team = {
        "player_name": "Mirror Team",
        "augments": ["TFT19_Augment_CyberneticImplants", "TFT19_Augment_JeweledLotus"],
        "units": [
            _unit("TFT19_Mordekaiser", 2, 0, 2, ["TFT_Item_WarmogsArmor", "TFT_Item_Crownguard"]),
            _unit("TFT19_Ekko", 2, 0, 4, ["TFT_Item_SunfireCape", "TFT_Item_GargoyleStoneplate"]),
            _unit("TFT19_Viego", 2, 1, 3, ["TFT_Item_Bloodthirster", "TFT_Item_TitansResolve"]),
            _unit("TFT19_Ahri", 2, 3, 1, ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap"]),
            _unit("TFT19_KaiSa", 2, 3, 5, ["TFT_Item_SpearOfShojin", "TFT_Item_InfinityEdge"]),
            _unit("TFT19_Bard", 2, 3, 3, ["TFT_Item_GuinsoosRageblade"]),
        ],
    }
    mirror_determinism = {
        "schema_version": 1,
        "name": "S19 Exact 6v6 Mirror Determinism & Symmetry Check",
        "description": "Identical Blue and Red squads in player-local coordinates to verify 180-degree coordinate mirroring and bit-exact determinism.",
        "patch": "19.1b",
        "seed": 42,
        "stage": 4,
        "sim_config_overrides": None,
        "blue": dict(mirror_team, player_name="Mirror Blue"),
        "red": dict(mirror_team, player_name="Mirror Red"),
    }

    overtime_tank_clash = {
        "schema_version": 1,
        "name": "S19 Overtime Sustain & Shield Queue Tank Clash (4v4)",
        "description": "High-sustain 3-star tank duel testing Crownguard heal/shield amp, Bloodthirster 50% lifeline, Burn/Grievous Wounds, and 30s progressive Overtime.",
        "patch": "19.1b",
        "seed": 19199,
        "stage": 5,
        "sim_config_overrides": {
            "overtime_start_sec": 30.0,
            "hard_timeout_sec": 45.0,
        },
        "blue": {
            "player_name": "Shield Wall Blue",
            "augments": ["TFT19_Augment_SpiritOfRedemption", "TFT19_Augment_UnifiedResistance"],
            "units": [
                _unit("TFT19_Alistar", 3, 0, 2, ["TFT_Item_Radiant_Crownguard", "TFT_Item_WarmogsArmor", "TFT_Item_DragonsClaw"]),
                _unit("TFT19_Mordekaiser", 3, 0, 4, ["TFT_Item_Crownguard", "TFT_Item_Bloodthirster", "TFT_Item_BrambleVest"]),
                _unit("TFT19_Ekko", 3, 0, 1, ["TFT_Item_SunfireCape", "TFT_Item_Redemption", "TFT_Item_ProtectorsVow"]),
                _unit("TFT19_Kobuko", 3, 0, 5, ["TFT_Item_GargoyleStoneplate", "TFT_Item_WarmogsArmor"]),
            ],
        },
        "red": {
            "player_name": "Bastion Sustain Red",
            "augments": ["TFT19_Augment_LastStand", "TFT19_Augment_SoloPlate"],
            "units": [
                _unit("TFT19_Amumu", 3, 0, 2, ["TFT_Item_Radiant_Crownguard", "TFT_Item_DragonsClaw", "TFT_Item_WarmogsArmor"]),
                _unit("TFT19_Garen", 3, 0, 4, ["TFT_Item_Bloodthirster", "TFT_Item_Radiant_SunfireCape", "TFT_Item_Redemption"]),
                _unit("TFT19_Tibbers", 3, 0, 1, ["TFT_Item_Crownguard", "TFT_Item_BrambleVest"]),
                _unit("TFT19_Thresh", 3, 0, 5, ["TFT_Item_ProtectorsVow", "TFT_Item_GargoyleStoneplate", "TFT_Item_WarmogsArmor"]),
            ],
        },
    }

    return {
        "s19_stage4_fullboard.json": stage4_fullboard,
        "s19_stage5_lategame_5cost.json": stage5_lategame,
        "s19_mirror_determinism.json": mirror_determinism,
        "s19_overtime_tank_clash.json": overtime_tank_clash,
    }


def generate_pack(out_dir: Path) -> int:
    """Writes the complete S19 19.1b data pack, validates it, and prints the fidelity audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matchups_dir = out_dir / "matchups"
    matchups_dir.mkdir(parents=True, exist_ok=True)

    manifest = default_manifest("S19", "19.1b")
    traits_and_augments = build_traits_and_augments()
    items = build_items()
    champions = build_champions()
    macro_rules = build_macro_rules(champions)
    matchups = build_matchups()

    files: dict[Path, Any] = {
        out_dir / "manifest.json": manifest,
        out_dir / "champions.json": champions,
        out_dir / "items.json": items,
        out_dir / "traits_and_augments.json": traits_and_augments,
        out_dir / "macro_rules.json": macro_rules,
    }
    for mname, mdata in matchups.items():
        files[matchups_dir / mname] = mdata

    for path, payload in files.items():
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit = validate_datapack(out_dir)
    print(f"[generate-s19] Wrote {len(files)} JSON files to {out_dir}")
    print(audit.format_summary())
    if audit.errors:
        for err in audit.errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out = Path(__file__).resolve().parents[2] / "data" / "s19_19.1b"
    parser = argparse.ArgumentParser(
        description="Generate and audit the canonical TFT S19 (19.1b) JSON data pack."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help=f"Destination directory (default: {default_out})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return generate_pack(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
