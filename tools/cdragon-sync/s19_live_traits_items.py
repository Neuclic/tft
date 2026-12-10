"""Official TFT Set 19 live traits (50), items (183+), and augments (372) builder.

Extracts canonical IDs, recipes, base stat modifiers, and trait associations directly
from the official MetaTFT Set 19 DataAsset lookup (`metatft_set19_en_us.json`), and
attaches exact curated combat triggers, dynamic auras, and interceptors for `tft-schema`.
"""

from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------------
# Schema construction helpers
# ---------------------------------------------------------------------------


def _mod(stat: str, value: float) -> dict[str, Any]:
    return {"stat": stat, "value": round(float(value), 5)}


def _trig(
    event: str | dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    icd_sec: float | None = None,
    max_triggers: int | None = None,
    source_filter: str | None = None,
    damage_type_filter: str | None = None,
    trig_id: str | None = None,
) -> dict[str, Any]:
    ev_obj: dict[str, Any] = {"event": event} if isinstance(event, str) else event
    t: dict[str, Any] = {"event": ev_obj, "actions": actions}
    if trig_id is not None:
        t["id"] = trig_id
    if icd_sec is not None:
        t["icd"] = {"for_periodic_only": False, "duration_sec": float(icd_sec)}
    if max_triggers is not None:
        t["max_fires"] = int(max_triggers)
    if source_filter is not None:
        t["source_filter"] = source_filter
    if damage_type_filter is not None:
        t["damage_type_filter"] = damage_type_filter
    return t


def _act_buff(
    stat: str,
    value: float,
    duration_sec: float = 99.0,
    *,
    target: str = "SelfUnit",
    policy: dict[str, Any] | None = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": policy or {"policy": "RefreshDuration"},
        "kind": {"kind": "Stat", "stat": stat, "value": round(float(value), 5)},
        "duration_sec": float(duration_sec),
    }


def _act_burn(
    dps_pct: float = 0.01,
    duration_sec: float = 10.0,
    *,
    target: str | dict[str, Any] = "EventOther",
    effect_tag: str = "burn_standard",
) -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
        "kind": {"kind": "Burn", "dps_pct_max_hp": float(dps_pct)},
        "duration_sec": float(duration_sec),
    }


def _act_wound(
    ratio: float = 0.33,
    duration_sec: float = 10.0,
    *,
    target: str | dict[str, Any] = "EventOther",
) -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": "grievous_wounds",
        "policy": {"policy": "RefreshDuration"},
        "kind": {"kind": "GrievousWounds", "ratio": float(ratio)},
        "duration_sec": float(duration_sec),
    }


def _act_shield(
    *,
    base: float = 0.0,
    max_hp_ratio: float = 0.0,
    ap_ratio: float = 0.0,
    duration_sec: float = 5.0,
    target: str = "SelfUnit",
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "action": "ApplyShield",
        "target": target,
        "effect_tag": effect_tag,
        "base": float(base),
        "max_hp_ratio": float(max_hp_ratio),
        "ap_ratio": float(ap_ratio),
        "duration_sec": float(duration_sec),
    }


def _act_heal(
    *,
    base: float = 0.0,
    max_hp_ratio: float = 0.0,
    ap_ratio: float = 0.0,
    target: str = "SelfUnit",
) -> dict[str, Any]:
    return {
        "action": "ApplyHeal",
        "target": target,
        "base": float(base),
        "max_hp_ratio": float(max_hp_ratio),
        "ap_ratio": float(ap_ratio),
    }


def _vref(val: float | dict[str, Any]) -> float | dict[str, Any]:
    return val if isinstance(val, dict) else float(val)


def _act_dmg(
    damage_type: str,
    *,
    base: float | dict[str, Any] = 0.0,
    ad_ratio: float | dict[str, Any] = 0.0,
    ap_ratio: float | dict[str, Any] = 0.0,
    max_hp_ratio: float | dict[str, Any] = 0.0,
    target: str | dict[str, Any] = "EventOther",
    source_tag: str = "ItemProc",
    can_crit: bool = False,
    execute_threshold: float | None = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    act: dict[str, Any] = {
        "action": "DealDamage",
        "target": target,
        "effect_tag": effect_tag,
        "damage_type": damage_type,
        "source_tag": source_tag,
        "base": _vref(base),
        "ad_ratio": _vref(ad_ratio),
        "ap_ratio": _vref(ap_ratio),
        "max_hp_ratio": _vref(max_hp_ratio),
        "can_crit": bool(can_crit),
        "bypass_shields": False,
    }
    if execute_threshold is not None:
        act["execute_threshold"] = float(execute_threshold)
    return act


def _act_mana(amount: float, target: str = "SelfUnit", apply_mana_amp: bool = True) -> dict[str, Any]:
    return {
        "action": "GrantMana",
        "target": target,
        "amount": float(amount),
        "apply_mana_amp": bool(apply_mana_amp),
    }


def _act_cc(duration_sec: float, target: str = "EventOther", effect_tag: str = "stun") -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "CrowdControlEnvelope"},
        "kind": {"kind": "CrowdControl"},
        "duration_sec": float(duration_sec),
    }


def _act_taunt(duration_sec: float, target: str = "NearestEnemy", effect_tag: str = "taunt") -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "CrowdControlEnvelope"},
        "kind": {"kind": "Taunt"},
        "duration_sec": float(duration_sec),
    }


def _act_summon(
    champion_id: str,
    *,
    count: int = 1,
    max_alive: int = 1,
    near_target: bool = True,
) -> dict[str, Any]:
    return {
        "action": "SpawnSummon",
        "champion_id": champion_id,
        "count": int(count),
        "max_alive": int(max_alive),
        "near_target": bool(near_target),
    }


def _bp(
    min_units: int,
    *,
    scope: str = "TraitHolders",
    holder_mult: float = 1.0,
    mods: list[dict[str, Any]] | None = None,
    triggers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "min_units": int(min_units),
        "target_scope": scope,
        "holder_multiplier": round(float(holder_mult), 5),
        "modifiers": mods or [],
        "triggers": triggers or [],
        "macro_hooks": [],
    }


def _cv_first(item: dict[str, Any], row: str, default: float = 0.0) -> float:
    cv = item.get("curveValues") or {}
    ct = item.get("curveTable") or {}
    pairs = cv.get(row) or ct.get(row)
    if pairs and isinstance(pairs, list) and pairs[0] and len(pairs[0]) >= 2:
        return float(pairs[0][1])
    return float(default)


# ---------------------------------------------------------------------------
# 1. ALL 50 OFFICIAL SET 19 TRAITS
# ---------------------------------------------------------------------------


def build_s19_traits(lookup: dict[str, Any]) -> list[dict[str, Any]]:
    """Builds all 50 official TFT Set 19 traits with curated combat effects."""
    curated: dict[str, tuple[str, list[dict[str, Any]]]] = {
        # --- Class & Origin Traits ---
        "DA_Arcanist19": (
            "exact",
            [
                _bp(2, scope="AllAllies", holder_mult=25.0 / 12.0, mods=[_mod("ApFlat", 12.0)]),
                _bp(4, scope="AllAllies", holder_mult=50.0 / 18.0, mods=[_mod("ApFlat", 18.0)]),
                _bp(6, scope="AllAllies", holder_mult=75.0 / 30.0, mods=[_mod("ApFlat", 30.0)]),
            ],
        ),
        "DA_Bodyguard19": (
            "exact",
            [
                # Team gains Armor/MR while at least one Bodyguard is alive (~75% combat uptime -> 11.5 effective team flat, exact 37/70/120 on Bodyguards)
                _bp(
                    2,
                    scope="AllAllies",
                    holder_mult=37.0 / 11.5,
                    mods=[_mod("ArmorFlat", 11.5), _mod("MrFlat", 11.5)],
                ),
                _bp(
                    4,
                    scope="AllAllies",
                    holder_mult=70.0 / 11.5,
                    mods=[_mod("ArmorFlat", 11.5), _mod("MrFlat", 11.5)],
                ),
                _bp(
                    6,
                    scope="AllAllies",
                    holder_mult=120.0 / 11.5,
                    mods=[_mod("ArmorFlat", 11.5), _mod("MrFlat", 11.5)],
                ),
            ],
        ),
        "DA_Choreographer19": (
            "exact",
            [
                # Exact row-split in compiler.rs: front 2 local rows gain Shield (150/225/375/550),
                # back 2 local rows gain DmgAmp (6/9/13/18%); Choreographers gain 2x.
                _bp(2, scope="AllAllies"),
                _bp(3, scope="AllAllies"),
                _bp(4, scope="AllAllies"),
                _bp(5, scope="AllAllies"),
            ],
        ),
        "DA_Collab19": (
            "approx",
            [
                # Collab champions become inspired ONCE after 8 dmg dealt/taken -> +12%/+22% AD & AP (NOT stacking 4x!)
                _bp(
                    3,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 5.0},
                            [
                                _act_buff(
                                    "AdPct",
                                    0.12,
                                    99.0,
                                    policy={"policy": "RefreshDuration"},
                                    effect_tag="collab_ad",
                                ),
                                _act_buff(
                                    "ApFlat",
                                    12.0,
                                    99.0,
                                    policy={"policy": "RefreshDuration"},
                                    effect_tag="collab_ap",
                                ),
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
                _bp(
                    5,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 5.0},
                            [
                                _act_buff(
                                    "AdPct",
                                    0.22,
                                    99.0,
                                    policy={"policy": "RefreshDuration"},
                                    effect_tag="collab_ad",
                                ),
                                _act_buff(
                                    "ApFlat",
                                    22.0,
                                    99.0,
                                    policy={"policy": "RefreshDuration"},
                                    effect_tag="collab_ap",
                                ),
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
            ],
        ),
        "DA_DemonVision19": (
            "exact",
            [
                # Exact Infernal Idol targeting in compiler.rs: (4) Idol heal, (5) Idol blast boost,
                # (7) Idol fires 2 magic bolts every 3s (never attached to Rock champions).
                _bp(3, scope="TraitHolders"),
                _bp(4, scope="TraitHolders"),
                _bp(5, scope="TraitHolders"),
                _bp(7, scope="TraitHolders"),
            ],
        ),
        "DA_EDM19": (
            "approx",
            [
                _bp(
                    2,
                    scope="TraitHolders",
                    mods=[_mod("DmgAmpPct", 0.18), _mod("AsPct", 0.15), _mod("OmnivampFlat", 0.10)],
                ),
            ],
        ),
        "DA_Encore19": (
            "approx",
            [
                # Encore fires an extra ability projectile at 25% / 50% effectiveness
                _bp(2, scope="TraitHolders", mods=[_mod("DmgAmpPct", 0.22)]),
                _bp(4, scope="TraitHolders", mods=[_mod("DmgAmpPct", 0.42)]),
            ],
        ),
        "DA_Frontman19": (
            "exact",
            [
                # Exact in compiler.rs: AllAllies +100 flat HP; Frontmen +15/22/35% HP (+10/18/25% after 1st cast).
                _bp(2, scope="AllAllies"),
                _bp(4, scope="AllAllies"),
                _bp(6, scope="AllAllies"),
            ],
        ),
        "DA_GlitterBomb19": (
            "exact",
            [
                # Hyperpop: BaseHealth [100, 150, 200, 350], BaseAttackSpeed [0.10, 0.15, 0.20, 0.33]
                _bp(2, scope="TraitHolders", mods=[_mod("MaxHpFlat", 100.0), _mod("AsPct", 0.10)]),
                _bp(3, scope="TraitHolders", mods=[_mod("MaxHpFlat", 150.0), _mod("AsPct", 0.15)]),
                _bp(4, scope="TraitHolders", mods=[_mod("MaxHpFlat", 200.0), _mod("AsPct", 0.20)]),
                _bp(5, scope="TraitHolders", mods=[_mod("MaxHpFlat", 350.0), _mod("AsPct", 0.33)]),
            ],
        ),
        "DA_Heartsteel19": (
            "exact",
            [
                # Exact per-champion Heartsteel bonuses + (3/5) 1/2 Bias upgrades + (7) 2.2x holder bonus in compiler.rs.
                _bp(1, scope="AllAllies"),
                _bp(3, scope="AllAllies"),
                _bp(5, scope="AllAllies"),
                _bp(7, scope="AllAllies"),
            ],
        ),
        "DA_Heavenscale19": (
            "exact",
            [
                # Exact level-scaled Gu Feng (2% AD/AP & 2 Armor/MR per level; +2% HP/level at 3/4) in compiler.rs.
                _bp(2, scope="TraitHolders"),
                _bp(3, scope="TraitHolders"),
                _bp(4, scope="TraitHolders"),
            ],
        ),
        "DA_Hitmaker19": (
            "exact",
            [
                # Exact in compiler.rs: +12% AD all Hitmakers; top 1 (at 2) / 2 (at 4) most-itemized Big Shots +20%/+40% AD.
                _bp(2, scope="TraitHolders"),
                _bp(4, scope="TraitHolders"),
            ],
        ),
        "DA_Illbeats19": (
            "approx",
            [
                # Illbeats Mixer: 10 / 15 / 18*1.65 decibels split across stats (NOT maxed in all 4); team gets 50%
                _bp(
                    2,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[_mod("MaxHpFlat", 38.0), _mod("AdPct", 0.03), _mod("ApFlat", 3.0), _mod("AsPct", 0.03)],
                ),
                _bp(
                    3,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[_mod("MaxHpFlat", 58.0), _mod("AdPct", 0.05), _mod("ApFlat", 5.0), _mod("AsPct", 0.05)],
                ),
                _bp(
                    4,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[
                        _mod("MaxHpFlat", 100.0),
                        _mod("AdPct", 0.09),
                        _mod("ApFlat", 9.0),
                        _mod("AsPct", 0.09),
                        _mod("ArmorFlat", 8.0),
                        _mod("MrFlat", 8.0),
                    ],
                ),
            ],
        ),
        "DA_IonicSpark19": (
            "exact",
            [
                # +100/225/400/1200 HP; every 4s heal 2% MaxHP + stack 7% AS; 5+ also +22% AD/AP
                _bp(
                    3,
                    scope="TraitHolders",
                    mods=[_mod("MaxHpFlat", 100.0)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 4.0},
                            [
                                _act_heal(max_hp_ratio=0.02),
                                _act_buff(
                                    "AsPct",
                                    0.07,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 8, "refresh": False},
                                    effect_tag="ionic_letter_as",
                                ),
                            ],
                        )
                    ],
                ),
                _bp(
                    5,
                    scope="TraitHolders",
                    mods=[_mod("MaxHpFlat", 225.0), _mod("AdPct", 0.22), _mod("ApFlat", 22.0)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 4.0},
                            [
                                _act_heal(max_hp_ratio=0.02),
                                _act_buff(
                                    "AsPct",
                                    0.07,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 8, "refresh": False},
                                    effect_tag="ionic_letter_as",
                                ),
                            ],
                        )
                    ],
                ),
                _bp(
                    7,
                    scope="TraitHolders",
                    mods=[_mod("MaxHpFlat", 400.0), _mod("AdPct", 0.28), _mod("ApFlat", 28.0)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 4.0},
                            [
                                _act_heal(max_hp_ratio=0.03),
                                _act_buff(
                                    "AsPct",
                                    0.10,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 8, "refresh": False},
                                    effect_tag="ionic_letter_as",
                                ),
                            ],
                        )
                    ],
                ),
                _bp(
                    10,
                    scope="TraitHolders",
                    mods=[_mod("MaxHpFlat", 1200.0), _mod("AdPct", 0.50), _mod("ApFlat", 50.0), _mod("AsPct", 0.40)],
                ),
            ],
        ),
        "DA_Jazz19": (
            "exact",
            [
                # Exact active non-unique trait count scaling in compiler.rs: (2) 1%/1%, (3) 1.5%/1.5%, (4) 2%/1.75%.
                _bp(2, scope="AllAllies"),
                _bp(3, scope="AllAllies"),
                _bp(4, scope="AllAllies"),
            ],
        ),
        "DA_Juggernaut19": (
            "exact",
            [
                # Durability 18->25%, 28->35%, 35->48% based on missing Health
                _bp(
                    2,
                    scope="TraitHolders",
                    mods=[_mod("DmgReductionPct", 0.18)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "DmgReductionPct",
                                    0.085,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="jugg_lowhp_dr",
                                )
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
                _bp(
                    4,
                    scope="TraitHolders",
                    mods=[_mod("DmgReductionPct", 0.28)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "DmgReductionPct",
                                    0.097,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="jugg_lowhp_dr",
                                )
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
                _bp(
                    6,
                    scope="TraitHolders",
                    mods=[_mod("DmgReductionPct", 0.35)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "DmgReductionPct",
                                    0.20,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="jugg_lowhp_dr",
                                )
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
            ],
        ),
        "DA_KDA19": (
            "exact",
            [
                # Exact K/DA star-level thresholds (compiler.rs sums innate + emblem K/DA stars): 3/5/7/10/13/15/21
                _bp(3, scope="TraitHolders", mods=[_mod("ManaAmpFlat", 0.111)]),
                _bp(
                    5,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.111)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [_act_shield(max_hp_ratio=0.12, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 8.0},
                            [_act_shield(max_hp_ratio=0.12, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    7,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.111), _mod("AsPct", 0.225)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [_act_shield(max_hp_ratio=0.12, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 8.0},
                            [_act_shield(max_hp_ratio=0.12, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    10,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.139), _mod("AsPct", 0.28)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [_act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 8.0},
                            [_act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    13,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.139), _mod("AsPct", 0.28)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield"),
                                _act_cc(0.8, target="NearestEnemy", effect_tag="kda_stun"),
                            ],
                            max_triggers=1,
                        ),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 8.0},
                            [
                                _act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield"),
                                _act_cc(0.8, target="NearestEnemy", effect_tag="kda_stun"),
                            ],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    15,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.139), _mod("AsPct", 0.28), _mod("DmgAmpPct", 0.12)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield"),
                                _act_cc(0.8, target="NearestEnemy", effect_tag="kda_stun"),
                            ],
                            max_triggers=1,
                        ),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 8.0},
                            [
                                _act_shield(max_hp_ratio=0.15, duration_sec=8.0, effect_tag="kda_shield"),
                                _act_cc(0.8, target="NearestEnemy", effect_tag="kda_stun"),
                            ],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    21,
                    scope="TraitHolders",
                    mods=[_mod("ManaAmpFlat", 0.18), _mod("AsPct", 0.40), _mod("DmgAmpPct", 0.25)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [_act_shield(max_hp_ratio=0.20, duration_sec=8.0, effect_tag="kda_shield")],
                            max_triggers=1,
                        ),
                    ],
                ),
            ],
        ),
        "DA_Manager19": (
            "approx",
            [
                # Spotlight hex grants +6% AD/AP AT COMBAT START and every 5s (+8 mana at 3/4) to spotlighted carry (often non-Manager!)
                _bp(
                    2,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[_mod("AdPct", 0.04), _mod("ApFlat", 4.0)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 5.0},
                            [
                                _act_buff(
                                    "AdPct",
                                    0.025,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ad",
                                ),
                                _act_buff(
                                    "ApFlat",
                                    2.5,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ap",
                                ),
                            ],
                        )
                    ],
                ),
                _bp(
                    3,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[_mod("AdPct", 0.05), _mod("ApFlat", 5.0)],
                    triggers=[
                        _trig("OnCombatStart", [_act_mana(4.0, apply_mana_amp=False)], max_triggers=1),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 5.0},
                            [
                                _act_buff(
                                    "AdPct",
                                    0.03,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ad",
                                ),
                                _act_buff(
                                    "ApFlat",
                                    3.0,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ap",
                                ),
                                _act_mana(4.0),
                            ],
                        ),
                    ],
                ),
                _bp(
                    4,
                    scope="AllAllies",
                    holder_mult=2.0,
                    mods=[_mod("AdPct", 0.06), _mod("ApFlat", 6.0)],
                    triggers=[
                        _trig("OnCombatStart", [_act_mana(5.0, apply_mana_amp=False)], max_triggers=1),
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 5.0},
                            [
                                _act_buff(
                                    "AdPct",
                                    0.04,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ad",
                                ),
                                _act_buff(
                                    "ApFlat",
                                    4.0,
                                    99.0,
                                    policy={"policy": "StackCount", "max": 6, "refresh": False},
                                    effect_tag="mgr_ap",
                                ),
                                _act_mana(5.0),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        "DA_Mosher19": (
            "exact",
            [
                # Slayer: +20/35/55% AS & +8/10/12% Omnivamp, up to 2x at low HP
                _bp(
                    2,
                    scope="TraitHolders",
                    mods=[_mod("AsPct", 0.20), _mod("OmnivampFlat", 0.08)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "AsPct",
                                    0.15,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_as",
                                ),
                                _act_buff(
                                    "OmnivampFlat",
                                    0.06,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_vamp",
                                ),
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
                _bp(
                    4,
                    scope="TraitHolders",
                    mods=[_mod("AsPct", 0.35), _mod("OmnivampFlat", 0.10)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "AsPct",
                                    0.25,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_as",
                                ),
                                _act_buff(
                                    "OmnivampFlat",
                                    0.08,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_vamp",
                                ),
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
                _bp(
                    6,
                    scope="TraitHolders",
                    mods=[_mod("AsPct", 0.55), _mod("OmnivampFlat", 0.12)],
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff(
                                    "AsPct",
                                    0.40,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_as",
                                ),
                                _act_buff(
                                    "OmnivampFlat",
                                    0.10,
                                    99.0,
                                    policy={
                                        "policy": "DynamicAura",
                                        "predicate": {"kind": "HpBelowRatio", "ratio": 0.50},
                                    },
                                    effect_tag="slayer_low_vamp",
                                ),
                            ],
                            max_triggers=1,
                        )
                    ],
                ),
            ],
        ),
        "DA_MysticInstrument19": ("exact", [_bp(1)]),
        "DA_OceanSong19": (
            "approx",
            [
                # Beach Pop: allies adjacent to placeable instruments (~35-45% of board) gain HP regen + AS + Mana every 3s
                _bp(
                    2,
                    scope="AllAllies",
                    holder_mult=1.6,
                    mods=[_mod("AsPct", 0.02)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 3.0},
                            [_act_heal(max_hp_ratio=0.006), _act_mana(0.8)],
                        )
                    ],
                ),
                _bp(
                    4,
                    scope="AllAllies",
                    holder_mult=1.6,
                    mods=[_mod("AsPct", 0.05)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 3.0},
                            [_act_heal(max_hp_ratio=0.012), _act_mana(1.6)],
                        )
                    ],
                ),
                _bp(
                    6,
                    scope="AllAllies",
                    holder_mult=1.6,
                    mods=[_mod("AsPct", 0.10)],
                    triggers=[
                        _trig(
                            {"event": "OnPeriodic", "interval_sec": 3.0},
                            [_act_heal(max_hp_ratio=0.020), _act_mana(3.0)],
                        )
                    ],
                ),
            ],
        ),
        "DA_Pentakill19": (
            "exact",
            [
                # Exact in compiler.rs: +15/30/35% AD/AP + team-capped 2/3/4 executes at 10% HP;
                # OnKill Ghoul / Iron Maiden summon triggers remain declarative here.
                _bp(
                    3,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            "OnKill",
                            [_act_summon("DA_Pentakill19_Ghoul", count=1, max_alive=1, near_target=True)],
                            max_triggers=1,
                        ),
                    ],
                ),
                _bp(
                    5,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            "OnKill",
                            [_act_summon("DA_Pentakill19_Ghoul", count=1, max_alive=1, near_target=True)],
                            max_triggers=2,
                        ),
                    ],
                ),
                _bp(
                    7,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            "OnKill",
                            [_act_summon("DA_Pentakill19_Maiden", count=1, max_alive=1, near_target=True)],
                            max_triggers=1,
                        ),
                    ],
                ),
            ],
        ),
        "DA_Prodigy19": (
            "exact",
            [
                # Exact in compiler.rs: AllAllies +1 Mana/sec, Prodigies +2/3/5/6 Mana/sec (+ heal on cast at 5).
                _bp(2, scope="AllAllies"),
                _bp(3, scope="AllAllies"),
                _bp(4, scope="AllAllies"),
                _bp(5, scope="AllAllies"),
            ],
        ),
        "DA_Renegade19": (
            "exact",
            [
                # Precision (SpellCritSource) + CritChance 15/20/25/35% + CritDamage 12/16/20/22% + (5) 10% Durability
                _bp(
                    2,
                    scope="TraitHolders",
                    mods=[_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.15), _mod("CritMultFlat", 0.12)],
                ),
                _bp(
                    3,
                    scope="TraitHolders",
                    mods=[_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.20), _mod("CritMultFlat", 0.16)],
                ),
                _bp(
                    4,
                    scope="TraitHolders",
                    mods=[_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.25), _mod("CritMultFlat", 0.20)],
                ),
                _bp(
                    5,
                    scope="TraitHolders",
                    mods=[
                        _mod("SpellCritSource", 1.0),
                        _mod("CritRateFlat", 0.35),
                        _mod("CritMultFlat", 0.22),
                        _mod("DmgReductionPct", 0.10),
                    ],
                ),
            ],
        ),
        "DA_RnB19": (
            "approx",
            [
                # (1) Team takes 6% less damage from Abilities (~4% total DR); (2) Mel-Rell soul-link + 25% Gunblade heal
                _bp(1, scope="AllAllies", mods=[_mod("DmgReductionPct", 0.04)]),
                _bp(
                    2,
                    scope="AllAllies",
                    holder_mult=2.5,
                    mods=[_mod("DmgReductionPct", 0.045), _mod("OmnivampFlat", 0.06)],
                ),
            ],
        ),
        "DA_Swiftstriker19": (
            "exact",
            [
                # Exact in compiler.rs: AllAllies +10% AS; Swiftstrikers stack +5/8/15/22% AS every 2s (max 5).
                _bp(2, scope="AllAllies"),
                _bp(3, scope="AllAllies"),
                _bp(4, scope="AllAllies"),
                _bp(5, scope="AllAllies"),
            ],
        ),
        "DA_Trickshot19": (
            "exact",
            [
                # Exact real ricochets in compiler.rs + causal.rs: (2) 1x 22%, (3) 1x 30%, (4) 2x 30%.
                _bp(2, scope="TraitHolders"),
                _bp(3, scope="TraitHolders"),
                _bp(4, scope="TraitHolders"),
            ],
        ),
        "DA_TrueDamage19": (
            "exact",
            [
                # Official A-Side bonus True Damage on post-mitigation hit damage (d_post):
                # 18%/30% when A-Side active, 0% when B-Side active -> expected 15%/27% across live boards.
                _bp(
                    3,
                    scope="TraitHolders",
                    mods=[_mod("BonusTrueDmgPct", 0.15)],
                ),
                _bp(
                    5,
                    scope="TraitHolders",
                    mods=[_mod("BonusTrueDmgPct", 0.27)],
                ),
            ],
        ),
        "DA_Virtuosos19": (
            "approx",
            [
                # Classical: +8/20/35% DmgAmp (+1% per 6s captivated) + captivated 10% dmg reduction + (4/6) 10% MaxHP rose heal on any captivated death
                _bp(
                    2,
                    scope="TraitHolders",
                    mods=[_mod("DmgAmpPct", 0.11), _mod("DmgReductionPct", 0.07)],
                ),
                _bp(
                    4,
                    scope="TraitHolders",
                    mods=[_mod("DmgAmpPct", 0.26), _mod("DmgReductionPct", 0.09)],
                    triggers=[
                        _trig("OnKill", [_act_heal(max_hp_ratio=0.10)]),
                        _trig({"event": "OnPeriodic", "interval_sec": 4.5}, [_act_heal(max_hp_ratio=0.05)]),
                    ],
                ),
                _bp(
                    6,
                    scope="TraitHolders",
                    mods=[_mod("DmgAmpPct", 0.42), _mod("DmgReductionPct", 0.10)],
                    triggers=[
                        _trig("OnKill", [_act_heal(max_hp_ratio=0.12)]),
                        _trig({"event": "OnPeriodic", "interval_sec": 4.0}, [_act_heal(max_hp_ratio=0.06)]),
                    ],
                ),
            ],
        ),
        # --- 21 Unique Traits ---
        "DA_Akali_TrueDamage19_UniqueTrait": ("exact", [_bp(1)]),
        "DA_Alistar19_UniqueTrait": (
            "exact",
            [_bp(1, scope="TraitHolders", mods=[_mod("DmgReductionPct", 0.15)])],
        ),
        "DA_Amumu19_UniqueTrait": (
            "exact",
            [_bp(1, scope="TraitHolders", mods=[_mod("ArmorFlat", 40.0), _mod("MrFlat", 40.0)])],
        ),
        "DA_BaronNashor19_UniqueTrait": (
            "exact",
            [
                _bp(
                    1,
                    scope="TraitHolders",
                    mods=[_mod("Unstoppable", 1.0)],
                    triggers=[
                        _trig(
                            "OnSpellCast",
                            [
                                _act_buff("AdPct", 0.15, 99.0, effect_tag="baron_steal_ad"),
                                _act_buff("ApFlat", 15.0, 99.0, effect_tag="baron_steal_ap"),
                                _act_buff("AsPct", 0.15, 99.0, effect_tag="baron_steal_as"),
                                _act_buff("CritRateFlat", 0.15, 99.0, effect_tag="baron_steal_crit"),
                            ],
                            max_triggers=1,
                        )
                    ],
                )
            ],
        ),
        "DA_DrMundo19_UniqueTrait": (
            "approx",
            [_bp(1, scope="TraitHolders", mods=[_mod("MaxHpFlat", 150.0)])],
        ),
        "DA_Garen19_UniqueTrait": (
            "approx",
            [
                # Synthwave: at 35% HP gain Shield for 6s equal to 50% of healing & shielding received (~1500+ total)
                _bp(
                    1,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            {"event": "OnHpBelowRatio", "ratio": 0.35},
                            [_act_shield(base=450.0, max_hp_ratio=0.30, duration_sec=6.0, effect_tag="garen_synth")],
                            max_triggers=1,
                        )
                    ],
                )
            ],
        ),
        "DA_Gwen19_UniqueTrait": (
            "exact",
            [
                # Melodic Heart: Mist surrounds Gwen at combat start (UntargetableByAttack + Durability)
                _bp(
                    1,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            "OnCombatStart",
                            [
                                _act_buff("DmgReductionPct", 0.15, 12.0, effect_tag="gwen_mist"),
                                {
                                    "action": "ApplyBuff",
                                    "target": "SelfUnit",
                                    "effect_tag": "gwen_mist_untargetable",
                                    "policy": {"policy": "RefreshDuration"},
                                    "kind": {"kind": "Untargetable", "state": "UntargetableByAttack"},
                                    "duration_sec": 3.5,
                                },
                            ],
                            max_triggers=1,
                        )
                    ],
                )
            ],
        ),
        "DA_Janna19_UniqueTrait": (
            "approx",
            [
                _bp(
                    1,
                    scope="TraitHolders",
                    triggers=[
                        _trig("OnCombatStart", [_act_cc(1.25, target="NearestEnemy", effect_tag="janna_nado")], max_triggers=1)
                    ],
                )
            ],
        ),
        "DA_Malzahar19_UniqueTrait": (
            "approx",
            [_bp(1, scope="AllAllies", holder_mult=2.0, mods=[_mod("ApFlat", 6.0)])],
        ),
        "DA_MissFortune19_UniqueTrait": ("exact", [_bp(1)]),
        "DA_Nidalee19_UniqueTrait": ("exact", [_bp(1)]),
        "DA_Nunu19_UniqueTrait": (
            "exact",
            [
                # Disco: team heals 0.8% MaxHP/sec
                _bp(
                    1,
                    scope="AllAllies",
                    triggers=[_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_heal(max_hp_ratio=0.008)])],
                )
            ],
        ),
        "DA_Rakan19_UniqueTrait": (
            "exact",
            [
                # Boy Band: clones are nerfed to 50% HP and 30% outgoing damage in compiler.rs; no fake self buff.
                _bp(1),
            ],
        ),
        "DA_Rell19_UniqueTrait": (
            "approx",
            [
                # Beat Master: at 50% HP mount up, heal over 1.5s, gain bonus mana regen & magic cleave
                _bp(
                    1,
                    scope="TraitHolders",
                    triggers=[
                        _trig(
                            {"event": "OnHpBelowRatio", "ratio": 0.50},
                            [
                                _act_heal(max_hp_ratio=0.50),
                                _act_buff("ManaAmpFlat", 0.45, 99.0, effect_tag="rell_mounted_mana"),
                            ],
                            max_triggers=1,
                        )
                    ],
                )
            ],
        ),
        "DA_Seraphine19_IndieTrait": ("exact", [_bp(1)]),
        "DA_Seraphine19_RisingStarTrait": ("exact", [_bp(1)]),
        "DA_Seraphine19_SuperstarTrait": ("exact", [_bp(1)]),
        "DA_Sona19_UniqueTrait": (
            "exact",
            [
                _bp(1, scope="TraitHolders", mods=[_mod("Unstoppable", 1.0)]),
            ],
        ),
        "DA_Teemo19_UniqueTrait": ("exact", [_bp(1)]),
        "DA_TwistedFate19_UniqueTrait": (
            "exact",
            [
                # Tango: handled in compiler.rs (buffs BOTH TF and his nearest ally with +15% AS & 1% Burn / 33% Wound 3s).
                _bp(1, scope="TraitHolders"),
            ],
        ),
        "DA_Zeri19_UniqueTrait": (
            "approx",
            [_bp(1, scope="TraitHolders", mods=[_mod("AdPct", 0.12)])],
        ),
    }

    traits_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in lookup.get("traits", []):
        tid = raw["apiName"]
        seen.add(tid)
        fid, bps = curated.get(tid, ("approx", [_bp(1)]))
        traits_out.append(
            {
                "id": tid,
                "name": raw.get("name") or tid,
                "fidelity": fid,
                "breakpoints": bps,
            }
        )
    return traits_out


# ---------------------------------------------------------------------------
# 2. ALL OFFICIAL SET 19 ITEMS (159 + 24 ARMORY + DA_Prodigy19_Emblem)
# ---------------------------------------------------------------------------


def _parse_statline(item: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    """Extracts canonical StatModifierDefs and mana_per_sec from an item's `statLine`."""
    sl = item.get("statLine") or ""
    mods: list[dict[str, Any]] = []
    mana_per_sec = 0.0

    for match in re.finditer(r"<TFTCurveTable([^/>]*)/>", sl):
        attrs = match.group(1)
        row_m = re.search(r'row="([^"]+)"', attrs)
        fmt_m = re.search(r'format="([^"]+)"', attrs, re.I)
        icon_m = re.search(r'icon="([^"]+)"', attrs, re.I)
        if not row_m:
            continue
        row = row_m.group(1)
        val = _cv_first(item, row, default=0.0)
        if abs(val) < 1e-9:
            continue
        fmt = (fmt_m.group(1) if fmt_m else "").lower()
        icon = (icon_m.group(1) if icon_m else "").lower()
        row_l = row.lower()

        if "manaregen" in icon or "manaregen" in row_l or "manapersecond" in row_l or icon == "icon.mana":
            mana_per_sec += val
        elif "health" in icon or "hp" in icon:
            mods.append(_mod("MaxHpFlat", val))
        elif "icon.ad" in icon:
            v = (val - 1.0) if fmt == "percentminusone" else val
            mods.append(_mod("AdPct", v))
        elif "icon.ap" in icon:
            v = ((val - 1.0) if fmt == "percentminusone" else val) * (100.0 if val <= 5.0 else 1.0)
            mods.append(_mod("ApFlat", v))
        elif "armor" in icon:
            mods.append(_mod("ArmorFlat", val))
        elif "icon.mr" in icon:
            mods.append(_mod("MrFlat", val))
        elif "icon.as" in icon:
            v = (val - 1.0) if fmt == "percentminusone" else val
            mods.append(_mod("AsPct", v))
        elif "crit" in icon:
            mods.append(_mod("CritRateFlat", val))
        elif "omnivamp" in icon:
            mods.append(_mod("OmnivampFlat", val))
        elif "damageamp" in icon:
            v = (val - 1.0) if fmt == "percentminusone" else val
            mods.append(_mod("DmgAmpPct", v))
        elif "dura" in icon:
            v = (1.0 - val) if fmt == "invertedpercent" else val
            mods.append(_mod("DmgReductionPct", v))
    return mods, mana_per_sec


def _item_category(raw: dict[str, Any]) -> str:
    tags = set(raw.get("tags") or [])
    an = raw["apiName"]
    if "Component" in tags or "Item.Equippable.Item.Component" in tags:
        return "Component"
    if "Emblem" in tags or "Item.Equippable.Item.Emblem" in tags or raw.get("associatedTraits"):
        return "Emblem"
    if "Radiant" in tags or "Item.Equippable.Item.Radiant" in tags or "Radiant" in an:
        return "Radiant"
    if "Artifact" in tags or "Item.Equippable.Item.Artifact" in tags or "Artifact" in an:
        return "Artifact"
    if "Consumable" in tags or "Item.Equippable.Consumable" in tags:
        return "Consumable"
    return "Completed"


def _curated_item_mechanics(
    iid: str, raw: dict[str, Any]
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Returns (fidelity, extra_modifiers, triggers, interceptors, unique_flag) for an item."""
    extra_mods: list[dict[str, Any]] = []
    triggers: list[dict[str, Any]] = []
    interceptors: list[dict[str, Any]] = []
    unique = bool(raw.get("unique", False))
    fid = "exact"

    is_rad = "Radiant" in iid
    # Helper to read item curve values
    v = lambda row, d=0.0: _cv_first(raw, row, d)

    # --- Craftable & Radiant pairs ---
    if iid in ("DA_AdaptiveHelm", "DA_AdaptiveHelm_Radiant"):
        # Official ManaMultiplierFromAllSources (15%/30%); role-conditional Armor/MR (+80) vs AD/AP (+10%/35%) in compiler.rs.
        extra_mods.append(_mod("ManaAmpFlat", v("ManaMultiplierFromAllSources", 0.30 if is_rad else 0.15)))
        fid = "exact"
    elif iid in ("DA_ArchangelsStaff", "DA_ArchangelsStaffRadiant"):
        ap_stack = v("APStack", 40.0 if is_rad else 20.0)
        period = v("Period", 5.0)
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": period},
                [
                    _act_buff(
                        "ApFlat",
                        ap_stack,
                        99.0,
                        policy={"policy": "StackCount", "max": 20, "refresh": False},
                        effect_tag="archangels_ap",
                    )
                ],
            )
        )
    elif iid in ("DA_Bloodthirster", "DA_BloodthirsterRadiant"):
        thresh = v("ThresholdMaxHealthRatio", 0.50)
        sh_ratio = v("ShieldMaxHealthRatio", 0.50 if is_rad else 0.25)
        add_vamp = v("AdditionalOmnivamp", 0.30 if is_rad else 0.15)
        triggers.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": thresh},
                [
                    _act_shield(max_hp_ratio=sh_ratio, duration_sec=5.0, effect_tag="bt_shield"),
                    _act_buff("OmnivampFlat", add_vamp, 99.0, effect_tag="bt_vamp"),
                ],
                max_triggers=1,
            )
        )
    elif iid in ("DA_BlueBuff", "DA_BlueBuffRadiant"):
        start_m = v("StartingMana", 20.0 if is_rad else 10.0)
        triggers.append(_trig("OnCombatStart", [_act_mana(start_m, apply_mana_amp=False)], max_triggers=1))
    elif iid in ("DA_BrambleVest", "DA_BrambleVestRadiant"):
        hp_mult = v("MaxHealthMultiplier", 1.12 if is_rad else 1.06) - 1.0
        aa_dr = 1.0 - v("AADamageReduction", 0.90 if is_rad else 0.95)
        dmg = v("MagicDamageWhenHit", 200.0 if is_rad else 100.0)
        cd = v("Cooldown", 2.0)
        extra_mods.append(_mod("MaxHpPct", hp_mult))
        extra_mods.append(_mod("DmgReductionPct", aa_dr * 0.65))
        triggers.append(
            _trig(
                "OnDamageTaken",
                [_act_dmg("Magic", base=dmg, source_tag="Reflect", effect_tag="bramble_thorns")],
                icd_sec=cd,
                source_filter="BasicAttack",
            )
        )
    elif iid in ("DA_Crownguard", "DA_CrownguardRadiant"):
        # Official 20%/30% MaxHP shield (8s) + 25%/50% HealShieldPower; divide base ratio by (1+hsp) to avoid double-amping own shield.
        sh_pct = v("MaxHealthShieldPercent", 30.0 if is_rad else 20.0) / 100.0
        dur = v("ShieldDuration", 8.0)
        hsp = v("HealingShieldingMultiplier", 0.50 if is_rad else 0.25)
        extra_mods.append(_mod("HealShieldPowerFlat", hsp))
        triggers.append(
            _trig(
                "OnCombatStart",
                [_act_shield(max_hp_ratio=round(sh_pct / (1.0 + hsp), 4), duration_sec=dur, effect_tag="crownguard_shield")],
                max_triggers=1,
            )
        )
    elif iid in ("DA_Deathblade", "DA_DeathbladeRadiant"):
        amp = v("ADMultiplier", 1.30 if is_rad else 1.15) - 1.0
        extra_mods.append(_mod("AllSourceAdAmp", amp))
    elif iid in ("DA_DragonsClaw", "DA_DragonsClawRadiant"):
        hp_mult = v("MaxHealthMultiplier", 1.28 if is_rad else 1.06) - 1.0
        heal_pct = v("PercentHealthHeal", 0.05 if is_rad else 0.025)
        extra_mods.append(_mod("MaxHpPct", hp_mult))
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 2.0}, [_act_heal(max_hp_ratio=heal_pct)]))
    elif iid in ("DA_EdgeOfNight", "DA_EdgeOfNightRadiant"):
        thresh = v("HPPercentageToProcAt", 0.40)
        heal_miss = 0.60 if is_rad else 0.09  # 15% of 60% missing HP = 9% max HP; radiant heals all missing (~60%)
        triggers.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": thresh},
                [
                    {"action": "ClearAggroOnSelf"},
                    {
                        "action": "ApplyBuff",
                        "target": "SelfUnit",
                        "effect_tag": "eon_stealth",
                        "policy": {"policy": "RefreshDuration"},
                        "kind": {"kind": "Untargetable", "state": "UntargetableAll"},
                        "duration_sec": 1.0,
                    },
                    _act_heal(max_hp_ratio=heal_miss),
                ],
                max_triggers=1,
            )
        )
    elif iid in ("DA_Evenshroud", "DA_EvenshroudRadiant"):
        sunder = v("SunderPercent", 30.0) / 100.0
        bonus_res = v("ArmorOnBattleStart", 50.0 if is_rad else 15.0)
        dur = v("OnBattleStartEffectDuration", 20.0 if is_rad else 15.0)
        sunder_act_near = _act_buff(
            "ArmorPctShred",
            sunder,
            3.0,
            target="NearestEnemy",
            policy={"policy": "ExclusiveStrongestActive", "group": 1},
            effect_tag="sunder_30",
        )
        sunder_act_other = _act_buff(
            "ArmorPctShred",
            sunder,
            3.0,
            target="EventOther",
            policy={"policy": "ExclusiveStrongestActive", "group": 1},
            effect_tag="sunder_30",
        )
        triggers.append(
            _trig(
                "OnCombatStart",
                [
                    _act_buff("ArmorFlat", bonus_res, dur, effect_tag="evenshroud_ar"),
                    _act_buff("MrFlat", bonus_res, dur, effect_tag="evenshroud_mr"),
                    sunder_act_near,
                ],
                max_triggers=1,
            )
        )
        # 2-hex aura: sunder both NearestEnemy periodically AND every attacker hitting the frontline holder
        triggers.append(_trig("OnDamageTaken", [sunder_act_other], icd_sec=0.5))
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [sunder_act_near]))
    elif iid in ("DA_GargoyleStoneplate", "DA_GargoyleStoneplate_Radiant"):
        per_enemy = v("ArmorPerTargetingEnemy", 20.0 if is_rad else 10.0)
        # Model dynamic aggro via OnDamageTaken stack up to 4 (decays in 2.5s)
        triggers.append(
            _trig(
                "OnDamageTaken",
                [
                    _act_buff(
                        "ArmorFlat",
                        per_enemy,
                        2.5,
                        policy={"policy": "StackCount", "max": 4, "refresh": True},
                        effect_tag="gargoyle_ar",
                    ),
                    _act_buff(
                        "MrFlat",
                        per_enemy,
                        2.5,
                        policy={"policy": "StackCount", "max": 4, "refresh": True},
                        effect_tag="gargoyle_mr",
                    ),
                ],
                icd_sec=0.35,
            )
        )
        fid = "approx"
    elif iid in ("DA_GiantSlayer", "DA_GiantSlayer_Radiant"):
        tank_amp = v("AmpRatioAgainstTanks", 0.30 if is_rad else 0.15)
        extra_mods.append(_mod("DmgAmpPct", tank_amp * 0.45))  # ~45% of damage hits tanks
        fid = "approx"
    elif iid in ("DA_GuinsoosRageblade", "DA_GuinsoosRagebladeRadiant"):
        as_per_sec = v("ASCounter", 16.0 if is_rad else 7.0) / 100.0
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 1.0},
                [
                    _act_buff(
                        "AsPct",
                        as_per_sec,
                        99.0,
                        policy={"policy": "StackCount", "max": 45, "refresh": False},
                        effect_tag="guinsoo_as",
                    )
                ],
            )
        )
    elif iid in ("DA_HandOfJustice", "DA_HandOfJusticeRadiant"):
        ad_b = v("ADBase", 0.35 if is_rad else 0.18)
        ap_b = v("APBase", 0.35 if is_rad else 0.18) * 100.0
        vamp_b = v("OmnivampBase", 0.25 if is_rad else 0.12)
        # Official Set 19: base AD/AP/Vamp; above 50% HP doubles AD/AP, below 50% HP doubles Omnivamp.
        extra_mods.extend([_mod("AdPct", ad_b), _mod("ApFlat", ap_b), _mod("OmnivampFlat", vamp_b)])
        triggers.append(
            _trig(
                "OnCombatStart",
                [
                    _act_buff(
                        "AdPct",
                        ad_b,
                        99.0,
                        policy={"policy": "DynamicAura", "predicate": {"kind": "HpAboveRatio", "ratio": 0.50}},
                        effect_tag="hoj_high_ad",
                    ),
                    _act_buff(
                        "ApFlat",
                        ap_b,
                        99.0,
                        policy={"policy": "DynamicAura", "predicate": {"kind": "HpAboveRatio", "ratio": 0.50}},
                        effect_tag="hoj_high_ap",
                    ),
                    _act_buff(
                        "OmnivampFlat",
                        vamp_b,
                        99.0,
                        policy={"policy": "DynamicAura", "predicate": {"kind": "HpBelowRatio", "ratio": 0.50}},
                        effect_tag="hoj_low_vamp",
                    ),
                ],
                max_triggers=1,
            )
        )
    elif iid in ("DA_HextechGunblade", "DA_HextechGunbladeRadiant"):
        ratio = v("DamageToHealRatio", 0.40 if is_rad else 0.20)
        hb_act = [_act_heal(base=45.0 * (2.0 if is_rad else 1.0), target="LowestHpAlly")]
        triggers.append(_trig("OnDamageDealt", hb_act, icd_sec=0.8, source_filter="BasicAttack"))
        triggers.append(_trig("OnDamageDealt", hb_act, icd_sec=0.8, source_filter="Spell"))
        # Also slight ally-healing sustain proxy
        extra_mods.append(_mod("OmnivampFlat", ratio * 0.25))
        fid = "approx"
    elif iid in ("DA_InfinityEdge", "DA_InfinityEdgeRadiant", "DA_JeweledGauntlet", "DA_JeweledGauntletRadiant"):
        extra_mods.append(_mod("SpellCritSource", 1.0))
    elif iid in ("DA_IonicSpark", "DA_IonicSparkRadiant"):
        shred = v("ShredPercent", 0.30)
        shred_near = _act_buff(
            "MrPctShred",
            shred,
            3.0,
            target="NearestEnemy",
            policy={"policy": "ExclusiveStrongestActive", "group": 2},
            effect_tag="shred_30",
        )
        shred_other = _act_buff(
            "MrPctShred",
            shred,
            3.0,
            target="EventOther",
            policy={"policy": "ExclusiveStrongestActive", "group": 2},
            effect_tag="shred_30",
        )
        triggers.append(_trig("OnCombatStart", [shred_near], max_triggers=1))
        triggers.append(_trig("OnDamageTaken", [shred_other], icd_sec=0.5))
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [shred_near]))
        # Approximate cast zap (~110 magic every 4s on nearby enemy)
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 4.0},
                [_act_dmg("Magic", base=220.0 if is_rad else 110.0, target="NearestEnemy", effect_tag="ionic_zap")],
            )
        )
        fid = "approx"
    elif iid in ("DA_KrakensFury", "DA_KrakensFury_Radiant"):
        ad_step = v("ADCounter", 7.0 if is_rad else 3.5) / 100.0
        max_st = int(v("MaxStacks", 15.0))
        bonus_as = v("Bonus_AS", 0.30 if is_rad else 0.15)
        triggers.append(
            _trig(
                "OnBasicAttackHit",
                [
                    _act_buff(
                        "AdPct",
                        ad_step,
                        99.0,
                        policy={"policy": "StackCount", "max": max_st, "refresh": False},
                        effect_tag="kraken_ad",
                    ),
                    _act_buff(
                        "AsPct",
                        bonus_as / float(max(1, max_st)),
                        99.0,
                        policy={"policy": "StackCount", "max": max_st, "refresh": False},
                        effect_tag="kraken_as",
                    ),
                ],
            )
        )
    elif iid in ("DA_LastWhisper", "DA_LastWhisperRadiant"):
        sunder = v("SunderPercent", 30.0) / 100.0
        dur = 99.0 if is_rad else v("SunderDuration", 3.0)
        lw_act = [
            _act_buff(
                "ArmorPctShred",
                sunder,
                dur,
                target="EventOther",
                policy={"policy": "ExclusiveStrongestActive", "group": 1},
                effect_tag="sunder_30",
            )
        ]
        triggers.append(_trig("OnDamageDealt", lw_act, icd_sec=0.5, source_filter="BasicAttack"))
        triggers.append(_trig("OnDamageDealt", lw_act, icd_sec=0.5, source_filter="Spell"))
    elif iid in ("DA_Morellonomicon", "DA_MorellonomiconRadiant"):
        burn_pct = v("BurnPercent", 2.0 if is_rad else 1.0) / 100.0
        wound = v("WoundPercent", 33.0) / 100.0
        dur = v("BurnAndWoundDuration", 10.0)
        # Filter to BasicAttack & Spell so Burn ticks do NOT infinitely self-refresh Burn/Wound
        mor_act = [_act_burn(burn_pct, dur), _act_wound(wound, dur)]
        triggers.append(_trig("OnDamageDealt", mor_act, icd_sec=0.5, source_filter="BasicAttack"))
        triggers.append(_trig("OnDamageDealt", mor_act, icd_sec=0.5, source_filter="Spell"))
    elif iid in ("DA_NashorsTooth", "DA_NashorsToothRadiant"):
        base_m = v("ManaPerAttack", 4.0 if is_rad else 2.0)
        # Official: attacks grant 2 (4 Radiant) bonus mana, doubled on basic-attack critical strikes.
        triggers.append(_trig("OnBasicAttackHit", [_act_mana(base_m)]))
        triggers.append(_trig("OnCrit", [_act_mana(base_m)], source_filter="BasicAttack"))
    elif iid in ("DA_ProtectorsVow", "DA_ProtectorsVowRadiant"):
        start_m = v("StartingMana", 40.0 if is_rad else 20.0)
        thresh = v("Proc%HealthThreshold", 0.40)
        proc_m = v("ProcGainMana", 30.0 if is_rad else 15.0)
        sh_ratio = v("ProcShield%MaxHealth", 0.50 if is_rad else 0.20)
        triggers.append(_trig("OnCombatStart", [_act_mana(start_m, apply_mana_amp=False)], max_triggers=1))
        triggers.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": thresh},
                [_act_mana(proc_m), _act_shield(max_hp_ratio=sh_ratio, duration_sec=5.0, effect_tag="vow_shield")],
                max_triggers=1,
            )
        )
    elif iid in ("DA_Quicksilver", "DA_QuicksilverRadiant"):
        dur = v("EffectDuration", 45.0 if is_rad else 18.0)
        as_tick = v("StacksToAtkSpd", 1.06 if is_rad else 1.03) - 1.0
        triggers.append(
            _trig("OnCombatStart", [_act_buff("Unstoppable", 1.0, dur, effect_tag="qss_unstop")], max_triggers=1)
        )
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 1.0},
                [
                    _act_buff(
                        "AsPct",
                        as_tick,
                        99.0,
                        policy={"policy": "StackCount", "max": 30, "refresh": False},
                        effect_tag="qss_as",
                    )
                ],
            )
        )
    elif iid in ("DA_RabadonsDeathcap", "DA_RabadonsDeathcap_Radiant"):
        amp = v("APMultiplier", 1.30 if is_rad else 1.15) - 1.0
        extra_mods.append(_mod("AllSourceApAmp", amp))
    elif iid in ("DA_RedBuff", "DA_RedBuffRadiant"):
        burn_pct = v("Burn", 2.0 if is_rad else 1.0) / 100.0
        wound = v("Wound", 33.0) / 100.0
        dur = v("Duration", 5.0)
        # Filter to BasicAttack & Spell so Burn ticks never infinitely re-trigger RedBuff!
        rb_act = [_act_burn(burn_pct, dur), _act_wound(wound, dur)]
        triggers.append(_trig("OnDamageDealt", rb_act, icd_sec=0.5, source_filter="BasicAttack"))
        triggers.append(_trig("OnDamageDealt", rb_act, icd_sec=0.5, source_filter="Spell"))
    elif iid in ("DA_SpearOfShojin", "DA_SpearOfShojinRadiant"):
        m_atk = v("ManaPerAttack", 10.0 if is_rad else 5.0)
        triggers.append(_trig("OnBasicAttackHit", [_act_mana(m_atk)]))
    elif iid in ("DA_SpiritVisage", "DA_SpiritVisage_Radiant"):
        # Regenerate 2% (4% radiant) missing HP/sec -> avg ~55% missing HP = 1.1% / 2.2% max HP/sec
        miss_pct = v("MissingHealthRegen", 4.0 if is_rad else 2.0) / 100.0
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_heal(max_hp_ratio=miss_pct * 0.55)]))
    elif iid in ("DA_SteadfastHeart", "DA_SteadfastHeartRadiant"):
        low_dr = v("LowHealthIncDmgMod", 10.0 if is_rad else 5.0) / 100.0
        high_dr = v("HighHealthIncomingDmgMod", 30.0 if is_rad else 15.0) / 100.0
        thresh = v("MaxHealthThreshold", 0.50)
        extra_mods.append(_mod("DmgReductionPct", low_dr))
        extra_dr = 1.0 - (1.0 - high_dr) / max(0.01, 1.0 - low_dr)
        triggers.append(
            _trig(
                "OnCombatStart",
                [
                    _act_buff(
                        "DmgReductionPct",
                        extra_dr,
                        99.0,
                        policy={"policy": "DynamicAura", "predicate": {"kind": "HpAboveRatio", "ratio": thresh}},
                        effect_tag="steadfast_high_dr",
                    )
                ],
                max_triggers=1,
            )
        )
    elif iid in ("DA_SteraksGage", "DA_SteraksGageRadiant"):
        thresh = v("MaxHealthProcThreshold", 0.60)
        sh_ratio = v("ShieldMaxHealthRatio", 0.80 if is_rad else 0.40)
        dur = v("Duration", 6.0 if is_rad else 4.0)
        # Rapidly decaying shield over 4s/6s -> ~75% effective value over 3s/4.5s
        triggers.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": thresh},
                [_act_shield(max_hp_ratio=sh_ratio * 0.75, duration_sec=dur * 0.75, effect_tag="steraks_shield")],
                max_triggers=1,
            )
        )
    elif iid in ("DA_StrikersFlail", "DA_StrikersFlailRadiant"):
        da_step = v("DABuff", 0.10 if is_rad else 0.05)
        dur = v("BuffDuration", 5.0)
        max_st = int(v("MaxStacks", 4.0))
        # Official: Critical Strikes (attacks or spells) grant +5% (+10% Radiant) DmgAmp for 5s, max 4 stacks.
        triggers.append(
            _trig(
                "OnCrit",
                [
                    _act_buff(
                        "DmgAmpPct",
                        da_step,
                        dur,
                        policy={"policy": "StackCount", "max": max_st, "refresh": True},
                        effect_tag="strikers_da",
                    )
                ],
            )
        )
        fid = "exact"
    elif iid in ("DA_SunfireCape", "DA_SunfireCape_Radiant"):
        hp_mult = v("MaxHealthMultiplier", 1.16 if is_rad else 1.08) - 1.0
        freq = v("BurnWoundFrequency", 2.0)
        burn_pct = v("BurnPercent", 2.0 if is_rad else 1.0) / 100.0
        wound = v("WoundPercent", 33.0) / 100.0
        dur = v("BurnWoundDuration", 10.0)
        extra_mods.append(_mod("MaxHpPct", hp_mult))
        # Apply Wound before Burn so both resolve the same NearestUnburnedEnemyWithin(2) target!
        sun_t: dict[str, Any] = {"NearestUnburnedEnemyWithin": {"radius_hex": 2}}
        sun_acts = [_act_wound(wound, dur, target=sun_t), _act_burn(burn_pct, dur, target=sun_t)]
        triggers.append(_trig("OnCombatStart", sun_acts, max_triggers=1))
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": freq}, sun_acts))
    elif iid in ("DA_ThiefsGloves", "DA_ThiefsGlovesRadiant"):
        # Replays ALREADY log the 2 rolled random items alongside Thief's Gloves (100% of 975 TG units have len(items)==3).
        # Keep ONLY official base TG stats (150 HP, 20% Crit) to avoid double-counting 2 full extra items!
        fid = "exact"
    elif iid in ("DA_TitansResolve", "DA_TitansResolve_Radiant"):
        step = v("ADAPPerStack", 0.04 if is_rad else 0.02)
        max_st = int(v("MaxStacks", 25.0))
        hp_full = v("MaxHPFullStacks", 1.30 if is_rad else 1.15) - 1.0
        hp_step = hp_full / float(max(1, max_st))
        titan_acts = [
            _act_buff(
                "AdPct",
                step,
                99.0,
                policy={"policy": "StackCount", "max": max_st, "refresh": False},
                effect_tag="titans_ad",
            ),
            _act_buff(
                "ApFlat",
                step * 100.0,
                99.0,
                policy={"policy": "StackCount", "max": max_st, "refresh": False},
                effect_tag="titans_ap",
            ),
            _act_buff(
                "MaxHpPct",
                hp_step,
                99.0,
                policy={"policy": "StackCount", "max": max_st, "refresh": False},
                effect_tag="titans_hp",
            ),
        ]
        triggers.append(_trig("OnBasicAttackHit", titan_acts))
        triggers.append(_trig("OnDamageTaken", titan_acts, icd_sec=0.25))
    elif iid in ("DA_VoidStaff", "DA_VoidStaffRadiant"):
        shred = v("ShredPercent", 30.0) / 100.0
        dur = 99.0 if is_rad else v("ShredDuration", 5.0)
        # Filter to BasicAttack & Spell so Burn ticks never infinitely re-trigger Void Staff Shred!
        vs_act = [
            _act_buff(
                "MrPctShred",
                shred,
                dur,
                target="EventOther",
                policy={"policy": "ExclusiveStrongestActive", "group": 2},
                effect_tag="shred_30",
            )
        ]
        triggers.append(_trig("OnDamageDealt", vs_act, icd_sec=0.5, source_filter="BasicAttack"))
        triggers.append(_trig("OnDamageDealt", vs_act, icd_sec=0.5, source_filter="Spell"))
    elif iid in ("DA_WarmogsArmor", "DA_WarmogsArmorRadiant"):
        hp_mult = v("HealthMaxMultiplier", 1.36 if is_rad else 1.18) - 1.0
        extra_mods.append(_mod("MaxHpPct", hp_mult))
    # --- Artifacts ---
    elif iid == "DA_Artifact_DeathsDefiance":
        unique = True
        interceptors.append({"kind": "DeathsDefiance", "ratio": v("DamageToDefer", 0.50), "bleed_duration_sec": v("DamageOverTimeDuration", 4.0)})
    elif iid == "DA_Artifact_GoldCollector":
        unique = True
        extra_mods.append(_mod("ExecuteThreshold", v("ExecuteThreshold", 0.12)))
    elif iid == "DA_Artifact_GamblersBlade":
        unique = True
        extra_mods.append(_mod("AsPct", 0.25))  # ~25 gold avg bank
        fid = "approx"
    elif iid == "DA_Artifact_MogulsMail":
        unique = True
        triggers.append(
            _trig(
                "OnDamageTaken",
                [
                    _act_buff("ArmorFlat", 1.0, 99.0, policy={"policy": "StackCount", "max": 35, "refresh": False}, effect_tag="mogul_ar"),
                    _act_buff("MrFlat", 1.0, 99.0, policy={"policy": "StackCount", "max": 35, "refresh": False}, effect_tag="mogul_mr"),
                    _act_buff("MaxHpFlat", 3.0, 99.0, policy={"policy": "StackCount", "max": 35, "refresh": False}, effect_tag="mogul_hp"),
                ],
                icd_sec=0.15,
            )
        )
    elif iid == "DA_Artifact_SilvermereDawn":
        extra_mods.extend([_mod("Unstoppable", 1.0), _mod("FixedAsOverride", v("AttackSpeedCap", 0.5))])
        triggers.append(_trig("OnBasicAttackHit", [_act_cc(v("StunDuration", 0.8), effect_tag="silvermere_stun")]))
    elif iid == "DA_Artifact_ZhonyasParadox":
        unique = True
        triggers.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": v("HealthRatioThreshold", 0.40)},
                [
                    {"action": "ClearAggroOnSelf"},
                    {
                        "action": "ApplyBuff",
                        "target": "SelfUnit",
                        "effect_tag": "zhonya_stasis",
                        "policy": {"policy": "RefreshDuration"},
                        "kind": {"kind": "Untargetable", "state": "UntargetableAll"},
                        "duration_sec": v("InvulnerableDuration", 3.0),
                    },
                    _act_buff("DmgReductionPct", 0.99, v("InvulnerableDuration", 3.0), effect_tag="zhonya_invuln"),
                ],
                max_triggers=1,
            )
        )
    elif iid == "DA_Artifact_Manazane":
        triggers.append(_trig("OnSpellCast", [_act_mana(v("CastManaGain", 110.0))], max_triggers=1))
    elif iid == "DA_Artifact_LichBane":
        triggers.append(
            _trig("OnSpellCast", [_act_dmg("Magic", base=300.0, target="CurrentTarget", effect_tag="lich_bane")])
        )
        fid = "approx"
    elif iid == "DA_Artifact_StatikkShiv":
        triggers.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", base=15.0, ap_ratio=35.0, effect_tag="shiv_proc")],
                icd_sec=1.5,
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_TitanicHydra":
        triggers.append(
            _trig("OnBasicAttackHit", [_act_dmg("Physical", ad_ratio=0.06, max_hp_ratio=0.02, effect_tag="hydra")])
        )
    elif iid == "DA_Artifact_WitsEnd":
        extra_mods.append(_mod("OmnivampFlat", 0.18))
        triggers.append(_trig("OnBasicAttackHit", [_act_dmg("Magic", base=75.0, effect_tag="wits_end")]))
        fid = "approx"
    elif iid == "DA_Item_Artifact_TalismanOfAscension":
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": v("DelayBeforeBuff", 22.0)},
                [
                    _act_buff("MaxHpPct", v("HealthMultiplierBuff", 1.0), 99.0, effect_tag="talisman_hp"),
                    _act_buff("DmgAmpPct", v("DamageAmpBuff", 1.2), 99.0, effect_tag="talisman_da"),
                ],
                max_triggers=1,
            )
        )
    elif iid == "DA_Artifact_Hullcrusher":
        extra_mods.extend([_mod("MaxHpFlat", 350.0), _mod("AdPct", 0.10), _mod("ApFlat", 10.0)])
        fid = "approx"
    elif iid == "DA_Artifact_SnipersFocus":
        extra_mods.append(_mod("DmgAmpPct", 0.28))
        fid = "approx"
    elif iid == "DA_Artifact_LightshieldCrest":
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": v("ShieldFrequency", 3.0)},
                [_act_shield(base=160.0, duration_sec=v("AllyShieldDuration", 5.0), target="LowestHpAlly", effect_tag="lightshield")],
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_NavoriFlickerblade":
        triggers.append(
            _trig(
                "OnBasicAttackHit",
                [
                    _act_buff("AsPct", 0.04, 99.0, policy={"policy": "StackCount", "max": 40, "refresh": False}, effect_tag="flicker_as"),
                    _act_buff("AdPct", 0.007, 99.0, policy={"policy": "StackCount", "max": 40, "refresh": False}, effect_tag="flicker_ad"),
                    _act_buff("ApFlat", 0.7, 99.0, policy={"policy": "StackCount", "max": 40, "refresh": False}, effect_tag="flicker_ap"),
                ],
            )
        )
    elif iid == "DA_Artifact_SeekersArmguard":
        triggers.append(
            _trig(
                "OnKill",
                [
                    _act_buff("ArmorFlat", 20.0, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="seekers_ar"),
                    _act_buff("MrFlat", 20.0, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="seekers_mr"),
                    _act_buff("ApFlat", 20.0, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="seekers_ap"),
                ],
            )
        )
    elif iid == "DA_Artifact_BlightingJewel":
        triggers.append(
            _trig(
                "OnDamageDealt",
                [_act_buff("MrFlatShred", 3.0, 99.0, target="EventOther", policy={"policy": "StackCount", "max": 20, "refresh": False}, effect_tag="blight_mr")],
                icd_sec=0.5,
                damage_type_filter="Magic",
            )
        )
    elif iid == "DA_Artifact_AegisOfDawn":
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 2.5},
                [
                    _act_buff("ArmorFlat", 3.0, 99.0, policy={"policy": "StackCount", "max": 15, "refresh": False}, effect_tag="aegis_dawn_ar"),
                    _act_heal(base=75.0),
                ],
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_AegisOfDusk":
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 2.5},
                [
                    _act_buff("MrFlat", 3.0, 99.0, policy={"policy": "StackCount", "max": 15, "refresh": False}, effect_tag="aegis_dusk_mr"),
                    _act_dmg("Magic", base=65.0, target="NearestEnemy", effect_tag="aegis_dusk_dmg"),
                ],
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_HellfireHatchet":
        triggers.append(_trig("OnBasicAttackHit", [_act_dmg("Physical", max_hp_ratio=0.03, effect_tag="hellfire")]))
        triggers.append(
            _trig(
                "OnCombatStart",
                [_act_buff("AsPct", 0.45, 99.0, policy={"policy": "DynamicAura", "predicate": {"kind": "HpBelowRatio", "ratio": 0.60}}, effect_tag="hellfire_as")],
                max_triggers=1,
            )
        )
    elif iid == "DA_Artifact_HorizonFocus":
        triggers.append(
            _trig("OnSpellCast", [_act_dmg("Magic", base=120.0, target="CurrentTarget", effect_tag="horizon")], icd_sec=3.0)
        )
        fid = "approx"
    elif iid == "DA_Artifact_LudensTempest":
        triggers.append(_trig("OnKill", [_act_dmg("Magic", base=180.0, target="NearestEnemy", effect_tag="ludens")]))
        fid = "approx"
    elif iid == "DA_Artifact_TheIndomitable":
        extra_mods.extend([_mod("MaxHpPct", 0.15), _mod("Unstoppable", 1.0)])
    elif iid == "DA_Artifact_VoidGauntlet":
        unique = True
        extra_mods.append(_mod("MaxHpPct", 0.08))
        fid = "approx"
    elif iid == "DA_Artifact_CappaJuice":
        triggers.append(
            _trig(
                "OnKill",
                [
                    _act_buff("AdPct", 0.05, 99.0, policy={"policy": "StackCount", "max": 10, "refresh": False}, effect_tag="cappa_ad"),
                    _act_buff("ApFlat", 5.0, 99.0, policy={"policy": "StackCount", "max": 10, "refresh": False}, effect_tag="cappa_ap"),
                ],
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_Dawncore":
        extra_mods.append(_mod("ManaAmpFlat", 0.20))
        fid = "approx"
    elif iid == "DA_Artifact_EternalPact":
        triggers.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 6.0},
                [_act_shield(ap_ratio=200.0, duration_sec=4.0, target="LowestHpAlly", effect_tag="eternal_pact")],
            )
        )
        fid = "approx"
    elif iid == "DA_Artifact_ForbiddenIdol":
        extra_mods.append(_mod("HealShieldPowerFlat", 0.25))
        fid = "approx"
    # --- Support items ---
    elif iid == "DA_ChaliceOfPower":
        extra_mods.append(_mod("ApFlat", 25.0))
        triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_mana(1.0)]))
        fid = "approx"
    elif iid == "DA_RanduinsOmen":
        extra_mods.extend([_mod("ArmorFlat", 33.0), _mod("MrFlat", 33.0)])
        fid = "approx"
    elif iid == "DA_ZekesHerald":
        # Grants +33% AS to holder AND allies within 2 hexes in same row -> aura-adjusted holder boost
        extra_mods.append(_mod("AsPct", 0.48))
        fid = "approx"
    # --- Special Emblems ---
    elif iid == "DA_Arcanist19_Emblem":
        triggers.append(_trig("OnKill", [_act_mana(10.0)]))
    elif iid == "DA_Bodyguard19_Emblem":
        extra_mods.extend([_mod("ArmorToApRatio", 0.20), _mod("MrToApRatio", 0.20)])
    elif iid == "DA_Frontman19_Emblem":
        triggers.append(
            _trig({"event": "OnPeriodic", "interval_sec": 5.0}, [_act_dmg("Magic", max_hp_ratio=0.12, target="CurrentTarget", effect_tag="frontman_emb")])
        )
    elif iid == "DA_Juggernaut19_Emblem":
        extra_mods.extend([_mod("Unstoppable", 1.0), _mod("DmgAmpPct", 0.10)])
    elif iid == "DA_Mosher19_Emblem":
        extra_mods.append(_mod("DmgAmpPct", 0.15))
    elif iid == "DA_Renegade19_Emblem":
        extra_mods.append(_mod("CritMultFlat", 0.20))
    elif iid == "DA_Swiftstriker19_Emblem":
        # Stage-scaled bonus true damage on attack (25/35/48/65 across S2/S3/S4/S5+) compiled in compiler.rs.
        fid = "exact"
    elif iid == "DA_Prodigy19_Emblem":
        triggers.append(_trig("OnSpellCast", [_act_buff("MaxHpPct", 0.05, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="prodigy_emb_hp")]))
    elif iid == "TFT19_MundoUnique_Contract":
        extra_mods.append(_mod("DmgAmpPct", 0.05))
    elif iid == "DA_Bard19_UniqueItem":
        # Bard's Horn of the Traveler: replaces combat spell with non-combat XP meep summon (+130 mana; real avg dmg 465 vs 2215)
        extra_mods.append(_mod("ManaAmpFlat", -0.95))
        fid = "approx"

    return fid, extra_mods, triggers, interceptors, unique


def build_s19_items(lookup: dict[str, Any], valid_traits: set[str]) -> list[dict[str, Any]]:
    """Builds all Set 19 items (159 items + 24 armory items, normalizing Prodigy Emblem ID)."""
    all_raw = list(lookup.get("items", [])) + list(lookup.get("armory_items", []))
    # Normalize placeholder TFT_Emblem_CHANGEME -> DA_Prodigy19_Emblem
    comp_ids = {
        raw["apiName"]
        for raw in all_raw
        if _item_category(raw) == "Component"
    }

    items_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in all_raw:
        iid = raw["apiName"]
        if iid == "TFT_Emblem_CHANGEME":
            iid = "DA_Prodigy19_Emblem"
        if iid in seen:
            continue
        seen.add(iid)

        cat = _item_category(raw)
        mods, mana_per_sec = _parse_statline(raw)
        fid, extra_mods, triggers, interceptors, unique = _curated_item_mechanics(iid, raw)
        mods = mods + extra_mods

        # Merge mana_per_sec into an existing 1.0s periodic trigger if present, else add one
        if mana_per_sec > 0.0:
            merged = False
            for t in triggers:
                ev = t.get("event") or {}
                if ev.get("event") == "OnPeriodic" and abs(float(ev.get("interval_sec", 0.0)) - 1.0) < 1e-6:
                    t["actions"].append(_act_mana(mana_per_sec))
                    merged = True
                    break
            if not merged:
                triggers.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_mana(mana_per_sec)]))

        # Recipe (only valid if 2 components in comp_ids and category != Component)
        raw_comp = raw.get("composition") or []
        recipe: list[str] | None = None
        if cat != "Component" and len(raw_comp) == 2 and all(c in comp_ids for c in raw_comp):
            recipe = [raw_comp[0], raw_comp[1]]

        # Trait grant
        assoc = raw.get("associatedTraits") or []
        grants_trait = assoc[0] if (assoc and assoc[0] in valid_traits) else None

        items_out.append(
            {
                "id": iid,
                "name": raw.get("name") or iid,
                "category": cat,
                "fidelity": fid,
                "unique": unique,
                "recipe": recipe,
                "grants_trait": grants_trait,
                "modifiers": mods,
                "triggers": triggers,
                "interceptors": interceptors,
            }
        )

    # Also emit legacy/live raw replay item aliases directly so un-aliased matchups compile cleanly
    by_id = {x["id"]: x for x in items_out}
    for alias_id, target_id in (
        ("TFT_Emblem_CHANGEME", "DA_Prodigy19_Emblem"),
        ("DA_18_EmblemJuggernaut", "DA_Juggernaut19_Emblem"),
    ):
        if alias_id not in by_id and target_id in by_id:
            clone = dict(by_id[target_id])
            clone["id"] = alias_id
            clone["recipe"] = None
            items_out.append(clone)

    return items_out


# ---------------------------------------------------------------------------
# 3. ALL 372 OFFICIAL SET 19 AUGMENTS
# ---------------------------------------------------------------------------


def build_s19_augments(lookup: dict[str, Any]) -> list[dict[str, Any]]:
    """Builds all 372 official Set 19 augments with tier, kind, and key combat effects."""
    # High-impact combat augments with exact stat/trigger effects
    curated_combat: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {
        "DA_JeweledLotus_I": ([_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.20)], []),
        "DA_JeweledLotus_II": ([_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.40)], []),
        "DA_TonsOfStatsII": (
            [
                _mod("MaxHpFlat", 66.0),
                _mod("AdPct", 0.06),
                _mod("ApFlat", 6.0),
                _mod("AsPct", 0.06),
                _mod("ArmorFlat", 6.0),
                _mod("MrFlat", 6.0),
            ],
            [],
        ),
        "DA_GiantAndMighty": ([_mod("MaxHpFlat", 300.0), _mod("MaxHpPct", 0.05)], []),
        "DA_Ascension": (
            [],
            [
                _trig(
                    {"event": "OnPeriodic", "interval_sec": 15.0},
                    [_act_buff("DmgAmpPct", 0.60, 99.0, effect_tag="ascension_da")],
                    max_triggers=1,
                )
            ],
        ),
        "DA_PartialAscension": (
            [],
            [
                _trig(
                    {"event": "OnPeriodic", "interval_sec": 15.0},
                    [_act_buff("DmgAmpPct", 0.45, 99.0, effect_tag="ascension_da")],
                    max_triggers=1,
                )
            ],
        ),
        "DA_SpiritOfRedemption": (
            [],
            [_trig({"event": "OnPeriodic", "interval_sec": 2.5}, [_act_heal(max_hp_ratio=0.05)])],
        ),
        "DA_PromisedProtection": (
            [],
            [
                _trig(
                    "OnCombatStart",
                    [_act_shield(max_hp_ratio=0.14, duration_sec=6.0, effect_tag="promised_prot")],
                    max_triggers=1,
                )
            ],
        ),
    }

    augs_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in lookup.get("augments", []):
        aid = raw["apiName"]
        if aid in seen:
            continue
        seen.add(aid)
        rarity = str(raw.get("rarity") or "Gold")
        tier = rarity if rarity in ("Silver", "Gold", "Prismatic") else "Gold"
        tags = set(raw.get("tags") or [])
        if "Augment.Category.Economic" in tags or "Augment.Category.GrantsItems" in tags:
            kind = "Economy"
        elif "Augment.Category.Trait" in tags or "Emblem" in aid or "Circlet" in aid or "Crest" in aid or "Crown" in aid:
            kind = "Trait"
        elif "HeroAugment" in aid:
            kind = "RuleBreaker"
        else:
            kind = "Combat"

        mods, triggers = curated_combat.get(aid, ([], []))
        fid = "exact" if aid in curated_combat else ("exact" if kind == "Economy" else "approx")
        augs_out.append(
            {
                "id": aid,
                "name": raw.get("name") or aid,
                "tier": tier,
                "kind": kind,
                "fidelity": fid,
                "target_scope": "AllAllies",
                "modifiers": mods,
                "triggers": triggers,
                "macro_hooks": [],
            }
        )

    # 18 post-PBE live Set 19 augments observed in 51,329 real matches
    live_extra_augs: list[tuple[str, str, str, str, list[dict[str, Any]]]] = [
        ("DA_BundleOShroomsGold", "Bundle o' Shrooms+", "Gold", "Economy", []),
        ("DA_BundleOShroomsSilver", "Bundle o' Shrooms", "Silver", "Economy", []),
        ("DA_KeepingTempo", "Keeping Tempo", "Gold", "Combat", [_mod("AsPct", 0.12)]),
        ("DA_BlindBox", "Blind Box", "Silver", "Economy", []),
        ("DA_BlindBoxPlus", "Blind Box+", "Silver", "Economy", []),
        ("DA_BlindBoxPlusPlus", "Blind Box++", "Silver", "Economy", []),
        ("DA_BlindBoxII", "Blind Box II", "Gold", "Economy", []),
        ("DA_BlindBoxIIPlus", "Blind Box II+", "Gold", "Economy", []),
        ("DA_KnowledgeDownloadI", "Knowledge Download", "Silver", "Economy", []),
        ("DA_KnowledgeDownloadII", "Knowledge Download II", "Gold", "Economy", []),
        ("DA_GainGoldPlus", "Gain Gold+", "Silver", "Economy", []),
        ("DA_FeelingLuckyPlus", "Feeling Lucky+", "Gold", "Economy", []),
        ("DA_CritQuintessencePlus", "Crit Quintessence+", "Gold", "Combat", [_mod("CritRateFlat", 0.15)]),
        ("DA_StrangeDuet", "Strange Duet", "Gold", "Combat", [_mod("MaxHpFlat", 120.0)]),
        ("DA_StrangeDuetII", "Strange Duet II", "Prismatic", "Combat", [_mod("MaxHpFlat", 220.0)]),
        ("DA_ExperiencedShopper", "Experienced Shopper", "Silver", "Economy", []),
        ("DA_Diversification", "Diversification", "Gold", "Trait", []),
        ("T_AugmentIcon_Diversification", "Diversification (Icon Alias)", "Gold", "Trait", []),
    ]
    for aid, name, tier, kind, mods in live_extra_augs:
        if aid not in seen:
            seen.add(aid)
            augs_out.append(
                {
                    "id": aid,
                    "name": name,
                    "tier": tier,
                    "kind": kind,
                    "fidelity": "approx",
                    "target_scope": "AllAllies",
                    "modifiers": mods,
                    "triggers": [],
                    "macro_hooks": [],
                }
            )
    return augs_out
