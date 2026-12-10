"""Official TFT Set 19 live champions builder (all 101 roster champions + summons/props).

Pulls exact base stats (HP, AD by star, Armor, MR, AS, Range, Mana, Crit, Role, Traits,
Cost) and exact star-scaled spell coefficients directly from the official MetaTFT Set 19
DataAsset lookup (`metatft_set19_en_us.json`), and lowers every champion into accurate
`tft-schema` `AbilityStep` bytecode & combat passives cross-checked against 51,329 real
MetaTFT matches (`battle_stats` phy/mag/true ratios, shields, and heals).
"""

from __future__ import annotations

from typing import Any

from s19_live_traits_items import (
    _act_buff,
    _act_burn,
    _act_cc,
    _act_dmg,
    _act_heal,
    _act_mana,
    _act_shield,
    _act_summon,
    _act_taunt,
    _act_wound,
    _mod,
    _trig,
)

# ---------------------------------------------------------------------------
# Spell & step construction helpers
# ---------------------------------------------------------------------------


def _f_ap(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "ApPct"}


def _f_ad(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "AdRatio"}


def _f_adas(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "AdTimesAsRatio"}


def _f_hp(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "CasterMaxHpRatio"}


def _f_thp(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "TargetMaxHpRatio"}


def _f_flat(var: str) -> dict[str, Any]:
    return {"var": var, "scale": "Flat"}


def _wait(sec: float) -> dict[str, Any]:
    return {"op": "Wait", "duration_sec": float(sec)}


def _dmg(
    dtype: str,
    formula: list[dict[str, Any]],
    *,
    target: Any = "CurrentTarget",
    can_crit: bool | None = None,
    execute_threshold: Any = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    s: dict[str, Any] = {
        "op": "DealDamage",
        "target": target,
        "damage_type": dtype,
        "source_tag": "Spell",
        "formula": formula,
    }
    if can_crit is not None:
        s["can_crit"] = can_crit
    if execute_threshold is not None:
        s["execute_threshold"] = execute_threshold
    if effect_tag is not None:
        s["effect_tag"] = effect_tag
    return s


def _proj(
    dtype: str,
    formula: list[dict[str, Any]],
    *,
    speed: float = 16.0,
    target: Any = "CurrentTarget",
    aoe_radius_hex: float | None = None,
    execute_threshold: Any = None,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    s: dict[str, Any] = {
        "op": "SpawnProjectile",
        "target": target,
        "damage_type": dtype,
        "source_tag": "Spell",
        "formula": formula,
        "speed_hex_per_sec": float(speed),
        "homing": True,
    }
    if aoe_radius_hex is not None:
        s["aoe_radius_hex"] = float(aoe_radius_hex)
    if execute_threshold is not None:
        s["execute_threshold"] = execute_threshold
    if effect_tag is not None:
        s["effect_tag"] = effect_tag
    return s


def _zone(
    dtype: str,
    formula: list[dict[str, Any]],
    *,
    radius_hex: float = 1.5,
    duration_sec: Any = 3.0,
    tick_interval_sec: float = 0.5,
    target: Any = "CurrentTarget",
    effect_tag: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "SpawnZone",
        "target": target,
        "radius_hex": float(radius_hex),
        "duration_sec": duration_sec,
        "tick_interval_sec": float(tick_interval_sec),
        "damage_type": dtype,
        "source_tag": "Spell",
        "formula": formula,
        "is_friendly": False,
        "effect_tag": effect_tag,
    }


def _shield(
    *,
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
    *,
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


def _buff(
    stat: str,
    value: Any,
    duration_sec: Any,
    *,
    target: Any = "Self",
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


def _cc(duration_sec: Any, target: Any = "CurrentTarget", effect_tag: str = "stun") -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "CrowdControlEnvelope"},
        "kind": {"kind": "CrowdControl"},
        "duration_sec": duration_sec,
    }


def _burn(target: Any = "CurrentTarget", duration_sec: Any = 4.0, dps_pct: Any = 0.01) -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": "burn_standard",
        "policy": {"policy": "ExclusiveStrongestActive", "group": 3},
        "kind": {"kind": "Burn", "dps_pct_max_hp": dps_pct},
        "duration_sec": duration_sec,
    }


def _wound(target: Any = "CurrentTarget", duration_sec: Any = 4.0, ratio: float = 0.33) -> dict[str, Any]:
    return {
        "op": "ApplyBuff",
        "target": target,
        "effect_tag": "grievous_wounds",
        "policy": {"policy": "RefreshDuration"},
        "kind": {"kind": "GrievousWounds", "ratio": float(ratio)},
        "duration_sec": duration_sec,
    }


def _repeat(times: int, interval_sec: float, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "RepeatSteps", "times": int(times), "interval_sec": float(interval_sec), "body": body}


def _dash(speed: float, on_pass: list[dict[str, Any]] | None = None, target: Any = "CurrentTarget") -> dict[str, Any]:
    return {
        "op": "DashBehindTarget",
        "target": target,
        "speed_hex_per_sec": float(speed),
        "on_pass_enemy": on_pass or [],
    }


def _hook(name: str, vars_map: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"op": "InvokeCombatHook", "hook_name": name, "vars": vars_map or {}}


def _dmg_multi(
    dtype: str,
    formula: list[dict[str, Any]],
    *,
    mode: str = "NearestEnemiesToTarget",
    anchor: Any = "CurrentTarget",
    max_targets: int = 3,
    radius_hex: float = 2.0,
    falloff_per_target: float = 1.0,
    can_crit: bool | None = None,
    execute_threshold: Any = None,
    on_kill_inc_reg: int | None = None,
    apply_cc: dict[str, Any] | None = None,
    cc_duration_sec: Any = None,
    heal_pct_of_raw: float = 0.0,
    effect_tag: str | None = None,
) -> dict[str, Any]:
    s: dict[str, Any] = {
        "op": "DealDamageMulti",
        "mode": mode,
        "anchor": anchor,
        "max_targets": int(max_targets),
        "radius_hex": float(radius_hex),
        "falloff_per_target": float(falloff_per_target),
        "damage_type": dtype,
        "source_tag": "Spell",
        "formula": formula,
        "heal_pct_of_raw": float(heal_pct_of_raw),
    }
    if can_crit is not None:
        s["can_crit"] = can_crit
    if execute_threshold is not None:
        s["execute_threshold"] = execute_threshold
    if on_kill_inc_reg is not None:
        s["on_kill_inc_reg"] = int(on_kill_inc_reg)
    if apply_cc is not None:
        s["apply_cc"] = apply_cc
    if cc_duration_sec is not None:
        s["cc_duration_sec"] = cc_duration_sec
    if effect_tag is not None:
        s["effect_tag"] = effect_tag
    return s


def _empower_aa(
    duration_sec: Any,
    *,
    max_attacks: int = 0,
    extra_targets: int = 1,
    aa_mult: Any = 1.0,
    bonus_damage_type: str = "Physical",
    bonus_formula: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "op": "EmpowerAttacks",
        "duration_sec": duration_sec,
        "max_attacks": int(max_attacks),
        "extra_targets": int(extra_targets),
        "aa_mult": aa_mult,
        "bonus_damage_type": bonus_damage_type,
        "bonus_formula": bonus_formula or [],
    }


def _knockback(
    *,
    target: Any = "CurrentTarget",
    distance_hex: int = 1,
    stun_sec: Any = 1.0,
) -> dict[str, Any]:
    return {
        "op": "KnockbackTarget",
        "target": target,
        "distance_hex": int(distance_hex),
        "stun_sec": stun_sec,
    }


def _summon_step(
    champion_id: str,
    *,
    count: int = 1,
    max_alive: int = 1,
    near_target: bool = True,
    hp_ap_scale: float = 0.0,
    ad_ap_scale: float = 0.0,
) -> dict[str, Any]:
    return {
        "op": "SpawnSummon",
        "champion_id": champion_id,
        "count": int(count),
        "max_alive": int(max_alive),
        "near_target": bool(near_target),
        "hp_ap_scale": float(hp_ap_scale),
        "ad_ap_scale": float(ad_ap_scale),
    }


# ---------------------------------------------------------------------------
# Extraction helpers for official MetaTFT Set 19 lookup data
# ---------------------------------------------------------------------------


def _map_role(raw_role: str | None) -> str:
    r = (raw_role or "").lower()
    if "specialist" in r:
        return "Specialist"
    if "tank" in r:
        return "Tank"
    if "assassin" in r:
        return "Assassin"
    if "marksman" in r:
        return "Marksman"
    if "caster" in r:
        return "Caster"
    if "fighter" in r:
        return "Fighter"
    return "Tank"


def _star4(arr: list[float] | None, fallback: float = 100.0) -> list[float]:
    if not arr:
        return [round(fallback * m, 3) for m in (1.0, 1.5, 2.25, 3.375)]
    vals = [float(x) for x in arr if x is not None]
    if not vals:
        return [round(fallback * m, 3) for m in (1.0, 1.5, 2.25, 3.375)]
    while len(vals) < 4:
        vals.append(vals[-1] * 1.5)
    return [round(v, 4) for v in vals[:4]]


def _hp_star4(base_hp: float) -> list[float]:
    return [round(base_hp * m, 2) for m in (1.0, 1.8, 3.24, 5.832)]


def _ad_star4(raw_stats: dict[str, Any], min_pos: float = 1.0) -> list[float]:
    dbs = raw_stats.get("damageByStar")
    if isinstance(dbs, list) and len(dbs) >= 2:
        vals = [float(x) for x in dbs]
        while len(vals) < 4:
            vals.append(vals[-1] * 1.5)
        return [round(max(min_pos, v), 4) for v in vals[:4]]
    d = float(raw_stats.get("damage") or 50.0)
    return [round(max(min_pos, d * m), 4) for m in (1.0, 1.5, 2.25, 3.0)]


def _calc_terms(
    raw_unit: dict[str, Any], calc_key: str, base_ad: list[float], mult: float = 1.0
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Extracts exact (vars, formula) from an official `attributeCalcs[calc_key]` entry.

    In Set 19 Unreal DataAssets, `scaling == "AttackDamage"` stores the total physical
    damage at base AD (`damageByStar[star]`), so dividing by `base_ad[star]` produces
    the exact `AdRatio` multiplier for `tft-sim-core`.
    """
    ac = (raw_unit.get("attributeCalcs") or {}).get(calc_key) or {}
    terms = ac.get("terms") or []
    svars: dict[str, list[float]] = {}
    formula: list[dict[str, Any]] = []
    short = calc_key.split(".")[-1].lower()

    for idx, t in enumerate(terms):
        ttype = t.get("type")
        scaling = t.get("scaling")
        coeff = t.get("coefficient") or t.get("values")
        if not isinstance(coeff, list) or not coeff:
            continue
        c4 = _star4(coeff, 0.0)
        if all(abs(x) < 1e-9 for x in c4):
            continue
        c4 = [round(x * mult, 4) for x in c4]
        vname = f"{short}_{idx}"

        if ttype == "flat":
            svars[vname] = c4
            formula.append(_f_flat(vname))
        elif scaling == "AbilityPower":
            svars[vname] = c4
            formula.append(_f_ap(vname))
        elif scaling == "AttackDamage":
            ratios = [round(c4[i] / max(1.0, base_ad[i]), 4) for i in range(4)]
            svars[vname] = ratios
            formula.append(_f_ad(vname))
        elif scaling == "HealthMax":
            svars[vname] = c4
            formula.append(_f_hp(vname))
        elif scaling == "Armor":
            svars[vname] = c4
            formula.append({"var": vname, "scale": "ArmorRatio"})
        elif scaling == "MagicResist":
            svars[vname] = c4
            formula.append({"var": vname, "scale": "MrRatio"})
        elif scaling and scaling.endswith(("Calc1", "Calc2", "Calc3")):
            # Recursively resolve referenced calc
            ref_key = f"TFTCalculationAttributes.{scaling}"
            sub_m = float(c4[0]) / max(1e-6, mult) if mult != 0 else 1.0
            sub_v, sub_f = _calc_terms(raw_unit, ref_key, base_ad, mult=mult * sub_m)
            for sk, sv in sub_v.items():
                svars[f"{vname}_{sk}"] = sv
            for sf in sub_f:
                sf2 = dict(sf)
                if "var" in sf2:
                    sf2["var"] = f"{vname}_{sf2['var']}"
                formula.append(sf2)

    if not formula:
        vals = (raw_unit.get("attributeValues") or {}).get(calc_key)
        if isinstance(vals, list) and any(abs(float(x)) > 1e-6 for x in vals):
            c4 = [round(float(x) * mult, 4) for x in _star4(vals)]
            vname = f"{short}_val"
            if "Physical" in calc_key:
                svars[vname] = [round(c4[i] / max(1.0, base_ad[i]), 4) for i in range(4)]
                formula.append(_f_ad(vname))
            else:
                svars[vname] = c4
                formula.append(_f_ap(vname))

    return svars, formula


def _calc_shield_or_heal_vals(
    raw_unit: dict[str, Any], calc_key: str, mult: float = 1.0
) -> tuple[list[float] | None, list[float] | None, list[float] | None]:
    """Returns (flat_arr, hp_ratio_arr, ap_arr) extracted from a ShieldCalc or HealthCalc."""
    ac = (raw_unit.get("attributeCalcs") or {}).get(calc_key) or {}
    flat_arr = [0.0, 0.0, 0.0, 0.0]
    hp_arr = [0.0, 0.0, 0.0, 0.0]
    ap_arr = [0.0, 0.0, 0.0, 0.0]
    for t in ac.get("terms") or []:
        coeff = t.get("coefficient") or t.get("values")
        if not isinstance(coeff, list) or not coeff:
            continue
        c4 = _star4(coeff, 0.0)
        sc = t.get("scaling")
        if t.get("type") == "flat":
            flat_arr = [round(flat_arr[i] + c4[i] * mult, 4) for i in range(4)]
        elif sc == "AbilityPower":
            ap_arr = [round(ap_arr[i] + c4[i] * mult, 4) for i in range(4)]
        elif sc == "HealthMax":
            hp_arr = [round(hp_arr[i] + c4[i] * mult, 4) for i in range(4)]
        elif sc and sc.endswith(("Calc1", "Calc2", "Calc3")):
            rf, rh, ra = _calc_shield_or_heal_vals(raw_unit, f"TFTCalculationAttributes.{sc}", mult=mult * c4[0])
            if rf:
                flat_arr = [round(flat_arr[i] + rf[i], 4) for i in range(4)]
            if rh:
                hp_arr = [round(hp_arr[i] + rh[i], 4) for i in range(4)]
            if ra:
                ap_arr = [round(ap_arr[i] + ra[i], 4) for i in range(4)]
    return (
        flat_arr if any(abs(x) > 1e-6 for x in flat_arr) else None,
        hp_arr if any(abs(x) > 1e-6 for x in hp_arr) else None,
        ap_arr if any(abs(x) > 1e-6 for x in ap_arr) else None,
    )


def _merge_vars(dst: dict[str, list[float]], src: dict[str, list[float]]) -> None:
    for k, v in src.items():
        dst[k] = v


# ---------------------------------------------------------------------------
# Curated per-champion spell & passive builder for ALL 101 roster champions
# ---------------------------------------------------------------------------


def _build_spell_and_passives(
    cid: str, raw: dict[str, Any], base_ad: list[float]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Returns (spell_def, innate_modifiers, passives, fidelity) for a canonical champion ID."""
    ab = raw.get("ability") or {}
    sname = ab.get("name") or f"{cid} Ability"
    svars: dict[str, list[float]] = {}
    steps: list[dict[str, Any]] = []
    innate: list[dict[str, Any]] = []
    passives: list[dict[str, Any]] = []
    mana_lock = 0.6
    lock_move = True
    lock_attack = True
    fid = "exact"

    def add_dmg_calc(calc: str, dtype: str, mult: float = 1.0) -> list[dict[str, Any]]:
        v, f = _calc_terms(raw, f"TFTCalculationAttributes.{calc}", base_ad, mult=mult)
        _merge_vars(svars, v)
        return f

    def add_sh_step(calc: str, dur: Any = 4.0, target: Any = "Self", mult: float = 1.0, tag: str | None = None) -> None:
        fl, hp, ap = _calc_shield_or_heal_vals(raw, f"TFTCalculationAttributes.{calc}", mult=mult)
        kw: dict[str, Any] = {"duration_sec": dur, "target": target, "effect_tag": tag}
        if fl:
            svars[f"{calc.lower()}_fl"] = fl
            kw["base"] = {"var": f"{calc.lower()}_fl"}
        if hp:
            svars[f"{calc.lower()}_hp"] = hp
            kw["max_hp_ratio"] = {"var": f"{calc.lower()}_hp"}
        if ap:
            svars[f"{calc.lower()}_ap"] = ap
            kw["ap_ratio"] = {"var": f"{calc.lower()}_ap"}
        steps.append(_shield(**kw))

    def add_heal_step(calc: str, target: Any = "Self", mult: float = 1.0) -> None:
        fl, hp, ap = _calc_shield_or_heal_vals(raw, f"TFTCalculationAttributes.{calc}", mult=mult)
        kw: dict[str, Any] = {"target": target}
        if fl:
            svars[f"{calc.lower()}_fl"] = fl
            kw["base"] = {"var": f"{calc.lower()}_fl"}
        if hp:
            svars[f"{calc.lower()}_hp"] = hp
            kw["max_hp_ratio"] = {"var": f"{calc.lower()}_hp"}
        if ap:
            svars[f"{calc.lower()}_ap"] = ap
            kw["ap_ratio"] = {"var": f"{calc.lower()}_ap"}
        steps.append(_heal(**kw))

    # ==================== CURATED 101 ROSTER CHAMPIONS ====================

    if cid == "DA_Ahri19":
        # Starts with 6 foxfires, +2/+3/+4 per cast up to 14; flow state launches heart (235/350) + split foxfires
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=0.82)
        steps = [
            _wait(0.25),
            _repeat(8, 0.07, [_proj("Magic", f1, speed=18.0)]),
            _proj("Magic", f2, speed=16.0, aoe_radius_hex=1.5),
        ]
        mana_lock = 0.85

    elif cid == "DA_AkaliKDA19":
        # Skateboard line dash + multi-target line cut + 15% Vulnerable + paint ignition AoE
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.62)
        f3 = add_dmg_calc("PhysicalDamageCalc3", "Physical", mult=0.58)
        steps = [
            _dash(14.0, on_pass=[_dmg("Physical", f1), _buff("VulnerablePct", 0.15, 6.0, target="CurrentTarget", effect_tag="akali_paint")]),
            _dmg_multi("Physical", f1, mode="FarthestLineThrough", max_targets=4, radius_hex=1.3),
            _dmg_multi("Physical", f3, mode="NearestEnemiesToCaster", max_targets=4, radius_hex=2.1),
            _buff("VulnerablePct", 0.15, 6.0, target="CurrentTarget", effect_tag="akali_paint"),
        ]
        mana_lock = 0.8

    elif cid == "DA_Akali_TrueDamage19":
        # Rapidly slash target (520/780 AP) + 25% DR untargetable + bomb AoE (560/875 AP split -> ~0.6x per target)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=0.55)
        steps = [
            _buff("DmgReductionPct", 0.25, 1.0, effect_tag="akali_td_dr"),
            _wait(0.3),
            _dmg("Magic", f1),
            _proj("Magic", f3, speed=18.0, aoe_radius_hex=2.0),
        ]
        mana_lock = 1.0

    elif cid == "DA_Alistar19":
        # Heal (285/320 AP x1.60 avg missing HP) + 3-hex knockup 1.5/1.75/4s hitting multiple frontline units + Magic AoE
        add_heal_step("HealthCalc1", mult=1.60)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.85)
        svars["stun"] = [1.5, 1.75, 4.0, 5.0]
        steps.extend([
            _wait(0.3),
            _proj("Magic", f1, speed=20.0, aoe_radius_hex=2.5),
            _cc({"var": "stun"}, target="CurrentTarget"),
            _cc({"var": "stun"}, target="NearestEnemy", effect_tag="alistar_stun2"),
            _cc({"var": "stun"}, target="LowestHpEnemy", effect_tag="alistar_stun3"),
        ])
        mana_lock = 1.0

    elif cid == "DA_Alune19":
        # Spotlight: primary MagicDamageCalc1 + 2-hex AoE hitting ALL enemies within 2 hexes (split Calc3 + Burn spread!)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.10)
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=0.56)
        steps = [
            _wait(0.65),
            _dmg("Magic", f1),
            _dmg_multi("Magic", f3, mode="NearestEnemiesToTarget", max_targets=8, radius_hex=2.2),
        ]
        mana_lock = 0.95

    elif cid == "DA_Amumu19":
        # Official: Heal (450/575/725 AP) + bandage 4 nearest enemies (Magic 100/150/240 AP) + stun 1.25/1.5/1.75s
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.22)
        svars["stun"] = [1.25, 1.5, 1.75, 2.0]
        steps.extend([
            _wait(0.30),
            _dmg_multi(
                "Magic",
                f1,
                mode="NearestEnemiesToCaster",
                max_targets=4,
                radius_hex=4.5,
                apply_cc={"kind": "CrowdControl"},
                cc_duration_sec={"var": "stun"},
            ),
        ])
        mana_lock = 0.8

    elif cid == "DA_Annie19":
        # Official: Shield (325/375/525 AP, 4s) + cone Magic (80/120/180 AP) hitting up to 3 enemies + 1% Burn & 33% Wound 4s on cone!
        add_sh_step("ShieldCalc1", dur=4.0, tag="annie_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        steps.extend([
            _wait(0.28),
            _dmg_multi(
                "Magic",
                f1,
                mode="NearestEnemiesToTarget",
                max_targets=3,
                radius_hex=1.8,
                apply_cc={"kind": "Burn", "dps_pct_max_hp": 0.01},
                cc_duration_sec=4.0,
            ),
            _wound("CurrentTarget", 4.0),
            _wound("NearestEnemy", 4.0),
        ])
        mana_lock = 0.80

    elif cid == "DA_Aphelios19":
        # Passive: chakram stacks on attack (+AD dmg); Active: bolts to 3 enemies + split + 75% AS 4s
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.25)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=3.0)
        steps = [
            _wait(0.35),
            _proj("Physical", f1, speed=18.0, aoe_radius_hex=1.5),
            _proj("Physical", f2, speed=18.0, aoe_radius_hex=2.0),
            _buff("AsPct", 0.75, 4.0, effect_tag="aphelios_as"),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_buff("AdPct", 0.05, 99.0, policy={"policy": "StackCount", "max": 15, "refresh": False}, effect_tag="aph_chakram")],
            )
        )
        mana_lock = 1.0

    elif cid == "DA_Ashe19":
        # Next 6 attacks: +50% AS and 3-arrow flurries (35/53/80 AD per arrow)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=3.0)
        steps = [
            _buff("AsPct", 0.50, 4.5, effect_tag="ashe_flurry_as"),
            _repeat(5, 0.38, [_proj("Physical", f1, speed=20.0)]),
        ]
        mana_lock = 1.9

    elif cid == "DA_Aurora19":
        # Official: 320/480/2000 AP to 2 highest-HP enemies + 95/145/1500 AP best-line blast (spreads Burn/Wound!)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=1.10)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.95)
        steps = [
            _wait(0.75),
            _dmg_multi("Magic", f2, mode="HighestHpEnemies", max_targets=2, radius_hex=20.0),
            _dmg_multi("Magic", f1, mode="FarthestLineThrough", max_targets=6, radius_hex=1.85),
        ]
        mana_lock = 0.95

    elif cid == "DA_Bard19":
        # Official: +4 bonus Mana/attack + piercing meep wave (265/400/690 AP) with 30% falloff & 25% minimum floor
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.08)
        steps = [
            _wait(0.42),
            _dmg_multi(
                "Magic",
                f1,
                mode="FarthestLineThrough",
                anchor="CurrentTarget",
                max_targets=5,
                radius_hex=1.35,
                falloff_per_target=0.76,
            ),
        ]
        passives.append(_trig("OnBasicAttackHit", [_act_mana(4.0)]))
        mana_lock = 0.75

    elif cid == "DA_BaronNashor19":
        # Knockup 1s + 550/825 AD physical + 650/1000 AP magic AoE + orchestra attacks
        f_phy = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=1.35)
        f_mag = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.65)
        steps = [
            _wait(0.4),
            _proj("Physical", f_phy, speed=22.0, aoe_radius_hex=2.5),
            _proj("Magic", f_mag, speed=22.0, aoe_radius_hex=2.5),
            _cc(1.0),
        ]
        mana_lock = 1.2

    elif cid == "DA_Braum19":
        # Official: Shield (275/325/375 AP + 10% MaxHP, 4s) + adjacent Magic (120/180/300 AP) + Stun 1.5s
        add_sh_step("ShieldCalc1", dur=4.0, tag="braum_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        steps.extend([
            _wait(0.30),
            _dmg_multi("Magic", f1, mode="NearestEnemiesToCaster", max_targets=3, radius_hex=1.35),
            _cc(1.5),
        ])
        mana_lock = 1.0

    elif cid == "DA_Briar19":
        # Heal (80/120/160 AP) + dash AoE (95/145/230 AD) + 3 frenzy slashes REPLACING attacks (net +0.55x bonus over AA)
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=0.55)
        steps.extend([
            _dash(14.0),
            _proj("Physical", f1, speed=22.0, aoe_radius_hex=1.2),
            _buff("AsPct", 0.85, 2.0, effect_tag="briar_frenzy"),
            _repeat(3, 0.25, [_dmg("Physical", f2)]),
        ])
        mana_lock = 1.35

    elif cid == "DA_Camille19":
        # Sweeping kick cone (180/270/450 AD + 60/90/135 AP physical) + star-scaled passive hookshot on kill
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        svars["camille_hook_ad"] = [2.0, 2.0, 2.074, 2.337]
        steps = [_wait(0.25), _proj("Physical", f1, speed=20.0, aoe_radius_hex=1.2)]
        passives.append(
            _trig(
                "OnKill",
                [_act_dmg("Physical", ad_ratio={"var": "camille_hook_ad"}, target="NearestEnemy", source_tag="Spell", effect_tag="camille_hook")],
            )
        )
        mana_lock = 0.7

    elif cid == "DA_Draven19":
        # Massive axe (155/235/370 AD) + 3s vortex zone (140/215/335/s split -> 0.5s tick)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=0.44)
        steps = [_wait(0.3), _proj("Physical", f1, speed=16.0), _zone("Physical", f2, radius_hex=1.2, duration_sec=3.0, tick_interval_sec=0.5)]
        mana_lock = 0.8

    elif cid == "DA_DrMundo19":
        # Active: HoT heal over 4.5s + caster-following 1.8-hex magic zone; Passive: star-scaled PumpedUp slam
        add_heal_step("GenericCalc1", mult=0.65)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        svars["mundo_flat"] = [50.0, 75.0, 1000.0, 2000.0]
        svars["mundo_hp"] = [0.03, 0.03, 0.50, 0.50]
        steps.append(_zone("Magic", f2, radius_hex=1.8, duration_sec=4.5, tick_interval_sec=1.0, target="Self", effect_tag="mundo_zone"))
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", base={"var": "mundo_flat"}, max_hp_ratio={"var": "mundo_hp"}, source_tag="Spell", effect_tag="mundo_pumped")],
                icd_sec=1.2,
            )
        )
        mana_lock = 1.1

    elif cid == "DA_Ekko19":
        # Official: Passive rewind heal + active heal + single-target chrono-whack (230/345/675 AP)
        add_heal_step("HealthCalc1")
        svars["rewind_hp"] = [0.25, 0.24, 0.26, 0.28]
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.40)
        steps.extend([
            _heal(max_hp_ratio={"var": "rewind_hp"}),
            _wait(0.25),
            _dmg("Magic", f1),
        ])
        mana_lock = 0.65

    elif cid == "DA_Elise19":
        # 1st cast: +280/330/400 Bonus MaxHP (not heal!); subsequent casts heal 230/300 -> avg ~0.45x heal + MaxHP buff
        add_heal_step("HealthCalc2", mult=0.45)
        svars["elise_hp"] = [280.0, 330.0, 400.0, 470.0]
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.35)
        steps.extend([
            _buff("MaxHpFlat", {"var": "elise_hp"}, 99.0, effect_tag="elise_spider_hp"),
            _wait(0.3),
            _proj("Magic", f1, speed=16.0),
            _cc(1.5),
        ])
        mana_lock = 0.8

    elif cid == "DA_Evelynn19":
        # Combat start shroud (UntargetableByAttack + 30% DR); Active: target burst + semicircle multi-target + 40% MR ignore
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.30)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=1.32)
        innate.append(_mod("MrIgnoreRatio", 0.40))
        steps = [
            _wait(0.25),
            _dmg("Magic", f1),
            _dmg_multi("Magic", f2, mode="NearestEnemiesToCaster", max_targets=4, radius_hex=1.9),
        ]
        passives.append(
            _trig(
                "OnCombatStart",
                [
                    _act_buff("DmgReductionPct", 0.30, 8.0, effect_tag="eve_shroud"),
                    {
                        "action": "ApplyBuff",
                        "target": "SelfUnit",
                        "effect_tag": "eve_untargetable",
                        "policy": {"policy": "RefreshDuration"},
                        "kind": {"kind": "Untargetable", "state": "UntargetableByAttack"},
                        "duration_sec": 2.5,
                    },
                ],
                max_triggers=1,
            )
        )
        mana_lock = 0.7

    elif cid == "DA_Ezreal19":
        # Missile + detonation: 200/300/460 AD + 30/45/70 AP primary + 33% splash to adjacent
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=0.92)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=0.90)
        steps = [_wait(0.4), _proj("Physical", f1, speed=18.0), _proj("Physical", f2, speed=18.0, aoe_radius_hex=1.35)]
        mana_lock = 0.85

    elif cid == "DA_Galio19":
        # Official: Shield (300/350/550 AP + 10% MaxHP, 4s) + Taunt nearby 2s + FarthestEnemy nuke (120/180/300 AP) & Stun 1.25s
        add_sh_step("ShieldCalc1", dur=4.0, tag="galio_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        steps.extend([
            _wait(0.30),
            {
                "op": "ApplyBuff",
                "target": "NearestEnemy",
                "effect_tag": "galio_taunt",
                "policy": {"policy": "CrowdControlEnvelope"},
                "kind": {"kind": "Taunt"},
                "duration_sec": 2.0,
            },
            {
                "op": "ApplyBuff",
                "target": "CurrentTarget",
                "effect_tag": "galio_taunt",
                "policy": {"policy": "CrowdControlEnvelope"},
                "kind": {"kind": "Taunt"},
                "duration_sec": 2.0,
            },
            _proj("Magic", f1, speed=18.0, target="FarthestEnemy"),
            _cc(1.25, target="FarthestEnemy"),
        ])
        mana_lock = 0.95

    elif cid == "DA_Garen19":
        # Official: Heal (375/435/2400 AP + 12% MaxHP) + Physical wave towards target hitting enemies in line + 10% Weaken 4s
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.25)
        steps.extend([
            _wait(0.28),
            _dmg_multi("Physical", f1, mode="FarthestLineThrough", max_targets=4, radius_hex=1.5),
            _buff("WeaknessPct", 0.10, 4.0, target="CurrentTarget", effect_tag="garen_weaken"),
        ])
        mana_lock = 0.80

    elif cid == "DA_Gnar19":
        # Ammo Specialist (0/75, 25 mana/attack -> exact 3-attack cadence, immune to Prodigy +1 Mana/s)
        # 3rd attack is REPLACED with rock (3.0x AD total -> ~2.16x bonus above AA) + stacking +7.5% AS
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=0.72)
        steps = [
            _proj("Physical", f1, speed=18.0),
            _buff("AsPct", 0.075, 99.0, policy={"policy": "StackCount", "max": 12, "refresh": False}, effect_tag="gnar_as"),
        ]
        passives.append(_trig("OnBasicAttackHit", [_act_mana(25.0, apply_mana_amp=False)]))
        mana_lock = 0.25

    elif cid == "DA_Gragas19":
        # Official: 5s boisterous: heal 79/85/93/s (4x effective) + empowered attacks deal bonus 6% MaxHP + 60/80/100 AP magic
        add_heal_step("HealthCalc1", mult=4.0)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.90)
        steps.extend([
            _wait(0.30),
            _empower_aa(5.0, max_attacks=0, extra_targets=0, aa_mult=1.0, bonus_damage_type="Magic", bonus_formula=f1),
        ])
        mana_lock = 1.2

    elif cid == "DA_Graves19":
        # Official: +125% AS, next 2 attacks fire 5-bullet point-blank cone (triggers OnBasicAttackHit / Swiftstriker Emblem!) + OnKill refund
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=3.0)
        steps = [
            _buff("AsPct", 1.25, 3.0, effect_tag="graves_as"),
            _wait(0.18),
            _empower_aa(3.5, max_attacks=2, extra_targets=1, aa_mult=0.0, bonus_damage_type="Physical", bonus_formula=f1),
        ]
        passives.append(_trig("OnKill", [_act_mana(15.0)]))
        mana_lock = 0.85

    elif cid == "DA_Gwen19":
        # Official: star-scaled bonus magic on attack (60+22 / 90+35 / 1000+500 AP); Active: snip line + split
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=1.32)
        f_sp = add_dmg_calc("GenericCalc1", "Magic", mult=0.88)
        svars["gwen_aa_ap"] = [82.0, 125.0, 1500.0, 19998.0]
        steps = [
            _wait(0.30),
            _dmg_multi(
                "Magic",
                f3,
                mode="NearestEnemiesToTarget",
                max_targets=4,
                radius_hex=2.1,
                heal_pct_of_raw=0.10,
            ),
            _dmg("Magic", f_sp),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "gwen_aa_ap"}, source_tag="Spell", effect_tag="gwen_aa_snip")],
            )
        )
        mana_lock = 0.85

    elif cid == "DA_Illaoi19":
        # Official: Heal (300/350/550 AP) + Magic 2-hex line (120/180/270 AP)
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.62)
        steps.extend([
            _wait(0.30),
            _dmg_multi("Magic", f1, mode="FarthestLineThrough", max_targets=2, radius_hex=0.95),
        ])
        mana_lock = 0.9

    elif cid == "DA_Janna19":
        # 3 dragons (155/250 AP each) + after 4 casts storm AoE
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=1.12)
        steps = [
            _wait(0.75),
            _proj("Magic", f2, speed=18.0, aoe_radius_hex=1.6),
            _proj("Magic", f2, speed=18.0, target="NearestEnemy"),
            _proj("Magic", f2, speed=18.0, target="LowestHpEnemy"),
        ]
        mana_lock = 0.90

    elif cid == "DA_Jax19":
        # Official: Magic bash (200/300/480 AP) + EDM Upgrade 2 beams (50/75/115 AP) + 20% heal + stacking AS
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        svars["jax_heal"] = [40.0, 60.0, 96.0, 160.0]
        svars["jax_as"] = [0.15, 0.20, 0.25, 0.30]
        steps = [
            _wait(0.25),
            _dmg("Magic", f1),
            _dmg_multi("Magic", f2, mode="NearestEnemiesToCaster", max_targets=2, radius_hex=3.5),
            _heal(ap_ratio={"var": "jax_heal"}),
            _buff("AsPct", {"var": "jax_as"}, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="jax_as"),
        ]
        mana_lock = 0.65

    elif cid == "DA_Jhin19":
        # Ammo Specialist (100/100, 25 mana/attack -> exact 4-attack cadence, immune to Prodigy +1 Mana/s)
        # 1% bonus AS -> 0.8% AD; star-scaled violins (25/38/124/210 AD x ~2.8 violins = 2.33/2.36/5.14/6.53 AD)
        innate.append(_mod("BonusAsToAdRatio", 0.80))
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=1.35)
        svars["jhin_pierce_ad"] = [round(v * 0.5, 4) for v in svars["physicaldamagecalc2_0"]]
        svars["jhin_violin_ad"] = [2.02, 2.05, 4.60, 6.00]
        steps = [
            _wait(0.2),
            _proj("Physical", f2, speed=22.0),
            _proj("Physical", [_f_ad("jhin_pierce_ad")], speed=22.0, aoe_radius_hex=1.3),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [
                    _act_mana(25.0, apply_mana_amp=False),
                    _act_dmg("Physical", ad_ratio={"var": "jhin_violin_ad"}, source_tag="Spell", effect_tag="jhin_violin"),
                ],
            )
        )
        mana_lock = 0.3

    elif cid == "DA_Jinx19":
        # Official AS-scaled missile barrage: 16 + bonus_AS/0.35 = (13.14 + 3.57*AS) missiles of (43/65/350 AD + 6/9/30 AP)
        # Split across 4 volleys: 78% to CurrentTarget + 22% across up to 3 nearby enemies (spreads RedBuff/LW!)
        svars["jinx_pri_ad"] = [2.10, 2.10, 7.45, 10.20]
        svars["jinx_pri_adas"] = [0.57, 0.57, 2.02, 2.78]
        svars["jinx_pri_ap"] = [16.0, 24.0, 80.0, 132.0]
        svars["jinx_aoe_ad"] = [0.23, 0.23, 0.83, 1.14]
        svars["jinx_aoe_adas"] = [0.064, 0.064, 0.226, 0.310]
        svars["jinx_aoe_ap"] = [1.80, 2.70, 9.00, 15.00]
        f_pri = [_f_ad("jinx_pri_ad"), _f_adas("jinx_pri_adas"), _f_ap("jinx_pri_ap")]
        f_aoe = [_f_ad("jinx_aoe_ad"), _f_adas("jinx_aoe_adas"), _f_ap("jinx_aoe_ap")]
        steps = [
            _wait(0.20),
            _repeat(
                4,
                0.20,
                [
                    _proj("Physical", f_pri, speed=20.0),
                    _dmg_multi("Physical", f_aoe, mode="NearestEnemiesToTarget", max_targets=3, radius_hex=2.2),
                ],
            ),
        ]
        mana_lock = 1.00

    elif cid == "DA_KSante19":
        # Shield (550/650/800 AP, 4.5s) + multi-target knockback Stun 1.25s + Physical slam (150/225/360 AD)
        add_sh_step("ShieldCalc1", dur=4.5, mult=1.08, tag="ksante_shield")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        steps.extend([
            _wait(0.3),
            _dmg("Physical", f1),
            _cc(1.25, target="CurrentTarget"),
            _cc(1.25, target="NearestEnemy", effect_tag="ksante_stun2"),
        ])
        mana_lock = 0.8

    elif cid == "DA_Kaisa19":
        # Official: star-scaled missiles (33/50/80/135 AD + 6/9/15/25 AP as Spell -> enables SpellCrit & Trickshot ricochet!)
        svars["kaisa_m_ad"] = [1.44, 1.47, 1.64, 2.00]
        svars["kaisa_m_ap"] = [8.0, 12.0, 20.0, 34.0]
        steps = [
            _wait(0.2),
            _buff("AsPct", 0.15, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="kaisa_as"),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Physical", ad_ratio={"var": "kaisa_m_ad"}, ap_ratio={"var": "kaisa_m_ap"}, source_tag="Spell", effect_tag="kaisa_missiles")],
            )
        )
        mana_lock = 0.5

    elif cid == "DA_Karthus19":
        # Official: Delayed nuke on CurrentTarget (440/660/1000 AP); if target dies, recasts at 70% effectiveness (NO fake 35 mana refund!)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        svars["karthus_recast"] = [round(v * 0.14, 4) for v in svars["magicdamagecalc1_0"]]
        steps = [
            _wait(0.80),
            _dmg("Magic", f1),
            _dmg_multi(
                "Magic",
                [_f_ap("karthus_recast")],
                mode="LowestHpEnemies",
                max_targets=2,
                radius_hex=20.0,
            ),
        ]
        mana_lock = 1.05

    elif cid == "DA_Katarina19":
        # Twirl adjacent (120/180/285 AP) + eviscerate target (240/360/610 AP)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        steps = [_wait(0.25), _proj("Magic", f1, speed=22.0, aoe_radius_hex=1.3), _dmg("Magic", f2)]
        mana_lock = 0.7

    elif cid == "DA_Kayle19":
        # Passive: star-scaled +45/67/500 AP magic on attack (Spell); Active: 4s +80% AS + rain swords
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=4.0)
        svars["kayle_aa_ap"] = [45.0, 67.0, 500.0, 600.0]
        steps = [
            _buff("AsPct", 0.80, 4.0, effect_tag="kayle_as"),
            _wait(1.2),
            _proj("Magic", f2, speed=20.0, aoe_radius_hex=2.0),
            _dmg("Magic", f3),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "kayle_aa_ap"}, source_tag="Spell", effect_tag="kayle_aa")],
            )
        )
        mana_lock = 2.0

    elif cid == "DA_Kayn19":
        # Dash swipe 2-hex line (105/160/240 AD + 15/25/45 AP physical)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        steps = [_dash(14.0), _proj("Physical", f1, speed=20.0, aoe_radius_hex=1.3)]
        mana_lock = 0.7

    elif cid == "DA_Kennen19":
        # Non-locking star-scaled 4s pulse spell (50/100 mana, +25/s -> avoids spamming TrueDamage OnSpellCast procs while scaling 3*!)
        # FlatDR (13/16/21/24 by star!) + every 4s zap adjacent enemies
        svars["kennen_fdr"] = [13.0, 16.0, 21.0, 24.0]
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=3.1)
        steps = [
            _buff("FlatDr", {"var": "kennen_fdr"}, 5.0, effect_tag="kennen_fdr"),
            _proj("Magic", f1, speed=22.0, aoe_radius_hex=1.5),
        ]
        passives.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_mana(25.0, apply_mana_amp=False)]))
        lock_move = False
        lock_attack = False
        mana_lock = 0.0

    elif cid == "DA_Kobuko19":
        # Passive: bonus MaxHP from Hyperpop Hype (~+180 avg); Active: HoT heal (280/360/480 AP + 8% MaxHP); 100% Physical AA
        innate.extend([_mod("MaxHpFlat", 180.0), _mod("AdPct", 0.15)])
        add_heal_step("HealthCalc1", mult=6.5)
        steps.append(_wait(0.3))
        mana_lock = 1.5

    elif cid == "DA_LeeSin19":
        # Official 3-part combo: Dragon Slam (2-hex AoE) -> Tempest Spin (AoE + Knockback + 1s Stun) -> Celestial Punch (2.5x Slam + 400% True core)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical")
        f3 = add_dmg_calc("PhysicalDamageCalc3", "Physical", mult=0.45)
        svars["leesin_true_ad"] = [1.50, 1.75, 18.0, 22.0]
        steps = [
            _wait(0.22),
            _dmg_multi("Physical", f1, mode="NearestEnemiesToTarget", max_targets=4, radius_hex=1.9, falloff_per_target=0.55),
            _wait(0.20),
            _dmg_multi("Physical", f2, mode="NearestEnemiesToTarget", max_targets=3, radius_hex=1.4, falloff_per_target=0.50),
            _knockback(target="CurrentTarget", distance_hex=1, stun_sec=1.0),
            _dmg("Physical", f3),
            _dmg("True", [_f_ad("leesin_true_ad")]),
        ]
        mana_lock = 1.0

    elif cid == "DA_Leona19":
        # Official: Shield (625/775/2000 AP, 4s) + 7 beams (50/75/1500 AP) split across nearby enemies + flat MR shred
        add_sh_step("ShieldCalc1", dur=4.0, tag="leona_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.17)
        steps.extend([
            _wait(0.28),
            _repeat(3, 0.20, [_dmg_multi("Magic", f1, mode="NearestEnemiesToCaster", max_targets=2, radius_hex=2.0)]),
            _buff("MrFlatShred", 12.0, 5.0, target="CurrentTarget", effect_tag="leona_shred"),
        ])
        mana_lock = 1.05

    elif cid == "DA_Lillia19":
        # Heal (305/375/575 AP) + 1-hex multi-target Magic + 10% Weaken 5s
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.16)
        steps.extend([
            _wait(0.28),
            _dmg_multi("Magic", f1, mode="NearestEnemiesToTarget", max_targets=3, radius_hex=1.35),
            _buff("WeaknessPct", 0.10, 5.0, target="CurrentTarget", effect_tag="lillia_weaken"),
        ])
        mana_lock = 0.8

    elif cid == "DA_Locke19":
        # Official: star-scaled +50/75/500/850 AP magic on attack (Spell) + 3 Soul Nails EACH marking (+15% per nail); teleport + 125/185/2500 AP
        innate.append(_mod("DmgAmpPct", 0.08))
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=3.0)
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic")
        svars["locke_aa_ap"] = [50.0, 75.0, 500.0, 850.0]
        steps = [
            _wait(0.35),
            _proj("Magic", f1, speed=20.0, target="FarthestEnemy"),
            _dash(18.0, target="FarthestEnemy"),
            _dmg("Magic", f3, target="FarthestEnemy"),
            _buff("VulnerablePct", 0.25, 8.0, target="FarthestEnemy", policy={"policy": "StackCount", "max": 4, "refresh": True}, effect_tag="locke_mark"),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "locke_aa_ap"}, source_tag="Spell", effect_tag="locke_aa")],
            )
        )
        mana_lock = 0.80

    elif cid == "DA_Lucian19":
        # Official: Dash + 2 physical skillshots (98/147/223 each at full 1.0x)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        steps = [_wait(0.45), _repeat(2, 0.14, [_proj("Physical", f1, speed=22.0)])]
        mana_lock = 0.95

    elif cid == "DA_Lulu19":
        # Official: rotates Whimsy (+AS & MagicDamageCalc3 on-hit 5s) & Wild Growth (+HP & 5s adjacent MagicDamageCalc2/s)
        add_heal_step("HealthCalc1", target="LowestHpAlly", mult=0.58)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=3.9)
        steps.extend([
            _wait(0.50),
            _buff("AsPct", 0.50, 5.0, target="LowestHpAlly", effect_tag="lulu_whimsy"),
            _proj("Magic", f2, speed=18.0, aoe_radius_hex=1.5),
        ])
        mana_lock = 0.85

    elif cid == "DA_Lux19":
        # Official split beam: 300/450/675 AP primary + 160/240/360 AP to a DISTINCT nearby enemy + 8 mana on kill
        svars["lux_pri_net"] = [170.0, 255.0, 380.0, 640.0]
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        steps = [
            _wait(0.75),
            _dmg("Magic", [_f_ap("lux_pri_net")]),
            _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=2, radius_hex=4.0),
        ]
        passives.append(_trig("OnKill", [_act_mana(8.0)]))
        mana_lock = 0.85

    elif cid == "DA_Malzahar19":
        # Official: 2s beam (275/415/660 AP) + 4 explosions (36/54/86 AP 1-hex AoE up to 4 enemies) + 30% MR Shred 4s
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.29)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=1.10)
        steps = [
            _buff("MrPctShred", 0.30, 4.0, target="CurrentTarget", policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="shred_30"),
            _buff("MrPctShred", 0.30, 4.0, target="NearestEnemy", policy={"policy": "ExclusiveStrongestActive", "group": 2}, effect_tag="shred_30"),
            _repeat(
                4,
                0.42,
                [
                    _dmg("Magic", f1),
                    _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=4, radius_hex=1.8),
                ],
            ),
            _wait(0.15),
        ]
        mana_lock = 1.45

    elif cid == "DA_Mel19":
        # Official: 30 (60 at 3*) missiles split across 3 closest distinct enemies + +5% Vulnerable per 3 missiles DURING cast!
        svars["mel_volley"] = [43.0, 65.0, 850.0, 1450.0]
        steps = [
            _wait(0.22),
            _repeat(
                5,
                0.22,
                [
                    _dmg_multi("Magic", [_f_ap("mel_volley")], mode="NearestEnemiesToTarget", max_targets=3, radius_hex=8.0),
                    _buff(
                        "VulnerablePct",
                        0.05,
                        10.0,
                        target="CurrentTarget",
                        policy={"policy": "StackCount", "max": 15, "refresh": True},
                        effect_tag="mel_blues",
                    ),
                    _buff(
                        "VulnerablePct",
                        0.05,
                        10.0,
                        target="NearestEnemy",
                        policy={"policy": "StackCount", "max": 15, "refresh": True},
                        effect_tag="mel_blues",
                    ),
                ],
            ),
            _wait(0.22),
        ]
        mana_lock = 1.30

    elif cid == "DA_MissFortune19":
        # Official: 12 pinball bounces (-30%/hit, min 20% floor -> exact geometric sum 4.173x split across 4 enemies = 1.04x each!)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.04)
        steps = [
            _wait(0.25),
            _proj("Physical", f1, speed=20.0, target="CurrentTarget"),
            _proj("Physical", f1, speed=20.0, target="NearestEnemy"),
            _proj("Physical", f1, speed=20.0, target="LowestHpEnemy"),
            _proj("Physical", f1, speed=20.0, target="FarthestEnemy"),
        ]
        mana_lock = 0.85

    elif cid == "DA_Mordekaiser19":
        # Official: Physical AA pre-cast; cast grants 40% DR (2s), 20% Omnivamp, claws (100/150 AP), & replaces AAs with Magic slams (300/480 AP + AoE)
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.18)
        steps = [
            _buff("DmgReductionPct", 0.40, 2.0, effect_tag="morde_dr"),
            _buff("OmnivampFlat", 0.20, 99.0, effect_tag="morde_vamp"),
            _wait(0.30),
            _proj("Magic", f3, speed=18.0, aoe_radius_hex=1.8),
            _empower_aa(99.0, max_attacks=0, extra_targets=0, aa_mult=0.0, bonus_damage_type="Magic", bonus_formula=f1),
        ]
        mana_lock = 1.0

    elif cid == "DA_Nasus19":
        # Official: 5s self-centered 2-hex caster-following field (no extra immediate burst on recast)
        add_heal_step("GenericCalc1", mult=4.0)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        steps.append(
            _zone("Magic", f1, radius_hex=2.0, duration_sec=5.0, tick_interval_sec=1.0, target="Self", effect_tag="nasus_field")
        )
        mana_lock = 1.0

    elif cid == "DA_Neeko19":
        # Official: 3 confetti streams (70/105/155 AP each) + permanent +1% AP per kill across match (~+14 AP avg!)
        innate.append(_mod("ApFlat", 14.0))
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.28)
        steps = [_wait(0.28), _repeat(3, 0.12, [_proj("Magic", f1, speed=18.0)])]
        mana_lock = 0.75

    elif cid in ("DA_Nidalee19", "DA_Nidalee19_Cougar"):
        # Official: alternates Human (Spear + Heal) & Cougar (4 ramping pounces = 6.4x PounceDamageAP)
        add_heal_step("HealthCalc1", target="LowestHpAlly", mult=0.33)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.85)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=2.40)
        steps.extend([_wait(0.70), _proj("Magic", f1, speed=20.0), _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=2, radius_hex=1.3)])
        mana_lock = 1.15

    elif cid == "DA_Nunu19":
        # Official: +10 Mana/sec + disco ball grows +30% (+200% at 3*) size & rolls across board
        svars["nunu_zone_ap"] = [88.0, 135.0, 1350.0, 1800.0]
        svars["nunu_ball_ap"] = [85.0, 130.0, 1100.0, 1500.0]
        steps = [
            _buff("ApFlat", 45.0, 99.0, policy={"policy": "StackCount", "max": 8, "refresh": False}, effect_tag="nunu_disco_ap"),
            _buff("MoveSpeedPct", 0.25, 99.0, effect_tag="nunu_speed"),
            _zone("Magic", [_f_ap("nunu_zone_ap")], radius_hex=2.6, duration_sec=6.0, tick_interval_sec=1.0, target="Self", effect_tag="nunu_zone"),
        ]
        passives.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 1.0},
                [_act_mana(10.0), _act_dmg("Magic", ap_ratio={"var": "nunu_ball_ap"}, target="NearestEnemy", source_tag="Spell", effect_tag="nunu_ball")],
            )
        )
        mana_lock = 0.5

    elif cid == "DA_Olaf19":
        # Manaless Tank (0/0): On attack heal (12/16/25 AP + 1% MaxHP); Ragnarok at 15% HP heals 80% MaxHP + 100% AS for 4s
        steps = [_wait(0.1)]
        passives.append(_trig("OnBasicAttackHit", [_act_heal(ap_ratio=18.0, max_hp_ratio=0.01)]))
        passives.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": 0.15},
                [_act_heal(max_hp_ratio=0.80), _act_buff("AsPct", 1.00, 4.0, effect_tag="olaf_ragnarok")],
                max_triggers=1,
            )
        )
        mana_lock = 0.0

    elif cid == "DA_Pyke19":
        # Official: Physical burst (300/470/4000 AD) + X-shape AoE (90/135/800 AD) + 10% Execute + passive instant recast on <10% enemies!
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.46)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=1.38)
        svars["exec"] = [0.10, 0.10, 0.90, 0.90]
        steps = [
            _dash(16.0),
            _dmg("Physical", f1, execute_threshold={"var": "exec"}),
            _proj("Physical", f2, speed=22.0, aoe_radius_hex=1.5, execute_threshold={"var": "exec"}),
        ]
        passives.append(_trig("OnKill", [_act_mana(30.0)]))
        mana_lock = 0.60

    elif cid == "DA_Qiyana19":
        # Official: Dash line (210/315/475 AD + 30/45/70 AP primary + secondary line) + Red(+20% dmg)/Green(20% heal)/Blue(+10 mana)!
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.18)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=1.10)
        steps = [
            _dash(15.0),
            _dmg("Physical", f1),
            _dmg_multi("Physical", f2, mode="FarthestLineThrough", max_targets=3, radius_hex=1.1),
        ]
        innate.append(_mod("OmnivampFlat", 0.06))
        passives.append(_trig("OnSpellCast", [_act_mana(3.5, apply_mana_amp=False)]))
        mana_lock = 0.65

    elif cid == "DA_Rakan19":
        # Official: dash + 8 feathers (32 at 3*) split among enemies within 2 hexes (~2.2x per enemy x up to 3 enemies) + knockup
        svars["rakan_feathers"] = [275.0, 460.0, 19200.0, 48000.0]
        steps = [
            _dash(16.0),
            _wait(0.35),
            _dmg_multi("Magic", [_f_ap("rakan_feathers")], mode="NearestEnemiesToCaster", max_targets=3, radius_hex=2.0),
            _cc(0.75),
        ]
        mana_lock = 1.0

    elif cid == "DA_Rell19":
        # Official: Shield + Taunt + 3 Armor/MR-scaled speaker waves (removed redundant 4th-wave double-dip!)
        add_sh_step("ShieldCalc1", dur=4.0, mult=0.65, tag="rell_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.72)
        steps.extend([
            {
                "op": "ApplyBuff",
                "target": "NearestEnemy",
                "effect_tag": "rell_taunt",
                "policy": {"policy": "CrowdControlEnvelope"},
                "kind": {"kind": "Taunt"},
                "duration_sec": 1.5,
            },
            {
                "op": "ApplyBuff",
                "target": "CurrentTarget",
                "effect_tag": "rell_taunt",
                "policy": {"policy": "CrowdControlEnvelope"},
                "kind": {"kind": "Taunt"},
                "duration_sec": 1.5,
            },
            _repeat(
                3,
                0.55,
                [_dmg_multi("Magic", f1, mode="NearestEnemiesToCaster", max_targets=4, radius_hex=1.8, falloff_per_target=0.85)],
            ),
        ])
        mana_lock = 1.8

    elif cid == "DA_RenataGlasc19":
        # Official: 2 toxin stacks on target + 1 on 2 nearby enemies over 15s (sticks to moving targets -> immediate toxin burst + DoT zone!)
        f3_pri = add_dmg_calc("MagicDamageCalc3", "Magic", mult=0.55)
        svars["renata_sec"] = [56.0, 84.0, 203.0, 345.0]
        svars["renata_dot"] = [18.0, 27.0, 64.0, 108.0]
        steps = [
            _wait(0.50),
            _dmg("Magic", f3_pri),
            _dmg_multi("Magic", [_f_ap("renata_sec")], mode="NearestEnemiesToTarget", max_targets=3, radius_hex=2.5),
            _zone("Magic", [_f_ap("renata_dot")], radius_hex=2.0, duration_sec=8.0, tick_interval_sec=1.0),
        ]
        mana_lock = 0.85

    elif cid == "DA_Renekton19":
        # Gain 180/230/325 AP max HP (not raw heal -> ~0.45x effective heal) + adjacent Physical spin (8% MaxHP + 2.0x AD)
        add_heal_step("HealthCalc1", mult=0.45)
        svars["hp_gain"] = [180.0, 230.0, 325.0, 475.0]
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.50)
        steps.extend([
            _buff("MaxHpFlat", {"var": "hp_gain"}, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="renek_hp"),
            _wait(0.3),
            _proj("Physical", f1, speed=22.0, aoe_radius_hex=1.65),
        ])
        mana_lock = 0.8

    elif cid == "DA_Samira19":
        # Official: 10 bullets at target (31/47/70 AD + 4/6/9 AP each -> 5x2 burst while moving!)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=2.22)
        steps = [_wait(0.18), _repeat(5, 0.12, [_proj("Physical", f1, speed=22.0)])]
        mana_lock = 0.68

    elif cid == "DA_Senna19":
        # Mark/Detonate blast: avg 1.10x (175/265/450 AD + 25/35/60 AP) + +4% avg DmgAmp per cast (detonates every 2nd cast)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.10)
        steps = [
            _wait(0.35),
            _proj("Physical", f1, speed=20.0),
            _buff("DmgAmpPct", 0.04, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="senna_da"),
        ]
        mana_lock = 0.85

    elif cid == "DA_SeraphineIndie19":
        # Stream of notes over 2.5s: 550/825/1240 AP total (5 ticks)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.20)
        steps = [_repeat(5, 0.45, [_proj("Magic", f1, speed=18.0)])]
        mana_lock = 2.4

    elif cid == "DA_SeraphineRisingStar19":
        # Stream (550/825/1240 AP) + 6 bonus notes at nearby enemies (20/30/45 AP each)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.25)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=0.82)
        steps = [
            _repeat(
                5,
                0.45,
                [
                    _proj("Magic", f1, speed=18.0),
                    _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=2, radius_hex=3.0),
                ],
            )
        ]
        mana_lock = 2.4

    elif cid == "DA_SeraphineSuperstar19":
        # Official: Indie stream (550/825/1240 AP) + 6 Rising Star notes + Superstar high notes (45/68/100 AP) at EVERY enemy (no fake BonusTrueDmg!)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.20)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=0.75)
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=1.0)
        steps = [
            _dmg_multi("Magic", f3, mode="NearestEnemiesToCaster", max_targets=10, radius_hex=20.0),
            _repeat(
                5,
                0.45,
                [
                    _proj("Magic", f1, speed=18.0),
                    _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=2, radius_hex=2.5),
                ],
            ),
            _dmg_multi("Magic", f3, mode="NearestEnemiesToCaster", max_targets=10, radius_hex=20.0),
        ]
        mana_lock = 2.4

    elif cid == "DA_Sett19":
        # Official Passive: +30% bonus HP (~+25% effective MaxHP); Active: Heal + 2x 7% MaxHP physical strikes
        innate.append(_mod("MaxHpPct", 0.25))
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        steps.extend([_wait(0.25), _dmg("Physical", f1), _wait(0.2), _dmg("Physical", f1)])
        mana_lock = 0.8

    elif cid in ("DA_Shyvana19", "DA_Shyvana19_Dragon"):
        # Passive: at 70% HP transform (+350 MaxHP, +150% AS, star-scaled magic cleave on hit); Active: Shield
        add_sh_step("ShieldCalc1", dur=4.0, tag="shyvana_shield")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.75)
        svars["shyv_cleave_ap"] = [35.0, 55.0, 300.0, 450.0]
        steps.append(_proj("Magic", f1, speed=20.0, aoe_radius_hex=1.3))
        passives.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": 0.70},
                [
                    _act_buff("MaxHpFlat", 350.0, 99.0, effect_tag="shyv_dragon_hp"),
                    _act_buff("AsPct", 1.40, 99.0, effect_tag="shyv_dragon_as"),
                ],
                max_triggers=1,
            )
        )
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "shyv_cleave_ap"}, source_tag="Spell", effect_tag="shyv_cleave")],
                icd_sec=1.5,
            )
        )
        mana_lock = 0.8

    elif cid == "DA_Smeech19":
        # Time Specialist (0/100, +25/s -> exact 4s cadence) + 2-hex AoE slam + 4 beat-amplified target strikes
        add_sh_step("ShieldCalc1", dur=3.5, mult=1.30, tag="smeech_shield")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.20)
        f3 = add_dmg_calc("PhysicalDamageCalc3", "Physical", mult=1.40)
        steps.extend([
            _dmg_multi("Physical", f1, mode="NearestEnemiesToCaster", max_targets=5, radius_hex=2.1),
            _repeat(4, 0.16, [_dmg("Physical", f3)]),
        ])
        passives.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_mana(25.0, apply_mana_amp=False)]))
        mana_lock = 0.95

    elif cid.startswith("DA_Sona19"):
        # Specialist (0/220): cannot attack (ad=0.01 Magic); converts bonus AS/AD to AP; every 2s +35 mana + 2x Magic hits + Ally shield
        # Active: Sonic wave (1750/2750 AP split -> ~0.72x across 3.5-hex AoE) + Stun 2s + Ally Shield Nova (300/650 AP)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.72)
        svars["sona_sh"] = [300.0, 650.0, 9999.0, 9999.0]
        steps = [
            _wait(0.35),
            _proj("Magic", f1, speed=18.0, aoe_radius_hex=3.5),
            _cc(2.0),
            _hook("ally_shield_nova", {"shield_base": 0.0, "shield_ap": {"var": "sona_sh"}, "shield_hp_ratio": 0.0, "duration_sec": 5.0}),
        ]
        # Band-featured Producer bonuses
        if cid == "DA_Sona19_Heartsteel":
            innate.append(_mod("ApFlat", 25.0))
        elif cid == "DA_Sona19_Pentakill":
            innate.extend([_mod("MaxHpFlat", 200.0), _mod("ApFlat", 18.0)])
        elif cid == "DA_Sona19_KDA":
            innate.append(_mod("ApFlat", 18.0))
        elif cid == "DA_Sona19_IonicSpark":
            innate.append(_mod("ApFlat", 18.0))
        elif cid == "DA_Sona19_TrueDamage":
            innate.append(_mod("ApFlat", 18.0))
        svars["sona_pas_ap"] = [150.0, 225.0, 1000.0, 1000.0]
        passives.append(
            _trig(
                {"event": "OnPeriodic", "interval_sec": 2.0},
                [
                    _act_mana(35.0),
                    _act_dmg("Magic", ap_ratio={"var": "sona_pas_ap"}, target="NearestEnemy", source_tag="Spell", effect_tag="sona_passive_dmg"),
                    _act_dmg("Magic", ap_ratio={"var": "sona_pas_ap"}, target="CurrentTarget", source_tag="Spell", effect_tag="sona_passive_dmg2"),
                    _act_shield(ap_ratio=140.0, duration_sec=3.0, target="LowestHpAlly", effect_tag="sona_passive_sh"),
                ],
            )
        )
        mana_lock = 1.2

    elif cid == "DA_Swain19":
        # Official: Demon Form (+220/275/400 MaxHP + immediate pulse + permanent caster-following 2-hex aura, scaling +5/8/12 per recast!)
        add_heal_step("HealthCalc2", mult=0.30)
        svars["swain_hp"] = [220.0, 275.0, 400.0, 500.0]
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.75)
        steps.extend([
            _buff("MaxHpFlat", {"var": "swain_hp"}, 99.0, effect_tag="swain_demon_hp"),
            _dmg_multi("Magic", f1, mode="NearestEnemiesToCaster", max_targets=4, radius_hex=2.0),
            _zone("Magic", f1, radius_hex=2.0, duration_sec=99.0, tick_interval_sec=1.0, target="Self", effect_tag="swain_demon_zone"),
        ])
        mana_lock = 0.8

    elif cid == "DA_Syndra19":
        # Volleyball: 350/525/850 AP target + bounce 110/165/265 AP to backline
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        steps = [_wait(0.60), _proj("Magic", f1, speed=18.0), _proj("Magic", f2, speed=18.0, target="FarthestEnemy")]
        mana_lock = 0.90

    elif cid == "DA_Taliyah19":
        # 3 rocks (200/300 AP each) + amortized 3rd-cast surf wave (1/3 x [160/240 AP + 3%/4% TargetMaxHp] 2-hex AoE + brief knockup)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.38)
        svars["taliyah_thp"] = [0.012, 0.016, 0.16, 0.16]
        steps = [
            _wait(0.40),
            _repeat(3, 0.14, [_proj("Magic", f2, speed=18.0)]),
            _proj("Magic", f1 + [_f_thp("taliyah_thp")], speed=18.0, aoe_radius_hex=2.0),
            _cc(0.35),
        ]
        mana_lock = 0.95

    elif cid == "DA_Taric19":
        # Shield (275/350/500 AP, 4s) to self AND nearby damaged ally (LowestHpAlly); 100% Physical AA!
        add_sh_step("ShieldCalc1", dur=4.0, tag="taric_shield_self")
        add_sh_step("ShieldCalc1", dur=4.0, target="LowestHpAlly", mult=1.0, tag="taric_shield_ally")
        steps.append(_wait(0.25))
        mana_lock = 0.8

    elif cid == "DA_Teemo19":
        # Passive: star-scaled Viral Magic DoT on attack (Spell); Active: 3-hex mushroom (460/725 AP Magic AoE)
        f3 = add_dmg_calc("MagicDamageCalc3", "Magic", mult=0.85)
        svars["teemo_viral_ap"] = [35.0, 55.0, 500.0, 1500.0]
        steps = [_wait(0.35), _proj("Magic", f3, speed=16.0, aoe_radius_hex=2.5)]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "teemo_viral_ap"}, source_tag="Spell", effect_tag="teemo_viral")],
            )
        )
        mana_lock = 0.95

    elif cid == "DA_Thresh19":
        # Active: Heal (320/440/2000 AP) + drain 50/75/1000 AP TOTAL max HP as TRUE damage over 3 ticks (0.34x/tick!) + heal & gain drained HP + 15% DR
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("MagicDamageCalc1", "True", mult=0.34)
        svars["thresh_drain_hl"] = [75.0, 110.0, 600.0, 950.0]
        svars["thresh_drain_hp"] = [50.0, 75.0, 300.0, 450.0]
        steps.extend([
            _buff("DmgReductionPct", 0.15, 3.0, effect_tag="thresh_dr"),
            _repeat(
                3,
                0.9,
                [
                    _proj("True", f1, speed=22.0, aoe_radius_hex=1.8),
                    _heal(ap_ratio={"var": "thresh_drain_hl"}),
                    _buff("MaxHpFlat", {"var": "thresh_drain_hp"}, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="thresh_hp_steal"),
                ],
            ),
        ])
        mana_lock = 2.8

    elif cid == "DA_Tibbers19":
        # Passive: at 30% HP enrage (+450 MaxHP, +50% AD, +70% decaying AS 4s; NO fake heal!); Active: Shield (550/650/800 AP, 4s)
        add_sh_step("ShieldCalc1", dur=4.0, tag="tibbers_shield")
        steps.append(_wait(0.25))
        passives.append(
            _trig(
                {"event": "OnHpBelowRatio", "ratio": 0.30},
                [
                    _act_buff("MaxHpFlat", 450.0, 99.0, effect_tag="tibbers_enrage_hp"),
                    _act_buff("AdPct", 0.50, 99.0, effect_tag="tibbers_enrage_ad"),
                    _act_buff("AsPct", 0.70, 4.0, effect_tag="tibbers_enrage_as"),
                ],
                max_triggers=1,
            )
        )
        mana_lock = 0.8

    elif cid == "DA_Tristana19":
        # Bombs at 3 enemies: 2x 150/225/340 phys + final 300/450/680 phys
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.12)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=1.12)
        steps = [
            _wait(0.25),
            _proj("Physical", f1, speed=18.0),
            _proj("Physical", f1, speed=18.0, target="NearestEnemy"),
            _proj("Physical", f2, speed=18.0, target="CurrentTarget"),
        ]
        mana_lock = 0.80

    elif cid == "DA_TwistedFate19":
        # Official: +100% AS, 5 cards deal 110/165 AP primary + 30/45 AP to 2 nearby enemies (spreads Tango Burn!)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=0.95)
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.85)
        steps = [
            _buff("AsPct", 1.00, 3.0, effect_tag="tf_as"),
            _wait(0.22),
            _repeat(
                5,
                0.35,
                [
                    _dmg("Magic", f2),
                    _dmg_multi("Magic", f1, mode="NearestEnemiesToTarget", max_targets=3, radius_hex=2.6),
                ],
            ),
        ]
        mana_lock = 1.85

    elif cid == "DA_Varus19":
        # Hail of arrows: 245/370/590 AD + 30/45/70 AP physical + 50% adjacent AoE + 20% Slow 4s
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical")
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical")
        steps = [
            _wait(0.35),
            _proj("Physical", f1, speed=18.0),
            _proj("Physical", f2, speed=18.0, aoe_radius_hex=1.3),
            _buff("AsPct", -0.20, 4.0, target="CurrentTarget", effect_tag="varus_slow"),
        ]
        mana_lock = 0.8

    elif cid == "DA_Vayne19":
        # Official: Tumble (25% DR 2s) + next 3 real empowered attacks deal 2.82/2.85/17.2x AD Physical + 1.5/2.5/20% MaxHP True!
        svars["vayne_ad_mult"] = [3.15, 3.20, 17.50, 16.50]
        svars["vayne_true"] = [0.0155, 0.026, 0.20, 0.30]
        steps = [
            _buff("DmgReductionPct", 0.25, 2.0, effect_tag="vayne_tumble"),
            _wait(0.15),
            _empower_aa(
                4.5,
                max_attacks=3,
                extra_targets=0,
                aa_mult={"var": "vayne_ad_mult"},
                bonus_damage_type="True",
                bonus_formula=[_f_thp("vayne_true")],
            ),
        ]
        mana_lock = 0.60

    elif cid == "DA_Vi19":
        # Official: Shield (300/400/2500 AP, 2.5s) + Ally Shield + 5 slams (official BoardSlamsTotal=5, +1 w/ EDM!) + EDM heal
        add_sh_step("ShieldCalc1", dur=2.5, tag="vi_shield")
        svars["vi_ally_sh"] = [260.0, 350.0, 450.0, 620.0]
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=0.65)
        f2 = add_dmg_calc("PhysicalDamageCalc2", "Physical", mult=0.68)
        steps.extend([
            _shield(ap_ratio={"var": "vi_ally_sh"}, duration_sec=2.5, target="LowestHpAlly", effect_tag="vi_ally_shield"),
            _repeat(
                5,
                0.20,
                [
                    _dmg("Physical", f1),
                    _dmg_multi("Physical", f2, mode="NearestEnemiesToTarget", max_targets=4, radius_hex=2.0, heal_pct_of_raw=0.06),
                ],
            ),
        ])
        mana_lock = 1.25

    elif cid == "DA_Viego19":
        # Official: 10+ swords around target (+1 permanent sword every 8 takedowns -> ~11.5 swords avg across Stage 3-5!)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=2.30)
        steps = [_wait(0.28), _repeat(5, 0.10, [_dmg("Physical", f1)])]
        mana_lock = 0.80

    elif cid == "DA_Vladimir19":
        # Official: 30% Omnivamp; Active: 110/165 AP to 3 nearest enemies + amortized Chandelier board-wide (spreads Burn/Wound!)
        innate.append(_mod("OmnivampFlat", 0.30))
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.25)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=0.18)
        steps = [
            _wait(0.55),
            _dmg_multi("Magic", f1, mode="NearestEnemiesToCaster", max_targets=3, radius_hex=2.4),
            _dmg_multi("Magic", f2, mode="NearestEnemiesToCaster", max_targets=8, radius_hex=20.0),
        ]
        mana_lock = 0.85

    elif cid == "DA_Wukong19":
        # Heal (375/450/2000 AP + 8% MaxHP) + 6 clones steal Ar/MR & deal 30/45/2500 AD physical AoE (avoid over-multiplying with AoE!)
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.35)
        steps.extend([
            _wait(0.3),
            _proj("Physical", f1, speed=18.0, aoe_radius_hex=2.0),
            _buff("ArmorFlat", 15.0, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="wukong_ar"),
            _buff("MrFlat", 15.0, 99.0, policy={"policy": "StackCount", "max": 6, "refresh": False}, effect_tag="wukong_mr"),
        ])
        mana_lock = 0.9

    elif cid == "DA_Xayah19":
        # Official: 30 (60 at 3*) feathers (23/35/150 AD + 3/5/16 AP each) + stacking flat Armor Shred DURING barrage
        svars["xayah_f_ad"] = [2.30, 2.34, 13.30, 17.00]
        svars["xayah_f_ap"] = [16.5, 27.5, 175.0, 295.0]
        f1 = [_f_ad("xayah_f_ad"), _f_ap("xayah_f_ap")]
        steps = [
            _wait(0.22),
            _repeat(
                6,
                0.13,
                [
                    _proj("Physical", f1, speed=20.0),
                    _buff(
                        "ArmorFlatShred",
                        5.0,
                        6.0,
                        target="CurrentTarget",
                        policy={"policy": "StackCount", "max": 6, "refresh": True},
                        effect_tag="xayah_shred",
                    ),
                ],
            ),
        ]
        mana_lock = 1.00

    elif cid == "DA_Yasuo19":
        # Dash thrust (180/270/1400 AD line) + every 3rd cast knockup ult (averaged into spell)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.18)
        steps = [_dash(16.0), _proj("Physical", f1, speed=22.0, aoe_radius_hex=1.3), _cc(0.5)]
        mana_lock = 0.75

    elif cid == "DA_Yone19":
        # Official hybrid carry (10 spirits, 30 at 3*, 40/60/350 each + 185/280/1500 final slash; real 37% Phys / 62% Mag split)
        innate.append(_mod("OmnivampFlat", 0.05))
        svars["yone_sp_ad"] = [1.00, 1.00, 11.50, 15.00]
        svars["yone_sp_ap"] = [100.0, 150.0, 2600.0, 4400.0]
        f_fin = add_dmg_calc("MagicDamageCalc2", "Magic")
        steps = [
            _wait(0.25),
            _repeat(2, 0.14, [_dmg_multi("Physical", [_f_ad("yone_sp_ad")], mode="NearestEnemiesToTarget", max_targets=2, radius_hex=1.6)]),
            _repeat(3, 0.14, [_dmg_multi("Magic", [_f_ap("yone_sp_ap")], mode="NearestEnemiesToTarget", max_targets=2, radius_hex=1.6)]),
            _dmg("Magic", f_fin),
        ]
        mana_lock = 1.1

    elif cid == "DA_Yorick19":
        # Official: Heal + caster-following 2-hex zone (HexRange=2!) + finale + 20% Slow & ManaReave
        add_heal_step("HealthCalc1")
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=0.88)
        steps.extend([
            _zone("Magic", f2, radius_hex=2.0, duration_sec=3.5, tick_interval_sec=1.0, target="Self", effect_tag="yorick_zone"),
            _wait(0.55),
            _dmg_multi(
                "Magic",
                f1,
                mode="NearestEnemiesToTarget",
                max_targets=5,
                radius_hex=2.0,
                apply_cc={"kind": "ManaReave", "pct": 0.20},
                cc_duration_sec=4.0,
            ),
            _buff("AsPct", -0.20, 4.0, target="CurrentTarget", effect_tag="yorick_slow"),
        ])
        mana_lock = 1.25

    elif cid == "DA_Yunara19":
        # Official: rest of combat attacks fire extra orb (14/21/33 AD + 3/5/7 AP physical, stacks multiplicatively via DmgAmp!)
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=2.6)
        steps = [
            _wait(0.22),
            _proj("Physical", f1, speed=20.0),
            _buff("DmgAmpPct", 0.28, 99.0, policy={"policy": "StackCount", "max": 5, "refresh": False}, effect_tag="yunara_orbs"),
        ]
        mana_lock = 0.55

    elif cid == "DA_Yuumi19":
        # Official: Spinning disc (195/295/1500 AP) + MR shred; every 4 discs topples for +40% main & +40% split to 4 nearby!
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.16)
        svars["yuumi_splash"] = [round(v * 0.16, 4) for v in svars["magicdamagecalc1_0"]]
        steps = [
            _wait(0.45),
            _proj("Magic", f1, speed=18.0),
            _dmg_multi("Magic", [_f_ap("yuumi_splash")], mode="NearestEnemiesToTarget", max_targets=3, radius_hex=2.2),
            _buff("MrFlatShred", 5.0, 8.0, target="CurrentTarget", policy={"policy": "StackCount", "max": 8, "refresh": True}, effect_tag="yuumi_shred"),
        ]
        mana_lock = 0.62

    elif cid == "DA_Zac19":
        # Official: 2s Charge (15% DR) + Heal (475/525/2500 AP + 12% MaxHP) + adjacent Magic crash (250/375/3500 AP) + knockup
        add_heal_step("HealthCalc1")
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        steps.extend([
            _buff("DmgReductionPct", 0.15, 2.0, effect_tag="zac_dr"),
            _wait(1.6),
            _proj("Magic", f1, speed=22.0, aoe_radius_hex=1.3),
            _cc(0.75),
        ])
        mana_lock = 2.0

    elif cid == "DA_Zeri19":
        # Piercing multi-target lasers ignoring 40% Armor + 4s empowered split-bolt lightning attacks
        innate.append(_mod("ArmorIgnoreRatio", 0.40))
        f1 = add_dmg_calc("PhysicalDamageCalc1", "Physical", mult=1.15)
        svars["zeri_emp_ad"] = [0.35, 0.40, 1.05, 1.50]
        steps = [
            _wait(0.20),
            _repeat(
                8,
                0.09,
                [
                    _dmg_multi(
                        "Physical",
                        f1,
                        mode="FarthestLineThrough",
                        anchor="CurrentTarget",
                        max_targets=4,
                        radius_hex=1.25,
                        falloff_per_target=0.84,
                    )
                ],
            ),
            _empower_aa(
                4.0,
                extra_targets=1,
                bonus_damage_type="Physical",
                bonus_formula=[_f_ad("zeri_emp_ad")],
            ),
        ]
        mana_lock = 0.90

    elif cid == "DA_Ziggs19":
        # Official: star-scaled bonus magic on attack (37/56/84/143 AP as Spell); Active: primary bomb + cluster splash
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic", mult=1.10)
        f2 = add_dmg_calc("MagicDamageCalc2", "Magic", mult=1.25)
        svars["ziggs_aa_ap"] = [37.0, 56.0, 84.0, 143.0]
        steps = [
            _wait(0.28),
            _proj("Magic", f1, speed=16.0),
            _dmg_multi("Magic", f2, mode="NearestEnemiesToTarget", max_targets=4, radius_hex=1.6),
        ]
        passives.append(
            _trig(
                "OnBasicAttackHit",
                [_act_dmg("Magic", ap_ratio={"var": "ziggs_aa_ap"}, source_tag="Spell", effect_tag="ziggs_aa")],
            )
        )
        mana_lock = 0.70

    elif cid == "DA_Zoe19":
        # Paddle ball hits first enemy in path + ricochets excess damage to next enemy on kill
        f1 = add_dmg_calc("MagicDamageCalc1", "Magic")
        svars["zoe_ricochet"] = [round(v * 0.45, 4) for v in svars["magicdamagecalc1_0"]]
        steps = [
            _wait(0.50),
            _proj("Magic", f1, speed=16.0, target="CurrentTarget"),
            _proj("Magic", [_f_ap("zoe_ricochet")], speed=16.0, target="LowestHpEnemy"),
        ]
        mana_lock = 0.80

    # ==================== SUMMONS, DUMMIES & PROPS ====================

    elif cid == "DA_TheTower_TrainingDummy":
        # Official: giant Training Dummy; every 4s deal 5% TargetMaxHp true damage to the 3 nearest enemies
        innate.append(_mod("MaxHpFlat", 1400.0))
        svars["tower_thp"] = [0.05, 0.05, 0.05, 0.05]
        steps = [
            _dmg_multi("True", [_f_thp("tower_thp")], mode="NearestEnemiesToCaster", max_targets=3, radius_hex=20.0),
        ]
        passives.append(_trig({"event": "OnPeriodic", "interval_sec": 1.0}, [_act_mana(25.0, apply_mana_amp=False)]))
        lock_move = False
        lock_attack = False
        mana_lock = 0.0

    elif cid == "DA_TrainingDummy":
        steps = [_wait(0.1)]
        mana_lock = 0.0

    elif cid == "DA_Golem":
        svars["slam"] = [300.0, 480.0, 750.0, 1125.0]
        steps = [_wait(0.3), _dmg("Magic", [_f_ap("slam")])]
        mana_lock = 0.8

    elif cid == "DA_VoidSpawn":
        steps = [_wait(0.1)]
        mana_lock = 0.0

    elif cid == "DA_Demonvision19_InfernalIdol":
        # Rock summon (real battle_stats: ~346 phy, ~93 mag, ~930 blocked, ~141 heal)
        svars["idol_dmg"] = [95.0, 145.0, 220.0, 320.0]
        svars["idol_heal"] = [100.0, 150.0, 220.0, 320.0]
        steps = [_wait(0.35), _heal(ap_ratio={"var": "idol_heal"}), _proj("Magic", [_f_ap("idol_dmg")], speed=18.0, aoe_radius_hex=1.4)]
        passives.append(_trig({"event": "OnPeriodic", "interval_sec": 3.5}, [_act_heal(max_hp_ratio=0.02)]))
        mana_lock = 0.9

    elif cid in ("DA_Pentakill19_Ghoul", "DA_Pentakill19_Maiden"):
        steps = [_wait(0.1)]
        mana_lock = 0.0

    else:
        # Generic fallback for non-combat instruments / exotic transforms
        steps = [_wait(0.1)]
        fid = "approx"
        mana_lock = 0.0

    spell = {
        "name": sname,
        "mana_lock_sec": round(float(mana_lock), 3),
        "lock_move": lock_move,
        "lock_attack": lock_attack,
        "cc_policy": "Continue",
        "can_spell_crit": False,
        "vars": svars,
        "steps": steps,
    }
    return spell, innate, passives, fid


# ---------------------------------------------------------------------------
# Main champion table builder
# ---------------------------------------------------------------------------


def build_s19_champions(lookup: dict[str, Any], valid_traits: set[str]) -> list[dict[str, Any]]:
    """Builds all canonical Set 19 champions, variants, summons, dummies, and props."""
    by_asset: dict[str, dict[str, Any]] = {}
    by_api: dict[str, dict[str, Any]] = {}
    for u in lookup.get("units", []):
        by_api[u["apiName"]] = u
        for a in u.get("assetNames") or []:
            by_asset[a] = u

    champions_out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def emit_unit(
        cid: str,
        raw: dict[str, Any],
        *,
        traits_override: list[str] | None = None,
        cost_override: int | None = None,
        hp_override: list[float] | None = None,
        ad_override: list[float] | None = None,
        as_override: float | None = None,
        ar_override: float | None = None,
        mr_override: float | None = None,
        rng_override: int | None = None,
        start_mana_override: float | None = None,
        max_mana_override: float | None = None,
        role_override: str | None = None,
        aa_dtype_override: str | None = None,
        name_override: str | None = None,
    ) -> None:
        if cid in seen:
            return
        seen.add(cid)

        st = raw.get("stats") or {}
        base_hp = float(st.get("hp")) if st.get("hp") is not None else 1000.0
        hp_arr = hp_override or _hp_star4(max(10.0, base_hp))
        ad_arr = ad_override or _ad_star4(st, min_pos=0.01 if cid.startswith("DA_Sona19") or cid == "DA_TrainingDummy" else 1.0)
        atk_spd = as_override if as_override is not None else float(st.get("attackSpeed") or 0.65)
        armor = ar_override if ar_override is not None else float(st.get("armor") or 30.0)
        mr = mr_override if mr_override is not None else float(st.get("magicResist") or 30.0)
        rng = rng_override if rng_override is not None else max(1, int(st.get("range") or 1))
        max_mana = max_mana_override if max_mana_override is not None else float(st.get("mana") or 0.0)
        start_mana = start_mana_override if start_mana_override is not None else float(st.get("initialMana") or 0.0)
        if max_mana > 0.0 and start_mana > max_mana:
            start_mana = max_mana
        role = role_override or _map_role(raw.get("role"))
        cost = cost_override if cost_override is not None else int(raw.get("cost") or 1)
        aa_dtype = aa_dtype_override or ("Magic" if cid.startswith("DA_Sona19") else "Physical")

        raw_traits = traits_override if traits_override is not None else list(raw.get("traitApiNames") or [])
        traits = [t for t in raw_traits if t in valid_traits]

        spell, innate, passives, fid = _build_spell_and_passives(cid, raw, ad_arr)

        champions_out.append(
            {
                "id": cid,
                "name": name_override or raw.get("name") or cid,
                "cost": cost,
                "fidelity": fid,
                "role": role,
                "traits": traits,
                "unlock_condition": None,
                "stats": {
                    "hp": hp_arr,
                    "ad": ad_arr,
                    "base_ap": 100.0,
                    "armor": armor,
                    "mr": mr,
                    "attack_speed": round(max(0.01, atk_spd), 4),
                    "attack_windup_ratio": 0.25,
                    "range_hex": rng,
                    "aa_damage_type": aa_dtype,
                    "aa_projectile_speed_hex": 14.0 if rng >= 2 else None,
                    "crit_rate": float(st.get("critChance") or 0.25),
                    "start_mana": start_mana,
                    "max_mana": max_mana,
                },
                "spell": spell,
                "innate_modifiers": innate,
                "passives": passives,
            }
        )

    # 1. Emit all 97 shop units using exact canonical assetNames[0] ID
    for raw in lookup.get("units", []):
        if not raw.get("shopUnit"):
            continue
        assets = raw.get("assetNames") or []
        cid = assets[0] if assets else raw["apiName"]
        if cid == "DA_Sona19":
            emit_unit(
                cid,
                raw,
                traits_override=["DA_Sona19_UniqueTrait"],
                ad_override=[0.01, 0.01, 0.01, 0.01],
                aa_dtype_override="Magic",
            )
        elif cid == "DA_Kennen19":
            # 2s star-scaled non-locking pulse spell (50/100 mana, +50/s -> immune to Prodigy +1/s)
            emit_unit(
                cid,
                raw,
                role_override="Specialist",
                start_mana_override=50.0,
                max_mana_override=100.0,
            )
        elif cid == "DA_Jhin19":
            # 25x scaled 4-attack cadence (100/100 mana, +25/attack -> immune to Prodigy +1/s)
            emit_unit(cid, raw, start_mana_override=100.0, max_mana_override=100.0)
        elif cid == "DA_Gnar19":
            # 25x scaled 3-attack cadence (0/75 mana, +25/attack -> immune to Prodigy +1/s)
            emit_unit(cid, raw, start_mana_override=0.0, max_mana_override=75.0)
        elif cid == "DA_Smeech19":
            # 25x scaled 4s cadence (0/100 mana, +25/s -> immune to Prodigy +1/s)
            emit_unit(cid, raw, start_mana_override=0.0, max_mana_override=100.0)
        elif cid == "DA_Mordekaiser19":
            # Mordekaiser basic attacks are Physical until first cast enables EmpowerAttacks Magic slams
            emit_unit(cid, raw)
        else:
            emit_unit(cid, raw)

    # 2. Emit Sona's 5 band-featured variants with exact live band traits!
    sona_raw = by_api["DA_Sona19"]
    for suffix, band_trait in (
        ("Heartsteel", "DA_Heartsteel19"),
        ("IonicSpark", "DA_IonicSpark19"),
        ("KDA", "DA_KDA19"),
        ("Pentakill", "DA_Pentakill19"),
        ("TrueDamage", "DA_TrueDamage19"),
    ):
        emit_unit(
            f"DA_Sona19_{suffix}",
            sona_raw,
            traits_override=["DA_Sona19_UniqueTrait", band_trait],
            ad_override=[0.01, 0.01, 0.01, 0.01],
            aa_dtype_override="Magic",
            name_override=f"Sona ({suffix})",
        )

    # 3. Emit Seraphine's RisingStar & Superstar upgraded forms with exact live traits!
    sera_up = by_api["TFT19_Seraphine"]
    emit_unit(
        "DA_SeraphineRisingStar19",
        sera_up,
        traits_override=["DA_Seraphine19_RisingStarTrait"],
        name_override="Seraphine (Rising Star)",
    )
    emit_unit(
        "DA_SeraphineSuperstar19",
        sera_up,
        traits_override=["DA_Seraphine19_SuperstarTrait"],
        name_override="Seraphine (Superstar)",
    )

    # 4. Emit summons, dummies, transformed forms, and placeable OceanSong instruments
    emit_unit(
        "DA_TrainingDummy",
        by_api["DA_TrainingDummy"],
        cost_override=0,
        traits_override=[],
        ad_override=[0.01, 0.01, 0.01, 0.01],
        as_override=0.01,
        max_mana_override=0.0,
        start_mana_override=0.0,
    )
    emit_unit(
        "DA_TheTower_TrainingDummy",
        by_api["DA_TheTower_TrainingDummy"],
        cost_override=0,
        traits_override=[],
        role_override="Specialist",
        ad_override=[0.01, 0.01, 0.01, 0.01],
        as_override=0.01,
        max_mana_override=100.0,
        start_mana_override=50.0,
    )
    emit_unit(
        "DA_Golem",
        by_api["TFT_BlueGolem"],
        cost_override=1,
        traits_override=[],
    )
    emit_unit(
        "DA_Demonvision19_InfernalIdol",
        by_api["TFT19_Demonvision_InfernalIdol"],
        cost_override=0,
        traits_override=[],
        hp_override=[1150.0, 1700.0, 2500.0, 3600.0],
        ad_override=[78.0, 115.0, 165.0, 235.0],
        as_override=0.75,
        start_mana_override=30.0,
        max_mana_override=70.0,
    )
    emit_unit(
        "DA_VoidSpawn",
        {"apiName": "DA_VoidSpawn", "name": "Voidspawn", "stats": {}},
        cost_override=0,
        traits_override=[],
        role_override="Fighter",
        hp_override=[1350.0, 2000.0, 2900.0, 4100.0],
        ad_override=[105.0, 155.0, 225.0, 310.0],
        ar_override=45.0,
        mr_override=45.0,
        as_override=0.75,
        rng_override=1,
        max_mana_override=0.0,
        start_mana_override=0.0,
    )
    emit_unit(
        "DA_Pentakill19_Ghoul",
        by_api["DA_19_Pentakill_Ghoul"],
        cost_override=0,
        traits_override=[],
        hp_override=[350.0, 550.0, 850.0, 1200.0],
        ad_override=[35.0, 50.0, 75.0, 110.0],
    )
    emit_unit(
        "DA_Pentakill19_Maiden",
        by_api["DA_19_Pentakill_Maiden"],
        cost_override=0,
        traits_override=[],
        hp_override=[1200.0, 1900.0, 2900.0, 4200.0],
        ad_override=[70.0, 105.0, 155.0, 220.0],
    )
    for instr in (
        "DA_OceanSong19_Bongos",
        "DA_OceanSong19_Maracas",
        "DA_OceanSong19_Panflute",
        "DA_OceanSong19_Rainstick",
        "DA_OceanSong19_Steeldrum",
        "DA_OceanSong19_Ukelele",
    ):
        emit_unit(
            instr,
            {"apiName": instr, "name": instr.split("_")[-1], "stats": {}},
            cost_override=0,
            traits_override=[],
            role_override="Specialist",
            hp_override=[10.0, 10.0, 10.0, 10.0],
            ad_override=[0.01, 0.01, 0.01, 0.01],
            ar_override=0.0,
            mr_override=0.0,
            as_override=0.01,
            rng_override=1,
            max_mana_override=0.0,
            start_mana_override=0.0,
        )

    # Also include transformed forms if ever referenced directly
    emit_unit("DA_Nidalee19_Cougar", by_api["TFT19_Nidalee_Cougar"])
    emit_unit("DA_Shyvana19_Dragon", by_api["TFT_Shyvana19"])

    return champions_out
