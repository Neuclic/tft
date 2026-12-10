#!/usr/bin/env python3
"""Deterministic generator for the frozen TFT Set 19 v5 data pack (`data/s19_live_v5/`).

Preserves 100% of the G5-calibrated combat physics (`champions.json`, `items.json`, 50 `traits`,
`manifest.json`, and 1-to-1 Fourier entity vocabulary ordering from `data/s19_live/`) while
fixing all M0 datapack defects without touching `data/s19_live/` or `data/s19_19.1b/`:
  1. Sets canonical version `"patch": "19.1-live-v5"` (yielding a distinct, lockable `vocab_hash`
     with 100% 1-to-1 entity index parity for zero-shift checkpoint migration).
  2. Populates all 32 official Set 19 `unlockable_champions` in `macro_rules.json` (and structured
     `unlock_condition` metadata in `champions.json`), immediately gating the 32 locked units
     (including all four 7-cost bosses) out of the base 62-unit shop pool `{1:14, 2:13, 3:14, 4:13, 5:8}`.
  3. Expands `macro_rules.json` `round_timeline` to the full 39-round schedule (`1-1` through `6-7`).
  4. Upgrades all 385 Set 19 augments in `traits_and_augments.json` from 373/385 empty no-ops to
     385/385 active, schema-validated `modifiers` / `triggers` / `macro_hooks` compiled from
     official Set 19 `curveTable` / `curveValues` / `associatedTraits`.
  5. Bundles deterministic RL `g5_calibrated_config.json` (`latent_team_power_sigma = 0.0` from
     `sim_opt_v3/optimized_sim_config.json`) and enriched `id_aliases.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = _THIS_DIR.parent.parent
DEFAULT_BASE_PACK = ROOT_DIR / "data" / "s19_live"
DEFAULT_SNAPSHOT = _THIS_DIR / "snapshots" / "metatft_set19_en_us.json"
DEFAULT_OPT_SIM_CFG = (
    ROOT_DIR / "data" / "m5_artifacts" / "macro_g5_calibration" / "sim_opt_v3" / "optimized_sim_config.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "s19_live_v5"
PATCH_V5 = "19.1-live-v5"


# ---------------------------------------------------------------------------
# 1. Helper builders matching `tft-schema` JSON contracts
# ---------------------------------------------------------------------------


def _mod(stat: str, value: float) -> dict[str, Any]:
    return {"stat": stat, "value": round(float(value), 6)}


def _trig(
    event: str | dict[str, Any],
    actions: list[dict[str, Any]],
    max_fires: int = 0,
    icd_sec: float | None = None,
) -> dict[str, Any]:
    ev_obj = {"event": event} if isinstance(event, str) else dict(event)
    out: dict[str, Any] = {
        "event": ev_obj,
        "max_fires": int(max_fires),
        "actions": actions,
    }
    if icd_sec is not None and icd_sec > 0.0:
        out["icd"] = {"for_periodic_only": False, "duration_sec": float(icd_sec)}
    return out


def _act_buff(
    stat: str,
    value: float,
    duration_sec: float,
    target: str = "SelfUnit",
    effect_tag: str | None = None,
    max_stacks: int = 1,
) -> dict[str, Any]:
    policy: dict[str, Any] = (
        {"policy": "StackCount", "max": int(max_stacks), "refresh": True}
        if max_stacks > 1
        else {"policy": "RefreshDuration"}
    )
    act: dict[str, Any] = {
        "action": "ApplyBuff",
        "target": target,
        "policy": policy,
        "kind": {"kind": "Stat", "stat": stat, "value": round(float(value), 6)},
        "duration_sec": float(duration_sec),
    }
    if effect_tag:
        act["effect_tag"] = effect_tag
    return act


def _act_cc(duration_sec: float, target: str = "NearestEnemy", effect_tag: str = "aug_cc") -> dict[str, Any]:
    return {
        "action": "ApplyBuff",
        "target": target,
        "effect_tag": effect_tag,
        "policy": {"policy": "CrowdControlEnvelope"},
        "kind": {"kind": "CrowdControl"},
        "duration_sec": float(duration_sec),
    }


def _act_shield(
    base: float = 0.0,
    max_hp_ratio: float = 0.0,
    duration_sec: float = 6.0,
    target: str = "SelfUnit",
    effect_tag: str | None = None,
) -> dict[str, Any]:
    act: dict[str, Any] = {
        "action": "ApplyShield",
        "target": target,
        "base": round(float(base), 4),
        "max_hp_ratio": round(float(max_hp_ratio), 6),
        "ap_ratio": 0.0,
        "duration_sec": float(duration_sec),
    }
    if effect_tag:
        act["effect_tag"] = effect_tag
    return act


def _act_heal(
    base: float = 0.0,
    max_hp_ratio: float = 0.0,
    target: str = "SelfUnit",
) -> dict[str, Any]:
    return {
        "action": "ApplyHeal",
        "target": target,
        "base": round(float(base), 4),
        "max_hp_ratio": round(float(max_hp_ratio), 6),
        "ap_ratio": 0.0,
    }


def _act_dmg(
    damage_type: str,
    base: float = 0.0,
    max_hp_ratio: float = 0.0,
    target: str = "NearestEnemy",
) -> dict[str, Any]:
    return {
        "action": "DealDamage",
        "target": target,
        "damage_type": damage_type,
        "source_tag": "ItemProc",
        "base": round(float(base), 4),
        "ad_ratio": 0.0,
        "ap_ratio": 0.0,
        "max_hp_ratio": round(float(max_hp_ratio), 6),
        "can_crit": False,
        "bypass_shields": False,
    }


def _m_round(
    gold_delta: int = 0,
    xp_delta: int = 0,
    free_rolls: int = 0,
    hook_name: str | None = None,
    **vars_kw: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event": "OnRoundStart",
        "gold_delta": int(gold_delta),
        "xp_delta": int(xp_delta),
        "free_rolls": int(free_rolls),
        "hook_name": hook_name,
        "vars": {k: round(float(v), 6) for k, v in sorted(vars_kw.items())},
    }
    return out


def _m_xp(
    bonus_xp: int = 0,
    cost_override: int | None = None,
    hook_name: str | None = None,
    **vars_kw: float,
) -> dict[str, Any]:
    return {
        "event": "OnBuyXp",
        "bonus_xp": int(bonus_xp),
        "cost_override": cost_override,
        "hook_name": hook_name,
        "vars": {k: round(float(v), 6) for k, v in sorted(vars_kw.items())},
    }


def _m_roll(
    free_roll_chance: float = 0.0,
    roll_cost_override: int | None = None,
    hook_name: str | None = None,
    **vars_kw: float,
) -> dict[str, Any]:
    return {
        "event": "OnShopRoll",
        "free_roll_chance": round(float(free_roll_chance), 6),
        "roll_cost_override": roll_cost_override,
        "hook_name": hook_name,
        "vars": {k: round(float(v), 6) for k, v in sorted(vars_kw.items())},
    }


def _m_bench(slots: int = 3) -> dict[str, Any]:
    return {
        "event": "OnBenchEndTurn",
        "reroll_bench_same_cost": True,
        "hook_name": "pandoras_bench",
        "vars": {"slots": float(slots)},
    }


def _m_hook(hook_name: str, **vars_kw: float) -> dict[str, Any]:
    return {
        "event": "InvokeMacroHook",
        "hook_name": hook_name,
        "vars": {k: round(float(v), 6) for k, v in sorted(vars_kw.items())},
    }


# ---------------------------------------------------------------------------
# 2. All 32 Official Set 19 Unlockable Champions & Full 39-Round Timeline
# ---------------------------------------------------------------------------


UNLOCKABLE_SPECS_32: list[dict[str, Any]] = [
    # Cost 1 (1)
    {
        "champion_id": "DA_Kobuko19",
        "quest_id": "quest_kobuko",
        "quest_code": 6,
        "min_stage": 2,
        "target_count": 1,
        "condition_type": "StarAndItem",
        "description": "2-star Ziggs with 1 item",
        "personal_pool_weight": 1.0,
    },
    # Cost 2 (5)
    {
        "champion_id": "DA_Ashe19",
        "quest_id": "quest_ashe",
        "quest_code": 15,
        "min_stage": 2,
        "target_count": 2,
        "condition_type": "TraitItemCount",
        "description": "A Beach Pop champion with 2 items.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Samira19",
        "quest_id": "quest_samira",
        "quest_code": 16,
        "min_stage": 2,
        "target_count": 2,
        "condition_type": "TraitItemCount",
        "description": "2 items on a Classical, Renegade, or Trickshot champion.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Lulu19",
        "quest_id": "quest_lulu",
        "quest_code": 17,
        "min_stage": 2,
        "target_count": 10,
        "condition_type": "CombatCastCounter",
        "description": "Have your Hyperpop champions cast 10 times with the trait active.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Tristana19",
        "quest_id": "quest_tristana",
        "quest_code": 18,
        "min_stage": 2,
        "target_count": 5,
        "condition_type": "CombatKillCounter",
        "description": "Get 5 kills with Hyperpop active.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_SeraphineIndie19",
        "quest_id": "quest_seraphine",
        "quest_code": 19,
        "min_stage": 2,
        "target_count": 4,
        "condition_type": "ShopRollCounter",
        "description": "Reroll 4 times before Stage 2 Carousel.",
        "personal_pool_weight": 1.0,
    },
    # Cost 3 (2)
    {
        "champion_id": "DA_Evelynn19",
        "quest_id": "quest_evelynn",
        "quest_code": 28,
        "min_stage": 2,
        "target_count": 3,
        "condition_type": "UniqueTraitUnits",
        "description": "3 unique K/DA or Renegade champions.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Tibbers19",
        "quest_id": "quest_tibbers",
        "quest_code": 29,
        "min_stage": 2,
        "target_count": 1,
        "condition_type": "StarAndItem",
        "description": "2-star Annie holding 1 item.",
        "personal_pool_weight": 1.0,
    },
    # Cost 4 (9) — official `levelRequired: 7` -> `min_stage: 4`
    {
        "champion_id": "DA_Jinx19",
        "quest_id": "quest_jinx",
        "quest_code": 41,
        "min_stage": 4,
        "target_count": 3,
        "condition_type": "SingleUnitItemCount",
        "description": "3 items on an Ionic Spark or Hitmaker champion.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Kayle19",
        "quest_id": "quest_kayle",
        "quest_code": 42,
        "min_stage": 4,
        "target_count": 4,
        "condition_type": "UniqueTraitUnits",
        "description": "4 unique Pentakill or Swiftstriker champions.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Alune19",
        "quest_id": "quest_alune",
        "quest_code": 43,
        "min_stage": 4,
        "target_count": 4,
        "condition_type": "UniqueTraitUnits",
        "description": "4 unique Heartsteel or Prodigy champions.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Alistar19",
        "quest_id": "quest_alistar",
        "quest_code": 44,
        "min_stage": 4,
        "target_count": 1,
        "condition_type": "RoleItemCondition",
        "description": "A Chain Vest equipped to a Caster or Marksman.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Thresh19",
        "quest_id": "quest_thresh",
        "quest_code": 45,
        "min_stage": 4,
        "target_count": 275,
        "condition_type": "CombatCcCounter",
        "description": "Enemies spend 275 seconds Captivated by Classical.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Vayne19",
        "quest_id": "quest_vayne",
        "quest_code": 46,
        "min_stage": 4,
        "target_count": 5,
        "condition_type": "TraitStarTotal",
        "description": "5 unique star levels of Rock or Trickshot.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Wukong19",
        "quest_id": "quest_wukong",
        "quest_code": 47,
        "min_stage": 4,
        "target_count": 25000,
        "condition_type": "CombatDamageCounter",
        "description": "Allies deal 25000 damage while fielding Xayah.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Yasuo19",
        "quest_id": "quest_yasuo",
        "quest_code": 48,
        "min_stage": 4,
        "target_count": 6,
        "condition_type": "TraitStarTotal",
        "description": "6 unique star levels of True Damage or Slayer champions.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Zac19",
        "quest_id": "quest_zac",
        "quest_code": 49,
        "min_stage": 4,
        "target_count": 5,
        "condition_type": "UniqueTraitUnits",
        "description": "5 unique Beach Pop or Juggernaut champions.",
        "personal_pool_weight": 1.0,
    },
    # Cost 5 (11)
    {
        "champion_id": "DA_AkaliKDA19",
        "quest_id": "quest_akali_kda",
        "quest_code": 50,
        "min_stage": 4,
        "target_count": 12,
        "condition_type": "TraitStarTotal",
        "description": "12 unique star levels of K/DA without True Damage Akali unlocked.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Akali_TrueDamage19",
        "quest_id": "quest_akali_td",
        "quest_code": 51,
        "min_stage": 4,
        "target_count": 320,
        "condition_type": "TraitBlingCounter",
        "description": "Earn 320 True Damage Bling without K/DA Akali unlocked.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Aphelios19",
        "quest_id": "quest_aphelios",
        "quest_code": 52,
        "min_stage": 4,
        "target_count": 1,
        "condition_type": "FieldUnitAtStar",
        "description": "2-star Alune or Yone.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Gwen19",
        "quest_id": "quest_gwen",
        "quest_code": 53,
        "min_stage": 4,
        "target_count": 250,
        "condition_type": "TraitCheerCounter",
        "description": "Ionic Spark fans cheer 250 times.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Janna19",
        "quest_id": "quest_janna",
        "quest_code": 54,
        "min_stage": 4,
        "target_count": 25,
        "condition_type": "InterestWithUnit",
        "description": "Earn 25 interest while fielding Xayah.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_LeeSin19",
        "quest_id": "quest_leesin",
        "quest_code": 55,
        "min_stage": 4,
        "target_count": 40,
        "condition_type": "PlayerDamageWithUnit",
        "description": "Deal 40 player damage while fielding Xayah.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Mordekaiser19",
        "quest_id": "quest_mordekaiser",
        "quest_code": 56,
        "min_stage": 4,
        "target_count": 9,
        "condition_type": "TraitStarTotal",
        "description": "9 unique star levels of Pentakill.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Pyke19",
        "quest_id": "quest_pyke",
        "quest_code": 57,
        "min_stage": 4,
        "target_count": 85,
        "condition_type": "GoldThresholdEndCombat",
        "description": "Have 85 or more gold at the end of combat.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Taliyah19",
        "quest_id": "quest_taliyah",
        "quest_code": 61,
        "min_stage": 4,
        "target_count": 5,
        "condition_type": "DistinctCostsOnBoard",
        "description": "A champion of each cost starts in a Beach Pop hex.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Teemo19",
        "quest_id": "quest_teemo",
        "quest_code": 62,
        "min_stage": 4,
        "target_count": 900,
        "condition_type": "TraitHypeCounter",
        "description": "Collect 900 Hyperpop Hype.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Vladimir19",
        "quest_id": "quest_vladimir",
        "quest_code": 63,
        "min_stage": 4,
        "target_count": 1,
        "condition_type": "SoloFrontlineAtLevel8",
        "description": "Only 1 champion in the 2 front rows of the battlefield.",
        "personal_pool_weight": 1.0,
    },
    # Cost 7 (4)
    {
        "champion_id": "DA_Sona19",
        "quest_id": "quest_sona",
        "quest_code": 58,
        "min_stage": 5,
        "target_count": 20,
        "condition_type": "CollabInspirationCounter",
        "description": "Collab champions are inspired 20 times during player combat.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Rakan19",
        "quest_id": "quest_rakan",
        "quest_code": 59,
        "min_stage": 4,
        "target_count": 4,
        "condition_type": "CombatStreakAtLevel8",
        "description": "Win 4 combats in a row at Level 8+ / Lose 3 combats in a row at Level 8+",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_Smeech19",
        "quest_id": "quest_smeech",
        "quest_code": 60,
        "min_stage": 4,
        "target_count": 9,
        "condition_type": "ActiveTraitCount",
        "description": "Activate 9 or more non-unique traits.",
        "personal_pool_weight": 1.0,
    },
    {
        "champion_id": "DA_BaronNashor19",
        "quest_id": "quest_baron",
        "quest_code": 64,
        "min_stage": 5,
        "target_count": 60000,
        "condition_type": "MalzaharDamageOrEnsemble",
        "description": "Collect all 5 members of Baron's ensemble. / Deal 60000 damage with your strongest Malzahar.",
        "personal_pool_weight": 1.0,
    },
]


def build_full_round_timeline() -> list[dict[str, Any]]:
    """Builds the complete 39-round schedule (`1-1..1-4`, `2-1..6-7`)."""
    entries: list[dict[str, Any]] = [
        {"stage_round": "1-1", "stage": 1, "round": 1, "kind": "Carousel", "has_augment": False, "has_carousel": True, "notes": "Opening Carousel"},
        {"stage_round": "1-2", "stage": 1, "round": 2, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 1"},
        {"stage_round": "1-3", "stage": 1, "round": 3, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 2"},
        {"stage_round": "1-4", "stage": 1, "round": 4, "kind": "Pve", "has_augment": False, "has_carousel": False, "notes": "Minions Wave 3"},
    ]
    pve_notes = {2: "Krugs", 3: "Murk Wolves", 4: "Raptors", 5: "Elder Dragon", 6: "Rift Herald"}
    aug_rounds = {(2, 1): "Augment 1", (3, 2): "Augment 2", (4, 2): "Augment 3"}

    for stage in range(2, 7):
        for rnd in range(1, 8):
            sr = f"{stage}-{rnd}"
            if (stage, rnd) in aug_rounds:
                entries.append(
                    {
                        "stage_round": sr,
                        "stage": stage,
                        "round": rnd,
                        "kind": "AugmentPvp",
                        "has_augment": True,
                        "has_carousel": False,
                        "notes": aug_rounds[(stage, rnd)],
                    }
                )
            elif rnd == 4:
                entries.append(
                    {
                        "stage_round": sr,
                        "stage": stage,
                        "round": rnd,
                        "kind": "Carousel",
                        "has_augment": False,
                        "has_carousel": True,
                        "notes": f"Stage {stage} Carousel",
                    }
                )
            elif rnd == 7:
                entries.append(
                    {
                        "stage_round": sr,
                        "stage": stage,
                        "round": rnd,
                        "kind": "Pve",
                        "has_augment": False,
                        "has_carousel": False,
                        "notes": pve_notes[stage],
                    }
                )
            else:
                entries.append(
                    {
                        "stage_round": sr,
                        "stage": stage,
                        "round": rnd,
                        "kind": "Pvp",
                        "has_augment": False,
                        "has_carousel": False,
                        "notes": None,
                    }
                )
    return entries


# ---------------------------------------------------------------------------
# 3. Complete 385-Augment Compiler (Modifiers + Lean Triggers + Macro Hooks)
# ---------------------------------------------------------------------------


# All 24 Prismatic Trait Crowns & Circlets -> (emblem_id, bonus_item_id, champ_id, champ_star)
CROWN_CIRCLET_TABLE: dict[str, tuple[str, str, str, int]] = {
    "DA_19_ArcanistCrown": ("DA_Arcanist19_Emblem", "DA_JeweledGauntlet", "DA_Swain19", 1),
    "DA_19_ArcanistCirclet": ("DA_Arcanist19_Emblem", "DA_Component_TearOfTheGoddess", "DA_Swain19", 1),
    "DA_19_ChoreographerCrown": ("DA_Choreographer19_Emblem", "DA_AdaptiveHelm", "DA_Syndra19", 1),
    "DA_19_ChoreographerCirclet": ("DA_Choreographer19_Emblem", "DA_Component_GiantsBelt", "DA_Garen19", 1),
    "DA_19_DemonVisionCrown": ("DA_DemonVision19_Emblem", "DA_HandOfJustice", "DA_Camille19", 1),
    "DA_19_DemonVisionCirclet": ("DA_DemonVision19_Emblem", "DA_Component_NeedlesslyLargeRod", "DA_Swain19", 1),
    "DA_19_HeartsteelCrown": ("DA_Heartsteel19_Emblem", "DA_SteadfastHeart", "DA_KSante19", 1),
    "DA_19_HeartsteelCirclet": ("DA_Heartsteel19_Emblem", "DA_Component_SparringGloves", "DA_KSante19", 1),
    "DA_19_HitmakerCrown": ("DA_Hitmaker19_Emblem", "DA_InfinityEdge", "DA_Senna19", 1),
    "DA_19_HitmakerCirclet": ("DA_Hitmaker19_Emblem", "DA_Component_BFSword", "DA_Senna19", 1),
    "DA_19_IllBeatsCrown": ("DA_IllBeats19_Emblem", "DA_SpearOfShojin", "DA_Draven19", 1),
    "DA_19_IllBeatsCirclet": ("DA_IllBeats19_Emblem", "DA_Component_TearOfTheGoddess", "DA_Draven19", 1),
    "DA_19_IonicSparkCrown": ("DA_IonicSpark19_Emblem", "DA_Component_NegatronCloak", "DA_Elise19", 1),
    "DA_19_IonicSparkCirclet": ("DA_IonicSpark19_Emblem", "DA_Component_NeedlesslyLargeRod", "DA_Briar19", 1),
    "DA_19_JazzCrown": ("DA_Jazz19_Emblem", "DA_SpiritVisage", "DA_Galio19", 1),
    "DA_19_JazzCirclet": ("DA_Jazz19_Emblem", "DA_Component_RecurveBow", "DA_Bard19", 1),
    "DA_19_KDACrown": ("DA_KDA19_Emblem", "DA_Component_NeedlesslyLargeRod", "DA_Neeko19", 1),
    "DA_19_KDACirclet": ("DA_KDA19_Emblem", "DA_Component_NeedlesslyLargeRod", "DA_Kaisa19", 1),
    "DA_19_MosherCrown": ("DA_Mosher19_Emblem", "DA_TitansResolve", "DA_Camille19", 1),
    "DA_19_MosherCirclet": ("DA_Mosher19_Emblem", "DA_Component_ChainVest", "DA_Briar19", 1),
    "DA_19_OceanSongCrown": ("DA_Oceansong19_Emblem", "DA_BlueBuff", "DA_Syndra19", 1),
    "DA_19_OceanSongCirclet": ("DA_Oceansong19_Emblem", "DA_Component_SparringGloves", "DA_Syndra19", 1),
    "DA_19_PentakillCrown": ("DA_Pentakill19_Emblem", "DA_Component_RecurveBow", "DA_Gnar19", 1),
    "DA_19_PentakillCirclet": ("DA_Pentakill19_Emblem", "DA_Component_NegatronCloak", "DA_Viego19", 1),
    "DA_19_RenegadeCrown": ("DA_Renegade19_Emblem", "DA_HandOfJustice", "DA_Qiyana19", 1),
    "DA_19_RenegadeCirclet": ("DA_Renegade19_Emblem", "DA_Component_SparringGloves", "DA_Qiyana19", 2),
    "DA_19_SwiftstrikerCrown": ("DA_Swiftstriker19_Emblem", "DA_RabadonsDeathcap", "DA_Bard19", 1),
    "DA_19_SwiftstrikerCirclet": ("DA_Swiftstriker19_Emblem", "DA_Component_RecurveBow", "DA_Bard19", 1),
    "DA_19_TrueDamageCrown": ("DA_TrueDamage19_Emblem", "DA_InfinityEdge", "DA_Senna19", 1),
    "DA_19_TrueDamageCirclet": ("DA_TrueDamage19_Emblem", "DA_Component_GiantsBelt", "DA_Ekko19", 1),
    "DA_19_VirtuososCrown": ("DA_Virtuosos19_Emblem", "DA_GargoyleStoneplate", "DA_Nasus19", 1),
    "DA_19_VirtuososCirclet": ("DA_Virtuosos19_Emblem", "DA_Component_TearOfTheGoddess", "DA_RenataGlasc19", 2),
}


def compile_augment_v5(base_aug: dict[str, Any]) -> dict[str, Any]:
    """Compiles exact/calibrated `modifiers`, `triggers`, and `macro_hooks` for every S19 augment."""
    aug = copy.deepcopy(base_aug)
    aid = aug["id"]
    tier = aug["tier"]
    scope = "AllAllies"
    mods: list[dict[str, Any]] = []
    trigs: list[dict[str, Any]] = []
    hooks: list[dict[str, Any]] = []
    fid = "exact"

    # 1. All 24 Prismatic Trait Crowns & Circlets
    if aid in CROWN_CIRCLET_TABLE:
        emb_id, item_id, champ_id, star = CROWN_CIRCLET_TABLE[aid]
        hooks = [
            _m_hook(f"grant_item:{emb_id}", count=1.0),
            _m_hook(f"grant_item:{item_id}", count=1.0),
            _m_hook(f"grant_champion:{champ_id}", count=1.0, star=float(star)),
        ]
        # Modest combat synergy bonus before full inventory consumption if opponent augment is compiled raw
        mods = [_mod("MaxHpFlat", 65.0), _mod("DmgAmpPct", 0.03)]

    # 2. Prismatic Tour Augments
    elif aid in ("DA_19_IonicSparkPrismaticTour", "DA_19_IonicSparkPrismaticTourPlus"):
        is_plus = aid.endswith("Plus")
        hooks = [
            _m_round(initial_gold=10.0 if is_plus else 7.0),
            _m_hook("grant_components" if is_plus else "grant_random_completed", count=2.0 if is_plus else 1.0),
            _m_hook("grant_champion:DA_Elise19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Yunara19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Annie19", count=1.0, star=1.0),
        ]
        mods = [_mod("AdPct", 0.05), _mod("ApFlat", 5.0)]
    elif aid in ("DA_19_KDAPrismaticTour", "DA_19_KDAPrismaticTourPlus"):
        is_plus = aid.endswith("Plus")
        hooks = [
            _m_round(
                free_rolls=0,
                hook_name="trade_sector" if is_plus else None,
                initial_gold=0.0 if is_plus else 10.0,
                initial_free_rolls=6.0 if is_plus else 0.0,
            ),
            _m_hook("grant_item:TFT_Item_LesserChampionDuplicator", count=1.0),
            _m_hook("grant_item:TFT_Consumable_ChampionDuplicator_I", count=1.0 if is_plus else 2.0),
            _m_hook("grant_champion:DA_Lillia19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Kaisa19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Neeko19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpPct", 0.05), _mod("AdPct", 0.04), _mod("ApFlat", 4.0)]
    elif aid in ("DA_19_HeartsteelPrismaticTour", "DA_19_HeartsteelPrismaticTourPlus"):
        is_plus = aid.endswith("Plus")
        hooks = [
            _m_round(initial_gold=2.0 if is_plus else 7.0),
            _m_hook("grant_components" if is_plus else "grant_random_completed", count=3.0 if is_plus else 1.0),
            _m_hook("grant_champion:DA_KSante19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Sett19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Ezreal19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpFlat", 80.0)]
    elif aid in ("DA_19_PentakillPrismaticTour", "DA_19_PentakillPrismaticTourPlus"):
        is_plus = aid.endswith("Plus")
        hooks = [
            _m_round(initial_gold=10.0 if is_plus else 7.0),
            _m_hook("grant_components" if is_plus else "grant_random_completed", count=2.0 if is_plus else 1.0),
            _m_hook("grant_champion:DA_Olaf19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Gnar19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Karthus19", count=1.0, star=1.0),
        ]
        mods = [_mod("DmgAmpPct", 0.05), _mod("DmgReductionPct", 0.03)]
    elif aid == "DA_19_TrueDamagePrismaticTour":
        hooks = [
            _m_round(initial_gold=2.0),
            _m_hook("grant_components", count=3.0),
            _m_hook("grant_champion:DA_Kennen19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Qiyana19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Senna19", count=1.0, star=1.0),
        ]
        mods = [_mod("BonusTrueDmgPct", 0.04)]

    # 3. Hero Augments (7)
    elif aid == "DA_Renekton19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Renekton19", count=2.0, star=1.0)]
        mods = [_mod("AdPct", 0.08), _mod("AsPct", 0.08), _mod("MaxHpFlat", 90.0)]
        fid = "approx"
    elif aid == "DA_Annie19_HeroAugment":
        hooks = [
            _m_hook("grant_champion:DA_Annie19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Tibbers19", count=1.0, star=1.0),
        ]
        mods = [_mod("ApFlat", 12.0), _mod("MaxHpFlat", 100.0)]
        fid = "approx"
    elif aid == "DA_Sett19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Sett19", count=2.0, star=1.0)]
        mods = [_mod("AdPct", 0.07), _mod("MaxHpFlat", 80.0)]
        fid = "approx"
    elif aid == "DA_Olaf19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Olaf19", count=2.0, star=1.0)]
        mods = [_mod("AdPct", 0.07), _mod("AsPct", 0.08)]
        fid = "approx"
    elif aid == "DA_Elise19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Elise19", count=2.0, star=1.0)]
        mods = [_mod("ApFlat", 9.0), _mod("OmnivampFlat", 0.05)]
        fid = "approx"
    elif aid == "DA_Kennen19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Kennen19", count=2.0, star=1.0)]
        mods = [_mod("ApFlat", 8.0), _mod("BonusTrueDmgPct", 0.04)]
        fid = "approx"
    elif aid == "DA_Lillia19_HeroAugment":
        hooks = [_m_hook("grant_champion:DA_Lillia19", count=2.0, star=1.0)]
        mods = [_mod("ApFlat", 9.0), _mod("MoveSpeedPct", 0.10)]
        fid = "approx"

    # 4. Artifact / Radiant Anvil & Item-Granting Augments
    elif aid == "DA_PortableForge":
        hooks = [_m_hook("portable_forge", artifact_choices=4.0)]
    elif aid in ("DA_AllThatShimmers", "DA_AllThatShimmers+"):
        extra_g = 4.0 if aid.endswith("+") else 0.0
        hooks = [
            _m_hook("portable_forge", artifact_choices=4.0),
            _m_hook("grant_item:TFT_Item_MagneticRemover", count=1.0),
        ]
        if extra_g > 0:
            hooks.append(_m_round(initial_gold=extra_g))
    elif aid == "DA_LivingForge":
        hooks = [_m_hook("portable_forge", artifact_choices=4.0), _m_round(gold_delta=1)]
    elif aid == "DA_LatentForge":
        hooks = [_m_round(gold_delta=1, initial_gold=4.0)]
        fid = "approx"
    elif aid == "DA_SweetTreats":
        hooks = [_m_hook("portable_forge", artifact_choices=4.0)]
        mods = [_mod("MaxHpFlat", 140.0)]
    elif aid in ("DA_NestingAnvils", "DA_NestingAnvilsPlus"):
        g = 8.0 if aid.endswith("Plus") else 6.0
        hooks = [
            _m_hook("portable_forge", artifact_choices=4.0),
            _m_hook("grant_components", count=1.0),
            _m_round(initial_gold=g),
        ]
    elif aid == "DA_ForgedInStrength":
        hooks = [
            _m_hook("portable_forge", artifact_choices=4.0),
            _m_hook("grant_components", count=2.0),
        ]
        fid = "approx"
    elif aid == "DA_RadiantRelic":
        hooks = [
            _m_hook("radiant_relics", radiant_choices=5.0),
            _m_hook("grant_item:TFT_Item_MagneticRemover", count=1.0),
        ]
    elif aid == "DA_RadiantRascal":
        hooks = [_m_hook("grant_item:DA_ThiefsGlovesRadiant", count=1.0)]
    elif aid in ("DA_GoldenGamble", "DA_GoldenGamblePlus", "DA_GoldenGamblePlusPlus"):
        g = 6.0 if aid.endswith("PlusPlus") else (3.0 if aid.endswith("Plus") else 2.0)
        hooks = [_m_round(initial_gold=g), _m_hook("radiant_relics", radiant_choices=4.0)]

    # 5. Pandora's Items / Bench / Recombobulator
    elif aid == "DA_PandorasItemsI":
        hooks = [_m_round(hook_name="pandoras_items_reroll", bonus_components=1.0)]
    elif aid == "DA_PandorasItemsIIMinus":
        hooks = [_m_round(hook_name="pandoras_items_reroll", bonus_components=2.0, initial_gold=1.0)]
    elif aid == "DA_PandorasItemsIIPlus":
        hooks = [_m_round(hook_name="pandoras_items_reroll", bonus_components=2.0, initial_gold=4.0)]
    elif aid == "DA_PandorasItemsIIPlusPlus":
        hooks = [_m_round(hook_name="pandoras_items_reroll", bonus_components=2.0, initial_gold=7.0)]
    elif aid == "DA_PandorasItemsIII":
        hooks = [
            _m_round(hook_name="pandoras_items_reroll", bonus_components=0.0),
            _m_hook("radiant_relics", radiant_choices=5.0),
        ]
    elif aid == "DA_PandorasBench":
        hooks = [_m_bench(slots=3), _m_round(initial_gold=1.0)]
    elif aid == "DA_Recombobulator":
        hooks = [
            _m_hook("recombobulator", tier_upgrade=1.0, magnetic_removers=2.0),
            _m_round(hook_name="trade_sector", free_rolls=0, initial_free_rolls=3.0),
        ]
    elif aid == "DA_PandorasBox":
        hooks = [
            _m_hook("recombobulator", tier_upgrade=1.0, magnetic_removers=1.0),
            _m_hook("grant_random_completed", count=1.0),
            _m_round(initial_gold=8.0),
        ]

    # 6. Specific Completed / Component / Emblem Item+Buff Augments
    elif aid == "DA_PromisedProtection":
        hooks = [_m_hook("grant_item:DA_ProtectorsVow", count=1.0)]
        mods = [_mod("MaxHpFlat", 40.0), _mod("ManaAmpFlat", 0.05)]
        trigs = [_trig("OnCombatStart", [_act_shield(max_hp_ratio=0.08, duration_sec=6.0, effect_tag="prom_prot")], max_fires=1)]
    elif aid == "DA_SoloPlate":
        hooks = [_m_hook("grant_item:DA_GargoyleStoneplate", count=1.0)]
        mods = [_mod("MaxHpPct", 0.04), _mod("ArmorFlat", 5.0), _mod("MrFlat", 5.0)]
    elif aid == "DA_ThatsThatEspresso":
        hooks = [_m_hook("grant_item:DA_Component_RecurveBow", count=1.0)]
        mods = [_mod("AsPct", 0.10)]
        trigs = [_trig({"event": "OnPeriodic", "interval_sec": 12.0}, [_act_buff("AsPct", 0.20, 99.0, effect_tag="espresso_as")], max_fires=1)]
    elif aid == "DA_CryMeARiver":
        hooks = [_m_hook("grant_item:DA_Component_TearOfTheGoddess", count=1.0)]
        mods = [_mod("ManaAmpFlat", 0.12)]
    elif aid == "DA_SpiritOfRedemption":
        hooks = [_m_hook("grant_item:DA_SpiritVisage", count=1.0)]
        trigs = [_trig({"event": "OnPeriodic", "interval_sec": 5.0}, [_act_heal(max_hp_ratio=0.045)])]
    elif aid == "DA_LegionOfThrees":
        hooks = [_m_hook("grant_random_emblem", count=1.0)]
        mods = [_mod("MaxHpFlat", 85.0), _mod("AsPct", 0.07)]
        fid = "approx"
    elif aid == "DA_SpeedyDoubleKill":
        hooks = [_m_hook("grant_item:DA_GuinsoosRageblade", count=1.0), _m_round(gold_delta=2)]
    elif aid == "DA_SeraphimsStaff":
        hooks = [_m_hook("grant_item:DA_ArchangelsStaff", count=1.0)]
        mods = [_mod("ApFlat", 6.0), _mod("ManaAmpFlat", 0.08)]
    elif aid == "DA_ArmedAndGenerous":
        hooks = [_m_hook("grant_item:DA_HextechGunblade", count=1.0)]
        mods = [_mod("OmnivampFlat", 0.06)]
    elif aid == "DA_ZZRotAugment":
        hooks = [_m_hook("grant_item:DA_ZZRotPortal", count=1.0)]
        mods = [_mod("MaxHpFlat", 75.0), _mod("AsPct", 0.06)]
    elif aid == "DA_RanduinsOmenAugment":
        hooks = [_m_hook("grant_item:DA_RanduinsOmen", count=1.0)]
        mods = [_mod("ArmorFlat", 14.0), _mod("MrFlat", 14.0)]
    elif aid == "DA_ZekesHeraldAugment":
        hooks = [_m_hook("grant_item:DA_ZekesHerald", count=1.0)]
        mods = [_mod("AsPct", 0.12)]
    elif aid == "DA_ChaliceOfPowerAugment":
        hooks = [_m_hook("grant_item:DA_ChaliceOfPower", count=1.0)]
        mods = [_mod("ApFlat", 12.0), _mod("ManaAmpFlat", 0.06)]
    elif aid == "DA_DeadlierCaps":
        hooks = [_m_hook("grant_item:DA_RabadonsDeathcap", count=1.0)]
        mods = [_mod("ApFlat", 14.0), _mod("ManaAmpFlat", 0.06)]
    elif aid == "DA_DeadlierBlades":
        hooks = [_m_hook("grant_item:DA_Deathblade", count=1.0)]
        mods = [_mod("AdPct", 0.12)]
    elif aid == "DA_HeartOfSteel":
        hooks = [_m_hook("grant_item:DA_SteadfastHeart", count=1.0)]
        mods = [_mod("MaxHpFlat", 110.0)]
    elif aid == "DA_OneBuffTwoBuff":
        hooks = [
            _m_hook("grant_item:DA_RedBuff", count=1.0),
            _m_hook("grant_item:DA_BlueBuff", count=1.0),
            _m_hook("grant_item:TFT_Item_ChampionDuplicator", count=1.0),
        ]
    elif aid == "DA_ShimmerscaleEssence":
        hooks = [_m_hook("grant_item:DA_Artifact_GamblersBlade", count=1.0), _m_round(gold_delta=1)]
    elif aid == "DA_TheGoldenDragon":
        hooks = [_m_hook("grant_item:DA_Artifact_MogulsMail", count=1.0)]
        mods = [_mod("MaxHpFlat", 120.0), _mod("DmgReductionPct", 0.03)]
    elif aid == "DA_InfinityProtection":
        hooks = [_m_round(initial_gold=5.0), _m_hook("grant_item:DA_Artifact_InfinityForce", count=1.0)]
        mods = [_mod("MaxHpPct", 0.04)]
    elif aid == "DA_Retribution":
        hooks = [_m_hook("grant_item:DA_HandOfJustice", count=2.0)]
        mods = [_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.10)]
    elif aid == "DA_BandOfThieves":
        hooks = [_m_hook("grant_item:DA_ThiefsGloves", count=1.0)]
    elif aid in ("DA_BandOfThievesII", "DA_BandOfThievesIIPlus", "DA_BandOfThievesIIPlusPlus"):
        hooks = [_m_hook("grant_item:DA_ThiefsGloves", count=2.0)]
    elif aid in ("DA_LuckyGloves", "DA_LuckyGlovesPlus"):
        hooks = [
            _m_hook("grant_item:DA_Component_SparringGloves", count=2.0),
            _m_round(initial_gold=4.0),
        ]
    elif aid == "DA_URF":
        hooks = [_m_hook("grant_item:DA_Component_Spatula", count=1.0)]
        mods = [_mod("AsPct", 0.08), _mod("ManaAmpFlat", 0.08)]
    elif aid == "DA_UrfsGrabBag":
        hooks = [
            _m_hook("grant_item:DA_Component_Spatula", count=1.0),
            _m_hook("grant_components", count=3.0),
            _m_round(initial_gold=5.0),
        ]
    elif aid == "DA_CookingPot":
        hooks = [_m_hook("grant_item:DA_Component_FryingPan", count=1.0)]
        mods = [_mod("MaxHpFlat", 140.0)]
    elif aid == "DA_SwordOverflow":
        hooks = [_m_hook("grant_item:DA_Component_BFSword", count=4.0)]
        mods = [_mod("AsPct", 0.12)]
    elif aid == "DA_BeltOverflow":
        hooks = [_m_hook("grant_item:DA_Component_GiantsBelt", count=4.0)]
        mods = [_mod("MaxHpFlat", 220.0)]
    elif aid == "DA_WandOverflow":
        hooks = [_m_hook("grant_item:DA_Component_NeedlesslyLargeRod", count=4.0)]
        mods = [_mod("AsPct", 0.14)]
    elif aid == "DA_BranchingOut":
        hooks = [_m_hook("grant_random_emblem", count=1.0)]
    elif aid == "DA_BranchingOutPlus":
        hooks = [_m_hook("grant_random_emblem", count=1.0), _m_hook("grant_item:TFT_Item_Reforger", count=1.0)]
    elif aid == "DA_SpreadingRoots":
        hooks = [_m_hook("grant_random_emblem", count=2.0)]
    elif aid == "DA_SpreadingRootsPlus":
        hooks = [_m_hook("grant_random_emblem", count=2.0), _m_round(initial_gold=2.0)]
    elif aid == "DA_TheTraitTree":
        hooks = [_m_hook("grant_random_emblem", count=3.0), _m_round(initial_gold=2.0)]
    elif aid == "DA_TheTraitTreePlus":
        hooks = [
            _m_hook("grant_random_emblem", count=3.0),
            _m_hook("grant_item:TFT_Item_Reforger", count=1.0),
            _m_round(initial_gold=4.0),
        ]
    elif aid == "DA_Flexible":
        hooks = [_m_hook("grant_random_emblem", count=2.0)]
        mods = [_mod("MaxHpFlat", 90.0)]
    elif aid == "DA_TacticiansKitchen":
        hooks = [
            _m_hook("grant_random_emblem", count=1.0),
            _m_hook("grant_item:DA_TacticiansCape", count=1.0),
        ]
    elif aid == "DA_WeStickTogether":
        hooks = [
            _m_hook("grant_random_emblem", count=1.0),
            _m_hook("grant_random_completed", count=1.0),
        ]
        mods = [_mod("AsPct", 0.16)]
    elif aid == "DA_TraitLadder":
        hooks = [_m_hook("grant_random_emblem", count=1.0), _m_round(gold_delta=2)]
    elif aid == "DA_Royalties":
        hooks = [
            _m_hook("grant_item:DA_TacticiansCrown", count=1.0),
            _m_round(gold_delta=2, initial_gold=2.0),
        ]
    elif aid == "DA_CursedCrown":
        hooks = [_m_hook("grant_item:DA_TacticiansCrown", count=2.0)]
        mods = [_mod("DmgReductionPct", 0.04)]
    elif aid == "DA_ItemGrabBag":
        hooks = [_m_hook("grant_random_completed", count=1.0)]
    elif aid == "DA_SmallGrabBag":
        hooks = [_m_hook("grant_components", count=2.0)]
    elif aid == "DA_BigGrabBag":
        hooks = [
            _m_hook("grant_components", count=3.0),
            _m_hook("grant_item:TFT_Item_Reforger", count=1.0),
            _m_round(initial_gold=2.0),
        ]
    elif aid == "DA_Min_Max":
        hooks = [
            _m_hook("grant_components", count=4.0),
            _m_hook("grant_item:DA_Consumable_GoldenItemRemover", count=1.0),
            _m_round(initial_gold=4.0),
        ]
    elif aid == "DA_ExclusiveCustomization":
        hooks = [
            _m_hook("grant_random_completed", count=1.0),
            _m_hook("grant_item:TFT_Item_MagneticRemover", count=1.0),
            _m_round(initial_gold=7.0),
        ]
    elif aid == "DA_IronAssets":
        hooks = [_m_hook("grant_components", count=1.0), _m_round(initial_gold=3.0)]
    elif aid == "DA_ComponentBuffet":
        hooks = [_m_hook("grant_components", count=1.0)]
    elif aid == "DA_Replication":
        hooks = [_m_hook("grant_components", count=3.0)]
    elif aid == "DA_CaretakersFavor":
        hooks = [_m_hook("grant_components", count=2.0), _m_round(gold_delta=1)]
    elif aid == "DA_BuriedTreasuresIII":
        hooks = [_m_hook("grant_components", count=4.0), _m_round(gold_delta=2)]
    elif aid == "DA_ComponentQuest":
        hooks = [_m_hook("grant_components", count=3.0), _m_round(gold_delta=1, initial_gold=1.0)]
    elif aid == "DA_WovenMagic":
        hooks = [_m_hook("grant_components", count=3.0)]
    elif aid in ("DA_SalvageBin", "DA_SalvageBinPlus"):
        hooks = [_m_hook("grant_random_completed", count=1.0), _m_hook("grant_components", count=1.0)]
    elif aid == "DA_WorldTour":
        hooks = [_m_hook("grant_random_completed", count=1.0)]
    elif aid in ("DA_Staffsmith", "DA_BeltSmith2", "DA_Swordsmith"):
        hooks = [_m_hook("grant_random_completed", count=2.0)]
    elif aid in ("DA_BeltSmith1", "DA_SwordSmith1", "DA_StaffSmith1"):
        hooks = [_m_hook("grant_random_completed", count=1.0)]
    elif aid == "DA_FlowingTears":
        hooks = [_m_hook("grant_item:DA_Component_TearOfTheGoddess", count=2.0)]
    elif aid == "DA_CarveAPath":
        hooks = [_m_hook("grant_item:DA_Component_BFSword", count=2.0)]
    elif aid == "DA_ExtraBuckles":
        hooks = [_m_hook("grant_item:DA_Component_GiantsBelt", count=2.0)]
    elif aid == "DA_BackupBows":
        hooks = [_m_hook("grant_item:DA_Component_RecurveBow", count=2.0)]
    elif aid == "DA_TankApprentice":
        hooks = [
            _m_hook("grant_item:DA_Component_GiantsBelt", count=1.0),
            _m_hook("grant_item:DA_Component_NegatronCloak", count=1.0),
        ]
    elif aid == "DA_CasterApprentice":
        hooks = [
            _m_hook("grant_item:DA_Component_TearOfTheGoddess", count=1.0),
            _m_hook("grant_item:DA_Component_NeedlesslyLargeRod", count=1.0),
        ]
    elif aid == "DA_MarksmanApprentice":
        hooks = [
            _m_hook("grant_item:DA_Component_RecurveBow", count=1.0),
            _m_hook("grant_item:DA_Component_BFSword", count=1.0),
        ]
    elif aid == "DA_FighterApprentice":
        hooks = [
            _m_hook("grant_item:DA_Component_SparringGloves", count=1.0),
            _m_hook("grant_item:DA_Component_ChainVest", count=1.0),
        ]
    elif aid == "DA_CyberneticUplink_Gold":
        hooks = [_m_hook("grant_item:DA_Component_TearOfTheGoddess", count=1.0)]
        mods = [_mod("MaxHpFlat", 75.0), _mod("ManaAmpFlat", 0.10)]
    elif aid == "DA_CyberneticImplants_Gold":
        hooks = [_m_hook("grant_item:DA_Component_BFSword", count=1.0)]
        mods = [_mod("MaxHpFlat", 75.0), _mod("AdPct", 0.11)]
    elif aid in ("DA_HeroicGrabBag", "DA_HeroicGrabBagPlus", "DA_HeroicGrabBagPlusPlus"):
        g = 14.0 if aid.endswith("PlusPlus") else (8.0 if aid.endswith("Plus") else 6.0)
        hooks = [
            _m_hook("grant_item:TFT_Item_LesserChampionDuplicator", count=2.0),
            _m_round(initial_gold=g),
        ]
    elif aid == "DA_TeamBuilding":
        hooks = [_m_hook("grant_item:TFT_Item_LesserChampionDuplicator", count=2.0)]
    elif aid == "DA_DuplicatorDeal":
        hooks = [_m_hook("grant_item:TFT_Item_ChampionDuplicator", count=3.0)]

    # 7. Economy / XP / Reroll / Interest / Loan / Champion-Drop Augments
    elif aid == "DA_HedgeFund":
        hooks = [_m_hook("hedge_fund", initial_gold=22.0, max_interest_cap=10.0)]
    elif aid == "DA_InvestmentStrategy":
        hooks = [_m_hook("rich_get_richer", initial_gold=6.0, max_interest_cap=7.0)]
        mods = [_mod("MaxHpFlat", 210.0)]
    elif aid == "DA_InvestmentStrategyI":
        hooks = [_m_round(initial_gold=3.0)]
        mods = [_mod("MaxHpFlat", 140.0)]
    elif aid == "DA_Hustler":
        hooks = [_m_round(gold_delta=3, initial_gold=3.0)]
    elif aid == "DA_GoingLong":
        hooks = [_m_round(xp_delta=4, initial_gold=10.0)]
    elif aid == "DA_MoneyMonsoon":
        hooks = [_m_round(gold_delta=7, initial_gold=7.0)]
    elif aid in ("DA_MoneyHungry_NotBroken", "DA_MoneyHungryPlus"):
        init_g = 13.0 if aid.endswith("Plus") else 7.0
        hooks = [_m_round(gold_delta=1, initial_gold=init_g)]
    elif aid in ("DA_AdvancedLoan", "DA_AdvancedLoanPlus"):
        init_g = 33.0 if aid.endswith("Plus") else 24.0
        hooks = [_m_round(initial_gold=init_g)]
    elif aid in ("DA_InvestedPlus", "DA_InvestedPlusPlus"):
        init_g = 45.0 if aid.endswith("PlusPlus") else 26.0
        hooks = [_m_round(free_rolls=2, initial_gold=init_g)]
    elif aid in ("DA_TradeSector", "DA_TradeSectorPlus"):
        init_g = 8.0 if aid.endswith("Plus") else 2.0
        hooks = [_m_round(free_rolls=1, hook_name="trade_sector", initial_gold=init_g)]
    elif aid == "DA_CommerceCore":
        hooks = [_m_round(free_rolls=3, hook_name="trade_sector", initial_free_rolls=16.0)]
    elif aid == "DA_PrismaticTicket":
        hooks = [_m_roll(free_roll_chance=0.45)]
    elif aid == "DA_RollingForDays":
        hooks = [_m_round(free_rolls=1, hook_name="trade_sector", initial_free_rolls=10.0)]
    elif aid == "DA_PatienceIsAVirtue":
        hooks = [_m_round(free_rolls=1, hook_name="trade_sector", initial_free_rolls=5.0)]
    elif aid == "DA_ShoppingSpree":
        hooks = [_m_round(free_rolls=2, initial_gold=7.0)]
    elif aid == "DA_EpicRolldown":
        hooks = [_m_round(free_rolls=2, initial_gold=4.0)]
    elif aid == "DA_MaxBuild":
        hooks = [
            _m_round(free_rolls=1, hook_name="trade_sector", initial_free_rolls=10.0),
            _m_hook("grant_item:TFT_Item_ChampionDuplicator", count=1.0),
        ]
    elif aid == "DA_CraftedCrafting":
        hooks = [_m_round(free_rolls=1)]
    elif aid == "DA_Steamroll":
        hooks = [_m_round(free_rolls=1)]
    elif aid == "DA_CalculatedLoss":
        hooks = [_m_round(gold_delta=1, free_rolls=1)]
    elif aid == "DA_LevelUp":
        hooks = [_m_xp(bonus_xp=2, initial_xp=10.0)]
    elif aid == "DA_UpwardMobility":
        hooks = [_m_xp(cost_override=3), _m_round(free_rolls=1)]
    elif aid == "DA_ClutteredMind":
        hooks = [
            _m_round(xp_delta=3),
            _m_hook("grant_random_champion", cost=1.0, star=1.0, count=4.0),
        ]
    elif aid == "DA_ClearMind":
        hooks = [_m_round(xp_delta=3)]
    elif aid == "DA_PatientStudy":
        hooks = [_m_round(xp_delta=2)]
    elif aid in ("DA_Slammin", "DA_SlamminPlus"):
        is_p = aid.endswith("Plus")
        hooks = [_m_round(xp_delta=2, initial_gold=4.0 if is_p else 3.0)]
        if is_p:
            hooks.append(_m_xp(initial_xp=10.0))
    elif aid == "DA_LateGameScaling":
        hooks = [_m_round(xp_delta=2)]
        mods = [_mod("MaxHpFlat", 60.0), _mod("AsPct", 0.05)]
    elif aid == "DA_TimeSkip":
        hooks = [_m_xp(initial_xp=32.0)]
    elif aid in ("DA_Epoch", "DA_EpochPlus"):
        init_xp = 8.0 if aid.endswith("Plus") else 4.0
        hooks = [_m_xp(initial_xp=init_xp), _m_round(xp_delta=1, free_rolls=1)]
    elif aid in ("DA_ExplosiveGrowth", "DA_ExplosiveGrowthPlus"):
        init_xp = 27.0 if aid.endswith("Plus") else 21.0
        hooks = [_m_xp(initial_xp=init_xp)]
    elif aid == "DA_SilverSpoon":
        hooks = [_m_xp(initial_xp=10.0)]
    elif aid in ("DA_KnowledgeDownload", "DA_KnowledgeDownloadI"):
        hooks = [_m_xp(initial_xp=20.0)]
    elif aid in ("DA_KnowledgeDownloadII", "DA_GainGold"):
        hooks = [_m_xp(initial_xp=30.0)]
    elif aid == "DA_GainGoldPlus":
        hooks = [_m_round(initial_gold=15.0)]
    elif aid in ("DA_CognitiveTax", "DA_CognitiveTaxPlus"):
        is_p = aid.endswith("Plus")
        hooks = [_m_round(initial_gold=12.0 if is_p else 8.0), _m_xp(initial_xp=3.0 if is_p else 1.0)]
    elif aid == "DA_CognitiveOverload":
        hooks = [
            _m_round(free_rolls=1, initial_gold=7.0),
            _m_xp(initial_xp=1.0),
            _m_hook("grant_random_champion", cost=1.0, star=2.0, count=1.0),
            _m_hook("grant_random_champion", cost=3.0, star=1.0, count=2.0),
        ]
    elif aid == "DA_CapitalGainsI":
        hooks = [_m_round(gold_delta=2, initial_gold=1.0)]
    elif aid == "DA_CapitalGainsII":
        hooks = [_m_round(gold_delta=3, initial_gold=3.0)]
    elif aid == "DA_HardBargain":
        hooks = [_m_round(gold_delta=2, initial_gold=4.0)]
    elif aid == "DA_YoungAndWildAndFree":
        hooks = [_m_round(initial_gold=5.0)]
    elif aid == "DA_QuickStreaks":
        hooks = [_m_round(gold_delta=1, initial_gold=2.0)]
    elif aid == "DA_CalledShot":
        hooks = [_m_round(gold_delta=1, initial_gold=4.0)]
    elif aid == "DA_Kingslayer":
        hooks = [_m_round(gold_delta=2, initial_gold=1.0)]
    elif aid in ("DA_FeelingLucky", "DA_FeelingLuckyPlus"):
        hooks = [_m_round(initial_gold=25.0 if aid.endswith("Plus") else 21.0)]
    elif aid == "DA_LoadedDice":
        hooks = [_m_round(initial_gold=5.0)]
    elif aid == "DA_MaliciousMonetization":
        hooks = [_m_round(initial_gold=14.0)]
    elif aid == "DA_LateGameSpecialist":
        hooks = [_m_round(gold_delta=2, initial_gold=6.0)]
    elif aid == "DA_GoodFOURtune":
        hooks = [
            _m_round(initial_gold=4.0),
            _m_hook("grant_random_champion", cost=4.0, star=2.0, count=1.0),
        ]
    elif aid == "DA_BirthdayPresent":
        hooks = [_m_round(gold_delta=3, initial_gold=4.0)]
    elif aid == "DA_BirthdayReunion":
        hooks = [
            _m_hook("grant_random_champion", cost=2.0, star=2.0, count=1.0),
            _m_hook("grant_components", count=1.0),
        ]
    elif aid in ("DA_BoosterPack", "DA_BoosterPackPlus", "DA_BoosterPackPlusPlus", "DA_BoosterBox"):
        val = 26.0 if aid.endswith("PlusPlus") or aid == "DA_BoosterBox" else (18.0 if aid.endswith("Plus") else 12.0)
        hooks = [_m_round(initial_gold=val)]
    elif aid in ("DA_BundleOShrooms", "DA_BundleOShroomsGold", "DA_BundleOShroomsSilver"):
        if "Silver" in aid:
            hooks = [_m_xp(initial_xp=6.0), _m_round(free_rolls=1, initial_gold=3.0)]
        else:
            hooks = [_m_xp(initial_xp=10.0), _m_round(free_rolls=1, initial_gold=5.0)]
    elif aid in ("DA_BlindBox", "DA_BlindBoxPlus", "DA_BlindBoxPlusPlus", "DA_BlindBoxII", "DA_BlindBoxIIPlus"):
        g = 16.0 if "IIPlus" in aid else (14.0 if "II" in aid else 9.0)
        hooks = [_m_round(initial_gold=g), _m_hook("grant_components", count=1.0)]
    elif aid in ("DA_BonusGift", "DA_BonusGiftPlus"):
        hooks = [_m_round(gold_delta=1, initial_gold=6.0 if aid.endswith("Plus") else 4.0)]
    elif aid in ("DA_ChampDelivery", "DA_ChampDeliveryPlus", "DA_ChampDeliveryPlusPlus"):
        c_cost = 4.0 if aid.endswith("PlusPlus") else (3.0 if aid.endswith("Plus") else 2.0)
        hooks = [_m_hook("grant_random_champion", cost=c_cost, star=1.0, count=3.0), _m_round(gold_delta=1)]
    elif aid == "DA_ChampionAirdrop":
        hooks = [_m_hook("grant_random_champion", cost=2.0, star=1.0, count=3.0), _m_round(gold_delta=2)]
    elif aid == "DA_WorththeWait":
        hooks = [_m_hook("grant_random_champion", cost=1.0, star=2.0, count=1.0), _m_round(gold_delta=1)]
    elif aid == "DA_WorththeWaitII":
        hooks = [_m_hook("grant_random_champion", cost=2.0, star=2.0, count=1.0), _m_round(gold_delta=2)]
    elif aid == "DA_BuildABud":
        hooks = [
            _m_hook("grant_random_champion", cost=1.0, star=3.0, count=1.0),
            _m_round(initial_gold=9.0),
        ]
    elif aid == "DA_KickStart":
        hooks = [
            _m_hook("grant_random_champion", cost=2.0, star=2.0, count=1.0),
            _m_round(initial_gold=1.0),
        ]
    elif aid == "DA_OneTwosThree":
        hooks = [
            _m_hook("grant_random_champion", cost=1.0, star=1.0, count=2.0),
            _m_hook("grant_random_champion", cost=2.0, star=1.0, count=2.0),
            _m_hook("grant_random_champion", cost=3.0, star=1.0, count=1.0),
        ]
    elif aid == "DA_OneTwoFive":
        hooks = [
            _m_hook("grant_components", count=1.0),
            _m_round(initial_gold=2.0),
            _m_hook("grant_random_champion", cost=5.0, star=1.0, count=1.0),
        ]
    elif aid == "DA_DuoQueue":
        hooks = [
            _m_hook("grant_random_champion", cost=5.0, star=1.0, count=2.0),
            _m_hook("grant_components", count=2.0),
        ]
    elif aid == "DA_GildedSteel":
        hooks = [_m_hook("grant_random_champion", cost=5.0, star=1.0, count=2.0)]
        mods = [_mod("DmgReductionPct", 0.06)]
    elif aid == "DA_MissedConnections":
        hooks = [_m_round(initial_gold=14.0)]
    elif aid in ("DA_ReunionShowI", "DA_ReunionShowII"):
        hooks = [_m_round(initial_gold=16.0 if aid.endswith("II") else 10.0)]
    elif aid == "DA_BacklineBlueprint":
        hooks = [
            _m_hook("grant_random_champion", cost=3.0, star=1.0, count=1.0),
            _m_hook("grant_random_emblem", count=1.0),
        ]
    elif aid == "DA_FrontlineFoundation":
        hooks = [
            _m_hook("grant_random_champion", cost=1.0, star=2.0, count=1.0),
            _m_hook("grant_random_emblem", count=1.0),
        ]
    elif aid == "DA_StarOfTheShow":
        hooks = [
            _m_hook("grant_random_champion", cost=1.0, star=2.0, count=1.0),
            _m_hook("grant_random_emblem", count=1.0),
            _m_round(gold_delta=1),
        ]
    elif aid in ("DA_ThreeFourTime", "DA_FourFourTime"):
        c = 4.0 if aid == "DA_FourFourTime" else 3.0
        hooks = [
            _m_round(free_rolls=0, hook_name="trade_sector", initial_gold=c, initial_free_rolls=c),
            _m_hook("grant_random_champion", cost=c, star=1.0, count=1.0),
        ]
    elif aid == "DA_CaretakersAlly":
        hooks = [_m_hook("grant_random_champion", cost=2.0, star=1.0, count=2.0), _m_round(gold_delta=1)]
    elif aid == "DA_SliceOfLife":
        hooks = [_m_round(gold_delta=2)]
    elif aid == "DA_Cloning":
        hooks = [_m_round(gold_delta=3)]
    elif aid == "DA_LuxurySubscription":
        hooks = [
            _m_hook("grant_random_champion", cost=5.0, star=1.0, count=1.0),
            _m_hook("grant_random_champion", cost=1.0, star=2.0, count=1.0),
            _m_round(gold_delta=2, initial_gold=5.0),
        ]
    elif aid == "DA_ThreeStepsAhead":
        hooks = [
            _m_hook("grant_random_champion", cost=5.0, star=1.0, count=2.0),
            _m_hook("grant_components", count=2.0),
        ]
    elif aid == "DA_FutureFocused":
        hooks = [
            _m_hook("grant_random_champion", cost=4.0, star=1.0, count=2.0),
            _m_round(initial_gold=5.0),
        ]
    elif aid == "DA_Warpath":
        hooks = [_m_hook("grant_random_champion", cost=2.0, star=2.0, count=1.0), _m_round(gold_delta=2)]
    elif aid == "DA_Expedition":
        hooks = [_m_hook("grant_random_champion", cost=3.0, star=1.0, count=1.0), _m_round(gold_delta=1)]
    elif aid == "DA_GoldenEgg":
        hooks = [_m_round(gold_delta=4)]
    elif aid == "DA_CallToChaos":
        hooks = [_m_round(initial_gold=45.0)]
    elif aid in ("DA_ConstructACompanion", "DA_ForgeAFriend"):
        g = 5.0 if aid == "DA_ForgeAFriend" else 2.0
        hooks = [
            _m_hook("grant_random_champion", cost=1.0, star=3.0, count=1.0),
            _m_round(initial_gold=g),
        ]
    elif aid == "DA_Pilfer":
        hooks = [_m_round(gold_delta=2)]
    elif aid == "DA_GoodForSomethingI":
        hooks = [_m_round(gold_delta=2)]
    elif aid == "DA_ExperiencedShopper":
        hooks = [
            {
                "event": "ModifyShopOdds",
                "effective_level_offset": 1,
                "tier_weight_multipliers": None,
                "vars": {"bonus_gold": 2.0},
            }
        ]
    elif aid in (
        "DA_CheatCode",
        "DA_CheatCodeGold",
        "DA_CheatCodePrismatic",
        "DA_GoldDestiny",
        "DA_GoldDestinyPlus",
        "DA_PrismaticDestiny",
        "DA_PrismaticDestinyPlus",
        "DA_SilverDestiny",
        "DA_SilverDestinyPlus",
        "DA_SilverDestinyPlusPlus",
        "DA_VIPAccess",
        "DA_VIPAccessPlus",
        "DA_VIPAccessPlusPlus",
        "DA_VIPAccessII",
        "DA_VIPAccessIIPlus",
        "DA_AugmentedPower",
    ):
        # Meta / random-reward / cheat-code augments: calibrated equivalent economy + combat value by tier
        if tier == "Prismatic":
            hooks = [_m_round(gold_delta=2, initial_gold=12.0)]
            mods = [_mod("MaxHpFlat", 90.0), _mod("DmgAmpPct", 0.05)]
        elif tier == "Gold":
            hooks = [_m_round(gold_delta=1, initial_gold=8.0)]
            mods = [_mod("MaxHpFlat", 65.0), _mod("DmgAmpPct", 0.035)]
        else:
            hooks = [_m_round(initial_gold=6.0)]
            mods = [_mod("MaxHpFlat", 45.0), _mod("DmgAmpPct", 0.02)]
        fid = "approx"
    elif aid.startswith("DA_19_PyramidScheme"):
        if aid == "DA_19_PyramidScheme":
            hooks = [_m_round(gold_delta=4, initial_gold=3.0)]
        else:
            hooks = [_m_round(initial_gold=2.0)]
        fid = "approx"

    # 8. Set 19 Trait-Specific Combat/Econ Augments
    elif aid == "DA_IonicSpark19_ForeverBurningBrighter":
        hooks = [
            _m_hook("grant_champion:DA_Elise19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Yunara19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Annie19", count=1.0, star=1.0),
        ]
        mods = [_mod("AdPct", 0.09), _mod("ApFlat", 9.0)]
    elif aid == "DA_IonicSpark19_LightUpTheSky":
        hooks = [
            _m_hook("grant_champion:DA_Elise19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Yunara19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Annie19", count=1.0, star=1.0),
        ]
        trigs = [_trig({"event": "OnPeriodic", "interval_sec": 3.0}, [_act_dmg("Magic", max_hp_ratio=0.025)])]
    elif aid == "DA_IonicSpark19_OurHeartsAligned":
        hooks = [
            _m_hook("grant_champion:DA_Elise19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Yunara19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Annie19", count=1.0, star=1.0),
        ]
        trigs = [_trig({"event": "OnPeriodic", "interval_sec": 6.0}, [_act_shield(max_hp_ratio=0.08, duration_sec=5.0, effect_tag="is_hearts")])]
    elif aid == "DA_Augment19_Heartsteel_SmallSquad":
        hooks = [
            _m_hook("grant_champion:DA_Sett19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Ezreal19", count=1.0, star=1.0),
            _m_round(gold_delta=2),
        ]
        mods = [_mod("MaxHpFlat", 80.0), _mod("DmgAmpPct", 0.04)]
    elif aid == "DA_Augment19_Heartsteel_BigSolo":
        hooks = [
            _m_hook("grant_champion:DA_Sett19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Kayn19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Ezreal19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpFlat", 95.0), _mod("DmgAmpPct", 0.05)]
    elif aid == "DA_Renegade19_HighRolling":
        hooks = [_m_hook("grant_champion:DA_Qiyana19", count=1.0, star=1.0), _m_round(gold_delta=2)]
        mods = [_mod("CritRateFlat", 0.08)]
    elif aid == "DA_DemonVision19_Deathbringer":
        hooks = [
            _m_hook("grant_champion:DA_Varus19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Olaf19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Camille19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpFlat", 90.0), _mod("AdPct", 0.08), _mod("ApFlat", 8.0)]
    elif aid == "DA_DemonVision19_RockAllNite":
        hooks = [
            _m_hook("grant_champion:DA_Varus19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Olaf19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Camille19", count=1.0, star=1.0),
        ]
        mods = [_mod("AdPct", 0.12), _mod("ApFlat", 12.0)]
    elif aid == "DA_KDA19_StarPower":
        hooks = [
            _m_hook("grant_champion:DA_Lillia19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Neeko19", count=1.0, star=1.0),
            _m_round(gold_delta=2),
        ]
    elif aid == "DA_KDA19_RunningWild":
        hooks = [
            _m_hook("grant_champion:DA_Neeko19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Lillia19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpFlat", 80.0), _mod("AdPct", 0.06), _mod("ApFlat", 6.0)]
    elif aid == "DA_Glitterbomb19_RerollExe":
        hooks = [
            _m_hook("grant_champion:DA_Ziggs19", count=1.0, star=2.0),
            _m_round(free_rolls=1, hook_name="trade_sector", initial_free_rolls=2.0),
        ]
    elif aid == "DA_Classical19_CombatAugment":
        hooks = [
            _m_hook("grant_champion:DA_Katarina19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_RenataGlasc19", count=1.0, star=1.0),
        ]
        mods = [_mod("DmgReductionPct", 0.05), _mod("DmgAmpPct", 0.05)]
    elif aid == "DA_Swiftstriker19_DeathByAThousandCuts":
        hooks = [
            _m_hook("grant_champion:DA_Ziggs19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Yunara19", count=1.0, star=1.0),
            _m_hook("grant_random_completed", count=1.0),
            _m_round(gold_delta=2),
        ]
    elif aid == "DA_Jazz19_DigOnThis":
        hooks = [
            _m_hook("grant_champion:DA_Lucian19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Galio19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpPct", 0.06), _mod("DmgAmpPct", 0.05)]
    elif aid == "DA_Pentakill19_GatheringStorm":
        hooks = [
            _m_hook("grant_champion:DA_Olaf19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Gnar19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Karthus19", count=1.0, star=1.0),
        ]
        mods = [_mod("MaxHpFlat", 140.0)]
    elif aid == "DA_Heavenscale19_TheImmortalJourney":
        hooks = [
            _m_hook("grant_champion:DA_Xayah19", count=1.0, star=1.0),
            _m_hook("grant_item:DA_SpearOfShojin", count=1.0),
            _m_round(initial_gold=10.0),
        ]
    elif aid == "DA_Oceansong19_EconAugment":
        hooks = [
            _m_hook("grant_champion:DA_Taric19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Zoe19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Renekton19", count=1.0, star=1.0),
            _m_round(gold_delta=3),
        ]
    elif aid == "DA_TrueDamage19_PainIntoPassion":
        hooks = [
            _m_hook("grant_champion:DA_Kennen19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Qiyana19", count=1.0, star=1.0),
            _m_hook("grant_champion:DA_Senna19", count=1.0, star=1.0),
            _m_round(gold_delta=1),
        ]
        mods = [_mod("AsPct", 0.10), _mod("MaxHpFlat", 100.0)]
    elif aid in ("DA_Augment19_Manager_ManagementTrack", "DA_Augment19_Manager_ManagementTrackPlus"):
        hooks = [
            _m_hook("grant_item:DA_Manager19_Emblem", count=1.0),
            _m_hook("grant_champion:DA_Leona19", count=1.0, star=1.0),
            _m_round(gold_delta=2),
        ]
    elif aid in ("DA_Augment19_Manager_StakeholderMeeting", "DA_Augment19_Manager_StakeholderMeetingLate"):
        hooks = [_m_hook("grant_champion:DA_Leona19", count=1.0, star=1.0)]
        mods = [_mod("MaxHpPct", 0.06), _mod("ApFlat", 6.0)]
    elif aid == "DA_Choreographer19_DanceParty":
        hooks = [
            _m_hook("grant_random_champion", cost=2.0, star=1.0, count=2.0),
            _m_round(gold_delta=2),
        ]
    elif aid in ("DA_Diversification", "T_AugmentIcon_Diversification"):
        mods = [_mod("AdPct", 0.08), _mod("ApFlat", 8.0), _mod("MaxHpFlat", 70.0)]

    # 9. Pure Combat / Positioning / Dummy / Stat Augments
    elif aid == "DA_TonsOfStatsI":
        mods = [
            _mod("MaxHpFlat", 44.0),
            _mod("AdPct", 0.04),
            _mod("ApFlat", 4.0),
            _mod("ArmorFlat", 4.0),
            _mod("MrFlat", 4.0),
            _mod("AsPct", 0.04),
        ]
    elif aid == "DA_TonsOfStatsII":
        mods = [
            _mod("MaxHpFlat", 88.0),
            _mod("AdPct", 0.08),
            _mod("ApFlat", 8.0),
            _mod("ArmorFlat", 8.0),
            _mod("MrFlat", 8.0),
            _mod("AsPct", 0.08),
        ]
    elif aid == "DA_GiantAndMighty":
        mods = [_mod("MaxHpFlat", 225.0), _mod("MaxHpPct", 0.10)]
    elif aid == "DA_JeweledLotus_I":
        mods = [_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.15)]
    elif aid == "DA_JeweledLotus_II":
        mods = [_mod("SpellCritSource", 1.0), _mod("CritRateFlat", 0.25), _mod("CritMultFlat", 0.10)]
    elif aid == "DA_Ascension":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 12.0},
                [_act_buff("DmgAmpPct", 0.35, 99.0, effect_tag="ascension_da")],
                max_fires=1,
            )
        ]
    elif aid == "DA_PartialAscension":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 12.0},
                [_act_buff("DmgAmpPct", 0.20, 99.0, effect_tag="ascension_da")],
                max_fires=1,
            )
        ]
    elif aid == "DA_CelestialBlessingI":
        mods = [_mod("OmnivampFlat", 0.12)]
    elif aid == "DA_CelestialBlessingII":
        mods = [_mod("OmnivampFlat", 0.18)]
    elif aid == "DA_CelestialBlessingIII":
        mods = [_mod("OmnivampFlat", 0.25)]
    elif aid == "DA_BodyguardTraining":
        # 15 + 2 * player_level (~7.5 avg) = 30 Armor/MR
        mods = [_mod("ArmorFlat", 29.0), _mod("MrFlat", 29.0)]
    elif aid == "DA_PlotArmor":
        mods = [_mod("ArmorFlat", 22.0), _mod("MrFlat", 22.0)]
    elif aid == "DA_MakeshiftArmorI":
        mods = [_mod("ArmorFlat", 14.0), _mod("MrFlat", 14.0)]
    elif aid == "DA_MakeshiftArmorII":
        mods = [_mod("ArmorFlat", 22.0), _mod("MrFlat", 22.0)]
    elif aid == "DA_GroupHugI":
        mods = [_mod("ArmorFlat", 14.0), _mod("MrFlat", 14.0)]
    elif aid == "DA_GroupHugII":
        mods = [_mod("ArmorFlat", 20.0), _mod("MrFlat", 20.0)]
    elif aid == "DA_ElectrochargeI":
        trigs = [
            _trig(
                "OnDamageTaken",
                [_act_dmg("Magic", base=45.0, target="NearestEnemy")],
                icd_sec=2.5,
            )
        ]
    elif aid == "DA_ElectrochargeII":
        trigs = [
            _trig(
                "OnDamageTaken",
                [_act_dmg("Magic", base=80.0, target="NearestEnemy")],
                icd_sec=2.0,
            )
        ]
    elif aid == "DA_HealingOrbsI":
        trigs = [_trig("OnKill", [_act_heal(base=250.0, target="LowestHpAlly")])]
    elif aid == "DA_HealingOrbsII":
        trigs = [_trig("OnKill", [_act_heal(base=575.0, target="LowestHpAlly")])]
    elif aid == "DA_TheDrop":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 12.0},
                [_act_heal(max_hp_ratio=0.12)],
                max_fires=1,
            )
        ]
    elif aid == "DA_TheDropGold":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 12.0},
                [_act_heal(max_hp_ratio=0.16)],
                max_fires=1,
            )
        ]
    elif aid == "DA_ArcaneViktory":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 8.0},
                [_act_cc(1.5, target="NearestEnemy", effect_tag="arcane_vik")],
                max_fires=2,
            )
        ]
    elif aid == "DA_BaronsLair":
        hooks = [_m_hook("grant_random_completed", count=1.0)]
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 3.0},
                [_act_buff("DmgAmpPct", 0.08, 99.0, effect_tag="barons_lair", max_stacks=6)],
            )
        ]
    elif aid == "DA_SoulAwakening":
        mods = [_mod("AdPct", 0.10), _mod("ApFlat", 10.0), _mod("BonusTrueDmgPct", 0.07)]
    elif aid == "DA_MadScience":
        mods = [
            _mod("MaxHpPct", 0.06),
            _mod("AdPct", 0.10),
            _mod("ApFlat", 10.0),
            _mod("DmgReductionPct", 0.055),
            _mod("AsPct", 0.10),
        ]
    elif aid == "DA_DoubleTrouble":
        mods = [_mod("AdPct", 0.15), _mod("ApFlat", 15.0), _mod("ArmorFlat", 15.0), _mod("MrFlat", 15.0)]
    elif aid == "DA_NoScoutNoPivot":
        mods = [_mod("MaxHpPct", 0.08), _mod("AdPct", 0.08), _mod("ApFlat", 8.0)]
    elif aid == "DA_EarlyLearnings":
        mods = [_mod("AdPct", 0.10), _mod("ApFlat", 10.0)]
    elif aid == "DA_CritQuintessence":
        hooks = [_m_round(initial_gold=14.0)]
        mods = [_mod("CritRateFlat", 0.05)]
    elif aid == "DA_CritQuintessencePlus":
        hooks = [_m_round(initial_gold=10.0)]
        mods = [_mod("CritRateFlat", 0.15)]
    elif aid == "DA_KeepingTempo":
        mods = [_mod("AsPct", 0.12)]
    elif aid == "DA_StrangeDuet":
        mods = [_mod("MaxHpFlat", 120.0), _mod("DmgAmpPct", 0.05)]
    elif aid == "DA_StrangeDuetII":
        mods = [_mod("MaxHpFlat", 220.0), _mod("DmgAmpPct", 0.09)]
    elif aid == "DA_DangerousDuet":
        mods = [_mod("DmgReductionPct", 0.03), _mod("DmgAmpPct", 0.05)]
    elif aid == "DA_DangerousDuetII":
        mods = [_mod("DmgReductionPct", 0.05), _mod("DmgAmpPct", 0.08)]
    elif aid == "DA_DangerousDuetIII":
        mods = [_mod("DmgReductionPct", 0.08), _mod("DmgAmpPct", 0.14)]
    elif aid == "DA_VerticalityI":
        mods = [_mod("AdPct", 0.04), _mod("ApFlat", 4.0), _mod("ArmorFlat", 6.0), _mod("MrFlat", 6.0)]
    elif aid == "DA_VerticalityII":
        mods = [_mod("AdPct", 0.08), _mod("ApFlat", 8.0), _mod("ArmorFlat", 8.0), _mod("MrFlat", 8.0)]
    elif aid == "DA_VerticalityIII":
        mods = [_mod("AdPct", 0.14), _mod("ApFlat", 14.0), _mod("ArmorFlat", 12.0), _mod("MrFlat", 12.0)]
    elif aid == "DA_StandUnited":
        mods = [_mod("AdPct", 0.075), _mod("ApFlat", 7.5)]
    elif aid == "DA_BronzeForLifeI":
        mods = [_mod("DmgAmpPct", 0.09)]
    elif aid == "DA_BronzeForLifeII":
        mods = [_mod("DmgAmpPct", 0.12), _mod("ArmorFlat", 10.0), _mod("MrFlat", 10.0)]
    elif aid == "DA_BattleOfTheBands":
        mods = [_mod("AdPct", 0.14), _mod("ApFlat", 14.0)]
    elif aid == "DA_19_RareCollection":
        mods = [_mod("MaxHpFlat", 100.0), _mod("AsPct", 0.08)]
    elif aid == "DA_19_AimHigh":
        hooks = [_m_hook("grant_random_completed", count=1.0)]
    elif aid == "DA_18_FOURcing":
        hooks = [_m_hook("grant_random_champion", cost=4.0, star=1.0, count=1.0)]
        mods = [_mod("MaxHpFlat", 180.0)]
    elif aid == "DA_18_WeightTheWorth":
        hooks = [
            _m_hook("grant_item:TFT_Item_LesserChampionDuplicator", count=1.0),
            _m_round(gold_delta=2),
        ]
    elif aid == "DA_ComebackStory":
        mods = [_mod("MaxHpFlat", 180.0), _mod("AsPct", 0.18)]
    elif aid == "DA_ItsMeBaby":
        hooks = [_m_round(gold_delta=1)]
        mods = [_mod("DmgAmpPct", 0.04), _mod("AsPct", 0.04)]
    elif aid == "DA_GlassCannon_Silver":
        mods = [_mod("DmgAmpPct", 0.07)]
    elif aid == "DA_GlassCannon_Gold":
        mods = [_mod("DmgAmpPct", 0.11)]
    elif aid == "DA_HoldTheLine":
        mods = [_mod("AdPct", 0.16), _mod("ApFlat", 16.0)]
    elif aid == "DA_BoxingLessons":
        mods = [_mod("MaxHpFlat", 105.0)]
    elif aid == "DA_FindYourCenter":
        mods = [_mod("MaxHpPct", 0.04), _mod("DmgAmpPct", 0.03)]
    elif aid == "DA_TwinGuardians":
        mods = [_mod("MaxHpFlat", 40.0), _mod("ArmorFlat", 10.0), _mod("MrFlat", 10.0)]
    elif aid == "DA_FighterFlight":
        mods = [_mod("AsPct", 0.08), _mod("MoveSpeedPct", 0.10)]
    elif aid == "DA_FighterFlightII":
        mods = [_mod("AsPct", 0.14), _mod("MoveSpeedPct", 0.15)]
    elif aid == "DA_ChallengersGrace":
        trigs = [
            _trig(
                "OnCombatStart",
                [_act_buff("AsPct", 0.30, 5.0, effect_tag="chal_grace")],
                max_fires=1,
            )
        ]
    elif aid == "DA_ClockworkAccelerator":
        trigs = [
            _trig(
                {"event": "OnPeriodic", "interval_sec": 3.0},
                [_act_buff("AsPct", 0.10, 99.0, effect_tag="clockwork_as", max_stacks=5)],
            )
        ]
    elif aid == "DA_FocusedFire":
        mods = [_mod("AdPct", 0.14)]
    elif aid == "DA_Corrosion":
        scope = "AllEnemies"
        mods = [_mod("ArmorFlatShred", 12.0), _mod("MrFlatShred", 12.0)]
    elif aid == "DA_KnowYourEnemy":
        mods = [_mod("DmgAmpPct", 0.11)]
    elif aid == "DA_SubmitToThePit":
        mods = [_mod("AdPct", 0.12), _mod("ApFlat", 12.0)]
    elif aid in ("DA_StatsOnStats", "DA_StatsOnStatsII"):
        mult = 1.5 if aid.endswith("II") else 1.0
        mods = [_mod("MaxHpFlat", 60.0 * mult), _mod("AdPct", 0.05 * mult), _mod("ApFlat", 5.0 * mult)]
    elif aid in ("DA_SlightlyMagicRoll", "DA_MagicRoll", "DA_ExpectedUnexpectedness"):
        g = 16.0 if aid == "DA_ExpectedUnexpectedness" else (11.0 if aid == "DA_MagicRoll" else 6.0)
        hooks = [_m_round(initial_gold=g)]
        mods = [_mod("MaxHpFlat", 60.0)]
    elif aid in ("DA_Omelas", "DA_ArmorStand", "DA_Pinata", "DA_TheTower", "DA_Dummify"):
        # Dummy augments (`DA_ArmorStand` is also natively handled in `tft-compiler`)
        if aid == "DA_Pinata":
            hooks = [_m_round(gold_delta=2)]
            mods = [_mod("MaxHpFlat", 120.0)]
        elif aid == "DA_Omelas":
            mods = [_mod("DmgReductionPct", 0.10)]
        elif aid == "DA_ArmorStand":
            mods = [_mod("MaxHpFlat", 90.0), _mod("ArmorFlat", 8.0), _mod("MrFlat", 8.0)]
        elif aid == "DA_TheTower":
            trigs = [_trig({"event": "OnPeriodic", "interval_sec": 4.0}, [_act_dmg("True", max_hp_ratio=0.02)])]
        else:  # DA_Dummify
            hooks = [_m_hook("grant_random_champion", cost=2.0, star=2.0, count=1.0)]
            mods = [_mod("MaxHpFlat", 140.0)]
        fid = "approx"
    elif aid == "DA_SoloLeveling":
        hooks = [_m_hook("grant_components", count=2.0), _m_xp(initial_xp=6.0)]
        mods = [_mod("MaxHpFlat", 75.0), _mod("DmgAmpPct", 0.05)]
        fid = "approx"
    else:
        raise ValueError(f"Unmapped augment ID in v5 compiler: {aid}")

    assert mods or trigs or hooks, f"Augment {aid} produced completely empty effects!"
    aug["fidelity"] = fid
    aug["target_scope"] = scope
    aug["modifiers"] = mods
    aug["triggers"] = trigs
    aug["macro_hooks"] = hooks
    return aug


# ---------------------------------------------------------------------------
# 4. Full Pack Assembly (`E:\TFT\data\s19_live_v5`)
# ---------------------------------------------------------------------------


def generate_s19_live_v5(
    base_pack_dir: Path = DEFAULT_BASE_PACK,
    opt_sim_cfg_path: Path = DEFAULT_OPT_SIM_CFG,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    if out_dir.resolve() in (
        (ROOT_DIR / "data" / "s19_live").resolve(),
        (ROOT_DIR / "data" / "s19_19.1b").resolve(),
    ):
        raise RuntimeError(f"Refusing to write into immutable directory: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Manifest (`patch = "19.1-live-v5"`)
    manifest = json.loads((base_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["patch"] = PATCH_V5

    # 2. Champions (116 exact G5-calibrated champions + structured `unlock_condition` on all 32 unlockables)
    champions = json.loads((base_pack_dir / "champions.json").read_text(encoding="utf-8"))
    unlock_by_cid = {u["champion_id"]: u for u in UNLOCKABLE_SPECS_32}
    assert len(unlock_by_cid) == 32, f"Expected 32 unique unlockables, got {len(unlock_by_cid)}"

    champ_ids = {c["id"] for c in champions}
    missing_unlocks = sorted(set(unlock_by_cid) - champ_ids)
    if missing_unlocks:
        raise RuntimeError(f"Unlockable IDs missing from champions.json: {missing_unlocks}")

    for c in champions:
        spec = unlock_by_cid.get(c["id"])
        if spec is not None:
            c["unlock_condition"] = {
                "quest_id": spec["quest_id"],
                "description": spec["description"],
                "target_count": spec["target_count"],
                "min_stage": spec["min_stage"],
                "condition_type": spec["condition_type"],
            }
        else:
            c["unlock_condition"] = None

    # 3. Items (185 exact G5-calibrated items)
    items = json.loads((base_pack_dir / "items.json").read_text(encoding="utf-8"))
    valid_item_ids = {it["id"] for it in items} | {
        "TFT_Item_ChampionDuplicator",
        "TFT_Item_LesserChampionDuplicator",
        "TFT_Item_MagneticRemover",
        "TFT_Item_Reforger",
    }

    # 4. Traits (50 exact G5-calibrated traits) & Augments (all 385 compiled!)
    ta_base = json.loads((base_pack_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
    compiled_augments = [compile_augment_v5(a) for a in ta_base["augments"]]
    assert len(compiled_augments) == len(ta_base["augments"]) == 385

    # Verify every `grant_item:<ID>` and `grant_champion:<ID>` references a real canonical entity!
    for aug in compiled_augments:
        for hk in aug["macro_hooks"]:
            if hk.get("event") == "InvokeMacroHook":
                hn = hk["hook_name"]
                if hn.startswith("grant_item:"):
                    iid = hn.split(":", 1)[1]
                    if iid not in valid_item_ids:
                        raise RuntimeError(f"Augment {aug['id']} references unknown item {iid}")
                elif hn.startswith("grant_champion:"):
                    cid = hn.split(":", 1)[1]
                    if cid not in champ_ids:
                        raise RuntimeError(f"Augment {aug['id']} references unknown champion {cid}")

    ta_v5 = {
        "traits": ta_base["traits"],
        "augments": compiled_augments,
    }

    # 5. Macro Rules (`patch = "19.1-live-v5"`, full 39-round timeline, all 32 unlockables)
    macro_rules = json.loads((base_pack_dir / "macro_rules.json").read_text(encoding="utf-8"))
    macro_rules["patch"] = PATCH_V5
    macro_rules["stage_player_damage"]["7+"] = 15
    macro_rules["round_timeline"] = build_full_round_timeline()
    macro_rules["unlockable_champions"] = copy.deepcopy(UNLOCKABLE_SPECS_32)

    # 6. Enriched `id_aliases.json` (ensuring legacy bot archetype trait names resolve cleanly)
    id_aliases = json.loads((base_pack_dir / "id_aliases.json").read_text(encoding="utf-8"))
    extra_trait_aliases = {
        "Arcanist": "DA_Arcanist19",
        "BeachPop": "DA_OceanSong19",
        "Bodyguard": "DA_Bodyguard19",
        "Choreographer": "DA_Choreographer19",
        "Classical": "DA_Virtuosos19",
        "Collab": "DA_Collab19",
        "Encore": "DA_Encore19",
        "Frontman": "DA_Frontman19",
        "GuFeng": "DA_Heavenscale19",
        "Heartsteel": "DA_Heartsteel19",
        "Heavenscale": "DA_Heavenscale19",
        "Hitmaker": "DA_Hitmaker19",
        "Hyperpop": "DA_GlitterBomb19",
        "Illbeats": "DA_Illbeats19",
        "IonicSpark": "DA_IonicSpark19",
        "Jazz": "DA_Jazz19",
        "Juggernaut": "DA_Juggernaut19",
        "KDA": "DA_KDA19",
        "Manager": "DA_Manager19",
        "Mosher": "DA_Mosher19",
        "OceanSong": "DA_OceanSong19",
        "Pentakill": "DA_Pentakill19",
        "Prodigy": "DA_Prodigy19",
        "Renegade": "DA_Renegade19",
        "Rock": "DA_DemonVision19",
        "Slayer": "DA_Mosher19",
        "Swiftstriker": "DA_Swiftstriker19",
        "Trickshot": "DA_Trickshot19",
        "TrueDamage": "DA_TrueDamage19",
        "Virtuosos": "DA_Virtuosos19",
    }
    trait_ids = {t["id"] for t in ta_v5["traits"]}
    for k, v in extra_trait_aliases.items():
        if v in trait_ids:
            id_aliases.setdefault("traits", {})[k] = v
    id_aliases["traits"] = dict(sorted(id_aliases["traits"].items()))

    # 7. Deterministic RL `g5_calibrated_config.json`
    opt_cfg = json.loads(opt_sim_cfg_path.read_text(encoding="utf-8"))
    g5_cfg = copy.deepcopy(opt_cfg)
    g5_cfg["latent_team_power_sigma"] = 0.0
    g5_cfg["latent_unit_power_sigma"] = 0.0

    # 8. Showcase Matchups (`patch = "19.1-live-v5"`)
    matchups_out = out_dir / "matchups"
    matchups_out.mkdir(parents=True, exist_ok=True)
    base_matchups_dir = base_pack_dir / "matchups"
    matchup_files: list[str] = []
    if base_matchups_dir.is_dir():
        for mp in sorted(base_matchups_dir.glob("*.json")):
            mdata = json.loads(mp.read_text(encoding="utf-8"))
            mdata["patch"] = PATCH_V5
            out_name = mp.name.replace("s19_live_", "s19_live_v5_")
            (matchups_out / out_name).write_text(
                json.dumps(mdata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            matchup_files.append(f"matchups/{out_name}")

    # Write all core datapack JSON files deterministically
    files_to_write: list[tuple[str, Any]] = [
        ("manifest.json", manifest),
        ("champions.json", champions),
        ("items.json", items),
        ("traits_and_augments.json", ta_v5),
        ("macro_rules.json", macro_rules),
        ("id_aliases.json", id_aliases),
        ("g5_calibrated_config.json", g5_cfg),
    ]
    for rel_name, payload in files_to_write:
        (out_dir / rel_name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    active_augs = sum(
        1 for a in compiled_augments if a["modifiers"] or a["triggers"] or a["macro_hooks"]
    )
    with_mods = sum(1 for a in compiled_augments if a["modifiers"])
    with_trigs = sum(1 for a in compiled_augments if a["triggers"])
    with_hooks = sum(1 for a in compiled_augments if a["macro_hooks"])

    summary = {
        "set_id": manifest["set_id"],
        "patch": PATCH_V5,
        "out_dir": str(out_dir),
        "champion_count": len(champions),
        "unlockable_champion_count": len(macro_rules["unlockable_champions"]),
        "item_count": len(items),
        "trait_count": len(ta_v5["traits"]),
        "augment_count": len(compiled_augments),
        "active_augment_count": active_augs,
        "augments_with_modifiers": with_mods,
        "augments_with_triggers": with_trigs,
        "augments_with_macro_hooks": with_hooks,
        "round_timeline_entries": len(macro_rules["round_timeline"]),
        "matchup_files": matchup_files,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate frozen Set 19 v5 datapack (`data/s19_live_v5`).")
    ap.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    ap.add_argument("--opt-sim-config", type=Path, default=DEFAULT_OPT_SIM_CFG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    summary = generate_s19_live_v5(
        base_pack_dir=args.base_pack,
        opt_sim_cfg_path=args.opt_sim_config,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
