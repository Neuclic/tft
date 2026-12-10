"""Canonical tft-schema JSON contract constants and referential integrity validator.

Mirrors the validation rules of `crates/tft-schema` in pure Python 3.11 stdlib so
extraction, patch-diffing, and curation scripts can audit data packs offline without
requiring a Rust build step.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FIDELITIES: frozenset[str] = frozenset({"exact", "approx", "todo"})
ROLES: frozenset[str] = frozenset(
    {"Tank", "Fighter", "Assassin", "Marksman", "Caster", "Specialist"}
)
DAMAGE_TYPES: frozenset[str] = frozenset({"Physical", "Magic", "True"})
DAMAGE_SOURCE_TAGS: frozenset[str] = frozenset(
    {"BasicAttack", "Spell", "ItemProc", "Burn", "Bleed", "Reflect"}
)
CC_POLICIES: frozenset[str] = frozenset({"Continue", "PauseWindup", "AbortChannel"})
FORMULA_SCALES: frozenset[str] = frozenset(
    {"Flat", "ApPct", "AdRatio", "ApRatio", "TargetMaxHpRatio", "CasterMaxHpRatio"}
)
ITEM_CATEGORIES: frozenset[str] = frozenset(
    {"Component", "Completed", "Radiant", "Artifact", "Emblem", "Consumable"}
)
TARGET_SCOPES: frozenset[str] = frozenset({"TraitHolders", "AllAllies", "AllEnemies"})
AUGMENT_TIERS: frozenset[str] = frozenset({"Silver", "Gold", "Prismatic"})
AUGMENT_KINDS: frozenset[str] = frozenset({"Combat", "Economy", "Trait", "RuleBreaker"})
SIMPLE_TARGET_SELECTORS: frozenset[str] = frozenset(
    {"CurrentTarget", "NearestEnemy", "FarthestEnemy", "LowestHpEnemy", "Self", "SelfUnit"}
)
TRIGGER_TARGETS: frozenset[str] = frozenset(
    {"SelfUnit", "EventOther", "CurrentTarget", "NearestEnemy", "LowestHpAlly"}
)
UNTARGETABLE_STATES: frozenset[str] = frozenset(
    {"Targetable", "UntargetableByAttack", "UntargetableAll"}
)

STAT_KINDS: frozenset[str] = frozenset(
    {
        # Layer 2: flat pools
        "MaxHpFlat",
        "AdFlat",
        "ApFlat",
        "ArmorFlat",
        "MrFlat",
        "CritRateFlat",
        "CritMultFlat",
        "ManaAmpFlat",
        "HealShieldPowerFlat",
        "OmnivampFlat",
        "FlatDr",
        "MoveSpeedPct",
        "ArmorFlatShred",
        "MrFlatShred",
        "ArmorPctShred",
        "MrPctShred",
        "ArmorIgnoreRatio",
        "MrIgnoreRatio",
        "VulnerablePct",
        "DmgReductionPct",
        "WeaknessPct",
        "SpellCritSource",
        "Unstoppable",
        # Layer 3: pct additive pools
        "MaxHpPct",
        "AdPct",
        "AsPct",
        "DmgAmpPct",
        # Layer 4: all-source scalar amp
        "AllSourceAdAmp",
        "AllSourceApAmp",
        # Layer 5: unidirectional conversion
        "BonusAsToAdRatio",
        "ArmorToApRatio",
        "MrToApRatio",
        "MaxHpToAdRatio",
        # Layer 6: overrides & caps
        "FixedAsOverride",
        "AsCapOverride",
    }
)

ABILITY_STEP_OPS: frozenset[str] = frozenset(
    {
        "Wait",
        "SetNumReg",
        "SelectTarget",
        "DealDamage",
        "SpawnProjectile",
        "ApplyShield",
        "ApplyHeal",
        "ApplyBuff",
        "SpawnZone",
        "DashBehindTarget",
        "RepeatSteps",
        "GrantManaFromReg",
        "InvokeCombatHook",
    }
)

BASE_COMPONENT_IDS: tuple[str, ...] = (
    "TFT_Item_BFSword",
    "TFT_Item_RecurveBow",
    "TFT_Item_NeedlesslyLargeRod",
    "TFT_Item_TearOfTheGoddess",
    "TFT_Item_ChainVest",
    "TFT_Item_NegatronCloak",
    "TFT_Item_GiantsBelt",
    "TFT_Item_SparringGloves",
    "TFT_Item_Spatula",
)


@dataclass
class FidelityCounts:
    exact: int = 0
    approx: int = 0
    todo: int = 0

    def add(self, fidelity: str) -> None:
        if fidelity == "exact":
            self.exact += 1
        elif fidelity == "approx":
            self.approx += 1
        elif fidelity == "todo":
            self.todo += 1

    @property
    def total(self) -> int:
        return self.exact + self.approx + self.todo

    @property
    def exact_pct(self) -> float:
        return (100.0 * self.exact / self.total) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact": self.exact,
            "approx": self.approx,
            "todo": self.todo,
            "total": self.total,
            "exact_pct": round(self.exact_pct, 2),
        }


@dataclass
class DataPackAuditReport:
    set_id: str
    patch: str
    champions: FidelityCounts = field(default_factory=FidelityCounts)
    items: FidelityCounts = field(default_factory=FidelityCounts)
    traits: FidelityCounts = field(default_factory=FidelityCounts)
    augments: FidelityCounts = field(default_factory=FidelityCounts)
    matchup_count: int = 0
    unlockable_count: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def overall(self) -> FidelityCounts:
        out = FidelityCounts()
        for bucket in (self.champions, self.items, self.traits, self.augments):
            out.exact += bucket.exact
            out.approx += bucket.approx
            out.todo += bucket.todo
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "patch": self.patch,
            "champions": self.champions.to_dict(),
            "items": self.items.to_dict(),
            "traits": self.traits.to_dict(),
            "augments": self.augments.to_dict(),
            "overall": self.overall.to_dict(),
            "matchup_count": self.matchup_count,
            "unlockable_count": self.unlockable_count,
            "error_count": len(self.errors),
            "errors": self.errors,
        }

    def format_summary(self) -> str:
        ov = self.overall
        lines = [
            f"=== TFT Data Pack Audit ({self.set_id} / patch {self.patch}) ===",
            f"  Champions : {self.champions.total:3d}  "
            f"(exact={self.champions.exact}, approx={self.champions.approx}, todo={self.champions.todo}, "
            f"{self.champions.exact_pct:.1f}% exact; unlockables={self.unlockable_count})",
            f"  Items     : {self.items.total:3d}  "
            f"(exact={self.items.exact}, approx={self.items.approx}, todo={self.items.todo}, "
            f"{self.items.exact_pct:.1f}% exact)",
            f"  Traits    : {self.traits.total:3d}  "
            f"(exact={self.traits.exact}, approx={self.traits.approx}, todo={self.traits.todo}, "
            f"{self.traits.exact_pct:.1f}% exact)",
            f"  Augments  : {self.augments.total:3d}  "
            f"(exact={self.augments.exact}, approx={self.augments.approx}, todo={self.augments.todo}, "
            f"{self.augments.exact_pct:.1f}% exact)",
            f"  Overall   : {ov.total:3d}  "
            f"(exact={ov.exact}, approx={ov.approx}, todo={ov.todo}, {ov.exact_pct:.1f}% exact)",
            f"  Matchups  : {self.matchup_count}",
            f"  Errors    : {len(self.errors)}",
        ]
        return "\n".join(lines)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_target_selector(selector: Any, ctx: str, errors: list[str]) -> None:
    if isinstance(selector, str):
        if selector not in SIMPLE_TARGET_SELECTORS:
            errors.append(f"{ctx}: invalid target selector '{selector}'")
    elif isinstance(selector, dict):
        if "UnitReg" in selector and isinstance(selector["UnitReg"], int) and 0 <= selector["UnitReg"] <= 3:
            return
        errors.append(f"{ctx}: invalid structured target selector {selector!r}")
    else:
        errors.append(f"{ctx}: target selector must be string or {{UnitReg: u8}}, got {selector!r}")


def _validate_value_ref(ref: Any, spell_vars: dict[str, Any], ctx: str, errors: list[str]) -> None:
    if _is_number(ref):
        return
    if isinstance(ref, dict) and set(ref.keys()) == {"var"} and isinstance(ref["var"], str):
        vname = ref["var"]
        if vname not in spell_vars:
            errors.append(f"{ctx}: references unknown spell var '{vname}'")
        return
    errors.append(f"{ctx}: invalid ValueRef {ref!r}")


def _validate_formula(formula: Any, spell_vars: dict[str, Any], ctx: str, errors: list[str]) -> None:
    if not isinstance(formula, list) or not formula:
        errors.append(f"{ctx}: formula must be a non-empty list")
        return
    for idx, term in enumerate(formula):
        tctx = f"{ctx}.formula[{idx}]"
        if not isinstance(term, dict):
            errors.append(f"{tctx}: term must be an object")
            continue
        scale = term.get("scale")
        if scale not in FORMULA_SCALES:
            errors.append(f"{tctx}: invalid scale '{scale}'")
        has_var = term.get("var") is not None
        has_lit = term.get("literal") is not None
        if has_var == has_lit:
            errors.append(f"{tctx}: must specify exactly one of 'var' or 'literal'")
        if has_var:
            vname = term["var"]
            if vname not in spell_vars:
                errors.append(f"{tctx}: references unknown spell var '{vname}'")
        if has_lit and not _is_number(term["literal"]):
            errors.append(f"{tctx}: literal must be finite number")


def _validate_modifiers(modifiers: Any, ctx: str, errors: list[str]) -> None:
    if not isinstance(modifiers, list):
        errors.append(f"{ctx}: modifiers must be a list")
        return
    for idx, mod in enumerate(modifiers):
        if not isinstance(mod, dict):
            errors.append(f"{ctx}.modifiers[{idx}]: must be object")
            continue
        stat = mod.get("stat")
        if stat not in STAT_KINDS:
            errors.append(f"{ctx}.modifiers[{idx}]: unknown StatKind '{stat}'")
        if not _is_number(mod.get("value")):
            errors.append(f"{ctx}.modifiers[{idx}]: value must be finite number")


def _validate_steps(steps: Any, spell_vars: dict[str, Any], ctx: str, errors: list[str]) -> None:
    if not isinstance(steps, list) or not steps:
        errors.append(f"{ctx}: steps must be a non-empty list")
        return
    for idx, step in enumerate(steps):
        sctx = f"{ctx}.steps[{idx}]"
        if not isinstance(step, dict):
            errors.append(f"{sctx}: step must be an object")
            continue
        op = step.get("op")
        if op not in ABILITY_STEP_OPS:
            errors.append(f"{sctx}: unknown AbilityStep op '{op}'")
            continue

        if "target" in step and step["target"] is not None:
            _validate_target_selector(step["target"], f"{sctx}.target", errors)

        if op == "Wait":
            if not _is_number(step.get("duration_sec")) or step["duration_sec"] < 0:
                errors.append(f"{sctx}: Wait.duration_sec must be >= 0")
        elif op == "SetNumReg":
            reg = step.get("reg")
            if not isinstance(reg, int) or not (0 <= reg <= 3):
                errors.append(f"{sctx}: SetNumReg.reg must be in 0..=3")
            if not _is_number(step.get("value")):
                errors.append(f"{sctx}: SetNumReg.value must be number")
        elif op == "SelectTarget":
            _validate_target_selector(step.get("selector"), f"{sctx}.selector", errors)
            reg = step.get("save_unit_reg")
            if not isinstance(reg, int) or not (0 <= reg <= 3):
                errors.append(f"{sctx}: SelectTarget.save_unit_reg must be in 0..=3")
        elif op in ("DealDamage", "SpawnProjectile"):
            if step.get("damage_type") not in DAMAGE_TYPES:
                errors.append(f"{sctx}: invalid damage_type '{step.get('damage_type')}'")
            if step.get("source_tag", "Spell") not in DAMAGE_SOURCE_TAGS:
                errors.append(f"{sctx}: invalid source_tag '{step.get('source_tag')}'")
            _validate_formula(step.get("formula"), spell_vars, sctx, errors)
            if op == "SpawnProjectile":
                spd = step.get("speed_hex_per_sec")
                if not _is_number(spd) or spd <= 0:
                    errors.append(f"{sctx}: SpawnProjectile.speed_hex_per_sec must be > 0")
        elif op == "ApplyShield":
            if "base" in step and step["base"] is not None:
                _validate_value_ref(step["base"], spell_vars, f"{sctx}.base", errors)
            if "max_hp_ratio" in step and step["max_hp_ratio"] is not None:
                _validate_value_ref(step["max_hp_ratio"], spell_vars, f"{sctx}.max_hp_ratio", errors)
            if "ap_ratio" in step and step["ap_ratio"] is not None:
                _validate_value_ref(step["ap_ratio"], spell_vars, f"{sctx}.ap_ratio", errors)
            if not _is_number(step.get("duration_sec")) or step["duration_sec"] <= 0:
                errors.append(f"{sctx}: ApplyShield.duration_sec must be > 0")
        elif op == "ApplyHeal":
            if "base" in step and step["base"] is not None:
                _validate_value_ref(step["base"], spell_vars, f"{sctx}.base", errors)
            if "max_hp_ratio" in step and step["max_hp_ratio"] is not None:
                _validate_value_ref(step["max_hp_ratio"], spell_vars, f"{sctx}.max_hp_ratio", errors)
            if "ap_ratio" in step and step["ap_ratio"] is not None:
                _validate_value_ref(step["ap_ratio"], spell_vars, f"{sctx}.ap_ratio", errors)
        elif op == "ApplyBuff":
            policy = step.get("policy")
            if not isinstance(policy, dict) or policy.get("policy") not in (
                "StackCount",
                "ExclusiveStrongestActive",
                "RefreshDuration",
                "IndependentShieldQueue",
                "CrowdControlEnvelope",
                "DynamicAura",
            ):
                errors.append(f"{sctx}: ApplyBuff.policy must be tagged {{'policy': ...}}, got {policy!r}")
            bkind = step.get("kind")
            if not isinstance(bkind, dict) or bkind.get("kind") not in (
                "Stat",
                "Shield",
                "CrowdControl",
                "Burn",
                "GrievousWounds",
                "Untargetable",
            ):
                errors.append(f"{sctx}: ApplyBuff.kind must be tagged {{'kind': ...}}, got {bkind!r}")
            elif bkind.get("kind") == "Stat":
                if bkind.get("stat") not in STAT_KINDS:
                    errors.append(f"{sctx}: ApplyBuff.kind.stat invalid '{bkind.get('stat')}'")
                _validate_value_ref(bkind.get("value"), spell_vars, f"{sctx}.kind.value", errors)
            if "duration_sec" in step:
                _validate_value_ref(step["duration_sec"], spell_vars, f"{sctx}.duration_sec", errors)
        elif op == "SpawnZone":
            if step.get("damage_type") not in DAMAGE_TYPES:
                errors.append(f"{sctx}: SpawnZone invalid damage_type")
            _validate_formula(step.get("formula"), spell_vars, sctx, errors)
            for fld in ("radius_hex", "duration_sec", "tick_interval_sec"):
                if not _is_number(step.get(fld)) or step[fld] <= 0:
                    errors.append(f"{sctx}: SpawnZone.{fld} must be > 0")
        elif op == "DashBehindTarget":
            if not _is_number(step.get("speed_hex_per_sec")) or step["speed_hex_per_sec"] <= 0:
                errors.append(f"{sctx}: DashBehindTarget.speed_hex_per_sec must be > 0")
            on_pass = step.get("on_pass_enemy")
            if on_pass:
                _validate_steps(on_pass, spell_vars, f"{sctx}.on_pass_enemy", errors)
        elif op == "RepeatSteps":
            times = step.get("times")
            if not isinstance(times, int) or times < 1:
                errors.append(f"{sctx}: RepeatSteps.times must be int >= 1")
            if not _is_number(step.get("interval_sec")) or step["interval_sec"] < 0:
                errors.append(f"{sctx}: RepeatSteps.interval_sec must be >= 0")
            _validate_steps(step.get("body"), spell_vars, f"{sctx}.body", errors)
        elif op == "GrantManaFromReg":
            reg = step.get("reg")
            if not isinstance(reg, int) or not (0 <= reg <= 3):
                errors.append(f"{sctx}: GrantManaFromReg.reg must be in 0..=3")
            mvar = step.get("multiply_var")
            if not isinstance(mvar, str) or mvar not in spell_vars:
                errors.append(f"{sctx}: GrantManaFromReg.multiply_var '{mvar}' not in spell.vars")
        elif op == "InvokeCombatHook":
            if not isinstance(step.get("hook_name"), str) or not step["hook_name"]:
                errors.append(f"{sctx}: InvokeCombatHook requires non-empty string hook_name")
            hvars = step.get("vars")
            if hvars is not None:
                if not isinstance(hvars, dict):
                    errors.append(f"{sctx}: InvokeCombatHook.vars must be object")
                else:
                    for hk, hv in hvars.items():
                        _validate_value_ref(hv, spell_vars, f"{sctx}.vars.{hk}", errors)


TRIGGER_EVENTS: frozenset[str] = frozenset(
    {
        "OnCombatStart",
        "OnBasicAttackStart",
        "OnBasicAttackHit",
        "OnSpellCast",
        "OnDamageDealt",
        "OnDamageTaken",
        "OnKill",
        "OnHpBelowRatio",
        "OnPeriodic",
    }
)


def _validate_triggers(triggers: Any, ctx: str, errors: list[str]) -> None:
    if not isinstance(triggers, list):
        errors.append(f"{ctx}: triggers must be a list")
        return
    for idx, trig in enumerate(triggers):
        tctx = f"{ctx}.triggers[{idx}]"
        if not isinstance(trig, dict):
            errors.append(f"{tctx}: trigger must be object")
            continue
        ev = trig.get("event")
        if isinstance(ev, str):
            ev_name = ev
            ev_obj: dict[str, Any] = {}
        elif isinstance(ev, dict):
            ev_name = ev.get("event")
            ev_obj = ev
        else:
            errors.append(f"{tctx}: invalid event {ev!r}")
            continue
        if ev_name not in TRIGGER_EVENTS:
            errors.append(f"{tctx}: unknown trigger event '{ev_name}'")
        elif ev_name == "OnHpBelowRatio":
            ratio = ev_obj.get("ratio")
            if not _is_number(ratio) or not (0.0 < ratio < 1.0):
                errors.append(f"{tctx}: OnHpBelowRatio.ratio must be in (0, 1)")
        elif ev_name == "OnPeriodic":
            interval = ev_obj.get("interval_sec")
            if not _is_number(interval) or interval <= 0.0:
                errors.append(f"{tctx}: OnPeriodic.interval_sec must be > 0")
        sf = trig.get("source_filter")
        if sf is not None and sf not in DAMAGE_SOURCE_TAGS:
            errors.append(f"{tctx}: invalid source_filter '{sf}'")
        dtf = trig.get("damage_type_filter")
        if dtf is not None and dtf not in DAMAGE_TYPES:
            errors.append(f"{tctx}: invalid damage_type_filter '{dtf}'")


def validate_datapack(pack_dir: Path | str) -> DataPackAuditReport:
    """Loads and validates all files in a TFT season data pack directory."""
    root = Path(pack_dir)
    errors: list[str] = []

    def _load_json(rel: str) -> Any:
        p = root / rel
        if not p.exists():
            errors.append(f"missing required file: {rel}")
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in {rel}: {exc}")
            return None

    manifest = _load_json("manifest.json")
    champions = _load_json("champions.json")
    items = _load_json("items.json")
    traits_augments = _load_json("traits_and_augments.json")
    macro_rules = _load_json("macro_rules.json")

    set_id = manifest.get("set_id", "UNKNOWN") if isinstance(manifest, dict) else "UNKNOWN"
    patch = manifest.get("patch", "UNKNOWN") if isinstance(manifest, dict) else "UNKNOWN"
    report = DataPackAuditReport(set_id=set_id, patch=patch)

    # 1. Validate manifest.json
    if isinstance(manifest, dict):
        board = manifest.get("board", {})
        if board.get("rows") != 8 or board.get("cols") != 7:
            errors.append(f"manifest.board must be 8x7, got {board!r}")
        if not _is_number(board.get("base_move_sec_per_hex")) or board["base_move_sec_per_hex"] <= 0:
            errors.append("manifest.board.base_move_sec_per_hex must be > 0")
        ot = manifest.get("overtime", {})
        if ot.get("start_sec", 0) <= 0 or ot.get("hard_draw_sec", 0) <= ot.get("start_sec", 0):
            errors.append("manifest.overtime requires 0 < start_sec < hard_draw_sec")
        roles_map = manifest.get("roles", {})
        for role in ROLES:
            if role not in roles_map:
                errors.append(f"manifest.roles missing required role '{role}'")
    else:
        errors.append("manifest.json must be an object")

    # 2. Validate traits_and_augments.json first so champion & item cross-refs work
    trait_ids: set[str] = set()
    augment_ids: set[str] = set()
    if isinstance(traits_augments, dict):
        traits_list = traits_augments.get("traits", [])
        augments_list = traits_augments.get("augments", [])
        if not isinstance(traits_list, list):
            errors.append("traits_and_augments.traits must be a list")
        else:
            for idx, tr in enumerate(traits_list):
                tid = tr.get("id")
                tctx = f"traits[{idx}]({tid})"
                if not isinstance(tid, str) or not tid:
                    errors.append(f"{tctx}: missing id")
                elif tid in trait_ids:
                    errors.append(f"{tctx}: duplicate trait id '{tid}'")
                else:
                    trait_ids.add(tid)
                fid = tr.get("fidelity")
                if fid not in FIDELITIES:
                    errors.append(f"{tctx}: invalid fidelity '{fid}'")
                else:
                    report.traits.add(fid)
                bps = tr.get("breakpoints", [])
                if not isinstance(bps, list) or not bps:
                    errors.append(f"{tctx}: must have >= 1 breakpoint")
                prev_min = 0
                for bidx, bp in enumerate(bps):
                    mu = bp.get("min_units", 0)
                    if not isinstance(mu, int) or mu <= prev_min:
                        errors.append(f"{tctx}.breakpoints[{bidx}]: min_units must strictly increase")
                    prev_min = mu
                    if bp.get("target_scope", "TraitHolders") not in TARGET_SCOPES:
                        errors.append(f"{tctx}.breakpoints[{bidx}]: invalid target_scope")
                    _validate_modifiers(bp.get("modifiers", []), f"{tctx}.breakpoints[{bidx}]", errors)

        if not isinstance(augments_list, list):
            errors.append("traits_and_augments.augments must be a list")
        else:
            for idx, aug in enumerate(augments_list):
                aid = aug.get("id")
                actx = f"augments[{idx}]({aid})"
                if not isinstance(aid, str) or not aid:
                    errors.append(f"{actx}: missing id")
                elif aid in augment_ids:
                    errors.append(f"{actx}: duplicate augment id '{aid}'")
                else:
                    augment_ids.add(aid)
                fid = aug.get("fidelity")
                if fid not in FIDELITIES:
                    errors.append(f"{actx}: invalid fidelity '{fid}'")
                else:
                    report.augments.add(fid)
                if aug.get("tier") not in AUGMENT_TIERS:
                    errors.append(f"{actx}: invalid tier '{aug.get('tier')}'")
                if aug.get("kind") not in AUGMENT_KINDS:
                    errors.append(f"{actx}: invalid kind '{aug.get('kind')}'")
                if aug.get("target_scope", "AllAllies") not in TARGET_SCOPES:
                    errors.append(f"{actx}: invalid target_scope")
                _validate_modifiers(aug.get("modifiers", []), actx, errors)
    else:
        errors.append("traits_and_augments.json must be an object")

    # 3. Validate champions.json
    champion_ids: set[str] = set()
    if isinstance(champions, list):
        for idx, ch in enumerate(champions):
            cid = ch.get("id")
            cctx = f"champions[{idx}]({cid})"
            if not isinstance(cid, str) or not cid:
                errors.append(f"{cctx}: missing id")
            elif cid in champion_ids:
                errors.append(f"{cctx}: duplicate champion id '{cid}'")
            else:
                champion_ids.add(cid)

            fid = ch.get("fidelity")
            if fid not in FIDELITIES:
                errors.append(f"{cctx}: invalid fidelity '{fid}'")
            else:
                report.champions.add(fid)

            if ch.get("unlock_condition") is not None:
                report.unlockable_count += 1

            cost = ch.get("cost")
            if not isinstance(cost, int) or cost not in (1, 2, 3, 4, 5, 7):
                errors.append(f"{cctx}: unexpected cost {cost!r}")

            if ch.get("role") not in ROLES:
                errors.append(f"{cctx}: invalid role '{ch.get('role')}'")

            ch_traits = ch.get("traits", [])
            if not isinstance(ch_traits, list) or not ch_traits:
                errors.append(f"{cctx}: traits must be non-empty list")
            else:
                for tr_id in ch_traits:
                    if tr_id not in trait_ids:
                        errors.append(f"{cctx}: unknown trait '{tr_id}'")

            stats = ch.get("stats", {})
            for arr_name in ("hp", "ad"):
                arr = stats.get(arr_name)
                if not isinstance(arr, list) or len(arr) not in (3, 4):
                    errors.append(f"{cctx}.stats.{arr_name}: must have 3 or 4 star entries")
                elif not all(_is_number(v) and v > 0 for v in arr):
                    errors.append(f"{cctx}.stats.{arr_name}: all entries must be > 0")
            if not _is_number(stats.get("attack_speed")) or stats["attack_speed"] <= 0:
                errors.append(f"{cctx}.stats.attack_speed must be > 0")
            if not isinstance(stats.get("range_hex"), int) or stats["range_hex"] < 1:
                errors.append(f"{cctx}.stats.range_hex must be int >= 1")
            if stats.get("aa_damage_type") not in DAMAGE_TYPES:
                errors.append(f"{cctx}.stats.aa_damage_type invalid")
            if not _is_number(stats.get("max_mana")) or stats["max_mana"] < 0:
                errors.append(f"{cctx}.stats.max_mana must be >= 0")

            spell = ch.get("spell")
            if not isinstance(spell, dict):
                errors.append(f"{cctx}: missing spell object")
            else:
                if spell.get("cc_policy") not in CC_POLICIES:
                    errors.append(f"{cctx}.spell.cc_policy invalid")
                svars = spell.get("vars", {})
                if not isinstance(svars, dict):
                    errors.append(f"{cctx}.spell.vars must be object")
                    svars = {}
                for vname, varr in svars.items():
                    if not isinstance(varr, list) or len(varr) not in (3, 4):
                        errors.append(f"{cctx}.spell.vars.{vname}: must have 3 or 4 star entries")
                    elif not all(_is_number(v) for v in varr):
                        errors.append(f"{cctx}.spell.vars.{vname}: values must be finite numbers")
                _validate_steps(spell.get("steps"), svars, f"{cctx}.spell", errors)
    else:
        errors.append("champions.json must be a list")

    # 4. Validate items.json
    item_map: dict[str, dict[str, Any]] = {}
    if isinstance(items, list):
        for idx, it in enumerate(items):
            iid = it.get("id")
            ictx = f"items[{idx}]({iid})"
            if not isinstance(iid, str) or not iid:
                errors.append(f"{ictx}: missing id")
            elif iid in item_map:
                errors.append(f"{ictx}: duplicate item id '{iid}'")
            else:
                item_map[iid] = it
            fid = it.get("fidelity")
            if fid not in FIDELITIES:
                errors.append(f"{ictx}: invalid fidelity '{fid}'")
            else:
                report.items.add(fid)
            cat = it.get("category")
            if cat not in ITEM_CATEGORIES:
                errors.append(f"{ictx}: invalid category '{cat}'")
            _validate_modifiers(it.get("modifiers", []), ictx, errors)
            _validate_triggers(it.get("triggers", []), ictx, errors)
            gt = it.get("grants_trait")
            if gt is not None and gt not in trait_ids:
                errors.append(f"{ictx}: grants_trait '{gt}' not in traits table")

        # Second pass: validate recipes
        for iid, it in item_map.items():
            recipe = it.get("recipe")
            if it.get("category") == "Component" and recipe is not None:
                errors.append(f"item {iid}: Component must have recipe=null")
            if recipe is not None:
                if not isinstance(recipe, list) or len(recipe) != 2:
                    errors.append(f"item {iid}: recipe must be [compA, compB]")
                else:
                    for comp in recipe:
                        if comp not in item_map:
                            errors.append(f"item {iid}: recipe references missing component '{comp}'")
                        elif item_map[comp].get("category") != "Component":
                            errors.append(f"item {iid}: recipe entry '{comp}' is not a Component")
    else:
        errors.append("items.json must be a list")

    # 5. Validate macro_rules.json
    if isinstance(macro_rules, dict):
        pools = macro_rules.get("pool_sizes")
        if not isinstance(pools, list) or len(pools) != 5 or not all(isinstance(x, int) and x > 0 for x in pools):
            errors.append("macro_rules.pool_sizes must be 5 positive integers")
        odds = macro_rules.get("shop_odds", {})
        for lvl in range(1, 11):
            row = odds.get(str(lvl))
            if not isinstance(row, list) or len(row) != 5:
                errors.append(f"macro_rules.shop_odds[{lvl}] must have 5 floats")
            elif abs(sum(row) - 1.0) > 1e-3:
                errors.append(f"macro_rules.shop_odds[{lvl}] sums to {sum(row):.4f}, expected 1.0")
        for uentry in macro_rules.get("unlockable_champions", []):
            ucid = uentry.get("champion_id")
            if ucid not in champion_ids:
                errors.append(f"macro_rules.unlockable_champions references unknown champion '{ucid}'")
            if not isinstance(uentry.get("quest_id"), str) or not uentry["quest_id"]:
                errors.append(f"macro_rules.unlockable_champions[{ucid}]: missing string quest_id")
            if not isinstance(uentry.get("target_count"), int) or uentry["target_count"] < 1:
                errors.append(f"macro_rules.unlockable_champions[{ucid}]: target_count must be int >= 1")
        valid_round_kinds = {"Carousel", "Pve", "Pvp", "AugmentPvp", "AugmentPve", "Encounter"}
        for ridx, entry in enumerate(macro_rules.get("round_timeline", [])):
            if entry.get("kind") not in valid_round_kinds:
                errors.append(f"macro_rules.round_timeline[{ridx}]: invalid kind '{entry.get('kind')}'")
    else:
        errors.append("macro_rules.json must be an object")

    # 6. Validate matchups/*.json
    matchups_dir = root / "matchups"
    if matchups_dir.is_dir():
        for mpath in sorted(matchups_dir.glob("*.json")):
            report.matchup_count += 1
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"matchups/{mpath.name}: invalid JSON: {exc}")
                continue
            _validate_matchup(mdata, mpath.name, champion_ids, item_map, augment_ids, errors)

    report.errors = errors
    return report


def _validate_matchup(
    mdata: Any,
    filename: str,
    champion_ids: set[str],
    item_map: dict[str, dict[str, Any]],
    augment_ids: set[str],
    errors: list[str],
) -> None:
    if not isinstance(mdata, dict):
        errors.append(f"matchups/{filename}: root must be object")
        return
    for side in ("blue", "red"):
        team = mdata.get(side)
        if not isinstance(team, dict):
            errors.append(f"matchups/{filename}: missing '{side}' team")
            continue
        for aid in team.get("augments", []):
            if aid not in augment_ids:
                errors.append(f"matchups/{filename}.{side}: unknown augment '{aid}'")
        units = team.get("units", [])
        if not isinstance(units, list) or not units:
            errors.append(f"matchups/{filename}.{side}: must have >= 1 unit")
            continue
        seen_tiles: set[tuple[int, int]] = set()
        for uidx, unit in enumerate(units):
            uctx = f"matchups/{filename}.{side}.units[{uidx}]"
            cid = unit.get("champion_id")
            if cid not in champion_ids:
                errors.append(f"{uctx}: unknown champion_id '{cid}'")
            star = unit.get("star")
            if not isinstance(star, int) or not (1 <= star <= 4):
                errors.append(f"{uctx}: star must be in 1..=4")
            row = unit.get("row")
            col = unit.get("col")
            local = unit.get("is_player_local_coords", True)
            max_row = 4 if local else 8
            if not isinstance(row, int) or not (0 <= row < max_row):
                errors.append(f"{uctx}: row {row} out of range 0..{max_row}")
            if not isinstance(col, int) or not (0 <= col < 7):
                errors.append(f"{uctx}: col {col} out of range 0..7")
            if (row, col) in seen_tiles:
                errors.append(f"{uctx}: duplicate tile ({row}, {col})")
            seen_tiles.add((row, col))
            uitems = unit.get("items", [])
            if len(uitems) > 3:
                errors.append(f"{uctx}: unit has {len(uitems)} items (max 3)")
            seen_unique: set[str] = set()
            for iid in uitems:
                if iid not in item_map:
                    errors.append(f"{uctx}: unknown item '{iid}'")
                else:
                    if item_map[iid].get("unique", False):
                        if iid in seen_unique:
                            errors.append(f"{uctx}: duplicate unique item '{iid}'")
                        seen_unique.add(iid)
