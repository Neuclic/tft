"""Targeted S19 (19.1b) diagnostic matchup probes for ALL 9 PLAN_v3.0 §10 `SimConfig`
switches plus an OOD JSON Error Injection sensitivity probe.

Every probe builds schema-valid `tft-schema::MatchupFile` dictionaries grounded in
`data/s19_19.1b/` (`champions.json`, `items.json`, `traits_and_augments.json`).
"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_PATCH = "19.1b"


def default_sim_config_overrides() -> dict[str, Any]:
    """Canonical PLAN_v3.0 §10 default values for all 9 `SimConfig` switches."""
    return {
        "dt": 1.0 / 30.0,
        "hitbox_tile_switch_progress": 0.50,
        "stat_amp_scope": "TotalIncludingBase",
        "range_metric": "EuclideanCircle",
        "scale_aa_on_as_change": True,
        "cast_interrupts_windup": False,
        "mana_on_attack_timing": "OnAttackFire",
        "enable_mana_banking": True,
        "vuln_mode": "IndependentMultiplier",
        "true_takes_vulnerable": True,
        "damage_flags": {
            "spell_true_dmg_takes_amp": True,
            "item_proc_takes_amp": False,
            "shred_applies_on_triggering_hit": False,
            "mana_lock_ticks_while_stunned": True,
        },
    }


def _unit(
    champion_id: str,
    star: int,
    row: int,
    col: int,
    items: Optional[list[str]] = None,
    permanent_stacks: int = 0,
    is_player_local_coords: bool = True,
) -> dict[str, Any]:
    return {
        "champion_id": champion_id,
        "star": int(star),
        "row": int(row),
        "col": int(col),
        "items": list(items or []),
        "permanent_stacks": int(permanent_stacks),
        "is_player_local_coords": bool(is_player_local_coords),
    }


def _matchup(
    name: str,
    description: str,
    seed: int,
    blue_units: list[dict[str, Any]],
    red_units: list[dict[str, Any]],
    *,
    patch: str = DEFAULT_PATCH,
    stage: int = 4,
    blue_augments: Optional[list[str]] = None,
    red_augments: Optional[list[str]] = None,
    blue_name: str = "Blue Probe",
    red_name: str = "Red Probe",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": name,
        "description": description,
        "patch": patch,
        "seed": int(seed),
        "stage": int(stage),
        "sim_config_overrides": None,
        "blue": {
            "player_name": blue_name,
            "augments": list(blue_augments or []),
            "units": blue_units,
        },
        "red": {
            "player_name": red_name,
            "augments": list(red_augments or []),
            "units": red_units,
        },
    }


def _read_patch_from_datapack(data_dir: Optional[str | Path]) -> str:
    if not data_dir:
        return DEFAULT_PATCH
    manifest_path = Path(data_dir) / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("patch"):
                return str(manifest["patch"])
        except Exception:
            pass
    return DEFAULT_PATCH


def find_vulnerability_champions(data_dir: str | Path) -> list[str]:
    """Inspects `champions.json` in `data_dir` and returns champion IDs that apply `VulnerablePct`."""
    champs_path = Path(data_dir) / "champions.json"
    if not champs_path.exists():
        return []
    try:
        champs = json.loads(champs_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    found: list[str] = []
    for champ in champs:
        if "VulnerablePct" in json.dumps(champ):
            cid = champ.get("id")
            if cid:
                found.append(str(cid))
    return found


def find_true_damage_spell_champions(data_dir: str | Path) -> list[str]:
    """Inspects `champions.json` in `data_dir` and returns champions dealing `True` spell damage."""
    champs_path = Path(data_dir) / "champions.json"
    if not champs_path.exists():
        return []
    try:
        champs = json.loads(champs_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    found: list[str] = []
    for champ in champs:
        spell_json = json.dumps(champ.get("spell", {}))
        if '"damage_type": "True"' in spell_json or '"damage_type":"True"' in spell_json:
            cid = champ.get("id")
            if cid:
                found.append(str(cid))
    return found


def create_vulnerability_overlay_pack(
    source_data_dir: str | Path,
    dest_dir: str | Path,
    champion_id: str = "TFT19_Zoe",
    vuln_value: float = 0.25,
) -> Path:
    """Creates a temporary diagnostic datapack copy ensuring `champion_id` applies `VulnerablePct`.

    Only used as a fallback if `source_data_dir` has no native `VulnerablePct` champion yet;
    on exact S19 packs where `TFT19_Zoe` natively applies `VulnerablePct`, no overlay is needed.
    """
    src = Path(source_data_dir)
    dst = Path(dest_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    champs_path = dst / "champions.json"
    champs = json.loads(champs_path.read_text(encoding="utf-8"))
    for champ in champs:
        if champ.get("id") == champion_id:
            steps = champ.setdefault("spell", {}).setdefault("steps", [])
            steps.append(
                {
                    "op": "ApplyBuff",
                    "target": "CurrentTarget",
                    "effect_tag": "g5_diag_vuln",
                    "policy": {"policy": "RefreshDuration"},
                    "kind": {
                        "kind": "Stat",
                        "stat": "VulnerablePct",
                        "value": float(vuln_value),
                    },
                    "duration_sec": 6.0,
                }
            )
            break
    champs_path.write_text(json.dumps(champs, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def create_range_boundary_overlay_pack(
    source_data_dir: str | Path,
    dest_dir: str | Path,
    champion_id: str = "TFT19_Jhin",
    probe_range_hex: int = 7,
) -> Path:
    """Creates a temporary diagnostic datapack copy setting `champion_id`'s `range_hex = 7`.

    On the 8x7 integer hex grid, center-to-center Euclidean circle (`<= r`) and hex-step
    distance (`<= r`) are mathematically identical for `r <= 6` and first diverge at `r = 7`
    (e.g. global `(4, 6)` -> `(0, 0)` has `hex_dist = 8` vs `euclidean = 6.928 <= 7.0`).
    This isolated pack empirically exercises `RangeMetric::EuclideanCircle` vs `HexSteps`
    in the real Rust kernel.
    """
    src = Path(source_data_dir)
    dst = Path(dest_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    champs_path = dst / "champions.json"
    champs = json.loads(champs_path.read_text(encoding="utf-8"))
    for champ in champs:
        if champ.get("id") == champion_id:
            champ["stats"]["range_hex"] = int(probe_range_hex)
            break
    champs_path.write_text(json.dumps(champs, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


@dataclass
class OodBugSpec:
    """Description of a deliberate JSON perturbation injected by the OOD sensitivity probe."""

    probe_id: str
    description: str
    perturbed_champions: list[str]
    mutations: list[dict[str, Any]]
    matchups: list[dict[str, Any]]


def create_ood_perturbed_datapack(
    source_data_dir: str | Path,
    dest_dir: str | Path,
) -> tuple[Path, OodBugSpec]:
    """Copies `source_data_dir` to `dest_dir` and injects a realistic hand-entry / patch bug.

    Mutations:
    1. `TFT19_Ahri`: `max_mana` corrupted from `40.0` -> `130.0` (catastrophic first-cast drift)
       and `start_mana` -> `0.0`.
    2. `TFT19_Garen`: 2-star HP halved (`* 0.40`) and `armor` reduced by 35 (flips matchup outcome
       from Blue favored to Red sweep with `0/1000` simulated Blue wins).
    """
    src = Path(source_data_dir)
    dst = Path(dest_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    patch = _read_patch_from_datapack(src)
    champs_path = dst / "champions.json"
    champs = json.loads(champs_path.read_text(encoding="utf-8"))
    mutations: list[dict[str, Any]] = []

    for champ in champs:
        cid = champ.get("id")
        if cid == "TFT19_Ahri":
            old_max = champ["stats"]["max_mana"]
            old_start = champ["stats"]["start_mana"]
            champ["stats"]["max_mana"] = 130.0
            champ["stats"]["start_mana"] = 0.0
            mutations.append(
                {
                    "champion_id": cid,
                    "field": "stats.max_mana",
                    "old": old_max,
                    "new": 130.0,
                }
            )
            mutations.append(
                {
                    "champion_id": cid,
                    "field": "stats.start_mana",
                    "old": old_start,
                    "new": 0.0,
                }
            )
        elif cid == "TFT19_Garen":
            old_hp = list(champ["stats"]["hp"])
            new_hp = [round(v * 0.40, 1) for v in old_hp]
            old_armor = champ["stats"]["armor"]
            champ["stats"]["hp"] = new_hp
            champ["stats"]["armor"] = max(5.0, old_armor - 35.0)
            mutations.append(
                {
                    "champion_id": cid,
                    "field": "stats.hp",
                    "old": old_hp,
                    "new": new_hp,
                }
            )
            mutations.append(
                {
                    "champion_id": cid,
                    "field": "stats.armor",
                    "old": old_armor,
                    "new": champ["stats"]["armor"],
                }
            )

    champs_path.write_text(json.dumps(champs, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build a crisp matchup featuring the perturbed champions where clean pack favors Blue
    # strongly and perturbed pack flips outcome & shifts Ahri first-cast by >3s.
    ood_matchup = _matchup(
        name="G5 OOD Error Injection Probe (Ahri Mana + Garen HP Bug)",
        description=(
            "Reference truth generated on clean exact S19 pack; evaluated against perturbed "
            "datapack to verify G5 catches hand-entry/patch bugs."
        ),
        seed=99101,
        patch=patch,
        blue_units=[
            _unit(
                "TFT19_Garen",
                2,
                0,
                3,
                ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"],
            ),
            _unit(
                "TFT19_Ahri",
                2,
                3,
                3,
                ["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_SpearOfShojin"],
            ),
        ],
        red_units=[
            _unit(
                "TFT19_Braum",
                2,
                0,
                3,
                ["TFT_Item_WarmogsArmor"],
            ),
            _unit(
                "TFT19_Ashe",
                2,
                3,
                3,
                ["TFT_Item_Deathblade", "TFT_Item_GuinsoosRageblade"],
            ),
        ],
        blue_name="Blue Clean Truth (Garen+Ahri)",
        red_name="Red Opponent (Braum+Ashe)",
    )

    spec = OodBugSpec(
        probe_id="ood_json_error_injection_ahri_garen",
        description="Corrupted TFT19_Ahri max_mana (40->130) and TFT19_Garen HP (-60%) / armor (-35).",
        perturbed_champions=["TFT19_Ahri", "TFT19_Garen"],
        mutations=mutations,
        matchups=[ood_matchup],
    )
    return dst, spec


@dataclass
class SwitchProbeSpec:
    """Diagnostic probe specification isolating one of the 9 PLAN_v3.0 §10 `SimConfig` switches."""

    switch_index: int
    switch_name: str
    config_path: str
    default_value: Any
    candidates: list[Any]
    matchups: list[dict[str, Any]]
    description: str
    requires_vuln_provider: bool = False
    has_range_boundary_probe: bool = False
    range_boundary_matchup: Optional[dict[str, Any]] = None
    sub_flag_probes: dict[str, dict[str, Any]] = field(default_factory=dict)


def build_all_9_switch_probes(data_dir: Optional[str | Path] = None) -> list[SwitchProbeSpec]:
    """Constructs targeted S19 diagnostic probes for ALL 9 PLAN_v3.0 §10 `SimConfig` switches."""
    patch = _read_patch_from_datapack(data_dir)

    # Pick native vulnerability provider if present in `data_dir` (e.g. TFT19_Zoe on exact S19).
    vuln_champs = find_vulnerability_champions(data_dir) if data_dir else []
    vuln_champ = "TFT19_Zoe" if "TFT19_Zoe" in vuln_champs else (vuln_champs[0] if vuln_champs else "TFT19_Zoe")

    # Pick reliable true-damage spell carry present in S19.
    true_champs = find_true_damage_spell_champions(data_dir) if data_dir else []
    true_carry = "TFT19_Vayne" if "TFT19_Vayne" in true_champs else (true_champs[0] if true_champs else "TFT19_Vayne")

    # ------------------------------------------------------------------
    # Switch 1: `dt` (1/30 vs 1/60)
    # ------------------------------------------------------------------
    probe_dt = SwitchProbeSpec(
        switch_index=1,
        switch_name="dt",
        config_path="dt",
        default_value=1.0 / 30.0,
        candidates=[1.0 / 30.0, 1.0 / 60.0],
        description=(
            "Integration step sensitivity (30Hz vs 60Hz) on a fast-casting, high-AS S19 "
            "skirmish testing combat duration, cast cadence, and outcome likelihood."
        ),
        matchups=[
            _matchup(
                name="Probe 1: dt (30Hz vs 60Hz) Fast Skirmish",
                description="High-AS marksmen + fast casters where tick quantization shifts cast & kill ticks.",
                seed=10101,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                    _unit(
                        "TFT19_Jinx",
                        2,
                        3,
                        2,
                        ["TFT_Item_GuinsoosRageblade", "TFT_Item_GuinsoosRageblade"],
                    ),
                    _unit("TFT19_Ahri", 2, 3, 4, ["TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin"]),
                ],
                red_units=[
                    _unit("TFT19_Braum", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                    _unit(
                        "TFT19_Ashe",
                        2,
                        3,
                        2,
                        ["TFT_Item_GuinsoosRageblade", "TFT_Item_Deathblade"],
                    ),
                    _unit("TFT19_Annie", 2, 3, 4, ["TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin"]),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 2: `hitbox_tile_switch_progress` (0.0 vs 0.50 vs 1.0)
    # ------------------------------------------------------------------
    # Exact hex geometry:
    # - Blue Ashe (range=4) boxed at Blue (3,6) -> global (7,6) with ONLY 2 neighbors (7,5) & (6,6).
    # - Blue Lulu at (3,5)->(7,5) and Seraphine at (2,6)->(6,6) are at dist=4 from Red Garen at
    #   Red (0,3)->(3,3), so they stand completely still while blocking Ashe from stepping!
    # - Red Olaf starts at Red (1,0)->global (2,6), dist=5 from Ashe (out of range at t=0), and
    #   steps immediately toward (3,6) (dist=4). Ashe acquires Olaf and starts attacking at the
    #   EXACT tick Olaf's move_progress crosses `hitbox_tile_switch_progress`, shifting Ashe's
    #   first_cast_sec by ~0.22s between 0.0, 0.50, and 1.0!
    probe_hitbox = SwitchProbeSpec(
        switch_index=2,
        switch_name="hitbox_tile_switch_progress",
        config_path="hitbox_tile_switch_progress",
        default_value=0.50,
        candidates=[0.0, 0.50, 1.0],
        description=(
            "Corner-pinned range-4 marksman (Ashe) waiting on approaching melee (Olaf) crossing "
            "from distance 5 -> 4; first-projectile & first-cast timestamps scale directly with switch threshold."
        ),
        matchups=[
            _matchup(
                name="Probe 2: hitbox_tile_switch_progress (0.0 vs 0.50 vs 1.0)",
                description="Pinned corner Ashe acquires approaching Olaf at exact hitbox switch progress.",
                seed=10201,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Ashe", 2, 3, 6, ["TFT_Item_SpearOfShojin"]),
                    _unit("TFT19_Lulu", 1, 3, 5, []),
                    _unit("TFT19_Seraphine", 1, 2, 6, []),
                ],
                red_units=[
                    _unit(
                        "TFT19_Garen",
                        3,
                        0,
                        3,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_DragonsClaw", "TFT_Item_BrambleVest"],
                    ),
                    _unit("TFT19_Olaf", 2, 1, 0, ["TFT_Item_WarmogsArmor"]),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 3: `stat_amp_scope` (TotalIncludingBase vs BonusOnly)
    # ------------------------------------------------------------------
    # Rabadon's Deathcap (+50 ApFlat, +15% AllSourceApAmp) on Ahri (base_ap=100) +
    # Deathblade (+50% AdPct, +15% AllSourceAdAmp) on Jinx amplify base stats ONLY under
    # TotalIncludingBase, producing large burst/HP/duration separation vs BonusOnly.
    probe_stat_amp = SwitchProbeSpec(
        switch_index=3,
        switch_name="stat_amp_scope",
        config_path="stat_amp_scope",
        default_value="TotalIncludingBase",
        candidates=["TotalIncludingBase", "BonusOnly"],
        description=(
            "19.1 Rabadon's Deathcap & Deathblade all-source scalar amp on Ahri + Jinx vs "
            "high-HP frontline, separating TotalIncludingBase (+15% on base 100 AP / base AD) vs BonusOnly."
        ),
        matchups=[
            _matchup(
                name="Probe 3: stat_amp_scope (Deathcap + Deathblade)",
                description="Ahri (2x Rabadon) + Jinx (2x Deathblade) burst calibration vs tanks.",
                seed=10301,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                    _unit(
                        "TFT19_Ahri",
                        2,
                        3,
                        2,
                        [
                            "TFT_Item_RabadonsDeathcap",
                            "TFT_Item_RabadonsDeathcap",
                            "TFT_Item_BlueBuff",
                        ],
                    ),
                    _unit(
                        "TFT19_Jinx",
                        2,
                        3,
                        4,
                        ["TFT_Item_Deathblade", "TFT_Item_Deathblade"],
                    ),
                ],
                red_units=[
                    _unit(
                        "TFT19_Garen",
                        3,
                        0,
                        2,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_DragonsClaw"],
                    ),
                    _unit(
                        "TFT19_Braum",
                        3,
                        0,
                        4,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"],
                    ),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 4: `range_metric` (EuclideanCircle vs HexSteps)
    # ------------------------------------------------------------------
    # Primary S19 corner matchup (Jhin range 5 + Ashe range 4 on diagonal) PLUS an isolated
    # geometric boundary probe (`range_hex = 7` on (4,6) vs (0,0): hex_dist=8, euc_dist=6.928<=7.0)
    # that empirically exercises the exact tile pair where EuclideanCircle != HexSteps.
    range_native_matchup = _matchup(
        name="Probe 4a: range_metric S19 Corner Marksman (Jhin/Ashe)",
        description="Corner 5-hex Jhin & 4-hex Ashe targeting diagonal frontline/backline.",
        seed=10401,
        patch=patch,
        blue_units=[
            _unit("TFT19_Jhin", 2, 3, 0, ["TFT_Item_Deathblade"]),
            _unit("TFT19_Ashe", 2, 3, 6, ["TFT_Item_SpearOfShojin"]),
            _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
        ],
        red_units=[
            _unit("TFT19_Braum", 2, 0, 0, ["TFT_Item_WarmogsArmor"]),
            _unit("TFT19_Annie", 2, 3, 0, ["TFT_Item_BlueBuff"]),
        ],
    )
    # Blue (0,6)->global (4,6) vs Red (3,6)->global (0,0): hex_dist=8, euclidean=6.928<=7.0.
    # Red Annie at (0,0) has range 4 so she steps, while Jhin (range 7 in boundary pack) fires at
    # t=0 under EuclideanCircle vs walks 1 hex (+0.45s) under HexSteps!
    range_boundary_matchup = _matchup(
        name="Probe 4b: range_metric Geometric Boundary (hex_dist=8 vs euc=6.928)",
        description="Range-7 Jhin at global (4,6) vs enemy at global (0,0): fires immediately under EuclideanCircle vs steps under HexSteps.",
        seed=10402,
        patch=patch,
        blue_units=[
            _unit("TFT19_Jhin", 2, 0, 6, ["TFT_Item_SpearOfShojin", "TFT_Item_SpearOfShojin"]),
        ],
        red_units=[
            _unit(
                "TFT19_Braum",
                3,
                3,
                6,
                ["TFT_Item_WarmogsArmor", "TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"],
            ),
        ],
    )
    probe_range = SwitchProbeSpec(
        switch_index=4,
        switch_name="range_metric",
        config_path="range_metric",
        default_value="EuclideanCircle",
        candidates=["EuclideanCircle", "HexSteps"],
        description=(
            "Attack range geometry (EuclideanCircle vs HexSteps) verified on S19 corner marksmen "
            "plus an exact hex_dist=8 / euclidean=6.928 boundary probe."
        ),
        matchups=[range_native_matchup],
        has_range_boundary_probe=True,
        range_boundary_matchup=range_boundary_matchup,
    )

    # ------------------------------------------------------------------
    # Switch 5: `aa_cast_timing`
    # (`scale_aa_on_as_change`, `cast_interrupts_windup`, `mana_on_attack_timing`)
    # ------------------------------------------------------------------
    # - Blue Vayne (range 4, projectile speed 14 hex/s -> ~0.28s flight time, 2x Guinsoo)
    #   cleanly separates `mana_on_attack_timing` (OnAttackFire vs OnAttackHit) AND
    #   `scale_aa_on_as_change` (True vs False).
    # - Blue Amumu (slow AS=0.62, windup=0.27 -> 0.435s windup) taking rapid hits from Red
    #   frontline+Ashe fills mana mid-windup, cleanly separating `cast_interrupts_windup`.
    aa_candidates = [
        {
            "scale_aa_on_as_change": scale_as,
            "cast_interrupts_windup": interrupt_w,
            "mana_on_attack_timing": mana_t,
        }
        for scale_as in (True, False)
        for interrupt_w in (False, True)
        for mana_t in ("OnAttackFire", "OnAttackHit")
    ]
    probe_aa_timing = SwitchProbeSpec(
        switch_index=5,
        switch_name="aa_cast_timing",
        config_path="aa_cast_timing",
        default_value={
            "scale_aa_on_as_change": True,
            "cast_interrupts_windup": False,
            "mana_on_attack_timing": "OnAttackFire",
        },
        candidates=aa_candidates,
        description=(
            "Joint AA-scaling & cast-interrupt calibration: double-Guinsoo 4-hex ranged carry "
            "(Vayne) + slow-windup tank (Amumu) discriminating all 8 combinations of "
            "(scale_aa_on_as_change, cast_interrupts_windup, mana_on_attack_timing)."
        ),
        matchups=[
            _matchup(
                name="Probe 5: aa_cast_timing (Guinsoo AS Ramp + Projectile Mana + Windup Interrupt)",
                description="Discriminates scale_aa_on_as_change, cast_interrupts_windup, and mana_on_attack_timing.",
                seed=10501,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Amumu", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                    _unit(
                        "TFT19_Vayne",
                        2,
                        3,
                        3,
                        [
                            "TFT_Item_GuinsoosRageblade",
                            "TFT_Item_GuinsoosRageblade",
                            "TFT_Item_SpearOfShojin",
                        ],
                    ),
                ],
                red_units=[
                    _unit(
                        "TFT19_Garen",
                        2,
                        0,
                        3,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"],
                    ),
                    _unit(
                        "TFT19_Ashe",
                        2,
                        3,
                        3,
                        ["TFT_Item_GuinsoosRageblade", "TFT_Item_GuinsoosRageblade"],
                    ),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 6: `enable_mana_banking` (True vs False)
    # ------------------------------------------------------------------
    # Ahri (start=15, max=40, lock=0.7s) with 3x Spear of Shojin generates ~28.6 mana per AA,
    # overflowing max_mana heavily on every cast cycle. Banking refunds the overflow post-lock,
    # accelerating 2nd/3rd/4th casts and dramatically changing remaining HP & fight duration.
    probe_mana_bank = SwitchProbeSpec(
        switch_index=6,
        switch_name="enable_mana_banking",
        config_path="enable_mana_banking",
        default_value=True,
        candidates=[True, False],
        description=(
            "Triple-Shojin Ahri (max_mana=40) overflowing active mana on cast threshold against "
            "tanky frontline, isolating post-mana-lock overflow refund (18.7 Mana Banking)."
        ),
        matchups=[
            _matchup(
                name="Probe 6: enable_mana_banking (3x Shojin Ahri Overflow)",
                description="Measures DPS, duration, and remaining HP delta with vs without active mana banking.",
                seed=10601,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"]),
                    _unit(
                        "TFT19_Ahri",
                        2,
                        3,
                        3,
                        [
                            "TFT_Item_SpearOfShojin",
                            "TFT_Item_SpearOfShojin",
                            "TFT_Item_SpearOfShojin",
                        ],
                    ),
                ],
                red_units=[
                    _unit(
                        "TFT19_Garen",
                        2,
                        0,
                        2,
                        ["TFT_Item_WarmogsArmor", "TFT_Item_DragonsClaw"],
                    ),
                    _unit("TFT19_Braum", 2, 0, 4, ["TFT_Item_WarmogsArmor"]),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 7: `vuln_mode` (IndependentMultiplier vs AdditiveWithDmgAmp)
    # ------------------------------------------------------------------
    # Crucially combines nonzero Vulnerability (from Zoe / vuln provider) WITH high DmgAmp
    # (2x GiantSlayer + RedBuff + Ascension/KnowYourEnemy) so `(1+amp)*(1+vuln)` differs
    # cleanly from `(1+amp+vuln)` by the `amp * vuln` cross-term against a high-DR Braum tank!
    probe_vuln_mode = SwitchProbeSpec(
        switch_index=7,
        switch_name="vuln_mode",
        config_path="vuln_mode",
        default_value="IndependentMultiplier",
        candidates=["IndependentMultiplier", "AdditiveWithDmgAmp"],
        description=(
            "Vulnerability multiplier vs additive-with-DmgAmp: Vulnerability applier + high-DmgAmp "
            "carry (2x GiantSlayer + RedBuff + KnowYourEnemy) vs high-DR Braum tank."
        ),
        requires_vuln_provider=True,
        matchups=[
            _matchup(
                name="Probe 7: vuln_mode (Vulnerability + High DmgAmp vs High DR Tank)",
                description="Tests cross-term `dmg_amp * vulnerable` on remaining HP & combat duration.",
                seed=10701,
                patch=patch,
                blue_augments=["TFT19_Augment_KnowYourEnemy", "TFT19_Augment_Ascension"],
                blue_units=[
                    _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"]),
                    _unit(
                        vuln_champ,
                        2,
                        3,
                        2,
                        ["TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin", "TFT_Item_SpearOfShojin"],
                    ),
                    _unit(
                        "TFT19_Jinx",
                        2,
                        3,
                        4,
                        ["TFT_Item_GiantSlayer", "TFT_Item_GiantSlayer", "TFT_Item_RedBuff"],
                    ),
                ],
                red_units=[
                    _unit(
                        "TFT19_Braum",
                        2,
                        0,
                        3,
                        [
                            "TFT_Item_SteadfastHeart",
                            "TFT_Item_Redemption",
                            "TFT_Item_BrambleVest",
                        ],
                    ),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 8: `true_takes_vulnerable` (True vs False)
    # ------------------------------------------------------------------
    # Vulnerability provider + true-damage carry (Vayne) vs heavy armor/MR tank so true damage
    # dominates tank kill time and remaining HP.
    probe_true_vuln = SwitchProbeSpec(
        switch_index=8,
        switch_name="true_takes_vulnerable",
        config_path="true_takes_vulnerable",
        default_value=True,
        candidates=[True, False],
        description=(
            "True damage carry (Vayne) paired with Vulnerability applier vs high-armor/MR frontline, "
            "measuring tank kill time and remaining HP when true damage takes vs ignores vulnerability."
        ),
        requires_vuln_provider=True,
        matchups=[
            _matchup(
                name="Probe 8: true_takes_vulnerable (True Damage Carry + Vuln vs Tank)",
                description="Vayne true damage spell against vulnerable high-resistance frontline.",
                seed=10801,
                patch=patch,
                blue_units=[
                    _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"]),
                    _unit(
                        vuln_champ,
                        2,
                        3,
                        2,
                        ["TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin", "TFT_Item_SpearOfShojin"],
                    ),
                    _unit(
                        true_carry,
                        2,
                        3,
                        4,
                        [
                            "TFT_Item_SpearOfShojin",
                            "TFT_Item_SpearOfShojin",
                            "TFT_Item_GuinsoosRageblade",
                        ],
                    ),
                ],
                red_units=[
                    _unit(
                        "TFT19_Garen",
                        2,
                        0,
                        3,
                        [
                            "TFT_Item_BrambleVest",
                            "TFT_Item_DragonsClaw",
                            "TFT_Item_WarmogsArmor",
                        ],
                    ),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # Switch 9: `damage_flags` (4-boolean interaction matrix)
    # ------------------------------------------------------------------
    # Four focused sub-probes isolating each boolean flag cleanly:
    sub_flag_probes = {
        "spell_true_dmg_takes_amp": _matchup(
            name="Probe 9a: damage_flags.spell_true_dmg_takes_amp",
            description="True-damage spell carry (Vayne) with high DmgAmp (2x GiantSlayer + KnowYourEnemy).",
            seed=10901,
            patch=patch,
            blue_augments=["TFT19_Augment_KnowYourEnemy", "TFT19_Augment_Ascension"],
            blue_units=[
                _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                _unit(
                    true_carry,
                    2,
                    3,
                    3,
                    ["TFT_Item_GiantSlayer", "TFT_Item_GiantSlayer", "TFT_Item_SpearOfShojin"],
                ),
            ],
            red_units=[
                _unit(
                    "TFT19_Garen",
                    3,
                    0,
                    3,
                    ["TFT_Item_BrambleVest", "TFT_Item_DragonsClaw", "TFT_Item_WarmogsArmor"],
                ),
            ],
        ),
        "item_proc_takes_amp": _matchup(
            name="Probe 9b: damage_flags.item_proc_takes_amp",
            description="Statikk Shiv (ItemProc) + 2x GiantSlayer + Ascension testing whether item procs inherit DmgAmp.",
            seed=10902,
            patch=patch,
            blue_augments=["TFT19_Augment_KnowYourEnemy", "TFT19_Augment_Ascension"],
            blue_units=[
                _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
                _unit(
                    "TFT19_Ashe",
                    2,
                    3,
                    3,
                    ["TFT_Item_StatikkShiv", "TFT_Item_GiantSlayer", "TFT_Item_GiantSlayer"],
                ),
            ],
            red_units=[
                _unit(
                    "TFT19_Garen",
                    3,
                    0,
                    3,
                    ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest"],
                ),
            ],
        ),
        "shred_applies_on_triggering_hit": _matchup(
            name="Probe 9c: damage_flags.shred_applies_on_triggering_hit",
            description="Last Whisper physical carry vs high-armor Braum testing first-hit shred timing.",
            seed=10903,
            patch=patch,
            blue_units=[
                _unit(
                    "TFT19_Jinx",
                    2,
                    3,
                    3,
                    ["TFT_Item_LastWhisper", "TFT_Item_InfinityEdge", "TFT_Item_Deathblade"],
                ),
                _unit("TFT19_Garen", 2, 0, 3, ["TFT_Item_WarmogsArmor"]),
            ],
            red_units=[
                _unit(
                    "TFT19_Braum",
                    2,
                    0,
                    3,
                    [
                        "TFT_Item_BrambleVest",
                        "TFT_Item_GargoyleStoneplate",
                        "TFT_Item_ChainVest",
                    ],
                ),
            ],
        ),
        "mana_lock_ticks_while_stunned": _matchup(
            name="Probe 9d: damage_flags.mana_lock_ticks_while_stunned",
            description="Fast-casting mana-locked unit stunned by Kennen/Amumu/Alistar testing lock timer progression under CC.",
            seed=10904,
            patch=patch,
            blue_units=[
                _unit(
                    "TFT19_Garen",
                    2,
                    0,
                    3,
                    ["TFT_Item_BlueBuff", "TFT_Item_ProtectorsVow", "TFT_Item_WarmogsArmor"],
                ),
                _unit(
                    "TFT19_Ahri",
                    2,
                    3,
                    3,
                    ["TFT_Item_BlueBuff", "TFT_Item_SpearOfShojin", "TFT_Item_SpearOfShojin"],
                ),
            ],
            red_units=[
                _unit("TFT19_Kennen", 2, 0, 2, ["TFT_Item_BlueBuff", "TFT_Item_ProtectorsVow"]),
                _unit("TFT19_Amumu", 2, 0, 3, ["TFT_Item_ProtectorsVow", "TFT_Item_WarmogsArmor"]),
                _unit("TFT19_Alistar", 2, 0, 4, ["TFT_Item_ProtectorsVow"]),
            ],
        ),
    }

    probe_damage_flags = SwitchProbeSpec(
        switch_index=9,
        switch_name="damage_flags",
        config_path="damage_flags",
        default_value={
            "spell_true_dmg_takes_amp": True,
            "item_proc_takes_amp": False,
            "shred_applies_on_triggering_hit": False,
            "mana_lock_ticks_while_stunned": True,
        },
        candidates=[],  # Calibrated coordinate-wise over the 4 dedicated boolean sub-probes.
        description=(
            "4-flag edge-case interaction matrix: spell_true_dmg_takes_amp, item_proc_takes_amp, "
            "shred_applies_on_triggering_hit, and mana_lock_ticks_while_stunned."
        ),
        matchups=list(sub_flag_probes.values()),
        sub_flag_probes=sub_flag_probes,
    )

    return [
        probe_dt,
        probe_hitbox,
        probe_stat_amp,
        probe_range,
        probe_aa_timing,
        probe_mana_bank,
        probe_vuln_mode,
        probe_true_vuln,
        probe_damage_flags,
    ]


def apply_switch_value(
    base_config: dict[str, Any],
    switch_name: str,
    value: Any,
) -> dict[str, Any]:
    """Returns a deep-copied `SimConfigOverrides` dict with `switch_name` set to `value`."""
    cfg = copy.deepcopy(base_config)
    if switch_name == "aa_cast_timing":
        if not isinstance(value, dict):
            raise ValueError(f"aa_cast_timing value must be a dict, got {value!r}")
        for key in ("scale_aa_on_as_change", "cast_interrupts_windup", "mana_on_attack_timing"):
            if key in value:
                cfg[key] = value[key]
    elif switch_name == "damage_flags":
        if not isinstance(value, dict):
            raise ValueError(f"damage_flags value must be a dict, got {value!r}")
        flags = dict(cfg.get("damage_flags") or {})
        flags.update(value)
        cfg["damage_flags"] = flags
    else:
        cfg[switch_name] = value
    return cfg
