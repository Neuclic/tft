"""Macro-G5 Real-Replay Evaluation, Residual Attribution & High-Confidence Error Inspector.

Evaluates the E:\\TFT Rust combat simulator (and calibrated / hybrid residual models)
against real MetaTFT App TFTSet19 combat benchmarks with 100% scientific integrity:

  - ZERO target leakage: strict separation between pre-combat observable state
    (`to_precombat_view()`) and post-combat ground truth / external `reference_baseline`.
  - Graceful dual-API support for both current `tft_py` (`compile_matchup_json` +
    `simulate_g5_distribution`) and upgraded cached `PySeasonCompiler` + batch &
    per-unit telemetry (`phy_dmg`, `mag_dmg`, `true_dmg`, `total_dmg`, `blocked`,
    `taken`, `shield`, `heal`, `survival_rate`, `casts`, `kills`).
  - Full metrics suite: Accuracy, ROC-AUC, Binary/3-Way Brier, LogLoss, ECE,
    reliability curve, G5 Winner CI consistency, Stage 2/3/4/5+ breakdown,
    survivor & HP-loss correlation, per-unit & team `battle_stats` alignment,
    stratified confidence tiers, empirical Bayes ceiling analysis, and exact
    same-row comparison against MetaTFT `reference_baseline`.
  - Automated Residual Attribution Engine: closed-form Ridge regression + t-stats
    of `(y - p_sim)` over champions, champion-stars, items, traits, and structural
    board differentials, joined with per-unit `battle_stats` telemetry drift to
    emit ranked Top-20 actionable fix tickets for `@pack-sync` and `@rust-sim`.
  - Automated High-Confidence Error Inspector: surfaces concrete diagnostic repros
    where the simulator is confident & wrong while MetaTFT reference is right.

Pure Python 3.11 + NumPy (no sklearn/scipy required).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from .g5_calibrator import import_tft_py, wilson_score_interval
from .position_ingest import DatapackContext, cell_to_local_rc, load_datapack_context
from .research_memory import utc_now_iso

# ---------------------------------------------------------------------------
# Strict Anti-Leakage Boundary
# ---------------------------------------------------------------------------

FORBIDDEN_INPUT_FIELDS: frozenset[str] = frozenset(
    {
        "battle_stats",
        "round_outcome",
        "recorder_round_outcome",
        "observed",
        "observed_winner",
        "winner",
        "label",
        "y",
        "y_blue",
        "target",
        "local_player_damage",
        "damage_tracker",
        "post_round_hp",
        "end_health",
        "hp_loss",
        "blue_hp_loss",
        "red_hp_loss",
        "hp_delta",
        "observed_survivors",
        "winrate_info",
        "reference_baseline",
        "metatft_prediction",
        "metatft_winrate",
        "all_boards_winrate",
        "model_data",
        "ground_truth_only",
        "outcome",
    }
)


def assert_no_forbidden_fields(obj: Any, context: str = "input") -> None:
    """Recursively verifies that NO post-combat or reference_baseline field leaks into `obj`."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_INPUT_FIELDS:
                raise ValueError(
                    f"ANTI-LEAKAGE VIOLATION in {context}: forbidden field '{k}' present!"
                )
            assert_no_forbidden_fields(v, context=f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            if isinstance(item, (Mapping, list, tuple)):
                assert_no_forbidden_fields(item, context=f"{context}[{i}]")


def assert_disjoint_splits(
    split_records: Mapping[str, Sequence["MacroCombatRecord"]],
) -> dict[str, int]:
    """Verifies strict 0-overlap match UUID AND riot_lobby_id disjointness across splits."""
    uuid_sets: dict[str, set[str]] = {}
    lobby_sets: dict[str, set[str]] = {}
    for split_name, recs in split_records.items():
        uuid_sets[split_name] = {r.match_uuid for r in recs if r.match_uuid}
        lobby_sets[split_name] = {r.group_id for r in recs if r.group_id}
    names = list(uuid_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            u_overlap = uuid_sets[a] & uuid_sets[b]
            if u_overlap:
                sample = sorted(u_overlap)[:5]
                raise ValueError(
                    f"SPLIT LEAKAGE VIOLATION: {len(u_overlap)} overlapping match UUIDs "
                    f"between '{a}' and '{b}' (e.g. {sample})"
                )
            l_overlap = lobby_sets[a] & lobby_sets[b]
            if l_overlap:
                sample = sorted(l_overlap)[:5]
                raise ValueError(
                    f"SPLIT LEAKAGE VIOLATION: {len(l_overlap)} overlapping riot_lobby_ids "
                    f"between '{a}' and '{b}' (e.g. {sample})"
                )
    return {k: len(v) for k, v in lobby_sets.items()}


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
_STAGE_ROUND_RE = re.compile(r"^(\d+)-(\d+)$")

# Empirically verified TFT Set 19 player damage formula (51k matches, 99.1% exact):
# hp_loss = stage_base[stage] + 1 * surviving_units
_STAGE_BASE_DAMAGE: dict[int, int] = {
    1: 0,
    2: 2,
    3: 6,
    4: 7,
    5: 10,
    6: 12,
    7: 15,
}


def implied_player_damage(stage: int, surviving_units: float) -> float:
    """Computes Set 19 player HP loss: `stage_base[stage] + 1 * surviving_units`."""
    base = float(_STAGE_BASE_DAMAGE.get(int(stage), 15 if stage >= 7 else 0))
    return base + max(0.0, float(surviving_units))


def implied_survivors_from_hp_loss(stage: int, hp_loss: float) -> float:
    """Inverts Set 19 HP loss formula to estimate observed surviving enemy units."""
    base = float(_STAGE_BASE_DAMAGE.get(int(stage), 15 if stage >= 7 else 0))
    return max(0.0, float(hp_loss) - base)


def _norm_key(s: str) -> str:
    return _NON_ALNUM_RE.sub("", str(s).lower())


def _safe_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: Optional[int] = None) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _parse_stage_round(
    stage_round: Any = None,
    stage: Any = None,
    round_num: Any = None,
) -> tuple[int, int, str]:
    sr = str(stage_round or "").strip()
    m = _STAGE_ROUND_RE.match(sr)
    if m:
        s, r = int(m.group(1)), int(m.group(2))
        return s, r, f"{s}-{r}"
    s_i = _safe_int(stage, 0) or 0
    r_i = _safe_int(round_num, 0) or 0
    if s_i > 0:
        return s_i, max(1, r_i), f"{s_i}-{max(1, r_i)}"
    return 0, 0, sr or "0-0"


def stage_bucket_label(stage: int) -> str:
    if stage <= 2:
        return "Stage_2"
    if stage == 3:
        return "Stage_3"
    if stage == 4:
        return "Stage_4"
    return "Stage_5+"


def normalize_winner_label(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "Blue" if raw else "Red"
    if isinstance(raw, (int, float)):
        if raw == 1 or raw == 1.0:
            return "Blue"
        if raw == 0 or raw == 0.0:
            return "Red"
        return None
    s = str(raw).strip().lower()
    if s in ("blue", "win", "victory", "self", "1", "true", "team0", "0_win"):
        return "Blue"
    if s in ("red", "loss", "defeat", "lose", "opponent", "0", "false", "team1", "1_win"):
        return "Red"
    if s in ("draw", "tie", "2"):
        return "Draw"
    return None


def canonical_unit_key(
    raw_name: str,
    dp: Optional[DatapackContext] = None,
    id_aliases: Optional["DatapackAliasResolver"] = None,
) -> str:
    """Maps any champion string (`DA_Ahri19`, `DA_18_Elise`, `TFT19_Ahri`) to canonical datapack ID."""
    if not raw_name:
        return "UNKNOWN"
    if id_aliases is not None:
        resolved = id_aliases.resolve_champion(raw_name)
        if resolved:
            return resolved
    if dp is not None:
        mapped = dp.map_champion_id(raw_name, raw_name)
        if mapped:
            return mapped
    return str(raw_name).strip()


class DatapackAliasResolver:
    """Loads optional `id_aliases.json` (e.g. `DA_18_*` / `TFT19_*` -> canonical `DA_*`) from a datapack."""

    def __init__(self, dp: DatapackContext) -> None:
        self.dp = dp
        self.champ_aliases: dict[str, str] = {}
        self.item_aliases: dict[str, str] = {}
        self.trait_aliases: dict[str, str] = {}
        self._load_aliases(dp.data_dir / "id_aliases.json")

    def _load_aliases(self, alias_path: Path) -> None:
        if not alias_path.is_file():
            return
        try:
            raw = json.loads(alias_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, Mapping):
            return
        if any(k in raw for k in ("champions", "items", "traits")):
            for src_k, dst_map in (
                ("champions", self.champ_aliases),
                ("items", self.item_aliases),
                ("traits", self.trait_aliases),
            ):
                sub = raw.get(src_k)
                if isinstance(sub, Mapping):
                    for k, v in sub.items():
                        if k and v:
                            dst_map[str(k)] = str(v)
                            dst_map[_norm_key(str(k))] = str(v)
        else:
            # Flat map fallback: route to champs/items/traits based on target membership
            for k, v in raw.items():
                if not k or not v:
                    continue
                ks, vs = str(k), str(v)
                if vs in self.dp.champions_by_id:
                    self.champ_aliases[ks] = vs
                    self.champ_aliases[_norm_key(ks)] = vs
                elif vs in self.dp.items_by_id:
                    self.item_aliases[ks] = vs
                    self.item_aliases[_norm_key(ks)] = vs
                elif vs in self.dp.trait_ids:
                    self.trait_aliases[ks] = vs
                    self.trait_aliases[_norm_key(ks)] = vs

    def resolve_champion(self, raw_cid: Optional[str], raw_name: Optional[str] = None) -> Optional[str]:
        for cand in (raw_cid, raw_name):
            if not cand:
                continue
            s = str(cand).strip()
            if s in self.dp.champions_by_id:
                return s
            if s in self.champ_aliases and self.champ_aliases[s] in self.dp.champions_by_id:
                return self.champ_aliases[s]
            nk = _norm_key(s)
            if nk in self.champ_aliases and self.champ_aliases[nk] in self.dp.champions_by_id:
                return self.champ_aliases[nk]
        return self.dp.map_champion_id(raw_cid, raw_name)

    def resolve_item(self, raw_item: Optional[str]) -> Optional[str]:
        if not raw_item:
            return None
        s = str(raw_item).strip()
        if s in self.dp.items_by_id:
            return s
        if s in self.item_aliases and self.item_aliases[s] in self.dp.items_by_id:
            return self.item_aliases[s]
        nk = _norm_key(s)
        if nk in self.item_aliases and self.item_aliases[nk] in self.dp.items_by_id:
            return self.item_aliases[nk]
        return self.dp.map_item_id(s)

    def resolve_trait(self, raw_trait: Optional[str]) -> Optional[str]:
        if not raw_trait:
            return None
        s = str(raw_trait).strip()
        if s in self.dp.trait_ids:
            return s
        if s in self.trait_aliases:
            return self.trait_aliases[s]
        nk = _norm_key(s)
        if nk in self.trait_aliases:
            return self.trait_aliases[nk]
        return s


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class UnitPlacementInput:
    raw_name: str
    champion_id: Optional[str]
    star: int
    row: int
    col: int
    raw_items: list[str] = field(default_factory=list)
    mapped_items: list[str] = field(default_factory=list)
    extra_traits: list[str] = field(default_factory=list)
    permanent_stacks: int = 0
    is_player_local_coords: bool = True

    def to_precombat_dict(self) -> dict[str, Any]:
        return {
            "raw_name": self.raw_name,
            "champion_id": self.champion_id,
            "star": int(self.star),
            "row": int(self.row),
            "col": int(self.col),
            "raw_items": list(self.raw_items),
            "mapped_items": list(self.mapped_items),
            "extra_traits": list(self.extra_traits),
            "permanent_stacks": int(self.permanent_stacks),
            "is_player_local_coords": bool(self.is_player_local_coords),
        }


@dataclass
class UnitBattleStatsTruth:
    team: int  # 0=Blue, 1=Red
    raw_name: str
    champion_id: str
    phy_dmg: float = 0.0
    mag_dmg: float = 0.0
    true_dmg: float = 0.0
    total_dmg: float = 0.0
    phy_blocked: float = 0.0
    mag_blocked: float = 0.0
    true_blocked: float = 0.0
    total_blocked: float = 0.0
    shielded: float = 0.0
    healed: float = 0.0


@dataclass
class CombatGroundTruthOnly:
    """Strictly post-combat / benchmark-reference fields. NEVER passed to predictors!"""

    observed_winner: str  # "Blue" | "Red" | "Draw"
    y_blue: Optional[float]  # 1.0 Blue, 0.0 Red, None Draw
    reference_baseline_p_blue: Optional[float] = None
    blue_hp_loss: Optional[float] = None
    red_hp_loss: Optional[float] = None
    observed_blue_survivors: Optional[int] = None
    observed_red_survivors: Optional[int] = None
    battle_stats_units: list[UnitBattleStatsTruth] = field(default_factory=list)


@dataclass
class MacroCombatRecord:
    """Canonical real-replay combat record with hard separation of pre-combat vs post-combat fields."""

    combat_id: str
    match_uuid: str
    stage: int
    round_num: int
    stage_round: str
    blue_units: list[UnitPlacementInput]
    red_units: list[UnitPlacementInput]
    blue_augments: list[str] = field(default_factory=list)
    red_augments: list[str] = field(default_factory=list)
    portal: Optional[str] = None
    collab_pieces: list[str] = field(default_factory=list)
    split: str = "unspecified"
    recorder_tier: Optional[str] = None
    riot_lobby_id: Optional[str] = None
    capture_mode: str = "single_recorder"
    ground_truth_only: CombatGroundTruthOnly = field(
        default_factory=lambda: CombatGroundTruthOnly(observed_winner="Draw", y_blue=None)
    )

    @property
    def group_id(self) -> str:
        """Primary leak-free grouping key: `riot_lobby_id` if present, else `match_uuid`."""
        return self.riot_lobby_id or self.match_uuid

    def to_precombat_view(self) -> dict[str, Any]:
        """Returns a strictly leakage-free dictionary containing ONLY pre-combat observable inputs."""
        view = {
            "combat_id": self.combat_id,
            "match_uuid": self.match_uuid,
            "stage": int(self.stage),
            "round_num": int(self.round_num),
            "stage_round": self.stage_round,
            "blue_units": [u.to_precombat_dict() for u in self.blue_units],
            "red_units": [u.to_precombat_dict() for u in self.red_units],
            "blue_augments": list(self.blue_augments),
            "red_augments": list(self.red_augments),
            "portal": self.portal,
            "collab_pieces": list(self.collab_pieces),
        }
        return view

    @property
    def has_known_augment(self) -> bool:
        return bool(self.blue_augments or self.red_augments)

    @property
    def total_items(self) -> int:
        return sum(len(u.raw_items) for u in self.blue_units) + sum(
            len(u.raw_items) for u in self.red_units
        )


@dataclass
class SimUnitTelemetry:
    unit_id: int
    team: str  # "Blue" | "Red"
    champion_id: str
    star: int = 1
    row: int = 0
    col: int = 0
    cast_rate: float = 0.0
    first_cast_mean_sec: Optional[float] = None
    first_cast_std_sec: Optional[float] = None
    casts_mean: Optional[float] = None
    phy_dmg_mean: Optional[float] = None
    mag_dmg_mean: Optional[float] = None
    true_dmg_mean: Optional[float] = None
    total_dmg_mean: Optional[float] = None
    damage_blocked_mean: Optional[float] = None
    damage_taken_mean: Optional[float] = None
    shielding_done_mean: Optional[float] = None
    healing_done_mean: Optional[float] = None
    survival_rate: Optional[float] = None
    kills_mean: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "team": self.team,
            "champion_id": self.champion_id,
            "star": self.star,
            "row": self.row,
            "col": self.col,
            "cast_rate": self.cast_rate,
            "first_cast_mean_sec": self.first_cast_mean_sec,
            "first_cast_std_sec": self.first_cast_std_sec,
            "casts_mean": self.casts_mean,
            "phy_dmg_mean": self.phy_dmg_mean,
            "mag_dmg_mean": self.mag_dmg_mean,
            "true_dmg_mean": self.true_dmg_mean,
            "total_dmg_mean": self.total_dmg_mean,
            "damage_blocked_mean": self.damage_blocked_mean,
            "damage_taken_mean": self.damage_taken_mean,
            "shielding_done_mean": self.shielding_done_mean,
            "healing_done_mean": self.healing_done_mean,
            "survival_rate": self.survival_rate,
            "kills_mean": self.kills_mean,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SimUnitTelemetry":
        return cls(
            unit_id=int(d.get("unit_id", 0)),
            team=str(d.get("team", "Blue")),
            champion_id=str(d.get("champion_id", "")),
            star=int(d.get("star", 1)),
            row=int(d.get("row", 0)),
            col=int(d.get("col", 0)),
            cast_rate=float(d.get("cast_rate", 0.0)),
            first_cast_mean_sec=_safe_float(d.get("first_cast_mean_sec")),
            first_cast_std_sec=_safe_float(d.get("first_cast_std_sec")),
            casts_mean=_safe_float(d.get("casts_mean")),
            phy_dmg_mean=_safe_float(d.get("phy_dmg_mean")),
            mag_dmg_mean=_safe_float(d.get("mag_dmg_mean")),
            true_dmg_mean=_safe_float(d.get("true_dmg_mean")),
            total_dmg_mean=_safe_float(d.get("total_dmg_mean")),
            damage_blocked_mean=_safe_float(d.get("damage_blocked_mean")),
            damage_taken_mean=_safe_float(d.get("damage_taken_mean")),
            shielding_done_mean=_safe_float(d.get("shielding_done_mean")),
            healing_done_mean=_safe_float(d.get("healing_done_mean")),
            survival_rate=_safe_float(d.get("survival_rate")),
            kills_mean=_safe_float(d.get("kills_mean")),
        )


@dataclass
class CombatSimResult:
    combat_id: str
    status: str  # "ok" | "unmapped_champ" | "unmapped_item" | "compile_error" | "sim_error"
    error: Optional[str] = None
    unmapped_champions: list[str] = field(default_factory=list)
    unmapped_items: list[str] = field(default_factory=list)
    num_runs: int = 0
    blue_wins: int = 0
    red_wins: int = 0
    draws: int = 0
    blue_win_rate: float = 0.5
    red_win_rate: float = 0.5
    draw_rate: float = 0.0
    duration: dict[str, float] = field(default_factory=dict)
    blue_survivors: dict[str, float] = field(default_factory=dict)
    red_survivors: dict[str, float] = field(default_factory=dict)
    blue_remaining_hp: dict[str, float] = field(default_factory=dict)
    red_remaining_hp: dict[str, float] = field(default_factory=dict)
    unit_telemetry: list[SimUnitTelemetry] = field(default_factory=list)
    has_rich_telemetry: bool = False
    extra_probes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "combat_id": self.combat_id,
            "status": self.status,
            "error": self.error,
            "unmapped_champions": self.unmapped_champions,
            "unmapped_items": self.unmapped_items,
            "num_runs": self.num_runs,
            "blue_wins": self.blue_wins,
            "red_wins": self.red_wins,
            "draws": self.draws,
            "blue_win_rate": self.blue_win_rate,
            "red_win_rate": self.red_win_rate,
            "draw_rate": self.draw_rate,
            "duration": self.duration,
            "blue_survivors": self.blue_survivors,
            "red_survivors": self.red_survivors,
            "blue_remaining_hp": self.blue_remaining_hp,
            "red_remaining_hp": self.red_remaining_hp,
            "unit_telemetry": [u.to_dict() for u in self.unit_telemetry],
            "has_rich_telemetry": self.has_rich_telemetry,
            "extra_probes": self.extra_probes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CombatSimResult":
        return cls(
            combat_id=str(d["combat_id"]),
            status=str(d.get("status", "ok")),
            error=d.get("error"),
            unmapped_champions=list(d.get("unmapped_champions", []) or []),
            unmapped_items=list(d.get("unmapped_items", []) or []),
            num_runs=int(d.get("num_runs", 0)),
            blue_wins=int(d.get("blue_wins", 0)),
            red_wins=int(d.get("red_wins", 0)),
            draws=int(d.get("draws", 0)),
            blue_win_rate=float(d.get("blue_win_rate", 0.5)),
            red_win_rate=float(d.get("red_win_rate", 0.5)),
            draw_rate=float(d.get("draw_rate", 0.0)),
            duration=dict(d.get("duration", {}) or {}),
            blue_survivors=dict(d.get("blue_survivors", {}) or {}),
            red_survivors=dict(d.get("red_survivors", {}) or {}),
            blue_remaining_hp=dict(d.get("blue_remaining_hp", {}) or {}),
            red_remaining_hp=dict(d.get("red_remaining_hp", {}) or {}),
            unit_telemetry=[
                SimUnitTelemetry.from_dict(u) for u in (d.get("unit_telemetry", []) or [])
            ],
            has_rich_telemetry=bool(d.get("has_rich_telemetry", False)),
            extra_probes=dict(d.get("extra_probes", {}) or {}),
        )


# ---------------------------------------------------------------------------
# Flexible Benchmark Loader
# ---------------------------------------------------------------------------


def _parse_unit_list(
    raw_units: Any,
    dp: Optional[DatapackContext] = None,
) -> list[UnitPlacementInput]:
    out: list[UnitPlacementInput] = []
    if isinstance(raw_units, Mapping):
        # Raw MetaTFT dict keyed by cell_N
        items_iter = []
        for cell_k, u_v in raw_units.items():
            if isinstance(u_v, Mapping):
                merged = dict(u_v)
                merged.setdefault("cell", cell_k)
                items_iter.append(merged)
    elif isinstance(raw_units, Sequence) and not isinstance(raw_units, (str, bytes)):
        items_iter = [u for u in raw_units if isinstance(u, Mapping)]
    else:
        return out

    for u in items_iter:
        row = _safe_int(u.get("row"))
        col = _safe_int(u.get("col"))
        if row is None or col is None:
            rc = cell_to_local_rc(u.get("cell"))
            if rc is not None:
                row, col = rc
        if row is None or col is None:
            tid = _safe_int(u.get("tile_id", u.get("tile")))
            if tid is not None and 0 <= tid < 28:
                row, col = tid // 7, tid % 7
        if row is None or col is None:
            continue
        is_local = bool(u.get("is_player_local_coords", True))
        if not is_local and 4 <= row <= 7:
            row -= 4
            is_local = True
        if not (0 <= row <= 3 and 0 <= col <= 6):
            continue

        raw_name = str(
            u.get("metatft_name")
            or u.get("raw_name")
            or u.get("name")
            or u.get("champion_id")
            or ""
        ).strip()
        explicit_cid = u.get("champion_id")
        mapped_cid: Optional[str] = None
        if dp is not None:
            mapped_cid = dp.map_champion_id(
                str(explicit_cid) if explicit_cid else None,
                raw_name if raw_name else None,
            )
        elif explicit_cid:
            mapped_cid = str(explicit_cid)

        star = _safe_int(u.get("star", u.get("tier", u.get("level"))), 1) or 1
        star = max(1, min(4, star))

        raw_items: list[str] = []
        if isinstance(u.get("metatft_items"), list) and u["metatft_items"]:
            raw_items = [str(x) for x in u["metatft_items"] if x]
        elif isinstance(u.get("raw_items"), list) and u["raw_items"]:
            raw_items = [str(x) for x in u["raw_items"] if x]
        else:
            for slot in ("item_1", "item_2", "item_3"):
                if u.get(slot):
                    raw_items.append(str(u[slot]))
            if not raw_items and isinstance(u.get("items"), list):
                raw_items = [str(x) for x in u["items"] if x]

        mapped_items: list[str] = []
        if dp is not None:
            # Prefer explicit mapped items if valid in dp, else map raw_items
            explicit_items = u.get("items") if isinstance(u.get("items"), list) else []
            for idx, rit in enumerate(raw_items):
                cand = explicit_items[idx] if idx < len(explicit_items) and explicit_items[idx] else rit
                mit = dp.map_item_id(str(cand)) or dp.map_item_id(rit)
                if mit:
                    mapped_items.append(mit)
        else:
            if isinstance(u.get("mapped_items"), list):
                mapped_items = [str(x) for x in u["mapped_items"] if x]
            elif isinstance(u.get("items"), list):
                mapped_items = [str(x) for x in u["items"] if x]

        extra_traits: list[str] = []
        raw_et = u.get("extra_traits")
        if isinstance(raw_et, list):
            extra_traits = [str(t) for t in raw_et if t]
        elif isinstance(u.get("traits"), list):
            # Preserve dynamic traits like DA_Collab19 if recorded on unit
            for t in u["traits"]:
                ts = str(t)
                if "collab" in ts.lower():
                    extra_traits.append(ts)

        out.append(
            UnitPlacementInput(
                raw_name=raw_name or (mapped_cid or "UNKNOWN"),
                champion_id=mapped_cid,
                star=star,
                row=row,
                col=col,
                raw_items=raw_items,
                mapped_items=mapped_items,
                extra_traits=extra_traits,
                permanent_stacks=_safe_int(u.get("permanent_stacks"), 0) or 0,
                is_player_local_coords=is_local,
            )
        )
    out.sort(key=lambda x: (x.row, x.col, x.raw_name, x.star))
    return out


def _parse_battle_stats(
    raw_bs: Any,
    dp: Optional[DatapackContext] = None,
) -> list[UnitBattleStatsTruth]:
    if not raw_bs:
        return []
    if isinstance(raw_bs, str):
        try:
            raw_bs = json.loads(raw_bs)
        except Exception:
            return []
    out: list[UnitBattleStatsTruth] = []

    def _add_unit(team_idx: int, u: Mapping[str, Any]) -> None:
        raw_n = str(u.get("name") or u.get("champion_id") or u.get("raw_name") or "").strip()
        if not raw_n:
            return
        cid = canonical_unit_key(raw_n, dp)
        phy = _safe_float(u.get("phy_dmg", u.get("physical_dmg")), 0.0) or 0.0
        mag = _safe_float(u.get("mag_dmg", u.get("magic_dmg")), 0.0) or 0.0
        tru = _safe_float(u.get("true_dmg"), 0.0) or 0.0
        tot = _safe_float(u.get("total_dmg"), phy + mag + tru) or 0.0
        pb = _safe_float(u.get("phy_blocked"), 0.0) or 0.0
        mb = _safe_float(u.get("mag_blocked"), 0.0) or 0.0
        tb = _safe_float(u.get("true_blocked"), 0.0) or 0.0
        tot_b = _safe_float(u.get("total_blocked", u.get("blocked")), pb + mb + tb) or 0.0
        sh = _safe_float(u.get("shielded", u.get("shield")), 0.0) or 0.0
        hl = _safe_float(u.get("healed", u.get("heal")), 0.0) or 0.0
        out.append(
            UnitBattleStatsTruth(
                team=int(team_idx),
                raw_name=raw_n,
                champion_id=cid,
                phy_dmg=phy,
                mag_dmg=mag,
                true_dmg=tru,
                total_dmg=tot,
                phy_blocked=pb,
                mag_blocked=mb,
                true_blocked=tb,
                total_blocked=tot_b,
                shielded=sh,
                healed=hl,
            )
        )

    if isinstance(raw_bs, list):
        for entry in raw_bs:
            if not isinstance(entry, Mapping):
                continue
            if "units" in entry and isinstance(entry["units"], list):
                t_idx = _safe_int(entry.get("team"), 0) or 0
                for u in entry["units"]:
                    if isinstance(u, Mapping):
                        _add_unit(t_idx, u)
            elif "team" in entry and ("name" in entry or "champion_id" in entry):
                t_raw = entry.get("team")
                t_idx = 0 if str(t_raw).lower() in ("0", "blue", "self") else 1
                _add_unit(t_idx, entry)
    elif isinstance(raw_bs, Mapping):
        for k, t_idx in (
            ("team_0_units", 0),
            ("team0", 0),
            ("blue", 0),
            ("self", 0),
            ("0", 0),
            ("team_1_units", 1),
            ("team1", 1),
            ("red", 1),
            ("opponent", 1),
            ("1", 1),
        ):
            arr = raw_bs.get(k)
            if isinstance(arr, list):
                for u in arr:
                    if isinstance(u, Mapping):
                        _add_unit(t_idx, u)
    return out


def _extract_reference_baseline(raw: Mapping[str, Any]) -> Optional[float]:
    """Extracts MetaTFT external baseline P(Blue wins) strictly for reporting."""
    rb = raw.get("reference_baseline")
    if isinstance(rb, (int, float)):
        p = _safe_float(rb)
        return p if p is not None and 0.0 <= p <= 1.0 else None
    if isinstance(rb, Mapping):
        for k in ("prediction", "p_blue", "win_prob", "metatft_prediction", "blue_win_prob"):
            p = _safe_float(rb.get(k))
            if p is not None:
                if p > 1.0 and p <= 100.0:
                    p = p / 100.0
                if 0.0 <= p <= 1.0:
                    return p
    wi = raw.get("winrate_info")
    if isinstance(wi, Mapping):
        md = wi.get("model_data") if isinstance(wi.get("model_data"), Mapping) else wi
        p = _safe_float(md.get("prediction"))
        if p is not None:
            if p > 1.0 and p <= 100.0:
                p = p / 100.0
            if 0.0 <= p <= 1.0:
                return p
    return None


def parse_benchmark_record(
    raw: Mapping[str, Any],
    dp: Optional[DatapackContext] = None,
    default_split: str = "unspecified",
) -> Optional[MacroCombatRecord]:
    """Parses one combat dict from `@data-bench` JSONL/JSON or derived corpus into `MacroCombatRecord`."""
    matchup = raw.get("matchup") if isinstance(raw.get("matchup"), Mapping) else {}
    blue_obj = matchup.get("blue") if isinstance(matchup.get("blue"), Mapping) else raw.get("blue")
    red_obj = matchup.get("red") if isinstance(matchup.get("red"), Mapping) else raw.get("red")

    raw_blue_units = (
        (blue_obj.get("units") if isinstance(blue_obj, Mapping) else None)
        or raw.get("blue_units")
        or raw.get("self_units")
        or raw.get("board_pieces")
    )
    raw_red_units = (
        (red_obj.get("units") if isinstance(red_obj, Mapping) else None)
        or raw.get("red_units")
        or raw.get("opponent_units")
        or raw.get("opponent_board_pieces")
    )

    blue_units = _parse_unit_list(raw_blue_units, dp)
    red_units = _parse_unit_list(raw_red_units, dp)
    if not blue_units or not red_units:
        return None

    stage, round_num, sr = _parse_stage_round(
        raw.get("stage_round"),
        raw.get("stage", matchup.get("stage")),
        raw.get("round_num"),
    )
    match_uuid = str(
        raw.get("match_uuid")
        or raw.get("uuid")
        or raw.get("game_id")
        or raw.get("match_id")
        or ""
    ).strip()
    combat_id = str(raw.get("combat_id") or raw.get("id") or f"{match_uuid}_{sr}").strip()

    # Winner / label extraction -> strictly placed into ground_truth_only
    observed = raw.get("observed") if isinstance(raw.get("observed"), Mapping) else {}
    winner = (
        normalize_winner_label(raw.get("observed_winner"))
        or normalize_winner_label(observed.get("winner"))
        or normalize_winner_label(observed.get("blue_won"))
        or normalize_winner_label(observed.get("blue_outcome"))
        or normalize_winner_label(raw.get("winner"))
        or normalize_winner_label(raw.get("recorder_round_outcome"))
        or normalize_winner_label(raw.get("outcome"))
        or normalize_winner_label(raw.get("label"))
        or normalize_winner_label(raw.get("y_blue"))
        or normalize_winner_label(raw.get("y"))
    )
    if winner is None:
        return None
    y_blue = 1.0 if winner == "Blue" else (0.0 if winner == "Red" else None)

    # Pre-combat augments
    blue_augs = list(
        (blue_obj.get("augments") if isinstance(blue_obj, Mapping) and blue_obj.get("augments") else None)
        or raw.get("blue_augments")
        or raw.get("self_augments")
        or raw.get("picked_augments")
        or []
    )
    red_augs = list(
        (red_obj.get("augments") if isinstance(red_obj, Mapping) and red_obj.get("augments") else None)
        or raw.get("red_augments")
        or raw.get("opponent_augments")
        or []
    )
    blue_augs = [str(a) for a in blue_augs if a]
    red_augs = [str(a) for a in red_augs if a]

    # Pre-combat portal & collab pieces
    portal = raw.get("portal")
    portal_str = str(portal) if portal else None
    raw_collab = raw.get("collab_champions") if raw.get("collab_champions") is not None else raw.get("collab_pieces")
    collab_list: list[str] = []
    if isinstance(raw_collab, list):
        collab_list = [str(x) for x in raw_collab if x]
    elif isinstance(raw_collab, Mapping):
        if isinstance(raw_collab.get("champions"), list):
            collab_list = [str(x) for x in raw_collab["champions"] if x]
        else:
            for v in raw_collab.values():
                if isinstance(v, list):
                    collab_list.extend(str(x) for x in v if x)
                elif isinstance(v, str) and v:
                    collab_list.append(v)
    elif isinstance(raw_collab, str) and raw_collab.strip():
        collab_list = [raw_collab.strip()]

    # Post-combat truth fields
    raw_bs_obj = observed.get("battle_stats") if observed.get("battle_stats") is not None else raw.get("battle_stats")
    bs_units = _parse_battle_stats(raw_bs_obj, dp)
    ref_p = _extract_reference_baseline(raw)

    blue_hp_loss = _safe_float(observed.get("blue_hp_loss", raw.get("blue_hp_loss")))
    red_hp_loss = _safe_float(observed.get("red_hp_loss", raw.get("red_hp_loss")))
    if blue_hp_loss is None and red_hp_loss is None:
        hp_delta = _safe_float(raw.get("hp_delta", raw.get("self_hp_delta")))
        if hp_delta is not None and hp_delta < 0:
            blue_hp_loss = abs(hp_delta)
        lpd = _safe_float(raw.get("local_player_damage"))
        if lpd is not None and lpd > 0 and winner == "Red":
            blue_hp_loss = lpd
        elif lpd is not None and lpd > 0 and winner == "Blue":
            red_hp_loss = lpd

    obs_b_surv = _safe_int(observed.get("observed_blue_survivors", raw.get("observed_blue_survivors")))
    obs_r_surv = _safe_int(observed.get("observed_red_survivors", raw.get("observed_red_survivors")))
    imp_ws = _safe_int(observed.get("implied_winner_survivors"))
    if imp_ws is not None:
        if winner == "Blue" and obs_b_surv is None:
            obs_b_surv = imp_ws
            obs_r_surv = 0
        elif winner == "Red" and obs_r_surv is None:
            obs_r_surv = imp_ws
            obs_b_surv = 0
    if (obs_b_surv is None or obs_r_surv is None) and isinstance(
        observed.get("surviving_non_summon_count"), (list, tuple)
    ):
        sc = observed["surviving_non_summon_count"]
        if len(sc) == 2:
            obs_b_surv = _safe_int(sc[0])
            obs_r_surv = _safe_int(sc[1])

    gt = CombatGroundTruthOnly(
        observed_winner=winner,
        y_blue=y_blue,
        reference_baseline_p_blue=ref_p,
        blue_hp_loss=blue_hp_loss,
        red_hp_loss=red_hp_loss,
        observed_blue_survivors=obs_b_surv,
        observed_red_survivors=obs_r_surv,
        battle_stats_units=bs_units,
    )

    return MacroCombatRecord(
        combat_id=combat_id,
        match_uuid=match_uuid,
        stage=stage,
        round_num=round_num,
        stage_round=sr,
        blue_units=blue_units,
        red_units=red_units,
        blue_augments=blue_augs,
        red_augments=red_augs,
        portal=portal_str,
        collab_pieces=collab_list,
        split=str(raw.get("split") or default_split),
        recorder_tier=str(raw["recorder_tier"]) if raw.get("recorder_tier") else None,
        riot_lobby_id=str(raw["riot_lobby_id"]) if raw.get("riot_lobby_id") else None,
        capture_mode=str(raw.get("capture_mode") or "single_recorder"),
        ground_truth_only=gt,
    )


def load_benchmark_split(
    path: str | Path,
    dp: Optional[DatapackContext] = None,
    *,
    split_name: str = "unspecified",
    max_records: int = 0,
    include_draws: bool = False,
) -> list[MacroCombatRecord]:
    """Loads a JSONL or JSON split file into normalized `MacroCombatRecord` list."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark split not found: {p}")

    raw_items: list[dict[str, Any]] = []
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                raw_items.append(json.loads(s))
                if max_records > 0 and len(raw_items) >= max_records:
                    break
    else:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            raw_items = loaded
        elif isinstance(loaded, dict):
            for key in ("combats", "records", "rows", "items", "data"):
                if isinstance(loaded.get(key), list):
                    raw_items = loaded[key]
                    break
        if max_records > 0:
            raw_items = raw_items[:max_records]

    records: list[MacroCombatRecord] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        rec = parse_benchmark_record(item, dp=dp, default_split=split_name)
        if rec is None:
            continue
        if not include_draws and rec.ground_truth_only.observed_winner == "Draw":
            continue
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Rust Simulator Runner (Graceful Dual-API: Current + Upgraded PySeasonCompiler)
# ---------------------------------------------------------------------------


def _datapack_fingerprint(data_dir: Path) -> str:
    h = hashlib.sha256()
    for fname in ("manifest.json", "champions.json", "items.json", "traits_and_augments.json"):
        fp = data_dir / fname
        if fp.is_file():
            h.update(fname.encode("utf-8"))
            h.update(fp.read_bytes())
    return h.hexdigest()[:16]


def _extract_unit_telemetry_from_raw(
    raw_dist: Mapping[str, Any],
    precombat: Mapping[str, Any],
) -> tuple[list[SimUnitTelemetry], bool]:
    """Gracefully parses per-unit telemetry from both current and upgraded `tft_py` outputs."""
    # Map unit_id -> (star, row, col) from deterministic unit ordering (blue then red)
    pos_by_idx: list[tuple[str, str, int, int, int]] = []
    for team_lbl, key in (("Blue", "blue_units"), ("Red", "red_units")):
        for u in precombat.get(key, []):
            pos_by_idx.append(
                (
                    team_lbl,
                    str(u.get("champion_id") or u.get("raw_name") or ""),
                    int(u.get("star", 1)),
                    int(u.get("row", 0)),
                    int(u.get("col", 0)),
                )
            )

    # First-cast table (present in current & upgraded APIs)
    casts_by_uid: dict[int, Mapping[str, Any]] = {}
    for entry in raw_dist.get("unit_first_casts", []) or []:
        if isinstance(entry, Mapping):
            casts_by_uid[int(entry.get("unit_id", -1))] = entry

    # Rich per-unit telemetry table (added by @rust-sim)
    rich_list = (
        raw_dist.get("unit_telemetry")
        or raw_dist.get("unit_stats")
        or raw_dist.get("units_telemetry")
        or raw_dist.get("per_unit_telemetry")
    )
    has_rich = isinstance(rich_list, list) and len(rich_list) > 0

    def _mean_or_scalar(val: Any) -> Optional[float]:
        if isinstance(val, Mapping):
            return _safe_float(val.get("mean"))
        return _safe_float(val)

    telemetry: list[SimUnitTelemetry] = []
    if has_rich:
        for idx, entry in enumerate(rich_list):
            if not isinstance(entry, Mapping):
                continue
            uid = int(entry.get("unit_id", idx))
            fc = casts_by_uid.get(uid, {})
            meta = pos_by_idx[uid] if 0 <= uid < len(pos_by_idx) else None
            team = str(entry.get("team") or fc.get("team") or (meta[0] if meta else "Blue"))
            cid = str(entry.get("champion_id") or fc.get("champion_id") or (meta[1] if meta else ""))
            phy = _mean_or_scalar(
                entry.get("phy_dmg_dealt", entry.get("phy_dmg", entry.get("phy_dmg_mean")))
            )
            mag = _mean_or_scalar(
                entry.get("mag_dmg_dealt", entry.get("mag_dmg", entry.get("mag_dmg_mean")))
            )
            tru = _mean_or_scalar(
                entry.get("true_dmg_dealt", entry.get("true_dmg", entry.get("true_dmg_mean")))
            )
            tot = _mean_or_scalar(
                entry.get(
                    "damage_dealt",
                    entry.get("total_dmg", entry.get("total_dmg_mean", entry.get("damage_dealt_mean"))),
                )
            )
            if tot is None and any(x is not None for x in (phy, mag, tru)):
                tot = (phy or 0.0) + (mag or 0.0) + (tru or 0.0)
            blk = _mean_or_scalar(
                entry.get(
                    "damage_blocked",
                    entry.get("total_blocked", entry.get("blocked", entry.get("damage_blocked_mean"))),
                )
            )
            tkn = _mean_or_scalar(
                entry.get("damage_taken", entry.get("taken", entry.get("damage_taken_mean")))
            )
            shd = _mean_or_scalar(
                entry.get(
                    "shield_absorbed_done_mean",
                    entry.get(
                        "shield_absorbed_done",
                        entry.get(
                            "shielding_done_mean",
                            entry.get("shielding_done", entry.get("shielded", entry.get("shield"))),
                        ),
                    ),
                )
            )
            hl = _mean_or_scalar(
                entry.get(
                    "healing_done",
                    entry.get("healed", entry.get("heal", entry.get("healing_done_mean"))),
                )
            )
            surv = _mean_or_scalar(entry.get("survival_rate", entry.get("alive_rate")))
            casts_m = _mean_or_scalar(
                entry.get("casts", entry.get("spell_casts", entry.get("casts_mean")))
            )
            kills_m = _mean_or_scalar(entry.get("kills", entry.get("kills_mean")))
            telemetry.append(
                SimUnitTelemetry(
                    unit_id=uid,
                    team=team,
                    champion_id=cid,
                    star=meta[2] if meta else 1,
                    row=meta[3] if meta else 0,
                    col=meta[4] if meta else 0,
                    cast_rate=float(
                        entry.get("cast_rate", fc.get("cast_rate", 0.0)) or 0.0
                    ),
                    first_cast_mean_sec=_safe_float(
                        entry.get("first_cast_mean_sec", fc.get("mean_sec"))
                    ),
                    first_cast_std_sec=_safe_float(
                        entry.get("first_cast_std_sec", fc.get("std_sec"))
                    ),
                    casts_mean=casts_m,
                    phy_dmg_mean=phy,
                    mag_dmg_mean=mag,
                    true_dmg_mean=tru,
                    total_dmg_mean=tot,
                    damage_blocked_mean=blk,
                    damage_taken_mean=tkn,
                    shielding_done_mean=shd,
                    healing_done_mean=hl,
                    survival_rate=surv,
                    kills_mean=kills_m,
                )
            )
    else:
        # Fallback to current tft_py unit_first_casts only
        for idx, fc in enumerate(raw_dist.get("unit_first_casts", []) or []):
            if not isinstance(fc, Mapping):
                continue
            uid = int(fc.get("unit_id", idx))
            meta = pos_by_idx[uid] if 0 <= uid < len(pos_by_idx) else None
            telemetry.append(
                SimUnitTelemetry(
                    unit_id=uid,
                    team=str(fc.get("team", meta[0] if meta else "Blue")),
                    champion_id=str(fc.get("champion_id", meta[1] if meta else "")),
                    star=meta[2] if meta else 1,
                    row=meta[3] if meta else 0,
                    col=meta[4] if meta else 0,
                    cast_rate=float(fc.get("cast_rate", 0.0) or 0.0),
                    first_cast_mean_sec=_safe_float(fc.get("mean_sec")),
                    first_cast_std_sec=_safe_float(fc.get("std_sec")),
                )
            )
    return telemetry, has_rich


def build_matchup_file_from_precombat(
    precombat: Mapping[str, Any],
    dp: DatapackContext,
    *,
    seed: int = 0,
    allow_partial_items: bool = False,
    include_known_augments: bool = True,
    alias_resolver: Optional[DatapackAliasResolver] = None,
    emit_extra_traits: bool = False,
) -> tuple[Optional[dict[str, Any]], list[str], list[str]]:
    """Constructs a `tft-schema::MatchupFile` dict strictly from a pre-combat view.

    Returns `(matchup_dict_or_None, unmapped_champions, unmapped_items)`.
    """
    assert_no_forbidden_fields(precombat, context="build_matchup_file")

    resolver = alias_resolver if alias_resolver is not None else DatapackAliasResolver(dp)
    unmapped_champs: list[str] = []
    unmapped_items: list[str] = []

    collab_set: set[str] = set()
    for c_raw in precombat.get("collab_pieces", []) or []:
        c_res = resolver.resolve_champion(str(c_raw), str(c_raw))
        if c_res:
            collab_set.add(c_res)
    collab_trait_id = (
        "DA_Collab19"
        if "DA_Collab19" in dp.trait_ids
        else next((t for t in dp.trait_ids if "collab" in t.lower()), None)
    )

    def _convert_team(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = []
        for u in units:
            raw_n = str(u.get("raw_name") or u.get("champion_id") or "")
            cid = resolver.resolve_champion(u.get("champion_id"), raw_n)
            if not cid or cid not in dp.champions_by_id:
                unmapped_champs.append(raw_n or str(u.get("champion_id")))
                continue
            mapped_its: list[str] = []
            raw_its = list(u.get("raw_items") or u.get("mapped_items") or [])
            for rit in raw_its:
                mit = resolver.resolve_item(str(rit))
                if mit and mit in dp.items_by_id:
                    mapped_its.append(mit)
                else:
                    unmapped_items.append(str(rit))
            entry: dict[str, Any] = {
                "champion_id": cid,
                "star": max(1, min(3, int(u.get("star", 1)))),
                "row": int(u["row"]),
                "col": int(u["col"]),
                "items": mapped_its[:3],
                "permanent_stacks": int(u.get("permanent_stacks", 0)),
                "is_player_local_coords": True,
            }
            if emit_extra_traits:
                et_list: list[str] = []
                for et in u.get("extra_traits", []) or []:
                    rt = resolver.resolve_trait(str(et))
                    if rt and rt in dp.trait_ids and rt not in et_list:
                        et_list.append(rt)
                if collab_trait_id and cid in collab_set and collab_trait_id not in et_list:
                    et_list.append(collab_trait_id)
                if et_list:
                    entry["extra_traits"] = et_list
            res.append(entry)
        return res

    blue_u = _convert_team(precombat.get("blue_units", []))
    red_u = _convert_team(precombat.get("red_units", []))

    if unmapped_champs or not blue_u or not red_u:
        return None, unmapped_champs, unmapped_items
    if unmapped_items and not allow_partial_items:
        return None, unmapped_champs, unmapped_items

    # Filter augments to those known in datapack traits_and_augments.json
    valid_augs: set[str] = set()
    ta_path = dp.data_dir / "traits_and_augments.json"
    if include_known_augments and ta_path.is_file():
        if not hasattr(dp, "_cached_augment_ids"):
            try:
                raw_ta = json.loads(ta_path.read_text(encoding="utf-8"))
                aug_ids = {
                    str(a["id"])
                    for a in (raw_ta.get("augments", []) if isinstance(raw_ta, dict) else [])
                    if isinstance(a, dict) and a.get("id")
                }
            except Exception:
                aug_ids = set()
            setattr(dp, "_cached_augment_ids", aug_ids)
        valid_augs = getattr(dp, "_cached_augment_ids")

    blue_augs = (
        [a for a in precombat.get("blue_augments", []) if a in valid_augs]
        if include_known_augments
        else []
    )
    red_augs = (
        [a for a in precombat.get("red_augments", []) if a in valid_augs]
        if include_known_augments
        else []
    )

    matchup: dict[str, Any] = {
        "schema_version": 1,
        "name": str(precombat.get("combat_id", "macro_g5")),
        "description": f"Real MetaTFT combat {precombat.get('stage_round', '')}",
        "patch": dp.patch,
        "seed": int(seed),
        "stage": max(1, min(7, int(precombat.get("stage", 4) or 4))),
        "sim_config_overrides": None,
        "blue": {
            "player_name": "Blue",
            "augments": blue_augs,
            "units": blue_u,
        },
        "red": {
            "player_name": "Red",
            "augments": red_augs,
            "units": red_u,
        },
    }
    if collab_trait_id and collab_set and emit_extra_traits:
        matchup["match_trait_grants"] = {collab_trait_id: sorted(collab_set)}
    return matchup, unmapped_champs, unmapped_items


class MacroSimRunner:
    """High-throughput Rust combat simulator adapter with automatic cached compiler detection & caching."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        sim_backend: Any = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.dp = load_datapack_context(self.data_dir)
        self.alias_resolver = DatapackAliasResolver(self.dp)
        self.backend = sim_backend if sim_backend is not None else import_tft_py()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.datapack_fp = _datapack_fingerprint(self.data_dir)

        # Feature-detect upgraded cached compiler from @rust-sim
        self._compiler: Any = None
        for cls_name in ("PySeasonCompiler", "SeasonCompiler"):
            cls_obj = getattr(self.backend, cls_name, None)
            if cls_obj is not None:
                try:
                    self._compiler = cls_obj(str(self.data_dir))
                    break
                except Exception:
                    self._compiler = None

        self.using_cached_compiler = self._compiler is not None
        self.has_batch_api = bool(
            self._compiler is not None
            and any(
                hasattr(self._compiler, m)
                for m in (
                    "simulate_matchups_batch",
                    "simulate_g5_batch",
                    "simulate_telemetry_batch",
                )
            )
        )
        self.supports_extra_traits = self._probe_extra_traits_support()

    def _probe_extra_traits_support(self) -> bool:
        """Detects if current `tft-schema` accepts `extra_traits` on `UnitPlacement`."""
        if not self.dp.champions_by_id or not self.dp.trait_ids:
            return False
        sample_cid = next(iter(self.dp.champions_by_id.keys()))
        sample_trait = next(iter(self.dp.trait_ids))
        probe = {
            "schema_version": 1,
            "patch": self.dp.patch,
            "seed": 1,
            "stage": 2,
            "blue": {
                "units": [
                    {
                        "champion_id": sample_cid,
                        "star": 1,
                        "row": 0,
                        "col": 3,
                        "items": [],
                        "extra_traits": [sample_trait],
                        "is_player_local_coords": True,
                    }
                ]
            },
            "red": {
                "units": [
                    {
                        "champion_id": sample_cid,
                        "star": 1,
                        "row": 0,
                        "col": 3,
                        "items": [],
                        "is_player_local_coords": True,
                    }
                ]
            },
        }
        try:
            self._compile_matchup(json.dumps(probe))
            return True
        except Exception:
            return False

    def _compile_matchup(self, matchup_json: str) -> Any:
        if self._compiler is not None:
            if hasattr(self._compiler, "compile_matchup_json"):
                return self._compiler.compile_matchup_json(matchup_json)
            if hasattr(self._compiler, "compile_json"):
                return self._compiler.compile_json(matchup_json)
        return self.backend.compile_matchup_json(str(self.data_dir), matchup_json)

    def _run_single_compiled(
        self,
        compiled: Any,
        num_runs: int,
        base_seed: int,
        ovr_json: Optional[str],
    ) -> dict[str, Any]:
        # Prefer simulate_telemetry if it returns superset of simulate_g5_distribution
        if hasattr(compiled, "simulate_telemetry"):
            try:
                return dict(compiled.simulate_telemetry(int(num_runs), int(base_seed), ovr_json))
            except TypeError:
                return dict(compiled.simulate_telemetry(int(num_runs), int(base_seed)))
        return dict(compiled.simulate_g5_distribution(int(num_runs), int(base_seed), ovr_json))

    def _cache_file_path(
        self,
        tag: str,
        num_runs: int,
        base_seed: int,
        config_overrides: Optional[dict[str, Any]],
        allow_partial_items: bool,
        mirror_red_col: bool = False,
        latent_probe_sigma: float = 0.0,
    ) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        key_obj = {
            "dp": self.datapack_fp,
            "tag": tag,
            "num_runs": int(num_runs),
            "base_seed": int(base_seed),
            "ovr": config_overrides or {},
            "partial_items": bool(allow_partial_items),
            "mirror_red_col": bool(mirror_red_col),
            "latent_probe_sigma": round(float(latent_probe_sigma), 4),
            "cached_compiler": bool(self.using_cached_compiler),
        }
        digest = hashlib.sha256(
            json.dumps(key_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return self.cache_dir / f"sim_cache_{tag}_{digest}.jsonl"

    @staticmethod
    def _mirror_red_matchup(matchup: Mapping[str, Any]) -> dict[str, Any]:
        """Creates a horizontally mirrored Red-side copy (`col -> 6 - col`) to marginalize Overwolf 50/50 flip."""
        out = json.loads(json.dumps(matchup))
        for u in out.get("red", {}).get("units", []):
            u["col"] = 6 - int(u["col"])
        return out

    @staticmethod
    def _merge_mirrored_results(orig: CombatSimResult, mirr: CombatSimResult) -> CombatSimResult:
        if orig.status != "ok":
            return mirr
        if mirr.status != "ok":
            return orig
        n_tot = orig.num_runs + mirr.num_runs
        b_w = orig.blue_wins + mirr.blue_wins
        r_w = orig.red_wins + mirr.red_wins
        d_w = orig.draws + mirr.draws

        def _avg_dict(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
            keys = set(a.keys()) | set(b.keys())
            return {k: 0.5 * (float(a.get(k, 0.0)) + float(b.get(k, 0.0))) for k in keys}

        merged_tel: list[SimUnitTelemetry] = []
        if len(orig.unit_telemetry) == len(mirr.unit_telemetry):
            for u1, u2 in zip(orig.unit_telemetry, mirr.unit_telemetry):
                def _am(x: Optional[float], y: Optional[float]) -> Optional[float]:
                    if x is None and y is None:
                        return None
                    return 0.5 * (float(x or 0.0) + float(y or 0.0))
                merged_tel.append(
                    SimUnitTelemetry(
                        unit_id=u1.unit_id,
                        team=u1.team,
                        champion_id=u1.champion_id,
                        star=u1.star,
                        row=u1.row,
                        col=u1.col,
                        cast_rate=0.5 * (u1.cast_rate + u2.cast_rate),
                        first_cast_mean_sec=_am(u1.first_cast_mean_sec, u2.first_cast_mean_sec),
                        first_cast_std_sec=_am(u1.first_cast_std_sec, u2.first_cast_std_sec),
                        casts_mean=_am(u1.casts_mean, u2.casts_mean),
                        phy_dmg_mean=_am(u1.phy_dmg_mean, u2.phy_dmg_mean),
                        mag_dmg_mean=_am(u1.mag_dmg_mean, u2.mag_dmg_mean),
                        true_dmg_mean=_am(u1.true_dmg_mean, u2.true_dmg_mean),
                        total_dmg_mean=_am(u1.total_dmg_mean, u2.total_dmg_mean),
                        damage_blocked_mean=_am(u1.damage_blocked_mean, u2.damage_blocked_mean),
                        damage_taken_mean=_am(u1.damage_taken_mean, u2.damage_taken_mean),
                        shielding_done_mean=_am(u1.shielding_done_mean, u2.shielding_done_mean),
                        healing_done_mean=_am(u1.healing_done_mean, u2.healing_done_mean),
                        survival_rate=_am(u1.survival_rate, u2.survival_rate),
                        kills_mean=_am(u1.kills_mean, u2.kills_mean),
                    )
                )
        else:
            merged_tel = list(orig.unit_telemetry)

        probes = dict(orig.extra_probes)
        probes.update(
            {
                "mirror_p_orig": round(float(orig.blue_win_rate), 5),
                "mirror_p_flipped": round(float(mirr.blue_win_rate), 5),
                "mirror_disagreement": round(abs(float(orig.blue_win_rate) - float(mirr.blue_win_rate)), 5),
            }
        )
        return CombatSimResult(
            combat_id=orig.combat_id,
            status="ok",
            num_runs=n_tot,
            blue_wins=b_w,
            red_wins=r_w,
            draws=d_w,
            blue_win_rate=b_w / max(1, n_tot),
            red_win_rate=r_w / max(1, n_tot),
            draw_rate=d_w / max(1, n_tot),
            duration=_avg_dict(orig.duration, mirr.duration),
            blue_survivors=_avg_dict(orig.blue_survivors, mirr.blue_survivors),
            red_survivors=_avg_dict(orig.red_survivors, mirr.red_survivors),
            blue_remaining_hp=_avg_dict(orig.blue_remaining_hp, mirr.blue_remaining_hp),
            red_remaining_hp=_avg_dict(orig.red_remaining_hp, mirr.red_remaining_hp),
            unit_telemetry=merged_tel,
            has_rich_telemetry=orig.has_rich_telemetry or mirr.has_rich_telemetry,
            extra_probes=probes,
        )

    def _run_batch_jsons(
        self,
        matchup_jsons: list[str],
        num_runs: int,
        base_seed: int,
        ovr_json: Optional[str],
        *,
        include_telemetry: bool = True,
    ) -> Optional[list[dict[str, Any]]]:
        if self._compiler is None:
            return None
        batch_fn = getattr(self._compiler, "simulate_matchups_batch", None)
        if batch_fn is None:
            return None
        try:
            out = batch_fn(
                matchup_jsons,
                num_runs=int(num_runs),
                base_seed=int(base_seed),
                config_overrides_json=ovr_json,
                include_telemetry=bool(include_telemetry),
                skip_errors=True,
            )
            if isinstance(out, list) and len(out) == len(matchup_jsons):
                return out
        except TypeError:
            try:
                out = batch_fn(matchup_jsons, int(num_runs), int(base_seed), ovr_json)
                if isinstance(out, list) and len(out) == len(matchup_jsons):
                    return out
            except Exception:
                return None
        except Exception:
            return None
        return None

    def simulate_records(
        self,
        records: Sequence[MacroCombatRecord],
        *,
        num_runs: int = 100,
        base_seed: int = 20260,
        config_overrides: Optional[dict[str, Any]] = None,
        allow_partial_items: bool = False,
        include_known_augments: bool = True,
        mirror_red_col: bool = False,
        latent_probe_sigma: float = 0.0,
        cache_tag: Optional[str] = None,
        use_cache: bool = True,
    ) -> tuple[dict[str, CombatSimResult], dict[str, Any]]:
        """Simulates all records cleanly using ONLY pre-combat views; returns `(results_by_id, coverage_stats)`."""
        t0 = time.perf_counter()
        ovr_json = (
            json.dumps(config_overrides, sort_keys=True, ensure_ascii=False)
            if config_overrides
            else None
        )

        cached: dict[str, CombatSimResult] = {}
        cache_path = (
            self._cache_file_path(
                cache_tag,
                num_runs,
                base_seed,
                config_overrides,
                allow_partial_items,
                mirror_red_col=mirror_red_col,
                latent_probe_sigma=latent_probe_sigma,
            )
            if (use_cache and cache_tag)
            else None
        )
        if cache_path is not None and cache_path.is_file():
            with cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        r = CombatSimResult.from_dict(json.loads(s))
                        cached[r.combat_id] = r
                    except Exception:
                        continue

        results: dict[str, CombatSimResult] = {}
        to_simulate: list[tuple[int, MacroCombatRecord, dict[str, Any], dict[str, Any], str]] = []

        unmapped_champ_counter: Counter[str] = Counter()
        unmapped_item_counter: Counter[str] = Counter()
        compile_err_counter: Counter[str] = Counter()
        full_champ_count = 0
        full_champ_item_count = 0

        for idx, rec in enumerate(records):
            precombat = rec.to_precombat_view()
            matchup, u_champs, u_items = build_matchup_file_from_precombat(
                precombat,
                self.dp,
                seed=base_seed + idx * 1009,
                allow_partial_items=allow_partial_items,
                include_known_augments=include_known_augments,
                alias_resolver=self.alias_resolver,
                emit_extra_traits=self.supports_extra_traits,
            )
            for c in u_champs:
                unmapped_champ_counter[c] += 1
            for it in u_items:
                unmapped_item_counter[it] += 1
            if not u_champs:
                full_champ_count += 1
                if not u_items:
                    full_champ_item_count += 1

            if rec.combat_id in cached:
                results[rec.combat_id] = cached[rec.combat_id]
                continue

            if matchup is None:
                status = "unmapped_champ" if u_champs else "unmapped_item"
                results[rec.combat_id] = CombatSimResult(
                    combat_id=rec.combat_id,
                    status=status,
                    unmapped_champions=u_champs,
                    unmapped_items=u_items,
                )
                continue

            to_simulate.append(
                (idx, rec, precombat, matchup, json.dumps(matchup, ensure_ascii=False))
            )

        newly_computed: list[CombatSimResult] = []

        def _parse_raw_entry(rec_id: str, raw_dist: Mapping[str, Any], precombat: Mapping[str, Any]) -> CombatSimResult:
            if (raw_dist.get("ok") is False) or raw_dist.get("error"):
                err_s = str(raw_dist.get("error") or "compile_or_sim_error")
                compile_err_counter[err_s[:120]] += 1
                return CombatSimResult(combat_id=rec_id, status="compile_error", error=err_s)
            return self._raw_dist_to_result(rec_id, raw_dist, precombat)

        # Fast-path batch execution using @rust-sim's cached SeasonCompiler.simulate_matchups_batch
        batch_handled = False
        if to_simulate and self._compiler is not None:
            matchup_jsons = [m_json for _, _, _, _, m_json in to_simulate]
            per_side_runs = max(1, num_runs // 2) if mirror_red_col else int(num_runs)
            batch_out = self._run_batch_jsons(
                matchup_jsons, per_side_runs, base_seed, ovr_json, include_telemetry=True
            )
            if batch_out is not None:
                mirr_out = None
                if mirror_red_col:
                    mirr_jsons = [
                        json.dumps(self._mirror_red_matchup(m_dict), ensure_ascii=False)
                        for _, _, _, m_dict, _ in to_simulate
                    ]
                    mirr_out = self._run_batch_jsons(
                        mirr_jsons, per_side_runs, base_seed + 55555, ovr_json, include_telemetry=True
                    )

                probe_out = None
                probe_mirr_out = None
                probe2_out = None
                probe2_mirr_out = None
                if latent_probe_sigma > 0.0:
                    base_sig = float((config_overrides or {}).get("latent_team_power_sigma", 0.0) or 0.0)
                    # Probe 1: zero-noise deterministic physics if primary already has sigma > 0, else latent_probe_sigma
                    sig1 = 0.0 if base_sig > 0.0 else float(latent_probe_sigma)
                    sig2 = float(min(0.50, max(0.32, latent_probe_sigma * 2.0)))
                    p_ovr = dict(config_overrides or {})
                    p_ovr["latent_team_power_sigma"] = sig1
                    p_ovr_json = json.dumps(p_ovr, sort_keys=True, ensure_ascii=False)
                    probe1_runs = 16 if sig1 == 0.0 else min(48, max(24, per_side_runs))
                    probe2_runs = min(48, max(32, per_side_runs))
                    probe_out = self._run_batch_jsons(
                        matchup_jsons, probe1_runs, base_seed + 99991, p_ovr_json, include_telemetry=False
                    )
                    if mirror_red_col:
                        probe_mirr_out = self._run_batch_jsons(
                            mirr_jsons, probe1_runs, base_seed + 155551, p_ovr_json, include_telemetry=False
                        )
                    p2_ovr = dict(config_overrides or {})
                    p2_ovr["latent_team_power_sigma"] = sig2
                    p2_ovr_json = json.dumps(p2_ovr, sort_keys=True, ensure_ascii=False)
                    probe2_out = self._run_batch_jsons(
                        matchup_jsons, probe2_runs, base_seed + 299993, p2_ovr_json, include_telemetry=False
                    )
                    if mirror_red_col:
                        probe2_mirr_out = self._run_batch_jsons(
                            mirr_jsons, probe2_runs, base_seed + 355553, p2_ovr_json, include_telemetry=False
                        )

                for i_item, (_, rec, precombat, _, _) in enumerate(to_simulate):
                    res = _parse_raw_entry(rec.combat_id, batch_out[i_item], precombat)
                    if mirr_out is not None:
                        res_m = _parse_raw_entry(rec.combat_id, mirr_out[i_item], precombat)
                        res = self._merge_mirrored_results(res, res_m)
                    if probe_out is not None and res.status == "ok":
                        po = probe_out[i_item]
                        if po.get("ok", True) and not po.get("error"):
                            p_noisy = float(po.get("blue_win_rate", 0.5))
                            s_diff = float((po.get("blue_survivors") or {}).get("mean", 0.0)) - float(
                                (po.get("red_survivors") or {}).get("mean", 0.0)
                            )
                            if probe_mirr_out is not None:
                                pm = probe_mirr_out[i_item]
                                if pm.get("ok", True) and not pm.get("error"):
                                    p_noisy = 0.5 * (p_noisy + float(pm.get("blue_win_rate", 0.5)))
                                    s_diff = 0.5 * (
                                        s_diff
                                        + float((pm.get("blue_survivors") or {}).get("mean", 0.0))
                                        - float((pm.get("red_survivors") or {}).get("mean", 0.0))
                                    )
                            res.extra_probes["noisy_p_blue"] = round(p_noisy, 5)
                            res.extra_probes["noisy_surv_diff"] = round(s_diff, 4)
                            res.extra_probes["latent_probe_sigma"] = round(float(latent_probe_sigma), 4)
                    if probe2_out is not None and res.status == "ok":
                        po2 = probe2_out[i_item]
                        if po2.get("ok", True) and not po2.get("error"):
                            p2_noisy = float(po2.get("blue_win_rate", 0.5))
                            s2_diff = float((po2.get("blue_survivors") or {}).get("mean", 0.0)) - float(
                                (po2.get("red_survivors") or {}).get("mean", 0.0)
                            )
                            if probe2_mirr_out is not None:
                                pm2 = probe2_mirr_out[i_item]
                                if pm2.get("ok", True) and not pm2.get("error"):
                                    p2_noisy = 0.5 * (p2_noisy + float(pm2.get("blue_win_rate", 0.5)))
                                    s2_diff = 0.5 * (
                                        s2_diff
                                        + float((pm2.get("blue_survivors") or {}).get("mean", 0.0))
                                        - float((pm2.get("red_survivors") or {}).get("mean", 0.0))
                                    )
                            res.extra_probes["noisy2_p_blue"] = round(p2_noisy, 5)
                            res.extra_probes["noisy2_surv_diff"] = round(s2_diff, 4)
                    results[rec.combat_id] = res
                    newly_computed.append(res)
                batch_handled = True

        if to_simulate and not batch_handled:
            for idx, rec, precombat, _, m_json in to_simulate:
                try:
                    compiled = self._compile_matchup(m_json)
                except Exception as exc:
                    err_s = str(exc)
                    compile_err_counter[err_s[:120]] += 1
                    res = CombatSimResult(
                        combat_id=rec.combat_id,
                        status="compile_error",
                        error=err_s,
                    )
                    results[rec.combat_id] = res
                    newly_computed.append(res)
                    continue
                try:
                    raw_dist = self._run_single_compiled(
                        compiled, num_runs, base_seed + idx * 1009, ovr_json
                    )
                    res = self._raw_dist_to_result(rec.combat_id, raw_dist, precombat)
                except Exception as exc:
                    err_s = str(exc)
                    compile_err_counter[err_s[:120]] += 1
                    res = CombatSimResult(
                        combat_id=rec.combat_id,
                        status="sim_error",
                        error=err_s,
                    )
                results[rec.combat_id] = res
                newly_computed.append(res)

        if cache_path is not None and newly_computed:
            with cache_path.open("a", encoding="utf-8") as fh:
                for res in newly_computed:
                    fh.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")

        elapsed = time.perf_counter() - t0
        ok_count = sum(1 for r in results.values() if r.status == "ok")
        rich_count = sum(1 for r in results.values() if r.status == "ok" and r.has_rich_telemetry)
        total = len(records)
        coverage_stats = {
            "total_records": total,
            "full_champ_covered": full_champ_count,
            "full_champ_coverage_pct": round(100.0 * full_champ_count / max(1, total), 2),
            "full_champ_item_covered": full_champ_item_count,
            "full_champ_item_coverage_pct": round(100.0 * full_champ_item_count / max(1, total), 2),
            "simulated_ok": ok_count,
            "simulated_ok_pct": round(100.0 * ok_count / max(1, total), 2),
            "rich_telemetry_count": rich_count,
            "cached_hits": len(cached),
            "newly_simulated": len(newly_computed),
            "using_cached_compiler": self.using_cached_compiler,
            "elapsed_sec": round(elapsed, 3),
            "top_unmapped_champions": unmapped_champ_counter.most_common(20),
            "top_unmapped_items": unmapped_item_counter.most_common(20),
            "top_compile_errors": compile_err_counter.most_common(10),
        }
        return results, coverage_stats

    @staticmethod
    def _raw_dist_to_result(
        combat_id: str,
        raw_dist: Mapping[str, Any],
        precombat: Mapping[str, Any],
    ) -> CombatSimResult:
        telemetry, has_rich = _extract_unit_telemetry_from_raw(raw_dist, precombat)
        total_runs = int(raw_dist.get("total_runs", 0) or 0)
        b_wins = int(raw_dist.get("blue_wins", 0) or 0)
        r_wins = int(raw_dist.get("red_wins", 0) or 0)
        draws = int(raw_dist.get("draws", 0) or 0)
        b_wr = float(raw_dist.get("blue_win_rate", b_wins / max(1, total_runs)))
        r_wr = float(raw_dist.get("red_win_rate", r_wins / max(1, total_runs)))
        d_wr = float(raw_dist.get("draw_rate", draws / max(1, total_runs)))
        return CombatSimResult(
            combat_id=combat_id,
            status="ok",
            num_runs=total_runs,
            blue_wins=b_wins,
            red_wins=r_wins,
            draws=draws,
            blue_win_rate=b_wr,
            red_win_rate=r_wr,
            draw_rate=d_wr,
            duration=dict(raw_dist.get("duration", {}) or {}),
            blue_survivors=dict(raw_dist.get("blue_survivors", {}) or {}),
            red_survivors=dict(raw_dist.get("red_survivors", {}) or {}),
            blue_remaining_hp=dict(raw_dist.get("blue_remaining_hp", {}) or {}),
            red_remaining_hp=dict(raw_dist.get("red_remaining_hp", {}) or {}),
            unit_telemetry=telemetry,
            has_rich_telemetry=has_rich,
        )


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Statistical Metrics Engine
# ---------------------------------------------------------------------------


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties (1-indexed)
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1.0]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def compute_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(xm * ym) / denom)


def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    return compute_pearson(_rankdata(x), _rankdata(y))


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    p_blue: np.ndarray,
    *,
    num_runs_arr: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Computes full binary prediction, calibration, G5 Winner CI, and Bayes ceiling metrics."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_blue, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return {"n": 0}

    # Tie-break p == 0.5 deterministically as 0.5 credit? Standard hard accuracy uses p >= 0.5
    preds = (p >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == y))
    # Also exact tie-fair accuracy where p == 0.5 gets 0.5 credit
    tie_mask = np.abs(p - 0.5) < 1e-12
    acc_tie_fair = float(
        np.mean(np.where(tie_mask, 0.5, (preds == y).astype(np.float64)))
    )

    auc = compute_roc_auc(y, p)
    brier = float(np.mean((p - y) ** 2))
    p_clip = np.clip(p, eps, 1.0 - eps)
    logloss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    # G5 Winner CI consistency (matching g5_calibrator.py):
    # - strict: p_obs >= 0.02 (independent of Monte Carlo sample count)
    # - wilson: p_obs >= 0.02 OR wilson_hi(k_obs, n_runs) >= 0.025 (informative when n_runs >= 200)
    p_obs = np.where(y == 1.0, p, 1.0 - p)
    g5_winner_ci_strict = float(np.mean(p_obs >= 0.02))
    if num_runs_arr is not None and int(np.min(num_runs_arr)) >= 200:
        ci_hits = 0
        for po, nr in zip(p_obs, num_runs_arr):
            n_r = int(nr)
            if po >= 0.02:
                ci_hits += 1
            elif n_r > 0:
                k_obs = int(round(float(po) * n_r))
                _, hi = wilson_score_interval(k_obs, n_r)
                if hi >= 0.025:
                    ci_hits += 1
        g5_winner_ci = ci_hits / n
    else:
        g5_winner_ci = g5_winner_ci_strict

    # Uniform reliability curve & ECE
    bins_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    rel_curve: list[dict[str, Any]] = []
    bayes_binned_num = 0.0
    for b in range(n_bins):
        lo, hi = float(bins_edges[b]), float(bins_edges[b + 1])
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mp = float(np.mean(p[mask]))
        my = float(np.mean(y[mask]))
        gap = abs(mp - my)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bayes_binned_num += cnt * max(my, 1.0 - my)
        rel_curve.append(
            {
                "bin_lo": round(lo, 3),
                "bin_hi": round(hi, 3),
                "count": cnt,
                "mean_pred": round(mp, 5),
                "empirical_rate": round(my, 5),
                "abs_gap": round(gap, 5),
            }
        )

    conf = np.maximum(p, 1.0 - p)
    bayes_from_p = float(np.mean(conf))
    bayes_from_bins = float(bayes_binned_num / n)

    # Stratified accuracy across confidence thresholds
    stratified: dict[str, dict[str, Any]] = {}
    for tau in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        m = conf >= tau
        cnt = int(np.sum(m))
        key = f"conf>={tau:.2f}"
        if cnt > 0:
            s_acc = float(np.mean(preds[m] == y[m]))
            s_brier = float(np.mean((p[m] - y[m]) ** 2))
            s_ll = float(
                -np.mean(y[m] * np.log(p_clip[m]) + (1.0 - y[m]) * np.log(1.0 - p_clip[m]))
            )
            s_auc = compute_roc_auc(y[m], p[m]) if cnt >= 2 else 0.5
            stratified[key] = {
                "count": cnt,
                "coverage": round(cnt / n, 5),
                "accuracy": round(s_acc, 5),
                "roc_auc": round(s_auc, 5),
                "brier": round(s_brier, 5),
                "log_loss": round(s_ll, 5),
            }
        else:
            stratified[key] = {
                "count": 0,
                "coverage": 0.0,
                "accuracy": None,
                "roc_auc": None,
                "brier": None,
                "log_loss": None,
            }

    return {
        "n": n,
        "positive_rate_blue": round(float(np.mean(y)), 5),
        "mean_pred_blue": round(float(np.mean(p)), 5),
        "accuracy": round(acc, 5),
        "accuracy_tie_fair": round(acc_tie_fair, 5),
        "roc_auc": round(auc, 5),
        "brier": round(brier, 5),
        "log_loss": round(logloss, 5),
        "ece_10": round(float(ece), 5),
        "mce_10": round(float(mce), 5),
        "g5_winner_ci": round(float(g5_winner_ci), 5),
        "g5_winner_ci_strict_p02": round(float(g5_winner_ci_strict), 5),
        "overconfidence": {
            "frac_extreme_0_or_1": round(float(np.mean((p <= 1e-6) | (p >= 1.0 - 1e-6))), 5),
            "frac_confident_wrong_80": round(float(np.mean((conf >= 0.80) & (preds != y))), 5),
            "frac_confident_wrong_90": round(float(np.mean((conf >= 0.90) & (preds != y))), 5),
            "mean_confidence": round(bayes_from_p, 5),
        },
        "bayes_ceiling_from_probs": round(bayes_from_p, 5),
        "bayes_ceiling_from_reliability_bins": round(bayes_from_bins, 5),
        "reliability_curve": rel_curve,
        "stratified_confidence": stratified,
    }


# ---------------------------------------------------------------------------
# Battle-Stats & Survivor / HP-Loss Telemetry Alignment
# ---------------------------------------------------------------------------


def compute_battle_stats_alignment(
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    dp: Optional[DatapackContext] = None,
    alias_resolver: Optional[DatapackAliasResolver] = None,
) -> dict[str, Any]:
    """Computes team-level & per-unit phy/mag/true/total/blocked/shield/heal alignment vs real battle_stats."""
    resolver = alias_resolver if alias_resolver is not None else (DatapackAliasResolver(dp) if dp is not None else None)
    metrics_keys = (
        "phy_dmg",
        "mag_dmg",
        "true_dmg",
        "total_dmg",
        "total_blocked",
        "shielded",
        "healed",
    )

    team_pairs: dict[str, list[tuple[float, float]]] = {k: [] for k in metrics_keys}
    unit_pairs: dict[str, list[tuple[float, float]]] = {k: [] for k in metrics_keys}
    champ_agg: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    hp_loss_sim_vals: list[float] = []
    hp_loss_obs_vals: list[float] = []
    surv_sim_agreed_losses: list[float] = []
    surv_implied_agreed_losses: list[float] = []
    combats_with_rich_bs = 0

    for rec in records:
        sr = sim_results.get(rec.combat_id)
        if sr is None or sr.status != "ok":
            continue
        gt = rec.ground_truth_only

        # Survivor / HP loss alignment
        if gt.blue_hp_loss is not None and gt.observed_winner == "Red":
            r_surv = float(sr.red_survivors.get("mean", 0.0))
            hp_loss_sim_vals.append(implied_player_damage(rec.stage, r_surv))
            hp_loss_obs_vals.append(float(gt.blue_hp_loss))
            if sr.blue_win_rate < 0.5:
                surv_sim_agreed_losses.append(r_surv)
                surv_implied_agreed_losses.append(
                    implied_survivors_from_hp_loss(rec.stage, float(gt.blue_hp_loss))
                )
        elif gt.red_hp_loss is not None and gt.observed_winner == "Blue":
            b_surv = float(sr.blue_survivors.get("mean", 0.0))
            hp_loss_sim_vals.append(implied_player_damage(rec.stage, b_surv))
            hp_loss_obs_vals.append(float(gt.red_hp_loss))

        if not sr.has_rich_telemetry or not gt.battle_stats_units:
            continue
        combats_with_rich_bs += 1

        # Group real battle_stats by (team_idx, canonical_champ_id)
        real_by_tc: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: {k: 0.0 for k in metrics_keys}
        )
        real_team_tot: dict[int, dict[str, float]] = {
            0: {k: 0.0 for k in metrics_keys},
            1: {k: 0.0 for k in metrics_keys},
        }
        for u in gt.battle_stats_units:
            cid = canonical_unit_key(u.raw_name, dp, resolver)
            d = real_by_tc[(u.team, cid)]
            vals = {
                "phy_dmg": u.phy_dmg,
                "mag_dmg": u.mag_dmg,
                "true_dmg": u.true_dmg,
                "total_dmg": u.total_dmg,
                "total_blocked": u.total_blocked,
                "shielded": u.shielded,
                "healed": u.healed,
            }
            for k, v in vals.items():
                d[k] += v
                real_team_tot[u.team][k] += v

        # Group sim unit telemetry by (team_idx, canonical_champ_id)
        sim_by_tc: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: {k: 0.0 for k in metrics_keys}
        )
        sim_team_tot: dict[int, dict[str, float]] = {
            0: {k: 0.0 for k in metrics_keys},
            1: {k: 0.0 for k in metrics_keys},
        }
        for su in sr.unit_telemetry:
            t_idx = 0 if su.team == "Blue" else 1
            cid = canonical_unit_key(su.champion_id, dp, resolver)
            d = sim_by_tc[(t_idx, cid)]
            vals = {
                "phy_dmg": su.phy_dmg_mean or 0.0,
                "mag_dmg": su.mag_dmg_mean or 0.0,
                "true_dmg": su.true_dmg_mean or 0.0,
                "total_dmg": su.total_dmg_mean or 0.0,
                "total_blocked": su.damage_blocked_mean or 0.0,
                "shielded": su.shielding_done_mean or 0.0,
                "healed": su.healing_done_mean or 0.0,
            }
            for k, v in vals.items():
                d[k] += v
                sim_team_tot[t_idx][k] += v

        for t_idx in (0, 1):
            for k in metrics_keys:
                team_pairs[k].append((sim_team_tot[t_idx][k], real_team_tot[t_idx][k]))

        common_keys = set(real_by_tc.keys()) & set(sim_by_tc.keys())
        for t_idx, cid in common_keys:
            r_d = real_by_tc[(t_idx, cid)]
            s_d = sim_by_tc[(t_idx, cid)]
            for k in metrics_keys:
                unit_pairs[k].append((s_d[k], r_d[k]))
                champ_agg[cid][f"sim_{k}"].append(s_d[k])
                champ_agg[cid][f"real_{k}"].append(r_d[k])

    def _summarize_pairs(pairs: list[tuple[float, float]], min_real_for_ratio: float = 50.0) -> dict[str, Any]:
        if not pairs:
            return {"n": 0}
        arr = np.asarray(pairs, dtype=np.float64)
        sim_v = arr[:, 0]
        real_v = arr[:, 1]
        r_pearson = compute_pearson(sim_v, real_v)
        r_spearman = compute_spearman(sim_v, real_v)
        sum_real = float(np.sum(real_v))
        sum_sim = float(np.sum(sim_v))
        total_ratio = (sum_sim / sum_real) if sum_real > 1e-6 else None
        pos_mask = real_v >= min_real_for_ratio
        if np.any(pos_mask):
            ratios = sim_v[pos_mask] / real_v[pos_mask]
            med_ratio = float(np.median(ratios))
            p25_ratio = float(np.percentile(ratios, 25))
            p75_ratio = float(np.percentile(ratios, 75))
        else:
            med_ratio = p25_ratio = p75_ratio = None
        mae = float(np.mean(np.abs(sim_v - real_v)))
        return {
            "n": int(len(pairs)),
            "pearson_r": round(r_pearson, 4),
            "spearman_rho": round(r_spearman, 4),
            "total_sim_over_real": round(total_ratio, 4) if total_ratio is not None else None,
            "median_sim_over_real": round(med_ratio, 4) if med_ratio is not None else None,
            "iqr_sim_over_real": (
                [round(p25_ratio, 4), round(p75_ratio, 4)]
                if p25_ratio is not None and p75_ratio is not None
                else None
            ),
            "mae": round(mae, 2),
            "mean_sim": round(float(np.mean(sim_v)), 2),
            "mean_real": round(float(np.mean(real_v)), 2),
        }

    per_champion_telemetry: dict[str, dict[str, Any]] = {}
    for cid, cols in sorted(champ_agg.items()):
        n_c = len(cols["real_total_dmg"])
        if n_c < 3:
            continue
        r_tot = float(np.sum(cols["real_total_dmg"]))
        s_tot = float(np.sum(cols["sim_total_dmg"]))
        r_phy = float(np.sum(cols["real_phy_dmg"]))
        s_phy = float(np.sum(cols["sim_phy_dmg"]))
        r_mag = float(np.sum(cols["real_mag_dmg"]))
        s_mag = float(np.sum(cols["sim_mag_dmg"]))
        r_tru = float(np.sum(cols["real_true_dmg"]))
        s_tru = float(np.sum(cols["sim_true_dmg"]))
        r_sh = float(np.sum(cols["real_shielded"]))
        s_sh = float(np.sum(cols["sim_shielded"]))
        r_hl = float(np.sum(cols["real_healed"]))
        s_hl = float(np.sum(cols["sim_healed"]))
        r_bl = float(np.sum(cols["real_total_blocked"]))
        s_bl = float(np.sum(cols["sim_total_blocked"]))

        per_champion_telemetry[cid] = {
            "n": n_c,
            "total_dmg_ratio": round(s_tot / max(1.0, r_tot), 3),
            "mean_sim_dmg": round(s_tot / n_c, 1),
            "mean_real_dmg": round(r_tot / n_c, 1),
            "sim_phy_share": round(s_phy / max(1.0, s_tot), 3),
            "real_phy_share": round(r_phy / max(1.0, r_tot), 3),
            "sim_mag_share": round(s_mag / max(1.0, s_tot), 3),
            "real_mag_share": round(r_mag / max(1.0, r_tot), 3),
            "sim_true_share": round(s_tru / max(1.0, s_tot), 3),
            "real_true_share": round(r_tru / max(1.0, r_tot), 3),
            "mean_sim_shield": round(s_sh / n_c, 1),
            "mean_real_shield": round(r_sh / n_c, 1),
            "mean_sim_heal": round(s_hl / n_c, 1),
            "mean_real_heal": round(r_hl / n_c, 1),
            "blocked_ratio": round(s_bl / max(1.0, r_bl), 3) if r_bl > 50.0 else None,
        }

    hp_summary: dict[str, Any] = {"n": len(hp_loss_obs_vals)}
    if hp_loss_obs_vals:
        s_arr = np.asarray(hp_loss_sim_vals, dtype=np.float64)
        o_arr = np.asarray(hp_loss_obs_vals, dtype=np.float64)
        hp_summary.update(
            {
                "pearson_r": round(compute_pearson(s_arr, o_arr), 4),
                "spearman_rho": round(compute_spearman(s_arr, o_arr), 4),
                "mae": round(float(np.mean(np.abs(s_arr - o_arr))), 3),
                "mean_sim_implied_hp_loss": round(float(np.mean(s_arr)), 3),
                "mean_obs_hp_loss": round(float(np.mean(o_arr)), 3),
                "agreed_loss_n": len(surv_sim_agreed_losses),
                "agreed_loss_sim_survivors_mean": (
                    round(float(np.mean(surv_sim_agreed_losses)), 3)
                    if surv_sim_agreed_losses
                    else None
                ),
                "agreed_loss_obs_implied_survivors_mean": (
                    round(float(np.mean(surv_implied_agreed_losses)), 3)
                    if surv_implied_agreed_losses
                    else None
                ),
            }
        )

    return {
        "combats_with_rich_battle_stats": combats_with_rich_bs,
        "hp_loss_and_survivor_alignment": hp_summary,
        "team_level": {k: _summarize_pairs(team_pairs[k], 100.0) for k in metrics_keys},
        "unit_level": {k: _summarize_pairs(unit_pairs[k], 50.0) for k in metrics_keys},
        "per_champion_telemetry": per_champion_telemetry,
    }


# ---------------------------------------------------------------------------
# Trait Breakpoint Helper (from Datapack + Pre-Combat Board Only)
# ---------------------------------------------------------------------------


def compute_active_traits_from_units(
    units: Sequence[UnitPlacementInput],
    dp: DatapackContext,
    collab_pieces: Sequence[str] = (),
    alias_resolver: Optional[DatapackAliasResolver] = None,
) -> dict[str, int]:
    """Counts unique champions per trait + emblem bonuses strictly from pre-combat units & datapack."""
    resolver = alias_resolver if alias_resolver is not None else DatapackAliasResolver(dp)
    unique_champs: set[str] = set()
    trait_counts: Counter[str] = Counter()

    for u in units:
        cid = resolver.resolve_champion(u.champion_id, u.raw_name)
        if cid and cid in dp.champions_by_id:
            if cid not in unique_champs:
                unique_champs.add(cid)
                for t in dp.champions_by_id[cid].get("traits", []) or []:
                    trait_counts[str(t)] += 1
                for et in u.extra_traits:
                    rt = resolver.resolve_trait(et)
                    if rt:
                        trait_counts[rt] += 1
        # Check emblems on unit items
        for it in (u.mapped_items or u.raw_items):
            mit = resolver.resolve_item(it)
            if mit and mit in dp.items_by_id:
                idef = dp.items_by_id[mit]
                gt = idef.get("grants_trait") or idef.get("trait")
                if gt:
                    trait_counts[str(gt)] += 1
                elif "emblem" in mit.lower():
                    base = re.sub(r"^(TFT\d*_Item_|DA_)", "", mit)
                    base = re.sub(r"_?Emblem(Item)?$", "", base)
                    if base:
                        trait_counts[base] += 1

    # Optional Collab match bonus if applicable
    if collab_pieces:
        collab_set = {canonical_unit_key(c, dp, resolver) for c in collab_pieces}
        collab_tid = "DA_Collab19" if "DA_Collab19" in dp.trait_ids else "Collab_Active"
        if unique_champs & collab_set and trait_counts.get(collab_tid, 0) == 0:
            trait_counts[collab_tid] += len(unique_champs & collab_set)

    return dict(trait_counts)


# ---------------------------------------------------------------------------
# Full Evaluation Report Builder
# ---------------------------------------------------------------------------


def evaluate_predictions(
    records: Sequence[MacroCombatRecord],
    preds_by_id: Mapping[str, float],
    *,
    sim_results: Optional[Mapping[str, CombatSimResult]] = None,
    dp: Optional[DatapackContext] = None,
    model_name: str = "pure_rust_sim",
    is_monte_carlo_counts: Optional[bool] = None,
) -> dict[str, Any]:
    """Computes full Macro-G5 evaluation across all stages, clean slices, MetaTFT ref, & telemetry."""
    use_mc_wilson = (
        bool(is_monte_carlo_counts)
        if is_monte_carlo_counts is not None
        else model_name.startswith("pure_rust_sim")
    )
    y_list: list[float] = []
    p_list: list[float] = []
    nruns_list: list[int] = []
    eval_recs: list[MacroCombatRecord] = []

    meta_y: list[float] = []
    meta_p: list[float] = []
    our_p_on_meta: list[float] = []
    our_nruns_on_meta: list[int] = []

    by_stage: dict[str, tuple[list[float], list[float], list[int]]] = defaultdict(
        lambda: ([], [], [])
    )
    by_slice: dict[str, tuple[list[float], list[float], list[int]]] = defaultdict(
        lambda: ([], [], [])
    )

    for rec in records:
        gt = rec.ground_truth_only
        if gt.y_blue is None:
            continue
        if rec.combat_id not in preds_by_id:
            continue
        p = float(preds_by_id[rec.combat_id])
        y = float(gt.y_blue)
        sr = sim_results.get(rec.combat_id) if sim_results else None
        nr = int(sr.num_runs) if (use_mc_wilson and sr is not None and sr.num_runs > 0) else 0

        y_list.append(y)
        p_list.append(p)
        nruns_list.append(nr)
        eval_recs.append(rec)

        sb = stage_bucket_label(rec.stage)
        by_stage[sb][0].append(y)
        by_stage[sb][1].append(p)
        by_stage[sb][2].append(nr)

        # Meaningful slices
        if rec.stage <= 2 and rec.total_items <= 4:
            by_slice["stage2_clean_low_item"][0].append(y)
            by_slice["stage2_clean_low_item"][1].append(p)
            by_slice["stage2_clean_low_item"][2].append(nr)
        if rec.stage in (2, 3):
            by_slice["stage2_3_combined"][0].append(y)
            by_slice["stage2_3_combined"][1].append(p)
            by_slice["stage2_3_combined"][2].append(nr)
        if rec.stage >= 4:
            by_slice["stage4_plus"][0].append(y)
            by_slice["stage4_plus"][1].append(p)
            by_slice["stage4_plus"][2].append(nr)
        if rec.has_known_augment:
            by_slice["known_augment_subset"][0].append(y)
            by_slice["known_augment_subset"][1].append(p)
            by_slice["known_augment_subset"][2].append(nr)

        if gt.reference_baseline_p_blue is not None:
            meta_y.append(y)
            meta_p.append(float(gt.reference_baseline_p_blue))
            our_p_on_meta.append(p)
            our_nruns_on_meta.append(nr)

    use_nruns = np.asarray(nruns_list, dtype=np.int32) if any(nruns_list) else None
    overall = compute_binary_classification_metrics(
        np.asarray(y_list), np.asarray(p_list), num_runs_arr=use_nruns
    )

    stage_breakdown: dict[str, Any] = {}
    for sb in ("Stage_2", "Stage_3", "Stage_4", "Stage_5+"):
        ys, ps, nrs = by_stage.get(sb, ([], [], []))
        if ys:
            stage_breakdown[sb] = compute_binary_classification_metrics(
                np.asarray(ys),
                np.asarray(ps),
                num_runs_arr=np.asarray(nrs, dtype=np.int32) if any(nrs) else None,
            )

    slice_breakdown: dict[str, Any] = {}
    for sk, (ys, ps, nrs) in sorted(by_slice.items()):
        if ys:
            slice_breakdown[sk] = compute_binary_classification_metrics(
                np.asarray(ys),
                np.asarray(ps),
                num_runs_arr=np.asarray(nrs, dtype=np.int32) if any(nrs) else None,
            )

    metatft_comparison: dict[str, Any] = {"matched_rows": len(meta_y)}
    if meta_y:
        my_arr = np.asarray(meta_y)
        mp_arr = np.asarray(meta_p)
        op_arr = np.asarray(our_p_on_meta)
        onr_arr = np.asarray(our_nruns_on_meta, dtype=np.int32) if any(our_nruns_on_meta) else None
        our_on_meta = compute_binary_classification_metrics(my_arr, op_arr, num_runs_arr=onr_arr)
        meta_metrics = compute_binary_classification_metrics(my_arr, mp_arr, num_runs_arr=None)
        metatft_comparison.update(
            {
                "our_model_on_metatft_rows": {
                    "n": our_on_meta["n"],
                    "accuracy": our_on_meta["accuracy"],
                    "roc_auc": our_on_meta["roc_auc"],
                    "brier": our_on_meta["brier"],
                    "log_loss": our_on_meta["log_loss"],
                    "ece_10": our_on_meta["ece_10"],
                    "g5_winner_ci": our_on_meta["g5_winner_ci"],
                    "g5_winner_ci_strict_p02": our_on_meta["g5_winner_ci_strict_p02"],
                    "stratified_confidence": our_on_meta["stratified_confidence"],
                },
                "metatft_reference_baseline": {
                    "n": meta_metrics["n"],
                    "accuracy": meta_metrics["accuracy"],
                    "roc_auc": meta_metrics["roc_auc"],
                    "brier": meta_metrics["brier"],
                    "log_loss": meta_metrics["log_loss"],
                    "ece_10": meta_metrics["ece_10"],
                    "g5_winner_ci": meta_metrics["g5_winner_ci"],
                    "g5_winner_ci_strict_p02": meta_metrics["g5_winner_ci_strict_p02"],
                    "bayes_ceiling_from_probs": meta_metrics["bayes_ceiling_from_probs"],
                    "bayes_ceiling_from_reliability_bins": meta_metrics[
                        "bayes_ceiling_from_reliability_bins"
                    ],
                    "stratified_confidence": meta_metrics["stratified_confidence"],
                },
                "delta_ours_minus_metatft": {
                    "accuracy": round(our_on_meta["accuracy"] - meta_metrics["accuracy"], 5),
                    "roc_auc": round(our_on_meta["roc_auc"] - meta_metrics["roc_auc"], 5),
                    "brier": round(our_on_meta["brier"] - meta_metrics["brier"], 5),
                    "log_loss": round(our_on_meta["log_loss"] - meta_metrics["log_loss"], 5),
                },
            }
        )

    telemetry_alignment: Optional[dict[str, Any]] = None
    if sim_results is not None:
        telemetry_alignment = compute_battle_stats_alignment(eval_recs, sim_results, dp=dp)

    return {
        "model_name": model_name,
        "timestamp_utc": utc_now_iso(),
        "overall": overall,
        "by_stage": stage_breakdown,
        "by_slice": slice_breakdown,
        "metatft_comparison": metatft_comparison,
        "battle_stats_alignment": telemetry_alignment,
    }


# ---------------------------------------------------------------------------
# Automated Residual Attribution Engine (Ridge Regression + Telemetry Join)
# ---------------------------------------------------------------------------


def run_residual_attribution(
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    dp: DatapackContext,
    *,
    ridge_lambda: float = 25.0,
    min_entity_count: int = 15,
    top_k_tickets: int = 20,
    battle_stats_alignment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Fits Ridge regression of `(y_blue - p_sim_blue)` over asymmetric board entities & traits.

    Positive coefficient `w > 0`: real Blue wins MORE often than simulator predicts when Blue has
    this entity (i.e. simulator UNDER-RATES this champion/item/trait).
    Negative coefficient `w < 0`: simulator OVER-RATES this champion/item/trait.
    """
    valid_pairs: list[tuple[MacroCombatRecord, CombatSimResult]] = []
    for rec in records:
        gt = rec.ground_truth_only
        sr = sim_results.get(rec.combat_id)
        if gt.y_blue is None or sr is None or sr.status != "ok":
            continue
        valid_pairs.append((rec, sr))

    n = len(valid_pairs)
    if n < 20:
        return {"n": n, "top_tickets": [], "systemic_physics_diagnostics": {}}

    # First pass: collect asymmetric feature dictionaries per combat
    raw_feat_rows: list[dict[str, float]] = []
    residuals = np.zeros(n, dtype=np.float64)
    entity_occ: Counter[str] = Counter()
    entity_signed_res: defaultdict[str, list[float]] = defaultdict(list)

    resolver = DatapackAliasResolver(dp)
    for idx, (rec, sr) in enumerate(valid_pairs):
        y = float(rec.ground_truth_only.y_blue)  # type: ignore[arg-type]
        r = y - float(sr.blue_win_rate)
        residuals[idx] = r

        feats: defaultdict[str, float] = defaultdict(float)

        def _accum_side(units: Sequence[UnitPlacementInput], sign: float) -> tuple[int, int, float, float]:
            u_cnt = len(units)
            it_cnt = 0
            star_sum = 0.0
            front_cnt = 0.0
            for u in units:
                cid = resolver.resolve_champion(u.champion_id, u.raw_name) or u.raw_name
                feats[f"champ:{cid}"] += sign
                feats[f"champ_star:{cid}@{u.star}"] += sign
                star_sum += float(u.star)
                if u.row <= 1:
                    front_cnt += 1.0
                for it in (u.mapped_items or u.raw_items):
                    mit = resolver.resolve_item(it) or it
                    feats[f"item:{mit}"] += sign
                    it_cnt += 1
            traits = compute_active_traits_from_units(units, dp, rec.collab_pieces, alias_resolver=resolver)
            for t_name, t_cnt in traits.items():
                if t_cnt >= 2:
                    feats[f"trait:{t_name}"] += sign * min(1.0, t_cnt / 4.0)
                    feats[f"trait_tier:{t_name}>={2 if t_cnt < 4 else 4}"] += sign
            return u_cnt, it_cnt, star_sum, front_cnt / max(1, u_cnt)

        b_u, b_it, b_st, b_fr = _accum_side(rec.blue_units, +1.0)
        r_u, r_it, r_st, r_fr = _accum_side(rec.red_units, -1.0)

        feats["struct:unit_count_diff"] = float(b_u - r_u)
        feats["struct:item_count_diff"] = float(b_it - r_it)
        feats["struct:star_sum_diff"] = float(b_st - r_st)
        feats["struct:frontline_ratio_diff"] = float(b_fr - r_fr)
        feats[f"stage:bias_stage_{min(5, max(2, rec.stage))}"] = 1.0

        row_dict = {k: v for k, v in feats.items() if abs(v) > 1e-9}
        raw_feat_rows.append(row_dict)
        for k, v in row_dict.items():
            entity_occ[k] += 1
            if not k.startswith("stage:"):
                entity_signed_res[k].append(r * (1.0 if v > 0 else -1.0))

    # Keep features meeting min_entity_count (always keep struct: and stage:)
    feature_names = sorted(
        k
        for k, cnt in entity_occ.items()
        if cnt >= min_entity_count or k.startswith("struct:") or k.startswith("stage:")
    )
    p = len(feature_names)
    if p == 0:
        return {"n": n, "top_tickets": [], "systemic_physics_diagnostics": {}}

    feat_to_idx = {k: i for i, k in enumerate(feature_names)}
    X = np.zeros((n, p), dtype=np.float64)
    for row_i, row_dict in enumerate(raw_feat_rows):
        for k, v in row_dict.items():
            j = feat_to_idx.get(k)
            if j is not None:
                X[row_i, j] = v

    # Closed-form Ridge regression: w = (X^T X + lambda I)^-1 X^T r
    XtX = X.T @ X
    A = XtX + float(ridge_lambda) * np.eye(p, dtype=np.float64)
    Xtr = X.T @ residuals
    try:
        A_inv = np.linalg.inv(A)
        w = A_inv @ Xtr
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(A)
        w = A_inv @ Xtr

    pred_r = X @ w
    err = residuals - pred_r
    df_eff = max(1.0, float(n) - float(np.trace(A_inv @ XtX)))
    sigma2 = float(np.sum(err * err)) / df_eff
    # Exact ridge variance-covariance diagonal: sigma^2 * diag(A^-1 (X^T X) A^-1)
    cov_diag = sigma2 * np.sum((A_inv @ XtX) * A_inv, axis=1)
    se = np.sqrt(np.maximum(cov_diag, 1e-12))
    t_stats = w / se

    # Telemetry join from battle_stats_alignment
    if battle_stats_alignment is None:
        battle_stats_alignment = compute_battle_stats_alignment(
            [rec for rec, _ in valid_pairs], sim_results, dp=dp
        )
    per_champ_tel = battle_stats_alignment.get("per_champion_telemetry", {}) or {}

    all_attributions: list[dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        etype, eid = fname.split(":", 1)
        if etype == "stage":
            continue
        cnt = int(entity_occ[fname])
        coef = float(w[j])
        t_val = float(t_stats[j])
        marg_vals = entity_signed_res.get(fname, [])
        marg_bias = float(np.mean(marg_vals)) if marg_vals else 0.0

        tel_info: Optional[dict[str, Any]] = None
        tel_severity = 0.0
        diagnosis_parts: list[str] = []

        if etype == "champ" and eid in per_champ_tel:
            tel_info = per_champ_tel[eid]
            dmg_r = tel_info.get("total_dmg_ratio", 1.0)
            if dmg_r < 0.72:
                tel_severity += 2.5 * (0.72 - dmg_r)
                diagnosis_parts.append(f"UNDER-DAMAGING in sim ({dmg_r:.2f}x real)")
            elif dmg_r > 1.35:
                tel_severity += 2.0 * min(1.5, dmg_r - 1.35)
                diagnosis_parts.append(f"OVER-DAMAGING in sim ({dmg_r:.2f}x real)")

            phy_err = abs(tel_info["sim_phy_share"] - tel_info["real_phy_share"])
            mag_err = abs(tel_info["sim_mag_share"] - tel_info["real_mag_share"])
            tru_err = abs(tel_info["sim_true_share"] - tel_info["real_true_share"])
            max_share_err = max(phy_err, mag_err, tru_err)
            if max_share_err >= 0.25:
                tel_severity += 3.0 * max_share_err
                diagnosis_parts.append(
                    f"DMG-TYPE MISMATCH (sim P/M/T={tel_info['sim_phy_share']:.2f}/{tel_info['sim_mag_share']:.2f}/{tel_info['sim_true_share']:.2f} "
                    f"vs real {tel_info['real_phy_share']:.2f}/{tel_info['real_mag_share']:.2f}/{tel_info['real_true_share']:.2f})"
                )

            if tel_info["mean_real_shield"] >= 150.0 and tel_info["mean_sim_shield"] < 0.25 * tel_info["mean_real_shield"]:
                tel_severity += 2.0
                diagnosis_parts.append(
                    f"MISSING SHIELD (sim={tel_info['mean_sim_shield']:.0f} vs real={tel_info['mean_real_shield']:.0f})"
                )
            elif tel_info["mean_sim_shield"] >= 200.0 and tel_info["mean_real_shield"] < 0.20 * tel_info["mean_sim_shield"]:
                tel_severity += 1.5
                diagnosis_parts.append(
                    f"SPURIOUS/EXCESS SHIELD (sim={tel_info['mean_sim_shield']:.0f} vs real={tel_info['mean_real_shield']:.0f})"
                )

            if tel_info["mean_real_heal"] >= 150.0 and tel_info["mean_sim_heal"] < 0.25 * tel_info["mean_real_heal"]:
                tel_severity += 2.0
                diagnosis_parts.append(
                    f"MISSING HEAL (sim={tel_info['mean_sim_heal']:.0f} vs real={tel_info['mean_real_heal']:.0f})"
                )
            elif tel_info["mean_sim_heal"] >= 200.0 and tel_info["mean_real_heal"] < 0.20 * tel_info["mean_sim_heal"]:
                tel_severity += 1.5
                diagnosis_parts.append(
                    f"SPURIOUS/EXCESS HEAL (sim={tel_info['mean_sim_heal']:.0f} vs real={tel_info['mean_real_heal']:.0f})"
                )

        direction = "SIM UNDER-RATES (real stronger)" if coef > 0 else "SIM OVER-RATES (sim stronger)"
        diagnosis_parts.insert(
            0, f"{direction}: ridge_w={coef:+.4f} (t={t_val:+.2f}, marginal={marg_bias:+.4f}, n={cnt})"
        )

        assignee = "@rust-sim" if etype == "struct" else "@pack-sync"
        impact_score = abs(t_val) * math.log1p(cnt) / 5.0 + tel_severity

        all_attributions.append(
            {
                "entity_type": etype,
                "entity_id": eid,
                "assignee": assignee,
                "n_diff_combats": cnt,
                "ridge_coef": round(coef, 5),
                "se": round(float(se[j]), 5),
                "t_stat": round(t_val, 3),
                "marginal_residual_bias": round(marg_bias, 5),
                "impact_score": round(impact_score, 4),
                "telemetry": tel_info,
                "diagnosis": " | ".join(diagnosis_parts),
            }
        )

    # Deduplicate champ vs champ_star in top tickets so top-20 covers diverse distinct bugs
    all_attributions.sort(key=lambda x: x["impact_score"], reverse=True)
    top_tickets: list[dict[str, Any]] = []
    seen_roots: set[str] = set()
    for item in all_attributions:
        if item["entity_type"] == "struct":
            root = item["entity_id"]
        elif item["entity_type"] == "champ_star":
            root = "champ:" + item["entity_id"].split("@")[0]
        elif item["entity_type"] == "trait_tier":
            root = "trait:" + item["entity_id"].split(">=")[0]
        else:
            root = f"{item['entity_type']}:{item['entity_id']}"
        if root in seen_roots:
            continue
        seen_roots.add(root)
        ticket = dict(item)
        ticket["rank"] = len(top_tickets) + 1
        top_tickets.append(ticket)
        if len(top_tickets) >= top_k_tickets:
            break

    # Systemic physics diagnostics for @rust-sim
    team_bs = battle_stats_alignment.get("team_level", {})
    hp_al = battle_stats_alignment.get("hp_loss_and_survivor_alignment", {})
    struct_terms = [a for a in all_attributions if a["entity_type"] == "struct"]

    systemic_notes: list[str] = []
    if hp_al.get("agreed_loss_sim_survivors_mean") and hp_al.get("agreed_loss_obs_implied_survivors_mean"):
        s_sv = hp_al["agreed_loss_sim_survivors_mean"]
        o_sv = hp_al["agreed_loss_obs_implied_survivors_mean"]
        if abs(s_sv - o_sv) >= 0.35:
            systemic_notes.append(
                f"Snowballing survivor drift on agreed defeats: sim={s_sv:.2f} vs real-implied={o_sv:.2f}"
            )
    for k, label in (
        ("total_dmg", "Team total damage"),
        ("total_blocked", "Team mitigated/blocked damage"),
        ("shielded", "Team shielding"),
        ("healed", "Team healing"),
    ):
        ratio = (team_bs.get(k) or {}).get("total_sim_over_real")
        if ratio is not None and (ratio < 0.80 or ratio > 1.25):
            systemic_notes.append(
                f"{label} sim/real={ratio:.3f} (r={(team_bs.get(k) or {}).get('pearson_r')})"
            )

    return {
        "n_combats": n,
        "ridge_lambda": ridge_lambda,
        "residual_r2_explained": round(
            1.0 - float(np.sum(err * err)) / max(1e-9, float(np.sum((residuals - np.mean(residuals)) ** 2))),
            5,
        ),
        "top_tickets": top_tickets,
        "structural_effects": struct_terms,
        "systemic_physics_diagnostics": {
            "notes_for_rust_sim": systemic_notes,
            "team_level_battle_stats": team_bs,
            "hp_loss_and_survivor_alignment": hp_al,
        },
        "top_champion_telemetry_drifts": sorted(
            [
                {
                    "champion_id": cid,
                    **t,
                    "max_dmg_share_err": round(
                        max(
                            abs(t["sim_phy_share"] - t["real_phy_share"]),
                            abs(t["sim_mag_share"] - t["real_mag_share"]),
                            abs(t["sim_true_share"] - t["real_true_share"]),
                        ),
                        3,
                    ),
                }
                for cid, t in per_champ_tel.items()
                if t.get("n", 0) >= 10
            ],
            key=lambda x: (
                x["max_dmg_share_err"] * 2.0
                + abs(math.log(max(0.1, x["total_dmg_ratio"])))
            ),
            reverse=True,
        )[:25],
    }


# ---------------------------------------------------------------------------
# Automated High-Confidence Error Inspector
# ---------------------------------------------------------------------------


def inspect_high_confidence_errors(
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    dp: DatapackContext,
    *,
    min_sim_error: float = 0.75,
    max_metatft_error: float = 0.35,
    top_n: int = 25,
) -> list[dict[str, Any]]:
    """Finds combats where our simulator is confident & wrong while MetaTFT reference is right."""
    candidates: list[tuple[float, MacroCombatRecord, CombatSimResult, bool]] = []
    for rec in records:
        gt = rec.ground_truth_only
        sr = sim_results.get(rec.combat_id)
        if gt.y_blue is None or sr is None or sr.status != "ok":
            continue
        y = float(gt.y_blue)
        p_sim = float(sr.blue_win_rate)
        sim_err = abs(y - p_sim)
        if sim_err < min_sim_error:
            continue

        p_meta = gt.reference_baseline_p_blue
        if p_meta is not None:
            meta_err = abs(y - p_meta)
            if meta_err <= max_metatft_error:
                score = sim_err * (1.0 - meta_err) * 2.0
                candidates.append((score, rec, sr, True))
        else:
            # Keep as secondary fallback if not enough MetaTFT-contrasted cases
            candidates.append((sim_err * 0.5, rec, sr, False))

    candidates.sort(key=lambda x: x[0], reverse=True)
    repros: list[dict[str, Any]] = []
    for score, rec, sr, meta_agreed in candidates[:top_n]:
        gt = rec.ground_truth_only

        def _fmt_units(units: Sequence[UnitPlacementInput]) -> list[str]:
            out = []
            for u in units:
                cid = dp.map_champion_id(u.champion_id, u.raw_name) or u.raw_name
                its = [dp.map_item_id(it) or it for it in (u.mapped_items or u.raw_items)]
                short_c = cid.replace("TFT19_", "")
                short_i = [x.replace("TFT_Item_", "").replace("TFT19_Item_", "") for x in its]
                it_s = f"[{','.join(short_i)}]" if short_i else ""
                out.append(f"{short_c}*{u.star}@({u.row},{u.col}){it_s}")
            return out

        # Unit-by-unit battle_stats vs sim telemetry breakdown
        bs_by_tc: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: {"dmg": 0.0, "phy": 0.0, "mag": 0.0, "tru": 0.0, "shd": 0.0, "hl": 0.0, "blk": 0.0}
        )
        for u in gt.battle_stats_units:
            d = bs_by_tc[(u.team, canonical_unit_key(u.raw_name, dp))]
            d["dmg"] += u.total_dmg
            d["phy"] += u.phy_dmg
            d["mag"] += u.mag_dmg
            d["tru"] += u.true_dmg
            d["shd"] += u.shielded
            d["hl"] += u.healed
            d["blk"] += u.total_blocked

        sim_by_tc: dict[tuple[int, str], dict[str, float]] = defaultdict(
            lambda: {"dmg": 0.0, "phy": 0.0, "mag": 0.0, "tru": 0.0, "shd": 0.0, "hl": 0.0, "blk": 0.0}
        )
        for su in sr.unit_telemetry:
            t_idx = 0 if su.team == "Blue" else 1
            d = sim_by_tc[(t_idx, canonical_unit_key(su.champion_id, dp))]
            d["dmg"] += su.total_dmg_mean or 0.0
            d["phy"] += su.phy_dmg_mean or 0.0
            d["mag"] += su.mag_dmg_mean or 0.0
            d["tru"] += su.true_dmg_mean or 0.0
            d["shd"] += su.shielding_done_mean or 0.0
            d["hl"] += su.healing_done_mean or 0.0
            d["blk"] += su.damage_blocked_mean or 0.0

        unit_diffs: list[dict[str, Any]] = []
        for t_idx, cid in sorted(set(bs_by_tc.keys()) | set(sim_by_tc.keys())):
            rd = bs_by_tc[(t_idx, cid)]
            sd = sim_by_tc[(t_idx, cid)]
            unit_diffs.append(
                {
                    "team": "Blue" if t_idx == 0 else "Red",
                    "champion_id": cid,
                    "real_dmg": round(rd["dmg"], 1),
                    "sim_dmg": round(sd["dmg"], 1) if sr.has_rich_telemetry else None,
                    "real_shield": round(rd["shd"], 1),
                    "sim_shield": round(sd["shd"], 1) if sr.has_rich_telemetry else None,
                    "real_heal": round(rd["hl"], 1),
                    "sim_heal": round(sd["hl"], 1) if sr.has_rich_telemetry else None,
                    "real_blocked": round(rd["blk"], 1),
                    "sim_blocked": round(sd["blk"], 1) if sr.has_rich_telemetry else None,
                }
            )
        unit_diffs.sort(
            key=lambda x: abs((x["sim_dmg"] or 0.0) - x["real_dmg"]) if sr.has_rich_telemetry else x["real_dmg"],
            reverse=True,
        )

        repros.append(
            {
                "combat_id": rec.combat_id,
                "match_uuid": rec.match_uuid,
                "stage_round": rec.stage_round,
                "observed_winner": gt.observed_winner,
                "p_sim_blue": round(sr.blue_win_rate, 4),
                "p_metatft_blue": (
                    round(gt.reference_baseline_p_blue, 4)
                    if gt.reference_baseline_p_blue is not None
                    else None
                ),
                "metatft_was_right": meta_agreed,
                "severity_score": round(score, 4),
                "sim_duration_mean": round(float(sr.duration.get("mean", 0.0)), 2),
                "sim_blue_surv_mean": round(float(sr.blue_survivors.get("mean", 0.0)), 2),
                "sim_red_surv_mean": round(float(sr.red_survivors.get("mean", 0.0)), 2),
                "obs_blue_hp_loss": gt.blue_hp_loss,
                "obs_red_hp_loss": gt.red_hp_loss,
                "blue_board": _fmt_units(rec.blue_units),
                "red_board": _fmt_units(rec.red_units),
                "blue_traits": compute_active_traits_from_units(rec.blue_units, dp, rec.collab_pieces),
                "red_traits": compute_active_traits_from_units(rec.red_units, dp, rec.collab_pieces),
                "blue_augments": rec.blue_augments,
                "red_augments": rec.red_augments,
                "top_unit_telemetry_diffs": unit_diffs[:8],
            }
        )
    return repros


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------


def render_macro_g5_markdown(
    report: Mapping[str, Any],
    coverage: Optional[Mapping[str, Any]] = None,
    attribution: Optional[Mapping[str, Any]] = None,
    hc_errors: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    ov = report.get("overall", {})
    lines = [
        f"# Macro-G5 Real-Replay Evaluation Report (`{report.get('model_name', 'model')}`)",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', '')}`",
        f"- **Evaluated Combats**: `{ov.get('n', 0)}`",
        f"- **Accuracy**: `{ov.get('accuracy', 0):.4f}` | **ROC-AUC**: `{ov.get('roc_auc', 0):.4f}` | "
        f"**Brier**: `{ov.get('brier', 0):.4f}` | **LogLoss**: `{ov.get('log_loss', 0):.4f}` | "
        f"**ECE(10)**: `{ov.get('ece_10', 0):.4f}` | **G5 Winner CI**: `{ov.get('g5_winner_ci', 0):.4f}`",
        f"- **Empirical Bayes Ceiling**: from probs=`{ov.get('bayes_ceiling_from_probs', 0):.4f}`, "
        f"reliability-binned=`{ov.get('bayes_ceiling_from_reliability_bins', 0):.4f}`",
        "",
    ]
    if coverage:
        lines.extend(
            [
                "## 1. DataPack Coverage & Simulation Throughput",
                "",
                f"- **Full Champ Coverage**: `{coverage.get('full_champ_covered')}/{coverage.get('total_records')}` ({coverage.get('full_champ_coverage_pct')}%)",
                f"- **Full Champ+Item Coverage**: `{coverage.get('full_champ_item_covered')}/{coverage.get('total_records')}` ({coverage.get('full_champ_item_coverage_pct')}%)",
                f"- **Simulated OK**: `{coverage.get('simulated_ok')}/{coverage.get('total_records')}` ({coverage.get('simulated_ok_pct')}%) | Rich telemetry: `{coverage.get('rich_telemetry_count')}` | Cached compiler: `{coverage.get('using_cached_compiler')}` | Elapsed: `{coverage.get('elapsed_sec')}s`",
                "",
            ]
        )

    mc = report.get("metatft_comparison", {})
    if mc.get("matched_rows", 0) > 0:
        ours = mc["our_model_on_metatft_rows"]
        meta = mc["metatft_reference_baseline"]
        lines.extend(
            [
                f"## 2. Same-Row Comparison vs MetaTFT Reference (`n={mc['matched_rows']}`)",
                "",
                "| Model | Accuracy | ROC-AUC | Brier | LogLoss | ECE(10) | G5 Winner CI |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| **{report.get('model_name')}** | `{ours['accuracy']:.4f}` | `{ours['roc_auc']:.4f}` | `{ours['brier']:.4f}` | `{ours['log_loss']:.4f}` | `{ours['ece_10']:.4f}` | `{ours['g5_winner_ci']:.4f}` |",
                f"| **MetaTFT Reference** | `{meta['accuracy']:.4f}` | `{meta['roc_auc']:.4f}` | `{meta['brier']:.4f}` | `{meta['log_loss']:.4f}` | `{meta['ece_10']:.4f}` | N/A |",
                "",
            ]
        )

    by_stage = report.get("by_stage", {})
    if by_stage:
        lines.extend(
            [
                "## 3. Stage Breakdown",
                "",
                "| Stage | n | Accuracy | ROC-AUC | Brier | LogLoss | ECE(10) | G5 Winner CI |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for st in ("Stage_2", "Stage_3", "Stage_4", "Stage_5+"):
            m = by_stage.get(st)
            if m:
                lines.append(
                    f"| `{st}` | {m['n']} | `{m['accuracy']:.4f}` | `{m['roc_auc']:.4f}` | `{m['brier']:.4f}` | `{m['log_loss']:.4f}` | `{m['ece_10']:.4f}` | `{m['g5_winner_ci']:.4f}` |"
                )
        lines.append("")

    strat = ov.get("stratified_confidence", {})
    if strat:
        lines.extend(
            [
                "## 4. Stratified Accuracy by Confidence Tier",
                "",
                "| Confidence Tier | Count | Coverage | Accuracy | ROC-AUC | Brier | LogLoss |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k, v in strat.items():
            if v["count"] > 0:
                lines.append(
                    f"| `{k}` | {v['count']} | `{v['coverage']*100:.1f}%` | `{v['accuracy']:.4f}` | `{v['roc_auc']:.4f}` | `{v['brier']:.4f}` | `{v['log_loss']:.4f}` |"
                )
        lines.append("")

    bs = report.get("battle_stats_alignment")
    if bs and bs.get("combats_with_rich_battle_stats", 0) > 0:
        lines.extend(
            [
                f"## 5. Per-Unit & Team `battle_stats` Physics Alignment (`n={bs['combats_with_rich_battle_stats']}` combats)",
                "",
                "| Metric | Unit Pearson r | Unit Median Sim/Real | Unit Total Sim/Real | Team Pearson r | Team Total Sim/Real |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in ("phy_dmg", "mag_dmg", "true_dmg", "total_dmg", "total_blocked", "shielded", "healed"):
            u = bs["unit_level"].get(k, {})
            t = bs["team_level"].get(k, {})
            if u.get("n", 0) > 0:
                lines.append(
                    f"| `{k}` | `{u.get('pearson_r')}` | `{u.get('median_sim_over_real')}` | `{u.get('total_sim_over_real')}` | `{t.get('pearson_r')}` | `{t.get('total_sim_over_real')}` |"
                )
        lines.append("")

    if attribution and attribution.get("top_tickets"):
        lines.extend(
            [
                "## 6. Top-20 Automated Residual Attribution Tickets",
                "",
                "| # | Assignee | Entity | n | Ridge Coef | t-stat | Diagnosis |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for t in attribution["top_tickets"]:
            lines.append(
                f"| {t['rank']} | `{t['assignee']}` | `{t['entity_type']}:{t['entity_id']}` | {t['n_diff_combats']} | `{t['ridge_coef']:+.4f}` | `{t['t_stat']:+.2f}` | {t['diagnosis']} |"
            )
        lines.append("")

    if hc_errors:
        lines.extend(
            [
                f"## 7. Top-{min(10, len(hc_errors))} High-Confidence Simulator Errors (MetaTFT Right)",
                "",
            ]
        )
        for idx, e in enumerate(hc_errors[:10], 1):
            lines.append(
                f"- **#{idx} `{e['combat_id']}` ({e['stage_round']})**: obs=`{e['observed_winner']}`, "
                f"p_sim=`{e['p_sim_blue']}`, p_meta=`{e['p_metatft_blue']}`, "
                f"sim_surv=({e['sim_blue_surv_mean']},{e['sim_red_surv_mean']})"
            )
            lines.append(f"  - Blue: {', '.join(e['blue_board'])}")
            lines.append(f"  - Red:  {', '.join(e['red_board'])}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.macro_g5_eval",
        description="Run Macro-G5 real-replay evaluation, residual attribution, and high-confidence error inspection.",
    )
    ap.add_argument("--data-dir", required=True, help="Path to S19 datapack (e.g. E:\\TFT\\data\\s19_live)")
    ap.add_argument("--split-file", required=True, help="Path to benchmark split JSONL/JSON file")
    ap.add_argument("--split-name", default="val", help="Split label (train/val/holdout)")
    ap.add_argument("--out-dir", required=True, help="Output directory for reports & tickets")
    ap.add_argument("--num-runs", type=int, default=100, help="Monte-Carlo seeds per combat")
    ap.add_argument("--base-seed", type=int, default=20260, help="Deterministic base seed")
    ap.add_argument("--max-records", type=int, default=0, help="Cap records (0 = all)")
    ap.add_argument("--config-overrides", default=None, help="Optional JSON file with SimConfigOverrides")
    ap.add_argument("--allow-partial-items", action="store_true", help="Allow unmapped items to be skipped instead of dropping combat")
    ap.add_argument("--mirror-red-col", action="store_true", help="Average original and Red col-mirrored (6-col) sims to remove 50/50 Overwolf flip")
    ap.add_argument("--latent-probe-sigma", type=float, default=0.0, help="Optional secondary latent_team_power_sigma probe for continuous margin")
    ap.add_argument("--cache-dir", default=None, help="Optional directory for simulation result cache")
    ap.add_argument("--run-attribution", action="store_true", help="Run Ridge residual attribution & HC error inspector")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "sim_cache")

    ovr = None
    if args.config_overrides:
        ovr = json.loads(Path(args.config_overrides).read_text(encoding="utf-8"))

    runner = MacroSimRunner(args.data_dir, cache_dir=cache_dir)
    records = load_benchmark_split(
        args.split_file,
        dp=runner.dp,
        split_name=args.split_name,
        max_records=args.max_records,
    )
    sim_results, coverage = runner.simulate_records(
        records,
        num_runs=args.num_runs,
        base_seed=args.base_seed,
        config_overrides=ovr,
        allow_partial_items=args.allow_partial_items,
        mirror_red_col=args.mirror_red_col,
        latent_probe_sigma=args.latent_probe_sigma,
        cache_tag=args.split_name,
    )
    preds = {cid: r.blue_win_rate for cid, r in sim_results.items() if r.status == "ok"}
    report = evaluate_predictions(
        records,
        preds,
        sim_results=sim_results,
        dp=runner.dp,
        model_name=f"pure_rust_sim_{Path(args.data_dir).name}",
    )
    report["coverage"] = coverage

    attribution = None
    hc_errors = None
    if args.run_attribution:
        attribution = run_residual_attribution(
            records,
            sim_results,
            runner.dp,
            battle_stats_alignment=report.get("battle_stats_alignment"),
        )
        hc_errors = inspect_high_confidence_errors(records, sim_results, runner.dp)
        (out_dir / f"{args.split_name}_residual_attribution.json").write_text(
            json.dumps(attribution, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / f"{args.split_name}_high_conf_errors.json").write_text(
            json.dumps(hc_errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    (out_dir / f"{args.split_name}_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = render_macro_g5_markdown(report, coverage=coverage, attribution=attribution, hc_errors=hc_errors)
    (out_dir / f"{args.split_name}_eval_report.md").write_text(md, encoding="utf-8")

    ov = report["overall"]
    print(
        f"[Macro-G5 {args.split_name}] n={ov.get('n', 0)} | Acc={ov.get('accuracy', 0):.4f} | "
        f"AUC={ov.get('roc_auc', 0):.4f} | Brier={ov.get('brier', 0):.4f} | "
        f"LogLoss={ov.get('log_loss', 0):.4f} | G5_CI={ov.get('g5_winner_ci', 0):.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
