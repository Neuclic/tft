"""Reality-Calibrated Opponent Pool Engine (`OpponentAgent` Data Engine, PLAN_v3.0 §7.3, §9.1).

Ingests multi-source local trajectories (`data/m3_artifacts`, all `data/m5_artifacts/deploy_*`
trajectories + `auto_scout_snapshots.jsonl` + `combat_truth_corpus.json`), M4/M3 gate/report
provenance (`data/m4_artifacts`, `data/m3_artifacts/g5_report`), `@pos-ingest` positioning
priors (`data/m5_artifacts/real_train/positions/position_priors_by_stage.json`), S19 datapack
& locked `g5_calibrated_config.json`, plus optional read-only incremental external positioning
data under `data/metatft_positions/` (honestly recording 0 if empty — NEVER fabricating!).

Computes:
1. Clustered meta compositions & trait play rates (deterministic pure-Python cosine k-means++).
2. Per-stage opponent combat power curves + cost-tier transition schedules (1-cost phase-out,
   4/5-cost transition, duplicate-champion board rate, exact Stage 4-2 metrics).
3. Roll-down round distributions (gold-tier drop detection + `RefreshShop` histogram).
4. Item-slam rates & most-slammed completed items.
5. Positioning habits with Blue-global (`row 4..7`) vs player-local (`row 0..3`) normalization
   and `@pos-ingest` per-stage/role prior integration.
6. Explicit anti-demo provenance manifest distinguishing local virtual GUI trajectories &
   hardcoded `local_simulated_50_npc` (`Challenger_NPC_*`) ladders from real external server /
   MetaTFT data.
7. Versioned `RealityCalibratedOpponentPool` JSON artifact, diverse 7-seat Rust
   `VecMacroEnv.set_opponent_mix(...)` profiles (all 5 archetypes, cost-tier-aware high-tier
   focus), and empirical `VecMacroEnv` Stage 4-2 diagnostic audit (`calibration_diagnostics.json`).

Pure Python 3.11 stdlib (+ optional `tft_py` for `VecMacroEnv` diagnostics).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Optional, Sequence

from .research_memory import utc_now_iso

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPPONENT_POOL_SCHEMA_VERSION = 1
CALIBRATION_PIPELINE_VERSION = 2

VALID_RUST_OPPONENT_STYLES: tuple[str, ...] = (
    "StandardEcon",
    "TempoAggressive",
    "Reroll",
    "ExploiterRush",
    "CalibratedMeta",
)

_STAGE_BUCKETS: tuple[str, ...] = ("2", "3", "4", "5", "6+")
_METATFT_IGNORED_SUBDIRS: frozenset[str] = frozenset({"logs", "state", "__pycache__"})
_METATFT_METADATA_FILENAMES: frozenset[str] = frozenset(
    {"index.jsonl", "export_summary.json", "ingest_state.json", "ingest_manifest.json", "players.json", "matches.json", "status.json"}
)
_METATFT_CELL_RE = re.compile(r"^cell_(\d+)$", flags=re.IGNORECASE)
_METATFT_CHAMP_ALIASES: dict[str, str] = {
    "seraphineindie": "TFT19_Seraphine",
    "seraphinerisingstar": "TFT19_Seraphine",
    "seraphinesuperstar": "TFT19_Seraphine",
}


def _metatft_norm_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def _metatft_cell_to_local_rc(cell: Any) -> Optional[tuple[int, int]]:
    if cell is None:
        return None
    m = _METATFT_CELL_RE.match(str(cell).strip())
    if not m:
        return None
    idx = int(m.group(1)) - 1
    if not (0 <= idx < 28):
        return None
    return 3 - (idx // 7), idx % 7


def _build_metatft_champ_lookup(champs_meta: Optional[dict[str, dict[str, Any]]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if not champs_meta:
        return lookup
    for cid, cdef in champs_meta.items():
        lookup[_metatft_norm_key(cid)] = cid
        stem = cid[6:] if cid.startswith("TFT19_") else cid
        lookup[_metatft_norm_key(stem)] = cid
        cname = str((cdef or {}).get("name", ""))
        if cname:
            lookup[_metatft_norm_key(cname)] = cid
    return lookup


def _map_metatft_champ_name(
    raw_name: Any,
    champ_lookup: dict[str, str],
    champs_meta: Optional[dict[str, dict[str, Any]]],
) -> Optional[str]:
    if raw_name is None:
        return None
    n = str(raw_name).strip()
    if not n:
        return None
    if champs_meta and n in champs_meta:
        return n
    if n.startswith("DA_"):
        n = n[3:]
    if n.startswith("TFT19_"):
        n = n[6:]
    key = _metatft_norm_key(n).replace("19", "")
    if key in _METATFT_CHAMP_ALIASES:
        cand = _METATFT_CHAMP_ALIASES[key]
        if not champs_meta or cand in champs_meta:
            return cand
    if key in champ_lookup:
        return champ_lookup[key]
    key2 = key[2:] if key.startswith("19") else key
    if key2 in champ_lookup:
        return champ_lookup[key2]
    key3 = re.sub(r"19$", "", key2)
    if key3 in champ_lookup:
        return champ_lookup[key3]
    return None


def _load_items_lookup(data_dir: Optional[str | Path]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if data_dir is None:
        return lookup
    items_p = Path(data_dir) / "items.json"
    if not items_p.is_file():
        return lookup
    try:
        raw_items = json.loads(items_p.read_text(encoding="utf-8"))
        items_list = raw_items if isinstance(raw_items, list) else raw_items.get("items", [])
        for it in items_list:
            iid = str(it.get("id", ""))
            if not iid:
                continue
            lookup[_metatft_norm_key(iid)] = iid
            for prefix in ("TFT_Item_", "TFT19_Item_", "TFT_Item_Artifact_"):
                if iid.startswith(prefix):
                    lookup[_metatft_norm_key(iid[len(prefix) :])] = iid
            iname = str(it.get("name", ""))
            if iname:
                lookup[_metatft_norm_key(iname)] = iid
    except Exception:
        pass
    return lookup


def _map_metatft_item_name(raw_item: Any, item_lookup: dict[str, str]) -> Optional[str]:
    if raw_item is None or not item_lookup:
        return None
    n = str(raw_item).strip()
    if not n:
        return None
    if n.startswith("DA_"):
        n = n[3:]
    if n.startswith("TFT_Item_"):
        n = n[9:]
    key = _metatft_norm_key(n)
    return item_lookup.get(key) or item_lookup.get(key.replace("19", ""))

# Exact pre-calibration legacy M5 demo mix (`pool_19.1b_iter2_rust_mix.json` from 02:06:17,
# 5x CalibratedMeta on low-cost traits + 1x TempoAggressive + 1x ExploiterRush) preserved
# as an immutable A/B reference baseline even after `m5_artifacts/opponent_pools/` is refreshed.
LEGACY_M5_DEMO_RUST_MIX: tuple[dict[str, Any], ...] = (
    {"style": "CalibratedMeta", "econ_target_gold": 34, "aggression": 0.544, "reroll_bias": 0.444, "slam_item_bias": 0.92, "board_focus": "Frontman"},
    {"style": "TempoAggressive", "econ_target_gold": 25, "aggression": 0.7764, "reroll_bias": 0.3252, "slam_item_bias": 0.95, "board_focus": "Frontman"},
    {"style": "CalibratedMeta", "econ_target_gold": 34, "aggression": 0.544, "reroll_bias": 0.444, "slam_item_bias": 0.92, "board_focus": "Juggernaut"},
    {"style": "CalibratedMeta", "econ_target_gold": 34, "aggression": 0.544, "reroll_bias": 0.444, "slam_item_bias": 0.92, "board_focus": "Bodyguard"},
    {"style": "CalibratedMeta", "econ_target_gold": 35, "aggression": 0.544, "reroll_bias": 0.444, "slam_item_bias": 0.92, "board_focus": "Hyperpop"},
    {"style": "CalibratedMeta", "econ_target_gold": 35, "aggression": 0.544, "reroll_bias": 0.444, "slam_item_bias": 0.92, "board_focus": "Renegade"},
    {"style": "ExploiterRush", "econ_target_gold": 15, "aggression": 0.9, "reroll_bias": 0.6752, "slam_item_bias": 0.96, "board_focus": "Frontman"},
)

# Reference Challenger / MetaTFT S19 stage cost-tier transition targets (used for
# diagnostic gap auditing against empirical VecMacroEnv & virtual GUI opponent boards).
CHALLENGER_COST_TRANSITION_TARGETS: dict[str, dict[str, Any]] = {
    "2": {
        "target_level_range": [4.0, 5.0],
        "target_cost_1_max_rate": 0.65,
        "target_cost_4_5_min_rate": 0.0,
        "target_rolldown_rounds": [],
    },
    "3": {
        "target_level_range": [6.0, 6.5],
        "target_cost_1_max_rate": 0.45,
        "target_cost_4_5_min_rate": 0.03,
        "target_rolldown_rounds": ["3-2"],
    },
    "4": {
        "target_level_range": [7.5, 8.0],
        "target_cost_1_max_rate": 0.25,
        "target_cost_4_5_min_rate": 0.18,
        "target_rolldown_rounds": ["4-1", "4-2"],
    },
    "4-2": {
        "target_level_range": [7.5, 8.0],
        "target_cost_1_max_rate": 0.22,
        "target_cost_4_5_min_rate": 0.20,
        "target_rolldown_rounds": ["4-1", "4-2"],
    },
    "5": {
        "target_level_range": [8.0, 9.0],
        "target_cost_1_max_rate": 0.15,
        "target_cost_4_5_min_rate": 0.32,
        "target_rolldown_rounds": ["5-1"],
    },
    "6+": {
        "target_level_range": [9.0, 10.0],
        "target_cost_1_max_rate": 0.10,
        "target_cost_4_5_min_rate": 0.45,
        "target_rolldown_rounds": ["6-1"],
    },
}


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_unit_row_col(
    unit: dict[str, Any],
    *,
    is_blue_global_coords: bool = False,
) -> Optional[tuple[int, int]]:
    """Normalizes unit board coordinates to player-local `(row in 0..3, col in 0..6)`.

    Handles all three coordinate encodings observed across M3/M5/MetaTFT data:
    - Player-local `(0..3, 0..6)` where `0` = frontline, `3` = backline (`combat_truth_corpus.json`)
    - Blue-global `(4..7, 0..6)` where `4` = frontline, `7` = backline (`auto_scout_snapshots.jsonl`, `prep_step`)
    - Flat `tile_id` (`0..55`, or `0..27`) fallback
    """
    raw_r = unit.get("row")
    raw_c = unit.get("col")
    if raw_r is None or raw_c is None:
        raw_tile = unit.get("tile_id", unit.get("tile"))
        if raw_tile is not None:
            try:
                tid = int(raw_tile)
                if 0 <= tid < 56:
                    raw_r = tid // 7
                    raw_c = tid % 7
            except (TypeError, ValueError):
                return None
    if raw_r is None or raw_c is None:
        return None
    try:
        r = int(raw_r)
        c = int(raw_c)
    except (TypeError, ValueError):
        return None
    is_local = bool(unit.get("is_player_local_coords", False))
    if (is_blue_global_coords or not is_local) and 4 <= r <= 7:
        r = r - 4
    if 0 <= r <= 3 and 0 <= c <= 6:
        return r, c
    return None


def _parse_stage_round(stage_round: str) -> tuple[int, int]:
    parts = str(stage_round or "1-1").split("-")
    try:
        stage = int(parts[0])
    except (ValueError, IndexError):
        stage = 1
    try:
        rnd = int(parts[1]) if len(parts) > 1 else 1
    except ValueError:
        rnd = 1
    return stage, rnd


def _stage_bucket(stage: int) -> str:
    if stage <= 2:
        return "2"
    if stage == 3:
        return "3"
    if stage == 4:
        return "4"
    if stage == 5:
        return "5"
    return "6+"


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OpponentSeatProfile:
    """Calibrated opponent configuration for one of the 7 non-hero seats (`1..7`)."""

    seat_slot: int  # 1..7
    archetype_name: str
    style: str  # StandardEcon | TempoAggressive | Reroll | ExploiterRush | CalibratedMeta
    econ_target_gold: int
    aggression: float
    reroll_bias: float
    slam_item_bias: float
    board_focus: str
    target_traits: list[str] = field(default_factory=list)
    cluster_id: str = "cluster_0"
    weight: float = 1.0 / 7.0

    def to_rust_profile_dict(self) -> dict[str, Any]:
        """Returns the exact JSON profile dictionary accepted by `VecMacroEnv.set_opponent_mix`."""
        style = self.style if self.style in VALID_RUST_OPPONENT_STYLES else "CalibratedMeta"
        return {
            "style": style,
            "econ_target_gold": int(_clamp(self.econ_target_gold, 0, 70)),
            "aggression": round(_clamp(self.aggression, 0.0, 1.0), 4),
            "reroll_bias": round(_clamp(self.reroll_bias, 0.0, 1.0), 4),
            "slam_item_bias": round(_clamp(self.slam_item_bias, 0.0, 1.0), 4),
            "board_focus": str(self.board_focus or "Balanced"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat_slot": self.seat_slot,
            "archetype_name": self.archetype_name,
            "style": self.style,
            "econ_target_gold": self.econ_target_gold,
            "aggression": round(self.aggression, 4),
            "reroll_bias": round(self.reroll_bias, 4),
            "slam_item_bias": round(self.slam_item_bias, 4),
            "board_focus": self.board_focus,
            "target_traits": list(self.target_traits),
            "cluster_id": self.cluster_id,
            "weight": round(self.weight, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OpponentSeatProfile":
        return cls(
            seat_slot=int(data.get("seat_slot", 1)),
            archetype_name=str(data.get("archetype_name", "CalibratedMeta")),
            style=str(data.get("style", "CalibratedMeta")),
            econ_target_gold=int(data.get("econ_target_gold", 30)),
            aggression=float(data.get("aggression", 0.5)),
            reroll_bias=float(data.get("reroll_bias", 0.3)),
            slam_item_bias=float(data.get("slam_item_bias", 0.6)),
            board_focus=str(data.get("board_focus", "Balanced")),
            target_traits=[str(t) for t in data.get("target_traits", [])],
            cluster_id=str(data.get("cluster_id", "cluster_0")),
            weight=float(data.get("weight", 1.0 / 7.0)),
        )


@dataclass
class MetaCompCluster:
    """Empirical meta composition cluster extracted from Auto-Scout trajectories."""

    cluster_id: str
    label: str
    core_traits: list[str]
    top_champions: list[str]
    sample_count: int
    play_rate: float
    avg_level: float
    avg_hp: float
    avg_gold_tier: float
    avg_unit_count: float
    avg_combat_power: float
    estimated_power_curve: dict[str, float]
    dominant_style: str
    avg_unit_cost: float = 0.0
    cost_1_rate: float = 0.0
    cost_4_5_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "core_traits": list(self.core_traits),
            "top_champions": list(self.top_champions),
            "sample_count": self.sample_count,
            "play_rate": round(self.play_rate, 6),
            "avg_level": round(self.avg_level, 3),
            "avg_hp": round(self.avg_hp, 2),
            "avg_gold_tier": round(self.avg_gold_tier, 3),
            "avg_unit_count": round(self.avg_unit_count, 3),
            "avg_combat_power": round(self.avg_combat_power, 3),
            "estimated_power_curve": {
                k: round(v, 3) for k, v in self.estimated_power_curve.items()
            },
            "dominant_style": self.dominant_style,
            "avg_unit_cost": round(self.avg_unit_cost, 3),
            "cost_1_rate": round(self.cost_1_rate, 4),
            "cost_4_5_rate": round(self.cost_4_5_rate, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaCompCluster":
        return cls(
            cluster_id=str(data["cluster_id"]),
            label=str(data["label"]),
            core_traits=[str(t) for t in data.get("core_traits", [])],
            top_champions=[str(c) for c in data.get("top_champions", [])],
            sample_count=int(data.get("sample_count", 0)),
            play_rate=float(data.get("play_rate", 0.0)),
            avg_level=float(data.get("avg_level", 0.0)),
            avg_hp=float(data.get("avg_hp", 0.0)),
            avg_gold_tier=float(data.get("avg_gold_tier", 0.0)),
            avg_unit_count=float(data.get("avg_unit_count", 0.0)),
            avg_combat_power=float(data.get("avg_combat_power", 0.0)),
            estimated_power_curve={
                str(k): float(v) for k, v in data.get("estimated_power_curve", {}).items()
            },
            dominant_style=str(data.get("dominant_style", "CalibratedMeta")),
            avg_unit_cost=float(data.get("avg_unit_cost", 0.0)),
            cost_1_rate=float(data.get("cost_1_rate", 0.0)),
            cost_4_5_rate=float(data.get("cost_4_5_rate", 0.0)),
        )


@dataclass
class StagePowerCurve:
    """Aggregated opponent board strength & cost-tier curve for a single TFT stage bucket."""

    stage: str
    samples: int
    mean_level: float
    mean_unit_count: float
    mean_gold_tier: float
    mean_hp: float
    mean_combat_power: float
    p50_combat_power: float
    p90_combat_power: float
    mean_unit_cost: float = 0.0
    cost_1_rate: float = 0.0
    cost_2_rate: float = 0.0
    cost_3_rate: float = 0.0
    cost_4_5_rate: float = 0.0
    duplicate_champ_board_rate: float = 0.0
    unit_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "samples": self.samples,
            "mean_level": round(self.mean_level, 3),
            "mean_unit_count": round(self.mean_unit_count, 3),
            "mean_gold_tier": round(self.mean_gold_tier, 3),
            "mean_hp": round(self.mean_hp, 2),
            "mean_combat_power": round(self.mean_combat_power, 3),
            "p50_combat_power": round(self.p50_combat_power, 3),
            "p90_combat_power": round(self.p90_combat_power, 3),
            "mean_unit_cost": round(self.mean_unit_cost, 3),
            "cost_1_rate": round(self.cost_1_rate, 4),
            "cost_2_rate": round(self.cost_2_rate, 4),
            "cost_3_rate": round(self.cost_3_rate, 4),
            "cost_4_5_rate": round(self.cost_4_5_rate, 4),
            "duplicate_champ_board_rate": round(self.duplicate_champ_board_rate, 4),
            "unit_samples": self.unit_samples,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StagePowerCurve":
        return cls(
            stage=str(data["stage"]),
            samples=int(data.get("samples", 0)),
            mean_level=float(data.get("mean_level", 0.0)),
            mean_unit_count=float(data.get("mean_unit_count", 0.0)),
            mean_gold_tier=float(data.get("mean_gold_tier", 0.0)),
            mean_hp=float(data.get("mean_hp", 0.0)),
            mean_combat_power=float(data.get("mean_combat_power", 0.0)),
            p50_combat_power=float(data.get("p50_combat_power", 0.0)),
            p90_combat_power=float(data.get("p90_combat_power", 0.0)),
            mean_unit_cost=float(data.get("mean_unit_cost", 0.0)),
            cost_1_rate=float(data.get("cost_1_rate", 0.0)),
            cost_2_rate=float(data.get("cost_2_rate", 0.0)),
            cost_3_rate=float(data.get("cost_3_rate", 0.0)),
            cost_4_5_rate=float(data.get("cost_4_5_rate", 0.0)),
            duplicate_champ_board_rate=float(data.get("duplicate_champ_board_rate", 0.0)),
            unit_samples=int(data.get("unit_samples", 0)),
        )


@dataclass
class RollDownDistribution:
    """Observed opponent & lobby roll-down timing distribution across rounds."""

    total_rolldowns_detected: int
    stage_round_counts: dict[str, int]
    stage_round_rates: dict[str, float]
    peak_rolldown_rounds: list[str]
    early_rolldown_rate: float  # Stages 2-3
    mid_rolldown_rate: float  # Stage 4
    late_rolldown_rate: float  # Stage 5+

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rolldowns_detected": self.total_rolldowns_detected,
            "stage_round_counts": dict(self.stage_round_counts),
            "stage_round_rates": {k: round(v, 6) for k, v in self.stage_round_rates.items()},
            "peak_rolldown_rounds": list(self.peak_rolldown_rounds),
            "early_rolldown_rate": round(self.early_rolldown_rate, 6),
            "mid_rolldown_rate": round(self.mid_rolldown_rate, 6),
            "late_rolldown_rate": round(self.late_rolldown_rate, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RollDownDistribution":
        return cls(
            total_rolldowns_detected=int(data.get("total_rolldowns_detected", 0)),
            stage_round_counts={
                str(k): int(v) for k, v in data.get("stage_round_counts", {}).items()
            },
            stage_round_rates={
                str(k): float(v) for k, v in data.get("stage_round_rates", {}).items()
            },
            peak_rolldown_rounds=[str(r) for r in data.get("peak_rolldown_rounds", [])],
            early_rolldown_rate=float(data.get("early_rolldown_rate", 0.0)),
            mid_rolldown_rate=float(data.get("mid_rolldown_rate", 0.0)),
            late_rolldown_rate=float(data.get("late_rolldown_rate", 0.0)),
        )


@dataclass
class ItemSlamStats:
    """Empirical item-slam velocity & item popularity from live GUI trajectories."""

    overall_slam_rate: float
    early_slam_bias: float
    stage_avg_equipped_items: dict[str, float]
    stage_items_per_unit: dict[str, float]
    top_slammed_items: list[dict[str, Any]]
    boards_with_items_analyzed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_slam_rate": round(self.overall_slam_rate, 6),
            "early_slam_bias": round(self.early_slam_bias, 6),
            "stage_avg_equipped_items": {
                k: round(v, 3) for k, v in self.stage_avg_equipped_items.items()
            },
            "stage_items_per_unit": {
                k: round(v, 4) for k, v in self.stage_items_per_unit.items()
            },
            "top_slammed_items": list(self.top_slammed_items),
            "boards_with_items_analyzed": self.boards_with_items_analyzed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ItemSlamStats":
        return cls(
            overall_slam_rate=float(data.get("overall_slam_rate", 0.5)),
            early_slam_bias=float(data.get("early_slam_bias", 0.5)),
            stage_avg_equipped_items={
                str(k): float(v) for k, v in data.get("stage_avg_equipped_items", {}).items()
            },
            stage_items_per_unit={
                str(k): float(v) for k, v in data.get("stage_items_per_unit", {}).items()
            },
            top_slammed_items=list(data.get("top_slammed_items", [])),
            boards_with_items_analyzed=int(data.get("boards_with_items_analyzed", 0)),
        )


@dataclass
class PositioningHabits:
    """Aggregated opponent & lobby board-positioning habits (including optional `@pos-ingest` priors)."""

    boards_analyzed: int
    frontline_row_rate: float
    backline_corner_carry_rate: float
    solo_frontline_rate: float
    clump_index: float
    left_vs_right_bias: float  # -1.0 (all left) .. +1.0 (all right)
    by_stage: dict[str, dict[str, Any]] = field(default_factory=dict)
    role_tile_priors: dict[str, Any] = field(default_factory=dict)
    position_priors_integrated: bool = False
    position_priors_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "boards_analyzed": self.boards_analyzed,
            "frontline_row_rate": round(self.frontline_row_rate, 6),
            "backline_corner_carry_rate": round(self.backline_corner_carry_rate, 6),
            "solo_frontline_rate": round(self.solo_frontline_rate, 6),
            "clump_index": round(self.clump_index, 6),
            "left_vs_right_bias": round(self.left_vs_right_bias, 6),
            "by_stage": dict(self.by_stage),
            "role_tile_priors": dict(self.role_tile_priors),
            "position_priors_integrated": self.position_priors_integrated,
            "position_priors_source": self.position_priors_source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PositioningHabits":
        return cls(
            boards_analyzed=int(data.get("boards_analyzed", 0)),
            frontline_row_rate=float(data.get("frontline_row_rate", 0.5)),
            backline_corner_carry_rate=float(data.get("backline_corner_carry_rate", 0.5)),
            solo_frontline_rate=float(data.get("solo_frontline_rate", 0.0)),
            clump_index=float(data.get("clump_index", 0.5)),
            left_vs_right_bias=float(data.get("left_vs_right_bias", 0.0)),
            by_stage=dict(data.get("by_stage", {})),
            role_tile_priors=dict(data.get("role_tile_priors", {})),
            position_priors_integrated=bool(data.get("position_priors_integrated", False)),
            position_priors_source=str(data.get("position_priors_source", "")),
        )


@dataclass
class RealityCalibratedOpponentPool:
    """Versioned, reality-calibrated opponent model exported by `OpponentAgent`."""

    schema_version: int
    pool_version: str
    patch: str
    created_at: str
    source_paths: list[str]
    games_analyzed: int
    scout_snapshots_analyzed: int
    opponent_observations_analyzed: int
    meta_clusters: list[MetaCompCluster]
    trait_play_rates: dict[str, float]
    stage_power_curves: dict[str, StagePowerCurve]
    rolldown_distribution: RollDownDistribution
    item_slam_stats: ItemSlamStats
    positioning_habits: PositioningHabits
    seat_profiles: list[OpponentSeatProfile]
    pool_sha256: str = ""
    stage_cost_transition_schedule: dict[str, dict[str, Any]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pool_sha256:
            self.pool_sha256 = self.compute_sha256()

    def compute_sha256(self) -> str:
        core = {
            "schema_version": self.schema_version,
            "pool_version": self.pool_version,
            "patch": self.patch,
            "games_analyzed": self.games_analyzed,
            "seat_profiles": [s.to_dict() for s in self.seat_profiles],
            "meta_clusters": [c.to_dict() for c in self.meta_clusters],
        }
        return _canonical_sha256(core)

    def to_rust_opponent_mix(self) -> list[dict[str, Any]]:
        """Returns the exact 7-seat profile list for `tft_py.VecMacroEnv.set_opponent_mix`."""
        profiles = [p.to_rust_profile_dict() for p in self.seat_profiles[:7]]
        while len(profiles) < 7:
            profiles.append(
                {
                    "style": "CalibratedMeta",
                    "econ_target_gold": 25,
                    "aggression": 0.80,
                    "reroll_bias": 0.30,
                    "slam_item_bias": 0.85,
                    "board_focus": "Balanced",
                }
            )
        return profiles

    def to_rust_opponent_mix_json(self) -> str:
        return json.dumps(self.to_rust_opponent_mix(), separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calibration_pipeline_version": CALIBRATION_PIPELINE_VERSION,
            "pool_version": self.pool_version,
            "patch": self.patch,
            "created_at": self.created_at,
            "source_paths": list(self.source_paths),
            "games_analyzed": self.games_analyzed,
            "scout_snapshots_analyzed": self.scout_snapshots_analyzed,
            "opponent_observations_analyzed": self.opponent_observations_analyzed,
            "meta_clusters": [c.to_dict() for c in self.meta_clusters],
            "trait_play_rates": {k: round(v, 6) for k, v in self.trait_play_rates.items()},
            "stage_power_curves": {
                k: v.to_dict() for k, v in self.stage_power_curves.items()
            },
            "stage_cost_transition_schedule": dict(self.stage_cost_transition_schedule),
            "rolldown_distribution": self.rolldown_distribution.to_dict(),
            "item_slam_stats": self.item_slam_stats.to_dict(),
            "positioning_habits": self.positioning_habits.to_dict(),
            "seat_profiles": [s.to_dict() for s in self.seat_profiles],
            "rust_vec_macro_env_opponent_mix": self.to_rust_opponent_mix(),
            "provenance": dict(self.provenance),
            "pool_sha256": self.pool_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RealityCalibratedOpponentPool":
        return cls(
            schema_version=int(data.get("schema_version", OPPONENT_POOL_SCHEMA_VERSION)),
            pool_version=str(data.get("pool_version", "pool_v1")),
            patch=str(data.get("patch", "19.1b")),
            created_at=str(data.get("created_at", utc_now_iso())),
            source_paths=[str(p) for p in data.get("source_paths", [])],
            games_analyzed=int(data.get("games_analyzed", 0)),
            scout_snapshots_analyzed=int(data.get("scout_snapshots_analyzed", 0)),
            opponent_observations_analyzed=int(data.get("opponent_observations_analyzed", 0)),
            meta_clusters=[
                MetaCompCluster.from_dict(c) for c in data.get("meta_clusters", [])
            ],
            trait_play_rates={
                str(k): float(v) for k, v in data.get("trait_play_rates", {}).items()
            },
            stage_power_curves={
                str(k): StagePowerCurve.from_dict(v)
                for k, v in data.get("stage_power_curves", {}).items()
            },
            rolldown_distribution=RollDownDistribution.from_dict(
                data.get("rolldown_distribution", {})
            ),
            item_slam_stats=ItemSlamStats.from_dict(data.get("item_slam_stats", {})),
            positioning_habits=PositioningHabits.from_dict(
                data.get("positioning_habits", {})
            ),
            seat_profiles=[
                OpponentSeatProfile.from_dict(s) for s in data.get("seat_profiles", [])
            ],
            pool_sha256=str(data.get("pool_sha256", "")),
            stage_cost_transition_schedule=dict(
                data.get("stage_cost_transition_schedule", {})
            ),
            provenance=dict(data.get("provenance", {})),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "RealityCalibratedOpponentPool":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Pure-Python Cosine K-Means++ Clustering over Opponent Trait Vectors
# ---------------------------------------------------------------------------


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    sim = dot / math.sqrt(na * nb)
    return max(0.0, 1.0 - max(-1.0, min(1.0, sim)))


def _normalize_vec(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def _deterministic_cosine_kmeans(
    vectors: list[list[float]],
    k: int,
    max_iters: int = 25,
) -> tuple[list[int], list[list[float]]]:
    """Deterministic farthest-first k-means++ initialization + sparse cosine Lloyd iterations."""
    n = len(vectors)
    if n == 0:
        return [], []
    k = max(1, min(k, n))
    dim = len(vectors[0])

    # Pre-normalize & build sparse `(dim_idx, val)` lists for ~20x faster cosine dot products
    # on 50,000+ high-elo MetaTFT boards while staying 100% mathematically identical.
    norm_vecs: list[list[float]] = []
    sparse_vecs: list[list[tuple[int, float]]] = []
    norms: list[float] = []
    for vec in vectors:
        n2 = sum(v * v for v in vec)
        norms.append(n2)
        if n2 > 1e-12:
            inv = 1.0 / math.sqrt(n2)
            nv = [v * inv for v in vec]
        else:
            nv = [0.0] * dim
        norm_vecs.append(nv)
        sparse_vecs.append([(d, v) for d, v in enumerate(nv) if v != 0.0])

    # Farthest-first deterministic seeding (starts from highest-norm vector).
    first_idx = max(range(n), key=lambda i: (norms[i], -i))
    centers: list[list[float]] = [list(norm_vecs[first_idx])]

    # Maintain incremental min distance to current centers so seeding is O(n * k) not O(n * k^2)
    min_dists = [1.0] * n
    c0 = centers[0]
    for i, sp in enumerate(sparse_vecs):
        if sp:
            sim = sum(v * c0[d] for d, v in sp)
            min_dists[i] = max(0.0, 1.0 - max(-1.0, min(1.0, sim)))

    while len(centers) < k:
        best_idx = -1
        best_dist = -1.0
        for i, md in enumerate(min_dists):
            if md > best_dist + 1e-12:
                best_dist = md
                best_idx = i
        if best_idx < 0 or best_dist <= 1e-9:
            break
        new_c = list(norm_vecs[best_idx])
        centers.append(new_c)
        if len(centers) < k:
            for i, sp in enumerate(sparse_vecs):
                if sp:
                    sim = sum(v * new_c[d] for d, v in sp)
                    dist = max(0.0, 1.0 - max(-1.0, min(1.0, sim)))
                    if dist < min_dists[i]:
                        min_dists[i] = dist

    actual_k = len(centers)
    assignments = [0] * n

    for _ in range(max_iters):
        changed = False
        new_centers: list[list[float]] = [[0.0] * dim for _ in range(actual_k)]
        counts = [0] * actual_k

        for i, sp in enumerate(sparse_vecs):
            if not sp:
                best_c = 0
            else:
                best_c = 0
                best_sim = -2.0
                for c_idx, ctr in enumerate(centers):
                    sim = 0.0
                    for d, v in sp:
                        sim += v * ctr[d]
                    if sim > best_sim + 1e-15:
                        best_sim = sim
                        best_c = c_idx
            if best_c != assignments[i]:
                assignments[i] = best_c
                changed = True
            counts[best_c] += 1
            nc = new_centers[best_c]
            for d, v in sp:
                nc[d] += v

        for c in range(actual_k):
            if counts[c] > 0:
                centers[c] = _normalize_vec(new_centers[c])

        if not changed:
            break

    return assignments, centers


# ---------------------------------------------------------------------------
# Internal Parsed Snapshot Representation
# ---------------------------------------------------------------------------


@dataclass
class _OpponentObservation:
    game_key: str
    seat: str
    stage: int
    round_num: int
    stage_round: str
    hp: int
    level: int
    gold_tier: int
    unit_count: int
    active_traits: dict[str, int]
    augments: list[str]
    units: list[dict[str, Any]]
    combat_power: float


# ---------------------------------------------------------------------------
# S19 Pack Metadata Helper (for Combat Power & Positioning Role Analysis)
# ---------------------------------------------------------------------------


def _load_pack_lookup(data_dir: Optional[str | Path]) -> tuple[dict[str, dict[str, Any]], dict[str, list[int]], str]:
    """Loads optional S19 champion metadata, trait breakpoints, and patch string."""
    if data_dir is None:
        return {}, {}, "19.1b"
    root = Path(data_dir)
    if not root.exists():
        return {}, {}, "19.1b"
    patch = "19.1b"
    manifest_p = root / "manifest.json"
    if manifest_p.exists():
        try:
            patch = str(json.loads(manifest_p.read_text(encoding="utf-8")).get("patch", "19.1b"))
        except Exception:
            pass
    champs: dict[str, dict[str, Any]] = {}
    champs_p = root / "champions.json"
    if champs_p.exists():
        try:
            for c in json.loads(champs_p.read_text(encoding="utf-8")):
                champs[str(c["id"])] = c
        except Exception:
            pass
    trait_bps: dict[str, list[int]] = {}
    ta_p = root / "traits_and_augments.json"
    if ta_p.exists():
        try:
            ta = json.loads(ta_p.read_text(encoding="utf-8"))
            for t in ta.get("traits", []):
                bps = sorted(int(bp["min_units"]) for bp in t.get("breakpoints", []))
                trait_bps[str(t["id"])] = bps
        except Exception:
            pass
    return champs, trait_bps, patch


def _estimate_opponent_power(
    *,
    level: int,
    unit_count: int,
    active_traits: dict[str, int],
    augments: Sequence[str],
    units: Sequence[dict[str, Any]],
    champs_meta: dict[str, dict[str, Any]],
    trait_bps: dict[str, list[int]],
) -> float:
    """Computes a comparable board combat power score from Player-View public state."""
    power = 0.0
    if units:
        for u in units:
            cid = str(u.get("champion_id") or u.get("cid") or "")
            star = max(1, min(3, int(u.get("star", 1))))
            items = u.get("items", []) or []
            cdef = champs_meta.get(cid)
            if cdef is not None:
                cost = float(cdef.get("cost", 1))
                hp_arr = cdef.get("stats", {}).get("hp", [650.0, 1170.0, 2106.0])
                hp_val = float(hp_arr[min(star - 1, len(hp_arr) - 1)])
                power += (hp_val / 450.0) + cost * (0.75 * star) + len(items) * 1.45
            else:
                power += 2.2 * star + len(items) * 1.45
    else:
        # When Auto-Scout records summary fields without individual unit coordinates
        power += unit_count * 2.75 + level * 1.15

    # Active trait synergy breakpoints
    for tr, cnt in active_traits.items():
        bps = trait_bps.get(tr)
        if bps:
            tiers_hit = sum(1 for b in bps if cnt >= b)
            power += tiers_hit * 1.85 + max(0, cnt - 1) * 0.35
        else:
            if cnt >= 2:
                power += 1.2 + (cnt - 2) * 0.55

    power += len(augments) * 1.6
    return round(power, 4)


# ---------------------------------------------------------------------------
# Multi-Source Discovery, External MetaTFT Adapter & Provenance Auditors
# ---------------------------------------------------------------------------


def discover_trajectory_files(
    sources: Sequence[str | Path],
    *,
    recursive_deploy_scan: bool = True,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Resolves `game_*.jsonl` trajectory files, optional `auto_scout_snapshots.jsonl`,
    and optional sibling `combat_truth_corpus.json` files.

    When `recursive_deploy_scan=True` and a parent artifact root (e.g. `data/m5_artifacts`)
    contains `deploy_*` subdirectories, automatically includes every `deploy_*` subdirectory's
    trajectories, `auto_scout_snapshots.jsonl`, and `combat_truth_corpus.json`.
    """
    traj_files: list[Path] = []
    corpus_files: list[Path] = []
    scout_files: list[Path] = []
    seen_traj: set[Path] = set()
    seen_corpus: set[Path] = set()
    seen_scout: set[Path] = set()

    def _scan_dir(d: Path, *, check_parent: bool) -> None:
        candidates = sorted(d.glob("game_*.jsonl"))
        sub_traj = d / "trajectories"
        if sub_traj.is_dir():
            candidates.extend(sorted(sub_traj.glob("game_*.jsonl")))
        for fp in candidates:
            rp = fp.resolve()
            if rp not in seen_traj:
                seen_traj.add(rp)
                traj_files.append(fp)

        scout_cands = [d / "auto_scout_snapshots.jsonl"]
        corpus_cands = [d / "combat_truth_corpus.json"]
        if check_parent:
            scout_cands.append(d.parent / "auto_scout_snapshots.jsonl")
            corpus_cands.append(d.parent / "combat_truth_corpus.json")

        for sp in scout_cands:
            if sp.is_file():
                rsp = sp.resolve()
                if rsp not in seen_scout:
                    seen_scout.add(rsp)
                    scout_files.append(sp)

        for cp in corpus_cands:
            if cp.is_file():
                rcp = cp.resolve()
                if rcp not in seen_corpus:
                    seen_corpus.add(rcp)
                    corpus_files.append(cp)

    for raw in sources:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if p.name == "auto_scout_snapshots.jsonl":
                rp = p.resolve()
                if rp not in seen_scout:
                    seen_scout.add(rp)
                    scout_files.append(p)
            elif p.suffix == ".jsonl":
                rp = p.resolve()
                if rp not in seen_traj:
                    seen_traj.add(rp)
                    traj_files.append(p)
            elif p.name == "combat_truth_corpus.json":
                rp = p.resolve()
                if rp not in seen_corpus:
                    seen_corpus.add(rp)
                    corpus_files.append(p)
        elif p.is_dir():
            _scan_dir(p, check_parent=True)
            if recursive_deploy_scan:
                for sub in sorted(p.glob("deploy_*")):
                    if sub.is_dir():
                        _scan_dir(sub, check_parent=False)
                for sub in sorted(p.glob("real_train/runs/*/deploy_*")):
                    if sub.is_dir():
                        _scan_dir(sub, check_parent=False)

    return sorted(traj_files), sorted(corpus_files), sorted(scout_files)


def inspect_and_ingest_metatft_positions(
    metatft_dir: Optional[str | Path],
    *,
    champs_meta: Optional[dict[str, dict[str, Any]]] = None,
    item_lookup: Optional[dict[str, str]] = None,
    position_samples_path: Optional[str | Path] = None,
    include_raw_matches: bool = True,
) -> dict[str, Any]:
    """Strictly read-only incremental check & deduplicated all-match ingestion of `data/metatft_positions/`.

    NEVER fabricates records. When the directory does not exist or has 0 real data files,
    returns honest `status="missing"` or `"empty_directory"` with `record_count=0, used=False`.

    Deduplicates strictly on `(match_uuid, stage_round, side)` across:
      1. `derived/boards.jsonl` (exported canonical boards)
      2. Optional `@pos-ingest` `position_samples.jsonl` (`is_external_metatft == True`)
      3. Incremental unexported `raw/*.json` (also extracts real Master/GM `me.gold`/`me.xp.level`/
         `me.health` roll-down distributions & enriches `self` boards with real `gold_tier`!)
      4. Fallback (`derived/combat_truth_corpus_metatft.json` or generic fixture files)
    Transparently filters and logs `champion_id == null` / non-S19 units.
    """
    empty_base: dict[str, Any] = {
        "path": str(metatft_dir) if metatft_dir is not None else None,
        "status": "not_configured",
        "used": False,
        "canonical_mode": "none",
        "canonical_source_file": None,
        "file_count": 0,
        "derived_board_files": 0,
        "derived_combat_truth_files": 0,
        "raw_match_files": 0,
        "raw_econ_matches_analyzed": 0,
        "ignored_metadata_files": 0,
        "matches_count": 0,
        "record_count": 0,
        "boards_from_derived": 0,
        "boards_from_position_samples": 0,
        "boards_from_raw_incremental": 0,
        "duplicate_boards_skipped": 0,
        "boards_self": 0,
        "boards_opponent": 0,
        "non_pvp_skipped": 0,
        "empty_mapped_boards_skipped": 0,
        "total_units_seen": 0,
        "mapped_champion_units": 0,
        "unmapped_champion_units": 0,
        "mapped_unit_ratio": 0.0,
        "top_unmapped_champions": [],
        "regions": {},
        "recorder_tiers": {},
        "stage_cost_benchmarks": {},
        "rolldown_counts": {},
        "rounds_observed": {},
        "rolldown_benchmark": {},
        "files": [],
        "records": [],
    }
    if metatft_dir is None:
        return empty_base

    root = Path(metatft_dir)
    if not root.exists() or not root.is_dir():
        return {**empty_base, "path": str(root), "status": "missing"}

    derived_boards_fp = root / "derived" / "boards.jsonl"
    derived_ct_fp = root / "derived" / "combat_truth_corpus_metatft.json"

    derived_board_files = 0
    derived_combat_truth_files = 0
    raw_file_paths: list[Path] = []
    ignored_metadata_files = 0
    generic_data_files: list[Path] = []

    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        try:
            rel_parts = fp.relative_to(root).parts
        except ValueError:
            rel_parts = fp.parts
        if any(part.lower() in _METATFT_IGNORED_SUBDIRS for part in rel_parts[:-1]):
            ignored_metadata_files += 1
            continue
        if fp.name.lower() in _METATFT_METADATA_FILENAMES or fp.suffix.lower() not in (".json", ".jsonl", ".ndjson"):
            if fp.suffix.lower() in (".json", ".jsonl", ".ndjson"):
                ignored_metadata_files += 1
            continue
        if fp.stat().st_size == 0:
            continue
        if len(rel_parts) >= 2 and rel_parts[0].lower() == "raw":
            raw_file_paths.append(fp)
            continue
        if fp.resolve() == derived_boards_fp.resolve():
            derived_board_files += 1
            continue
        if fp.resolve() == derived_ct_fp.resolve():
            derived_combat_truth_files += 1
            continue
        generic_data_files.append(fp)

    raw_match_files = len(raw_file_paths)
    has_derived_boards = derived_boards_fp.is_file() and derived_boards_fp.stat().st_size > 0
    has_derived_ct = derived_ct_fp.is_file() and derived_ct_fp.stat().st_size > 0
    pos_samples_fp: Optional[Path] = None
    if position_samples_path is not None:
        psp = Path(position_samples_path)
        if psp.is_dir():
            psp = psp / "position_samples.jsonl"
        if psp.is_file() and psp.stat().st_size > 0:
            pos_samples_fp = psp

    if not has_derived_boards and not has_derived_ct and not raw_file_paths and not generic_data_files and pos_samples_fp is None:
        return {
            **empty_base,
            "path": str(root),
            "status": "empty_directory",
            "raw_match_files": raw_match_files,
            "ignored_metadata_files": ignored_metadata_files,
        }

    champ_lookup = _build_metatft_champ_lookup(champs_meta)
    resolved_item_lookup = item_lookup or {}

    parsed_records: list[dict[str, Any]] = []
    ingested_files: list[dict[str, Any]] = []
    seen_board_keys: set[tuple[str, str, str]] = set()
    match_uuids: set[str] = set()
    regions_cnt: Counter[str] = Counter()
    tiers_cnt: Counter[str] = Counter()
    boards_from_derived = 0
    boards_from_position_samples = 0
    boards_from_raw_incremental = 0
    duplicate_boards_skipped = 0
    boards_self = 0
    boards_opponent = 0
    non_pvp_skipped = 0
    empty_mapped_boards_skipped = 0
    total_units_seen = 0
    mapped_champion_units = 0
    unmapped_champion_units = 0
    unmapped_names_counter: Counter[str] = Counter()
    mt_stage_costs: dict[str, Counter[int]] = defaultdict(Counter)
    mt_stage_boards: Counter[str] = Counter()
    mt_stage_dup_boards: Counter[str] = Counter()
    mt_sr_costs: dict[str, Counter[int]] = defaultdict(Counter)
    mt_sr_boards: Counter[str] = Counter()
    mt_sr_dup_boards: Counter[str] = Counter()
    mt_self_levels_by_stage: dict[str, list[int]] = defaultdict(list)
    mt_self_levels_by_sr: dict[str, list[int]] = defaultdict(list)

    # Pass 0: Stream valid `raw/*.json` once (1 file at a time, low RAM) for real Master/GM
    # `me.gold`/`me.xp.level`/`me.health` roll-down distributions & track PVP board keys for
    # lazy Pass 3 extraction (only re-reading files with boards missing after Pass 1 & Pass 2).
    raw_self_econ: dict[tuple[str, str], tuple[int, int, int, int]] = {}  # (uuid, sr) -> (gold, gt, lvl, hp)
    raw_rolldown_counts: Counter[str] = Counter()
    raw_rounds_observed: Counter[str] = Counter()
    raw_gold_by_sr: dict[str, list[int]] = defaultdict(list)
    raw_lvl_by_sr: dict[str, list[int]] = defaultdict(list)
    raw_file_meta: list[tuple[Path, str, str, str, list[tuple[str, str]]]] = []
    raw_econ_matches_analyzed = 0

    if include_raw_matches and raw_file_paths:
        for rfp in raw_file_paths:
            try:
                payload = json.loads(rfp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            sd = payload.get("stage_data")
            if isinstance(sd, str):
                try:
                    sd = json.loads(sd)
                except Exception:
                    continue
            if not isinstance(sd, list) or not sd:
                continue
            match_uuid = rfp.stem or str(payload.get("uuid") or payload.get("match_id") or "")
            region = str(payload.get("server") or payload.get("region") or "external").lower()
            tier = str(payload.get("summoner_tier") or "").upper()
            file_board_keys: list[tuple[str, str]] = []
            raw_econ_matches_analyzed += 1

            prev_econ: Optional[tuple[int, int]] = None  # (gold, lvl)
            for st in sd:
                if not isinstance(st, dict):
                    continue
                rt = (st.get("match_info") or {}).get("round_type") or {}
                if not isinstance(rt, dict) or str(rt.get("type", "")).upper() != "PVP":
                    continue
                sr_raw = str(rt.get("stage") or "")
                if "-" not in sr_raw:
                    continue
                st_n, rn_n = _parse_stage_round(sr_raw)
                sr_norm = f"{st_n}-{rn_n}"
                board_d = st.get("board") if isinstance(st.get("board"), dict) else {}
                for pieces_key, side_label in (("board_pieces", "self"), ("opponent_board_pieces", "opponent")):
                    pieces = board_d.get(pieces_key)
                    if isinstance(pieces, dict) and pieces:
                        file_board_keys.append((sr_norm, side_label))
                me = st.get("me") or {}
                if not isinstance(me, dict):
                    continue
                try:
                    gold = int(float(me.get("gold", 0) or 0))
                except (TypeError, ValueError):
                    gold = 0
                try:
                    hp = int(float(me.get("health", 50) or 50))
                except (TypeError, ValueError):
                    hp = 50
                xp_d = me.get("xp") if isinstance(me.get("xp"), dict) else {}
                try:
                    lvl = max(1, min(10, int(xp_d.get("level", 1) or 1)))
                except (TypeError, ValueError):
                    lvl = 1
                gt = min(6, max(0, gold // 10))
                if match_uuid:
                    raw_self_econ[(match_uuid, sr_norm)] = (gold, gt, lvl, hp)
                if st_n >= 2:
                    raw_rounds_observed[sr_norm] += 1
                    raw_gold_by_sr[sr_norm].append(gold)
                    raw_lvl_by_sr[sr_norm].append(lvl)
                    if prev_econ is not None:
                        pgold, plvl = prev_econ
                        gdrop = pgold - gold
                        lgain = max(0, lvl - plvl)
                        if gdrop >= 18 and (lgain == 0 or gdrop >= 30):
                            raw_rolldown_counts[sr_norm] += 1
                prev_econ = (gold, lvl)
            raw_file_meta.append((rfp, match_uuid, region, tier, file_board_keys))

    def _extract_mapped_units(raw_units: Any) -> tuple[list[dict[str, Any]], int]:
        nonlocal total_units_seen, mapped_champion_units, unmapped_champion_units
        mapped_out: list[dict[str, Any]] = []
        raw_total = 0
        if not isinstance(raw_units, list):
            return mapped_out, 0
        for u in raw_units:
            if not isinstance(u, dict):
                continue
            raw_total += 1
            total_units_seen += 1
            # Explicit null check: NEVER coerce `champion_id: null` into `"None"` or fake ID!
            if "champion_id" in u:
                raw_cid = u.get("champion_id")
            else:
                raw_cid = u.get("cid") or u.get("character_id") or u.get("champion") or u.get("unit")
            if raw_cid is None or str(raw_cid).strip() == "":
                unmapped_champion_units += 1
                mname = str(u.get("metatft_name") or u.get("name") or "UNKNOWN_NULL")
                unmapped_names_counter[mname] += 1
                continue
            cid = str(raw_cid).strip()
            if champs_meta and cid not in champs_meta:
                unmapped_champion_units += 1
                unmapped_names_counter[cid] += 1
                continue
            mapped_champion_units += 1
            norm_u: dict[str, Any] = {
                "champion_id": cid,
                "star": int(u.get("star", u.get("tier", 1)) or 1),
                "items": [str(it) for it in (u.get("items") or u.get("itemNames") or []) if it is not None],
            }
            if "row" in u and "col" in u and u["row"] is not None and u["col"] is not None:
                norm_u["row"] = int(u["row"])
                norm_u["col"] = int(u["col"])
            elif "tile_id" in u and u["tile_id"] is not None:
                norm_u["tile_id"] = u["tile_id"]
            elif "tile" in u and u["tile"] is not None:
                norm_u["tile_id"] = u["tile"]
            if "is_player_local_coords" in u:
                norm_u["is_player_local_coords"] = bool(u["is_player_local_coords"])
            mapped_out.append(norm_u)
        return mapped_out, raw_total

    def _register_board(
        *,
        match_uuid: str,
        side: str,
        sr: str,
        stage: int,
        rnd: int,
        lvl: int,
        hp_val: int,
        gold_tier: int,
        active_traits: dict[str, int],
        augments: list[str],
        units: list[dict[str, Any]],
        region: str,
        tier: str,
        src_file: Path,
        idx: int,
        origin: str,
    ) -> Optional[dict[str, Any]]:
        nonlocal boards_self, boards_opponent, duplicate_boards_skipped
        nonlocal boards_from_derived, boards_from_position_samples, boards_from_raw_incremental
        dedup_k = (match_uuid, sr, side) if match_uuid else None
        if dedup_k is not None:
            if dedup_k in seen_board_keys:
                duplicate_boards_skipped += 1
                return None
            seen_board_keys.add(dedup_k)

        # Enrich `self` board with real `raw/*.json` gold_tier / hp / level if available
        if side == "self" and match_uuid and (match_uuid, sr) in raw_self_econ:
            _, r_gt, r_lvl, r_hp = raw_self_econ[(match_uuid, sr)]
            gold_tier = r_gt
            hp_val = r_hp
            if r_lvl > 0:
                lvl = r_lvl

        if side == "self":
            boards_self += 1
            mt_self_levels_by_stage[_stage_bucket(stage)].append(lvl)
            if sr in ("3-2", "4-1", "4-2", "4-3", "5-1"):
                mt_self_levels_by_sr[sr].append(lvl)
        else:
            boards_opponent += 1

        if origin == "derived":
            boards_from_derived += 1
        elif origin == "position_samples":
            boards_from_position_samples += 1
        elif origin == "raw_incremental":
            boards_from_raw_incremental += 1

        if match_uuid:
            match_uuids.add(match_uuid)
        if region:
            regions_cnt[region.lower()] += 1
        if tier:
            tiers_cnt[tier.upper()] += 1

        sb = _stage_bucket(stage)
        mt_stage_boards[sb] += 1
        cids = [u["champion_id"] for u in units]
        is_dup = len(cids) != len(set(cids))
        if is_dup:
            mt_stage_dup_boards[sb] += 1
        if sr in ("3-2", "4-1", "4-2", "4-3", "5-1"):
            mt_sr_boards[sr] += 1
            if is_dup:
                mt_sr_dup_boards[sr] += 1
        for u in units:
            cdef = (champs_meta or {}).get(u["champion_id"])
            cost = int(cdef.get("cost", 1)) if cdef else 1
            cost = max(1, min(5, cost))
            mt_stage_costs[sb][cost] += 1
            if sr in ("3-2", "4-1", "4-2", "4-3", "5-1"):
                mt_sr_costs[sr][cost] += 1

        rec_out = {
            "source_file": str(src_file),
            "record_index": idx,
            "match_uuid": match_uuid or f"{src_file.name}:{idx}",
            "side": side,
            "stage": stage,
            "round_num": rnd,
            "stage_round": sr,
            "level": lvl,
            "hp": hp_val,
            "gold_tier": gold_tier,
            "active_traits": active_traits,
            "augments": augments,
            "units": units,
        }
        parsed_records.append(rec_out)
        return rec_out

    def _coerce_board_record(
        raw_rec: Any,
        src_file: Path,
        idx: int,
        *,
        origin: str = "derived",
    ) -> Optional[dict[str, Any]]:
        nonlocal non_pvp_skipped, empty_mapped_boards_skipped
        if not isinstance(raw_rec, dict):
            return None
        rtype = raw_rec.get("round_type")
        if rtype is not None and str(rtype).upper() != "PVP":
            non_pvp_skipped += 1
            return None

        sr = str(raw_rec.get("stage_round") or "")
        if not sr:
            st_val = int(raw_rec.get("stage", 4) or 4)
            rn_val = int(raw_rec.get("round_num", raw_rec.get("round", 2)) or 2)
            sr = f"{st_val}-{rn_val}"
        stage, rnd = _parse_stage_round(sr)
        sr_norm = f"{stage}-{rnd}"
        side = str(raw_rec.get("side") or "opponent").lower()
        if side not in ("self", "opponent"):
            side = "self" if side == "blue" else "opponent"
        match_uuid = str(raw_rec.get("uuid") or raw_rec.get("game_id") or "")
        # Skip early before unit-counting if this exact (match_uuid, sr, side) was already ingested
        if match_uuid and (match_uuid, sr_norm, side) in seen_board_keys:
            nonlocal duplicate_boards_skipped
            duplicate_boards_skipped += 1
            return None

        raw_units = (
            raw_rec.get("units")
            or raw_rec.get("board")
            or raw_rec.get("board_units")
            or raw_rec.get("champions")
            or []
        )
        units, raw_unit_total = _extract_mapped_units(raw_units)
        if not units:
            if raw_unit_total > 0:
                empty_mapped_boards_skipped += 1
            return None

        if side == "self" and raw_rec.get("recorder_level") is not None:
            lvl = max(1, min(10, int(raw_rec["recorder_level"])))
        elif raw_rec.get("level") is not None or raw_rec.get("board_level") is not None:
            lvl = max(1, min(10, int(raw_rec.get("level", raw_rec.get("board_level")))))
        else:
            lvl = max(1, min(10, raw_unit_total))

        hp_val = (
            int(raw_rec["recorder_hp"])
            if side == "self" and raw_rec.get("recorder_hp") is not None
            else int(raw_rec.get("hp", 50) or 50)
        )
        raw_traits = raw_rec.get("active_traits") or raw_rec.get("traits") or {}
        active_traits: dict[str, int] = {}
        if isinstance(raw_traits, dict):
            active_traits = {str(k): int(v) for k, v in raw_traits.items() if int(v) > 0}
        elif isinstance(raw_traits, list):
            for t in raw_traits:
                if isinstance(t, dict) and t.get("name"):
                    cnt = int(t.get("num_units", t.get("count", 1)) or 1)
                    if cnt > 0:
                        active_traits[str(t["name"])] = cnt

        return _register_board(
            match_uuid=match_uuid,
            side=side,
            sr=sr_norm,
            stage=stage,
            rnd=rnd,
            lvl=lvl,
            hp_val=hp_val,
            gold_tier=int(raw_rec.get("gold_tier", 2) or 2),
            active_traits=active_traits,
            augments=[str(a) for a in (raw_rec.get("augments") or [])],
            units=units,
            region=str(raw_rec.get("region") or ""),
            tier=str(raw_rec.get("recorder_tier") or ""),
            src_file=src_file,
            idx=idx,
            origin=origin,
        )

    modes_used: list[str] = []

    # Pass 1: Canonical `derived/boards.jsonl`
    if has_derived_boards:
        file_records = 0
        try:
            with derived_boards_fp.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        continue
                    if _coerce_board_record(obj, derived_boards_fp, idx, origin="derived") is not None:
                        file_records += 1
        except Exception:
            pass
        if file_records > 0:
            modes_used.append("derived_boards_jsonl")
            ingested_files.append(
                {
                    "path": str(derived_boards_fp),
                    "size_bytes": derived_boards_fp.stat().st_size,
                    "sha256": _file_sha256(derived_boards_fp),
                    "records_parsed": file_records,
                }
            )

    # Pass 2: Pre-normalized `@pos-ingest` `position_samples.jsonl` (`is_external_metatft=True`, deduplicated)
    if pos_samples_fp is not None:
        ps_records = 0
        try:
            with pos_samples_fp.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    s = line.strip()
                    if not s or '"is_external_metatft": true' not in s:
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        continue
                    if not obj.get("is_external_metatft"):
                        continue
                    rtype = obj.get("round_type")
                    if rtype is not None and str(rtype).upper() != "PVP":
                        non_pvp_skipped += 1
                        continue
                    sr = str(obj.get("stage_round") or f"{obj.get('stage', 4)}-{obj.get('round_num', 1)}")
                    stage, rnd = _parse_stage_round(sr)
                    sr_norm = f"{stage}-{rnd}"
                    side = str(obj.get("side") or "opponent").lower()
                    if side not in ("self", "opponent"):
                        side = "self" if side == "blue" else "opponent"
                    match_uuid = str(obj.get("game_id") or "")
                    if match_uuid and (match_uuid, sr_norm, side) in seen_board_keys:
                        duplicate_boards_skipped += 1
                        continue
                    units, _ = _extract_mapped_units(obj.get("units") or [])
                    extra_unmapped = max(0, int(obj.get("unmapped_unit_count", 0) or 0))
                    if extra_unmapped > 0:
                        total_units_seen += extra_unmapped
                        unmapped_champion_units += extra_unmapped
                    if not units:
                        empty_mapped_boards_skipped += 1
                        continue
                    meta_d = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
                    outcome_d = obj.get("combat_outcome") if isinstance(obj.get("combat_outcome"), dict) else {}
                    hp_val = int(outcome_d.get("self_remaining_hp") or 50)
                    lvl = max(1, min(10, int(obj.get("board_level") or len(units))))
                    res_rec = _register_board(
                        match_uuid=match_uuid,
                        side=side,
                        sr=sr_norm,
                        stage=stage,
                        rnd=rnd,
                        lvl=lvl,
                        hp_val=hp_val,
                        gold_tier=2,
                        active_traits={},
                        augments=[],
                        units=units,
                        region=str(meta_d.get("region") or ""),
                        tier=str(meta_d.get("recorder_tier") or ""),
                        src_file=pos_samples_fp,
                        idx=idx,
                        origin="position_samples",
                    )
                    if res_rec is not None:
                        ps_records += 1
        except Exception:
            pass
        if ps_records > 0:
            modes_used.append("position_samples_jsonl")
            ingested_files.append(
                {
                    "path": str(pos_samples_fp),
                    "size_bytes": pos_samples_fp.stat().st_size,
                    "sha256": _file_sha256(pos_samples_fp),
                    "records_parsed": ps_records,
                }
            )

    # Pass 3: Unexported `raw/*.json` matches not yet covered by Pass 1 or Pass 2 (lazy streaming)
    raw_files_contributed = 0
    if include_raw_matches and raw_file_meta:
        for rfp, match_uuid, region, tier, expected_keys in raw_file_meta:
            if not expected_keys:
                continue
            if match_uuid and all(
                (match_uuid, sr_k, side_k) in seen_board_keys for sr_k, side_k in expected_keys
            ):
                duplicate_boards_skipped += len(expected_keys)
                continue
            try:
                payload = json.loads(rfp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            sd = payload.get("stage_data")
            if isinstance(sd, str):
                try:
                    sd = json.loads(sd)
                except Exception:
                    continue
            if not isinstance(sd, list) or not sd:
                continue
            rfp_records = 0
            for st_idx, st in enumerate(sd):
                if not isinstance(st, dict):
                    continue
                rt = (st.get("match_info") or {}).get("round_type") or {}
                if not isinstance(rt, dict) or str(rt.get("type", "")).upper() != "PVP":
                    continue
                sr_raw = str(rt.get("stage") or "")
                if "-" not in sr_raw:
                    continue
                stage, rnd = _parse_stage_round(sr_raw)
                sr_norm = f"{stage}-{rnd}"
                board_d = st.get("board") if isinstance(st.get("board"), dict) else {}
                me = st.get("me") if isinstance(st.get("me"), dict) else {}
                xp_d = me.get("xp") if isinstance(me.get("xp"), dict) else {}
                for pieces_key, side_label in (("board_pieces", "self"), ("opponent_board_pieces", "opponent")):
                    if match_uuid and (match_uuid, sr_norm, side_label) in seen_board_keys:
                        duplicate_boards_skipped += 1
                        continue
                    pieces = board_d.get(pieces_key)
                    if not isinstance(pieces, dict) or not pieces:
                        continue
                    mapped_units: list[dict[str, Any]] = []
                    raw_u_cnt = 0
                    for cell_k, u in pieces.items():
                        if not isinstance(u, dict):
                            continue
                        rc = _metatft_cell_to_local_rc(cell_k)
                        if rc is None:
                            continue
                        raw_u_cnt += 1
                        total_units_seen += 1
                        cid = _map_metatft_champ_name(u.get("name"), champ_lookup, champs_meta)
                        if cid is None:
                            unmapped_champion_units += 1
                            unmapped_names_counter[str(u.get("name") or "UNKNOWN_NULL")] += 1
                            continue
                        mapped_champion_units += 1
                        raw_its = [u.get(k) for k in ("item_1", "item_2", "item_3") if u.get(k)]
                        mapped_its = [
                            mit
                            for raw_it in raw_its
                            for mit in (_map_metatft_item_name(raw_it, resolved_item_lookup),)
                            if mit is not None
                        ]
                        try:
                            star_v = max(1, min(3, int(u.get("level", 1) or 1)))
                        except (TypeError, ValueError):
                            star_v = 1
                        mapped_units.append(
                            {
                                "champion_id": cid,
                                "star": star_v,
                                "row": rc[0],
                                "col": rc[1],
                                "items": mapped_its,
                                "is_player_local_coords": True,
                            }
                        )
                    if not mapped_units:
                        if raw_u_cnt > 0:
                            empty_mapped_boards_skipped += 1
                        continue
                    if side_label == "self" and xp_d.get("level") is not None:
                        try:
                            lvl = max(1, min(10, int(xp_d["level"])))
                        except (TypeError, ValueError):
                            lvl = max(1, min(10, raw_u_cnt))
                    else:
                        lvl = max(1, min(10, raw_u_cnt))
                    try:
                        hp_val = int(float(me.get("health", 50) or 50)) if side_label == "self" else 50
                    except (TypeError, ValueError):
                        hp_val = 50
                    res_rec = _register_board(
                        match_uuid=match_uuid,
                        side=side_label,
                        sr=sr_norm,
                        stage=stage,
                        rnd=rnd,
                        lvl=lvl,
                        hp_val=hp_val,
                        gold_tier=2,
                        active_traits={},
                        augments=[],
                        units=mapped_units,
                        region=region,
                        tier=tier,
                        src_file=rfp,
                        idx=st_idx * 2 + (0 if side_label == "self" else 1),
                        origin="raw_incremental",
                    )
                    if res_rec is not None:
                        rfp_records += 1
            if rfp_records > 0:
                raw_files_contributed += 1
        if raw_files_contributed > 0:
            modes_used.append("raw_matches_incremental")

    # Pass 4: Fallback if Passes 1–3 produced 0 records
    if not parsed_records:
        fallback_files = [derived_ct_fp] if has_derived_ct else list(generic_data_files)
        fb_mode = "derived_combat_truth_json" if has_derived_ct else "generic_files"
        for fp in fallback_files:
            file_records = 0
            try:
                if fp.suffix.lower() in (".jsonl", ".ndjson"):
                    with fp.open("r", encoding="utf-8") as fh:
                        for idx, line in enumerate(fh):
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                obj = json.loads(s)
                            except Exception:
                                continue
                            if _coerce_board_record(obj, fp, idx, origin="derived") is not None:
                                file_records += 1
                else:
                    payload = json.loads(fp.read_text(encoding="utf-8"))
                    if fb_mode == "derived_combat_truth_json" and isinstance(payload, dict) and "combats" in payload:
                        for idx, c in enumerate(payload.get("combats", [])):
                            if not isinstance(c, dict):
                                continue
                            sr = str(c.get("stage_round", f"{c.get('stage', 4)}-1"))
                            for side_key, side_lbl in (("blue", "self"), ("red", "opponent")):
                                side_d = (c.get("matchup", {}) or {}).get(side_key, {}) or {}
                                synth_rec = {
                                    "uuid": c.get("combat_id", f"ct_{idx}"),
                                    "stage_round": sr,
                                    "stage": c.get("stage", _parse_stage_round(sr)[0]),
                                    "round_type": "PVP",
                                    "side": side_lbl,
                                    "units": side_d.get("units", []),
                                    "augments": side_d.get("augments", []),
                                }
                                if _coerce_board_record(synth_rec, fp, idx * 2 + (0 if side_lbl == "self" else 1), origin="derived") is not None:
                                    file_records += 1
                    else:
                        if isinstance(payload, list):
                            items = payload
                        elif isinstance(payload, dict):
                            items = (
                                payload.get("records")
                                or payload.get("samples")
                                or payload.get("positions")
                                or payload.get("boards")
                                or ([payload] if (payload.get("units") or payload.get("board")) else [])
                            )
                        else:
                            items = []
                        for idx, obj in enumerate(items):
                            if _coerce_board_record(obj, fp, idx, origin="derived") is not None:
                                file_records += 1
            except Exception:
                continue
            if file_records > 0:
                modes_used.append(fb_mode)
                ingested_files.append(
                    {
                        "path": str(fp),
                        "size_bytes": fp.stat().st_size,
                        "sha256": _file_sha256(fp),
                        "records_parsed": file_records,
                    }
                )

    stage_cost_benchmarks: dict[str, dict[str, Any]] = {}
    for sb in _STAGE_BUCKETS:
        if mt_stage_boards[sb] > 0:
            s_stats = _summarize_unit_costs(mt_stage_costs[sb], mt_stage_dup_boards[sb], mt_stage_boards[sb])
            if mt_self_levels_by_stage[sb]:
                s_stats["mean_self_level"] = round(statistics.fmean(mt_self_levels_by_stage[sb]), 3)
            stage_cost_benchmarks[sb] = s_stats
    for sr in ("3-2", "4-1", "4-2", "4-3", "5-1"):
        if mt_sr_boards[sr] > 0:
            sr_stats = _summarize_unit_costs(mt_sr_costs[sr], mt_sr_dup_boards[sr], mt_sr_boards[sr])
            if mt_self_levels_by_sr[sr]:
                sr_stats["mean_self_level"] = round(statistics.fmean(mt_self_levels_by_sr[sr]), 3)
            stage_cost_benchmarks[sr] = sr_stats

    rolldown_benchmark: dict[str, Any] = {}
    if raw_econ_matches_analyzed > 0:
        by_rd_round: dict[str, dict[str, Any]] = {}
        for sr in ("2-1", "2-5", "3-2", "3-5", "4-1", "4-2", "4-3", "4-5", "5-1", "5-2", "6-1"):
            n_obs = raw_rounds_observed.get(sr, 0)
            if n_obs > 0:
                by_rd_round[sr] = {
                    "samples": n_obs,
                    "mean_level": round(statistics.fmean(raw_lvl_by_sr[sr]), 3),
                    "mean_gold": round(statistics.fmean(raw_gold_by_sr[sr]), 2),
                    "rolldowns": raw_rolldown_counts.get(sr, 0),
                    "rolldown_rate": round(raw_rolldown_counts.get(sr, 0) / n_obs, 4),
                }
        rolldown_benchmark = {
            "raw_econ_matches_analyzed": raw_econ_matches_analyzed,
            "total_rolldowns": sum(raw_rolldown_counts.values()),
            "peak_rolldown_rounds": [sr for sr, _ in raw_rolldown_counts.most_common(6)],
            "by_round": by_rd_round,
        }

    total_files_ingested = len(ingested_files) + raw_files_contributed
    canonical_mode = "+".join(dict.fromkeys(modes_used)) if modes_used else "none"
    return {
        "path": str(root),
        "status": "ingested" if parsed_records else "empty_directory",
        "used": len(parsed_records) > 0,
        "canonical_mode": canonical_mode,
        "canonical_source_file": ingested_files[0]["path"] if ingested_files else (str(raw_file_paths[0]) if raw_files_contributed else None),
        "file_count": total_files_ingested,
        "derived_board_files": derived_board_files,
        "derived_combat_truth_files": derived_combat_truth_files,
        "raw_match_files": raw_match_files,
        "raw_files_contributed": raw_files_contributed,
        "raw_econ_matches_analyzed": raw_econ_matches_analyzed,
        "ignored_metadata_files": ignored_metadata_files,
        "matches_count": len(match_uuids) if match_uuids else (1 if parsed_records else 0),
        "record_count": len(parsed_records),
        "boards_from_derived": boards_from_derived,
        "boards_from_position_samples": boards_from_position_samples,
        "boards_from_raw_incremental": boards_from_raw_incremental,
        "duplicate_boards_skipped": duplicate_boards_skipped,
        "boards_self": boards_self,
        "boards_opponent": boards_opponent,
        "non_pvp_skipped": non_pvp_skipped,
        "empty_mapped_boards_skipped": empty_mapped_boards_skipped,
        "total_units_seen": total_units_seen,
        "mapped_champion_units": mapped_champion_units,
        "unmapped_champion_units": unmapped_champion_units,
        "mapped_unit_ratio": round(mapped_champion_units / max(1, total_units_seen), 4),
        "top_unmapped_champions": [
            {"metatft_name": k, "count": v} for k, v in unmapped_names_counter.most_common(12)
        ],
        "regions": dict(regions_cnt),
        "recorder_tiers": dict(tiers_cnt),
        "stage_cost_benchmarks": stage_cost_benchmarks,
        "rolldown_counts": dict(raw_rolldown_counts),
        "rounds_observed": dict(raw_rounds_observed),
        "rolldown_benchmark": rolldown_benchmark,
        "files": ingested_files,
        "records": parsed_records,
    }


def load_position_priors_for_calibration(
    priors_path: Optional[str | Path],
) -> dict[str, Any]:
    """Schema-tolerant loader for `@pos-ingest`'s `position_priors_by_stage.json`."""
    if priors_path is None:
        return {"used": False, "path": None, "status": "not_provided"}

    p = Path(priors_path)
    if p.is_dir():
        p = p / "position_priors_by_stage.json"
    if not p.is_file():
        return {"used": False, "path": str(p), "status": "missing"}

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"used": False, "path": str(p), "status": f"parse_error:{exc}"}

    if not isinstance(raw, dict):
        return {"used": False, "path": str(p), "status": "invalid_root_type"}

    # Optional sibling ingest_manifest.json for exact provenance counts
    manifest_info: dict[str, Any] = {}
    manifest_p = p.parent / "ingest_manifest.json"
    if manifest_p.is_file():
        try:
            manifest_info = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            manifest_info = {}

    overall = (
        raw.get("overall")
        or raw.get("global")
        or raw.get("summary")
        or raw.get("positioning_habits")
        or raw
    )
    if not isinstance(overall, dict):
        overall = {}

    def _pick_float(d: dict[str, Any], keys: Sequence[str]) -> Optional[float]:
        for k in keys:
            v = d.get(k)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                return float(v)
        return None

    def _pick_int(d: dict[str, Any], keys: Sequence[str]) -> Optional[int]:
        for k in keys:
            v = d.get(k)
            if isinstance(v, (int, float)):
                return int(v)
        return None

    raw_stages = (
        raw.get("by_stage")
        or raw.get("stages")
        or raw.get("stage_priors")
        or raw.get("stage_buckets")
        or {}
    )
    by_stage: dict[str, dict[str, Any]] = {}
    if isinstance(raw_stages, dict):
        for sk, sv in raw_stages.items():
            if not isinstance(sv, dict):
                continue
            by_stage[str(sk)] = {
                "samples": _pick_int(sv, ("samples", "boards_analyzed", "count", "num_samples")) or 0,
                "frontline_row_rate": _pick_float(
                    sv, ("frontline_row_rate", "frontline_ratio", "mean_frontline_ratio")
                ),
                "backline_corner_carry_rate": _pick_float(
                    sv,
                    (
                        "backline_corner_carry_rate",
                        "backline_corner_occupancy",
                        "mean_backline_corner_occupancy",
                        "corner_carry_rate",
                    ),
                ),
                "solo_frontline_rate": _pick_float(sv, ("solo_frontline_rate",)),
                "clump_index": _pick_float(sv, ("clump_index", "clump_score", "mean_clump_score")),
                "left_vs_right_bias": _pick_float(
                    sv, ("left_vs_right_bias", "mirror_side_bias", "mean_mirror_side")
                ),
            }

    role_priors = (
        raw.get("by_role")
        or raw.get("role_tile_priors")
        or raw.get("role_heatmaps")
        or raw.get("role_priors")
        or {}
    )
    carry_priors = raw.get("carry_priors") or raw.get("carry_tile_heatmap") or {}
    tank_priors = raw.get("tank_priors") or {}
    trait_priors = raw.get("trait_priors") or raw.get("trait_heatmaps") or {}
    by_provenance = raw.get("by_provenance") if isinstance(raw.get("by_provenance"), dict) else {}
    g5_alignment = raw.get("g5_alignment_summary") if isinstance(raw.get("g5_alignment_summary"), dict) else {}

    total_samples = (
        _pick_int(overall, ("total_samples", "samples", "boards_analyzed", "num_samples"))
        or _pick_int(raw, ("total_samples", "samples", "boards_analyzed", "num_samples"))
        or _pick_int(manifest_info, ("total_samples", "normalized_records", "deduplicated_records"))
        or sum(v.get("samples", 0) for v in by_stage.values())
    )

    metatft_reported = (
        _pick_int(raw, ("metatft_records", "metatft_positions_count"))
        or _pick_int(manifest_info, ("metatft_records", "metatft_positions_count"))
        or 0
    )

    return {
        "used": True,
        "status": "loaded",
        "path": str(p),
        "sha256": _file_sha256(p),
        "samples": int(total_samples),
        "frontline_row_rate": _pick_float(
            overall, ("frontline_row_rate", "frontline_ratio", "mean_frontline_ratio")
        ),
        "backline_corner_carry_rate": _pick_float(
            overall,
            (
                "backline_corner_carry_rate",
                "backline_corner_occupancy",
                "mean_backline_corner_occupancy",
                "corner_carry_rate",
            ),
        ),
        "solo_frontline_rate": _pick_float(overall, ("solo_frontline_rate",)),
        "clump_index": _pick_float(overall, ("clump_index", "clump_score", "mean_clump_score")),
        "left_vs_right_bias": _pick_float(
            overall, ("left_vs_right_bias", "mirror_side_bias", "mean_mirror_side")
        ),
        "by_stage": by_stage,
        "role_tile_priors": {
            "by_role": role_priors if isinstance(role_priors, dict) else {},
            "carry_summary_keys": sorted(carry_priors.keys())[:10] if isinstance(carry_priors, dict) else [],
            "tank_summary_keys": sorted(tank_priors.keys())[:10] if isinstance(tank_priors, dict) else [],
            "trait_summary_keys": sorted(trait_priors.keys())[:10] if isinstance(trait_priors, dict) else [],
        },
        "by_provenance": by_provenance,
        "g5_alignment_summary": g5_alignment,
        "g5_calibrated_config_sha256": raw.get("g5_calibrated_config_sha256"),
        "metatft_positions_status_reported": raw.get("metatft_positions_status"),
        "metatft_records_reported": int(metatft_reported),
        "manifest_path": str(manifest_p) if manifest_p.is_file() else None,
    }


def audit_ranked_ladder_provenance(
    search_dirs: Sequence[str | Path],
) -> dict[str, Any]:
    """Audits any `ranked_ladder_report.json` files to enforce ladder-type honesty.

    Detects hardcoded `Challenger_NPC_*` players from `autotft_bridge.dual_brain_runner`
    and explicitly classifies them as `ladder_type="local_simulated_50_npc"` (`is_real_server_ladder=False`).
    """
    ladder_files: list[Path] = []
    seen: set[Path] = set()
    for raw in search_dirs:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file() and p.name == "ranked_ladder_report.json":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                ladder_files.append(p)
        elif p.is_dir():
            cands = [p / "ranked_ladder_report.json"]
            for sub in sorted(p.glob("deploy_*")):
                if sub.is_dir():
                    cands.append(sub / "ranked_ladder_report.json")
            for sub in sorted(p.glob("real_train/runs/*/deploy_*")):
                if sub.is_dir():
                    cands.append(sub / "ranked_ladder_report.json")
            for lf in cands:
                if lf.is_file():
                    rlf = lf.resolve()
                    if rlf not in seen:
                        seen.add(rlf)
                        ladder_files.append(lf)

    if not ladder_files:
        return {
            "ladder_reports_inspected": 0,
            "ladder_type": "none_observed",
            "is_real_server_ladder": False,
            "local_npc_ladder_detected": False,
            "npc_prefix_matches": 0,
            "ladder_honesty_note": "No ranked_ladder_report.json files inspected.",
        }

    npc_matches = 0
    for lf in ladder_files:
        try:
            d = json.loads(lf.read_text(encoding="utf-8"))
        except Exception:
            continue
        top_entries = d.get("leaderboard_top15") or d.get("leaderboard") or []
        for row in top_entries:
            if isinstance(row, dict) and str(row.get("player_id", "")).startswith("Challenger_NPC_"):
                npc_matches += 1

    is_local_npc = npc_matches > 0
    return {
        "ladder_reports_inspected": len(ladder_files),
        "ladder_type": "local_simulated_50_npc" if is_local_npc else "unverified_local_ladder",
        "is_real_server_ladder": False,
        "local_npc_ladder_detected": is_local_npc,
        "npc_prefix_matches": npc_matches,
        "ladder_honesty_note": (
            "Hardcoded 50-NPC leaderboard (`Challenger_NPC_01..49` in dual_brain_runner.py) "
            "detected: strictly local simulated ladder, NEVER a real Riot server or MetaTFT ladder."
            if is_local_npc
            else "Local ladder artifact only; not a verified live Riot server or MetaTFT leaderboard."
        ),
    }


def _inspect_auxiliary_artifacts_provenance(
    *,
    data_dir: Optional[str | Path],
    m3_g5_report_dir: Optional[str | Path],
    m4_artifacts_dir: Optional[str | Path],
) -> dict[str, Any]:
    """Reads read-only provenance metadata from S19 datapack, G5 calibrated config, M3 G5 report, and M4 artifacts."""
    out: dict[str, Any] = {}

    if data_dir is not None:
        dd = Path(data_dir)
        manifest_p = dd / "manifest.json"
        g5_cfg_p = dd / "g5_calibrated_config.json"
        out["datapack"] = {
            "data_dir": str(dd),
            "manifest_exists": manifest_p.is_file(),
            "manifest_sha256": _file_sha256(manifest_p) if manifest_p.is_file() else None,
        }
        g5_info: dict[str, Any] = {
            "path": str(g5_cfg_p),
            "exists": g5_cfg_p.is_file(),
            "sha256": _file_sha256(g5_cfg_p) if g5_cfg_p.is_file() else None,
        }
        if g5_cfg_p.is_file():
            try:
                cfg = json.loads(g5_cfg_p.read_text(encoding="utf-8"))
                g5_info["dt"] = cfg.get("dt")
                g5_info["range_metric"] = cfg.get("range_metric")
                g5_info["stat_amp_scope"] = cfg.get("stat_amp_scope")
                g5_info["vuln_mode"] = cfg.get("vuln_mode")
            except Exception:
                pass
        out["g5_calibrated_config"] = g5_info

    if m3_g5_report_dir is not None:
        g5_rep_p = Path(m3_g5_report_dir)
        if g5_rep_p.is_dir():
            g5_rep_p = g5_rep_p / "g5_gate_report.json"
        if g5_rep_p.is_file():
            try:
                g5d = json.loads(g5_rep_p.read_text(encoding="utf-8"))
                out["m3_g5_report"] = {
                    "path": str(g5_rep_p),
                    "passed": bool(g5d.get("passed", False)),
                    "corpus_size": int(g5d.get("corpus_size", 0)),
                    "winner_ci_consistency": g5d.get("winner_ci_consistency"),
                    "first_cast_ci_consistency": g5d.get("first_cast_ci_consistency"),
                    "first_cast_mae_sec": g5d.get("first_cast_mae_sec"),
                    "clean_ood_ticket_count": g5d.get("clean_ood_ticket_count"),
                }
            except Exception:
                pass

    if m4_artifacts_dir is not None:
        m4d = Path(m4_artifacts_dir)
        m4_summary: dict[str, Any] = {"dir": str(m4d), "exists": m4d.is_dir()}
        g1_g4_p = m4d / "g1_g4_gate_report.json"
        if g1_g4_p.is_file():
            try:
                gd = json.loads(g1_g4_p.read_text(encoding="utf-8"))
                g3m = (gd.get("gates", {}).get("G3", {}) or {}).get("metrics", {}) or {}
                g4m = ((gd.get("gates", {}).get("G4", {}) or {}).get("metrics", {}) or {}).get("tftbench_eval", {}) or {}
                m4_summary["g1_g4_passed"] = bool(gd.get("passed", False))
                m4_summary["g3_paired_games"] = int(g3m.get("num_games", 0))
                m4_summary["g4_tftbench_accuracy"] = g4m.get("overall_accuracy")
            except Exception:
                pass
        ab_p = m4d / "bridge_search_ab_report.json"
        if ab_p.is_file():
            try:
                abd = json.loads(ab_p.read_text(encoding="utf-8"))
                base_c = (abd.get("baseline", {}) or {}).get("combat_winrate_stats", {}) or {}
                srch_c = (abd.get("with_online_search", {}) or {}).get("combat_winrate_stats", {}) or {}
                m4_summary["bridge_search_ab_paired_games"] = int(abd.get("num_paired_games", 0))
                m4_summary["bridge_ab_baseline_stage4_plus_wr"] = base_c.get("stage4_plus_win_rate")
                m4_summary["bridge_ab_search_stage4_plus_wr"] = srch_c.get("stage4_plus_win_rate")
                m4_summary["bridge_ab_pvp_wr_delta"] = (abd.get("paired_comparison", {}) or {}).get("pvp_win_rate_delta")
            except Exception:
                pass
        rm_idx = m4d / "research_memory" / "latest_index.json"
        if rm_idx.is_file():
            try:
                rmd = json.loads(rm_idx.read_text(encoding="utf-8"))
                m4_summary["research_memory_entries"] = int(rmd.get("total_entries", 0))
            except Exception:
                pass
        out["m4_artifacts"] = m4_summary

    return out


def _compute_trait_cost_profiles(
    champs_meta: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Computes cost statistics per trait from `champions.json` for cost-tier-aware seat focus."""
    by_trait: dict[str, list[int]] = defaultdict(list)
    for cdef in champs_meta.values():
        cost = int(cdef.get("cost", 1))
        for tr in cdef.get("traits", []) or []:
            by_trait[str(tr)].append(cost)
    profiles: dict[str, dict[str, Any]] = {}
    for tr, costs in by_trait.items():
        profiles[tr] = {
            "count": len(costs),
            "mean_cost": statistics.fmean(costs) if costs else 1.0,
            "cost_1_count": sum(1 for c in costs if c == 1),
            "cost_4_5_count": sum(1 for c in costs if c >= 4),
        }
    return profiles


def _summarize_unit_costs(
    unit_cost_counter: Counter[int],
    dup_boards: int,
    total_boards: int,
) -> dict[str, Any]:
    tot = sum(unit_cost_counter.values())
    if tot <= 0:
        return {
            "unit_samples": 0,
            "boards_with_units": total_boards,
            "mean_unit_cost": 0.0,
            "cost_1_rate": 0.0,
            "cost_2_rate": 0.0,
            "cost_3_rate": 0.0,
            "cost_4_rate": 0.0,
            "cost_5_rate": 0.0,
            "cost_4_5_rate": 0.0,
            "duplicate_champ_board_rate": 0.0,
        }
    return {
        "unit_samples": tot,
        "boards_with_units": total_boards,
        "mean_unit_cost": round(sum(k * v for k, v in unit_cost_counter.items()) / tot, 4),
        "cost_1_rate": round(unit_cost_counter.get(1, 0) / tot, 4),
        "cost_2_rate": round(unit_cost_counter.get(2, 0) / tot, 4),
        "cost_3_rate": round(unit_cost_counter.get(3, 0) / tot, 4),
        "cost_4_rate": round(unit_cost_counter.get(4, 0) / tot, 4),
        "cost_5_rate": round(unit_cost_counter.get(5, 0) / tot, 4),
        "cost_4_5_rate": round((unit_cost_counter.get(4, 0) + unit_cost_counter.get(5, 0)) / tot, 4),
        "duplicate_champ_board_rate": round(dup_boards / max(1, total_boards), 4),
    }


def calibrate_opponent_pool_from_trajectories(
    trajectory_sources: str | Path | Sequence[str | Path],
    *,
    data_dir: Optional[str | Path] = None,
    patch: Optional[str] = None,
    pool_version: Optional[str] = None,
    max_games: int = 0,
    num_clusters: int = 5,
    include_sibling_combat_truth: bool = True,
    position_priors_path: Optional[str | Path] = None,
    metatft_positions_dir: Optional[str | Path] = None,
    m4_artifacts_dir: Optional[str | Path] = None,
    m3_g5_report_dir: Optional[str | Path] = None,
    recursive_deploy_scan: bool = True,
) -> RealityCalibratedOpponentPool:
    """Calibrates a `RealityCalibratedOpponentPool` from local GUI trajectories + optional
    `position_priors_by_stage.json` + optional read-only `metatft_positions/` data.

    Accepts either a single directory/file path or a list of paths (e.g.
    `[data/m3_artifacts, data/m5_artifacts]`) so `OpponentAgent` can incrementally combine
    historical M3 and all M5 `deploy_*` trajectories without double-counting.
    """
    if isinstance(trajectory_sources, (str, Path)):
        src_list: list[str | Path] = [trajectory_sources]
    else:
        src_list = list(trajectory_sources)

    traj_files, corpus_files, scout_files = discover_trajectory_files(
        src_list, recursive_deploy_scan=recursive_deploy_scan
    )
    if max_games > 0:
        traj_files = traj_files[:max_games]

    champs_meta, trait_bps, pack_patch = _load_pack_lookup(data_dir)
    item_lookup = _load_items_lookup(data_dir)
    resolved_patch = str(patch or pack_patch)

    # Read-only schema-tolerant load of `@pos-ingest` positioning priors
    pos_priors_info = load_position_priors_for_calibration(position_priors_path)
    sibling_pos_samples: Optional[Path] = None
    if position_priors_path is not None:
        pp = Path(position_priors_path)
        cand_samples = (pp / "position_samples.jsonl") if pp.is_dir() else (pp.parent / "position_samples.jsonl")
        if cand_samples.is_file():
            sibling_pos_samples = cand_samples

    # Read-only incremental all-match ingestion of optional external `data/metatft_positions/`
    # (deduplicated across derived/boards.jsonl + position_samples.jsonl + unexported raw/*.json)
    metatft_info = inspect_and_ingest_metatft_positions(
        metatft_positions_dir,
        champs_meta=champs_meta,
        item_lookup=item_lookup,
        position_samples_path=sibling_pos_samples,
        include_raw_matches=True,
    )
    # Read-only ladder provenance honesty audit
    ladder_audit = audit_ranked_ladder_provenance(src_list)
    # Auxiliary M3 G5 / M4 / datapack provenance
    aux_provenance = _inspect_auxiliary_artifacts_provenance(
        data_dir=data_dir,
        m3_g5_report_dir=m3_g5_report_dir,
        m4_artifacts_dir=m4_artifacts_dir,
    )

    observations: list[_OpponentObservation] = []
    scout_snapshots_analyzed = 0
    games_analyzed = 0
    auto_scout_file_snapshots = 0
    combat_truth_combats_analyzed = 0

    # Roll-down tracking
    rolldown_counts: Counter[str] = Counter()
    rounds_observed_counts: Counter[str] = Counter()

    # Item-slam & positioning tracking (global + per-stage)
    stage_equipped_counts: dict[str, list[int]] = defaultdict(list)
    stage_items_per_unit: dict[str, list[float]] = defaultdict(list)
    item_slam_ratios: list[float] = []
    slammed_items_counter: Counter[str] = Counter()
    boards_with_items = 0

    pos_boards = 0
    frontline_units = 0
    total_pos_units = 0
    corner_carries = 0
    total_carries = 0
    solo_frontline_boards = 0
    clump_scores: list[float] = []
    lr_biases: list[float] = []

    stage_pos_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "boards": 0,
            "frontline_units": 0,
            "total_units": 0,
            "corner_carries": 0,
            "total_carries": 0,
            "solo_frontline": 0,
            "clump_scores": [],
            "lr_biases": [],
        }
    )

    # Cost-tier tracking across stages + exact Stage 4-2 / 4-3
    stage_unit_costs: dict[str, Counter[int]] = defaultdict(Counter)
    stage_unit_boards: Counter[str] = Counter()
    stage_dup_boards: Counter[str] = Counter()
    round_unit_costs: dict[str, Counter[int]] = defaultdict(Counter)
    round_unit_boards: Counter[str] = Counter()
    round_dup_boards: Counter[str] = Counter()

    def _record_unit_cost_stats(units: Sequence[dict[str, Any]], stage: int, stage_round: str) -> None:
        if not units:
            return
        sb = _stage_bucket(stage)
        stage_unit_boards[sb] += 1
        cids: list[str] = []
        for u in units:
            cid = str(u.get("champion_id") or u.get("cid") or "")
            if cid:
                cids.append(cid)
            cdef = champs_meta.get(cid)
            cost = int(cdef.get("cost", 1)) if cdef is not None else int(u.get("cost", 1) or 1)
            cost = max(1, min(5, cost))
            stage_unit_costs[sb][cost] += 1
            if stage_round in ("3-2", "4-1", "4-2", "4-3", "5-1"):
                round_unit_costs[stage_round][cost] += 1
        is_dup = len(cids) != len(set(cids))
        if is_dup:
            stage_dup_boards[sb] += 1
        if stage_round in ("3-2", "4-1", "4-2", "4-3", "5-1"):
            round_unit_boards[stage_round] += 1
            if is_dup:
                round_dup_boards[stage_round] += 1

    def _analyze_board_units(
        units: Sequence[dict[str, Any]],
        stage: int,
        bench_item_count: Optional[int] = None,
        is_blue_global_coords: bool = False,
    ) -> None:
        nonlocal boards_with_items, pos_boards, frontline_units, total_pos_units
        nonlocal corner_carries, total_carries, solo_frontline_boards
        if not units:
            return
        sb = _stage_bucket(stage)
        sacc = stage_pos_acc[sb]
        equipped = 0
        front_row_cnt = 0
        coords: list[tuple[int, int]] = []
        for u in units:
            cid = str(u.get("champion_id") or u.get("cid") or "")
            items = list(u.get("items", []) or [])
            equipped += len(items)
            for it in items:
                slammed_items_counter[str(it)] += 1

            rc = _normalize_unit_row_col(u, is_blue_global_coords=is_blue_global_coords)
            if rc is None:
                continue
            r, c = rc
            coords.append((r, c))
            total_pos_units += 1
            sacc["total_units"] += 1
            if r <= 1:
                frontline_units += 1
                sacc["frontline_units"] += 1
            if r == 0:
                front_row_cnt += 1
            cdef = champs_meta.get(cid)
            rng_h = int(cdef.get("stats", {}).get("range_hex", 1)) if cdef else (4 if r >= 2 else 1)
            if rng_h >= 3:
                total_carries += 1
                sacc["total_carries"] += 1
                if r == 3 and c in (0, 1, 5, 6):
                    corner_carries += 1
                    sacc["corner_carries"] += 1

        if equipped > 0 or (bench_item_count is not None and bench_item_count > 0):
            boards_with_items += 1
            stage_equipped_counts[sb].append(equipped)
            stage_items_per_unit[sb].append(equipped / max(1, len(units)))
            if bench_item_count is not None:
                total_it = equipped + bench_item_count
                if total_it > 0:
                    item_slam_ratios.append(equipped / total_it)

        if coords:
            pos_boards += 1
            sacc["boards"] += 1
            if front_row_cnt == 1 and len(coords) >= 3:
                solo_frontline_boards += 1
                sacc["solo_frontline"] += 1
            if len(coords) >= 2:
                dists: list[float] = []
                for i in range(len(coords)):
                    for j in range(i + 1, len(coords)):
                        d = abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1])
                        dists.append(d / 9.0)
                clump = max(0.0, 1.0 - statistics.fmean(dists))
                clump_scores.append(clump)
                sacc["clump_scores"].append(clump)
            lr = statistics.fmean((c - 3.0) / 3.0 for _, c in coords)
            lr_biases.append(lr)
            sacc["lr_biases"].append(lr)

    # 0. Pre-index M5 `auto_scout_snapshots.jsonl` by (deploy_dir, game_id, stage_round, seat_str)
    # so sibling trajectory JSONL observations get enriched with full unit rosters cleanly.
    champion_counts_by_trait_sig: dict[str, Counter[str]] = defaultdict(Counter)
    scout_units_index: dict[tuple[Path, int, str, str], list[dict[str, Any]]] = {}
    scout_records_for_standalone: list[tuple[Path, dict[str, Any]]] = []

    for sp in scout_files:
        sp_root = sp.parent.resolve()
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                gid = int(rec.get("game_id", 0))
                if max_games > 0 and gid >= max_games:
                    continue
                auto_scout_file_snapshots += 1
                if not traj_files:
                    scout_records_for_standalone.append((sp, rec))
                sr = str(rec.get("stage_round", "2-1"))
                stage, _ = _parse_stage_round(sr)
                opps = rec.get("opponents", {})
                if isinstance(opps, dict):
                    iter_opps = opps.items()
                elif isinstance(opps, list):
                    iter_opps = ((str(o.get("seat_idx", idx)), o) for idx, o in enumerate(opps))
                else:
                    continue
                for seat_str, o in iter_opps:
                    if not isinstance(o, dict) or not o.get("alive", True):
                        continue
                    units = list(o.get("units", []) or [])
                    if units:
                        scout_units_index[(sp_root, gid, sr, str(seat_str))] = units
                        active_traits = {
                            str(k): int(v)
                            for k, v in (o.get("active_traits", {}) or {}).items()
                            if int(v) > 0
                        }
                        dom_tr = (
                            max(active_traits.items(), key=lambda kv: kv[1])[0]
                            if active_traits
                            else None
                        )
                        if dom_tr:
                            for u in units:
                                cid = str(u.get("champion_id") or u.get("cid") or "")
                                if cid:
                                    champion_counts_by_trait_sig[dom_tr][cid] += 1

    # 1. Parse all trajectory JSONL files
    matched_scout_keys: set[tuple[Path, int, str, str]] = set()
    for fp in traj_files:
        games_analyzed += 1
        game_key = str(fp)
        deploy_root = fp.parent.parent.resolve() if fp.parent.name == "trajectories" else fp.parent.resolve()
        prev_seat_state: dict[str, tuple[int, int]] = {}  # seat -> (gold_tier, level)
        last_prep_by_round: dict[str, dict[str, Any]] = {}

        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                rtype = rec.get("record_type")

                if rtype == "auto_scout":
                    scout_snapshots_analyzed += 1
                    sr = str(rec.get("stage_round", "2-1"))
                    stage, rnd = _parse_stage_round(sr)
                    gid = int(rec.get("game_id", 0))
                    opps = rec.get("opponents", {})
                    if isinstance(opps, dict):
                        iter_opps = opps.items()
                    elif isinstance(opps, list):
                        iter_opps = ((str(o.get("seat_idx", idx)), o) for idx, o in enumerate(opps))
                    else:
                        continue

                    for seat_str, o in iter_opps:
                        if not isinstance(o, dict) or not o.get("alive", True):
                            continue
                        rounds_observed_counts[sr] += 1
                        hp = int(o.get("hp", 0))
                        level = int(o.get("level", 1))
                        gold_tier = int(o.get("gold_tier", 0))
                        units = list(o.get("units", []) or [])
                        if not units:
                            sk = (deploy_root, gid, sr, str(seat_str))
                            enriched_units = scout_units_index.get(sk)
                            if enriched_units:
                                units = list(enriched_units)
                                matched_scout_keys.add(sk)
                        unit_count = int(o.get("unit_count", len(units)))
                        active_traits = {
                            str(k): int(v)
                            for k, v in (o.get("active_traits", {}) or {}).items()
                            if int(v) > 0
                        }
                        augments = [str(a) for a in (o.get("augments", []) or [])]

                        prev = prev_seat_state.get(seat_str)
                        if prev is not None and stage >= 2:
                            prev_gt, prev_lvl = prev
                            gt_drop = prev_gt - gold_tier
                            lvl_gain = max(0, level - prev_lvl)
                            if gt_drop >= 2 and (lvl_gain == 0 or gt_drop >= 3):
                                rolldown_counts[sr] += 1
                        prev_seat_state[seat_str] = (gold_tier, level)

                        power = _estimate_opponent_power(
                            level=level,
                            unit_count=unit_count,
                            active_traits=active_traits,
                            augments=augments,
                            units=units,
                            champs_meta=champs_meta,
                            trait_bps=trait_bps,
                        )
                        observations.append(
                            _OpponentObservation(
                                game_key=game_key,
                                seat=str(seat_str),
                                stage=stage,
                                round_num=rnd,
                                stage_round=sr,
                                hp=hp,
                                level=level,
                                gold_tier=gold_tier,
                                unit_count=unit_count,
                                active_traits=active_traits,
                                augments=augments,
                                units=units,
                                combat_power=power,
                            )
                        )
                        if units:
                            _analyze_board_units(units, stage, is_blue_global_coords=False)
                            _record_unit_cost_stats(units, stage, sr)

                elif rtype == "prep_step":
                    sr = str(rec.get("stage_round", "1-1"))
                    stage, _ = _parse_stage_round(sr)
                    obs = rec.get("observation")
                    if isinstance(obs, dict):
                        last_prep_by_round[sr] = obs
                    exec_d = rec.get("execution", {})
                    act = exec_d.get("action", {}) if isinstance(exec_d, dict) else {}
                    if act.get("action_type") == "RefreshShop" and stage >= 2:
                        rolldown_counts[sr] += 1
                        rounds_observed_counts[sr] += 1

        # Analyze end-of-prep hero boards for positioning & item-slam ratio
        for sr, obs in last_prep_by_round.items():
            stage, _ = _parse_stage_round(sr)
            if stage >= 2:
                _analyze_board_units(
                    obs.get("board", []) or [],
                    stage,
                    bench_item_count=int(obs.get("item_count", len(obs.get("items", []) or []))),
                    is_blue_global_coords=True,
                )

    # 1b. Analyze unmatched `auto_scout_snapshots.jsonl` boards (or standalone snapshots when no traj_files)
    if not traj_files:
        for sp, rec in scout_records_for_standalone:
            sr = str(rec.get("stage_round", "2-1"))
            stage, rnd = _parse_stage_round(sr)
            opps = rec.get("opponents", {})
            if isinstance(opps, dict):
                iter_opps = opps.items()
            elif isinstance(opps, list):
                iter_opps = ((str(o.get("seat_idx", idx)), o) for idx, o in enumerate(opps))
            else:
                continue
            for seat_str, o in iter_opps:
                if not isinstance(o, dict) or not o.get("alive", True):
                    continue
                units = list(o.get("units", []) or [])
                active_traits = {
                    str(k): int(v)
                    for k, v in (o.get("active_traits", {}) or {}).items()
                    if int(v) > 0
                }
                if units:
                    _analyze_board_units(units, stage, is_blue_global_coords=False)
                    _record_unit_cost_stats(units, stage, sr)
                scout_snapshots_analyzed += 1
                hp = int(o.get("hp", 0))
                level = int(o.get("level", 1))
                gold_tier = int(o.get("gold_tier", 0))
                augments = [str(a) for a in (o.get("augments", []) or [])]
                power = _estimate_opponent_power(
                    level=level,
                    unit_count=int(o.get("unit_count", len(units))),
                    active_traits=active_traits,
                    augments=augments,
                    units=units,
                    champs_meta=champs_meta,
                    trait_bps=trait_bps,
                )
                observations.append(
                    _OpponentObservation(
                        game_key=f"{sp}:{rec.get('game_id', 0)}",
                        seat=str(seat_str),
                        stage=stage,
                        round_num=rnd,
                        stage_round=sr,
                        hp=hp,
                        level=level,
                        gold_tier=gold_tier,
                        unit_count=int(o.get("unit_count", len(units))),
                        active_traits=active_traits,
                        augments=augments,
                        units=units,
                        combat_power=power,
                    )
                )
        if observations:
            games_analyzed = len({o.game_key for o in observations})
    else:
        # Include any auto_scout_snapshots entries whose sibling game wasn't matched via traj_files
        for sk, units in scout_units_index.items():
            if sk in matched_scout_keys:
                continue
            _, _, sr, _ = sk
            stage, _ = _parse_stage_round(sr)
            _analyze_board_units(units, stage, is_blue_global_coords=False)
            _record_unit_cost_stats(units, stage, sr)

    # 1c. Ingest real external `data/metatft_positions/` records & real Master/GM roll-downs ONLY if present
    for sr_k, rd_v in (metatft_info.get("rolldown_counts") or {}).items():
        rolldown_counts[str(sr_k)] += int(rd_v)
    for sr_k, obs_v in (metatft_info.get("rounds_observed") or {}).items():
        rounds_observed_counts[str(sr_k)] += int(obs_v)

    for mrec in metatft_info.get("records", []):
        stage = int(mrec["stage"])
        rnd = int(mrec["round_num"])
        sr = str(mrec["stage_round"])
        units = list(mrec["units"])
        active_traits = dict(mrec["active_traits"])
        if not active_traits and champs_meta:
            t_inferred: Counter[str] = Counter()
            seen_cids: set[str] = set()
            for u in units:
                cid = str(u.get("champion_id", ""))
                if cid and cid not in seen_cids:
                    seen_cids.add(cid)
                    for tr in (champs_meta.get(cid, {}) or {}).get("traits", []):
                        t_inferred[str(tr)] += 1
            active_traits = dict(t_inferred)
        _analyze_board_units(units, stage, is_blue_global_coords=False)
        _record_unit_cost_stats(units, stage, sr)
        power = _estimate_opponent_power(
            level=int(mrec["level"]),
            unit_count=len(units),
            active_traits=active_traits,
            augments=mrec["augments"],
            units=units,
            champs_meta=champs_meta,
            trait_bps=trait_bps,
        )
        observations.append(
            _OpponentObservation(
                game_key=f"metatft:{mrec['source_file']}:{mrec['record_index']}",
                seat="metatft",
                stage=stage,
                round_num=rnd,
                stage_round=sr,
                hp=int(mrec["hp"]),
                level=int(mrec["level"]),
                gold_tier=int(mrec["gold_tier"]),
                unit_count=len(units),
                active_traits=active_traits,
                augments=list(mrec["augments"]),
                units=units,
                combat_power=power,
            )
        )

    # 2. Enrich with Red opponent board coordinates, cost tiers & items from combat_truth_corpus.json
    if include_sibling_combat_truth:
        for cp in corpus_files:
            try:
                raw_corpus = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                continue
            combats = (
                raw_corpus
                if isinstance(raw_corpus, list)
                else raw_corpus.get("combats", [])
            )
            if max_games > 0:
                combats = [c for c in combats if int(c.get("game_id", 0)) < max_games]
            for c in combats:
                combat_truth_combats_analyzed += 1
                stage = int(c.get("stage", 2))
                sr = str(c.get("stage_round", f"{stage}-1"))
                red = (c.get("matchup", {}) or {}).get("red", {}) or {}
                red_units = list(red.get("units", []) or [])
                if red_units:
                    _analyze_board_units(red_units, stage, is_blue_global_coords=False)
                    _record_unit_cost_stats(red_units, stage, sr)
                    t_cnt: Counter[str] = Counter()
                    cids: list[str] = []
                    for u in red_units:
                        cid = str(u.get("champion_id", ""))
                        if cid:
                            cids.append(cid)
                            cdef = champs_meta.get(cid)
                            if cdef:
                                for tr in cdef.get("traits", []):
                                    t_cnt[tr] += 1
                    if t_cnt:
                        dom_tr = t_cnt.most_common(1)[0][0]
                        for cid in cids:
                            champion_counts_by_trait_sig[dom_tr][cid] += 1

    # ------------------------------------------------------------------
    # 3. Compute Per-Stage Combat Power Curves, Cost-Tier Schedule & Trait Play Rates
    # ------------------------------------------------------------------
    obs_by_stage: dict[str, list[_OpponentObservation]] = defaultdict(list)
    trait_presence: Counter[str] = Counter()
    late_obs: list[_OpponentObservation] = []

    for o in observations:
        sb = _stage_bucket(o.stage)
        obs_by_stage[sb].append(o)
        for tr, cnt in o.active_traits.items():
            if cnt >= 2:
                trait_presence[tr] += 1
        if o.stage >= 3 and o.active_traits:
            late_obs.append(o)

    if not late_obs:
        late_obs = [o for o in observations if o.active_traits]

    total_obs = max(1, len(observations))
    trait_play_rates = {
        tr: cnt / total_obs for tr, cnt in trait_presence.most_common(20)
    }

    stage_power_curves: dict[str, StagePowerCurve] = {}
    stage_cost_transition_schedule: dict[str, dict[str, Any]] = {}

    for sb in _STAGE_BUCKETS:
        bucket = obs_by_stage.get(sb, [])
        cost_summary = _summarize_unit_costs(
            stage_unit_costs[sb],
            stage_dup_boards[sb],
            stage_unit_boards[sb],
        )
        target_spec = CHALLENGER_COST_TRANSITION_TARGETS.get(sb, {})
        if not bucket:
            stage_power_curves[sb] = StagePowerCurve(
                stage=sb,
                samples=0,
                mean_level=0.0,
                mean_unit_count=0.0,
                mean_gold_tier=0.0,
                mean_hp=0.0,
                mean_combat_power=0.0,
                p50_combat_power=0.0,
                p90_combat_power=0.0,
                mean_unit_cost=cost_summary["mean_unit_cost"],
                cost_1_rate=cost_summary["cost_1_rate"],
                cost_2_rate=cost_summary["cost_2_rate"],
                cost_3_rate=cost_summary["cost_3_rate"],
                cost_4_5_rate=cost_summary["cost_4_5_rate"],
                duplicate_champ_board_rate=cost_summary["duplicate_champ_board_rate"],
                unit_samples=cost_summary["unit_samples"],
            )
            stage_cost_transition_schedule[sb] = {
                "empirical": cost_summary,
                "challenger_target": target_spec,
            }
            continue
        powers = sorted(o.combat_power for o in bucket)
        mean_lvl = statistics.fmean(o.level for o in bucket)
        stage_power_curves[sb] = StagePowerCurve(
            stage=sb,
            samples=len(bucket),
            mean_level=mean_lvl,
            mean_unit_count=statistics.fmean(o.unit_count for o in bucket),
            mean_gold_tier=statistics.fmean(o.gold_tier for o in bucket),
            mean_hp=statistics.fmean(o.hp for o in bucket),
            mean_combat_power=statistics.fmean(powers),
            p50_combat_power=_percentile(powers, 0.50),
            p90_combat_power=_percentile(powers, 0.90),
            mean_unit_cost=cost_summary["mean_unit_cost"],
            cost_1_rate=cost_summary["cost_1_rate"],
            cost_2_rate=cost_summary["cost_2_rate"],
            cost_3_rate=cost_summary["cost_3_rate"],
            cost_4_5_rate=cost_summary["cost_4_5_rate"],
            duplicate_champ_board_rate=cost_summary["duplicate_champ_board_rate"],
            unit_samples=cost_summary["unit_samples"],
        )
        stage_cost_transition_schedule[sb] = {
            "empirical": {
                **cost_summary,
                "mean_level": round(mean_lvl, 3),
                "mean_gold_tier": round(statistics.fmean(o.gold_tier for o in bucket), 3),
            },
            "challenger_target": target_spec,
            "cost_1_excess_vs_target": round(
                max(0.0, cost_summary["cost_1_rate"] - float(target_spec.get("target_cost_1_max_rate", 1.0))),
                4,
            ),
            "cost_4_5_deficit_vs_target": round(
                max(0.0, float(target_spec.get("target_cost_4_5_min_rate", 0.0)) - cost_summary["cost_4_5_rate"]),
                4,
            ),
        }

    # Add exact key roll-down rounds (`4-2`, `4-3`, `5-1`) into schedule when observed
    for key_sr in ("3-2", "4-1", "4-2", "4-3", "5-1"):
        if round_unit_boards[key_sr] > 0:
            cs = _summarize_unit_costs(
                round_unit_costs[key_sr],
                round_dup_boards[key_sr],
                round_unit_boards[key_sr],
            )
            tgt = CHALLENGER_COST_TRANSITION_TARGETS.get(
                key_sr,
                CHALLENGER_COST_TRANSITION_TARGETS.get(_stage_bucket(_parse_stage_round(key_sr)[0]), {}),
            )
            stage_cost_transition_schedule[key_sr] = {
                "empirical": cs,
                "challenger_target": tgt,
                "cost_1_excess_vs_target": round(
                    max(0.0, cs["cost_1_rate"] - float(tgt.get("target_cost_1_max_rate", 1.0))),
                    4,
                ),
                "cost_4_5_deficit_vs_target": round(
                    max(0.0, float(tgt.get("target_cost_4_5_min_rate", 0.0)) - cs["cost_4_5_rate"]),
                    4,
                ),
            }

    # Include real MetaTFT stage cost benchmarks explicitly alongside local empirical stats
    if metatft_info.get("stage_cost_benchmarks"):
        for sk, bench in metatft_info["stage_cost_benchmarks"].items():
            if sk in stage_cost_transition_schedule:
                stage_cost_transition_schedule[sk]["metatft_real_high_elo_empirical"] = bench
            else:
                stage_cost_transition_schedule[sk] = {
                    "empirical": {},
                    "metatft_real_high_elo_empirical": bench,
                    "challenger_target": CHALLENGER_COST_TRANSITION_TARGETS.get(sk, {}),
                }

    # ------------------------------------------------------------------
    # 4. Cluster Real Meta Compositions (Cosine K-Means++)
    # ------------------------------------------------------------------
    trait_vocab = sorted({tr for o in late_obs for tr, cnt in o.active_traits.items() if cnt >= 2})
    if not trait_vocab:
        trait_vocab = sorted({tr for o in late_obs for tr in o.active_traits})
    trait_idx = {tr: i for i, tr in enumerate(trait_vocab)}

    meta_clusters: list[MetaCompCluster] = []
    if late_obs and trait_vocab:
        vectors: list[list[float]] = []
        for o in late_obs:
            vec = [0.0] * len(trait_vocab)
            for tr, cnt in o.active_traits.items():
                idx = trait_idx.get(tr)
                if idx is not None:
                    vec[idx] = float(cnt * cnt) if cnt >= 2 else float(cnt) * 0.35
            vectors.append(_normalize_vec(vec))

        assignments, _ = _deterministic_cosine_kmeans(
            vectors, k=max(2, min(num_clusters, len(late_obs)))
        )
        grouped: dict[int, list[_OpponentObservation]] = defaultdict(list)
        for o, cid in zip(late_obs, assignments):
            grouped[cid].append(o)

        total_late = len(late_obs)
        ordered_groups = sorted(
            grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )
        for new_idx, (_, grp) in enumerate(ordered_groups):
            tr_totals: Counter[str] = Counter()
            champ_totals: Counter[str] = Counter()
            grp_costs: Counter[int] = Counter()
            grp_stage_powers: dict[str, list[float]] = defaultdict(list)
            for o in grp:
                for tr, cnt in o.active_traits.items():
                    if cnt >= 2:
                        tr_totals[tr] += cnt
                for u in o.units:
                    cid = str(u.get("champion_id") or u.get("cid") or "")
                    if cid:
                        champ_totals[cid] += 1
                        cdef = champs_meta.get(cid)
                        cost = int(cdef.get("cost", 1)) if cdef else int(u.get("cost", 1) or 1)
                        grp_costs[max(1, min(5, cost))] += 1
                grp_stage_powers[_stage_bucket(o.stage)].append(o.combat_power)

            if not tr_totals:
                for o in grp:
                    for tr, cnt in o.active_traits.items():
                        tr_totals[tr] += cnt

            core_traits = [t for t, _ in tr_totals.most_common(3)]
            if not champ_totals and core_traits:
                for tr in core_traits[:2]:
                    champ_totals.update(champion_counts_by_trait_sig.get(tr, Counter()))
            if not champ_totals and core_traits and champs_meta:
                for cid, cdef in champs_meta.items():
                    if any(tr in cdef.get("traits", []) for tr in core_traits[:2]):
                        champ_totals[cid] += int(cdef.get("cost", 1))
            top_champs = [c for c, _ in champ_totals.most_common(5)]

            avg_lvl = statistics.fmean(o.level for o in grp)
            avg_hp = statistics.fmean(o.hp for o in grp)
            avg_gt = statistics.fmean(o.gold_tier for o in grp)
            avg_uc = statistics.fmean(o.unit_count for o in grp)
            avg_pwr = statistics.fmean(o.combat_power for o in grp)
            grp_cost_stats = _summarize_unit_costs(grp_costs, 0, len(grp))

            if avg_gt <= 2.3 and avg_lvl >= 6.4:
                dom_style = "TempoAggressive"
            elif avg_gt >= 3.6 and avg_lvl <= 6.8:
                dom_style = "Reroll"
            elif avg_lvl >= 7.2:
                dom_style = "StandardEcon"
            else:
                dom_style = "CalibratedMeta"

            label = " + ".join(core_traits[:2]) if core_traits else f"MetaCluster_{new_idx}"
            meta_clusters.append(
                MetaCompCluster(
                    cluster_id=f"cluster_{new_idx}",
                    label=label,
                    core_traits=core_traits,
                    top_champions=top_champs,
                    sample_count=len(grp),
                    play_rate=len(grp) / total_late,
                    avg_level=avg_lvl,
                    avg_hp=avg_hp,
                    avg_gold_tier=avg_gt,
                    avg_unit_count=avg_uc,
                    avg_combat_power=avg_pwr,
                    estimated_power_curve={
                        sb: statistics.fmean(vals)
                        for sb, vals in sorted(grp_stage_powers.items())
                        if vals
                    },
                    dominant_style=dom_style,
                    avg_unit_cost=grp_cost_stats["mean_unit_cost"],
                    cost_1_rate=grp_cost_stats["cost_1_rate"],
                    cost_4_5_rate=grp_cost_stats["cost_4_5_rate"],
                )
            )

    # ------------------------------------------------------------------
    # 5. Roll-Down Distribution, Item-Slam Stats, Positioning Habits (+ @pos-ingest)
    # ------------------------------------------------------------------
    total_rd = sum(rolldown_counts.values())
    rd_rates: dict[str, float] = {}
    for sr, cnt in sorted(rolldown_counts.items()):
        denom = max(1, rounds_observed_counts.get(sr, cnt))
        rd_rates[sr] = min(1.0, cnt / denom)

    peak_rounds = [sr for sr, _ in rolldown_counts.most_common(5)]
    early_rd = sum(cnt for sr, cnt in rolldown_counts.items() if _parse_stage_round(sr)[0] <= 3)
    mid_rd = sum(cnt for sr, cnt in rolldown_counts.items() if _parse_stage_round(sr)[0] == 4)
    late_rd = sum(cnt for sr, cnt in rolldown_counts.items() if _parse_stage_round(sr)[0] >= 5)
    denom_rd = max(1, total_rd)

    rolldown_dist = RollDownDistribution(
        total_rolldowns_detected=total_rd,
        stage_round_counts=dict(sorted(rolldown_counts.items())),
        stage_round_rates=rd_rates,
        peak_rolldown_rounds=peak_rounds,
        early_rolldown_rate=early_rd / denom_rd,
        mid_rolldown_rate=mid_rd / denom_rd,
        late_rolldown_rate=late_rd / denom_rd,
    )

    overall_slam_rate = (
        statistics.fmean(item_slam_ratios)
        if item_slam_ratios
        else (0.72 if boards_with_items > 0 else 0.60)
    )
    stage2_eq = statistics.fmean(stage_equipped_counts["2"]) if stage_equipped_counts["2"] else 1.0
    early_slam_bias = _clamp(0.40 + 0.15 * stage2_eq + 0.25 * overall_slam_rate, 0.25, 0.95)
    total_slammed_cnt = max(1, sum(slammed_items_counter.values()))
    item_slam_stats = ItemSlamStats(
        overall_slam_rate=overall_slam_rate,
        early_slam_bias=early_slam_bias,
        stage_avg_equipped_items={
            sb: statistics.fmean(stage_equipped_counts[sb])
            for sb in _STAGE_BUCKETS
            if stage_equipped_counts[sb]
        },
        stage_items_per_unit={
            sb: statistics.fmean(stage_items_per_unit[sb])
            for sb in _STAGE_BUCKETS
            if stage_items_per_unit[sb]
        },
        top_slammed_items=[
            {"item_id": iid, "count": cnt, "share": round(cnt / total_slammed_cnt, 4)}
            for iid, cnt in slammed_items_counter.most_common(12)
        ],
        boards_with_items_analyzed=boards_with_items,
    )

    pos_by_stage: dict[str, dict[str, Any]] = {}
    for sb in _STAGE_BUCKETS:
        sacc = stage_pos_acc.get(sb)
        if not sacc or sacc["boards"] == 0:
            continue
        pos_by_stage[sb] = {
            "boards_analyzed": sacc["boards"],
            "frontline_row_rate": round(
                sacc["frontline_units"] / max(1, sacc["total_units"]), 6
            ),
            "backline_corner_carry_rate": round(
                sacc["corner_carries"] / max(1, sacc["total_carries"]), 6
            )
            if sacc["total_carries"] > 0
            else 0.55,
            "solo_frontline_rate": round(sacc["solo_frontline"] / sacc["boards"], 6),
            "clump_index": round(
                statistics.fmean(sacc["clump_scores"]) if sacc["clump_scores"] else 0.50, 6
            ),
            "left_vs_right_bias": round(
                statistics.fmean(sacc["lr_biases"]) if sacc["lr_biases"] else 0.0, 6
            ),
        }

    # Merge optional `@pos-ingest` per-stage & role positioning priors cleanly
    eff_frontline = (frontline_units / total_pos_units) if total_pos_units > 0 else 0.50
    eff_corner = (corner_carries / total_carries) if total_carries > 0 else 0.55
    eff_solo = (solo_frontline_boards / pos_boards) if pos_boards > 0 else 0.15
    eff_clump = statistics.fmean(clump_scores) if clump_scores else 0.50
    eff_lr = statistics.fmean(lr_biases) if lr_biases else 0.0
    eff_role_priors: dict[str, Any] = {}
    priors_integrated = False
    priors_src = ""

    if pos_priors_info.get("used"):
        priors_integrated = True
        priors_src = str(pos_priors_info.get("path", ""))
        eff_role_priors = dict(pos_priors_info.get("role_tile_priors", {}))
        # Blend overall rates weighted by observed boards vs priors samples when both exist
        p_n = max(0, int(pos_priors_info.get("samples", 0)))
        if p_n > 0 and pos_boards == 0:
            pos_boards = p_n
            if pos_priors_info.get("frontline_row_rate") is not None:
                eff_frontline = float(pos_priors_info["frontline_row_rate"])
            if pos_priors_info.get("backline_corner_carry_rate") is not None:
                eff_corner = float(pos_priors_info["backline_corner_carry_rate"])
            if pos_priors_info.get("solo_frontline_rate") is not None:
                eff_solo = float(pos_priors_info["solo_frontline_rate"])
            if pos_priors_info.get("clump_index") is not None:
                eff_clump = float(pos_priors_info["clump_index"])
            if pos_priors_info.get("left_vs_right_bias") is not None:
                eff_lr = float(pos_priors_info["left_vs_right_bias"])
        for sk, sv in (pos_priors_info.get("by_stage") or {}).items():
            if sk not in pos_by_stage:
                pos_by_stage[sk] = {
                    "boards_analyzed": sv.get("samples", 0),
                    "frontline_row_rate": sv.get("frontline_row_rate"),
                    "backline_corner_carry_rate": sv.get("backline_corner_carry_rate"),
                    "solo_frontline_rate": sv.get("solo_frontline_rate"),
                    "clump_index": sv.get("clump_index"),
                    "left_vs_right_bias": sv.get("left_vs_right_bias"),
                    "source": "position_ingest_priors",
                }
            else:
                pos_by_stage[sk]["position_ingest_samples"] = sv.get("samples", 0)
                if sv.get("backline_corner_carry_rate") is not None:
                    pos_by_stage[sk]["position_ingest_corner_rate"] = round(
                        float(sv["backline_corner_carry_rate"]), 6
                    )

    positioning_habits = PositioningHabits(
        boards_analyzed=pos_boards,
        frontline_row_rate=eff_frontline,
        backline_corner_carry_rate=eff_corner,
        solo_frontline_rate=eff_solo,
        clump_index=eff_clump,
        left_vs_right_bias=eff_lr,
        by_stage=pos_by_stage,
        role_tile_priors=eff_role_priors,
        position_priors_integrated=priors_integrated,
        position_priors_source=priors_src,
    )

    # ------------------------------------------------------------------
    # 6. Synthesize Diverse Cost-Tier-Aware 7-Seat Rust `VecMacroEnv` Profiles
    # ------------------------------------------------------------------
    seat_profiles = _build_7_seat_profiles(
        meta_clusters=meta_clusters,
        rolldown_dist=rolldown_dist,
        item_slam_stats=item_slam_stats,
        champs_meta=champs_meta,
        trait_play_rates=trait_play_rates,
    )

    # ------------------------------------------------------------------
    # 7. Assemble Explicit Anti-Demo Provenance Manifest
    # ------------------------------------------------------------------
    has_metatft = bool(metatft_info.get("used"))
    has_local_trajs = len(traj_files) > 0 or len(scout_files) > 0 or len(corpus_files) > 0
    if has_metatft and has_local_trajs:
        pool_source = "hybrid_metatft_plus_local_gui_bridge"
    elif has_metatft:
        pool_source = "external_metatft_positions"
    elif has_local_trajs:
        pool_source = "local_virtual_gui_bridge_trajectories"
    else:
        pool_source = "synthetic_fallback"

    def _deploy_label(fp: Path) -> Optional[str]:
        dd = fp.parent.parent if fp.parent.name == "trajectories" else fp.parent
        if not dd.name.startswith("deploy_"):
            return None
        if dd.parent.parent.name == "runs":
            return f"{dd.parent.name}/{dd.name}"
        return dd.name

    deploy_dirs_discovered = sorted(
        {
            lbl
            for p in (*traj_files, *scout_files, *corpus_files)
            for lbl in (_deploy_label(p),)
            if lbl is not None
        }
    )

    provenance: dict[str, Any] = {
        "pool_source": pool_source,
        "is_real_server_data": has_metatft,
        "synthetic_fallback_used": not has_local_trajs and not has_metatft,
        "ladder_type": ladder_audit["ladder_type"],
        "is_real_server_ladder": False,
        "ladder_audit": ladder_audit,
        "metatft_positions_used": has_metatft,
        "metatft_positions_status": metatft_info["status"],
        "metatft_positions_file_count": metatft_info["file_count"],
        "metatft_positions_count": metatft_info["record_count"],
        "metatft_positions_path": metatft_info["path"],
        "metatft_positions_details": {
            "canonical_mode": metatft_info.get("canonical_mode"),
            "canonical_source_file": metatft_info.get("canonical_source_file"),
            "derived_board_files": metatft_info.get("derived_board_files", 0),
            "derived_combat_truth_files": metatft_info.get("derived_combat_truth_files", 0),
            "raw_match_files": metatft_info.get("raw_match_files", 0),
            "raw_files_contributed": metatft_info.get("raw_files_contributed", 0),
            "raw_econ_matches_analyzed": metatft_info.get("raw_econ_matches_analyzed", 0),
            "ignored_metadata_files": metatft_info.get("ignored_metadata_files", 0),
            "matches_count": metatft_info.get("matches_count", 0),
            "boards_from_derived": metatft_info.get("boards_from_derived", 0),
            "boards_from_position_samples": metatft_info.get("boards_from_position_samples", 0),
            "boards_from_raw_incremental": metatft_info.get("boards_from_raw_incremental", 0),
            "duplicate_boards_skipped": metatft_info.get("duplicate_boards_skipped", 0),
            "boards_self": metatft_info.get("boards_self", 0),
            "boards_opponent": metatft_info.get("boards_opponent", 0),
            "non_pvp_skipped": metatft_info.get("non_pvp_skipped", 0),
            "empty_mapped_boards_skipped": metatft_info.get("empty_mapped_boards_skipped", 0),
            "total_units_seen": metatft_info.get("total_units_seen", 0),
            "mapped_champion_units": metatft_info.get("mapped_champion_units", 0),
            "unmapped_champion_units": metatft_info.get("unmapped_champion_units", 0),
            "mapped_unit_ratio": metatft_info.get("mapped_unit_ratio", 0.0),
            "top_unmapped_champions": metatft_info.get("top_unmapped_champions", []),
            "regions": metatft_info.get("regions", {}),
            "recorder_tiers": metatft_info.get("recorder_tiers", {}),
            "stage_cost_benchmarks": metatft_info.get("stage_cost_benchmarks", {}),
            "rolldown_benchmark": metatft_info.get("rolldown_benchmark", {}),
            "ingested_files": metatft_info.get("files", []),
        },
        "local_sample_counts": {
            "trajectory_files": len(traj_files),
            "games_analyzed": games_analyzed,
            "auto_scout_snapshot_files": len(scout_files),
            "auto_scout_file_snapshots": auto_scout_file_snapshots,
            "scout_snapshots_analyzed": scout_snapshots_analyzed,
            "opponent_observations_analyzed": len(observations),
            "combat_truth_corpus_files": len(corpus_files),
            "combat_truth_combats_analyzed": combat_truth_combats_analyzed,
            "deploy_dirs_included": deploy_dirs_discovered,
            "positioning_boards_analyzed": pos_boards,
        },
        "position_priors": {
            "used": priors_integrated,
            "status": pos_priors_info.get("status", "not_provided"),
            "path": pos_priors_info.get("path"),
            "sha256": pos_priors_info.get("sha256"),
            "samples": pos_priors_info.get("samples", 0),
            "metatft_records_reported": pos_priors_info.get("metatft_records_reported", 0),
        },
        **aux_provenance,
    }

    resolved_version = pool_version or f"pool_{resolved_patch}_{games_analyzed}g"
    return RealityCalibratedOpponentPool(
        schema_version=OPPONENT_POOL_SCHEMA_VERSION,
        pool_version=resolved_version,
        patch=resolved_patch,
        created_at=utc_now_iso(),
        source_paths=[str(p) for p in src_list],
        games_analyzed=games_analyzed,
        scout_snapshots_analyzed=scout_snapshots_analyzed,
        opponent_observations_analyzed=len(observations),
        meta_clusters=meta_clusters,
        trait_play_rates=trait_play_rates,
        stage_power_curves=stage_power_curves,
        rolldown_distribution=rolldown_dist,
        item_slam_stats=item_slam_stats,
        positioning_habits=positioning_habits,
        seat_profiles=seat_profiles,
        stage_cost_transition_schedule=stage_cost_transition_schedule,
        provenance=provenance,
    )


def _select_cost_aware_focus_trait(
    *,
    cluster_traits: Sequence[str],
    trait_cost_profiles: dict[str, dict[str, Any]],
    trait_play_rates: dict[str, float],
    used_focus: set[str],
    allow_low_cost: bool,
) -> str:
    """Selects a `board_focus` trait calibrated to prevent Stage 4-2 1-cost hoarding.

    In `crates/tft-macro-env/src/heuristic.rs`, `want_focus` gives a +3.5 score bonus and
    relaxes `econ_floor` by 10g for any shop unit matching `board_focus`. Choosing traits
    with zero 1-cost champions (or strong 4/5-cost carry lines) for Fast-8/Tempo/StandardEcon/
    CalibratedMeta/ExploiterRush seats empirically cuts Stage 4-2 1-cost share by ~15pp
    and raises board power compared to focusing low-cost traits like `Hyperpop` or `Frontman`.
    """
    if not trait_cost_profiles:
        for tr in cluster_traits:
            if tr not in used_focus:
                return tr
        return cluster_traits[0] if cluster_traits else "Balanced"

    if allow_low_cost:
        # Reroll seat intentionally targets an authentic meta cluster trait with carry upside
        for tr in cluster_traits:
            prof = trait_cost_profiles.get(tr)
            if prof and prof["mean_cost"] >= 2.25 and tr not in used_focus:
                return tr
        for tr in cluster_traits:
            if tr not in used_focus:
                return tr
        return cluster_traits[0] if cluster_traits else "KDA"

    # Non-reroll seats: prefer traits with 0 one-cost units and >= 3 units (or strong 4/5-cost core)
    # 1) First check cluster's own traits for a high-tier, zero-1-cost trait
    for tr in cluster_traits:
        prof = trait_cost_profiles.get(tr)
        if prof and prof["cost_1_count"] == 0 and prof["mean_cost"] >= 2.6 and tr not in used_focus:
            return tr

    # 2) Next rank all S19 zero-1-cost traits (strongly preferring full >=3-unit trait webs
    #    like Hitmaker/Choreographer/TrueDamage/EDM/Swiftstriker/Encore before 2-unit splashes)
    zero_1c_candidates: list[tuple[float, str]] = []
    for tr, prof in trait_cost_profiles.items():
        if tr in used_focus:
            continue
        if prof["cost_1_count"] == 0 and prof["count"] >= 2 and prof["cost_4_5_count"] >= 1:
            pr = float(trait_play_rates.get(tr, 0.0))
            in_cluster = 1.0 if tr in cluster_traits else 0.0
            full_web_bonus = 6.0 if prof["count"] >= 3 else 0.0
            score = (
                full_web_bonus
                + in_cluster * 3.0
                + prof["cost_4_5_count"] * 1.4
                + prof["mean_cost"] * 0.7
                + min(prof["count"], 6) * 0.65
                + pr * 8.0
            )
            zero_1c_candidates.append((score, tr))
    if zero_1c_candidates:
        zero_1c_candidates.sort(key=lambda kv: (-kv[0], kv[1]))
        return zero_1c_candidates[0][1]

    # 3) Fallback: highest mean-cost trait with <= 1 one-cost unit
    low_1c_candidates: list[tuple[float, str]] = []
    for tr, prof in trait_cost_profiles.items():
        if tr in used_focus:
            continue
        if prof["cost_1_count"] <= 1 and prof["cost_4_5_count"] >= 1:
            score = prof["mean_cost"] * 1.5 + prof["cost_4_5_count"] * 1.2 + float(trait_play_rates.get(tr, 0.0)) * 5.0
            low_1c_candidates.append((score, tr))
    if low_1c_candidates:
        low_1c_candidates.sort(key=lambda kv: (-kv[0], kv[1]))
        return low_1c_candidates[0][1]

    return cluster_traits[0] if cluster_traits else "Choreographer"


def _build_7_seat_profiles(
    *,
    meta_clusters: list[MetaCompCluster],
    rolldown_dist: RollDownDistribution,
    item_slam_stats: ItemSlamStats,
    champs_meta: Optional[dict[str, dict[str, Any]]] = None,
    trait_play_rates: Optional[dict[str, float]] = None,
) -> list[OpponentSeatProfile]:
    """Allocates 7 diverse reality-calibrated lobby seats (`1..7`) for Rust `VecMacroEnv`.

    Guarantees full 5-archetype diversity (`TempoAggressive`, `CalibratedMeta`, `StandardEcon`,
    `Reroll`, and dedicated seat-7 `ExploiterRush`), uses cost-tier-aware high-tier `board_focus`
    to minimize Stage 4-2 1-cost retention, and preserves real meta cluster proportions.
    """
    slam_base = _clamp(item_slam_stats.early_slam_bias, 0.45, 0.92)
    early_rd = _clamp(rolldown_dist.early_rolldown_rate, 0.15, 0.85)
    mid_rd = _clamp(rolldown_dist.mid_rolldown_rate, 0.15, 0.85)
    trait_cost_profiles = _compute_trait_cost_profiles(champs_meta or {})
    play_rates = trait_play_rates or {}

    if not meta_clusters:
        # Fallback balanced 7-seat S19 calibrated pool when no trajectory files exist yet
        defaults = [
            ("TempoAggressive", 20, 0.88, 0.20, min(0.95, slam_base + 0.08), "Choreographer"),
            ("CalibratedMeta", 25, 0.82, 0.30, slam_base, "Hitmaker"),
            ("StandardEcon", 35, 0.74, 0.18, max(0.70, slam_base - 0.06), "TrueDamage"),
            ("CalibratedMeta", 25, 0.80, 0.32, slam_base, "EDM"),
            ("TempoAggressive", 20, 0.86, 0.25, min(0.95, slam_base + 0.08), "Swiftstriker"),
            ("Reroll", 35, 0.55, 0.82, slam_base, "KDA"),
            ("ExploiterRush", 15, 0.94, 0.55, min(0.96, slam_base + 0.12), "EightBit"),
        ]
        return [
            OpponentSeatProfile(
                seat_slot=i + 1,
                archetype_name=f"{st}_{bf}",
                style=st,
                econ_target_gold=eg,
                aggression=ag,
                reroll_bias=rb,
                slam_item_bias=sb,
                board_focus=bf,
                target_traits=[bf],
                cluster_id=f"default_{i}",
                weight=1.0 / 7.0,
            )
            for i, (st, eg, ag, rb, sb, bf) in enumerate(defaults)
        ]

    # Allocate seats 1..6 proportionally across discovered meta clusters
    seat_slots_for_meta = 6
    raw_counts = [c.play_rate * seat_slots_for_meta for c in meta_clusters]
    alloc = [int(math.floor(x)) for x in raw_counts]
    for i in range(min(len(alloc), seat_slots_for_meta)):
        if alloc[i] == 0 and sum(alloc) < seat_slots_for_meta:
            alloc[i] = 1
    while sum(alloc) < seat_slots_for_meta:
        rem = [raw_counts[i] - alloc[i] for i in range(len(meta_clusters))]
        best_i = max(range(len(meta_clusters)), key=lambda i: (rem[i], -i))
        alloc[best_i] += 1
    while sum(alloc) > seat_slots_for_meta:
        best_i = max(range(len(meta_clusters)), key=lambda i: (alloc[i], i))
        alloc[best_i] -= 1

    # Explicit 6-seat archetype template ensuring every lobby tests Fast-8 Tempo,
    # Calibrated Meta 4-1/4-2 roll-down, Fast-8/9 StandardEcon, and Slow-Roll Reroll
    # (plus Seat 7 ExploiterRush -> all 5 Rust styles represented in every lobby!).
    seat_style_plan: tuple[str, ...] = (
        "TempoAggressive",
        "CalibratedMeta",
        "StandardEcon",
        "CalibratedMeta",
        "TempoAggressive",
        "Reroll",
    )

    cluster_assignments: list[tuple[MetaCompCluster, int]] = []
    for cluster, count in zip(meta_clusters, alloc):
        for _ in range(count):
            cluster_assignments.append((cluster, count))
    cluster_assignments = cluster_assignments[:6]

    used_focus: set[str] = set()
    profiles: list[OpponentSeatProfile] = []
    for seat_idx, (cluster, count) in enumerate(cluster_assignments):
        seat_num = seat_idx + 1
        style = seat_style_plan[seat_idx]
        is_reroll = style == "Reroll"
        focus = _select_cost_aware_focus_trait(
            cluster_traits=cluster.core_traits,
            trait_cost_profiles=trait_cost_profiles,
            trait_play_rates=play_rates,
            used_focus=used_focus,
            allow_low_cost=is_reroll,
        )
        used_focus.add(focus)

        base_econ = int(round(_clamp(cluster.avg_gold_tier * 10.0, 15.0, 45.0)))
        if style == "TempoAggressive":
            # Levels aggressively to 7/8 on 3-2 / 4-1 without hoarding 1-cost pairs
            econ_gold = int(_clamp(min(base_econ, 25), 18, 25))
            agg = _clamp(0.84 + 0.08 * early_rd, 0.80, 0.92)
            reroll = _clamp(0.14 + 0.12 * mid_rd, 0.12, 0.30)
            slam = _clamp(slam_base + 0.08, 0.75, 0.95)
        elif style == "Reroll":
            # Slow-roll archetype (authentic lobby diversity)
            econ_gold = int(_clamp(max(35, min(42, base_econ + 5)), 35, 42))
            agg = _clamp(0.50 + 0.10 * early_rd, 0.45, 0.65)
            reroll = _clamp(0.76 + 0.12 * early_rd, 0.72, 0.88)
            slam = _clamp(slam_base, 0.70, 0.90)
        elif style == "StandardEcon":
            # Fast-8/9 econ cap-out with disciplined low early reroll_bias so it levels to 8 cleanly
            econ_gold = int(_clamp(max(30, min(38, base_econ)), 30, 38))
            agg = _clamp(0.74 + 0.08 * mid_rd, 0.70, 0.84)
            reroll = _clamp(0.15 + 0.10 * mid_rd, 0.12, 0.28)
            slam = _clamp(slam_base - 0.06, 0.68, 0.88)
        else:
            # CalibratedMeta: 4-1 / 4-2 roll-down carry archetype
            econ_gold = int(_clamp(min(base_econ, 28), 22, 28))
            agg = _clamp(0.80 + 0.08 * mid_rd, 0.76, 0.88)
            reroll = _clamp(0.22 + 0.16 * mid_rd, 0.18, 0.42)
            slam = _clamp(slam_base, 0.75, 0.92)

        target_traits = [focus] + [t for t in cluster.core_traits if t != focus]
        profiles.append(
            OpponentSeatProfile(
                seat_slot=seat_num,
                archetype_name=f"{style}_{focus}",
                style=style,
                econ_target_gold=econ_gold,
                aggression=agg,
                reroll_bias=reroll,
                slam_item_bias=slam,
                board_focus=focus,
                target_traits=target_traits[:4],
                cluster_id=cluster.cluster_id,
                weight=cluster.play_rate / max(1, count),
            )
        )

    # Seat 7: Dedicated high-tempo ExploiterRush profile (always last seat)
    exp_focus = _select_cost_aware_focus_trait(
        cluster_traits=meta_clusters[0].core_traits,
        trait_cost_profiles=trait_cost_profiles,
        trait_play_rates=play_rates,
        used_focus=used_focus,
        allow_low_cost=False,
    )
    profiles.append(
        OpponentSeatProfile(
            seat_slot=7,
            archetype_name=f"ExploiterRush_{exp_focus}",
            style="ExploiterRush",
            econ_target_gold=15,
            aggression=0.94,
            reroll_bias=_clamp(0.52 + 0.15 * early_rd, 0.50, 0.70),
            slam_item_bias=_clamp(slam_base + 0.12, 0.85, 0.96),
            board_focus=exp_focus,
            target_traits=[exp_focus] + [t for t in meta_clusters[0].core_traits if t != exp_focus][:2],
            cluster_id="exploiter_rush",
            weight=1.0 / 7.0,
        )
    )
    return profiles[:7]


def apply_opponent_pool_to_vec_env(
    vec_env: Any,
    pool: RealityCalibratedOpponentPool,
) -> bool:
    """Applies a `RealityCalibratedOpponentPool` to a Rust `tft_py.VecMacroEnv` via `set_opponent_mix`."""
    if not hasattr(vec_env, "set_opponent_mix"):
        return False
    vec_env.set_opponent_mix(pool.to_rust_opponent_mix_json())
    return True


# ---------------------------------------------------------------------------
# Empirical VecMacroEnv Stage 4-2 Opponent Realism Diagnostic Audit
# ---------------------------------------------------------------------------


def _run_single_vec_env_mix_probe(
    *,
    tft_py_mod: Any,
    data_dir: str | Path,
    champs_meta: dict[str, dict[str, Any]],
    label: str,
    mix_json: Optional[str],
    num_envs: int = 32,
    base_seed: int = 42000,
    max_steps: int = 450,
    target_rounds: Sequence[str] = ("3-2", "3-3", "4-1", "4-2", "4-3", "5-1"),
) -> dict[str, Any]:
    """Runs a deterministic read-only `VecMacroEnv` simulation and audits opponent boards by round."""
    env = tft_py_mod.VecMacroEnv(str(data_dir), num_envs=int(num_envs), base_seed=int(base_seed))
    env.set_auto_reset(False)
    if mix_json is not None and hasattr(env, "set_opponent_mix"):
        env.set_opponent_mix(mix_json)
    env.reset_batch()

    target_set = set(target_rounds)
    captured_by_sr: dict[str, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    prev_gt: dict[tuple[int, int], tuple[int, int, str]] = {}
    rolldowns: Counter[str] = Counter()
    obs_rounds: Counter[str] = Counter()
    seen_env_sr: set[tuple[int, str]] = set()
    steps_run = 0

    for _ in range(max_steps):
        steps_run += 1
        for ei in range(num_envs):
            pv = json.loads(env.get_player_view_json(ei))
            sr = str(pv.get("stage_round", ""))
            if not sr or (ei, sr) in seen_env_sr:
                continue
            seen_env_sr.add((ei, sr))
            st, _ = _parse_stage_round(sr)
            for o in pv.get("opponents", []):
                if not o.get("alive", True):
                    continue
                si = int(o.get("seat_idx", 0))
                obs_rounds[sr] += 1
                gt = int(o.get("gold_tier", 0))
                lvl = int(o.get("level", 1))
                prev = prev_gt.get((ei, si))
                if prev is not None and st >= 2:
                    pgt, plvl, psr = prev
                    if (pgt - gt) >= 2 and (lvl == plvl or (pgt - gt) >= 3):
                        rolldowns[psr] += 1
                prev_gt[(ei, si)] = (gt, lvl, sr)
                if sr in target_set:
                    captured_by_sr[sr][(ei, si)] = o
        if all(env.done_view()):
            break
        env.step_batch_heuristic()

    by_round: dict[str, dict[str, Any]] = {}
    for sr in target_rounds:
        d = captured_by_sr.get(sr, {})
        if not d:
            by_round[sr] = {"boards_analyzed": 0}
            continue
        levels: list[int] = []
        gold_tiers: list[int] = []
        unit_counts: list[int] = []
        item_counts: list[int] = []
        powers: list[float] = []
        cost_counts: Counter[int] = Counter()
        star_counts: Counter[int] = Counter()
        dup_boards = 0
        for o in d.values():
            levels.append(int(o.get("level", 1)))
            gold_tiers.append(int(o.get("gold_tier", 0)))
            units = list(o.get("units", []) or [])
            unit_counts.append(len(units))
            cids = [str(u.get("champion_id", "")) for u in units]
            if len(cids) != len(set(cids)):
                dup_boards += 1
            pwr = 0.0
            ic_total = 0
            for u in units:
                cid = str(u.get("champion_id", ""))
                cdef = champs_meta.get(cid)
                cost = int(cdef.get("cost", 1)) if cdef else 1
                st_u = int(u.get("star", 1))
                ic = len(u.get("items", []) or [])
                cost_counts[cost] += 1
                star_counts[st_u] += 1
                ic_total += ic
                sm = 1.0 if st_u == 1 else (2.6 if st_u == 2 else 6.0)
                pwr += (cost + 1.0) * sm + ic * 2.5
            item_counts.append(ic_total)
            powers.append(pwr)
        tot_u = sum(cost_counts.values()) or 1
        by_round[sr] = {
            "boards_analyzed": len(d),
            "mean_level": round(statistics.fmean(levels), 3),
            "mean_gold_tier": round(statistics.fmean(gold_tiers), 3),
            "mean_unit_count": round(statistics.fmean(unit_counts), 3),
            "mean_items_per_board": round(statistics.fmean(item_counts), 3),
            "mean_board_power": round(statistics.fmean(powers), 3),
            "mean_unit_cost": round(sum(k * v for k, v in cost_counts.items()) / tot_u, 4),
            "cost_1_rate": round(cost_counts.get(1, 0) / tot_u, 4),
            "cost_2_rate": round(cost_counts.get(2, 0) / tot_u, 4),
            "cost_3_rate": round(cost_counts.get(3, 0) / tot_u, 4),
            "cost_4_5_rate": round((cost_counts.get(4, 0) + cost_counts.get(5, 0)) / tot_u, 4),
            "duplicate_champ_board_rate": round(dup_boards / len(d), 4),
            "star_distribution": {str(k): v for k, v in sorted(star_counts.items())},
            "rolldown_rate": round(rolldowns[sr] / max(1, obs_rounds[sr]), 4),
        }

    s4_rd = sum(cnt for sr, cnt in rolldowns.items() if _parse_stage_round(sr)[0] == 4)
    s4_obs = sum(cnt for sr, cnt in obs_rounds.items() if _parse_stage_round(sr)[0] == 4)
    return {
        "label": label,
        "num_envs": num_envs,
        "base_seed": base_seed,
        "steps_run": steps_run,
        "stage4_rolldown_rate": round(s4_rd / max(1, s4_obs), 4),
        "top_rolldown_rounds": [
            {"stage_round": sr, "count": cnt} for sr, cnt in rolldowns.most_common(8)
        ],
        "by_round": by_round,
    }


def audit_opponent_mix_on_vec_macro_env(
    *,
    data_dir: str | Path,
    calibrated_mix: Sequence[dict[str, Any]],
    old_mix: Optional[Sequence[dict[str, Any]]] = None,
    num_envs: int = 32,
    base_seed: int = 42000,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs an empirical Stage 4-2 / 4-3 / 5-1 opponent realism audit on `tft_py.VecMacroEnv`.

    Compares `default_no_mix`, `old_pool_mix`, and `calibrated_mix`, and explicitly flags the
    hard structural ceiling in `crates/tft-macro-env/src/heuristic.rs` if Stage 4-2 1-cost
    retention remains above 25% or 4+5-cost share stays below 12%.
    """
    if tft_py_mod is None:
        from .g5_calibrator import import_tft_py

        tft_py_mod = import_tft_py()

    champs_meta, _, patch = _load_pack_lookup(data_dir)
    g5_cfg_p = Path(data_dir) / "g5_calibrated_config.json"

    default_res = _run_single_vec_env_mix_probe(
        tft_py_mod=tft_py_mod,
        data_dir=data_dir,
        champs_meta=champs_meta,
        label="default_no_mix",
        mix_json=None,
        num_envs=num_envs,
        base_seed=base_seed,
    )
    old_res = (
        _run_single_vec_env_mix_probe(
            tft_py_mod=tft_py_mod,
            data_dir=data_dir,
            champs_meta=champs_meta,
            label="old_pool_mix",
            mix_json=json.dumps(list(old_mix), separators=(",", ":")),
            num_envs=num_envs,
            base_seed=base_seed,
        )
        if old_mix is not None
        else None
    )
    new_res = _run_single_vec_env_mix_probe(
        tft_py_mod=tft_py_mod,
        data_dir=data_dir,
        champs_meta=champs_meta,
        label="calibrated_real_train_mix",
        mix_json=json.dumps(list(calibrated_mix), separators=(",", ":")),
        num_envs=num_envs,
        base_seed=base_seed,
    )

    def _delta(cur: dict[str, Any], ref: Optional[dict[str, Any]], sr: str) -> dict[str, Any]:
        if ref is None:
            return {}
        c = cur.get("by_round", {}).get(sr, {})
        r = ref.get("by_round", {}).get(sr, {})
        if not c.get("boards_analyzed") or not r.get("boards_analyzed"):
            return {}
        return {
            "mean_level_delta": round(c["mean_level"] - r["mean_level"], 3),
            "mean_unit_cost_delta": round(c["mean_unit_cost"] - r["mean_unit_cost"], 4),
            "cost_1_rate_delta": round(c["cost_1_rate"] - r["cost_1_rate"], 4),
            "cost_4_5_rate_delta": round(c["cost_4_5_rate"] - r["cost_4_5_rate"], 4),
            "mean_board_power_delta": round(c["mean_board_power"] - r["mean_board_power"], 3),
            "duplicate_champ_board_rate_delta": round(
                c["duplicate_champ_board_rate"] - r["duplicate_champ_board_rate"], 4
            ),
        }

    s42_new = new_res["by_round"].get("4-2", {})
    s51_new = new_res["by_round"].get("5-1", {})
    ceiling_hit = bool(
        s42_new.get("boards_analyzed", 0) > 0
        and (
            s42_new.get("cost_1_rate", 1.0) > 0.25
            or s42_new.get("cost_4_5_rate", 0.0) < 0.15
            or s42_new.get("mean_level", 0.0) < 7.0
            or s42_new.get("duplicate_champ_board_rate", 1.0) > 0.20
        )
    )

    return {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "patch": patch,
        "data_dir": str(data_dir),
        "g5_calibrated_config_sha256": _file_sha256(g5_cfg_p) if g5_cfg_p.is_file() else None,
        "num_envs": num_envs,
        "base_seed": base_seed,
        "comparisons": {
            "default_no_mix": default_res,
            "old_pool_mix": old_res,
            "calibrated_real_train_mix": new_res,
        },
        "delta_calibrated_vs_old_pool": {
            "4-2": _delta(new_res, old_res, "4-2"),
            "4-3": _delta(new_res, old_res, "4-3"),
            "5-1": _delta(new_res, old_res, "5-1"),
        },
        "delta_calibrated_vs_default": {
            "4-2": _delta(new_res, default_res, "4-2"),
            "4-3": _delta(new_res, default_res, "4-3"),
            "5-1": _delta(new_res, default_res, "5-1"),
        },
        "rust_heuristic_ceiling_audit": {
            "ceiling_detected": ceiling_hit,
            "calibrated_stage_4_2_cost_1_rate": s42_new.get("cost_1_rate"),
            "calibrated_stage_4_2_cost_4_5_rate": s42_new.get("cost_4_5_rate"),
            "calibrated_stage_4_2_mean_level": s42_new.get("mean_level"),
            "calibrated_stage_4_2_dup_rate": s42_new.get("duplicate_champ_board_rate"),
            "calibrated_stage_5_1_cost_1_rate": s51_new.get("cost_1_rate"),
            "calibrated_stage_5_1_cost_4_5_rate": s51_new.get("cost_4_5_rate"),
            "challenger_stage_4_2_target_cost_1_max": CHALLENGER_COST_TRANSITION_TARGETS["4-2"]["target_cost_1_max_rate"],
            "challenger_stage_4_2_target_cost_4_5_min": CHALLENGER_COST_TRANSITION_TARGETS["4-2"]["target_cost_4_5_min_rate"],
            "suspected_rust_root_causes": [
                "heuristic.rs L810-829 (pair_eager): owned_copies counts 2* as 3 copies, so owned>=2 stays true for already-2* 1-costs and buys 4th-6th 1-cost copies (score 25+) over 4-costs (score 6.4), causing 75-94% duplicate-champion boards.",
                "heuristic.rs L528-547 & L761-770 (unit_power_score/swap): itemized 2* 1-cost scores 10.1-12.6, blocking 1* 4/5-costs (5.0-6.0) and even 2* 4-costs (13.0) from exceeding w_sc+1.2.",
                "heuristic.rs L774-785 & L896-937 (econ_floor/BuyXp/RefreshShop): BuyShop executes before BuyXp, and there is no Stage 3-2/4-1/4-2 roll-down trigger lowering econ_floor after hitting level 7/8.",
                "heuristic.rs L940-958 (bench sell): only sells star==1 && owned==1 when bench>=8; never sells 1-cost pairs or 2* 1-cost item holders in Stage 4+.",
            ]
            if ceiling_hit
            else [],
        },
    }


def calibrate_real_train_opponent_pool(
    *,
    repo_root: str | Path = Path("E:/TFT"),
    out_dir: Optional[str | Path] = None,
    pool_version: str = "real_train_pool_v1",
    position_priors_path: Optional[str | Path] = None,
    metatft_positions_dir: Optional[str | Path] = None,
    old_mix_path: Optional[str | Path] = None,
    num_clusters: int = 5,
    run_vec_env_audit: bool = True,
    audit_num_envs: int = 64,
    audit_base_seed: int = 42000,
) -> dict[str, Any]:
    """Runs the complete multi-source real-train opponent calibration pipeline and materializes:
      1. `reality_calibrated_pool.json`
      2. `reality_calibrated_rust_mix.json`
      3. `calibration_diagnostics.json` (when `run_vec_env_audit=True`)
    """
    root = Path(repo_root)
    data_dir = root / "data" / "s19_19.1b"
    m3_dir = root / "data" / "m3_artifacts"
    m4_dir = root / "data" / "m4_artifacts"
    m5_dir = root / "data" / "m5_artifacts"
    resolved_out = Path(out_dir) if out_dir is not None else (m5_dir / "real_train" / "opponent_pools")
    resolved_out.mkdir(parents=True, exist_ok=True)

    resolved_priors = (
        Path(position_priors_path)
        if position_priors_path is not None
        else (m5_dir / "real_train" / "positions" / "position_priors_by_stage.json")
    )
    resolved_metatft = (
        Path(metatft_positions_dir)
        if metatft_positions_dir is not None
        else (root / "data" / "metatft_positions")
    )
    resolved_old_mix = (
        Path(old_mix_path)
        if old_mix_path is not None
        else (m5_dir / "opponent_pools" / "pool_19.1b_iter2_rust_mix.json")
    )

    sources: list[Path] = []
    if m3_dir.is_dir():
        sources.append(m3_dir)
    if m5_dir.is_dir():
        sources.append(m5_dir)

    pool = calibrate_opponent_pool_from_trajectories(
        sources,
        data_dir=data_dir,
        pool_version=pool_version,
        num_clusters=num_clusters,
        include_sibling_combat_truth=True,
        position_priors_path=resolved_priors,
        metatft_positions_dir=resolved_metatft,
        m4_artifacts_dir=m4_dir,
        m3_g5_report_dir=m3_dir / "g5_report",
        recursive_deploy_scan=True,
    )

    pool_path = pool.save(resolved_out / "reality_calibrated_pool.json")
    rust_mix = pool.to_rust_opponent_mix()
    rust_mix_path = resolved_out / "reality_calibrated_rust_mix.json"
    rust_mix_path.write_text(
        json.dumps(rust_mix, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    diagnostics: Optional[dict[str, Any]] = None
    diagnostics_path: Optional[Path] = None
    if run_vec_env_audit:
        old_mix_payload: Optional[list[dict[str, Any]]] = None
        old_mix_source_label: str = "legacy_m5_demo_builtin"
        if old_mix_path is not None and resolved_old_mix.is_file():
            try:
                old_mix_payload = json.loads(resolved_old_mix.read_text(encoding="utf-8"))
                old_mix_source_label = str(resolved_old_mix)
            except Exception:
                old_mix_payload = None
        if old_mix_payload is None:
            # Always compare against the immutable legacy M5 demo mix (5x CalibratedMeta on
            # low-cost traits) so A/B deltas stay meaningful even after `opponent_pools/` is refreshed.
            old_mix_payload = [dict(row) for row in LEGACY_M5_DEMO_RUST_MIX]
            old_mix_source_label = "LEGACY_M5_DEMO_RUST_MIX (02:06:17 pre-calibration baseline)"
        diagnostics = audit_opponent_mix_on_vec_macro_env(
            data_dir=data_dir,
            calibrated_mix=rust_mix,
            old_mix=old_mix_payload,
            num_envs=audit_num_envs,
            base_seed=audit_base_seed,
        )
        diagnostics["pool_version"] = pool.pool_version
        diagnostics["pool_sha256"] = pool.pool_sha256
        diagnostics["old_mix_path"] = old_mix_source_label
        diagnostics["calibrated_mix_path"] = str(rust_mix_path)
        diagnostics["provenance_summary"] = {
            "pool_source": pool.provenance.get("pool_source"),
            "ladder_type": pool.provenance.get("ladder_type"),
            "is_real_server_ladder": pool.provenance.get("is_real_server_ladder", False),
            "metatft_positions_used": pool.provenance.get("metatft_positions_used", False),
            "metatft_positions_status": pool.provenance.get("metatft_positions_status"),
            "metatft_positions_count": pool.provenance.get("metatft_positions_count", 0),
            "metatft_matches_count": (pool.provenance.get("metatft_positions_details") or {}).get("matches_count", 0),
            "metatft_mapped_units": (pool.provenance.get("metatft_positions_details") or {}).get("mapped_champion_units", 0),
            "metatft_unmapped_units": (pool.provenance.get("metatft_positions_details") or {}).get("unmapped_champion_units", 0),
            "games_analyzed": pool.games_analyzed,
            "scout_snapshots_analyzed": pool.scout_snapshots_analyzed,
            "opponent_observations_analyzed": pool.opponent_observations_analyzed,
            "position_priors_used": pool.positioning_habits.position_priors_integrated,
        }
        diagnostics["metatft_real_stage_cost_benchmarks"] = (
            pool.provenance.get("metatft_positions_details") or {}
        ).get("stage_cost_benchmarks", {})
        diagnostics["metatft_real_rolldown_benchmark"] = (
            pool.provenance.get("metatft_positions_details") or {}
        ).get("rolldown_benchmark", {})
        diagnostics_path = resolved_out / "calibration_diagnostics.json"
        diagnostics_path.write_text(
            json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return {
        "pool": pool,
        "pool_path": str(pool_path),
        "rust_mix_path": str(rust_mix_path),
        "diagnostics": diagnostics,
        "diagnostics_path": str(diagnostics_path) if diagnostics_path is not None else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="AutoTFT Reality-Calibrated Opponent Pool & VecMacroEnv Stage 4-2 Audit"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (default: auto-detected E:\\TFT)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <repo-root>/data/m5_artifacts/real_train/opponent_pools)",
    )
    parser.add_argument(
        "--pool-version",
        type=str,
        default="real_train_pool_v1",
        help="Version tag for the calibrated opponent pool",
    )
    parser.add_argument(
        "--position-priors",
        type=Path,
        default=None,
        help="Optional path to position_priors_by_stage.json",
    )
    parser.add_argument(
        "--metatft-dir",
        type=Path,
        default=None,
        help="Optional path to data/metatft_positions directory (read-only)",
    )
    parser.add_argument(
        "--num-clusters",
        type=int,
        default=5,
        help="Number of cosine k-means++ meta clusters",
    )
    parser.add_argument(
        "--skip-vec-env-audit",
        action="store_true",
        help="Skip VecMacroEnv empirical Stage 4-2 diagnostic simulation",
    )
    parser.add_argument(
        "--audit-envs",
        type=int,
        default=64,
        help="Number of parallel VecMacroEnv environments for Stage 4-2 diagnostic audit (>=50 per Rubric v1.0)",
    )
    parser.add_argument(
        "--audit-seed",
        type=int,
        default=42000,
        help="Base seed for VecMacroEnv Stage 4-2 diagnostic audit",
    )
    args = parser.parse_args(argv)

    res = calibrate_real_train_opponent_pool(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        pool_version=args.pool_version,
        position_priors_path=args.position_priors,
        metatft_positions_dir=args.metatft_dir,
        num_clusters=args.num_clusters,
        run_vec_env_audit=not args.skip_vec_env_audit,
        audit_num_envs=args.audit_envs,
        audit_base_seed=args.audit_seed,
    )
    pool: RealityCalibratedOpponentPool = res["pool"]
    summary = {
        "pool_version": pool.pool_version,
        "pool_sha256": pool.pool_sha256,
        "pool_path": res["pool_path"],
        "rust_mix_path": res["rust_mix_path"],
        "diagnostics_path": res["diagnostics_path"],
        "games_analyzed": pool.games_analyzed,
        "scout_snapshots_analyzed": pool.scout_snapshots_analyzed,
        "opponent_observations_analyzed": pool.opponent_observations_analyzed,
        "pool_source": pool.provenance.get("pool_source"),
        "ladder_type": pool.provenance.get("ladder_type"),
        "metatft_positions_used": pool.provenance.get("metatft_positions_used"),
        "metatft_positions_count": pool.provenance.get("metatft_positions_count"),
        "position_priors_used": pool.positioning_habits.position_priors_integrated,
    }
    if res["diagnostics"]:
        summary["stage_4_2_delta_vs_old"] = res["diagnostics"]["delta_calibrated_vs_old_pool"].get("4-2", {})
        summary["rust_heuristic_ceiling_detected"] = res["diagnostics"]["rust_heuristic_ceiling_audit"]["ceiling_detected"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
