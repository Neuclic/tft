"""Multi-Source Positioning Data Ingestion & Stage/Role Prior Builder (PLAN_v3.0 §9.2 G5, §11 M5).

Read-only ingestion across local AutoTFT artifacts and optional external MetaTFT sidecar files:
  1. `data/m3_artifacts/combat_truth_corpus.json` & `data/m3_artifacts/combat_truth/combat_*.json`
  2. `data/m3_artifacts/trajectories/game_*.jsonl`
  3. `data/m5_artifacts/deploy_*/{auto_scout_snapshots.jsonl, combat_truth_corpus.json, combat_truth/combat_*.json, trajectories/game_*.jsonl}`
  4. `data/s19_19.1b/{champions,items,traits_and_augments,manifest,g5_calibrated_config}.json` (read-only enrichment & G5 lock)
  5. `data/metatft_positions/{raw,derived,*}` (incremental schema-tolerant adapter; honestly records
     `missing` / `empty_directory` with `metatft_records=0` when absent/empty — NEVER fabricates data!)

Produces under `out_dir` (default `E:\\TFT\\data\\m5_artifacts\\real_train\\positions\\`):
  - `position_samples.jsonl`         Normalized deduplicated `PositionSample` stream with provenance
  - `position_priors_by_stage.json`  Stage / round / role / carry / tank / trait 4x7 tile heatmaps,
                                     provenance splits (`local_gui_bridge` vs `external_metatft`),
                                     and G5 positioning alignment summary
  - `ingest_manifest.json`           Exact file/record/dedup/filter/unmapped provenance manifest
  - `ingest_state.json`              Incremental file watermark state (path + size + mtime_ns + sha256)

Pure Python 3.11 stdlib only. Strictly read-only on all source directories.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Iterable, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Constants & Schema Metadata
# ---------------------------------------------------------------------------

POSITION_INGEST_SCHEMA_VERSION = 1

PROVENANCE_M3_COMBAT_TRUTH = "m3_combat_truth"
PROVENANCE_M3_TRAJECTORY = "m3_trajectory"
PROVENANCE_M5_AUTO_SCOUT = "m5_auto_scout"
PROVENANCE_M5_COMBAT_TRUTH = "m5_combat_truth"
PROVENANCE_M5_TRAJECTORY = "m5_trajectory"
PROVENANCE_METATFT = "metatft_positions"

VALID_PROVENANCE_SOURCES: tuple[str, ...] = (
    PROVENANCE_M3_COMBAT_TRUTH,
    PROVENANCE_M3_TRAJECTORY,
    PROVENANCE_M5_AUTO_SCOUT,
    PROVENANCE_M5_COMBAT_TRUTH,
    PROVENANCE_M5_TRAJECTORY,
    PROVENANCE_METATFT,
)

# Priority order when deduplicating identical board snapshots across files/sources
# (lower number = higher priority / richer metadata kept as canonical record)
_SOURCE_PRIORITY: dict[str, int] = {
    PROVENANCE_M3_COMBAT_TRUTH: 10,
    PROVENANCE_M5_COMBAT_TRUTH: 10,
    PROVENANCE_M5_AUTO_SCOUT: 20,
    PROVENANCE_M3_TRAJECTORY: 30,
    PROVENANCE_M5_TRAJECTORY: 30,
    PROVENANCE_METATFT: 15,
}

_METATFT_SUBKIND_PRIORITY: dict[str, int] = {
    "derived_boards": 11,
    "raw_match": 12,
    "derived_combat_corpus": 13,
    "generic_external": 14,
}

_STAGE_BUCKETS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6+")
_KEY_TACTICAL_ROUNDS: tuple[str, ...] = ("2-1", "2-5", "3-2", "3-5", "4-1", "4-2", "4-5", "5-1", "6-1")

_METATFT_IGNORED_DIRS: frozenset[str] = frozenset({"logs", "state", "__pycache__", ".git"})
_METATFT_IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        "index.jsonl",
        "export_summary.json",
        "players.json",
        "matches.json",
        "status.json",
        "stop",
        "readme.md",
        "flywheel_ingest.md",
    }
)
_SUPPORTED_DATA_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".ndjson"})

_CHAMP_ALIASES: dict[str, str] = {
    "seraphineindie": "TFT19_Seraphine",
    "seraphinerisingstar": "TFT19_Seraphine",
    "seraphinesuperstar": "TFT19_Seraphine",
}

_CELL_RE = re.compile(r"^cell_(\d+)$", flags=re.IGNORECASE)
_SEAT_RE = re.compile(r"Seat(\d+)", flags=re.IGNORECASE)
_STAGE_ROUND_RE = re.compile(r"^(\d+)-(\d+)$")

_CARRY_ROLES: frozenset[str] = frozenset({"Marksman", "Caster", "Assassin", "Specialist"})
_RANGED_CARRY_ROLES: frozenset[str] = frozenset({"Marksman", "Caster"})
_TANK_ROLES: frozenset[str] = frozenset({"Tank", "Fighter"})


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_stage_round(
    stage_round: Any = None,
    stage: Any = None,
    round_num: Any = None,
) -> tuple[int, int, str]:
    sr_str = str(stage_round or "").strip()
    m = _STAGE_ROUND_RE.match(sr_str)
    if m:
        s = int(m.group(1))
        r = int(m.group(2))
        return s, r, f"{s}-{r}"
    s_int = _safe_int(stage, 0) or 0
    r_int = _safe_int(round_num, 0) or 0
    if s_int > 0 and r_int > 0:
        return s_int, r_int, f"{s_int}-{r_int}"
    if s_int > 0:
        return s_int, max(1, r_int), f"{s_int}-{max(1, r_int)}"
    return 0, 0, sr_str or "0-0"


def _stage_bucket(stage: int) -> str:
    if stage <= 1:
        return "1"
    if stage >= 6:
        return "6+"
    return str(stage)


def _infer_round_type(stage: int, round_num: int, explicit: Optional[str] = None) -> str:
    if explicit:
        up = str(explicit).strip().upper()
        if up in ("PVP", "PVE"):
            return up
    if stage <= 1:
        return "PVE"
    if round_num == 7:
        return "PVE"
    return "PVP"


def _rel_path_str(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _extract_seat_idx(player_name: Optional[str]) -> Optional[int]:
    if not player_name:
        return None
    m = _SEAT_RE.search(str(player_name))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Datapack & G5 Config Context (Read-Only)
# ---------------------------------------------------------------------------


@dataclass
class DatapackContext:
    data_dir: Path
    patch: str
    set_id: str
    board_geometry: dict[str, Any]
    champions_by_id: dict[str, dict[str, Any]]
    champ_lookup: dict[str, str]
    items_by_id: dict[str, dict[str, Any]]
    item_lookup: dict[str, str]
    trait_ids: set[str]
    g5_config_path: Path
    g5_config: dict[str, Any]
    g5_config_sha256: str
    datapack_hashes: dict[str, str]

    def map_champion_id(self, raw_cid: Optional[str], raw_metatft_name: Optional[str] = None) -> Optional[str]:
        if raw_cid:
            cid = str(raw_cid).strip()
            if cid in self.champions_by_id:
                return cid
            mapped = self._map_name_string(cid, self.champ_lookup, is_champ=True)
            if mapped:
                return mapped
        if raw_metatft_name:
            return self._map_name_string(str(raw_metatft_name), self.champ_lookup, is_champ=True)
        return None

    def map_item_id(self, raw_item: Optional[str]) -> Optional[str]:
        if not raw_item:
            return None
        it = str(raw_item).strip()
        if it in self.items_by_id:
            return it
        n = it[3:] if it.startswith("DA_") else it
        n = n.replace("Component_", "")
        k = _norm_key(n)
        if k in self.item_lookup:
            return self.item_lookup[k]
        m = re.match(r"^(.*?)_?radiant$", n, flags=re.IGNORECASE)
        if m:
            k2 = "radiant" + _norm_key(m.group(1))
            if k2 in self.item_lookup:
                return self.item_lookup[k2]
        return None

    @staticmethod
    def _map_name_string(name: str, lookup: dict[str, str], *, is_champ: bool) -> Optional[str]:
        n = name.strip()
        if not n:
            return None
        if n.startswith("DA_"):
            n = n[3:]
        if n.startswith("TFT19_"):
            n = n[6:]
        key = _norm_key(n).replace("19", "")
        if is_champ and key in _CHAMP_ALIASES:
            return _CHAMP_ALIASES[key]
        if key in lookup:
            return lookup[key]
        key2 = key[2:] if key.startswith("19") else key
        if key2 in lookup:
            return lookup[key2]
        key3 = re.sub(r"19$", "", key2)
        if key3 in lookup:
            return lookup[key3]
        return None


def load_datapack_context(data_dir: Path) -> DatapackContext:
    """Loads S19 champions/items/traits/manifest and locked `g5_calibrated_config.json` read-only."""
    champions_p = data_dir / "champions.json"
    items_p = data_dir / "items.json"
    traits_p = data_dir / "traits_and_augments.json"
    manifest_p = data_dir / "manifest.json"
    g5_p = data_dir / "g5_calibrated_config.json"

    datapack_hashes: dict[str, str] = {}
    for fp in (champions_p, items_p, traits_p, manifest_p, g5_p):
        if fp.is_file():
            datapack_hashes[fp.name] = _file_sha256(fp)

    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    patch = str(manifest.get("patch", "unknown"))
    set_id = str(manifest.get("set_id", "S19"))
    board_cfg = dict(manifest.get("board", {}) or {})
    board_geometry = {
        "rows": int(board_cfg.get("rows", 8)),
        "cols": int(board_cfg.get("cols", 7)),
        "player_rows": 4,
        "player_cols": 7,
        "player_tiles": 28,
        "base_move_sec_per_hex": float(board_cfg.get("base_move_sec_per_hex", 0.45)),
    }

    champions_by_id: dict[str, dict[str, Any]] = {}
    champ_lookup: dict[str, str] = {}
    if champions_p.is_file():
        raw_champs = json.loads(champions_p.read_text(encoding="utf-8"))
        champ_list = raw_champs if isinstance(raw_champs, list) else raw_champs.get("champions", [])
        for c in champ_list:
            if not isinstance(c, dict) or not c.get("id"):
                continue
            cid = str(c["id"])
            champions_by_id[cid] = c
            champ_lookup[_norm_key(cid.replace("TFT19_", ""))] = cid
            if c.get("name"):
                champ_lookup[_norm_key(str(c["name"]))] = cid

    items_by_id: dict[str, dict[str, Any]] = {}
    item_lookup: dict[str, str] = {}
    if items_p.is_file():
        raw_items = json.loads(items_p.read_text(encoding="utf-8"))
        item_list = raw_items if isinstance(raw_items, list) else raw_items.get("items", [])
        for it in item_list:
            if not isinstance(it, dict) or not it.get("id"):
                continue
            iid = str(it["id"])
            items_by_id[iid] = it
            item_lookup[_norm_key(iid.replace("TFT_Item_", "").replace("TFT19_Item_", ""))] = iid
            if it.get("name"):
                item_lookup[_norm_key(str(it["name"]))] = iid

    trait_ids: set[str] = set()
    if traits_p.is_file():
        raw_ta = json.loads(traits_p.read_text(encoding="utf-8"))
        for t in (raw_ta.get("traits", []) if isinstance(raw_ta, dict) else []):
            if isinstance(t, dict) and t.get("id"):
                trait_ids.add(str(t["id"]))

    g5_cfg = json.loads(g5_p.read_text(encoding="utf-8")) if g5_p.is_file() else {}
    g5_sha = datapack_hashes.get("g5_calibrated_config.json", "")

    return DatapackContext(
        data_dir=data_dir,
        patch=patch,
        set_id=set_id,
        board_geometry=board_geometry,
        champions_by_id=champions_by_id,
        champ_lookup=champ_lookup,
        items_by_id=items_by_id,
        item_lookup=item_lookup,
        trait_ids=trait_ids,
        g5_config_path=g5_p,
        g5_config=g5_cfg,
        g5_config_sha256=g5_sha,
        datapack_hashes=datapack_hashes,
    )


# ---------------------------------------------------------------------------
# Coordinate & Unit Normalization
# ---------------------------------------------------------------------------


def cell_to_local_rc(cell: Any) -> Optional[tuple[int, int]]:
    """Converts Overwolf/MetaTFT `cell_1..cell_28` to player-local `(row in 0..3, col in 0..6)`.

    `cell_1..7` = backline row D (`row=3`); `cell_22..28` = frontline row A (`row=0`).
    """
    if cell is None:
        return None
    m = _CELL_RE.match(str(cell).strip())
    if not m:
        return None
    idx = int(m.group(1)) - 1
    if not (0 <= idx < 28):
        return None
    depth_from_back = idx // 7  # 0=D(back) .. 3=A(front)
    return 3 - depth_from_back, idx % 7


def normalize_unit_coords(
    unit: Mapping[str, Any],
    *,
    is_blue_global_coords: bool = False,
) -> Optional[tuple[int, int, int]]:
    """Normalizes unit coordinates to player-local `(row in 0..3, col in 0..6, tile_id in 0..27)`.

    Supports:
    - Player-local `(row 0..3, col 0..6)` where `row=0` is frontline, `row=3` is backline
    - Blue-global `(row 4..7, col 0..6)` where `row=4` is frontline, `row=7` is backline
    - Overwolf `cell_1..cell_28`
    - Flat `tile_id` / `tile` / `hex_id` (`0..27` local or `28..55` Blue-global)
    """
    r = _safe_int(unit.get("row"))
    c = _safe_int(unit.get("col"))

    if r is None or c is None:
        cell_rc = cell_to_local_rc(unit.get("cell"))
        if cell_rc is not None:
            r, c = cell_rc
            return r, c, r * 7 + c

    if r is None or c is None:
        tid = _safe_int(unit.get("tile_id", unit.get("tile", unit.get("hex_id"))))
        if tid is not None:
            if 0 <= tid < 28:
                r, c = tid // 7, tid % 7
            elif 28 <= tid < 56:
                local_tid = tid - 28
                r, c = local_tid // 7, local_tid % 7
            else:
                return None

    if r is None or c is None:
        return None

    is_local = bool(unit.get("is_player_local_coords", False))
    if (is_blue_global_coords or not is_local) and 4 <= r <= 7:
        r = r - 4

    if not (0 <= r <= 3 and 0 <= c <= 6):
        return None
    return r, c, r * 7 + c


def _extract_raw_item_list(unit: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Returns `(mapped_or_raw_items, raw_metatft_items)` from a unit dict."""
    items_raw: list[str] = []
    if isinstance(unit.get("items"), list):
        for x in unit["items"]:
            if x:
                items_raw.append(str(x))
    metatft_items_raw: list[str] = []
    if isinstance(unit.get("metatft_items"), list):
        for x in unit["metatft_items"]:
            if x:
                metatft_items_raw.append(str(x))
    for slot_k in ("item_1", "item_2", "item_3"):
        val = unit.get(slot_k)
        if val:
            metatft_items_raw.append(str(val))
    return items_raw, metatft_items_raw


def normalize_board_units(
    raw_units: Sequence[Any],
    dp: DatapackContext,
    *,
    is_blue_global_coords: bool = False,
) -> dict[str, Any]:
    """Normalizes and enriches a board's unit list against S19 datapack.

    Transparently filters `champion_id == null` / non-S19 units while counting
    mapped vs unmapped units & items so provenance is 100% honest.
    """
    units_out: list[dict[str, Any]] = []
    unmapped_champ_names: list[str] = []
    unmapped_item_names: list[str] = []
    malformed_units = 0

    for u in raw_units:
        if not isinstance(u, Mapping):
            malformed_units += 1
            continue

        rc = normalize_unit_coords(u, is_blue_global_coords=is_blue_global_coords)
        if rc is None:
            malformed_units += 1
            continue
        row, col, tile_id = rc

        raw_cid = u.get("champion_id")
        if raw_cid is None:
            raw_cid = u.get("cid")
        raw_mname = u.get("metatft_name") or u.get("name") or u.get("unit")
        cid = dp.map_champion_id(
            str(raw_cid) if raw_cid is not None else None,
            str(raw_mname) if raw_mname is not None else None,
        )
        if cid is None:
            label = str(raw_mname or raw_cid or "UNKNOWN_NULL")
            unmapped_champ_names.append(label)
            continue

        cdef = dp.champions_by_id[cid]
        star_raw = _safe_int(u.get("star", u.get("tier", u.get("level"))), 1) or 1
        star = max(1, min(3, star_raw))

        items_raw, metatft_items_raw = _extract_raw_item_list(u)
        mapped_items: list[str] = []
        if items_raw:
            for it_s in items_raw:
                mit = dp.map_item_id(it_s)
                if mit:
                    mapped_items.append(mit)
                else:
                    unmapped_item_names.append(it_s)
        if not items_raw and metatft_items_raw:
            for it_s in metatft_items_raw:
                mit = dp.map_item_id(it_s)
                if mit:
                    mapped_items.append(mit)
                else:
                    unmapped_item_names.append(it_s)
        elif metatft_items_raw and isinstance(u.get("items"), list):
            # In derived/boards.jsonl, `items` may contain `None` aligned with `metatft_items`
            raw_slot_list = u.get("items", [])
            for idx, m_it in enumerate(metatft_items_raw):
                mapped_val = raw_slot_list[idx] if idx < len(raw_slot_list) else None
                if not mapped_val:
                    mit = dp.map_item_id(m_it)
                    if mit:
                        mapped_items.append(mit)
                    else:
                        unmapped_item_names.append(m_it)

        stats = cdef.get("stats", {}) if isinstance(cdef.get("stats"), dict) else {}
        units_out.append(
            {
                "champion_id": cid,
                "star": star,
                "row": row,
                "col": col,
                "tile_id": tile_id,
                "items": mapped_items,
                "cost": int(cdef.get("cost", 1)),
                "role": str(cdef.get("role", "Unknown")),
                "traits": [str(t) for t in (cdef.get("traits", []) or [])],
                "range_hex": int(stats.get("range_hex", 1)),
            }
        )

    units_out.sort(key=lambda x: (x["tile_id"], x["champion_id"], x["star"]))
    return {
        "units": units_out,
        "raw_unit_count": len(raw_units),
        "mapped_unit_count": len(units_out),
        "unmapped_unit_count": len(unmapped_champ_names),
        "unmapped_champ_names": unmapped_champ_names,
        "unmapped_item_names": unmapped_item_names,
        "malformed_units": malformed_units,
    }


# ---------------------------------------------------------------------------
# PositionSample Builder
# ---------------------------------------------------------------------------


def build_position_sample(
    *,
    source: str,
    is_external_metatft: bool,
    source_file: str,
    source_run: str,
    game_id: str,
    side: str,
    stage: int,
    round_num: int,
    stage_round: str,
    round_type: str,
    board_level: int,
    norm_units_info: Mapping[str, Any],
    dedup_key: str,
    priority: int,
    combat_outcome: Optional[dict[str, Any]] = None,
    seat_idx: Optional[int] = None,
    extra_meta: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Constructs a normalized `PositionSample` dictionary or returns `None` if board has 0 mapped units."""
    units: list[dict[str, Any]] = list(norm_units_info["units"])
    if not units:
        return None

    n = len(units)
    frontline_cnt = sum(1 for u in units if u["row"] <= 1)
    front_row0_cnt = sum(1 for u in units if u["row"] == 0)
    frontline_ratio = round(frontline_cnt / n, 6)
    solo_frontline = bool(front_row0_cnt == 1 and n >= 3)

    carry_positions: list[dict[str, Any]] = []
    tank_positions: list[dict[str, Any]] = []
    ranged_carries: list[dict[str, Any]] = []

    for u in units:
        is_ranged_carry = (u["range_hex"] >= 3) or (u["role"] in _RANGED_CARRY_ROLES)
        is_carry = (
            is_ranged_carry
            or (u["role"] in _CARRY_ROLES)
            or (len(u["items"]) >= 2 and u["role"] != "Tank")
        )
        is_tank = (u["role"] in _TANK_ROLES) or (u["range_hex"] <= 1 and u["role"] != "Assassin")

        pos_entry = {
            "champion_id": u["champion_id"],
            "tile_id": u["tile_id"],
            "row": u["row"],
            "col": u["col"],
            "role": u["role"],
            "cost": u["cost"],
            "star": u["star"],
            "item_count": len(u["items"]),
        }
        if is_ranged_carry:
            ranged_carries.append(u)
        if is_carry:
            carry_positions.append(pos_entry)
        if is_tank:
            tank_positions.append(pos_entry)

    carry_positions.sort(key=lambda x: (-x["item_count"], -x["cost"], -x["star"], x["tile_id"]))
    tank_positions.sort(key=lambda x: (-x["item_count"], -x["cost"], -x["star"], x["tile_id"]))

    if ranged_carries:
        corner_hits = sum(1 for u in ranged_carries if u["row"] == 3 and u["col"] in (0, 1, 5, 6))
        backline_corner_occupancy = round(corner_hits / len(ranged_carries), 6)
    else:
        row3_units = [u for u in units if u["row"] == 3]
        if row3_units:
            corner_hits = sum(1 for u in row3_units if u["col"] in (0, 1, 5, 6))
            backline_corner_occupancy = round(corner_hits / len(row3_units), 6)
        else:
            backline_corner_occupancy = 0.0

    exact_corner_occupied = any(u["row"] == 3 and u["col"] in (0, 6) for u in units)

    if n >= 2:
        dists: list[float] = []
        for i in range(n):
            ri, ci = units[i]["row"], units[i]["col"]
            for j in range(i + 1, n):
                dists.append((abs(ri - units[j]["row"]) + abs(ci - units[j]["col"])) / 9.0)
        clump_score = round(max(0.0, min(1.0, 1.0 - statistics.fmean(dists))), 6)
    else:
        clump_score = 1.0

    lr_bias = round(statistics.fmean((u["col"] - 3.0) / 3.0 for u in units), 6)
    if lr_bias < -0.10:
        mirror_side = "left"
    elif lr_bias > 0.10:
        mirror_side = "right"
    else:
        mirror_side = "center"

    eff_level = max(int(board_level or 0), int(norm_units_info["raw_unit_count"]), n)
    sample_id = _canonical_sha256({"source": source, "dedup_key": dedup_key})[:20]

    sample: dict[str, Any] = {
        "schema_version": POSITION_INGEST_SCHEMA_VERSION,
        "sample_id": sample_id,
        "dedup_key": dedup_key,
        "priority": int(priority),
        "source": source,
        "is_external_metatft": bool(is_external_metatft),
        "source_file": source_file,
        "source_run": source_run,
        "game_id": str(game_id),
        "side": side,
        "seat_idx": seat_idx,
        "stage": int(stage),
        "round_num": int(round_num),
        "stage_round": stage_round,
        "round_type": round_type,
        "board_level": int(eff_level),
        "units": units,
        "raw_unit_count": int(norm_units_info["raw_unit_count"]),
        "unmapped_unit_count": int(norm_units_info["unmapped_unit_count"]),
        "frontline_ratio": frontline_ratio,
        "solo_frontline": solo_frontline,
        "backline_corner_occupancy": backline_corner_occupancy,
        "exact_corner_occupied": exact_corner_occupied,
        "carry_positions": carry_positions,
        "tank_positions": tank_positions,
        "clump_score": clump_score,
        "mirror_side": mirror_side,
        "left_vs_right_bias": lr_bias,
        "combat_outcome": combat_outcome,
    }
    if extra_meta:
        sample["meta"] = extra_meta
    return sample


# ---------------------------------------------------------------------------
# Per-File Parsers (M3, M5, MetaTFT)
# ---------------------------------------------------------------------------


@dataclass
class FileParseResult:
    samples: list[dict[str, Any]] = field(default_factory=list)
    raw_records_extracted: int = 0
    malformed_records: int = 0
    empty_boards: int = 0
    dead_opponents_dropped: int = 0
    boards_empty_after_unmapped_filter: int = 0
    trajectory_prep_steps_scanned: int = 0
    trajectory_intra_board_shuffles_stripped: int = 0
    trajectory_intermediate_prep_steps_stripped: int = 0
    mapped_units: int = 0
    unmapped_units: int = 0
    unmapped_champion_counts: dict[str, int] = field(default_factory=dict)
    unmapped_item_counts: dict[str, int] = field(default_factory=dict)
    covered_combat_ids: set[str] = field(default_factory=set)
    covered_metatft_uuids: set[str] = field(default_factory=set)
    parse_error: Optional[str] = None


def _accumulate_unit_stats(res: FileParseResult, info: Mapping[str, Any]) -> None:
    res.mapped_units += int(info["mapped_unit_count"])
    res.unmapped_units += int(info["unmapped_unit_count"])
    for cname in info["unmapped_champ_names"]:
        res.unmapped_champion_counts[cname] = res.unmapped_champion_counts.get(cname, 0) + 1
    for iname in info["unmapped_item_names"]:
        res.unmapped_item_counts[iname] = res.unmapped_item_counts.get(iname, 0) + 1


def _parse_combat_record(
    combat: Mapping[str, Any],
    *,
    source: str,
    is_external_metatft: bool,
    source_file: str,
    source_run: str,
    scope_key: str,
    priority: int,
    dp: DatapackContext,
    res: FileParseResult,
    skip_metatft_uuids: Optional[set[str]] = None,
) -> None:
    matchup = combat.get("matchup")
    if not isinstance(matchup, Mapping):
        res.malformed_records += 1
        return

    combat_id = str(combat.get("combat_id") or "")
    if combat_id:
        res.covered_combat_ids.add(combat_id)

    game_id = str(combat.get("game_id", ""))
    if is_external_metatft and skip_metatft_uuids and game_id in skip_metatft_uuids:
        res.covered_metatft_uuids.add(game_id)
        return
    stage, round_num, sr = _parse_stage_round(
        combat.get("stage_round"),
        combat.get("stage", matchup.get("stage")),
        combat.get("round_num"),
    )
    round_type = _infer_round_type(stage, round_num, combat.get("round_type"))
    observed = combat.get("observed") if isinstance(combat.get("observed"), Mapping) else {}
    winner_side = observed.get("winner")

    for side_key in ("blue", "red"):
        side_obj = matchup.get(side_key)
        if not isinstance(side_obj, Mapping):
            continue
        raw_units = side_obj.get("units")
        if not isinstance(raw_units, list):
            res.malformed_records += 1
            continue
        res.raw_records_extracted += 1
        if not raw_units:
            res.empty_boards += 1
            continue

        norm_info = normalize_board_units(raw_units, dp, is_blue_global_coords=False)
        _accumulate_unit_stats(res, norm_info)
        if not norm_info["units"]:
            if norm_info["unmapped_unit_count"] > 0:
                res.boards_empty_after_unmapped_filter += 1
            else:
                res.empty_boards += 1
            continue

        seat_idx = _extract_seat_idx(side_obj.get("player_name"))
        if is_external_metatft:
            side_label = "self" if side_key == "blue" else "opponent"
            dedup_key = f"metatft|{game_id}|{sr}|{side_label}"
            outcome_label = combat.get("recorder_round_outcome")
            won: Optional[bool] = None
            if isinstance(outcome_label, str):
                ol = outcome_label.lower()
                if ol in ("victory", "win"):
                    won = True if side_label == "self" else False
                elif ol in ("defeat", "loss"):
                    won = False if side_label == "self" else True
            outcome = {
                "won": won,
                "winner_side": None,
                "outcome_label": outcome_label if side_label == "self" else None,
                "duration_sec": None,
                "self_remaining_hp": None,
                "opp_remaining_hp": None,
                "has_battle_stats": bool(combat.get("battle_stats")),
            }
        else:
            side_label = side_key
            seat_tag = f"seat_{seat_idx}" if seat_idx is not None else side_key
            dedup_key = f"{scope_key}|{game_id}|{sr}|{seat_tag}"
            won = None
            if isinstance(winner_side, str):
                ws = winner_side.strip().lower()
                if ws == side_key:
                    won = True
                elif ws in ("blue", "red"):
                    won = False
            outcome = None
            if observed:
                self_hp = observed.get("blue_remaining_hp" if side_key == "blue" else "red_remaining_hp")
                opp_hp = observed.get("red_remaining_hp" if side_key == "blue" else "blue_remaining_hp")
                outcome = {
                    "won": won,
                    "winner_side": str(winner_side) if winner_side is not None else None,
                    "outcome_label": "victory" if won is True else ("defeat" if won is False else "draw"),
                    "duration_sec": _safe_float(observed.get("duration_sec")),
                    "self_remaining_hp": _safe_float(self_hp),
                    "opp_remaining_hp": _safe_float(opp_hp),
                    "has_battle_stats": False,
                }

        sample = build_position_sample(
            source=source,
            is_external_metatft=is_external_metatft,
            source_file=source_file,
            source_run=source_run,
            game_id=game_id,
            side=side_label,
            stage=stage,
            round_num=round_num,
            stage_round=sr,
            round_type=round_type,
            board_level=len(raw_units),
            norm_units_info=norm_info,
            dedup_key=dedup_key,
            priority=priority,
            combat_outcome=outcome,
            seat_idx=seat_idx,
        )
        if sample is not None:
            res.samples.append(sample)


def parse_combat_truth_file(
    path: Path,
    *,
    source: str,
    is_external_metatft: bool,
    source_file: str,
    source_run: str,
    scope_key: str,
    priority: int,
    dp: DatapackContext,
) -> FileParseResult:
    res = FileParseResult()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        res.parse_error = f"{type(exc).__name__}: {exc}"
        return res

    if isinstance(payload, Mapping) and isinstance(payload.get("combats"), list):
        for c in payload["combats"]:
            if isinstance(c, Mapping):
                _parse_combat_record(
                    c,
                    source=source,
                    is_external_metatft=is_external_metatft,
                    source_file=source_file,
                    source_run=source_run,
                    scope_key=scope_key,
                    priority=priority,
                    dp=dp,
                    res=res,
                )
            else:
                res.malformed_records += 1
    elif isinstance(payload, Mapping) and "matchup" in payload:
        _parse_combat_record(
            payload,
            source=source,
            is_external_metatft=is_external_metatft,
            source_file=source_file,
            source_run=source_run,
            scope_key=scope_key,
            priority=priority,
            dp=dp,
            res=res,
        )
    else:
        res.malformed_records += 1
    return res


def parse_auto_scout_file(
    path: Path,
    *,
    source: str,
    source_file: str,
    source_run: str,
    scope_key: str,
    dp: DatapackContext,
) -> FileParseResult:
    res = FileParseResult()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        res.parse_error = f"{type(exc).__name__}: {exc}"
        return res

    for line in lines:
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            res.malformed_records += 1
            continue
        if not isinstance(rec, Mapping):
            res.malformed_records += 1
            continue

        game_id = str(rec.get("game_id", ""))
        stage, round_num, sr = _parse_stage_round(
            rec.get("stage_round"), rec.get("stage"), rec.get("round_num")
        )
        round_type = _infer_round_type(stage, round_num)
        opps = rec.get("opponents")
        if isinstance(opps, list):
            iter_opps = [(o.get("seat_idx", idx), o) for idx, o in enumerate(opps)]
        elif isinstance(opps, Mapping):
            iter_opps = list(opps.items())
        else:
            res.malformed_records += 1
            continue

        for raw_seat, o in iter_opps:
            if not isinstance(o, Mapping):
                res.malformed_records += 1
                continue
            if not o.get("alive", True):
                res.dead_opponents_dropped += 1
                continue
            raw_units = o.get("units")
            if not isinstance(raw_units, list):
                res.empty_boards += 1
                continue
            res.raw_records_extracted += 1
            if not raw_units:
                res.empty_boards += 1
                continue

            # auto_scout_snapshots.jsonl uses Blue-global row 4..7 (4=frontline, 7=backline)
            norm_info = normalize_board_units(raw_units, dp, is_blue_global_coords=True)
            _accumulate_unit_stats(res, norm_info)
            if not norm_info["units"]:
                res.empty_boards += 1
                continue

            seat_idx = _safe_int(o.get("seat_idx", raw_seat))
            seat_tag = f"seat_{seat_idx}" if seat_idx is not None else f"seat_{raw_seat}"
            dedup_key = f"{scope_key}|{game_id}|{sr}|{seat_tag}"

            sample = build_position_sample(
                source=source,
                is_external_metatft=False,
                source_file=source_file,
                source_run=source_run,
                game_id=game_id,
                side=seat_tag,
                stage=stage,
                round_num=round_num,
                stage_round=sr,
                round_type=round_type,
                board_level=_safe_int(o.get("level"), len(raw_units)) or len(raw_units),
                norm_units_info=norm_info,
                dedup_key=dedup_key,
                priority=_SOURCE_PRIORITY[source],
                combat_outcome=None,
                seat_idx=seat_idx,
            )
            if sample is not None:
                res.samples.append(sample)
    return res


def parse_trajectory_file(
    path: Path,
    *,
    source: str,
    source_file: str,
    source_run: str,
    scope_key: str,
    dp: DatapackContext,
) -> FileParseResult:
    """Extracts clean end-of-prep positioning snapshots from GUI bridge trajectories.

    Explicitly detects and strips GUI intra-board shuffle noise (`MoveOrSwapUnit`
    with `src_kind == 'board'` and `dst_kind == 'board'`) as well as transient mid-prep
    steps, retaining only the final finalized pre-combat board per `(game_id, stage_round)`.
    """
    res = FileParseResult()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        res.parse_error = f"{type(exc).__name__}: {exc}"
        return res

    # Track per-(game_id, stage_round): final EndPrepPhase observation (or last clean prep_step)
    final_obs_by_round: dict[tuple[str, str], tuple[bool, dict[str, Any]]] = {}
    combat_by_round: dict[tuple[str, str], dict[str, Any]] = {}
    steps_per_round: Counter[tuple[str, str]] = Counter()

    for line in lines:
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            res.malformed_records += 1
            continue
        if not isinstance(rec, Mapping):
            res.malformed_records += 1
            continue

        rtype = rec.get("record_type")
        gid = str(rec.get("game_id", ""))
        sr_raw = str(rec.get("stage_round", ""))

        if rtype == "combat":
            _, _, sr = _parse_stage_round(sr_raw)
            combat_by_round[(gid, sr)] = dict(rec)
            continue

        if rtype != "prep_step":
            continue

        res.trajectory_prep_steps_scanned += 1
        obs = rec.get("observation")
        if not isinstance(obs, Mapping):
            res.malformed_records += 1
            continue

        _, _, sr = _parse_stage_round(sr_raw or obs.get("stage_round"), obs.get("stage"), obs.get("round_num"))
        rkey = (gid, sr)
        steps_per_round[rkey] += 1

        exec_d = rec.get("execution") if isinstance(rec.get("execution"), Mapping) else {}
        act = exec_d.get("action") if isinstance(exec_d.get("action"), Mapping) else {}
        atype = str(act.get("action_type", ""))

        is_intra_shuffle = (
            atype == "MoveOrSwapUnit"
            and act.get("src_kind") == "board"
            and act.get("dst_kind") == "board"
        )
        if is_intra_shuffle:
            res.trajectory_intra_board_shuffles_stripped += 1

        is_end_prep = atype == "EndPrepPhase"
        prev = final_obs_by_round.get(rkey)
        if is_end_prep:
            final_obs_by_round[rkey] = (True, dict(obs))
        elif prev is None or not prev[0]:
            # Prefer non-shuffle observation unless no other observation exists yet
            if not is_intra_shuffle or prev is None:
                final_obs_by_round[rkey] = (False, dict(obs))

    for rkey, (_, obs) in sorted(final_obs_by_round.items()):
        gid, sr = rkey
        # All prep steps before the final round board are stripped intermediate snapshots
        round_steps = steps_per_round[rkey]
        if round_steps > 1:
            res.trajectory_intermediate_prep_steps_stripped += round_steps - 1

        raw_board = obs.get("board")
        if not isinstance(raw_board, list):
            res.empty_boards += 1
            continue
        res.raw_records_extracted += 1
        if not raw_board:
            res.empty_boards += 1
            continue

        stage, round_num, norm_sr = _parse_stage_round(sr, obs.get("stage"), obs.get("round_num"))
        round_type = _infer_round_type(stage, round_num)

        # Trajectory Seat0 prep_step boards use Blue-global rows 4..7
        norm_info = normalize_board_units(raw_board, dp, is_blue_global_coords=True)
        _accumulate_unit_stats(res, norm_info)
        if not norm_info["units"]:
            res.empty_boards += 1
            continue

        c_rec = combat_by_round.get(rkey)
        outcome = None
        if c_rec is not None:
            w_side = c_rec.get("winner")
            won = True if str(w_side).lower() == "blue" else (False if str(w_side).lower() == "red" else None)
            outcome = {
                "won": won,
                "winner_side": str(w_side) if w_side is not None else None,
                "outcome_label": "victory" if won is True else ("defeat" if won is False else "draw"),
                "duration_sec": _safe_float(c_rec.get("duration_sec")),
                "self_remaining_hp": _safe_float(c_rec.get("blue_remaining_hp")),
                "opp_remaining_hp": _safe_float(c_rec.get("red_remaining_hp")),
                "has_battle_stats": False,
            }

        # Seat 0 = hero player; aligns directly with combat_truth.blue Seat0 for exact dedup
        dedup_key = f"{scope_key}|{gid}|{norm_sr}|seat_0"
        sample = build_position_sample(
            source=source,
            is_external_metatft=False,
            source_file=source_file,
            source_run=source_run,
            game_id=gid,
            side="blue",
            stage=stage,
            round_num=round_num,
            stage_round=norm_sr,
            round_type=round_type,
            board_level=_safe_int(obs.get("level"), len(raw_board)) or len(raw_board),
            norm_units_info=norm_info,
            dedup_key=dedup_key,
            priority=_SOURCE_PRIORITY[source],
            combat_outcome=outcome,
            seat_idx=0,
        )
        if sample is not None:
            res.samples.append(sample)

    return res


def _parse_metatft_board_row(
    rec: Mapping[str, Any],
    *,
    source_file: str,
    priority: int,
    record_idx: int,
    dp: DatapackContext,
    res: FileParseResult,
) -> None:
    round_type_raw = rec.get("round_type")
    if isinstance(round_type_raw, str) and round_type_raw.upper() == "PVE":
        return

    raw_units = rec.get("units") if isinstance(rec.get("units"), list) else rec.get("board")
    if not isinstance(raw_units, list):
        res.malformed_records += 1
        return

    res.raw_records_extracted += 1
    if not raw_units:
        res.empty_boards += 1
        return

    stage, round_num, sr = _parse_stage_round(
        rec.get("stage_round"), rec.get("stage"), rec.get("round_num")
    )
    round_type = _infer_round_type(stage, round_num, str(round_type_raw) if round_type_raw else None)

    norm_info = normalize_board_units(raw_units, dp, is_blue_global_coords=False)
    _accumulate_unit_stats(res, norm_info)
    if not norm_info["units"]:
        if norm_info["unmapped_unit_count"] > 0:
            res.boards_empty_after_unmapped_filter += 1
        else:
            res.empty_boards += 1
        return

    match_uuid = str(rec.get("uuid") or rec.get("match_id") or rec.get("game_id") or "")
    if match_uuid:
        res.covered_metatft_uuids.add(match_uuid)
    side = str(rec.get("side") or "self").lower()
    if side not in ("self", "opponent", "blue", "red"):
        side = "self"
    canonical_side = "self" if side in ("self", "blue") else "opponent"

    if match_uuid:
        dedup_key = f"metatft|{match_uuid}|{sr}|{canonical_side}"
    else:
        sig = _canonical_sha256(
            [(u["champion_id"], u["star"], u["tile_id"]) for u in norm_info["units"]]
        )[:16]
        dedup_key = f"metatft|{source_file}|{record_idx}|{sr}|{canonical_side}|{sig}"

    outcome_raw = rec.get("recorder_round_outcome") or rec.get("round_outcome")
    won: Optional[bool] = None
    if isinstance(outcome_raw, str):
        ol = outcome_raw.strip().lower()
        if ol in ("victory", "win"):
            won = True if canonical_side == "self" else False
        elif ol in ("defeat", "loss"):
            won = False if canonical_side == "self" else True

    outcome = None
    if outcome_raw is not None or rec.get("battle_stats"):
        outcome = {
            "won": won,
            "winner_side": None,
            "outcome_label": (
                "victory" if won is True else ("defeat" if won is False else (str(outcome_raw) if outcome_raw else None))
            ),
            "duration_sec": None,
            "self_remaining_hp": _safe_float(rec.get("recorder_hp")) if canonical_side == "self" else None,
            "opp_remaining_hp": None,
            "has_battle_stats": bool(rec.get("battle_stats")),
        }

    board_level = (
        _safe_int(rec.get("recorder_level"))
        if canonical_side == "self" and rec.get("recorder_level") is not None
        else _safe_int(rec.get("board_level", rec.get("level")), len(raw_units))
    ) or len(raw_units)

    region = str(rec.get("region") or rec.get("server") or "external")
    extra_meta: dict[str, Any] = {"region": region}
    if rec.get("recorder_tier"):
        extra_meta["recorder_tier"] = str(rec["recorder_tier"])
    if rec.get("set"):
        extra_meta["set"] = str(rec["set"])

    sample = build_position_sample(
        source=PROVENANCE_METATFT,
        is_external_metatft=True,
        source_file=source_file,
        source_run=f"metatft_{region.lower()}",
        game_id=match_uuid or f"{source_file}:{record_idx}",
        side=canonical_side,
        stage=stage,
        round_num=round_num,
        stage_round=sr,
        round_type=round_type,
        board_level=board_level,
        norm_units_info=norm_info,
        dedup_key=dedup_key,
        priority=priority,
        combat_outcome=outcome,
        seat_idx=None,
        extra_meta=extra_meta,
    )
    if sample is not None:
        res.samples.append(sample)


def _parse_metatft_raw_match_dict(
    payload: Mapping[str, Any],
    *,
    source_file: str,
    file_stem: str,
    dp: DatapackContext,
    res: FileParseResult,
) -> None:
    """Parses a raw MetaTFT App recording (`raw/<storage-uuid>.json`) directly."""
    sd = payload.get("stage_data")
    if isinstance(sd, str):
        try:
            sd = json.loads(sd)
        except Exception:
            res.malformed_records += 1
            return
    if not isinstance(sd, list):
        res.malformed_records += 1
        return

    # File stem is the canonical storage UUID used by `export_boards.py`
    match_uuid = file_stem or str(payload.get("uuid") or payload.get("match_id") or "")
    if match_uuid:
        res.covered_metatft_uuids.add(match_uuid)

    region = str(payload.get("server") or payload.get("region") or "external").lower()
    tier = payload.get("summoner_tier")
    summoner_name = str(payload.get("summoner_name") or "")
    set_name = str(payload.get("set") or "")

    for idx, st in enumerate(sd):
        if not isinstance(st, Mapping):
            continue
        mi = st.get("match_info") if isinstance(st.get("match_info"), Mapping) else {}
        rt = mi.get("round_type") if isinstance(mi.get("round_type"), Mapping) else {}
        if str(rt.get("type", "")).upper() != "PVP":
            continue
        sr_raw = rt.get("stage")
        stage, round_num, sr = _parse_stage_round(sr_raw)
        if stage <= 0:
            continue

        me = st.get("me") if isinstance(st.get("me"), Mapping) else {}
        xp = me.get("xp") if isinstance(me.get("xp"), Mapping) else {}
        rec_level = _safe_int(xp.get("level"))
        rec_hp = _safe_int(me.get("health"))

        rec_outcome: Optional[str] = None
        ro_map = mi.get("round_outcome")
        if isinstance(ro_map, Mapping) and summoner_name and summoner_name in ro_map:
            entry = ro_map.get(summoner_name)
            if isinstance(entry, Mapping) and entry.get("outcome"):
                rec_outcome = str(entry["outcome"])

        has_bs = bool(mi.get("battle_stats"))
        board_d = st.get("board") if isinstance(st.get("board"), Mapping) else {}

        for pieces_key, side_label in (("board_pieces", "self"), ("opponent_board_pieces", "opponent")):
            pieces = board_d.get(pieces_key)
            if not isinstance(pieces, Mapping) or not pieces:
                continue
            units_list: list[dict[str, Any]] = []
            for cell_k, u in pieces.items():
                if not isinstance(u, Mapping):
                    continue
                rc = cell_to_local_rc(cell_k)
                if rc is None:
                    continue
                raw_items = [u.get(k) for k in ("item_1", "item_2", "item_3") if u.get(k)]
                if not raw_items and isinstance(u.get("items"), list):
                    raw_items = [x for x in u["items"] if x]
                units_list.append(
                    {
                        "champion_id": None,
                        "metatft_name": u.get("name"),
                        "star": _safe_int(u.get("level"), 1) or 1,
                        "row": rc[0],
                        "col": rc[1],
                        "cell": str(cell_k),
                        "items": [],
                        "metatft_items": raw_items,
                        "is_player_local_coords": True,
                    }
                )
            if not units_list:
                continue

            row_dict: dict[str, Any] = {
                "uuid": match_uuid,
                "region": region,
                "set": set_name,
                "recorder_tier": tier,
                "stage_round": sr,
                "stage": stage,
                "round_num": round_num,
                "round_type": "PVP",
                "recorder_round_outcome": rec_outcome,
                "recorder_level": rec_level,
                "recorder_hp": rec_hp,
                "side": side_label,
                "units": units_list,
                "battle_stats": True if has_bs else None,
            }
            _parse_metatft_board_row(
                row_dict,
                source_file=source_file,
                priority=_METATFT_SUBKIND_PRIORITY["raw_match"],
                record_idx=idx,
                dp=dp,
                res=res,
            )


def parse_metatft_file(
    path: Path,
    *,
    source_file: str,
    subkind: str,
    dp: DatapackContext,
    skip_metatft_uuids: Optional[set[str]] = None,
) -> FileParseResult:
    """Schema-tolerant parser for JSON / JSONL / NDJSON files under `data/metatft_positions/`."""
    res = FileParseResult()
    priority = _METATFT_SUBKIND_PRIORITY.get(subkind, _METATFT_SUBKIND_PRIORITY["generic_external"])

    if path.suffix.lower() in (".jsonl", ".ndjson"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            res.parse_error = f"{type(exc).__name__}: {exc}"
            return res

        for idx, line in enumerate(lines):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                res.malformed_records += 1
                continue
            if not isinstance(obj, Mapping):
                res.malformed_records += 1
                continue
            if "matchup" in obj:
                _parse_combat_record(
                    obj,
                    source=PROVENANCE_METATFT,
                    is_external_metatft=True,
                    source_file=source_file,
                    source_run="metatft_external",
                    scope_key="metatft",
                    priority=priority,
                    dp=dp,
                    res=res,
                    skip_metatft_uuids=skip_metatft_uuids,
                )
            elif "stage_data" in obj:
                _parse_metatft_raw_match_dict(
                    obj, source_file=source_file, file_stem=str(obj.get("uuid") or path.stem), dp=dp, res=res
                )
            elif "units" in obj or "board" in obj:
                _parse_metatft_board_row(
                    obj, source_file=source_file, priority=priority, record_idx=idx, dp=dp, res=res
                )
            else:
                res.malformed_records += 1
        return res

    # Single JSON document
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        res.parse_error = f"{type(exc).__name__}: {exc}"
        return res

    if isinstance(payload, list):
        for idx, item in enumerate(payload):
            if not isinstance(item, Mapping):
                res.malformed_records += 1
                continue
            if "matchup" in item:
                _parse_combat_record(
                    item,
                    source=PROVENANCE_METATFT,
                    is_external_metatft=True,
                    source_file=source_file,
                    source_run="metatft_external",
                    scope_key="metatft",
                    priority=priority,
                    dp=dp,
                    res=res,
                    skip_metatft_uuids=skip_metatft_uuids,
                )
            elif "stage_data" in item:
                _parse_metatft_raw_match_dict(
                    item, source_file=source_file, file_stem=str(item.get("uuid") or f"{path.stem}_{idx}"), dp=dp, res=res
                )
            elif "units" in item or "board" in item:
                _parse_metatft_board_row(
                    item, source_file=source_file, priority=priority, record_idx=idx, dp=dp, res=res
                )
            else:
                res.malformed_records += 1
        return res

    if isinstance(payload, Mapping):
        if isinstance(payload.get("combats"), list):
            for c in payload["combats"]:
                if isinstance(c, Mapping):
                    _parse_combat_record(
                        c,
                        source=PROVENANCE_METATFT,
                        is_external_metatft=True,
                        source_file=source_file,
                        source_run="metatft_external",
                        scope_key="metatft",
                        priority=_METATFT_SUBKIND_PRIORITY["derived_combat_corpus"],
                        dp=dp,
                        res=res,
                        skip_metatft_uuids=skip_metatft_uuids,
                    )
                else:
                    res.malformed_records += 1
            return res

        if "stage_data" in payload:
            _parse_metatft_raw_match_dict(
                payload, source_file=source_file, file_stem=path.stem, dp=dp, res=res
            )
            return res

        if "matchup" in payload:
            _parse_combat_record(
                payload,
                source=PROVENANCE_METATFT,
                is_external_metatft=True,
                source_file=source_file,
                source_run="metatft_external",
                scope_key="metatft",
                priority=priority,
                dp=dp,
                res=res,
                skip_metatft_uuids=skip_metatft_uuids,
            )
            return res

        for container_k in ("records", "boards", "samples", "snapshots", "positions"):
            if isinstance(payload.get(container_k), list):
                for idx, item in enumerate(payload[container_k]):
                    if isinstance(item, Mapping):
                        _parse_metatft_board_row(
                            item, source_file=source_file, priority=priority, record_idx=idx, dp=dp, res=res
                        )
                    else:
                        res.malformed_records += 1
                return res

        if "units" in payload or "board" in payload:
            _parse_metatft_board_row(
                payload, source_file=source_file, priority=priority, record_idx=0, dp=dp, res=res
            )
            return res

    res.malformed_records += 1
    return res


# ---------------------------------------------------------------------------
# File Discovery & Incremental Watermark Engine
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DiscoveredSourceFile:
    abs_path: Path
    rel_path: str
    source: str
    kind: str  # combat_corpus | combat_single | auto_scout | trajectory | metatft_*
    source_run: str
    scope_key: str
    priority: int


def discover_source_files(
    *,
    repo_root: Path,
    m3_artifacts_dir: Optional[Path],
    m5_artifacts_dir: Optional[Path],
    metatft_positions_dir: Optional[Path],
) -> tuple[list[DiscoveredSourceFile], dict[str, Any]]:
    """Discovers all eligible local & optional MetaTFT positioning files read-only."""
    discovered: list[DiscoveredSourceFile] = []

    # 1. M3 artifacts
    if m3_artifacts_dir is not None and m3_artifacts_dir.is_dir():
        m3_corpus = m3_artifacts_dir / "combat_truth_corpus.json"
        if m3_corpus.is_file():
            discovered.append(
                DiscoveredSourceFile(
                    abs_path=m3_corpus,
                    rel_path=_rel_path_str(m3_corpus, repo_root),
                    source=PROVENANCE_M3_COMBAT_TRUTH,
                    kind="combat_corpus",
                    source_run="m3_artifacts",
                    scope_key="m3_artifacts",
                    priority=_SOURCE_PRIORITY[PROVENANCE_M3_COMBAT_TRUTH],
                )
            )
        m3_ct_dir = m3_artifacts_dir / "combat_truth"
        if m3_ct_dir.is_dir():
            for fp in sorted(m3_ct_dir.glob("combat_*.json")):
                if fp.is_file():
                    discovered.append(
                        DiscoveredSourceFile(
                            abs_path=fp,
                            rel_path=_rel_path_str(fp, repo_root),
                            source=PROVENANCE_M3_COMBAT_TRUTH,
                            kind="combat_single",
                            source_run="m3_artifacts",
                            scope_key="m3_artifacts",
                            priority=_SOURCE_PRIORITY[PROVENANCE_M3_COMBAT_TRUTH] + 1,
                        )
                    )
        m3_tr_dir = m3_artifacts_dir / "trajectories"
        if m3_tr_dir.is_dir():
            for fp in sorted(m3_tr_dir.glob("game_*.jsonl")):
                if fp.is_file():
                    discovered.append(
                        DiscoveredSourceFile(
                            abs_path=fp,
                            rel_path=_rel_path_str(fp, repo_root),
                            source=PROVENANCE_M3_TRAJECTORY,
                            kind="trajectory",
                            source_run="m3_artifacts",
                            scope_key="m3_artifacts",
                            priority=_SOURCE_PRIORITY[PROVENANCE_M3_TRAJECTORY],
                        )
                    )

    # 2. M5 deploy_* directories (deploy_a1, deploy_a2, deploy_a2_climb_1..6,
    #    plus real_train/runs/*/deploy_* such as real_train_v2/deploy_TFT-A1..A3)
    if m5_artifacts_dir is not None and m5_artifacts_dir.is_dir():
        deploy_candidates: list[tuple[Path, str, str]] = []
        for deploy_dir in sorted(m5_artifacts_dir.glob("deploy_*")):
            if deploy_dir.is_dir():
                dname = deploy_dir.name
                deploy_candidates.append((deploy_dir, dname, f"m5:{dname}"))
        runs_root = m5_artifacts_dir / "real_train" / "runs"
        if runs_root.is_dir():
            for run_dir in sorted(runs_root.iterdir()):
                if not run_dir.is_dir():
                    continue
                for deploy_dir in sorted(run_dir.glob("deploy_*")):
                    if deploy_dir.is_dir():
                        dname = f"{run_dir.name}/{deploy_dir.name}"
                        deploy_candidates.append((deploy_dir, dname, f"m5:{run_dir.name}:{deploy_dir.name}"))

        for deploy_dir, dname, scope_key in deploy_candidates:
            cc = deploy_dir / "combat_truth_corpus.json"
            if cc.is_file():
                discovered.append(
                    DiscoveredSourceFile(
                        abs_path=cc,
                        rel_path=_rel_path_str(cc, repo_root),
                        source=PROVENANCE_M5_COMBAT_TRUTH,
                        kind="combat_corpus",
                        source_run=dname,
                        scope_key=scope_key,
                        priority=_SOURCE_PRIORITY[PROVENANCE_M5_COMBAT_TRUTH],
                    )
                )

            ct_dir = deploy_dir / "combat_truth"
            if ct_dir.is_dir():
                for fp in sorted(ct_dir.glob("combat_*.json")):
                    if fp.is_file():
                        discovered.append(
                            DiscoveredSourceFile(
                                abs_path=fp,
                                rel_path=_rel_path_str(fp, repo_root),
                                source=PROVENANCE_M5_COMBAT_TRUTH,
                                kind="combat_single",
                                source_run=dname,
                                scope_key=scope_key,
                                priority=_SOURCE_PRIORITY[PROVENANCE_M5_COMBAT_TRUTH] + 1,
                            )
                        )

            scout_p = deploy_dir / "auto_scout_snapshots.jsonl"
            if scout_p.is_file():
                discovered.append(
                    DiscoveredSourceFile(
                        abs_path=scout_p,
                        rel_path=_rel_path_str(scout_p, repo_root),
                        source=PROVENANCE_M5_AUTO_SCOUT,
                        kind="auto_scout",
                        source_run=dname,
                        scope_key=scope_key,
                        priority=_SOURCE_PRIORITY[PROVENANCE_M5_AUTO_SCOUT],
                    )
                )

            tr_dir = deploy_dir / "trajectories"
            if tr_dir.is_dir():
                for fp in sorted(tr_dir.glob("game_*.jsonl")):
                    if fp.is_file():
                        discovered.append(
                            DiscoveredSourceFile(
                                abs_path=fp,
                                rel_path=_rel_path_str(fp, repo_root),
                                source=PROVENANCE_M5_TRAJECTORY,
                                kind="trajectory",
                                source_run=dname,
                                scope_key=scope_key,
                                priority=_SOURCE_PRIORITY[PROVENANCE_M5_TRAJECTORY],
                            )
                        )

    # 3. Optional external `data/metatft_positions/` (strictly read-only, never fabricated)
    metatft_meta: dict[str, Any] = {
        "dir_exists": False,
        "data_files_count": 0,
        "ignored_non_data_files_count": 0,
        "status_hint": "missing",
    }
    if metatft_positions_dir is not None and metatft_positions_dir.is_dir():
        metatft_meta["dir_exists"] = True
        mt_files: list[DiscoveredSourceFile] = []
        ignored_cnt = 0

        for fp in sorted(metatft_positions_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel_parts = [p.lower() for p in fp.relative_to(metatft_positions_dir).parts]
            if any(part in _METATFT_IGNORED_DIRS for part in rel_parts[:-1]):
                ignored_cnt += 1
                continue
            fname_low = fp.name.lower()
            if (
                fname_low in _METATFT_IGNORED_FILENAMES
                or fname_low.endswith(".tmp")
                or fname_low.endswith(".lock")
                or fp.suffix.lower() not in _SUPPORTED_DATA_SUFFIXES
            ):
                ignored_cnt += 1
                continue

            # Classify MetaTFT subkind for optimal priority order
            if len(rel_parts) >= 2 and rel_parts[0] == "derived" and fname_low == "boards.jsonl":
                kind = "metatft_derived_boards"
                subprio = _METATFT_SUBKIND_PRIORITY["derived_boards"]
            elif len(rel_parts) >= 2 and rel_parts[0] == "derived" and "combat_truth" in fname_low:
                kind = "metatft_derived_combat_corpus"
                subprio = _METATFT_SUBKIND_PRIORITY["derived_combat_corpus"]
            elif len(rel_parts) >= 2 and rel_parts[0] == "raw":
                kind = "metatft_raw_match"
                subprio = _METATFT_SUBKIND_PRIORITY["raw_match"]
            else:
                kind = "metatft_generic_external"
                subprio = _METATFT_SUBKIND_PRIORITY["generic_external"]

            mt_files.append(
                DiscoveredSourceFile(
                    abs_path=fp,
                    rel_path=_rel_path_str(fp, repo_root),
                    source=PROVENANCE_METATFT,
                    kind=kind,
                    source_run="metatft_positions",
                    scope_key="metatft",
                    priority=subprio,
                )
            )

        # Order derived_boards first so we know which raw UUIDs are already covered
        mt_order = {
            "metatft_derived_boards": 0,
            "metatft_derived_combat_corpus": 1,
            "metatft_generic_external": 2,
            "metatft_raw_match": 3,
        }
        mt_files.sort(key=lambda d: (mt_order.get(d.kind, 9), d.rel_path))
        discovered.extend(mt_files)
        metatft_meta["data_files_count"] = len(mt_files)
        metatft_meta["ignored_non_data_files_count"] = ignored_cnt
        metatft_meta["status_hint"] = "present" if mt_files else "empty_directory"

    return discovered, metatft_meta


def _stat_watermark(path: Path, compute_sha: bool = True) -> tuple[int, int, str]:
    st = path.stat()
    sha = _file_sha256(path) if compute_sha else ""
    return int(st.st_size), int(st.st_mtime_ns), sha


def _deduplicate_samples(
    samples: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministic priority-aware deduplication across sources and files.

    When an identical `(scope, game_id, stage_round, seat/side)` board appears in multiple
    sources (e.g., `combat_truth` + `auto_scout` or `trajectory`, or `metatft derived` + `raw`),
    keeps the highest-priority (richest) record and backfills any missing `board_level` /
    `combat_outcome` metadata cleanly.
    """
    by_key: dict[str, dict[str, Any]] = {}
    within_dups = 0
    cross_dups = 0

    for s in samples:
        dk = str(s["dedup_key"])
        prev = by_key.get(dk)
        if prev is None:
            by_key[dk] = dict(s)
            continue

        if prev["source"] == s["source"]:
            within_dups += 1
        else:
            cross_dups += 1

        # Pick winner by (priority asc, has combat_outcome desc, sample_id asc)
        prev_rank = (int(prev.get("priority", 99)), 0 if prev.get("combat_outcome") else 1, prev["source_file"])
        cur_rank = (int(s.get("priority", 99)), 0 if s.get("combat_outcome") else 1, s["source_file"])
        if cur_rank < prev_rank:
            winner = dict(s)
            loser = prev
        else:
            winner = prev
            loser = s

        # Non-destructive metadata enrichment from deduplicated sibling
        if int(loser.get("board_level", 0)) > int(winner.get("board_level", 0)):
            winner["board_level"] = int(loser["board_level"])
        if winner.get("combat_outcome") is None and loser.get("combat_outcome") is not None:
            winner["combat_outcome"] = loser["combat_outcome"]
        if winner.get("seat_idx") is None and loser.get("seat_idx") is not None:
            winner["seat_idx"] = loser["seat_idx"]

        by_key[dk] = winner

    deduped = sorted(
        by_key.values(),
        key=lambda x: (
            0 if not x["is_external_metatft"] else 1,
            x["source"],
            x["stage"],
            x["round_num"],
            x["game_id"],
            x["side"],
            x["sample_id"],
        ),
    )
    return deduped, {
        "within_source_duplicates_removed": within_dups,
        "cross_source_duplicates_merged": cross_dups,
    }


# ---------------------------------------------------------------------------
# Positioning Priors & G5 Alignment Aggregation
# ---------------------------------------------------------------------------


def _tile_heatmap_summary(tile_counts: Sequence[int], top_k: int = 6) -> tuple[list[float], list[list[float]], list[dict[str, Any]]]:
    total = sum(tile_counts)
    if total <= 0:
        flat = [0.0] * 28
        grid = [[0.0] * 7 for _ in range(4)]
        return flat, grid, []
    flat = [round(c / total, 6) for c in tile_counts]
    grid = [flat[r * 7 : (r + 1) * 7] for r in range(4)]
    ranked = sorted(
        ((c, tid) for tid, c in enumerate(tile_counts) if c > 0),
        key=lambda x: (-x[0], x[1]),
    )[:top_k]
    top_tiles = [
        {"tile_id": tid, "row": tid // 7, "col": tid % 7, "prob": round(cnt / total, 6), "count": int(cnt)}
        for cnt, tid in ranked
    ]
    return flat, grid, top_tiles


def _summarize_sample_group(samples: Sequence[dict[str, Any]], *, include_role_heatmaps: bool = True) -> dict[str, Any]:
    if not samples:
        flat, grid, _ = _tile_heatmap_summary([0] * 28)
        return {
            "samples": 0,
            "boards_analyzed": 0,
            "units_analyzed": 0,
            "local_samples": 0,
            "metatft_samples": 0,
            "frontline_row_rate": 0.0,
            "frontline_ratio": 0.0,
            "backline_corner_carry_rate": 0.0,
            "backline_corner_occupancy": 0.0,
            "exact_corner_occupancy_rate": 0.0,
            "solo_frontline_rate": 0.0,
            "clump_index": 0.0,
            "clump_score": 0.0,
            "left_vs_right_bias": 0.0,
            "mirror_side_distribution": {"left": 0.0, "center": 0.0, "right": 0.0},
            "avg_board_level": 0.0,
            "avg_unit_cost": 0.0,
            "cost_tier_distribution": {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0},
            "tile_heatmap_28": flat,
            "tile_heatmap_4x7": grid,
        }

    n_boards = len(samples)
    local_cnt = sum(1 for s in samples if not s["is_external_metatft"])
    mt_cnt = n_boards - local_cnt

    total_units = 0
    frontline_units = 0
    ranged_carries = 0
    corner_ranged_carries = 0
    solo_front_boards = 0
    exact_corner_boards = 0
    tile_counts = [0] * 28
    cost_counts: Counter[int] = Counter()
    mirror_counts: Counter[str] = Counter()
    clump_vals: list[float] = []
    lr_vals: list[float] = []
    corner_occ_vals: list[float] = []
    level_vals: list[int] = []
    role_tiles: dict[str, list[int]] = defaultdict(lambda: [0] * 28)
    role_counts: Counter[str] = Counter()

    for s in samples:
        if s.get("solo_frontline"):
            solo_front_boards += 1
        if s.get("exact_corner_occupied"):
            exact_corner_boards += 1
        mirror_counts[str(s.get("mirror_side", "center"))] += 1
        clump_vals.append(float(s.get("clump_score", 0.0)))
        lr_vals.append(float(s.get("left_vs_right_bias", 0.0)))
        corner_occ_vals.append(float(s.get("backline_corner_occupancy", 0.0)))
        level_vals.append(int(s.get("board_level", len(s.get("units", [])))))

        for u in s.get("units", []):
            total_units += 1
            r = int(u["row"])
            c = int(u["col"])
            tid = int(u["tile_id"])
            if 0 <= tid < 28:
                tile_counts[tid] += 1
                role = str(u.get("role", "Unknown"))
                role_tiles[role][tid] += 1
                role_counts[role] += 1
            if r <= 1:
                frontline_units += 1
            cost = max(1, min(5, int(u.get("cost", 1))))
            cost_counts[cost] += 1
            rng = int(u.get("range_hex", 1))
            if rng >= 3 or u.get("role") in _RANGED_CARRY_ROLES:
                ranged_carries += 1
                if r == 3 and c in (0, 1, 5, 6):
                    corner_ranged_carries += 1

    frontline_rate = round(frontline_units / max(1, total_units), 6)
    corner_carry_rate = (
        round(corner_ranged_carries / ranged_carries, 6)
        if ranged_carries > 0
        else round(statistics.fmean(corner_occ_vals), 6)
    )
    mean_corner_occ = round(statistics.fmean(corner_occ_vals), 6)
    solo_rate = round(solo_front_boards / n_boards, 6)
    exact_corner_rate = round(exact_corner_boards / n_boards, 6)
    clump_idx = round(statistics.fmean(clump_vals), 6)
    lr_bias = round(statistics.fmean(lr_vals), 6)
    avg_level = round(statistics.fmean(level_vals), 4)
    avg_cost = round(sum(k * v for k, v in cost_counts.items()) / max(1, total_units), 4)

    flat, grid, top_tiles = _tile_heatmap_summary(tile_counts, top_k=8)
    out: dict[str, Any] = {
        "samples": n_boards,
        "boards_analyzed": n_boards,
        "units_analyzed": total_units,
        "local_samples": local_cnt,
        "metatft_samples": mt_cnt,
        "frontline_row_rate": frontline_rate,
        "frontline_ratio": frontline_rate,
        "backline_corner_carry_rate": corner_carry_rate,
        "backline_corner_occupancy": mean_corner_occ,
        "exact_corner_occupancy_rate": exact_corner_rate,
        "solo_frontline_rate": solo_rate,
        "clump_index": clump_idx,
        "clump_score": clump_idx,
        "left_vs_right_bias": lr_bias,
        "mirror_side_distribution": {
            side: round(mirror_counts.get(side, 0) / n_boards, 6) for side in ("left", "center", "right")
        },
        "avg_board_level": avg_level,
        "avg_unit_cost": avg_cost,
        "cost_tier_distribution": {
            str(tier): round(cost_counts.get(tier, 0) / max(1, total_units), 6) for tier in (1, 2, 3, 4, 5)
        },
        "tile_heatmap_28": flat,
        "tile_heatmap_4x7": grid,
        "top_tiles": top_tiles,
    }

    if include_role_heatmaps:
        r_maps: dict[str, Any] = {}
        for role, counts in sorted(role_tiles.items()):
            rf, _, rtop = _tile_heatmap_summary(counts, top_k=5)
            r_maps[role] = {
                "unit_count": int(role_counts[role]),
                "tile_heatmap_28": rf,
                "top_tiles": rtop,
            }
        out["role_tile_heatmaps"] = r_maps

    return out


def build_position_priors(
    samples: Sequence[dict[str, Any]],
    dp: DatapackContext,
    *,
    metatft_status: str,
    metatft_records: int,
    source_counts: Mapping[str, int],
    generated_at_utc: str,
) -> dict[str, Any]:
    """Builds `position_priors_by_stage.json` consumed by `@opp-reality`, `@train-orch`, `@verifier`."""
    overall = _summarize_sample_group(samples, include_role_heatmaps=True)

    # Per-stage buckets ("1".."5", "6+")
    samples_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    samples_by_round: dict[str, list[dict[str, Any]]] = defaultdict(list)
    local_samples: list[dict[str, Any]] = []
    mt_samples: list[dict[str, Any]] = []

    for s in samples:
        sb = _stage_bucket(int(s["stage"]))
        samples_by_stage[sb].append(s)
        sr = str(s["stage_round"])
        if sr in _KEY_TACTICAL_ROUNDS:
            samples_by_round[sr].append(s)
        if s["is_external_metatft"]:
            mt_samples.append(s)
        else:
            local_samples.append(s)

    by_stage: dict[str, dict[str, Any]] = {}
    for sb in _STAGE_BUCKETS:
        if samples_by_stage.get(sb):
            by_stage[sb] = _summarize_sample_group(samples_by_stage[sb], include_role_heatmaps=True)

    by_stage_round: dict[str, dict[str, Any]] = {}
    for sr in _KEY_TACTICAL_ROUNDS:
        grp = samples_by_round.get(sr)
        if not grp:
            continue
        grp_local = [s for s in grp if not s["is_external_metatft"]]
        grp_mt = [s for s in grp if s["is_external_metatft"]]
        entry = _summarize_sample_group(grp, include_role_heatmaps=False)
        entry["local_gui_bridge"] = _summarize_sample_group(grp_local, include_role_heatmaps=False)
        entry["external_metatft"] = _summarize_sample_group(grp_mt, include_role_heatmaps=False)
        by_stage_round[sr] = entry

    # Per-role, carry, tank, and trait tile heatmaps
    role_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"tiles": [0] * 28, "count": 0, "front": 0, "back": 0, "corner": 0, "row_sum": 0, "col_sum": 0}
    )
    carry_all_tiles = [0] * 28
    carry_all_cnt = 0
    carry_corner_cnt = 0
    carry_back_cnt = 0
    carry_by_champ: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"tiles": [0] * 28, "count": 0, "corner": 0, "role": "Unknown", "cost": 1}
    )
    carry_by_stage_tiles: dict[str, list[int]] = defaultdict(lambda: [0] * 28)
    carry_by_stage_corner: Counter[str] = Counter()
    carry_by_stage_total: Counter[str] = Counter()

    tank_all_tiles = [0] * 28
    tank_all_cnt = 0
    tank_row0_cnt = 0
    tank_row01_cnt = 0
    tank_by_stage_tiles: dict[str, list[int]] = defaultdict(lambda: [0] * 28)

    trait_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"tiles": [0] * 28, "count": 0, "front": 0, "back": 0, "corner": 0}
    )

    # G5 alignment telemetry
    ranged_total = 0
    ranged_in_back2 = 0
    melee_total = 0
    melee_in_front2 = 0
    outcome_samples = 0
    solo_wins, solo_total = 0, 0
    multi_wins, multi_total = 0, 0
    corner_wins, corner_total = 0, 0
    non_corner_wins, non_corner_total = 0, 0
    clump_hi_wins, clump_hi_total = 0, 0
    clump_lo_wins, clump_lo_total = 0, 0

    for s in samples:
        sb = _stage_bucket(int(s["stage"]))
        for u in s.get("units", []):
            r, c, tid = int(u["row"]), int(u["col"]), int(u["tile_id"])
            role = str(u.get("role", "Unknown"))
            rng = int(u.get("range_hex", 1))

            ra = role_acc[role]
            ra["tiles"][tid] += 1
            ra["count"] += 1
            ra["row_sum"] += r
            ra["col_sum"] += c
            if r <= 1:
                ra["front"] += 1
            if r == 3:
                ra["back"] += 1
                if c in (0, 1, 5, 6):
                    ra["corner"] += 1

            for tr in u.get("traits", []):
                ta = trait_acc[str(tr)]
                ta["tiles"][tid] += 1
                ta["count"] += 1
                if r <= 1:
                    ta["front"] += 1
                if r == 3:
                    ta["back"] += 1
                    if c in (0, 1, 5, 6):
                        ta["corner"] += 1

            if rng >= 4:
                ranged_total += 1
                if r >= 2:
                    ranged_in_back2 += 1
            elif rng <= 1:
                melee_total += 1
                if r <= 1:
                    melee_in_front2 += 1

        for cp in s.get("carry_positions", []):
            tid, r, c = int(cp["tile_id"]), int(cp["row"]), int(cp["col"])
            cid = str(cp["champion_id"])
            carry_all_tiles[tid] += 1
            carry_all_cnt += 1
            if r == 3:
                carry_back_cnt += 1
                if c in (0, 1, 5, 6):
                    carry_corner_cnt += 1
                    carry_by_stage_corner[sb] += 1
            carry_by_stage_tiles[sb][tid] += 1
            carry_by_stage_total[sb] += 1
            ca = carry_by_champ[cid]
            ca["tiles"][tid] += 1
            ca["count"] += 1
            ca["role"] = str(cp["role"])
            ca["cost"] = int(cp["cost"])
            if r == 3 and c in (0, 1, 5, 6):
                ca["corner"] += 1

        for tp in s.get("tank_positions", []):
            tid, r = int(tp["tile_id"]), int(tp["row"])
            tank_all_tiles[tid] += 1
            tank_all_cnt += 1
            if r == 0:
                tank_row0_cnt += 1
            if r <= 1:
                tank_row01_cnt += 1
            tank_by_stage_tiles[sb][tid] += 1

        co = s.get("combat_outcome")
        if isinstance(co, Mapping) and co.get("won") is not None:
            outcome_samples += 1
            won = bool(co["won"])
            if s.get("solo_frontline"):
                solo_total += 1
                solo_wins += int(won)
            else:
                multi_total += 1
                multi_wins += int(won)
            if float(s.get("backline_corner_occupancy", 0.0)) >= 0.5:
                corner_total += 1
                corner_wins += int(won)
            else:
                non_corner_total += 1
                non_corner_wins += int(won)
            if float(s.get("clump_score", 0.0)) >= 0.65:
                clump_hi_total += 1
                clump_hi_wins += int(won)
            else:
                clump_lo_total += 1
                clump_lo_wins += int(won)

    by_role: dict[str, Any] = {}
    for role, ra in sorted(role_acc.items()):
        cnt = max(1, ra["count"])
        rf, rgrid, rtop = _tile_heatmap_summary(ra["tiles"], top_k=6)
        by_role[role] = {
            "unit_count": int(ra["count"]),
            "frontline_rate": round(ra["front"] / cnt, 6),
            "backline_rate": round(ra["back"] / cnt, 6),
            "corner_rate": round(ra["corner"] / cnt, 6),
            "mean_row": round(ra["row_sum"] / cnt, 4),
            "mean_col": round(ra["col_sum"] / cnt, 4),
            "tile_heatmap_28": rf,
            "tile_heatmap_4x7": rgrid,
            "top_tiles": rtop,
        }

    c_flat, c_grid, c_top = _tile_heatmap_summary(carry_all_tiles, top_k=8)
    top_carries = sorted(carry_by_champ.items(), key=lambda kv: (-kv[1]["count"], kv[0]))[:30]
    carry_by_champ_out: dict[str, Any] = {}
    for cid, ca in top_carries:
        cf, _, ctop = _tile_heatmap_summary(ca["tiles"], top_k=5)
        carry_by_champ_out[cid] = {
            "champion_id": cid,
            "role": ca["role"],
            "cost": ca["cost"],
            "count": int(ca["count"]),
            "corner_rate": round(ca["corner"] / max(1, ca["count"]), 6),
            "tile_heatmap_28": cf,
            "top_tiles": ctop,
        }
    carry_by_stage_out: dict[str, Any] = {}
    for sb in _STAGE_BUCKETS:
        if carry_by_stage_total[sb] > 0:
            sf, _, stop = _tile_heatmap_summary(carry_by_stage_tiles[sb], top_k=5)
            carry_by_stage_out[sb] = {
                "count": int(carry_by_stage_total[sb]),
                "corner_rate": round(carry_by_stage_corner[sb] / carry_by_stage_total[sb], 6),
                "tile_heatmap_28": sf,
                "top_tiles": stop,
            }

    carry_priors = {
        "overall": {
            "count": carry_all_cnt,
            "corner_rate": round(carry_corner_cnt / max(1, carry_all_cnt), 6),
            "backline_rate": round(carry_back_cnt / max(1, carry_all_cnt), 6),
            "tile_heatmap_28": c_flat,
            "tile_heatmap_4x7": c_grid,
            "top_tiles": c_top,
        },
        "by_stage": carry_by_stage_out,
        "by_champion": carry_by_champ_out,
    }

    t_flat, t_grid, t_top = _tile_heatmap_summary(tank_all_tiles, top_k=8)
    tank_by_stage_out: dict[str, Any] = {}
    for sb in _STAGE_BUCKETS:
        tsum = sum(tank_by_stage_tiles[sb])
        if tsum > 0:
            sf, _, stop = _tile_heatmap_summary(tank_by_stage_tiles[sb], top_k=5)
            tank_by_stage_out[sb] = {"count": int(tsum), "tile_heatmap_28": sf, "top_tiles": stop}

    tank_priors = {
        "overall": {
            "count": tank_all_cnt,
            "frontline_row0_rate": round(tank_row0_cnt / max(1, tank_all_cnt), 6),
            "frontline_row01_rate": round(tank_row01_cnt / max(1, tank_all_cnt), 6),
            "tile_heatmap_28": t_flat,
            "tile_heatmap_4x7": t_grid,
            "top_tiles": t_top,
        },
        "by_stage": tank_by_stage_out,
    }

    trait_priors: dict[str, Any] = {}
    for tr, ta in sorted(trait_acc.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        if ta["count"] < 5:
            continue
        tf, _, ttop = _tile_heatmap_summary(ta["tiles"], top_k=5)
        trait_priors[tr] = {
            "unit_count": int(ta["count"]),
            "frontline_rate": round(ta["front"] / ta["count"], 6),
            "backline_rate": round(ta["back"] / ta["count"], 6),
            "corner_rate": round(ta["corner"] / ta["count"], 6),
            "tile_heatmap_28": tf,
            "top_tiles": ttop,
        }

    # Separate provenance breakdowns (`local_gui_bridge`, `local_real_train_runs`, `external_metatft`)
    local_overall = _summarize_sample_group(local_samples, include_role_heatmaps=False)
    local_real_train_samples = [
        s for s in local_samples if "/" in str(s.get("source_run", ""))
    ]
    local_real_train_overall = _summarize_sample_group(local_real_train_samples, include_role_heatmaps=False)
    mt_overall = _summarize_sample_group(mt_samples, include_role_heatmaps=False)

    local_by_stage = {
        sb: _summarize_sample_group([s for s in local_samples if _stage_bucket(int(s["stage"])) == sb], include_role_heatmaps=False)
        for sb in _STAGE_BUCKETS
        if any(_stage_bucket(int(s["stage"])) == sb for s in local_samples)
    }
    local_real_train_by_stage = {
        sb: _summarize_sample_group(
            [s for s in local_real_train_samples if _stage_bucket(int(s["stage"])) == sb],
            include_role_heatmaps=False,
        )
        for sb in _STAGE_BUCKETS
        if any(_stage_bucket(int(s["stage"])) == sb for s in local_real_train_samples)
    }
    mt_by_stage = {
        sb: _summarize_sample_group([s for s in mt_samples if _stage_bucket(int(s["stage"])) == sb], include_role_heatmaps=False)
        for sb in _STAGE_BUCKETS
        if any(_stage_bucket(int(s["stage"])) == sb for s in mt_samples)
    }

    delta_summary: Optional[dict[str, Any]] = None
    if local_samples and mt_samples:
        s42_local = by_stage_round.get("4-2", {}).get("local_gui_bridge", {})
        s42_mt = by_stage_round.get("4-2", {}).get("external_metatft", {})
        delta_summary = {
            "frontline_row_rate_delta_mt_minus_local": round(
                mt_overall["frontline_row_rate"] - local_overall["frontline_row_rate"], 6
            ),
            "backline_corner_carry_rate_delta_mt_minus_local": round(
                mt_overall["backline_corner_carry_rate"] - local_overall["backline_corner_carry_rate"], 6
            ),
            "solo_frontline_rate_delta_mt_minus_local": round(
                mt_overall["solo_frontline_rate"] - local_overall["solo_frontline_rate"], 6
            ),
            "clump_index_delta_mt_minus_local": round(
                mt_overall["clump_index"] - local_overall["clump_index"], 6
            ),
            "avg_unit_cost_delta_mt_minus_local": round(
                mt_overall["avg_unit_cost"] - local_overall["avg_unit_cost"], 4
            ),
            "stage_4_2_cost1_rate_local": s42_local.get("cost_tier_distribution", {}).get("1"),
            "stage_4_2_cost1_rate_metatft": s42_mt.get("cost_tier_distribution", {}).get("1"),
            "stage_4_2_avg_cost_local": s42_local.get("avg_unit_cost"),
            "stage_4_2_avg_cost_metatft": s42_mt.get("avg_unit_cost"),
        }

    def _winrate(wins: int, total: int) -> Optional[float]:
        return round(wins / total, 6) if total > 0 else None

    g5_alignment_summary = {
        "g5_calibrated_config_path": str(dp.g5_config_path),
        "g5_calibrated_config_sha256": dp.g5_config_sha256,
        "g5_calibrated_config_loaded": bool(dp.g5_config),
        "g5_config_switches": dict(dp.g5_config),
        "board_geometry_lock": dict(dp.board_geometry),
        "range_metric_alignment": {
            "range_metric": dp.g5_config.get("range_metric", "EuclideanCircle"),
            "hitbox_tile_switch_progress": dp.g5_config.get("hitbox_tile_switch_progress"),
            "ranged_4plus_units": ranged_total,
            "ranged_4plus_in_back_two_rows_rate": round(ranged_in_back2 / max(1, ranged_total), 6),
            "melee_1hex_units": melee_total,
            "melee_1hex_in_front_two_rows_rate": round(melee_in_front2 / max(1, melee_total), 6),
        },
        "combat_outcome_samples": outcome_samples,
        "positioning_winrate_signals": {
            "solo_frontline": {"samples": solo_total, "win_rate": _winrate(solo_wins, solo_total)},
            "multi_frontline": {"samples": multi_total, "win_rate": _winrate(multi_wins, multi_total)},
            "corner_carry_ge_50pct": {"samples": corner_total, "win_rate": _winrate(corner_wins, corner_total)},
            "non_corner_carry": {"samples": non_corner_total, "win_rate": _winrate(non_corner_wins, non_corner_total)},
            "high_clump_ge_065": {"samples": clump_hi_total, "win_rate": _winrate(clump_hi_wins, clump_hi_total)},
            "spread_lt_065": {"samples": clump_lo_total, "win_rate": _winrate(clump_lo_wins, clump_lo_total)},
        },
    }

    return {
        "schema_version": POSITION_INGEST_SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc,
        "datapack_set_id": dp.set_id,
        "datapack_patch": dp.patch,
        "g5_calibrated_config_sha256": dp.g5_config_sha256,
        "total_samples": len(samples),
        "local_samples": len(local_samples),
        "metatft_positions_status": metatft_status,
        "metatft_records": int(metatft_records),
        "metatft_positions_count": int(metatft_records),
        "source_counts": dict(source_counts),
        "overall": overall,
        "by_stage": by_stage,
        "by_stage_round": by_stage_round,
        "by_role": by_role,
        "carry_priors": carry_priors,
        "tank_priors": tank_priors,
        "trait_priors": trait_priors,
        "by_provenance": {
            "local_gui_bridge": {"overall": local_overall, "by_stage": local_by_stage},
            "local_real_train_runs": {
                "overall": local_real_train_overall,
                "by_stage": local_real_train_by_stage,
            },
            "external_metatft": {"overall": mt_overall, "by_stage": mt_by_stage},
            "local_vs_metatft_delta": delta_summary,
        },
        "g5_alignment_summary": g5_alignment_summary,
    }


# ---------------------------------------------------------------------------
# Public API: `run_position_ingest`, `load_position_priors`, `query_tile_prior`
# ---------------------------------------------------------------------------


def _load_existing_samples_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
    return out


def run_position_ingest(
    *,
    repo_root: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
    data_dir: Optional[str | Path] = None,
    m3_artifacts_dir: Optional[str | Path] = None,
    m5_artifacts_dir: Optional[str | Path] = None,
    metatft_positions_dir: Optional[str | Path] = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Runs incremental multi-source positioning ingestion and materializes all 4 artifacts.

    Incremental watermark tracking (`ingest_state.json`) ensures:
    - Re-running with unchanged inputs is an idempotent fast no-op (`files_ingested == 0`).
    - When new or modified files appear (e.g., sidecar drops into `data/metatft_positions/`),
      only new/changed files are parsed while previously ingested unchanged files are reused.
    - Missing or empty `data/metatft_positions/` is recorded honestly (`metatft_records: 0`).
    """
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    resolved_data = Path(data_dir).resolve() if data_dir is not None else root / "data" / "s19_19.1b"
    resolved_m3 = Path(m3_artifacts_dir).resolve() if m3_artifacts_dir is not None else root / "data" / "m3_artifacts"
    resolved_m5 = Path(m5_artifacts_dir).resolve() if m5_artifacts_dir is not None else root / "data" / "m5_artifacts"
    resolved_mt = (
        Path(metatft_positions_dir).resolve()
        if metatft_positions_dir is not None
        else root / "data" / "metatft_positions"
    )
    resolved_out = (
        Path(out_dir).resolve()
        if out_dir is not None
        else root / "data" / "m5_artifacts" / "real_train" / "positions"
    )
    resolved_out.mkdir(parents=True, exist_ok=True)

    samples_path = resolved_out / "position_samples.jsonl"
    priors_path = resolved_out / "position_priors_by_stage.json"
    manifest_path = resolved_out / "ingest_manifest.json"
    state_path = resolved_out / "ingest_state.json"

    dp = load_datapack_context(resolved_data)
    discovered, mt_disc_meta = discover_source_files(
        repo_root=root,
        m3_artifacts_dir=resolved_m3,
        m5_artifacts_dir=resolved_m5,
        metatft_positions_dir=resolved_mt,
    )

    # Load previous incremental watermark state if valid
    prev_state: dict[str, Any] = {}
    if not force_rebuild and state_path.is_file():
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}

    prev_files_map: dict[str, dict[str, Any]] = (
        dict(prev_state.get("files", {})) if isinstance(prev_state.get("files"), dict) else {}
    )
    schema_or_pack_changed = (
        force_rebuild
        or not prev_state
        or prev_state.get("schema_version") != POSITION_INGEST_SCHEMA_VERSION
        or prev_state.get("g5_calibrated_config_sha256") != dp.g5_config_sha256
        or prev_state.get("datapack_champions_sha256") != dp.datapack_hashes.get("champions.json", "")
        or not (samples_path.is_file() and priors_path.is_file() and manifest_path.is_file())
    )
    if schema_or_pack_changed:
        prev_files_map = {}

    # Classify discovered files against watermarks
    discovered_by_rel: dict[str, DiscoveredSourceFile] = {d.rel_path: d for d in discovered}
    deleted_rels: set[str] = set(prev_files_map.keys()) - set(discovered_by_rel.keys())
    new_rels: set[str] = set()
    modified_rels: set[str] = set()
    unchanged_rels: set[str] = set()

    # Track file stat metadata lazily (only hash non-covered files or when size matches & mtime changed)
    current_stats: dict[str, tuple[int, int]] = {}
    for d in discovered:
        try:
            st = d.abs_path.stat()
            size_b, mtime_ns = int(st.st_size), int(st.st_mtime_ns)
        except OSError:
            continue
        current_stats[d.rel_path] = (size_b, mtime_ns)
        prev_entry = prev_files_map.get(d.rel_path)
        if prev_entry is None:
            new_rels.add(d.rel_path)
        elif int(prev_entry.get("size", -1)) == size_b and int(prev_entry.get("mtime_ns", -1)) == mtime_ns:
            unchanged_rels.add(d.rel_path)
        else:
            # Check sha256 if size matches and prev had a sha256 (avoids false rebuild on touch)
            prev_sha = str(prev_entry.get("sha256") or "")
            if prev_sha and int(prev_entry.get("size", -1)) == size_b:
                cur_sha = _file_sha256(d.abs_path)
                if cur_sha == prev_sha:
                    unchanged_rels.add(d.rel_path)
                    continue
            modified_rels.add(d.rel_path)

    # Fast idempotent no-op check
    if not schema_or_pack_changed and not new_rels and not modified_rels and not deleted_rels:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # If metatft directory status flipped (e.g., missing -> empty_directory), update manifest status
        cur_mt_status = (
            "missing"
            if not mt_disc_meta["dir_exists"]
            else (
                "empty_directory"
                if mt_disc_meta["data_files_count"] == 0
                else existing_manifest.get("metatft_positions_status", "ingested")
            )
        )
        existing_manifest["incremental_run"] = {
            "mode": "noop_up_to_date",
            "files_discovered": len(discovered),
            "files_reused": len(unchanged_rels),
            "files_ingested": 0,
            "files_modified": 0,
            "files_deleted": 0,
            "new_samples_added": 0,
        }
        if existing_manifest.get("metatft_positions_status") != cur_mt_status:
            existing_manifest["metatft_positions_status"] = cur_mt_status
            _atomic_write_json(manifest_path, existing_manifest)
        return existing_manifest

    # If a corpus or derived_boards file was modified or deleted, any sibling single/raw file
    # previously skipped as covered must be re-evaluated cleanly.
    recheck_scopes_for_combat: set[str] = set()
    recheck_metatft_raw = False
    for rel in modified_rels | deleted_rels:
        prev_e = prev_files_map.get(rel, {})
        kind = prev_e.get("kind") or (discovered_by_rel[rel].kind if rel in discovered_by_rel else "")
        if kind == "combat_corpus":
            recheck_scopes_for_combat.add(str(prev_e.get("scope_key", "")))
        elif kind == "metatft_derived_boards":
            recheck_metatft_raw = True

    for d in discovered:
        if d.rel_path in unchanged_rels:
            prev_e = prev_files_map.get(d.rel_path, {})
            if d.kind == "combat_single" and d.scope_key in recheck_scopes_for_combat and prev_e.get("skipped_covered"):
                unchanged_rels.remove(d.rel_path)
                modified_rels.add(d.rel_path)
            elif d.kind in ("metatft_raw_match", "metatft_derived_combat_corpus") and recheck_metatft_raw:
                unchanged_rels.remove(d.rel_path)
                modified_rels.add(d.rel_path)

    # Reuse existing samples from unchanged files
    reused_samples: list[dict[str, Any]] = []
    if unchanged_rels and not schema_or_pack_changed:
        for s in _load_existing_samples_jsonl(samples_path):
            if s.get("source_file") in unchanged_rels:
                reused_samples.append(s)

    prev_sample_count = len(reused_samples)

    # Reconstruct covered combat IDs & covered MetaTFT UUIDs from unchanged corpus / derived files
    covered_combat_ids_by_scope: dict[str, set[str]] = defaultdict(set)
    covered_metatft_uuids: set[str] = set()
    for rel in unchanged_rels:
        pe = prev_files_map.get(rel, {})
        if pe.get("kind") == "combat_corpus":
            sk = str(pe.get("scope_key", ""))
            for cid in pe.get("covered_combat_ids", []) or []:
                covered_combat_ids_by_scope[sk].add(str(cid))
        elif pe.get("kind") == "metatft_derived_boards":
            for uid in pe.get("covered_metatft_uuids", []) or []:
                covered_metatft_uuids.add(str(uid))

    # Parse ONLY new + modified files (ordered so corpus & derived_boards run before single/raw)
    new_files_map: dict[str, dict[str, Any]] = {}
    for rel in unchanged_rels:
        if rel in prev_files_map:
            new_files_map[rel] = dict(prev_files_map[rel])

    newly_parsed_samples: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    now_utc = _utc_now_iso()
    files_actually_parsed = 0

    for d in discovered:
        if d.rel_path in unchanged_rels:
            continue
        if d.rel_path not in current_stats:
            continue
        size_b, mtime_ns = current_stats[d.rel_path]

        # Fast-skip redundant combat_*.json already in sibling combat_truth_corpus.json (avoids 760MB replay frames)
        if d.kind == "combat_single" and d.abs_path.stem in covered_combat_ids_by_scope.get(d.scope_key, set()):
            new_files_map[d.rel_path] = {
                "source": d.source,
                "kind": d.kind,
                "scope_key": d.scope_key,
                "rel_path": d.rel_path,
                "size": size_b,
                "mtime_ns": mtime_ns,
                "sha256": "",
                "ingested_at_utc": now_utc,
                "skipped_covered": True,
                "skipped_reason": "combat_id_covered_by_corpus",
                "raw_records_extracted": 0,
                "kept_records": 0,
                "malformed_records": 0,
                "empty_boards": 0,
                "dead_opponents_dropped": 0,
                "boards_empty_after_unmapped_filter": 0,
                "trajectory_prep_steps_scanned": 0,
                "trajectory_intra_board_shuffles_stripped": 0,
                "trajectory_intermediate_prep_steps_stripped": 0,
                "mapped_units": 0,
                "unmapped_units": 0,
                "unmapped_champion_counts": {},
                "unmapped_item_counts": {},
            }
            continue

        # Fast-skip raw/<uuid>.json already exported into derived/boards.jsonl
        if d.kind == "metatft_raw_match" and d.abs_path.stem in covered_metatft_uuids:
            new_files_map[d.rel_path] = {
                "source": d.source,
                "kind": d.kind,
                "scope_key": d.scope_key,
                "rel_path": d.rel_path,
                "size": size_b,
                "mtime_ns": mtime_ns,
                "sha256": "",
                "ingested_at_utc": now_utc,
                "skipped_covered": True,
                "skipped_reason": "metatft_uuid_covered_by_derived_boards",
                "raw_records_extracted": 0,
                "kept_records": 0,
                "malformed_records": 0,
                "empty_boards": 0,
                "dead_opponents_dropped": 0,
                "boards_empty_after_unmapped_filter": 0,
                "trajectory_prep_steps_scanned": 0,
                "trajectory_intra_board_shuffles_stripped": 0,
                "trajectory_intermediate_prep_steps_stripped": 0,
                "mapped_units": 0,
                "unmapped_units": 0,
                "unmapped_champion_counts": {},
                "unmapped_item_counts": {},
            }
            continue

        # Actually parse this file
        files_actually_parsed += 1
        file_sha = _file_sha256(d.abs_path)

        if d.kind in ("combat_corpus", "combat_single"):
            pres = parse_combat_truth_file(
                d.abs_path,
                source=d.source,
                is_external_metatft=False,
                source_file=d.rel_path,
                source_run=d.source_run,
                scope_key=d.scope_key,
                priority=d.priority,
                dp=dp,
            )
            if d.kind == "combat_corpus":
                covered_combat_ids_by_scope[d.scope_key].update(pres.covered_combat_ids)
        elif d.kind == "auto_scout":
            pres = parse_auto_scout_file(
                d.abs_path,
                source=d.source,
                source_file=d.rel_path,
                source_run=d.source_run,
                scope_key=d.scope_key,
                dp=dp,
            )
        elif d.kind == "trajectory":
            pres = parse_trajectory_file(
                d.abs_path,
                source=d.source,
                source_file=d.rel_path,
                source_run=d.source_run,
                scope_key=d.scope_key,
                dp=dp,
            )
        elif d.kind.startswith("metatft_"):
            subkind = d.kind.replace("metatft_", "", 1)
            pres = parse_metatft_file(
                d.abs_path,
                source_file=d.rel_path,
                subkind=subkind,
                dp=dp,
                skip_metatft_uuids=(
                    covered_metatft_uuids if d.kind == "metatft_derived_combat_corpus" else None
                ),
            )
            if d.kind == "metatft_derived_boards":
                covered_metatft_uuids.update(pres.covered_metatft_uuids)
        else:
            continue

        if pres.parse_error is not None:
            # Do NOT watermark a file that failed to parse (e.g., concurrent write by collector)
            parse_errors.append({"file": d.rel_path, "source": d.source, "error": pres.parse_error})
            continue

        newly_parsed_samples.extend(pres.samples)
        wm_entry: dict[str, Any] = {
            "source": d.source,
            "kind": d.kind,
            "scope_key": d.scope_key,
            "rel_path": d.rel_path,
            "size": size_b,
            "mtime_ns": mtime_ns,
            "sha256": file_sha,
            "ingested_at_utc": now_utc,
            "skipped_covered": False,
            "raw_records_extracted": pres.raw_records_extracted,
            "kept_records": len(pres.samples),
            "malformed_records": pres.malformed_records,
            "empty_boards": pres.empty_boards,
            "dead_opponents_dropped": pres.dead_opponents_dropped,
            "boards_empty_after_unmapped_filter": pres.boards_empty_after_unmapped_filter,
            "trajectory_prep_steps_scanned": pres.trajectory_prep_steps_scanned,
            "trajectory_intra_board_shuffles_stripped": pres.trajectory_intra_board_shuffles_stripped,
            "trajectory_intermediate_prep_steps_stripped": pres.trajectory_intermediate_prep_steps_stripped,
            "mapped_units": pres.mapped_units,
            "unmapped_units": pres.unmapped_units,
            "unmapped_champion_counts": pres.unmapped_champion_counts,
            "unmapped_item_counts": pres.unmapped_item_counts,
        }
        if d.kind == "combat_corpus":
            wm_entry["covered_combat_ids"] = sorted(pres.covered_combat_ids)
        elif d.kind == "metatft_derived_boards":
            wm_entry["covered_metatft_uuids"] = sorted(pres.covered_metatft_uuids)
        new_files_map[d.rel_path] = wm_entry

    # Deduplicate combined sample pool
    all_candidates = reused_samples + newly_parsed_samples
    deduped_samples, dedup_counts = _deduplicate_samples(all_candidates)

    # Aggregate manifest provenance & filtering counters across all active watermarked files
    file_counts_by_source: Counter[str] = Counter(d.source for d in discovered)
    raw_records_by_source: Counter[str] = Counter()
    pre_dedup_valid_by_source: Counter[str] = Counter()
    source_counts: Counter[str] = Counter(s["source"] for s in deduped_samples)

    combat_files_covered = 0
    metatft_raw_covered = 0
    malformed_total = 0
    empty_boards_total = 0
    dead_opps_total = 0
    empty_after_unmapped_total = 0
    traj_prep_scanned = 0
    traj_shuffles_stripped = 0
    traj_interm_stripped = 0
    mt_mapped_units = 0
    mt_unmapped_units = 0
    mt_unmapped_champs: Counter[str] = Counter()
    mt_unmapped_items: Counter[str] = Counter()

    for wm in new_files_map.values():
        src = str(wm.get("source", ""))
        raw_records_by_source[src] += int(wm.get("raw_records_extracted", 0))
        pre_dedup_valid_by_source[src] += int(wm.get("kept_records", 0))
        if wm.get("skipped_covered"):
            if wm.get("skipped_reason") == "combat_id_covered_by_corpus":
                combat_files_covered += 1
            elif wm.get("skipped_reason") == "metatft_uuid_covered_by_derived_boards":
                metatft_raw_covered += 1
        malformed_total += int(wm.get("malformed_records", 0))
        empty_boards_total += int(wm.get("empty_boards", 0))
        dead_opps_total += int(wm.get("dead_opponents_dropped", 0))
        empty_after_unmapped_total += int(wm.get("boards_empty_after_unmapped_filter", 0))
        traj_prep_scanned += int(wm.get("trajectory_prep_steps_scanned", 0))
        traj_shuffles_stripped += int(wm.get("trajectory_intra_board_shuffles_stripped", 0))
        traj_interm_stripped += int(wm.get("trajectory_intermediate_prep_steps_stripped", 0))
        if src == PROVENANCE_METATFT:
            mt_mapped_units += int(wm.get("mapped_units", 0))
            mt_unmapped_units += int(wm.get("unmapped_units", 0))
            for k, v in (wm.get("unmapped_champion_counts") or {}).items():
                mt_unmapped_champs[str(k)] += int(v)
            for k, v in (wm.get("unmapped_item_counts") or {}).items():
                mt_unmapped_items[str(k)] += int(v)

    total_pre_dedup_valid = sum(pre_dedup_valid_by_source.values())
    cum_total_dups = max(0, total_pre_dedup_valid - len(deduped_samples))
    if schema_or_pack_changed:
        cum_within_dups = int(dedup_counts["within_source_duplicates_removed"])
        cum_cross_dups = int(dedup_counts["cross_source_duplicates_merged"])
    else:
        prev_dedup = prev_state.get("cumulative_dedup", {}) if isinstance(prev_state.get("cumulative_dedup"), dict) else {}
        if not modified_rels and not deleted_rels:
            cum_within_dups = int(prev_dedup.get("within_source_duplicates_removed", 0)) + int(
                dedup_counts["within_source_duplicates_removed"]
            )
            cum_cross_dups = max(0, cum_total_dups - cum_within_dups)
        else:
            cum_within_dups = int(dedup_counts["within_source_duplicates_removed"])
            cum_cross_dups = max(0, cum_total_dups - cum_within_dups)

    metatft_records = int(source_counts.get(PROVENANCE_METATFT, 0))
    mt_deduped_samples = [s for s in deduped_samples if s["is_external_metatft"]]
    mt_unique_matches = len({str(s["game_id"]) for s in mt_deduped_samples})
    mt_mapped_units_deduped = sum(len(s["units"]) for s in mt_deduped_samples)
    mt_unmapped_units_on_kept = sum(int(s.get("unmapped_unit_count", 0)) for s in mt_deduped_samples)
    if not mt_disc_meta["dir_exists"]:
        metatft_status = "missing"
    elif mt_disc_meta["data_files_count"] == 0:
        metatft_status = "empty_directory"
    elif metatft_records > 0:
        metatft_status = "ingested"
    else:
        metatft_status = "no_valid_records"

    # Build priors artifact
    priors_payload = build_position_priors(
        deduped_samples,
        dp,
        metatft_status=metatft_status,
        metatft_records=metatft_records,
        source_counts=dict(source_counts),
        generated_at_utc=now_utc,
    )

    # Atomically write `position_samples.jsonl`
    samples_lines = "\n".join(json.dumps(s, ensure_ascii=False) for s in deduped_samples)
    if samples_lines:
        samples_lines += "\n"
    _atomic_write_text(samples_path, samples_lines)

    # Atomically write `position_priors_by_stage.json`
    _atomic_write_json(priors_path, priors_payload)

    # Atomically write `ingest_state.json`
    state_payload = {
        "schema_version": POSITION_INGEST_SCHEMA_VERSION,
        "updated_at_utc": now_utc,
        "g5_calibrated_config_sha256": dp.g5_config_sha256,
        "datapack_champions_sha256": dp.datapack_hashes.get("champions.json", ""),
        "cumulative_dedup": {
            "within_source_duplicates_removed": cum_within_dups,
            "cross_source_duplicates_merged": cum_cross_dups,
            "total_duplicates_removed": cum_total_dups,
        },
        "files": dict(sorted(new_files_map.items())),
    }
    _atomic_write_json(state_path, state_payload)

    run_mode = "full_build" if schema_or_pack_changed else "incremental_update"
    manifest_payload = {
        "schema_version": POSITION_INGEST_SCHEMA_VERSION,
        "generated_at_utc": now_utc,
        "repo_root": str(root),
        "out_dir": str(resolved_out),
        "datapack_dir": str(resolved_data),
        "datapack_set_id": dp.set_id,
        "datapack_patch": dp.patch,
        "g5_calibrated_config_path": str(dp.g5_config_path),
        "g5_calibrated_config_sha256": dp.g5_config_sha256,
        "datapack_hashes": dict(dp.datapack_hashes),
        "metatft_positions_dir": str(resolved_mt),
        "metatft_positions_status": metatft_status,
        "metatft_data_files_discovered": int(mt_disc_meta["data_files_count"]),
        "metatft_ignored_non_data_files": int(mt_disc_meta["ignored_non_data_files_count"]),
        "metatft_records": metatft_records,
        "metatft_positions_count": metatft_records,
        "metatft_unique_matches": mt_unique_matches,
        "metatft_mapped_units": mt_mapped_units_deduped,
        "metatft_unmapped_units": mt_unmapped_units,
        "metatft_unmapped_units_on_kept_boards": mt_unmapped_units_on_kept,
        "metatft_unmapped_champion_counts": dict(mt_unmapped_champs.most_common(50)),
        "metatft_unmapped_item_counts": dict(mt_unmapped_items.most_common(50)),
        "total_samples": len(deduped_samples),
        "kept_samples": len(deduped_samples),
        "local_samples": len(deduped_samples) - metatft_records,
        "file_counts_by_source": {s: int(file_counts_by_source.get(s, 0)) for s in VALID_PROVENANCE_SOURCES},
        "raw_records_by_source": {s: int(raw_records_by_source.get(s, 0)) for s in VALID_PROVENANCE_SOURCES},
        "source_counts": {s: int(source_counts.get(s, 0)) for s in VALID_PROVENANCE_SOURCES},
        "deduplication_summary": {
            "within_source_duplicates_removed": cum_within_dups,
            "cross_source_duplicates_merged": cum_cross_dups,
            "combat_files_covered_by_corpus": combat_files_covered,
            "metatft_raw_covered_by_derived": metatft_raw_covered,
            "total_duplicates_removed": cum_total_dups,
        },
        "filtering_summary": {
            "malformed_records_dropped": malformed_total,
            "empty_boards_dropped": empty_boards_total,
            "dead_opponents_dropped": dead_opps_total,
            "boards_empty_after_unmapped_filter": empty_after_unmapped_total,
            "trajectory_prep_steps_scanned": traj_prep_scanned,
            "trajectory_intra_board_shuffles_stripped": traj_shuffles_stripped,
            "trajectory_intermediate_prep_steps_stripped": traj_interm_stripped,
            "parse_errors": parse_errors[:50],
        },
        "incremental_run": {
            "mode": run_mode,
            "files_discovered": len(discovered),
            "files_reused": len(unchanged_rels),
            "files_ingested": files_actually_parsed,
            "files_modified": len(modified_rels),
            "files_deleted": len(deleted_rels),
            "new_samples_added": max(0, len(deduped_samples) - prev_sample_count),
        },
        "output_artifacts": {
            "position_samples_jsonl": str(samples_path),
            "position_priors_by_stage_json": str(priors_path),
            "ingest_manifest_json": str(manifest_path),
            "ingest_state_json": str(state_path),
        },
    }
    _atomic_write_json(manifest_path, manifest_payload)
    return manifest_payload


def load_position_priors(path_or_dir: str | Path) -> dict[str, Any]:
    """Loads `position_priors_by_stage.json` from a file path or positions directory."""
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "position_priors_by_stage.json"
    if not p.is_file():
        raise FileNotFoundError(f"Position priors artifact not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def query_tile_prior(
    priors: Mapping[str, Any],
    *,
    stage: Optional[int | str] = None,
    role: Optional[str] = None,
    champion_id: Optional[str] = None,
    trait: Optional[str] = None,
) -> list[float]:
    """Returns a normalized 28-tile probability vector (`tile_id 0..27`) for downstream trainers."""
    if champion_id:
        c_entry = ((priors.get("carry_priors") or {}).get("by_champion") or {}).get(champion_id)
        if isinstance(c_entry, Mapping) and isinstance(c_entry.get("tile_heatmap_28"), list):
            return [float(x) for x in c_entry["tile_heatmap_28"]]

    if stage is not None:
        sb = _stage_bucket(int(stage)) if isinstance(stage, int) or str(stage).isdigit() else str(stage)
        s_entry = (priors.get("by_stage") or {}).get(sb)
        if isinstance(s_entry, Mapping):
            if role:
                r_entry = (s_entry.get("role_tile_heatmaps") or {}).get(role)
                if isinstance(r_entry, Mapping) and isinstance(r_entry.get("tile_heatmap_28"), list):
                    return [float(x) for x in r_entry["tile_heatmap_28"]]
            if isinstance(s_entry.get("tile_heatmap_28"), list):
                return [float(x) for x in s_entry["tile_heatmap_28"]]

    if role:
        r_entry = (priors.get("by_role") or {}).get(role)
        if isinstance(r_entry, Mapping) and isinstance(r_entry.get("tile_heatmap_28"), list):
            return [float(x) for x in r_entry["tile_heatmap_28"]]

    if trait:
        t_entry = (priors.get("trait_priors") or {}).get(trait)
        if isinstance(t_entry, Mapping) and isinstance(t_entry.get("tile_heatmap_28"), list):
            return [float(x) for x in t_entry["tile_heatmap_28"]]

    ov = priors.get("overall") or {}
    if isinstance(ov.get("tile_heatmap_28"), list) and len(ov["tile_heatmap_28"]) == 28:
        return [float(x) for x in ov["tile_heatmap_28"]]
    return [1.0 / 28.0] * 28


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="AutoTFT Multi-Source Positioning Data Ingestion & Stage/Role Prior Builder"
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
        help="Output directory (default: <repo-root>/data/m5_artifacts/real_train/positions)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="S19 datapack directory (default: <repo-root>/data/s19_19.1b)",
    )
    parser.add_argument(
        "--m3-dir",
        type=Path,
        default=None,
        help="M3 artifacts directory (default: <repo-root>/data/m3_artifacts)",
    )
    parser.add_argument(
        "--m5-dir",
        type=Path,
        default=None,
        help="M5 artifacts directory (default: <repo-root>/data/m5_artifacts)",
    )
    parser.add_argument(
        "--metatft-dir",
        type=Path,
        default=None,
        help="Optional MetaTFT positions sidecar directory (default: <repo-root>/data/metatft_positions)",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore incremental watermarks and rebuild all outputs from scratch",
    )
    args = parser.parse_args(argv)

    manifest = run_position_ingest(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        m3_artifacts_dir=args.m3_dir,
        m5_artifacts_dir=args.m5_dir,
        metatft_positions_dir=args.metatft_dir,
        force_rebuild=args.force_rebuild,
    )
    summary = {
        "total_samples": manifest["total_samples"],
        "local_samples": manifest["local_samples"],
        "metatft_positions_status": manifest["metatft_positions_status"],
        "metatft_records": manifest["metatft_records"],
        "metatft_mapped_units": manifest["metatft_mapped_units"],
        "metatft_unmapped_units": manifest["metatft_unmapped_units"],
        "source_counts": manifest["source_counts"],
        "deduplication_summary": manifest["deduplication_summary"],
        "filtering_summary": {
            k: v for k, v in manifest["filtering_summary"].items() if k != "parse_errors"
        },
        "parse_error_count": len(manifest["filtering_summary"]["parse_errors"]),
        "g5_calibrated_config_sha256": manifest["g5_calibrated_config_sha256"],
        "incremental_run": manifest["incremental_run"],
        "output_artifacts": manifest["output_artifacts"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
