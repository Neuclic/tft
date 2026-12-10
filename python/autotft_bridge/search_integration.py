"""Real-time End-of-Prep Online Positioning & Item-Assignment Integration (`PLAN_v3.0.md` §7.4, §8.1, §11 M4).

Connects `PlayerViewObservation` + `AutoScoutMacro` candidate opponents to the Rust CRN
online positioning solver (`crates/tft-search` exposed via `tft_py.OnlinePositioningSolver` /
`tft_py.solve_positioning`), translating `SearchResult` (`move_instructions` &
`equip_instructions`) into verified `ClosedLoopGuiFsm` action primitives (`MoveOrSwapUnitAction`
and `ApplyItemOrConsumableAction`).

When `tft_py` has not yet been rebuilt with `tft-search`, `OnlineSearchPositioningAdapter`
either raises a clear `RuntimeError` (when `backend="rust"` or `allow_python_fallback=False`)
or executes a deterministic CRN candidate positioning fallback powered by the live Rust
`tft_py` combat simulator (`compile_matchup_json` + `simulate_g5_distribution`) with exact
minimum-swap cycle decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Literal

from .contracts import (
    BLUE_ROW_OFFSET,
    BLUE_TILE_OFFSET,
    BOARD_COLS,
    BOARD_TILES,
    ITEM_SLOTS,
    ActionExecutionResult,
    ApplyItemOrConsumableAction,
    BoardUnitView,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PlayerViewObservation,
    blue_tile_id,
    tile_id_to_blue_local,
)
from .input_fsm import ClosedLoopGuiFsm, PrepBudgetTracker
from .layout_1080p import DEFAULT_DATA_DIR
from .virtual_client import S19GameData, load_s19_game_data

# Ensure `tft_py` is importable from crates/tft-py/python
_TFT_PY_DIR = Path(__file__).resolve().parents[2] / "crates" / "tft-py" / "python"
if str(_TFT_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_TFT_PY_DIR))

try:
    import tft_py  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - surfaced clearly at solve time
    tft_py = None  # type: ignore[assignment]


RiskModeName = Literal["Auto", "ExpectedValue", "MinimaxRegret"]
SearchBackendMode = Literal["auto", "rust", "python_crn"]
PositioningGuiAction = MoveOrSwapUnitAction | ApplyItemOrConsumableAction
SolverCallable = Callable[[dict[str, Any]], dict[str, Any]]

_THIEFS_GLOVES_ID = "TFT_Item_ThiefsGloves"

# Cached Rust solver instances per resolved data_dir path
_RUST_SOLVER_CACHE: dict[str, Any] = {}


@dataclass(slots=True)
class SearchAdapterConfig:
    """Configuration for `OnlineSearchPositioningAdapter` (mirrors `tft-search::SearchConfig`)."""

    seeds_per_opponent: int = 32
    max_candidates: int = 64
    time_budget_ms: int = 200
    risk_mode: RiskModeName = "Auto"
    low_hp_threshold: int = 30
    base_seed: int = 19001
    min_score_gain: float = 0.05
    max_actions_to_execute: int = 10
    min_stage_to_search: int = 2
    include_unequipped_items: bool = True
    sim_config_overrides: dict[str, Any] | None = None
    backend: SearchBackendMode = "auto"
    allow_python_fallback: bool = True
    python_fallback_max_candidates: int = 8
    python_fallback_seeds_per_opponent: int = 12


@dataclass(slots=True)
class PositioningPlanResult:
    """Result of planning end-of-prep positioning swaps and flexible item equips."""

    used_backend: str
    skipped_reason: str | None = None
    request: dict[str, Any] | None = None
    raw_result: dict[str, Any] | None = None
    move_actions: list[MoveOrSwapUnitAction] = field(default_factory=list)
    equip_actions: list[ApplyItemOrConsumableAction] = field(default_factory=list)
    actions: list[PositioningGuiAction] = field(default_factory=list)
    best_candidate_idx: int = 0
    baseline_score: float = 0.0
    best_score: float = 0.0
    score_gain: float = 0.0
    baseline_win_rate: float = 0.0
    best_win_rate: float = 0.0
    active_risk_mode: str = "ExpectedValue"
    candidates_evaluated: int = 0
    total_combats_run: int = 0
    elapsed_ms: float = 0.0


@dataclass(slots=True)
class PositioningExecutionReport:
    """Closed-loop GUI execution report for an online search positioning plan."""

    plan: PositioningPlanResult
    executed_results: list[ActionExecutionResult] = field(default_factory=list)
    actions_attempted: int = 0
    actions_verified: int = 0
    actions_failed: int = 0
    stopped_early_reason: str | None = None
    final_observation: PlayerViewObservation | None = None


# ---------------------------------------------------------------------------
# Provably Minimum-Swap Cycle & Open-Path Decomposition (Blue Half 28..55)
# ---------------------------------------------------------------------------

UnitSig = tuple[str, int, tuple[str, ...], int]


def _unit_signature_from_dict(u: dict[str, Any], exclude_items: list[str] | None = None) -> UnitSig:
    items = list(u.get("items", []))
    if exclude_items:
        for rem in exclude_items:
            if rem in items:
                items.remove(rem)
    items.sort()
    return (
        str(u["champion_id"]),
        int(u.get("star", 1)),
        tuple(items),
        int(u.get("permanent_stacks", 0)),
    )


def _blue_tile_from_unit_dict(u: dict[str, Any]) -> int:
    row = int(u["row"])
    col = int(u["col"])
    if bool(u.get("is_player_local_coords", True)):
        return blue_tile_id(row, col)
    if row < BLUE_ROW_OFFSET:
        return blue_tile_id(row, col)
    return row * BOARD_COLS + col


def simulate_board_moves(
    initial_board: dict[int, UnitSig],
    moves: list[dict[str, int]],
) -> dict[int, UnitSig]:
    """Simulate a sequence of `{src_tile_id, dst_tile_id}` moves/swaps on a Blue board map."""
    board = dict(initial_board)
    for mv in moves:
        src = int(mv["src_tile_id"])
        dst = int(mv["dst_tile_id"])
        if src == dst:
            continue
        if src not in board:
            raise ValueError(f"Invalid move: source tile {src} is empty")
        if dst in board:
            board[src], board[dst] = board[dst], board[src]
        else:
            board[dst] = board.pop(src)
    return board


def plan_minimum_swaps_python(
    initial_board: dict[int, UnitSig],
    target_board: dict[int, UnitSig],
) -> list[dict[str, int]]:
    """Decompose `initial_board -> target_board` into minimum `BoardMoveInstruction`s.

    Handles both open paths into empty tiles and disjoint cycles, and matches identical
    unit equivalence classes to avoid wasted swaps. Verifies by simulation before returning.
    """
    if initial_board == target_board:
        return []

    # 1. Keep stationary fixed points untouched
    remaining_src: dict[UnitSig, list[int]] = {}
    remaining_dst: dict[UnitSig, list[int]] = {}
    fixed_tiles: set[int] = set()

    for tile in sorted(initial_board.keys()):
        sig = initial_board[tile]
        if target_board.get(tile) == sig:
            fixed_tiles.add(tile)
        else:
            remaining_src.setdefault(sig, []).append(tile)

    for tile in sorted(target_board.keys()):
        if tile in fixed_tiles:
            continue
        sig = target_board[tile]
        remaining_dst.setdefault(sig, []).append(tile)

    # 2. Pair remaining identical units into a bijection `cur_tile_to_goal`
    cur_tile_to_goal: dict[int, int] = {}
    for sig, srcs in remaining_src.items():
        dsts = remaining_dst.get(sig, [])
        if len(srcs) != len(dsts):
            raise ValueError(f"Unit multiset mismatch for signature {sig}: {len(srcs)} != {len(dsts)}")
        for s_tile, d_tile in zip(srcs, dsts):
            cur_tile_to_goal[s_tile] = d_tile

    moves: list[dict[str, int]] = []
    occupied_fixed = set(fixed_tiles)

    while cur_tile_to_goal:
        # Rule A: peel any unit whose goal tile is currently unoccupied (open path tail)
        open_src: int | None = None
        for s_tile in sorted(cur_tile_to_goal.keys()):
            g_tile = cur_tile_to_goal[s_tile]
            if g_tile not in cur_tile_to_goal and g_tile not in occupied_fixed:
                open_src = s_tile
                break
        if open_src is not None:
            g_tile = cur_tile_to_goal.pop(open_src)
            moves.append({"src_tile_id": open_src, "dst_tile_id": g_tile})
            occupied_fixed.add(g_tile)
            continue

        # Rule B: pure disjoint cycle -> swap lowest-tile unit directly into its final goal
        src = min(cur_tile_to_goal.keys())
        dst = cur_tile_to_goal[src]
        dst_goal = cur_tile_to_goal.pop(dst)
        moves.append({"src_tile_id": src, "dst_tile_id": dst})
        occupied_fixed.add(dst)
        if dst_goal == src:
            cur_tile_to_goal.pop(src, None)
            occupied_fixed.add(src)
        else:
            cur_tile_to_goal[src] = dst_goal

    # Self-verify exact board equivalence
    reconstructed = simulate_board_moves(initial_board, moves)
    if reconstructed != target_board:
        raise RuntimeError("Minimum-swap cycle decomposition failed self-verification")
    return moves


# ---------------------------------------------------------------------------
# OnlineSearchPositioningAdapter
# ---------------------------------------------------------------------------


class OnlineSearchPositioningAdapter:
    """Bridges `PlayerViewObservation` + `AutoScoutMacro` to `tft-search` & `ClosedLoopGuiFsm`."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        config: SearchAdapterConfig | None = None,
        solver_fn: SolverCallable | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.config = config if config is not None else SearchAdapterConfig()
        self.data: S19GameData = load_s19_game_data(self.data_dir)
        self._solver_fn = solver_fn

    @staticmethod
    def has_rust_solver() -> bool:
        """Return `True` if the loaded `tft_py` extension exposes Rust `tft-search` bindings."""
        if tft_py is None:
            return False
        return any(
            hasattr(tft_py, attr)
            for attr in ("OnlinePositioningSolver", "solve_positioning", "solve_positioning_json")
        )

    # -----------------------------------------------------------------------
    # SearchRequest Construction (Player-View Only)
    # -----------------------------------------------------------------------

    def _sanitize_items(self, items: list[str]) -> list[str]:
        clean: list[str] = []
        seen_unique: set[str] = set()
        for iid in items:
            if iid not in self.data.items:
                continue
            if iid in self.data.unique_items:
                if iid in seen_unique:
                    continue
                seen_unique.add(iid)
            clean.append(iid)
            if len(clean) >= 3:
                break
        return clean

    def _units_to_team_setup(
        self,
        units: list[BoardUnitView],
        augments: list[str],
        player_name: str,
        is_blue: bool,
    ) -> dict[str, Any]:
        placed: list[tuple[int, int, dict[str, Any]]] = []
        used_coords: set[tuple[int, int]] = set()
        for u in units:
            if u.row < 0 or u.champion_id not in self.data.champions:
                continue
            if is_blue and u.team == "Red":
                continue
            local_row = (u.row - BLUE_ROW_OFFSET) if u.row >= BLUE_ROW_OFFSET else (u.row % 4)
            col = max(0, min(BOARD_COLS - 1, int(u.col)))
            local_row = max(0, min(3, int(local_row)))
            if (local_row, col) in used_coords:
                continue
            used_coords.add((local_row, col))
            placed.append(
                (
                    local_row,
                    col,
                    {
                        "champion_id": str(u.champion_id),
                        "star": int(max(1, min(3, u.star))),
                        "row": local_row,
                        "col": col,
                        "items": self._sanitize_items(list(u.items)),
                        "permanent_stacks": int(max(0, u.permanent_stacks)),
                        "is_player_local_coords": True,
                    },
                )
            )
        placed.sort(key=lambda entry: (entry[0], entry[1]))
        valid_augments = [str(a) for a in augments if a in self.data.augments]
        return {
            "player_name": player_name,
            "augments": valid_augments,
            "units": [entry[2] for entry in placed],
        }

    def build_search_request(
        self,
        obs: PlayerViewObservation,
        scouted_opponents: dict[int, OpponentScoutView] | None = None,
        candidate_opponents_mask: int | None = None,
        seed_offset: int = 0,
    ) -> dict[str, Any] | None:
        """Build a canonical `tft-search::SearchRequest` JSON dict strictly from Player-View data."""
        blue_units = [u for u in obs.board if u.team != "Red" and u.row >= 0]
        blue_team = self._units_to_team_setup(
            blue_units,
            list(obs.augments),
            player_name="Blue_Seat0",
            is_blue=True,
        )
        if not blue_team["units"]:
            return None

        # Merge opponent scout snapshots (explicit scouted_opponents takes precedence)
        merged_opps: dict[int, OpponentScoutView] = {o.seat_idx: o for o in obs.opponents}
        if scouted_opponents:
            for seat_idx, sc in scouted_opponents.items():
                merged_opps[int(seat_idx)] = sc

        eff_mask = (
            int(candidate_opponents_mask)
            if candidate_opponents_mask is not None
            else int(obs.candidate_opponents_mask)
        )

        # Select alive candidate opponents with non-empty scouted boards
        cand_views: list[OpponentScoutView] = []
        fallback_alive: list[OpponentScoutView] = []
        for seat_idx in sorted(merged_opps.keys()):
            opp = merged_opps[seat_idx]
            if not opp.alive or not opp.units:
                continue
            fallback_alive.append(opp)
            is_cand = opp.is_candidate_opponent or (
                eff_mask != 0 and ((eff_mask >> seat_idx) & 1) != 0
            )
            if is_cand:
                cand_views.append(opp)

        selected_opps = cand_views if cand_views else fallback_alive
        if not selected_opps:
            return None

        uniform_weight = 1.0 / float(len(selected_opps))
        opponent_entries: list[dict[str, Any]] = []
        for opp in selected_opps:
            opp_team = self._units_to_team_setup(
                list(opp.units),
                list(opp.augments),
                player_name=f"Red_Seat{opp.seat_idx}",
                is_blue=False,
            )
            if not opp_team["units"]:
                continue
            opponent_entries.append(
                {
                    "seat_idx": int(opp.seat_idx),
                    "weight": uniform_weight,
                    "team": opp_team,
                }
            )
        if not opponent_entries:
            return None

        # Normalize weights in case any opponent board had no valid schema units
        w_norm = 1.0 / float(len(opponent_entries))
        for entry in opponent_entries:
            entry["weight"] = w_norm

        unequipped_items: list[dict[str, Any]] = []
        if self.config.include_unequipped_items:
            for it in sorted(obs.items, key=lambda x: x.slot):
                if it.is_consumable or it.item_id not in self.data.items:
                    continue
                if self.data.is_component(it.item_id):
                    continue
                if 0 <= it.slot < ITEM_SLOTS:
                    unequipped_items.append(
                        {
                            "item_slot": int(it.slot),
                            "item_id": str(it.item_id),
                        }
                    )

        stage_val = max(1, min(10, int(obs.stage)))
        hp_val = max(1, min(100, int(obs.hp)))
        base_seed = (
            int(self.config.base_seed)
            + stage_val * 1000
            + int(obs.round_num) * 100
            + int(seed_offset)
        )

        config_dict: dict[str, Any] = {
            "seeds_per_opponent": int(max(1, self.config.seeds_per_opponent)),
            "max_candidates": int(max(1, self.config.max_candidates)),
            "time_budget_ms": int(max(10, self.config.time_budget_ms)),
            "risk_mode": str(self.config.risk_mode),
            "low_hp_threshold": int(max(0, min(100, self.config.low_hp_threshold))),
            "base_seed": int(base_seed),
        }
        if self.config.sim_config_overrides is not None:
            config_dict["sim_config_overrides"] = dict(self.config.sim_config_overrides)

        return {
            "stage": stage_val,
            "player_hp": hp_val,
            "blue_team": blue_team,
            "unequipped_items": unequipped_items,
            "opponents": opponent_entries,
            "config": config_dict,
        }

    # -----------------------------------------------------------------------
    # Result -> ClosedLoopGuiFsm Action Translation
    # -----------------------------------------------------------------------

    @staticmethod
    def translate_result_to_actions(
        result: dict[str, Any],
        obs: PlayerViewObservation | None = None,
        max_actions: int | None = None,
    ) -> tuple[list[MoveOrSwapUnitAction], list[ApplyItemOrConsumableAction]]:
        """Translate `SearchResult` (`move_instructions` + `equip_instructions`) into `GuiAction`s.

        Per `crates/tft-search/src/types.rs`, all `move_instructions` execute first on Blue
        global tiles `28..=55`, followed by `equip_instructions` referencing each target unit's
        post-move `dst_tile_id`.
        """
        move_actions: list[MoveOrSwapUnitAction] = []
        equip_actions: list[ApplyItemOrConsumableAction] = []

        valid_item_slots: set[int] | None = (
            {it.slot for it in obs.items} if obs is not None else None
        )

        for mv in result.get("move_instructions", []):
            src = int(mv["src_tile_id"])
            dst = int(mv["dst_tile_id"])
            if src == dst:
                continue
            if not (BLUE_TILE_OFFSET <= src < BOARD_TILES and BLUE_TILE_OFFSET <= dst < BOARD_TILES):
                continue
            move_actions.append(
                MoveOrSwapUnitAction(
                    src_kind="board",
                    src_idx=src,
                    dst_kind="board",
                    dst_idx=dst,
                )
            )

        for eq in result.get("equip_instructions", []):
            slot = int(eq["item_slot"])
            dst = int(eq["dst_tile_id"])
            if not (0 <= slot < ITEM_SLOTS and BLUE_TILE_OFFSET <= dst < BOARD_TILES):
                continue
            if valid_item_slots is not None and slot not in valid_item_slots:
                continue
            equip_actions.append(
                ApplyItemOrConsumableAction(
                    item_slot=slot,
                    dst_kind="board",
                    dst_idx=dst,
                )
            )

        if max_actions is not None and max_actions >= 0:
            total = len(move_actions) + len(equip_actions)
            if total > max_actions:
                # Truncating mid-cycle would corrupt swaps; keep equips if moves exceed cap
                if len(move_actions) > max_actions:
                    move_actions = []
                    equip_actions = equip_actions[:max_actions]
                else:
                    equip_actions = equip_actions[: max_actions - len(move_actions)]

        return move_actions, equip_actions

    # -----------------------------------------------------------------------
    # Solver Invocation (Rust `tft_py` -> Clear Error / CRN Fallback)
    # -----------------------------------------------------------------------

    def _invoke_rust_solver(self, req_dict: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if tft_py is None:
            raise RuntimeError(
                "tft_py extension is not available; cannot invoke Rust tft-search solver."
            )
        req_json = json.dumps(req_dict)
        data_dir_str = str(self.data_dir.resolve())

        if hasattr(tft_py, "OnlinePositioningSolver"):
            solver = _RUST_SOLVER_CACHE.get(data_dir_str)
            if solver is None:
                solver = tft_py.OnlinePositioningSolver(data_dir_str)
                _RUST_SOLVER_CACHE[data_dir_str] = solver
            if hasattr(solver, "solve"):
                raw = solver.solve(req_json)
            else:
                raw = solver.solve_json(req_json)
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
            return parsed, "rust_solver"

        if hasattr(tft_py, "solve_positioning"):
            raw = tft_py.solve_positioning(data_dir_str, req_json)
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
            return parsed, "rust_function"

        if hasattr(tft_py, "solve_positioning_json"):
            raw = tft_py.solve_positioning_json(data_dir_str, req_json)
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
            return parsed, "rust_function"

        raise RuntimeError(
            "tft_py does not yet expose `OnlinePositioningSolver` or `solve_positioning` "
            "(rebuild `crates/tft-py` with `tft-search` enabled, or enable `allow_python_fallback=True`)."
        )

    def _can_equip_item_on_unit_dict(self, item_id: str, unit: dict[str, Any]) -> bool:
        if item_id not in self.data.items or self.data.is_component(item_id):
            return False
        cur_items = list(unit.get("items", []))
        if _THIEFS_GLOVES_ID in cur_items:
            return False
        if item_id == _THIEFS_GLOVES_ID:
            return len(cur_items) == 0
        if len(cur_items) >= 3:
            return False
        if item_id in self.data.unique_items and item_id in cur_items:
            return False
        granted = self.data.item_grants_trait.get(item_id)
        if granted is not None:
            champ = self.data.champions.get(str(unit["champion_id"]), {})
            if granted in champ.get("traits", []):
                return False
            if any(self.data.item_grants_trait.get(it) == granted for it in cur_items):
                return False
        return True

    def _generate_fallback_candidates(
        self,
        req: dict[str, Any],
    ) -> list[tuple[str, dict[str, Any], list[tuple[int, str, int]]]]:
        """Generate deduplicated tactical Blue team candidates for the `tft_py` CRN fallback.

        Returns list of `(label, team_setup_dict, item_assignments)` where `item_assignments`
        is `[(item_slot, item_id, target_unit_idx), ...]`. Candidate 0 is ALWAYS baseline.
        """
        base_team = req["blue_team"]
        base_units: list[dict[str, Any]] = [
            {
                "champion_id": u["champion_id"],
                "star": u["star"],
                "row": u["row"],
                "col": u["col"],
                "items": list(u["items"]),
                "permanent_stacks": u.get("permanent_stacks", 0),
                "is_player_local_coords": True,
            }
            for u in base_team["units"]
        ]
        augments = list(base_team.get("augments", []))
        player_name = base_team.get("player_name", "Blue_Seat0")

        # Classify units by role & carry/tank priority
        def _role(u: dict[str, Any]) -> str:
            return str(self.data.champions.get(u["champion_id"], {}).get("role", "Fighter"))

        def _cost(u: dict[str, Any]) -> int:
            return int(self.data.champions.get(u["champion_id"], {}).get("cost", 1))

        def _range(u: dict[str, Any]) -> int:
            return int(
                self.data.champions.get(u["champion_id"], {}).get("stats", {}).get("range_hex", 1)
            )

        frontline_idxs = [
            i for i, u in enumerate(base_units) if _role(u) in ("Tank", "Fighter") or _range(u) <= 1
        ]
        assassin_idxs = [i for i, u in enumerate(base_units) if _role(u) == "Assassin"]
        backline_idxs = [
            i for i in range(len(base_units)) if i not in frontline_idxs and i not in assassin_idxs
        ]

        frontline_idxs.sort(
            key=lambda i: (
                1 if _role(base_units[i]) == "Tank" else 0,
                base_units[i]["star"],
                _cost(base_units[i]),
                len(base_units[i]["items"]),
            ),
            reverse=True,
        )
        backline_idxs.sort(
            key=lambda i: (
                len(base_units[i]["items"]),
                _cost(base_units[i]),
                base_units[i]["star"],
            ),
            reverse=True,
        )
        assassin_idxs.sort(
            key=lambda i: (len(base_units[i]["items"]), _cost(base_units[i]), base_units[i]["star"]),
            reverse=True,
        )

        # Detect enemy assassins across candidate opponents
        enemy_has_assassin = any(
            str(self.data.champions.get(u["champion_id"], {}).get("role", "")) == "Assassin"
            for opp in req.get("opponents", [])
            for u in opp.get("team", {}).get("units", [])
        )

        def _make_team_with_coords(coords_by_idx: dict[int, tuple[int, int]]) -> dict[str, Any]:
            units_out: list[dict[str, Any]] = []
            for idx, u in enumerate(base_units):
                r, c = coords_by_idx[idx]
                units_out.append(
                    {
                        "champion_id": u["champion_id"],
                        "star": u["star"],
                        "row": r,
                        "col": c,
                        "items": list(u["items"]),
                        "permanent_stacks": u["permanent_stacks"],
                        "is_player_local_coords": True,
                    }
                )
            return {"player_name": player_name, "augments": list(augments), "units": units_out}

        def _place_template(
            front_slots: list[tuple[int, int]],
            back_slots: list[tuple[int, int]],
            ass_slots: list[tuple[int, int]],
        ) -> dict[str, Any]:
            used: set[tuple[int, int]] = set()
            coords: dict[int, tuple[int, int]] = {}
            all_fallback = [(r, c) for r in (0, 1, 2, 3) for c in (3, 2, 4, 1, 5, 0, 6)]

            def _assign(idxs: list[int], prefs: list[tuple[int, int]]) -> None:
                for i in idxs:
                    chosen = None
                    for pos in prefs:
                        if pos not in used:
                            chosen = pos
                            break
                    if chosen is None:
                        for pos in all_fallback:
                            if pos not in used:
                                chosen = pos
                                break
                    assert chosen is not None
                    used.add(chosen)
                    coords[i] = chosen

            _assign(backline_idxs, back_slots)
            _assign(frontline_idxs, front_slots)
            _assign(assassin_idxs, ass_slots)
            return _make_team_with_coords(coords)

        raw_candidates: list[tuple[str, dict[str, Any], list[tuple[int, str, int]]]] = []

        # 0. Baseline (always index 0)
        raw_candidates.append(
            ("baseline", _make_team_with_coords({i: (u["row"], u["col"]) for i, u in enumerate(base_units)}), [])
        )

        # 1. Horizontal mirror flip (col -> 6 - col)
        raw_candidates.append(
            (
                "mirror_flip",
                _make_team_with_coords({i: (u["row"], 6 - u["col"]) for i, u in enumerate(base_units)}),
                [],
            )
        )

        # 2. Carry Left-Back Corner (3, 0) + centered frontline
        raw_candidates.append(
            (
                "carry_left_corner",
                _place_template(
                    front_slots=[(0, 2), (0, 3), (0, 1), (0, 4), (0, 0), (1, 2), (1, 3), (0, 5), (0, 6)],
                    back_slots=[(3, 0), (3, 6), (3, 1), (3, 5), (3, 2), (2, 0), (2, 6)],
                    ass_slots=[(0, 6), (0, 0), (1, 6), (1, 0)],
                ),
                [],
            )
        )

        # 3. Carry Right-Back Corner (3, 6) + right-leaning frontline
        raw_candidates.append(
            (
                "carry_right_corner",
                _place_template(
                    front_slots=[(0, 4), (0, 3), (0, 5), (0, 2), (0, 6), (1, 4), (1, 3), (0, 1), (0, 0)],
                    back_slots=[(3, 6), (3, 0), (3, 5), (3, 1), (3, 4), (2, 6), (2, 0)],
                    ass_slots=[(0, 0), (0, 6), (1, 0), (1, 6)],
                ),
                [],
            )
        )

        # 4. Anti-assassin corner wrap (left or right pocket protecting primary carry)
        if enemy_has_assassin or backline_idxs:
            raw_candidates.append(
                (
                    "anti_assassin_left_pocket",
                    _place_template(
                        front_slots=[(2, 0), (3, 1), (2, 1), (1, 2), (0, 3), (0, 2), (0, 4)],
                        back_slots=[(3, 0), (3, 2), (3, 6), (2, 2), (3, 5)],
                        ass_slots=[(0, 6), (1, 6), (0, 5)],
                    ),
                    [],
                )
            )
            raw_candidates.append(
                (
                    "anti_assassin_right_pocket",
                    _place_template(
                        front_slots=[(2, 6), (3, 5), (2, 5), (1, 4), (0, 3), (0, 4), (0, 2)],
                        back_slots=[(3, 6), (3, 4), (3, 0), (2, 4), (3, 1)],
                        ass_slots=[(0, 0), (1, 0), (0, 1)],
                    ),
                    [],
                )
            )

        # 5. Solo main tank center (0, 3) + staggered row 1 + split carries
        raw_candidates.append(
            (
                "solo_tank_center",
                _place_template(
                    front_slots=[(0, 3), (1, 2), (1, 4), (1, 1), (1, 5), (0, 1), (0, 5)],
                    back_slots=[(3, 0), (3, 6), (3, 2), (3, 4), (2, 0), (2, 6)],
                    ass_slots=[(0, 0), (0, 6), (1, 0), (1, 6)],
                ),
                [],
            )
        )

        # 6. Column-shift (+1 / -1) evasion
        raw_candidates.append(
            (
                "shift_right_1",
                _make_team_with_coords(
                    {i: (u["row"], (u["col"] + 1) % BOARD_COLS) for i, u in enumerate(base_units)}
                ),
                [],
            )
        )

        # 7. Flexible unequipped item slotting on top carry/tank (paired with baseline & best layouts)
        unequipped = req.get("unequipped_items", [])
        if unequipped and base_units:
            ranked_targets = backline_idxs + assassin_idxs + frontline_idxs
            for layout_idx in range(min(3, len(raw_candidates))):
                lbl, tm, _ = raw_candidates[layout_idx]
                tm_copy = {
                    "player_name": tm["player_name"],
                    "augments": list(tm["augments"]),
                    "units": [
                        {**u, "items": list(u["items"])} for u in tm["units"]
                    ],
                }
                assigns: list[tuple[int, str, int]] = []
                for eq in unequipped[:2]:
                    slot = int(eq["item_slot"])
                    iid = str(eq["item_id"])
                    # Tank items prefer frontline, carry items prefer backline/assassins
                    prefer_front = any(
                        tok in iid
                        for tok in ("Warmog", "Bramble", "Gargoyle", "Sunfire", "DragonsClaw", "Crownguard", "ProtectorsVow", "Redemption")
                    )
                    order = (frontline_idxs + backline_idxs + assassin_idxs) if prefer_front else ranked_targets
                    for u_idx in order:
                        if self._can_equip_item_on_unit_dict(iid, tm_copy["units"][u_idx]):
                            tm_copy["units"][u_idx]["items"].append(iid)
                            assigns.append((slot, iid, u_idx))
                            break
                if assigns:
                    raw_candidates.append((f"{lbl}+equip", tm_copy, assigns))

        # Deduplicate by canonical sorted unit signature+coord
        max_cand = min(
            max(1, int(req["config"]["max_candidates"])),
            max(1, int(self.config.python_fallback_max_candidates)),
        )
        deduped: list[tuple[str, dict[str, Any], list[tuple[int, str, int]]]] = []
        seen_sigs: set[tuple[tuple[str, int, int, int, tuple[str, ...]], ...]] = set()
        for lbl, tm, assigns in raw_candidates:
            sig = tuple(
                sorted(
                    (
                        u["champion_id"],
                        int(u["star"]),
                        int(u["row"]),
                        int(u["col"]),
                        tuple(sorted(u["items"])),
                    )
                    for u in tm["units"]
                )
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            deduped.append((lbl, tm, assigns))
            if len(deduped) >= max_cand:
                break
        return deduped

    def _solve_python_crn(self, req: dict[str, Any]) -> dict[str, Any]:
        """Deterministic CRN fallback powered by live Rust `tft_py` batch simulation."""
        if tft_py is None:
            raise RuntimeError("tft_py is not importable; cannot execute CRN fallback.")

        t0 = time.perf_counter()
        cfg = req["config"]
        stage = int(req["stage"])
        player_hp = int(req["player_hp"])
        risk_mode = str(cfg.get("risk_mode", "Auto"))
        low_hp_threshold = int(cfg.get("low_hp_threshold", 30))
        active_risk_mode = (
            "MinimaxRegret"
            if (risk_mode == "MinimaxRegret" or (risk_mode == "Auto" and player_hp <= low_hp_threshold))
            else "ExpectedValue"
        )
        seeds_per_opp = min(
            int(cfg.get("seeds_per_opponent", 32)),
            max(4, int(self.config.python_fallback_seeds_per_opponent)),
        )
        base_seed = int(cfg.get("base_seed", 19001))
        budget_ms = float(cfg.get("time_budget_ms", 200))
        overrides_json = (
            json.dumps(cfg["sim_config_overrides"])
            if cfg.get("sim_config_overrides") is not None
            else None
        )

        candidates = self._generate_fallback_candidates(req)
        opponents = req["opponents"]
        base_stage_dmg = self.data.stage_base_damage(stage)
        data_dir_str = str(self.data_dir)

        # Evaluate candidates with strict CRN seed schedule `base_seed + opp_idx * 10_000`
        # Matrix: per_cand_opp[c_idx][o_idx] = dict of stats
        per_cand_opp: list[list[dict[str, float]]] = []
        total_combats = 0

        for c_idx, (_lbl, team_setup, _assigns) in enumerate(candidates):
            if c_idx >= 2 and ((time.perf_counter() - t0) * 1000.0) >= budget_ms * 0.90:
                break
            opp_rows: list[dict[str, float]] = []
            for o_idx, opp in enumerate(opponents):
                opp_seed = (base_seed + o_idx * 10_000) & 0x7FFF_FFFF_FFFF_FFFF
                matchup_dict = {
                    "schema_version": 1,
                    "name": f"search_c{c_idx}_o{o_idx}",
                    "patch": self.data.patch,
                    "seed": opp_seed,
                    "stage": stage,
                    "sim_config_overrides": cfg.get("sim_config_overrides"),
                    "blue": team_setup,
                    "red": opp["team"],
                }
                dist = tft_py.simulate_g5_distribution(
                    data_dir_str,
                    json.dumps(matchup_dict),
                    num_runs=seeds_per_opp,
                    base_seed=opp_seed,
                    config_overrides_json=overrides_json,
                )
                total_combats += int(dist["total_runs"])
                wr = float(dist["blue_win_rate"])
                dr = float(dist["draw_rate"])
                lr = float(dist["red_win_rate"])
                blue_surv_mean = float(dist["blue_survivors"]["mean"])
                red_surv_mean = float(dist["red_survivors"]["mean"])
                red_surv_p95 = float(dist["red_survivors"]["p95"])

                exp_deal = wr * (base_stage_dmg + 2.0 * max(1.0, blue_surv_mean))
                exp_loss = lr * (base_stage_dmg + 2.0 * max(1.0, red_surv_mean)) + dr * max(
                    2.0, float(base_stage_dmg)
                )
                exp_hp_delta = exp_deal - exp_loss
                worst_loss = (
                    (base_stage_dmg + 2.0 * max(1.0, red_surv_p95))
                    if lr > 0.0
                    else (max(2.0, float(base_stage_dmg)) if dr > 0.0 else 0.0)
                )
                lethal_rate = lr if worst_loss >= player_hp else 0.0
                ev_score = wr * 20.0 + exp_hp_delta

                opp_rows.append(
                    {
                        "seat_idx": float(opp["seat_idx"]),
                        "weight": float(opp["weight"]),
                        "win_rate": wr,
                        "draw_rate": dr,
                        "loss_rate": lr,
                        "expected_hp_delta": exp_hp_delta,
                        "expected_loss_hp": exp_loss,
                        "worst_case_loss_hp": worst_loss,
                        "lethal_rate": lethal_rate,
                        "score": ev_score,
                        "combats_run": float(dist["total_runs"]),
                    }
                )
            per_cand_opp.append(opp_rows)

        n_eval = len(per_cand_opp)
        # Oracle best score per opponent for Minimax Regret
        oracle_best = [
            max(per_cand_opp[c][o]["score"] for c in range(n_eval))
            for o in range(len(opponents))
        ]

        rankings: list[dict[str, Any]] = []
        cand_totals: list[tuple[float, int, float, float, float, float]] = []
        for c_idx in range(n_eval):
            lbl, _tm, assigns = candidates[c_idx]
            rows = per_cand_opp[c_idx]
            w_ev = sum(r["weight"] * r["score"] for r in rows)
            w_wr = sum(r["weight"] * r["win_rate"] for r in rows)
            w_hp = sum(r["weight"] * r["expected_hp_delta"] for r in rows)
            worst_loss = max(r["worst_case_loss_hp"] for r in rows)
            max_regret = max(oracle_best[o] - rows[o]["score"] for o in range(len(opponents)))
            lethal_pen = sum(r["weight"] * r["lethal_rate"] * 30.0 for r in rows)

            if active_risk_mode == "MinimaxRegret":
                total_score = -max_regret - lethal_pen + 0.15 * w_ev
            else:
                total_score = w_ev

            cand_totals.append((total_score, c_idx, w_ev, w_wr, w_hp, max_regret))
            rankings.append(
                {
                    "candidate_idx": c_idx,
                    "label": lbl,
                    "total_score": round(total_score, 5),
                    "expected_value_score": round(w_ev, 5),
                    "win_rate": round(w_wr, 5),
                    "expected_hp_delta": round(w_hp, 5),
                    "worst_case_loss_hp": round(worst_loss, 5),
                    "minimax_regret": round(max_regret, 5),
                    "swap_count": 0,
                    "equip_count": len(assigns),
                }
            )

        best_tuple = max(cand_totals, key=lambda x: (x[0], -x[1]))
        best_score, best_idx, _best_ev, best_wr, best_hp_delta, best_regret = best_tuple
        base_score = cand_totals[0][0]
        base_wr = cand_totals[0][3]

        _, best_team, best_assigns = candidates[best_idx]

        # Build initial & pre-equip target board maps for provably minimum-swap cycle decomposition
        initial_map: dict[int, UnitSig] = {}
        for u in req["blue_team"]["units"]:
            initial_map[_blue_tile_from_unit_dict(u)] = _unit_signature_from_dict(u)

        added_by_unit: dict[int, list[str]] = {}
        for _slot, iid, u_idx in best_assigns:
            added_by_unit.setdefault(u_idx, []).append(iid)

        target_pre_equip_map: dict[int, UnitSig] = {}
        for u_idx, u in enumerate(best_team["units"]):
            tile_id = _blue_tile_from_unit_dict(u)
            target_pre_equip_map[tile_id] = _unit_signature_from_dict(
                u, exclude_items=added_by_unit.get(u_idx)
            )

        move_instructions = plan_minimum_swaps_python(initial_map, target_pre_equip_map)
        equip_instructions = [
            {
                "item_slot": int(slot),
                "item_id": str(iid),
                "dst_tile_id": int(_blue_tile_from_unit_dict(best_team["units"][u_idx])),
            }
            for slot, iid, u_idx in best_assigns
        ]

        rankings.sort(key=lambda r: (-r["total_score"], r["candidate_idx"]))
        for r in rankings:
            if r["candidate_idx"] == best_idx:
                r["swap_count"] = len(move_instructions)

        best_rows = per_cand_opp[best_idx]
        per_opp_out = [
            {
                "seat_idx": int(r["seat_idx"]),
                "weight": float(r["weight"]),
                "win_rate": float(r["win_rate"]),
                "draw_rate": float(r["draw_rate"]),
                "loss_rate": float(r["loss_rate"]),
                "expected_hp_delta": float(r["expected_hp_delta"]),
                "expected_loss_hp": float(r["expected_loss_hp"]),
                "worst_case_loss_hp": float(r["worst_case_loss_hp"]),
                "lethal_rate": float(r["lethal_rate"]),
                "score": float(r["score"]),
                "oracle_best_score": float(oracle_best[o_idx]),
                "regret": float(oracle_best[o_idx] - r["score"]),
                "combats_run": int(r["combats_run"]),
            }
            for o_idx, r in enumerate(best_rows)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "best_candidate_idx": best_idx,
            "baseline_candidate_idx": 0,
            "best_team": best_team,
            "best_score": float(best_score),
            "baseline_score": float(base_score),
            "score_gain": float(best_score - base_score),
            "best_win_rate": float(best_wr),
            "baseline_win_rate": float(base_wr),
            "best_expected_hp_delta": float(best_hp_delta),
            "worst_case_loss_hp": float(max(r["worst_case_loss_hp"] for r in best_rows)),
            "minimax_regret": float(best_regret),
            "active_risk_mode": active_risk_mode,
            "candidates_generated": len(candidates),
            "candidates_evaluated": n_eval,
            "total_combats_run": total_combats,
            "elapsed_ms": float(elapsed_ms),
            "per_opponent_stats": per_opp_out,
            "candidate_rankings": rankings,
            "move_instructions": move_instructions,
            "equip_instructions": equip_instructions,
        }

    # -----------------------------------------------------------------------
    # Public Plan & Closed-Loop FSM Execution API
    # -----------------------------------------------------------------------

    def plan(
        self,
        obs: PlayerViewObservation,
        scouted_opponents: dict[int, OpponentScoutView] | None = None,
        candidate_opponents_mask: int | None = None,
        seed_offset: int = 0,
    ) -> PositioningPlanResult:
        """Compute optimal end-of-prep positioning & flexible item actions for `obs`."""
        if obs.phase != "prep":
            return PositioningPlanResult(used_backend="skipped", skipped_reason=f"phase={obs.phase}")
        if any(m.available for m in obs.modal_choices):
            return PositioningPlanResult(used_backend="skipped", skipped_reason="modal_open")
        if obs.stage < self.config.min_stage_to_search:
            return PositioningPlanResult(
                used_backend="skipped", skipped_reason=f"stage<{self.config.min_stage_to_search}"
            )

        req = self.build_search_request(
            obs,
            scouted_opponents=scouted_opponents,
            candidate_opponents_mask=candidate_opponents_mask,
            seed_offset=seed_offset,
        )
        if req is None:
            return PositioningPlanResult(
                used_backend="skipped",
                skipped_reason="empty_board_or_no_scouted_opponents",
            )

        t0 = time.perf_counter()
        if self._solver_fn is not None:
            raw_res = dict(self._solver_fn(req))
            backend_name = "injected"
        elif self.config.backend == "python_crn":
            raw_res = self._solve_python_crn(req)
            backend_name = "python_crn"
        elif self.config.backend == "rust":
            raw_res, backend_name = self._invoke_rust_solver(req)
        else:
            # backend == "auto"
            if self.has_rust_solver():
                raw_res, backend_name = self._invoke_rust_solver(req)
            elif self.config.allow_python_fallback:
                raw_res = self._solve_python_crn(req)
                backend_name = "python_crn"
            else:
                raw_res, backend_name = self._invoke_rust_solver(req)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        score_gain = float(raw_res.get("score_gain", 0.0))
        best_idx = int(raw_res.get("best_candidate_idx", 0))
        has_equips = bool(raw_res.get("equip_instructions"))

        if best_idx == 0 or (score_gain < self.config.min_score_gain and not has_equips):
            move_actions: list[MoveOrSwapUnitAction] = []
            equip_actions: list[ApplyItemOrConsumableAction] = []
        else:
            move_actions, equip_actions = self.translate_result_to_actions(
                raw_res,
                obs=obs,
                max_actions=self.config.max_actions_to_execute,
            )

        actions: list[PositioningGuiAction] = list(move_actions) + list(equip_actions)
        return PositioningPlanResult(
            used_backend=backend_name,
            skipped_reason=None,
            request=req,
            raw_result=raw_res,
            move_actions=move_actions,
            equip_actions=equip_actions,
            actions=actions,
            best_candidate_idx=best_idx,
            baseline_score=float(raw_res.get("baseline_score", 0.0)),
            best_score=float(raw_res.get("best_score", 0.0)),
            score_gain=score_gain,
            baseline_win_rate=float(raw_res.get("baseline_win_rate", 0.0)),
            best_win_rate=float(raw_res.get("best_win_rate", 0.0)),
            active_risk_mode=str(raw_res.get("active_risk_mode", "ExpectedValue")),
            candidates_evaluated=int(raw_res.get("candidates_evaluated", 0)),
            total_combats_run=int(raw_res.get("total_combats_run", 0)),
            elapsed_ms=float(raw_res.get("elapsed_ms", wall_ms)),
        )

    def execute_plan(
        self,
        fsm: ClosedLoopGuiFsm,
        obs: PlayerViewObservation,
        scouted_opponents: dict[int, OpponentScoutView] | None = None,
        candidate_opponents_mask: int | None = None,
        seed_offset: int = 0,
        budget_tracker: PrepBudgetTracker | None = None,
    ) -> PositioningExecutionReport:
        """Plan and execute end-of-prep swaps/equips strictly through `ClosedLoopGuiFsm`."""
        plan = self.plan(
            obs,
            scouted_opponents=scouted_opponents,
            candidate_opponents_mask=candidate_opponents_mask,
            seed_offset=seed_offset,
        )
        report = PositioningExecutionReport(plan=plan, final_observation=obs)
        if not plan.actions:
            return report

        cur_obs = obs
        # Execute move/swap actions first; abort remaining moves immediately if a swap fails
        # after retries so dependent cycle steps never run on a diverged board!
        moves_aborted = False
        for mv in plan.move_actions:
            if cur_obs.phase != "prep":
                report.stopped_early_reason = f"phase_changed:{cur_obs.phase}"
                break
            if budget_tracker is not None and budget_tracker.current_window() == "buffer":
                report.stopped_early_reason = "prep_positioning_budget_exhausted"
                break
            if cur_obs.get_board_unit(mv.src_idx) is None:
                report.stopped_early_reason = f"missing_src_unit:{mv.src_idx}"
                moves_aborted = True
                break
            exec_res = fsm.execute(mv, before_obs=cur_obs)
            report.executed_results.append(exec_res)
            report.actions_attempted += 1
            cur_obs = fsm.last_observation or fsm.refresh_observation()
            if exec_res.success:
                report.actions_verified += 1
            else:
                report.actions_failed += 1
                report.stopped_early_reason = f"move_failed:{mv.src_idx}->{mv.dst_idx}"
                moves_aborted = True
                break

        if not moves_aborted and report.stopped_early_reason is None:
            for eq in plan.equip_actions:
                if cur_obs.phase != "prep":
                    report.stopped_early_reason = f"phase_changed:{cur_obs.phase}"
                    break
                if budget_tracker is not None and budget_tracker.current_window() == "buffer":
                    report.stopped_early_reason = "prep_positioning_budget_exhausted"
                    break
                if cur_obs.get_item_slot(eq.item_slot) is None:
                    continue
                if cur_obs.get_board_unit(eq.dst_idx) is None:
                    continue
                exec_res = fsm.execute(eq, before_obs=cur_obs)
                report.executed_results.append(exec_res)
                report.actions_attempted += 1
                cur_obs = fsm.last_observation or fsm.refresh_observation()
                if exec_res.success:
                    report.actions_verified += 1
                else:
                    report.actions_failed += 1

        report.final_observation = cur_obs
        return report


__all__ = [
    "OnlineSearchPositioningAdapter",
    "PositioningExecutionReport",
    "PositioningGuiAction",
    "PositioningPlanResult",
    "RiskModeName",
    "SearchAdapterConfig",
    "SearchBackendMode",
    "SolverCallable",
    "UnitSig",
    "plan_minimum_swaps_python",
    "simulate_board_moves",
]
