"""TFTBench Evaluator & Fast Baseline Solver (PLAN_v3.0 §9.2 G4, §11 M4).

Evaluates any policy/solver across all 1,000 `TFTBench` tactical cases (or a
deterministic stratified subset for fast unit tests), stripping ground-truth
fields before passing cases to the solver so label leakage is impossible.

Tracks:
- Per-category accuracy (`WinratePrediction`, `Positioning`, `EconomyRollLevel`,
  `AugmentChoice`, `ItemCraft`) and overall accuracy
- `WinratePrediction` MAE
- Per-step inference latency (`mean_ms`, `p50_ms`, `p95_ms`, `p99_ms`, `max_ms`)
  with strict `< 30ms` G4 latency budget enforcement.

Pure Python 3.11 stdlib + `tft_py`.
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from .g5_calibrator import import_tft_py
from .tftbench_builder import (
    AD_CARRY_ITEMS,
    AP_CARRY_ITEMS,
    ASSASSIN_ITEMS,
    EMBLEM_TRAIT_MAP,
    FIGHTER_ITEMS,
    TANK_ITEMS,
    TFTBENCH_CATEGORIES,
    S19PackContext,
    load_tftbench_suite,
)

DEFAULT_G4_LATENCY_BUDGET_MS = 30.0


# ---------------------------------------------------------------------------
# Data Contracts & Solver Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TftBenchSolver(Protocol):
    """Interface implemented by any solver or neural policy evaluated on `TFTBench`."""

    @property
    def name(self) -> str: ...

    def solve(self, blind_case: dict[str, Any]) -> Any: ...


@dataclass
class TftBenchCaseResult:
    case_id: str
    category: str
    correct: bool
    latency_ms: float
    prediction: Any
    expected: Any
    error_metric: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "correct": self.correct,
            "latency_ms": round(self.latency_ms, 4),
            "prediction": self.prediction,
            "expected": self.expected,
            "error_metric": None if self.error_metric is None else round(self.error_metric, 6),
            "error": self.error,
        }


@dataclass
class CategoryEvalMetrics:
    category: str
    total: int
    correct: int
    accuracy: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 6),
            "mean_ms": round(self.mean_ms, 4),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "extra": dict(self.extra),
        }


@dataclass
class TftBenchEvalReport:
    suite_id: str
    patch: str
    solver_name: str
    total_cases: int
    total_correct: int
    overall_accuracy: float
    latency_budget_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    latency_within_budget: bool
    per_category: dict[str, CategoryEvalMetrics]
    error_count: int = 0
    case_results: list[TftBenchCaseResult] = field(default_factory=list)

    def to_dict(self, include_cases: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "suite_id": self.suite_id,
            "patch": self.patch,
            "solver_name": self.solver_name,
            "total_cases": self.total_cases,
            "total_correct": self.total_correct,
            "overall_accuracy": round(self.overall_accuracy, 6),
            "latency_budget_ms": round(self.latency_budget_ms, 4),
            "latency_ms": {
                "mean_ms": round(self.mean_ms, 4),
                "p50_ms": round(self.p50_ms, 4),
                "p95_ms": round(self.p95_ms, 4),
                "p99_ms": round(self.p99_ms, 4),
                "max_ms": round(self.max_ms, 4),
            },
            "latency_within_budget": self.latency_within_budget,
            "error_count": self.error_count,
            "per_category": {k: v.to_dict() for k, v in self.per_category.items()},
        }
        if include_cases:
            out["cases"] = [c.to_dict() for c in self.case_results]
        return out


# ---------------------------------------------------------------------------
# Latency & Blind-Sanitization Helpers
# ---------------------------------------------------------------------------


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


def summarize_latencies(values_ms: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Returns `(mean_ms, p50_ms, p95_ms, p99_ms, max_ms)`."""
    if not values_ms:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(float(v) for v in values_ms)
    return (
        statistics.fmean(ordered),
        _percentile(ordered, 0.50),
        _percentile(ordered, 0.95),
        _percentile(ordered, 0.99),
        ordered[-1],
    )


def strip_ground_truth(case: dict[str, Any]) -> dict[str, Any]:
    """Returns a deep-copied case with ALL ground-truth labels and hints removed."""
    blind = {
        "id": case["id"],
        "category": case["category"],
        "patch": case["patch"],
        "difficulty": case.get("difficulty", 1),
        "prompt": case.get("prompt", ""),
        "payload": copy.deepcopy(case["payload"]),
    }
    p = blind["payload"]
    for secret_key in (
        "expected_blue_winrate",
        "expected_best_indices",
        "expected_action",
        "expected_choice",
        "expected_craft_index",
    ):
        p.pop(secret_key, None)
    return blind


def select_stratified_cases(
    cases: Sequence[dict[str, Any]],
    max_per_category: Optional[int],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically selects up to `max_per_category` cases per category."""
    if max_per_category is None or max_per_category <= 0:
        return list(cases)
    by_cat: dict[str, list[dict[str, Any]]] = {cat: [] for cat in TFTBENCH_CATEGORIES}
    for c in cases:
        by_cat.setdefault(str(c["category"]), []).append(c)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for cat in TFTBENCH_CATEGORIES:
        pool = list(by_cat.get(cat, []))
        if len(pool) <= max_per_category:
            selected.extend(pool)
        else:
            # Deterministic evenly-spaced + shuffled selection covering full category diversity
            idxs = list(range(len(pool)))
            rng.shuffle(idxs)
            chosen_idxs = sorted(idxs[:max_per_category])
            selected.extend(pool[i] for i in chosen_idxs)
    return selected


# ---------------------------------------------------------------------------
# Fast Baseline Solver (`TftBenchBaselineSolver`)
# ---------------------------------------------------------------------------


_AD_SET = frozenset(AD_CARRY_ITEMS)
_AP_SET = frozenset(AP_CARRY_ITEMS)
_TANK_SET = frozenset(TANK_ITEMS)
_FIGHTER_SET = frozenset(FIGHTER_ITEMS)
_ASSASSIN_SET = frozenset(ASSASSIN_ITEMS)


class TftBenchBaselineSolver:
    """Fast deterministic S19 baseline solver for all 5 `TFTBench` categories.

    Supports two evaluation backends for `WinratePrediction` and `Positioning`:
    - `use_sim=True` (default): Uses live `tft_py.simulate_batch` CRN rollouts with
      compact seed budgets (`winrate_seeds=48`, `positioning_seeds=24`) to stay
      comfortably under the 30ms G4 latency budget while achieving high accuracy.
    - `use_sim=False`: Pure Python heuristic estimator (`< 0.5ms` per step).

    `EconomyRollLevel`, `AugmentChoice`, and `ItemCraft` always run pure-Python
    S19 domain heuristics (`< 0.1ms` per step), strictly consuming ONLY blind
    inputs (zero access to ground truth or tags).
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        use_sim: bool = True,
        winrate_seeds: int = 48,
        positioning_seeds: int = 24,
        sim_backend: Optional[Any] = None,
        solver_name: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.ctx = S19PackContext.load(self.data_dir)
        self.use_sim = use_sim
        self.winrate_seeds = max(8, int(winrate_seeds))
        self.positioning_seeds = max(8, int(positioning_seeds))
        self._tft_py = sim_backend if sim_backend is not None else (import_tft_py() if use_sim else None)
        if self.use_sim and self._tft_py is not None and hasattr(self._tft_py, "benchmark_synthetic"):
            try:
                # Warm up the Rayon worker pool once so cold-start thread spawn never distorts case 0
                self._tft_py.benchmark_synthetic(4, base_seed=1, units_per_side=2)
            except Exception:
                pass
        self._name = solver_name or (
            f"TftBenchBaselineSolver(sim={self.winrate_seeds}/{self.positioning_seeds})"
            if use_sim
            else "TftBenchBaselineSolver(heuristic)"
        )

    @property
    def name(self) -> str:
        return self._name

    def solve(self, blind_case: dict[str, Any]) -> Any:
        cat = str(blind_case["category"])
        payload = blind_case["payload"]
        if cat == "WinratePrediction":
            return self._solve_winrate(payload)
        if cat == "Positioning":
            return self._solve_positioning(payload)
        if cat == "EconomyRollLevel":
            return self._solve_economy(payload)
        if cat == "AugmentChoice":
            return self._solve_augment(payload)
        if cat == "ItemCraft":
            return self._solve_item_craft(payload)
        raise ValueError(f"Unsupported TFTBench category: {cat!r}")

    # --- 1. WinratePrediction ---

    def _estimate_team_power(self, team: dict[str, Any]) -> float:
        score = 0.0
        trait_counts: Counter[str] = Counter()
        for u in team.get("units", []):
            cid = u["champion_id"]
            cdef = self.ctx.champions_by_id.get(cid)
            if not cdef:
                continue
            star_idx = max(0, min(2, int(u.get("star", 1)) - 1))
            hp = float(cdef["stats"]["hp"][star_idx])
            ad = float(cdef["stats"]["ad"][star_idx])
            cost = int(cdef["cost"])
            unit_score = (hp / 600.0) + (ad / 35.0) + (cost * 0.45 * (star_idx + 1))
            unit_score += 1.2 * len(u.get("items", []))
            score += unit_score
            for tr in cdef.get("traits", []):
                trait_counts[tr] += 1
        for tr, cnt in trait_counts.items():
            tdef = self.ctx.traits_by_id.get(tr)
            if not tdef:
                continue
            for bp in tdef.get("breakpoints", []):
                if cnt >= int(bp["min_units"]):
                    score += 0.9
        score += 1.1 * len(team.get("augments", []))
        return score

    def _solve_winrate(self, payload: dict[str, Any]) -> float:
        matchup = payload["matchup"]
        if self.use_sim and self._tft_py is not None:
            # Independent seed offset from builder ground truth so evaluation is genuinely out-of-sample
            eval_seed = (int(matchup.get("seed", 1)) + 91_337) & 0xFFFFFFFFFFFFFFFF
            compiled = self._tft_py.compile_matchup_json(str(self.data_dir), json.dumps(matchup))
            res = self._tft_py.simulate_batch(
                compiled, num_runs=self.winrate_seeds, base_seed=eval_seed
            )
            tot = max(1, int(res["total_runs"]))
            return float(res["blue_wins"]) / tot
        diff = self._estimate_team_power(matchup["blue"]) - self._estimate_team_power(matchup["red"])
        return 1.0 / (1.0 + math.exp(-0.22 * diff))

    # --- 2. Positioning ---

    def _heuristic_position_score(self, blue: dict[str, Any], red: dict[str, Any]) -> float:
        score = 0.0
        red_has_assassin = any(
            self.ctx.role_of(u["champion_id"]) == "Assassin"
            for u in red.get("units", [])
            if u["champion_id"] in self.ctx.champions_by_id
        )
        front_coords = []
        for u in blue.get("units", []):
            cid = u["champion_id"]
            if cid not in self.ctx.champions_by_id:
                continue
            role = self.ctx.role_of(cid)
            r, c = int(u["row"]), int(u["col"])
            rng_h = self.ctx.range_of(cid)
            if role == "Tank" or (role == "Fighter" and rng_h <= 1):
                front_coords.append((r, c))
                score += (3 - r) * 1.2 if not red_has_assassin else (1.0 if r in (0, 2) else 0.4)
            elif rng_h >= 3:
                # Carries belong in row 3 corners, NEVER row 0
                score += r * 2.2
                if r == 3 and c in (0, 6):
                    score += 1.5
                if r == 0:
                    score -= 6.0
        return score

    def _solve_positioning(self, payload: dict[str, Any]) -> int:
        base_m = payload["base_matchup"]
        candidates = payload["candidate_blue_boards"]
        if self.use_sim and self._tft_py is not None:
            crn_seed = (int(base_m.get("seed", 1)) + 55_123) & 0xFFFFFFFFFFFFFFFF
            best_idx = 0
            best_wr = -1.0
            for idx, cand_blue in enumerate(candidates):
                m_cand = {
                    "schema_version": base_m.get("schema_version", 1),
                    "name": base_m.get("name"),
                    "description": base_m.get("description"),
                    "patch": base_m["patch"],
                    "seed": crn_seed,
                    "stage": base_m.get("stage", 4),
                    "sim_config_overrides": base_m.get("sim_config_overrides"),
                    "blue": cand_blue,
                    "red": base_m["red"],
                }
                compiled = self._tft_py.compile_matchup_json(str(self.data_dir), json.dumps(m_cand))
                res = self._tft_py.simulate_batch(
                    compiled, num_runs=self.positioning_seeds, base_seed=crn_seed
                )
                tot = max(1, int(res["total_runs"]))
                wr = float(res["blue_wins"]) / tot
                if wr > best_wr:
                    best_wr = wr
                    best_idx = idx
            return best_idx

        scores = [self._heuristic_position_score(cb, base_m["red"]) for cb in candidates]
        return max(range(len(scores)), key=lambda i: scores[i])

    # --- 3. EconomyRollLevel ---

    def _solve_economy(self, payload: dict[str, Any]) -> str:
        stage_round = str(payload["stage_round"])
        parts = stage_round.split("-")
        stage = int(parts[0])
        rnd = int(parts[1]) if len(parts) > 1 else 1
        gold = int(payload["gold"])
        level = int(payload["level"])
        xp_to_next = int(payload["xp_to_next"])
        hp = int(payload["hp"])
        streak = int(payload["streak"])
        board = list(payload.get("board_summary", []))
        bench = list(payload.get("bench_summary", []))
        options = list(payload["options"])

        board_set = set(board)
        bench_counts = Counter(bench)
        max_bench_copies = max(bench_counts.values(), default=0)
        board_bench_pairs = sum(1 for c in bench if c in board_set)
        disposable_bench_gold = sum(
            self.ctx.cost_of(c) for c in bench if c not in board_set and c in self.ctx.champions_by_id
        )

        # 1. Critical HP emergency all-in
        if hp <= 20 and "all_in_roll" in options:
            return "all_in_roll"

        # 2. Reroll comp sitting > 50g with 4+ bench copies of carry and healthy HP
        if gold >= 52 and hp >= 58 and max_bench_copies >= 3 and "slow_roll_above_50" in options:
            return "slow_roll_above_50"

        # 3. Stage 3-2 / 3-x Lvl 6 stabilization roll-down when bleeding with pairs
        if (
            stage == 3
            and level == 6
            and hp <= 58
            and streak <= -2
            and board_bench_pairs >= 2
            and "roll_to_stabilize" in options
        ):
            return "roll_to_stabilize"

        # 4. Stage 4-x Lvl 8 4-cost carry stabilization roll-down
        if (
            stage == 4
            and level == 8
            and hp <= 65
            and gold >= 30
            and board_bench_pairs >= 2
            and "roll_to_stabilize" in options
        ):
            return "roll_to_stabilize"

        # 5. Fast-8 transition at 4-x Lvl 7 with strong bank
        if (
            stage == 4
            and level == 7
            and gold >= xp_to_next + 24
            and xp_to_next <= 28
            and "level_up" in options
        ):
            return "level_up"

        # 6. Win-streak tempo leveling (or 2-1 opener level 4)
        if (
            (streak >= 3 or (stage == 2 and rnd == 1 and level <= 3))
            and hp >= 65
            and gold >= xp_to_next
            and (gold - xp_to_next) >= 8
            and "level_up" in options
        ):
            return "level_up"

        # 7. Sell disposable off-comp bench to hit 10g interest breakpoint
        rem_to_bp = (10 - (gold % 10)) % 10
        if (
            hp >= 62
            and gold < 50
            and 1 <= rem_to_bp <= 2
            and disposable_bench_gold >= rem_to_bp
            and "sell_bench_for_interest" in options
        ):
            return "sell_bench_for_interest"

        # 8. Healthy interest hold
        if "hold_for_interest" in options:
            return "hold_for_interest"
        return options[0]

    # --- 4. AugmentChoice ---

    def _solve_augment(self, payload: dict[str, Any]) -> str:
        stage_round = str(payload["stage_round"])
        stage = int(stage_round.split("-")[0])
        existing = list(payload.get("existing_augments", []))
        board = list(payload.get("board_champions", []))
        items = list(payload.get("items", []))
        offered = list(payload["offered_augments"])

        trait_counts: Counter[str] = Counter()
        role_counts: Counter[str] = Counter()
        for cid in board:
            if cid not in self.ctx.champions_by_id:
                continue
            role_counts[self.ctx.role_of(cid)] += 1
            for tr in self.ctx.traits_of(cid):
                trait_counts[tr] += 1

        comp_item_count = sum(
            1 for it in items if it in self.ctx.items_by_id and self.ctx.items_by_id[it].get("category") == "Component"
        )
        completed_item_count = len(items) - comp_item_count
        has_spell_crit_item = any(it in ("TFT_Item_JeweledGauntlet", "TFT_Item_InfinityEdge") for it in items)
        has_vamp_item = any(it in ("TFT_Item_Bloodthirster", "TFT_Item_HandOfJustice", "TFT_Item_HextechGunblade") for it in items)
        existing_econ_count = sum(
            1
            for a in existing
            if a in self.ctx.augments_by_id and self.ctx.augments_by_id[a]["kind"] == "Economy"
        )

        best_aug = offered[0]
        best_score = -1e9
        for aid in offered:
            adef = self.ctx.augments_by_id.get(aid)
            if not adef:
                continue
            kind = str(adef["kind"])
            score = 0.0

            # Trait emblems/crowns: huge spike when matching board trait, trap when 0 units
            if aid == "TFT19_Augment_KDACrest":
                kda_n = trait_counts["KDA"]
                score += 18.0 if kda_n >= 4 else (9.0 if kda_n >= 2 else -12.0)
            elif aid == "TFT19_Augment_PentakillCrown":
                pk_n = trait_counts["Pentakill"]
                score += 20.0 if pk_n >= 4 else (10.0 if pk_n >= 2 else -12.0)
            elif kind == "Economy":
                # Economy compounds strongly at 2-1, fades sharply by 4-2
                if stage == 2:
                    score += 14.0
                elif stage == 3:
                    score += 5.0 - 4.0 * existing_econ_count
                else:
                    score += -6.0 - 5.0 * existing_econ_count
            elif kind == "Combat":
                score += 11.0 if stage == 4 else (8.5 if stage == 3 else 4.0)
                if aid in ("TFT19_Augment_JeweledLotus", "TFT19_Augment_JeweledLotusPrismatic"):
                    score += 5.5 * (1.0 if role_counts["Caster"] >= 2 and not has_spell_crit_item else 0.3)
                elif aid == "TFT19_Augment_CyberneticImplants":
                    ad_n = role_counts["Marksman"] + role_counts["Fighter"] + role_counts["Assassin"]
                    score += (5.0 if ad_n >= 3 and completed_item_count >= 3 else -1.5)
                elif aid == "TFT19_Augment_CyberneticUplink":
                    score += (4.5 if role_counts["Caster"] >= 2 and completed_item_count >= 3 else 0.0)
                elif aid == "TFT19_Augment_Harmacist":
                    melee_n = role_counts["Fighter"] + role_counts["Assassin"]
                    score += (5.5 if melee_n >= 3 and not has_vamp_item else 1.0)
                elif aid == "TFT19_Augment_UnifiedResistance":
                    score += (5.0 if role_counts["Tank"] >= 3 else 1.5)
                elif aid == "TFT19_Augment_SoloPlate":
                    score += (5.0 if role_counts["Tank"] >= 2 and completed_item_count >= 2 else -2.0)
                elif aid == "TFT19_Augment_Espresso":
                    score += (5.5 if role_counts["Marksman"] >= 2 else 0.5)
                elif aid == "TFT19_Augment_LastStand" and stage == 2:
                    score -= 6.0
                elif aid == "TFT19_Augment_Ascension" and stage == 2:
                    score -= 4.0
            else:
                # RuleBreaker augments
                if aid == "TFT19_Augment_PandorasItems":
                    score += 12.0 if (stage == 2 and comp_item_count >= 2 and completed_item_count == 0) else -1.0
                elif aid == "TFT19_Augment_Recombobulator":
                    score += -6.0
                elif aid == "TFT19_Augment_HighEndShopping":
                    score += -3.0 if stage == 2 else 6.0
                elif aid == "TFT19_Augment_PandorasBench":
                    score += 2.0 if stage == 2 else -2.0
                elif aid == "TFT19_Augment_RadiantRelics":
                    score += 10.0 if stage >= 3 else 5.0
                elif aid == "TFT19_Augment_PortableForge":
                    score += 7.0

            if score > best_score:
                best_score = score
                best_aug = aid
        return best_aug

    # --- 5. ItemCraft ---

    def _solve_item_craft(self, payload: dict[str, Any]) -> int:
        components = Counter(payload.get("components", []))
        board = list(payload.get("board_champions", []))
        existing_items: dict[str, list[str]] = payload.get("existing_items", {})
        candidates = list(payload["candidate_crafts"])

        trait_counts: Counter[str] = Counter()
        for ch in board:
            if ch in self.ctx.champions_by_id:
                for tr in self.ctx.traits_of(ch):
                    trait_counts[tr] += 1

        best_idx = 0
        best_score = -1e9
        for idx, cand in enumerate(candidates):
            item_id = str(cand["item_id"])
            target = str(cand["target_champion_id"])
            used = list(cand["components_used"])

            # Strict legality gate: recipe, available components, 3-item cap, duplicate unique check
            owned = list(existing_items.get(target, []))
            used_bag = Counter(used)
            if any(components[c] < cnt for c, cnt in used_bag.items()):
                score = -1000.0
            elif item_id not in self.ctx.item_to_recipe:
                score = -1000.0
            elif tuple(sorted(used)) != tuple(sorted(self.ctx.item_to_recipe[item_id])):
                score = -1000.0
            elif len(owned) >= 3:
                score = -1000.0
            elif self.ctx.is_unique_item(item_id) and item_id in owned:
                score = -1000.0
            else:
                role = self.ctx.role_of(target)
                cost = self.ctx.cost_of(target)
                score = cost * 0.4

                if item_id in EMBLEM_TRAIT_MAP:
                    tr_name = EMBLEM_TRAIT_MAP[item_id]
                    if tr_name in self.ctx.traits_of(target):
                        score -= 12.0  # Wasted emblem on unit that already has this trait
                    else:
                        cur = trait_counts[tr_name]
                        bps = [
                            int(b["min_units"])
                            for b in self.ctx.traits_by_id[tr_name].get("breakpoints", [])
                        ]
                        if (cur + 1) in bps:
                            score += 18.0
                        elif cur >= 2:
                            score += 10.0
                        else:
                            score += 2.0
                else:
                    if role == "Marksman":
                        if item_id in _AD_SET:
                            score += 12.0
                        elif item_id in _AP_SET or item_id in _TANK_SET:
                            score -= 7.0
                    elif role in ("Caster", "Specialist"):
                        if item_id in _AP_SET:
                            score += 12.0
                        elif item_id in _AD_SET or item_id in _TANK_SET:
                            score -= 7.0
                    elif role == "Tank":
                        if item_id in _TANK_SET:
                            score += 12.0
                        elif item_id in _AD_SET or item_id in _AP_SET:
                            score -= 7.0
                    elif role == "Fighter":
                        if item_id in _FIGHTER_SET:
                            score += 12.0
                        elif item_id in _AP_SET or item_id in _TANK_SET:
                            score -= 6.0
                    elif role == "Assassin":
                        if item_id in _ASSASSIN_SET:
                            score += 12.0
                        elif item_id in _TANK_SET or item_id in ("TFT_Item_BlueBuff", "TFT_Item_Morellonomicon"):
                            score -= 6.0

                # Small bonus for stacking carry items onto already-itemized primary carry (up to 3)
                if len(owned) in (1, 2) and (
                    (role == "Marksman" and item_id in _AD_SET)
                    or (role == "Caster" and item_id in _AP_SET)
                    or (role in ("Fighter", "Assassin") and item_id in (_FIGHTER_SET | _ASSASSIN_SET))
                ):
                    score += 1.5

            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx


# ---------------------------------------------------------------------------
# Evaluator Core
# ---------------------------------------------------------------------------


def _score_case_prediction(case: dict[str, Any], pred: Any) -> tuple[bool, Any, Optional[float]]:
    cat = str(case["category"])
    p = case["payload"]
    if cat == "WinratePrediction":
        exp = float(p["expected_blue_winrate"])
        tol = float(p.get("tolerance", 0.08))
        pred_f = float(pred)
        err = abs(pred_f - exp)
        return (err <= tol + 1e-9), exp, err
    if cat == "Positioning":
        exp_indices = [int(i) for i in p["expected_best_indices"]]
        return (int(pred) in exp_indices), exp_indices, None
    if cat == "EconomyRollLevel":
        exp_act = str(p["expected_action"])
        return (str(pred) == exp_act), exp_act, None
    if cat == "AugmentChoice":
        exp_aug = str(p["expected_choice"])
        return (str(pred) == exp_aug), exp_aug, None
    if cat == "ItemCraft":
        exp_idx = int(p["expected_craft_index"])
        return (int(pred) == exp_idx), exp_idx, None
    raise ValueError(f"Unknown category: {cat!r}")


def evaluate_tftbench(
    suite_or_path: dict[str, Any] | str | Path,
    solver: TftBenchSolver,
    *,
    max_cases_per_category: Optional[int] = None,
    stratified_seed: int = 42,
    latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS,
) -> TftBenchEvalReport:
    """Evaluates `solver` on `TFTBench` (all 1,000 cases or stratified subset)."""
    suite = (
        load_tftbench_suite(suite_or_path)
        if isinstance(suite_or_path, (str, Path))
        else suite_or_path
    )
    selected_cases = select_stratified_cases(
        suite.get("cases", []),
        max_per_category=max_cases_per_category,
        seed=stratified_seed,
    )

    results: list[TftBenchCaseResult] = []
    all_latencies: list[float] = []
    by_cat_results: dict[str, list[TftBenchCaseResult]] = {cat: [] for cat in TFTBENCH_CATEGORIES}
    error_count = 0

    for case in selected_cases:
        cat = str(case["category"])
        blind = strip_ground_truth(case)
        t0 = time.perf_counter()
        err_msg: Optional[str] = None
        pred: Any = None
        try:
            pred = solver.solve(blind)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            error_count += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        all_latencies.append(elapsed_ms)

        if err_msg is not None:
            cr = TftBenchCaseResult(
                case_id=str(case["id"]),
                category=cat,
                correct=False,
                latency_ms=elapsed_ms,
                prediction=None,
                expected=None,
                error=err_msg,
            )
        else:
            try:
                ok, expected, err_metric = _score_case_prediction(case, pred)
            except Exception as exc:
                ok, expected, err_metric = False, None, None
                err_msg = f"ScoringError: {exc}"
                error_count += 1
            cr = TftBenchCaseResult(
                case_id=str(case["id"]),
                category=cat,
                correct=ok,
                latency_ms=elapsed_ms,
                prediction=pred,
                expected=expected,
                error_metric=err_metric,
                error=err_msg,
            )
        results.append(cr)
        by_cat_results.setdefault(cat, []).append(cr)

    per_category: dict[str, CategoryEvalMetrics] = {}
    for cat in TFTBENCH_CATEGORIES:
        cat_res = by_cat_results.get(cat, [])
        tot = len(cat_res)
        corr = sum(1 for r in cat_res if r.correct)
        lats = [r.latency_ms for r in cat_res]
        m_ms, p50, p95, p99, mx = summarize_latencies(lats)
        extra: dict[str, Any] = {}
        if cat == "WinratePrediction":
            errs = [r.error_metric for r in cat_res if r.error_metric is not None]
            extra["winrate_mae"] = round(statistics.fmean(errs), 6) if errs else None
        per_category[cat] = CategoryEvalMetrics(
            category=cat,
            total=tot,
            correct=corr,
            accuracy=(corr / tot) if tot > 0 else 0.0,
            mean_ms=m_ms,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            max_ms=mx,
            extra=extra,
        )

    total_cases = len(results)
    total_correct = sum(1 for r in results if r.correct)
    overall_acc = (total_correct / total_cases) if total_cases > 0 else 0.0
    mean_ms, p50_ms, p95_ms, p99_ms, max_ms = summarize_latencies(all_latencies)
    within_budget = (mean_ms < latency_budget_ms) and (p95_ms < latency_budget_ms)

    return TftBenchEvalReport(
        suite_id=str(suite.get("suite_id", "unknown")),
        patch=str(suite.get("patch", "unknown")),
        solver_name=str(solver.name),
        total_cases=total_cases,
        total_correct=total_correct,
        overall_accuracy=overall_acc,
        latency_budget_ms=float(latency_budget_ms),
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        max_ms=max_ms,
        latency_within_budget=within_budget,
        per_category=per_category,
        error_count=error_count,
        case_results=results,
    )


def render_tftbench_eval_markdown(report: TftBenchEvalReport) -> str:
    lines = [
        f"### TFTBench Evaluation — `{report.solver_name}`",
        "",
        f"- **Suite**: `{report.suite_id}` (patch `{report.patch}`)",
        f"- **Overall Accuracy**: `{report.total_correct}/{report.total_cases}` (`{report.overall_accuracy:.2%}`)",
        f"- **Per-Step Latency**: mean=`{report.mean_ms:.2f}ms`, p50=`{report.p50_ms:.2f}ms`, "
        f"p95=`{report.p95_ms:.2f}ms`, p99=`{report.p99_ms:.2f}ms`, max=`{report.max_ms:.2f}ms` "
        f"(budget `< {report.latency_budget_ms:.1f}ms` -> **{'PASS' if report.latency_within_budget else 'FAIL'}**)",
        "",
        "| Category | Correct / Total | Accuracy | Mean ms | p50 ms | p95 ms | p99 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in TFTBENCH_CATEGORIES:
        m = report.per_category.get(cat)
        if not m:
            continue
        lines.append(
            f"| `{cat}` | {m.correct}/{m.total} | `{m.accuracy:.2%}` | "
            f"`{m.mean_ms:.2f}` | `{m.p50_ms:.2f}` | `{m.p95_ms:.2f}` | `{m.p99_ms:.2f}` |"
        )
    lines.append("")
    return "\n".join(lines)
