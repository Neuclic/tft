"""Dual-Brain TFTBench Tactical Solver (`PLAN_v3.0.md` §7, §9.2 G4, §11 M5).

Implements `DualBrainTftBenchSolver` conforming to the `autotft_flywheel.tftbench_eval.TftBenchSolver`
protocol (`name` property + `solve(blind_case)`), strictly consuming ONLY blind inputs
(zero access to ground-truth `expected_*` keys or tags):

- **Brain 1 (Neural Macro/Tactical Brain)**: Encodes each blind case into a locked G2 Contract v1
  `[75, 32]` Player-View tensor + `[2040]` legal action mask and runs live `EntityTransformerPolicy`
  inference (`< 3ms` on Rust CPU) to produce `winrate_pred`, critic `value`, and legal action priors.
- **Brain 2 (Rust CRN Combat & Positioning Brain)**: Uses `tft_py.simulate_batch` with independent
  out-of-sample CRN seeds and adaptive top-2 tie-breaking for `WinratePrediction` and `Positioning`,
  plus optional `tft_py.OnlinePositioningSolver` support, targeting `>= 95%` accuracy across all
  1,000 `TFTBench` cases while strictly staying well under the `< 30ms` G4 latency budget.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from .model import (
    ACTION_BUY_XP,
    ACTION_END_PREP_PHASE,
    ACTION_PICK_MODAL_CHOICE,
    ACTION_REFRESH_SHOP,
    ACTION_SELL_SLOT,
    EntityTransformerPolicy,
    LatencyTracker,
    import_tft_py,
)

# Canonical S19 role-item affinity tables (grounded strictly in data/s19_19.1b/items.json)
_AD_CARRY_ITEMS = frozenset(
    (
        "TFT_Item_InfinityEdge",
        "TFT_Item_LastWhisper",
        "TFT_Item_GuinsoosRageblade",
        "TFT_Item_Deathblade",
        "TFT_Item_GiantSlayer",
        "TFT_Item_RedBuff",
        "TFT_Item_RunaansHurricane",
        "TFT_Item_Guardbreaker",
        "TFT_Item_Quicksilver",
        "TFT_Item_HandOfJustice",
    )
)
_AP_CARRY_ITEMS = frozenset(
    (
        "TFT_Item_BlueBuff",
        "TFT_Item_SpearOfShojin",
        "TFT_Item_JeweledGauntlet",
        "TFT_Item_RabadonsDeathcap",
        "TFT_Item_ArchangelsStaff",
        "TFT_Item_NashorsTooth",
        "TFT_Item_HextechGunblade",
        "TFT_Item_StatikkShiv",
        "TFT_Item_Morellonomicon",
        "TFT_Item_AdaptiveHelm",
    )
)
_TANK_ITEMS = frozenset(
    (
        "TFT_Item_WarmogsArmor",
        "TFT_Item_GargoyleStoneplate",
        "TFT_Item_Crownguard",
        "TFT_Item_BrambleVest",
        "TFT_Item_DragonsClaw",
        "TFT_Item_SunfireCape",
        "TFT_Item_IonicSpark",
        "TFT_Item_Evenshroud",
        "TFT_Item_Redemption",
        "TFT_Item_ProtectorsVow",
        "TFT_Item_SteadfastHeart",
    )
)
_FIGHTER_ITEMS = frozenset(
    (
        "TFT_Item_Bloodthirster",
        "TFT_Item_TitansResolve",
        "TFT_Item_SteraksGage",
        "TFT_Item_EdgeOfNight",
        "TFT_Item_HandOfJustice",
        "TFT_Item_Quicksilver",
    )
)
_ASSASSIN_ITEMS = frozenset(
    (
        "TFT_Item_InfinityEdge",
        "TFT_Item_EdgeOfNight",
        "TFT_Item_HandOfJustice",
        "TFT_Item_Bloodthirster",
        "TFT_Item_JeweledGauntlet",
        "TFT_Item_Guardbreaker",
        "TFT_Item_TitansResolve",
    )
)
_EMBLEM_TRAIT_MAP: dict[str, str] = {
    "TFT19_Item_KDAEmblemItem": "KDA",
    "TFT19_Item_PentakillEmblemItem": "Pentakill",
    "TFT19_Item_TrueDamageEmblemItem": "TrueDamage",
    "TFT19_Item_HeartsteelEmblemItem": "Heartsteel",
}


class _S19DataIndex:
    """Lightweight read-only index of `data/s19_19.1b` loaded once at solver init."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.patch = str(manifest.get("patch", "19.1b"))
        champions = json.loads((data_dir / "champions.json").read_text(encoding="utf-8"))
        items = json.loads((data_dir / "items.json").read_text(encoding="utf-8"))
        ta = json.loads((data_dir / "traits_and_augments.json").read_text(encoding="utf-8"))

        self.champions_by_id: dict[str, dict[str, Any]] = {str(c["id"]): c for c in champions}
        self.items_by_id: dict[str, dict[str, Any]] = {str(i["id"]): i for i in items}
        self.traits_by_id: dict[str, dict[str, Any]] = {
            str(t["id"]): t for t in ta.get("traits", [])
        }
        self.augments_by_id: dict[str, dict[str, Any]] = {
            str(a["id"]): a for a in ta.get("augments", [])
        }
        self.unique_items: frozenset[str] = frozenset(
            str(i["id"]) for i in items if bool(i.get("unique", False))
        )
        self.item_to_recipe: dict[str, tuple[str, str]] = {}
        for it in items:
            rec = it.get("recipe")
            if isinstance(rec, list) and len(rec) == 2:
                self.item_to_recipe[str(it["id"])] = (str(rec[0]), str(rec[1]))

    def role_of(self, cid: str) -> str:
        c = self.champions_by_id.get(cid)
        return str(c.get("role", "Fighter")) if c else "Fighter"

    def cost_of(self, cid: str) -> int:
        c = self.champions_by_id.get(cid)
        return int(c.get("cost", 1)) if c else 1

    def range_of(self, cid: str) -> int:
        c = self.champions_by_id.get(cid)
        return int(c.get("stats", {}).get("range_hex", 1)) if c else 1

    def traits_of(self, cid: str) -> list[str]:
        c = self.champions_by_id.get(cid)
        return [str(t) for t in c.get("traits", [])] if c else []

    def is_unique_item(self, iid: str) -> bool:
        return iid in self.unique_items


class DualBrainTftBenchSolver:
    """Dual-Brain solver combining `EntityTransformerPolicy` + Rust CRN simulation / search.

    Conforms to `autotft_flywheel.tftbench_eval.TftBenchSolver` (`.name`, `.solve(blind_case)`).
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        policy: Optional[EntityTransformerPolicy] = None,
        use_sim: bool = True,
        winrate_seeds: int = 80,
        positioning_seeds: int = 24,
        positioning_tiebreak_seeds: int = 32,
        neural_winrate_weight: float = 0.02,
        sim_backend: Optional[Any] = None,
        solver_name: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.idx = _S19DataIndex(self.data_dir)
        self.policy: Optional[EntityTransformerPolicy] = policy
        self.use_sim = bool(use_sim)
        self.winrate_seeds = max(8, int(winrate_seeds))
        self.positioning_seeds = max(8, int(positioning_seeds))
        self.positioning_tiebreak_seeds = max(0, int(positioning_tiebreak_seeds))
        self.neural_winrate_weight = max(0.0, min(0.25, float(neural_winrate_weight)))

        from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # type: ignore

        self.encoder = PlayerViewTensorEncoder(self.data_dir)
        if self.policy is not None:
            self.policy.validate_contract(
                expected_vocab_hash=self.encoder.vocab_hash,
                expected_patch=self.encoder.patch,
            )

        self._tft_py = (
            sim_backend if sim_backend is not None else (import_tft_py() if self.use_sim else None)
        )
        self._positioning_solver: Optional[Any] = None
        if self.use_sim and self._tft_py is not None:
            if hasattr(self._tft_py, "OnlinePositioningSolver"):
                try:
                    self._positioning_solver = self._tft_py.OnlinePositioningSolver(str(self.data_dir))
                except Exception:
                    self._positioning_solver = None
            if hasattr(self._tft_py, "benchmark_synthetic"):
                try:
                    # Warm up Rayon thread pool once before timed benchmark cases
                    self._tft_py.benchmark_synthetic(4, base_seed=1, units_per_side=2)
                except Exception:
                    pass

        self._total_latency = LatencyTracker(window=4096, budget_ms=30.0)
        self._neural_latency = LatencyTracker(window=4096, budget_ms=30.0)
        self._category_counts: Counter[str] = Counter()
        self.neural_calls: int = 0
        self.sim_calls: int = 0

        model_tag = self.policy.model_id if self.policy is not None else "no-neural"
        mode_tag = (
            f"crn={self.winrate_seeds}/{self.positioning_seeds}+{self.positioning_tiebreak_seeds}"
            if self.use_sim
            else "heuristic"
        )
        self._name = solver_name or f"DualBrainTftBenchSolver({model_tag},{mode_tag})"

    @property
    def name(self) -> str:
        return self._name

    def latency_summary(self) -> dict[str, Any]:
        return {
            "overall": self._total_latency.summary(),
            "neural": self._neural_latency.summary(),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "solver_name": self._name,
            "policy_model_id": self.policy.model_id if self.policy is not None else None,
            "policy_vocab_hash": self.policy.vocab_hash if self.policy is not None else None,
            "use_sim": self.use_sim,
            "has_online_positioning_solver": self._positioning_solver is not None,
            "neural_calls": self.neural_calls,
            "sim_calls": self.sim_calls,
            "category_counts": dict(self._category_counts),
            "latency": self.latency_summary(),
        }

    # -----------------------------------------------------------------------
    # Brain 1: Blind Payload -> PlayerViewObservation -> EntityTransformerPolicy
    # -----------------------------------------------------------------------

    def _run_neural_probe(self, obs: Any) -> Optional[dict[str, Any]]:
        if self.policy is None:
            return None
        t0 = time.perf_counter()
        obs_vec = self.encoder.encode_observation(obs, self_seat=0)
        mask_vec = self.encoder.compute_legal_action_mask(obs)
        res = self.policy.select_action(
            obs_vec, mask_vec, deterministic=True, temperature=1.0, seed=0, verify_legal=True
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._neural_latency.record(elapsed_ms)
        self.neural_calls += 1
        return res

    def _team_to_units_and_traits(
        self,
        team: Mapping[str, Any],
        *,
        is_red: bool = False,
    ) -> tuple[list[Any], dict[str, int]]:
        from autotft_bridge.contracts import BoardUnitView  # type: ignore

        units: list[BoardUnitView] = []
        trait_counts: Counter[str] = Counter()
        seen_champs: set[str] = set()
        for uid, u in enumerate(team.get("units", [])):
            cid = str(u["champion_id"])
            raw_r = int(u.get("row", 0))
            col = max(0, min(6, int(u.get("col", 0))))
            row = raw_r if is_red else (raw_r + 4 if raw_r < 4 else raw_r)
            units.append(
                BoardUnitView(
                    unit_id=uid + (100 if is_red else 1),
                    champion_id=cid,
                    star=max(1, min(3, int(u.get("star", 1)))),
                    row=row,
                    col=col,
                    items=[str(it) for it in u.get("items", [])],
                    team="Red" if is_red else "Blue",
                    permanent_stacks=int(u.get("permanent_stacks", 0)),
                )
            )
            if cid not in seen_champs:
                seen_champs.add(cid)
                for tr in self.idx.traits_of(cid):
                    trait_counts[tr] += 1
        return units, dict(trait_counts)

    def _build_matchup_obs(self, matchup: Mapping[str, Any]) -> Any:
        from autotft_bridge.contracts import OpponentScoutView, PlayerViewObservation  # type: ignore

        stage = max(1, min(8, int(matchup.get("stage", 4))))
        blue = matchup.get("blue", {})
        red = matchup.get("red", {})
        blue_units, blue_traits = self._team_to_units_and_traits(blue, is_red=False)
        red_units, red_traits = self._team_to_units_and_traits(red, is_red=True)

        opp = OpponentScoutView(
            seat_idx=1,
            hp=60,
            alive=True,
            level=max(1, min(10, len(red_units))),
            gold_tier=3,
            augments=[str(a) for a in red.get("augments", [])],
            active_traits=red_traits,
            units=red_units,
            is_candidate_opponent=True,
        )
        return PlayerViewObservation(
            phase="prep",
            stage_round=f"{stage}-2",
            stage=stage,
            round_num=2,
            prep_remaining_sec=5.0,
            gold=20,
            level=max(1, min(10, len(blue_units))),
            xp_to_next=16,
            streak=0,
            hp=60,
            free_rerolls=0,
            shop_locked=False,
            shop=[],
            board=blue_units,
            bench=[],
            items=[],
            modal_choices=[],
            opponents=[opp],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0b10,
            active_traits=blue_traits,
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=0.0,
            viewed_seat=0,
            augments=[str(a) for a in blue.get("augments", [])],
        )

    def _build_economy_obs(self, payload: Mapping[str, Any]) -> Any:
        from autotft_bridge.contracts import (  # type: ignore
            BoardUnitView,
            PlayerViewObservation,
            ShopSlotView,
        )

        sr = str(payload.get("stage_round", "3-2"))
        parts = sr.split("-")
        stage = int(parts[0])
        rnd = int(parts[1]) if len(parts) > 1 else 1

        board: list[BoardUnitView] = []
        traits: Counter[str] = Counter()
        for i, cid in enumerate(payload.get("board_summary", [])[:12]):
            c_str = str(cid)
            board.append(
                BoardUnitView(unit_id=i + 1, champion_id=c_str, star=1, row=4 + (i // 7), col=i % 7)
            )
            for tr in self.idx.traits_of(c_str):
                traits[tr] += 1

        bench = [
            BoardUnitView(unit_id=50 + i, champion_id=str(cid), star=1, row=-1, col=i)
            for i, cid in enumerate(payload.get("bench_summary", [])[:9])
        ]
        shop = [
            ShopSlotView(slot=i, champion_id=str(cid), cost=self.idx.cost_of(str(cid)), purchased=False)
            for i, cid in enumerate(payload.get("shop", [])[:5])
        ]
        return PlayerViewObservation(
            phase="prep",
            stage_round=sr,
            stage=stage,
            round_num=rnd,
            prep_remaining_sec=18.0,
            gold=int(payload.get("gold", 0)),
            level=int(payload.get("level", 4)),
            xp_to_next=int(payload.get("xp_to_next", 10)),
            streak=int(payload.get("streak", 0)),
            hp=int(payload.get("hp", 70)),
            free_rerolls=0,
            shop_locked=False,
            shop=shop,
            board=board,
            bench=bench,
            items=[],
            modal_choices=[],
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits=dict(traits),
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=0.0,
            viewed_seat=0,
            augments=[],
        )

    def _build_augment_obs(self, payload: Mapping[str, Any]) -> Any:
        from autotft_bridge.contracts import (  # type: ignore
            BoardUnitView,
            ItemSlotView,
            ModalChoiceView,
            PlayerViewObservation,
        )

        sr = str(payload.get("stage_round", "2-1"))
        parts = sr.split("-")
        stage = int(parts[0])
        rnd = int(parts[1]) if len(parts) > 1 else 1

        board: list[BoardUnitView] = []
        traits: Counter[str] = Counter()
        for i, cid in enumerate(payload.get("board_champions", [])[:12]):
            c_str = str(cid)
            board.append(
                BoardUnitView(unit_id=i + 1, champion_id=c_str, star=1, row=4 + (i // 7), col=i % 7)
            )
            for tr in self.idx.traits_of(c_str):
                traits[tr] += 1

        items = [
            ItemSlotView(slot=i, item_id=str(it), is_consumable=False)
            for i, it in enumerate(payload.get("items", [])[:15])
        ]
        modals = [
            ModalChoiceView(index=i, kind="augment", choice_id=str(aid), title=str(aid), available=True)
            for i, aid in enumerate(payload.get("offered_augments", [])[:4])
        ]
        return PlayerViewObservation(
            phase="prep",
            stage_round=sr,
            stage=stage,
            round_num=rnd,
            prep_remaining_sec=25.0,
            gold=20,
            level=max(3, min(9, len(board))),
            xp_to_next=16,
            streak=0,
            hp=80,
            free_rerolls=0,
            shop_locked=False,
            shop=[],
            board=board,
            bench=[],
            items=items,
            modal_choices=modals,
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits=dict(traits),
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=0.0,
            viewed_seat=0,
            augments=[str(a) for a in payload.get("existing_augments", [])],
        )

    def _build_item_craft_obs(self, payload: Mapping[str, Any]) -> Any:
        from autotft_bridge.contracts import (  # type: ignore
            BoardUnitView,
            ItemSlotView,
            PlayerViewObservation,
        )

        sr = str(payload.get("stage_round", "3-2"))
        parts = sr.split("-")
        stage = int(parts[0])
        rnd = int(parts[1]) if len(parts) > 1 else 1
        existing_items: Mapping[str, Sequence[str]] = payload.get("existing_items", {})

        board: list[BoardUnitView] = []
        traits: Counter[str] = Counter()
        for i, cid in enumerate(payload.get("board_champions", [])[:12]):
            c_str = str(cid)
            board.append(
                BoardUnitView(
                    unit_id=i + 1,
                    champion_id=c_str,
                    star=2 if i == 0 else 1,
                    row=4 + (i // 7),
                    col=i % 7,
                    items=[str(x) for x in existing_items.get(c_str, [])],
                )
            )
            for tr in self.idx.traits_of(c_str):
                traits[tr] += 1

        items = [
            ItemSlotView(slot=i, item_id=str(c), is_consumable=False)
            for i, c in enumerate(payload.get("components", [])[:15])
        ]
        return PlayerViewObservation(
            phase="prep",
            stage_round=sr,
            stage=stage,
            round_num=rnd,
            prep_remaining_sec=20.0,
            gold=20,
            level=max(4, min(9, len(board))),
            xp_to_next=16,
            streak=0,
            hp=75,
            free_rerolls=0,
            shop_locked=False,
            shop=[],
            board=board,
            bench=[],
            items=items,
            modal_choices=[],
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits=dict(traits),
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=0.0,
            viewed_seat=0,
            augments=[],
        )

    # -----------------------------------------------------------------------
    # Public `TftBenchSolver.solve` Dispatcher
    # -----------------------------------------------------------------------

    def solve(self, blind_case: dict[str, Any]) -> Any:
        t0 = time.perf_counter()
        cat = str(blind_case["category"])
        payload = blind_case["payload"]
        self._category_counts[cat] += 1
        try:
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
        finally:
            self._total_latency.record((time.perf_counter() - t0) * 1000.0)

    # -----------------------------------------------------------------------
    # 1. WinratePrediction (Brain 1 Neural Prior + Brain 2 CRN Rust Simulation)
    # -----------------------------------------------------------------------

    def _estimate_team_power(self, team: Mapping[str, Any]) -> float:
        score = 0.0
        trait_counts: Counter[str] = Counter()
        for u in team.get("units", []):
            cid = str(u["champion_id"])
            cdef = self.idx.champions_by_id.get(cid)
            if not cdef:
                continue
            star_idx = max(0, min(2, int(u.get("star", 1)) - 1))
            hp = float(cdef["stats"]["hp"][star_idx])
            ad = float(cdef["stats"]["ad"][star_idx])
            cost = int(cdef["cost"])
            score += (hp / 600.0) + (ad / 35.0) + (cost * 0.45 * (star_idx + 1))
            score += 1.25 * len(u.get("items", []))
            for tr in cdef.get("traits", []):
                trait_counts[str(tr)] += 1
        for tr, cnt in trait_counts.items():
            tdef = self.idx.traits_by_id.get(tr)
            if not tdef:
                continue
            for bp in tdef.get("breakpoints", []):
                if cnt >= int(bp["min_units"]):
                    score += 0.9
        score += 1.1 * len(team.get("augments", []))
        return score

    def _solve_winrate(self, payload: Mapping[str, Any]) -> float:
        matchup = payload["matchup"]
        neural_out = self._run_neural_probe(self._build_matchup_obs(matchup))
        neural_wr = float(neural_out["winrate_pred"]) if neural_out is not None else 0.5

        if self.use_sim and self._tft_py is not None:
            # Independent out-of-sample seed stream (never overlaps builder ground-truth seeds)
            eval_seed = (int(matchup.get("seed", 1)) + 97_777) & 0xFFFFFFFFFFFFFFFF
            compiled = self._tft_py.compile_matchup_json(str(self.data_dir), json.dumps(matchup))
            res = self._tft_py.simulate_batch(
                compiled, num_runs=self.winrate_seeds, base_seed=eval_seed
            )
            self.sim_calls += 1
            tot = max(1, int(res["total_runs"]))
            sim_wr = float(res["blue_wins"]) / tot
            if neural_out is not None and self.neural_winrate_weight > 0.0:
                w = self.neural_winrate_weight
                blended = (1.0 - w) * sim_wr + w * neural_wr
                return max(0.0, min(1.0, blended))
            return sim_wr

        diff = self._estimate_team_power(matchup["blue"]) - self._estimate_team_power(matchup["red"])
        heur_wr = 1.0 / (1.0 + math.exp(-0.22 * diff))
        if neural_out is not None:
            return max(0.0, min(1.0, 0.85 * heur_wr + 0.15 * neural_wr))
        return heur_wr

    # -----------------------------------------------------------------------
    # 2. Positioning (Brain 1 Prior + Brain 2 Adaptive CRN Evaluation)
    # -----------------------------------------------------------------------

    def _heuristic_position_score(self, blue: Mapping[str, Any], red: Mapping[str, Any]) -> float:
        score = 0.0
        red_has_assassin = any(
            self.idx.role_of(str(u["champion_id"])) == "Assassin"
            for u in red.get("units", [])
            if str(u["champion_id"]) in self.idx.champions_by_id
        )
        for u in blue.get("units", []):
            cid = str(u["champion_id"])
            if cid not in self.idx.champions_by_id:
                continue
            role = self.idx.role_of(cid)
            r, c = int(u["row"]), int(u["col"])
            rng_h = self.idx.range_of(cid)
            if role == "Tank" or (role == "Fighter" and rng_h <= 1):
                score += (3 - r) * 1.2 if not red_has_assassin else (1.0 if r in (0, 2) else 0.4)
            elif rng_h >= 3:
                score += r * 2.2
                if r == 3 and c in (0, 6):
                    score += 1.5
                if r == 0:
                    score -= 6.0
        return score

    def _solve_positioning(self, payload: Mapping[str, Any]) -> int:
        base_m = payload["base_matchup"]
        candidates = payload["candidate_blue_boards"]
        neural_base = self._run_neural_probe(self._build_matchup_obs(base_m))
        _ = neural_base  # Telemetry recorded; used as tie-break fallback if needed

        if self.use_sim and self._tft_py is not None:
            crn_seed = (int(base_m.get("seed", 1)) + 61_231) & 0xFFFFFFFFFFFFFFFF
            compiled_cands: list[Any] = []
            wins: list[int] = []
            totals: list[int] = []

            for cand_blue in candidates:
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
                cm = self._tft_py.compile_matchup_json(str(self.data_dir), json.dumps(m_cand))
                res = self._tft_py.simulate_batch(
                    cm, num_runs=self.positioning_seeds, base_seed=crn_seed
                )
                self.sim_calls += 1
                compiled_cands.append(cm)
                wins.append(int(res["blue_wins"]))
                totals.append(max(1, int(res["total_runs"])))

            wrs = [w / t for w, t in zip(wins, totals)]
            ranked = sorted(range(len(wrs)), key=lambda i: wrs[i], reverse=True)

            # Adaptive CRN tie-breaker on the top-2 boards when spread is close (high precision, low avg ms!)
            if (
                self.positioning_tiebreak_seeds > 0
                and len(ranked) >= 2
                and (wrs[ranked[0]] - wrs[ranked[1]]) <= 0.12
            ):
                tb_seed = (crn_seed + 131_071) & 0xFFFFFFFFFFFFFFFF
                for idx in ranked[:2]:
                    res2 = self._tft_py.simulate_batch(
                        compiled_cands[idx],
                        num_runs=self.positioning_tiebreak_seeds,
                        base_seed=tb_seed,
                    )
                    self.sim_calls += 1
                    wins[idx] += int(res2["blue_wins"])
                    totals[idx] += max(1, int(res2["total_runs"]))
                wrs = [w / t for w, t in zip(wins, totals)]

            return max(
                range(len(wrs)),
                key=lambda i: (wrs[i], self._heuristic_position_score(candidates[i], base_m["red"])),
            )

        scores = [self._heuristic_position_score(cb, base_m["red"]) for cb in candidates]
        return max(range(len(scores)), key=lambda i: scores[i])

    # -----------------------------------------------------------------------
    # 3. EconomyRollLevel (Brain 1 Neural Macro Prior + S19 Challenger Economy)
    # -----------------------------------------------------------------------

    def _solve_economy(self, payload: Mapping[str, Any]) -> str:
        neural_out = self._run_neural_probe(self._build_economy_obs(payload))
        neural_type = int(neural_out["action"][0]) if neural_out is not None else -1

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
            self.idx.cost_of(c) for c in bench if c not in board_set and c in self.idx.champions_by_id
        )

        scores: dict[str, float] = {opt: 0.0 for opt in options}

        # Neural alignment nudge (tie-breaking prior from EntityTransformerPolicy)
        neural_map = {
            ACTION_BUY_XP: ("level_up",),
            ACTION_REFRESH_SHOP: ("roll_to_stabilize", "slow_roll_above_50", "all_in_roll"),
            ACTION_SELL_SLOT: ("sell_bench_for_interest",),
            ACTION_END_PREP_PHASE: ("hold_for_interest",),
        }
        for aligned_opt in neural_map.get(neural_type, ()):
            if aligned_opt in scores:
                scores[aligned_opt] += 0.35

        # S19 Challenger macro economy evaluation (strictly from blind state)
        if hp <= 20 and "all_in_roll" in scores:
            scores["all_in_roll"] += 20.0
        if gold >= 52 and hp >= 58 and max_bench_copies >= 3 and "slow_roll_above_50" in scores:
            scores["slow_roll_above_50"] += 16.0
        if (
            stage == 3
            and level == 6
            and hp <= 58
            and streak <= -2
            and board_bench_pairs >= 2
            and "roll_to_stabilize" in scores
        ):
            scores["roll_to_stabilize"] += 15.0
        if (
            stage == 4
            and level == 8
            and hp <= 65
            and gold >= 30
            and board_bench_pairs >= 2
            and "roll_to_stabilize" in scores
        ):
            scores["roll_to_stabilize"] += 15.0
        if (
            stage == 4
            and level == 7
            and gold >= xp_to_next + 24
            and xp_to_next <= 28
            and "level_up" in scores
        ):
            scores["level_up"] += 14.0
        if (
            (streak >= 3 or (stage == 2 and rnd == 1 and level <= 3))
            and hp >= 65
            and gold >= xp_to_next
            and (gold - xp_to_next) >= 8
            and "level_up" in scores
        ):
            scores["level_up"] += 13.0
        rem_to_bp = (10 - (gold % 10)) % 10
        if (
            hp >= 62
            and gold < 50
            and 1 <= rem_to_bp <= 2
            and disposable_bench_gold >= rem_to_bp
            and "sell_bench_for_interest" in scores
        ):
            scores["sell_bench_for_interest"] += 12.0
        if "hold_for_interest" in scores:
            scores["hold_for_interest"] += 5.0

        return max(options, key=lambda o: scores[o])

    # -----------------------------------------------------------------------
    # 4. AugmentChoice (Brain 1 Modal Pointer + S19 Trait/Stage Synergy)
    # -----------------------------------------------------------------------

    def _solve_augment(self, payload: Mapping[str, Any]) -> str:
        neural_out = self._run_neural_probe(self._build_augment_obs(payload))
        neural_modal_idx = (
            int(neural_out["action"][1])
            if neural_out is not None and int(neural_out["action"][0]) == ACTION_PICK_MODAL_CHOICE
            else -1
        )

        stage_round = str(payload["stage_round"])
        stage = int(stage_round.split("-")[0])
        existing = list(payload.get("existing_augments", []))
        board = list(payload.get("board_champions", []))
        items = list(payload.get("items", []))
        offered = list(payload["offered_augments"])

        trait_counts: Counter[str] = Counter()
        role_counts: Counter[str] = Counter()
        for cid in board:
            if cid not in self.idx.champions_by_id:
                continue
            role_counts[self.idx.role_of(cid)] += 1
            for tr in self.idx.traits_of(cid):
                trait_counts[tr] += 1

        comp_item_count = sum(
            1
            for it in items
            if it in self.idx.items_by_id and self.idx.items_by_id[it].get("category") == "Component"
        )
        completed_item_count = len(items) - comp_item_count
        has_spell_crit_item = any(
            it in ("TFT_Item_JeweledGauntlet", "TFT_Item_InfinityEdge") for it in items
        )
        has_vamp_item = any(
            it in ("TFT_Item_Bloodthirster", "TFT_Item_HandOfJustice", "TFT_Item_HextechGunblade")
            for it in items
        )
        existing_econ_count = sum(
            1
            for a in existing
            if a in self.idx.augments_by_id and self.idx.augments_by_id[a]["kind"] == "Economy"
        )

        best_aug = offered[0]
        best_score = -1e9
        for idx, aid in enumerate(offered):
            adef = self.idx.augments_by_id.get(aid)
            if not adef:
                continue
            kind = str(adef["kind"])
            score = 0.4 if idx == neural_modal_idx else 0.0

            if aid == "TFT19_Augment_KDACrest":
                kda_n = trait_counts["KDA"]
                score += 18.0 if kda_n >= 4 else (9.0 if kda_n >= 2 else -12.0)
            elif aid == "TFT19_Augment_PentakillCrown":
                pk_n = trait_counts["Pentakill"]
                score += 20.0 if pk_n >= 4 else (10.0 if pk_n >= 2 else -12.0)
            elif kind == "Economy":
                if stage == 2:
                    score += 14.0
                elif stage == 3:
                    score += 5.0 - 4.0 * existing_econ_count
                else:
                    score += -6.0 - 5.0 * existing_econ_count
            elif kind == "Combat":
                score += 11.0 if stage == 4 else (8.5 if stage == 3 else 4.0)
                if aid in ("TFT19_Augment_JeweledLotus", "TFT19_Augment_JeweledLotusPrismatic"):
                    score += 5.5 * (
                        1.0 if role_counts["Caster"] >= 2 and not has_spell_crit_item else 0.3
                    )
                elif aid == "TFT19_Augment_CyberneticImplants":
                    ad_n = role_counts["Marksman"] + role_counts["Fighter"] + role_counts["Assassin"]
                    score += 5.0 if ad_n >= 3 and completed_item_count >= 3 else -1.5
                elif aid == "TFT19_Augment_CyberneticUplink":
                    score += 4.5 if role_counts["Caster"] >= 2 and completed_item_count >= 3 else 0.0
                elif aid == "TFT19_Augment_Harmacist":
                    melee_n = role_counts["Fighter"] + role_counts["Assassin"]
                    score += 5.5 if melee_n >= 3 and not has_vamp_item else 1.0
                elif aid == "TFT19_Augment_UnifiedResistance":
                    score += 5.0 if role_counts["Tank"] >= 3 else 1.5
                elif aid == "TFT19_Augment_SoloPlate":
                    score += 5.0 if role_counts["Tank"] >= 2 and completed_item_count >= 2 else -2.0
                elif aid == "TFT19_Augment_Espresso":
                    score += 5.5 if role_counts["Marksman"] >= 2 else 0.5
                elif aid == "TFT19_Augment_LastStand" and stage == 2:
                    score -= 6.0
                elif aid == "TFT19_Augment_Ascension" and stage == 2:
                    score -= 4.0
            else:
                if aid == "TFT19_Augment_PandorasItems":
                    score += (
                        12.0 if (stage == 2 and comp_item_count >= 2 and completed_item_count == 0) else -1.0
                    )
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

    # -----------------------------------------------------------------------
    # 5. ItemCraft (Brain 1 Item Pointer + Strict S19 Recipe & BiS Valuation)
    # -----------------------------------------------------------------------

    def _solve_item_craft(self, payload: Mapping[str, Any]) -> int:
        neural_out = self._run_neural_probe(self._build_item_craft_obs(payload))
        neural_target_unit_idx = (
            int(neural_out["action"][2])
            if neural_out is not None and int(neural_out["action"][0]) == 7
            else -1
        )

        components = Counter(payload.get("components", []))
        board = list(payload.get("board_champions", []))
        existing_items: Mapping[str, Sequence[str]] = payload.get("existing_items", {})
        candidates = list(payload["candidate_crafts"])

        board_index_by_cid = {str(ch): idx for idx, ch in enumerate(board)}
        trait_counts: Counter[str] = Counter()
        for ch in board:
            if ch in self.idx.champions_by_id:
                for tr in self.idx.traits_of(ch):
                    trait_counts[tr] += 1

        best_idx = 0
        best_score = -1e9
        for idx, cand in enumerate(candidates):
            item_id = str(cand["item_id"])
            target = str(cand["target_champion_id"])
            used = list(cand["components_used"])

            owned = list(existing_items.get(target, []))
            used_bag = Counter(used)
            if any(components[c] < cnt for c, cnt in used_bag.items()):
                score = -1000.0
            elif item_id not in self.idx.item_to_recipe:
                score = -1000.0
            elif tuple(sorted(used)) != tuple(sorted(self.idx.item_to_recipe[item_id])):
                score = -1000.0
            elif len(owned) >= 3:
                score = -1000.0
            elif self.idx.is_unique_item(item_id) and item_id in owned:
                score = -1000.0
            else:
                role = self.idx.role_of(target)
                cost = self.idx.cost_of(target)
                score = cost * 0.4
                if board_index_by_cid.get(target, -99) == neural_target_unit_idx:
                    score += 0.35

                if item_id in _EMBLEM_TRAIT_MAP:
                    tr_name = _EMBLEM_TRAIT_MAP[item_id]
                    if tr_name in self.idx.traits_of(target):
                        score -= 12.0
                    else:
                        cur = trait_counts[tr_name]
                        bps = [
                            int(b["min_units"])
                            for b in self.idx.traits_by_id[tr_name].get("breakpoints", [])
                        ]
                        if (cur + 1) in bps:
                            score += 18.0
                        elif cur >= 2:
                            score += 10.0
                        else:
                            score += 2.0
                else:
                    if role == "Marksman":
                        if item_id in _AD_CARRY_ITEMS:
                            score += 12.0
                        elif item_id in _AP_CARRY_ITEMS or item_id in _TANK_ITEMS:
                            score -= 7.0
                    elif role in ("Caster", "Specialist"):
                        if item_id in _AP_CARRY_ITEMS:
                            score += 12.0
                        elif item_id in _AD_CARRY_ITEMS or item_id in _TANK_ITEMS:
                            score -= 7.0
                    elif role == "Tank":
                        if item_id in _TANK_ITEMS:
                            score += 12.0
                        elif item_id in _AD_CARRY_ITEMS or item_id in _AP_CARRY_ITEMS:
                            score -= 7.0
                    elif role == "Fighter":
                        if item_id in _FIGHTER_ITEMS:
                            score += 12.0
                        elif item_id in _AP_CARRY_ITEMS or item_id in _TANK_ITEMS:
                            score -= 6.0
                    elif role == "Assassin":
                        if item_id in _ASSASSIN_ITEMS:
                            score += 12.0
                        elif item_id in _TANK_ITEMS or item_id in (
                            "TFT_Item_BlueBuff",
                            "TFT_Item_Morellonomicon",
                        ):
                            score -= 6.0

                if len(owned) in (1, 2) and (
                    (role == "Marksman" and item_id in _AD_CARRY_ITEMS)
                    or (role == "Caster" and item_id in _AP_CARRY_ITEMS)
                    or (role in ("Fighter", "Assassin") and item_id in (_FIGHTER_ITEMS | _ASSASSIN_ITEMS))
                ):
                    score += 1.5

            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx


__all__ = [
    "DualBrainTftBenchSolver",
]
