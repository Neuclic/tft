"""Specialized Micro-Tactics Audit (`G4-Micro`), Head-to-Head Multi-Agent Lobby Eval,
and Visual Comparative Replay Exporter for AutoTFT (`s19_28m_v2`).

Provides four strictly season-agnostic, data-driven evaluation pillars:
1. **Itemization Quality (`itemization`)**:
   - Dynamically classifies every item in `data_dir/items.json` (`PureTank`, `PureAD`, `PureAP`,
     `Hybrid/Flex`, `Emblem`, `Component`, `Consumable`) and every champion in
     `data_dir/champions.json` (`role`, `range_hex`, spell `AdRatio`/`ApPct` scaling).
   - Measures Stage 4-2 / 5-1 obvious attribute mismatch rate (`<= 2.0%` target), primary carry
     & primary tank 3-item completion rates, and top-2 item concentration.
2. **Formation Geometry Quality (`formation`)**:
   - Measures Stage 3-2+ ranged squishy units standing in front two rows (`<= 1.0%` target),
     empty frontline (`row 0` empty when frontliners exist, `<= 1.0%` target), tank-in-backline
     rate, and redundant intra-prep swap cycles.
3. **CRN Combat Regret (`crn_regret`)**:
   - Extracts live Stage 4-2 & 5-1 locked boards + `candidate_opponents_mask` opponents via the
     Rust `VecMacroEnv.extract_search_request_json` bridge and solves them with 32-seed CRN
     `tft_py.OnlinePositioningSolver` (`< 200ms` SLA), computing `ΔWR = best_wr - baseline_wr`.
4. **Strong-Adversary Head-to-Head Lobby & Visual Spectator Replay Export**:
   - Runs seat-swapped matched-seed `1 + 3 + 4` games (`Candidate` vs `A2` + `GPU Exploiter` +
     `4 v2 Calibrated Bots`) in the exact same 8-player lobby until gameover, computing paired
     `LPΔ` and one-sided Student's `t`-test `p`-value (`LPΔ > 0, p < 0.01`).
   - Exports matched-seed round-by-round `A2` vs `A4` comparative replays to
     `tools/web-spectator/` (interactive hex board diff viewer + JSON) and `tools/web-replay/`
     (canonical `ReplayRecording` Track A / Track B JSONs).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from autotft_flywheel.gates_g1_g4 import evaluate_paired_placements
from autotft_rl.bc_trainer import _first_legal_action
from autotft_rl.model import (
    ACTION_APPLY_ITEM_OR_CONSUMABLE,
    ACTION_END_PREP_PHASE,
    ACTION_MASK_LEN,
    ACTION_MOVE_OR_SWAP_UNIT,
    BLUE_BOARD_SLOTS,
    MASK_ACTION_TYPE_OFFSET,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    TOKEN_DIM,
    import_tft_py,
    is_action_tuple_legal,
)
from autotft_rl.rewards import placement_to_challenger_lp

ACTION_TYPE_NAMES: tuple[str, ...] = (
    "BuyShop",
    "RefreshShop",
    "BuyXp",
    "PickModal",
    "ToggleLock",
    "SellSlot",
    "MoveOrSwap",
    "ApplyItem",
    "CollectOrb",
    "EndPrep",
)

IGNORED_MISMATCH_ITEMS: frozenset[str] = frozenset(
    {
        "TFT_Item_ThiefsGloves",
        "TFT_Item_ThiefsGlovesRadiant",
        "TFT_Item_ForceOfNature",
        "TFT_Item_ChampionDuplicator",
        "TFT_Item_LesserChampionDuplicator",
        "TFT_Item_MagneticRemover",
        "TFT_Item_Reforger",
        "DA_ThiefsGloves",
        "DA_ThiefsGlovesRadiant",
        "DA_TacticiansCrown",
        "DA_TacticiansCape",
        "DA_TacticiansShield",
        "DA_Consumable_ChampionDuplicator",
        "DA_Consumable_LesserChampionDuplicator",
        "DA_Consumable_ItemRemover",
        "DA_Consumable_GoldenItemRemover",
        "DA_Reforger",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summarize_placements(placements: Sequence[int]) -> dict[str, Any]:
    if not placements:
        return {
            "num_games": 0,
            "avg_placement": 0.0,
            "mean_lp": 0.0,
            "top4_rate": 0.0,
            "win_rate": 0.0,
            "eighth_rate": 0.0,
        }
    clean = [int(p) if 1 <= int(p) <= 8 else 8 for p in placements]
    n = len(clean)
    lps = [float(placement_to_challenger_lp(p)) for p in clean]
    return {
        "num_games": n,
        "avg_placement": round(statistics.fmean(float(p) for p in clean), 4),
        "mean_lp": round(statistics.fmean(lps), 4),
        "top4_rate": round(sum(1 for p in clean if p <= 4) / n, 6),
        "win_rate": round(sum(1 for p in clean if p == 1) / n, 6),
        "eighth_rate": round(sum(1 for p in clean if p == 8) / n, 6),
    }


def _load_mix_json(opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]]) -> Optional[str]:
    if opponent_mix is None:
        return None
    if isinstance(opponent_mix, Path):
        return opponent_mix.read_text(encoding="utf-8")
    if isinstance(opponent_mix, str):
        p = Path(opponent_mix)
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return opponent_mix
    return json.dumps(opponent_mix)


def _spell_uses_scale(steps: Any, target: str) -> bool:
    if not isinstance(steps, list):
        return False
    for step in steps:
        if not isinstance(step, dict):
            continue
        for term in step.get("formula") or []:
            if isinstance(term, dict) and str(term.get("scale", "")) == target:
                return True
        if _spell_uses_scale(step.get("body"), target):
            return True
        if _spell_uses_scale(step.get("on_pass_enemy"), target):
            return True
    return False


@dataclass(frozen=True)
class ChampionMicroProfile:
    champion_id: str
    name: str
    cost: int
    role: str
    range_hex: int
    has_ad_spell: bool
    has_ap_spell: bool
    is_ranged_carry: bool
    is_frontline: bool
    is_assassin: bool


@dataclass(frozen=True)
class ItemMicroProfile:
    item_id: str
    name: str
    category: str
    archetype: str  # "PureTank" | "PureAD" | "PureAP" | "Hybrid" | "Emblem" | "Component" | "Consumable" | "Special"
    is_completed_tier: bool
    recipe: Optional[tuple[str, str]]
    ad: float
    attack_speed: float
    ap: float
    mana: float
    crit: float
    dmg_amp: float
    omnivamp: float
    hp: float
    armor: float
    mr: float
    dr_heal: float


class MicroTacticsMetadata:
    """Data-driven, 100% season-agnostic item & champion classifier built from `data_dir`."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.champions: dict[str, ChampionMicroProfile] = {}
        self.items: dict[str, ItemMicroProfile] = {}
        self._load()

    def _load(self) -> None:
        raw_champs = json.loads((self.data_dir / "champions.json").read_text(encoding="utf-8"))
        for ch in raw_champs:
            cid = str(ch["id"])
            role = str(ch.get("role", "Fighter"))
            stats = ch.get("stats") or {}
            rng = int(stats.get("range_hex", 1))
            steps = (ch.get("spell") or {}).get("steps") or []
            has_ad = _spell_uses_scale(steps, "AdRatio")
            has_ap = _spell_uses_scale(steps, "ApPct") or _spell_uses_scale(steps, "ApRatio")
            is_assassin = role == "Assassin"
            is_ranged = (rng >= 3) or (role in ("Marksman", "Caster"))
            is_front = (role in ("Tank", "Fighter")) or (rng <= 1 and not is_assassin)
            self.champions[cid] = ChampionMicroProfile(
                champion_id=cid,
                name=str(ch.get("name", cid)),
                cost=int(ch.get("cost", 1)),
                role=role,
                range_hex=rng,
                has_ad_spell=has_ad,
                has_ap_spell=has_ap,
                is_ranged_carry=is_ranged,
                is_frontline=is_front,
                is_assassin=is_assassin,
            )

        raw_items = json.loads((self.data_dir / "items.json").read_text(encoding="utf-8"))
        for it in raw_items:
            iid = str(it["id"])
            cat = str(it.get("category", "Completed"))
            rec_raw = it.get("recipe")
            rec = (str(rec_raw[0]), str(rec_raw[1])) if (isinstance(rec_raw, list) and len(rec_raw) == 2) else None
            ad = as_ = ap = mana = crit = amp = vamp = hp = armor = mr = dr = 0.0
            for m in it.get("modifiers") or []:
                st = str(m.get("stat", ""))
                val = float(m.get("value", 0.0))
                if st == "AdFlat":
                    ad += val / 25.0
                elif st == "AdPct":
                    ad += val * 3.0
                elif st == "AllSourceAdAmp":
                    ad += val * 4.5
                elif st == "AsPct":
                    as_ += val * 3.0
                elif st == "FixedAsOverride":
                    ad += 0.6
                elif st == "ApFlat":
                    ap += val / 25.0
                elif st == "AllSourceApAmp":
                    ap += val * 4.5
                elif st == "ManaAmpFlat":
                    mana += val * 5.0
                elif st == "CritRateFlat":
                    crit += val * 2.5
                elif st == "CritMultFlat":
                    crit += val * 2.0
                elif st == "SpellCritSource":
                    crit += 0.7
                elif st == "DmgAmpPct":
                    amp += val * 5.0
                elif st == "OmnivampFlat":
                    vamp += val * 4.5
                elif st == "MaxHpFlat":
                    hp += val / 250.0
                elif st == "MaxHpPct":
                    hp += val * 6.0
                elif st == "ArmorFlat":
                    armor += val / 30.0
                elif st == "MrFlat":
                    mr += val / 30.0
                elif st == "DmgReductionPct":
                    dr += val * 6.0
                elif st in ("HealShieldPowerFlat", "FlatDr"):
                    dr += val * 3.5

            is_comp_tier = cat in ("Completed", "Radiant", "Artifact")
            if iid in IGNORED_MISMATCH_ITEMS:
                arch = "Special"
            elif cat == "Component":
                arch = "Component"
            elif cat == "Emblem":
                arch = "Emblem"
            elif cat == "Consumable":
                arch = "Consumable"
            elif is_comp_tier:
                off_ad = ad + as_ * 0.7
                off_ap = ap + mana * 0.6
                tank_tot = hp + armor + mr + dr
                if tank_tot >= 1.2 and off_ad < 0.45 and ap < 0.45 and amp < 0.25 and vamp < 0.25:
                    arch = "PureTank"
                elif off_ad >= 0.9 and ap < 0.5 and mana < 0.4 and tank_tot < 0.9 and vamp < 0.4:
                    arch = "PureAD"
                elif off_ap >= 1.0 and ad < 0.35 and as_ < 0.45 and tank_tot < 0.9 and vamp < 0.4:
                    arch = "PureAP"
                else:
                    arch = "Hybrid"
            else:
                arch = "Hybrid"

            self.items[iid] = ItemMicroProfile(
                item_id=iid,
                name=str(it.get("name", iid)),
                category=cat,
                archetype=arch,
                is_completed_tier=is_comp_tier,
                recipe=rec,
                ad=ad,
                attack_speed=as_,
                ap=ap,
                mana=mana,
                crit=crit,
                dmg_amp=amp,
                omnivamp=vamp,
                hp=hp,
                armor=armor,
                mr=mr,
                dr_heal=dr,
            )

    def classify_item_mismatch(self, item_id: str, champion_id: str) -> Optional[str]:
        """Returns mismatch category string if obvious role-item mismatch, else `None`."""
        if item_id in IGNORED_MISMATCH_ITEMS:
            return None
        it = self.items.get(item_id)
        ch = self.champions.get(champion_id)
        if it is None or ch is None or not it.is_completed_tier:
            return None
        if it.archetype == "PureTank" and ch.is_ranged_carry:
            return "tank_item_on_ranged"
        if it.archetype == "PureAD" and (ch.role == "Tank" or (ch.role == "Caster" and not ch.has_ad_spell)):
            return "ad_item_on_tank_or_ap"
        if it.archetype == "PureAP" and (ch.role == "Tank" or (ch.role == "Marksman" and not ch.has_ap_spell)):
            return "ap_item_on_tank_or_ad"
        return None


def analyze_board_snapshot(
    view: Mapping[str, Any],
    meta: MicroTacticsMetadata,
) -> dict[str, Any]:
    """Audits one locked `PublicPlayerView` board snapshot for itemization & formation geometry."""
    board = [u for u in (view.get("board") or []) if not u.get("is_summon", False) and int(u.get("row", -1)) >= 0]
    inv_items = view.get("items") or []

    completed_total = 0
    mismatch_total = 0
    mismatch_by_kind: Counter[str] = Counter()
    mismatch_examples: list[dict[str, Any]] = []

    carry_item_counts: list[int] = []
    tank_item_counts: list[int] = []
    unit_item_counts: list[int] = []

    ranged_total = 0
    ranged_front = 0
    frontliner_total = 0
    tank_backline = 0
    row0_units = 0

    for u in board:
        cid = str(u.get("champion_id", ""))
        ch = meta.champions.get(cid)
        raw_row = int(u.get("row", 4))
        local_row = (raw_row - 4) if raw_row >= 4 else max(0, raw_row)
        if local_row == 0:
            row0_units += 1

        u_completed = 0
        for iid in u.get("items") or []:
            iid_s = str(iid)
            ip = meta.items.get(iid_s)
            if ip is not None and ip.is_completed_tier:
                completed_total += 1
                u_completed += 1
                mm = meta.classify_item_mismatch(iid_s, cid)
                if mm is not None:
                    mismatch_total += 1
                    mismatch_by_kind[mm] += 1
                    mismatch_examples.append(
                        {
                            "champion_id": cid,
                            "role": ch.role if ch else "?",
                            "item_id": iid_s,
                            "item_archetype": ip.archetype,
                            "mismatch_kind": mm,
                        }
                    )

        if u_completed > 0:
            unit_item_counts.append(u_completed)
        if ch is not None:
            if ch.role == "Tank":
                tank_item_counts.append(u_completed)
            else:
                carry_item_counts.append(u_completed)
            if ch.is_ranged_carry:
                ranged_total += 1
                if local_row <= 1:
                    ranged_front += 1
            elif ch.is_frontline:
                frontliner_total += 1
                if local_row == 3:
                    tank_backline += 1

    unequipped_completed = sum(
        1
        for it in inv_items
        if (meta.items.get(str(it.get("item_id", ""))) is not None)
        and meta.items[str(it["item_id"])].is_completed_tier
        and str(it["item_id"]) not in IGNORED_MISMATCH_ITEMS
    )

    primary_carry_items = max(carry_item_counts) if carry_item_counts else 0
    primary_tank_items = max(tank_item_counts) if tank_item_counts else 0
    top2_items = sum(sorted(unit_item_counts, reverse=True)[:2])

    has_frontliner = frontliner_total > 0 and len(board) >= 3
    empty_frontline = bool(has_frontliner and row0_units == 0)

    return {
        "board_size": len(board),
        "completed_items": completed_total,
        "mismatch_count": mismatch_total,
        "mismatch_by_kind": dict(mismatch_by_kind),
        "mismatch_examples": mismatch_examples,
        "primary_carry_items": primary_carry_items,
        "primary_tank_items": primary_tank_items,
        "top2_items": top2_items,
        "unequipped_completed": unequipped_completed,
        "ranged_total": ranged_total,
        "ranged_front": ranged_front,
        "frontliner_total": frontliner_total,
        "tank_backline": tank_backline,
        "has_frontliner": has_frontliner,
        "empty_frontline": empty_frontline,
    }


def _read_initial_obs_mask(env: Any, obs_out: np.ndarray, mask_out: np.ndarray) -> None:
    n = obs_out.shape[0]
    omv = memoryview(env.obs_view())
    mmv = memoryview(env.mask_view())
    try:
        obs_out[...] = np.frombuffer(omv.cast("B"), dtype=np.float32).reshape(n, NUM_TOKENS, TOKEN_DIM)
        mask_out[...] = np.frombuffer(mmv.cast("B"), dtype=np.uint8).reshape(n, ACTION_MASK_LEN)
    finally:
        omv.release()
        mmv.release()


def audit_policy_micro_tactics(
    policy: Any,
    data_dir: str | Path,
    *,
    num_games: int = 128,
    base_seed: int = 420_000,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    batch_size: int = 64,
    crn_sample_frames: int = 64,
    crn_seeds_per_opponent: int = 32,
    crn_max_candidates: int = 64,
    crn_time_budget_ms: int = 200,
    live_opponent_prep: bool = True,
    max_prep_streak: int = 28,
    max_rounds: int = 80,
    baseline_report: Optional[Mapping[str, Any]] = None,
    sim_config_overrides_json: Optional[str] = None,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs the full `G4-Micro` specialized micro-tactics audit on a policy (bare Brain-1 + CRN regret).

    When `live_opponent_prep=True` and Rust multi-seat API is available, opponents (`Seats 1..7`)
    finish prep BEFORE Seat 0 on each round so Seat 0 scouts and CRN evaluates the EXACT live
    current-round opponent boards.
    """
    t0 = time.perf_counter()
    data_path = Path(data_dir)
    meta = MicroTacticsMetadata(data_path)
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_mix_json(opponent_mix)
    use_pin = getattr(policy, "device", torch.device("cpu")).type == "cuda"

    placements: list[int] = []
    act_counts: Counter[int] = Counter()
    total_steps = 0
    illegal_count = 0
    swap_cycle_events = 0
    prep_streak_caps = 0
    intra_board_moves = 0

    # Stage 4-2 / 5-1 itemization accumulators
    item_boards = 0
    item_completed_total = 0
    item_mismatch_total = 0
    mismatch_by_kind: Counter[str] = Counter()
    mismatch_samples: list[dict[str, Any]] = []
    carry_items_list: list[int] = []
    tank_items_list: list[int] = []
    top2_item_sum = 0
    unequipped_completed_total = 0
    dup_boards_42_51 = 0

    # Stage 3-2+ formation accumulators
    form_boards = 0
    ranged_total = 0
    ranged_front = 0
    frontliner_total = 0
    tank_backline = 0
    boards_with_frontliner = 0
    empty_frontline_boards = 0

    # Captured Stage 4-2 / 5-1 SearchRequest JSONs for 32-seed CRN regret audit
    crn_requests: list[tuple[str, str]] = []  # (stage_round, req_json)

    chunk = max(1, min(int(batch_size), int(num_games)))
    for off in range(0, int(num_games), chunk):
        n = min(chunk, int(num_games) - off)
        seed_here = int(base_seed) + off
        env = tft_py.VecMacroEnv(str(data_path), num_envs=n, base_seed=seed_here, auto_reset=False)
        if sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
            env.set_sim_config_overrides(sim_config_overrides_json)
        if mix_json is not None:
            env.set_opponent_mix(mix_json)

        has_multiseat = (
            live_opponent_prep
            and hasattr(env, "run_heuristic_seats_batch")
            and hasattr(env, "step_seats_batch")
            and hasattr(env, "resolve_rounds_batch_into")
        )

        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_initial_obs_mask(env, obs_np, mask_np)

        finished = [False] * n
        chunk_places = [8] * n
        seen_sr: list[set[str]] = [set() for _ in range(n)]

        def _audit_locked_board(env_i: int, st: int, rn: int) -> None:
            nonlocal item_boards, item_completed_total, item_mismatch_total
            nonlocal top2_item_sum, unequipped_completed_total, dup_boards_42_51
            nonlocal form_boards, ranged_total, ranged_front, frontliner_total
            nonlocal tank_backline, boards_with_frontliner, empty_frontline_boards

            sr = f"{st}-{rn}"
            if sr in seen_sr[env_i]:
                return
            seen_sr[env_i].add(sr)
            need_formation = (st > 3) or (st == 3 and rn >= 2)
            need_items = sr in ("4-2", "5-1")
            if not need_formation and not need_items:
                return

            view = json.loads(env.get_player_view_json(env_i))
            res = analyze_board_snapshot(view, meta)
            if need_formation:
                form_boards += 1
                ranged_total += res["ranged_total"]
                ranged_front += res["ranged_front"]
                frontliner_total += res["frontliner_total"]
                tank_backline += res["tank_backline"]
                if res["has_frontliner"]:
                    boards_with_frontliner += 1
                    if res["empty_frontline"]:
                        empty_frontline_boards += 1

            if need_items:
                item_boards += 1
                item_completed_total += res["completed_items"]
                item_mismatch_total += res["mismatch_count"]
                for k, v in res["mismatch_by_kind"].items():
                    mismatch_by_kind[k] += v
                if len(mismatch_samples) < 20 and res["mismatch_examples"]:
                    for ex in res["mismatch_examples"]:
                        if len(mismatch_samples) < 20:
                            mismatch_samples.append({"seed": seed_here + env_i, "stage_round": sr, **ex})
                carry_items_list.append(res["primary_carry_items"])
                tank_items_list.append(res["primary_tank_items"])
                top2_item_sum += res["top2_items"]
                unequipped_completed_total += res["unequipped_completed"]

                # Duplicate champion check
                c_cnt = Counter(
                    str(u.get("champion_id", ""))
                    for u in (view.get("board") or [])
                    if not u.get("is_summon", False) and int(u.get("row", -1)) >= 0
                )
                if any(v > 1 for v in c_cnt.values()):
                    dup_boards_42_51 += 1

                if len(crn_requests) < int(crn_sample_frames) and hasattr(env, "extract_search_request_json"):
                    req = env.extract_search_request_json(
                        env_i,
                        seat_idx=0,
                        include_components=False,
                        seeds_per_opponent=int(crn_seeds_per_opponent),
                        max_candidates=int(crn_max_candidates),
                        time_budget_ms=int(crn_time_budget_ms),
                        base_seed=19_001 + len(crn_requests) * 997,
                    )
                    if req is not None:
                        crn_requests.append((sr, req))

        if has_multiseat:
            for round_idx in range(int(max_rounds)):
                active_envs = [i for i in range(n) if not finished[i]]
                if not active_envs:
                    break
                # 1. Opponents (Seats 1..7) prep first so Seat 0 scouts live opponent boards
                env.run_heuristic_seats_batch(active_envs, 0xFE)

                # Refresh Seat 0 obs/mask after opponents prepped
                pairs_s0 = [(i, 0) for i in active_envs]
                sub_obs_pin = torch.empty((len(pairs_s0), NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
                sub_mask_pin = torch.empty((len(pairs_s0), ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
                sub_obs_np = sub_obs_pin.numpy()
                sub_mask_np = sub_mask_pin.numpy()

                prep_active = list(active_envs)
                prep_streak = {i: 0 for i in active_envs}
                seen_pairs = {i: set() for i in active_envs}

                for p_step in range(int(max_prep_streak) + 2):
                    if not prep_active:
                        break
                    k = len(prep_active)
                    cur_pairs = [(i, 0) for i in prep_active]
                    cur_obs_view = sub_obs_pin[:k]
                    cur_mask_view = sub_mask_pin[:k]
                    env.encode_seats_batch_into(cur_pairs, cur_obs_view.numpy(), cur_mask_view.numpy())

                    out_t = policy.select_action_batch_tensors(
                        cur_obs_view,
                        cur_mask_view,
                        deterministic=True,
                        temperature=1.0,
                        seed=seed_here + round_idx * 100 + p_step,
                    )
                    raw_acts = out_t["actions"].tolist()
                    cur_obs_arr = sub_obs_np[:k]
                    cur_mask_arr = sub_mask_np[:k]

                    cmds: list[tuple[int, int, int, int, int]] = []
                    for idx, env_i in enumerate(prep_active):
                        mi = cur_mask_arr[idx]
                        a = (int(raw_acts[idx][0]), int(raw_acts[idx][1]), int(raw_acts[idx][2]))
                        if not is_action_tuple_legal(mi, a):
                            illegal_count += 1
                            a = _first_legal_action(mi)

                        if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                            pk = (min(a[1], a[2]), max(a[1], a[2]))
                            if pk in seen_pairs[env_i]:
                                swap_cycle_events += 1
                            else:
                                seen_pairs[env_i].add(pk)
                            if a[1] < BLUE_BOARD_SLOTS and a[2] < BLUE_BOARD_SLOTS:
                                intra_board_moves += 1

                        if a[0] != ACTION_END_PREP_PHASE:
                            prep_streak[env_i] += 1
                            if (
                                prep_streak[env_i] >= int(max_prep_streak)
                                and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1
                            ):
                                prep_streak_caps += 1
                                a = (ACTION_END_PREP_PHASE, 0, 0)

                        if a[0] == ACTION_END_PREP_PHASE:
                            st = int(round(float(cur_obs_arr[idx, 0, 3]) * 8.0))
                            rn = int(round(float(cur_obs_arr[idx, 0, 4]) * 7.0))
                            _audit_locked_board(env_i, st, rn)

                        cmds.append((env_i, 0, a[0], a[1], a[2]))
                        act_counts[a[0]] += 1
                        total_steps += 1

                    ended_flags = env.step_seats_batch(cmds)
                    next_prep = []
                    for env_i, ef in zip(prep_active, ended_flags):
                        if ef == 0:
                            next_prep.append(env_i)
                    prep_active = next_prep

                # Resolve round combat for all active rooms
                env.resolve_rounds_batch_into(
                    obs_np,
                    mask_np,
                    rew_np,
                    done_np,
                    place_np,
                    env_indices=active_envs,
                    continue_until_gameover=False,
                )
                for i in active_envs:
                    if done_np[i] != 0:
                        finished[i] = True
                        chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
        else:
            # Standard single-seat fallback
            prep_streak_arr = [0] * n
            seen_pairs_arr: list[set[tuple[int, int]]] = [set() for _ in range(n)]
            for step_i in range(900):
                if all(finished):
                    break
                out_t = policy.select_action_batch_tensors(
                    obs_pin, mask_pin, deterministic=True, temperature=1.0, seed=seed_here + step_i
                )
                raw_acts = out_t["actions"].tolist()
                acts: list[tuple[int, int, int]] = []
                for i in range(n):
                    if finished[i]:
                        acts.append((ACTION_END_PREP_PHASE, 0, 0))
                        continue
                    mi = mask_np[i]
                    a = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                    if not is_action_tuple_legal(mi, a):
                        illegal_count += 1
                        a = _first_legal_action(mi)
                    if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        pk = (min(a[1], a[2]), max(a[1], a[2]))
                        if pk in seen_pairs_arr[i]:
                            swap_cycle_events += 1
                        else:
                            seen_pairs_arr[i].add(pk)
                        if a[1] < BLUE_BOARD_SLOTS and a[2] < BLUE_BOARD_SLOTS:
                            intra_board_moves += 1
                    if a[0] == ACTION_END_PREP_PHASE:
                        prep_streak_arr[i] = 0
                        seen_pairs_arr[i].clear()
                        st = int(round(float(obs_np[i, 0, 3]) * 8.0))
                        rn = int(round(float(obs_np[i, 0, 4]) * 7.0))
                        _audit_locked_board(i, st, rn)
                    else:
                        prep_streak_arr[i] += 1
                        if (
                            prep_streak_arr[i] >= int(max_prep_streak)
                            and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1
                        ):
                            prep_streak_caps += 1
                            a = (ACTION_END_PREP_PHASE, 0, 0)
                            prep_streak_arr[i] = 0
                            seen_pairs_arr[i].clear()
                            st = int(round(float(obs_np[i, 0, 3]) * 8.0))
                            rn = int(round(float(obs_np[i, 0, 4]) * 7.0))
                            _audit_locked_board(i, st, rn)
                    acts.append(a)
                    act_counts[a[0]] += 1
                    total_steps += 1
                env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
                for i in range(n):
                    if (not finished[i]) and done_np[i] != 0:
                        finished[i] = True
                        chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8

        for i in range(n):
            if not finished[i]:
                chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
        placements.extend(chunk_places)

    # 3. CRN 32-seed Combat Regret Audit via Rust `OnlinePositioningSolver`
    crn_metrics: dict[str, Any] = {
        "frames_evaluated": 0,
        "seeds_per_opponent": int(crn_seeds_per_opponent),
        "max_candidates": int(crn_max_candidates),
        "time_budget_ms": int(crn_time_budget_ms),
        "mean_baseline_wr": 0.0,
        "mean_crn_best_wr": 0.0,
        "mean_wr_regret": 0.0,
        "median_wr_regret": 0.0,
        "p90_wr_regret": 0.0,
        "mean_score_gain": 0.0,
        "regret_ge_5pct_rate": 0.0,
        "mean_swaps_suggested": 0.0,
        "mean_equips_suggested": 0.0,
        "dual_brain_elapsed_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0},
        "under_200ms_sla": True,
    }
    if crn_requests and hasattr(tft_py, "OnlinePositioningSolver"):
        solver = tft_py.OnlinePositioningSolver(str(data_path))
        base_wrs: list[float] = []
        best_wrs: list[float] = []
        regrets: list[float] = []
        score_gains: list[float] = []
        swaps_list: list[int] = []
        equips_list: list[int] = []
        solve_ms_list: list[float] = []

        # Solve sequentially on dedicated 9800X3D threads to measure true single-frame <200ms Dual-Brain SLA
        for _sr, req_json in crn_requests:
            ts = time.perf_counter()
            res = solver.solve(req_json)
            wall_ms = (time.perf_counter() - ts) * 1000.0
            bw = float(res["baseline_win_rate"])
            ow = float(res["best_win_rate"])
            base_wrs.append(bw)
            best_wrs.append(ow)
            regrets.append(max(0.0, ow - bw))
            score_gains.append(max(0.0, float(res["score_gain"])))
            swaps_list.append(len(res.get("move_instructions") or []))
            equips_list.append(len(res.get("equip_instructions") or []))
            solve_ms_list.append(wall_ms)

        regrets_s = sorted(regrets)
        ms_s = sorted(solve_ms_list)
        m_n = len(regrets)
        p50_ms = ms_s[int(0.50 * (m_n - 1))]
        p95_ms = ms_s[int(0.95 * (m_n - 1))]
        crn_metrics = {
            "frames_evaluated": m_n,
            "seeds_per_opponent": int(crn_seeds_per_opponent),
            "max_candidates": int(crn_max_candidates),
            "time_budget_ms": int(crn_time_budget_ms),
            "mean_baseline_wr": round(statistics.fmean(base_wrs), 4),
            "mean_crn_best_wr": round(statistics.fmean(best_wrs), 4),
            "mean_wr_regret": round(statistics.fmean(regrets), 4),
            "median_wr_regret": round(regrets_s[int(0.50 * (m_n - 1))], 4),
            "p90_wr_regret": round(regrets_s[int(0.90 * (m_n - 1))], 4),
            "mean_score_gain": round(statistics.fmean(score_gains), 4),
            "regret_ge_5pct_rate": round(sum(1 for r in regrets if r >= 0.05) / max(1, m_n), 4),
            "mean_swaps_suggested": round(statistics.fmean(float(x) for x in swaps_list), 2),
            "mean_equips_suggested": round(statistics.fmean(float(x) for x in equips_list), 2),
            "dual_brain_elapsed_ms": {
                "mean": round(statistics.fmean(ms_s), 2),
                "p50": round(p50_ms, 2),
                "p95": round(p95_ms, 2),
                "max": round(ms_s[-1], 2),
            },
            "under_200ms_sla": bool(p95_ms < 200.0),
        }

    mismatch_rate = item_mismatch_total / max(1, item_completed_total)
    ranged_front_rate = ranged_front / max(1, ranged_total)
    empty_front_rate = empty_frontline_boards / max(1, boards_with_frontliner)
    tank_back_rate = tank_backline / max(1, frontliner_total)
    top2_conc = top2_item_sum / max(1, item_completed_total)

    itemization_out = {
        "boards_evaluated_4_2_5_1": item_boards,
        "completed_items_total": item_completed_total,
        "obvious_mismatch_count": item_mismatch_total,
        "obvious_mismatch_rate": round(mismatch_rate, 6),
        "mismatch_by_kind": dict(mismatch_by_kind),
        "primary_carry_mean_items": round(statistics.fmean(carry_items_list), 3) if carry_items_list else 0.0,
        "primary_carry_3item_rate": (
            round(sum(1 for x in carry_items_list if x >= 3) / len(carry_items_list), 4)
            if carry_items_list
            else 0.0
        ),
        "primary_tank_mean_items": round(statistics.fmean(tank_items_list), 3) if tank_items_list else 0.0,
        "primary_tank_3item_rate": (
            round(sum(1 for x in tank_items_list if x >= 3) / len(tank_items_list), 4)
            if tank_items_list
            else 0.0
        ),
        "top2_item_concentration": round(top2_conc, 4),
        "unequipped_completed_per_board": round(unequipped_completed_total / max(1, item_boards), 3),
        "dup_board_rate_4_2_5_1": round(dup_boards_42_51 / max(1, item_boards), 4),
        "mismatch_samples": mismatch_samples[:10],
        "meets_target_le_2pct": bool(mismatch_rate <= 0.02),
    }

    formation_out = {
        "boards_evaluated_3_2_plus": form_boards,
        "ranged_units_total": ranged_total,
        "ranged_frontline_count": ranged_front,
        "ranged_frontline_rate": round(ranged_front_rate, 6),
        "boards_with_frontliner": boards_with_frontliner,
        "empty_frontline_count": empty_frontline_boards,
        "empty_frontline_rate": round(empty_front_rate, 6),
        "tank_backline_rate": round(tank_back_rate, 6),
        "swap_cycle_events": swap_cycle_events,
        "swap_cycle_per_game": round(swap_cycle_events / max(1, len(placements)), 4),
        "prep_streak_caps": prep_streak_caps,
        "intra_board_move_fraction": round(intra_board_moves / max(1, total_steps), 6),
        "meets_ranged_le_1pct": bool(ranged_front_rate <= 0.01),
        "meets_empty_frontline_le_1pct": bool(empty_front_rate <= 0.01),
    }

    baseline_comparison: Optional[dict[str, Any]] = None
    wr_regret_reduced_50pct: Optional[bool] = None
    if baseline_report is not None:
        base_crn = baseline_report.get("crn_regret") or {}
        base_item = baseline_report.get("itemization") or {}
        base_form = baseline_report.get("formation") or {}
        base_regret = float(base_crn.get("mean_wr_regret", 0.0))
        cur_regret = float(crn_metrics.get("mean_wr_regret", 0.0))
        red_pct = ((base_regret - cur_regret) / base_regret * 100.0) if base_regret > 1e-6 else 0.0
        wr_regret_reduced_50pct = bool(red_pct >= 50.0) if base_regret > 1e-6 else True
        baseline_comparison = {
            "baseline_model_id": baseline_report.get("model_id"),
            "mismatch_rate_before": base_item.get("obvious_mismatch_rate"),
            "mismatch_rate_after": itemization_out["obvious_mismatch_rate"],
            "ranged_frontline_before": base_form.get("ranged_frontline_rate"),
            "ranged_frontline_after": formation_out["ranged_frontline_rate"],
            "empty_frontline_before": base_form.get("empty_frontline_rate"),
            "empty_frontline_after": formation_out["empty_frontline_rate"],
            "crn_wr_regret_before": round(base_regret, 4),
            "crn_wr_regret_after": round(cur_regret, 4),
            "crn_wr_regret_reduction_pct": round(red_pct, 2),
            "meets_50pct_regret_reduction": wr_regret_reduced_50pct,
        }

    g4_micro_checks = {
        "item_mismatch_le_2pct": itemization_out["meets_target_le_2pct"],
        "ranged_frontline_le_1pct": formation_out["meets_ranged_le_1pct"],
        "empty_frontline_le_1pct": formation_out["meets_empty_frontline_le_1pct"],
        "dual_brain_under_200ms": crn_metrics["under_200ms_sla"],
        "zero_illegal_actions": illegal_count == 0,
    }
    if wr_regret_reduced_50pct is not None:
        g4_micro_checks["crn_regret_reduced_50pct_vs_baseline"] = wr_regret_reduced_50pct

    return {
        "schema_version": 1,
        "audit_type": "G4-Micro",
        "timestamp_utc": _utc_now_iso(),
        "model_id": getattr(policy, "model_id", "unknown"),
        "param_count": int(getattr(policy, "param_count", 0)),
        "base_seed": int(base_seed),
        "live_opponent_prep": bool(live_opponent_prep),
        "macro": {
            **_summarize_placements(placements),
            "illegal_actions": illegal_count,
            "total_actions": total_steps,
            "avg_steps_per_game": round(total_steps / max(1, len(placements)), 2),
            "action_dist": {
                ACTION_TYPE_NAMES[k]: round(act_counts[k] / max(1, total_steps), 4)
                for k in range(NUM_ACTION_TYPES)
                if act_counts[k] > 0
            },
        },
        "itemization": itemization_out,
        "formation": formation_out,
        "crn_regret": crn_metrics,
        "baseline_comparison": baseline_comparison,
        "g4_micro_checks": g4_micro_checks,
        "g4_micro_passed": all(g4_micro_checks.values()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def evaluate_head_to_head_league_lobby(
    candidate_policy: Any,
    reference_policy: Any,
    data_dir: str | Path,
    *,
    extra_gpu_opponents: Sequence[Any] = (),
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    num_games: int = 512,
    base_seed: int = 700_000,
    batch_size: int = 64,
    deterministic: bool = True,
    max_prep_steps: int = 24,
    max_rounds: int = 85,
    alpha: float = 0.01,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Seat-swapped matched-seed `1 + 3 + 4` same-lobby head-to-head evaluation (`Candidate` vs `Reference`).

    Seats `0..3` are driven by GPU neural policies (`Candidate`, `Reference`, and up to 2 extra
    GPU opponents such as `GPU Exploiter` + snapshot/reference) while Seats `4..7` are driven by
    v2 Reality-Calibrated Rust Bots (`0xF0`). Every seed is played TWICE with Seat 0 & Seat 1
    swapped (or half-A/half-B balanced) and rooms run to full `gameover` (`continue_until_gameover=True`)
    so every seat receives an exact placement in `1..=8`.
    """
    t0 = time.perf_counter()
    data_path = Path(data_dir)
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_mix_json(opponent_mix)
    use_pin = getattr(candidate_policy, "device", torch.device("cpu")).type == "cuda"

    # Build 4 neural seat slots: [candidate, reference, extra0, extra1]
    seat2_pol = extra_gpu_opponents[0] if len(extra_gpu_opponents) >= 1 else reference_policy
    seat3_pol = extra_gpu_opponents[1] if len(extra_gpu_opponents) >= 2 else candidate_policy

    cand_placements: list[int] = []
    ref_placements: list[int] = []
    seat_illegal_counts: Counter[str] = Counter()

    half = max(1, int(num_games) // 2)
    configs = [
        # (count, seed_start, seat_policies_list_of_4, cand_seat_idx, ref_seat_idx)
        (half, int(base_seed), [candidate_policy, reference_policy, seat2_pol, seat3_pol], 0, 1),
        (int(num_games) - half, int(base_seed), [reference_policy, candidate_policy, seat2_pol, seat3_pol], 1, 0),
    ]

    for block_games, block_seed, seat_pols, cand_seat, ref_seat in configs:
        if block_games <= 0:
            continue
        chunk = max(1, min(int(batch_size), block_games))
        for off in range(0, block_games, chunk):
            n = min(chunk, block_games - off)
            seed_here = block_seed + off
            env = tft_py.VecMacroEnv(str(data_path), num_envs=n, base_seed=seed_here, auto_reset=False)
            if mix_json is not None:
                env.set_opponent_mix(mix_json)

            obs_buf = np.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
            mask_buf = np.empty((n, ACTION_MASK_LEN), dtype=np.uint8)
            rew_buf = np.zeros((n,), dtype=np.float32)
            done_buf = np.zeros((n,), dtype=np.uint8)
            place_buf = np.zeros((n,), dtype=np.uint8)

            # Group neural seats by identical policy object id to maximize GPU batch size!
            pol_groups: dict[int, tuple[Any, list[int]]] = {}
            for s_idx, pol in enumerate(seat_pols):
                pid = id(pol)
                if pid not in pol_groups:
                    pol_groups[pid] = (pol, [])
                pol_groups[pid][1].append(s_idx)

            max_k = n * 4
            opp_obs_pin = torch.empty((max_k, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
            opp_mask_pin = torch.empty((max_k, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
            opp_obs_np = opp_obs_pin.numpy()
            opp_mask_np = opp_mask_pin.numpy()

            finished = [False] * n

            for r_idx in range(int(max_rounds)):
                active_envs = [i for i in range(n) if not finished[i]]
                if not active_envs:
                    break
                # 1. Seats 4..7 run v2 Reality-Calibrated Rust Bots in parallel
                env.run_heuristic_seats_batch(active_envs, 0xF0)

                # 2. Seats 0..3 run batched GPU policies in parallel
                alive_masks = env.get_alive_seats_masks()
                active_pairs: list[tuple[int, int]] = []
                for ei in active_envs:
                    am = int(alive_masks[ei])
                    for si in range(4):
                        if (am >> si) & 1:
                            active_pairs.append((ei, si))

                prep_streaks: Counter[tuple[int, int]] = Counter()
                for p_step in range(int(max_prep_steps) + 2):
                    if not active_pairs:
                        break
                    # Group active pairs by policy object for clean mega-batch inference
                    by_pol: dict[int, list[tuple[int, int]]] = defaultdict(list)
                    for ei, si in active_pairs:
                        by_pol[id(seat_pols[si])].append((ei, si))

                    cmds: list[tuple[int, int, int, int, int]] = []
                    ordered_pairs: list[tuple[int, int]] = []
                    for pid, p_list in by_pol.items():
                        pol = pol_groups[pid][0]
                        k = len(p_list)
                        obs_v = opp_obs_pin[:k]
                        mask_v = opp_mask_pin[:k]
                        env.encode_seats_batch_into(p_list, obs_v.numpy(), mask_v.numpy())
                        out_t = pol.select_action_batch_tensors(
                            obs_v,
                            mask_v,
                            deterministic=bool(deterministic),
                            temperature=1.0,
                            seed=seed_here + r_idx * 100 + p_step,
                        )
                        raw_acts = out_t["actions"].tolist()
                        m_arr = opp_mask_np[:k]
                        for idx, (ei, si) in enumerate(p_list):
                            mi = m_arr[idx]
                            a = (int(raw_acts[idx][0]), int(raw_acts[idx][1]), int(raw_acts[idx][2]))
                            if not is_action_tuple_legal(mi, a):
                                seat_illegal_counts[getattr(pol, "model_id", str(si))] += 1
                                a = _first_legal_action(mi)
                            if a[0] != ACTION_END_PREP_PHASE:
                                prep_streaks[(ei, si)] += 1
                                if (
                                    prep_streaks[(ei, si)] >= int(max_prep_steps)
                                    and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1
                                ):
                                    a = (ACTION_END_PREP_PHASE, 0, 0)
                            cmds.append((ei, si, a[0], a[1], a[2]))
                            ordered_pairs.append((ei, si))

                    ended_flags = env.step_seats_batch(cmds)
                    active_pairs = [pair for pair, ef in zip(ordered_pairs, ended_flags) if ef == 0]

                # 3. Resolve round combat until full 8-player gameover
                env.resolve_rounds_batch_into(
                    obs_buf,
                    mask_buf,
                    rew_buf,
                    done_buf,
                    place_buf,
                    env_indices=active_envs,
                    continue_until_gameover=True,
                )
                for ei in active_envs:
                    if done_buf[ei] != 0:
                        finished[ei] = True

            all_p = env.get_all_seat_placements()
            for row in all_p:
                cp = int(row[cand_seat]) if 1 <= int(row[cand_seat]) <= 8 else 8
                rp = int(row[ref_seat]) if 1 <= int(row[ref_seat]) <= 8 else 8
                cand_placements.append(cp)
                ref_placements.append(rp)

    paired = evaluate_paired_placements(
        cand_placements,
        ref_placements,
        alpha=float(alpha),
        num_bootstrap=2000,
        seed=int(base_seed),
    )
    cand_sum = _summarize_placements(cand_placements)
    ref_sum = _summarize_placements(ref_placements)
    h2h_wins = sum(1 for c, r in zip(cand_placements, ref_placements) if c < r)
    h2h_losses = sum(1 for c, r in zip(cand_placements, ref_placements) if c > r)
    h2h_ties = sum(1 for c, r in zip(cand_placements, ref_placements) if c == r)
    pd = paired["paired_delta"]

    return {
        "schema_version": 1,
        "eval_type": "strong_adversary_1_plus_3_plus_4_head_to_head",
        "timestamp_utc": _utc_now_iso(),
        "candidate_model_id": getattr(candidate_policy, "model_id", "candidate"),
        "reference_model_id": getattr(reference_policy, "model_id", "reference"),
        "extra_gpu_opponents": [getattr(p, "model_id", "extra") for p in extra_gpu_opponents],
        "num_games": len(cand_placements),
        "base_seed": int(base_seed),
        "seat_swapped_balanced": True,
        "alpha": float(alpha),
        "candidate": cand_sum,
        "reference": ref_sum,
        "head_to_head_record": {
            "candidate_better": h2h_wins,
            "reference_better": h2h_losses,
            "ties": h2h_ties,
            "win_rate_vs_reference": round(h2h_wins / max(1, h2h_wins + h2h_losses), 4),
        },
        "paired_delta": pd,
        "statistically_significant_p01": bool(
            float(pd["mean_lp_delta"]) > 0.0 and float(pd["one_sided_p_value"]) < float(alpha)
        ),
        "illegal_actions_by_model": dict(seat_illegal_counts),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Visual Comparative Replay Exporter (`tools/web-spectator` & `tools/web-replay`)
# ---------------------------------------------------------------------------


def _record_full_game_trace(
    policy: Any,
    data_dir: Path,
    seed: int,
    *,
    opponent_mix_json: Optional[str] = None,
    use_dual_brain_search: bool = False,
    meta: Optional[MicroTacticsMetadata] = None,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Records a complete round-by-round match trace (actions, locked boards, micro audit,
    and canonical `tft-sim-core` `ReplayRecording` JSONs for Stage 4-2 / 5-1 / final combats)."""
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    micro_meta = meta if meta is not None else MicroTacticsMetadata(data_dir)
    solver = tft_py.OnlinePositioningSolver(str(data_dir)) if use_dual_brain_search else None

    env = tft_py.VecMacroEnv(str(data_dir), num_envs=1, base_seed=int(seed), auto_reset=False)
    if opponent_mix_json is not None:
        env.set_opponent_mix(opponent_mix_json)

    obs_np = np.empty((1, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
    mask_np = np.empty((1, ACTION_MASK_LEN), dtype=np.uint8)
    rew_np = np.zeros((1,), dtype=np.float32)
    done_np = np.zeros((1,), dtype=np.uint8)
    place_np = np.zeros((1,), dtype=np.uint8)
    _read_initial_obs_mask(env, obs_np, mask_np)

    rounds_trace: list[dict[str, Any]] = []
    key_combat_replays: dict[str, dict[str, Any]] = {}
    has_multiseat = hasattr(env, "run_heuristic_seats_batch") and hasattr(env, "resolve_rounds_batch_into")

    manifest_patch = "19.1b"
    m_path = data_dir / "manifest.json"
    if m_path.is_file():
        try:
            manifest_patch = str(json.loads(m_path.read_text(encoding="utf-8")).get("patch", manifest_patch))
        except Exception:
            pass

    for r_idx in range(80):
        if done_np[0] != 0:
            break
        if has_multiseat:
            env.run_heuristic_seats_batch([0], 0xFE)
            env.encode_seats_batch_into([(0, 0)], obs_np, mask_np)

        round_actions: list[dict[str, Any]] = []
        prep_steps = 0
        while prep_steps < 28:
            res = policy.select_action(obs_np[0], mask_np[0], deterministic=True, verify_legal=True)
            act = tuple(int(x) for x in res["action"])
            if not is_action_tuple_legal(mask_np[0], act):
                act = _first_legal_action(mask_np[0])
            if act[0] != ACTION_END_PREP_PHASE and prep_steps >= 27 and mask_np[0, MASK_ACTION_TYPE_OFFSET + 9] == 1:
                act = (ACTION_END_PREP_PHASE, 0, 0)

            round_actions.append(
                {
                    "action_type": ACTION_TYPE_NAMES[act[0]],
                    "tuple": list(act),
                    "value": round(float(res.get("value", 0.0)), 4),
                }
            )
            prep_steps += 1

            if act[0] == ACTION_END_PREP_PHASE:
                break

            if has_multiseat:
                ef = env.step_seats_batch([(0, 0, act[0], act[1], act[2])])
                env.encode_seats_batch_into([(0, 0)], obs_np, mask_np)
                if ef[0] != 0:
                    break
            else:
                env.step_batch_into([act], obs_np, mask_np, rew_np, done_np, place_np)
                if done_np[0] != 0:
                    break

        # Optional Brain-2 online search micro refinement right before locking combat
        search_info: Optional[dict[str, Any]] = None
        if solver is not None and has_multiseat:
            req_s = env.extract_search_request_json(0, 0, False, 32, 64, 200, 19_001 + r_idx * 31)
            if req_s is not None:
                s_res = solver.solve(req_s)
                search_info = {
                    "baseline_wr": round(float(s_res["baseline_win_rate"]), 4),
                    "best_wr": round(float(s_res["best_win_rate"]), 4),
                    "score_gain": round(float(s_res["score_gain"]), 4),
                    "elapsed_ms": round(float(s_res["elapsed_ms"]), 2),
                    "moves": s_res.get("move_instructions") or [],
                    "equips": s_res.get("equip_instructions") or [],
                }
                if float(s_res["score_gain"]) >= 0.05:
                    for mv in s_res.get("move_instructions") or []:
                        s_slot = int(mv["src_tile_id"]) - 28
                        d_slot = int(mv["dst_tile_id"]) - 28
                        if 0 <= s_slot < 28 and 0 <= d_slot < 28:
                            env.encode_seats_batch_into([(0, 0)], obs_np, mask_np)
                            cand_a = (ACTION_MOVE_OR_SWAP_UNIT, s_slot, d_slot)
                            if is_action_tuple_legal(mask_np[0], cand_a):
                                env.step_seats_batch([(0, 0, cand_a[0], cand_a[1], cand_a[2])])
                                round_actions.append({"action_type": "SearchMove", "tuple": list(cand_a)})
                    for eq in s_res.get("equip_instructions") or []:
                        islot = int(eq["item_slot"])
                        d_slot = int(eq["dst_tile_id"]) - 28
                        if 0 <= islot < 15 and 0 <= d_slot < 28:
                            env.encode_seats_batch_into([(0, 0)], obs_np, mask_np)
                            cand_a = (ACTION_APPLY_ITEM_OR_CONSUMABLE, islot, d_slot)
                            if is_action_tuple_legal(mask_np[0], cand_a):
                                env.step_seats_batch([(0, 0, cand_a[0], cand_a[1], cand_a[2])])
                                round_actions.append({"action_type": "SearchEquip", "tuple": list(cand_a)})

        locked_view = json.loads(env.get_player_view_json(0))
        sr = str(locked_view.get("stage_round", f"{locked_view.get('stage', 1)}-{locked_view.get('round_num', 1)}"))
        board_audit = analyze_board_snapshot(locked_view, micro_meta)

        # Synthesize canonical `ReplayRecording` JSON on key rounds (4-2, 5-1, and latest PvP)
        if sr in ("4-2", "5-1") or int(locked_view.get("stage", 0)) >= 5:
            req_s = (
                env.extract_search_request_json(0, 0, False, 1, 1, 50, seed + r_idx)
                if hasattr(env, "extract_search_request_json")
                else None
            )
            if req_s is not None:
                req_d = json.loads(req_s)
                if req_d.get("opponents"):
                    matchup = {
                        "schema_version": 1,
                        "name": f"{getattr(policy, 'model_id', 'model')}_seed{seed}_{sr}",
                        "patch": manifest_patch,
                        "seed": int(seed) * 100 + r_idx,
                        "stage": int(req_d["stage"]),
                        "blue": req_d["blue_team"],
                        "red": req_d["opponents"][0]["team"],
                    }
                    try:
                        compiled = tft_py.compile_matchup_json(str(data_dir), json.dumps(matchup))
                        key_combat_replays[sr] = json.loads(compiled.replay_json(seed=matchup["seed"]))
                    except Exception:
                        pass

        rounds_trace.append(
            {
                "stage_round": sr,
                "stage": int(locked_view.get("stage", 1)),
                "round_num": int(locked_view.get("round_num", 1)),
                "hp": int(locked_view.get("hp", 0)),
                "gold": int(locked_view.get("gold", 0)),
                "level": int(locked_view.get("level", 1)),
                "augments": list(locked_view.get("augments") or []),
                "active_traits": dict(locked_view.get("active_traits") or {}),
                "board": list(locked_view.get("board") or []),
                "bench": list(locked_view.get("bench") or []),
                "items": list(locked_view.get("items") or []),
                "actions": round_actions,
                "micro_audit": board_audit,
                "search_info": search_info,
            }
        )

        # Resolve combat & advance to next round
        if has_multiseat:
            env.step_seats_batch([(0, 0, ACTION_END_PREP_PHASE, 0, 0)])
            env.resolve_rounds_batch_into(
                obs_np, mask_np, rew_np, done_np, place_np, env_indices=[0], continue_until_gameover=False
            )
        else:
            env.step_batch_into([(ACTION_END_PREP_PHASE, 0, 0)], obs_np, mask_np, rew_np, done_np, place_np)

    final_place = int(place_np[0]) if 1 <= int(place_np[0]) <= 8 else 8
    return {
        "model_id": getattr(policy, "model_id", "unknown"),
        "seed": int(seed),
        "use_dual_brain_search": bool(use_dual_brain_search),
        "placement": final_place,
        "challenger_lp": float(placement_to_challenger_lp(final_place)),
        "total_rounds": len(rounds_trace),
        "rounds": rounds_trace,
        "key_combat_replays": key_combat_replays,
    }


def _build_compare_html(json_filename: str, title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 16px; }}
  h1 {{ font-size: 20px; margin: 0 0 12px; color: #58a6ff; }}
  .controls {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 16px; background: #161b22; padding: 12px; border-radius: 8px; border: 1px solid #30363d; }}
  select, button {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
  button:hover {{ background: #30363d; }}
  .grid-wrap {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .panel h2 {{ margin: 0 0 8px; font-size: 16px; display: flex; justify-content: space-between; }}
  .badge {{ font-size: 12px; padding: 2px 8px; border-radius: 12px; background: #1f6feb33; color: #58a6ff; }}
  .badge.ok {{ background: #23863633; color: #3fb950; }}
  .badge.warn {{ background: #da363333; color: #f85149; }}
  .kpi {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 13px; color: #8b949e; margin-bottom: 10px; }}
  .kpi b {{ color: #e6edf3; }}
  .board {{ display: flex; flex-direction: column; gap: 6px; margin: 10px 0; }}
  .row {{ display: flex; gap: 6px; }}
  .row.odd {{ margin-left: 28px; }}
  .hex {{ width: 78px; min-height: 78px; background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 4px; font-size: 10px; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative; box-sizing: border-box; }}
  .hex.front {{ border-color: #388bfd55; }}
  .hex.back {{ border-color: #a371f755; }}
  .hex.bad {{ border-color: #f85149; background: #f8514918; }}
  .hex img {{ width: 34px; height: 34px; border-radius: 50%; object-fit: cover; border: 1px solid #58a6ff; }}
  .cname {{ font-weight: 600; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 72px; margin-top: 2px; }}
  .stars {{ color: #e3b341; font-size: 10px; }}
  .items {{ display: flex; flex-wrap: wrap; gap: 2px; justify-content: center; margin-top: 2px; }}
  .it {{ font-size: 9px; background: #21262d; padding: 1px 3px; border-radius: 3px; color: #c9d1d9; max-width: 70px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .it.mm {{ background: #da3633; color: #fff; font-weight: 700; }}
  .actions {{ max-height: 140px; overflow-y: auto; font-size: 11px; color: #8b949e; background: #0d1117; padding: 8px; border-radius: 6px; border: 1px solid #21262d; }}
</style>
</head>
<body>
<h1>AutoTavern v2 同种子微操对比复盘 ({title})</h1>
<div class="controls">
  <label>对局种子: <select id="seedSel"></select></label>
  <button id="prevBtn">← 上一回合</button>
  <label>回合: <select id="roundSel"></select></label>
  <button id="nextBtn">下一回合 →</button>
  <span id="summaryTxt" style="margin-left:auto;color:#8b949e;font-size:13px;"></span>
</div>
<div class="grid-wrap">
  <div class="panel" id="leftPanel"></div>
  <div class="panel" id="rightPanel"></div>
</div>
<script>
const DATA_URL = "{json_filename}";
let DATA = null;
let curSeedIdx = 0;
let curRoundIdx = 0;

function shortItem(id) {{
  return id.replace(/^TFT\\d*_Item_/, '').replace(/^Radiant_/, 'R:').replace(/^Artifact_/, 'A:').replace(/EmblemItem$/, 'Emb');
}}
function shortChamp(id) {{
  return id.replace(/^TFT\\d*_/, '');
}}
function renderSide(el, game, roundIdx) {{
  const r = game.rounds[Math.min(roundIdx, game.rounds.length - 1)];
  if (!r) {{ el.innerHTML = '<div>无回合数据</div>'; return; }}
  const ma = r.micro_audit || {{}};
  const mmMap = new Set((ma.mismatch_examples || []).map(x => x.champion_id + '|' + x.item_id));
  const grid = Array.from({{length: 4}}, () => Array(7).fill(null));
  for (const u of (r.board || [])) {{
    const lr = u.row >= 4 ? u.row - 4 : u.row;
    if (lr >= 0 && lr < 4 && u.col >= 0 && u.col < 7) grid[lr][u.col] = u;
  }}
  const mmBadge = (ma.mismatch_count || 0) === 0
    ? '<span class="badge ok">错配 0</span>'
    : `<span class="badge warn">错配 ${{ma.mismatch_count}}</span>`;
  const posBadge = ((ma.ranged_front || 0) === 0 && !ma.empty_frontline)
    ? '<span class="badge ok">阵型端正</span>'
    : `<span class="badge warn">前排远程:${{ma.ranged_front||0}} 空前排:${{ma.empty_frontline?'是':'否'}}</span>`;

  let html = `<h2><span>${{game.model_id}} (名次 #${{game.placement}}, LP ${{game.challenger_lp > 0 ? '+' : ''}}${{game.challenger_lp}})</span><span>${{mmBadge}} ${{posBadge}}</span></h2>`;
  html += `<div class="kpi"><span>回合 <b>${{r.stage_round}}</b></span><span>等级 <b>L${{r.level}}</b></span><span>血量 <b>${{r.hp}}</b></span><span>金币 <b>${{r.gold}}g</b></span><span>主C装 <b>${{ma.primary_carry_items||0}}</b></span><span>主坦装 <b>${{ma.primary_tank_items||0}}</b></span></div>`;
  html += '<div class="board">';
  for (let row = 0; row < 4; row++) {{
    html += `<div class="row ${{row % 2 === 1 ? 'odd' : ''}}">`;
    for (let col = 0; col < 7; col++) {{
      const u = grid[row][col];
      const zone = row <= 1 ? 'front' : 'back';
      if (!u) {{
        html += `<div class="hex ${{zone}}"><span style="color:#30363d">R${{row}}C${{col}}</span></div>`;
      }} else {{
        const portrait = `/portraits/${{u.champion_id}}.png`;
        const fallbackPortrait = `../../web-replay/assets/portraits/${{u.champion_id}}.png`;
        const its = (u.items || []).map(iid => {{
          const bad = mmMap.has(u.champion_id + '|' + iid);
          return `<span class="it ${{bad ? 'mm' : ''}}" title="${{iid}}">${{shortItem(iid)}}</span>`;
        }}).join('');
        const stars = '★'.repeat(Math.max(1, Math.min(3, u.star || 1)));
        html += `<div class="hex ${{zone}}"><img src="${{portrait}}" onerror="if(!this.dataset.fb){{this.dataset.fb='1';this.src='${{fallbackPortrait}}';}}else{{this.style.display='none';}}" /><div class="cname">${{shortChamp(u.champion_id)}}</div><div class="stars">${{stars}}</div><div class="items">${{its}}</div></div>`;
      }}
    }}
    html += '</div>';
  }}
  html += '</div>';
  const acts = (r.actions || []).map(a => `${{a.action_type}}(${{(a.tuple||[]).slice(1).join(',')}})`).join(' → ');
  html += `<div class="actions"><b>本回合动作 (${{(r.actions||[]).length}}):</b> ${{acts || '无'}}</div>`;
  el.innerHTML = html;
}}
function render() {{
  const pair = DATA.matches[curSeedIdx];
  const maxR = Math.max(pair.left.rounds.length, pair.right.rounds.length);
  const rSel = document.getElementById('roundSel');
  if (rSel.options.length !== maxR) {{
    rSel.innerHTML = '';
    for (let i = 0; i < maxR; i++) {{
      const lbl = (pair.right.rounds[i] || pair.left.rounds[i]).stage_round;
      const opt = document.createElement('option');
      opt.value = i; opt.textContent = `${{i+1}}. ${{lbl}}`;
      rSel.appendChild(opt);
    }}
  }}
  curRoundIdx = Math.max(0, Math.min(maxR - 1, curRoundIdx));
  rSel.value = curRoundIdx;
  renderSide(document.getElementById('leftPanel'), pair.left, curRoundIdx);
  renderSide(document.getElementById('rightPanel'), pair.right, curRoundIdx);
  document.getElementById('summaryTxt').textContent = `Seed ${{pair.seed}} | ${{pair.left.model_id}} #${{pair.left.placement}} vs ${{pair.right.model_id}} #${{pair.right.placement}}`;
}}
fetch(DATA_URL).then(r => r.json()).then(d => {{
  DATA = d;
  const sSel = document.getElementById('seedSel');
  d.matches.forEach((m, idx) => {{
    const opt = document.createElement('option');
    opt.value = idx; opt.textContent = `Seed ${{m.seed}} (#${{m.left.placement}} vs #${{m.right.placement}})`;
    sSel.appendChild(opt);
  }});
  sSel.onchange = () => {{ curSeedIdx = +sSel.value; curRoundIdx = 0; document.getElementById('roundSel').innerHTML=''; render(); }};
  document.getElementById('roundSel').onchange = e => {{ curRoundIdx = +e.target.value; render(); }};
  document.getElementById('prevBtn').onclick = () => {{ curRoundIdx = Math.max(0, curRoundIdx - 1); render(); }};
  document.getElementById('nextBtn').onclick = () => {{ curRoundIdx++; render(); }};
  render();
}});
</script>
</body>
</html>
"""


def export_comparative_spectator_replays(
    left_policy: Any,
    right_policy: Any,
    data_dir: str | Path,
    *,
    seeds: Sequence[int] = (202601, 202602, 202603),
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    spectator_out_dir: str | Path = Path(r"E:\TFT\tools\web-spectator\replays"),
    web_replay_out_dir: str | Path = Path(r"E:\TFT\tools\web-replay\replays_v2"),
    use_dual_brain_search: bool = False,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Exports matched-seed full round-by-round `A2` vs `A4` comparative traces to `web-spectator`
    and canonical `ReplayRecording` JSONs to `web-replay`."""
    data_path = Path(data_dir)
    mix_json = _load_mix_json(opponent_mix)
    meta = MicroTacticsMetadata(data_path)
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()

    spec_dir = Path(spectator_out_dir)
    spec_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = Path(web_replay_out_dir)
    replay_dir.mkdir(parents=True, exist_ok=True)

    matches: list[dict[str, Any]] = []
    exported_combat_files: list[str] = []

    left_id = getattr(left_policy, "model_id", "left")
    right_id = getattr(right_policy, "model_id", "right")

    for s in seeds:
        left_trace = _record_full_game_trace(
            left_policy,
            data_path,
            int(s),
            opponent_mix_json=mix_json,
            use_dual_brain_search=use_dual_brain_search,
            meta=meta,
            tft_py_mod=tft_py,
        )
        right_trace = _record_full_game_trace(
            right_policy,
            data_path,
            int(s),
            opponent_mix_json=mix_json,
            use_dual_brain_search=use_dual_brain_search,
            meta=meta,
            tft_py_mod=tft_py,
        )

        # Save canonical `web-replay` combat JSONs for Stage 4-2 & 5-1
        for tag, trace in ((left_id, left_trace), (right_id, right_trace)):
            safe_tag = tag.replace("/", "_").replace("\\", "_")
            for sr, rec in list(trace.get("key_combat_replays", {}).items()):
                if sr in ("4-2", "5-1"):
                    fname = f"{safe_tag}_seed{int(s)}_stage{sr.replace('-', '_')}.json"
                    out_f = replay_dir / fname
                    out_f.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                    exported_combat_files.append(str(out_f))

        matches.append(
            {
                "seed": int(s),
                "left": {k: v for k, v in left_trace.items() if k != "key_combat_replays"},
                "right": {k: v for k, v in right_trace.items() if k != "key_combat_replays"},
            }
        )

    bundle_name = f"compare_{left_id}_vs_{right_id}.json"
    bundle_path = spec_dir / bundle_name
    bundle_payload = {
        "schema_version": 1,
        "generated_at_utc": _utc_now_iso(),
        "left_model_id": left_id,
        "right_model_id": right_id,
        "seeds": [int(s) for s in seeds],
        "matches": matches,
    }
    bundle_path.write_text(json.dumps(bundle_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    html_path = spec_dir / f"compare_{left_id}_vs_{right_id}.html"
    html_path.write_text(_build_compare_html(bundle_name, f"{left_id} vs {right_id}"), encoding="utf-8")

    return {
        "bundle_json_path": str(bundle_path),
        "viewer_html_path": str(html_path),
        "web_replay_files": exported_combat_files,
        "matches_exported": len(matches),
        "seed_results": [
            {
                "seed": m["seed"],
                "left_placement": m["left"]["placement"],
                "right_placement": m["right"]["placement"],
            }
            for m in matches
        ],
    }


__all__ = [
    "ChampionMicroProfile",
    "ItemMicroProfile",
    "MicroTacticsMetadata",
    "analyze_board_snapshot",
    "audit_policy_micro_tactics",
    "evaluate_head_to_head_league_lobby",
    "export_comparative_spectator_replays",
]
