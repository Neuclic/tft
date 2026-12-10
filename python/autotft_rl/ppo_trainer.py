"""AlphaStar League PPO-Clip Trainer & Paired G3 Policy Evaluator (`PLAN_v3.0.md` §7.3, §9.2 G3, §11 M5).

Drives vectorized 8-player rollouts on Rust `tft_py.VecMacroEnv`:
- Configures mixed Reality-Calibrated bots + Past Checkpoints + Main Exploiter via
  `set_opponent_mix(...)` & `set_neural_opponents(...)`.
- Computes Top-10 Challenger Asymmetric LP + CVaR left-tail risk penalty + annealed
  dense rewards via `AsymmetricLpCvarRewardShaper` and advantages via `compute_gae`.
- Executes multi-epoch minibatch `ppo_train_step(...)` with KL-to-BC reference anchor.
- Extracts High-Regret turns from rollouts (and ingests live GUI `HighRegretRecord`s)
  for counterfactual resampling updates.
- Periodically trains a Main Exploiter against Main Agent to expose weaknesses and
  snapshots frozen Main checkpoints into `PopulationLeague`.
- Provides `evaluate_policy_on_vec_env` & `run_paired_policy_comparison` for exact
  matched-seed G3 A/B significance evaluation (`p < 0.05`, bootstrap 95% CI).
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import statistics
import struct
import time
from typing import Any, Mapping, Optional, Sequence

from .bc_trainer import (
    _append_jsonl_event,
    _file_sha256_upper,
    load_position_priors_json,
)
from .league import (
    HighRegretBuffer,
    HighRegretTurn,
    LobbyMixPlan,
    PopulationLeague,
    sanitize_opponent_profile,
)
from .model import (
    ACTION_END_PREP_PHASE,
    ACTION_MASK_LEN,
    ACTION_MOVE_OR_SWAP_UNIT,
    BLUE_BOARD_SLOTS,
    OBS_FLAT_LEN,
    EntityTransformerPolicy,
    import_tft_py,
    utc_now_iso,
)
from .rewards import (
    CHALLENGER_LP_TABLE,
    AsymmetricLpCvarRewardShaper,
    RewardShaperConfig,
    compute_gae,
    placement_to_challenger_lp,
)


# ---------------------------------------------------------------------------
# Pure-Python Paired Statistical Helpers (exact Student-t & bootstrap CI)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _paired_t_test_one_sided(deltas: Sequence[float]) -> tuple[float, float, int]:
    n = len(deltas)
    if n < 2:
        return (0.0, 1.0, 0)
    vals = [float(x) for x in deltas]
    df = n - 1
    mean_d = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    if sd == 0.0:
        if mean_d > 0.0:
            return (float("inf"), 0.0, df)
        if mean_d < 0.0:
            return (float("-inf"), 1.0, df)
        return (0.0, 0.5, df)
    t_stat = mean_d / (sd / math.sqrt(n))
    x = df / (df + t_stat * t_stat)
    two_sided = _reg_inc_beta(0.5 * df, 0.5, x)
    one_sided = 0.5 * two_sided if t_stat >= 0.0 else 1.0 - 0.5 * two_sided
    return (t_stat, max(0.0, min(1.0, one_sided)), df)


def _bootstrap_ci95(deltas: Sequence[float], seed: int = 2026, resamples: int = 1000) -> tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0)
    vals = [float(x) for x in deltas]
    if n == 1:
        return (vals[0], vals[0])
    rng = random.Random(seed)
    means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    lo = means[max(0, int(math.floor(0.025 * (len(means) - 1))))]
    hi = means[min(len(means) - 1, int(math.ceil(0.975 * (len(means) - 1))))]
    return (lo, hi)


def _summarize_placements(placements: Sequence[int]) -> dict[str, Any]:
    valid = [max(1, min(8, int(p))) for p in placements]
    n = len(valid)
    if n == 0:
        return {
            "num_games": 0,
            "mean_lp": 0.0,
            "avg_placement": 0.0,
            "top4_rate": 0.0,
            "win_rate": 0.0,
            "eighth_rate": 0.0,
        }
    lps = [float(placement_to_challenger_lp(p)) for p in valid]
    return {
        "num_games": n,
        "mean_lp": round(statistics.fmean(lps), 4),
        "avg_placement": round(statistics.fmean(float(p) for p in valid), 4),
        "top4_rate": round(sum(1 for p in valid if p <= 4) / n, 6),
        "win_rate": round(sum(1 for p in valid if p == 1) / n, 6),
        "eighth_rate": round(sum(1 for p in valid if p == 8) / n, 6),
    }


def _flatten_numeric_leaves(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        if math.isfinite(v):
            out.append(v)
    elif isinstance(obj, list):
        for item in obj:
            _flatten_numeric_leaves(item, out)
    elif isinstance(obj, dict):
        for k in sorted(obj.keys()):
            _flatten_numeric_leaves(obj[k], out)


def _weights_json_l2_delta(weights_json_a: Optional[str], weights_json_b: Optional[str]) -> float:
    """Computes exact Euclidean (L2) parameter delta across tensor weights only (excluding metadata/step_count)."""
    if not weights_json_a or not weights_json_b:
        return 0.0
    if weights_json_a == weights_json_b:
        return 0.0
    try:
        obj_a = json.loads(weights_json_a)
        obj_b = json.loads(weights_json_b)
    except Exception:
        return 0.0
    if isinstance(obj_a, dict) and isinstance(obj_b, dict):
        if "weights" in obj_a and "weights" in obj_b:
            obj_a, obj_b = obj_a["weights"], obj_b["weights"]
        elif "params" in obj_a and "params" in obj_b:
            obj_a, obj_b = obj_a["params"], obj_b["params"]
    vec_a: list[float] = []
    vec_b: list[float] = []
    _flatten_numeric_leaves(obj_a, vec_a)
    _flatten_numeric_leaves(obj_b, vec_b)
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    sum_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        d = a - b
        sum_sq += d * d
    return round(math.sqrt(sum_sq), 8)


def _derive_best_eval_checkpoint_path(checkpoint_path: str | Path) -> Path:
    p = Path(checkpoint_path)
    name = p.name
    if name.endswith(".ckpt.json"):
        return p.with_name(name[:-10] + "_best_eval.ckpt.json")
    return p.with_name(f"{p.stem}_best_eval{p.suffix}")


def _normalize_eval_opponent_profiles(opponent_profiles: Any) -> Optional[list[dict[str, Any]]]:
    if not opponent_profiles:
        return None
    if isinstance(opponent_profiles, Mapping):
        raw = (
            opponent_profiles.get("seat_profiles")
            or opponent_profiles.get("profiles")
            or opponent_profiles.get("opponents")
            or opponent_profiles.get("rust_opponent_mix")
            or []
        )
    else:
        raw = list(opponent_profiles)
    if not raw:
        return None
    if isinstance(raw[0], list):
        raw = list(raw[0])
    return [sanitize_opponent_profile(p) for p in raw if isinstance(p, Mapping)]


# ---------------------------------------------------------------------------
# VecMacroEnv Buffer & Evaluation Utilities
# ---------------------------------------------------------------------------


def _read_env_obs_mask_bytes(env: Any) -> tuple[bytes, bytes]:
    o_mv = memoryview(env.obs_view())
    m_mv = memoryview(env.mask_view())
    try:
        return o_mv.tobytes(), m_mv.tobytes()
    finally:
        o_mv.release()
        m_mv.release()


def _read_env_done_place_bytes(env: Any, n: int) -> tuple[bytes, bytes]:
    d_mv = memoryview(env.done_view())
    p_mv = memoryview(env.placement_view())
    try:
        return d_mv.tobytes()[:n], p_mv.tobytes()[:n]
    finally:
        d_mv.release()
        p_mv.release()


def _read_batch_step_metrics(env: Any, n: int, obs_bytes: bytes, done_bytes: bytes, place_bytes: bytes) -> list[dict[str, Any]]:
    """Reads per-env metrics using M5 `get_batch_step_metrics()` (with obs-tensor fallback)."""
    if hasattr(env, "get_batch_step_metrics"):
        bm = dict(env.get_batch_step_metrics())
        hps = bm.get("hps", [])
        golds = bm.get("golds", [])
        levels = bm.get("levels", [])
        stages = bm.get("stages", [])
        rounds = bm.get("rounds", [])
        hp_deltas = bm.get("hp_deltas", [])
        bps = bm.get("board_powers", [])
        alives = bm.get("alive_counts", [])
        places = bm.get("placements", [])
        dones = bm.get("dones", [])
        out: list[dict[str, Any]] = []
        for i in range(n):
            out.append(
                {
                    "hp": float(hps[i]) if i < len(hps) else 100.0,
                    "gold": float(golds[i]) if i < len(golds) else 0.0,
                    "level": int(levels[i]) if i < len(levels) else 1,
                    "stage": int(stages[i]) if i < len(stages) else 1,
                    "round": int(rounds[i]) if i < len(rounds) else 1,
                    "last_combat_hp_delta": float(hp_deltas[i]) if i < len(hp_deltas) else 0.0,
                    "board_power": float(bps[i]) if i < len(bps) else 0.0,
                    "alive_count": int(alives[i]) if i < len(alives) else 8,
                    "placement": int(places[i]) if i < len(places) else int(place_bytes[i]),
                    "done": bool(dones[i]) if i < len(dones) else bool(done_bytes[i]),
                }
            )
        return out

    # Fallback: decode from Global Token 0 of [75, 32] obs buffer
    out = []
    for i in range(n):
        base = i * OBS_FLAT_LEN * 4
        stage = int(round(struct.unpack_from("<f", obs_bytes, base + 3 * 4)[0] * 8.0))
        rnd = int(round(struct.unpack_from("<f", obs_bytes, base + 4 * 4)[0] * 7.0))
        gold = struct.unpack_from("<f", obs_bytes, base + 6 * 4)[0] * 100.0
        level = int(round(struct.unpack_from("<f", obs_bytes, base + 8 * 4)[0] * 10.0))
        hp = struct.unpack_from("<f", obs_bytes, base + 11 * 4)[0] * 100.0
        out.append(
            {
                "hp": hp,
                "gold": gold,
                "level": level,
                "stage": stage,
                "round": rnd,
                "last_combat_hp_delta": 0.0,
                "board_power": float(level),
                "alive_count": 8,
                "placement": int(place_bytes[i]),
                "done": bool(done_bytes[i]),
            }
        )
    return out


def _apply_lobby_plan_to_env(env: Any, plan: LobbyMixPlan) -> None:
    if hasattr(env, "set_opponent_mix"):
        env.set_opponent_mix(json.dumps(plan.seat_profiles_per_env))
    if plan.neural_models and hasattr(env, "set_neural_opponents"):
        env.set_neural_opponents(plan.neural_models, plan.seat_assignments)
    elif hasattr(env, "clear_neural_opponents"):
        env.clear_neural_opponents()


def _select_gen0_baseline_actions(
    obs_bytes: bytes,
    mask_bytes: bytes,
    done_bytes: bytes,
    n: int,
    xp_this_round: list[int],
    deploy_this_round: list[int],
) -> list[tuple[int, int, int]]:
    """Matches M4 `gates_g1_g4.py` Gen-0 legal-mask baseline for fair G3 comparisons."""
    acts: list[tuple[int, int, int]] = []
    for i in range(n):
        if done_bytes[i]:
            acts.append((ACTION_END_PREP_PHASE, 0, 0))
            continue
        off = i * ACTION_MASK_LEN
        if mask_bytes[off + 3]:
            slot = next((k for k in range(4) if mask_bytes[off + 15 + k]), 0)
            acts.append((3, slot, 0))
        elif mask_bytes[off + 8]:
            orb = next((k for k in range(8) if mask_bytes[off + 2032 + k]), 0)
            acts.append((8, orb, 0))
        elif mask_bytes[off + 0]:
            slot = next((k for k in range(5) if mask_bytes[off + 10 + k]), 0)
            acts.append((0, slot, 0))
        elif (
            mask_bytes[off + 6]
            and deploy_this_round[i] < 2
            and struct.unpack_from("<f", obs_bytes, (i * OBS_FLAT_LEN + 22) * 4)[0] > 0.5
        ):
            chosen_move: Optional[tuple[int, int, int]] = None
            for src in range(28, 37):
                if mask_bytes[off + 56 + src]:
                    row_off = off + 93 + src * 37
                    for dst in range(0, 28):
                        if mask_bytes[row_off + dst]:
                            chosen_move = (6, src, dst)
                            break
                    if chosen_move is not None:
                        break
            if chosen_move is not None:
                deploy_this_round[i] += 1
                acts.append(chosen_move)
            else:
                deploy_this_round[i] = 2
                acts.append((ACTION_END_PREP_PHASE, 0, 0))
        elif mask_bytes[off + 7]:
            eq: Optional[tuple[int, int, int]] = None
            for it in range(15):
                if mask_bytes[off + 1462 + it]:
                    row_off = off + 1477 + it * 37
                    for u in range(28):
                        if mask_bytes[row_off + u]:
                            eq = (7, it, u)
                            break
                    if eq is not None:
                        break
            if eq is not None:
                acts.append(eq)
            else:
                xp_this_round[i] = 0
                deploy_this_round[i] = 0
                acts.append((ACTION_END_PREP_PHASE, 0, 0))
        elif mask_bytes[off + 2] and xp_this_round[i] < 1:
            xp_this_round[i] += 1
            acts.append((2, 0, 0))
        else:
            xp_this_round[i] = 0
            deploy_this_round[i] = 0
            acts.append((ACTION_END_PREP_PHASE, 0, 0))
    return acts


def evaluate_policy_on_vec_env(
    policy: Any,
    data_dir: str | Path,
    num_games: int = 32,
    base_seed: int = 300_000,
    *,
    opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
    batch_size: int = 32,
    deterministic: bool = True,
    max_steps_per_game: int = 900,
    max_prep_actions_per_round: int = 24,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Evaluates a neural policy (or heuristic style string) over `num_games` full 8-player
    matches on frozen Rust `tft_py.VecMacroEnv` with exact reproducible room seeds.
    """
    mod = tft_py_mod if tft_py_mod is not None else import_tft_py()
    d_dir = str(data_dir)
    clean_profiles = _normalize_eval_opponent_profiles(opponent_profiles)

    placements: list[int] = []
    total_combats = 0
    eval_total_actions = 0
    eval_move_actions = 0
    eval_intra_board_moves = 0
    eval_guard_overrides = 0
    eval_swap_cycle_overrides = 0
    eval_prep_streak_overrides = 0
    chunk = max(1, min(int(batch_size), int(num_games)))
    t0 = time.perf_counter()

    offset = 0
    while offset < num_games:
        n = min(chunk, num_games - offset)
        seed_here = int(base_seed) + offset
        env = mod.VecMacroEnv(d_dir, num_envs=n, base_seed=seed_here, auto_reset=False)
        if clean_profiles and hasattr(env, "set_opponent_mix"):
            env.set_opponent_mix(json.dumps(clean_profiles))

        if isinstance(policy, str) and policy != "gen0_mask_baseline":
            for _ in range(int(max_steps_per_game)):
                if int(env.step_batch_heuristic(policy)) <= 0:
                    break
        elif policy is None or policy == "gen0_mask_baseline":
            xp_r = [0] * n
            dep_r = [0] * n
            for _ in range(int(max_steps_per_game)):
                d_bytes, _ = _read_env_done_place_bytes(env, n)
                if all(b != 0 for b in d_bytes):
                    break
                o_bytes, m_bytes = _read_env_obs_mask_bytes(env)
                acts = _select_gen0_baseline_actions(o_bytes, m_bytes, d_bytes, n, xp_r, dep_r)
                env.step_batch(acts)
        else:
            # Neural EntityTransformerPolicy or raw tft_py.EntityTransformer
            prep_streak = [0] * n
            recent_move_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
            for step_i in range(int(max_steps_per_game)):
                d_bytes, _ = _read_env_done_place_bytes(env, n)
                if all(b != 0 for b in d_bytes):
                    break
                o_mv = memoryview(env.obs_view())
                m_mv = memoryview(env.mask_view())
                try:
                    res = policy.select_action_batch(
                        o_mv,
                        m_mv,
                        n,
                        deterministic=bool(deterministic),
                        temperature=1.0,
                        seed=seed_here + step_i,
                    )
                    o_bytes = o_mv.tobytes()
                    m_bytes = m_mv.tobytes()
                finally:
                    o_mv.release()
                    m_mv.release()

                raw_acts = res["actions"]
                acts: list[tuple[int, int, int]] = []
                for i in range(n):
                    if d_bytes[i]:
                        acts.append((ACTION_END_PREP_PHASE, 0, 0))
                        continue
                    a = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                    if a[0] == ACTION_END_PREP_PHASE:
                        prep_streak[i] = 0
                        recent_move_pairs[i].clear()
                    else:
                        prep_streak[i] += 1
                        pair_key = (min(a[1], a[2]), max(a[1], a[2]))
                        is_swap_cycle = (
                            a[0] == ACTION_MOVE_OR_SWAP_UNIT
                            and pair_key in recent_move_pairs[i]
                        )
                        if is_swap_cycle:
                            eval_guard_overrides += 1
                            eval_swap_cycle_overrides += 1
                            # Mask out MoveOrSwapUnit for this 1 step so the neural policy picks its own
                            # next-best legal action (Buy/Item/XP/Roll/EndPrep) instead of aborting prep!
                            m_alt = bytearray(m_bytes[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN])
                            m_alt[ACTION_MOVE_OR_SWAP_UNIT] = 0
                            if any(m_alt[t_i] == 1 for t_i in range(10)):
                                o_slice = array("f")
                                o_off = i * OBS_FLAT_LEN * 4
                                o_slice.frombytes(o_bytes[o_off : o_off + OBS_FLAT_LEN * 4])
                                alt_res = policy.select_action_batch(
                                    o_slice,
                                    m_alt,
                                    1,
                                    deterministic=bool(deterministic),
                                    temperature=1.0,
                                    seed=seed_here + step_i * 7 + i,
                                )
                                alt_a = alt_res["actions"][0]
                                a = (int(alt_a[0]), int(alt_a[1]), int(alt_a[2]))
                            elif m_bytes[i * ACTION_MASK_LEN + ACTION_END_PREP_PHASE] == 1:
                                a = (ACTION_END_PREP_PHASE, 0, 0)
                            if a[0] == ACTION_END_PREP_PHASE:
                                prep_streak[i] = 0
                                recent_move_pairs[i].clear()
                        elif (
                            prep_streak[i] >= max_prep_actions_per_round
                            and m_bytes[i * ACTION_MASK_LEN + ACTION_END_PREP_PHASE] == 1
                        ):
                            eval_guard_overrides += 1
                            eval_prep_streak_overrides += 1
                            a = (ACTION_END_PREP_PHASE, 0, 0)
                            prep_streak[i] = 0
                            recent_move_pairs[i].clear()
                        elif a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                            recent_move_pairs[i].add(pair_key)
                    eval_total_actions += 1
                    if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        eval_move_actions += 1
                        if a[1] < BLUE_BOARD_SLOTS and a[2] < BLUE_BOARD_SLOTS:
                            eval_intra_board_moves += 1
                    acts.append(a)
                env.step_batch(acts)

        _, p_bytes = _read_env_done_place_bytes(env, n)
        for b in p_bytes:
            placements.append(int(b) if 1 <= int(b) <= 8 else 8)
        total_combats += int(getattr(env, "total_combats_simulated", 0))
        offset += n

    stats = _summarize_placements(placements)
    stats["placements"] = placements
    stats["combats_simulated"] = total_combats
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    if eval_total_actions > 0:
        stats["action_summary"] = {
            "total_actions": eval_total_actions,
            "move_actions": eval_move_actions,
            "intra_board_moves": eval_intra_board_moves,
            "intra_board_shuffle_fraction": round(
                eval_intra_board_moves / max(1, eval_total_actions), 6
            ),
            "guard_overrides": eval_guard_overrides,
            "swap_cycle_overrides": eval_swap_cycle_overrides,
            "prep_streak_overrides": eval_prep_streak_overrides,
        }
    return stats


def run_paired_policy_comparison(
    candidate_policy: Any,
    baseline_policy: Any,
    data_dir: str | Path,
    num_games: int = 2000,
    base_seed: int = 300_000,
    *,
    opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
    batch_size: int = 64,
    deterministic: bool = True,
    alpha: float = 0.05,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs exact G3 fair paired A/B evaluation on frozen `VecMacroEnv` with identical
    matched room seeds (`base_seed .. base_seed + num_games - 1`) and identical opponent pool.
    """
    cand = evaluate_policy_on_vec_env(
        candidate_policy,
        data_dir,
        num_games=num_games,
        base_seed=base_seed,
        opponent_profiles=opponent_profiles,
        batch_size=batch_size,
        deterministic=deterministic,
        tft_py_mod=tft_py_mod,
    )
    base = evaluate_policy_on_vec_env(
        baseline_policy,
        data_dir,
        num_games=num_games,
        base_seed=base_seed,
        opponent_profiles=opponent_profiles,
        batch_size=batch_size,
        deterministic=deterministic,
        tft_py_mod=tft_py_mod,
    )

    c_places = cand["placements"]
    b_places = base["placements"]
    lp_deltas = [
        float(placement_to_challenger_lp(c) - placement_to_challenger_lp(b))
        for c, b in zip(c_places, b_places)
    ]
    mean_delta = statistics.fmean(lp_deltas) if lp_deltas else 0.0
    t_stat, one_sided_p, df = _paired_t_test_one_sided(lp_deltas)
    ci_lo, ci_hi = _bootstrap_ci95(lp_deltas, seed=base_seed + 7)

    return {
        "num_games": len(c_places),
        "base_seed": int(base_seed),
        "alpha": float(alpha),
        "challenger_lp_table": list(CHALLENGER_LP_TABLE),
        "candidate_placements": c_places,
        "baseline_placements": b_places,
        "candidate": {k: v for k, v in cand.items() if k != "placements"},
        "baseline": {k: v for k, v in base.items() if k != "placements"},
        "paired_delta": {
            "mean_lp_delta": round(mean_delta, 4),
            "avg_placement_delta": round(cand["avg_placement"] - base["avg_placement"], 4),
            "top4_rate_delta": round(cand["top4_rate"] - base["top4_rate"], 6),
            "t_statistic": round(t_stat, 6) if math.isfinite(t_stat) else str(t_stat),
            "degrees_of_freedom": df,
            "one_sided_p_value": round(one_sided_p, 8),
            "bootstrap_ci95_low": round(ci_lo, 4),
            "bootstrap_ci95_high": round(ci_hi, 4),
            "paired_wins": sum(1 for c, b in zip(c_places, b_places) if c < b),
            "paired_losses": sum(1 for c, b in zip(c_places, b_places) if c > b),
            "paired_ties": sum(1 for c, b in zip(c_places, b_places) if c == b),
        },
        "statistically_significant": (mean_delta > 0.0 and one_sided_p < alpha and ci_lo > 0.0),
        "total_combats_simulated": cand["combats_simulated"] + base["combats_simulated"],
    }


# ---------------------------------------------------------------------------
# PPO Config, Report & League PPO Trainer
# ---------------------------------------------------------------------------


@dataclass
class PpoConfig:
    num_envs: int = 12
    rollout_steps: int = 160
    total_iterations: int = 6
    ppo_epochs: int = 3
    minibatch_size: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.15
    vf_coef: float = 0.5
    ent_coef: float = 0.004
    kl_coef: float = 0.25
    lr: float = 4e-5
    lr_end: float = 1e-5
    grad_clip: float = 0.5
    max_prep_actions_per_round: int = 24
    exploiter_train_interval: int = 2
    exploiter_rollout_steps: int = 48
    snapshot_interval: int = 2
    high_regret_batch_size: int = 64
    high_regret_lr_scale: float = 0.15
    eval_interval: int = 3
    eval_games: int = 16
    keep_best_eval: bool = True
    save_best_eval_checkpoint: bool = True
    allow_iter0_rollback: bool = False
    enable_high_regret_updates: bool = True
    position_priors_path: Optional[str] = None
    telemetry_log_path: Optional[str] = None
    fast_mode: bool = False
    base_seed: int = 2026
    reward_config: RewardShaperConfig = field(default_factory=RewardShaperConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reward_config"] = self.reward_config.to_dict()
        return d


@dataclass
class PpoTrainingReport:
    model_id: str
    parent_id: Optional[str]
    patch: str
    vocab_hash: str
    iterations_completed: int
    total_env_steps: int
    total_episodes_completed: int
    elapsed_sec: float
    checkpoint_path: Optional[str]
    final_metrics: dict[str, Any]
    iteration_history: list[dict[str, Any]] = field(default_factory=list)
    eval_history: list[dict[str, Any]] = field(default_factory=list)
    cvar_summary: dict[str, Any] = field(default_factory=dict)
    high_regret_summary: dict[str, Any] = field(default_factory=dict)
    league_snapshot: dict[str, Any] = field(default_factory=dict)
    best_eval_checkpoint_path: Optional[str] = None
    best_eval_metrics: Optional[dict[str, Any]] = None
    weight_l2_delta_from_start: float = 0.0
    step_count_start: int = 0
    step_count_end: int = 0
    min_episodes_per_iter: int = 0
    fast_mode: bool = False
    g5_calibrated_config_sha256: Optional[str] = None
    position_priors_sha256: Optional[str] = None
    opponent_pool_provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LeaguePpoTrainer:
    """AlphaStar Population League PPO Trainer with Asymmetric LP + CVaR + KL-to-BC + High-Regret."""

    def __init__(
        self,
        data_dir: str | Path,
        main_policy: EntityTransformerPolicy,
        *,
        bc_ref_policy: Optional[EntityTransformerPolicy] = None,
        league: Optional[PopulationLeague] = None,
        config: Optional[PpoConfig] = None,
        tft_py_mod: Optional[Any] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.main_policy = main_policy
        self.config = config if config is not None else PpoConfig()
        self._tft_py_mod = tft_py_mod
        self.main_policy.validate_contract(data_dir=self.data_dir, tft_py_mod=tft_py_mod)

        priors_source = (
            position_priors
            if position_priors is not None
            else self.config.position_priors_path
        )
        self._position_priors, self._position_priors_path, self._position_priors_sha256 = (
            load_position_priors_json(priors_source)
        )
        self._g5_calibrated_config_sha256 = _file_sha256_upper(
            self.data_dir / "g5_calibrated_config.json"
        )

        # Frozen BC anchor policy for KL regularization (prevents forgetting valid macro priors)
        self.bc_ref_policy: Optional[EntityTransformerPolicy] = (
            bc_ref_policy
            if bc_ref_policy is not None
            else main_policy.clone(model_id=f"{main_policy.model_id}-bc-ref", seed_offset=999)
        )
        self.league: PopulationLeague = (
            league
            if league is not None
            else PopulationLeague(
                main_policy=main_policy,
                data_dir=self.data_dir,
                position_priors=self._position_priors,
            )
        )
        self.league.set_main_policy(main_policy)
        if hasattr(self.league.high_regret_buffer, "configure_teacher"):
            self.league.high_regret_buffer.configure_teacher(
                data_dir=self.data_dir,
                style="exploiter_rush",
                position_priors=self._position_priors,
            )
        self.reward_shaper = AsymmetricLpCvarRewardShaper(self.config.reward_config)
        self._rng = random.Random(self.config.base_seed)

        # Seed the Past Checkpoints pool with the starting anchor if empty
        if not self.league.past_checkpoints:
            self.league.register_past_checkpoint(
                main_policy,
                entry_id=f"anchor_{main_policy.model_id}",
                step=0,
            )

        self._exploiter_policy: Optional[EntityTransformerPolicy] = None
        if self.league.exploiters and self.league.exploiters[-1].policy is not None:
            self._exploiter_policy = self.league.exploiters[-1].policy

    def _collect_rollout(
        self,
        env: Any,
        policy: EntityTransformerPolicy,
        num_steps: int,
        shaper: AsymmetricLpCvarRewardShaper,
        *,
        seed_base: int,
        collect_high_regret: bool = True,
        extra_tempo_bonus: float = 0.0,
    ) -> dict[str, Any]:
        """Collects a `[T, N]` rollout on `VecMacroEnv` using zero-copy buffer views."""
        n = int(env.num_envs)
        t_steps = max(1, int(num_steps))

        obs_flat = array("f")
        mask_flat = bytearray()
        actions_flat: list[tuple[int, int, int]] = []
        old_log_probs_flat: list[float] = []
        old_values_flat: list[float] = []
        entropies_flat: list[float] = []

        rewards_2d: list[list[float]] = []
        values_2d: list[list[float]] = []
        dones_2d: list[list[bool]] = []

        completed_placements: list[int] = []
        completed_env_indices: list[int] = []
        ep_traces: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        prev_metrics: list[Optional[dict[str, Any]]] = [None] * n
        prep_streak = [0] * n
        recent_move_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
        override_indices: list[int] = []
        swap_cycle_overrides = 0
        prep_streak_overrides = 0
        total_actions = 0
        move_actions = 0
        intra_board_moves = 0
        high_regret_added = 0

        for t in range(t_steps):
            o_bytes, m_bytes = _read_env_obs_mask_bytes(env)
            d_bytes_pre, p_bytes_pre = _read_env_done_place_bytes(env, n)

            o_mv = memoryview(env.obs_view())
            m_mv = memoryview(env.mask_view())
            try:
                sel = policy.select_action_batch(
                    o_mv,
                    m_mv,
                    n,
                    deterministic=False,
                    temperature=1.0,
                    seed=seed_base + t * 37,
                )
            finally:
                o_mv.release()
                m_mv.release()

            raw_acts = sel["actions"]
            log_probs = sel["log_probs"]
            values = sel["values"]
            entropies = sel["entropies"]

            step_acts: list[tuple[int, int, int]] = []
            step_vals: list[float] = []
            step_obs_slices: list[array] = []
            step_mask_slices: list[bytearray] = []

            for i in range(n):
                o_arr = array("f")
                o_start = i * OBS_FLAT_LEN * 4
                o_arr.frombytes(o_bytes[o_start : o_start + OBS_FLAT_LEN * 4])
                m_arr = bytearray(m_bytes[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN])

                act = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                overridden = False
                if act[0] == ACTION_END_PREP_PHASE:
                    prep_streak[i] = 0
                    recent_move_pairs[i].clear()
                else:
                    prep_streak[i] += 1
                    pair_key = (min(act[1], act[2]), max(act[1], act[2]))
                    is_swap_cycle = (
                        act[0] == ACTION_MOVE_OR_SWAP_UNIT
                        and pair_key in recent_move_pairs[i]
                    )
                    if is_swap_cycle:
                        overridden = True
                        swap_cycle_overrides += 1
                        m_alt = bytearray(m_arr)
                        m_alt[ACTION_MOVE_OR_SWAP_UNIT] = 0
                        if any(m_alt[t_i] == 1 for t_i in range(10)):
                            alt_res = policy.select_action_batch(
                                o_arr,
                                m_alt,
                                1,
                                deterministic=False,
                                temperature=1.0,
                                seed=seed_base + t * 53 + i,
                            )
                            alt_a = alt_res["actions"][0]
                            act = (int(alt_a[0]), int(alt_a[1]), int(alt_a[2]))
                        elif m_arr[ACTION_END_PREP_PHASE] == 1:
                            act = (ACTION_END_PREP_PHASE, 0, 0)
                        if act[0] == ACTION_END_PREP_PHASE:
                            prep_streak[i] = 0
                            recent_move_pairs[i].clear()
                    elif (
                        prep_streak[i] >= self.config.max_prep_actions_per_round
                        and m_arr[ACTION_END_PREP_PHASE] == 1
                    ):
                        act = (ACTION_END_PREP_PHASE, 0, 0)
                        prep_streak[i] = 0
                        recent_move_pairs[i].clear()
                        overridden = True
                        prep_streak_overrides += 1
                    elif act[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        recent_move_pairs[i].add(pair_key)

                flat_idx = len(actions_flat)
                if overridden:
                    override_indices.append(flat_idx)
                total_actions += 1
                if act[0] == ACTION_MOVE_OR_SWAP_UNIT:
                    move_actions += 1
                    if act[1] < BLUE_BOARD_SLOTS and act[2] < BLUE_BOARD_SLOTS:
                        intra_board_moves += 1

                obs_flat.extend(o_arr)
                mask_flat.extend(m_arr)
                actions_flat.append(act)
                old_log_probs_flat.append(float(log_probs[i]))
                old_values_flat.append(float(values[i]))
                entropies_flat.append(float(entropies[i]))
                step_acts.append(act)
                step_vals.append(float(values[i]))
                step_obs_slices.append(o_arr)
                step_mask_slices.append(m_arr)

            env.step_batch(step_acts)
            shaper.advance_step(n)

            next_o_bytes, _ = _read_env_obs_mask_bytes(env)
            d_bytes, p_bytes = _read_env_done_place_bytes(env, n)
            curr_metrics = _read_batch_step_metrics(env, n, next_o_bytes, d_bytes, p_bytes)

            step_rews: list[float] = []
            step_dones: list[bool] = []

            for i in range(n):
                done_i = bool(d_bytes[i]) or bool(curr_metrics[i].get("done", False))
                raw_pl = int(p_bytes[i]) if 1 <= int(p_bytes[i]) <= 8 else int(curr_metrics[i].get("placement", 0))
                place_i = raw_pl if done_i and 1 <= raw_pl <= 8 else 0
                rew_i, _info = shaper.compute_step_reward(
                    prev_metrics[i],
                    curr_metrics[i],
                    done=done_i,
                    placement=place_i,
                )
                if extra_tempo_bonus > 0.0 and curr_metrics[i].get("last_combat_hp_delta", 0.0) >= 0.0:
                    rew_i += extra_tempo_bonus * 0.01

                step_rews.append(rew_i)
                step_dones.append(done_i)

                if collect_high_regret:
                    ep_traces[i].append(
                        {
                            "obs": step_obs_slices[i],
                            "mask": step_mask_slices[i],
                            "action": step_acts[i],
                            "value": step_vals[i],
                            "hp_delta": float(curr_metrics[i].get("last_combat_hp_delta", 0.0)),
                            "stage": int(curr_metrics[i].get("stage", 1)),
                            "round": int(curr_metrics[i].get("round", 1)),
                            "gold": int(curr_metrics[i].get("gold", 0)),
                            "level": int(curr_metrics[i].get("level", 1)),
                            "hp": int(curr_metrics[i].get("hp", 50)),
                        }
                    )

                if done_i:
                    if 1 <= place_i <= 8:
                        completed_placements.append(place_i)
                        completed_env_indices.append(i)
                        if collect_high_regret and ep_traces[i]:
                            high_regret_added += self.league.high_regret_buffer.extract_from_episode(
                                ep_traces[i],
                                final_placement=place_i,
                                source="ppo_rollout",
                                max_turns_per_episode=4,
                            )
                    ep_traces[i].clear()
                    prev_metrics[i] = None
                    prep_streak[i] = 0
                    recent_move_pairs[i].clear()
                else:
                    prev_metrics[i] = curr_metrics[i]

            rewards_2d.append(step_rews)
            values_2d.append(step_vals)
            dones_2d.append(step_dones)

        # Re-align exact `old_log_probs` for any safety-guard overridden transitions so PPO IS ratios stay exact
        if override_indices:
            obs_all_bytes = obs_flat.tobytes()
            ov_obs = array("f")
            ov_mask = bytearray()
            ov_acts: list[tuple[int, int, int]] = []
            for flat_idx in override_indices:
                o_off = flat_idx * OBS_FLAT_LEN * 4
                ov_obs.frombytes(obs_all_bytes[o_off : o_off + OBS_FLAT_LEN * 4])
                m_off = flat_idx * ACTION_MASK_LEN
                ov_mask.extend(mask_flat[m_off : m_off + ACTION_MASK_LEN])
                ov_acts.append(actions_flat[flat_idx])
            ov_eval = policy.evaluate_actions(ov_obs, ov_mask, ov_acts)
            ov_lps = ov_eval["log_probs"]
            for flat_idx, exact_lp in zip(override_indices, ov_lps):
                old_log_probs_flat[flat_idx] = float(exact_lp)

        # Bootstrap value on final post-rollout state
        o_mv = memoryview(env.obs_view())
        m_mv = memoryview(env.mask_view())
        try:
            boot = policy.select_action_batch(
                o_mv, m_mv, n, deterministic=True, seed=seed_base + 9999
            )
            last_values = [float(v) for v in boot["values"]]
        finally:
            o_mv.release()
            m_mv.release()

        adv_2d, ret_2d = compute_gae(
            rewards_2d,
            values_2d,
            dones_2d,
            last_values,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            normalize_advantages=True,
        )
        advantages_flat = [val for row in adv_2d for val in row]
        returns_flat = [val for row in ret_2d for val in row]

        return {
            "total_samples": t_steps * n,
            "obs_flat": obs_flat,
            "mask_flat": mask_flat,
            "actions": actions_flat,
            "old_log_probs": old_log_probs_flat,
            "old_values": old_values_flat,
            "advantages": advantages_flat,
            "returns": returns_flat,
            "mean_reward": statistics.fmean(r for row in rewards_2d for r in row),
            "mean_entropy": statistics.fmean(entropies_flat) if entropies_flat else 0.0,
            "completed_placements": completed_placements,
            "completed_env_indices": completed_env_indices,
            "high_regret_added": high_regret_added,
            "action_summary": {
                "total_actions": total_actions,
                "move_actions": move_actions,
                "intra_board_moves": intra_board_moves,
                "intra_board_shuffle_fraction": round(
                    intra_board_moves / max(1, total_actions), 6
                ),
                "override_count": len(override_indices),
                "swap_cycle_overrides": swap_cycle_overrides,
                "prep_streak_overrides": prep_streak_overrides,
            },
        }

    def _run_ppo_epochs(
        self,
        policy: EntityTransformerPolicy,
        rollout: Mapping[str, Any],
        *,
        ref_policy: Optional[EntityTransformerPolicy],
        lr: float,
        kl_coef: float,
        seed: int,
    ) -> dict[str, float]:
        """Runs multi-epoch shuffled minibatch PPO-Clip + KL-to-BC updates."""
        total_n = int(rollout["total_samples"])
        obs_flat: array = rollout["obs_flat"]
        mask_flat: bytearray = rollout["mask_flat"]
        actions: list[tuple[int, int, int]] = rollout["actions"]
        old_lps: list[float] = rollout["old_log_probs"]
        old_vals: list[float] = rollout["old_values"]
        advs: list[float] = rollout["advantages"]
        rets: list[float] = rollout["returns"]

        ref_lps: Optional[list[float]] = None
        if ref_policy is not None and kl_coef > 0.0:
            ref_eval = ref_policy.evaluate_actions(obs_flat, mask_flat, actions)
            ref_lps = [float(x) for x in ref_eval["log_probs"]]

        bs = max(1, min(int(self.config.minibatch_size), total_n))
        rng = random.Random(seed)
        policy.set_lr(lr)

        agg: dict[str, list[float]] = {
            "total_loss": [],
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "bc_kl": [],
            "clip_frac": [],
            "grad_norm": [],
        }

        obs_bytes = obs_flat.tobytes()
        for _ep in range(max(1, int(self.config.ppo_epochs))):
            idxs = list(range(total_n))
            rng.shuffle(idxs)
            for start in range(0, total_n, bs):
                mb_idxs = idxs[start : start + bs]
                mb_obs = array("f")
                mb_mask = bytearray()
                mb_acts: list[tuple[int, int, int]] = []
                mb_old_lp: list[float] = []
                mb_adv: list[float] = []
                mb_ret: list[float] = []
                mb_old_v: list[float] = []
                mb_ref_lp: Optional[list[float]] = [] if ref_lps is not None else None

                for idx in mb_idxs:
                    o_off = idx * OBS_FLAT_LEN * 4
                    mb_obs.frombytes(obs_bytes[o_off : o_off + OBS_FLAT_LEN * 4])
                    m_off = idx * ACTION_MASK_LEN
                    mb_mask.extend(mask_flat[m_off : m_off + ACTION_MASK_LEN])
                    mb_acts.append(actions[idx])
                    mb_old_lp.append(old_lps[idx])
                    mb_adv.append(advs[idx])
                    mb_ret.append(rets[idx])
                    mb_old_v.append(old_vals[idx])
                    if mb_ref_lp is not None and ref_lps is not None:
                        mb_ref_lp.append(ref_lps[idx])

                step_m = policy.ppo_train_step(
                    mb_obs,
                    mb_mask,
                    mb_acts,
                    mb_old_lp,
                    mb_adv,
                    mb_ret,
                    mb_old_v,
                    ref_log_probs=mb_ref_lp,
                    clip_eps=self.config.clip_eps,
                    vf_coef=self.config.vf_coef,
                    ent_coef=self.config.ent_coef,
                    kl_coef=kl_coef,
                    lr=lr,
                    grad_clip=self.config.grad_clip,
                )
                for k in agg:
                    agg[k].append(float(step_m.get(k, 0.0)))

        return {k: round(statistics.fmean(v), 6) if v else 0.0 for k, v in agg.items()}

    def _run_high_regret_counterfactual_update(
        self,
        *,
        lr: float,
        seed: int,
        num_steps: int = 1,
    ) -> Optional[dict[str, float]]:
        """Performs gentle, aligned prioritized counterfactual DAgger updates from `league.high_regret_buffer`."""
        if len(self.league.high_regret_buffer) == 0 or self.config.high_regret_batch_size <= 0:
            return None
        losses: list[float] = []
        top1s: list[float] = []
        types: list[float] = []
        total_seen = 0
        hr_scale = min(0.50, max(0.05, float(self.config.high_regret_lr_scale)))
        hr_lr = min(3e-4, max(1e-6, float(lr) * hr_scale))
        for k in range(max(1, int(num_steps))):
            turns = self.league.high_regret_buffer.sample_batch(
                self.config.high_regret_batch_size,
                priority_exponent=0.6,
                seed=seed + k * 37,
            )
            if not turns:
                break
            obs_buf, mask_buf, acts, weights, val_targets = HighRegretBuffer.pack_counterfactual_batch(
                turns
            )
            res = self.main_policy.bc_train_step(
                obs_buf,
                mask_buf,
                acts,
                weights=weights,
                value_targets=val_targets,
                lr=hr_lr,
                grad_clip=self.config.grad_clip,
            )
            losses.append(res["loss"])
            top1s.append(res["top1_acc"])
            types.append(res["type_acc"])
            total_seen += len(turns)
        if not losses:
            return None
        return {
            "batch_size": float(total_seen),
            "loss": round(statistics.fmean(losses), 6),
            "top1_acc": round(statistics.fmean(top1s), 6),
            "type_acc": round(statistics.fmean(types), 6),
        }

    def _train_exploiter_burst(
        self,
        env: Any,
        iteration: int,
        lr: float,
    ) -> dict[str, Any]:
        """Trains a Main Exploiter specifically against Main Agent to expose weaknesses."""
        if self._exploiter_policy is None:
            seed_source = self.bc_ref_policy if self.bc_ref_policy is not None else self.main_policy
            self._exploiter_policy = seed_source.clone(
                model_id=f"TFT-Exploiter-1",
                seed_offset=500 + iteration,
                parent_id=seed_source.model_id,
            )

        exp_plan = self.league.sample_lobby_mix(
            env.num_envs, rng=self._rng, for_exploiter=True
        )
        _apply_lobby_plan_to_env(env, exp_plan)

        exp_shaper = AsymmetricLpCvarRewardShaper(
            RewardShaperConfig(
                cvar_weight=0.15,  # Exploiter plays aggressively to punish Main's greed
                dense_hp_weight=0.04,
                anneal_steps=10_000,
            )
        )
        exp_rollout = self._collect_rollout(
            env,
            self._exploiter_policy,
            num_steps=self.config.exploiter_rollout_steps,
            shaper=exp_shaper,
            seed_base=self.config.base_seed + iteration * 50_000 + 777,
            collect_high_regret=False,
            extra_tempo_bonus=1.0,
        )
        exp_ppo = self._run_ppo_epochs(
            self._exploiter_policy,
            exp_rollout,
            ref_policy=self.bc_ref_policy,
            lr=lr,
            kl_coef=self.config.kl_coef * 0.5,
            seed=self.config.base_seed + iteration * 131,
        )
        entry = self.league.register_exploiter(
            self._exploiter_policy,
            entry_id=self._exploiter_policy.model_id,
            step=self.main_policy.step_count,
        )
        if exp_rollout["completed_placements"]:
            self.league.record_match_results(
                exp_rollout["completed_placements"],
                exp_plan,
                actor_entry=entry,
            )
        return {
            "exploiter_id": entry.entry_id,
            "episodes": len(exp_rollout["completed_placements"]),
            "total_loss": exp_ppo["total_loss"],
            "approx_kl": exp_ppo["approx_kl"],
        }

    def train(
        self,
        iterations: Optional[int] = None,
        *,
        output_model_id: str = "TFT-A1",
        checkpoint_path: Optional[str | Path] = None,
        report_path: Optional[str | Path] = None,
        external_high_regret: Optional[str | Path | Sequence[Mapping[str, Any] | HighRegretTurn]] = None,
    ) -> PpoTrainingReport:
        """Executes the full AlphaStar League PPO training loop and persists `TFT-A1`..`TFT-An`."""
        t0 = time.perf_counter()
        if external_high_regret is not None:
            self.league.high_regret_buffer.ingest_external_records(external_high_regret)

        mod = self._tft_py_mod if self._tft_py_mod is not None else import_tft_py()
        n_iters = max(1, int(iterations if iterations is not None else self.config.total_iterations))
        n_envs = max(1, int(self.config.num_envs))

        env = mod.VecMacroEnv(
            str(self.data_dir),
            num_envs=n_envs,
            base_seed=self.config.base_seed,
            auto_reset=True,
        )

        iteration_history: list[dict[str, Any]] = []
        eval_history: list[dict[str, Any]] = []
        total_env_steps = 0
        total_episodes = 0

        # Matched-seed validation checkpoint selection (never silently discards trained weights for L2==0 iter-0)
        can_snapshot = hasattr(self.main_policy, "export_weights_json") and hasattr(
            self.main_policy, "load_weights_json"
        )
        step_count_start = int(getattr(self.main_policy, "step_count", 0))
        start_weights_json: Optional[str] = (
            self.main_policy.export_weights_json() if can_snapshot else None
        )
        prev_model_id = self.main_policy.model_id
        cal_profiles = [
            e.bot_profile for e in self.league.calibrated_bots if e.bot_profile is not None
        ]
        eval_seed = int(self.config.base_seed) + 500_000
        # Use >=48 matched games in full mode (eval_games>=8) for low-variance monotonic selection
        effective_eval_games = (
            max(int(self.config.eval_games), 48)
            if int(self.config.eval_games) >= 8
            else int(self.config.eval_games)
        )
        best_eval_weights: Optional[str] = None
        best_eval_score: Optional[tuple[float, float]] = None
        best_eval_iter: int = 0
        best_eval_entry: Optional[dict[str, Any]] = None
        best_eval_ckpt_path: Optional[str] = None
        initial_eval_res: Optional[dict[str, Any]] = None
        if (
            bool(self.config.keep_best_eval)
            and can_snapshot
            and effective_eval_games > 0
        ):
            eval0_raw = evaluate_policy_on_vec_env(
                self.main_policy,
                self.data_dir,
                num_games=effective_eval_games,
                base_seed=eval_seed,
                opponent_profiles=cal_profiles[:7] if cal_profiles else None,
                batch_size=min(effective_eval_games, 32),
                deterministic=True,
                tft_py_mod=mod,
            )
            initial_eval_res = {
                "iteration": 0,
                **{k: v for k, v in eval0_raw.items() if k != "placements"},
            }
            if bool(self.config.allow_iter0_rollback):
                best_eval_weights = start_weights_json
                best_eval_score = (float(eval0_raw["mean_lp"]), -float(eval0_raw["avg_placement"]))
                best_eval_iter = 0
                best_eval_entry = initial_eval_res

        for it in range(1, n_iters + 1):
            frac = float(it - 1) / float(max(1, n_iters - 1)) if n_iters > 1 else 1.0
            lr_now = self.config.lr_end + 0.5 * (self.config.lr - self.config.lr_end) * (
                1.0 + math.cos(math.pi * frac)
            )

            # 1. Sample PFSP lobby mix (Calibrated Bots + Past Checkpoints + Exploiters)
            lobby_plan = self.league.sample_lobby_mix(n_envs, rng=self._rng, for_exploiter=False)
            _apply_lobby_plan_to_env(env, lobby_plan)

            # 2. Parallel rollout + Asymmetric LP/CVaR/Annealed Dense Rewards + GAE
            rollout = self._collect_rollout(
                env,
                self.main_policy,
                num_steps=self.config.rollout_steps,
                shaper=self.reward_shaper,
                seed_base=self.config.base_seed + it * 10_000,
                collect_high_regret=True,
            )
            total_env_steps += int(rollout["total_samples"])
            ep_places = rollout["completed_placements"]
            total_episodes += len(ep_places)

            # Update league PFSP EMAs, Elo & Challenger LP
            if ep_places:
                sub_plan = LobbyMixPlan(
                    num_envs=len(ep_places),
                    seat_profiles_per_env=[
                        lobby_plan.seat_profiles_per_env[idx]
                        for idx in rollout["completed_env_indices"]
                    ],
                    neural_models=lobby_plan.neural_models,
                    seat_assignments=[
                        lobby_plan.seat_assignments[idx]
                        for idx in rollout["completed_env_indices"]
                    ],
                    seat_entry_ids=[
                        lobby_plan.seat_entry_ids[idx]
                        for idx in rollout["completed_env_indices"]
                    ],
                    role_counts=lobby_plan.role_counts,
                )
                self.league.record_match_results(ep_places, sub_plan, actor_entry=self.league.main_entry)

            # 3. PPO-Clip + KL-to-BC gradient update (honors explicit generation KL schedule)
            eff_kl_coef = max(0.0, float(self.config.kl_coef))
            ppo_metrics = self._run_ppo_epochs(
                self.main_policy,
                rollout,
                ref_policy=self.bc_ref_policy,
                lr=lr_now,
                kl_coef=eff_kl_coef,
                seed=self.config.base_seed + it * 73,
            )

            # 4. Counterfactual High-Regret resampling update (gated by config flag)
            hr_metrics: Optional[dict[str, float]] = None
            if bool(self.config.enable_high_regret_updates):
                hr_metrics = self._run_high_regret_counterfactual_update(
                    lr=lr_now,
                    seed=self.config.base_seed + it * 911,
                )

            # 5. Periodic Main Exploiter training burst
            exploiter_metrics: Optional[dict[str, Any]] = None
            if (
                self.config.exploiter_train_interval > 0
                and it % self.config.exploiter_train_interval == 0
            ):
                exploiter_metrics = self._train_exploiter_burst(env, it, lr_now)

            # 6. Periodic Past Checkpoint snapshot into League
            if self.config.snapshot_interval > 0 and it % self.config.snapshot_interval == 0:
                self.league.register_past_checkpoint(
                    self.main_policy,
                    entry_id=f"past_{output_model_id}_it{it}",
                    step=self.main_policy.step_count,
                )

            # 7. Periodic deterministic evaluation on matched seeds + best trained checkpoint tracking
            eval_res: Optional[dict[str, Any]] = None
            if (
                self.config.eval_interval > 0
                and effective_eval_games > 0
                and (it % self.config.eval_interval == 0 or it == n_iters)
            ):
                eval_raw = evaluate_policy_on_vec_env(
                    self.main_policy,
                    self.data_dir,
                    num_games=effective_eval_games,
                    base_seed=eval_seed,
                    opponent_profiles=cal_profiles[:7] if cal_profiles else None,
                    batch_size=min(effective_eval_games, 32),
                    deterministic=True,
                    tft_py_mod=mod,
                )
                eval_res = {
                    "iteration": it,
                    **{k: v for k, v in eval_raw.items() if k != "placements"},
                }
                eval_history.append(eval_res)
                if bool(self.config.keep_best_eval) and can_snapshot:
                    cur_score = (float(eval_raw["mean_lp"]), -float(eval_raw["avg_placement"]))
                    if best_eval_score is None or cur_score > best_eval_score:
                        best_eval_score = cur_score
                        best_eval_weights = self.main_policy.export_weights_json()
                        best_eval_iter = it
                        best_eval_entry = eval_res
                        if checkpoint_path is not None and bool(self.config.save_best_eval_checkpoint):
                            best_p = _derive_best_eval_checkpoint_path(checkpoint_path)
                            saved_best = self.main_policy.save_checkpoint(
                                best_p,
                                extra_metadata={
                                    "stage": "league_ppo_best_eval",
                                    "target_model_id": output_model_id,
                                    "parent_model_id": prev_model_id,
                                    "selected_eval_iteration": it,
                                    "eval_metrics": eval_res,
                                    "fast_mode": bool(self.config.fast_mode),
                                    "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                                    "position_priors_sha256": self._position_priors_sha256,
                                },
                            )
                            best_eval_ckpt_path = str(saved_best)

            iter_rec: dict[str, Any] = {
                "iteration": it,
                "lr": round(lr_now, 7),
                "kl_coef": round(eff_kl_coef, 6),
                "env_steps": total_env_steps,
                "episodes_in_iter": len(ep_places),
                "mean_step_reward": round(float(rollout["mean_reward"]), 6),
                "dense_anneal_factor": round(self.reward_shaper.dense_anneal_factor(), 6),
                "high_regret_added": int(rollout["high_regret_added"]),
                "lobby_role_counts": dict(lobby_plan.role_counts),
                "action_summary": dict(rollout.get("action_summary", {})),
                "ppo": ppo_metrics,
                "high_regret_update": hr_metrics,
                "exploiter_update": exploiter_metrics,
                "main_elo": round(self.league.main_entry.elo, 3),
                "main_lp": round(self.league.main_entry.challenger_lp, 3),
                "step_count": int(getattr(self.main_policy, "step_count", 0)),
            }
            if eval_res is not None:
                iter_rec["eval"] = eval_res
            iteration_history.append(iter_rec)
            _append_jsonl_event(
                self.config.telemetry_log_path,
                {
                    "event": "ppo_iter",
                    "timestamp_utc": utc_now_iso(),
                    "model_id": output_model_id,
                    "parent_id": prev_model_id,
                    "fast_mode": bool(self.config.fast_mode),
                    "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                    "position_priors_sha256": self._position_priors_sha256,
                    **iter_rec,
                },
            )

        # Restore best matched-seed trained validation checkpoint whenever final iteration was not best
        restored_best = False
        if bool(self.config.keep_best_eval) and best_eval_weights is not None and eval_history:
            last_ev = eval_history[-1]
            last_iter = int(last_ev.get("iteration", -1))
            if best_eval_iter != last_iter and (best_eval_iter >= 1 or bool(self.config.allow_iter0_rollback)):
                self.main_policy.load_weights_json(best_eval_weights)
                restored_best = True

        prev_id = prev_model_id
        if output_model_id and output_model_id != prev_id:
            self.main_policy.parent_id = prev_id
            self.main_policy.model_id = output_model_id
            self.league.set_main_policy(self.main_policy)

        end_weights_json: Optional[str] = (
            self.main_policy.export_weights_json() if can_snapshot else None
        )
        weight_l2_delta = _weights_json_l2_delta(start_weights_json, end_weights_json)
        step_count_end = int(getattr(self.main_policy, "step_count", 0))
        min_episodes_per_iter = min(
            (int(rec.get("episodes_in_iter", 0)) for rec in iteration_history),
            default=0,
        )
        opp_provenance = dict(getattr(self.league, "opponent_pool_provenance", {}))

        if best_eval_entry is None:
            if best_eval_iter == 0 and initial_eval_res is not None:
                best_eval_entry = initial_eval_res
            else:
                for e_item in eval_history:
                    if int(e_item.get("iteration", -1)) == best_eval_iter:
                        best_eval_entry = e_item
                        break

        final_metrics: dict[str, Any] = {
            "total_env_steps": total_env_steps,
            "total_episodes": total_episodes,
            "min_episodes_per_iter": min_episodes_per_iter,
            "step_count_start": step_count_start,
            "step_count_end": step_count_end,
            "weight_l2_delta_from_start": weight_l2_delta,
            "fast_mode": bool(self.config.fast_mode),
            "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
            "position_priors_sha256": self._position_priors_sha256,
            "opponent_pool_provenance": opp_provenance,
            "last_ppo": iteration_history[-1]["ppo"] if iteration_history else {},
            "cvar_summary": self.reward_shaper.cvar_summary(),
            "main_elo": round(self.league.main_entry.elo, 3),
            "main_challenger_lp": round(self.league.main_entry.challenger_lp, 3),
            "initial_eval": initial_eval_res,
            "latest_eval": eval_history[-1] if eval_history else None,
            "selected_eval": best_eval_entry if best_eval_entry is not None else (eval_history[-1] if eval_history else None),
            "selected_eval_iteration": best_eval_iter,
            "restored_best_eval": restored_best,
            "best_eval_checkpoint_path": best_eval_ckpt_path,
        }
        self.main_policy.update_eval_metrics(final_metrics)

        saved_ckpt: Optional[str] = None
        if checkpoint_path is not None:
            ckpt_extra = {
                "stage": "league_ppo",
                "fast_mode": bool(self.config.fast_mode),
                "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                "position_priors_path": self._position_priors_path,
                "position_priors_sha256": self._position_priors_sha256,
                "opponent_pool_provenance": opp_provenance,
                "weight_l2_delta_from_start": weight_l2_delta,
                "step_count_start": step_count_start,
                "step_count_end": step_count_end,
                "min_episodes_per_iter": min_episodes_per_iter,
                "selected_eval_iteration": best_eval_iter,
                "ppo_config": self.config.to_dict(),
                "cvar_summary": self.reward_shaper.cvar_summary(),
                "league_elo": round(self.league.main_entry.elo, 3),
            }
            saved = self.main_policy.save_checkpoint(
                checkpoint_path,
                extra_metadata=ckpt_extra,
            )
            saved_ckpt = str(saved)
            if (
                bool(self.config.save_best_eval_checkpoint)
                and best_eval_iter >= 1
                and best_eval_weights is not None
            ):
                best_p = _derive_best_eval_checkpoint_path(checkpoint_path)
                saved_best_final = self.main_policy.save_checkpoint(
                    best_p,
                    extra_metadata={
                        **ckpt_extra,
                        "stage": "league_ppo_best_eval",
                        "eval_metrics": best_eval_entry,
                    },
                )
                best_eval_ckpt_path = str(saved_best_final)
                final_metrics["best_eval_checkpoint_path"] = best_eval_ckpt_path

        report = PpoTrainingReport(
            model_id=self.main_policy.model_id,
            parent_id=self.main_policy.parent_id,
            patch=self.main_policy.patch,
            vocab_hash=self.main_policy.vocab_hash,
            iterations_completed=n_iters,
            total_env_steps=total_env_steps,
            total_episodes_completed=total_episodes,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            checkpoint_path=saved_ckpt,
            final_metrics=final_metrics,
            iteration_history=iteration_history,
            eval_history=eval_history,
            cvar_summary=self.reward_shaper.cvar_summary(),
            high_regret_summary=self.league.high_regret_buffer.summary(),
            league_snapshot=self.league.snapshot_state(),
            best_eval_checkpoint_path=best_eval_ckpt_path,
            best_eval_metrics=best_eval_entry,
            weight_l2_delta_from_start=weight_l2_delta,
            step_count_start=step_count_start,
            step_count_end=step_count_end,
            min_episodes_per_iter=min_episodes_per_iter,
            fast_mode=bool(self.config.fast_mode),
            g5_calibrated_config_sha256=self._g5_calibrated_config_sha256,
            position_priors_sha256=self._position_priors_sha256,
            opponent_pool_provenance=opp_provenance,
        )

        _append_jsonl_event(
            self.config.telemetry_log_path,
            {
                "event": "ppo_complete",
                "timestamp_utc": utc_now_iso(),
                "model_id": report.model_id,
                "parent_id": report.parent_id,
                "iterations_completed": report.iterations_completed,
                "total_env_steps": report.total_env_steps,
                "total_episodes_completed": report.total_episodes_completed,
                "min_episodes_per_iter": report.min_episodes_per_iter,
                "weight_l2_delta_from_start": report.weight_l2_delta_from_start,
                "step_count_start": report.step_count_start,
                "step_count_end": report.step_count_end,
                "selected_eval_iteration": best_eval_iter,
                "selected_eval": best_eval_entry,
                "checkpoint_path": saved_ckpt,
                "best_eval_checkpoint_path": best_eval_ckpt_path,
                "fast_mode": report.fast_mode,
                "g5_calibrated_config_sha256": report.g5_calibrated_config_sha256,
                "position_priors_sha256": report.position_priors_sha256,
                "elapsed_sec": report.elapsed_sec,
            },
        )

        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                json.dumps({"timestamp": utc_now_iso(), **report.to_dict()}, indent=2),
                encoding="utf-8",
            )

        return report


__all__ = [
    "LeaguePpoTrainer",
    "PpoConfig",
    "PpoTrainingReport",
    "evaluate_policy_on_vec_env",
    "run_paired_policy_comparison",
]
