"""Milestone M1 Zero-Training Baseline & Post-M1 Exit Gate Auditor (`s19_28m_live_v5`).

Audits:
  1. Frozen datapack SHA-256 zero-drift verification across `data/s19_live_v5`,
     `data/s19_live`, and `data/s19_19.1b`.
  2. Zero-training hot-migrated `v4 -> s19_live_v5` (`vocab_hash = 68bc3459bf9e5c35`,
     `29,054,670` params) item-budget parity on `Stratified-0xFE`:
       - `3-2 / 4-2 / 5-1` total completed-item equivalents (`3.4 / 5.8 / 8.5 ± 0.4`)
       - `4-2 / 4-5` self-vs-opponent completed-item delta (`<= ±0.4`)
  3. Post-M1 Full Gate Evaluation (`Stratified-0xFE` 256 games + `Raw-MetaTFT-0xFE` 128 games,
     `use_swap_guard = False`, `deterministic = True`):
       - `avg_placement <= 4.65`, `top4_rate >= 45.0%`, `eighth_rate <= 18.0%`
       - `4-5` board health: `mean_star >= 1.52` (and `> 3-5 mean_star`),
         `cost45_2star >= 0.65`, `max_trait_count >= 3.65`, `component_items <= 0.40`
       - `4-2` low-HP (`< 45 HP`) remaining gold & bench congestion observation
       - Micro-tactics audit & 3-choice augment selection audit.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

REPO_ROOT = Path(r"E:\TFT")
for _p in (REPO_ROOT / "python", REPO_ROOT / "crates" / "tft-py" / "python"):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

import numpy as np
import torch

from autotft_flywheel.micro_tactics_audit import audit_policy_micro_tactics
from autotft_rl.gpu_model import (
    ACTION_MASK_LEN,
    MIN_FULL_SCALE_PARAMS,
    NUM_TOKENS,
    TOKEN_DIM,
    GpuEntityTransformerPolicy,
)
from autotft_rl.gpu_trainer import (
    TRUTH_LABELS_DEFAULT,
    _read_vec_env_initial_views,
    import_tft_py,
    utc_now_iso,
)

V5_DATA_DIR = REPO_ROOT / "data" / "s19_live_v5"
LIVE_DATA_DIR = REPO_ROOT / "data" / "s19_live"
OLD_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"

V5_RUN_DIR = REPO_ROOT / "data" / "m5_artifacts" / "gpu_train" / "runs" / "s19_28m_live_v5"
V4_RUN_DIR = REPO_ROOT / "data" / "m5_artifacts" / "gpu_train" / "runs" / "s19_28m_live_v4"

V4_RETAINED_CKPT = (
    V4_RUN_DIR / "checkpoints" / "TFT-GPU-28M-S19LIVE-s4_dual_cohort_live_RETAINED.pt"
)
V5_INIT_CKPT = V5_RUN_DIR / "checkpoints" / "v4_hot_migrated_s19_live_v5_init.pt"
M1_CKPT = V5_RUN_DIR / "checkpoints" / "ckpt_m1_phase_a_plus.pt"

PEER_V5_DIR = V5_RUN_DIR / "peer_pools_v5"
STRATIFIED_VAL_POOL = PEER_V5_DIR / "stratified_diamond_plus_val_pool.json"
RAW_VAL_POOL = PEER_V5_DIR / "raw_diamond_plus_val_pool.json"
CAL_RUST_MIX_V5 = (
    REPO_ROOT
    / "data"
    / "m5_artifacts"
    / "real_train"
    / "opponent_pools"
    / "reality_calibrated_rust_mix_v5.json"
)

CHALLENGER_LP_TABLE = {1: 35.0, 2: 25.0, 3: 18.0, 4: 10.0, 5: -12.0, 6: -25.0, 7: -45.0, 8: -80.0}
ACTION_NAMES = {
    0: "BuyShop",
    1: "RefreshShop",
    2: "BuyXp",
    3: "PickModalChoice",
    4: "ToggleShopLock",
    5: "SellSlot",
    6: "MoveOrSwapUnit",
    7: "ApplyItemOrConsumable",
    8: "CollectLootOrb",
    9: "EndPrepPhase",
}


def load_v5_sim_config_overrides_json() -> str:
    cfg_path = V5_DATA_DIR / "g5_calibrated_config.json"
    assert cfg_path.is_file(), f"Missing v5 calibrated config: {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["latent_team_power_sigma"] = 0.0
    cfg["latent_unit_power_sigma"] = 0.0
    return json.dumps(cfg, separators=(",", ":"), sort_keys=True)


def verify_frozen_datapacks_zero_drift(*, refresh_legacy_snapshot: bool = False) -> dict[str, Any]:
    """Verifies 0-byte SHA-256 drift on locked `s19_live_v5` (and run-local pre/post snapshot of `s19_live` / `s19_19.1b`)."""
    lock_path = V5_DATA_DIR / "datapack_sha256_lock.json"
    assert lock_path.is_file(), f"Missing v5 lock file: {lock_path}"
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_data.get("vocab_hash") == "68bc3459bf9e5c35", (
        f"Unexpected v5 lock vocab_hash: {lock_data.get('vocab_hash')}"
    )

    v5_drifts: list[str] = []
    v5_checked = 0
    for entry in lock_data.get("files", []):
        rel = entry["relative_path"]
        fp = V5_DATA_DIR / rel
        if not fp.is_file():
            v5_drifts.append(f"MISSING:{rel}")
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest().upper()
        expected = str(entry["sha256"]).upper()
        v5_checked += 1
        if actual != expected:
            v5_drifts.append(f"{rel}: expected={expected} actual={actual}")

    legacy_snap_path = V5_RUN_DIR / "legacy_datapacks_sha256_snapshot.json"
    current_legacy: dict[str, str] = {}
    for ldir in (LIVE_DATA_DIR, OLD_DATA_DIR):
        if ldir.is_dir():
            for fp in sorted(ldir.iterdir()):
                if fp.is_file():
                    current_legacy[str(fp)] = hashlib.sha256(fp.read_bytes()).hexdigest().upper()

    legacy_drifts: list[str] = []
    if refresh_legacy_snapshot or not legacy_snap_path.is_file():
        V5_RUN_DIR.mkdir(parents=True, exist_ok=True)
        legacy_snap_path.write_text(json.dumps(current_legacy, indent=2), encoding="utf-8")
        legacy_checked = len(current_legacy)
    else:
        expected_map = json.loads(legacy_snap_path.read_text(encoding="utf-8"))
        legacy_checked = len(expected_map)
        for fp_str, exp_h in expected_map.items():
            act_h = current_legacy.get(fp_str)
            if act_h != exp_h:
                legacy_drifts.append(f"{fp_str}: expected={exp_h} actual={act_h}")

    if v5_drifts or legacy_drifts:
        raise RuntimeError(
            f"Frozen datapack SHA-256 drift detected! v5={v5_drifts}, legacy={legacy_drifts}"
        )
    return {
        "immutable": True,
        "v5_vocab_hash": "68bc3459bf9e5c35",
        "v5_files_checked": v5_checked,
        "legacy_files_checked": legacy_checked,
        "v5_drifts": v5_drifts,
        "legacy_drifts": legacy_drifts,
    }


def load_or_create_v5_hot_migrated_init(
    device: str = "cuda",
    *,
    force_remigrate: bool = False,
) -> tuple[GpuEntityTransformerPolicy, dict[str, Any]]:
    (V5_RUN_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    if V5_INIT_CKPT.is_file() and not force_remigrate:
        pol = GpuEntityTransformerPolicy.load_checkpoint(
            V5_INIT_CKPT, data_dir=V5_DATA_DIR, device=device
        )
        pol.net.eval()
        assert pol.vocab_hash == "68bc3459bf9e5c35", f"Expected v5 hash, got {pol.vocab_hash}"
        return pol, {"reused_from_disk": True, "path": str(V5_INIT_CKPT)}

    assert V4_RETAINED_CKPT.is_file(), f"Missing v4 retained checkpoint: {V4_RETAINED_CKPT}"
    pol = GpuEntityTransformerPolicy.load_checkpoint(V4_RETAINED_CKPT, device=device)
    assert pol.param_count >= MIN_FULL_SCALE_PARAMS
    mig = pol.hot_migrate_patch(
        V5_DATA_DIR,
        stat_shift_scale=1.0,
        new_model_id="TFT-GPU-28M-S19LIVE-V5-INIT",
    )
    pol.parent_id = "TFT-GPU-28M-S19LIVE-s4_dual_cohort_live"
    assert pol.vocab_hash == "68bc3459bf9e5c35", f"Expected v5 hash, got {pol.vocab_hash}"
    pol.net.eval()
    pol.save_checkpoint(
        V5_INIT_CKPT,
        extra_metadata={
            "source_v4_ckpt": str(V4_RETAINED_CKPT),
            "hot_migration": mig,
            "truth_labels": TRUTH_LABELS_DEFAULT,
        },
    )
    return pol, mig


def trace_policy_on_pool(
    policy: GpuEntityTransformerPolicy,
    pool_path: Path,
    *,
    num_games: int = 256,
    base_seed: int = 500_000,
    batch_size: int = 64,
    seat_mask: int = 0xFE,
) -> dict[str, Any]:
    """Traces unguarded (`use_swap_guard=False`) deterministic games with round-by-round board & item telemetry."""
    t0 = time.perf_counter()
    tft_py = import_tft_py()
    sim_cfg_json = load_v5_sim_config_overrides_json()

    champs_meta = {
        c["id"]: c for c in json.loads((V5_DATA_DIR / "champions.json").read_text(encoding="utf-8"))
    }
    items_raw = json.loads((V5_DATA_DIR / "items.json").read_text(encoding="utf-8"))
    items_list = items_raw if isinstance(items_raw, list) else items_raw.get("items", [])
    items_meta = {it["id"]: it for it in items_list if isinstance(it, dict) and it.get("id")}
    traits_meta = {
        t["id"]: sorted(bp["min_units"] for bp in t.get("breakpoints", []))
        for t in json.loads((V5_DATA_DIR / "traits_and_augments.json").read_text(encoding="utf-8")).get(
            "traits", []
        )
    }

    def summarize_units(units: list[dict[str, Any]], active_traits_map: dict[str, Any]) -> dict[str, float]:
        if not units:
            return {
                "n_units": 0.0,
                "mean_star": 0.0,
                "star2_plus": 0.0,
                "star3": 0.0,
                "cost45": 0.0,
                "cost45_2star": 0.0,
                "board_value_gold": 0.0,
                "completed_items": 0.0,
                "component_items": 0.0,
                "board_completed_equiv": 0.0,
                "active_breakpoints": 0.0,
                "max_trait_count": 0.0,
            }
        stars = [int(u["star"]) for u in units]
        costs = [int(champs_meta.get(u["champion_id"], {}).get("cost", 1)) for u in units]
        copy_mult = [1 if s == 1 else (3 if s == 2 else 9) for s in stars]
        bval = sum(c * m for c, m in zip(costs, copy_mult))
        comp_it = 0
        part_it = 0
        for u in units:
            for iid in u.get("items", []):
                cat = items_meta.get(iid, {}).get("category", "Completed")
                if cat == "Component":
                    part_it += 1
                elif cat != "Consumable":
                    comp_it += 1
        active_bps = 0
        max_tc = 0
        for tid, cnt in (active_traits_map or {}).items():
            bps = traits_meta.get(tid, [])
            tier = sum(1 for b in bps if int(cnt) >= b)
            if tier > 0:
                active_bps += 1
                max_tc = max(max_tc, int(cnt))
        return {
            "n_units": float(len(units)),
            "mean_star": float(np.mean(stars)),
            "star2_plus": float(sum(1 for s in stars if s >= 2)),
            "star3": float(sum(1 for s in stars if s >= 3)),
            "cost45": float(sum(1 for c in costs if c >= 4)),
            "cost45_2star": float(sum(1 for c, s in zip(costs, stars) if c >= 4 and s >= 2)),
            "board_value_gold": float(bval),
            "completed_items": float(comp_it),
            "component_items": float(part_it),
            "board_completed_equiv": float(comp_it) + 0.5 * float(part_it),
            "active_breakpoints": float(active_bps),
            "max_trait_count": float(max_tc),
        }

    key_rounds = {"2-1", "2-5", "3-2", "3-5", "4-2", "4-5", "5-1", "5-5"}
    self_snaps: dict[str, list[dict[str, float]]] = defaultdict(list)
    opp_snaps: dict[str, list[dict[str, float]]] = defaultdict(list)
    low_hp_4_2_gold: list[float] = []
    low_hp_4_2_bench: list[float] = []

    all_places: list[int] = []
    act_counts: Counter = Counter()
    move_total = 0
    intra_board_moves = 0
    pvp_wins_by_stage: Counter = Counter()
    pvp_total_by_stage: Counter = Counter()

    policy.net.eval()
    for off in range(0, int(num_games), int(batch_size)):
        n = min(int(batch_size), int(num_games) - off)
        seed_here = int(base_seed) + off
        env = tft_py.VecMacroEnv(str(V5_DATA_DIR), num_envs=n, base_seed=seed_here, auto_reset=False)
        env.set_sim_config_overrides(sim_cfg_json)
        env.set_human_peer_pool(str(pool_path), int(seat_mask))

        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=True)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=True)
        obs_np, mask_np = obs_pin.numpy(), mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_vec_env_initial_views(env, obs_np, mask_np)

        finished = [False] * n
        chunk_places = [8] * n
        streak = [0] * n
        prev_hp = [100] * n
        prev_sr = [""] * n

        for step_i in range(1500):
            if all(finished):
                break
            out = policy.select_action_batch_tensors(
                obs_pin, mask_pin, deterministic=True, seed=seed_here + step_i
            )
            raw_acts = out["actions"].tolist()

            acts: list[tuple[int, int, int]] = []
            about_to_end = [False] * n
            for i in range(n):
                if finished[i]:
                    acts.append((9, 0, 0))
                    continue
                a = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                if a[0] == 9:
                    streak[i] = 0
                    about_to_end[i] = True
                else:
                    streak[i] += 1
                    if streak[i] >= 48 and mask_np[i, 9] == 1:
                        a = (9, 0, 0)
                        streak[i] = 0
                        about_to_end[i] = True
                act_counts[a[0]] += 1
                if a[0] == 6:
                    move_total += 1
                    if a[1] < 28 and a[2] < 28:
                        intra_board_moves += 1
                acts.append(a)

                if about_to_end[i]:
                    pv = json.loads(env.get_player_view_json(i))
                    sr = str(pv["stage_round"])
                    prev_hp[i] = int(pv["hp"])
                    prev_sr[i] = sr
                    if sr in key_rounds:
                        s_sum = summarize_units(pv["board"], pv["active_traits"])
                        inv_comp = 0
                        inv_part = 0
                        for it in pv.get("items") or []:
                            if it.get("is_consumable"):
                                continue
                            cat = items_meta.get(it["item_id"], {}).get("category", "Completed")
                            if cat == "Component":
                                inv_part += 1
                            elif cat != "Consumable":
                                inv_comp += 1
                        bench_comp = 0
                        bench_part = 0
                        for bu in pv.get("bench") or []:
                            for iid in bu.get("items") or []:
                                cat = items_meta.get(iid, {}).get("category", "Completed")
                                if cat == "Component":
                                    bench_part += 1
                                elif cat != "Consumable":
                                    bench_comp += 1

                        orb_equiv = 0.0
                        for orb in pv.get("loot_orbs") or []:
                            kind = str(orb.get("reward_kind") or "")
                            if kind == "component":
                                orb_equiv += 0.5
                            elif kind in ("completed", "emblem", "artifact"):
                                orb_equiv += 1.0

                        tot_equiv = (
                            s_sum["completed_items"]
                            + float(inv_comp + bench_comp)
                            + 0.5 * (s_sum["component_items"] + float(inv_part + bench_part))
                            + orb_equiv
                        )
                        s_sum["hp"] = float(pv["hp"])
                        s_sum["level"] = float(pv["level"])
                        s_sum["gold"] = float(pv["gold"])
                        s_sum["bench_count"] = float(len(pv.get("bench") or []))
                        s_sum["inv_completed"] = float(inv_comp)
                        s_sum["inv_components"] = float(inv_part)
                        s_sum["bench_completed"] = float(bench_comp)
                        s_sum["bench_components"] = float(bench_part)
                        s_sum["uncollected_orb_equiv"] = float(orb_equiv)
                        s_sum["total_completed_equiv"] = float(tot_equiv)
                        self_snaps[sr].append(s_sum)

                        if sr == "4-2" and int(pv["hp"]) < 45:
                            low_hp_4_2_gold.append(float(pv["gold"]))
                            low_hp_4_2_bench.append(float(len(pv.get("bench") or [])))

                        for opp in pv.get("opponents") or []:
                            if opp.get("alive"):
                                o_sum = summarize_units(opp.get("units") or [], opp.get("active_traits") or {})
                                o_sum["hp"] = float(opp["hp"])
                                o_sum["level"] = float(opp["level"])
                                o_sum["total_completed_equiv"] = o_sum["board_completed_equiv"]
                                opp_snaps[sr].append(o_sum)

            env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
            for i in range(n):
                if about_to_end[i]:
                    sr = prev_sr[i]
                    st = int(sr.split("-")[0]) if "-" in sr else 0
                    rn = int(sr.split("-")[1]) if "-" in sr else 0
                    is_pvp = st >= 2 and rn not in (4, 7)
                    if done_np[i] != 0:
                        if not finished[i]:
                            finished[i] = True
                            chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                        if is_pvp:
                            pvp_total_by_stage[st] += 1
                            if chunk_places[i] == 1:
                                pvp_wins_by_stage[st] += 1
                    else:
                        pv_after = json.loads(env.get_player_view_json(i))
                        if is_pvp:
                            pvp_total_by_stage[st] += 1
                            if int(pv_after["hp"]) >= prev_hp[i]:
                                pvp_wins_by_stage[st] += 1

        all_places.extend(chunk_places)

    def agg_rows(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        keys = rows[0].keys()
        return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}

    round_comp: dict[str, Any] = {}
    item_deltas: dict[str, float] = {}
    for sr in sorted(key_rounds):
        s_agg = agg_rows(self_snaps[sr])
        o_agg = agg_rows(opp_snaps[sr])
        delta = round(
            float(s_agg.get("total_completed_equiv", 0.0))
            - float(o_agg.get("total_completed_equiv", 0.0)),
            4,
        )
        if self_snaps[sr] and opp_snaps[sr]:
            item_deltas[sr] = delta
        round_comp[sr] = {
            "n_alive_self": len(self_snaps[sr]),
            "self": s_agg,
            "opponents": o_agg,
            "self_minus_opp_completed_equiv": delta,
        }

    tot_acts = max(1, sum(act_counts.values()))
    lps = [CHALLENGER_LP_TABLE.get(p, -80.0) for p in all_places]
    return {
        "pool_path": str(pool_path),
        "num_games": int(num_games),
        "base_seed": int(base_seed),
        "seat_mask": f"0x{seat_mask:02X}",
        "use_swap_guard": False,
        "deterministic": True,
        "avg_placement": round(float(np.mean(all_places)), 4),
        "top4_rate": round(sum(1 for p in all_places if p <= 4) / len(all_places), 4),
        "first_rate": round(sum(1 for p in all_places if p == 1) / len(all_places), 4),
        "eighth_rate": round(sum(1 for p in all_places if p == 8) / len(all_places), 4),
        "mean_challenger_lp": round(float(np.mean(lps)), 4),
        "placement_hist": {str(k): int(v) for k, v in sorted(Counter(all_places).items())},
        "placements": all_places,
        "action_dist": {
            ACTION_NAMES.get(k, str(k)): round(v / tot_acts, 4) for k, v in sorted(act_counts.items())
        },
        "intra_board_shuffle_fraction": round(intra_board_moves / max(1, move_total), 4),
        "pvp_win_rate_by_stage": {
            str(st): round(pvp_wins_by_stage[st] / max(1, pvp_total_by_stage[st]), 4)
            for st in sorted(pvp_total_by_stage.keys())
        },
        "low_hp_4_2_observation": {
            "count_hp_lt_45": len(low_hp_4_2_gold),
            "mean_gold": round(float(np.mean(low_hp_4_2_gold)), 3) if low_hp_4_2_gold else 0.0,
            "mean_bench_count": round(float(np.mean(low_hp_4_2_bench)), 3) if low_hp_4_2_bench else 0.0,
        },
        "self_minus_opp_completed_equiv_by_round": item_deltas,
        "round_comparison": round_comp,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def evaluate_m1_exit_gates(
    strat_256: dict[str, Any],
    zero_train_strat: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    rc = strat_256["round_comparison"]
    s_3_5 = (rc.get("3-5") or {}).get("self") or {}
    s_4_5 = (rc.get("4-5") or {}).get("self") or {}

    mean_star_3_5 = float(s_3_5.get("mean_star", 0.0))
    mean_star_4_5 = float(s_4_5.get("mean_star", 0.0))
    cost45_2star_4_5 = float(s_4_5.get("cost45_2star", 0.0))
    max_trait_4_5 = float(s_4_5.get("max_trait_count", 0.0))
    comp_items_4_5 = float(s_4_5.get("component_items", 99.0))

    zt_ok = True
    zt_deltas = {}
    if zero_train_strat is not None:
        zt_deltas = zero_train_strat.get("self_minus_opp_completed_equiv_by_round") or {}
        d42 = abs(float(zt_deltas.get("4-2", 9.9)))
        d45 = abs(float(zt_deltas.get("4-5", 9.9)))
        zt_ok = (d42 <= 0.40) and (d45 <= 0.40)

    checks = {
        "zero_train_item_delta_4_2_and_4_5_within_0_4": bool(zt_ok),
        "stratified_0xFE_256_avg_placement_le_4_65": float(strat_256["avg_placement"]) <= 4.65,
        "stratified_0xFE_256_top4_rate_ge_45pct": float(strat_256["top4_rate"]) >= 0.45,
        "stratified_0xFE_256_eighth_rate_le_18pct": float(strat_256["eighth_rate"]) <= 0.18,
        "board_4_5_mean_star_ge_1_52": mean_star_4_5 >= 1.52,
        "board_4_5_mean_star_gt_3_5": mean_star_4_5 > mean_star_3_5,
        "board_4_5_cost45_2star_ge_0_65": cost45_2star_4_5 >= 0.65,
        "board_4_5_max_trait_count_ge_3_65": max_trait_4_5 >= 3.65,
        "board_4_5_component_items_le_0_40": comp_items_4_5 <= 0.40,
    }
    return {
        "all_m1_gates_passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "zero_train_item_deltas": zt_deltas,
            "avg_placement": strat_256["avg_placement"],
            "top4_rate": strat_256["top4_rate"],
            "eighth_rate": strat_256["eighth_rate"],
            "mean_challenger_lp": strat_256["mean_challenger_lp"],
            "mean_star_3_5": mean_star_3_5,
            "mean_star_4_5": mean_star_4_5,
            "cost45_2star_4_5": cost45_2star_4_5,
            "max_trait_count_4_5": max_trait_4_5,
            "component_items_4_5": comp_items_4_5,
            "post_m1_item_delta_4_2": (rc.get("4-2") or {}).get("self_minus_opp_completed_equiv"),
            "post_m1_item_delta_4_5": (rc.get("4-5") or {}).get("self_minus_opp_completed_equiv"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit M1 Zero-Training Baseline or M1 Candidate.")
    ap.add_argument("--mode", choices=("zero_train", "m1_gate"), default="zero_train")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--raw-games", type=int, default=128)
    ap.add_argument("--force-remigrate", action="store_true")
    args = ap.parse_args()

    (V5_RUN_DIR / "reports").mkdir(parents=True, exist_ok=True)
    imm = verify_frozen_datapacks_zero_drift(refresh_legacy_snapshot=True)
    print(f"[{utc_now_iso()}] Frozen datapacks verified: {imm}", flush=True)

    if args.mode == "zero_train":
        pol, mig = load_or_create_v5_hot_migrated_init(
            device="cuda", force_remigrate=args.force_remigrate
        )
        print(
            f"[{utc_now_iso()}] Hot-migrated v4 -> v5: params={pol.param_count:,}, "
            f"vocab_hash={pol.vocab_hash}, patch={pol.patch}",
            flush=True,
        )
        strat = trace_policy_on_pool(
            pol, STRATIFIED_VAL_POOL, num_games=args.games, base_seed=500_000, batch_size=64
        )
        raw = trace_policy_on_pool(
            pol, RAW_VAL_POOL, num_games=min(64, args.raw_games), base_seed=600_000, batch_size=64
        )
        out = {
            "timestamp_utc": utc_now_iso(),
            "mode": "zero_train_v4_on_s19_live_v5",
            "init_ckpt": str(V5_INIT_CKPT),
            "param_count": pol.param_count,
            "vocab_hash": pol.vocab_hash,
            "patch": pol.patch,
            "hot_migration": mig,
            "datapack_immutability": imm,
            "stratified_0xFE": {k: v for k, v in strat.items() if k != "placements"},
            "raw_metatft_0xFE": {k: v for k, v in raw.items() if k != "placements"},
        }
        out_path = V5_RUN_DIR / "reports" / "m1_zero_training_baseline.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{utc_now_iso()}] Zero-train Stratified-0xFE ({args.games}g): "
              f"avg={strat['avg_placement']:.4f}, top4={strat['top4_rate']:.2%}, "
              f"8th={strat['eighth_rate']:.2%}", flush=True)
        for sr in ("3-2", "3-5", "4-2", "4-5", "5-1"):
            rc_sr = strat["round_comparison"].get(sr, {})
            s_eq = (rc_sr.get("self") or {}).get("total_completed_equiv", 0.0)
            o_eq = (rc_sr.get("opponents") or {}).get("total_completed_equiv", 0.0)
            dl = rc_sr.get("self_minus_opp_completed_equiv", 0.0)
            print(
                f"  [{sr}] n_alive={rc_sr.get('n_alive_self', 0)} | "
                f"self_equiv={s_eq:.3f} vs opp_equiv={o_eq:.3f} (delta={dl:+.3f})",
                flush=True,
            )
        print(f"Saved -> {out_path}", flush=True)
    else:
        ckpt_path = Path(args.ckpt) if args.ckpt else M1_CKPT
        assert ckpt_path.is_file(), f"Missing M1 checkpoint: {ckpt_path}"
        pol = GpuEntityTransformerPolicy.load_checkpoint(
            ckpt_path, data_dir=V5_DATA_DIR, device="cuda"
        )
        pol.net.eval()
        assert pol.vocab_hash == "68bc3459bf9e5c35"
        assert pol.param_count >= MIN_FULL_SCALE_PARAMS

        zt_path = V5_RUN_DIR / "reports" / "m1_zero_training_baseline.json"
        zt_strat = (
            json.loads(zt_path.read_text(encoding="utf-8")).get("stratified_0xFE")
            if zt_path.is_file()
            else None
        )

        strat_256 = trace_policy_on_pool(
            pol, STRATIFIED_VAL_POOL, num_games=args.games, base_seed=500_000, batch_size=64
        )
        raw_128 = trace_policy_on_pool(
            pol, RAW_VAL_POOL, num_games=args.raw_games, base_seed=600_000, batch_size=64
        )
        micro = audit_policy_micro_tactics(
            pol,
            V5_DATA_DIR,
            num_games=32,
            base_seed=310_000,
            opponent_mix=CAL_RUST_MIX_V5,
            sim_config_overrides_json=load_v5_sim_config_overrides_json(),
        )
        imm_after = verify_frozen_datapacks_zero_drift()
        gate_verdict = evaluate_m1_exit_gates(strat_256, zero_train_strat=zt_strat)

        out = {
            "timestamp_utc": utc_now_iso(),
            "mode": "m1_exit_gate_audit",
            "checkpoint": str(ckpt_path),
            "param_count": pol.param_count,
            "vocab_hash": pol.vocab_hash,
            "patch": pol.patch,
            "gate_verdict": gate_verdict,
            "stratified_0xFE_256": {k: v for k, v in strat_256.items() if k != "placements"},
            "raw_metatft_0xFE_128": {k: v for k, v in raw_128.items() if k != "placements"},
            "micro_tactics_audit": micro,
            "datapack_immutability": imm_after,
        }
        out_path = V5_RUN_DIR / "reports" / "m1_exit_gate_report.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(gate_verdict, indent=2, ensure_ascii=False), flush=True)
        print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
