"""Real-Replay `SimConfig` Physics Switch & Continuous Parameter Optimizer.

Optimizes Rust simulator physics switches (all PLAN §10 9+ switches plus any
continuous physics knobs exposed in `SimConfigOverrides` by `tft-schema` / `@rust-sim`)
strictly on the Train split and validates on Val (NEVER touches Holdout Test).

Optimizes a proper-scoring + physics-alignment objective combining:
  - ROC-AUC, Brier score, and clipped LogLoss of pure Rust simulator win rates
  - Per-team `battle_stats` damage / shield / heal / blocked ratio fidelity
  - Agreed-defeat survivor count alignment (combating snowballing drift)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .g5_probes import default_sim_config_overrides
from .macro_g5_eval import (
    CombatSimResult,
    MacroCombatRecord,
    MacroSimRunner,
    assert_disjoint_splits,
    compute_battle_stats_alignment,
    compute_binary_classification_metrics,
    evaluate_predictions,
    load_benchmark_split,
)
from .research_memory import utc_now_iso

# ---------------------------------------------------------------------------
# Discrete Switch & Candidate Continuous Knob Spaces
# ---------------------------------------------------------------------------

DISCRETE_SWITCH_SPACE: list[tuple[str, list[Any]]] = [
    ("dt", [1.0 / 30.0, 1.0 / 60.0]),
    ("hitbox_tile_switch_progress", [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("stat_amp_scope", ["TotalIncludingBase", "BonusOnly"]),
    ("range_metric", ["EuclideanCircle", "HexSteps"]),
    ("scale_aa_on_as_change", [True, False]),
    ("cast_interrupts_windup", [False, True]),
    ("mana_on_attack_timing", ["OnAttackFire", "OnAttackHit"]),
    ("enable_mana_banking", [True, False]),
    ("vuln_mode", ["IndependentMultiplier", "AdditiveWithDmgAmp"]),
    ("true_takes_vulnerable", [True, False]),
    ("damage_flags.spell_true_dmg_takes_amp", [True, False]),
    ("damage_flags.item_proc_takes_amp", [False, True]),
    ("damage_flags.shred_applies_on_triggering_hit", [False, True]),
    ("damage_flags.mana_lock_ticks_while_stunned", [True, False]),
]

# Candidate continuous physics knobs — auto-filtered against actual `tft_py` schema support
CANDIDATE_CONTINUOUS_KNOBS: list[tuple[str, list[Any]]] = [
    ("base_move_sec_per_hex", [0.35, 0.45, 0.55, 0.60, 0.70]),
    ("tank_pre_mit_mana", [0.005, 0.01, 0.015, 0.02, 0.03]),
    ("tank_post_mit_mana", [0.015, 0.025, 0.03, 0.04, 0.05, 0.07]),
    ("non_tank_pre_mit_mana", [0.0, 0.005, 0.01, 0.015, 0.02]),
    ("non_tank_post_mit_mana", [0.0, 0.01, 0.02, 0.03, 0.04, 0.06]),
    ("global_mana_gain_mult", [0.75, 0.85, 0.92, 1.00, 1.08, 1.15, 1.25]),
    ("global_damage_mult", [0.85, 0.92, 1.00, 1.08, 1.15]),
    ("global_spell_damage_mult", [0.75, 0.85, 0.92, 1.00, 1.08, 1.15, 1.25]),
    ("global_shield_mult", [0.55, 0.70, 0.85, 1.00, 1.15]),
    ("global_heal_mult", [0.70, 0.85, 1.00, 1.15, 1.35]),
    ("min_spell_cast_lock_sec", [0.0, 0.25, 0.50, 0.75, 1.00]),
    ("require_target_in_range_for_spell", [False, True]),
    ("base_crit_mult", [1.30, 1.35, 1.40, 1.45, 1.50]),
    ("grievous_wounds_ratio", [0.25, 0.33, 0.40]),
    ("overtime_start_sec", [25.0, 30.0, 35.0]),
    # Physics-side latent augment / micro-RNG variance (eliminates overconfidence & raises G5 CI!)
    ("latent_team_power_sigma", [0.0, 0.06, 0.10, 0.14, 0.18, 0.22, 0.28]),
    ("latent_unit_power_sigma", [0.0, 0.05, 0.10, 0.15, 0.20]),
]


def _get_nested(cfg: Mapping[str, Any], path: str) -> Any:
    cur: Any = cfg
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _set_nested(cfg: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    parts = path.split(".")
    cur: dict[str, Any] = out
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    return out


def discover_supported_sim_config_knobs(
    runner: MacroSimRunner,
    sample_record: Optional[MacroCombatRecord] = None,
) -> tuple[dict[str, Any], list[tuple[str, list[float]]]]:
    """Inspects `tft_py.default_sim_config_json()` to discover all supported `SimConfigOverrides` knobs."""
    base_cfg = default_sim_config_overrides()
    supported_keys: set[str] = set()
    try:
        raw_default = json.loads(runner.backend.default_sim_config_json())
        if isinstance(raw_default, dict):
            supported_keys = set(raw_default.keys())
            # Merge any new default keys cleanly
            for k, v in raw_default.items():
                if k not in base_cfg and v is not None:
                    base_cfg[k] = v
    except Exception:
        supported_keys = set(base_cfg.keys())

    # Filter candidate continuous knobs: probe directly on sample_record (covers optional None fields too!)
    active_continuous: list[tuple[str, list[Any]]] = []
    for k, grid in CANDIDATE_CONTINUOUS_KNOBS:
        top_k = k.split(".")[0]
        if sample_record is not None:
            test_cfg = _set_nested(base_cfg, k, grid[0])
            res, _ = runner.simulate_records(
                [sample_record],
                num_runs=2,
                base_seed=1,
                config_overrides=test_cfg,
                allow_partial_items=True,
                use_cache=False,
            )
            sr = res.get(sample_record.combat_id)
            if sr is None or sr.status != "ok":
                continue
            active_continuous.append((k, grid))
        elif top_k in supported_keys:
            active_continuous.append((k, grid))

    return base_cfg, active_continuous


def _fit_1d_temperature(y: np.ndarray, p_raw: np.ndarray) -> tuple[float, float]:
    """Quick 1D temperature scaling on logit(p_raw) to evaluate rank+calibration potential."""
    p_c = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
    z = np.log(p_c / (1.0 - p_c))
    best_t = 1.0
    best_ll = float("inf")
    for t in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0):
        pc = 1.0 / (1.0 + np.exp(-np.clip(z / t, -30.0, 30.0)))
        pc = np.clip(pc, 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
        if ll < best_ll:
            best_ll = ll
            best_t = t
    return best_t, best_ll


def score_sim_config(
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    runner: MacroSimRunner,
    *,
    physics_weight: float = 0.08,
) -> dict[str, Any]:
    """Computes composite optimization loss (lower is better) combining accuracy/AUC/Brier/LogLoss & physics."""
    ys: list[float] = []
    ps: list[float] = []
    nrs: list[int] = []
    eval_recs: list[MacroCombatRecord] = []
    for rec in records:
        gt = rec.ground_truth_only
        sr = sim_results.get(rec.combat_id)
        if gt.y_blue is None or sr is None or sr.status != "ok":
            continue
        ys.append(float(gt.y_blue))
        ps.append(float(sr.blue_win_rate))
        nrs.append(int(sr.num_runs))
        eval_recs.append(rec)

    if not ys:
        return {"n": 0, "composite_loss": 999.0}

    y_arr = np.asarray(ys, dtype=np.float64)
    p_arr = np.asarray(ps, dtype=np.float64)
    metrics = compute_binary_classification_metrics(
        y_arr, p_arr, num_runs_arr=np.asarray(nrs, dtype=np.int32)
    )
    best_t, cal_ll = _fit_1d_temperature(y_arr, p_arr)

    bs = compute_battle_stats_alignment(eval_recs, sim_results, dp=runner.dp, alias_resolver=runner.alias_resolver)
    phys_pen = 0.0
    phys_terms: dict[str, float] = {}
    team_bs = bs.get("team_level", {})
    for k, w in (("total_dmg", 1.0), ("total_blocked", 0.6), ("shielded", 0.5), ("healed", 0.5)):
        ratio = (team_bs.get(k) or {}).get("total_sim_over_real")
        if ratio is not None and ratio > 1e-4:
            term = w * abs(math.log(max(0.05, min(20.0, float(ratio)))))
            phys_pen += term
            phys_terms[f"{k}_log_ratio_err"] = round(term, 4)

    hp_al = bs.get("hp_loss_and_survivor_alignment", {})
    s_sv = hp_al.get("agreed_loss_sim_survivors_mean")
    o_sv = hp_al.get("agreed_loss_obs_implied_survivors_mean")
    if s_sv is not None and o_sv is not None:
        sv_err = 0.25 * abs(float(s_sv) - float(o_sv))
        phys_pen += sv_err
        phys_terms["survivor_snowball_err"] = round(sv_err, 4)

    # Proper-scoring composite loss (lower is better)
    auc = float(metrics["roc_auc"])
    brier = float(metrics["brier"])
    acc = float(metrics["accuracy"])
    raw_ll = float(metrics["log_loss"])
    composite = (
        0.35 * cal_ll
        + 0.30 * (1.0 - auc)
        + 0.20 * brier
        + 0.15 * (1.0 - acc)
        + float(physics_weight) * phys_pen
    )

    return {
        "n": metrics["n"],
        "composite_loss": round(float(composite), 6),
        "accuracy": acc,
        "roc_auc": auc,
        "brier": brier,
        "raw_log_loss": raw_ll,
        "temp_cal_log_loss": round(cal_ll, 6),
        "best_temp": best_t,
        "g5_winner_ci": metrics["g5_winner_ci"],
        "physics_penalty": round(float(phys_pen), 5),
        "physics_terms": phys_terms,
        "agreed_loss_sim_survivors": s_sv,
        "agreed_loss_obs_implied_survivors": o_sv,
    }


def _stratified_subsample(
    records: Sequence[MacroCombatRecord],
    max_n: int,
    seed: int = 42,
) -> list[MacroCombatRecord]:
    if max_n <= 0 or len(records) <= max_n:
        return list(records)
    rng = random.Random(seed)
    by_stage: dict[int, list[MacroCombatRecord]] = {}
    for r in records:
        by_stage.setdefault(min(5, max(2, r.stage)), []).append(r)
    chosen: list[MacroCombatRecord] = []
    total = len(records)
    for st in sorted(by_stage.keys()):
        bucket = list(by_stage[st])
        rng.shuffle(bucket)
        k = max(1, int(round(max_n * len(bucket) / total)))
        chosen.extend(bucket[:k])
    rng.shuffle(chosen)
    return chosen[:max_n]


def _compile_screen_batch(
    runner: MacroSimRunner,
    screen_set: Sequence[MacroCombatRecord],
    *,
    base_seed: int,
    allow_partial_items: bool,
) -> Optional[tuple[list[MacroCombatRecord], list[dict[str, Any]], list[Any]]]:
    """Pre-compiles all screen records once via `SeasonCompiler.compile_matchups_batch` for instant sweeps."""
    if runner._compiler is None:
        return None
    compile_batch_fn = getattr(runner._compiler, "compile_matchups_batch", None)
    sim_compiled_fn = getattr(runner.backend, "simulate_compiled_batch", None)
    if compile_batch_fn is None or sim_compiled_fn is None:
        return None

    from .macro_g5_eval import build_matchup_file_from_precombat

    valid_recs: list[MacroCombatRecord] = []
    valid_pres: list[dict[str, Any]] = []
    jsons: list[str] = []
    for idx, rec in enumerate(screen_set):
        pre = rec.to_precombat_view()
        m, _, _ = build_matchup_file_from_precombat(
            pre,
            runner.dp,
            seed=base_seed + idx * 1009,
            allow_partial_items=allow_partial_items,
            alias_resolver=runner.alias_resolver,
            emit_extra_traits=runner.supports_extra_traits,
        )
        if m is not None:
            valid_recs.append(rec)
            valid_pres.append(pre)
            jsons.append(json.dumps(m, ensure_ascii=False))
    if not jsons:
        return None
    compiled = compile_batch_fn(jsons, skip_errors=True)
    ok_recs: list[MacroCombatRecord] = []
    ok_pres: list[dict[str, Any]] = []
    ok_comp: list[Any] = []
    for rec, pre, c_obj in zip(valid_recs, valid_pres, compiled):
        if c_obj is not None:
            ok_recs.append(rec)
            ok_pres.append(pre)
            ok_comp.append(c_obj)
    return ok_recs, ok_pres, ok_comp


def _eval_compiled_screen(
    runner: MacroSimRunner,
    compiled_bundle: tuple[list[MacroCombatRecord], list[dict[str, Any]], list[Any]],
    cfg: dict[str, Any],
    *,
    num_runs: int,
    base_seed: int,
    physics_weight: float,
) -> dict[str, Any]:
    recs, pres, comps = compiled_bundle
    ovr_json = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    raw_outs = runner.backend.simulate_compiled_batch(
        comps,
        num_runs=int(num_runs),
        base_seed=int(base_seed),
        config_overrides_json=ovr_json,
        include_telemetry=True,
    )
    sim_res: dict[str, CombatSimResult] = {}
    for rec, pre, raw in zip(recs, pres, raw_outs):
        sim_res[rec.combat_id] = runner._raw_dist_to_result(rec.combat_id, raw, pre)
    return score_sim_config(recs, sim_res, runner, physics_weight=physics_weight)


def optimize_sim_config(
    data_dir: str | Path,
    train_records: Sequence[MacroCombatRecord],
    val_records: Sequence[MacroCombatRecord],
    out_dir: str | Path,
    *,
    screen_train_n: int = 1500,
    screen_runs: int = 32,
    confirm_runs: int = 100,
    base_seed: int = 20260,
    allow_partial_items: bool = False,
    physics_weight: float = 0.08,
    max_passes: int = 2,
    mirror_red_col: bool = True,
    sim_backend: Any = None,
) -> dict[str, Any]:
    """Coordinate-descent optimization of discrete switches & continuous physics knobs on Train -> Val."""
    assert_disjoint_splits({"train": train_records, "val": val_records})

    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runner = MacroSimRunner(data_dir, sim_backend=sim_backend, cache_dir=out_path / "opt_cache")

    screen_set = _stratified_subsample(train_records, screen_train_n, seed=base_seed)
    sample_rec = screen_set[0] if screen_set else None
    current_cfg, continuous_knobs = discover_supported_sim_config_knobs(runner, sample_rec)
    compiled_bundle = _compile_screen_batch(
        runner, screen_set, base_seed=base_seed, allow_partial_items=allow_partial_items
    )

    def _eval_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
        if compiled_bundle is not None:
            return _eval_compiled_screen(
                runner,
                compiled_bundle,
                cfg,
                num_runs=screen_runs,
                base_seed=base_seed,
                physics_weight=physics_weight,
            )
        sim_res, _ = runner.simulate_records(
            screen_set,
            num_runs=screen_runs,
            base_seed=base_seed,
            config_overrides=cfg,
            allow_partial_items=allow_partial_items,
            use_cache=False,
        )
        return score_sim_config(screen_set, sim_res, runner, physics_weight=physics_weight)

    best_score = _eval_cfg(current_cfg)
    baseline_screen_score = copy.deepcopy(best_score)

    search_space: list[tuple[str, list[Any]]] = list(DISCRETE_SWITCH_SPACE) + list(continuous_knobs)
    history: list[dict[str, Any]] = []
    ablation_table: list[dict[str, Any]] = []

    for pass_idx in range(1, max_passes + 1):
        improved_any = False
        for param_path, candidates in search_space:
            cur_val = _get_nested(current_cfg, param_path)
            cand_scores: list[dict[str, Any]] = []
            best_cand_val = cur_val
            best_cand_score = best_score

            for cand in candidates:
                if cand == cur_val:
                    cand_scores.append({"value": cand, **best_score, "is_current": True})
                    continue
                trial_cfg = _set_nested(current_cfg, param_path, cand)
                sc = _eval_cfg(trial_cfg)
                cand_scores.append({"value": cand, **sc, "is_current": False})
                if sc["composite_loss"] < best_cand_score["composite_loss"] - 1e-4:
                    best_cand_val = cand
                    best_cand_score = sc

            changed = best_cand_val != cur_val
            if changed:
                current_cfg = _set_nested(current_cfg, param_path, best_cand_val)
                best_score = best_cand_score
                improved_any = True

            rec_entry = {
                "pass": pass_idx,
                "param": param_path,
                "old_value": cur_val,
                "chosen_value": best_cand_val,
                "changed": changed,
                "composite_loss": best_cand_score["composite_loss"],
                "accuracy": best_cand_score.get("accuracy"),
                "roc_auc": best_cand_score.get("roc_auc"),
                "brier": best_cand_score.get("brier"),
                "candidates": cand_scores,
            }
            history.append(rec_entry)
            if pass_idx == 1 or changed:
                ablation_table.append(rec_entry)

        if not improved_any:
            break

    # Independent Val confirmation: compare baseline default vs optimized SimConfig
    default_cfg = default_sim_config_overrides()
    val_base_sim, _ = runner.simulate_records(
        val_records,
        num_runs=confirm_runs,
        base_seed=base_seed + 7777,
        config_overrides=default_cfg,
        allow_partial_items=allow_partial_items,
        mirror_red_col=mirror_red_col,
        cache_tag="val_default_cfg",
    )
    val_opt_sim, _ = runner.simulate_records(
        val_records,
        num_runs=confirm_runs,
        base_seed=base_seed + 7777,
        config_overrides=current_cfg,
        allow_partial_items=allow_partial_items,
        mirror_red_col=mirror_red_col,
        cache_tag="val_opt_cfg",
    )
    val_base_score = score_sim_config(val_records, val_base_sim, runner, physics_weight=physics_weight)
    val_opt_score = score_sim_config(val_records, val_opt_sim, runner, physics_weight=physics_weight)

    # Guard against overfitting: only adopt optimized config if it improves or matches Val!
    adopted = val_opt_score["composite_loss"] <= val_base_score["composite_loss"]
    final_cfg = current_cfg if adopted else default_cfg

    final_cfg_path = out_path / "optimized_sim_config.json"
    final_cfg_path.write_text(json.dumps(final_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    val_report = evaluate_predictions(
        val_records,
        {cid: r.blue_win_rate for cid, r in (val_opt_sim if adopted else val_base_sim).items() if r.status == "ok"},
        sim_results=(val_opt_sim if adopted else val_base_sim),
        dp=runner.dp,
        model_name="pure_rust_sim_optimized",
    )

    summary = {
        "timestamp_utc": utc_now_iso(),
        "data_dir": str(data_dir),
        "screen_train_n": len(screen_set),
        "val_n": len(val_records),
        "screen_runs": screen_runs,
        "confirm_runs": confirm_runs,
        "discovered_continuous_knobs": [k for k, _ in continuous_knobs],
        "baseline_screen_score": baseline_screen_score,
        "optimized_screen_score": best_score,
        "val_baseline_score": val_base_score,
        "val_optimized_score": val_opt_score,
        "adopted_optimized_config": adopted,
        "final_config": final_cfg,
        "final_config_path": str(final_cfg_path),
        "ablation_table": ablation_table,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_full_report": val_report,
    }
    (out_path / "sim_param_opt_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.sim_param_opt",
        description="Optimize Rust SimConfig switches & continuous physics parameters on Train/Val.",
    )
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--screen-train-n", type=int, default=1000)
    ap.add_argument("--screen-runs", type=int, default=32)
    ap.add_argument("--confirm-runs", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=20260)
    ap.add_argument("--allow-partial-items", action="store_true")
    ap.add_argument("--physics-weight", type=float, default=0.08)
    args = ap.parse_args(argv)

    runner_tmp = MacroSimRunner(args.data_dir)
    train_recs = load_benchmark_split(args.train_file, dp=runner_tmp.dp, split_name="train")
    val_recs = load_benchmark_split(args.val_file, dp=runner_tmp.dp, split_name="val")

    res = optimize_sim_config(
        data_dir=args.data_dir,
        train_records=train_recs,
        val_records=val_recs,
        out_dir=args.out_dir,
        screen_train_n=args.screen_train_n,
        screen_runs=args.screen_runs,
        confirm_runs=args.confirm_runs,
        base_seed=args.base_seed,
        allow_partial_items=args.allow_partial_items,
        physics_weight=args.physics_weight,
    )
    print(
        f"[SimParamOpt] adopted={res['adopted_optimized_config']} | "
        f"Val base Acc={res['val_baseline_score'].get('accuracy')} AUC={res['val_baseline_score'].get('roc_auc')} -> "
        f"opt Acc={res['val_optimized_score'].get('accuracy')} AUC={res['val_optimized_score'].get('roc_auc')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
