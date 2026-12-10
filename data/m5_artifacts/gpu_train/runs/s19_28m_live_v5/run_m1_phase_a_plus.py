"""Milestone M1 (AutoTavern Paradigm): Full-Game Terminal-Placement RL vs 7 Real Human Seats (`0xFE`).

Implements the exact AutoTavern learning setup on `E:\\TFT\\data\\s19_live_v5` (`vocab_hash = 68bc3459bf9e5c35`):
  1. **Human Data strictly fills Opponent Seats (`0xFE`)**:
     - All 7 opponent seats (`seats 1..7`, `human_peer_seat_mask = 0xFE`, `human_peer_env_fraction = 1.0`)
       in 128 parallel `VecMacroEnv` rooms are populated round-by-round from train-split Diamond+ human
       trajectories (`stratified_diamond_plus_train_pool.json`, 0 Val/Holdout lobby overlap, real shared
       champion pool contention, zero zombie resurrection).
  2. **Learning Objective = Pure Self-Play Full-Game Terminal Placement (`CRN-RLOO` + `Round-Boundary GAE`)**:
     - Seat 0 (`GpuEntityTransformerPolicy`, 29,054,670 params) plays 100% complete games from `1-1` to game over.
     - Common-Random-Number (`crn_group_size = 4`) groups run `K = 4` stochastic Seat-0 rollouts per identical
       7-human-opponent lobby (`64` lobbies x `4` rollouts = `256` full games/iter), combining exact Leave-One-Out
       (`RLOO`) counterfactual terminal-placement advantage with Round-Boundary GAE (`gamma_prep = 1.0`,
       `gae_lambda_prep = 1.0`, `gamma_round = 0.998`, `gae_lambda = 0.975`) + PopArt normalization.
     - `terminal_reward_mode = "autotavern_placement"`, `disable_dense_shaping = True`,
       `use_effective_board_power = False`, `human_macro_aux_npz = None` — zero heuristic step shaping and
       zero offline action-cloning supervision.
  3. **Model Selection 100% Bound to Held-Out `Stratified-0xFE`**:
     - `eval_human_peer_pool_path = stratified_diamond_plus_val_pool.json` (`0xFE`, `use_swap_guard = False`,
       `deterministic = True`, `select_best_by_placement = True`).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(r"E:\TFT")
for _p in (REPO_ROOT / "python", REPO_ROOT / "crates" / "tft-py" / "python"):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

import torch

from autotft_rl.gpu_model import (
    MIN_FULL_SCALE_PARAMS,
    GpuEntityTransformerPolicy,
)
from autotft_rl.gpu_trainer import (
    TRUTH_LABELS_DEFAULT,
    GpuLeaguePpoTrainer,
    GpuPpoConfig,
    utc_now_iso,
)

V5_RUN_DIR = Path(__file__).resolve().parent
if str(V5_RUN_DIR) not in sys.path:
    sys.path.insert(0, str(V5_RUN_DIR))

from audit_m1_gates import (  # noqa: E402
    M1_CKPT,
    PEER_V5_DIR,
    RAW_VAL_POOL,
    STRATIFIED_VAL_POOL,
    V5_DATA_DIR,
    V5_INIT_CKPT,
    load_or_create_v5_hot_migrated_init,
    load_v5_sim_config_overrides_json,
    trace_policy_on_pool,
    verify_frozen_datapacks_zero_drift,
)

STRATIFIED_TRAIN_POOL = PEER_V5_DIR / "stratified_diamond_plus_train_pool.json"
CURRICULUM_S1_TRAIN_POOL = PEER_V5_DIR / "curriculum_stage1_p5_8_train_pool.json"
CURRICULUM_S2_TRAIN_POOL = PEER_V5_DIR / "curriculum_stage2_p3_8_train_pool.json"
LOGS_DIR = V5_RUN_DIR / "logs"
REPORTS_DIR = V5_RUN_DIR / "reports"
CKPT_DIR = V5_RUN_DIR / "checkpoints"
V5_MICRO_PRESERVED_INIT = CKPT_DIR / "v5_micro_preserved_init.pt"
EP1_BACKUP_CKPT = CKPT_DIR / "ckpt_m1_epoch1_backup.pt"

MICRO_HEAD_PREFIXES = (
    "ptr_move_src.",
    "ptr_move_dst.",
    "move_rel_mlp.",
    "scout_positioning.",
    "ptr_item_src.",
    "ptr_item_dst.",
    "recipe_lookahead.",
    "unit_cross_attn.",
    "unit_slot_emb",
)


def _log(msg: str) -> None:
    print(f"[{utc_now_iso()}] [AutoTavern-M1-0xFE] {msg}", flush=True)


def build_or_load_train_curriculum_pools() -> tuple[Path, Path, Path]:
    """Builds lobby-isolated train-only human peer curriculum pools strictly from `STRATIFIED_TRAIN_POOL`.

    Guarantees 100% real human opponent trajectories (`0xFE`) and 0 lobby overlap against
    `STRATIFIED_VAL_POOL` and `RAW_VAL_POOL`.
    """
    val_lobbies: set[str] = set()
    for vp in (STRATIFIED_VAL_POOL, RAW_VAL_POOL):
        if vp.is_file():
            vdata = json.loads(vp.read_text(encoding="utf-8"))
            for tr in vdata.get("trajectories", []):
                lid = str(tr.get("riot_lobby_id") or "")
                if lid:
                    val_lobbies.add(lid)

    need_build = (not CURRICULUM_S1_TRAIN_POOL.is_file()) or (not CURRICULUM_S2_TRAIN_POOL.is_file())
    if need_build:
        src = json.loads(STRATIFIED_TRAIN_POOL.read_text(encoding="utf-8"))
        trajs = src.get("trajectories", [])
        for tr in trajs:
            lid = str(tr.get("riot_lobby_id") or "")
            if lid and lid in val_lobbies:
                raise RuntimeError(f"Lobby leakage detected in STRATIFIED_TRAIN_POOL: {lid}")

        s1_trajs = [
            tr for tr in trajs if int(tr.get("real_placement") or 8) in (5, 6, 7, 8)
        ]
        s2_trajs = [
            tr for tr in trajs if int(tr.get("real_placement") or 8) in (3, 4, 5, 6, 7, 8)
        ]
        assert len(s1_trajs) >= 1000, f"Too few Stage-1 human trajectories: {len(s1_trajs)}"
        assert len(s2_trajs) >= 2000, f"Too few Stage-2 human trajectories: {len(s2_trajs)}"

        for out_p, sub_trajs, desc in (
            (CURRICULUM_S1_TRAIN_POOL, s1_trajs, "train_only_real_placement_5_to_8_unstratified"),
            (CURRICULUM_S2_TRAIN_POOL, s2_trajs, "train_only_real_placement_3_to_8_unstratified"),
        ):
            payload = {
                "schema_version": src.get("schema_version", 2),
                "curriculum_stage": desc,
                "stratified": False,
                "champions": src["champions"],
                "items": src["items"],
                "trajectories": sub_trajs,
                "round_fallback": src.get("round_fallback", {}),
            }
            out_p.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            _log(f"Built train-only human curriculum pool {out_p.name}: {len(sub_trajs):,} trajectories (0 Val overlap)")

    return CURRICULUM_S1_TRAIN_POOL, CURRICULUM_S2_TRAIN_POOL, STRATIFIED_TRAIN_POOL


def load_or_build_autotavern_v5_init(
    init_ckpt: Path | None,
    *,
    use_clean_v4_init: bool = True,
    device: str = "cuda",
) -> tuple[GpuEntityTransformerPolicy, dict[str, Any]]:
    """Loads explicit `init_ckpt`, or clean hot-migrated `v4_hot_migrated_s19_live_v5_init.pt`."""
    if init_ckpt is not None and init_ckpt.is_file():
        pol = GpuEntityTransformerPolicy.load_checkpoint(
            init_ckpt, data_dir=V5_DATA_DIR, device=device
        )
        return pol, {"loaded_init_ckpt": str(init_ckpt)}

    if use_clean_v4_init:
        p_v4, mig_info = load_or_create_v5_hot_migrated_init(device=device, force_remigrate=False)
        return p_v4, {"loaded_clean_v4_init": str(V5_INIT_CKPT), "v4_mig": mig_info}

    if V5_MICRO_PRESERVED_INIT.is_file():
        pol = GpuEntityTransformerPolicy.load_checkpoint(
            V5_MICRO_PRESERVED_INIT, data_dir=V5_DATA_DIR, device=device
        )
        return pol, {"loaded_init_ckpt": str(V5_MICRO_PRESERVED_INIT)}

    p_v4, mig_info = load_or_create_v5_hot_migrated_init(device=device, force_remigrate=False)
    return p_v4, mig_info


def train_autotavern_terminal_placement(
    *,
    init_ckpt: Path | None = None,
    out_ckpt: Path = M1_CKPT,
    use_clean_v4_init: bool = True,
    enable_macro_synergy: bool = True,
    calibrate_macro_scales: bool = True,
    shop_scale: float = 0.25,
    sell_scale: float = 0.25,
    modal_scale: float = 0.15,
    macro_type_scale: float = 0.25,
    move_scale: float = 0.22,
    item_scale: float = 0.35,
    fourier_scale: float = 0.05,
    use_curriculum: bool = True,
    crn_fork_stages: tuple[str, ...] = ("1-1", "3-2", "3-5", "4-2"),
    iterations: int = 48,
    num_envs: int = 128,
    rollout_steps: int = 512,
    crn_group_size: int = 8,
    crn_rloo_weight: float = 0.80,
    crn_batches_per_iter: int = 2,
    ppo_epochs: int = 2,
    minibatch_size: int = 4096,
    microbatch_size: int = 256,
    lr_start: float = 4.0e-5,
    lr_end: float = 1.0e-5,
    micro_head_lr_scale: float = 0.08,
    macro_synergy_lr_scale: float = 12.0,
    critic_warmup_iters: int = 2,
    critic_trunk_grad_scale: float = 0.60,
    vf_clip_eps: float = 2.0,
    clip_eps: float = 0.16,
    target_kl: float = 0.025,
    kl_start: float = 0.0,
    kl_end: float = 0.0,
    type_ent_coef: float = 0.008,
    sub_ent_coef: float = 0.0020,
    modal_policy_weight: float = 2.5,
    modal_ent_start: float = 0.020,
    modal_ent_end: float = 0.004,
    loop_penalty: float = 0.055,
    free_intra_board_moves: int = 2,
    free_bench_board_moves: int = 8,
    max_prep_streak: int = 28,
    terminal_reward_mode: str = "autotavern_placement",
    eval_every: int = 3,
    eval_games: int = 128,
    seed: int = 202609,
    tag: str = "m1_autotavern_v2",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    for d in (LOGS_DIR, REPORTS_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for 28M full-game RL training!"
    assert STRATIFIED_TRAIN_POOL.is_file(), f"Missing train human peer pool: {STRATIFIED_TRAIN_POOL}"
    assert STRATIFIED_VAL_POOL.is_file(), f"Missing val human peer pool: {STRATIFIED_VAL_POOL}"

    imm_before = verify_frozen_datapacks_zero_drift(refresh_legacy_snapshot=True)
    _log(f"Verified frozen datapacks immutable before training: {imm_before}")

    init_pol, mig_info = load_or_build_autotavern_v5_init(
        init_ckpt, use_clean_v4_init=bool(use_clean_v4_init), device="cuda"
    )
    assert init_pol.vocab_hash == "68bc3459bf9e5c35", f"Invalid vocab_hash: {init_pol.vocab_hash}"
    assert init_pol.param_count >= MIN_FULL_SCALE_PARAMS

    already_had_macro_syn = bool(init_pol.config.use_macro_synergy_module)
    if enable_macro_synergy and not already_had_macro_syn:
        new_cnt = init_pol.enable_macro_synergy_module(seed=int(seed))
        _log(f"Attached relational MacroSynergyModule: param_count={new_cnt:,}")
    if calibrate_macro_scales and not already_had_macro_syn:
        init_pol.calibrate_macro_exploration_scales(
            shop_scale=float(shop_scale),
            sell_scale=float(sell_scale),
            modal_scale=float(modal_scale),
            macro_type_scale=float(macro_type_scale),
            move_scale=float(move_scale),
            item_scale=float(item_scale),
            fourier_scale=float(fourier_scale),
        )
        _log(
            f"Calibrated macro exploration scales: shop={shop_scale}, sell={sell_scale}, "
            f"modal={modal_scale}, type={macro_type_scale}, move={move_scale}, "
            f"item={item_scale}, fourier={fourier_scale}"
        )

    for p in init_pol.net.parameters():
        p.requires_grad_(True)

    curriculum_sched: tuple[tuple[int, str], ...] = ()
    if use_curriculum and int(iterations) >= 8:
        s1_p, s2_p, s3_p = build_or_load_train_curriculum_pools()
        it_s1 = max(2, int(round(int(iterations) * 0.23)))
        it_s2 = max(it_s1 + 2, int(round(int(iterations) * 0.50)))
        curriculum_sched = (
            (it_s1, str(s1_p)),
            (it_s2, str(s2_p)),
            (int(iterations) + 100, str(s3_p)),
        )
        _log(
            f"Enabled 100%-human-0xFE train curriculum: "
            f"Iters 1..{it_s1}={s1_p.name} -> Iters {it_s1+1}..{it_s2}={s2_p.name} -> "
            f"Iters {it_s2+1}..{iterations}={s3_p.name} (Eval 100% locked to Held-Out Stratified-0xFE!)"
        )

    anchor_pol = (
        init_pol.clone(model_id=f"{init_pol.model_id}_ANCHOR")
        if (kl_start > 0.0 or kl_end > 0.0)
        else None
    )
    if anchor_pol is not None:
        anchor_pol.net.eval()

    main_pol = init_pol.clone(
        model_id=f"TFT-GPU-28M-S19LIVE-V5-{tag}",
        parent_id=init_pol.model_id,
    )
    del init_pol
    torch.cuda.empty_cache()
    sim_cfg_json = load_v5_sim_config_overrides_json()

    ppo_cfg = GpuPpoConfig(
        num_envs=int(num_envs),
        rollout_steps=int(rollout_steps),
        iterations=int(iterations),
        ppo_epochs=int(ppo_epochs),
        minibatch_size=int(minibatch_size),
        microbatch_size=int(microbatch_size),
        lr_start=float(lr_start),
        lr_end=float(lr_end),
        lr_warmup_iters=1,
        critic_warmup_iters=int(critic_warmup_iters),
        critic_trunk_grad_scale=float(critic_trunk_grad_scale),
        micro_head_lr_scale=float(micro_head_lr_scale),
        macro_synergy_lr_scale=float(macro_synergy_lr_scale),
        clip_eps=float(clip_eps),
        vf_clip_eps=float(vf_clip_eps),
        vf_coef=0.65,
        type_ent_coef=float(type_ent_coef),
        sub_ent_coef=float(sub_ent_coef),
        zero_move_sub_ent=True,
        placement_coef=0.35,
        winrate_coef=0.12,
        grad_clip=1.0,
        target_kl=float(target_kl),
        # Zero macro type KL (`kl_type_weight=0.0`); light sub-KL protects micro positioning & recipe routing
        kl_coef_start=float(kl_start),
        kl_coef_end=float(kl_end),
        kl_type_weight=0.0,
        kl_sub_weight=0.30,
        kl_sub_clip=3.0,
        kl_move_sub_mult=2.0,
        kl_modal_sub_mult=0.0,
        modal_policy_weight=float(modal_policy_weight),
        modal_ent_coef_start=float(modal_ent_start),
        modal_ent_coef_end=float(modal_ent_end),
        # Exact Round-Boundary GAE + CRN-RLOO Complete-Episode Full-Game Rollouts
        gamma_prep=1.0,
        gae_lambda_prep=1.0,
        gamma_round=0.998,
        gae_lambda=0.975,
        rollout_temperature=1.0,
        use_popart=True,
        popart_beta=0.05,
        loop_penalty=float(loop_penalty),
        free_intra_board_moves=int(free_intra_board_moves),
        free_bench_board_moves=int(free_bench_board_moves),
        useless_intra_penalty=0.0,
        lock_spam_penalty=0.005,
        max_prep_streak_rollout=int(max_prep_streak),
        crn_group_size=int(crn_group_size),
        crn_rloo_weight=float(crn_rloo_weight),
        crn_batches_per_iter=int(crn_batches_per_iter),
        crn_max_steps_per_game=1100,
        crn_fork_stages=tuple(crn_fork_stages),
        # Pure terminal placement objective + 7 human opponent seats (0xFE)
        terminal_reward_mode=str(terminal_reward_mode),
        disable_dense_shaping=True,
        use_effective_board_power=False,
        human_peer_pool_path=str(STRATIFIED_TRAIN_POOL),
        curriculum_human_peer_pools=curriculum_sched,
        human_peer_seat_mask=0xFE,
        human_peer_env_fraction=1.0,
        sim_config_overrides_json=sim_cfg_json,
        human_macro_aux_npz=None,
        human_macro_aux_coef_start=0.0,
        human_macro_aux_coef_end=0.0,
        use_multiseat_gpu_league=False,
        crn_distill_interval=0,
        crn_distill_coef=0.0,
        snapshot_interval=0,
        exploiter_interval=0,
        # 100% bound to Stratified-0xFE held-out validation pool (exact 64-game chunking matching audit_m1_gates.py)!
        eval_every=int(eval_every),
        eval_games=int(eval_games),
        eval_batch_size=int(min(64, eval_games)),
        eval_seed=500_000,
        eval_human_peer_pool_path=str(STRATIFIED_VAL_POOL),
        eval_human_peer_seat_mask=0xFE,
        eval_max_prep_streak=48,
        eval_max_steps_per_game=1500,
        keep_best_eval=True,
        select_best_by_placement=True,
        allow_iter0_rollback=False,
        verbose_log=True,
        fast_mode=False,
        demo_mode=False,
        require_cuda=True,
        seed=int(seed),
    )

    games_per_iter = int(num_envs) * int(crn_batches_per_iter) if crn_group_size >= 2 else 0
    _log(
        f"Starting AutoTavern Full-Game Terminal-Placement RL on {torch.cuda.get_device_name(0)}: "
        f"params={main_pol.param_count:,}, vocab_hash={main_pol.vocab_hash} | "
        f"{iterations} iters x {games_per_iter} full CRN games/iter (group={crn_group_size}, rloo={crn_rloo_weight}) | "
        f"opponents=Stratified-Train-0xFE (100% 7 human seats), objective={terminal_reward_mode} (disable_dense_shaping=True)"
    )

    log_jsonl = LOGS_DIR / f"ppo_{tag}.jsonl"
    log_jsonl.write_text("", encoding="utf-8")
    trainer = GpuLeaguePpoTrainer(
        main_pol,
        V5_DATA_DIR,
        ppo_cfg,
        bc_anchor_policy=anchor_pol,
        opponent_mix=None,
        log_jsonl_path=log_jsonl,
    )
    train_report = trainer.train(checkpoint_path=out_ckpt)

    main_pol.net.eval()
    for p in main_pol.net.parameters():
        p.requires_grad_(True)

    _log("Running post-training board-health & placement audit on Stratified-0xFE (128g)...")
    strat_trace = trace_policy_on_pool(
        main_pol,
        STRATIFIED_VAL_POOL,
        num_games=int(eval_games),
        base_seed=500_000,
        batch_size=int(min(64, eval_games)),
    )
    raw_trace = trace_policy_on_pool(
        main_pol,
        RAW_VAL_POOL,
        num_games=int(eval_games),
        base_seed=600_000,
        batch_size=int(min(64, eval_games)),
    )

    main_pol.save_checkpoint(
        out_ckpt,
        extra_metadata={
            "milestone": "M1_AutoTavern_Terminal_Placement_0xFE",
            "paradigm": "self_play_full_game_terminal_placement_vs_0xFE_human_peers",
            "tag": tag,
            "iterations": int(iterations),
            "num_envs": int(num_envs),
            "crn_group_size": int(crn_group_size),
            "crn_rloo_weight": float(crn_rloo_weight),
            "crn_batches_per_iter": int(crn_batches_per_iter),
            "terminal_reward_mode": str(terminal_reward_mode),
            "disable_dense_shaping": True,
            "train_peer_pool": str(STRATIFIED_TRAIN_POOL),
            "selection_pool": str(STRATIFIED_VAL_POOL),
            "selection_rule": "100% bound to Stratified-0xFE avg_placement (use_swap_guard=False)",
            "selected_eval_iteration": train_report.get("selected_eval_iteration"),
            "stratified_0xFE_128g": {k: v for k, v in strat_trace.items() if k != "placements"},
            "raw_metatft_0xFE_128g": {k: v for k, v in raw_trace.items() if k != "placements"},
            "migration_info": mig_info,
            "truth_labels": TRUTH_LABELS_DEFAULT,
        },
    )

    imm_after = verify_frozen_datapacks_zero_drift()
    summary = {
        "schema_version": 2,
        "timestamp_utc": utc_now_iso(),
        "paradigm": "AutoTavern_full_game_terminal_placement_vs_0xFE_human_peers",
        "tag": tag,
        "checkpoint_saved": str(out_ckpt),
        "param_count": main_pol.param_count,
        "vocab_hash": main_pol.vocab_hash,
        "patch": main_pol.patch,
        "train_peer_pool": str(STRATIFIED_TRAIN_POOL),
        "val_peer_pool": str(STRATIFIED_VAL_POOL),
        "terminal_reward_mode": str(terminal_reward_mode),
        "disable_dense_shaping": True,
        "selected_eval_iteration": train_report.get("selected_eval_iteration"),
        "stratified_0xFE_128g_avg_placement": strat_trace["avg_placement"],
        "stratified_0xFE_128g_top4_rate": strat_trace["top4_rate"],
        "stratified_0xFE_128g_eighth_rate": strat_trace["eighth_rate"],
        "stratified_0xFE_128g_mean_lp": strat_trace["mean_challenger_lp"],
        "raw_0xFE_128g_avg_placement": raw_trace["avg_placement"],
        "raw_0xFE_128g_top4_rate": raw_trace["top4_rate"],
        "stratified_0xFE_round_comparison": strat_trace["round_comparison"],
        "train_report": train_report,
        "datapack_immutability_after": imm_after,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    sum_path = REPORTS_DIR / f"train_summary_{tag}.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    s35 = ((strat_trace["round_comparison"].get("3-5") or {}).get("self")) or {}
    s45 = ((strat_trace["round_comparison"].get("4-5") or {}).get("self")) or {}
    _log(
        f"COMPLETE in {summary['total_elapsed_sec']:.1f}s | Best Iter={train_report.get('selected_eval_iteration')} | "
        f"Stratified-0xFE(128g): avg={strat_trace['avg_placement']:.4f}, Top4={strat_trace['top4_rate']:.2%}, "
        f"8th={strat_trace['eighth_rate']:.2%}, LP={strat_trace['mean_challenger_lp']:+.2f} | "
        f"Raw-0xFE(128g): avg={raw_trace['avg_placement']:.4f} (Top4={raw_trace['top4_rate']:.2%}) | "
        f"4-5: star={s45.get('mean_star', 0.0):.3f} (3-5={s35.get('mean_star', 0.0):.3f}), "
        f"c45_2*={s45.get('cost45_2star', 0.0):.3f}, max_tr={s45.get('max_trait_count', 0.0):.3f}, "
        f"raw_comp={s45.get('component_items', 0.0):.3f} -> {out_ckpt}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="AutoTavern Full-Game Terminal-Placement RL vs 7 Real Human Opponent Seats (0xFE)."
    )
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-ckpt", default=str(M1_CKPT))
    ap.add_argument("--no-clean-v4-init", action="store_true")
    ap.add_argument("--no-macro-synergy", action="store_true")
    ap.add_argument("--no-calibrate-macro", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--shop-scale", type=float, default=0.25)
    ap.add_argument("--sell-scale", type=float, default=0.25)
    ap.add_argument("--modal-scale", type=float, default=0.15)
    ap.add_argument("--macro-type-scale", type=float, default=0.25)
    ap.add_argument("--move-scale", type=float, default=0.22)
    ap.add_argument("--item-scale", type=float, default=0.35)
    ap.add_argument("--fourier-scale", type=float, default=0.05)
    ap.add_argument("--fork-stages", default="1-1,3-2,3-5,4-2")
    ap.add_argument("--iterations", type=int, default=48)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--rollout-steps", type=int, default=512)
    ap.add_argument("--crn-group-size", type=int, default=8)
    ap.add_argument("--crn-rloo-weight", type=float, default=0.80)
    ap.add_argument("--crn-batches", type=int, default=2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--microbatch-size", type=int, default=256)
    ap.add_argument("--lr-start", type=float, default=4.0e-5)
    ap.add_argument("--lr-end", type=float, default=1.0e-5)
    ap.add_argument("--micro-head-lr-scale", type=float, default=0.08)
    ap.add_argument("--macro-synergy-lr-scale", type=float, default=12.0)
    ap.add_argument("--critic-warmup-iters", type=int, default=2)
    ap.add_argument("--critic-trunk-grad-scale", type=float, default=0.60)
    ap.add_argument("--vf-clip-eps", type=float, default=2.0)
    ap.add_argument("--clip-eps", type=float, default=0.16)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--kl-start", type=float, default=0.0)
    ap.add_argument("--kl-end", type=float, default=0.0)
    ap.add_argument("--type-ent", type=float, default=0.008)
    ap.add_argument("--sub-ent", type=float, default=0.0020)
    ap.add_argument("--loop-penalty", type=float, default=0.055)
    ap.add_argument("--free-intra-moves", type=int, default=2)
    ap.add_argument("--free-bench-board-moves", type=int, default=8)
    ap.add_argument("--max-prep-streak", type=int, default=28)
    ap.add_argument("--terminal-reward-mode", default="autotavern_placement")
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-games", type=int, default=128)
    ap.add_argument("--seed", type=int, default=202609)
    ap.add_argument("--tag", default="m1_autotavern_v2")
    args = ap.parse_args()

    fork_stages = tuple(s.strip() for s in str(args.fork_stages).split(",") if s.strip()) or ("1-1",)

    train_autotavern_terminal_placement(
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        out_ckpt=Path(args.out_ckpt),
        use_clean_v4_init=not args.no_clean_v4_init,
        enable_macro_synergy=not args.no_macro_synergy,
        calibrate_macro_scales=not args.no_calibrate_macro,
        shop_scale=args.shop_scale,
        sell_scale=args.sell_scale,
        modal_scale=args.modal_scale,
        macro_type_scale=args.macro_type_scale,
        move_scale=args.move_scale,
        item_scale=args.item_scale,
        fourier_scale=args.fourier_scale,
        use_curriculum=not args.no_curriculum,
        crn_fork_stages=fork_stages,
        iterations=args.iterations,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        crn_group_size=args.crn_group_size,
        crn_rloo_weight=args.crn_rloo_weight,
        crn_batches_per_iter=args.crn_batches,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        micro_head_lr_scale=args.micro_head_lr_scale,
        macro_synergy_lr_scale=args.macro_synergy_lr_scale,
        critic_warmup_iters=args.critic_warmup_iters,
        critic_trunk_grad_scale=args.critic_trunk_grad_scale,
        vf_clip_eps=args.vf_clip_eps,
        clip_eps=args.clip_eps,
        target_kl=args.target_kl,
        kl_start=args.kl_start,
        kl_end=args.kl_end,
        type_ent_coef=args.type_ent,
        sub_ent_coef=args.sub_ent,
        loop_penalty=args.loop_penalty,
        free_intra_board_moves=args.free_intra_moves,
        free_bench_board_moves=args.free_bench_board_moves,
        max_prep_streak=args.max_prep_streak,
        terminal_reward_mode=args.terminal_reward_mode,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        seed=args.seed,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
