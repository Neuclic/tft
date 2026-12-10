"""End-to-end RTX 5080 CUDA verification tests for `autotft_rl.gpu_trainer`.

Verifies:
1. Round-boundary GPU GAE (`gamma_prep=1.0`, `gamma_round=0.995`) eliminates the negative-V(s)
   intra-prep swap-cycle reward hack while preserving long-horizon episodic LP credit.
2. PopArt value normalization preserves unnormalized critic predictions across return-scale updates.
3. Anti-demo guards (`fast_mode`, `demo_mode`, `allow_iter0_rollback`, `>18M` param floor) and
   strictly float-parameter `L2` weight deltas (unaffected by integer `step_count`).
4. Decoupled `type_entropy` and `sub_entropy` are strictly positive on non-degenerate legal masks.
5. End-to-end Stage 1 GPU BC + Ross DAgger warm-start, Stage 2 GPU AlphaStar League PPO
   (including micro-batch gradient accumulation at `B=256`, nonzero float `L2` weight delta,
   `0` illegal actions, frozen paired evaluation vs baseline/BC/prev_gen, JSONL telemetry),
   `.pt` + `.meta.json` checkpoint save/reload & resume, CardsFormer `hot_migrate_patch` transfer,
   `DualBrainTftBenchSolver` blind-case inference on RTX 5080, and `data/s19_19.1b` SHA-256 lock.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "python", _REPO_ROOT / "crates" / "tft-py" / "python"):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

from autotft_rl.gpu_model import (
    MIN_FULL_SCALE_PARAMS,
    GpuEntityTransformerConfig,
    GpuEntityTransformerPolicy,
    meta_sidecar_path,
)
from autotft_rl.gpu_trainer import (
    AlphaStarGpuLeague,
    ChampionExpertTeacher,
    CrnDistillBuffer,
    EffectiveBoardPowerScorer,
    GpuBcConfig,
    GpuBcTrainer,
    GpuLeaguePool,
    GpuLeaguePpoTrainer,
    GpuPpoConfig,
    PopArtValueNormalizer,
    _extract_decoupled_entropies,
    collect_crn_search_distillation_dataset,
    compute_param_l2_delta,
    compute_round_boundary_gae_gpu,
    hot_migrate_gpu_policy_to_datapack,
    run_gpu_policy_gates,
    snapshot_datapack_hashes,
    verify_datapack_immutability,
)
from autotft_rl.model import ACTION_END_PREP_PHASE, ACTION_MASK_LEN, NUM_TOKENS, TOKEN_DIM

DATA_DIR = _REPO_ROOT / "data" / "s19_19.1b"
PRIORS_PATH = _REPO_ROOT / "data" / "m5_artifacts" / "real_train" / "positions" / "position_priors_by_stage.json"
CAL_MIX_PATH = _REPO_ROOT / "data" / "m5_artifacts" / "real_train" / "opponent_pools" / "reality_calibrated_rust_mix.json"
BENCH_PATH = _REPO_ROOT / "data" / "tftbench" / "tftbench_s19_v1.json"


@pytest.fixture(scope="module")
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA RTX 5080 not available in current Python environment")
    return torch.device("cuda:0")


@pytest.fixture(scope="module")
def gpu_policy(cuda_device: torch.device) -> GpuEntityTransformerPolicy:
    pol = GpuEntityTransformerPolicy.for_datapack(
        DATA_DIR,
        GpuEntityTransformerConfig(device="cuda", use_amp=True, amp_dtype="bfloat16", seed=2026),
        model_id="TFT-GPU-TEST-28M",
    )
    assert pol.param_count >= MIN_FULL_SCALE_PARAMS
    assert pol.device.type == "cuda"
    return pol


def test_round_boundary_gae_eliminates_negative_v_stall_hack(cuda_device: torch.device) -> None:
    """Proves gamma_prep=1.0 gives ZERO positive TD advantage on zero-reward prep stalls when V(s) < 0."""
    last_v = torch.tensor([-1.0], device=cuda_device)

    # Zero-delta equilibrium: 3 intra-prep stalls (r=0) + 1 terminal combat (r=-1.0), constant V=-1.0
    rewards_eq = torch.tensor([[0.0], [0.0], [0.0], [-1.0]], device=cuda_device)
    values_eq = torch.tensor([[-1.0], [-1.0], [-1.0], [-1.0]], device=cuda_device)
    dones_eq = torch.tensor([[0.0], [0.0], [0.0], [1.0]], device=cuda_device)
    radv_eq = torch.tensor([[0.0], [0.0], [0.0], [1.0]], device=cuda_device)
    adv_eq, ret_eq = compute_round_boundary_gae_gpu(
        rewards_eq, values_eq, dones_eq, radv_eq, last_v, gamma_prep=1.0, gamma_round=0.995, gae_lambda=0.97
    )
    assert torch.allclose(adv_eq, torch.zeros_like(adv_eq), atol=1e-6)
    assert torch.allclose(ret_eq, torch.full_like(ret_eq, -1.0), atol=1e-6)

    # Positive terminal surprise propagates cleanly across 5 intra-prep steps without gamma^5 decay
    rewards = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [-0.5]], device=cuda_device)
    values = torch.tensor([[-1.0], [-1.0], [-1.0], [-1.0], [-1.0], [-1.0]], device=cuda_device)
    dones = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0]], device=cuda_device)
    radv = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0]], device=cuda_device)
    adv, _ = compute_round_boundary_gae_gpu(
        rewards, values, dones, radv, last_v, gamma_prep=1.0, gamma_round=0.995, gae_lambda=0.97
    )
    assert float(adv[0, 0].item()) > 0.42


def test_popart_preserves_critic_output_on_scale_update(gpu_policy: GpuEntityTransformerPolicy) -> None:
    """Verifies PopArt analytical rescaling preserves raw value predictions on BOTH Update #1 and Update #2."""
    pol = gpu_policy.clone(model_id="TFT-GPU-POPART-TEST")
    popart = PopArtValueNormalizer(beta=0.25, popart_rescale=True)

    obs = torch.zeros((4, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, device=pol.device)
    obs[:, 0, 1] = 1.0
    mask = torch.zeros((4, ACTION_MASK_LEN), dtype=torch.bool, device=pol.device)
    mask[:, 9] = True

    # Before Update #1: raw value equals initial unnormalized BC critic prediction (mean=0, std=1)
    with torch.inference_mode():
        v_init_raw = popart.unnormalize(
            pol.select_action_batch_tensors(obs, mask, deterministic=True)["values"]
        )

    # Update #1: (0, 1) -> (batch_mean, batch_std) MUST preserve V_raw(s) analytically!
    r1 = torch.tensor([-2.0, -0.5, 0.3, 1.0], device=pol.device)
    popart.update(r1, policy=pol)
    with torch.inference_mode():
        v_after_u1_raw = popart.unnormalize(
            pol.select_action_batch_tensors(obs, mask, deterministic=True)["values"]
        )
    assert torch.allclose(v_init_raw, v_after_u1_raw, atol=2e-3), (
        f"PopArt Update #1 drift exceeded tolerance: {v_init_raw} vs {v_after_u1_raw}"
    )

    # Update #2: shifted/scaled returns MUST also preserve V_raw(s)!
    r2 = torch.tensor([-1.2, 0.4, 0.8, 1.5], device=pol.device)
    popart.update(r2, policy=pol)
    with torch.inference_mode():
        v_after_u2_raw = popart.unnormalize(
            pol.select_action_batch_tensors(obs, mask, deterministic=True)["values"]
        )
    assert torch.allclose(v_after_u1_raw, v_after_u2_raw, atol=2e-3), (
        f"PopArt Update #2 drift exceeded tolerance: {v_after_u1_raw} vs {v_after_u2_raw}"
    )


def test_decoupled_entropy_positive_on_multi_legal_mask(gpu_policy: GpuEntityTransformerPolicy) -> None:
    """Guards against unary-minus precedence bugs collapsing type/sub entropy to 0."""
    obs = torch.zeros((4, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, device=gpu_policy.device)
    obs[:, 0, 1] = 1.0
    mask = torch.zeros((4, ACTION_MASK_LEN), dtype=torch.bool, device=gpu_policy.device)
    # Legal types: BuyShop (0) with 3 slots, Refresh (1), BuyXp (2), EndPrep (9)
    mask[:, 0] = True
    mask[:, 1] = True
    mask[:, 2] = True
    mask[:, 9] = True
    mask[:, 10:13] = True
    actions = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0], [9, 0, 0]], dtype=torch.long, device=gpu_policy.device)

    with torch.inference_mode():
        ev = gpu_policy.evaluate_actions_tensors(obs, mask, actions)
        type_ent, sub_ent = _extract_decoupled_entropies(ev)

    assert float(type_ent.mean().item()) > 0.5, f"type_entropy collapsed: {type_ent}"
    assert float(sub_ent.mean().item()) > 0.05, f"sub_entropy collapsed: {sub_ent}"


def test_anti_demo_floors_and_float_only_l2(gpu_policy: GpuEntityTransformerPolicy, tmp_path: Path) -> None:
    """Enforces anti-demo refusals (incl. CPU-only, non-release gate floors, 10/10 datapack hashes) and float-only L2."""
    with pytest.raises(ValueError, match="fast_mode"):
        GpuBcTrainer(gpu_policy, DATA_DIR, GpuBcConfig(fast_mode=True))
    with pytest.raises(ValueError, match="demo_mode"):
        GpuBcTrainer(gpu_policy, DATA_DIR, GpuBcConfig(demo_mode=True))
    with pytest.raises(ValueError, match="fast_mode"):
        GpuLeaguePpoTrainer(gpu_policy, DATA_DIR, GpuPpoConfig(fast_mode=True))
    with pytest.raises(ValueError, match="allow_iter0_rollback"):
        GpuLeaguePpoTrainer(gpu_policy, DATA_DIR, GpuPpoConfig(allow_iter0_rollback=True))

    # CPU-only policies must be rejected by default (`require_cuda=True`)
    cpu_pol = gpu_policy.clone(model_id="TFT-CPU-REJECT-TEST", device="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        GpuBcTrainer(cpu_pol, DATA_DIR, GpuBcConfig())
    with pytest.raises(ValueError, match="CUDA"):
        GpuLeaguePpoTrainer(cpu_pol, DATA_DIR, GpuPpoConfig())

    # Full 10/10 S19 datapack SHA-256 snapshot (including macro_rules.json & matchups/*.json)
    hashes = snapshot_datapack_hashes(DATA_DIR)
    assert len(hashes) >= 10, f"Expected >= 10 S19 datapack JSON hashes, got {len(hashes)}: {sorted(hashes)}"
    assert "macro_rules.json" in hashes and hashes["macro_rules.json"] is not None
    assert any(k.startswith("matchups/") for k in hashes)

    # Stage 3 gate runner must refuse below-floor non-release arguments unless explicitly overridden
    with pytest.raises(ValueError, match="below-floor"):
        run_gpu_policy_gates(
            gpu_policy,
            repo_root=_REPO_ROOT,
            data_dir=DATA_DIR,
            bench_path=BENCH_PATH,
            out_dir=tmp_path / "gate_reject",
            run_cargo_test=False,
            stress_combats=100,
            g3_num_games=8,
            g5_num_runs=10,
        )

    # Zero-L2 BC check: 0 epochs + 0 DAgger rounds must raise RuntimeError
    bc_noop = GpuBcTrainer(
        gpu_policy.clone(model_id="TFT-BC-NOOP"),
        DATA_DIR,
        GpuBcConfig(
            styles=("champion_tempo",),
            episodes_per_style=1,
            num_envs=1,
            epochs=0,
            dagger_rounds=0,
            eval_games=0,
        ),
    )
    with pytest.raises(RuntimeError, match="zero weight L2"):
        bc_noop.train()

    sd = gpu_policy.state_dict_cpu()
    old_sc = gpu_policy._step_count
    gpu_policy._step_count = old_sc + 12345
    try:
        assert compute_param_l2_delta(gpu_policy, sd) == 0.0
    finally:
        gpu_policy._step_count = old_sc


def test_prep_streak_override_updates_rollout_logp_exact(gpu_policy: GpuEntityTransformerPolicy) -> None:
    """Verifies D2: when max_prep_streak_rollout overrides to EndPrepPhase, buf_logp matches exact EndPrep log_prob."""
    import tft_py

    pol = gpu_policy.clone(model_id="TFT-GPU-STREAK-TEST")
    n_envs = 8  # B > 4 so both select_action_batch_tensors and evaluate_actions_tensors run in identical BF16 AMP
    cfg = GpuPpoConfig(
        num_envs=n_envs,
        rollout_steps=16,
        iterations=1,
        max_prep_streak_rollout=1,  # Force frequent EndPrep overrides!
        eval_games=0,
        seed=77,
    )
    trainer = GpuLeaguePpoTrainer(pol, DATA_DIR, cfg)
    env = tft_py.VecMacroEnv(str(DATA_DIR), num_envs=n_envs, base_seed=77, auto_reset=True)
    obs_pin = torch.empty((n_envs, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=True)
    mask_pin = torch.empty((n_envs, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=True)
    from autotft_rl.gpu_trainer import _read_vec_env_initial_views

    _read_vec_env_initial_views(env, obs_pin.numpy(), mask_pin.numpy())
    rollout = trainer._collect_rollout(env, obs_pin, mask_pin, iter_idx=1)

    assert rollout["loop_penalties_triggered"] > 0, "Expected prep_streak overrides to fire with max_prep_streak_rollout=1"
    # Verify EVERY stored old_logp in rollout matches exact forward evaluate_actions_tensors in matching B=8 batches!
    obs_t = torch.from_numpy(rollout["obs"]).to(device=pol.device)
    mask_t = torch.from_numpy(rollout["mask"] != 0).to(device=pol.device)
    act_t = torch.from_numpy(rollout["actions"]).to(device=pol.device)
    recomputed = []
    with torch.inference_mode():
        pol.net.eval()
        for start in range(0, obs_t.shape[0], n_envs):
            ev = pol.evaluate_actions_tensors(
                obs_t[start : start + n_envs], mask_t[start : start + n_envs], act_t[start : start + n_envs]
            )
            recomputed.append(ev["log_probs"])
    exact_lp = torch.cat(recomputed, dim=0)
    max_diff = float((exact_lp - rollout["old_logp"]).abs().max().item())
    assert max_diff < 1e-5, f"Stored rollout old_logp drifted from exact action log_prob (max_diff={max_diff})"


def test_league_pfsp_sampling_and_elo_update() -> None:
    """Checks AlphaStarGpuLeague maintains Reality-Calibrated anchor + PFSP hardness updates."""
    league = AlphaStarGpuLeague(base_calibrated_mix=CAL_MIX_PATH, min_calibrated_prob=0.55, seed=7)
    names = [league.sample_lobby()[0] for _ in range(40)]
    assert "reality_calibrated_core" in names
    assert len(set(names)) >= 2
    old_elo = league.main_elo
    league.record_outcomes("reality_calibrated_core", [1, 2, 2, 3, 1, 4, 2, 3])
    assert league.main_elo > old_elo
    s = league.summary()
    assert s["lobbies"]["reality_calibrated_core"]["games"] == 8


def test_end_to_end_gpu_bc_dagger_ppo_checkpoint_resume_and_tftbench(
    gpu_policy: GpuEntityTransformerPolicy, tmp_path: Path
) -> None:
    """Full RTX 5080 pipeline: BC + Ross DAgger -> League PPO (microbatch accum) -> Resume -> Hot Migrate -> TFTBench."""
    dp_before = snapshot_datapack_hashes(DATA_DIR)
    pol = gpu_policy.clone(model_id="TFT-GPU-E2E-BC")
    jsonl_log = tmp_path / "train_events.jsonl"

    # 1. Stage 1: GPU BC + 1-round Ross DAgger
    bc_cfg = GpuBcConfig(
        styles=("champion_tempo", "champion_flex"),
        canonical_label_style="champion_tempo",
        episodes_per_style=2,
        num_envs=4,
        dagger_rounds=1,
        dagger_episodes_per_round=2,
        dagger_betas=(0.25,),
        epochs=2,
        dagger_finetune_epochs=1,
        batch_size=128,
        eval_games=4,
        eval_batch_size=4,
        seed=42,
    )
    bc_ckpt = tmp_path / "TFT-GPU-E2E-BC.pt"
    bc_rep_path = tmp_path / "bc_report.json"
    bc_trainer = GpuBcTrainer(
        pol,
        DATA_DIR,
        bc_cfg,
        position_priors=PRIORS_PATH if PRIORS_PATH.is_file() else None,
        opponent_mix=CAL_MIX_PATH if CAL_MIX_PATH.is_file() else None,
        log_jsonl_path=jsonl_log,
    )
    bc_rep = bc_trainer.train(checkpoint_path=bc_ckpt, report_path=bc_rep_path)

    assert bc_rep["param_count"] >= MIN_FULL_SCALE_PARAMS
    assert bc_rep["fast_mode"] is False
    assert bc_rep["datapack_immutable"] is True
    assert bc_rep["weight_l2_delta"] > 0.0
    assert bc_rep["final_val"]["val_illegal_count"] == 0
    assert bc_rep["raw_vec_eval"]["illegal_actions"] == 0
    assert bc_ckpt.is_file() and meta_sidecar_path(bc_ckpt).is_file()
    assert bc_rep["gpu_telemetry"]["cuda_available"] is True

    # Reload checkpoint from disk & verify exact weight parity
    bc_reloaded = GpuEntityTransformerPolicy.load_checkpoint(
        bc_ckpt, data_dir=DATA_DIR, device="cuda"
    )
    assert compute_param_l2_delta(pol, bc_reloaded.net.state_dict()) < 1e-6

    # 2. Stage 2: High-Throughput GPU AlphaStar League PPO with microbatch accumulation (512 -> 2x256)
    ppo_pol = bc_reloaded.clone(model_id="TFT-GPU-E2E-PPO", parent_id="TFT-GPU-E2E-BC")
    ppo_cfg = GpuPpoConfig(
        num_envs=16,
        rollout_steps=64,  # 1,024 steps/iter
        iterations=2,
        ppo_epochs=2,
        minibatch_size=512,
        microbatch_size=256,
        eval_every=1,
        eval_games=4,
        eval_batch_size=4,
        seed=101,
    )
    ppo_ckpt = tmp_path / "TFT-GPU-E2E-PPO.pt"
    ppo_rep_path = tmp_path / "ppo_report.json"
    ppo_trainer = GpuLeaguePpoTrainer(
        ppo_pol,
        DATA_DIR,
        ppo_cfg,
        bc_anchor_policy=bc_reloaded,
        prev_gen_policy=bc_reloaded,
        opponent_mix=CAL_MIX_PATH if CAL_MIX_PATH.is_file() else None,
        log_jsonl_path=jsonl_log,
    )
    ppo_rep = ppo_trainer.train(checkpoint_path=ppo_ckpt, report_path=ppo_rep_path)

    assert ppo_rep["param_count"] >= MIN_FULL_SCALE_PARAMS
    assert ppo_rep["fast_mode"] is False
    assert ppo_rep["allow_iter0_rollback"] is False
    assert ppo_rep["datapack_immutable"] is True
    assert ppo_rep["total_illegal_actions"] == 0
    assert ppo_rep["weight_l2_delta"] > 0.0
    assert ppo_rep["selected_eval_iteration"] >= 1
    assert ppo_rep["last_ppo"]["type_entropy"] > 0.0
    assert ppo_rep["last_ppo"]["bc_kl"] >= 0.0
    assert "vs_baseline" in ppo_rep["selected_eval"]["paired"]
    assert "vs_bc" in ppo_rep["selected_eval"]["paired"]
    assert "vs_prev_gen" in ppo_rep["selected_eval"]["paired"]
    assert ppo_rep["truth_labels"]["leaderboard_is_local_sim"] is True
    assert ppo_rep["truth_labels"]["ladder_type"] == "local_simulated_50_npc"
    assert ppo_ckpt.is_file() and meta_sidecar_path(ppo_ckpt).is_file()
    assert jsonl_log.is_file() and len(jsonl_log.read_text(encoding="utf-8").splitlines()) >= 6

    # 3. Checkpoint resume + CardsFormer hot_migrate_patch transfer
    resumed, mig_rep = hot_migrate_gpu_policy_to_datapack(
        ppo_ckpt,
        DATA_DIR,
        stat_shift_scale=1.02,
        new_model_id="TFT-GPU-E2E-MIGRATED",
        device="cuda",
    )
    assert resumed.model_id == "TFT-GPU-E2E-MIGRATED"
    assert resumed.param_count >= MIN_FULL_SCALE_PARAMS
    assert mig_rep["weights_preserved"] is True

    # 4. DualBrainTftBenchSolver GPU Brain-1 blind-case compatibility check
    if BENCH_PATH.is_file():
        from autotft_flywheel.tftbench_builder import load_tftbench_suite
        from autotft_flywheel.tftbench_eval import evaluate_tftbench
        from autotft_rl.tftbench_agent import DualBrainTftBenchSolver

        suite = load_tftbench_suite(BENCH_PATH)
        solver = DualBrainTftBenchSolver(DATA_DIR, policy=resumed, use_sim=True)
        ev_bench = evaluate_tftbench(suite, solver, max_cases_per_category=1)
        assert ev_bench.total_cases >= 4
        assert solver.neural_calls >= 1

    # 5. Final datapack immutability check
    dp_ok, _, drifts = verify_datapack_immutability(dp_before, DATA_DIR)
    assert dp_ok, f"Datapack mutated: {drifts}"


def test_v2_effective_board_power_and_crn_distillation() -> None:
    """Verifies Module C v2 EffectiveBoardPowerScorer and Rayon CRN search micro-distillation."""
    scorer = EffectiveBoardPowerScorer(DATA_DIR)
    assert scorer._loaded is True

    # Lookup real item codes & champ codes from ChampionExpertTeacher
    t = ChampionExpertTeacher("champion_tempo", data_dir=DATA_DIR)
    tank_item = next(c for c, a in t._item_archetype.items() if a == "PureTank")
    ad_item = next(c for c, a in t._item_archetype.items() if a == "PureAD")
    marksman_c = next(c for c, (ha, hp, r, rng) in t._champ_scaling.items() if r == "Marksman" and not hp)
    tank_c = next(c for c, (ha, hp, r, rng) in t._champ_scaling.items() if r == "Tank")

    obs = np.zeros((2, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
    # Board 0 (GOOD): Tank in row 0 (slot 3) with 2 PureTank items + Marksman in row 3 (slot 21) with 2 PureAD items
    obs[0, 1, 1] = 1.0
    obs[0, 1, 2] = tank_c / 1000.0
    obs[0, 1, 3] = 4.0 / 5.0
    obs[0, 1, 4] = 2.0 / 3.0
    obs[0, 1, 7] = 3.0 / 27.0
    obs[0, 1, 8] = tank_item / 1000.0
    obs[0, 1, 9] = tank_item / 1000.0
    obs[0, 1, 13] = 1.0 / 6.0
    obs[0, 1, 23] = 1.0 / 6.0

    obs[0, 2, 1] = 1.0
    obs[0, 2, 2] = marksman_c / 1000.0
    obs[0, 2, 3] = 4.0 / 5.0
    obs[0, 2, 4] = 2.0 / 3.0
    obs[0, 2, 7] = 21.0 / 27.0
    obs[0, 2, 8] = ad_item / 1000.0
    obs[0, 2, 9] = ad_item / 1000.0
    obs[0, 2, 13] = 3.0 / 6.0
    obs[0, 2, 23] = 4.0 / 6.0

    # Board 1 (BAD): exact same units/costs/stars/item-count, but SWAPPED items & SWAPPED rows!
    obs[1] = obs[0].copy()
    obs[1, 1, 7] = 24.0 / 27.0  # Tank in row 3
    obs[1, 1, 8] = ad_item / 1000.0
    obs[1, 1, 9] = ad_item / 1000.0
    obs[1, 2, 7] = 3.0 / 27.0  # Marksman in row 0
    obs[1, 2, 8] = tank_item / 1000.0
    obs[1, 2, 9] = tank_item / 1000.0

    scores = scorer.score_batch(obs)
    assert float(scores[0]) > float(scores[1]) + 15.0, f"Expected strong effective power separation: {scores}"

    # Verify real CRN search micro-distillation collection via Rust OnlinePositioningSolver.solve_batch
    crn_ds, crn_stats = collect_crn_search_distillation_dataset(
        DATA_DIR,
        num_episodes=4,
        num_envs=4,
        base_seed=611_000,
        opponent_mix=CAL_MIX_PATH if CAL_MIX_PATH.is_file() else None,
        seeds_per_opponent=8,
        max_candidates=16,
        time_budget_ms=80,
        min_wr_gain=0.02,
        min_score_gain=0.5,
    )
    assert crn_stats["enabled"] is True
    assert crn_stats["frames_queried"] >= 1
    assert len(crn_ds) >= 1
    from autotft_rl.model import is_action_tuple_legal

    for j in range(len(crn_ds)):
        assert is_action_tuple_legal(crn_ds.mask[j], tuple(int(x) for x in crn_ds.actions[j]))


def test_v2_multiseat_1_plus_3_plus_4_gpu_league_and_exploiter(
    gpu_policy: GpuEntityTransformerPolicy,
) -> None:
    """End-to-end RTX 5080 verification of 1+3+4 GPU League PPO + CRN Distillation + GPU Main Exploiter."""
    main_pol = gpu_policy.clone(model_id="TFT-GPU-V2-MAIN-TEST")
    opp_a2 = gpu_policy.clone(model_id="TFT-GPU-A2-OPP-TEST")
    opp_snap = gpu_policy.clone(model_id="TFT-GPU-SNAP-OPP-TEST")
    exp_pol = gpu_policy.clone(model_id="TFT-GPU-EXPLOITER-TEST")

    cfg = GpuPpoConfig(
        num_envs=8,
        rollout_steps=32,
        iterations=2,
        ppo_epochs=2,
        minibatch_size=256,
        microbatch_size=128,
        use_multiseat_gpu_league=True,
        gpu_opp_temperature=0.85,
        gpu_opp_max_prep_steps=10,
        use_effective_board_power=True,
        crn_distill_interval=1,
        crn_distill_episodes_per_refresh=4,
        crn_distill_coef=0.05,
        crn_distill_batch_size=32,
        crn_seeds_per_opponent=8,
        crn_max_candidates=16,
        crn_time_budget_ms=80,
        snapshot_interval=1,
        exploiter_interval=1,
        exploiter_ppo_iters=1,
        exploiter_num_envs=4,
        exploiter_rollout_steps=24,
        eval_games=0,
        keep_best_eval=False,
        seed=2027,
    )
    trainer = GpuLeaguePpoTrainer(
        main_pol,
        DATA_DIR,
        cfg,
        bc_anchor_policy=opp_snap,
        opponent_mix=CAL_MIX_PATH if CAL_MIX_PATH.is_file() else None,
        gpu_opponent_policies={
            "A2_Baseline": (opp_a2, "baseline"),
            "Hist_Snap_0": (opp_snap, "snapshot"),
        },
        exploiter_policy=exp_pol,
    )
    rep = trainer.train()
    assert rep["total_illegal_actions"] == 0
    assert rep["weight_l2_delta"] > 0.0
    assert rep["gpu_league_summary"] is not None
    assert "A2_Baseline" in rep["gpu_league_summary"]
    assert "GPU_Main_Exploiter" in rep["gpu_league_summary"]
    assert len(rep["exploiter_history"]) == 1
    assert rep["exploiter_history"][0]["exploiter_l2_delta"] > 0.0
    assert len(rep["crn_refresh_history"]) == 2
    assert rep["iter_history"][0]["multiseat_gpu_league"] is True


def test_effective_board_power_inventory_completed_item_and_teacher_consumables() -> None:
    """Verifies ~0.85x inventory completed-item potential valuation and Teacher Remover/Reforger demonstrations."""
    live_dir = _REPO_ROOT / "data" / "s19_live"
    target_dir = live_dir if live_dir.exists() else DATA_DIR
    scorer = EffectiveBoardPowerScorer(target_dir)

    from autotft_bridge.contracts import (
        BoardUnitView,
        ItemSlotView,
        PlayerViewObservation,
        ShopSlotView,
    )
    from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder

    enc = PlayerViewTensorEncoder(target_dir)
    rabadon_id = "DA_RabadonsDeathcap" if "DA_RabadonsDeathcap" in enc.item_to_code else "TFT_Item_RabadonsDeathcap"
    blue_buff_id = "DA_BlueBuff" if "DA_BlueBuff" in enc.item_to_code else "TFT_Item_BlueBuff"
    ziggs_id = "DA_Ziggs19" if "DA_Ziggs19" in enc.champ_to_code else "TFT19_Ziggs"
    ahri_id = "DA_Ahri19" if "DA_Ahri19" in enc.champ_to_code else "TFT19_Ahri"
    remover_id = (
        "DA_Consumable_ItemRemover"
        if "DA_Consumable_ItemRemover" in enc.item_to_code
        else "TFT_Item_MagneticRemover"
    )

    def _mk_obs(ziggs_items: list[str], inv_items: list[ItemSlotView], extra_board: list[BoardUnitView] | None = None) -> tuple[np.ndarray, np.ndarray]:
        v = PlayerViewObservation(
            phase="prep",
            stage_round="4-2",
            stage=4,
            round_num=2,
            prep_remaining_sec=20.0,
            gold=10,
            level=8,
            xp_to_next=40,
            streak=0,
            hp=70,
            free_rerolls=0,
            shop_locked=False,
            shop=[ShopSlotView(i, None, 0, True) for i in range(5)],
            board=[BoardUnitView(1, ziggs_id, 1, 7, 0, ziggs_items)] + (extra_board or []),
            bench=[],
            items=inv_items,
            modal_choices=[],
            opponents=[],
            loot_orbs=[],
            carousel_entities=[],
            little_legend_xy=None,
            candidate_opponents_mask=0,
            active_traits={},
            placement_if_done=None,
            frame_seq=1,
            timestamp_monotonic=0.0,
            augments=[],
        )
        o_flat = enc.encode_observation(v)
        m_flat = enc.compute_legal_action_mask(v)
        return (
            np.asarray(o_flat, dtype=np.float32).reshape(1, NUM_TOKENS, TOKEN_DIM),
            np.asarray(m_flat, dtype=np.uint8),
        )

    # 1) Verify strictly monotonic 3-state potential trajectory with 2* 4-cost carry on board
    #    for BOTH PureAP (`rabadon_id`, +2.20 inv) and Hybrid (`blue_buff_id`, +1.30 inv):
    #    Equipped on stale 1* 1c fodder (`p_fodder`) < Removed to inventory (`p_inv`) < Equipped on 2* 4c carry (`p_carry`)!
    ahri_empty = [BoardUnitView(2, ahri_id, 2, 7, 6, [])]
    obs_empty, _ = _mk_obs([], [], extra_board=ahri_empty)
    p_base = float(scorer.score_batch(obs_empty)[0])

    for item_id, expected_inv_gain in ((rabadon_id, 2.20), (blue_buff_id, 1.30)):
        obs_fodder, _ = _mk_obs([item_id], [], extra_board=ahri_empty)
        obs_inv, _ = _mk_obs([], [ItemSlotView(0, item_id, False)], extra_board=ahri_empty)
        obs_carry, _ = _mk_obs([], [], extra_board=[BoardUnitView(2, ahri_id, 2, 7, 6, [item_id])])

        p_fodder = float(scorer.score_batch(obs_fodder)[0])
        p_inv = float(scorer.score_batch(obs_inv)[0])
        p_carry = float(scorer.score_batch(obs_carry)[0])
        assert abs((p_inv - p_base) - expected_inv_gain) < 1e-4, (
            f"{item_id} inventory potential mismatch: expected {expected_inv_gain}, got {p_inv - p_base}"
        )
        assert p_carry > p_inv > p_fodder > p_base, (
            f"Strictly monotonic Remover->Equip potential required for {item_id}: "
            f"carry({p_carry}) > inv({p_inv}) > fodder({p_fodder}) > empty({p_base})"
        )

    # 2) Teacher uses MagneticRemover to strip completed item from 1-cost 1* fodder when 4-cost 2* carry needs it!
    teacher = ChampionExpertTeacher(data_dir=target_dir)
    obs_tr, mask_tr = _mk_obs(
        [blue_buff_id],
        [ItemSlotView(0, remover_id, True)],
        extra_board=ahri_empty,
    )
    act = teacher.select_action(obs_tr[0], mask_tr)
    assert act == (7, 0, 21), f"Teacher must apply MagneticRemover (slot 0) onto 1* fodder (slot 21), got {act}"


